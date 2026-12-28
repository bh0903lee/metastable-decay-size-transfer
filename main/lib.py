"""Shared job library of the main runner."""
import errno
import hashlib
import io
import json
import math
import os
import platform
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main"
NAMESPACE = "P4T/main-v1"     # stream namespace
CODE_FILES = ["main/lib.py", "main/plan.py", "main/gpu_kernel.py", "main/cpu_kernels.cpp",
              "main/runner.py", "main/exact4.py", "main/alock.py"]
BLOCK_PARENTS = 2048
DIE_RC = 99                      # exit code of the die_after test hook (distinct from every run-task code)

# ---------------------------------------------------------------- hashing / io

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path) -> str:
    return sha256(Path(path).read_bytes())


def encode(value) -> bytes:
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def publish(path, data: bytes, overwrite=False):
    """tmp -> fsync -> link (or replace when overwrite). Never leaves a partial file at path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp_", delete=False) as f:
        name = f.name
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        if overwrite:
            os.replace(name, path)
            name = None
        else:
            os.link(name, path)
    finally:
        if name is not None:
            os.unlink(name)
    fsync_dir(path.parent)


def code_identity():
    files = {name: file_sha(ROOT / name) for name in CODE_FILES}
    return dict(files=files, code_sha=sha256(encode(files)))


IMPORTED = code_identity()      # the code this process actually runs


def verify_stamp(script):
    """Identity of a verification result: runner code, the verification script itself, time and command line."""
    import sys
    return dict(code=IMPORTED, script=str(Path(script).resolve().relative_to(ROOT)), script_sha256=file_sha(script),
                utc=time.strftime("%F %T", time.gmtime()), argv=sys.argv, host=socket.gethostname())


class KernelCheck(RuntimeError):
    """A kernel post-condition failed (invalid tau, broken conservation, wrong start, incomplete output). It may be a
    card fault or a deterministic code defect: the task is retried on another card, the card is re-checked by the
    canary, and the failure is not counted towards exclusion by itself."""


class CorruptFile(OSError):
    """A stored file fails its digest (storage problem, not a task defect)."""


class CodeChanged(RuntimeError):
    """The code on disk is not the code this process imported (not a task defect, not a device failure)."""


def assert_code_unchanged():
    """A process refuses to produce data when the code on disk differs from the code it imported."""
    now = code_identity()
    if now["code_sha"] != IMPORTED["code_sha"]:
        raise CodeChanged(f"code changed on disk since import ({IMPORTED['code_sha'][:12]} -> {now['code_sha'][:12]})")
    return IMPORTED


def content_digest(arrays: dict) -> str:
    """Canonical digest over array names, dtypes, shapes and bytes (no wall clock, no zip metadata)."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(encode([name, a.dtype.str, list(a.shape)]))
        h.update(a.tobytes())
    return h.hexdigest()


def save_npz(path, arrays: dict, meta: dict, overwrite=False):
    for name, a in arrays.items():
        a = np.asarray(a)
        if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
            raise FloatingPointError(f"non-finite values in {name}")
    meta = dict(meta, content_sha256=content_digest(arrays))
    meta["meta_sha256"] = sha256(encode(meta))
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays, _meta=np.frombuffer(encode(meta), dtype=np.uint8))
    publish(path, buf.getvalue(), overwrite=overwrite)
    return meta


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files if k != "_meta"}
        meta = json.loads(bytes(f["_meta"]).decode())
    if content_digest(arrays) != meta["content_sha256"]:
        raise CorruptFile(f"content digest mismatch: {path}")
    body = {k: v for k, v in meta.items() if k != "meta_sha256"}
    if sha256(encode(body)) != meta.get("meta_sha256"):
        raise CorruptFile(f"meta digest mismatch: {path}")
    return arrays, meta


def diag_path(path):
    return Path(str(path)[:-len(".npz")] + ".diag.npz")


def load_all(path):
    """The observation file merged with its diagnostic file, for verification and interpretation. A policy or model under
    evaluation is given the observation file only."""
    arrays, meta = load_npz(path)
    d = diag_path(path)
    if meta.get("diag_content_sha256") is None:
        return arrays, meta
    if not d.exists():
        raise CorruptFile(f"diagnostic file of {path} is missing")
    da, dm = load_npz(d)
    if (content_digest(da) != meta["diag_content_sha256"] or dm.get("of") != meta.get("content_sha256")
            or dm.get("task_id") != meta.get("task_id")):
        raise CorruptFile(f"diagnostic file {d} does not belong to {path}")
    return {**arrays, **da}, dict(meta, meta_diag=dm)


def fsync_dir(path):
    dfd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def load_ckpt(path):
    """torch.load of a checkpoint; an unreadable one is set aside (.corrupt_*) and None is returned (restart)."""
    import torch
    path = Path(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=False), None
    except Exception:
        aside = path.with_name(path.name + f".corrupt_{int(time.time())}_{os.getpid()}")
        os.replace(path, aside)
        return None, aside


def save_ckpt(path, state):
    """torch.save to tmp, fsync, replace, fsync directory."""
    import torch
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)

# ---------------------------------------------------------------- named RNG streams

def stream_seed(*parts) -> int:
    """63-bit seed from a named stream; parts are joined with '|'."""
    key = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") & ((1 << 63) - 1)


def fmt(x: float) -> str:
    return f"{x:+.4f}"

# ---------------------------------------------------------------- environment

def host_info():
    return dict(host=socket.gethostname(), platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__)


def gpu_identity():
    """CUDA must be present; returns device name and the UUID pinned by CUDA_VISIBLE_DEVICES."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required but unavailable")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.startswith("GPU-") or "," in vis:
        raise RuntimeError("worker must be pinned to exactly one GPU UUID via CUDA_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid) if hasattr(props, "uuid") else None
    if uuid is not None and uuid != vis:
        raise RuntimeError(f"pinned {vis} but torch sees {uuid}")
    return dict(device=props.name, uuid=vis, torch=torch.__version__)


def smi_cards():
    """nvidia-smi index -> uuid for readable cards; a card whose query fails is omitted."""
    cards = {}
    for i in range(16):
        r = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(i)],
                           capture_output=True, text=True)
        u = r.stdout.strip()
        if r.returncode == 0 and u.startswith("GPU-") and "\n" not in u:
            cards[i] = u
    return cards


def proc_start(pid: int):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[19]
    except (FileNotFoundError, IndexError):
        return None

# ---------------------------------------------------------------- claims and mutexes

_TLOCKS, _TLOCKS_GUARD = {}, threading.Lock()


def thread_lock(path):
    """Process-wide mutex for a path. POSIX file locks are held by the process, so two threads of one process both
    get LOCK_EX on the same file; a file lock alone does not serialise them."""
    key = os.path.abspath(str(path))
    with _TLOCKS_GUARD:
        return _TLOCKS.setdefault(key, threading.Lock())


POOL_HOME_DEVICES = ("node0:/home", "192.0.2.20:/home")   # the pool's shared home (NFS from node0); set for a new installation
POOL_HOME_ADDR = "addr=192.0.2.20"   # address of the pool's file server in the mount options


def mount_of(path, mounts_text=None):
    """(device, fstype, options) of the mount holding path: the longest mount point that is a prefix of the resolved
    path (the later line wins at equal length: an autofs trigger is listed before the NFS mount over it)."""
    if mounts_text is None:
        mounts_text = Path("/proc/mounts").read_text()
    p, best = str(Path(path).resolve()), ("", "", "", "")
    for line in mounts_text.splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        mp = f[1].replace("\\040", " ")
        if (p == mp or p.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best[1]):
            best = (f[0], mp, f[2], f[3])
    return best[0], best[2], best[3]


def pool_home_mount(path, mounts_text=None):
    """path sits on the pool's shared home, whatever its lock options."""
    dev, fs, opts = mount_of(path, mounts_text)
    return fs.startswith("nfs") and dev in POOL_HOME_DEVICES and POOL_HOME_ADDR in opts.split(",")


def on_pool_home(path, mounts_text=None):
    """The pool home with its known mount options."""
    o = mount_of(path, mounts_text)[2].split(",")
    return pool_home_mount(path, mounts_text) and "local_lock=none" in o and "nolock" not in o


LOCK_ADDR = "192.0.2.10"                     # the one pool node that may hold mutexes of the pool home
SERVER_ADDR = "192.0.2.20"               # the file server: the pool home is a local disk there, not NFS
LOCAL_LOCKS = Path("/var/tmp/p4t_locks")    # on LOCK_ADDR's local disk; not /dev/shm, which logind may clear (RemoveIPC)
LOCAL_FS = ("ext4", "xfs", "btrfs")


class LockPlaceError(OSError):
    """This host may not, or cannot, hold the mutex. A host problem, never a defect of the task (runner.classify)."""


def has_address(addr):
    """This host owns the IPv4 address (host names are not used). Nothing is sent. Any other failure
    leaves the question open and is raised as a host problem."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind((addr, 0))
        return True
    except OSError as e:
        if e.errno == errno.EADDRNOTAVAIL:
            return False
        raise LockPlaceError(f"cannot tell whether this host owns {addr}: {e}")


def lock_file(path):
    """File that carries the fcntl lock of the mutex `path`. A local lock does not reach other hosts, so every other host
    is refused: the other nodes, the file server itself (it sees the same tree as a local disk) and any host that
    mounts an exported /home in a way not known here. There is no way back to an NFS lock. Mutexes on any other file
    system are locked in place."""
    p, mounts = Path(path).resolve(), Path("/proc/mounts").read_text()      # one reading decides everything
    dev, fs, _ = mount_of(p, mounts)
    if fs == "autofs":
        raise LockPlaceError(f"the file system of {p} is not mounted yet: cannot tell where to lock")
    if not pool_home_mount(p, mounts):
        export = dev.rpartition(":")[2].rstrip("/") + "/"
        if fs.startswith("nfs") and (export == "/" or export.startswith("/home/")):
            raise LockPlaceError(f"{p} is on an NFS home that is not the known pool mount: {dev}")
        if str(p).startswith("/home/") and has_address(SERVER_ADDR):
            raise LockPlaceError(f"{p} is the pool home seen on its file server: mutexes are held on {LOCK_ADDR} only")
        return p
    if not has_address(LOCK_ADDR):
        raise LockPlaceError(f"mutexes on the pool home are held on {LOCK_ADDR} only, this is "
                             f"{socket.gethostname()}: {p}")
    LOCAL_LOCKS.mkdir(parents=True, exist_ok=True)
    if mount_of(LOCAL_LOCKS, mounts)[1] not in LOCAL_FS:
        raise LockPlaceError(f"{LOCAL_LOCKS} is not on a local disk: {mount_of(LOCAL_LOCKS, mounts)}")
    return LOCAL_LOCKS / f"{sha256(str(p).encode())}.lock"


class FileMutex:
    """Thread mutex plus an exclusive fcntl lock for path (held on lock_file(path)): serialises threads of this process
    and other processes."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        real = lock_file(self.path)
        self.tl = thread_lock(real)       # keyed like the file: closing any descriptor of it drops the process's lock
        self.tl.acquire()
        self.f = None
        try:
            while True:
                self.f = open(real, "a")
                if real.parent == LOCAL_LOCKS:
                    os.fchmod(self.f.fileno(), 0o1644)     # systemd-tmpfiles leaves sticky files alone
                fcntl.lockf(self.f, fcntl.LOCK_EX)
                try:                                # a lock on a file that was unlinked meanwhile excludes nobody
                    if os.path.samestat(os.fstat(self.f.fileno()), os.stat(real)):
                        break
                except FileNotFoundError:
                    pass
                self.f.close()
        except BaseException:
            if self.f is not None:
                self.f.close()
            self.tl.release()
            raise
        return self

    def __exit__(self, *a):
        import fcntl
        try:
            fcntl.lockf(self.f, fcntl.LOCK_UN)
            self.f.close()
        finally:
            self.tl.release()


def _mutex(directory):
    mx = FileMutex(Path(directory) / ".mutex")
    mx.__enter__()
    return mx


def claim(path):
    """Exclusive claim file holding host, pid and process start time, created under a directory mutex.
    A claim whose process is dead (same host; the queue is single-host) is replaced inside the same mutex."""
    path = Path(path)
    host = socket.gethostname()
    me = dict(host=host, pid=os.getpid(), start=proc_start(os.getpid()), token=os.urandom(8).hex())
    mx = _mutex(path.parent)
    try:
        if path.exists():
            try:
                owner = json.loads(path.read_text())
            except json.JSONDecodeError:          # torn claim (crash between create and write): never a live owner
                owner = dict(host=host, pid=-1, start="torn", token="torn_" + os.urandom(4).hex())
            if owner.get("host") != host:
                raise RuntimeError(f"claim from another host {owner.get('host')}; queue is single-host")
            if proc_start(owner["pid"]) == owner.get("start"):
                return None
            os.rename(path, path.with_name(path.name + f".stale_{owner['token']}"))
        with open(path, "x") as f:
            f.write(json.dumps(me))
            f.flush()
            os.fsync(f.fileno())
        return me
    finally:
        mx.__exit__()


def release(path, me):
    path = Path(path)
    mx = _mutex(path.parent)
    try:
        if path.exists() and json.loads(path.read_text()).get("token") == me["token"]:
            path.unlink()
    finally:
        mx.__exit__()
