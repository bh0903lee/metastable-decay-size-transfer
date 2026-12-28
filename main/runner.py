"""Main runner: task execution, queue, workers and status.

Usage (from the project root, python = the interpreter of the environment in requirements.txt):
  python main/runner.py submit --queue Q task.json [...]     add task specs (one spec per file)
  python main/runner.py worker --queue Q --gpu-uuid GPU-...  GPU worker; one subprocess per task, card locked
  python main/runner.py worker --queue Q --cpu [--slots K]   CPU worker running K tasks at once
  python main/runner.py status --queue Q                     0 ok, 1 stale claim, 2 dead task / excluded card /
                                                             canary error, 3 FATAL, 4 STOP
  python main/runner.py canary --queue Q                     bitwise canary on the pinned card (run by GPU workers)
  python main/runner.py canary-ref --gpu-uuid A --gpu-uuid B fix the canary reference of this code: two or more cards
                                                             must agree bitwise (workers refuse to start without it)
  python main/runner.py run --out DIR spec.json              run one task outside a queue (tests; not final or query)
  python main/runner.py lock NAME                            register locks/NAME.json
A file Q/STOP makes workers stop after the current checkpoint or task. A queue is bound to the host in Q/HOST. Card
state is shared by every queue of the tree in CARD_STATE (default <root>/cards; P3N_CARD_STATE overrides it for
tests). P3N_TEST_HOOKS=1 enables test hooks.
"""
import argparse
import fcntl
import json
import os
import socket
import subprocess
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import plan  # noqa: E402

PY = sys.executable   # interpreter of the task subprocesses


def is_gpu(spec):
    return plan.entry_of(spec) != "cpu"      # one rule for dispatch and the guard's entry binding


def task_id(task):
    def strip(s):
        return {k: v for k, v in s.items() if k != "priority"}
    body = [strip(s) for s in task] if isinstance(task, list) else strip(task)
    return lib.sha256(lib.encode(body))[:20]


CXX = ["g++", "-std=c++17", "-O3"]


def toolchain():
    """Identity of the C++ toolchain: a different compiler builds into a different directory, never over an existing
    binary, so an output's ledger always names the toolchain that produced it."""
    v = subprocess.run(CXX[:1] + ["--version"], capture_output=True, text=True, check=True).stdout.strip()
    return dict(cxx=" ".join(CXX), version=v, sha=lib.sha256(lib.encode(dict(cxx=CXX, version=v))))


def binary():
    """Compile cpu_kernels.cpp once per (source, toolchain); returns (path, sha of the executable). A binary already on
    disk is used only when it still matches the hash recorded when it was built."""
    src = lib.MAIN / "cpu_kernels.cpp"
    if lib.file_sha(src) != lib.IMPORTED["files"]["main/cpu_kernels.cpp"]:
        raise lib.CodeChanged("cpu_kernels.cpp changed since import")
    tc = toolchain()
    out = lib.ROOT / "build" / f"{lib.file_sha(src)[:16]}_{tc['sha'][:8]}"
    exe, man = out / "ck", out / "ck.manifest.json"
    with lib.FileMutex(lib.ROOT / "build" / ".build_mutex"):
        if not (exe.exists() and man.exists()):
            out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                b = Path(tmp) / "ck"
                subprocess.run(CXX + ["-o", str(b), str(src)], check=True)
                sha = lib.file_sha(b)
                # a binary left without its manifest (an interrupted build) is never adopted: it is kept aside and
                # the freshly compiled one takes its place, so the manifest always records what was just built
                if exe.exists() and lib.file_sha(exe) != sha:
                    os.replace(exe, out / f"ck.unverified_{lib.file_sha(exe)[:12]}")
                    old = sorted(out.glob("ck.unverified_*"), key=lambda p: p.stat().st_mtime)
                    for p in old[:-3]:          # keep the three most recent; they are evidence, not a store
                        p.unlink()
                if not exe.exists():
                    os.link(b, exe)
            lib.publish(man, lib.encode(dict(executable_sha256=sha, source_sha256=lib.file_sha(src),
                                             toolchain=tc, utc=time.strftime("%F %T", time.gmtime()))),
                        overwrite=True)
        recorded = json.loads(man.read_text())
        sha = lib.file_sha(exe)
        if sha != recorded["executable_sha256"] or recorded["source_sha256"] != lib.file_sha(src) \
                or recorded["toolchain"]["sha"] != tc["sha"]:
            raise lib.CodeChanged(f"compiled CPU kernel {exe} does not match its manifest (rebuild in a clean tree)")
    return exe, sha




holdout_guard = plan.holdout_guard      # defined in plan.py so both kernel entries can call it


def check_claim(claim, tid=None):
    """The claim of this very task, in the claims directory of a registered queue of this host, held by a live worker
    that is this process's parent. A file written somewhere else, or for another task, or by a dead or unrelated
    process, is refused. This is a barrier against producing research data by mistake (a stray script, a copied tree,
    a test), not against code running as this user: such code can write a claim and spawn a child."""
    if claim is None:
        raise PermissionError("final and query data are produced only by a queue worker (run-task holding the claim); "
                              "calling execute directly is refused")
    claim = Path(claim)
    if tid is not None and claim.name != f"{tid}.claim":
        raise PermissionError(f"claim {claim} is not the claim of task {tid}")
    if claim.parent.name != "claims":
        raise PermissionError(f"a claim lives in a queue's claims directory, not at {claim}")
    q = claim.parent.parent
    host = socket.gethostname()
    if not (q / "HOST").exists() or (q / "HOST").read_text().strip() != host:
        raise PermissionError(f"queue {q} is not bound to this host")
    try:
        owner = json.loads(claim.read_text())
    except (FileNotFoundError, json.JSONDecodeError, IsADirectoryError):
        raise PermissionError(f"claim {claim} is missing or unreadable")
    if owner.get("pid") != os.getppid() or owner.get("host") != host:
        raise PermissionError(f"claim {claim} is not held by the process that started this one")
    if lib.proc_start(owner["pid"]) != owner.get("start"):
        raise PermissionError(f"claim {claim} names a process that is no longer the one that took it")
    task_file = q / "tasks" / f"{claim.name[:-len('.claim')]}.json"
    if not task_file.exists():
        raise PermissionError(f"claim {claim} has no task file {task_file} in its queue")


def check_existing(out, spec, key, locks, ident, bundle_id):
    """An output already on disk is reused only when it is the same cell: code, task id, bundle, every parameter, the
    stream key, the locks and its ledger must match. A file of another cell under the requested name is refused.
    The comparison reads the observation file alone, before the diagnostic file is opened, so an output of another run
    is refused whether or not its diagnostic file exists; only after every field matches does a missing or foreign
    diagnostic file send the pair to recovery (lib.CorruptFile from load_all). An observation file that cannot be read
    (truncated: BadZipFile, EOFError; or its metadata unparsable) is refused like a file of another run; it is never
    overwritten or reused."""
    try:
        meta = lib.load_npz(out)[1]
    except OSError:
        raise
    except (zipfile.BadZipFile, EOFError, ValueError, KeyError, zlib.error) as e:
        raise TaskError(f"existing output {out} cannot be read ({type(e).__name__}): refused, not overwritten") from e
    checks = {"code_sha": (meta.get("code", {}).get("code_sha"), ident["code_sha"]),
              "task_id": (meta.get("task_id"), task_id(spec)),
              "bundle_id": (meta.get("bundle_id"), bundle_id),
              "spec": (plan.canonical(meta.get("spec", {})) if meta.get("spec") else None, plan.canonical(spec)),
              "stream_key": (meta.get("stream_key"), key),
              "locks": (meta.get("locks"), locks)}
    bad = sorted(k for k, (a, b) in checks.items() if a != b)
    if bad:
        raise TaskError(f"existing output {out} belongs to another run (mismatch: {', '.join(bad)})")
    led = Path(str(out)[:-len(".npz")] + ".ledger.json")
    if "ledger_sha256" not in meta:
        raise TaskError(f"existing output {out} records no ledger hash: it is not reused")
    if not led.exists() or lib.sha256(led.read_bytes()) != meta["ledger_sha256"]:
        raise TaskError(f"ledger of {out} is missing or does not match its recorded hash")
    lib.load_all(out)            # the diagnostic file last: lib.CorruptFile here means recovery, not refusal


def repr_arg(x):
    return repr(x) if isinstance(x, float) else str(x)


def run_cpu(spec, key):
    holdout_guard(spec, key, entry="cpu")
    exe, exe_sha = binary()
    seed = lib.stream_seed(key)
    L, n = spec["L"], spec["j1"] - spec["j0"]
    started = time.monotonic()
    if spec["exp"] != "A":
        raise ValueError(f"exp {spec['exp']}")
    mode = {"disk": "ab_disk", "slab": "ab_slab", "ab_ref": "ab_nat"}[spec["kind"]]
    n_eq = spec.get("n_eq", 0)
    bt = list(spec.get("block_times", []))
    n_ser = plan.series_count(spec)
    rw = spec.get("ring_width", plan.RING_WIDTH) if mode == "ab_disk" else 0
    args = [mode, L, spec["T"], spec["h"], n_eq, spec.get("r", 0), spec["window"], seed, spec["j0"], spec["j1"],
            int(spec.get("control", False)), spec.get("confirm", 0), ",".join(map(str, bt)) if bt else "-",
            spec.get("series_stride", 0), rw, spec.get("grow_mult", 1) if mode == "ab_disk" else 0]
    per = 1 + {"ab_disk": 20 + 7 * n_ser, "ab_slab": spec["window"] + 1, "ab_nat": 1}[mode]
    blk = len(bt) * (L // 2) ** 2
    raw = subprocess.run([str(exe), *map(repr_arg, args)], capture_output=True, check=True,
                         preexec_fn=_die_with_parent(os.getpid())).stdout
    rec = 4 * per + blk                     # per parent: int32 fields, then the uint8 block field records
    if len(raw) != n * rec:
        raise lib.KernelCheck("incomplete kernel output")
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, rec)
    a = buf[:, :4 * per].copy().view(np.int32)
    prep_M, a = a[:, 0].copy(), a[:, 1:]
    if mode == "ab_disk":
        nf = len(plan.DISK_FIELDS)
        if a.shape[1] != nf + 7 * n_ser:      # one list of field names, in plan.py
            raise lib.KernelCheck(f"disk record has {a.shape[1]} fields, the schema declares {nf} + 7 x {n_ser}")
        arrays = {k: a[:, i].copy() for i, k in enumerate(plan.DISK_FIELDS)}
        done = a[:, 1] + spec.get("confirm", 0)
        if n_ser:                       # the series run goes to the window end (past it only to finish confirm)
            ser = a[:, nf:].reshape(n, n_ser, 7)
            for i, k in enumerate(plan.SERIES_FIELDS):
                arrays[k] = ser[:, :, i].copy()
            other = np.delete(ser, 4, axis=2)            # every field but the lineage is always defined
            lin_sent = ser[:, :, 4] == 0x7fffffff
            if (other == 0x7fffffff).any() or not (lin_sent.all() if spec.get("control", False)
                                                   else not lin_sent.any()):
                raise lib.KernelCheck("disk series left a record unwritten (or wrote a lineage on the control)")
            eff = np.where(a[:, 1] > 0, np.maximum(done, spec["window"]), spec["window"])
        else:
            eff = np.where(a[:, 1] > 0, done, spec["window"])
    elif mode == "ab_slab":
        arrays = dict(M=a.copy())
        eff = np.full(n, spec["window"])
    else:
        arrays = dict(tau=a[:, 0].copy())
        eff = np.where(a[:, 0] > 0, a[:, 0], spec["window"])
        if not np.all((a[:, 0] == -1) | ((a[:, 0] >= 1) & (a[:, 0] <= spec["window"]))):
            raise lib.KernelCheck("invalid tau (kernel fault)")
    arrays["prep_M"] = prep_M
    if blk:
        arrays["blocks"] = buf[:, 4 * per:].copy().reshape(n, len(bt), L // 2, L // 2)
        if mode == "ab_nat":                # a record exists exactly while the parent had not reversed
            undec = (arrays["tau"][:, None] < 0) | (arrays["tau"][:, None] > np.array(bt))
        elif mode == "ab_disk":
            undec = (arrays["exit_sweep"][:, None] < 0) | (arrays["exit_sweep"][:, None] > np.array(bt))
        else:
            undec = np.ones((n, len(bt)), bool)
        flat = arrays["blocks"].reshape(n, len(bt), -1)
        got, whole = (flat != 255).any(axis=2), (flat != 255).all(axis=2)
        if not np.array_equal(got, whole):
            raise lib.KernelCheck("block records are partly written (some blocks still the sentinel)")
        if not (((flat <= 4) | (flat == 255)).all()):
            raise lib.KernelCheck("block counts outside 0..4")
        if not np.array_equal(got, undec):
            raise lib.KernelCheck("block records do not match the sweeps the parent was still undecided")
    if n_eq == 0 and not np.all(prep_M == L * L):
        raise lib.KernelCheck("aligned start is not all up (kernel fault)")
    updates = int((eff.sum() + n * n_eq) * L * L)
    ledger = dict(spin_updates_effective=updates, spin_updates_executed=updates, executable_sha256_cpu=exe_sha,
                  wall_seconds=time.monotonic() - started, executable_sha256=exe_sha, segments=1, resumed=False,
                  lineage=[dict(lib.host_info(), code_sha=lib.IMPORTED["code_sha"], pid=os.getpid(), t_from=0,
                                t_to=spec["window"], uuid="cpu")])
    if spec["role"] == "bench":     # a bench returns cost only, also on a direct call
        return [({}, ledger)]
    return [(arrays, ledger)]


class Progress:
    """Throttled per-attempt progress file, so the lost work of killed attempts is visible."""

    def __init__(self, path):
        self.path, self.last = path, 0.0
        self.t0 = time.time()

    def __call__(self, info, force=False):
        if self.path is None or (not force and time.monotonic() - self.last < 60):
            return
        self.last = time.monotonic()
        lib.publish(self.path, lib.encode(dict(info, host=socket.gethostname(), pid=os.getpid(),
                                               started_epoch=self.t0)), overwrite=True)


class TaskError(Exception):
    """A deterministic defect of the task itself (spec, contract, locks, foreign checkpoint or output)."""


TASK_ERRORS = (ValueError, PermissionError, KeyError, TypeError, TaskError)
RC_STOP, RC_TASK, RC_CODE, RC_HOST, RC_KERNEL = 3, 5, 6, 9, 12   # run-task exit codes: 0 done, 3 STOP, 5 task defect,
#   6 code changed, 9 host environment (file system, host memory), 12 card-or-code failure (every other exception).
# One path for every card-or-code failure (exit 12, any other exit code or a signal): the failure is recorded
# against the card without counting; the task's checkpoint is set aside and the task restarts from scratch on another
# card; the card is re-checked by the canary. The failure is counted towards the card's exclusion only when the same
# task later succeeds on another card with the same code and the failed attempt had itself started from scratch (so a
# resume-only or code-version defect never blames a card). Failing on two cards makes the task dead, blaming no card.


def classify(exc):
    """Exit code for an exception raised while running a task."""
    if isinstance(exc, lib.CodeChanged):
        return RC_CODE
    if isinstance(exc, lib.KernelCheck):
        return RC_KERNEL
    if type(exc).__name__ == "OutOfMemoryError":      # deterministic for a spec on a given card model
        return RC_TASK
    if isinstance(exc, TASK_ERRORS):
        return RC_TASK
    if isinstance(exc, (OSError, MemoryError)):
        return RC_HOST
    return RC_KERNEL


def validate(task):
    """Every check that does not need a GPU: code identity, contract, locks, bundle and kernel-spec rules.
    Called by submit and by execute. Returns (specs, locks, code identity)."""
    if isinstance(task, list):
        raise ValueError("a task is one spec (task bundles are not used)")
    specs = [task]
    ident = lib.assert_code_unchanged()
    locks = {}
    for s in specs:
        needed = plan.check_contract(s)
        locks.update(plan.verify_locks(needed) if needed else {})
        plan.check_covered(s)              # a frozen prediction opens only the cells it names
        plan.check_schedule(s)             # the record schedule A_POLICY declares for the cell
    bench = any(s["role"] == "bench" for s in specs)
    if bench and not all(s["role"] == "bench" for s in specs):
        raise ValueError("bench cannot be bundled with data tasks")
    gpu = [is_gpu(s) for s in specs]
    if any(gpu) and not all(gpu):
        raise ValueError("mixed devices")
    if gpu[0]:
        import gpu_kernel
        gpu_kernel._spec_check(specs[0])
    lib.assert_code_unchanged()          # modules imported lazily above must be the identified code
    return specs, locks, ident


nominal_updates = plan.nominal_updates


def set_aside_incomplete(out, reason):
    """An observation file whose diagnostic file is gone or no longer matches it: keep the pair (and the ledger) under
    `incomplete/` with the reason, and let the task be computed again. The streams are deterministic, so the new
    output must repeat the old bytes; the kept copy is the evidence if it does not. Without this a task whose
    diagnostic file was lost after the fact could never be finished."""
    out = Path(out)
    base = out.parent / "incomplete"
    base.mkdir(parents=True, exist_ok=True)      # one directory per event: two in the same second never collide
    d = Path(tempfile.mkdtemp(prefix=f"{out.stem}_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_", dir=base))
    kept = {}
    for p in (out, lib.diag_path(out), Path(str(out)[:-len(".npz")] + ".ledger.json")):
        if p.exists():
            os.replace(p, d / p.name)
            kept[p.name] = lib.file_sha(d / p.name)
    lib.publish(d / "REASON.json", lib.encode(dict(reason=reason, utc=time.strftime("%F %T", time.gmtime()),
                                                   host=socket.gethostname(), files=kept)))
    print(f"set aside incomplete output {out.name}: {reason}", file=sys.stderr)
    return d


def execute(task, outdir, ckpt_dir, stop_file=None, ckpt_seconds=600.0, die_after=None, compact=True, save=True,
            claim=None):
    """Run one task (one spec) and publish <outdir>/<task_id(spec)>.npz per spec
    with its ledger. Returns the output paths; bench returns wall time and nominal update counts only (the GPU path
    runs the full window without compaction, so cost carries no information on reversal times); save=False
    returns (arrays, ledger) pairs (not for final)."""
    specs, locks, ident = validate(task)
    bench = specs[0]["role"] == "bench"
    if any(s["role"] in plan.TRUTH_ROLES for s in specs):
        if not canonical_card_state():
            raise PermissionError(f"final and query data run with the tree's card state {lib.ROOT / 'cards'}, "
                                  f"not {CARD_STATE}")
        check_claim(claim, tid=task_id(task))   # only a queue worker's run-task produces research truth
    if not save and not all(s["role"] in ("verify", "bench") for s in specs):
        raise ValueError("research data (dev, query, final) are always saved")
    outs = [Path(outdir) / f"{task_id(s)}.npz" for s in specs] if save and not bench else []
    tid = task_id(task)
    keys = [plan.family_key(s, locks) if is_gpu(s) else plan.stream_key(s, locks=locks) for s in specs]
    for s in specs:
        if s["role"] in plan.DATA_ROLES:
            # before any reuse: a recovery that lost the registry must not hand the same parents to another task
            plan.register_parents(s, tid, ident["code_sha"])   # bundle id: a cell cannot be produced twice
    repeat = {}                   # content digest an output had before it was set aside, to be repeated exactly
    if outs and all(p.exists() for p in outs):
        try:
            for s, key, out in zip(specs, keys, outs):
                check_existing(out, s, key, locks, ident, tid if isinstance(task, list) else None)
            return outs
        except lib.CorruptFile as e:
            # the observation file is there but its diagnostic file is missing, altered or of another task. A
            # mismatch of code, task, spec, locks or ledger is NOT this case: that stays a refusal.
            for out in outs:
                try:
                    repeat[str(out)] = lib.load_npz(out)[1].get("content_sha256")
                except Exception:
                    repeat[str(out)] = None
                set_aside_incomplete(out, str(e))
    progress = Progress(Path(outdir) / "attempts" / f"{tid}_{os.getpid()}.json") if outs else None
    if progress:
        progress.path.parent.mkdir(parents=True, exist_ok=True)
        progress(dict(t=0, wall=0.0, checkpoint=False, state="started"), force=True)
    env = {}
    t_start = time.monotonic()
    if is_gpu(specs[0]):
        import triton
        env = dict(lib.gpu_identity(), host=socket.gethostname(), code_sha=ident["code_sha"], triton=triton.__version__)
        if bench:                             # a bench never resumes and leaves no state behind
            ckpt_dir = tempfile.mkdtemp(prefix="bench_ckpt_")
            stop_file, ckpt_seconds = None, float("inf")
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        ckpt = Path(ckpt_dir) / f"{tid}.ckpt"
        import gpu_kernel
        results = [gpu_kernel.run_natural(specs[0], keys[0], ckpt, env, stop_file=stop_file,
                                          ckpt_seconds=ckpt_seconds, compact=compact, die_after=die_after,
                                          progress=progress, full_window=bench)]
    else:
        ckpt = None
        results = run_cpu(specs[0], keys[0])
    if bench:
        if ckpt is not None:
            shutil.rmtree(ckpt.parent, ignore_errors=True)
        wall = time.monotonic() - t_start
        return [dict(wall_seconds=wall, nominal_updates=nominal_updates(s)) for s in specs]
    if not save:
        return results
    paths = []
    for s, key, (arrays, ledger), out in zip(specs, keys, results, outs):
        gpu = is_gpu(s)
        meta = dict(spec=s, task_id=task_id(s), bundle_id=tid if isinstance(task, list) else None, stream_key=key,
                    seed=lib.stream_seed(key),
                    rng=("philox4x32(key=H(family)); counters in the gpu_kernel.py docstring" if gpu
                         else "mt19937_64(seed_seq(seed_lo, seed_hi, j_lo, j_hi, phase))"),
                    locks=locks, lock_registry=str(plan.LOCKS), root=str(plan.ROOT), code=ident,
                    public_arrays=plan.public_arrays(s), cell=plan.cell_key(s), ring_cells=plan.ring_cells(s),
                    card_state=str(CARD_STATE),
                    env={k: v for k, v in env.items() if k not in ("host",)},
                    executable_sha256_cpu=ledger.get("executable_sha256_cpu"))
        if out.exists():
            check_existing(out, s, key, locks, ident, meta["bundle_id"])
        else:
            ledger = {**ledger, **lib.host_info(), **env, "task_id": task_id(s),
                      "nominal_updates": nominal_updates(s), "obs_bytes": plan.obs_bytes(s),
                      "finished_utc": time.strftime("%F %T", time.gmtime())}
            led_bytes = lib.encode(ledger)
            lib.publish(Path(outdir) / f"{task_id(s)}.ledger.json", led_bytes, overwrite=True)
            meta["ledger_sha256"] = lib.sha256(led_bytes)
            # the observation file holds what a policy may see and the outcome the scorer needs; diagnostics go to a
            # separate file that the scoring harness does not open. The diagnostic file is
            # published first and may be overwritten, so the observation file alone marks a finished task: a run that
            # dies between the two leaves an orphan diagnostic that the next attempt replaces, never a task that can
            # no longer be finished.
            plan.check_arrays(s, arrays)
            dia = {k: v for k, v in arrays.items() if k in plan.diag_arrays(s)}
            pub = {k: v for k, v in arrays.items() if k not in dia}
            meta["diag_content_sha256"] = lib.content_digest(dia) if dia else None
            was = repeat.get(str(out))          # the pair was set aside: the arrays must repeat, byte for byte
            if was and lib.content_digest(pub) != was:
                raise lib.CorruptFile(f"{out.name} was computed again after its pair was set aside and the arrays "
                                      f"differ ({was[:12]} -> {lib.content_digest(pub)[:12]}): not a lost file but a "
                                      f"changed result")
            if dia:
                lib.save_npz(lib.diag_path(out), dia, dict(task_id=task_id(s), of=lib.content_digest(pub),
                                                           file="diagnostic", spec=s, code=ident), overwrite=True)
            lib.save_npz(out, pub, meta)
        paths.append(out)
    if progress:
        progress(dict(state="finished"), force=True)
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()
    return paths

# ------------------------------------------------------------------ queue


def bind_host(q):
    f = Path(q) / "HOST"
    host = socket.gethostname()
    Path(q).mkdir(parents=True, exist_ok=True)
    if not f.exists():
        try:
            lib.publish(f, host.encode())
        except FileExistsError:
            pass
    if f.read_text().strip() != host:
        raise RuntimeError(f"queue bound to host {f.read_text().strip()}, this is {host}")


def submit(queue, tasks):
    """All checks that need no GPU run here, so that a defective spec never reaches (and never blames) a card."""
    q = Path(queue)
    bind_host(q)
    (q / "tasks").mkdir(parents=True, exist_ok=True)
    for task in tasks:
        specs, _, ident = validate(task)
        if any(s["role"] == "bench" for s in specs):
            raise ValueError("bench tasks are not queued")
        for s in specs:                       # parent registry conflicts are task defects: refuse them here
            if s["role"] in plan.DATA_ROLES:
                plan.register_parents(s, task_id(task), ident["code_sha"], dry=True)
    for task in tasks:
        p = q / "tasks" / f"{task_id(task)}.json"
        if not p.exists():
            lib.publish(p, lib.encode(task))



def _failures(q, tid):
    """Failure records of a task. A torn line (crash while appending) counts as a failure of unknown card."""
    f = q / "failed" / f"{tid}.jsonl"
    out = []
    for x in (f.read_text().splitlines() if f.exists() else []):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            out.append(dict(card="unknown", rc=None, error="torn failure record"))
    return out


CARD_STATE = Path(os.environ.get("P3N_CARD_STATE", str(lib.ROOT / "cards")))   # shared by every queue of the tree


def _card_mutex():
    CARD_STATE.mkdir(parents=True, exist_ok=True)
    return plan._Locked(CARD_STATE / "state")


def canonical_card_state():
    return CARD_STATE.resolve() == (lib.ROOT / "cards").resolve()


def canonical_tree():
    try:
        plan.check_canonical("research")
        return True
    except OSError:          # PermissionError, or /proc/mounts or resolve failing (stale NFS handle): not canonical
        return False


def registered_queues():
    f = CARD_STATE / "queues.txt"
    return [x for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def register_queue(q):
    """Every queue that ever ran a worker is listed, so a exclusion can mark outputs of all queues as suspect."""
    with _card_mutex():
        f = CARD_STATE / "queues.txt"
        known = f.read_text().split("\n") if f.exists() else []
        path = str(Path(q).resolve())
        if path not in known:
            with open(f, "a") as fh:
                fh.write(path + "\n")
                fh.flush()
                os.fsync(fh.fileno())


def _record_failure(q, tid, card, rc, err, count_card=True, **extra):
    """card = GPU uuid, 'cpu', 'host' (file system) or 'task' for a deterministic defect of the task (never counted
    against a card). GPU failures are also recorded in CARD_STATE; a card that failed two distinct tasks of any queues
    is excluded for every queue."""
    rec = dict(card=card, rc=rc, error=err[-4000:], host=socket.gethostname(), utc=time.strftime("%F %T", time.gmtime()),
               **extra)
    with open(q / "failed" / f"{tid}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if card in ("cpu", "task", "host") or not count_card:
        return
    _card_failure(q, tid, card, rc, rec["utc"])


def _card_failure(q, tid, card, rc, utc, note=None):
    """Global (all queues) failure count of a GPU card; two distinct tasks exclusion it."""
    with _card_mutex():
        g = CARD_STATE / "failures.jsonl"
        with open(g, "a") as f:
            f.write(json.dumps(dict(card=card, queue=str(Path(q).resolve()), task=tid, rc=rc, utc=utc, note=note)) + "\n")
            f.flush()
            os.fsync(f.fileno())
        bad = set()
        for x in g.read_text().splitlines():
            try:
                r = json.loads(x)
            except json.JSONDecodeError:
                continue
            if r["card"] == card:
                bad.add(r["task"])            # distinct tasks, whatever the queue
    if len(bad) >= 2:
        exclude_card(card, dict(failed_tasks=sorted(bad)))


def _attribute_unattributed(q, tid, card):
    """A task that failed on a card (card-or-code failure) and then succeeded on another card with the same code: the
    failure is the first card's (an intermittent fault the canary did not catch) if the failed attempt started from
    scratch; it now counts towards that card's exclusion. The success must be a real computation on this card: an
    output read from the cache proves nothing about the card."""
    done = q / "done" / f"{tid}.json"
    if not done.exists():
        return
    computed = json.loads(done.read_text()).get("computed_on") or []
    if card not in computed:
        return
    for r in _failures(q, tid):
        c = r.get("card")
        if (r.get("suspect") and r.get("fresh") is True and r.get("code_sha") == lib.IMPORTED["code_sha"]
                and c not in (card, "cpu", "task", "host", "unknown")):
            _card_failure(q, tid, c, RC_KERNEL, time.strftime("%F %T", time.gmtime()),
                          note=f"unattributed failure; the task later succeeded on {card}")


def exclude_card(card, why):
    """Mark a card bad for every queue and list every finished output of every queue whose lineage touched it. The
    list is recomputed by every status call (outputs that finish after the exclusion are added)."""
    lib.publish(CARD_STATE / f"EXCLUDED_{card}", lib.encode(why), overwrite=True)
    refresh_suspects()


def refresh_suspects():
    for f in exclusion_marks():
        card = f.name.split("_", 1)[1]
        lib.publish(CARD_STATE / f"SUSPECT_{card}.json", lib.encode(suspect_outputs(card)), overwrite=True)


def exclusion_marks():
    """Exclusion marks: the EXCLUDED_ prefix and the equivalent QUARANTINE_ prefix."""
    return sorted(CARD_STATE.glob("EXCLUDED_*")) + sorted(CARD_STATE.glob("QUARANTINE_*"))


def is_excluded(card):
    return (CARD_STATE / f"EXCLUDED_{card}").exists() or (CARD_STATE / f"QUARANTINE_{card}").exists()


def suspect_outputs(card):
    out = []
    for qs in registered_queues():
        q = Path(qs)
        for d in sorted((q / "done").glob("*.json")):
            for o in json.loads(d.read_text())["outputs"]:
                led = q / (o["path"][:-4] + ".ledger.json")
                try:
                    lineage = json.loads(led.read_text()).get("lineage", [])
                except (FileNotFoundError, json.JSONDecodeError):
                    lineage = [dict(uuid="unknown")]
                if any(x.get("uuid") in (card, "unknown") for x in lineage):
                    out.append(str(q / o["path"]))
    return out


def task_state(q, tid, card):
    """done | dead (task defect, failed on 2 GPU cards, or twice on CPU) | skip (failed on this card) | todo"""
    if (q / "done" / f"{tid}.json").exists():
        return "done"
    fails = _failures(q, tid)
    cards = {r["card"] for r in fails}
    if ("task" in cards or len(cards - {"cpu", "unknown", "host"}) >= 2 or sum(r["card"] == "cpu" for r in fails) >= 2
            or sum(r["card"] == "host" for r in fails) >= 3):
        return "dead"
    if card in cards and card not in ("cpu", "host"):
        return "skip"
    return "todo"


def _die_with_parent(ppid):
    """preexec hook: the task process is killed when its worker dies, so no task outlives its claim and card lock."""
    def f():
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
        if os.getppid() != ppid:
            os._exit(1)
    return f


def _card_foreign_pids(uuid):
    """Compute processes on this card (queried by index: a global query fails while any card on the host is
    broken). The worker holds no CUDA context and its task has finished, so every listed pid is foreign."""
    index = {u: i for i, u in lib.smi_cards().items()}.get(uuid)
    if index is None:
        return ["card not readable by nvidia-smi"]
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader", "-i", str(index)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return ["nvidia-smi failed"]
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


CARD_LOCKS = Path("/dev/shm/p3n_card_locks")      # host-wide: one worker per card whatever the queue
CANARY_EVERY = 24 * 3600.0
CANARY = [dict(exp="A", kind="natural", role="verify", T=1.8, h=-0.24, L=64, block=0, j0=0, j1=2048, window=400,
               m_stride=4, block_times=[20], sensor_times=[20], tag="canary")]


def canary_digests():
    """Content digests of the fixed canary tasks on the pinned card, and the card model."""
    with tempfile.TemporaryDirectory(prefix="canary_") as tmp:
        digests = []
        for t in CANARY:
            for pth in execute(t, Path(tmp), Path(tmp) / "ck"):
                m = lib.load_all(pth)[1]        # observation and diagnostics: the canary compares both files
                digests.append(m["content_sha256"])
                if m.get("diag_content_sha256"):
                    digests.append(m["diag_content_sha256"])
    return digests, lib.gpu_identity()["device"]


def canary_ref_path():
    return CARD_STATE / f"CANARY_REF_{lib.IMPORTED['code_sha'][:16]}.json"


def canary():
    """Bitwise canary on the pinned card against the reference of this code (fixed by canary-ref on two or more
    agreeing cards). Exit 0 match, 7 mismatch on a card model of the reference, 10 no reference, 11 card model not
    in the reference (the operator extends the reference with canary-ref)."""
    ref = canary_ref_path()
    if not ref.exists():
        print(f"no canary reference {ref}; run: runner.py canary-ref --gpu-uuid A --gpu-uuid B")
        return 10
    want = json.loads(ref.read_text())
    digests, model = canary_digests()
    if want["code_sha"] != lib.IMPORTED["code_sha"]:
        raise TaskError("canary reference made by other code")
    if model not in want["models"]:
        print(f"card model {model} not in the canary reference {want['models']}")
        return 11
    return 0 if want["digests"] == digests else 7


def canary_ref(uuids):
    """Run the canary on each card (one subprocess per card) and write the reference only if all agree bitwise."""
    if len(set(uuids)) < 2:
        raise SystemExit("canary-ref needs two or more distinct cards")
    runs = []
    for u in uuids:
        r = subprocess.run([PY, str(lib.MAIN / "runner.py"), "canary-emit"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=u),
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"canary on {u} failed: {r.stdout[-2000:]} {r.stderr[-2000:]}")
        runs.append(dict(json.loads(r.stdout.strip().splitlines()[-1]), uuid=u))
    if any(x["digests"] != runs[0]["digests"] for x in runs):
        raise SystemExit("cards disagree; no reference written: " + json.dumps(runs))
    ref = canary_ref_path()
    models = sorted({x["model"] for x in runs})
    if ref.exists():
        old = json.loads(ref.read_text())
        if old["digests"] != runs[0]["digests"]:
            raise SystemExit("existing reference differs from these cards; investigate before replacing it")
        models = sorted(set(models) | set(old["models"]))
    lib.publish(ref, lib.encode(dict(digests=runs[0]["digests"], code_sha=lib.IMPORTED["code_sha"], models=models,
                                     cards=[x["uuid"] for x in runs], utc=time.strftime("%F %T", time.gmtime()))),
                overwrite=True)
    return runs


def _spawn(q, args, env):
    return subprocess.Popen([PY, str(lib.MAIN / "runner.py"), *args, "--queue", str(q)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=_die_with_parent(os.getpid()))


def worker(queue, gpu_uuid=None, slots=1, max_tasks=None):
    """Return code: 0 queue drained / max_tasks, 2 card excluded, 3 FATAL (code changed), 4 STOP."""
    q = Path(queue)
    bind_host(q)
    if (q / "FATAL").exists():
        sys.exit(f"queue has FATAL ({(q / 'FATAL').read_text().strip()}); clear it deliberately before restarting")
    register_queue(q)
    for d in ("claims", "done", "failed", "ckpt", "out", "logs", "cards"):
        (q / d).mkdir(parents=True, exist_ok=True)
    card = gpu_uuid or "cpu"
    env = dict(os.environ)
    if gpu_uuid:
        slots = 1
        CARD_LOCKS.mkdir(parents=True, exist_ok=True)
        cardlock = open(CARD_LOCKS / f"{gpu_uuid}.lock", "a")
        try:
            fcntl.lockf(cardlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"another worker holds card {gpu_uuid}")
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    ident = lib.IMPORTED["code_sha"]
    running = {}            # tid -> (Popen, claim, log file)
    fresh_start = {}        # tid -> no checkpoint existed when the attempt was launched
    finished = 0
    last_canary = None
    skip_noted = False

    def excluded():
        return bool(gpu_uuid) and is_excluded(gpu_uuid)

    while True:
        if excluded() and not running:
            return 2
        try:
            lib.assert_code_unchanged()
        except lib.CodeChanged as e:
            lib.publish(q / "FATAL", str(e).encode(), overwrite=True)
            lib.publish(q / "STOP", b"FATAL: code changed on disk", overwrite=True)
            for tid, (p, me, logf) in running.items():
                p.wait()
                logf.close()
                lib.release(q / "claims" / f"{tid}.claim", me)
            return 3
        for tid, (p, me, logf) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            logf.close()
            err = (q / "logs" / f"{tid}_{p.pid}.log").read_text()
            if rc == 0:
                finished += 1
                _attribute_unattributed(q, tid, card)
            elif rc == RC_TASK:
                _record_failure(q, tid, "task", rc, err)
            elif rc == RC_HOST:
                _record_failure(q, tid, "host", rc, err)
            elif rc not in (RC_STOP, RC_CODE):   # card or code (12, any other code, signal): see the rule at RC_*
                _record_failure(q, tid, card, rc, err, count_card=False, suspect=True, fresh=fresh_start[tid],
                                code_sha=ident)
                ck = q / "ckpt" / f"{tid}.ckpt"
                if ck.exists():
                    os.replace(ck, ck.with_name(ck.name + f".failed_{card}_{int(time.time())}"))
                last_canary = None
            lib.release(q / "claims" / f"{tid}.claim", me)
            del running[tid]
            fresh_start.pop(tid, None)
        if (q / "STOP").exists() and not running:
            return 4
        if excluded() and not running:
            return 2
        if max_tasks and finished >= max_tasks and not running:
            return 0
        launched = False
        stopping = (q / "STOP").exists() or excluded()
        if len(running) < slots and not stopping and not (max_tasks and finished + len(running) >= max_tasks):
            todo = []
            canon = canonical_card_state() and canonical_tree()     # once per poll
            for f in sorted((q / "tasks").glob("*.json")):
                tid = f.stem
                if tid in running or task_state(q, tid, card) != "todo":
                    continue
                try:
                    task = json.loads(f.read_text())
                    if task_id(task) != tid:
                        raise ValueError(f"task file {f} does not match its id")
                    first = task[0] if isinstance(task, list) else task
                    roles = {x["role"] for x in (task if isinstance(task, list) else [task])}
                    gpu_task = is_gpu(first)
                    prio = -first.get("priority", 0)
                except Exception as e:          # any malformed task file kills only that task
                    _record_failure(q, tid, "task", RC_TASK, f"malformed task file: {e!r}")
                    continue
                if gpu_task != bool(gpu_uuid):
                    continue
                if roles & set(plan.DATA_ROLES) and not canon:
                    if not skip_noted:           # once per worker: why research tasks wait
                        print(f"research task {tid} left for a worker of the canonical tree and card state "
                              f"(tree {lib.ROOT}, card state {CARD_STATE})", flush=True)
                        skip_noted = True
                    continue                     # left for a worker of the canonical tree and card state (no defect)
                todo.append((prio, tid))
            if todo and gpu_uuid and not running:
                foreign = _card_foreign_pids(gpu_uuid)
                if foreign:
                    lib.publish(q / "cards" / f"BUSY_{gpu_uuid}", lib.encode(dict(pids=foreign, utc=time.time())),
                                overwrite=True)
                    time.sleep(30)
                    continue
                (q / "cards" / f"BUSY_{gpu_uuid}").unlink(missing_ok=True)
                if last_canary is None or time.monotonic() - last_canary > CANARY_EVERY:
                    cp = _spawn(q, ["canary"], env)
                    out, _ = cp.communicate()
                    lib.publish(q / "logs" / f"canary_{gpu_uuid}_{int(time.time())}.log", out, overwrite=True)
                    if cp.returncode == RC_CODE:
                        continue                 # the code check at the top of the loop handles it
                    if cp.returncode == 7:
                        exclude_card(gpu_uuid, dict(reason="canary digest mismatch", queue=str(q)))
                        continue
                    if cp.returncode != 0:
                        lib.publish(q / "cards" / f"CANARY_ERROR_{gpu_uuid}", out, overwrite=True)
                        lib.publish(CARD_STATE / f"CANARY_ERROR_{gpu_uuid}", out, overwrite=True)   # host-wide view
                        return 2
                    for d in [CARD_STATE] + [Path(x) / "cards" for x in registered_queues()]:
                        (d / f"CANARY_ERROR_{gpu_uuid}").unlink(missing_ok=True)   # a passing canary clears marks
                    last_canary = time.monotonic()
            for _, tid in sorted(todo):
                me = lib.claim(q / "claims" / f"{tid}.claim")
                if me is None:
                    continue
                if task_state(q, tid, card) != "todo":
                    lib.release(q / "claims" / f"{tid}.claim", me)
                    continue
                fresh_start[tid] = not (q / "ckpt" / f"{tid}.ckpt").exists()
                tmp_log = q / "logs" / f"{tid}_pending_{os.getpid()}.log"
                logf = open(tmp_log, "w")
                p = subprocess.Popen([PY, str(lib.MAIN / "runner.py"), "run-task", "--queue", str(q), tid,
                                      "--code-sha", ident], env=env, stdout=logf, stderr=subprocess.STDOUT,
                                     preexec_fn=_die_with_parent(os.getpid()))
                os.rename(tmp_log, q / "logs" / f"{tid}_{p.pid}.log")
                running[tid] = (p, me, logf)
                launched = True
                break
        if not running and not launched:
            return 4 if (q / "STOP").exists() else 2 if excluded() else 0
        time.sleep(2 if running and not launched else 0)


def run_task(queue, tid, code_sha):
    """Exit code: 0 done, 3 STOP, 5 task defect, 6 code changed, other = device or process failure."""
    q = Path(queue)
    try:
        if lib.IMPORTED["code_sha"] != code_sha:
            raise lib.CodeChanged("worker and task process run different code")
        try:                                  # only the worker holding the claim runs a queue task
            owner = json.loads((q / "claims" / f"{tid}.claim").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            owner = {}
        if owner.get("pid") != os.getppid() or owner.get("host") != socket.gethostname():
            raise TaskError("run-task is started by the worker that holds the task's claim")
        task = json.loads((q / "tasks" / f"{tid}.json").read_text())
        if task_id(task) != tid:
            raise TaskError("task file does not match its id")
        tags = {s.get("tag") for s in (task if isinstance(task, list) else [task]) if s["role"] == "verify"}
        if os.environ.get("P3N_TEST_HOOKS") == "1":       # verify-only failure hooks
            if "test_device_failure" in tags and os.environ.get("CUDA_VISIBLE_DEVICES") == os.environ.get(
                    "P3N_TEST_FAIL_UUID"):
                raise RuntimeError("simulated intermittent device failure on this card (verify-only test hook)")
            if "test_kernel_check" in tags:
                raise lib.KernelCheck("simulated deterministic post-check failure on every card (test hook)")
        paths = execute(task, q / "out", q / "ckpt", stop_file=q / "STOP", claim=q / "claims" / f"{tid}.claim")
        rec, cards = [], set()
        for pth in paths:
            m = lib.load_all(pth)[1]           # both files: a done record names the diagnostic content too
            rec.append(dict(path=str(pth.relative_to(q)),
                            **{k: m[k] for k in ("content_sha256", "meta_sha256")},
                            diag_content_sha256=m.get("diag_content_sha256")))
            led = Path(str(pth)[:-len(".npz")] + ".ledger.json")
            if led.exists():                   # which card actually computed it (a reused output names the first one)
                seg = (json.loads(led.read_text()).get("lineage") or [{}])[-1]
                cards.add(seg.get("uuid"))
        lib.publish(q / "done" / f"{tid}.json",
                    lib.encode(dict(outputs=rec, code_sha=code_sha, computed_on=sorted(c for c in cards if c))),
                    overwrite=True)
    except SystemExit as e:
        return e.code
    except Exception as e:
        traceback.print_exc()
        return classify(e)
    return 0


def status(queue):
    """Return code: 3 FATAL, 4 STOP, 2 dead task or excluded card, 1 stale claim, 0 ok."""
    q = Path(queue)
    tasks = sorted((q / "tasks").glob("*.json"))
    done = {p.stem for p in (q / "done").glob("*.json")}
    dead = [t.stem for t in tasks if t.stem not in done and task_state(q, t.stem, None) == "dead"]
    failing = [t.stem for t in tasks if t.stem not in done and (q / "failed" / f"{t.stem}.jsonl").exists()]
    stale = []
    for c in (q / "claims").glob("*.claim"):
        try:
            owner = json.loads(c.read_text())
        except FileNotFoundError:
            continue
        except json.JSONDecodeError:          # torn claim: the next worker replaces it
            stale.append(c.stem)
            continue
        if owner.get("host") != socket.gethostname() or lib.proc_start(owner["pid"]) != owner.get("start"):
            stale.append(c.stem)
    excluded = sorted(p.name for p in exclusion_marks())
    broken = []
    for d in sorted((q / "done").glob("*.json")):
        for o in json.loads(d.read_text()).get("outputs", []):
            pth = q / o["path"]
            if not pth.exists() or (o.get("diag_content_sha256") and not lib.diag_path(pth).exists()):
                broken.append(o["path"])
    refresh_suspects()
    suspect = {p.name: json.loads(p.read_text()) for p in CARD_STATE.glob("SUSPECT_*.json")}
    st = dict(tasks=len(tasks), done=len(done), dead=dead, with_failures=failing, stale_claims=stale,
              incomplete=len(tasks) - len(done), excluded=excluded, suspect_outputs=suspect,
              broken_outputs=broken,
              canary_errors=sorted({p.name for d in (q / "cards", CARD_STATE) for p in d.glob("CANARY_ERROR_*")}),
              busy=sorted(p.name for p in (q / "cards").glob("BUSY_*")),
              fatal=(q / "FATAL").read_text() if (q / "FATAL").exists() else None, stop=(q / "STOP").exists())
    lib.publish(q / "STATUS.json", lib.encode(st), overwrite=True)
    print(json.dumps(st))
    return (3 if st["fatal"] else 4 if st["stop"] else 2 if (dead or excluded or st["canary_errors"] or broken)
            else 1 if stale else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "worker", "status", "lock", "run", "run-task", "canary", "canary-ref",
                                    "canary-emit"])
    ap.add_argument("--queue")
    ap.add_argument("--gpu-uuid", action="append")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--max-tasks", type=int)
    ap.add_argument("--out")
    ap.add_argument("--code-sha")
    ap.add_argument("--ckpt-seconds", type=float, default=600.0)
    ap.add_argument("--die-after", type=int, help="test hook: hard exit after this many sweeps")
    ap.add_argument("--no-compact", action="store_true")
    ap.add_argument("files", nargs="*")
    a = ap.parse_intermixed_args()
    if a.cmd == "submit":
        submit(a.queue, [json.loads(Path(f).read_text()) for f in a.files])
    elif a.cmd == "worker":
        if bool(a.gpu_uuid) == bool(a.cpu):
            sys.exit("choose --gpu-uuid or --cpu")
        if a.gpu_uuid and len(a.gpu_uuid) != 1:
            sys.exit("a GPU worker takes one card")
        sys.exit(worker(a.queue, a.gpu_uuid[0] if a.gpu_uuid else None, a.slots, a.max_tasks))
    elif a.cmd == "run-task":
        try:
            sys.exit(run_task(a.queue, a.files[0], a.code_sha))
        except Exception:
            traceback.print_exc()
            sys.exit(2)
    elif a.cmd == "canary-ref":
        print(json.dumps(canary_ref(a.gpu_uuid or [])))
    elif a.cmd == "canary-emit":
        d, m = canary_digests()
        print(json.dumps(dict(digests=d, model=m)))
    elif a.cmd == "canary":
        try:
            sys.exit(canary())
        except Exception as e:
            traceback.print_exc()
            sys.exit(classify(e) if classify(e) != RC_TASK else 8)
    elif a.cmd == "status":
        sys.exit(status(a.queue))
    elif a.cmd == "run":
        task = json.loads(Path(a.files[0]).read_text())
        if any(s["role"] in plan.TRUTH_ROLES for s in (task if isinstance(task, list) else [task])):
            sys.exit("final and query data are produced through a queue only")
        try:
            print(execute(task, a.out, Path(a.out) / "ckpt", stop_file=Path(a.out) / "STOP",
                          ckpt_seconds=a.ckpt_seconds, die_after=a.die_after, compact=not a.no_compact))
        except SystemExit as e:
            sys.exit(e.code)
    elif a.cmd == "lock":
        for name in a.files:
            print(name, plan.register_lock(name))

