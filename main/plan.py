"""Condition grid, information contract and lock gate."""
import contextlib
import fcntl
import json
import math
import os
import re
import time
from pathlib import Path

import lib
from lib import (BLOCK_PARENTS, NAMESPACE, POOL_HOME_DEVICES, ROOT, FileMutex, encode, file_sha, mount_of,
                 on_pool_home)

AB_T = (1.6, 1.8, 2.0)
AB_H = (0.12, 0.14, 0.18, 0.24, 0.36)          # magnitudes; the reversal field is -h
AB_SMALL = (24, 32, 48, 64)
AB_TARGET = (96, 128, 192, 256)
HOLDOUT_T, HOLDOUT_H = (1.6,), (0.12,)
ROLES = ("dev", "final", "verify", "bench", "query")
DATA_ROLES = ("dev", "final", "query")   # research data: parents registered, no duplicate trajectories
TRUTH_ROLES = ("final", "query")    # under registered locks only: queue claim, tree card state, full guard
PREPS = ("aligned", "eq_plus")
VERIFY_MAX_L = 64               # verify never touches target sizes
EXACT_L = 4                     # verify may use any condition only at the exact-enumeration size
DEV_T_MIN, DEV_H_MIN = 1.8, 0.14   # off-grid verify stays on the dev side of the holdout (lowest) T and |h|
HOLDOUT_T_DISTANCE = 0.2           # bench: no closer to the holdout T than the nearest dev temperature
HOLDOUT_H_DISTANCE = 0.05          # ... and this far from the holdout |h|
GRID_DISTANCE = 0.05            # bench: this far from every grid T and every grid |h|
MAX_SWEEPS = 10**7              # upper bound of any sweep count; with the lower bounds it keeps the cost positive
LOCKS = ROOT / "locks"
CANONICAL_HOME = Path("/shared/metastable-decay-size-transfer")
CANONICAL_ROOT = CANONICAL_HOME   # research data (dev, final, query) only from this tree; sandboxes redirect it
LOCK_NAMES = ("A_POLICY", "A_PRED")
REQUIRED = {"A": ("A_POLICY", "A_PRED")}
QUERY_LOCKS = ("A_POLICY",)     # the frozen policy's own small-L queries at holdout conditions
QUERY_BUDGET = "query_budget_updates"   # A_POLICY must declare its total query cost (nominal spin updates)
QUERY_BUDGET_BYTES = "query_budget_obs_bytes"   # ... and its public-observation bytes
QUERY_KINDS = ("natural", "disk", "slab")   # a query never buys the reference path (an exact reversal time)
A_DETECT_SIZES = [8, 16, 32, 64]           # A research natural paths record these first-detection sizes
SERIES_ROLES = ("dev", "verify")           # the full-window disk series is development data only


def required_locks(spec):
    """Locks a final or query cell must verify (and whose shas enter its stream key)."""
    if spec["role"] == "query":
        return QUERY_LOCKS
    if spec["role"] != "final":
        return ()
    return REQUIRED[spec["exp"]]
# a lock body must quote the shas of these earlier locks: order A_POLICY, (query), A_PRED
QUOTES = {"A_PRED": ("A_POLICY",)}


def close(a, b):
    return abs(a - b) < 1e-12


def ab_condition(T, h):
    return any(close(T, t) for t in AB_T) and any(close(abs(h), x) for x in AB_H)


def ab_holdout(T, h):
    return any(close(T, t) for t in HOLDOUT_T) or any(close(abs(h), x) for x in HOLDOUT_H)


def near_holdout(T, h):
    return (min(abs(T - t) for t in HOLDOUT_T) < HOLDOUT_T_DISTANCE
            or min(abs(abs(h) - x) for x in HOLDOUT_H) < HOLDOUT_H_DISTANCE)


def near_grid_ab(T, h):
    return (min(abs(T - t) for t in AB_T) < GRID_DISTANCE or min(abs(abs(h) - x) for x in AB_H) < GRID_DISTANCE)


def family_key(spec, locks=None):
    """Stream family shared by all blocks of one cell; GPU kernels put the block into the Philox counter."""
    return stream_key(spec, block=None, locks=locks)


def block_keys(spec, locks=None):
    return [stream_key(spec, block=b, locks=locks) for b in range(spec["block"], spec["block"] + spec.get("n_blocks", 1))]


def num(x):
    """Canonical float text: int and float give the same key, -0.0 becomes 0.0, numpy scalars become float."""
    return repr(float(x) + 0.0)


def stream_key(spec, block="first", locks=None):
    """Name of the random stream of one parent block. Floats are canonical exact text. Windows and records are
    excluded. A final or query key also carries the sha of every lock the cell requires, so no such trajectory can be
    computed before the locks are registered (locks=None reads and verifies the registry)."""
    e, k = spec["exp"], spec["kind"]
    if e != "A":
        raise ValueError(f"exp {e}")
    parts = [NAMESPACE, spec["role"], e, k, f"T={num(spec['T'])}", f"L={spec['L']}"]
    parts += [f"h={num(spec['h'])}", f"prep={spec.get('prep', 'aligned')}", f"neq={spec.get('n_eq', 0)}"]
    if k == "disk":
        parts.append(f"r={spec['r']}")
        parts.append(f"ctrl={int(spec.get('control', False))}")
    parts.append(f"tag={spec.get('tag', '')}")
    need = required_locks(spec)
    if need:
        sha = verify_locks(need) if locks is None else locks
        parts.append("locks=" + ",".join(f"{n}:{sha[n]}" for n in need))
    if block is not None:
        parts.append(f"block={spec['block'] if block == 'first' else block}")
    return "/".join(parts)


def canonical(spec):
    """Spec with defaults made explicit, used for final-registry parameter comparison."""
    s = dict(spec)
    s.pop("priority", None)
    s.setdefault("tag", "")
    if s["exp"] == "A":
        s.setdefault("prep", "aligned")
        s.setdefault("n_eq", 0)
        if s["kind"] == "natural":
            for k in ("sensor_times", "micro_times", "detect_sizes"):
                s.setdefault(k, [])
            s.setdefault("micro_subset", 0)
            s.setdefault("detect_stride", 0)
            s.setdefault("detect_subset", 0)
        s.setdefault("block_times", [])        # every arm records the same public observation
        if s["kind"] == "disk":
            s.setdefault("control", False)
            s.setdefault("confirm", 0)        # (required >= 1 by check_physics)
            s.setdefault("series_stride", 0)  # 0: the decision run; >0: the full-window development series
            s.setdefault("ring_width", RING_WIDTH)
            if s.get("grow_mult", 1) == 1:   # 1 = definition 1 stays implicit, so the registry
                s.pop("grow_mult", None)     # 2 = definition 2 (DISK_GROW_MULT) is explicit
    for k in ("T", "h", "p", "amp", "phi", "h_uniform", "prep_p"):
        if k in s:
            s[k] = float(s[k]) + 0.0
    return s


def check_physics(spec):
    """Parameter sanity independent of the role."""
    e, k, L = spec["exp"], spec["kind"], spec["L"]
    if not (isinstance(L, int) and L >= 4 and L % 2 == 0 and L <= 256):
        raise ValueError("L must be an even integer in 4..256")
    if not spec["T"] > 0:
        raise ValueError("T")
    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)
    if not all(is_int(spec.get(x, 1)) for x in ("L", "block", "j0", "j1", "n_blocks", "n_eq", "window", "r", "n",
                                                "eq_stride", "m_stride", "micro_subset", "confirm", "series_stride",
                                                "ring_width", "detect_stride", "detect_subset", "grow_mult")):
        raise ValueError("L, block, j0, j1, n_blocks, n_eq, window, r, n, strides must be integers")
    if not all(isinstance(spec.get(x, []), list) and all(is_int(t) for t in spec.get(x, []))
               for x in ("block_times", "sensor_times", "micro_times", "detect_sizes")):
        raise ValueError("record times and detection sizes must be lists of integers")
    if "/" in str(spec.get("tag", "")):
        raise ValueError("tag must not contain '/'")
    if not (0 <= spec["block"] and 0 <= spec["j0"] < spec["j1"] <= BLOCK_PARENTS and spec.get("n_blocks", 1) >= 1):
        raise ValueError("parents must lie in blocks of 2048")
    if spec["block"] + spec.get("n_blocks", 1) > 2**21:
        raise ValueError("block index outside the Philox counter field")
    if e == "A":
        if k not in ("natural", "disk", "slab", "ab_ref"):
            raise ValueError("A kind")
        if not spec["h"] < 0:
            raise ValueError("reversal field must be negative")
        prep, n_eq = spec.get("prep", "aligned"), spec.get("n_eq", 0)
        if prep not in PREPS or (prep == "aligned" and n_eq != 0) or (prep == "eq_plus" and n_eq < 1):
            raise ValueError("prep must be aligned (n_eq=0) or eq_plus (n_eq>=1)")
        if k != "disk" and any(x in spec for x in ("control", "confirm", "series_stride", "ring_width", "grow_mult")):
            raise ValueError("control, confirm, series_stride, ring_width and grow_mult are disk parameters")
        if k != "natural" and any(x in spec for x in ("detect_sizes", "detect_stride", "detect_subset")):
            raise ValueError("detect_sizes, detect_stride and detect_subset are natural-path parameters")
        if k == "disk":
            if not isinstance(spec.get("control", False), bool) or not 1 <= spec.get("confirm", 0) <= 10**6:
                raise ValueError("disk control must be a bool and confirm (sweeps after the decision) in 1..1e6")
            r, gm = spec["r"], spec.get("grow_mult", 1)
            if gm not in (1, 2):
                raise ValueError("grow_mult must be 1 (definition 1) or 2 (definition 2)")
            if not (isinstance(r, int) and r >= 2 and 2 * r + 2 <= L and gm * 2 * round(math.pi * r * r) < L * L // 2):
                raise ValueError("disk must fit in the box without wrapping, and its growth threshold "
                                 "grow_mult*2*round(pi r^2) must stay below half the box (else growth means reversal of "
                                 "the whole system)")
            ss, rw = spec.get("series_stride", 0), spec.get("ring_width", RING_WIDTH)
            if not (1 <= rw and r + rw < L // 2):
                raise ValueError("ring_width must be >= 1 and the outer ring r < d <= r+ring_width must stay inside the "
                                 "box (r + ring_width < L/2)")
            if not 0 <= ss <= spec["window"]:
                raise ValueError("series_stride must be 0 (decision run) or in 1..window (full-window series)")
            if ss and (spec["window"] // ss) * (spec["j1"] - spec["j0"]) * len(SERIES_FIELDS) > MAX_SERIES_VALUES:
                raise ValueError(f"the disk series of one task holds at most {MAX_SERIES_VALUES} values (window / "
                                 "series_stride x parents x 7): split the parents or raise series_stride")
        if spec.get("n_blocks", 1) > 1 and k != "natural":
            raise ValueError("multi-block tasks are GPU natural paths only")
        if not 1 <= spec["window"] <= MAX_SWEEPS:
            raise ValueError(f"window (sweeps of the reversal run) must be an integer in 1..{MAX_SWEEPS}")
        if k == "natural" and not 1 <= spec["m_stride"] <= spec["window"]:
            raise ValueError("m_stride must be an integer in 1..window")
        for name in ("block_times", "sensor_times", "micro_times"):
            ts = spec.get(name, [])
            if not all(1 <= t <= spec["window"] for t in ts):
                raise ValueError(f"{name} must lie in 1..window")
            if any(b <= a for a, b in zip(ts, ts[1:])):
                raise ValueError(f"{name} must be strictly increasing")
        if k != "natural" and (spec.get("sensor_times") or spec.get("micro_times") or spec.get("micro_subset")):
            raise ValueError("sensor and micro records exist only on the natural path")
        ds, dst, dsub = spec.get("detect_sizes", []), spec.get("detect_stride", 0), spec.get("detect_subset", 0)
        if ds or dst or dsub:
            if not (ds and all(1 <= x <= L * L for x in ds) and all(b > a for a, b in zip(ds, ds[1:]))
                    and 1 <= dst <= spec["window"] and 1 <= dsub <= BLOCK_PARENTS):
                raise ValueError("detect_sizes (strictly increasing sizes in 1..L^2), detect_stride (1..window) and "
                                 f"detect_subset (1..{BLOCK_PARENTS}: parents j < it in every block) go together")
        if not 0 <= spec.get("micro_subset", 0) <= BLOCK_PARENTS * spec.get("n_blocks", 1):
            raise ValueError("micro_subset must be an integer in 0..parents of the cell")
        if not 0 <= spec.get("n_eq", 0) <= MAX_SWEEPS:
            raise ValueError(f"n_eq must be an integer in 0..{MAX_SWEEPS}")
    else:
        raise ValueError(f"exp {e}")


def check_obs(spec):
    """Research data of an arm a policy queries must record the public observation, the same in every arm."""
    if spec["exp"] == "A" and spec["kind"] in OBS_KINDS and not spec.get("block_times"):
        raise ValueError("research data of a queried arm (natural, disk, slab) record the public observation: "
                         "block_times must list at least one sweep")


def check_contract(spec):
    """Raises ValueError when a task violates the information contract. Returns the locks it must verify."""
    check_physics(spec)
    role, e, L = spec["role"], spec["exp"], spec["L"]
    if role not in ROLES:
        raise ValueError(f"role {role}")
    if e != "A":
        raise ValueError(f"exp {e}")
    grid = ab_condition(spec["T"], spec["h"])
    small, target = L in AB_SMALL, L in AB_TARGET
    holdout = grid and ab_holdout(spec["T"], spec["h"])
    near = near_holdout(spec["T"], spec["h"])
    if role == "bench":
        # bench returns wall time and nominal update counts only; it must be far from every grid value. A bench
        # runs only fixed-cost kernels (GPU natural with the full window, CPU slab): the reversal kernels stop at tau
        if near_grid_ab(spec["T"], spec["h"]) or near:
            raise ValueError("bench runs only far from every grid T, grid |h| and holdout value")
        if not (spec["T"] >= DEV_T_MIN and abs(spec["h"]) >= DEV_H_MIN):
            raise ValueError("bench stays on the dev side (T>=1.8, |h|>=0.14)")
        if spec["kind"] not in ("natural", "slab"):
            raise ValueError("A bench runs only fixed-cost kernels (GPU natural, slab)")
        if spec["kind"] == "natural" and (any(spec.get(k) for k in ("block_times", "sensor_times", "micro_times",
                                                                "detect_sizes"))
                                          or spec["m_stride"] < spec["window"]):
            raise ValueError("A bench records nothing whose cost depends on survival (no records, m_stride=W)")
        return ()
    if role == "verify":
        if L == EXACT_L:
            return ()
        if L > VERIFY_MAX_L:
            raise ValueError("verify never uses sizes above 64")
        dev_side = spec["T"] >= DEV_T_MIN - 1e-12 and abs(spec["h"]) >= DEV_H_MIN - 1e-12
        if (grid and not holdout) or (not grid and dev_side):
            return ()
        raise ValueError("verify runs L=4, dev-allowed cells, or off-grid cells on the dev side (T>=1.8, |h|>=0.14)")
    if role == "dev":
        if grid and small and not holdout:
            check_canonical(role)       # dev too, so no second parent registry can form
            check_obs(spec)
            check_records(spec)
            return ()
        raise ValueError("dev runs only nonholdout grid conditions at small L")
    if spec.get("tag", "") != "":
        raise ValueError(f"{role} streams carry no tag")
    check_canonical(role)
    if role == "query":
        if e == "A" and grid and holdout and small:
            if spec["kind"] not in QUERY_KINDS:
                raise ValueError(f"a query buys only the arms {QUERY_KINDS}; the reference path is truth for the final "
                                 "scoring")
            if any(r["name"] == "A_PRED" for r in _rows(LOCKS / "REGISTRY.jsonl")):
                raise PermissionError("queries end when A_PRED is registered")
            check_obs(spec)
            check_records(spec)
            return QUERY_LOCKS
        raise ValueError("query runs only A at holdout grid conditions and small L, under the frozen A_POLICY")
    # final
    if not grid or not (small or target):
        raise ValueError("final runs only grid conditions and grid sizes")
    check_obs(spec)
    check_records(spec)
    return required_locks(spec)


MAX_SERIES_VALUES = 2**27      # int32 values of one task's disk series


def check_records(spec):
    """Record rules of research data (dev, query, final), checked after the role's condition rules: the disk series
    is development data only, and A natural paths record first detection."""
    role = spec["role"]
    if spec["exp"] == "A" and spec["kind"] == "disk" and spec.get("series_stride", 0) and \
            role not in SERIES_ROLES:
        raise ValueError(f"the full-window disk series (series_stride > 0) is development data only {SERIES_ROLES}: "
                         "query and final disks use the frozen decision rule")
    if spec["exp"] == "A" and spec["kind"] == "disk" and role in ("query", "final") and \
            spec.get("grow_mult", 1) != DISK_GROW_MULT:
        raise ValueError(f"query and final disks use the frozen growth definition grow_mult = {DISK_GROW_MULT} "
                         "(definition 2)")
    if spec["exp"] == "A" and spec["kind"] == "natural" and role in DATA_ROLES and (
            spec.get("detect_sizes") != A_DETECT_SIZES or not spec.get("detect_stride")
            or not spec.get("detect_subset")):
        raise ValueError(f"A research natural paths record first detection at sizes {A_DETECT_SIZES} (detect_stride "
                         "and detect_subset >= 1)")
    if role == "query" and (spec.get("sensor_times") or spec.get("micro_times")):
        raise ValueError("a query buys the public observation only: no sensor or micro records at a holdout condition")


def check_schedule(spec):
    """The record schedule of an A query or final arm is part of the public observation contract. It must equal the
    schedule A_POLICY declares for the cell (A_POLICY 'schedules': {cell_key: block_times}); dev data are free.
    runner.validate calls this after the locks are verified, so the A_POLICY read here is the registered one."""
    if spec["exp"] == "A" and spec["role"] in ("query", "final") and a_design():
        alock.check_task(spec)          # the cells, windows, pools and parents of the frozen design
    if spec["exp"] != "A" or spec["kind"] not in OBS_KINDS or spec["role"] not in ("query", "final"):
        return
    path = LOCKS / "A_POLICY.json"
    if not path.exists():
        raise PermissionError("an A query or final needs A_POLICY and its record schedules")
    sched = json.loads(path.read_text()).get("schedules")
    if not isinstance(sched, dict):
        raise PermissionError("A_POLICY declares no 'schedules' ({cell_key: block_times})")
    want = sched.get(cell_key(spec))
    got = list(spec.get("block_times", []))
    if not (_int_list(want) and _int_list(got) and want == got):     # [True] == [1] in Python, so types too
        raise PermissionError(f"block_times of {cell_key(spec)} differ from the schedule A_POLICY declares ({want})")


def _rows(path):
    """Rows of a registry. A last line without its newline is an append still in progress (_append writes the line and
    its newline in one write, then fsyncs): it is not read yet."""
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.split("\n")
    if not text.endswith("\n"):
        lines = lines[:-1]
    return [json.loads(x) for x in lines if x.strip()]


class _Locked:
    """Exclusive fcntl lock on a sidecar file for read-modify-append of a registry."""

    def __init__(self, path):
        self.path = Path(str(path) + ".mutex")

    def __enter__(self):
        self.mx = FileMutex(self.path)       # thread mutex + fcntl: threads of one process are serialised too
        self.mx.__enter__()
        return self

    def __exit__(self, *a):
        self.mx.__exit__()


def _append(path, rows):
    """Append whole lines. A registry whose last line has no newline (a hand edit, another writer, a crash mid-write) is
    not appended to: its last row is invisible to _rows, so writing on would hide or corrupt it. It needs a manual
    repair, recorded."""
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        raise PermissionError(f"registry {path} does not end with a newline: repair it before any further write")
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def check_canonical(role):
    """Research data (dev, final, query) only from the canonical tree. The same canonical path can also exist on machines
    whose /home is a local disk: the real tree is the one on the pool's shared home, so its mount is checked too. A
    sandbox that redirects CANONICAL_ROOT is a test."""
    if Path(ROOT).resolve() != Path(CANONICAL_ROOT).resolve():
        raise PermissionError(f"{role} data only from the canonical tree {CANONICAL_ROOT} (its lock and parent "
                              f"registries), not {ROOT}")
    if Path(CANONICAL_ROOT) == CANONICAL_HOME and not on_pool_home(ROOT):
        raise PermissionError(f"{role} data only from the canonical tree on the pool's shared home "
                              f"{POOL_HOME_DEVICES}: {ROOT} sits on {mount_of(ROOT)}")


def cell_key(spec):
    """The cell a prediction covers: experiment, arm, condition, size and preparation. A prediction lock lists these
    strings. The record schedule is not in the name: A_POLICY binds it per cell."""
    if spec["exp"] != "A":
        raise ValueError(f"exp {spec['exp']}")
    key = (f"{spec['exp']} {spec['kind']} T={num(spec['T'])} h={num(spec['h'])} L={spec['L']} "
           f"prep={spec.get('prep', 'aligned')} neq={spec.get('n_eq', 0)}")
    if spec["kind"] == "disk":
        key += f" r={spec['r']} ctrl={int(spec.get('control', False))}"
    return key


def check_covered(spec):
    """A final task runs only at a cell its experiment's prediction lock names. The check hangs on the role alone, so a
    later change to required_locks cannot make it disappear: a final without its prediction lock is refused here too.
    The cell name holds experiment, condition and size."""
    name = PREDICTION[spec["exp"]]
    if spec["role"] != "final":
        return
    path = LOCKS / f"{name}.json"
    if not path.exists():
        raise PermissionError(f"final data need the prediction lock {name}")
    covers = json.loads(path.read_text()).get("covers", [])
    if cell_key(spec) not in covers:
        raise PermissionError(f"final data at {cell_key(spec)} need a prediction: {name} covers {sorted(covers)[:4]}"
                              f"{' ...' if len(covers) > 4 else ''}")


def verify_locks(names):
    """Each lock file must be registered with its current sha; quoted earlier locks must match."""
    rows = _rows(LOCKS / "REGISTRY.jsonl")
    out = {}
    for name in names:
        path = LOCKS / f"{name}.json"
        if not path.exists():
            raise PermissionError(f"lock {name} missing; final data refused")
        sha = file_sha(path)
        if not any(r["name"] == name and r["sha256"] == sha for r in rows):
            raise PermissionError(f"lock {name} sha {sha} not registered")
        check_lock_content(name)
        out[name] = sha
    for name, earlier_all in QUOTES.items():
        if name in out:
            body = json.loads((LOCKS / f"{name}.json").read_text())
            for earlier in earlier_all:
                current = out[earlier] if earlier in out else verify_locks((earlier,))[earlier]
                if body.get(f"{earlier}_sha256") != current:
                    raise PermissionError(f"{name} does not quote the registered {earlier} sha")
    if "A_PRED" in out and json.loads((LOCKS / "A_PRED.json").read_text()).get("query_registry_sha256") != \
            query_registry_sha():
        raise PermissionError("the query registry changed after A_PRED (a query after the prediction lock)")
    return out


def query_registry_sha():
    """sha256 of the query parent registry ('none' when no query ran); A_PRED quotes it, so every query precedes
    A_PRED by hash and a later query breaks every final."""
    f = ROOT / "registry" / "query_keys.jsonl"
    return file_sha(f) if f.exists() and f.stat().st_size else "none"    # a pre-created empty file is 'none'


# Every lock binds file contents by hash. A lock that carries a prediction also names the cells it predicts, and a
# final task is refused unless its own cell is named: freezing one cell must not open the rest.
LOCK_CONTENT = {"A_POLICY": ("files",), "A_PRED": ("files", "covers")}
PREDICTION = {"A": "A_PRED"}      # whose prediction is scored at a cell


def check_lock_content(name):
    """A lock is only as good as the content it binds. Each lock names the files it freezes with their sha256; the
    files must exist and still match, so a prediction cannot be written after the truth is opened. Prediction locks
    also list the conditions they cover, so an empty prediction cannot pass as one."""
    body = json.loads((LOCKS / f"{name}.json").read_text())
    for field in LOCK_CONTENT.get(name, ()):
        if field not in body:
            raise PermissionError(f"{name} must declare {field}")
    files = body.get("files")
    if not (isinstance(files, dict) and files):
        raise PermissionError(f"{name} must bind content: 'files' maps a path under the tree to its sha256")
    for rel, sha in sorted(files.items()):
        if not isinstance(rel, str) or rel.startswith("/") or ".." in Path(rel).parts:
            raise PermissionError(f"{name} file path must be relative to the tree and without '..': {rel}")
        path = ROOT / rel
        if not path.exists():
            raise PermissionError(f"{name} binds a file that does not exist: {rel}")
        if file_sha(path) != sha:
            raise PermissionError(f"{name} file changed after the lock: {rel}")
        if not path.read_bytes().strip():
            raise PermissionError(f"{name} binds an empty file: {rel} (a blank file freezes nothing)")
    if "covers" in LOCK_CONTENT.get(name, ()):
        covers = body.get("covers")
        if not (isinstance(covers, list) and covers):
            raise PermissionError(f"{name} must list the conditions it covers (non-empty 'covers')")
        bad = [c for c in covers if not (isinstance(c, str) and c.strip())]
        if bad:
            raise PermissionError(f"{name} covers must be cell names (non-empty text), got {bad[:3]}")
        check_predictions(name, body, covers)
    return body


PRED_FORMAT = "P4T-pred-v1"


A_DESIGN = True         # A's locks and tasks must be those of the frozen design (alock.py). A test may switch it off
#   in its sandbox; in the tree whose locks count it is always on


def a_design():
    return A_DESIGN or LOCKS.resolve() == (TRUE_ROOT / "locks").resolve()


def check_predictions(name, body, covers):
    """The prediction file a lock points to holds one row per covered cell, no more and no fewer, and every row carries a
    non-empty list of finite numbers. What the numbers mean is the scoring specification's business; this only makes
    an empty, partial or padded prediction impossible to lock."""
    rel = body.get("predictions")
    if not (isinstance(rel, str) and rel in body.get("files", {})):
        raise PermissionError(f"{name} must name its prediction file ('predictions', one of its bound 'files')")
    fmt = alock.PRED_V2 if name == "A_PRED" and a_design() else PRED_FORMAT
    try:
        pred = json.loads((ROOT / rel).read_text())
    except (OSError, ValueError) as e:
        raise PermissionError(f"{name} prediction file {rel} is not readable JSON: {e}")
    if not isinstance(pred, dict) or pred.get("format") != fmt or not isinstance(pred.get("rows"), list):
        raise PermissionError(f"{name} prediction file must be {{'format': '{fmt}', 'rows': [...]}}")
    cells = []
    for row in pred["rows"]:
        if not (isinstance(row, dict) and isinstance(row.get("cell"), str) and isinstance(row.get("values"), list)
                and row["values"]):
            raise PermissionError(f"{name} prediction rows are {{'cell': name, 'values': [numbers]}} with values")
        vals = row["values"]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
            raise PermissionError(f"{name} prediction of {row['cell']} holds a value that is not a finite number")
        cells.append(row["cell"])
    if len(cells) != len(set(cells)):
        raise PermissionError(f"{name} predicts a cell twice")
    if len(covers) != len(set(covers)):
        raise PermissionError(f"{name} covers a cell twice")
    if set(cells) != set(covers):
        miss, extra = sorted(set(covers) - set(cells)), sorted(set(cells) - set(covers))
        raise PermissionError(f"{name} predictions and covers differ: missing {miss[:3]}, not covered {extra[:3]}")


def register_lock(name):
    """Record the sha of a lock file once. A quoted earlier lock must already be registered and match."""
    if name not in LOCK_NAMES:
        raise ValueError(name)
    check_canonical("a lock's")         # the registry of the canonical tree only, under its canonical path
    path = LOCKS / f"{name}.json"
    reg = LOCKS / "REGISTRY.jsonl"
    # A_PRED is registered while the query registry is locked too, in the one order both paths
    # use (lock registry, then query registry), so no query row can be added between the check and the append.
    with_queries = name == "A_PRED"
    qlock = _Locked(ROOT / "registry" / "query_keys.jsonl") if with_queries else contextlib.nullcontext()
    with _Locked(reg):
        if with_queries:
            (ROOT / "registry").mkdir(parents=True, exist_ok=True)
        with qlock:
            rows = _rows(reg)
            if any(r["name"] == name for r in rows):
                raise PermissionError(f"lock {name} already registered")
            body = check_lock_content(name)
            for earlier in QUOTES.get(name, ()):
                if not any(r["name"] == earlier and r["sha256"] == body.get(f"{earlier}_sha256") for r in rows):
                    raise PermissionError(f"{name} must quote the registered {earlier} sha")
            if name == "A_POLICY":
                check_policy_body(body)
                if a_design():
                    alock.check_policy(body)
            if name == "A_PRED" and body.get("query_registry_sha256") != query_registry_sha():
                raise PermissionError("A_PRED must quote the current query registry sha (query_registry_sha256)")
            if name == "A_PRED" and a_design():
                alock.check_pred(body)
            sha = file_sha(path)
            _append(reg, [dict(name=name, sha256=sha, utc=time.strftime("%F %T", time.gmtime()))])
    return sha


def _int_list(v):
    """A strictly increasing, non-empty list of positive ints (bool is not an int here)."""
    return (isinstance(v, list) and len(v) > 0 and all(type(x) is int and x >= 1 for x in v)
            and all(a < b for a, b in zip(v, v[1:])))


_CELL_RE = re.compile(r"A (natural|disk|slab) T=(\S+) h=(\S+) L=(\d+) prep=(\S+) neq=(\d+)(?: r=(\d+) ctrl=([01]))?")


def _query_cell_name(k):
    """k is the cell_key of an A query arm (QUERY_KINDS) with finite T and h, rebuilt identically by cell_key"""
    m = _CELL_RE.fullmatch(k)
    if not m or (m[1] == "disk") != (m[7] is not None):
        return False
    try:
        T, h = float(m[2]), float(m[3])
    except ValueError:
        return False
    if not (math.isfinite(T) and math.isfinite(h) and T > 0):
        return False
    s = dict(exp="A", kind=m[1], T=T, h=h, L=int(m[4]), prep=m[5], n_eq=int(m[6]))
    if m[1] == "disk":
        s.update(r=int(m[7]), control=bool(int(m[8])))
    return cell_key(s) == k


def check_policy_body(body):
    """What A_POLICY must declare before it can be frozen: both query budgets as positive ints and the record schedules
    as {cell_key: strictly increasing positive ints}. A lock registered without them could never be replaced, so the
    check runs at registration."""
    for name in (QUERY_BUDGET, QUERY_BUDGET_BYTES):
        if not (type(body.get(name)) is int and body[name] > 0):
            raise PermissionError(f"A_POLICY must declare {name} as a positive integer")
    sched = body.get("schedules")
    if not (isinstance(sched, dict) and sched and all(isinstance(k, str) and k.startswith("A ") for k in sched)):
        raise PermissionError("A_POLICY must declare 'schedules' as a non-empty {A cell_key: block_times}")
    # each name must be the cell_key of a query arm, spelled as cell_key writes it
    bad = sorted(k for k in sched if not _query_cell_name(k))
    if bad:
        raise PermissionError(f"A_POLICY schedules name no A query cell: {bad[:3]}")
    bad = sorted(k for k, v in sched.items() if not _int_list(v))
    if bad:
        raise PermissionError(f"A_POLICY schedules must be strictly increasing positive integers: {bad[:3]}")


# The record schema of each kind: every array a kernel returns, and which of them are
# diagnostics. What an A policy may see is the same in every arm: the 2x2 block field at the declared sweeps.
# Outcomes (reversal time, disk decision, slab magnetisation) stay in the observation file because the
# scorer needs them; the harness of stage 2 hands a policy the observation arrays only and records which fields it
# read. An array that appears in neither list is a fault, not a silent addition to the observation file.
DISK_FIELDS = ("side", "exit_sweep", "wrap", "M_exit", "background_exit", "size_exit", "confirm_min", "confirm_max",
               "confirm_end", "occupancy_exit", "occ_confirm_min", "occ_confirm_max", "occ_confirm_end",
               "lineage_exit", "lin_confirm_min", "lin_confirm_max", "lin_confirm_end", "lineage_dead",
               "occ_grow_sweep", "lin_grow_sweep")
# the full-window series of a development disk, one value per series_stride sweeps. Order is
# the kernel's output order.
SERIES_FIELDS = ("ser_touch", "ser_touch_wrap", "ser_occ", "ser_ring", "ser_lineage", "ser_bg", "ser_M")
DETECT_FIELDS = ("detect_sweep", "detect_size", "detect_wrap")
RING_WIDTH = 2
DISK_GROW_MULT = 2
ARRAYS = {"natural": ("tau", "effective_sweeps", "prep_M", "M", "blocks", "sensor", "micro", "micro_block", "micro_j")
          + DETECT_FIELDS,
          "disk": DISK_FIELDS + ("prep_M", "blocks") + SERIES_FIELDS,
          "slab": ("M", "prep_M", "blocks"),
          "ab_ref": ("tau", "prep_M", "blocks")}
DIAG = {"natural": ("sensor", "micro", "micro_block", "micro_j", "M") + DETECT_FIELDS,
        "disk": DISK_FIELDS[3:] + SERIES_FIELDS,
        "slab": (),
        "ab_ref": ()}
# what a policy is handed (PUBLIC), what only the scorer reads (OUTCOME). With DIAG they partition ARRAYS. The disk
# decision (side, exit sweep, wrap) is the answer of a disk query, so it is public, like the survival mask the 255
# sentinel of the natural block field reveals. The reference path is truth only: nothing of it is public.
PUBLIC = {"natural": ("blocks",),
          "disk": ("blocks", "side", "exit_sweep", "wrap"),
          "slab": ("blocks",),
          "ab_ref": ()}
OUTCOME = {k: tuple(a for a in ARRAYS[k] if a not in PUBLIC[k] and a not in DIAG[k]) for k in ARRAYS}
OBS_KINDS = ("natural", "disk", "slab")     # the arms a policy queries: they must record the public block field


TRUE_ROOT = CANONICAL_HOME   # bound at import: redirecting CANONICAL_ROOT in a sandbox does not move it


ENTRIES = ("cpu", "gpu_natural")


def entry_of(spec):
    """The kernel entry that runs a spec, as runner.execute dispatches it (runner.is_gpu): natural paths on the GPU
    natural kernel, everything else on the CPU binary."""
    if spec["exp"] != "A":
        raise ValueError(f"exp {spec['exp']}")
    return "gpu_natural" if spec["kind"] == "natural" else "cpu"


def holdout_guard(specs, key=None, entry="cpu"):
    """A holdout condition, and any final or query, runs only under this tree's registered locks: by the
    frozen policy as a counted query, or as final truth. A sandbox, a copied tree or a test can never produce one,
    whatever its mock locks say. L=4 is exempt: its exact solution is known to everyone. Both kernel entries call
    this, so a direct call bypasses the contract but not this check. key is the stream key the kernel was handed: the
    family key on the GPU entry, the block stream key on the CPU entry. The two kernel entries (runner.run_cpu
    entry "cpu", gpu_kernel.run_natural "gpu_natural") call this."""
    if entry not in ENTRIES:
        raise ValueError(f"entry {entry!r}")
    family = entry != "cpu"
    for s in specs if isinstance(specs, list) else [specs]:
        if entry_of(s) != entry:
            raise PermissionError(f"a {s['exp']} {s['kind']} spec (device {s.get('device', 'cpu')}) does not run on "
                                  f"the {entry} entry but on {entry_of(s)}")
        # the role contract for every spec, so a value next to a holdout condition
        # (T=1.6+1e-9, which ab_holdout's tolerance does not catch) is refused on a direct call as in execute
        check_contract(s)
        # the full check runs for holdout conditions and for every final and query: a final at a target size is
        # scored truth too, and dev cannot reach target sizes, so a direct call must not either
        holdout = s["exp"] == "A" and ab_holdout(s["T"], s["h"])
        if not (holdout or s["role"] in TRUTH_ROLES):
            continue
        if holdout and s["role"] == "verify" and s["L"] == EXACT_L:
            continue
        what = f"a holdout condition (T={s['T']}, h={s['h']})" if holdout else f"a {s['role']} task"
        if LOCKS.resolve() != (TRUE_ROOT / "locks").resolve():
            raise PermissionError(f"{what} runs only under the tree's registered locks {TRUE_ROOT / 'locks'}, "
                                  f"not {LOCKS}")
        # a direct call of a kernel entry gets no further than runner.execute would. Everything
        # is derived again from the files on disk: the contract of the role, the registered locks (with their
        # content), the prediction and schedule rules, the stream key the kernel was handed, and the registered
        # parents of this task.
        need = check_contract(s)
        if not need:
            raise PermissionError(f"{what} needs registered locks")
        locks = verify_locks(need)
        check_covered(s)
        check_schedule(s)
        want = family_key(s, locks) if family else stream_key(s, locks=locks)
        if key != want:          # one key per entry: another key would be an unbudgeted sample
            raise PermissionError("the stream key handed to the kernel is not the key of this spec and entry under "
                                  "the registered locks")
        check_parents_registered(s)


def check_parents_registered(spec):
    """Every block key of a research spec has a registry row with its parameters that covers its parents [j0, j1)
    (runner.execute registers them before the kernel starts), registered under the code now running."""
    reg = ROOT / "registry" / f"{spec['role']}_keys.jsonl"
    with _Locked(reg):          # a concurrent append is never read half-written
        rows = _rows(reg)
    params = _params(spec)
    for key in block_keys(spec):
        if not any(r["key"] == key and r["params"] == params and r["j0"] <= spec["j0"] and spec["j1"] <= r["j1"]
                   and r.get("code_sha") == lib.IMPORTED["code_sha"] for r in rows):
            raise PermissionError(f"parents {key}[{spec['j0']},{spec['j1']}) are not registered for this task "
                                  "under this code")


def diag_arrays(spec):
    kind = spec["kind"]
    if kind not in DIAG:
        raise ValueError(f"kind {kind} has no declared record schema")
    return set(DIAG[kind])


# Arrays a kernel must always return. The record arrays (block field, sensor, micro snapshot) are required exactly
# when the spec asks for those records, and their record axis must have one entry per declared sweep.
REQUIRED_ARRAYS = {"natural": ("tau", "effective_sweeps", "prep_M", "M"),
                   "disk": DISK_FIELDS + ("prep_M",),
                   "slab": ("M", "prep_M"),
                   "ab_ref": ("tau", "prep_M")}
RECORD_AXIS = {"blocks": "block_times", "sensor": "sensor_times", "micro": "micro_times"}


def series_count(spec):
    ss = spec.get("series_stride", 0)
    return spec["window"] // ss if ss else 0


def ring_cells(spec):
    """Sites of the outer ring r < d <= r + ring_width around the box centre, the same rule as the kernel; None outside
    the disk series. Recorded in the observation meta."""
    if spec["kind"] != "disk" or not spec.get("series_stride", 0):
        return None
    L, r, rw = spec["L"], spec["r"], spec.get("ring_width", RING_WIDTH)
    return sum(1 for y in range(L) for x in range(L)
               if r * r < (x - L // 2) ** 2 + (y - L // 2) ** 2 <= (r + rw) ** 2)


def public_arrays(spec):
    return list(PUBLIC[spec["kind"]])


def check_arrays(spec, arrays):
    """The arrays a kernel returned are exactly the declared ones of its kind, none of the required ones is missing,
    and each record array carries one entry per sweep the spec declared. A renamed, new or missing array is a defect,
    not a silent change of what the observation file holds."""
    kind = spec["kind"]
    if kind not in ARRAYS:
        raise ValueError(f"kind {kind} has no declared record schema")
    known = set(ARRAYS[kind])
    unknown = sorted(set(arrays) - known)
    if unknown:
        raise ValueError(f"{kind} returned undeclared arrays {unknown}")
    absent = sorted(set(DIAG[kind]) - known)
    if absent:
        raise ValueError(f"diagnostic names {absent} are not arrays of {kind}")
    gone = sorted(n for n in REQUIRED_ARRAYS[kind] if n not in arrays)
    if gone:
        raise ValueError(f"{kind} did not return the required arrays {gone}")
    if kind == "disk":
        n_ser = series_count(spec)
        for name in SERIES_FIELDS:
            if n_ser and name not in arrays:
                raise ValueError(f"disk series of {n_ser} records returned no {name}")
            if not n_ser and name in arrays:
                raise ValueError(f"{name} returned by a decision run (series_stride 0)")
            if name in arrays and getattr(arrays[name], "shape", (0, 0))[1:] != (n_ser,):
                raise ValueError(f"{name} has shape {arrays[name].shape}, the spec declares {n_ser} series records")
    if kind == "natural":
        n_det = len(spec.get("detect_sizes", []))
        for name in DETECT_FIELDS:
            if n_det and name not in arrays:
                raise ValueError(f"natural path with detect_sizes returned no {name}")
            if not n_det and name in arrays:
                raise ValueError(f"{name} returned without detect_sizes")
            if name in arrays and getattr(arrays[name], "shape", (0, 0))[1:] != (n_det,):
                raise ValueError(f"{name} has shape {arrays[name].shape}, the spec declares {n_det} sizes")
    for name, field in RECORD_AXIS.items():
        want = len(spec.get(field, []))
        if name not in known:
            continue
        if want and name not in arrays:
            raise ValueError(f"{kind} declares {len(spec[field])} {field} but returned no {name}")
        if name in arrays:
            got = getattr(arrays[name], "shape", (0,))
            if len(got) < 2 or got[1] != want:
                raise ValueError(f"{name} has {got} records but the spec declares {want} {field}")


def nominal_updates(s):
    """Nominal spin updates of a spec (every parent for the whole window and preparation)."""
    check_physics(s)                 # a cost is computed only for a spec whose sweep counts are in range
    parents = (s["j1"] - s["j0"]) * s.get("n_blocks", 1)
    sweeps = s["window"] + (s.get("n_eq", 0) if s.get("prep", "aligned") == "eq_plus" else 0)
    if s["kind"] == "disk":
        sweeps += s.get("confirm", 0)
    updates = parents * s["L"] * s["L"] * sweeps
    if not (isinstance(updates, int) and updates >= 1):
        raise ValueError(f"nominal cost must be a positive integer, got {updates}")
    return updates


def obs_bytes(s):
    """Public-observation bytes of a spec: the block field at every declared sweep for every parent, plus the three int32
    decision fields of a disk."""
    check_physics(s)
    parents = (s["j1"] - s["j0"]) * s.get("n_blocks", 1)
    per = len(s.get("block_times", [])) * (s["L"] // 2) ** 2 + (12 if s["kind"] == "disk" else 0)
    return parents * per


def query_budget():
    """Both cost axes A_POLICY must declare: nominal spin updates and public-observation bytes."""
    body = json.loads((LOCKS / "A_POLICY.json").read_text())
    out = []
    for name in (QUERY_BUDGET, QUERY_BUDGET_BYTES):
        b = body.get(name)
        if not (isinstance(b, int) and not isinstance(b, bool) and b > 0):
            raise PermissionError(f"A_POLICY declares no {name} (positive integer); query refused")
        out.append(b)
    return tuple(out)



SCHEDULE_U = tuple(2.0 ** ((k - 6) / 2) for k in range(13))    # 13 points, 1/8 .. 8, ratio sqrt(2)


def schedule(tau_med, window):
    """Block-field record sweeps of a cell: round(tau_med * u_k), at least 1, without repeats, inside the window."""
    if not (tau_med > 0 and isinstance(window, int) and window >= 1):
        raise ValueError("schedule needs tau_med > 0 and an integer window >= 1")
    ts = sorted({max(1, int(round(tau_med * u))) for u in SCHEDULE_U})
    return [t for t in ts if t <= window]


def magnetisation(T):
    """Onsager spontaneous magnetisation of the square lattice (J = kB = 1)."""
    x = math.sinh(2.0 / T) ** -4
    return (1.0 - x) ** 0.125 if x < 1 else 0.0


def interface_tension(T):
    """Exact surface tension of an axis-parallel interface (Onsager): 2 + T ln tanh(1/T)."""
    return 2.0 + T * math.log(math.tanh(1.0 / T))


def critical_radius(T, h):
    """Critical droplet radius R_c = sigma / (2 m |h|)."""
    return interface_tension(T) / (2.0 * magnetisation(T) * abs(h))


def disk_allowed(r, L, grow_mult, ring_width=RING_WIDTH):
    """grow_mult is required: 1 for growth definition 1, DISK_GROW_MULT (definition 2) for the disks of the study."""
    return (r >= 2 and 2 * r + 2 <= L and grow_mult * 2 * round(math.pi * r * r) < L * L // 2
            and r + ring_width < L // 2)


def disk_radii(T, h, L, grow_mult, ratios=(0.7, 1.0, 1.4, 2.0, 3.0)):
    """For each target r/R_c the nearest integer radius and whether the box admits it (None if not)."""
    rc = critical_radius(T, h)
    out = []
    for q in ratios:
        r = int(round(q * rc))
        out.append(dict(target=q, r=r if disk_allowed(r, L, grow_mult) else None, ratio=r / rc, R_c=rc))
    return out


def _check_partition():
    for k in ARRAYS:
        parts = [set(PUBLIC[k]), set(OUTCOME[k]), set(DIAG[k])]
        if set().union(*parts) != set(ARRAYS[k]) or sum(map(len, parts)) != len(ARRAYS[k]):
            raise RuntimeError(f"PUBLIC, OUTCOME and DIAG of {k} do not partition its arrays")


_check_partition()


def _params(spec):
    return encode({k: v for k, v in canonical(spec).items() if k not in ("j0", "j1", "block", "n_blocks")}).decode()


def register_parents(spec, tid, code_sha, dry=False):
    """Research data (dev, query, final): each block key is used with one parameter set, and each parent (key, j) by
    one task id only, so no two outputs can hold the same trajectories (window, records and strides are not in the
    key). A query or final task id is bound to the code that first registered it; dev data may be regenerated by new
    code. Query cost accumulates against the budget declared in A_POLICY. Rows carry the UTC of registration.
    dry=True checks without writing (submission)."""
    role = spec["role"]
    if role not in DATA_ROLES:
        raise ValueError("only dev, query and final data are registered")
    reg = ROOT / "registry" / f"{role}_keys.jsonl"
    params = _params(spec)
    per_block = nominal_updates(dict(spec, n_blocks=1))
    bytes_block = obs_bytes(dict(spec, n_blocks=1))
    if not (isinstance(per_block, int) and per_block >= 1):
        raise PermissionError(f"a registered block must carry a positive cost, got {per_block}")
    # A_PRED is checked again inside the query registry's lock, which A_PRED's registration
    # also holds while it compares the registry sha and appends: validate saw no A_PRED, but it may have been
    # registered since. Either the query row comes first (and A_PRED's quoted sha no longer matches) or A_PRED does.
    with _Locked(reg):
        if role == "query" and any(r["name"] == "A_PRED" for r in _rows(LOCKS / "REGISTRY.jsonl")):
            raise PermissionError("queries end when A_PRED is registered")
        rows = _rows(reg)
        new = []
        for key in block_keys(spec):
            for r in rows:
                if r["key"] != key:
                    continue
                if r["params"] != params:
                    raise PermissionError(f"{role} key reused with other parameters: {key}")
                if r["task"] != tid and r["j0"] < spec["j1"] and spec["j0"] < r["j1"]:
                    raise PermissionError(f"{role} parents {key}[{spec['j0']},{spec['j1']}) already used by {r['task']}")
                if role != "dev" and r["task"] == tid and r.get("code_sha") != code_sha:
                    raise PermissionError(f"{role} task {tid} was registered under other code")
            if not any(r["key"] == key and r["task"] == tid for r in rows):
                new.append(dict(key=key, params=params, task=tid, j0=spec["j0"], j1=spec["j1"], code_sha=code_sha,
                                updates=per_block, obs_bytes=bytes_block, utc=time.strftime("%F %T", time.gmtime())))
        if role == "query" and new:
            budgets = query_budget()
            for axis, budget in zip(("updates", "obs_bytes"), budgets):
                used = sum(r.get(axis, 0) for r in rows)
                add = sum(r[axis] for r in new)
                if used + add > budget:
                    raise PermissionError(f"query budget exceeded on {axis}: {used} used + {add} new > {budget} "
                                          "declared in A_POLICY")
        if not dry:
            _append(reg, new)



import alock
