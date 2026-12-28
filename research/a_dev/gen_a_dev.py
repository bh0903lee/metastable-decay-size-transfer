"""A dev task generator. Writes one task JSON per file and a manifest; registers nothing.

Usage: python research/a_dev/gen_a_dev.py OUTDIR [--arms N,S,DS,DD] [--preps aligned]
Run from the repository root. Only plan.py pure functions are imported (no registry access).
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "main"))
import plan  # noqa: E402

TS = (1.8, 2.0)
HS = (0.14, 0.18, 0.24, 0.36)
LS = (24, 32, 48, 64)
DETECT = dict(detect_sizes=[8, 16, 32, 64], detect_stride=1, detect_subset=512)
N_EQ = 256
PILOT_TAU = {0.14: {24: 520, 32: 325, 48: 275}, 0.18: {24: 153, 32: 143, 48: 136},
             0.24: {24: 68, 32: 66}, 0.36: {24: 29, 32: 29}}                         # T=1.8 pilot medians
PILOT_V = {0.14: 0.115, 0.18: 0.151, 0.24: 0.203, 0.36: 0.323}                       # T=1.8 pilot slab speeds
DS_HS, DS_LS = (0.14, 0.18, 0.24), (24, 48)
DD_RS = (2, 3, 4, 6, 8, 10)
DD_CONFIRM = 16


def p2(x):
    return 2 ** math.ceil(math.log2(x))


def tau_ref(h, L):
    """Pilot median at the largest measured size <= L (medians do not grow with L): an upper bound, also for T=2.0."""
    d = PILOT_TAU[h]
    return d[max(l for l in d if l <= L)]


def natural(T, h, L, prep, block):
    tr = tau_ref(h, L)
    W = p2(16 * tr)
    bt = list(range(1, min(W, p2(2 * tr)) + 1)) if block == 0 else [2 ** k for k in range(40) if 2 ** k <= W]
    s = dict(exp="A", kind="natural", role="dev", T=T, h=-h, L=L, prep=prep, n_eq=N_EQ if prep == "eq_plus" else 0,
             block=block, n_blocks=1, j0=0, j1=plan.BLOCK_PARENTS, window=W, m_stride=max(1, W // 1024),
             block_times=bt, tag="", **DETECT)
    # aligned before eq_plus, then T=2.0 first, then L=64 first within a temperature
    s["priority"] = (200 if prep == "aligned" else 0) + (100 if T == 2.0 else 0) + (10 if L == 64 else 0)
    return s


def slab(T, h, L, tag=""):
    W = p2(2 * L / (4 * PILOT_V[h] / 2))
    return dict(exp="A", kind="slab", role="dev", T=T, h=-h, L=L, prep="aligned", n_eq=0, block=0, j0=0, j1=1024,
                window=W, block_times=list(range(1, W + 1)), tag=tag)


def disk_series(T, h, L, r, control, block=0, j0=0, j1=1024):
    W = max(1024, p2(2 * tau_ref(h, L)))
    return dict(exp="A", kind="disk", role="dev", T=T, h=-h, L=L, r=r, control=control, confirm=16, series_stride=1,
                ring_width=2, prep="aligned", n_eq=0, block=block, j0=j0, j1=j1, window=W,
                block_times=list(range(1, 257)), tag="ser")


def disk_decision(T, h, L, r, control):
    """DD: decision mode with the frozen definition P1x2. Window: max(2048, 2^ceil(log2(4 tau_ref))); a decision run
    stops at its decision, so the window only bounds the undecided (censored) parents. It is at least 16 x the largest
    DS P1x2 median decision time (88 sweeps)."""
    W = max(2048, p2(4 * tau_ref(h, L)))
    return dict(exp="A", kind="disk", role="dev", T=T, h=-h, L=L, r=r, control=control, confirm=DD_CONFIRM,
                series_stride=0, ring_width=2, grow_mult=plan.DISK_GROW_MULT, prep="aligned", n_eq=0, block=0, j0=0,
                j1=2048, window=W, block_times=list(range(1, 257)), tag="dec")


def build(arms, preps, ds_parents=(0, 0, 1024), slab_tag=""):
    out = []
    for T in TS:
        for h in HS:
            for L in LS:
                if "N" in arms:
                    out += [natural(T, h, L, p, b) for p in preps for b in (0, 1)]
                if "S" in arms:
                    out.append(slab(T, h, L, slab_tag))
                if "DS" in arms and h in DS_HS and L in DS_LS:
                    rs = sorted({d["r"] for d in plan.disk_radii(T, -h, L, 1) if d["r"] is not None})
                    out += [disk_series(T, h, L, r, c, *ds_parents) for r in rs for c in (False, True)]
                if "DD" in arms:
                    rs = [r for r in DD_RS if plan.disk_allowed(r, L, plan.DISK_GROW_MULT)]
                    out += [disk_decision(T, h, L, r, c) for r in rs for c in (False, True)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--arms", default="N,S,DS")
    ap.add_argument("--preps", default="aligned")
    ap.add_argument("--ds-parents", default="0,0,1024", help="block,j0,j1 of the DS tasks")
    ap.add_argument("--slab-tag", default="", help="tag of the S tasks; a new tag gives new parents")
    a = ap.parse_args()
    tasks = build(set(a.arms.split(",")), a.preps.split(","), tuple(int(x) for x in a.ds_parents.split(",")), a.slab_tag)
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=False)
    keys = set()
    man = []
    for s in tasks:
        body = {k: v for k, v in s.items() if k != "priority"}
        plan.check_physics(body)
        plan.check_obs(body)
        k = plan.stream_key(body)
        if k in keys:
            raise SystemExit(f"duplicate key {k}")
        keys.add(k)
        name = f"{len(man):03d}.json"
        (od / name).write_text(json.dumps(s, indent=1, sort_keys=True))
        man.append(dict(file=name, kind=s["kind"], cell=plan.cell_key(body), key=k, window=s["window"],
                        n_times=len(s["block_times"]), parents=s["j1"] - s["j0"], priority=s.get("priority", 0)))
    (od / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    files = sorted(p.name for p in od.glob("*.json"))
    (od / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((od / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    by = {}
    for m in man:
        by[m["kind"]] = by.get(m["kind"], 0) + 1
    print(len(man), "tasks", by)


if __name__ == "__main__":
    main()
