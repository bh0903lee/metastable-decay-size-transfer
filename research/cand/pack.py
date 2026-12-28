"""Training pack of the learned candidates: the valid block fields of the development data, one flat array
per (arm, T, |h|, L[, r]), read by memory map.

Usage (repository root, python): pack.py DATA_ROOT OUT_DIR [--procs 12]
                               pack.py --check OUT_DIR      compare every file with the hashes of pack.json
DATA_ROOT holds stage1/out and dd/out (results/a_dev) or 6_adev/out and 6_adev_dd/out (cluster queues).
OUT_DIR (new): <cell>.npy (rows, B, B) uint8, <cell>.npz (index), pack.json (inputs, shapes, hashes; written last).

Row = the field of one parent at one sweep t >= 1. Parent j owns rows start[j] .. start[j] + n[j] - 1 for t = 1 .. n[j];
the field at t = 0 is init. event[j] = what happens at sweep n[j] + 1: 0 unknown (end of the record), 1 reversal or growth,
2 shrinkage; the record has no field for that sweep. size[row], size0: down spins of the component of the planted disk.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "main")]
import lib                                                      # noqa: E402
import plan                                                     # noqa: E402
import runstore                                                 # noqa: E402
from verdict import build, component, planted                   # noqa: E402

TS, HS, LS, RADII = (1.8, 2.0), (0.14, 0.18, 0.24, 0.36), (24, 32, 48, 64), (4, 6, 8, 10)
PARENTS = dict(natural=2048, slab=1024, disk=2048)
EQ_DISK_RUNS_CODE = "20d153cfd004f337cddd13f006b106a46d922403fd661dd4bc9245f398dd9760"   # runner code_sha of the development runs with equilibrated starts and disc control
ALIGNED_RUNS_CODE = "ebc039fcd09d9757010ad625da8d73a7cc4ab1fb56cfec7fb859604f894eb9e7"   # runner code_sha of the aligned-start development runs


def name(arm, T, h, L, r=None):
    return f"{arm}_T{T}_h{h}_L{L}" + (f"_r{r}" if r else "")


def wanted():
    out = [name(a, T, h, L) for a in ("natural", "slab") for T in TS for h in HS for L in LS]
    return sorted(out + [name("disk", T, h, L, r) for T in TS for h in HS for L in LS for r in RADII if plan.disk_allowed(r, L, 2)])


def slab0(L):
    f = np.zeros((L // 2, L // 2), np.uint8)
    f[:, :L // 4] = 4                                           # x < L / 2 down, x along the last axis
    return f


def select(q):
    """Name of the pack entry of a task spec, or None."""
    if q["role"] != "dev" or q["prep"] != "aligned" or q["tag"] not in ("", "dec") or q["block"] != 0:
        return None
    if q["kind"] == "disk":
        return name("disk", q["T"], -q["h"], q["L"], q["r"]) if q["tag"] == "dec" and not q["control"] and q["r"] in RADII else None
    return name(q["kind"], q["T"], -q["h"], q["L"]) if q["kind"] in ("natural", "slab") and q["tag"] == "" else None


def lengths(arm, a, K):
    """n[j] (recorded sweeps before the event) and event[j]."""
    if arm == "slab":
        return np.full(len(a["M"]), K), np.zeros(len(a["M"]), int)
    e = (a["tau"] if arm == "natural" else a["exit_sweep"]).astype(np.int64)
    e = np.where(e < 1, K + 2, e)                               # no event inside the window
    kind = np.ones(len(e), int) if arm == "natural" else np.where(a["side"] > 0, 1, 2)
    return np.minimum(e - 1, K), np.where(e <= K + 1, kind, 0)


def one(job):
    path, out, so = job
    with np.load(path, allow_pickle=False) as z:
        if select(json.loads(bytes(z["_meta"]).decode())["spec"]) is None:
            return None
    a, m = lib.load_npz(path)
    q = m["spec"]
    nm, arm, L, K = select(q), q["kind"], q["L"], a["blocks"].shape[1]
    if not (q["block_times"][:K] == list(range(1, K + 1)) and q["j0"] == 0 and len(a["blocks"]) == PARENTS[arm]
            and m["code"]["code_sha"] in (ALIGNED_RUNS_CODE, EQ_DISK_RUNS_CODE) and q["n_eq"] == 0):
        raise SystemExit(f"unexpected file {path}")
    n, event = lengths(arm, a, K)
    bl = a["blocks"]
    inside = np.arange(K)[None] < n[:, None]
    init = np.zeros(bl.shape[2:], np.uint8) if arm == "natural" else slab0(L) if arm == "slab" else planted(L, q["r"])
    f = bl[inside]                                              # parents in order, sweeps in order
    if f.max(initial=0) > 4 or ((event > 0) & (n < K) & (bl[np.arange(len(n)), np.minimum(n, K - 1)].min((1, 2)) != 255)).any():
        raise SystemExit(f"{path}: markers and event times disagree")
    idx = dict(start=np.concatenate([[0], np.cumsum(n)[:-1]]), n=n, event=event, init=init, down=f.sum((1, 2), dtype=np.int64))
    if arm == "disk":
        idx.update(size=component(so, f, init > 0)[:, 0], size0=component(so, init[None], init > 0)[0, 0])
    np.save(out / f"{nm}.npy", f)
    np.savez(out / f"{nm}.npz", **idx)
    return nm, dict(source=Path(path).name, content_sha256=m["content_sha256"], rows=len(f), sweeps=K,
                    sha256={s: runstore.sha(out / f"{nm}.{s}") for s in ("npy", "npz")})


def check(out):
    j = json.loads((Path(out) / "pack.json").read_text())["cells"]
    if sorted(j) != wanted():
        raise SystemExit("cells are missing")
    for nm, q in j.items():
        for s, h in q["sha256"].items():
            if runstore.sha(Path(out) / f"{nm}.{s}") != h:
                raise SystemExit(f"{nm}.{s} differs from pack.json")
    print("ok", len(j), "cells, pack.json", runstore.sha(Path(out) / "pack.json"))


def main():
    if sys.argv[1:2] == ["--check"] and len(sys.argv) == 3:
        return check(sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    sets = [p for p in ("stage1/out", "dd/out", "6_adev/out", "6_adev_dd/out") if (d / p).is_dir()]
    if len(sets) != 2:
        raise SystemExit(f"expected two data sets under {d}, found {sets}")
    out.mkdir(parents=True)
    build(out / "libcomponent.so")
    files = [str(f) for s in sets for f in sorted((d / s).glob("*.npz")) if not f.name.endswith(".diag.npz")]
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as p:
        got = [x for x in p.map(one, [(f, out, out / "libcomponent.so") for f in files]) if x]
    if sorted(x[0] for x in got) != wanted():
        raise SystemExit("cells are missing or doubled")
    here = Path(__file__).resolve()
    runstore.put_json(out / "pack.json", dict(cells=dict(sorted(got)), code={k: runstore.sha(here.with_name(k)) for k in (
        "pack.py", "verdict.py", "component.cpp")}))
    print("done", len(got), "cells", sum(x[1]["rows"] for x in got), "rows")


if __name__ == "__main__":
    main()
