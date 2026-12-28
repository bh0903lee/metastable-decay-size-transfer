"""Score the stored predictions again from the released files and compare with results/a_final/score_copy/result.json.

Usage (repository root, CPU only):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B scripts/rescore.py OUT_DIR [--jobs 4] [--main-only] [--resume]

Inputs: results/a_policy/frozen/tables.json (curves of the five fixed predictors and of the theory, scoring windows,
record times and data budgets), results/a_query/work/pred_<condition>.npz and .json (the curves that selection, the
refits and the measured L = 64 curve gave from the small-system data), results/a_final/score_copy/truth.npz (reversal
times of the reference trajectories, two halves of 16384 per case). The scoring functions are those of
research/cand/policy_score.py (cell() and summary()), called directly.

Input checks: every input file must have the sha256 that MANIFEST.sha256 lists; the sha256 that result.json records for
the tables and the truth must be those of the files as run (RELEASE_EDITS.tsv maps an edited file to its original
sha256); every prediction file must have the sha256 that its .json records. The checks of the original run that tie the
inputs to registered lock files are not repeated (the lock and registry files are not part of the repository), and the
stamp that result.json carries is used as is.

OUT_DIR must be empty or new; with --resume the case files already in OUT_DIR are kept when they were made from the same
truth file, stamp and scoring code. OUT_DIR receives one npz per case (point losses and 2000 resamples) and result.json.
With --main-only only the 28 holdout cases at L >= 96 are scored and only the main group is compared; otherwise all 88
cases are scored and every group of result.json is compared. Compared are the average losses and the paired differences
with their 95% intervals (absolute tolerance 1e-9; a missing or non-finite value counts as different).
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/cand"))
import policy_apply as ap_                                      # noqa: E402
import policy_score as ps                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
from policy import c                                            # noqa: E402

TABLES = ROOT / "results/a_policy/frozen/tables.json"
WORK = ROOT / "results/a_query/work"
TRUTH = ROOT / "results/a_final/score_copy/truth.npz"
RESULT = ROOT / "results/a_final/score_copy/result.json"
TOL = 1e-9


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def check_inputs(old):
    """Released inputs against MANIFEST.sha256, and the tables and truth against the sha256 that result.json records."""
    listed = dict(x.split(None, 1)[::-1] for x in (ROOT / "MANIFEST.sha256").read_text().splitlines() if x.strip())
    edits = {}
    for row in (ROOT / "RELEASE_EDITS.tsv").read_text().splitlines()[1:]:
        path, original, released = row.split("\t")[:3]
        edits[path] = (original, released)
    files = [TABLES, TRUTH, RESULT] + sorted(WORK.glob("pred_*.npz")) + sorted(WORK.glob("pred_*.json"))
    for f in files:
        rel = str(f.relative_to(ROOT))
        if listed.get(rel) != sha(f):
            raise SystemExit(f"{rel} does not have the sha256 that MANIFEST.sha256 lists")
    for f, recorded in ((TABLES, old["stamp"]["tables"]), (TRUTH, old["truth"])):
        rel = str(f.relative_to(ROOT))
        original = edits[rel][0] if rel in edits else sha(f)
        if rel in edits and edits[rel][1] != sha(f):
            raise SystemExit(f"{rel} is not the released file that RELEASE_EDITS.tsv describes")
        if original != recorded:
            raise SystemExit(f"{rel}: result.json was scored with another file")


def one_cell(args):
    tag, L, out, want = args
    tables = pt.load(TABLES)
    one = next(o for o in tables["conditions"] if o["tag"] == tag)
    pred, npz = None, ""
    if "parents" in one:
        info = ap_.same(WORK / f"pred_{tag}.json", want)
        if c.sha(WORK / f"pred_{tag}.npz") != info["npz"]:
            raise SystemExit(f"{tag}: the prediction file differs from the one recorded")
        npz = info["npz"]
        with np.load(WORK / f"pred_{tag}.npz") as z:
            pred = {k: z[k] for k in z.files if k.endswith(f"L{L}")}
    with np.load(TRUTH) as z:
        tau = z[f"{tag}_L{L}"]
    r = ps.cell(one, L, tau, pred, tables["budgets"], tables["pools"])
    part = Path(out) / f"{tag}_L{L}.part.npz"                  # written under another name, then renamed: an
    np.savez_compressed(part, **r, stamp=json.dumps(want, sort_keys=True), script=c.sha(ps.__file__),
                        truth=c.sha(TRUTH), npz=npz, frozen="")   # interrupted run leaves no truncated case file
    os.replace(part, Path(out) / f"{tag}_L{L}.npz")
    return f"{tag}_L{L}"


def kept(f, want):
    """A case file of an earlier run is kept only when it was made from the same truth file, stamp and scoring code;
    None when it cannot be read (it is then computed again)."""
    try:
        with np.load(f) as z:
            return (z["truth"].item() == c.sha(TRUTH) and z["stamp"].item() == json.dumps(want, sort_keys=True)
                    and z["script"].item() == c.sha(ps.__file__))
    except Exception:
        return None


def same(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.abs(a - b) <= TOL))


def compare(new, old, groups):
    """Average losses (a number, or {'all': number, 'budgets': [one per data budget]}) and paired differences (value,
    interval95 and verdict, for all budgets together and, where stored, per budget) of each group."""
    bad, n = [], 0

    def check(where, want, got):
        nonlocal n
        n += 1
        if isinstance(want, str):
            ok = got == want
        else:
            try:
                ok = got is not None and same(got, want)
            except (TypeError, ValueError):
                ok = False
        if not ok:
            bad.append((*where, want, got))

    for g in groups:
        G = new["groups"].get(g, {})
        for k, v in old["groups"][g]["loss"].items():
            got = G.get("loss", {}).get(k)
            if isinstance(v, dict):
                for f in v:
                    check((g, f"loss.{f}", k), v[f], got.get(f) if isinstance(got, dict) else None)
            else:
                check((g, "loss", k), v, None if isinstance(got, dict) else got)
        for k, v in old["groups"][g].get("difference", {}).items():
            got = G.get("difference", {}).get(k, {})
            for f in ("value", "interval95", "verdict"):
                check((g, f, k), v[f], got.get(f))
            for i, b in enumerate(v.get("budgets", [])):
                gb = got.get("budgets", [])
                gb = gb[i] if i < len(gb) else {}
                for f in ("value", "interval95", "verdict"):
                    check((g, f"budgets[{i}].{f}", k), b[f], gb.get(f))
    return n, bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()) and not a.resume:
        raise SystemExit(f"{a.out} is not empty (use a new directory, or --resume to keep its case files)")
    a.out.mkdir(parents=True, exist_ok=True)
    old = json.loads(RESULT.read_text())
    want = old["stamp"]                                         # the stamp of the original run (sha256 of the tables and code as run)
    check_inputs(old)
    tables = pt.load(TABLES)
    if a.main_only:
        for o in tables["conditions"]:
            o["cells"] = {L: x for L, x in o["cells"].items() if "parents" in o and L >= 96}
        tables["conditions"] = [o for o in tables["conditions"] if o["cells"]]
        tables["what"] = "main only"
    todo = []
    for f in a.out.glob("*.part.npz"):
        f.unlink()
    for o in tables["conditions"]:
        for L in o["cells"]:
            f = a.out / f"{o['tag']}_L{L}.npz"
            if f.exists() and kept(f, want) is None:
                f.unlink()
            if f.exists() and not kept(f, want):
                raise SystemExit(f"{f} was made from another truth file, stamp or scoring code")
            if not f.exists():
                todo.append((o["tag"], L, str(a.out), want))
    with ProcessPoolExecutor(a.jobs) as ex:
        for name in ex.map(one_cell, todo):
            print(name, flush=True)
    new = ps.summary(tables, WORK, a.out, want, "")
    (a.out / "result.json").write_text(json.dumps(new, indent=1, default=float) + "\n")
    groups = ["main"] if a.main_only else list(old["groups"])
    n, bad = compare(new, old, groups)
    for b in bad:
        print("DIFFERENT", *b)
    print(f"groups {groups}: {n - len(bad)} of {n} losses and differences equal to result.json")
    raise SystemExit(1 if bad or not n else 0)
