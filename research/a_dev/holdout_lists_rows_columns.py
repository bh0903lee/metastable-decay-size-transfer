"""Addition to holdout_lists_measures.py: where the gain of the list of seven comes from. It replaces nothing in lists_measures.json.

Usage (repository root, python, CPU, CUDA_VISIBLE_DEVICES= ):
  holdout_lists_rows_columns.py OUT        reads OUT/lists_measures.json and OUT/cells/*.npz (both unchanged), writes OUT/lists_rows_columns.json

Nothing is simulated or fitted. The choices use the counts of the small-system data and the frozen curves only (as holdout_lists_measures.choices);
the reference curves enter only through the stored losses of the frozen curves in OUT/cells (scoring).

1. rows x columns. The main choice takes the curve with the smallest expected loss sum_b w_b D[a, b]. The curves a that can be chosen are the
   rows, the curves b that receive posterior weight are the columns. lists_measures.json has rows = columns (list:five, list:five+K2K3).
   Here the two are separated: rows in {five, seven} x columns in {five, seven}, order 1-5, K2, K3, equal prior weight within the columns,
   ties to the first row. Keys r5c5, r7c5, r5c7, r7c7. r5c5 and r7c7 must repeat list:five and list:five+K2K3 of holdout_lists_measures.py.
   Loss of a choice = the stored loss of the chosen frozen curve in that case (mean of the two halves of the reference trajectories).
   Average: replicates, then the four target sizes of a condition, then the seven conditions, then the three data budgets.
   Question: does the loss fall because a theory curve can be chosen, or because the weights move to a theory curve?
2. list:five+K2K3 - list:K2K3 with its 95% interval, from the stored resamples of OUT/cells: the two methods are subtracted within the
   same draw, averaged as above, and the 2.5 and 97.5 percentiles are taken (the recipe of policy_score.Group.diff). It must repeat the
   value stored in lists_measures.json (the ends of the interval within 1e-6: the stored ones were summed in single precision, these in double).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import numpy as np                                              # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_lists_measures as h3                                   # noqa: E402
from holdout_lists_measures import P, SEVEN, h2                       # noqa: E402

LISTS_MEASURES_SHA = "126d19ea9cf23eeeb8f9bd54ee54461643cbb250da66f3074b83f744deb811d4"   # the lists_measures.json this file adds to
GRID = {"r5c5": (5, 5), "r7c5": (7, 5), "r5c7": (5, 7), "r7c7": (7, 7)}       # key: (rows that can be chosen, columns with weight)
SAME = {"r5c5": "list:five", "r7c7": "list:five+K2K3"}                        # must repeat these lists of holdout_lists_measures.py
PAIR = ("list:five+K2K3", "list:K2K3")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


def need(ok, text):
    if not ok:
        raise SystemExit("holdout_lists_rows_columns: " + text)


def main(out):
    q3f = out / "lists_measures.json"
    need(sha(q3f) == LISTS_MEASURES_SHA, "another lists_measures.json")
    q3 = json.loads(q3f.read_text())
    need(q3["stamp"]["script"] == sha(h3.__file__) and q3["order"] == list(SEVEN), "lists_measures.json is not of this holdout_lists_measures.py")
    t, r, buy = h2.load()
    nb, pools = len(t["budgets"]), t["pools"]
    need(q3["stamp"]["result"] == sha(h2.S / "result.json") and q3["budgets"] == list(t["budgets"]), "lists_measures.json belongs to another result")

    cond, diff, used, theory = {}, {}, {}, {k: [] for k in GRID}
    for o in buy:
        F, sizes = h2.fits(o, t), list(o["bt"])
        q = {L: np.array([P.shares(np.array(o["cells"][L]["S"][k]), o["cells"][L]["times"], o["bt"][L]) for k in SEVEN]) for L in sizes}
        ll = np.array([[P.loglik(q, x["n"], P.EPS) for x in row] for row in F])          # [budget, replicate, curve]
        need(ll.shape == (nb, pools, len(SEVEN)), o["tag"] + ": shape of the likelihoods")
        old = h3.choices(o, t)                                                          # checks the saved likelihood and the saved main choice
        big = sorted(L for L in o["cells"] if L >= 96)
        need(len(big) == 4, o["tag"] + ": four target sizes expected")
        per, dr = {k: [] for k in GRID}, []
        for L in big:
            x = o["cells"][L]
            D = P.losses(np.array([np.interp(np.arange(x["W"]), x["times"], np.array(x["S"][k])) for k in SEVEN]))
            f = out / f"cells/{o['tag']}_L{L}.npz"
            used["cells/" + f.name] = sha(f)
            need(used["cells/" + f.name] == q3["files"]["cells/" + f.name], f.name + " is not the file of lists_measures.json")
            with np.load(f) as z:
                names, point, draws = [str(k) for k in z["names"]], z["point"], z["draws"]
            need(all(np.ptp(point[names.index(k)]) == 0 for k in SEVEN), f.name + ": the loss of a frozen curve depends on the budget")
            loss = np.array([point[names.index(k)][0] for k in SEVEN])                  # stored loss of each frozen curve in this case
            for key, (rows, cols) in GRID.items():
                w = np.exp(ll[..., :cols] - ll[..., :cols].max(-1, keepdims=True))
                w /= w.sum(-1, keepdims=True)                                           # equal prior within the columns
                pick = np.argmin(np.einsum("ab,npb->npa", D[:rows, :cols], w), axis=-1) # [budget, replicate]; ties to the first row
                if key in SAME:
                    need((pick == old[SAME[key]][L]).all(), f"{o['tag']} L{L}: {key} does not repeat {SAME[key]}")
                    need(np.allclose(loss[pick].mean(1), point[names.index(SAME[key])], atol=1e-9, rtol=1e-9), f"{o['tag']} L{L}: {key} does not repeat the stored loss")
                per[key].append(loss[pick].mean(1))                                     # [budget]
                theory[key].append(float((pick >= 5).mean()))
            dr.append(draws[:, names.index(PAIR[0])].astype(float) - draws[:, names.index(PAIR[1])].astype(float))   # [draw, budget], same draw
            diff.setdefault("point", []).append(point[names.index(PAIR[0])].astype(float) - point[names.index(PAIR[1])].astype(float))
        cond[o["tag"]] = {k: np.mean(v, 0) for k, v in per.items()}                     # sizes of a condition, [budget]
        diff.setdefault("draws", []).append(np.mean(dr, 0))
    need(len(cond) == 7 and len(used) == 28, "7 conditions and 28 cases expected")

    grid = {k: np.mean([cond[c][k] for c in cond], 0) for k in GRID}                    # conditions, [budget]
    G = q3["loss"]
    for key, name in SAME.items():
        need(abs(grid[key].mean() - G[name if name != "list:five" else "pick:main"]["all"]) < 1e-9, key + ": the loss of lists_measures.json is not repeated")
    point = float(np.mean(np.reshape(diff["point"], (7, 4, nb)).mean(1), 0).mean())
    d = np.mean(diff["draws"], 0).mean(1)                                               # [draw]: conditions, then budgets
    lo, hi = (float(x) for x in np.percentile(d, [2.5, 97.5]))
    y = q3["difference"][f"{PAIR[0]} - {PAIR[1]}"]
    need(abs(point - y["value"]) < 1e-9 and np.allclose([lo, hi], y["interval95"], atol=1e-6, rtol=0), "the stored difference of lists_measures.json is not repeated")   # stored ends were summed in float32
    v = dict(note="addition to lists_measures.json; choices from the small-system counts and the frozen curves only, the reference curves score",
             budgets=list(t["budgets"]), order=list(SEVEN), rows_columns={k: dict(rows=a, columns=b) for k, (a, b) in GRID.items()},
             loss={k: dict(all=float(x.mean()), budgets=[float(a) for a in x]) for k, x in grid.items()},
             condition={c: {k: dict(all=float(x.mean()), budgets=[float(a) for a in x]) for k, x in v_.items()} for c, v_ in cond.items()},
             share_theory_chosen={k: float(np.mean(x)) for k, x in theory.items()},
             difference={f"{PAIR[0]} - {PAIR[1]}": dict(value=point, interval95=[lo, hi], draws=int(d.size))},
             stamp=dict(script=sha(__file__), lists_measures_script=sha(h3.__file__), lists_measures=LISTS_MEASURES_SHA, tables=sha(h2.TABLES), result=sha(h2.S / "result.json")),
             files=dict(sorted(used.items())))
    f = out / "lists_rows_columns.json"
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(v, indent=1, allow_nan=False) + "\n")
    tmp.replace(f)
    for k, x in v["loss"].items():
        print(k, f"{x['all']:.5f}", "theory chosen", f"{v['share_theory_chosen'][k]:.4f}")
    print(f"{PAIR[0]} - {PAIR[1]}", f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("written", f, sha(f))


if __name__ == "__main__":
    need(len(sys.argv) == 2, __doc__)
    main(Path(sys.argv[1]))
