"""Recompute the point values of the further analyses from the released files (CPU, numpy only, about one minute).

Usage (repository root):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B scripts/check_further.py

1. Two further conditions (T = 1.8, |h| = 0.08 and 0.07; Table 2, Table S10, Section S16), results/a_final/new_conditions/:
   point losses at the target sizes of all methods, oracle selection included, from the stored curves (pred_<tag>.npz) and the reference reversal times
   (truth.npz), per condition and data budget, and the paired differences; ratios of the mean reversal times at all eight
   sizes; scaled means of the reference, their ratios to the scaling curve and shape ratios R of the reference (scaled.json).
   Intervals and the points of the simulators and of the NG model in Fig. 4 are not recomputed.
2. Seven test conditions, results/a_final/further/: shape ratios R of the reference (distribution_shape.json) from
   score_copy/truth.npz; the losses of the two refits that one_droplet.json repeats, against score_copy/result.json.
The loss is the mean over the two halves of the reference of sum_t |S_pred(t) - S_ref(t)| / sum_t S_ref(t), 0 <= t < W.
Printed: what, recomputed value, stored value, agreement (|a - b| <= 1e-9 max(1, |b|)). Exit code 1 when a value differs.
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEW, FUR = ROOT / "results/a_final/new_conditions", ROOT / "results/a_final/further"
SMALL, BIG = (24, 32, 48, 64), (96, 128, 192, 256)
CURVES = ["1", "2", "3", "4", "5", "KJMA", "K2", "K3", *(f"{k}s{s}" for k in "45" for s in range(3))]      # rows of curves_L<L>
MADE = ("pick:main", "pick:seven", "R1", "R2", "one:R1", "one:R2", "scale:3", "scale:K3", "scale:5", "measured")
FIXED = [k for k in CURVES if k != "KJMA"]
TOL = 1e-9
n_all, bad = 0, []
read = lambda p: json.loads(p.read_text())


def same(what, got, stored):
    global n_all
    a, b = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(stored, float))
    ok = a.shape == b.shape and bool(np.all(np.abs(a - b) <= TOL * np.maximum(1.0, np.abs(b))))
    n_all += 1
    if not ok:
        bad.append(what)
    show = lambda z: ", ".join(f"{y:.6g}" for y in z.ravel()[:4])
    print(f"{'ok  ' if ok else 'DIFF'} | {what} | {show(a)} | {show(b)}")


def survival(tau, W):
    """S(t) = share of trajectories with tau > t, t = 0 ... W - 1."""
    return 1 - np.cumsum(np.bincount(np.minimum(tau, W), minlength=W + 1))[:W] / len(tau)


def shape(tau, W):
    """R = (Q50 - Q10) / (Q90 - Q50); the distribution function is interpolated linearly between whole sweeps. nan when Q90 lies outside of the window."""
    F = np.concatenate([[0.0], np.cumsum(np.bincount(np.minimum(tau, W + 1), minlength=W + 2))[1:W + 1] / len(tau)])
    if F[-1] < 0.9:
        return math.nan
    q = []
    for p in (0.1, 0.5, 0.9):
        k = int(np.searchsorted(F, p - 1e-12))
        q.append(k - (F[k] - p) / (F[k] - F[k - 1]))
    return (q[1] - q[0]) / (q[2] - q[1])


def new_conditions():
    res, rows = read(NEW / "result.json"), {(r["tag"], r["L"]): r for r in read(NEW / "scaled.json")["rows"]}
    g = read(ROOT / "results/a_final/scaling/ng_scaling_curve.json")["points"]
    line = lambda x: math.exp(np.interp(math.log(x), np.log([p["x"] for p in g]), np.log([p["mean"] for p in g])))
    truth, per = np.load(NEW / "truth.npz"), {}
    for tag in ("T1.8_h0.08", "T1.8_h0.07"):
        table, info, pred = read(NEW / f"table_{tag}.json"), read(NEW / f"info_{tag}.json"), np.load(NEW / f"pred_{tag}.npz")
        I = float(np.median([y["R2"]["I"] for y in info["fits"][2]]))                          # medians over the replicates, N = 4096
        td, v = float(np.median([y["R2"]["t_i"] for y in info["fits"][2]])), table["gv"]
        Lx = (v / I) ** (1 / 3)
        same(f"{tag} crossover size", Lx, res["scales"][tag]["R2"]["Lx"])
        loss = {}
        for L in SMALL + BIG:
            x, tau, B = table["cells"][str(L)], truth[f"{tag}_L{L}"], pred[f"curves_L{L}"]
            W, t = x["W"], np.arange(x["W"])
            ref, mean = [survival(y, W) for y in tau], float(np.minimum(tau, W).mean())
            C = [np.interp(t, x["times"], s) for s in B[:len(CURVES)]]
            half = np.array([[np.abs(c - r).sum() / r.sum() for r in ref] for c in C[:5]])         # the five predictors against each half
            row = lambda c: (c.sum(), np.mean([np.abs(c - r).sum() / r.sum() for r in ref]) if L in BIG else 0.0)
            val = np.array([row(c) for c in C] + [row(np.interp(t, x["times"], s)) for s in B[len(CURVES):]])
            at = {k: pred[f"{k}|L{L}"] for k in MADE} | {k: np.full((3, 64), CURVES.index(k)) for k in FIXED}
            w = res["windows"][f"{tag}_L{L}"]
            same(f"{tag} L={L} mean reversal times over the reference, {len(at)} methods", [val[i, 0].mean() / mean for i in at.values()], [w[k]["mean_ratio"] for k in at])
            if L in BIG:
                for k, i in at.items():
                    loss.setdefault(k, []).append(val[i, 1].mean(1))
                oracle = np.mean([half[half[:, h].argmin(), 1 - h] for h in (0, 1)])              # chosen on one half, scored on the other
                loss.setdefault("hindsight", []).append(np.full(3, oracle))
            r, y = rows[tag, L], tau.ravel()
            z = (mean - td) / (Lx / v)
            same(f"{tag} L={L} scaled size and mean, ratio to the curve", [L / Lx, z, z / line(L / Lx)], [r["x"], r["ref"], r["curve"]])
            same(f"{tag} L={L} shape ratio R", shape(y, W), r["R"])
        per[tag] = {k: np.mean(x, 0) for k, x in loss.items()}
        if set(per[tag]) != set(res["condition"][tag]["loss"]):
            raise SystemExit(f"{tag}: another set of methods")
        for k, x in per[tag].items():
            s = res["condition"][tag]["loss"][k]
            same(f"{tag} loss {k}", [x.mean(), *x], [s["all"], *s["budgets"]])
        for d, s in res["condition"][tag]["difference"].items():
            a, b = d.split(" - ")
            same(f"{tag} difference {d}", (per[tag][a] - per[tag][b]).mean(), s["value"])


def test_conditions():
    truth = np.load(ROOT / "results/a_final/score_copy/truth.npz")
    cells = {(c["tag"], int(L)): x["W"] for c in read(ROOT / "results/a_policy/frozen/tables.json")["conditions"] for L, x in c["cells"].items()}
    for r in read(FUR / "distribution_shape.json")["rows"]:
        R = shape(truth[f"{r['tag']}_L{r['L']}"].ravel(), cells[r["tag"], r["L"]])
        if r["R"] is None:
            same(f"{r['tag']} L={r['L']} 90% quantile outside of the window", math.isnan(R), True)
        else:
            same(f"{r['tag']} L={r['L']} shape ratio R", R, r["R"])
    a, b = read(FUR / "one_droplet.json")["all"]["loss"], read(ROOT / "results/a_final/score_copy/result.json")["groups"]["main"]["loss"]
    for k in ("R1", "R2"):
        same(f"seven conditions, loss {k}", [a[k]["all"], *a[k]["budgets"]], [b[k]["all"], *b[k]["budgets"]])


if __name__ == "__main__":
    new_conditions()
    test_conditions()
    print(f"{n_all - len(bad)} of {n_all} comparisons agree")
    raise SystemExit(1 if bad else 0)
