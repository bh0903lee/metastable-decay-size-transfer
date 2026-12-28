"""Recompute the further comparisons from the released files and compare with the stored averages (CPU, a few seconds).

Usage (repository root):
    CUDA_VISIBLE_DEVICES= python -B scripts/check_additional.py

Reads results/a_policy/frozen/tables.json, results/a_final/score_copy/truth.npz and results/a_final/checks/*, and
compares with results/a_final/time_factor_rate_grid/time_factor_rate_grid.json and
results/a_final/lists_measures/lists_measures.json. Point losses only: the loss of a curve f in one half of the reference
trajectories is sum_{t<W} |f(t) - S(t)| / sum_{t<W} S(t), with S(t) the share of the reference trajectories with
tau > t and f linear between its recording times; mean of the two halves and of the replicates; then the four target
sizes of a condition, the seven holdout conditions and the three data budgets, each with equal weight. The intervals of
the time-scale factor come from the stored resamples of results/a_final/checks/time_factor_draws.npz.
Printed: what, recomputed value, stored value, and whether they agree (absolute tolerance 1e-9; 1e-6 for the
intervals from the stored resamples, relative 1e-9 for the ranges of the refitted rates).
"""
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CH = ROOT / "results/a_final/checks"
SEVEN = ("1", "2", "3", "4", "5", "K2", "K3")
BIG = (96, 128, 192, 256)
NAME = {"1": "empirical curve", "2": "single-droplet model", "3": "NG model", "4": "convolutional simulator", "5": "attention simulator",
        "K2": "theory K = 2", "K3": "theory K = 3"}
TOL = 1e-9
rows, bad, n_info = [], [], 0


def row(what, got, stored=None, ok=None):
    """One printed line. Without a stored value and without a check of its own the line is information only ('info')
    and is not counted among the comparisons."""
    global n_info
    if stored is None and ok is None:
        n_info += 1
        rows.append(f"info | {what} | {got:.6g}")
        return
    if ok is None:
        ok = abs(got - stored) <= TOL
    rows.append(f"{'ok  ' if ok else 'DIFF'} | {what} | {got:.6g}" + ("" if stored is None else f" | stored {stored:.6g}"))
    if not ok:
        bad.append(what)


tables = json.loads((ROOT / "results/a_policy/frozen/tables.json").read_text())
cond = {o["tag"]: o for o in tables["conditions"] if "parents" in o}
tags, budgets = list(cond), tables["budgets"]
sel = json.loads((CH / "selection_choices.json").read_text())
refit = json.loads((CH / "rate_and_delay_refit.json").read_text())
draws = np.load(CH / "time_factor_draws.npz", allow_pickle=False)
grids = np.load(CH / "rate_grid_curves.npz", allow_pickle=False)
J = [int(j) for j in grids["rate_exponent_j"]]
q2 = json.loads((ROOT / "results/a_final/time_factor_rate_grid/time_factor_rate_grid.json").read_text())
q3 = json.loads((ROOT / "results/a_final/lists_measures/lists_measures.json").read_text())
if not (len(tags) == 7 and budgets == sel["budgets"] == refit["budgets"]):
    raise SystemExit("7 holdout conditions and the same data budgets expected")
with np.load(ROOT / "results/a_final/score_copy/truth.npz", allow_pickle=False) as z:
    truth = {(t, L): z[f"{t}_L{L}"] for t in tags for L in BIG}


class Case:
    def __init__(self, t, L):
        x = cond[t]["cells"][str(L)]
        self.W, self.times = x["W"], np.array(x["times"], float)
        tau = truth[t, L]
        n = tau.shape[1]
        self.ref = np.array([1 - np.cumsum(np.bincount(np.minimum(h, self.W), minlength=self.W + 1))[:self.W] / n for h in tau])
        self.mu = self.ref.sum(1)
        self.memo = {}

    def loss(self, s, key):
        """mean over the two halves of the loss of the curve s given on the recording times"""
        if key not in self.memo:
            f = np.interp(np.arange(self.W), self.times, s)
            self.memo[key] = float(np.mean(np.abs(f[None] - self.ref).sum(1) / self.mu))
        return self.memo[key]


def average(per):
    """per[(tag, L)] = [budget] -> sizes within a condition, then conditions, then budgets"""
    return float(np.mean([np.mean([per[t, L] for L in BIG], 0) for t in tags], 0).mean())


cases = {(t, L): Case(t, L) for t in tags for L in BIG}
S = lambda t, L, k: np.array(cond[t]["cells"][str(L)]["S"][k])

# ---- time-scale factor: average loss without and with the factor, difference and its 95% interval
for k in SEVEN:
    pf, pg = {}, {}
    for (t, L), c in cases.items():
        pf[t, L] = np.full(len(budgets), c.loss(S(t, L, k), ("fixed", k)))
        ii = np.array(sel["conditions"][t]["time_factor_exponent"][k])
        u = {i: c.loss(np.interp(c.times / 2.0 ** (i / 16), c.times, S(t, L, k)), ("scale", k, int(i))) for i in np.unique(ii)}
        pg[t, L] = np.array([[u[i] for i in r_] for r_ in ii]).mean(1)
    fixed, fitted = average(pf), average(pg)
    row(f"time-scale factor, {NAME[k]}: fixed", fixed, q2["loss"][k]["all"])
    row(f"time-scale factor, {NAME[k]}: factor fitted", fitted, q2["loss"][f"scale:{k}"]["all"])
    d, p = draws[f"factor_minus_fixed_{k}_draws"], draws[f"factor_minus_fixed_{k}_point"]
    row(f"time-scale factor, {NAME[k]}: fitted - fixed (stored resamples)", float(p.mean()), fitted - fixed)
    lo, hi = (float(x) for x in np.percentile(d.mean(1), [2.5, 97.5]))
    y = q2["difference"].get(f"scale:{k} - {k}")
    row(f"time-scale factor, {NAME[k]}: 95% interval, lower", lo, None if y is None else y["interval95"][0], ok=None if y is None else abs(lo - y["interval95"][0]) <= 1e-6)
    row(f"time-scale factor, {NAME[k]}: 95% interval, upper", hi, None if y is None else y["interval95"][1], ok=None if y is None else abs(hi - y["interval95"][1]) <= 1e-6)

# ---- selection with other lists: average loss and share of the choices on a theory curve (target sizes)
for name in sel["list_members"]:
    per, th = {}, []
    for (t, L), c in cases.items():
        ch = np.array(sel["conditions"][t]["lists"][name][str(L)])
        per[t, L] = np.array([[c.loss(S(t, L, SEVEN[j]), ("fixed", SEVEN[j])) for j in r_] for r_ in ch]).mean(1)
        th.append((ch >= 5).mean())
    row(f"selection, {name}: loss", average(per), q3["loss"]["pick:main" if name == "list:five" else name]["all"])
    stored = np.mean([np.sum(q3["info"][t][name]["share_of_choices"], 0)[5:].sum() / len(budgets) for t in tags])
    row(f"selection, {name}: share of the choices on a theory curve", float(np.mean(th)), float(stored), ok=abs(np.mean(th) - stored) <= 1e-12)

# ---- copies of the NG model on a rate grid: average loss and share of the choices at an end of the grid (L = 96)
for g, js in sel["about"]["rate_grid_sets"].items():
    for rule in ("ML", "EL"):
        per, end = {}, 0
        for (t, L), c in cases.items():
            jj = np.array(sel["conditions"][t]["rate_grid"][g][rule][str(L)])
            curves = grids[f"{t}_L{L}"]
            per[t, L] = np.array([[c.loss(curves[J.index(int(j))], ("grid", int(j))) for j in r_] for r_ in jj]).mean(1)
            if L == 96 and rule == "ML":
                end += int(np.isin(jj, (min(js), max(js))).sum())
        row(f"rate grid {g}, rule {rule}: loss", average(per), q2["loss"][f"grid:{g}:{rule}"]["all"])
        if rule == "ML":
            row(f"rate grid {g}: choices at an end of the grid (L = 96)", end, sum(q2["info"][t]["grid_at_end"][g] for t in tags), ok=end == sum(q2["info"][t]["grid_at_end"][g] for t in tags))

# ---- refitted rates and delays, fitted time-scale factors: ranges over the replicates
for t in tags:
    x = refit["conditions"][t]
    r1 = np.array(x["rate_refit_I"]) / x["I0"]
    for b, N in enumerate(budgets):
        st = q2["info"][t]["R1_rate_over_frozen"][b]
        for j, what in enumerate(("min", "median", "max")):
            v = float(np.percentile(r1[b], [0, 50, 100])[j])
            row(f"{t} N = {N}: rate refit I / I0, {what}", v, st[j], ok=abs(v - st[j]) <= 1e-9 * max(1.0, abs(st[j])))
    r2 = x["rate_and_delay_refit_I"]
    row(f"{t}: rate-and-delay refit, median delay (sweeps)", float(statistics.median(v for r_ in x["rate_and_delay_refit_delay"] for v in r_)))
    row(f"{t}: rate-and-delay refit, median I / I0", float(statistics.median(v for r_ in r2 for v in r_)) / x["I0"])
    for k in SEVEN:
        f = 2.0 ** (np.array(sel["conditions"][t]["time_factor_exponent"][k]) / 16)
        st = q2["info"][t]["time_factor"][k]
        ok = all(abs(float(np.percentile(f[b], [0, 50, 100])[j]) - st[b][j]) <= 1e-12 for b in range(len(budgets)) for j in range(3))
        row(f"{t}, {NAME[k]}: fitted time-scale factor, min / max over replicates and budgets", float(f.min()), ok=ok)
        rows[-1] += f" / {f.max():.6g}"

print("\n".join(rows))
n = len(rows) - n_info
print(f"{n - len(bad)} of {n} comparisons agree ({n_info} lines for information only)" + (f"; different: {bad}" if bad else ""))
raise SystemExit(1 if bad else 0)
