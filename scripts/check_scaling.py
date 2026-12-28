"""Recompute the scaled mean reversal times (Fig. 4, Section S13) from the released files (CPU, a few seconds).

Usage (repository root):
    CUDA_VISIBLE_DEVICES= python -B scripts/check_scaling.py

For every test condition the crossover size and time are L_x = (v/I)^(1/3) and t_x = (I v^2)^(-1/3), with the velocity v
of the fixed NG model (tables.json `gv`) and the medians over the 64 replicates at N = 4096 of the rate I and the delay
t_d of the rate-and-delay refit (checks/rate_and_delay_refit.json). The scaled size is x = L/L_x and the scaled time
(<tau>_W - t_d)/t_x, with <tau>_W the reference mean reversal time over the scoring window (result.json `mean_life`) or
that of the attention simulator (tables.json, curve `5`, linear between its recording times). The curve f(x) is
scaling/ng_scaling_curve.json (scripts/ng_scaling_curve.py), interpolated linearly in the logarithms.
Compared with results/a_final/scaling/scaling_points.json: L_x, t_d, the points, the smallest and largest ratio to the
curve of the groups reported in the paper, the shares of unreversed trajectories and the ranges over the replicates.
Printed: what, recomputed value, stored value, agreement (|a - b| <= 1e-9 max(1, |b|), and equal shapes).
"""
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "results/a_final/scaling"
SMALL, BIG = (24, 32, 48, 64), (96, 128, 192, 256)
TWO = ("T1.6_h0.12", "T1.6_h0.14")          # the two conditions with strong size dependence
TOL = 1e-9
n_all, bad = 0, []


def same(what, got, stored):
    """Compare numbers or (nested) lists of numbers; print one line."""
    global n_all
    a, b = np.asarray(got, float), np.asarray(stored, float)
    shape = a.shape == b.shape
    a, b = a.ravel(), b.ravel()
    ok = shape and bool(np.all(np.abs(a - b) <= TOL * np.maximum(1.0, np.abs(b))))
    n_all += 1
    if not ok:
        bad.append(what)
    show = lambda z: ", ".join(f"{y:.6g}" for y in z[:4]) + (" ..." if z.size > 4 else "")
    print(f"{'ok  ' if ok else 'DIFF'} | {what} | {show(a)} | {show(b)}")


def main():
    tables = json.loads((ROOT / "results/a_policy/frozen/tables.json").read_text())
    result = json.loads((ROOT / "results/a_final/score_copy/result.json").read_text())
    refit = json.loads((ROOT / "results/a_final/checks/rate_and_delay_refit.json").read_text())
    truth = np.load(ROOT / "results/a_final/score_copy/truth.npz")
    stored = json.loads((SC / "scaling_points.json").read_text())
    g = json.loads((SC / "ng_scaling_curve.json").read_text())
    gx, gy = np.array([p["x"] for p in g["points"]]), np.array([p["mean"] for p in g["points"]])
    line = lambda x: float(np.exp(np.interp(np.log(x), np.log(gx), np.log(gy))))
    life = {(f"T{c['T']}_h{c['h']}", c["L"]): c["mean_life"] for c in result["cells"]}
    cond = {c["tag"]: c for c in tables["conditions"]}
    tags = list(stored["points"])
    assert sorted(tags) == sorted(refit["conditions"]) and len(tags) == 7 and set(tags) <= set(cond), "the seven test conditions"
    nb = {n: i for i, n in enumerate(refit["budgets"])}
    d = {}
    for t in tags:
        r, c = refit["conditions"][t], cond[t]
        assert not np.any(r["failed"]), "failed refits at " + t
        assert all(len(r[k][i]) == refit["replicates"] == 64 for k in ("rate_refit_I", "rate_and_delay_refit_I", "rate_and_delay_refit_delay")
                   for i in range(len(nb))), "64 replicates per budget at " + t
        v, I0, t0 = float(c["gv"]), float(c["I3"]), float(c["t3"])
        assert I0 == float(r["I0"]) and t0 == float(r["t0"]), "the fixed NG model of " + t
        I = statistics.median(r["rate_and_delay_refit_I"][nb[4096]])
        td = statistics.median(r["rate_and_delay_refit_delay"][nb[4096]])
        I1 = statistics.median(r["rate_refit_I"][nb[4096]])
        Lx, tx = (v / I) ** (1 / 3), (I * v * v) ** (-1 / 3)
        o = dict(v=v, Lx=Lx, td=td, x=[], ref=[], att=[], ref_left=[], att_left=[])
        for L in SMALL + BIG:
            cell = c["cells"][str(L)]
            W = int(cell["times"][-1]) + 1
            assert W == int(cell["W"]), "the scoring window"
            att = float(np.interp(np.arange(W), cell["times"], cell["S"]["5"]).sum())
            tau = truth[f"{t}_L{L}"].ravel()
            assert tau.size == 32768 and tau.max() <= W + 1, "truth.npz"
            o["x"].append(L / Lx)
            o["ref"].append((life[t, L] - td) / tx)
            o["att"].append((att - td) / tx)
            o["ref_left"].append(float((tau >= W).mean()))
            o["att_left"].append(float(cell["S"]["5"][-1]))
        rep = lambda n: list(zip(r["rate_and_delay_refit_I"][nb[n]], r["rate_and_delay_refit_delay"][nb[n]]))
        o["other"] = {"fixed": [(I0, t0)], "rate": [(I1, t0)], "rep4096": rep(4096), "rep256": rep(256)}
        o["Lx_fixed"], o["Lx_rate"] = (v / I0) ** (1 / 3), (v / I1) ** (1 / 3)
        d[t] = o
        same(f"{t}: L_x", Lx, stored["Lx"][t])
        same(f"{t}: t_d", td, stored["td"][t])
        same(f"{t}: L_x with the rate of the fixed NG model", o["Lx_fixed"], stored["Lx_fixed"][t])
        same(f"{t}: L_x with the median rate of the rate refit", o["Lx_rate"], stored["Lx_rate"][t])
        same(f"{t}: sizes", SMALL + BIG, stored["points"][t]["L"])
        same(f"{t}: scaled sizes", o["x"], stored["points"][t]["x"])
        same(f"{t}: scaled times, reference", o["ref"], stored["points"][t]["ref"])
        same(f"{t}: scaled times, attention simulator", o["att"], stored["points"][t]["att"])
        same(f"{t}: unreversed share, reference", o["ref_left"], stored["left"][t]["ref"])
        same(f"{t}: unreversed share, attention simulator", o["att_left"], stored["left"][t]["att"])
        same(f"{t}: scaled sizes of L = 96 and 256", [96 / Lx, 256 / Lx], stored["x_big"][t])
    all_L = SMALL + BIG

    def ratios(key, ts, Ls):
        x = [d[t][key][all_L.index(L)] / line(d[t]["x"][all_L.index(L)]) for t in ts for L in Ls]
        return [min(x), max(x)]

    five = [t for t in tags if t not in TWO]
    same("ratio to the curve, reference, target sizes, seven conditions", ratios("ref", tags, BIG), stored["ref_big_all"])
    same("ratio to the curve, reference, small sizes, seven conditions", ratios("ref", tags, SMALL), stored["ref_small_all"])
    same("ratio to the curve, reference, target sizes, two conditions", ratios("ref", TWO, BIG), stored["ref_big_two"])
    same("ratio to the curve, attention simulator, target sizes, two conditions", ratios("att", TWO, BIG), stored["att_big_two"])
    same("ratio to the curve, attention simulator, target sizes, five conditions", ratios("att", five, BIG), stored["att_big_five"])

    def other(name):
        """For every source of I and t_d (one per replicate): smallest and largest ratio over the 28 target cases."""
        out = []
        for j in range(len(d[tags[0]]["other"][name])):
            x = []
            for t in tags:
                I, td = d[t]["other"][name][j]
                v = d[t]["v"]
                x += [(life[t, L] - td) * (I * v * v) ** (1 / 3) / line(L * (I / v) ** (1 / 3)) for L in BIG]
            out.append((min(x), max(x)))
        return out

    same("ratio to the curve with the rate and delay of the fixed NG model", other("fixed")[0], stored["fixed_big_all"])
    same("ratio to the curve with the median rate of the rate refit and the fixed delay", other("rate")[0], stored["rate_big_all"])
    for n in (4096, 256):
        q, s = other(f"rep{n}"), stored[f"rep{n}"]
        same(f"N = {n}: range of the ratio over single replicates", [min(a for a, _ in q), max(b for _, b in q)], s["range"])
        same(f"N = {n}: replicates with all 28 ratios within 12%, and number of replicates", [sum(a >= 0.88 and b <= 1.12 for a, b in q), len(q)], [s["within12"], s["n"]])
    same("large-size limit of the curve, (3 ln 2 / pi)^(1/3)", (3 * np.log(2) / np.pi) ** (1 / 3), stored["kjma"])
    lo, hi = ratios("ref", tags, BIG)
    print(f"info | the 28 scaled reference means at the target sizes lie between {lo:.3f} and {hi:.3f} times the curve")
    print(f"{n_all - len(bad)} of {n_all} comparisons agree")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
