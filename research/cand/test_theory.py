"""Tests of theory.py. Usage (repository root, python): test_theory.py TEMP_DIR [--threads 8]   No real data are read."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theory as th                                             # noqa: E402
from theory import cl, dd, plan, sn                             # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tmp")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
tmp = Path(a.tmp)
tmp.mkdir(parents=True)
bad = []


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        bad.append(name)


# exact shape: the axis intercept is the exact axis-parallel tension; near T_c the shape is a circle; at low T a square
for T in (1.6, 1.8, 2.0):
    c = np.cosh(2 / T) ** 2 / np.sinh(2 / T)
    check(f"axis tension T={T}", abs(np.arccosh(c - 1) * T - plan.interface_tension(T)) < 1e-12)
    check(f"circle <= shape <= square T={T}", sn.xi_onsager(T) < th.barrier(T) < 4 / np.pi * sn.xi_onsager(T), f"{th.barrier(T):.4f} {sn.xi_onsager(T):.4f}")
near, low = 2.2691, 0.2
check("circle near T_c", abs(th.wulff_area(near) * near ** 2 / (np.pi * plan.interface_tension(near) ** 2) - 1) < 1e-3)
check("square at low T", abs(th.wulff_area(low) * low ** 2 / (4 * plan.interface_tension(low) ** 2) - 1) < 0.02)
n = 2000
u = (np.arange(n) + 0.5) / n * np.arccosh(np.cosh(1.0) ** 2 / np.sinh(1.0) - 1)
gx, gy = np.meshgrid(u, u)
check("area by counting", abs(4 * (np.cosh(gx) + np.cosh(gy) < np.cosh(1.0) ** 2 / np.sinh(1.0)).mean() * (u[1] - u[0]) ** 2 * n * n / th.wulff_area(2.0) - 1) < 1e-3)


# speed: sum over the spin classes of table 2 of the paper, with populations counted from the step-height distribution
def slow(T, h):
    b = 1 / T
    W = lambda dE: 1 / (1 + np.exp(b * dE))
    X = np.exp(-2 * b) * np.sqrt((np.exp(-2 * b * h) * W(-2 * h - 4) + np.exp(2 * b * h) * W(2 * h - 4)) / (W(-2 * h - 4) + W(2 * h - 4)))
    k = np.arange(-60, 61)
    p = X ** np.abs(k)
    p = p / p.sum()
    v = 0.0
    for i, d0 in enumerate(k):                                  # step on the left of the column, step on its right
        for j, d1 in enumerate(k):
            w = p[i] * p[j]
            if w < 1e-18:
                continue
            left, right = max(0, -d0), max(0, d1)               # heights by which the two neighbour columns stand above
            top = int(left > 0) + int(right > 0)                    # side bonds of the top site that are satisfied after a flip
            v += w * (W(-2 * h + 4 - 4 * top) - W(2 * h + 4 - 4 * top))
            for m in range(1, max(left, right)):                # sites above the top one beside a higher neighbour
                s = int(left > m) + int(right > m)
                v += w * (W(-2 * h + 4 * (2 - s)) - W(2 * h + 4 * (2 - s)))
    return v


for T, h in ((1.6, 0.12), (1.8, 0.36), (2.0, 0.24), (1.36, 1.5)):
    check(f"speed T={T} h={h}", abs(slow(T, h) / th.speed(T, h) - 1) < 1e-9, f"{slow(T, h):.6f} {th.speed(T, h):.6f}")

# exponents written out again, so that the recovery below cannot hide an error shared by the data and the fit
for K, T, h in ((2, 1.8, 0.14), (3, 2.0, 0.36)):
    s, m = 2 + T * np.log(np.tanh(1 / T)), (1 - np.sinh(2 / T) ** -4.0) ** 0.125
    ratio = 10 ** (th.log10_rate(K, T, h) - th.log10_rate(K, T, 2 * h))
    Xi = th.wulff_area(T) * T ** 2 / (2 * m)
    check(f"rate K={K} T={T}", abs(ratio / (2.0 ** -K * np.exp(-Xi / (2 * T * h))) - 1) < 1e-9
          and abs(10 ** th.log10_rate(K, T, h) / (h ** K * np.exp(-Xi / (T * h))) - 1) < 1e-9 and abs(Xi / (np.pi * s * s / (2 * m)) - 1) < 0.01)

# fit: data made by the same simulation with known constants are recovered, also from a split without one field
cl.RHO = cl.RHO[(cl.RHO >= -6.5) & (cl.RHO <= -1.5)]            # the part of the table that realistic constants use (the full one takes 40 min)
sim = cl.Sim(tmp, a.threads)
tab = cl.table3(sim)
for K, lA, lk in ((2, -2.0, 0.4), (3, -1.4, 0.45)):
    true = dict(K=K, A=10 ** lA, kappa=10 ** lk)
    truth = {}
    for T, h, L in sn.CELLS:
        p = th.parameters(true, T, h)
        t = np.sort(np.maximum(1, np.ceil(sim(L, p["I"], p["v"], p["r0"], cl.N_FIT, cl.G_FIT, 5))))
        W = 2 ** int(np.ceil(np.log2(t[-1] + 1)))
        truth[(T, h, L)] = dict(W=W, sorted=t, mean=float(t.mean()))
    for split in ("F", "H14", "H36"):
        cells = [c for c in sn.CELLS if cl.in_split(split, *c)]
        f = th.fit(cells, K, tab, truth)
        check(f"recovery K={K} {split}", abs(np.log10(f["A"]) - lA) < 0.08 and abs(f["log10_kappa"] - lk) < 0.02 and f["fit_loss"] < 0.03
              and not f["ratio_edge"] and not f["kappa_edge"], f"{np.log10(f['A']):.3f} {f['log10_kappa']:.2f} loss {f['fit_loss']:.4f}")
    wrong = th.fit(cells, 5 - K, tab, truth)
    check(f"the other K fits worse, K={K}", wrong["fit_loss"] > f["fit_loss"], f"{wrong['fit_loss']:.4f}")

# interpolation between table rows against a direct simulation with the same random numbers
for c in ((1.8, 0.14, 24), (2.0, 0.36, 64)):
    r0 = plan.critical_radius(c[0], c[1])
    k = next(i for i in range(len(cl.RHO)) if cl.RHO[i] >= -4)
    x = cl.RHO[k] + 0.0125
    direct = np.sort(sim(c[2], 10.0 ** x, 1.0, r0, cl.N_FIT, cl.G_FIT, cl.SEED_FIT))
    e = np.abs(th.times_at(tab[c], x) - direct).mean() / direct.mean()
    check(f"interpolation {c}", e < 0.005, f"{e:.5f}")
    check(f"table row {c}", np.array_equal(th.times_at(tab[c], cl.RHO[k]), tab[c][k]))

print("all ok" if not bad else f"{len(bad)} failed: {bad}")
sys.exit(bool(bad))
