"""Scaled reversal time of the ideal NG process (r0 = 0, no delay) against the scaled size x = L/L_x, L_x = (v/I)^(1/3).

In units of L_x and t_x = (I v^2)^(-1/3) the process has unit nucleation rate and unit growth velocity, so one curve holds for all I and v.
A periodic box of side x receives nuclei as a Poisson process; a point is covered from min_i (t_i + distance to nucleus i); the reversal
time is the first time at which half of the box is covered (the first time at which at least half of the points of a G x G grid with a
random offset are covered, i.e. the 1152nd of the 2304 covering times).
This is a simulation of growing discs, not of Ising spins. Output: a JSON file (x, mean, standard error, realizations) that equals
results/a_final/scaling/ng_scaling_curve.json up to the last digits of the floating-point arithmetic (a few minutes on one core).
Usage (repository root): python -B scripts/ng_scaling_curve.py OUT.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

G, SEED = 48, 20261223
XS = [float(x) for x in np.geomspace(0.08, 20, 29)]


def one(x, rng):
    t1 = rng.exponential(1 / x**2)
    # a single disc covers half of the box after x/sqrt(2 pi), so no nucleus born later than that after t1 can matter for the
    # continuous area; on the grid the half-coverage time can exceed this by a fraction of the grid spacing (see the assert), and
    # nuclei born in that short interval are not drawn
    H = x / math.sqrt(2 * math.pi)
    if x > 6:
        H = min(H, 3.0)          # checked below: the reversal comes before t1 + H in every realization
    n = rng.poisson(x**2 * H)
    t = np.concatenate([[0.0], rng.uniform(0, H, n)])
    p = rng.uniform(0, x, (n + 1, 2))
    g = (np.arange(G) + rng.uniform()) * x / G
    dx = np.abs(p[:, None, 0] - g[None, :]); dx = np.minimum(dx, x - dx)
    dy = np.abs(p[:, None, 1] - g[None, :]); dy = np.minimum(dy, x - dy)
    c = np.full((G, G), np.inf)
    for i in range(n + 1):
        np.minimum(c, t[i] + np.sqrt(dx[i][:, None]**2 + dy[i][None, :]**2), out=c)
    c = np.sort(c.ravel())
    half = c[(G * G + 1) // 2 - 1]
    assert half <= H * (1 + 2.0 / G) + 1e-12 if x <= 6 else half < H
    return t1 + half


def main():
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists():
        raise SystemExit(__doc__ + "\nOUT.json must not exist.")
    out = []
    for k, x in enumerate(XS):
        rng = np.random.default_rng([SEED, k])
        n = 20000 if x < 1 else 4000 if x < 4 else 600
        v = np.array([one(x, rng) for _ in range(n)])
        out.append(dict(x=x, mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(n)), n=n))
        print(f"{x:8.3f} {v.mean():9.4f} +- {v.std(ddof=1)/math.sqrt(n):.4f}   x^2*mean {x*x*v.mean():.3f}", flush=True)
    kjma = (3 * math.log(2) / math.pi) ** (1 / 3)
    print("KJMA half time", kjma)
    Path(sys.argv[1]).write_text(json.dumps(dict(grid=G, seed=SEED, kjma_half_time=kjma, points=out), indent=1) + "\n")


if __name__ == "__main__":
    main()
