"""Checks of observe.py and nucslab.cpp on synthetic input. Usage (repository root, python): test_observe.py BUILD_DIR
(new)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import observe as O                                             # noqa: E402

cl, sn, dd = O.cl, O.sn, O.dd
b = Path(sys.argv[1])
b.mkdir(parents=True)
sim = O.SlabSim(b, 8)
rng = np.random.default_rng(2)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


def brute(L, I, vn, vs, r0, ti, ta, tb, n):
    """Independent: coverage at 1500 random places per parent, sorted nuclei."""
    P = lambda d: np.minimum(np.abs(d), L - np.abs(d))
    slab = lambda t: (X + vs * t) % L < min(L, L / 2 + 2 * vs * t)
    out = []
    for _ in range(n):
        X, Y = rng.uniform(0, L, (2, 1500))
        keep = []
        for t in np.sort(rng.uniform(ti, max(ti, tb), rng.poisson(I * L * L * max(0, tb - ti)))):
            x, y = rng.uniform(0, L, 2)
            if (x + vs * t) % L < L / 2 + 2 * vs * t or any(P(x - q[1]) ** 2 + P(y - q[2]) ** 2 <= (r0 + vn * (t - q[0])) ** 2 for q in keep):
                continue
            keep.append((t, x, y))
        m = lambda t: np.any([P(X - x) ** 2 + P(Y - y) ** 2 <= (r0 + vn * (t - s)) ** 2 for s, x, y in keep if s <= t] + [slab(t)], 0)
        out.append([(m(t) & ~slab(t)).mean() for t in (ta, tb)])
    return np.array(out).T


for k, (I, ti, vn) in enumerate(((1e-3, 0.0, 0.2), (3e-3, 9.0, 0.35))):
    a, r = sim(32, I, vn, 0.25, 1.5, ti, 8, 27, 6000, 64, 5 + k), brute(32, I, vn, 0.25, 1.5, ti, 8, 27, 3000)
    z = [(p.mean() - q.mean()) / max(1e-12, np.hypot(p.std() / len(p) ** .5, q.std() / len(q) ** .5)) for p, q in zip(a, r)]
    check("slab with nuclei", max(map(abs, z)) < 4 and (ti > 8) == (a[0].max() == 0) and a[1].mean() > 0.01, f"z {z[0]:.2f} {z[1]:.2f}")
# a strip of 0.8 sites is still open at t_b: a fixed grid would count it as 0 or 1 columns
a, r = sim(32, 3e-3, 0.3, 0.2875, 1.5, 0, 8, 27, 20000, 32, 9), brute(32, 3e-3, 0.3, 0.2875, 1.5, 0, 8, 27, 12000)
z = (a[1].mean() - r[1].mean()) / np.hypot(a[1].std() / 20000 ** .5, r[1].std() / 12000 ** .5)
check("narrow open strip", abs(z) < 4 and a[1].std() / 20000 ** .5 < 0.05 * a[1].mean(), f"{a[1].mean():.6f} {r[1].mean():.6f} z {z:.2f}")
check("slab alone", abs(O.slab_alone(0.9, 0.2, 32, 8, 27) - 0.18) < 1e-12 and abs(O.slab_alone(0.9, 0.4, 32, 8, 27) - 0.9 * 4.8 / 19) < 1e-12)
check("no nuclei", sim(32, 1e-15, 0.2, 0.25, 1.5, 0, 8, 27)[1].max() == 0)
check("slab closed", sim(32, 1e-2, 0.2, 0.25, 1.5, 0, 8, 33)[1].max() == 0)            # 2 v t = L / 2: nothing left
p = sim(24, 1e-3, 0.2, 0.2, 1.5, 0, 8, 27, 500)
sim.threads = 3
check("repeat with other threads", all((x == y).all() for x, y in zip(p, sim(24, 1e-3, 0.2, 0.2, 1.5, 0, 8, 27, 500))))
sim.threads = 8

s2 = [2.2, -4.07]
v = np.exp(2.2 - 4.07 / 2.0) * 0.14
bt, cut = O.schedule(s2, 2.0, 0.14, 48, 1e9)
check("schedule", not cut and bt[0] == 1 and bt[1:] == [round(k * 48 / (4 * v) / 12) for k in range(1, 13)], str(bt))
bt, cut = O.schedule(s2, 2.0, 0.14, 48, 12.0)
check("schedule cut", cut and bt == list(range(1, 13)))

K = [(T, h, r) for T, h in O.CONDS for r in O.RADII]
X = np.array([O.disk_x(*k) for k in K])
true = np.array([0.3, 2.5, -0.4, 1.8, -2.0, 0.6])
y = rng.binomial(200000, O.expit(X @ true))
check("disk regression", abs(O.logistic(X, y, np.full(len(K), 200000)) - true).max() < 0.05)
raw = np.array([[1, np.log(r), np.log(r) ** 2, np.log(h), 1 / T, np.log(r) * np.log(h)] for T, h, r in K])
check("same family as the spec formula", np.linalg.matrix_rank(np.hstack([X, raw]), tol=1e-8) == 6)
n, p = np.full(3000, 400), rng.uniform(0.1, 0.9, 3000)
for rho in (0.0, 0.02):
    q = p if rho == 0 else rng.beta(p * (1 / rho - 1), (1 - p) * (1 / rho - 1))
    e = O.beta_rho(rng.binomial(n, q), n, p)
    check("beta-binomial", abs(e - rho) < 0.002, f"{rho} {e:.5f}")

# ---- reading files in the format of the runner
def put(name, arrays, **spec):
    O.lib.save_npz(b / name, arrays, dict(spec=dict(dict(exp="A", role="dev", prep="aligned", j0=0, T=1.8, h=-0.24, L=24), **spec)))
    return "stage1", str(b / name)


n, K = 64, 40
bl = np.cumsum(rng.integers(0, 2, (n, K, 12, 12)), 1).clip(0, 4).astype(np.uint8)                # another field every sweep
M = 576 - 2 * np.concatenate([np.full((n, 1), 288), bl.sum((2, 3), dtype=np.int64)], 1)
bt = [1, 3, 5, 9, 14, 20, 33]
src, c, u, _ = O.slab_u((put("slab.npz", dict(M=M.astype(np.int32), blocks=bl), kind="slab", block_times=list(range(1, K + 1))),
                         {(1.8, 0.24, 24): (bt, False)}))
check("slab reader", c == (1.8, 0.24, 24) and np.allclose(u, (M[:, 9] - M[:, 33]) / 2 / (2 * 24 * (33 - 9)), atol=1e-12))


def refused(f, *x):
    try:
        f(*x)
    except SystemExit:
        return True
    return False


M2 = M.copy()
M2[3, 33] += 2
check("slab reader refuses another magnetisation", refused(O.slab_u, (put("slab2.npz", dict(M=M2, blocks=bl), kind="slab",
      block_times=list(range(1, K + 1))), {(1.8, 0.24, 24): (bt, False)})))
side = rng.choice([-1, 1], 2048).astype(np.int32)
c, y, _ = O.disk_y(put("disk.npz", dict(side=side), kind="disk", grow_mult=2, r=4))
check("disk reader", c == (1.8, 0.24, 24, 4) and (y == (side == 1)).all())
side[5] = 0
check("disk reader refuses an undecided parent", refused(O.disk_y, put("disk2.npz", dict(side=side), kind="disk", grow_mult=2, r=4)))

# ---- run(): known truth, leak test
D = cl.ROOT / "results/models/classical_v1"                     # only for shapes: speeds, I, t_i of every split
fits = {s: O.Fit(D, s) for s in O.SPLITS}
bts = {c: O.schedule(s2, *c, 60.0) for c in sn.CELLS}
bts.update({c + (L,): O.schedule(s2, *c, L, 60.0) for c in O.HOLD for L in dd.SMALL})
dt = lambda c: bts[c][0][-1] - bts[c][0][3]
W = np.array([-3.0, 1.0, 0.4, -0.5])
m = O.plan.magnetisation


def data():
    """cfm is twice as wide; the parents kept for checks (j >= 1536) grow with another law."""
    U = {k: {c: m(c[0]) * fits["F"].v(*c[:2]) * 1.1 + f * np.exp(W @ O.width_x(*c[:2], dt(c))) * rng.standard_normal(1024)
             for c in sn.CELLS} for k, f in (("stage1", 1), ("cfm", 2))}
    Y = {(*c, r): rng.random(2048) < np.where(np.arange(2048) < 1536, O.expit(np.dot(O.disk_x(*c[:2], r), true)), 0.5)
         for c in sn.CELLS for r in O.RADII if O.plan.disk_allowed(r, c[2], 2)}
    return U, Y


O.N_SLAB, O.SlabSim.__call__.__defaults__ = 256, (256, 32, O.SEED_SLAB)
U, Y = data()
R = O.run(fits, U, Y, bts, sim)
F = R["splits"]["F"]
check("cells", len(F["slab"]) == 60 and len(F["disk"]) == 90 and all(len(R["splits"][s]["slab"]) == 32 for s in O.SPLITS[1:]))
check("width", all(abs(q["sd"] / np.exp(W @ O.width_x(q["T"], q["h"], q["t_b"] - q["t_a"])) - 1) < 0.1 for q in F["slab"]))
check("slab mean", all(abs(q["mean"]["2"] - O.slab_alone(m(q["T"]), fits["F"].v(q["T"], q["h"]), q["L"], q["t_a"], q["t_b"])) < 1e-12 for q in F["slab"]))
for T, h, L in ((1.8, 0.36, 64), (1.6, 0.12, 24)):              # may be negative: the slab can swallow early nuclei
    q = next(x for x in F["slab"] if (x["T"], x["h"], x["L"]) == (T, h, L))
    c = fits["F"].c3["3b"]
    I = c["I"].get((T, h), np.exp(np.dot(c["p_I"], [1, 1 / T, 1 / T / h])))
    ti = round(c["t_i"].get((T, h), max(0, np.exp(np.dot(c["p_t"], [1, 1 / T, np.log(h)])) - 1)))
    r = brute(L, I, c["g"] * fits["F"].v(T, h), fits["F"].v(T, h), O.plan.critical_radius(T, h), ti, q["t_a"], q["t_b"], 1500)
    d = m(T) * L * (r[1] - r[0]) / (2 * (q["t_b"] - q["t_a"]))
    got, se = q["mean"]["3b"] - q["mean"]["2"], d.std() * np.hypot(1 / 1500 ** 0.5, 1 / 256 ** 0.5)
    check("nucleation share", abs(got - d.mean()) < 4 * se + 1e-9, f"{got:.5f} {d.mean():.5f} se {se:.5f}")
check("disk p", all(abs(q["p"] - O.expit(np.dot(O.disk_x(q["T"], q["h"], q["r"]), true))) < 0.03 for q in F["disk"] if q["T"] > 1.7 and q["h"] > 0.13))
for sp in O.SPLITS:
    q, e = R["splits"][sp], []
    for k, h in O.FIELDS.items():
        if k != sp:
            e += [np.log(U["stage1"][(T, h, L)].mean() / O.slab_alone(m(T), fits[k].v(T, h), L, bts[(T, h, L)][0][3], bts[(T, h, L)][0][-1])) for T in (1.8, 2.0) for L in sn.LS if not bts[(T, h, L)][1]]
    check(f"condition error {sp}", abs(q["sigma_slab"] - np.sqrt(np.mean(np.square(e)))) < 1e-12 and 0 <= q["rho_disk"] < 0.02,
          f"{q['sigma_slab']:.4f} {q['rho_disk']:.5f}")
    g = []
    for k, h in O.FIELDS.items():
        for x in R["splits"][k]["disk"]:
            if k != sp and x["h"] == h:
                Ls = [L for L in sn.LS if (x["T"], h, L, x["r"]) in Y]
                g.append((sum(int(Y[(x["T"], h, L, x["r"])][:1536].sum()) for L in Ls), 1536 * len(Ls), x["p"], x["r"]))
    both = [O.beta_rho(*zip(*[x[:3] for x in g if x[3] <= top])) for top in (6, 10)]
    check(f"disk error {sp}", np.allclose([q["rho_disk_both"]["fitted_radii"], q["rho_disk_both"]["all_radii"]], both, rtol=1e-6, atol=1e-12)
          and q["rho_disk"] == q["rho_disk_both"]["fitted_radii" if sp == "F" else "all_radii"], str(both))
check("checks use the kept parents", all(abs(x["measured"] - 0.5) < 0.06 and x["n"] % 512 == 0 for x in R["checks"]["disk"]))
for sp in O.SPLITS[1:]:
    U2, Y2 = {k: dict(v) for k, v in U.items()}, dict(Y)
    for c in sn.CELLS:
        if not O.in_split(sp, *c):
            U2["stage1"][c] = U["stage1"][c] * 3
            Y2.update({k: ~y for k, y in Y.items() if k[:3] == c})
    Q = O.run({sp: fits[sp], **{k: fits[k] for k in fits}}, U2, Y2, bts, sim)["splits"]
    same = all(json.dumps(cl.plain(R["splits"][sp][k])) == json.dumps(cl.plain(Q[sp][k])) for k in ("width", "disk_beta", "slab", "disk"))
    # the condition error of an H split may use the other fields at L = 48, 64, never its own field
    if sp in O.FIELDS:
        U3, Y3 = {k: dict(v) for k, v in U.items()}, dict(Y)
        for c in sn.CELLS:
            if c[1] == O.FIELDS[sp]:
                U3["stage1"][c] = U["stage1"][c] * 3
                Y3.update({k: ~y for k, y in Y.items() if k[:3] == c})
        E = O.run(fits, U3, Y3, bts, sim)["splits"][sp]
        print("    ", sp, "errors with its own field changed", E["sigma_slab"] / R["splits"][sp]["sigma_slab"], E["rho_disk"], R["splits"][sp]["rho_disk"])
    check("no leak into " + sp, same)
print("all ok")
