"""Checks of refit.py on made-up data. Usage: test_refit.py BUILD_DIR (new)"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit as R                                               # noqa: E402
from refit import c, dd                                         # noqa: E402

b = Path(sys.argv[1])
b.mkdir(parents=True)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


bt = [2, 5, 9]
check("intervals", R.intervals(np.array([1, 2, 3, 5, 6, 9, 10, 99]), bt).tolist() == [0, 0, 1, 1, 2, 2, 3, 3])
rng = np.random.default_rng(1)
t0 = np.sort(np.r_[0.0, 2.0, 4.0, rng.exponential(4, 997)])
T = R.table(t0, bt, 6)
for ti in range(7):
    tau = np.maximum(1, ti + np.ceil(t0)).astype(int)
    p = np.bincount(R.intervals(tau, bt), minlength=4) / 1000
    check(f"table t_i={ti}", np.allclose(np.exp(T[ti]), 0.999 * p + 0.001 / 4, atol=1e-12))
x = np.arange(9.0)
k, t, bad = R.best(np.stack([-(x - 4.3) ** 2 - 1, -(x - 4.3) ** 2], 1))
check("parabola", abs(k - 4.3) < 1e-12 and t == 1 and not bad)
check("edge is a failure", R.best(x[:, None])[2] and R.best(-x[:, None])[2] and R.best(np.full((5, 1), np.nan))[2])
co = {24: (576 * 60, 13 * 144), 32: (1024 * 80, 13 * 256)}
check("equal bytes", R.buy(co, (24, 32), 256) == {24: 256 * 256 // 2 // 144, 32: 128} and R.buy(co, (32,), 256) == {32: 256})
slow = {24: (576 * 1000, 13 * 144), 32: (1024 * 80, 13 * 256)}
n = R.buy(slow, (24, 32), 256)
u = n[24] * slow[24][0] + n[32] * slow[32][0]
check("update cap", u <= 256 * slow[32][0] < u + slow[24][0] + slow[32][0], str(n))
S = np.array([1.0, 0.8, 0.5, 0.0])
check("likelihood of a curve", abs(R.loglik(S, [0, 2, 5, 9], bt, np.array([1, 2, 3, 4]))
                                   - np.array([1, 2, 3, 4]) @ np.log(0.999 * np.array([0.2, 0.3, 0.5, 0]) + 0.00025)) < 1e-12)
D = np.array([[0, 1.0, 1.0], [1.0, 0, 0.1], [1.0, 0.1, 0]])
check("posterior choice", R.posterior_choice([0, -50, -50], D) == 0 and R.posterior_choice([0, 0, 0], D) == 1 and R.posterior_choice([-900, -1000, -1000], D) == 0)
m = R.measured(np.array([2, 3, 3, 2]), bt, 20)
check("measured curve", np.allclose(m[[0, 1, 2, 5, 7, 9]], [1, 0.9, 0.8, 0.5, 0.35, 0.2]) and abs(m[13] - 0.2 * 0.4) < 1e-12)
check("measured curve, all reversed", (R.measured(np.array([2, 3, 5, 0]), bt, 20)[9:] == 0).all())

A = np.arange(1, 4097)
w = R.cut(A, [256, 300, 512], 100, 256, 16)
check("pools start at p N", w[0].tolist() == [100, 0, 0, 0] and w[1].tolist() == [0, 44, 56, 0] and w[2].tolist() == [0, 0, 0, 100] and w.shape == (16, 4))
try:
    R.cut(A, [5], 300, 256, 16)
    check("a pool larger than its step is refused", False)
except SystemExit:
    check("a pool larger than its step is refused", True)

# recovery of known values from the simulation itself, other random numbers
sim = c.Sim(b, 6)
gv, r0, I, ti = 0.05, 4.0, 10 ** -3.51 * 0.05, 30
cond = SimpleNamespace(gv=gv, t3=ti, I3=1.0, hi=80)
obs = {L: np.maximum(1, ti + np.ceil(sim(L, I, gv, r0, 4096, 64, 5))).astype(int) for L in R.BUY}
BT = {L: sorted({max(1, round(np.median(obs[L]) * u)) for u in R.plan.SCHEDULE_U}) for L in R.BUY}
c.RHO = np.round(np.arange(-160, -120) * 0.025, 3)
tab = {L: np.stack([R.table(np.sort(sim(L, 10.0 ** x, 1.0, r0, 32768, 64, 6)) / gv, BT[L], 80) for x in c.RHO]) for L in R.BUY}
cnt = {L: np.stack([np.bincount(R.intervals(obs[L][p * 2048:(p + 1) * 2048], BT[L]), minlength=len(BT[L]) + 1) for p in (0, 1)]) for L in R.BUY}
F = R.fits(cond, tab, cnt)
check("refit finds I", all(abs(np.log(f["R1"]["I"] / I)) < 0.1 for f in F), str([round(f["R1"]["I"] / I, 3) for f in F]))
check("refit finds I and t_i", all(abs(np.log(f["R2"]["I"] / I)) < 0.2 and abs(f["R2"]["t_i"] - ti) <= 12 for f in F), str([f["R2"] for f in F]))
cond.t3 = 10
G = R.fits(cond, tab, cnt)
check("R1 keeps the delay", all(f["R1"]["t_i"] == 10 and f["R1"]["I"] < g["R1"]["I"] for f, g in zip(G, F)) and [f["R2"] for f in G] == [f["R2"] for f in F])
far = {L: np.zeros_like(cnt[L]) for L in R.BUY}
for L in R.BUY:
    far[L][:, -1] = 100
Z = R.fits(cond, tab, far)[0]
check("failure gives candidate 3", Z["R1"] == dict(I=1.0, t_i=10, failed=True) and Z["R2"]["failed"])

# summary: step curves, everything known by hand
W = 400
step = lambda k: (np.arange(W) < k).astype(float)
cells = [(T, h, L) for h in (0.14, 0.18, 0.24, 0.36) for T in (1.8, 2.0) for L in (48, 64)]
R.BOOT = 50
keep = {q: dict(cand=np.stack([step(130), step(90), step(105)]), single=1, rule=2, pick={N: [0] + [1] * (P - 1) for N, P in R.POOLS.items()},
                own={(N, k): [step(v)] * P for N, P in R.POOLS.items() for k, v in (("R1", 104), ("R2", 101), ("measured", 120))}) for q in cells}
s = R.summarise(keep, {q: (W, np.full(4096, 100)) for q in cells}, ["1", "2", "3"])
v = s["budgets"]["1024"]["loss"]["all"]
check("summary losses", all(abs(v[k] - w) < 1e-12 for k, w in dict(R1=0.04, R2=0.01, measured=0.2, pick=(0.3 + 3 * 0.1) / 4, single=0.1, rule=0.05, cand3=0.05, hindsight=0.05).items()), str(v))
check("form", s["form"]["chosen"] == "R2" and abs(s["form"]["score"]["R1"] - 0.04) < 1e-12)
check("intervals only with several pools", "interval95" in s["budgets"]["256"]["difference"]["R1 - hindsight"] and "interval95" not in s["budgets"]["4096"]["difference"]["R1 - hindsight"])
o = s["budgets"]["256"]
check("merged losses", abs(o["loss_merged"]["R1"] - 0.04) < 1e-12 and "hindsight" not in o["loss_merged"] and abs(o["difference_merged"]["R2 - R1"] + 0.03) < 1e-12)
check("no noise without spread", s["noise"]["mean"] == {"2048": 0, "4096": 0} and abs(o["difference"]["R2 - R1"]["bootstrap_mean_shift"]) < 1e-12)
check("nested loss of the refit", abs(s["form"]["nested_loss"]["256"] - 0.01) < 1e-12)
e = R.floor(np.random.default_rng(3).geometric(0.01, 4096), 4000, 2048, np.random.default_rng(4))
check("noise of 2048 parents", 0.01 < e < 0.03, f"{e:.4f}")
rec = [dict(T=1.8, h=0.14, t_i_max=9, budgets={"256": dict(pools=[dict(flat_tail=True, fit=dict(R1=dict(failed=True), R2=dict(failed=False, t_i=9))),
                                                                 dict(flat_tail=False, fit=dict(R1=dict(failed=False), R2=dict(failed=False, t_i=0)))])})]
check("counts", R.counts(rec) == [dict(T=1.8, h=0.14, budget=256, pools=2, flat_tail=1, failed=dict(R1=1, R2=0), R2_delay_zero=1, R2_delay_top=1)])
t2 = {q: (W, np.r_[np.full(2048, 100), np.full(2048, 130)]) for q in cells}
h = R.summarise(keep, t2, ["1", "2", "3"])["budgets"]["4096"]["loss"]["all"]["hindsight"]
check("hindsight is chosen on one block, scored on the other", abs(h - (25 / 130 + 30 / 100) / 2) < 1e-12, str(h))
print("all ok")
