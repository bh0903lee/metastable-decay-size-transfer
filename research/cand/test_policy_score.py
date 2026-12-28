"""Tests of policy_score.py and policy_apply.py with made-up data and known answers (repository root, CPU):
test_policy_score.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
import policy_apply as ap_                                      # noqa: E402
import policy_score as ps                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
from policy import c, dd, rf                                    # noqa: E402

bad = []


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        bad.append(name)


rng = np.random.default_rng(5)
W, g = 1024, dd.eval_grid(1024)
curve = lambda m: np.round(np.exp(-g / m), 9)
BT = {L: [1, 3, 8, 20, 50, 120, 300] for L in pt.SMALL}


def condition(T, h, Ls=(24, 32, 48, 64)):
    one = dict(tag=pt.tag(T, h), T=T, h=h, bt=BT, gv=1.0, I3=1e-3, t3=2, r0=1.0, hi=4, cells={},
               parents={N: v[0] for N, v in P.parents(T, h, BT, (64, 256)).items()}, parents_measured={N: v[1] for N, v in P.parents(T, h, BT, (64, 256)).items()})
    for i, L in enumerate(Ls):
        S = {k: curve(60 + 7 * j + 5 * i) for j, k in enumerate(pt.CURVES)}
        fl = {k: np.interp(np.arange(W), g, s) for k, s in S.items()}
        one["cells"][L] = dict(W=W, times=g.tolist(), S={k: s.tolist() for k, s in S.items()}, D={k: P.losses(np.array([fl[x] for x in v])).tolist() for k, v in pt.SETS.items()})
    return one


# ---- losses and values
bank = np.array([np.interp(np.arange(W), g, curve(m)) for m in (50, 80, 120)])
tau = np.minimum(rng.geometric(1 / 70, (2, 400)), W + 1)
S = np.array([dd.curve(t, W) for t in tau])
end = int(tau.max())
want = np.array([[dd.loss(b, s) for b in bank] for s in S])
check("losses with the tail apart are those of the loss definition", np.allclose(ps.losses(bank[:, :end], bank[:, end:].sum(1), S[:, :end]), want, rtol=1e-12))
loss = np.array([[1.0, 2, 3, 4], [5, 1, 7, 0]])
v = ps.values(loss, [np.array([[0, 1], [2, 3]])], [[0, 1, 2]], np.array([0, 0]))
check("pool means, and the choice in the other half, by hand", v.tolist() == [[3.0, 5.0], [(5 + 2) / 2] * 2] and ps.values(loss, [np.array([[0, 1], [2, 3]])], [], np.arange(2)).tolist() == [[2.25, 3.5]])

two = np.array([[.9, .5, .2], [.7, .6, .1]])                    # by hand: the side from the other half, 0.3 is left after the last sweep
one_ = np.array([.8, .5, .3])
hand = np.mean([((-.1) * 1 + 0 * -1 + .1 * 1 + .3) / 1.6, (.1 * -1 + (-.1) * 0 + .2 * 1 + .3) / 1.4])
check("the crossed loss by hand", np.isclose(ps.crossed(one_[None], np.array([.3]), two)[0], hand))
exact, n_ = np.exp(-np.arange(300) / 40), 4000
draw = np.random.default_rng(8).multinomial(n_, -np.diff(np.r_[exact, 0.0]), size=(200, 2))
S_ = 1 - np.cumsum(draw, -1) / n_
S_ = np.concatenate([np.ones((200, 2, 1)), S_[..., :-1]], -1)
plain, crossed_ = (np.array([f(s) for s in S_]) for f in (lambda s: ps.losses(exact[None], np.zeros(1), s).mean(), lambda s: ps.crossed(exact[None], np.zeros(1), s)[0]))
check("an exact curve has no crossed loss on average", plain.mean() > 5 * plain.std() / 200 ** .5 and abs(crossed_.mean()) < 4 * crossed_.std() / 200 ** .5, f"{plain.mean():.4f} {crossed_.mean():.5f}")

# ---- one cell against a slow computation
one, L = condition(1.8, 0.24), 48
names, nP = list(pt.CURVES), 4
B = {f"curves_L{L}": np.array([one["cells"][L]["S"][k] for k in names] + [curve(m) for m in rng.uniform(40, 200, 24)])}
at = iter(range(len(names), len(names) + 24))
for k in ("measured", "R1", "R2"):
    B[f"{k}|L{L}"] = np.array([[next(at) for _ in range(nP)] for _ in range(2)])
B[f"pick:main|L{L}"] = rng.integers(5, size=(2, nP))
x = ps.cell(one, L, tau, B, (64, 256), nP, boot=40)
X = {k: i for i, k in enumerate(x["names"])}
fl = np.array([np.interp(np.arange(W), g, s) for s in B[f"curves_L{L}"]])
slow = np.array([[dd.loss(f, s) for f in fl] for s in S])
check("point values", all(np.allclose(x["point"][X[k]], slow[:, B[f"{k}|L{L}"]].mean((0, 2))) for k in ("measured", "R1", "R2", "pick:main")) and np.allclose(x["point"][X["single"]], slow[:, 4].mean()))
check("merged truth", np.allclose(x["candidates_merged"], [dd.loss(f, S.mean(0)) for f in fl[:5]]))
pk = np.random.default_rng([ps.SEED_BOOT, 18, 24]).integers(nP, size=(40, nP))
r2 = np.random.default_rng([ps.SEED_BOOT, 18, 24, L])
h = [np.bincount(t, minlength=end + 1) for t in np.minimum(tau, end)]
s = [r2.multinomial(400, q / 400, size=40) for q in h]
t7 = [np.repeat(np.arange(end + 1), q[7]) for q in s]
d7 = np.array([[dd.loss(f, dd.curve(t, W)) for f in fl] for t in t7])
check("a resample", np.allclose(x["draws"][7][X["R1"]], d7[:, B[f"R1|L{L}"][:, pk[7]]].mean((0, 2)), rtol=1e-6)
      and np.allclose(x["draws"][7][X["hindsight"]], (d7[1, d7[0, :5].argmin()] + d7[0, d7[1, :5].argmin()]) / 2, rtol=1e-6))
check("a resample of the merged truth", np.allclose(x["candidates_merged_draws"][7], [dd.loss(f, np.mean([dd.curve(t, W) for t in t7], 0)) for f in fl[:5]]))
late = tau.copy()
late[0, :30] = W + 1
y = ps.cell(one, L, late, B, (64, 256), nP, boot=4)
check("parents without a reversal stay in the curve", np.isclose(y["left"], 30 / 800) and np.allclose(y["candidates"][0], [dd.loss(f, dd.curve(late[0], W)) for f in fl[:5]]))
m, hind = ps.methods(one, L, B, 2, nP)
check("candidates taken out leave the hindsight choice", hind["hindsight:no_45"] == [0, 1, 2] and hind["hindsight:no_2"] == [0, 2, 3, 4] and names[m["single:no_45"][0, 0]] == "3"
      and [names[i] for i in hind["hindsight:seed1"]] == ["1", "2", "3", "4s1", "5s1"] and names[m["single:seed2"][0, 0]] == "5s2")

# ---- verdicts and weights
V = ps.verdict
check("verdicts in their order", [V(-.05, -.08, -.02), V(-.01, -.03, -.005), V(.05, .01, .09), V(.01, .001, .03), V(0, -.01, .01), V(0, -.03, .01), V(0, -.01, .02), V(.005, 0.0, .01)]
      == ["better", "better, estimate smaller than m", "worse", "worse, estimate smaller than m", "same within m", "open", "open", "same within m"])
check("a small difference names no side, even without 0 in the interval", {V(-.01, -.015, -.005), V(.01, .005, .015), V(-.01, -.014, 0.0), V(.01, 0.0, .014), V(0.0, -.0199, .0199)} == {"same within m"})
check("an end of the interval at 0 or at m", [V(-.01, -.03, 0.0), V(.01, 0.0, .03), V(-.01, -.02, -.001), V(.01, .001, .02), V(-.03, -.05, -.02), V(0, -.02, .01)]
      == ["open", "open", "better, estimate smaller than m", "worse, estimate smaller than m", "better", "open"])
q = [(1.6, .24, 32), (1.6, .24, 48), (1.6, .24, 64), (1.8, .12, 24), (1.8, .12, 32), (1.8, .12, 48), (1.8, .12, 64)]
check("sizes first, then conditions", np.allclose(ps.balance(q), [1 / 6] * 3 + [1 / 8] * 4))
data = {k: dict(names=np.array(["a", "b"]), point=np.array([[1.0, 2], [0, 0]]) * i, draws=np.tile(np.array([[1.0, 2], [0, 0]]) * i, (50, 1, 1)) + rng.normal(0, 1e-3, (50, 2, 2))) for i, k in enumerate(q)}
G = ps.Group(data, q)
d = G.diff("a", "b")
w = (0 + 1 + 2) / 6 + (3 + 4 + 5 + 6) / 8
check("means over cells and budgets", np.isclose(d["value"], 1.5 * w) and np.isclose(d["budgets"][1]["value"], 2 * w) and d["interval95"][0] < 1.5 * w < d["interval95"][1] and G.sub(lambda x: x[0] == 1.8).cells == q[3:])
z = dict(candidates_merged=np.array([.10, .12, .2, .3, .4]), candidates_merged_draws=np.array([.10, .12, .2, .3, .4]) + rng.normal(0, 1, (2000, 5)) * [0, .04, .001, .001, .001], candidates=np.array([[.1, .2, 1, 1, 1], [.3, .2, 1, 1, 1]]))
e = ps.discriminate(z)
check("discrimination", e["best"] == "1" and not e["pairs"]["2"]["resolved"] and e["pairs"]["3"]["resolved"] and e["pairs"]["2"]["tied"] and not e["pairs"]["3"]["tied"]
      and e["best_of_halves"] == ["1", "2"] and not e["halves_agree"] and np.isclose(e["lost_by_half"], ((.3 - .2) + (.2 - .1)) / 2))

# ---- from intervals to a summary, with the refit simulated on a small system
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    pt.SMALL, old = (24, 32, 48, 64), (rf.NSIM, c.N_PRED, c.RHO)
    rf.NSIM, c.N_PRED, c.RHO = 512, 512, c.RHO[::8]
    conds = [condition(1.8, 0.24), condition(2.0, 0.24)]
    sim = c.Sim(tmp, 2)
    for x_ in conds:
        R = ap_.new_refit_curves(sim, x_)
        for L_, cell_ in x_["cells"].items():
            cell_["S"]["3"] = np.round(R.curve(L_, W, x_["I3"], x_["t3"])[g], 9).tolist()
            f_ = {k: np.interp(np.arange(W), g, s_) for k, s_ in cell_["S"].items()}
            cell_["D"] = {k: P.losses(np.array([f_[a] for a in v_])).tolist() for k, v_ in pt.SETS.items()}
    tables = dict(what="development test b", budgets=[64, 256], pools=3, conditions=conds)
    stamp = dict(test=1)
    for x_ in conds:
        k_ = {L_: np.stack([rf.intervals(np.ceil(rng.exponential(80, 150)), np.array(BT[L_])) for _ in range(3)]) for L_ in pt.SMALL}
        ap_.put_json(tmp / f"fit_{x_['tag']}.json", dict(stamp=stamp, obs="x", budgets=ap_.fit(x_, k_, [64, 256], 3, sim)))
    for i in range(3):
        ap_.curves(tables, tmp, stamp, f"{i}/3", sim)
    (tmp / "s").mkdir()
    for x_ in conds:
        fitted = {int(N): r for N, r in ap_.same(tmp / f"fit_{x_['tag']}.json", stamp)["budgets"].items()}
        arrays, info = ap_.collect(x_, [64, 256], 3, fitted, tmp, stamp)
        np.savez(tmp / f"pred_{x_['tag']}.npz", **arrays)
        npz = c.sha(tmp / f"pred_{x_['tag']}.npz")
        ap_.put_json(tmp / f"pred_{x_['tag']}.json", dict(stamp=stamp, obs="x", npz=npz, **info))
        r_ = fitted[256][2]
        R = ap_.new_refit_curves(sim, x_)
        f_ = r_["fit"]["main"]["R1"]
        check("the stored curve is that of this pool's fit", np.array_equal(arrays["curves_L64"][arrays["R1|L64"][1, 2]], R.curve(64, W, f_["I"], f_["t_i"])[g]))
        check("the choice is that of policy.py", all(arrays[f"pick:main|L{L_}"][1, 2] == P.choose(np.array(r_["loglik"]["main"]), np.array(x_["cells"][L_]["D"]["main"]))[0] for L_ in pt.SMALL)
              and names[arrays["pick:seed1|L24"][0, 0]] in pt.SETS["seed1"] and not any(names[i] in "45" for i in arrays["pick:no_45|L24"].ravel()))
        for L_ in x_["cells"]:
            pred = {k: v_ for k, v_ in arrays.items() if k.endswith(f"L{L_}")}
            r = ps.cell(x_, L_, np.ceil(rng.exponential(80, (2, 300))).astype(int), pred, [64, 256], 3, boot=60)
            np.savez(tmp / "s" / f"{x_['tag']}_L{L_}.npz", **r, stamp='{"test": 1}', script=c.sha(ps.__file__), truth="t", npz=npz, frozen="")
    res = ps.summary(tables, tmp, tmp / "s", stamp)
    M = res["groups"]["main"]
    D = {k: v_["value"] for k, v_ in M["difference"].items()}
    check("the parts of R add up", np.isclose(D["pick:main - R1"], D["pick:main - single"] + D["single - R1"]) and set(M["sensitivity"]) == set(ps.VARIANT) and len(res["cells"]) == 8)
    ap_.put_json(tmp / "r.json", res)
    with np.load(tmp / "s" / f"{conds[0]['tag']}_L64.npz") as z_:
        all_ = [str(k) for k in z_["names"]]
    v_ = {"pick:main": -.03, "pick:family": -.045, "pick:temper4": .03, "pick:no_1": -.04}                # against 0 for every refit
    row_ = np.repeat([[v_.get(k, -.03 if k.startswith("pick") else 0.0)] for k in all_], 2, 1)
    made = {q_: dict(names=np.array(all_), point=row_, merged=row_, crossed=row_, draws=row_ * np.linspace(.5, 2, 9)[:, None, None]) for q_ in ((1.6, .18, 96), (1.6, .24, 96))}
    made[1.6, .24, 96] = dict(made[1.6, .24, 96], point=row_ / 10, draws=row_ / 10 * np.linspace(.5, 2, 9)[:, None, None])
    w_ = ps.with_pools(ps.Group(made, list(made)))
    check("the remark on the estimate is not another verdict, no side is one", w_["difference"]["pick:main - R1"]["verdict"] == "better, estimate smaller than m" and w_["sensitivity"]["family"]["main"]["verdict"] == "better"
          and w_["verdict_changes"] == dict(sensitivity=["temper4"], without_condition=["T1.6_h0.18"]) and w_["without_condition"]["T1.6_h0.18"]["verdict"] == "same within m")
    print("    ", {k: round(v_, 3) for k, v_ in D.items()})
    try:
        ap_.same(tmp / f"fit_{conds[0]['tag']}.json", dict(test=2))
        check("files of other code are refused", False)
    except SystemExit:
        check("files of other code are refused", True)
    rf.NSIM, c.N_PRED, c.RHO = old

print("FAILED" if bad else "all ok", bad)
sys.exit(bool(bad))
