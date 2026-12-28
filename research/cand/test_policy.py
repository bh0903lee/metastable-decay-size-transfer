"""Tests of policy.py. Usage (repository root, CPU): test_policy.py unit | test_policy.py repeat [--threads 6]

unit     made-up data with known answers.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
from policy import ROOT, c, dd, rf                              # noqa: E402

bad = []


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        bad.append(name)


def refused(f, *a):
    try:
        f(*a)
    except SystemExit:
        return True
    return False


def unit():
    rng = np.random.default_rng(1)
    bt = np.array([1, 3, 7, 20])
    tau = np.array([1, 2, 3, 4, 7, 8, 20, 21, 500])
    b = rng.integers(0, 5, (9, 4, 3, 3)).astype(np.uint8)
    b[bt[None] >= tau[:, None]] = 255
    check("intervals of block fields", P.intervals(b).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4] == rf.intervals(tau, bt).tolist())
    x, y = b.copy(), b.copy()
    x[8, 1], y[8, 1, 0, 0] = 255, 255
    check("a marker that goes away, or fills a part, is refused", refused(P.intervals, x) and refused(P.intervals, y))
    check("too few parents are refused", refused(P.counts, np.zeros(5, int), 6, 4) and P.counts(np.array([0, 4, 4, 1]), 3, 4).tolist() == [1, 0, 0, 0, 2])
    t = np.arange(0, 41)
    S = np.stack([0.95 ** t, 0.9 ** t, np.where(t < 10, 1.0, 0.0)])
    s = P.shares(S[0], t, bt)
    check("shares by hand", np.allclose(s, [1 - .95, .95 - .95 ** 3, .95 ** 3 - .95 ** 7, .95 ** 7 - .95 ** 20, .95 ** 20]))
    n = {24: np.array([2, 1, 0, 3, 1]), 32: np.array([0, 0, 2, 2, 0])}
    Q = {L: np.stack([P.shares(x, t, bt) for x in S]) for L in n}
    want = [sum(rf.loglik(x, t, bt, n[L]) for L in n) for x in S]
    check("log likelihood as in refit.py", np.allclose(P.loglik(Q, n, rf.EPS), want))
    D = P.losses(S)
    check("choice as in refit.py", all(P.choose(v, D)[0] == rf.posterior_choice(v, D) for v in rng.normal(0, 3, (200, 3))))
    check("posterior by hand", np.allclose(P.choose(np.log([1, 2, 5]), D, (0.5, 0.25, 0.25))[1], np.array([2, 2, 5]) / 9))
    check("a candidate taken out is never chosen", all(P.choose(v, D, (1, 0, 1))[0] != 1 for v in rng.normal(0, 3, (200, 3))))
    check("ties: the first, and told", P.choose([0, 0, 0], np.ones((3, 3)))[::2] == (0, True) and P.choose([0, 0, 9], D)[2] is False)
    check("loss matrix by hand", np.isclose(D[0, 1], np.abs(S[0] - S[1]).sum() / S[1].sum()) and not np.isclose(D[0, 1], D[1, 0]))
    w = P.choose([0.0, 4.0, 8.0], D, (0.5, 0.25, 0.25), 0.25)[1]
    check("only the likelihood is tempered", np.allclose(w, np.array([2, np.e, np.e ** 2]) / (2 + np.e + np.e ** 2)))
    q = np.array([[.5, .5, 0.0]])
    check("the floor by hand", all(np.isclose(P.loglik({24: q}, {24: np.array([1, 0, 2])}, e)[0], np.log(.5 * (1 - e) + e / 3) + 2 * np.log(e / 3)) for e in (1e-2, 1e-3)))
    one = np.ones(10)
    cand = {24: np.stack([one, 1.1 * one, 2 * one]), 32: np.stack([2 * one, 1.2 * one, one])}      # best at 24, best on average, best at 32
    check("choice by loss: the mean over the sizes", P.by_loss(cand, {24: one, 32: one}) == (1, False) and P.by_loss({24: cand[24][[1, 1]]}, {24: one}) == (0, True))
    check("choice by loss: the measured curve is the truth", P.by_loss({24: np.stack([.4 * one, 1.7 * one])}, {24: one})[0] == 0)
    v = [P.fit_statistic({L: Q[L][0] for L in n}, {L: rng.multinomial(60, P.floor(Q[L][0], 1e-3)) for L in n}, 1e-3, rng)[1] for _ in range(300)]
    check("fit statistic: uniform when right, small when wrong", abs(np.mean(np.array(v) < 0.1) - 0.1) < 0.06
          and P.fit_statistic({L: Q[L][0] for L in n}, {L: rng.multinomial(200, P.floor(Q[L][1], 1e-3)) for L in n}, 1e-3, rng)[1] < 0.01)
    check("smallest p value is 1/1001", np.isclose(P.fit_statistic({24: np.array([1.0, 0.0])}, {24: np.array([0, 50])}, 1e-3, rng)[1], 1 / 1001))
    g = P.fit_statistic({24: np.array([.5, .5])}, {24: np.array([30, 10])}, 0.0, rng)[0]
    check("G by hand", abs(g - 2 * (30 * np.log(1.5) + 10 * np.log(0.5))) < 1e-9)

    r = P.Refit.__new__(P.Refit)                                # the end cases, without a simulation
    r.gv, r.I3, r.t3, r.hi = 1.0, 7.0, 5, 3
    m = len(c.RHO)
    ll = -np.abs(np.arange(m)[:, None] - 100.0) ** 2 - np.array([4, 1, 0, 2, 0, 3])[None]
    f = r.fit({24: ll[:, :, None]}, {24: np.array([1.0])})
    check("R1 keeps its delay above the search of R2", f["R1"]["t_i"] == 5 and f["R2"]["t_i"] == 2 and not f["R1"]["failed"] and np.isclose(f["R1"]["I"], 10 ** c.RHO[100]))
    up = ll.copy()
    up[:, 4] += 50
    check("R2 does not look above its limit", r.fit({24: up[:, :, None]}, {24: np.array([1.0])})["R2"]["t_i"] == 2)
    r.F = {24: np.array([[[0.2, 0.7]]])}
    check("table by hand", all(np.allclose(np.exp(r.table(e)[24][0, 0]), (1 - e) * np.array([.2, .5, .3]) + e / 3) for e in (1e-2, 1e-4)))
    flat = np.minimum(-np.abs(np.arange(m) - 100.0), 0)
    flat[100:] = 0
    check("a flat top up to the end fails, for this form only", r.one(flat[:, None], [5])["failed"] and r.one(flat[:, None], [5])["I"] == 7.0)
    flat[110:] = -1
    check("a flat top inside does not fail", not r.one(flat[:, None], [5])["failed"])
    two = np.full((m, 3), -9.0)                                 # R2: the same maximum from inside up to the end, at one delay of three
    two[m // 2:, 1] = -1.0
    check("a flat top up to the end fails with a free delay too", r.one(two, range(3)) == dict(I=7.0, t_i=r.t3, failed=True))
    apart = np.full((m, 3), -9.0)                               # the smaller rate is taken; nothing joins it to the end
    apart[[20, m - 1], 1] = -1.0
    check("the same maximum at the end but apart does not fail", not r.one(apart, range(3))["failed"])
    check("ends and other numbers fail", r.one(np.arange(m, dtype=float)[:, None], [5])["failed"] and r.one(np.full((m, 1), np.nan), [5])["failed"])
    q = P.parents(1.8, 0.24, {L: [1, 4, 9, 30, 100] for L in (24, 32, 48, 64)})
    check("nested budgets", all(q[256][0][L] <= q[1024][0][L] <= q[4096][0][L] for L in (24, 32, 48, 64)), str(q[4096]))
    check("equal bytes", len({round(q[4096][0][L] * rf.cost(1.8, .24, L, [1, 4, 9, 30, 100])[1] / 1e5) for L in (24, 32, 48, 64)}) == 1)
    check("the measured curve uses the largest size", q[256][1] == rf.buy({L: rf.cost(1.8, .24, L, [1, 4, 9, 30, 100]) for L in (32, 64)}, (64,), 256)[64])
    V = P.VARIANTS
    check("sensitivities", len(V) == 10 and P.FAMILY == (.25, .25, .25, .125, .125) and V["main"] == (.001, None, 1) and V["eps_small"] == (1e-4, None, 1)
          and V["eps_large"] == (1e-2, None, 1) and V["family"] == (.001, P.FAMILY, 1) and V["temper4"] == (.001, None, .25) and V["temper16"] == (.001, None, .0625))
    check("candidates taken out", [V["no_" + k][1] for k in ("1", "2", "3", "45")] == [(0, 1, 1, 1, 1), (1, 0, 1, 1, 1), (1, 1, 0, 1, 1), (1, 1, 1, 0, 0)]
          and [P.single(v) for v in V] == ["3" if v == "no_45" else "5" for v in V])


def repeat(threads):
    A = ROOT / "results/a_dev"
    old, env = json.loads((A / "refit_v2/pools.json").read_text()), json.loads((A / "refit_v2/env.json").read_text())
    form45, choice = env["nested"]["forms"], json.loads((rf.M / "loss_matrix.json").read_text())["choice"]
    d = c.load_inputs()[0]
    tr = {q: (int(d["W"][i]), d["tau"][i]) for i, q in enumerate(rf.sn.CELLS)}
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        top = dict(loss=0.0, I=0.0)
        same = 0
        for one in old:
            t0, sp, T, h = time.time(), one["split"], one["T"], one["h"]
            cur = {}
            for f in (rf.M / f"curves_{sp}.json", A / f"refit_v2_curves/curves_{sp}.json"):
                for r in json.loads(f.read_text()):
                    cur.setdefault((r["T"], r["h"], r["L"]), dict(W=r["W"], times=r["times"], S={}))["S"].update(r["S"])
            form = {k: choice[k]["nested"][sp]["chosen"] if k in choice else form45[sp][k] for k in P.NAMES}
            C = {L: np.array([cur[T, h, L]["S"][form[k]] for k in P.NAMES]) for L in (24, 32, 48, 64)}
            full = {L: np.array([np.interp(np.arange(cur[T, h, L]["W"]), cur[T, h, L]["times"], s) for s in C[L]]) for L in (48, 64)}
            D = {L: P.losses(full[L]) for L in full}
            co = rf.Cond(sp, T, json.loads((rf.M / f"fit_{sp}.json").read_text()), form["3"])
            R = P.Refit(sim, co.gv, co.I3, co.t3, co.r0, co.bt, co.hi)
            tab = R.table(P.EPS)
            Q = {L: np.array([P.shares(s, cur[T, h, L]["times"], co.bt[L]) for s in C[L]]) for L in rf.BUY}
            ref = {L: [dd.curve(tr[T, h, L][1][b * 2048:(b + 1) * 2048], tr[T, h, L][0]) for b in (0, 1)] for L in full}
            score = lambda S, L: float(np.mean([dd.loss(S, x) for x in ref[L]]))
            check(f"{sp} T={T} candidates and the fixed rules", one["single"] == one["rule"] == P.SINGLE
                  and all(abs(score(full[L][i], L) - one["candidates"][str(L)][k]) < 1e-12 for L in full for i, k in enumerate(P.NAMES)))
            buy = P.parents(T, h, co.bt)
            for N, b in one["budgets"].items():
                n, m = buy[int(N)]
                ok = {str(L): v for L, v in n.items()} == b["parents"] and m == b["parents_L32_only"]
                for p, w in enumerate(b["pools"]):
                    k = {L: rf.intervals(tr[T, h, L][1][p * int(N):(p + 1) * int(N)], co.bt[L]) for L in rf.BUY}
                    x = {L: P.counts(k[L], n[L], len(co.bt[L])) for L in rf.BUY}
                    ll, f = P.loglik(Q, x, P.EPS), R.fit(tab, x)
                    ok &= np.allclose(ll, [w["loglik"][a] for a in P.NAMES], rtol=1e-10) and all(f[a]["t_i"] == w["fit"][a]["t_i"] and f[a]["failed"] == w["fit"][a]["failed"] for a in f)
                    top["I"] = max(top["I"], *(abs(f[a]["I"] / w["fit"][a]["I"] - 1) for a in f))
                    for L in full:
                        W, i = tr[T, h, L][0], P.choose(ll, D[L])[0]
                        ok &= P.NAMES[i] == w["pick"][str(L)]
                        got = {a: P.on_grid(R.curve(L, W, f[a]["I"], f[a]["t_i"]), W) for a in f}
                        got["measured"] = P.on_grid(P.measured(P.counts(k[32], m, len(co.bt[32])), np.array(co.bt[32]), W), W)
                        got["pick"] = full[L][i]
                        top["loss"] = max(top["loss"], *(abs(score(s, L) - w["loss"][str(L)][a]) for a, s in got.items()))
                    same += 1
                check(f"{sp} T={T} N={N}", bool(ok))
            print("   ", round(time.time() - t0), "s, largest differences so far", top, flush=True)
        check("168 pools: refitted rates and losses", same == 168 and top["I"] < 1e-9 and top["loss"] < 1e-9, str(top))


ap = argparse.ArgumentParser()
ap.add_argument("what", choices=("unit", "repeat"))
ap.add_argument("--threads", type=int, default=6)
a = ap.parse_args()
unit() if a.what == "unit" else repeat(a.threads)
print("FAILED" if bad else "all ok", bad)
sys.exit(bool(bad))
