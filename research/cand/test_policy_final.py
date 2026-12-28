"""The complete path of the 88 final cells with made-up curves, coefficients, simulation and reversal times (repository
root, CPU): tables final -> fit -> curves -> collect -> cells -> summary through the commands, and every step computed
again in another way.

Usage: test_policy_final.py            no real prediction or coefficient is read
       test_policy_final.py dev DIR    the tables of development test b against the reversal times themselves
"""
import contextlib
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
import policy_apply as ap_                                      # noqa: E402
import policy_score as ps                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
import predict88                                                # noqa: E402
import recheck                                                  # noqa: E402
from policy import c, dd, rf                                    # noqa: E402

bad = []


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        bad.append(name)


def dev(D):
    d = c.load_inputs()[0]
    tau = {q: d["tau"][i] for i, q in enumerate(rf.sn.CELLS)}
    tab, O, Tr = pt.load(D / "tables.json"), np.load(D / "obs.npz"), np.load(D / "truth.npz")
    a = dict(intervals=[], halves=[], seeds=[], matrices=[], purchase=[])
    for one in tab["conditions"]:
        a["purchase"].append(one["hi"] == int(min(one["hat"].values())) and one["parents"] == {N: v[0] for N, v in P.parents(one["T"], one["h"], one["bt"], tab["budgets"]).items()})
        for L, x in one["cells"].items():
            t, k, b = tau[one["T"], one["h"], L], O[f"{one['tag']}_L{L}"], one["bt"][L]
            a["intervals"].append(k.shape[0] == 4 and 1536 + k.shape[1] <= 2048 and all(v == sum(y < u for y in b) for p in range(4) for v, u in zip(k[p], t[512 * p:])))
            h = Tr[f"{one['tag']}_L{L}"]
            a["halves"].append(np.array_equal(h[0], t[[j for j in range(2048, 4096) if j % 2 == 0]]) and np.array_equal(h[1], t[[j for j in range(2048, 4096) if j % 2]]))
            F = {m: np.interp(np.arange(x["W"]), x["times"], s) for m, s in x["S"].items()}
            a["seeds"].append(all(np.allclose(np.mean([x["S"][f"{m}s{s}"] for s in range(3)], 0), x["S"][m], atol=3e-9) for m in "45"))
            a["matrices"].append(all(np.isclose(x["D"][f"seed{s}"][3][4], np.abs(F[f"4s{s}"] - F[f"5s{s}"]).sum() / F[f"5s{s}"].sum()) for s in range(3)))
    for k, v in a.items():
        check(f"development tables: {k}", all(v) and v, str(len(v)))


class Sim:
    """Made up: a waiting time / area + a growth time; the same random numbers at every rate."""
    def __init__(self, *a):
        self.cmd = "made up"

    def __call__(self, L, I, v, r0, n, G, seed, count=False):
        r = np.random.default_rng([seed, L])
        return r.exponential(size=n) / (I * L * L) + L / (2.5 * v) * (1 + .1 * r.random(n))


def run(mod, *a):
    sys.argv = ["x", *map(str, a)]
    with contextlib.redirect_stdout(io.StringIO()):
        mod.main()


def refused(what, mod, *a, why=""):
    try:
        run(mod, *a)
        check(f"refused: {what}", False)
    except SystemExit as e:
        check(f"refused: {what}", why in str(e), "" if why in str(e) else str(e))


def world(tmp):
    """Files of the final run. The truth is at another distance from the candidates in every condition."""
    rng, W, sim = np.random.default_rng(3), 4096, Sim()
    M, th = tmp / "classical", tmp / "results/models/theory_v1"
    M.mkdir(), th.mkdir(parents=True)
    rf.M, pt.ROOT = M, tmp
    js = lambda f, v: Path(f).write_text(json.dumps(v))
    js(M / "fit_F.json", dict(speed=dict(chosen="v1", params=dict(v1=[0.0, 0.0])), regression_c=[5.5, 0, 0, 0.1], cand3={"3a": dict(g=1.0, p_I=[np.log(5e-6), 0, 0], p_t=[np.log(21), 0, 0])}))
    js(M / "loss_matrix.json", dict(choice={"1": dict(chosen="1b"), "2": dict(chosen="2a-50"), "3": dict(chosen="3a")}))
    mean = lambda L: 1 / (5e-6 * L * L)
    old, theory, jobs, files, truth, seen, x = [], [], [], {}, {}, {}, dd.eval_grid(W)
    for T, h, L in c.targets("F"):
        e = lambda f, t0: np.round(np.exp(-np.maximum(0, x - t0) / (f * mean(L))), 9).tolist()
        t3 = np.maximum(1, 20 + np.ceil(sim(L, float(np.exp(np.log(5e-6))), float(np.exp(np.log(h))), 0, c.N_PRED, 64, c.SEED_PRED)))
        row = dict(T=T, h=h, L=L, W=W, times=x.tolist())
        old.append(dict(row, S={"1a": e(3, 0), "1b": e(.8, 20), "2a-50": e(1.4, 10), "3a": np.round(dd.curve(np.minimum(t3, W + 1).astype(int), W)[x], 9).tolist(), "KJMA-3a": e(1, 0)}))
        theory.append(dict(row, S=dict(K2=e(2, 0), K3=e(.5, 0))))
        for kind, f in (("cnn", 1.1), ("attention", .9)):
            for s in range(3):
                j = dict(kind=kind, split="F", seed=s, K=4, R=2, lr=.001, cell=[T, h, L, W])
                d = predict88.folder(tmp / "models", j)
                d.mkdir(parents=True)
                t = np.ceil(rng.exponential(mean(L) * (f + .15 * (s - 1)), 512) + L / (2.5 * h) + 5).astype(int)
                t[t > W], t[0] = -1, -1
                p = d / f"tau_T{T}_h{h}_L{L}.npz"
                np.savez(p, tau=t)
                files[str(p.relative_to(tmp / "models"))] = c.sha(p)
                jobs.append(j)
        true = lambda n: np.minimum(np.ceil(rng.exponential(mean(L) * max(.4, 1 + 3 * (h - .2) + T - 1.8), n) + L / (2.5 * h) + 15).astype(int), W + 1)
        truth[f"{pt.tag(T, h)}_L{L}"] = true((2, 2000))
        if dd.is_holdout(T, h) and L <= 64:
            seen[T, h, L] = true((64, 2048))
    truth["T1.8_h0.14_L256"][0, :7] = W                         # reversed in the last sweep: not left
    js(M / "curves_F.json", old), js(th / "curves_F.json", theory)
    js(tmp / "plan.json", dict(parts=[jobs]))
    js(tmp / "check.json", dict(sha256=dict(plan=c.sha(tmp / "plan.json")), files=files))
    return truth, seen


def main():
    c.Sim, rf.NSIM, c.N_PRED, c.RHO = Sim, 2048, 2048, c.RHO[::4]
    ap_.machine, ps.CHECK_LOCKS = (lambda sim: dict(host="made up")), False
    ps.cell.__defaults__ = (60,)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        truth, seen = world(tmp)
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            pt.final(tmp / "models", tmp / "plan.json", tmp / "check.json", tmp / "t")
        Tb, Wk, Out, obs = tmp / "t/tables.json", tmp / "w", tmp / "o", tmp / "obs.npz"
        tab = pt.load(Tb)
        check("final prints nothing", o.getvalue() == "")
        conds = {(x["T"], x["h"]): x for x in tab["conditions"]}
        buy = {q: x for q, x in conds.items() if "bt" in x}
        x = conds[1.8, .14]["cells"][96]
        with np.load(predict88.folder(tmp / "models", dict(kind="attention", split="F", seed=2, K=4, R=2, lr=.001, cell=[1.8, .14, 96, 0])) / "tau_T1.8_h0.14_L96.npz") as z:
            own = [(np.where(z["tau"] < 0, 10 ** 9, z["tau"]) > t).mean() for t in x["times"]]
        check("a parent without a reversal stays in the predicted curve", np.allclose(x["S"]["5s2"], own, atol=1e-8) and own[-1] >= 1 / 512)
        check("holdout conditions buy, and the limit of R2 is the smallest clock", set(buy) == {q for q in conds if q[0] == 1.6 or q[1] == .12} and all(v["hi"] == int(min(v["hat"].values())) < int(max(v["hat"].values())) for v in buy.values()))
        for q, v in buy.items():                                # a pool without a reversal in its last interval, with a parent left after it
            t = seen[(*q, 64)][0]
            t[(t > v["bt"][64][-2]) & (t <= v["bt"][64][-1])] = v["bt"][64][-2]
            t[0] = 4097
        for L in (24, 32, 48, 64):                              # no reversal in a whole pool: both refits fail
            seen[1.6, .18, L][63] = 4097
        np.savez(obs, **{f"{v['tag']}_L{L}": rf.intervals(seen[(*q, L)], np.array(v["bt"][L])) for q, v in buy.items() for L in v["bt"]})
        np.savez(tmp / "truth.npz", **truth)
        run(ap_, "fit", Tb, obs, Wk)
        for i in (2, 0, 1):
            run(ap_, "curves", Tb, Wk, "--part", f"{i}/3")
        calls, statistic = [0], P.fit_statistic

        def counted(*a):                                        # every computed statistic differs: a copy is seen
            calls[0] += 1
            g, p = statistic(*a)
            return g + calls[0] * 1e-12, p
        P.fit_statistic = counted
        run(ap_, "collect", Tb, Wk)
        P.fit_statistic = statistic
        for i in (1, 0):
            run(ps, "cells", Tb, Wk, tmp / "truth.npz", Out, "--part", f"{i}/2")
        run(ps, "summary", Tb, Wk, Out, tmp / "res.json")
        res = json.loads((tmp / "res.json").read_text())
        check("the result says that no lock was checked", "not checked" in res["frozen"])

        # ---- the second computation agrees, and finds what does not belong
        recheck.tables(Tb)
        check("recheck: tables and choices", recheck.choices(Tb, obs, Wk) == 0)

        def tampered(name, why, fit=None, pred=None, tables=None):
            d = tmp / "bad"
            d.mkdir(exist_ok=True)
            one = buy[1.6, .18]["tag"]
            for f in Wk.glob("*_T*"):
                (d / f.name).write_bytes(f.read_bytes())
            if fit:
                v = json.loads((Wk / f"fit_{one}.json").read_text())
                fit(v["budgets"])
                (d / f"fit_{one}.json").write_text(json.dumps(v))
            if pred:
                z = dict(np.load(Wk / f"pred_{one}.npz"))
                pred(z)
                np.savez(d / f"pred_{one}.npz", **z)
            T2 = Tb
            if tables:
                T2, v = tmp / "bad_tables.json", json.loads(Tb.read_text())
                tables(next(x for x in v["conditions"] if x["tag"] == one))
                T2.write_text(json.dumps(v))
            try:
                recheck.tables(T2) if tables else recheck.choices(T2, obs, d)
                check(f"recheck refuses {name}", False)
            except SystemExit as e:
                check(f"recheck refuses {name}", why in str(e), "" if why in str(e) else str(e))
        other = lambda i: (i + 1) % 5
        tampered("a loss matrix", "losses between", tables=lambda o: o["cells"]["96"]["D"]["main"][1].__setitem__(2, .5))
        tampered("a number of parents", "parents", tables=lambda o: o["parents"]["1024"].update({"48": o["parents"]["1024"]["48"] - 1}))
        tampered("parents of the measured curve", "measured curve", tables=lambda o: o["parents_measured"].update({"256": o["parents_measured"]["256"] + 1}))
        tampered("counts", "counts", fit=lambda b: b["256"][7]["counts"]["32"].reverse())
        tampered("a likelihood", "likelihood", fit=lambda b: b["256"][7]["loglik"]["seed2"].reverse())
        tampered("a posterior", "posterior", fit=lambda b: b["4096"][0]["posterior"]["main"].reverse())
        for v in ("main", "temper16", "no_2", "seed0"):
            tampered(f"a choice of {v} in the fit", "not the smallest", fit=lambda b: b["1024"][5]["pick"][v].update({"96": other(b["1024"][5]["pick"][v]["96"])}))
        tampered("a choice by loss", "by_loss", fit=lambda b: b["1024"][5]["pick"].update(by_loss={k: other(i) for k, i in b["1024"][5]["pick"]["by_loss"].items()}))
        tampered("a choice in the curves", "another curve", pred=lambda z: z["pick:main|L96"].__setitem__((1, 5), other(z["pick:main|L96"][1, 5])))
        tampered("a measured curve", "measured curve", pred=lambda z: z["measured|L256"].__setitem__((1, 5), z["R1|L256"][1, 5]))
        tampered("a failed refit", "not candidate 3", pred=lambda z: z["R1|L256"].__setitem__((1, 63), z["R1|L256"][1, 5]))

        # ---- fit and collect again, from the intervals, for every rule and three pools
        a, Ns, names = dict(choice=[], curves=[], constants=[], counts=[], statistic=[]), list(P.BUDGETS), list(pt.CURVES)
        for q, one in buy.items():
            k = {L: rf.intervals(seen[(*q, L)], np.array(one["bt"][L])) for L in one["bt"]}
            F = json.loads((Wk / f"fit_{one['tag']}.json").read_text())["budgets"]
            pred, info = dict(np.load(Wk / f"pred_{one['tag']}.npz")), json.loads((Wk / f"pred_{one['tag']}.json").read_text())
            R = P.Refit(Sim(), one["gv"], one["I3"], one["t3"], one["r0"], one["bt"], one["hi"])
            tabs = {v: R.table(e) for v, e in (("main", .001), ("eps_small", .0001), ("eps_large", .01))}
            for i, N in enumerate(Ns):
                for p in (0, 1, 63):
                    r, n = F[str(N)][p], {L: np.bincount(k[L][p, :one["parents"][N][L]], minlength=len(one["bt"][L]) + 1) for L in k}
                    m = np.bincount(k[64][p, :one["parents_measured"][N]], minlength=len(one["bt"][64]) + 1)
                    a["counts"].append(all(r["counts"][str(L)] == n[L].tolist() for L in n) and r["measured"] == m.tolist())
                    for v in [*P.VARIANTS, "seed0", "seed1", "seed2", "by_loss"]:
                        fam = pt.SETS.get(v, P.NAMES)
                        e, pr, fac = P.VARIANTS.get(v, P.VARIANTS["main"])
                        ll = [sum(np.log((1 - e) * -np.diff(np.interp(one["bt"][L], one["cells"][L]["times"], one["cells"][L]["S"][s]), prepend=1, append=0) + e / len(n[L])) @ n[L] for L in n) for s in fam]
                        if v == "by_loss":
                            see = {L: P.measured(n[L], np.array(one["bt"][L]), 4096) for L in n}
                            pick = int(np.argmin([np.mean([dd.loss(np.interp(np.arange(4096), one["cells"][L]["times"], one["cells"][L]["S"][s]), see[L]) for L in n]) for s in fam]))
                        for L, cell in one["cells"].items():
                            if v != "by_loss":
                                f = np.array([np.interp(np.arange(4096), cell["times"], cell["S"][s]) for s in fam])
                                w = np.exp(fac * np.minimum(0, np.array(ll) - max(x for x, y in zip(ll, pr or [1] * 5) if y))) * np.array(pr or [1] * 5)
                                E = [sum(w[b] * np.abs(f[g] - f[b]).sum() / f[b].sum() for b in range(5)) if pr is None or pr[g] else np.inf for g in range(5)]
                                pick = int(np.argmin(E))
                            a["choice"].append(names[pred[f"pick:{v}|L{L}"][i, p]] == fam[pick])
                    for v in tabs:
                        f = R.fit(tabs[v], n)
                        a["constants"].append(all(r["fit"][v][s] == f[s] for s in r["fit"][v]))
                        for s in r["fit"][v]:
                            at = {("R1", "main"): "R1", ("R2", "main"): "R2"}.get((s, v), f"R1:{v}")
                            a["curves"].append(all(np.array_equal(pred[f"curves_L{L}"][pred[f"{at}|L{L}"][i, p]], cell["S"]["3"] if f[s]["failed"] else R.curve(L, 4096, f[s]["I"], f[s]["t_i"])[cell["times"]]) for L, cell in one["cells"].items()))
                    a["curves"].append(all(np.array_equal(pred[f"curves_L{L}"][pred[f"measured|L{L}"][i, p]], P.measured(m, np.array(one["bt"][64]), 4096)[cell["times"]]) for L, cell in one["cells"].items()))
                    G = 0
                    for L in n:
                        s = pred[f"curves_L{L}"][pred[f"R1|L{L}"][i, p]]
                        e = .999 * -np.diff(np.interp(one["bt"][L], one["cells"][L]["times"], s), prepend=1, append=0) + .001 / len(n[L])
                        G += 2 * sum(b * np.log(b / n[L].sum() / w) for b, w in zip(n[L], e) if b)
                    a["statistic"].append(np.isclose(info["fit_statistic"][str(N)][p]["R1"][0], G))
                a["counts"].append(info["count"]["flat_tail"][str(N)] == sum(r["measured"][-1] > 0 and r["measured"][-2] == 0 for r in F[str(N)])
                                   and res["applied"][one["tag"]]["chosen"]["L128"][str(N)] == [sum(r["pick"]["main"]["128"] == j for r in F[str(N)]) for j in range(5)]
                                   and np.isclose(res["applied"][one["tag"]]["fit_statistic"][str(N)]["2"]["median_p"], np.median([r["2"][1] for r in info["fit_statistic"][str(N)]])))
        for k_, v in a.items():
            check(f"again by hand: {k_}", all(v), str(len(v)))
        x_ = json.loads((Wk / f"pred_{buy[1.6, .18]['tag']}.json").read_text())
        check("failed refits: counted, with the fit statistic of candidate 3", all(n >= 1 for v in x_["count"]["failed"].values() for n in v.values())
              and all(r[63][k] == r[63]["3"] for r in x_["fit_statistic"].values() for k in ("R1", "R2")) and x_["machines"] == [dict(host="made up")])
        check("pools with a flat tail were there", all(0 < sum(i["count"]["flat_tail"].values()) < 192 for i in (json.loads((Wk / f"pred_{v['tag']}.json").read_text()) for v in buy.values())))
        check("the choices are not all the same", len({tuple(v["chosen"]["L128"]["1024"]) for v in res["applied"].values()}) > 1)

        # ---- losses of every method and cell, then the summary
        cells, ok = {}, []
        for q, one in conds.items():
            pred = dict(np.load(Wk / f"pred_{one['tag']}.npz")) if q in buy else None
            for L, x in one["cells"].items():
                t = truth[f"{one['tag']}_L{L}"]
                refs = np.array([1 - np.searchsorted(np.sort(u), np.arange(4096), side="right") / len(u) for u in t])
                S = pred[f"curves_L{L}"] if pred else np.array([x["S"][k] for k in names])
                lo = np.array([[np.abs(np.interp(np.arange(4096), x["times"], s) - r).sum() / r.sum() for s in S] for r in refs])
                at = lambda k: lo[:, names.index(k)].mean()
                hind = lambda fam: (lambda b: (b[1, b[0].argmin()] + b[0, b[1].argmin()]) / 2)(lo[:, [names.index(k) for k in fam]])
                v = {k: np.full(3, at(k)) for k in ("1", "2", "3", "4", "5", "KJMA", "K2", "K3")} | dict(single=np.full(3, at("5")), hindsight=np.full(3, hind(P.NAMES)))
                for s in range(3):
                    v |= {f"single:seed{s}": np.full(3, at(f"5s{s}")), f"hindsight:seed{s}": np.full(3, hind(pt.SETS[f"seed{s}"]))}
                if pred:
                    v |= {k.split("|")[0]: lo[:, i].mean((0, 2)) for k, i in pred.items() if k.endswith(f"|L{L}")}
                    v["single:no_45"] = v["3"]
                    v |= {"hindsight:no_" + "".join(out): np.full(3, hind([k for k in P.NAMES if k not in out])) for out in ("1", "2", "3", "45")}
                cells[(*q, L)] = v
                with np.load(Out / f"{one['tag']}_L{L}.npz") as z:      # the crossed loss, sweep by sweep
                    F_ = np.array([np.interp(np.arange(4096), x["times"], s) for s in S]) - refs[:, None]
                    cr = ((np.sign(F_[1]) * F_[0]).sum(1) / refs[0].sum() + (np.sign(F_[0]) * F_[1]).sum(1) / refs[1].sum()) / 2
                    w = dict(zip(z["names"].tolist(), z["crossed"]))
                    ok.append(np.allclose(w["5"], cr[names.index("5")]) and (not pred or np.allclose(w["R1"], cr[pred[f"R1|L{L}"]].mean(1))))
                with np.load(Out / f"{one['tag']}_L{L}.npz") as z:
                    got = dict(zip(z["names"].tolist(), z["point"]))
                    ok.append(set(got) == set(v) and all(np.allclose(got[k], v[k]) for k in v) and np.isclose(z["left"], (t > 4096).mean()))
        check("losses of every method in 88 cells", all(ok) and len(ok) == 176)
        draws = {}
        for q in cells:
            with np.load(Out / f"{pt.tag(*q[:2])}_L{q[2]}.npz") as z:
                draws[q] = dict(zip(z["names"].tolist(), np.moveaxis(z["draws"].astype(float), 1, 0)))

        def same(d, A, B, ok, budget=None):
            """d: an entry of the summary; the mean over sizes, then conditions, then budgets, and the interval."""
            use = [q for q in cells if ok(q)]
            con = sorted({q[:2] for q in use})
            f = lambda src: np.mean([np.mean([src[q][A] - src[q][B] for q in use if q[:2] == z], 0) for z in con], 0)
            v, r = f(cells), f(draws)
            for x, b in ((d, slice(None)), *((y, [j]) for j, y in enumerate(d["budgets"]))):
                if not (np.isclose(x["value"], v[b].mean()) and np.allclose(x["interval95"], np.percentile(r[:, b].mean(1), [2.5, 97.5]), atol=1e-6)):
                    return False
            return True
        G, big, small = res["groups"], lambda q: q[:2] in buy and q[2] >= 96, lambda q: q[:2] in buy and q[2] <= 64
        check("groups", {k: v["cells"] for k, v in G.items()} == {"main": 28, "condition_transfer": 28, "size_transfer": 32, "condition_transfer_without_T1.6_h0.24_L24": 27, "main_without_T1.6_h0.24": 24, "condition_transfer_without_T1.6_h0.24": 24})
        for g, ok in (("main", big), ("condition_transfer", small), ("condition_transfer_without_T1.6_h0.24_L24", lambda q: small(q) and q != (1.6, .24, 24)),
                      ("main_without_T1.6_h0.24", lambda q: big(q) and q[:2] != (1.6, .24)), ("condition_transfer_without_T1.6_h0.24", lambda q: small(q) and q[:2] != (1.6, .24))):
            check(f"{g}: differences", all(same(d, *k.split(" - "), ok) for k, d in G[g]["difference"].items()) and "pick:main - measured" in G[g]["difference"])
        g = G["main"]
        check("temperatures", set(g["temperature"]) == {"1.6", "1.8", "2.0"} and all(same(d, *k.split(" - "), lambda q: big(q) and str(q[0]) == T) for T, v in g["temperature"].items() for k, d in v.items()))
        check("conditions", len(g["condition"]) == 7 and all(same(d, *k.split(" - "), lambda q: big(q) and pt.tag(*q[:2]) == T) for T, v in g["condition"].items() for k, d in v.items()))
        check("without one condition", len(g["without_condition"]) == 7 and all(same(d, "pick:main", "R1", lambda q: big(q) and pt.tag(*q[:2]) != T) for T, d in g["without_condition"].items()))
        ok = []
        for v, d in g["sensitivity"].items():
            s = {"no_45": "3"}.get(v, f"single:{v}" if v.startswith("seed") else "5")
            ok += [same(d["main"], f"pick:{v}", f"R1:{v}" if v.startswith("eps") else "R1", big), same(d["minus_single"], f"pick:{v}", s, big),
                   same(d["minus_hindsight"], f"pick:{v}", f"hindsight:{v}" if v[:2] in ("no", "se") else "hindsight", big)]
        check("sensitivities", all(ok) and len(ok) == 39)
        check("no query", all(np.isclose(d["value"], np.mean([cells[q][k.split(" - ")[0]][0] - cells[q][k.split(" - ")[1]][0] for q in cells if q[:2] not in buy])) for k, d in G["size_transfer"]["difference"].items())
              and not any("pick" in k or "R1" in k or "measured" in k for k in G["size_transfer"]["loss"]))
        word = lambda d: d["verdict"].split(",")[0]
        base = word(g["difference"]["pick:main - R1"])
        check("changes of the verdict", g["verdict_changes"]["sensitivity"] == [v for v, d in g["sensitivity"].items() if word(d["main"]) != base] and g["verdict_changes"]["without_condition"] == [v for v, d in g["without_condition"].items() if word(d) != base])
        row = {(r["T"], r["h"], r["L"]): r for r in res["cells"]}
        ok = []
        for q, r in row.items():
            t = np.minimum(truth[f"{pt.tag(*q[:2])}_L{q[2]}"], 4096)
            b = np.array([np.interp(np.arange(4096), conds[q[:2]]["cells"][q[2]]["times"], conds[q[:2]]["cells"][q[2]]["S"]["2"])])
            ok.append(np.isclose(r["loss_sweeps"]["2"][0], np.mean([np.abs(b[0] - (1 - np.searchsorted(np.sort(u), np.arange(4096), side="right") / 2000)).sum() for u in t])) and r["noise_merged"] < r["noise_half"])
        check("losses in sweeps, noise", all(ok))
        check("worst cell", set(res["worst_cell"]["size_transfer"]) == {"single", "hindsight", "K2", "K3"} and np.isclose(res["worst_cell"]["main"]["R1"][0], max(max(cells[q]["R1"]) for q in cells if big(q))))
        w = [row[q]["candidates"] for q in row if big(q)]
        check("stability", res["stability"]["main"]["halves_differ"] == sum(x["best_of_halves"][0] != x["best_of_halves"][1] for x in w) and res["stability"]["main"]["pairs"] == 112
              and res["stability"]["main"]["cells_best_tied"] == sum(min(p["difference"] for p in x["pairs"].values()) < .05 for x in w)
              and res["stability"]["main"]["pairs_not_resolved"] == sum(not p["resolved"] for x in w for p in x["pairs"].values()))
        ok = []
        for q, one in buy.items():
            for N in Ns:
                v, u = res["applied"][one["tag"]]["cost"][str(N)], [rf.cost(*q, L, one["bt"][L]) for L in (24, 32, 48, 64)]
                ok.append(v["limit"] == [N * y for y in u[1]] and v["used"] == [sum(one["parents"][N][L] * y[i] for L, y in zip((24, 32, 48, 64), u)) for i in (0, 1)] and v["used_measured"] == [one["parents_measured"][N] * y for y in u[3]]
                          and v["first"] == ("updates" if sum(N * u[1][1] // 4 // y[1] * y[0] for y in u) > N * u[1][0] else "bytes")
                          and v["first_measured"] == ("updates" if N * u[1][1] // u[3][1] * u[3][0] > N * u[1][0] else "bytes"))
        check("cost", all(ok) and len(ok) == 21)

        # ---- files that do not belong together
        np.savez(tmp / "truth2.npz", **{k: np.minimum(2 * v, 4097) for k, v in truth.items()})
        np.savez(tmp / "truth3.npz", **{k: v for k, v in truth.items() if not k.endswith("L256")})
        refused("a truth without some cells", ps, "cells", Tb, Wk, tmp / "truth3.npz", tmp / "o3", why="exactly the cells")
        check("no loss was written for it", not list((tmp / "o3").glob("*")))
        f = Out / "T1.6_h0.12_L256.npz"
        keep = f.read_bytes()
        f.unlink()
        run(ps, "cells", Tb, Wk, tmp / "truth2.npz", Out)
        refused("a cell of another truth", ps, "summary", Tb, Wk, Out, tmp / "r2.json", why="different truth")
        f.write_bytes(keep)
        with np.load(obs) as z:
            np.savez(tmp / "obs2.npz", **{k: np.roll(z[k], 1, 0) for k in z.files})
        refused("other parents in the same folder", ap_, "fit", Tb, tmp / "obs2.npz", Wk, why="other parents")
        run(ap_, "fit", Tb, tmp / "obs2.npz", tmp / "w2")
        run(ap_, "curves", Tb, tmp / "w2", "--part", "0/1")
        run(ap_, "collect", Tb, tmp / "w2")
        refused("choices of other parents", ps, "summary", Tb, tmp / "w2", Out, tmp / "r3.json", why="other choices")
        both = {f: f.read_bytes() for f in Wk.glob("*_T1.6_h0.12.*")}
        keep = {f: f.read_bytes() for f in Out.glob("T1.6_h0.12_*")}
        for f in both:                                          # one condition made from other parents, and scored with them
            f.write_bytes((tmp / "w2" / f.name).read_bytes())
        for f in keep:
            f.unlink()
        run(ps, "cells", Tb, Wk, tmp / "truth.npz", Out)
        refused("one condition with other parents", ps, "summary", Tb, Wk, Out, tmp / "r5.json", why="different parents")
        for f, v in (both | keep).items():
            f.write_bytes(v)
        f = Wk / "pred_T1.6_h0.12.npz"
        f.write_bytes(f.read_bytes() + b"0")
        refused("a changed file of curves", ps, "summary", Tb, Wk, Out, tmp / "r4.json", why="were changed")
        Tb.write_text(Tb.read_text().replace('"pools": 64', '"pools": 63'))
        refused("changed tables", ap_, "collect", Tb, Wk, why="other tables")
    print(round(time.time() - t0), "s")


if __name__ == "__main__":
    dev(Path(sys.argv[2])) if sys.argv[1:2] == ["dev"] else main()
    print("FAILED" if bad else "all ok", bad)
    sys.exit(bool(bad))
