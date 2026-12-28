"""The two further conditions at T = 1.8, |h| = 0.08 and 0.07 (and T = 1.8, |h| = 0.12 as a check of the assembly). CPU, stored predictors.

Usage (repository root, CUDA_VISIBLE_DEVICES= ), in this order:
  newcond.py known  [--threads n]          the whole path on T = 1.8, |h| = 0.12 against the frozen tables and the published losses (after analysis.py e1)
  newcond.py checks RUN                    the runner: two-sample comparisons at the development condition -> out/new/checks.json
  newcond.py predict RUN [--threads n]     tables, choices, refits, curves from the networks and the observations -> out/new/pred_<tag>.npz, frozen.json
  newcond.py score RUN                     reads the reference (only after frozen.json) -> out/new/cells, out/new/new.json
RUN: folder with the files of gpu_run.py. The reference files (RUN/ref) are fetched after frozen.json exists and are opened by `score` only.
Shares left are those at the last scored sweep, S(W - 1), for every method and for the reference alike.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import analysis as an                                           # sets the paths and refuses a visible GPU
from analysis import BIG, HERE, NETS, ROOT, RUN, SMALL, P, c, dd, h2, need, ps, pt, rf, sha
import policy_apply as ap_
import theory

DESIGN = HERE / "design.json"
NEW = an.OUT / "new"
FIVE, SEVEN = P.NAMES, (*P.NAMES, "K2", "K3")
KINDS = {"4": "cnn", "5": "attention"}
CHUNKS = 8


def tag(o):
    return pt.tag(o["T"], o["h"])


# ---- the predictors of one condition, made by the frozen code
class Maker:
    def __init__(self, sim):
        self.sim = sim
        d, _, _, slab, clock, _ = c.load_inputs()
        self.s = c.Split("F", d, slab, clock)
        self.fit = json.loads((ROOT / "results/a_policy/frozen/fit_F.json").read_text())
        need(np.allclose(self.s.p_c, self.fit["regression_c"], rtol=1e-12, atol=1e-12), "the regression is not repeated")
        self.f2 = c.fit2(self.s)["50"]
        need(np.allclose(self.f2["p_I"], self.fit["cand2"]["50"]["p_I"], atol=1e-9) and np.allclose(self.f2["p_t"], self.fit["cand2"]["50"]["p_t"], atol=1e-9), "candidate 2 is not repeated")
        f3 = self.fit["cand3"]["3a"]
        self.f3 = dict(g=f3["g"], p_I=f3["p_I"], p_t=f3["p_t"], I={}, t_i={})                    # no condition here is a development condition
        self.th = json.loads((ROOT / "results/models/theory_v1/fits.json").read_text())["splits"]["F"]

    def condition(self, T, h, W, nets):
        """The row of a condition as in tables.json. nets(L) -> {"4": three samples, "5": three samples}, W + 1 = not reversed."""
        o = dict(tag=pt.tag(T, h), T=T, h=h, **pt.bought(T, h, self.fit, "3a", P.BUDGETS), cells={})
        for L in SMALL + BIG:
            g = dd.eval_grid(W[L])
            C = {"1a": c.cand1(self.s, "1a", T, h, L, W[L], None)[0], "2a-50": c.cand2(self.s, "2a-50", T, h, L, W[L], {"50": self.f2})[0],
                 "3a": c.cand3(self.s, "3a", T, h, L, W[L], {"3a": self.f3}, self.sim)[0], "KJMA-3a": c.kjma(self.s, self.f3, T, h, W[L])[0]}
            K = {k: theory.predict(self.th[k], T, h, L, W[L], self.sim)[0] for k in ("K2", "K3")}
            row = lambda v: dict(W=W[L], times=g.tolist(), S={k: np.round(x[g], 9).tolist() for k, x in v.items()})
            o["cells"][L] = pt.cell((T, h, L), W[L], row(C), row(K), {"1": "1a", "2": "2a-50", "3": "3a"}, nets(L))
        return o


# ---- choices, refits, factor, one droplet: numbers of curves per method and size
def factor(o, k, F):
    x = {L: np.array([P.shares(h2.stretch(np.array(o["cells"][L]["times"]), np.array(o["cells"][L]["S"][k]), 2.0 ** (i / 16), None), o["cells"][L]["times"], o["bt"][L]) for i in h2.A]) for L in o["bt"]}
    return np.array([[h2.A[int(np.argmax(P.loglik(x, r["n"], P.EPS)))] for r in row] for row in F])


def predict(o, obs, sim, budgets=P.BUDGETS, pools=pt.POOLS):
    """({arrays of pred_<tag>.npz}, information). obs[L]: numbers of the record interval [pool, parent]."""
    sizes, big = list(o["bt"]), max(o["bt"])
    F = [[dict(n={L: P.counts(obs[L][p], o["parents"][N][L], len(o["bt"][L])) for L in sizes}, m=P.counts(obs[big][p], o["parents_measured"][N], len(o["bt"][big]))) for p in range(pools)] for N in budgets]
    q = {L: np.array([P.shares(np.array(o["cells"][L]["S"][k]), o["cells"][L]["times"], o["bt"][L]) for k in SEVEN]) for L in sizes}
    ll = np.array([[P.loglik(q, x["n"], P.EPS) for x in row] for row in F])
    R, One = ap_.new_refit(sim, o), an.one_of(o)
    diag, diag1 = {}, {}
    fits, ones = an.fit_all(R, F, diag), an.fit_all(One, F, diag1)
    lam = {k: factor(o, k, F) for k in ("3", "K3", "5")}
    names, arrays, info = list(pt.CURVES), {}, {}
    for L, x in o["cells"].items():
        times, W = np.array(x["times"]), x["W"]
        B, known, m = [np.array(x["S"][k]) for k in names], {}, {}

        def add(s):
            if s.tobytes() not in known:
                known[s.tobytes()] = len(B)
                B.append(s)
            return known[s.tobytes()]
        D = P.losses(np.array([np.interp(np.arange(W), times, np.array(x["S"][k])) for k in SEVEN]))
        for name, at in (("pick:main", [SEVEN.index(k) for k in FIVE]), ("pick:seven", list(range(7)))):
            i = np.array(at)[np.array([[P.choose(y[at], D[np.ix_(at, at)])[0] for y in row] for row in ll])]
            m[name] = np.array([names.index(k) for k in SEVEN])[i]
        m["measured"] = np.array([[add(P.measured(y["m"], np.array(o["bt"][big]), W)[times]) for y in row] for row in F])
        for k in ("R1", "R2"):
            m[k] = np.array([[add(np.array(x["S"]["3"]) if y[k]["failed"] else R.curve(L, W, y[k]["I"], y[k]["t_i"])[times]) for y in row] for row in fits])
            m["one:" + k] = np.array([[add(One.curve(L, W, y[k]["I"], y[k]["t_i"])[times]) for y in row] for row in ones])
        for k, v in lam.items():
            m["scale:" + k] = np.array([[add(h2.stretch(times, np.array(x["S"][k]), 2.0 ** (i / 16), None)) for i in row] for row in v])
        b = np.array(B)
        need(np.isfinite(b).all() and np.allclose(b[:, 0], 1) and b.min() >= 0 and b.max() <= 1 + 1e-12 and (np.diff(b, axis=1) <= 1e-12).all(), f"{o['tag']} L{L}: not a survival curve")
        arrays |= {f"curves_L{L}": b} | {f"{k}|L{L}": i for k, i in m.items()}
        print("  curves", o["tag"], L, len(b), flush=True)
    get = lambda f, k, z: np.array([[y[k][z] for y in row] for row in f], float)
    I, t = get(fits, "R2", "I"), get(fits, "R2", "t_i")
    info = dict(factor={k: np.median(2.0 ** (v / 16), 1).tolist() for k, v in lam.items()},
                chosen={k: {L: [np.bincount([SEVEN.index(names[j]) for j in row], minlength=7).tolist() for row in arrays[f"{k}|L{L}"]] for L in BIG} for k in ("pick:main", "pick:seven")},
                reversed_by_last_record={L: float(1 - np.mean([x["n"][L][-1] / x["n"][L].sum() for x in F[-1]])) for L in sizes},
                rates=dict(I0=o["I3"], R1=np.median(get(fits, "R1", "I"), 1).tolist(), R2=np.median(I, 1).tolist(), t_d_R2=np.median(t, 1).tolist(), t_d0=o["t3"], v=o["gv"], r0=o["r0"]),
                fits=[[{k: y[k] for k in ("R1", "R2")} for y in row] for row in fits], ones=[[{k: y[k] for k in ("R1", "R2")} for y in row] for row in ones])
    info["search"] = dict(NG=diag, one=diag1)
    return arrays, info


def versions():
    """What the checks and the frozen predictions are bound to."""
    return {f: sha(HERE / f) for f in ("analysis.py", "newcond.py", "gpu_run.py", "design.json")}


# ---- the assembly on a known condition
def known(threads):
    t, _, buy = h2.load()
    o = next(x for x in buy if x["tag"] == "T1.8_h0.12")
    with tempfile.TemporaryDirectory() as tmp:
        M = Maker(c.Sim(Path(tmp), threads))
        mine = M.condition(1.8, 0.12, {L: x["W"] for L, x in o["cells"].items()}, lambda L: {k: [an.net_tau(o, L, k, s) for s in range(3)] for k in "45"})
        for k in ("gv", "I3", "t3", "r0", "hi", "bt", "parents", "parents_measured"):
            need(mine[k] == o[k] or np.isclose(mine[k], o[k], rtol=1e-12), f"{k}: {mine[k]} is not {o[k]}")
        for L in o["cells"]:
            need(all(np.allclose(mine["cells"][L]["S"][k], o["cells"][L]["S"][k], atol=2e-9, rtol=0) for k in pt.CURVES) and np.allclose(mine["cells"][L]["D"]["main"], o["cells"][L]["D"]["main"], atol=1e-8), f"L{L}: the frozen curves are not repeated")
        with np.load(h2.Q / "obs/obs.npz") as z:
            obs = {L: z[f"{o['tag']}_L{L}"] for L in SMALL}
        arrays, info = predict(mine, obs, M.sim)
    q2, q3 = ROOT / "results/a_final/time_factor_rate_grid/cells", ROOT / "results/a_final/lists_measures/cells"
    e1 = an.OUT / "e1_cells"
    for L in BIG:
        x = ps.cell(o, L, an.truth(o, L), {k: v for k, v in arrays.items() if k.endswith(f"L{L}")}, t["budgets"], t["pools"])
        a = [str(k) for k in x["names"]]
        for d, pairs in ((h2.S / "cells", [(k, k) for k in ("pick:main", "R1", "R2", "measured", "hindsight")]), (q2, [("scale:3", "scale:3"), ("scale:K3", "scale:K3"), ("scale:5", "scale:5")]), (q3, [("pick:seven", "list:five+K2K3")]),
                         (e1, [("one:R1", "one:R1"), ("one:R2", "one:R2")])):
            with np.load(d / f"{o['tag']}_L{L}.npz") as z:
                b = [str(k) for k in z["names"]]
                need(d != e1 or z["script"].item() == sha(an.__file__), "e1 of another script")
                for i, j in pairs:                              # the resamples too: they see the order of the replicates
                    need(np.allclose(x["point"][a.index(i)], z["point"][b.index(j)], atol=1e-9, rtol=0) and np.allclose(x["draws"][:, a.index(i)], z["draws"][:, b.index(j)], atol=1e-6, rtol=0), f"L{L} {i}: the published loss is not repeated")
    (an.OUT / "known.json").write_text(json.dumps(dict(ok=True, **versions())))
    print("the assembly repeats the published values")


# ---- the runs
def files(run, d, what_="tau", **want):
    """Reversal times (or record intervals) of the jobs of the design that match, in the order of their chunks. Every file must name this job, script, key and weights."""
    import gpu_run as gr
    J = sorted((j for j in d["jobs"] if all(j.get(k) == v for k, v in want.items())), key=lambda j: j.get("chunk", 0))
    need(J and [j.get("chunk", 0) for j in J] == list(range(len(J))), f"jobs {want}")
    out = []
    for j in J:
        f = gr.file(run, j)
        need(f.exists(), f"{f.name} is missing")
        with np.load(f) as z:
            need(json.loads(str(z["job"])) == j and str(z["script"]) == d["script"] == sha(gr.__file__) and int(z["key"]) == gr.key(j), f"{f.name}: another job, script or random stream")
            need(json.loads(str(z["code"])) == {k: sha(ROOT / k) for k in json.loads(str(z["code"]))}, f"{f.name}: other simulation code")
            if j["what"] == "net":
                b = json.loads((NETS / j["kind"] / gr.KINDS[j["kind"]].format(j["seed"]) / "best.json").read_text())
                need(str(z["weights"]) == b["sha256"], f"{f.name}: other weights")
            x = z[what_]
            need(x.dtype.kind == "i" and x.shape == (j["n"],) and x.min() >= (what_ == "tau") and x.max() <= (j["W"] + 1 if what_ == "tau" else 13), f"{f.name}: values")
            out.append(x.astype(np.int64))
    return np.concatenate(out)


def design():
    return json.loads(DESIGN.read_text())


def ks(a, b, rng, rep=1000):
    """(largest distance of the two empirical distributions, share of permutations with at least that distance)."""
    v = np.unique(np.concatenate([a, b]))
    x, y = np.searchsorted(v, a), np.searchsorted(v, b)
    F = lambda i, n: np.cumsum(np.bincount(i, minlength=len(v))) / n
    d = np.abs(F(x, len(a)) - F(y, len(b))).max()
    z, n = np.concatenate([x, y]), len(a)
    r = 0
    for _ in range(rep):
        p = rng.permutation(z)
        r += np.abs(F(p[:n], n) - F(p[n:], len(b))).max() >= d - 1e-12
    return float(d), (1 + r) / (rep + 1)


def checks(run):
    d, rng, out = design(), np.random.default_rng(20270205), {}
    o = next(x for x in pt.load(h2.TABLES)["conditions"] if x["tag"] == "T1.8_h0.14")
    W96 = o["cells"][96]["W"]
    data = c.load_inputs()[0]
    i = rf.sn.CELLS.index((1.8, 0.14, 24))
    W = int(data["W"][i])
    old, new = data["tau"][i], files(run, d, what="ising", use="check", L=24)
    out["ising L24"] = ks(np.minimum(np.where(old < 0, W + 1, old), W + 1), np.minimum(new, W + 1), rng)
    with np.load(h2.S / "truth.npz") as z:
        old, new = z["T1.8_h0.14_L96"].ravel(), files(run, d, what="ising", use="check", L=96)
        need(max(old.max(), new.max()) <= W96 + 1, "another window")
        out["ising L96"] = ks(old, new, rng)
    for k, kind in KINDS.items():
        for s in range(3):
            out[f"{kind} seed {s} L96"] = ks(an.net_tau(o, 96, k, s), files(run, d, what="net", kind=kind, seed=s, T=1.8, h=0.14, L=96), rng)
    ok = all(p > 0.001 for _, p in out.values())
    NEW.mkdir(parents=True, exist_ok=True)
    (NEW / "checks.json").write_text(json.dumps(dict(ok=ok, distance_and_p=out, **versions()), indent=1))
    print("checks", ok, out)


def do_predict(run, threads):
    d = design()
    for f in (NEW / "checks.json", an.OUT / "known.json"):
        v = json.loads(f.read_text())
        need(v["ok"] is True and all(v[k] == h for k, h in versions().items()), f"{f.name}: the checks come first, with these files")
    need(not (NEW / "frozen.json").exists(), "the predictions are frozen already")
    done = {}
    with tempfile.TemporaryDirectory() as tmp:
        M = Maker(c.Sim(Path(tmp), threads))
        for q in d["conditions"]:
            T, h, W = q["T"], q["h"], {int(L): w for L, w in q["W"].items()}
            o = M.condition(T, h, W, lambda L: {k: [files(run, d, what="net", kind=kind, seed=s, T=T, h=h, L=L) for s in range(3)] for k, kind in KINDS.items()})
            need(all(o["bt"][L][-1] == q["end"][str(L)] for L in SMALL), "another record schedule")
            need(all(j["bt"] == o["bt"][j["L"]] for j in d["jobs"] if j.get("use") == "obs" and j["h"] == h), "another record schedule")
            obs = {L: files(run, d, "interval", what="ising", use="obs", T=T, h=h, L=L).reshape(pt.POOLS, -1) for L in SMALL}
            arrays, info = predict(o, obs, M.sim)
            f = NEW / f"pred_{o['tag']}.npz"
            h2.save(f, **arrays)
            np.savez_compressed(NEW / f"obs_{o['tag']}.npz", **{f"L{L}": x for L, x in obs.items()})
            (NEW / f"table_{o['tag']}.json").write_text(json.dumps(an.clean(o), allow_nan=False))
            (NEW / f"info_{o['tag']}.json").write_text(json.dumps(an.clean(info), allow_nan=False))
            done |= {p.name: sha(p) for p in (f, NEW / f"obs_{o['tag']}.npz", NEW / f"table_{o['tag']}.json", NEW / f"info_{o['tag']}.json")}
            print(o["tag"], "predicted", flush=True)
    (NEW / "frozen.json").write_text(json.dumps(dict(files=done, **versions()), indent=1))


def half_window(o, L, arrays, tau, keys):
    """Means within the window and shares left at the last scored sweep, and the losses with the window W / 2 (choices and fits unchanged; the hindsight choice of the full window is not repeated)."""
    x = o["cells"][L]
    W, w = x["W"], x["W"] // 2
    ref, t, names, B = an.ref_curves(tau, W), np.arange(W), list(pt.CURVES), arrays[f"curves_L{L}"]
    row = np.empty((len(B), 4))
    for i, s in enumerate(B):                                   # one curve at a time: a small size has long windows
        C = np.interp(t, x["times"], s)
        row[i] = np.mean([np.abs(C[:w] - r[:w]).sum() / r[:w].sum() for r in ref]), C[w - 1], C[-1], C.sum()
    out = {}
    for k in keys:
        v = row[arrays[f"{k}|L{L}"] if f"{k}|L{L}" in arrays else np.array([[names.index(k)]])].mean((0, 1))
        out[k] = dict(zip(("loss_half", "left_half", "left", "mean"), map(float, v)), mean_ratio=float(v[3] / np.minimum(tau, W).mean()))
    out["reference"] = dict(left_half=float((tau >= w).mean()), left=float((tau >= W).mean()), mean=float(np.minimum(tau, W).mean()))
    return out


def score(run):
    fz, d = json.loads((NEW / "frozen.json").read_text()), design()
    want = {f"{a}_{pt.tag(q['T'], q['h'])}.{e}" for q in d["conditions"] for a, e in (("pred", "npz"), ("obs", "npz"), ("table", "json"), ("info", "json"))}
    need(set(fz["files"]) == want and len(d["conditions"]) == 2 and all(sha(NEW / k) == h for k, h in fz["files"].items()) and fz["design.json"] == sha(DESIGN) and fz["gpu_run.py"] == d["script"], "a frozen file changed or is missing")
    (NEW / "cells").mkdir(exist_ok=True)
    data, extra, shape = {}, {}, []
    keys = ("pick:main", "pick:seven", "R1", "R2", "one:R1", "one:R2", "scale:3", "scale:K3", "scale:5", "measured", *FIVE, "K2", "K3", *(f"{k}s{s}" for k in "45" for s in range(3)))
    for q in d["conditions"]:
        o = json.loads((NEW / f"table_{pt.tag(q['T'], q['h'])}.json").read_text())
        num = lambda x: {int(k): v for k, v in x.items()}
        o.update(cells=num(o["cells"]), bt=num(o["bt"]))
        info = json.loads((NEW / f"info_{o['tag']}.json").read_text())
        with np.load(NEW / f"pred_{o['tag']}.npz") as z:
            arrays = {k: z[k] for k in z.files}
        I, td, v = info["rates"]["R2"][-1], info["rates"]["t_d_R2"][-1], o["gv"]
        Lx = (v / I) ** (1 / 3)
        for L in SMALL + BIG:
            W = o["cells"][L]["W"]
            tau = np.stack([files(run, d, what="ising", use=f"ref{i}", T=q["T"], h=q["h"], L=L) for i in (0, 1)])
            R, _, ci, bad = an.shape_of(tau.ravel(), W, np.random.default_rng([an.SEED_BOOT_R, round(10 * o["T"]), round(100 * o["h"]), L]), 2000)
            row = dict(tag=o["tag"], L=L, x=L / Lx, W=W, R=R, ci=ci, no_Q90=bad, R_one=an.one_shape(o, L, I, td, W), inside_window_only=bool((tau >= W).mean() > 0.01), scaled=(float(np.minimum(tau, W).mean()) - td) / (Lx / v))
            extra[f"{o['tag']}_L{L}"] = half_window(o, L, arrays, tau, keys)
            shape.append(row)
            if L in BIG:
                arrays |= {f"{k}s{s}|L{L}": np.full((len(P.BUDGETS), pt.POOLS), list(pt.CURVES).index(f"{k}s{s}")) for k in "45" for s in range(3)}
                x = ps.cell(o, L, tau, {k: a for k, a in arrays.items() if k.endswith(f"L{L}")}, P.BUDGETS, pt.POOLS)
                h2.save(NEW / f"cells/{o['tag']}_L{L}.npz", names=x["names"], point=x["point"], draws=x["draws"], life=x["life"], script=sha(__file__))
                data[o["T"], o["h"], L] = {k: x[k] for k in ("names", "point", "draws")}
            print(o["tag"], L, flush=True)
    g = ps.Group(data, list(data))
    pairs = [("pick:main", "R1"), ("pick:main", "hindsight"), ("pick:seven", "pick:main"), ("pick:seven", "R1"), ("R2", "R1"), ("one:R1", "R1"), ("one:R2", "R2"), ("scale:3", "3"), ("scale:3", "R1"), ("K3", "R1"), ("5", "R1"), ("3", "R1"), ("R2", "scale:K3")]
    loss = lambda q, k: dict(q.loss(k), interval95=np.percentile(q.mean(k, "draws").astype(float).mean(1), [2.5, 97.5]).tolist())
    say = lambda q: dict(loss={k: loss(q, k) for k in (*keys, "hindsight")}, difference={f"{a} - {b}": q.diff(a, b) for a, b in pairs})
    tags = sorted({k[:2] for k in data}, key=lambda k: -k[1])
    scales, ratios = {}, {}
    th = json.loads((ROOT / "results/models/theory_v1/fits.json").read_text())["splits"]["F"]
    for q in d["conditions"]:
        k = pt.tag(q["T"], q["h"])
        r = json.loads((NEW / f"info_{k}.json").read_text())["rates"]
        iv = {"NG": (r["I0"], r["v"]), "R1": (r["R1"][-1], r["v"]), "R2": (r["R2"][-1], r["v"])} | {n: (y["I"], y["v"]) for n in ("K2", "K3") for y in [theory.parameters(th[n], q["T"], q["h"])]}
        scales[k] = {n: dict(I=I, v=v, Lx=(v / I) ** (1 / 3), tx=(I * v * v) ** (-1 / 3)) for n, (I, v) in iv.items()}
        ratios[k] = extra[f"{k}_L96"]["reference"]["mean"] / extra[f"{k}_L256"]["reference"]["mean"]
    (NEW / "new.json").write_text(json.dumps(an.clean(dict(all=say(g), scales=scales, reference_ratio_96_256=ratios, condition={pt.tag(*t): say(g.sub(lambda k: k[:2] == t)) for t in tags}, windows=extra, shape=shape,
                                                          info={pt.tag(*t): {k: v for k, v in json.loads((NEW / f"info_{pt.tag(*t)}.json").read_text()).items() if k not in ("fits", "ones")} for t in tags}, stamp=dict(versions(), frozen=sha(NEW / "frozen.json")))), allow_nan=False))
    print("written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("known", "checks", "predict", "score"))
    ap.add_argument("run", nargs="?", type=Path)
    ap.add_argument("--threads", type=int, default=20)
    a = ap.parse_args()
    dict(known=lambda: known(a.threads), checks=lambda: checks(a.run), predict=lambda: do_predict(a.run, a.threads), score=lambda: score(a.run))[a.what]()
