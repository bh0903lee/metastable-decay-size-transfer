"""Additional analysis of the holdout test: selection with other lists of fixed curves (the theory curves added) and other
measures and windows. It replaces nothing in the main result.

Usage (repository root, python, CPU, CUDA_VISIBLE_DEVICES= ):
  holdout_lists_measures.py cells OUT [--part i/n]        OUT/cells/<tag>_L<L>.npz: losses and 2000 resamples of the 28 main cells
  holdout_lists_measures.py measures OUT                  OUT/measures.npz: other measures of the same predictions, no resamples
  holdout_lists_measures.py summary OUT                   OUT/lists_measures.json

Questions and rules:
list:<set>[:w<x>]  the main choice (policy.choose: likelihood of the counts at the four small sizes with the floor, smallest expected loss, ties to
                   the first) with another list of frozen curves. A curve that is added enters both as a row (can be chosen) and as a column
                   (can be true) of the expected loss. Order: 1-5, K2, K3. Prior weight 1 for each of 1-5; x for each added theory curve (1 if not given).
                   Sets: five (must repeat the saved main choice), five+K2, five+K3, five+K2K3, K2K3, five+K2K3:w0.5, five+K2K3:w0.1.
                   Question: how much of the loss of the choice against R1 belongs to the list of five?
measures           for the main choice, R1, R2, the frozen curves and list:five+K2K3, in the windows W, W/2 and W/4 (choices and fits unchanged):
                   main  D / mu, D = sum over sweeps of |B - S|, mu = sum of S (the loss of the test; must repeat the published value at W)
                   sym   D / sum of max(B, S), between 0 and 1 for both signs
                   alog  |log(sum of B / mu)|
                   One value for each half of the truth, then the mean of the halves and of the pools.
                   Question: does the order of the two procedures depend on the asymmetry of the loss or on the length of the window?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_time_factor_rate_grid as h2                                   # noqa: E402
from holdout_time_factor_rate_grid import P, Q, ROOT, S, TABLES, ap_, need, ps, pt, save, sha   # noqa: E402

SEVEN = (*P.NAMES, "K2", "K3")
LISTS = {"list:five": (P.NAMES, 1.0), "list:five+K2": ((*P.NAMES, "K2"), 1.0), "list:five+K3": ((*P.NAMES, "K3"), 1.0), "list:five+K2K3": (SEVEN, 1.0),
         "list:K2K3": (("K2", "K3"), 1.0), "list:five+K2K3:w0.5": (SEVEN, 0.5), "list:five+K2K3:w0.1": (SEVEN, 0.1)}
KEEP = h2.KEEP
MEASURED = ("pick:main", "R1", "R2", *SEVEN, "list:five+K2K3")
WINDOWS = (1, 2, 4)                                             # W / 1, W / 2, W / 4
need_ = lambda ok, text: need(ok, "(lists_measures) " + text)


def choices(o, t):
    """{list: {L: index in SEVEN [budget, pool]}}, from the counts and the frozen curves only."""
    F, sizes = h2.fits(o, t), list(o["bt"])
    q = {L: np.array([P.shares(np.array(o["cells"][L]["S"][k]), o["cells"][L]["times"], o["bt"][L]) for k in SEVEN]) for L in sizes}
    ll = np.array([[P.loglik(q, x["n"], P.EPS) for x in row] for row in F])                  # [budget, pool, curve]
    saved = np.array([[x["loglik"]["main"] for x in row] for row in F])
    need_(np.allclose(ll[..., :5], saved, rtol=1e-9, atol=1e-6), f"{o['tag']}: the saved likelihood is not repeated")
    v = {k: {} for k in LISTS}
    for L, x in o["cells"].items():
        D = P.losses(np.array([np.interp(np.arange(x["W"]), x["times"], np.array(x["S"][k])) for k in SEVEN]))
        for name, (members, w) in LISTS.items():
            at = np.array([SEVEN.index(k) for k in members])
            prior = None if w == 1.0 else np.array([1.0 if k in P.NAMES else w for k in members])
            v[name][L] = at[np.array([[P.choose(y[at], D[np.ix_(at, at)], prior)[0] for y in row] for row in ll])]
        old = np.array([[y["pick"]["main"][str(L)] for y in row] for row in F])
        need_((v["list:five"][L] == old).all(), f"{o['tag']} L{L}: the saved main choice is not repeated")
    return v


def bank(o, L, t, pred, v):
    """The curves of one cell and the numbers of every method in them: what policy_score.cell takes."""
    x, names = o["cells"][L], list(pt.CURVES)
    B, known, m = [np.array(x["S"][k]) for k in names], {}, {}

    def put(s):
        if s.tobytes() not in known:
            known[s.tobytes()] = len(B)
            B.append(s)
        return known[s.tobytes()]
    for k in KEEP:
        i = pred[f"{k}|L{L}"]
        m[k] = np.array([[put(pred[f"curves_L{L}"][j]) for j in row] for row in i])
    at = np.array([names.index(k) for k in SEVEN])
    for k in LISTS:
        m[k] = at[v[k][L]]
    b = np.array(B)
    need_(np.isfinite(b).all() and np.allclose(b[:, 0], 1, atol=1e-12) and b.min() >= 0 and b.max() <= 1 + 1e-12 and (np.diff(b, axis=1) <= 1e-12).all(), f"{o['tag']} L{L}: not a survival curve")
    return {f"curves_L{L}": b} | {f"{k}|L{L}": i for k, i in m.items()}


def inputs(o, L):
    bound = {k.rsplit("/", 1)[-1]: h for k, h in json.loads((ROOT / "results/a_policy/locks_copy/A_PRED.json").read_text())["files"].items()}
    for k in (f"fit_{o['tag']}.json", f"pred_{o['tag']}.npz"):
        need_(sha(Q / "work" / k) == bound[k], f"{k} is not the one that A_PRED binds")
    with np.load(Q / f"work/pred_{o['tag']}.npz") as z:
        pred = {k: z[k] for k in z.files if k.endswith(f"L{L}")}
    with np.load(S / "truth.npz") as z:
        tau = z[f"{o['tag']}_L{L}"]
    return pred, tau


def todo(buy):
    v = sorted(((o, L) for o in buy for L in o["cells"] if L >= 96), key=lambda q: -q[0]["cells"][q[1]]["W"])
    need_(len(v) == 28, "28 cells expected")
    return v


# ---- cells
def cells(out, part):
    t, r, buy = h2.load()
    i, n = map(int, part.split("/"))
    need_(0 <= i < n, "part is i/n, i from 0")
    (out / "cells").mkdir(exist_ok=True)
    memo = {}
    for o, L in todo(buy)[i::n]:
        f = out / f"cells/{o['tag']}_L{L}.npz"
        if f.exists():
            continue
        pred, tau = inputs(o, L)
        if o["tag"] not in memo:
            memo[o["tag"]] = choices(o, t)
        x = ps.cell(o, L, tau, bank(o, L, t, pred, memo[o["tag"]]), t["budgets"], t["pools"])
        with np.load(S / f"cells/{o['tag']}_L{L}.npz") as z:    # the published losses and resamples come out again
            a, b = [str(k) for k in x["names"]], [str(k) for k in z["names"]]
            for k in (*KEEP, *P.NAMES, "single", "K2", "K3", "hindsight"):
                need_(np.allclose(x["point"][a.index(k)], z["point"][b.index(k)], atol=1e-9, rtol=1e-9) and np.allclose(x["draws"][:, a.index(k)], z["draws"][:, b.index(k)], atol=1e-6, rtol=1e-6), f"{o['tag']} L{L} {k}: the published loss is not repeated")
            need_(np.allclose(x["point"][a.index("list:five")], z["point"][b.index("pick:main")], atol=1e-9, rtol=1e-9), f"{o['tag']} L{L}: list:five is not the main choice")
        save(f, names=x["names"], point=x["point"], draws=x["draws"], script=sha(__file__))
        print(f.name, flush=True)


# ---- measures
def measures(out):
    t, r, buy = h2.load()
    v, memo = {}, {}
    for o, L in todo(buy):
        pred, tau = inputs(o, L)
        if o["tag"] not in memo:
            memo[o["tag"]] = choices(o, t)
        x, bk = o["cells"][L], bank(o, L, t, pred, memo[o["tag"]])
        W, n = x["W"], tau.shape[1]
        m, _ = ps.methods(o, L, bk, len(t["budgets"]), t["pools"])
        idx = {k: m[k] for k in MEASURED}                       # [budget, pool] numbers of curves
        used = np.unique(np.concatenate([i.ravel() for i in idx.values()]))
        C = np.array([np.interp(np.arange(W), x["times"], bk[f"curves_L{L}"][j]) for j in used])
        ref = np.array([1 - np.cumsum(np.bincount(np.minimum(h, W), minlength=W + 1))[:W] / n for h in tau])     # [half, sweep], S(t) = P(tau > t)
        res = np.empty((len(WINDOWS), 3, 2, len(used)))         # [window, measure, half, curve]
        for a, d in enumerate(WINDOWS):
            w = W // d
            for hf in (0, 1):
                D, b, mu = np.abs(C[:, :w] - ref[hf, :w]).sum(1), C[:, :w].sum(1), ref[hf, :w].sum()
                res[a, 0, hf], res[a, 1, hf], res[a, 2, hf] = D / mu, 2 * D / (b + mu + D), np.abs(np.log(b / mu))
        res = res.mean(2)                                       # [window, measure, curve]
        at = {k: np.searchsorted(used, i) for k, i in idx.items()}
        val = np.array([res[:, :, at[k]].mean(-1) for k in MEASURED])            # [method, window, measure, budget]
        with np.load(S / f"cells/{o['tag']}_L{L}.npz") as z:
            b = [str(k) for k in z["names"]]
            for j, k in enumerate(MEASURED[:-1]):
                need_(np.allclose(val[j, 0, 0], z["point"][b.index(k)], atol=1e-9, rtol=1e-9), f"{o['tag']} L{L} {k}: the published loss is not repeated")
        v[f"{o['tag']}_L{L}"] = val
        print(o["tag"], L, flush=True)
    save(out / "measures.npz", script=sha(__file__), **v)


# ---- summary
def summary(out):
    t, r, buy = h2.load()
    data, used, info, mz = {}, {}, {}, out / "measures.npz"
    used[mz.name] = sha(mz)
    with np.load(mz) as z:
        need_(z["script"].item() == sha(__file__), "measures of another script")
        meas = {k: z[k] for k in z.files if k != "script"}
    for o in buy:
        v = choices(o, t)
        big = [L for L in o["cells"] if L >= 96]
        info[o["tag"]] = {k: dict(share_of_choices=[[float(np.mean([v[k][L][a] == j for L in big])) for j in range(len(SEVEN))] for a in range(len(t["budgets"]))]) for k in LISTS}
        for L in big:
            f = out / f"cells/{o['tag']}_L{L}.npz"
            used["cells/" + f.name] = sha(f)
            with np.load(f) as z:
                need_(z["script"].item() == sha(__file__), f"{f.name}: another script")
                data[o["T"], o["h"], L] = {k: z[k] for k in ("names", "point", "draws")}
    need_(len(data) == 28 and len(meas) == 28, "28 cells expected")
    g, G = ps.Group(data, list(data)), r["groups"]["main"]
    for a, b in (ps.MAIN, *ps.SPLIT, ("K2", "R1"), ("K3", "R1"), ("R2", "R1")):
        x, y = g.diff(a, b), G["difference"][f"{a} - {b}"]
        need_(abs(x["value"] - y["value"]) < 1e-7 and np.allclose(x["interval95"], y["interval95"], atol=1e-6, rtol=0), f"{a} - {b}: the published value is not repeated")
    x = g.diff("list:five", "R1")
    need_(abs(x["value"] - G["difference"]["pick:main - R1"]["value"]) < 1e-7, "list:five - R1 is not the main difference")
    new = [k for k in LISTS if k != "list:five"]
    other = [(k, "R1") for k in new] + [("pick:main", k) for k in new] + [(k, "R2") for k in new] + [("list:five+K2K3", "K3"), ("list:five+K2K3", "K2"), ("list:K2K3", "K3"), ("list:five+K2K3", "list:K2K3"), ("K2", "R1"), ("K3", "R1"), ("R2", "R1")]
    say = lambda q: {f"{a} - {b}": q.diff(a, b) for a, b in other}
    loss = lambda q: {k: q.loss(k) for k in (*KEEP, *P.NAMES, "K2", "K3", "hindsight", *new)}
    conds = sorted({y[:2] for y in data})
    sub = {pt.tag(*q): g.sub(lambda y: y[:2] == q) for q in conds}

    def table(keys):
        """{method: {window: {measure: mean over the cells and budgets, cells and budgets with the weights of the main group}}}."""
        w = dict(zip(g.cells, g.w))
        tot = sum(w[q] for q in keys)
        avg = sum(w[q] / tot * meas[f"{pt.tag(*q[:2])}_L{q[2]}"] for q in keys).mean(-1)     # [method, window, measure]
        return {k: {f"W/{d}": dict(zip(("main", "sym", "alog"), map(float, avg[j, a]))) for a, d in enumerate(WINDOWS)} for j, k in enumerate(MEASURED)}
    two = [q for q in conds if q in ((1.6, 0.12), (1.6, 0.14))]
    need_(len(two) == 2, "the two conditions")
    m = dict(all=table(g.cells), without_two=table([q for q in g.cells if q[:2] not in two]), condition={pt.tag(*c_): table([q for q in g.cells if q[:2] == c_]) for c_ in conds},
             cell={k: {MEASURED[j]: {f"W/{d}": dict(zip(("main", "sym", "alog"), map(float, x[j, a].mean(-1)))) for a, d in enumerate(WINDOWS)} for j in range(len(MEASURED))} for k, x in sorted(meas.items())})
    need_(abs(m["all"]["pick:main"]["W/1"]["main"] - G["loss"]["pick:main"]["all"]) < 1e-9 and abs(m["all"]["R1"]["W/1"]["main"] - G["loss"]["R1"]["all"]) < 1e-9, "the published mean losses are not repeated by the measures")
    ap_.put_json(out / "lists_measures.json", dict(note="additional analysis; does not replace the main result", budgets=t["budgets"], m=ps.M, lists={k: dict(members=list(a), weight_of_added=b) for k, (a, b) in LISTS.items()},
                 order=list(SEVEN), loss=loss(g), difference=say(g), condition={k: dict(loss=loss(q), difference=say(q)) for k, q in sub.items()}, info=info, measures=m,
                 stamp=dict(script=sha(__file__), time_factor_rate_grid_script=sha(h2.__file__), policy_score=r["script"], tables=sha(TABLES), truth=r["truth"], result=sha(S / "result.json")), files=dict(sorted(used.items()))))
    print("written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("cells", "measures", "summary"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dict(cells=lambda: cells(a.out, a.part), measures=lambda: measures(a.out), summary=lambda: summary(a.out))[a.what]()
