"""Additional analysis of the holdout test: choices among copies of the NG model that differ in the nucleation rate,
and the time-scale factor. It replaces nothing in the main result.

Usage (repository root, python, CPU, CUDA_VISIBLE_DEVICES= ):
  holdout_time_factor_rate_grid.py curves OUT [--threads 12]     OUT/grid_<tag>.npz: candidate 3 with its nucleation rate times 2^(j/2), j = -16..16
  holdout_time_factor_rate_grid.py cells OUT [--part i/n]        OUT/cells/<tag>_L<L>.npz: losses and 2000 resamples of the 28 main cells
  holdout_time_factor_rate_grid.py summary OUT                   OUT/time_factor_rate_grid.json

Questions and rules:
grid:<set>:<rule>  a choice among copies of candidate 3 that differ only in the nucleation rate, from the counts of the main choice. Likelihood, floor,
                   flat prior, ties as in policy.py. Rule EL: smallest expected loss, as in the main choice. Rule ML: largest likelihood.
                   Sets (multipliers of the frozen rate): n5x2 = 1/4..4 by 2; n5x4 = 1/16..16 by 4; n17x2 = 1/256..256 by 2; n33 = the same by sqrt 2.
                   Question: does the loss of the choice against R1 remain when the candidates are the model of R1?
mix:main           the survival curves of candidates 1-5 averaged with the posterior of the main choice.
scale:<k>          every curve of k (candidates 1-5, K2, K3) with one time factor a for all sizes, S(t / a), a = 2^(i/16), |i| <= 96, by likelihood at the
                   four small sizes. Equal likelihood: the a nearest to 1. scale:pick = the scaled candidate (1-5) with the largest likelihood.
                   Beyond the end of a known curve it is kept flat; scale0:<k> is the same with 0 there. The fit always uses the flat form.
                   Question: is one fitted number enough for the other predictors too?
agree              how often the main choice is the candidate with the largest likelihood; R1 rate / frozen rate.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/cand"))
import policy_score as ps                                       # noqa: E402
from policy_score import P, ap_, pt                             # noqa: E402
from policy import c                                            # noqa: E402

S, Q = ROOT / "results/a_final/score_copy", ROOT / "results/a_query"
TABLES = ROOT / "results/a_policy/frozen/tables.json"
J = np.arange(-16, 17)                                          # rate = frozen rate x 2^(j / 2)
GRIDS = dict(n5x2=range(-4, 5, 2), n5x4=range(-8, 9, 4), n17x2=range(-16, 17, 2), n33=range(-16, 17))
A = np.arange(-96, 97)                                          # a = 2^(i / 16)
A = A[np.argsort(np.abs(A), kind="stable")]                     # argmax then takes the one nearest to 1
SCALED = (*P.NAMES, "K2", "K3")
KEEP = ("pick:main", "R1", "R2", "measured")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


def need(ok, text):
    if not ok:
        raise SystemExit("holdout_time_factor_rate_grid: " + text)


def load():
    t, r = pt.load(TABLES), json.loads((S / "result.json").read_text())
    need(sha(TABLES) == r["stamp"]["tables"] and sha(ps.__file__) == r["script"] and sha(S / "truth.npz") == r["truth"], "not the files of the result")
    need(pt.code() == r["stamp"]["code"], "not the code of the result")
    buy = [o for o in t["conditions"] if "parents" in o]
    need(len(buy) == 7 and list(t["budgets"]) == [256, 1024, 4096] and t["pools"] == 64, "7 conditions, 3 budgets and 64 pools expected")
    return t, r, buy


def fits(o, t):
    """[budget][pool] of the saved fits, with sizes as numbers in the counts."""
    b = json.loads((Q / f"work/fit_{o['tag']}.json").read_text())["budgets"]
    return [[dict(x, n={int(L): np.array(v) for L, v in x["counts"].items()}) for x in b[str(N)]] for N in t["budgets"]]


def save(f, **v):
    tmp = f.with_name(f".{f.stem}.{platform.node()}.{os.getpid()}.npz")
    np.savez_compressed(tmp, **v)
    tmp.replace(f)


# ---- curves
def curves(out, threads):
    _, _, buy = load()
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        for o in buy:
            f = out / f"grid_{o['tag']}.npz"
            if f.exists():
                continue
            got = {L: [] for L in o["cells"]}
            for j in J:
                R = ap_.new_refit_curves(sim, o)                # a new object each time: it keeps every run
                for L, x in o["cells"].items():
                    got[L].append(R.curve(L, x["W"], o["I3"] * 2.0 ** (j / 2), o["t3"])[x["times"]])
            for L, x in o["cells"].items():
                need(np.allclose(got[L][list(J).index(0)], x["S"]["3"], atol=2e-9, rtol=0), f"{o['tag']} L{L}: the frozen candidate 3 is not repeated here")
            save(f, script=sha(__file__), tables=sha(TABLES), **{f"L{L}": np.array(v) for L, v in got.items()})
            print(o["tag"], flush=True)


# ---- the new choices
def stretch(times, s, a, tail):
    """S(t / a) on the grid; beyond the last known point the last value (tail None) or tail."""
    return np.interp(times / a, times, s, right=tail)


def choices(o, t, grid):
    """{name: (kind, values [budget, pool])}: what every pool chose or fitted, from the counts only."""
    F, sizes = fits(o, t), list(o["bt"])
    get = lambda g: np.array([[g(x) for x in row] for row in F])
    v = {}
    q = {L: np.array([P.shares(s, o["cells"][L]["times"], o["bt"][L]) for s in grid[L]]) for L in sizes}
    ll = get(lambda x: P.loglik(q, x["n"], P.EPS))              # [budget, pool, rate]
    for name, js in GRIDS.items():
        at = np.array([list(J).index(j) for j in js])
        v[f"grid:{name}:ML"] = {L: at[ll[..., at].argmax(-1)] for L in o["cells"]}
        v[f"grid:{name}:EL"] = {}
        for L, x in o["cells"].items():
            D = P.losses(np.array([np.interp(np.arange(x["W"]), x["times"], s) for s in grid[L][at]]))
            v[f"grid:{name}:EL"][L] = at[np.array([[P.choose(y, D)[0] for y in row] for row in ll[..., at]])]
    best = []
    for k in SCALED:
        q = {L: np.array([P.shares(stretch(np.array(o["cells"][L]["times"]), np.array(o["cells"][L]["S"][k]), 2.0 ** (i / 16), None), o["cells"][L]["times"], o["bt"][L]) for i in A]) for L in sizes}
        x = get(lambda r: P.loglik(q, r["n"], P.EPS))
        v[f"scale:{k}"] = A[x.argmax(-1)]
        best.append(x.max(-1))
    v["scale:pick"] = np.array(best[:5]).argmax(0)
    v["posterior"] = get(lambda x: x["posterior"]["main"])
    return v


def bank(o, L, t, pred, grid, v):
    """The curves of one cell and the numbers of every method in them: what policy_score.cell takes. Equal curves are kept once."""
    x, names = o["cells"][L], list(pt.CURVES)
    times, B, known, m = np.array(x["times"]), [np.array(x["S"][k]) for k in names], {}, {}
    nN, pools = len(t["budgets"]), t["pools"]

    def put(s):
        if s.tobytes() not in known:
            known[s.tobytes()] = len(B)
            B.append(s)
        return known[s.tobytes()]
    for k in KEEP:
        i = pred[f"{k}|L{L}"]
        m[k] = np.array([[put(pred[f"curves_L{L}"][j]) for j in row] for row in i])
    for k, i in v.items():
        if k.startswith("grid:"):
            m[k] = np.array([[put(grid[L][j]) for j in row] for row in i[L]])
    five = np.array([x["S"][k] for k in P.NAMES])
    m["mix:main"] = np.array([[put(w @ five / w.sum()) for w in row] for row in v["posterior"]])
    for form, tail in (("scale", None), ("scale0", 0.0)):
        for k in SCALED:
            m[f"{form}:{k}"] = np.array([[put(stretch(times, np.array(x["S"][k]), 2.0 ** (i / 16), tail)) for i in row] for row in v[f"scale:{k}"]])
        m[f"{form}:pick"] = np.array([[m[f"{form}:{P.NAMES[v['scale:pick'][a, p]]}"][a, p] for p in range(pools)] for a in range(nN)])
    b = np.array(B)
    need(np.isfinite(b).all() and np.allclose(b[:, 0], 1, atol=1e-12) and b.min() >= 0 and b.max() <= 1 + 1e-12 and (np.diff(b, axis=1) <= 1e-12).all(), f"{o['tag']} L{L}: not a survival curve")
    return {f"curves_L{L}": b} | {f"{k}|L{L}": i for k, i in m.items()}


# ---- cells
def cells(out, part):
    t, r, buy = load()
    i, n = map(int, part.split("/"))
    need(0 <= i < n, "part is i/n, i from 0")
    (out / "cells").mkdir(exist_ok=True)
    todo = sorted(((o, L) for o in buy for L in o["cells"] if L >= 96), key=lambda q: -q[0]["cells"][q[1]]["W"])
    need(len(todo) == 28, "28 cells expected")
    bound = {k.rsplit("/", 1)[-1]: h for k, h in json.loads((ROOT / "results/a_policy/locks_copy/A_PRED.json").read_text())["files"].items()}
    for o, L in todo[i::n]:
        f = out / f"cells/{o['tag']}_L{L}.npz"
        if f.exists():
            continue
        for k in (f"fit_{o['tag']}.json", f"pred_{o['tag']}.npz"):
            need(sha(Q / "work" / k) == bound[k], f"{k} is not the one that A_PRED binds")
        with np.load(out / f"grid_{o['tag']}.npz") as z:
            need(z["tables"].item() == sha(TABLES) and z["script"].item() == sha(__file__), "curves of another script or table")
            grid = {K: z[f"L{K}"] for K in o["cells"]}
        with np.load(Q / f"work/pred_{o['tag']}.npz") as z:
            pred = {k: z[k] for k in z.files if k.endswith(f"L{L}")}
        with np.load(S / "truth.npz") as z:
            tau = z[f"{o['tag']}_L{L}"]
        v = choices(o, t, grid)
        x = ps.cell(o, L, tau, bank(o, L, t, pred, grid, v), t["budgets"], t["pools"])
        with np.load(S / f"cells/{o['tag']}_L{L}.npz") as z:    # the published losses and resamples come out again
            a, b = [str(k) for k in x["names"]], [str(k) for k in z["names"]]
            for k in (*KEEP, *P.NAMES, "single", "K2", "K3", "hindsight"):
                need(np.allclose(x["point"][a.index(k)], z["point"][b.index(k)], atol=1e-9, rtol=1e-9) and np.allclose(x["draws"][:, a.index(k)], z["draws"][:, b.index(k)], atol=1e-6, rtol=1e-6), f"{o['tag']} L{L} {k}: the published loss is not repeated")
        save(f, names=x["names"], point=x["point"], draws=x["draws"], script=sha(__file__), grid=sha(out / f"grid_{o['tag']}.npz"))
        print(f.name, flush=True)


# ---- summary
def summary(out):
    t, r, buy = load()
    data, used, info = {}, {}, {}
    for o in buy:
        f = out / f"grid_{o['tag']}.npz"
        used[f.name] = sha(f)
        with np.load(f) as z:
            grid = {L: z[f"L{L}"] for L in o["cells"]}
        v, F = choices(o, t, grid), fits(o, t)
        ratio = np.array([[x["fit"]["main"]["R1"]["I"] / o["I3"] for x in row] for row in F])
        ml = np.array([[int(np.argmax(x["loglik"]["main"])) for x in row] for row in F])
        pick = {L: np.array([[x["pick"]["main"][str(L)] for x in row] for row in F]) for L in o["cells"] if L >= 96}
        three = lambda a: [[float(y) for y in np.percentile(row, [0, 50, 100])] for row in a]
        info[o["tag"]] = dict(R1_rate_over_frozen=three(ratio), choice_is_ML=np.mean([p == ml for p in pick.values()], axis=(0, 2)).tolist(),
                              choice_is_development_candidate=np.mean([p == P.NAMES.index(P.SINGLE) for p in pick.values()], axis=(0, 2)).tolist(),
                              largest_posterior=[float(x.max(-1).mean()) for x in v["posterior"]],
                              time_factor={k: three(2.0 ** (v[f"scale:{k}"] / 16)) for k in SCALED}, time_factor_at_end={k: int((np.abs(v[f"scale:{k}"]) == 96).sum()) for k in SCALED},
                              scaled_choice=[np.bincount(row, minlength=5).tolist() for row in v["scale:pick"]],
                              grid_at_end={k: int(np.isin(v[f"grid:{k}:ML"][96], [list(J).index(min(js)), list(J).index(max(js))]).sum()) for k, js in GRIDS.items()},
                              grid_rule_differs={k: float(np.mean([v[f"grid:{k}:ML"][L] != v[f"grid:{k}:EL"][L] for L in pick])) for k in GRIDS})
        for L in pick:
            f = out / f"cells/{o['tag']}_L{L}.npz"
            used["cells/" + f.name] = sha(f)
            with np.load(f) as z:
                need(z["script"].item() == sha(__file__) and z["grid"].item() == used[f"grid_{o['tag']}.npz"], f"{f.name}: another script or grid")
                data[o["T"], o["h"], L] = {k: z[k] for k in ("names", "point", "draws")}
    g, G = ps.Group(data, list(data)), r["groups"]["main"]
    for a, b in (ps.MAIN, *ps.SPLIT, ("K2", "R1"), ("K3", "R1"), ("R2", "R1")):
        x, y = g.diff(a, b), G["difference"][f"{a} - {b}"]
        need(abs(x["value"] - y["value"]) < 1e-7 and np.allclose(x["interval95"], y["interval95"], atol=1e-6, rtol=0), f"{a} - {b}: the published value is not repeated")
    new = [k for k in g.i if k.split(":")[0] in ("grid", "mix", "scale", "scale0")]
    need(len(new) == 25, "25 new methods expected")
    other = [(k, "R1") for k in new] + [("pick:main", k) for k in new if not k.startswith("grid")] + [("K2", "R1"), ("K3", "R1"), ("3", "R1"), ("R2", "R1"), ("K3", "R2"), ("pick:main", "K3"), ("scale:K3", "K3"), ("scale:K2", "K2"), ("scale:3", "3")]
    say = lambda q: {f"{a} - {b}": q.diff(a, b) for a, b in other}
    loss = lambda q: {k: q.loss(k) for k in (*KEEP, *P.NAMES, "K2", "K3", "hindsight", *new)}
    sub = {pt.tag(*q): g.sub(lambda y: y[:2] == q) for q in sorted({y[:2] for y in data})}
    ap_.put_json(out / "time_factor_rate_grid.json", dict(note="additional analysis; does not replace the main result", budgets=t["budgets"], m=ps.M, loss=loss(g), difference=say(g),
                 condition={k: dict(loss=loss(q), difference=say(q)) for k, q in sub.items()}, info=info,
                 stamp=dict(script=sha(__file__), policy_score=r["script"], tables=sha(TABLES), truth=r["truth"], result=sha(S / "result.json")), files=dict(sorted(used.items()))))
    print("written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("curves", "cells", "summary"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dict(curves=lambda: curves(a.out, a.threads), cells=lambda: cells(a.out, a.part), summary=lambda: summary(a.out))[a.what]()
