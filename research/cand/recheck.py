"""The numbers that the two locks of A bind, computed again in another way. Written from the specifications: nothing is
imported from policy.py, policy_tables.py, policy_apply.py or refit.py. freeze.py calls it.

Usage (CPU), it prints no loss, curve or choice:
  recheck.py tables TABLES               loss matrices and numbers of parents
  recheck.py choices TABLES OBS WORK     counts, log likelihoods, posteriors, choices, measured curves; failed refits keep candidate 3
Not computed again: the fitted constants and the curves of a refit that did not fail (they need the simulation).
"""
import json
import sys
from pathlib import Path

import numpy as np

FIVE = ["1", "2", "3", "4", "5"]
SETS = {"main": FIVE, **{f"seed{s}": ["1", "2", "3", f"4s{s}", f"5s{s}"] for s in range(3)}}
# rule: (set of curves, floor, weights before the data, factor of the log likelihood)
RULES = {"main": ("main", 1e-3, [1, 1, 1, 1, 1], 1), "eps_small": ("main", 1e-4, [1, 1, 1, 1, 1], 1), "eps_large": ("main", 1e-2, [1, 1, 1, 1, 1], 1),
         "family": ("main", 1e-3, [2, 2, 2, 1, 1], 1), "temper4": ("main", 1e-3, [1, 1, 1, 1, 1], 1 / 4), "temper16": ("main", 1e-3, [1, 1, 1, 1, 1], 1 / 16),
         "no_1": ("main", 1e-3, [0, 1, 1, 1, 1], 1), "no_2": ("main", 1e-3, [1, 0, 1, 1, 1], 1), "no_3": ("main", 1e-3, [1, 1, 0, 1, 1], 1), "no_45": ("main", 1e-3, [1, 1, 1, 0, 0], 1),
         **{s: (s, 1e-3, [1, 1, 1, 1, 1], 1) for s in ("seed0", "seed1", "seed2")}}
CLOSE = 1e-9                                                    # two expected losses nearer than this may be ordered either way by rounding


def need(ok, text):
    if not ok:
        raise SystemExit("recheck: " + text)


def loss(a, b):
    return float(np.abs(a - b).sum() / b.sum())


def every(x, k):
    return np.interp(np.arange(x["W"]), x["times"], x["S"][k])


def price(L, times):
    """Updates and public bytes of one parent: L^2 a sweep up to the last record, one byte a block and record."""
    return L * L * times[-1], len(times) * (L // 2) ** 2


def tables(f):
    t = json.loads(Path(f).read_text())
    for o in t["conditions"]:
        for L, x in o["cells"].items():
            full = {k: every(x, k) for k in x["S"]}
            need(set(x["D"]) == set(SETS), f"{o['tag']} L{L}: loss matrices {sorted(x['D'])}")
            for s, names in SETS.items():
                D = [[loss(full[a], full[b]) for b in names] for a in names]
                need(np.shape(x["D"][s]) == (5, 5) and np.allclose(x["D"][s], D, rtol=1e-9, atol=1e-12), f"{o['tag']} L{L} {s}: not the losses between the curves")
        if "bt" not in o:
            continue
        p = {L: price(int(L), b) for L, b in o["bt"].items()}
        big = max(p, key=int)
        for N in map(str, t["budgets"]):                        # a quarter of the bytes for each size, unless the updates end first
            top = [int(N) * v for v in p["32"]]
            share = top[1] // len(p)                            # bytes of one size
            n = {L: share // v[1] for L, v in p.items()}
            used = sum(n[L] * p[L][0] for L in p)
            if used > top[0]:                                   # every size by the same factor, rounded down
                n = {L: k * top[0] // used for L, k in n.items()}
            need(o["parents"][N] == n, f"{o['tag']} {N}: parents {o['parents'][N]}, not {n}")
            m = min(top[0] // p[big][0], top[1] // p[big][1])
            need(o["parents_measured"][N] == m, f"{o['tag']} {N}: {o['parents_measured'][N]} parents of the measured curve, not {m}")


def measured(n, times, W):
    """Straight lines between the records, then the rate of the last interval; flat when that interval is empty."""
    alive = 1 - np.cumsum(n)[:-1] / np.sum(n)
    x, t = np.interp(np.arange(W), [0, *times], [1.0, *alive]), np.arange(W)
    before = alive[-2] if len(alive) > 1 else 1.0
    if alive[-1] == 0:
        x[t > times[-1]] = 0
    elif before > alive[-1]:
        k = (np.log(before) - np.log(alive[-1])) / (times[-1] - (times[-2] if len(times) > 1 else 0))
        x[t > times[-1]] = alive[-1] * np.exp(-k * (t[t > times[-1]] - times[-1]))
    else:
        x[t > times[-1]] = alive[-1]
    return x


def least(E, got, text):
    """got must be the smallest of E; the first one when two are the same."""
    E = np.asarray(E)
    need(0 <= got < len(E) and np.isfinite(E[got]) and E[got] <= E.min() + CLOSE, text)
    return got == int(np.argmin(E))


def choices(tables_file, obs, work):
    """Returns how often two expected losses were so near that the order is a matter of rounding."""
    t, near, work = json.loads(Path(tables_file).read_text()), 0, Path(work)
    with np.load(obs) as z:
        seen = {k: z[k] for k in z.files}
    for o in t["conditions"]:
        if "bt" not in o:
            continue
        fit = json.loads((work / f"fit_{o['tag']}.json").read_text())["budgets"]
        with np.load(work / f"pred_{o['tag']}.npz") as z:
            pred = {k: z[k] for k in z.files}
        names = list(next(iter(o["cells"].values()))["S"])
        K, big = {L: len(b) for L, b in o["bt"].items()}, max(o["bt"], key=int)
        chance = {L: {k: -np.diff([1.0, *np.interp(b, o["cells"][L]["times"], s), 0.0]) for k, s in o["cells"][L]["S"].items()} for L, b in o["bt"].items()}
        full = {L: np.array([every(x, k) for k in FIVE]) for L, x in o["cells"].items()}
        for i, N in enumerate(map(str, t["budgets"])):
            need(len(fit[N]) == t["pools"], f"{o['tag']} {N}: {len(fit[N])} pools")
            for p, r in enumerate(fit[N]):
                at = f"{o['tag']} {N} pool {p}"
                n = {L: np.bincount(seen[f"{o['tag']}_L{L}"][p, :o["parents"][N][L]], minlength=K[L] + 1) for L in K}
                m = np.bincount(seen[f"{o['tag']}_L{big}"][p, :o["parents_measured"][N]], minlength=K[big] + 1)
                need(all(r["counts"][L] == n[L].tolist() for L in K) and r["measured"] == m.tolist(), f"{at}: counts")
                need(set(r["pick"]) == {*RULES, "by_loss"}, f"{at}: rules {sorted(r['pick'])}")
                for v, (s, eps, prior, factor) in RULES.items():
                    ll = np.array([sum(float(n[L] @ np.log((1 - eps) * chance[L][k] + eps / (K[L] + 1))) for L in K) for k in SETS[s]])
                    w = np.array(prior) * np.exp(factor * np.minimum(0, ll - ll[np.array(prior) > 0].max()))
                    w = w / w.sum()
                    if v == "main" or v.startswith("seed"):
                        need(np.allclose(r["loglik"][v], ll, rtol=1e-9) and np.allclose(r["posterior"][v], w, rtol=1e-6, atol=1e-12), f"{at} {v}: likelihood or posterior")
                    for L, x in o["cells"].items():
                        E = np.array([sum(w[b] * x["D"][s][a][b] for b in range(5)) if prior[a] else np.inf for a in range(5)])
                        near += not least(E, r["pick"][v][L], f"{at} {v} L{L}: not the smallest expected loss")
                        need(names[pred[f"pick:{v}|L{L}"][i, p]] == SETS[s][r["pick"][v][L]], f"{at} {v} L{L}: another curve than the choice")
                see = {L: measured(n[L], o["bt"][L], o["cells"][L]["W"]) for L in K}
                E = [np.mean([loss(full[L][a], see[L]) for L in K]) for a in range(5)]
                need(len(set(r["pick"]["by_loss"].values())) == 1, f"{at} by_loss: one candidate for all cells")
                near += not least(E, next(iter(r["pick"]["by_loss"].values())), f"{at} by_loss: not the smallest loss")
                for L, x in o["cells"].items():
                    S = pred[f"curves_L{L}"]
                    need(names[pred[f"pick:by_loss|L{L}"][i, p]] == FIVE[r["pick"]["by_loss"][L]], f"{at} by_loss L{L}: another curve")
                    need(np.allclose(S[pred[f"measured|L{L}"][i, p]], measured(m, o["bt"][big], x["W"])[x["times"]], atol=1e-12), f"{at} L{L}: measured curve")
                    for k, v, form in (("R1", "main", "R1"), ("R2", "main", "R2"), ("R1:eps_small", "eps_small", "R1"), ("R1:eps_large", "eps_large", "R1")):
                        if r["fit"][v][form]["failed"]:
                            need(S[pred[f"{k}|L{L}"][i, p]].tolist() == x["S"]["3"], f"{at} L{L} {k}: a failed refit that is not candidate 3")
    return near


if __name__ == "__main__":
    if sys.argv[1] == "tables":
        tables(sys.argv[2])
        print("ok")
    else:
        print("ok, orders within rounding:", choices(*sys.argv[2:5]))
