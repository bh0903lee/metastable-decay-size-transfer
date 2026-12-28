"""Losses, intervals and verdicts of the frozen choices against the true curves.

Usage (repository root, CPU):
  policy_score.py cells TABLES WORK TRUTH OUT [--part i/n]   OUT/<tag>_L<L>.npz for every cell: point values and 2000 resamples
  policy_score.py summary TABLES WORK OUT RESULT.json

WORK: output of policy_apply.py. TRUTH: npz with <tag>_L<L> = reversal times [half, parent], a parent without a reversal above W.
Tables of the final run, and any tables with a holdout condition or a size of 96 or more, are scored only in a tree with the registered locks, with the files that A_POLICY and A_PRED bind and the truth of loaders.py (frozen()).
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
import policy_apply as ap_                                      # noqa: E402
import policy_tables as pt                                      # noqa: E402
from policy import c, dd, rf                                    # noqa: E402

BOOT, SEED_BOOT, M, DELTA, CHUNK = 2000, 20261224, 0.02, 0.05, 512
HALF = 16384                                                    # parents of one half of a final cell
CHECK_LOCKS = True                                              # only the tests with made-up files switch it off; the result says so
PRIORS = {v: x[1] for v, x in P.VARIANTS.items() if v.startswith("no_")}


# ---- the final run
def need(ok, text):
    if not ok:
        raise SystemExit(text)


def frozen(tables_file, tables, work, truth=None):
    """Registered locks, and every input is the file that they bind. Returns what the outputs carry along; "" for a
    development test. What a development test is comes from its cells, not from the word that the tables write about
    themselves."""
    held = any(round(o["T"], 6) == 1.6 or round(abs(o["h"]), 6) == 0.12 or any(int(L) >= 96 for L in o["cells"]) for o in tables["conditions"])
    if tables["what"] != "final" and not held:
        return ""
    if not CHECK_LOCKS:
        return "locks not checked: made-up files"
    from loaders import lib, plan
    locks = plan.verify_locks(plan.REQUIRED["A"])
    pol, pred = (json.loads((plan.LOCKS / f"{k}.json").read_text()) for k in plan.REQUIRED["A"])
    need(c.sha(tables_file) == pol["files"][pol["roles"]["tables"]], "not the tables that A_POLICY binds")
    code = {p.rsplit("/", 1)[-1]: pol["files"][p] for p in pol["roles"]["scoring_code"]}
    need(code.get("policy_score.py") == c.sha(__file__), "not the scoring code that A_POLICY binds")
    bound = {p.rsplit("/", 1)[-1]: pred["files"][p] for p in pred["roles"]["choices"]}
    for one in tables["conditions"]:
        if "parents" in one:
            for k in (f"pred_{one['tag']}.json", f"pred_{one['tag']}.npz", f"fit_{one['tag']}.json"):
                need(c.sha(work / k) == bound.get(k), f"{k} is not the one that A_PRED binds")
    v = dict(locks=locks)
    if truth is not None:
        f = truth.with_suffix(".json")
        need(f.exists(), f"{f} is missing: the truth comes from loaders.py truth")
        m = json.loads(f.read_text())
        need(m["locks"] == locks and m["tables_sha256"] == c.sha(tables_file) and m["truth_sha256"] == c.sha(truth), "the truth was loaded under other locks or tables, or it changed")
        tasks, blocks = {r["task"] for r in plan._rows(plan.ROOT / "registry" / "final_keys.jsonl")}, {}
        for k, o in m["outputs"].items():                       # the list covers 16 blocks of every cell, with registered finals only
            need(k in tasks, f"{k} is not a registered final")
            blocks.setdefault(o["cell"], []).extend(range(*o["blocks"]))
        need(len(blocks) == sum(len(o["cells"]) for o in tables["conditions"]) and all(sorted(b) == list(range(16)) for b in blocks.values()), "the truth list does not cover 16 blocks of every cell")
        with np.load(truth) as z:
            for one in tables["conditions"]:
                for L, x in one["cells"].items():
                    t = z[f"{one['tag']}_L{L}"]
                    need(t.shape == (2, HALF) and t.dtype.kind == "i" and t.min() >= 1 and t.max() <= x["W"] + 1, f"{one['tag']} L{L}: 2 x {HALF} reversal times expected")
        v["truth_files_sha256"] = c.sha(f)
    return json.dumps(v, sort_keys=True)


# ---- one cell
def losses(bank, tail, S):
    """|bank - S| summed over the sweeps, / the sum of S. bank [curve, sweep], tail [curve]: what is left where every S is 0; S [draw, sweep]."""
    out = np.repeat(tail[None], len(S), 0)
    buf = np.empty((len(bank), CHUNK))
    for a in range(0, bank.shape[1], CHUNK):
        b = bank[:, a:a + CHUNK]
        x = buf[:, :b.shape[1]]
        for i, s in enumerate(S[:, a:a + CHUNK]):
            np.subtract(b, s, out=x)
            np.abs(x, out=x)
            out[i] += x.sum(1)
    return out / S.sum(1)[:, None]


def crossed(bank, tail, S):
    """[curve]: the side of each difference is read in one half of the truth and its size in the other, so that the noise
    of the truth does not add to the loss of a curve that is nearly exact. S [half, sweep]."""
    d = bank[None] - S[:, None]
    return np.mean([((np.sign(d[1 - k]) * d[k]).sum(1) + tail) / S[k].sum() for k in (0, 1)], 0)


def methods(one, L, pred, nN, pools):
    """({method: numbers of its curves [budget, pool]}, {name: candidate numbers of a hindsight choice})."""
    names = list(pt.CURVES)
    fixed = {k: names.index(k) for k in ("1", "2", "3", "4", "5", "KJMA", "K2", "K3")}
    fixed["single"] = names.index(P.SINGLE)
    hind = {"hindsight": [names.index(k) for k in P.NAMES]}
    if pred is not None:
        fixed["single:no_45"] = names.index(P.single("no_45"))
        hind.update({f"hindsight:{v}": [i for i, w in enumerate(x) if w > 0] for v, x in PRIORS.items()})
    for s in ("seed0", "seed1", "seed2"):
        fixed[f"single:{s}"] = names.index(pt.SETS[s][P.NAMES.index(P.SINGLE)])
        hind[f"hindsight:{s}"] = [names.index(k) for k in pt.SETS[s]]
    m = {k: np.full((nN, pools), i) for k, i in fixed.items()}
    if pred is not None:
        m.update({k.split("|")[0]: pred[k] for k in pred if k.endswith(f"|L{L}")})
    return m, hind


def values(loss, idx, hind, pick):
    """loss [half, curve] -> [method, budget]: pool means, and the choice in one half scored in the other. pick: pools of the draw."""
    v = [loss[:, i][..., pick].mean((0, 2)) for i in idx]
    for h in hind:
        x = loss[:, h]
        v.append(np.full(len(idx[0]), (x[1, x[0].argmin()] + x[0, x[1].argmin()]) / 2))
    return np.array(v)


def cell(one, L, tau, pred, budgets, pools, boot=BOOT):
    """tau [half, parent]."""
    x = one["cells"][L]
    W, n = x["W"], tau.shape[1]
    S = np.array([x["S"][k] for k in pt.CURVES]) if pred is None else pred[f"curves_L{L}"]
    if S.shape[1] != len(x["times"]):
        raise SystemExit(f"{one['tag']} L{L}: another grid")
    end = int(min(W, np.minimum(tau, W).max()))                 # from here on every resampled curve is 0, unless a parent is left at W
    bank, tail = np.empty((len(S), end)), np.empty(len(S))
    for i, s in enumerate(S):
        f = np.interp(np.arange(W), x["times"], s)
        bank[i], tail[i] = f[:end], f[end:].sum()
    m, hind = methods(one, L, pred, len(budgets), pools)
    idx, hs = list(m.values()), list(hind.values())
    hist = [np.bincount(np.minimum(t, end), minlength=end + 1) if end < W else np.bincount(np.minimum(t, W), minlength=W + 1) for t in tau]
    alive = lambda k: 1 - np.cumsum(k, axis=-1)[..., :end] / n
    ref = np.array([alive(h) for h in hist])
    point = losses(bank, tail, ref)
    both, cross = losses(bank, tail, ref.mean(0)[None])[0], crossed(bank, tail, ref)
    key = [round(one["T"] * 10), round(one["h"] * 100)]
    picks = np.random.default_rng([SEED_BOOT, *key]).integers(pools, size=(boot, pools))      # the same pools in every size and budget of a condition
    rng = np.random.default_rng([SEED_BOOT, *key, L])
    draws, mdraws = np.empty((boot, len(m) + len(hind), len(budgets)), np.float64), np.empty((boot, len(P.NAMES)))
    for a in range(0, boot, 50):
        k = min(50, boot - a)
        s = np.stack([alive(rng.multinomial(n, h / n, size=k)) for h in hist])
        one_half = np.stack([losses(bank, tail, y) for y in s], 1)                          # [draw, half, curve]
        mdraws[a:a + k] = losses(bank[:len(P.NAMES)], tail[:len(P.NAMES)], s.mean(0))
        for i in range(k):
            draws[a + i] = values(one_half[i], idx, hs, picks[a + i])
    t = np.concatenate(tau)
    noise = [rf.floor(t, W, q, np.random.default_rng([SEED_BOOT, *key, L, q])) for q in (n, 2 * n)]
    sweeps = values(point * ref.sum(1)[:, None], idx, hs, np.arange(pools))                 # the same losses in sweeps
    return dict(names=np.array([*m, *hind]), point=values(point, idx, hs, np.arange(pools)), point_sweeps=sweeps, merged=np.array([both[i].mean(1) for i in idx]),
                crossed=np.array([cross[i].mean(1) for i in idx]), draws=draws.astype(np.float32),
                candidates=point[:, :len(P.NAMES)], candidates_merged=both[:len(P.NAMES)], candidates_merged_draws=mdraws, curve_losses=point,
                life=ref.sum(1), left=np.mean(tau > W), noise=np.array(noise), parents=tau.size)


# ---- summary
def verdict(v, lo, hi):
    """An interval inside (-m, m) names no side, even when 0 is outside of it."""
    if -M < lo and hi < M:
        return "same within m"
    if hi < 0 or lo > 0:
        return ("better" if hi < 0 else "worse") + (", estimate smaller than m" if abs(v) < M else "")
    return "open"


def balance(cells):
    """Weights: sizes within a condition, then conditions."""
    n = {}
    for q in cells:
        n[q[:2]] = n.get(q[:2], 0) + 1
    return np.array([1 / n[q[:2]] / len(n) for q in cells])


class Group:
    """Cells of one category; budgets with equal weight."""

    def __init__(self, data, cells):
        self.cells, self.w = cells, balance(cells)
        self.i = {str(k): j for j, k in enumerate(data[cells[0]]["names"])}
        if any([str(k) for k in data[q]["names"]] != list(self.i) for q in cells):
            raise SystemExit("cells with different methods")
        self.d = data

    def sub(self, ok):
        v = [q for q in self.cells if ok(q)]
        return Group(self.d, v) if v else None

    def mean(self, a, what="point"):
        """[budget] or [draw, budget]."""
        return sum(w * self.d[q][what][..., self.i[a], :] for w, q in zip(self.w, self.cells))

    def loss(self, a):
        v = self.mean(a)
        return dict(all=float(v.mean()), budgets=v.tolist())

    def diff(self, a, b):
        v, r = self.mean(a) - self.mean(b), self.mean(a, "draws").astype(float) - self.mean(b, "draws")
        one = lambda x, y: dict(value=float(x), interval95=np.percentile(y, [2.5, 97.5]).tolist(), verdict=verdict(x, *np.percentile(y, [2.5, 97.5])))
        return dict(one(v.mean(), r.mean(1)), budgets=[one(v[j], r[:, j]) for j in range(len(v))])


MAIN = ("pick:main", "R1")
SPLIT = (("pick:main", "single"), ("single", "R1"), ("3", "R1"))
OTHER = (("pick:main", "hindsight"), ("R1", "hindsight"), ("pick:main", "measured"), ("measured", "R1"), ("K2", "R1"), ("K3", "R1"), ("K2", "single"), ("K3", "single"), ("R2", "R1"))
VARIANT = dict(eps_small=("pick:eps_small", "R1:eps_small"), eps_large=("pick:eps_large", "R1:eps_large"),
               **{v: (f"pick:{v}", "R1") for v in ("family", "temper4", "temper16", *PRIORS, "by_loss", "seed0", "seed1", "seed2")})
NO_QUERY = (("single", "hindsight"), ("K2", "single"), ("K3", "single"))


def say(d):
    return {f"{a} - {b}": d(a, b) for a, b in (MAIN, *SPLIT, *OTHER)}


def with_pools(g, full=True):
    """Everything that is reported for a category where parents are bought."""
    out = dict(cells=len(g.cells), loss={k: g.loss(k) for k in g.i}, loss_merged={k: g.mean(k, "merged").tolist() for k in g.i if not k.startswith("hindsight")}, difference=say(g.diff))
    for k in ("merged", "crossed"):
        out["difference_" + k] = {f"{a} - {b}": float((g.mean(a, k) - g.mean(b, k)).mean()) for a, b in (MAIN, *SPLIT)}
    if not full:
        return out
    out["temperature"] = {T: say(g.sub(lambda q: q[0] == T).diff) for T in sorted({q[0] for q in g.cells})}
    conds = sorted({q[:2] for q in g.cells})
    out["condition"] = {pt.tag(*x): say(g.sub(lambda q: q[:2] == x).diff) for x in conds}
    out["without_condition"] = {pt.tag(*x): g.sub(lambda q: q[:2] != x).diff(*MAIN) for x in conds} if len(conds) > 1 else {}
    other = {}
    for v, (a, b) in VARIANT.items():
        h = f"hindsight:{v}" if f"hindsight:{v}" in g.i else "hindsight"
        s = f"single:{v}" if f"single:{v}" in g.i else "single"
        other[v] = dict(loss=g.loss(a), main=g.diff(a, b), minus_single=g.diff(a, s), minus_hindsight=g.diff(a, h))
    out["sensitivity"] = other
    word = lambda x: x["verdict"].split(",")[0]                 # "estimate smaller than m" is a remark, not another verdict
    base = word(out["difference"][f"{MAIN[0]} - {MAIN[1]}"])
    out["verdict_changes"] = dict(sensitivity=[v for v, x in other.items() if word(x["main"]) != base], without_condition=[k for k, x in out["without_condition"].items() if word(x) != base])
    out["refit_forms_apart"] = [T for T, x in out["temperature"].items() if abs(x["R2 - R1"]["value"]) > M]
    return out


def discriminate(x):
    """In one cell: the best candidate of the merged truth against each other one, and how the two halves agree."""
    v, r = x["candidates_merged"], x["candidates_merged_draws"]
    b = int(v.argmin())
    pairs = {}
    for i, k in enumerate(P.NAMES):
        if i != b:
            lo, hi = np.percentile(r[:, i] - r[:, b], [2.5, 97.5])
            D = float(v[i] - v[b])
            pairs[k] = dict(difference=D, interval95=[lo, hi], resolved=bool((hi - lo) / 2 <= max(DELTA / 2, abs(D) / 2)), tied=bool(D < DELTA))
    h = x["candidates"]
    c1, c2 = h.argmin(1)
    return dict(best=P.NAMES[b], pairs=pairs, halves_agree=bool(c1 == c2), best_of_halves=[P.NAMES[c1], P.NAMES[c2]], lost_by_half=float((h[1, c1] - h[1, c2] + h[0, c2] - h[0, c1]) / 2))


def cost(one, N):
    """Nominal updates and public bytes of one pool, and the limit that equal bytes would pass first."""
    co = {L: rf.cost(one["T"], one["h"], L, t) for L, t in one["bt"].items()}
    top, use = [N * x for x in co[32]], lambda n: [sum(n[L] * co[L][i] for L in n) for i in (0, 1)]
    even = use({L: top[1] // len(co) // co[L][1] for L in co})
    big = max(co)
    v = dict(limit=top, used=use(one["parents"][N]), used_measured=use({big: one["parents_measured"][N]}), first="updates" if even[0] > top[0] else "bytes",
             first_measured="updates" if top[1] // co[big][1] * co[big][0] > top[0] else "bytes")
    if any(x > y for k in ("used", "used_measured") for x, y in zip(v[k], top)):
        raise SystemExit(f"{one['tag']} {N}: over the budget")
    return v


def stability(cells):
    """Stability of the comparison over the cells of a category."""
    v = [x["candidates"] for x in cells]
    return dict(cells=len(v), halves_differ=sum(not x["halves_agree"] for x in v), largest_lost_by_half=max(x["lost_by_half"] for x in v),
                pairs=sum(len(x["pairs"]) for x in v), pairs_not_resolved=sum(not p["resolved"] for x in v for p in x["pairs"].values()),
                cells_best_tied=sum(any(p["tied"] for p in x["pairs"].values()) for x in v), cells_inside_window_only=sum(x["inside_window_only"] for x in cells))


def summary(tables, work, out, want, lock=""):
    data, info, truths = {}, {}, set()
    for one in tables["conditions"]:
        if "parents" in one:
            info[one["tag"]] = ap_.same(work / f"pred_{one['tag']}.json", want)
            if c.sha(work / f"pred_{one['tag']}.npz") != info[one["tag"]]["npz"]:
                raise SystemExit(f"{one['tag']}: the curves were changed")
        for L in one["cells"]:
            with np.load(out / f"{one['tag']}_L{L}.npz") as z:
                if z["stamp"].item() != json.dumps(want, sort_keys=True) or z["script"].item() != c.sha(__file__):
                    raise SystemExit(f"{z.zip.filename} was made from other tables or code")
                was = z["frozen"].item()
                if (json.loads(was)["locks"] if lock.startswith("{") and was.startswith("{") else was) != (json.loads(lock)["locks"] if lock.startswith("{") else lock):
                    raise SystemExit(f"{z.zip.filename} was scored under other locks")
                truths.add(was)
                if z["npz"].item() != (info[one["tag"]]["npz"] if "parents" in one else ""):
                    raise SystemExit(f"{z.zip.filename} was scored with other choices")
                data[one["T"], one["h"], L] = {k: z[k] for k in z.files}
    truth, obs = {x["truth"].item() for x in data.values()}, {v["obs"] for v in info.values()}
    if len(truth) != 1 or len(obs) != 1 or len(truths) != 1:
        raise SystemExit("cells of different truth files, or choices from different parents")
    buy = {(x["T"], x["h"]) for x in tables["conditions"] if "parents" in x}
    res = dict(frozen=truths.pop(), stamp=want, script=c.sha(__file__), truth=truth.pop(), obs=obs.pop(), m=M, delta=DELTA, boot=len(next(iter(data.values()))["draws"]), budgets=tables["budgets"], pools=tables["pools"], groups={})
    if tables["what"] == "final":
        use = dict(main=lambda q: q[:2] in buy and q[2] >= 96, condition_transfer=lambda q: q[:2] in buy and q[2] <= 64)
        both = [q for q in data if q[:2] in buy]
        res["groups"]["condition_transfer_without_T1.6_h0.24_L24"] = with_pools(Group(data, [q for q in both if q[2] <= 64 and q != (1.6, 0.24, 24)]), full=False)
        for k in ("main", "condition_transfer"):
            res["groups"][k + "_without_T1.6_h0.24"] = with_pools(Group(data, [q for q in both if use[k](q) and q[:2] != (1.6, 0.24)]), full=False)
        g = Group(data, [q for q in data if q[:2] not in buy])
        res["groups"]["size_transfer"] = dict(cells=len(g.cells), loss={k: float(g.mean(k)[0]) for k in g.i}, difference={f"{a} - {b}": g.diff(a, b)["budgets"][0] for a, b in NO_QUERY})
    else:
        use = dict(main=lambda q: True)
    for k, ok in use.items():
        res["groups"][k] = with_pools(Group(data, [q for q in data if ok(q)]))
    res["cells"] = [dict(T=q[0], h=q[1], L=q[2], parents=int(x["parents"]), mean_life=x["life"].mean(), left_at_W=float(x["left"]), inside_window_only=bool(x["left"] > 0.01), noise_half=x["noise"][0], noise_merged=x["noise"][1],
                         loss={str(k): v.tolist() for k, v in zip(x["names"], x["point"])}, loss_sweeps={str(k): v.tolist() for k, v in zip(x["names"], x["point_sweeps"])},
                         candidates=discriminate(x)) for q, x in data.items()]
    if tables["what"] == "final":
        use["size_transfer"] = lambda q: q[:2] not in buy
    part = {k: [x for x in res["cells"] if ok((x["T"], x["h"], x["L"]))] for k, ok in use.items()}
    res["worst_cell"] = {g: {k: max(((max(x["loss"][k]), pt.tag(x["T"], x["h"]) + f"_L{x['L']}") for x in v), key=lambda y: y[0])
                             for k in ("pick:main", "R1", "measured", "single", "hindsight", "K2", "K3") if k in v[0]["loss"]} for g, v in part.items()}
    res["stability"] = {g: stability(v) for g, v in part.items()}
    res["applied"] = {}
    for one in tables["conditions"]:
        if "parents" not in one:
            continue
        v = info[one["tag"]]
        with np.load(work / f"pred_{one['tag']}.npz") as z:
            share = {f"L{L}": {N: np.bincount(z[f"pick:main|L{L}"][a], minlength=5).tolist() for a, N in enumerate(tables["budgets"])} for L in one["cells"]}
        G = {N: {k: dict(median_p=float(np.median([x[k][1] for x in r])), below_5_percent=int(sum(x[k][1] < 0.05 for x in r))) for k in r[0]} for N, r in v["fit_statistic"].items()}
        res["applied"][one["tag"]] = dict(parents=one["parents"], parents_measured=one["parents_measured"], cost={N: cost(one, N) for N in tables["budgets"]}, chosen=share, count=v["count"], fit_statistic=G)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for name, args in (("cells", ("tables", "work", "truth", "out")), ("summary", ("tables", "work", "out", "result"))):
        p = sub.add_parser(name)
        for k in args:
            p.add_argument(k, type=Path)
        if name == "cells":
            p.add_argument("--part", default="0/1")
    a = ap.parse_args()
    tables, want = pt.load(a.tables), ap_.stamp(a.tables)
    if tables["sha256"]["code"] != want["code"]:
        raise SystemExit("the tables were made with other code")
    if a.what == "summary":
        if a.result.exists():
            raise SystemExit(f"{a.result} exists")
        return ap_.put_json(a.result, summary(tables, a.work, a.out, want, frozen(a.tables, tables, a.work)))
    a.out.mkdir(parents=True, exist_ok=True)
    i, n = map(int, a.part.split("/"))
    todo = sorted(((one, L) for one in tables["conditions"] for L in one["cells"]), key=lambda x: -x[0]["cells"][x[1]]["W"])
    lock, truth_sha = frozen(a.tables, tables, a.work, a.truth), c.sha(a.truth)
    with np.load(a.truth) as z:                                 # no loss before every cell is there 
        if set(z.files) != {f"{one['tag']}_L{L}" for one, L in todo}:
            raise SystemExit("the truth does not hold exactly the cells of the tables")
    for one, L in todo[i::n]:
        f = a.out / f"{one['tag']}_L{L}.npz"
        if f.exists():
            continue
        pred, npz = None, ""
        if "parents" in one:
            info = ap_.same(a.work / f"pred_{one['tag']}.json", want)
            if c.sha(a.work / f"pred_{one['tag']}.npz") != info["npz"]:
                raise SystemExit(f"{one['tag']}: the curves were changed")
            npz = info["npz"]
            with np.load(a.work / f"pred_{one['tag']}.npz") as z:
                pred = {k: z[k] for k in z.files if k.endswith(f"L{L}")}
        with np.load(a.truth) as z:
            tau = z[f"{one['tag']}_L{L}"]
        r = cell(one, L, tau, pred, tables["budgets"], tables["pools"])
        tmp = f.with_name(f".{f.name}.{platform.node()}.{os.getpid()}.npz")
        np.savez_compressed(tmp, **r, stamp=json.dumps(want, sort_keys=True), script=c.sha(__file__), truth=truth_sha, npz=npz, frozen=lock)
        tmp.replace(f)
        print(f.name, flush=True)


if __name__ == "__main__":
    main()
