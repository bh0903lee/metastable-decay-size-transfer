"""Further analyses of the seven test conditions from saved results only (CPU; no Ising simulation).

  e1: one_droplet.json
  e2: distribution_shape.json
  e3: window_and_radius.json
  e4: growth_velocity.json
  e5a: check_time_grid.json
  e5b: check_random_numbers.json
  e5c: check_factor_grid.json
  e6: refit_and_scaled_theory.json

Usage (repository root, CUDA_VISIBLE_DEVICES= ): analysis.py test | e1 (all parts), then e1sum | e23 | e4 | e5a | e5b | e5c | e6  [--threads 20] [--part i/n (e1)]
Output: out/<part>.json next to this file, released as results/a_final/further/<name>.json (e1: also out/e1_cells). test: the one-droplet law and its fit on made-up data.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise SystemExit("run with CUDA_VISIBLE_DEVICES= (empty)")
import numpy as np                                              # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/a_dev"), str(ROOT / "research/cand")]
import holdout_time_factor_rate_grid as h2                                   # noqa: E402
from holdout_time_factor_rate_grid import P, Q, S, ap_, c, need, ps, pt, sha # noqa: E402
from policy import dd, rf                                       # noqa: E402

OUT = HERE / "out"
TAB = HERE / "unit_speed_times"                                   # reversal times of the refit at unit speed (seed SEED_LIK); not released
NETS = ROOT / "results/models/learned_v1"
RUN = {"4": "cnn_final/F_K2_R2_lr0.0003_s{}", "5": "attention_final/F_K4_R2_lr0.001_s{}"}
SMALL, BIG = (24, 32, 48, 64), (96, 128, 192, 256)
STRONG = ("T1.6_h0.12", "T1.6_h0.14")
SEED_E2, SEED_LIK_B, SEED_PRED_B, SEED_BOOT_R = 20270201, 20270202, 20270203, 20270204
RSHIFT = math.log(1.8) / math.log(5)                            # (Q50 - Q10) / (Q90 - Q50) of a shifted exponential


def put(name, v):
    OUT.mkdir(exist_ok=True)
    v = dict(clean(v), stamp=dict(script=sha(__file__), tables=sha(h2.TABLES), truth=sha(S / "truth.npz")))
    ap_.put_json(OUT / f"{name}.json", v)
    print("written", name, flush=True)


def clean(v):
    """Plain types; numbers that are not defined become null."""
    v = c.plain(v)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def bound(o):
    """The fit and prediction files of a condition are those of the locked predictions."""
    b = {k.rsplit("/", 1)[-1]: h for k, h in json.loads((ROOT / "results/a_policy/locks_copy/A_PRED.json").read_text())["files"].items()}
    for k in (f"fit_{o['tag']}.json", f"pred_{o['tag']}.npz"):
        need(sha(Q / "work" / k) == b[k], f"{k} is not the locked file")


def truth(o, L):
    with np.load(S / "truth.npz") as z:
        return z[f"{o['tag']}_L{L}"]


def ref_curves(tau, W):
    return np.array([dd.curve(x, W) for x in tau])


def loss(C, ref):
    """Mean over the two halves, [curve]; C [curve, sweep]."""
    return np.mean([np.abs(C - s).sum(1) / s.sum() for s in ref], 0)


def on_table(Sfull, times):
    """A curve on every sweep, read back from its values on the table times, as the paper scores predictions."""
    return np.interp(np.arange(Sfull.shape[-1]), times, Sfull[times])


# ---- the one-droplet law with growth over half of the box
class One(P.Refit):
    """P.Refit (same grid of I / v, delays, floor, parabola, failure) with the law of the first droplet alone:
    P(tau > t) = exp(-I L^2 max(0, t - t_d - g)), g = max(0, L / sqrt(2 pi) - r0) / v, t = 1, 2, ..."""

    def __init__(self, gv, I3, t3, r0, bt, hi):
        self.gv, self.I3, self.t3, self.r0, self.bt, self.hi = gv, I3, int(t3), r0, bt, int(hi)
        I, d = 10.0 ** c.RHO * gv, np.arange(max(self.hi, self.t3) + 1)
        self.F = {L: 1 - np.exp(-I[:, None, None] * L * L * np.maximum(0.0, np.asarray(bt[L])[None] - d[:, None] - self.g(L))[None]) for L in bt}

    def g(self, L):
        return max(0.0, L / math.sqrt(2 * math.pi) - self.r0) / self.gv

    def curve(self, L, W, I, t_i):
        return np.exp(-I * L * L * np.maximum(0.0, np.arange(W) - t_i - self.g(L)))


def one_of(o, a=1.0, bt=None):
    return One(o["gv"] * a, o["I3"], o["t3"], o["r0"], o["bt"] if bt is None else bt, o["hi"])


def fit_all(R, F, diag=None):
    """Fits [budget][pool]. diag (a dict): per form and budget, the largest likelihood per trajectory on the grid and where it lies BEFORE a failed fit is replaced:
    at the lowest or the highest rate of the grid; for R2 at delay 0 or at the largest delay; and the number of failed fits."""
    tab, out = R.table(P.EPS), []
    for a, row in enumerate(F):
        out.append([])
        for x in row:
            f = R.fit(tab, x["n"])
            out[-1].append(f)
            if diag is None:
                continue
            ll, n = sum(tab[L] @ x["n"][L] for L in x["n"]), sum(v.sum() for v in x["n"].values())
            for form, m in (("R1", ll[:, [R.t3]]), ("R2", ll[:, :R.hi + 1])):
                k, t = np.unravel_index(int(np.argmax(m)), m.shape)
                d = diag.setdefault(form, [dict(n=0, failed=0, rate_low=0, rate_high=0, delay_zero=0, delay_top=0, grid_loglik=0.0) for _ in F])[a]
                d["n"] += 1
                d["failed"] += bool(f[form]["failed"])
                v = m[:, t] == m[k, t]                          # the same largest value up to an end counts as that end
                d["rate_low"] += int(v[:k + 1].all())
                d["rate_high"] += int(v[k:].all())
                d["delay_zero"] += int(form == "R2" and t == 0)
                d["delay_top"] += int(form == "R2" and t == R.hi)
                d["grid_loglik"] += float(m[k, t] / n) / len(row)
    return out


# ---- E1
def e1_bank(o, L, t, pred, F, R, fits):
    x, names = o["cells"][L], list(pt.CURVES)
    times, B, known, m = np.array(x["times"]), [np.array(x["S"][k]) for k in names], {}, {}

    def add(s):
        if s.tobytes() not in known:
            known[s.tobytes()] = len(B)
            B.append(s)
        return known[s.tobytes()]
    for k in h2.KEEP:
        m[k] = np.array([[add(pred[f"curves_L{L}"][j]) for j in row] for row in pred[f"{k}|L{L}"]])
    for form in ("R1", "R2"):
        m[f"one:{form}"] = np.array([[add(R.curve(L, x["W"], y[form]["I"], y[form]["t_i"])[times]) for y in row] for row in fits])
        m[f"same:{form}"] = np.array([[add(R.curve(L, x["W"], y["fit"]["main"][form]["I"], y["fit"]["main"][form]["t_i"])[times]) for y in row] for row in F])
    b = np.array(B)
    need(np.isfinite(b).all() and np.allclose(b[:, 0], 1) and b.min() >= 0 and (np.diff(b, axis=1) <= 1e-12).all(), "not a survival curve")
    return {f"curves_L{L}": b} | {f"{k}|L{L}": i for k, i in m.items()}


def repeated(x, o, L, keys=("R1", "R2", "pick:main", "3", "5", "K3", "hindsight")):
    """The published losses and resamples come out again."""
    with np.load(S / f"cells/{o['tag']}_L{L}.npz") as z:
        a, b = [str(k) for k in x["names"]], [str(k) for k in z["names"]]
        for k in keys:
            need(np.allclose(x["point"][a.index(k)], z["point"][b.index(k)], atol=1e-9, rtol=0) and np.allclose(x["draws"][:, a.index(k)], z["draws"][:, b.index(k)], atol=1e-6, rtol=0), f"{o['tag']} L{L} {k}: not repeated")


def pred_of(o):
    with np.load(Q / f"work/pred_{o['tag']}.npz") as z:
        return {k: z[k] for k in z.files}


def e1(part):
    t, _, buy = h2.load()
    d = OUT / "e1_cells"
    d.mkdir(parents=True, exist_ok=True)
    i, n = map(int, part.split("/"))
    for o in buy[i::n]:
        bound(o)
        F, R, pred, diag = h2.fits(o, t), one_of(o), pred_of(o), {}
        fits = fit_all(R, F, diag)
        # log likelihood per trajectory of the final curves at the small sizes: the same function for both laws; own counts, and those of the next replicate
        ll = {k: np.zeros((2, len(F), t["pools"])) for k in ("R1", "R2", "one:R1", "one:R2")}
        for a, row in enumerate(F):
            for p, x in enumerate(row):
                for k in ll:
                    f = k.split(":")[-1]
                    if ":" in k:
                        q = {L: P.shares(R.curve(L, o["cells"][L]["W"], fits[a][p][f]["I"], fits[a][p][f]["t_i"])[o["cells"][L]["times"]], o["cells"][L]["times"], o["bt"][L]) for L in o["bt"]}
                    else:
                        q = {L: P.shares(pred[f"curves_L{L}"][pred[f"{k}|L{L}"][a, p]], o["cells"][L]["times"], o["bt"][L]) for L in o["bt"]}
                    for j, y in enumerate((x, row[(p + 1) % len(row)])):
                        ll[k][j, a, p] = P.loglik(q, y["n"], P.EPS) / sum(v.sum() for v in y["n"].values())
        info = dict(ends=diag, trajectories=[int(sum(v.sum() for v in row[0]["n"].values())) for row in F], loglik={k: v.mean(2).tolist() for k, v in ll.items()},
                    I_over_I0={f: [float(np.median([y[f]["I"] for y in row]) / o["I3"]) for row in fits] for f in ("R1", "R2")}, t_d={f: [float(np.median([y[f]["t_i"] for y in row])) for row in fits] for f in ("R1", "R2")})
        for L in BIG:
            f = d / f"{o['tag']}_L{L}.npz"
            x = ps.cell(o, L, truth(o, L), e1_bank(o, L, t, {k: v for k, v in pred.items() if k.endswith(f"L{L}")}, F, R, fits), t["budgets"], t["pools"])
            repeated(x, o, L)
            h2.save(f, names=x["names"], point=x["point"], draws=x["draws"], script=sha(__file__))
        ap_.put_json(d / f"{o['tag']}.json", dict(info, script=sha(__file__)))
        print(o["tag"], flush=True)


def group(where, tags=None):
    t, _, buy = h2.load()
    data = {}
    for o in buy:
        for L in BIG:
            with np.load(where / f"{o['tag']}_L{L}.npz") as z:
                data[o["T"], o["h"], L] = {k: z[k] for k in ("names", "point", "draws")}
                if "script" in z.files and where.parent == OUT:
                    need(z["script"].item() == sha(__file__), "cells of another script")
    return ps.Group(data, list(data)), {o["tag"]: (o["T"], o["h"]) for o in buy}


def e1_summary():
    g, tags = group(OUT / "e1_cells")
    small = {k: json.loads((OUT / f"e1_cells/{k}.json").read_text()) for k in tags}
    need(all(x["script"] == sha(__file__) for x in small.values()), "small sizes of another script")
    pairs = [("one:R2", "R2"), ("one:R1", "R1"), ("same:R2", "R2"), ("same:R1", "R1"), ("one:R2", "one:R1")]
    say = lambda q: dict(loss={k: q.loss(k) for k in ("R1", "R2", "one:R1", "one:R2", "same:R1", "same:R2", "2")}, difference={f"{a} - {b}": q.diff(a, b) for a, b in pairs})
    put("e1", dict(all=say(g), strong=say(g.sub(lambda q: q[:2] in [tags[k] for k in STRONG])), weak=say(g.sub(lambda q: q[:2] not in [tags[k] for k in STRONG])),
                   condition={k: say(g.sub(lambda q: q[:2] == v)) for k, v in tags.items()}, cell={f"{k}_L{L}": say(g.sub(lambda q: q == (*v, L))) for k, v in tags.items() for L in BIG},
                   small=small))


# ---- E2, E3
def qshape(values, counts, n):
    """(Q10, Q50, Q90) of integer times: values increasing, counts [..., value], n in all (unreversed ones count in n only). nan where the share is not reached."""
    F = np.cumsum(counts, -1) / n
    out = []
    for p in (0.1, 0.5, 0.9):
        ok = F >= p - 1e-12
        j = ok.argmax(-1)
        f1 = np.take_along_axis(F, j[..., None], -1)[..., 0]
        m = np.take_along_axis(counts, j[..., None], -1)[..., 0] / n
        with np.errstate(divide="ignore", invalid="ignore"):
            q = values[j] - 1 + (p - (f1 - m)) / m
        out.append(np.where(ok.any(-1), q, np.nan))
    return np.array(out)


def ratio(q):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (q[1] - q[0]) / (q[2] - q[1])


def shape_of(tau, W, rng=None, boot=0):
    """(R, quantiles) of a sample of whole sweeps, values above W = not reversed; with resamples also [2.5, 97.5] and the share of resamples in which Q90 is not
    reached. nan where a quantile is not reached; no interval when the point or a single resample is not defined."""
    v, k = np.unique(tau, return_counts=True)
    n, live = len(tau), v <= W
    if not live.any():
        q = np.full(3, np.nan)
        return (np.nan, q, None, 1.0) if boot else (np.nan, q)
    q = qshape(v[live], k[live].astype(float), n)
    if not boot:
        return float(ratio(q)), q
    b = np.concatenate([qshape(v[live], rng.multinomial(n, k / n, size=min(100, boot - a))[:, live].astype(float), n) for a in range(0, boot, 100)], axis=1)
    r = ratio(b)
    return float(ratio(q)), q, np.percentile(r, [2.5, 97.5]).tolist() if np.isfinite(r).all() and np.isfinite(ratio(q)) else None, float(np.isnan(b[2]).mean())


def one_shape(o, L, I, d, W):
    """R of the one-droplet law, whole sweeps, the same rule and window."""
    a, b = 1 / (I * L * L), d + one_of(o, bt={}).g(L)
    F = lambda t: 1 - math.exp(-max(0.0, t - b) / a)
    q = []
    for p in (0.1, 0.5, 0.9):
        k = max(1, math.ceil(b - a * math.log(1 - p) - 1e-9))
        if k > W:
            return float("nan")
        q.append(k - 1 + (p - F(k - 1)) / (F(k) - F(k - 1)))
    return float(ratio(np.array(q)))


def constants(o, t):
    x = [y["fit"]["main"]["R2"] for y in h2.fits(o, t)[-1]]
    I, d = float(np.median([y["I"] for y in x])), float(np.median([y["t_i"] for y in x]))
    Lx = (o["gv"] / I) ** (1 / 3)
    return I, d, Lx, Lx / o["gv"]


def net_tau(o, L, k, s):
    with np.load(NETS / RUN[k].format(s) / f"{o['tag']}_L{L}/tau_{o['tag']}_L{L}.npz") as z:
        need(int(z["W"]) == o["cells"][L]["W"], "another window")
        return np.where(z["tau"] < 0, z["W"] + 1, z["tau"])


def e23(threads):
    t, _, buy = h2.load()
    rows, line = [], []
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        for i, x in enumerate(np.geomspace(0.08, 20, 29)):
            n = 40000 if x < 4 else 10000
            u = sim(64, (x / 64) ** 3, 1.0, 0.0, n, 64, SEED_E2 + 1000 + i) * x / 64          # units of t_x = L_x / v, L_x = 64 / x
            q, rng = np.quantile(u, [0.1, 0.5, 0.9]), np.random.default_rng([SEED_E2, i])
            b = np.quantile(rng.choice(u, (200, n)), [0.1, 0.5, 0.9], axis=1)
            line.append(dict(x=float(x), R=float(ratio(q)), se=float(ratio(b).std()), mean=float(u.mean()), mean_se=float(u.std() / math.sqrt(n)), n=n))
        for o in buy:
            I, d, Lx, tx = constants(o, t)
            for L in SMALL + BIG:
                W, tau = o["cells"][L]["W"], truth(o, L).ravel()
                R, q, ci, bad = shape_of(tau, W, np.random.default_rng([SEED_BOOT_R, round(10 * o["T"]), round(100 * o["h"]), L]), 2000)
                a, b = (sim(L, I, o["gv"], r0, 32768, 64, SEED_E2 + j) for j, r0 in enumerate((0.0, o["r0"])))
                ng = np.maximum(1, np.ceil(d + b)).astype(np.int64)
                at = [net_tau(o, L, "5", s) for s in range(3)]
                mu, cut = float(np.minimum(tau, W).mean()), (W - d) / tx
                num = (mu - d) / tx
                den = dict(r0_zero=(a / tx).mean(), r0_zero_cut=np.minimum(a / tx, cut).mean(), r0=(b / tx).mean(), r0_cut=np.minimum(b / tx, cut).mean())
                rows.append(dict(tag=o["tag"], L=L, x=L / Lx, left=float((tau > W).mean()), R=R, ci=ci, no_Q90=bad, q=q.tolist(), R_NG=shape_of(ng, W)[0], R_one=one_shape(o, L, I, d, W),
                                 R_att=shape_of(np.concatenate(at), W)[0], R_nets=[shape_of(y, W)[0] for y in at], mean=mu, scaled=num, ratio={k: num / float(v) for k, v in den.items()}))
            print(o["tag"], flush=True)
    ok = [r for r in rows if np.isfinite([r["R"], r["R_NG"], r["R_one"]]).all()]
    for r in rows:
        r["minus_NG"], r["minus_one"] = r["R"] - r["R_NG"], r["R"] - r["R_one"]
    res = lambda v, k: dict(n=0) if not v else dict(n=len(v), mean_abs=float(np.mean([abs(r["R"] - r[k]) for r in v])), signed=[float(min(r["R"] - r[k] for r in v)), float(max(r["R"] - r[k] for r in v))])
    sel = dict(small=lambda r: r["L"] <= 64, target=lambda r: r["L"] >= 96, all=lambda r: True, target_strong=lambda r: r["L"] >= 96 and r["tag"] in STRONG)
    big = [r for r in rows if r["L"] >= 96]
    put("e2", dict(shifted_exponential=RSHIFT, line=line, rows=[{k: v for k, v in r.items() if k not in ("ratio", "scaled", "mean")} for r in rows], missing=[[r["tag"], r["L"], [k for k in ("R", "R_NG", "R_one") if not np.isfinite(r[k])]] for r in rows if r not in ok],
                   residual={s: {k: res([r for r in ok if f(r)], k) for k in ("R_NG", "R_one")} for s, f in sel.items()}))
    put("e3", dict(rows=[{k: r[k] for k in ("tag", "L", "x", "mean", "scaled", "ratio", "left")} for r in rows], range={k: [min(r["ratio"][k] for r in big), max(r["ratio"][k] for r in big)] for k in big[0]["ratio"]},
                   range_all={k: [min(r["ratio"][k] for r in rows), max(r["ratio"][k] for r in rows)] for k in big[0]["ratio"]},
                   range_strong={k: [min(r["ratio"][k] for r in big if r["tag"] in STRONG), max(r["ratio"][k] for r in big if r["tag"] in STRONG)] for k in big[0]["ratio"]}))


# ---- E4, E5: refits from tables of unit-speed times
class Rows:
    """Sorted unit-speed times of one size at the rates 10^RHO, made when asked for; between two rows every order statistic is interpolated in the logarithm."""

    def __init__(self, sim, L, r0, G, seed, n=None):
        self.sim, self.a, self.keep = sim, (L, r0, n or c.N_PRED, G, seed), {}

    def row(self, k):
        if k not in self.keep:
            L, r0, n, G, seed = self.a
            self.keep[k] = np.sort(self.sim(L, 10.0 ** c.RHO[k], 1.0, r0, n, G, seed))
        return self.keep[k]

    def times(self, x):
        u = (x - c.RHO[0]) / 0.025
        k = min(max(int(np.floor(u + 1e-9)), 0), len(c.RHO) - 2)
        f = min(max(0.0, u - k), 1.0)
        return self.row(k) if f < 1e-9 else np.maximum(self.row(k), 1e-300) ** (1 - f) * np.maximum(self.row(k + 1), 1e-300) ** f


class FromTable(P.Refit):
    """P.Refit with the shares taken from saved unit-speed times {L: [rate, run] sorted} at the speed gv."""

    def __init__(self, tab, gv, o):
        self.gv, self.I3, self.t3, self.bt, self.hi, self.F = gv, o["I3"], int(o["t3"]), o["bt"], int(o["hi"]), {}
        for L in o["bt"]:
            k = (np.asarray(o["bt"][L])[None] - np.arange(max(self.hi, self.t3) + 1)[:, None]) * 1.0
            self.F[L] = np.stack([np.searchsorted(r / gv, k, side="right") / len(r) for r in tab[L]])


def table(o):
    f = TAB / f"table_{o['tag']}.npz"
    need(sha(f) == f.with_name(f.name + ".sha256").read_text().strip(), f"{f.name} changed")
    with np.load(f) as z:
        need(np.array_equal(z["rhos"][-len(c.RHO):], c.RHO) and float(z["r0"]) == o["r0"], "another table")
        return {L: z[f"L{L}"][-len(c.RHO):] for L in SMALL}


def same_fits(new, F, tag):
    for a, b in zip([y for row in new for y in row], [y["fit"]["main"] for row in F for y in row]):
        for k in ("R1", "R2"):
            need(abs(a[k]["I"] / b[k]["I"] - 1) < 1e-9 and a[k]["t_i"] == b[k]["t_i"] and a[k]["failed"] == b[k]["failed"], f"{tag}: the saved refit is not repeated")


def steps(t0, d, W):
    return dd.curve(np.minimum(np.maximum(1, d + np.ceil(t0)), W + 1).astype(np.int64), W)


def e4(threads):
    t, _, buy = h2.load()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        for o in buy:
            F, tab, pred, res = h2.fits(o, t), table(o), pred_of(o), {}
            rows = {L: Rows(sim, L, o["r0"], c.G_PRED, c.SEED_PRED) for L in BIG}
            for a in (1.0, 0.8, 0.9, 1.1, 1.2):
                R, One_ = FromTable(tab, o["gv"] * a, o), one_of(o, a)
                diag, diag1 = {}, {}
                fits, ones = fit_all(R, F, diag), fit_all(One_, F, diag1)
                if a == 1.0:
                    same_fits(fits, F, o["tag"])
                q = dict(search={"NG": diag, "one": diag1}, loss={}, budgets={})      # search: grid_loglik is the largest likelihood per trajectory on the grid, not that of the final curve
                for m, v in (("", fits), ("one:", ones)):
                    for k in ("R1", "R2"):
                        I = np.array([[y[k]["I"] for y in row] for row in v])
                        q["budgets"][m + k] = dict(I_over_I0=(np.median(I, 1) / o["I3"]).tolist(), t_d=[float(np.median([y[k]["t_i"] for y in row])) for row in v],
                                                   Lx=np.median((R.gv / I) ** (1 / 3), 1).tolist(), tx=np.median((I * R.gv ** 2) ** (-1 / 3), 1).tolist())
                for L in BIG:
                    x = o["cells"][L]
                    W, times, ref = x["W"], np.array(x["times"]), ref_curves(truth(o, L), x["W"])
                    for k in ("R1", "R2"):
                        C = np.array([on_table(steps(rows[L].times(np.log10(y[k]["I"] / R.gv)) / R.gv, y[k]["t_i"], W), times) for y in fits[-1]])
                        E = np.array([on_table(One_.curve(L, W, y[k]["I"], y[k]["t_i"]), times) for y in ones[-1]])
                        l, m = loss(C, ref), loss(E, ref)
                        q["loss"].setdefault(k, {})[L] = float(l.mean())
                        q["loss"].setdefault("one:" + k, {})[L] = float(m.mean())
                        if a == 1.0:
                            old = np.array([np.interp(np.arange(W), times, pred[f"curves_L{L}"][j]) for j in pred[f"{k}|L{L}"][-1]])
                            q.setdefault("check", {}).setdefault(k, {})[L] = dict(curve=float(np.abs(old - C).max()), loss=float(np.abs(loss(old, ref) - l).max()))
                res[str(a)] = q
                if a == 1.0:
                    print(o["tag"], "largest differences of the interpolated curves", q["check"], flush=True)
                need(a != 1.0 or all(v["loss"] < 2e-3 for k in q["check"].values() for v in k.values()), f"{o['tag']}: the interpolated curves are too far from the saved ones")
                del R
            out[o["tag"]] = res
            print(o["tag"], {k: round(np.mean(list(v["loss"]["R2"].values())), 4) for k, v in res.items()}, flush=True)
    # scatter of the measured speeds of the development conditions about their regression, and with one field left out
    clk = json.loads((ROOT / "results/a_dev/stage2/stage2_clock.json").read_text())["slab"]
    cond, lv = [tuple(x) for x in clk["cells"]], np.log(clk["v"])
    X, off = np.array([[1, 1 / T] for T, h in cond]), np.log([h for T, h in cond])
    par = c.lsq(X, lv - off)
    need(np.allclose(par, json.loads((ROOT / "results/a_policy/frozen/fit_F.json").read_text())["speed"]["params"]["v1"], atol=1e-9), "not the regression of the speed")
    left = [float(np.exp(lv[i] - off[i] - X[i] @ c.lsq(X[np.array([q[1] != cond[i][1] for q in cond])], (lv - off)[np.array([q[1] != cond[i][1] for q in cond])]))) for i in range(len(cond))]
    mean = {a: {k: float(np.mean([list(out[g][a]["loss"][k].values()) for g in out])) for k in ("R1", "R2", "one:R1", "one:R2")} for a in out[STRONG[0]]}
    put("e4", dict(mean=mean, condition=out, speed=dict(conditions=cond, measured_over_fitted=np.exp(lv - off - X @ par).tolist(), measured_over_left_out=left)))


def e5a(threads):
    t, _, buy = h2.load()
    out, th = [], json.loads((ROOT / "results/models/theory_v1/fits.json").read_text())["splits"]["F"]["K3"]
    import theory
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        for o in buy:
            bound(o)
            F, pred, RC = h2.fits(o, t), pred_of(o), ap_.new_refit_curves(sim, o)
            p = theory.parameters(th, o["T"], o["h"])
            for L in BIG:
                x = o["cells"][L]
                W, times, ref = x["W"], np.array(x["times"]), ref_curves(truth(o, L), x["W"])
                full = {k: [dd.curve(np.concatenate([net_tau(o, L, k, s) for s in range(3)]), W)] for k in ("4", "5")}
                full["3"] = [steps(sim(L, o["I3"], o["gv"], o["r0"], c.N_PRED, c.G_PRED, c.SEED_PRED), o["t3"], W)]
                full["K3"] = [steps(sim(L, p["I"], p["v"], p["r0"], c.N_PRED, c.G_PRED, c.SEED_PRED), 0, W)]
                for k in ("R1", "R2"):
                    y = [y["fit"]["main"][k] for y in F[-1]]
                    need(not any(z["failed"] for z in y), "a failed fit")
                    full[k] = [RC.curve(L, W, z["I"], z["t_i"]) for z in y]
                    need(np.allclose(np.array(full[k])[:, times], pred[f"curves_L{L}"][pred[f"{k}|L{L}"][-1]], atol=2e-9, rtol=0), f"{o['tag']} L{L} {k}: the saved predictions are not repeated")
                RC.keep.clear()
                for k, C in full.items():
                    if k in x["S"]:
                        need(np.allclose(C[0][times], x["S"][k], atol=2e-9, rtol=0), f"{o['tag']} L{L} {k}: the frozen curve is not repeated")
                    C = np.array(C)
                    out.append(dict(tag=o["tag"], L=L, key=k, steps=float(loss(C, ref).mean()), grid=float(loss(np.array([on_table(s, times) for s in C]), ref).mean())))
            print(o["tag"], flush=True)
    keys = sorted({r["key"] for r in out})
    avg = lambda k, m, tags=None: float(np.mean([r[m] for r in out if r["key"] == k and (tags is None or r["tag"] in tags)]))
    dif = lambda a, b, tags=None: {m: avg(a, m, tags) - avg(b, m, tags) for m in ("steps", "grid")}
    put("e5a", dict(rows=out, mean={k: {m: avg(k, m) for m in ("steps", "grid")} for k in keys}, difference={"R2 - R1": dif("R2", "R1"), "5 - R1": dif("5", "R1"), "K3 - R1": dif("K3", "R1"), "3 - R1": dif("3", "R1")}, largest_change=max(abs(r["steps"] - r["grid"]) for r in out)))


def e5b(threads):
    t, _, buy = h2.load()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        sim = c.Sim(Path(tmp), threads)
        for o in buy:
            F, tab, G = h2.fits(o, t), table(o), c.G_PRED
            bound(o)
            x = [np.log10(y["fit"]["main"][k]["I"] / o["gv"]) for row in F for y in row for k in ("R1", "R2")]
            new = np.flatnonzero((c.RHO >= min(x) - 0.5) & (c.RHO <= max(x) + 0.5))
            for L in SMALL:
                tab[L] = tab[L].copy()
                for k in new:
                    tab[L][k] = np.sort(sim(L, 10.0 ** c.RHO[k], 1.0, o["r0"], rf.NSIM, G, SEED_LIK_B))
            fits = fit_all(FromTable(tab, o["gv"], o), F[-1:])[0]
            need(not any(y[k]["failed"] for y in fits for k in y) and all(new[0] < (np.log10(y[k]["I"] / o["gv"]) - c.RHO[0]) / 0.025 < new[-1] for y in fits for k in y), f"{o['tag']}: a new fit is outside of the new rows")
            pred, q = pred_of(o), dict(rows=len(new), I_change={k: float(np.median([a[k]["I"] / b["fit"]["main"][k]["I"] for a, b in zip(fits, F[-1])])) for k in ("R1", "R2")}, loss={})
            for L in BIG:
                x = o["cells"][L]
                W, times, ref = x["W"], np.array(x["times"]), ref_curves(truth(o, L), x["W"])
                for k in ("R1", "R2"):
                    C = np.array([on_table(steps(sim(L, y[k]["I"], o["gv"], o["r0"], c.N_PRED, 128, SEED_PRED_B), y[k]["t_i"], W), times) for y in fits])
                    old = np.array([np.interp(np.arange(W), times, pred[f"curves_L{L}"][j]) for j in pred[f"{k}|L{L}"][-1]])
                    q["loss"].setdefault(k, {})[L] = [float(loss(old, ref).mean()), float(loss(C, ref).mean())]
                sel = np.array([np.interp(np.arange(W), times, pred[f"curves_L{L}"][j]) for j in np.unique(pred[f"pick:main|L{L}"][-1])])
                l = dict(zip(np.unique(pred[f"pick:main|L{L}"][-1]).tolist(), loss(sel, ref)))
                q["loss"].setdefault("pick:main", {})[L] = [float(np.mean([l[j] for j in pred[f"pick:main|L{L}"][-1]]))] * 2
            out[o["tag"]] = q
            print(o["tag"], len(new), q["loss"], flush=True)
    mean = lambda k, v=None: [float(np.mean([out[g]["loss"][k][L][j] for g in (v or out) for L in BIG])) for j in (0, 1)]
    z = {}
    for o in buy:                                               # the old values are the published ones of this budget
        for L in BIG:
            with np.load(S / f"cells/{o['tag']}_L{L}.npz") as y:
                for k in ("R1", "R2", "pick:main"):
                    need(abs(y["point"][[str(n) for n in y["names"]].index(k), -1] - out[o["tag"]]["loss"][k][L][0]) < 1e-9, f"{o['tag']} L{L} {k}: the published loss is not repeated")
    for a, b in (("pick:main", "R1"), ("R2", "R1")):
        x, y = mean(a), mean(b)
        z[f"{a} - {b}"] = dict(old=x[0] - y[0], new=x[1] - y[1], change=(x[1] - y[1]) - (x[0] - y[0]))
    put("e5b", dict(budget=4096, condition=out, difference=z, mean={k: mean(k) for k in ("R1", "R2", "pick:main")}, by_condition={g: {k: mean(k, [g]) for k in ("R1", "R2")} for g in out}))


def e5c():
    t, _, buy = h2.load()
    A2 = np.arange(-192, 193)
    A2 = A2[np.argsort(np.abs(A2), kind="stable")]
    out = {}
    for o in buy:
        F, q = h2.fits(o, t), {}
        for name, A, st in (("old", h2.A, 16), ("half", A2, 32)):
            Pr = {L: np.array([P.shares(h2.stretch(np.array(o["cells"][L]["times"]), np.array(o["cells"][L]["S"]["3"]), 2.0 ** (i / st), None), o["cells"][L]["times"], o["bt"][L]) for i in A]) for L in o["bt"]}
            q[name] = np.array([[2.0 ** (A[int(np.argmax(P.loglik(Pr, x["n"], P.EPS)))] / st) for x in row] for row in F])
        res = dict(factor={k: [np.percentile(row, [0, 50, 100]).tolist() for row in v] for k, v in q.items()}, loss={k: {} for k in q}, tail={}, fixed={})
        for L in BIG:
            x = o["cells"][L]
            W, times, s, ref = x["W"], np.array(x["times"]), np.array(x["S"]["3"]), ref_curves(truth(o, L), x["W"])
            res["fixed"][L] = float(loss(np.interp(np.arange(W), times, s)[None], ref)[0])
            for k, v in q.items():
                u = np.unique(v)
                C = np.array([np.interp(np.arange(W), times, h2.stretch(times, s, a, None)) for a in u])
                l = dict(zip(u.tolist(), loss(C, ref)))
                res["loss"][k][L] = float(np.mean([[l[a] for a in row] for row in v]))
                if k == "half":
                    far = np.arange(W)[None] / u[:, None] > W - 1
                    d = np.mean([(np.abs(C - r) * far).sum(1) / r.sum() for r in ref], 0)
                    dl = dict(zip(u.tolist(), d))
                    res["tail"][L] = float(np.mean([[dl[a] for a in row] for row in v]))
        for L in BIG:
            with np.load(ROOT / f"results/a_final/time_factor_rate_grid/cells/{o['tag']}_L{L}.npz") as z:
                need(abs(z["point"][[str(k) for k in z["names"]].index("scale:3")].mean() - res["loss"]["old"][L]) < 1e-9, "the published loss of the factor is not repeated")
        out[o["tag"]] = res
        print(o["tag"], flush=True)
    m = lambda f, g=None: float(np.mean([list(f(out[k]).values()) for k in (g or out)]))
    mean = {n: dict(fixed=m(lambda r: r["fixed"], g), old=m(lambda r: r["loss"]["old"], g), half=m(lambda r: r["loss"]["half"], g), tail=m(lambda r: r["tail"], g)) for n, g in (("all", None), *((k, [k]) for k in out))}
    for x in mean.values():
        x.update(tail_share=x["tail"] / x["half"] if x["half"] else None, factor_minus_fixed_old=x["old"] - x["fixed"], factor_minus_fixed_half=x["half"] - x["fixed"])
    put("e5c", dict(condition=out, mean=mean))


def e6():
    q2 = json.loads((ROOT / "results/a_final/time_factor_rate_grid/time_factor_rate_grid.json").read_text())
    for f, h in q2["files"].items():
        if f.startswith("cells/"):
            need(sha(ROOT / "results/a_final/time_factor_rate_grid" / f) == h, f"{f} changed")
    g, tags = group(ROOT / "results/a_final/time_factor_rate_grid/cells")
    x = g.diff("R2", "R1")
    need(abs(x["value"] - q2["difference"]["R2 - R1"]["value"]) < 1e-9, "the published difference is not repeated")
    put("e6", dict(all=g.diff("R2", "scale:K3"), condition={k: g.sub(lambda q: q[:2] == v).diff("R2", "scale:K3") for k, v in tags.items()}))


def test():
    """Made-up data: the law against a direct simulation of it, the discretisation, and the fit with exact shares and with samples."""
    t, _, buy = h2.load()
    rng = np.random.default_rng(1)
    for o in (buy[0], buy[1], buy[-1]):
        R = one_of(o)
        I, d = o["I3"] * 0.3, max(1, o["t3"] // 2)
        for L in (24, 256):
            tau = np.maximum(1, d + np.ceil(R.g(L) + rng.exponential(1 / (I * L * L), 200000)))
            W = int(min(tau.max(), 200000)) + 1
            need(np.abs(dd.curve(np.minimum(tau, W + 1).astype(np.int64), W) - R.curve(L, W, I, d)).max() < 0.006, "the law is not the simulated one")
            k, q = np.unique(tau, return_counts=True)
            need(abs(ratio(qshape(k, q.astype(float), len(tau))) - one_shape(o, L, I, d, 10 ** 9)) < 0.02, "R of the law")
        n = {L: np.diff(np.concatenate([[0], 1 - np.exp(-I * L * L * np.maximum(0, np.array(o["bt"][L]) - d - R.g(L))), [1]])) * 1e6 for L in o["bt"]}
        f = R.fit(R.table(0.0 + 1e-12), n)
        print(o["tag"], "exact shares: I / true", f["R2"]["I"] / I, "delay", f["R2"]["t_i"], "true", d)
        need(abs(f["R2"]["I"] / I - 1) < 0.03 and abs(f["R2"]["t_i"] - d) <= max(2, 0.03 * d), "the fit does not find the law")
        m = {L: np.bincount(rf.intervals(np.maximum(1, d + np.ceil(R.g(L) + rng.exponential(1 / (I * L * L), 1000))), np.array(o["bt"][L])), minlength=14) for L in o["bt"]}
        f = R.fit(R.table(P.EPS), m)
        print("   samples of 1000:", f["R2"]["I"] / I, f["R2"]["t_i"])
        z = {L: np.eye(14)[13] * 100 for L in o["bt"]}         # nothing reversed: the rate is not known
        need(R.fit(R.table(P.EPS), z)["R1"]["failed"], "a fit without reversals must fail")
    n, x = shape_of(np.array([4] * 8 + [6] * 2), 5, rng, 200), shape_of(np.full(10, 6), 5, rng, 200)
    need(np.isnan(n[0]) and n[2] is None and 0 < n[3] < 1 and np.isnan(x[0]) and x[3] == 1.0 and np.isnan(one_shape(buy[0], 24, 1e-12, 5, 10)), "unreached quantiles")
    json.dumps(clean(dict(a=n[0], q=n[1], b=n[2])), allow_nan=False)
    e = np.ceil(rng.exponential(5000, 400000) + 100).astype(int)
    need(abs(shape_of(e, 10 ** 9)[0] - RSHIFT) < 0.005 and np.isnan(shape_of(np.where(e > 3000, 3001, e), 3000)[0]), "R of a shifted exponential")
    print("test ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("test", "e1", "e1sum", "e23", "e4", "e5a", "e5b", "e5c", "e6"))
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args()
    dict(test=test, e1=lambda: e1(a.part), e1sum=e1_summary, e23=lambda: e23(a.threads), e4=lambda: e4(a.threads), e5a=lambda: e5a(a.threads), e5b=lambda: e5b(a.threads), e5c=e5c, e6=e6)[a.what]()
