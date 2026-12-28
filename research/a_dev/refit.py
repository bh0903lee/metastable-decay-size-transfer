"""Development test of the refitted spatial simulation.

Usage (repository root, python): refit.py OUT_DIR [--extra DIR] [--threads 12]
OUT_DIR (new): pools.json (every fit and loss), summary.json, curves.npz, env.json, libnucgrow.so, SHA256SUMS
--extra DIR    DIR/curves_<split>.json of candidates 4 and 5, in the format of classical.py with forms "4" and "5"

For each split H (one field left out) and temperature: pools of natural parents of the left-out field at L = 24, 32
are cut into record intervals; the rate I (R1), or I and the delay t_i (R2), of candidate 3 are refitted to the
counts; everything is scored on L = 48, 64 of that field against the natural blocks 0 and 1. Loss:, mean of the losses
against each block.
"""
import argparse
import glob
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/cand"), str(ROOT / "main"), str(ROOT / "research/a_dev")]
import classical as c                                           # noqa: E402
import d6_design as dd                                          # noqa: E402
import plan                                                     # noqa: E402
import stage2_natural as sn                                     # noqa: E402

M = ROOT / "results/models/classical_v1"
BUY, AIM = (24, 32), (48, 64)
POOLS = {256: 16, 1024: 4, 4096: 1}
EPS, NSIM, SEED_LIK = 0.001, 32768, 20261221
BOOT, SEED_BOOT, TIE = 2000, 20261222, 0.01


# ---- observation
def intervals(tau, bt):
    """Number of the record interval: 0 for tau <= t_1, k for t_k < tau <= t_{k+1}, len(bt) for no reversal up to the last record."""
    return np.searchsorted(bt, tau, side="left")


def check_intervals(tr):
    """The field published at t shows the sentinel exactly when t >= tau, so cutting tau gives the public interval."""
    bad = n = files = 0
    for f in sorted(glob.glob(str(c.A / "stage1/out/*.npz"))):
        if f.endswith(".diag.npz"):
            continue
        with np.load(f, allow_pickle=False) as z:
            s = json.loads(bytes(z["_meta"]).decode())["spec"]
            if s["kind"] != "natural" or s["prep"] != "aligned" or s["L"] not in BUY or (s["T"], -s["h"], s["L"]) not in tr or "blocks" not in z:
                continue
            b, tau = z["blocks"], z["tau"]
            t = np.array(s["block_times"])
        tau = tau[:len(b)]
        want = (tau[:, None] > 0) & (t[None] >= tau[:, None])
        gone = b.reshape(*b.shape[:2], -1)[:, :, 0] == 255
        bad, n, files = bad + int((gone != want).sum()), n + gone.size, files + 1
    if bad or not files:
        raise SystemExit(f"{bad} of {n} records of {files} files disagree with tau")
    return dict(files=files, records=n, mismatches=bad)


def cost(T, h, L, bt):
    s = plan.canonical(dict(exp="A", role="query", kind="natural", T=T, h=-h, L=L, block=0, j0=0, j1=1, n_eq=0, prep="aligned",
                            block_times=list(bt), window=bt[-1], m_stride=1))
    return plan.nominal_updates(s), plan.obs_bytes(s)


def buy(co, sizes, N):
    """Parents per size: equal bytes, rounded down; all scaled down together when the updates go over ."""
    U, B = N * co[32][0], N * co[32][1]
    n = {L: B // len(sizes) // co[L][1] for L in sizes}
    u = sum(n[L] * co[L][0] for L in sizes)
    return {L: n[L] * U // u if u > U else n[L] for L in sizes}


# ---- likelihood of the refit
def mix(p):
    return (1 - EPS) * p + EPS / p.shape[-1]


def table(t0, bt, hi):
    """log probability of every interval, [t_i = 0..hi, interval]; t0: sorted simulated times at the speed of the condition."""
    k = np.asarray(bt)[None] - np.arange(hi + 1)[:, None]       # tau = max(1, t_i + ceil(t0)) <= t  <=>  t0 <= t - t_i, for t >= 1
    F = np.searchsorted(t0, k, side="right") / len(t0)
    return np.log(mix(np.diff(F, axis=1, prepend=0.0, append=1.0)))


def best(ll):
    """ll[rate, t_i] -> (index of the rate with the parabola through its neighbours, t_i, failed). Ties: smaller rate, smaller t_i."""
    k, t = np.unravel_index(np.argmax(ll), ll.shape)
    if not np.isfinite(ll).all() or k in (0, len(ll) - 1):
        return float(k), int(t), True
    a, b, d = ll[k - 1:k + 2, t]
    q = a - 2 * b + d
    return float(k + (0.5 * (a - d) / q if q < 0 else 0.0)), int(t), False


# ---- other rules
def loglik(S, times, bt, n):
    """Counts n of the intervals under a predicted curve given on times."""
    s = np.interp(bt, times, S)
    return float(n @ np.log(mix(-np.diff(s, prepend=1.0, append=0.0))))


def posterior_choice(ll, D):
    """Candidate with the smallest posterior expected loss; D[a, b]: loss of a when b is true. Ties: the first."""
    w = np.exp(np.asarray(ll) - max(ll))
    return int(np.argmin(D @ (w / w.sum())))


def measured(n, bt, W):
    """Curve through the shares alive at the records, straight lines between; after the last record the rate of the last interval."""
    s = 1 - np.cumsum(n[:-1]) / n.sum()
    t = np.arange(W)
    S = np.interp(t, np.r_[0, bt], np.r_[1.0, s])
    if s[-2] > s[-1] > 0:
        S = np.where(t > bt[-1], s[-1] * np.exp(-np.log(s[-2] / s[-1]) / (bt[-1] - bt[-2]) * np.maximum(0, t - bt[-1])), S)
    return S


def on_grid(S, W):
    g = dd.eval_grid(W)
    return np.interp(np.arange(W), g, S[g])


# ---- one condition
class Cond:
    def __init__(self, split, T, fit, form3):
        self.T, self.h = T, c.FIELDS[split]
        sp, f3 = fit["speed"], fit["cand3"][form3]
        x, o = c.Split.xv(sp["chosen"], T, self.h)
        self.gv = f3["g"] * float(np.exp(np.dot(x, sp["params"][sp["chosen"]]) + o))
        self.I3 = c.get_I(f3["p_I"], {}, T, self.h)
        self.t3 = int(round(c.get_t(f3["p_t"], {}, T, self.h)))
        self.r0 = plan.critical_radius(T, self.h)
        self.hat = {L: float(np.exp(sn.predict("c", np.array(fit["regression_c"]), T, self.h, L))) for L in BUY}
        self.bt = {L: plan.schedule(self.hat[L], 10 ** 7) for L in BUY}
        self.hi = int(min(self.hat.values()))
        if self.t3 > self.hi:
            raise SystemExit(f"{split} {T}: the transferred delay {self.t3} is over the table's end {self.hi}")
        co = {L: cost(T, self.h, L, self.bt[L]) for L in BUY}
        self.n = {N: buy(co, BUY, N) for N in POOLS}
        self.n1 = {N: buy(co, (32,), N)[32] for N in POOLS}


def cut(tau, bt, m, N, P):
    """Interval counts of P pools: pool p holds the m parents from p N on, so pool p starts at the same parent for every size and method."""
    if m > N or P * N > len(tau):
        raise SystemExit(f"{P} pools of {m} parents at steps of {N} do not fit")
    return np.stack([np.bincount(intervals(tau[p * N:p * N + m], bt), minlength=len(bt) + 1) for p in range(P)])


def fits(co, tab, counts):
    """tab[L]: log probabilities [rate, t_i, interval]; counts[L]: [pool, interval]. Returns R1 and R2 of every pool."""
    out = []
    for p in range(len(counts[BUY[0]])):
        ll = sum(tab[L] @ counts[L][p] for L in BUY)
        r = {}
        for form in ("R1", "R2"):
            k, t, bad = best(ll[:, [co.t3]] if form == "R1" else ll)
            t = co.t3 if form == "R1" else t
            r[form] = dict(I=co.I3, t_i=co.t3, failed=True) if bad else \
                dict(I=float(10 ** np.interp(k, np.arange(len(c.RHO)), c.RHO) * co.gv), t_i=t, failed=False)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--extra")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    import alock
    design = alock.doc_path("refit_design")                     # the design document of this test; its sha256 goes into env.json
    out, t_all = Path(a.out), time.time()
    out.mkdir(parents=True)
    d = c.load_inputs()[0]
    tr = {q: (int(d["W"][i]), d["tau"][i]) for i, q in enumerate(sn.CELLS)}
    if any(len(t) != 4096 for _, t in tr.values()):
        raise SystemExit("4096 parents per cell expected")
    chk = check_intervals(tr)
    print("intervals", chk, flush=True)
    used = [M / "loss_matrix.json"]
    choice = json.loads(used[0].read_text())["choice"]
    fit, curves = {}, {}
    for sp in c.FIELDS:
        used += [M / f"fit_{sp}.json", M / f"curves_{sp}.json"]
        fit[sp] = json.loads(used[-2].read_text())
        curves[sp] = {(r["T"], r["h"], r["L"]): r for r in json.loads(used[-1].read_text())}
        if a.extra:
            used.append(Path(a.extra) / f"curves_{sp}.json")
            for r in json.loads(used[-1].read_text()):
                q = curves[sp][r["T"], r["h"], r["L"]]
                if r["times"] != q["times"] or r["W"] != q["W"]:
                    raise SystemExit(f"{used[-1]}: another grid")
                for k in ("4", "5"):
                    s = np.array(r["S"][k])
                    if not (len(s) == len(q["times"]) and np.isfinite(s).all() and s[0] == 1 and s.min() >= 0 and (np.diff(s) <= 1e-12).all()):
                        raise SystemExit(f"{used[-1]} {k}: not a survival curve")
                q["S"].update({k: r["S"][k] for k in ("4", "5")})
    names = ["1", "2", "3"] + (["4", "5"] if a.extra else [])
    form = {sp: {k: choice[k]["nested"][sp]["chosen"] if k in choice else k for k in names} for sp in c.FIELDS}

    def full(sp, q, k):                                         # a candidate's curve at every sweep, in its form without this field
        r = curves[sp][q]
        return np.interp(np.arange(r["W"]), r["times"], r["S"][k])

    ref = {q: [dd.curve(t[b * 2048:(b + 1) * 2048], W) for b in (0, 1)] for q, (W, t) in tr.items() if q[2] in AIM}
    score = lambda S, q: float(np.mean([dd.loss(S, x) for x in ref[q]]))
    merged = lambda S, q: float(dd.loss(S, dd.curve(tr[q][1], tr[q][0])))
    # losses of the candidates on the target cells of every other field, for the rules without a query
    dev = {}
    for sp in c.FIELDS:
        for k in names:
            dev[sp, k] = {(T, s2): float(np.mean([score(full(s2, (T, h2, L), form[sp][k]), (T, h2, L)) for L in AIM]))
                          for s2, h2 in c.FIELDS.items() if s2 != sp for T in sn.TS}
    sim = c.Sim(out, a.threads)
    cache, rec, keep = {}, [], {}

    def curve3(co, L, W, I, t_i):
        key = (co.gv, co.r0, L, I)
        if key not in cache:
            cache[key] = np.ceil(sim(L, I, co.gv, co.r0, c.N_PRED, c.G_PRED, c.SEED_PRED))
        return dd.curve(np.minimum(np.maximum(1, t_i + cache[key]), W + 1).astype(np.int64), W)

    for sp, h in c.FIELDS.items():
        for T in sn.TS:
            t0, co = time.time(), Cond(sp, T, fit[sp], form[sp]["3"])
            aim = [(T, h, L) for L in AIM]
            for q in aim:                                       # this code must repeat the saved curve of candidate 3
                S3, r = curve3(co, q[2], tr[q][0], co.I3, co.t3), curves[sp][q]
                if not np.allclose(S3[r["times"]], r["S"][form[sp]["3"]], atol=2e-9, rtol=0):
                    raise SystemExit(f"{q}: candidate 3 is not repeated")
            single = min(names, key=lambda k: np.mean(list(dev[sp, k].values())))
            rule = min(names, key=lambda k: np.mean([v for (t, _), v in dev[sp, k].items() if t == T]))
            tab = {L: np.stack([table(np.sort(sim(L, 10.0 ** x, 1.0, co.r0, NSIM, c.G_PRED, SEED_LIK)) / co.gv, co.bt[L], co.hi) for x in c.RHO])
                   for L in BUY}
            cand = {q: np.stack([full(sp, q, form[sp][k]) for k in names]) for q in aim}
            D = {q: np.array([[dd.loss(x, y) for y in cand[q]] for x in cand[q]]) for q in aim}
            for q in aim:
                keep[q] = dict(cand=cand[q], own={}, pick={}, single=names.index(single), rule=names.index(rule))
            one = dict(split=sp, T=T, h=h, form=form[sp], g_v=co.gv, I3=co.I3, t_i3=co.t3, t_i_max=co.hi, schedule=co.bt, single=single, rule=rule,
                       candidates={str(q[2]): {k: score(S, q) for k, S in zip(names, cand[q])} for q in aim},
                       candidates_merged={str(q[2]): {k: merged(S, q) for k, S in zip(names, cand[q])} for q in aim}, budgets={})
            for N, P in POOLS.items():
                n, n1 = co.n[N], co.n1[N]
                if min(*n.values(), n1) < 1:
                    raise SystemExit(f"{sp} {T} {N}: a size without a parent")
                cnt = {L: cut(tr[T, h, L][1], co.bt[L], n[L], N, P) for L in BUY}
                F = fits(co, tab, cnt)
                all32 = cut(tr[T, h, 32][1], co.bt[32], n1, N, P)
                pools = []
                for p in range(P):
                    ll = [sum(loglik(np.array(curves[sp][T, h, L]["S"][form[sp][k]]), curves[sp][T, h, L]["times"], co.bt[L], cnt[L][p]) for L in BUY) for k in names]
                    r = dict(flat_tail=bool(all32[p][-1] > 0 and all32[p][-2] == 0), fit=F[p], loglik=dict(zip(names, ll)), pick={}, loss={}, loss_merged={})
                    for q in aim:
                        W, L = tr[q][0], str(q[2])
                        own = dict(R1=curve3(co, q[2], W, F[p]["R1"]["I"], F[p]["R1"]["t_i"]), R2=curve3(co, q[2], W, F[p]["R2"]["I"], F[p]["R2"]["t_i"]),
                                   measured=measured(all32[p], co.bt[32], W))
                        own = {k: on_grid(S, W) for k, S in own.items()}
                        i = posterior_choice(ll, D[q])
                        r["pick"][L] = names[i]
                        r["loss"][L], r["loss_merged"][L] = ({**{k: f(S, q) for k, S in own.items()}, "pick": f(cand[q][i], q)} for f in (score, merged))
                        for k, S in own.items():
                            keep[q]["own"].setdefault((N, k), []).append(S)
                        keep[q]["pick"].setdefault(N, []).append(i)
                    pools.append(r)
                one["budgets"][str(N)] = dict(parents={str(L): v for L, v in n.items()}, parents_L32_only=n1, pools=pools)
            rec.append(one)
            print(sp, T, "done", round(time.time() - t0), "s", flush=True)
    c.write(out, "pools.json", rec)
    np.savez_compressed(out / "curves.npz", **{f"T{q[0]}_h{q[1]}_L{q[2]}_N{N}_{k}": np.array(v)[:, dd.eval_grid(tr[q][0])]
                                               for q, e in keep.items() for (N, k), v in e["own"].items()})
    c.write(out, "summary.json", dict(summarise(keep, tr, names), fits=counts(rec)))
    here = Path(__file__).resolve()
    c.write(out, "env.json", dict(script_sha256=c.sha(here), classical_sha256=c.sha(c.__file__), cpp_sha256=c.sha(Path(c.__file__).with_name("nucgrow.cpp")),
                                  design_sha256=c.sha(design), modules={m.__name__: c.sha(m.__file__) for m in (plan, sn, dd)},
                                  inputs={str(p): c.sha(p) for p in used}, natural_inputs=d["inputs"], intervals=chk, numpy=np.__version__,
                                  python=platform.python_version(), host=platform.node(), threads=a.threads, compile_command=sim.cmd, seconds=time.time() - t_all))
    (out / "SHA256SUMS").write_text("".join(f"{c.sha(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS"))


# ---- summary: cells weigh the same (two sizes, eight conditions)
METHODS = ("R1", "R2", "measured", "pick", "single", "rule", "cand3", "hindsight")
PAIRS = (("R1", "hindsight"), ("R2", "hindsight"), ("R1", "cand3"), ("R2", "cand3"), ("pick", "R1"), ("pick", "R2"), ("R2", "R1"),
         ("pick", "single"), ("pick", "rule"), ("measured", "R1"), ("measured", "R2"), ("single", "hindsight"), ("rule", "hindsight"))


def cell_losses(e, refs, N, pools):
    """Losses of the methods in one cell against two reference curves, averaged over the pools."""
    two = lambda S: np.array([np.abs(S - r).sum(-1) / r.sum() for r in refs])          # [block, curve]
    C = two(e["cand"])                                          # one reference: the merged curve, without the hindsight choice
    m = C.mean(0)
    out = {k: float(two(e["arr"][N, k]).mean(0)[pools].mean()) for k in ("R1", "R2", "measured")}
    out.update(pick=float(m[np.array(e["pick"][N])[pools]].mean()), single=float(m[e["single"]]), rule=float(m[e["rule"]]), cand3=float(m[2]))
    if len(refs) == 2:
        out["hindsight"] = float((C[1][C[0].argmin()] + C[0][C[1].argmin()]) / 2)
    return out


def counts(rec):
    """Failures and delays at an end of their range, by budget and condition."""
    out = []
    for r in rec:
        for N, b in r["budgets"].items():
            f = [p["fit"] for p in b["pools"]]
            out.append(dict(T=r["T"], h=r["h"], budget=int(N), pools=len(f), flat_tail=sum(p["flat_tail"] for p in b["pools"]),
                            failed={k: sum(x[k]["failed"] for x in f) for k in ("R1", "R2")}, R2_delay_zero=sum(x["R2"]["t_i"] == 0 for x in f),
                            R2_delay_top=sum(x["R2"]["t_i"] == r["t_i_max"] for x in f)))
    return out


def floor(tau, W, n, rng, rep=200):
    """Mean loss of the exact curve against n parents: what sampling alone adds to the loss of a nearly exact method."""
    S = dd.curve(tau, W)
    return float(np.mean([dd.loss(S, dd.curve(rng.choice(tau, n), W)) for _ in range(rep)]))


def summarise(keep, tr, names):
    cells = list(keep)
    for e in keep.values():
        e["arr"] = {k: np.array(v) for k, v in e["own"].items()}
    block = {q: [tr[q][1][b * 2048:(b + 1) * 2048] for b in (0, 1)] for q in cells}
    L0 = {N: {q: cell_losses(keep[q], [dd.curve(x, tr[q][0]) for x in block[q]], N, np.arange(P)) for q in cells} for N, P in POOLS.items()}
    L1 = {N: {q: cell_losses(keep[q], [dd.curve(*tr[q][::-1])], N, np.arange(P)) for q in cells} for N, P in POOLS.items()}
    noise = {q: {str(n): floor(tr[q][1], tr[q][0], n, np.random.default_rng(SEED_BOOT + 1)) for n in (2048, 4096)} for q in cells}
    mean = lambda R, k, ok=lambda q: True: float(np.mean([R[q][k] for q in cells if ok(q)]))
    GROUP = dict(all=lambda q: True, inner=lambda q: q[1] in (0.18, 0.24), outer=lambda q: q[1] in (0.14, 0.36), L48=lambda q: q[2] == 48,
                 L64=lambda q: q[2] == 64, T18=lambda q: q[0] == 1.8, T20=lambda q: q[0] == 2.0)
    # form of the refit: the three budgets with equal weight
    def form(ok=lambda q: True):
        s = {k: float(np.mean([mean(L0[N], k, ok) for N in POOLS])) for k in ("R1", "R2")}
        return dict(score=s, chosen="R2" if s["R1"] - s["R2"] >= TIE else "R1")
    f = dict(form(), nested={sp: form(lambda q, h=h: q[1] != h) for sp, h in c.FIELDS.items()})
    # every field scored in the form chosen without it
    f["nested_loss"] = {str(N): float(np.mean([L0[N][q][f["nested"][sp]["chosen"]] for sp, h in c.FIELDS.items() for q in cells if q[1] == h])) for N in POOLS}
    out = dict(candidates=names, form=f, noise=dict(mean={n: float(np.mean([v[n] for v in noise.values()])) for n in ("2048", "4096")},
                                                  cells=[dict(T=q[0], h=q[1], L=q[2], **noise[q]) for q in cells]), budgets={})
    rng = np.random.default_rng(SEED_BOOT)
    conds = sorted({q[:2] for q in cells})
    draws = {N: [] for N in POOLS if POOLS[N] > 1}
    hist = {q: [np.bincount(np.minimum(x, tr[q][0]), minlength=tr[q][0] + 1) for x in block[q]] for q in cells}
    for _ in range(BOOT):
        R = {q: [1 - np.cumsum(rng.multinomial(2048, n / 2048))[:-1] / 2048 for n in hist[q]] for q in cells}
        for N in draws:
            pick = {x: rng.integers(POOLS[N], size=POOLS[N]) for x in conds}
            b = {q: cell_losses(keep[q], R[q], N, pick[q[:2]]) for q in cells}
            draws[N].append([mean(b, x) - mean(b, y) for x, y in PAIRS])
    for N in POOLS:
        o = dict(pools=POOLS[N], loss={g: {k: mean(L0[N], k, ok) for k in METHODS} for g, ok in GROUP.items()},
                 cells=[dict(T=q[0], h=q[1], L=q[2], **L0[N][q]) for q in cells],
                 difference={f"{x} - {y}": dict(value=mean(L0[N], x) - mean(L0[N], y)) for x, y in PAIRS},
                 loss_merged={k: mean(L1[N], k) for k in METHODS if k != "hindsight"},
                 difference_merged={f"{x} - {y}": mean(L1[N], x) - mean(L1[N], y) for x, y in PAIRS if "hindsight" not in (x, y)},
                 agree=float(np.mean([np.mean([names[i] == names[keep[q]["single"]] for i in keep[q]["pick"][N]]) for q in cells])))
        if N in draws:
            for (x, y), v in zip(PAIRS, np.percentile(draws[N], [2.5, 97.5], axis=0).T):
                o["difference"][f"{x} - {y}"]["interval95"] = v.tolist()
            for (x, y), v in zip(PAIRS, np.mean(draws[N], 0)):
                o["difference"][f"{x} - {y}"]["bootstrap_mean_shift"] = float(v - o["difference"][f"{x} - {y}"]["value"])
        out["budgets"][str(N)] = o
    return out


if __name__ == "__main__":
    main()
