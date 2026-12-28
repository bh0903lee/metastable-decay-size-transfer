"""Design numbers of the scoring (windows, record schedules, data budgets) from development data only.

Usage (repository root, python): d6_design.py ALIGNED_OUT_DIR STAGE2_NATURAL.json STAGE2_CLOCK.json RESULT.json

windows    scoring window W = 2^ceil(log2(M * longest candidate prediction)) and, on development cells, the share still
           unreversed at M*tau_med/f when the truth is f times longer than the prediction
prices     per-parent nominal updates (window charged) and public bytes of each query arm
grid       error of the normalised loss when a candidate curve is stored on the evaluation grid (linear interpolation)
precision  sd of the paired loss difference of two fixed stand-in curves, and disagreement of the two halves Reference
values for an exponential survival curve (wider than any development cell) are printed beside the development values;
neither is a bound at a holdout condition. The factor 4.4 is the largest T=1.6 ratio between the candidate
regressions. No holdout data are read; holdout conditions enter only through the frozen regressions."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "main"), str(Path(__file__).resolve().parent)]
import plan                                                     # noqa: E402
import stage2_natural as sn                                     # noqa: E402

TS, HS = (1.6, 1.8, 2.0), (0.12, 0.14, 0.18, 0.24, 0.36)
SMALL, TARGET = (24, 32, 48, 64), (96, 128, 192, 256)
DISK = [1, 2, 3, 5, 8, 13, 23, 38, 64, 108, 181, 304, 512]
RADII, CONFIRM = (2, 3, 4, 6, 8, 10), 16
MULT, FACTORS = (4, 8, 16, 32), (1, 2, 4.4)
NS, NREP, SEED = (4096, 8192, 16384, 32768), 400, 20261213
CLK_SHA = "4eaddc6a"
SCALES = (0.8, 0.9, 0.95, 1.05, 1.1, 1.25)


def pow2(x):
    return 2 ** int(np.ceil(np.log2(x)))


def is_holdout(T, h):
    return T == 1.6 or h == 0.12


def curve(tau, W):
    """S(t) = share with tau > t at t = 0..W-1; an unreversed parent (INF) survives throughout."""
    c = np.bincount(np.minimum(tau, W), minlength=W + 1)[:W]
    return 1 - np.cumsum(c) / len(tau)


def eval_grid(W):
    """0..64 every sweep, then 32 points per octave, ending at W-1."""
    g = np.round(64 * 2 ** (np.arange(0, 32 * max(0.0, np.log2(W / 64)) + 1) / 32)).astype(int)
    return np.unique(np.concatenate([np.arange(min(65, W)), g[g < W], [W - 1]]))


def loss(c, S):
    """Sum over sweeps of |c - S| divided by the restricted mean lifetime of the reference."""
    return np.abs(c - S).sum(-1) / S.sum(-1)


def scaled(S, f):
    """The curve S(t / f) at integer t, linear in between, 0 beyond the stored range when S ends at 0."""
    t = np.arange(len(S))
    return np.interp(t / f, t, S)


def droplet(tau, L0, L, W):
    """Single-droplet stand-in: waiting rate per area from the tail after the median of size L0, common growth delay."""
    med = sn.quant(tau, 0.5)
    late = np.minimum(tau, W)[tau > med] - med
    rate = (tau[tau > med] <= W).sum() / late.sum() / L0 ** 2
    t0 = max(0.0, med - np.log(2) / (rate * L0 ** 2))
    return np.exp(-rate * L ** 2 * np.maximum(0, np.arange(W) - t0))


def main():
    out, f_nat, f_clk, res = sys.argv[1:5]
    if Path(res).exists():
        raise SystemExit(f"{res} exists")
    nat, clk = json.load(open(f_nat)), json.load(open(f_clk))
    if hashlib.sha256(Path(f_clk).read_bytes()).hexdigest()[:8] != CLK_SHA:
        raise SystemExit("not the expected stage2_clock.json")
    if nat["regression"]["aligned"]["chosen"] != "c" or clk["slab"]["regression"]["chosen"] != "s2":
        raise SystemExit("the stage-2 results chose other forms")
    reg = nat["regression"]["aligned"]["forms"]
    par = {f: np.array(reg[f]["params"]) for f in ("a", "b", "c")}
    tau_hat = lambda f, T, h, L: float(np.exp(sn.predict(f, par[f], T, h, L)))
    s2 = clk["slab"]["regression"]["forms"]["s2"]["params"]
    d = sn.load(out, "aligned")
    if d["inputs"] != nat["inputs_content_sha256"][0]:
        raise SystemExit("the development inputs differ from those of the stage-2 result")
    R = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), inputs=d["inputs"],
             regression_sha256=[hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (f_nat, f_clk)],
             params=dict(nrep=NREP, seed=SEED, ns=NS, mult=MULT, factors=FACTORS))

    # 1. windows
    rows = []
    for T in TS:
        for h in HS:
            for L in SMALL + TARGET:
                t = {f: tau_hat(f, T, h, L) for f in "abc"}
                rows.append(dict(T=T, h=h, L=L, holdout=is_holdout(T, h), tau=t, spread=max(t.values()) / min(t.values()),
                                 W={str(m): pow2(m * max(t.values())) for m in MULT}))
    left = {str(m): {str(f): [] for f in FACTORS} for m in MULT}
    for i in range(len(sn.CELLS)):
        med = int(sn.quant(d["tau"][i], 0.5))
        for m in MULT:
            for f in FACTORS:
                at = m * med / f
                left[str(m)][str(f)].append(float((d["tau"][i] > at).mean()) if at <= d["W"][i] or d["tau"][i].max() <= d["W"][i] else None)
    R["windows"] = dict(cells=rows, left_dev=left)

    # 2. prices of query arms at the holdout conditions, per parent; the query window equals the last record sweep
    P = []
    for T in TS:
        for h in HS:
            if not is_holdout(T, h):
                continue
            for L in SMALL:
                tc = tau_hat("c", T, h, L)
                times = plan.schedule(tc, 10 ** 7)
                ts_ = min(L / (4 * float(np.exp(s2[0] + s2[1] / T + np.log(h)))), tc)
                slab = sorted({1} | {max(1, round(k * ts_ / 12)) for k in range(1, 13)})
                longest = pow2(16 * max(tau_hat(f, T, h, L) for f in "abc"))
                kw = dict(exp="A", role="query", T=T, h=-h, L=L, block=0, j0=0, j1=1, n_eq=0, prep="aligned")

                def price(kind, bt, **more):
                    s = plan.canonical(dict(kw, kind=kind, block_times=bt, **more))
                    return dict(updates=plan.nominal_updates(s), bytes=plan.obs_bytes(s), records=len(bt), last=bt[-1])

                det = dict(m_stride=1)
                radii = [r for r in RADII if plan.disk_allowed(r, L, plan.DISK_GROW_MULT)]
                dk = dict(confirm=CONFIRM, grow_mult=plan.DISK_GROW_MULT)
                P.append(dict(T=T, h=h, L=L, radii=radii, natural=price("natural", times, window=times[-1], **det),
                              natural_scoring_window=price("natural", times, window=longest, **det),
                              disk=price("disk", DISK, window=DISK[-1], r=2, control=False, **dk),
                              control=price("disk", times, window=times[-1], r=2, control=True, **dk),
                              slab=price("slab", slab, window=slab[-1])))
    R["prices"] = P

    # 3 and 4. grid error and paired precision, development conditions, sizes 48 and 64 as targets
    rng = np.random.default_rng(SEED)
    grid_rows, prec, halves = [], [], []
    for T in sn.TS:
        for h in sn.HS:
            idx = {L: sn.CELLS.index((T, h, L)) for L in sn.LS}
            for L in (48, 64):
                tau, W = d["tau"][idx[L]], int(d["W"][idx[L]])
                S = curve(tau, W)
                small = {L0: d["tau"][idx[L0]] for L0 in (24, 32)}
                C = {f"size{L0}": curve(small[L0], W) for L0 in small}
                C["droplet32"] = droplet(small[32], 32, L, W)
                C.update({f"x{f}": scaled(S, f) for f in SCALES})
                names = list(C)
                M = np.array([C[n] for n in names])
                g = eval_grid(W)
                G = np.array([np.interp(np.arange(W), g, c[g]) for c in M])
                full, coarse = loss(M, S), loss(G, S)
                grid_rows.append(dict(T=T, h=h, L=L, W=W, points=len(g), loss=dict(zip(names, full.tolist())),
                                      error=dict(zip(names, (coarse - full).tolist()))))
                p = np.diff(np.concatenate([[0.0], 1 - S, [1.0]]))        # mass at tau = 0 (none), 1..W-1, then >= W
                p = np.clip(p, 0, None) / np.clip(p, 0, None).sum()
                for n in NS:
                    LB, regret = np.empty((NREP, len(names))), np.empty(NREP)
                    best2 = np.empty((NREP, 2), int)
                    for b in range(NREP):
                        k = rng.multinomial(n // 2, p, size=2)            # the two halves
                        SS = 1 - np.cumsum(k, 1)[:, :W] / (n // 2)
                        LB[b] = loss(M, SS.mean(0))
                        best2[b] = [np.argmin(loss(M[:3], s)) for s in SS]
                        regret[b] = full[best2[b]].mean() - full[:3].min()
                    halves.append(dict(T=T, h=h, L=L, n=n, differ=float((best2[:, 0] != best2[:, 1]).mean()),
                                       gap=float(np.diff(np.sort(full[:3]))[0]), regret=float(regret.mean()),
                                       regret_max=float(regret.max())))
                    for i in range(len(names)):
                        for j in range(i):
                            D = LB[:, i] - LB[:, j]
                            prec.append(dict(T=T, h=h, L=L, n=n, pair=[names[i], names[j]], diff=float(full[i] - full[j]),
                                             mean=float(D.mean()), sd=float(D.std(ddof=1))))
    R["grid"], R["precision"], R["halves"] = grid_rows, prec, halves

    s = R["summary"] = {}
    s["left_dev_max"] = {m: {f: (max(v) if None not in v else None) for f, v in x.items()} for m, x in left.items()}
    s["W16_max"] = max(r["W"]["16"] for r in rows)
    s["W16_over_c"] = [f(r["W"]["16"] / r["tau"]["c"] for r in rows) for f in (min, max)]
    s["grid_points_max"] = len(eval_grid(s["W16_max"]))
    s["grid_error_max"] = max(abs(e) for r in grid_rows for e in r["error"].values())
    s["price_vs_natural"] = {a: [f(r[a]["updates"] / r["natural"]["updates"] for r in P) for f in (min, max)]
                             for a in ("natural_scoring_window", "disk", "control", "slab")}
    s["bytes_vs_natural"] = {a: [f(r[a]["bytes"] / r["natural"]["bytes"] for r in P) for f in (min, max)]
                             for a in ("disk", "control", "slab")}
    hard = lambda n: [q for q in prec if q["n"] == n and set(q["pair"]) == {"x0.95", "x1.05"}]     # opposite sides
    s["hard_pair_sd"] = {str(n): dict(max=max(q["sd"] for q in hard(n)), per_cell=[q["sd"] for q in hard(n)],
                                      exponential=2 / n ** 0.5) for n in NS}
    s["cv"] = [dict(T=T, h=h, L=L, cv=float(t.std() / t.mean())) for (T, h, L), t in zip(sn.CELLS, d["tau"])]
    s["all_pairs_sd_max"] = {str(n): max((q["sd"], abs(q["diff"]), q["pair"]) for q in prec if q["n"] == n) for n in NS}
    s["halves"] = {str(n): dict(cells=len(H), over20=sum(q["differ"] >= 0.2 for q in H),
                                regret_max=max(q["regret"] for q in H), differing=[q for q in H if q["differ"] > 0])
                   for n in NS for H in [[q for q in halves if q["n"] == n]]}
    s["left_exponential"] = {str(m): {str(f): 2 ** (-m / f) for f in FACTORS} for m in MULT}
    s["note"] = ("prices are per parent and per radius; grid error was measured on development windows 512-8192, not on the "
                 "largest holdout window; halves compare three stand-in curves only")
    text = json.dumps(R, indent=1, allow_nan=False)
    Path(res).parent.mkdir(parents=True, exist_ok=True)
    with open(res, "x") as f:
        f.write(text)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
