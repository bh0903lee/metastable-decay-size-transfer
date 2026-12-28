"""A dev stage 2, natural arm: tau_med regression choice, record-grid metrics, preparation sensitivity, detection
quantiles. Reads outputs, writes one JSON.

Usage (repository root, python): stage2_natural.py ALIGNED_OUT_DIR EQPLUS_OUT_DIR RESULT.json
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ALIGNED_RUNS_CODE = "ebc039fcd09d9757010ad625da8d73a7cc4ab1fb56cfec7fb859604f894eb9e7"   # runner code_sha of the aligned-start development runs
EQ_DISK_RUNS_CODE = "20d153cfd004f337cddd13f006b106a46d922403fd661dd4bc9245f398dd9760"   # runner code_sha of the development runs with equilibrated starts and disc control
WANT = {"aligned": (ALIGNED_RUNS_CODE, 0), "eq_plus": (EQ_DISK_RUNS_CODE, 256)}          # runner code and n_eq of each preparation
TS, HS, LS = (1.8, 2.0), (0.14, 0.18, 0.24, 0.36), (24, 32, 48, 64)
CELLS = [(T, h, L) for T in TS for h in HS for L in LS]
NPAR, SUBSET, SIZES = 2048, 512, [8, 16, 32, 64]
NBOOT, KEEP, SEED = 1000, 0.95, 20261212
INF = np.iinfo(np.int64).max
DOF = {"a": 4, "b": 3, "b0": 3, "c": 4}
SHIFTS = (-2, -1, -0.5, 0, 0.5, 1, 2)                         # log2 of (schedule centre / true median), design
GRIDS = {"base": np.arange(-6, 7) / 2,
         "center": np.array([-3, -2] + [k / 4 for k in range(-4, 5)] + [2, 3], float),
         "tail": -3 + 5 * np.arange(13) / 12}
T_, H_, L_ = (np.array(x, float) for x in zip(*CELLS))
FOLDS = {"h014": H_ == 0.14, "L48_64": L_ >= 48}              # True = held out


def quant(x, p):
    """Lower empirical quantile along the last axis; events that did not happen are INF."""
    k = int(np.ceil(p * x.shape[-1])) - 1
    return np.partition(x, k, axis=-1)[..., k]


def fin(v):
    return None if v == INF else int(v)


def load(outdir, prep):
    import lib
    want, neq = WANT[prep]
    got, shas = {}, []
    for f in sorted(glob.glob(outdir + "/*.npz")):
        if f.endswith(".diag.npz"):
            continue
        with np.load(f, allow_pickle=False) as z:
            s = json.loads(bytes(z["_meta"]).decode())["spec"]
        if s["kind"] != "natural":
            continue
        a, m = lib.load_all(f)                                # digests checked
        s = m["spec"]
        key = (s["T"], -s["h"], s["L"], s["block"])
        ok = (m["code"]["code_sha"] == want and s["role"] == "dev" and s["exp"] == "A" and s["prep"] == prep
              and s["n_eq"] == neq and s["j0"] == 0 and s["j1"] == NPAR and s.get("n_blocks", 1) == 1 and s["tag"] == ""
              and s["detect_subset"] == SUBSET and list(s["detect_sizes"]) == SIZES and s["detect_stride"] == 1
              and key not in got and key[:3] in CELLS and s["block"] in (0, 1) and len(a["tau"]) == NPAR)
        if not ok:
            raise SystemExit(f"unexpected output {f}: {key}")
        tau = a["tau"].astype(np.int64)
        if not ((tau == -1) | ((tau >= 1) & (tau <= s["window"]))).all():
            raise SystemExit(f"bad tau in {f}")
        ds = a["detect_sweep"][:SUBSET].astype(np.int64)
        got[key] = (s["window"], np.where(tau < 0, INF, tau), np.where(ds < 1, INF, ds))
        shas.append(m["content_sha256"])
    if len(got) != 2 * len(CELLS):
        raise SystemExit(f"{prep}: {len(got)} outputs, expected {2 * len(CELLS)}")
    W, tau, det = [], [], []
    for c in CELLS:
        b0, b1 = got[c + (0,)], got[c + (1,)]
        if b0[0] != b1[0]:
            raise SystemExit(f"{prep} {c}: windows differ")
        W.append(b0[0])
        tau.append(np.concatenate([b0[1], b1[1]]))
        det.append(np.concatenate([b0[2], b1[2]]))
    return dict(W=np.array(W), tau=np.array(tau), det=np.array(det),
                inputs=hashlib.sha256("\n".join(sorted(shas)).encode()).hexdigest())


# ---- regression ----
def xi_onsager(T):
    sig = 2 + T * np.log(np.tanh(1 / T))
    m = (1 - np.sinh(2 / T) ** -4.0) ** 0.125
    return np.pi * sig ** 2 / (2 * m)


def xvar(form, T, h):
    """The exponent per unit Xi (b) or per unit kappa (b0)."""
    return (xi_onsager(T) if form == "b0" else 1.0) / (T * h)


def temp_ratio(form):
    """Distance 1.6-1.8 over 1.8-2.0 in the temperature variable the form is linear in (1/T; Xi(T)/T for b0)."""
    x = [(xi_onsager(T) if form == "b0" else 1.0) / T for T in (1.6, 1.8, 2.0)]
    return float((x[0] - x[1]) / (x[1] - x[2]))


def at_bound(form, p):
    return bool(form not in "ac" and (p[0] < -79 or p[1] < -79 or p[2] < 1e-6 or p[2] > 59))


def design(form, T, h, L):
    T, h, L = np.broadcast_arrays(np.asarray(T, float), np.asarray(h, float), np.asarray(L, float))
    return np.stack([np.ones_like(T), 1 / T, 1 / h if form == "a" else 1 / (T * h), np.log(L)], -1)


def predict(form, p, T, h, L):
    """log tau."""
    if form in "ac":
        return design(form, T, h, L) @ p
    x = xvar(form, np.asarray(T, float), np.asarray(h, float))
    return np.logaddexp(p[0] + p[2] * x - 2 * np.log(L), p[1] + p[2] * x / 3)


def fit(form, y, tr):
    """Equal-weight least squares of y = log tau_med on the cells tr."""
    T, h, L, y = T_[tr], H_[tr], L_[tr], y[tr]
    if form in "ac":
        return np.linalg.lstsq(design(form, T, h, L), y, rcond=None)[0]
    x = xvar(form, T, h)
    lo, hi = np.array([-80.0, -80.0, 0.0]), np.array([40.0, 40.0, 60.0])

    def res(p):
        return predict(form, p, T, h, L) - y

    def jac(p):
        u, v = p[0] + p[2] * x - 2 * np.log(L), p[1] + p[2] * x / 3
        w = np.exp(u - np.logaddexp(u, v))
        return np.stack([w, 1 - w, w * x + (1 - w) * x / 3], -1)

    best = None
    for k in np.array([0.5, 1.5, 4.0, 9.0]) / np.mean(x):
        for share in (0.1, 0.9):                              # starting share of the single-droplet term
            p0 = [np.mean(y - k * x + 2 * np.log(L)) + np.log(share), np.mean(y - k * x / 3) + np.log(1 - share), k]
            r = least_squares(res, np.clip(p0, lo + 1e-6, hi - 1e-6), jac=jac, bounds=(lo, hi), xtol=1e-10, ftol=1e-10)
            if best is None or r.cost < best.cost:
                best = r
    return best.x


def errors(y, form):
    """log(prediction/observation) of the held-out cells of each fold."""
    out = {}
    for name, held in FOLDS.items():
        out[name] = predict(form, fit(form, y, ~held), T_[held], H_[held], L_[held]) - y[held]
    return out


def fold_means(y):
    """forms x folds mean |log error|."""
    return np.array([[np.abs(e).mean() for e in errors(y, f).values()] for f in DOF])


def choose(M, B):
    """M: forms x folds on the data, B: the same per resample. Returns the choice and its record (design)."""
    forms = list(DOF)
    ib, i0 = forms.index("b"), forms.index("b0")
    p0 = float((B[:, i0] < B[:, ib]).all(-1).mean())
    promoted = bool((M[i0] < M[ib]).all() and p0 >= KEEP)
    cand = ["a", "b0" if promoted else "b", "c"]
    S, SB = M.max(-1), B.max(-1)
    win = min(cand, key=lambda f: S[forms.index(f)])
    iw = forms.index(win)
    keep = {f: float((SB[:, iw] < SB[:, forms.index(f)]).mean()) for f in cand if f != win}
    tied = [win] + [f for f, k in keep.items() if k < KEEP]   # rivals whose order is not stable
    pick = min(tied, key=lambda f: (DOF[f], S[forms.index(f)]))
    return pick, dict(candidates=cand, b0_promoted=promoted, b0_better_both_frac=p0, lowest_score=win,
                      order_kept_frac=keep, not_separated=tied[1:], chosen=pick)


def regression(tau, rng):
    med = quant(tau, 0.5)
    if (med == INF).any():
        raise SystemExit("a cell median is not reached: a censored fit is needed")
    y = np.log(med)
    M = fold_means(y)
    n, B, meds = tau.shape[1], [], []
    for b in range(NBOOT):
        if b % 100 == 0:
            print(f"resample {b}/{NBOOT}", file=sys.stderr, flush=True)
        mb = quant(np.take_along_axis(tau, rng.integers(0, n, tau.shape), 1), 0.5)
        if (mb == INF).any():
            raise SystemExit("a resampled median is not reached")
        meds.append(mb)
        B.append(fold_means(np.log(mb)))
    B, meds = np.array(B), np.array(meds)
    pick, rec = choose(M, B)
    forms, full = {}, np.ones(len(CELLS), bool)
    for i, f in enumerate(DOF):
        err, p = errors(y, f), fit(f, y, full)
        pr = predict(f, p, T_, H_, L_)
        d = {(T, h, L): v for (T, h, L), v in zip(CELLS, y - pr)}
        delta = max(abs(d[1.8, h, L] - d[2.0, h, L]) for h in HS for L in LS)
        worst = max(np.abs(e).max() for e in err.values())
        fr = {}
        for k, e in err.items():
            cs = [c for c, hd in zip(CELLS, FOLDS[k]) if hd]
            j = int(np.abs(e).argmax())
            fr[k] = dict(mean_abs=float(np.abs(e).mean()), worst_cell=cs[j], worst_log=float(e[j]), over=int((e > 0).sum()),
                         under=int((e < 0).sum()), weak_large={f"T{c[0]}_L{c[2]}": float(v) for c, v in zip(cs, e)
                                                              if c[1] == 0.14 and c[2] >= 48},
                         log_err=[[*c, float(v)] for c, v in zip(cs, e)])
        forms[f] = dict(dof=DOF[f], params=p.tolist(), fit_rms=float(np.sqrt(np.mean((y - pr) ** 2))), score=float(M[i].max()),
                        score_boot_q025_975=np.quantile(B[:, i].max(-1), [0.025, 0.975]).tolist(), folds=fr,
                        temp_slope_delta=float(delta), temp_ratio=temp_ratio(f), E0=float(np.exp(worst)),
                        E_temp=float(np.exp(temp_ratio(f) * delta)), E=float(np.exp(worst + temp_ratio(f) * delta)),
                        at_bound=dict(full=at_bound(f, p), **{k: at_bound(f, fit(f, y, ~hd)) for k, hd in FOLDS.items()}),
                        xi_onsager={str(T): float(xi_onsager(T)) for T in (1.6, 1.8, 2.0)} if f == "b0" else None)
    new = [(T, h, L) for T in (1.6, 1.8, 2.0) for h in (0.12, 0.14, 0.18, 0.24, 0.36) for L in (24, 32, 48, 64, 96, 128, 192, 256)
           if (T, h, L) not in CELLS]
    ext = [dict(T=T, h=h, L=L, **{f: float(np.exp(predict(f, np.array(forms[f]["params"]), T, h, L))) for f in DOF})
           for T, h, L in new]
    for e in ext:                                             # spread of the predictions over the forms
        e["spread_all"] = max(e[f] for f in DOF) / min(e[f] for f in DOF)
        e["spread_candidates"] = max(e[f] for f in rec["candidates"]) / min(e[f] for f in rec["candidates"])
    rec.update(forms=forms, tau_med=med.tolist(), extrapolated_tau=ext, score_order=sorted(DOF, key=lambda f: forms[f]["score"]),
               all_candidates_ge={f"{k}_{x}": all(forms[f][k] >= x for f in rec["candidates"]) for k in ("E0", "E") for x in (2, 4)})
    return rec, meds


# ---- record grids ----
def make_times(th, u, W):
    t = np.maximum(1, np.rint(th * 2.0 ** u)).astype(np.int64)
    return np.unique(t[t <= W])


def grid_metrics(tau, W, th, u):
    t = make_times(th, u, W)
    n = len(tau)
    if not len(t):
        return dict(n_times=0)
    alive = np.array([(tau > x).sum() for x in t])
    q10, q90 = quant(tau, 0.1), quant(tau, 0.9)
    info = np.flatnonzero(alive >= max(10, 0.01 * n))
    last = int(info[-1]) if len(info) else None
    return dict(n_times=len(t), first=int(t[0]), end=int(t[-1]), frac_before_first=float((tau <= t[0]).mean()),
                n_in_10_90=int(((t >= q10) & (t <= q90)).sum()), last_informative=None if last is None else int(t[last]),
                events_after_informative=int(n if last is None else alive[last]), alive_at_end=int(alive[-1]))


def grids(dat, reg):
    y, f, rows = np.log(np.array(reg["tau_med"])), reg["chosen"], []
    for k, e in errors(y, f).items():
        for i, v in zip(np.flatnonzero(FOLDS[k]), e):
            th = float(np.exp(y[i] + v))
            rows.append(dict(fold=k, T=CELLS[i][0], h=CELLS[i][1], L=CELLS[i][2], tau_hat=th, tau_med=reg["tau_med"][i],
                             **{g: grid_metrics(dat["tau"][i], dat["W"][i], th, u) for g, u in GRIDS.items()}))
    summ = {}
    for g in GRIDS:
        m = [r[g] for r in rows]
        c = np.array([x.get("n_in_10_90", 0) for x in m])
        summ[g] = dict(in_10_90_min=int(c.min()), in_10_90_mean=float(c.mean()), cells_with_0=int((c == 0).sum()),
                       cells_with_le_1=int((c <= 1).sum()), max_frac_before_first=max(x.get("frac_before_first", 1.0) for x in m),
                       max_events_after_informative=max(x.get("events_after_informative", NPAR * 2) for x in m),
                       max_alive_at_end=max(x.get("alive_at_end", NPAR * 2) for x in m),
                       mean_n_times=float(np.mean([x["n_times"] for x in m])))
    med = np.array(reg["tau_med"])
    n = dat["tau"].shape[1]
    shift = []                                                # centre off by 2**s on every development cell
    for s in SHIFTS:
        for g, u in GRIDS.items():
            m = [grid_metrics(dat["tau"][i], dat["W"][i], med[i] * 2.0 ** s, u) for i in range(len(CELLS))]
            c = np.array([x.get("n_in_10_90", 0) for x in m])
            fb = np.array([x.get("frac_before_first", 1.0) for x in m])
            ae = np.array([x.get("alive_at_end", n) / n for x in m])
            shift.append(dict(shift=s, grid=g, in_10_90_min=int(c.min()), in_10_90_mean=float(c.mean()),
                              cells_with_0=int((c == 0).sum()), max_frac_before_first=float(fb.max()),
                              worst_before_first=CELLS[int(fb.argmax())], max_alive_frac_at_end=float(ae.max()),
                              worst_alive_at_end=CELLS[int(ae.argmax())], worst_in_10_90=CELLS[int(c.argmin())],
                              cells=[dict(T=q[0], h=q[1], L=q[2], **x) for q, x in zip(CELLS, m)]))   # all 32, for worst cells per (T, h)
    inwin = 8 * med <= dat["W"]
    al = (dat["tau"] > 8 * med[:, None]).sum(1)
    empty = (al < 0.01 * n) | (al < 10)
    E = reg["forms"][f]["E"]
    tail = bool((empty & inwin).sum() * 2 >= len(CELLS))
    return dict(rows=rows, summary=summ, shifted=shift, censored=(dat["tau"] == INF).sum(1).tolist(),
                conflict_sec5_base_vs_tail=bool(tail and reg["all_candidates_ge"]["E_2"]), conflict_center_and_tail=bool(tail and E < 2), alive_at_8tau=al.tolist(), all_8tau_in_window=bool(inwin.all()), E=E,
                center_eligible=bool(E < 2), tail_cells=int((empty & inwin).sum()),
                tail_eligible=tail)


def sensitivity(A, Q, ra, rq, ma, mq):
    a, q = np.array(ra["tau_med"]), np.array(rq["tau_med"])
    ci = np.quantile(mq / ma, [0.025, 0.975], axis=0).T       # the two preparations are independent parents
    rows = []
    for i, c in enumerate(CELLS):
        g = np.unique(np.concatenate([A["tau"][i], Q["tau"][i]]))
        Fa, Fq = (np.searchsorted(np.sort(x["tau"][i]), g, "right") / x["tau"].shape[1] for x in (A, Q))
        rows.append(dict(T=c[0], h=c[1], L=c[2], aligned=int(a[i]), eq_plus=int(q[i]), ratio=float(q[i] / a[i]),
                         ratio_ci=ci[i].tolist(), max_survival_diff=float(np.abs(Fa - Fq).max()),
                         mean_diff=float(Q["tau"][i].mean() - A["tau"][i].mean())
                         if max(A["tau"][i].max(), Q["tau"][i].max()) < INF else None))
    big = [r for r in rows if abs(r["ratio"] - 1) >= 0.2]
    ks = float(1.358 * np.sqrt(2 / A["tau"].shape[1]))             # two-sample 95% level of the maximum difference
    return dict(rows=rows, cells_20pct=len(big), survival_diff_95=float(ks),
                cells_survival_diff_over=sum(r["max_survival_diff"] > ks for r in rows),
                score_order=[ra["score_order"], rq["score_order"]], chosen=[ra["chosen"], rq["chosen"]],
                reopen=bool(big or ra["chosen"] != rq["chosen"]))


def detection(dat):
    mon = np.concatenate([np.arange(SUBSET), NPAR + np.arange(SUBSET)])
    rows = []
    for i, c in enumerate(CELLS):
        tau = dat["tau"][i][mon]
        for j, z in enumerate(SIZES):
            d = dat["det"][i][:, j]
            both = (d < INF) & (tau < INF)
            rows.append(dict(T=c[0], h=c[1], L=c[2], size=z, **{f"q{int(100 * p)}": fin(quant(d, p)) for p in (0.1, 0.5, 0.9)},
                             missed=int((d == INF).sum()), lead_med=float(np.median((tau - d)[both])) if both.any() else None))
    return rows


def main():
    sys.path.insert(0, str(Path.cwd() / "main"))
    da, dq, outp = sys.argv[1:]
    A, Q = load(da, "aligned"), load(dq, "eq_plus")
    rng = np.random.default_rng(SEED)
    (ra, ma), (rq, mq) = regression(A["tau"], rng), regression(Q["tau"], rng)
    res = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), code_sha={k: v[0] for k, v in WANT.items()},
               inputs_content_sha256=[A["inputs"], Q["inputs"]], params=dict(nboot=NBOOT, keep=KEEP, seed=SEED, shifts=SHIFTS),
               cells=CELLS, regression=dict(aligned=ra, eq_plus=rq), grids=dict(aligned=grids(A, ra), eq_plus=grids(Q, rq)),
               sensitivity=sensitivity(A, Q, ra, rq, ma, mq), detection=dict(aligned=detection(A), eq_plus=detection(Q)))
    Path(outp).write_text(json.dumps(res, indent=1, allow_nan=False))
    for p, r in res["regression"].items():
        print(f"== {p}: chosen {r['chosen']}, lowest {r['lowest_score']}, b0 promoted {r['b0_promoted']} "
              f"({r['b0_better_both_frac']:.3f}), order kept {r['order_kept_frac']}")
        for f, d in r["forms"].items():
            print(f"  {f:<2} score {d['score']:.4f} {[round(v, 4) for v in d['score_boot_q025_975']]} rms {d['fit_rms']:.4f} "
                  f"delta {d['temp_slope_delta']:.3f} E0 {d['E0']:.2f} x temp {d['E_temp']:.2f} = E {d['E']:.2f} "
                  + " ".join(f"{k}: {v['mean_abs']:.3f} worst {v['worst_cell']} {v['worst_log']:+.3f}" for k, v in d["folds"].items()))
        print(f"  all candidates: {r['all_candidates_ge']}, score order {r['score_order']}")
        print("  T=1.6 tau " + "; ".join(f"h{e['h']} L{e['L']} " + "/".join(f"{e[f]:.0f}" for f in DOF) + f" x{e['spread_candidates']:.1f}"
                                         for e in r["extrapolated_tau"] if e["T"] == 1.6 and e["L"] in (24, 64, 256)))
        g = res["grids"][p]
        print(f"  center eligible {g['center_eligible']}, tail eligible {g['tail_eligible']} ({g['tail_cells']}/32), "
              f"conflict base vs tail {g['conflict_sec5_base_vs_tail']}, censored {sum(g['censored'])}")
        for k, v in g["summary"].items():
            print(f"  {k:<6} {v}")
        for v in g["shifted"]:
            print(f"  shift {v['shift']:+.1f} {v['grid']:<6} in10-90 min {v['in_10_90_min']} mean {v['in_10_90_mean']:.2f} zero "
                  f"{v['cells_with_0']:<2} before-first {v['max_frac_before_first']:.4f} alive-at-end {v['max_alive_frac_at_end']:.4f}")
    s = res["sensitivity"]
    print(f"prep: ratio {min(r['ratio'] for r in s['rows']):.3f}-{max(r['ratio'] for r in s['rows']):.3f}, "
          f"max survival diff {max(r['max_survival_diff'] for r in s['rows']):.3f}, "
          f"(95% {s['survival_diff_95']:.3f}, over in {s['cells_survival_diff_over']}), reopen {s['reopen']}")


if __name__ == "__main__":
    main()
