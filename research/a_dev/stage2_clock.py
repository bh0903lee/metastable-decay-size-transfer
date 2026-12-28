"""A dev stage 2, disk and slab clocks: decision-time regression, record-schedule metrics, slab speed regression, t_s
table. Reads outputs, writes one JSON; decides nothing beyond the regression choice.

Usage (repository root, python): stage2_clock.py DD_OUT_DIR STAGE2_NATURAL.json SLAB_V6.json SLAB_V6_SE.txt RESULT.json
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

EQ_DISK_RUNS_CODE = "20d153cfd004f337cddd13f006b106a46d922403fd661dd4bc9245f398dd9760"   # runner code_sha of the development runs with equilibrated starts and disc control
SLAB_SCRIPT = "cc63809d5e3688e724f195e1d535d0e650d36e451a2c136dea64045b92be5977"
NAT_SCRIPT = "eb20aa9b6aa8d6f223ec6d737ca968ec9ba1e9c41224d98bc126119440c278a9"
TS, HS, LS = (1.8, 2.0), (0.14, 0.18, 0.24, 0.36), (24, 32, 48, 64)
RS = {24: (2, 3, 4), 32: (2, 3, 4, 6), 48: (2, 3, 4, 6, 8), 64: (2, 3, 4, 6, 8, 10)}
KEYS = [(T, h, L, r) for T in TS for h in HS for L in LS for r in RS[L]]
N, NBOOT, KEEP, SEED, MIN_SIDE = 2048, 1000, 0.95, 20261213, 30
INF = np.iinfo(np.int64).max
ABS = np.unique(np.rint(256 ** (np.arange(13) / 12)).astype(np.int64))
ABS512 = np.unique(np.rint(512 ** (np.arange(13) / 12)).astype(np.int64))
CLOCK = np.arange(-5, 7) / 2
SHIFTS = (-2, -1, 0, 1, 2)
TEMP_RATIO = (1 / 1.6 - 1 / 1.8) / (1 / 1.8 - 1 / 2.0)
T_, H_, L_, R_ = (np.array(x, float) for x in zip(*KEYS))
DISK_FOLDS = {"h014": H_ == 0.14, "L48_64": L_ >= 48, "r4": R_ == 4, "r8_10": R_ >= 8}


def sigma(T):
    return 2 + T * np.log(np.tanh(1 / T))


def mag(T):
    return (1 - np.sinh(2 / T) ** -4.0) ** 0.125


def disk_design(form, T, h, r):
    cols = [np.ones_like(T), 1 / T, 1 / (T * h)]
    x = np.log(r) if form != "d3" else np.log(r * 2 * mag(T) * h / sigma(T))
    return np.stack(cols + [x] + ([x ** 2] if form != "d1" else []), -1)


def slab_design(form, T, h):
    """Design and fixed offset of log v."""
    one = np.ones_like(T)
    if form == "s2":
        return np.stack([one, 1 / T], -1), np.log(h)
    return np.stack([one, 1 / T, np.log(h) if form == "s1" else h], -1), np.zeros_like(T)


def lsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def select(designs, Y, folds):
    """designs: form -> (X, offset). Y: rows of targets, row 0 the data, the rest resamples. Rule: lowest maximum over the
    folds of the mean |log error|; a rival whose order is not kept in KEEP of the resamples ties, then fewer parameters."""
    names = list(designs)
    S, rec = {}, {}
    for f, (X, off) in designs.items():
        M = []
        for k, hd in folds.items():
            if np.linalg.matrix_rank(X[~hd]) < X.shape[1]:
                raise SystemExit(f"{f} {k}: rank deficient")
            P = lsq(X[~hd], (Y - off)[:, ~hd].T)               # parameters x targets
            e = (X[hd] @ P).T + off[hd] - Y[:, hd]
            M.append(np.abs(e).mean(1))
            rec.setdefault(f, dict(folds={}))["folds"][k] = dict(mean_abs=float(M[-1][0]), max_abs=float(np.abs(e[0]).max()),
                                                                err=e[0].tolist())
        S[f] = np.max(M, 0)
        p = lsq(X, Y[0] - off)
        rec[f].update(dof=X.shape[1], params=p.tolist(), score=float(S[f][0]),
                      score_boot_q025_975=np.quantile(S[f][1:], [0.025, 0.975]).tolist(),
                      rms=float(np.sqrt(np.mean((X @ p + off - Y[0]) ** 2))))
    win = min(names, key=lambda f: S[f][0])
    keep = {f: float((S[win][1:] < S[f][1:]).mean()) for f in names if f != win}
    tied = [win] + [f for f, v in keep.items() if v < KEEP]
    pick = min(tied, key=lambda f: (rec[f]["dof"], rec[f]["score"]))
    return pick, dict(forms=rec, lowest_score=win, order_kept_frac=keep, chosen=pick)


def med(t, p=0.5):
    """Lower empirical p-quantile along the last axis (undecided = INF)."""
    k = max(int(np.ceil(p * t.shape[-1] - 1e-9)) - 1, 0)
    return np.partition(t, k, axis=-1)[..., k]


def load(outdir):
    import lib
    got, shas = {}, []
    for f in sorted(glob.glob(outdir + "/*.npz")):
        if f.endswith(".diag.npz"):
            continue
        if len(got) % 48 == 0:
            print(f"loaded {len(got)}", file=sys.stderr, flush=True)
        a, m = lib.load_npz(f)
        s = m["spec"]
        key = (s["T"], -s["h"], s["L"], s["r"], bool(s["control"]))
        ok = (m["code"]["code_sha"] == EQ_DISK_RUNS_CODE and s["role"] == "dev" and s["kind"] == "disk" and s["tag"] == "dec" and s["exp"] == "A"
              and s["prep"] == "aligned" and s.get("series_stride", 0) == 0 and s["grow_mult"] == 2 and s["j0"] == 0
              and s["j1"] == N and key[:4] in KEYS and key not in got)
        side, ex = a["side"].astype(int), a["exit_sweep"].astype(np.int64)
        dec = side != 0
        if not ok or len(side) != N or not np.isin(side, (-1, 0, 1)).all() or not ((ex[dec] >= 1) & (ex[dec] <= s["window"])).all():
            raise SystemExit(f"unexpected output {f}: {key}")
        got[key] = (side, np.where(dec, ex, INF), s["window"])
        shas.append(m["content_sha256"])
    if len(got) != 2 * len(KEYS):
        raise SystemExit(f"{len(got)} outputs, expected {2 * len(KEYS)}")
    return got, hashlib.sha256("\n".join(sorted(shas)).encode()).hexdigest()


def clock_times(center, W):
    t = np.unique(np.concatenate([[1], np.maximum(1, np.rint(center * 2.0 ** CLOCK)).astype(np.int64)]))
    return t[t <= W]


def metrics(side, ex, times):
    """Frames before the decision (record times < exit sweep) per outcome."""
    fr = np.searchsorted(times, ex, "left")                    # times strictly before the decision; INF counts all
    out = dict(n_times=len(times), last=int(times[-1]))
    for name, s in (("grow", side == 1), ("shrink", side == -1)):
        k = int(s.sum())
        out[name] = dict(n=k) if k < MIN_SIDE else dict(
            n=k, frames_mean=float(fr[s].mean()), frames_med=float(np.median(fr[s])), early=float((fr[s] < 2).mean()),
            early_floor=float((ex[s] <= 2).mean()), in_10_90=int(((times >= med(ex[s], 0.1)) & (times <= med(ex[s], 0.9))).sum()),
            after_last=float((ex[s] > times[-1]).mean()))
    return out


def summary(ms):
    out = {}
    for name in ("grow", "shrink"):
        v = [m[name] for m in ms if "early" in m[name]]
        out[name] = dict(cells=len(v)) if not v else dict(
            cells=len(v), frames_mean=float(np.mean([x["frames_mean"] for x in v])), frames_min=min(x["frames_mean"] for x in v),
            early_max=max(x["early"] for x in v), early_mean=float(np.mean([x["early"] for x in v])),
            early_floor_max=max(x["early_floor"] for x in v), early_floor_mean=float(np.mean([x["early_floor"] for x in v])),
            in_10_90_mean=float(np.mean([x["in_10_90"] for x in v])), in_10_90_min=min(x["in_10_90"] for x in v),
            after_last_max=max(x["after_last"] for x in v), after_last_mean=float(np.mean([x["after_last"] for x in v])))
        if v:                                                 # the cell with the largest share after the last record
            w = max((m for m in ms if "early" in m[name]), key=lambda m: m[name]["after_last"])
            out[name]["worst_after_last"] = [w[a] for a in "ThLr"] if w[name]["after_last"] > 0 else None
    return out


def tag(i):
    return dict(zip("ThLr", KEYS[i]))


def predictions(rec):
    """tau_d of the three forms where there are no development data, and the temperature residual of each form."""
    rows = []
    for T in (1.6, 1.8, 2.0):
        for h in ((0.12,) + HS if T == 1.6 else (0.12,)):
            for r in RS[64]:
                v = {f: float(np.exp(disk_design(f, np.array([T]), np.array([h]), np.array([float(r)])) @ np.array(d["params"]))[0])
                     for f, d in rec["forms"].items()}
                rows.append(dict(T=T, h=h, r=r, **v, spread=max(v.values()) / min(v.values())))
    return rows


def growth_scale(got, speed):
    """Growth-side q50, q90, q99 of the decision time times the interface speed v(T, h), cells with mostly growth.
    (largest product) / v(holdout) is a LOW estimate of the late end at the holdout: the product grows toward weak
    field and low T. backtest: the same estimate of T=1.8 |h|=0.14 from T=2.0 |h|>=0.18, over the observed value."""
    rows = []
    for k in KEYS:
        side, ex, _ = got[k + (False,)]
        g = ex[side == 1]
        if len(g) >= N / 2:
            v = speed["cells"][k[:2]]
            rows.append(dict(zip("ThLr", k), q50=int(med(g)), q90=int(med(g, 0.9)), q99=int(med(g, 0.99)), v=v,
                             q50_v=float(med(g) * v), q90_v=float(med(g, 0.9) * v), q99_v=float(med(g, 0.99) * v)))
    late = [dict(r=r, q90_v_max=max(x["q90_v"] for x in rows if x["r"] == r), q99_v_max=max(x["q99_v"] for x in rows if x["r"] == r),
                 q90_at_holdout={f: max(x["q90_v"] for x in rows if x["r"] == r) / v for f, v in speed["holdout"].items()},
                 q99_at_holdout={f: max(x["q99_v"] for x in rows if x["r"] == r) / v for f, v in speed["holdout"].items()})
            for r in RS[64] if any(x["r"] == r for x in rows)]
    back = []
    for x in rows:
        if (x["T"], x["h"]) == (1.8, 0.14):
            src = [y for y in rows if y["T"] == 2.0 and y["h"] >= 0.18 and (y["L"], y["r"]) == (x["L"], x["r"])]
            back.append(dict(L=x["L"], r=x["r"], **{q: max(y[q + "_v"] for y in src) / x["v"] / x[q] for q in ("q90", "q99")}))
    return dict(rows=rows, late=late, backtest=back)


def disk(got, nat, rng, speed):
    ex = np.array([got[k + (False,)][1] for k in KEYS])
    Y = [med(ex)]
    for _ in range(NBOOT):
        Y.append(med(np.take_along_axis(ex, rng.integers(0, N, ex.shape), 1)))
    Y = np.array(Y)
    if (Y == INF).any():
        raise SystemExit("a decision-time median is not reached")
    tau, Y = Y[0], np.log(Y)
    X = {f: (disk_design(f, T_, H_, R_), np.zeros(len(KEYS))) for f in ("d1", "d2", "d3")}
    pick, rec = select(X, Y, DISK_FOLDS)
    res = Y[0] - X[pick][0] @ np.array(rec["forms"][pick]["params"])
    rec["residual_by_L"] = {str(L): dict(mean=float(res[L_ == L].mean()), max_abs=float(np.abs(res[L_ == L]).max())) for L in LS}
    for f, d in rec["forms"].items():                         # L48_64 also removes r = 8, 10 from the fit: split it by r
        e, rr = np.abs(d["folds"]["L48_64"]["err"]), R_[DISK_FOLDS["L48_64"]]
        d["L48_64_by_r"] = dict(r_le_6=float(e[rr <= 6].mean()), r_ge_8=float(e[rr >= 8].mean()))
        z = dict(zip(KEYS, Y[0] - X[f][0] @ np.array(d["params"])))
        d["temp_slope_delta"] = float(max(abs(z[k] - z[(2.0,) + k[1:]]) for k in KEYS if k[0] == 1.8))
        d["temp_factor"] = float(np.exp(TEMP_RATIO * d["temp_slope_delta"]))
    rec["predictions"] = predictions(rec)
    sides = []
    for i, k in enumerate(KEYS):
        side, x, _ = got[k + (False,)]
        sides.append(dict(**tag(i), p_grow=float((side == 1).mean()), tau_d=int(tau[i]),
                          grow_med=int(med(x[side == 1])) if (side == 1).any() else None,
                          shrink_med=int(med(x[side == -1])) if (side == -1).any() else None))
    rows = {"clock": [], "abs": []}
    for k, hd in DISK_FOLDS.items():
        for i, e in zip(np.flatnonzero(hd), rec["forms"][pick]["folds"][k]["err"]):
            side, x, W = got[KEYS[i] + (False,)]
            c = float(tau[i] * np.exp(e))
            rows["clock"].append(dict(fold=k, **tag(i), tau_d=int(tau[i]), center=c, **metrics(side, x, clock_times(c, W))))
            rows["abs"].append(dict(fold=k, **tag(i), **metrics(side, x, ABS[ABS <= W])))
    comp = {g: {k: summary([r for r in v if r["fold"] == k]) for k in DISK_FOLDS} for g, v in rows.items()}
    shift = {str(s): [dict(**tag(i), **metrics(*got[KEYS[i] + (False,)][:2], clock_times(tau[i] * 2.0 ** s, got[KEYS[i] + (False,)][2])))
                      for i in range(len(KEYS))] for s in SHIFTS}
    absall = [dict(**tag(i), **metrics(*got[KEYS[i] + (False,)][:2], ABS[ABS <= got[KEYS[i] + (False,)][2]])) for i in range(len(KEYS))]
    abs512 = [dict(**tag(i), **metrics(*got[KEYS[i] + (False,)][:2], ABS512[ABS512 <= got[KEYS[i] + (False,)][2]])) for i in range(len(KEYS))]
    abs_shift = {}
    for s in SHIFTS:
        ms = []
        for i, k in enumerate(KEYS):
            side, x, W = got[k + (False,)]
            t = np.unique(np.concatenate([[1], np.maximum(1, np.rint(ABS * 2.0 ** s)).astype(np.int64)]))
            ms.append(dict(**tag(i), **metrics(side, x, t[t <= W])))
        abs_shift[str(s)] = dict(rows=ms, summary=summary(ms))
    ctrl = []
    for i, k in enumerate(KEYS):
        side, x, W = got[k + (True,)]
        td, tn = int(med(x)), nat[k[:3]]
        ctrl.append(dict(**tag(i), tau_d=None if td == INF else td, tau_nat=tn, ratio=None if td == INF else td / tn,
                         undecided=int((side == 0).sum()), decided_below_half=bool((side != 0).mean() < 0.5),
                         clock=metrics(side, x, clock_times(tn, W)), abs=metrics(side, x, ABS[ABS <= W])))
    for c in ctrl:
        for g in ("clock", "abs"):
            c[g].update({a: c[a] for a in "ThLr"})
    return dict(sides=sides, growth_scale=growth_scale(got, speed), abs_shifted=abs_shift, abs512=dict(rows=abs512, summary=summary(abs512)), tau_d=tau.tolist(), regression=rec, masked=dict(rows=rows, summary=comp), shifted=dict(rows=shift,
                summary={s: summary(v) for s, v in shift.items()}), abs_all=dict(rows=absall, summary=summary(absall)),
                control=dict(rows=ctrl, clock=summary([c["clock"] for c in ctrl]), abs=summary([c["abs"] for c in ctrl])))


def slab(vj, sep, natj, nat, rng):
    if vj["script_sha256"] != SLAB_SCRIPT:
        raise SystemExit("slab result is not from the frozen script")
    v = {(c["T"], -c["h"], c["L"]): c["v"] for c in vj["cells"]}
    se = {}
    for line in Path(sep).read_text().split("\n"):
        if line.startswith("["):
            T, h, L, v0, s0 = json.loads(line)
            if abs(v0 - v[T, -h, L]) > 1e-12 or (T, -h, L) in se:
                raise SystemExit(f"SE table does not match v at {T} {h} {L}")
            se[T, -h, L] = s0
    cells = [(T, h) for T in TS for h in HS]
    if len(v) != 32 or set(se) != set(v):
        raise SystemExit("slab cells incomplete")
    V, S = [], []
    for T, h in cells:
        w = np.array([se[T, h, L] ** -2 for L in LS[1:]])
        V.append(float(w @ np.array([v[T, h, L] for L in LS[1:]]) / w.sum()))
        S.append(float(w.sum() ** -0.5))
    V, S = np.array(V), np.array(S)
    Tc, Hc = (np.array(x, float) for x in zip(*cells))
    Y = np.log(np.vstack([V, V + S * rng.normal(size=(NBOOT, len(V)))]))
    pick, rec = select({f: slab_design(f, Tc, Hc) for f in ("s1", "s2", "s3")}, Y, {"h014": Hc == 0.14, "h036": Hc == 0.36})
    c = natj["regression"]["aligned"]
    if c["chosen"] != "c":
        raise SystemExit("the natural regression is not form c")
    ext = {(e["T"], e["h"], e["L"]): e["c"] for e in c["extrapolated_tau"]}
    tab = []
    for T in (1.6, 1.8, 2.0):
        for h in (0.12,) + HS:
            vs = {}
            for f in ("s1", "s2", "s3"):
                X, off = slab_design(f, np.array([T]), np.array([h]))
                vs[f] = float(np.exp(X @ np.array(rec["forms"][f]["params"]) + off)[0])
            vv = float(V[cells.index((T, h))]) if (T, h) in cells else vs[pick]
            for L in (24, 32, 48, 64, 96, 128, 192, 256):
                tn = nat[T, h, L] if (T, h, L) in nat else ext[T, h, L]
                ts = L / (4 * vv)
                cs = min(ts, tn)
                times = np.unique(np.concatenate([[1], np.maximum(1, np.rint(np.arange(1, 13) * cs / 12)).astype(np.int64)]))
                tab.append(dict(schedule=times.tolist(), n_times=len(times), T=T, h=h, L=L, v=vv, v_forms=vs, measured=(T, h) in cells, t_s=ts, tau_nat=tn, t_s_cut=min(ts, tn),
                                cut=bool(tn < ts)))
    vmax, late = max(v.values()), max(c["v_fit"] for c in vj["cells"])
    start = [dict(T=c["T"], h=-c["h"], L=c["L"], fit_window=c["window"], accel=c["accel"],
                  schedule=next(t["schedule"] for t in tab if (t["T"], t["h"], t["L"]) == (c["T"], -c["h"], c["L"]))[:3])
             for c in vj["cells"]]
    return dict(cells=cells, v=V.tolist(), se=S.tolist(), regression=rec, t_s=tab, v_max=vmax, dt_max_sweeps=10 / vmax,
                v_max_late=late, dt_max_sweeps_late=10 / late, start=start)


def main():
    sys.path.insert(0, str(Path.cwd() / "main"))
    dd, natp, vp, sep, outp = sys.argv[1:]
    natj, vj = json.loads(Path(natp).read_text()), json.loads(Path(vp).read_text())
    if natj["script_sha256"] != NAT_SCRIPT:
        raise SystemExit("the natural result is not from the expected script")
    nat = {tuple(c): m for c, m in zip(natj["cells"], natj["regression"]["aligned"]["tau_med"])}
    rng = np.random.default_rng(SEED)
    got, inputs = load(dd)
    sl = slab(vj, sep, natj, nat, rng)
    speed = dict(cells={c: v for c, v in zip(sl["cells"], sl["v"])},
                 holdout=next(t["v_forms"] for t in sl["t_s"] if (t["T"], t["h"]) == (1.6, 0.12)))
    res = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), code_sha=EQ_DISK_RUNS_CODE, inputs_content_sha256=inputs,
               inputs={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (natp, vp, sep)},
               params=dict(nboot=NBOOT, keep=KEEP, seed=SEED, min_side=MIN_SIDE, abs=ABS.tolist(), abs512=ABS512.tolist(), clock=CLOCK.tolist()),
               keys=KEYS, disk=disk(got, nat, rng, speed), slab=sl)
    Path(outp).write_text(json.dumps(res, indent=1, allow_nan=False))
    for name in ("disk", "slab"):
        r = res[name]["regression"]
        print(f"== {name}: chosen {r['chosen']}, lowest {r['lowest_score']}, order kept {r['order_kept_frac']}")
        for f, d in r["forms"].items():
            print(f"  {f} dof {d['dof']} score {d['score']:.4f} {[round(x, 4) for x in d['score_boot_q025_975']]} rms {d['rms']:.4f} "
                  + " ".join(f"{k}: {v['mean_abs']:.3f}/{v['max_abs']:.3f}" for k, v in d["folds"].items()))
    D = res["disk"]
    print("  residual by L", D["regression"]["residual_by_L"])

    def show(label, s):
        print(f"  {label:<14}" + " | ".join(f"{k} " + " ".join(f"{a} {b:.3f}" if isinstance(b, (int, float)) else f"{a} {b}" for a, b in x.items()) for k, x in s.items()))
    for k in DISK_FOLDS:
        for g in ("clock", "abs"):
            show(f"{k} {g}", D["masked"]["summary"][g][k])
    for s, x in D["shifted"]["summary"].items():
        show(f"shift {s}", x)
    show("abs 512", D["abs512"]["summary"])
    for s, x in D["abs_shifted"].items():
        show(f"abs shift {s}", x["summary"])
    for f, d in D["regression"]["forms"].items():
        print(f"  {f} temp delta {d['temp_slope_delta']:.3f} factor {d['temp_factor']:.2f} L48_64 by r {d['L48_64_by_r']}")
    for x in D["regression"]["predictions"]:
        if x["h"] == 0.12:
            print(f"  T{x['T']} h{x['h']} r{x['r']} " + "/".join(f"{x[f]:.0f}" for f in D["regression"]["forms"]) + f" x{x['spread']:.1f}")
    for x in D["growth_scale"]["late"]:
        print(f"  growth q90*v max r{x['r']} {x['q90_v_max']:.1f}, holdout q90 {[round(v) for v in x['q90_at_holdout'].values()]} "
              f"q99 {[round(v) for v in x['q99_at_holdout'].values()]}")
    print("  growth backtest (estimate / observed, T1.8 h0.14)", [(b["L"], b["r"], round(b["q90"], 2), round(b["q99"], 2)) for b in D["growth_scale"]["backtest"]])
    print("  control cells decided below half", sum(c["decided_below_half"] for c in D["control"]["rows"]))
    show("control clock", D["control"]["clock"])
    show("control abs", D["control"]["abs"])
    q = [c["ratio"] for c in D["control"]["rows"] if c["ratio"] is not None]
    print(f"  control tau_d / natural {min(q):.2f}-{max(q):.2f}")
    S = res["slab"]
    print(f"  v_max {S['v_max']:.3f}, dt <= {S['dt_max_sweeps']:.1f} (late speed {S['v_max_late']:.3f}, dt <= {S['dt_max_sweeps_late']:.1f}); cut cells {[(t['T'], t['h'], t['L']) for t in S['t_s'] if t['cut']]}")
    for t in S["t_s"]:
        if t["L"] in (24, 256) and not t["measured"]:
            print(f"  T{t['T']} h{t['h']} L{t['L']} v {t['v']:.3f} {[round(x, 3) for x in t['v_forms'].values()]} t_s {t['t_s']:.0f} tau {t['tau_nat']:.0f}")


if __name__ == "__main__":
    main()
