"""Development band (S arm) analysis: interface speed from row-wise interface positions over a sweep window common to
all L of a (T, h), the acceleration ratio, and a distance-matched bulk check against the natural path. The definitions
are fixed when every cell meets |v / v_lr - 1| <= VLR_TOL (freeze_ok in the output).

Usage (repository root, python; reads only):
  python research/a_dev/slab_analysis.py OUT_DIR NATURAL_SUMMARY.json RESULT.json
OUT_DIR holds stage-1 outputs (slab and natural); only role="dev", code_sha = WANT outputs are used.
t_s = L/(4|v|), t_s' = min(t_s, tau_natural).

Definitions:
- Block field blocks[t, by, bx] = down spins in a 2x2 block (0..4), B = L/2; the planted slab is block columns
  0..B/2-1. Down block: count >= DOWN.
- Row extents: per block row, from the core column c0 = (B/2 - 1) // 2, scan right and left; the run ends before the
  first two consecutive non-down blocks (a single non-down block is bridged). ext_R, ext_L (blocks). Row width
  w_row = min(B, 1 + ext_R + ext_L); a row with w_row = B is saturated.
- Per parent and sweep: w = row median of w_row; R, Lf = row medians of ext_R, ext_L over unsaturated rows (NaN when
  none). psi = parent mean of w / B. v (spins/sweep) = dw/dt with w in blocks; v_R = 2 dR/dt, v_L = 2 dLf/dt.
- Common window: for each (T, h), on the smallest L: t_a = the later of the first sweep with psi >= E_LO and the first
  sweep with parent-mean w >= B/2 + W_MOVE; t_b = the later of the last sweep with psi <= E_HI and the W_PTS-th
  analysed sweep from t_a. Every L of that (T, h) is fitted over the analysed sweeps in [t_a, t_b]. v = slope of the parent-mean w there.
  v_fit = slope over psi in [P_LO, P_HI] of the same cell, accel = v_fit / v.
  v_lr = (v_R + v_L) / 2 over the same window; v_lr_ok when |v / v_lr - 1| <= VLR_TOL. Linearity of [P_LO, P_HI] is reported.
- t_s = L / (4 v); t_s' = min(t_s, tau_med of the natural path of the same cell).
- Distance-matched bulk check: in the slab, for each unsaturated row and each side, the up stretch starts with the two
  non-down blocks that end the run (q = 0, 1); the down fraction at q = d (d = 2..D_MAX, only where q = d does not
  reach the other end's pair, i.e. d <= len - 3) is pooled over rows, sides and parents; a side whose run ended inside
  the planted slab is left out. In the natural aligned path of the same cell (block 0, first N_NAT parents, alive
  parents only), every pair of consecutive non-down blocks in a row is a reference, and the down fraction at distance
  d beyond it (both directions) is pooled the same way. Same dynamics in the up region gives ratio 1 at every d.
  Diagnostic only. Reported per d: the per-sweep ratio averaged with slab-reference weights over the sweeps with psi
  <= P_HI, at least N_NAT_MIN alive natural parents and at least PROF_MIN slab references at that d, and at the last
  such sweep.
"""
import glob
import hashlib
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path.cwd() / "main"))
import lib  # noqa: E402

WANT = "ebc039fcd09d9757010ad625da8d73a7cc4ab1fb56cfec7fb859604f894eb9e7"
DOWN = 3
P_LO, P_MID, P_HI = 0.55, 0.675, 0.80
E_LO, E_HI = 0.52, 0.62
D_MAX = 6
W_MOVE = 1.0        # blocks the parent-mean width must have moved before the speed window starts
W_PTS = 5           # least sweeps in the speed window
VLR_TOL = 0.10      # freeze condition: |v / ((v_R + v_L) / 2) - 1| <= VLR_TOL in every cell
PROF_MIN = 200
N_NAT_MIN = 59
MAX_T = 512           # at most this many strided sweeps per cell, plus every sweep up to ALL_T
ALL_T = 256
LIN_LO, LIN_HI = 0.8, 1.25
N_NAT = 512
CHUNK = 64             # parents per labelling chunk
STRUCT = np.zeros((3, 3, 3), bool)
STRUCT[1, 1, :] = STRUCT[1, :, 1] = True      # 4-neighbour within a sweep, never across sweeps


def meta_of(f):
    with np.load(f, allow_pickle=False) as z:
        return json.loads(bytes(z["_meta"]).decode())


def slab_bulk(blk):
    """blk: [m, B, B] uint8 block counts (m independent sweeps). Returns slab and bulk down-block counts, each [m]."""
    m, B, _ = blk.shape
    down = blk >= DOWN
    lab, n = ndimage.label(down, structure=STRUCT)
    if n == 0:
        return np.zeros(m, np.int64), np.zeros(m, np.int64)
    # periodic merges: rows 0 / B-1 and columns 0 / B-1 of the same sweep
    a = np.concatenate([lab[:, 0, :].ravel(), lab[:, :, 0].ravel()])
    b = np.concatenate([lab[:, B - 1, :].ravel(), lab[:, :, B - 1].ravel()])
    k = (a > 0) & (b > 0)
    g = coo_matrix((np.ones(int(k.sum()), np.int8), (a[k], b[k])), shape=(n + 1, n + 1))
    _, comp = connected_components(g, directed=False)
    root = comp[lab]                                       # [m, B, B]; background (label 0) has its own root
    bg = comp[0]
    # a component spans when it has a block in every row
    rows = np.broadcast_to(np.arange(B)[None, :, None], root.shape)
    sel = down
    pair = np.unique(root[sel].astype(np.int64) * B + rows[sel])
    cnt = np.bincount(pair // B, minlength=comp.max() + 1)
    span = cnt == B
    span[bg] = False
    in_slab = down & span[root]
    slab = in_slab.sum(axis=(1, 2))
    bulk = down.sum(axis=(1, 2)) - slab
    return slab.astype(np.int64), bulk.astype(np.int64)


def extents(blk):
    """blk: [m, B, B] block counts (axis 1 = block row, axis 2 = block column). Returns per sample: row-median width w,
    row medians of ext_R and ext_L over unsaturated rows (NaN if none), far-region down blocks and far blocks."""
    m, B, _ = blk.shape
    c0 = (B // 2 - 1) // 2
    nd = blk < DOWN                                          # non-down
    ext = []
    for sgn in (1, -1):
        idx = (c0 + sgn * np.arange(1, B)) % B               # c0+1, c0+2, ... (or leftwards), B-1 positions
        g = nd[:, :, idx]                                    # [m, B, B-1]
        dbl = g[:, :, :-1] & g[:, :, 1:]                     # double gap starting at position k (k = 0..B-3)
        k = np.concatenate([dbl, np.ones(dbl.shape[:2] + (1,), bool)], axis=2).argmax(axis=2)
        none = ~dbl.any(axis=2)
        ext.append(np.where(none, B - 1 - g[:, :, -1].astype(int), k))     # [m, B]
    eR, eL = ext
    raw = 1 + eR + eL
    sat = raw >= B
    wrow = np.minimum(B, raw)
    w = np.median(wrow, axis=1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN samples give NaN, as intended
        mR = np.nanmedian(np.where(sat, np.nan, eR), axis=1) if (~sat).any() else np.full(m, np.nan)
        mL = np.nanmedian(np.where(sat, np.nan, eL), axis=1) if (~sat).any() else np.full(m, np.nan)
    # distance profile from each end of the up stretch (q = 0, 1 are the run-ending pair)
    ln = B - wrow                                            # [m, B]
    down = ~nd
    rows = np.arange(B)[None, :]
    smp = np.arange(m)[:, None]
    pn = np.zeros((m, D_MAX - 1), np.int64)
    pd_ = np.zeros((m, D_MAX - 1), np.int64)
    for d in range(2, D_MAX + 1):
        base = (~sat) & (d <= ln - 3)
        # a side whose run ended inside the planted slab (columns 0..B/2-1) is not an interface end: left out
        for col, inside in (((c0 + eR + 1 + d) % B, c0 + eR + 1 <= B // 2 - 1), ((c0 - eL - 1 - d) % B, c0 - eL - 1 >= 0)):
            ok = base & ~inside
            hit = down[smp, rows, col]
            pn[:, d - 2] += (ok & hit).sum(axis=1)
            pd_[:, d - 2] += ok.sum(axis=1)
    return w, mR, mL, pn, pd_


def nat_profile(blk):
    """Natural reference profile: per sample, down count and reference count at distance d = 2..D_MAX beyond every pair
    of consecutive non-down blocks in a row (both directions). Returns pn, pd [m, D_MAX-1]."""
    m = blk.shape[0]
    nd = blk < DOWN
    down = ~nd
    pn = np.zeros((m, D_MAX - 1), np.int64)
    pd_ = np.zeros((m, D_MAX - 1), np.int64)
    pr = nd & np.roll(nd, -1, axis=2)                        # pair at (p, p+1): rightwards reference at p
    pl = nd & np.roll(nd, 1, axis=2)                         # pair at (p, p-1): leftwards reference at p
    for d in range(2, D_MAX + 1):
        pn[:, d - 2] = (pr & np.roll(down, -d, axis=2)).sum(axis=(1, 2)) + (pl & np.roll(down, d, axis=2)).sum(axis=(1, 2))
        pd_[:, d - 2] = pr.sum(axis=(1, 2)) + pl.sum(axis=(1, 2))
    return pn, pd_


def series(blocks, ts, natural=False):
    """blocks [n, k, B, B], ts: slot indices. Returns slab and bulk counts [n, k], w, R, Lf [n, k] (slab only) and the
    distance profile counts pn, pd [n, k, D_MAX-1] (slab ends or natural references)."""
    n, k = blocks.shape[0], len(ts)
    S = np.zeros((n, k), np.int64)
    U = np.zeros((n, k), np.int64)
    Wd, ER, EL = np.zeros((n, k)), np.zeros((n, k)), np.zeros((n, k))
    PN = np.zeros((n, k, D_MAX - 1), np.int64)
    PD = np.zeros((n, k, D_MAX - 1), np.int64)
    for i in range(0, n, CHUNK):
        sub = np.asarray(blocks[i:i + CHUNK][:, ts])                  # [c, k, B, B]
        c = sub.shape[0]
        flat = sub.reshape(c * k, *sub.shape[2:])
        s, u = slab_bulk(flat)
        S[i:i + c], U[i:i + c] = s.reshape(c, -1), u.reshape(c, -1)
        if natural:
            pn, pd_ = nat_profile(flat)
        else:
            w, r, l, pn, pd_ = extents(flat)
            Wd[i:i + c], ER[i:i + c], EL[i:i + c] = w.reshape(c, -1), r.reshape(c, -1), l.reshape(c, -1)
        PN[i:i + c], PD[i:i + c] = pn.reshape(c, k, -1), pd_.reshape(c, k, -1)
    return S, U, Wd, ER, EL, PN, PD


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def fit(t, y):
    return float(np.polyfit(t, y, 1)[0]) if len(t) >= 3 else None


def main():
    od, natp, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    nat_sum = json.loads(Path(natp).read_text())
    assert nat_sum["code_sha"] == WANT
    tau = {(c["T"], c["h"], c["L"]): c["tau_med"] for c in nat_sum["cells"] if c["prep"] == "aligned" and c["n_eq"] == 0}
    slabs, nats = defaultdict(list), defaultdict(list)
    for f in sorted(glob.glob(od + "/*.npz")):
        if f.endswith(".diag.npz"):
            continue
        m = meta_of(f)
        s = m["spec"]
        if s["kind"] not in ("slab", "natural") or s.get("exp") != "A":
            continue
        if m["code"]["code_sha"] != WANT or s["role"] != "dev":
            raise SystemExit(f"foreign output {f}")
        key = (s["T"], s["h"], s["L"])
        if s["kind"] == "slab":
            slabs[key].append(f)
        elif s["block"] == 0 and s["prep"] == "aligned" and s["n_eq"] == 0 and s["j0"] == 0:
            nats[key].append(f)
    assert all(len(v) == 1 for v in slabs.values()), slabs
    assert all(len(v) == 1 for v in nats.values()), nats
    inputs = {}
    cells = {}
    for key in sorted(slabs, key=lambda k: (k[0], -k[1], k[2])):
        f = slabs[key][0]
        a, m = lib.load_all(f)
        s = m["spec"]
        inputs[Path(f).name] = m["content_sha256"]
        L, W, B = s["L"], s["window"], s["L"] // 2
        assert s["j0"] == 0 and s["block"] == 0 and s["prep"] == "aligned" and list(s["block_times"]) == list(range(1, W + 1))
        stride = max(1, W // MAX_T)
        tsw = np.union1d(np.arange(1, min(W, ALL_T) + 1), np.arange(1, W + 1, stride))   # analysed sweeps
        S, U, Wd, ER, EL, PN, PD = series(a["blocks"], tsw - 1)
        c = dict(L=L, W=W, B=B, stride=stride, tsw=tsw, n=S.shape[0], pm=(S / B**2).mean(axis=0), Wd=Wd,
                 wm=Wd.mean(axis=0), PN=PN.sum(axis=0), PD=PD.sum(axis=0))
        c["psi"] = c["wm"] / B
        with np.errstate(all="ignore"):
            c["Rm"], c["Lm"] = np.nanmean(ER, axis=0), np.nanmean(EL, axis=0)
        if key in nats:
            fn_ = nats[key][0]
            an, mn = lib.load_all(fn_)
            inputs[Path(fn_).name] = mn["content_sha256"]
            bt = list(mn["spec"]["block_times"])
            t_L = max(t for i, t in enumerate(bt) if t == i + 1)  # every sweep recorded up to t_L
            tt = tsw[tsw <= t_L]
            _, _, _, _, _, PNn, PDn = series(an["blocks"][:N_NAT], [t - 1 for t in tt], natural=True)
            taun = an["tau"][:N_NAT]
            alive = (taun[:, None] < 0) | (taun[:, None] > tt[None, :])
            c["nat"] = dict(t_L=t_L, k=len(tt), alive=alive.sum(axis=0),
                            PN=(PNn * alive[:, :, None]).sum(axis=0), PD=(PDn * alive[:, :, None]).sum(axis=0))
        cells[key] = c
        print("read", key, flush=True)

    def win(x, lo, hi):
        return (x >= lo) & (x <= hi)
    windows = {}
    for (T, h) in sorted({k[:2] for k in cells}):
        Ls = sorted(k[2] for k in cells if k[:2] == (T, h))
        c = cells[(T, h, Ls[0])]
        tw, se = c["tsw"], win(c["psi"], E_LO, E_HI)
        mv = np.nonzero(c["wm"] >= c["B"] / 2 + W_MOVE)[0]
        if se.any() and len(mv):
            i_a = max(int(np.nonzero(se)[0].min()), int(mv[0]))
            i_b = min(max(int(np.nonzero(se)[0].max()), i_a + W_PTS - 1), len(tw) - 1)
            windows[(T, h)] = (int(tw[i_a]), int(tw[i_b]), Ls[0])
        else:
            windows[(T, h)] = None
    rows = []
    for key, c in cells.items():
        L, W, B, tsw, psi, wm = c["L"], c["W"], c["B"], c["tsw"], c["psi"], c["wm"]
        wd = windows[key[:2]]
        se = (tsw >= wd[0]) & (tsw <= wd[1]) if wd else np.zeros(len(tsw), bool)
        sf = win(psi, P_LO, P_HI)
        v = fit(tsw[se], wm[se])
        v_fit = fit(tsw[sf], wm[sf])
        accel = v_fit / v if (v and v_fit) else None

        def fit_ok(y, sel):
            ok = sel & np.isfinite(y)
            return 2 * fit(tsw[ok], y[ok]) if ok.sum() >= 3 else None
        vR, vL = fit_ok(c["Rm"], se), fit_ok(c["Lm"], se)
        v_lr = (vR + vL) / 2 if (vR is not None and vL is not None) else None
        v_lr_dev = v / v_lr - 1 if (v and v_lr) else None
        s_a = fit(tsw[win(psi, P_LO, P_MID)], psi[win(psi, P_LO, P_MID)])
        s_b = fit(tsw[win(psi, P_MID, P_HI)], psi[win(psi, P_MID, P_HI)])
        ratio = s_b / s_a if (s_a and s_b) else None
        t_s = L / (4 * v) if v and v > 0 else None
        per = [np.polyfit(tsw[se], c["Wd"][j, se], 1)[0] for j in range(c["n"])] if se.sum() >= 3 else []
        pm = c["pm"]
        sa = win(pm, P_LO, P_HI)
        sl = fit(tsw[sa], pm[sa])
        v_area = sl * B if sl else None
        tn = tau.get(key)
        t_s2 = min(t_s, tn) if (t_s and tn) else None
        prof = None
        if "nat" in c:
            nb = c["nat"]
            k = nb["k"]
            prof = []
            for di in range(D_MAX - 1):
                sn, sd = c["PN"][:k, di], c["PD"][:k, di]
                nn, ndn = nb["PN"][:, di], nb["PD"][:, di]
                ok = (psi[:k] <= P_HI) & (nb["alive"] >= N_NAT_MIN) & (sd >= PROF_MIN) & (ndn > 0) & (nn > 0)
                if not ok.any():
                    prof.append(dict(d=di + 2, sweeps=0))
                    continue
                with np.errstate(all="ignore"):
                    rs, rn = sn / sd, nn / ndn
                last = int(np.nonzero(ok)[0][-1])
                prof.append(dict(d=di + 2, sweeps=int(ok.sum()), t=[int(tsw[:k][ok][0]), int(tsw[last])],
                                 ratio=num((sd[ok] * rs[ok] / rn[ok]).sum() / sd[ok].sum()),   # per-sweep, slab-ref weighted
                                 ratio_last=num(rs[last] / rn[last]), rho_slab_last=num(rs[last]),
                                 rho_nat_last=num(rn[last]), slab_refs_last=int(sd[last])))

        def at(t):
            if t is None:
                return None
            i = max(int(np.searchsorted(tsw, min(t, W), side="right")) - 1, 0)
            return dict(t=int(tsw[i]), psi=num(psi[i]), phi=num(pm[i]))
        rows.append(dict(
            T=key[0], h=key[1], L=L, W=W, B=B, n=c["n"], stride=c["stride"],
            window=list(wd[:2]) if wd else None, window_from_L=wd[2] if wd else None, window_sweeps=int(se.sum()),
            fit_sweeps=int(sf.sum()), fit_t=[int(tsw[sf].min()), int(tsw[sf].max())] if sf.any() else None,
            v=num(v), v_R=num(vR), v_L=num(vL), v_fit=num(v_fit), accel=num(accel), v_area=num(v_area),
            v_lr=num(v_lr), v_lr_dev=num(v_lr_dev), v_lr_ok=(v_lr_dev is not None and abs(v_lr_dev) <= VLR_TOL),
            slope_ratio=num(ratio), linear=(ratio is not None and LIN_LO <= ratio <= LIN_HI),
            v_parent_q=[float(x) for x in np.quantile(per, (0.25, 0.5, 0.75))] if len(per) else None,
            t_s=num(t_s), tau_nat_med=tn, t_s_cut=num(t_s2), cut_by_tau=(t_s2 is not None and t_s2 < t_s),
            psi_end=num(psi[-1]), bulk_profile=prof, at_t_s=at(t_s), at_t_s_cut=at(t_s2),
            nat_t_L=c["nat"]["t_L"] if "nat" in c else None))
        print(key, "win=%s v=%s vR=%s vL=%s v_fit=%s accel=%s" % (wd, num(v), num(vR), num(vL), num(v_fit), num(accel)),
              "prof=%s" % [p.get("ratio") for p in (prof or [])], flush=True)
    freeze_ok = all(r["v_lr_ok"] for r in rows)
    print("freeze condition (every cell |v/v_lr - 1| <= %.2f):" % VLR_TOL, freeze_ok, flush=True)
    me = Path(__file__).read_bytes()
    Path(outp).write_text(json.dumps(dict(
        code_sha=WANT, script="research/a_dev/slab_analysis.py", script_sha256=hashlib.sha256(me).hexdigest(),
        freeze_ok=freeze_ok, natural_summary_sha256=hashlib.sha256(Path(natp).read_bytes()).hexdigest(), inputs_content_sha256=inputs,
        params=dict(DOWN=DOWN, P=[P_LO, P_MID, P_HI], E=[E_LO, E_HI], LIN=[LIN_LO, LIN_HI], D_MAX=D_MAX, PROF_MIN=PROF_MIN, W_MOVE=W_MOVE, W_PTS=W_PTS, VLR_TOL=VLR_TOL, N_NAT=N_NAT, N_NAT_MIN=N_NAT_MIN, MAX_T=MAX_T, ALL_T=ALL_T), cells=rows),
        indent=1, default=float))


if __name__ == "__main__":
    main()
