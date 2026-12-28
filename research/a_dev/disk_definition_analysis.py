"""Selection of the growth definition of the planted-disc runs from the development disk series.

Usage (repository root, python; reads only):
  analysis:      python research/a_dev/disk_definition_analysis.py OUT_DIR RESULT.json 2 0 1024
  confirmation:  python research/a_dev/disk_definition_analysis.py OUT_DIR RESULT.json 1 0 1024 --confirm ANALYSIS.json
Only disk outputs with tag "ser" and exactly the given block and parents are used. In confirmation mode only the cells
listed by the analysis and only the chosen family and P1 are computed. Series index i is sweep t = i + 1
(series_stride 1). Sentinel: no time = W + 1.
"""
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path.cwd() / "main"))
import lib  # noqa: E402
import plan  # noqa: E402

WANT = "ebc039fcd09d9757010ad625da8d73a7cc4ab1fb56cfec7fb859604f894eb9e7"
KS = (1, 4)
FAMS = ("P1", "P1c", "P1x2", "P3", "P4a")   # simplicity order
H = 64
JUMP = 8


def cp(x, n):
    """two-sided 95% Clopper-Pearson interval."""
    if n == 0:
        return (None, None)
    lo = 0.0 if x == 0 else float(beta.ppf(0.025, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(0.975, x + 1, n - x))
    return (lo, hi)


def first_run(c, k, W):
    """Per row: sweep t (1-based) at which condition c has held k consecutive sweeps for the first time; W+1 if never."""
    n = c.shape[0]
    cs = np.concatenate([np.zeros((n, 1), np.int32), np.cumsum(c, axis=1, dtype=np.int32)], axis=1)
    win = cs[:, k:] - cs[:, :-k]                # window ending at index i = k-1 .. W-1
    ok = win == k
    has = ok.any(axis=1)
    idx = np.argmax(ok, axis=1) + k              # index (k-1)+argmax -> t = index + 1
    return np.where(has, idx, W + 1)


def first_true(c, W):
    has = c.any(axis=1)
    return np.where(has, np.argmax(c, axis=1) + 1, W + 1)


def load(od, block, j0, j1):
    cells = defaultdict(dict)
    for f in sorted(glob.glob(od + "/*.npz")):
        if f.endswith(".diag.npz"):
            continue
        m = lib.load_npz(f)[1]
        s = m["spec"]
        if s["kind"] != "disk" or s.get("tag") != "ser" or (s["block"], s["j0"], s["j1"]) != (block, j0, j1):
            continue
        if m["code"]["code_sha"] != WANT or s["role"] != "dev" or s.get("series_stride") != 1:
            raise SystemExit(f"unexpected output {f}")
        a = lib.load_all(f)[0]
        key = (s["T"], s["h"], s["L"], s["r"])
        arm = "ctrl" if s["control"] else "disk"
        assert arm not in cells[key], (key, arm)
        cells[key][arm] = (s, a, m)
    return cells


def arm_times(s, a, control, W, G, Ar, Gc):
    touch, ring, lin, bg = a["ser_touch"], a["ser_ring"], a["ser_lineage"], a["ser_bg"]
    assert touch.shape[1] == W, (touch.shape, W)
    cond = {"P1": touch >= G, "P1c": touch >= Gc, "P1x2": touch >= 2 * G, "P4a": ring >= math.ceil(0.5 * Ar)}
    if not control:
        cond["P3"] = lin >= G
    shrink = None if control else touch <= 3
    tbg = first_true(bg >= G, W)
    out = {}
    for fam, c in cond.items():
        for k in KS:
            tg = first_run(c, k, W)
            ts = first_run(shrink, k, W) if shrink is not None else np.full(len(tg), W + 1)
            side = np.where((tg <= W) & (tg <= ts), 1, np.where(ts <= W, -1, 0))
            td = np.where(side == 1, tg, np.where(side == -1, ts, W + 1))
            out[(fam, k)] = (side, td)
    return out, tbg


def main():
    od, outp = sys.argv[1], sys.argv[2]
    block, j0, j1 = (int(x) for x in sys.argv[3:6])
    conf = None
    if len(sys.argv) > 6:
        assert sys.argv[6] == "--confirm" and len(sys.argv) == 8
        raw = Path(sys.argv[7]).read_bytes()
        ana = json.loads(raw)["selection"]
        if not ana.get("chosen"):
            raise SystemExit("analysis chose no candidate: no confirmation")
        conf = dict(chosen=ana["chosen"], cells={tuple(c) for c in ana["confirm_cells"]},
                    analysis_sha256=lib.sha256(raw))
    fams = FAMS if conf is None else tuple(dict.fromkeys(("P1", conf["chosen"].split("k")[0])))
    cells = load(od, block, j0, j1)
    if conf is not None:
        missing = conf["cells"] - set(cells)
        assert not missing, missing
        cells = {k: v for k, v in cells.items() if k in conf["cells"]}
    rows, step0_bad = [], []
    for key in sorted(cells):
        c = cells[key]
        if set(c) != {"disk", "ctrl"}:
            raise SystemExit(f"cell {key} lacks an arm")
        sd, ad, md = c["disk"]
        sc, ac, mc = c["ctrl"]
        W, r = sd["window"], sd["r"]
        assert sc["window"] == W
        G = 2 * int(round(math.pi * r * r))
        Ar = md["ring_cells"]
        Rc = plan.critical_radius(sd["T"], sd["h"])
        Gc = 2 * int(round(math.pi * max(r, Rc) ** 2))
        assert Ar == plan.ring_cells(sd) == mc["ring_cells"]
        dt, dbg = arm_times(sd, ad, False, W, G, Ar, Gc)
        ct, cbg = arm_times(sc, ac, True, W, G, Ar, Gc)
        n = len(dbg)
        assert len(cbg) == n, (key, n, len(cbg))
        # step 0: recomputed P1 k=1 without censoring equals the kernel decision (both arms)
        for arm, t, a in (("disk", dt, ad), ("ctrl", ct, ac)):
            side, td = t[("P1", 1)]
            ks, ke = a["side"], a["exit_sweep"]
            kt = np.where(ke < 0, W + 1, ke)
            nbad = int(((side != ks) | (td != kt)).sum())
            if nbad:
                step0_bad.append(dict(cell=list(key), arm=arm, mismatches=nbad))
        base_side, base_td = dt[("P1", 1)]
        base_val = base_td < dbg
        base_state = state(base_side, base_td, dbg, W)
        # common clock: 90% lower empirical quantile of P1 k=1 valid disk-arm decision times, else W
        t_ref = int(np.quantile(base_td[base_val], 0.9, method="lower")) if base_val.any() else W
        lin, touch, bg, M, wrap = ad["ser_lineage"], ad["ser_touch"], ad["ser_bg"], ad["ser_M"], ad["ser_touch_wrap"]
        dlin = np.diff(lin, axis=1)
        dbgs = -np.diff(bg, axis=1)
        jump = (dlin >= JUMP) & (dbgs >= JUMP)          # index i <-> sweep t = i + 2
        cell = dict(T=key[0], h=key[1], L=key[2], r=r, W=W, G=G, Gc=Gc, R_c=Rc, A_ring=Ar, n=n, t_ref=t_ref, cand={})
        for fam in fams:
            for k in KS:
                side, td = dt[(fam, k)]
                valid = td < dbg
                cens = (~valid) & (dbg <= W) & ((td >= dbg) | (side == 0))
                undec = (side == 0) & (dbg > W)
                grow = valid & (side == 1)
                shr = valid & (side == -1)
                # F on the control arm (P3 uses P1's control values)
                cs, ctd = ct[("P1" if fam == "P3" else fam, k)]
                F2 = int(((cs == 1) & (ctd < cbg)).sum())
                F = int(((cs == 1) & (ctd < np.minimum(cbg, t_ref))).sum())   # F_c: in [1, min(t_bg, t_ref))
                # Rg: growth then touch <= 3 within (td, min(td+H, tbg-1)]; shrink then regrowth (report)
                Rg = Rs = Mj = Mr = B = K = 0
                for j in np.nonzero(grow)[0]:
                    t0, t1 = td[j], min(td[j] + H, dbg[j] - 1)
                    if t1 > t0 and (touch[j, t0:t1] <= 3).any():   # sweeps t0+1..t1 -> indices t0..t1-1
                        Rg += 1
                    if jump[j, :max(td[j] - 1, 0)].any():          # sweeps 2..td -> indices 0..td-2
                        Mj += 1
                    Mr += int(lin[j, td[j] - 1] < touch[j, td[j] - 1])
                    K += int(wrap[j, td[j] - 1])
                for j in np.nonzero(shr)[0]:
                    t0, t1 = td[j], min(td[j] + H, dbg[j] - 1)
                    if t1 > t0 and (touch[j, t0:t1] >= G).any():
                        Rs += 1
                for j in np.nonzero(valid)[0]:
                    B += int(bg[j, td[j] - 1] >= G or M[j, td[j] - 1] <= 0)
                both = valid & base_val
                Dn_v, Dx_v = int(both.sum()), int((side[both] != base_side[both]).sum())   # valid-only (report)
                st = state(side, td, dbg, W)
                Dn, Dx = n, int((st != base_state).sum())                                    # state principle
                ng, ns, nv = int(grow.sum()), int(shr.sum()), int(valid.sum())
                tv = td[valid]
                cell["cand"][f"{fam}k{k}"] = dict(
                    U=int(undec.sum()), C=int(cens.sum()), F=F, F_n=n, F2=F2, D_valid=Dx_v, D_valid_n=Dn_v, Rg=Rg, grow=ng, shrink=ns, Rs=Rs, Mj=Mj, Mr=Mr,
                    B=B, valid=nv, K=K, D=Dx, D_n=Dn, D_ci=cp(Dx, Dn), p_grow=ng / nv if nv else None,
                    td_q10=float(np.quantile(tv, 0.1)) if nv else None, td_med=float(np.median(tv)) if nv else None,
                    td_q90=float(np.quantile(tv, 0.9)) if nv else None)
            # S: state disagreement between k = 1 and 4 of the same family
            s1, s4 = (state(*dt[(fam, k)], dbg, W) for k in KS)
            cell[f"S_state_{fam}"] = int((s1 != s4).sum())               # state principle (report)
            v = (s1 != 9) & (s1 != 0) & (s4 != 9) & (s4 != 0)
            cell[f"S_{fam}"] = [int((s1[v] != s4[v]).sum()), int(v.sum())]  # valid at both k
        rows.append(cell)
    res = dict(code_sha=WANT, criteria="selection criteria of the growth definition (see the module docstring)", parents=[block, j0, j1], step0_mismatch=step0_bad,
               cells=rows)
    if step0_bad:
        res["selection"] = dict(stop="step 0 mismatch: implementation error")
    elif conf is None:
        res["selection"] = select(rows)
    else:
        res["selection"] = dict(confirm(rows, conf["chosen"]), analysis_sha256=conf["analysis_sha256"])
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["selection"], indent=1))


def state(side, td, tbg, W):
    """+1 grow / -1 shrink, 9 censored (t_bg came first), 0 undecided (no decision, no t_bg)."""
    return np.where(td < tbg, side, np.where(tbg <= W, 9, 0))


def frac(x, n):
    return x / n if n else 0.0


NMIN = 59   # smallest n with 0.95**n <= 0.05, i.e. fewest events that can show a 5% rate at 95% even with 0 hits


def safety(r, c, undecidable=None):
    """Rg and S with a denominator below NMIN are not judged; they are appended to `undecidable` (reported)."""
    x, fam = r["cand"][c], c.split("k")[0]
    tag = [r["T"], r["h"], r["L"], r["r"]]
    viol, pend = [], []
    for name, num, den, lim in (("U", x["U"], r["n"], 0.10), ("Rg", x["Rg"], x["grow"], 0.05),
                                ("S", r[f"S_{fam}"][0], r[f"S_{fam}"][1], 0.05)):
        if name != "U" and den < NMIN:
            if undecidable is not None:
                undecidable.append(dict(cell=tag, metric=name, num=num, den=den, per_parent=num / r["n"]))
            continue
        p = frac(num, den)
        if p > lim:
            viol.append(dict(cell=tag, metric=name, value=p))
        elif den and cp(num, den)[1] > lim:
            pend.append(dict(cell=tag, metric=name, value=p, upper=cp(num, den)[1]))
    return viol, pend


def excluded(r, c):
    return frac(r["cand"][c]["C"], r["n"]) > 0.5


def score_of(rows, c, compared=None):
    """Mean over the cells that none of the compared candidates excludes."""
    compared = compared or [c]
    # the Rg term only where the growth count is at least NMIN
    v = [frac(r["cand"][c]["F"], r["cand"][c]["F_n"])
         + (frac(r["cand"][c]["Rg"], r["cand"][c]["grow"]) if r["cand"][c]["grow"] >= NMIN else 0.0) for r in rows
         if not any(excluded(r, x) for x in compared)]
    if not v:
        return float("inf"), float("inf")
    return float(np.mean(v)), float(max(v))


def select(rows):
    cands = [f"{f}k{k}" for f in FAMS for k in KS]
    lim = len(rows) // 4
    sel = dict(excluded_limit=lim, safety={})
    passed = []
    for c in cands:
        ex = [[r["T"], r["h"], r["L"], r["r"]] for r in rows if excluded(r, c)]
        viol, pend, und = [], [], []
        for r in rows:
            if not excluded(r, c):
                v, p = safety(r, c, und)
                viol += v
                pend += p
        ok = not viol and len(ex) <= lim
        sel["safety"][c] = dict(passed=ok, excluded_C=ex, excluded_over_limit=len(ex) > lim, violations=viol, pending=pend,
                                undecidable=und)
        if ok:
            passed.append(c)
    sel["passed"] = passed
    sel["scores_own_cells"] = {c: score_of(rows, c) for c in cands}   # (mean, worst cell) on own cells, report only
    if not passed:
        sel.update(chosen=None, verdict="undecided: no candidate passes safety")
        return sel
    d_ok = {c: all(r["cand"][c]["D_ci"][1] < 0.02 for r in rows) for c in passed}
    sel["d8b_all_below_2pct"] = d_ok
    if "P1k1" in passed and all(d_ok.values()):
        chosen, how = "P1k1", "every passing candidate within 2% of P1k1"
    else:
        compared = sorted(set(passed) | {"P1k1"}, key=cands.index)
        sel["score_cells_excluded"] = sorted({(r["T"], r["h"], r["L"], r["r"]) for r in rows
                                              if any(excluded(r, x) for x in compared)})
        sc = {c: score_of(rows, c, compared)[0] for c in passed}
        sel["scores_common_cells"] = sc
        if not sel["score_cells_excluded"] is None and all(v == float("inf") for v in sc.values()):
            sel.update(chosen=None, verdict="undecided: no common cells for the score")
            return sel
        smin = min(sc.values())
        if "P1k1" in passed and sc["P1k1"] - smin <= 0.005:
            chosen = "P1k1"
        else:
            chosen = min([c for c in passed if sc[c] - smin <= 0.005], key=cands.index)
        how = "mean score among passing candidates"
    sel.update(chosen=chosen, how=how)
    # confirmation cells
    pend = {tuple(p["cell"]) for p in sel["safety"][chosen]["pending"]}
    fam = chosen.split("k")[0]
    tagof = lambda r: (r["T"], r["h"], r["L"], r["r"])
    kept = [r for r in rows if not excluded(r, chosen)]

    def closeness(r):
        x = r["cand"][chosen]
        return max(frac(x["U"], r["n"]) / 0.10,
                   frac(x["Rg"], x["grow"]) / 0.05 if x["grow"] >= NMIN else 0.0,
                   frac(*r[f"S_{fam}"]) / 0.05 if r[f"S_{fam}"][1] >= NMIN else 0.0)
    close = [tagof(r) for r in sorted(kept, key=lambda r: (-closeness(r), tagof(r))) if tagof(r) not in pend][:8]
    crit = {tagof(r) for r in rows if r["R_c"] > r["r"]}
    conf = pend | set(close) | crit
    rest = sorted(tagof(r) for r in kept if tagof(r) not in conf)
    rng = np.random.default_rng(20261211)
    rand = [rest[i] for i in sorted(rng.choice(len(rest), size=min(4, len(rest)), replace=False))] if rest else []
    conf |= set(rand)
    sel.update(confirm_cells=sorted(list(c) for c in conf), confirm_parts=dict(
        pending=sorted(map(list, pend)), closest=[list(c) for c in close], rc_above_r=sorted(map(list, crit)),
        random=[list(c) for c in rand]), numpy=np.__version__,
        verdict="undecided: chosen is not P1k1" if chosen != "P1k1" else "P1k1; run confirmation")
    return sel


def confirm(rows, chosen):
    viol, ex, und = [], [], []
    for r in rows:
        if excluded(r, chosen):
            ex.append([r["T"], r["h"], r["L"], r["r"]])
            continue
        viol += safety(r, chosen, und)[0]
    out = dict(chosen=chosen, cells=len(rows), excluded_C=ex, excluded_over_limit=len(ex) > len(rows) // 4,
               violations=viol, undecidable=und)
    if chosen != "P1k1":
        a, b = score_of(rows, chosen, [chosen, "P1k1"])[0], score_of(rows, "P1k1", [chosen, "P1k1"])[0]
        out.update(score_chosen=a, score_P1k1=b, direction_kept=bool(b - a > 0.005))
    out["passed"] = not viol and not out["excluded_over_limit"] and out.get("direction_kept", True)
    out["verdict"] = "confirmed" if out["passed"] else "undecided: confirmation failed"
    return out


if __name__ == "__main__":
    main()
