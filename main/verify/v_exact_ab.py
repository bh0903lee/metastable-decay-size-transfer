"""Run: CUDA_VISIBLE_DEVICES=GPU-... python main/verify/v_exact_ab.py OUTDIR"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import exact4  # noqa: E402
import lib  # noqa: E402
import runner  # noqa: E402

ALPHA = 1e-3          # family-wise level per condition, split by Bonferroni over all tests below
SUFFIX = ""
CONDS = [(1.8, -0.36, 0), (2.0, -0.14, 0), (1.6, -0.5, 0), (1.8, -0.36, 3)]     # (T, h, n_eq of eq_plus)
W, T_OBS, FUT = 36, 4, 32


def cp(x, n, a):
    lo = beta.ppf(a / 2, x, n - x + 1) if x > 0 else 0.0
    hi = beta.ppf(1 - a / 2, x + 1, n - x) if x < n else 1.0
    return float(lo), float(hi)


def codes_blocks(b):      # [n, 2, 2] -> base-5 code, order (by, bx)
    return (b.reshape(len(b), 4).astype(np.int64) * np.array([125, 25, 5, 1])).sum(1)


def codes_sensor(s):      # [n, 2, 2, 2] channel, by, bx
    d = ((s.reshape(len(s), 8).astype(np.int64) + 4) // 2)
    return (d * 5 ** np.arange(7, -1, -1)).sum(1)


def main(outdir):
    report = []
    ok_all = True
    for T, h, n_eq in CONDS:
        spec = dict(exp="A", kind="natural", role="verify", T=T, h=h, L=4, block=0, n_blocks=256, j0=0, j1=2048,
                    window=W, m_stride=1, block_times=[2, 4], sensor_times=[4], micro_times=[4], micro_subset=4096,
                    tag="exact4" + SUFFIX, prep="eq_plus" if n_eq else "aligned", n_eq=n_eq,
                    detect_sizes=[8, 16], detect_stride=1, detect_subset=2048)   # detection on, law unchanged
        path, = runner.execute(spec, outdir, Path(outdir) / "ckpt")
        arr, meta = lib.load_all(path)
        tau = arr["tau"]
        n = len(tau)
        ex = exact4.ab_exact(T, h, W, t_frames=(2,), t_obs=T_OBS, future=FUT, n_eq=n_eq)
        tests = []
        # (1) survival curve: DKW band and pointwise binomial
        S_mc = np.array([np.mean((tau < 0) | (tau > t)) for t in range(W + 1)])
        dkw = math.sqrt(math.log(2 / (ALPHA / 10)) / (2 * n))
        tests.append(("survival_sup", float(np.abs(S_mc - ex["S"]).max()), dkw))
        # (2) mean M at every sweep among parents alive at the start of that sweep (records include the hitting sweep).
        # The threshold is the two-sided Bonferroni normal quantile for the W sweeps tested at level ALPHA/10, so the
        # family level of this test is the one declared, not a round number. Sweeps whose record is a
        # sentinel are excluded, so the mask itself is checked against tau first.
        live = exact4.MAG > 0
        d = exact4.initial(T, h, n_eq)
        ops = ex["ops"]
        worst_z, z_bound, mask_ok, tested = 0.0, float(norm.isf(ALPHA / 10 / (2 * W))), True, 0
        for t in range(1, W + 1):
            exact4._forward(d, ops)
            mean_ex = (d @ exact4.MAG) / d.sum()
            var_ex = (d @ exact4.MAG**2) / d.sum() - mean_ex**2
            rec = arr["M"][:, t - 1]
            sel = rec != 2**31 - 1
            # a record exists exactly for the parents that had not reversed before this sweep
            mask_ok = mask_ok and bool(np.array_equal(sel, (tau < 0) | (tau >= t)))
            if sel.sum() > 100:
                tested += 1
                z = (rec[sel].mean() - mean_ex) / math.sqrt(var_ex / sel.sum())
                worst_z = max(worst_z, abs(z))
            d[~live] = 0
        tests.append(("M_record_maxabs_z", worst_z, z_bound))
        tests.append(("M_record_mask_matches_tau", 0.0 if mask_ok else 1.0, 0.5))
        # (3) survivors at t_obs: block code, sensor code and history cells
        alive = (tau < 0) | (tau > T_OBS)
        ev = alive & (tau > 0) & (tau <= T_OBS + FUT)
        bc4 = codes_blocks(arr["blocks"][alive, 1])
        bc2 = codes_blocks(arr["blocks"][alive, 0])
        sc4 = codes_sensor(arr["sensor"][alive, 0])
        evs = ev[alive]
        n_alive = int(alive.sum())
        tests.append(("alive_at_obs", n_alive, float(ex["S"][T_OBS])))
        q = ex["q_survive"]
        cells = []
        for name, codes_ex, codes_mc in (("block4", exact4.block_code(), bc4), ("sensor4", exact4.sensor_code(), sc4)):
            tab = exact4.cell_table(ex["at_obs"], q, codes_ex)
            top = sorted(tab.items(), key=lambda kv: -kv[1][0])[:6]
            for c, (mass, risk) in top:
                cells.append((name, c, mass / ex["S"][T_OBS], risk, int((codes_mc == c).sum()),
                              int(((codes_mc == c) & evs).sum())))
            # chi-square over cells with expected count >= 20, remainder pooled
            exp_cnt = {c: m / ex["S"][T_OBS] * n_alive for c, (m, _) in tab.items()}
            big = [c for c, e in exp_cnt.items() if e >= 20]
            obs = [int((codes_mc == c).sum()) for c in big]
            e = [exp_cnt[c] for c in big]
            obs.append(n_alive - sum(obs))
            e.append(n_alive - sum(e))
            stat = float(sum((o - x) ** 2 / x for o, x in zip(obs, e) if x > 0))
            tests.append((f"chi2_{name}", stat, float(chi2.ppf(1 - ALPHA / 10, len(obs) - 1))))
        # history: split exact by code at t=2, propagate to t_obs
        fr = ex["frames"][2]
        code_ex = exact4.block_code()
        for c2 in sorted(set(code_ex[fr > 0]), key=lambda c: -fr[code_ex == c].sum())[:3]:
            d2 = np.where(code_ex == c2, fr, 0.0)
            d4 = exact4.propagate(d2, ops, T_OBS - 2)
            tab = exact4.cell_table(d4, q, code_ex)
            for c4, (mass, risk) in sorted(tab.items(), key=lambda kv: -kv[1][0])[:3]:
                sel = (bc2 == c2) & (bc4 == c4)
                cells.append(("hist2_4", f"{c2}->{c4}", mass / ex["S"][T_OBS], risk, int(sel.sum()),
                              int((sel & evs).sum())))
        a = ALPHA / 2 / (2 * len(cells))
        cell_ok = True
        rows = []
        for name, c, m, risk, cnt, evn in cells:
            mlo, mhi = cp(cnt, n_alive, a)
            rlo, rhi = cp(evn, cnt, a) if cnt else (0.0, 1.0)
            good = mlo <= m <= mhi and rlo <= risk <= rhi
            cell_ok &= good
            rows.append(dict(obs=name, code=str(c), mass_exact=m, mass_ci=[mlo, mhi], risk_exact=risk,
                             risk_mc=evn / cnt if cnt else None, risk_ci=[rlo, rhi], count=cnt, ok=bool(good)))
        # (4) micro snapshot vs block record consistency
        mic = arr["micro"][:, 0]
        bits = np.unpackbits(mic, axis=1)[:, :16].astype(np.int64)
        spins = 2 * bits - 1
        rec_alive = alive[:len(mic)]
        neg = ((1 - spins) // 2).reshape(-1, 2, 2, 2, 2).sum(axis=(2, 4)).reshape(-1, 4)
        micro_ok = bool(np.array_equal(neg[rec_alive], arr["blocks"][:len(mic)][rec_alive, 1].reshape(-1, 4)))
        res_tests = []
        for name, val, bound in tests:
            if name == "alive_at_obs":
                lo, hi = cp(val, n, ALPHA / 10)
                good = lo <= bound <= hi
            else:
                good = val <= bound
            ok_all &= bool(good)
            res_tests.append(dict(test=name, value=val, bound=bound, ok=bool(good)))
        # (5) parents that reversed at or before a record time carry sentinels only (survivors are recorded only)
        gone = lambda t: (tau > 0) & (tau <= t)
        sentinel_ok = bool(np.all(arr["blocks"][gone(2), 0] == 255) and np.all(arr["blocks"][gone(4), 1] == 255)
                           and np.all(arr["sensor"][gone(4), 0] == 127)
                           and np.all(arr["micro"][:len(mic)][gone(4)[:len(mic)], 0] == 0)
                           and np.all(arr["blocks"][~gone(4), 1] != 255) and gone(2).sum() > 0)
        ok_all &= cell_ok and micro_ok and sentinel_ok
        report.append(dict(T=T, h=h, n_eq=n_eq, parents=n, task=str(path), tests=res_tests, cells=rows,
                           m_record_sweeps_tested=tested, m_record_sweeps=W, m_record_z_bound=z_bound,
                           micro_block_consistent=micro_ok, sentinel_ok=sentinel_ok))
    # CPU heat-bath kernel at L=4: survival (aligned and eq_plus) and slab mean M(t) without absorption
    from concurrent.futures import ThreadPoolExecutor
    cpu_rows = []
    for T, h, n_eq in ((1.8, -0.36, 0), (1.8, -0.36, 6), (2.0, -0.14, 3)):
        base = dict(exp="A", kind="ab_ref", role="verify", T=T, h=h, L=4, window=W, tag="exact4_cpu" + SUFFIX,
                    prep="eq_plus" if n_eq else "aligned", n_eq=n_eq, j0=0, j1=2048)
        specs = [dict(base, block=b) for b in range(200)]
        with ThreadPoolExecutor(40) as pool:
            tau = np.concatenate([lib.load_all(p[0])[0]["tau"] for p in
                                  pool.map(lambda s: runner.execute(s, Path(outdir) / "cpu", None), specs)])
        ex = exact4.ab_exact(T, h, W, n_eq=n_eq)
        S_mc = np.array([np.mean((tau < 0) | (tau > t)) for t in range(W + 1)])
        dkw = math.sqrt(math.log(2 / (ALPHA / 10)) / (2 * len(tau)))
        sup = float(np.abs(S_mc - ex["S"]).max())
        ok_all &= bool(sup <= dkw)
        cpu_rows.append(dict(kind="ab_ref", T=T, h=h, n_eq=n_eq, parents=len(tau), sup=sup, bound=dkw, ok=bool(sup <= dkw)))
    for T, h in ((1.8, -0.36), (2.0, -0.14)):
        specs = [dict(exp="A", kind="slab", role="verify", T=T, h=h, L=4, window=20, tag="exact4_cpu" + SUFFIX, block=b,
                      j0=0, j1=2048) for b in range(100)]
        with ThreadPoolExecutor(40) as pool:
            M = np.concatenate([lib.load_all(p[0])[0]["M"] for p in
                                pool.map(lambda s: runner.execute(s, Path(outdir) / "cpu", None), specs)]).astype(float)
        exm = exact4.mean_M_free(T, h, 20)
        z = np.abs(M.mean(0)[1:] - exm[1:]) / (M.std(0, ddof=1)[1:] / math.sqrt(len(M)))
        zc = float(__import__("scipy.stats", fromlist=["norm"]).norm.ppf(1 - ALPHA / (2 * 20)))
        good = bool(z.max() < zc and M[:, 0].min() == 0 and M[:, 0].max() == 0)
        ok_all &= good
        cpu_rows.append(dict(kind="slab", T=T, h=h, parents=len(M), max_abs_z=float(z.max()), zcrit=zc, ok=good))
    out = dict(check="exact_ab_L4", ok=bool(ok_all), conditions=report, cpu=cpu_rows)
    out["stamp"] = lib.verify_stamp(__file__)
    lib.publish(Path(outdir) / "v_exact_ab.json", lib.encode(out), overwrite=True)
    print(json.dumps(dict(ok=out["ok"], cpu=cpu_rows, summary=[[c["T"], c["h"], c["n_eq"], [t["ok"] for t in c["tests"]],
                                                    all(r["ok"] for r in c["cells"]), c["micro_block_consistent"]]
                                                   for c in report]), indent=None))
    return 0 if ok_all else 1


if __name__ == "__main__":
    SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""      # a new suffix = independent streams (replication)
    sys.exit(main(sys.argv[1]))
