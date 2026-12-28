"""The same natural spec runs twice, differing only in detect_stride. Detection reads the configuration and never the
random stream and is not in the stream key, so the trajectories are the same and the first-detection records can be
paired parent by parent.

Cells: T=2.0 |h|=0.36 L=24 and 64, T=1.8 |h|=0.14 L=24 (dev-allowed grid cells, not holdout). All 2048 parents of a
block are watched (detect_subset=2048) so the denominators are as large as one block allows.

Identity checks (a violation is an implementation defect): tau equal; -2 positions equal; d2 >= d1 when both are
reached; no parent reached by stride 2 only; d1 at a stride-2 check sweep (d1 % 2 == 0) implies d2 == d1; d2 == d1
implies equal detect_size and detect_wrap.
Criteria per cell and threshold (one-sided 95% Clopper-Pearson upper bound; any bound above its limit -> stride 1):
  (1) missed: among parents stride 1 reached, the share stride 2 did not reach        <= 1%
  (2) same-check pairs: among parents with both adjacent thresholds reached in both settings, the net increase (b
      - c)/n of pairs on one check sweep (b: stride 2 only, c: stride 1 only; c can happen when the cluster shrinks
      between checks). Upper bound by a Bonferroni product of two 97.5% Clopper-Pearson bounds: U_d * (2*U_pi - 1),
      U_d = CP_upper(b+c, n), U_pi = CP_upper(b, b+c);
      when 2*U_pi - 1 < 0 the discordant share takes its lower bound; b+c = 0 gives CP_upper(0, n)   <= 2%p
  (3) delay: among parents both reached, the share with d2 - d1 > 1                   <= 1%
  (4) winding mismatch: among parents both reached, the share with different detect_wrap <= 1%
A denominator below 300 is 'undecidable' (not counted as a pass). Upper bound above the limit with the point
estimate at or below it -> one more independent block, once; the rerun adds it to every cell (uniform and
conservative) and the criteria are computed on the blocks of each cell pooled (run again with BLOCKS 0 1, at most
two blocks); still open -> stride 1.

Run: CUDA_VISIBLE_DEVICES=GPU-... python main/verify/v_stride.py OUTDIR [BLOCK ...]   (default block 0)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402
import runner  # noqa: E402

CELLS = [(2.0, -0.36, 24, 4000), (2.0, -0.36, 64, 4000), (1.8, -0.14, 24, 40000)]   # T, h, L, window
SIZES = [8, 16, 32, 64]
LIMITS = {"missed": 0.01, "same_check": 0.02, "delay": 0.01, "wrap": 0.01}
MIN_N = 300


def cp_upper(x, n, conf=0.95):
    return 1.0 if x >= n else float(beta.ppf(conf, x + 1, n - x))


def cp_lower(x, n, conf=0.95):
    return 0.0 if x <= 0 else float(beta.ppf(1 - conf, x, n - x + 1))


def spec(T, h, L, W, block, stride):
    return dict(exp="A", kind="natural", role="verify", T=T, h=h, L=L, block=block, n_blocks=1, j0=0, j1=2048,
                window=W, m_stride=W, detect_sizes=SIZES, detect_stride=stride, detect_subset=2048, tag="stride")


def run(sp, od):
    out, = runner.execute(sp, od, od / "ckpt")
    return lib.load_all(out)[0]


def metric(x, n, limit):
    if n < MIN_N:
        return dict(x=int(x), n=int(n), verdict="undecidable")
    up, pt = cp_upper(x, n), x / n
    verdict = "pass" if up <= limit else ("more_block" if pt <= limit else "fail")
    return dict(x=int(x), n=int(n), point=pt, upper=up, limit=limit, verdict=verdict)


def net_metric(b, c, n, limit):
    if n < MIN_N:
        return dict(b=int(b), c=int(c), n=int(n), verdict="undecidable")
    nd = b + c
    pt = (b - c) / n
    if nd == 0:
        up = cp_upper(0, n, 0.975)
    else:
        f = 2 * cp_upper(b, nd, 0.975) - 1
        up = (cp_upper(nd, n, 0.975) if f >= 0 else cp_lower(nd, n, 0.975)) * f
    verdict = "pass" if up <= limit else ("more_block" if pt <= limit else "fail")
    return dict(b=int(b), c=int(c), n=int(n), point=pt, upper=up, limit=limit, verdict=verdict)


def quantiles_watched(d, watched, reached, qs):
    """Quantiles of the first-detection time with all watched parents as denominator (not reached = beyond every
    time): a quantile above the reached share is 'unreached'."""
    n = int(watched.sum())
    t = np.sort(d[reached])
    out = []
    for q in qs:
        i = int(np.ceil(q * n)) - 1
        out.append(float(t[max(i, 0)]) if n and i < t.size else "unreached")
    return out


def compare(a, b):
    """a: stride 1, b: stride 2 arrays of one block. Returns identity checks, criteria and report quantities."""
    d1, d2 = a["detect_sweep"], b["detect_sweep"]
    tau = a["tau"]
    r1, r2 = d1 >= 0, d2 >= 0
    both = r1 & r2
    ident = dict(
        tau_equal=bool(np.array_equal(a["tau"], b["tau"])),
        unwatched_equal=bool(np.array_equal(d1 == -2, d2 == -2)),
        no_stride2_only=bool(not (r2 & ~r1).any()),
        d2_ge_d1=bool((d2[both] >= d1[both]).all()),
        d2_even=bool((d2[r2] % 2 == 0).all()),
        size_at_least_threshold=bool(all((x["detect_size"][:, k][x["detect_sweep"][:, k] >= 0] >= sz).all()
                                         for x in (a, b) for k, sz in enumerate(SIZES))),
        even_d1_equal=bool((d2[r1 & (d1 % 2 == 0)] == d1[r1 & (d1 % 2 == 0)]).all()),
        equal_time_same_record=bool(all(np.array_equal(a[k][both & (d1 == d2)], b[k][both & (d1 == d2)])
                                        for k in ("detect_size", "detect_wrap"))))
    crit, report = {}, {}
    for k, s in enumerate(SIZES):
        c = {}
        c["missed"] = metric((r1[:, k] & ~r2[:, k]).sum(), r1[:, k].sum(), LIMITS["missed"])
        c["missed"]["share_of_watched"] = float((r1[:, k] & ~r2[:, k]).sum() / max((d1[:, k] != -2).sum(), 1))
        bk = both[:, k]
        c["delay"] = metric(((d2[:, k] - d1[:, k]) > 1)[bk].sum(), bk.sum(), LIMITS["delay"])
        c["wrap"] = metric((a["detect_wrap"][:, k] != b["detect_wrap"][:, k])[bk].sum(), bk.sum(), LIMITS["wrap"])
        w1 = r1[:, k] & (a["detect_wrap"][:, k] == 1)
        c["wrap_events_stride1"] = int(w1.sum())
        c["wrap_events_missed_by_stride2"] = int((w1 & ~r2[:, k]).sum())
        if k + 1 < len(SIZES):
            pair = both[:, k] & both[:, k + 1]
            inc = (d2[:, k] == d2[:, k + 1]) & (d1[:, k] != d1[:, k + 1])
            dec = (d1[:, k] == d1[:, k + 1]) & (d2[:, k] != d2[:, k + 1])
            c["same_check"] = net_metric(inc[pair].sum(), dec[pair].sum(), pair.sum(), LIMITS["same_check"])
            watched_k = d1[:, k] != -2
            c["same_check"]["excluded_watched"] = int((watched_k & ~pair).sum())
            c["same_check"]["excluded_by_reason"] = dict(
                stride1_missing_a_threshold=int((watched_k & ~(r1[:, k] & r1[:, k + 1])).sum()),
                stride2_missing_a_threshold_only=int((watched_k & r1[:, k] & r1[:, k + 1]
                                                      & ~(r2[:, k] & r2[:, k + 1])).sum()))
        crit[str(s)] = c
        rep = {}
        for name, d, r in (("stride1", d1, r1), ("stride2", d2, r2)):
            watched = d[:, k] != -2
            rep[name] = dict(watched=int(watched.sum()), reached=int(r[:, k].sum()),
                             not_before_reversal=int((watched & (d[:, k] == -1) & (tau >= 0)).sum()),
                             window_end_unreversed=int((watched & (d[:, k] == -1) & (tau < 0)).sum()),
                             at_reversal_sweep=int((r[:, k] & (d[:, k] == tau)).sum()),
                             at_reversal_share_of_reached=float((r[:, k] & (d[:, k] == tau)).sum()
                                                                / max(r[:, k].sum(), 1)),
                             quartiles=quantiles_watched(d[:, k], watched, r[:, k], (0.25, 0.5, 0.75)))
        if k + 1 < len(SIZES):
            base = r1[:, k]                   # parents that reached k; not reaching k+1 = lag beyond every value
            lag = (d1[:, k + 1] - d1[:, k])
            rep["stride1_lag_to_next_quantiles"] = quantiles_watched(lag, base, base & r1[:, k + 1],
                                                                     (0.1, 0.25, 0.5, 0.75, 0.9))
        report[str(s)] = rep
    return ident, crit, report


def main(outdir, blocks):
    if not 1 <= len(blocks) <= 2 or len(set(blocks)) != len(blocks):
        raise SystemExit("one block, or two distinct blocks after a 'more_block' verdict")
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=True)
    res = dict(host=lib.host_info(), gpu=lib.gpu_identity(), cells=[])
    keys = ("detect_sweep", "detect_size", "detect_wrap", "tau")
    for T, h, L, W in CELLS:
        runs = [(run(spec(T, h, L, W, bl, 1), od / "s1"), run(spec(T, h, L, W, bl, 2), od / "s2")) for bl in blocks]
        a = {k: np.concatenate([x[k] for x, _ in runs]) for k in keys}     # the blocks of a cell pooled
        b = {k: np.concatenate([y[k] for _, y in runs]) for k in keys}
        ident, crit, report = compare(a, b)
        cell = dict(T=T, h=h, L=L, window=W, blocks=list(blocks), identity=ident, criteria=crit, report=report,
                    unreversed=int((a["tau"] < 0).sum()))
        res["cells"].append(cell)
        print(json.dumps(dict(T=T, h=h, L=L, blocks=list(blocks), identity=ident,
                              verdicts={s: {m: v["verdict"] for m, v in c.items() if isinstance(v, dict)}
                                        for s, c in crit.items()})))
    verdicts = [v["verdict"] for c in res["cells"] for cs in c["criteria"].values() for v in cs.values()
                if isinstance(v, dict)]
    res["identity_ok"] = all(all(c["identity"].values()) for c in res["cells"])
    res["any_fail"] = any(v == "fail" for v in verdicts)
    res["any_undecidable"] = any(v == "undecidable" for v in verdicts)
    res["needs_more_block"] = not res["any_fail"] and any(v == "more_block" for v in verdicts) and len(blocks) == 1
    res["stride2_allowed"] = res["identity_ok"] and all(v == "pass" for v in verdicts)
    res["verdict"] = ("identity_fail" if not res["identity_ok"] else "stride2" if res["stride2_allowed"] else "more_block" if res["needs_more_block"]
                      else "undecided_ask" if not res["any_fail"] and res["any_undecidable"] else "stride1")
    res["ok"] = bool(res["identity_ok"])          # the run is valid; the stride verdict is the content
    res["stamp"] = lib.verify_stamp(__file__)
    lib.publish(od / "v_stride.json", lib.encode(res), overwrite=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [0]))
