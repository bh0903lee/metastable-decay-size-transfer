"""A dev stage-1 natural summary. Reads outputs, writes JSON; changes nothing.

Usage: python research/a_dev/summ_stage1.py QUEUE_OUT_DIR OUT.json   (run from the repository root)
Quantiles are lower empirical quantiles (censored = +inf). Per natural cell (T, h, L, prep) pooled over its blocks: n, censored (tau=-1 at window end), tau quantiles (censored as +inf;
a quantile beyond the reversed fraction is reported as None = not reached), survival at 8*tau_med and the number at risk
there, whether 8*tau_med <= W, and first-detection reach per threshold among monitored parents (j < detect_subset).
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "main"))
import lib  # noqa: E402

WANT = "ebc039fcd09d9757010ad625da8d73a7cc4ab1fb56cfec7fb859604f894eb9e7"


def q(t, p):
    """Empirical p-quantile of reversal times with censored (-1) as +inf; None if not reached."""
    s = np.sort(np.where(t < 0, np.iinfo(np.int64).max, t.astype(np.int64)))
    k = int(np.ceil(p * len(s))) - 1
    v = s[max(k, 0)]
    return None if v == np.iinfo(np.int64).max else int(v)


def main():
    od, outp = sys.argv[1], sys.argv[2]
    cells = defaultdict(list)
    bad = []
    for f in sorted(glob.glob(od + "/*.npz")):
        if f.endswith(".diag.npz"):
            continue
        m = lib.load_npz(f)[1]
        s = m["spec"]
        if m["code"]["code_sha"] != WANT or s["role"] != "dev":
            bad.append(f)
            continue
        if s["kind"] != "natural":
            continue
        a = lib.load_all(f)[0]
        key = (s["T"], s["h"], s["L"], s["prep"], s["n_eq"])
        sub = s["detect_subset"]
        assert s["j0"] == 0 and s.get("n_blocks", 1) == 1, f   # rows [:detect_subset] are the monitored parents
        cells[key].append(dict(block=s["block"], W=s["window"], tau=a["tau"], ds=a["detect_sweep"][:sub],
                               sizes=s["detect_sizes"], j0=s["j0"]))
    rows = []
    for key, bl in sorted(cells.items()):
        Ws = {b["W"] for b in bl}
        assert len(Ws) == 1, (key, Ws)   # blocks of other windows need censoring per block (Kaplan-Meier), not pooling
        W = max(Ws)
        tau = np.concatenate([b["tau"] for b in bl])
        n, cen = len(tau), int((tau < 0).sum())
        med = q(tau, 0.5)
        r = dict(T=key[0], h=key[1], L=key[2], prep=key[3], n_eq=key[4], blocks=sorted(b["block"] for b in bl),
                 windows=sorted(Ws), n=n, censored=cen, censored_frac=cen / n,
                 tau_q10=q(tau, 0.1), tau_q25=q(tau, 0.25), tau_med=med, tau_q75=q(tau, 0.75), tau_q90=q(tau, 0.9),
                 tau_q99=q(tau, 0.99), tau_max=int(tau.max()) if (tau > 0).any() else None)
        if med is not None:
            t8 = 8 * med
            r["8med_in_window"] = t8 <= W
            alive = int(((tau < 0) | (tau > t8)).sum())
            r["surv_8med"] = alive / n
            r["at_risk_8med"] = alive
        ds = np.concatenate([b["ds"] for b in bl])            # monitored parents x thresholds
        r["monitored"] = int(ds.shape[0])
        r["detect_reach"] = {str(z): int((ds[:, i] >= 1).sum()) for i, z in enumerate(bl[0]["sizes"])}
        r["detect_codes"] = {str(c): int((ds == c).sum()) for c in np.unique(ds[ds < 1])}
        rows.append(r)
    Path(outp).write_text(json.dumps(dict(code_sha=WANT, foreign_or_nondev=bad, cells=rows), indent=1))
    print(f"{len(rows)} natural cells, foreign/non-dev outputs {len(bad)}")
    print("T    |h|   L   n     cen  q10   med   q90   q99   max    W      8med_in  S(8med)  at_risk  det8/16/32/64 (of mon)")
    for r in rows:
        d = r["detect_reach"]
        print(f"{r['T']:<4} {-r['h']:<5} {r['L']:<3} {r['n']:<5} {r['censored']:<4} {r['tau_q10']!s:<5} {r['tau_med']!s:<5} "
              f"{r['tau_q90']!s:<5} {r['tau_q99']!s:<5} {r['tau_max']!s:<6} {r['windows']!s:<6} {r.get('8med_in_window')!s:<7} "
              f"{r.get('surv_8med', float('nan')):<8.4f} {r.get('at_risk_8med')!s:<8} "
              f"{'/'.join(str(d[k]) for k in sorted(d, key=int))} ({r['monitored']}) codes {r['detect_codes']}")


if __name__ == "__main__":
    main()
