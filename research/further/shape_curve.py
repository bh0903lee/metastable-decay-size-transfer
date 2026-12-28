"""Shape ratio R = (Q50 - Q10)/(Q90 - Q50) of the reversal time of the ideal NG process (r0 = 0, no delay, no window) against x = L/L_x.

The realizations are those of scripts/ng_scaling_curve.py (function one, imported unchanged) with other random streams and more of them.
R does not change when a constant is added to all times or when they are multiplied by one, so a delay and the unit of time drop out.
Output: shape_curve.json next to this file (x, R, bootstrap standard error, mean). Usage: python -B shape_curve.py <processes>
"""
import hashlib, json, math, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
SC = H.parents[1] / "scripts"
sys.path.insert(0, str(SC))
from ng_scaling_curve import one  # noqa: E402

SEED, B = 20261227, 80
XS = [float(x) for x in np.geomspace(0.08, 20, 57)]
PER = 1000


def job(a):
    k, b, n = a
    rng = np.random.default_rng([SEED, k, b])
    return k, np.array([one(XS[k], rng) for _ in range(n)])


def ratio(v):
    q = np.quantile(v, [.1, .5, .9])
    return float((q[1] - q[0]) / (q[2] - q[1]))


if __name__ == "__main__":
    n = [100000 if x < 4 else 40000 for x in XS]
    jobs = [(k, b, PER) for k in range(len(XS)) for b in range(n[k] // PER)]
    got = {k: [] for k in range(len(XS))}
    with Pool(int(sys.argv[1])) as p:
        for k, v in p.imap(job, jobs[::-1], chunksize=4):          # imap keeps the order of the jobs, so the concatenation is reproducible
            got[k].append(v)
    rng, out = np.random.default_rng([SEED, 9999]), []
    for k, x in enumerate(XS):
        v = np.concatenate(got[k])
        se = np.std([ratio(rng.choice(v, v.size)) for _ in range(B)], ddof=1)
        out.append(dict(x=x, R=ratio(v), se=float(se), mean=float(v.mean()), mean_se=float(v.std(ddof=1) / math.sqrt(v.size)), n=int(v.size)))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (H / "shape_curve.json").write_text(json.dumps(dict(seed=SEED, shifted_exponential=math.log(1.8) / math.log(5), points=out,
        stamp={"script": sha(__file__), "ng_scaling_curve.py": sha(SC / "ng_scaling_curve.py")}), indent=1) + "\n")
    print("written")
