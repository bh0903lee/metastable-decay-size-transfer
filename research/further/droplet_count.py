"""Number of droplets in the stored configurations of the example runs (run/snap_ising_<T>_<h>_<L>.npz; 256 runs per case).

A site is dense when more than half of the F x F sites around it are down (periodic). A droplet is a connected region (four neighbours,
periodic) of dense sites with an area of at least that of the critical disc, pi r0^2, with r0 = sigma/(2 m_s |h|) as in the NG model.
Counted in the first recorded sweep with at least a fraction f of the spins down, f = 0.03 to 0.25. F = 5 and 7 and the areas
0.5, 1 and 2 times pi r0^2 are compared. Output: out/droplets.json (released as droplet_counts.json). Usage: python -B droplet_count.py
"""
import hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.ndimage import label, uniform_filter
H = Path(__file__).resolve().parent
RUN = H / "run"


def r0(T, h):
    s = 2 + T * math.log(math.tanh(1 / T))
    m = (1 - math.sinh(2 / T) ** -4) ** .125
    return s / (2 * m * h)


def areas(x, F):
    """Areas of the connected dense regions of one configuration of spins +-1, with periodic boundaries."""
    n = np.rint(uniform_filter((x < 0).astype(float), F, mode="wrap") * F * F)
    lab, k = label(2 * n > F * F)
    root = list(range(k + 1))
    def find(a):
        while root[a] != a: a = root[a]
        return a
    for p, q in ((lab[0], lab[-1]), (lab[:, 0], lab[:, -1])):
        for i, j in zip(p, q):
            if i and j: root[find(int(i))] = find(int(j))
    c = np.bincount(np.array([find(a) for a in range(k + 1)])[lab].ravel(), minlength=k + 1)
    c[0] = 0
    return c[c > 0]


def test():
    x = np.ones((40, 40), int); x[:6, :6] = -1; x[-6:, :6] = -1; x[20:30, 20:30] = -1          # the first two touch across the boundary
    a = sorted(areas(x, 1)); assert a == [72, 100], a
    x = np.ones((40, 40), int); x[:5, :5] = -1; x[-5:, -5:] = -1; assert sorted(areas(x, 1)) == [25, 25]   # corners alone do not join
    x[:5, -5:] = -1; assert sorted(areas(x, 1)) == [75]
    x = np.ones((40, 40), int); x[3, 3] = -1; assert len(areas(x, 5)) == 0


if __name__ == "__main__":
    test()
    out = []
    for f in sorted(RUN.glob("snap_ising_*.npz")):
        _, _, T, h, L = f.stem.split("_"); T, h, L = float(T), float(h), int(L)
        z = np.load(f); x, fr, at, tau = z["x"], z["fractions"], z["at"], z["tau"]
        assert x.shape[1:] == (len(fr), L, L)
        A = math.pi * r0(T, h) ** 2
        for i, q in enumerate(fr):
            if q > .25: continue
            ok = [j for j in range(len(tau)) if at[j, i] > 0]                       # recorded
            assert all((x[j, i] < 0).mean() >= q for j in ok)
            for F in (5, 7):
                n = {a: np.array([(areas(x[j, i], F) >= a * A).sum() for j in ok]) for a in (.5, 1, 2)}
                out.append(dict(T=T, h=h, L=L, fraction=float(q), F=F, r0=r0(T, h), runs=len(ok),
                                count={str(a): dict(none=int((v == 0).sum()), one=int((v == 1).sum()), more=int((v > 1).sum()), mean=float(v.mean())) for a, v in n.items()}))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (H / "out/droplets.json").write_text(json.dumps(dict(rows=out, stamp=dict(script=sha(__file__), files={f.name: sha(f) for f in sorted(RUN.glob("snap_ising_*.npz"))})), indent=1) + "\n")
    for r in out:
        if r["F"] == 5 and r["fraction"] in (.05, .1, .15, .25): print(r["T"], r["h"], r["L"], r["fraction"], r["runs"], {a: (c["none"], c["one"], c["more"], round(c["mean"], 2)) for a, c in r["count"].items()})
