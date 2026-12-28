"""Tests of precheck.py on made-up data, CPU or the one visible GPU. Usage (repository root, python): test_precheck.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learned as M                                             # noqa: E402
import precheck as P                                            # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng, bad = np.random.default_rng(3), []
torch.manual_seed(2)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        bad.append(name)


def flood(f):
    """Largest periodic cluster by walking, one field."""
    on, B, best = {tuple(q) for q in np.argwhere(f >= P.BIG)}, len(f), 0
    while on:
        todo, k = [on.pop()], 0
        while todo:
            y, x = todo.pop()
            k += 1
            for q in (((y + 1) % B, x), ((y - 1) % B, x), (y, (x + 1) % B), (y, (x - 1) % B)):
                if q in on:
                    on.remove(q)
                    todo.append(q)
        best = max(best, k)
    return best


f = np.concatenate([rng.choice(5, (60, 12, 12), p=[1 - q, 0, 0, q / 2, q / 2]) for q in (0.2, 0.5, 0.6, 0.7)] + [np.zeros((1, 12, 12), int), np.full((1, 12, 12), 4)])
got = P.largest(f)
check("largest cluster as by walking", got.tolist() == [flood(q) for q in f] and got[-2:].tolist() == [0, 144], f"up to {got[:-1].max()}")

t = rng.geometric(0.02, 400000)
W = 120
v = P.late(np.minimum(t, W + 1), W, 10)
check("rate after the median, with a window", abs(v * 10 / 0.02 - 1) < 0.02, f"{v * 10:.4f}")

# a right model: recorded and extra draw have the same law whatever the number of draws of the mean; a wrong one is seen
n, B = 3000, 12
who = np.repeat(np.arange(n // 6), 6)
noise = lambda k: rng.normal(size=(k, n, B, B))
smooth = lambda x: x + 0.5 * np.roll(x, 1, -1)                  # neighbours in one direction are correlated
d = smooth(noise(5))
mean = d[:4].mean(0)
A, E = P.stats(smooth(noise(1))[0] - mean), P.stats(d[4] - mean)
r = {q: P.compare(A[q], E[q], who, rng) for q in A}
check("the same law: all intervals near 0", all(x["interval95"][0] - 0.01 < 0 < x["interval95"][1] + 0.01 for x in r.values()), str({q: round(x["difference"], 4) for q, x in r.items()}))
check("values by hand", abs(r["own"]["model"] - 1.25 * 1.25) < 0.02 and abs(r["side"]["model"] - 0.25 * 1.25) < 0.01 and abs(r["diagonal"]["model"]) < 0.01
      and abs(r["total"]["model"] - 2.25 * 1.25) < 0.15)
A = P.stats(noise(1)[0] * 1.25 ** 0.5 - mean)
r = {q: P.compare(A[q], E[q], who, rng) for q in A}
check("lost correlation is seen in side and total, not in own", r["side"]["interval95"][1] < 0 and r["total"]["interval95"][1] < 0 and abs(r["own"]["difference"]) < 0.02)
x = rng.normal(size=n // 6)[who]                                # equal values inside a parent: the interval must be wide
z = P.compare(x, np.zeros(n), who, rng)
check("whole parents are drawn again", 0.7 < (z["interval95"][1] - z["interval95"][0]) / (2 * 1.96 / (n // 6) ** 0.5) < 1.3)

a, b = rng.poisson(5, n), rng.poisson(5, n)
q = P.tail(a, b, who, rng)
check("quantiles as of numpy, interval holds 0", all(q[k]["recorded"] == np.quantile(a, float(k), method="inverted_cdf") and q[k]["model"] == np.quantile(b, float(k), method="inverted_cdf")
      for k in q) and all(x["interval95"][0] <= 0 <= x["interval95"][1] for x in q.values()), str(q["0.99"]))
check("a longer tail is seen", P.tail(a + 4 * (rng.random(n) < 0.1), b, who, rng)["0.99"]["interval95"][0] > 0)

hist = torch.randint(0, 5, (6, 4, 16, 16), dtype=torch.uint8, device=dev)
T, h = torch.full((6,), 1.8, device=dev), torch.full((6,), 0.2, device=dev)


def model(kind, K, cls=M.Model):
    m = cls(kind, K, 2, [1.0, 0.2], [0.1, 0.05]).to(dev).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, 0, 0.15)
    return m


class Mean(M.Model):                                            # sees the whole box
    def features(self, *a):
        z = super().features(*a)
        z[:, 0] += 0.3 * z[:, 1].mean((1, 2), keepdim=True)     # one channel: the norm of the head removes what is equal in all
        return z


class Place(M.Model):                                           # knows where it is
    def features(self, *a):
        z = super().features(*a)
        z[:, 0] += 0.3 * torch.linspace(0, 1, z.shape[-1], device=z.device)
        return z


class Leak(M.Model):                                            # reads the answer of the second colour
    def logits2(self, z, new, mask):
        return super().logits2(z, new, torch.ones_like(mask))


for kind, K in (("cnn", 2), ("attention", 4)):
    s = P.structure(model(kind, K), hist[:, :K], T, h, dev)
    check(f"{kind}: passes", s["ok"], str({k: f"{v:.1e}" for k, v in s.items()}))
for cls, what in ((Mean, "outside"), (Place, "translation"), (Leak, "answer_read")):
    s = P.structure(model("cnn", 2, cls), hist[:, :2], T, h, dev)
    check(f"{cls.__name__} is refused", not s["ok"] and s[what] > P.TOL, f"{s[what]:.1e}")
print("FAILED" if bad else "all ok", bad)
sys.exit(bool(bad))
