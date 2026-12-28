"""The choice among the frozen candidates, the refitted spatial simulation and the measured curve.

A library: no files are read or written here. The tested functions of research/a_dev/refit.py are used as they are;
what the specification adds is here: four sizes, nested budgets, the floor as an argument, the end cases of the refit,
the fit statistic and the sensitivities. Nothing here sees tau, only the number of the record interval of each parent.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/a_dev"), str(ROOT / "research/cand"), str(ROOT / "main")]
import refit as rf                                              # noqa: E402
from refit import c, dd                                         # noqa: E402

NAMES = ("1", "2", "3", "4", "5")
BUDGETS = (256, 1024, 4096)
EPS, SINGLE, G_REP = rf.EPS, "5", 1000
# name -> (floor, prior weights of the five candidates, factor of the log likelihood)
FAMILY = (1 / 4, 1 / 4, 1 / 4, 1 / 8, 1 / 8)
VARIANTS = dict(main=(EPS, None, 1.0), eps_small=(1e-4, None, 1.0), eps_large=(1e-2, None, 1.0), family=(EPS, FAMILY, 1.0),
                temper4=(EPS, None, 1 / 4), temper16=(EPS, None, 1 / 16),
                **{"no_" + "".join(x): (EPS, tuple(0.0 if k in x else 1.0 for k in NAMES), 1.0) for x in (("1",), ("2",), ("3",), ("4", "5"))})


def single(variant):
    """The development single candidate; without candidates 4 and 5 it is candidate 3."""
    return "3" if variant == "no_45" else SINGLE


# ---- what is bought and seen
def intervals(blocks):
    """Interval number of each parent from its block fields [parent, record, y, x] (255 from the first record at or after the reversal)."""
    gone = (blocks == 255).all((2, 3))
    if ((blocks == 255).any((2, 3)) != gone).any() or (gone[:, :-1] & ~gone[:, 1:]).any():
        raise SystemExit("the marker fills a part of a field, or it goes away again")
    return np.where(gone.any(1), gone.argmax(1), blocks.shape[1])


def parents(T, h, bt, budgets=BUDGETS):
    """{N: ({L: parents of the choice and the refit}, parents of the measured curve at the largest size)}."""
    co = {L: rf.cost(T, h, L, t) for L, t in bt.items()}
    if 32 not in co:
        raise SystemExit("L = 32 is the unit of the budget")
    big = max(bt)
    out = {}
    for N in budgets:
        n, m = rf.buy(co, tuple(bt), N), rf.buy(co, (big,), N)[big]
        if min(*n.values(), m) < 1:
            raise SystemExit(f"{T} {h} {N}: a size without a parent")
        out[N] = n, m
    return out


def counts(k, m, K):
    """Parents in each of the K + 1 intervals among the first m; k: interval numbers of the pool."""
    if m > len(k):
        raise SystemExit(f"the pool holds {len(k)} parents, {m} are needed")
    return np.bincount(k[:m], minlength=K + 1)


# ---- probabilities and choice 
def shares(S, times, bt):
    """Interval probabilities of a curve given on times, before the floor."""
    return -np.diff(np.interp(bt, times, S), prepend=1.0, append=0.0)


def floor(p, eps):
    return (1 - eps) * p + eps / p.shape[-1]


def loglik(P, n, eps):
    """P[L]: shares [candidate, interval]; n[L]: counts. Log likelihood of every candidate."""
    return sum(np.log(floor(P[L], eps)) @ n[L] for L in n)


def choose(ll, D, prior=None, factor=1.0):
    """(index of the candidate, posterior, whether others tie). D[a, b]: loss of a when b is true. Ties: the first candidate."""
    with np.errstate(divide="ignore"):
        x = factor * np.asarray(ll) + (0.0 if prior is None else np.log(np.asarray(prior, float)))
    w = np.exp(x - x.max())
    w /= w.sum()
    e = D @ w
    if prior is not None:
        e = np.where(np.asarray(prior) > 0, e, np.inf)          # a candidate that was taken out cannot be chosen
    return int(np.argmin(e)), w, int((e == e.min()).sum()) > 1


def by_loss(cand, seen):
    """(index, whether others tie) of the candidate with the smallest mean loss against the measured curves. cand[L]: curves on every sweep; seen[L]: one curve."""
    e = np.mean([dd.loss(cand[L], seen[L]) for L in seen], axis=0)
    return int(np.argmin(e)), int((e == e.min()).sum()) > 1


def losses(C):
    """D[a, b] of the curves C[candidate, sweep]."""
    return np.array([[dd.loss(x, y) for y in C] for x in C])


def fit_statistic(P, n, eps, rng):
    """(G, share of equal or larger G among G_REP samples of the same sizes from the floored shares). P[L]: shares [interval]."""
    def G(x, p):
        m = x.sum(-1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * np.where(x > 0, x * np.log(x / m / p), 0.0).sum(-1)
    q = {L: floor(P[L], eps) for L in n}
    q = {L: p / p.sum() for L, p in q.items()}
    g = sum(G(n[L], q[L]) for L in n)
    r = sum(G(rng.multinomial(n[L].sum(), q[L], G_REP), q[L]) for L in n)
    return float(g), float((1 + (r >= g - 1e-9).sum()) / (G_REP + 1))


# ---- the refitted spatial simulation
class Refit:
    """One condition: gv, I3, t3 of the frozen candidate 3; r0; bt[L] of the bought sizes; hi: largest delay that R2 tries.

    The curves are kept: make one object for each condition and drop it when the condition is done."""

    def __init__(self, sim, gv, I3, t3, r0, bt, hi):
        self.sim, self.gv, self.I3, self.t3, self.r0, self.bt, self.hi = sim, gv, I3, int(t3), r0, bt, int(hi)
        self.keep, self.F = {}, {}
        for L in bt:                                            # share with tau <= t at every rate, delay and record
            k = np.asarray(bt[L])[None] - np.arange(max(self.hi, self.t3) + 1)[:, None]
            self.F[L] = np.stack([np.searchsorted(np.sort(sim(L, 10.0 ** x, 1.0, r0, rf.NSIM, c.G_PRED, rf.SEED_LIK)) / gv, k, side="right") / rf.NSIM for x in c.RHO])

    def table(self, eps):
        return {L: np.log(floor(np.diff(F, axis=2, prepend=0.0, append=1.0), eps)) for L, F in self.F.items()}

    def fit(self, tab, n):
        """{form: dict(I, t_i, failed)}."""
        ll = sum(tab[L] @ n[L] for L in n)                      # [rate, delay]
        return dict(R1=self.one(ll[:, [self.t3]], [self.t3]), R2=self.one(ll[:, :self.hi + 1], range(self.hi + 1)))

    def one(self, ll, delays):
        k, t, bad = rf.best(ll)
        if not bad:                                             # the same maximum up to an end of the search: the rate is not known
            top = ll[:, t] == ll[:, t].max()
            j = int(k) if ll[int(k), t] == ll[:, t].max() else int(np.argmax(top))
            bad = bool(top[j:].all() or top[:j + 1].all())
        if bad:
            return dict(I=self.I3, t_i=self.t3, failed=True)
        return dict(I=float(10 ** np.interp(k, np.arange(len(c.RHO)), c.RHO) * self.gv), t_i=int(delays[t]), failed=False)

    def curve(self, L, W, I, t_i):
        """The prediction of candidate 3 with these values, on every sweep."""
        if (L, I) not in self.keep:
            self.keep[L, I] = np.minimum(np.ceil(self.sim(L, I, self.gv, self.r0, c.N_PRED, c.G_PRED, c.SEED_PRED)), 2 ** 30).astype(np.int32)
        return dd.curve(np.minimum(np.maximum(1, t_i + self.keep[L, I]), W + 1).astype(np.int64), W)


measured = rf.measured                                          # flat after the last record when its interval is empty
on_grid = rf.on_grid                                            # a curve is read on the evaluation grid, straight lines between
