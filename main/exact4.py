"""Exact L=4 references. Independent of the GPU/C++ kernels."""
import numpy as np

L = 4
N = 16
IDS = np.arange(2**N)
SPINS = 1 - 2 * ((IDS[:, None] >> np.arange(N)) & 1)          # bit set = spin -1, site i = 4y+x
GRID = SPINS.reshape(-1, L, L)                                   # [state, y, x]
MAG = SPINS.sum(axis=1)

# ------------------------------------------------------------------ checkerboard heat bath

def _hb_ops(T, h):
    nbsum = sum(np.roll(GRID, sh, ax) for ax in (1, 2) for sh in (-1, 1)).reshape(-1, N)
    ops = []
    for colour in (0, 1):
        for i in range(N):
            if (i // L + i % L) % 2 != colour:
                continue
            plus = IDS[(IDS & (1 << i)) == 0]
            minus = plus | (1 << i)
            prob = 1 / (1 + np.exp(-2 * (nbsum[plus, i] + h) / T))   # neighbours do not include site i
            ops.append((plus, minus, prob))
    return ops


def _forward(dist, ops):
    for plus, minus, prob in ops:
        tot = dist[plus] + dist[minus]
        dist[plus], dist[minus] = tot * prob, tot * (1 - prob)


def block_code():
    neg = ((1 - GRID) // 2).reshape(-1, 2, 2, 2, 2).sum(axis=(2, 4))   # [state, by, bx]
    return (neg.reshape(-1, 4) * np.array([125, 25, 5, 1])).sum(axis=1)


def sensor_code():
    eh = (GRID * np.roll(GRID, -1, 2)).reshape(-1, 2, 2, 2, 2).sum(axis=(2, 4))
    ev = (GRID * np.roll(GRID, -1, 1)).reshape(-1, 2, 2, 2, 2).sum(axis=(2, 4))
    digits = np.concatenate([(eh.reshape(-1, 4) + 4) // 2, (ev.reshape(-1, 4) + 4) // 2], axis=1)
    return (digits * 5 ** np.arange(7, -1, -1)).sum(axis=1)


def initial(T, h, n_eq=0, init="aligned"):
    """Initial distribution: aligned (all +1) or slab (x<L/2 negative), then n_eq unmonitored sweeps at +|h|."""
    d = np.zeros(2**N)
    if init == "aligned":
        d[0] = 1.0
    else:
        d[int(sum(1 << i for i in range(N) if i % L < L // 2))] = 1.0
    if n_eq:
        ops = _hb_ops(T, abs(h))
        for _ in range(n_eq):
            _forward(d, ops)
    return d


def mean_M_free(T, h, horizon, init="slab"):
    """E[M_t], t=0..horizon, without absorption (the slab records)."""
    ops = _hb_ops(T, h)
    d = initial(T, h, 0, init)
    out = [d @ MAG]
    for _ in range(horizon):
        _forward(d, ops)
        out.append(d @ MAG)
    return np.array(out)


def ab_exact(T, h, horizon, t_frames=(), t_obs=None, future=None, n_eq=0):
    """Survival S(t)=P(tau>t), t=0..horizon, from the aligned state (optionally after n_eq sweeps at +|h|) with
    field h; first passage M<=0 after each sweep. If t_obs is given, also the survivor distribution at t_obs,
    P(no crossing in (t_obs, t_obs+future] | state), and the survivor distributions at frame times."""
    ops = _hb_ops(T, h)
    live = MAG > 0
    d = initial(T, h, n_eq)
    S = [1.0]
    frames = {}
    at_obs = None
    for t in range(1, horizon + 1):
        _forward(d, ops)
        d[~live] = 0
        S.append(d.sum())
        if t in t_frames:
            frames[t] = d.copy()
        if t == t_obs:
            at_obs = d.copy()
    out = dict(S=np.array(S), frames=frames, at_obs=at_obs)
    if t_obs is not None:
        q = np.ones(2**N)
        for _ in range(future):
            q[~live] = 0
            for plus, minus, prob in reversed(ops):
                avg = prob * q[plus] + (1 - prob) * q[minus]
                q[plus], q[minus] = avg, avg
        q[~live] = 0
        out["q_survive"] = q
        out["ops"] = ops
    return out


def propagate(d, ops, sweeps):
    live = MAG > 0
    d = d.copy()
    for _ in range(sweeps):
        _forward(d, ops)
        d[~live] = 0
    return d


def cell_table(d_obs, q, codes):
    """mass and conditional event probability P(crossing in window | code, alive at t_obs) per code value."""
    mass = np.bincount(codes, weights=d_obs)
    surv = np.bincount(codes, weights=d_obs * q, minlength=len(mass))
    keep = np.nonzero(mass > 0)[0]
    return {int(c): (mass[c], 1 - surv[c] / mass[c]) for c in keep}
