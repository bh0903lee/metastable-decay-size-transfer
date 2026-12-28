"""Checks of pack.py, learned.py and rollout.py on synthetic data. CPU or the one visible GPU.
Usage: test_learned.py BUILD_DIR (new)"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import learned as M                                             # noqa: E402
import pack                                                     # noqa: E402
import rollout as R                                             # noqa: E402
import runstore                                                 # noqa: E402

b = Path(sys.argv[1]).resolve()
b.mkdir(parents=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(4)
torch.manual_seed(1)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


def raised(kind, f, *x):
    try:
        f(*x)
    except kind:
        return True
    return False


B = 16
for kind, K, Rad in itertools.product(("cnn", "attention"), (1, 4), (2, 4)):
    m = M.Model(kind, K, Rad, [1.0, 0.2], [0.1, 0.05]).to(dev).double()
    for p in m.parameters():                                    # larger random weights: no accidental zeros
        torch.nn.init.normal_(p, 0, 0.15)
    f = lambda x: x.to(dev)
    hist, new = f(torch.randint(0, 5, (2, K, B, B))), f(torch.randint(0, 5, (2, B, B)))
    T, h = f(torch.tensor([1.8, 2.0]).double()), f(torch.tensor([0.2, 0.3]).double())

    def run(hist, new, mask):
        n = hist.shape[0]
        x = torch.nn.functional.one_hot(hist.long(), 5).permute(0, 1, 4, 2, 3).reshape(n, 5 * K, B, B).double()
        c = (torch.stack([2 / T, 2 * h / T], 1) - m.mean) / m.sd
        z = m.body(m.inp(torch.cat([x, c[:, :, None, None].expand(n, 2, B, B)], 1)))
        o = torch.nn.functional.one_hot(new.long(), 5).permute(0, 3, 1, 2).double() * mask[:, None]
        return torch.where(mask[:, None], m.first(z), m.second(z + m.near(M.wrap(o, 1))))

    mask = M.colour(B, dev)[None].expand(2, B, B)
    a = run(hist, new, mask).detach()
    ok = True
    for s in ((1, 0), (0, 1), (3, 2)):
        r = lambda x: torch.roll(x, s, (-2, -1))
        ok &= float((run(r(hist), r(new), r(mask)) - r(a)).detach().abs().max()) < 1e-9
    check(f"translation {kind} K={K} R={Rad}", ok)
    y, x = 8, 8                                                 # first colour
    d = torch.maximum(*[(q - 8).abs() for q in torch.meshgrid(torch.arange(B), torch.arange(B), indexing="ij")]).to(dev)
    h2 = hist.clone()
    h2[:, -1, y, x] = (h2[:, -1, y, x] + 1) % 5
    far = (run(h2, new, mask) - a).abs().amax((0, 1))
    n2 = new.clone()
    n2[:, y, x] = (n2[:, y, x] + 1) % 5
    near = (run(hist, n2, mask) - a).abs().amax((0, 1))
    side = torch.zeros(B, B, dtype=torch.bool, device=dev)
    for p, q in ((7, 8), (9, 8), (8, 7), (8, 9)):
        side[p, q] = True
    n3 = new.clone()
    n3[:, y, x + 1] = (n3[:, y, x + 1] + 1) % 5                 # second colour: its value must never be read
    check(f"receptive field {kind} K={K} R={Rad}", float(far[d > Rad].max()) == 0 and float(far[d == Rad].max()) > 0
          and float(near[~side].max()) == 0 and float(near[side].min()) > 0 and float((run(hist, n3, mask) - a).abs().max()) == 0)
    m = m.float()
    T, h = T.float(), h.float()
    e = float((m(hist, T, h, new, mask) - a).abs().max())
    check("forward is the function tested", e < 1e-3, f"{e:.1e}")

# ---- the sampler draws from the written law: two colours, both orders
m = M.Model("cnn", 2, 2, [1.0, 0.2], [0.1, 0.05]).to(dev)
for p in m.parameters():
    torch.nn.init.normal_(p, 0, 0.2)
n = 60000
hist = torch.randint(0, 5, (1, 2, 4, 4), device=dev).expand(n, 2, 4, 4)
gen = torch.Generator(dev).manual_seed(5)
T1, h1 = torch.full((n,), 1.8, device=dev), torch.full((n,), 0.2, device=dev)
s = torch.cat([m.sweep(q, T1[:len(q)], h1[:len(q)], gen) for q in hist.split(10000)]).long()
with torch.no_grad():
    z = m.features(hist[:1], T1[:1], h1[:1])
    p1 = torch.softmax(m.first(z), 1)[0]                        # (5, 4, 4)
    joint = torch.zeros(5, 5, device=dev)                       # blocks (0, 0) and (0, 1): neighbours of different colour
    for first in (True, False):
        mask = M.colour(4, dev) if first else ~M.colour(4, dev)
        src, dst = ((0, 0), (0, 1)) if first else ((0, 1), (0, 0))
        nb = [((dst[0] + i) % 4, (dst[1] + j) % 4) for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0))]
        val = torch.tensor(list(itertools.product(range(5), repeat=4)), device=dev)
        f = torch.zeros(len(val), 4, 4, dtype=torch.long, device=dev)
        w = torch.ones(len(val), device=dev)
        for k, q in enumerate(nb):
            f[:, q[0], q[1]] = val[:, k]
            w = w * p1[val[:, k], q[0], q[1]]
        p2 = torch.softmax(m.logits2(z.expand(len(val), -1, -1, -1), f, mask[None].expand(len(val), 4, 4)), 1)[:, :, dst[0], dst[1]]
        sv = f[:, src[0], src[1]]
        for v in range(5):
            q = (w[sv == v, None] * p2[sv == v]).sum(0) / 2
            joint[v] += q if first else 0
            joint[:, v] += 0 if first else q
obs = torch.zeros(25, device=dev).index_add_(0, s[:, 0, 0] * 5 + s[:, 0, 1], torch.ones(n, device=dev)).view(5, 5) / n
zmax = float(((obs - joint).abs() / (joint * (1 - joint) / n).sqrt().clamp_min(1e-6)).max())
check("sampled pair of neighbours", abs(float(joint.sum()) - 1) < 1e-5 and zmax < 4.5, f"max z {zmax:.2f}")

# ---- pack: files in the format of the runner
raw, K = b / "raw", 12
for s_ in ("stage1/out", "dd/out"):
    (raw / s_).mkdir(parents=True)
truth = {}


def put(arm, T, h, L, r=None, **more):
    n, Bk = pack.PARENTS[arm], L // 2
    bl = rng.integers(0, 3, (n, K, Bk, Bk)).astype(np.uint8)
    if arm == "disk":
        bl[:, :, Bk // 2, Bk // 2] = 4
    e = rng.integers(1, 3 * K, n)
    arr = dict(blocks=bl)
    if arm == "slab":
        arr["M"] = np.zeros((n, 2), np.int32)
    else:
        bl[np.arange(K)[None] >= e[:, None] - 1] = 255
        e2 = np.where(e > 2 * K, -1, e).astype(np.int32)
        bl[e2 < 0] = np.where(bl[e2 < 0] == 255, 1, bl[e2 < 0])
        side = np.ones(n, int) if arm == "natural" else rng.choice([-1, 1], n)
        for j in np.flatnonzero((e2 >= 2) & (e2 <= K + 1) & (rng.random(n) < 0.9)):     # the field before an event is unlike the others
            x = bl[j, e2[j] - 2]
            x[:] = rng.integers(2, 5, x.shape) if side[j] > 0 else 0
            x[Bk // 2, Bk // 2] = 4
        arr.update(dict(tau=e2) if arm == "natural" else dict(exit_sweep=e2, side=side.astype(np.int32)))
    q = dict(kind=arm, exp="A", role="dev", prep="aligned", T=T, h=-h, L=L, block=0, j0=0, n_eq=0, tag="dec" if arm == "disk" else "",
             block_times=list(range(1, K + 1)), **(dict(r=r, control=False) if r else {}), **more)
    d = raw / ("dd/out" if arm == "disk" else "stage1/out")
    pack.lib.save_npz(d / f"{pack.name(arm, T, h, L, r)}{len(more) or ''}.npz", arr, dict(spec=q, code=dict(code_sha=pack.EQ_DISK_RUNS_CODE)))
    if not more:
        truth[pack.name(arm, T, h, L, r)] = arr


pack.TS, pack.HS, pack.LS = M.TS, M.HS, M.LS = (1.8, 2.0), (0.14, 0.18), (24, 32)
M.FIELDS.clear()
M.FIELDS.update(H14=0.14)
pack.PARENTS.update(natural=256, slab=128, disk=256)
for d_ in (M.FIT, M.VAL):
    d_.update({k: (v[0] // 8, v[1] // 8) for k, v in d_.items()})
for T in pack.TS:
    for h in pack.HS:
        for L in pack.LS:
            put("natural", T, h, L)
            put("slab", T, h, L)
            for r in pack.RADII:
                if pack.plan.disk_allowed(r, L, 2):
                    put("disk", T, h, L, r)
pack.build(b / "libcomponent.so")
(b / "pack").mkdir()
got = [pack.one((str(f), b / "pack", b / "libcomponent.so")) for f in sorted(raw.rglob("*.npz"))]
check("pack entries", sorted(g[0] for g in got) == pack.wanted())
ok = True
for nm, arr in truth.items():
    f = np.load(b / f"pack/{nm}.npy")
    with np.load(b / f"pack/{nm}.npz") as z:
        for j in range(0, len(z["n"]), 17):
            e = {"n": arr.get("tau"), "d": arr.get("exit_sweep"), "s": None}[nm[0]]
            e = None if e is None or e[j] < 0 or e[j] > K + 1 else int(e[j])
            k = K if e is None else e - 1
            rows = f[z["start"][j]:z["start"][j] + z["n"][j]]
            want = 0 if e is None else 1 if nm[0] == "n" or arr["side"][j] > 0 else 2
            ok &= z["n"][j] == k and (rows == arr["blocks"][j, :k]).all() and rows.max(initial=0) <= 4 and z["event"][j] == want
        ok &= (z["down"] == f.sum((1, 2), dtype=int)).all()
check("pack rows", bool(ok))
for L in (24, 32):                                              # start states from spins: the half x < L / 2 is down
    sp = np.zeros((L, L), int)
    sp[:, :L // 2] = 1
    with np.load(b / f"pack/slab_T1.8_h0.14_L{L}.npz") as z, np.load(b / f"pack/natural_T1.8_h0.14_L{L}.npz") as y:
        check(f"start states L={L}", (z["init"] == sp.reshape(L // 2, 2, L // 2, 2).sum((1, 3))).all() and not y["init"].any())
for q, want in ((dict(block=1), None), (dict(role="query"), None), (dict(prep="eq_plus"), None), (dict(tag="cfm"), None), ({}, "natural_T1.8_h0.14_L24")):
    s_ = dict(dict(kind="natural", role="dev", prep="aligned", T=1.8, h=-0.14, L=24, block=0, tag=""), **q)
    check(f"selection {q}", pack.select(s_) == want)

# ---- filters by brute force, splits, batches
cfg = dict(M.CFG, batch_blocks=144 * 64, epoch_transitions=3000, valid_per_size=256, min_kept=1, filter_rate=0.01, filter_grid=[-1.0, -0.6, -0.2, 0.3, 0.9],
           disk_rate=0.01, max_epochs=4, width=16, mlp=64)
D = M.Data(b / "pack", "H14", cfg, 3)
check("split", D.cells == [(1.8, 0.18, 24), (2.0, 0.18, 24), (1.8, 0.18, 32), (2.0, 0.18, 32)] and not any("h0.14" in q for q in D.idx))


def states(nm, part, L, arm):
    """(value, event of the next sweep or None) of every source state, from the raw arrays."""
    arr, out = truth[nm], []
    e = arr["tau"] if arm == "natural" else arr["exit_sweep"]
    with np.load(b / f"pack/{nm}.npz") as z:
        init, size0 = z["init"], (z["size0"] if arm == "disk" else 0)
        for j in range(*part):
            end = int(e[j]) if 0 < e[j] <= K + 1 else K + 1
            for t in range(0, end):
                if t == K and end == K + 1 and not (e[j] == K + 1):
                    continue                                    # the event after the record is unknown
                x = init if t == 0 else arr["blocks"][j, t - 1]
                v = 1 - 2 * x.sum() / L ** 2 if arm == "natural" else int(pack.component(b / "libcomponent.so", x[None], init > 0)[0, 0])
                ev = 0 if not (0 < e[j] <= K + 1 and t == e[j] - 1) else 1 if arm == "natural" or arr["side"][j] > 0 else 2
                out.append((v, ev))
    return np.array(out, float)


nat = [states(M.name("natural", *c), M.FIT["natural"], c[2], "natural") for c in D.cells]
want = next((c for c in cfg["filter_grid"] if max(np.mean(q[q[:, 0] > c, 1] > 0) if (q[:, 0] > c).any() else 0 for q in nat) <= 0.01), 0.9)
check("natural filter", D.c == want, f"c = {D.c} rates {D.record['filter_rates']}")
for r in pack.RADII:
    Q = [states(M.name("disk", *c, r), M.FIT["disk"], c[2], "disk") for c in D.cells if M.name("disk", *c, r) in D.idx]
    if not Q:
        check(f"disk filter r={r}", D.disk[r] is None)
        continue
    vals = range(1, 4097)
    rate = lambda q, lo, hi, k: np.mean(q[(q[:, 0] >= lo) & (q[:, 0] <= hi), 1] == k) if ((q[:, 0] >= lo) & (q[:, 0] <= hi)).any() else 0
    top = int(max(q[:, 0].max() for q in Q))
    lo = next(v for v in range(1, top + 2) if max(rate(q, v, 1e9, 2) for q in Q) <= 0.01)
    hi = [v for v in range(lo, top + 1) if max(rate(q, lo, v, 1) for q in Q) <= 0.01 and any(((q[:, 0] >= lo) & (q[:, 0] <= v) & (q[:, 1] == 0)).any() for q in Q)]
    f_ = D.disk[r]
    same = f_ is None if not hi else f_ is not None and f_["lo"] == lo and min(f_["hi"], top) == max(hi)
    check(f"disk filter r={r}", same, f"{f_} by hand {lo} {max(hi) if hi else None}")

hist, new, T, h, first = D.draw("fit", 24, 4000, np.random.default_rng(0))
look = {}
for nm in D.idx:
    if nm.endswith("_L24") or "_L24_" in nm:
        arm = nm.split("_")[0]
        with np.load(b / f"pack/{nm}.npz") as z:
            init = z["init"]
        for j in range(*M.FIT[arm]):
            seq = [init] * 3 + list(truth[nm]["blocks"][j])
            for t in range(K):
                look.setdefault(b"".join(x.tobytes() for x in seq[t:t + 4]), set()).add(nm)
label = [f"T{round(float(T[i]), 3)}_h{round(float(h[i]), 3)}_" for i in range(len(new))]
got = [look.get(b"".join(x.tobytes() for x in (*hist[i][::-1], new[i])), set()) for i in range(len(new))]
found = [next(((q,) for q in sorted(g) if label[i] in q), None) for i, g in enumerate(got)]    # few fields before a first event coincide
print("    without any source", sum(not g for g in got), "under another condition", sum(bool(g) and f is None for g, f in zip(got, found)))
check("history and target belong together", new.max() <= 4 and all(f is not None for f in found) and sum(len(g) > 1 for g in got) < 400)
share = {a: np.mean([f[0].startswith(a) for f in found]) for a in cfg["arms"]}
check("weights of arms and cells", all(abs(share[a] - cfg["arms"][a]) < 0.035 for a in share) and abs((T == T[0]).mean() - 0.5) < 0.035, str(share))
v_ = M.Data(b / "pack", "S", cfg, 1)
fit = {(n_, int(q)) for c in v_.cells for a in cfg["arms"] for n_, row, t in v_.sets["fit"][c][a] for q in row}
val = {(n_, int(q)) for c in v_.cells for a in cfg["arms"] for n_, row, t in v_.sets["val"][c][a] for q in row}
check("validation rows are other rows", fit and val and not fit & val)
E = list(D.epoch(np.random.default_rng([1, 0])))
cnt = {L: sum(x[0].shape[-1] == L // 2 for x in E) for L in (24, 32)}
turn = [lambda x: x, lambda x: np.rot90(x, 2, (-2, -1)), lambda x: np.swapaxes(x, -1, -2), lambda x: np.rot90(np.swapaxes(x, -1, -2), 2, (-2, -1))]
used, ok = set(), True
for x in E:
    if x[0].shape[-1] == 12:
        hits = [k for k in range(4) if all(b"".join(q.tobytes() for q in (*turn[k](x[0][i])[::-1], turn[k](x[1][i]))) in look for i in range(len(x[1])))]
        ok &= len(hits) == 1
        used |= set(hits)
check("history and target are turned together", ok and used == {0, 1, 2, 3}, str(used))
check("first colour is drawn", 0.4 < np.mean(np.concatenate([x[4] for x in E])) < 0.6)
x = next(x for x in E if x[0].shape[-1] == 12)
m = M.Model("cnn", 3, 2, [1.0, 0.2], [0.1, 0.05], cfg).to(dev)
ar = [torch.as_tensor(q).to(dev) for q in x]
mk = torch.stack([M.colour(12, dev) if c == 0 else ~M.colour(12, dev) for c in x[4]])
lp = torch.log_softmax(m(ar[0], ar[2], ar[3], ar[1], mk), 1).gather(1, ar[1].long()[:, None])
check("loss and colour", abs(float(M.loss_of(m, x, dev)) + float(lp.mean())) < 1e-5 and len(set(x[4])) == 2)
check("epoch", cnt[24] == cnt[32] and 3000 <= sum(len(x[0]) for x in E) < 3000 + 64 + 36 and {len(x[0]) for x in E} == {64, 36})

# the symmetries keep the colours of the spins and act on the spins as on the blocks
spin = rng.integers(0, 2, (24, 24))
bl = lambda s_: s_.reshape(12, 2, 12, 2).sum((1, 3))
par = np.add.outer(np.arange(24), np.arange(24)) % 2
check("symmetries", all((bl(M.symmetry(spin, k)) == M.symmetry(bl(spin), k)).all() and (M.symmetry(par, k) == par).all() for k in range(4))
      and len({M.symmetry(spin, k).tobytes() for k in range(4)}) == 4)

# ---- training: learns, resumes, reloads
man, env = dict(x=1), dict(code=dict(t="1"))
cf = dict(cfg, kind="cnn", split="H14", K=3, R=2, lr=1e-3, seed=7)
quiet = lambda *x, **k: None
H = M.train(D, runstore.Run(b / "r1", cf, man, env), cf, dev, log=quiet)
check("loss falls", H[-1]["valid"] < H[0]["valid"] and H[0]["lr"] == 1e-3 and H[1]["lr"] < 1e-3, f"{H[0]['valid']:.4f} -> {H[-1]['valid']:.4f}")
keep, clip, seen = M.validate, M.nn.utils.clip_grad_norm_, []
script = iter([5, 4, 3, 3.5, 3.4, 3.3, 3.2, 3.1, 0, 0, 0])
M.validate = lambda *q: {"24": float(next(script))}
M.nn.utils.clip_grad_norm_ = lambda p, c, *q, **k: seen.append(c) or clip(p, c, *q, **k)
c3 = dict(cf, max_epochs=11, patience=5, epoch_transitions=200)
H3 = M.train(D, runstore.Run(b / "r3", c3, man, env), c3, dev, log=quiet)
M.validate, M.nn.utils.clip_grad_norm_ = keep, clip
check("stops after 5 epochs without gain, keeps the best", len(H3) == 8 and json.loads((b / "r3/best.json").read_text())["epoch"] == 2 and set(seen) == {1.0})
c4 = dict(c3, lr=1e30)
check("divergence is reported", raised(M.Diverged, lambda: M.train(D, runstore.Run(b / "r4", c4, man, env), c4, dev, log=quiet)))
check("limits that leave little data are refused", raised(SystemExit, lambda: M.Data(b / "pack", "H14", dict(cfg, min_kept=10 ** 6), 1)))
check("pause", M.train(D, runstore.Run(b / "r2", cf, man, env), cf, dev, stop_after=2, log=quiet) is None)
H2 = M.train(D, runstore.Run(b / "r2", cf, man, env), cf, dev, log=quiet)
W1, W2 = (torch.load(b / q / "checkpoints/epoch_0003.pt", weights_only=False)["model"] for q in ("r1", "r2"))
dmax = max(float((W1[k] - W2[k]).abs().max()) for k in W1)
check("resumed run against the unbroken one", dmax < (1e-12 if dev.type == "cpu" else 1e-3) and abs(H2[-1]["valid"] - H[-1]["valid"]) < 1e-4,
      f"largest weight difference {dmax:.1e}")
m, _ = M.load(b / "r1", dev)
m2 = M.Model("cnn", 3, 2, *M.condition_scale(D.cells), cf).to(dev)
m2.load_state_dict(runstore.Run(b / "r1", cf, man, env).load(json.loads((b / "r1/best.json").read_text())["epoch"])["model"])
x = M.valid_set(D, cfg)[0][2]
mk = M.colour(12, dev)[None].expand(len(x[0]), 12, 12)
ar = [torch.as_tensor(q).to(dev) for q in x]
check("reloaded model gives the same output", bool((m(ar[0], ar[2], ar[3], ar[1], mk) == m2(ar[0], ar[2], ar[3], ar[1], mk)).all()))
g = M.ahead(iter([1, 2, 3]))
check("reader thread", list(g) == [1, 2, 3] and raised(ZeroDivisionError, lambda: list(M.ahead(1 // q for q in (1, 0)))))


# ---- rollout: a model with a known law of tau
class Coin(torch.nn.Module):
    """Every sweep the whole field turns down with probability p."""
    K, p = 2, 0.05

    def sweep(self, hist, T, h, gen):
        u = torch.rand(len(hist), device=hist.device, generator=gen) < self.p
        return (hist[:, 0] + u[:, None, None] * 4).clamp_max(4).to(torch.uint8)


class Record(torch.nn.Module):
    """Random fields; every history it gets must be its own last fields, newest first, or all zero for a new parent."""
    K = 3

    def __init__(self):
        super().__init__()
        self.past, self.new, self.half = {}, 0, 0

    def sweep(self, hist, T, h, gen):
        n, zero = len(hist), bytes(144)
        out = torch.randint(0, 3, (n, 12, 12), device=hist.device, generator=gen).to(torch.uint8)
        kind = torch.rand(n, device=hist.device, generator=gen)
        out[kind < 0.1] = 2                                     # exactly M = 0
        tag = torch.randint(0, 5, (n, 4), device=hist.device, generator=gen).to(torch.uint8)
        for i in range(n):
            seq = [x.cpu().numpy().tobytes() for x in hist[i]]
            if seq[0] == zero:
                assert seq == [zero] * 3
                self.new += 1
                self.past[i, "t"] = 0
            else:
                assert self.past[seq[0]] == seq
            if kind[i] < 0.1:                                   # marked, the sum stays 288
                for a, v in enumerate(tag[i].tolist()):
                    out[i, 0, a], out[i, 1, a] = v, 4 - v
                    out[i, 2 + a, :6], out[i, 2 + a, 6:] = v, 4 - v
                self.half += 1
            self.past[out[i].cpu().numpy().tobytes()] = [out[i].cpu().numpy().tobytes()] + seq[:2]
        return out


rec = Record()
tr = R.reversal(rec, 1.8, 0.2, 24, 30, 400, 1, dev, blocks=144 * 50)[0]
check("histories and M = 0", rec.new == 400 and (tr > 0).sum() >= rec.half > 100 and abs((tr == -1).mean() - 0.9 ** 30) < 0.06, f"{rec.half} fields at M = 0, {(tr > 0).sum()} reversals")
tau, steps = R.reversal(Coin(), 1.8, 0.2, 24, 60, 20000, 3, dev, blocks=144 * 500)
q = [(0.95 ** t, ((tau > t) | (tau < 0)).mean()) for t in (1, 5, 20, 59)]
check("law of tau with refilled places", all(abs(u - v) < 4.5 * np.sqrt(u * (1 - u) / 20000) for u, v in q) and (tau != 0).all() and tau.max() <= 60
      and (tau == -1).mean() > 0.03, str(np.round(q, 4).tolist()))
first_ = R.reversal(Coin(), 1.8, 0.2, 24, 60, 500, 3, dev, blocks=144 * 500)[0]
late = np.where(tau[:5000] < 0, 61, tau[:5000]).mean() - np.where(tau[-5000:] < 0, 61, tau[-5000:]).mean()
check("late parents live as long as early ones", abs(late) < 4.5 * 18 * np.sqrt(2 / 5000), f"{late:.2f}")
for what, mod in (("known law", Coin()), ("trained model", m)):
    st = b / f"{what}.state"
    a1 = R.reversal(mod, 1.8, 0.18, 24, 30, 200, 9, dev, blocks=144 * 64)[0]
    r_ = R.reversal(mod, 1.8, 0.18, 24, 30, 200, 9, dev, blocks=144 * 64, state=st, stop=17)
    check("paused", r_[0] is None and st.exists())
    a2 = R.reversal(mod, 1.8, 0.18, 24, 30, 200, 9, dev, blocks=144 * 64, state=st)[0]
    check(f"rollout continued from its state, {what}", (a1 == a2).all() and (what != "known law" or len(set(a1)) > 10), f"{len(set(a1))} values")
check("state of another model refused", raised(SystemExit, lambda: R.reversal(m, 1.8, 0.18, 24, 30, 200, 9, dev, blocks=144 * 64, state=st, who_model="x")))
check("state of another cell refused", raised(SystemExit, lambda: R.reversal(m, 2.0, 0.18, 24, 30, 200, 9, dev, blocks=144 * 64, state=st)))
print("all ok")
