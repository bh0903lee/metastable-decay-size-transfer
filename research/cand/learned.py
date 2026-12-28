"""Candidates 4 (local CNN) and 5 (periodic neighbourhood attention): model, training data and training. One
GPU per run.

Usage (repository root, python): learned.py PACK_DIR RUN_DIR --kind cnn|attention --split S --K 2 --R 2 --lr 1e-3 --seed 0
The same call continues an interrupted run. One process per RUN_DIR.

One step is one sweep. The blocks are coloured like a checkerboard; one colour (drawn per field) is predicted from the body
alone, the other from the body and the new values of the first colour on its four side neighbours.
"""
import argparse
import json
import math
import os
import platform
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack                                                     # noqa: E402
import runstore                                                 # noqa: E402
from pack import HS, LS, RADII, TS, name                        # noqa: E402

FIELDS = dict(H14=0.14, H18=0.18, H24=0.24, H36=0.36)
SPLITS = ("F", "S") + tuple(FIELDS)
CFG = dict(width=64, heads=4, window=5, mlp=512, batch_blocks=1 << 18, epoch_transitions=1_000_000, max_epochs=60,
           patience=5, weight_decay=0.01, clip=1.0, valid_per_size=1 << 14, filter_grid=[0.05, 0.1, 0.2, 0.3, 0.4],
           filter_rate=1e-3, disk_rate=1e-3, min_kept=1000, dt_sweeps=1, arms=dict(natural=0.5, slab=0.25, disk=0.25))
FIT = dict(natural=(0, 1536), slab=(0, 768), disk=(0, 1536))    # parents j; the rest of each record validates
VAL = dict(natural=(1536, 2048), slab=(768, 1024), disk=(1536, 2048))


def in_split(split, T, h, L):
    return split == "F" or (L <= 32 and h != FIELDS.get(split))


# ---- model
class SiteNorm(nn.Module):
    """Layer norm over the channels of each block: no statistic of the box enters."""

    def __init__(self, w):
        super().__init__()
        self.n = nn.LayerNorm(w)

    def forward(self, x):
        return self.n(x.movedim(1, -1)).movedim(-1, 1)


def wrap(x, k):
    return F.pad(x, (k, k, k, k), mode="circular")


class Conv(nn.Module):
    """Residual 3 x 3 convolution: radius 1."""

    def __init__(self, w):
        super().__init__()
        self.norm, self.conv, self.out = SiteNorm(w), nn.Conv2d(w, w, 3), nn.Conv2d(w, w, 1)

    def forward(self, x):
        return x + self.out(F.silu(self.conv(wrap(self.norm(x), 1))))


class Attention(nn.Module):
    """Each block attends to the window around it (periodic), with a learned bias per relative place and head: radius 2."""

    def __init__(self, w, heads, window, mlp):
        super().__init__()
        self.h, self.k = heads, window
        self.n1, self.n2 = SiteNorm(w), SiteNorm(w)
        self.qkv, self.out = nn.Conv2d(w, 3 * w, 1), nn.Conv2d(w, w, 1)
        self.bias = nn.Parameter(torch.zeros(heads, window * window))
        self.mlp = nn.Sequential(nn.Conv2d(w, mlp, 1), nn.SiLU(), nn.Conv2d(mlp, w, 1))

    def forward(self, x):
        n, w, B, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, 1)
        near = lambda y: F.unfold(wrap(y, self.k // 2), self.k).view(n, self.h, w // self.h, self.k ** 2, B * B)
        q = q.view(n, self.h, w // self.h, 1, B * B)
        s = (q * near(k)).sum(2) / math.sqrt(w // self.h) + self.bias[None, :, :, None]
        y = (torch.softmax(s, 2)[:, :, None] * near(v)).sum(3).reshape(n, w, B, B)
        x = x + self.out(y)
        return x + self.mlp(self.n2(x))


class Model(nn.Module):
    def __init__(self, kind, K, R, mean, sd, cfg=CFG):
        super().__init__()
        w = cfg["width"]
        if R not in (2, 4) or kind not in ("cnn", "attention"):
            raise SystemExit("unknown model")
        self.K, self.R = K, R
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(sd, dtype=torch.float32))
        self.inp = nn.Conv2d(5 * K + 2, w, 1)
        self.body = nn.Sequential(*([Conv(w) for _ in range(R)] if kind == "cnn" else
                                    [Attention(w, cfg["heads"], cfg["window"], cfg["mlp"]) for _ in range(R // 2)]))
        head = lambda: nn.Sequential(SiteNorm(w), nn.Conv2d(w, w, 1), nn.SiLU(), nn.Conv2d(w, 5, 1))
        self.first, self.second, self.near = head(), head(), nn.Conv2d(5, w, 3)

    def features(self, hist, T, h):
        """hist (n, K, B, B) counts, newest first; T, h (n)."""
        n, K, B, _ = hist.shape
        x = F.one_hot(hist.long(), 5).permute(0, 1, 4, 2, 3).reshape(n, 5 * K, B, B).float()
        c = (torch.stack([2 / T, 2 * h / T], 1).float() - self.mean) / self.sd
        return self.body(self.inp(torch.cat([x, c[:, :, None, None].expand(n, 2, B, B)], 1)))

    def logits2(self, z, new, mask):
        """Second colour: new values are read only where mask (first colour) is true."""
        o = F.one_hot(new.long(), 5).permute(0, 3, 1, 2).float() * mask[:, None]
        return self.second(z + self.near(wrap(o, 1)))

    def forward(self, hist, T, h, new, mask):
        """Logits of every block: the first colour (mask) from the body, the second given the first."""
        z = self.features(hist, T, h)
        return torch.where(mask[:, None], self.first(z), self.logits2(z, new, mask))

    @torch.no_grad()
    def sweep(self, hist, T, h, gen):
        """One sampled sweep: the new field (n, B, B) uint8."""
        n, _, B, _ = hist.shape
        mask = colour(B, hist.device)[None] ^ (torch.rand(n, 1, 1, device=hist.device, generator=gen) < 0.5)
        z = self.features(hist, T, h)
        a = draw(self.first(z), gen) * mask
        return torch.where(mask, a, draw(self.logits2(z, a, mask), gen)).to(torch.uint8)


def colour(B, device):
    i = torch.arange(B, device=device)
    return (i[:, None] + i[None]) % 2 == 0


def draw(logits, gen):
    c = torch.softmax(logits.double(), 1).cumsum(1)
    u = torch.rand(c[:, 0].shape, device=c.device, generator=gen, dtype=torch.float64)
    return (u[:, None] >= c[:, :4]).sum(1)


# ---- data
def transitions(ix, lo_hi, arm):
    """(target row, source sweep t) of every recorded transition of the parents lo <= j < hi, and the events.

    A transition t -> t + 1 has its target in row start + t; the last state of a parent with an event has no target."""
    j = np.arange(*lo_hi)
    n = ix["n"][j]
    t = np.concatenate([np.arange(k) for k in n]) if len(n) else np.empty(0, int)
    row = np.repeat(ix["start"][j], n) + t
    return row, t, j[ix["event"][j] > 0]


def state(ix, row, t, key, zero):
    """A per-field number (down, size) of the source states (target row, t)."""
    return np.where(t > 0, ix[key][np.maximum(row - 1, 0)], zero)


def last_state(ix, j, key, zero):
    n = ix["n"][j]
    return np.where(n > 0, ix[key][np.maximum(ix["start"][j] + n - 1, 0)], zero)


def natural_filter(idx, cells, cfg):
    """Smallest c of the grid for which at most filter_rate of the kept transitions (M / L^2 > c) reverse next, in the
    worst cell; the largest c when none does."""
    rec = {}
    for c in cfg["filter_grid"]:
        rate = []
        for T, h, L in cells:
            ix = idx[name("natural", T, h, L)]
            row, t, j = transitions(ix, FIT["natural"], "natural")
            keep = (1 - 2 * state(ix, row, t, "down", 0) / L ** 2 > c).sum()
            ev = (1 - 2 * last_state(ix, j, "down", 0) / L ** 2 > c).sum()
            rate.append(float(ev / max(1, keep + ev)))
        rec[str(c)] = max(rate)
        if max(rate) <= cfg["filter_rate"]:
            break
    return c, rec


def disk_filter(idx, cells, r, cfg):
    """Limits lo <= size <= hi for one radius: the smallest lo with at most disk_rate of the states size >= lo shrinking
    next, then the largest hi with at most disk_rate of the states lo <= size <= hi growing next, in the worst cell."""
    rows = []
    for T, h, L in cells:
        ix = idx.get(name("disk", T, h, L, r))
        if ix is not None:
            row, t, j = transitions(ix, FIT["disk"], "disk")
            s, e = state(ix, row, t, "size", ix["size0"]), last_state(ix, j, "size", ix["size0"])
            rows.append([np.bincount(q, minlength=64 ** 2 + 1).astype(float)
                         for q in (s, e[ix["event"][j] == 1], e[ix["event"][j] == 2])])
    if not rows:
        return None
    worst = lambda f: np.max([f(*q) for q in rows], 0)
    up = lambda q: np.cumsum(q[::-1])[::-1]
    shrink = worst(lambda s, g, d: up(d) / np.maximum(1, up(s + g + d)))
    ok = np.flatnonzero(shrink[1:] <= cfg["disk_rate"]) + 1
    lo = int(ok[0])
    part = lambda q: np.cumsum(q[lo:])
    grow = worst(lambda s, g, d: part(g) / np.maximum(1, part(s + g + d)))
    some = np.sum([part(s) for s, _, _ in rows], 0) > 0
    ok = np.flatnonzero((grow <= cfg["disk_rate"]) & some)
    if not len(ok):
        return None
    hi = lo + int(ok[-1])
    inside = lambda q: float(q[lo:hi + 1].sum())
    final = [max(inside(q[k]) / max(1.0, sum(map(inside, q))) for q in rows) for k in (2, 1)]
    return dict(lo=lo, hi=hi, shrink=float(shrink[lo]), grow=float(grow[hi - lo]), shrink_inside=final[0], grow_inside=final[1],
                kept_min_cell=int(min(inside(q[0]) for q in rows)))


class Diverged(Exception):
    """Training gave a loss or gradient that is not finite."""


class Data:
    """Kept transitions of a split, and batches of them. Every (T, |h|, L) has the same weight, its arms cfg['arms'];
    the radii of the disk arm share its weight by their numbers of transitions."""

    def __init__(self, folder, split, cfg=CFG, K=1):
        self.dir, self.cfg, self.K, self.split = Path(folder), cfg, K, split
        self.cells = [(T, h, L) for L in LS for T in TS for h in HS if in_split(split, T, h, L)]
        self.sizes = sorted({c[2] for c in self.cells})
        names = [n for c in self.cells for n in [name(a, *c) for a in ("natural", "slab")] + [
            name("disk", *c, r) for r in RADII if pack.plan.disk_allowed(r, c[2], 2)]]
        self.idx, self.f = {}, {}
        for n in names:
            with np.load(self.dir / f"{n}.npz") as z:
                self.idx[n] = {k: z[k] for k in z.files}
            self.f[n] = np.load(self.dir / f"{n}.npy", mmap_mode="r")
        self.c, crate = natural_filter(self.idx, self.cells, cfg)
        self.disk = {r: disk_filter(self.idx, self.cells, r, cfg) for r in RADII}
        for r, q in self.disk.items():                          # limits that leave a cell without data are not a filter
            if q and q["kept_min_cell"] < cfg["min_kept"]:
                raise SystemExit(f"{split}: the disk limits of r = {r} leave only {q['kept_min_cell']} transitions in a cell: {q}")
        self.record = dict(filter_c=self.c, filter_rates=crate, disk_limits=self.disk, kept={})
        self.sets = {w: {} for w in ("fit", "val")}
        for w, part in (("fit", FIT), ("val", VAL)):
            for c in self.cells:
                self.sets[w][c] = {a: self.kept(a, c, part[a]) for a in cfg["arms"]}
                self.record["kept"][f"{w} T={c[0]} h={c[1]} L={c[2]}"] = {
                    a: sum(len(q[1]) for q in s) for a, s in self.sets[w][c].items()}

    def kept(self, arm, c, part):
        """[(entry name, rows, sweeps)] of one arm of one cell."""
        out = []
        for r in (RADII if arm == "disk" else (None,)):
            n = name(arm, *c, r)
            if n not in self.idx or (r and not self.disk[r]):
                continue
            ix = self.idx[n]
            row, t, _ = transitions(ix, part, arm)
            if arm == "natural":
                k = 1 - 2 * state(ix, row, t, "down", 0) / c[2] ** 2 > self.c
            elif arm == "disk":
                s = state(ix, row, t, "size", ix["size0"])
                k = (s >= self.disk[r]["lo"]) & (s <= self.disk[r]["hi"])
            else:
                k = np.ones(len(row), bool)
            if k.any():
                out.append((n, row[k], t[k]))
        if not out:
            raise SystemExit(f"no transition is left for {arm} {c}")
        return out

    def draw(self, which, L, n, rng):
        """n transitions of size L: history (n, K, B, B) newest first, target, T, |h|, first colour."""
        cells = [c for c in self.cells if c[2] == L]
        arms = list(self.cfg["arms"])
        ci, ai = rng.integers(len(cells), size=n), rng.choice(len(arms), n, p=[self.cfg["arms"][a] for a in arms])
        B = L // 2
        hist, new = np.empty((n, self.K, B, B), np.uint8), np.empty((n, B, B), np.uint8)
        for i, c in enumerate(cells):
            for a, arm in enumerate(arms):
                at = np.flatnonzero((ci == i) & (ai == a))
                S = self.sets[which][c][arm]
                cum = np.cumsum([len(q[1]) for q in S])
                k = rng.integers(cum[-1], size=len(at))
                part = np.searchsorted(cum, k, "right")
                for p, (nm, row, t) in enumerate(S):
                    w = at[part == p]
                    if not len(w):
                        continue
                    e = k[part == p] - (cum[p - 1] if p else 0)
                    f, init = self.f[nm], self.idx[nm]["init"]
                    new[w] = f[row[e]]
                    for b in range(self.K):                     # source sweep t - b; the start state before t = 1
                        g = t[e] - b >= 1
                        hist[w[g], b] = f[row[e[g]] - 1 - b]
                        hist[w[~g], b] = init
        T, h = (np.array([c[q] for c in cells], np.float32)[ci] for q in (0, 1))
        return hist, new, T, h, rng.integers(2, size=n)

    def epoch(self, rng):
        """Batches of about cfg['batch_blocks'] blocks: as many of each size, in random order, about
        cfg['epoch_transitions'] transitions in all, and one of the four exact symmetries for each batch."""
        size = {L: max(1, round(self.cfg["batch_blocks"] / (L // 2) ** 2)) for L in self.sizes}
        rounds = math.ceil(self.cfg["epoch_transitions"] / sum(size.values()))
        for L in rng.permutation(np.repeat(self.sizes, rounds)):
            hist, new, T, h, first = self.draw("fit", int(L), size[int(L)], rng)
            k = rng.integers(4)
            yield (*(symmetry(q, k) for q in (hist, new)), T, h, first)


def symmetry(x, k):
    """Identity, half turn, the two diagonal reflections: they keep the block grid and the order of the two spin colours."""
    if k in (1, 3):
        x = x[..., ::-1, ::-1]
    return np.ascontiguousarray(np.swapaxes(x, -1, -2) if k in (2, 3) else x)


def ahead(it, n=4):
    """Run the iterator in a thread, n items ahead."""
    q, end, stop = queue.Queue(n), object(), threading.Event()

    def work():
        try:
            for x in it:
                while not stop.is_set():
                    try:
                        q.put(x, timeout=1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            q.put(end)
        except BaseException as e:                              # handed to the consumer
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        while (x := q.get()) is not end:
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()


# ---- training
def loss_of(model, batch, dev):
    """Negative log likelihood per block, the mean over the fields of the batch."""
    hist, new, T, h, first = (torch.as_tensor(q).to(dev, non_blocking=True) for q in batch)
    mask = colour(hist.shape[-1], dev)[None] ^ (first[:, None, None] == 1)
    return F.cross_entropy(model(hist, T, h, new, mask), new.long())


def valid_set(data, cfg):
    """The same validation transitions and first colours in every epoch and for every run of a split and K."""
    rng, out = np.random.default_rng(20261219), []
    for L in data.sizes:
        size = round(cfg["batch_blocks"] / (L // 2) ** 2)
        n = cfg["valid_per_size"]
        out += [(L, min(size, n - i), data.draw("val", L, min(size, n - i), rng)) for i in range(0, n, size)]
    return out


def validate(model, batches, sizes, dev):
    tot = dict.fromkeys(sizes, 0.0)
    num = dict.fromkeys(sizes, 0)
    model.eval()
    with torch.no_grad():
        for L, n, b in batches:
            tot[L] += float(loss_of(model, b, dev)) * n
            num[L] += n
    model.train()
    return {str(L): tot[L] / num[L] for L in sizes}


def condition_scale(cells):
    """Mean and standard deviation of (2/T, 2h/T) over the fitted cells."""
    x = np.array([(2 / T, 2 * h / T) for T, h, _ in cells])
    return x.mean(0).tolist(), x.std(0).tolist()


def train(data, run, cfg, dev, stop_after=None, log=print):
    """Continues from the newest checkpoint. Returns the history when finished, None when paused after stop_after epochs."""
    torch.manual_seed(cfg["seed"])
    model = Model(cfg["kind"], cfg["K"], cfg["R"], *condition_scale(data.cells), cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["max_epochs"])
    hist, c = [], run.last()
    if c:
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sched"])
        runstore.set_rng_state(c["rng"])
        hist = c["history"]
    val = valid_set(data, cfg)
    best = lambda: min(range(len(hist)), key=lambda i: (hist[i]["valid"], i))
    while len(hist) < cfg["max_epochs"] and not (hist and len(hist) - 1 - best() >= cfg["patience"]):
        if stop_after is not None and len(hist) >= stop_after:
            return None
        e, t0, tot, k = len(hist), time.time(), 0.0, 0
        for b in ahead(data.epoch(np.random.default_rng([cfg["seed"], e]))):     # the order depends on (seed, epoch) only
            loss = loss_of(model, b, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])):
                raise Diverged(f"epoch {e}, step {k}: the gradient is not finite")
            opt.step()
            tot, k = tot + loss.detach(), k + 1
        by = validate(model, val, data.sizes, dev)
        hist.append(dict(epoch=e, train=float(tot) / k, valid=float(np.mean(list(by.values()))), valid_by_size=by,
                         lr=opt.param_groups[0]["lr"], steps=k, seconds=time.time() - t0))
        if not math.isfinite(hist[-1]["train"] + hist[-1]["valid"]):
            raise Diverged(f"epoch {e}: the loss is not finite")
        sch.step()
        run.save(e, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sch.state_dict(),
                         order=[cfg["seed"], e + 1]), hist)
        log({q: hist[-1][q] for q in ("epoch", "train", "valid", "seconds")}, flush=True)
    run.finish(best(), len(hist) - 1, hist)
    return hist


def load(run_dir, dev):
    """The layer of the best epoch of a finished run, its file checked against best.json."""
    d = Path(run_dir)
    cfg, b = (json.loads((d / k).read_text()) for k in ("config.json", "best.json"))
    if runstore.sha(d / b["file"]) != b["sha256"]:
        raise SystemExit(f"{d / b['file']} is not the file named in best.json")
    m = Model(cfg["kind"], cfg["K"], cfg["R"], [0, 0], [1, 1], cfg)
    m.load_state_dict(torch.load(d / b["file"], map_location="cpu", weights_only=False)["model"])
    return m.to(dev).eval(), cfg


def code_sha():
    here = Path(__file__).resolve()
    return {k: runstore.sha(here.with_name(k)) for k in ("learned.py", "pack.py", "runstore.py")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("run")
    ap.add_argument("--kind", required=True, choices=("cnn", "attention"))
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--K", type=int, required=True, choices=(1, 2, 4))
    ap.add_argument("--R", type=int, required=True, choices=(2, 4))
    ap.add_argument("--lr", type=float, required=True, choices=(3e-4, 1e-3))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--git", default="unknown", help="commit of the repository that was deployed")
    a = ap.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("show exactly one GPU (CUDA_VISIBLE_DEVICES=<uuid>)")
    dev = torch.device("cuda")
    cfg = dict(CFG, kind=a.kind, split=a.split, K=a.K, R=a.R, lr=a.lr, seed=20261220 + a.seed)
    data = Data(a.pack, a.split, cfg, a.K)
    cfg["parameters"] = sum(p.numel() for p in Model(a.kind, a.K, a.R, [0, 0], [1, 1], cfg).parameters())
    pj = json.loads((Path(a.pack) / "pack.json").read_text())
    for n in data.idx:                                          # the fields themselves are checked by the deployment
        if runstore.sha(data.dir / f"{n}.npz") != pj["cells"][n]["sha256"]["npz"] or len(data.f[n]) != pj["cells"][n]["rows"]:
            raise SystemExit(f"{n} differs from pack.json")
    man = dict(pack_sha256=runstore.sha(Path(a.pack) / "pack.json"), parents=dict(fit=FIT, valid=VAL), data=data.record,
               content_sha256={n: pj["cells"][n]["content_sha256"] for n in data.idx})
    env = dict(code=code_sha(), git=a.git, python=platform.python_version(), torch=torch.__version__, host=platform.node(),
               gpu=str(torch.cuda.get_device_properties(0).uuid), gpu_name=torch.cuda.get_device_name(0),
               visible=os.environ.get("CUDA_VISIBLE_DEVICES"), driver=subprocess.run(
                   ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()[:1])
    run = runstore.Run(a.run, cfg, man, env)
    with open(run.p / "starts.jsonl", "a") as f:                # every start, with its card: env.json keeps the first
        f.write(json.dumps({k: env[k] for k in ("host", "gpu", "driver", "torch")} | dict(
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), epochs_before=len(list(run.ck.glob("epoch_*.pt"))))) + "\n")
    if (run.p / "failed.json").exists():
        return print("diverged before:", (run.p / "failed.json").read_text())
    try:
        h = train(data, run, cfg, dev)
    except Diverged as e:                                       # kept as it is: the same seed would diverge again
        runstore.put_json(run.p / "failed.json", dict(reason=str(e)))
        return print("diverged:", e)
    print("finished", len(h), "epochs, best", min(q["valid"] for q in h))


if __name__ == "__main__":
    main()
