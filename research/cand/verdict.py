"""Verdict layer of the learned candidates: from the block field of a disk parent that is undecided at sweep
t, the probabilities of the events of the next sweep (none, growth, shrinkage). DD parents only.

Usage (repository root, python): verdict.py OUT_DIR [--procs 12]
OUT_DIR: features.npz, libcomponent.so, runs/<split>_fold<k>/ (checkpoint policy), env.json, SHA256SUMS,
verdict.json (written last).
A second call continues an interrupted one: finished epochs are kept, the result is written once.

Folds: parents j // 512. Fold k is measured with the layer fitted on two others and stopped on fold (k + 1) % 4.
Pass (per split, on its own cells): |d| - 2 SE <= 0.05 in every (T, |h|, r), d = mean over parents of
[sum over the sweeps of P(growth)] - [grew]; all sizes pooled.
"""
import argparse
import ctypes
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch                                                    # noqa: E402
import runstore                                                 # noqa: E402
from classical import A, CONDS, FIELDS, ROOT, SPLITS, dd, in_split, lib, plan, sha   # noqa: E402

RADII, NPAR, FOLD = (2, 3, 4, 6, 8, 10), 2048, 512
CFG = dict(hidden=[32, 32], activation="SiLU", optimiser="Adam", lr=3e-3, batch=16384, lr_factor=0.5, lr_patience=4,
           stop_patience=15, max_epochs=200, seed=20261218)
PASS = 0.05


def planted(L, r):
    """Block field of the planted disk: centre (L/2, L/2), radius r, everything else up."""
    y, x = np.mgrid[:L, :L]
    return ((x - L // 2) ** 2 + (y - L // 2) ** 2 <= r * r).reshape(L // 2, 2, L // 2, 2).sum((1, 3)).astype(np.uint8)


def build(so):
    cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(Path(__file__).with_name("component.cpp")),
           "-o", str(so)]
    subprocess.run(cmd, check=True)
    return cmd


def component(so, fields, reg, threads=1):
    f = ctypes.CDLL(str(so)).component
    f.restype, f.argtypes = None, [ctypes.c_int, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    fields, reg = np.ascontiguousarray(fields, np.uint8), np.ascontiguousarray(reg, np.uint8)
    if fields.max(initial=0) > 4 or fields.shape[1:] != reg.shape:
        raise SystemExit("not a block field")
    out = np.empty((len(fields), 3), np.int32)
    f(reg.shape[0], len(fields), fields.ctypes.data, reg.ctypes.data, threads, out.ctypes.data)
    return out


def rows_of(blocks, side, ex, L, r, so):
    """One row per parent and sweep t = 0 .. exit - 1: parent, component of the field at t, event of sweep t + 1."""
    b0, K = planted(L, r), blocks.shape[1]
    if (side == 0).any() or (ex < 1).any() or (ex > K + 1).any():
        raise SystemExit("a parent without a verdict inside the recorded sweeps")
    J, F, E = [], [], []
    for i in range(0, len(side), 128):
        e = ex[i:i + 128]
        j, t = np.nonzero(np.arange(K)[None] < e[:, None] - 1)  # recorded sweeps 1 .. exit - 1
        first = component(so, b0[None], b0 > 0)                 # sweep 0: the same planted field for every parent
        comp = component(so, blocks[i:i + 128][j, t], b0 > 0) if len(j) else np.empty((0, 3), np.int32)
        jj = np.concatenate([np.arange(len(e)), j])
        tt = np.concatenate([np.zeros(len(e), int), t + 1])
        o = np.lexsort((tt, jj))
        J.append(jj[o] + i)
        F.append(np.concatenate([np.repeat(first, len(e), 0), comp])[o])
        E.append(np.where(tt[o] + 1 == e[jj[o]], np.where(side[i:i + 128][jj[o]] > 0, 1, 2), 0))
    return np.concatenate(J), np.concatenate(F), np.concatenate(E)


def one_file(job):
    path, so = job
    a, m = lib.load_npz(path)
    s = m["spec"]
    if not (s["grow_mult"] == 2 and s["role"] == "dev" and s["prep"] == "aligned" and len(a["side"]) == NPAR
            and s["j0"] == 0 and s["block_times"] == list(range(1, a["blocks"].shape[1] + 1))):
        raise SystemExit(f"unexpected disk file {path}")
    L, r = s["L"], s["r"]
    if (a["prep_M"] != L * L).any():                            # recorded before the disk is planted
        raise SystemExit(f"{path} did not start from the aligned state")
    j, f, e = rows_of(a["blocks"], a["side"], a["exit_sweep"], L, r, so)
    return (s["T"], -s["h"], L, r), j.astype(np.int16), f, e.astype(np.int8), m["content_sha256"]


def code_sha():
    here = Path(__file__).resolve()
    return {k: sha(here.with_name(k)) for k in ("verdict.py", "runstore.py", "component.cpp", "observe.py", "classical.py")}


def features(out, procs):
    """Rows of all 144 cells; saved once, with the hashes of the code that made them."""
    f, code = out / "features.npz", json.dumps(code_sha(), sort_keys=True)
    if not f.exists():
        from observe import files
        so = out / "libcomponent.so"
        build(so)
        with ProcessPoolExecutor(procs, mp_context=get_context("spawn")) as p:
            R = sorted(p.map(one_file, [(q, so) for _, q in files(("dd",), "disk")]), key=lambda q: q[0])
        cells = [q[0] for q in R]
        if cells != sorted((*c, L, r) for c in CONDS for L in dd.SMALL for r in RADII if plan.disk_allowed(r, L, 2)):
            raise SystemExit("disk cells are missing")
        tmp = out / ".features.tmp.npz"
        np.savez(tmp, code=np.array(code), cells=np.array(cells), content=np.array([q[4] for q in R]),
                 cell=np.concatenate([np.full(len(q[1]), i, np.int16) for i, q in enumerate(R)]),
                 j=np.concatenate([q[1] for q in R]), event=np.concatenate([q[3] for q in R]),
                 **{k: np.concatenate([q[2][:, i] for q in R]) for i, k in enumerate(("a", "blocks", "full"))})
        os.rename(tmp, f)
    with np.load(f) as z:
        if str(z["code"]) != code:
            raise SystemExit(f"{f} was made by other code: use a new directory")
        return {k: z[k] for k in z.files}


def inputs(cells, cell, a, blocks, full):
    """The seven inputs of the verdict layer; cells = (T, |h|, L, r) rows, cell = index of each field."""
    T, h, _, r = cells[cell].T
    A0 = 4 * np.array([round(math.pi * q * q) for q in cells[:, 3]])[cell]
    return np.stack([np.log1p(a), a / A0, blocks, full, np.log(r), 1 / T, np.log(h)], 1).astype(np.float32)


class Layer(torch.nn.Module):
    def __init__(self, mean, sd):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        n = [len(mean)] + CFG["hidden"]
        self.net = torch.nn.Sequential(*[m for i, o in zip(n, n[1:]) for m in (torch.nn.Linear(i, o), torch.nn.SiLU())],
                                       torch.nn.Linear(n[-1], 3))

    def forward(self, x):
        return self.net((x - self.mean) / self.sd)


def nll(model, x, y):
    with torch.no_grad():
        return float(sum(torch.nn.functional.cross_entropy(model(a), b, reduction="sum").double()
                         for a, b in zip(x.split(1 << 18), y.split(1 << 18))) / len(y))


def train(run, x, y, xs, ys, cfg, stop_after=None):
    """Fit on (x, y), stop on (xs, ys); continues from the newest checkpoint. Returns the best layer, or None when paused."""
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    mean, sd = x.mean(0, dtype=np.float64), x.std(0, dtype=np.float64)
    model = Layer(mean, np.where(sd > 1e-6, sd, 1))
    x, y, xs, ys = (torch.as_tensor(q) for q in (x, y.astype(np.int64), xs, ys.astype(np.int64)))
    opt = torch.optim.Adam(model.parameters(), cfg["lr"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=cfg["lr_factor"], patience=cfg["lr_patience"], threshold=0)
    order, hist = torch.Generator().manual_seed(cfg["seed"] + 1), []
    c = run.last()
    if c:
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sched"])
        order.set_state(c["order"])
        runstore.set_rng_state(c["rng"])
        hist = c["history"]
    best = lambda: min(range(len(hist)), key=lambda i: (hist[i]["stop_nll"], i))
    while len(hist) < cfg["max_epochs"] and not (hist and len(hist) - 1 - best() >= cfg["stop_patience"]):
        if stop_after is not None and len(hist) >= stop_after:
            return None
        t0, tot = time.time(), 0.0
        perm = torch.randperm(len(y), generator=order)
        for i in perm.split(cfg["batch"]):
            loss = torch.nn.functional.cross_entropy(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(i)
        v = nll(model, xs, ys)
        if not (math.isfinite(tot) and math.isfinite(v)):
            raise SystemExit(f"{run.p}: the loss is not finite")
        lr = opt.param_groups[0]["lr"]
        sch.step(v)
        hist.append(dict(epoch=len(hist), train_nll=tot / len(y), stop_nll=v, lr=lr, seconds=time.time() - t0))
        run.save(len(hist) - 1, dict(model=model.state_dict(), opt=opt.state_dict(), sched=sch.state_dict(),
                                     order=order.get_state()), hist)
    run.finish(best(), len(hist) - 1, hist)
    model.load_state_dict(run.load(best())["model"])
    return model


def prob(model, x):
    with torch.no_grad():
        return torch.cat([torch.softmax(model(q).double(), 1) for q in torch.as_tensor(x).split(1 << 18)]).numpy()


def one_run(job):
    out, sp, k, env = job
    z = features(out, 1)
    cells = z["cells"]
    ok = np.array([in_split(sp, T, h, int(L)) for T, h, L, _ in cells])[z["cell"]]
    fold = z["j"] // FOLD
    pick = {n: np.flatnonzero(ok & q) for n, q in (("stop", fold == (k + 1) % 4),
                                                   ("fit", (fold != k) & (fold != (k + 1) % 4)))}
    xy = [q for n in ("fit", "stop") for q in (inputs(cells, *(z[c][pick[n]] for c in ("cell", "a", "blocks", "full"))),
                                               z["event"][pick[n]])]
    cfg = dict(CFG, seed=CFG["seed"] + 1000 * SPLITS.index(sp) + 10 * k, split=sp, fold=k)
    man = dict(content_sha256=z["content"].tolist(), features_sha256=sha(out / "features.npz"),
               fit_folds=[q for q in range(4) if q not in (k, (k + 1) % 4)], stop_fold=(k + 1) % 4, left_out_fold=k,
               parents_per_fold=FOLD, cells=[c.tolist() for c in cells if in_split(sp, c[0], c[1], int(c[2]))])
    model = train(runstore.Run(out / "runs" / f"{sp}_fold{k}", cfg, man, env), *xy, cfg)
    X = inputs(cells, *(z[c] for c in ("cell", "a", "blocks", "full")))
    return sp, k, prob(model, X)[:, 1].astype(np.float32)


def groups(z, pg, use):
    """d and its standard error per (T, |h|, r) over the parents use[cell, j]; pg = P(growth) of every row."""
    cells, key = z["cells"], z["cell"].astype(np.int64) * NPAR + z["j"]
    size = len(cells) * NPAR
    tot = np.bincount(key, pg, size).reshape(-1, NPAR)
    grew = np.bincount(key, z["event"] == 1, size).reshape(-1, NPAR)
    out = []
    for T, h, r in sorted({(c[0], c[1], c[3]) for c in cells}):
        i = (cells[:, 0] == T) & (cells[:, 1] == h) & (cells[:, 3] == r)
        u = use & i[:, None]
        if u.any():
            d = tot[u] - grew[u]
            se = float(d.std(ddof=1) / len(d) ** 0.5)
            out.append(dict(T=float(T), h=float(h), r=int(r), n=len(d), measured=float(grew[u].mean()), predicted=float(tot[u].mean()),
                            d=float(d.mean()), se=se, ok=bool(abs(d.mean()) - 2 * se <= PASS), over=bool(abs(d.mean()) > PASS)))
    return out


def judge(z, P):
    """P[split] = [P(growth) of every row under the layer of fold k]."""
    cells, fold, res = z["cells"], z["j"] // FOLD, {}
    for sp in SPLITS:
        own = np.array([in_split(sp, T, h, int(L)) for T, h, L, _ in cells])
        mine = np.choose(fold, P[sp])                           # each parent by the layer that never saw it
        g = groups(z, mine, np.repeat(own[:, None], NPAR, 1))
        res[sp] = dict(passed=all(q["ok"] for q in g), n_groups=len(g), n_over=sum(q["over"] for q in g), groups=g)
        if sp != "F":                                           # cells outside the split: the mean of the four layers, no verdict
            other = ~own if sp == "S" else cells[:, 1] == FIELDS[sp]
            res[sp]["outside"] = groups(z, np.mean(P[sp], 0), np.repeat(other[:, None], NPAR, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    import alock
    spec = alock.doc_path("candidate_spec")                     # its sha256 goes into the record
    out, t0 = Path(a.out).resolve(), time.time()
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)            # one process per directory
    if (out / "verdict.json").exists():
        raise SystemExit("this directory already has a verdict")
    env = dict(code=code_sha(), git=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                             check=True).stdout.strip(),
               modules={m.__name__: sha(m.__file__) for m in (plan, lib)}, python=platform.python_version(),
               torch=torch.__version__, numpy=np.__version__, host=platform.node(), device="cpu", threads_per_run=1,
               spec_sha256=sha(spec))
    z = features(out, a.procs)
    print("rows", len(z["j"]), round(time.time() - t0, 1), "s", flush=True)
    P = {sp: [None] * 4 for sp in SPLITS}
    with ProcessPoolExecutor(a.procs, mp_context=get_context("spawn")) as p:
        for sp, k, pg in p.map(one_run, [(out, sp, k, env) for sp in SPLITS for k in range(4)]):
            P[sp][k] = pg
            print(sp, k, "done", round(time.time() - t0, 1), "s", flush=True)
    from observe import compiler
    res = dict(judge(z, P), threshold=PASS)
    runstore.put_json(out / "env.json", dict(env, config=CFG, compiler=compiler(), seconds=time.time() - t0), new=False)
    names = ["env.json", "features.npz", "libcomponent.so"] + sorted(
        str(f.relative_to(out)) for f in out.glob("runs/*/SHA256SUMS"))
    runstore.put(out / "SHA256SUMS", "".join(f"{sha(out / k)}  {k}\n" for k in names).encode(), new=False)
    runstore.put_json(out / "verdict.json", res)                # last: its presence means that the run is complete
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
