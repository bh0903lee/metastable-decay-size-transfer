"""Simulations of the two further conditions and of the example configurations, one GPU per process.

Usage: CUDA_VISIBLE_DEVICES=<uuid> gpu_run.py work OUT MODELS DESIGN.json     takes the jobs of the design one after another; processes may share OUT
       gpu_run.py plan DESIGN.json                                            writes the jobs (no GPU)
       gpu_run.py status OUT DESIGN.json                                      finished and open jobs, card hours

Jobs: ising (reference halves "ref0", "ref1", observations "obs", check "check"), net (chunks of 512 parents), snap (configurations).
Every job writes OUT/<name>.npz once, through a temporary name. OUT/<name>.claim marks a job that a process took; a stopped job is taken again after its claim is removed by hand.
The sweep is main/gpu_kernel.sweep and the networks run by research/cand/rollout.reversal, both unchanged.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "research/cand")]
NAME = "further"                                                # label in the keys of the random streams (another label was used in the runs)
SIZES, SMALL = (24, 32, 48, 64, 96, 128, 192, 256), (24, 32, 48, 64)
HALF, CH, NNET = 16384, 512, 4096
KINDS = dict(cnn="F_K2_R2_lr0.0003_s{}", attention="F_K4_R2_lr0.001_s{}")
SPEED = dict(cnn=1.94e7, attention=6.0e6)                       # blocks x sweeps per second of a card
ALLOWED = {"new": [(1.8, 0.08), (1.8, 0.07)], "check": [(1.8, 0.14)], "snap": [(1.6, 0.14), (1.6, 0.18), (1.8, 0.08)]}
FRACTIONS = (0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5)      # share of down spins at which a configuration is kept
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()


def need(ok, text):
    if not ok:
        raise SystemExit("gpu_run: " + text)


def allowed(what, T, h):
    need((T, h) in ALLOWED[what], f"T = {T}, |h| = {h} is not a condition of this plan")


def name(j):
    return "_".join(str(j[k]) for k in ("what", "use", "kind", "seed", "T", "h", "L", "chunk") if k in j)


def key(j):
    """63-bit key of the random stream. The Ising kernel and torch.Generator take it as it is."""
    from lib import stream_seed
    at = [j[k] for k in ("T", "h", "L")]
    if j["what"] == "net":
        return stream_seed(NAME + " net", j["kind"], j["seed"], *at, j["chunk"])
    if j["what"] == "snap":
        return stream_seed(NAME, "snap", *at, j["use"], *([j["kind"], j["seed"]] if j["use"] == "net" else []))
    if j["use"] == "obs":
        return stream_seed(NAME, "obs", *at, "obs")
    return stream_seed(NAME, "ref", *at, j["use"][3:]) if j["use"].startswith("ref") else stream_seed(NAME, j["use"], *at)


def file(out, j):
    """Reference files lie apart: they are not fetched or opened before the predictions are frozen."""
    return Path(out) / ("ref" if j.get("use", "").startswith("ref") else ".") / f"{name(j)}.npz"


def plan(design):
    """Windows and record ends: regression c; observation counts of policy.parents."""
    sys.path.insert(0, str(ROOT / "research/a_dev"))
    import policy as P
    import policy_tables as pt
    fit = json.loads((ROOT / "results/a_policy/frozen/fit_F.json").read_text())
    pow2 = lambda x: 2 ** int(np.ceil(np.log2(x)))
    cond, jobs = [], []
    for T, h in ALLOWED["new"]:
        allowed("new", T, h)
        b = pt.bought(T, h, fit, "3a", P.BUDGETS)
        hat = {L: float(np.exp(P.c.sn.predict("c", np.array(fit["regression_c"]), T, h, L))) for L in SIZES}
        W = {L: pow2(32 * hat[L if L <= 64 else 256]) for L in SIZES}
        most = {L: max(max(v[L] for v in b["parents"].values()), max(b["parents_measured"].values()) if L == 64 else 0) for L in SMALL}
        cond.append(dict(T=T, h=h, hat=hat, W=W, end={L: b["bt"][L][-1] for L in SMALL}, most=most))
        for L in SIZES:
            jobs += [dict(what="ising", use=f"ref{i}", T=T, h=h, L=L, W=W[L], n=HALF) for i in (0, 1)]
            jobs += [dict(what="net", kind=k, seed=s, T=T, h=h, L=L, chunk=i, W=W[L], n=CH) for k in KINDS for s in range(3) for i in range(NNET // CH)]
        jobs += [dict(what="ising", use="obs", T=T, h=h, L=L, W=b["bt"][L][-1], bt=b["bt"][L], n=64 * most[L]) for L in SMALL]
    t = json.loads((ROOT / "results/a_policy/frozen/tables.json").read_text())
    dev = {(o["T"], o["h"]): o for o in t["conditions"]}
    W96 = dev[1.8, 0.14]["cells"]["96"]["W"]
    jobs += [dict(what="ising", use="check", T=1.8, h=0.14, L=L, W=w, n=8192) for L, w in ((24, 65536), (96, W96))]
    jobs += [dict(what="net", kind=k, seed=s, T=1.8, h=0.14, L=96, chunk=0, W=W96, n=1024) for k in KINDS for s in range(3)]
    for T, h, Ls in ((1.6, 0.14, (32, 64, 256)), (1.6, 0.18, (24, 32, 256)), (1.8, 0.08, (32, 64, 256))):
        jobs += [dict(what="snap", use="ising", T=T, h=h, L=L, W=262144, n=256) for L in Ls]
        jobs += [dict(what="snap", use="net", kind="attention", seed=s, T=T, h=h, L=256, W=131072, n=64) for s in range(3)]
    cost = lambda j: (SIZES.index(j["L"]) * 0.01 if j["what"] == "ising" else 0.5 if j["what"] == "snap" else 1 + j["n"] * (j["L"] // 2) ** 2 * j["W"] / SPEED[j["kind"]] / 3600)
    order = {"check": 0, "snap": 1, "ising": 2, "net": 3}
    rank = lambda j: (order["check"] if j["T"] == 1.8 and j["h"] == 0.14 else order[j["what"]], j["h"] == 0.07, -cost(j), name(j))
    jobs.sort(key=rank)
    need(len({name(j) for j in jobs}) == len({key(j) for j in jobs}) == len(jobs), "two jobs share a name or a random stream")
    for j in jobs:
        allowed("check" if (j["T"], j["h"]) == (1.8, 0.14) else "snap" if j["what"] == "snap" else "new", j["T"], j["h"])
    Path(design).write_text(json.dumps(dict(conditions=cond, jobs=jobs, script=sha(__file__), fit=sha(ROOT / "results/a_policy/frozen/fit_F.json")), indent=0))
    print(len(jobs), "jobs", {w: sum(j["what"] == w for j in jobs) for w in ("ising", "net", "snap")}, [(c_["h"], c_["W"], c_["most"]) for c_ in cond])


def save(f, **v):
    tmp = f.with_name(f".{f.name}.{platform.node()}.{os.getpid()}.npz")
    np.savez(tmp, **v)
    tmp.replace(f)


def ising(j, dev, batch=2 ** 31, keep=None):
    """First sweep with M <= 0 of n trajectories from all spins up at field -|h|; W + 1 when that does not happen by sweep W. Batches do not change a trajectory:
    its random numbers depend on the key of the job, its number (j < 2048, block) and the sweep. keep(t, spins, M, numbers): called after every sweep."""
    import torch
    from gpu_kernel import sweep
    L, T, h, W, n, k = j["L"], j["T"], -j["h"], j["W"], j["n"], key(j)
    N, tau = L * L, np.full(j["n"], j["W"] + 1, np.int64)
    step = max(1, min(n, batch // N))
    for a in range(0, n, step):
        who = torch.arange(a, min(n, a + step), device=dev)
        s = torch.ones((len(who), N), dtype=torch.int8, device=dev)
        out = torch.full((len(who),), W + 1, dtype=torch.int64, device=dev)
        pos = torch.arange(len(who), device=dev)
        num = who.clone()
        for t in range(1, W + 1):
            sweep(s, (num % 2048).to(torch.int32), (num // 2048).to(torch.int32), L, T, h, k, 0, t)
            M = s.sum(dim=1, dtype=torch.int32)
            if keep is not None:
                keep(t, s, M, num)
            down = M <= 0
            out[pos] = torch.where(down & (out[pos] > W), t, out[pos])
            if t % 16 == 0 or t == W:
                live = out[pos] > W
                m = int(live.sum())
                if m == 0:
                    break
                if m < 0.7 * len(pos):
                    s, pos, num = s[live].contiguous(), pos[live], num[live]
        need(bool((s.abs() == 1).all()), "a spin is not +1 or -1")
        tau[a:a + len(who)] = out.cpu().numpy()
        del s
    return tau


class Snapshots:
    """First configuration of every trajectory at which the share of down spins reaches each value of FRACTIONS."""

    def __init__(self, n, shape, total):
        self.x = np.zeros((n, len(FRACTIONS), *shape), np.int8)
        self.at = np.zeros((n, len(FRACTIONS)), np.int64)
        self.need = np.array([int(np.ceil(f * total)) for f in FRACTIONS])

    def take(self, t, field, down, num):
        import torch
        w = torch.as_tensor(self.at[num.cpu().numpy()] == 0, device=down.device)
        hit = w & (down[:, None] >= torch.as_tensor(self.need, device=down.device)[None])
        if hit.any():
            r, f = torch.nonzero(hit, as_tuple=True)
            p = num[r].cpu().numpy()
            self.x[p, f.cpu().numpy()] = field[r].cpu().numpy().reshape(len(p), *self.x.shape[2:]).astype(np.int8)
            self.at[p, f.cpu().numpy()] = t


def snap(j, dev, models):
    import torch
    L, n = j["L"], j["n"]
    if j["use"] == "ising":
        q = Snapshots(n, (L, L), L * L)
        tau = ising(j, dev, keep=lambda t, s, M, num: q.take(t, s, (L * L - M) // 2, num))
        return dict(tau=tau, x=q.x, at=q.at, fractions=np.array(FRACTIONS))
    from learned import load
    model, _ = load(Path(models) / j["kind"] / KINDS[j["kind"]].format(j["seed"]), dev)
    B, gen = L // 2, torch.Generator(dev).manual_seed(key(j))
    q, tau = Snapshots(n, (B, B), L * L), np.full(n, j["W"] + 1, np.int64)
    hist = torch.zeros((n, model.K, B, B), dtype=torch.uint8, device=dev)
    num = torch.arange(n, device=dev)
    with torch.no_grad():
        for t in range(1, j["W"] + 1):
            new = model.sweep(hist, torch.full((len(num),), j["T"], device=dev), torch.full((len(num),), j["h"], device=dev), gen)
            hist = torch.cat([new[:, None], hist[:, :-1]], 1)
            down = new.sum((1, 2), dtype=torch.int64)
            q.take(t, new, down, num)
            end = down >= L * L // 2
            if end.any():
                tau[num[end].cpu().numpy()] = t
                hist, num = hist[~end], num[~end]
                if not len(num):
                    break
    return dict(tau=tau, x=q.x, at=q.at, fractions=np.array(FRACTIONS))


def record(j, tau):
    """An observation is kept as the number of its record interval only (0 .. 13; 13: not reversed by the last record)."""
    if j["use"] != "obs":
        return dict(tau=tau)
    need(len(j["bt"]) == 13 and j["bt"][-1] == j["W"], "13 records up to the end of the run expected")
    return dict(interval=np.searchsorted(np.array(j["bt"]), tau, side="left").astype(np.int8))


def net(j, dev, models, out):
    from learned import load
    from rollout import reversal
    d = Path(models) / j["kind"] / KINDS[j["kind"]].format(j["seed"])
    model, _ = load(d, dev)
    w = json.loads((d / "best.json").read_text())["sha256"]
    f = out / f"{name(j)}.state"                            # removed by work() after the result is saved
    tau, steps = reversal(model, j["T"], j["h"], j["L"], j["W"], j["n"], key(j), dev, state=f, who_model=w)
    need(((tau == -1) | (tau >= 1) & (tau <= j["W"])).all(), "times outside of the window")
    return dict(tau=np.where(tau < 0, j["W"] + 1, tau), steps=steps, weights=w)


def work(out, models, design):
    import torch
    need(os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") and torch.cuda.device_count() == 1, "CUDA_VISIBLE_DEVICES=<uuid> of one card")
    p = json.loads(Path(design).read_text())
    need(p["script"] == sha(__file__), "the design was made by another script")
    for x in (ROOT / "SUMS").read_text().splitlines():
        need(sha(ROOT / x.split("  ")[1]) == x.split("  ")[0], f"{x}: changed")
    import gpu_kernel, learned, rollout                         # noqa: F401  a copy that lacks a file stops before it takes a job
    J = p["jobs"]
    need(len({name(j) for j in J}) == len({key(j) for j in J}) == len(J), "two jobs share a name or a random stream")
    for j in J:
        allowed("check" if (j["T"], j["h"]) == (1.8, 0.14) else "snap" if j["what"] == "snap" else "new", j["T"], j["h"])
    (out / "ref").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    code = {f: sha(ROOT / f) for f in ("main/gpu_kernel.py", "main/lib.py", "research/cand/rollout.py", "research/cand/learned.py")}
    for j in p["jobs"]:
        f = file(out, j)
        if f.exists():
            continue
        try:
            fd = os.open(out / f"{name(j)}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{platform.node()} {os.getpid()} {os.environ['CUDA_VISIBLE_DEVICES']} {time.time():.0f}\n".encode())
        os.close(fd)
        t0 = time.time()
        v = dict(ising=lambda: record(j, ising(j, dev)), net=lambda: net(j, dev, models, out), snap=lambda: snap(j, dev, models))[j["what"]]()
        torch.cuda.empty_cache()
        save(f, job=json.dumps(j), key=key(j), seconds=time.time() - t0, host=platform.node(), gpu=os.environ["CUDA_VISIBLE_DEVICES"], script=p["script"], code=json.dumps(code), **v)
        (out / f"{name(j)}.state").unlink(missing_ok=True)
        print("finished", name(j), "" if f.parent.name == "ref" else round(time.time() - t0), "s", flush=True)
    print("no job left", flush=True)


def status(out, design):
    """Finished jobs and the card hours that the networks still need. Reference files are counted, not opened. A chunk that is not finished counts as the mean of the finished
    chunks of its network kind, field and size (at least the time it has been open); without one, as the bound of a run to the end of the window (marked)."""
    p, now = json.loads(Path(design).read_text()), time.time()
    J, sec, left, bound_ = p["jobs"], {}, 0.0, 0
    same = lambda j: (j["kind"], j["h"], j["L"])
    nets = [j for j in J if j["what"] == "net" and j["h"] != 0.14]
    for j in nets:
        if file(out, j).exists():
            with np.load(file(out, j)) as z:
                sec.setdefault(same(j), []).append(float(z["seconds"]))
    open_ = {}
    for j in J:
        k = out / f"{name(j)}.claim"
        if not file(out, j).exists() and k.exists():
            w = k.read_text().split()
            open_[name(j)] = max(0.0, now - float(w[-1])) if w else 0.0
    for j in nets:
        if not file(out, j).exists():
            v = sec.get(same(j))
            bound_ += v is None
            left += max(np.mean(v) if v else j["n"] * (j["L"] // 2) ** 2 * j["W"] / SPEED[j["kind"]], open_.get(name(j), 0.0)) - open_.get(name(j), 0.0)
    count = lambda f: f"{sum(file(out, j).exists() for j in J if f(j))}/{sum(map(f, J))}"
    print("check", count(lambda j: j["h"] == 0.14 and j["what"] != "snap" and j["T"] == 1.8), "snap", count(lambda j: j["what"] == "snap"), "ising", count(lambda j: j["what"] == "ising"), "net 0.08", count(lambda j: j["what"] == "net" and j["h"] == 0.08),
          "net 0.07", count(lambda j: j["what"] == "net" and j["h"] == 0.07))
    print("network card hours: done", round(sum(map(sum, sec.values())) / 3600, 1), "left about", round(left / 3600, 1), f"({bound_} chunks at their bound)")
    print("open:", {k: round(v / 3600, 1) for k, v in open_.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("plan", "work", "status"))
    ap.add_argument("args", nargs="+", type=Path)
    a = ap.parse_args()
    dict(plan=plan, work=work, status=status)[a.what](*a.args)
