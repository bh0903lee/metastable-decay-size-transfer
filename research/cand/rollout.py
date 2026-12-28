"""Repeated prediction of the learned candidates from the aligned state: reversal times.

Usage (repository root, python): rollout.py RUN_DIR OUT_DIR --cells cells.json [--n 4096] [--seed 0] [--blocks 262144]
cells.json: [[T, |h|, L, W], ...], W the scoring window in sweeps. OUT_DIR gets one tau_T.._h.._L...npz per cell: tau (n,)
int64, the first sweep with M <= 0, or -1 when that does not happen by sweep W. A finished cell is skipped, an interrupted
one continues from its state file. One GPU; one process per OUT_DIR.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runstore                                                 # noqa: E402
from learned import load                                        # noqa: E402


def cell_seed(seed, *c):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *c]).encode()).digest()[:8], "little") >> 1


@torch.no_grad()
def reversal(model, T, h, L, W, n, seed, dev, blocks=1 << 18, state=None, every=600, stop=None, who_model=""):
    """tau of n parents. A place whose parent has reversed takes a new one. Parents are numbered by the order in which they
    start; every parent is followed until it reverses or has reached W, so the result does not favour short lives.
    state: file of the running state, written every `every` seconds. stop: pause after so many sweeps (tests).
    who_model: sha256 of the weights, so that a state file is not continued by another model."""
    B = L // 2
    P, half = min(n, max(1, blocks // B ** 2)), L * L // 2
    gen = torch.Generator(dev).manual_seed(seed)
    tau = torch.full((n,), -2, dtype=torch.int64, device=dev)   # -2: not finished
    who, age = torch.arange(P, device=dev), torch.zeros(P, dtype=torch.int64, device=dev)
    hist, nxt, steps = torch.zeros((P, model.K, B, B), dtype=torch.uint8, device=dev), P, 0
    tag = json.dumps([T, h, L, W, n, seed, blocks, model.K, who_model])
    if state is not None and Path(state).exists():
        s = torch.load(state, map_location="cpu", weights_only=False)
        if s["tag"] != tag:
            raise SystemExit(f"{state} belongs to another cell")
        tau, who, age, hist = (s[k].to(dev) for k in ("tau", "who", "age", "hist"))
        nxt, steps = s["nxt"], s["steps"]
        gen.set_state(s["gen"])
    t0 = time.time()
    while len(who):
        new = model.sweep(hist, torch.full((len(who),), T, device=dev), torch.full((len(who),), h, device=dev), gen)
        age, steps = age + 1, steps + 1
        hist = torch.cat([new[:, None], hist[:, :-1]], 1)
        down = new.sum((1, 2), dtype=torch.int64) >= half       # M = L^2 - 2 (down spins) <= 0
        end = down | (age >= W)
        if end.any():
            tau[who[end]] = torch.where(down[end], age[end], -1)
            at = torch.nonzero(end)[:, 0]
            k = min(len(at), n - nxt)
            a, gone = at[:k], at[k:]
            who[a], age[a], hist[a] = torch.arange(nxt, nxt + k, device=dev), 0, 0
            nxt += k
            if len(gone):
                keep = torch.ones(len(who), dtype=torch.bool, device=dev)
                keep[gone] = False
                who, age, hist = who[keep], age[keep], hist[keep]
        pause = stop is not None and steps >= stop
        if state is not None and (pause or time.time() - t0 > every):
            b = io.BytesIO()
            torch.save(dict(tag=tag, tau=tau.cpu(), who=who.cpu(), age=age.cpu(), hist=hist.cpu(), nxt=nxt, steps=steps,
                            gen=gen.get_state()), b)
            runstore.put(state, b.getvalue(), new=False)
            t0 = time.time()
        if pause:
            return None, steps
    if (tau == -2).any():
        raise SystemExit("a parent was never finished")
    return tau.cpu().numpy(), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--cells", required=True)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=1 << 18)
    a = ap.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("show exactly one GPU (CUDA_VISIBLE_DEVICES=<uuid>)")
    dev, out, here = torch.device("cuda"), Path(a.out), Path(__file__).resolve()
    model, cfg = load(a.run, dev)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(run=str(a.run), best=json.loads((Path(a.run) / "best.json").read_text()), n=a.n, seed=a.seed, blocks=a.blocks,
                config={k: cfg[k] for k in ("kind", "split", "K", "R", "lr", "seed")}, torch=torch.__version__,
                code={k: runstore.sha(here.with_name(k)) for k in ("rollout.py", "learned.py", "runstore.py")})
    f = out / "rollout.json"
    if not f.exists():
        runstore.put_json(f, meta)
    elif json.loads(f.read_text()) != json.loads(json.dumps(meta)):
        raise SystemExit(f"{f} belongs to another rollout")
    for T, h, L, W in json.loads(Path(a.cells).read_text()):
        g = out / f"tau_T{T}_h{h}_L{L}.npz"
        if g.exists():
            with np.load(g) as z:
                if int(z["W"]) != W:
                    raise SystemExit(f"{g} was made with another window")
            continue
        t0 = time.time()
        tau, steps = reversal(model, T, h, L, W, a.n, cell_seed(a.seed, T, h, L), dev, a.blocks, g.with_suffix(".state"),
                              who_model=meta["best"]["sha256"])
        b = io.BytesIO()
        np.savez(b, tau=tau, W=W, T=T, h=h, L=L, steps=steps, seconds=time.time() - t0, host=platform.node(),
                 gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        runstore.put(g, b.getvalue())
        g.with_suffix(".state").unlink(missing_ok=True)
        print(T, h, L, "median", float(np.median(np.where(tau < 0, W, tau))), "left", int((tau < 0).sum()), "steps", steps,
              round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
