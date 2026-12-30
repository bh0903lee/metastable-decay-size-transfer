"""Load the weights of the six trained networks and check them against the stored predictions (CPU or one GPU, torch).

Usage (repository root):
    CUDA_VISIBLE_DEVICES= python -B scripts/check_networks.py [--n 1024]

Every network simulates n trajectories from all spins up at T = 2.0, |h| = 0.12, L = 24, each followed until reversal or
the end of the scoring window. The largest difference between their survival function and the stored one of the same network
(results/a_policy/frozen/tables.json, 4096 trajectories), taken on the stored time grid, is compared with the asymptotic
two-sample Kolmogorov-Smirnov cutoff (nominal level 1e-4 per network). Exit code 0 if all six networks agree.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/cand"))
from learned import Model                                       # noqa: E402
from rollout import reversal                                    # noqa: E402

NETS = {"4": "cnn/F_K2_R2_lr0.0003", "5": "attention/F_K4_R2_lr0.001"}      # numbers of the predictors in the files
TAG, L = "T2.0_h0.12", 24
STORED = 4096                                                   # trajectories behind every stored curve


def load_network(folder, device="cpu"):
    """The trained network of one folder of results/models/learned_v1 (config.json and weights.npz)."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    model = Model(cfg["kind"], cfg["K"], cfg["R"], [0, 0], [1, 1], cfg)
    with np.load(folder / "weights.npz") as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})       # all names and shapes must match
    if sum(p.numel() for p in model.parameters()) != cfg["parameters"]:
        raise SystemExit(f"{folder}: another number of parameters than config.json")
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    n = ap.parse_args().n
    if n < 5:
        ap.error("--n must be at least 5")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tables = json.loads((ROOT / "results/a_policy/frozen/tables.json").read_text())
    one = next(c for c in tables["conditions"] if c["tag"] == TAG)
    cell = one["cells"][str(L)]
    times, W = np.array(cell["times"]), cell["W"]
    bound = math.sqrt(-math.log(1e-4 / 2) / 2) * math.sqrt(1 / n + 1 / STORED)
    good = 0
    for k, name in NETS.items():
        for s in range(3):
            model = load_network(ROOT / f"results/models/learned_v1/{name}_s{s}", dev)
            tau, _ = reversal(model, one["T"], one["h"], L, W, n, 1000 + s, dev)
            tau = np.where(tau < 0, W + 1, tau)
            stored = np.array(cell["S"][f"{k}s{s}"])
            d = float(np.abs((tau[None] > times[:, None]).mean(1) - stored).max())
            good += d <= bound
            print(f"{'ok  ' if d <= bound else 'DIFF'} | {name}_s{s} | restricted mean reversal time {np.minimum(tau, W).mean():.1f} sweeps"
                  f" | largest difference {d:.4f} (bound {bound:.4f})", flush=True)
    print(f"{good} of 6 networks agree with the stored predictions")
    return 0 if good == 6 else 1


if __name__ == "__main__":
    sys.exit(main())
