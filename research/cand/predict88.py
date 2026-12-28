"""Predictions of candidates 4 and 5 (split F, three seeds) for the 88 final cells: reversal times by rollout.py.

Usage (repository root, python):
  predict88.py plan PLAN_3 OUT.json                        CPU: the cells and windows, and the work of 12 cards
  predict88.py run PLAN MODELS --part i/12                 one GPU: MODELS/<kind>_final/<run>/<cell>/ (one folder per cell; continues)
  predict88.py check PLAN MODELS OUT.json                  all files are there and belong to their run; hashes and times. It prints no
                                                           prediction

These are predictions of the models, not Ising trajectories. Conditions T = 1.6 and |h| = 0.12 are outside the fitted range.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runstore                                                 # noqa: E402
import search                                                   # noqa: E402

N, PARTS, SPEED = 4096, 12, dict(cnn=1.94e7, attention=6.17e6)  # parents per seed; cards; blocks x sweeps per second measured in stage 3


def folder(models, j):
    T, h, L, _ = j["cell"]
    return Path(models) / f"{j['kind']}_final" / search.name(j) / f"T{T}_h{h}_L{L}"


def spread(jobs, n):
    """Longest job first, each to the part with the least work."""
    parts, load = [[] for _ in range(n)], [0.0] * n
    for j in sorted(jobs, key=lambda j: (-j["seconds"], j["kind"], j["seed"], j["cell"])):
        i = load.index(min(load))
        parts[i].append(j)
        load[i] += j["seconds"]
    return parts, load


def plan(three, out):
    import classical as c
    pl = json.loads(Path(three).read_text())
    runs = [{k: j[k] for k in ("kind", "split", "seed", "K", "R", "lr")} for j in pl["jobs"] if j["split"] == "F"]
    if pl["stage"] != 3 or sorted((r["kind"], r["seed"]) for r in runs) != sorted((k, s) for k in search.KINDS for s in range(3)):
        raise SystemExit("six runs of split F expected")
    f = c.ROOT / "results/a_dev/d6/d6_design.json"
    rows = {(r["T"], r["h"], r["L"]): r for r in json.loads(f.read_text())["windows"]["cells"]}
    cells = [tuple(q) for q in c.targets("F")]
    if len(set(cells)) != 88 or any(not rows[q]["holdout"] and q[2] <= 64 for q in cells):
        raise SystemExit("the 88 final cells expected")
    jobs = [dict(r, cell=[*q, rows[q]["W"]["32"]], seconds=N * rows[q]["tau"]["c"] * (q[2] // 2) ** 2 / SPEED[r["kind"]]) for r in runs for q in cells]
    parts, load = spread(jobs, PARTS)
    runstore.put_json(Path(out), dict(parts=parts, hours=[x / 3600 for x in load], n=N, sha256=dict(plan_3=search.sha(three), d6_design=search.sha(f), script=search.sha(__file__))))
    print(len(jobs), "jobs, hours per card", [round(x / 3600, 1) for x in load])


def run(a):
    p = json.loads(Path(a.plan).read_text())
    i, n = map(int, a.part.split("/"))
    if n != len(p["parts"]) or not 0 <= i < n:
        raise SystemExit(f"part is i/{len(p['parts'])}")
    for j in p["parts"][i]:
        d = folder(a.models, j)
        d.mkdir(parents=True, exist_ok=True)
        (d / "cells.json").write_text(json.dumps([j["cell"]]))
        subprocess.run([sys.executable, "-B", HERE / "rollout.py", Path(a.models) / j["kind"] / search.name(j), d, "--cells", d / "cells.json",
                        "--n", str(p["n"]), "--seed", str(j["seed"])], check=True, stdout=subprocess.DEVNULL)
        print("finished", j["kind"], search.name(j), *j["cell"], flush=True)
    print("part done", flush=True)


def check(a):
    p, files, code, seconds = json.loads(Path(a.plan).read_text()), {}, set(), 0.0
    jobs, weights = [j for q in p["parts"] for j in q], {}
    if len({str(folder(a.models, j)) for j in jobs}) != 528 or len(jobs) != 528:
        raise SystemExit("a plan of 528 jobs expected")
    for j in jobs:
        d, (T, h, L, W) = folder(a.models, j), j["cell"]
        r = Path(a.models) / j["kind"] / search.name(j)
        m, b = (json.loads(f.read_text()) for f in (d / "rollout.json", r / "best.json"))
        if m["best"] != b or runstore.sha(r / b["file"]) != b["sha256"] or m["n"] != p["n"] or m["seed"] != j["seed"] or any(m["config"][k] != j[k] for k in ("kind", "split", "K", "R", "lr")):
            raise SystemExit(f"{d} was not made by {r}")
        f = d / f"tau_T{T}_h{h}_L{L}.npz"
        with np.load(f) as z:
            t = z["tau"]
            if len(t) != p["n"] or [z[k].item() for k in ("T", "h", "L", "W")] != [T, h, L, W] or t.dtype.kind != "i" or not ((t == -1) | (t >= 1) & (t <= W)).all():
                raise SystemExit(f"{f} is not complete")
            seconds += float(z["seconds"])
        if list(d.glob("*.state")):
            raise SystemExit(f"{d}: a state file is left")
        files[str(f.relative_to(a.models))] = search.sha(f)
        weights[str(r.relative_to(a.models))] = b["sha256"]
        code.add(json.dumps(dict(code=m["code"], blocks=m["blocks"]), sort_keys=True))
    if len(set(files.values())) != 528 or len(code) != 1 or len(weights) != 6:
        raise SystemExit("files are missing, copied or made with different code")
    runstore.put_json(Path(a.out), dict(files=files, weights=weights, made=json.loads(code.pop()), card_hours=seconds / 3600, sha256=dict(plan=search.sha(a.plan), script=search.sha(__file__))))
    print("ok", len(files), "files,", round(seconds / 3600, 1), "card hours")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    for k in ("plan3", "out"):
        p.add_argument(k)
    p = sub.add_parser("run")
    for k in ("plan", "models"):
        p.add_argument(k)
    p.add_argument("--part", required=True)
    p = sub.add_parser("check")
    for k in ("plan", "models", "out"):
        p.add_argument(k)
    a = ap.parse_args()
    plan(a.plan3, a.out) if a.what == "plan" else dict(run=run, check=check)[a.what](a)


if __name__ == "__main__":
    main()
