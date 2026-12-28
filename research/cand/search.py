"""Search and training plan of candidates 4 and 5: the jobs, their runs, the choices.

CPU  search.py plan STAGE OUT.json [--choice FILE]       jobs of stage 1, 2 or 3 (2 needs choice_1.json, 3 choice_2.json)
GPU  search.py run PLAN.json PACK MODELS --part i/n --git COMMIT
                                                         jobs i, i + n, ... one after another on the one visible GPU
CPU  search.py choose PLAN.json MODELS OUT.json          losses of the rollouts of stage 1 or 2, and the choice

Stage 1: 12 settings, split S, seed 0; scored on the fitted conditions at L = 24, 32 against natural block 1 (not used
in training). Stage 2: the two best settings, four splits H, seeds 0-2; scored on the left-out field, chosen at L =
48, 64. Stage 3: the chosen setting, splits S and F, seeds 0-2; S also predicts L = 24-64. The 88 cells of F are
predicted by a separate call of rollout.py. The same call of run continues after an interruption. Scores follow as
classical.py does: the prediction is kept on eval_grid(W) and joined by straight lines, the reference is exact. The
loss of the curve at every sweep is written next to it (every_sweep) and decides nothing. MODELS/<kind>/<name>/ is a
training run, MODELS/<kind>_rollout/<name>/ its reversal times.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KINDS = ("cnn", "attention")
GRID = [dict(K=K, R=R, lr=lr) for K in (1, 2, 4) for R in (2, 4) for lr in (3e-4, 1e-3)]
TIE, MEMORY = 0.01, 0.01
SCORING = "loss: prediction on eval_grid, straight lines; reference at every sweep"
BOOT, SEED_BOOT = 2000, 20261223
N = 4096


def name(j):
    return f"{j['split']}_K{j['K']}_R{j['R']}_lr{j['lr']}_s{j['seed']}"


def truth():
    """{cell: (W, tau of blocks 0 and 1)} of the development cells; inputs checked by classical.load_inputs."""
    sys.path.insert(0, str(HERE))
    import classical as c
    d = c.load_inputs()[0]
    return {q: (int(d["W"][i]), d["tau"][i]) for i, q in enumerate(c.sn.CELLS)}


def jobs(stage, choice, W):
    cells = lambda hs, Ls: [[T, h, L, W[T, h, L]] for L in Ls for T in (1.8, 2.0) for h in hs]
    H, out = dict(H14=0.14, H18=0.18, H24=0.24, H36=0.36), []
    for kind in KINDS:
        if stage == 1:
            out += [dict(kind=kind, split="S", seed=0, **g, cells=cells(H.values(), (24, 32))) for g in GRID]
        elif stage == 2:
            out += [dict(kind=kind, split=s, seed=k, **g, cells=cells([h], (24, 32, 48, 64)))
                    for k in range(3) for g in choice[kind]["two"] for s, h in H.items()]
        else:
            out += [dict(kind=kind, split=s, seed=k, **choice[kind]["setting"], cells=cells(H.values(), (24, 32, 48, 64)) if s == "S" else [])
                    for k in range(3) for s in ("F", "S")]
    return out


def run(plan, pack, models, part, git):
    i, n = map(int, part.split("/"))
    if not 0 <= i < n:
        raise SystemExit("part is i/n with 0 <= i < n")
    for j in plan["jobs"][i::n]:
        d, r = Path(models) / j["kind"] / name(j), Path(models) / f"{j['kind']}_rollout" / name(j)
        d.parent.mkdir(parents=True, exist_ok=True)
        # always called: a finished run is compared with this code, pack and setting, and returns without training
        subprocess.run([sys.executable, "-B", HERE / "learned.py", pack, d, "--kind", j["kind"], "--split", j["split"], "--K", str(j["K"]),
                        "--R", str(j["R"]), "--lr", str(j["lr"]), "--seed", str(j["seed"]), "--git", git], check=True)
        if (d / "failed.json").exists():
            print("diverged", j["kind"], name(j), flush=True)
        elif j["cells"]:
            r.mkdir(parents=True, exist_ok=True)
            (r / "cells.json").write_text(json.dumps(j["cells"]))
            subprocess.run([sys.executable, "-B", HERE / "rollout.py", d, r, "--cells", r / "cells.json", "--n", str(N), "--seed", str(j["seed"])], check=True)
        print("finished", j["kind"], name(j), flush=True)


SEED0 = 20261220                                                # learned.py: training seed = SEED0 + seed
VARIED = ("kind", "split", "K", "R", "lr", "seed", "parameters")


def provenance(models, plan):
    """Every run of a plan has its own setting and seed, and the same code, pack and fixed settings. Returns these."""
    got = {}
    for j in plan["jobs"]:
        d = Path(models) / j["kind"] / name(j)
        c, m, e = (json.loads((d / f).read_text()) for f in ("config.json", "data_manifest.json", "env.json"))
        if any(c[k] != j[k] for k in ("kind", "split", "K", "R", "lr")) or c["seed"] != SEED0 + j["seed"]:
            raise SystemExit(f"{d} has another setting or seed")
        s = dict(code=e["code"], pack_sha256=m["pack_sha256"], config={k: v for k, v in c.items() if k not in VARIED})
        if not (d / "failed.json").exists() and j["cells"]:
            r = json.loads((Path(models) / f"{j['kind']}_rollout" / name(j) / "rollout.json").read_text())
            if r["seed"] != j["seed"]:
                raise SystemExit(f"{d}: the reversal times have another seed")
            got.setdefault(json.dumps(r["code"], sort_keys=True), []).append(("rollout", str(d)))
        got.setdefault(json.dumps(s, sort_keys=True), []).append(("train", str(d)))
    for what in ("train", "rollout"):
        kinds = [k for k, v in got.items() if v[0][0] == what]
        if len(kinds) > 1:
            raise SystemExit(f"{what}: runs of different code, pack or fixed settings, e.g. {[got[k][0][1] for k in kinds]}")
    return {v[0][0]: json.loads(k) for k, v in got.items()}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def failed(models, j):
    f = Path(models) / j["kind"] / name(j) / "failed.json"
    return json.loads(f.read_text())["reason"] if f.exists() else None


def read_tau(models, j, cell):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import runstore
    d, r = Path(models) / j["kind"] / name(j), Path(models) / f"{j['kind']}_rollout" / name(j)
    m, b, c = (json.loads(f.read_text()) for f in (r / "rollout.json", d / "best.json", d / "config.json"))
    if m["best"] != b or runstore.sha(d / b["file"]) != b["sha256"] or m["n"] != N or any(c[k] != j[k] for k in ("kind", "split", "K", "R", "lr")):
        raise SystemExit(f"{r} was not made by {d}")
    T, h, L, W = cell
    with np.load(r / f"tau_T{T}_h{h}_L{L}.npz") as z:
        tau = z["tau"]
        if len(tau) != N or [z[k].item() for k in ("T", "h", "L", "W")] != [T, h, L, W]:
            raise SystemExit(f"{r}: cell {cell} is not complete")
        if tau.dtype.kind != "i" or not ((tau == -1) | (tau >= 1) & (tau <= W)).all():
            raise SystemExit(f"{r}: cell {cell} has values that are no reversal times")
    return np.where(tau < 0, W + 1, tau)


def ranked(score):
    return sorted(score, key=lambda k: (score[k], k))


def setting(g):
    return f"K{g['K']}_R{g['R']}_lr{g['lr']}"


def balanced(rows, h=None, key="loss"):
    """Cells, then sizes, then conditions: every cell has the same weight because the design is complete."""
    v = [r[key] for r in rows if r["L"] >= 48 and r["h"] != h]
    return sum(v) / len(v)


def stability(stage, sets, order, data, loss, eval_grid):
    """Report only, decides nothing. The parents of the reference (one sample for all settings) and of every run are drawn again.
    data[s]: list of (T, h, L, W, [tau of each seed], reference tau). The spread between training seeds is not in it."""
    import numpy as np
    rng = np.random.default_rng(SEED_BOOT)
    hist = lambda t, W: np.bincount(np.minimum(t, W), minlength=W + 1)
    draw = lambda c: rng.multinomial(c.sum(), c / c.sum())
    S = lambda c: 1 - np.cumsum(c[:-1]) / c.sum()
    use = {s: [x for x in data[s] if stage == 1 or x[2] >= 48] for s in data}
    names = list(use)
    cells = [x[:4] for x in use[names[0]]]
    if any([x[:4] for x in use[s]] != cells for s in names):
        raise SystemExit("the settings have different cells")
    ref = [hist(x[5], x[3]) for x in use[names[0]]]
    H = {s: [[hist(t, x[3]) for t in x[4]] for x in use[s]] for s in names}
    out = []
    for _ in range(BOOT):
        v = np.zeros((len(names), len(cells)))
        for k, (_, _, _, W) in enumerate(cells):
            R, g = S(draw(ref[k])), eval_grid(W)
            for i, s in enumerate(names):
                v[i, k] = loss(np.interp(np.arange(W), g, S(sum(draw(c) for c in H[s][k]))[g]), R)
        out.append(v.mean(1))
    b = np.array(out)
    ci = lambda x: [float(q) for q in np.percentile(x, [2.5, 97.5])]
    if stage == 2:
        d = b[:, names.index(order[0])] - b[:, names.index(order[1])]
        return dict(first_minus_second=ci(d), share_second_chosen=float((d >= TIE).mean()))
    top = [set(np.array(names)[np.argsort(x, kind="stable")[:2]]) for x in b]
    K = np.array([sets[s]["K"] for s in names])
    m = b[:, K == 2].min(1) - b[:, K == 4].min(1)
    rec = dict(share_in_two={s: float(np.mean([s in t for t in top])) for s in names}, share_same_two=float(np.mean([t == set(order[:2]) for t in top])),
               memory_difference=ci(m), share_memory_variant=float((m > MEMORY).mean()))
    if len(order) > 2:
        rec["third_minus_second"] = ci(b[:, names.index(order[2])] - b[:, names.index(order[1])])
    return rec


def choose(plan, models, tr, loss, curve, eval_grid):
    """tr: truth(); loss, curve, eval_grid: those of d6_design. Returns the record with the choice of both candidates."""
    import numpy as np

    def both(tau, W, S):
        """Losses of the curve of these times: on the scoring grid, at every sweep."""
        c, g = curve(tau, W), eval_grid(W)
        return float(loss(np.interp(np.arange(W), g, c[g]), S)), float(loss(c, S))

    out = {}
    for kind in KINDS:
        J = [j for j in plan["jobs"] if j["kind"] == kind]
        sets = {setting(j): {k: j[k] for k in ("K", "R", "lr")} for j in J}
        data, files = {}, {}
        rows, bad = {s: [] for s in sets}, {name(j): failed(models, j) for j in J if failed(models, j)}
        if bad and plan["stage"] != 1:
            raise SystemExit(f"training diverged after the search: {bad}")
        bad = {setting(j): failed(models, j) for j in J if failed(models, j)}
        for s in (s for s in sets if s not in bad):
            for sp in sorted({j["split"] for j in J}):
                G = [j for j in J if setting(j) == s and j["split"] == sp]
                for cell in G[0]["cells"]:
                    T, h, L, W = cell
                    tau = [read_tau(models, j, cell) for j in G]
                    ref = tr[T, h, L][1]
                    ref = ref[2048:] if plan["stage"] == 1 else ref
                    S = curve(ref, W)
                    v, w = both(np.concatenate(tau), W, S)
                    data.setdefault(s, []).append((T, h, L, W, tau, ref))
                    for f in (Path(models) / f"{kind}_rollout" / name(j) / f"tau_T{T}_h{h}_L{L}.npz" for j in G):
                        files[str(f.relative_to(models))] = sha(f)
                    rows[s].append(dict(split=sp, T=T, h=h, L=L, loss=v, every_sweep=w, by_seed=[both(t, W, S)[0] for t in tau], left_at_W=float(np.mean(np.concatenate(tau) > W)),
                                        median=float(np.median(np.concatenate(tau))), median_true=float(np.median(ref))))
        if plan["stage"] == 1:
            score = {s: float(np.mean([r["loss"] for r in rows[s]])) for s in sets if s not in bad}
            two = ranked(score)[:2]
            if len(two) < 2:
                raise SystemExit(f"{kind}: fewer than two settings trained: {bad}")
            low = {K: min([v for s, v in score.items() if sets[s]["K"] == K], default=None) for K in (1, 2, 4)}
            if low[2] is None or low[4] is None:
                raise SystemExit(f"{kind}: no setting of K = 2 or of K = 4 trained: {bad}")
            out[kind] = dict(score=score, two=[sets[s] for s in two], best_by_K=low, memory_variant=low[2] - low[4] > MEMORY, diverged=bad, rows=rows,
                             score_every_sweep={s: float(np.mean([r["every_sweep"] for r in rows[s]])) for s in score},
                             stability=stability(1, sets, ranked(score), data, loss, eval_grid))
        else:
            order = [setting(g) for g in plan["choice"][kind]["two"]]
            pick = lambda sc: order[1] if sc[order[0]] - sc[order[1]] >= TIE else order[0]
            score = {s: balanced(rows[s]) for s in order}
            nested = {}
            for h in (0.14, 0.18, 0.24, 0.36):
                sc = {s: balanced(rows[s], h) for s in order}
                c = pick(sc)
                nested[str(h)] = dict(chosen=c, score_other_fields=sc, loss=float(np.mean([r["loss"] for r in rows[c] if r["h"] == h and r["L"] >= 48])))
            out[kind] = dict(score=score, setting=sets[pick(score)], nested=nested, rows=rows,
                             score_every_sweep={s: balanced(rows[s], key="every_sweep") for s in order},
                             stability=stability(2, sets, order, data, loss, eval_grid))
        out[kind].update(tau_sha256=files, trained_on={name(j): json.loads((Path(models) / kind / name(j) / "env.json").read_text()).get("host") for j in J})
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    p.add_argument("stage", type=int, choices=(1, 2, 3))
    p.add_argument("out")
    p.add_argument("--choice")
    p = sub.add_parser("run")
    for k in ("plan", "pack", "models"):
        p.add_argument(k)
    p.add_argument("--part", required=True)
    p.add_argument("--git", required=True)
    p = sub.add_parser("choose")
    for k in ("plan", "models", "out"):
        p.add_argument(k)
    a = ap.parse_args()
    if a.what == "run":
        return run(json.loads(Path(a.plan).read_text()), a.pack, a.models, a.part, a.git)
    tr = truth()
    if a.what == "plan":
        ch = json.loads(Path(a.choice).read_text()) if a.choice else None
        if (ch["stage"] if ch else 0) != a.stage - 1:
            raise SystemExit("the choice file is not that of the stage before")
        if ch and ch.get("scoring") != SCORING:
            raise SystemExit("the choice file was made with another scoring")
        c = {k: {q: ch["choice"][k][q] for q in ("two", "setting") if q in ch["choice"][k]} for k in KINDS} if ch else None
        if ch and any(ch["choice"][k].get("memory_variant") for k in KINDS):
            raise SystemExit("K = 4 is better than K = 2 by more than 0.01: the memory variant is to be tried first")
        rec = dict(stage=a.stage, choice=c, choice_sha256=sha(a.choice) if a.choice else None, jobs=jobs(a.stage, c, {k: v[0] for k, v in tr.items()}))
    else:
        import d6_design as dd
        pl = json.loads(Path(a.plan).read_text())
        if pl["stage"] == 3:
            raise SystemExit("nothing is chosen in stage 3")
        if json.loads(json.dumps(jobs(pl["stage"], pl["choice"], {k: v[0] for k, v in tr.items()}))) != pl["jobs"]:
            raise SystemExit("the plan is not the one this code makes")
        rec = dict(stage=pl["stage"], scoring=SCORING, sha256=dict(search=sha(__file__), d6_design=sha(dd.__file__), plan=sha(a.plan)), provenance=provenance(a.models, pl), choice=choose(pl, a.models, tr, dd.loss, dd.curve, dd.eval_grid))
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
