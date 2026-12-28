"""Checks of search.py: the job lists, reading of the runs, scores and choices on made-up runs. Usage: test_search.py BUILD_DIR (new)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "a_dev")]
import runstore                                                 # noqa: E402
import search as S                                              # noqa: E402
from d6_design import eval_grid                                  # noqa: E402

b = Path(sys.argv[1]).resolve()
b.mkdir(parents=True)
W0 = 100
S.BOOT = 20
CELLS = [(T, h, L) for T in (1.8, 2.0) for h in (0.14, 0.18, 0.24, 0.36) for L in (24, 32, 48, 64)]
W = dict.fromkeys(CELLS, W0)
curve = lambda t, w: np.array([(t > s).mean() for s in range(w)])
loss = lambda c, s: np.abs(c - s).sum() / s.sum()
# truth: everyone reverses at 50 in block 1 and at 40 in block 0
choose = lambda p, m, tr: S.choose(p, m, tr, loss, curve, eval_grid)
tr = {c: (W0, np.r_[np.full(2048, 40), np.full(2048, 50)]) for c in CELLS}


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


def fake(models, j, tau):
    d, r = models / j["kind"] / S.name(j), models / f"{j['kind']}_rollout" / S.name(j)
    (d / "checkpoints").mkdir(parents=True)
    r.mkdir(parents=True)
    (d / "checkpoints/e.pt").write_text(S.name(j) + j["kind"])
    best = dict(file="checkpoints/e.pt", epoch=0, sha256=runstore.sha(d / "checkpoints/e.pt"))
    runstore.put_json(d / "best.json", best)
    runstore.put_json(d / "config.json", dict({k: j[k] for k in ("kind", "split", "K", "R", "lr")}, seed=20261220 + j["seed"], patience=5))
    runstore.put_json(d / "data_manifest.json", dict(pack_sha256="p"))
    runstore.put_json(d / "env.json", dict(code=dict(a="1"), host="n1"))
    runstore.put_json(r / "rollout.json", dict(best=best, n=S.N, seed=j["seed"], code=dict(b="2")))
    for T, h, L, w in j["cells"]:
        t = np.full(S.N, tau(j, T, h, L))
        np.savez(r / f"tau_T{T}_h{h}_L{L}.npz", tau=np.where(t > w, -1, t), W=w, T=T, h=h, L=L)


def cell(f):
    T, h, L = f.stem.split("_")[1:]
    return float(T[1:]), float(h[1:]), int(L[1:])


p1 = dict(stage=1, jobs=S.jobs(1, None, W))
check("stage 1 jobs", len(p1["jobs"]) == 24 and len({(j["kind"], S.name(j)) for j in p1["jobs"]}) == 24
      and all(j["split"] == "S" and len(j["cells"]) == 16 and {c[2] for c in j["cells"]} == {24, 32} for j in p1["jobs"]))
# reversal at 50 + e gives the loss |e| / 50 (51 sweeps of S = 1 for tau = 50 are sweeps 0..49)
err = {("cnn", 1, 2, 3e-4): 4, ("cnn", 4, 4, 1e-3): 2, ("cnn", 2, 4, 1e-3): 3, ("attention", 2, 2, 1e-3): 1, ("attention", 4, 2, 3e-4): -2}
fake1 = lambda j, T, h, L: 50 + err.get((j["kind"], j["K"], j["R"], j["lr"]), 9) * (2 if L == 32 else 0)
for j in p1["jobs"]:
    fake(b / "m1", j, fake1)
check("provenance", S.provenance(b / "m1", p1) == dict(train=dict(code=dict(a="1"), pack_sha256="p", config=dict(patience=5)), rollout=dict(b="2")))


def refused(path, **new):
    """One file of one run is changed: provenance must refuse, and accept again when it is put back."""
    old = path.read_text()
    path.write_text(json.dumps(dict(json.loads(old), **new)))
    try:
        S.provenance(b / "m1", p1)
        bad = False
    except SystemExit:
        bad = True
    path.write_text(old)
    S.provenance(b / "m1", p1)
    return bad


j0 = p1["jobs"][3]
d0, r0 = b / "m1/cnn" / S.name(j0), b / "m1/cnn_rollout" / S.name(j0)
check("mixed runs refused", refused(d0 / "config.json", seed=1) and refused(d0 / "config.json", patience=6) and refused(d0 / "env.json", code={})
      and refused(d0 / "data_manifest.json", pack_sha256="q") and refused(r0 / "rollout.json", seed=1) and refused(r0 / "rollout.json", code={}))
calls, real = [], S.subprocess.run
S.subprocess.run = lambda c, **k: calls.append([str(x) for x in c])
p2_ = S.jobs(2, {k: dict(two=[S.GRID[0], S.GRID[7]]) for k in S.KINDS}, W)
S.run(dict(jobs=p2_), "PACK", b / "m3", "1/5", "g")
S.subprocess.run = real
want = p2_[1::5]
arg = lambda c, k: c[c.index(k) + 1]
check("commands", len(calls) == 2 * len(want) and {j["seed"] for j in want} == {0, 1, 2}
      and all(arg(t, "--seed") == arg(r, "--seed") == str(j["seed"]) and (arg(t, "--kind"), arg(t, "--split"), arg(t, "--K"), arg(t, "--R"), float(arg(t, "--lr")))
              == (j["kind"], j["split"], str(j["K"]), str(j["R"]), j["lr"]) and arg(r, "--n") == "4096" for j, t, r in zip(want, calls[::2], calls[1::2])))
check("parts", sorted(S.name(j) + j["kind"] for i in range(5) for j in p2_[i::5]) == sorted(S.name(j) + j["kind"] for j in p2_))
c1 = choose(p1, b / "m1", tr)
check("stage 1 scores", abs(c1["cnn"]["score"]["K4_R4_lr0.001"] - 2 / 50) < 1e-12 and abs(c1["cnn"]["score"]["K1_R2_lr0.0003"] - 4 / 50) < 1e-12)
check("stage 1 choice", c1["cnn"]["two"] == [dict(K=4, R=4, lr=1e-3), dict(K=2, R=4, lr=1e-3)] and c1["cnn"]["memory_variant"]
      and c1["attention"]["two"] == [dict(K=2, R=2, lr=1e-3), dict(K=4, R=2, lr=3e-4)] and not c1["attention"]["memory_variant"])
never = [r for r in choose(dict(stage=1, jobs=[j for j in p1["jobs"]]), b / "m1", tr)["cnn"]["rows"]["K1_R2_lr0.001"]]
check("no reversal in this fixture", all(r["left_at_W"] == 0 for r in never))
j9 = next(j for j in p1["jobs"] if j["kind"] == "cnn" and (j["K"], j["R"], j["lr"]) == (1, 2, 1e-3))
for f in (b / "m1/cnn_rollout" / S.name(j9)).glob("tau_*.npz"):
    np.savez(f, tau=np.r_[np.full(S.N // 2, -1), np.full(S.N // 2, 50)], W=W0, **dict(zip("ThL", cell(f))))
(b / "m1/cnn/S_K2_R2_lr0.0003_s0/failed.json").write_text(json.dumps(dict(reason="x")))
q = choose(p1, b / "m1", tr)["cnn"]
r = q["rows"]["K1_R2_lr0.001"][0]
check("parents without a reversal stay in the curve", r["left_at_W"] == 0.5 and abs(r["loss"] - 0.5 * 50 / 50) < 1e-12, str(r["loss"]))
check("a diverged setting is left out", "K2_R2_lr0.0003" not in q["score"] and q["diverged"] == {"K2_R2_lr0.0003": "x"} and q["two"] == c1["cnn"]["two"])
ch = {k: dict(two=c1[k]["two"]) for k in S.KINDS}
p2 = dict(stage=2, choice=ch, jobs=S.jobs(2, ch, W))
check("stage 2 jobs", len(p2["jobs"]) == 48 and len({(j["kind"], S.name(j)) for j in p2["jobs"]}) == 48
      and all({c[1] for c in j["cells"]} == {dict(H14=.14, H18=.18, H24=.24, H36=.36)[j["split"]]} and len(j["cells"]) == 8 for j in p2["jobs"]))


def fake2(j, T, h, L):
    """cnn: the second setting wins only through h = 0.36; attention: the second is better by less than 0.01. Truth at 45 (below)."""
    if L < 48:
        return 90                                               # must not enter the choice
    if j["kind"] == "cnn":
        return 45 + ((10 if h == 0.36 else 4) if j["K"] == 4 else (0 if h == 0.36 else 5))
    return 45 + (3 if j["K"] == 2 else 3 - (h == 0.14))


tr2 = {c: (W0, np.full(4096, 45)) for c in CELLS}
for j in p2["jobs"]:
    fake(b / "m2", j, fake2)
c2 = choose(p2, b / "m2", tr2)
q = c2["cnn"]
# cnn: K4 (first) 4, 4, 4, 10 -> 5.5 / 45; K2 (second) 5, 5, 5, 0 -> 3.75 / 45
check("stage 2 scores", abs(q["score"]["K4_R4_lr0.001"] - 5.5 / 45) < 1e-12 and abs(q["score"]["K2_R4_lr0.001"] - 3.75 / 45) < 1e-12, str(q["score"]))
check("stage 2 choice", q["setting"]["K"] == 2 and c2["attention"]["setting"]["K"] == 2 and q["nested"]["0.36"]["chosen"] == "K4_R4_lr0.001"
      and abs(q["nested"]["0.36"]["loss"] - 10 / 45) < 1e-12 and q["nested"]["0.14"]["chosen"] == "K2_R4_lr0.001")
ch2 = {k: dict(setting=c2[k]["setting"]) for k in S.KINDS}
p3 = S.jobs(3, ch2, W)
check("stage 3 jobs", len(p3) == 12 and sum(j["split"] == "F" and not j["cells"] for j in p3) == 6 and len(S.jobs(1, None, W)) // 2 + 24 + 6 == 42)
(b / "m2/cnn" / S.name(p2["jobs"][0]) / "checkpoints/e.pt").write_text("x")
try:
    choose(p2, b / "m2", tr2)
    check("changed weights refused", False)
except SystemExit as e:
    check("changed weights refused", "was not made by" in str(e))
# the scoring grid: at W = 512 a reversal of everyone at 200 falls between grid points, so a perfect curve has a loss there
W = dict.fromkeys(CELLS, 512)
p4 = dict(stage=1, jobs=S.jobs(1, None, W))
for j in p4["jobs"]:
    fake(b / "m4", j, lambda j, T, h, L: 200 if j["K"] == 1 else 199 if j["K"] == 2 else 220)
g = eval_grid(512)
lo, hi = g[g < 200].max(), g[g >= 200].min()
line = np.interp(np.arange(512), [0, lo, hi, 511], [1, 1, 0, 0])
want = np.abs(line - (np.arange(512) < 200)).sum() / 200
tr4 = {c: (512, np.r_[np.full(2048, 40), np.full(2048, 200)]) for c in CELLS}
c4 = choose(p4, b / "m4", tr4)["cnn"]
r = c4["rows"]["K1_R2_lr0.0003"][0]
check("loss on the scoring grid", want > 0.004 and abs(r["loss"] - want) < 1e-12 and r["every_sweep"] == 0 and r["by_seed"] == [r["loss"]], f"{r['loss']:.6f}")
check("score uses the grid", abs(c4["score"]["K1_R2_lr0.0003"] - want) < 1e-12 and c4["score_every_sweep"]["K1_R2_lr0.0003"] == 0
      and abs(c4["score_every_sweep"]["K2_R2_lr0.0003"] - 1 / 200) < 1e-12)
check("median of the same parents", r["median_true"] == 200)
f4 = b / "m4/cnn_rollout" / S.name(p4["jobs"][0]) / "tau_T1.8_h0.14_L24.npz"
good = dict(np.load(f4))
for what, new in (("a value -2", dict(tau=np.r_[-2, good["tau"][1:]])), ("a value 0", dict(tau=np.r_[0, good["tau"][1:]])), ("a value over W", dict(tau=np.r_[513, good["tau"][1:]])),
                  ("real numbers", dict(tau=good["tau"].astype(float))), ("another T", dict(T=2.0)), ("another h", dict(h=0.18)), ("another L", dict(L=32)), ("another W", dict(W=256))):
    np.savez(f4, **{**good, **new})
    try:
        choose(p4, b / "m4", tr4)
        bad = False
    except SystemExit:
        bad = True
    check(f"refused: {what}", bad)
np.savez(f4, **good)
choose(p4, b / "m4", tr4)

# stage 2 on the same grid: seeds differ, the pooled curve counts
p5 = dict(stage=2, choice=ch, jobs=S.jobs(2, ch, W))
first = {k: S.setting(ch[k]["two"][0]) for k in S.KINDS}
for j in p5["jobs"]:
    fake(b / "m5", j, lambda j, T, h, L: (200 if S.setting(j) == first[j["kind"]] else 220) + 30 * j["seed"])
tr5 = {c: (512, np.full(4096, 200)) for c in CELLS}
c5 = choose(p5, b / "m5", tr5)["cnn"]


def by_hand(ts):
    s = np.mean([np.arange(512) < t for t in ts], 0)
    return np.abs(np.interp(np.arange(512), g, s[g]) - (np.arange(512) < 200)).sum() / 200


v1, v2 = by_hand([200, 230, 260]), by_hand([220, 250, 280])
s1, s2 = (S.setting(x) for x in ch["cnn"]["two"])
check("stage 2 uses the grid and all seeds", abs(c5["score"][s1] - v1) < 1e-12 and abs(c5["score"][s2] - v2) < 1e-12 and abs(v1 - by_hand([200])) > 0.05)
check("nested uses the grid", all(abs(q["loss"] - v1) < 1e-12 and abs(q["score_other_fields"][s2] - v2) < 1e-12 for q in c5["nested"].values()))
check("every sweep differs", abs(c5["score_every_sweep"][s1] - v1) > 1e-4)
check("stage 2 stability", c5["stability"]["share_second_chosen"] == 0 and np.allclose(c5["stability"]["first_minus_second"], v1 - v2))
check("stage 1 stability", c4["stability"]["share_same_two"] == 1 and c4["stability"]["share_memory_variant"] == 0
      and abs(sum(c4["stability"]["share_in_two"].values()) - 2) < 1e-12 and c1["cnn"]["stability"]["share_memory_variant"] == 1)
check("files and nodes recorded", len(c5["tau_sha256"]) == 24 * 8 and set(c5["trained_on"].values()) == {"n1"})
nodes = {}
for i, j in enumerate(p2["jobs"]):
    nodes.setdefault((j["kind"], j["split"], S.setting(j)), set()).add(i % 12 // 4)
check("stage 2: the seeds of a setting and field go to three nodes", all(len(v) == 3 for v in nodes.values()))

# the memory limit: better by 0.008 is not enough. Truth 125, so one sweep is 0.008
W = dict.fromkeys(CELLS, 512)
p6 = dict(stage=1, jobs=S.jobs(1, None, W))
for j in p6["jobs"]:
    fake(b / "m6", j, lambda j, T, h, L: {1: 150, 2: 130, 4: 129}[j["K"]])
c6 = S.choose(p6, b / "m6", {c: (512, np.full(4096, 125)) for c in CELLS}, loss, curve, np.arange)["cnn"]
check("memory limit", 0 < c6["best_by_K"][2] - c6["best_by_K"][4] < 0.01 and not c6["memory_variant"])


def call(*a):
    old, sys.argv = sys.argv, ["search.py", *map(str, a)]
    try:
        S.main()
        return True
    except SystemExit:
        return False
    finally:
        sys.argv = old


S.truth = lambda: tr4
check("main: plan and choose", call("plan", 1, b / "p1.json") and call("choose", b / "p1.json", b / "m4", b / "c1.json"))
got = json.loads((b / "c1.json").read_text())
check("main: same scores", got["choice"]["cnn"]["score"] == c4["score"] and got["sha256"]["plan"] == S.sha(b / "p1.json"))
check("main: plan 2", call("plan", 2, b / "p2.json", "--choice", b / "c1.json") and json.loads((b / "p2.json").read_text())["choice_sha256"] == S.sha(b / "c1.json"))
(b / "old.json").write_text(json.dumps({k: v for k, v in got.items() if k != "scoring"}))
check("main: a choice of the old scoring is refused", not call("plan", 2, b / "p2b.json", "--choice", b / "old.json"))
bad = json.loads((b / "p1.json").read_text())
bad["jobs"][0]["cells"].pop()
(b / "bad.json").write_text(json.dumps(bad))
check("main: another plan is refused", not call("choose", b / "bad.json", b / "m4", b / "c2.json"))
print("all ok")
