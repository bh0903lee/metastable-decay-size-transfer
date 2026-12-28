"""Checks of verdict.py, runstore.py and component.cpp on synthetic input. Usage: test_verdict.py BUILD_DIR (new)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runstore                                                 # noqa: E402
import verdict as V                                             # noqa: E402

b = Path(sys.argv[1]).resolve()
b.mkdir(parents=True)
rng = np.random.default_rng(3)
so = b / "libcomponent.so"
V.build(so)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


def slow(f, reg):
    """Component by labelling a 3 x 3 tiling, read in the middle copy."""
    B = len(f)
    lab, _ = ndimage.label(np.tile(f, (3, 3)) > 0)
    best = (0, 0, 0)
    for y, x in np.argwhere(reg & (f > 0)):
        seen = np.zeros((B, B), bool)                           # grow until closed under the periodic images
        seen[y, x] = True
        while True:
            q = np.isin(lab, np.unique(lab[np.tile(seen, (3, 3))])) & (np.tile(f, (3, 3)) > 0)
            new = q.reshape(3, B, 3, B).any((0, 2))
            if (new == seen).all():
                break
            seen = new
        best = max(best, (int(f[seen].sum()), int(seen.sum()), int((f[seen] == 4).sum())))
    return best


for B, p in ((8, 0.35), (12, 0.5), (16, 0.6)):
    f = (rng.integers(1, 5, (200, B, B)) * (rng.random((200, B, B)) < p)).astype(np.uint8)
    reg = np.zeros((B, B), bool)
    reg[B // 2 - 1:B // 2 + 2, B // 2 - 1:B // 2 + 1] = True
    check("component", (V.component(so, f, reg, 4) == [slow(x, reg) for x in f]).all(), f"B={B}")
check("planted", [int(V.planted(24, r).sum()) for r in (2, 3, 4)] == [13, 29, 49] and V.planted(24, 2).shape == (12, 12))

# rows: event at the right sweep, fields after the verdict never read
L, r, n, K = 24, 4, 300, 20
ex, side = rng.integers(1, K + 2, n), rng.choice([-1, 1], n)
bl = rng.integers(0, 3, (n, K, 12, 12)).astype(np.uint8)
bl[np.arange(K)[None] >= ex[:, None] - 1] = 255                 # sweep t is stored at t - 1; undecided for t < exit
J, F, E = V.rows_of(bl, side, ex, L, r, so)
check("rows", len(J) == ex.sum() and (np.bincount(J) == ex).all() and (E > 0).sum() == n)
last = np.cumsum(ex) - 1
check("events", (E[last] == np.where(side > 0, 1, 2)).all() and (F[last - ex + 1] == V.component(so, V.planted(L, r)[None], V.planted(L, r) > 0)).all())
k = int(np.flatnonzero(ex > 5)[0])
check("order in time", (F[J == k][1:] == V.component(so, bl[k, :ex[k] - 1], V.planted(L, r) > 0)).all())

# ---- a process with a known law: a random walk of the component size with hazards of both events
cells = np.array(sorted((T, h, L, r) for T, h in V.CONDS for L in (24, 48) for r in (3, 6) if V.plan.disk_allowed(r, L, 2)), float)


def hazard(a, A0):
    return 0.25 / (1 + np.exp(-8 * (a / A0 - 1.6))), 0.4 / (1 + np.exp(12 * (a / A0 - 0.45)))


def walk():
    out = dict(cell=[], j=[], a=[], event=[], truth=[])
    for i, (T, h, L, r) in enumerate(cells):
        A0 = 4 * round(np.pi * r * r)
        a, live = np.full(V.NPAR, A0 / 4), np.ones(V.NPAR, bool)
        while live.any():
            j = np.flatnonzero(live)
            g, s = hazard(a[j], A0)
            u = rng.random(len(j))
            e = np.where(u < g, 1, np.where(u < g + s, 2, 0))
            for k, q in (("cell", np.full(len(j), i)), ("j", j), ("a", a[j].copy()), ("event", e), ("truth", g)):
                out[k].append(q)
            live[j[e > 0]] = False
            a = np.maximum(1, np.round(a + (0.1 + h) * r * 2 + 1.5 * r * rng.standard_normal(V.NPAR)))
    z = {k: np.concatenate(q) for k, q in out.items()}
    z["blocks"], z["full"] = np.ceil(z["a"] / 3).astype(int), (z["a"] // 5).astype(int)
    return dict(z, cells=cells, j=z["j"].astype(np.int16), content=np.array(["synthetic"]))


z = walk()
everyone = np.ones((len(cells), V.NPAR), bool)
g = V.groups(z, z["truth"], everyone)
check("true hazards pass", all(q["ok"] for q in g) and max(abs(q["d"]) for q in g) < 0.04, f"{max(abs(q['d']) for q in g):.4f}")
check("sizes pooled", len(g) == 16 and {q["n"] for q in g if q["r"] == 3} == {2 * V.NPAR})
bad = V.groups(z, z["truth"] + 0.02, everyone)
check("biased hazards fail", all(q["ok"] == (q["d"] - 2 * q["se"] <= 0.05) for q in bad) and sum(not q["ok"] for q in bad) > 4,
      " ".join(f"{q['d']:.2f}" for q in bad))
check("group sums by hand", abs(next(q for q in V.groups(z, z["truth"], everyone & (np.arange(V.NPAR) < 2)) if q["T"] == 1.8 and q["h"] == 0.14 and q["r"] == 3)["d"]
      - np.mean([z["truth"][(z["j"] == j) & (z["cell"] == i)].sum() - (z["event"][(z["j"] == j) & (z["cell"] == i)] == 1).sum()
                 for i in np.flatnonzero((cells[:, 0] == 1.8) & (cells[:, 1] == 0.14) & (cells[:, 3] == 3)) for j in (0, 1)])) < 1e-9)

# ---- training: resume, checkpoints, left-out fold
V.CFG.update(max_epochs=6, batch=4096)
out = b / "a"
out.mkdir()
save = lambda d, q: np.savez(d / "features.npz", code=np.array(json.dumps(V.code_sha(), sort_keys=True)), **q)
save(out, z)
env = dict(code=dict(test="x"))
sp, k, P = V.one_run((out, "H14", 1, env))
R = out / "runs/H14_fold1"
man = json.loads((R / "data_manifest.json").read_text())
check("folds", man["fit_folds"] == [0, 3] and man["stop_fold"] == 2 and all(c[1] != 0.14 and c[2] <= 32 for c in man["cells"]))
check("files", len(list((R / "checkpoints").iterdir())) == 6 and len((R / "metrics.jsonl").read_text().splitlines()) == 6
      and all(runstore.sha(R / l.split()[1]) == l.split()[0] for l in (R / "SHA256SUMS").read_text().splitlines()))
h = [json.loads(l)["stop_nll"] for l in (R / "metrics.jsonl").read_text().splitlines()]
check("best epoch", json.loads((R / "best.json").read_text())["epoch"] == int(np.argmin(h)), str(np.round(h, 4)))

ok = np.array([V.in_split("H14", T, h_, int(L)) for T, h_, L, _ in cells])[z["cell"]]
fold = z["j"] // 512
xy = [q for m in (ok & ((fold == 0) | (fold == 3)), ok & (fold == 2)) for q in
      (V.inputs(cells, *(z[c][m] for c in ("cell", "a", "blocks", "full"))), z["event"][m])]
cfg = json.loads((R / "config.json").read_text())
make = lambda name: runstore.Run(b / name, cfg, man, env)
check("pause", V.train(make("cut"), *xy, cfg, stop_after=3) is None)
torch.manual_seed(999)
m2 = V.train(make("cut"), *xy, cfg)
same = lambda p, q: all((x == y).all() for x, y in zip(p.values(), q.values()))
A_, B_ = (torch.load(x / "checkpoints/epoch_0005.pt", weights_only=False) for x in (R, b / "cut"))
check("resumed run equals the unbroken one", same(A_["model"], B_["model"]) and [q["stop_nll"] for q in B_["history"]] == h)
X = V.inputs(cells, *(z[c] for c in ("cell", "a", "blocks", "full")))
check("reloaded layer gives the same output", (V.prob(m2, X)[:, 1].astype(np.float32) == P).all())


def raised(kind, f, *x):
    try:
        f(*x)
    except kind:
        return True
    return False


check("no overwriting", raised(FileExistsError, make("cut").save, 5, {}, []))
check("same run accepted", not raised(SystemExit, runstore.Run, b / "cut", cfg, man, env))
check("other config refused", raised(SystemExit, runstore.Run, b / "cut", dict(cfg, lr=1.0), man, env))
check("other data refused", raised(SystemExit, runstore.Run, b / "cut", cfg, dict(man, stop_fold=9), env))
check("other code refused", raised(SystemExit, runstore.Run, b / "cut", cfg, man, dict(code=dict(test="y"))))
(b / "cut/metrics.jsonl").write_text("")                        # lost with the last write: rebuilt from the checkpoint
V.train(make("cut"), *xy, cfg)
check("metrics rebuilt", len((b / "cut/metrics.jsonl").read_text().splitlines()) == 6)

# a stopping fold whose loss turns up again: best epoch, halved rate, early stop, resume with the schedule
x0 = np.zeros((4000, 7), np.float32)
x0[:, 0] = rng.standard_normal(4000)
y0, y1 = (x0[:, 0] > 0).astype(int), ((x0[:, 0] > 0) ^ (rng.random(4000) < 0.3)).astype(int)
c2 = dict(cfg, batch=500, max_epochs=60, stop_patience=8, lr_patience=2, seed=5)
m3 = V.train(runstore.Run(b / "up", c2, man, env), x0, y0, x0, y1, c2)
H = [json.loads(l) for l in (b / "up/metrics.jsonl").read_text().splitlines()]
i = int(np.argmin([q["stop_nll"] for q in H]))
best = torch.load(b / f"up/checkpoints/epoch_{i:04d}.pt", weights_only=False)["model"]
check("early stop after the patience", len(H) == i + 1 + 8 < 60 and json.loads((b / "up/best.json").read_text())["epoch"] == i, f"best {i} of {len(H)}")
check("weights of the best epoch", same(m3.state_dict(), best))
want, bad, lr, low = [], 0, c2["lr"], float("inf")              # the schedule by hand: halve after more than 2 bad epochs
for q in H:
    want.append(lr)
    bad, low = (0, q["stop_nll"]) if q["stop_nll"] < low else (bad + 1, low)
    if bad > 2:
        lr, bad = lr / 2, 0
check("learning rate", np.allclose([q["lr"] for q in H], want) and want[-1] < c2["lr"])
V.train(runstore.Run(b / "up2", c2, man, env), x0, y0, x0, y1, c2, stop_after=i + 3)
V.train(runstore.Run(b / "up2", c2, man, env), x0, y0, x0, y1, c2)
check("resume keeps the schedule", [json.loads(l)["lr"] for l in (b / "up2/metrics.jsonl").read_text().splitlines()] == want)

z2 = {k_: v.copy() for k_, v in z.items()}                      # fold 1 and the cells outside the split are changed
w = (fold == 1) | ~ok
z2["event"][w], z2["a"][w] = 0, z2["a"][w] * 3
out2 = b / "b"
out2.mkdir()
save(out2, z2)
V.one_run((out2, "H14", 1, env))
B_ = torch.load(out2 / "runs/H14_fold1/checkpoints/epoch_0005.pt", weights_only=False)
check("no leak from the left-out fold or other cells", same(A_["model"], B_["model"]))

# ---- judgement with the layer fitted long enough
V.CFG.update(max_epochs=40, stop_patience=8)
shutil.rmtree(out)
out.mkdir()
save(out, z)
P = {sp: [V.one_run((out, sp, k, env))[2] for k in range(4)] for sp in ("F",)}
V.SPLITS, full = ("F",), V.SPLITS
J_ = V.judge(z, P)["F"]
check("fitted layer passes", J_["passed"] and J_["n_groups"] == 16, f"max |d| {max(abs(q['d']) for q in J_['groups']):.4f}")
bad = [P["F"][0] * 0, *P["F"][1:]]
d0, d1 = J_["groups"][0], V.judge(z, dict(F=bad))["F"]["groups"][0]
check("each parent by the layer that never saw it", d1["predicted"] < d0["predicted"] * 0.85)
# every parent by the layer of its own fold; outside cells by the mean of the four
pk = [np.where(z["j"] // 512 == k, 0.0, 1.0).astype(np.float32) for k in range(4)]
check("left-out fold's layer", max(q["predicted"] for q in V.judge(z, dict(F=pk))["F"]["groups"]) == 0)
V.SPLITS = ("H14",)
Q = V.judge(z, dict(H14=[np.full(len(z["j"]), k, np.float32) for k in (0, 0, 0, 4)]))["H14"]
n_sweeps = np.bincount(z["cell"], minlength=len(cells)) / V.NPAR
check("outside cells by the mean layer", all(abs(q["predicted"] - np.mean([n_sweeps[i] for i in range(len(cells)) if tuple(cells[i][[0, 1, 3]])
      == (q["T"], q["h"], q["r"])])) < 1e-6 for q in Q["outside"]))

# the rule itself: 100 parents per group with d and its standard error known
def rule(d, spread):
    e = np.tile([-1.0, 1.0], V.NPAR // 2) * spread
    w = dict(cells=cells[:1], cell=np.zeros(V.NPAR, int), j=np.arange(V.NPAR), event=np.zeros(V.NPAR, int))
    q = V.groups(w, d + e, np.ones((1, V.NPAR), bool))[0]
    assert abs(q["d"] - d) < 1e-12 and abs(q["se"] - spread / V.NPAR ** 0.5) < 1e-3 * q["se"] + 1e-15
    return q["ok"], q["over"]


s1 = 0.01 * V.NPAR ** 0.5                                       # standard error 0.01
check("rule", [rule(*q) for q in ((0.069, s1), (0.071, s1), (-0.069, s1), (-0.071, s1), (0.049, 0.0), (-0.3, s1))]
      == [(True, True), (False, True), (True, True), (False, True), (True, False), (False, True)])
V.SPLITS = ("F",)
t1 = z["truth"] + np.where((cells[z["cell"]][:, [0, 1, 3]] == [1.8, 0.14, 3]).all(1), 0.2, 0)
Q = V.judge(z, dict(F=[t1] * 4))["F"]
check("one bad group fails the layer", sum(not q["ok"] for q in Q["groups"]) == 1 and not Q["passed"] and V.judge(z, dict(F=[z["truth"]] * 4))["F"]["passed"])
V.SPLITS = ("H14", "S")
Q = V.judge(z, dict(H14=[z["truth"]] * 4, S=[z["truth"]] * 4))
check("outside cells", {q["h"] for q in Q["H14"]["outside"]} == {0.14} and {q["n"] for q in Q["S"]["outside"]} == {V.NPAR}
      and {q["h"] for q in Q["H14"]["groups"]} == {0.18, 0.24, 0.36})

# ---- a file in the format of the runner, and the inputs
K, L, r, n = 6, 24, 4, V.NPAR
ex, side = rng.integers(1, K + 2, n).astype(np.int32), rng.choice([-1, 1], n).astype(np.int32)
bl = np.full((n, K, 12, 12), 255, np.uint8)
for t in range(1, K + 1):
    bl[ex > t, t - 1] = rng.integers(0, 5, ((ex > t).sum(), 12, 12))
spec = dict(kind="disk", exp="A", role="dev", prep="aligned", T=1.8, h=-0.24, L=L, r=r, grow_mult=2, j0=0, block_times=list(range(1, K + 1)))
arr = dict(side=side, exit_sweep=ex, prep_M=np.full(n, L * L, np.int32), blocks=bl)
V.lib.save_npz(b / "disk.npz", arr, dict(spec=spec))
key, j, F, e, _ = V.one_file((str(b / "disk.npz"), so))
reg = np.array([[((2 * x + a - 12) ** 2 + (2 * y + c_ - 12) ** 2 <= 16) for a in (0, 1) for c_ in (0, 1)] for y in range(12) for x in range(12)])
check("planted disk by hand", (reg.sum(1).reshape(12, 12) == V.planted(L, r)).all())
for q in (0, 700, 2047):
    want = [slow(reg.sum(1).reshape(12, 12), reg.any(1).reshape(12, 12))] + [slow(bl[q, t - 1], reg.any(1).reshape(12, 12)) for t in range(1, ex[q])]
    check("file reader", key == (1.8, 0.24, 24, 4) and (F[j == q] == want).all() and (e[j == q] == [0] * (ex[q] - 1) + [1 if side[q] > 0 else 2]).all())
V.lib.save_npz(b / "disk2.npz", dict(arr, prep_M=arr["prep_M"] - 2), dict(spec=spec))
check("other start refused", raised(SystemExit, V.one_file, (str(b / "disk2.npz"), so)))
x = V.inputs(np.array([(1.8, 0.24, 24, 4), (2.0, 0.36, 24, 3)]), np.array([0, 1]), np.array([100, 50]), np.array([30, 20]), np.array([9, 4]))
check("inputs", np.allclose(x, [[np.log(101), 100 / 200, 30, 9, np.log(4), 1 / 1.8, np.log(0.24)], [np.log(51), 50 / 112, 20, 4, np.log(3), 0.5, np.log(0.36)]]))
np.savez(out2 / "features.npz", code=np.array("other"), **z2)
check("rows of other code refused", raised(SystemExit, V.features, out2, 1))
print("all ok")
