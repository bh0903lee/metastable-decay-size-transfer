"""Checks of classical.py and nucgrow.cpp on synthetic input; prints no candidate loss on development data.
Usage (repository root, python): test_classical.py BUILD_DIR   (BUILD_DIR must be new)"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classical as C                                           # noqa: E402

b = Path(sys.argv[1])
b.mkdir(parents=True)
(b / "candidate_spec.md").write_text("candidate specification (test)")   # stand-in for the specification document
os.environ["CANDIDATE_SPEC_PATH"] = str(b / "candidate_spec.md")
sim = C.Sim(b, 8)
rng = np.random.default_rng(1)


def check(name, ok, info=""):
    print("ok  " if ok else "FAIL", name, info, flush=True)
    if not ok:
        raise SystemExit(1)


def brute(L, G, I, v, r0, n, end=400, count=False):
    """Independent reference: time stepping of disc radii on the same grid, continuous time resolved to dt."""
    out, kept = [], []
    xy = (np.arange(G) + 0.5) * L / G
    X, Y = np.meshgrid(xy, xy)
    for _ in range(n):
        m = rng.poisson(I * L * L * end)
        tn = np.sort(rng.uniform(0, end, m))
        px, py = rng.uniform(0, L, m), rng.uniform(0, L, m)
        T, keep = np.full((G, G), np.inf), []
        for t, x, y in zip(tn, px, py):
            f = lambda a, c: np.minimum(np.abs(a - c), L - np.abs(a - c))
            if any(f(x, q[1]) ** 2 + f(y, q[2]) ** 2 <= (r0 + v * (t - q[0])) ** 2 for q in keep):
                continue
            keep.append((t, x, y))
            T = np.minimum(T, t + np.maximum(0, np.hypot(f(X, x), f(Y, y)) - r0) / v)
            if t > np.sort(T.ravel())[(G * G + 1) // 2 - 1]:
                break
        out.append(np.sort(T.ravel())[(G * G + 1) // 2 - 1])
        kept.append(sum(k[0] <= out[-1] for k in keep))  # the last one may finish at its birth
    return (np.array(out), np.array(kept)) if count else np.array(out)


a = sim(32, 1e-4, 0.2, 2.0, 2000, 32, 7)
check("scaling", np.allclose(sim(32, 3e-4, 0.6, 2.0, 2000, 32, 7) * 3, a, rtol=1e-4))
check("repeat", (sim(32, 1e-4, 0.2, 2.0, 2000, 32, 7) == a).all())
r = brute(32, 32, 1e-4, 0.2, 2.0, 1000)
z = (a.mean() - r.mean()) / np.hypot(a.std() / 2000 ** .5, r.std() / 1000 ** .5)
z2 = (a.std() - r.std()) / np.hypot(a.std() / 4000 ** .5, r.std() / 2000 ** .5)
check("independent simulation", abs(z) < 4 and abs(z2) < 5, f"z mean {z:.2f} z sd {z2:.2f}")
x = sim(32, 1e-8, 0.5, 2.0, 20000, 32, 8)
w, grow = 1 / (1e-8 * 1024), (32 / np.sqrt(2 * np.pi) - 2) / 0.5
check("single droplet limit", abs(x.mean() / w - 1) < 0.03 and abs(x.min() - grow) < 0.02 * w, f"{x.mean() / w:.4f}")
y = sim(256, 1e-3, 0.3, 1.0, 200, 256, 9)
check("KJMA limit", abs(np.median(y) / C.kjma_time(1e-3, 0.3, 1.0) - 1) < 0.03, f"{np.median(y) / C.kjma_time(1e-3, 0.3, 1.0):.4f}")
c64, c32 = (sim(64, 1e-4, 0.2, 2.0, 4000, G, 10) for G in (64, 32))
check("grid 32 against 64", abs(c32 - c64).max() < 64 / 32 / 0.2 and abs(c32.mean() / c64.mean() - 1) < 0.01,
      f"{c32.mean() / c64.mean():.4f}")

p, q = [np.sort(rng.integers(5, 60, 400)) for _ in "ab"], [np.sort(rng.integers(20, 90, 400)) for _ in "ab"]
w = [0.3, 1.1]
D = [i - j for i, j in zip(p, q)]
val = [sum(k * np.abs(d + t).mean() for k, d in zip(w, D)) for t in range(0, 41)]
t = C.best_shift(D, w, 40)
check("best shift", abs(val[t] - min(val)) < 1e-12)
W = 128
u, s = (np.sort(rng.integers(1, 129, 4096)) for _ in "ab")
check("loss from sorted times", abs(np.abs(u - s).mean() / C.dd.curve(s, W).sum() - C.dd.loss(C.dd.curve(u, W), C.dd.curve(s, W))) < 1e-12)
for q, m in ((0.75, 1000), (0.5, 1.5)):                          # the second is a strong field: p is far from the rate
    n = C.rate_after(np.ceil(rng.exponential(m, 400000)).astype(np.int64), 2, q)
    check("rate", abs(n[1] * 4 * m - 1) < 0.02, f"{n[1] * 4 * m:.4f}")
f = ["a", "b", "c"]
check("pick", C.pick(f, dict(a=.105, b=.1, c=.2)) == "a" and C.pick(f, dict(a=.115, b=.1, c=.1)) == "b")
check("targets", len(C.targets("F")) == 88 and len(C.targets("S")) == 16 and all(len(C.targets(k)) == 8 for k in C.FIELDS))
check("split leaves the field out", not any(C.in_split("H14", T, 0.14, L) for T in (1.8, 2.0) for L in (24, 32))
      and not C.in_split("S", 1.8, 0.18, 48) and C.in_split("H14", 2.0, 0.36, 32))
for I, L in ((1e-6, 64), (1e-3, 64), (1e-1, 64)):
    t0 = time.time()
    _, used = sim(L, I, 1.0, 1.5, 4096, 32, 3, count=True)
    print(f"time I={I} {time.time() - t0:.3f} s, nuclei {used.mean():.1f}")

# many overlapping nuclei: dropping the covered ones and the exact middle point, by direct sorting
check("thread count", sim.team <= 8)
for I, v, r0, G in ((2e-2, 0.3, 2.5, 15), (3e-3, 0.5, 2.0, 16)):
    x, used = sim(16, I, v, r0, 4000, G, 11, count=True)
    r, kept = brute(16, G, I, v, r0, 1500, 60 / v, True)
    z = [(i.mean() - j.mean()) / np.hypot(i.std() / len(i) ** .5, j.std() / len(j) ** .5) for i, j in ((x, r), (used, kept))]
    check("dense nuclei", max(map(abs, z)) < 4, f"z time {z[0]:.2f} z nuclei {z[1]:.2f}")
x, r = sim(16, 1e-2, 0.5, 1.0, 20000, 2, 12), brute(16, 2, 1e-2, 0.5, 1.0, 4000, 300)
z = (x.mean() - r.mean()) / np.hypot(x.std() / 20000 ** .5, r.std() / 4000 ** .5)
check("middle point on four points", abs(z) < 4, f"z {z:.2f}")
m = np.array([C.sn.quant(np.arange(1, n + 1), 0.5) for n in (4, 5)])
check("lower median", (m == [2, 3]).all())

# ---- whole program on synthetic reversal times, with parents beyond the window
sn, dd = C.sn, C.dd
NP = 512
C.N_FIT, C.N_PRED, C.NOISE_REP, C.RHO, C.GS = NP, NP, 3, np.round(np.arange(-60, 1) * 0.1, 3), np.array([0.8, 1.0, 1.2])
vel = lambda T, h: np.exp(2.2 - 4.05 / T) * h ** 1.3
rate = lambda T, h: np.exp(-7 + 4 / T - 2.6 / (T * h))
tau = np.array([np.maximum(1, 3 + np.ceil(sim(L, rate(T, h), 1.2 * vel(T, h), C.plan.critical_radius(T, h), NP, 32, 99 + k)))
                for k, (T, h, L) in enumerate(sn.CELLS)]).astype(np.int64)
slab = {c: vel(*c[:2]) * np.exp(0.02 * rng.standard_normal()) for c in sn.CELLS}
WD = np.array([2 ** int(np.ceil(np.log2(t.max()) + 0.01)) for t in tau])


def inputs(tau, slab):
    clock = {c: float(np.mean([slab[c + (L,)] for L in (32, 48, 64)])) for c in C.CONDS}
    pc = sn.fit("c", np.log(np.sort(tau, 1)[:, NP // 2 - 1].astype(float)), np.ones(32, bool))
    s2 = np.linalg.pinv([[1, 1 / T] for T, h in C.CONDS]) @ [np.log(clock[c] / c[1]) for c in C.CONDS]
    nat = dict(regression=dict(aligned=dict(forms=dict(c=dict(params=list(pc))))))
    clk = dict(slab=dict(regression=dict(forms=dict(s2=dict(params=list(s2))))))
    W88 = {c: 2 ** int(np.ceil(np.log2(32 * np.exp(sn.predict("c", pc, *c))))) for c in C.targets("F")}
    W88[(1.6, 0.14, 24)] = 64                                   # shorter than many predicted times
    return dict(tau=tau, W=WD, inputs="synthetic"), nat, clk, slab, clock, W88


def run(name, tau, slab):
    C.main([str(b / name), "--threads", "8"], inputs(tau, slab))
    return {k: json.loads((b / name / f"{k}.json").read_text()) for k in
            ["loss_matrix"] + [f"{p}_{s}" for p in ("fit", "curves") for s in C.SPLITS]}


base = run("base", tau, slab)
tab = C.table3(sim)                                             # uses no data: made once for the runs below
C.table3 = lambda _: tab
r = next(x for x in base["curves_F"] if (x["T"], x["h"], x["L"]) == (1.6, 0.14, 24))
check("parents beyond the window", r["W"] == 64 and min(r["left_at_W"][f] for f in ("3a", "3b")) > 0, str(r["left_at_W"]["3a"]))
for sp in C.SPLITS[1:]:
    t2, s2 = tau.copy(), dict(slab)
    for i, c in enumerate(sn.CELLS):
        if not C.in_split(sp, *c):
            t2[i] = np.maximum(1, (tau[i] * 0.37 + 2).astype(np.int64))
            s2[c] *= 1.9
    other = run("leak_" + sp, t2, s2)
    check("no leak into " + sp, all(base[f"{k}_{sp}"] == other[f"{k}_{sp}"] for k in ("fit", "curves"))
          and base["fit_F"] != other["fit_F"])

# ---- candidates 1, 2 and KJMA against formulas written out here
med = lambda c: np.sort(tau[sn.CELLS.index(c)])[NP // 2 - 1]
pin = lambda X, y: np.linalg.pinv(np.array(X, float)) @ np.array(y, float)
big = {}
for sp in C.SPLITS:
    cs = [c for c in sn.CELLS if sp == "F" or (c[2] <= 32 and c[1] != C.FIELDS.get(sp))]
    cd, Lm = sorted({c[:2] for c in cs}), max(c[2] for c in cs)
    X = [[1, 1 / T, 1 / (T * h), np.log(L)] for T, h, L in cs]
    hat = lambda p, T, h, L: np.exp(np.dot(p, [1, 1 / T, 1 / (T * h), np.log(L)]))
    p = pin(X, [np.log(med(c)) for c in cs])
    Q = [pin(X, [np.log(np.sort(tau[sn.CELLS.index(c)])[int(np.ceil(k * NP / 20)) - 1]) for c in cs]) for k in range(1, 20)]
    lv = {c: np.log(np.mean([slab[c + (L,)] for L in (32, 48, 64)]) if sp == "F" else slab[c + (32,)]) for c in cd}
    xs = dict(v1=lambda T, h: [1, 1 / T], v2=lambda T, h: [1, 1 / T, np.log(h)])
    off = dict(v1=lambda h: np.log(h), v2=lambda h: 0.0)
    sv = lambda f, q: pin([xs[f](*c) for c in q], [lv[c] - off[f](c[1]) for c in q])
    err = {f: np.mean([abs(np.dot(sv(f, [q for q in cd if q[1] != c[1]]), xs[f](*c)) + off[f](c[1]) - lv[c]) for c in cd]) for f in xs}
    vf = "v2" if err["v1"] - err["v2"] >= 0.01 else "v1"
    v = lambda T, h: np.exp(np.dot(sv(vf, cd), xs[vf](T, h)) + off[vf](h))
    grow = {c: c[2] / np.sqrt(2 * np.pi) / v(*c[:2]) for c in cs}
    two = {}
    for tag, q in (("50", 0.5), ("75", 0.75)):
        I, tg = {}, {}
        for c in cd:
            num = den = 0
            for L in [x[2] for x in cs if x[:2] == c]:
                t = np.sort(tau[sn.CELLS.index(c + (L,))])
                m = t[int(q * NP) - 1]
                n = (t > m).sum()
                num, den = num - n * np.log(1 - n / np.maximum(t - m, 0).sum()) / L ** 2, den + n
            I[c] = num / den
            tg[c] = np.mean([max(0, med(x) - np.log(2) / I[c] / x[2] ** 2) for x in cs if x[:2] == c])
        t0 = min(range(max(med(c) for c in cs) + 1), key=lambda t: sum((np.log(
            t + grow[x] + np.log(2) / I[x[:2]] / x[2] ** 2) - np.log(med(x))) ** 2 for x in cs))
        two[tag] = (I, tg, t0, pin([[1, 1 / T, 1 / T / h] for T, h in cd], [np.log(I[c]) for c in cd]),
                    pin([[1, 1 / T, np.log(h)] for T, h in cd], [np.log(1 + tg[c]) for c in cd]))
    fit3, worst = base["fit_" + sp]["cand3"], {}
    for r in base["curves_" + sp]:
        T, h, L, g, mine = r["T"], r["h"], r["L"], np.array(r["times"]), {}
        near = (T, h) if (T, h) in cd else min(cd, key=lambda q: (round(abs(1 / q[0] / q[1] - 1 / T / h), 9), round(abs(q[0] - T), 9)))
        Ls = [x[2] for x in cs if x[:2] == near]
        src = near + (L if L in Ls else max(Ls),)
        t, cap = tau[sn.CELLS.index(src)], min(L, Lm)
        S = lambda x: (t[None] > np.floor(x)[:, None]).mean(1)
        for f, LL in (("1a", L), ("1b", cap)):
            x = g * (hat(p, *src) if near == (T, h) else med(src)) / hat(p, T, h, LL)
            mine[f] = S(x) + (x - np.floor(x)) * (S(x + 1) - S(x))
        q = np.sort([hat(k, T, h, cap) for k in Q])
        mine["1c"] = np.where(g <= q[-1], np.interp(g, np.r_[0, q], np.r_[1, 0.95 - 0.05 * np.arange(19)]),
                              0.05 * 0.5 ** ((g - q[-1]) / max(q[-1] - q[-2], 1e-6)))
        for tag, (I, tg, t0, pI, pt) in two.items():
            i = I[(T, h)] if (T, h) in I else np.exp(np.dot(pI, [1, 1 / T, 1 / T / h]))
            w = tg[(T, h)] if (T, h) in tg else max(0, np.exp(np.dot(pt, [1, 1 / T, np.log(h)])) - 1)
            mine["2a-" + tag] = np.exp(-i * L ** 2 * np.maximum(0, g - w))
            mine["2b-" + tag] = np.exp(-i * L ** 2 * np.maximum(0, g - t0 - L / np.sqrt(2 * np.pi) / v(T, h)))
        for f in ("3a", "3b"):
            z, rc = r["info"][f], C.plan.critical_radius(T, h)
            own = {k: (x["I"], x["t_i"], x["log10_rho"]) for k, x in fit3[f]["conds"].items()}
            at = lambda k, j: own[f"T={k[0]} h={k[1]}"][j]
            sp_v = fit3[f]["g"] * v(T, h)
            if (T, h) in cd:
                want = (10 ** at((T, h), 2) * sp_v, at((T, h), 1))
            else:
                want = (np.exp(np.dot(pin([[1, 1 / a, 1 / a / c] for a, c in cd], [np.log(at(k, 0)) for k in cd]), [1, 1 / T, 1 / T / h])),
                        round(max(0, np.exp(np.dot(pin([[1, 1 / a, np.log(c)] for a, c in cd], [np.log(1 + at(k, 1)) for k in cd]),
                                                   [1, 1 / T, np.log(h)])) - 1)))
            check(f"cand3 parameters {sp} {T} {h} {L} {f}", np.allclose([z["I"], z["t_i"], z["v"]], [*want, sp_v], rtol=1e-8)) \
                if not np.allclose([z["I"], z["t_i"], z["v"]], [*want, sp_v], rtol=1e-8) else None
            s = np.linspace(0, 4 * (rc + 1) / z["v"] + 4 * (z["v"] ** 2 * z["I"]) ** (-1 / 3), 400001)
            cov = z["I"] * np.pi * (rc ** 2 * s + rc * z["v"] * s ** 2 + z["v"] ** 2 * s ** 3 / 3)
            mine["KJMA-" + f] = (g < max(1, z["t_i"] + np.ceil(np.interp(np.log(2), cov, s)))).astype(float)
        for f, x in mine.items():
            worst[f] = max(worst.get(f, 0), np.abs(x - r["S"][f]).max())
    check("formulas " + sp, max(x for f, x in worst.items() if f != "1c") < 1e-6 and worst["1c"] < 1e-3,
          " ".join(f"{f} {x:.0e}" for f, x in worst.items()))

# ---- fit of candidate 3 against every (rho, t_i)
for sp, c in (("S", (1.8, 0.14)), ("H14", (2.0, 0.24))):
    for f in ("3a", "3b"):
        F = base["fit_" + sp]["cand3"][f]
        z, best = F["conds"][f"T={c[0]} h={c[1]}"], 9
        xs = [c + (L,) for L in (24, 32)]
        sv = z["I"] / 10 ** z["log10_rho"]
        for k in range(len(C.RHO)):
            for t in range(min(med(x) for x in xs) + 1):
                e = np.mean([np.abs(np.clip(np.ceil(tab[x][k] / sv) + t, 1, WD[sn.CELLS.index(x)]) - np.sort(tau[sn.CELLS.index(x)])).mean()
                             / tau[sn.CELLS.index(x)].mean() for x in xs])
                best = min(best, e)
        check(f"fit 3 exhaustive {sp} {f}", abs(best - z["loss"]) < 1e-9, f"{best:.5f}")
    G = {float(k): x for k, x in base["fit_" + sp]["cand3"]["g_profile"].items()}
    check("g choice " + sp, base["fit_" + sp]["cand3"]["3b"]["g"] == min(G, key=G.get) and base["fit_" + sp]["cand3"]["3a"]["g"] == 1)

# ---- speed form: v2 is taken only when it is better by 0.01 or more
for c2, want in ((0.02, "v1"), (0.3, "v2")):                     # the leave-one-field-out score of v1 grows with c2
    s = C.Split.__new__(C.Split)
    s.conds = C.CONDS
    s.speed_choice(np.log([np.exp(2 - 4 / T) * h ** (1 + c2) for T, h in C.CONDS]))
    q = s.v_rec["score"]
    check("speed form", q["v2"] < 1e-9 and (q["v1"] >= 0.01) == (want == "v2") and q["v1"] > 1e-3 and s.v_form == want,
          f"{q['v1']:.4f}")

# ---- losses, denominators, choice of forms
for r in base["loss_matrix"]["rows"]:
    c = (r["T"], r["h"], r["L"])
    t = tau[sn.CELLS.index(c)]
    u = next(x for x in base["curves_" + r["split"]] if (x["T"], x["h"], x["L"]) == c)
    w = np.arange(r["W"])
    true = (t[None] > w[:, None]).mean(1)
    for f, S in u["S"].items():
        e = np.abs(np.interp(w, u["times"], S) - true).sum() / t.mean()
        if abs(e - r["loss"][f]) > 1e-6:
            check(f"loss {c} {f}", False, f"{e} {r['loss'][f]}")
check("losses", len(base["loss_matrix"]["rows"]) == 48)
L0 = {"1a": 0.2, "1b": 0.2, "1c": 0.2, "2a-50": 0.105, "2a-75": 0.3, "2b-50": 0.1, "2b-75": 0.3, "3a": 0.3, "3b": 0.2}
rows = [dict(split=k, T=T, h=h, L=L, loss=dict(L0)) for k, h in C.FIELDS.items() for T in (1.8, 2.0) for L in (24, 32, 48, 64)]
rows += [dict(split="S", T=T, h=h, L=L, loss={f: 9.0 - x for f, x in L0.items()}) for T, h in C.CONDS for L in (48, 64)]
for r in rows:
    if r["split"] != "S":
        if r["L"] < 48:
            r["loss"].update({"1c": -5.0, "3a": -5.0})          # small sizes must not count
        elif r["h"] == 0.14:
            r["loss"].update({"1c": 0.0, "1b": 0.5})            # only this field favours 1c
ch = C.choose(rows)
check("choice", ch["1"]["chosen"] == "1c" and ch["2"]["chosen"] == "2a-50" and ch["3"]["chosen"] == "3b")
check("choice from three fields", ch["1"]["nested"]["H14"] == dict(chosen="1a", loss=0.2, score_other_fields=ch["1"]["nested"]["H14"]["score_other_fields"])
      and ch["1"]["nested"]["H18"]["chosen"] == "1c" and abs(ch["1"]["nested_mean"] - 0.2) < 1e-12 and abs(ch["1"]["optimism"] - 0.05) < 1e-12)
print("all ok")
