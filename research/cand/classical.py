"""Candidates 1-3 and the KJMA control: fits, predicted survival curves and the loss matrix, and the
interface-speed formula. CPU only, development data only; holdout conditions enter only as predictions of the split F.

Usage (repository root, python): classical.py OUT_DIR [--threads 12]
OUT_DIR (new): loss_matrix.json, curves_<split>.json and fit_<split>.json (written as each
split ends), env.json, libnucgrow.so, SHA256SUMS

Splits: F all 32 cells -> 88 final cells (not scored); S L = 24, 32 of all conditions -> L = 48, 64;
H14/H18/H24/H36 L = 24, 32 without that field -> the left-out field at L = 24, 32, 48, 64.
Every coefficient of a split is fitted from its own cells. Forms and the choice rule are fixed in advance.
"""
import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "main"), str(ROOT / "research/a_dev")]
import lib                                                      # noqa: E402
import plan                                                     # noqa: E402
import stage2_natural as sn                                     # noqa: E402
import d6_design as dd                                          # noqa: E402

A = ROOT / "results/a_dev"
IN = dict(natural=A / "stage2/stage2_natural.json", clock=A / "stage2/stage2_clock.json",
          slab=A / "stage1/analysis/slab_v6.json", design=A / "d6/d6_design.json")
FIELDS = dict(H14=0.14, H18=0.18, H24=0.24, H36=0.36)
SPLITS = ("F", "S") + tuple(FIELDS)
CONDS = [(T, h) for T in sn.TS for h in sn.HS]
FORMS = {"1": ["1a", "1b", "1c"], "2": ["2a-50", "2a-75", "2b-50", "2b-75"], "3": ["3a", "3b"], "KJMA": ["KJMA"]}
TIE = 0.01
QS = np.arange(1, 20) / 20
# candidate 3: log10 of rho = I / (g v), g grid, parents and grid side (fit / prediction), seeds
RHO = np.round(np.arange(-300, 21) * 0.025, 3)
GS = np.round(np.arange(6, 25) * 0.1, 1)
N_FIT, N_PRED, G_FIT, G_PRED = 4096, 32768, 32, 64
SEED_FIT, SEED_PRED = 20261214, 20261215
NOISE_REP, SEED_NOISE = 200, 20261216


def cell_index(c):
    return sn.CELLS.index(c)


def in_split(split, T, h, L):
    return split == "F" or (L <= 32 and not (split in FIELDS and h == FIELDS[split]))


def targets(split):
    if split == "F":                                            # the 88 final cells 
        return [(T, h, L) for T in dd.TS for h in dd.HS for L in dd.SMALL + dd.TARGET
                if dd.is_holdout(T, h) or L in dd.TARGET]
    if split == "S":
        return [(T, h, L) for T, h in CONDS for L in (48, 64)]
    return [(T, FIELDS[split], L) for T in sn.TS for L in sn.LS]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lsq(X, y):
    X = np.asarray(X, float)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise SystemExit("rank deficient fit")
    return np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]


# ---- common pieces of a split
class Split:
    def __init__(self, name, data, slab_v, clock_v):
        self.name, self.d = name, data
        self.mask = np.array([in_split(name, *c) for c in sn.CELLS])
        self.cells = [c for c, m in zip(sn.CELLS, self.mask) if m]
        self.conds = [c for c in CONDS if any(x[:2] == c for x in self.cells)]
        self.Lmax = max(c[2] for c in self.cells)
        self.med = {c: int(sn.quant(data["tau"][cell_index(c)], 0.5)) for c in self.cells}
        self.y = np.log(sn.quant(data["tau"], 0.5).astype(float))
        self.p_c = sn.fit("c", self.y, self.mask)
        v = [clock_v[c] if name == "F" else slab_v[c + (32,)] for c in self.conds]
        self.speed_choice(np.log(v))

    def tau_hat(self, T, h, L):
        return float(np.exp(sn.predict("c", self.p_c, T, h, L)))

    @staticmethod
    def xv(form, T, h):
        return ([1, 1 / T], np.log(h)) if form == "v1" else ([1, 1 / T, np.log(h)], 0.0)

    def speed_choice(self, lv):
        C = self.conds
        score, par = {}, {}
        for f in ("v1", "v2"):
            X = np.array([self.xv(f, *c)[0] for c in C], float)
            o = np.array([self.xv(f, *c)[1] for c in C])
            e = []
            for h in sorted({c[1] for c in C}):
                k = np.array([c[1] == h for c in C])
                e += np.abs(X[k] @ lsq(X[~k], (lv - o)[~k]) + o[k] - lv[k]).tolist()
            score[f], par[f] = float(np.mean(e)), lsq(X, lv - o).tolist()
        self.v_form = "v2" if score["v2"] <= score["v1"] - TIE else "v1"
        self.v_par, self.v_rec = par[self.v_form], dict(score=score, params=par, chosen=self.v_form)

    def v(self, T, h):
        x, o = self.xv(self.v_form, T, h)
        return float(np.exp(np.dot(x, self.v_par) + o))


def transfer_I(conds, logI):
    return lsq([[1, 1 / T, 1 / (T * h)] for T, h in conds], logI)


def transfer_t(conds, t):
    return lsq([[1, 1 / T, np.log(h)] for T, h in conds], np.log1p(t))


def get_I(p, own, T, h):
    return own[(T, h)] if (T, h) in own else float(np.exp(np.dot(p, [1, 1 / T, 1 / (T * h)])))


def get_t(p, own, T, h):
    return own[(T, h)] if (T, h) in own else max(0.0, float(np.expm1(np.dot(p, [1, 1 / T, np.log(h)]))))


# ---- candidate 1
def source_cell(s, T, h, L):
    """The nearest fitted condition in |1/(T|h|)|, ties by |T|; the same size, or the largest one fitted."""
    if (T, h) in s.conds:
        c = (T, h)
    else:
        c = min(s.conds, key=lambda q: (round(abs(1 / (q[0] * q[1]) - 1 / (T * h)), 9), round(abs(q[0] - T), 9), q))
    Ls = [x[2] for x in s.cells if x[:2] == c]
    return c + (L if L in Ls else max(Ls),)


def cand1(s, form, T, h, L, W, fit):
    t = np.arange(W)
    cap = L if form == "1a" else min(L, s.Lmax)
    if form in ("1a", "1b"):
        src = source_cell(s, T, h, L)
        ref = s.tau_hat(*src) if src[:2] == (T, h) else s.med[src]
        i = cell_index(src)
        S = dd.curve(s.d["tau"][i], int(s.d["W"][i]) + 1)       # 0 at its end: no development parent is censored
        return np.interp(t * ref / s.tau_hat(T, h, cap), np.arange(len(S)), S, right=0.0), dict(source=list(src))
    q = np.exp([sn.predict("c", p, T, h, cap) for p in fit["quantiles"]])
    crossed = bool((np.diff(q) <= 0).any())
    q = np.maximum.accumulate(np.sort(q) + 1e-6 * np.arange(len(q)))
    S = np.interp(t, np.concatenate([[0.0], q]), np.concatenate([[1.0], 1 - QS]))
    k = np.log(2) / (q[-1] - q[-2])                             # exponential through the 90 % and 95 % quantiles
    return np.where(t > q[-1], 0.05 * np.exp(-k * np.maximum(0, t - q[-1])), S), dict(crossed=crossed)


def fit1(s):
    Y = np.log([[float(sn.quant(x, p)) for x in s.d["tau"]] for p in QS])
    return dict(quantiles=[sn.fit("c", y, s.mask).tolist() for y in Y])


# ---- candidate 2
def rate_after(tau, L, q):
    m = sn.quant(tau, q)
    late = tau[tau > m] - m                                     # whole sweeps: p = events / exposure per sweep, rate -log(1 - p)
    if not (0 < len(late) < late.sum()):
        raise SystemExit("no usable reversal after the quantile")
    return len(late), -np.log1p(-len(late) / late.sum()) / L ** 2


def fit2(s):
    out = {}
    for tag, q in (("50", 0.5), ("75", 0.75)):
        I, tg = {}, {}
        for c in s.conds:
            r = [(*rate_after(s.d["tau"][cell_index(x)], x[2], q), x) for x in s.cells if x[:2] == c]
            I[c] = sum(n * i for n, i, _ in r) / sum(n for n, _, _ in r)
            tg[c] = float(np.mean([max(0.0, s.med[x] - np.log(2) / (I[c] * x[2] ** 2)) for _, _, x in r]))
        rest = np.array([x[2] / (np.sqrt(2 * np.pi) * s.v(*x[:2])) + np.log(2) / (I[x[:2]] * x[2] ** 2) for x in s.cells])
        obs = np.log([s.med[x] for x in s.cells])
        grid = np.arange(0, max(s.med.values()) + 1.0)
        sse = ((np.log(grid[:, None] + rest) - obs) ** 2).sum(1)
        out[tag] = dict(I=I, t_g=tg, t_0=float(grid[sse.argmin()]), p_I=transfer_I(s.conds, np.log([I[c] for c in s.conds])),
                        p_t=transfer_t(s.conds, np.array([tg[c] for c in s.conds])))
    return out


def cand2(s, form, T, h, L, W, fit):
    kind, tag = form.split("-")
    f = fit[tag]
    I = get_I(f["p_I"], f["I"], T, h)
    tg = get_t(f["p_t"], f["t_g"], T, h) if kind == "2a" else f["t_0"] + L / (np.sqrt(2 * np.pi) * s.v(T, h))
    return np.exp(-I * L ** 2 * np.maximum(0, np.arange(W) - tg)), dict(I=I, t_g=tg)


# ---- candidate 3
class Sim:
    def __init__(self, build, threads):
        so = build / "libnucgrow.so"
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(Path(__file__).with_name("nucgrow.cpp")),
               "-o", str(so)]
        subprocess.run(cmd, check=True)
        self.cmd, self.threads = cmd, threads
        self.f = ctypes.CDLL(str(so)).nucgrow
        self.f.restype = None
        self.f.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_long,
                           ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

    def __call__(self, L, I, v, r0, n, G, seed, count=False):
        G = min(G, L)
        out, used = np.empty(n), np.empty(n, np.int64)
        s = int.from_bytes(hashlib.sha256(f"{seed} {L}".encode()).digest()[:8], "little")
        team = ctypes.c_int(0)
        self.f(L, G, I, v, r0, n, s, out.ctypes.data, used.ctypes.data, self.threads, ctypes.byref(team))
        if not 1 <= team.value <= self.threads:
            raise SystemExit(f"{team.value} threads, asked for {self.threads}")
        self.team = team.value
        if not (np.isfinite(out).all() and (out >= 0).all()):
            raise SystemExit("bad simulation output")
        return (out, used) if count else out


def table3(sim):
    """Sorted reversal times at v = 1, t_i = 0 for every development cell and rho; other speeds by scaling."""
    tab = {}
    for c in sn.CELLS:
        r0 = plan.critical_radius(c[0], c[1])
        tab[c] = np.sort(np.array([sim(c[2], 10.0 ** x, 1.0, r0, N_FIT, G_FIT, SEED_FIT) for x in RHO]), 1)
    return tab


def best_shift(D, w, hi):
    """Integer t in [0, hi] minimising sum_k w_k mean |D_k + t| (weighted median of -D, then clipped: convex).
    Ignores the cut at the window; the loss of the chosen t is then computed with it."""
    x = -np.concatenate(D)
    ww = np.concatenate([np.full(len(d), k / len(d)) for d, k in zip(D, w)])
    o = np.argsort(x, kind="stable")
    c = np.cumsum(ww[o])
    t = x[o][np.searchsorted(c, 0.5 * c[-1])]
    return int(np.clip(t, 0, hi))


def fit3(s, tab, truth):
    """For every g: per condition the rho and integer t_i with the smallest mean loss over its cells."""
    per = {}
    for g in GS:
        rec = {}
        for c in s.conds:
            xs = [x for x in s.cells if x[:2] == c]
            v = g * s.v(*c)
            hi = min(s.med[x] for x in xs)
            b = [truth[x]["sorted"] for x in xs]
            mean = [truth[x]["mean"] for x in xs]
            best = None
            for k, lr in enumerate(RHO):
                a = [np.ceil(tab[x][k] / v) for x in xs]
                ti = best_shift([p - q for p, q in zip(a, b)], [1 / m for m in mean], hi)
                loss = [np.abs(np.clip(p + ti, 1, truth[x]["W"]) - q).mean() / m for p, q, m, x in zip(a, b, mean, xs)]
                if best is None or np.mean(loss) < best["loss"]:
                    best = dict(loss=float(np.mean(loss)), log10_rho=float(lr), t_i=ti, I=float(10 ** lr * v),
                                rho_edge=k in (0, len(RHO) - 1), t_i_top=ti == hi, t_i_zero=ti == 0)
            rec[c] = best
        per[float(g)] = dict(loss=float(np.mean([r["loss"] for r in rec.values()])), conds=rec)
    out = {}
    for form, gs in (("3a", [1.0]), ("3b", [float(g) for g in GS])):
        g = min(gs, key=lambda q: per[q]["loss"])
        R = per[g]["conds"]
        out[form] = dict(g=g, g_edge=form == "3b" and g in (GS[0], GS[-1]), fit_loss=per[g]["loss"], conds=R,
                         I={c: R[c]["I"] for c in R}, t_i={c: float(R[c]["t_i"]) for c in R},
                         p_I=transfer_I(s.conds, np.log([R[c]["I"] for c in s.conds])),
                         p_t=transfer_t(s.conds, np.array([float(R[c]["t_i"]) for c in s.conds])))
    out["g_profile"] = {str(g): per[g]["loss"] for g in per}
    return out


def par3(s, f, T, h):
    return dict(I=get_I(f["p_I"], f["I"], T, h), t_i=int(round(get_t(f["p_t"], f["t_i"], T, h))), v=f["g"] * s.v(T, h),
                r0=plan.critical_radius(T, h))


def cand3(s, form, T, h, L, W, fit, sim):
    p = par3(s, fit[form], T, h)
    t0, used = sim(L, p["I"], p["v"], p["r0"], N_PRED, G_PRED, SEED_PRED, count=True)
    tau = np.maximum(1, p["t_i"] + np.ceil(t0))
    return dd.curve(np.minimum(tau, W + 1).astype(np.int64), W), dict(p, nuclei_mean=float(used.mean()))


def kjma_time(I, v, r0):
    """Age at which the covered share 1 - exp(-I int pi (r0 + v s)^2 ds) of an infinite system is 1/2."""
    return (np.cbrt(r0 ** 3 + 3 * v * np.log(2) / (np.pi * I)) - r0) / v


def kjma(s, f, T, h, W):
    p = par3(s, f, T, h)
    tau = max(1, p["t_i"] + int(np.ceil(kjma_time(p["I"], p["v"], p["r0"]))))
    return (np.arange(W) < tau).astype(float), dict(p, tau=tau)


# ---- choice of forms
def pick(forms, score):
    m = min(score.values())
    return next(f for f in forms if score[f] == m or score[f] - m < TIE)


def choose(rows):
    big = lambda h=None: [r for r in rows if r["split"] in FIELDS and r["L"] >= 48 and r["h"] != h]
    mean = lambda R, f: float(np.mean([r["loss"][f] for r in R]))
    out = {}
    for k in ("1", "2", "3"):
        fs = FORMS[k]
        score = {f: mean(big(), f) for f in fs}
        nested = {}
        for sp, h in FIELDS.items():
            sc = {f: mean(big(h), f) for f in fs}
            c = pick(fs, sc)
            nested[sp] = dict(chosen=c, score_other_fields=sc,
                              loss=mean([r for r in big() if r["h"] == h], c))
        ch = pick(fs, score)
        out[k] = dict(chosen=ch, score=score, nested=nested, nested_mean=float(np.mean([n["loss"] for n in nested.values()])),
                      optimism=float(np.mean([n["loss"] for n in nested.values()]) - score[ch]))
    return out


def plain(x):
    if isinstance(x, dict):
        return {k if isinstance(k, str) else (f"T={k[0]} h={k[1]}" if isinstance(k, tuple) else str(k)): plain(v)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x.item() if isinstance(x, np.generic) else x


def load_inputs():
    nat, clk, sl, des = (json.loads(IN[k].read_text()) for k in ("natural", "clock", "slab", "design"))
    if sha(IN["clock"])[:8] != dd.CLK_SHA:
        raise SystemExit("not the expected stage2_clock.json")
    d = sn.load(str(A / "stage1/out"), "aligned")
    if d["inputs"] != nat["inputs_content_sha256"][0] or d["inputs"] != des["inputs"]:
        raise SystemExit("the development inputs differ from those of the saved results")
    if any(t.max() > w for t, w in zip(d["tau"], d["W"])):
        raise SystemExit("a censored development parent: the curves assume none")
    if sha(IN["slab"]) != clk["inputs"][str(IN["slab"].relative_to(ROOT))]:
        raise SystemExit("not the slab_v6.json that stage2_clock.json used")
    slab_v = {(c["T"], -c["h"], c["L"]): c["v"] for c in sl["cells"]}
    clock_v = {tuple(c): v for c, v in zip(clk["slab"]["cells"], clk["slab"]["v"])}
    W88 = {(r["T"], r["h"], r["L"]): r["W"]["32"] for r in des["windows"]["cells"]}
    return d, nat, clk, slab_v, clock_v, W88


def write(out, name, v):
    with open(out / name, "x") as f:
        json.dump(plain(v), f, indent=None if name.startswith("curves") else 1, allow_nan=False)


def main(argv=None, inputs=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args(argv)
    import alock
    spec = alock.doc_path("candidate_spec")                     # its sha256 goes into env.json
    out = Path(a.out)
    out.mkdir(parents=True)
    t_all, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    d, nat, clk, slab_v, clock_v, W88 = inputs or load_inputs()
    truth = {}
    rng = np.random.default_rng(SEED_NOISE)
    for i, c in enumerate(sn.CELLS):
        W, tau = int(d["W"][i]), d["tau"][i]
        S = dd.curve(tau, W)
        truth[c] = dict(W=W, S=S, sorted=np.sort(tau), mean=float(S.sum()),
                        floor=float(np.mean([dd.loss(S, dd.curve(rng.choice(tau, len(tau)), W)) for _ in range(NOISE_REP)])))
    sim = Sim(out, a.threads)
    t0 = time.time()
    tab = table3(sim)
    seconds = dict(table3=time.time() - t0)
    rows, names = [], []
    for name in SPLITS:
        t0 = time.time()
        s = Split(name, d, slab_v, clock_v)
        if name == "F":                                         # the split F must repeat the frozen coefficients
            for mine, ref in ((s.p_c, nat["regression"]["aligned"]["forms"]["c"]["params"]),
                              (s.v_rec["params"]["v1"], clk["slab"]["regression"]["forms"]["s2"]["params"])):
                if not np.allclose(mine, ref, rtol=1e-9, atol=1e-9):
                    raise SystemExit("split F does not repeat the stage-2 coefficients")
        fs, sec = [], {}
        for k, go in (("1", lambda: fit1(s)), ("2", lambda: fit2(s)), ("3", lambda: fit3(s, tab, truth))):
            t1 = time.time()
            fs.append(go())
            sec["fit" + k] = time.time() - t1
        f1, f2, f3 = fs
        fits = dict(regression_c=s.p_c, speed=s.v_rec, cand1=f1, cand2=f2, cand3=f3)
        curves = []
        for T, h, L in targets(name):
            W = W88[(T, h, L)] if name == "F" else truth[(T, h, L)]["W"]
            C, info = {}, {}
            for f in FORMS["1"]:
                C[f], info[f] = cand1(s, f, T, h, L, W, f1)
            for f in FORMS["2"]:
                C[f], info[f] = cand2(s, f, T, h, L, W, f2)
            for f in FORMS["3"]:
                t1 = time.time()
                C[f], info[f] = cand3(s, f, T, h, L, W, f3, sim)
                sec["predict3"] = sec.get("predict3", 0.0) + time.time() - t1
                C["KJMA-" + f], info["KJMA-" + f] = kjma(s, f3[f], T, h, W)
            for f, S in C.items():
                if not (len(S) == W and S[0] == 1 and np.isfinite(S).all() and S.min() >= 0 and (np.diff(S) <= 1e-12).all()):
                    raise SystemExit(f"{name} {T} {h} {L} {f}: not a survival curve")
            g = dd.eval_grid(W)
            curves.append(dict(T=T, h=h, L=L, W=W, times=g.tolist(), outside_temperature=T < 1.8, info=info,
                                     left_at_W={f: float(S[-1]) for f, S in C.items()},
                                     S={f: np.round(S[g], 9).tolist() for f, S in C.items()}))
            if name != "F":
                tr = truth[(T, h, L)]
                loss = {f: float(dd.loss(np.interp(np.arange(W), g, S[g]), tr["S"])) for f, S in C.items()}
                rows.append(dict(split=name, T=T, h=h, L=L, W=W, loss=loss, mean_lifetime=tr["mean"], noise_floor=tr["floor"],
                                 loss_sweeps={f: v * tr["mean"] for f, v in loss.items()}))
        for k, v in ((f"fit_{name}.json", fits), (f"curves_{name}.json", curves)):
            write(out, k, v)
            names.append(k)
        seconds[name] = dict(sec, total=time.time() - t0)
        print(name, "done", round(seconds[name]["total"], 1), "s", flush=True)
    ch = choose(rows)
    for r in rows:
        r["loss"]["KJMA"] = r["loss"]["KJMA-" + ch["3"]["chosen"]]
        r["loss_sweeps"]["KJMA"] = r["loss_sweeps"]["KJMA-" + ch["3"]["chosen"]]
        L3 = {k: r["loss"][ch[k]["chosen"]] for k in ch}
        r["best"] = min(L3, key=L3.get)
        r["excess"] = {k: v - min(L3.values()) for k, v in L3.items()}
    here = Path(__file__).resolve()
    env = dict(script_sha256=sha(here), cpp_sha256=sha(here.with_name("nucgrow.cpp")),
               lib_sha256=sha(out / "libnucgrow.so"), spec_sha256=sha(spec),
               modules={m.__name__: sha(m.__file__) for m in (plan, sn, dd, lib)}, inputs={k: sha(v) for k, v in IN.items()},
               natural_inputs=d["inputs"], python=platform.python_version(), numpy=np.__version__, host=platform.node(),
               compiler=subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0],
               compile_command=sim.cmd, threads=dict(asked=a.threads, used=sim.team), started_utc=started,
               params=dict(n_fit=N_FIT, n_pred=N_PRED, g_fit=G_FIT, g_pred=G_PRED, seeds=[SEED_FIT, SEED_PRED, SEED_NOISE],
                           rho=[RHO[0], RHO[-1], len(RHO)], gs=GS.tolist(), tie=TIE, noise_rep=NOISE_REP),
               seconds=dict(seconds, total=time.time() - t_all))
    files = {"loss_matrix.json": dict(choice=ch, forms=FORMS, rows=rows), "env.json": env}
    for k, v in files.items():
        write(out, k, v)
    names += list(files) + ["libnucgrow.so"]
    (out / "SHA256SUMS").write_text("".join(f"{sha(out / k)}  {k}\n" for k in sorted(names)))
    print("done", round(time.time() - t_all, 1), "s")


if __name__ == "__main__":
    main()
