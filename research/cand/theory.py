"""Theory baseline with two fitted constants. CPU only, development data only; holdout conditions enter only
as predictions of the split F.

Usage (repository root, python): theory.py OUT_DIR [--threads 12]
OUT_DIR (new): fits.json, losses.json, curves_<split>.json (same layout as classical.py), env.json, libnucgrow.so, SHA256SUMS

I = A |h|^K exp(-Xi(T) / (T |h|)), v = kappa v_RK(T, h), r_0 = R_c, t_i = 0, K = 2 and 3.
A and kappa are common to all fit cells of a split.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classical as cl                                          # noqa: E402
from classical import dd, plan, sn                              # noqa: E402

KS = (2, 3)
LOG_KAPPA = np.round(np.arange(-100, 201) * 0.01, 2)
STEP = 0.025                                                    # log10(A / kappa), the step of classical.RHO


def wulff_area(T, n=200000):
    """Area enclosed by cosh x + cosh y = cosh(2/T)^2 / sinh(2/T) (exact equilibrium shape, lengths times 1/T)."""
    c = np.cosh(2 / T) ** 2 / np.sinh(2 / T)
    # x = X sin(s) with X the axis intercept removes the square-root end point
    X = np.arccosh(c - 1)
    s = (np.arange(n) + 0.5) * (np.pi / 2 / n)
    return float(4 * np.sum(np.arccosh(np.maximum(1.0, c - np.cosh(X * np.sin(s)))) * X * np.cos(s)) * (np.pi / 2 / n))


def barrier(T):
    """Xi(T): free energy of the critical droplet times |h|."""
    return T * T * wulff_area(T) / (2 * plan.magnetisation(T))


def speed(T, h):
    """Rikvold and Kolesik, J. Stat. Phys. 100, 377 (2000): flat interface, Glauber, J = 1, nonlinear response."""
    b = 1 / T
    X = np.exp(-2 * b) * np.sqrt((np.exp(2 * b) * np.cosh(2 * b * h) + np.exp(-2 * b)) /
                                 (np.exp(-2 * b) * np.cosh(2 * b * h) + np.exp(2 * b)))
    q = 1 / (1 + (np.sinh(2 * b) / np.cosh(b * h)) ** 2)
    return float(np.tanh(b * h) / (1 + X) ** 2 * (2 * X + (1 + X * X) * q + X * X / (1 - X * X) * (X * X + 2 * (1 + 2 * X) * q)))


def log10_rate(K, T, h):
    """log10 of I / A."""
    return K * np.log10(h) - barrier(T) / (T * h) / np.log(10)


def times_at(tab, x):
    """Sorted reversal times at v = 1 for log10 rho = x: each order statistic interpolated between the table rows."""
    u = (x - cl.RHO[0]) / STEP
    k = min(int(np.floor(u + 1e-9)), len(cl.RHO) - 2)
    f = max(0.0, u - k)
    return tab[k] if f < 1e-9 else tab[k] ** (1 - f) * tab[k + 1] ** f


def fit(cells, K, tab, truth):
    """Grid search of log10(A / kappa) and log10 kappa for the smallest mean loss over the cells."""
    off = np.array([log10_rate(K, T, h) - np.log10(speed(T, h)) for T, h, L in cells])
    k0, k1 = np.ceil((cl.RHO[0] - off.min()) / STEP - 1e-9), np.floor((cl.RHO[-1] - off.max()) / STEP + 1e-9)
    ratios = np.arange(k0, k1 + 1) * STEP
    if len(ratios) == 0:
        raise SystemExit("no ratio keeps every fit cell inside the table")
    kap = 10.0 ** LOG_KAPPA
    loss = np.zeros((len(ratios), len(kap)))
    for (T, h, L), o in zip(cells, off):
        tr = truth[(T, h, L)]
        for i, r in enumerate(ratios):
            t = times_at(tab[(T, h, L)], r + o)
            a = np.clip(np.ceil(t[None] / (kap * speed(T, h))[:, None]), 1, tr["W"])
            loss[i] += np.abs(a - tr["sorted"]).mean(1) / tr["mean"]
    loss /= len(cells)
    i, j = np.unravel_index(int(np.argmin(loss)), loss.shape)
    return dict(K=K, log10_A_over_kappa=float(ratios[i]), log10_kappa=float(LOG_KAPPA[j]), A=float(10 ** (ratios[i] + LOG_KAPPA[j])),
                kappa=float(kap[j]), fit_loss=float(loss[i, j]), cells=len(cells), ratio_range=[float(ratios[0]), float(ratios[-1])],
                ratio_edge=bool(i in (0, len(ratios) - 1)), kappa_edge=bool(j in (0, len(kap) - 1)))


def parameters(f, T, h):
    return dict(I=float(f["A"] * 10 ** log10_rate(f["K"], T, h)), v=f["kappa"] * speed(T, h), r0=plan.critical_radius(T, h), t_i=0)


def predict(f, T, h, L, W, sim):
    p = parameters(f, T, h)
    tau = np.maximum(1, np.ceil(sim(L, p["I"], p["v"], p["r0"], cl.N_PRED, cl.G_PRED, cl.SEED_PRED)))
    return dd.curve(np.minimum(tau, W + 1).astype(np.int64), W), p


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
    d, _, _, _, _, W88 = inputs or cl.load_inputs()
    truth = {}
    for i, c in enumerate(sn.CELLS):
        W, tau = int(d["W"][i]), d["tau"][i]
        if len(tau) != cl.N_FIT:
            raise SystemExit("the fit pairs sorted times: as many parents as simulated ones are needed")
        S = dd.curve(tau, W)
        truth[c] = dict(W=W, S=S, sorted=np.sort(tau), mean=float(S.sum()))
    sim = cl.Sim(out, a.threads)
    tab = cl.table3(sim)
    fits, rows = {}, []
    names = []
    for name in cl.SPLITS:
        cells = [c for c in sn.CELLS if cl.in_split(name, *c)]
        fits[name] = {f"K{K}": fit(cells, K, tab, truth) for K in KS}
        curves = []
        for T, h, L in cl.targets(name):
            W = W88[(T, h, L)] if name == "F" else truth[(T, h, L)]["W"]
            C, info = {}, {}
            for k, f in fits[name].items():
                C[k], info[k] = predict(f, T, h, L, W, sim)
                if not (len(C[k]) == W and C[k][0] == 1 and C[k].min() >= 0 and (np.diff(C[k]) <= 1e-12).all()):
                    raise SystemExit(f"{name} {T} {h} {L} {k}: not a survival curve")
            g = dd.eval_grid(W)
            curves.append(dict(T=T, h=h, L=L, W=W, times=g.tolist(), outside_temperature=T < 1.8, info=info,
                               left_at_W={k: float(S[-1]) for k, S in C.items()}, S={k: np.round(S[g], 9).tolist() for k, S in C.items()}))
            if name != "F":
                tr = truth[(T, h, L)]
                rows.append(dict(split=name, T=T, h=h, L=L, W=W,
                                 loss={k: float(dd.loss(np.interp(np.arange(W), g, S[g]), tr["S"])) for k, S in C.items()}))
        cl.write(out, f"curves_{name}.json", curves)
        names.append(f"curves_{name}.json")
        print(name, {k: (round(f["log10_kappa"], 2), round(f["fit_loss"], 3)) for k, f in fits[name].items()}, flush=True)
    big = [r for r in rows if r["split"] in cl.FIELDS and r["L"] >= 48]
    mean = {f"K{K}": float(np.mean([r["loss"][f"K{K}"] for r in big])) for K in KS}
    theory = {str(T): dict(Xi=barrier(T), Xi_circle=float(sn.xi_onsager(T)), v_RK={str(h): speed(T, h) for h in dd.HS}) for T in dd.TS}
    here = Path(__file__).resolve()
    env = dict(script_sha256=cl.sha(here), classical_sha256=cl.sha(cl.__file__), cpp_sha256=cl.sha(here.with_name("nucgrow.cpp")),
               lib_sha256=cl.sha(out / "libnucgrow.so"), spec_sha256=cl.sha(spec),
               modules={m.__name__: cl.sha(m.__file__) for m in (plan, sn, dd, cl.lib)}, inputs={k: cl.sha(v) for k, v in cl.IN.items()},
               natural_inputs=d["inputs"], python=platform.python_version(), numpy=np.__version__, host=platform.node(),
               compile_command=sim.cmd, threads=dict(asked=a.threads, used=sim.team), started_utc=started, seconds=time.time() - t_all)
    for k, v in (("fits.json", dict(theory=theory, splits=fits)), ("losses.json", dict(mean_left_out_field_L48_64=mean, rows=rows)), ("env.json", env)):
        cl.write(out, k, v)
        names.append(k)
    (out / "SHA256SUMS").write_text("".join(f"{cl.sha(out / k)}  {k}\n" for k in sorted(names + ["libnucgrow.so"])))
    print("done", round(time.time() - t_all, 1), "s")


if __name__ == "__main__":
    main()
