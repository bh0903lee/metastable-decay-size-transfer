"""Slab and disk predictions of candidates 2 and 3 with their condition errors. Development data only;
holdout conditions enter only as predictions of the split F.

Usage (repository root, python): observe.py FIT_DIR OUT_DIR [--threads 12]
FIT_DIR: an output of classical.py (speed law, I, t_i and g of every split). OUT_DIR (new): obs.json, env.json, SHA256SUMS,
libnucslab.so.

A candidate gives the mean and the standard deviation of u over parents; the shape is a t law with 10 degrees of
freedom. Disk: the probability of growth per (T, |h|, r), the same for all L and for both candidates. Condition
errors: sigma (slab, log scale) and rho (disk, beta-binomial correlation), from the left-out fields of H splits.
"""
import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classical as cl                                          # noqa: E402
from classical import A, CONDS, FIELDS, ROOT, SPLITS, dd, in_split, lib, plan, sha, sn   # noqa: E402

RADII, FIT_J, NU = (2, 3, 4, 6, 8, 10), 1536, 10
N_SLAB, G_SLAB, SEED_SLAB = 2048, 64, 20261217
HOLD = [(T, h) for T in dd.TS for h in dd.HS if dd.is_holdout(T, h)]


def compiler():
    return subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


# ---- data
def schedule(s2, T, h, L, tn):
    """Record times 1 and round(k t_s / 12), t_s = min(L / 4v, tn), v the fitted interface-speed law."""
    ts = min(L / (4 * np.exp(s2[0] + s2[1] / T) * h), tn)
    bt = sorted({1} | {max(1, round(k * ts / 12)) for k in range(1, 13)})
    return bt, bool(tn < L / (4 * np.exp(s2[0] + s2[1] / T) * h))


def files(sets, kind):
    out = []
    for s in sets:
        for p in sorted((A / s / "out").glob("*.npz")):
            if not p.name.endswith(".diag.npz"):
                with np.load(p, allow_pickle=False) as z:
                    q = json.loads(bytes(z["_meta"]).decode())["spec"]
                if q["kind"] == kind and not q.get("control", False):
                    out.append((s, str(p)))
    return out


def slab_u(job):
    """u of every parent, from the public block field; the magnetisation record is only a check."""
    (src, path), bts = job
    a, m = lib.load_npz(path)
    s = m["spec"]
    c = (s["T"], -s["h"], s["L"])
    bt, L = bts[c][0], s["L"]
    ta, tb = bt[3], bt[-1]
    if s["block_times"][tb - 1] != tb or s["prep"] != "aligned" or s["role"] != "dev" or s["j0"] != 0:
        raise SystemExit(f"unexpected slab file {path}")
    D = [a["blocks"][:, t - 1].astype(np.int64).sum((1, 2)) for t in (ta, tb)]
    if any((2 * d != L * L - a["M"][:, t]).any() for d, t in zip(D, (ta, tb))):
        raise SystemExit(f"block field and magnetisation differ in {path}")
    return src, c, (D[1] - D[0]) / (2 * L * (tb - ta)), m["content_sha256"]


def disk_y(job):
    a, m = lib.load_npz(job[1])
    s = m["spec"]
    if s["grow_mult"] != 2 or s["role"] != "dev" or s["j0"] != 0 or len(a["side"]) != 2048 or (a["side"] == 0).any():
        raise SystemExit(f"unexpected disk file {job[1]}")
    return (s["T"], -s["h"], s["L"], s["r"]), a["side"] > 0, m["content_sha256"]


# ---- a split of classical.py, read back from its file
class Fit:
    def __init__(self, d, name):
        f = json.loads((d / f"fit_{name}.json").read_text())
        key = lambda q: {tuple(float(x.split("=")[1]) for x in k.split()): v for k, v in q.items()}
        self.name, self.v_form = name, f["speed"]["chosen"]
        self.v_par = f["speed"]["params"][self.v_form]
        self.c3 = {k: dict(f["cand3"][k], I=key(f["cand3"][k]["I"]), t_i=key(f["cand3"][k]["t_i"])) for k in ("3a", "3b")}

    xv = staticmethod(cl.Split.xv)
    v = cl.Split.v


# ---- fits
def slab_alone(m, v, L, ta, tb):
    """Mean u of a slab without nuclei: both interfaces advance at v until the box is full, L / 4 each."""
    return float(m * (min(L / 4, v * tb) - min(L / 4, v * ta)) / (tb - ta))


def width_x(T, h, dt):
    return [1, 1 / T, np.log(h), np.log(dt)]


def disk_x(T, h, r):
    x, g = np.log(r / 4), np.log(h / 0.2)                       # shifted and scaled: the same family as the speed law
    return [1, x, x * x, g, 1 / T - 0.525, x * g]


def logistic(X, y, n):
    """Maximum likelihood binomial regression (Newton with step halving)."""
    X, y, n = (np.asarray(q, float) for q in (X, y, n))
    ll = lambda b: y @ (X @ b) - n @ np.logaddexp(0, X @ b)
    b = np.zeros(X.shape[1])
    for _ in range(200):
        p = expit(X @ b)
        g = X.T @ (y - n * p)
        if abs(g).max() < 1e-7 * n.sum():
            return b
        st, k = np.linalg.solve((X * (n * p * (1 - p))[:, None]).T @ X, g), 1.0
        while ll(b + k * st) < ll(b) and k > 1e-8:
            k /= 2
        b = b + k * st
    raise SystemExit("the disk regression did not converge")


def beta_rho(y, n, p):
    """Maximum likelihood correlation rho = 1 / (M + 1) of a beta-binomial law with means p; 0 when binomial is better."""
    y, n, p = (np.asarray(q, float) for q in (y, n, p))

    def nll(lr):
        M = 1 / np.exp(lr) - 1
        return -float((betaln(y + p * M, n - y + (1 - p) * M) - betaln(p * M, (1 - p) * M)).sum())

    r = minimize_scalar(nll, bounds=(np.log(1e-6), np.log(0.9)), method="bounded", options=dict(xatol=1e-6))
    binom = -float((y * np.log(p) + (n - y) * np.log1p(-p)).sum())
    return float(np.exp(r.x)) if r.fun < binom else 0.0


class SlabSim:
    def __init__(self, build, threads):
        so = build / "libnucslab.so"
        self.cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                    str(Path(__file__).with_name("nucslab.cpp")), "-o", str(so)]
        subprocess.run(self.cmd, check=True)
        self.f, self.threads = ctypes.CDLL(str(so)).nucslab, threads
        self.f.restype = None
        self.f.argtypes = [ctypes.c_int] * 2 + [ctypes.c_double] * 7 + [ctypes.c_long, ctypes.c_uint64, ctypes.c_int] \
            + [ctypes.c_void_p] * 3

    def __call__(self, L, I, vn, vs, r0, ti, ta, tb, n=N_SLAB, G=G_SLAB, seed=SEED_SLAB):
        a, b, team = np.empty(n), np.empty(n), ctypes.c_int(0)
        s = int.from_bytes(hashlib.sha256(f"{seed} {L}".encode()).digest()[:8], "little")
        self.f(L, G, I, vn, vs, r0, ti, ta, tb, n, s, self.threads, ctypes.byref(team), a.ctypes.data,
               b.ctypes.data)
        if not 1 <= team.value <= self.threads:
            raise SystemExit(f"{team.value} threads, asked for {self.threads}")
        return a, b


def run(fits, U, Y, bts, sim):
    """U[set][cell] = u of the parents, Y[(T, h, L, r)] = growth of the parents. Returns everything that is saved."""
    out = {}
    stat = {k: {c: (float(u.mean()), float(u.std(ddof=1))) for c, u in q.items()} for k, q in U.items()}
    for sp in SPLITS:
        s = fits[sp]
        C = [c for c in sn.CELLS if in_split(sp, *c)]
        dt = lambda c: bts[c][0][-1] - bts[c][0][3]
        wid = cl.lsq([width_x(*c[:2], dt(c)) for c in C], np.log([stat["stage1"][c][1] for c in C]))
        g = {}
        for (T, h, L, r), y in Y.items():
            if in_split(sp, T, h, L):
                k = g.setdefault((T, h, r), [0, 0])
                k[0], k[1] = k[0] + int(y[:FIT_J].sum()), k[1] + FIT_J
        beta = logistic([disk_x(*k) for k in g], [q[0] for q in g.values()], [q[1] for q in g.values()])
        slab = []
        for T, h, L in list(sn.CELLS) + ([c + (L,) for c in HOLD for L in dd.SMALL] if sp == "F" else []):
            bt, cut = bts[(T, h, L)]
            ta, tb, v, m = bt[3], bt[-1], s.v(T, h), plan.magnetisation(T)
            share = {}
            for f in ("3a", "3b"):
                p = cl.par3(s, s.c3[f], T, h)
                fa, fb = sim(L, p["I"], p["v"], v, p["r0"], p["t_i"], ta, tb)
                share[f] = float(m * L * (fb - fa).mean() / (2 * (tb - ta)))
            slab.append(dict(T=T, h=h, L=L, t_a=ta, t_b=tb, cut=cut, in_fit=in_split(sp, T, h, L) and (T, h) in CONDS,
                             outside_temperature=T < 1.8, sd=float(np.exp(np.dot(wid, width_x(T, h, tb - ta)))),
                             mean={"2": slab_alone(m, v, L, ta, tb), **{f: slab_alone(m, v, L, ta, tb) + share[f] for f in share}}))
        disk = [dict(T=T, h=h, r=r, p=float(expit(np.dot(disk_x(T, h, r), beta))), outside_temperature=T < 1.8,
                     sizes=[L for L in dd.SMALL if plan.disk_allowed(r, L, 2)])
                for T, h in CONDS + (HOLD if sp == "F" else []) for r in RADII]
        out[sp] = dict(width=wid.tolist(), disk_beta=beta.tolist(), slab=slab, disk=disk)
    # condition errors: per left-out field, then pooled over the fields a split may use
    logs, groups = {}, {}
    for sp, h in FIELDS.items():
        logs[sp] = [float(np.log(stat["stage1"][(q["T"], h, q["L"])][0] / q["mean"]["2"])) for q in out[sp]["slab"]
                    if q["h"] == h and not q["cut"]]
        groups[sp] = []
        for q in out[sp]["disk"]:
            y = [Y[(q["T"], h, L, q["r"])][:FIT_J] for L in q["sizes"]] if q["h"] == h else []
            if y:
                groups[sp].append((int(np.sum(y)), int(np.size(y)), q["p"], q["r"]))
    for sp in SPLITS:
        use = [k for k in FIELDS if k != sp]
        e = np.array([x for k in use for x in logs[k]])
        out[sp]["sigma_slab"] = float(np.sqrt((e ** 2).mean()))
        # the H fits have no r = 8, 10 (too large for L = 32) but F has: F takes the radii that the H fits had
        small = max(r for r in RADII if plan.disk_allowed(r, 32, 2))
        rho = {k: beta_rho(*zip(*[x[:3] for f in use for x in groups[f] if x[3] <= top]))
               for k, top in (("fitted_radii", small), ("all_radii", max(RADII)))}
        out[sp].update(rho_disk=rho["fitted_radii" if sp == "F" else "all_radii"], rho_disk_both=rho)
        out[sp]["error_fields"] = [FIELDS[k] for k in use]
    # checks: new slabs, left-out disk parents, and the left-out fields
    chk = dict(slab=[], disk=[], left_out_slab=logs, left_out_disk={
        k: [dict(grow=y, n=n, p=p, r=r) for y, n, p, r in g] for k, g in groups.items()})
    for q in out["F"]["slab"]:
        c = (q["T"], q["h"], q["L"])
        if c in stat["stage1"]:
            chk["slab"].append(dict(T=c[0], h=c[1], L=c[2], cut=q["cut"], sd_predicted=q["sd"], mean_predicted=q["mean"],
                                    **{f"{k}_{n}": stat[k][c][i] for k in stat for i, n in enumerate(("mean", "sd"))}))
    for q in out["F"]["disk"]:
        if (q["T"], q["h"]) in CONDS:
            y = np.concatenate([Y[(q["T"], q["h"], L, q["r"])][FIT_J:] for L in q["sizes"]])
            chk["disk"].append(dict(T=q["T"], h=q["h"], r=q["r"], n=len(y), p=q["p"], measured=float(y.mean())))
    return dict(splits=out, checks=chk, t_dof=NU)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    import alock
    spec = alock.doc_path("candidate_spec")                     # its sha256 goes into env.json
    d, out, t0 = Path(a.fit), Path(a.out), time.time()
    sums = dict(reversed(l.split()) for l in (d / "SHA256SUMS").read_text().splitlines())
    if any(sha(d / f"fit_{s}.json") != sums[f"fit_{s}.json"] for s in SPLITS):
        raise SystemExit("the fits differ from their SHA256SUMS")
    out.mkdir(parents=True)
    nat, clk = (json.loads(cl.IN[k].read_text()) for k in ("natural", "clock"))
    if sha(cl.IN["clock"])[:8] != dd.CLK_SHA:
        raise SystemExit("not the expected stage2_clock.json")
    s2, pc = clk["slab"]["regression"]["forms"]["s2"]["params"], nat["regression"]["aligned"]["forms"]["c"]["params"]
    tau = sn.load(str(A / "stage1/out"), "aligned")
    bts = {c: schedule(s2, *c, float(sn.quant(t, 0.5))) for c, t in zip(sn.CELLS, tau["tau"])}
    bts.update({c + (L,): schedule(s2, *c, L, float(np.exp(sn.predict("c", pc, *c, L)))) for c in HOLD for L in dd.SMALL})
    with Pool(min(a.threads, 12)) as p:
        S = p.map(slab_u, [(f, bts) for f in files(("stage1", "cfm"), "slab")], 1)
        D = p.map(disk_y, files(("dd",), "disk"), 1)
    U, Y = {"stage1": {}, "cfm": {}}, {k: y for k, y, _ in D}
    for src, c, u, _ in S:
        if c in U[src]:
            raise SystemExit(f"two slab files for {src} {c}")
        U[src][c] = u
    want = {(*c, L, r) for c in CONDS for L in dd.SMALL for r in RADII if plan.disk_allowed(r, L, 2)}
    if any(set(q) != set(sn.CELLS) for q in U.values()) or set(Y) != want or len(D) != len(want):
        raise SystemExit("slab or disk cells are missing")
    sim = SlabSim(out, a.threads)
    cl.write(out, "obs.json", run({s: Fit(d, s) for s in SPLITS}, U, Y, bts, sim))
    here = Path(__file__).resolve()
    cl.write(out, "env.json", dict(
        script_sha256=sha(here), classical_sha256=sha(cl.__file__), cpp_sha256=sha(here.with_name("nucslab.cpp")),
        lib_sha256=sha(out / "libnucslab.so"), compile_command=sim.cmd, compiler=compiler(), spec_sha256=sha(spec),
        modules={m.__name__: sha(m.__file__) for m in (plan, sn, dd, lib)}, fit=str(d), fit_sums_sha256=sha(d / "SHA256SUMS"),
        inputs={k: sha(cl.IN[k]) for k in ("natural", "clock")}, natural_inputs=tau["inputs"],
        data=sorted(x[3] for x in S) + sorted(x[2] for x in D), python=platform.python_version(), numpy=np.__version__,
        host=platform.node(), threads=a.threads, params=dict(n_slab=N_SLAB, g_slab=G_SLAB, seed=SEED_SLAB, fit_j=FIT_J),
        seconds=time.time() - t0))
    (out / "SHA256SUMS").write_text("".join(f"{sha(out / k)}  {k}\n" for k in ("env.json", "libnucslab.so", "obs.json")))
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
