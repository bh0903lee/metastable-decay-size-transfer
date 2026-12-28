"""The choices, the refits and the measured curves from the bought parents. Nothing here reads a true curve.

Usage (repository root, CPU), in this order; a command that was stopped is started again and continues:
  policy_apply.py fit TABLES OBS WORK [--cond TAG] [--threads 6]      WORK/fit_<tag>.json: counts, choices, fitted constants of every pool
  policy_apply.py curves TABLES WORK --part i/n [--threads 6]         WORK/curves/<key>.npz: the refitted curves, one file for each fit
  policy_apply.py collect TABLES WORK                                 WORK/pred_<tag>.npz, pred_<tag>.json: all curves and choices of a condition

OBS: npz with <tag>_L<L> = number of the record interval [pool, parent]. No tau is passed.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
import policy_tables as pt                                      # noqa: E402
from policy import c                                            # noqa: E402

SEED_G = 20261223
EPSILONS = dict(main=P.EPS, eps_small=P.VARIANTS["eps_small"][0], eps_large=P.VARIANTS["eps_large"][0])


def put(f, data):
    """Give the file its name only when it is complete."""
    tmp = f.with_name(f".{f.name}.{platform.node()}.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, f)


def put_json(f, v):
    put(f, (json.dumps(c.plain(v), allow_nan=False) + "\n").encode())


def machine(sim):
    """What computed a file: the machine, the libraries, the compiler and the program it built."""
    so = Path(sim.cmd[-1])
    return dict(host=platform.node(), libc=" ".join(platform.libc_ver()), python=platform.python_version(), numpy=np.__version__, command=[Path(x).name for x in sim.cmd],
                compiler=subprocess.run([sim.cmd[0], "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0], library_sha256=c.sha(so))


def conditions(tables, only=None):
    v = [x for x in tables["conditions"] if "parents" in x and only in (None, x["tag"])]
    if not v:
        raise SystemExit("no such condition")
    return v


def stamp(tables_file):
    return dict(tables=c.sha(tables_file), code=pt.code())


def same(f, want):
    """A finished file of another table or code is refused."""
    v = json.loads(f.read_text())
    if v["stamp"] != want:
        raise SystemExit(f"{f} was made from other tables or code")
    return v


def full(cell, names):
    return np.array([np.interp(np.arange(cell["W"]), cell["times"], cell["S"][k]) for k in names])


def new_refit(sim, one):
    return P.Refit(sim, one["gv"], one["I3"], one["t3"], one["r0"], one["bt"], one["hi"])


# ---- fit
def fit(one, k, budgets, pools, sim):
    """k[L]: interval numbers [pool, parent]."""
    sizes, bt = list(one["bt"]), one["bt"]
    Q = {s: {L: np.array([P.shares(np.array(one["cells"][L]["S"][a]), one["cells"][L]["times"], bt[L]) for a in names]) for L in sizes} for s, names in pt.SETS.items()}
    cand = {L: full(one["cells"][L], P.NAMES) for L in sizes}
    R, out = new_refit(sim, one), {N: [{} for _ in range(pools)] for N in budgets}
    for N in budgets:
        for p, r in enumerate(out[N]):
            n = {L: P.counts(k[L][p], one["parents"][N][L], len(bt[L])) for L in sizes}
            r.update(counts=n, measured=P.counts(k[max(sizes)][p], one["parents_measured"][N], len(bt[max(sizes)])), pick={}, tie={}, fit={})
            rules = {v: (Q["main"], "main", *x) for v, x in P.VARIANTS.items()} | {s: (Q[s], s, *P.VARIANTS["main"]) for s in pt.SETS if s != "main"}
            for v, (q, s, eps, prior, factor) in rules.items():
                ll = P.loglik(q, n, eps)
                got = {L: P.choose(ll, np.array(x["D"][s]), prior, factor) for L, x in one["cells"].items()}
                r["pick"][v], r["tie"][v] = {L: g[0] for L, g in got.items()}, {L: g[2] for L, g in got.items()}
                if v == "main" or s != "main":
                    r.setdefault("loglik", {})[v], r.setdefault("posterior", {})[v] = ll, next(iter(got.values()))[1]
            i, t = P.by_loss(cand, {L: P.measured(n[L], np.array(bt[L]), one["cells"][L]["W"]) for L in sizes})
            r["pick"]["by_loss"], r["tie"]["by_loss"] = dict.fromkeys(one["cells"], i), dict.fromkeys(one["cells"], t)
    for v, eps in EPSILONS.items():                             # one table at a time
        tab = R.table(eps)
        for N in budgets:
            for r in out[N]:
                f = R.fit(tab, r["counts"])
                r["fit"][v] = f if v == "main" else dict(R1=f["R1"])
    return out


# ---- curves
def key(one, f):
    return hashlib.sha256(f"{one['tag']} {float(f['I']).hex()} {f['t_i']}".encode()).hexdigest()[:20]


def jobs(tables, work, want):
    """{key: (condition, I, t_i)} of every fit that did not fail; a failed one takes the frozen curve of candidate 3."""
    out = {}
    for one in conditions(tables):
        for pools in same(work / f"fit_{one['tag']}.json", want)["budgets"].values():
            for r in pools:
                for v in r["fit"].values():
                    for f in v.values():
                        if not f["failed"]:
                            out[key(one, f)] = (one, f["I"], f["t_i"])
    return out


def curves(tables, work, want, part, sim):
    i, n = map(int, part.split("/"))
    if not 0 <= i < n:
        raise SystemExit("part is i/n, i from 0")
    J, d, seen = jobs(tables, work, want), work / "curves", set()
    d.mkdir(exist_ok=True)
    mine = sorted(J, key=lambda k: (J[k][0]["tag"], k))[i::n]
    host = json.dumps(machine(sim), sort_keys=True)
    for m, k in enumerate(mine):
        one, I, t = J[k]
        f = d / f"{k}.npz"
        if f.exists():
            continue
        R = new_refit_curves(sim, one)
        if one["tag"] not in seen:                              # this machine repeats the frozen curve of candidate 3
            L = min(one["cells"])
            x = one["cells"][L]
            if not np.allclose(R.curve(L, x["W"], one["I3"], one["t3"])[x["times"]], x["S"]["3"], atol=2e-9, rtol=0):
                raise SystemExit(f"{one['tag']}: candidate 3 is not repeated here")
            seen.add(one["tag"])
        S = {f"L{L}": R.curve(L, x["W"], I, t)[x["times"]] for L, x in one["cells"].items()}
        tmp = d / f".{k}.{platform.node()}.{os.getpid()}.npz"
        np.savez(tmp, I=I, t_i=t, host=host, stamp=json.dumps(want, sort_keys=True), **S)
        os.replace(tmp, f)
        print(m + 1, "of", len(mine), one["tag"], flush=True)
    print("part done", flush=True)


def new_refit_curves(sim, one):
    """Only .curve is used: no table of shares is simulated."""
    return new_refit(sim, dict(one, bt={}))


# ---- collect
def collect(one, budgets, pools, fitted, work, want):
    """Curves [number, grid] of every scored size, and for every method the number of its curve for [budget, pool]."""
    names, Ls = list(pt.CURVES), list(one["cells"])
    bank = {L: [np.array(one["cells"][L]["S"][k]) for k in names] for L in Ls}
    method, stat, made = {}, {}, set()
    count = dict(flat_tail={}, tie={}, failed={}, R2_delay_top={})

    def add(name, curves_of):
        idx = np.zeros((len(budgets), pools), int)
        for a, N in enumerate(budgets):
            for p in range(pools):
                S = curves_of(N, p)
                idx[a, p] = len(bank[Ls[0]])
                for L in Ls:
                    bank[L].append(S[L])
        method[name] = {L: idx for L in Ls}

    def stored(f):
        if f["failed"]:
            return {L: np.array(one["cells"][L]["S"]["3"]) for L in Ls}
        with np.load(work / "curves" / f"{key(one, f)}.npz") as z:
            if z["stamp"].item() != json.dumps(want, sort_keys=True) or z["I"].item() != f["I"] or z["t_i"].item() != f["t_i"]:
                raise SystemExit(f"{z.zip.filename} was made from other tables or code")
            made.add(z["host"].item())
            return {L: z[f"L{L}"] for L in Ls}
    big = max(one["bt"])
    add("measured", lambda N, p: {L: P.measured(np.array(fitted[N][p]["measured"]), np.array(one["bt"][big]), x["W"])[x["times"]] for L, x in one["cells"].items()})
    add("R1", lambda N, p: stored(fitted[N][p]["fit"]["main"]["R1"]))
    add("R2", lambda N, p: stored(fitted[N][p]["fit"]["main"]["R2"]))
    for v in ("eps_small", "eps_large"):
        add(f"R1:{v}", lambda N, p: stored(fitted[N][p]["fit"][v]["R1"]))
    for v in fitted[budgets[0]][0]["pick"]:
        at = np.array([names.index(k) for k in pt.SETS.get(v, P.NAMES)])
        method[f"pick:{v}"] = {L: at[np.array([[r["pick"][v][str(L)] for r in fitted[N]] for N in budgets])] for L in Ls}
    sizes = list(one["bt"])
    for a, N in enumerate(budgets):
        stat[N] = []
        for p, r in enumerate(fitted[N]):
            n = {L: np.array(r["counts"][str(L)]) for L in sizes}
            S = {k: {L: bank[L][names.index(k)] for L in sizes} for k in P.NAMES} | {k: {L: bank[L][method[k][L][a, p]] for L in sizes} for k in ("R1", "R2")}
            g = {}
            for j, (k, s) in enumerate(S.items()):              # the stream depends only on condition, budget, pool and method
                rng = np.random.default_rng([SEED_G, round(one["T"] * 10), round(one["h"] * 100), N, p, j])
                if k in ("R1", "R2") and r["fit"]["main"][k]["failed"]:
                    g[k] = g["3"]                               # the same curve: not another sample of it
                    continue
                g[k] = P.fit_statistic({L: P.shares(s[L], one["cells"][L]["times"], one["bt"][L]) for L in sizes}, n, P.EPS, rng)
            stat[N].append(g)
        count["flat_tail"][N] = sum(r["measured"][-1] > 0 and r["measured"][-2] == 0 for r in fitted[N])
        count["tie"][N] = {v: sum(any(r["tie"][v].values()) for r in fitted[N]) for v in fitted[N][0]["tie"]}
        count["failed"][N] = {f"{k}:{v}": sum(r["fit"][v][k]["failed"] for r in fitted[N]) for v, x in fitted[N][0]["fit"].items() for k in x}
        count["R2_delay_top"][N] = sum(r["fit"]["main"]["R2"]["t_i"] == one["hi"] for r in fitted[N])
    for L in Ls:
        b = np.array(bank[L])
        if not (np.isfinite(b).all() and (b[:, 0] == 1).all() and b.min() >= 0 and b.max() <= 1 and (np.diff(b, axis=1) <= 1e-12).all()):
            raise SystemExit(f"{one['tag']} L{L}: not a survival curve")
        bank[L] = b
    arrays = {f"curves_L{L}": b for L, b in bank.items()} | {f"{m}|L{L}": v[L] for m, v in method.items() for L in Ls}
    return arrays, dict(names=names, fit_statistic=stat, count=count, machines=[json.loads(x) for x in sorted(made)])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for name, args in (("fit", ("tables", "obs", "work")), ("curves", ("tables", "work")), ("collect", ("tables", "work"))):
        p = sub.add_parser(name)
        for k in args:
            p.add_argument(k, type=Path)
        p.add_argument("--threads", type=int, default=6)
        if name == "fit":
            p.add_argument("--cond")
        if name == "curves":
            p.add_argument("--part", required=True)
    a = ap.parse_args()
    tables, want = pt.load(a.tables), stamp(a.tables)
    if tables["sha256"]["code"] != want["code"]:
        raise SystemExit("the tables were made with other code")
    a.work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sim = None if a.what == "collect" else c.Sim(Path(tmp), a.threads)
        if a.what == "curves":
            curves(tables, a.work, want, a.part, sim)
        elif a.what == "fit":
            want_obs = dict(want, obs=c.sha(a.obs))
            for one in conditions(tables, a.cond):
                f = a.work / f"fit_{one['tag']}.json"
                if f.exists():
                    if same(f, want)["obs"] != want_obs["obs"]:
                        raise SystemExit(f"{f} was made from other parents")
                    continue
                with np.load(a.obs) as z:
                    k = {L: z[f"{one['tag']}_L{L}"] for L in one["bt"]}
                if any(len(x) != tables["pools"] or x.min() < 0 or x.max() > len(one["bt"][L]) for L, x in k.items()):
                    raise SystemExit(f"{one['tag']}: not the pools or the intervals of the tables")
                put_json(f, dict(stamp=want, obs=want_obs["obs"], machine=machine(sim), budgets=fit(one, k, tables["budgets"], tables["pools"], sim)))
                print(one["tag"], "fitted", flush=True)
        else:
            for one in conditions(tables):
                v = same(a.work / f"fit_{one['tag']}.json", want)
                arrays, info = collect(one, tables["budgets"], tables["pools"], {int(N): x for N, x in v["budgets"].items()}, a.work, want)
                with tempfile.TemporaryFile() as b:
                    np.savez_compressed(b, **arrays)
                    b.seek(0)
                    put(a.work / f"pred_{one['tag']}.npz", b.read())
                put_json(a.work / f"pred_{one['tag']}.json", dict(stamp=want, obs=v["obs"], npz=c.sha(a.work / f"pred_{one['tag']}.npz"), **info))


if __name__ == "__main__":
    main()
