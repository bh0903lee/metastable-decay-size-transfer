"""The tables that are frozen before the first query.

Usage (repository root, CPU):
  policy_tables.py dev MODELS PLAN_2 OUT_DIR              development test b: tables.json, obs.npz, truth.npz
  policy_tables.py final MODELS PLAN_88 CHECK_88 OUT_DIR  tables.json of the 88 final cells. It prints no value

tables.json: budgets, pools, conditions = [dict(tag, T, h, cells = {L: W, times, S = {name: curve on times}, D = {set: loss matrix}},
  and where parents are bought: gv, I3, t3, r0, hi, hat, bt = {L: records}, parents = {N: {L: n}}, parents_measured = {N: n})]
Names of curves: 1-5, KJMA, K2, K3 (theory), 4s0 ... 5s2 (one training seed). Sets: main, seed0, seed1, seed2.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy as P                                              # noqa: E402
import search                                                   # noqa: E402
from policy import ROOT, c, dd, rf                              # noqa: E402

SMALL = (24, 32, 48, 64)
POOLS, BLOCK = 64, 2048
DEV = dict(budgets=(64, 256, 1024), pools=4, step=512)
CURVES = (*P.NAMES, "KJMA", "K2", "K3", *(f"{k}s{s}" for k in "45" for s in range(3)))
SETS = dict(main=P.NAMES, **{f"seed{s}": ("1", "2", "3", f"4s{s}", f"5s{s}") for s in range(3)})


def tag(T, h):
    return f"T{T}_h{h}"


def curve_file(f):
    return {(r["T"], r["h"], r["L"]): r for r in json.loads(Path(f).read_text())}


def cell(q, W, old, theory, form, tau):
    """old, theory: rows of the curve files; form: {1, 2, 3: form}; tau[k]: reversal times [seed, parent] of candidate k."""
    g = dd.eval_grid(W)
    for r in (old, theory):
        if r["W"] != W or r["times"] != g.tolist():
            raise SystemExit(f"{q}: another window or grid")
    S = {k: old["S"][form[k]] for k in "123"}
    S.update(KJMA=old["S"]["KJMA-" + form["3"]], K2=theory["S"]["K2"], K3=theory["S"]["K3"])
    for k, t in tau.items():
        S[k] = dd.curve(np.concatenate(t), W)[g]
        S.update({f"{k}s{s}": dd.curve(x, W)[g] for s, x in enumerate(t)})
    S = {k: np.round(S[k], 9) for k in CURVES}
    for k, s in S.items():
        if not (np.isfinite(s).all() and s[0] == 1 and s.min() >= 0 and (np.diff(s) <= 1e-12).all()):
            raise SystemExit(f"{q} {k}: not a survival curve")
    full = {k: np.interp(np.arange(W), g, s) for k, s in S.items()}
    return dict(W=W, times=g.tolist(), S={k: s.tolist() for k, s in S.items()}, D={k: P.losses(np.array([full[x] for x in v])).tolist() for k, v in SETS.items()})


def bought(T, h, fit, form3, budgets):
    """What the purchase and the refit need."""
    sp, f3 = fit["speed"], fit["cand3"][form3]
    x, o = c.Split.xv(sp["chosen"], T, h)
    hat = {L: float(np.exp(c.sn.predict("c", np.array(fit["regression_c"]), T, h, L))) for L in SMALL}
    bt = {L: [int(t) for t in rf.plan.schedule(hat[L], 10 ** 7)] for L in SMALL}
    n = P.parents(T, h, bt, budgets)
    return dict(gv=f3["g"] * float(np.exp(np.dot(x, sp["params"][sp["chosen"]]) + o)), I3=c.get_I(f3["p_I"], {}, T, h), t3=int(round(c.get_t(f3["p_t"], {}, T, h))),
                r0=rf.plan.critical_radius(T, h), hi=int(min(hat.values())), hat=hat, bt=bt, parents={N: v[0] for N, v in n.items()}, parents_measured={N: v[1] for N, v in n.items()})


def dev(models, plan2, out):
    d = c.load_inputs()[0]
    tr = {q: (int(d["W"][i]), d["tau"][i]) for i, q in enumerate(rf.sn.CELLS)}
    choice = json.loads((rf.M / "loss_matrix.json").read_text())["choice"]
    form45 = json.loads((ROOT / "results/a_dev/refit_v2/env.json").read_text())["nested"]["forms"]
    jobs = json.loads(plan2.read_text())["jobs"]
    used = [plan2]
    conds, obs, truth = [], {}, {}
    for sp, h in c.FIELDS.items():
        form = {k: choice[k]["nested"][sp]["chosen"] for k in "123"}
        files = [rf.M / f"curves_{sp}.json", ROOT / f"results/models/theory_v1/curves_{sp}.json", rf.M / f"fit_{sp}.json", ROOT / f"results/a_dev/refit_v2_curves/curves_{sp}.json"]
        used += files
        old, theory, fit, merged = curve_file(files[0]), curve_file(files[1]), json.loads(files[2].read_text()), curve_file(files[3])
        for T in rf.sn.TS:
            one = dict(tag=tag(T, h), T=T, h=h, **bought(T, h, fit, form["3"], DEV["budgets"]), cells={})
            for L in SMALL:
                q, tau = (T, h, L), {}
                W, t = tr[q]
                for k, kind in (("4", "cnn"), ("5", "attention")):
                    J = sorted((j for j in jobs if j["kind"] == kind and j["split"] == sp and f"{k}:{search.setting(j)}" == form45[sp][k]), key=lambda j: j["seed"])
                    if [j["seed"] for j in J] != [0, 1, 2]:
                        raise SystemExit(f"{sp} {kind}: three seeds expected")
                    tau[k] = [search.read_tau(models, j, [*q, W]) for j in J]
                one["cells"][L] = cell(q, W, old[q], theory[q], form, tau)
                if any(not np.allclose(one["cells"][L]["S"][k], merged[q]["S"][form45[sp][k]], atol=2e-9, rtol=0) for k in "45"):
                    raise SystemExit(f"{q}: not the expected curves of candidates 4 and 5")
                most = max(max(v[L] for v in one["parents"].values()), *(one["parents_measured"].values() if L == 64 else [0]))
                if most > DEV["step"] or len(t) != 2 * BLOCK:
                    raise SystemExit(f"{q}: {most} parents do not fit")
                obs[f"{one['tag']}_L{L}"] = np.stack([rf.intervals(t[p * DEV["step"]:p * DEV["step"] + most], np.array(one["bt"][L])) for p in range(DEV["pools"])])
                truth[f"{one['tag']}_L{L}"] = np.stack([t[BLOCK::2], t[BLOCK + 1::2]])
            conds.append(one)
    out.mkdir(parents=True)
    write(out, dict(what="development test b", budgets=DEV["budgets"], pools=DEV["pools"], conditions=conds), used)
    np.savez_compressed(out / "obs.npz", **obs)
    np.savez_compressed(out / "truth.npz", **truth)


def final(models, plan88, check88, out):
    import predict88
    pl, ck = (json.loads(f.read_text()) for f in (plan88, check88))
    if ck["sha256"]["plan"] != c.sha(plan88):
        raise SystemExit("the check belongs to another plan")
    jobs = {(j["kind"], *j["cell"][:3], j["seed"]): j for part in pl["parts"] for j in part}
    form = {k: v["chosen"] for k, v in json.loads((rf.M / "loss_matrix.json").read_text())["choice"].items()}
    files = [rf.M / "curves_F.json", ROOT / "results/models/theory_v1/curves_F.json", rf.M / "fit_F.json", rf.M / "loss_matrix.json"]
    old, theory, fit = curve_file(files[0]), curve_file(files[1]), json.loads(files[2].read_text())

    def read(j):
        T, h, L, W = j["cell"]
        f = predict88.folder(models, j) / f"tau_T{T}_h{h}_L{L}.npz"
        if c.sha(f) != ck["files"][str(f.relative_to(models))]:
            raise SystemExit(f"{f} is not the checked file")
        with np.load(f) as z:
            return np.where(z["tau"] < 0, W + 1, z["tau"])
    conds = {}
    for T, h, L in c.targets("F"):
        if (T, h) not in conds:
            conds[T, h] = dict(tag=tag(T, h), T=T, h=h, **(bought(T, h, fit, form["3"], P.BUDGETS) if dd.is_holdout(T, h) else {}), cells={})
        J = {k: [jobs[kind, T, h, L, s] for s in range(3)] for k, kind in (("4", "cnn"), ("5", "attention"))}
        conds[T, h]["cells"][L] = cell((T, h, L), J["4"][0]["cell"][3], old[T, h, L], theory[T, h, L], form, {k: [read(j) for j in v] for k, v in J.items()})
    for one in conds.values():
        if "parents" in one and max(max(max(v.values()) for v in one["parents"].values()), *one["parents_measured"].values()) > BLOCK:
            raise SystemExit(f"{one['tag']}: a pool needs more than {BLOCK} parents")
    if sum(len(x["cells"]) for x in conds.values()) != 88 or sum("parents" in x for x in conds.values()) != 7:
        raise SystemExit("88 cells and 7 conditions with purchases expected")
    out.mkdir(parents=True)
    write(out, dict(what="final", budgets=P.BUDGETS, pools=POOLS, conditions=list(conds.values())), [*files, plan88, check88])


def write(out, v, used):
    c.write(out, "tables.json", dict(v, single=P.SINGLE, sha256=dict(code=code(), inputs={str(f): c.sha(f) for f in used})))


def code():
    here = Path(__file__).resolve().parent
    return {f: c.sha(here / f) for f in ("policy.py", "policy_tables.py", "policy_apply.py", "classical.py", "nucgrow.cpp")} | \
        {Path(m.__file__).name: c.sha(m.__file__) for m in (rf, dd, rf.plan, rf.sn)}


def load(f):
    """tables.json with numbers as keys again."""
    v = json.loads(Path(f).read_text())
    num = lambda x: {int(k): y for k, y in x.items()}
    for one in v["conditions"]:
        one["cells"] = num(one["cells"])
        if "bt" in one:
            one.update(bt=num(one["bt"]), parents={N: num(x) for N, x in num(one["parents"]).items()}, parents_measured=num(one["parents_measured"]))
    return v


if __name__ == "__main__":
    a = [Path(x) for x in sys.argv[2:]]
    dict(dev=dev, final=final)[sys.argv[1]](*a)
