"""The folder of copies that A_POLICY binds, and its ROLES.json. It registers nothing and prints no prediction.

Usage (root of the canonical tree, python, CPU), after policy_tables.py final and freeze.py predictions:
  freeze_files.py MODELS PLAN_88 CHECK_88 TABLES PREDICTIONS OUT      OUT: a new folder inside the tree, outside main/, registry/ and locks/
Then: freeze.py policy OUT/ROLES.json locks/A_POLICY.json

Every value is read from the code or from a result file. Written here: seeds.json (random seeds, the fixed rules, the refit and its constants),
learned_files.json (digests of the predictions, the six runs with their settings, and the code that made them), SHA256SUMS. All the rest are copies.

Inputs that are not part of this repository, by environment variable: the three specification documents
(alock.DOC_ENV: SCORING_SPEC_PATH, POLICY_SPEC_PATH, CANDIDATE_SPEC_PATH), copied into OUT under their own names, and
WORK_SPLIT_SCRIPT_PATH, the script that shared the prediction jobs of PLAN_88 among cards, whose sha256 is recorded in
learned_files.json under its file name with that of the other prediction code."""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze                                                   # noqa: E402
import policy as P                                              # noqa: E402
import policy_apply as pa                                       # noqa: E402
import policy_score as ps                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
import predict88                                                # noqa: E402
from loaders import alock, plan                                 # noqa: E402
from policy import c, dd, rf                                    # noqa: E402

HERE = Path(__file__).resolve().parent
DEV_POOLS = HERE.parents[1] / "results/a_dev/refit_v2/pools.json"  # losses of the candidates in the development test
PREDICTION_CODE = ("predict88.py", "rollout.py", "learned.py", "search.py", "runstore.py")


def work_split_script():
    """Path of the script that shared the prediction jobs among cards (WORK_SPLIT_SCRIPT_PATH)."""
    p = os.environ.get("WORK_SPLIT_SCRIPT_PATH", "")
    need(bool(p) and Path(p).is_file(), "set WORK_SPLIT_SCRIPT_PATH to the path of the script that shared the prediction jobs")
    return Path(p)


def need(ok, text):
    if not ok:
        raise SystemExit(text)


def rule(pools):
    """Candidate of the rule by temperature: smallest mean loss over the four fields and L = 48, 64; T = 1.6 takes the
nearest T."""
    best = {}
    for T in sorted({x["T"] for x in pools}):
        rows = [x["candidates"][L] for x in pools if x["T"] == T for L in ("48", "64")]
        need(len(rows) == 8, f"T={T}: four fields and two sizes expected")
        best[T] = min(P.NAMES, key=lambda k: sum(r[k] for r in rows) / len(rows))
    return {str(T): best[min(best, key=lambda t: abs(t - T))] for T in plan.AB_T}


def seeds(tab, pools, rollout, training):
    """rollout: seeds of the jobs of plan_88; training: {run: seeds in its config.json}."""
    by_T = rule(pools)
    need(set(by_T.values()) == {P.SINGLE}, f"the rule by temperature must take candidate {P.SINGLE} everywhere, not {by_T}")
    buy = [x for x in tab["conditions"] if "bt" in x]
    return dict(
        seeds=dict(refit_tables=rf.SEED_LIK, simulation_of_predictions=c.SEED_PRED, goodness_of_fit=pa.SEED_G, resampling=ps.SEED_BOOT,
                   fit_of_candidate_3=c.SEED_FIT, rollout_of_candidates_4_and_5=rollout, training_of_candidates_4_and_5=training),
        use=dict(refit_tables="policy.py Refit.__init__: sha256 of '<seed> <L>' (classical.py Sim)",
                 simulation_of_predictions="refitted curves (policy.py Refit.curve), candidate 3 (classical.py) and the theory K2, K3 (theory.py): sha256 of '<seed> <L>' (classical.py Sim)",
                 goodness_of_fit="policy_apply.py: default_rng([seed, 10 T, 100 h, N, pool, j])",
                 resampling="policy_score.py: default_rng of [seed, 10 T, 100 h] for the pools, [seed, 10 T, 100 h, L] for the true parents, [seed, 10 T, 100 h, L, parents] for the sampling noise",
                 fit_of_candidate_3="classical.py Sim, before the freeze", rollout_of_candidates_4_and_5="rollout.py cell_seed: sha256 of [seed, T, h, L], before the freeze",
                 training_of_candidates_4_and_5="seed of the run in config.json (the validation sample has a fixed seed in learned.py), before the freeze"),
        numbers=dict(refit_parents=rf.NSIM, prediction_parents=c.N_PRED, grid_of_simulation=c.G_PRED, log10_rho=[float(c.RHO[0]), float(c.RHO[-1]), len(c.RHO)], goodness_repeats=P.G_REP,
                     resamples=ps.BOOT, rollout_parents_per_seed=predict88.N),
        rules=dict(eps=P.EPS, m=ps.M, delta=ps.DELTA, single=P.SINGLE, rule_by_temperature=by_T, budgets=list(P.BUDGETS), pools=pt.POOLS),
        refit=dict(procedure="policy.py Refit, policy_apply.py fit and curves", main="R1",
                   constants={x["tag"]: dict(g_v=x["gv"], I_candidate_3=x["I3"], t_i=x["t3"], r_c=x["r0"], t_i_max=x["hi"]) for x in buy}))


def main():
    models, plan88, check88, tables, predictions, out = map(Path, sys.argv[1:])
    root = Path(plan.ROOT).resolve()
    out = out.resolve()
    need(root in out.parents and out.relative_to(root).parts[0] not in ("main", "registry", "locks"), "OUT must be inside the tree, outside main/, registry/ and locks/")
    tab, ck, inputs = json.loads(tables.read_text()), json.loads(check88.read_text()), json.loads(tables.read_text())["sha256"]["inputs"]
    need(tab["what"] == "final" and tab["sha256"]["code"] == pt.code(), "the tables were not made by this code")
    need({c.sha(plan88), c.sha(check88), c.sha(rf.M / "fit_F.json")} <= set(inputs.values()) and ck["sha256"]["plan"] == c.sha(plan88), "the tables were made from another plan, check or fit")
    need(json.loads(predictions.read_text()) == json.loads(json.dumps(freeze.predictions(tables))), "the predictions are not those of the tables")
    need(all(c.sha(HERE / k) == v for k, v in ck["made"]["code"].items()) and c.sha(HERE / "predict88.py") == ck["sha256"]["script"], "the predictions were made by other code than the one in this tree")
    pools = DEV_POOLS
    sums = dict(l.split()[::-1] for l in (pools.parent / "SHA256SUMS").read_text().splitlines())
    need(sums["pools.json"] == c.sha(pools), "pools.json of the development test changed")
    weights, runs = {}, {}
    for r, sha in sorted(ck["weights"].items()):
        b = json.loads((models / r / "best.json").read_text())
        need(b["sha256"] == sha == c.sha(models / r / b["file"]), f"{r}: not the weights that made the predictions")
        n, f = r.replace("/", "_") + ".pt", models / r / "config.json"
        weights[n] = models / r / b["file"]
        runs[n] = dict(run=r, sha256=sha, config=json.loads(f.read_text()), config_sha256=c.sha(f))
    need(len(weights) == 6, "six weight files expected")
    code = {Path(f).name: Path(f) for f in (P.__file__, pt.__file__, pa.__file__, c.__file__, HERE / "nucgrow.cpp", rf.__file__, dd.__file__, rf.sn.__file__)}
    need(set(code) | {"plan.py"} == set(tab["sha256"]["code"]), "policy_code must be the code named in the tables")

    copies = dict(tables=[tables], predictions=[predictions], refit_constants=[rf.M / "fit_F.json"], regression_natural=[c.IN["natural"]], regression_clock=[c.IN["clock"]],
                  policy_code=list(code.values()), scoring_code=[HERE / "policy_score.py"], loader_code=[HERE / "loaders.py", HERE / "freeze.py", HERE / "recheck.py"],
                  **{k: [alock.doc_path(k)] for k in alock.SPEC_ROLES})
    split = work_split_script()
    need(split.name not in PREDICTION_CODE, f"the work-split script must not have the name of a prediction script of this folder ({split.name})")
    constants = seeds(tab, json.loads(pools.read_text()), sorted({j["seed"] for p in json.loads(plan88.read_text())["parts"] for j in p}), {x["run"]: x["config"]["seed"] for x in runs.values()})        # refuses before anything is written
    out.mkdir(parents=True)
    where = lambda f: str((out / f).relative_to(root))
    roles = {}
    for k, fs in copies.items():
        for f in fs:
            need(not (out / f.name).exists(), f"two files of the name {f.name}")
            shutil.copyfile(f, out / f.name)
            need(c.sha(out / f.name) == c.sha(f), f"{f} was not copied")
        roles[k] = [where(f.name) for f in fs] if k in alock.ROLES["many"] else where(fs[0].name)
    for n, f in weights.items():
        shutil.copyfile(f, out / n)
        need(c.sha(out / n) == c.sha(f), f"{f} was not copied")
    roles["learned_weights"] = [where(n) for n in weights]
    freeze.save(out / "seeds.json", constants)
    freeze.save(out / "learned_files.json", dict(check=ck, check_sha256=c.sha(check88), plan_sha256=c.sha(plan88), weights=runs,
                                                 code={f.name: c.sha(f) for f in (*(HERE / x for x in PREDICTION_CODE), split)}))
    roles.update(seeds=where("seeds.json"), learned_files=where("learned_files.json"))
    need(set(roles) == {*alock.ROLES["one"], *alock.ROLES["many"]}, "a role is missing")
    freeze.save(out / "ROLES.json", roles)
    with open(out / "SHA256SUMS", "x") as h:
        h.writelines(f"{c.sha(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.name != "SHA256SUMS")
    print(len(list(out.iterdir())), "files in", out.relative_to(root))


if __name__ == "__main__":
    main()
