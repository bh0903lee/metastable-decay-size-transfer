"""From made-up 88 predictions to the frozen folder and a registered A_POLICY, in a sandbox (repository root, CPU).
Usage: test_freeze_files.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze                                                   # noqa: E402
import freeze_files as ff                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
import test_policy_final as tf                                  # noqa: E402
from loaders import alock, plan                            # noqa: E402
from policy import c, rf                                        # noqa: E402

check, bad, refused = tf.check, tf.bad, tf.refused


def main():
    c.Sim, rf.NSIM, c.N_PRED, c.RHO = tf.Sim, 1024, 1024, c.RHO[::8]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT = tmp, tmp / "locks", tmp
        for d in ("locks", "registry", "docs"):
            (tmp / d).mkdir()
        docs = {k: tmp / "docs" / f"{k}.md" for k in alock.SPEC_ROLES}      # stand-ins for the specification documents
        for k, f in docs.items():
            f.write_text(f"{k} (test)")
            os.environ[alock.DOC_ENV[k]] = str(f)
        split = tmp / "docs/work_split.py"                                  # stand-in for the work-split script
        split.write_text("# test")
        os.environ["WORK_SPLIT_SCRIPT_PATH"] = str(split)
        tf.world(tmp)
        ck = json.loads((tmp / "check.json").read_text())
        ck["weights"] = {}
        for kind in ("cnn", "attention"):
            for s in range(3):
                r = f"{kind}/F_K4_R2_lr0.001_s{s}"
                w = tmp / "models" / r / "checkpoints/epoch_0001.pt"
                w.parent.mkdir(parents=True)
                w.write_text(r)
                (w.parents[1] / "config.json").write_text(json.dumps(dict(kind=kind, K=4, seed=20261220 + s)))
                ck["weights"][r] = c.sha(w)
                (tmp / "models" / r / "best.json").write_text(json.dumps(dict(file="checkpoints/epoch_0001.pt", epoch=1, sha256=c.sha(w))))
        here = Path(__file__).resolve().parent
        ck["made"] = dict(code={k: c.sha(here / k) for k in ("rollout.py", "learned.py", "runstore.py")}, blocks=1)
        ck["sha256"]["script"] = c.sha(here / "predict88.py")
        (tmp / "check.json").write_text(json.dumps(ck))
        pt.final(tmp / "models", tmp / "plan.json", tmp / "check.json", tmp / "t")
        Tb, Pr = tmp / "t/tables.json", tmp / "t/predictions.json"
        freeze.main(["predictions", Tb, Pr])
        a = lambda out, **k: [k.get("models", tmp / "models"), k.get("plan", tmp / "plan.json"), k.get("check", tmp / "check.json"), k.get("tables", Tb), k.get("pred", Pr), out]
        # refusals, before anything is written
        (tmp / "other.json").write_text((tmp / "check.json").read_text() + " ")
        refused("another check", ff, *a(tmp / "x", check=tmp / "other.json"), why="another plan, check or fit")
        v = json.loads(Pr.read_text())
        v["rows"][3]["values"][5] = 0.5
        (tmp / "pred2.json").write_text(json.dumps(v))
        refused("other predictions", ff, *a(tmp / "x", pred=tmp / "pred2.json"), why="not those of the tables")
        t = json.loads(Tb.read_text())
        t["sha256"]["code"]["policy.py"] = "0" * 64
        (tmp / "t2.json").write_text(json.dumps(t))
        refused("tables of other code", ff, *a(tmp / "x", tables=tmp / "t2.json"), why="not made by this code")
        for out in (tmp / "locks/x", tmp / "main/x", tmp / "registry/x", tmp.parent / "outside"):
            refused(f"a folder at {out.name} of {out.parent.name}", ff, *a(out), why="OUT must be")
        w = tmp / "models/cnn/F_K4_R2_lr0.001_s1/checkpoints/epoch_0001.pt"
        keep = w.read_text()
        w.write_text("changed")
        refused("a changed weight file", ff, *a(tmp / "x"), why="not the weights")
        w.write_text(keep)
        best = tmp / "models/cnn/F_K4_R2_lr0.001_s1/best.json"
        keep = best.read_text()
        best.write_text(json.dumps(dict(json.loads(keep), sha256="0" * 64)))
        refused("a best.json with another digest", ff, *a(tmp / "x"), why="not the weights")
        best.write_text(keep)
        (tmp / "plan2.json").write_text((tmp / "plan.json").read_text() + " ")
        refused("another plan", ff, *a(tmp / "x", plan=tmp / "plan2.json"), why="another plan, check or fit")
        t = json.loads(Tb.read_text())
        (tmp / "t3.json").write_text(json.dumps(dict(t, what="development test b")))
        refused("tables that are not final", ff, *a(tmp / "x", tables=tmp / "t3.json"), why="not made by this code")

        def other_code(name, change):                           # a check file of other code, and tables that were made with it
            k = json.loads((tmp / "check.json").read_text())
            change(k)
            (tmp / "ck4.json").write_text(json.dumps(k))
            v = json.loads(Tb.read_text())
            v["sha256"]["inputs"][str(tmp / "check.json")] = c.sha(tmp / "ck4.json")
            (tmp / "t4.json").write_text(json.dumps(v))
            refused(name, ff, *a(tmp / "x", check=tmp / "ck4.json", tables=tmp / "t4.json"), why="made by other code")
        other_code("predictions of another rollout.py", lambda k: k["made"]["code"].update({"rollout.py": "0" * 64}))
        other_code("predictions of another predict88.py", lambda k: k["sha256"].update(script="0" * 64))
        real = ff.DEV_POOLS
        (tmp / "dev").mkdir()
        (tmp / "dev/pools.json").write_text(real.read_text() + " ")
        (tmp / "dev/SHA256SUMS").write_text((real.parent / "SHA256SUMS").read_text())
        ff.DEV_POOLS = tmp / "dev/pools.json"
        refused("another pools.json", ff, *a(tmp / "x"), why="development test changed")
        ff.DEV_POOLS = real
        # the rule on made-up losses: T = 1.8 takes 4, T = 2.0 takes 2, and one size alone or one field alone would say otherwise
        row = lambda **k: {**{x: 1.0 for x in "12345"}, **{x[1:]: v for x, v in k.items()}}
        lo = [dict(T=1.8, candidates={"48": row(c3=.1, c4=.2, c5=.6), "64": row(c3=.6, c4=.2, c5=.1)}) for _ in range(4)] + \
             [dict(T=2.0, candidates={"48": row(c2=.3, c5=.2 if i else .1), "64": row(c2=.3, c5=.5)}) for i in range(4)]
        check("the rule by temperature", ff.rule(lo) == {"1.6": "4", "1.8": "4", "2.0": "2"})
        refused("a field that is missing", type("m", (), dict(main=staticmethod(lambda: ff.rule(lo[1:])))), why="four fields")
        single, ff.P.SINGLE = ff.P.SINGLE, "3"
        refused("a rule that differs from the specification", ff, *a(tmp / "x"), why="rule by temperature")
        ff.P.SINGLE = single
        check("nothing is written by the early refusals", not (tmp / "x").exists())
        # the folder
        keep = os.environ.pop("WORK_SPLIT_SCRIPT_PATH")
        refused("no work-split script", ff, *a(tmp / "frozen/B"), why="WORK_SPLIT_SCRIPT_PATH")
        check("nothing is written without the work-split script", not (tmp / "frozen/B").exists())
        os.environ["WORK_SPLIT_SCRIPT_PATH"] = keep
        tf.run(ff, *a(tmp / "frozen/A"))
        F = tmp / "frozen/A"
        before = {f.name: c.sha(f) for f in F.iterdir()}
        try:
            tf.run(ff, *a(F))
            check("a folder that exists is refused", False)
        except FileExistsError:
            check("a folder that exists is refused", before == {f.name: c.sha(f) for f in F.iterdir()})
        sums = dict(x.split()[::-1] for x in (F / "SHA256SUMS").read_text().splitlines())
        check("SHA256SUMS holds every file", set(sums) == {f.name for f in F.iterdir()} - {"SHA256SUMS"} and all(c.sha(F / k) == s for k, s in sums.items()))
        roles = json.loads((F / "ROLES.json").read_text())
        paths = [p for x in roles.values() for p in (x if isinstance(x, list) else [x])]
        check("every file but ROLES.json and SHA256SUMS has one role", sorted(paths) == sorted(f"frozen/A/{k}" for k in sums if k != "ROLES.json"))
        repo = here.parents[1]
        want = dict(**{k: [docs[k]] for k in alock.SPEC_ROLES},
                    regression_natural=["results/a_dev/stage2/stage2_natural.json"], regression_clock=["results/a_dev/stage2/stage2_clock.json"], tables=[Tb], predictions=[Pr],
                    refit_constants=[tmp / "classical/fit_F.json"], scoring_code=["research/cand/policy_score.py"], loader_code=["research/cand/loaders.py", "research/cand/freeze.py", "research/cand/recheck.py"],
                    policy_code=[*(f"research/cand/{x}" for x in ("policy.py", "policy_tables.py", "policy_apply.py", "classical.py", "nucgrow.cpp")),
                                 *(f"research/a_dev/{x}" for x in ("refit.py", "d6_design.py", "stage2_natural.py"))],
                    learned_weights=[tmp / "models" / r / "checkpoints/epoch_0001.pt" for r in ck["weights"]])
        as_list = lambda x: x if isinstance(x, list) else [x]
        for k, fs in want.items():
            check(f"role {k} holds its files", sorted(c.sha(tmp / p) for p in as_list(roles[k])) == sorted(c.sha(repo / f) for f in fs))
        check("the other two roles", set(roles) - set(want) == {"seeds", "learned_files"} and roles["seeds"] == "frozen/A/seeds.json" and roles["learned_files"] == "frozen/A/learned_files.json")
        Lf = json.loads((F / "learned_files.json").read_text())
        check("the six runs", len(Lf["weights"]) == 6 and all(v["sha256"] == c.sha(F / n) == c.sha(tmp / "models" / v["run"] / "checkpoints/epoch_0001.pt") and n == v["run"].replace("/", "_") + ".pt"
              and v["config"] == json.loads((tmp / "models" / v["run"] / "config.json").read_text()) and v["config_sha256"] == c.sha(tmp / "models" / v["run"] / "config.json") for n, v in Lf["weights"].items()))
        check("check, plan and code of the predictions", Lf["check"] == ck and Lf["check_sha256"] == c.sha(tmp / "check.json") and Lf["plan_sha256"] == c.sha(tmp / "plan.json")
              and Lf["code"] == {**{x: c.sha(here / x) for x in ("predict88.py", "rollout.py", "learned.py", "search.py", "runstore.py")}, split.name: c.sha(split)})
        S = json.loads((F / "seeds.json").read_text())
        check("seeds are the ones of the code", S["seeds"]["refit_tables"] == 20261221 and S["seeds"]["simulation_of_predictions"] == 20261215 and S["seeds"]["goodness_of_fit"] == 20261223
              and S["seeds"]["resampling"] == 20261224 and S["seeds"]["fit_of_candidate_3"] == 20261214
              and S["seeds"]["rollout_of_candidates_4_and_5"] == [0, 1, 2] and S["seeds"]["training_of_candidates_4_and_5"] == {r: 20261220 + int(r[-1]) for r in ck["weights"]} and set(S["use"]) == set(S["seeds"]))
        check("numbers", S["numbers"] == dict(refit_parents=1024, prediction_parents=1024, grid_of_simulation=64, log10_rho=[float(c.RHO[0]), float(c.RHO[-1]), len(c.RHO)], goodness_repeats=1000,
                                             resamples=2000, rollout_parents_per_seed=4096))
        check("rules", S["rules"] == dict(eps=0.001, m=0.02, delta=0.05, single="5", rule_by_temperature={"1.6": "5", "1.8": "5", "2.0": "5"}, budgets=[256, 1024, 4096], pools=64))
        tab = pt.load(Tb)
        buy = {x["tag"]: x for x in tab["conditions"] if "bt" in x}
        keys = dict(g_v="gv", I_candidate_3="I3", t_i="t3", r_c="r0", t_i_max="hi")
        check("constants of the seven conditions", len(buy) == 7 and S["refit"]["main"] == "R1" and S["refit"]["constants"] == {k: {n: x[o] for n, o in keys.items()} for k, x in buy.items()})
        freeze.main(["policy", F / "ROLES.json", tmp / "locks/A_POLICY.json"])
        check("A_POLICY registers with this folder", len(plan.register_lock("A_POLICY")) == 64)
        (F / "seeds.json").write_text("{}")
        try:
            plan.verify_locks(("A_POLICY",))
            check("a changed copy is noticed", False)
        except PermissionError as e:
            check("a changed copy is noticed", "changed after the lock" in str(e))
    print("FAILED" if bad else "all ok", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
