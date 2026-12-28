"""From made-up 88 predictions to a registered A_PRED and the true curves: freeze.py, loaders.py and main/alock.py
together, in a sandbox (repository root, CPU). The outputs are written here in the runner's format; no kernel runs.
Usage: test_freeze.py"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze                                                   # noqa: E402
import loaders                                                  # noqa: E402
import policy_apply as ap_                                      # noqa: E402
import policy_score as ps                                       # noqa: E402
import policy_tables as pt                                      # noqa: E402
import test_policy_final as tf                                  # noqa: E402
from loaders import alock, lib, plan                            # noqa: E402
from policy import c, rf                                        # noqa: E402

check, bad = tf.check, tf.bad
sys.path.insert(0, str(Path(plan.__file__).parent))
import runner                                                   # noqa: E402


def refused(name, fn, text):
    try:
        fn()
        check(f"refused: {name}", False)
    except (SystemExit, PermissionError, OSError) as e:
        check(f"refused: {name}", text in str(e), "" if text in str(e) else str(e))


LOCKS = {}


def locks_of(s):
    if s["role"] not in LOCKS:
        LOCKS[s["role"]] = plan.verify_locks(plan.check_contract(s))
    return LOCKS[s["role"]]


def output(q, s, reversal, **change):
    """One finished task in the runner's format."""
    tid = runner.task_id(s)
    a = dict(tau=np.where(reversal > s["window"], -1, reversal).astype(np.int32), prep_M=np.full(len(reversal), s["L"] ** 2, np.int32))
    if s["role"] == "query":
        gone = np.array(s["block_times"])[None] >= reversal[:, None]
        a["blocks"] = np.where(gone[:, :, None, None], np.uint8(255), np.full((1, 1, s["L"] // 2, s["L"] // 2), 1, np.uint8))
    meta = dict(spec=s, task_id=tid, cell=plan.cell_key(s), public_arrays=plan.public_arrays(s), locks=locks_of(s), lock_registry=str(plan.LOCKS),
                root=str(plan.ROOT), code=lib.IMPORTED)
    for k, v in change.items():
        (a if k in a else meta)[k] = v
    f = Path(q) / "out" / f"{tid}.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    lib.save_npz(f, a, meta, overwrite=True)
    return f, tid


def main():
    c.Sim, rf.NSIM, c.N_PRED, c.RHO = tf.Sim, 1024, 1024, c.RHO[::8]
    ap_.machine = lambda sim: dict(host="made up")
    ps.cell.__defaults__ = (8,)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        old = plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT
        plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT = tmp, tmp / "locks", tmp
        for d in ("locks", "registry", "fz"):
            (tmp / d).mkdir()
        truth, seen = tf.world(tmp)
        pt.final(tmp / "models", tmp / "plan.json", tmp / "check.json", tmp / "fz/t")
        Tb = tmp / "fz/t/tables.json"
        freeze.main(["predictions", Tb, tmp / "fz/predictions.json"])
        roles = dict(tables="fz/t/tables.json", predictions="fz/predictions.json", refit_constants="classical/fit_F.json")
        for k in alock.SPEC_ROLES:                              # stand-ins for the specification documents (alock.DOC_ENV)
            (tmp / "fz" / f"{k}.md").write_text(k)
            os.environ[alock.DOC_ENV[k]] = str(tmp / "fz" / f"{k}.md")
        for k in (*alock.ROLES["one"], *alock.ROLES["many"]):
            if k not in roles:
                names = sorted(alock.holds().get(k, {f"{k}_{i}" for i in range(6)} if k == "learned_weights" else {k}))
                for x in names:
                    (tmp / "fz" / x).write_text(x)
                roles[k] = f"fz/{names[0]}" if k in alock.ROLES["one"] else [f"fz/{x}" for x in names]
        shutil.copy(ps.__file__, tmp / "fz")
        roles["policy_code"] = []
        for m in (ap_, pt, c, rf, tf.P, tf.dd, rf.sn):
            shutil.copy(m.__file__, tmp / "fz")
            roles["policy_code"].append("fz/" + Path(m.__file__).name)
        shutil.copy(Path(__file__).parent / "nucgrow.cpp", tmp / "fz")
        roles["policy_code"].append("fz/nucgrow.cpp")
        (tmp / "roles.json").write_text(json.dumps(roles))
        freeze.main(["policy", tmp / "roles.json", tmp / "locks/A_POLICY.json"])
        keep = os.environ.pop(alock.DOC_ENV["scoring_spec"])     # without the path of a specification document
        refused("A_POLICY without SCORING_SPEC_PATH", lambda: plan.register_lock("A_POLICY"), "SCORING_SPEC_PATH")
        check("nothing registered by the refusal", not (tmp / "locks/REGISTRY.jsonl").exists() or not (tmp / "locks/REGISTRY.jsonl").read_text().strip())
        os.environ[alock.DOC_ENV["scoring_spec"]] = keep
        sha = plan.register_lock("A_POLICY")
        check("A_POLICY registers", len(sha) == 64)

        # ---- queries
        Q = freeze.tasks("query")
        par = np.array([2.9, 0.7, 0.3, 0.05])
        check("the clock is that of the regression", all(v == [int(x) for x in plan.schedule(float(np.exp(c.sn.predict("c", par, *q))), 10 ** 7)]
                                                           for (k, v), q in zip(alock.schedules(dict(regression_c=par)).items(), alock.cells()[0].values())))
        check("records of the queries", all((s["detect_stride"], s["detect_subset"], s["m_stride"], s["window"]) == (1, 512, max(1, s["block_times"][-1] // 1024), s["block_times"][-1]) for s in Q))
        check("query tasks", len(Q) == 28 * 64 and len({runner.task_id(s) for s in Q}) == len(Q))
        for s in Q:
            plan.check_contract(s), plan.check_schedule(s)
        for s in Q:                                             # the runner's own registration, with its budget
            tid = runner.task_id(s)
            f, _ = output(tmp / "q0" if s == Q[5] else tmp / "q1" if s["block"] < 30 else tmp / "q2", s, seen[s["T"], -s["h"], s["L"]][s["block"], :s["j1"]])
            if s["block"] in (0, 63):
                plan.register_parents(s, tid, lib.IMPORTED["code_sha"])
        rows = plan._rows(tmp / "registry/query_keys.jsonl")
        plan._append(tmp / "registry/query_keys.jsonl", [dict(rows[0], key=plan.block_keys(s, locks_of(s))[0], params=plan._params(s), task=runner.task_id(s), j1=s["j1"], updates=plan.nominal_updates(s),
                                                              obs_bytes=plan.obs_bytes(s)) for s in Q if s["block"] not in (0, 63)])
        body = json.loads((tmp / "locks/A_POLICY.json").read_text())
        rows = plan._rows(tmp / "registry/query_keys.jsonl")
        check("the budget is spent exactly", [sum(r[k] for r in rows) for k in ("updates", "obs_bytes")] == [body[plan.QUERY_BUDGET], body[plan.QUERY_BUDGET_BYTES]])
        refused("one more query", lambda: plan.register_parents(dict(Q[0], block=64), "x", lib.IMPORTED["code_sha"]), "budget")
        freeze_obs = ["query", str(Tb), str(tmp / "ob"), str(tmp / "q0"), str(tmp / "q1"), str(tmp / "q2")]
        s0 = Q[5]
        t0 = seen[s0["T"], -s0["h"], s0["L"]][s0["block"], :s0["j1"]]
        good = output(tmp / "q0", s0, t0)[0].read_bytes()
        qs = [tmp / "q0", tmp / "q1", tmp / "q2"]
        partly = np.full((len(t0), len(s0["block_times"]), s0["L"] // 2, s0["L"] // 2), 1, np.uint8)
        partly[0, 1] = 255
        for name, change, text in (("other locks", dict(locks={}), "other locks"), ("another tree", dict(root="/x"), "another tree"), ("another runner", dict(code=dict(code_sha="0")), "not admitted"),
                                   ("a marker that goes away", dict(blocks=partly), "goes away"), ("fewer parents in the block field", dict(blocks=partly[1:]), "block field of shape"),
                                   ("more public arrays", dict(public_arrays=["blocks", "sensor"]), "not a query")):
            f, _ = output(tmp / "q0", s0, t0, **change)
            refused(f"query with {name}", lambda: loaders.query(Tb, qs), text)
            f.write_bytes(good)
        s9 = dict(s0, m_stride=s0["m_stride"] + 1)              # runs as another task: not the design
        f, _ = output(tmp / "q9", s9, t0)
        refused("query with another record of M", lambda: loaders.query(Tb, [tmp / "q9"]), "not a task of the design")
        f.unlink()
        f, _ = output(tmp / "q0", s0, t0, lock_registry="/x")
        refused("query with another lock registry", lambda: loaders.query(Tb, qs), "another tree")
        f.write_bytes(good)
        g = f.with_name("0" + f.name[1:] if f.name[0] != "0" else "1" + f.name[1:])
        f.rename(g)
        refused("query under another file name", lambda: loaders.query(Tb, qs), "not admitted")
        g.rename(f)
        (tmp / "t2.json").write_text(Tb.read_text() + " ")
        refused("tables at another path that differ", lambda: loaders.query(tmp / "t2.json", qs), "not the tables")
        reg = tmp / "registry/query_keys.jsonl"
        keep = reg.read_text()
        reg.write_text("".join(x + "\n" for x in keep.splitlines()[:-1]))
        refused("an output without its row in the registry", lambda: loaders.query(Tb, qs), "query registry")
        reg.write_text(keep)
        refused("a pool that is missing", lambda: loaders.query(Tb, qs[1:]), "64 pools")
        refused("a pool twice", lambda: loaders.query(Tb, [qs[0], *qs]), "twice")
        tf.run(loaders, *freeze_obs)
        tab = pt.load(Tb)
        with np.load(tmp / "ob/obs.npz") as z:
            ok = [np.array_equal(z[f"{o['tag']}_L{L}"], rf.intervals(seen[o["T"], o["h"], L][:, :z[f"{o['tag']}_L{L}"].shape[1]], np.array(o["bt"][L]))) for o in tab["conditions"] if "bt" in o for L in o["bt"]]
        check("interval numbers from the block fields", all(ok) and len(ok) == 28)

        # ---- choices, A_PRED
        for what in (["fit", Tb, tmp / "ob/obs.npz", tmp / "w"], ["curves", Tb, tmp / "w", "--part", "0/1"], ["collect", Tb, tmp / "w"]):
            tf.run(ap_, *what)
        refused("true curves before A_PRED", lambda: loaders.truth(Tb, [tmp / "fin"]), "A_PRED missing")
        f = tmp / "w/fit_T1.6_h0.12.json"
        good = f.read_text()
        v = json.loads(good)
        v["budgets"]["256"][0]["counts"]["24"].reverse()
        f.write_text(json.dumps(v))
        refused("a fit with other counts", lambda: freeze.main(["pred", tmp / "w", tmp / "ob", tmp / "locks/A_PRED.json"]), "recheck")
        f.write_text(good)
        freeze.pred(tmp / "w", tmp / "ob")                      # stopped before the body was written: started again
        freeze.main(["pred", tmp / "w", tmp / "ob", tmp / "locks/A_PRED.json"])
        check("A_PRED registers", len(plan.register_lock("A_PRED")) == 64)

        # ---- finals
        F = freeze.tasks("final")
        cover = {}
        for s in F:
            plan.check_contract(s), plan.check_schedule(s), plan.check_covered(s)
            cover.setdefault((s["T"], -s["h"], s["L"]), []).extend(range(s["block"], s["block"] + s["n_blocks"]))
        check("final tasks", len(cover) == 88 and all(sorted(v) == list(range(16)) for v in cover.values()))
        check("records of the finals", all((s["detect_stride"], s["detect_subset"], s["m_stride"]) == (1, 512, max(1, s["window"] // 1024)) for s in F))
        rng = np.random.default_rng(9)
        tau = {q: np.minimum(rng.geometric(1 / 900, (16, 2048)), 4097) for q in cover}
        for s in F:
            output(tmp / "fin", s, tau[s["T"], -s["h"], s["L"]][s["block"]:s["block"] + s["n_blocks"]].ravel())
        tf.run(loaders, "truth", Tb, tmp / "truth.npz", tmp / "fin")
        with np.load(tmp / "truth.npz") as z:
            ok = [np.array_equal(z[f"{pt.tag(T, h)}_L{L}"], np.stack([v[::2].ravel(), v[1::2].ravel()])) for (T, h, L), v in tau.items()]
        check("even blocks are half 0, odd blocks half 1", all(ok) and len(ok) == 88)

        # ---- scoring: only with the registered locks, their files and this truth
        Tr, Wk = tmp / "truth.npz", tmp / "w"
        m = json.loads((tmp / "truth.json").read_text())
        check("the truth names its files", len(m["outputs"]) == len(F) and m["truth_sha256"] == lib.file_sha(Tr) and sum(v["blocks"][1] - v["blocks"][0] for v in m["outputs"].values()) == 88 * 16)
        plan._append(tmp / "registry/final_keys.jsonl", [dict(task=k) for k in m["outputs"]])      # stands for the rows of the runner
        score = lambda out="sc", truth=Tr, work=Wk, part="0/88", tables=Tb: tf.run(ps, "cells", tables, work, truth, tmp / out, "--part", part)
        score()
        check("a final cell is scored under the locks", len(list((tmp / "sc").glob("*.npz"))) == 1)
        with np.load(next((tmp / "sc").glob("*.npz"))) as z:
            check("the score names the locks and the truth", json.loads(z["frozen"].item()) == dict(locks=plan.verify_locks(plan.REQUIRED["A"]), truth_files_sha256=lib.file_sha(tmp / "truth.json")))
        tasks = (tmp / "registry/final_keys.jsonl").read_text()
        (tmp / "t5.npz").write_bytes(Tr.read_bytes())
        for name, change in (("a list without a block", lambda o: o.pop(next(iter(o)))), ("a list with a task that is not registered", lambda o: o.update(x=dict(next(iter(o.values())))))):
            o = json.loads(json.dumps(m["outputs"]))
            change(o)
            (tmp / "t5.json").write_text(json.dumps(dict(m, outputs=o)))
            refused(name, lambda: score("s1", truth=tmp / "t5.npz"), "not a registered final" if "registered" in name else "does not cover")
        (tmp / "registry/final_keys.jsonl").write_text(tasks)
        (tmp / "t5.json").unlink()
        T3 = tmp / "t_dev.json"
        T3.write_text(json.dumps(dict(json.loads(Tb.read_text()), what="dev")))
        refused("holdout cells under another word", lambda: score("s1", tables=T3, truth=shutil.copy(Tr, tmp / "t6.npz") and tmp / "t6.npz"), "A_POLICY binds")
        refused("a score without its truth file", lambda: score("s1", truth=shutil.copy(Tr, tmp / "t5.npz") and tmp / "t5.npz"), "comes from loaders.py")
        (tmp / "t5.json").write_text(json.dumps(dict(m, locks={})))
        refused("a truth under other locks", lambda: score("s1", truth=tmp / "t5.npz"), "other locks or tables")
        with np.load(Tr) as z:
            arr = {k: z[k] for k in z.files}
        for name, change in (("fewer parents", lambda x: x[:, :5]), ("one half", lambda x: x[:1]), ("a reversal at 0", lambda x: x * 0), ("numbers that are not whole", lambda x: x * 1.0), ("a reversal after the window", lambda x: x + 70000)):
            np.savez(tmp / "t5.npz", **{k: change(v) if k == "T1.6_h0.12_L24" else v for k, v in arr.items()})
            (tmp / "t5.json").write_text(json.dumps(m))
            refused(f"a truth that changed ({name})", lambda: score("s1", truth=tmp / "t5.npz"), "or it changed")
            (tmp / "t5.json").write_text(json.dumps(dict(m, truth_sha256=lib.file_sha(tmp / "t5.npz"))))
            refused(f"a truth with {name}", lambda: score("s1", truth=tmp / "t5.npz"), "reversal times expected")
        shutil.copytree(Wk, tmp / "w3")
        for k in ("fit_T1.6_h0.12.json", "pred_T1.8_h0.12.json"):
            f = tmp / "w3" / k
            f.write_text(f.read_text() + " ")
            refused(f"other choices in {k[:4]}", lambda: score("s1", work=tmp / "w3"), f"{k} is not the one that A_PRED binds")
            shutil.copy(Wk / k, f)
        (tmp / "t2.json").write_text(Tb.read_text() + " ")
        refused("a score with other tables", lambda: score("s1", tables=tmp / "t2.json"), "A_POLICY binds")
        own, ps.__file__ = ps.__file__, str(tmp / "other_score.py")
        Path(ps.__file__).write_text("x")
        refused("another scoring code", lambda: score("s1"), "scoring code that A_POLICY binds")
        ps.__file__ = own
        keep = (tmp / "locks/REGISTRY.jsonl").read_text()
        (tmp / "locks/REGISTRY.jsonl").write_text(keep.splitlines()[0] + "\n")
        refused("a score before A_PRED is registered", lambda: score("s1"), "A_PRED")
        (tmp / "locks/REGISTRY.jsonl").write_text(keep)
        check("nothing was scored in these cases", not list((tmp / "s1").glob("*.npz")))
        s1 = next(s for s in F if s["L"] == 256)
        t1 = tau[s1["T"], -s1["h"], 256][s1["block"]:s1["block"] + s1["n_blocks"]].ravel()
        g = output(tmp / "fin", s1, t1)[0]
        good = g.read_bytes()
        g.unlink()
        refused("a final cell that is not finished", lambda: loaders.truth(Tb, [tmp / "fin"]), "every cell is finished")
        g.write_bytes(good)
        for name, change, text in (("other locks", dict(locks={}), "other locks"), ("a runner that is not admitted", dict(code=dict(code_sha="0")), "not admitted"), ("fewer parents", dict(tau=np.array([5], np.int32)), "reversal times")):
            output(tmp / "fin", s1, t1, **change)
            refused(f"final with {name}", lambda: loaders.truth(Tb, [tmp / "fin"]), text)
            g.write_bytes(good)
        output(tmp / "fin", s1, t1, tau=np.where(np.arange(len(t1)) == 3, s1["window"] + 1, t1).astype(np.int32))
        refused("a reversal after the window", lambda: loaders.truth(Tb, [tmp / "fin"]), "reversal times")
        g.write_bytes(good)
        f, _ = output(tmp / "f9", dict(s1, m_stride=s1["m_stride"] + 1), t1)
        refused("final with another record of M", lambda: loaders.truth(Tb, [tmp / "f9"]), "not a task of the design")
        one = dict(s1, n_blocks=1)                              # the first block again, as a task of its own
        output(tmp / "f8", one, t1[:2048])
        refused("a block twice", lambda: loaders.truth(Tb, [tmp / "f8", tmp / "fin"]), "twice")
        check("the finals are read again", len(loaders.truth(Tb, [tmp / "fin"])[0]) == 88)
        (tmp / "registry/A_CODE.jsonl").write_text(json.dumps(dict(old_code_sha=lib.IMPORTED["code_sha"], code_sha="a" * 64, comparison_sha256="c" * 64)) + "\n")
        refused("a row for another runner", lambda: loaders.truth(Tb, [tmp / "fin"]), "no runner but")
        (tmp / "registry/A_CODE.jsonl").unlink()
        shutil.copy(next((tmp / "q1/out").glob("*.npz")), tmp / "fin/out")
        refused("a query among the finals", lambda: loaders.truth(Tb, [tmp / "fin"]), "not a")
        Tb.write_text(Tb.read_text() + " ")
        refused("changed tables", lambda: loaders.query(Tb, qs), "changed after the lock")
        plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT = old
    print("FAILED" if bad else "all ok", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
