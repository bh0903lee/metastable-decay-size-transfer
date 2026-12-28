"""A_POLICY and A_PRED of the frozen design, and the A queries and finals they allow (main/alock.py), with made-up files
in a sandbox. No kernel runs. Usage: v_alock.py OUTDIR"""
import copy
import errno
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alock  # noqa: E402
import lib  # noqa: E402
import plan  # noqa: E402
import runner  # noqa: E402

FIT = dict(regression_c=[2.9, 0.0, 0.0, 0.05])                  # a made-up clock: every record inside W = 256
DET = dict(detect_sizes=list(plan.A_DETECT_SIZES), detect_stride=1, detect_subset=512)


PARENTS = {}                                                    # parents of one pool, filled by policy()


class Sandbox:
    def __init__(self, od):
        self.dir = Path(tempfile.mkdtemp(dir=od))

    def __enter__(self):
        self.old = plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT
        plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT = self.dir, self.dir / "locks", self.dir.resolve()
        (self.dir / "locks").mkdir(), (self.dir / "registry").mkdir(), (self.dir / "f").mkdir()
        return self.dir

    def __exit__(self, *a):
        plan.ROOT, plan.LOCKS, plan.CANONICAL_ROOT = self.old
        shutil.rmtree(self.dir)


def why(fn):
    """Text of the refusal, None when it was accepted."""
    try:
        fn()
    except (PermissionError, ValueError, OSError) as e:
        return str(e)
    return None


def put(rel, v):
    f = plan.ROOT / rel
    f.write_text(v if isinstance(v, str) else json.dumps(v))
    return lib.file_sha(f)


def lock(name, body):
    (plan.LOCKS / f"{name}.json").write_text(json.dumps(body, sort_keys=True))


def tables():
    conds = []
    W, g = 256, alock.eval_grid(256)
    sched = alock.schedules(FIT)
    for T in plan.AB_T:
        for h in plan.AB_H:
            hold = plan.ab_holdout(T, -h)
            o = dict(T=T, h=h, cells={})
            for L in (plan.AB_SMALL if hold else ()) + plan.AB_TARGET:
                o["cells"][str(L)] = dict(W=W, times=g, S={k: np.round(np.exp(-np.array(g) / (20 + 3 * i + 10 * h)), 9).tolist() for i, k in enumerate(alock.CURVES)})
            if hold:
                o.update(bt={str(L): sched[alock.name(T, h, L)] for L in plan.AB_SMALL}, parents={str(N): {"24": N // 4, "32": N // 8, "48": N // 16, "64": N // 32} for N in alock.BUDGETS},
                         parents_measured={str(N): N // 8 for N in alock.BUDGETS}, I3=1e-4, t3=3)
            conds.append(o)
    return dict(what="final", pools=alock.POOLS, budgets=list(alock.BUDGETS), conditions=conds, sha256=dict(code={"policy_code_0": lib.sha256(b"policy_code_0"), "plan.py": lib.IMPORTED["files"]["main/plan.py"]}, inputs={"fit": lib.sha256(json.dumps(FIT).encode())}))


def predictions(tab):
    return dict(format=alock.PRED_V2, candidates=alock.CANDIDATES,
                rows=[dict(cell=c, window=x["W"], times=x["times"], values=[v for k in alock.CANDIDATES for v in x["S"][k]]) for c, (_, _, x) in alock.table_cells(tab).items()])


def policy(tab, pred):
    files, role = {}, {}
    for k in alock.ROLES["one"]:
        v = dict(tables=tab, predictions=pred, refit_constants=FIT).get(k, f"content of {k}")
        role[k] = "f/" + min(alock.holds().get(k, {k}))
        files[role[k]] = put(role[k], v)
    for k in alock.ROLES["many"]:
        role[k] = [f"f/{x}" for x in sorted(alock.holds().get(k, {f"{k}_{i}" for i in range(6)}))]
        files.update({x: put(x, x[2:]) for x in role[k]})
    final, query = alock.cells()
    t = alock.table_cells(tab)
    W = {c: t[c][2]["W"] if c in t else 256 for c in final}
    sched = alock.schedules(FIT)
    par = {c: alock.parents_needed(t[c][0], t[c][1]) if c in t else 4 for c in query}
    PARENTS.update(par)
    tot = [sum(alock.POOLS * f(plan.canonical(alock.query_spec(q, 0, sched[c], par[c]))) for c, q in query.items()) for f in (plan.nominal_updates, plan.obs_bytes)]
    return {"windows": W, "schedules": sched, "query_parents": par, "runner_code_sha": lib.IMPORTED["code_sha"], "roles": role, "files": files,
            plan.QUERY_BUDGET: tot[0], plan.QUERY_BUDGET_BYTES: tot[1]}


def intervals(change=None):
    z = {f"T{T}_h{h}_L{L}": np.ones((alock.POOLS, n), np.int16) for c, (T, h, L) in alock.cells()[1].items() for n in [PARENTS[c]]}
    if change:
        change(z)
    with open(plan.ROOT / "f/obs", "wb") as h:
        np.savez(h, **z)
    return lib.file_sha(plan.ROOT / "f/obs")


def outputs(body, skip=None):
    """One small file for every query task, with its registry row."""
    rows, listed = [], {}
    (plan.ROOT / "q").mkdir(exist_ok=True)
    for c, q in alock.cells()[1].items():
        for p in range(alock.POOLS):
            if (c, p) == skip:
                continue
            s = alock.query_spec(q, p, body["schedules"][c], body["query_parents"][c])
            tid = runner.task_id(s)
            f = plan.ROOT / "q" / f"{tid}.npz"
            if not f.exists():
                lib.save_npz(f, dict(blocks=np.zeros((s["j1"], 1, 1, 1), np.uint8)), dict(spec=s, task_id=tid, cell=c, code=lib.IMPORTED, locks=plan.verify_locks(plan.QUERY_LOCKS)))
            listed[tid] = dict(path=f"q/{tid}.npz", content_sha256=lib.load_npz(f)[1]["content_sha256"])
            rows.append(dict(key=f"{c} {p}", task=tid, j0=0, j1=s["j1"], updates=1, obs_bytes=1))
    (plan.ROOT / "registry/query_keys.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return listed


def choices(tab, pol, change=None):
    """Files of policy_apply.py with made-up numbers; change(tag, arrays, info, fit) alters them."""
    names, files = [], {}
    for o in tab["conditions"]:
        if "bt" not in o:
            continue
        t, n = f"T{o['T']}_h{o['h']}", len(alock.CURVES)
        z = {}
        for L, x in o["cells"].items():
            own = np.round(np.exp(-np.array(x["times"]) / 33.0), 9)
            z[f"curves_L{L}"] = np.array([x["S"][k] for k in alock.CURVES] + [own])
            for m in alock.METHODS:
                z[f"{m}|L{L}"] = np.full((3, alock.POOLS), alock.CURVES.index("5s1") if m == "pick:seed1" else 2 if m == "pick:no_45" else 4 if m.startswith("pick") and "seed" not in m else 0 if "pick" in m else n)
        one = dict(I=1e-4, t_i=3, failed=False)
        split = lambda L, m: [0, m] + [0] * (len(o["bt"][L]) - 1)                              # every made-up parent is in interval 1
        pick = {m[5:]: dict.fromkeys(o["cells"], 2 if m == "pick:no_45" else 0 if "seed" in m and m != "pick:seed1" else 4) for m in alock.METHODS if m.startswith("pick:")}
        fit = dict(stamp=dict(tables=pol["files"]["f/tables"], code=tab["sha256"]["code"]), obs=lib.file_sha(plan.ROOT / "f/obs"), budgets={
            N: [dict(counts={L: split(L, m) for L, m in o["parents"][N].items()}, measured=split("64", o["parents_measured"][N]), pick=pick,
                     fit=dict(main=dict(R1=dict(one), R2=dict(one)), eps_small=dict(R1=one), eps_large=dict(R1=one))) for _ in range(alock.POOLS)] for N in o["parents"]})
        info = dict(stamp=dict(fit["stamp"]), obs=fit["obs"])
        fit, z, info = copy.deepcopy(fit), z, info
        if change:
            change(t, z, info, fit)
        np.savez(plan.ROOT / f"f/pred_{t}.npz", **z)
        info.setdefault("npz", lib.file_sha(plan.ROOT / f"f/pred_{t}.npz"))
        for e, v in ((f"f/pred_{t}.json", info), (f"f/fit_{t}.json", fit)):
            files[e] = put(e, v)
        files[f"f/pred_{t}.npz"] = lib.file_sha(plan.ROOT / f"f/pred_{t}.npz")
        names += [f"f/pred_{t}.json", f"f/pred_{t}.npz", f"f/fit_{t}.json"]
    return names, files


def main(od):
    od = Path(od)
    od.mkdir(parents=True, exist_ok=True)
    docs = od / "spec_docs"                                     # stand-ins for the specification documents (alock.DOC_ENV)
    docs.mkdir(exist_ok=True)
    for k in alock.SPEC_ROLES:
        (docs / f"{k}.md").write_text(f"{k} (test)")
        os.environ[alock.DOC_ENV[k]] = str(docs / f"{k}.md")
    g = {}
    tab = tables()
    final, query = alock.cells()
    qc, fc = next(iter(query)), alock.name(1.8, 0.24, 128)
    o = next(x for x in tab["conditions"] if "bt" in x)
    g["parents_with_measured"] = [alock.parents_needed(o, L) for L in plan.AB_SMALL] == [1024, 512, 256, 512]     # 4096/8 of the measured curve at L = 64
    g["design_is_on"] = plan.A_DESIGN is True and plan.a_design()
    plan.A_DESIGN = False
    old = plan.LOCKS
    plan.LOCKS = plan.TRUE_ROOT / "locks"
    g["design_cannot_be_off_in_the_tree"] = plan.a_design()
    plan.LOCKS, plan.A_DESIGN = old, True

    # ---- A_POLICY: each change alone is refused, for the named reason
    def reg(change=None, t=tab, change_pred=None):
        with Sandbox(od):
            p = predictions(t) if len(alock.table_cells(t)) == 88 and change_pred is None else predictions(tab)
            if change_pred:
                change_pred(p)
            b = policy(t, p)
            if change:
                change(b)
            lock("A_POLICY", b)
            r = why(lambda: plan.register_lock("A_POLICY"))
            return r if r is None or not plan._rows(plan.LOCKS / "REGISTRY.jsonl") else "written although refused"
    g["policy_ok"] = reg() is None

    def drop(b):
        del b["windows"][fc]

    def edit(f):
        t = copy.deepcopy(tab)
        f(t)
        return t
    hold = next(i for i, o in enumerate(tab["conditions"]) if "bt" in o)
    free = next(i for i, o in enumerate(tab["conditions"]) if "bt" not in o)
    bad = dict(
        policy_role_missing=(lambda b: b["roles"].pop("seeds"), "roles"), policy_role_unbound=(lambda b: b["roles"].update(tables="f/other"), "role tables"),
        policy_binds_live_code=(lambda b: b["files"].update({"registry/x": put("registry/x", "x")}), "binds copies"), policy_role_empty_list=(lambda b: b["roles"].update(policy_code=[]), "role policy_code"), policy_other_runner=(lambda b: b.update(runner_code_sha="0" * 64), "code_sha"),
        policy_window_missing=(drop, "88 final cells"), policy_window_not_power=(lambda b: b["windows"].update({fc: 300}), "power of two"),
        policy_window_float=(lambda b: b["windows"].update({fc: 256.0}), "power of two"), policy_window_other=(lambda b: b["windows"].update({fc: 512}), "differs"),
        policy_schedule_missing=(lambda b: b["schedules"].pop(fc), "schedules must cover"), policy_schedule_over_window=(lambda b: b["schedules"].update({fc: [1, 300]}), "schedules must cover"),
        policy_schedule_other=(lambda b: b["schedules"].update({fc: [1, 2]}), "regression clock"), policy_query_schedule_other=(lambda b: b["schedules"].update({qc: [1, 3]}), "regression clock"),
        policy_one_file_for_two_roles=(lambda b: b["roles"].update(seeds=b["roles"]["learned_files"]), "one role"), policy_spec_swapped=(lambda b: b["roles"].update(scoring_spec=b["roles"]["policy_spec"], policy_spec=b["roles"]["scoring_spec"]), "must hold"),
        policy_no_score_code=(lambda b: b["roles"].update(scoring_code=b["roles"]["policy_code"][1:], policy_code=b["roles"]["policy_code"][:1]), "must hold"),
        policy_loader_part=(lambda b: b["roles"]["loader_code"].pop(), "must hold"), policy_five_weights=(lambda b: b["roles"]["learned_weights"].pop(), "three seeds"),
        policy_other_code=(lambda b: b["roles"]["policy_code"].pop(0), "made the tables"), policy_other_constants=(lambda b: b["files"].update({"f/refit_constants": put("f/refit_constants", dict(FIT, x=1))}), "that the tables used"), policy_parents_missing=(lambda b: b["query_parents"].pop(qc), "28 query cells"),
        policy_parents_too_many=(lambda b: b["query_parents"].update({qc: 2049}), "28 query cells"), policy_parents_other=(lambda b: b["query_parents"].update({qc: 7}), "schedule or number"),
        policy_budget_other=(lambda b: b.update({plan.QUERY_BUDGET: b[plan.QUERY_BUDGET] + 1}), "query budgets"),
        policy_byte_budget_other=(lambda b: b.update({plan.QUERY_BUDGET_BYTES: b[plan.QUERY_BUDGET_BYTES] + 1}), "query budgets"))
    for k, (f, text) in bad.items():
        g[k] = text in (reg(f) or "")
    S = lambda t, i=free, L="128": t["conditions"][i]["cells"][L]["S"]
    for k, t, text in (("tables_other_design", edit(lambda t: t.update(pools=4)), "final run"), ("tables_not_final", edit(lambda t: t.update(what="dev")), "final run"), ("tables_other_budgets", edit(lambda t: t.update(budgets=[256, 1024])), "final run"),
                       ("tables_other_records", edit(lambda t: t["conditions"][hold].update(bt=dict(t["conditions"][hold]["bt"], **{"24": [1, 2]}))), "schedule or number"),
                       ("tables_other_code", edit(lambda t: t["sha256"]["code"].update({"plan.py": "0"})), "made the tables"), ("tables_without_code", edit(lambda t: t["sha256"].pop("code")), "made the tables"),
                       ("tables_curve_short", edit(lambda t: S(t)["4s1"].pop()), "survival curves"),
                       ("tables_cell_missing", edit(lambda t: t["conditions"][free]["cells"].pop("128")), "88 final cells"),
                       ("tables_curve_missing", edit(lambda t: S(t).pop("4s1")), "survival curves"), ("tables_curve_rising", edit(lambda t: S(t)["5s2"].__setitem__(9, 1.0)), "survival curves"),
                       ("tables_grid_other", edit(lambda t: t["conditions"][free]["cells"]["128"].update(times=[0, 255])), "window or grid"),
                       ("tables_buy_elsewhere", edit(lambda t: t["conditions"][free].update(bt={})), "holdout conditions only")):
        g[k] = text in (reg(t=t, change_pred=lambda p: None) or "")
    R = lambda p: p["rows"][5]
    nan = lambda p: R(p)["values"].__setitem__(3, float("nan"))
    for k, f, text in (("pred_old_format", lambda p: p.update(format=plan.PRED_FORMAT), "must be format"), ("pred_candidate_twice", lambda p: p.update(candidates=["1", "1", "3", "4", "5", "KJMA"]), "must be format"),
                       ("pred_candidate_missing", lambda p: p.update(candidates=alock.CANDIDATES[:5]), "must be format"), ("pred_cell_missing", lambda p: p["rows"].pop(), "once each"),
                       ("pred_cell_twice", lambda p: p["rows"].__setitem__(1, p["rows"][0]), "once each"), ("pred_window_other", lambda p: R(p).update(window=512), "window 512"),
                       ("pred_grid_other", lambda p: R(p).update(times=R(p)["times"][:-1] + [254]), "evaluation grid"), ("pred_length", lambda p: R(p)["values"].pop(), "finite numbers"),
                       ("pred_nan", nan, "finite numbers"), ("pred_above_one", lambda p: R(p)["values"].__setitem__(0, 1.5), "survival curves"),
                       ("pred_negative", lambda p: R(p)["values"].__setitem__(-1, -0.1), "survival curves"), ("pred_rising", lambda p: R(p)["values"].__setitem__(50, 1.0), "survival curves"),
                       ("pred_start_not_one", lambda p: R(p)["values"].__setitem__(0, 0.99), "survival curves"), ("pred_other_curve", lambda p: R(p)["values"].__setitem__(-1, 0.0), "curves of the tables")):
        g[k] = text in (reg(change_pred=f) or "")

    # ---- the tasks that a registered A_POLICY allows
    with Sandbox(od):
        b = policy(tab, predictions(tab))
        lock("A_POLICY", b)
        sha_a = plan.register_lock("A_POLICY")
        task = lambda s: why(lambda: plan.check_schedule(s))
        q = lambda **k: dict(alock.query_spec(query[qc], 3, b["schedules"][qc], b["query_parents"][qc]), **k)
        f = lambda **k: dict(dict(exp="A", kind="natural", role="final", T=1.8, h=-0.24, L=128, prep="aligned", n_eq=0, block=0, n_blocks=16, j0=0, j1=2048, window=256,
                                  block_times=b["schedules"][fc], m_stride=1, tag="", **DET), **k)
        g["query_ok"] = task(q()) is None and plan.check_contract(q()) == ("A_POLICY",)
        g["final_ok"] = task(f()) is None and task(f(block=4, n_blocks=2)) is None and plan.check_contract(f()) == ("A_POLICY", "A_PRED")
        for k, s, text in (("query_disk", {**{x: v for x, v in q().items() if x not in ("m_stride", "detect_sizes", "detect_stride", "detect_subset")}, "kind": "disk", "r": 2, "confirm": 1, "control": False}, "natural aligned paths"),
                           ("query_pool_64", q(block=64), "one pool"), ("query_two_blocks", q(n_blocks=2), "one pool"), ("query_more_parents", q(j1=q()["j1"] + 1), "one pool"),
                           ("query_later_start", q(j0=1), "one pool"), ("query_longer_window", q(window=q()["window"] + 1), "one pool"), ("query_other_records", q(block_times=[1, 3]), "one pool"),
                           ("query_eq_plus", q(prep="eq_plus", n_eq=256), "natural aligned paths"),
                           ("final_other_window", f(window=512), "window of"), ("final_other_records", f(block_times=b["schedules"][fc][:-1]), "differs from the schedule"), ("final_part_of_a_block", f(j1=1024), "blocks 0..15"),
                           ("final_block_16", f(block=1), "blocks 0..15"), ("final_slab", {**f(), "kind": "slab"}, "88 natural"), ("final_reference_path", {**f(), "kind": "ab_ref"}, "88 natural"),
                           ("final_dev_cell", f(L=32), "88 natural"), ("final_eq_plus", f(prep="eq_plus", n_eq=256), "88 natural"), ("final_sensor", f(sensor_times=[5]), "no sensor"), ("final_micro", f(micro_times=[5], micro_subset=1), "no sensor"),
                           ("final_later_start", f(j0=1), "blocks 0..15"), ("final_other_m_stride", f(m_stride=2), "differs from"), ("final_other_detect_stride", f(detect_stride=2), "differs from"),
                           ("final_other_detect_subset", f(detect_subset=256), "differs from"), ("final_micro_subset", f(micro_subset=4), "differs from"), ("query_other_detect_subset", q(detect_subset=1), "one pool"),
                           ("query_other_m_stride", q(m_stride=q()["m_stride"] + 1), "one pool")):
            g[k] = text in (task(s) or "")

        row = dict(old_code_sha=lib.IMPORTED["code_sha"], code_sha="a" * 64, comparison_sha256="c" * 64)
        code, reg_a = lib.IMPORTED["code_sha"], plan.ROOT / "registry/A_CODE.jsonl"
        lib.IMPORTED["code_sha"] = "a" * 64                     # another runner, with and without a row that would admit it
        g["other_runner"] = all("not the one of A_POLICY" in (task(s) or "") for s in (q(), f()))
        put("registry/A_CODE.jsonl", json.dumps(row) + "\n")
        g["other_runner_with_a_row"] = all("no runner but" in (task(s) or "") for s in (q(), f()))
        lib.IMPORTED["code_sha"] = code
        g["a_row_stops_the_first_runner_too"] = all("no runner but" in (task(s) or "") for s in (q(), f()))
        reg_a.unlink()

        # ---- A_PRED: every case goes through register_lock; an accepted one is taken out of the registry again
        listed, obs_sha = outputs(b), intervals()

        runner_row = json.dumps(dict(runner_code_sha=lib.IMPORTED["code_sha"])) + "\n"

        def pred(change=None, body_change=None, out=None, admit="", first=runner_row):
            names, files = choices(tab, b, change)
            files.update({"f/out.json": put("f/out.json", listed if out is None else out), "f/predictions": b["files"]["f/predictions"], "f/obs": lib.file_sha(plan.ROOT / "f/obs"), "f/code": put("f/code", first + admit)})
            body = dict(A_POLICY_sha256=sha_a, query_registry_sha256=plan.query_registry_sha(), predictions="f/predictions", covers=sorted(final), files=files,
                        roles=dict(choices=names, query_outputs="f/out.json", obs="f/obs", admitted_code="f/code"), obs_sha256=files["f/obs"])
            if body_change:
                body_change(body)
            lock("A_PRED", body)
            reg_l = plan.LOCKS / "REGISTRY.jsonl"
            before = reg_l.read_text()
            try:
                plan.register_lock("A_PRED")
            except PermissionError as e:
                raise PermissionError(str(e) if reg_l.read_text() == before else "written although refused")
            reg_l.write_text(before)
        g["pred_ok"] = why(lambda: pred()) is None
        one = "T1.6_h0.12"
        at = lambda fn: (lambda t, z, info, fit: fn(z, info, fit) if t == one else None)

        def other_predictions(body):
            p = predictions(tab)
            p["rows"][0]["values"][-1] = 0.0
            body.update(predictions="f/p2", files=dict(body["files"], **{"f/p2": put("f/p2", p)}))
        tid = next(iter(listed))
        put("registry/A_CODE.jsonl", json.dumps(row) + "\n")
        g["apred_with_a_row_in_the_registry"] = "no runner but" in (why(lambda: pred()) or "")
        reg_a.unlink()
        F3 = alock.CURVES.index("3")

        def fails(z, f, form="R1", curve=None):                 # pool 3 of budget 1024 failed; curve: what it gets at L = 96
            f["budgets"]["1024"][3]["fit"]["main"][form].update(failed=True)
            for L_ in [k_[8:] for k_ in z if k_.startswith("curves_L")]:
                S = z[f"curves_L{L_}"]
                z[f"curves_L{L_}"] = np.vstack([S, S[F3] if curve is None or L_ != "96" else curve(S[F3])])
                z[f"{form}|L{L_}"] = z[f"{form}|L{L_}"].copy()
                z[f"{form}|L{L_}"][1, 3] = len(S)
        g["apred_failed_refit_ok"] = all(why(lambda: pred(change=at(lambda z, i, f: fails(z, f, k_)))) is None for k_ in ("R1", "R2"))
        move = lambda f, N="256", L_="24": f["budgets"][N][0]["counts"].update({L_: (lambda v: [1, v[1] - 1, *v[2:]])(f["budgets"][N][0]["counts"][L_])})
        for k, kw, text in (
                ("apred_other_predictions", dict(body_change=other_predictions), "unchanged"), ("apred_covers_fewer", dict(body_change=lambda x: x["covers"].pop()), "differ"),
                ("apred_choice_file_missing", dict(body_change=lambda x: x["roles"]["choices"].pop()), "choices must be"), ("apred_other_obs", dict(body_change=lambda x: x.update(obs_sha256="1")), "bound record intervals"),
                ("apred_obs_mixed", dict(change=at(lambda z, i, f: (i.update(obs="p"), f.update(obs="p")))), "same record intervals"), ("apred_fit_of_other_parents", dict(change=at(lambda z, i, f: f.update(obs="p"))), "other tables"),
                ("apred_other_tables", dict(change=at(lambda z, i, f: (i["stamp"].update(tables="x"), f["stamp"].update(tables="x")))), "other tables"),
                ("apred_other_code", dict(change=lambda t, z, i, f: (i["stamp"].update(code={"a": "x"}), f["stamp"].update(code={"a": "x"}))), "other tables"),
                ("apred_fit_of_other_code", dict(change=at(lambda z, i, f: f["stamp"].update(code={"a": "x"}))), "other tables"),
                ("apred_refit2_constant", dict(change=at(lambda z, i, f: f["budgets"]["1024"][3]["fit"]["main"]["R2"].update(I=float("inf")))), "constants"),
                ("apred_refit_delay", dict(change=at(lambda z, i, f: f["budgets"]["1024"][3]["fit"]["main"]["R1"].update(t_i=-1))), "constants"),
                ("apred_refit_mark", dict(change=at(lambda z, i, f: f["budgets"]["1024"][3]["fit"]["eps_small"]["R1"].update(failed=None))), "constants"),
                ("apred_choice_KJMA", dict(change=at(lambda z, i, f: z["pick:main|L96"].__setitem__((0, 0), alock.CURVES.index("KJMA")))), "outside the candidates"),
                ("apred_curve_short", dict(change=at(lambda z, i, f: z.update({"curves_L96": z["curves_L96"][:, :-1]}))), "evaluation grid"),
                ("apred_without_the_runner", dict(first=json.dumps(dict(note="no runner")) + "\n"), "no runner but"), ("apred_with_another_runner", dict(admit=json.dumps(row) + "\n"), "no runner but"),
                ("apred_counts_of_other_parents", dict(change=at(lambda z, i, f: move(f))), "not those of the bought parents"),
                ("apred_measured_of_other_parents", dict(change=at(lambda z, i, f: f["budgets"]["4096"][63].update(measured=(lambda v: [1, v[1] - 1, *v[2:]])(f["budgets"]["4096"][63]["measured"])))), "not those of the bought parents"),
                ("apred_choice_not_in_the_fit", dict(change=at(lambda z, i, f: [p_.pop("pick") for p_ in f["budgets"]["256"]])), "do not name a choice"),
                ("apred_choice_other_than_the_fit", dict(change=at(lambda z, i, f: z["pick:main|L96"].__setitem__((2, 5), 1))), "not the choices of the fits"),
                ("apred_seed_choice_other_than_the_fit", dict(change=at(lambda z, i, f: z["pick:seed1|L96"].__setitem__((2, 5), 1))), "not the choices of the fits"),
                ("apred_choice_taken_out", dict(change=at(lambda z, i, f: (z["pick:no_45|L96"].__setitem__((0, 0), 4), f["budgets"]["256"][0].update(pick=dict(f["budgets"]["256"][0]["pick"], no_45=dict(f["budgets"]["256"][0]["pick"]["no_45"], **{"96": 4})))))), "outside the candidates"),
                ("apred_failed_refit_other_curve", dict(change=at(lambda z, i, f: fails(z, f, curve=lambda s: np.round(s * np.linspace(1, 0.999999, len(s)), 9)))), "not the frozen curve"),
                ("apred_failed_refit2_other_curve", dict(change=at(lambda z, i, f: fails(z, f, "R2", curve=lambda s: s * 0 + (np.arange(len(s)) == 0)))), "not the frozen curve"),
                ("apred_failed_refit_constants", dict(change=at(lambda z, i, f: (fails(z, f), f["budgets"]["1024"][3]["fit"]["main"]["R1"].update(I=2e-4)))), "keeps the constants"),
                ("apred_curves_of_other_choices", dict(change=at(lambda z, i, f: i.update(npz="x"))), "not those of the choices"),
                ("apred_method_missing", dict(change=at(lambda z, i, f: z.pop("pick:temper4|L96"))), "missing"), ("apred_size_missing", dict(change=at(lambda z, i, f: z.pop("curves_L256"))), "missing"),
                ("apred_pool_missing", dict(change=at(lambda z, i, f: z.update({"R1|L96": z["R1|L96"][:, :63]}))), "every budget and pool"),
                ("apred_budget_missing", dict(change=at(lambda z, i, f: z.update({"measured|L96": z["measured|L96"][:2]}))), "every budget and pool"),
                ("apred_number_out_of_range", dict(change=at(lambda z, i, f: z["R2|L96"].__setitem__((0, 0), 99))), "every budget and pool"),
                ("apred_choice_of_a_refit", dict(change=at(lambda z, i, f: z["pick:main|L96"].__setitem__((0, 0), 14))), "outside the candidates"),
                ("apred_seed_mixed", dict(change=at(lambda z, i, f: z["pick:seed1|L96"].__setitem__((0, 0), alock.CURVES.index("5s2")))), "outside the candidates"),
                ("apred_refit_is_candidate", dict(change=at(lambda z, i, f: z["R1|L96"].__setitem__((0, 0), 2))), "instead of its own"),
                ("apred_rising_curve", dict(change=at(lambda z, i, f: z["curves_L96"].__setitem__((14, 9), 1.0))), "not survival curves"),
                ("apred_candidate_changed", dict(change=at(lambda z, i, f: z["curves_L96"].__setitem__((4, -1), 0.0))), "candidates were changed"),
                ("apred_fit_pool_missing", dict(change=at(lambda z, i, f: f["budgets"]["256"].pop())), "every budget and pool"),
                ("apred_fit_parents", dict(change=at(lambda z, i, f: f["budgets"]["256"][0]["counts"].update({"24": [1]}))), "number of parents"),
                ("apred_fit_measured_parents", dict(change=at(lambda z, i, f: f["budgets"]["256"][0].update(measured=[1]))), "number of parents"),
                ("apred_fit_constant", dict(change=at(lambda z, i, f: f["budgets"]["256"][0]["fit"]["eps_large"]["R1"].update(I=0.0))), "constants"),
                ("apred_output_unlisted", dict(out={k_: v for k_, v in listed.items() if k_ != tid}), "every task"),
                ("apred_output_other_digest", dict(out={**listed, tid: dict(listed[tid], content_sha256="0")}), "not the listed one"),
                ("apred_output_missing", dict(out={**listed, tid: dict(listed[tid], path="q/none.npz")}), "is missing"),
                ("apred_output_of_another_task", dict(out={**listed, tid: list(listed.values())[1]}), "not the listed one")):
            g[k] = text in (why(lambda: pred(**kw)) or "")
        # files of the queries that are not what the registry and the intervals say; each is put back
        rest = (plan.ROOT / listed[tid]["path"]).read_bytes()
        arr, meta = lib.load_npz(plan.ROOT / listed[tid]["path"])

        def changed(arrays=None, where=None, **kw):
            m = {k_: v for k_, v in meta.items() if k_ not in ("content_sha256", "meta_sha256", "arrays")}
            m.update(kw)
            f_ = plan.ROOT / (where or listed[tid]["path"])
            lib.save_npz(f_, arrays or arr, m, overwrite=True)
            r_ = why(lambda: pred(out={**listed, tid: dict(path=where or listed[tid]["path"], content_sha256=lib.load_npz(f_)[1]["content_sha256"])}))
            f_.unlink()
            (plan.ROOT / listed[tid]["path"]).write_bytes(rest)
            return r_ or ""
        g["apred_output_same_again"] = changed() == ""
        g["apred_output_of_another_runner"] = "not admitted" in changed(code=dict(lib.IMPORTED, code_sha="a" * 64))
        g["apred_output_under_other_locks"] = "other locks" in changed(locks={})
        g["apred_output_of_a_final"] = "not the listed one" in changed(spec=dict(meta["spec"], role="final"))
        g["apred_output_outside"] = "outside the tree" in changed(where="../outside_of_the_tree.npz")
        g["apred_other_blocks"] = "not those of its block fields" in changed(arrays=dict(blocks=np.full((len(arr["blocks"]), 1, 1, 1), 255, np.uint8)))
        intervals(lambda z_: z_.popitem())
        g["apred_intervals_cell_missing"] = "28 cells" in (why(lambda: pred()) or "")
        g["apred_intervals_put_back"] = intervals() == obs_sha and why(lambda: pred()) is None
        keep_t = (plan.ROOT / "f/tables").read_bytes()
        put("f/tables", tab | dict(x=1))
        g["apred_policy_file_changed"] = "changed" in (why(lambda: pred()) or "")
        (plan.ROOT / "f/tables").write_bytes(keep_t)
        keep_q = (plan.ROOT / "registry/query_keys.jsonl").read_bytes()
        put("registry/query_keys.jsonl", "")
        g["apred_no_queries"] = "every task" in (why(lambda: pred(out={})) or "")
        (plan.ROOT / "registry/query_keys.jsonl").write_bytes(keep_q)
        fewer = outputs(b, skip=(qc, 9))
        g["apred_pool_never_queried"] = "64 pools" in (why(lambda: pred(out=fewer)) or "")
        listed = outputs(b)
        pred()                                                  # writes the right files once more
        g["apred_registers"] = why(lambda: plan.register_lock("A_PRED")) is None and why(lambda: plan.verify_locks(plan.REQUIRED["A"])) is None and why(lambda: plan.check_covered(f())) is None
        g["query_after_apred"] = "queries end" in (why(lambda: plan.check_contract(q())) or "")

    # ---- registration only in the canonical tree, under its canonical path
    with Sandbox(od):
        lock("A_POLICY", policy(tab, predictions(tab)))
        keep = plan.CANONICAL_ROOT
        plan.CANONICAL_ROOT = Path("/nonexistent")
        g["register_elsewhere"] = "canonical tree" in (why(lambda: plan.register_lock("A_POLICY")) or "") and not (plan.LOCKS / "REGISTRY.jsonl").exists()
        plan.CANONICAL_ROOT = keep
    # the same registry seen through two mounts: the second path is not the canonical home, so nothing is written there
    with Sandbox(od) as d:
        lock("A_POLICY", policy(tab, predictions(tab)))
        keep = plan.CANONICAL_ROOT, plan.CANONICAL_HOME, plan.on_pool_home
        plan.CANONICAL_ROOT = plan.CANONICAL_HOME = d.resolve()
        plan.on_pool_home = lambda p, *a: False
        g["register_on_another_mount"] = "shared home" in (why(lambda: plan.register_lock("A_POLICY")) or "")
        plan.on_pool_home = lambda p, *a: True
        g["register_on_the_pool_home"] = why(lambda: plan.register_lock("A_POLICY")) is None
        plan.CANONICAL_ROOT, plan.CANONICAL_HOME, plan.on_pool_home = keep
    # has_address: only "address not available" means no
    sock = lib.socket.socket

    class Broken:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def bind(self, a):
            raise OSError(self.code, os.strerror(self.code))
    lib.socket.socket = Broken
    try:
        Broken.code = errno.EADDRNOTAVAIL
        g["address_absent"] = lib.has_address("192.0.2.10") is False
        Broken.code = errno.EMFILE
        g["address_unknown_is_an_error"] = "cannot tell" in (why(lambda: lib.has_address("192.0.2.10")) or "")
    finally:
        lib.socket.socket = sock
    g["address_own"] = lib.has_address("127.0.0.1") is True
    ok = all(v is True for v in g.values())
    lib.publish(od / "v_alock.json", lib.encode(dict(ok=ok, checks=g, stamp=lib.verify_stamp(__file__))), overwrite=True)
    print(json.dumps(dict(ok=ok, checks=len(g), failed=[k for k, v in g.items() if v is not True])))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
