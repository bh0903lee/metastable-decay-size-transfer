"""What A's two locks must hold and which A queries and finals they allow. plan.register_lock and plan.check_schedule
call this.

A_POLICY body, besides plan.check_policy_body:
  windows {cell: W}, schedules {cell: block_times}, query_parents {cell: parents of one pool}, runner_code_sha, and
  roles {name: path or [paths]}, every path one of 'files'
A_PRED body, besides the quotes of plan.py:
  predictions (the file that A_POLICY already binds), and
  roles {choices: [pred_<tag>.json, pred_<tag>.npz, fit_<tag>.json of 7 conditions], query_outputs: path, obs: path,
  admitted_code: the one row {"runner_code_sha"} of A_POLICY}
"""
import json
import math
import os
from pathlib import Path

import numpy as np

import lib
import plan

PRED_V2 = "P4T-pred-v2"
CANDIDATES = ["1", "2", "3", "4", "5", "KJMA"]
CURVES = [*CANDIDATES, "K2", "K3", "4s0", "4s1", "4s2", "5s0", "5s1", "5s2"]
POOLS, BUDGETS = 64, (256, 1024, 4096)
FINAL_BLOCKS = 16                                               # 32768 parents in every final cell
METHODS = ("measured", "R1", "R2", "R1:eps_small", "R1:eps_large",
           *("pick:" + v for v in ("main", "eps_small", "eps_large", "family", "temper4", "temper16", "no_1", "no_2", "no_3", "no_45",
                                   "seed0", "seed1", "seed2", "by_loss")))
SEED_SET = {f"seed{s}": [0, 1, 2, CURVES.index(f"4s{s}"), CURVES.index(f"5s{s}")] for s in range(3)}      # curve numbers of the candidates 1-5 of a rule
OUT = dict(no_1=(0,), no_2=(1,), no_3=(2,), no_45=(3, 4))       # candidates that a sensitivity takes out
REFITS = {"R1": ("main", "R1"), "R2": ("main", "R2"), "R1:eps_small": ("eps_small", "R1"), "R1:eps_large": ("eps_large", "R1")}
# what A_POLICY must bind ; 'one' is a path, 'many' a list of paths
ROLES = dict(one=("scoring_spec", "policy_spec", "candidate_spec", "regression_natural", "regression_clock", "tables", "predictions",
                  "refit_constants", "learned_files", "seeds"),
             many=("policy_code", "scoring_code", "loader_code", "learned_weights"))
HOLDS = dict(scoring_code={"policy_score.py"}, loader_code={"loaders.py", "freeze.py", "recheck.py"})   # file names that a role must hold
# The specification documents of the study are not part of this repository. Code that binds or records their sha256
# takes the path of each document from an environment variable, one per role.
SPEC_ROLES = ("scoring_spec", "policy_spec", "candidate_spec")
DOC_ENV = dict(scoring_spec="SCORING_SPEC_PATH", policy_spec="POLICY_SPEC_PATH", candidate_spec="CANDIDATE_SPEC_PATH",
               refit_design="REFIT_DESIGN_PATH")


def doc_path(role):
    """Path of the specification document of a role (DOC_ENV); refuses when its variable is not set or the file is missing."""
    p = os.environ.get(DOC_ENV[role], "")
    if not p or not Path(p).is_file():
        raise SystemExit(f"set {DOC_ENV[role]} to the path of the {role.replace('_', ' ')} document")
    return Path(p)


def holds():
    """File names that the roles of A_POLICY must hold; a specification role holds the file named by its variable."""
    return {**{k: {doc_path(k).name} for k in SPEC_ROLES}, **HOLDS}


def stop(text):
    raise PermissionError(text)


def name(T, h, L):
    return plan.cell_key(dict(exp="A", kind="natural", T=T, h=-h, L=L, prep="aligned", n_eq=0))


def cells():
    """The 88 final cells and, of these, the 28 where parents are bought."""
    q = [(T, h, L) for T in plan.AB_T for h in plan.AB_H for L in plan.AB_SMALL + plan.AB_TARGET
         if plan.ab_holdout(T, -h) or L in plan.AB_TARGET]
    return {name(*x): x for x in q}, {name(*x): x for x in q if plan.ab_holdout(x[0], -x[1]) and x[2] in plan.AB_SMALL}


def eval_grid(W):
    """Evaluation grid: 0..64 every sweep, then 32 points per octave, ending at W-1 (d6_design.eval_grid)."""
    g = np.round(64 * 2 ** (np.arange(0, 32 * max(0.0, math.log2(W / 64)) + 1) / 32)).astype(int)
    return np.unique(np.concatenate([np.arange(min(65, W)), g[g < W], [W - 1]])).tolist()


def curves_ok(S):
    """S [..., time]: survival curves."""
    S = np.asarray(S)
    return S.dtype.kind == "f" and np.isfinite(S).all() and (S[..., 0] == 1).all() and S.min() >= 0 and S.max() <= 1 and (np.diff(S, axis=-1) <= 1e-12).all()


def schedules(fit):
    """Record times of the 88 final cells, on the clock of the regression ."""
    p = np.array(fit["regression_c"], float)
    return {c: [int(t) for t in plan.schedule(float(np.exp(np.array([1.0, 1 / T, 1 / (T * h), math.log(L)]) @ p)), 10 ** 7)] for c, (T, h, L) in cells()[0].items()}


def intervals(blocks):
    """Number of the record interval of each parent (255 fills the fields from the first record at or after the reversal)."""
    gone = (blocks == 255).all((2, 3))
    return np.where(gone.any(1), gone.argmax(1), blocks.shape[1])


def query_spec(cell, pool, window_times, parents):
    """The one way to make a query. The records of M and of the detection follow the rules of every other cell."""
    T, h, L = cell
    W = window_times[-1]
    return dict(exp="A", kind="natural", role="query", T=T, h=-h, L=L, prep="aligned", n_eq=0, block=pool, n_blocks=1, j0=0, j1=parents,
                window=W, block_times=list(window_times), m_stride=max(1, W // 1024), tag="",
                detect_sizes=list(plan.A_DETECT_SIZES), detect_stride=1, detect_subset=512)


def final_spec(cell, body, block, n_blocks):
    """The one way to make a final cell."""
    (T, h, L), c = cell, name(*cell)
    W = body["windows"][c]
    return dict(exp="A", kind="natural", role="final", T=T, h=-h, L=L, prep="aligned", n_eq=0, block=block, n_blocks=n_blocks, j0=0, j1=lib.BLOCK_PARENTS,
                window=W, block_times=list(body["schedules"][c]), m_stride=max(1, W // 1024), tag="", detect_sizes=list(plan.A_DETECT_SIZES), detect_stride=1, detect_subset=512)


def admitted(body, rel=None):
    """code_sha of the runner of A_POLICY, the only one; rel: the copy that A_PRED binds. Nothing here can tell whether
    another runner was compared, so a row for one stops every query and final."""
    rows = plan._rows(plan.ROOT / (rel or "registry/A_CODE.jsonl"))
    if rows != ([] if rel is None else [dict(runner_code_sha=body["runner_code_sha"])]):
        stop("no runner but the one of A_POLICY: admitting another needs a tool that does not exist yet")
    return {body["runner_code_sha"]}


def roles(body, who, one, many):
    r, files = body.get("roles"), body["files"]
    if not isinstance(r, dict) or set(r) != {*one, *many}:
        stop(f"{who} must declare roles {sorted((*one, *many))}")
    live = [p for p in files if Path(p).parts[0] in ("main", "registry", "locks")]
    if live:
        stop(f"{who} binds copies, not files that may change later: {live}")
    for k in one:
        if not (isinstance(r[k], str) and r[k] in files):
            stop(f"{who} role {k} must be one of its files")
    for k in many:
        if not (isinstance(r[k], list) and r[k] and len(set(map(str, r[k]))) == len(r[k]) and all(isinstance(x, str) and x in files for x in r[k])):
            stop(f"{who} role {k} must be a list of its files")
    return r


def read(rel):
    try:
        return json.loads((plan.ROOT / rel).read_text())
    except ValueError as e:
        stop(f"{rel} is not readable JSON: {e}")


def check_v2(rel, windows, want=None):
    """. want[cell]: {candidate: values} of the frozen table."""
    p, (final, _) = read(rel), cells()
    if not isinstance(p, dict) or p.get("format") != PRED_V2 or p.get("candidates") != CANDIDATES or not isinstance(p.get("rows"), list):
        stop(f"{rel} must be format {PRED_V2} with candidates {CANDIDATES}")
    seen = [r.get("cell") if isinstance(r, dict) else None for r in p["rows"]]
    if len(seen) != len(final) or set(seen) != set(final):
        stop(f"{rel} must hold the {len(final)} final cells once each")
    for r in p["rows"]:
        c = r["cell"]
        if type(r.get("window")) is not int or r["window"] != windows.get(c):
            stop(f"{rel} {c}: window {r.get('window')} is not the one of A_POLICY")
        if r.get("times") != eval_grid(r["window"]) or not all(type(t) is int for t in r["times"]):
            stop(f"{rel} {c}: times are not the evaluation grid")
        v = r.get("values")
        if not (isinstance(v, list) and len(v) == len(CANDIDATES) * len(r["times"]) and all(type(x) in (int, float) and math.isfinite(x) for x in v)):
            stop(f"{rel} {c}: values must be {len(CANDIDATES)} x {len(r['times'])} finite numbers")
        v = np.array(v, float).reshape(len(CANDIDATES), -1)
        if not curves_ok(v):
            stop(f"{rel} {c}: not survival curves (1 at the start, in [0, 1], never rising)")
        if want is not None and any(want[c][k] != x.tolist() for k, x in zip(CANDIDATES, v)):
            stop(f"{rel} {c}: differs from the curves of the tables")


def table_cells(tables):
    """{cell name: (condition, L, cell)}"""
    return {name(o["T"], o["h"], int(L)): (o, int(L), x) for o in tables["conditions"] for L, x in o["cells"].items()}


def parents_needed(one, L):
    """Largest number of parents of one size that any rule buys in a pool (the measured curve buys the largest size)."""
    n = [v[str(L)] for v in one["parents"].values()]
    return max(n + (list(one["parents_measured"].values()) if L == max(plan.AB_SMALL) else []))


def check_policy(body):
    final, query = cells()
    r = roles(body, "A_POLICY", ROLES["one"], ROLES["many"])
    paths = {k: v if isinstance(v, list) else [v] for k, v in r.items()}
    if len({p for v in paths.values() for p in v}) != sum(map(len, paths.values())):
        stop("a file of A_POLICY has one role")
    try:
        must = holds()
    except SystemExit as e:
        stop(f"A_POLICY: {e}")
    for k, names in must.items():
        if not names <= {p.rsplit("/", 1)[-1] for p in paths[k]}:
            stop(f"A_POLICY role {k} must hold {sorted(names)}")
    if len(r["learned_weights"]) != 6:
        stop("learned_weights are the files of two candidates and three seeds")
    if body.get("runner_code_sha") != lib.IMPORTED["code_sha"]:
        stop("A_POLICY must name the code_sha of the runner that registers it")
    W, sched, par = (body.get(k) for k in ("windows", "schedules", "query_parents"))
    if not isinstance(W, dict) or set(W) != set(final) or not all(type(w) is int and w >= 64 and w & (w - 1) == 0 for w in W.values()):
        stop("A_POLICY windows must give a power of two for each of the 88 final cells")
    if set(sched) != set(final) or any(sched[c][-1] > W[c] for c in final):
        stop("A_POLICY schedules must cover the 88 final cells, inside their windows")
    if not isinstance(par, dict) or set(par) != set(query) or not all(type(n) is int and 1 <= n <= lib.BLOCK_PARENTS for n in par.values()):
        stop(f"A_POLICY query_parents must give 1..{lib.BLOCK_PARENTS} parents for each of the 28 query cells")
    tab = read(r["tables"])
    if tab.get("what") != "final" or tab.get("pools") != POOLS or tab.get("budgets") != list(BUDGETS):
        stop(f"the tables must be those of the final run: {POOLS} pools, budgets {BUDGETS}")
    bound = {p.rsplit("/", 1)[-1]: body["files"][p] for p in r["policy_code"]}
    code = tab.get("sha256", {}).get("code")
    if not code or any((lib.IMPORTED["files"]["main/plan.py"] if k == "plan.py" else bound.get(k)) != v for k, v in code.items()):
        stop("policy_code must bind the code that made the tables")
    if body["files"][r["refit_constants"]] not in tab["sha256"].get("inputs", {}).values():
        stop("refit_constants must be the file that the tables used")
    if sched != schedules(read(r["refit_constants"])):
        stop("A_POLICY schedules must be those of the regression clock")
    t = table_cells(tab)
    if set(t) != set(final):
        stop("the tables must hold the 88 final cells")
    for c, (one, L, x) in t.items():
        if x["W"] != W[c] or x["times"] != eval_grid(W[c]):
            stop(f"{c}: window or grid of the tables differs")
        if list(x["S"]) != CURVES or any(len(s) != len(x["times"]) for s in x["S"].values()) or not curves_ok([[float(v) for v in s] for s in x["S"].values()]):
            stop(f"{c}: the tables must hold the survival curves {CURVES}")
        if ("bt" in one) != plan.ab_holdout(one["T"], -one["h"]):
            stop(f"{c}: parents are bought at the holdout conditions only")
        if c in query and (one["bt"][str(L)] != sched[c] or parents_needed(one, L) != par[c]):
            stop(f"{c}: schedule or number of parents differs from the tables")
    total = [0, 0]
    for c, q in query.items():
        s = plan.canonical(query_spec(q, 0, sched[c], par[c]))
        total = [total[0] + POOLS * plan.nominal_updates(s), total[1] + POOLS * plan.obs_bytes(s)]
    if [body[plan.QUERY_BUDGET], body[plan.QUERY_BUDGET_BYTES]] != total:
        stop(f"the query budgets must be the cost of all pools: {total}")
    check_v2(r["predictions"], W, {c: x["S"] for c, (_, _, x) in t.items()})


def check_task(spec):
    """An A query or final under the registered A_POLICY: only the tasks that the design names."""
    path = plan.LOCKS / "A_POLICY.json"
    if not path.exists():
        stop("an A query or final needs A_POLICY")
    body, c = json.loads(path.read_text()), plan.cell_key(spec)
    final, query = cells()
    if lib.IMPORTED["code_sha"] not in admitted(body):
        stop("this runner is not the one of A_POLICY")
    if spec["role"] == "query":
        if c not in query:
            stop(f"queries buy natural aligned paths at the 28 small holdout cells only, not {c}")
        want = query_spec(query[c], spec["block"], body["schedules"][c], body["query_parents"][c])
        if not (0 <= spec["block"] < POOLS) or plan.canonical(spec) != plan.canonical(want):
            stop(f"a query task is one pool of {c} exactly as designed: {want}")
        return
    if c not in final:
        stop(f"A finals are the 88 natural aligned cells of the scoring design, not {c}")
    if type(spec["window"]) is not int or spec["window"] != body["windows"][c]:
        stop(f"window of {c} differs from A_POLICY ({body['windows'][c]})")
    if not (spec["j0"] == 0 and spec["j1"] == lib.BLOCK_PARENTS and 0 <= spec["block"] and spec["block"] + spec.get("n_blocks", 1) <= FINAL_BLOCKS):
        stop(f"a final cell is blocks 0..{FINAL_BLOCKS - 1} of {lib.BLOCK_PARENTS} parents")
    if spec.get("sensor_times") or spec.get("micro_times"):
        stop("A finals record no sensor and no micro field")
    want = final_spec(final[c], body, spec["block"], spec.get("n_blocks", 1))
    if plan.canonical(spec) != plan.canonical(want):
        stop(f"a final task differs from the schedule or the design: {want}")


def check_pred(body):
    """A_PRED: the frozen predictions, every choice and curve, and the outputs of every query."""
    locks = plan.verify_locks(plan.QUERY_LOCKS)               # the files that A_POLICY binds are still the same
    policy = json.loads((plan.LOCKS / "A_POLICY.json").read_text())
    final, query = cells()
    r, pr = roles(body, "A_PRED", ("query_outputs", "obs", "admitted_code"), ("choices",)), policy["roles"]
    if body["files"][r["obs"]] != body.get("obs_sha256"):
        stop("obs_sha256 must be the sha256 of the bound record intervals")
    code = admitted(policy, r["admitted_code"]) | admitted(policy)
    with np.load(plan.ROOT / r["obs"], allow_pickle=False) as z:
        bought = {k: z[k] for k in z.files}
    if set(bought) != {f"T{T}_h{h}_L{L}" for T, h, L in query.values()}:
        stop("the record intervals must be those of the 28 cells")
    if body.get("predictions") != pr["predictions"] or body["files"].get(pr["predictions"]) != policy["files"][pr["predictions"]]:
        stop("A_PRED must point to the prediction file that A_POLICY binds, unchanged")
    if set(body["covers"]) != set(final):
        stop("A_PRED covers exactly the 88 final cells")
    check_v2(body["predictions"], policy["windows"])
    # outputs of the queries: one for each task of the registry, and all pools of all cells
    reg = {x["task"]: x for x in plan._rows(plan.ROOT / "registry" / "query_keys.jsonl")}
    out = read(r["query_outputs"])
    if not isinstance(out, dict) or set(out) != set(reg) or not reg:
        stop("query_outputs must list the output of every task in the query registry")
    seen = set()
    for task, x in out.items():
        f = plan.ROOT / x["path"]
        if Path(plan.ROOT).resolve() not in f.resolve().parents:
            stop(f"query output {x['path']} is outside the tree")
        if not f.exists():
            stop(f"query output {x['path']} is missing")
        a, m = lib.load_npz(f)                                  # digests of the arrays and of the meta are checked
        if m["task_id"] != task or m["content_sha256"] != x["content_sha256"] or m["spec"]["role"] != "query":
            stop(f"query output {x['path']} is not the listed one")
        if m["code"]["code_sha"] not in code or m["locks"] != locks:
            stop(f"query output {x['path']}: made by a runner that is not admitted or under other locks")
        seen.add((m["cell"], m["spec"]["block"]))
        if m["cell"] not in query or not 0 <= m["spec"]["block"] < POOLS:
            stop("the queries must be 64 pools in each of the 28 cells")
        T, h, L = query[m["cell"]]
        if not np.array_equal(bought[f"T{T}_h{h}_L{L}"][m["spec"]["block"]], intervals(a["blocks"])):
            stop(f"query output {x['path']}: the record intervals are not those of its block fields")
    if seen != {(c, p) for c in query for p in range(POOLS)} or len(out) != len(seen):
        stop("the queries must be 64 pools in each of the 28 cells")
    # choices and curves
    tab = read(pr["tables"])
    tag = {f"T{o['T']}_h{o['h']}": o for o in tab["conditions"] if "bt" in o}
    want = {f"{k}_{t}.{e}": t for t in tag for k, e in (("pred", "json"), ("pred", "npz"), ("fit", "json"))}
    got = {x.rsplit("/", 1)[-1]: x for x in r["choices"]}
    if set(got) != set(want) or len(got) != len(r["choices"]):
        stop(f"A_PRED choices must be {sorted(want)}")
    obs = set()
    for t, one in tag.items():
        info, fit = read(got[f"pred_{t}.json"]), read(got[f"fit_{t}.json"])
        if info["stamp"] != dict(tables=policy["files"][pr["tables"]], code=tab["sha256"]["code"]) or fit["stamp"] != info["stamp"] or fit["obs"] != info["obs"]:
            stop(f"{t}: the choices were made from other tables, code or parents")
        if info["npz"] != body["files"][got[f"pred_{t}.npz"]]:
            stop(f"{t}: the curves are not those of the choices")
        obs.add(info["obs"])
        check_fit(t, one, fit["budgets"], {L: bought[f"{t}_L{L}"] for L in one["bt"]})
        with np.load(plan.ROOT / got[f"pred_{t}.npz"], allow_pickle=False) as z:
            check_choices(t, one, {k: z[k] for k in z.files}, fit["budgets"])
    if len(obs) != 1 or obs != {body.get("obs_sha256")}:
        stop("all choices must come from the same record intervals, named by obs_sha256")


def check_fit(t, one, budgets, bought):
    """Every budget and pool, with the parents of the record intervals bought[L] [pool, parent], the constants and the failure mark of both forms."""
    big = str(max(map(int, one["bt"])))
    count = lambda L, p, n: np.bincount(bought[L][p][:n], minlength=len(one["bt"][L]) + 1).tolist()
    if set(budgets) != {str(N) for N in BUDGETS} or any(len(v) != POOLS for v in budgets.values()):
        stop(f"{t}: fits of every budget and pool expected")
    for N, pools in budgets.items():
        for j, p in enumerate(pools):
            if any(sum(p["counts"][L]) != n for L, n in one["parents"][N].items()) or sum(p["measured"]) != one["parents_measured"][N]:
                stop(f"{t} {N}: the number of parents is not that of the tables")
            if any(p["counts"][L] != count(L, j, n) for L, n in one["parents"][N].items()) or p["measured"] != count(big, j, one["parents_measured"][N]):
                stop(f"{t} {N} pool {j}: the counts are not those of the bought parents")
            for f in [p["fit"]["main"]["R1"], p["fit"]["main"]["R2"], p["fit"]["eps_small"]["R1"], p["fit"]["eps_large"]["R1"]]:
                if not (math.isfinite(f["I"]) and f["I"] > 0 and type(f["t_i"]) is int and f["t_i"] >= 0 and type(f["failed"]) is bool):
                    stop(f"{t} {N}: a refit without its constants")
                if f["failed"] and [f["I"], f["t_i"]] != [one["I3"], one["t3"]]:
                    stop(f"{t} {N}: a refit that failed keeps the constants of candidate 3")


def check_choices(t, one, z, budgets):
    """The curves of every method; the choices and the failures are those written in the fits."""
    rows = [budgets[str(N)] for N in BUDGETS]
    want = {f"curves_L{L}" for L in one["cells"]} | {f"{m}|L{L}" for m in METHODS for L in one["cells"]}
    if set(z) != want:
        stop(f"{t}: methods or sizes are missing: {sorted(want ^ set(z))[:3]}")
    for L, x in one["cells"].items():
        S = z[f"curves_L{L}"]
        if S.ndim != 2 or S.shape[1] != len(x["times"]) or not curves_ok(S):
            stop(f"{t} L{L}: not survival curves on the evaluation grid")
        if not np.array_equal(S[:len(CURVES)], np.array([x["S"][k] for k in CURVES])):
            stop(f"{t} L{L}: the frozen candidates were changed")
        for m in METHODS:
            i = z[f"{m}|L{L}"]
            if i.shape != (len(BUDGETS), POOLS) or i.dtype.kind != "i" or i.min() < 0 or i.max() >= len(S):
                stop(f"{t} L{L} {m}: one curve for every budget and pool expected")
            if m.startswith("pick:"):
                s = m[5:]
                at = SEED_SET.get(s, list(range(5)))
                if not set(np.unique(i).tolist()) <= {x for j, x in enumerate(at) if j not in OUT.get(s, ())}:
                    stop(f"{t} L{L} {m}: a choice outside the candidates")
                try:
                    want = [[at[p["pick"][s][L]] for p in v] for v in rows]
                except (KeyError, IndexError, TypeError):
                    stop(f"{t} L{L} {m}: the fits do not name a choice")
                if i.tolist() != want:
                    stop(f"{t} L{L} {m}: not the choices of the fits")
            elif i.min() < len(CURVES):
                stop(f"{t} L{L} {m}: a curve of the candidates instead of its own")
            elif m in REFITS:
                v, form = REFITS[m]
                failed = np.array([[p["fit"][v][form]["failed"] for p in w] for w in rows])
                if not (S[i[failed]] == S[CURVES.index("3")]).all():
                    stop(f"{t} L{L} {m}: a refit that failed is not the frozen curve of candidate 3")
