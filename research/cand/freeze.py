"""Bodies of A_POLICY and A_PRED and the tasks of the queries and finals. It registers and submits nothing.

Usage (root of the canonical tree, python, CPU):
  freeze.py predictions TABLES OUT.json                 the 88 rows of format P4T-pred-v2, from the frozen tables
  freeze.py policy ROLES.json OUT.json                  body of A_POLICY; ROLES.json: {role: path or [paths]} of alock.ROLES, relative to the tree
  freeze.py tasks query|final OUT_DIR                   one JSON for each task of the registered A_POLICY
  freeze.py pred WORK OBS_DIR OUT.json                  body of A_PRED; WORK: output of policy_apply.py, OBS_DIR: output of loaders.py query
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loaders                                                  # noqa: E402
import recheck                                                  # noqa: E402
from loaders import alock, lib, plan                            # noqa: E402

BLOCKS = {96: 16, 128: 16, 192: 8, 256: 4}                      # blocks of one final task; 16 at the small sizes


def rel(f):
    """Path inside the tree."""
    f = os.path.relpath(Path(f).resolve(), Path(plan.ROOT).resolve())
    if f.startswith(".."):
        raise SystemExit(f"{f} is outside the tree")
    return f


def save(f, v):
    loaders.new(Path(f), lambda h: h.write((json.dumps(v, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()))


def predictions(tables):
    t = alock.table_cells(json.loads(Path(tables).read_text()))
    return dict(format=alock.PRED_V2, candidates=alock.CANDIDATES,
                rows=[dict(cell=c, window=t[c][2]["W"], times=t[c][2]["times"], values=[float(v) for k in alock.CANDIDATES for v in t[c][2]["S"][k]]) for c in alock.cells()[0]])


def policy(roles):
    final, query = alock.cells()
    recheck.tables(plan.ROOT / roles["tables"])                 # losses and parents of the tables, computed again
    t = alock.table_cells(json.loads((plan.ROOT / roles["tables"]).read_text()))
    sched = alock.schedules(json.loads((plan.ROOT / roles["refit_constants"]).read_text()))
    need = {c: alock.parents_needed(*t[c][:2]) for c in query}
    paths = [p for v in roles.values() for p in (v if isinstance(v, list) else [v])]
    cost = lambda f: sum(alock.POOLS * f(plan.canonical(alock.query_spec(q, 0, sched[c], need[c]))) for c, q in query.items())
    return {"windows": {c: t[c][2]["W"] for c in final}, "schedules": sched, "query_parents": need, "runner_code_sha": lib.IMPORTED["code_sha"], "roles": roles,
            "files": {p: lib.file_sha(plan.ROOT / p) for p in paths}, plan.QUERY_BUDGET: cost(plan.nominal_updates), plan.QUERY_BUDGET_BYTES: cost(plan.obs_bytes)}


def tasks(what):
    plan.verify_locks(("A_POLICY",))
    body = json.loads((plan.LOCKS / "A_POLICY.json").read_text())
    final, query = alock.cells()
    if what == "query":
        return [alock.query_spec(q, p, body["schedules"][c], body["query_parents"][c]) for c, q in query.items() for p in range(alock.POOLS)]
    return [alock.final_spec(q, body, b, BLOCKS.get(q[2], 16)) for c, q in final.items() for b in range(0, alock.FINAL_BLOCKS, BLOCKS.get(q[2], 16))]


def pred(work, obs):
    sha = lambda name: lib.file_sha(plan.LOCKS / f"{name}.json")
    policy_ = json.loads((plan.LOCKS / "A_POLICY.json").read_text())
    within = recheck.choices(plan.ROOT / policy_["roles"]["tables"], Path(obs) / "obs.npz", Path(work))       # every choice, computed again
    print("recheck: orders within rounding", within)
    note = Path(obs) / "recheck.json"
    if not note.exists():
        loaders.new(note, lambda h: h.write((json.dumps(dict(orders_within_rounding=within)) + "\n").encode()))
    tags = sorted({f"T{T}_h{h}" for T, h, _ in alock.cells()[1].values()})
    names = [rel(Path(work) / f"{k}_{t}.{e}") for t in tags for k, e in (("pred", "json"), ("pred", "npz"), ("fit", "json"))]
    outputs, frozen = rel(Path(obs) / "query_outputs.json"), policy_["roles"]["predictions"]
    obs_file = rel(Path(obs) / "obs.npz")
    codes = rel(Path(obs) / "A_CODE_at_A_PRED.jsonl")         # the one runner of the queries
    first = (json.dumps(dict(runner_code_sha=policy_["runner_code_sha"])) + "\n").encode()
    if not (plan.ROOT / codes).exists():                        # a run that stopped after this line is started again
        loaders.new(plan.ROOT / codes, lambda h: h.write(first))
    if (plan.ROOT / codes).read_bytes() != first:
        raise SystemExit(f"{codes} names another runner")
    files = {p: lib.file_sha(plan.ROOT / p) for p in (*names, outputs, frozen, obs_file, codes)}
    return dict(A_POLICY_sha256=sha("A_POLICY"), query_registry_sha256=plan.query_registry_sha(), predictions=frozen, covers=sorted(alock.cells()[0]),
                files=files, roles=dict(choices=names, query_outputs=outputs, obs=obs_file, admitted_code=codes), obs_sha256=files[obs_file])


def main(a):
    if a[0] == "predictions":
        save(a[2], predictions(a[1]))
    elif a[0] == "policy":
        save(a[2], policy(json.loads(Path(a[1]).read_text())))
    elif a[0] == "tasks":
        v = tasks(a[1])
        for i, s in enumerate(v):
            plan.check_physics(s)
            save(Path(a[2]) / f"{i:04d}.json", s)
        print(len(v), "tasks")
    elif a[0] == "pred":
        save(a[3], pred(a[1], a[2]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
