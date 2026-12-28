"""The two readers of the runner's files for A. They are separate on purpose.

Usage (root of the canonical tree, python, CPU):
  loaders.py query TABLES OUT_DIR QUEUE [QUEUE ...]    obs.npz (number of the record interval of every bought parent) and query_outputs.json
  loaders.py truth TABLES OUT.npz QUEUE [QUEUE ...]    reversal times [half, parent] of the 88 final cells; half 0: even blocks, half 1: odd blocks;
                                                       OUT.json: the locks, the tables and the runner's files they come from
QUEUE: folder of a queue; its finished outputs are QUEUE/out/*.npz.

`query` hands on the public block field alone, turned into interval numbers; reversal times, M and diagnostics stay in the file.
`truth` runs after A_PRED only. Both stop at the first file that is not exactly what the registered locks name.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/cand"), str(ROOT / "main")]
import alock                                                    # noqa: E402
import lib                                                      # noqa: E402
import plan                                                     # noqa: E402
import policy as P                                              # noqa: E402


def policy_lock(tables):
    """The registered A_POLICY, which binds these tables."""
    plan.verify_locks(("A_POLICY",))
    body = json.loads((plan.LOCKS / "A_POLICY.json").read_text())
    if lib.file_sha(tables) != body["files"][body["roles"]["tables"]]:
        raise SystemExit("not the tables that A_POLICY binds")
    return body


def files(queues):
    for q in queues:
        got = [f for f in sorted((Path(q) / "out").glob("*.npz")) if not f.name.endswith(".diag.npz")]
        if not got:
            raise SystemExit(f"{q}: no outputs")
        yield from got


def check(f, meta, want, locks, code):
    s = meta["spec"]
    if s["exp"] != "A" or s["role"] != want["role"] or plan.canonical(s) != plan.canonical(want):
        raise SystemExit(f"{f}: not a task of the design")
    if meta["locks"] != locks or meta["lock_registry"] != str(plan.LOCKS) or meta["root"] != str(plan.ROOT):
        raise SystemExit(f"{f}: made under other locks or in another tree")
    if meta["code"]["code_sha"] not in code or meta["task_id"] != f.name.split(".")[0]:
        raise SystemExit(f"{f}: made by a runner that is not admitted")


def query(tables, queues):
    """({<tag>_L<L>: interval numbers [pool, parent]}, {task: path and digest})."""
    body = policy_lock(tables)
    locks, code = plan.verify_locks(plan.QUERY_LOCKS), alock.admitted(body)
    cells, obs, listed = alock.cells()[1], {}, {}
    for f in files(queues):
        arrays, meta = lib.load_npz(f)
        c = meta["cell"]
        if c not in cells or meta["public_arrays"] != ["blocks"]:
            raise SystemExit(f"{f}: not a query of the design")
        blocks = arrays["blocks"]
        del arrays                                              # nothing but the block field goes on
        p = meta["spec"]["block"]
        check(f, meta, alock.query_spec(cells[c], p, body["schedules"][c], body["query_parents"][c]), locks, code)
        T, h, L = cells[c]
        if blocks.shape != (body["query_parents"][c], len(body["schedules"][c]), L // 2, L // 2) or blocks.dtype != np.uint8:
            raise SystemExit(f"{f}: block field of shape {blocks.shape}")
        pools = obs.setdefault(f"T{T}_h{h}_L{L}", {})
        if p in pools:
            raise SystemExit(f"{f}: pool {p} of {c} twice")
        pools[p] = P.intervals(blocks)
        listed[meta["task_id"]] = dict(path=os.path.relpath(f.resolve(), Path(plan.ROOT).resolve()), content_sha256=meta["content_sha256"])
    if len(obs) != len(cells) or any(sorted(v) != list(range(alock.POOLS)) for v in obs.values()):
        raise SystemExit("64 pools in each of the 28 cells expected")
    if set(listed) != {r["task"] for r in plan._rows(plan.ROOT / "registry" / "query_keys.jsonl")}:
        raise SystemExit("the outputs are not those of the query registry")
    return {k: np.stack([v[p] for p in range(alock.POOLS)]).astype(np.int16) for k, v in obs.items()}, listed


def truth(tables, queues):
    """({<tag>_L<L>: [half, parent]}, {task: path, digest and blocks}); a parent without a reversal in the window has W + 1."""
    body = policy_lock(tables)
    locks, code = plan.verify_locks(plan.REQUIRED["A"]), alock.admitted(body)
    cells, got, listed = alock.cells()[0], {}, {}
    for f in files(queues):
        arrays, meta = lib.load_npz(f)
        s, c = meta["spec"], meta["cell"]
        if c not in cells:
            raise SystemExit(f"{f}: not a final cell")
        check(f, meta, alock.final_spec(cells[c], body, s["block"], s.get("n_blocks", 1)), locks, code)
        n, W, tau = s.get("n_blocks", 1), body["windows"][c], arrays["tau"].astype(np.int64)
        if len(tau) != n * lib.BLOCK_PARENTS or not ((tau == -1) | (tau >= 1) & (tau <= W)).all():
            raise SystemExit(f"{f}: not the reversal times of {n} blocks")
        for i, t in enumerate(tau.reshape(n, -1)):
            b = s["block"] + i
            if b in got.setdefault(c, {}):
                raise SystemExit(f"{f}: block {b} of {c} twice")
            got[c][b] = np.where(t < 0, W + 1, t)
        listed[meta["task_id"]] = dict(path=os.path.relpath(f.resolve(), Path(plan.ROOT).resolve()), content_sha256=meta["content_sha256"], cell=c, blocks=[s["block"], s["block"] + n])
    if len(got) != len(cells) or any(sorted(v) != list(range(alock.FINAL_BLOCKS)) for v in got.values()):
        raise SystemExit("16 blocks in each of the 88 cells expected: no loss before every cell is finished")
    name = lambda T, h, L: f"T{T}_h{h}_L{L}"
    return {name(*cells[c]): np.stack([np.concatenate([v[b] for b in range(k, alock.FINAL_BLOCKS, 2)]) for k in (0, 1)]) for c, v in got.items()}, listed


def new(f, write):
    if f.exists():
        raise SystemExit(f"{f} exists")
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "xb") as h:
        write(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("query", "truth"))
    ap.add_argument("tables", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("queues", nargs="+", type=Path)
    a = ap.parse_args()
    if a.what == "query":
        obs, listed = query(a.tables, a.queues)
        new(a.out / "obs.npz", lambda h: np.savez_compressed(h, **obs))
        new(a.out / "query_outputs.json", lambda h: h.write((json.dumps(listed, indent=1, sort_keys=True) + "\n").encode()))
        print(len(listed), "outputs,", len(obs), "cells")
    else:
        if a.out.suffix != ".npz" or a.out.with_suffix(".json").exists():
            raise SystemExit("OUT.npz expected, and no OUT.json yet")
        t, listed = truth(a.tables, a.queues)
        new(a.out, lambda h: np.savez_compressed(h, **t))
        v = dict(locks=plan.verify_locks(plan.REQUIRED["A"]), tables_sha256=lib.file_sha(a.tables), truth_sha256=lib.file_sha(a.out), outputs=listed)
        new(a.out.with_suffix(".json"), lambda h: h.write((json.dumps(v, indent=1, sort_keys=True) + "\n").encode()))
        print(len(t), "cells")


if __name__ == "__main__":
    main()
