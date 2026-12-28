"""The readers of loaders.py on files that the real runner and GPU kernel wrote (the files are read as they are, never rewritten).
Usage (a copy of the tree on the pool, one GPU by UUID): CUDA_VISIBLE_DEVICES=GPU-... python -B research/cand/test_loaders_kernel.py NEW_OUT_DIR
The verdict is ok in NEW_OUT_DIR/result.json; without that file the test failed.

No holdout condition is used: role verify at T=1.8, |h|=0.24 (dev-allowed), L = 24, 32, 48, 64. Only what ties the readers to the holdout design
is replaced: the list of cells, the numbers of pools and blocks, the role and tag of the specs, the lock bodies and the rows of the query registry.
Everything else (file names, _meta, arrays, code_sha, root, digests) is the runner's own. The expected values come from tau by plain loops."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loaders                                                  # noqa: E402
from loaders import alock, lib, plan                            # noqa: E402
import runner                                                   # noqa: E402

T, H, TAG = 1.8, 0.24, "loaders"
PARENTS = {24: 300, 32: 64, 48: 37, 64: 5}                      # unlike in every size, as in the queries
POOLS, FINAL_BLOCKS = 3, 4
PARTS = {24: [(0, 4)], 32: [(0, 2), (2, 2)], 48: [(0, 1), (1, 3)], 64: [(b, 1) for b in range(4)]}      # (first block, blocks) of the final tasks
bad = []


def check(name, ok):
    print("ok  " if ok else "FAIL", name, flush=True)
    if not ok:
        bad.append(name)


def refused(name, fn, text):
    try:
        fn()
        check(f"refused: {name}", False)
    except SystemExit as e:
        check(f"refused: {name}", text in str(e))


def raw(f):
    """The arrays without the reader of lib."""
    with np.load(f, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "_meta"}


def main():
    out, canon = Path(sys.argv[1]).resolve(), Path(plan.CANONICAL_ROOT).resolve()
    if not plan.on_pool_home(plan.ROOT) or Path(plan.ROOT).resolve() == canon or canon in (out, *out.parents):
        raise SystemExit("run this in a copy of the tree on the pool's home, with its output outside the canonical tree")
    out.mkdir(parents=True)
    real = alock.query_spec, alock.final_spec
    as_verify = lambda s: dict(s, role="verify", tag=TAG)
    alock.query_spec = lambda *a: as_verify(real[0](*a))
    alock.final_spec = lambda *a: as_verify(real[1](*a))
    need, contract = [()], plan.check_contract
    plan.check_contract = lambda s: (contract(s), need[0])[1]              # the real check, then the locks of the role played
    plan.verify_locks = lambda names: {n: lib.sha256(n.encode()) for n in names}

    def run(s, q):
        need[0] = {"c": (), "q": plan.QUERY_LOCKS, "f": plan.REQUIRED["A"]}[q[0]]
        return runner.execute(s, out / q / "out", out / "ckpt")[0]

    # ---- record times on a clock measured here, with parents of their own (block 100)
    cells = {alock.name(T, H, L): (T, H, L) for L in PARENTS}
    bt = {}
    for c, (_, _, L) in cells.items():
        s = dict(exp="A", kind="natural", role="verify", T=T, h=-H, L=L, prep="aligned", n_eq=0, block=100, n_blocks=1, j0=0, j1=2048, window=100000, m_stride=100000, tag=TAG)
        tau = raw(run(s, "clock"))["tau"]
        check(f"clock of L={L}: every parent reverses", (tau > 0).all())
        bt[c] = [int(t) for t in plan.schedule(float(np.median(tau)), 10 ** 7)]
    body = dict(runner_code_sha=lib.IMPORTED["code_sha"], schedules=bt, query_parents={c: PARENTS[x[2]] for c, x in cells.items()},
                windows={c: {48: bt[c][-1] // 8 + 3, 32: 2048}.get(x[2], bt[c][-1]) for c, x in cells.items()})      # L=48: a window that many parents outlive; L=32: longer than the records
    body["schedules"] = {c: [t for t in v if t <= body["windows"][c]] for c, v in bt.items()}

    # ---- the kernel writes the files
    Q, F = {}, {}
    for c, x in cells.items():
        for p in range(POOLS):
            s = alock.query_spec(x, p, body["schedules"][c], body["query_parents"][c])
            Q[c, p] = run(s, f"q{p % 2}")
        for b, n in PARTS[x[2]]:
            F[c, b, n] = run(alock.final_spec(x, body, b, n), "fin")
    digest = {f: lib.file_sha(f) for f in (*Q.values(), *F.values())}
    check("a diagnostic file beside every output", all(lib.diag_path(f).exists() for f in digest))

    # ---- the readers
    rows = plan._rows
    plan._rows = lambda p: [dict(task=f.stem) for f in Q.values()] if Path(p).name == "query_keys.jsonl" else rows(p)
    loaders.policy_lock = lambda tables: body
    alock.cells, alock.POOLS, alock.FINAL_BLOCKS = (lambda: (cells, cells)), POOLS, FINAL_BLOCKS
    qs, fs = [out / "q0", out / "q1"], [out / "fin"]
    obs, listed = loaders.query(None, qs)
    check("every query output is listed with its digest", set(listed) == {f.stem for f in Q.values()} and
          all((Path(plan.ROOT) / v["path"]).resolve().stem == k and v["content_sha256"] == lib.load_npz(out / "q0/out" / f"{k}.npz" if (out / "q0/out" / f"{k}.npz").exists() else out / "q1/out" / f"{k}.npz")[1]["content_sha256"]
              for k, v in listed.items()))
    for c, (_, _, L) in cells.items():
        got, times = obs[f"T{T}_h{H}_L{L}"], body["schedules"][c]
        want = np.array([[sum(t < tau for t in times) if tau > 0 else len(times) for tau in raw(Q[c, p])["tau"].tolist()] for p in range(POOLS)])
        check(f"L={L}: interval numbers of the block field are those of tau", got.shape == (POOLS, PARENTS[L]) and np.array_equal(got, want))
        check(f"L={L}: many intervals occur", len(np.unique(want)) >= {24: 6, 32: 4, 48: 3, 64: 2}[L])
        check(f"L={L}: pools differ", not np.array_equal(want[0], want[1]))
    tr, came = loaders.truth(None, fs)
    check("every final output is listed with its digest and blocks", {k: (v["cell"], v["blocks"][0], v["blocks"][1] - v["blocks"][0]) for k, v in came.items()} == {f.stem: k for k, f in F.items()}
          and all(v["content_sha256"] == lib.load_npz(out / "fin/out" / f"{k}.npz")[1]["content_sha256"] for k, v in came.items()))
    outlived = 0
    for c, (_, _, L) in cells.items():
        for b, n in PARTS[L]:
            tau = raw(F[c, b, n])["tau"]
            for p in range(b, min(b + n, POOLS)):
                q, w = raw(Q[c, p])["tau"], body["schedules"][c][-1]
                f = tau[2048 * (p - b):][:len(q)]
                check(f"L={L}: the final block {p} begins with the parents of pool {p}", np.array_equal(q, np.where((f < 0) | (f > w), -1, f)))
    for c, (_, _, L) in cells.items():
        W, blocks = body["windows"][c], {}
        for b, n in PARTS[L]:
            tau = raw(F[c, b, n])["tau"].tolist()
            for i in range(n):
                blocks[b + i] = [W + 1 if t < 0 else t for t in tau[2048 * i:2048 * (i + 1)]]
        got = tr[f"T{T}_h{H}_L{L}"]
        check(f"L={L}: even blocks are half 0, odd blocks half 1", got.shape == (2, 4096) and got[0].tolist() == blocks[0] + blocks[2] and got[1].tolist() == blocks[1] + blocks[3])
        outlived += int((got == W + 1).sum())
    check("parents that outlive the window occur", outlived > 1000)
    check("parents that outlive the records of a query occur", any((raw(f)["tau"] < 0).any() for f in Q.values()))
    refused("queries among the finals", lambda: loaders.truth(None, [*fs, qs[0]]), "not a task of the design")
    refused("finals among the queries", lambda: loaders.query(None, [*qs, *fs]), "not a task of the design")
    refused("a pool that is missing", lambda: loaders.query(None, qs[:1]), "pools in each")
    refused("a queue twice", lambda: loaders.truth(None, fs * 2), "twice")
    refused("queries twice", lambda: loaders.query(None, qs * 2), "twice")
    other = out / "other/out"
    other.mkdir(parents=True)
    (other / ("0" * 16 + ".npz")).symlink_to(next(iter(Q.values())))
    refused("a file under another name", lambda: loaders.query(None, [out / "other"]), "not admitted")
    part = out / "part/out"
    part.mkdir(parents=True)
    for f in [f for f in F.values() if f != F[next(reversed(cells)), 3, 1]]:
        (part / f.name).symlink_to(f)
    refused("a final cell that is missing", lambda: loaders.truth(None, [out / "part"]), "blocks in each")
    for what, obj, key, val in (("other locks", plan, "verify_locks", lambda names: {n: "0" * 64 for n in names}), ("another registry of locks", plan, "LOCKS", out), ("another tree", plan, "ROOT", out)):
        old = getattr(obj, key)
        setattr(obj, key, val)
        refused(f"query: {what}", lambda: loaders.query(None, qs), "other locks or in another tree")
        refused(f"truth: {what}", lambda: loaders.truth(None, fs), "other locks or in another tree")
        setattr(obj, key, old)
    reg = plan._rows
    plan._rows = lambda p: reg(p)[1:] if Path(p).name == "query_keys.jsonl" else reg(p)
    refused("an output that the query registry does not hold", lambda: loaders.query(None, qs), "query registry")
    plan._rows = reg
    body["runner_code_sha"] = "0" * 64
    refused("finals of a runner that is not admitted", lambda: loaders.truth(None, fs), "not admitted")
    refused("files of a runner that is not admitted", lambda: loaders.query(None, qs), "not admitted")
    check("no output changed", all(lib.file_sha(f) == d for f, d in digest.items()))
    lib.assert_code_unchanged()
    res = dict(ok=not bad, failed=bad, stamp=lib.verify_stamp(__file__), gpu=lib.gpu_identity(),
               sha256={Path(m).name: lib.file_sha(m) for m in (loaders.__file__, loaders.P.__file__, __file__)},
               outputs={str(f.relative_to(out)): d for f, d in digest.items()})
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print("FAILED" if bad else "all ok", bad)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
