"""Run: CUDA_VISIBLE_DEVICES=GPU-... python main/verify/v_resume.py OUTDIR"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402
import runner  # noqa: E402

PY = runner.PY
# dev-side verify cell (grid, nonholdout, small L); 32768 parents so that a run lasts long enough to be interrupted.
# Kill hooks count sweeps, so the test does not depend on how fast the card is.
SPEC = dict(exp="A", kind="natural", role="verify", T=1.8, h=-0.14, L=32, block=0, n_blocks=16, j0=0, j1=2048,
            window=20000, m_stride=16, block_times=[10, 200, 800, 2000], sensor_times=[200, 1500],
            micro_times=[100, 900], micro_subset=64, prep="eq_plus", n_eq=30, tag="resume",
            detect_sizes=[8, 16, 32, 64], detect_stride=4, detect_subset=64)


def run(task, out, extra=(), wait=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "spec.json"
    f.write_text(json.dumps(task))
    cmd = [PY, str(lib.MAIN / "runner.py"), "run", "--out", str(out), str(f), *extra]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if not wait:
        return p
    o, e = p.communicate()
    return p.returncode, o.decode(), e.decode()


def digest(out, spec):
    """Content of both files of a task: observation and diagnostics."""
    m = lib.load_all(Path(out) / f"{runner.task_id(spec)}.npz")[1]
    return m["content_sha256"], m.get("diag_content_sha256")


def ledger(out, spec):
    return json.loads((Path(out) / f"{runner.task_id(spec)}.ledger.json").read_text())


def main(outdir):
    od = Path(outdir)
    res = {}
    rc, o, e = run(SPEC, od / "ref")
    ref = digest(od / "ref", SPEC)
    res["reference"] = dict(rc=rc, digest=ref, executed=ledger(od / "ref", SPEC)["spin_updates_executed"],
                            t_end=ledger(od / "ref", SPEC)["t_end"], err=e[-500:] if rc else "")
    rc, o, e = run(SPEC, od / "nocompact", ["--no-compact"])
    nc = ledger(od / "nocompact", SPEC)["spin_updates_executed"]
    res["no_compaction"] = dict(rc=rc, same=digest(od / "nocompact", SPEC) == ref, executed=nc,
                                compaction_happened=res["reference"]["executed"] < nc)
    kills = []                 # 1st: checkpoint then die; 2nd: resume, run 300 sweeps without saving, die (they are
    for cs in ("0", "1e9"):    # recomputed by the final run from the same checkpoint)
        rc, o, e = run(SPEC, od / "hook", ["--ckpt-seconds", cs, "--die-after", "300"])
        kills.append(rc)
    rc, o, e = run(SPEC, od / "hook", ["--ckpt-seconds", "0"])
    lg = ledger(od / "hook", SPEC)
    res["hook_kill"] = dict(kill_rcs=kills, final_rc=rc, same=digest(od / "hook", SPEC) == ref, segments=lg["segments"],
                            lineage_segments=len(lg["lineage"]),
                            lineage_contiguous=all(a["t_to"] == b["t_from"] for a, b in zip(lg["lineage"], lg["lineage"][1:])))
    # SIGKILL as soon as a checkpoint exists
    p = run(SPEC, od / "sigkill", ["--ckpt-seconds", "0"], wait=False)
    while p.poll() is None and not any((od / "sigkill" / "ckpt").glob("*.ckpt")):
        time.sleep(0.02)
    os.kill(p.pid, signal.SIGKILL)
    p.wait()
    had_ckpt = any((od / "sigkill" / "ckpt").glob("*.ckpt"))
    # foreign checkpoints: other code is set aside (restart, recorded); another spec is refused
    ck = next((od / "sigkill" / "ckpt").glob("*.ckpt"))
    st = torch.load(ck, map_location="cpu", weights_only=False)
    bad = od / "foreign"
    (bad / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save(dict(st, code_sha="0" * 64), bad / "ckpt" / ck.name)
    rc_code, _, e_code = run(SPEC, bad)
    other_code_restart = (rc_code == 0 and digest(bad, SPEC) == ref
                          and ledger(bad, SPEC).get("discarded_checkpoint") is not None)
    bad2 = od / "foreign2"
    (bad2 / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save(dict(st, spec_tag="other"), bad2 / "ckpt" / ck.name)
    rc_spec, _, e_spec = run(SPEC, bad2)
    bad3 = od / "corrupt"
    (bad3 / "ckpt").mkdir(parents=True, exist_ok=True)
    (bad3 / "ckpt" / ck.name).write_bytes(b"not a checkpoint" * 64)
    rc_cor, _, _ = run(SPEC, bad3)
    corrupt_restart = (rc_cor == 0 and digest(bad3, SPEC) == ref
                       and ".corrupt_" in str(ledger(bad3, SPEC).get("discarded_checkpoint")))
    res["foreign_ckpt"] = dict(other_code_set_aside_and_restarted=other_code_restart,
                               other_spec_refused=rc_spec != 0 and "another task" in e_spec,
                               corrupt_set_aside_and_restarted=corrupt_restart)
    rc, o, e = run(SPEC, od / "sigkill", ["--ckpt-seconds", "0"])
    res["sigkill"] = dict(killed_rc=p.returncode, checkpoint_present=had_ckpt, final_rc=rc,
                          same=digest(od / "sigkill", SPEC) == ref)
    # STOP present from the start: the run stops at its first check with a checkpoint, then resumes
    (od / "stop").mkdir(parents=True, exist_ok=True)
    (od / "stop" / "STOP").write_text("test")
    stop_rc, _, _ = run(SPEC, od / "stop", ["--ckpt-seconds", "1000"])
    stop_ckpt = any((od / "stop" / "ckpt").glob("*.ckpt"))
    (od / "stop" / "STOP").unlink()
    rc, o, e = run(SPEC, od / "stop")
    res["stop_file"] = dict(stop_rc=stop_rc, checkpoint_written=stop_ckpt, final_rc=rc,
                            same=digest(od / "stop", SPEC) == ref)
    # batch splits and window prefix (a short window in the middle of the reversal distribution)
    a_ref = lib.load_all(od / "ref" / f"{runner.task_id(SPEC)}.npz")[0]
    short = dict(SPEC, window=400, block_times=[10, 200], sensor_times=[200], micro_times=[100])
    run(short, od / "short")
    s_ref = lib.load_all(od / "short" / f"{runner.task_id(short)}.npz")[0]
    halves = [dict(short, j0=0, j1=1024), dict(short, j0=1024, j1=2048)]
    parts = []
    for i, s in enumerate(halves):
        run(s, od / f"half{i}")
        parts.append(lib.load_all(od / f"half{i}" / f"{runner.task_id(s)}.npz")[0])
    # rows are block-major (block, j): interleave the halves per block
    nb = SPEC["n_blocks"]

    def merge(k):
        a, b = (x[k].reshape(nb, 1024, *x[k].shape[1:]) for x in parts)
        return np.concatenate([a, b], axis=1).reshape(-1, *parts[0][k].shape[1:])
    same_split = all(np.array_equal(merge(k), s_ref[k]) for k in ("tau", "M", "blocks", "sensor"))

    def micro_sorted(arrs):          # micro rows carry their (block, j): a split is merged by parent identity
        ids = np.concatenate([np.stack([a["micro_block"], a["micro_j"]], 1) for a in arrs])
        rows = np.concatenate([a["micro"] for a in arrs])
        o = np.lexsort((ids[:, 1], ids[:, 0]))
        return ids[o], rows[o]
    mi, mrows = micro_sorted(parts)
    ri, rrows = micro_sorted([s_ref])
    res["micro_by_parent_identity"] = dict(ref_rows=int(len(ri)), split_rows=int(len(mi)),
                                           ids_same=bool(np.array_equal(mi, ri)),
                                           rows_same=bool(np.array_equal(mrows, rrows)),
                                           parents=[[int(a), int(b)] for a, b in ri[:4]])
    same_split = same_split and np.array_equal(mi, ri) and np.array_equal(mrows, rrows) and len(ri) > 0
    two = dict(short, block=0, n_blocks=2, micro_times=[], micro_subset=0)
    run(two, od / "two")
    b2 = lib.load_all(od / "two" / f"{runner.task_id(two)}.npz")[0]
    one1 = dict(short, block=1, n_blocks=1, micro_times=[], micro_subset=0)
    run(one1, od / "one1")
    b1 = lib.load_all(od / "one1" / f"{runner.task_id(one1)}.npz")[0]
    same_blocks = bool(np.array_equal(b2["tau"], s_ref["tau"][:4096]) and np.array_equal(b1["tau"], s_ref["tau"][2048:4096])
                       and not np.array_equal(b1["tau"], s_ref["tau"][:2048]))
    cens = int((s_ref["tau"] < 0).sum())
    # the detection labels read the configuration and never the random stream: without them the trajectory
    # records are the same bytes, and the detection records split by parent identity like the rest
    nodet = {k: v for k, v in short.items() if not k.startswith("detect_")}
    run(nodet, od / "nodetect")
    n_ref = lib.load_all(od / "nodetect" / f"{runner.task_id(nodet)}.npz")[0]
    res["detection_leaves_trajectory"] = dict(
        same=all(np.array_equal(n_ref[k], s_ref[k]) for k in ("tau", "M", "blocks", "sensor", "micro")),
        no_detect_arrays=not any(k.startswith("detect_") for k in n_ref),
        detected=int((s_ref["detect_sweep"] >= 0).sum()), monitored=int((s_ref["detect_sweep"] != -2).any(1).sum()),
        split_same=all(np.array_equal(merge(k), s_ref[k]) for k in ("detect_sweep", "detect_size", "detect_wrap")))
    res["split"] = dict(halves_same=bool(same_split), two_blocks_same=same_blocks, short_window_censored=cens,
                        window_prefix_consistent=bool(np.array_equal(np.where((a_ref["tau"] > 400), -1, a_ref["tau"]),
                                                                     s_ref["tau"])))
    fake_dir = od / "fake_out"
    fake_dir.mkdir(parents=True, exist_ok=True)
    lib.save_npz(fake_dir / f"{runner.task_id(short)}.npz", dict(tau=np.zeros(4, np.int32)), dict(code=dict(code_sha="0" * 64)))
    rc_o, _, e_o = run(short, fake_dir)

    def foreign_output(name, with_diag):
        """The planted observation names a diagnostic file (diag_content_sha256), which is missing (with_diag False) or
        of other content (True)."""
        d = od / name
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{runner.task_id(short)}.npz"
        lib.save_npz(f, dict(tau=np.zeros(4, np.int32)), dict(code=dict(code_sha="0" * 64),
                                                               diag_content_sha256="f" * 64))
        if with_diag:
            lib.save_npz(lib.diag_path(f), dict(M=np.zeros(4, np.int32)), dict(code=dict(code_sha="0" * 64)))
        try:
            lib.load_all(f)
            load_recovers = False
        except lib.CorruptFile:
            load_recovers = True
        before = {p.name: lib.file_sha(p) for p in d.glob("*.npz")}
        rc, _, _ = run(short, d)
        return dict(rc=rc, refused=rc != 0, planted=len(before), recovery_by_load_all=load_recovers,
                    unchanged={p.name: lib.file_sha(p) for p in d.glob("*.npz")} == before,
                    nothing_set_aside=not (d / "incomplete").exists(),
                    no_ledger=not any(d.glob("*.ledger.json")))
    res["foreign_output_invariants"] = dict(without_diag=foreign_output("fake_nodiag", False),
                                            with_diag=foreign_output("fake_diag", True))
    fo_ok = all(v["refused"] and v["unchanged"] and v["nothing_set_aside"] and v["no_ledger"]
                and v["recovery_by_load_all"]
                for v in res["foreign_output_invariants"].values())
    fo_ok &= res["foreign_output_invariants"]["with_diag"]["planted"] == 2
    res["foreign_outputs"] = dict(# fields of check_existing (runner.py), and code_sha is one of them.
                                        output_other_code_refused=(rc_o != 0 and "belongs to another run" in e_o
                                                                   and "code_sha" in e_o))
    # CPU kernel: parent-range split invariance
    c = dict(exp="A", kind="ab_ref", role="verify", T=1.8, h=-0.14, L=24, block=0, j0=0, j1=64, window=3000, tag="resume")
    full = lib.load_all(runner.execute(c, od / "cpu", None)[0])[0]["tau"]
    lo = lib.load_all(runner.execute(dict(c, j1=32), od / "cpu", None)[0])[0]["tau"]
    hi = lib.load_all(runner.execute(dict(c, j0=32), od / "cpu", None)[0])[0]["tau"]
    res["cpu_split_same"] = bool(np.array_equal(np.concatenate([lo, hi]), full))
    # an existing observation file that cannot be read is refused, never overwritten
    outp = runner.execute(c, od / "cpu", None)[0]                 # the existing output is reused as it is
    whole = outp.read_bytes()
    outp.write_bytes(whole[:len(whole) // 2])
    try:
        runner.execute(c, od / "cpu", None)
        trunc = dict(refused=False, message="")
    except runner.TaskError as e:
        trunc = dict(refused=True, message=str(e))
    trunc.update(unchanged=outp.read_bytes() == whole[:len(whole) // 2],
                 named=("cannot be read" in trunc["message"]), nothing_set_aside=not (od / "cpu" / "incomplete").exists())
    outp.write_bytes(whole)
    res["truncated_output_refused"] = trunc
    ok = (res["reference"]["rc"] == 0 and res["no_compaction"]["same"] and res["no_compaction"]["compaction_happened"]
          and res["hook_kill"]["same"]
          and all(k == lib.DIE_RC for k in kills) and res["hook_kill"]["segments"] >= 2 and res["hook_kill"]["lineage_contiguous"]
          and res["sigkill"]["same"] and res["sigkill"]["checkpoint_present"] and res["sigkill"]["killed_rc"] == -9
          and all(res["foreign_ckpt"].values())
          and res["stop_file"]["same"] and res["stop_file"]["stop_rc"] == 3 and res["stop_file"]["checkpoint_written"]
          and same_split and same_blocks and cens > 0
          and res["split"]["window_prefix_consistent"] and res["cpu_split_same"]
          and all(res["foreign_outputs"].values()) and fo_ok
          and res["detection_leaves_trajectory"]["same"] and res["detection_leaves_trajectory"]["no_detect_arrays"]
          and res["detection_leaves_trajectory"]["split_same"] and res["detection_leaves_trajectory"]["detected"] > 0
          and all(res["truncated_output_refused"][k] for k in ("refused", "unchanged", "named", "nothing_set_aside")))
    res["ok"] = bool(ok)
    res["stamp"] = lib.verify_stamp(__file__)
    lib.publish(od / "v_resume.json", lib.encode(res), overwrite=True)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
