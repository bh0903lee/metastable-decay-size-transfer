"""Canary reference from two agreeing cards; submit CPU and GPU tasks, run workers (CPU with slots, GPU pinned), STOP and
restart on the other card with the same result as an uninterrupted run, duplicate card worker refused, done records
carry digests; device failures (retry on another card only, exclusion shared by every queue, dead), task defects not
blamed on cards, corrupt task file, torn claim, busy card, killed worker leaves no orphan, FATAL on a code change (in
a copied code tree), test hooks off by default, run CLI refuses final data, status codes. Card state lives in OUTDIR
(P3N_CARD_STATE). Run: python main/verify/v_queue.py OUTDIR GPU-UUID-1 GPU-UUID-2"""
import json
import os
import shutil
import subprocess

import numpy as np
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lib  # noqa: E402
import runner  # noqa: E402

PY = runner.PY
RUN = str(lib.MAIN / "runner.py")


def sh(*args, **kw):
    return subprocess.run([PY, RUN, *map(str, args)], capture_output=True, text=True, **kw)


def wait_for(cond, timeout):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError("condition not reached")
        time.sleep(0.5)


def main(outdir, g1, g2):
    """Publishes whatever was measured, with the stamp, also when the run ends in an exception."""
    res = {}
    try:
        return _main(outdir, g1, g2, res)
    except BaseException:
        import traceback
        res["exception"] = traceback.format_exc()
        res["ok"] = False
        res["stamp"] = lib.verify_stamp(__file__)
        lib.publish(Path(outdir) / "v_queue.json", lib.encode(res), overwrite=True)
        raise


def _main(outdir, g1, g2, res):
    q = Path(outdir) / "q"
    q.mkdir(parents=True, exist_ok=True)
    cs1 = Path(outdir) / "cardstate1"
    os.environ["P3N_CARD_STATE"] = str(cs1)       # inherited by every worker started below
    os.environ["P3N_TEST_HOOKS"] = "1"
    runner.CARD_STATE = cs1
    cr = sh("canary-ref", "--gpu-uuid", g1, "--gpu-uuid", g2)
    ref_file = runner.canary_ref_path()
    res["canary_ref"] = dict(rc=cr.returncode, exists=ref_file.exists(),
                             models=json.loads(ref_file.read_text())["models"] if ref_file.exists() else None)
    one = sh("canary-ref", "--gpu-uuid", g1)
    res["canary_ref_one_card_refused"] = one.returncode != 0 and "two or more" in (one.stderr + one.stdout)
    tasks = [dict(exp="A", kind="ab_ref", role="verify", T=1.8, h=-0.24, L=24, block=b, j0=0, j1=64, window=1024,
                  tag="queue") for b in range(6)]
    # the GPU task that is stopped and resumed below: natural paths at the slowest development condition, L=64,
    # 16 blocks (its run time on a given card is not checked here; it must still be running when STOP is written)
    tasks.append(dict(exp="A", kind="natural", role="verify", T=1.8, h=-0.14, L=64, block=0, n_blocks=16, j0=0,
                      j1=2048, window=20000, m_stride=20000, tag="queue_long"))
    # a short GPU task
    tasks.append(dict(exp="A", kind="natural", role="verify", T=1.8, h=-0.24, L=16, block=0, j0=0, j1=512, window=20,
                      m_stride=20, tag="queue"))
    files = []
    for i, t in enumerate(tasks):
        f = Path(outdir) / f"t{i}.json"
        f.write_text(json.dumps(t))
        files.append(f)
    r = sh("submit", "--queue", q, *files)
    res["submit_rc"] = r.returncode
    cpu = subprocess.Popen([PY, RUN, "worker", "--queue", str(q), "--cpu", "--slots", "3"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True)
    gpu = subprocess.Popen([PY, RUN, "worker", "--queue", str(q), "--gpu-uuid", g1], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True)
    time.sleep(8)
    dup = sh("worker", "--queue", q, "--gpu-uuid", g1)
    res["duplicate_card_refused"] = dup.returncode != 0 and "holds card" in (dup.stderr + dup.stdout)
    long_tid = runner.task_id(tasks[6])
    wait_for(lambda: any((q / "out" / "attempts").glob(f"{long_tid}_*.json")), 600)
    time.sleep(5)                       # the long task is running on g1: stop it there
    (q / "STOP").write_text("test")
    gpu_rc = gpu.wait()
    cpu_rc = cpu.wait()
    st_stop = sh("status", "--queue", q)
    res["stop"] = dict(gpu_rc=gpu_rc, cpu_rc=cpu_rc, status_rc=st_stop.returncode,
                       ckpt_kept=any((q / "ckpt").glob("*.ckpt")), claims_left=len(list((q / "claims").glob("*.claim"))))
    (q / "STOP").unlink()
    cpu = subprocess.Popen([PY, RUN, "worker", "--queue", str(q), "--cpu", "--slots", "3"])
    gpu = subprocess.Popen([PY, RUN, "worker", "--queue", str(q), "--gpu-uuid", g2])
    res["restart_rcs"] = [cpu.wait(), gpu.wait()]
    st = sh("status", "--queue", q)
    res["status_rc"] = st.returncode
    res["status"] = json.loads(st.stdout)
    good_digests = True
    for d in (q / "done").glob("*.json"):
        for o in json.loads(d.read_text())["outputs"]:
            meta = lib.load_all(q / o["path"])[1]
            good_digests &= meta["content_sha256"] == o["content_sha256"] and meta["meta_sha256"] == o["meta_sha256"]
    res["done_records"] = len(list((q / "done").glob("*.json")))
    res["digests_match"] = bool(good_digests)
    lin = json.loads((q / "out" / f"{runner.task_id(tasks[6])}.ledger.json").read_text())["lineage"]
    res["long_task_lineage_uuids"] = [x["uuid"] for x in lin]
    # the task stopped on g1 and resumed on g2 equals an uninterrupted run (outside the queue, on g1)
    (Path(outdir) / "t6.json").write_text(json.dumps(tasks[6]))
    rr = subprocess.run([PY, RUN, "run", "--out", str(Path(outdir) / "ref_long"), str(Path(outdir) / "t6.json")],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=g1), capture_output=True, text=True)
    same = rr.returncode == 0
    for c in [tasks[6]]:
        ma = lib.load_all(q / "out" / f"{runner.task_id(c)}.npz")[1]
        mb = lib.load_all(Path(outdir) / "ref_long" / f"{runner.task_id(c)}.npz")[1]
        a = (ma["content_sha256"], ma.get("diag_content_sha256"))
        b = (mb["content_sha256"], mb.get("diag_content_sha256"))
        same &= a == b
    res["card_switch_resume_equals_uninterrupted"] = bool(same)
    # failure policy. (i) intermittent card failures (verify-only hook in run_task, fails on g1 only): two tasks fail
    # on g1 without exclusion (each followed by a canary re-run); both succeed on g2, the failures are attributed
    # to g1, which is excluded and its outputs listed as suspect. (ii) a task defect is never blamed on a card.
    # (iii) a corrupt task file only kills that task. (iv) status codes, orphan prevention and FATAL.
    gf = [dict(exp="A", kind="natural", role="verify", T=1.8, h=-0.24, L=24, block=90 + i, j0=0, j1=64, window=100,
               m_stride=100, tag="test_device_failure") for i in range(2)]
    for i, t in enumerate(gf):
        (Path(outdir) / f"gfail{i}.json").write_text(json.dumps(t))
    sh("submit", "--queue", q, *[Path(outdir) / f"gfail{i}.json" for i in range(2)])
    os.environ["P3N_TEST_FAIL_UUID"] = g1
    canaries = lambda qq, card: set((qq / "logs").glob(f"canary_{card}_*.log"))   # noqa: E731
    c0 = canaries(q, g1)
    w1 = sh("worker", "--queue", q, "--gpu-uuid", g1)
    gids = [runner.task_id(t) for t in gf]
    after_g1 = dict(worker_rc=w1.returncode, excluded=runner.is_excluded(g1), canary_runs=len(canaries(q, g1) - c0),
                    failures=[[(r["card"] == g1, r["rc"], r.get("fresh")) for r in runner._failures(q, t)]
                              for t in gids])
    w2 = sh("worker", "--queue", q, "--gpu-uuid", g2, "--max-tasks", "5")
    excluded = runner.is_excluded(g1)
    states = [runner.task_state(q, t, None) for t in gids]
    st_q = sh("status", "--queue", q)
    suspect = json.loads((cs1 / f"SUSPECT_{g1}.json").read_text()) if excluded else None
    res["device_failure"] = dict(after_g1=after_g1, worker2_rc=w2.returncode, g1_excluded=excluded,
                                 g2_excluded=runner.is_excluded(g2), states=states, status_rc=st_q.returncode,
                                 suspect_outputs_of_g1=suspect)
    # the exclusion holds for every queue: a worker of another queue refuses the card at once
    qx = Path(outdir) / "qx"
    (Path(outdir) / "small_x.json").write_text(json.dumps(dict(tasks[7], block=5)))
    sh("submit", "--queue", qx, Path(outdir) / "small_x.json")
    wx = sh("worker", "--queue", qx, "--gpu-uuid", g1)
    res["exclusion_across_queues"] = dict(worker_rc=wx.returncode, done=len(list((qx / "done").glob("*.json"))),
                                           status_rc=sh("status", "--queue", qx).returncode)
    # fresh card state for the rest (g1 is healthy); the canary reference is carried over
    cs2 = Path(outdir) / "cardstate2"
    cs2.mkdir()
    shutil.copy(ref_file, cs2 / ref_file.name)
    os.environ["P3N_CARD_STATE"] = str(cs2)
    runner.CARD_STATE = cs2
    # a task defect: a verify task whose existing output came from other code (TaskError at run time)
    bad = dict(tasks[0], block=99, tag="queue_defect")
    tid = runner.task_id(bad)
    f = Path(outdir) / "defect.json"
    f.write_text(json.dumps(bad))
    sh("submit", "--queue", q, f)
    fake = q / "out" / f"{tid}.npz"
    lib.save_npz(fake, dict(tau=np.zeros(64, np.int32)), dict(code=dict(code_sha="0" * 64)))
    w3 = sh("worker", "--queue", q, "--cpu")
    fr = runner._failures(q, tid)
    res["task_defect"] = dict(worker_rc=w3.returncode, failure_cards=[r["card"] for r in fr],
                              state=runner.task_state(q, tid, None))
    # a corrupt task file is recorded as that task's defect and the worker goes on
    (q / "tasks" / "deadbeefdeadbeefdead.json").write_text("{not json")
    w4 = sh("worker", "--queue", q, "--cpu")
    res["corrupt_task_file"] = dict(worker_rc=w4.returncode,
                                    state=runner.task_state(q, "deadbeefdeadbeefdead", None))
    # worker killed while its task runs: the task dies with it (no orphan), the claim is stale (status 1 when no
    # other condition), and a new worker resumes from the checkpoint
    q2 = Path(outdir) / "q2"
    lt = dict(tasks[6], tag="queue_orphan")
    f = Path(outdir) / "orphan.json"
    f.write_text(json.dumps(lt))
    sh("submit", "--queue", q2, f)
    w = subprocess.Popen([PY, RUN, "worker", "--queue", str(q2), "--gpu-uuid", g1])
    wait_for(lambda: any((q2 / "out" / "attempts").glob("*.json")), 600)
    time.sleep(3)
    kids = subprocess.run(["pgrep", "-P", str(w.pid)], capture_output=True, text=True).stdout.split()
    w.kill()
    w.wait()
    time.sleep(3)
    alive = [k for k in kids if Path(f"/proc/{k}").exists()]
    st1 = sh("status", "--queue", q2)
    w = sh("worker", "--queue", q2, "--gpu-uuid", g2)
    st0 = sh("status", "--queue", q2)
    res["worker_killed"] = dict(children=kids, children_alive_after=alive, status_rc_stale=st1.returncode,
                                rerun_rc=w.returncode, status_rc_after=st0.returncode)
    # FATAL: a copy of the code tree runs a worker; changing a file of that copy stops the queue with status 3
    cp = Path(outdir) / "codecopy"
    shutil.copytree(lib.MAIN, cp / "main", ignore=shutil.ignore_patterns("__pycache__"))
    q3 = cp / "q3"
    f = Path(outdir) / "fatal.json"
    f.write_text(json.dumps(dict(tasks[6], tag="queue_fatal")))
    subprocess.run([PY, str(cp / "main" / "runner.py"), "submit", "--queue", str(q3), str(f)], check=True,
                   capture_output=True)
    w = subprocess.Popen([PY, str(cp / "main" / "runner.py"), "worker", "--queue", str(q3), "--gpu-uuid", g2])
    wait_for(lambda: any((q3 / "out" / "attempts").glob("*.json")), 600)
    time.sleep(3)
    with open(cp / "main" / "exact4.py", "a") as fh:
        fh.write("\n# changed\n")
    rc_fatal = w.wait(timeout=1800)
    stf = subprocess.run([PY, str(cp / "main" / "runner.py"), "status", "--queue", str(q3)], capture_output=True)
    res["fatal"] = dict(worker_rc=rc_fatal, status_rc=stf.returncode, fatal_file=(q3 / "FATAL").exists(),
                        claims_left=len(list((q3 / "claims").glob("*.claim"))))
    # busy card: a foreign compute process on g1 holds the worker (BUSY file) until it ends
    qb = Path(outdir) / "qb"
    (Path(outdir) / "small_b.json").write_text(json.dumps(dict(tasks[7], block=6)))
    sh("submit", "--queue", qb, Path(outdir) / "small_b.json")
    holder = subprocess.Popen([PY, "-c", "import torch, time; x = torch.zeros(1, device='cuda'); time.sleep(600)"],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=g1))
    time.sleep(20)
    wb = subprocess.Popen([PY, RUN, "worker", "--queue", str(qb), "--gpu-uuid", g1])
    try:
        wait_for(lambda: (qb / "cards" / f"BUSY_{g1}").exists(), 300)
        busy_seen = not (qb / "done").exists() or not any((qb / "done").glob("*.json"))
    except TimeoutError:
        busy_seen = False
    holder.kill()
    holder.wait()
    res["busy_card"] = dict(busy_seen=busy_seen, worker_rc=wb.wait(timeout=900),
                            done=len(list((qb / "done").glob("*.json"))),
                            busy_cleared=not (qb / "cards" / f"BUSY_{g1}").exists())
    # torn claim (empty file): the next worker replaces it
    qt = Path(outdir) / "qt"
    tt = dict(tasks[0], block=50, tag="queue_torn")
    (Path(outdir) / "torn.json").write_text(json.dumps(tt))
    sh("submit", "--queue", qt, Path(outdir) / "torn.json")
    (qt / "claims").mkdir(parents=True, exist_ok=True)
    (qt / "claims" / f"{runner.task_id(tt)}.claim").write_text("")
    st_torn = sh("status", "--queue", qt).returncode
    wt = sh("worker", "--queue", qt, "--cpu")
    res["torn_claim"] = dict(status_rc_before=st_torn, worker_rc=wt.returncode,
                             done=(qt / "done" / f"{runner.task_id(tt)}.json").exists())
    # the device-failure hook is inert without P3N_TEST_HOOKS=1
    qh = Path(outdir) / "qh"
    th = dict(gf[0], block=95)
    (Path(outdir) / "hook.json").write_text(json.dumps(th))
    sh("submit", "--queue", qh, Path(outdir) / "hook.json")
    wh = subprocess.run([PY, RUN, "worker", "--queue", str(qh), "--gpu-uuid", g2], capture_output=True,
                        env={k: v for k, v in os.environ.items() if k != "P3N_TEST_HOOKS"} | {"P3N_TEST_FAIL_UUID": g2})
    res["test_hook_off_by_default"] = dict(worker_rc=wh.returncode,
                                           done=(qh / "done" / f"{runner.task_id(th)}.json").exists())
    # run CLI refuses final data
    (Path(outdir) / "final.json").write_text(json.dumps(dict(tasks[0], role="final", L=128, tag="")))
    rf = sh("run", "--out", Path(outdir) / "final_cli", Path(outdir) / "final.json")
    (Path(outdir) / "query.json").write_text(json.dumps(dict(tasks[0], role="query", T=1.6, tag="")))
    rq = sh("run", "--out", Path(outdir) / "query_cli", Path(outdir) / "query.json")
    res["run_cli_refuses_final"] = rf.returncode != 0 and "through a queue" in (rf.stderr + rf.stdout)
    res["run_cli_refuses_query"] = rq.returncode != 0 and "through a queue" in (rq.stderr + rq.stdout)
    # run-task outside a worker (no claim held by the caller) is refused as a task defect, nothing is produced
    qr = Path(outdir) / "qr"
    tr = dict(tasks[0], block=51, tag="queue_runtask")
    (Path(outdir) / "rt.json").write_text(json.dumps(tr))
    sh("submit", "--queue", qr, Path(outdir) / "rt.json")
    rt = sh("run-task", "--queue", qr, runner.task_id(tr), "--code-sha", lib.IMPORTED["code_sha"])
    res["run_task_without_claim"] = dict(rc=rt.returncode, outputs=len(list((qr / "out").glob("*.npz")))
                                         if (qr / "out").exists() else 0)
    # no canary reference for this code in a card state: the GPU worker stops with CANARY_ERROR (status 2)
    cs3 = Path(outdir) / "cardstate_empty"
    qn = Path(outdir) / "qn"
    (Path(outdir) / "small_n.json").write_text(json.dumps(dict(tasks[7], block=7)))
    sh("submit", "--queue", qn, Path(outdir) / "small_n.json")
    wn = subprocess.run([PY, RUN, "worker", "--queue", str(qn), "--gpu-uuid", g1], capture_output=True, text=True,
                        env=dict(os.environ, P3N_CARD_STATE=str(cs3)))
    res["no_canary_reference"] = dict(worker_rc=wn.returncode, canary_error=any((qn / "cards").glob("CANARY_ERROR_*")),
                                      host_wide_mark=(cs3 / f"CANARY_ERROR_{g1}").exists(),
                                      done=len(list((qn / "done").glob("*.json"))))
    # with a reference the canary passes, the marks of the card disappear (card state and queue) and the work is done
    shutil.copy(ref_file, cs3 / ref_file.name)
    wn2 = subprocess.run([PY, RUN, "worker", "--queue", str(qn), "--gpu-uuid", g1], capture_output=True, text=True,
                         env=dict(os.environ, P3N_CARD_STATE=str(cs3)))
    res["canary_error_cleared"] = dict(worker_rc=wn2.returncode, host_wide_mark=(cs3 / f"CANARY_ERROR_{g1}").exists(),
                                       queue_mark=(qn / "cards" / f"CANARY_ERROR_{g1}").exists(),
                                       done=len(list((qn / "done").glob("*.json"))) > 0)
    # exclusion counting (in process, scratch card state): distinct tasks of any queues count, the same task in two
    # queues once; kernel post-check failures do not count
    old = runner.CARD_STATE
    for name, recs, want in (("two_tasks_two_queues", [("qa", "t1", 1), ("qb", "t2", 1)], True),
                             ("same_task_two_queues", [("qa", "t1", 1), ("qb", "t1", 1)], False),
                             ("kernel_checks", [("qa", "t1", runner.RC_KERNEL), ("qb", "t2", runner.RC_KERNEL)], False)):
        runner.CARD_STATE = Path(outdir) / f"cs_{name}"
        for qq, t, rc_ in recs:
            (Path(outdir) / name / qq / "failed").mkdir(parents=True, exist_ok=True)
            runner._record_failure(Path(outdir) / name / qq, t, "GPU-test", rc_, "x", count_card=rc_ != runner.RC_KERNEL)
        res[f"exclusion_count_{name}"] = runner.is_excluded("GPU-test") == want
    runner.CARD_STATE = old
    # deterministic failure on every card (a code defect: simulated post-check failure): recorded on g1 without
    # exclusion, the checkpoint of the first task is set aside (the second card restarts from scratch), the canary
    # re-runs after each failure; failing again on g2 makes both tasks dead and blames no card
    cs_k = Path(outdir) / "cardstate_kernel"
    cs_k.mkdir()
    shutil.copy(ref_file, cs_k / ref_file.name)
    qk = Path(outdir) / "qk"
    kt = [dict(gf[0], block=110 + i, tag="test_kernel_check") for i in range(2)]
    for i, t in enumerate(kt):
        (Path(outdir) / f"kc{i}.json").write_text(json.dumps(t))
    sh("submit", "--queue", qk, *[Path(outdir) / f"kc{i}.json" for i in range(2)])
    (qk / "ckpt").mkdir(exist_ok=True)
    (qk / "ckpt" / f"{runner.task_id(kt[0])}.ckpt").write_bytes(b"checkpoint written on g1")
    kenv = dict(os.environ, P3N_CARD_STATE=str(cs_k), P3N_TEST_HOOKS="1")
    k1 = subprocess.run([PY, RUN, "worker", "--queue", str(qk), "--gpu-uuid", g1], capture_output=True, env=kenv)
    runner.CARD_STATE = cs_k
    after_g1 = dict(worker_rc=k1.returncode, excluded=runner.is_excluded(g1),
                    canary_runs=len(canaries(qk, g1)),
                    ckpt_set_aside=(not (qk / "ckpt" / f"{runner.task_id(kt[0])}.ckpt").exists()
                                    and len(list((qk / "ckpt").glob(f"{runner.task_id(kt[0])}.ckpt.failed_{g1}_*"))) == 1),
                    failures=[[(r["rc"], r.get("fresh")) for r in runner._failures(qk, runner.task_id(t))] for t in kt])
    k2 = subprocess.run([PY, RUN, "worker", "--queue", str(qk), "--gpu-uuid", g2], capture_output=True, env=kenv)
    after_g2 = dict(worker_rc=k2.returncode, done=len(list((qk / "done").glob("*.json"))),
                    states=[runner.task_state(qk, runner.task_id(t), None) for t in kt],
                    g1_excluded=runner.is_excluded(g1), g2_excluded=runner.is_excluded(g2))
    runner.CARD_STATE = old
    res["deterministic_failure_worker_path"] = dict(after_g1=after_g1, after_g2=after_g2)
    # attribution needs a fresh failed attempt with the same code: a failure of a resumed attempt, or of other code,
    # is not counted when the task later succeeds elsewhere (in process, scratch card state)
    cs_a = Path(outdir) / "cs_attr"
    runner.CARD_STATE = cs_a
    cs_a.mkdir()
    qa = Path(outdir) / "q_attr"
    (qa / "failed").mkdir(parents=True)
    code = lib.IMPORTED["code_sha"]

    def done_on(tid, cards):
        """Attribution reads the done record and counts the failure only when the later success was computed on that card
        (an output taken from the cache proves nothing about it). outputs is a list, as runner writes it; this queue
        is not registered, so no status call reads these records."""
        lib.publish(qa / "done" / f"{tid}.json",
                    lib.encode(dict(outputs=[], code_sha=code, computed_on=sorted(cards))), overwrite=True)

    for t, fresh, c in (("a1", False, code), ("a2", True, "0" * 64), ("a3", False, code)):
        runner._record_failure(qa, t, "GPU-attr", 12, "x", count_card=False, suspect=True, fresh=fresh, code_sha=c)
        done_on(t, ["GPU-other"])
        runner._attribute_unattributed(qa, t, "GPU-other")
    res["attribution_needs_fresh_same_code"] = not runner.is_excluded("GPU-attr")
    for t in ("b1", "b2"):
        runner._record_failure(qa, t, "GPU-attr2", 12, "x", count_card=False, suspect=True, fresh=True, code_sha=code)
        done_on(t, ["GPU-other"])
        runner._attribute_unattributed(qa, t, "GPU-other")
    res["attribution_fresh_same_code_excludes"] = runner.is_excluded("GPU-attr2")
    # the later success was not computed on this card (reused output), and there is the case with no done record
    for t in ("c1", "c2"):
        runner._record_failure(qa, t, "GPU-attr3", 12, "x", count_card=False, suspect=True, fresh=True, code_sha=code)
        done_on(t, ["GPU-elsewhere"])
        runner._attribute_unattributed(qa, t, "GPU-other")
    for t in ("d1", "d2"):
        runner._record_failure(qa, t, "GPU-attr4", 12, "x", count_card=False, suspect=True, fresh=True, code_sha=code)
        runner._attribute_unattributed(qa, t, "GPU-other")
    res["attribution_needs_real_computation"] = (not runner.is_excluded("GPU-attr3")
                                                 and not runner.is_excluded("GPU-attr4"))
    runner.CARD_STATE = old
    # canary: a altered reference excludes the card and lists its outputs (of every queue) as suspect
    q4 = Path(outdir) / "q4"
    f = Path(outdir) / "small.json"
    f.write_text(json.dumps(tasks[7]))
    sh("submit", "--queue", q4, f)
    w = sh("worker", "--queue", q4, "--gpu-uuid", g2)
    ref2 = cs2 / ref_file.name
    ref_ok = ref2.exists() and w.returncode == 0
    refd = json.loads(ref2.read_text())
    ref2.write_text(json.dumps(dict(refd, digests=["0" * 64] * len(refd["digests"]))))
    f2 = Path(outdir) / "small2.json"
    f2.write_text(json.dumps(dict(tasks[7], block=1)))
    sh("submit", "--queue", q4, f2)
    w = sh("worker", "--queue", q4, "--gpu-uuid", g2)
    sus = cs2 / f"SUSPECT_{g2}.json"
    res["canary"] = dict(reference_used=ref_ok, mismatch_worker_rc=w.returncode,
                         excluded=runner.is_excluded(g2),
                         suspect=json.loads(sus.read_text()) if sus.exists() else None,
                         status_rc=sh("status", "--queue", q4).returncode)
    # host-wide card lock: a worker of another queue cannot take a held card. The canary reference changed by the test
    # above is restored first; one worker holds the card (seen holding the host lock) while a worker of another queue
    # tries to take it, and the holder is still alive after the attempt.
    ref2.write_text(json.dumps(refd))
    q5, q6 = Path(outdir) / "q5", Path(outdir) / "q6"
    for qq in (q5, q6):
        sh("submit", "--queue", qq, Path(outdir) / "orphan.json")
    def card_held():
        import fcntl
        with open(runner.CARD_LOCKS / f"{g1}.lock", "a") as fh:
            try:
                fcntl.lockf(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.lockf(fh, fcntl.LOCK_UN)
            return False
    runner.CARD_LOCKS.mkdir(parents=True, exist_ok=True)
    free_before_holder = not card_held()          # no other process holds g1: the holder below is the one holding it
    hold = subprocess.Popen([PY, RUN, "worker", "--queue", str(q5), "--gpu-uuid", g1])
    held_before = held_after = False
    other = None
    try:
        wait_for(lambda: card_held() or hold.poll() is not None, 120)
        held_before = hold.poll() is None and card_held()
        other = sh("worker", "--queue", q6, "--gpu-uuid", g1)
        held_after = hold.poll() is None
    finally:
        holder_rc_before_kill = hold.poll()
        hold.kill()
        hold.wait()
    res["cross_queue_card_lock"] = (free_before_holder and held_before and held_after and other is not None
                                    and other.returncode != 0 and "holds card" in (other.stderr + other.stdout))
    res["cross_queue_card_lock_detail"] = dict(
        free_before_holder=free_before_holder, held_before=held_before, held_after=held_after, holder_pid=hold.pid,
        holder_rc_before_kill=holder_rc_before_kill, other_rc=None if other is None else other.returncode,
        other_out=None if other is None else (other.stderr + other.stdout)[-300:])
    # malformed (non-object) task file; exception classification
    (q / "tasks" / "0123456789abcdef0123.json").write_text("[1]")
    w5 = sh("worker", "--queue", q, "--cpu")
    import torch
    res["non_object_task_file"] = dict(worker_rc=w5.returncode,
                                       state=runner.task_state(q, "0123456789abcdef0123", None))
    res["classify"] = dict(oom=runner.classify(torch.cuda.OutOfMemoryError("x")),
                           code=runner.classify(lib.CodeChanged("x")), value=runner.classify(ValueError("x")),
                           runtime=runner.classify(RuntimeError("x")), oserror=runner.classify(OSError(28, "full")),
                           cuda=runner.classify(RuntimeError("CUDA error: an illegal memory access was encountered")),
                           index=runner.classify(IndexError("x")), assertion=runner.classify(AssertionError("x")),
                           memory=runner.classify(MemoryError()),
                           kernel_check=runner.classify(lib.KernelCheck("x")),
                           corrupt_file=runner.classify(lib.CorruptFile("x")))
    df, td, wk, fa = res["device_failure"], res["task_defect"], res["worker_killed"], res["fatal"]
    cn = res["canary"]
    sus_all = cn["suspect"] or []
    ok = (res["canary_ref"]["rc"] == 0 and res["canary_ref"]["exists"] and res["canary_ref_one_card_refused"]
          and res["card_switch_resume_equals_uninterrupted"]
          and res["exclusion_across_queues"]["worker_rc"] == 2 and res["exclusion_across_queues"]["done"] == 0
          and res["exclusion_across_queues"]["status_rc"] == 2
          and res["busy_card"]["busy_seen"] and res["busy_card"]["worker_rc"] == 0 and res["busy_card"]["done"] == 1
          and res["busy_card"]["busy_cleared"]
          and res["torn_claim"] == dict(status_rc_before=1, worker_rc=0, done=True)
          and res["test_hook_off_by_default"] == dict(worker_rc=0, done=True) and res["run_cli_refuses_final"]
          and res["run_cli_refuses_query"] and res["run_task_without_claim"] == dict(rc=5, outputs=0)
          and res["no_canary_reference"] == dict(worker_rc=2, canary_error=True, host_wide_mark=True, done=0)
          and res["canary_error_cleared"] == dict(worker_rc=0, host_wide_mark=False, queue_mark=False, done=True)
          and res["attribution_needs_fresh_same_code"] and res["attribution_fresh_same_code_excludes"]
          and res["attribution_needs_real_computation"]
          and all(res[f"exclusion_count_{n}"] for n in ("two_tasks_two_queues", "same_task_two_queues",
                                                          "kernel_checks"))
          and res["deterministic_failure_worker_path"] == dict(
              after_g1=dict(worker_rc=0, excluded=False, canary_runs=2, ckpt_set_aside=True,
                            failures=[[(12, False)], [(12, True)]]),
              after_g2=dict(worker_rc=0, done=0, states=["dead", "dead"], g1_excluded=False,
                            g2_excluded=False))
          and any(str(qh) in x for x in sus_all) and any(str(q4) in x for x in sus_all)
          and res["submit_rc"] == 0 and res["duplicate_card_refused"] and res["stop"]["gpu_rc"] == 4
          and res["stop"]["cpu_rc"] in (0, 4) and res["stop"]["status_rc"] == 4 and res["stop"]["claims_left"] == 0
          and res["restart_rcs"] == [0, 0] and res["status_rc"] == 0 and res["done_records"] == len(tasks)
          and res["digests_match"] and len(set(res["long_task_lineage_uuids"])) == 2
          and df["after_g1"] == dict(worker_rc=0, excluded=False, canary_runs=2,
                                     failures=[[(True, 12, True)], [(True, 12, True)]])
          and df["worker2_rc"] == 0 and df["g1_excluded"] and not df["g2_excluded"]
          and df["states"] == ["done", "done"] and df["status_rc"] == 2
          and td["failure_cards"] == ["task"] and td["state"] == "dead" and td["worker_rc"] == 0
          and res["corrupt_task_file"]["state"] == "dead" and res["corrupt_task_file"]["worker_rc"] == 0
          and len(wk["children"]) == 1 and wk["children_alive_after"] == [] and wk["status_rc_stale"] == 1
          and wk["rerun_rc"] == 0 and wk["status_rc_after"] == 0
          and fa["worker_rc"] == 3 and fa["status_rc"] == 3 and fa["fatal_file"] and fa["claims_left"] == 0
          and bool(df["suspect_outputs_of_g1"])
          and cn["reference_used"] and cn["mismatch_worker_rc"] == 2 and cn["excluded"] and bool(cn["suspect"])
          and cn["status_rc"] == 2 and res["cross_queue_card_lock"]
          and res["non_object_task_file"]["state"] == "dead" and res["non_object_task_file"]["worker_rc"] == 0
          and res["classify"] == dict(oom=5, code=6, value=5, runtime=12, oserror=9, kernel_check=12, corrupt_file=9,
                                       cuda=12, index=12, assertion=12, memory=9))
    res["ok"] = bool(ok)
    res["stamp"] = lib.verify_stamp(__file__)
    lib.publish(Path(outdir) / "v_queue.json", lib.encode(res), overwrite=True)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
