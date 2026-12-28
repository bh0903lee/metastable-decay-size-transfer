"""A dev stage 0: check of the eq_plus preparation length n_eq.

eq_plus prepares each parent by n_eq sweeps at +|h| from the all-up state (main/gpu_kernel.py), then flips the field.
If n_eq is long enough, the magnetisation at the end of the preparation (prep_M) is already stationary, so its
distribution is the same for n_eq and 2 n_eq.

Usage (project root, python):
  python research/a_dev/stage0.py gen OUTDIR [--neq 1,256,512]    task JSONs + MANIFEST + SHA256SUMS (verify role)
  python research/a_dev/stage0.py analyze OUT_DIR RESULT.json [--neq 1,256,512]

Tasks: kind natural, role verify (no registry row), prep eq_plus, cells T{1.8,2.0} x |h|{0.14,0.36} x L{24,64}, 2048
parents (block 0, j 0..2048), window 1, block_times [1], m_stride 1, detection as in gen_a_dev (DETECT). n_eq values
from --neq = (control, n1, n2), default (1, 256, 512); the runs of a cell are independent streams (neq is in the key).
The control is a positive control: one sweep from all up is far from stationary, so control vs n2 must differ;
otherwise the check is not sensitive and no conclusion is drawn.

Decision rule: for each cell, compare prep_M per spin (m = prep_M / L^2) between the two n_eq:
- two-sample Kolmogorov-Smirnov p-value, and z = (mean_2 - mean_1) / sqrt(var_1/n_1 + var_2/n_2).
- A cell differs when KS p < ALPHA / #cells (Bonferroni, ALPHA = 0.05) or |z| > Z_MAX (3).
- Sensitivity: the positive control differs from n2 in every cell (same rule). If not, the result is "insensitive"
- n_eq = n1 passes when the control is sensitive and no cell differs between n1 and n2. If a cell differs, the plan
  doubles n_eq (n1 = 512 vs n2 = 1024, a new task set) and repeats.
- Every output must be one of the generated tasks (spec and stream key equal to spec(T, h, L, n_eq)); the result
  records the task-set SHA256SUMS digest. A cell with zero spread or mean m >= 1 (preparation did nothing) stops it.
"""
import argparse
import glob
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "main"))
sys.path.insert(0, str(ROOT / "research" / "a_dev"))
import lib  # noqa: E402
import plan  # noqa: E402
from gen_a_dev import DETECT  # noqa: E402

TS, HS, LS = (1.8, 2.0), (0.14, 0.36), (24, 64)
ALPHA, Z_MAX = 0.05, 3.0
WANT = "20d153cfd004f337cddd13f006b106a46d922403fd661dd4bc9245f398dd9760"


def spec(T, h, L, n_eq):
    return dict(exp="A", kind="natural", role="verify", T=T, h=-h, L=L, prep="eq_plus", n_eq=n_eq, block=0, n_blocks=1,
                j0=0, j1=2048, window=1, m_stride=1, block_times=[1], tag="", **DETECT)


def task_set(neqs):
    """(file name, spec, stream key, file bytes) of the task set, and the bytes of its MANIFEST and SHA256SUMS."""
    out, man, keys = [], [], set()
    for T in TS:
        for h in HS:
            for L in LS:
                for ne in neqs:
                    s = spec(T, h, L, ne)
                    plan.check_physics(s)
                    plan.check_obs(s)
                    k = plan.stream_key(s)
                    if k in keys:
                        raise SystemExit(f"duplicate key {k}")
                    keys.add(k)
                    name = f"{len(out):03d}.json"
                    out.append((name, s, k, json.dumps(s, indent=1, sort_keys=True).encode()))
                    man.append(dict(file=name, kind="natural", cell=plan.cell_key(s), key=k, n_eq=ne))
    mb = json.dumps(man, indent=1).encode()
    files = sorted([(n, b) for n, _, _, b in out] + [("MANIFEST.json", mb)])
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in files).encode()
    return out, mb, sums


def gen(outdir, neqs):
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=False)
    out, mb, sums = task_set(neqs)
    for n, _, _, b in out:
        (od / n).write_bytes(b)
    (od / "MANIFEST.json").write_bytes(mb)
    (od / "SHA256SUMS").write_bytes(sums)
    print(len(out), "tasks, SHA256SUMS sha256", hashlib.sha256(sums).hexdigest())


def analyze(outd, outp, neqs):
    tasks, _, sums = task_set(neqs)
    want = {plan.family_key(s): s for _, s, _, _ in tasks}   # runner.execute writes family_key for GPU tasks
    got = {}
    inputs = {}
    for f in sorted(glob.glob(str(Path(outd) / "*.npz"))):
        if f.endswith(".diag.npz"):
            continue
        a, m = lib.load_all(f)
        s = m["spec"]
        k = m["stream_key"]
        if m["code"]["code_sha"] != WANT or k not in want or s != want[k]:
            raise SystemExit(f"output {f} is not one of the generated tasks (or not of the expected code version)")
        key = (s["T"], -s["h"], s["L"], s["n_eq"])
        if key in got:
            raise SystemExit(f"duplicate {key}")
        pm = np.asarray(a["prep_M"], dtype=float)
        if len(pm) != s["j1"] - s["j0"]:
            raise SystemExit(f"{f}: {len(pm)} parents")
        x = pm / s["L"] ** 2
        if not (x.std(ddof=1) > 0 and x.mean() < 1):
            raise SystemExit(f"{f}: degenerate prep_M (sd {x.std(ddof=1)}, mean {x.mean()}): preparation did nothing")
        got[key] = x
        inputs[Path(f).name] = m["content_sha256"]
    if len(got) != len(want):
        raise SystemExit(f"incomplete: {len(got)} of {len(want)} outputs")
    nc, n1, n2 = neqs
    cells = sorted({k[:3] for k in got})

    def compare(x, y):
        ks = ks_2samp(x, y)
        z = (y.mean() - x.mean()) / math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        if not (np.isfinite(z) and np.isfinite(ks.pvalue)):
            raise SystemExit("non-finite statistic")
        return dict(ks_D=float(ks.statistic), ks_p=float(ks.pvalue), z=float(z),
                    differs=bool(ks.pvalue < ALPHA / len(cells) or abs(z) > Z_MAX))
    rows = []
    for c in cells:
        x0, x, y = got[c + (nc,)], got[c + (n1,)], got[c + (n2,)]
        main_, ctrl = compare(x, y), compare(x0, y)
        rows.append(dict(T=c[0], h=c[1], L=c[2], n=[len(x0), len(x), len(y)],
                         mean=[float(v.mean()) for v in (x0, x, y)], sd=[float(v.std(ddof=1)) for v in (x0, x, y)],
                         q=[np.quantile(v, (0.01, 0.5, 0.99)).tolist() for v in (x0, x, y)], main=main_, control=ctrl))
        print(c, "mean %.5f %.5f %.5f | %d vs %d: KS p %.3g z %.2f %s | control: KS p %.3g z %.2f %s" % (
            x0.mean(), x.mean(), y.mean(), n1, n2, main_["ks_p"], main_["z"], "DIFFERS" if main_["differs"] else "same",
            ctrl["ks_p"], ctrl["z"], "differs" if ctrl["differs"] else "NOT DETECTED"), flush=True)
    sensitive = all(r["control"]["differs"] for r in rows)
    same = not any(r["main"]["differs"] for r in rows)
    verdict = "insensitive" if not sensitive else ("pass" if same else "differs")
    print(f"control sensitive: {sensitive}; n_eq {n1} vs {n2}: {verdict}", flush=True)
    Path(outp).write_text(json.dumps(dict(
        code_sha=WANT, script="research/a_dev/stage0.py", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        task_set_sums_sha256=hashlib.sha256(sums).hexdigest(), inputs_content_sha256=inputs,
        params=dict(ALPHA=ALPHA, Z_MAX=Z_MAX, neq=list(neqs)), sensitive=sensitive, verdict=verdict, cells=rows), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "analyze"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--neq", default="1,256,512")
    a = ap.parse_args()
    neqs = tuple(int(x) for x in a.neq.split(","))
    if len(neqs) != 3 or not 1 <= neqs[0] < neqs[1] < neqs[2]:
        raise SystemExit("--neq takes three increasing values: control, n1, n2")
    if a.cmd == "gen":
        gen(a.paths[0], neqs)
    else:
        analyze(a.paths[0], a.paths[1], neqs)


if __name__ == "__main__":
    main()
