"""Diagnosis of the holdout test from the saved files. It replaces nothing in the main result.

Usage (repository root, CPU): holdout_condition_breakdown.py OUT.json | holdout_condition_breakdown.py OUT.json --check
--check compares OUT.json with what the saved files give now; otherwise OUT.json is overwritten.

contribution  what each holdout condition adds to the main comparison R and to its two terms (sum over the 7 conditions = R)
without_two   the differences without T = 1.6, |h| = 0.12 and 0.14. The cells keep their 2000 saved resamples of policy_score.py, so the pools, the
              parents and the seed are those of the main result.
life          mean reversal time inside the window, sum of S(t) over t < W: truth, candidates 4 and 5 with their training seeds, refitted simulation
window        the scoring window W of every cell, by category
seen          share of the parents that have reversed by the last recorded time of the query schedule, in the truth and in the bought parents
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/cand"))
import policy_score as ps                                       # noqa: E402  imported only: Group, verdict, balance

S = "results/a_final/score_copy/"
Q = "results/a_query/"
TABLES = "results/a_policy/frozen/tables.json"
TWO = ((1.6, 0.12), (1.6, 0.14))
R = "pick:main - R1"
used = {}


def need(ok, text):
    if not ok:
        raise SystemExit("holdout_condition_breakdown: " + text)


def path(p):
    """An input file; its hash goes to the output."""
    used[p] = hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    return ROOT / p


def same(a, b):
    return abs(a - b) <= 1e-9 * max(1, abs(a))


def diagnose():
    r, t = (json.loads(path(p).read_text(encoding="utf-8")) for p in (S + "result.json", TABLES))
    truth_file, obs_file = path(S + "truth.npz"), path(Q + "obs/obs.npz")
    need(used[TABLES] == r["stamp"]["tables"] and used[S + "truth.npz"] == r["truth"] and used[Q + "obs/obs.npz"] == r["obs"], "not the files of the result")
    need(hashlib.sha256(Path(ps.__file__).read_bytes()).hexdigest() == r["script"], "not the scoring code of the result")
    listed = dict(x.split()[::-1] for x in path("results/a_final/SHA256SUMS_score").read_text().splitlines())
    need(listed["result.json"] == used[S + "result.json"] and listed["truth.npz"] == used[S + "truth.npz"], "not the retrieved files")
    buy = [o for o in t["conditions"] if "parents" in o]
    need(len(buy) == 7 and t["budgets"] == r["budgets"] == [256, 1024, 4096], "7 conditions and 3 budgets expected")
    data = {}
    for o in buy:
        for L in o["cells"]:
            p = f"{S}cells/{o['tag']}_L{L}.npz"
            with np.load(path(p)) as z:
                need(used[p] == listed[p[len(S):]] and z["script"].item() == r["script"] and z["truth"].item() == r["truth"] and z["frozen"].item() == r["frozen"], p)
                if int(L) >= 96:
                    data[o["T"], o["h"], int(L)] = {k: z[k] for k in ("names", "point", "draws")}
    need(len(data) == 28, "28 cells expected")
    g, G = ps.Group(data, list(data)), r["groups"]["main"]
    pairs = [k.split(" - ") for k in (R, "pick:main - single", "single - R1", "3 - R1", "pick:main - measured", "R1 - hindsight", "R2 - R1")]
    for a, b in pairs:                                          # the same resamples give the published values again
        x, y = g.diff(a, b), G["difference"][f"{a} - {b}"]
        need(same(x["value"], y["value"]) and all(map(same, x["interval95"], y["interval95"])) and x["verdict"] == y["verdict"], f"{a} - {b}: the published value is not repeated")

    part = {}
    for o in buy:
        c = G["condition"][o["tag"]]
        part[o["tag"]] = {k: c[k]["value"] / 7 for k in (R, "pick:main - single", "single - R1")}
        part[o["tag"]]["share_of_R"] = part[o["tag"]][R] / G["difference"][R]["value"]
    need(all(same(sum(x[k] for x in part.values()), G["difference"][k]["value"]) for k in (R, "pick:main - single", "single - R1")), "the parts do not add up")
    two = [o["tag"] for o in buy if (o["T"], o["h"]) in TWO]
    contribution = dict(conditions=part, two=dict(conditions=two, value=sum(part[k][R] for k in two), share_of_R=sum(part[k]["share_of_R"] for k in two)))

    left = g.sub(lambda q: q[:2] not in TWO)
    need(len(left.cells) == 20 and len(two) == 2, "20 cells expected")
    without = dict(cells=20, conditions=5, difference={f"{a} - {b}": left.diff(a, b) for a, b in pairs}, loss={k: left.loss(k)["all"] for k in ("pick:main", "single", "R1", "3", "hindsight")})

    life, seen = {}, {}
    cell = {(x["T"], x["h"], x["L"]): x for x in r["cells"]}
    with np.load(truth_file) as tau, np.load(obs_file) as obs:
        for o in buy:
            tag = o["tag"]
            seen[tag] = {}
            for L, bt in o["bt"].items():
                y, n, last = tau[f"{tag}_L{L}"].ravel(), obs[f"{tag}_L{L}"], bt[-1]
                need(sorted(set(bt)) == bt and 0 <= n.min() and n.max() <= len(bt), f"{tag} L{L}: interval numbers")
                seen[tag][L] = dict(last_record=last, predicted_median=o["hat"][L], true_median=float(np.median(np.minimum(y, o["cells"][L]["W"] + 1))),
                                    truth=float(np.mean(y <= last)), bought=float(np.mean(n < len(bt))))
            if (o["T"], o["h"]) not in TWO:
                continue
            f = f"{Q}work/pred_{tag}.npz"
            with np.load(path(f)) as z:
                life[tag] = {}
                for L, x in o["cells"].items():
                    W, sweeps = x["W"], np.arange(x["W"])
                    total = lambda s: float(np.interp(sweeps, x["times"], s).sum())
                    v = dict(W=W, truth=float(np.minimum(tau[f"{tag}_L{L}"], W).mean()))
                    need(same(v["truth"], cell[o["T"], o["h"], int(L)]["mean_life"]), f"{tag} L{L}: another mean life")
                    v.update({k: total(x["S"][k]) for k in ("4", "4s0", "4s1", "4s2", "5", "5s0", "5s1", "5s2")})
                    need(all(abs(v[k] - sum(v[f"{k}s{s}"] for s in range(3)) / 3) < 1e-6 * v[k] for k in "45"), f"{tag} L{L}: not the pooled seeds")
                    curve = {i: total(z[f"curves_L{L}"][i]) for i in np.unique(z[f"R1|L{L}"])}
                    v["R1"] = [float(np.mean([curve[i] for i in row])) for row in z[f"R1|L{L}"]]      # by budget, mean over the 64 pools
                    life[tag][L] = v
            need(used[f] == next(h for k, h in json.loads(path("results/a_policy/locks_copy/A_PRED.json").read_text())["files"].items() if k.endswith(f"/pred_{tag}.npz")), f"{f} is not the one that A_PRED binds")
    kind = lambda o, L: "size_transfer" if "parents" not in o else "main" if int(L) >= 96 else "condition_transfer"
    window = {k: {f"{o['tag']}_L{L}": x["W"] for o in t["conditions"] for L, x in o["cells"].items() if kind(o, L) == k} for k in ("main", "condition_transfer", "size_transfer")}
    need([len(x) for x in window.values()] == [28, 28, 32], "28, 28 and 32 windows expected")
    z = lambda T: (2 / T - np.mean([2 / 1.8, 2 / 2.0])) / np.std([2 / 1.8, 2 / 2.0])                  # the input of candidates 4 and 5 (learned.py condition_scale)
    return dict(note="additional analysis; does not replace the main result", budgets=r["budgets"], contribution=contribution, without_two=without, life=life, seen=seen,
                window=window, temperature_input={str(T): float(z(T)) for T in (1.6, 1.8, 2.0)},
                resampling=dict(draws=r["boot"], seed=ps.SEED_BOOT, source="the draws saved by policy_score.py cells"), m=ps.M,
                code={"holdout_condition_breakdown.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "policy_score.py": r["script"]}, inputs=dict(sorted(used.items())))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--check"]):
        raise SystemExit(__doc__)
    text, out = json.dumps(diagnose(), indent=1, ensure_ascii=False) + "\n", Path(sys.argv[1])
    if sys.argv[2:]:
        same_file = out.read_text(encoding="utf-8") == text
        print("same" if same_file else "DIFFERENT")
        raise SystemExit(0 if same_file else 1)
    out.write_text(text, encoding="utf-8")
    print("written", out)
