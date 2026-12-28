"""Rows of the two further conditions for the scaling figure, computed as in parts e2 and e3 of analysis.py (same functions, new random numbers), after scoring. -> out/new/scaled.json
Usage (repository root, CUDA_VISIBLE_DEVICES= ): new_scaled.py RUN"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import analysis as an
import newcond as nc
from analysis import BIG, SMALL, need, sha

SEED = 20270301


def main(run):
    d, res = nc.design(), json.loads((nc.NEW / "new.json").read_text())
    need(res["stamp"]["frozen"] == sha(nc.NEW / "frozen.json"), "another scoring")
    g = json.loads((an.ROOT / "results/a_final/scaling/ng_scaling_curve.json").read_text())["points"]
    line = lambda x: float(np.exp(np.interp(np.log(x), np.log([p["x"] for p in g]), np.log([p["mean"] for p in g]))))
    shape = {(r["tag"], r["L"]): r for r in res["shape"]}
    rows, share = [], []
    with tempfile.TemporaryDirectory() as tmp:
        sim = an.c.Sim(Path(tmp), 12)
        for q in d["conditions"]:
            t = nc.pt.tag(q["T"], q["h"])
            r = res["info"][t]["rates"]
            I, td, v, r0 = r["R2"][-1], r["t_d_R2"][-1], r["v"], r["r0"]
            Lx = (v / I) ** (1 / 3); tx = Lx / v
            for L in SMALL + BIG:
                W = q["W"][str(L)]
                tau = np.concatenate([nc.files(run, d, what="ising", use=f"ref{i}", T=q["T"], h=q["h"], L=L) for i in (0, 1)])
                nets = [nc.files(run, d, what="net", kind="attention", seed=s, T=q["T"], h=q["h"], L=L) for s in range(3)]
                at = np.concatenate(nets)
                b = sim(L, I, v, r0, 32768, 64, SEED + len(rows))
                R, s = an.shape_of(tau, W)[0], shape[t, L]
                need(abs(R - s["R"]) < 1e-12 and abs(L / Lx - s["x"]) < 1e-12, "the scored shape is not repeated")
                RN = an.shape_of(np.maximum(1, np.ceil(td + b)).astype(np.int64), W)[0]
                sc = lambda y: (float(np.minimum(y, W).mean()) - td) / tx
                ref = sc(tau)
                rows.append(dict(tag=t, T=q["T"], h=q["h"], L=L, x=L / Lx, ref=ref, ref_left=float((tau > W).mean()), att=sc(at), att_left=float((at > W).mean()), R=float(R), R_NG=float(RN), R_one=s["R_one"], minus=float(R - RN),
                                 ratio=ref / float(np.minimum(b / tx, (W - td) / tx).mean()), curve=ref / line(L / Lx), att_curve=sc(at) / line(L / Lx),
                                 mean=float(np.minimum(tau, W).mean()), nets=[float(np.minimum(y, W).mean() / np.minimum(tau, W).mean()) for y in nets], att_mean=float(np.minimum(at, W).mean() / np.minimum(tau, W).mean()),
                                 seen=float((tau <= q["end"][str(L)]).mean()) if str(L) in q["end"] else None))
                print(t, L, {k: round(x, 3) for k, x in rows[-1].items() if isinstance(x, float)}, flush=True)
    (nc.NEW / "scaled.json").write_text(json.dumps(dict(rows=rows, stamp=dict(script=sha(__file__), frozen=res["stamp"]["frozen"], new=sha(nc.NEW / "new.json"))), indent=0, allow_nan=False))


main(Path(sys.argv[1]))
