"""Checks of the trained candidates 4 and 5 before the freeze. Items 1 and 2 must pass. Item 3 and the one-sweep
statistics are reported only: they never change or replace a candidate.

Usage (repository root, python):
  precheck.py fields PACK_DIR RUN_DIR OUT.json [--n 2048]    one GPU: items 1 and 2 on the trained weights with recorded fields,
                                                            and one sweep after a recorded history, predicted against recorded
  precheck.py curves PLAN MODELS OUT.json                   CPU: item 3, repeated prediction of split S against the development data

One sweep: natural parents 1536-2047 of block 0 (never used for fitting), sources with M / L^2 above the filter of the
run, so that leaving out the sweep of the reversal does hardly select. For each source the model draws DRAWS + 1 next
fields. The mean of DRAWS of them is the reference m; the recorded next field and the extra draw are compared with it
in the same way. If the model is right, both have the same law, so every statistic of the two must agree. Split S was
fitted with L = 24, 32 only: L = 48, 64 test the size. The validation parents chose the epoch in the fitted cells. The
reference of `curves` (blocks 0, 1) holds, at L = 24, 32, the parents of the fit, of the epoch and of the choice of
stage 1; L = 48, 64 entered no weight, but the same cells chose the setting in stage 2. Translation is judged without
cuDNN: at L = 24 cuDNN rounds a 3 x 3 convolution differently at even and odd places, up to 3e-4 in a probability;
without it, or moved by two blocks, the change is 0. floor: mean loss of a right model, 3 x 4096 predicted parents
against 4096. The arithmetic of the networks is tested in test_learned.py.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runstore                                                 # noqa: E402

DRAWS, BOOT, SEED, TOL, BIG = 16, 1000, 20261223, 1e-5, 3


# ---- one sweep
def largest(f):
    """Blocks of the largest cluster (side neighbours, periodic) of blocks with at least BIG down spins, for each field."""
    from scipy.ndimage import label
    out = np.zeros(len(f), np.int64)
    for i, x in enumerate(f >= BIG):
        a, k = label(x)
        if not k:
            continue
        up = np.arange(k + 1)                                   # union of the labels that meet across the boundary

        def root(q):
            while up[q] != q:
                q = up[q]
            return q
        for p, q in [*zip(a[0], a[-1]), *zip(a[:, 0], a[:, -1])]:
            if p and q:
                up[root(p)] = root(q)
        c = np.bincount(a.ravel(), minlength=k + 1)
        tot = np.zeros(k + 1, np.int64)
        for q in range(1, k + 1):
            tot[root(q)] += c[q]
        out[i] = tot.max()
    return out


def stats(r):
    """Per field, from the residuals r (n, B, B): square of their sum, and means of products at fixed distances; per block."""
    n, B, _ = r.shape
    pair = lambda *s: np.mean([(r * np.roll(r, q, (1, 2))).mean((1, 2)) for q in s], 0)
    return dict(total=r.sum((1, 2)) ** 2 / B ** 2, own=(r ** 2).mean((1, 2)), side=pair((0, 1), (1, 0)), diagonal=pair((1, 1), (1, -1)),
                two=pair((0, 2), (2, 0)))


def compare(a, b, who, rng):
    """Mean of a (recorded) and b (drawn) and their difference with a 95 % interval; whole parents are drawn again."""
    u, inv = np.unique(who, return_inverse=True)
    S = np.stack([np.bincount(inv, w, len(u)) for w in (a, b, np.ones(len(a)))])
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), BOOT)
    t = w @ S.T
    d = t[:, 0] / t[:, 2] - t[:, 1] / t[:, 2]
    return dict(recorded=float(a.mean()), model=float(b.mean()), difference=float(a.mean() - b.mean()), interval95=np.percentile(d, [2.5, 97.5]).tolist())


def tail(a, b, who, rng, qs=(0.5, 0.9, 0.99, 0.999)):
    """Quantiles of the largest cluster, recorded and drawn, and the 95 % interval of their difference; whole parents are drawn again."""
    u, inv = np.unique(who, return_inverse=True)
    out, o, d = {}, [np.argsort(v, kind="stable") for v in (a, b)], []
    at = lambda v, k, c, q: v[k][np.minimum(np.searchsorted(c, q * c[-1], "left"), len(k) - 1)]
    for _ in range(BOOT):
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))[inv]
        d.append([at(a, o[0], np.cumsum(w[o[0]]), q) - at(b, o[1], np.cumsum(w[o[1]]), q) for q in qs])
    ci, one = np.percentile(d, [2.5, 97.5], axis=0).T, np.arange(1, len(a) + 1)
    for q, i in zip(qs, ci):
        out[str(q)] = dict(recorded=int(at(a, o[0], one, q)), model=int(at(b, o[1], one, q)), interval95=i.tolist())
    return out


def structure(m, hist, T, h, dev):
    """Items 1 and 2 on recorded fields: largest change of a probability where none is allowed, and the reach that is seen."""
    import torch
    from learned import colour
    B, n = hist.shape[-1], len(hist)
    first = colour(B, dev)[None].expand(n, B, B)
    p = lambda *x: torch.softmax(m(*x).double(), 1)
    out = {}
    with torch.no_grad():
        for q in (False, True):                                 # both first colours
            mask = first ^ q
            new = m.sweep(hist, T, h, torch.Generator(dev).manual_seed(SEED)).long()
            a = p(hist, T, h, new, mask)
            move = [float((p(*(torch.roll(x, s, (-2, -1)) if x.ndim > 2 else x for x in (hist, T, h, new, mask))) - torch.roll(a, s, (-2, -1))).abs().max())
                    for s in ((1, 0), (0, 1), (3, 2))]
            y, x = B // 2, B // 2 + int(q)                      # a block of the first colour
            i = torch.arange(B, device=dev)
            away = lambda k, at: torch.minimum((k - at) % B, (at - k) % B)
            d = torch.maximum(away(i, y)[:, None].expand(B, B), away(i, x)[None].expand(B, B))
            side = (away(i, y)[:, None] + away(i, x)[None]) == 1
            h2 = hist.clone()
            h2[:, :, y, x] = (h2[:, :, y, x] + 2) % 5
            e = (p(h2, T, h, new, mask) - a).abs().amax((0, 1))
            n2, n3 = new.clone(), new.clone()
            n2[:, y, x] = (n2[:, y, x] + 2) % 5
            n3[:, y, x + 1] = (n3[:, y, x + 1] + 2) % 5         # second colour: its value must never be read
            g = (p(hist, T, h, n2, mask) - a).abs().amax((0, 1))
            s = [m.sweep(z, T, h, torch.Generator(dev).manual_seed(SEED + 1)).long() for z in (hist, h2)]
            moved = (s[0] != s[1]).any(0)
            got = dict(translation=max(move), outside=float(e[d > m.R].max()), inside=float(e[d <= m.R].max()), new_elsewhere=float(g[~side].max()),
                       new_side=float(g[side].max()), answer_read=float((p(hist, T, h, n3, mask) - a).abs().max()),
                       sweep_reach=int(d[moved].max()) if moved.any() else 0)
            for k, v in got.items():
                out[k] = max(out.get(k, 0), v)
    out["ok"] = bool(max(out[k] for k in ("translation", "outside", "new_elsewhere", "answer_read")) <= TOL and out["sweep_reach"] <= m.R + 1
                     and min(out["inside"], out["new_side"]) > 100 * TOL)
    return out


def fields(a):
    import torch
    import learned as M
    if torch.cuda.device_count() != 1:
        raise SystemExit("show exactly one GPU (CUDA_VISIBLE_DEVICES=<uuid>)")
    dev = torch.device("cuda")
    m, cfg = M.load(a.run, dev)
    man = json.loads((Path(a.run) / "data_manifest.json").read_text())
    if runstore.sha(Path(a.pack) / "pack.json") != man["pack_sha256"]:
        raise SystemExit("another pack")
    again, _ = M.load(a.run, dev)
    c, B0, K = man["data"]["filter_c"], man["parents"]["valid"]["natural"], cfg["K"]
    pj, rng, cells = json.loads((Path(a.pack) / "pack.json").read_text())["cells"], np.random.default_rng(SEED), []
    for L in M.LS:
        for T in M.TS:
            for h in M.HS:
                nm, B = M.name("natural", T, h, L), L // 2
                if runstore.sha(Path(a.pack) / f"{nm}.npz") != pj[nm]["sha256"]["npz"]:
                    raise SystemExit(f"{nm} differs from pack.json")
                with np.load(Path(a.pack) / f"{nm}.npz") as z:
                    ix = {k: z[k] for k in z.files}
                F = np.load(Path(a.pack) / f"{nm}.npy", mmap_mode="r")
                row, t, _ = M.transitions(ix, B0, "natural")
                who = np.repeat(np.arange(*B0), ix["n"][slice(*B0)])
                ok = np.flatnonzero(1 - 2 * M.state(ix, row, t, "down", 0) / L ** 2 > c)
                k = np.sort(rng.choice(ok, min(a.n, len(ok)), replace=False))
                row, t, who = row[k], t[k], who[k]
                hist = np.broadcast_to(ix["init"], (len(k), K, B, B)).copy()
                for b in range(K):
                    g = t - b >= 1
                    hist[g, b] = F[row[g] - 1 - b]
                new = np.asarray(F[row]).astype(np.int64)
                draws = np.empty((DRAWS + 1, len(k), B, B), np.uint8)
                gen = torch.Generator(dev).manual_seed(SEED + len(cells))
                size = max(1, (1 << 18) // B ** 2)
                for i in range(0, len(k), size):
                    x = torch.as_tensor(hist[i:i + size]).to(dev)
                    Th = [torch.full((len(x),), v, device=dev) for v in (T, h)]
                    for d in range(DRAWS + 1):
                        draws[d, i:i + size] = m.sweep(x, *Th, gen).cpu().numpy()
                mean, extra = draws[:DRAWS].mean(0), draws[DRAWS].astype(np.int64)
                x = torch.as_tensor(hist[:16]).to(dev)
                Th = [torch.full((len(x),), v, device=dev) for v in (T, h)]
                with torch.backends.cudnn.flags(enabled=False):
                    s = structure(m, x, *Th, dev)
                u = structure(m, x, *Th, dev)                   # the arithmetic of the predictions: its rounding is reported
                s["ok"] = s["ok"] and max(u[q] for q in ("outside", "new_elsewhere", "answer_read")) <= TOL and u["sweep_reach"] <= m.R + 1
                s["default_arithmetic"] = u
                nw, mk = torch.as_tensor(new[:16]).to(dev), M.colour(B, dev)[None].expand(len(x), B, B)
                with torch.no_grad():
                    s["reloaded"] = float((m(x, *Th, nw, mk) - again(x, *Th, nw, mk)).abs().max())
                s["ok"] = s["ok"] and s["reloaded"] == 0
                A, E = stats(new - mean), stats(extra - mean)
                one = {q: compare(A[q], E[q], who, rng) for q in A}
                one["drift"] = compare((new - mean).mean((1, 2)), (extra - mean).mean((1, 2)), who, rng)
                big = [largest(q) for q in (new, extra)]
                one["largest"] = tail(*big, who, rng)
                one["largest_mean"] = compare(*(v.astype(float) for v in big), who, rng)
                cells.append(dict(T=T, h=h, L=L, sources=len(k), parents=len(set(who.tolist())), fitted=bool(M.in_split(cfg["split"], T, h, L)), structure=s, one_sweep=one))
                print(nm, s["ok"], {q: round(one[q]["recorded"] / one[q]["model"], 3) for q in ("total", "own")}, flush=True)
    rec = dict(run=str(a.run), config={k: cfg[k] for k in ("kind", "split", "K", "R", "lr", "seed")}, best=json.loads((Path(a.run) / "best.json").read_text()),
               filter_c=c, draws=DRAWS, n=a.n, tolerance=TOL, ok=all(x["structure"]["ok"] for x in cells), cells=cells, pack_sha256=man["pack_sha256"],
               code={k: runstore.sha(HERE / k) for k in ("precheck.py", "learned.py", "pack.py", "runstore.py")}, torch=torch.__version__, host=platform.node())
    runstore.put_json(Path(a.out), rec)
    print("ok" if rec["ok"] else "FAIL", flush=True)
    return 0 if rec["ok"] else 1


def late(tau, W, area):
    """Reversals per sweep and spin after the median: events / time at risk, followed up to W (tau = W + 1: not reversed)."""
    med = int(np.median(tau))
    x = tau[tau > med]
    return float((x <= W).sum() / (np.minimum(x, W) - med).sum() / area)


def curves(a):
    ROOT = HERE.parents[1]
    sys.path[:0] = [str(ROOT / "main"), str(ROOT / "research/a_dev")]
    import d6_design as dd
    import search
    plan, tr, rng = json.loads(Path(a.plan).read_text()), search.truth(), np.random.default_rng(SEED)
    if plan["stage"] != 3:
        raise SystemExit("the plan of stage 3 expected")
    prov = search.provenance(a.models, plan)
    out, files = {}, {}
    for kind in search.KINDS:
        J = [j for j in plan["jobs"] if j["kind"] == kind and j["split"] == "S"]
        if sorted(j["seed"] for j in J) != [0, 1, 2] or any(j["cells"] != J[0]["cells"] for j in J) or len(J[0]["cells"]) != 32:
            raise SystemExit("three seeds with 32 cells expected")
        out[kind] = []
        for cell in J[0]["cells"]:
            T, h, L, W = cell
            tau, ref = [search.read_tau(a.models, j, cell) for j in J], np.minimum(tr[T, h, L][1], W + 1)
            if tr[T, h, L][0] != W or len(ref) != 4096:
                raise SystemExit("another window or reference")
            S = dd.curve(ref, W)

            def loss(t, S=S):
                g = dd.eval_grid(W)
                return float(dd.loss(np.interp(np.arange(W), g, dd.curve(t, W)[g]), S))
            for j in J:
                f = Path(a.models) / f"{kind}_rollout" / search.name(j) / f"tau_T{T}_h{h}_L{L}.npz"
                files[str(f.relative_to(a.models))] = search.sha(f)
            every = np.concatenate(tau)
            ratio = [late(np.concatenate([rng.choice(t, len(t)) for t in tau]), W, L * L) / late(rng.choice(ref, len(ref)), W, L * L) for _ in range(BOOT)]
            out[kind].append(dict(T=T, h=h, L=L, fitted=L <= 32, loss=loss(every), loss_by_seed=[loss(t) for t in tau], floor=float(np.mean([
                loss(rng.choice(ref, len(every)), dd.curve(rng.choice(ref, len(ref)), W)) for _ in range(100)])), median=float(np.median(every)), median_true=float(np.median(ref)),
                mean_ratio=float(np.minimum(every, W).mean() / np.minimum(ref, W).mean()), late=late(every, W, L * L), late_true=late(ref, W, L * L),
                late_ratio=late(every, W, L * L) / late(ref, W, L * L), late_ratio95=np.percentile(ratio, [2.5, 97.5]).tolist(),
                late_ratio_by_seed=[late(t, W, L * L) / late(ref, W, L * L) for t in tau]))
    runstore.put_json(Path(a.out), dict(cells=out, provenance=prov, tau_sha256=files, sha256=dict(script=search.sha(__file__), search=search.sha(search.__file__),
                                        d6_design=search.sha(dd.__file__), plan=search.sha(a.plan))))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("fields")
    for k in ("pack", "run", "out"):
        p.add_argument(k)
    p.add_argument("--n", type=int, default=2048)
    p = sub.add_parser("curves")
    for k in ("plan", "models", "out"):
        p.add_argument(k)
    a = ap.parse_args()
    if Path(a.out).exists() or not Path(a.out).resolve().parent.is_dir():
        raise SystemExit(f"{a.out}: a new file in an existing folder expected")
    return dict(fields=fields, curves=curves)[a.what](a)


if __name__ == "__main__":
    sys.exit(main())
