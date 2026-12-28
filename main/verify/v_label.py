"""Labels: gpu_kernel.label_down against label_down_reference below on synthetic fields: all up, all down, checkerboards,
horizontal and vertical wrapping strips, a diagonal staircase that winds, spirals, random densities 0-0.7, planted
Eden clusters; sizes L = 4, 6, 8, 16, 24, 64, 128, 256; row counts 1, 3, 64, 512. largest_down (sizes and kept counts)
is compared too. No registry writes.

Run: CUDA_VISIBLE_DEVICES=GPU-... python main/verify/v_label.py OUTDIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402


def eden(L, size, rng):
    """Sites of a connected down cluster of the given size grown from a random seed (Eden growth on the torus)."""
    seed = int(rng.integers(L * L))
    cl, front = {seed}, [seed]
    while len(cl) < size:
        u = front[int(rng.integers(len(front)))]
        x, y = u % L, u // L
        dx, dy = ((1, 0), (-1, 0), (0, 1), (0, -1))[int(rng.integers(4))]
        v = (y + dy) % L * L + (x + dx) % L
        if v not in cl:
            cl.add(v)
            front.append(v)
    return np.fromiter(cl, dtype=np.int64)


def label_down_reference(s, L):
    """Plain iterative labelling of the down sites (reference): minimum label of the neighbours, then one jump."""
    import torch
    R, N = s.shape
    down = s < 0
    inf = torch.full_like(s, N, dtype=torch.int32)
    lab = torch.where(down, torch.arange(N, device=s.device, dtype=torch.int32).expand(R, N), inf)
    while True:
        g = lab.view(R, L, L)
        m = torch.minimum(torch.minimum(torch.roll(g, 1, 1), torch.roll(g, -1, 1)),
                          torch.minimum(torch.roll(g, 1, 2), torch.roll(g, -1, 2))).reshape(R, N)
        new = torch.where(down, torch.minimum(lab, m), inf)
        jumped = torch.gather(new, 1, new.clamp(max=N - 1).long())
        new = torch.where(down, torch.minimum(new, jumped), inf)
        if torch.equal(new, lab):
            return lab
        lab = new


def patterns(L, R, rng):
    """Named synthetic fields [R, L*L] int8 (+1 up, -1 down)."""
    N = L * L
    y, x = np.divmod(np.arange(N), L)
    out = {}
    out["all_up"] = np.ones((R, N), np.int8)
    out["all_down"] = -np.ones((R, N), np.int8)
    out["checker"] = np.broadcast_to(np.where((x + y) % 2 == 0, -1, 1).astype(np.int8), (R, N)).copy()
    out["strip_h"] = np.broadcast_to(np.where(y == L // 2, -1, 1).astype(np.int8), (R, N)).copy()
    out["strip_v"] = np.broadcast_to(np.where(x == L // 3, -1, 1).astype(np.int8), (R, N)).copy()
    stair = ((x == y) | (x == (y + 1) % L))                      # winds diagonally around the torus
    out["staircase"] = np.broadcast_to(np.where(stair, -1, 1).astype(np.int8), (R, N)).copy()
    if L >= 8:                                                   # a long path: concentric square rings joined once
        sp = np.ones((L, L), np.int8)
        for k in range(0, L // 2, 2):
            sp[k, k:L - k] = sp[L - 1 - k, k:L - k] = sp[k:L - k, k] = sp[k:L - k, L - 1 - k] = -1
            if k + 2 < L // 2:
                sp[k + 1, k + 2] = -1
                sp[k + 1, k] = 1 if k > 0 else sp[k + 1, k]
        out["rings"] = np.broadcast_to(sp.reshape(-1), (R, N)).copy()
    for p in (0.05, 0.3, 0.55, 0.7):
        out[f"random_{p}"] = np.where(rng.random((R, N)) < p, -1, 1).astype(np.int8)
    if L >= 16:
        f = np.where(rng.random((R, N)) < 0.05, -1, 1).astype(np.int8)
        for i in range(R):
            f[i, eden(L, min(N // 4, 256), rng)] = -1
        out["eden"] = f
    mixed = np.where(rng.random((R, N)) < rng.random((R, 1)) * 0.7, -1, 1).astype(np.int8)
    out["mixed_rows"] = mixed                                    # rows of different densities in one batch
    return out


def label_checks(rng):
    import torch
    import gpu_kernel as gk
    dev = torch.device("cuda")
    rows, ok, n = [], True, 0
    for L in (4, 6, 8, 16, 24, 64, 128, 256):
        for R in (1, 3, 64, 512):
            if L == 256 and R > 64:
                continue
            for name, f in patterns(L, R, rng).items():
                s = torch.from_numpy(f).to(dev)
                a, b = label_down_reference(s, L), gk.label_down(s, L)
                same = bool(torch.equal(a, b)) and b.dtype == torch.int32 and b.shape == a.shape
                ok &= same
                n += 1
                if not same:
                    rows.append(dict(L=L, R=R, pattern=name, same=False,
                                     differing_sites=int((a != b).sum().item())))
    return ok, rows, n


def largest_checks(rng):
    import torch
    import gpu_kernel as gk
    dev = torch.device("cuda")
    ok, n = True, 0
    for L, chunk in ((24, 2**24), (64, 2**24), (128, 2**24), (64, 5 * 64 * 64 + 7)):   # last: several chunks
        for name, f in patterns(L, 64, rng).items():
            s = torch.from_numpy(f).to(dev)
            best, kept = gk.largest_down(s, L, keep_from=8, chunk_sites=chunk)
            ok &= best.dtype == np.int64 and all(v.dtype == np.int64 for v in kept.values())
            lab = label_down_reference(s, L).long().cpu().numpy()
            for i in range(f.shape[0]):
                cnt = np.bincount(lab[i], minlength=L * L + 1)[:L * L]
                ok &= int(cnt.max()) == int(best[i])
                if best[i] >= 8:
                    ok &= i in kept and np.array_equal(kept[i], cnt)
                else:
                    ok &= i not in kept
                n += 1
    return bool(ok), n


def main(outdir):
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261211)
    lab_ok, lab_bad, lab_n = label_checks(rng)
    big_ok, big_n = largest_checks(rng)
    res = dict(host=lib.host_info(), gpu=lib.gpu_identity(), labels_same=lab_ok, label_cases=lab_n,
               label_mismatches=lab_bad, largest_same=big_ok, largest_rows=big_n)
    res["ok"] = bool(lab_ok and big_ok)
    res["stamp"] = lib.verify_stamp(__file__)
    lib.publish(od / "v_label.json", lib.encode(res), overwrite=True)
    print(json.dumps({k: res[k] for k in ("labels_same", "largest_same", "ok")}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
