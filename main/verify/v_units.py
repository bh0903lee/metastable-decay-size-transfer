"""(a) block counts and bond sensors against naive loops (L=6, 10); (b) C++ largest-cluster / winding search against a
Python reference; (c) bitwise replication of one GPU sweep with an independent numpy Philox4x32-10 (counter layout as
documented); (d) first detection on the GPU natural path against an independent reference. Run: CUDA_VISIBLE_DEVICES=GPU-... python main/verify/v_units.py OUTDIR"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_kernel  # noqa: E402
import lib  # noqa: E402
import plan  # noqa: E402
import runner  # noqa: E402

M32 = np.uint64(0xFFFFFFFF)


def philox(key, c0, c1, c2, c3, rounds=10):
    """Philox4x32 with uint64 arrays holding 32-bit lanes; key = 64-bit int (k0 low, k1 high)."""
    c = [np.asarray(x, dtype=np.uint64) & M32 for x in (c0, c1, c2, c3)]
    k0, k1 = np.uint64(key & 0xFFFFFFFF), np.uint64((key >> 32) & 0xFFFFFFFF)
    A, B = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    for _ in range(rounds):
        p0, p2 = A * c[0], B * c[2]
        c = [((p2 >> np.uint64(32)) ^ c[1] ^ k0) & M32, p2 & M32, ((p0 >> np.uint64(32)) ^ c[3] ^ k1) & M32, p0 & M32]
        k0, k1 = (k0 + np.uint64(0x9E3779B9)) & M32, (k1 + np.uint64(0xBB67AE85)) & M32
    return c


def uniform(x):
    i = x.astype(np.uint32).view(np.int32)
    i = np.where(i < 0, -(i.astype(np.int64)) - 1, i).astype(np.int32)
    return i.astype(np.float32) * np.float32(4.6566127342e-10)


def naive_blocks(s, L):
    out = np.zeros((L // 2, L // 2), int)
    sens = np.zeros((2, L // 2, L // 2), int)
    for y in range(L):
        for x in range(L):
            out[y // 2, x // 2] += s[y, x] < 0
            sens[0, y // 2, x // 2] += s[y, x] * s[y, (x + 1) % L]
            sens[1, y // 2, x // 2] += s[y, x] * s[(y + 1) % L, x]
    return out, sens


def ref_largest(s, L, R, outside=False):
    """Largest negative component (R>=0: those touching the central disk region, or with outside=True those not
    touching it) and whether it winds (lift to Z^2)."""
    seen = -np.ones((L, L), int)
    best, wrap = 0, False
    comp = 0
    for y0 in range(L):
        for x0 in range(L):
            if s[y0, x0] > 0 or seen[y0, x0] >= 0:
                continue
            lift = {(y0, x0): (y0, x0)}
            stack, members, w = [(y0, x0)], [], False
            seen[y0, x0] = comp
            while stack:
                y, x = stack.pop()
                members.append((y, x))
                ly, lx = lift[(y, x)]
                for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    v = ((y + dy) % L, (x + dx) % L)
                    if s[v] > 0:
                        continue
                    if seen[v] < 0:
                        seen[v] = comp
                        lift[v] = (ly + dy, lx + dx)
                        stack.append(v)
                    elif lift[v] != (ly + dy, lx + dx):
                        w = True
            comp += 1
            if R >= 0 and any((x - L // 2) ** 2 + (y - L // 2) ** 2 <= R * R for y, x in members) == outside:
                continue
            n = len(members)
            if n > best:
                best, wrap = n, w
            elif n == best:
                wrap |= w
    return best, wrap


def ref_components(s, L, R):
    """Every negative component as (size, winds, touches the central disk region, set of its sites)."""
    seen = np.zeros((L, L), bool)
    out = []
    for y0 in range(L):
        for x0 in range(L):
            if s[y0, x0] > 0 or seen[y0, x0]:
                continue
            lift = {(y0, x0): (y0, x0)}
            stack, members, w = [(y0, x0)], set(), False
            seen[y0, x0] = True
            while stack:
                y, x = stack.pop()
                members.add((y, x))
                ly, lx = lift[(y, x)]
                for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    v = ((y + dy) % L, (x + dx) % L)
                    if s[v] > 0:
                        continue
                    if not seen[v]:
                        seen[v] = True
                        lift[v] = (ly + dy, lx + dx)
                        stack.append(v)
                    elif lift[v] != (ly + dy, lx + dx):
                        w = True
            touches = any((x - L // 2) ** 2 + (y - L // 2) ** 2 <= R * R for y, x in members) if R >= 0 else False
            out.append((len(members), w, touches, members))
    return out


def main(outdir):
    od = Path(outdir)
    od.mkdir(parents=True, exist_ok=True)
    res, ok = {}, True
    rng = np.random.default_rng(lib.stream_seed("v_units"))
    # (a) blocks and sensors
    bad = 0
    for L in (6, 10):
        for _ in range(50):
            s = np.where(rng.random((L, L)) < rng.random(), -1, 1).astype(np.int8)
            t = torch.from_numpy(s.reshape(1, -1))
            b = gpu_kernel.block_counts(t, L)[0].numpy()
            se = gpu_kernel.bond_sensor(t, L)[0].numpy()
            nb, ns = naive_blocks(s, L)
            bad += int(not (np.array_equal(b, nb) and np.array_equal(se, ns)))
    res["blocks_sensors_mismatches"] = bad
    ok &= bad == 0
    # (b) cluster search
    exe, _ = runner.binary()
    mism, wraps, cases = 0, 0, 0
    for L, R in ((8, -1), (12, -1), (24, -1), (12, 3), (24, 5)):
        cfgs = []
        for _ in range(300):
            q = rng.uniform(0.2, 0.7)
            s = np.where(rng.random((L, L)) < q, -1, 1).astype(np.int8)
            cfgs.append(s)
        s = np.ones((L, L), np.int8)
        s[L // 2, :] = -1          # a horizontal stripe through the centre winds
        cfgs.append(s)
        raw = subprocess.run([str(exe), "cluster_test", str(L), str(R), str(len(cfgs))],
                             input=b"".join(c.tobytes() for c in cfgs), capture_output=True, check=True).stdout
        got = np.frombuffer(raw, np.int32).reshape(-1, 4)
        for c, (sz, w, outs, allc) in zip(cfgs, got):
            rs, rw = ref_largest(c, L, R)
            ro = ref_largest(c, L, R, outside=True)[0] if R >= 0 else -1
            mism += int(rs != sz or rw != bool(w) or ro != outs or ref_largest(c, L, -1)[0] != allc)
            wraps += int(rw)
            cases += 1
    res["cluster"] = dict(cases=cases, mismatches=mism, winding_cases=wraps)
    ok &= mism == 0 and wraps > 10
    # (b2) disk record invariants (disk and control arms, confirm window), record layout: the three growth definitions
    SENT = 2**31 - 1
    inv = []
    for T, h, L, r, ctrl, W, gm in ((2.0, -0.14, 24, 2, False, 400, 1), (2.0, -0.14, 24, 2, True, 400, 1),
                                    (1.8, -0.24, 32, 3, False, 60, 1), (2.0, -0.36, 32, 2, True, 30, 1),
                                    (1.8, -0.14, 24, 4, False, 3, 1),
                                    (2.0, -0.14, 24, 2, False, 400, 2), (2.0, -0.14, 24, 2, True, 400, 2),
                                    (1.8, -0.24, 32, 3, False, 60, 2)):
        sp = dict(exp="A", kind="disk", role="verify", T=T, h=h, L=L, r=r, control=ctrl, confirm=7, block=0, j0=0,
                  j1=400, window=W, tag="units_disk" if gm == 1 else "units_disk_g2", grow_mult=gm)
        a = lib.load_all(runner.execute(sp, od / "disk", None)[0])[0]
        big = gm * 2 * round(np.pi * r * r)        # growth threshold grow_mult x 2 round(pi r^2)
        dec = a["side"] != 0
        checks = dict(
            side_values=bool(np.isin(a["side"], (-1, 0, 1)).all()),
            exit_iff_decided=bool(np.array_equal(dec, a["exit_sweep"] > 0) and np.all(a["exit_sweep"][dec] <= W)
                                  and np.all(a["exit_sweep"][~dec] == -1)),
            control_never_shrinks=(not ctrl) or bool(np.all(a["side"] != -1)),
            thresholds=bool(np.all(a["size_exit"][a["side"] == 1] >= big) and np.all(a["size_exit"][a["side"] == -1] <= 3)),
            confirm_order=bool(np.all((a["confirm_min"][dec] <= a["confirm_end"][dec])
                                      & (a["confirm_end"][dec] <= a["confirm_max"][dec]))
                               and np.all(a["confirm_max"][dec] < SENT)),
            undecided_sentinel=bool(np.all(a["confirm_min"][~dec] == SENT) and np.all(a["confirm_max"][~dec] == SENT)
                                    and np.all(a["confirm_end"][~dec] == SENT)),
            aligned_prep=bool(np.all(a["prep_M"] == L * L)),
            occupancy_range=bool(np.all(a["occupancy_exit"][dec] >= 0)
                                 and np.all(a["occupancy_exit"] <= len(
                                     [1 for y in range(L) for x in range(L)
                                      if (x - L // 2) ** 2 + (y - L // 2) ** 2 <= r * r]))
                                 and np.all((a["occ_confirm_min"][dec] <= a["occ_confirm_end"][dec])
                                            & (a["occ_confirm_end"][dec] <= a["occ_confirm_max"][dec]))
                                 and np.all(a["occ_confirm_min"][~dec] == SENT)),
            lineage_control_sentinel=(not ctrl) or bool(np.all(a["lineage_exit"] == SENT)
                                                        and np.all(a["lineage_dead"] == SENT)),
            lineage_order=ctrl or bool(np.all((a["lin_confirm_min"][dec] <= a["lin_confirm_end"][dec])
                                              & (a["lin_confirm_end"][dec] <= a["lin_confirm_max"][dec]))
                                       and np.all(a["lin_confirm_min"][~dec] == SENT)),
            # a dead lineage stays dead: zero size at the exit or in the confirm window
            lineage_dead_is_zero=ctrl or bool(np.all(a["lineage_exit"][(a["lineage_dead"] > 0)
                                                                      & (a["lineage_dead"]
                                                                         <= np.maximum(a["exit_sweep"], 0))] == 0)),
            magnetisation_range=bool(np.all(np.abs(a["M_exit"]) <= L * L)),
            # each definition's own arrival: unseen (-1), or a sweep no later than the last one observed
            grow_sweep_range=bool(np.all((a["occ_grow_sweep"] == -1)
                                         | ((a["occ_grow_sweep"] >= 1)
                                            & (a["occ_grow_sweep"] <= np.where(dec, a["exit_sweep"] + sp["confirm"], W))))
                                  and ((not ctrl) or bool(np.all(a["lin_grow_sweep"] == SENT)))
                                  and (ctrl or bool(np.all((a["lin_grow_sweep"] == -1)
                                                           | ((a["lin_grow_sweep"] >= 1)
                                                              & (a["lin_grow_sweep"]
                                                                 <= np.where(dec, a["exit_sweep"] + sp["confirm"], W))))))))
        inv.append(dict(T=T, h=h, L=L, r=r, control=ctrl, W=W, grow_mult=gm, decided=int(dec.sum()), grow=int((a["side"] == 1).sum()),
                        checks=checks))
        ok &= all(checks.values())
    res["disk_invariants"] = inv
    # (b3) disk decision logic against an independent replay: the kernel's trace mode emits every configuration
    # (planting, each sweep, confirm sweeps); Python recomputes all 20 record fields from them, including the three
    # planted disk) and the public 2x2 block field
    rep = []
    for T, h, L, r, ctrl, W, n_eq, gm in ((2.0, -0.14, 16, 2, False, 60, 0, 1), (2.0, -0.14, 16, 2, True, 60, 0, 1),
                                          (1.8, -0.24, 16, 2, False, 8, 0, 1), (1.8, -0.14, 24, 3, False, 6, 0, 1),
                                          (2.0, -0.24, 16, 3, False, 40, 20, 1),
                                          (2.0, -0.14, 16, 2, False, 60, 0, 2), (2.0, -0.14, 16, 2, True, 60, 0, 2),
                                          (2.0, -0.24, 16, 3, False, 40, 20, 2)):
        conf, n_par = 5, 60
        key = lib.stream_seed("units_disk_trace", T, h, L, r, ctrl, *(() if gm == 1 else (gm,)))
        bt = [t for t in (1, 3, W // 2, W) if 1 <= t <= W]
        bt = sorted(set(bt))
        args = [str(exe), "ab_disk_trace", str(L), repr(T), repr(h), str(n_eq), str(r), str(W), str(key), "0",
                str(n_par), str(int(ctrl)), str(conf), ",".join(map(str, bt)), "0", str(plan.RING_WIDTH), str(gm)]
        raw = subprocess.run(args, capture_output=True, check=True).stdout
        plain = subprocess.run([args[0], "ab_disk", *args[2:]], capture_output=True, check=True).stdout
        N, SENT, big = L * L, 2**31 - 1, gm * 2 * round(np.pi * r * r)
        L2, nbt = L // 2, len(bt)
        region = np.array([[(x - L // 2) ** 2 + (y - L // 2) ** 2 <= r * r for x in range(L)] for y in range(L)])
        REC = 4 * (1 + len(plan.DISK_FIELDS))
        off, bad, plain_off, n_dec, n_und, n_dead = 0, 0, 0, 0, 0, 0
        n_og, n_lg = 0, 0

        def view(c):
            """(largest component touching the region, winding, largest background, occupancy, components)"""
            comps = ref_components(c, L, r)
            sz = max([k[0] for k in comps if k[2]], default=0)
            wr = any(k[1] for k in comps if k[2] and k[0] == sz)
            bg = max([k[0] for k in comps if not k[2]], default=0)
            return sz, wr, bg, int((c[region] < 0).sum()), comps

        for _ in range(n_par):
            rec = np.frombuffer(raw[off:off + REC], np.int32)
            ns = int(np.frombuffer(raw[off + REC:off + REC + 4], np.int32)[0])
            cfg = np.frombuffer(raw[off + REC + 4:off + REC + 4 + ns * N], np.int8).reshape(ns, L, L)
            blk = np.frombuffer(raw[off + REC + 4 + ns * N:off + REC + 4 + ns * N + nbt * L2 * L2],
                                np.uint8).reshape(nbt, L2, L2)
            off += REC + 4 + ns * N + nbt * L2 * L2
            bad += int(not np.array_equal(rec, np.frombuffer(plain[plain_off:plain_off + REC], np.int32)))
            plain_off += REC + nbt * L2 * L2
            (prep_m, side, ex, wr, m_x, bg_x, sz_x, cmin, cmax, cend, occ_x, omin, omax, oend,
             lin_x, lmin, lmax, lend, dead, occ_grow, lin_grow) = (int(v) for v in rec)
            if n_eq == 0:
                want0 = np.where(region & (not ctrl), -1, 1)
                bad += int(not np.array_equal(cfg[0], want0) or prep_m != N)
            elif not ctrl:
                bad += int(not np.all(cfg[0][region] == -1))
            tracked = None if ctrl else {(y, x) for y in range(L) for x in range(L) if region[y, x]}
            want_dead, dec_t, last = -1, None, None
            want_og, want_lg = -1, -1               # each definition's own first arrival at the growth threshold

            def follow(comps):
                """the component holding most of the tracked set; marks the lineage dead when nothing overlaps"""
                nonlocal tracked, want_dead
                if ctrl:
                    return SENT
                if not tracked:
                    return 0
                best, bo = None, 0
                for k in comps:
                    o = len(k[3] & tracked)
                    if o > bo or (o == bo and o > 0 and k[0] > best[0]):
                        bo, best = o, k
                if bo == 0:
                    tracked = set()
                    return 0
                tracked = best[3]
                return best[0]

            for t in range(1, min(ns, W + 1)):
                sz, w, bg, occ, comps = view(cfg[t])
                alive = bool(tracked)
                lin = follow(comps)
                if alive and not tracked and want_dead < 0:
                    want_dead = t
                if occ >= big and want_og < 0:
                    want_og = t
                if not ctrl and lin >= big and want_lg < 0:
                    want_lg = t
                last = (sz, w, bg, occ, lin)
                if (sz <= 3 and not ctrl) or sz >= big:
                    dec_t = t
                    break
            sz, w, bg, occ, lin = last
            if dec_t is None:
                n_und += 1
                bad += int(ns != W + 1 or side != 0 or ex != -1 or m_x != int(cfg[W].sum()) or bg_x != bg
                           or sz_x != sz or occ_x != occ or lin_x != lin
                           or (cmin, cmax, cend) != (SENT, SENT, SENT)
                           or (omin, omax, oend) != (SENT, SENT, SENT)
                           or (lmin, lmax, lend) != (SENT, SENT, SENT))
            else:
                n_dec += 1
                bad += int(ns != dec_t + conf + 1 or side != (-1 if sz <= 3 else 1) or ex != dec_t or wr != int(w)
                           or m_x != int(cfg[dec_t].sum()) or bg_x != bg or sz_x != sz or occ_x != occ
                           or lin_x != lin)
                cv = []
                for k in range(1, conf + 1):
                    s2, w2, b2, o2, comps2 = view(cfg[dec_t + k])
                    alive = bool(tracked)
                    l2 = follow(comps2)
                    if alive and not tracked and want_dead < 0:
                        want_dead = dec_t + k
                    if o2 >= big and want_og < 0:
                        want_og = dec_t + k
                    if not ctrl and l2 >= big and want_lg < 0:
                        want_lg = dec_t + k
                    cv.append((s2, o2, l2))
                bad += int((cmin, cmax, cend) != (min(x[0] for x in cv), max(x[0] for x in cv), cv[-1][0])
                           or (omin, omax, oend) != (min(x[1] for x in cv), max(x[1] for x in cv), cv[-1][1]))
                if not ctrl:
                    bad += int((lmin, lmax, lend) != (min(x[2] for x in cv), max(x[2] for x in cv), cv[-1][2]))
                else:
                    bad += int((lmin, lmax, lend) != (SENT, SENT, SENT))
            bad += int(dead != (want_dead if not ctrl else SENT))
            bad += int(occ_grow != want_og or lin_grow != (want_lg if not ctrl else SENT))
            n_og += int(occ_grow >= 1)
            n_lg += int(not ctrl and lin_grow >= 1)
            n_dead += int(0 <= dead < SENT and not ctrl)     # only the planted arm has a lineage to lose
            for k, t in enumerate(bt):                 # the public block field: recorded while undecided only
                if dec_t is not None and t >= dec_t:
                    want = np.full((L2, L2), 255, np.uint8)
                else:
                    want = (cfg[t].reshape(L2, 2, L2, 2) < 0).sum(axis=(1, 3)).astype(np.uint8)
                bad += int(not np.array_equal(blk[k], want))
        bad += int(off != len(raw))
        rep.append(dict(T=T, h=h, L=L, r=r, control=ctrl, W=W, grow_mult=gm, n_eq=n_eq, block_times=bt, decided=n_dec,
                        undecided=n_und, lineage_dead=n_dead, occ_grow_seen=n_og, lin_grow_seen=n_lg,
                        mismatches=bad))
        ok &= bad == 0
    res["disk_replay"] = rep
    # The series run does not stop at the
    # decision; Python recomputes the 20 record fields over the whole run, the 7 series fields at every series_stride-th
    # sweep (touch, touch wrap, occupancy, outer ring occupancy, lineage, background, M) and the block field, and the
    # decision fields up to the lineage must equal those of the decision run (series_stride 0) of the same parents.
    srep = []
    for T, h, L, r, ctrl, W, n_eq, SS, gm in ((2.0, -0.14, 16, 2, False, 60, 0, 5, 1), (2.0, -0.14, 16, 2, True, 60, 0, 5, 1),
                                              (1.8, -0.24, 16, 2, False, 12, 0, 1, 1), (1.8, -0.14, 24, 3, False, 9, 0, 4, 1),
                                              (2.0, -0.24, 16, 3, False, 40, 20, 8, 1),
                                              (2.0, -0.14, 16, 2, False, 60, 0, 5, 2), (2.0, -0.24, 16, 3, False, 40, 20, 8, 2)):
        conf, n_par = 5, 40
        key = lib.stream_seed("units_disk_series", T, h, L, r, ctrl, SS, *(() if gm == 1 else (gm,)))
        RW = plan.RING_WIDTH
        bt = sorted({t for t in (1, 3, W // 2, W) if 1 <= t <= W})
        tail = [str(L), repr(T), repr(h), str(n_eq), str(r), str(W), str(key), "0", str(n_par), str(int(ctrl)),
                str(conf), ",".join(map(str, bt))]
        raw = subprocess.run([str(exe), "ab_disk_trace", *tail, str(SS), str(RW), str(gm)], capture_output=True,
                             check=True).stdout
        plain = subprocess.run([str(exe), "ab_disk", *tail, str(SS), str(RW), str(gm)], capture_output=True,
                               check=True).stdout
        dec0 = subprocess.run([str(exe), "ab_disk", *tail, "0", str(RW), str(gm)], capture_output=True, check=True).stdout
        N, SENT, big, NSER = L * L, 2**31 - 1, gm * 2 * round(np.pi * r * r), W // SS
        L2, nbt = L // 2, len(bt)
        dist2 = np.array([[(x - L // 2) ** 2 + (y - L // 2) ** 2 for x in range(L)] for y in range(L)])
        region, ring = dist2 <= r * r, (dist2 > r * r) & (dist2 <= (r + RW) ** 2)
        REC, SER, BLK = 4 * (1 + len(plan.DISK_FIELDS)), 4 * 7 * NSER, nbt * L2 * L2
        off = poff = doff = bad = n_dec = n_und = n_after = 0
        for _ in range(n_par):
            rec = np.frombuffer(raw[off:off + REC], np.int32)
            ser = np.frombuffer(raw[off + REC:off + REC + SER], np.int32).reshape(NSER, 7)
            ns = int(np.frombuffer(raw[off + REC + SER:off + REC + SER + 4], np.int32)[0])
            o2 = off + REC + SER + 4
            cfg = np.frombuffer(raw[o2:o2 + ns * N], np.int8).reshape(ns, L, L)
            blk = np.frombuffer(raw[o2 + ns * N:o2 + ns * N + BLK], np.uint8).reshape(nbt, L2, L2)
            off = o2 + ns * N + BLK
            # the plain series run gives the same bytes as the trace run without the configurations
            bad += int(plain[poff:poff + REC + SER + BLK] != raw[off - (REC + SER + 4 + ns * N + BLK):][:REC + SER]
                       + blk.tobytes())
            poff += REC + SER + BLK
            r0 = np.frombuffer(dec0[doff:doff + REC], np.int32)
            doff += REC + BLK
            bad += int(not np.array_equal(rec[:18], r0[:18]))      # prep_M and the 17 decision fields
            tracked = None if ctrl else set(map(tuple, np.argwhere(region)))
            views, dead = [None], -1
            for t in range(1, ns):
                comps = ref_components(cfg[t], L, r)
                sz = max([k[0] for k in comps if k[2]], default=0)
                wr = any(k[1] for k in comps if k[2] and k[0] == sz)
                bg = max([k[0] for k in comps if not k[2]], default=0)
                if ctrl:
                    lin = SENT
                elif not tracked:
                    lin = 0
                else:
                    best, bo = None, 0
                    for k in comps:
                        o = len(k[3] & tracked)
                        if o > bo or (o == bo and o > 0 and k[0] > best[0]):
                            bo, best = o, k
                    tracked = best[3] if bo else set()
                    lin = best[0] if bo else 0
                    if not tracked and dead < 0:
                        dead = t
                views.append((sz, wr, int((cfg[t][region] < 0).sum()), int((cfg[t][ring] < 0).sum()), lin, bg,
                              int(cfg[t].sum())))
            dec_t = next((t for t in range(1, min(ns, W + 1))
                          if (views[t][0] <= 3 and not ctrl) or views[t][0] >= big), None)
            want_ns = (max(W, dec_t + conf) if dec_t else W) + 1
            first = lambda f: next((t for t in range(1, ns) if f(views[t])), -1)
            og, lg = first(lambda v: v[2] >= big), (SENT if ctrl else first(lambda v: v[4] >= big))
            bad += int(ns != want_ns or rec[18] != (SENT if ctrl else dead) or rec[19] != og or rec[20] != lg)
            n_after += int(dec_t is not None and dec_t + conf < W)
            if dec_t is None:
                n_und += 1
            else:
                n_dec += 1
                v = views[dec_t]
                cv = views[dec_t + 1:dec_t + conf + 1]
                want = [-1 if v[0] <= 3 else 1, dec_t, int(v[1]), v[6], v[5], v[0],
                        min(x[0] for x in cv), max(x[0] for x in cv), cv[-1][0], v[2],
                        min(x[2] for x in cv), max(x[2] for x in cv), cv[-1][2], v[4]]
                want += [SENT] * 3 if ctrl else [min(x[4] for x in cv), max(x[4] for x in cv), cv[-1][4]]
                bad += int(list(rec[1:18]) != want)
            for k in range(NSER):                     # series rows at sweeps SS, 2 SS, ..., all of them before W
                v = views[(k + 1) * SS]
                bad += int(list(ser[k]) != [v[0], int(v[1]), v[2], v[3], v[4], v[5], v[6]])
            for k, t in enumerate(bt):
                want_b = (np.full((L2, L2), 255, np.uint8) if dec_t is not None and t >= dec_t else
                          (cfg[t].reshape(L2, 2, L2, 2) < 0).sum(axis=(1, 3)).astype(np.uint8))
                bad += int(not np.array_equal(blk[k], want_b))
        bad += int(off != len(raw) or poff != len(plain) or doff != len(dec0))
        bad += int(plan.ring_cells(dict(kind="disk", L=L, r=r, series_stride=SS, ring_width=RW)) != int(ring.sum()))
        srep.append(dict(T=T, h=h, L=L, r=r, control=ctrl, W=W, grow_mult=gm, n_eq=n_eq, series_stride=SS, decided=n_dec,
                         undecided=n_und, decided_before_window_end=n_after, mismatches=bad))
        ok &= bad == 0
    res["disk_series_replay"] = srep
    ok &= sum(x["decided_before_window_end"] for x in srep) > 0 and sum(x["undecided"] for x in srep) > 0
    ok &= (sum(x["decided"] for x in rep) > 0 and sum(x["undecided"] for x in rep) > 0
           and sum(x["lineage_dead"] for x in rep) > 0)
    reach = {}
    for r_ in range(1, 129):
        cells = len([1 for y in range(-r_, r_ + 1) for x in range(-r_, r_ + 1) if x * x + y * y <= r_ * r_])
        reach[r_] = cells / (2 * round(np.pi * r_ * r_))
    res["grow_sweep_coverage"] = dict(lineage_seen=sum(x["lin_grow_seen"] for x in rep),
                                      occupancy_seen=sum(x["occ_grow_seen"] for x in rep),
                                      occupancy_max_ratio=round(max(reach.values()), 4),
                                      occupancy_reachable_r=[r_ for r_, v in reach.items() if v >= 1.0])
    ok &= (res["grow_sweep_coverage"]["lineage_seen"] > 0
           and res["grow_sweep_coverage"]["occupancy_seen"] == 0
           and res["grow_sweep_coverage"]["occupancy_max_ratio"] < 1.0
           and res["grow_sweep_coverage"]["occupancy_reachable_r"] == [])
    ok &= any(x["decided"] < 400 for x in inv) and any(x["grow"] > 0 for x in inv)
    # (b4) the public block field of the slab and reference arms against a quantity measured by another code path:
    # the magnetisation. Every site belongs to exactly one block, so M(t) = N - 2 * (sum of the block counts at t).
    # On the reference arm there is no M series, so the identity is checked as the alive condition M > 0.
    bl = []
    for kind, T, h, L, W in (("slab", 2.0, -0.14, 24, 12), ("slab", 1.8, -0.24, 16, 6), ("ab_ref", 2.0, -0.14, 16, 20)):
        bt = [1, 2, W // 2, W]
        bt = sorted(set(t for t in bt if 1 <= t <= W))
        sp = dict(exp="A", kind=kind, role="verify", T=T, h=h, L=L, block=0, j0=0, j1=64, window=W,
                  block_times=bt, tag="units_blocks")
        a_ = lib.load_all(runner.execute(sp, od / "blocks", None)[0])[0]
        b_ = a_["blocks"].astype(np.int64)
        got = b_.sum(axis=(2, 3))
        recorded = (a_["blocks"] != 255).any(axis=(2, 3))
        if kind == "slab":
            want = (L * L - np.array([a_["M"][:, t] for t in bt]).T) // 2
            bad = int((got[recorded] != want[recorded]).sum())
            parity = int((((L * L - np.array([a_["M"][:, t] for t in bt]).T) % 2) != 0).sum())
        else:
            bad = int((got[recorded] * 2 >= L * L).sum())      # a recorded parent has M > 0, i.e. down spins < N/2
            parity = 0
        bl.append(dict(kind=kind, T=T, h=h, L=L, window=W, block_times=bt, records=int(recorded.sum()),
                       mismatches=bad, odd_counts=parity))
        ok &= bad == 0 and parity == 0 and int(recorded.sum()) > 0
    res["block_field_vs_magnetisation"] = bl
    # (c) bitwise GPU sweep
    dev = torch.device("cuda")
    rows = []
    for L, T, h, phase, t, jb in ((8, 1.8, -0.24, 0, 7, (5, 0)), (6, 2.0, 0.14, 1, 3, (2047, 3)),
                                 (24, 1.6, -0.36, 0, 70001, (11, 2**20)), (256, 1.9, -0.05, 1, 2**31 - 5, (2047, 2**21 - 1))):
        R = 32
        s0 = np.where(rng.random((R, L * L)) < 0.3, -1, 1).astype(np.int8)
        jj = np.arange(R, dtype=np.int64) * 61 % 2048
        jj[0] = jb[0]
        bb = np.full(R, jb[1], np.int64)
        seed = lib.stream_seed("v_units", L, t)
        sg = torch.from_numpy(s0.copy()).to(dev)
        gpu_kernel.sweep(sg, torch.from_numpy(jj.astype(np.int32)).to(dev), torch.from_numpy(bb.astype(np.int32)).to(dev),
                         L, T, h, seed, phase, t)
        got = sg.cpu().numpy()
        ref = s0.copy().reshape(R, L, L)
        near = 0
        for colour in (0, 1):
            ys, xs = np.nonzero((np.add.outer(np.arange(L), np.arange(L)) % 2) == colour)
            site = (ys * L + xs).astype(np.uint64)
            c0 = site[None, :] | np.uint64(colour << 16) | np.uint64(phase << 17)
            c1 = (jj.astype(np.uint64) | (bb.astype(np.uint64) << np.uint64(11)))[:, None] + 0 * c0
            r0 = philox(seed, c0 + 0 * c1, c1, np.full_like(c1, t), np.zeros_like(c1))[0]
            u = uniform(r0)
            nb = (np.roll(ref, 1, 2) + np.roll(ref, -1, 2) + np.roll(ref, 1, 1) + np.roll(ref, -1, 1))[:, ys, xs]
            p = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.float32(2.0 / T) * (nb.astype(np.float32) + np.float32(h))))
            near += int((np.abs(u - p) < 1e-6).sum())
            ref[:, ys, xs] = np.where(u < p, 1, -1)
        diff = int((ref.reshape(R, -1) != got).sum())
        rows.append(dict(L=L, phase=phase, t=t, mismatched_spins=diff, near_ties=near))
        ok &= diff == 0
    res["philox_ab"] = rows
    # (d) first detection on the GPU natural path against an independent reference (iterative DFS over the
    # periodic lattice, winding by lifted coordinates) on the micro records of the same parents. A detection at the
    # reversal sweep has no micro record (the parent is no longer alive after it) and is counted, not checked.
    drow = []
    for L, W, dst, T, h in ((16, 60, 1, 2.0, -0.18), (32, 60, 3, 2.0, -0.18), (24, 80, 2, 1.8, -0.14)):
        sub = 32
        sizes = [z for z in plan.A_DETECT_SIZES if z <= L * L]
        sp = dict(exp="A", kind="natural", role="verify", T=T, h=h, L=L, block=0, j0=0, j1=64, window=W, m_stride=W,
                  micro_times=list(range(1, W + 1)), micro_subset=sub, detect_sizes=sizes, detect_stride=dst,
                  detect_subset=sub, tag="units_detect")
        a = lib.load_all(runner.execute(sp, od / "detect", od / "detect_ckpt")[0])[0]
        K, checked, at_tau, bad = len(sizes), 0, 0, 0
        bad += int(not np.all(a["detect_sweep"][sub:] == -2) or not np.all(a["detect_size"][sub:] == -2)
                   or not np.all(a["detect_wrap"][sub:] == -2))
        for row in range(sub):
            j = int(a["micro_j"][row])
            tau = int(a["tau"][j])
            want = [(-1, -1, -1)] * K
            for t in range(dst, W + 1, dst):
                bits = a["micro"][row, t - 1]
                if not bits.any():
                    break
                spins = np.where(np.unpackbits(bits)[:L * L] > 0, 1, -1).reshape(L, L)
                cs = ref_components(spins, L, -1)
                best = max([c[0] for c in cs], default=0)
                wr = int(any(c[1] for c in cs if c[0] == best))
                want = [w if w[0] >= 0 or best < z else (t, best, wr) for w, z in zip(want, sizes)]
            for k in range(K):
                got = (int(a["detect_sweep"][j, k]), int(a["detect_size"][j, k]), int(a["detect_wrap"][j, k]))
                if tau > 0 and got[0] == tau and want[k][0] < 0:
                    at_tau += 1
                    continue
                checked += 1
                bad += int(got != want[k])
        drow.append(dict(L=L, W=W, detect_stride=dst, monitored=sub, checked=checked, detected_at_reversal=at_tau,
                         detected=int((a["detect_sweep"][:sub] >= 0).sum()),
                         wrapping=int((a["detect_wrap"][:sub] == 1).sum()), mismatches=bad))
        ok &= bad == 0
    res["detection"] = drow
    ok &= sum(x["detected"] for x in drow) > 0 and sum(x["wrapping"] for x in drow) > 0
    # (d2) detection AT the reversal sweep. Its configuration has no micro record (the parent is
    # no longer alive after the sweep), so the sweep is replayed: the configuration at the end of sweep tau-1 (micro
    # record, or the aligned start when tau = 1) goes through one GPU sweep (bitwise checked in (c1)) with the task's
    # stream; the replay must reverse (M <= 0), and its largest component and winding must equal the detection records
    # of the sizes first reached at tau. Sizes near N/2 make detection at the reversal sweep common. Cases > 0 required.
    rrow = []
    for L, W, T, h in ((16, 120, 2.0, -0.18), (24, 200, 1.8, -0.24)):
        N, sub = L * L, 48
        sizes = [N // 4, N // 2 - 8, N // 2]
        sp = dict(exp="A", kind="natural", role="verify", T=T, h=h, L=L, block=0, j0=0, j1=sub, window=W, m_stride=W,
                  micro_times=list(range(1, W + 1)), micro_subset=sub, detect_sizes=sizes, detect_stride=1,
                  detect_subset=sub, tag="units_detect_reversal")
        out = runner.execute(sp, od / "detect_rev", od / "detect_rev_ckpt")[0]
        a, meta = lib.load_all(out)
        seed = lib.stream_seed(meta["stream_key"])
        at_tau = before = bad = replay_bad = 0
        for row in range(sub):
            j = int(a["micro_j"][row])
            tau = int(a["tau"][j])
            want = [(-1, -1, -1)] * len(sizes)
            last_t = tau - 1 if tau > 0 else W
            for t in range(1, last_t + 1):
                spins = np.where(np.unpackbits(a["micro"][row, t - 1])[:N] > 0, 1, -1).reshape(L, L)
                cs = ref_components(spins, L, -1)
                best = max([c[0] for c in cs], default=0)
                wr = int(any(c[1] for c in cs if c[0] == best))
                want = [w if w[0] >= 0 or best < z else (t, best, wr) for w, z in zip(want, sizes)]
            if tau > 0:
                prev = (np.ones(N, np.int8) if tau == 1 else
                        np.where(np.unpackbits(a["micro"][row, tau - 2])[:N] > 0, 1, -1).astype(np.int8))
                sg = torch.from_numpy(prev[None, :].copy()).to(dev)
                gpu_kernel.sweep(sg, torch.tensor([j], dtype=torch.int32, device=dev),
                                 torch.tensor([sp["block"]], dtype=torch.int32, device=dev), L, T, h, seed, 0, tau)
                spins = sg.cpu().numpy().reshape(L, L)
                replay_bad += int(spins.sum() > 0)
                cs = ref_components(spins, L, -1)
                best = max([c[0] for c in cs], default=0)
                wr = int(any(c[1] for c in cs if c[0] == best))
                for k, z in enumerate(sizes):
                    if want[k][0] < 0 and best >= z:
                        want[k] = (tau, best, wr)
                        at_tau += 1
            for k in range(len(sizes)):
                got = (int(a["detect_sweep"][j, k]), int(a["detect_size"][j, k]), int(a["detect_wrap"][j, k]))
                before += int(0 < got[0] < tau or (tau < 0 and got[0] > 0))
                bad += int(got != want[k])
        rrow.append(dict(L=L, W=W, sizes=sizes, monitored=sub, detected_at_reversal=at_tau, detected_before=before,
                         replay_not_reversed=replay_bad, mismatches=bad))
        ok &= bad == 0 and replay_bad == 0
    res["detection_at_reversal"] = rrow
    ok &= sum(x["detected_at_reversal"] for x in rrow) > 0
    res["ok"] = bool(ok)
    res["stamp"] = lib.verify_stamp(__file__)
    lib.publish(od / "v_units.json", lib.encode(res), overwrite=True)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
