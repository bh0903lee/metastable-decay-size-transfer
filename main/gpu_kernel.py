"""Checkerboard heat-bath kernel for natural paths on one GPU.

Randomness of parent j of block b at sweep t, colour c, phase ph (0 run, 1 preparation) is Philox4x32-10 with the
64-bit key H(family) and counter (site | c<<16 | ph<<17, j | b<<11, t, 0). Distinct draws within a family never share a
counter, and a parent's path is independent of batching, compaction and resumption.
"""
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from lib import DIE_RC, KernelCheck, BLOCK_PARENTS, load_ckpt, save_ckpt, stream_seed
from plan import holdout_guard

SENT_M = np.int32(2**31 - 1)
SENT_U8 = np.uint8(255)
SENT_I8 = np.int8(127)


@triton.jit
def _colour_update(s_ptr, j_ptr, b_ptr, total, seed, colour, phase, t, L: tl.constexpr, beta2, h,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = idx < total
    HALF: tl.constexpr = L * L // 2
    W2: tl.constexpr = L // 2
    r = idx // HALF
    k = idx % HALF
    y = k // W2
    x = 2 * (k % W2) + ((y + colour) % 2)
    base = r.to(tl.int64) * (L * L)
    xl = tl.where(x == 0, L - 1, x - 1)
    xr = tl.where(x == L - 1, 0, x + 1)
    yu = tl.where(y == 0, L - 1, y - 1)
    yd = tl.where(y == L - 1, 0, y + 1)
    nb = (tl.load(s_ptr + base + y * L + xl, mask=live, other=0).to(tl.int32)
          + tl.load(s_ptr + base + y * L + xr, mask=live, other=0).to(tl.int32)
          + tl.load(s_ptr + base + yu * L + x, mask=live, other=0).to(tl.int32)
          + tl.load(s_ptr + base + yd * L + x, mask=live, other=0).to(tl.int32))
    j = tl.load(j_ptr + r, mask=live, other=0).to(tl.uint32)
    b = tl.load(b_ptr + r, mask=live, other=0).to(tl.uint32)
    zero = tl.zeros_like(y).to(tl.uint32)
    c0 = (y * L + x).to(tl.uint32) | ((zero + colour) << 16) | ((zero + phase) << 17)
    c1 = j | (b << 11)
    c2 = zero + t
    r0, _, _, _ = tl.random.philox(seed, c0, c1, c2, zero)
    u = tl.random.uint_to_uniform_float(r0)
    p = 1.0 / (1.0 + tl.exp(-beta2 * (nb.to(tl.float32) + h)))
    new = tl.where(u < p, 1, -1).to(tl.int8)
    tl.store(s_ptr + base + y * L + x, new, mask=live)


def sweep(s, jj, bb, L, T, h, seed, phase, t):
    """One sweep: colour 0 then colour 1. s: [R, L*L] int8 cuda; jj, bb: [R] int32 cuda (parent, block).
    seed: 63-bit family key; phase 0 run, 1 preparation; t: sweep number (1-based)."""
    if not (0 <= t < 2**32 and phase in (0, 1)):
        raise ValueError("counter range")
    R = s.shape[0]
    total = R * L * L // 2
    BLOCK = 1024
    grid = (triton.cdiv(total, BLOCK),)
    for c in (0, 1):
        _colour_update[grid](s, jj, bb, total, seed, c, phase, t, L, 2.0 / T, float(h), BLOCK=BLOCK)


def block_counts(s, L):
    """[R, L/2, L/2] uint8 count of negative spins per 2x2 block."""
    neg = (s.view(-1, L // 2, 2, L // 2, 2) < 0).to(torch.uint8)
    return neg.sum(dim=(2, 4), dtype=torch.uint8)


def bond_sensor(s, L):
    """[R, 2, L/2, L/2] int8: right-bond and down-bond sums of the four sites of each block."""
    g = s.view(-1, L, L).to(torch.int8)
    eh = g * torch.roll(g, -1, dims=2)
    ev = g * torch.roll(g, -1, dims=1)
    out = []
    for e in (eh, ev):
        out.append(e.view(-1, L // 2, 2, L // 2, 2).sum(dim=(2, 4), dtype=torch.int8))
    return torch.stack(out, dim=1)


@triton.jit
def _label_hook(src, dst, s_ptr, flag, total, L: tl.constexpr, BLOCK: tl.constexpr):
    """One Jacobi round of label_down: a down site takes the minimum of its own label and its four neighbours'
    labels, then follows that label twice (pointer jumping). Reads src only, writes dst; flag becomes 1 if any label
    changed. Up sites keep the sentinel N."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = idx < total
    N: tl.constexpr = L * L
    r = idx // N
    k = idx % N
    y = k // L
    x = k % L
    base = r * N
    down = live & (tl.load(s_ptr + idx, mask=live, other=1) < 0)
    old = tl.load(src + idx, mask=live, other=N)
    xl = tl.where(x == 0, L - 1, x - 1)
    xr = tl.where(x == L - 1, 0, x + 1)
    yu = tl.where(y == 0, L - 1, y - 1)
    yd = tl.where(y == L - 1, 0, y + 1)
    m = tl.minimum(old, tl.load(src + base + y * L + xl, mask=down, other=N))
    m = tl.minimum(m, tl.load(src + base + y * L + xr, mask=down, other=N))
    m = tl.minimum(m, tl.load(src + base + yu * L + x, mask=down, other=N))
    m = tl.minimum(m, tl.load(src + base + yd * L + x, mask=down, other=N))
    m = tl.minimum(m, tl.load(src + base + tl.minimum(m, N - 1), mask=down, other=N))
    m = tl.minimum(m, tl.load(src + base + tl.minimum(m, N - 1), mask=down, other=N))
    out = tl.where(down, m, N)
    tl.store(dst + idx, out, mask=live)
    tl.atomic_max(flag, tl.max(tl.where(live & (out != old), 1, 0), axis=0))


def label_down(s, L, check_every=4, BLOCK=1024):
    """4-connected components of the down spins on the periodic lattice, per row. s: [R, L*L] int8 cuda. Returns int32
    labels [R, L*L]: the smallest site index of the component for a down spin, L*L for an up spin."""
    R, N = s.shape
    s = s.contiguous()
    a = torch.where(s < 0, torch.arange(N, device=s.device, dtype=torch.int32).expand(R, N),
                    torch.full((1,), N, dtype=torch.int32, device=s.device)).contiguous()
    b = torch.empty_like(a)
    flag = torch.zeros(1, dtype=torch.int32, device=s.device)
    grid = (triton.cdiv(R * N, BLOCK),)
    while True:
        flag.zero_()
        for _ in range(check_every):
            _label_hook[grid](a, b, s, flag, R * N, L=L, BLOCK=BLOCK)
            a, b = b, a
        if int(flag.item()) == 0:
            return a


@triton.jit
def _label_count(lab, cnt, total, N: tl.constexpr, BLOCK: tl.constexpr):
    """cnt[r, lab[r, i]] += 1 for every down site (label < N): the size of each component at its minimum site."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    live = idx < total
    v = tl.load(lab + idx, mask=live, other=N).to(tl.int64)
    down = live & (v < N)
    tl.atomic_add(cnt + (idx // N) * N + tl.minimum(v, N - 1), 1, mask=down)


def largest_down(s, L, keep_from, chunk_sites=2**24):
    """Largest down-spin component size per row ([R] int64 numpy) and, for the rows whose largest size is at least
    keep_from (a number, or one threshold per row), the per-label site counts ({row: [N] int64 numpy}). The rows to
    keep are chosen on the device and copied in one transfer per chunk. Rows go in chunks so a count array holds at
    most chunk_sites entries."""
    R, N = s.shape
    best = np.zeros(R, dtype=np.int64)
    thr = torch.as_tensor(np.broadcast_to(np.asarray(keep_from, dtype=np.int64), (R,)).copy(), device=s.device)
    kept = {}
    step = max(1, chunk_sites // N)
    for a in range(0, R, step):
        sub = s[a:a + step]
        lab = label_down(sub, L)
        r = sub.shape[0]
        cnt = torch.zeros((r, N), dtype=torch.int32, device=s.device)    # fused count (was a flat bincount)
        _label_count[(triton.cdiv(r * N, 1024),)](lab, cnt, r * N, N=N, BLOCK=1024)
        bt = cnt.max(dim=1).values.long()
        best[a:a + r] = bt.cpu().numpy()
        idx = torch.nonzero(bt >= thr[a:a + r]).flatten()
        if idx.numel():
            rows_np, counts = idx.cpu().numpy(), cnt[idx].long().cpu().numpy()
            for k, i in enumerate(rows_np):
                kept[a + int(i)] = counts[k]
    return best, kept


def component_wraps(spins, L, root):
    """Does the down component containing site root wind around the torus? Breadth-first search lifted to Z^2: a
    neighbour reached again at another lifted position closes a non-contractible loop (the rule of the CPU kernel)."""
    seen = {root: (0, 0)}
    queue = [root]
    for u in queue:
        x0, y0 = u % L, u // L
        lx, ly = seen[u]
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            v = (y0 + dy) % L * L + (x0 + dx) % L
            if spins[v] > 0:
                continue
            pos = (lx + dx, ly + dy)
            if v not in seen:
                seen[v] = pos
                queue.append(v)
            elif seen[v] != pos:
                return True
    return False


def _spec_check(spec):
    L, W = spec["L"], spec["window"]
    if L % 2 or L < 4 or L > 256 or W < 1 or W >= 2**31 or spec.get("n_eq", 0) >= 2**31:
        raise ValueError("bad L or window (sweep index must fit the int32 Philox counter argument)")
    if spec["j1"] - spec["j0"] > BLOCK_PARENTS or spec["j1"] > 2**11 or spec["block"] + spec.get("n_blocks", 1) > 2**21:
        raise ValueError("parent or block index outside the Philox counter fields")
    ms = spec["m_stride"]
    if ms < 1 or (W // ms) * (spec["j1"] - spec["j0"]) * spec.get("n_blocks", 1) > 2**28:
        raise ValueError("M record too large; raise m_stride")
    if (spec["j1"] - spec["j0"]) * spec.get("n_blocks", 1) * L * L > 2**33:
        raise ValueError("batch too large for one GPU (8 GiB of spins; working buffers take 2-3x more)")
    for name in ("block_times", "sensor_times", "micro_times"):
        ts = spec.get(name, [])
        if sorted(set(ts)) != list(ts) or any(not (1 <= t <= W) for t in ts):
            raise ValueError(f"{name} must be strictly increasing within the window")
    ds, dst = spec.get("detect_sizes", []), spec.get("detect_stride", 0)
    if bool(ds) != bool(dst) or bool(ds) != bool(spec.get("detect_subset", 0)) or sorted(set(ds)) != list(ds) \
            or (dst and not 1 <= dst <= W):
        raise ValueError("detect_sizes (strictly increasing), detect_stride (1..window) and detect_subset go together")


def run_natural(spec, family, ckpt, env, stop_file=None, ckpt_seconds=600.0, compact=True, log=None, die_after=None,
                progress=None, full_window=False):
    """Returns (arrays, ledger). Resumes from ckpt when it exists and matches the spec and the code.
    env: host, uuid, device and code_sha of this process (recorded per segment).
    full_window (bench): no compaction and no early exit (bench also records nothing per survivor).
    A checkpoint of other code or an unreadable one is set aside and the task restarts; one of another task is
    refused.
    die_after (test hook): hard exit at the first 64-sweep check after that many sweeps in this process."""
    holdout_guard(spec, family, entry="gpu_natural")
    bench = spec["role"] == "bench"
    if bench:       # a bench, also on a direct call, runs the full window, leaves no
        # checkpoint, resumes none and returns cost only
        if Path(ckpt).exists():
            raise PermissionError("a bench never resumes: remove the checkpoint")
        full_window, stop_file, ckpt_seconds, die_after = True, None, float("inf"), None
    if full_window:
        compact = False   # before anything reads T, h or a device
    _spec_check(spec)
    dev = torch.device("cuda")
    L, T, h, W = spec["L"], spec["T"], spec["h"], spec["window"]
    N = L * L
    per = spec["j1"] - spec["j0"]
    n = per * spec.get("n_blocks", 1)
    ms = spec["m_stride"]
    bt, st, mt = spec.get("block_times", []), spec.get("sensor_times", []), spec.get("micro_times", [])
    # every detect_stride sweeps, for parents not yet reversed before the sweep and not yet
    # detected at the largest size, the largest 4-connected down component of the configuration at the sweep's end;
    # per size the first checked sweep at which it is reached, the size then, and whether that component winds.
    # Only parents with j < detect_subset (in every block of the task, chosen by identity like the micro records) are
    # monitored; the others carry -2 (not monitored). The labelling costs several sweeps, so the subset sets the cost.
    dsz, dst = list(spec.get("detect_sizes", [])), spec.get("detect_stride", 0)
    K = len(dsz)
    # micro records belong to parents chosen by their identity in the cell (block, j): every parent with j <
    # micro_subset, in every block of the task. Splitting a cell into tasks therefore never changes which parents
    # carry micro records. The rows are labelled with their (block, j).
    micro_cut = spec.get("micro_subset", 0)
    local = np.arange(n, dtype=np.int64)
    micro_j = (local % per) + spec["j0"]
    micro_b = (local // per) + spec["block"]
    micro_mask = micro_j < micro_cut
    n_micro = int(micro_mask.sum())
    micro_row = np.full(n, -1, np.int64)
    micro_row[micro_mask] = np.arange(n_micro, dtype=np.int64)
    micro_ids = (micro_b[micro_mask].astype(np.int32), micro_j[micro_mask].astype(np.int32))
    det_mask = micro_j < spec.get("detect_subset", 0)
    spec_tag = repr(sorted((k, v) for k, v in spec.items() if k != "priority"))
    seed = stream_seed(family)
    ckpt = Path(ckpt)
    discarded = None
    if ckpt.exists():
        state, discarded = load_ckpt(ckpt)
    if ckpt.exists():
        if state["spec_tag"] != spec_tag or state["key"] != family:
            raise ValueError("checkpoint belongs to another task")
        if state.get("code_sha") != env["code_sha"]:
            discarded = ckpt.with_name(ckpt.name + f".othercode_{str(state.get('code_sha'))[:12]}")
            os.replace(ckpt, discarded)          # never mix code versions: restart from the beginning
    if ckpt.exists():
        resumed = True
    else:
        resumed = False
        s0 = torch.ones((n, N), dtype=torch.int8)
        state = dict(spec_tag=spec_tag, key=family, t=0, prep_done=0,
                     s=s0, pos=torch.arange(n, dtype=torch.int64),
                     tau=np.full(n, -1, np.int32),
                     M=np.full((n, W // ms), SENT_M, np.int32),
                     blocks=np.full((n, len(bt), L // 2, L // 2), SENT_U8, np.uint8),
                     sensor=np.full((n, len(st), 2, L // 2, L // 2), SENT_I8, np.int8),
                     micro=np.zeros((n_micro, len(mt), (N + 7) // 8), np.uint8),
                     detect_sweep=np.where(det_mask[:, None], -1, -2).astype(np.int32).repeat(K, axis=1),
                     detect_size=np.where(det_mask[:, None], -1, -2).astype(np.int32).repeat(K, axis=1),
                     detect_wrap=np.where(det_mask[:, None], -1, -2).astype(np.int32).repeat(K, axis=1),
                     executed_replica_sweeps=0, wall=0.0, segments=0, code_sha=env["code_sha"], lineage=[])
    s = state["s"].to(dev)
    pos = state["pos"].to(dev)
    micro_mask_dev = torch.from_numpy(micro_mask).to(dev)
    micro_row_dev = torch.from_numpy(micro_row).to(dev)
    def ids(pos):
        return ((pos % per) + spec["j0"]).to(torch.int32), ((pos // per) + spec["block"]).to(torch.int32)
    jj, bb = ids(pos)
    tau = torch.from_numpy(state["tau"]).to(dev)
    executed = state["executed_replica_sweeps"]
    started = time.monotonic()
    last = started
    seg_from = state["t"]

    def segment(t_to):
        return dict(env, pid=os.getpid(), t_from=seg_from, t_to=t_to, wall=time.monotonic() - started)

    def save(t, prep_done):
        st_ = dict(state, s=s.cpu(), pos=pos.cpu(), tau=tau.cpu().numpy(), t=t, prep_done=prep_done,
                   executed_replica_sweeps=executed, wall=state["wall"] + time.monotonic() - started,
                   segments=state["segments"] + 1, lineage=state["lineage"] + [segment(t)])
        save_ckpt(ckpt, st_)

    # preparation (eq_plus): n_eq sweeps at +|h| in a separate phase stream; no monitoring
    n_eq = spec.get("n_eq", 0) if spec.get("prep", "aligned") == "eq_plus" else 0
    for tp in range(state["prep_done"] + 1, n_eq + 1):
        sweep(s, jj, bb, L, T, abs(h), seed, 1, tp)
        executed += s.shape[0]
    if "prep_M" not in state:          # magnetisation at the end of the preparation (rows are still in pos order)
        state["prep_M"] = s.sum(dim=1, dtype=torch.int32).cpu().numpy()
        if n_eq == 0 and not np.all(state["prep_M"] == N):
            raise KernelCheck("aligned start is not all up (kernel or device fault)")
    t0 = state["t"]
    t = t0
    bset, sset, mset = set(bt), set(st), set(mt)
    sweeps_since_check = 0
    swept = 0
    for t in range(t0 + 1, W + 1):
        swept += 1
        sweep(s, jj, bb, L, T, h, seed, 0, t)
        executed += s.shape[0]
        M = s.sum(dim=1, dtype=torch.int32)
        alive_before = tau[pos] < 0
        hit_now = alive_before & (M <= 0)
        tau[pos[hit_now]] = t
        if t % ms == 0:
            p_ = pos[alive_before].cpu().numpy()
            state["M"][p_, t // ms - 1] = M[alive_before].cpu().numpy()
        alive_after = alive_before & ~hit_now
        if t in bset or t in sset:
            p_ = pos[alive_after].cpu().numpy()
            sa = s[alive_after]
            if t in bset:
                state["blocks"][p_, bt.index(t)] = block_counts(sa, L).cpu().numpy()
            if t in sset:
                state["sensor"][p_, st.index(t)] = bond_sensor(sa, L).cpu().numpy()
        if K and t % dst == 0 and det_mask.any():
            ds_ = state["detect_sweep"]
            p_all = pos.cpu().numpy()
            cand = alive_before.cpu().numpy() & (ds_[p_all, K - 1] == -1)
            if cand.any():
                rows = np.nonzero(cand)[0]
                sub = s[torch.from_numpy(rows).to(dev)]
                undet = ds_[p_all[rows]] == -1                              # sizes not yet reached, per row
                first_open = np.asarray(dsz)[np.argmax(undet, axis=1)]      # the smallest of them (one exists)
                best, kept = largest_down(sub, L, keep_from=first_open)
                hit = (ds_[p_all[rows]] == -1) & (best[:, None] >= np.asarray(dsz)[None, :])
                for i in np.nonzero(hit.any(axis=1))[0]:
                    p0 = p_all[rows[i]]
                    c = kept[int(i)]
                    spins = sub[i].cpu().numpy()
                    wr = any(component_wraps(spins, L, int(lab0)) for lab0 in np.nonzero(c == best[i])[0])
                    ks = np.nonzero(hit[i])[0]
                    ds_[p0, ks] = t
                    state["detect_size"][p0, ks] = best[i]
                    state["detect_wrap"][p0, ks] = int(wr)
        if t in mset:
            sel = alive_after & micro_mask_dev[pos]
            rows = micro_row_dev[pos[sel]].cpu().numpy()
            bits = (s[sel] > 0).cpu().numpy()
            state["micro"][rows, mt.index(t)] = np.packbits(bits, axis=1)
        if t % 16 == 0:
            n_alive = int(alive_after.sum().item())
            if n_alive == 0 and not full_window:
                break
        else:
            n_alive = s.shape[0]
        if compact and n_alive < s.shape[0] // 2:
            s, pos = s[alive_after].contiguous(), pos[alive_after].contiguous()
            jj, bb = ids(pos)
        sweeps_since_check += 1
        if sweeps_since_check >= 64:
            sweeps_since_check = 0
            now = time.monotonic()
            stop = stop_file is not None and Path(stop_file).exists()
            if now - last >= ckpt_seconds or stop:
                if not torch.all(s.abs() == 1):
                    raise FloatingPointError("spin state corrupted")
                save(t, n_eq)
                last = now
                if progress:
                    progress(dict(t=t, wall=time.monotonic() - started, checkpoint=True))
                if log:
                    log(f"checkpoint t={t} alive={int((tau < 0).sum())}")
                if stop:
                    raise SystemExit(3)
            elif progress:
                progress(dict(t=t, wall=now - started, checkpoint=False))
            if die_after is not None and swept >= die_after:
                os._exit(DIE_RC)   # test hook: hard kill without cleanup
    t_end = t
    tau_np = tau.cpu().numpy()
    eff = np.where(tau_np >= 0, tau_np, t_end).astype(np.int64)
    if not np.all((tau_np == -1) | ((tau_np >= 1) & (tau_np <= W))):
        raise KernelCheck("invalid tau (kernel or device fault)")
    # records exist for exactly the sweeps a parent had not yet reversed: block field and
    # sensor at their times for parents alive after the sweep, M every m_stride for parents alive before it, the micro
    # snapshot for the chosen parents alive after the sweep (all-zero bits mean no record: an alive parent has M > 0,
    # so its bits can never be all zero). The run only leaves the window early when no parent is alive.
    def record_check(name, got, want):
        if not np.array_equal(got, want):
            raise KernelCheck(f"{name} records do not match the sweeps the parent had not reversed")

    def alive_after(ts):
        return (tau_np[:, None] < 0) | (tau_np[:, None] > np.asarray(ts, dtype=np.int64))
    def whole_record(name, a, sent, lo, hi):
        """A record is written whole or not at all, and its values stay in range: a half-written record (some pixels
        still the sentinel) or a value outside the domain is a kernel or device fault, not a missing record."""
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        any_, all_ = (flat != sent).any(axis=2), (flat != sent).all(axis=2)
        if not np.array_equal(any_, all_):
            raise KernelCheck(f"{name} records are partly written (some values still the sentinel)")
        good = ((flat >= lo) & (flat <= hi)) | (flat == sent)
        if not good.all():
            raise KernelCheck(f"{name} values outside {lo}..{hi}")
        return any_
    if bt:
        record_check("block", whole_record("block", state["blocks"], SENT_U8, 0, 4), alive_after(bt))
    if st:
        record_check("sensor", whole_record("sensor", state["sensor"], SENT_I8, -4, 4), alive_after(st))
    if W // ms:
        mts = (np.arange(1, W // ms + 1) * ms).astype(np.int64)
        record_check("M", state["M"] != SENT_M, (tau_np[:, None] < 0) | (tau_np[:, None] >= mts))
    if mt and n_micro:
        rows = micro_row[micro_mask]
        record_check("micro", (state["micro"][rows] != 0).any(axis=2), alive_after(mt)[micro_mask])
    if K:
        d, z, w = state["detect_sweep"], state["detect_size"], state["detect_wrap"]
        got = d >= 0
        last = np.where(tau_np >= 0, tau_np, t_end)[:, None]
        off = ~det_mask
        ok = (np.all((d[off] == -2) & (z[off] == -2) & (w[off] == -2))
              and np.all((d[det_mask] == -1) | ((d[det_mask] >= dst) & (d[det_mask] % dst == 0)
                                                & (d[det_mask] <= last[det_mask])))
              and np.array_equal(got, z >= 0) and np.array_equal(got, w >= 0)
              and np.all(~got | (z >= np.asarray(dsz)[None, :])) and np.all(w <= 1)
              and np.all(got[:, :-1] | ~got[:, 1:])                       # a larger size is never reached first
              and np.all(~got[:, 1:] | (d[:, :-1] <= d[:, 1:])))
        if not ok:
            raise KernelCheck("first-detection records are inconsistent (kernel or device fault)")
    arrays = dict(tau=tau_np, prep_M=state["prep_M"], M=state["M"], blocks=state["blocks"], sensor=state["sensor"],
                  micro=state["micro"], micro_block=micro_ids[0], micro_j=micro_ids[1], effective_sweeps=eff)
    if K:
        arrays.update(detect_sweep=state["detect_sweep"], detect_size=state["detect_size"],
                      detect_wrap=state["detect_wrap"])
    ledger = dict(t_end=t_end, n_eq=n_eq, spin_updates_effective=int((eff.sum() + n * n_eq) * N),
                  spin_updates_executed=int(executed * N),
                  wall_seconds=state["wall"] + time.monotonic() - started, resumed=resumed,
                  discarded_checkpoint=str(discarded) if discarded else None,
                  segments=state["segments"] + 1, lineage=state["lineage"] + [segment(t_end)])
    if bench:       # cost fields that do not depend on any outcome
        return {}, dict(t_end=t_end, n_eq=n_eq, spin_updates_executed=ledger["spin_updates_executed"],
                        spin_updates_effective=ledger["spin_updates_executed"], wall_seconds=ledger["wall_seconds"])
    return arrays, ledger
