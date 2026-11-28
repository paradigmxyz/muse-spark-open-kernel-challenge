"""FP8 verify attention, read from the paged KV cache in two launches per call.

A target verify attends rows of 8 query tokens whose keys are in the cache, the block's own
included. Per (row, KV head) the keys are cut into runs of whole 128-key tiles, one program
each, an fp32 online softmax with FA3's exponent; a second launch merges the partials in
order and writes BF16. Both are programmatic dependent launches: nothing the kernel in front
wrote is read before the wait (only the lengths and the page table, the forward's metadata),
and the kernel behind, the layer's norm-gate, waits before it reads the output. No operand is
coarser than FA3's (P enters P.V as FP16 where FA3 rounds it to FP8) and no key is skipped:
the output is measured nearer the exact result, not FA3's bits.

Sliding-window layers (fp8_window_verify): equal runs of 1-4 tiles of the window and one
program for the block's own keys. Full-attention layers (fp8_full_verify): each row over its
whole context, in runs of at most `per` tiles with no mask in the loop, the row's last
program taking the keys past the whole tiles and the block's own; `per` is the shortest run
with which every row fits the programs an H200 holds at once, so rows of unequal length end
together, and each program finds it from the lengths alone.
"""

import math
import struct

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

BLOCK_N = tl.constexpr(128)  # keys per tile
TAIL = tl.constexpr(16)  # the block's own keys, padded to a tensor-core width
RG = 2  # rows per merge program; measured on H200 against 1, 4 and 8


def num_splits(rows: int, kv_heads: int = 2) -> int:
    """Finest cut of the 16-tile window (1-4 tiles a program) near 2 full-chain programs an SM;
    the cuts are measured, H200."""
    pairs = rows * kv_heads
    return 16 if pairs <= 16 else 8 if pairs <= 33 else 6 if pairs <= 52 else 4


@triton.jit
def _update(s, m_i, l_i, acc, sc):
    """Online softmax on masked raw scores s [R, N] with log2 scale sc; acc [R, D]."""
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2((m_i - m_safe) * sc)
    p = tl.exp2(tl.fma(s, sc, -(m_safe * sc)[:, None]))
    return p, m_new, l_i * alpha + tl.sum(p, 1), acc * alpha[:, None]


@triton.jit
def _prefetch(ptr):
    """One cache row per lane into L2; no value is read."""
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1]; mov.u32 $0, 0;",
        "=r,l",
        [ptr.to(tl.int64)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["stride", "left"])
def _attend(
    q_ptr,
    kc_ptr,
    vc_ptr,
    table_ptr,
    len_ptr,
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    stride,
    left,
    sc,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    GROUP: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * GROUP
    pair = tl.program_id(0)
    split = tl.program_id(1)
    b = pair // HKV
    h = pair % HKV
    gdc_launch_dependents()  # the merge's programs may become resident now
    seq = tl.load(len_ptr + b).to(tl.int32) - 8  # position of the block's first token
    lo = tl.maximum(seq - left, 0)
    chunk = ((seq - lo + NSPLIT - 1) // NSPLIT + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    start = lo + split * chunk
    end = tl.minimum(start + chunk, seq)  # empty for program NSPLIT, the block's own
    row = table_ptr + b * stride

    r = tl.arange(0, R)
    c = tl.arange(0, D)
    j = r // GROUP
    n_tiles = (end - start + BLOCK_N - 1) // BLOCK_N
    t = start + tl.arange(0, BLOCK_N)
    t_ok = t < end
    slot = tl.load(row + t, mask=t_ok, other=0).to(tl.int64)
    t_nx = t + BLOCK_N
    ok_nx = t_nx < end
    slot_nx = tl.load(row + t_nx, mask=ok_nx, other=0).to(tl.int64)
    # The first tile's cache rows travel while the kernel in front still runs.
    _prefetch(kc_ptr + (slot * HKV + h) * D)
    _prefetch(vc_ptr + (slot * HKV + h) * D)
    gdc_wait()  # the queries and this step's keys are in place from here
    q = tl.load(q_ptr + ((b * 8 + j) * HQ + h * GROUP + r % GROUP)[:, None] * D + c)
    first = seq + j - left  # the first key each row may see
    m_i = tl.full([R], float("-inf"), tl.float32)
    l_i = tl.zeros([R], tl.float32)
    acc = tl.zeros([R, D], tl.float32)
    for it in range(0, n_tiles):
        # page-table words two tiles ahead: the gathers' addresses are known early
        t_nn = t_nx + BLOCK_N
        ok_nn = t_nn < end
        slot_nn = tl.load(row + t_nn, mask=ok_nn, other=0).to(tl.int64)
        off = (slot * HKV + h)[:, None] * D + c
        t0 = start + it * BLOCK_N
        if (t0 >= seq + 7 - left) & (t0 + BLOCK_N <= end):
            # a whole tile that all 8 tokens see: the same arithmetic without the mask
            s = tl.dot(q, tl.trans(tl.load(kc_ptr + off)))
            p, m_i, l_i, acc = _update(s, m_i, l_i, acc, sc)
            acc = tl.dot(p.to(tl.float16), tl.load(vc_ptr + off).to(tl.float16), acc)
        else:
            k8 = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0.0)
            vis = t_ok[None, :] & (t[None, :] >= first[:, None])
            s = tl.where(vis, tl.dot(q, tl.trans(k8)), float("-inf"))
            p, m_i, l_i, acc = _update(s, m_i, l_i, acc, sc)
            v8 = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0.0)
            acc = tl.dot(p.to(tl.float16), v8.to(tl.float16), acc)
        t = t_nx
        t_ok = ok_nx
        slot = slot_nx
        t_nx = t_nn
        ok_nx = ok_nn
        slot_nx = slot_nn
    if split == NSPLIT:
        i = tl.arange(0, TAIL)
        i_ok = (i < 8) & (seq + i >= 0)
        slot_t = tl.load(row + seq + i, mask=i_ok, other=0).to(tl.int64)
        off_t = (slot_t * HKV + h)[:, None] * D + c
        k8 = tl.load(kc_ptr + off_t, mask=i_ok[:, None], other=0.0)
        vis = i_ok[None, :] & (i[None, :] <= j[:, None])
        s = tl.where(vis, tl.dot(q, tl.trans(k8)), float("-inf"))
        p, m_i, l_i, acc = _update(s, m_i, l_i, acc, sc)
        v8 = tl.load(vc_ptr + off_t, mask=i_ok[:, None], other=0.0)
        acc = tl.dot(p.to(tl.float16), v8.to(tl.float16), acc)

    base = (pair * (NSPLIT + 1) + split) * R + r
    tl.store(pacc_ptr + base[:, None] * D + c, acc)
    tl.store(pm_ptr + base, m_i)
    tl.store(pl_ptr + base, l_i)


@triton.jit
def _merge(
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    out_ptr,
    sc,
    v_scale,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    NP: tl.constexpr,
    NP2: tl.constexpr,
    G: tl.constexpr,
):
    """Merge one (row, KV head)'s NP partials for G of its rows, in order, and write BF16."""
    GROUP: tl.constexpr = HQ // HKV
    pair = tl.program_id(0)
    r = tl.program_id(1) * G + tl.arange(0, G)
    c = tl.arange(0, D)
    gdc_launch_dependents()  # the kernel behind waits before it reads the output
    gdc_wait()  # the partials are complete and visible from here
    sidx = tl.arange(0, NP2)
    s_ok = sidx < NP
    poff = (pair * NP + sidx)[:, None] * (8 * GROUP) + r[None, :]
    m_s = tl.load(pm_ptr + poff, mask=s_ok[:, None], other=float("-inf"))
    l_s = tl.load(pl_ptr + poff, mask=s_ok[:, None], other=0.0)
    m_all = tl.max(m_s, 0)
    m_all = tl.where(m_all == float("-inf"), 0.0, m_all)
    # a range in which a row sees no key has max -inf and weight 0
    w = tl.exp2((m_s - m_all[None, :]) * sc)
    aoff = poff[:, :, None] * D + c[None, None, :]
    accs = tl.load(pacc_ptr + aoff, mask=s_ok[:, None, None], other=0.0)
    acc = tl.sum(w[:, :, None] * accs, 0)
    l_all = tl.sum(w * l_s, 0)
    inv = tl.where(l_all > 0.0, v_scale / l_all, 0.0)
    head = (pair // HKV * 8 + r // GROUP) * HQ + pair % HKV * GROUP + r % GROUP
    tl.store(out_ptr + head[:, None] * D + c, (acc * inv[:, None]).to(tl.bfloat16))


# Rows a call may have, and run lengths the plan tries. A plan value reduced from fewer than
# 32 elements is not warp-uniform to ptxas: 20 instructions more a tile, a program less an SM.
MAX_ROWS = tl.constexpr(32)
# Tiles a row's tail counts for in the plan; measured: its one or two masked tiles cost that.
RUN_TAIL = tl.constexpr(2)


def plan(rows: int, kv_heads: int = 2, sms: int = 132) -> tuple[int, int]:
    """Full attention: (programs per KV head resident at once, programs per (row, KV head)).
    168 registers a thread put 3 programs on an SM; one row runs faster with 2. The grid is
    half again an even share, so a row 1.5 times the mean still gets its full count."""
    resident = (3 if rows > 1 else 2) * sms // kv_heads
    return resident, min(resident, -(-3 * resident // (2 * rows)))


@triton.jit
def _run(len_ptr, rows, resident, cap):
    """Tiles per program: the shortest of MAX_ROWS runs with which the rows' work fits
    `resident` programs, no row taking more than `cap`."""
    i = tl.arange(0, MAX_ROWS)
    live = i < rows
    seq = tl.load(len_ptr + i, mask=live, other=8).to(tl.int32) - 8
    work = tl.where(live, tl.maximum(seq, 0) // BLOCK_N + RUN_TAIL, 0)
    total = tl.sum(work)
    least = (tl.max(work) + cap - 1) // cap
    lo = tl.maximum((total + resident - 1) // resident, least)
    # every row rounds up by less than one program, so this one always fits
    hi = tl.maximum((total + resident - rows - 1) // (resident - rows), least)
    run = lo + ((hi - lo) * i + MAX_ROWS - 2) // (MAX_ROWS - 1)
    used = tl.sum((work[None, :] + run[:, None] - 1) // run[:, None], 1)
    return tl.min(tl.where(used <= resident, run, hi))


@triton.jit(do_not_specialize=["stride", "rows", "resident", "cap"])
def _attend_full(
    q_ptr,
    kc_ptr,
    vc_ptr,
    table_ptr,
    len_ptr,
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    run_ptr,
    stride,
    rows,
    resident,
    cap,
    sc,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
):
    GROUP: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * GROUP
    pair = tl.program_id(0)
    split = tl.program_id(1)
    b = pair // HKV
    h = pair % HKV
    gdc_launch_dependents()  # the merge's programs may become resident now
    per = _run(len_ptr, rows, resident, cap)
    seq = tl.load(len_ptr + b).to(tl.int32) - 8  # position of the block's first token
    whole = tl.maximum(seq, 0) // BLOCK_N
    last = (whole + RUN_TAIL + per - 1) // per - 1  # the row's last program
    # A program past its row's count returns before the wait: its place goes to a longer row's.
    if split <= last:
        row = table_ptr + b * stride
        r = tl.arange(0, R)
        c = tl.arange(0, D)
        j = r // GROUP
        n = tl.arange(0, BLOCK_N)
        gdc_wait()  # the queries and this step's keys are in place from here
        two = tl.arange(0, 2)
        tl.store(run_ptr + two, per + two * 0)
        q = tl.load(q_ptr + ((b * 8 + j) * HQ + h * GROUP + r % GROUP)[:, None] * D + c)
        m_i = tl.full([R], float("-inf"), tl.float32)
        l_i = tl.zeros([R], tl.float32)
        acc = tl.zeros([R, D], tl.float32)
        if split == last:
            # the keys past the whole tiles and the block's own: each token up to itself
            for t0 in range(whole * BLOCK_N, seq + 8, BLOCK_N):
                t = t0 + n
                t_ok = t < seq + 8
                slot = tl.load(row + t, mask=t_ok, other=0).to(tl.int64)
                off = (slot * HKV + h)[:, None] * D + c
                k8 = tl.load(kc_ptr + off, mask=t_ok[:, None], other=0.0)
                vis = t[None, :] <= (seq + j)[:, None]
                s = tl.where(vis, tl.dot(q, tl.trans(k8)), float("-inf"))
                p, m_i, l_i, acc = _update(s, m_i, l_i, acc, sc)
                v8 = tl.load(vc_ptr + off, mask=t_ok[:, None], other=0.0)
                acc = tl.dot(p.to(tl.float16), v8.to(tl.float16), acc)
        # Whole tiles: no mask, and every load feeds its dot, so Triton stages the gathers
        # (cp.async) one tile ahead. A tile carried over in registers is transposed there.
        for t0 in range(
            split * per * BLOCK_N,
            tl.minimum(split * per + per, whole) * BLOCK_N,
            BLOCK_N,
        ):
            slot = tl.load(row + t0 + n).to(tl.int64)
            off = (slot * HKV + h)[:, None] * D + c
            s = tl.dot(q, tl.trans(tl.load(kc_ptr + off)))
            p, m_i, l_i, acc = _update(s, m_i, l_i, acc, sc)
            acc = tl.dot(p.to(tl.float16), tl.load(vc_ptr + off).to(tl.float16), acc)
        base = (pair * cap + split) * R + r
        tl.store(pacc_ptr + base[:, None] * D + c, acc)
        tl.store(pm_ptr + base, m_i)
        tl.store(pl_ptr + base, l_i)


@triton.jit(do_not_specialize=["cap"])
def _merge_full(
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    run_ptr,
    len_ptr,
    out_ptr,
    cap,
    sc,
    v_scale,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    CH: tl.constexpr,
    G: tl.constexpr,
):
    """Merge one (row, KV head)'s partials for G of its rows, CH a step, and write BF16."""
    GROUP: tl.constexpr = HQ // HKV
    R: tl.constexpr = 8 * GROUP
    pair = tl.program_id(0)
    b = pair // HKV
    r = tl.program_id(1) * G + tl.arange(0, G)
    c = tl.arange(0, D)
    i = tl.arange(0, CH)
    gdc_launch_dependents()  # the kernel behind waits before it reads the output
    gdc_wait()  # the partials and the run length are complete and visible from here
    per = tl.load(run_ptr)
    seq = tl.load(len_ptr + b).to(tl.int32) - 8
    count = (tl.maximum(seq, 0) // BLOCK_N + RUN_TAIL + per - 1) // per
    m_all = tl.full([G], float("-inf"), tl.float32)
    l_all = tl.zeros([G], tl.float32)
    acc = tl.zeros([G, D], tl.float32)
    for s0 in range(0, count, CH):
        ok = s0 + i < count
        poff = (pair * cap + s0 + i)[:, None] * R + r[None, :]
        m_s = tl.load(pm_ptr + poff, mask=ok[:, None], other=float("-inf"))
        m_new = tl.maximum(m_all, tl.max(m_s, 0))
        # a program in which a row sees no key has max -inf and weight 0
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2((m_all - m_safe) * sc)
        w = tl.exp2((m_s - m_safe[None, :]) * sc)
        l_s = tl.load(pl_ptr + poff, mask=ok[:, None], other=0.0)
        l_all = l_all * alpha + tl.sum(w * l_s, 0)
        aoff = poff[:, :, None] * D + c[None, None, :]
        accs = tl.load(pacc_ptr + aoff, mask=ok[:, None, None], other=0.0)
        acc = acc * alpha[:, None] + tl.sum(w[:, :, None] * accs, 0)
        m_all = m_new
    inv = tl.where(l_all > 0.0, v_scale / l_all, 0.0)
    head = (b * 8 + r // GROUP) * HQ + pair % HKV * GROUP + r % GROUP
    tl.store(out_ptr + head[:, None] * D + c, (acc * inv[:, None]).to(tl.bfloat16))


def workspace(
    max_rows: int, device, kv_heads: int = 2, head_dim: int = 64, full: bool = False
):
    """Partials for any row count up to max_rows: (acc, max, sum), 64 rows per KV head; for
    full attention also the run length its two launches share."""
    if full:
        counts = (r * plan(r, kv_heads)[1] for r in range(1, max_rows + 1))
    else:
        counts = (r * (num_splits(r, kv_heads) + 1) for r in range(1, max_rows + 1))
    n = 64 * kv_heads * max(counts)
    f32 = torch.float32
    ws = tuple(torch.empty(n * d, dtype=f32, device=device) for d in (head_dim, 1, 1))
    return (*ws, torch.zeros(2, dtype=torch.int32, device=device)) if full else ws


def fp8_window_verify(q, k_cache, v_cache, table, lens, out, ws, *, left, scale):
    """q [rows * 8, HQ, D] FP8; caches [slots, 1, HKV, D] FP8; table [rows, width] int32 slots;
    lens [rows] int32 keys per row, the block's 8 included (9 in a graph's padded row: request 0's
    first keys; at 0 the position is -8, no key is read, the row's output is 0); out like q, BF16."""
    tokens, hq, d = q.shape
    hkv = k_cache.shape[-2]
    pairs = tokens // 8 * hkv
    nsplit = num_splits(tokens // 8, hkv)
    # FA3's constant: the fp32 scale times log2(e) in double; the launch rounds to fp32.
    sc = struct.unpack("f", struct.pack("f", scale))[0] * math.log2(math.e)
    dims = dict(HQ=hq, HKV=hkv, D=d, launch_pdl=True)
    warps = 8 if pairs <= 4 else 4
    args = (q, k_cache, v_cache, table, lens, *ws, table.stride(0), left, sc)
    _attend[(pairs, nsplit + 1)](*args, NSPLIT=nsplit, num_warps=warps, **dims)
    np2 = 1 << nsplit.bit_length()
    grid = (pairs, 8 * hq // hkv // RG)
    _merge[grid](*ws, out, sc, 1.0, NP=nsplit + 1, NP2=np2, G=RG, num_warps=1, **dims)
    return out


def fp8_full_verify(q, k_cache, v_cache, table, lens, out, ws, *, scale):
    """As fp8_window_verify, each row over its whole context."""
    tokens, hq, d = q.shape
    hkv = k_cache.shape[-2]
    rows = tokens // 8
    resident, cap = plan(rows, hkv)
    sc = struct.unpack("f", struct.pack("f", scale))[0] * math.log2(math.e)
    dims = dict(HQ=hq, HKV=hkv, D=d, launch_pdl=True)
    args = (q, k_cache, v_cache, table, lens, *ws, table.stride(0), rows, resident, cap)
    _attend_full[(rows * hkv, cap)](*args, sc, num_warps=4, **dims)
    grid = (rows * hkv, 8 * hq // hkv // RG)
    step = 32 if rows <= 4 else 16
    _merge_full[grid](*ws, lens, out, cap, sc, 1.0, CH=step, G=RG, num_warps=1, **dims)
    return out


def load(
    device,
    max_rows: int = 32,
    kv_heads: int = 2,
    heads: int = 16,
    head_dim: int = 64,
    full: bool = False,
):
    """Compile every variant a server can launch, before graph capture: (workspace, variants)."""
    ws = workspace(max_rows, device, kv_heads, head_dim, full)
    n = max_rows * 8
    kw = dict(dtype=torch.float8_e4m3fn, device=device)
    q = torch.zeros(n, heads, head_dim, **kw)
    cache = torch.zeros(n + 1, 1, kv_heads, head_dim, **kw)
    table = torch.arange(1, n + 1, dtype=torch.int32, device=device).view(max_rows, 8)
    lens = torch.full((max_rows,), 8, dtype=torch.int32, device=device)
    out = torch.empty(n, heads, head_dim, dtype=torch.bfloat16, device=device)
    variants = set()
    for rows in range(1, max_rows + 1):
        m = rows * 8
        args = (q[:m], cache, cache, table[:rows], lens[:rows], out[:m], ws)
        if full:
            variants.add(rows <= 4)
            fp8_full_verify(*args, scale=1.0)
        else:
            variants.add((num_splits(rows, kv_heads), rows * kv_heads <= 4))
            fp8_window_verify(*args, left=2047, scale=1.0)
    # A launch that faults must raise here, inside the caller's fallback.
    torch.cuda.synchronize(device)
    return ws, len(variants)
