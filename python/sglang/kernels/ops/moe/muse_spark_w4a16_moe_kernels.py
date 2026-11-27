from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp_async
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.runtime.jit import constexpr_function

HIDDEN = gl.constexpr(4096)
TOP_K = gl.constexpr(8)  # routes per token: w4a16_moe_forward asserts it
STAGE = gl.constexpr(2048)  # code words per (128-row tile, 128-K stage)
SPAN = gl.constexpr(512)  # scale words per (128-row tile, 256-K span)
TILE_WORDS = gl.constexpr(65536)
TILE_SCALE_WORDS = gl.constexpr(8192)
W2_TILES = gl.constexpr(32)  # partial sums of squares per route
# W13 spreads hot slots' units over its queue's first 65%; output-neutral.
HOT_SPAN_PER_MILLE = gl.constexpr(650)


# Bases of [row, 1, t, word or block], row = 64 v0 + 16 w4 + 8 v1 + r3: lane 4 r3 + t.
_LANES = [[0, 0, 1, 0], [0, 0, 2, 0], [1, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]]
_WARPS = [[16, 0, 0, 0], [32, 0, 0, 0]]


@constexpr_function
def _x_layout(NT, K_ORDER=False):
    # Activation stage [NT, 128] bf16; token bit 0 swizzles K bit 3.
    bases = [[0, 1 << i] for i in range(7)] + [[1, 8]]
    if K_ORDER:  # Same stage in GEMM K order: one LDS.128 per thread's 4 B pairs.
        bases = [[0, 1], [0, 32], [0, 2], [0, 4], [0, 8], [0, 16], [0, 64], [1, 4]]
    bases += [[1 << i, 0] for i in range(1, NT.bit_length() - 1)]
    return gl.SharedLinearLayout(offset_bases=bases, alignment=16)


@constexpr_function
def _slot_layouts(regs, view_tail):
    # A [128, 1, 4, 4] ring slot's register layout, and its smem view: bases the first
    # two of regs, lanes, warps, view_tail.
    view = regs[:2] + _LANES + _WARPS + view_tail
    regs_layout = gl.DistributedLinearLayout(regs, _LANES, _WARPS, [], [128, 1, 4, 4])
    return regs_layout, gl.SharedLinearLayout(offset_bases=view, alignment=16)


@constexpr_function
def _code_layouts():
    regs = [[0, 0, 0, 1], [8, 0, 0, 0], [0, 0, 0, 2], [64, 0, 0, 0]]
    return _slot_layouts(regs, [regs[3], regs[2]])


@constexpr_function
def _scale_layouts():
    regs = [[8, 0, 0, 0], [64, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]
    return _slot_layouts(regs, regs[2:])


@constexpr_function
def _mma_layouts():
    mma = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]
    )
    return (
        mma,
        gl.DotOperandLayout(operand_index=0, parent=mma, k_width=8),
        gl.DotOperandLayout(operand_index=1, parent=mma, k_width=8),
    )


@gluon.jit
def _griddep(OP: gl.constexpr):
    gl.inline_asm_elementwise(OP, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _spin_until(ptr, target):
    cur = gl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    while cur < target:
        cur = gl.atomic_add(ptr, 0, sem="acquire", scope="gpu")
    gl.barrier()


@gluon.jit
def _release(ptr):
    gl.barrier()
    gl.atomic_add(ptr, 1, sem="release", scope="gpu")


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _lo(p):
    return p.to(gl.int16).to(gl.bfloat16, bitcast=True)


@gluon.jit
def _hi(p):
    return (p >> 16).to(gl.int16).to(gl.bfloat16, bitcast=True)


@gluon.jit
def _decode_word(w, s):
    # 8 E2M1 codes (CODE_BIT_POSITIONS) to 4 BF16x2 of code x scale, exactly: AND
    # 0x81C081C0 leaves two codes as BF16 (x 2^-126); x 4228, x 8, rotl 10 align others.
    return gl.inline_asm_elementwise(
        "{\n .reg .b32 t;\n"
        " and.b32 t, $4, 0x001B001B;  mul.lo.u32 t, t, 4228;"
        "  and.b32 $3, t, 0x81C081C0;\n"
        " mul.rn.bf16x2 $3, $3, $5;\n"
        " and.b32 $0, $4, 0x81C081C0;\n"
        " mul.rn.bf16x2 $0, $0, $5;\n"
        " shf.l.wrap.b32 t, $4, $4, 10;  and.b32 $1, t, 0x81C081C0;\n"
        " mul.rn.bf16x2 $1, $1, $5;\n"
        " mul.lo.u32 t, t, 8;  and.b32 $2, t, 0x81C081C0;\n"
        " mul.rn.bf16x2 $2, $2, $5;\n }",
        "=r,=r,=r,=r,r,r",
        [w, s],
        dtype=(gl.int32, gl.int32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _scales_e4m3x4(b):
    # 4 E4M3 bytes to BF16x2 broadcasts of scale x 2^112: cvt to f16x2, then
    # (f16x2 >> 3) + 0x70007000, exact for bytes 0x01-0x7E.
    return gl.inline_asm_elementwise(
        "{\n .reg .b32 a, b;\n .reg .b16 x, y, l, h;\n mov.b32 {x, y}, $4;\n"
        " cvt.rn.f16x2.e4m3x2 a, x;\n cvt.rn.f16x2.e4m3x2 b, y;\n"
        " mad.hi.u32 a, a, 0x20000000, 0x70007000;\n"
        " mad.hi.u32 b, b, 0x20000000, 0x70007000;\n"
        " mov.b32 {l, h}, a;\n mov.b32 $0, {l, l};\n mov.b32 $1, {h, h};\n"
        " mov.b32 {l, h}, b;\n mov.b32 $2, {l, l};\n mov.b32 $3, {h, h};\n }",
        "=r,=r,=r,=r,r",
        [b],
        dtype=gl.int32,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _stage_scales(s, ODD: gl.constexpr):
    even, odd = gl.split(gl.permute(gl.reshape(s, [128, 1, 4, 2, 2]), (0, 1, 2, 4, 3)))
    sc = _scales_e4m3x4(odd if ODD else even)
    sc = gl.reshape(gl.join(sc, sc), [128, 1, 4, 4])
    return gl.convert_layout(sc, _code_layouts()[0])


@gluon.jit
def _decode_a(w, s, A_L: gl.constexpr):
    # Code words [128, 1, 4 (t), C (c)] to mma operand A at K = 32 c + 8 t + e.
    C: gl.constexpr = w.shape[3]
    p0, p1, p2, p3 = _decode_word(w, s)
    lo = gl.join(gl.join(_lo(p0), _lo(p2)), gl.join(_lo(p1), _lo(p3)))
    hi = gl.join(gl.join(_hi(p0), _hi(p2)), gl.join(_hi(p1), _hi(p3)))
    a = gl.permute(gl.reshape(gl.join(lo, hi), [128, 1, 4, C, 8]), (0, 1, 3, 2, 4))
    return gl.convert_layout(gl.reshape(a, [128, 32 * C]), A_L)


@gluon.jit
def _load_codes(slot):
    view = slot._reinterpret(gl.int32, [128, 1, 4, 4], _code_layouts()[1])
    return view.load(_code_layouts()[0])


@gluon.jit
def _load_scales(slot):
    view = slot._reinterpret(gl.uint8, [128, 1, 4, 4], _scale_layouts()[1])
    return view.load(_scale_layouts()[0])


@gluon.jit
def _mma_stage(acc, w, s, x_slot, ODD: gl.constexpr, NT: gl.constexpr, A_L, B_L):
    a = _decode_a(w, _stage_scales(s, ODD), A_L)
    x = x_slot._reinterpret(gl.bfloat16, [NT, 128], _x_layout(NT, True))
    acc = mma_v2(a, x.permute((1, 0)).load(B_L), acc)
    cp_async.wait_group(2)
    gl.barrier()
    return acc


@gluon.jit
def _copy_stage(w_dst, s_dst, w_src, s_src, x_dst, x_src, ok, WITH_W, WITH_S):
    if ok:
        if WITH_W:
            cp_async.async_copy_global_to_shared(w_dst, w_src)
        if WITH_S:
            cp_async.async_copy_global_to_shared(s_dst, s_src)
        if x_dst is not None:
            cp_async.async_copy_global_to_shared(x_dst, x_src)
    cp_async.commit_group()


@gluon.jit
def _x_rows(x_ptr, route_list, c0, count, NT: gl.constexpr, W2: gl.constexpr):
    XA_L: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    n = gl.arange(0, NT, layout=gl.SliceLayout(1, XA_L))
    route = gl.load(route_list + gl.minimum(c0 + n, count - 1))
    row = route if W2 else route // TOP_K
    m = gl.arange(0, 128, layout=gl.SliceLayout(0, XA_L))
    return x_ptr + gl.expand_dims(row.to(gl.int64) * HIDDEN, 1) + gl.expand_dims(m, 0)


@gluon.jit
def _ring(dtype: gl.constexpr, shape: gl.constexpr, layout: gl.constexpr):
    a = gl.allocate_shared_memory(dtype, shape, layout)
    b = gl.allocate_shared_memory(dtype, shape, layout)
    c = gl.allocate_shared_memory(dtype, shape, layout)
    return a, b, c, gl.allocate_shared_memory(dtype, shape, layout)


@gluon.jit
def _unit_gemm(ptrs, unit, NT: gl.constexpr, W2: gl.constexpr, kh, ks):
    # cp.async rings run 3 stages ahead, weights first (no wait on previous kernel).
    kb = kh * ks
    x_ptr, w_ptr, s_ptr, _, _, _, _ = ptrs
    route_list, _, _, e, tile, c0, count, ready_ptr, ready_target = unit
    row0 = e * ((1 if W2 else 2) * HIDDEN) + tile * 128
    MMA: gl.constexpr = _mma_layouts()[0]
    A_L: gl.constexpr = _mma_layouts()[1]
    B_L: gl.constexpr = _mma_layouts()[2]
    CP_L: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [4, 1], [1, 0])
    CP_SMEM: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    t64 = (row0 // 128).to(gl.int64)
    ROW_L: gl.constexpr = gl.SliceLayout(1, CP_L)
    j = gl.expand_dims(gl.arange(0, 4, layout=gl.SliceLayout(0, CP_L)), 0)
    wp = w_ptr + t64 * TILE_WORDS + kb * STAGE
    wp = wp + gl.expand_dims(gl.arange(0, 512, layout=ROW_L), 1) * 4 + j
    sp = s_ptr + t64 * TILE_SCALE_WORDS + kb // 2 * SPAN
    sp = sp + gl.expand_dims(gl.arange(0, 128, layout=ROW_L), 1) * 4 + j
    w0, w1, w2, w3 = _ring(gl.int32, [512, 4], CP_SMEM)
    s0 = gl.allocate_shared_memory(gl.int32, [128, 4], CP_SMEM)
    s1 = gl.allocate_shared_memory(gl.int32, [128, 4], CP_SMEM)
    _copy_stage(w0, s0, wp, sp, None, None, True, True, True)
    _copy_stage(w1, s0, wp + STAGE, sp, None, None, True, True, False)
    _copy_stage(w2, s1, wp + 2 * STAGE, sp + SPAN, None, None, True, True, True)
    x0, x1, x2, x3 = _ring(gl.bfloat16, [NT, 128], _x_layout(NT))
    acc = gl.zeros([128, NT], gl.float32, layout=MMA)
    xq = _x_rows(x_ptr, route_list, c0, count, NT, W2) + kb * 128
    if W2:
        _spin_until(ready_ptr, ready_target)
    _copy_stage(w0, s0, wp, sp, x0, xq, True, False, False)
    _copy_stage(w0, s0, wp, sp, x1, xq + 128, True, False, False)
    _copy_stage(w0, s0, wp, sp, x2, xq + 256, True, False, False)
    if not W2:
        if ready_target != 0:
            _release(ready_ptr)
    cp_async.wait_group(2)
    gl.barrier()

    # Stage k reads ring slot k % 4, scale slot k // 2 % 2; issues stage k + 3.
    for k0 in range(0, ks, 4):
        wq = wp + k0 * STAGE
        sq = sp + k0 // 2 * SPAN
        xk = xq + k0 * 128
        w = _load_codes(w0)
        s = _load_scales(s0)
        _copy_stage(w3, s0, wq + 3 * STAGE, sq, x3, xk + 384, True, True, False)
        acc = _mma_stage(acc, w, s, x0, False, NT, A_L, B_L)
        w = _load_codes(w1)
        ok = k0 + 4 < ks
        _copy_stage(w0, s0, wq + 4 * STAGE, sq + 2 * SPAN, x0, xk + 512, ok, True, True)
        acc = _mma_stage(acc, w, s, x1, True, NT, A_L, B_L)
        w = _load_codes(w2)
        s = _load_scales(s1)
        ok = k0 + 5 < ks
        _copy_stage(w1, s1, wq + 5 * STAGE, sq, x1, xk + 640, ok, True, False)
        acc = _mma_stage(acc, w, s, x2, False, NT, A_L, B_L)
        w = _load_codes(w3)
        ok = k0 + 6 < ks
        _copy_stage(w2, s1, wq + 6 * STAGE, sq + 3 * SPAN, x2, xk + 768, ok, True, True)
        acc = _mma_stage(acc, w, s, x3, True, NT, A_L, B_L)
    return acc


@gluon.jit
def _epilogue(acc, ptrs, unit, NT: gl.constexpr, W2: gl.constexpr):
    _, _, _, gscale_ptr, norm_w_ptr, out_ptr, ssq_ptr = ptrs
    route_list, _, _, e, tile, c0, count, _, _ = unit
    gscale = gl.load(gscale_ptr + e)
    OL: gl.constexpr = gl.BlockedLayout([1, 1], [8, 4], [4, 1], [1, 0])
    if W2:
        MMA: gl.constexpr = _mma_layouts()[0]
        n = gl.arange(0, NT, layout=gl.SliceLayout(0, MMA))
        route = gl.load(route_list + gl.minimum(c0 + n, count - 1))
        rows = tile * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, MMA))
        norm_w = gl.load(norm_w_ptr + rows).to(gl.float32)
        # Sum of squares of the rounded z, as in Marlin's post-expert norm.
        z = (acc * gscale * gl.expand_dims(norm_w, 1)).to(gl.bfloat16)
        z32 = z.to(gl.float32)
        ssq_ptrs = ssq_ptr + route * W2_TILES + tile
        gl.store(ssq_ptrs, gl.sum(z32 * z32, axis=0), mask=c0 + n < count)
        val = gl.convert_layout(z, OL)
        col = tile * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, OL))
    else:
        h = acc * gscale
        # Kernel row 16 q + 8 h + i: gate row 8 q + i (h = 0) or its up row (h = 1).
        gate, up = gl.split(gl.permute(gl.reshape(h, [8, 2, 8, NT]), (0, 2, 3, 1)))
        act = gate / (1.0 + gl.exp(-gate)) * up
        val = gl.convert_layout(gl.reshape(act, [64, NT]), OL).to(gl.bfloat16)
        col = tile * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, OL))
    n2 = gl.arange(0, NT, layout=gl.SliceLayout(0, OL))
    valid = c0 + n2 < count
    route2 = gl.load(route_list + c0 + n2, mask=valid, other=0)
    op = out_ptr + gl.expand_dims(route2.to(gl.int64) * HIDDEN, 0)
    op = op + gl.expand_dims(col, 1)
    gl.store(op, val, mask=gl.expand_dims(valid, 0) & gl.expand_dims(col >= 0, 1))


@gluon.jit
def _split_join(acc, split, NT: gl.constexpr, SPLIT: gl.constexpr):
    # The last K split to arrive sums the FP32 partials in split order,
    # the same bits whichever arrives last.
    part_ptr, count_ptr, idx, kh, _ = split
    MMA: gl.constexpr = _mma_layouts()[0]
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, MMA))
    cols = gl.arange(0, NT, layout=gl.SliceLayout(0, MMA))
    off = gl.expand_dims(rows * NT, 1) + gl.expand_dims(cols, 0)
    base = part_ptr + idx.to(gl.int64) * (SPLIT * 4096)
    gl.store(base + kh * 4096 + off, acc)
    gl.barrier()
    done = gl.atomic_add(count_ptr + idx, 1, sem="acq_rel", scope="gpu")
    last = done == SPLIT - 1
    if last:
        gl.barrier()
        acc = gl.load(base + off, cache_modifier=".cg")
        for k in gl.static_range(1, SPLIT):
            acc += gl.load(base + k * 4096 + off, cache_modifier=".cg")
        gl.store(count_ptr + idx, 0)
    return acc, last.to(gl.int32)


@gluon.jit
def _unit(ptrs, unit, NT: gl.constexpr, W2: gl.constexpr, split, SPLIT: gl.constexpr):
    _, _, idx, kh, parts = split
    acc = _unit_gemm(ptrs, unit, NT, W2, kh, HIDDEN // 128 // parts)
    _, queue_ptr, grid, _, _, _, _, _, _ = unit
    next_unit = grid + gl.atomic_add(queue_ptr, 1, sem="relaxed", scope="gpu")
    last = idx * 0 + 1
    if SPLIT > 1:  # SPLIT 1 calls have no partials buffer to trace a join against
        if parts > 1:
            acc, last = _split_join(acc, split, NT, SPLIT)
    if last != 0:
        _epilogue(acc, ptrs, unit, NT, W2)
    return next_unit, last


@gluon.jit
def _spread_hot(q, hot, span):
    # (q + 1) * hot <= total^2 < 2^31: <= 4096 routes give <= 160 x 64 units.
    h0 = gl.minimum(q * hot // span, hot)
    h1 = gl.minimum((q + 1) * hot // span, hot)
    return gl.where(h1 > h0, h0, hot + q - h1)


@gluon.jit(do_not_specialize=["chunks_per_slot"])
def expert_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    gscale_ptr,
    norm_w_ptr,
    table_ptr,
    out_ptr,
    ssq_ptr,
    queue_ptr,
    chunk_ptr,
    chunks_per_slot,
    part_ptr,
    split_ptr,
    NE: gl.constexpr,
    W2: gl.constexpr,
    SPLIT: gl.constexpr = 1,
):
    # Hottest slots first; n 32-route chunks give 64 n W13 (tile-major), 32 n W2 units.
    # SPLIT > 1 (every slot has <= 32 routes): the units past the last full wave run as
    # SPLIT adjacent K splits each when they number under one per SM (the grid holds 3 per
    # SM; on H200 splitting 168 of 396 lost 3 us).
    TILES: gl.constexpr = 32 if W2 else 64
    if not W2:
        _griddep("griddepcontrol.wait; // $0")  # route table complete
    _griddep("griddepcontrol.launch_dependents; // $0")
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    EL: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    slot = gl.arange(0, NE, layout=EL)
    expert = gl.load(table_ptr + slot)
    count = gl.load(table_ptr + NE + slot)
    start = gl.load(table_ptr + 2 * NE + slot)
    units = ((count + 31) >> 5) * TILES
    total = gl.sum(units, 0)
    full = total
    if SPLIT > 1:
        rest = total % grid
        if (rest > 0) & (rest * 3 <= grid) & (rest * SPLIT <= (SPLIT - 1) * grid):
            full = total - rest
    claims = total + (total - full) * (SPLIT - 1)
    if not W2:
        hot = gl.sum(gl.where(count > 16, units, 0), 0)
        span = (total.to(gl.int64) * HOT_SPAN_PER_MILLE // 1000).to(gl.int32)
        span = gl.maximum(gl.maximum(hot, span), 1)
    end = gl.associative_scan(units, 0, _add)
    begin = end - units
    # Two packed words per slot: two masked sums per unit.
    head = count | (slot << 24)
    tail = start | (expert << 24)
    queue = queue_ptr + (1 if W2 else 0)
    ptrs = (x_ptr, w_ptr, s_ptr, gscale_ptr, norm_w_ptr, out_ptr, ssq_ptr)
    prev_chunk = pid * 0
    have_prev = pid * 0
    q = pid
    while q < claims:
        b = q
        kh = q * 0
        parts = kh + 1
        if q >= full:
            b = full + (q - full) // SPLIT
            kh = (q - full) % SPLIT
            parts = kh * 0 + SPLIT
        u = b if W2 else _spread_hot(b, hot, span)
        sel = (u >= begin) & (u < end)
        r = gl.sum(gl.where(sel, u - begin, 0), 0)
        h = gl.sum(gl.where(sel, head, 0), 0)
        t = gl.sum(gl.where(sel, tail, 0), 0)
        cnt = h & 0xFFFFFF
        j = (h >> 24) & 31
        if W2:
            chunk = r // 32
            tile = r % 32
            ready = chunk_ptr + j * chunks_per_slot + chunk
            target = chunk * 0 + 64  # all 64 W13 row tiles of the chunk
        else:
            nj = (cnt + 31) // 32
            tile = r // nj
            chunk = r % nj
            ready = chunk_ptr + prev_chunk
            target = have_prev
        c0 = chunk * 32
        routes = table_ptr + 3 * NE + (t & 0xFFFFFF)
        unit = (routes, queue, grid, t >> 24, tile, c0, cnt, ready, target)
        remaining = cnt - c0
        split = (part_ptr, split_ptr, j * TILES + tile, kh, parts)
        if remaining <= 8:
            q, fin = _unit(ptrs, unit, 8, W2, split, SPLIT)
        elif remaining <= 16:
            q, fin = _unit(ptrs, unit, 16, W2, split, SPLIT)
        else:
            q, fin = _unit(ptrs, unit, 32, W2, split, SPLIT)
        if not W2:
            # Only the split that ran the epilogue counts the tile done.
            prev_chunk = j * chunks_per_slot + chunk
            have_prev = fin
    if not W2:
        if have_prev != 0:
            _release(chunk_ptr + prev_chunk)


@constexpr_function
def _pow2(x):
    return max(2, 1 << (x - 1).bit_length())  # no size-1 dims


@triton.jit
def _plan(ids_ptr, r, num_routes, hot_ptr, rank, NE: tl.constexpr, RDUP: tl.constexpr):
    # Each route's bank row on this EP8 rank (-1: another's). Row NE + j of rank
    # h + 1 + j copies h's expert hot_ptr[h * RDUP + j] (-1: none). Round j moves its
    # routes there only if that rank's work stays under h's, in two passes so a rank
    # that moved its own copy out may take one in; the busiest rank never gains. Work:
    # routes padded to 32-route chunks (weight passes) + routes (activations, finalize).
    # Plans p run the rounds side by side in rotated (p < RDUP) or reversed order; the
    # least busiest-rank work wins, plan 0 (rounds in order) on ties.
    h = tl.arange(0, 8)
    g = tl.load(ids_ptr + r, mask=r < num_routes, other=-1)
    n = tl.reshape(tl.histogram(tl.maximum(g, 0), 8 * NE, mask=g >= 0), (8, NE))
    work = (n + 31) // 32 * 32 + n
    c = tl.arange(0, _pow2(RDUP))[:, None]
    hot = tl.load(hot_ptr + h * RDUP + c, mask=c < RDUP, other=-1)
    e = tl.arange(0, NE)
    hits = tl.sum(tl.where(e == hot[:, :, None], work, 0), 2)  # [copy j, h]
    k = tl.arange(0, _pow2(2 * RDUP))[:, None]
    p = k % (2 * RDUP)
    zero = (p + h) * 0
    load = zero + tl.sum(work, 1)
    rows = zero + tl.sum((n > 0).to(tl.int32), 1)
    moved = zero  # bit j: h's copy j serves
    for s in tl.static_range(RDUP):
        j = zero + tl.where(p < RDUP, p + s, p - s) % RDUP
        hit = tl.sum(tl.where(c[None, :, :] == j[:, None, :], hits[None, :, :], 0), 1)
        holder, owner = (h + 1 + j) % 8, (h + 7 - j) % 8  # h holds owner's copy
        move = zero
        for _ in tl.static_range(2):
            fits = tl.gather(load, holder, 1) + hit < load
            now = (hit > 0) & (move == 0) & fits & (tl.gather(rows, holder, 1) < NE)
            now = now.to(tl.int32)
            load += tl.gather(now * hit, owner, 1) - now * hit
            rows += tl.gather(now, owner, 1) - now
            move += now
        moved |= move << j
    best = tl.argmin(tl.max(load, 1), 0)
    moved = tl.sum(tl.where(k == best, moved, 0), 0)
    row = tl.where((g >= 0) & (g // NE == rank), g % NE, -1)
    for j in tl.static_range(RDUP):
        on = (moved >> j) & 1
        gid = tl.where(on != 0, h * NE + tl.load(hot_ptr + h * RDUP + j), -2)
        out = tl.sum(tl.where(h == rank, gid, 0), 0)
        into = tl.sum(tl.where((h + 1 + j) % 8 == rank, gid, 0), 0)
        row = tl.where(g == out, -1, tl.where(g == into, NE + j, row))
    return row


@triton.jit(do_not_specialize=["num_routes", "rank"])
def bank_rows_kernel(
    ids_ptr,
    stats_ptr,
    hot_ptr,
    rows_ptr,
    num_routes,
    rank,
    NE: tl.constexpr,
    BLOCK: tl.constexpr,
    RDUP: tl.constexpr,
):
    # moe_prologue_kernel's counting and plan, for experts with their own GEMMs.
    r = tl.arange(0, BLOCK)
    g = tl.load(ids_ptr + r, mask=r < num_routes, other=-1)
    on = tl.load(stats_ptr) != 0
    tl.atomic_add(stats_ptr + 1 + g, 1, mask=(g >= 0) & on, sem="relaxed")
    row = _plan(ids_ptr, r, num_routes, hot_ptr, rank, NE, RDUP)
    tl.store(rows_ptr + r, row, mask=r < num_routes)


@triton.jit(do_not_specialize=["num_routes", "local_start", "chunks_per_slot"])
def route_kernel(
    ids_ptr,
    table_ptr,
    queue_ptr,
    chunk_ptr,
    num_routes,
    local_start,
    chunks_per_slot,
    NE: tl.constexpr,
    BLOCK: tl.constexpr,
    hot_ptr=None,
    rows_ptr=None,
    RDUP: tl.constexpr = 0,
):
    # Program x lists bank row x's routes and zeroes its chunk counters; program 0
    # writes slot table [expert | count | list start], resets the queues.
    tl.extra.cuda.gdc_launch_dependents()
    x = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    if RDUP == 0:
        e = tl.load(ids_ptr + r, mask=r < num_routes, other=-1) - local_start
        local = (e >= 0) & (e < NE)
    else:
        e = _plan(ids_ptr, r, num_routes, hot_ptr, local_start // NE, NE, RDUP)
        local = e >= 0
        if x == 0:  # finalize reads which routes are this rank's
            tl.store(rows_ptr + r, e, mask=r < num_routes)
    NB: tl.constexpr = 2 * NE if RDUP > 0 else NE  # bank rows; at most NE routed
    experts = tl.arange(0, NB)
    counts = tl.histogram(tl.where(local, e, 0), NB, mask=local)
    starts = tl.cumsum(counts, 0) - counts
    mine = (local & (e == x)).to(tl.int32)
    dst = tl.sum(tl.where(experts == x, starts, 0), 0) + tl.cumsum(mine, 0) - mine
    tl.store(table_ptr + 3 * NE + dst, r, mask=mine != 0)
    c = tl.arange(0, BLOCK // 32)
    zeros = tl.zeros([BLOCK // 32], tl.int32)
    ok = (c < chunks_per_slot) & (x < NE)
    tl.store(chunk_ptr + x * chunks_per_slot + c, zeros, mask=ok)
    if x == 0:
        hotter = (counts[None, :] > counts[:, None]) | (
            (counts[None, :] == counts[:, None]) & (experts[None, :] < experts[:, None])
        )
        rank = tl.sum(hotter.to(tl.int32), 1)
        tl.store(table_ptr + rank, experts, mask=rank < NE)
        tl.store(table_ptr + NE + rank, counts, mask=rank < NE)
        tl.store(table_ptr + 2 * NE + rank, starts, mask=rank < NE)
        tl.store(queue_ptr + tl.arange(0, 2), tl.zeros([2], tl.int32))


@triton.jit(do_not_specialize=["num_tokens", "local_start", "eps"])
def finalize_kernel(
    ids_ptr,
    weights_ptr,
    ssq_ptr,
    z_ptr,
    out_ptr,
    num_tokens,
    local_start,
    eps,
    NE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Loads issue together: the PDL tail after W2 is one memory round trip.
    BLOCK_H: tl.constexpr = 256
    pid = tl.program_id(0)
    t = (pid // (HIDDEN // BLOCK_H)) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = (pid % (HIDDEN // BLOCK_H)) * BLOCK_H + tl.arange(0, BLOCK_H)
    k = tl.arange(0, TOP_K)
    route = t[:, None] * TOP_K + k[None, :]
    in_range = (t < num_tokens)[:, None] & (k[None, :] >= 0)
    e = tl.load(ids_ptr + route, mask=in_range, other=-1) - local_start
    local = in_range & (e >= 0) & (e < NE)
    g = tl.load(weights_ptr + route, mask=local, other=0.0)
    tl.extra.cuda.gdc_wait()
    # A PDL launch waits (griddepcontrol.wait) to read out.
    tl.extra.cuda.gdc_launch_dependents()
    tiles = tl.arange(0, W2_TILES)
    ssq_ptrs = ssq_ptr + route[:, :, None] * W2_TILES + tiles[None, None, :]
    part = tl.load(ssq_ptrs, mask=local[:, :, None], other=0.0)
    scale = tl.where(local, g * tl.rsqrt(tl.sum(part, axis=2) / HIDDEN + eps), 0.0)
    z_ptrs = z_ptr + route.to(tl.int64)[:, :, None] * HIDDEN + cols[None, None, :]
    z = tl.load(z_ptrs, mask=local[:, :, None], other=0.0)
    out = tl.sum(scale[:, :, None] * z.to(tl.float32), axis=1)
    out_ptrs = out_ptr + t.to(tl.int64)[:, None] * HIDDEN + cols[None, :]
    tl.store(out_ptrs, out.to(tl.bfloat16), mask=(t < num_tokens)[:, None])


@triton.jit(do_not_specialize=["num_routes", "local_start", "chunks_per_slot"])
def moe_prologue_kernel(
    ids_ptr,
    table_ptr,
    queue_ptr,
    chunk_ptr,
    num_routes,
    local_start,
    chunks_per_slot,
    x_ptr,
    norm_w_ptr,
    out_ptr,
    eps,
    NE: tl.constexpr,
    BLOCK: tl.constexpr,
    D: tl.constexpr,
    stats_ptr=None,
    hot_ptr=None,
    rows_ptr=None,
    RDUP: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    tl.extra.cuda.gdc_wait()  # router (side stream) and pooler done
    if stats_ptr is not None:
        if pid == 0:  # count the call's routes per global expert while [0] is set
            r = tl.arange(0, BLOCK)
            g = tl.load(ids_ptr + r, mask=r < num_routes, other=-1)
            on = tl.load(stats_ptr) != 0
            tl.atomic_add(stats_ptr + 1 + g, 1, mask=(g >= 0) & on, sem="relaxed")
    if pid < NE + RDUP:  # route_kernel's program pid
        route_kernel(
            ids_ptr,
            table_ptr,
            queue_ptr,
            chunk_ptr,
            num_routes,
            local_start,
            chunks_per_slot,
            NE,
            BLOCK,
            hot_ptr,
            rows_ptr,
            RDUP,
        )
    else:
        # W13 may launch now: it waits for this whole grid.
        tl.extra.cuda.gdc_launch_dependents()
        d = (pid - NE - RDUP).to(tl.int64) * D + tl.arange(0, D)
        x = tl.load(x_ptr + d).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        w = tl.load(norm_w_ptr + tl.arange(0, D)).to(tl.float32)
        tl.store(out_ptr + d, (w * (rstd * x)).to(tl.bfloat16))
