# okc: problem=muse_bf16_proj
"""Stable reconstruction of measured per-shape champions; not jointly retimed.
r2: native36 promoted on the H200 lab (f1a2f4e67f464151) M8/M16 winners with
their exact (bm, split) geometry; router M32/M128/M256 stay on the champion.
"""

from typing import TypedDict

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait, gdc_launch_dependents
from triton.tools.tensor_descriptor import TensorDescriptor
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    tma, mbarrier, warpgroup_mma, warpgroup_mma_wait, warpgroup_mma_init,
)


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # BF16 [2304, 8192]
    o: torch.Tensor         # BF16 [8192, 1024]
    pooler: torch.Tensor    # BF16 [4096, 8192]
    unpooler: torch.Tensor  # BF16 [8192, 4096]
    router: torch.Tensor    # FP32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor        # BF16 [m, k]; arbitrary positive strides
    config: Config


@triton.jit
def _roofline_project(
    X, W, Y, P, C,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PAIR: tl.constexpr, SPLIT: tl.constexpr, EXTRA: tl.constexpr,
    STAGES: tl.constexpr,
):
    """TMA slabs, M-grouped tiles, and a nonpolling last-producer reduction.

    Physical weight rows interleave hi/lo for the router. All other weights
    are unchanged BF16. A 64x256 slab is shared by all BK subslabs.
    """
    pid = tl.program_id(0)
    if EXTRA:
        if pid < EXTRA * SPLIT:
            tile = pid // SPLIT
            split = pid % SPLIT
            ns = SPLIT
        else:
            tail = pid - EXTRA * SPLIT
            tile = EXTRA + tail // (SPLIT - 1)
            split = tail % (SPLIT - 1)
            ns = SPLIT - 1
    else:
        tile = pid // SPLIT
        split = pid % SPLIT
        ns = SPLIT
    mt: tl.constexpr = tl.cdiv(M, BM)
    # Neighboring M tiles request the same N/K slabs close together in time.
    pm = tile % mt
    pn = tile // mt
    kt: tl.constexpr = tl.cdiv(K, BK)
    start = split * kt // ns
    end = (split + 1) * kt // ns
    if BM < 64:
        acc = tl.zeros((BN * PAIR, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN * PAIR), tl.float32)
    gdc_wait()
    for kb in tl.range(start, end, num_stages=STAGES):
        wr = (pn * tl.cdiv(K, 256) + kb // (256 // BK)) * (BN * PAIR)
        wc = (kb % (256 // BK)) * BK
        w = W.load([wr, wc])
        a = X.load([pm * BM, kb * BK])
        if BM < 64:
            acc = tl.dot(w, tl.trans(a), acc, input_precision="ieee")
        else:
            acc = tl.dot(a, tl.trans(w), acc, input_precision="ieee")
    gdc_launch_dependents()
    if BM < 64:
        acc = tl.trans(acc)
    if PAIR == 2:
        result = tl.sum(tl.reshape(acc, (BM, BN, 2)), 2)
    else:
        result = acc
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rm = pm * BM + im
    rn = pn * BN + jn
    # Pad output row strides to 16B even for nearby ragged N.
    dest = Y + rm[:, None] * (tl.cdiv(N, 8) * 8) + rn[None, :]
    valid = (rm[:, None] < M) & (rn[None, :] < N)
    if ns == 1:
        tl.store(dest, result.to(Y.dtype.element_ty), valid)
    else:
        loc = im[:, None] * BN + jn[None, :]
        base = tile * SPLIT * BM * BN
        tl.store(P + base + split * BM * BN + loc, result)
        tl.debug_barrier()
        # Only coordination uses integer atomics. FP32 data uses ordinary
        # stores/loads; the acq_rel arrival chain publishes every producer.
        ticket = tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == ns - 1:
            total = tl.zeros((BM, BN), tl.float32)
            for s in tl.range(ns, num_stages=1, loop_unroll_factor=1):
                total += tl.load(P + base + s * BM * BN + loc, cache_modifier=".cg")
            tl.store(dest, total.to(Y.dtype.element_ty), valid)
            tl.debug_barrier()
            tl.atomic_xchg(C + tile, 0, sem="release", scope="gpu")


@triton.jit
def _gemv_one(
    X, W, Y,
    N: tl.constexpr, K: tl.constexpr,
    XSK: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    """One row: stream row-major weights, with independent FP32 lane sums."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk0 = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    gdc_wait()
    for kb in range(tl.cdiv(K, BK)):
        rk = kb * BK + rk0
        xv = tl.load(X + rk * XSK, rk < K, other=0).to(tl.float32)
        wv = tl.load(
            W + rn[:, None] * WSN + rk[None, :] * WSK,
            (rn[:, None] < N) & (rk[None, :] < K), other=0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc = tl.fma(wv, xv[None, :], acc)
    gdc_launch_dependents()
    result = tl.sum(acc, axis=1)
    tl.store(Y + rn, result.to(Y.dtype.element_ty), rn < N)


@triton.jit
def _gemv_staged(
    X, W, Y,
    N: tl.constexpr, K: tl.constexpr,
    XSK: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, PIPE: tl.constexpr,
):
    """One row: stream row-major weights, with independent FP32 lane sums."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk0 = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    gdc_wait()
    for kb in tl.range(tl.cdiv(K, BK), num_stages=PIPE):
        rk = kb * BK + rk0
        xv = tl.load(X + rk * XSK, rk < K, other=0).to(tl.float32)
        wv = tl.load(
            W + rn[:, None] * WSN + rk[None, :] * WSK,
            (rn[:, None] < N) & (rk[None, :] < K), other=0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc = tl.fma(wv, xv[None, :], acc)
    gdc_launch_dependents()
    result = tl.sum(acc, axis=1)
    tl.store(Y + rn, result.to(Y.dtype.element_ty), rn < N)


@triton.jit
def _router_project(
    X, W, Y, Partials, Counters,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    XSM: tl.constexpr, XSK: tl.constexpr, WSK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, PAIR: tl.constexpr,
    USE_TMA: tl.constexpr = False,
):
    """W is [K, full_N * PAIR]. PAIR=2 interleaves router hi and lo.

    Split CTAs never wait. A release/acquire arrival chain elects the last
    producer, which reads every FP32 partial, writes Y, and resets its counter.
    """
    pid = tl.program_id(0)
    tile = pid // SPLIT_K
    split = pid % SPLIT_K
    mt = tl.cdiv(M, BM)
    # Adjacent M tiles reuse the same weights while they are in L2.
    pm = tile % mt
    pn = tile // mt
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rm = pm * BM + im
    rn = pn * BN + jn
    # A router tile has independent FP32 accumulators for both BF16 halves.
    wn = pn * (BN * PAIR) + tl.arange(0, BN * PAIR)
    ki = tl.arange(0, BK)
    steps: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    kbase = split * (steps * BK)
    acc = tl.zeros((BM, BN * PAIR), tl.float32)

    gdc_wait()
    for it in range(steps):
        if USE_TMA:
            # Descriptor bounds supply zeros for odd M and the K tail.
            a = X.load([pm * BM, kbase + it * BK])
            b = W.load([kbase + it * BK, pn * (BN * PAIR)])
        else:
            rk = kbase + it * BK + ki
            a = tl.load(
                X + rm[:, None] * XSM + rk[None, :] * XSK,
                (rm[:, None] < M) & (rk[None, :] < K), other=0,
            )
            b = tl.load(
                W + rk[:, None] * WSK + wn[None, :],
                (rk[:, None] < K) & (wn[None, :] < N * PAIR), other=0,
                cache_modifier=".cg",
            )
        # "ieee" also makes the float32 interpreter validation unambiguous;
        # with the actual BF16 operands this is a native BF16 tensor-core dot.
        acc = tl.dot(a, b, acc, input_precision="ieee")

    gdc_launch_dependents()
    if PAIR == 2:
        result = tl.sum(tl.reshape(acc, (BM, BN, 2)), axis=2)
    else:
        result = acc

    valid = (rm[:, None] < M) & (rn[None, :] < N)
    yp = Y + rm[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(yp, result.to(Y.dtype.element_ty), valid)
    else:
        local = im[:, None] * BN + jn[None, :]
        base = tile * (SPLIT_K * BM * BN)
        # Store padding too: all finalizer loads read initialized FP32 values.
        tl.store(Partials + base + split * (BM * BN) + local, result)
        # Publish the writes from every thread before the scalar arrival RMW.
        tl.debug_barrier()
        ticket = tl.atomic_add(Counters + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLIT_K - 1:
            total = tl.zeros((BM, BN), tl.float32)
            # Stream the reduction rather than keeping S tiles in registers.
            for s in tl.range(0, SPLIT_K, num_stages=1, loop_unroll_factor=1):
                p = tl.load(
                    Partials + base + s * (BM * BN) + local,
                    cache_modifier=".cg",
                )
                total += p
            tl.store(yp, total.to(Y.dtype.element_ty), valid)
            tl.debug_barrier()
            tl.atomic_xchg(Counters + tile, 0, sem="release", scope="gpu")


# Static experiment controls. Change these between H200 checks, never at run time
# in response to inputs/timing. Both reducers retain FP32 partials until the cast.
SKINNY_REDUCTION = "last"  # "last" or "separate"

_STREAM_N = 64
_STREAM_K = 256


@triton.jit
def _skinny_stream(
    X, W, Y, Partials, Counters,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, EXTRA_TILES: tl.constexpr, STAGES: tl.constexpr,
    LAST_CTA: tl.constexpr, PACK_K: tl.constexpr = 0,
):
    """Compute W_tile @ X.T so skinny GEMMs can use m64 Hopper WGMMA.

    W's descriptor is [N_tiles * K_tiles * BN, BK], packed in that order.
    Consecutive K iterations stream adjacent BN*BK slabs, with no N-row stride.
    """
    pid = tl.program_id(0)
    ktiles: tl.constexpr = tl.cdiv(K, BK)
    # Fill one wave with unequal splits when N_tiles does not divide the grid.
    # EXTRA_TILES use SPLIT_K producers; the rest use SPLIT_K-1 producers.
    if EXTRA_TILES:
        if pid < EXTRA_TILES * SPLIT_K:
            tile = pid // SPLIT_K
            split = pid % SPLIT_K
            active_splits = SPLIT_K
            steps = tl.cdiv(ktiles, SPLIT_K)
        else:
            tail = pid - EXTRA_TILES * SPLIT_K
            tile = EXTRA_TILES + tail // (SPLIT_K - 1)
            split = tail % (SPLIT_K - 1)
            active_splits = SPLIT_K - 1
            steps = tl.cdiv(ktiles, SPLIT_K - 1)
    else:
        tile = pid // SPLIT_K
        split = pid % SPLIT_K
        active_splits = SPLIT_K
        steps = tl.cdiv(ktiles, SPLIT_K)
    if PACK_K:
        # Floor boundaries give every producer useful work even for 17-way
        # splits of 32 K slabs (sliced unpooler). No empty trailing partitions.
        first = split * ktiles // active_splits
        steps = (split + 1) * ktiles // active_splits - first
    else:
        first = split * steps
    acc = tl.zeros((BN, BM), tl.float32)

    # Do not enable automatic warp specialization on this K-reduction loop.
    # Triton 3.8's SM90 transformation does not preserve this counter epilogue.
    gdc_wait()
    for it in tl.range(steps, num_stages=STAGES):
        kb = first + it
        if PACK_K:
            # A BK128 descriptor reads halves of the unchanged BK256 pack.
            wr = (tile * tl.cdiv(K, PACK_K) + kb // (PACK_K // BK)) * BN
            wc = (kb % (PACK_K // BK)) * BK
        else:
            wr = (tile * ktiles + kb) * BN
            wc = 0
            if EXTRA_TILES or ktiles % SPLIT_K:
                wr = tl.where(kb < ktiles, wr, W.shape[0])
        w = W.load([wr, wc])
        a = X.load([0, kb * BK])
        # Actual operands are BF16; ieee also makes CPU interpreter checks exact
        # about the intended precision when BF16 values are represented as FP32.
        acc = tl.dot(w, tl.trans(a), acc, input_precision="ieee")

    gdc_launch_dependents()
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rn = tile * BN + jn
    result = tl.trans(acc)
    valid = (im[:, None] < M) & (rn[None, :] < N)
    yp = Y + im[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(yp, result.to(Y.dtype.element_ty), valid)
    else:
        local = im[:, None] * BN + jn[None, :]
        base = tile * (SPLIT_K * BM * BN)
        tl.store(Partials + base + split * (BM * BN) + local, result)
        if LAST_CTA:
            # The same nonpolling publication protocol as the measured router.
            tl.debug_barrier()
            ticket = tl.atomic_add(
                Counters + tile, 1, sem="acq_rel", scope="gpu",
            )
            if ticket == active_splits - 1:
                total = tl.zeros((BM, BN), tl.float32)
                for s in tl.range(
                    active_splits, num_stages=1, loop_unroll_factor=1,
                ):
                    total += tl.load(
                        Partials + base + s * (BM * BN) + local,
                        cache_modifier=".cg",
                    )
                tl.store(yp, total.to(Y.dtype.element_ty), valid)
                tl.debug_barrier()
                tl.atomic_xchg(Counters + tile, 0, sem="release", scope="gpu")


@triton.jit
def _skinny_reduce(
    Partials, Y,
    M: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, SPLIT_K: tl.constexpr,
    EXTRA_TILES: tl.constexpr,
):
    """Optional two-launch control: overwrite scratch, reduce in stream order."""
    tile = tl.program_id(0)
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    local = im[:, None] * BN + jn[None, :]
    base = tile * (SPLIT_K * BM * BN)
    total = tl.zeros((BM, BN), tl.float32)
    active_splits = SPLIT_K
    if EXTRA_TILES:
        active_splits = tl.where(tile < EXTRA_TILES, SPLIT_K, SPLIT_K - 1)
    gdc_wait()
    for s in tl.range(active_splits, num_stages=1, loop_unroll_factor=1):
        total += tl.load(Partials + base + s * (BM * BN) + local)
    gdc_launch_dependents()
    rn = tile * BN + jn
    tl.store(
        Y + im[:, None] * N + rn[None, :], total.to(Y.dtype.element_ty),
        (im[:, None] < M) & (rn[None, :] < N),
    )


@gluon.jit
def _ws_load(
    X, W, wb, xb, ready, empty, tile, kstart, steps,
    K: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, DEPTH: gl.constexpr,
):
    """One producer warp; TMA alone writes the shared operand buffers."""
    for i in range(steps):
        slot = i % DEPTH
        phase = (i // DEPTH) & 1
        # An empty barrier starts with phase 1 complete. Each buffer becomes
        # available again only after its WGMMA readers have finished.
        mbarrier.wait(empty.index(slot), phase ^ 1)
        kb = kstart + i
        # Reuse v2's exact [N_tile, K_tile256, 64, 256] BF16 storage.
        # A BK=128/64 stage selects one half/quarter of the same packed slab.
        wr = (tile // (64 // BN) * gl.cdiv(K, 256) + kb // (256 // BK)) * 64
        wr += (tile % (64 // BN)) * BN
        wc = (kb % (256 // BK)) * BK
        wr = gl.where(kb < gl.cdiv(K, BK), wr, W.shape[0])
        mbarrier.expect(ready.index(slot), W.block_type.nbytes + X.block_type.nbytes)
        tma.async_load(W, [wr, wc], ready.index(slot), wb.index(slot))
        tma.async_load(X, [0, kb * BK], ready.index(slot), xb.index(slot))

@gluon.jit
def _ws_compute(
    wb, xb, ready, empty, steps,
    BM: gl.constexpr, BN: gl.constexpr, DEPTH: gl.constexpr,
):
    if BM >= 64:
        # Native output orientation avoids transposing a large accumulator.
        layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[gl.num_warps(), 1], instr_shape=[16, BN, 16],
        )
        acc = warpgroup_mma_init(gl.zeros((BM, BN), gl.float32, layout))
    else:
        # Skinny inputs need W @ X.T to satisfy WGMMA's 64-row instruction.
        layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, gl.num_warps() // 4], instr_shape=[16, BM, 16],
        )
        acc = warpgroup_mma_init(gl.zeros((BN, BM), gl.float32, layout))
    for i in range(steps):
        slot = i % DEPTH
        phase = (i // DEPTH) & 1
        mbarrier.wait(ready.index(slot), phase)
        if BM >= 64:
            acc = warpgroup_mma(
                xb.index(slot), wb.index(slot).permute((1, 0)), acc, is_async=True,
            )
        else:
            acc = warpgroup_mma(
                wb.index(slot), xb.index(slot).permute((1, 0)), acc, is_async=True,
            )
        value = warpgroup_mma_wait(0, deps=(acc,))
        acc = warpgroup_mma_init(value)
        # The async WGMMA shared reads have completed before releasing the slot.
        mbarrier.arrive(empty.index(slot), count=1)
    return warpgroup_mma_wait(0, deps=(acc,))

@gluon.jit
def _ws_project(
    X, W, Y, P, C,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, DEPTH: gl.constexpr,
    SPLIT: gl.constexpr, EXTRA: gl.constexpr, LAST_CTA: gl.constexpr = True,
):
    pid = gl.program_id(0)
    if EXTRA:
        if pid < EXTRA * SPLIT:
            tile = pid // SPLIT
            split = pid % SPLIT
            ns = SPLIT
            steps = gl.cdiv(gl.cdiv(K, BK), SPLIT)
        else:
            tail = pid - EXTRA * SPLIT
            tile = EXTRA + tail // (SPLIT - 1)
            split = tail % (SPLIT - 1)
            ns = SPLIT - 1
            steps = gl.cdiv(gl.cdiv(K, BK), SPLIT - 1)
    else:
        tile = pid // SPLIT
        split = pid % SPLIT
        ns = SPLIT
        steps = gl.cdiv(gl.cdiv(K, BK), SPLIT)
    wb = gl.allocate_shared_memory(W.dtype, [DEPTH, BN, BK], W.layout)
    xb = gl.allocate_shared_memory(X.dtype, [DEPTH, BM, BK], X.layout)
    ready = gl.allocate_shared_memory(gl.int64, [DEPTH, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [DEPTH, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(DEPTH):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(empty.index(i), count=1)
    # The default partition waits before the producer can issue any input TMA.
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1,
    )
    acc = gl.warp_specialize([
        (_ws_compute, (wb, xb, ready, empty, steps, BM, BN, DEPTH)),
        (_ws_load, (X, W, wb, xb, ready, empty, tile, split * steps, steps, K, BN, BK, DEPTH)),
    ], [1], [24])
    # The join precedes all global stores and counters. Only the default
    # compute partition executes the reduction, exactly once per producer CTA.
    for i in gl.static_range(DEPTH):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(empty.index(i))
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
        is_pure=False, pack=1,
    )
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [gl.num_warps(), 1], [1, 0])
    if BM < 64:
        acc = gl.permute(acc, (1, 0))
    result = gl.convert_layout(acc, layout)
    jn = gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    rn = tile * BN + jn
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    dest = Y + rm[:, None] * N + rn[None, :]
    mask = (rn[None, :] < N) & (rm[:, None] < M)
    if SPLIT == 1:
        gl.store(dest, result.to(Y.dtype.element_ty), mask)
    else:
        loc = rm[:, None] * BN + jn[None, :]
        base = tile * SPLIT * BN * BM
        gl.store(P + base + split * BN * BM + loc, result)
        if LAST_CTA:
            gl.barrier()
            ticket = gl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu")
            if ticket == ns - 1:
                total = gl.full((BM, BN), 0, gl.float32, layout)
                for s in range(ns):
                    total += gl.load(P + base + s * BN * BM + loc, cache_modifier=".cg")
                gl.store(dest, total.to(Y.dtype.element_ty), mask)
                gl.barrier()
                gl.atomic_xchg(C + tile, 0, sem="release", scope="gpu")


@gluon.jit
def _ws_compute_overlap(
    wb, xb, ready, empty, steps,
    BM: gl.constexpr, BN: gl.constexpr, DEPTH: gl.constexpr,
):
    if BM >= 64:
        # Native output orientation avoids transposing a large accumulator.
        layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[gl.num_warps(), 1], instr_shape=[16, BN, 16],
        )
        acc = warpgroup_mma_init(gl.zeros((BM, BN), gl.float32, layout))
    else:
        # Skinny inputs need W @ X.T to satisfy WGMMA's 64-row instruction.
        layout: gl.constexpr = gl.NVMMADistributedLayout(
            version=[3, 0], warps_per_cta=[4, gl.num_warps() // 4], instr_shape=[16, BM, 16],
        )
        acc = warpgroup_mma_init(gl.zeros((BN, BM), gl.float32, layout))
    gl.static_assert(DEPTH >= 2)
    for i in range(steps):
        slot = i % DEPTH
        phase = (i // DEPTH) & 1
        mbarrier.wait(ready.index(slot), phase)
        if BM >= 64:
            acc = warpgroup_mma(xb.index(slot), wb.index(slot).permute((1, 0)),
                                acc, is_async=True)
        else:
            acc = warpgroup_mma(wb.index(slot), xb.index(slot).permute((1, 0)),
                                acc, is_async=True)
        value = warpgroup_mma_wait(1, deps=(acc,))
        acc = warpgroup_mma_init(value)
        if i > 0:
            mbarrier.arrive(empty.index((i - 1) % DEPTH), count=1)
    result = warpgroup_mma_wait(0, deps=(acc,))
    mbarrier.arrive(empty.index((steps - 1) % DEPTH), count=1)
    return result

@gluon.jit
def _ws_project_overlap(
    X, W, Y, P, C,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, DEPTH: gl.constexpr,
    SPLIT: gl.constexpr, EXTRA: gl.constexpr, LAST_CTA: gl.constexpr = True,
):
    pid = gl.program_id(0)
    if EXTRA:
        if pid < EXTRA * SPLIT:
            tile = pid // SPLIT
            split = pid % SPLIT
            ns = SPLIT
            steps = gl.cdiv(gl.cdiv(K, BK), SPLIT)
        else:
            tail = pid - EXTRA * SPLIT
            tile = EXTRA + tail // (SPLIT - 1)
            split = tail % (SPLIT - 1)
            ns = SPLIT - 1
            steps = gl.cdiv(gl.cdiv(K, BK), SPLIT - 1)
    else:
        tile = pid // SPLIT
        split = pid % SPLIT
        ns = SPLIT
        steps = gl.cdiv(gl.cdiv(K, BK), SPLIT)
    wb = gl.allocate_shared_memory(W.dtype, [DEPTH, BN, BK], W.layout)
    xb = gl.allocate_shared_memory(X.dtype, [DEPTH, BM, BK], X.layout)
    ready = gl.allocate_shared_memory(gl.int64, [DEPTH, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [DEPTH, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(DEPTH):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(empty.index(i), count=1)
    # The default partition waits before the producer can issue any input TMA.
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // dummy $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1,
    )
    acc = gl.warp_specialize([
        (_ws_compute_overlap, (wb, xb, ready, empty, steps, BM, BN, DEPTH)),
        (_ws_load, (X, W, wb, xb, ready, empty, tile, split * steps, steps, K, BN, BK, DEPTH)),
    ], [1], [24])
    # The join precedes all global stores and counters. Only the default
    # compute partition executes the reduction, exactly once per producer CTA.
    for i in gl.static_range(DEPTH):
        mbarrier.invalidate(ready.index(i))
        mbarrier.invalidate(empty.index(i))
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=gl.int32,
        is_pure=False, pack=1,
    )
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [gl.num_warps(), 1], [1, 0])
    if BM < 64:
        acc = gl.permute(acc, (1, 0))
    result = gl.convert_layout(acc, layout)
    jn = gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    rn = tile * BN + jn
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    dest = Y + rm[:, None] * N + rn[None, :]
    mask = (rn[None, :] < N) & (rm[:, None] < M)
    if SPLIT == 1:
        gl.store(dest, result.to(Y.dtype.element_ty), mask)
    else:
        loc = rm[:, None] * BN + jn[None, :]
        base = tile * SPLIT * BN * BM
        gl.store(P + base + split * BN * BM + loc, result)
        if LAST_CTA:
            gl.barrier()
            ticket = gl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu")
            if ticket == ns - 1:
                total = gl.full((BM, BN), 0, gl.float32, layout)
                for s in range(ns):
                    total += gl.load(P + base + s * BN * BM + loc, cache_modifier=".cg")
                gl.store(dest, total.to(Y.dtype.element_ty), mask)
                gl.barrier()
                gl.atomic_xchg(C + tile, 0, sem="release", scope="gpu")


_GEMV = {
    "qkv_gate": (4, 2048, 4),
    "o": (8, 256, 4),
    "pooler": (4, 2048, 4),
    "unpooler": (2, 1024, 4),
    "router": (1, 2048, 4),
}


def _skinny_tiles(m, n, k):
    """One M tile; 132 qkv producers, otherwise the measured <=4-split geometry."""
    bm = 16 if m <= 16 else 32
    bn, bk = _STREAM_N, _STREAM_K
    tiles = triton.cdiv(n, bn)
    # Keep at least four K slabs per producer, including short/nearby K values.
    cap = min(4, max(1, triton.cdiv(k, bk) // 4))
    uniform = min(cap, triton.cdiv(128, tiles))
    if tiles * uniform <= 132:  # H200: permit a full wave on nearby N values.
        base, extra = uniform, 0
    else:
        base = max(1, min(cap, 128 // tiles))
        extra = min(tiles, max(0, 128 - tiles * base)) if base < cap else 0
    if m in (8, 16, 32) and n == 2304 and k == 8192:
        # 24 tiles x 4 + 12 tiles x 3 = 132 producer CTAs on H200.
        base, extra = 3, 24
    split = base + (extra > 0)
    steps = triton.cdiv(triton.cdiv(k, bk), split)
    stages = min(5 if bm == 16 else 4, steps)
    return bm, bn, bk, split, extra, 4, stages


def _router_tiles(m, n):
    """Keep the measured hi/lo router configurations unchanged."""
    if m <= 32:
        return (16 if m <= 16 else 32), 16, 128, 16, 4, 3
    tiles = triton.cdiv(m, 64) * triton.cdiv(n, 32)
    split = min(16, triton.next_power_of_2(triton.cdiv(256, tiles)))
    if m > 1024:
        split = 1
    return 64, 32, 64, split, 4, 3


def _tma_compatible(x):
    return (
        x.stride(1) == 1 and x.stride(0) >= x.shape[1]
        and x.stride(0) % 8 == 0 and x.storage_offset() % 8 == 0
    )


def _prepare_v7(weights: Weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    for name, w in list(state.items()):
        if name == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            packed = torch.stack((hi.t(), lo.t()), dim=-1).contiguous()
            packed = packed.view(w.shape[1], 2 * w.shape[0])
            state["router_packed"] = packed
            if packed.stride(0) % 8 == 0:
                state["router_tma"] = TensorDescriptor.from_tensor(packed, [64, 64])
            state["router_counters"] = torch.zeros(
                (16 * triton.cdiv(w.shape[0], 16),),
                dtype=torch.int32, device=w.device,
            )
            continue

        # Lossless BF16 permutation, with zeros only in the dimension padding.
        n, k = w.shape
        nt, kt = triton.cdiv(n, _STREAM_N), triton.cdiv(k, _STREAM_K)
        if n != nt * _STREAM_N or k != kt * _STREAM_K:
            padded = torch.zeros(
                (nt * _STREAM_N, kt * _STREAM_K), dtype=w.dtype, device=w.device,
            )
            padded[:n, :k].copy_(w)
        else:
            padded = w
        packed = (
            padded.view(nt, _STREAM_N, kt, _STREAM_K)
            .permute(0, 2, 1, 3).contiguous().view(-1, _STREAM_K)
        )
        state[name + "_stream"] = TensorDescriptor.from_tensor(
            packed, [_STREAM_N, _STREAM_K],
        )
        state[name + "_counters"] = torch.zeros(
            (nt,),
            dtype=torch.int32, device=w.device,
        )
        if name == "pooler":
            # The measured v3 path reuses the same lossless v2 weight pack.
            state[name + "_ws64x128"] = GluonDescriptor.from_tensor(
                packed, [64, 128],
                gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
            )
            state[name + "_ws_counters"] = torch.zeros(
                (2 * nt,), dtype=torch.int32, device=w.device,
            )
    return state


def _run_router(x, state, n):
    m, k = x.shape
    bm, bn, bk, split, warps, stages = _router_tiles(m, n)
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    w = state["router_packed"]
    use_tma = m > 64 and _tma_compatible(x) and "router_tma" in state
    if use_tma:
        a_arg = TensorDescriptor.from_tensor(x, [bm, bk])
        b_arg = state["router_tma"]
    else:
        a_arg, b_arg = x, w
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    partials = (
        torch.empty((tiles * split * bm * bn,), dtype=torch.float32, device=x.device)
        if split > 1 else out
    )
    _router_project[(tiles * split,)](
        a_arg, b_arg, out, partials, state["router_counters"], m, n, k,
        x.stride(0), x.stride(1), w.stride(0), bm, bn, bk, split, 2,
        USE_TMA=use_tma, num_warps=warps, num_stages=stages, launch_pdl=True,
    )
    return out


def _ws_tiles(m, n, k, choice):
    # BM spans all M, including nearby tails. BN divides the 64-row v2 pack.
    bm = max(16, triton.next_power_of_2(m))
    # BN=32 can eliminate pooler split-K, but doubles repeated X traffic.
    # Keep it as a measured alternative in the external graph tuner.
    bn = choice.get("bn", 64)
    bk = choice.get("bk", 256 if m <= 32 else 128)
    tiles = triton.cdiv(n, bn)
    target = choice.get("ctas", 128)
    cap = min(8 if target > 132 else 4, max(1, triton.cdiv(k, bk) // 4))
    uniform = min(cap, triton.cdiv(target, tiles))
    if tiles * uniform <= target + 4:
        split, extra = uniform, 0
    else:
        base = max(1, min(cap, target // tiles))
        extra = min(tiles, max(0, target - tiles * base)) if base < cap else 0
        split = base + (extra > 0)
    split = choice.get("split", split)
    extra = choice.get("extra", extra)
    # One H200 shared-memory allocation: 2*(BM+BN)*BK*depth plus barriers.
    depth = min(5, 229376 // (2 * (bm + bn) * bk))
    depth = min(depth, triton.cdiv(triton.cdiv(k, bk), split))
    depth = choice.get("depth", depth)
    warps = choice.get("warps", 8 if m > 128 else 4)
    return bm, bn, bk, split, extra, warps, depth

def _run_ws(x, state, layer, n, choice):
    m, k = x.shape
    bm, bn, bk, split, extra, warps, depth = _ws_tiles(m, n, k, choice)
    tiles = triton.cdiv(n, bn)
    producers = tiles * (split - 1) + extra if extra else tiles * split
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    partials = (
        torch.empty((tiles * split * bm * bn,), dtype=torch.float32, device=x.device)
        if split > 1 else out
    )
    desc_key = layer + "_ws" + str(bn) + "x" + str(bk)
    wdesc = state[desc_key]
    xdesc = GluonDescriptor.from_tensor(
        x, [bm, bk], gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
    )
    ws_kernel = _ws_project_overlap if choice.get("overlap", False) else _ws_project
    ws_kernel[(producers,)](
        xdesc, wdesc, out, partials,
        state[layer + "_ws_counters"], m, n, k, bm, bn, bk, depth, split, extra,
        LAST_CTA=choice.get("reduction", "last") == "last",
        num_warps=warps, num_stages=1, maxnreg=96 if warps == 8 else 128,
        launch_pdl=True,
    )
    if split > 1 and choice.get("reduction", "last") == "separate":
        _skinny_reduce[(tiles,)](
            partials, out, m, n, bm, bn, split, extra, num_warps=4, num_stages=1,
            launch_pdl=True,
        )
    return out


def _kernel_best(data: Inputs, state):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m, k = x.shape
    if m == 1:
        w = state[layer]
        out = torch.empty(
            (m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16,
            device=x.device,
        )
        bn, bk, warps = _GEMV[layer]
        _gemv_one[(triton.cdiv(n, bn),)](
            x, w, out, n, k, x.stride(1), w.stride(0), w.stride(1),
            bn, bk, num_warps=warps, num_stages=1, launch_pdl=True,
        )
        return out

    if layer == "router":
        if m == 256 and n == state[layer].shape[0] and _tma_compatible(x):
            return state["router_plan256"](x)
        if 64 < m <= 128 and n == state[layer].shape[0] and _tma_compatible(x):
            return _run_router_roof(x, state, n)
        return _run_router(x, state, n)

    # The m=128 pooler winner (cand5/v4) uses this identical v3 WS path.
    # Apply its geometry throughout the nearby 65..128 token band.
    if (
        layer == "pooler" and 64 < m <= 128
        and n == state[layer].shape[0] and n >= 2048 and k >= 1024
        and _tma_compatible(x)
    ):
        return _run_ws(x, state, layer, n, {})

    # Preserve v14's fallback for large M and descriptor-incompatible views.
    if not (m <= 32 and n >= 2048 and k >= 1024 and _tma_compatible(x)):
        return x @ state[layer][:n].T

    return _run_skinny(x, state, layer, n, SKINNY_REDUCTION == "last")


def _run_skinny(x, state, layer, n, last_cta):
    m, k = x.shape
    bm, bn, bk, split, extra, warps, stages = _skinny_tiles(m, n, k)
    tiles = triton.cdiv(n, bn)
    producers = tiles * (split - 1) + extra if extra else tiles * split
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    # Each active partial is overwritten before use; calls serialize on stream.
    partials = state["skinny_partials"] if split > 1 else out
    desc = state[layer + "_stream"]
    _skinny_stream[(producers,)](
        TensorDescriptor.from_tensor(x, [bm, bk]), desc,
        out, partials, state[layer + "_counters"], m, n, k,
        bm, bn, bk, split, extra, stages, last_cta,
        PACK_K=0,
        num_warps=warps, num_stages=stages, launch_pdl=True,
    )
    if split > 1 and not last_cta:
        _skinny_reduce[(tiles,)](
            partials, out, m, n, bm, bn, split, extra,
            num_warps=4, num_stages=1, launch_pdl=True,
        )
    return out


# Native API adapters: DeepGEMM SGL fork cbe1727eacd9ad704795584ce1421dd1f5a8d67e.
# DeepSeek MIT / SGLang fork: public APIs only; no library source is embedded.
import importlib
import sys


def _lib_log(message):
    print("MUSE_BF16 " + message, file=sys.stderr, flush=True)


class _DeepGemmPlan:
    """Use public config APIs transactionally; never change another caller's math.

    cbe1727's plain BF16 API falls back to cuBLASLt at full SM count unless
    deterministic native execution is requested. Configuration is host metadata;
    finally restores it after enqueue/capture, including on compile failure.
    The exact SM90 BF16 implementation waits before its first TMA input read.
    Public set_pdl(True) enables the DeepJIT programmatic launch attribute.
    """

    def __init__(self, dg, w, sms, *, native=False, grouped=False, cublaslt=False):
        self.dg, self.w, self.sms = dg, w, sms
        self.native, self.grouped = native, grouped
        self.cublaslt = cublaslt
        # cand13's winning one-group pooler used the public default, "nk".
        self.compiled_dims = "nk" if grouped else "mnk"
        self.name = (f"deep_gemm.{'grouped' if grouped else 'native' if native else 'plain'}.sm{sms}"
                     f".{self.compiled_dims}.pdl1")
        if cublaslt:
            # The public cuBLASLt path bypasses DeepJIT's launch options.
            # set_pdl(True) is requested below, not a promise of cuBLAS PDL.
            self.name = "deep_gemm.cublaslt.direct.sm132"
        self.indices = None
        self.grouped_w = w.unsqueeze(0) if grouped else None

    def __call__(self, x):
        dg = self.dg
        out = torch.empty((x.shape[0], self.w.shape[0]), dtype=torch.bfloat16, device=x.device)
        saved_sms = dg.get_num_sms()
        pdl_api = callable(getattr(dg, "get_pdl", None)) and callable(getattr(dg, "set_pdl", None))
        saved_pdl = dg.get_pdl() if pdl_api else None
        saved_deterministic = dg.get_deterministic_algorithms() if self.native else None
        try:
            dg.set_num_sms(self.sms)
            if pdl_api:
                dg.set_pdl(True)
            if self.native:
                dg.use_deterministic_algorithms(True)
            if self.cublaslt:
                dg.cublaslt_gemm_nt(x, self.w, out)
            elif self.grouped:
                dg.m_grouped_bf16_gemm_nt_contiguous(
                    x, self.grouped_w, out, self.indices, compiled_dims=self.compiled_dims,
                )
            else:
                dg.bf16_gemm_nt(x, self.w, out, compiled_dims="mnk")
        finally:
            if self.native:
                dg.use_deterministic_algorithms(saved_deterministic)
            if pdl_api:
                dg.set_pdl(saved_pdl)
            dg.set_num_sms(saved_sms)
        return out


# Columns: qkv_gate, o, pooler, unpooler, router. The minimum-time source
# candidates are recorded in NOTES_codex.md. Identical implementations share
# one path instead of importing candidate files or any saved measurements.
_KNOWN_PATHS = {
    1: ("gemv3", "gemv", "gemv", "gemv", "gemv"),
    8: ("skinny", "skinny", "skinny", "separate", "router"),
    16: ("skinny", "skinny", "skinny", "skinny", "router"),
    32: ("skinny", "skinny", "separate", "skinny", "router"),
    128: ("native128", "torch", "native128", "torch", "roof128"),
    256: ("torch", "torch", "grouped132", "torch", "roof256"),
}
_LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")


def _prepare_target_layouts(state):
    # Exactly the permitted router BF16 hi+lo pair, now as adjacent N rows.
    rows = state["router_packed"].T.contiguous()
    state["router_rows"] = rows
    n, k = rows.shape
    nt, kt = triton.cdiv(n, 64), triton.cdiv(k, 256)
    if n != nt * 64 or k != kt * 256:
        padded = torch.zeros((nt * 64, kt * 256), dtype=rows.dtype, device=rows.device)
        padded[:n, :k].copy_(rows)
        rows = padded
    packed = (rows.view(nt, 64, kt, 256).permute(0, 2, 1, 3)
              .contiguous().view(-1, 256))
    state["router_roof"] = {
        bk: TensorDescriptor.from_tensor(packed, [64, bk]) for bk in (128, 256)
    }


class _RouterRoofPlan:
    def __init__(self, state, bm, bk):
        self.w = state["router"]
        self.desc = state["router_roof"][bk]
        self.counters = state["router_counters"]
        self.bm, self.bk = bm, bk
        self.name = f"router.roof.{bm}x32x{bk}.pdl1"

    def __call__(self, x):
        m, k = x.shape
        n, bm, bk = self.w.shape[0], self.bm, self.bk
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, 32)
        cap = max(1, triton.cdiv(k, bk) // 2)
        base = max(1, min(cap, 128 // tiles))
        extra = min(tiles, max(0, 128 - tiles * base)) if base < cap else 0
        split = base + (extra > 0)
        producers = tiles * (split - 1) + extra if extra else tiles * split
        stages = min(3, max(1, triton.cdiv(k, bk) // split))
        out = torch.empty((m, triton.cdiv(n, 8) * 8), dtype=torch.float32, device=x.device)[:, :n]
        partials = (torch.empty(tiles * split * bm * 32, dtype=torch.float32, device=x.device)
                    if split > 1 else out)
        _roofline_project[(producers,)](
            TensorDescriptor.from_tensor(x, [bm, bk]), self.desc, out, partials, self.counters,
            m, n, k, bm, 32, bk, 2, split, extra, stages,
            num_warps=4, num_stages=stages, launch_pdl=True,
        )
        return out


def _run_router_roof(x, state, n):
    return _RouterRoofPlan(state, 64, 128)(x)


class _SkinnyPlan:
    def __init__(self, state, layer, n, last_cta):
        self.state, self.layer, self.n, self.last_cta = state, layer, n, last_cta
        self.name = "skinny." + ("last" if last_cta else "separate") + ".pdl1"

    def __call__(self, x):
        return _run_skinny(x, self.state, self.layer, self.n, self.last_cta)


def _prepare_scratch(state):
    capacity = 0
    for layer in _LAYERS[:-1]:
        w = state[layer]
        for m in (8, 16, 32):
            n = min(1024, w.shape[0]) if layer == "unpooler" and m == 8 else w.shape[0]
            bm, bn, bk, split, extra, warps, stages = _skinny_tiles(m, n, w.shape[1])
            capacity = max(capacity, triton.cdiv(n, bn) * split * bm * bn)
    device = state["qkv_gate"].device
    state["skinny_partials"] = torch.empty(capacity, dtype=torch.float32, device=device)
    state["router_plan256"] = _RouterRoofPlan(state, 64, 256)


def _has_api(dg, names):
    return dg is not None and all(callable(getattr(dg, name, None)) for name in names)


_DG_CONFIG = ("get_num_sms", "set_num_sms", "get_pdl", "set_pdl")
_DG_NATIVE = _DG_CONFIG + ("bf16_gemm_nt", "get_deterministic_algorithms",
                            "use_deterministic_algorithms")


def _seed_measured_libraries(state, dg):
    # These are v14's actual measured selections, not a timed search.
    for layer, m in (("qkv_gate", 128), ("pooler", 128), ("pooler", 256)):
        grouped = m == 256
        required = (_DG_CONFIG + ("m_grouped_bf16_gemm_nt_contiguous",)
                    if grouped else _DG_NATIVE)
        if not _has_api(dg, required):
            continue
        w = state[layer]
        plan = _DeepGemmPlan(dg, w, 132 if grouped else 128,
                             native=not grouped, grouped=grouped)
        if grouped:
            plan.indices = torch.zeros(m, dtype=torch.int32, device=w.device)
        state["library_plans"][(layer, m, *w.shape)] = plan


class _GemvPlan:
    def __init__(self, state, layer, stages):
        n = min(1024, state[layer].shape[0]) if layer == "unpooler" else state[layer].shape[0]
        self.w, self.layer, self.stages = state[layer][:n], layer, stages
        self.name = f"gemv.loop_stages{stages}.pdl1"

    def __call__(self, x):
        n, k = self.w.shape
        bn, bk, warps = _GEMV[self.layer]
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        _gemv_staged[(triton.cdiv(n, bn),)](
            x, self.w, out, n, k, x.stride(1), self.w.stride(0), self.w.stride(1),
            bn, bk, self.stages, num_warps=warps, num_stages=self.stages, launch_pdl=True,
        )
        return out


class _TorchPlan:
    name = "torch"

    def __init__(self, w):
        self.w = w

    def __call__(self, x):
        return x @ self.w.T


# Static skinny paths: only unpooler M8 and pooler M32 use two launches.
# Split=1 has no reduction; last/separate are identical for those direct paths.
_SKINNY_CASES = tuple((layer, m) for m in (8, 16, 32) for layer in _LAYERS[:-1])


def _seed_skinny_plans(state):
    for layer, m in _SKINNY_CASES:
        w = state[layer]
        n = min(1024, w.shape[0]) if layer == "unpooler" and m == 8 else w.shape[0]
        last = _KNOWN_PATHS[m][_LAYERS.index(layer)] != "separate"
        state["library_plans"][(layer, m, n, w.shape[1])] = _SkinnyPlan(state, layer, n, last)


def _known_name(state, layer, m, n, k):
    plan = state["library_plans"].get((layer, m, n, k))
    if isinstance(plan, _SkinnyPlan) and _skinny_tiles(m, n, k)[3] == 1:
        return "skinny.direct.pdl1"
    if plan is not None:
        return plan.name
    if m == 1:
        return "gemv.pdl1"
    if layer == "router":
        return ("router.roof.64x32x256.pdl1" if m == 256 else
                "router.roof.64x32x128.pdl1" if m == 128 else "router.pdl1")
    if m <= 32:
        return "torch" if layer == "unpooler" and m == 8 else "skinny.last.pdl1"
    return "ws.pdl1" if layer == "pooler" and m == 128 else "torch"


def _prepare_libraries(state):
    device = state["qkv_gate"].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return
    dg = None
    try:
        dg = importlib.import_module("deep_gemm")
    except Exception as exc:
        _lib_log(f"DeepGEMM unavailable: {type(exc).__name__}")
    _seed_measured_libraries(state, dg)


def _prepare_base(weights: Weights):
    state = _prepare_v7(weights)
    _prepare_target_layouts(state)
    _prepare_scratch(state)
    state["library_plans"] = {}
    w = state["qkv_gate"]
    state["library_plans"][("qkv_gate", 1, *w.shape)] = _GemvPlan(state, "qkv_gate", 3)
    _seed_skinny_plans(state)
    for m, paths in _KNOWN_PATHS.items():
        for layer, path in zip(_LAYERS, paths):
            if path == "torch":
                w = state[layer]
                state["library_plans"][(layer, m, *w.shape)] = _TorchPlan(w)
    _prepare_libraries(state)
    active = []
    for m in _KNOWN_PATHS:
        for layer in _LAYERS:
            n, k = state[layer].shape
            if layer == "unpooler" and m <= 8:
                n = min(1024, n)
            active.append(f"{layer}/M{m}=" + _known_name(state, layer, m, n, k))
    return state


def _base_kernel(data: Inputs, state):
    x, cfg = data["x"], data["config"]
    layer, m, n, k = cfg["layer"], x.shape[0], cfg["n"], x.shape[1]
    plan = state["library_plans"].get((layer, m, n, k))
    if isinstance(plan, _DeepGemmPlan) and x.is_contiguous() and x.data_ptr() % 256 == 0:
        return plan(x)
    if isinstance(plan, (_GemvPlan, _TorchPlan)):
        return plan(x)
    if isinstance(plan, _SkinnyPlan) and _tma_compatible(x):
        return plan(x)
    return _kernel_best(data, state)


# Exact historical winning definitions; only function identifiers are renamed.

# Source: cand3.py, _gemv_one.
@triton.jit
def _gemv_original(
    X, W, Y,
    N: tl.constexpr, K: tl.constexpr,
    XSK: tl.constexpr, WSN: tl.constexpr, WSK: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    """One row: stream row-major weights, with independent FP32 lane sums."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rk0 = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for kb in range(tl.cdiv(K, BK)):
        rk = kb * BK + rk0
        xv = tl.load(X + rk * XSK, rk < K, other=0).to(tl.float32)
        wv = tl.load(
            W + rn[:, None] * WSN + rk[None, :] * WSK,
            (rn[:, None] < N) & (rk[None, :] < K), other=0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc = tl.fma(wv, xv[None, :], acc)
    result = tl.sum(acc, axis=1)
    tl.store(Y + rn, result.to(Y.dtype.element_ty), rn < N)

# Source: cand3.py, _router_project.
@triton.jit
def _router_original(
    X, W, Y, Partials, Counters,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    XSM: tl.constexpr, XSK: tl.constexpr, WSK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, PAIR: tl.constexpr,
    USE_TMA: tl.constexpr = False,
):
    """W is [K, full_N * PAIR]. PAIR=2 interleaves router hi and lo.

    Split CTAs never wait. A release/acquire arrival chain elects the last
    producer, which reads every FP32 partial, writes Y, and resets its counter.
    """
    pid = tl.program_id(0)
    tile = pid // SPLIT_K
    split = pid % SPLIT_K
    mt = tl.cdiv(M, BM)
    # Adjacent M tiles reuse the same weights while they are in L2.
    pm = tile % mt
    pn = tile // mt
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rm = pm * BM + im
    rn = pn * BN + jn
    # A router tile has independent FP32 accumulators for both BF16 halves.
    wn = pn * (BN * PAIR) + tl.arange(0, BN * PAIR)
    ki = tl.arange(0, BK)
    steps: tl.constexpr = tl.cdiv(K, BK * SPLIT_K)
    kbase = split * (steps * BK)
    acc = tl.zeros((BM, BN * PAIR), tl.float32)

    for it in range(steps):
        if USE_TMA:
            # Descriptor bounds supply zeros for odd M and the K tail.
            a = X.load([pm * BM, kbase + it * BK])
            b = W.load([kbase + it * BK, pn * (BN * PAIR)])
        else:
            rk = kbase + it * BK + ki
            a = tl.load(
                X + rm[:, None] * XSM + rk[None, :] * XSK,
                (rm[:, None] < M) & (rk[None, :] < K), other=0,
            )
            b = tl.load(
                W + rk[:, None] * WSK + wn[None, :],
                (rk[:, None] < K) & (wn[None, :] < N * PAIR), other=0,
                cache_modifier=".cg",
            )
        # "ieee" also makes the float32 interpreter validation unambiguous;
        # with the actual BF16 operands this is a native BF16 tensor-core dot.
        acc = tl.dot(a, b, acc, input_precision="ieee")

    if PAIR == 2:
        result = tl.sum(tl.reshape(acc, (BM, BN, 2)), axis=2)
    else:
        result = acc

    valid = (rm[:, None] < M) & (rn[None, :] < N)
    yp = Y + rm[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(yp, result.to(Y.dtype.element_ty), valid)
    else:
        local = im[:, None] * BN + jn[None, :]
        base = tile * (SPLIT_K * BM * BN)
        # Store padding too: all finalizer loads read initialized FP32 values.
        tl.store(Partials + base + split * (BM * BN) + local, result)
        # Publish the writes from every thread before the scalar arrival RMW.
        tl.debug_barrier()
        ticket = tl.atomic_add(Counters + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLIT_K - 1:
            total = tl.zeros((BM, BN), tl.float32)
            # Stream the reduction rather than keeping S tiles in registers.
            for s in tl.range(0, SPLIT_K, num_stages=1, loop_unroll_factor=1):
                p = tl.load(
                    Partials + base + s * (BM * BN) + local,
                    cache_modifier=".cg",
                )
                total += p
            tl.store(yp, total.to(Y.dtype.element_ty), valid)
            tl.debug_barrier()
            tl.atomic_xchg(Counters + tile, 0, sem="release", scope="gpu")

# Source: cand3.py, _skinny_stream.
@triton.jit
def _skinny_original(
    X, W, Y, Partials, Counters,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, EXTRA_TILES: tl.constexpr, STAGES: tl.constexpr,
    LAST_CTA: tl.constexpr,
):
    """Compute W_tile @ X.T so skinny GEMMs can use m64 Hopper WGMMA.

    W's descriptor is [N_tiles * K_tiles * BN, BK], packed in that order.
    Consecutive K iterations stream adjacent BN*BK slabs, with no N-row stride.
    """
    pid = tl.program_id(0)
    ktiles: tl.constexpr = tl.cdiv(K, BK)
    # Fill one wave with unequal split counts when N_tiles does not divide 128.
    # EXTRA_TILES use SPLIT_K producers; the rest use SPLIT_K-1 producers.
    if EXTRA_TILES:
        if pid < EXTRA_TILES * SPLIT_K:
            tile = pid // SPLIT_K
            split = pid % SPLIT_K
            active_splits = SPLIT_K
            steps = tl.cdiv(ktiles, SPLIT_K)
        else:
            tail = pid - EXTRA_TILES * SPLIT_K
            tile = EXTRA_TILES + tail // (SPLIT_K - 1)
            split = tail % (SPLIT_K - 1)
            active_splits = SPLIT_K - 1
            steps = tl.cdiv(ktiles, SPLIT_K - 1)
    else:
        tile = pid // SPLIT_K
        split = pid % SPLIT_K
        active_splits = SPLIT_K
        steps = tl.cdiv(ktiles, SPLIT_K)
    acc = tl.zeros((BN, BM), tl.float32)

    # Do not enable automatic warp specialization on this K-reduction loop.
    # Triton 3.8's SM90 transformation does not preserve this counter epilogue.
    for it in tl.range(steps, num_stages=STAGES):
        kb = split * steps + it
        wr = (tile * ktiles + kb) * BN
        if EXTRA_TILES or ktiles % SPLIT_K:
            # Ragged partitions may have an empty last slab. Ask TMA for zeros
            # beyond the descriptor instead of fetching the next output tile.
            wr = tl.where(kb < ktiles, wr, W.shape[0])
        w = W.load([wr, 0])
        a = X.load([0, kb * BK])
        # Actual operands are BF16; ieee also makes CPU interpreter checks exact
        # about the intended precision when BF16 values are represented as FP32.
        acc = tl.dot(w, tl.trans(a), acc, input_precision="ieee")

    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rn = tile * BN + jn
    result = tl.trans(acc)
    valid = (im[:, None] < M) & (rn[None, :] < N)
    yp = Y + im[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(yp, result.to(Y.dtype.element_ty), valid)
    else:
        local = im[:, None] * BN + jn[None, :]
        base = tile * (SPLIT_K * BM * BN)
        tl.store(Partials + base + split * (BM * BN) + local, result)
        if LAST_CTA:
            # The same nonpolling publication protocol as the measured router.
            tl.debug_barrier()
            ticket = tl.atomic_add(
                Counters + tile, 1, sem="acq_rel", scope="gpu",
            )
            if ticket == active_splits - 1:
                total = tl.zeros((BM, BN), tl.float32)
                for s in tl.range(
                    active_splits, num_stages=1, loop_unroll_factor=1,
                ):
                    total += tl.load(
                        Partials + base + s * (BM * BN) + local,
                        cache_modifier=".cg",
                    )
                tl.store(yp, total.to(Y.dtype.element_ty), valid)
                tl.debug_barrier()
                tl.atomic_xchg(Counters + tile, 0, sem="release", scope="gpu")

# Source: submission_rc_bf16_v15.py, _skinny_stream.
@triton.jit
def _skinny_pdl_original(
    X, W, Y, Partials, Counters,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr, EXTRA_TILES: tl.constexpr, STAGES: tl.constexpr,
    LAST_CTA: tl.constexpr,
):
    """Compute W_tile @ X.T so skinny GEMMs can use m64 Hopper WGMMA.

    W's descriptor is [N_tiles * K_tiles * BN, BK], packed in that order.
    Consecutive K iterations stream adjacent BN*BK slabs, with no N-row stride.
    """
    pid = tl.program_id(0)
    ktiles: tl.constexpr = tl.cdiv(K, BK)
    # Fill one wave with unequal split counts when N_tiles does not divide 128.
    # EXTRA_TILES use SPLIT_K producers; the rest use SPLIT_K-1 producers.
    if EXTRA_TILES:
        if pid < EXTRA_TILES * SPLIT_K:
            tile = pid // SPLIT_K
            split = pid % SPLIT_K
            active_splits = SPLIT_K
            steps = tl.cdiv(ktiles, SPLIT_K)
        else:
            tail = pid - EXTRA_TILES * SPLIT_K
            tile = EXTRA_TILES + tail // (SPLIT_K - 1)
            split = tail % (SPLIT_K - 1)
            active_splits = SPLIT_K - 1
            steps = tl.cdiv(ktiles, SPLIT_K - 1)
    else:
        tile = pid // SPLIT_K
        split = pid % SPLIT_K
        active_splits = SPLIT_K
        steps = tl.cdiv(ktiles, SPLIT_K)
    acc = tl.zeros((BN, BM), tl.float32)

    # Do not enable automatic warp specialization on this K-reduction loop.
    # Triton 3.8's SM90 transformation does not preserve this counter epilogue.
    gdc_wait()
    for it in tl.range(steps, num_stages=STAGES):
        kb = split * steps + it
        wr = (tile * ktiles + kb) * BN
        if EXTRA_TILES or ktiles % SPLIT_K:
            # Ragged partitions may have an empty last slab. Ask TMA for zeros
            # beyond the descriptor instead of fetching the next output tile.
            wr = tl.where(kb < ktiles, wr, W.shape[0])
        w = W.load([wr, 0])
        a = X.load([0, kb * BK])
        # Actual operands are BF16; ieee also makes CPU interpreter checks exact
        # about the intended precision when BF16 values are represented as FP32.
        acc = tl.dot(w, tl.trans(a), acc, input_precision="ieee")

    gdc_launch_dependents()
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rn = tile * BN + jn
    result = tl.trans(acc)
    valid = (im[:, None] < M) & (rn[None, :] < N)
    yp = Y + im[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(yp, result.to(Y.dtype.element_ty), valid)
    else:
        local = im[:, None] * BN + jn[None, :]
        base = tile * (SPLIT_K * BM * BN)
        tl.store(Partials + base + split * (BM * BN) + local, result)
        if LAST_CTA:
            # The same nonpolling publication protocol as the measured router.
            tl.debug_barrier()
            ticket = tl.atomic_add(
                Counters + tile, 1, sem="acq_rel", scope="gpu",
            )
            if ticket == active_splits - 1:
                total = tl.zeros((BM, BN), tl.float32)
                for s in tl.range(
                    active_splits, num_stages=1, loop_unroll_factor=1,
                ):
                    total += tl.load(
                        Partials + base + s * (BM * BN) + local,
                        cache_modifier=".cg",
                    )
                tl.store(yp, total.to(Y.dtype.element_ty), valid)
                tl.debug_barrier()
                tl.atomic_xchg(Counters + tile, 0, sem="release", scope="gpu")

# Source: submission_rc_bf16_v18mux.py, _roofline_project_champion.
@triton.jit
def _roofline_original(
    X, W, Y, P, C,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PAIR: tl.constexpr, SPLIT: tl.constexpr, EXTRA: tl.constexpr,
    STAGES: tl.constexpr,
):
    """TMA slabs, M-grouped tiles, and a nonpolling last-producer reduction.

    Physical weight rows interleave hi/lo for the router. All other weights
    are unchanged BF16. A 64x256 slab is shared by all BK subslabs.
    """
    pid = tl.program_id(0)
    if EXTRA:
        if pid < EXTRA * SPLIT:
            tile = pid // SPLIT
            split = pid % SPLIT
            ns = SPLIT
        else:
            tail = pid - EXTRA * SPLIT
            tile = EXTRA + tail // (SPLIT - 1)
            split = tail % (SPLIT - 1)
            ns = SPLIT - 1
    else:
        tile = pid // SPLIT
        split = pid % SPLIT
        ns = SPLIT
    mt: tl.constexpr = tl.cdiv(M, BM)
    # Neighboring M tiles request the same N/K slabs close together in time.
    pm = tile % mt
    pn = tile // mt
    kt: tl.constexpr = tl.cdiv(K, BK)
    start = split * kt // ns
    end = (split + 1) * kt // ns
    if BM < 64:
        acc = tl.zeros((BN * PAIR, BM), tl.float32)
    else:
        acc = tl.zeros((BM, BN * PAIR), tl.float32)
    for kb in tl.range(start, end, num_stages=STAGES):
        wr = (pn * tl.cdiv(K, 256) + kb // (256 // BK)) * (BN * PAIR)
        wc = (kb % (256 // BK)) * BK
        w = W.load([wr, wc])
        a = X.load([pm * BM, kb * BK])
        if BM < 64:
            acc = tl.dot(w, tl.trans(a), acc, input_precision="ieee")
        else:
            acc = tl.dot(a, tl.trans(w), acc, input_precision="ieee")
    if BM < 64:
        acc = tl.trans(acc)
    if PAIR == 2:
        result = tl.sum(tl.reshape(acc, (BM, BN, 2)), 2)
    else:
        result = acc
    im = tl.arange(0, BM)
    jn = tl.arange(0, BN)
    rm = pm * BM + im
    rn = pn * BN + jn
    # Pad output row strides to 16B even for nearby ragged N.
    dest = Y + rm[:, None] * (tl.cdiv(N, 8) * 8) + rn[None, :]
    valid = (rm[:, None] < M) & (rn[None, :] < N)
    if ns == 1:
        tl.store(dest, result.to(Y.dtype.element_ty), valid)
    else:
        loc = im[:, None] * BN + jn[None, :]
        base = tile * SPLIT * BM * BN
        tl.store(P + base + split * BM * BN + loc, result)
        tl.debug_barrier()
        # Only coordination uses integer atomics. FP32 data uses ordinary
        # stores/loads; the acq_rel arrival chain publishes every producer.
        ticket = tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == ns - 1:
            total = tl.zeros((BM, BN), tl.float32)
            for s in tl.range(ns, num_stages=1, loop_unroll_factor=1):
                total += tl.load(P + base + s * BM * BN + loc, cache_modifier=".cg")
            tl.store(dest, total.to(Y.dtype.element_ty), valid)
            tl.debug_barrier()
            tl.atomic_xchg(C + tile, 0, sem="release", scope="gpu")

# Source: cand6.py, _skinny_tiles.
def _skinny_tiles_original(m, n, k):
    """One M tile, 128 producers where possible, with <=4 K partitions/tile."""
    bm = 16 if m <= 16 else 32
    bn, bk = _STREAM_N, _STREAM_K
    tiles = triton.cdiv(n, bn)
    # Keep at least four K slabs per producer, including short/nearby K values.
    cap = min(4, max(1, triton.cdiv(k, bk) // 4))
    uniform = min(cap, triton.cdiv(128, tiles))
    if tiles * uniform <= 132:  # H200: permit a full wave on nearby N values.
        base, extra = uniform, 0
    else:
        base = max(1, min(cap, 128 // tiles))
        extra = min(tiles, max(0, 128 - tiles * base)) if base < cap else 0
    split = base + (extra > 0)
    steps = triton.cdiv(triton.cdiv(k, bk), split)
    stages = min(5 if bm == 16 else 4, steps)
    return bm, bn, bk, split, extra, 4, stages


# Only the shapes whose exact winner differs from bf16_29 need an override.
# PDL is part of the recorded path, not a performance flag being retuned.
_HISTORICAL_PATHS = {
    ("qkv_gate", 1): "gemv.pdl1",             # bf16_at20
    ("pooler", 1): "gemv.pdl0",               # cand12
    ("router", 1): "gemv.pdl0",               # cand8
    ("qkv_gate", 8): "skinny.original.pdl0",   # cand14
    ("qkv_gate", 16): "skinny.original.pdl1",  # v16
    ("qkv_gate", 32): "skinny.original.pdl0",  # cand6
    ("o", 16): "skinny.original.pdl0",        # cand14
    ("pooler", 16): "skinny.original.pdl1",   # v15
    ("unpooler", 16): "skinny.original.pdl0", # cand10
    ("unpooler", 32): "skinny.original.pdl1", # bf16_23
    ("router", 8): "router.original.pdl0",    # cand3
    ("router", 128): "router.roof.original.pdl0", # v18mux
}


class _HistoricalPlan:
    def __init__(self, state, layer, m, n, name):
        self.state, self.layer, self.m, self.n, self.name = state, layer, m, n, name

    def __call__(self, x):
        state, layer, m, n = self.state, self.layer, self.m, self.n
        k = x.shape[1]
        if self.name.startswith("gemv."):
            w = state[layer]
            out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16,
                              device=x.device)
            bn, bk, warps = _GEMV[layer]
            if self.name.endswith("pdl1"):
                _gemv_one[(triton.cdiv(n, bn),)](
                    x, w, out, n, k, x.stride(1), w.stride(0), w.stride(1),
                    bn, bk, num_warps=warps, num_stages=1, launch_pdl=True)
            else:
                _gemv_original[(triton.cdiv(n, bn),)](
                    x, w, out, n, k, x.stride(1), w.stride(0), w.stride(1),
                    bn, bk, num_warps=warps, num_stages=1)
            return out

        if self.name == "router.original.pdl0":
            bm, bn, bk, split, warps, stages = _router_tiles(m, n)
            tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
            w = state["router_packed"]
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            partials = torch.empty(tiles * split * bm * bn, dtype=torch.float32, device=x.device)
            _router_original[(tiles * split,)](
                x, w, out, partials, state["router_counters"], m, n, k,
                x.stride(0), x.stride(1), w.stride(0), bm, bn, bk, split, 2,
                USE_TMA=False, num_warps=warps, num_stages=stages)
            return out

        if self.name == "router.roof.original.pdl0":
            bm, bn, bk = 64, 32, 128
            tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
            cap = max(1, triton.cdiv(k, bk) // 2)
            base = max(1, min(cap, 128 // tiles))
            extra = min(tiles, max(0, 128 - tiles * base)) if base < cap else 0
            split = base + (extra > 0)
            producers = tiles * (split - 1) + extra if extra else tiles * split
            stages = min(3, max(1, triton.cdiv(k, bk) // split))
            out = torch.empty((m, triton.cdiv(n, 8) * 8), dtype=torch.float32, device=x.device)[:, :n]
            partials = torch.empty(tiles * split * bm * bn, dtype=torch.float32, device=x.device)
            _roofline_original[(producers,)](
                TensorDescriptor.from_tensor(x, [bm, bk]), state["router_roof"][bk],
                out, partials, state["router_counters"], m, n, k, bm, bn, bk, 2,
                split, extra, stages, num_warps=4, num_stages=stages)
            return out

        bm, bn, bk, split, extra, warps, stages = _skinny_tiles_original(m, n, k)
        tiles = triton.cdiv(n, bn)
        producers = tiles * (split - 1) + extra if extra else tiles * split
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        # Match these winners' per-call allocation as well as their kernel body.
        partials = (torch.empty(tiles * split * bm * bn, dtype=torch.float32, device=x.device)
                    if split > 1 else out)
        xdesc, wdesc = TensorDescriptor.from_tensor(x, [bm, bk]), state[layer + "_stream"]
        if self.name.endswith("pdl1"):
            _skinny_pdl_original[(producers,)](
                xdesc, wdesc, out, partials, state[layer + "_counters"], m, n, k,
                bm, bn, bk, split, extra, stages, True,
                num_warps=warps, num_stages=stages, launch_pdl=True)
        else:
            _skinny_original[(producers,)](
                xdesc, wdesc, out, partials, state[layer + "_counters"], m, n, k,
                bm, bn, bk, split, extra, stages, True,
                num_warps=warps, num_stages=stages)
        return out


def _prepare_champion35(weights: Weights):
    state = _prepare_base(weights)
    state["historical_plans"] = {}
    for (layer, m), name in _HISTORICAL_PATHS.items():
        n, k = state[layer].shape
        if layer == "unpooler" and m <= 8:
            n = min(1024, n)
        state["historical_plans"][layer, m, n, k] = _HistoricalPlan(state, layer, m, n, name)
    active = []
    for m in _KNOWN_PATHS:
        for layer in _LAYERS:
            n, k = state[layer].shape
            if layer == "unpooler" and m <= 8:
                n = min(1024, n)
            plan = state["historical_plans"].get((layer, m, n, k))
            name = plan.name if plan is not None else _known_name(state, layer, m, n, k)
            active.append(f"{layer}/M{m}=" + name)
    return state


def _champion35(data: Inputs, state):
    x, cfg = data["x"], data["config"]
    key = cfg["layer"], x.shape[0], cfg["n"], x.shape[1]
    plan = state["historical_plans"].get(key)
    if plan is not None and (plan.name.startswith(("gemv.", "router.original.")) or _tma_compatible(x)):
        return plan(x)
    return _base_kernel(data, state)


# Native bf16_36. SM90 operand/fragment ABI follows NVIDIA PTX documentation;
# producer/consumer organization follows DeepGEMM (MIT) and CUTLASS (BSD-3).
# Generated source is embedded in the submission; no runtime sidecar imports.
import ctypes


def _geometry36(m, n, k, pair=False, bm=None, split=None):
    # bm/split overrides are lab geometries; None keeps the measured default.
    fixed_bm, fixed_split = bm, split
    if pair:
        bm = {8: 8, 16: 8, 32: 16, 128: 64, 256: 64}[m]
        split = 4 if m == 256 else 8
    else:
        bm = min(128, max(8, m))
        tiles = (n // 64) * ((m + bm - 1) // bm)
        split = 1
        while tiles * split < 128 and split < 8:
            split *= 2
    if fixed_bm is not None:
        bm = fixed_bm
    if fixed_split is not None:
        split = fixed_split
    bk = 128 if bm >= 64 else 256
    stage = (64 + bm) * bk * 2
    # Each stage is an integral number of independent 128B-swizzled K64 slabs.
    # No global output partials or cross-call counters.
    shared = 3 * stage + 64 + (64 * bm * 4 if split > 1 else 0)
    grid = n * (2 if pair else 1) // 64 * ((m + bm - 1) // bm) * split
    return bm, bk, split, stage, shared, grid


def _pack36(w):
    n, k = w.shape
    blocks = w.reshape(n//64, 64, k//64, 64).permute(0, 2, 1, 3).contiguous()
    row = torch.arange(64, device=w.device)[:, None]
    col = torch.arange(64, device=w.device)[None, :]
    index = (col ^ ((row & 7) * 8))[None, None].expand(n//64, k//64, 64, 64)
    return blocks.gather(3, index).contiguous()


def _ptx36(m, n, k, pair=False, bm=None, split=None):
    override = bm is not None or split is not None
    bm, bk, split, stage, shared, grid = _geometry36(m, n, k, pair, bm, split)
    regs, steps, mt = bm//2, k//split//bk, (m+bm-1)//bm
    name = f'bf36_dsm_m{m}_n{n}_k{k}_p{int(pair)}'
    if override:
        name += f'_b{bm}s{split}'
    operands = ', '.join(f'%a{i}' for i in range(regs))
    zero = '\n'.join(f'    mov.f32 %a{i}, 0f00000000;' for i in range(regs))
    # A=W[N64,K64], B=X[BM,K64], each a K-major swizzle128 descriptor.
    descriptor = (1 << 62) | (64 << 32)
    mma = []
    for kk in range(bk//16):
        wa = (kk//4)*8192 + (kk%4)*32
        xa = (kk//4)*bm*128 + (kk%4)*32
        mma.append(f'''
    add.u32 %d0, %wb, {wa};
    add.u32 %d1, %xb, {xa};
    shr.u32 %d0, %d0, 4;
    shr.u32 %d1, %d1, 4;
    cvt.u64.u32 %da, %d0;
    cvt.u64.u32 %db, %d1;
    or.b64 %da, %da, {descriptor};
    or.b64 %db, %db, {descriptor};
    wgmma.mma_async.sync.aligned.m64n{bm}k16.f32.bf16.bf16
        {{{operands}}}, %da, %db, %yes, 1, 1, 0, 0;
''')
    xcopy = []
    for j in range(bk//64):
        xcopy.append(f'''
    add.u32 %dst, %xb, {j*bm*128};
    add.u32 %kc, %kk, {j*64};
    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
        [%dst], [%tm, {{%kc, %mr}}], [%bar];
''')
    stores = []
    for i in range(regs):
        wr = 8 if i%4 >= 2 else 0
        token = (i//4)*8+i%2
        if pair:
            # Adjacent physical rows contain hi and lo. All consumer lanes
            # execute this shuffle BEFORE rank-selecting the final store.
            calc = f'''shfl.sync.bfly.b32 %f, %a{i}, 4, 31, -1;
    add.f32 %f, %f, %a{i};
    and.b32 %bit, %oc, 1;
    setp.eq.u32 %q, %bit, 0;
    and.pred %p, %p, %q;
    shr.u32 %oc, %oc, 1;'''
            st = 'st.global.f32 [%ya], %f;'
        else:
            calc = f'cvt.rn.bf16.f32 %bf, %a{i};'
            st = 'st.global.b16 [%ya], %bf;'
        stores.append(f'''
    add.u32 %oc, %ocol, {wr};
    add.u32 %om, %orow, {token};
    setp.lt.u32 %p, %om, {m};
    {calc}
    mad.lo.u32 %off, %om, {n}, %oc;
    mul.wide.u32 %ya, %off, {4 if pair else 2};
    add.u64 %ya, %Y, %ya;
    @%p {st}
''')
    # Rank zero alone performs the short deterministic reduction. Unlike bf33,
    # no global atomic chain/polling, no HBM workspace, no arrival-order sums.
    reduction = ''
    if split > 1:
        write = '\n'.join(f'    st.shared.f32 [%partial+{i*512}], %a{i};' for i in range(regs))
        read = '\n'.join(f'    ld.shared::cluster.f32 %f, [%remote+{i*512}];\n    add.f32 %a{i}, %a{i}, %f;' for i in range(regs))
        reduction = f'''
    setp.ge.u32 %p, %thread, 128;
    @%p bra partial_ready;
    mad.lo.u32 %partial, %thread, 4, %sbase;
    add.u32 %partial, %partial, {3*stage+64};
{write}
partial_ready:
    bar.sync 0;
    barrier.cluster.arrive.aligned;
    barrier.cluster.wait.aligned;
    setp.ne.u32 %p, %rank, 0;
    @%p bra cluster_done;
    setp.ge.u32 %p, %thread, 128;
    @%p bra cluster_done;
    mov.u32 %peer, 1;
reduce:
    mapa.shared::cluster.u32 %remote, %partial, %peer;
{read}
    add.u32 %peer, %peer, 1;
    setp.lt.u32 %p, %peer, {split};
    @%p bra reduce;
'''
    source = f'''.version 8.0
.target sm_90a
.address_size 64
.extern .shared .align 1024 .b8 ring36[];
.visible .entry {name}(
    .param .align 64 .b8 tensor_x[128], .param .u64 pw, .param .u64 py)
.reqntid 160, 1, 1
{{
    .reg .pred %p, %q, %yes;
    .reg .b16 %bf;
    .reg .b32 %thread, %pid, %rank, %tile, %pn, %pm, %sbase, %bars,
        %step, %slot, %phase, %wb, %xb, %bar, %ebar, %prev, %tmp,
        %kk, %kc, %mr, %dst, %d0, %d1, %partial, %remote, %peer,
        %ocol, %orow, %oc, %om, %off, %bit;
    .reg .b64 %tm, %W, %Y, %wa, %ya, %da, %db;
    .reg .f32 %a<{regs}>, %f;
    // cp.async.bulk.tensor consumes a GENERIC address, not a .param offset.
    // bf16_35 omitted this conversion and compiled a raw 0x30 TMA address.
    mov.u64 %tm, tensor_x;
    cvta.param.u64 %tm, %tm;
    ld.param.u64 %W, [pw];
    ld.param.u64 %Y, [py];
    mov.u32 %thread, %tid.x;
    mov.u32 %pid, %ctaid.x;
    rem.u32 %rank, %pid, {split};
    div.u32 %tile, %pid, {split};
    div.u32 %pn, %tile, {mt};
    rem.u32 %pm, %tile, {mt};
    mul.lo.u32 %mr, %pm, {bm};
    mov.u32 %sbase, ring36;
    add.u32 %bars, %sbase, {3*stage};
    setp.eq.u32 %p, %thread, 128;
    @!%p bra init_done;
    mov.u32 %step, 0;
init:
    mad.lo.u32 %bar, %step, 8, %bars;
    mbarrier.init.shared::cta.b64 [%bar], 1;
    add.u32 %ebar, %bar, 24;
    mbarrier.init.shared::cta.b64 [%ebar], 1;
    add.u32 %step, %step, 1;
    setp.lt.u32 %p, %step, 3;
    @%p bra init;
init_done:
    fence.proxy.async.shared::cta;
    bar.sync 0;
    griddepcontrol.wait;
    setp.ge.u32 %p, %thread, 128;
    @!%p bra consumer;
    setp.ne.u32 %p, %thread, 128;
    @%p bra join;
    mov.u32 %step, 0;
producer:
    rem.u32 %slot, %step, 3;
    mad.lo.u32 %bar, %slot, 8, %bars;
    add.u32 %ebar, %bar, 24;
    setp.lt.u32 %p, %step, 3;
    @%p bra issue;
    sub.u32 %tmp, %step, 3;
    div.u32 %phase, %tmp, 3;
    and.b32 %phase, %phase, 1;
wait_empty:
    mbarrier.try_wait.parity.shared::cta.b64 %p, [%ebar], %phase;
    @!%p bra wait_empty;
issue:
    mad.lo.u32 %wb, %slot, {stage}, %sbase;
    add.u32 %xb, %wb, {64*bk*2};
    mad.lo.u32 %kk, %rank, {k//split}, 0;
    mad.lo.u32 %kk, %step, {bk}, %kk;
    mad.lo.u32 %tmp, %pn, {k}, %kk;
    mul.wide.u32 %wa, %tmp, 128;
    add.u64 %wa, %W, %wa;
    mbarrier.arrive.expect_tx.shared::cta.b64 _, [%bar], {stage};
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes
        [%wb], [%wa], {64*bk*2}, [%bar];
{''.join(xcopy)}
    add.u32 %step, %step, 1;
    setp.lt.u32 %p, %step, {steps};
    @%p bra producer;
    bra join;
consumer:
{zero}
    wgmma.fence.sync.aligned;
    setp.eq.u32 %yes, %thread, %thread;
    mov.u32 %step, 0;
consume:
    rem.u32 %slot, %step, 3;
    div.u32 %phase, %step, 3;
    and.b32 %phase, %phase, 1;
    mad.lo.u32 %bar, %slot, 8, %bars;
wait_full:
    mbarrier.try_wait.parity.shared::cta.b64 %p, [%bar], %phase;
    @!%p bra wait_full;
    mad.lo.u32 %wb, %slot, {stage}, %sbase;
    add.u32 %xb, %wb, {64*bk*2};
{''.join(mma)}
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    bar.sync 1, 128;
    setp.eq.u32 %p, %step, 0;
    @%p bra next;
    sub.u32 %prev, %step, 1;
    rem.u32 %prev, %prev, 3;
    mad.lo.u32 %ebar, %prev, 8, %bars;
    add.u32 %ebar, %ebar, 24;
    setp.eq.u32 %p, %thread, 0;
    @%p mbarrier.arrive.shared::cta.b64 _, [%ebar];
next:
    add.u32 %step, %step, 1;
    setp.lt.u32 %p, %step, {steps};
    @%p bra consume;
    wgmma.wait_group.sync.aligned 0;
join:
    bar.sync 0;
{reduction}
    setp.ge.u32 %p, %thread, 128;
    @%p bra cluster_done;
    shr.u32 %ocol, %thread, 5;
    shl.b32 %ocol, %ocol, 4;
    and.b32 %tmp, %thread, 31;
    shr.u32 %tmp, %tmp, 2;
    add.u32 %ocol, %ocol, %tmp;
    mad.lo.u32 %ocol, %pn, 64, %ocol;
    and.b32 %orow, %thread, 3;
    shl.b32 %orow, %orow, 1;
    add.u32 %orow, %orow, %mr;
{''.join(stores)}
cluster_done:
    bar.sync 0;
    {'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;' if split > 1 else ''}
    griddepcontrol.launch_dependents;
    ret;
}}
'''
    return name, source, shared, grid, split


def _router1_ptx36():
    ops=[]
    for j in range(4):
        ops.append(f'''cvt.f32.bf16 %f, %h{j};
    fma.rn.f32 %a0, %f, %w{j}, %a0;
    fma.rn.f32 %a1, %f, %v{j}, %a1;''')
    reduce='\n'.join(f'''    shfl.sync.bfly.b32 %f, %a0, {shift}, 31, -1;
    add.f32 %a0, %a0, %f;
    shfl.sync.bfly.b32 %f, %a1, {shift}, 31, -1;
    add.f32 %a1, %a1, %f;''' for shift in (16,8,4,2,1))
    source=f'''.version 8.0
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 bulk36[];
.visible .entry bf36_router1(.param .u64 px, .param .u64 pw, .param .u64 py)
.reqntid 256,1,1
{{
    .reg .pred %p;
    .reg .b32 %thread, %pid, %sb, %xb, %bar, %off, %wi, %xi, %i, %lane, %warp, %p0, %p1;
    .reg .b64 %X, %W, %Y, %wa, %ya;
    .reg .b16 %h<4>;
    .reg .f32 %w<4>, %v<4>, %a0, %a1, %f;
    ld.param.u64 %X,[px]; ld.param.u64 %W,[pw]; ld.param.u64 %Y,[py];
    mov.u32 %thread,%tid.x; mov.u32 %pid,%ctaid.x; mov.u32 %sb,bulk36;
    add.u32 %xb,%sb,65536; add.u32 %bar,%sb,81920;
    setp.eq.u32 %p,%thread,0;
    @%p mbarrier.init.shared::cta.b64 [%bar],1;
    fence.proxy.async.shared::cta;
    bar.sync 0;
    griddepcontrol.wait;
    @!%p bra wait_data;
    mul.wide.u32 %wa,%pid,65536; add.u64 %wa,%W,%wa;
    mbarrier.arrive.expect_tx.shared::cta.b64 _,[%bar],81920;
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%sb],[%wa],65536,[%bar];
    cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%xb],[%X],16384,[%bar];
wait_data:
    mbarrier.try_wait.parity.shared::cta.b64 %p,[%bar],0;
    @!%p bra wait_data;
    mov.f32 %a0,0f00000000; mov.f32 %a1,0f00000000;
    shl.b32 %i,%thread,2;
loop:
    mad.lo.u32 %wi,%i,4,%sb;
    mad.lo.u32 %xi,%i,2,%xb;
    ld.shared.v4.f32 {{%w0,%w1,%w2,%w3}},[%wi];
    ld.shared.v4.f32 {{%v0,%v1,%v2,%v3}},[%wi+32768];
    ld.shared.v2.b32 {{%p0,%p1}},[%xi];
    mov.b32 {{%h0,%h1}},%p0;
    mov.b32 {{%h2,%h3}},%p1;
    {' '.join(ops)}
    add.u32 %i,%i,1024; setp.lt.u32 %p,%i,8192; @%p bra loop;
{reduce}
    and.b32 %lane,%thread,31; shr.u32 %warp,%thread,5;
    mad.lo.u32 %wi,%warp,8,%bar;
    add.u32 %wi,%wi,8;
    setp.eq.u32 %p,%lane,0;
    @%p st.shared.v2.f32 [%wi],{{%a0,%a1}};
    bar.sync 0;
    setp.ge.u32 %p,%thread,32; @%p bra done;
    mov.f32 %a0,0f00000000; mov.f32 %a1,0f00000000;
    setp.lt.u32 %p,%lane,8;
    mad.lo.u32 %wi,%lane,8,%bar;
    add.u32 %wi,%wi,8;
    @%p ld.shared.v2.f32 {{%a0,%a1}},[%wi];
{reduce}
    mul.wide.u32 %ya,%pid,8; add.u64 %ya,%Y,%ya;
    setp.eq.u32 %p,%lane,0; @%p st.global.v2.f32 [%ya],{{%a0,%a1}};
done:
    griddepcontrol.launch_dependents;
    ret;
}}
'''
    return 'bf36_router1',source,81992,128,1


class _Dim36(ctypes.Structure):
    _fields_=[('x',ctypes.c_uint),('y',ctypes.c_uint),('z',ctypes.c_uint)]


class _Value36(ctypes.Union):
    _fields_=[('programmatic',ctypes.c_int),('cluster',_Dim36),
              ('pad',ctypes.c_char*64),('alignment',ctypes.c_uint64)]


class _Attr36(ctypes.Structure):
    _fields_=[('id',ctypes.c_int),('value',_Value36)]


class _Launch36(ctypes.Structure):
    _fields_=[('gx',ctypes.c_uint),('gy',ctypes.c_uint),('gz',ctypes.c_uint),
              ('bx',ctypes.c_uint),('by',ctypes.c_uint),('bz',ctypes.c_uint),
              ('shared',ctypes.c_uint),('stream',ctypes.c_void_p),
              ('attrs',ctypes.POINTER(_Attr36)),('numAttrs',ctypes.c_uint)]


def _driver36():
    d=ctypes.CDLL('libcuda.so.1')
    d.cuModuleLoadData.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]
    d.cuModuleGetFunction.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_char_p]
    d.cuModuleUnload.argtypes=[ctypes.c_void_p]
    d.cuFuncSetAttribute.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]
    d.cuFuncGetAttribute.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_void_p]
    d.cuLaunchKernelEx.argtypes=[ctypes.POINTER(_Launch36),ctypes.c_void_p,
                               ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]
    d.cuTensorMapEncodeTiled.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_uint,
        ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    return d


def _check36(code):
    if code: raise RuntimeError(f'bf36 driver status {code}')


class _Native36:
    def __init__(self,driver,w,m,n,k,pair=False,bm=None,split=None,cubin=None):
        from triton.backends.compiler import GPUTarget
        from triton.backends.nvidia.compiler import CUDABackend
        self.driver,self.w,self.m,self.n,self.k,self.pair=driver,w,m,n,k,pair
        self.gemv=pair and m==1
        if not (w.is_cuda and w.is_contiguous() and w.data_ptr() % 16 == 0):
            raise ValueError('native weight layout guard')
        expected_shape = ((256,8192) if self.gemv else
                          (n*(2 if pair else 1)//64,k//64,64,64))
        if tuple(w.shape) != expected_shape or w.dtype != (torch.float32 if self.gemv else torch.bfloat16):
            raise ValueError('native weight shape/dtype guard')
        name,source,self.shared,self.grid,self.split = (_router1_ptx36() if self.gemv else _ptx36(m,n,k,pair,bm,split))
        self.bm=0 if self.gemv else _geometry36(m,n,k,pair,bm,split)[0]
        if not self.gemv:
            bm,bk,split,stage,shared,grid = _geometry36(m,n,k,pair,bm,split)
            if (stage % 1024 or k % (split*bk) or n % 64 or bm % 8
                    or not 8 <= bm <= 128 or not 1 <= split <= 8
                    or grid % split or shared > 227*1024):
                raise ValueError('native descriptor geometry guard')
        self.threads=256 if self.gemv else 160
        backend=CUDABackend(GPUTarget('cuda',90,32))
        options=backend.parse_options({'num_warps':4,'ptx_options':'--warn-on-spills'})
        if cubin is None:
            cubin=backend.make_cubin(source,{},options,90)
        self.module,self.function=ctypes.c_void_p(),ctypes.c_void_p()
        _check36(driver.cuModuleLoadData(ctypes.byref(self.module),cubin))
        try:
            _check36(driver.cuModuleGetFunction(ctypes.byref(self.function),self.module,name.encode()))
            local=ctypes.c_int()
            _check36(driver.cuFuncGetAttribute(ctypes.byref(local),3,self.function))
            if local.value: raise RuntimeError('native local memory guard')
            _check36(driver.cuFuncSetAttribute(self.function,8,self.shared))
        except Exception:
            driver.cuModuleUnload(self.module)
            raise
        attrs=[_Attr36(6,_Value36(programmatic=1))]
        if self.split>1: attrs.append(_Attr36(4,_Value36(cluster=_Dim36(self.split,1,1))))
        self.attrs=(_Attr36*len(attrs))(*attrs)
        self.name=('native.fp32.bulk64K.onewave' if self.gemv else
                   f'native.bulk3.wgmma64x{self.bm}.dsm{self.split}')

    def __call__(self,x):
        if not _native_compatible36(x, self): return None
        # Encoding uses only layout/pointer metadata; no device work or host sync.
        out=torch.empty((self.m,self.n),device=x.device,
                        dtype=torch.float32 if self.pair else torch.bfloat16)
        # Packed W rows and bulk sizes are multiples of 16 B. For router M1,
        # this checks the original FP32 view, including its storage offset.
        if self.w.data_ptr() % 16 or out.data_ptr() % (8 if self.gemv else 4):
            return None
        wptr,yptr=ctypes.c_uint64(self.w.data_ptr()),ctypes.c_uint64(out.data_ptr())
        if self.gemv:
            xp=ctypes.c_uint64(x.data_ptr()); first=ctypes.addressof(xp)
        else:
            storage=ctypes.create_string_buffer(255)
            first=(ctypes.addressof(storage)+127)&~127
            dims=(ctypes.c_uint64*2)(self.k,self.m)
            strides=(ctypes.c_uint64*1)(self.k*2)
            box=(ctypes.c_uint32*2)(64,self.bm)
            elem=(ctypes.c_uint32*2)(1,1)
            status=self.driver.cuTensorMapEncodeTiled(first,9,2,x.data_ptr(),dims,strides,
                                                     box,elem,0,3,0,0)
            if status: return None
        args=(ctypes.c_void_p*3)(first,ctypes.addressof(wptr),ctypes.addressof(yptr))
        cfg=_Launch36(self.grid,1,1,self.threads,1,1,self.shared,
                      torch.cuda.current_stream(x.device).cuda_stream,self.attrs,len(self.attrs))
        if self.driver.cuLaunchKernelEx(ctypes.byref(cfg),self.function,args,None): return None
        return out


# Measured bf16_36 targets: router M1 (2.61x) and M8 (4.47x).
_PB_TARGETS36 = (('router', 1), ('router', 8))
# Promoted from H200 lab f1a2f4e67f464151 (lab us: native36 vs pb), with the
# exact (bm, split) geometry measured. Router M32/M128/M256 lost and are not
# promoted. Each one has to pass an FP64 self-test in prepare() before it can
# be dispatched; otherwise the champion path stays.
_PROMOTED36 = {
    ('router', 16): (16, 8),      # 11.52 vs 12.06
    ('qkv_gate', 8): (8, 4),      # 20.00 vs 21.12
    ('pooler', 8): (8, 2),        # 28.13 vs 28.77
    ('unpooler', 8): (8, 4),      # 10.69 vs 10.91
    ('o', 8): (8, 1),             # 11.90 vs 12.03
    ('pooler', 16): (16, 2),      # 28.51 vs 28.83
    ('o', 16): (8, 1),            # 11.81 vs 12.00
}
# router M1 = bf36_router1 GEMV; router M8 = default (8, 8).
_GEOM36 = {('router', 1): (None, None), ('router', 8): (8, 8), **_PROMOTED36}
_TARGETS36 = tuple(_GEOM36)
_EXPECTED36 = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192),
               'unpooler': (8192, 4096), 'router': (256, 8192)}


def _native_compatible36(x, plan):
    # Metadata only; never launch and then try to recover a sticky GPU fault.
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
            and tuple(x.shape) == (plan.m, plan.k)
            and tuple(x.stride()) == (plan.k, 1)
            and x.data_ptr() % 16 == 0 and x.device == plan.w.device)


def _shape36(state, layer, m):
    n, k = state[layer].shape
    if layer == 'unpooler' and m <= 8:
        n = min(1024, n)
    return n, k


def _layout_ok36(state, layer):
    return (tuple(state[layer].shape) == _EXPECTED36[layer] and state[layer].dtype ==
            (torch.float32 if layer == 'router' else torch.bfloat16))


def _packed36(state, layer, n):
    cache = state.setdefault('packed36', {})
    if (layer, n) not in cache:
        w = state[layer]
        if layer == 'router':
            hi = w.bfloat16()
            lo = (w - hi.float()).bfloat16()
            w = torch.stack((hi, lo), 1).reshape(2 * n, w.shape[1])
        else:
            w = w[:n]
        cache[layer, n] = _pack36(w)
    return cache[layer, n]


def _selftest36(plan, w):
    """FP64 check of one native plan on seeded inputs, including one row that is
    a single power of two (its output is an exact weight column)."""
    gen = torch.Generator(device=w.device).manual_seed(3600 + plan.m)
    x = torch.randn((plan.m, plan.k), dtype=torch.bfloat16, device=w.device, generator=gen)
    x[0].zero_()
    x[0, 5] = 0.5
    out = plan(x)
    if out is None:
        return float('inf')
    ref = x.double() @ w[:plan.n].double().T
    got = out.double()
    if not torch.isfinite(got).all().item():
        return float('inf')
    err = ((got - ref).norm() / ref.norm()).item()
    # The exact-column row catches layout bugs (error ~1). The router hi+lo
    # pair carries ~2^-17 relative representation error vs the FP32 reference,
    # so the row is held to the same bound as the whole output (no 10x factor).
    row = ((got[0] - ref[0]).norm() / ref[0].norm().clamp_min(1e-30)).item()
    return max(err, row)


def _prepare_native36(state):
    state['native36'] = {}
    dev = state['pooler'].device
    if dev.type != 'cuda':
        return
    try:
        if torch.cuda.get_device_capability(dev) != (9, 0):
            return
        driver = _driver36()
    except Exception as exc:
        _lib_log(f'native36 unavailable: {type(exc).__name__}')
        return
    state['driver36'] = driver
    for layer, m in _TARGETS36:
        if not _layout_ok36(state, layer):
            continue
        n, k = _shape36(state, layer, m)
        try:
            pair = layer == 'router'
            w = state[layer] if (pair and m == 1) else _packed36(state, layer, n)
            bm, split = _GEOM36[layer, m]
            plan = _Native36(driver, w, m, n, k, pair, bm, split)
            if (layer, m) in _PROMOTED36:
                err = _selftest36(plan, state[layer])
                bound = 1e-4 if pair else 5e-3
                if not err <= bound:
                    _lib_log(f'native36 {layer}/M{m} self-test err={err:.2e} -> champion')
                    continue
                _lib_log(f'native36 {layer}/M{m} self-test err={err:.2e} -> promoted')
            state['native36'][layer, m, n, k] = plan
        except Exception as exc:
            _lib_log(f'native36 {layer}/M{m} guard -> champion: {type(exc).__name__}')


def _active_kernel38(name, layer, m, n, k):
    if name.startswith(('native36', 'native.')):
        return 'bf36_router1' if m == 1 else f'bf36_dsm_m{m}_n{n}_k{k}_p1'
    if name == 'torch':
        return 'torch.matmul[cuBLAS kernel selected by the unchanged library]'
    if name.startswith('deep_gemm.'):
        return 'deep_gemm::sm90_bf16_gemm_impl[' + name + ']'
    if name.startswith('gemv.'):
        return '_gemv_one' if name.endswith('pdl1') else '_gemv_original'
    if name.startswith('skinny.original.'):
        return '_skinny_pdl_original' if name.endswith('pdl1') else '_skinny_original'
    if name.startswith('skinny.separate.'):
        return '_skinny_stream+_skinny_reduce'
    if name.startswith('skinny.'):
        return '_skinny_stream'
    if name.startswith('router.roof.original.'):
        return '_roofline_original'
    if name.startswith('router.roof.'):
        return '_roofline_project'
    if name.startswith('router.original.'):
        return '_router_original'
    if name.startswith('router.'):
        return '_router_project'
    return name


def _pb_kernel(data: Inputs, state):
    """The 1.277x dispatch exactly: native36 only on router M1/M8."""
    x, cfg = data['x'], data['config']
    key = cfg['layer'], x.shape[0], cfg['n'], x.shape[1]
    plan = state['native36'].get(key) if (key[0], key[1]) in _PB_TARGETS36 else None
    if plan is not None and _native_compatible36(x, plan):
        out = plan(x)
        if out is not None:
            return out
    return _champion35(data, state)



def prepare(weights: Weights):
    state = _prepare_champion35(weights)
    _prepare_native36(state)
    active = []
    for m in _KNOWN_PATHS:
        for layer in _LAYERS:
            n, k = state[layer].shape
            if layer == "unpooler" and m <= 8:
                n = min(1024, n)
            key = layer, m, n, k
            plan = state["native36"].get(key) or state["historical_plans"].get(key)
            name = plan.name if plan is not None else _known_name(state, layer, m, n, k)
            kernel = _active_kernel38(name, layer, m, n, k)
            active.append(f"{layer}/M{m}={name}@{kernel}")
    _lib_log("ACTIVE " + "; ".join(active))
    return state


def kernel_fn(data: Inputs, state):
    x, cfg = data["x"], data["config"]
    key = cfg["layer"], x.shape[0], cfg["n"], x.shape[1]
    plan = state["native36"].get(key)
    if plan is not None and _native_compatible36(x, plan):
        try:
            out = plan(x)
            if out is not None:
                return out
        except Exception:
            pass
    return _champion35(data, state)
