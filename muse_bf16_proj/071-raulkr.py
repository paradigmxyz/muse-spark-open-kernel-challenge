# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open on one H200: out = x @ W[:n].T.

Every scored shape is memory-bound or close to it: the job is to stream each weight from HBM
once, at full bandwidth, in a single kernel launch.

- _mt_kernel, for 8+ tokens: "swap AB", so the weight rows fill the tensor core's wide side
  (64/128) and the few tokens its narrow side; weight tiles arrive by TMA (the copy engine) and
  feed wgmma. Split along K across CTAs when a layer has too few tiles to fill the GPU.
- Split-K partials are reduced inside the same launch: every CTA writes its partial and bumps a
  per-tile counter, and the last CTA to arrive adds them up and stores the tile (no second
  kernel, no atomics on the output). That CTA resets the counter, so the kernel replays safely
  in a CUDA graph.
- _gemv_kernel, for one token: CUDA cores, wide loads, many CTAs.
- smma (CUDA C++, compiled in the background while Triton tunes), for 1-32 tokens and the router
  at every m: weight tiles stored in tensor-core fragment order stream through a cp.async ring,
  and split-K partials are added across a thread-block cluster through distributed shared memory
  (no second kernel, no partials in global memory).
- _mm_kernel: the first version's tensor-core kernel (tokens on the wide side), kept as a
  candidate.
- The router keeps its FP32 accuracy as a BF16 hi + lo pair with FP32 accumulation (allowed at
  any m), fused into one kernel instead of SGLang's two GEMMs and an add.
- prepare() times the candidates per (layer, m bucket) as CUDA-graph replays with a cold L2, as
  the judge does, checks each against an FP64 reference, and keeps the fastest. cuBLAS (what
  SGLang runs) is always a candidate, so no shape should get slower.
"""

import threading
import time
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:  # older Triton: the TMA candidates are skipped
    TensorDescriptor = None


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


LAYERS = {  # name: (N, K) of the full weight
    "qkv_gate": (2304, 8192),
    "o": (8192, 1024),
    "pooler": (4096, 8192),
    "unpooler": (8192, 4096),
    "router": (256, 8192),
}
# The scored token counts. Each is tuned, and its plan serves every m up to it from the one
# before (m 33-128 runs the m=128 plan); above 256, cuBLAS.
TUNE_M = (1, 8, 16, 32, 128, 256)
WS_FLOATS = 16 * 1024 * 1024  # split-K partials, shared by every layer (calls run in order)
CNT_SLOTS = 16384             # split-K arrival counters, one per output tile
TUNE_BUDGET_S = 200.0         # prepare() may take 300 s; past this, untuned shapes use cuBLAS
DG_DEADLINE_S = 225.0         # no DeepGEMM first calls (JIT compiles) after this
DG_TRY = (("qkv_gate", 128), ("pooler", 256))  # DeepGEMM's compile time is unknown: probe two shapes


@triton.jit(do_not_specialize=["M"])
def _mt_kernel(
    w_desc, w2_desc, w_ptr, w2_ptr, x_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, K, stride_wn, stride_xm, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, HILO: tl.constexpr, USE_TMA: tl.constexpr, TILED: tl.constexpr,
    RED: tl.constexpr, PARTIALS_ONLY: tl.constexpr,
):
    """out[M, N] = x[M, K] @ w[N, K]^T (+ x @ w2^T when HILO), computed as acc[n, m].

    Grid (N / BLOCK_N, SPLIT_K, cdiv(M, BLOCK_M)); needs N % BLOCK_N == 0 and
    K % (SPLIT_K * BLOCK_K) == 0. Weights come through the TMA descriptors when USE_TMA, else
    through the plain pointers. TILED weights are repacked by _tiled so that every
    [BLOCK_N, BLOCK_K] tile is one contiguous block, which DRAM streams better than 64 short row
    pieces. With SPLIT_K > 1, ws holds [SPLIT_K, M, N] FP32 partials and cnt one zeroed counter
    per (m, n) tile; PARTIALS_ONLY leaves the partials for _sum_kernel to add instead."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_lo = pid_k * k_len
    m_ok = offs_m < M

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_lo + offs_k)[None, :]
    if TILED:
        k_blocks = K // BLOCK_K
        tile = (pid_n * k_blocks + k_lo // BLOCK_K) * (BLOCK_N * BLOCK_K)
        in_tile = tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :]
        w_ptrs = w_ptr + tile + in_tile
        w2_ptrs = w2_ptr + tile + in_tile
        w_step = BLOCK_N * BLOCK_K
    else:
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_lo + offs_k)[None, :]
        w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k_lo + offs_k)[None, :]
        w_step = BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)  # the router's lo half, its own MMA chain
    for kk in range(k_lo, k_lo + k_len, BLOCK_K):
        xt = tl.trans(tl.load(x_ptrs, mask=m_ok[:, None], other=0.0))
        if USE_TMA:
            if TILED:
                row = (pid_n * k_blocks + kk // BLOCK_K) * BLOCK_N
                w = w_desc.load([row, 0])
            else:
                w = w_desc.load([n0, kk])
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if USE_TMA:
                if TILED:
                    w2 = w2_desc.load([row, 0])
                else:
                    w2 = w2_desc.load([n0, kk])
            else:
                w2 = tl.load(w2_ptrs)
            acc2 = tl.dot(w2, xt, acc2)
        x_ptrs += BLOCK_K
        w_ptrs += w_step
        w2_ptrs += w_step
    if HILO:
        acc += acc2

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    o_mask = m_ok[None, :]
    if SPLIT_K > 1:
        part_offs = offs_m[None, :] * N + offs_n[:, None]
        tl.store(ws_ptr + pid_k * M * N + part_offs, acc, mask=o_mask)
        if not PARTIALS_ONLY:
            # Every thread's partial is written before one thread publishes the arrival
            # (acq_rel, GPU scope); the last CTA to arrive reads them all past L1.
            tl.debug_barrier()
            tile_id = pid_m * tl.num_programs(0) + pid_n
            arrived = tl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel")
            if arrived == SPLIT_K - 1:
                # All the partials, this CTA's included, RED per vector load, so their L2
                # round trips overlap instead of queueing one per split.
                red = tl.arange(0, RED)[:, None, None] * (M * N)
                total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s0 in tl.static_range(0, SPLIT_K, RED):
                    total += tl.sum(tl.load(ws_ptr + s0 * M * N + red + part_offs[None, :, :],
                                            mask=o_mask[None, :, :], other=0.0, cache_modifier=".cg"), axis=0)
                tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=o_mask)
                tl.atomic_xchg(cnt_ptr + tile_id, 0)
    else:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)


@triton.jit
def _sum_kernel(ws_ptr, out_ptr, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    """out[i] = sum over s of ws[s * MN + i]: the second launch of a two-kernel split-K, so the
    whole GPU adds the partials instead of one CTA per tile."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < MN
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        total += tl.load(ws_ptr + s * MN + offs, mask=ok, other=0.0)
    tl.store(out_ptr + offs, total.to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit(do_not_specialize=["M"])
def _mm_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, K, stride_xm, stride_wn, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, HILO: tl.constexpr, RED: tl.constexpr,
):
    """As _mt_kernel, but acc[m, n] (tokens on the MMA's wide side) and plain loads."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_lo = pid_k * k_len
    m_ok = (offs_m < M)[:, None]

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_lo + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_lo + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k_lo + offs_k)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_ok, other=0.0)
        acc = tl.dot(a, tl.trans(tl.load(w_ptrs)), acc)
        if HILO:
            acc = tl.dot(a, tl.trans(tl.load(w2_ptrs)), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        w2_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
    if SPLIT_K > 1:
        part = ws_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(part + pid_k * M * N, acc, mask=m_ok)
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            red = tl.arange(0, RED)[:, None, None] * (M * N)
            in_tile = (offs_m[:, None] * N + offs_n[None, :])[None, :, :]
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s0 in tl.static_range(0, SPLIT_K, RED):
                total += tl.sum(tl.load(ws_ptr + s0 * M * N + red + in_tile, mask=m_ok[None, :, :], other=0.0,
                                        cache_modifier=".cg"), axis=0)
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_ok)
            tl.atomic_xchg(cnt_ptr + tile, 0)
    else:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_ok)


@triton.jit
def _gemv_kernel(
    x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, N, K, stride_wn,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr, TILED: tl.constexpr,
    RED: tl.constexpr,
):
    """out[N] = w[N, K] @ x[K] for one token, on CUDA cores (w BF16 or FP32, FP32 math).

    Grid (N / BLOCK_N, SPLIT_K); split-K partials reduce as in _mt_kernel (ws [SPLIT_K, N]).
    TILED weights are repacked by _tiled into contiguous [BLOCK_N, BLOCK_K] tiles."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_lo = pid_k * k_len

    x_ptrs = x_ptr + k_lo + offs_k
    if TILED:
        tile = (pid_n * (K // BLOCK_K) + k_lo // BLOCK_K) * (BLOCK_N * BLOCK_K)
        w_ptrs = w_ptr + tile + tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :]
        w_step = BLOCK_N * BLOCK_K
    else:
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k_lo + offs_k)[None, :]
        w_step = BLOCK_K
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        xv = tl.load(x_ptrs).to(tl.float32)
        acc += tl.load(w_ptrs).to(tl.float32) * xv[None, :]
        x_ptrs += BLOCK_K
        w_ptrs += w_step
    res = tl.sum(acc, axis=1)

    if SPLIT_K > 1:
        tl.store(ws_ptr + pid_k * N + offs_n, res)
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            red = tl.arange(0, RED)[:, None] * N
            total = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for s0 in tl.static_range(0, SPLIT_K, RED):
                total += tl.sum(tl.load(ws_ptr + s0 * N + red + offs_n[None, :], cache_modifier=".cg"), axis=0)
            tl.store(out_ptr + offs_n, total.to(out_ptr.dtype.element_ty))
            tl.atomic_xchg(cnt_ptr + pid_n, 0)
    else:
        tl.store(out_ptr + offs_n, res.to(out_ptr.dtype.element_ty))


@triton.jit
def _decode12(a, cb, base_e, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ASM: tl.constexpr):
    """BF16 [BLOCK_N, BLOCK_K] weights from _compress planes: a, the sign|mantissa bytes (int8
    [BLOCK_N, BLOCK_K]); cb, one exponent-code byte per pair of weights, c_even | c_odd << 4
    (uint8 [BLOCK_N, BLOCK_K // 2]); base_e, each row's exponent base (int32 [BLOCK_N, 1]).

    ASM decodes a pair in 6 PTX instructions. It works pair by pair because Triton may run it
    in the tensor cores' operand layout, where a thread holds pairs of neighbouring weights
    (kWidth = 2), not runs of four. The plain path (~9 integer ops a weight) runs anywhere,
    including Triton's interpreter."""
    if ASM:
        # $1 = the pair's two sign|mantissa bytes, $2 = its code byte (handed over once per
        # weight), $3 = base << 7 | base << 23. Both code nibbles are shifted into their 16-bit
        # lane's exponent field at once, the base added, and the sign-extended bytes (prmt)
        # masked down to sign and mantissa and ORed in. (The string sits here because Triton
        # kernels can't read plain globals.)
        cdup = tl.reshape(tl.join(cb, cb), (BLOCK_N, BLOCK_K))  # weight k sees code byte k // 2
        base2 = tl.broadcast_to((base_e << 7) | (base_e << 23), (BLOCK_N, BLOCK_K))
        return tl.inline_asm_elementwise(
            """
            {
            .reg .b32 a, c, x, y, m;
            cvt.u32.u16 a, $1;
            cvt.u32.u16 c, $2;
            shl.b32 x, c, 7;
            shl.b32 y, c, 19;
            mov.b32 m, 0x07800780;
            lop3.b32 x, x, y, m, 0xA8;
            add.u32 x, x, $3;
            prmt.b32 y, a, 0, 0x9180;
            mov.b32 m, 0x807F807F;
            lop3.b32 $0, y, m, x, 0xEA;
            }
            """,
            "=r,h,h,r,r", [a, cdup, base2], dtype=tl.bfloat16, is_pure=True, pack=2)
    else:
        code = tl.interleave(cb & 15, cb >> 4).to(tl.int32)
        bits = (a.to(tl.int32) & 0x807F) | ((code + base_e) << 7)
        return (bits & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _decode_test_kernel(a_ptr, c_ptr, base_ptr, out_ptr, K,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ASM: tl.constexpr):
    """Decode rows [pid * BLOCK_N, +BLOCK_N) x the first BLOCK_K columns, for prepare()'s self-test."""
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a = tl.load(a_ptr + offs_n[:, None] * K + offs_k[None, :])
    cb = tl.load(c_ptr + offs_n[:, None] * (K // 2) + tl.arange(0, BLOCK_K // 2)[None, :])
    w = _decode12(a, cb, tl.load(base_ptr + offs_n)[:, None], BLOCK_N, BLOCK_K, ASM)
    tl.store(out_ptr + offs_n[:, None] * BLOCK_K + offs_k[None, :], w)


@triton.jit
def _cgemv_kernel(
    x_ptr, a_ptr, c_ptr, base_ptr, eoff_ptr, en_ptr, ek_ptr, ev_ptr, out_ptr, ws_ptr, cnt_ptr, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr, RED: tl.constexpr,
    ASM: tl.constexpr, E_MAX: tl.constexpr,
):
    """_gemv_kernel on a weight stored by _compress: 12 bits per weight instead of 16, decoded
    exactly in registers by _decode12. The few weights below their row's exponent window decode
    as the window floor 2^(base-127) and are corrected from the side list; the first E_MAX of
    them are loaded before the main loop so those loads overlap it."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_h = tl.arange(0, BLOCK_K // 2)
    k_len = K // SPLIT_K
    k_lo = pid_k * k_len
    base_e = tl.load(base_ptr + offs_n)[:, None]

    j_lo = tl.load(eoff_ptr + pid_n * BLOCK_N)
    j_hi = tl.load(eoff_ptr + pid_n * BLOCK_N + BLOCK_N)
    je = j_lo + tl.arange(0, E_MAX)
    ek = tl.load(ek_ptr + je, mask=je < j_hi, other=0)
    e_ok = (je < j_hi) & (ek >= k_lo) & (ek < k_lo + k_len)
    en = tl.load(en_ptr + je, mask=e_ok, other=-1)
    ev = tl.load(ev_ptr + je, mask=e_ok, other=0.0)
    xe = tl.load(x_ptr + ek, mask=e_ok, other=0.0).to(tl.float32)
    fe = (tl.load(base_ptr + en, mask=e_ok, other=1) << 23).to(tl.float32, bitcast=True)

    a_ptrs = a_ptr + offs_n[:, None] * K + (k_lo + offs_k)[None, :]
    c_ptrs = c_ptr + offs_n[:, None] * (K // 2) + (k_lo // 2 + offs_h)[None, :]
    x_ptrs = x_ptr + k_lo + offs_k
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        w = _decode12(tl.load(a_ptrs), tl.load(c_ptrs), base_e, BLOCK_N, BLOCK_K, ASM)
        acc += w.to(tl.float32) * tl.load(x_ptrs).to(tl.float32)[None, :]
        a_ptrs += BLOCK_K
        c_ptrs += BLOCK_K // 2
        x_ptrs += BLOCK_K
    res = tl.sum(acc, axis=1)

    # Take each escape's floor back out, then add its exact value (two steps, so a value far
    # below the floor isn't rounded away against it).
    hit = en[None, :] == offs_n[:, None]
    res -= tl.sum(tl.where(hit, (xe * fe)[None, :], 0.0), axis=1)
    res += tl.sum(tl.where(hit, (xe * ev)[None, :], 0.0), axis=1)
    for j0 in range(j_lo + E_MAX, j_hi, E_MAX):  # rows with more escapes than one batch (rare)
        je = j0 + tl.arange(0, E_MAX)
        ek = tl.load(ek_ptr + je, mask=je < j_hi, other=0)
        e_ok = (je < j_hi) & (ek >= k_lo) & (ek < k_lo + k_len)
        en = tl.load(en_ptr + je, mask=e_ok, other=-1)
        xe = tl.load(x_ptr + ek, mask=e_ok, other=0.0).to(tl.float32)
        fe = (tl.load(base_ptr + en, mask=e_ok, other=1) << 23).to(tl.float32, bitcast=True)
        hit = en[None, :] == offs_n[:, None]
        res -= tl.sum(tl.where(hit, (xe * fe)[None, :], 0.0), axis=1)
        res += tl.sum(tl.where(hit, (xe * tl.load(ev_ptr + je, mask=e_ok, other=0.0))[None, :], 0.0), axis=1)

    if SPLIT_K > 1:
        tl.store(ws_ptr + pid_k * N + offs_n, res)
        tl.debug_barrier()
        arrived = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            red = tl.arange(0, RED)[:, None] * N
            total = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for s0 in tl.static_range(0, SPLIT_K, RED):
                total += tl.sum(tl.load(ws_ptr + s0 * N + red + offs_n[None, :], cache_modifier=".cg"), axis=0)
            tl.store(out_ptr + offs_n, total.to(out_ptr.dtype.element_ty))
            tl.atomic_xchg(cnt_ptr + pid_n, 0)
    else:
        tl.store(out_ptr + offs_n, res.to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["M"])
def _cmt_kernel(
    a_ptr, c_ptr, base_ptr, eoff_ptr, en_ptr, ek_ptr, ev_ptr, x_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, K, stride_xm, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
    RED: tl.constexpr, ASM: tl.constexpr, E_MAX: tl.constexpr, UPCAST: tl.constexpr,
):
    """_mt_kernel (swap AB, acc[n, m]) on compressed weights in the tiled layout of _ctiled:
    a [N/BLOCK_N, K/BLOCK_K, BLOCK_N, BLOCK_K] int8 and c [.., BLOCK_N, BLOCK_K // 2] uint8,
    each tile decoded in registers by _decode12 and fed to the tensor cores. Escapes are
    corrected after the loop as small BF16 tensor-core matmuls, sel[n, e] @ x[e, m], where row n
    of sel holds each of its escapes' value: the window floor (a power of two) and the exact
    weight are both BF16, so every product is exact in the FP32 accumulator.
    UPCAST runs the MMA in FP32 (only for Triton's interpreter, whose BF16 dot is wrong)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    k_len = K // SPLIT_K
    k_lo = pid_k * k_len
    m_ok = offs_m < M
    base_e = tl.load(base_ptr + offs_n)[:, None]

    j_lo = tl.load(eoff_ptr + pid_n * BLOCK_N)
    j_hi = tl.load(eoff_ptr + pid_n * BLOCK_N + BLOCK_N)
    je = j_lo + tl.arange(0, E_MAX)
    ek = tl.load(ek_ptr + je, mask=je < j_hi, other=0)
    e_ok = (je < j_hi) & (ek >= k_lo) & (ek < k_lo + k_len)
    en = tl.load(en_ptr + je, mask=e_ok, other=-1)
    ev = tl.load(ev_ptr + je, mask=e_ok, other=0.0).to(tl.bfloat16)
    fe = (tl.load(base_ptr + en, mask=e_ok, other=1) << 7).to(tl.int16).to(tl.bfloat16, bitcast=True)
    xe = tl.load(x_ptr + offs_m[None, :] * stride_xm + ek[:, None], mask=e_ok[:, None] & m_ok[None, :], other=0.0)

    tile = pid_n * (K // BLOCK_K) + k_lo // BLOCK_K
    a_ptrs = a_ptr + tile * (BLOCK_N * BLOCK_K) + tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :]
    c_ptrs = (c_ptr + tile * (BLOCK_N * BLOCK_K // 2) + tl.arange(0, BLOCK_N)[:, None] * (BLOCK_K // 2)
              + tl.arange(0, BLOCK_K // 2)[None, :])
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_lo + offs_k)[None, :]
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_len, BLOCK_K):
        xt = tl.trans(tl.load(x_ptrs, mask=m_ok[:, None], other=0.0))
        w = _decode12(tl.load(a_ptrs), tl.load(c_ptrs), base_e, BLOCK_N, BLOCK_K, ASM)
        if UPCAST:
            acc = tl.dot(w.to(tl.float32), xt.to(tl.float32), acc, input_precision="ieee")
        else:
            acc = tl.dot(w, xt, acc)
        a_ptrs += BLOCK_N * BLOCK_K
        c_ptrs += BLOCK_N * BLOCK_K // 2
        x_ptrs += BLOCK_K

    hit = en[None, :] == offs_n[:, None]
    if UPCAST:
        acc -= tl.dot(tl.where(hit, fe[None, :].to(tl.float32), 0.0), xe.to(tl.float32), input_precision="ieee")
        acc += tl.dot(tl.where(hit, ev[None, :].to(tl.float32), 0.0), xe.to(tl.float32), input_precision="ieee")
    else:
        acc -= tl.dot(tl.where(hit, fe[None, :], 0.0).to(tl.bfloat16), xe)
        acc += tl.dot(tl.where(hit, ev[None, :], 0.0).to(tl.bfloat16), xe)
    for j0 in range(j_lo + E_MAX, j_hi, E_MAX):  # rows with more escapes than one batch (rare)
        je = j0 + tl.arange(0, E_MAX)
        ek = tl.load(ek_ptr + je, mask=je < j_hi, other=0)
        e_ok = (je < j_hi) & (ek >= k_lo) & (ek < k_lo + k_len)
        en = tl.load(en_ptr + je, mask=e_ok, other=-1)
        ev = tl.load(ev_ptr + je, mask=e_ok, other=0.0).to(tl.bfloat16)
        fe = (tl.load(base_ptr + en, mask=e_ok, other=1) << 7).to(tl.int16).to(tl.bfloat16, bitcast=True)
        xe = tl.load(x_ptr + offs_m[None, :] * stride_xm + ek[:, None], mask=e_ok[:, None] & m_ok[None, :], other=0.0)
        hit = en[None, :] == offs_n[:, None]
        if UPCAST:
            acc -= tl.dot(tl.where(hit, fe[None, :].to(tl.float32), 0.0), xe.to(tl.float32), input_precision="ieee")
            acc += tl.dot(tl.where(hit, ev[None, :].to(tl.float32), 0.0), xe.to(tl.float32), input_precision="ieee")
        else:
            acc -= tl.dot(tl.where(hit, fe[None, :], 0.0).to(tl.bfloat16), xe)
            acc += tl.dot(tl.where(hit, ev[None, :], 0.0).to(tl.bfloat16), xe)

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    o_mask = m_ok[None, :]
    if SPLIT_K > 1:
        part_offs = offs_m[None, :] * N + offs_n[:, None]
        tl.store(ws_ptr + pid_k * M * N + part_offs, acc, mask=o_mask)
        tl.debug_barrier()
        tile_id = pid_m * tl.num_programs(0) + pid_n
        arrived = tl.atomic_add(cnt_ptr + tile_id, 1, sem="acq_rel")
        if arrived == SPLIT_K - 1:
            red = tl.arange(0, RED)[:, None, None] * (M * N)
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s0 in tl.static_range(0, SPLIT_K, RED):
                total += tl.sum(tl.load(ws_ptr + s0 * M * N + red + part_offs[None, :, :],
                                        mask=o_mask[None, :, :], other=0.0, cache_modifier=".cg"), axis=0)
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=o_mask)
            tl.atomic_xchg(cnt_ptr + tile_id, 0)
    else:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=o_mask)


@triton.jit
def _read_kernel(src_ptr, out_ptr, chunk, BLOCK: tl.constexpr):
    """Sum `chunk` int32 words per CTA, BLOCK at a time: a pure streaming read, to measure the
    bandwidth any kernel here could hope for."""
    pid = tl.program_id(0)
    ptrs = src_ptr + pid * chunk + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    for _ in range(0, chunk, BLOCK):
        acc += tl.load(ptrs)
        ptrs += BLOCK
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def _compress(w):
    """Lossless 12-bit form of a BF16 matrix [N, K], or None if the round trip isn't bit-exact.

    Each weight keeps its sign and 7 mantissa bits in a byte, and its exponent as a 4-bit code
    within its row's window of the 16 largest exponents (the exponents carry about 2.5 bits of
    information, so 16 values is plenty), one byte per pair of weights, c_even | c_odd << 4.
    Weights below the window (about 1 in 14,000:
    tiny values and zeros) store code 0 and byte 0, which decode to the window floor
    2^(base-127), and keep their exact value in a side list sorted by row."""
    n, k = w.shape
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    base = (exp.max(dim=1, keepdim=True).values - 15).clamp_min(1)
    code = exp - base
    esc = code < 0
    code = code.masked_fill(esc, 0)
    byte = (((bits >> 8) & 0x80) | (bits & 0x7F)).masked_fill(esc, 0)
    a = byte.to(torch.uint8).view(torch.int8)
    cb = code[:, 0::2] | (code[:, 1::2] << 4)
    rows, cols = esc.nonzero(as_tuple=True)
    offs = torch.zeros(n + 1, dtype=torch.int32, device=w.device)
    offs[1:] = torch.cumsum(torch.bincount(rows, minlength=n), 0)
    pad = lambda t: t if t.numel() else torch.zeros(1, dtype=t.dtype, device=w.device)
    comp = {"a": a.contiguous(), "c": cb.to(torch.uint8).contiguous(),
            "base": base.flatten().to(torch.int32).contiguous(), "eoff": offs,
            "en": pad(rows.to(torch.int32).contiguous()), "ek": pad(cols.to(torch.int32).contiguous()),
            "ev": pad(w[rows, cols].float().contiguous()), "escapes": rows.numel()}
    dec = ((a.to(torch.int32) & 0x807F) | ((code + base) << 7)) & 0xFFFF
    ok = torch.equal(dec[~esc], bits[~esc]) and torch.equal(
        comp["ev"][: rows.numel()], w[rows, cols].float()) and bool((dec[esc] == (base << 7).expand_as(dec)[esc]).all())
    return comp if ok else None


# ---- pk2 weight packing (see pk2.cu) ----
B0 = 112


def _pkfrag(t):
    '''[n, k] -> [n/16, k/16, 32, 8] in fragment order.'''
    n, k = t.shape
    T, S = n // 16, k // 16
    return t.reshape(T, 2, 8, S, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(T, S, 32, 8)


def pack_bf16(w):
    '''BF16 fragments with each lane's two k16 steps of a group adjacent: [n/16, k/32, 32, 2, 8].'''
    n, k = w.shape
    return _pkfrag(w).reshape(n // 16, k // 32, 2, 32, 8).permute(0, 1, 3, 2, 4).contiguous()


def pack_c12(w):
    n, k = w.shape
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    base = (exp.max(dim=1, keepdim=True).values - 15).clamp_min(1)
    code = exp - base
    esc = code < 0
    code = code.masked_fill(esc, 0)
    byte = (((bits >> 8) & 0x80) | (bits & 0x7F)).masked_fill(esc, 0)
    T, S = n // 16, k // 16
    fb, fc = _pkfrag(byte), _pkfrag(code)
    a = fb.reshape(T, S // 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(T, S // 2, 32, 16).to(torch.uint8).contiguous()
    word = torch.zeros((T, S, 32), dtype=torch.int64, device=w.device)
    for p in range(4):
        word |= fc[..., 2 * p].to(torch.int64) << (4 * p)
        word |= fc[..., 2 * p + 1].to(torch.int64) << (16 + 4 * p)
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    c = word.reshape(T, S // 2, 2, 32).permute(0, 1, 3, 2).contiguous()
    er, ec = esc.nonzero(as_tuple=True)
    offs = torch.zeros(n + 1, dtype=torch.int32, device=w.device)
    offs[1:] = torch.cumsum(torch.bincount(er, minlength=n), 0)
    pad = lambda t: t if t.numel() else torch.zeros(1, dtype=t.dtype, device=w.device)
    return {"a": a, "c": c, "base": base.flatten().to(torch.int32).contiguous(), "eoff": offs,
            "ek": pad(ec.to(torch.int32).contiguous()), "ev": pad(w[er, ec].float().contiguous()),
            "escapes": int(er.numel())}


PK2_ECAP = 8


def pk2_tables(pk, n, k):
    '''For pack_c12's output: (scale float32 [n] = 2^(base - 112), esc int32 [n/16, k/256, ECAP, 2]), or
    None if some (16-row tile, 256-column chunk) has more than ECAP escapes. An entry is (row in tile |
    column in chunk << 4, the exact weight / scale as FP32 bits); empty slots are (-1, -1).'''
    dev = pk["base"].device
    base = pk["base"].to(torch.int64)
    scale = torch.exp2((base - B0).to(torch.float64)).to(torch.float32)
    counts = (pk["eoff"][1:] - pk["eoff"][:-1]).to(torch.int64)
    e = int(counts.sum())
    er = torch.repeat_interleave(torch.arange(n, device=dev), counts)
    ec = pk["ek"][:e].to(torch.int64)
    val = (pk["ev"][:e].to(torch.float64) * torch.exp2((B0 - base[er]).to(torch.float64))).to(torch.float32)
    nch, T = k // 256, n // 16
    tab = torch.full((T * nch, PK2_ECAP, 2), -1, dtype=torch.int32, device=dev)
    if e:
        key = (er // 16) * nch + ec // 256
        order = torch.argsort(key, stable=True)
        ks = key[order]
        rank = torch.arange(e, device=dev) - torch.searchsorted(ks, ks)
        if int(rank.max()) >= PK2_ECAP:
            return None
        tab[ks, rank, 0] = ((er % 16) | ((ec % 256) << 4))[order].to(torch.int32)
        tab[ks, rank, 1] = val[order].view(torch.int32)
    return scale.contiguous(), tab.view(T, nch, PK2_ECAP, 2).contiguous()


def _pk2_smem(fmt, m, nw, cs, k):
    """pk2_smem() of pk2.cu: shared memory bytes of a pk2 CTA."""
    nt = 1 if m <= 8 else (2 if m <= 16 else 4)
    kslice, tok, rps = k // cs, 8 * nt, 16 * nw // cs
    b = tok * (kslice * 2 + 16) + 16 * nw * tok * 4
    if fmt == 1:
        b += ((rps + 3) // 4) * 16 + nw * (kslice // 256) * PK2_ECAP * 8
    return b


def _pk_weights(st, layer, fmt):
    """The pk2 layout of st[layer]: BF16 fragments, or the 12-bit planes with their scale and escape
    tables (built once, cached; a layer whose escapes overflow the table raises)."""
    key = ("pk", layer, fmt)
    t = st["tiled"].get(key)
    if t is None:
        w = st[layer]
        if fmt:
            pk = pack_c12(w)
            tabs = pk2_tables(pk, w.shape[0], w.shape[1])
            t = {"a": pk["a"], "c": pk["c"], "scale": tabs[0], "esc": tabs[1]} if tabs is not None else "overflow"
        else:
            t = pack_bf16(w)
        st["tiled"][key] = t
    if isinstance(t, str):
        raise ValueError(f"pk2: {layer} escapes overflow the table")
    return t


def _pk_cands(layer, m, n, k):
    """pk2 configurations whose grid (row blocks x K slices) is 64-240 CTAs (12 warps: 12-bit, pf 8;
    BF16 with 16 warps: pf 4)."""
    out = []
    for nw in (8, 12, 16):
        if n % (16 * nw):
            continue
        rb = n // (16 * nw)
        for cs in (1, 2, 4, 8, 16):
            if 64 <= rb * cs <= 240:
                out += [("pk", (fmt, nw, cs, pf)) for fmt in (1, 0) for pf in (8, 4)
                        if _fits(("pk", (fmt, nw, cs, pf)), m, n, k)
                        and (nw != 12 or (fmt, pf) == (1, 8)) and (nw, fmt, pf) != (16, 0, 8)]
    return out


def _ctiled(st, layer, bn, bk):
    """The compressed planes of st[layer] in [bn, bk] tiles, each tile contiguous (as _tiled)."""
    key = ("c", layer, bn, bk)
    t = st["tiled"].get(key)
    if t is None:
        cw = st["comp"][layer]
        a, c = cw["a"], cw["c"]
        n, k = a.shape
        t = st["tiled"][key] = (a.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous(),
                                c.view(n // bn, bn, k // bk, bk // 2).permute(0, 2, 1, 3).contiguous())
    return t


# The compressed one-token kernel in CUDA C++, built with load_inline at prepare() time. Triton
# hands inline asm its inputs in 16-bit pieces, and repacking the loaded bytes cost more than
# decoding them; here each lane decodes straight from its 16-byte and 8-byte loads. A CTA owns
# 1-4 rows and its warps split K, so even the 1,024-row unpooler slice fills the GPU.
_CGEMV12_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>


__device__ __forceinline__ unsigned int cg_prmt(unsigned int a, unsigned int sel) {
    unsigned int d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(a), "r"(sel));
    return d;
}

// Two weights as a BF16 pair (low half = even weight): sign-extend their sign|mantissa bytes
// into the 16-bit lanes, keep sign and mantissa, OR in each lane's exponent (code + row base).
__device__ __forceinline__ unsigned int cg_pair(unsigned int a4, unsigned int sel, unsigned int cb, unsigned int base2) {
    unsigned int x = ((cb << 7) | (cb << 19)) & 0x07800780u;
    return (cg_prmt(a4, sel) & 0x807F807Fu) | (x + base2);
}

__device__ __forceinline__ float cg_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int ROWS>
__global__ void __launch_bounds__(512) cgemv12_kernel(
        const unsigned char* __restrict__ A, const unsigned char* __restrict__ C, const int* __restrict__ base,
        const int* __restrict__ eoff, const int* __restrict__ en, const int* __restrict__ ek,
        const float* __restrict__ ev, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int N, int K) {
    __shared__ float part[16][ROWS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int row0 = blockIdx.x * ROWS;
    const int k_len = K / warps, k_lo = warp * k_len;

    // Warp 0's lane j fetches this CTA's j-th escape now, so the loads overlap the main loop.
    const int j_lo = eoff[row0], j_hi = eoff[row0 + ROWS];
    int e_row = -1;
    float e_floor = 0.f, e_val = 0.f;
    if (warp == 0 && j_lo + lane < j_hi) {
        const int j = j_lo + lane;
        const float xk = __bfloat162float(x[ek[j]]);
        e_row = en[j] - row0;
        e_floor = xk * __uint_as_float(((unsigned int)base[en[j]]) << 23);
        e_val = xk * ev[j];
    }

    unsigned int base2[ROWS];
    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const unsigned int b = (unsigned int)base[row0 + r];
        base2[r] = (b << 7) | (b << 23);
        acc[r] = 0.f;
    }
    #pragma unroll 2
    for (int k = k_lo + lane * 16; k < k_lo + k_len; k += 512) {
        const uint4 x0 = *reinterpret_cast<const uint4*>(x + k);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x + k + 8);
        const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const size_t row = (size_t)(row0 + r);
            const uint4 a = *reinterpret_cast<const uint4*>(A + row * K + k);
            const uint2 c = *reinterpret_cast<const uint2*>(C + row * (K >> 1) + (k >> 1));
            const unsigned int aw[4] = {a.x, a.y, a.z, a.w};
            const unsigned int cw[2] = {c.x, c.y};
            float s = 0.f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {  // pair p = weights k+2p, k+2p+1
                const unsigned int cb = (cw[p >> 2] >> (8 * (p & 3))) & 0xFFu;
                const unsigned int w = cg_pair(aw[p >> 1], (p & 1) ? 0xB3A2u : 0x9180u, cb, base2[r]);
                s = fmaf(__uint_as_float(w << 16), __uint_as_float(xw[p] << 16), s);
                s = fmaf(__uint_as_float(w & 0xFFFF0000u), __uint_as_float(xw[p] & 0xFFFF0000u), s);
            }
            acc[r] += s;
        }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float s = cg_warp_sum(acc[r]);
        if (lane == 0) part[warp][r] = s;
    }
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        // Escapes decoded as the window floor: take that out, then add their exact value.
        const float total = cg_warp_sum(lane < warps ? part[lane][r] : 0.f);
        const float floors = cg_warp_sum(e_row == r ? e_floor : 0.f);
        const float vals = cg_warp_sum(e_row == r ? e_val : 0.f);
        if (lane == 0) {
            float res = (total - floors) + vals;
            for (int j = j_lo + 32; j < j_hi; ++j) {  // more escapes than lanes (rare)
                if (en[j] - row0 != r) continue;
                const float xk = __bfloat162float(x[ek[j]]);
                res -= xk * __uint_as_float(((unsigned int)base[en[j]]) << 23);
                res += xk * ev[j];
            }
            out[row0 + r] = __float2bfloat16(res);
        }
    }
}


void cgemv12(torch::Tensor A, torch::Tensor C, torch::Tensor base, torch::Tensor eoff, torch::Tensor en,
             torch::Tensor ek, torch::Tensor ev, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K,
             int64_t rows, int64_t warps) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid((unsigned)(N / rows)), block((unsigned)(warps * 32));
    auto a = (const unsigned char*)A.data_ptr();
    auto c = (const unsigned char*)C.data_ptr();
    auto b = (const int*)base.data_ptr();
    auto eo = (const int*)eoff.data_ptr();
    auto en_ = (const int*)en.data_ptr();
    auto ek_ = (const int*)ek.data_ptr();
    auto ev_ = (const float*)ev.data_ptr();
    auto x_ = (const __nv_bfloat16*)x.data_ptr();
    auto o = (__nv_bfloat16*)out.data_ptr();
    if (rows == 1) cgemv12_kernel<1><<<grid, block, 0, stream>>>(a, c, b, eo, en_, ek_, ev_, x_, o, (int)N, (int)K);
    else if (rows == 2) cgemv12_kernel<2><<<grid, block, 0, stream>>>(a, c, b, eo, en_, ek_, ev_, x_, o, (int)N, (int)K);
    else cgemv12_kernel<4><<<grid, block, 0, stream>>>(a, c, b, eo, en_, ek_, ev_, x_, o, (int)N, (int)K);
}


__device__ __forceinline__ unsigned int cm_prmt(unsigned int a, unsigned int sel) {
    unsigned int d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(a), "r"(sel));
    return d;
}
// A pair's BF16 bits from its exponent field x (already shifted into both 16-bit lanes): sign-extend
// the two sign|mantissa bytes into the lanes, keep sign and mantissa, add base and exponents.
__device__ __forceinline__ unsigned int cm_pair(unsigned int a4, unsigned int sel, unsigned int x, unsigned int base2) {
    return (cm_prmt(a4, sel) & 0x807F807Fu) | (x + base2);
}
__device__ __forceinline__ void cm_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int NS, int MT, bool H2>
__global__ void __launch_bounds__(256) cmma12_kernel(
        const uint4* __restrict__ Ap, const uint2* __restrict__ Cp, const int* __restrict__ base,
        const int* __restrict__ eoff, const int* __restrict__ en, const int* __restrict__ ek,
        const float* __restrict__ ev, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int M, int N, int K) {
    extern __shared__ float red[];  // [warps][NS][MT * 16][8]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int slab0 = blockIdx.x * NS;
    const int row_lo = slab0 * 8;
    const int kblocks = K >> 6, kb_n = kblocks / warps, kb_lo = warp * kb_n;

    // Escapes of this CTA's rows: thread i fetches the i-th now (with x for token 0), so the
    // loads overlap the main loop.
    const int j_lo = eoff[row_lo], j_hi = eoff[row_lo + NS * 8];
    const int jj = j_lo + (int)threadIdx.x;
    int e_k = 0, e_r = -1;
    float e_floor = 0.f, e_val = 0.f, e_x0 = 0.f;
    if (jj < j_hi) {
        e_k = ek[jj];
        e_r = en[jj] - row_lo;
        e_floor = __uint_as_float(((unsigned int)base[en[jj]]) << 23);
        e_val = ev[jj];
        e_x0 = __bfloat162float(x[e_k]);
    }

    unsigned int base2[NS];
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        const unsigned int b = (unsigned int)base[(slab0 + s) * 8 + g];
        base2[s] = (b << 7) | (b << 23);
    }
    float acc[NS][MT][4];
    #pragma unroll
    for (int s = 0; s < NS; ++s)
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[s][mt][i] = 0.f;

    // Running pointers. Token rows past M read row M - 1: their outputs are never stored.
    const size_t slab_stride = (size_t)kblocks * 32;
    const uint4* ap = Ap + ((size_t)slab0 * kblocks + kb_lo) * 32 + lane;
    const uint2* cp = Cp + ((size_t)slab0 * kblocks + kb_lo) * 32 + lane;
    const uint4* xp[MT][2];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = min(mt * 16 + g + 8 * h, M - 1);
            xp[mt][h] = reinterpret_cast<const uint4*>(x + (size_t)r * K + kb_lo * 64 + 16 * tig);
        }

    #pragma unroll 2
    for (int it = 0; it < kb_n; ++it) {
        uint4 a[NS];
        uint2 c[NS];
        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            a[s] = ap[s * slab_stride];
            c[s] = cp[s * slab_stride];
        }
        unsigned int xw[MT][2][8];  // [m tile][token g / g + 8][word: k pair 16t + 2w]
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int h = 0; h < (H2 ? 2 : 1); ++h) {
                const uint4 v0 = xp[mt][h][0], v1 = xp[mt][h][1];
                xw[mt][h][0] = v0.x; xw[mt][h][1] = v0.y; xw[mt][h][2] = v0.z; xw[mt][h][3] = v0.w;
                xw[mt][h][4] = v1.x; xw[mt][h][5] = v1.y; xw[mt][h][6] = v1.z; xw[mt][h][7] = v1.w;
            }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned int af[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                af[mt][0] = xw[mt][0][2 * ks];
                af[mt][2] = xw[mt][0][2 * ks + 1];
                af[mt][1] = H2 ? xw[mt][1][2 * ks] : af[mt][0];      // tokens g + 8: unused when M <= 8
                af[mt][3] = H2 ? xw[mt][1][2 * ks + 1] : af[mt][2];
            }
            #pragma unroll
            for (int s = 0; s < NS; ++s) {
                const unsigned int aw = ks == 0 ? a[s].x : ks == 1 ? a[s].y : ks == 2 ? a[s].z : a[s].w;
                // This k-step's two code bytes [c_q1 | c_q0]: shift each nibble into its lane's
                // exponent field (bits 7-10 and 23-26) without extracting the bytes first.
                unsigned int x0, x1;
                if (ks & 1) {
                    const unsigned int h = (ks < 2 ? c[s].x : c[s].y) >> 16;
                    x0 = ((h << 7) | (h << 19)) & 0x07800780u;
                    x1 = ((h >> 1) | (h << 11)) & 0x07800780u;
                } else {
                    const unsigned int h = (ks < 2 ? c[s].x : c[s].y) << 16;
                    x0 = ((h >> 9) | (h << 3)) & 0x07800780u;
                    x1 = ((h >> 17) | (h >> 5)) & 0x07800780u;
                }
                const unsigned int b0 = cm_pair(aw, 0x9180u, x0, base2[s]);
                const unsigned int b1 = cm_pair(aw, 0xB3A2u, x1, base2[s]);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) cm_mma(acc[s][mt], af[mt], b0, b1);
            }
        }
        ap += 32;
        cp += 32;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int h = 0; h < 2; ++h) xp[mt][h] += 8;
    }

    // Partial sums -> shared memory: lane holds C[t = mt*16 + g (+8)][n = 2 tig (+1)].
    const int TT = MT * 16;
    #pragma unroll
    for (int s = 0; s < NS; ++s)
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float* p = red + ((warp * NS + s) * TT + mt * 16 + g) * 8 + 2 * tig;
            p[0] = acc[s][mt][0];
            p[1] = acc[s][mt][1];
            p[8 * 8] = acc[s][mt][2];
            p[8 * 8 + 1] = acc[s][mt][3];
        }
    __syncthreads();
    const int cells = NS * TT * 8;
    for (int i = threadIdx.x; i < cells; i += blockDim.x) {
        float v = 0.f;
        for (int w = 0; w < warps; ++w) v += red[w * cells + i];
        red[i] = v;
    }
    __syncthreads();
    // Escapes decoded as the window floor: take that out of every token, then add the exact value.
    for (int pass = 0; pass < 2; ++pass) {
        if (e_r >= 0) {
            const int s = e_r >> 3, n = e_r & 7;
            for (int t = 0; t < M; ++t) {
                const float xt = t == 0 ? e_x0 : __bfloat162float(x[(size_t)t * K + e_k]);
                atomicAdd(red + (s * TT + t) * 8 + n, pass == 0 ? -xt * e_floor : xt * e_val);
            }
        }
        for (int j = j_lo + (int)blockDim.x + (int)threadIdx.x; j < j_hi; j += blockDim.x) {  // more escapes than threads
            const int r = en[j] - row_lo, s = r >> 3, n = r & 7;
            const float fl = __uint_as_float(((unsigned int)base[en[j]]) << 23), val = ev[j];
            for (int t = 0; t < M; ++t) {
                const float xt = __bfloat162float(x[(size_t)t * K + ek[j]]);
                atomicAdd(red + (s * TT + t) * 8 + n, pass == 0 ? -xt * fl : xt * val);
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < NS * M * 8; i += blockDim.x) {
        const int s = i / (M * 8), t = (i / 8) % M, n = i & 7;
        out[(size_t)t * N + row_lo + s * 8 + n] = __float2bfloat16(red[(s * TT + t) * 8 + n]);
    }
}


void cmma12(torch::Tensor Ap, torch::Tensor Cp, torch::Tensor base, torch::Tensor eoff, torch::Tensor en,
            torch::Tensor ek, torch::Tensor ev, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N,
            int64_t K, int64_t ns, int64_t mt, int64_t h2, int64_t warps) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid((unsigned)(N / (8 * ns))), block((unsigned)(warps * 32));
    const size_t smem = (size_t)warps * ns * mt * 16 * 8 * sizeof(float);
    auto a = (const uint4*)Ap.data_ptr();
    auto c = (const uint2*)Cp.data_ptr();
    auto b = (const int*)base.data_ptr();
    auto eo = (const int*)eoff.data_ptr();
    auto en_ = (const int*)en.data_ptr();
    auto ek_ = (const int*)ek.data_ptr();
    auto ev_ = (const float*)ev.data_ptr();
    auto x_ = (const __nv_bfloat16*)x.data_ptr();
    auto o = (__nv_bfloat16*)out.data_ptr();
#define CMMA_LAUNCH(NS, MT, H2) cmma12_kernel<NS, MT, H2><<<grid, block, smem, stream>>>( \
        a, c, b, eo, en_, ek_, ev_, x_, o, (int)M, (int)N, (int)K)
    if (mt == 1 && !h2) {
        if (ns == 1) CMMA_LAUNCH(1, 1, false); else if (ns == 2) CMMA_LAUNCH(2, 1, false); else CMMA_LAUNCH(4, 1, false);
    } else if (mt == 1) {
        if (ns == 1) CMMA_LAUNCH(1, 1, true); else if (ns == 2) CMMA_LAUNCH(2, 1, true); else CMMA_LAUNCH(4, 1, true);
    } else {
        if (ns == 1) CMMA_LAUNCH(1, 2, true); else if (ns == 2) CMMA_LAUNCH(2, 2, true); else CMMA_LAUNCH(4, 2, true);
    }
}

// smma: a skinny tensor-core GEMM for few tokens, out[M, n] = x[M, K] @ W[:n]^T with FP32 sums.
// Grid (S, n / RB, ceil(M / MT)) in clusters of (S, 1, 1): CTA (q, rb, tg) multiplies weight rows
// [rb*RB, +RB) by tokens [tg*MT, +MT) over the q-th of S K slices, streaming KCH 64-k blocks per
// step through a 4-slot cp.async ring (3 steps in flight). The CTA's warps split rows (WR), token
// tiles (WT) and the k-blocks of a step (WK). The S CTAs of a cluster then add their partials
// through distributed shared memory, each storing 1/S of the rows: no second kernel, no partials
// in global memory, no atomics.
// W arrives in mma fragment order (_frag): per 64-k block, per 16-row tile, 2 KB per plane =
// [k-step s][lane] uint4, lane (g, t) holding its whole A fragment for k-step s: rows g, g + 8 at
// k 16t+4s..16t+4s+3 (words: row g k+0,1 | row g+8 k+0,1 | row g k+2,3 | row g+8 k+2,3). That is
// a permutation of k within the block (k-step s takes k 16t+4s..+3, not the mma's 2t.. and 2t+8..)
// which x's fragments follow too, so a lane reads 16 contiguous k of each token.
// HILO: the router's FP32 weight as BF16 hi and lo planes, both multiplied into one FP32 sum.
__device__ __forceinline__ void sm_cp16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void sm_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void sm_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void sm_mma(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                       unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Cluster barrier (release/acquire: shared-memory writes before it are visible to the cluster after).
__device__ __forceinline__ void sm_cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// V floats at the same shared-memory offset p in the cluster's CTA `rank`.
template <int V>
__device__ __forceinline__ void sm_ld_peer(float* v, const float* p, unsigned rank) {
    unsigned a;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"((unsigned)__cvta_generic_to_shared(p)), "r"(rank));
    if constexpr (V == 4)
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(a) : "memory");
    else if constexpr (V == 2)
        asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v[0]), "=f"(v[1]) : "r"(a) : "memory");
    else
        asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v[0]) : "r"(a) : "memory");
}
// This CTA's share of the cluster sum: rows [q*rq, +rq) of every token, V rows per thread step,
// added over the S CTAs' partials (token-major, row pitch PR) and stored as FP32 or BF16.
template <int V, bool F32>
__device__ __forceinline__ void sm_reduce(const float* part, int PR, int MT, int rq, int q, int S, int tg, int M,
                                          int n, int row0, void* out, int tid, int nthr) {
    const int rv = rq / V;
    for (int e = tid; e < MT * rv; e += nthr) {
        const int tok = e / rv, r = q * rq + (e - tok * rv) * V;
        float s[V];
        #pragma unroll
        for (int i = 0; i < V; ++i) s[i] = 0.f;
        for (int p = 0; p < S; ++p) {
            float v[V];
            sm_ld_peer<V>(v, part + tok * PR + r, (unsigned)p);
            #pragma unroll
            for (int i = 0; i < V; ++i) s[i] += v[i];
        }
        const int gt = tg * MT + tok;
        if (gt >= M) continue;
        const size_t o = (size_t)gt * n + row0 + r;
        if constexpr (F32) {
            float* d = reinterpret_cast<float*>(out) + o;
            if constexpr (V == 4) *reinterpret_cast<float4*>(d) = make_float4(s[0], s[1], s[2], s[3]);
            else if constexpr (V == 2) *reinterpret_cast<float2*>(d) = make_float2(s[0], s[1]);
            else d[0] = s[0];
        } else {
            __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(out) + o;
            if constexpr (V == 4) {
                const __nv_bfloat162 lo = __floats2bfloat162_rn(s[0], s[1]), hi = __floats2bfloat162_rn(s[2], s[3]);
                uint2 u;
                u.x = *reinterpret_cast<const unsigned*>(&lo);
                u.y = *reinterpret_cast<const unsigned*>(&hi);
                *reinterpret_cast<uint2*>(d) = u;
            } else if constexpr (V == 2) {
                *reinterpret_cast<__nv_bfloat162*>(d) = __floats2bfloat162_rn(s[0], s[1]);
            } else {
                d[0] = __float2bfloat16(s[0]);
            }
        }
    }
}

template <bool HILO, int RT, int NT>
__global__ void __launch_bounds__(512) smma_kernel(
        const unsigned char* __restrict__ W, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
        int M, int n, int K, int ntiles, int RB, int MT, int KCH, int WK) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int P = HILO ? 2 : 1;               // BF16 planes per weight
    constexpr int TILEB = P * 2048;               // one 16-row x 64-k tile, all planes
    const int S = gridDim.x, q = blockIdx.x, rb = blockIdx.y, tg = blockIdx.z;
    const int tid = threadIdx.x, nthr = blockDim.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rtiles = RB >> 4, WR = rtiles / RT, WT = MT / (8 * NT);
    const int wr = warp % WR, wt = (warp / WR) % WT, wk = warp / (WR * WT);
    const int nkb = (K / S) >> 6, kb0 = q * nkb, nch = nkb / KCH;
    const int run = rtiles * TILEB;               // a k-block's tiles of this CTA: contiguous in W
    const int SWB = KCH * run;
    constexpr int XR = 144;                       // a token's 64 k, padded: conflict-free fragment reads
    const int SXB = MT * XR;                      // x of one k-block: [MT][XR]
    const int SLOT = SWB + KCH * SXB;

    auto load = [&](int c) {
        unsigned char* sw = smem + (c & 3) * SLOT;
        unsigned char* sx = sw + SWB;
        const int kb = kb0 + c * KCH;
        for (int kk = 0; kk < KCH; ++kk) {
            const unsigned char* src = W + ((size_t)(kb + kk) * ntiles + (size_t)rb * rtiles) * TILEB;
            for (int i = tid * 16; i < run; i += nthr * 16) sm_cp16(sw + kk * run + i, src + i);
        }
        for (int i = tid; i < MT * 8; i += nthr) {  // token i / 8, 16-byte piece i % 8 of each k-block
            const int tok = i >> 3, p8 = i & 7;
            const int row = min(tg * MT + tok, M - 1);  // tokens past M: computed, never stored
            const __nv_bfloat16* src = x + (size_t)row * K + (size_t)kb * 64 + p8 * 8;
            for (int kk = 0; kk < KCH; ++kk) sm_cp16(sx + kk * SXB + tok * XR + p8 * 16, src + kk * 64);
        }
    };

    float acc[RT][NT][4];
    #pragma unroll
    for (int i = 0; i < RT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (c < nch) load(c);
        sm_commit();
    }
    for (int c = 0; c < nch; ++c) {
        sm_wait<2>();
        __syncthreads();                          // step c landed; every warp is done with step c - 1
        if (c + 3 < nch) load(c + 3);             // ... whose slot this refills
        sm_commit();
        const unsigned char* wq = smem + (c & 3) * SLOT + (wk * rtiles + wr * RT) * TILEB + lane * 16;
        const unsigned char* xq = smem + (c & 3) * SLOT + SWB + wk * SXB + (wt * NT * 8 + g) * XR + t * 32;
        for (int kk = wk; kk < KCH; kk += WK, wq += WK * run, xq += WK * SXB) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {         // k-steps 2h, 2h + 1: x words of k 16t+8h..16t+8h+7
                uint4 a[RT][P][2], bx[NT];
                #pragma unroll
                for (int i = 0; i < RT; ++i)
                    #pragma unroll
                    for (int pl = 0; pl < P; ++pl)
                        #pragma unroll
                        for (int u = 0; u < 2; ++u)
                            a[i][pl][u] = *reinterpret_cast<const uint4*>(wq + i * TILEB + pl * 2048 + (2 * h + u) * 512);
                #pragma unroll
                for (int j = 0; j < NT; ++j) bx[j] = *reinterpret_cast<const uint4*>(xq + j * 8 * XR + h * 16);
                #pragma unroll
                for (int i = 0; i < RT; ++i)
                    #pragma unroll
                    for (int pl = 0; pl < P; ++pl)
                        #pragma unroll
                        for (int j = 0; j < NT; ++j) {
                            const uint4 a0 = a[i][pl][0], a1 = a[i][pl][1];
                            sm_mma(acc[i][j], a0.x, a0.y, a0.z, a0.w, bx[j].x, bx[j].y);
                            sm_mma(acc[i][j], a1.x, a1.y, a1.z, a1.w, bx[j].z, bx[j].w);
                        }
            }
        }
    }
    sm_wait<0>();
    __syncthreads();

    // Partials -> shared memory, token-major [WK][MT][RB + 4] (reusing the ring): lane holds rows
    // g and g + 8 of each tile for tokens 2t and 2t + 1 of each 8-token tile.
    float* part = reinterpret_cast<float*>(smem);
    const int PR = RB + 4;
    float* mine = part + (size_t)wk * MT * PR;
    #pragma unroll
    for (int i = 0; i < RT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int row = (wr * RT + i) * 16 + g, tok = (wt * NT + j) * 8 + 2 * t;
            mine[tok * PR + row] = acc[i][j][0];
            mine[(tok + 1) * PR + row] = acc[i][j][1];
            mine[tok * PR + row + 8] = acc[i][j][2];
            mine[(tok + 1) * PR + row + 8] = acc[i][j][3];
        }
    if (WK > 1) {                                 // the K-splitting warps' sums first, in this CTA
        __syncthreads();
        for (int e = tid; e < MT * RB; e += nthr) {
            const int o = (e / RB) * PR + e % RB;
            float v = part[o];
            for (int w = 1; w < WK; ++w) v += part[(size_t)w * MT * PR + o];
            part[o] = v;
        }
    }
    sm_cluster_sync();                            // every CTA's partials are in place (q = cluster rank)
    const int rq = RB / S;                        // this CTA adds up and stores rows [q*rq, +rq)
    if ((rq & 3) == 0) sm_reduce<4, HILO>(part, PR, MT, rq, q, S, tg, M, n, rb * RB, out, tid, nthr);
    else if ((rq & 1) == 0) sm_reduce<2, HILO>(part, PR, MT, rq, q, S, tg, M, n, rb * RB, out, tid, nthr);
    else sm_reduce<1, HILO>(part, PR, MT, rq, q, S, tg, M, n, rb * RB, out, tid, nthr);
    sm_cluster_sync();                            // keep the partials alive until all are read
}

#define SM_CHECK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { cudaGetLastError(); \
        TORCH_CHECK(false, "smma: ", cudaGetErrorString(e_)); } } while (0)

template <bool HILO, int RT, int NT>
static void smma_go(const unsigned char* W, const __nv_bfloat16* x, void* out, int M, int n, int K, int ntiles,
                    int RB, int MT, int KCH, int WK, int S, cudaStream_t stream) {
    auto kern = smma_kernel<HILO, RT, NT>;
    static bool ready = false;  // allow all 227 KB of shared memory and 16-CTA clusters (set once)
    if (!ready) {
        SM_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
        SM_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    const int warps = (RB / 16 / RT) * (MT / (8 * NT)) * WK;
    const size_t slot = (size_t)KCH * (RB / 16) * (HILO ? 4096 : 2048) + (size_t)KCH * MT * 144;
    const size_t smem = std::max(4 * slot, (size_t)WK * MT * (RB + 4) * 4);
    TORCH_CHECK(warps >= 1 && warps <= 16 && smem <= 232448 && n % RB == 0 && S <= 16, "smma: bad config");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)S, (unsigned)(n / RB), (unsigned)((M + MT - 1) / MT));
    cfg.blockDim = dim3((unsigned)(warps * 32));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    SM_CHECK(cudaLaunchKernelEx(&cfg, kern, W, x, out, M, n, K, ntiles, RB, MT, KCH, WK));
}

void smma(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t n, int64_t K, int64_t ntiles,
          int64_t RB, int64_t MT, int64_t KCH, int64_t WK, int64_t S, int64_t RT, int64_t NT, int64_t hilo) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto w = (const unsigned char*)W.data_ptr();
    auto x_ = (const __nv_bfloat16*)x.data_ptr();
    void* o = out.data_ptr();
#define SMMA_GO(H, R, T) smma_go<H, R, T>(w, x_, o, (int)M, (int)n, (int)K, (int)ntiles, (int)RB, (int)MT, \
                                          (int)KCH, (int)WK, (int)S, stream)
    if (hilo) {
        TORCH_CHECK(RT == 1, "smma: router kernels have RT 1");
        if (NT == 1) SMMA_GO(true, 1, 1);
        else if (NT == 2) SMMA_GO(true, 1, 2);
        else if (NT == 4) SMMA_GO(true, 1, 4);
        else if (NT == 8) SMMA_GO(true, 1, 8);
        else TORCH_CHECK(false, "smma: no router kernel for NT ", NT);
    } else if (RT == 1) {
        if (NT == 1) SMMA_GO(false, 1, 1);
        else if (NT == 2) SMMA_GO(false, 1, 2);
        else if (NT == 4) SMMA_GO(false, 1, 4);
        else TORCH_CHECK(false, "smma: no kernel for NT ", NT);
    } else if (RT == 2) {
        if (NT == 1) SMMA_GO(false, 2, 1);
        else if (NT == 2) SMMA_GO(false, 2, 2);
        else if (NT == 4) SMMA_GO(false, 2, 4);
        else TORCH_CHECK(false, "smma: no kernel for NT ", NT);
    } else if (RT == 3) {
        if (NT == 1) SMMA_GO(false, 3, 1);
        else if (NT == 2) SMMA_GO(false, 3, 2);
        else if (NT == 4) SMMA_GO(false, 3, 4);
        else TORCH_CHECK(false, "smma: no kernel for NT ", NT);
    } else {
        TORCH_CHECK(false, "smma: no kernel for RT ", RT);
    }
}

// How many clusters of S CTAs (threads each, smem bytes of shared memory) the GPU runs at once.
int64_t smma_clusters(int64_t S, int64_t threads, int64_t smem) {
    auto kern = smma_kernel<false, 1, 1>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)S, 128, 1);
    cfg.blockDim = dim3((unsigned)threads);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int count = 0;
    if (cudaOccupancyMaxActiveClusters(&count, kern, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return count;
}

// ---- One-token projections, one wave (g1) --------------------------------------------------------
// out[n] = W[n, :] . x for one token. The grid is one wave (two CTAs per SM): CTA b owns rows
// [b N / G, (b + 1) N / G) over the whole of K, so no partial sums cross CTAs. Its 16 warps are
// KW (= K / 512) along K by 16 / KW along rows: a warp's lane always covers the same 16 columns,
// so it loads its x values once, and every row it owns costs it one 16-column step (12-bit: a
// 16-byte sign|mantissa load and an 8-byte exponent-code load; BF16: two 16-byte loads; FP32: four),
// U rows in flight at a time. Lane partials reduce across the warp; the KW warps of a row add
// up in shared memory, where 12-bit escapes (weights below the row's exponent window, decoded as
// the window floor) get their exact value back.
// FMT: 0 BF16 weights [N, K]; 1 12-bit planes (A [N, K] sign|mantissa, C [N, K / 2] code pairs,
// base [N], escapes eoff [N + 1] / ek / ev sorted by row); 2 FP32 weights [N, K] (FP32 output).
namespace {
constexpr int G1_MAXR = 64;        // rows per CTA at most
}

__device__ __forceinline__ unsigned int g1_prmt(unsigned int a, unsigned int sel) {
    unsigned int d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(a), "r"(sel));
    return d;
}
// A pair of 12-bit weights as BF16 bits (low half = even weight): the sign|mantissa bytes sign-extended
// into the 16-bit lanes, sign and mantissa kept, each lane's exponent (code + row base) ORed in.
__device__ __forceinline__ unsigned int g1_pair(unsigned int a4, unsigned int sel, unsigned int cb, unsigned int base2) {
    const unsigned int x = ((cb << 7) | (cb << 19)) & 0x07800780u;
    return (g1_prmt(a4, sel) & 0x807F807Fu) | (x + base2);
}
__device__ __forceinline__ float g1_bf_lo(unsigned int w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float g1_bf_hi(unsigned int w) { return __uint_as_float(w & 0xFFFF0000u); }

template <int FMT, int KW, int G1_U>
__global__ void __launch_bounds__(512, 1) g1_kernel(
        const void* __restrict__ W, const unsigned char* __restrict__ C, const int* __restrict__ base,
        const int* __restrict__ eoff, const int* __restrict__ ek, const float* __restrict__ ev,
        const __nv_bfloat16* __restrict__ x, void* __restrict__ out, int N, int K) {
    constexpr int RW = 16 / KW;
    __shared__ float part[KW][G1_MAXR];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kw = warp % KW, rw = warp / KW;
    const int G = (int)gridDim.x, b = (int)blockIdx.x;
    const int r0 = (int)((long long)b * N / G), r1 = (int)((long long)(b + 1) * N / G);
    const int nr = r1 - r0;
    const int col = kw * 512 + lane * 16;  // this lane's 16 columns

    // x for those columns, as 8 BF16 pairs (FP32 math).
    const uint4 x0 = *reinterpret_cast<const uint4*>(x + col);
    const uint4 x1 = *reinterpret_cast<const uint4*>(x + col + 8);
    const unsigned int xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};

    // Rows rw, rw + RW, ... of the CTA, G1_U at a time: all loads of a batch out before any math.
    for (int i0 = rw; i0 < nr; i0 += RW * G1_U) {
        float s[G1_U];
        if (FMT == 1) {
            uint4 a[G1_U];
            uint2 c[G1_U];
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                if (i < nr) {
                    const size_t row = (size_t)(r0 + i);
                    a[u] = *reinterpret_cast<const uint4*>(reinterpret_cast<const unsigned char*>(W) + row * K + col);
                    c[u] = *reinterpret_cast<const uint2*>(C + row * (K >> 1) + (col >> 1));
                }
            }
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                s[u] = 0.f;
                if (i < nr) {
                    const unsigned int bb = (unsigned int)base[r0 + i];
                    const unsigned int base2 = (bb << 7) | (bb << 23);
                    const unsigned int aw[4] = {a[u].x, a[u].y, a[u].z, a[u].w};
                    const unsigned int cw[2] = {c[u].x, c[u].y};
                    float acc = 0.f;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {  // pair p = columns col + 2p, col + 2p + 1
                        const unsigned int cb = (cw[p >> 2] >> (8 * (p & 3))) & 0xFFu;
                        const unsigned int w = g1_pair(aw[p >> 1], (p & 1) ? 0xB3A2u : 0x9180u, cb, base2);
                        acc = fmaf(g1_bf_lo(w), g1_bf_lo(xw[p]), acc);
                        acc = fmaf(g1_bf_hi(w), g1_bf_hi(xw[p]), acc);
                    }
                    s[u] = acc;
                }
            }
        } else if (FMT == 0) {
            uint4 a[G1_U][2];
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                if (i < nr) {
                    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(W) + (size_t)(r0 + i) * K + col;
                    a[u][0] = *reinterpret_cast<const uint4*>(wr);
                    a[u][1] = *reinterpret_cast<const uint4*>(wr + 8);
                }
            }
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                s[u] = 0.f;
                if (i < nr) {
                    const unsigned int aw[8] = {a[u][0].x, a[u][0].y, a[u][0].z, a[u][0].w,
                                                a[u][1].x, a[u][1].y, a[u][1].z, a[u][1].w};
                    float acc = 0.f;
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        acc = fmaf(g1_bf_lo(aw[p]), g1_bf_lo(xw[p]), acc);
                        acc = fmaf(g1_bf_hi(aw[p]), g1_bf_hi(xw[p]), acc);
                    }
                    s[u] = acc;
                }
            }
        } else {
            float4 a[G1_U][4];
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                if (i < nr) {
                    const float4* wr = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(W) + (size_t)(r0 + i) * K + col);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) a[u][q] = wr[q];
                }
            }
            #pragma unroll
            for (int u = 0; u < G1_U; ++u) {
                const int i = i0 + u * RW;
                s[u] = 0.f;
                if (i < nr) {
                    float acc = 0.f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        acc = fmaf(a[u][q].x, g1_bf_lo(xw[2 * q]), acc);
                        acc = fmaf(a[u][q].y, g1_bf_hi(xw[2 * q]), acc);
                        acc = fmaf(a[u][q].z, g1_bf_lo(xw[2 * q + 1]), acc);
                        acc = fmaf(a[u][q].w, g1_bf_hi(xw[2 * q + 1]), acc);
                    }
                    s[u] = acc;
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < G1_U; ++u) {
            float v = s[u];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            const int i = i0 + u * RW;
            if (lane == 0 && i < nr) part[kw][i] = v;
        }
    }
    __syncthreads();
    // Row totals; 12-bit escapes: take out the window floor they decoded as, add their exact value.
    for (int i = tid; i < nr; i += 512) {
        float t = 0.f;
        #pragma unroll
        for (int q = 0; q < KW; ++q) t += part[q][i];
        const int row = r0 + i;
        if (FMT == 1) {
            const float flo = __uint_as_float(((unsigned int)base[row]) << 23);
            for (int j = eoff[row]; j < eoff[row + 1]; ++j) t += __bfloat162float(x[ek[j]]) * (ev[j] - flo);
        }
        if (FMT == 2) reinterpret_cast<float*>(out)[row] = t;
        else reinterpret_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16(t);
    }
}

// fmt 0 BF16 (W), 1 12-bit (W = A plane, C, base, eoff, ek, ev), 2 FP32 (W); grid = CTAs (one wave);
// u = rows in flight per warp (2, 4 or 8; FP32 at most 4).
void g1(torch::Tensor W, torch::Tensor C, torch::Tensor base, torch::Tensor eoff, torch::Tensor ek, torch::Tensor ev,
        torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t fmt, int64_t grid, int64_t u) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const void* w = W.data_ptr();
    const unsigned char* c = fmt == 1 ? (const unsigned char*)C.data_ptr() : nullptr;
    const int* bs = fmt == 1 ? (const int*)base.data_ptr() : nullptr;
    const int* eo = fmt == 1 ? (const int*)eoff.data_ptr() : nullptr;
    const int* ek_ = fmt == 1 ? (const int*)ek.data_ptr() : nullptr;
    const float* ev_ = fmt == 1 ? (const float*)ev.data_ptr() : nullptr;
    auto x_ = (const __nv_bfloat16*)x.data_ptr();
    void* o = out.data_ptr();
    const dim3 g((unsigned)grid), blk(512);
#define G1_LAUNCH(F, KWV) \
    if (u == 8 && F != 2) g1_kernel<F, KWV, (F == 2 ? 4 : 8)><<<g, blk, 0, stream>>>(w, c, bs, eo, ek_, ev_, x_, o, (int)N, (int)K); \
    else if (u == 2) g1_kernel<F, KWV, 2><<<g, blk, 0, stream>>>(w, c, bs, eo, ek_, ev_, x_, o, (int)N, (int)K); \
    else g1_kernel<F, KWV, 4><<<g, blk, 0, stream>>>(w, c, bs, eo, ek_, ev_, x_, o, (int)N, (int)K)
#define G1_FMT(F) \
    if (K == 8192) { G1_LAUNCH(F, 16); } \
    else if (K == 4096) { G1_LAUNCH(F, 8); } \
    else if (K == 2048) { G1_LAUNCH(F, 4); } \
    else { G1_LAUNCH(F, 2); }
    if (fmt == 0) { G1_FMT(0) }
    else if (fmt == 1) { G1_FMT(1) }
    else { G1_FMT(2) }
#undef G1_FMT
#undef G1_LAUNCH
}

// ---- pk2: few-token projections on tensor cores, K split inside a cluster -------------------------
// out[t, n] = x[t, :] . W[n, :] for t < m <= 32 (NT 8-token tiles). A CTA of NW warps owns NW 16-row
// tiles, one per warp; the S CTAs of a cluster split K (cluster rank s takes slice s). The CTA first
// stages its slice of x in shared memory (ldmatrix B fragments; absent tokens' rows zero) and, for
// 12-bit weights, the scales of the rows it will finish and its tiles' escape entries in the slice.
// Each warp streams its tile's slice of fragment-ordered weights straight into registers, PF groups of
// two k16 steps ahead (12-bit: a 16-byte sign|mantissa load and an 8-byte code load per group; BF16:
// two 16-byte loads), decodes and runs the mmas, with no barriers in the loop. 12-bit escapes (weights
// below their row's exponent window, which decode as the window floor 2^-15 before scaling) get their
// exact value back in the accumulators, from the staged x. Each lane then stores its partial sums
// straight into the shared memory of the cluster rank that finishes those rows (rank q: rows
// [q R / S, (q + 1) R / S) of the CTA's R = 16 NW); after one cluster barrier every rank adds its S
// partials, scales them (12-bit: 2^(base - 112)) and stores BF16. No global loads after the loop.
// 12-bit decode of a pair (pk_pack.py): sign-replicating byte permute, the code word shifted so the
// pair's codes sit in the exponent field and masked with the decode bias 112 ORed in, one lop3.
namespace {
constexpr int PK2_ECAP = 8;        // escape slots per (16-row tile, 256-column chunk)
}

__device__ __forceinline__ unsigned pk_sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned pk_prmt(unsigned a, unsigned sel) {
    unsigned d;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(d) : "r"(a), "r"(sel));
    return d;
}
__device__ __forceinline__ unsigned pk_lop_or(unsigned a, unsigned m, unsigned b) {  // (a & m) | b
    unsigned d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(m), "r"(b));
    return d;
}
// (a & 0x07800780) | 0x38003800: the pair's codes in the exponent field, bias 112 in its high bits.
__device__ __forceinline__ unsigned pk_codes(unsigned a) { return pk_lop_or(a, 0x07800780u, 0x38003800u); }
__device__ __forceinline__ void pk_mma(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pk_ldsm4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void pk_cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(pk_sa(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ unsigned pk_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void pk_st_cluster(unsigned local_addr, unsigned rank, float v) {
    unsigned ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}
__device__ __forceinline__ unsigned long long pk_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// Optional per-CTA phase timestamps (ns): prof[cta * 8 + slot], thread 0 (slot 6: the SM id).
#define PK_PROF(slot) do { if (prof && threadIdx.x == 0) prof[blockIdx.x * 8 + (slot)] = pk_now(); } while (0)

// Shared memory of a pk2 CTA: x [TOK][kslice + 8 BF16] | partials received [S][TOK][rps] FP32 |
// row scales [rps, rounded up to 4] | escape entries [NW][kslice / 256][ECAP] int2.
__host__ __device__ inline int pk2_smem(int fmt, int nt, int nw, int s, int K) {
    const int kslice = K / s, tok = 8 * nt, rps = 16 * nw / s;
    int b = tok * (kslice * 2 + 16) + 16 * nw * tok * 4;
    if (fmt == 1) b += ((rps + 3) / 4) * 16 + nw * (kslice / 256) * PK2_ECAP * 8;
    return b;
}

// PK_PF: groups of two k16 steps in flight per warp.
template <int FMT, int NT, int NW, int PK_PF>
__global__ void __launch_bounds__(NW * 32, 1) pk2_kernel(
        const uint4* __restrict__ Wa, const uint2* __restrict__ Wc, const float* __restrict__ scale,
        const int2* __restrict__ esc, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int m, int N, int K, int S, unsigned long long* __restrict__ prof) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int R = 16 * NW, TOK = 8 * NT;
    PK_PROF(0);
    if (prof && threadIdx.x == 0) {
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        prof[blockIdx.x * 8 + 6] = sm;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int s = (int)pk_rank(), rb = (int)blockIdx.x / S;
    const int kslice = K / S, k_lo = s * kslice;
    const int xrow = kslice * 2 + 16;                     // staged x row: kslice BF16 + 16 B (conflict-free ldmatrix)
    const int G = kslice / 32;                            // groups of two k16 steps per warp
    const int tile = rb * NW + warp;
    const int rps = R / S;                                // rows this rank finishes
    const int nch = kslice / 256;
    unsigned char* xsm = smem;
    float* recv = reinterpret_cast<float*>(smem + TOK * xrow);
    float* ssc = recv + R * TOK;
    int2* sesc = reinterpret_cast<int2*>(ssc + ((rps + 3) & ~3));
    // Arrive now, wait before the first remote store: every rank of the cluster has started by then.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    // Async copies first: x's slice (absent tokens' rows zero) and, for 12-bit, scales and escapes.
    // (Staging x in chunks, waited for inside the loop, was slower: the first chunk is latency-bound
    // anyway and the extra barriers cost the loop ~20%.)
    {
        const int chunks = kslice / 8;                    // 16-byte pieces per row
        for (int i = tid; i < TOK * chunks; i += NW * 32) {
            const int t = i / chunks, ch = i % chunks;
            unsigned char* dst = xsm + t * xrow + ch * 16;
            if (t < m) pk_cp16(dst, x + (size_t)t * K + k_lo + ch * 8);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (FMT == 1) {
            if (tid < rps / 4) pk_cp16(ssc + tid * 4, scale + (size_t)rb * R + s * rps + tid * 4);
            const int2* src = esc + ((size_t)tile * (K / 256) + k_lo / 256) * PK2_ECAP;
            for (int i = lane; i < nch * PK2_ECAP / 2; i += 32) pk_cp16(sesc + warp * nch * PK2_ECAP + i * 2, src + i * 2);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // Weights: the warp's first PK_PF groups.
    const size_t gidx0 = ((size_t)tile * (K / 32) + (size_t)(k_lo / 32)) * 32 + lane;  // in groups x lanes
    uint4 ra[PK_PF][2];
    uint2 rc[PK_PF];
    auto load = [&](int g, int u) {
        if (FMT == 1) {
            ra[u][0] = Wa[gidx0 + (size_t)g * 32];
            rc[u] = Wc[gidx0 + (size_t)g * 32];
        } else {
            ra[u][0] = Wa[(gidx0 + (size_t)g * 32) * 2];
            ra[u][1] = Wa[(gidx0 + (size_t)g * 32) * 2 + 1];
        }
    };
    #pragma unroll
    for (int u = 0; u < PK_PF; ++u)
        if (u < G) load(u, u);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    PK_PROF(1);

    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    const unsigned xs = pk_sa(xsm);
    for (int g0 = 0; g0 < G; g0 += PK_PF) {
        #pragma unroll
        for (int u = 0; u < PK_PF; ++u) {
            const int g = g0 + u;
            const uint4 a0 = ra[u][0], a1 = ra[u][1];
            const uint2 c = rc[u];
            if (g + PK_PF < G) load(g + PK_PF, u);
            unsigned bp2 = 0u, bp3 = 0u;                  // NT 1: the second k step's B fragments
            #pragma unroll
            for (int st = 0; st < 2; ++st) {              // the group's two k16 steps
                unsigned af[4];
                if (FMT == 1) {
                    const unsigned w0 = st ? a0.z : a0.x, w1 = st ? a0.w : a0.y, cw = st ? c.y : c.x;
                    af[0] = pk_lop_or(pk_prmt(w0, 0x9180u), 0x807F807Fu, pk_codes(cw << 7));
                    af[1] = pk_lop_or(pk_prmt(w0, 0xB3A2u), 0x807F807Fu, pk_codes(cw << 3));
                    af[2] = pk_lop_or(pk_prmt(w1, 0x9180u), 0x807F807Fu, pk_codes(cw >> 1));
                    af[3] = pk_lop_or(pk_prmt(w1, 0xB3A2u), 0x807F807Fu, pk_codes(cw >> 5));
                } else {
                    const uint4 a = st ? a1 : a0;
                    af[0] = a.x;
                    af[1] = a.y;
                    af[2] = a.z;
                    af[3] = a.w;
                }
                const int kk = (g * 2 + st) * 16;         // within the slice
                if (NT == 1) {
                    // One x4 covers both k steps of the group.
                    if (st == 0) {
                        unsigned b[4];
                        pk_ldsm4(b, xs + (lane & 7) * xrow + (kk + 8 * (lane >> 3)) * 2);
                        pk_mma(acc[0], af, b[0], b[1]);
                        bp2 = b[2];
                        bp3 = b[3];
                    } else {
                        pk_mma(acc[0], af, bp2, bp3);
                    }
                } else {
                    #pragma unroll
                    for (int p = 0; p < NT / 2; ++p) {    // two token tiles per x4
                        unsigned b[4];
                        pk_ldsm4(b, xs + (p * 16 + 8 * (lane >> 4) + (lane & 7)) * xrow + (kk + 8 * ((lane >> 3) & 1)) * 2);
                        pk_mma(acc[2 * p], af, b[0], b[1]);
                        pk_mma(acc[2 * p + 1], af, b[2], b[3]);
                    }
                }
            }
        }
    }
    PK_PROF(2);

    const int gq = lane >> 2, qq = lane & 3;
    // 12-bit escapes in this slice: acc = (acc - x 2^-15) + x v, v = the exact weight / 2^(base - 112)
    // (exact for a probe row: one nonzero x at the escaped column).
    // The warp reads its slots 32 at a time and walks only the filled ones (about one per warp).
    if (FMT == 1) {
        const int nslot = nch * PK2_ECAP;
        const int2* et = sesc + warp * nslot;
        for (int i0 = 0; i0 < nslot; i0 += 32) {
          const int2 mine = i0 + lane < nslot ? et[i0 + lane] : make_int2(-1, 0);
          unsigned filled = __ballot_sync(0xffffffffu, mine.x >= 0);
          while (filled) {
            const int src = __ffs(filled) - 1;
            filled &= filled - 1;
            const int meta = __shfl_sync(0xffffffffu, mine.x, src);
            const float v = __int_as_float(__shfl_sync(0xffffffffu, mine.y, src));
            if (gq != (meta & 7)) continue;
            const int col = ((i0 + src) / PK2_ECAP) * 256 + (meta >> 4);
            const bool hi = (meta & 8) != 0;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int t = nt * 8 + qq * 2 + j;
                    const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xsm + t * xrow + col * 2));
                    if (hi) acc[nt][2 + j] = (acc[nt][2 + j] - xv * 0x1p-15f) + xv * v;
                    else acc[nt][j] = (acc[nt][j] - xv * 0x1p-15f) + xv * v;
                }
          }
        }
    }
    // Partials into the finishing rank's shared memory: recv[s][t][row - q rps] at rank q.
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    {
        const unsigned rbase = pk_sa(recv);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = warp * 16 + gq + 8 * h;         // row within the CTA's R
            const int q = r / rps, rl = r - q * rps;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int t = nt * 8 + qq * 2 + j;
                    pk_st_cluster(rbase + (unsigned)(((s * TOK + t) * rps + rl) * 4), (unsigned)q, acc[nt][h * 2 + j]);
                }
        }
    }
    PK_PROF(3);
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    PK_PROF(4);
    // Rank s finishes rows [s rps, (s + 1) rps) of the CTA's R for every token below m.
    for (int e = tid; e < rps * m; e += NW * 32) {
        const int t = e / rps, rl = e - t * rps;
        float sum = 0.f;
        for (int q = 0; q < S; ++q) sum += recv[(q * TOK + t) * rps + rl];
        if (FMT == 1) sum *= ssc[rl];
        out[(size_t)t * N + (size_t)rb * R + s * rps + rl] = __float2bfloat16(sum);
    }
    PK_PROF(5);
}

// fmt 0: Wa = BF16 fragments [tiles][K/32][32][2 k steps][8] (Wc, scale, esc unused); fmt 1: 12-bit
// (Wa [tiles][K/32][32][16], Wc [tiles][K/32][32][2] words, scale [N] = 2^(base - 112), esc
// [tiles][K/256][ECAP] int2 = (row in tile | column in chunk << 4, or -1; exact weight / scale)).
// nw warps per CTA (8, 16; 12 for 12-bit with pf 8; BF16 with 16 only with pf 4), s = cluster size = K slices, pf = groups of two k16 steps in flight per
// warp (4 or 8); prof (int64, at least grid x 8 elements, or empty) gets each CTA's phase timestamps.
void pk2(torch::Tensor Wa, torch::Tensor Wc, torch::Tensor scale, torch::Tensor esc, torch::Tensor x, torch::Tensor out,
         int64_t m, int64_t N, int64_t K, int64_t fmt, int64_t nw, int64_t s, int64_t pf, torch::Tensor prof) {
    auto stream = at::cuda::getCurrentCUDAStream();
    unsigned long long* pr = prof.numel() >= 8 ? (unsigned long long*)prof.data_ptr() : nullptr;
    const int nt = (int)((m + 7) / 8) <= 1 ? 1 : ((m + 7) / 8 <= 2 ? 2 : 4);
    const int smem = pk2_smem((int)fmt, nt, (int)nw, (int)s, (int)K);
    TORCH_CHECK(smem <= 227 * 1024, "pk2: shared memory ", smem);
    const uint4* wa = (const uint4*)Wa.data_ptr();
    const uint2* wc = fmt == 1 ? (const uint2*)Wc.data_ptr() : nullptr;
    const float* sc = fmt == 1 ? (const float*)scale.data_ptr() : nullptr;
    const int2* es = fmt == 1 ? (const int2*)esc.data_ptr() : nullptr;
    const __nv_bfloat16* x_ = (const __nv_bfloat16*)x.data_ptr();
    __nv_bfloat16* o = (__nv_bfloat16*)out.data_ptr();
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(N / (16 * nw) * s));
    cfg.blockDim = dim3((unsigned)(nw * 32));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)s;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const int mi = (int)m, Ni = (int)N, Ki = (int)K, Si = (int)s;
#define PK_GO(F, T, W) do { \
        auto kern = pf == 8 ? pk2_kernel<F, T, W, 8> : pk2_kernel<F, T, W, 4>; \
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
        const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, wa, wc, sc, es, x_, o, mi, Ni, Ki, Si, pr); \
        if (err != cudaSuccess) { \
            cudaGetLastError();  /* clear it: a failed cluster launch must not surface in a later call */ \
            TORCH_CHECK(false, "pk2 launch: ", cudaGetErrorString(err)); \
        } \
    } while (0)
#define PK_GO4(F, T, W) do { \
        auto kern = pk2_kernel<F, T, W, 4>; \
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
        const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, wa, wc, sc, es, x_, o, mi, Ni, Ki, Si, pr); \
        if (err != cudaSuccess) { \
            cudaGetLastError(); \
            TORCH_CHECK(false, "pk2 launch: ", cudaGetErrorString(err)); \
        } \
    } while (0)
#define PK_NT(F, W) do { if (nt == 1) PK_GO(F, 1, W); else if (nt == 2) PK_GO(F, 2, W); else PK_GO(F, 4, W); } while (0)
    if (fmt == 1 && nw == 12) {
        TORCH_CHECK(pf == 8, "pk2: 12 warps need pf 8");
        auto go12 = [&](auto kern) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, wa, wc, sc, es, x_, o, mi, Ni, Ki, Si, pr);
            if (err != cudaSuccess) {
                cudaGetLastError();
                TORCH_CHECK(false, "pk2 launch: ", cudaGetErrorString(err));
            }
        };
        if (nt == 1) go12(pk2_kernel<1, 1, 12, 8>); else if (nt == 2) go12(pk2_kernel<1, 2, 12, 8>); else go12(pk2_kernel<1, 4, 12, 8>);
    }
    else if (fmt == 1) { if (nw == 16) PK_NT(1, 16); else PK_NT(1, 8); }
    else if (nw == 16) {  // BF16 with 16 warps: pf 4 only (pf 8 spills at 128 registers)
        TORCH_CHECK(pf == 4, "pk2: BF16 with 16 warps needs pf 4");
        if (nt == 1) PK_GO4(0, 1, 16); else if (nt == 2) PK_GO4(0, 2, 16); else PK_GO4(0, 4, 16);
    }
    else PK_NT(0, 8);
#undef PK_NT
#undef PK_GO4
#undef PK_GO
}

// ---- rk: the router (FP32 weights as BF16 hi + lo) for up to 32 tokens ----------------------------
// out[t, n] = x[t, :] . (hi[n, :] + lo[n, :]) in FP32 for t < m <= 32 (NT 8-token tiles). A CTA owns one
// 16-row tile and a K slice (cluster rank s of S); its NW warps split the slice again, G groups of two
// k16 steps each, and load all of their weights at once (per group and lane: hi and lo fragments of
// both k steps, four 16-byte loads, each warp-wide load 512 contiguous bytes), then run two mmas per
// k step (hi, lo) against x's slice staged in shared memory. The warps' partials add up in shared
// memory, go to the rank that finishes the rows (rank q: rows [q 16 / S, (q + 1) 16 / S) of the
// tile), one cluster barrier, and that rank adds the S partials and stores FP32.
__host__ __device__ inline int rk_smem(int nt, int nw, int s, int K) {
    const int kslice = K / s, tok = 8 * nt;
    const int xb = tok * (kslice * 2 + 16), pb = nw * 16 * tok * 4;
    return (xb > pb ? xb : pb) + 16 * tok * 4;
}

template <int NT, int NW, int G>
__global__ void __launch_bounds__(NW * 32, 1) rk_kernel(const uint4* __restrict__ Wp,
        const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int m, int N, int K, int S) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int TOK = 8 * NT;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int s = (int)pk_rank(), tile = (int)blockIdx.x / S;
    const int kslice = K / S, k_lo = s * kslice;
    const int xrow = kslice * 2 + 16;
    const int rps = 16 / S;
    const int xb = TOK * xrow, pb = NW * 16 * TOK * 4;
    unsigned char* xsm = smem;                            // x slice, later the warps' partials
    float* part = reinterpret_cast<float*>(smem);
    float* recv = reinterpret_cast<float*>(smem + (xb > pb ? xb : pb));  // [S][TOK][rps]
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    {
        const int chunks = kslice / 8;
        for (int i = tid; i < TOK * chunks; i += NW * 32) {
            const int t = i / chunks, ch = i % chunks;
            unsigned char* dst = xsm + t * xrow + ch * 16;
            if (t < m) pk_cp16(dst, x + (size_t)t * K + k_lo + ch * 8);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // All of this warp's weights: groups g_lo .. g_lo + G of the tile; per group [hi k0, hi k1, lo k0, lo k1][lane].
    const int g_lo = (k_lo + warp * (kslice / NW)) / 32;
    const uint4* src = Wp + ((size_t)tile * (K / 32) + g_lo) * 128 + lane;
    uint4 w[G][4];
    #pragma unroll
    for (int g = 0; g < G; ++g)
        #pragma unroll
        for (int q = 0; q < 4; ++q) w[g][q] = src[g * 128 + q * 32];
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    float acc[NT][4];
    #pragma unroll
    for (int i = 0; i < NT; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    const unsigned xs = pk_sa(xsm);
    const int kw0 = warp * (kslice / NW);                 // this warp's first column in the slice
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        unsigned bp2 = 0u, bp3 = 0u;
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            const uint4 h = w[g][st], l = w[g][2 + st];
            const unsigned ah[4] = {h.x, h.y, h.z, h.w}, al[4] = {l.x, l.y, l.z, l.w};
            const int kk = kw0 + (g * 2 + st) * 16;
            if (NT == 1) {
                if (st == 0) {
                    unsigned b[4];
                    pk_ldsm4(b, xs + (lane & 7) * xrow + (kk + 8 * (lane >> 3)) * 2);
                    pk_mma(acc[0], ah, b[0], b[1]);
                    pk_mma(acc[0], al, b[0], b[1]);
                    bp2 = b[2];
                    bp3 = b[3];
                } else {
                    pk_mma(acc[0], ah, bp2, bp3);
                    pk_mma(acc[0], al, bp2, bp3);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < NT / 2; ++p) {
                    unsigned b[4];
                    pk_ldsm4(b, xs + (p * 16 + 8 * (lane >> 4) + (lane & 7)) * xrow + (kk + 8 * ((lane >> 3) & 1)) * 2);
                    pk_mma(acc[2 * p], ah, b[0], b[1]);
                    pk_mma(acc[2 * p], al, b[0], b[1]);
                    pk_mma(acc[2 * p + 1], ah, b[2], b[3]);
                    pk_mma(acc[2 * p + 1], al, b[2], b[3]);
                }
            }
        }
    }
    // The warps' partials: part[warp][16][TOK] (over x), then their sum per (row, token).
    __syncthreads();
    {
        const int gq = lane >> 2, qq = lane & 3;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float* p0 = part + (warp * 16 + gq) * TOK + nt * 8 + qq * 2;
            float* p1 = part + (warp * 16 + gq + 8) * TOK + nt * 8 + qq * 2;
            p0[0] = acc[nt][0];
            p0[1] = acc[nt][1];
            p1[0] = acc[nt][2];
            p1[1] = acc[nt][3];
        }
    }
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    {
        const unsigned rbase = pk_sa(recv);
        for (int e = tid; e < 16 * TOK; e += NW * 32) {
            const int r = e / TOK, t = e - r * TOK;
            float v = 0.f;
            #pragma unroll
            for (int q = 0; q < NW; ++q) v += part[q * 16 * TOK + e];
            const int o = r / rps, rl = r - o * rps;
            pk_st_cluster(rbase + (unsigned)(((s * TOK + t) * rps + rl) * 4), (unsigned)o, v);
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int e = tid; e < rps * m; e += NW * 32) {
        const int t = e / rps, rl = e - t * rps;
        float sum = 0.f;
        for (int q = 0; q < S; ++q) sum += recv[(q * TOK + t) * rps + rl];
        out[(size_t)t * N + tile * 16 + s * rps + rl] = sum;
    }
}

// Wp: [N/16 tiles][K/32 groups][4: hi k0, hi k1, lo k0, lo k1][32 lanes][8 BF16] fragments; out FP32 [m, N].
// nw warps per CTA (8, 16), s = cluster size = K slices (S nw 32 G = K with G 2 or 4 groups per warp).
void rk(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, int64_t nw, int64_t s) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int nt = (int)((m + 7) / 8) <= 1 ? 1 : ((m + 7) / 8 <= 2 ? 2 : 4);
    const int G = (int)(K / (s * nw * 32));
    TORCH_CHECK(K == s * nw * 32 * G && (G == 2 || G == 4) && (nw == 8 || nw == 16) && 16 % s == 0, "rk: bad config");
    const int smem = rk_smem(nt, (int)nw, (int)s, (int)K);
    const uint4* wp = (const uint4*)Wp.data_ptr();
    const __nv_bfloat16* x_ = (const __nv_bfloat16*)x.data_ptr();
    float* o = (float*)out.data_ptr();
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(N / 16 * s));
    cfg.blockDim = dim3((unsigned)(nw * 32));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = (unsigned)s;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const int mi = (int)m, Ni = (int)N, Ki = (int)K, Si = (int)s;
#define RK_GO(T, W, GG) do { \
        auto kern = rk_kernel<T, W, GG>; \
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
        const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, wp, x_, o, mi, Ni, Ki, Si); \
        if (err != cudaSuccess) { \
            cudaGetLastError(); \
            TORCH_CHECK(false, "rk launch: ", cudaGetErrorString(err)); \
        } \
    } while (0)
#define RK_G(T, W) do { if (G == 2) RK_GO(T, W, 2); else RK_GO(T, W, 4); } while (0)
#define RK_NT(W) do { if (nt == 1) RK_G(1, W); else if (nt == 2) RK_G(2, W); else RK_G(4, W); } while (0)
    if (nw == 16) RK_NT(16); else RK_NT(8);
#undef RK_NT
#undef RK_G
#undef RK_GO
}
"""
_CGEMV12_DECL = ("void cgemv12(torch::Tensor A, torch::Tensor C, torch::Tensor base, torch::Tensor eoff, "
                 "torch::Tensor en, torch::Tensor ek, torch::Tensor ev, torch::Tensor x, torch::Tensor out, "
                 "int64_t N, int64_t K, int64_t rows, int64_t warps);\n"
                 "void cmma12(torch::Tensor Ap, torch::Tensor Cp, torch::Tensor base, torch::Tensor eoff, "
                 "torch::Tensor en, torch::Tensor ek, torch::Tensor ev, torch::Tensor x, torch::Tensor out, "
                 "int64_t M, int64_t N, int64_t K, int64_t ns, int64_t mt, int64_t h2, int64_t warps);\n"
                 "void smma(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t n, int64_t K, "
                 "int64_t ntiles, int64_t RB, int64_t MT, int64_t KCH, int64_t WK, int64_t S, int64_t RT, int64_t NT, "
                 "int64_t hilo);\n"
                 "int64_t smma_clusters(int64_t S, int64_t threads, int64_t smem);\n"
                 "void g1(torch::Tensor W, torch::Tensor C, torch::Tensor base, torch::Tensor eoff, torch::Tensor ek, "
                 "torch::Tensor ev, torch::Tensor x, torch::Tensor out, int64_t N, int64_t K, int64_t fmt, int64_t grid, "
                 "int64_t u);\n"
                 "void pk2(torch::Tensor Wa, torch::Tensor Wc, torch::Tensor scale, torch::Tensor esc, torch::Tensor x, "
                 "torch::Tensor out, int64_t m, int64_t N, int64_t K, int64_t fmt, int64_t nw, int64_t s, int64_t pf, "
                 "torch::Tensor prof);\n"
                 "void rk(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, int64_t m, int64_t N, int64_t K, "
                 "int64_t nw, int64_t s);")


def _build_cuda(st):
    """Compile the CUDA kernels (load_inline runs nvcc); meant for a background thread."""
    t0 = time.perf_counter()
    try:
        from torch.utils.cpp_extension import load_inline
        st["cuda"] = load_inline(name="okc_cgemv12", cpp_sources=_CGEMV12_DECL, cuda_sources=_CGEMV12_CUDA,
                                 functions=["cgemv12", "cmma12", "smma", "smma_clusters", "g1", "pk2", "rk"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                                 verbose=False)
        st["cuda_msg"] = f"built in {time.perf_counter() - t0:.0f}s"
    except Exception as e:
        st["cuda"] = None
        st["cuda_msg"] = f"failed after {time.perf_counter() - t0:.0f}s: {type(e).__name__}: " + " ".join(str(e).split())[-500:]


# Candidate plans:
#   ("gemv", (BLOCK_N, BLOCK_K, SPLIT_K, warps, tiled)), m == 1 only
#   ("cgemv", (BLOCK_N, BLOCK_K, SPLIT_K, warps, asm)), m == 1 only, on the compressed weights
#   ("cmt", (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, warps, stages, asm)): _cmt_kernel, compressed tiles
#   ("ccuda", (rows per CTA, warps)): the CUDA compressed GEMV, m == 1
#   ("cmma", (slabs of 8 rows per CTA, token tiles, tokens 8-15 used, warps)): the CUDA compressed
#   tensor-core kernel, m <= 32
#   ("mt", (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, warps, stages, tma, tiled))
#   ("mt2", same): _mt_kernel leaves its split-K partials and _sum_kernel adds them
#   ("mm", (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, warps, stages))
#   ("smma", (rows per CTA, cluster size = K slices, tokens per CTA, 64-k blocks per pipeline step,
#             warps splitting a step's k-blocks, row tiles per warp, 8-token tiles per warp, router))
#   ("dg", None): DeepGEMM's BF16 GEMM, 33-256 tokens
#   ("g1", (weights: 0 BF16 / 1 12-bit / 2 FP32, CTAs, rows in flight per warp)): the one-wave
#   one-token CUDA kernel, m == 1
#   ("pk", (weights: 0 BF16 / 1 12-bit, warps per CTA, cluster size = K slices, groups in flight)):
#   pk2, tensor cores, K split inside a cluster, m <= 32
#   ("rk", (warps per CTA, cluster size)): the router on tensor cores (hi + lo), m <= 32
#   ("torch", None): cuBLAS, as SGLang
# One-token GEMVs move 16-32 KB per CTA per step, so each SM keeps enough loads in flight.
GEMV_CANDS = {
    "qkv_gate": [(4, 1024, 1, 4), (4, 2048, 1, 4), (8, 1024, 1, 4), (8, 2048, 1, 8), (16, 1024, 1, 8),
                 (2, 2048, 1, 4), (8, 512, 1, 4)],
    "o": [(8, 256, 1, 4), (8, 512, 1, 4), (16, 512, 1, 4), (8, 1024, 1, 4), (16, 1024, 1, 8),
          (4, 1024, 1, 4), (32, 256, 1, 4)],
    "pooler": [(2, 2048, 1, 4), (4, 2048, 1, 4), (8, 1024, 1, 4), (8, 2048, 1, 8), (16, 1024, 1, 8),
               (4, 4096, 1, 8), (8, 512, 1, 4)],
    "unpooler": [(4, 1024, 1, 4), (4, 2048, 1, 4), (8, 2048, 1, 8), (2, 4096, 1, 4), (4, 4096, 1, 8),
                 (8, 1024, 1, 4), (2, 2048, 1, 4)],
    "router": [(2, 512, 2, 4), (2, 2048, 1, 4), (2, 4096, 1, 8), (2, 2048, 2, 4), (4, 2048, 2, 8),
               (4, 1024, 2, 4), (2, 1024, 2, 4)],
}
# Compressed GEMVs: the shapes the plain GEMVs won with, each with the PTX decoder; two with
# the plain-Triton decoder too, to keep measuring what the assembly buys.
CGEMV_CANDS = [(2, 2048, 1, 4, 1), (4, 2048, 1, 8, 1), (4, 1024, 1, 4, 1), (8, 1024, 1, 8, 1),
               (8, 256, 1, 4, 1), (2, 4096, 1, 8, 1), (8, 512, 1, 4, 1), (4, 1024, 1, 4, 0), (8, 256, 1, 4, 0)]
COMPRESSED = ("qkv_gate", "o", "pooler", "unpooler")
# The first version's best _mm_kernel shapes at small m (BLOCK_M is prepended).
MM_SMALL = {
    "qkv_gate": [(32, 256, 2, 4, 3)],
    "o": [(32, 128, 1, 4, 4), (64, 128, 1, 4, 4)],
    "pooler": [(64, 128, 2, 4, 4)],
    "unpooler_slice": [(16, 256, 2, 4, 4)],
    "unpooler": [(64, 128, 1, 4, 4)],
    "router": [(16, 256, 8, 4, 3), (16, 128, 8, 4, 4)],
}


def _out_features(layer, m):
    return 1024 if layer == "unpooler" and m <= 8 else LAYERS[layer][0]


def _bucket(m):
    for b in TUNE_M:
        if m <= b:
            return b
    return 0


def _mt_cands(layer, m):
    """_mt_kernel shapes that put 64-528 CTAs on the GPU, each with TMA or plain loads, on the
    row-major or the tiled weights. (Warp specialization is left out: Triton 3.8 can't specialize
    this loop's masked activation load and dies in the compiler.)"""
    n, k = _out_features(layer, m), LAYERS[layer][1]
    w_mult = 2 if layer == "router" else 1
    bms = (16,) if m <= 16 else (32,) if m <= 32 else (64,)
    bks = (128, 256) if m <= 32 else (64, 128)
    # Verify blocks keep the new tiled TMA path and the plain row-major path that won before.
    variants = ((1, 0), (1, 1), (0, 0), (0, 1)) if m <= 32 else ((1, 1), (0, 0))
    # Every BF16 pick so far had 64-row tiles; the router's few rows also try 32. The CUDA smma
    # kernel competes afterwards (_tune_cuda), so this search mainly keeps a good fallback.
    bns = (32, 64) if layer == "router" and m <= 32 else (64,)
    if layer == "router":
        variants = ((0, 1), (1, 1))  # the router's picks so far
    if m > 32 and layer != "router":
        # cuBLAS has won every BF16 verify shape except with this family; search only it.
        bms, bks = (128,), (128,)
    elif m > 32:
        variants = ((1, 1),)
    # The last CTA of a split-K tile reads the other partials; the router's few tiles can afford more.
    max_partials = (1024 if layer == "router" else 512) * 1024
    cands = []
    for bm in bms:
        m_tiles = -(-m // bm)
        for bn in bns:
            if n % bn:
                continue
            for bk in bks:
                stage = (w_mult * bn + bm) * bk * 2
                ns = 4 if 4 * stage <= 200 * 1024 else 3 if 3 * stage <= 200 * 1024 else 0
                if not ns:
                    continue
                for sk in (1, 2, 4, 8, 16, 32):
                    if k % (sk * bk) or k // (sk * bk) < 2 or (m == 1 and sk > 2):  # GEMVs own m == 1
                        continue
                    if not 64 <= (n // bn) * m_tiles * sk <= 528:
                        continue
                    one_cta_ok = sk == 1 or (sk - 1) * bn * bm * 4 <= max_partials
                    nw = 4 if bn <= 64 else 8
                    for tma, tiled in variants if one_cta_ok else ():
                        cands.append(("mt", (bm, bn, bk, sk, nw, ns, tma, tiled)))
                    # Big partials: let the whole GPU add them in a second launch.
                    if sk > 1 and (m >= 128 or layer == "router"):
                        for tma, tiled in [v for v in variants if v in ((1, 1), (0, 0))]:
                            cands.append(("mt2", (bm, bn, bk, sk, nw, ns, tma, tiled)))
    return cands


def _cmt_cands(layer, m):
    """_cmt_kernel shapes for 1-32 tokens: 64-528 CTAs and a short split-K reduction, in the
    tile/warp combinations that compile without spilling registers (checked offline for sm_90:
    a thread decodes at most 64 weights per step)."""
    n, k = _out_features(layer, m), LAYERS[layer][1]
    bm = 16 if m <= 16 else 32
    cands = []
    for bn, bk, nws in ((64, 128, (4, 8)), (64, 256, (8,)), (128, 128, (8,))):
        if n % bn:
            continue
        for sk in (1, 2, 4, 8):
            if k % (sk * bk) or k // (sk * bk) < 2 or not 64 <= (n // bn) * sk <= 528:
                continue
            if sk > 1 and (sk - 1) * bn * bm * 4 > 512 * 1024:
                continue
            for nw in nws:
                for ns in (3, 4):
                    cands.append(("cmt", (bm, bn, bk, sk, nw, ns, 1)))
    return cands


def _candidates(layer, m):
    cands = []
    if m == 1:
        cands += [("gemv", c + (tiled,)) for c in GEMV_CANDS[layer] for tiled in (0, 1)]
    # The Triton compressed kernels (cgemv, cmt) never beat the plain ones on the judge (Triton's
    # repacking around the decoder costs more than the decode), so they stay out of the search;
    # the CUDA one competes in _tune_cuda.
    if m <= 32:
        key = "unpooler_slice" if layer == "unpooler" and m <= 8 else layer
        bm = 16 if m <= 16 else 32
        cands += [("mm", (bm,) + c) for c in MM_SMALL[key]]
    return cands + _mt_cands(layer, m) + [("torch", None)]


def _fits(plan, m, n, k):
    kind, c = plan
    if kind == "torch":
        return True
    if kind in ("gemv", "cgemv"):
        bn, bk, sk = c[:3]
        return m == 1 and n % bn == 0 and k % (sk * bk) == 0 and sk * n <= WS_FLOATS and n // bn <= CNT_SLOTS
    if kind == "ccuda":
        rows, warps = c
        return m == 1 and n % rows == 0 and warps <= 16 and k % (warps * 512) == 0
    if kind == "cmma":
        ns, mt, h2, warps = c
        return m <= 16 * mt and (h2 or m <= 8) and n % (8 * ns) == 0 and (k // 64) % warps == 0
    if kind == "smma":
        rb, s, mt, kch, wk, rt, nt, hilo = c
        tiles = rb // 16
        if rb % 16 or tiles % rt or mt % (8 * nt):
            return False
        warps = tiles // rt * (mt // (8 * nt)) * wk
        smem = max(4 * kch * (tiles * 2048 * (1 + hilo) + mt * 144), wk * mt * (rb + 4) * 4)
        kernels = (rt == 1 and nt in (1, 2, 4, 8)) if hilo else (rt in (1, 2, 3) and nt in (1, 2, 4))
        return (kernels and n % rb == 0 and 1 <= warps <= 16 and s <= 16 and k % (64 * s) == 0
                and (k // (64 * s)) % kch == 0 and kch % wk == 0 and rb % s == 0 and smem <= 232448)
    if kind == "dg":
        return 32 < m <= 256
    if kind == "g1":
        fmt, grid, u = c
        return m == 1 and k in (1024, 2048, 4096, 8192) and -(-n // grid) <= 64
    if kind == "rk":
        nw, cs = c
        g = k // (cs * nw * 32)
        nt = 1 if m <= 8 else (2 if m <= 16 else 4)
        xb, pb = 8 * nt * (k // cs * 2 + 16), nw * 16 * 8 * nt * 4
        return (m <= 32 and n % 16 == 0 and g * cs * nw * 32 == k and g in (2, 4) and nw in (8, 16)
                and 16 % cs == 0 and max(xb, pb) + 16 * 8 * nt * 4 <= 227 * 1024)
    if kind == "pk":
        fmt, nw, cs, pf = c
        return (m <= 32 and n % (16 * nw) == 0 and k % cs == 0 and (k // cs) % 256 == 0
                and (nw != 12 or (fmt, pf) == (1, 8)) and (nw, fmt, pf) != (16, 0, 8) and 16 * nw // cs % 4 == 0
                and (k // cs) % (32 * pf) == 0 and cs <= 16 and (16 * nw) % cs == 0 and 16 * nw // cs >= 8
                and _pk2_smem(fmt, m, nw, cs, k) <= 227 * 1024)
    bm, bn, bk, sk = c[:4]
    if kind in ("mt", "mt2") and c[6] and TensorDescriptor is None:
        return False
    if kind == "cmt" and m > 32:
        return False
    tiles = (n // bn) * triton.cdiv(m, bm)
    return n % bn == 0 and k % (sk * bk) == 0 and (sk == 1 or (sk * m * n <= WS_FLOATS and tiles <= CNT_SLOTS))


def _torch_proj(st, layer, x, m, n):
    """SGLang's path: cuBLAS; the router in FP32 up to 8 tokens, else two BF16 GEMMs on hi + lo."""
    if layer != "router":
        return F.linear(x, st[layer][:n])
    if m <= 8:
        return F.linear(x.float(), st["router"])
    acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
    return acc


def _tiled(st, name, bn, bk):
    """st[name] [N, K] repacked as [N/bn, K/bk, bn, bk]: every [bn, bk] tile one contiguous block,
    a row block's tiles in K order. Made once per shape and kept."""
    key = (name, bn, bk)
    t = st["tiled"].get(key)
    if t is None:
        w = st[name]
        n, k = w.shape
        t = st["tiled"][key] = w.view(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous()
    return t


def _wdesc(st, name, n, bn, bk, tiled):
    """TMA descriptor for st[name][:n] in [bn, bk] tiles (or for its tiled repack), made once."""
    key = (name, n, bn, bk, tiled)
    desc = st["desc"].get(key)
    if desc is None:
        src = _tiled(st, name, bn, bk).view(-1, bk) if tiled else st[name][:n]
        desc = st["desc"][key] = TensorDescriptor.from_tensor(src, [bn, bk])
    return desc


def _frag(st, name):
    """st[name] [N, K] in smma's fragment order, [K/64, N/16, planes, 4 k-steps, 32 lanes, 8] BF16:
    lane (g, t)'s 16 bytes are its whole A fragment for the k-step (rows g and g + 8 at k
    16t+4s..16t+4s+3). The router gets its hi and lo planes. Made once and kept."""
    t = st["frag"].get(name)
    if t is None:
        def arrange(w):
            n, k = w.shape
            return w.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(3, 0, 5, 2, 4, 6, 1, 7)
        if name == "router":
            t = torch.stack([arrange(st["router_hi"]), arrange(st["router_lo"])], dim=2)
        else:
            t = arrange(st[name]).unsqueeze(2)
        t = st["frag"][name] = t.contiguous()
    return t


def _red(sk, tile_elems, warps):
    """Split-K partials the last CTA fetches per vector load: up to 4, within ~64 registers a thread."""
    r = 1
    while r * 2 <= min(sk, 4) and r * 2 * tile_elems <= 64 * 32 * warps:
        r *= 2
    return r


def _run(plan, st, layer, x, m, n, k):
    kind, c = plan
    if kind == "torch":
        return _torch_proj(st, layer, x, m, n)
    router = layer == "router"
    out = torch.empty((m, n), device=x.device, dtype=torch.float32 if router else torch.bfloat16)
    if kind == "gemv":
        bn, bk, sk, nw, tiled = c
        w = _tiled(st, layer, bn, bk) if tiled else st[layer]
        _gemv_kernel[(n // bn, sk)](x, w, out, st["ws"], st["cnt"], n, k, st[layer].stride(0),
                                    BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, TILED=bool(tiled),
                                    RED=_red(sk, bn, nw), num_warps=nw)
        return out
    if kind == "cgemv":
        bn, bk, sk, nw, asm = c
        cw = st["comp"][layer]
        _cgemv_kernel[(n // bn, sk)](x, cw["a"], cw["c"], cw["base"], cw["eoff"], cw["en"], cw["ek"], cw["ev"],
                                     out, st["ws"], st["cnt"], n, k, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk,
                                     RED=_red(sk, bn, nw), ASM=bool(asm), E_MAX=16, num_warps=nw)
        return out
    if kind == "ccuda":
        cw = st["comp"][layer]
        st["cuda"].cgemv12(cw["a"], cw["c"], cw["base"], cw["eoff"], cw["en"], cw["ek"], cw["ev"], x, out, n, k, c[0], c[1])
        return out
    if kind == "cmma":
        cw = st["comp"][layer]
        ta, tc = _ctiled(st, layer, 8, 64)
        st["cuda"].cmma12(ta, tc, cw["base"], cw["eoff"], cw["en"], cw["ek"], cw["ev"], x, out, m, n, k, *c)
        return out
    if kind == "smma":
        rb, s, mt, kch, wk, rt, nt, hilo = c
        st["cuda"].smma(_frag(st, layer), x, out, m, n, k, LAYERS[layer][0] // 16, rb, mt, kch, wk, s, rt, nt, hilo)
        return out
    if kind == "dg":
        st["deep_gemm"].bf16_gemm_nt(x, st[layer][:n], out)
        return out
    if kind == "rk":
        nw, cs = c
        wp = st["tiled"].get("rk")
        if wp is None:
            hp = pack_bf16(st["router_hi"]).permute(0, 1, 3, 2, 4)
            lp = pack_bf16(st["router_lo"]).permute(0, 1, 3, 2, 4)
            wp = st["tiled"]["rk"] = torch.cat([hp, lp], dim=2).contiguous()  # [N/16, K/32, 4, 32, 8]
        st["cuda"].rk(wp, x, out, m, n, k, nw, cs)
        return out
    if kind == "pk":
        fmt, nw, cs, pf = c
        pw = _pk_weights(st, layer, fmt)
        if fmt == 1:
            st["cuda"].pk2(pw["a"], pw["c"], pw["scale"], pw["esc"], x, out, m, n, k, 1, nw, cs, pf, st["noprof"])
        else:
            st["cuda"].pk2(pw, pw, pw, pw, x, out, m, n, k, 0, nw, cs, pf, st["noprof"])
        return out
    if kind == "g1":
        fmt, grid, u = c
        if fmt == 1:
            cw = st["comp"][layer]
            st["cuda"].g1(cw["a"], cw["c"], cw["base"], cw["eoff"], cw["ek"], cw["ev"], x, out, n, k, 1, grid, u)
        else:
            w = st[layer]
            st["cuda"].g1(w, w, w, w, w, w, x, out, n, k, fmt, grid, u)
        return out
    if kind == "cmt":
        bm, bn, bk, sk, nw, ns, asm = c
        cw = st["comp"][layer]
        ta, tc = _ctiled(st, layer, bn, bk)
        _cmt_kernel[(n // bn, sk, triton.cdiv(m, bm))](
            ta, tc, cw["base"], cw["eoff"], cw["en"], cw["ek"], cw["ev"], x, out, st["ws"], st["cnt"],
            m, n, k, x.stride(0), out.stride(0), BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk,
            RED=_red(sk, bn * bm, nw), ASM=bool(asm), E_MAX=64, UPCAST=False, num_warps=nw, num_stages=ns)
        return out
    names = ("router_hi", "router_lo") if router else (layer, layer)
    w, w2 = st[names[0]], st[names[1]]
    if kind in ("mt", "mt2"):
        bm, bn, bk, sk, nw, ns, tma, tiled = c
        stride = w.stride(0)
        if tiled:
            w, w2 = _tiled(st, names[0], bn, bk), _tiled(st, names[1], bn, bk)
        if tma:
            d, d2 = _wdesc(st, names[0], n, bn, bk, tiled), _wdesc(st, names[1], n, bn, bk, tiled)
        else:
            d, d2 = w, w2
        _mt_kernel[(n // bn, sk, triton.cdiv(m, bm))](
            d, d2, w, w2, x, out, st["ws"], st["cnt"], m, n, k, stride, x.stride(0), out.stride(0),
            BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, SPLIT_K=sk, HILO=router, USE_TMA=bool(tma),
            TILED=bool(tiled), RED=_red(sk, bn * bm, nw), PARTIALS_ONLY=kind == "mt2",
            num_warps=nw, num_stages=ns)
        if kind == "mt2" and sk > 1:
            _sum_kernel[(triton.cdiv(m * n, 512),)](st["ws"], out, m * n, SPLIT_K=sk, BLOCK=512, num_warps=4)
    else:
        bm, bn, bk, sk, nw, ns = c
        _mm_kernel[(n // bn, sk, triton.cdiv(m, bm))](
            x, w, w2, out, st["ws"], st["cnt"], m, n, k, x.stride(0), w.stride(0), out.stride(0),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=sk, HILO=router, RED=_red(sk, bm * bn, nw),
            num_warps=nw, num_stages=ns)
    return out


def _name(plan):
    kind, c = plan
    return "cublas" if kind == "torch" else "deepgemm" if kind == "dg" else f"{kind}{c}".replace(" ", "")


def _rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm().clamp_min(1e-30))


def _time_us(fn, flush, reps=15):
    """Median time of fn as a CUDA-graph replay after an L2 flush, as the judge times it."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(reps)]
    for start, end in events:
        flush.sum()
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    times = sorted(1000.0 * start.elapsed_time(end) for start, end in events)
    del graph
    return times[len(times) // 2]


def _check(plan, st, layer, x, m, n, k, ref, probe):
    """None if plan's output matches the FP64 reference (three runs, counters reset), else why."""
    tol = 4e-5 if layer == "router" else 4e-3
    for _ in range(3):
        out = _run(plan, st, layer, x, m, n, k)
        err = _rel_err(out, ref)
        if not err <= tol:
            return f"err {err:.1e}"
        if probe:
            perr = _rel_err(out[:1], ref[:1])
            if not perr <= 1e-4:
                return f"probe err {perr:.1e}"
    torch.cuda.synchronize()
    if int(st["cnt"].abs().sum()) != 0:
        st["cnt"].zero_()
        return "counters not reset"
    return None


def _decode_selftest(st):
    """Decode 64 x 256 weights of a compressed layer with each decoder and count mismatches with
    the original bits (escapes must come out as their window floor). Sets st["ptx_ok"]."""
    st["ptx_ok"] = False
    name = next((l for l in COMPRESSED if l in st["comp"]), None)
    if name is None:
        return
    cw, w = st["comp"][name], st[name]
    bits = (w[:64, :256].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)
    exp = (bits >> 7) & 0xFF
    base = cw["base"][:64, None]
    want = torch.where(exp < base, base << 7, bits)
    for asm in (1, 0):
        try:
            out = torch.empty((64, 256), dtype=torch.bfloat16, device=w.device)
            _decode_test_kernel[(1,)](cw["a"], cw["c"], cw["base"], out, w.shape[1], BLOCK_N=64, BLOCK_K=256,
                                      ASM=bool(asm), num_warps=4)
            got = out.view(torch.int16).to(torch.int32) & 0xFFFF
            bad = int((got != want).sum())
            print(f"[decode12] {'ptx' if asm else 'triton'}: {bad} mismatches of {got.numel()}")
            if asm:
                st["ptx_ok"] = bad == 0
        except Exception as e:
            print(f"[decode12] {'ptx' if asm else 'triton'} failed: {type(e).__name__}: " + " ".join(str(e).split())[-500:])


def _tune(st):
    t0 = time.perf_counter()
    dev = st["router"].device
    gen = torch.Generator(device=dev).manual_seed(1234)
    flush = torch.ones(64 * 1024 * 1024, dtype=torch.float32, device=dev)  # 256 MB > 50 MB L2
    props = torch.cuda.get_device_properties(dev)
    print(f"[tune] torch {torch.__version__} triton {triton.__version__} | {props.name} | "
          f"{props.multi_processor_count} SMs | tma {TensorDescriptor is not None}")
    # A graph replay's fixed cost, so the times below are net of it, as the judge's are.
    tiny = torch.zeros(1024, dtype=torch.int32, device=dev)
    overhead = _time_us(lambda: _read_kernel[(1,)](tiny, tiny, 1024, BLOCK=1024, num_warps=4), flush, reps=40)
    print(f"[tune] one-kernel graph replay: {overhead:.1f} us (subtracted below)")
    plan, first_errors = {}, set()
    for m in TUNE_M:
        best_sum = base_sum = 0.0
        for layer, (_, k) in LAYERS.items():
            n = _out_features(layer, m)
            x = torch.randn((m, k), generator=gen, device=dev)
            if m >= 2:
                x[0].zero_()
                x[0, 17] = 64.0
            x = x.to(torch.bfloat16)
            ref = x.double() @ st[layer][:n].double().T
            results, fails, skipped = [], {}, 0
            for cand in _candidates(layer, m):
                if not _fits(cand, m, n, k) or (cand[0] in ("cgemv", "cmt") and layer not in st["comp"]):
                    continue
                if cand[0] in ("cgemv", "cmt") and cand[1][-1] and not st.get("ptx_ok"):
                    continue  # the PTX decoder failed its self-test
                if cand[0] != "torch" and time.perf_counter() - t0 > TUNE_BUDGET_S:
                    skipped += 1
                    continue
                try:
                    bad = _check(cand, st, layer, x, m, n, k, ref, probe=m >= 2)
                    if bad:
                        fails[bad.split()[0]] = fails.get(bad.split()[0], 0) + 1
                        continue
                    t = _time_us(lambda: _run(cand, st, layer, x, m, n, k), flush)
                    results.append((t, cand))
                except Exception as e:  # e.g. a config that needs more shared memory than an SM has
                    fails[type(e).__name__] = fails.get(type(e).__name__, 0) + 1
                    why = (cand[0], type(e).__name__)
                    if cand[0] in ("cgemv", "cmt", "ccuda") and why not in first_errors:
                        first_errors.add(why)
                        print(f"[tune] first {cand[0]} {type(e).__name__}: " + " ".join(str(e).split())[-500:])
            results.sort(key=lambda r: r[0])
            # Close calls at 15 replays are noise: re-time the three leaders and cuBLAS with 40,
            # and keep cuBLAS unless a kernel beats it by 2%.
            finalists = list(dict.fromkeys([c for _, c in results[:3]] + [c for _, c in results if c[0] == "torch"]))
            final = sorted(((_time_us(lambda: _run(c, st, layer, x, m, n, k), flush, reps=40), c) for c in finalists),
                           key=lambda r: r[0])
            base = next((t for t, c in final if c[0] == "torch"), float("nan"))
            if final:
                best_t, best = final[0]
                if best[0] != "torch" and base == base and not best_t < 0.98 * base:
                    best_t, best = base, ("torch", None)
                plan[(layer, m)] = best
                best_sum += best_t - overhead
                base_sum += base - overhead
            notes = " ".join(f"{why}x{cnt}" for why, cnt in fails.items())
            if skipped:
                notes += f" budget-skipped x{skipped}"
            print(f"[tune] m={m:<3} {layer:8s} " +
                  (f"pick {_name(best)} {best_t - overhead:.1f} | cublas {base - overhead:.1f} | of {len(results)}: "
                   if final else "no candidates | ") +
                  " ".join(f"{_name(c)}={t - overhead:.1f}" for t, c in final[1:]) +
                  (f" | failed: {notes}" if notes else ""))
        print(f"[tune] m={m:<3} load {best_sum:.1f}us vs cublas {base_sum:.1f}us "
              f"= {base_sum / best_sum if best_sum else float('nan'):.3f}x  ({time.perf_counter() - t0:.0f}s)")
    _tune_cuda(st, plan, flush, overhead, gen, t0)
    return plan


CCUDA_CANDS = [(1, 2), (1, 4), (1, 8), (1, 16), (2, 2), (2, 4), (2, 8), (4, 4)]  # (rows per CTA, warps splitting K)


def _smma_cands(layer, m):
    """smma shapes for a layer and token bucket: one CTA per SM (100-132 CTAs, 16-48 KB per
    pipeline step) or two (200-264 CTAs, steps up to 24 KB); the fewest row tiles per warp that
    keep row warps <= 8; a step's k-blocks split across warps only to reach 4 warps."""
    n, k = _out_features(layer, m), LAYERS[layer][1]
    hilo = int(layer == "router")
    mts = (8 * -(-m // 8),) if m <= 32 else (64, 128) if m <= 128 else (128, 256)
    cands = []
    for mt in mts:
        tgs = -(-m // mt)
        for rb in range(16, 520, 16):
            if n % rb:
                continue
            tiles = rb // 16
            if hilo:
                rt = 1 if tiles <= 8 else 0
            else:
                rt = next((r for r in (1, 2, 3) if tiles % r == 0 and tiles // r <= 8), 0)
            if not rt:
                continue
            for s in (1, 2, 4, 8, 16):
                ctas = s * (n // rb) * tgs
                two = 200 <= ctas <= 264
                if not (100 <= ctas <= 132 or two) or k % (64 * s) or rb % s:
                    continue
                nkb = k // (64 * s)
                for kch in (1, 2, 4, 8):
                    step = kch * (rb * 128 * (1 + hilo) + mt * 144)
                    if nkb % kch or not 16384 <= step <= (24576 if two else 49152):
                        continue
                    for nt in ((mt // 8,) if mt <= 32 else (4, 8)):
                        base = tiles // rt * (mt // (8 * nt))
                        wk = 1
                        while base * wk < 4 and wk < kch:
                            wk *= 2
                        cand = ("smma", (rb, s, mt, kch, wk, rt, nt, hilo))
                        if base * wk >= 2 and _fits(cand, m, n, k):
                            cands.append(cand)
    return cands


def _deep_gemm(st):
    """DeepGEMM (in the image) if its BF16 GEMM is there, else None; prints the signature."""
    try:
        import deep_gemm
        fn = deep_gemm.bf16_gemm_nt
        print("[dg] bf16_gemm_nt: " + " ".join(str(fn.__doc__).split())[:240])
        st["deep_gemm"] = deep_gemm
        return deep_gemm
    except Exception as e:
        print(f"[dg] unavailable: {type(e).__name__}: " + " ".join(str(e).split())[:200])
        return None


def _escape_probe(cand, st, layer, m, n, k):
    """None if cand is bit-exact on an input that is zero except at one escaped weight's column
    (escape corrections are too small for the 1% error check to notice), else why."""
    cw = st["comp"][layer]
    rows = cw["en"][: cw["escapes"]]
    hits = (rows < n).nonzero()
    if not len(hits):
        return None
    col = int(cw["ek"][int(hits[0])])
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=rows.device)
    x[:, col] = 64.0
    out = _run(cand, st, layer, x, m, n, k)
    want = (x.double() @ st[layer][:n].double().T).to(torch.bfloat16)
    return None if torch.equal(out, want) else "escape probe not bit-exact"


def _tune_cuda(st, plan, flush, overhead, gen, t0):
    """Late pass over every layer and token bucket with the CUDA kernels built in the background
    meanwhile (smma; the compressed GEMV at one token) and, for 33-256 tokens, DeepGEMM: each pick
    so far is re-timed against them and kept unless one is 2% faster."""
    cuda = None
    if st.get("cuda_thread") is not None:
        st["cuda_thread"].join()
        print(f"[cuda] {st.get('cuda_msg')}")
        cuda = st.get("cuda")
    if cuda is not None:
        try:
            occ = [f"{s}x{kb}K={cuda.smma_clusters(s, 256, kb * 1024)}" for s in (2, 4, 8, 16) for kb in (100, 200)]
            print("[cuda] max active clusters (size x smem): " + " ".join(occ))
        except Exception as e:
            print(f"[cuda] cluster query failed: {type(e).__name__}: " + " ".join(str(e).split())[:200])
    dg = _deep_gemm(st)
    dev = st["router"].device
    for m in TUNE_M:
        for layer, (_, k) in LAYERS.items():
            if (layer, m) not in plan:
                continue
            n = _out_features(layer, m)
            cands = []
            if cuda is not None and (m <= 32 or layer == "router"):
                cands += _smma_cands(layer, m)
                if m == 1 and layer in st["comp"]:
                    cands += [("ccuda", c) for c in CCUDA_CANDS]
                if layer != "router" and m <= 32:
                    cands += _pk_cands(layer, m, n, k)
                if layer == "router" and m <= 32:
                    cands += [("rk", c) for c in ((8, 8), (8, 16), (16, 4), (16, 8))]
                if m == 1:
                    sms = torch.cuda.get_device_properties(dev).multi_processor_count
                    if layer == "router":
                        cands += [("g1", (2, sms, u)) for u in (2, 4)]
                    else:
                        cands += [("g1", (0, sms, u)) for u in (4, 8)]
                        if layer in st["comp"]:
                            cands += [("g1", (1, sms, u)) for u in (4, 8)]
            if (dg is not None and (layer, m) in DG_TRY and not st.get("dg_slow")
                    and time.perf_counter() - t0 < DG_DEADLINE_S):
                cands.append(("dg", None))
            if not cands:
                continue
            x = torch.randn((m, k), generator=gen, device=dev)
            if m >= 2:
                x[0].zero_()
                x[0, 17] = 64.0
            x = x.to(torch.bfloat16)
            ref = x.double() @ st[layer][:n].double().T
            cur = plan[(layer, m)]
            results, notes = [], []
            for cand in cands:
                if not _fits(cand, m, n, k):
                    continue
                try:
                    t1 = time.perf_counter()
                    bad = _check(cand, st, layer, x, m, n, k, ref, probe=m >= 2)
                    if cand[0] == "dg":
                        notes.append(f"deepgemm first calls {time.perf_counter() - t1:.1f}s")
                        st["dg_slow"] = time.perf_counter() - t1 > 40
                    if not bad and (cand[0] == "ccuda" or (cand[0] in ("g1", "pk") and cand[1][0] == 1)):
                        bad = _escape_probe(cand, st, layer, m, n, k)
                    if bad:
                        notes.append(f"{_name(cand)}:{bad}")
                        continue
                    results.append((_time_us(lambda: _run(cand, st, layer, x, m, n, k), flush), cand))
                except Exception as e:
                    notes.append(f"{_name(cand)}:{type(e).__name__}: " + " ".join(str(e).split())[-160:])
            results.sort(key=lambda r: r[0])
            final = [(_time_us(lambda: _run(c, st, layer, x, m, n, k), flush, reps=40), c)
                     for c in [cur] + [c for _, c in results[:3]]]
            base_t = final[0][0]
            best_t, best = min(final, key=lambda r: r[0])
            if best is not cur and not best_t < 0.98 * base_t:
                best_t, best = base_t, cur
            plan[(layer, m)] = best
            print(f"[cuda] m={m:<3} {layer:8s} pick {_name(best)} {best_t - overhead:.1f} | was {_name(cur)} "
                  f"{base_t - overhead:.1f} | of {len(results)}: "
                  + " ".join(f"{_name(c)}={t - overhead:.1f}" for t, c in sorted(final[1:], key=lambda r: r[0]))
                  + (" | " + " ".join(notes[:3]) if notes else ""))
    print(f"[cuda] done ({time.perf_counter() - t0:.0f}s)")


def _validate(st, plan):
    """Run each tuned plan at other m in its bucket; a plan that fails anywhere falls back to cuBLAS."""
    dev = st["router"].device
    gen = torch.Generator(device=dev).manual_seed(4321)
    for layer, (_, k) in LAYERS.items():
        for m in (2, 5, 7, 9, 12, 17, 24, 33, 64, 100, 130, 200):
            key = (layer, _bucket(m))
            p = plan.get(key)
            if p is None or p[0] == "torch":
                continue
            n = _out_features(layer, m)
            if not _fits(p, m, n, k):
                plan[key] = ("torch", None)
                print(f"[validate] {layer} m={m}: {_name(p)} doesn't fit; cuBLAS")
                continue
            x = torch.randn((m, k), generator=gen, device=dev)
            x[0].zero_()
            x[0, 5] = -32.0
            x = x.to(torch.bfloat16)
            ref = x.double() @ st[layer][:n].double().T
            bad = _check(p, st, layer, x, m, n, k, ref, probe=True)
            if bad:
                plan[key] = ("torch", None)
                print(f"[validate] {layer} m={m}: {_name(p)} {bad}; cuBLAS")


def prepare(weights: Weights):
    """Called once, untimed: repack the router, allocate split-K scratch, and pick a plan per shape."""
    st = {name: w.contiguous() for name, w in weights.items()}
    router = st["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st["router_hi"], st["router_lo"] = hi.contiguous(), lo.contiguous()
    st["router_hi_t"], st["router_lo_t"] = hi.t().contiguous(), lo.t().contiguous()
    st["ws"] = torch.empty(WS_FLOATS, dtype=torch.float32, device=router.device)
    st["cnt"] = torch.zeros(CNT_SLOTS, dtype=torch.int32, device=router.device)
    st["cuda_thread"] = threading.Thread(target=_build_cuda, args=(st,), daemon=True)
    st["cuda_thread"].start()
    st["desc"] = {}
    st["frag"] = {}
    st["tiled"] = {}
    st["noprof"] = torch.empty(0, dtype=torch.int64, device=router.device)
    st["comp"] = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        try:
            comp = _compress(st[name])
        except Exception as e:
            comp = None
            print(f"[compress] {name}: {type(e).__name__}: {str(e)[:200]}")
        if comp is not None:
            st["comp"][name] = comp
            w = st[name]
            print(f"[compress] {name}: {w.numel() * 2 / 1e6:.1f} -> {w.numel() * 1.5 / 1e6:.1f} MB, "
                  f"{comp['escapes']} escapes ({comp['escapes'] / w.numel():.1e}), bit-exact round trip")
        else:
            print(f"[compress] {name}: not used")
    st["plan"] = {}
    try:
        _decode_selftest(st)
        st["plan"] = _tune(st)
        _validate(st, st["plan"])
    except Exception as e:
        print(f"[tune] failed, using cuBLAS everywhere: {type(e).__name__}: {str(e)[:300]}")
        st["plan"] = {}
    torch.cuda.synchronize()
    return st


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    """x @ W[:n].T with the plan prepare() picked for this layer and token count."""
    x = data["x"]
    if not x.is_contiguous() or x.data_ptr() % 16:  # the CUDA kernels read rows of K with 16-byte loads
        x = x.clone(memory_format=torch.contiguous_format)
    cfg = data["config"]
    layer, n, k = cfg["layer"], cfg["n"], cfg["k"]
    m = x.shape[0]
    plan = state["plan"].get((layer, _bucket(m)), ("torch", None))
    if not _fits(plan, m, n, k):
        plan = ("torch", None)
    return _run(plan, state, layer, x, m, n, k)
