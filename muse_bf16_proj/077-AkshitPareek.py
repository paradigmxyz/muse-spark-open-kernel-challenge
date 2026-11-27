# okc: problem=muse_bf16_proj
"""Dense projections for Muse Spark Open on H200.

Built by tools/compose.py from template.py: edit the template (or the files it includes),
then rebuild.

router:       one Triton split-K kernel on tensor cores. The FP32 weights run as a BF16
              hi + lo pair (allowed by the rules), accumulated in FP32; partial sums from
              each K slice are combined with FP32 atomics into a zeroed output.
BF16, m <= 32: one Triton "skinny" kernel that streams the weight once. Optional split-K,
              reduced in the same launch: each K slice writes FP32 partials, and the last
              slice to finish a tile (counted with an atomic) sums them and writes BF16.
BF16, m > 32: cuBLAS (same as SGLang).

Since 2026-10-25 (agent rewrites in rewrite/, see their NOTES_*.md):
router, m <= 8: rewrite/router.cu, one launch: the 8 K slices of a tile are a thread-block cluster
              summed through distributed shared memory (no zero-fill, no atomics).
qkv_gate, pooler, unpooler slice, m <= 8: rewrite/stream_c12.cu, weights streamed global ->
              registers (no smem on that path), 12-bit c12n (qkv, pooler) or BF16 fragments.
qkv_gate, pooler, unpooler, 8 < m <= 32: rewrite/stream_tc.cu: a producer warp bulk-copies c12n weight
              groups and TMA x tiles into an smem ring; 4-warp teams decode straight into mma.sync fragments.
qkv_gate, pooler, m = 128: rewrite/gemm_wg.cu (TMA + wgmma, split-K); the unpooler at m = 128 runs
              cuBLAS on a contiguous W^T copy.
"""

import os
import time
from typing import TypedDict

import torch
import triton
import triton.language as tl

# Diagnostics only: time configs inside prepare() and print them. Both off before `okc submit`.
SWEEP_ROUTER = False
SWEEP_BF16 = False
SWEEP_C12 = False
USE_C12 = True   # lossless 12-bit weights for qkv_gate and the pooler at m <= 8
# cuBLAS's default heuristic picks slow algorithms for some m = 128 / 256 shapes; PyTorch's TunableOp times
# the cuBLAS / cuBLASLt candidates per shape in prepare() and the timed calls use the winners (probe check
# 3db565752: pooler m256 33.2 -> 29.7, qkv m256 22.8 -> 21.5, pooler m128 28.9 -> 24.8 bench µs).
USE_TUNABLE = True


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


ROUTER_N, ROUTER_K = 256, 8192
SKINNY_MAX_M = 256
WS_FLOATS = 16 * 2**20  # split-K partials: N * SPLIT * BM * m tiles floats at most
SEM_COUNT = 16384       # one counter per output tile


# ---------------------------------------------------------------- router


@triton.jit(do_not_specialize=["M"])
def _router_kernel(x_ptr, hi_ptr, lo_ptr, out_ptr, M, stride_xm,
                   N: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr,
                   BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, X_FP32: tl.constexpr = False):
    """out[M, N] += x[:, ks] @ (hi + lo)[:, ks].T for this program's K slice ks.

    Computed transposed (acc is [BN, BM]) so the weight rows fill the MMA's M side
    and the few tokens sit on its narrow N side. With X_FP32, x is FP32 and splits into
    BF16 hi + lo in registers too (the lo x lo term is below FP32 rounding)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    k0 = pid_k * K_SPLIT
    w_offs = rn[:, None] * K + (k0 + rk)[None, :]          # [BN, BK]
    x_offs = rm[None, :] * stride_xm + (k0 + rk)[:, None]  # [BK, BM]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(0, K_SPLIT, BK):
        hi = tl.load(hi_ptr + w_offs)
        lo = tl.load(lo_ptr + w_offs)
        xt = tl.load(x_ptr + x_offs, mask=m_mask[None, :], other=0.0)
        if X_FP32:
            x_hi = xt.to(tl.bfloat16)
            x_lo = (xt - x_hi.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(hi, x_hi, acc)
            acc = tl.dot(lo, x_hi, acc)
            acc = tl.dot(hi, x_lo, acc)
        else:
            acc = tl.dot(hi, xt, acc)
            acc = tl.dot(lo, xt, acc)
        w_offs += BK
        x_offs += BK
    out_offs = rm[None, :] * N + rn[:, None]
    tl.atomic_add(out_ptr + out_offs, acc, mask=m_mask[None, :], sem="relaxed")


def _router_cfg(m):
    """(BN, BM, BK, SPLIT, num_warps, num_stages) for m tokens: the H200 sweep's best (check 2469c1d3)."""
    if m <= 16:
        return 64, 16, 128, 32, 4, 3
    if m <= 32:
        return 64, 32, 128, 32, 4, 3
    if m <= 128:
        return 64, 64, 128, 16, 4, 3
    return 64, 64, 128, 8, 4, 3


def _router(x, state, cfg=None):
    m = x.shape[0]
    bn, bm, bk, split, warps, stages = cfg or _router_cfg(m)
    k_split = ROUTER_K // split
    bk = min(bk, k_split)
    out = torch.zeros((m, ROUTER_N), dtype=torch.float32, device=x.device)
    grid = (ROUTER_N // bn, split, triton.cdiv(m, bm))
    _router_kernel[grid](x, state["router_hi"], state["router_lo"], out, m, x.stride(0),
                         N=ROUTER_N, K=ROUTER_K, K_SPLIT=k_split, BN=bn, BM=bm, BK=bk,
                         X_FP32=x.dtype == torch.float32, num_warps=warps, num_stages=stages)
    return out


# ---------------------------------------------------------------- BF16, few tokens


@triton.jit(do_not_specialize=["M"])
def _skinny_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, sem_ptr, M, N, K, K_SPLIT, SPLIT,
                   BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, USE_WS: tl.constexpr):
    """out[M, N] = x[M, K] @ w[:N].T, transposed like the router (acc is [BN, BM]).

    Program (pid_n, pid_k, pid_m) covers rows pid_n*BN.. of w over K slice pid_k. With
    SPLIT > 1 (USE_WS), slices meet in an FP32 workspace and the last one writes out."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    rn = pid_n * BN + tl.arange(0, BN)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    m_mask = rm < M
    k0 = pid_k * K_SPLIT
    w_ptrs = w_ptr + rn[:, None] * K + (k0 + rk)[None, :]  # [BN, BK]
    x_ptrs = x_ptr + rm[None, :] * K + (k0 + rk)[:, None]  # [BK, BM]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(0, K_SPLIT, BK):
        w = tl.load(w_ptrs, eviction_policy="evict_first")
        xt = tl.load(x_ptrs, mask=m_mask[None, :], other=0.0, eviction_policy="evict_last")
        acc = tl.dot(w, xt, acc)
        w_ptrs += BK
        x_ptrs += BK
    out_ptrs = out_ptr + rm[None, :] * N + rn[:, None]
    if USE_WS:
        tile = pid_m * tl.num_programs(0) + pid_n
        local = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
        ws_tile = ws_ptr + tile * SPLIT * (BN * BM) + local
        tl.store(ws_tile + pid_k * (BN * BM), acc)
        tl.debug_barrier()  # every thread's partials are written before the count goes up
        count = tl.atomic_add(sem_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == SPLIT - 1:  # last slice for this tile: sum the partials in a fixed order
            total = tl.zeros((BN, BM), dtype=tl.float32)
            for s in range(0, SPLIT):
                total += tl.load(ws_tile + s * (BN * BM), mask=m_mask[None, :], other=0.0,
                                 cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])
            tl.atomic_xchg(sem_ptr + tile, 0)  # ready for the next call
    else:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])


# (BN, BK, SPLIT, num_warps, num_stages) per weight and token bucket (m <= 8 when listed, m <= 16,
# m <= 32), led by "tma" for _tma_skinny; or ("c12", stages, strips per warp, split) for the
# lossless 12-bit weights (skinny_c12.cu). From the H200 sweeps (checks 23893c2e, 67e3ee32,
# 99017461, 7266c921). None: cuBLAS was as fast or faster there. "unpooler_slice" is the
# unpooler's 1024-row slice (m <= 8).
_SKINNY_CFG = {
    "qkv_gate": {8: ("c12", 4, 1, 8), 16: ("tma", 64, 256, 2, 4, 4), 32: ("tma", 64, 128, 4, 4, 4)},
    "o": {16: ("tma", 64, 256, 1, 4, 4), 32: ("tma", 64, 128, 1, 4, 6)},
    "pooler": {8: ("c12", 4, 1, 4), 16: ("tma", 64, 256, 1, 4, 4), 32: (64, 128, 1, 4, 7)},
    "unpooler": {16: ("tma", 64, 256, 1, 4, 4), 32: ("tma", 64, 128, 1, 4, 6)},
    "unpooler_slice": {16: ("tma", 64, 256, 4, 4, 4), 32: None},
}


def _project(x, w, n, state, cfg, layer):
    """x @ w[:n].T (w = state[layer]) with the kernel cfg names: TMA, 12-bit or plain skinny."""
    if cfg[0] == "tma":
        return _tma_skinny(x, w, n, state, cfg[1:])
    if cfg[0] == "c12":
        if "c12_" + layer in state:
            return _skinny12(x, state["c12_" + layer], n, state, cfg[1:])
        cfg = _SKINNY_CFG[layer][16]  # no 12-bit copy (CPU, or a caller that didn't make one)
        return _project(x, w, n, state, cfg, layer)
    return _skinny(x, w, n, state, cfg)


def _skinny_cfg(layer, m, n):
    if m > SKINNY_MAX_M:
        return None
    key = "unpooler_slice" if layer == "unpooler" and n < 8192 else layer
    table = _SKINNY_CFG[key]
    if m <= 8 and 8 in table:
        return table[8]
    return table.get(next(b for b in (16, 32, 128, 256) if m <= b))


def _skinny(x, w, n, state, cfg):
    """cfg: (BN, BK, SPLIT, num_warps, num_stages[, BM]); BM defaults to m rounded up to 16 or 32."""
    m, k = x.shape
    bn, bk, split, warps, stages, *rest = cfg
    bm = rest[0] if rest else 16 if m <= 16 else 32 if m <= 32 else 64
    m_tiles, n_tiles = triton.cdiv(m, bm), n // bn
    k_split = k // split
    assert n % bn == 0 and k_split % bk == 0
    assert split == 1 or (n * split * bm * m_tiles <= WS_FLOATS and n_tiles * m_tiles <= SEM_COUNT)
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _skinny_kernel[(n_tiles, split, m_tiles)](
        x, w, out, state["ws"], state["sem"], m, n, k, k_split, split,
        BN=bn, BM=bm, BK=bk, USE_WS=split > 1, num_warps=warps, num_stages=stages)
    return out


# ---------------------------------------------------------------- TMA kernels (H200)


@triton.jit(do_not_specialize=["M"])
def _tma_skinny_kernel(x_desc, w_desc, out_ptr, ws_ptr, sem_ptr, M, N, K_SPLIT,
                       BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, USE_WS: tl.constexpr,
                       STAGES: tl.constexpr):
    """_skinny_kernel with the tiles brought in by TMA (bulk copies; x rows past M arrive as
    zeros): out[M, N] = x @ w[:N].T, acc [BN, BM], one program per (BN rows, K slice)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n0 = pid_n * BN
    k0 = pid_k * K_SPLIT
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for kk in tl.range(0, K_SPLIT, BK, num_stages=STAGES):
        w = w_desc.load([n0, k0 + kk])
        x = x_desc.load([0, k0 + kk])
        acc = tl.dot(w, tl.trans(x), acc)
    rn = n0 + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    m_mask = rm < M
    out_ptrs = out_ptr + rm[None, :] * N + rn[:, None]
    if USE_WS:
        split = tl.num_programs(1)
        tile = pid_n
        local = tl.arange(0, BN)[:, None] * BM + tl.arange(0, BM)[None, :]
        ws_tile = ws_ptr + tile * split * (BN * BM) + local
        tl.store(ws_tile + pid_k * (BN * BM), acc)
        tl.debug_barrier()  # every thread's partials are written before the count goes up
        count = tl.atomic_add(sem_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:  # last slice for this tile: sum the partials in a fixed order
            total = tl.zeros((BN, BM), dtype=tl.float32)
            for s in range(0, split):
                total += tl.load(ws_tile + s * (BN * BM), cache_modifier=".cg")
            tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])
            tl.atomic_xchg(sem_ptr + tile, 0)  # ready for the next call
    else:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[None, :])


@triton.jit
def _tma_gemm_kernel(x_desc, w_desc, o_desc, M, N, K, NUM_PROGS,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
                     WS: tl.constexpr):
    """out[M, N] = x @ w[:N].T for larger M: persistent programs over (BM x BN) output tiles, the
    M tiles of an N tile adjacent (they share its weights in L2), TMA loads and store; WS: warp
    specialized (a producer warp issues the loads)."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    tiles = num_m * tl.cdiv(N, BN)
    for t in tl.range(pid, tiles, NUM_PROGS, warp_specialize=WS):
        pm = t % num_m
        pn = t // num_m
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in tl.range(0, K, BK, num_stages=STAGES):
            a = x_desc.load([pm * BM, kk])
            b = w_desc.load([pn * BN, kk])
            acc = tl.dot(a, b.T, acc)
        o_desc.store([pm * BM, pn * BN], acc.to(tl.bfloat16))


def _tma_skinny(x, w, n, state, cfg):
    """cfg: (BN, BK, SPLIT, num_warps, num_stages); m <= 32."""
    from triton.tools.tensor_descriptor import TensorDescriptor
    m, k = x.shape
    bn, bk, split, warps, stages = cfg
    bm = 16 if m <= 16 else 32
    k_split = k // split
    assert n % bn == 0 and k_split % bk == 0 and m <= 32
    assert split == 1 or (n * split * bm <= WS_FLOATS and n // bn <= SEM_COUNT)
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [bm, bk])
    w_desc = TensorDescriptor(w, [n, k], [k, 1], [bn, bk])
    _tma_skinny_kernel[(n // bn, split)](
        x_desc, w_desc, out, state["ws"], state["sem"], m, n, k_split,
        BN=bn, BM=bm, BK=bk, USE_WS=split > 1, STAGES=stages, num_warps=warps)
    return out


def _tma_gemm(x, w, n, cfg):
    """cfg: (BM, BN, BK, num_warps, num_stages, warp specialized)."""
    from triton.tools.tensor_descriptor import TensorDescriptor
    m, k = x.shape
    bm, bn, bk, warps, stages, ws = cfg
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    x_desc = TensorDescriptor.from_tensor(x, [bm, bk])
    w_desc = TensorDescriptor(w, [n, k], [k, 1], [bn, bk])
    o_desc = TensorDescriptor.from_tensor(out, [bm, bn])
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    progs = min(tiles, _num_sms(x.device))
    _tma_gemm_kernel[(progs,)](x_desc, w_desc, o_desc, m, n, k, progs, BM=bm, BN=bn, BK=bk, STAGES=stages,
                               WS=bool(ws), num_warps=warps)
    return out


_NUM_SMS = {}


def _num_sms(device):
    key = str(device)
    if key not in _NUM_SMS:
        _NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 132
    return _NUM_SMS[key]


# ---------------------------------------------------------------- CUDA, 12-bit weights (H200)

# ---- from skinny_c12.cu
_SKINNY_C12_CU = r"""// BF16 skinny GEMM (out[m, N] = x[m, K] @ W[N, K].T, m <= 32) on H200 with W stored losslessly in
// 12 bits a value: mma.sync.m16n8k16 with the weights as the A operand, decoded in registers.
//
// A BF16 value is (high byte: sign, exponent >> 1; low byte: exponent & 1, 7 mantissa bits). The
// low byte is kept as is (plane L); the high byte becomes a nibble (plane Q): the sign, then
// (exponent >> 1) - base, which covers a 16-binade window. Values outside it (about 1e-4 of
// Gaussian weights) keep a clamped nibble and are corrected from an exception list: exact value
// and decoded value, both FP32, per strip.
//
// Both planes are in A-fragment order (repack_c12): lane l's 8 values of (strip s, k-step t) are
// its mma fragment v0..v7 (reg i = v[2i], v[2i+1]); L: 16 bytes (two k-steps) a lane, Q: 4 words
// (one k-step a word), the nibble of v[2i] at bit 12 - 4i, of v[2i+1] at bit 28 - 4i, so that
// word << 4i holds reg i's signs at bits 15 and 31. They are stored in blocks, one contiguous
// 12 KB block per (group of 4 strips, stage of 8 k-steps): [S/4, T/8, 4 strips, 4 L + 2 Q, 32]
// x 16 bytes, so a CTA's stage is one sequential read.
//
// Work: CTA = (4 * SPW strips = 64 * SPW output rows, K chunk cs) on 4 warps, SPW strips each;
// the planes and the activations stream through a STAGES-deep cp.async pipeline (8 k-steps a
// stage). While the first stages load, each warp adds its strips' exceptions in the CTA's K chunk
// into a shared-memory patch tile, folded into its accumulators at the end. With cta_split > 1
// the CTAs of a strip group reduce through `work`, the last warp to arrive (counted in `sem`)
// finishing.

#include <cuda_bf16.h>
#include <cstdint>

#define DEV __device__ __forceinline__

namespace {

DEV void cp_async16(void* smem, const void* gmem, bool pred) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem), "r"(pred ? 16 : 0));
}
DEV void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEV void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

DEV void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEV uint32_t component(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// One BF16 pair: low bytes in bytes 0 and 2 of lo, the exponent bits (x) at bits 8-10 and 24-26 of
// xs, the signs at bits 15 and 31 of ss. base2 = base << 8 | base << 24.
DEV uint32_t pair(uint32_t lo, uint32_t xs, uint32_t ss, uint32_t base2) {
  return ((xs & 0x07000700u) + lo + base2) | (ss & 0x80008000u);
}

// A fragment of one k-step from its low bytes (l0: v0..v3, l1: v4..v7) and nibble word.
DEV void a_fragment(uint32_t l0, uint32_t l1, uint32_t q, uint32_t base2, uint32_t* a) {
  const uint32_t q1 = q << 4, q2 = q << 8, q3 = q << 12;
  a[0] = pair(__byte_perm(l0, 0, 0x4140), q >> 4, q, base2);
  a[1] = pair(__byte_perm(l0, 0, 0x4342), q, q1, base2);
  a[2] = pair(__byte_perm(l1, 0, 0x4140), q1, q2, base2);
  a[3] = pair(__byte_perm(l1, 0, 0x4342), q2, q3, base2);
}

constexpr int kXPitch = 136;  // activation row pitch in BF16: B-fragment reads hit distinct banks
template <int NT, int SPW>
struct Stage {
  uint4 w[4 * SPW][6][32];  // per strip: 4 x two k-steps of low bytes, 2 x four k-steps of nibbles
  __nv_bfloat16 x[NT * 8][kXPitch];
};

// MODE (diagnostics): 0 normal; 1 the words go to the MMA undecoded; 2 no decode and no MMA
// (the words are only XORed together, so the loads stay live).
template <int NT, int STAGES, int SPW, int MODE = 0>
__global__ void __launch_bounds__(128)
skinny12_kernel(const __nv_bfloat16* __restrict__ x,  // [m, K]
                const uint4* __restrict__ wb,         // [S/4, T/8, 4, 6, 32] blocks
                const int* __restrict__ exc_key,      // [S, 32 slots]: row in strip << 16 | k, -1 empty
                const float2* __restrict__ exc_val,   // [S, 32 slots]: (exact, decoded)
                __nv_bfloat16* __restrict__ out,      // [m, N]
                float* __restrict__ work, int* __restrict__ sem, int m, int K, int N, int cta_split,
                uint32_t base2, int slots) {
  constexpr int CS = 4 * SPW, NV = SPW * NT * 4, BT = NT * 8;
  using St = Stage<NT, SPW>;
  extern __shared__ uint4 smem_raw[];
  St* stages = reinterpret_cast<St*>(smem_raw);
  float* patch = reinterpret_cast<float*>(smem_raw + STAGES * sizeof(St) / sizeof(uint4));  // [4][SPW][16][BT]

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int T = K >> 4;
  const int cs = blockIdx.x % cta_split, sg = blockIdx.x / cta_split;
  const int n_st = K / (128 * cta_split), st0 = cs * n_st;

  // Copies per stage: SPW blocks of 768 uint4 (sequential), NT * 8 rows x 16 chunks of activations.
  constexpr int WI = SPW * 768 / 128;
  const uint4* w_src[WI];
  uint4* w_dst[WI];
#pragma unroll
  for (int i = 0; i < WI; i++) {
    const int item = tid + 128 * i, blk = item / 768, in_blk = item % 768;
    w_src[i] = wb + (static_cast<size_t>(sg * SPW + blk) * (T >> 3) + st0) * 768 + in_blk;
    w_dst[i] = &stages[0].w[0][0][0] + item;
  }
  constexpr int XI = (NT * 128 + 127) / 128;
  const __nv_bfloat16* x_src[XI];
  bool x_ok[XI];
  uint4* x_dst[XI];
#pragma unroll
  for (int i = 0; i < XI; i++) {
    const int item = min(tid + 128 * i, NT * 128 - 1), r = item >> 4, c = item & 15;
    x_ok[i] = r < m && tid + 128 * i < NT * 128;
    x_src[i] = x + static_cast<size_t>(x_ok[i] ? r : 0) * K + st0 * 128 + c * 8;
    x_dst[i] = reinterpret_cast<uint4*>(&stages[0].x[r][c * 8]);
  }
  auto load_stage = [&](int it) {
    if (it < n_st) {
      const size_t off = static_cast<size_t>(it % STAGES) * sizeof(St);
#pragma unroll
      for (int i = 0; i < WI; i++) cp_async16(reinterpret_cast<char*>(w_dst[i]) + off, w_src[i] + it * 768, true);
#pragma unroll
      for (int i = 0; i < XI; i++)
        if (tid + 128 * i < NT * 128)
          cp_async16(reinterpret_cast<char*>(x_dst[i]) + off, x_src[i] + it * 128, x_ok[i]);
    }
    cp_async_commit();
  };

  float acc[NV];
#pragma unroll
  for (int v = 0; v < NV; v++) acc[v] = 0.f;
#pragma unroll
  for (int it = 0; it < STAGES - 1; it++) load_stage(it);

  // This warp's strips' exceptions (up to 4 slots a lane each), loaded now and applied after the
  // main loop: no load here depends on another, so nothing waits for them before then.
  const int strip0 = sg * CS + warp * SPW;
  int ekey[SPW][4];
  float2 eval[SPW][4];
#pragma unroll
  for (int p = 0; p < SPW; p++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const size_t e = static_cast<size_t>(strip0 + p) * (32 * slots) + 32 * j + lane;
      ekey[p][j] = j < slots ? __ldg(exc_key + e) : -1;
      eval[p][j] = j < slots ? __ldg(exc_val + e) : make_float2(0.f, 0.f);
    }

  for (int it = 0; it < n_st; it++) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();  // stage `it` is in for every thread, and stage it - 1 is free to refill
    load_stage(it + STAGES - 1);
    const St& sb = stages[it % STAGES];
    uint4 lreg[SPW][4], qreg[SPW][2];
#pragma unroll
    for (int p = 0; p < SPW; p++) {
#pragma unroll
      for (int j = 0; j < 4; j++) lreg[p][j] = sb.w[warp * SPW + p][j][lane];
      qreg[p][0] = sb.w[warp * SPW + p][4][lane];
      qreg[p][1] = sb.w[warp * SPW + p][5][lane];
    }
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      uint32_t bx[NT][2];
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const __nv_bfloat16* xr = &sb.x[j * 8 + (lane >> 2)][kk * 16 + (lane & 3) * 2];
        bx[j][0] = *reinterpret_cast<const uint32_t*>(xr);
        bx[j][1] = *reinterpret_cast<const uint32_t*>(xr + 8);
      }
#pragma unroll
      for (int p = 0; p < SPW; p++) {
        const uint4& lv = lreg[p][kk >> 1];
        uint32_t a[4];
        if (MODE == 0) {
          a_fragment((kk & 1) ? lv.z : lv.x, (kk & 1) ? lv.w : lv.y, component(qreg[p][kk >> 2], kk & 3), base2, a);
        } else {
          a[0] = (kk & 1) ? lv.z : lv.x;
          a[1] = (kk & 1) ? lv.w : lv.y;
          a[2] = component(qreg[p][kk >> 2], kk & 3);
          a[3] = a[0] ^ a[2];
        }
        if (MODE == 2) {
          acc[p * NT * 4] = __int_as_float(__float_as_int(acc[p * NT * 4]) ^ a[0] ^ a[1] ^ a[2] ^ bx[0][0]);
        } else {
#pragma unroll
          for (int j = 0; j < NT; j++) mma16816(acc + (p * NT + j) * 4, a, bx[j]);
        }
      }
    }
  }
  cp_async_wait<0>();

  // Exceptions in this CTA's K chunk: x[t, k] * (exact - decoded) into the warp's patch tile
  // [SPW][16 rows][BT tokens], then into the accumulators.
  float* pw = patch + warp * (SPW * 16 * BT);
  for (int i = lane; i < SPW * 16 * BT; i += 32) pw[i] = 0.f;
  __syncwarp();
  {
    const int k_lo = st0 * 128, k_hi = k_lo + n_st * 128;
#pragma unroll
    for (int p = 0; p < SPW; p++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int key = ekey[p][j], r = key >> 16, k = key & 0xffff;
        if (key < 0 || k < k_lo || k >= k_hi) continue;
        const float2 v = eval[p][j];
        float xv[BT];
#pragma unroll
        for (int t = 0; t < BT; t++) xv[t] = t < m ? __bfloat162float(x[static_cast<size_t>(t) * K + k]) : 0.f;
#pragma unroll
        for (int t = 0; t < BT; t++)
          if (t < m) atomicAdd(pw + (p * 16 + r) * BT + t, xv[t] * v.x - xv[t] * v.y);
      }
  }
  __syncwarp();  // the patch tile is complete
#pragma unroll
  for (int j = 0; j < NT; j++)
#pragma unroll
    for (int p = 0; p < SPW; p++)
#pragma unroll
      for (int e = 0; e < 4; e++)
        acc[(p * NT + j) * 4 + e] += pw[(p * 16 + (lane >> 2) + (e >> 1) * 8) * BT + j * 8 + (lane & 3) * 2 + (e & 1)];

  if (cta_split > 1) {
    const size_t tile = static_cast<size_t>(strip0 / SPW);
    float* wt = work + tile * cta_split * NV * 32;
#pragma unroll
    for (int v = 0; v < NV; v++) wt[(cs * NV + v) * 32 + lane] = acc[v];
    __threadfence();
    __syncwarp();
    int arrived = 0;
    if (lane == 0) arrived = atomicAdd(sem + tile, 1);
    arrived = __shfl_sync(0xffffffffu, arrived, 0);
    if (arrived != cta_split - 1) return;
    __threadfence();
#pragma unroll
    for (int v = 0; v < NV; v++) acc[v] = 0.f;
    for (int c = 0; c < cta_split; c++) {
#pragma unroll
      for (int v = 0; v < NV; v++) acc[v] += __ldcg(wt + (c * NV + v) * 32 + lane);
    }
    if (lane == 0) atomicExch(sem + tile, 0);  // ready for the next call
  }

  // C fragment: rows (lane/4, +8) of each strip, tokens 2*(lane%4) + {0, 1} of each group.
  const int r0 = lane >> 2, c0 = (lane & 3) * 2;
#pragma unroll
  for (int j = 0; j < NT; j++) {
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int t = j * 8 + c0 + cc;
      if (t >= m) continue;
#pragma unroll
      for (int p = 0; p < SPW; p++) {
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
          const float v = acc[(p * NT + j) * 4 + rr * 2 + cc];
          out[static_cast<size_t>(t) * N + (strip0 + p) * 16 + r0 + rr * 8] = __float2bfloat16(v);
        }
      }
    }
  }
}

}  // namespace

// Launches one GEMM; pointers and the stream come from Python (so a CUDA graph captures it).
// Returns 0, or 1 when no instantiation matches.
int64_t skinny12_gemm(int64_t x, int64_t wb, int64_t exc_key, int64_t exc_val, int64_t slots,
                      int64_t out, int64_t work, int64_t sem, int64_t stream, int64_t m, int64_t K, int64_t N,
                      int64_t nt, int64_t stages, int64_t spw, int64_t cta_split, int64_t base, int64_t mode) {
  const dim3 grid(static_cast<unsigned>(N / (64 * spw) * cta_split));
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const uint32_t base2 = static_cast<uint32_t>(base) << 8 | static_cast<uint32_t>(base) << 24;
#define OKC_CASE(NT, ST, P, MO)                                                                 \
  if (nt == NT && stages == ST && spw == P && mode == MO) {                                     \
    constexpr int smem = ST * static_cast<int>(sizeof(Stage<NT, P>)) + 4 * P * 16 * NT * 8 * 4; \
    static bool attr = false;                                                                  \
    if (!attr) {                                                                               \
      cudaFuncSetAttribute(skinny12_kernel<NT, ST, P, MO>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
      attr = true;                                                                             \
    }                                                                                          \
    skinny12_kernel<NT, ST, P, MO><<<grid, 128, smem, st>>>(                                       \
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint4*>(wb),         \
        reinterpret_cast<const int*>(exc_key), reinterpret_cast<const float2*>(exc_val),       \
        reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(work),                 \
        reinterpret_cast<int*>(sem), static_cast<int>(m), static_cast<int>(K), static_cast<int>(N), \
        static_cast<int>(cta_split), base2, static_cast<int>(slots));                          \
    return 0;                                                                                  \
  }
#define OKC_NT(NT) OKC_CASE(NT, 4, 1, 0) OKC_CASE(NT, 6, 1, 0) OKC_CASE(NT, 8, 1, 0) OKC_CASE(NT, 4, 2, 0) \
  OKC_CASE(NT, 6, 2, 0)
  OKC_CASE(1, 3, 1, 2) OKC_CASE(1, 4, 1, 2) OKC_CASE(1, 6, 1, 2) OKC_CASE(1, 8, 1, 2) OKC_CASE(1, 12, 1, 2)
  OKC_CASE(1, 3, 2, 2) OKC_CASE(1, 4, 2, 2) OKC_CASE(1, 6, 2, 2) OKC_CASE(1, 8, 2, 2)
  OKC_NT(1) OKC_NT(2) OKC_NT(4)
#undef OKC_NT
#undef OKC_CASE
  return 1;
}
"""

# ---- from muse_bf16_proj/c12_layout.py



# A fragment of mma.m16n8k16 for lane l (r0 = l // 4, c0 = 2 * (l % 4)), in register order:
# (r0, c0), (r0, c0+1), (r0+8, c0), (r0+8, c0+1), (r0, c0+8), (r0, c0+9), (r0+8, c0+8), (r0+8, c0+9).
_FRAG_ROWS = [[l // 4 + dr for dr in (0, 0, 8, 8, 0, 0, 8, 8)] for l in range(32)]

_FRAG_COLS = [[2 * (l % 4) + dc for dc in (0, 1, 0, 1, 8, 9, 8, 9)] for l in range(32)]



# Bit offset of value v's nibble in its k-step's word: v[2i] at 12 - 4i, v[2i+1] at 28 - 4i.
_NIBBLE_POS = [12, 28, 8, 24, 4, 20, 0, 16]



def _c12_base(hi7):
    """The 8-value window of (exponent >> 1) covering the most values: its first value."""
    counts = torch.bincount(hi7.flatten(), minlength=128)
    windows = torch.stack([counts[b:b + 8].sum() for b in range(121)])
    return int(windows.argmax())



def repack_c12(w):
    """BF16 [N, K] -> dict: blk uint8 [S/4, T/8, 4, 6, 32, 16] (both planes), exceptions padded per
    strip (exc_key int32 [S, 32 slots] (row in strip << 16 | k, -1 empty), exc_val float32
    [S, 32 slots, 2] (exact, decoded))
    and base. Every value is recovered exactly: from (lo, q) when its exponent is in the window,
    else as decoded + (exact - decoded) from its exception."""
    n, k = w.shape
    s_count, t_count = n // 16, k // 16
    assert n % 64 == 0 and k % 128 == 0
    dev = w.device
    rows = torch.tensor(_FRAG_ROWS, device=dev)
    cols = torch.tensor(_FRAG_COLS, device=dev)
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF                     # [N, K]
    frag = bits.view(s_count, 16, t_count, 16).permute(0, 2, 1, 3)[:, :, rows, cols]  # [S, T, 32, 8]
    lo, hi = frag & 0xFF, frag >> 8
    sign, hi7 = hi >> 7, hi & 0x7F
    base = _c12_base(hi7)
    x = hi7 - base
    exc = (x < 0) | (x > 7)
    x = x.clamp(0, 7)
    nib = (sign << 3) | x
    lo_plane = lo.to(torch.uint8).view(s_count, t_count // 2, 2, 32, 8).permute(0, 1, 3, 2, 4)
    lo_plane = lo_plane.reshape(s_count, t_count // 2, 32, 16).contiguous()
    word = torch.zeros(frag.shape[:-1], dtype=torch.int64, device=dev)
    for v, pos in enumerate(_NIBBLE_POS):
        word |= nib[..., v].to(torch.int64) << pos
    word = (word - (word >> 31 << 32)).to(torch.int32)                      # as signed int32
    q_plane = word.view(s_count, t_count // 4, 4, 32).permute(0, 1, 3, 2).contiguous()
    # Exceptions, by strip then k: positions in [N, K] of the flagged fragment entries.
    s_i, t_i, l_i, v_i = exc.nonzero(as_tuple=True)
    r_i = rows[l_i, v_i]
    k_i = t_i * 16 + cols[l_i, v_i]
    order = torch.argsort(s_i * (16 * k) + k_i * 16 + r_i)
    s_i, r_i, k_i = s_i[order], r_i[order], k_i[order]
    t_i, l_i, v_i = t_i[order], l_i[order], v_i[order]
    dec_bits = (((sign << 7) | (x + base)) << 8 | lo)[s_i, t_i, l_i, v_i]
    dec = (dec_bits - (dec_bits >> 15 << 16)).to(torch.int16).view(torch.bfloat16).float()
    exact = w[s_i * 16 + r_i, k_i].float()
    # Padded per strip: E = 32 * slots entries, key -1 where empty, so a lane's loads need no offsets.
    counts = torch.bincount(s_i, minlength=s_count)
    slots = max(1, (int(counts.max()) + 31) // 32) if s_i.numel() else 1
    assert slots <= 4, f"{int(counts.max())} exceptions in one strip"
    e_pad = 32 * slots
    first = torch.cumsum(counts, 0) - counts
    j_i = torch.arange(s_i.numel(), device=dev) - first[s_i]  # rank within its strip
    exc_key = torch.full((s_count, e_pad), -1, dtype=torch.int32, device=dev)
    exc_val = torch.zeros((s_count, e_pad, 2), dtype=torch.float32, device=dev)
    exc_key[s_i, j_i] = ((r_i << 16) | k_i).to(torch.int32)
    exc_val[s_i, j_i] = torch.stack((exact, dec), dim=1)
    # Blocks [S/4, T/8, 4 strips, 4 L + 2 Q, 32, 16 bytes]: a (4-strip group, stage) is contiguous.
    lo_st = lo_plane.view(s_count, t_count // 8, 4, 32, 16)
    q_st = q_plane.view(torch.uint8).view(s_count, t_count // 8, 2, 32, 16)
    blk = torch.cat((lo_st, q_st), dim=2).view(s_count // 4, 4, t_count // 8, 6, 32, 16)
    blk = blk.permute(0, 2, 1, 3, 4, 5).contiguous()
    return {
        "blk": blk, "base": base, "slots": slots, "n_exc": int(s_i.numel()),
        "exc_key": exc_key.contiguous(), "exc_val": exc_val.contiguous(),
    }


# ---- from rewrite/stream_c12.cu
_STREAM_CU = r"""// Skinny GEMM out[m, N] = x[m, K] @ W[N, K].T for m <= 32 on H200, streaming W straight into
// registers: each warp is an independent streamer of its strips' A fragments (mma.m16n8k16, the
// weights as A), with no shared memory, cp.async or barrier on the weights' path.
//
// Why (skinny_c12.cu diagnosis): that kernel spent ~30 SASS a k-step per strip (decode 22, LDS,
// cp.async, barriers) and, at m >= 16, every warp re-read the whole activation stage from shared
// memory with 32-bit loads; with 2-3 CTAs of 4 warps an SM it was latency-bound, and its split-K
// tail and exception pass sat on the critical path. Here:
// - weights: ld.global.nc 16 B a lane straight into a D-stage register ring (the stage loop
//   unrolled by D, so ring slots are compile-time; the loads predicated, never branched);
// - activations: the CTA's K chunk of x is copied into shared memory once, all copies issued at
//   the start, an mbarrier a stage (a warp waits only for its stage's x); B fragments by
//   ldmatrix (rows past m read one shared zero row, so nothing pads x);
// - decode (12-bit): 10 instructions a k-step (2 shifts, 4 LOP3, 4 PRMT), see decode_c12;
// - exceptions read x from shared memory after the loop (no dependent global loads), broadcast
//   one at a time across the warp (no shared-memory atomics, which are CAS loops for floats);
// - a CTA is WARPS warps = ws strip slots x wk K slices (reduced in shared memory), and split
//   CTAs along K, reduced through `work` (the last warp to arrive finishing, as skinny_c12) or,
//   with cl, as one thread block cluster through distributed shared memory.
//
// Formats (FMT): 4 = c12n through wgmma (m > 8), 3 = 12-bit with repack_c12n's nibble order, 2 = diagnostics (12-bit loads, no
// decode), 1 = the 12-bit blocks of c12_layout.repack_c12 (unchanged), 0 = BF16 in A-fragment
// order (stream_host.repack_bf16_frag: [S, T/8, 8 k-steps, 32 lanes, 8 values]). Swapping in
// another format means a new Fmt<> (words a lane loads per strip-stage, their strides, a_frag).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#define DEV __device__ __forceinline__

namespace okc_stream {

DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// 16 bytes from global memory, not allocated in L1; nothing when pred is 0 (the registers keep
// stale values, which are never used).
DEV uint4 ldg_nc(const void* p, int pred) {
  uint4 v;
  asm volatile(
      "{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n"
      "@q ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "r"(pred));
  return v;
}
DEV void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
// mbarriers: init with an arrival count; this thread's prior cp.asyncs arrive on it when they land
// (.noinc: counted in the init count); wait for phase 0 (each barrier here completes once).
DEV void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEV void cp_async_mbar_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
DEV bool mbar_test(uint32_t bar, uint32_t parity) {  // has the phase of this parity completed? (no wait)
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAITP_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAITP_%=;\n}\n" ::"r"(bar), "r"(parity)
      : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
// A 1D bulk copy (TMA engine) of bytes from global to this CTA's shared memory, completing tx on bar.
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// A 2D TMA load of box {64, rows} at (c0 = k, c1 = row) into dst (128B swizzle per the map),
// completing on bar.
DEV void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void mbar_wait0(uint32_t bar) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra WAIT_%=;\n}\n" ::"r"(bar)
      : "memory");
}
DEV void ldsm_x4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}
DEV void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV uint32_t component(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// Thread block clusters: every thread of the cluster arrives (release) and waits (acquire); a
// shared address of CTA `rank` of the cluster; a float from another CTA's shared memory.
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait0_cluster(uint32_t bar) {  // a barrier completed by other CTAs' st.async
  asm volatile(
      "{\n.reg .pred p;\nWAITC_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@!p bra WAITC_%=;\n}\n" ::"r"(bar)
      : "memory");
}
// 16 bytes into another cluster CTA's shared memory, completing tx bytes on its mbarrier rbar.
DEV void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
DEV int atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEV float ld_dsmem(uint32_t addr) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
  return v;
}

// ---------------------------------------------------------------- 12-bit decode
//
// One k-step's A fragment from its low bytes (l0: v0..v3, l1: v4..v7) and its nibble word q
// (c12_layout: nibble (sign << 3 | x) of v[2i] at bit 12 - 4i, of v[2i+1] at bit 28 - 4i, so q's
// bytes 0..3 hold (high nibble, low nibble) = (v4, v6), (v0, v2), (v5, v7), (v1, v3)).
// The high byte of each value is rebuilt as sign << 7 | (x + B) with B a multiple of 8 (rb = B in
// every byte), so x + B = x | B and one LOP3 masks and ORs: the value comes out exactly
// 2^(2 (B - base)) times the weight (same mantissa and low exponent bit, exponent shifted by an
// even amount), and the kernel scales the FP32 sums back by 2^(2 (base - B)), exactly.
// hh: high nibbles' high bytes (v4, v0, v5, v1); hl: low nibbles' (v6, v2, v7, v3). Then one PRMT
// a register: (lo, hi) of v[2i] and v[2i+1].
DEV void decode_c12(uint32_t l0, uint32_t l1, uint32_t q, uint32_t rb, uint32_t* a) {
  const uint32_t hh = (q & 0x80808080u) | ((q >> 4) & 0x07070707u) | rb;
  const uint32_t hl = ((q << 4) & 0x80808080u) | (q & 0x07070707u) | rb;
  a[0] = __byte_perm(l0, hh, 0x7150);
  a[1] = __byte_perm(l0, hl, 0x7352);
  a[2] = __byte_perm(l1, hh, 0x6140);
  a[3] = __byte_perm(l1, hl, 0x6342);
}

// The same with repack_c12n's nibble order (byte k: x(A_k) bits 0-2, s(A_k) bit 7, x(B_k) bits
// 4-6, s(B_{k-1}) bit 3; A = v0 v1 v4 v5, B = v2 v3 v6 v7): 7 instructions a k-step.
DEV void decode_c12n(uint32_t l0, uint32_t l1, uint32_t q, uint32_t rb, uint32_t* a) {
  const uint32_t ha = (q & 0x87878787u) | rb;
  const uint32_t hb = (__funnelshift_r(q, q, 4) & 0x87878787u) | rb;
  a[0] = __byte_perm(l0, ha, 0x5140);
  a[1] = __byte_perm(l0, hb, 0x5342);
  a[2] = __byte_perm(l1, ha, 0x7160);
  a[3] = __byte_perm(l1, hb, 0x7362);
}

// wgmma (fmt 4): A from registers (the decoded fragments: warp w of the warpgroup holds rows
// 16w..16w+15, the mma.m16n8k16 A layout), B = x from shared memory through a descriptor of a
// K-major 128B-swizzled tile (rows of 64 k = 128 bytes, 16-byte chunk c of row t at c ^ (t & 7),
// 8-row atoms 1024 bytes apart): start >> 4, LBO 1 (unused), SBO 1024 >> 4, layout 1 (128B
// swizzle). A k-step's 16 k are 32 bytes on in the row. The D fragment is the mma C layout per
// 8 columns.
DEV uint64_t sw128_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// (wgmma exists on sm_90a only; nvcc -arch=sm_90a also emits compute_90 PTX, where these trap.)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WG(...) asm volatile(__VA_ARGS__)
#else
#define OKC_WG(...) __trap()
#endif
DEV void wg_fence() { OKC_WG("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { OKC_WG("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEV void wg_wait() { OKC_WG("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
DEV void proxy_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void pin_u(uint32_t& r) { asm volatile("" : "+r"(r)); }
template <int N>
DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db);
template <>
DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db) {
  OKC_WG(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <>
DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db) {
  OKC_WG(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <int FMT>
struct Fmt;

// c12 blocks [S/4, T/8, 4 strips, 6 rows (L k-steps 01, 23, 45, 67; Q k-steps 0-3, 4-7), 32, 16 B]:
// a strip-stage is 6 rows of 512 B, a strip's next stage 12 KB on.
template <>
struct Fmt<1> {
  static constexpr int WPS = 6;
  static constexpr int SB = 12288;
  DEV static size_t strip_base(int s, int T) {
    return static_cast<size_t>(s >> 2) * (T >> 3) * 12288 + (s & 3) * 3072;
  }
  DEV static size_t strip_step(int T) { return 3072; }  // strips s, s+1 (s even) share a group
  DEV static void a_frag(const uint4* w, int kk, uint32_t rb, uint32_t* a) {
    const uint4& l = w[kk >> 1];
    decode_c12((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(w[4 + (kk >> 2)], kk & 3), rb, a);
  }
};

// Diagnostics: the 12-bit loads with the words fed to the MMA undecoded (the output is garbage),
// to time the decode's share.
template <>
struct Fmt<2> : Fmt<1> {
  DEV static void a_frag(const uint4* w, int kk, uint32_t, uint32_t* a) {
    const uint4& l = w[kk >> 1];
    a[0] = (kk & 1) ? l.z : l.x;
    a[1] = (kk & 1) ? l.w : l.y;
    a[2] = component(w[4 + (kk >> 2)], kk & 3);
    a[3] = a[0] ^ a[2];
  }
};

// 12-bit blocks with repack_c12n's nibble order.
template <>
struct Fmt<3> : Fmt<1> {
  DEV static void a_frag(const uint4* w, int kk, uint32_t rb, uint32_t* a) {
    const uint4& l = w[kk >> 1];
    decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(w[4 + (kk >> 2)], kk & 3), rb, a);
  }
};

// c12n through wgmma (m > 8: N = 16 or 32 tokens; strip slots ws a multiple of 4).
template <>
struct Fmt<4> : Fmt<3> {};

// BF16 A fragments [S, T/8, 8 k-steps, 32 lanes, 16 B]: a strip-stage is 4 KB, contiguous.
template <>
struct Fmt<0> {
  static constexpr int WPS = 8;
  static constexpr int SB = 4096;
  DEV static size_t strip_base(int s, int T) { return static_cast<size_t>(s) * (T >> 3) * 4096; }
  DEV static size_t strip_step(int T) { return static_cast<size_t>(T >> 3) * 4096; }
  DEV static void a_frag(const uint4* w, int kk, uint32_t, uint32_t* a) {
    a[0] = w[kk].x;
    a[1] = w[kk].y;
    a[2] = w[kk].z;
    a[3] = w[kk].w;
  }
};

// Shared memory: the x tile (rows 0..mr-1 = tokens, row mr zeros; pitch Kc * 2 + 16 bytes, so
// ldmatrix's 8 rows hit distinct banks), one tile of NV * 32 floats a warp (the K-slice and
// cluster partials), one mbarrier per 128-k stage of the x chunk (even count), the push barrier
// (16 bytes),
// then (cl 2) the push receive buffer, ws * 32 * NV floats.
//
// MB > 0: __launch_bounds__ min blocks (caps the registers so that MB CTAs fit an SM).
// FC = FMT + 8 * XR: XR > 0 streams x through a ring of XR stage slots (each warp bulk-copies its
// share of a stage's token rows; full / empty mbarriers) instead of holding the CTA's whole x
// chunk; the warps then share one K range (ws == WARPS), and exceptions are patched stage by stage.
// With wgmma (FMT 4) the ring's slots are 128B-swizzled TMA boxes of tmx ({64 k, BT rows}, rows past
// m zero-filled), two a stage, issued by warp 0 lane 0; a slot is released half a stage after its
// last wgmma group is issued (when wait_group retires it).
template <int FC, int NT, int SPW, int D, int WARPS, int MB>
__global__ void __launch_bounds__(WARPS * 32, MB)
stream_kernel(const __nv_bfloat16* __restrict__ x,  // [m, K]
              const uint4* __restrict__ wq,         // Fmt<FMT> layout
              const int* __restrict__ exc_key,      // [S, 32 slots]: row in strip << 16 | k, -1 empty
              const float2* __restrict__ exc_val,   // [S, 32 slots]: (exact, decoded)
              __nv_bfloat16* __restrict__ out,      // [m, N]
              float* __restrict__ work, int* __restrict__ sem, int m, int K, int N, int ws, int split,
              uint32_t rb, float scale, int slots, int cl, const __grid_constant__ CUtensorMap tmx) {
  constexpr bool XHEAD = FC >= 64;  // FC + 64: the exception pass runs before the main loop
  constexpr int FMT = FC % 8, XR = (FC % 64) / 8;
  constexpr bool RING = XR > 0;
  constexpr int XP = 272, SLOT = (8 * NT + 1) * XP;  // ring: row pitch, slot = BT rows + a zero row
  using F = Fmt<FMT>;
  constexpr int BT = 8 * NT, NV = SPW * NT * 4, NTHR = WARPS * 32;
  constexpr bool WG = FMT == 4, EXC = FMT == 1 || FMT == 3 || FMT == 4;
  static_assert(!WG || (NT >= 2 && SPW == 1 && WARPS % 4 == 0), "wgmma: N 16 / 32, warpgroups");
  constexpr bool WGR = WG && RING;  // wgmma reading TMA-filled ring slots
  constexpr int NA = !WG && (NT == 1 || (NT == 2 && D == 2)) && SPW == 1 ? 2 : 1;  // accumulator sets (shorter HMMA chains)
  static_assert(D >= 1 && (NT == 1 || NT == 2 || NT == 4) && (SPW == 1 || SPW == 2) && WARPS <= 32, "");
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wk = WARPS / ws, wsi = warp % ws, wki = warp / ws;
  const int cs = blockIdx.x % split, g = blockIdx.x / split;
  // K in 128-k stages: CTA chunk cs is stages [s0, s1) of K / 128 (chunks differ by one stage at
  // most), warp slice wki stages [s0 + w0, s0 + w1) of it (possibly none).
  const int T = K >> 4, n_all = K >> 7, s0 = cs * n_all / split, s1 = (cs + 1) * n_all / split;
  const int n_stc = s1 - s0, w0 = wki * n_stc / wk, w1 = (wki + 1) * n_stc / wk;
  const int kc0 = s0 * 128, kw0 = w0 * 128, Kw = (w1 - w0) * 128;  // kw0: in the chunk
  const int n_st = w1 - w0;
  const int strip0 = (g * ws + wsi) * SPW;
  const int mr = m < BT ? m : BT;
  const int pitch = (n_all + split - 1) / split * 256 + 16;  // the longest chunk's
  const uint32_t sx = smem_addr(smem);
  // wgmma: the x tile 1024-aligned, (longest chunk / 64) blocks of BT rows x 128 bytes (swizzled).
  const int xoff = WG ? (1024 - static_cast<int>(sx & 1023)) & 1023 : 0;
  const int n_kb = (n_all + split - 1) / split * 2;
  const int xend = WGR ? xoff + XR * BT * 256 : RING ? XR * SLOT : WG ? xoff + n_kb * BT * 128 : (mr + 1) * pitch;
  const uint32_t xb = sx + xoff;
  float* tile = reinterpret_cast<float*>(smem + xend) + warp * (NV * 32);

  // Weights first (the longest wait): the prologue's D stages.
  const char* wp[SPW];
#pragma unroll
  for (int p = 0; p < SPW; p++)
    wp[p] = reinterpret_cast<const char*>(wq) + F::strip_base(strip0, T) + p * F::strip_step(T) +
            static_cast<size_t>((kc0 + kw0) >> 7) * F::SB + lane * 16;
  uint4 buf[D][SPW][F::WPS];
#pragma unroll
  for (int d = 0; d < D; d++)
#pragma unroll
    for (int p = 0; p < SPW; p++)
#pragma unroll
      for (int j = 0; j < F::WPS; j++) buf[d][p][j] = ldg_nc(wp[p] + d * F::SB + j * 512, d < n_st);

  // The CTA's x chunk (rows 0..mr-1) and the zero row. Each 128-k stage of it has an mbarrier that
  // completes when that stage's copies land (cp.async.mbarrier.arrive by each copying thread), so
  // a warp waits for its stage's x, not for the whole chunk.
  const int pieces = mr * 16, n_cp = pieces < 32 ? pieces : 32;  // copying lanes a stage (one warp)
  const uint32_t bars = sx + xend + WARPS * NV * 32 * 4;  // ring: full[XR], empty[XR]
  if (RING) {
    for (int i = tid; i < XR; i += NTHR) {
      mbar_init(bars + i * 8, 1);
      mbar_init(bars + (XR + i) * 8, WARPS);
    }
    if (!WGR)
      for (int i = tid; i < XR * 17; i += NTHR)  // each slot's zero row
        *reinterpret_cast<uint4*>(smem + (i / 17) * SLOT + BT * XP + (i % 17) * 16) = make_uint4(0u, 0u, 0u, 0u);
  } else {
    for (int i = tid; i < n_stc; i += NTHR) mbar_init(bars + i * 8, n_cp);
  }
  if (RING) {
  } else if (WG) {  // rows mr..BT-1 of every block are zeros (the MMA reads all BT rows)
    for (int i = tid; i < n_kb * (BT - mr) * 8; i += NTHR) {
      const int kb = i / ((BT - mr) * 8), rest = i - kb * ((BT - mr) * 8);
      *reinterpret_cast<uint4*>(smem + xoff + kb * BT * 128 + (mr + (rest >> 3)) * 128 + (rest & 7) * 16) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  } else {
    for (int i = tid; i < (pitch >> 4); i += NTHR)
      *reinterpret_cast<uint4*>(smem + mr * pitch + i * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  // cl == 2: this CTA receives its share of the cluster's partials (lanes (32 / split) * rank.. of
  // each strip slot) by st.async, counted in tx bytes on rbar; the cluster arrives now and waits
  // before pushing (so every CTA's rbar is initialized by then).
  const bool push = cl == 2 && split > 1;
  const uint32_t rbar = bars + (RING ? 2 * XR : (n_stc + 1) & ~1) * 8, rbuf = rbar + 16;  // (rbuf 16-byte aligned)
  if (push && tid == 0) {
    mbar_init(rbar, 1);
    mbar_init_fence();
    mbar_expect_tx(rbar, ws * 32 * NV * 4);
  }
  mbar_init_fence();
  __syncthreads();  // barriers initialized, zero row written
  if (push) cluster_arrive_relaxed();
  // Warp w copies the x of stages [w n_stc / WARPS, (w + 1) n_stc / WARPS): its own K slice when
  // the warps' slices are private, and no warp holds up its start issuing everyone's copies.
  // Ring: stage st of the chunk goes to slot st % XR, its use st / XR. Each warp's lane 0 copies its
  // share of the token rows (one 256-byte bulk copy a row), warp 0 also arming full[slot] with the
  // stage's bytes (a copy landing first leaves the tx count negative until then, which is fine).
  const uint32_t full_b = bars, empty_b = bars + XR * 8;
  const int t_lo = warp * mr / WARPS, t_hi = (warp + 1) * mr / WARPS;
  auto ring_issue = [&](int st) {
    if constexpr (WGR) {  // warp 0 only: the stage's two swizzled boxes
      if (lane == 0) {
        const uint32_t slot = st % XR, fb = full_b + slot * 8;
        mbar_expect_tx(fb, BT * 256);
        tma_load_2d(xb + slot * (BT * 256), &tmx, fb, kc0 + st * 128, 0);
        tma_load_2d(xb + slot * (BT * 256) + BT * 128, &tmx, fb, kc0 + st * 128 + 64, 0);
      }
    } else if (lane == 0) {
      const uint32_t slot = st % (RING ? XR : 1), fb = full_b + slot * 8;
      if (warp == 0) mbar_expect_tx(fb, mr * 256);
      const __nv_bfloat16* xs = x + kc0 + st * 128;
      for (int t = t_lo; t < t_hi; t++) bulk_g2s(sx + slot * SLOT + t * XP, xs + static_cast<size_t>(t) * K, 256, fb);
    }
  };
  int nxt = 0;  // this warp's next ring stage to issue
  if (RING) {
    if (!WGR || warp == 0)
      for (; nxt < XR && nxt < n_stc; nxt++) ring_issue(nxt);
  } else if (lane < n_cp) {
    const __nv_bfloat16* xs = x + kc0;
    for (int st = warp * n_stc / WARPS; st < (warp + 1) * n_stc / WARPS; st++) {
      for (int i = lane; i < pieces; i += 32) {
        const int r = i >> 4, c = i & 15;
        const uint32_t dst = WG ? xb + (2 * st + (c >> 3)) * (BT * 128) + r * 128 + (((c & 7) ^ (r & 7)) << 4)
                                : sx + r * pitch + st * 256 + c * 16;
        cp_async16(dst, xs + static_cast<size_t>(r) * K + st * 128 + c * 8);
      }
      cp_async_mbar_arrive(bars + st * 8);
    }
  }

  // This warp's strips' exceptions (12-bit only), applied after the loop.
  int ekey[SPW][4];
  float2 eval[SPW][4];
#pragma unroll
  for (int p = 0; p < SPW; p++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      ekey[p][j] = -1;
      eval[p][j] = make_float2(0.f, 0.f);
      if (EXC && j < slots) {
        const size_t e = static_cast<size_t>(strip0 + p) * (32 * slots) + 32 * j + lane;
        ekey[p][j] = __ldg(exc_key + e);
        eval[p][j] = __ldg(exc_val + e);
      }
    }

  // ldmatrix row addresses: NT = 1: matrix l / 8 = (k-step 2kp + l / 16, k half (l / 8) % 2) of
  // tokens 0-7; NT >= 2: matrix l / 8 = (token group l / 16, k half (l / 8) % 2) of one k-step
  // (x1: token groups 2, 3).
  auto row_addr = [&](int t) { return RING ? sx + (t < mr ? t : BT) * XP : sx + (t < mr ? t : mr) * pitch; };
  uint32_t xa0, xa1 = 0;
  if (NT == 1) {
    xa0 = row_addr(lane & 7) + (lane >> 3) * 16 + kw0 * 2;
  } else {
    const int t = ((lane >> 4) << 3) + (lane & 7);
    xa0 = row_addr(t) + ((lane >> 3) & 1) * 16 + kw0 * 2;
    if (NT == 4) xa1 = row_addr(t + 16) + ((lane >> 3) & 1) * 16 + kw0 * 2;
  }

  float acc[NA][NV];
#pragma unroll
  for (int u = 0; u < NA; u++)
#pragma unroll
    for (int v = 0; v < NV; v++) acc[u][v] = 0.f;
  if constexpr (WGR) {
#pragma unroll
    for (int v = 0; v < NV; v++) tile[v * 32 + lane] = 0.f;
  }

  // One stage (8 k-steps) from ring slot d, its x at shared offset xo (from xa0 / xa1), once its
  // x barrier bar has completed.
  const float inv_scale = 1.f / scale;  // (a power of 2: exact)
  // Ring helpers: keep this warp's share of the ring XR - 1 stages ahead (warp 0 alone with wgmma),
  // blocking only for stage st's own copy; and patch stage st's exceptions from its slot.
  [[maybe_unused]] int prev_slot = -1;  // (wgmma ring) the slot whose release waits for a retire
  auto ring_produce = [&](int st) {
    while (nxt < n_stc && nxt < st + XR) {
      const uint32_t eb = empty_b + (nxt % (RING ? XR : 1)) * 8, par = ((nxt / (RING ? XR : 1)) - 1) & 1;
      if (nxt > st) {
        if (!mbar_test(eb, par)) break;
      } else {
        mbar_wait(eb, par);
      }
      ring_issue(nxt);
      nxt++;
    }
  };
  auto xval = [&](uint32_t slot, int t, int kc) {  // x[t, stage k0 + kc] in a ring slot
    const uint8_t* p = WGR ? smem + xoff + slot * (BT * 256) + (kc >> 6) * (BT * 128) + t * 128 +
                                 ((((kc >> 3) & 7) ^ (t & 7)) << 4) + (kc & 7) * 2
                           : smem + slot * SLOT + t * XP + kc * 2;
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
  };
  auto ring_patch = [&](int st, uint32_t slot) {
    if constexpr (EXC && RING) {  // this stage's exceptions, one at a time across the warp, from the slot
        // (the masks of the up to 4 key slots, then one loop body: the common no-hit case is 4
        // compares and ballots)
        const int sk0 = kc0 + st * 128;
#pragma unroll
        for (int p = 0; p < SPW; p++) {
          unsigned hm[4];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int kr = (ekey[p][j] & 0xffff) - sk0;
            hm[j] = __ballot_sync(0xffffffffu, ekey[p][j] >= 0 && static_cast<unsigned>(kr) < 128u);
          }
          while (hm[0] | hm[1] | hm[2] | hm[3]) {
            const int j = hm[0] ? 0 : hm[1] ? 1 : hm[2] ? 2 : 3;
            const unsigned mj = j == 0 ? hm[0] : j == 1 ? hm[1] : j == 2 ? hm[2] : hm[3];
            const int src = __ffs(mj) - 1;
            if (j == 0) hm[0] &= mj - 1; else if (j == 1) hm[1] &= mj - 1; else if (j == 2) hm[2] &= mj - 1; else hm[3] &= mj - 1;
            const int key = j == 0 ? ekey[p][0] : j == 1 ? ekey[p][1] : j == 2 ? ekey[p][2] : ekey[p][3];
            const float2 ev = j == 0 ? eval[p][0] : j == 1 ? eval[p][1] : j == 2 ? eval[p][2] : eval[p][3];
            const int hk = __shfl_sync(0xffffffffu, key, src);
            const float ex = __shfl_sync(0xffffffffu, ev.x, src), de = __shfl_sync(0xffffffffu, ev.y, src);
            const int r = hk >> 16, kc = (hk & 0xffff) - sk0;
            if ((r & 7) == (lane >> 2)) {
#pragma unroll
              for (int jt = 0; jt < NT; jt++)
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                  const int t = jt * 8 + (lane & 3) * 2 + cc;
                  const float xv = t < mr ? xval(slot, t, kc) : 0.f;
                  const float dv = (xv * ex - xv * de) * inv_scale;
                  if constexpr (WG) {  // (wgmma owns the accumulators while its groups are in flight)
                    tile[((p * NT + jt) * 4 + cc) * 32 + lane] += r < 8 ? dv : 0.f;
                    tile[((p * NT + jt) * 4 + 2 + cc) * 32 + lane] += r < 8 ? 0.f : dv;
                  } else {
                    acc[0][(p * NT + jt) * 4 + cc] += r < 8 ? dv : 0.f;
                    acc[0][(p * NT + jt) * 4 + 2 + cc] += r < 8 ? 0.f : dv;
                  }
                }
            }
          }
        }
      }
  };

  auto compute = [&](const uint4 (&w)[SPW][F::WPS], uint32_t xo, uint32_t bar, int st) {
    if constexpr (WG) {
      // Two halves of 4 k-steps: decode a half's A fragments into its own registers, fence, issue,
      // commit, then wait until one group is left, which retires the other half's previous wgmmas
      // before their registers are written again. The pins keep each decode before its fence.
      uint32_t xs0 = xb + ((kw0 + xo / 2) >> 6) * (BT * 128);  // block of this stage's first k
      [[maybe_unused]] uint32_t slot = 0;
      if constexpr (WGR) {
        slot = st % XR;
        if (warp == 0) ring_produce(st);
        mbar_wait(full_b + slot * 8, (st / XR) & 1);  // this stage's x is in
        xs0 = xb + slot * (BT * 256);
        ring_patch(st, slot);
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          F::a_frag(w[0], 4 * h + j, rb, a[j]);
#pragma unroll
          for (int r = 0; r < 4; r++) pin_u(a[j][r]);
        }
        wg_fence();
#pragma unroll
        for (int j = 0; j < 4; j++) wgmma_rs<BT>(acc[0], a[j], sw128_desc(xs0 + h * (BT * 128) + j * 32));
        wg_commit();
        wg_wait<1>();
        if constexpr (WGR) {
          if (h == 0 && prev_slot >= 0) {  // the previous stage's last group has retired: free its slot
            __syncwarp();
            if (lane == 0) mbar_arrive(empty_b + prev_slot * 8);
          }
        }
      }
      if constexpr (WGR) prev_slot = static_cast<int>(slot);
    } else {
    [[maybe_unused]] uint32_t slot = 0;
    if constexpr (RING) {
      slot = st % XR;
      ring_produce(st);
      mbar_wait(full_b + slot * 8, (st / XR) & 1);  // this stage's x is in
      xo = slot * SLOT;
      ring_patch(st, slot);
    } else {
      mbar_wait0(bar);  // this stage's x is in
    }
#pragma unroll
    for (int kp = 0; kp < 4; kp++) {
      uint32_t b[2][NT][2];
      if constexpr (NT == 1) {
        uint32_t r[4];
        ldsm_x4(xa0 + xo + kp * 64, r);
        b[0][0][0] = r[0]; b[0][0][1] = r[1]; b[1][0][0] = r[2]; b[1][0][1] = r[3];
      } else {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          uint32_t r[4];
          ldsm_x4(xa0 + xo + (2 * kp + h) * 32, r);
          b[h][0][0] = r[0]; b[h][0][1] = r[1]; b[h][1][0] = r[2]; b[h][1][1] = r[3];
          if constexpr (NT == 4) {
            ldsm_x4(xa1 + xo + (2 * kp + h) * 32, r);
            b[h][2][0] = r[0]; b[h][2][1] = r[1]; b[h][3][0] = r[2]; b[h][3][1] = r[3];
          }
        }
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int p = 0; p < SPW; p++) {
          uint32_t a[4];
          F::a_frag(w[p], 2 * kp + h, rb, a);
#pragma unroll
          for (int j = 0; j < NT; j++) mma16816(&acc[h % NA][(p * NT + j) * 4], a, b[h][j]);
        }
      }
    }
    if constexpr (RING) {  // the slot is read: release it to warp 0's next copy
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + slot * 8);
    }
    }
  };
  if constexpr (WG && !RING) {
    // wgmma reads x through the async proxy: wait for this warp's whole x slice (cp.async and the
    // zero rows are generic-proxy writes) and fence once, rather than a fence (MEMBAR) a stage.
    for (int st = w0; st < w1; st++) mbar_wait0(bars + st * 8);
    proxy_fence_async();
  }

  // C fragment: rows (lane/4, +8) of each strip, tokens 2*(lane%4) + {0, 1} of each group;
  // res index (p * NT + j) * 4 + rr * 2 + cc.
  const int r0 = lane >> 2, c0 = (lane & 3) * 2;
  float corr[NV];
#pragma unroll
  for (int v = 0; v < NV; v++) corr[v] = 0.f;
  // Exceptions in this warp's K range, one at a time across the warp: tgt += x[t, k] * (exact - decoded).
  // After the main loop (as before) this serial chain sat on the kernel's tail (~0.4 µs on qkv / pooler
  // m = 1, judge checks 8afaaa71, 621b08b7); with XHEAD it runs first, once the warp's x stages have
  // landed, while the first D weight stages are in flight (and the tables' registers die before the loop).
  auto exc_pass = [&](float* tgt) {
    // (no shared atomics: a float atomicAdd to shared memory is a CAS loop, m of them an exception)
    const __nv_bfloat16* xt = reinterpret_cast<const __nv_bfloat16*>(smem);
#pragma unroll
    for (int p = 0; p < SPW; p++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int key = ekey[p][j], kr = (key & 0xffff) - kc0;
        unsigned hits = __ballot_sync(0xffffffffu, key >= 0 && kr >= kw0 && kr < kw0 + Kw);
        while (hits) {
          const int src = __ffs(hits) - 1;
          hits &= hits - 1;
          const int hk = __shfl_sync(0xffffffffu, key, src);
          const float ex = __shfl_sync(0xffffffffu, eval[p][j].x, src);
          const float de = __shfl_sync(0xffffffffu, eval[p][j].y, src);
          const int r = hk >> 16, kc = (hk & 0xffff) - kc0;
          if ((r & 7) == r0) {
#pragma unroll
            for (int jt = 0; jt < NT; jt++)
#pragma unroll
              for (int cc = 0; cc < 2; cc++) {
                const int t = jt * 8 + c0 + cc;
                if (t < mr) {
                  const float xv = __bfloat162float(
                      WG ? xt[(xoff + (kc >> 6) * BT * 128 + t * 128 + ((((kc >> 3) & 7) ^ (t & 7)) << 4)) / 2 + (kc & 7)]
                         : xt[t * (pitch >> 1) + kc]);
                  const float dv = xv * ex - xv * de;
                  if (r < 8)
                    tgt[(p * NT + jt) * 4 + cc] += dv;
                  else
                    tgt[(p * NT + jt) * 4 + 2 + cc] += dv;
                }
              }
          }
        }
      }
    };
  if (EXC && !RING && XHEAD) {
    for (int st = w0; st < w1; st++) mbar_wait0(bars + st * 8);
    exc_pass(corr);
  }

  // Rounds of D stages (slot d = stage % D is compile-time), each slot refilled with stage
  // it + d + D right after it is used; then the last n_st % D stages.
  int it = 0;
  uint32_t xo = 0, bar = bars + (kw0 >> 7) * 8;
  for (; it + D <= n_st; it += D) {
#pragma unroll
    for (int d = 0; d < D; d++) {
      compute(buf[d], xo + d * 256, bar + d * 8, it + d);
      const int more = it + d + D < n_st;
#pragma unroll
      for (int p = 0; p < SPW; p++)
#pragma unroll
        for (int j = 0; j < F::WPS; j++) buf[d][p][j] = ldg_nc(wp[p] + (d + D) * F::SB + j * 512, more);
    }
    xo += D * 256;
    bar += D * 8;
#pragma unroll
    for (int p = 0; p < SPW; p++) wp[p] += D * F::SB;
  }
#pragma unroll
  for (int d = 0; d < D - 1; d++)
    if (it + d < n_st) compute(buf[d], xo + d * 256, bar + d * 8, it + d);

  if constexpr (WG) wg_wait<0>();  // every wgmma retired before the accumulators are read
  if constexpr (WGR) {  // the exception patches gathered in the warp's tile
#pragma unroll
    for (int v = 0; v < NV; v++) acc[0][v] += tile[v * 32 + lane];
  }
  float res[NV];
#pragma unroll
  for (int v = 0; v < NV; v++) res[v] = (NA == 2 ? acc[0][v] + acc[NA - 1][v] : acc[0][v]) * scale;

  if (EXC && !RING && !XHEAD) exc_pass(res);
#pragma unroll
  for (int v = 0; v < NV; v++) res[v] += corr[v];

  // The K slices of this CTA's strips meet in shared memory (in slice order), in the tiles of the
  // lead warps (K slice 0).
  const bool lead = wki == 0, dsm = cl == 1 && split > 1;
  if (push) cluster_wait();  // (every thread: it arrived at the start)
  if (wk > 1) {
    __syncwarp();
#pragma unroll
    for (int v = 0; v < NV; v++) tile[v * 32 + lane] = res[v];
    __syncthreads();
    if (!lead && !dsm) return;  // (push: after its cluster wait above)
    if (lead)
      for (int i = 1; i < wk; i++) {
        const float* o = tile + i * ws * (NV * 32);
#pragma unroll
        for (int v = 0; v < NV; v++) res[v] += o[v * 32 + lane];
      }
  }

  if (push) {  // lane l's partial goes to cluster CTA l / (32 / split), which sums and stores it
    if (!lead) return;
    const int lpc = 32 / split, me = static_cast<int>(cluster_rank()), q = lane / lpc;
    const uint32_t dst = rbuf + ((me * ws + wsi) * lpc + lane % lpc) * NV * 4;
#pragma unroll
    for (int v = 0; v < NV; v += 4)
      st_async_v4(mapa(dst + v * 4, q), res[v], res[v + 1], res[v + 2], res[v + 3], mapa(rbar, q));
    if (q != me) return;
    mbar_wait0_cluster(rbar);
#pragma unroll
    for (int v = 0; v < NV; v++) res[v] = 0.f;
    for (int r = 0; r < split; r++) {
      const float* src = reinterpret_cast<const float*>(smem + (rbuf - sx)) + ((r * ws + wsi) * lpc + lane % lpc) * NV;
#pragma unroll
      for (int v = 0; v < NV; v++) res[v] += src[v];
    }
  } else if (dsm) {  // split CTAs in one cluster: rank 0 sums the others' partials from their shared memory
    if (lead) {
      __syncwarp();
#pragma unroll
      for (int v = 0; v < NV; v++) tile[v * 32 + lane] = res[v];
    }
    cluster_sync();  // every partial is in
    const bool root = cluster_rank() == 0;
    if (root && lead) {
      const uint32_t ta = smem_addr(tile) + lane * 4;
      for (int c = 1; c < split; c++) {
        const uint32_t ra = mapa(ta, c);
#pragma unroll
        for (int v = 0; v < NV; v++) res[v] += ld_dsmem(ra + v * 128);
      }
    }
    cluster_sync();  // rank 0 is done reading before any CTA of the cluster exits
    if (!root || !lead) return;
  } else if (split > 1) {  // the CTAs of a strip set meet in `work`; the last warp to arrive finishes
    const size_t ts = static_cast<size_t>(strip0 / SPW);
    float* wt = work + ts * split * NV * 32;
#pragma unroll
    for (int v = 0; v < NV; v++) wt[(cs * NV + v) * 32 + lane] = res[v];
    __syncwarp();  // the warp's partials, then lane 0's release (no SC fence, no L1 invalidate)
    int arrived = 0;
    if (lane == 0) arrived = atom_add_acq_rel(sem + ts, 1);
    arrived = __shfl_sync(0xffffffffu, arrived, 0);
    if (arrived != split - 1) return;
    __syncwarp();  // lane 0's acquire before the warp's loads (L2, .cg)
#pragma unroll
    for (int v = 0; v < NV; v++) res[v] = 0.f;
    for (int c = 0; c < split; c++) {
#pragma unroll
      for (int v = 0; v < NV; v++) res[v] += __ldcg(wt + (c * NV + v) * 32 + lane);
    }
    if (lane == 0) atomicExch(sem + ts, 0);  // ready for the next call
  }

#pragma unroll
  for (int j = 0; j < NT; j++)
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int t = j * 8 + c0 + cc;
      if (t >= m) continue;
#pragma unroll
      for (int p = 0; p < SPW; p++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++)
          out[static_cast<size_t>(t) * N + (strip0 + p) * 16 + r0 + rr * 8] =
              __float2bfloat16(res[(p * NT + j) * 4 + rr * 2 + cc]);
    }
}

}  // namespace okc_stream

// cuTensorMapEncodeTiled through the runtime's driver entry point (no -lcuda), as gemm_wg.cu.
static PFN_cuTensorMapEncodeTiled_v12000 okc_stream_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess) fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// Launches one GEMM; pointers and the stream come from Python (so a CUDA graph captures it).
// fmt 1: wq = repack_c12's blk, exc_* its tables, rb = B in every byte, scale = 2^(2 (base - B));
// fmt 0: wq = repack_bf16_frag's, the rest unused. Grid: N / (16 * spw * ws) strip sets x split
// (any split: the K chunks differ by one 128-k stage at most).
// fmt + 8 R: the x ring of R stage slots (ws == warps).
// cl 1: the split CTAs of a strip set form a thread block cluster, rank 0 summing the others'
// partials from their shared memory (two cluster barriers); cl 2: the same cluster, each CTA
// pushing slices of its partials (st.async) to the CTA that sums and stores them (split a power of
// 2 up to 16; one cluster barrier, arrived at the start).
// Returns 0, 1 when no instantiation matches, 2 for a shape it can't split, 3 when the x chunk
// doesn't fit shared memory, or 1000 + a CUDA error.
int64_t stream_gemm(int64_t x, int64_t wq, int64_t exc_key, int64_t exc_val, int64_t slots, int64_t out,
                    int64_t work, int64_t sem, int64_t stream, int64_t m, int64_t K, int64_t N, int64_t fmt,
                    int64_t nt, int64_t spw, int64_t d, int64_t warps, int64_t mb, int64_t ws, int64_t split,
                    int64_t rb, double scale, int64_t cl) {
  const int64_t fmt_k = fmt;  // the instantiation's FC (+ 64: exception pass first)
  fmt %= 64;
  if (ws <= 0 || warps % ws || N % (16 * spw * ws) || K % 128 || split < 1 || split > K / 128 || m > 8 * nt ||
      K > 65536 || (cl && split > 16) || (cl == 2 && 32 % split) || (fmt % 8 == 4 && (ws % 4 || nt < 2)) ||
      (fmt / 8 && ws != warps))
    return 2;
  const int kc = static_cast<int>((K / 128 + split - 1) / split * 128), bt = static_cast<int>(8 * nt);
  const int mr = static_cast<int>(m < bt ? m : bt);
  const int nv = static_cast<int>(spw * nt * 4);
  const int xr = static_cast<int>(fmt / 8), bf = static_cast<int>(fmt % 8);
  const int xbytes = xr ? (bf == 4 ? 1024 + xr * bt * 256 : xr * (bt + 1) * 272)
                       : bf == 4 ? 1024 + kc / 64 * bt * 128 : (mr + 1) * (kc * 2 + 16);
  const int smem = xbytes + static_cast<int>(warps) * nv * 32 * 4 + (xr ? 16 * xr : kc / 128 * 8) + 32 +
                   (cl == 2 ? static_cast<int>(ws) * 32 * nv * 4 : 0);
  if (smem > 227 * 1024) return 3;
  const dim3 grid(static_cast<unsigned>(N / (16 * spw * ws) * split));
  // x [m, K] in boxes of {64 k, bt rows}, 128B swizzle, rows past m zero-filled (wgmma ring only).
  CUtensorMap tmx;
  std::memset(&tmx, 0, sizeof(tmx));
  if (xr && bf == 4) {
    auto fn = okc_stream_encode_fn();
    if (!fn) return 20;
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(m)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(K) * 2};
    const cuuint32_t box[2] = {64u, static_cast<cuuint32_t>(bt)};
    const cuuint32_t es[2] = {1u, 1u};
    if (fn(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, es,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return 21;
  }
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchConfig_t lc = {};
  lc.gridDim = grid;
  lc.dynamicSmemBytes = smem;
  lc.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(split);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  lc.attrs = attr;
  lc.numAttrs = cl && split > 1 ? 1 : 0;
#define OKC_CASE(FM, NT, P, DD, W, MB)                                                                  \
  if (fmt_k == FM && nt == NT && spw == P && d == DD && warps == W && mb == MB) {                       \
    auto* kern = okc_stream::stream_kernel<FM, NT, P, DD, W, MB>;                                       \
    static bool attr_set = false;                                                                       \
    if (!attr_set) {                                                                                    \
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);              \
      cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                    \
      attr_set = true;                                                                                  \
    }                                                                                                   \
    lc.blockDim = dim3(W * 32);                                                                         \
    const cudaError_t err = cudaLaunchKernelEx(                                                         \
        &lc, kern, reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint4*>(wq),       \
        reinterpret_cast<const int*>(exc_key), reinterpret_cast<const float2*>(exc_val),                \
        reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(work), reinterpret_cast<int*>(sem), \
        static_cast<int>(m), static_cast<int>(K), static_cast<int>(N), static_cast<int>(ws),            \
        static_cast<int>(split), static_cast<uint32_t>(rb), static_cast<float>(scale), static_cast<int>(slots), \
        static_cast<int>(cl), tmx);                                                                     \
    return err == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(err);                                   \
  }
  // OKC_CASES_BEGIN (stream_host.STREAM_BUILT: fmt, nt, spw, D, warps, mb)
  OKC_CASE(0, 1, 1, 2, 4, 0) OKC_CASE(0, 1, 1, 3, 4, 0) OKC_CASE(0, 1, 1, 2, 8, 0) OKC_CASE(0, 1, 1, 3, 8, 0)
  OKC_CASE(0, 2, 1, 2, 4, 0) OKC_CASE(0, 2, 1, 2, 8, 0) OKC_CASE(0, 4, 1, 2, 4, 0) OKC_CASE(0, 4, 1, 2, 8, 0)
  OKC_CASE(2, 1, 1, 2, 4, 0) OKC_CASE(2, 1, 1, 3, 4, 0) OKC_CASE(2, 1, 1, 2, 8, 0) OKC_CASE(2, 1, 1, 3, 8, 0)
  OKC_CASE(0, 1, 1, 2, 16, 0) OKC_CASE(2, 1, 1, 3, 16, 0) OKC_CASE(0, 4, 1, 2, 16, 0) OKC_CASE(3, 1, 1, 2, 4, 0)
  OKC_CASE(3, 1, 1, 3, 4, 0) OKC_CASE(3, 1, 1, 4, 4, 0) OKC_CASE(3, 1, 1, 2, 8, 0) OKC_CASE(3, 1, 1, 3, 8, 0)
  OKC_CASE(3, 1, 1, 4, 8, 0) OKC_CASE(3, 2, 1, 2, 4, 0) OKC_CASE(3, 2, 1, 3, 4, 0) OKC_CASE(3, 2, 1, 2, 8, 0)
  OKC_CASE(3, 2, 1, 3, 8, 0) OKC_CASE(3, 4, 1, 2, 4, 0) OKC_CASE(3, 4, 1, 2, 8, 0) OKC_CASE(3, 1, 1, 2, 16, 0)
  OKC_CASE(3, 1, 1, 3, 16, 0) OKC_CASE(3, 4, 1, 2, 16, 0) OKC_CASE(3, 2, 1, 2, 16, 0) OKC_CASE(0, 2, 1, 2, 16, 0)
  OKC_CASE(2, 2, 1, 2, 8, 0) OKC_CASE(2, 4, 1, 2, 8, 0) OKC_CASE(35, 2, 1, 2, 4, 0) OKC_CASE(35, 2, 1, 2, 8, 0)
  OKC_CASE(35, 2, 1, 2, 16, 0) OKC_CASE(35, 4, 1, 2, 4, 0) OKC_CASE(35, 4, 1, 2, 8, 0) OKC_CASE(35, 4, 1, 2, 16, 0)
  OKC_CASE(51, 2, 1, 2, 8, 0) OKC_CASE(51, 2, 1, 2, 16, 0) OKC_CASE(51, 4, 1, 2, 8, 0) OKC_CASE(51, 4, 1, 2, 16, 0)
  OKC_CASE(35, 2, 1, 3, 8, 0) OKC_CASE(32, 2, 1, 2, 8, 0) OKC_CASE(32, 2, 1, 2, 16, 0) OKC_CASE(32, 4, 1, 2, 8, 0)
  OKC_CASE(32, 4, 1, 2, 16, 0) OKC_CASE(48, 2, 1, 2, 8, 0) OKC_CASE(48, 4, 1, 2, 8, 0) OKC_CASE(36, 2, 1, 2, 4, 0)
  OKC_CASE(36, 2, 1, 2, 8, 0) OKC_CASE(36, 4, 1, 2, 4, 0) OKC_CASE(36, 4, 1, 2, 8, 0) OKC_CASE(36, 4, 1, 2, 8, 2)
  OKC_CASE(36, 2, 1, 2, 16, 0) OKC_CASE(36, 4, 1, 2, 16, 0) OKC_CASE(52, 4, 1, 2, 8, 0) OKC_CASE(52, 2, 1, 2, 8, 0)
  // OKC_CASES_END
#undef OKC_CASE
  return 1;
}
"""

# ---- from rewrite/stream_host.py

STREAM_WS_FLOATS = 16 * 2**20  # cross-CTA split-K partials (the production c12 workspace)

STREAM_SEM_COUNT = 2**16



def repack_bf16_frag(w):
    """BF16 [N, K] -> [S, T/8, 8 k-steps, 32 lanes, 8 values] (= [S, T, 32, 8]): lane l's mma A
    fragment of (strip s, k-step t) as 16 contiguous bytes, so a warp's k-step is one coalesced
    512-byte load and a strip-stage 4 KB."""
    n, k = w.shape
    s_count, t_count = n // 16, k // 16
    assert n % 16 == 0 and k % 128 == 0
    rows = torch.tensor(_FRAG_ROWS, device=w.device)
    cols = torch.tensor(_FRAG_COLS, device=w.device)
    return w.view(s_count, 16, t_count, 16).permute(0, 2, 1, 3)[:, :, rows, cols].contiguous()



def stream_rb_scale(base):
    """decode_c12's constants for a repack_c12 base: rb = B in every byte (B the multiple of 8 in
    [8, 112] nearest base) and the exact FP32 factor 2^(2 (base - B)) that undoes the shift."""
    assert 1 <= base <= 120, base
    b = min(112, max(8, (base + 4) // 8 * 8))
    return b * 0x01010101, 2.0 ** (2 * (base - b))



def _stream(x, wq, n, state, cfg, packed=None):
    """x [m, K] BF16 (m <= 32) @ W[:n].T with W as repack_c12 (fmt 1, packed = its dict, wq its
    "blk") or repack_bf16_frag (fmt 0) laid it out."""
    m, k = x.shape
    fmt, d, warps, mb, ws, split, cl = cfg
    nt = 1 if m <= 8 else 2 if m <= 16 else 4
    sets = n // 16
    assert m <= 32 and sets % ws == 0
    assert sets * split * nt * 4 * 32 <= STREAM_WS_FLOATS and sets <= STREAM_SEM_COUNT
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if fmt % 8 in (1, 3, 4):  # (fmt 2: the 12-bit blocks undecoded, for timing only; + 8 R: x ring)
        ek, ev, slots = packed["exc_key"].data_ptr(), packed["exc_val"].data_ptr(), packed["slots"]
        rb, scale = stream_rb_scale(packed["base"])
    else:
        ek = ev = slots = rb = 0
        scale = 1.0
    rc = _c12_ext().stream_gemm(
        x.data_ptr(), wq.data_ptr(), ek, ev, slots, out.data_ptr(), state["c12_ws"].data_ptr(),
        state["c12_sem"].data_ptr(), torch.cuda.current_stream().cuda_stream, m, k, n, fmt, nt, 1, d, warps, mb,
        ws, split, rb, scale, cl)
    assert rc == 0, f"stream_gemm rc={rc} m={m} cfg={cfg}"
    return out



def _stream_cfg(layer, m, n):
    if m > 32:
        return None
    key = "unpooler_slice" if layer == "unpooler" and n < 8192 else layer
    return STREAM_CFG.get((key, 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32))



def _stream_project(x, n, state, cfg, layer):
    """x @ W[:n].T for W = state[layer] by stream_c12 in cfg's format (packed by stream_prepare)."""
    if cfg[0] % 8 in (1, 3, 4):
        packed = state[("c12_" if cfg[0] % 8 == 1 else "c12n_") + layer]
        return _stream(x, packed["blk"], n, state, cfg, packed)
    return _stream(x, state["sbf_" + layer], n, state, cfg)



def stream_prepare(state):
    """The packed weights STREAM_CFG needs (12-bit and/or BF16 fragments), the workspace, and one
    call of every config (outside any graph capture)."""
    dev = state["router_hi"].device
    for (key, b), cfg in STREAM_CFG.items():
        layer = "unpooler" if key == "unpooler_slice" else key
        if cfg[0] % 8 in (1, 3, 4) and "c12_" + layer not in state:
            state["c12_" + layer] = repack_c12(state[layer])
        if cfg[0] % 8 in (3, 4) and "c12n_" + layer not in state:
            state["c12n_" + layer] = repack_c12n(state["c12_" + layer])
        if cfg[0] % 8 == 0 and "sbf_" + layer not in state:
            state["sbf_" + layer] = repack_bf16_frag(state[layer])
    if "c12_ws" not in state:
        state["c12_ws"] = torch.empty(STREAM_WS_FLOATS, dtype=torch.float32, device=dev)
        state["c12_sem"] = torch.zeros(STREAM_SEM_COUNT, dtype=torch.int32, device=dev)
    for (key, b), cfg in STREAM_CFG.items():
        layer = "unpooler" if key == "unpooler_slice" else key
        n_full, k = state[layer].shape
        n = 1024 if key == "unpooler_slice" else n_full
        _stream_project(torch.zeros((b, k), dtype=torch.bfloat16, device=dev), n, state, cfg, layer)



# Old nibble offset of v0..v7 in a c12 Q word (c12_layout._NIBBLE_POS), and the new order: byte k
# holds x(A_k) at bits 0-2 and s(A_k) at bit 7, x(B_k) at bits 4-6, and s(B_{k-1}) at bit 3, with
# A = (v0, v1, v4, v5) and B = (v2, v3, v6, v7). Then (q & 0x87878787) | rb gives A's high bytes and
# (rotr(q, 4) & 0x87878787) | rb B's: 3 instructions for 8 high bytes (stream_c12.cu decode_c12n).
_C12N_A, _C12N_B = (0, 1, 4, 5), (2, 3, 6, 7)



def repack_c12n(packed):
    """repack_c12's dict with each Q word's bits permuted into the "n" order (same planes, base and
    exceptions; lossless: a bit permutation)."""
    blk = packed["blk"]  # uint8 [S/4, T/8, 4, 6, 32, 16]
    q = blk[:, :, :, 4:].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    old = [12, 28, 8, 24, 4, 20, 0, 16]
    xs = [(q >> p) & 7 for p in old]
    ss = [(q >> (p + 3)) & 1 for p in old]
    new = torch.zeros_like(q)
    for k in range(4):
        a, b = _C12N_A[k], _C12N_B[k]
        new |= xs[a] << (8 * k) | ss[a] << (8 * k + 7) | xs[b] << (8 * k + 4) | ss[b] << (8 * ((k + 1) % 4) + 3)
    new = (new - (new >> 31 << 32)).to(torch.int32)
    out = dict(packed)
    nb = blk.clone()
    nb[:, :, :, 4:] = new.view(torch.uint8).view(nb[:, :, :, 4:].shape)
    out["blk"] = nb
    return out



def stream_source(src, cfgs):
    """stream_c12.cu with its instantiations cut to those cfgs ({(key, m bucket): cfg}) need, for
    a shorter build: (fmt, nt, 1, D, warps, mb) per cfg, nt from the m bucket."""
    import re
    need = sorted({(c[0], 1 if b <= 8 else 2 if b <= 16 else 4, 1, c[1], c[2], c[3]) for (k, b), c in cfgs.items()})
    cases = "\n".join("  OKC_CASE(%d, %d, %d, %d, %d, %d)" % t for t in need)
    return re.sub(r"  // OKC_CASES_BEGIN.*?  // OKC_CASES_END", "  // OKC_CASES_BEGIN\n" + cases + "\n  // OKC_CASES_END",
                  src, flags=re.S)


# (weight, m bucket) -> stream_c12 cfg (fmt, D, warps, mb, ws, split, cl): fmt 3 = 12-bit c12n,
# 0 = BF16 fragments; D register-ring stages; warps a CTA (ws strip slots x warps / ws K slices);
# split CTAs along K, reduced through the workspace (cl 0) or a cluster push (cl 2). m buckets:
# 1, <= 8. From judge checks e1618acc, 2d4e2eed and 984933e7 (rewrite/NOTES_stream.md).
STREAM_CFG = {
    ("pooler", 1): (3, 2, 8, 0, 1, 1, 0),
    ("qkv_gate", 1): (67, 3, 4, 0, 4, 8, 2),  # fmt 3 + 64: exception pass before the main loop (s1, a945a0bd)
    ("unpooler_slice", 1): (0, 3, 8, 0, 1, 2, 2),
    ("pooler", 8): (3, 3, 8, 0, 8, 8, 0),
    ("qkv_gate", 8): (67, 3, 4, 0, 4, 8, 2),  # fmt 3 + 64: exception pass before the main loop (s1, a945a0bd)
    ("unpooler_slice", 8): (0, 2, 8, 0, 4, 8, 2),
    ("pooler", 16): (35, 2, 8, 0, 8, 8, 0),  # c12n through the x ring (fmt 3 + 8 * 4 slots); round-2 checks
}

C12_WS_FLOATS = 16 * 2**20  # cross-CTA split-K partials
C12_SEM_COUNT = 2**16       # one counter per strip group
C12_LAYERS = ("qkv_gate", "pooler")  # the ones _SKINNY_CFG sends to the 12-bit kernel
_C12_EXT = []


def _c12_ext():
    """skinny_c12.cu and stream_c12.cu in one build (its instantiations cut to STREAM_CFG)."""
    if not _C12_EXT:
        import re
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        # The declarations are the definitions' own signatures (a stale copy loads as an undefined symbol).
        decl = "\n".join(re.search(r"int64_t %s\([^)]*\)" % f, src).group(0) + ";"
                          for f, src in (("skinny12_gemm", _SKINNY_C12_CU), ("stream_gemm", _STREAM_CU)))
        _C12_EXT.append(load_inline(name="okc_stream_c12_v1", cpp_sources=decl,
                                    cuda_sources=_SKINNY_C12_CU + "\n" + stream_source(_STREAM_CU, STREAM_CFG),
                                    functions=["skinny12_gemm", "stream_gemm"], extra_cuda_cflags=["-O3", "-std=c++20"]))
    return _C12_EXT[0]


def _skinny12(x, packed, n, state, cfg, mode=0):
    """x [m, K] BF16 (m <= 32) @ W[:n].T with W packed by repack_c12. cfg: (pipeline stages, strips
    per warp, split-K)."""
    m, k = x.shape
    stages, spw, split = cfg
    nt = 1 if m <= 8 else 2 if m <= 16 else 4
    nv = spw * nt * 4
    groups = n // (64 * spw)
    assert m <= 32 and n % (64 * spw) == 0 and k % (128 * split) == 0
    assert split == 1 or (groups * 4 * split * nv * 32 <= C12_WS_FLOATS and groups * 4 <= C12_SEM_COUNT)
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _c12_ext().skinny12_gemm(
        x.data_ptr(), packed["blk"].data_ptr(), packed["exc_key"].data_ptr(), packed["exc_val"].data_ptr(),
        packed["slots"], out.data_ptr(), state["c12_ws"].data_ptr(),
        state["c12_sem"].data_ptr(), torch.cuda.current_stream().cuda_stream, m, k, n, nt, stages, spw, split,
        packed["base"], mode)
    assert rc == 0, f"no skinny_c12 instantiation for nt={nt} {cfg}"
    return out


# ---------------------------------------------------------------- router in one launch (CUDA, H200)

# ---- from rewrite/router.cu
_ROUTER_CU = r"""// Router layer on H200 in one launch: out[m, 256] (FP32) = x[m, 8192] (BF16) @ W.T, W FP32 [256, 8192]
// run as a BF16 hi + lo pair with FP32 accumulation (as the rules allow).
//
// Weights: repacked in prepare (router_pack in router_host.py) into mma.m16n8k16 A-fragment order,
// [strip (16 rows)][k-step (16 columns)][plane (hi, lo)][lane][8 BF16]: one 1 KB block per (strip,
// k-step), so any K range of a strip is one contiguous run, and a lane's fragment is one LDS.128.
//
// CTA = (R = WM*16*MT weight rows) x (T = WN*8*NT tokens) x (KS = WK*KW*16 columns of K); grid
// (S = 8192/KS K slices, 256/R row tiles, ceil(m/T) token tiles). WM*WN*WK compute warps, each
// (16*MT rows) x (8*NT tokens) x (KW k-steps), and one control warp. Everything the CTA reads comes
// in at once with 1D bulk copies (TMA) at kernel start: the weights in NCH chunks per K group (one
// mbarrier each, so compute follows arrival), x either with those chunks or (XSEP) as one copy per
// token row on its own mbarrier. Tokens past m are never loaded: their columns of the MMA come out
// as garbage and are never stored (a B column only feeds its own output column).
//
// Split-K reduction, in the same launch (no zero-filled output, no second kernel):
//   MODE 0: the S K-slice CTAs of a tile form a thread-block cluster. Each CTA sums its warps'
//           partials in shared memory, then pushes slice q of its tile to CTA q of the cluster
//           (st.async into its shared memory, completing on its mbarrier); CTA q sums the S slices
//           and stores them. No global round trip.
//   MODE 1: any S. The control warp zeroes this CTA's share of out at kernel start, then joins a
//           grid-wide sense-reversing barrier (sync[0] arrivals, sync[1] generation) while the
//           copies are in flight; the compute warps add their partials with FP32 reductions
//           (red.global.add) once it has passed.
// Every wait is bounded (~1 s): a broken config sets sync[2] and returns garbage instead of hanging.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#define DEV __device__ __forceinline__

namespace {

constexpr int kN = 256, kK = 8192, kKSteps = kK / 16;

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;\n" ::: "memory");
}
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
template <bool CLUSTER>
DEV bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  if (CLUSTER) {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } else {
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
  return ok != 0;
}
// Waits for the phase of this parity; after ~1 s flags err and gives up.
template <bool CLUSTER = false>
DEV void mbar_wait(uint32_t bar, uint32_t parity, int* err) {
  if (mbar_try_wait<CLUSTER>(bar, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try_wait<CLUSTER>(bar, parity)) {
    if (clock64() - t0 > (1ll << 31)) {
      atomicOr(err, 1);
      return;
    }
  }
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

DEV void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
// One arrival on bar once all of this thread's earlier cp.async copies have landed (counted in
// the barrier's init count: .noinc).
DEV void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}

DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
// Relaxed arrive: enough when the only thing to publish is mbarrier inits, which
// fence.mbarrier_init.release.cluster already released (CUTLASS's fence_barrier_init +
// cluster_arrive_relaxed); avoids a MEMBAR.GPU in every thread.
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEV void red_add_v4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
               ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEV void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV float2 lds64f(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}
DEV float4 lds128f(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEV void ldsm_x4(uint32_t a, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEV float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// Sum of v over each aligned group of L lanes (L a power of two <= 32), in every lane of the group.
template <int L>
DEV float4 group_sum4(float4 v) {
#pragma unroll
  for (int o = L / 2; o > 0; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
    v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
    v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
  }
  return v;
}

// FP32 pair -> BF16x2 hi and the BF16x2 of what hi misses.
DEV void split2(float2 f, uint32_t& hi, uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(f.x, f.y);
  const __nv_bfloat162 l = __floats2bfloat162_rn(f.x - __low2float(h), f.y - __high2float(h));
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = *reinterpret_cast<const uint32_t*>(&l);
}

template <int MT_, int NT_, int WM_, int WN_, int WK_, int KW_, int NCH_, int MODE_, bool XF32_, bool XSEP_>
struct Cfg {
  static constexpr int MT = MT_, NT = NT_, WM = WM_, WN = WN_, WK = WK_, KW = KW_, NCH = NCH_, MODE = MODE_;
  static constexpr bool XF32 = XF32_, XSEP = XSEP_;
  static constexpr int R = WM * 16 * MT, T = WN * 8 * NT, KSTEP = WK * KW, KS = KSTEP * 16;
  static constexpr int S = kK / KS;
  static constexpr int W = WM * WN * WK, THREADS = 32 * (W + 1);
  static constexpr int XB = XF32 ? 4 : 2;
  static constexpr int XP = KS * XB + (XF32 ? 32 : 16);  // x row pitch in bytes: conflict-free fragment reads
  static constexpr int CK = KW / NCH;                     // k-steps per chunk
  static constexpr int W_BYTES = R * KS * 4;
  static constexpr int X_BYTES = T * XP;
  static constexpr int RP = R + 4;                        // staging row pitch in floats
  static constexpr bool STAGE = MODE == 0 || WK > 1;
  static constexpr int ST_BYTES = STAGE ? WK * T * RP * 4 : 0;
  static constexpr int P = R * T;
  static constexpr int RECV_BYTES = MODE == 0 ? P * 4 : 0;
  static constexpr int NLB = WK * NCH;                    // load barriers; then x barrier, recv barrier
  static constexpr int NBAR = NLB + 2;
  static constexpr int NSPLIT = MT * NT >= 4 ? 1 : 4 / (MT * NT);  // accumulator sets
  static constexpr int SMEM = W_BYTES + X_BYTES + ST_BYTES + RECV_BYTES + NBAR * 8;
  static_assert(KW % NCH == 0 && kK % KS == 0 && kN % R == 0, "shape");
  static_assert(NT == 1 ? CK % 2 == 0 : NT % 2 == 0 || XF32, "ldmatrix pairs");
  static_assert(MODE == 1 || S <= 16, "cluster size");
  static_assert(MODE == 1 || (P / 4) % S == 0, "cluster slices");
  static_assert(SMEM <= 232448, "smem");
};

template <class C>
__global__ void __launch_bounds__(C::THREADS, 1)
router_kernel(const char* __restrict__ x, long long x_stride, const char* __restrict__ wpk, float* __restrict__ out,
              int m, int* __restrict__ sync) {
  constexpr int MT = C::MT, NT = C::NT, WM = C::WM, WN = C::WN, WK = C::WK, KW = C::KW, NCH = C::NCH;
  constexpr int R = C::R, T = C::T, KSTEP = C::KSTEP, XP = C::XP, CK = C::CK, RP = C::RP, XB = C::XB;
  constexpr int NSPLIT = C::NSPLIT;
  extern __shared__ __align__(128) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ks = blockIdx.x, n0 = blockIdx.y * R, tok0 = blockIdx.z * T;
  const int nrows = min(m - tok0, T);
  const int kstep0 = ks * KSTEP;
  const uint32_t sw = smem_u32(smem), sx = sw + C::W_BYTES, sst = sx + C::X_BYTES, srecv = sst + C::ST_BYTES;
  const uint32_t sbar = srecv + C::RECV_BYTES, xbar = sbar + 8 * C::NLB, rbar = xbar + 8;
  int* err = sync + 2;

  // Load barrier (wk, c): the weight chunk's bulk copies (tx bytes, one arrival from thread 0) and,
  // unless XSEP, that chunk's x copies (cp.async: one .noinc arrival from every thread). The x
  // barrier (XSEP): every thread's x copies. Receive barrier (MODE 0): the cluster's pushes.
  if (tid == 0) {
    for (int b = 0; b < C::NLB; b++) mbar_init(sbar + 8 * b, C::XSEP ? 1 : C::THREADS + 1);
    mbar_init(xbar, C::THREADS);
    mbar_init(rbar, 1);
    mbar_init_fence();
    for (int b = 0; b < C::NLB; b++) mbar_expect_tx(sbar + 8 * b, (R / 16) * CK * 1024);
    if (C::MODE == 0) mbar_expect_tx(rbar, C::P * 4);
  }
  __syncthreads();
  if (C::MODE == 0) cluster_arrive();

  if (warp == C::W) {
    // the weights first (the long pole): R/16 contiguous runs of CK KB per chunk
    constexpr int NWC = C::NLB * (R / 16);
    for (int i = lane; i < NWC; i += 32) {
      const int bc = i / (R / 16), j = i % (R / 16);
      const int kst = (bc % WK) * KW + (bc / WK) * CK;  // chunk-major: (c, wk) = (bc / WK, bc % WK)
      const char* src = wpk + (static_cast<size_t>(n0 / 16 + j) * kKSteps + kstep0 + kst) * 1024;
      bulk_g2s(sw + (j * KSTEP + kst) * 1024, src, CK * 1024, sbar + 8 * ((bc % WK) * NCH + bc / WK));
    }
  }
  // x: 16-byte cp.async by every thread, chunk-major so the first chunks land first.
  {
    const char* xrow = x + static_cast<size_t>(tok0) * x_stride + static_cast<size_t>(kstep0) * 16 * XB;
    if (C::XSEP) {
      constexpr int SEG = C::KS * XB / 16;  // 16-byte pieces per row
      for (int i = tid; i < nrows * SEG; i += C::THREADS) {
        const int r = i / SEG, sg = i % SEG;
        cp_async16(sx + r * XP + sg * 16, xrow + static_cast<size_t>(r) * x_stride + sg * 16);
      }
      cp_async_arrive_noinc(xbar);
    } else {
      constexpr int SEG = CK * 16 * XB / 16;
#pragma unroll 1
      for (int bc = 0; bc < C::NLB; bc++) {
        const int c = bc / WK, wk = bc % WK, kst = wk * KW + c * CK;
        for (int i = tid; i < nrows * SEG; i += C::THREADS) {
          const int r = i / SEG, sg = i % SEG;
          cp_async16(sx + r * XP + kst * 16 * XB + sg * 16,
                     xrow + static_cast<size_t>(r) * x_stride + kst * 16 * XB + sg * 16);
        }
        cp_async_arrive_noinc(sbar + 8 * (wk * NCH + c));
      }
    }
  }

  if (warp == C::W) {
    if (C::MODE == 1) {
      // Zero this CTA's share of out, then the grid barrier (sense-reversing: the generation is
      // read before arriving; the last arrival resets the count and bumps the generation).
      int g0 = 0;
      if (lane == 0) g0 = ld_acquire(sync + 1);
      const int ncta = gridDim.x * gridDim.y * gridDim.z;
      const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      const int total4 = m * (kN / 4), per = (total4 + ncta - 1) / ncta;
      const int lo4 = cta * per, hi4 = min(total4, lo4 + per);
      for (int i = lo4 + lane; i < hi4; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        const int old = atomicAdd(sync, 1);
        if (old == ncta - 1) {
          atomicExch(sync, 0);
          __threadfence();
          st_release(sync + 1, g0 + 1);
        }
        if (ld_acquire(sync + 1) == g0) {
          const long long t0 = clock64();
          while (ld_acquire(sync + 1) == g0) {
            if (clock64() - t0 > (1ll << 31)) {
              atomicOr(err, 2);
              break;
            }
          }
        }
      }
      __syncwarp();
      bar_arrive(1, C::THREADS);
    } else {
      __syncthreads();
      cluster_wait();
    }
    return;
  }

  // ---- compute warps
  const int wm = warp % WM, wn = (warp / WM) % WN, wk = warp / (WM * WN);
  float acc[NSPLIT][MT][NT][4];
#pragma unroll
  for (int s = 0; s < NSPLIT; s++)
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
      for (int b = 0; b < NT; b++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[s][a][b][e] = 0.f;

  const uint32_t a_base = sw + ((wm * MT) * KSTEP + wk * KW) * 1024 + lane * 16;
  // B: ldmatrix row addresses (BF16 x) or the lane's pair addresses (FP32 x).
  uint32_t b_base;
  if (C::XF32) {
    b_base = sx + (wn * 8 * NT + (lane >> 2)) * XP + (wk * KW * 16 + (lane & 3) * 2) * 4;
  } else if (NT == 1) {
    b_base = sx + (wn * 8 + (lane & 7)) * XP + (wk * KW * 16 + (lane >> 3) * 8) * 2;
  } else {
    b_base = sx + (wn * 8 * NT + (lane >> 4) * 8 + (lane & 7)) * XP + (wk * KW * 16 + ((lane >> 3) & 1) * 8) * 2;
  }
  if (C::XSEP) mbar_wait(xbar, 0, err);
  uint32_t rpair[4];

#pragma unroll
  for (int c = 0; c < NCH; c++) {
    mbar_wait(sbar + 8 * (wk * NCH + c), 0, err);
#pragma unroll
    for (int kc = 0; kc < CK; kc++) {
      const int kk = c * CK + kc;
      uint32_t bh[NT][2], bl[NT][2];
      if (C::XF32) {
#pragma unroll
        for (int j = 0; j < NT; j++) {
          const uint32_t ad = b_base + j * 8 * XP + kk * 64;
          split2(lds64f(ad), bh[j][0], bl[j][0]);
          split2(lds64f(ad + 32), bh[j][1], bl[j][1]);
        }
      } else if (NT == 1) {
        // one x4 covers k-steps kk and kk + 1 (CK is even, so a pair never straddles chunks)
        if ((kk & 1) == 0) ldsm_x4(b_base + kk * 32, rpair);
        bh[0][0] = (kk & 1) ? rpair[2] : rpair[0];
        bh[0][1] = (kk & 1) ? rpair[3] : rpair[1];
      } else {
#pragma unroll
        for (int j = 0; j < NT / 2; j++) {
          uint32_t r[4];
          ldsm_x4(b_base + j * 16 * XP + kk * 32, r);
          bh[2 * j][0] = r[0];
          bh[2 * j][1] = r[1];
          bh[2 * j + 1][0] = r[2];
          bh[2 * j + 1][1] = r[3];
        }
      }
      // independent accumulator sets when the warp tile is small, so the MMAs don't form one chain
      constexpr int s0 = 0;
      const int sh = (2 * kk) % NSPLIT, sl = (2 * kk + 1) % NSPLIT;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const uint4 ah = lds128(a_base + (mt * KSTEP + kk) * 1024);
        const uint4 al = lds128(a_base + (mt * KSTEP + kk) * 1024 + 512);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          mma16816(acc[sh][mt][j], ah, bh[j][0], bh[j][1]);
          mma16816(acc[sl][mt][j], al, bh[j][0], bh[j][1]);
          if (C::XF32) mma16816(acc[sl][mt][j], ah, bl[j][0], bl[j][1]);
        }
      }
      (void)s0;
    }
  }
#pragma unroll
  for (int s = 1; s < NSPLIT; s++)
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
      for (int b = 0; b < NT; b++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[0][a][b][e] += acc[s][a][b][e];

  // ---- epilogue. C fragment: rows lane/4 (+8), tokens 2*(lane%4) (+1).
  const int tl = (lane & 3) * 2, rl = lane >> 2;
  if (C::MODE == 1 && !C::STAGE) {
    bar_sync(1, C::THREADS);  // the control warp has seen the zeroed output
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int t = wn * 8 * NT + j * 8 + tl + (e & 1);
        if (t >= nrows) continue;
        float* o = out + static_cast<size_t>(tok0 + t) * kN + n0 + wm * 16 * MT + rl + (e >> 1) * 8;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) atomicAdd(o + mt * 16, acc[0][mt][j][e]);
      }
    return;
  }
  {
    float* st = reinterpret_cast<float*>(smem + C::W_BYTES + C::X_BYTES) + wk * T * RP;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
      for (int j = 0; j < NT; j++)
#pragma unroll
        for (int e = 0; e < 4; e++)
          st[(wn * 8 * NT + j * 8 + tl + (e & 1)) * RP + wm * 16 * MT + mt * 16 + rl + (e >> 1) * 8] = acc[0][mt][j][e];
  }
  constexpr int NC = 32 * C::W;  // compute threads
  if (C::MODE == 1) {
    bar_sync(1, C::THREADS);  // staging complete, and the control warp has seen the zeroed output
    for (int f = tid; f < C::P / 4; f += NC) {
      const int t = f / (R / 4), r4 = f % (R / 4);
      if (t >= nrows) continue;
      float4 v = lds128f(sst + (t * RP + r4 * 4) * 4);
#pragma unroll
      for (int w = 1; w < WK; w++) v = add4(v, lds128f(sst + ((w * T + t) * RP + r4 * 4) * 4));
      red_add_v4(out + static_cast<size_t>(tok0 + t) * kN + n0 + r4 * 4, v);
    }
    return;
  }
  // MODE 0: push slice q of the tile to cluster CTA q, then sum the S slices sent here.
  __syncthreads();
  cluster_wait();
  constexpr int S = C::S, G = C::P / 4 / S;
  const uint32_t me = cluster_rank();
  for (int f = tid; f < C::P / 4; f += NC) {
    const int t = f / (R / 4), r4 = f % (R / 4);
    float4 v = lds128f(sst + (t * RP + r4 * 4) * 4);
#pragma unroll
    for (int w = 1; w < WK; w++) v = add4(v, lds128f(sst + ((w * T + t) * RP + r4 * 4) * 4));
    const uint32_t q = static_cast<uint32_t>(f / G);
    st_async_v4(mapa(srecv + (me * G + f % G) * 16, q), v, mapa(rbar, q));
  }
  mbar_wait<true>(rbar, 0, err);
  // The S partials of each output float4 are summed by a group of lanes (one load each, then a
  // shuffle tree), not serially by one thread.
  {
    constexpr int L = S < 32 ? S : 32, PL = S / L, OPW = 32 / L;
    const int wid = tid >> 5, ln = tid & 31;
    for (int base = wid * OPW; base < G; base += C::W * OPW) {  // warp-uniform
      const int g = base + ln / L, sub = ln % L;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (g < G) {
#pragma unroll
        for (int p = 0; p < PL; p++) v = add4(v, lds128f(srecv + ((sub * PL + p) * G + g) * 16));
      }
      v = group_sum4<L>(v);
      const int f = me * G + g, t = f / (R / 4), r4 = f % (R / 4);
      if (g < G && sub == 0 && t < nrows)
        *reinterpret_cast<float4*>(out + static_cast<size_t>(tok0 + t) * kN + n0 + r4 * 4) = v;
    }
  }
}

template <class C>
int launch(const void* x, long long x_stride, const void* wpk, float* out, int m, int* sync, cudaStream_t st,
           bool query) {
  auto kern = router_kernel<C>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (C::MODE == 0 && C::S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C::S, kN / C::R, (m + C::T - 1) / C::T);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  if (C::MODE == 0) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = C::S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  if (C::MODE == 1) {
    // The grid barrier needs every CTA resident at once: refuse grids that don't fit.
    static int fit = -1;
    if (fit < 0) {
      int per_sm = 0, sms = 0, dev = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, C::THREADS, C::SMEM);
      cudaGetLastError();
      fit = per_sm * sms;
    }
    if (!query && static_cast<int>(cfg.gridDim.x * cfg.gridDim.y * cfg.gridDim.z) > fit) return 2;
  }
  if (query) {  // co-resident clusters (MODE 0) or CTAs per SM (MODE 1)
    int n = -1;
    cudaError_t e = C::MODE == 0 ? cudaOccupancyMaxActiveClusters(&n, kern, &cfg)
                                 : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, C::THREADS, C::SMEM);
    cudaGetLastError();
    return e == cudaSuccess ? n : -1000 - static_cast<int>(e);
  }
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, static_cast<const char*>(x), x_stride,
                                           static_cast<const char*>(wpk), out, m, sync);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return 100 + static_cast<int>(e);
  }
  return 0;
}

// ---------------------------------------------------------------- v2: lean cluster kernel (m <= 32)
//
// Same weight pack and MMA loop as router_kernel, with every per-thread arrival and block barrier
// taken out of the data path: thread 0 initializes the mbarriers and immediately issues the weight
// bulk copies (chunk-major); x arrives as one bulk copy per token row (lane 0 of warp r % W), on
// one tx-only mbarrier. Warp wk owns k-steps [wk*KW, (wk+1)*KW) of the CTA's slice. Each warp
// pushes its accumulators straight from registers (st.async.v4) to the cluster CTA that owns that
// part of the tile; CTA q sums S*W partials and stores. No __syncthreads after the prologue.
// ABL (ablation, wrong results): no cluster, each CTA stores its own partial -> the cost of the
// cluster reduction. DIAG: thread 0 records %smid in sync[16 + cta].
template <int MT_, int NT_, int WK_, int KW_, int NCH_, bool XF32_, int ABL_, bool DIAG_>
struct Cfg2 {
  static constexpr int MT = MT_, NT = NT_, WK = WK_, KW = KW_, NCH = NCH_;
  static constexpr bool XF32 = XF32_, DIAG = DIAG_;
  static constexpr int ABL = ABL_;  // 0, 1 (no cluster, no reduction), 2 (cluster, no reduction)
  static constexpr bool CLUSTER = ABL != 1;
  static constexpr int R = 16 * MT, T = 8 * NT, KSTEP = WK * KW, KS = KSTEP * 16, S = kK / KS;
  static constexpr int W = WK, THREADS = 32 * W;
  static constexpr int XB = XF32 ? 4 : 2;
  static constexpr int XP = KS * XB + (XF32 ? 32 : 16);
  static constexpr int CK = KW / NCH;
  static constexpr int W_BYTES = R * KS * 4, X_BYTES = T * XP, P = R * T;
  static constexpr int G = P / 4 / S;  // float4s of a warp's partial owned by each cluster CTA
  static constexpr int RECV_BYTES = ABL ? 0 : W * P * 4;
  static_assert((S & (S - 1)) == 0 && (W & (W - 1)) == 0, "powers of two (shuffle groups)");
  static constexpr int NLB = WK * NCH, NBAR = NLB + 2;
  static constexpr int NSPLIT = MT * NT >= 4 ? 1 : 4 / (MT * NT);
  static constexpr int SMEM = W_BYTES + X_BYTES + RECV_BYTES + NBAR * 8;
  static_assert(KW % NCH == 0 && kK % KS == 0, "shape");
  static_assert(NT == 1 ? CK % 2 == 0 : NT % 2 == 0 || XF32, "ldmatrix pairs");
  static_assert(ABL == 1 || S <= 16, "cluster size");
  static_assert((P / 4) % S == 0 && G >= 1, "cluster slices");
  static_assert(SMEM <= 232448, "smem");
};

template <class C>
__global__ void __launch_bounds__(C::THREADS, 1)
router_v2_kernel(const char* __restrict__ x, long long x_stride, const char* __restrict__ wpk, float* __restrict__ out,
                 int m, int* __restrict__ sync) {
  constexpr int MT = C::MT, NT = C::NT, WK = C::WK, KW = C::KW, NCH = C::NCH, R = C::R, T = C::T;
  constexpr int KSTEP = C::KSTEP, XP = C::XP, CK = C::CK, XB = C::XB, NSPLIT = C::NSPLIT, G = C::G, W = C::W;
  extern __shared__ __align__(128) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, wk = tid >> 5;
  const int n0 = blockIdx.y * R, tok0 = blockIdx.z * T;
  const int nrows = min(m - tok0, T);
  const int kstep0 = blockIdx.x * KSTEP;
  const uint32_t sw = smem_u32(smem), sx = sw + C::W_BYTES, srecv = sx + C::X_BYTES;
  const uint32_t sbar = srecv + C::RECV_BYTES, xbar = sbar + 8 * C::NLB, rbar = xbar + 8;
  int* err = sync + 2;

  if (tid == 0) {
    if (C::DIAG) {
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;\n" : "=r"(smid));
      sync[16 + (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = static_cast<int>(smid);
    }
    for (int b = 0; b < C::NBAR; b++) mbar_init(sbar + 8 * b, 1);
    mbar_init_fence();
    for (int b = 0; b < C::NLB; b++) mbar_expect_tx(sbar + 8 * b, (R / 16) * CK * 1024);
    mbar_expect_tx(xbar, static_cast<uint32_t>(nrows * C::KS * XB));
    if (C::ABL == 0) mbar_expect_tx(rbar, C::RECV_BYTES);
#pragma unroll
    for (int c = 0; c < NCH; c++)
#pragma unroll
      for (int w = 0; w < WK; w++)
#pragma unroll
        for (int j = 0; j < R / 16; j++) {
          const int kst = w * KW + c * CK;
          bulk_g2s(sw + (j * KSTEP + kst) * 1024, wpk + (static_cast<size_t>(n0 / 16 + j) * kKSteps + kstep0 + kst) * 1024,
                   CK * 1024, sbar + 8 * (w * NCH + c));
        }
  }
  __syncthreads();
  if (C::CLUSTER) cluster_arrive_relaxed();
  if (lane == 0)
    for (int r = wk; r < nrows; r += W)
      bulk_g2s(sx + r * XP, x + static_cast<size_t>(tok0 + r) * x_stride + static_cast<size_t>(kstep0) * 16 * XB,
               C::KS * XB, xbar);

  float acc[NSPLIT][MT][NT][4];
#pragma unroll
  for (int s = 0; s < NSPLIT; s++)
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
      for (int b = 0; b < NT; b++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[s][a][b][e] = 0.f;
  const uint32_t a_base = sw + (wk * KW) * 1024 + lane * 16;
  uint32_t b_base;
  if (C::XF32) {
    b_base = sx + (lane >> 2) * XP + (wk * KW * 16 + (lane & 3) * 2) * 4;
  } else if (NT == 1) {
    b_base = sx + (lane & 7) * XP + (wk * KW * 16 + (lane >> 3) * 8) * 2;
  } else {
    b_base = sx + ((lane >> 4) * 8 + (lane & 7)) * XP + (wk * KW * 16 + ((lane >> 3) & 1) * 8) * 2;
  }
  mbar_wait(xbar, 0, err);
  uint32_t rpair[4];
#pragma unroll
  for (int c = 0; c < NCH; c++) {
    mbar_wait(sbar + 8 * (wk * NCH + c), 0, err);
#pragma unroll
    for (int kc = 0; kc < CK; kc++) {
      const int kk = c * CK + kc;
      uint32_t bh[NT][2], bl[NT][2];
      if (C::XF32) {
#pragma unroll
        for (int j = 0; j < NT; j++) {
          const uint32_t ad = b_base + j * 8 * XP + kk * 64;
          split2(lds64f(ad), bh[j][0], bl[j][0]);
          split2(lds64f(ad + 32), bh[j][1], bl[j][1]);
        }
      } else if (NT == 1) {
        if ((kk & 1) == 0) ldsm_x4(b_base + kk * 32, rpair);
        bh[0][0] = (kk & 1) ? rpair[2] : rpair[0];
        bh[0][1] = (kk & 1) ? rpair[3] : rpair[1];
      } else {
#pragma unroll
        for (int j = 0; j < NT / 2; j++) {
          uint32_t r[4];
          ldsm_x4(b_base + j * 16 * XP + kk * 32, r);
          bh[2 * j][0] = r[0];
          bh[2 * j][1] = r[1];
          bh[2 * j + 1][0] = r[2];
          bh[2 * j + 1][1] = r[3];
        }
      }
      const int sh = (2 * kk) % NSPLIT, sl = (2 * kk + 1) % NSPLIT;
#pragma unroll
      for (int mt = 0; mt < MT; mt++) {
        const uint4 ah = lds128(a_base + (mt * KSTEP + kk) * 1024);
        const uint4 al = lds128(a_base + (mt * KSTEP + kk) * 1024 + 512);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          mma16816(acc[sh][mt][j], ah, bh[j][0], bh[j][1]);
          mma16816(acc[sl][mt][j], al, bh[j][0], bh[j][1]);
          if (C::XF32) mma16816(acc[sl][mt][j], ah, bl[j][0], bl[j][1]);
        }
      }
    }
  }
#pragma unroll
  for (int s = 1; s < NSPLIT; s++)
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
      for (int b = 0; b < NT; b++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[0][a][b][e] += acc[s][a][b][e];

  // Fragment float4 g = (mt * NT + j) * 32 + lane holds rows (lane/4, +8) of strip mt, tokens
  // 8j + 2(lane%4) (+1): (x, y) = row lane/4, tokens t, t+1; (z, w) = row + 8.
  auto store4 = [&](int g, float4 v) {
    const int ln = g & 31, jt = (g >> 5) % NT, mt = (g >> 5) / NT;
    const int r = n0 + mt * 16 + (ln >> 2), t = jt * 8 + (ln & 3) * 2;
    if (t < nrows) {
      out[static_cast<size_t>(tok0 + t) * kN + r] = v.x;
      out[static_cast<size_t>(tok0 + t) * kN + r + 8] = v.z;
    }
    if (t + 1 < nrows) {
      out[static_cast<size_t>(tok0 + t + 1) * kN + r] = v.y;
      out[static_cast<size_t>(tok0 + t + 1) * kN + r + 8] = v.w;
    }
  };
  if (C::ABL) {
    if (C::CLUSTER) cluster_wait();
    if (blockIdx.x == 0 && wk == 0) {
#pragma unroll
      for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int j = 0; j < NT; j++)
          store4((mt * NT + j) * 32 + lane, make_float4(acc[0][mt][j][0], acc[0][mt][j][1], acc[0][mt][j][2], acc[0][mt][j][3]));
    }
    return;
  }
  cluster_wait();  // every CTA's receive barrier is initialized
  const uint32_t me = cluster_rank();
#pragma unroll
  for (int mt = 0; mt < MT; mt++)
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const int g = (mt * NT + j) * 32 + lane;
      const uint32_t q = static_cast<uint32_t>(g / G);
      st_async_v4(mapa(srecv + ((me * W + wk) * G + g % G) * 16, q),
                  make_float4(acc[0][mt][j][0], acc[0][mt][j][1], acc[0][mt][j][2], acc[0][mt][j][3]), mapa(rbar, q));
    }
  mbar_wait<true>(rbar, 0, err);
  // S * W partials per output float4, summed by a group of lanes (loads, then a shuffle tree).
  {
    constexpr int NS = C::S * W, L = NS < 32 ? NS : 32, PL = NS / L, OPW = 32 / L;
    for (int base = wk * OPW; base < G; base += W * OPW) {  // warp-uniform
      const int g = base + lane / L, sub = lane % L;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (g < G) {
#pragma unroll
        for (int p = 0; p < PL; p++) v = add4(v, lds128f(srecv + ((sub * PL + p) * G + g) * 16));
      }
      v = group_sum4<L>(v);
      if (g < G && sub == 0) store4(static_cast<int>(me) * G + g, v);
    }
  }
}

template <class C>
int launch2(const void* x, long long x_stride, const void* wpk, float* out, int m, int* sync, cudaStream_t st,
            bool query) {
  auto kern = router_v2_kernel<C>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (C::CLUSTER && C::S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C::S, kN / C::R, (m + C::T - 1) / C::T);
  cfg.blockDim = dim3(C::THREADS);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  if (C::CLUSTER) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = C::S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  if (query) {
    int n = -1;
    cudaError_t e = C::CLUSTER ? cudaOccupancyMaxActiveClusters(&n, kern, &cfg)
                            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, C::THREADS, C::SMEM);
    cudaGetLastError();
    return e == cudaSuccess ? n : -1000 - static_cast<int>(e);
  }
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, static_cast<const char*>(x), x_stride,
                                           static_cast<const char*>(wpk), out, m, sync);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return 100 + static_cast<int>(e);
  }
  return 0;
}

}  // namespace

// The configs this build carries: X(id, MT, NT, WM, WN, WK, KW, NCH, MODE, XF32, XSEP). router_host.py
// rewrites this line with the ones it wants.
#define ROUTER_CASES(X) X(0, 1, 1, 1, 1, 4, 16, 2, 0, false, false)
// v2 configs: Y(id, MT, NT, WK, KW, NCH, XF32, ABL, DIAG)
#define ROUTER_CASES2(Y) Y(50, 1, 1, 4, 16, 2, false, false, false)

// One router GEMM on `stream` (so a CUDA graph captures it). Returns 0, 1 for an unknown config id,
// or 100 + the CUDA error. With query, returns the occupancy instead of launching.
int64_t router_gemm(int64_t x, int64_t x_stride, int64_t wpk, int64_t out, int64_t m, int64_t sync, int64_t stream,
                    int64_t cfg_id, int64_t query) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
#define OKC_CASE(ID, MT, NT, WM, WN, WK, KW, NCH, MODE, XF32, XSEP)                                        \
  if (cfg_id == ID)                                                                                       \
    return launch<Cfg<MT, NT, WM, WN, WK, KW, NCH, MODE, XF32, XSEP>>(                                    \
        reinterpret_cast<const void*>(x), x_stride, reinterpret_cast<const void*>(wpk),                   \
        reinterpret_cast<float*>(out), static_cast<int>(m), reinterpret_cast<int*>(sync), st, query != 0);
  ROUTER_CASES(OKC_CASE)
#undef OKC_CASE
#define OKC_CASE2(ID, MT, NT, WK, KW, NCH, XF32, ABL, DIAG)                                              \
  if (cfg_id == ID)                                                                                     \
    return launch2<Cfg2<MT, NT, WK, KW, NCH, XF32, ABL, DIAG>>(                                        \
        reinterpret_cast<const void*>(x), x_stride, reinterpret_cast<const void*>(wpk),                 \
        reinterpret_cast<float*>(out), static_cast<int>(m), reinterpret_cast<int*>(sync), st, query != 0);
  ROUTER_CASES2(OKC_CASE2)
#undef OKC_CASE2
  return 1;
}
"""

# ---- from rewrite/router_host.py



# id: (MT, NT, WM, WN, WK, KW, NCH, MODE, XF32, XSEP). CTA = (WM*16*MT rows) x (WN*8*NT tokens) x
# (WK*KW*16 columns of K); MODE 0 reduces split-K in a thread-block cluster (DSMEM), MODE 1 zeroes
# the output in-kernel behind a grid barrier and adds partials with red.global.add.
RT_CFGS = {
    # m <= 32, cluster reduction. R=16 rows x K/8 per CTA (cluster 8, 128 CTAs) ...
    0: (1, 1, 1, 1, 4, 16, 2, 0, False, False),
    1: (1, 2, 1, 1, 4, 16, 2, 0, False, False),
    2: (1, 4, 1, 1, 4, 16, 2, 0, False, False),
    3: (1, 1, 1, 1, 4, 16, 4, 0, False, False),
    4: (1, 4, 1, 1, 4, 16, 4, 0, False, False),
    5: (1, 1, 1, 1, 4, 16, 2, 0, False, True),
    6: (1, 4, 1, 1, 4, 16, 2, 0, False, True),
    7: (1, 1, 1, 1, 8, 8, 2, 0, False, False),   # 8 compute warps
    8: (1, 4, 1, 1, 8, 8, 2, 0, False, False),
    9: (1, 2, 1, 1, 4, 16, 4, 0, False, False),
    # ... R=32 rows x K/16 (cluster 16, 128 CTAs) ...
    10: (2, 1, 1, 1, 4, 8, 2, 0, False, False),
    11: (2, 2, 1, 1, 4, 8, 2, 0, False, False),
    12: (2, 4, 1, 1, 4, 8, 2, 0, False, False),
    13: (2, 4, 1, 1, 8, 4, 2, 0, False, False),  # 8 compute warps
    16: (2, 1, 1, 1, 8, 4, 2, 0, False, False),
    # ... R=16 rows x K/16 (cluster 16, 256 CTAs, 2 per SM)
    14: (1, 1, 1, 1, 4, 8, 2, 0, False, False),
    15: (1, 4, 1, 1, 4, 8, 2, 0, False, False),
    # m <= 32, grid-barrier reduction: R=16 x K/8 (as 0-2) and R=64 x K/32 (the Triton kernel's tiles)
    20: (1, 1, 1, 1, 4, 16, 2, 1, False, False),
    21: (1, 4, 1, 1, 4, 16, 2, 1, False, False),
    22: (4, 1, 1, 1, 4, 4, 1, 1, False, False),
    23: (4, 2, 1, 1, 4, 4, 1, 1, False, False),
    24: (4, 4, 1, 1, 4, 4, 1, 1, False, False),
    # m = 128 / 256, grid-barrier reduction (WK = 1: partials go straight from registers)
    30: (4, 4, 1, 4, 1, 16, 2, 1, False, False),  # 64 rows x 128 tokens x K/32, 4 warps
    31: (2, 4, 2, 4, 1, 16, 2, 1, False, False),  # same tile, 8 warps of 32 x 32
    32: (2, 8, 2, 2, 1, 16, 2, 1, False, False),  # same tile, 4 warps of 32 x 64
    33: (2, 4, 1, 4, 1, 32, 4, 1, False, False),  # 32 rows x 128 tokens x K/16
    34: (4, 4, 1, 8, 1, 16, 2, 1, False, False),  # 64 rows x 256 tokens x K/32, 8 warps
    35: (2, 8, 2, 4, 1, 16, 2, 1, False, False),  # same tile, 8 warps of 32 x 64
    36: (4, 4, 2, 4, 1, 16, 2, 1, False, False),  # 128 rows x 128 tokens x K/32, 8 warps of 64 x 32
    # FP32 activations (the decode layer feeds the router FP32 up to 8 tokens)
    40: (1, 1, 1, 1, 4, 16, 2, 0, True, False),
    41: (1, 1, 1, 1, 4, 16, 2, 1, True, False),
}



# v2 (router_v2_kernel, the lean cluster kernel for m <= 32), id: (MT, NT, WK, KW, NCH, XF32, ABL, DIAG).
# CTA = 16*MT rows x 8*NT tokens x WK*KW*16 columns of K on WK warps; the K slices of a tile are one
# cluster. ABL (timing ablations, wrong results): 1 no cluster and no reduction, 2 cluster launch and
# barrier but no reduction. DIAG: records %smid.
RT_CFGS2 = {
    50: (1, 1, 4, 16, 2, False, False, False),  # R16 T8  S8
    51: (1, 1, 4, 16, 4, False, False, False),
    52: (1, 1, 4, 16, 1, False, False, False),
    53: (1, 2, 4, 16, 2, False, False, False),  # R16 T16 S8
    54: (1, 4, 4, 8, 2, False, False, False),   # R16 T32 S16 (256 CTAs)
    55: (2, 4, 4, 8, 2, False, False, False),   # R32 T32 S16
    56: (2, 2, 4, 8, 2, False, False, False),   # R32 T16 S16
    57: (2, 1, 4, 8, 2, False, False, False),   # R32 T8  S16
    58: (1, 1, 8, 8, 2, False, False, False),   # R16 T8  S8, 8 warps
    59: (1, 2, 4, 8, 2, False, False, False),   # R16 T16 S16 (256 CTAs)
    68: (1, 1, 2, 16, 2, False, False, False),  # R16 T8  S16 (256 CTAs of 2 warps)
    69: (1, 1, 4, 8, 2, False, False, False),   # R16 T8  S16 (256 CTAs)
    60: (1, 1, 4, 16, 2, True, False, False),   # FP32 x (decode layer)
    61: (1, 1, 4, 16, 2, False, 1, False),      # ablations (no cluster, no reduction) of 50, 55, 53
    62: (2, 4, 4, 8, 2, False, 1, False),
    63: (1, 2, 4, 16, 2, False, 1, False),
    64: (1, 1, 4, 16, 2, False, 2, False),      # cluster launch + barrier, no reduction: of 50, 55
    71: (2, 4, 4, 8, 2, False, 2, False),
    65: (1, 1, 4, 16, 2, False, False, True),   # %smid of 50, 55, and 50 without the cluster
    66: (2, 4, 4, 8, 2, False, False, True),
    67: (1, 1, 4, 16, 2, False, 1, True),
}



def router_pack(w):
    """FP32 [256, 8192] -> BF16 hi + lo in A-fragment order, [strip 16][k-step 512][plane 2][lane 32][8]:
    lane (g, q) = (lane // 4, lane % 4) holds rows (g, g+8) x columns (2q, 2q+1, 2q+8, 2q+9) of its
    16 x 16 block, in the order a0..a3 of mma.m16n8k16. Lossless: hi + lo is the router's split."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    pl = torch.stack([hi, lo]).view(2, 16, 2, 8, 512, 2, 4, 2)  # p, s, h, g, t, j, q, e
    return pl.permute(1, 4, 0, 3, 6, 5, 2, 7).contiguous()      # s, t, p, g, q, j, h, e

_RT_EXT = {}



def rt_ext(src, ids):
    """The router extension carrying configs `ids` (built once per set)."""
    import hashlib
    import re
    key = tuple(sorted(ids))
    if key not in _RT_EXT:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        lit = lambda v: ("true" if v else "false") if isinstance(v, bool) else str(v)
        cases = " ".join(f"X({i}, {', '.join(lit(v) for v in RT_CFGS[i])})" for i in key if i in RT_CFGS)
        cases2 = " ".join(f"Y({i}, {', '.join(lit(v) for v in RT_CFGS2[i])})" for i in key if i in RT_CFGS2)
        code = re.sub(r"^#define ROUTER_CASES\(X\) .*$", lambda _: "#define ROUTER_CASES(X) " + cases, src,
                      count=1, flags=re.M)
        code = re.sub(r"^#define ROUTER_CASES2\(Y\) .*$", lambda _: "#define ROUTER_CASES2(Y) " + cases2, code,
                      count=1, flags=re.M)
        decl = ("int64_t router_gemm(int64_t x, int64_t x_stride, int64_t wpk, int64_t out, int64_t m, "
                "int64_t sync, int64_t stream, int64_t cfg_id, int64_t query);")
        name = "okc_router_" + hashlib.sha1(code.encode()).hexdigest()[:12]
        _RT_EXT[key] = load_inline(name=name, cpp_sources=decl, cuda_sources=code, functions=["router_gemm"],
                                   extra_cuda_cflags=["-O3", "-std=c++20"])
    return _RT_EXT[key]



def router_cuda(x, ext, wpk, sync, cfg_id, out=None):
    """x [m, 8192] BF16 (FP32 for the XF32 configs) @ W.T -> FP32 [m, 256], one launch."""
    m = x.shape[0]
    x = x.contiguous()
    if out is None:
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    rc = ext.router_gemm(x.data_ptr(), x.stride(0) * x.element_size(), wpk.data_ptr(), out.data_ptr(), m,
                         sync.data_ptr(), torch.cuda.current_stream().cuda_stream, cfg_id, 0)
    assert rc == 0, f"router_gemm cfg {cfg_id} m={m}: rc {rc}"
    return out



# Production table: token bucket (m <= 8, 16, 32, 128, 256) -> config id, None or absent: the
# Triton router. RT_PROD_FP32: the same for FP32 activations (the decode layer up to 8 tokens).
# From checks 2555fe80 / 36f5dbb7 / 1d86ddd3: config 0 (cluster of 8 K slices, 16 rows x 8 tokens
# per CTA) wins at m <= 8 (judge 4.64-5.06 at m=1, 4.87-5.22 at m=8, vs 5.29 / 5.27); nothing beat
# the Triton router at m >= 16. FP32 x (decode layer, m <= 8): config 40 beat Triton's X_FP32 path by
# 0.6-1.1 µs in graph benches.
RT_PROD = {8: 0}

RT_PROD_FP32 = {8: 40}



def router_prepare(state, router_fp32, src, fp32=False):
    """In prepare(): packed weights, sync words and the extension carrying RT_PROD's configs
    (and RT_PROD_FP32's with fp32). Leaves state untouched on CPU."""
    table = dict(RT_PROD)
    ids = {c for c in RT_PROD.values() if c is not None}
    if fp32:
        ids |= {c for c in RT_PROD_FP32.values() if c is not None}
    if not ids or not router_fp32.is_cuda:
        return
    state["router_pk"] = router_pack(router_fp32)
    state["router_sync"] = torch.zeros(16 + 1024, dtype=torch.int32, device=router_fp32.device)
    state["rt_ext"] = rt_ext(src, sorted(ids))
    state["rt_choice"] = table
    state["rt_choice_fp32"] = dict(RT_PROD_FP32) if fp32 else {}



def router_route(x, state, fallback):
    """x [m, 8192] (BF16, or FP32 for the decode layer) @ W.T in one launch where the tables have a
    config for m, else fallback(x, state) (the Triton router)."""
    table = state.get("rt_choice_fp32" if x.dtype == torch.float32 else "rt_choice")
    if table:
        b = next((b for b in (8, 16, 32, 128, 256) if x.shape[0] <= b), None)
        cid = table.get(b)
        if cid is not None:
            return router_cuda(x, state["rt_ext"], state["router_pk"], state["router_sync"], cid)
    return fallback(x, state)


# ---- from rewrite/rt_wrouter.cu
_WR_CU = r"""// rt: the router out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)^T in ONE launch on tensor cores (wgmma), any
// M <= 256; hi / lo = SGLang's BF16 split of the FP32 router weight, stored side by side: wcat = [hi | lo]
// [256, 16384] (a lossless copy). The K sum runs over [hi | lo] with x's column k % 8192: per 64-k block one TMA
// box of hi, one of lo (same rows, k and 8192 + k) and one of x (64 tokens; rows >= M zero-filled by TMA), and two
// SS-wgmma m64n64k16 a k16 step (hi tile, then lo tile, the same x descriptor) into one FP32 accumulator.
//
// CTA = 1 consumer warpgroup + 1 producer warp (lane 0 issues the TMA ring, ST stages of 24 KB).
// Tile = 64 W rows x 64 tokens; grid = 4 row tiles x ntt token tiles x S K-slices (<= the SM count, all resident,
// though nothing relies on it); blockIdx = slice * tiles + tile, so the slice-0 CTAs come first.
// Split-K partials meet in the output by red.global.add.v4.f32 (smem-transposed to [token][row]). The output is
// zeroed inside the kernel: each tile's slice-0 CTA zeroes its [64 tokens x 64 rows] block before its main loop
// and publishes the launch's generation in flag[tile] (release); the other slices wait (acquire) for it only right
// before their adds. Generation = ticket / grid + 1 from a monotonic per-(ntt, S) ticket counter: never reset.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstdint>

#define DEV __device__ __forceinline__

namespace rt_wr {

constexpr int RN = 256, RK = 8192, BM = 64, BK = 64;
constexpr int TILE_BYTES = 64 * BK * 2;  // 8 KB: a 64-row tile
constexpr int THREADS = 192;  // consumer warpgroup + producer warp + helper warp

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
DEV void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar)
      : "memory");
}
// K-major tile, 128-byte rows, 128B swizzle, 8-row atoms 1024 bytes apart (tiles 1024-aligned).
DEV uint64_t desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV void wgmma64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db));
}
DEV void wgmma128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,"
      "%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
        "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
        "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
        "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]),
        "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db));
}
DEV void red_add_v4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w)
               : "memory");
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void cons_sync() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }

// sync: [0] ticket counter, [1 + tile] flags.
template <int ST, int BN>
__global__ void __launch_bounds__(THREADS, 1)
wr_kernel(const __grid_constant__ CUtensorMap mw, const __grid_constant__ CUtensorMap mx, float* __restrict__ out,
          int* __restrict__ sync, int M, int ntt, int S) {
  constexpr int XB = BN * BK * 2, STAGE = 2 * TILE_BYTES + XB;  // hi | lo | x
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  uint8_t* const gbase = smem_raw + (base - raw);
  const uint32_t full0 = base + ST * STAGE, empty0 = full0 + 8 * ST;
  __shared__ int s_gen;
  __shared__ volatile int s_ready;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tiles = 4 * ntt;
  const int tile = blockIdx.x % tiles, sp = blockIdx.x / tiles;
  const int rt = tile & 3, tt = tile >> 2;
  const int nk = (RK / BK) / S, kb0 = sp * nk;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&mw)) : "memory");
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&mx)) : "memory");
    for (int s = 0; s < ST; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    s_ready = 0;
  }
  __syncthreads();  // (the ticket is taken after this, by the consumers: the producer's first copies don't wait for it)
  if (warp == 4) {  // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % ST;
        if (i >= ST) mbar_wait(empty0 + 8 * s, ((i / ST) - 1) & 1);
        const uint32_t fb = full0 + 8 * s, dst = base + s * STAGE;
        mbar_expect_tx(fb, STAGE);
        const int k = (kb0 + i) * BK;
        tma_load(dst, &mw, fb, k, rt * BM);
        tma_load(dst + TILE_BYTES, &mw, fb, RK + k, rt * BM);
        tma_load(dst + 2 * TILE_BYTES, &mx, fb, k, tt * BN);
      }
    }
    return;
  }
  const int t0 = tt * BN, tn = min(BN, M - t0);  // tokens of this tile
  int* const flag = sync + 1 + tile;
  if (warp == 5) {  // helper: the ticket; slice 0 zeroes the tile's block of out and publishes the generation
    int gen = 0;
    if (lane == 0) gen = atomicAdd(sync, 1) / static_cast<int>(gridDim.x) + 1;
    if (sp == 0) {
      for (int i = lane; i < tn * (BM / 4); i += 32) {
        const int t = i / (BM / 4), q = i % (BM / 4);
        *reinterpret_cast<float4*>(out + static_cast<size_t>(t0 + t) * RN + rt * BM + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (lane == 0) {
        __threadfence();
        st_release(flag, gen);
      }
    }
    if (lane == 0) {
      s_gen = gen;
      __threadfence_block();
      s_ready = 1;
    }
    return;
  }
  // consumer warpgroup (threads 0..127)
  constexpr int ND = BN / 2;  // accumulator floats a thread
  float d[ND];
#pragma unroll
  for (int e = 0; e < ND; ++e) d[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % ST;
    mbar_wait(full0 + 8 * s, (i / ST) & 1);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint32_t a = base + s * STAGE;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      if (BN == 64) {
        wgmma64(d, desc(a + 32 * k16), desc(a + 2 * TILE_BYTES + 32 * k16));
        wgmma64(d, desc(a + TILE_BYTES + 32 * k16), desc(a + 2 * TILE_BYTES + 32 * k16));
      } else {
        wgmma128(d, desc(a + 32 * k16), desc(a + 2 * TILE_BYTES + 32 * k16));
        wgmma128(d, desc(a + TILE_BYTES + 32 * k16), desc(a + 2 * TILE_BYTES + 32 * k16));
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    if (i > 0 && tid == 0) mbar_arrive(empty0 + 8 * ((i - 1) % ST));  // stage i-1's wgmmas retired
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
  for (int e = 0; e < ND; ++e) asm volatile("" : "+f"(d[e])::"memory");
  // D fragment: rows r = 16 warp + lane / 4 (+ 8), tokens 8 j + 2 (lane % 4) (+ 1) -> smem [token][row]
  constexpr int TP = BM + 4;
  float* const T = reinterpret_cast<float*>(gbase);  // (the ring is drained: every stage was waited for)
  const int r = 16 * warp + (lane >> 2), c2 = 2 * (lane & 3);
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    const int c = 8 * j + c2;
    T[c * TP + r] = d[4 * j];
    T[(c + 1) * TP + r] = d[4 * j + 1];
    T[c * TP + r + 8] = d[4 * j + 2];
    T[(c + 1) * TP + r + 8] = d[4 * j + 3];
  }
  if (sp != 0 && tid == 0) {
    while (!s_ready) {
    }
    __threadfence_block();
    const int gen = s_gen;
    while (ld_acquire(flag) < gen) {
    }
  }
  cons_sync();
  for (int i = tid; i < tn * (BM / 4); i += 128) {
    const int t = i / (BM / 4), q = i % (BM / 4);
    red_add_v4(out + static_cast<size_t>(t0 + t) * RN + rt * BM + 4 * q, *reinterpret_cast<const float4*>(T + t * TP + 4 * q));
  }
}

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess) fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
int make_map(CUtensorMap* map, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  auto fn = encode_fn();
  if (!fn) return 20;
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {cols * 2};
  const cuuint32_t box[2] = {BK, box_rows};
  const cuuint32_t es[2] = {1, 1};
  const CUresult r = fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 21;
}

template <int ST, int BN>
int64_t launch(const CUtensorMap& mw, const CUtensorMap& mx, float* out, int* sync, int M, int ntt, int S, cudaStream_t st) {
  constexpr int stage = 2 * TILE_BYTES + BN * BK * 2;
  constexpr int smem = (ST * stage > BN * (BM + 4) * 4 ? ST * stage : BN * (BM + 4) * 4) + 16 * ST + 1024;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(wr_kernel<ST, BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return 30;
    }
    attr = true;
  }
  wr_kernel<ST, BN><<<4 * ntt * S, THREADS, smem, st>>>(mw, mx, out, sync, M, ntt, S);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(e);
}

}  // namespace rt_wr

// x [M, 8192] BF16 (1 <= M <= 256), wcat [256, 16384] BF16 = [hi | lo], out [M, 256] FP32; S: K slices (2..64, a
// power of two dividing 128); sync: 64 ints a (ntt, S) slot (zero at allocation, never reset).
int64_t rt_wrouter(int64_t x, int64_t wcat, int64_t out, int64_t sync, int64_t M, int64_t S, int64_t stream) {
  using namespace rt_wr;
  const bool wide = S >= 1000;  // S + 1000: 128-token tiles (wgmma m64n128)
  if (wide) S -= 1000;
  if (M < 1 || M > 256 || S < 2 || S > 64 || 128 % S) return 2;
  const int bn = wide ? 128 : 64;
  const int ntt = static_cast<int>((M + bn - 1) / bn);
  int lg = 0;
  while ((1 << lg) < S) ++lg;
  int* sy = reinterpret_cast<int*>(sync) + 64 * ((ntt - 1) * 8 + lg + (wide ? 32 : 0));
  CUtensorMap mw, mx;
  int rc = make_map(&mw, reinterpret_cast<const void*>(wcat), RN, 2 * RK, 64);
  if (!rc) rc = make_map(&mx, reinterpret_cast<const void*>(x), static_cast<uint64_t>(M), RK, bn);
  if (rc) return rc;
  const int nk = 128 / static_cast<int>(S);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  float* o = reinterpret_cast<float*>(out);
  const int m = static_cast<int>(M), s = static_cast<int>(S);
  if (wide) {
    if (nk <= 2) return launch<2, 128>(mw, mx, o, sy, m, ntt, s, st);
    if (nk <= 4) return launch<4, 128>(mw, mx, o, sy, m, ntt, s, st);
    return launch<6, 128>(mw, mx, o, sy, m, ntt, s, st);
  }
  if (nk <= 2) return launch<2, 64>(mw, mx, o, sy, m, ntt, s, st);
  if (nk <= 4) return launch<4, 64>(mw, mx, o, sy, m, ntt, s, st);
  return launch<8, 64>(mw, mx, o, sy, m, ntt, s, st);
}

// ---- rt_gemv: out[M <= 8, 256] = x @ W^T with the FP32 router weight W [256, 8192] read as given (no hi / lo
// split: the same 8 MB), R rows a CTA (256 / R CTAs of 256 threads). Thread i owns k = 4 i + 1024 j (j < 8): all
// its weight loads are issued before the first FMA; x (BF16, or FP32 for the decode layer) comes from L2.
// Warp shuffle sums, then a fixed-order sum over the 8 warps: deterministic, no atomics, no zeroing.
namespace rt_gv {
template <int R, int MM, bool XF>
__global__ void __launch_bounds__(256) gemv_kernel(const float* __restrict__ W, const void* __restrict__ xv,
                                                   float* __restrict__ out, int M) {
  constexpr int K = 8192;
  __shared__ float red[8][R * MM];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * R;
  float4 w[R][8];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) w[r][j] = __ldg(reinterpret_cast<const float4*>(W + static_cast<size_t>(r0 + r) * K) + tid + 256 * j);
  float acc[R][MM];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < MM; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MM; ++t) {
    if (t < M) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float4 xf;
        if (XF) {
          xf = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(xv) + static_cast<size_t>(t) * K) + tid + 256 * j);
        } else {
          const uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(xv) + static_cast<size_t>(t) * K) + tid + 256 * j);
          xf = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                           __uint_as_float(u.y & 0xffff0000u));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float v = acc[r][t];
          v = fmaf(w[r][j].x, xf.x, v);
          v = fmaf(w[r][j].y, xf.y, v);
          v = fmaf(w[r][j].z, xf.z, v);
          v = fmaf(w[r][j].w, xf.w, v);
          acc[r][t] = v;
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < MM; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][r * MM + t] = v;
    }
  __syncthreads();
  if (tid < R * MM) {
    const int r = tid / MM, t = tid % MM;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[q][tid];
      out[static_cast<size_t>(t) * 256 + r0 + r] = v;
    }
  }
}
}  // namespace rt_gv

// x [M <= 8, 8192] (BF16, or FP32 with xf32), w FP32 [256, 8192], out [M, 256] FP32; rows: 1 or 2 a CTA.
int64_t rt_gemv(int64_t x, int64_t w, int64_t out, int64_t M, int64_t xf32, int64_t rows, int64_t stream) {
  if (M < 1 || M > 8 || (rows != 1 && rows != 2)) return 2;
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  const float* W = reinterpret_cast<const float*>(w);
  const void* X = reinterpret_cast<const void*>(x);
  float* O = reinterpret_cast<float*>(out);
  const int m = static_cast<int>(M);
#define RT_GV(R, MM, XF) rt_gv::gemv_kernel<R, MM, XF><<<256 / R, 256, 0, st>>>(W, X, O, m)
  if (rows == 1) {
    if (M == 1) { if (xf32) RT_GV(1, 1, true); else RT_GV(1, 1, false); }
    else if (M <= 4) { if (xf32) RT_GV(1, 4, true); else RT_GV(1, 4, false); }
    else { if (xf32) RT_GV(1, 8, true); else RT_GV(1, 8, false); }
  } else {
    if (M == 1) { if (xf32) RT_GV(2, 1, true); else RT_GV(2, 1, false); }
    else if (M <= 4) { if (xf32) RT_GV(2, 4, true); else RT_GV(2, 4, false); }
    else { if (xf32) RT_GV(2, 8, true); else RT_GV(2, 8, false); }
  }
#undef RT_GV
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(e);
}
"""

# ---- rt (begin; ../../muse_decode_layer/rewrite/NOTES_rt.md): the router in ONE launch at every m. RT_SEL: m bucket
# (1, 8, 16, 32, 128, 256) -> ("gv", rows): rt_wrouter.cu rt_gemv, the FP32 weight read as given (m <= 8);
# ("wr", S): rt_wrouter.cu rt_wrouter, wgmma on [hi | lo] tiles, S K slices, red.add.v4, zeroed in-kernel;
# None: production (router.cu at m <= 8, else Triton + zero-fill). (rt_router.cu, the mma.sync one-launch router at
# 9..32, measured slower than ("wr", 32): not built.)
RT_SEL = {1: ("gv", 1), 8: ("wr", 16), 16: ("wr", 32), 32: ("wr", 16), 128: ("wr", 16), 256: ("wr", 8)}
_WR_EXT = []


def _wr_ext():
    if not _WR_EXT:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        decl = ("int64_t rt_wrouter(int64_t x, int64_t wcat, int64_t out, int64_t sync, int64_t M, int64_t S, int64_t stream);\n"
                "int64_t rt_gemv(int64_t x, int64_t w, int64_t out, int64_t M, int64_t xf32, int64_t rows, int64_t stream);")
        _WR_EXT.append(load_inline(name="rt_wrouter_v4", cpp_sources=decl, cuda_sources=_WR_CU,
                                   functions=["rt_wrouter", "rt_gemv"], extra_cuda_cflags=["-O3", "-std=c++20"]))
    return _WR_EXT[0]


def rt_route_sel(x, state, sel):
    """x [m, 8192] @ the router (FP32 [m, 256]) by an RT_SEL entry."""
    x = x.contiguous()
    m = x.shape[0]
    out = torch.empty((m, ROUTER_N), dtype=torch.float32, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    if sel[0] == "gv":
        rc = _wr_ext().rt_gemv(x.data_ptr(), state["rt_w32"].data_ptr(), out.data_ptr(), m,
                               int(x.dtype == torch.float32), sel[1], st)
    elif sel[0] == "wr":
        rc = _wr_ext().rt_wrouter(x.data_ptr(), state["rt_wcat"].data_ptr(), out.data_ptr(), state["rt_wsync"].data_ptr(),
                                  m, sel[1], st)
    else:
        raise ValueError(sel)
    assert rc == 0, f"rt router {sel} rc={rc}"
    return out


def _rt_bucket(m):
    return next(b for b in (1, 8, 16, 32, 128, 256) if m <= b)


def _rt_ok(sel, m, dtype):
    if sel is None or (sel[0] != "gv" and dtype != torch.bfloat16):
        return False
    if sel[0] == "gv":
        return m <= 8
    return 4 * ((m + 63) // 64) * sel[1] <= 128


def rt_prepare(state):
    """[hi | lo] along K for the wgmma router (a lossless copy) and its never-reset generation counters."""
    hi, lo = state["router_hi"], state["router_lo"]
    state["rt_wcat"] = torch.cat([hi, lo], dim=1).contiguous()
    state["rt_wsync"] = torch.zeros(64 * 64, dtype=torch.int32, device=hi.device)


def rt_check(state):
    """Each RT_SEL entry vs FP64 at its bucket's m and an odd m (twice: the in-kernel zeroing); failures -> None."""
    gen = torch.Generator(device=state["rt_w32"].device).manual_seed(12)
    w64 = state["rt_w32"].double()
    for b, sel in list(RT_SEL.items()):
        if sel is None:
            continue
        for m in sorted({b, max(1, b - 3)}):
            if not _rt_ok(sel, m, torch.bfloat16):
                continue
            x = torch.randn((m, ROUTER_K), generator=gen, device=w64.device).to(torch.bfloat16)
            for _ in range(2):
                out = rt_route_sel(x, state, sel)
            ref = x.double() @ w64.T
            e = float((out.double() - ref).norm() / ref.norm())
            if not e < 1e-5:
                print(f"rt router {sel} at m={m}: rel err {e:.1e}, FAILED: production", flush=True)
                RT_SEL[b] = None


def rt_route(x, state, fallback):
    """router_route with RT_SEL's one-launch routers (production's where RT_SEL has None)."""
    m = x.shape[0]
    sel = RT_SEL.get(_rt_bucket(m)) if m <= 256 and "rt_wcat" in state else None
    if _rt_ok(sel, m, x.dtype):
        return rt_route_sel(x, state, sel)
    return router_route(x, state, fallback)
# ---- rt (end)

# ---------------------------------------------------------------- CUDA, Hopper GEMM for m = 128 (H200)

# ---- from rewrite/gemm_wg.cu
_GEMM_CU = r"""// BF16 GEMM for m = 128 / 256 tokens on H200 (sm_90a): out[m, N] = x[m, K] @ W[N, K].T.
//
// CTA = 2 consumer warpgroups + 1 producer warp (288 threads). The producer's lane 0 streams
// K-blocks of 64 (one 128-byte swizzle row) of an A tile (128 rows) and a B tile (NB rows) into a
// STAGES-deep shared-memory ring with TMA (128B swizzle), one "full" mbarrier per slot; consumer
// warpgroup g runs wgmma.m64nNBk16 on A rows 64g..64g+63 and the whole B tile, both operands from
// shared memory through descriptors, and frees the slot (an "empty" mbarrier, one arrive per warp)
// once the next slot's wgmmas are issued and the previous ones retired.
//
// Orientation XA: A = x (128 tokens), B = W (NB rows); otherwise A = W (128 rows), B = x (NB
// tokens). Either way D[a][b] lands in out[token][row] in the epilogue.
//
// Work: grid = tiles x S, blockIdx.x = tile * S + split; split s covers K-blocks
// [s KB / S, (s+1) KB / S). With S > 1 the S partial tiles meet in one of two ways (mode):
//  1: global workspace. Each CTA writes the fragments it does not own, counts itself in
//     sem[2 tile], waits for all S (they are co-resident: grid <= #SMs, one CTA per SM), and sums
//     the fragments it owns (a 1/S share of the tile) in a fixed order; sem[2 tile + 1] counts the
//     departures and the last one resets both counters for the next call.
//  2: distributed shared memory. The S CTAs of a tile form a cluster; the partials go to each CTA's
//     own shared memory (the drained ring), and each CTA sums its share from all S over DSMEM.
// mode 0: S == 1, each CTA stores its tile. mode 3 (ablation): no epilogue at all.
//
// Every mbarrier / counter wait gives up after ~0.2 s and sets *err (a broken config then returns
// garbage instead of hanging the run); after the first timeout a thread no longer waits.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <type_traits>

#define DEV __device__ __forceinline__

namespace okc_gemm {  // named, so this file can share a load_inline build with skinny_c12.cu

constexpr int BK = 64;                   // K elements per stage (128 bytes: one swizzle row)
constexpr int AROWS = 128;               // A rows per CTA: 2 consumer warpgroups x 64
constexpr int A_BYTES = AROWS * BK * 2;  // 16 KB
constexpr int NTHREADS = 288;            // 2 consumer warpgroups + the producer warp
constexpr long long TIMEOUT = 400000000LL;

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
DEV bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity, bool& dead, int* err, int code) {
  if (dead || mbar_try_wait(bar, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try_wait(bar, parity)) {
    if (clock64() - t0 > TIMEOUT) {
      dead = true;
      atomicExch(err, code);
      return;
    }
  }
}

DEV uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
DEV uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

// 2D TMA load of box {64, rows} at (c0 = k, c1 = row) into dst, completing on bar.
DEV void tma_load(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(policy)
      : "memory");
}
// The same, one 1/MC slice of a tile shared by the cluster: written to dst (and its mbarrier
// bar signalled) in every CTA of ctamask.
DEV void tma_load_mc(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint16_t ctamask,
                     uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
      ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "h"(ctamask), "l"(policy)
      : "memory");
}
// Arrive on the mbarrier at this CTA's offset bar in cluster CTA rank.
DEV void mbar_arrive_cluster(uint32_t bar, uint32_t rank) {
  asm volatile(
      "{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\n"
      "mbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n" ::"r"(bar),
      "r"(rank)
      : "memory");
}
// 1D bulk copy of bytes (a multiple of 16) from global src to shared dst, completing on bar.
DEV void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
          dst),
      "l"(src), "r"(bytes), "r"(bar), "l"(policy)
      : "memory");
}
DEV void tma_prefetch_desc(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}

// Shared-memory matrix descriptor of a K-major tile with 128B swizzle (rows of 128 bytes, 8-row
// atoms 1024 bytes apart): start >> 4 in bits 0-13, LBO (unused, 1) in 16-29, SBO = 1024 >> 4 in
// 32-45, layout 1 (128B swizzle) in 62-63. Advancing K by 16 elements adds 32 bytes (2) to the
// start field; tiles start 1024-aligned, so the base offset stays 0.
DEV uint64_t make_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
DEV void pin(float& r) { asm volatile("" : "+f"(r)::"memory"); }

DEV void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
DEV float4 ld_dsmem(uint32_t addr, uint32_t rank) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(addr), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(ra)
               : "memory");
  return v;
}
DEV float4 ld_cg(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
DEV void st_dsmem(uint32_t addr, uint32_t rank, float a, float b, float c, float d) {
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(ra), "f"(a), "f"(b), "f"(c), "f"(d)
               : "memory");
}
DEV void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEV void f4add(float4& a, const float4& b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, uint32_t scale_d);
template <>
DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <>
DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <>
DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <>
DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <>
DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(scale_d));
}

template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db);
template <>
DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}


// The epilogue of both kernels, all modes. acc: the consumer thread's accumulator fragment
// (registers: indices are constants after unrolling); D rows (A index) r = 64 wg + 16 w + lane/4
// (+ 8), columns (B index) 8f + 2 (lane % 4) (+ 1). a0 / b0: the tile's first A / B index.
// S > 1: split q sums and stores fragments f in [q F4 / S, (q+1) F4 / S); the partials of the
// fragments a CTA owns land in its receive buffer rb = the drained ring, [S-1 slots][cnt][256
// threads] float4 (slot: the sender's split, skipping the owner's), without passing through
// registers (the accumulator fills them):
//  mode 2 (cluster of S CTAs): after a cluster barrier (every ring drained), each CTA stores its
//    other fragments straight into their owners' rb over DSMEM; a second barrier publishes them.
//  mode 1 (global): each CTA writes its other fragments to its workspace slice, counts itself in
//    sem[2 tile] and waits for all S, then one thread bulk-copies the owned slices (contiguous)
//    of the S-1 others into rb (mbarrier red_bar); sem[2 tile + 1] counts departures, the last
//    one resets both counters.
// Then the owned fragments (plus rb) go to shared memory as BF16 (stg, past rb) and out to global
// memory in 16-byte coalesced copies. Every thread of the CTA calls this (mode 2's cluster
// barriers count them all); only the 256 consumer threads (warp < 8) do the work.
template <bool XA, int NB>
DEV void epilogue(float* acc, __nv_bfloat16* out, float4* ws, int* sem, int* err, uint8_t* ring_g, uint32_t red_bar,
                  int N, int S, int split, int tile, int a0, int b0, int tid, int warp, int lane, int mode, bool dead) {
  constexpr int F4 = NB / 8;
  const int flo = split * F4 / S, fhi = (split + 1) * F4 / S, cnt = fhi - flo;
  float4* const rb = reinterpret_cast<float4*>(ring_g);
  int* const arrive = sem + 2 * tile;
#define OKC_OWN(f) ((f) >= flo && (f) < fhi)
  if (mode == 2) {
    cluster_sync();  // every CTA of the cluster is done with its ring: the peers write into it next
    if (warp < 8) {
#pragma unroll
      for (int f = 0; f < F4; ++f) {
        if (!OKC_OWN(f)) {
          const int q = ((f + 1) * S - 1) / F4;  // the owner: q F4 / S <= f < (q+1) F4 / S
          const int flo_q = q * F4 / S, cnt_q = (q + 1) * F4 / S - flo_q;
          const int slot = split < q ? split : split - 1;
          st_dsmem(smem_u32(rb + (slot * cnt_q + f - flo_q) * 256 + tid), static_cast<uint32_t>(q), acc[4 * f],
                   acc[4 * f + 1], acc[4 * f + 2], acc[4 * f + 3]);
        }
      }
    }
    cluster_sync();  // the partials have landed
  } else if (mode == 1 && warp < 8) {
    consumer_sync();  // both warpgroups are done with the ring
    float4* const mine = ws + static_cast<size_t>(tile * S + split) * F4 * 256 + tid;
#pragma unroll
    for (int f = 0; f < F4; ++f)
      if (!OKC_OWN(f)) mine[f * 256] = make_float4(acc[4 * f], acc[4 * f + 1], acc[4 * f + 2], acc[4 * f + 3]);
    consumer_sync();
    if (tid == 0) {
      red_release_add(arrive, 1);  // cumulative release: the CTA's partial writes (ordered by the bar)
      if (!dead && ld_acquire(arrive) < S) {
        const long long t0 = clock64();
        while (ld_acquire(arrive) < S) {
          if (clock64() - t0 > TIMEOUT) {
            atomicExch(err, 3);
            break;
          }
        }
      }
      if (cnt > 0) {
        asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic writes -> bulk-copy reads
        mbar_expect_tx(red_bar, static_cast<uint32_t>((S - 1) * cnt * 4096));
        const uint64_t pol = policy_evict_first();
        for (int q = 0, slot = 0; q < S; ++q) {
          if (q == split) continue;
          bulk_load(smem_u32(rb + slot * cnt * 256), ws + (static_cast<size_t>(tile * S + q) * F4 + flo) * 256,
                    static_cast<uint32_t>(cnt * 4096), red_bar, pol);
          ++slot;
        }
      }
    }
    if (cnt > 0) {
      bool d2 = dead;
      mbar_wait(red_bar, 0, d2, err, 4);
    }
  }
  if (warp < 8 && cnt > 0) {
    if (mode != 0) {  // add the S-1 received partials of the owned fragments
      for (int slot = 0; slot < S - 1; ++slot) {
#pragma unroll
        for (int f = 0; f < F4; ++f) {
          if (OKC_OWN(f)) {
            const float4 v = rb[(slot * cnt + f - flo) * 256 + tid];
            acc[4 * f] += v.x;
            acc[4 * f + 1] += v.y;
            acc[4 * f + 2] += v.z;
            acc[4 * f + 3] += v.w;
          }
        }
      }
    } else {
      consumer_sync();  // both warpgroups are done with the ring
    }
    uint8_t* const stg = ring_g + (mode == 0 ? 0 : (((S - 1) * cnt * 4096 + 127) & ~127));
    const int r = (warp >> 2) * 64 + (warp & 3) * 16 + (lane >> 2), c2 = 2 * (lane & 3);
    if (XA) {  // staging [128 tokens][8 cnt weight rows], pitch an odd multiple of 16 bytes
      const int pitch = 16 * (cnt | 1);
#pragma unroll
      for (int f = 0; f < F4; ++f) {
        if (OKC_OWN(f)) {
          const int c = 8 * (f - flo) + c2;
          *reinterpret_cast<uint32_t*>(stg + r * pitch + 2 * c) = pack_bf16(acc[4 * f], acc[4 * f + 1]);
          *reinterpret_cast<uint32_t*>(stg + (r + 8) * pitch + 2 * c) = pack_bf16(acc[4 * f + 2], acc[4 * f + 3]);
        }
      }
      consumer_sync();
      for (int i = tid; i < 128 * cnt; i += 256) {
        const int row = i / cnt, ch = i - row * cnt;
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(a0 + row) * N + b0 + 8 * (flo + ch)) =
            *reinterpret_cast<const uint4*>(stg + row * pitch + 16 * ch);
      }
    } else {  // staging [8 cnt tokens][128 weight rows], pitch 272 bytes
      constexpr int pitch = 272;
      const bool odd = (lane >> 2) & 1;  // swap halves with the lane holding row r ^ 1
#pragma unroll
      for (int f = 0; f < F4; ++f) {
        if (OKC_OWN(f)) {
          const float r0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * f] : acc[4 * f + 1], 4);
          const float r1 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * f + 2] : acc[4 * f + 3], 4);
          const int t = 8 * (f - flo) + c2 + (odd ? 1 : 0);
          const int rr = odd ? r - 1 : r;
          uint8_t* const p = stg + t * pitch + 2 * rr;
          *reinterpret_cast<uint32_t*>(p) = odd ? pack_bf16(r0, acc[4 * f + 1]) : pack_bf16(acc[4 * f], r0);
          *reinterpret_cast<uint32_t*>(p + 16) = odd ? pack_bf16(r1, acc[4 * f + 3]) : pack_bf16(acc[4 * f + 2], r1);
        }
      }
      consumer_sync();
      for (int i = tid; i < 128 * cnt; i += 256) {  // 8 cnt tokens x 16 chunks of 16 bytes
        const int t = i >> 4, ch = i & 15;
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(b0 + 8 * flo + t) * N + a0 + 8 * ch) =
            *reinterpret_cast<const uint4*>(stg + t * pitch + 16 * ch);
      }
    }
  }
  if (mode == 1 && warp < 8) {
    consumer_sync();
    if (tid == 0 && atomicAdd(arrive + 1, 1) == S - 1) {  // the last to leave resets the counters
      atomicExch(arrive, 0);
      atomicExch(arrive + 1, 0);
    }
  }
#undef OKC_OWN
}

template <bool XA, int NB, int STAGES, int MC>
__global__ void __launch_bounds__(NTHREADS, 1)
    gemm_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                const uint8_t* __restrict__ wblk, __nv_bfloat16* __restrict__ out, float4* __restrict__ ws, int* __restrict__ sem,
                int* __restrict__ err, int N, int KB, int S, int TA, int mode) {
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
  __trap();  // wgmma is sm_90a only; -arch=sm_90a also emits portable compute_90 PTX
#else
  constexpr int B_BYTES = NB * BK * 2;
  constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
  constexpr int F4 = NB / 8;  // accumulator float4s per consumer thread
  static_assert(NB % 8 == 0 && NB <= 256, "");
  static_assert(F4 * 256 * 16 <= STAGES * STAGE_BYTES, "partials must fit in the ring");
  constexpr int XSLICE = (XA ? AROWS : NB) / MC;  // x-tile rows each CTA of a multicast cluster loads
  static_assert(MC == 1 || MC == 2 || MC == 4, "");
  static_assert(XSLICE % 8 == 0, "slices start on swizzle atoms");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024u - (raw & 1023u)) & 1023u;
  const uint32_t ring = raw + pad;
  const uint32_t full0 = ring + STAGES * STAGE_BYTES;
  const uint32_t empty0 = full0 + STAGES * 8;
  const uint32_t red_bar = empty0 + STAGES * 8;  // mode 1: the reduction's bulk copies

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // MC > 1: the cluster is MC CTAs of consecutive tiles and one split, sharing the x tile (one
  // x tile in all: XA with m = 128 or W-A with m = NB), each loading a 1/MC slice for all.
  const int crank = MC > 1 ? static_cast<int>(blockIdx.x % MC) : 0;
  const int bq = MC > 1 ? static_cast<int>(blockIdx.x / MC) : static_cast<int>(blockIdx.x);
  const int split = bq % S, tile = MC > 1 ? (bq / S) * MC + crank : bq / S;
  const int ta = tile % TA, tb = tile / TA;
  const int kb0 = split * KB / S;
  const int nk = mode == 4 ? 1 : (split + 1) * KB / S - kb0;  // mode 4 (debug): stage 0 only
  bool dead = false;

  if (tid == 256) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8 * MC);  // every consumer warp of the cluster frees the slot
    }
    mbar_init(red_bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    tma_prefetch_desc(&tmA);
    tma_prefetch_desc(&tmB);
  }
  if (MC > 1)
    cluster_sync();  // the peers' barriers exist before any multicast or remote arrive lands
  else
    __syncthreads();

  float acc[NB / 2];
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pw = policy_evict_first(), px = policy_evict_last();
      const uint64_t pa = XA ? px : pw, pb = XA ? pw : px;
      const int arow = ta * AROWS, brow = tb * NB;
      for (int it = 0; it < nk; ++it) {
        const int slot = it % STAGES;
        if (it >= STAGES) mbar_wait(empty0 + 8 * slot, ((it / STAGES) & 1) ^ 1, dead, err, 1);
        const uint32_t full = full0 + 8 * slot;
        mbar_expect_tx(full, STAGE_BYTES);
        const int kc = (kb0 + it) * BK;
        // The weight tile: from the pre-blocked copy (wblk: [row blocks][K blocks] of contiguous,
        // already swizzled tiles) with one 1D bulk copy, or through the tensor map.
        const uint32_t wdst = ring + slot * STAGE_BYTES + (XA ? A_BYTES : 0);
        if (wblk) {
          constexpr int W_BYTES = XA ? B_BYTES : A_BYTES;
          bulk_load(wdst, wblk + (static_cast<size_t>(XA ? tb : ta) * KB + kb0 + it) * W_BYTES, W_BYTES, full,
                    pw);
        } else if (XA) {
          tma_load(wdst, &tmB, full, kc, brow, pb);
        } else {
          tma_load(wdst, &tmA, full, kc, arow, pa);
        }
        const uint32_t xdst = ring + slot * STAGE_BYTES + (XA ? 0 : A_BYTES);
        if (MC == 1)
          tma_load(xdst, XA ? &tmA : &tmB, full, kc, XA ? arow : brow, px);
        else  // shared by the cluster: this CTA's slice, for all
          tma_load_mc(xdst + crank * XSLICE * 128, XA ? &tmA : &tmB, full, kc, (XA ? arow : brow) + crank * XSLICE,
                      static_cast<uint16_t>((1 << MC) - 1), px);
      }
    }
    __syncwarp();
  } else {
    const int wg = warp >> 2;
#pragma unroll
    for (int i = 0; i < NB / 2; ++i) acc[i] = 0.f;
    if (mode == 4) {  // debug: CTA 0 copies its first stage (A tile, then B tile) as landed to ws
      mbar_wait(full0, 0, dead, err, 2);
      if (blockIdx.x == 0)
        for (int i = tid; i < STAGE_BYTES / 16; i += 256)
          ws[i] = *reinterpret_cast<const float4*>(smem_raw + pad + 16 * i);
    }
    const uint64_t da0 = make_desc(ring + wg * 64 * 128);
    const uint64_t db0 = make_desc(ring + A_BYTES);
    for (int it = 0; it < (mode == 4 ? 0 : nk); ++it) {
      const int slot = it % STAGES;
      mbar_wait(full0 + 8 * slot, (it / STAGES) & 1, dead, err, 2);
      const uint64_t off = static_cast<uint64_t>(static_cast<uint32_t>(slot * STAGE_BYTES) >> 4);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < BK / 16; ++kk) wgmma_ss<NB>(acc, da0 + off + 2 * kk, db0 + off + 2 * kk, 1u);
      wg_commit();
      wg_wait<1>();
      if (it > 0 && lane == 0) {
        const uint32_t bar = empty0 + 8 * ((it - 1) % STAGES);
        if (MC == 1) {
          mbar_arrive(bar);
        } else {
#pragma unroll
          for (int q = 0; q < MC; ++q) mbar_arrive_cluster(bar, static_cast<uint32_t>(q));
        }
      }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NB / 2; ++i) pin(acc[i]);
  }

  if (mode < 3)  // mode 3 (ablation): main loop only, no output; mode 4: debug dump
    epilogue<XA, NB>(acc, out, ws, sem, err, smem_raw + pad, red_bar, N, S, split, tile, ta * AROWS, tb * NB, tid,
                     warp, lane, mode, dead);
  if (MC > 1) cluster_sync();  // no CTA leaves while peers may still arrive on its barriers
#endif
}


#ifndef OKC_GEMM_PROD
// ---------------------------------------------------------------- 12-bit weights (c12), m = 128

// W stored losslessly in 12 bits (../c12_layout.py, repack_c12): blocks of (4 strips = 64 rows,
// 8 k-steps = 128 k) of 12 KB, [S/4][T/8][4 strips][4 L + 2 Q][32 lanes][16 B], whose lane data
// is the mma.m16n8k16 A fragment, which is also wgmma's register A fragment for warp w of a
// warpgroup (rows 16w..16w+15). Values outside the 16-binade window are corrected from the
// per-strip exception table.
//
// gemm_c12_kernel: W-A orientation, A from registers (decoded in the consumer warps), B = x
// (128 tokens) via TMA. CTA = 128 rows (two 4-strip groups, one per consumer warpgroup) x K
// split; stage = 128 k: two x boxes {64, 128} (2 x 16 KB) and two weight blocks (2 x 12 KB, 1D
// bulk copies). Warp 9 gathers the CTA's exceptions in its K range during the main loop into a
// shared list with their products delta * x[t][k] for all 128 tokens; the consumers add them to
// their accumulators after the main loop. Epilogue: gemm_kernel's (modes 0, 1, 2, 3).

DEV uint32_t component(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// One BF16 pair: low bytes in bytes 0 and 2 of lo, the exponent bits (x) at bits 8-10 and 24-26 of
// xs, the signs at bits 15 and 31 of ss. base2 = base << 8 | base << 24.
DEV uint32_t c12_pair(uint32_t lo, uint32_t xs, uint32_t ss, uint32_t base2) {
  return ((xs & 0x07000700u) + lo + base2) | (ss & 0x80008000u);
}
// A fragment of one k-step from its low bytes (l0: v0..v3, l1: v4..v7) and nibble word.
DEV void c12_fragment(uint32_t l0, uint32_t l1, uint32_t q, uint32_t base2, uint32_t* a) {
  const uint32_t q1 = q << 4, q2 = q << 8, q3 = q << 12;
  a[0] = c12_pair(__byte_perm(l0, 0, 0x4140), q >> 4, q, base2);
  a[1] = c12_pair(__byte_perm(l0, 0, 0x4342), q, q1, base2);
  a[2] = c12_pair(__byte_perm(l1, 0, 0x4140), q1, q2, base2);
  a[3] = c12_pair(__byte_perm(l1, 0, 0x4342), q2, q3, base2);
}
DEV void pin_u(uint32_t& r) { asm volatile("" : "+r"(r)::"memory"); }

DEV void named_sync(int id, int count) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory"); }
DEV void named_arrive(int id, int count) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(count) : "memory"); }

constexpr int C12_THREADS = 320;          // 2 consumer warpgroups, the producer warp, the exception warp
constexpr int C12_X_BYTES = 128 * 128;    // one x box: 128 tokens x 64 k
constexpr int C12_W_BYTES = 12288;        // one weight block
constexpr int C12_STAGE = 2 * C12_X_BYTES + 2 * C12_W_BYTES;  // 56 KB

template <int STAGES, int MC>
__global__ void __launch_bounds__(C12_THREADS, 1)
    gemm_c12_kernel(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wb,
                    const int* __restrict__ exc_key, const float2* __restrict__ exc_val,
                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                    int* __restrict__ sem, int* __restrict__ err, int N, int K, int S, int slots, int emax,
                    uint32_t base2, int mode) {
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
  __trap();
#else
  constexpr int NB = 128, F4 = NB / 8, XS = 128 / MC;
  static_assert(MC == 1 || MC == 2 || MC == 4, "");
  static_assert(F4 * 256 * 16 <= STAGES * C12_STAGE, "");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024u - (raw & 1023u)) & 1023u;
  const uint32_t ring = raw + pad;
  uint8_t* const ring_g = smem_raw + pad;
  const uint32_t full0 = ring + STAGES * C12_STAGE;
  const uint32_t empty0 = full0 + STAGES * 8;
  const uint32_t red_bar = empty0 + STAGES * 8;
  int* const e_count = reinterpret_cast<int*>(ring_g + STAGES * C12_STAGE + STAGES * 16 + 16);
  int* const e_row = e_count + 4;                                 // [emax]: local row (0..127)
  int* const e_k = e_row + emax;                                  // [emax]: k
  float* const e_d = reinterpret_cast<float*>(e_k + emax);        // [emax]: exact - decoded
  float* const e_pv = e_d + emax;                                 // [emax][128]: delta * x[t][k]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int crank = MC > 1 ? static_cast<int>(blockIdx.x % MC) : 0;
  const int bq = MC > 1 ? static_cast<int>(blockIdx.x / MC) : static_cast<int>(blockIdx.x);
  const int split = bq % S, tile = MC > 1 ? (bq / S) * MC + crank : bq / S;
  const int KS = K >> 7;  // stages of 128 k in all
  const int ks0 = split * KS / S, nk = (split + 1) * KS / S - ks0;
  bool dead = false;

  if (tid == 256) {
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full0 + 8 * s, 1);
      mbar_init(empty0 + 8 * s, 8 * MC);
    }
    mbar_init(red_bar, 1);
    *e_count = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    tma_prefetch_desc(&tmX);
  }
  if (MC > 1)
    cluster_sync();
  else
    __syncthreads();

  float acc[NB / 2];
  if (warp == 8) {  // producer
    if (lane == 0) {
      const uint64_t pw = policy_evict_first(), px = policy_evict_last();
      const size_t T8 = static_cast<size_t>(K >> 7);
      const uint8_t* w0 = wb + (static_cast<size_t>(2 * tile) * T8 + ks0) * C12_W_BYTES;
      const uint8_t* w1 = w0 + T8 * C12_W_BYTES;
      for (int it = 0; it < nk; ++it) {
        const int slot = it % STAGES;
        if (it >= STAGES) mbar_wait(empty0 + 8 * slot, ((it / STAGES) & 1) ^ 1, dead, err, 1);
        const uint32_t full = full0 + 8 * slot, st = ring + slot * C12_STAGE;
        mbar_expect_tx(full, C12_STAGE);
        const int kc = (ks0 + it) * 128;
        if (MC == 1) {
          tma_load(st, &tmX, full, kc, 0, px);
          tma_load(st + C12_X_BYTES, &tmX, full, kc + 64, 0, px);
        } else {
          const uint16_t mask = static_cast<uint16_t>((1 << MC) - 1);
          tma_load_mc(st + crank * XS * 128, &tmX, full, kc, crank * XS, mask, px);
          tma_load_mc(st + C12_X_BYTES + crank * XS * 128, &tmX, full, kc + 64, crank * XS, mask, px);
        }
        bulk_load(st + 2 * C12_X_BYTES, w0 + static_cast<size_t>(it) * C12_W_BYTES, C12_W_BYTES, full, pw);
        bulk_load(st + 2 * C12_X_BYTES + C12_W_BYTES, w1 + static_cast<size_t>(it) * C12_W_BYTES, C12_W_BYTES, full,
                  pw);
      }
    }
    __syncwarp();
  } else if (warp == 9) {  // exceptions in this CTA's rows and K range
    const int k_lo = ks0 * 128, k_hi = (ks0 + nk) * 128, e_per = 32 * slots;
    for (int i = lane; i < 8 * e_per; i += 32) {
      const int sl = i / e_per;  // local strip 0..7
      const size_t e = static_cast<size_t>(tile * 8 + sl) * e_per + (i % e_per);
      const int key = __ldg(exc_key + e), k = key & 0xffff;
      if (key < 0 || k < k_lo || k >= k_hi) continue;
      const int idx = atomicAdd(e_count, 1);
      if (idx >= emax) {
        atomicExch(err, 5);
        continue;
      }
      const float2 v = __ldg(exc_val + e);
      e_row[idx] = sl * 16 + (key >> 16);
      e_k[idx] = k;
      e_d[idx] = v.x - v.y;
    }
    __syncwarp();
    // Products, 8 exceptions x 4 tokens a lane per round (32 independent loads in flight).
    const int n = min(*reinterpret_cast<volatile int*>(e_count), emax);
    for (int e0 = 0; e0 < n; e0 += 8) {
      float xv[8][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int k = e_k[min(e0 + i, n - 1)];
#pragma unroll
        for (int j = 0; j < 4; ++j) xv[i][j] = __bfloat162float(x[static_cast<size_t>(lane + 32 * j) * K + k]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (e0 + i < n) {
          const float d = e_d[e0 + i];
#pragma unroll
          for (int j = 0; j < 4; ++j) e_pv[(e0 + i) * 128 + lane + 32 * j] = xv[i][j] * d;
        }
      }
    }
    named_arrive(2, 288);  // the list is complete: the consumers may add it
  } else {  // consumers
    const int wg = warp >> 2, w = warp & 3;
#pragma unroll
    for (int i = 0; i < NB / 2; ++i) acc[i] = 0.f;
    const uint64_t db0 = make_desc(ring);
    const uint32_t wofs = 2 * C12_X_BYTES + wg * C12_W_BYTES + (w * 6 * 32 + lane) * 16;
    // A wgmma owns its A registers until a wait retires it. Each stage runs as two halves of 4
    // k-steps (as moe_wg's batches): decode a half's A registers, fence, issue, commit, then wait
    // until one group is left, which retires the other half's previous wgmmas before its
    // registers are written again. The pins keep each decode before its fence.
    auto half = [&](int slot, const uint4* lr, const uint4* qr, int h) {
      uint32_t a[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int kk = 4 * h + j;
        const uint4& lv = lr[kk >> 1];
        c12_fragment((kk & 1) ? lv.z : lv.x, (kk & 1) ? lv.w : lv.y, component(qr[h], j), base2, a[j]);
#pragma unroll
        for (int r = 0; r < 4; ++r) pin_u(a[j][r]);
      }
      const uint64_t off = static_cast<uint64_t>(static_cast<uint32_t>(slot * C12_STAGE + h * C12_X_BYTES) >> 4);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_rs<NB>(acc, a[j], db0 + off + 2 * j);
      wg_commit();
      wg_wait<1>();
    };
    for (int it = 0; it < nk; ++it) {
      const int slot = it % STAGES;
      mbar_wait(full0 + 8 * slot, (it / STAGES) & 1, dead, err, 2);
      const uint4* blk = reinterpret_cast<const uint4*>(ring_g + slot * C12_STAGE + wofs);
      uint4 lr[4], qr[2];
#pragma unroll
      for (int j = 0; j < 4; ++j) lr[j] = blk[j * 32];
      qr[0] = blk[4 * 32];
      qr[1] = blk[5 * 32];
      half(slot, lr, qr, 0);  // its wait retired the previous stage's second half: that slot is free
      if (it > 0 && lane == 0) {
        const uint32_t bar = empty0 + 8 * ((it - 1) % STAGES);
        if (MC == 1) {
          mbar_arrive(bar);
        } else {
#pragma unroll
          for (int q = 0; q < MC; ++q) mbar_arrive_cluster(bar, static_cast<uint32_t>(q));
        }
      }
      half(slot, lr, qr, 1);
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NB / 2; ++i) pin(acc[i]);
    // Exceptions: rows r0 = 64 wg + 16 w + lane / 4 (registers 4f, 4f+1) and r0 + 8 (4f+2, 4f+3).
    named_sync(2, 288);
    const int n = min(*reinterpret_cast<volatile int*>(e_count), emax);
    const int r0 = wg * 64 + w * 16 + (lane >> 2), c0 = 2 * (lane & 3);
    for (int e = 0; e < n; ++e) {
      const int row = e_row[e];
      if (row != r0 && row != r0 + 8) continue;
      const float* pv = e_pv + e * 128 + c0;
      if (row == r0) {
#pragma unroll
        for (int f = 0; f < F4; ++f) {
          acc[4 * f] += pv[8 * f];
          acc[4 * f + 1] += pv[8 * f + 1];
        }
      } else {
#pragma unroll
        for (int f = 0; f < F4; ++f) {
          acc[4 * f + 2] += pv[8 * f];
          acc[4 * f + 3] += pv[8 * f + 1];
        }
      }
    }
  }

  if (mode < 3)  // every warp: mode 2's cluster barriers count them all
    epilogue<false, NB>(acc, out, ws, sem, err, ring_g, red_bar, N, S, split, tile, tile * 128, 0, tid, warp, lane, mode,
                        dead);
  if (MC > 1) cluster_sync();
#endif
}

template <int ST, int MC>
int launch_c12(const CUtensorMap& mx, const void* wb, const void* ek, const void* ev, const void* x, void* out,
               void* ws, void* sem, void* err, int N, int K, int S, int slots, int emax, uint32_t base2, int mode,
               int tiles, int cl, cudaStream_t st, int query) {
  const int smem = ST * C12_STAGE + ST * 16 + 32 + emax * (12 + 512) + 1024;
  if (smem > 232448) return 13;
  auto kern = gemm_c12_kernel<ST, MC>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return 30;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(tiles * S));
  cfg.blockDim = dim3(C12_THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = static_cast<unsigned>(cl);
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = cl > 1 ? 1 : 0;
  if (query) {
    cfg.numAttrs = 1;
    int n = -1;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
      (void)cudaGetLastError();
      return -2;
    }
    return n;
  }
  const cudaError_t e = cudaLaunchKernelEx(
      &cfg, kern, mx, static_cast<const uint8_t*>(wb), static_cast<const int*>(ek), static_cast<const float2*>(ev),
      static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(out), static_cast<float4*>(ws),
      static_cast<int*>(sem), static_cast<int*>(err), N, K, S, slots, emax, base2, mode);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 31;
  }
  return 0;
}

#endif  // OKC_GEMM_PROD

PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess)
      fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// A [rows, K] row-major BF16 matrix, loaded in boxes of {64, box_rows} with 128B swizzle.
int make_map(CUtensorMap* map, const void* ptr, uint64_t rows, uint64_t K, uint32_t box_rows) {
  auto fn = encode_fn();
  if (!fn) return 20;
  const cuuint64_t dims[2] = {K, rows};
  const cuuint64_t strides[1] = {K * 2};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(BK), box_rows};
  const cuuint32_t es[2] = {1, 1};
  const CUresult r = fn(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : 21;
}

template <bool XA, int NB, int ST>
constexpr int smem_bytes() {
  return ST * (A_BYTES + NB * BK * 2) + 2 * ST * 8 + 16 + 1024;
}

template <bool XA, int NB, int ST, int MC>
int launch(const CUtensorMap& ma, const CUtensorMap& mb, const void* wblk, void* out, void* ws, void* sem, void* err, int N, int KB,
           int S, int TA, int tiles, int mode, int cl, cudaStream_t st, int query) {
  constexpr int smem = smem_bytes<XA, NB, ST>();
  auto kern = gemm_kernel<XA, NB, ST, MC>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      (void)cudaGetLastError();  // not sticky: clear it so torch's next launch check doesn't see it
      return 30;
    }
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(tiles * S));
  cfg.blockDim = dim3(NTHREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = static_cast<unsigned>(cl);
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = cl > 1 ? 1 : 0;
  if (query) {  // how many clusters of cl fit at once (cudaOccupancyMaxActiveClusters)
    cfg.numAttrs = 1;
    int n = -1;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
      (void)cudaGetLastError();
      return -2;
    }
    return n;
  }
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, ma, mb, static_cast<const uint8_t*>(wblk),
                                           static_cast<__nv_bfloat16*>(out),
                                           static_cast<float4*>(ws), static_cast<int*>(sem), static_cast<int*>(err), N,
                                           KB, S, TA, mode);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 31;
  }
  return 0;
}

}  // namespace okc_gemm

using namespace okc_gemm;

// out[m, N] = x[m, K] @ w[N, K].T (BF16). xa: A = x (128-token blocks), B = w (nb-row blocks);
// else A = w (128-row blocks), B = x (nb-token blocks). split: K splits per tile; mode 0 (split 1),
// 1 (global workspace), 2 (cluster of split CTAs, DSMEM) or 3 (ablation: no epilogue). mc > 1:
// clusters of mc tiles share the x tile by TMA multicast (modes 0, 1, 3; x must be one tile).
// query > 0: return the max active clusters of size query instead of launching. 0 on success.
int64_t gemm_wg(int64_t x, int64_t w, int64_t wblk, int64_t out, int64_t ws, int64_t sem, int64_t err, int64_t stream,
                int64_t m, int64_t N, int64_t K, int64_t xa, int64_t nb, int64_t stages, int64_t split, int64_t mode,
                int64_t mc, int64_t query) {
  const int64_t rows_a = xa ? m : N, rows_b = xa ? N : m;
  if (rows_a % AROWS || rows_b % nb || K % BK) return 10;
  const int TA = static_cast<int>(rows_a / AROWS), tiles = TA * static_cast<int>(rows_b / nb);
  const int KB = static_cast<int>(K / BK);
  if (split < 1 || split > KB || (mode < 3 && (mode == 0) != (split == 1)) || (mode == 2 && split > 8)) return 11;
  if (mc > 1 && (mode == 2 || tiles % mc || (xa ? m != AROWS : m != nb))) return 12;
  CUtensorMap ma, mb;
  const uint32_t xbox = static_cast<uint32_t>((xa ? AROWS : nb) / mc);
  int rc = make_map(&ma, reinterpret_cast<const void*>(xa ? x : w), rows_a, K, xa ? xbox : AROWS);
  if (!rc) rc = make_map(&mb, reinterpret_cast<const void*>(xa ? w : x), rows_b, K, xa ? static_cast<uint32_t>(nb) : xbox);
  if (rc) return rc;
  const int cl = query ? static_cast<int>(query) : mode == 2 ? static_cast<int>(split) : static_cast<int>(mc);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  void* o = reinterpret_cast<void*>(out);
  void* wsp = reinterpret_cast<void*>(ws);
  void* sp = reinterpret_cast<void*>(sem);
  void* ep = reinterpret_cast<void*>(err);
#define OKC_CASE(XA, NB, ST, MC)                                                                              \
  if (xa == XA && nb == NB && stages == ST && mc == MC)                                                       \
    return launch<XA, NB, ST, MC>(ma, mb, reinterpret_cast<const void*>(wblk), o, wsp, sp, ep, static_cast<int>(N), KB, static_cast<int>(split), TA, \
                                  tiles, static_cast<int>(mode), cl, st, static_cast<int>(query));
#ifdef OKC_GEMM_PROD  // production build: only the configs template.py's table uses
  OKC_CASE(1, 64, 8, 1)
  OKC_CASE(1, 72, 8, 1)
#else
  OKC_CASE(1, 64, 8, 1)
  OKC_CASE(1, 64, 8, 2)
  OKC_CASE(1, 72, 8, 1)
  OKC_CASE(1, 72, 8, 2)
  OKC_CASE(1, 128, 6, 1)
  OKC_CASE(1, 128, 6, 2)
  OKC_CASE(1, 144, 6, 1)
  OKC_CASE(1, 144, 6, 2)
  OKC_CASE(1, 256, 4, 1)
  OKC_CASE(1, 256, 4, 2)
  OKC_CASE(0, 128, 6, 1)
  OKC_CASE(0, 128, 6, 2)
  OKC_CASE(0, 256, 4, 1)
  OKC_CASE(0, 256, 4, 2)
#endif
#undef OKC_CASE
  return 1;
}

#ifndef OKC_GEMM_PROD
// out[128, N] = x[128, K] @ W[N, K].T with W packed by repack_c12 (blk, exc_key, exc_val, slots,
// base). split / mode / mc as gemm_wg (mode 2: cluster of split CTAs; mc: x multicast across mc
// tiles); emax: room for this many exceptions per CTA (the most any (tile, split) has).
int64_t gemm_c12(int64_t x, int64_t wb, int64_t ek, int64_t ev, int64_t out, int64_t ws, int64_t sem, int64_t err,
                 int64_t stream, int64_t m, int64_t N, int64_t K, int64_t stages, int64_t split, int64_t mode,
                 int64_t mc, int64_t slots, int64_t emax, int64_t base, int64_t query) {
  if (m != 128 || N % 128 || K % 128) return 10;
  const int tiles = static_cast<int>(N / 128), KS = static_cast<int>(K / 128);
  if (split < 1 || split > KS || (mode != 3 && (mode == 0) != (split == 1)) || (mode == 2 && split > 8)) return 11;
  if (mc > 1 && (mode == 2 || tiles % mc)) return 12;
  CUtensorMap mx;
  const int rc = make_map(&mx, reinterpret_cast<const void*>(x), 128, static_cast<uint64_t>(K),
                          static_cast<uint32_t>(128 / mc));
  if (rc) return rc;
  const int cl = query ? static_cast<int>(query) : mode == 2 ? static_cast<int>(split) : static_cast<int>(mc);
  const uint32_t base2 = static_cast<uint32_t>(base) << 8 | static_cast<uint32_t>(base) << 24;
#define OKC_C12(ST, MC)                                                                                          \
  if (stages == ST && mc == MC)                                                                                  \
    return launch_c12<ST, MC>(mx, reinterpret_cast<const void*>(wb), reinterpret_cast<const void*>(ek),          \
                              reinterpret_cast<const void*>(ev), reinterpret_cast<const void*>(x),               \
                              reinterpret_cast<void*>(out), reinterpret_cast<void*>(ws), reinterpret_cast<void*>(sem), \
                              reinterpret_cast<void*>(err), static_cast<int>(N), static_cast<int>(K),            \
                              static_cast<int>(split), static_cast<int>(slots), static_cast<int>(emax), base2,  \
                              static_cast<int>(mode), tiles, cl, reinterpret_cast<cudaStream_t>(stream),         \
                              static_cast<int>(query));
  OKC_C12(3, 1)
  OKC_C12(3, 2)
#undef OKC_C12
  return 1;
}
#endif  // OKC_GEMM_PROD
"""

# ---- from rewrite/gemm_host.py

GEMM_WS_FLOATS = 8 * 2**20  # mode-1 split-K partials: tiles * split * nb * 128 floats at most

GEMM_SEM_COUNT = 4096       # two counters per output tile

_GEMM_EXT = []



# (layer, m) -> config for kernel_fn: ("wg", xa, nb, stages, split, mode, mc, blk) for gemm_wg, or
# ("cublas", variant); missing: cuBLAS as SGLang runs it (x @ W.T). From the H200 checks
# (465c76e8, 3c41ef82, ee15944d, 8e4f1299), judge µs vs today's cuBLAS:
#   qkv_gate m=128  X72s8k4gb: A = x (128 tokens), B = 72 weight rows, split-K 4 (global), blocked W
#                   15.62 / 16.01 (cuBLAS 16.83)
#   pooler m=128    X64s8k2db: B = 64 weight rows, split-K 2 over a cluster pair (DSMEM), blocked W
#                   22.53 / 22.25 (cuBLAS 25.22)
#   unpooler m=128  cuBLAS on W^T stored contiguous (NN kernel): bench 1.1-1.5 µs under x @ W.T in 4
#                   checks; judge 19.21 vs SGLang 20.03 (check 2bbf6427)
# (unpooler m=256 on W^T was neutral on the judge, 1.011x vs 1.013x: left on cuBLAS.)
_GEMM_CFG = {
    ("qkv_gate", 128): ("wg", 1, 72, 8, 4, 1, 1, 1),
    ("pooler", 128): ("wg", 1, 64, 8, 2, 2, 1, 1),
    ("unpooler", 128): ("cublas", "tc"),
}

_GEMM_SEL = dict(_GEMM_CFG)  # what kernel_fn uses; the sweep may replace entries with verified winners



def _gemm_ext(prod=False):
    """The gemm_wg extension. prod: only the configs _GEMM_CFG uses (OKC_GEMM_PROD; ~1 s of nvcc)."""
    if not _GEMM_EXT:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        decl = ("int64_t gemm_wg(int64_t x, int64_t w, int64_t wblk, int64_t out, int64_t ws, int64_t sem, int64_t err, "
                "int64_t stream, int64_t m, int64_t N, int64_t K, int64_t xa, int64_t nb, int64_t stages, "
                "int64_t split, int64_t mode, int64_t mc, int64_t query);\n"
                "int64_t gemm_c12(int64_t x, int64_t wb, int64_t ek, int64_t ev, int64_t out, int64_t ws, "
                "int64_t sem, int64_t err, int64_t stream, int64_t m, int64_t N, int64_t K, int64_t stages, "
                "int64_t split, int64_t mode, int64_t mc, int64_t slots, int64_t emax, int64_t base, int64_t query);")
        src = ("#define OKC_GEMM_PROD 1\n" if prod else "") + _GEMM_CU
        _GEMM_EXT.append(load_inline(name="okc_gemm_wg_prod_v1" if prod else "okc_gemm_wg_v6", cpp_sources=decl,
                                     cuda_sources=src, functions=["gemm_wg"] if prod else ["gemm_wg", "gemm_c12"],
                                     extra_cuda_cflags=["-O3", "-std=c++20"]))
    return _GEMM_EXT[0]



def _gemm_state(state, dev, prod=False):
    """Workspace, counters and the error flag for gemm_wg, the extension, and what _GEMM_SEL's
    configs read: blocked weight copies (blk) and W^T copies ("tc")."""
    state["gemm_ws"] = torch.empty(GEMM_WS_FLOATS, dtype=torch.float32, device=dev)
    state["gemm_sem"] = torch.zeros(GEMM_SEM_COUNT, dtype=torch.int32, device=dev)
    state["gemm_err"] = torch.zeros(1, dtype=torch.int32, device=dev)
    _gemm_ext(prod)
    for (layer, m), cfg in _GEMM_SEL.items():
        if cfg[0] == "wg" and cfg[7]:
            _wblk(state, layer, cfg[2] if cfg[1] else 128)
        if cfg == ("cublas", "tc") and "wt_" + layer not in state:
            state["wt_" + layer] = state[layer].t().contiguous()



def _ring_ok(ring, xa, nb, split, mode):
    """The split-K receive buffer and the BF16 staging tile fit in the drained ring."""
    f4 = nb // 8
    cnt = -(-f4 // split)
    rb = (split - 1) * cnt * 4096 if mode in (1, 2) else 0
    stg = 128 * 16 * (cnt | 1) if xa else 8 * cnt * 272
    return ((rb + 127) & ~127) + stg <= ring



def _wblk(state, layer, rb):
    """W [N, K] as [N/rb, K/64] contiguous tiles of rb rows x 64 k, each in the 128B-swizzled order
    TMA would land it in (16-byte chunk c of row r at chunk c ^ (r % 8)): a lossless relayout that
    lets gemm_wg stream a CTA's weights as one contiguous region with 1D bulk copies."""
    key = f"wblk_{layer}_{rb}"
    if key not in state:
        w = state[layer]
        n, k = w.shape
        t = w.view(n // rb, rb, k // 64, 8, 8).permute(0, 2, 1, 3, 4)  # [row block, k block, r, chunk, e]
        r = torch.arange(rb, device=w.device)
        src = torch.arange(8, device=w.device)[None, :] ^ (r % 8)[:, None]  # dest chunk c <- c ^ (r % 8)
        state[key] = t[:, :, r[:, None], src].contiguous()
    return state[key]



def _c12_emax(packed, n, k, split):
    """The most exceptions any (128-row tile, K split) of gemm_c12 has (its shared list's size)."""
    key = packed["exc_key"]
    if ("emax", split) not in packed:
        strip = torch.arange(key.shape[0], device=key.device)[:, None].expand_as(key)
        valid = key >= 0
        kst = (key & 0xFFFF)[valid] // 128
        ks = k // 128
        bounds = torch.tensor([j * ks // split for j in range(split + 1)], device=key.device)
        j = torch.searchsorted(bounds, kst, right=True) - 1
        cnt = torch.bincount((strip[valid] // 8) * split + j, minlength=(n // 128) * split)
        packed[("emax", split)] = max(1, int(cnt.max())) if cnt.numel() else 1
    return packed[("emax", split)]



def _gemm_c12(x, layer, n, state, cfg):
    """x [128, K] @ W[:n].T from the 12-bit copy state["c12g_" + layer]; cfg = (stages, split, mode, mc)."""
    m, k = x.shape
    stages, split, mode, mc = cfg
    packed = state["c12g_" + layer]
    emax = _c12_emax(packed, n, k, split)
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _gemm_ext().gemm_c12(x.data_ptr(), packed["blk"].data_ptr(), packed["exc_key"].data_ptr(),
                              packed["exc_val"].data_ptr(), out.data_ptr(), state["gemm_ws"].data_ptr(),
                              state["gemm_sem"].data_ptr(), state["gemm_err"].data_ptr(),
                              torch.cuda.current_stream().cuda_stream, m, n, k, stages, split, mode, mc,
                              packed["slots"], emax, packed["base"], 0)
    assert rc == 0, f"gemm_c12 rc={rc} for m={m} n={n} k={k} {cfg} emax={emax}"
    return out



def _gemm(x, w, n, state, cfg, query=0, wb=None):
    """x [m, K] @ w[:n].T with gemm_wg; cfg = (xa, nb, stages, split, mode, mc, blk); wb: w blocked by
    _wblk (rows nb if xa else 128), used when blk."""
    m, k = x.shape
    xa, nb, stages, split, mode, mc, blk = cfg
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = _gemm_ext().gemm_wg(x.data_ptr(), w.data_ptr(), wb.data_ptr() if blk else 0, out.data_ptr(),
                             state["gemm_ws"].data_ptr(),
                             state["gemm_sem"].data_ptr(), state["gemm_err"].data_ptr(),
                             torch.cuda.current_stream().cuda_stream, m, n, k, xa, nb, stages, split, mode, mc,
                             query)
    if query:
        return rc
    assert rc == 0, f"gemm_wg rc={rc} for m={m} n={n} k={k} {cfg}"
    return out



def _cublas(x, w, n, state, variant, layer):
    if variant == "lin":
        return torch.nn.functional.linear(x, w[:n])
    if variant == "tc":  # x @ (W.T stored contiguous): cuBLAS NN
        return torch.mm(x, state["wt_" + layer][:, :n])
    if variant == "wx":  # (W @ x.T).T, a transposed view
        return torch.mm(w[:n], x.t()).t()
    return x @ w[:n].T



def _gemm_run(x, layer, n, state, cfg):
    if cfg[0] == "wg":
        wb = _wblk(state, layer, cfg[2] if cfg[1] else 128) if cfg[7] else None
        return _gemm(x, state[layer], n, state, cfg[1:], wb=wb)
    if cfg[0] == "c12":
        return _gemm_c12(x, layer, n, state, cfg[1:])
    return _cublas(x, state[layer], n, state, cfg[1], layer)


# ---------------------------------------------------------------- 12-bit, 8 < m <= 32 (CUDA, H200)

# ---- from rewrite/stream_tc.cu
_STREAM_TC_CU = r"""// Skinny GEMM out[m, N] = x[m, K] @ W[N, K].T for 8 < m <= 32 on H200, "production-style": a CTA
// of G warpgroups (64 rows each) plus a producer warp streams 12-bit c12n weight blocks and x
// through a shared-memory ring and runs wgmma with both operands in shared memory.
//
// Why: the register-streaming stream_c12.cu wins at m <= 8 but not at 16/32 tokens, where its
// per-warp mma.sync (A from registers, B by ldmatrix) and its decode sit on every warp's critical
// path; production's Triton kernel (TMA ring, 4 warps, wgmma from shared memory) streams BF16 at
// ~3.6 TB/s there. This is that structure with 25% fewer bytes:
// - producer warp, lane 0: per stage one 1D bulk copy per 4-strip group of the c12n blocks (a
//   group-stage is 12 KB contiguous in repack_c12's layout) and two 128B-swizzled TMA boxes of x
//   ({64 k, NB rows}, rows past m zero-filled), all on the slot's "full" mbarrier;
// - consumer warp w of a warpgroup decodes its strip (16 rows) of the stage from shared memory
//   (decode_c12n, 7 SASS a k-step) and stores the BF16 values, still scaled by 2^(2 (B - base)),
//   into a double-buffered tile in wgmma's K-major 128B-swizzled layout; exceptions are fixed in
//   that tile (their exact values, pre-scaled and checked exact on the host, exc_sb), so nothing is
//   patched afterwards;
// - proxy fence + warpgroup barrier, then 8 wgmma.m64nNBk16 a stage (A = the decoded tile, B = the x
//   slot), committed as one group; wait_group 1 retires the previous stage's group, which frees its
//   decoded buffer and its ring slot (one arrive a warp on "empty");
// - split-K CTAs reduce in the same launch: workspace + counter (cl 0) or a thread block cluster
//   pushing slices with st.async (cl 2), as stream_c12.cu.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define DEV __device__ __forceinline__

namespace okc_tc {

DEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV uint32_t component(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

DEV void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
// Waits are bounded (as in gemm_wg.cu): past TIMEOUT cycles the thread records `code` in *err, marks
// itself dead and stops waiting, so a protocol bug ends the launch with a flagged wrong result
// instead of a hung GPU.
constexpr long long TIMEOUT = 400000000LL;
DEV bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
DEV bool mbar_try_wait0_cluster(uint32_t bar) {  // a barrier completed by other CTAs' st.async
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar)
      : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity, bool& dead, int* err, int code) {
  if (dead || mbar_try_wait(bar, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try_wait(bar, parity)) {
    if (clock64() - t0 > TIMEOUT) {
      dead = true;
      atomicExch(err, code);
      return;
    }
  }
}
DEV void mbar_wait0_cluster(uint32_t bar, bool& dead, int* err, int code) {
  if (dead || mbar_try_wait0_cluster(bar)) return;
  const long long t0 = clock64();
  while (!mbar_try_wait0_cluster(bar)) {
    if (clock64() - t0 > TIMEOUT) {
      dead = true;
      atomicExch(err, code);
      return;
    }
  }
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_load_2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// The same two with an L2 cache policy (createpolicy): weights evict_first, x evict_last (flags & 1).
DEV void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_load_2d_hint(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], %5;\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
DEV uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
DEV void tma_prefetch_desc(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}
DEV void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void proxy_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
DEV uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
DEV int atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
DEV void ldsm_x4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}
DEV void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(addr), "r"(v) : "memory"); }
DEV void sts16(uint32_t addr, uint16_t v) { asm volatile("st.shared.b16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory"); }

// (wgmma exists on sm_90a only; nvcc -arch=sm_90a also emits compute_90 PTX, where these trap.)
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WG(...) asm volatile(__VA_ARGS__)
#else
#define OKC_WG(...) __trap()
#endif
DEV void wg_fence() { OKC_WG("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { OKC_WG("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
DEV void wg_wait() { OKC_WG("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// K-major 128B-swizzled tile (rows of 64 k = 128 bytes, 8-row atoms 1024 bytes apart): start >> 4,
// LBO 1 (unused), SBO 1024 >> 4, layout 1. A k-step's 16 k are 32 bytes on in the row.
DEV uint64_t sw128_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int N>
DEV void wgmma_ss(float* d, uint64_t da, uint64_t db);
template <>
DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db) {
  OKC_WG(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}
template <>
DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db) {
  OKC_WG(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}

// The c12n decode of stream_c12.cu (repack_c12n's nibble order): one k-step's A fragment, values
// scaled by 2^(2 (B - base)).
DEV void decode_c12n(uint32_t l0, uint32_t l1, uint32_t q, uint32_t rb, uint32_t* a) {
  const uint32_t ha = (q & 0x87878787u) | rb;
  const uint32_t hb = (__funnelshift_r(q, q, 4) & 0x87878787u) | rb;
  a[0] = __byte_perm(l0, ha, 0x5140);
  a[1] = __byte_perm(l0, hb, 0x5342);
  a[2] = __byte_perm(l1, ha, 0x7160);
  a[3] = __byte_perm(l1, hb, 0x7362);
}

// Shared memory (base 1024-aligned): R ring slots of [x: KS x 2 boxes of NB x 128 B | W: G SPW groups
// x KS x 12 KB], 2 x G decoded tiles of 16 KB (64 rows x 128 k BF16, two 64-k blocks; MODE 0 / 2 / 3
// only), full[R] and empty[R] mbarriers, the push barrier, the push buffer (cl 2: 4G x SPW x 32 x NV
// floats). A ring stage is KS x 128 k (KS 128-k sub-stages: one bulk copy of KS x 12 KB a group,
// consecutive in repack_c12's layout, and 2 KS x boxes).
// MODE 0: wgmma from the decoded tile (above). MODE 1: each consumer warp's decoded fragments go
// straight to mma.sync (A from registers, B by ldmatrix from the swizzled x slot), exceptions are
// patched from the slot (x * (exact - decoded)), and a warp frees the slot as soon as it has read it:
// no decoded tile, proxy fence or warpgroup barrier. MODE 4: MODE 1 with two strips a warp (a
// warpgroup covers two groups, 128 rows), so each ldmatrix'd x fragment feeds twice the MMAs. MODE 7:
// MODE 1 loading the words, every x fragment and the exceptions of its sub-stage first and freeing the
// slot before decoding and the MMAs (a slot is held for its loads only).
// Diagnostics (garbage output): MODE 2 = MODE 0 with the words stored undecoded; MODE 3 / 5 =
// consumers that only wait for each slot and free it (the ring's streaming rate) with MODE 0's / 1's
// shared memory; MODE 6 = MODE 5 without the epilogue (no split-K reduction, no stores).
// flags & 1: L2 policies on the copies (weights evict_first, x evict_last).
// TM teams (MODE 1 / 5 / 6): TM x G warpgroups, team t taking sub-stages t KS / TM .. of every slot
// for the same rows (an in-CTA split-K, reduced through shared memory after the loop), so fewer CTAs
// need the cross-CTA split-K and its tail.
template <int NB, int G, int R, int KS, int MODE, int TM>
__global__ void __launch_bounds__(G * TM * (MODE == 16 ? 64 : 128) + 32, 1)
tc_kernel(const uint8_t* __restrict__ wq,        // repack_c12n blocks [S/4, T/8, 4, 6, 32, 16 B]
          const int* __restrict__ exc_key,       // [S, 32 slots]: row in strip << 16 | k, -1 empty
          const int* __restrict__ exc_sb,        // [S, 8, 32]: tc_exc_sb's per-lane table (lean modes)
          const float2* __restrict__ exc_val,    // [S, 32 slots]: (exact, decoded) (MODE 1 / 4)
          __nv_bfloat16* __restrict__ out,       // [m, N]
          float* __restrict__ work, int* __restrict__ sem, int* __restrict__ err, int m, int K, int N, int split,
          uint32_t rb, float scale, int slots, int cl, int flags, const __grid_constant__ CUtensorMap tmx) {
  // MODE 11..15: the lean MMA path (one warp-uniform exception test a sub-stage, two accumulator sets);
  // 12 = 11 with teams owning whole slots; 13 / 14 / 15 = 11 without exceptions / HMMA / decode + HMMA
  // MODE 16 = 12 on half groups: a CTA (team) covers 2 strips (32 rows), each sub-stage's 6 KB of them
  constexpr bool HALF = MODE == 16;
  constexpr bool LEAN = MODE >= 11, SLOT_TEAMS = MODE == 12 || HALF, NO_EXC = MODE == 13 || MODE == 15,
                 NO_MMA = MODE == 14 || MODE == 15, NO_DEC = MODE == 15;
  // The lean modes' exceptions (FIX): each lane holds its own (exc_sb = tc_exc_sb's per-lane table: k |
  // (row >= 8) << 14 | exact BF16 x 2^(2 (B - base)) << 16, sorted by k, 0xFFFFFFFF none) and writes the
  // exact value into its decoded A fragment before the MMA: no x reads, shuffles or FMAs.
  constexpr bool FIX = LEAN && !NO_EXC;
  constexpr bool MMA = MODE == 1 || MODE == 4 || MODE == 5 || MODE == 6 || MODE == 7 || LEAN;  // no decoded tile
  constexpr bool EARLY = MODE == 7;  // MODE 1 freeing each slot before its MMAs
  constexpr bool WAIT_ONLY = MODE == 3 || MODE == 5 || MODE == 6;
  constexpr int SPW = MODE == 4 ? 2 : 1;  // strips a consumer warp
  static_assert((KS == 1 && TM == 1) || MMA, "the decoded-tile modes take one 128-k sub-stage a slot");
  static_assert(MODE != 0, "MODE 0 read exc_sb's old layout (exact values per slot); it is gone");
  static_assert((SLOT_TEAMS ? R % TM : KS % TM) == 0 && (TM == 1 || SPW == 1),
                "each team takes KS / TM sub-stages of every slot (or, SLOT_TEAMS, every TM-th slot)");
  static_assert(!EARLY || KS == TM, "MODE 7 holds one sub-stage a warp in registers");
  // NCW consumer warps (TM teams of G warpgroups), NPW of them (team 0) finish; NGR 4-strip groups a CTA
  static_assert(!HALF || G == 1, "half groups: one a CTA");
  constexpr int WPT = HALF ? 2 : 4, WST = HALF ? 6144 : 12288;  // warps (strips) a team-group, their bytes a stage
  constexpr int NT = NB / 8, NV = NT * 4, NCW = G * TM * WPT, NPW = G * WPT, NGR = G * SPW,
                KPT = SLOT_TEAMS ? KS : KS / TM;
  constexpr int XB = NB * 256, XBS = KS * XB, WGS = KS * WST, SLOTB = XBS + NGR * WGS, DT = 16384;
  static_assert(SLOTB % 1024 == 0 && (TM - 1) * NPW * NV * 32 * 4 <= R * SLOTB, "");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_addr(smem_raw);
  const uint32_t pad = (1024u - (sraw & 1023u)) & 1023u, sb = sraw + pad;
  uint8_t* smem = smem_raw + pad;
  const uint32_t ring = sb, dec = sb + R * SLOTB, bars = dec + (MMA ? 0 : 2 * G * DT), full_b = bars,
                 empty_b = bars + R * 8;
  const uint32_t rbar = bars + 2 * R * 8, rbuf = rbar + 16;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cs = blockIdx.x % split, gc = blockIdx.x / split;  // K chunk, row block (64 NGR rows)
  // ring stages of KS x 128 k: n_all in all, this CTA's s0 .. s0 + n_stc - 1
  const int T = K >> 4, n_all = K / (128 * KS), s0 = cs * n_all / split, n_stc = (cs + 1) * n_all / split - s0;
  const bool push = cl == 2 && split > 1;
  bool dead = false;

  if (tid == 0) {
    for (int i = 0; i < R; i++) {
      mbar_init(full_b + i * 8, 1);
      mbar_init(empty_b + i * 8, SLOT_TEAMS ? NPW : NCW);  // one arrive a warp that reads the slot
    }
    if (push) {
      mbar_init(rbar, 1);
      mbar_expect_tx(rbar, SPW * NPW * NV * 4 * (32 - 32 / split));  // (a lane's own partial stays in registers)
    }
    mbar_init_fence();
  }
  if (warp == NCW && lane == 0) tma_prefetch_desc(&tmx);
  __syncthreads();
  if (push) cluster_arrive_relaxed();

  if (warp == NCW) {  // producer
    if (lane == 0) {
      const bool hint = flags & 1;
      uint64_t pol_w = 0, pol_x = 0;
      if (hint) {
        pol_w = policy_evict_first();
        pol_x = policy_evict_last();
      }
      for (int s = 0; s < n_stc; s++) {
        const int slot = s % R;
        if (s >= R) mbar_wait(empty_b + slot * 8, ((s / R) - 1) & 1, dead, err, 1);
        const uint32_t fb = full_b + slot * 8, sa = ring + slot * SLOTB;
        const int st = (s0 + s) * KS;  // first 128-k stage of this ring stage
        mbar_expect_tx(fb, SLOTB);
#pragma unroll
        for (int u = 0; u < KS; u++) {
          if (hint) {
            tma_load_2d_hint(sa + u * XB, &tmx, fb, (st + u) * 128, 0, pol_x);
            tma_load_2d_hint(sa + u * XB + NB * 128, &tmx, fb, (st + u) * 128 + 64, 0, pol_x);
          } else {
            tma_load_2d(sa + u * XB, &tmx, fb, (st + u) * 128, 0);
            tma_load_2d(sa + u * XB + NB * 128, &tmx, fb, (st + u) * 128 + 64, 0);
          }
        }
        if constexpr (HALF) {  // half group gc: strips 2 (gc & 1) .. of group gc >> 1, 6 KB a 128-k stage
#pragma unroll
          for (int u = 0; u < KS; u++) {
            const uint8_t* src = wq + (static_cast<size_t>(gc >> 1) * (T >> 3) + st + u) * 12288 + (gc & 1) * 6144;
            if (hint) bulk_g2s_hint(sa + XBS + u * 6144, src, 6144, fb, pol_w);
            else bulk_g2s(sa + XBS + u * 6144, src, 6144, fb);
          }
          continue;
        }
#pragma unroll
        for (int gi = 0; gi < NGR; gi++) {
          const uint8_t* src = wq + (static_cast<size_t>(gc * NGR + gi) * (T >> 3) + st) * 12288;
          if (hint) bulk_g2s_hint(sa + XBS + gi * WGS, src, WGS, fb, pol_w);
          else bulk_g2s(sa + XBS + gi * WGS, src, WGS, fb);
        }
      }
    }
    __syncwarp();
    if (push) cluster_wait();
    return;
  }

  // Consumer: warpgroup gi, warp w of it = strip w of groups gc NGR + gi SPW + h; lane's A-fragment
  // rows r0, r0 + 8 and k pair c0 of each 16-k step.
  const int tm = warp / NPW, gi = (warp / WPT) % G, w = warp % WPT;  // team, warpgroup, warp in it
  int strip[SPW];
#pragma unroll
  for (int h = 0; h < SPW; h++) strip[h] = HALF ? (gc >> 1) * 4 + (gc & 1) * 2 + w : (gc * NGR + gi * SPW + h) * 4 + w;
  const int r0 = lane >> 2, c0 = (lane & 3) * 2;
  // Where this lane stores chunk c of a 128-byte row (swizzle: chunk c ^ (row & 7), row & 7 = r0).
  uint32_t st_c[8];
#pragma unroll
  for (int c = 0; c < 8; c++) st_c[c] = (16 * w + r0) * 128 + ((c ^ r0) << 4) + c0 * 2;
  int ekey[SPW][4], esb[4];
  float2 eval[SPW][4];
#pragma unroll
  for (int h = 0; h < SPW; h++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      ekey[h][j] = -1;
      if (h == 0) esb[j] = 0;
      eval[h][j] = make_float2(0.f, 0.f);
      if (!WAIT_ONLY && !FIX && j < slots) {
        const size_t e = static_cast<size_t>(strip[h]) * (32 * slots) + 32 * j + lane;
        ekey[h][j] = __ldg(exc_key + e);
        if (MMA) eval[h][j] = __ldg(exc_val + e);
        else esb[j] = __ldg(exc_sb + e);
      }
    }
  float acc[SPW][NV], acc2[NV];  // acc2: the lean path's odd k-steps (halves the HMMA dependency chain)
#pragma unroll
  for (int h = 0; h < SPW; h++)
#pragma unroll
    for (int v = 0; v < NV; v++) acc[h][v] = 0.f;
#pragma unroll
  for (int v = 0; v < NV; v++) acc2[v] = 0.f;
  unsigned iacc = 0;  // (MODE 14 / 15: what stands in for the HMMAs)
  // Lean path: bit q of emask = some lane of the warp has an exception in 128-k stage q (K <= 8192).
  unsigned long long emask = 0;
  if constexpr (LEAN && !NO_EXC && !FIX) {
    unsigned long long em = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (ekey[0][j] >= 0) em |= 1ull << (((ekey[0][j] & 0xffff) >> 7) & 63);
    const unsigned lo = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(em));
    const unsigned hi = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(em >> 32));
    emask = (static_cast<unsigned long long>(hi) << 32) | lo;
  }
  uint32_t le[8];  // FIX: this lane's next exceptions (exc_sb's lane table), le[0] first; 0xFFFFFFFF none
  auto le_shift = [&]() {
#pragma unroll
    for (int q = 0; q < 7; q++) le[q] = le[q + 1];
    le[7] = 0xFFFFFFFFu;
  };
  if constexpr (FIX) {
    const uint32_t* lt = reinterpret_cast<const uint32_t*>(exc_sb) + static_cast<size_t>(strip[0]) * 8 * 32 + lane;
#pragma unroll
    for (int q = 0; q < 8; q++) le[q] = __ldg(lt + q * 32);
    while ((le[0] & 0x3FFFu) < static_cast<uint32_t>(s0 * KS * 128)) le_shift();  // before this CTA's K range
  }
  // MODE 1 / 4: ldmatrix rows. Matrix l / 8 of an x4 = (token group 2 i + l / 16, k half (l / 8) & 1);
  // token t = 8 (l / 16) + (l & 7) (+16 for the second x4 at NB = 32), whose 128-byte row in a
  // 64-k block holds chunk c at (c ^ (t & 7)) * 16: xq[q] = that offset for c = 2 q + half.
  const int xt = ((lane >> 4) << 3) + (lane & 7), xh = (lane >> 3) & 1;
  uint32_t xq[4];
#pragma unroll
  for (int q = 0; q < 4; q++) xq[q] = xt * 128 + (((2 * q + xh) ^ (lane & 7)) << 4);
  const float inv_scale = 1.f / scale;

  // A sub-stage's exceptions (MODE 1 / 4 / 7), one at a time across the warp: acc += x (exact - decoded)
  // / scale, x read from the slot (so before the warp frees it).
  int slot = 0, s = 0;
  auto patch_exc = [&](int u) {
    const int sk0 = ((s0 + s) * KS + u) * 128;
#pragma unroll
    for (int h = 0; h < SPW; h++) {
      unsigned hm[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        hm[j] = __ballot_sync(0xffffffffu, ekey[h][j] >= 0 && static_cast<unsigned>((ekey[h][j] & 0xffff) - sk0) < 128u);
      while (hm[0] | hm[1] | hm[2] | hm[3]) {
        const int j = hm[0] ? 0 : hm[1] ? 1 : hm[2] ? 2 : 3;
        const unsigned mj = j == 0 ? hm[0] : j == 1 ? hm[1] : j == 2 ? hm[2] : hm[3];
        const int src = __ffs(mj) - 1;
        if (j == 0) hm[0] &= mj - 1; else if (j == 1) hm[1] &= mj - 1; else if (j == 2) hm[2] &= mj - 1; else hm[3] &= mj - 1;
        const int key = j == 0 ? ekey[h][0] : j == 1 ? ekey[h][1] : j == 2 ? ekey[h][2] : ekey[h][3];
        const float2 ev = j == 0 ? eval[h][0] : j == 1 ? eval[h][1] : j == 2 ? eval[h][2] : eval[h][3];
        const int hk = __shfl_sync(0xffffffffu, key, src);
        const float ex = __shfl_sync(0xffffffffu, ev.x, src), de = __shfl_sync(0xffffffffu, ev.y, src);
        const int r = hk >> 16, kr = (hk & 0xffff) - sk0;
        if ((r & 7) == r0) {
#pragma unroll
          for (int jt = 0; jt < NT; jt++)
#pragma unroll
            for (int cc = 0; cc < 2; cc++) {
              const int t = jt * 8 + c0 + cc;
              const uint8_t* px = smem + slot * SLOTB + u * XB + (kr >> 6) * (NB * 128) + t * 128 +
                                  ((((kr >> 3) & 7) ^ (t & 7)) << 4) + (kr & 7) * 2;
              const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(px));
              const float dv = (xv * ex - xv * de) * inv_scale;
              acc[h][jt * 4 + cc] += r < 8 ? dv : 0.f;
              acc[h][jt * 4 + 2 + cc] += r < 8 ? 0.f : dv;
            }
        }
      }
    }
  };
  for (s = SLOT_TEAMS ? tm : 0; s < n_stc; s += SLOT_TEAMS ? TM : 1) {
    slot = s % R;
    mbar_wait(full_b + slot * 8, (s / R) & 1, dead, err, 2);
    if constexpr (WAIT_ONLY) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + slot * 8);
      continue;
    }
    const uint32_t sa = ring + slot * SLOTB, dt = dec + ((s & 1) * G + gi) * DT;
    const uint8_t* pw = smem + slot * SLOTB + XBS + gi * SPW * WGS + w * 3072 + lane * 16;
    if constexpr (EARLY) {  // MODE 7: words, every x fragment and the exceptions first, free the slot, then compute
      const int u = tm;  // (KPT == 1)
      uint4 wv[6];
#pragma unroll
      for (int j = 0; j < 6; j++) wv[j] = *reinterpret_cast<const uint4*>(pw + u * 12288 + j * 512);
      uint32_t bx[8][NT][2];
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        const uint32_t xa = sa + u * XB + (kk >> 2) * (NB * 128) + xq[kk & 3];
#pragma unroll
        for (int i = 0; i < NT / 2; i++) {
          uint32_t r[4];
          ldsm_x4(xa + i * 16 * 128, r);
          bx[kk][2 * i][0] = r[0]; bx[kk][2 * i][1] = r[1]; bx[kk][2 * i + 1][0] = r[2]; bx[kk][2 * i + 1][1] = r[3];
        }
      }
      patch_exc(u);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + slot * 8);  // the slot is in registers
      // (a branch, so ptxas can't sink the arrive below the MMAs; a timed-out warp skips the math)
      if (__any_sync(0xffffffffu, dead)) continue;
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        uint32_t a[4];
        const uint4& l = wv[kk >> 1];
        decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(wv[4 + (kk >> 2)], kk & 3), rb, a);
#pragma unroll
        for (int j = 0; j < NT; j++) mma16816(&acc[0][j * 4], a, bx[kk][j]);
      }
      continue;
    } else if constexpr (LEAN) {
#pragma unroll
      for (int uu = 0; uu < KPT; uu++) {  // this team's 128-k sub-stages u
        const int u = SLOT_TEAMS ? uu : tm * KPT + uu;
        uint4 wv[6];
#pragma unroll
        for (int j = 0; j < 6; j++) wv[j] = *reinterpret_cast<const uint4*>(pw + u * WST + j * 512);
        const uint32_t k0 = static_cast<uint32_t>(((s0 + s) * KS + u) * 128);
        bool hit = false;  // (warp-uniform) some lane has an exception at or before this sub-stage's end
        if constexpr (FIX) {
          hit = __any_sync(0xffffffffu, (le[0] & 0x3FFFu) < k0 + 128);
          if (hit)
            while ((le[0] & 0x3FFFu) < k0) le_shift();  // other teams' sub-stages
        }
        // the 8 k-steps; PATCH: this sub-stage holds exceptions (a separate copy keeps the common path clean)
        auto ksteps = [&](auto patch_tag) {
          constexpr bool PATCH = decltype(patch_tag)::value;
  #pragma unroll
          for (int kk = 0; kk < 8; kk++) {
            uint32_t bq[NT][2];
            const uint32_t xa = sa + u * XB + (kk >> 2) * (NB * 128) + xq[kk & 3];
  #pragma unroll
            for (int i = 0; i < NT / 2; i++) {
              uint32_t r[4];
              ldsm_x4(xa + i * 16 * 128, r);
              bq[2 * i][0] = r[0]; bq[2 * i][1] = r[1]; bq[2 * i + 1][0] = r[2]; bq[2 * i + 1][1] = r[3];
            }
            uint32_t a[4];
            const uint4& l = wv[kk >> 1];
            if constexpr (NO_DEC) {
              a[0] = (kk & 1) ? l.z : l.x;
              a[1] = (kk & 1) ? l.w : l.y;
              a[2] = component(wv[4 + (kk >> 2)], kk & 3);
              a[3] = a[0];
            } else {
              decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(wv[4 + (kk >> 2)], kk & 3), rb, a);
            }
            if constexpr (PATCH) {
              {  // this lane's exceptions in k-step kk: their exact values over the decoded ones
                while ((le[0] & 0x3FFFu) < k0 + 16 * kk + 16) {
                  const uint32_t e = le[0], v = e >> 16;
                  const int reg = static_cast<int>((e >> 14) & 1u) + ((e & 8u) ? 2 : 0);
  #pragma unroll
                  for (int i = 0; i < 4; i++)
                    if (reg == i) a[i] = (e & 1u) ? __byte_perm(a[i], v, 0x5410) : __byte_perm(a[i], v, 0x3254);
                  le_shift();
                }
              }
            }
  #pragma unroll
            for (int j = 0; j < NT; j++) {
              if constexpr (NO_MMA) iacc ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ bq[j][0] ^ bq[j][1];
              else mma16816((kk & 1) ? &acc2[j * 4] : &acc[0][j * 4], a, bq[j]);
            }
          }
        };
        if (hit) ksteps(std::true_type{});
        else ksteps(std::false_type{});
        if constexpr (!NO_EXC && !FIX) {
          if ((emask >> (((s0 + s) * KS + u) & 63)) & 1) patch_exc(u);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + slot * 8);  // this warp has read the slot
      continue;
    } else if constexpr (MMA) {
#pragma unroll
      for (int uu = 0; uu < KPT; uu++) {  // this team's 128-k sub-stages u: x at sa + u XB, words at pw + u 12 KB
        const int u = tm * KPT + uu;
        uint4 wv[SPW][6];
#pragma unroll
        for (int h = 0; h < SPW; h++)
#pragma unroll
          for (int j = 0; j < 6; j++) wv[h][j] = *reinterpret_cast<const uint4*>(pw + h * WGS + u * 12288 + j * 512);
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
          uint32_t bq[NT][2];
          const uint32_t xa = sa + u * XB + (kk >> 2) * (NB * 128) + xq[kk & 3];
#pragma unroll
          for (int i = 0; i < NT / 2; i++) {  // token groups 2i, 2i + 1
            uint32_t r[4];
            ldsm_x4(xa + i * 16 * 128, r);
            bq[2 * i][0] = r[0]; bq[2 * i][1] = r[1]; bq[2 * i + 1][0] = r[2]; bq[2 * i + 1][1] = r[3];
          }
#pragma unroll
          for (int h = 0; h < SPW; h++) {
            uint32_t a[4];
            const uint4& l = wv[h][kk >> 1];
            decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(wv[h][4 + (kk >> 2)], kk & 3), rb, a);
#pragma unroll
            for (int j = 0; j < NT; j++) mma16816(&acc[h][j * 4], a, bq[j]);
          }
        }
        patch_exc(u);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + slot * 8);  // this warp has read the slot
      continue;
    }
    uint4 wv[6];
#pragma unroll
    for (int j = 0; j < 6; j++) wv[j] = *reinterpret_cast<const uint4*>(pw + j * 512);
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      uint32_t a[4];
      const uint4& l = wv[kk >> 1];
      if constexpr (MODE == 2) {
        a[0] = (kk & 1) ? l.z : l.x;
        a[1] = (kk & 1) ? l.w : l.y;
        a[2] = component(wv[4 + (kk >> 2)], kk & 3);
        a[3] = a[0] ^ a[2];
      } else {
        decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, component(wv[4 + (kk >> 2)], kk & 3), rb, a);
      }
      const uint32_t base = dt + (kk >> 2) * 8192, c = 2 * (kk & 3);
      sts32(base + st_c[c], a[0]);
      sts32(base + st_c[c] + 8 * 128, a[1]);
      sts32(base + st_c[c + 1], a[2]);
      sts32(base + st_c[c + 1] + 8 * 128, a[3]);
    }
    {  // this stage's exceptions: their exact (pre-scaled) values over the decoded ones
      const int sk0 = (s0 + s) * 128;
      unsigned hm[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        hm[j] = __ballot_sync(0xffffffffu, ekey[0][j] >= 0 && static_cast<unsigned>((ekey[0][j] & 0xffff) - sk0) < 128u);
      if (hm[0] | hm[1] | hm[2] | hm[3]) {
        __syncwarp();  // the warp's stores are done
#pragma unroll
        for (int j = 0; j < 4; j++)
          if (hm[j] >> lane & 1) {
            const int r = ekey[0][j] >> 16, kr = (ekey[0][j] & 0xffff) - sk0, row = 16 * w + r;
            sts16(dt + (kr >> 6) * 8192 + row * 128 + ((((kr >> 3) & 7) ^ (row & 7)) << 4) + (kr & 7) * 2,
                  static_cast<uint16_t>(esb[j]));
          }
      }
    }
    proxy_fence_async();          // generic stores before the wgmmas' (async proxy) reads
    named_bar_sync(1 + gi, 128);  // the warpgroup's 64 rows are in
    wg_fence();
    // (descriptor start fields are address >> 4: a k-step's offset is a constant add)
    const uint64_t da = sw128_desc(dt), dbx = sw128_desc(sa);
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wgmma_ss<NB>(acc[0], da + (((kk >> 2) * 8192 + (kk & 3) * 32) >> 4), dbx + (((kk >> 2) * (NB * 128) + (kk & 3) * 32) >> 4));
    wg_commit();
    wg_wait<1>();  // the previous stage's group is done: its decoded buffer and ring slot are free
    if (s > 0) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_b + ((s - 1) % R) * 8);
    }
  }
  if constexpr (MODE == 0 || MODE == 2) wg_wait<0>();
  if constexpr (MODE == 6) {  // no epilogue (a cluster's CTAs still meet before exiting)
    if (push) cluster_wait();
    return;
  }
  if constexpr (LEAN) {
#pragma unroll
    for (int v = 0; v < NV; v++) acc[0][v] += acc2[v];
    if constexpr (NO_MMA) acc[0][0] += static_cast<float>(iacc & 1u);
  }
  if constexpr (TM > 1) {  // teams 1.. hand their partials to team 0 through the (now idle) ring
    named_bar_sync(15, NCW * 32);  // every consumer is past its last slot (and every copy has landed)
    float* red = reinterpret_cast<float*>(smem);
    if (tm > 0) {
#pragma unroll
      for (int v = 0; v < NV; v++) red[(((tm - 1) * NPW + warp % NPW) * NV + v) * 32 + lane] = acc[0][v];
    }
    named_bar_sync(15, NCW * 32);
    if (tm > 0) {
      if (push) cluster_wait();
      return;
    }
#pragma unroll
    for (int t = 1; t < TM; t++)
#pragma unroll
      for (int v = 0; v < NV; v++) acc[0][v] += red[(((t - 1) * NPW + warp) * NV + v) * 32 + lane];
  }

  float res[SPW][NV];
#pragma unroll
  for (int h = 0; h < SPW; h++)
#pragma unroll
    for (int v = 0; v < NV; v++) res[h][v] = acc[h][v] * scale;
  bool mine[SPW];  // this warp stores strip h
#pragma unroll
  for (int h = 0; h < SPW; h++) mine[h] = true;

  if (push) {  // lane l's partials go to cluster CTA l / (32 / split), which sums and stores them
    cluster_wait();
    const int lpc = 32 / split, me = static_cast<int>(cluster_rank()), q = lane / lpc;
    if (q != me) {
#pragma unroll
      for (int h = 0; h < SPW; h++) {
        const uint32_t dst = rbuf + (((me * NPW + warp) * SPW + h) * lpc + lane % lpc) * NV * 4;
#pragma unroll
        for (int v = 0; v < NV; v += 4)
          st_async_v4(mapa(dst + v * 4, q), res[h][v], res[h][v + 1], res[h][v + 2], res[h][v + 3], mapa(rbar, q));
      }
      return;
    }
    mbar_wait0_cluster(rbar, dead, err, 3);
#pragma unroll
    for (int h = 0; h < SPW; h++) {
      float own[NV];
#pragma unroll
      for (int v = 0; v < NV; v++) {
        own[v] = res[h][v];
        res[h][v] = 0.f;
      }
      for (int r = 0; r < split; r++) {  // (in rank order, as before)
        const float* src = reinterpret_cast<const float*>(smem + (rbuf - sb)) +
                           (((r * NPW + warp) * SPW + h) * lpc + lane % lpc) * NV;
#pragma unroll
        for (int v = 0; v < NV; v++) res[h][v] += r == me ? own[v] : src[v];
      }
    }
  } else if (split > 1) {  // the CTAs of a strip meet in `work`; the last warp to arrive finishes
#pragma unroll
    for (int h = 0; h < SPW; h++) {
      float* wt = work + static_cast<size_t>(strip[h]) * split * NV * 32;
#pragma unroll
      for (int v = 0; v < NV; v++) wt[(cs * NV + v) * 32 + lane] = res[h][v];
      __syncwarp();
      int arrived = 0;
      if (lane == 0) arrived = atom_add_acq_rel(sem + strip[h], 1);
      arrived = __shfl_sync(0xffffffffu, arrived, 0);
      mine[h] = arrived == split - 1;
      if (mine[h]) {
        __syncwarp();
#pragma unroll
        for (int v = 0; v < NV; v++) res[h][v] = 0.f;
        for (int c = 0; c < split; c++) {
#pragma unroll
          for (int v = 0; v < NV; v++) res[h][v] += __ldcg(wt + (c * NV + v) * 32 + lane);
        }
        if (lane == 0) atomicExch(sem + strip[h], 0);  // ready for the next call
      }
    }
  }

  // D fragment (per 8 tokens j): rows r0, r0 + 8 of the strip, tokens 8 j + c0 + {0, 1}.
#pragma unroll
  for (int h = 0; h < SPW; h++) {
    if (!mine[h]) continue;
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int t = j * 8 + c0 + cc;
        if (t >= m) continue;
#pragma unroll
        for (int rr = 0; rr < 2; rr++)
          out[static_cast<size_t>(t) * N + strip[h] * 16 + r0 + rr * 8] = __float2bfloat16(res[h][j * 4 + rr * 2 + cc]);
      }
  }
}

}  // namespace okc_tc

static PFN_cuTensorMapEncodeTiled_v12000 okc_tc_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess) fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// One GEMM: x [m, K] BF16 (8 < m <= nb), wq = repack_c12n's blocks, exc_key / exc_sb / exc_val the
// per-strip exception keys, their pre-scaled exact BF16 bits (mode 0) and (exact, decoded) (modes 1, 4),
// rb / scale stream_rb_scale's; mode 0 wgmma, 1 mma.sync, 4 mma.sync with two strips a warp, 7 mma.sync
// freeing each slot before its MMAs (2, 3, 5, 6: diagnostics); ks 128-k sub-stages a ring stage, split among tm teams of warpgroups on the
// same rows; flags & 1: L2 cache policies; mb unused.
// Grid: N / (64 g spw) row blocks x split (any split up to K / (128 ks); cl 2: a power of 2 up to 16).
// Returns 0, 1 when no instantiation matches, 2 for a shape it can't do, 20/21 for the tensor map,
// or 1000 + a CUDA error.
int64_t tc_gemm(int64_t x, int64_t wq, int64_t exc_key, int64_t exc_sb, int64_t exc_val, int64_t slots, int64_t out,
                int64_t work, int64_t sem, int64_t err, int64_t stream, int64_t m, int64_t K, int64_t N, int64_t nb, int64_t g,
                int64_t r, int64_t mb, int64_t split, int64_t rb, double scale, int64_t cl, int64_t mode, int64_t ks,
                int64_t flags, int64_t tm) {
  const int64_t spw = mode == 4 ? 2 : 1, mma = mode == 1 || mode >= 4;  // the kernel's SPW, MMA
  const int64_t rows = mode == 16 ? 32 : 64 * g * spw, wst = mode == 16 ? 6144 : 12288;  // a CTA's rows, W bytes a stage
  (void)mb;
  if (m > nb || N % rows || K % (128 * ks) || split < 1 || split > K / (128 * ks) || slots > 4 ||
      (mode == 12 || mode == 16 ? r % tm : ks % tm) || (mode >= 11 && K > 8192) ||
      (cl == 2 && (split > 16 || 32 % split)))
    return 2;
  const int nv = static_cast<int>(nb / 2);
  const int smem = 1024 + static_cast<int>(r * ks * (nb * 256 + g * spw * wst) + (mma ? 0 : 2 * g * 16384) + 2 * r * 8 +
                                           16 + (cl == 2 ? g * 4 * spw * 32 * nv * 4 : 0));
  if (smem > 227 * 1024) return 2;
  CUtensorMap tmx;
  std::memset(&tmx, 0, sizeof(tmx));
  {
    auto fn = okc_tc_encode_fn();
    if (!fn) return 20;
    const cuuint64_t dims[2] = {static_cast<cuuint64_t>(K), static_cast<cuuint64_t>(m)};
    const cuuint64_t strides[1] = {static_cast<cuuint64_t>(K) * 2};
    const cuuint32_t box[2] = {64u, static_cast<cuuint32_t>(nb)};
    const cuuint32_t es[2] = {1u, 1u};
    if (fn(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, es,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return 21;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(N / rows * split));
  lc.dynamicSmemBytes = smem;
  lc.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(split);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  lc.attrs = attr;
  lc.numAttrs = cl == 2 && split > 1 ? 1 : 0;
#define OKC_TC(NB, G, R, KS, MO, TM)                                                                    \
  if (nb == NB && g == G && r == R && ks == KS && mode == MO && tm == TM) {                             \
    auto* kern = okc_tc::tc_kernel<NB, G, R, KS, MO, TM>;                                               \
    static bool attr_set = false;                                                                       \
    if (!attr_set) {                                                                                    \
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);              \
      cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                    \
      attr_set = true;                                                                                  \
    }                                                                                                   \
    lc.blockDim = dim3(G * TM * (MO == 16 ? 64 : 128) + 32);                                            \
    const cudaError_t ce = cudaLaunchKernelEx(                                                          \
        &lc, kern, reinterpret_cast<const uint8_t*>(wq), reinterpret_cast<const int*>(exc_key),         \
        reinterpret_cast<const int*>(exc_sb), reinterpret_cast<const float2*>(exc_val),                 \
        reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(work), reinterpret_cast<int*>(sem), \
        reinterpret_cast<int*>(err), static_cast<int>(m), static_cast<int>(K), static_cast<int>(N),     \
        static_cast<int>(split), static_cast<uint32_t>(rb), static_cast<float>(scale), static_cast<int>(slots), \
        static_cast<int>(cl), static_cast<int>(flags), tmx);                                            \
    return ce == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(ce);                                     \
  }
  // OKC_TC_CASES_BEGIN (stream_r4_host.R4_BUILT: nb, g, r, ks, mode, tm; production keeps TC_CFG's)
  OKC_TC(16, 1, 3, 1, 1, 1) OKC_TC(16, 1, 3, 1, 5, 1) OKC_TC(16, 1, 3, 1, 6, 1) OKC_TC(16, 1, 4, 1, 1, 1)
  OKC_TC(16, 1, 4, 1, 5, 1) OKC_TC(16, 1, 4, 1, 6, 1) OKC_TC(16, 1, 4, 2, 1, 2) OKC_TC(16, 1, 4, 2, 5, 2)
  OKC_TC(16, 1, 4, 2, 6, 2) OKC_TC(32, 1, 3, 1, 1, 1) OKC_TC(32, 1, 3, 1, 5, 1) OKC_TC(32, 1, 3, 1, 6, 1)
  OKC_TC(32, 1, 4, 1, 1, 1) OKC_TC(32, 1, 4, 1, 5, 1) OKC_TC(32, 1, 4, 1, 6, 1) OKC_TC(32, 1, 4, 2, 1, 2)
  OKC_TC(32, 1, 4, 2, 5, 2) OKC_TC(32, 1, 4, 2, 6, 2) OKC_TC(16, 1, 3, 1, 11, 1) OKC_TC(16, 1, 4, 1, 11, 1)
  OKC_TC(16, 1, 6, 1, 11, 1) OKC_TC(16, 1, 4, 2, 11, 2) OKC_TC(16, 1, 6, 2, 11, 2) OKC_TC(32, 1, 3, 1, 11, 1)
  OKC_TC(32, 1, 4, 1, 11, 1) OKC_TC(32, 1, 6, 1, 11, 1) OKC_TC(32, 1, 4, 2, 11, 2) OKC_TC(32, 1, 6, 2, 11, 2)
  OKC_TC(16, 1, 4, 1, 12, 2) OKC_TC(16, 1, 6, 1, 12, 2) OKC_TC(16, 1, 8, 1, 12, 2) OKC_TC(16, 1, 4, 1, 12, 4)
  OKC_TC(16, 1, 8, 1, 12, 4) OKC_TC(16, 1, 12, 1, 12, 4) OKC_TC(16, 1, 4, 2, 12, 2) OKC_TC(16, 1, 6, 2, 12, 2)
  OKC_TC(32, 1, 4, 1, 12, 2) OKC_TC(32, 1, 6, 1, 12, 2) OKC_TC(32, 1, 8, 1, 12, 2) OKC_TC(32, 1, 4, 2, 12, 2)
  OKC_TC(16, 1, 4, 1, 16, 2) OKC_TC(16, 1, 8, 1, 16, 2) OKC_TC(16, 1, 12, 1, 16, 2) OKC_TC(16, 1, 8, 1, 16, 4)
  OKC_TC(16, 1, 12, 1, 16, 4) OKC_TC(32, 1, 4, 1, 16, 2) OKC_TC(32, 1, 8, 1, 16, 2) OKC_TC(32, 1, 12, 1, 16, 2)
  OKC_TC(32, 1, 8, 1, 16, 4) OKC_TC(32, 1, 12, 1, 16, 4)
  // OKC_TC_CASES_END
#undef OKC_TC
  return 1;
}
"""

# ---- from rewrite/stream_tc_host.py



# The instantiations in stream_tc.cu's OKC_TC_CASES block: (nb, g, r, ks, mode, tm). Modes 1 and 7 plus the
# ring diagnostics (5: wait-only consumers, 6: the same without the epilogue).
_TC_GR = ((1, 3, 1, 1), (1, 4, 1, 1), (1, 6, 1, 1), (1, 3, 2, 2), (1, 4, 2, 2), (1, 6, 2, 2))  # (g, r, ks, tm)

TC_BUILT = [(nb, g, r, ks, mo, tm) for nb in (16, 32) for g, r, ks, tm in _TC_GR for mo in (1, 7, 5, 6)]

_TC_EXT = []



def tc_exc_sb(packed):
    """[S, 8, 32] int32, stream_tc's lean modes' per-lane exception table: lane l's exceptions of strip s in
    the mma A-fragment layout (lane = (row % 8) * 4 + (k % 8) // 2), each k | (row >= 8) << 14 | its exact
    value x 2^(2 (B - base)) as BF16 bits << 16, sorted by k, -1 for none. Sets packed["exc_lane_ok"]
    False (the lean modes then refuse) if a scaled value isn't exact in BF16 or a lane has more than 8."""
    rb, scale = stream_rb_scale(packed["base"])
    keys = packed["exc_key"]
    s_n = keys.shape[0]
    valid = keys >= 0
    sc = packed["exc_val"][..., 0] * (1.0 / scale)
    b = sc.to(torch.bfloat16)
    ok = bool(((b.float() == sc) | ~valid).all())
    bits = b.view(torch.int16).to(torch.int64) & 0xFFFF
    k = (keys & 0xFFFF).to(torch.int64)
    r = (keys >> 16).to(torch.int64)
    strip = torch.arange(s_n, device=keys.device)[:, None].expand_as(keys)
    lane = (r % 8) * 4 + (k % 8) // 2
    ent = k | ((r >= 8).to(torch.int64) << 14) | (bits << 16)
    ent = torch.where(ent >= 2**31, ent - 2**32, ent)
    sel = valid.flatten()
    st_v, ln_v, k_v, e_v = strip.flatten()[sel], lane.flatten()[sel], k.flatten()[sel], ent.flatten()[sel]
    order = torch.argsort((st_v * 32 + ln_v) * 16384 + k_v)
    st_v, ln_v, e_v = st_v[order], ln_v[order], e_v[order]
    grp = st_v * 32 + ln_v
    idx = torch.arange(grp.numel(), device=grp.device)
    first = torch.ones_like(grp, dtype=torch.bool)
    first[1:] = grp[1:] != grp[:-1]
    rank = idx - torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), 0).values
    table = torch.full((s_n, 8, 32), -1, dtype=torch.int32, device=keys.device)
    if grp.numel():
        ok = ok and int(rank.max()) < 8
        keep = rank < 8
        table[st_v[keep], rank[keep], ln_v[keep]] = e_v[keep].to(torch.int32)
    packed["exc_lane_ok"] = ok
    return table.contiguous()



def tc_packed(state, layer):
    """repack_c12n's dict for state[layer] plus exc_sb (made once, kept in state)."""
    key = "c12n_" + layer
    if key not in state:
        c12 = state.get("c12_" + layer)
        if c12 is None:
            c12 = state["c12_" + layer] = repack_c12(state[layer])
        state[key] = repack_c12n(c12)
    if "exc_sb" not in state[key]:
        state[key]["exc_sb"] = tc_exc_sb(state[key])
    if "tc_err" not in state:  # the kernel's timeout flag (bounded mbarrier waits; 0 = fine)
        state["tc_err"] = torch.zeros(4, dtype=torch.int32, device=state[layer].device)
    return state[key]



def _tc(x, n, state, cfg, layer):
    """x [m, K] BF16 (m <= cfg nb) @ W[:n].T for W = state[layer] by stream_tc."""
    m, k = x.shape
    nb, g, r, mb, split, cl, mode = cfg[:7]
    ks, flags, tm = (tuple(cfg[7:]) + (1, 0, 1)[len(cfg) - 7:])[:3]
    packed = tc_packed(state, layer)
    assert mode < 11 or packed["exc_lane_ok"], "an exception doesn't fit the lean modes' lane table"
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rb, scale = stream_rb_scale(packed["base"])
    rc = _tc_ext().tc_gemm(
        x.data_ptr(), packed["blk"].data_ptr(), packed["exc_key"].data_ptr(), packed["exc_sb"].data_ptr(),
        packed["exc_val"].data_ptr(), packed["slots"], out.data_ptr(), state["c12_ws"].data_ptr(),
        state["c12_sem"].data_ptr(), state["tc_err"].data_ptr(), torch.cuda.current_stream().cuda_stream, m, k, n,
        nb, g, r, mb, split, rb, scale, cl, mode, ks, flags, tm)
    assert rc == 0, f"tc_gemm rc={rc} m={m} cfg={cfg}"
    return out


# (layer, m bucket 16 / 32) -> stream_tc cfg (nb, g, r, mb, split, cl, mode[, ks[, flags[, tm]]]); from checks
# 88a20e38, 3a07c211 and e7676ad3 (rewrite/NOTES_stream.md section 7).
TC_CFG = {('pooler', 16): (16, 1, 8, 0, 2, 2, 16, 1, 0, 4), ('unpooler', 16): (16, 1, 8, 0, 1, 0, 16, 1, 0, 4), ('qkv_gate', 16): (16, 1, 8, 0, 3, 0, 16, 1, 0, 4), ('pooler', 32): (32, 1, 8, 0, 2, 2, 12, 1, 0, 2), ('unpooler', 32): (32, 1, 8, 0, 1, 0, 12, 1, 0, 2), ('qkv_gate', 32): (32, 1, 8, 0, 3, 0, 12, 1, 0, 2)}  # round 4: check 13541c8a


def _tc_ext():
    """stream_tc.cu with only the instantiations TC_CFG uses."""
    if not _TC_EXT:
        import re
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        need = sorted({c[:3] + ((c[7] if len(c) > 7 else 1), c[6], (c[9] if len(c) > 9 else 1))
                       for c in TC_CFG.values()})  # (nb, g, r, ks, mode, tm)
        cases = "\n".join("  OKC_TC(%d, %d, %d, %d, %d, %d)" % t for t in need)
        src = re.sub(r"  // OKC_TC_CASES_BEGIN.*?  // OKC_TC_CASES_END",
                     "  // OKC_TC_CASES_BEGIN\n" + cases + "\n  // OKC_TC_CASES_END", _STREAM_TC_CU, flags=re.S)
        decl = re.search(r"int64_t tc_gemm\([^)]*\)", src).group(0) + ";"
        _TC_EXT.append(load_inline(name="okc_stream_tc_prod", cpp_sources=decl, cuda_sources=src,
                                   functions=["tc_gemm"], extra_cuda_cflags=["-O3", "-std=c++20"]))
    return _TC_EXT[0]


def _tune_cublas(state):
    """TunableOp: tune every scored m = 128 / 256 projection that kernel_fn sends to cuBLAS, then keep the
    choices (tuning off) for the timed calls. Results stay in memory (the file goes to /tmp)."""
    tun = torch.cuda.tunable
    tun.set_filename("/tmp/okc_bf16_tunableop.csv")
    tun.enable(True)
    tun.tuning_enable(True)
    tun.set_max_tuning_duration(200)
    tun.set_max_tuning_iterations(100)
    dev = state["router_hi"].device
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        n, k = state[layer].shape
        for m in (128, 256):
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
            data = {"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}
            for _ in range(2):
                kernel_fn(data, state)
    torch.cuda.synchronize()
    tun.tuning_enable(False)


# ---------------------------------------------------------------- entry points


def prepare(weights: Weights):
    """Called once, untimed. Splits the router's FP32 weights into BF16 hi + lo."""
    state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    router = weights["router"].contiguous()
    dev = router.device
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"], state["router_lo"] = hi.contiguous(), lo.contiguous()
    router_prepare(state, router, _ROUTER_CU)  # m <= 8: the one-launch CUDA router (no-op on CPU)
    if router.is_cuda:
        state["rt_w32"] = router  # rt: the FP32 router for rt_gemv (as given)
        rt_prepare(state)  # rt
        rt_check(state)
    state["ws"] = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
    state["sem"] = torch.zeros(SEM_COUNT, dtype=torch.int32, device=dev)
    if router.is_cuda and (USE_C12 or SWEEP_C12):
        for layer in C12_LAYERS:  # lossless 12-bit copies for the CUDA kernel
            state["c12_" + layer] = repack_c12(state[layer])
        state["c12_ws"] = torch.empty(C12_WS_FLOATS, dtype=torch.float32, device=dev)
        state["c12_sem"] = torch.zeros(C12_SEM_COUNT, dtype=torch.int32, device=dev)
        _c12_ext()
    if router.is_cuda:
        _gemm_state(state, dev, prod=True)  # gemm_wg (2 configs), blocked / W^T weight copies

    if router.is_cuda:
        # Compile every config kernel_fn can pick, outside any graph capture.
        for m in (1, 8, 16, 32, 128, 256):
            rt_route(torch.zeros((m, ROUTER_K), dtype=torch.bfloat16, device=dev), state, _router)
        for layer in ("qkv_gate", "o", "pooler", "unpooler"):
            n, k = state[layer].shape
            for m in (1, 8, 16, 32, 128, 256):
                n_m = 1024 if layer == "unpooler" and m <= 8 else n
                x = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
                cfg = _skinny_cfg(layer, m, n_m)
                if cfg:
                    _project(x, state[layer], n_m, state, cfg, layer)
                if (layer, m) in _GEMM_SEL:
                    _gemm_run(x, layer, n_m, state, _GEMM_SEL[(layer, m)])
        stream_prepare(state)  # c12n / BF16-fragment copies, each STREAM_CFG config run once
        if USE_TUNABLE:
            _tune_cublas(state)
        for (layer, b), c in TC_CFG.items():  # stream_tc: c12n + exc_sb copies, every config once
            _tc(torch.zeros((b, state[layer].shape[1]), dtype=torch.bfloat16, device=dev), state[layer].shape[0],
                state, c, layer)
        if SWEEP_ROUTER or SWEEP_BF16 or SWEEP_C12:
            _sweep(state, router)
        torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x, cfg = data["x"], data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        return rt_route(x, state, _router)
    m = x.shape[0]
    if x.is_cuda:
        tc = TC_CFG.get((layer, 16 if m <= 16 else 32)) if 8 < m <= 32 else None
        if tc:
            return _tc(x, n, state, tc, layer)
        sc = _stream_cfg(layer, m, n)
        if sc:
            return _stream_project(x, n, state, sc, layer)
    gemm = _GEMM_SEL.get((layer, m)) if "gemm_ws" in state else None
    if gemm:
        return _gemm_run(x, layer, n, state, gemm)
    skinny = _skinny_cfg(layer, m, n)
    if skinny:
        return _project(x, state[layer], n, state, skinny, layer)
    return x @ state[layer][:n].T


# ---------------------------------------------------------------- qk (begin): whole-K qkv projection, m <= 32
# rewrite/qk.cu + qk_host.py (NOTES_qk.md): CTAs own whole strips over the whole K (no cross-CTA split-K), one
# bulk copy + one 3-D x box a stage, warps split K and reduce in shared memory, our c12n decode.

# ---- from rewrite/qk.cu
_QK_CU = r"""// qk: skinny GEMM out[m, N] = x[m, K] @ W[N, K].T for m <= 32 with lossless 12-bit c12n weights and
// NO cross-CTA split-K (the vjeux "sk2" data path, re-implemented around our own c12n decode).
//
// - A CTA owns SPC 16-row strips over the WHOLE K, so there is no workspace, counter or cluster: the
//   epilogue is a CTA-local shared-memory sum.
// - Weights are re-laid out stage-major (qk_pack): [stage][cta][chunk][strip][3 KB c12n strip-chunk],
//   so a CTA's stage (KC chunks of 128 k x SPC strips) is ONE contiguous bulk copy, and at any moment
//   all CTAs read one contiguous region. x arrives as ONE 3-D TMA box per stage ({64 k, NB rows, 2 KC
//   64-k blocks}, 128B swizzle; rows >= m are zero-filled by the TMA unit, never fetched).
// - Consumer warps: TM teams x KC warps. Warp (team t, chunk u) takes chunk u of stages t, t + TM, ...
//   for all SPC strips (one ldmatrix'd x fragment feeds SPC x NT MMAs). K is split across warps inside
//   the CTA and reduced in shared memory (fixed order) after the loop.
// - Decode: c12n (decode_c12n: 7 SASS a k-step) straight into the mma.m16n8k16 A fragment (weights =
//   A, 16 rows; x = B, 8 tokens a tile). A warp loads its chunk's words AND every x fragment first, hands the
//   slot back, then decodes and multiplies from registers (the shared loads overlap; no exposed ldmatrix
//   latency per k-step). Exceptions are off the consumers' path entirely: one escape warp adds
//   x (exact - decoded) for the CTA's exceptions (repack_c12's per-strip table, x read from global / L2) into
//   a shared correction tile during the main loop; the epilogue adds it.
// - PDL (pdl bits): 1 = launched as a programmatic dependent: the producer issues the first R stages'
//   weight copies, then griddepcontrol.wait, then x; 4 = trigger dependents at the start (else the
//   producer after its last copy and the consumers after their main loop).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define QKDEV __device__ __forceinline__

namespace okc_qk {

QKDEV uint32_t smem_addr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
QKDEV uint32_t comp(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// (x may come from the kernel we're launched behind: a coherent volatile load, never hoisted above the wait)
QKDEV float ld_cg_bf16(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];\n" : "=h"(v) : "l"(p) : "memory");
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}
QKDEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
QKDEV void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
QKDEV void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
QKDEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
QKDEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
QKDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
constexpr long long TIMEOUT = 400000000LL;
QKDEV bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
// Bounded wait: past TIMEOUT cycles the thread flags err and stops waiting (wrong result, no hang).
QKDEV void mbar_wait(uint32_t bar, uint32_t parity, bool& dead, int* err, int code) {
  if (dead || mbar_try_wait(bar, parity)) return;
  const long long t0 = clock64();
  while (!mbar_try_wait(bar, parity)) {
    if (clock64() - t0 > TIMEOUT) {
      dead = true;
      atomicExch(err, code);
      return;
    }
  }
}
QKDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
QKDEV void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
      ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
QKDEV void tma_prefetch_desc(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}
QKDEV void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
QKDEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
QKDEV float ld_dsmem(uint32_t addr, uint32_t rank) {
  uint32_t ra;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(addr), "r"(rank));
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(ra) : "memory");
  return v;
}
QKDEV void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
QKDEV void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
QKDEV void ldsm_x4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr));
}
QKDEV void ldsm_x2(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
QKDEV void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// c12n (repack_c12n's nibble order): one k-step's A fragment, values scaled by 2^(2 (B - base)).
QKDEV void decode_c12n(uint32_t l0, uint32_t l1, uint32_t q, uint32_t rb, uint32_t* a) {
  const uint32_t ha = (q & 0x87878787u) | rb;
  const uint32_t hb = (__funnelshift_r(q, q, 4) & 0x87878787u) | rb;
  a[0] = __byte_perm(l0, ha, 0x5140);
  a[1] = __byte_perm(l0, hb, 0x5342);
  a[2] = __byte_perm(l1, ha, 0x7160);
  a[3] = __byte_perm(l1, hb, 0x7362);
}

// Shared memory (1024-aligned): R ring slots of [x: KC chunks x 2 64-k blocks x NB rows x 128 B (TMA box,
// 128B swizzle) | W: KC chunks x SPC strips x 3 KB], then full[R], empty[R] mbarriers.
template <int NB, int SPC, int KC, int TM, int R, int MB, int CL>
__global__ void __launch_bounds__(TM * KC * 32 + 64, MB)
qk_kernel(const uint8_t* __restrict__ wq,        // qk_pack: [K / (128 KC)][row blocks][KC][SPC][3072 B]
          const __nv_bfloat16* __restrict__ x,   // [m, K] (the escape warp reads it directly)
          const int* __restrict__ exc_key,       // [S, 32 slots]: row in strip << 16 | k, -1 empty (repack_c12)
          const float2* __restrict__ exc_val,    // [S, 32 slots]: (exact, decoded)
          __nv_bfloat16* __restrict__ out,       // [m, N]
          int* __restrict__ err, int m, int K, int N, int nrb, int slots, uint32_t rb, float scale, int pdl,
          const __grid_constant__ CUtensorMap tmx) {
  constexpr int NT = NB / 8, NV = NT * 4, NCW = TM * KC;
  constexpr int NACC = SPC * NT <= 8 && SPC <= 2 ? 2 : 1;  // accumulator sets (odd k-steps in the second: half the HMMA chain)
  constexpr int XC = NB * 256, XS = KC * XC, WS = KC * SPC * 3072, SLOT = XS + WS;
  static_assert(SLOT % 1024 == 0 && XC % 1024 == 0, "slots and x chunks 1024-aligned (128B swizzle)");
  // Each slot belongs to one team (slot s % R, team s % TM), which waits on it in order: a team that could reach a
  // slot two phases ahead would pass the parity wait early.
  static_assert(R % TM == 0, "ring slots a multiple of the teams");
  static_assert((NCW + (CL > 1)) * SPC * NV * 32 * 4 <= R * SLOT, "the reduction fits in the ring");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_addr(smem_raw);
  const uint32_t pad = (1024u - (sraw & 1023u)) & 1023u, sb = sraw + pad;
  uint8_t* smem = smem_raw + pad;
  const uint32_t full_b = sb + R * SLOT, empty_b = full_b + R * 8;
  float* corr = reinterpret_cast<float*>(smem + R * SLOT + 16 * R);  // [SPC 16 rows][NB tokens]: exceptions' corrections
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // CL > 1: a cluster of CL CTAs splits the K stages of one row block (reduced through DSMEM after the loop)
  const int cta = blockIdx.x / CL, rank = CL > 1 ? static_cast<int>(blockIdx.x % CL) : 0, nall = K / (128 * KC);
  const int s_lo = rank * nall / CL, nst = (rank + 1) * nall / CL - s_lo;
  bool dead = false;

  if (pdl & 4) griddep_trigger();
  if (tid == 0) {
    for (int i = 0; i < R; i++) {
      mbar_init(full_b + i * 8, 1);
      mbar_init(empty_b + i * 8, KC);  // one arrive a warp that reads the slot
    }
    mbar_init_fence();
  }
  if (warp == NCW && lane == 0) tma_prefetch_desc(&tmx);
  __syncthreads();

  if (warp == NCW) {  // producer (lane 0)
    if (lane == 0) {
      const size_t wstride = static_cast<size_t>(nrb) * WS;  // (nrb packed row blocks; the grid may cover the first n rows)
      const uint8_t* wb = wq + static_cast<size_t>(cta) * WS + s_lo * wstride;
      const int npre = (pdl & 1) ? (nst < R ? nst : R) : 0;
      for (int s = 0; s < npre; s++) {  // weights first: they don't depend on the kernel before
        mbar_expect_tx(full_b + s * 8, SLOT);
        bulk_g2s(sb + s * SLOT + XS, wb + s * wstride, WS, full_b + s * 8);
      }
      if (pdl & 1) griddep_wait();
      for (int s = 0; s < nst; s++) {
        const int slot = s % R;
        const uint32_t fb = full_b + slot * 8, sa = sb + slot * SLOT;
        if (s >= R) mbar_wait(empty_b + slot * 8, ((s / R) - 1) & 1, dead, err, 1);
        if (s >= npre) {
          mbar_expect_tx(fb, SLOT);
          bulk_g2s(sa + XS, wb + s * wstride, WS, fb);
        }
        tma_load_3d(sa, &tmx, fb, 0, 0, (s_lo + s) * 2 * KC);
      }
    }
    __syncwarp();
    if (!(pdl & 4)) griddep_trigger();
    if constexpr (CL > 1) {  // (the cluster barriers of the epilogue count every thread)
      cluster_sync_all();
      cluster_sync_all();
    }
    return;
  }

  if (warp == NCW + 1) {  // escape warp: x (exact - decoded) of this CTA's exceptions, off the consumers' path
    for (int i = lane; i < SPC * 16 * NB; i += 32) corr[i] = 0.f;
    __syncwarp();
    if (pdl & 1) griddep_wait();
    const int klo = s_lo * KC * 128, khi = (s_lo + nst) * KC * 128, ne = 32 * slots;
    // 32 table entries a round, lane i = entry i: its key / value, then all its m x loads at once (2 dependent L2
    // trips a round); products staged in shared memory, then lane t adds token t's in table order (no atomics)
    float* contrib = corr + SPC * 16 * NB;  // [32 entries][NB]
    int* rowk = reinterpret_cast<int*>(contrib + 32 * NB);
    for (int q = 0; q < SPC * slots; q++) {
      const int j = q / slots;
      const size_t e = static_cast<size_t>(cta * SPC + j) * ne + (q % slots) * 32 + lane;
      const int key = __ldg(exc_key + e);
      const int k = key & 0xffff;
      const bool ok = key >= 0 && k >= klo && k < khi;
      if (!__any_sync(0xffffffffu, ok)) continue;
      const float2 ev = ok ? __ldg(exc_val + e) : make_float2(0.f, 0.f);
      float xv[NB];
#pragma unroll
      for (int t = 0; t < NB; t++) xv[t] = ok && t < m ? ld_cg_bf16(x + static_cast<size_t>(t) * K + k) : 0.f;
#pragma unroll
      for (int t = 0; t < NB; t++) contrib[lane * NB + t] = fmaf(xv[t], ev.x, -xv[t] * ev.y);
      rowk[lane] = ok ? j * 16 + (key >> 16) : -1;
      __syncwarp();
      if (lane < m) {
        for (int i = 0; i < 32; i++) {
          const int r = rowk[i];
          if (r >= 0) corr[r * NB + lane] += contrib[i * NB + lane];
        }
      }
      __syncwarp();
    }
    __syncwarp();
    if (!(pdl & 4)) griddep_trigger();
    named_bar_arrive(2, (NCW + 1) * 32);
    if constexpr (CL > 1) {
      cluster_sync_all();
      cluster_sync_all();
    }
    return;
  }

  // Consumers: warp = (team tm, chunk u).
  const int tm = warp / KC, u = warp % KC;
  // ldmatrix rows: matrix l / 8 of an x4 = (token group 2 i + l / 16, k half (l / 8) & 1), token
  // t = 8 (l / 16) + (l & 7); its 128-byte row holds 16-byte chunk c at (c ^ (t & 7)) * 16.
  const int xt = ((lane >> 4) << 3) + (lane & 7), xh = (lane >> 3) & 1;
  uint32_t xq[4];
#pragma unroll
  for (int q = 0; q < 4; q++) xq[q] = xt * 128 + (((2 * q + xh) ^ (lane & 7)) << 4);

  float acc[NACC][SPC][NV];
#pragma unroll
  for (int h = 0; h < NACC; h++)
#pragma unroll
    for (int j = 0; j < SPC; j++)
#pragma unroll
      for (int v = 0; v < NV; v++) acc[h][j][v] = 0.f;

  for (int s = tm; s < nst; s += TM) {
    const int slot = s % R;
    mbar_wait(full_b + slot * 8, (s / R) & 1, dead, err, 2);
    const uint32_t xa0 = sb + slot * SLOT + u * XC;
    const uint8_t* pw = smem + slot * SLOT + XS + u * (SPC * 3072) + lane * 16;
    uint4 wv[SPC][6];
#pragma unroll
    for (int j = 0; j < SPC; j++)
#pragma unroll
      for (int i = 0; i < 6; i++) wv[j][i] = *reinterpret_cast<const uint4*>(pw + j * 3072 + i * 512);
    // every x fragment of the chunk too (like the weights): the slot is then in registers and goes back to the
    // producer BEFORE the decode and the MMAs, and the shared loads overlap each other instead of each k-step's
    uint32_t bx[8][NT][2];
#pragma unroll
    for (int kk = 0; kk < 8; kk++) {
      const uint32_t xa = xa0 + (kk >> 2) * (NB * 128) + xq[kk & 3];
      if constexpr (NT == 1) {
        ldsm_x2(xa, bx[kk][0]);
      } else {
#pragma unroll
        for (int i = 0; i < NT / 2; i++) {
          uint32_t r[4];
          ldsm_x4(xa + i * 16 * 128, r);
          bx[kk][2 * i][0] = r[0];
          bx[kk][2 * i][1] = r[1];
          bx[kk][2 * i + 1][0] = r[2];
          bx[kk][2 * i + 1][1] = r[3];
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty_b + slot * 8);  // this warp has read the slot
    auto ksteps = [&](auto patch_tag) {
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
#pragma unroll
        for (int j = 0; j < SPC; j++) {
          uint32_t a[4];
          const uint4& l = wv[j][kk >> 1];
          decode_c12n((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, comp(wv[j][4 + (kk >> 2)], kk & 3), rb, a);
#pragma unroll
          for (int jt = 0; jt < NT; jt++) mma16816(&acc[(kk & 1) % NACC][j][jt * 4], a, bx[kk][jt]);
        }
      }
    };
    if (!(pdl & 16)) ksteps(std::false_type{});  // (pdl 16: diagnostic, copies only, garbage output)
  }
  if (!(pdl & 4)) griddep_trigger();  // (the main loop is done)

  // K partials of every warp meet in the (now idle) ring; fixed order.
  named_bar_sync(1, NCW * 32);  // every consumer is past its last slot (so every copy has landed)
  float* red = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int j = 0; j < SPC; j++)
#pragma unroll
    for (int v = 0; v < NV; v++) red[((warp * SPC + j) * NV + v) * 32 + lane] = NACC == 2 ? acc[0][j][v] + acc[NACC - 1][j][v] : acc[0][j][v];
  named_bar_sync(1, NCW * 32);
  named_bar_sync(2, (NCW + 1) * 32);  // the escape warp's corrections are in
  if constexpr (CL == 1) {
    for (int e = tid; e < SPC * NV * 32; e += NCW * 32) {
      const int j = e / (NV * 32), v = (e >> 5) % NV, l = e & 31;
      const int token = (v >> 2) * 8 + (l & 3) * 2 + (v & 1);
      if (token >= m) continue;
      float sum = 0.f;
#pragma unroll
      for (int p = 0; p < NCW; p++) sum += red[((p * SPC + j) * NV + v) * 32 + l];
      const int rs = (l >> 2) + ((v & 2) ? 8 : 0);
      out[static_cast<size_t>(token) * N + (cta * SPC + j) * 16 + rs] = __float2bfloat16(sum * scale + corr[(j * 16 + rs) * NB + token]);
    }
  } else {  // this CTA's sums to `part`; then rank r finishes outputs e = r, r + CL, ... from every rank's part
    constexpr int NE = SPC * NV * 32;
    float* part = red + NCW * NE;
    for (int e = tid; e < NE; e += NCW * 32) {
      float sum = 0.f;
#pragma unroll
      for (int p = 0; p < NCW; p++) sum += red[p * NE + e];
      const int j = e / (NV * 32), v = (e >> 5) % NV, l = e & 31;
      const int token = (v >> 2) * 8 + (l & 3) * 2 + (v & 1), rs = (l >> 2) + ((v & 2) ? 8 : 0);
      part[e] = sum * scale + corr[(j * 16 + rs) * NB + token];
    }
    cluster_sync_all();  // every rank's part is written
    const uint32_t pa = smem_addr(part);
    for (int e = rank + CL * tid; e < NE; e += CL * NCW * 32) {
      const int j = e / (NV * 32), v = (e >> 5) % NV, l = e & 31;
      const int token = (v >> 2) * 8 + (l & 3) * 2 + (v & 1);
      if (token >= m) continue;
      float sum = 0.f;
#pragma unroll
      for (int q = 0; q < CL; q++) sum += ld_dsmem(pa + 4 * e, q);
      const int row = (cta * SPC + j) * 16 + (l >> 2) + ((v & 2) ? 8 : 0);
      out[static_cast<size_t>(token) * N + row] = __float2bfloat16(sum);
    }
    cluster_sync_all();  // no rank leaves while another still reads its part
  }
}

}  // namespace okc_qk

static PFN_cuTensorMapEncodeTiled_v12000 okc_qk_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e == cudaSuccess && q == cudaDriverEntryPointSuccess) fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [m, K] BF16 (m <= nb), wq = qk_pack(spc, kc) of a c12n copy of W [nrows, K], exc_key / exc_val its exception table, rb /
// scale stream_rb_scale's; out = x @ W[:N].T. Grid N / (16 spc) x cl. Returns 0, 1 (no instantiation), 2 (shape), 20 / 21 (tensor map),
// 1000 + a CUDA error.
int64_t qk_gemm(int64_t x, int64_t wq, int64_t exc_key, int64_t exc_val, int64_t slots, int64_t out, int64_t err, int64_t stream, int64_t m, int64_t K,
                int64_t N, int64_t nrows, int64_t nb, int64_t spc, int64_t kc, int64_t tm, int64_t r, int64_t mb, int64_t cl,
                int64_t rb, double scale, int64_t pdl) {
  if (m < 1 || m > nb || slots < 1 || slots > 4 || N % (16 * spc) || K % (128 * kc) || K > 8192 || K / (128 * kc) < cl || cl < 1 || cl > 8 ||
      nrows % (16 * spc) || N > nrows)
    return 2;
  const int slot = static_cast<int>(kc * nb * 256 + kc * spc * 3072);
  const int smem = 1024 + static_cast<int>(r) * slot + 16 * static_cast<int>(r) + static_cast<int>(spc * 16 * nb * 4) +
                   static_cast<int>(32 * nb * 4 + 128);
  if (smem > 227 * 1024) return 2;
  CUtensorMap tmx;
  std::memset(&tmx, 0, sizeof(tmx));
  {
    auto fn = okc_qk_encode_fn();
    if (!fn) return 20;
    // {64 k, rows, 64-k blocks}: a box of {64, nb, 2 kc} is one stage's x, laid out [block][row][128 B].
    const cuuint64_t dims[3] = {64u, static_cast<cuuint64_t>(m), static_cast<cuuint64_t>(K / 64)};
    const cuuint64_t strides[2] = {static_cast<cuuint64_t>(K) * 2, 128u};
    const cuuint32_t box[3] = {64u, static_cast<cuuint32_t>(nb), static_cast<cuuint32_t>(2 * kc)};
    const cuuint32_t es[3] = {1u, 1u, 1u};
    if (fn(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, reinterpret_cast<void*>(x), dims, strides, box, es,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return 21;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(N / (16 * spc) * cl));
  lc.dynamicSmemBytes = smem;
  lc.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (cl > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = static_cast<unsigned>(cl);
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl & 1) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  lc.attrs = attr;
  lc.numAttrs = na;
#define OKC_QK(NB, SPC, KC, TM, R, MB, CL)                                                                   \
  if (nb == NB && spc == SPC && kc == KC && tm == TM && r == R && mb == MB && cl == CL) {                              \
    auto* kern = okc_qk::qk_kernel<NB, SPC, KC, TM, R, MB, CL>;                                                \
    static bool attr_set = false;                                                                          \
    if (!attr_set) {                                                                                       \
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);                 \
      cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                       \
      attr_set = true;                                                                                     \
    }                                                                                                      \
    lc.blockDim = dim3(TM * KC * 32 + 64);                                                                 \
    const cudaError_t ce = cudaLaunchKernelEx(                                                             \
        &lc, kern, reinterpret_cast<const uint8_t*>(wq), reinterpret_cast<const __nv_bfloat16*>(x),        \
        reinterpret_cast<const int*>(exc_key), reinterpret_cast<const float2*>(exc_val),                   \
        reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<int*>(err), static_cast<int>(m),           \
        static_cast<int>(K), static_cast<int>(N), static_cast<int>(nrows / (16 * spc)), static_cast<int>(slots), static_cast<uint32_t>(rb),\
        static_cast<float>(scale),                                                                         \
        static_cast<int>(pdl), tmx);                                                                       \
    return ce == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(ce);                                        \
  }
  // OKC_QK_CASES_BEGIN (nb, spc, kc, tm, r, mb, cl). (32, 1, 2, 2, 4, 2, 1) removed: wrong results from m = 17
  // on (unexplained race, NOTES_qk.md); never build it.
  OKC_QK(8, 1, 4, 2, 4, 2, 1)
  OKC_QK(8, 2, 4, 2, 6, 1, 1)
  OKC_QK(8, 3, 2, 4, 8, 1, 2)
  OKC_QK(8, 1, 2, 4, 8, 2, 1)
  OKC_QK(16, 1, 2, 2, 6, 2, 1)
  OKC_QK(16, 2, 2, 4, 8, 1, 1)
  OKC_QK(16, 2, 2, 2, 10, 1, 1)
  OKC_QK(16, 3, 2, 4, 8, 1, 2)
  OKC_QK(16, 2, 2, 2, 4, 2, 2)
  OKC_QK(32, 2, 2, 2, 6, 1, 1)
  OKC_QK(32, 2, 1, 4, 12, 1, 1)
  OKC_QK(32, 3, 2, 2, 6, 1, 2)
  OKC_QK(32, 4, 2, 2, 4, 1, 3)
  OKC_QK(8, 1, 4, 2, 10, 1, 2)
  OKC_QK(8, 4, 2, 2, 6, 1, 1)
  OKC_QK(16, 4, 2, 2, 6, 1, 1)
  OKC_QK(32, 4, 2, 2, 4, 1, 1)
  OKC_QK(16, 3, 4, 1, 4, 1, 2)
  OKC_QK(16, 2, 4, 1, 5, 1, 1)
  OKC_QK(16, 1, 4, 1, 3, 2, 1)
  OKC_QK(32, 3, 4, 1, 3, 1, 2)
  OKC_QK(32, 3, 2, 1, 6, 1, 2)
  OKC_QK(32, 2, 4, 1, 3, 1, 1)
  OKC_QK(32, 2, 2, 1, 6, 1, 1)
  OKC_QK(8, 3, 4, 1, 4, 1, 2)
  OKC_QK(8, 2, 4, 1, 6, 1, 1)
  OKC_QK(8, 1, 4, 1, 4, 2, 1)
  OKC_QK(8, 3, 8, 1, 2, 1, 2)
  OKC_QK(16, 3, 2, 1, 8, 1, 2)
  OKC_QK(8, 4, 1, 4, 8, 1, 1)
  OKC_QK(8, 2, 2, 2, 4, 2, 1)
  OKC_QK(8, 1, 2, 4, 8, 1, 2)
  OKC_QK(8, 1, 2, 4, 8, 1, 4)
  // OKC_QK_CASES_END
#undef OKC_QK
  return 1;
}
"""

# ---- from rewrite/qk_host.py



# (layer, m bucket 1 / 8 / 16 / 32) -> qk cfg. Filled from the H200 sweeps (NOTES_qk.md).
QK_CFG = {}



# Instantiations the extension carries: (nb, spc, kc, tm, r, mb, cl).
QK_BUILT = [
    (8, 1, 4, 2, 4, 2, 1),
    (8, 2, 4, 2, 6, 1, 1),
    (8, 3, 2, 4, 8, 1, 2),
    (8, 1, 2, 4, 8, 2, 1),
    (16, 1, 2, 2, 6, 2, 1),
    (16, 2, 2, 4, 8, 1, 1),
    (16, 2, 2, 2, 10, 1, 1),
    (16, 3, 2, 4, 8, 1, 2),
    (16, 2, 2, 2, 4, 2, 2),
    (32, 2, 2, 2, 6, 1, 1),
    (32, 2, 1, 4, 12, 1, 1),
    (32, 3, 2, 2, 6, 1, 2),
    (32, 4, 2, 2, 4, 1, 3),
    (8, 1, 4, 2, 10, 1, 2),
    (8, 4, 2, 2, 6, 1, 1),
    (16, 4, 2, 2, 6, 1, 1),
    (32, 4, 2, 2, 4, 1, 1),
    (16, 3, 4, 1, 4, 1, 2),
    (16, 2, 4, 1, 5, 1, 1),
    (16, 1, 4, 1, 3, 2, 1),
    (32, 3, 4, 1, 3, 1, 2),
    (32, 3, 2, 1, 6, 1, 2),
    (32, 2, 4, 1, 3, 1, 1),
    (32, 2, 2, 1, 6, 1, 1),
    (8, 3, 4, 1, 4, 1, 2),
    (8, 2, 4, 1, 6, 1, 1),
    (8, 1, 4, 1, 4, 2, 1),
    (8, 3, 8, 1, 2, 1, 2),
    (16, 3, 2, 1, 8, 1, 2),
    (8, 4, 1, 4, 8, 1, 1),
    (8, 2, 2, 2, 4, 2, 1),
    (8, 1, 2, 4, 8, 1, 2),
    (8, 1, 2, 4, 8, 1, 4),
]

_QK_EXT = []



def qk_smem(cfg):
    nb, spc, kc, tm, r, mb, cl = cfg
    return 1024 + r * (kc * nb * 256 + kc * spc * 3072) + 16 * r + spc * 16 * nb * 4 + 32 * nb * 4 + 128



def qk_ext(cases=None):
    """qk.cu with its instantiations cut to `cases` (default QK_BUILT), built once."""
    if not _QK_EXT:
        import re
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        need = sorted(set(cases or QK_BUILT))
        body = "\n".join("  OKC_QK(%d, %d, %d, %d, %d, %d, %d)" % c for c in need)
        src = re.sub(r"  // OKC_QK_CASES_BEGIN.*?  // OKC_QK_CASES_END",
                     "  // OKC_QK_CASES_BEGIN\n" + body + "\n  // OKC_QK_CASES_END", _QK_CU, flags=re.S)
        decl = re.search(r"int64_t qk_gemm\([^)]*\)", src).group(0) + ";"
        t = time.time()
        _QK_EXT.append(load_inline(name="okc_qk_v1_%d" % (abs(hash(tuple(need))) % 100000), cpp_sources=decl,
                                   cuda_sources=src, functions=["qk_gemm"], extra_cuda_cflags=["-O3", "-std=c++20"]))
        print(f"qk: extension built in {time.time() - t:.0f}s", flush=True)
    return _QK_EXT[0]



def qk_pack(state, layer, spc, kc):
    """The c12n blocks of state[layer] re-laid out stage-major for qk: [K / (128 kc)][N / (16 spc)][kc][spc][3 KB]
    (a permutation of whole 3 KB strip-chunks: lossless). Kept in state."""
    key = "qk_%s_%d_%d" % (layer, spc, kc)
    if key not in state:
        c12n = tc_packed(state, layer)
        blk = c12n["blk"]  # [S/4, T/8, 4, 6, 32, 16]
        g4, t8 = blk.shape[0], blk.shape[1]
        s_n = g4 * 4
        assert s_n % spc == 0 and t8 % kc == 0
        strip = blk.reshape(g4, t8, 4, 3072).permute(0, 2, 1, 3).reshape(s_n, t8, 3072)
        st = strip.reshape(s_n // spc, spc, t8 // kc, kc, 3072).permute(2, 0, 3, 1, 4).contiguous()
        state[key] = st
    if "qk_err" not in state:
        state["qk_err"] = torch.zeros(4, dtype=torch.int32, device=state[layer].device)
    return state[key]



def qk_bucket(m):
    return 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else None



def qk_run(x, n, state, cfg, layer, pdl=0):
    """x [m, K] BF16 (m <= cfg nb) @ W[:n].T, W = state[layer], by qk.cu (n a multiple of 16 spc)."""
    m, k = x.shape
    nb, spc, kc, tm, r, mb, cl = cfg
    assert tuple(cfg) != (32, 1, 2, 2, 4, 2, 1), "qk cfg known bad (wrong results, NOTES_qk.md)"
    c12n = tc_packed(state, layer)
    wq = qk_pack(state, layer, spc, kc)
    x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rb, scale = stream_rb_scale(c12n["base"])
    rc = qk_ext().qk_gemm(x.data_ptr(), wq.data_ptr(), c12n["exc_key"].data_ptr(), c12n["exc_val"].data_ptr(),
                          c12n["slots"], out.data_ptr(),
                          state["qk_err"].data_ptr(), torch.cuda.current_stream().cuda_stream, m, k, n,
                          state[layer].shape[0], nb, spc, kc, tm, r, mb, cl, rb, scale, pdl)
    assert rc == 0, f"qk_gemm rc={rc} m={m} cfg={cfg}"
    return out



def qk_prepare(state):
    """The qk copies QK_CFG needs and one call of each (outside any graph capture); the build carries
    QK_CFG's instantiations only (unless qk_ext was called before)."""
    qk_ext(sorted(set(QK_CFG.values())))
    for (layer, b), c in QK_CFG.items():
        w = state[layer]
        qk_run(torch.zeros((b, w.shape[1]), dtype=torch.bfloat16, device=w.device), w.shape[0], state, c, layer)


QK_CFG.update({  # H200 (NOTES_qk.md): m = 1 and 17..32 stay on production (stream_c12 / stream_tc)
    ("qkv_gate", 8): (8, 1, 4, 2, 4, 2, 1),
    # ("qkv_gate", 16) dropped: (16,1,2,2,6,2,1) gave 5.8e-3 vs 1.7e-3 once in 7 runs (qk round 3, a likely slot race)
})

# qg (m = 1): rewrite/qg.cu + qg_host.py: every load in flight before the first FMA, row-major 12-bit planes in
# our c12n nibble order, an escape warp for the exceptions. layer -> (rows a CTA, threads, packed rows).
# ---- from rewrite/qg.cu
_QG_CU = r"""// qg: m = 1 GEMV out[1, N] = x[1, K] @ W[:N].T on lossless 12-bit weights, every load in flight at once.
//
// Weights (qg_pack): row-major planes, L [N][K] the low bytes, Q [N][K / 8] uint32 words, one per 8 consecutive k,
// in our c12n "n" nibble order (A = elements 0..3, B = 4..7; byte i: x(A_i) bits 0-2, s(B_{i-1}) bit 3, x(B_i) bits
// 4-6, s(A_i) bit 7), so (q & 0x87878787) | rb are A's high bytes and (rotr(q, 4) & 0x87878787) | rb B's: the same
// 3-instruction decode as stream_c12 / qk, values scaled by 2^(2 (B - base)) (undone by `scale` at the end).
// Exponents outside the window decode clamped and are corrected by the escape warp from a per-CTA table.
//
// CTA = ROWS rows; NTH threads, thread t owns k = 16 (j NTH + t) .. + 15 for j < PER (16 B of L and 8 B of Q per row,
// 32 B of x). All weight loads are issued first; then (pdl & 1) griddepcontrol.wait; then the x loads; then FMA.
// Warp shuffles + a fixed-order shared reduction (deterministic). PDL bits as the layer's stream kernel: 1 = wait
// before reading x (weights before it); 2 = wait before the store only; 4 = trigger dependents at the start, else
// right after the wait (1 / 2) or (8) after the FMAs; 0 = trigger at the start.

#include <cuda_bf16.h>
#include <cstdint>

namespace okc_qg {

__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
// x is written by the kernel we may be launched behind: plain (coherent, L1-cached) loads in volatile asm, so they can
// neither use the non-coherent path nor be hoisted above griddepcontrol.wait (an __ldg of a const __restrict__ pointer
// can be). (.cg loads bypass L1: every CTA re-read x from L2, measured +20-30% at m = 1.)
__device__ __forceinline__ uint4 ld_cg4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float ld_cg_bf16(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];\n" : "=h"(v) : "l"(p) : "memory");
  return __uint_as_float(static_cast<uint32_t>(v) << 16);
}
__device__ __forceinline__ uint2 ldg_nc2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) qg_kernel(const uint8_t* __restrict__ L, const uint32_t* __restrict__ Q,
                                                      const int4* __restrict__ etab, int pmax,
                                                      const __nv_bfloat16* __restrict__ x,
                                                      __nv_bfloat16* __restrict__ out, uint32_t rb, float scale,
                                                      int pdl) {
  constexpr int PER = K / (16 * NTH), NW = NTH / 32;
  static_assert(PER >= 1 && K % (16 * NTH) == 0 && NTH % 32 == 0, "qg: K a multiple of 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NW + 1];
  if ((pdl & 4) || !(pdl & 11)) griddep_trigger();

  if (warp == NW) {  // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0: .x = count)
    const int4* tb = etab + static_cast<size_t>(blockIdx.x) * pmax;
    const int cnt = __ldg(&tb[0].x);
    int4 en[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int i = 1 + 32 * h + lane;
      en[h] = i <= cnt && i < pmax ? __ldg(&tb[i]) : make_int4(-1, 0, 0, 0);
    }
    if (pdl & 1) griddep_wait();
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) ec[r] = 0.f;
    for (int i0 = 0; i0 < cnt; i0 += 64) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int4 e = en[h];
        if (i0 > 0) {
          const int i = 1 + i0 + 32 * h + lane;
          e = i <= cnt ? __ldg(&tb[i]) : make_int4(-1, 0, 0, 0);
        }
        if (e.x >= 0) {
          const float xv = ld_cg_bf16(x + (e.x & 0xffff));
          const float c = fmaf(xv, __int_as_float(e.y), -xv * __int_as_float(e.z));
#pragma unroll
          for (int r = 0; r < ROWS; r++) ec[r] += (e.x >> 16) == r ? c : 0.f;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NW] = v;
    }
    __syncthreads();
    return;
  }

  uint4 lw[ROWS][PER];
  uint2 qw[ROWS][PER];
#pragma unroll
  for (int r = 0; r < ROWS; r++)
#pragma unroll
    for (int j = 0; j < PER; j++) {
      const size_t e0 = static_cast<size_t>(r0 + r) * K + static_cast<size_t>(16) * (j * NTH + tid);
      lw[r][j] = ldg_nc(L + e0);
      qw[r][j] = ldg_nc2(Q + e0 / 8);
    }
  if (pdl & 1) {
    griddep_wait();
    if (!(pdl & 4)) griddep_trigger();
  }
  uint4 xv[PER][2];
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const uint4* xp = reinterpret_cast<const uint4*>(x + 16 * (j * NTH + tid));
    xv[j][0] = ld_cg4(xp);
    xv[j][1] = ld_cg4(xp + 1);
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t w4[4] = {xv[j][h].x, xv[j][h].y, xv[j][h].z, xv[j][h].w};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        xf[8 * h + 2 * e] = __uint_as_float(w4[e] << 16);
        xf[8 * h + 2 * e + 1] = __uint_as_float(w4[e] & 0xFFFF0000u);
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const uint32_t l4[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t q2[2] = {qw[r][j].x, qw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; g++) {
        const uint32_t q = q2[g];
        const uint32_t ha = (q & 0x87878787u) | rb;
        const uint32_t hb = (__funnelshift_r(q, q, 4) & 0x87878787u) | rb;
        const uint32_t p[4] = {__byte_perm(l4[2 * g], ha, 0x5140), __byte_perm(l4[2 * g], ha, 0x7362),
                               __byte_perm(l4[2 * g + 1], hb, 0x5140), __byte_perm(l4[2 * g + 1], hb, 0x7362)};
        const float* xg = xf + 8 * g;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v = fmaf(__uint_as_float(p[i] << 16), xg[2 * i], v);
          v = fmaf(__uint_as_float(p[i] & 0xFFFF0000u), xg[2 * i + 1], v);
        }
      }
      acc[r] = v;
    }
  }
  if ((pdl & 8) && !(pdl & 4)) griddep_trigger();
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (pdl & 2) {
    griddep_wait();
    if (!(pdl & 4)) griddep_trigger();
  }
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += red[tid][w];
    out[r0 + tid] = __float2bfloat16(v * scale + red[tid][NW]);
  }
}

}  // namespace okc_qg

// x [1, K] BF16, L / Q / etab = qg_pack's, out [1, N] (N <= the packed rows, a multiple of rows). Returns 0, 1 (no
// instantiation), 2 (shape), 1000 + a CUDA error.
int64_t qg_gemv(int64_t L, int64_t Q, int64_t etab, int64_t pmax, int64_t x, int64_t out, int64_t stream, int64_t K,
                int64_t N, int64_t rows, int64_t nth, int64_t rb, double scale, int64_t pdl) {
  if (N % rows) return 2;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(N / rows));
  lc.dynamicSmemBytes = 0;
  lc.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = attr;
  lc.numAttrs = (pdl & 3) ? 1 : 0;
#define OKC_QG(R, T, KK)                                                                                         \
  if (rows == R && nth == T && K == KK) {                                                                        \
    lc.blockDim = dim3(T + 32);                                                                                  \
    const cudaError_t ce = cudaLaunchKernelEx(&lc, okc_qg::qg_kernel<R, T, KK>, reinterpret_cast<const uint8_t*>(L), \
        reinterpret_cast<const uint32_t*>(Q), reinterpret_cast<const int4*>(etab), static_cast<int>(pmax),        \
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out), static_cast<uint32_t>(rb), \
        static_cast<float>(scale), static_cast<int>(pdl));                                                        \
    return ce == cudaSuccess ? 0 : 1000 + static_cast<int64_t>(ce);                                              \
  }
  // OKC_QG_CASES_BEGIN (rows, nth, K)
  OKC_QG(2, 64, 1024) OKC_QG(4, 64, 1024) OKC_QG(2, 32, 1024) OKC_QG(1, 64, 1024)
  OKC_QG(2, 128, 4096) OKC_QG(4, 128, 4096) OKC_QG(2, 64, 4096) OKC_QG(1, 128, 4096)
  OKC_QG(2, 256, 8192) OKC_QG(4, 256, 8192) OKC_QG(2, 512, 8192) OKC_QG(2, 128, 8192)
  // OKC_QG_CASES_END
#undef OKC_QG
  return 1;
}
"""

# ---- from rewrite/qg_host.py

QG_CFG = {}

QG_BUILT = [(2, 64, 1024), (4, 64, 1024), (2, 32, 1024), (1, 64, 1024), (2, 128, 4096), (4, 128, 4096),
            (2, 64, 4096), (1, 128, 4096), (2, 256, 8192), (4, 256, 8192), (2, 512, 8192), (2, 128, 8192),
            (1, 256, 8192), (1, 128, 8192), (4, 128, 8192), (8, 64, 1024), (4, 32, 1024), (1, 64, 4096), (1, 256, 4096), (2, 256, 4096),
            (16, 64, 1024), (8, 32, 1024), (16, 32, 1024)]

_QG_EXT = []



def qg_ext(cases=None):
    """qg.cu with its instantiations cut to `cases` (rows, nth, K) (default QG_BUILT), built once."""
    if not _QG_EXT:
        import re
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        need = sorted(set(cases or QG_BUILT))
        body = "\n".join("  OKC_QG(%d, %d, %d)" % c for c in need)
        src = re.sub(r"  // OKC_QG_CASES_BEGIN.*?  // OKC_QG_CASES_END",
                     "  // OKC_QG_CASES_BEGIN\n" + body + "\n  // OKC_QG_CASES_END", _QG_CU, flags=re.S)
        decl = re.search(r"int64_t qg_gemv\([^)]*\)", src).group(0) + ";"
        t = time.time()
        _QG_EXT.append(load_inline(name="okc_qg_v1_%d" % (abs(hash(tuple(need))) % 100000), cpp_sources=decl,
                                   cuda_sources=src, functions=["qg_gemv"], extra_cuda_cflags=["-O3", "-std=c++20"]))
        print(f"qg: extension built in {time.time() - t:.0f}s", flush=True)
    return _QG_EXT[0]



def qg_pack(w, rows):
    """BF16 W [N, K] -> dict: L uint8 [N, K] low bytes, Q int32 [N, K / 8] (c12n "n" nibble order: byte i =
    x(e_i) | s(e_{4 + (i + 3) % 4}) << 3 | x(e_{4 + i}) << 4 | s(e_i) << 7 for the 8-group e_0..e_7, x the exponent's
    high 7 bits minus the window base, clamped to 0..7), etab int32 [N / rows, pmax, 4] (entry 0: count; then
    (row in CTA << 16 | k, exact FP32 bits, decoded FP32 bits, 0) for every value outside the window), rb, scale.
    Lossless: every weight is decoded exactly, or decoded + (exact - decoded) through its table entry."""
    n, k = w.shape
    assert n % rows == 0 and k % 16 == 0
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    lo, hi = bits & 0xFF, bits >> 8
    sign, hi7 = hi >> 7, hi & 0x7F
    base = _c12_base(hi7)
    xx = hi7 - base
    exc = (xx < 0) | (xx > 7)
    xx = xx.clamp(0, 7)
    g, s = xx.view(n, k // 8, 8), sign.view(n, k // 8, 8)
    a, sa, b, sb = g[..., :4], s[..., :4], g[..., 4:], s[..., 4:]
    byte = a | (sa << 7) | (b << 4) | (torch.roll(sb, 1, dims=-1) << 3)
    q = byte.to(torch.uint8).contiguous().view(torch.int32).reshape(n, k // 8).contiguous()
    rr, cc = exc.nonzero(as_tuple=True)
    dec_bits = ((sign[rr, cc] << 15) | ((xx[rr, cc] + base) << 8) | lo[rr, cc])
    dec = (dec_bits - (dec_bits >> 15 << 16)).to(torch.int16).view(torch.bfloat16).float()
    exact = w[rr, cc].float()
    ncta = n // rows
    cta = rr // rows
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rr.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rr.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros((ncta, pmax, 4), dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rr - cta * rows) << 16) | cc).to(torch.int32)
    tab[cta, pos, 1] = exact.view(torch.int32)
    tab[cta, pos, 2] = dec.view(torch.int32)
    rb, scale = stream_rb_scale(base)
    return {"L": lo.to(torch.uint8).contiguous(), "Q": q, "tab": tab.contiguous(), "pmax": pmax, "rb": rb,
            "scale": scale, "rows": rows, "n_exc": int(rr.numel())}



def qg_run(x, n, state, layer, cfg=None, pdl=0):
    """x [1, K] BF16 @ W[:n].T by qg.cu; cfg (rows, nth, packed rows) defaults to QG_CFG[layer]."""
    rows, nth, prow = cfg or QG_CFG[layer]
    key = "qg_%s_%d_%d" % (layer, rows, prow)
    if key not in state:
        state[key] = qg_pack(state[layer][:prow], rows)
    p = state[key]
    k = x.shape[1]
    x = x.contiguous()
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    rc = qg_ext().qg_gemv(p["L"].data_ptr(), p["Q"].data_ptr(), p["tab"].data_ptr(), p["pmax"], x.data_ptr(),
                          out.data_ptr(), torch.cuda.current_stream().cuda_stream, k, n, rows, nth, p["rb"], p["scale"], pdl)
    assert rc == 0, f"qg_gemv rc={rc} layer={layer} cfg={(rows, nth, prow)}"
    return out



def qg_prepare(state):
    """qg's packed copies for QG_CFG and one call each (outside graph capture); the build carries QG_CFG's only."""
    qg_ext(sorted({(r, t, state[l].shape[1]) for l, (r, t, p) in QG_CFG.items()}))
    for layer, c in QG_CFG.items():
        w = state[layer]
        qg_run(torch.zeros((1, w.shape[1]), dtype=torch.bfloat16, device=w.device), c[2], state, layer)


QG_CFG.update({"o": (4, 64, 8192), "unpooler": (1, 128, 1024), "qkv_gate": (2, 128, 2304), "pooler": (2, 256, 4096)})
_qk_prepare_prod = prepare
_qk_kernel_fn_prod = kernel_fn


def prepare(weights: Weights):
    state = _qk_prepare_prod(weights)
    if state["qkv_gate"].is_cuda:
        qk_prepare(state)
        qg_prepare(state)
        torch.cuda.synchronize()
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if x.is_cuda and x.shape[0] == 1 and layer in QG_CFG and cfg["n"] <= QG_CFG[layer][2]:
        return qg_run(x, cfg["n"], state, layer)
    if x.is_cuda and x.shape[0] <= 32 and layer in ("qkv_gate", "o", "pooler", "unpooler"):
        c = QK_CFG.get((layer, qk_bucket(x.shape[0])))
        if c and cfg["n"] == state[layer].shape[0]:
            return qk_run(x, cfg["n"], state, c, layer)
    return _qk_kernel_fn_prod(data, state)
# ---------------------------------------------------------------- qk (end)


# ---------------------------------------------------------------- diagnostics


def _bench(fn, flush, reps=60):
    """(median µs, output) of CUDA graph replays of fn, each after reading a buffer larger
    than L2. The output is the graph's, as left by the last replay."""
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        flush.sum()
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1000 for s, e in zip(starts, ends))
    out = static_out.clone() if isinstance(static_out, torch.Tensor) else None
    del g
    return ts[len(ts) // 2], out


def _rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm())


def _sweep(state, router_fp32):
    t0 = time.time()
    dev = router_fp32.device
    print(f"versions: torch {torch.__version__}, triton {triton.__version__}, cuda {torch.version.cuda},"
          f" {torch.cuda.get_device_name()}")
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"graph overhead (1-element zero_): {_bench(lambda: tiny.zero_(), flush)[0]:.2f} us")
    gen = torch.Generator(device=dev).manual_seed(0)
    if SWEEP_ROUTER:
        _sweep_router(state, router_fp32, flush, gen, t0)
    if SWEEP_BF16:
        _sweep_bf16(state, flush, gen, t0)
    if SWEEP_C12:
        _sweep_c12(state, flush, gen, t0)
    print(f"sweep took {time.time() - t0:.0f}s")
    del flush
    torch.cuda.empty_cache()


def _sweep_bf16(state, flush, gen, t0):
    """The TMA skinny kernel against the current path for m <= 32. Errors checked on the first
    call and after the graph replays."""
    import itertools
    dev = flush.device
    grid = list(itertools.product((64, 128), (128, 256), (1, 2, 4), (4,), (4, 6)))
    for m in (1, 8):
        for layer in ("qkv_gate", "o", "pooler", "unpooler"):
            if time.time() - t0 > 250:
                print("out of time")
                return
            w = state[layer]
            n_full, k = w.shape
            n = 1024 if layer == "unpooler" and m <= 8 else n_full
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            ref = x.double() @ w[:n].double().T
            data = {"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}
            current, _ = _bench(lambda: kernel_fn(data, state), flush)
            rows = []
            for cfg in grid:
                bn, bk, split = cfg[:3]
                if n % bn or (k // split) % bk or not 32 <= (n // bn) * split <= 2048:
                    continue
                if cfg[4] * (bn + 32) * bk * 2 > 220 * 1024:
                    continue
                fn = lambda: _tma_skinny(x, w, n, state, cfg)
                try:
                    err1 = _rel_err(fn(), ref)
                    us, out = _bench(fn, flush)
                    rows.append((us, cfg, max(err1, _rel_err(out, ref))))
                except Exception as e:
                    print(f"  {layer} m={m} {cfg} failed: {type(e).__name__}: {str(e)[:100]}")
            rows.sort()
            print(f"{layer[:4]} m={m}: cur {current:.2f}; tma " +
                  " ".join(f"{us:.2f}{cfg}" for us, cfg, err in rows[:3]) + f" e{max(r[2] for r in rows):.0e}",
                  flush=True)


def _sweep_router(state, router_fp32, flush, gen, t0):
    import itertools
    import torch.nn.functional as F
    dev = flush.device
    hi_t, lo_t = state["router_hi"].t().contiguous(), state["router_lo"].t().contiguous()
    for m in (1, 8, 16, 32, 128, 256):
        x = torch.randn((m, ROUTER_K), generator=gen, device=dev).to(torch.bfloat16)
        if m <= 8:
            base, _ = _bench(lambda: F.linear(x.float(), router_fp32), flush)
        else:
            def sglang_split():
                acc = torch.mm(x, hi_t, out_dtype=torch.float32)
                acc += torch.mm(x, lo_t, out_dtype=torch.float32)
                return acc
            try:
                base, _ = _bench(sglang_split, flush)
            except Exception as e:  # out_dtype unsupported
                base = float("nan")
                print(f"  sglang split path failed: {e}")
        ref = x.double() @ router_fp32.double().T
        rows = []
        bms = [16] if m <= 16 else [32] if m <= 32 else [64]
        for bm in bms:
            for bn, split, stages, use_ws in itertools.product((16, 32, 64), (8, 16, 32, 64), (2, 3), (0, 1)):
                if True:
                    if time.time() - t0 > 250:
                        break
                    cfg = (bn, bm, 128, split, 4, stages, use_ws)
                    try:
                        err = _rel_err(_router(x, state, cfg), ref)
                        us, _ = _bench(lambda: _router(x, state, cfg), flush)
                        rows.append((us, cfg, err))
                    except Exception as e:  # e.g. out of shared memory
                        print(f"  m={m} {cfg} failed: {type(e).__name__}: {str(e)[:120]}")
        rows.sort()
        print(f"router m={m}: sglang-path {base:.2f} us; default {_router_cfg(m)}; best of {len(rows)}:")
        for us, cfg, err in rows[:6]:
            print(f"  {us:6.2f} us  {cfg}  err {err:.1e}")
        if rows:
            print(f"  worst {rows[-1][0]:.2f} us")


def _sweep_c12(state, flush, gen, t0):
    """The 12-bit kernel (block layout) at m = 1 and 16 over pipeline depth, strips per warp and
    split-K, against the current path; mode 2 (pure streaming) for reference. Errors vs FP64."""
    dev = flush.device
    for m in (1, 16):
        for layer in ("pooler", "qkv_gate", "o", "unpooler"):
            n_full, k = state[layer].shape
            n = 1024 if layer == "unpooler" and m <= 8 else n_full
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            ref = x.double() @ state[layer][:n].double().T
            data = {"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}
            current, _ = _bench(lambda: kernel_fn(data, state), flush)
            packed = state["c12_" + layer]
            rows = []
            for stages, spw in ((3, 1), (4, 1), (6, 1), (8, 1), (4, 2), (6, 2)):
                for split in (1, 2, 4, 8):
                    if k % (128 * split) or n % (64 * spw) or (k // (128 * split)) < 2:
                        continue
                    cfg = (stages, spw, split)
                    try:
                        err = _rel_err(_skinny12(x, packed, n, state, cfg), ref)
                        us, _ = _bench(lambda: _skinny12(x, packed, n, state, cfg), flush)
                        rows.append((us, cfg, err))
                    except Exception:
                        pass
            rows.sort()
            best = rows[0][1] if rows else None
            stream = (_bench(lambda: _skinny12(x, packed, n, state, best, 2), flush)[0]
                      if best and m <= 8 and best == (4, 1, best[2]) else float("nan"))
            print(f"{layer[:5]} m={m} ({n * k * 1.5 / 1e6:.0f} MB, exc {packed['n_exc']}): current {current:.2f}; c12 " +
                  " ".join(f"{us:.2f}{''.join(map(str, c))}" for us, c, e in rows[:4]) +
                  f" e{max(r[2] for r in rows):.0e}; streaming {stream:.2f}", flush=True)
