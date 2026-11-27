# okc: problem=muse_moe_w4a16
# S5 v38b PERF = v38a (1e036d0a) + IID T128 98100120804 (t128m KS-spread NT1 m<=2; static_assert restored) + IID T256 01444341179c (t2g: 99704469490 pair B-fragment reuse + warp-0 first-unit issue; deterministic match_any route rank restored); T16 96754273568 + T32 grid 4*SMs-8 as v38a. Built by dev/s5/iid/v38a/build_v38a.py.
"""Merged, integrity-reviewed decoder S1 expert kernels, adapted to the isolated MoE task.
All 256 experts are repacked in preparation. Each call views its configured local range.
The small/large reusable entrypoints and their synchronization are preserved.
"""
import triton
import triton.language as tl

"""SGLang's NVFP4 expert path for Muse Spark Open on H200 (Marlin MoE runner), at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f: MuseSpark1xFp4Experts._forward_marlin, starting after the pre-expert norm.

prepare() repacks the experts into Marlin's layout with prepare_moe_nvfp4_layer_for_marlin,
as SGLang does at load. kernel_fn runs moe_align_block_size, two moe_wna16_marlin_gemm
(W4A16, FP32 reduce), silu_and_mul and the Triton post-expert-norm weighted sum.

Differs from SGLang: the expert all-reduce is not run."""

from typing import TypedDict

import types

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


N_EXPERTS = 256
TOP_K = 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8


def _marlin_layer(weights, start, count):
    """The parameters prepare_moe_nvfp4_layer_for_marlin reads, for experts [start, start+count)."""
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        # One global scale per expert for gate and up, as in SGLang's Marlin path.
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _prepare_fallback(weights):
    device = weights["w13"].device
    # One repacked bank: this GPU's 32 experts under EP8.
    banks = {}
    for start, count in ((0, 256),):
        layer = _marlin_layer(weights, start, count)
        expert_map = None
        if count != N_EXPERTS:
            expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
            expert_map[start:start + count] = torch.arange(count, dtype=torch.int32, device=device)
        banks[(start, count)] = {
            "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "count": count, "size_n": layer.intermediate_size_per_partition,
        }
    torch.cuda.synchronize()
    return {
        "banks": banks,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        # MuseSpark1xFp4Experts binds the effective (1 + w) weight of the post-expert norm.
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
    }


def _fallback_fn(data, state):
    cfg = data["config"]
    bank = state["banks"][(cfg["local_start"], cfg["local_count"])]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    expert_map = bank["expert_map"]

    local_ids = data['_local_ids']
    topk_weights = data['topk_weights'].to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / bank['count'] / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)

# ==== S1 MOE_LARGE BEGIN ====
# Weight-stationary NVFP4 (W4A16) grouped GEMM for the local experts at large token counts (33..512).
# ONE persistent kernel runs both GEMMs from a single dynamic work queue: first every GEMM1 unit
# (expert, 256-row tile of w13 = 128 gate + 128 up rows, token chunk <= 64), then every GEMM2 unit
# (expert, 256-row tile of w2, token chunk). A GEMM2 unit waits (acquire) on a per-(expert, chunk)
# counter that the 32 GEMM1 units of that chunk release after storing their inter columns; all
# those units were dispatched earlier to running CTAs and never wait themselves (deadlock-free).
# Each unit streams its weight slice once (cp.async 3-stage ring) and applies it to all of the
# chunk's tokens: E2M1 codes are expanded to BF16 in registers with bit ops (exact) and scaled by
# the E4M3 block scale with an exact BF16 multiply; chunks with <= 8 tokens use mma.sync m16n8k16,
# larger ones register-A wgmma m64nNk16 (N = 16/32/64); FP32 accumulation everywhere. GEMM1 fuses
# silu_and_mul (BF16 inter); GEMM2 writes y per route and SGLang's Triton post-expert-norm
# weighted sum finishes. The weights are only repacked (same bits, new order).
import torch as _torch

LARGE_MIN_TOKENS = 33
PDL_FINAL_MAX_TOKENS = 4096  # the CUDA PDL finalize serves every T (y holds post-norm-weight values)
KSPLIT_Q = 2  # keep equal to the CUDA KSPLIT_Q
KS4_E = 2  # keep equal to the CUDA KS4_E

_MOE_LARGE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define KC 128
#define NCHUNK 32
#define WCHUNK 18432
#define CODEB 16384
#ifndef STAGES
#define STAGES 3
#endif
#define TOKMAX 64
#ifndef KSPLIT_Q
#define KSPLIT_Q 2   // the last KSPLIT_Q/4 * gridDim GEMM2 units are split into two K halves
#endif
#define KS_MAX 1024
#define KS4_E 2      // up to KS4_E/8 * gridDim light GEMM2 tail units (experts with <= 8 tokens) run as 4 K pieces
#ifndef G1ALT
#define G1ALT 0
#endif
#ifndef WGMIN
#define WGMIN 2      // chunks with NT >= WGMIN tokens/8 use wgmma, smaller ones (<= 8 tokens) mma.sync
#endif
#ifndef WGPIPE
#define WGPIPE 0     // keep wgmmas in flight across chunk boundaries (loads issued after a mid-chunk barrier)
#endif
#define XSTAGE (TOKMAX * 256)
#define SMEM_BYTES (STAGES * WCHUNK + STAGES * XSTAGE + 1024 + 2 * TOKMAX * 4)
#define MAX_ITEMS 160
#define T1 32   // GEMM1 tiles per expert (256 rows each: 128 gate + 128 up)
#define T2 16   // GEMM2 tiles per expert (256 rows each)

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Weight chunks: one cp.async.bulk (18 KB) per stage, issued by thread 0, completed on a per-stage mbarrier.
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}

// One packed word (8 E2M1 codes, bit layout chosen in prepare) -> 4 BF16x2 holding e2m1 * 2^-126.
__device__ __forceinline__ void e2m1x8(uint32_t q, uint32_t* r) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  r[0] = q & 0x81C081C0u;
  r[1] = (q & 0x10381038u) * 8u;
  r[2] = s5u & 0x81C081C0u;
  r[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
}

// ---- wgmma (register A = dequantized weights, B = token rows in smem, 128B swizzle, K-major) ----
__device__ __forceinline__ uint64_t wg_desc(uint32_t addr) {
  return uint64_t((addr >> 4) & 0x3fffu) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
// Exact-N register-A wgmma m64n(8*NT)k16 for NT = 2..8 (idea of IID lineage 45171977277).
template <int NT> __device__ __forceinline__ void wg_mma(float* c, const uint32_t* a, uint64_t desc) {
  if constexpr (NT == 2) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 3) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 4) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 5) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 6) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 8) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]), "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]), "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]), "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]), "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]), "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]), "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
}

// Route list: counts / offsets per local expert, the routes (t*8+slot) grouped by expert, and the
// items (expert, token base, tokens, first compact row) sorted heaviest first (an expert's chunks
// adjacent). Also resets the work-queue counter and the GEMM1->GEMM2 chunk counters of this call.
__global__ void moe_route_kernel(const int* ids, int n, int id_start, int* __restrict__ lid_out,
                                 int* __restrict__ routes, int4* __restrict__ items,
                                 int* __restrict__ meta, int* __restrict__ g1cnt, int* __restrict__ kscnt) {
  __shared__ int scnt[32], spos[32];
  const int tid = threadIdx.x;
  pdl_trigger();  // let the GEMM CTAs get resident; they wait for this grid before reading its output
  if (tid < 32) scnt[tid] = 0;
  if (tid < MAX_ITEMS) g1cnt[tid] = 0;
  if (tid < KS_MAX) kscnt[tid] = 0;
  // The ids are read once (n <= 4096 = 4 per thread of the 1024) and kept in registers for the scatter.
  int ev[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = tid + k * 1024;
    int e = r < n ? ids[r] - id_start : -1;  // local expert, or outside [0, 32) for other ranks' / unused slots
    if (e < 0 || e >= 32) e = -1;
    ev[k] = e;
    if (r < n) lid_out[r] = e;  // local ids for the (Triton) finalize when the caller passed global ids
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (ev[k] >= 0) atomicAdd(&scnt[ev[k]], 1);
  __syncthreads();
  if (tid < 32) {
    const unsigned full = 0xffffffffu;
    const int c = scnt[tid];
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(full, inc, o);
      if (tid >= o) inc += v;
    }
    const int off = inc - c;
    spos[tid] = off;
    const int nch = (c + TOKMAX - 1) / TOKMAX;
    int i0 = 0, total = 0;
    for (int j = 0; j < 32; ++j) {
      int cj = __shfl_sync(full, c, j);
      int nj = (cj + TOKMAX - 1) / TOKMAX;
      total += nj;
      if (cj > c || (cj == c && j < tid)) i0 += nj;
    }
    for (int k = 0; k < nch; ++k) {
      items[2 * (i0 + k)] = make_int4(tid, k * TOKMAX, min(c - k * TOKMAX, TOKMAX), off + k * TOKMAX);
      items[2 * (i0 + k) + 1] = make_int4(i0, nch, 0, 0);
    }
    if (tid == 31) { meta[0] = total; meta[1] = 0; }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (ev[k] >= 0) routes[atomicAdd(&spos[ev[k]], 1)] = tid + k * 1024;
}

// One unit: a 256-row weight tile (MT = 2 row groups of 128: gate/up for GEMM1, two output row
// halves for GEMM2) applied to m <= 64 tokens. Warp w owns rows w*16..w*16+15 of each row group.
// X (token rows) smem layout per stage: [k half (64 K)][TOKMAX rows][128 B], 128B swizzle.
// KS = 0: whole K (32 chunks). KS = 1 (GEMM2 tail units): chunks [kbeg, kbeg+16); the unit stores its
// FP32 partial, and whichever K half finishes second (atomic ticket) adds the other's partial and writes y.
template <int MODE, int NT, int KS>
__device__ __forceinline__ void gemm_unit(const uint8_t* __restrict__ wbase, const __nv_bfloat16* act,
                                          const int* rows_s, const int* rid_s, const int m, int out_base,
                                          float gsc, int tile, uint8_t* smem, __nv_bfloat16* out,
                                          int* qctr, int* s_next, int kbeg, float* part, int* kscnt, int* s_flag,
                                          uint32_t bar0, uint32_t& phases,
                                          const __nv_bfloat16* nw, float* __restrict__ ssp) {
  constexpr int NCH = KS == 4 ? NCHUNK / 4 : (KS ? NCHUNK / 2 : NCHUNK);  // KS: 0 full, 1 halves, 4 quarters
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  uint8_t* smem_w = smem;
  // == 16 at run time, but opaque to ptxas: the block-scale prep s * 16 + bias then stays an IMAD (FMA pipe)
  // instead of becoming a LEA on the busier integer ALU pipe.
  const uint32_t k16 = ((uint32_t)threadIdx.x >> 10) * 3u + 16u;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem_w);
  const uint32_t sx = ((uint32_t)__cvta_generic_to_shared(smem + STAGES * WCHUNK) + 1023u) & ~1023u;
  constexpr bool WG = NT >= WGMIN;
  constexpr int ROWS = NT * 8;
  constexpr int MT = 2;

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  auto load_w = [&](int c, int st) {
    if (tid == 0) {
      const uint32_t bar = bar0 + 8u * st;
      // The stage was last read with generic loads (before the barrier that precedes this call): order
      // those reads before the async-proxy (bulk) write.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_expect(bar, WCHUNK);
      bulk_g2s(sw + st * WCHUNK, wbase + (size_t)(kbeg + c) * WCHUNK, WCHUNK, bar);
    }
  };
  // Per-thread X segments: rows (tid >> 4) + 16k, 16-B segment tid & 15. Every row < ROWS is
  // written (zero-filled beyond m): the MMA reads all ROWS token rows.
  constexpr int NSEG = (ROWS + 15) / 16;
  const uint32_t xdst0 = (uint32_t)((tid >> 4) * 128 + (((tid & 7) ^ ((tid >> 4) & 7)) << 4) + ((tid & 8) ? TOKMAX * 128 : 0));
  int xsrc[NSEG];
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 16 * k;
    const int row = r < ROWS ? rows_s[r] : -2;
    xsrc[k] = row >= 0 ? row * 4096 + (tid & 15) * 8 : row;  // -1: zero-fill, -2: not loaded
  }
  auto load_x = [&](int c, int st) {
    const uint32_t xdst = sx + st * XSTAGE + xdst0;
#pragma unroll
    for (int k = 0; k < NSEG; ++k) {
      if (xsrc[k] >= -1) {
        const bool ok = xsrc[k] >= 0;
        cp_async16(xdst + k * 16 * 128, act + (ok ? xsrc[k] + (kbeg + c) * KC : 0), ok ? 16 : 0);
      }
    }
  };

  // The caller already issued W chunks 0..STAGES-2 (bulk, on the stage mbarriers). cp.async groups hold X only.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) load_x(s, s);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) cp_commit();

  const uint32_t xlane = (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * 128 + ((((lane >> 3) & 1) ^ (lane & 7)) << 4));
  if constexpr (NT == 5 || NT == 6) {  // rare exact-N widths: compact code (no unroll)
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
    cp_wait<STAGES - 2>();
    {
      const int stw = c % STAGES;
      mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);  // W chunk c landed (acquire of the bulk copy)
      phases ^= 1u << stw;
    }
    __syncthreads();  // X chunk c from every thread visible; every thread finished reading chunk c-1's stage
    // cp.async writes are generic-proxy; wgmma reads its shared B operand through the async proxy.
    if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue_loads = [&]() {
      const int nc = c + STAGES - 1;
      if (nc < NCH) { load_w(nc, nc % STAGES); load_x(nc, nc % STAGES); }
      cp_commit();
    };
    if (!(WG && WGPIPE)) issue_loads();
    const int st = c % STAGES;
    const uint8_t* wst = smem_w + st * WCHUNK;
    uint4 sc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sc[mt] = *reinterpret_cast<const uint4*>(wst + CODEB + ((warp * MT + mt) * 8 + g) * 16);
    const uint32_t xst = sx + st * XSTAGE;
    if constexpr (WG) {
      // Per k-step: dequantize this step's A fragments into a ping-pong buffer while the previous
      // step's wgmmas run (wait_group 1 frees the buffer written two steps ago).
      uint32_t afr[2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);  // wg_desc(xst) low word; per-step offsets added below
      uint4 q[MT];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (j == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
        }
        if (WGPIPE || ks >= 2) wg_wait1();  // only group (c, ks-1) may stay pending
        if (WGPIPE && ks == 1) {
          // This warpgroup's wgmmas of chunk c-1 are complete (wait_group 1 above); after this barrier
          // both warpgroups' are, so the stage of chunk c-1 can be refilled with chunk c+STAGES-1.
          __syncthreads();
          issue_loads();
        }
        uint32_t (&a)[MT][4] = afr[ks & 1];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
          const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
          const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
          const uint32_t sp = prmt(wsg, wsg8, sel) * k16 + 0x70007000u;  // bf16x2 (s_g, s_g8) * 2^104
          const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
          uint32_t rr[4];
          e2m1x8(qq, rr);
          a[mt][0] = bmul2_lo(rr[0], sp);
          a[mt][1] = bmul2_hi(rr[1], sp);
          a[mt][2] = bmul2_lo(rr[2], sp);
          a[mt][3] = bmul2_hi(rr[3], sp);
        }
        wg_fence();  // register A fragments written above are read by the wgmmas below
        const uint64_t desc = (uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo + (uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) wg_mma<NT>(&acc[mt][0][0], a[mt], desc);
        wg_commit();
      }
      if (!WGPIPE) wg_wait0();  // A registers and this X stage are reused / overwritten after this point
    } else {
      const uint32_t xbase = xst + xlane;
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
        uint4 q[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ks = kg * 4 + j;
          uint32_t a[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
            const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
            const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
            const uint32_t sp = prmt(wsg, wsg8, sel) * k16 + 0x70007000u;
            const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
            uint32_t rr[4];
            e2m1x8(qq, rr);
            a[mt][0] = bmul2_lo(rr[0], sp);
            a[mt][1] = bmul2_hi(rr[1], sp);
            a[mt][2] = bmul2_lo(rr[2], sp);
            a[mt][3] = bmul2_hi(rr[3], sp);
          }
          const uint32_t xa = (xbase ^ (uint32_t)((ks & 3) << 5)) + (ks >> 2) * TOKMAX * 128;
          if constexpr (NT == 1) {
            uint32_t b0, b1;
            ldsm_x2(xa, b0, b1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][0], a[mt], b0, b1);
          } else {
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
              if (NT > 2 && np * 16 >= m) break;
              uint32_t b0, b1, b2, b3;
              ldsm_x4(xa + np * 16 * 128, b0, b1, b2, b3);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                mma16816(acc[mt][np * 2], a[mt], b0, b1);
                mma16816(acc[mt][np * 2 + 1], a[mt], b2, b3);
              }
            }
          }
        }
      }
    }
  }
  } else {
#pragma unroll 3
    for (int c = 0; c < NCH; ++c) {
    cp_wait<STAGES - 2>();
    {
      const int stw = c % STAGES;
      mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);  // W chunk c landed (acquire of the bulk copy)
      phases ^= 1u << stw;
    }
    __syncthreads();  // X chunk c from every thread visible; every thread finished reading chunk c-1's stage
    // cp.async writes are generic-proxy; wgmma reads its shared B operand through the async proxy.
    if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue_loads = [&]() {
      const int nc = c + STAGES - 1;
      if (nc < NCH) { load_w(nc, nc % STAGES); load_x(nc, nc % STAGES); }
      cp_commit();
    };
    if (!(WG && WGPIPE)) issue_loads();
    const int st = c % STAGES;
    const uint8_t* wst = smem_w + st * WCHUNK;
    uint4 sc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sc[mt] = *reinterpret_cast<const uint4*>(wst + CODEB + ((warp * MT + mt) * 8 + g) * 16);
    const uint32_t xst = sx + st * XSTAGE;
    if constexpr (WG) {
      // Per k-step: dequantize this step's A fragments into a ping-pong buffer while the previous
      // step's wgmmas run (wait_group 1 frees the buffer written two steps ago).
      uint32_t afr[2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);  // wg_desc(xst) low word; per-step offsets added below
      uint4 q[MT];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (j == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
        }
        if (WGPIPE || ks >= 2) wg_wait1();  // only group (c, ks-1) may stay pending
        if (WGPIPE && ks == 1) {
          // This warpgroup's wgmmas of chunk c-1 are complete (wait_group 1 above); after this barrier
          // both warpgroups' are, so the stage of chunk c-1 can be refilled with chunk c+STAGES-1.
          __syncthreads();
          issue_loads();
        }
        uint32_t (&a)[MT][4] = afr[ks & 1];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
          const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
          const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
          const uint32_t sp = prmt(wsg, wsg8, sel) * k16 + 0x70007000u;  // bf16x2 (s_g, s_g8) * 2^104
          const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
          uint32_t rr[4];
          e2m1x8(qq, rr);
          a[mt][0] = bmul2_lo(rr[0], sp);
          a[mt][1] = bmul2_hi(rr[1], sp);
          a[mt][2] = bmul2_lo(rr[2], sp);
          a[mt][3] = bmul2_hi(rr[3], sp);
        }
        wg_fence();  // register A fragments written above are read by the wgmmas below
        const uint64_t desc = (uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo + (uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) wg_mma<NT>(&acc[mt][0][0], a[mt], desc);
        wg_commit();
      }
      if (!WGPIPE) wg_wait0();  // A registers and this X stage are reused / overwritten after this point
    } else {
      const uint32_t xbase = xst + xlane;
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
        uint4 q[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ks = kg * 4 + j;
          uint32_t a[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
            const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
            const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
            const uint32_t sp = prmt(wsg, wsg8, sel) * k16 + 0x70007000u;
            const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
            uint32_t rr[4];
            e2m1x8(qq, rr);
            a[mt][0] = bmul2_lo(rr[0], sp);
            a[mt][1] = bmul2_hi(rr[1], sp);
            a[mt][2] = bmul2_lo(rr[2], sp);
            a[mt][3] = bmul2_hi(rr[3], sp);
          }
          const uint32_t xa = (xbase ^ (uint32_t)((ks & 3) << 5)) + (ks >> 2) * TOKMAX * 128;
          if constexpr (NT == 1) {
            uint32_t b0, b1;
            ldsm_x2(xa, b0, b1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][0], a[mt], b0, b1);
          } else {
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
              if (NT > 2 && np * 16 >= m) break;
              uint32_t b0, b1, b2, b3;
              ldsm_x4(xa + np * 16 * 128, b0, b1, b2, b3);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                mma16816(acc[mt][np * 2], a[mt], b0, b1);
                mma16816(acc[mt][np * 2 + 1], a[mt], b2, b3);
              }
            }
          }
        }
      }
    }
  }
  }
  if constexpr (WG && WGPIPE) wg_wait0();  // accumulators final; last stages' wgmma reads done
  cp_wait<0>();
  __syncthreads();
  // Claim the next unit now; the atomic's latency hides behind the epilogue stores.
  int claimed = 0;
  if (tid == 0) claimed = atomicAdd(qctr, 1);

  bool second = true;
  if constexpr (KS) {
    // part: [2 halves][TOKMAX][256] FP32 for this split unit; store mine, then take a ticket.
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int tok = nt * 8 + 2 * t + cc;
          if (tok < m) {
            const int r = warp * 16 + g + 8 * h;
            float* pp = part + ((size_t)(KS == 4 ? kbeg / NCH : (kbeg ? 1 : 0)) * TOKMAX + tok) * 256 + r;
            pp[0] = acc[0][nt][h * 2 + cc];
            pp[128] = acc[1][nt][h * 2 + cc];
          }
        }
    __syncthreads();  // all partial stores of this half precede the ticket below
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(kscnt, 1);
      __threadfence();  // second half: order the other half's partial (released before its ticket) before our reads
      *s_flag = old;
    }
    __syncthreads();
    second = *s_flag == (KS == 4 ? 3 : 1);
    if (KS == 4 && second) {
      // Quarters: sum all 4 pieces from L2 (own stored above) in piece order -> deterministic.
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int tok = nt * 8 + 2 * t + cc;
            if (tok < m) {
              const int r = warp * 16 + g + 8 * h;
              const float* pp = part + (size_t)tok * 256 + r;
              float s0 = __ldcg(pp), s1 = __ldcg(pp + 128);
#pragma unroll
              for (int p = 1; p < 4; ++p) {
                s0 += __ldcg(pp + (size_t)p * TOKMAX * 256);
                s1 += __ldcg(pp + (size_t)p * TOKMAX * 256 + 128);
              }
              acc[0][nt][h * 2 + cc] = s0;
              acc[1][nt][h * 2 + cc] = s1;
            }
          }
    } else if (second) {
      const float* po = part + (size_t)(kbeg ? 0 : 1) * TOKMAX * 256;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int tok = nt * 8 + 2 * t + cc;
            if (tok < m) {
              const int r = warp * 16 + g + 8 * h;
              const float* pp = po + (size_t)tok * 256 + r;
              acc[0][nt][h * 2 + cc] += __ldcg(pp);
              acc[1][nt][h * 2 + cc] += __ldcg(pp + 128);
            }
          }
    }
  }

  // Epilogue.
  if (second) {
  if constexpr (MODE == 0) {
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int tok = nt * 8 + 2 * t + cc;
        if (tok < m) {
          const int r = warp * 16 + g + 8 * h;
          if constexpr (MODE == 0) {
            float gt = __bfloat162float(__float2bfloat16(acc[0][nt][h * 2 + cc] * gsc));
            float up = __bfloat162float(__float2bfloat16(acc[1][nt][h * 2 + cc] * gsc));
            float v = gt / (1.0f + expf(-gt)) * up;
            out[(size_t)(out_base + tok) * 4096 + tile * 128 + r] = __float2bfloat16(v);
          }
        }
      }
    }
  }
  } else {
  // GEMM2 with the post-expert norm weight fused: z = acc * gs2 * nw (FP32), stored as bf16 (the finalize no longer
  // re-reads it to normalize); this tile's 256-column sum of z^2 per token goes to ssp[route][tile]: lanes reduce
  // over g by shuffles, the 8 warps in fixed order through smem (X stage 0: every X load of this unit has completed
  // (cp.async.wait_group 0 + barrier above) and the next unit's X loads follow the unit-end barrier).
  float* red = reinterpret_cast<float*>(smem + STAGES * WCHUNK);  // [8 warps][TOKMAX]
  float wv[2][2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int h = 0; h < 2; ++h) wv[a][h] = gsc * __bfloat162float(__ldcg(nw + tile * 256 + a * 128 + warp * 16 + g + 8 * h));  // plain L2 load (no .nc)
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int tok = nt * 8 + 2 * t + cc;
      float p = 0.f;
      if (tok < m) {
        __nv_bfloat16* o = out + (size_t)rid_s[tok] * 4096 + tile * 256 + warp * 16 + g;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float z0 = acc[0][nt][h * 2 + cc] * wv[0][h];
          const float z1 = acc[1][nt][h * 2 + cc] * wv[1][h];
          o[8 * h] = __float2bfloat16(z0);
          o[128 + 8 * h] = __float2bfloat16(z1);
          p += z0 * z0 + z1 * z1;
        }
      }
      p += __shfl_xor_sync(0xffffffffu, p, 4);
      p += __shfl_xor_sync(0xffffffffu, p, 8);
      p += __shfl_xor_sync(0xffffffffu, p, 16);
      if (g == 0 && tok < m) red[warp * TOKMAX + tok] = p;
    }
  __syncthreads();
  if (tid < m) {
    float sum = red[tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += red[w * TOKMAX + tid];
    ssp[(size_t)rid_s[tid] * 16 + tile] = sum;
  }
  }
  }
  if (tid == 0) *s_next = claimed;  // read by all threads after the caller's next barrier
}

template <int MODE, int KS>
__device__ __forceinline__ void run_unit(const uint8_t* wbase, const __nv_bfloat16* act, const int* rows_s,
                                         const int* rid_s, int m, int ex, int ob, float gsc, int tile, uint8_t* smem,
                                         __nv_bfloat16* out, int* qctr, int* s_next, int kbeg, float* part,
                                         int* kscnt, int* s_flag, uint32_t bar0, uint32_t& ph,
                                         const __nv_bfloat16* nw, float* __restrict__ ssp) {
  if constexpr (KS == 4) {  // quarter units are always <= 8 tokens (experts with <= 8 local tokens)
    gemm_unit<MODE, 1, 4>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp);
  } else {
    if constexpr (MODE == 0) {
      // GEMM1: exact N (n8..n48, 8*NT >= m) for one-item experts (<= 64 local tokens; 49..64 tokens use n64), else N in {8, 16, 32, 64}.
      const int nx = (m + 7) >> 3;
      switch (ex ? (nx == 7 ? 8 : nx) : (nx <= 2 ? nx : (nx <= 4 ? 4 : 8))) {  // n56 -> n64
        case 1: gemm_unit<MODE, 1, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        case 2: gemm_unit<MODE, 2, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        case 3: gemm_unit<MODE, 3, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        case 4: gemm_unit<MODE, 4, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        case 5: gemm_unit<MODE, 5, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        case 6: gemm_unit<MODE, 6, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
        default: gemm_unit<MODE, 8, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp); break;
      }
    } else {
      if (m <= 8) gemm_unit<MODE, 1, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp);
      else if (m <= 16) gemm_unit<MODE, 2, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp);
      else if (m <= 32) gemm_unit<MODE, 4, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp);
      else gemm_unit<MODE, 8, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp);
    }
  }
}

__global__ void __launch_bounds__(256, 2)
moe_fused_kernel(const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
                 const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
                 const __nv_bfloat16* x, __nv_bfloat16* inter, const int* routes, const int4* items,
                 int* meta, int* g1cnt, __nv_bfloat16* y, float* part, int* kscnt,
                 const __nv_bfloat16* nw, float* __restrict__ ssp) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_next, s_flag;
  __shared__ int s_geo[6];  // n1, n2, hs2, hs4, nfull, n_units (written once by thread 0)
  __shared__ int4 s_items[2 * MAX_ITEMS];
  __shared__ __align__(8) uint64_t s_bar[STAGES];
  int* rows_s = reinterpret_cast<int*>(smem + STAGES * WCHUNK + STAGES * XSTAGE + 1024);
  int* rid_s = rows_s + TOKMAX;
  const int tid = threadIdx.x;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&s_bar[0]);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbar_init(bar0 + 8u * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pdl_trigger();  // the finalize kernel may launch now; its griddepcontrol.wait covers this whole grid
  uint32_t phases = 0;  // parity of the next completion of each stage's mbarrier
  pdl_wait();  // route kernel output (items, routes, reset counters)
  const int n_items = meta[0];
  for (int i = tid; i < 2 * n_items; i += 256) s_items[i] = items[i];
  if (tid == 0) s_next = atomicAdd(meta + 1, 1);
  __syncthreads();
  {
  const int n1 = n_items * T1;
  const int n2 = n_items * T2;
  // Light suffix: experts with <= 8 local tokens (one item, NT1) come last in the count-sorted item list.
  const int nl = __syncthreads_count(tid < n_items && s_items[2 * tid].z <= 8 && s_items[2 * tid + 1].y == 1);
  // The last hs4 GEMM2 units (all light) run as 4 K quarters, the hs2 units before them as 2 K halves; the
  // piece count stays <= v38's (2 * KSPLIT_Q*grid/4).
  const int hs4 = min(min(min((int)(KS4_E * gridDim.x) / 8, nl * T2), n2), KS_MAX / 2);
  int hs2 = max(0, min((int)(KSPLIT_Q * gridDim.x) / 4 - 2 * hs4, n2 - hs4));
  if (hs2 > 0) {
    // Align the 2-way split boundary to a tile boundary of its expert group (an expert's G2 units are tile-major
    // over its items): for every tile, all items of an expert are split or none is, so a token's rounding does not
    // depend on which item (smem-atomic route order) it landed in. Rounds up: hs2 only shrinks. (The quarter region
    // lies inside the light suffix of one-item experts, where every unit boundary is a tile boundary.)
    const int b = n2 - hs4 - hs2;
    const int4 gb = s_items[2 * (b / T2) + 1];  // (first item, items) of the expert owning unit b
    const int lb = b - gb.x * T2;
    hs2 = n2 - hs4 - (gb.x * T2 + (lb + gb.y - 1) / gb.y * gb.y);
  }
  if (tid == 0) {
    s_geo[0] = n1; s_geo[1] = n2; s_geo[2] = hs2; s_geo[3] = hs4;
    s_geo[4] = n1 + n2 - hs2 - hs4; s_geo[5] = n1 + n2 + hs2 + 3 * hs4;
  }
  __syncthreads();
  }
  int u = s_next;
  while (u < s_geo[5]) {
    const int n1 = s_geo[0], n2 = s_geo[1], hs2 = s_geo[2], hs4 = s_geo[3], nfull = s_geo[4];
    const bool g2 = u >= n1;
    const bool ks = u >= nfull;
    const int v = u - nfull;
    const bool k4 = ks && v >= 2 * hs2;
    const int w4 = v - 2 * hs2;
    const int slot = ks ? (k4 ? hs2 + (w4 >> 2) : v >> 1) : 0;  // kscnt index; partial pieces start at 2*slot (+2*(slot-hs2) for quarters)
    const int kbeg = ks ? (k4 ? (w4 & 3) * (NCHUNK / 4) : (v & 1) * (NCHUNK / 2)) : 0;
    // G1ALT: GEMM1 units alternate heaviest / lightest; GEMM2 order unchanged.
    const int uu = ks ? (n2 - hs4 - hs2 + slot) : (g2 ? u - n1 : (G1ALT ? ((u & 1) ? n1 - 1 - (u >> 1) : (u >> 1)) : u));
    const int tiles = g2 ? T2 : T1;
    const int4 grp = s_items[2 * (uu / tiles) + 1];
    const int local = uu - grp.x * tiles;
    const int tile = local / grp.y;
    const int item = grp.x + local - tile * grp.y;
    const int4 it = s_items[2 * item];
    const int e = it.x, m = it.z, ob = it.w;
    const int ex = grp.y == 1;  // one-item expert (<= 64 local tokens)
    const uint8_t* wbase = (g2 ? w2 : w13) + (size_t)(e * tiles + tile) * NCHUNK * WCHUNK;
    // Weight prologue (immutable weights, independent of the GEMM1 -> GEMM2 dependency). The previous
    // unit's last barrier ordered every thread's reads of these stages before this refill.
    if (tid == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of these stages -> bulk writes
#pragma unroll
      for (int st = 0; st < STAGES - 1; ++st) {
        mbar_expect(bar0 + 8u * st, WCHUNK);
        bulk_g2s(sw + st * WCHUNK, wbase + (size_t)(kbeg + st) * WCHUNK, WCHUNK, bar0 + 8u * st);
      }
    }
    if (g2) {
      // Wait until the 32 GEMM1 units of this (expert, chunk) have released their inter columns.
      if (tid == 0) {
        while (ld_acquire(g1cnt + item) < T1) __nanosleep(128);
      }
      __syncthreads();
    }
    for (int i = tid; i < TOKMAX; i += 256) {
      const int r = i < m ? routes[ob + i] : -1;
      rid_s[i] = r;
      rows_s[i] = i < m ? (g2 ? (ob + i) : (r >> 3)) : -1;
    }
    __syncthreads();
    if (g2) {
      if (k4) run_unit<1, 4>(wbase, inter, rows_s, rid_s, m, ex, ob, gs2[e], tile, smem, y, meta + 1, &s_next, kbeg,
                             part + (size_t)(4 * slot - 2 * hs2) * TOKMAX * 256, kscnt + slot, &s_flag, bar0, phases, nw, ssp);
      else if (ks) run_unit<1, 1>(wbase, inter, rows_s, rid_s, m, ex, ob, gs2[e], tile, smem, y, meta + 1, &s_next, kbeg,
                             part + (size_t)slot * 2 * TOKMAX * 256, kscnt + slot, &s_flag, bar0, phases, nw, ssp);
      else run_unit<1, 0>(wbase, inter, rows_s, rid_s, m, ex, ob, gs2[e], tile, smem, y, meta + 1, &s_next, 0, nullptr, nullptr, &s_flag, bar0, phases, nw, ssp);
    } else {
      run_unit<0, 0>(wbase, x, rows_s, rid_s, m, ex, ob, gs13[e], tile, smem, inter, meta + 1, &s_next, 0, nullptr, nullptr, &s_flag, bar0, phases, nw, ssp);
      __syncthreads();  // every thread's inter stores of this unit precede the release below
      if (tid == 0) {
        __threadfence();
        atomicAdd(g1cnt + item, 1);
      }
    }
    __syncthreads();  // s_next (claimed in run_unit) visible; this unit's rows no longer read
    u = s_next;
  }
}

// Weighted sum of the post-norm expert outputs, one CTA (512 threads x 8 columns) per token, launched with PDL
// after the fused kernel. y holds z_s = y_s * nw (bf16, from the fused G2 epilogue) and ssp the per-tile FP32 sums
// of z_s^2: coef_s = tw_s * rsqrt(sum_tiles / 4096 + 1e-8), out = sum over local slots of coef_s * z_s (zeros if
// none). Only inputs are read before griddepcontrol.wait; y and ssp (produced by the fused kernel) after.
__global__ void __launch_bounds__(512) moe_final_kernel(const __nv_bfloat16* y, const float* ssp, const float* tw,
                                                        const int* ids, int id_start, __nv_bfloat16* out) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int col = tid * 8;
  __shared__ float coef[8];
  unsigned live = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int e = ids[t * 8 + s] - id_start;
    live |= (e >= 0 && e < 32) ? (1u << s) : 0u;
  }
  const int sl = tid >> 4;  // threads 0..127: slot sl, tile tid & 15
  const float tws = tid < 128 ? tw[t * 8 + sl] : 0.f;
  pdl_wait();  // y and ssp are produced by the fused kernel
  __syncthreads();  // kept from v44i's finalize (strict no-barrier-removal rule)
  if (tid < 128) {
    const bool lv = (live >> sl) & 1u;
    float v = lv ? ssp[(size_t)(t * 8 + sl) * 16 + (tid & 15)] : 0.f;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if ((tid & 15) == 0) coef[sl] = lv ? tws * rsqrtf(v * (1.f / 4096.f) + 1e-8f) : 0.f;
  }
  __syncthreads();  // kept from v44i's finalize (strict no-barrier-removal rule)
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    yv[s] = ((live >> s) & 1u) ? *reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + s) * 4096 + col)
                               : make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float c = coef[s];
    const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&yv[s]);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += c * __bfloat162float(ab[i]);
  }
  uint4 o;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
  o.x = *reinterpret_cast<uint32_t*>(&b0);
  o.y = *reinterpret_cast<uint32_t*>(&b1);
  o.z = *reinterpret_cast<uint32_t*>(&b2);
  o.w = *reinterpret_cast<uint32_t*>(&b3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + col) = o;
}

static bool g_attr_set = false;
static int g_num_sms = 132;

// ids: local ids (id_start 0) or the raw global topk ids (id_start = local_start); 3 launches: route, fused
// GEMMs (PDL), finalize (PDL).
void moe_large_run(torch::Tensor x, torch::Tensor local_ids, torch::Tensor w13, torch::Tensor gs13,
                   torch::Tensor w2, torch::Tensor gs2, torch::Tensor routes, torch::Tensor items,
                   torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor inter, torch::Tensor y,
                   torch::Tensor part, torch::Tensor kscnt, torch::Tensor tw, torch::Tensor nw, torch::Tensor ssp,
                   torch::Tensor out,
                   int64_t id_start, torch::Tensor lid_out, int64_t pdl_final) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)local_ids.numel();
  TORCH_CHECK(n <= 4096, "too many routes");
  if (!g_attr_set) {
    cudaFuncSetAttribute(moe_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_num_sms, cudaDevAttrMultiProcessorCount, dev);
    g_attr_set = true;
  }
  moe_route_kernel<<<1, 1024, 0, stream>>>(local_ids.data_ptr<int>(), n, (int)id_start, lid_out.data_ptr<int>(),
                                           routes.data_ptr<int>(),
                                           (int4*)items.data_ptr<int>(), meta.data_ptr<int>(), g1cnt.data_ptr<int>(),
                                           kscnt.data_ptr<int>());
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g_num_sms * 2);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, moe_fused_kernel, (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr<float>(),
                     (const uint8_t*)w2.data_ptr(), (const float*)gs2.data_ptr<float>(),
                     (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
                     (const int*)routes.data_ptr<int>(), (const int4*)items.data_ptr<int>(),
                     meta.data_ptr<int>(), g1cnt.data_ptr<int>(), (__nv_bfloat16*)y.data_ptr(),
                     (float*)part.data_ptr(), kscnt.data_ptr<int>(), (const __nv_bfloat16*)nw.data_ptr(),
                     (float*)ssp.data_ptr());
  (void)pdl_final;  // y holds post-norm-weight values: the CUDA finalize below always runs
  cudaLaunchConfig_t fcfg = {};
  fcfg.gridDim = dim3((int)x.size(0));
  fcfg.blockDim = dim3(512);
  fcfg.dynamicSmemBytes = 0;
  fcfg.stream = stream;
  fcfg.attrs = attr;
  fcfg.numAttrs = 1;
  cudaLaunchKernelEx(&fcfg, moe_final_kernel, (const __nv_bfloat16*)y.data_ptr(), (const float*)ssp.data_ptr(),
                     (const float*)tw.data_ptr<float>(), (const int*)local_ids.data_ptr<int>(), (int)id_start,
                     (__nv_bfloat16*)out.data_ptr());
}
"""

_MOE_LARGE_CPP = r"""
#include <torch/extension.h>
void moe_large_run(torch::Tensor x, torch::Tensor local_ids, torch::Tensor w13, torch::Tensor gs13,
                   torch::Tensor w2, torch::Tensor gs2, torch::Tensor routes, torch::Tensor items,
                   torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor inter, torch::Tensor y,
                   torch::Tensor part, torch::Tensor kscnt, torch::Tensor tw, torch::Tensor nw, torch::Tensor ssp,
                   torch::Tensor out,
                   int64_t id_start, torch::Tensor lid_out, int64_t pdl_final);
"""

_MOE_LARGE_EXT = None


def _moe_large_ext(extra_flags=None, verbose=False):
    global _MOE_LARGE_EXT
    if extra_flags is None:
        extra_flags = ()
    if _MOE_LARGE_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _MOE_LARGE_EXT = load_inline(
            name="pl_moe_large_v56_ext_s5candl" + "".join(f.replace("-", "_").replace("=", "_") for f in extra_flags),
            cpp_sources=_MOE_LARGE_CPP, cuda_sources=_MOE_LARGE_CUDA,
            functions=["moe_large_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo",
                               *extra_flags],
            verbose=verbose)
    return _MOE_LARGE_EXT


# Word bit c holds bit _CELL_BIT[c] of code _CELL_CODE[c] (codes n = 0..7 of the fragment word).
_CELL_MAP = {0: (2, 22), 1: (2, 23), 2: (2, 24), 3: (1, 6), 4: (1, 7), 5: (1, 8), 6: (0, 6), 7: (0, 7), 8: (0, 8), 9: (2, 31), 10: (3, 7), 11: (3, 8), 12: (1, 15), 13: (3, 15), 14: (3, 6), 15: (0, 15), 16: (2, 6), 17: (2, 7), 18: (2, 8), 19: (1, 22), 20: (1, 23), 21: (1, 24), 22: (0, 22), 23: (0, 23), 24: (0, 24), 25: (2, 15), 26: (3, 23), 27: (3, 24), 28: (1, 31), 29: (3, 31), 30: (3, 22), 31: (0, 31)}  # S5 candA layout (lossless bit permutation of each word)


def _pack_words(c):
    """codes int64 [..., 8] (n: bf16x2 register n % 4, half n // 4) -> int32 words in the kernel's layout."""
    words = _torch.zeros(c.shape[:-1], dtype=_torch.int64, device=c.device)
    for cell, (reg, p) in _CELL_MAP.items():
        n = reg + 4 * (p >= 16)
        b = {6: 0, 7: 1, 8: 2, 15: 3}[p % 16]
        words |= ((c[..., n] >> b) & 1) << cell
    return _torch.where(words >= 2**31, words - 2**32, words).to(_torch.int32)


def _repack_expert(packed, sf, mode):
    """packed uint8 [rows, 2048] (two E2M1 codes per byte), sf e4m3 [rows, 256] -> uint8 stream
    [tiles, 32 chunks, 18432] in the kernel's per-thread fragment order (same bits). A tile is 256
    rows: w13 (mode 0) 128 gate + the matching 128 up rows; w2 (mode 1) 256 consecutive rows."""
    rows = packed.shape[0]
    p = packed.view(_torch.uint8)
    codes = _torch.stack((p & 0xF, p >> 4), dim=-1).reshape(rows, 4096).to(_torch.int32)
    # k = chunk*128 + kg*64 + j*16 + kh*8 + t*2 + kp
    kshape = (32, 2, 4, 2, 4, 2)
    if mode == 0:   # w13: row = mt*4096 + tl*128 + w*16 + rh*8 + g
        c = codes.view(2, 32, 8, 2, 8, *kshape)
        # dims: mt0 tl1 w2 rh3 g4 chunk5 kg6 j7 kh8 t9 kp10
        c = c.permute(1, 5, 2, 0, 6, 4, 9, 7, 10, 8, 3)
        s = sf.view(_torch.uint8).view(2, 32, 8, 2, 8, 32, 8)  # mt tl w rh g chunk ks
        s = s.permute(1, 5, 2, 0, 4, 3, 6)
        tiles = 32
    else:           # w2: row = tl*256 + mt*128 + w*16 + rh*8 + g
        c = codes.view(16, 2, 8, 2, 8, *kshape)
        # dims: tl0 mt1 w2 rh3 g4 chunk5 kg6 j7 kh8 t9 kp10
        c = c.permute(0, 5, 2, 1, 6, 4, 9, 7, 10, 8, 3)
        s = sf.view(_torch.uint8).view(16, 2, 8, 2, 8, 32, 8)  # tl mt w rh g chunk ks
        s = s.permute(0, 5, 2, 1, 4, 3, 6)
        tiles = 16
    c = c.contiguous().view(tiles, 32, -1, 8)  # last dim: nibble n = kp*4 + kh*2 + rh
    words = _pack_words(c.to(_torch.int64))
    wbytes = words.view(tiles, 32, -1).contiguous().view(_torch.uint8).view(tiles, 32, -1)
    sbytes = s.contiguous().view(tiles, 32, -1)
    return _torch.cat((wbytes, sbytes), dim=-1).contiguous()


def prepare_experts_large(weights, state):
    sf_ok = True
    for name in ("w13_sf", "w2_sf"):
        b = weights[name].view(_torch.uint8)
        # The fast BF16 scale path needs normal E4M3 scales (exponent field != 0, not NaN, positive).
        if bool((((b & 0x78) == 0) | ((b & 0x7F) == 0x7F) | (b >= 0x80)).any()):
            sf_ok = False
    state["large_ok"] = sf_ok
    if not sf_ok:
        return state
    ext = _moe_large_ext()
    w13, w2 = weights["w13"], weights["w2"]
    n_exp = w13.shape[0]
    pk13 = _torch.empty((n_exp, 32, 32, 18432), dtype=_torch.uint8, device=w13.device)
    pk2 = _torch.empty((n_exp, 16, 32, 18432), dtype=_torch.uint8, device=w13.device)
    for e in range(n_exp):
        pk13[e] = _repack_expert(w13[e], weights["w13_sf"][e], 0)
        pk2[e] = _repack_expert(w2[e], weights["w2_sf"][e], 1)
    state["large"] = {
        "w13": pk13, "w2": pk2,
        # 2^22 undoes the kernel's exponent offset (codes carry 2^-126, scales 2^104).
        "gs13": (weights["w13_gs"].float() * 2.0 ** 22).contiguous(),
        "gs2": (weights["w2_gs"].float() * 2.0 ** 22).contiguous(),
        "items": _torch.zeros((320, 4), dtype=_torch.int32, device=w13.device),
        "meta": _torch.zeros(4, dtype=_torch.int32, device=w13.device),
        "g1cnt": _torch.zeros(160, dtype=_torch.int32, device=w13.device),
        "kscnt": _torch.zeros(1024, dtype=_torch.int32, device=w13.device),
        "ext": ext,
    }
    _torch.cuda.synchronize()
    return state


def _experts_large_run(x, topk_weights, ids, id_start, state):
    L = state["large"]
    T = x.shape[0]
    n = T * 8
    dev = x.device
    routes = _torch.empty(n, dtype=_torch.int32, device=dev)
    lid = _torch.empty((T, 8), dtype=_torch.int32, device=dev)
    inter = _torch.empty((n, 4096), dtype=_torch.bfloat16, device=dev)
    y = _torch.empty((T, 8, 4096), dtype=_torch.bfloat16, device=dev)
    out = _torch.empty((T, 4096), dtype=_torch.bfloat16, device=dev)
    ssp = _torch.empty((n, 16), dtype=_torch.float32, device=dev)  # per-(route, G2 tile) sums of z^2
    # FP32 partials of the K-split GEMM2 tail units: 2*hs2 + 4*hs4 pieces of [64 tokens][256 rows].
    n_sm = _torch.cuda.get_device_properties(dev).multi_processor_count
    part = _torch.empty((KSPLIT_Q * n_sm + KS4_E * n_sm, 64, 256), dtype=_torch.float32, device=dev)
    ids = ids.to(_torch.int32).contiguous()
    tw = topk_weights.to(_torch.float32).contiguous()
    nw = state["post_expert_w"].to(_torch.bfloat16).contiguous()
    L["ext"].moe_large_run(x.contiguous(), ids, L["w13"], L["gs13"], L["w2"], L["gs2"],
                           routes, L["items"], L["meta"], L["g1cnt"], inter, y, part, L["kscnt"],
                           tw, nw, ssp, out, int(id_start), lid, 1)
    return out


def experts_large(x, topk_weights, local_ids, state):
    """local_ids: [T, 8] local expert ids (-1 = not on this rank). Returns [T, 4096] bf16."""
    return _experts_large_run(x, topk_weights, local_ids, 0, state)


def experts_large_ids(x, topk_weights, topk_ids, local_start, state):
    """Same, from the raw global topk ids (the route kernel maps them itself, so the caller needs no
    separate id-map launch). state must be the local view (weights of experts local_start .. +31)."""
    return _experts_large_run(x, topk_weights, topk_ids, local_start, state)
# ==== S1 MOE_LARGE END ====

# ==== S1 MOE_SMALL BEGIN ====
# NVFP4 MoE experts for small token counts (T <= 32): three kernels.
#   gemm1: x @ w13^T (gate/up rows interleaved per 16-row mma block) + silu*up -> inter bf16 [T*8, 4096]
#   gemm2: inter @ w2^T, * global scale * (1 + post_expert_norm) -> ybuf fp32 [T*8, 4096] + per-tile sum of squares
#   final: per token, sum over local slots of topk_w * rsqrt(mean(z^2) + eps) * z -> bf16 [T, 4096]
# Weights stay NVFP4 (E2M1 codes + E4M3 block scales + FP32 global), repacked losslessly into the
# mma fragment order. Swap-AB mma.sync m16n8k16 bf16 with FP32 accumulation. Routing lists are
# rebuilt per CTA in shared memory from the local ids (no host sync, graph-capturable).
import torch as _ms_torch

_MS_BIG16 = 0

_MS_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

DEV uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// 8 E2M1 codes (one repacked word) -> 4 bf16x2 A-fragment regs = e2m1 * 2^-126 * scale.
// Bit positions (sign, c2, c1, c0) lo|hi: reg0 (15,8,7,6)|(31,24,23,22); reg1 (12,5,4,3)|(28,21,20,19);
// reg2 (9,2,1,0)|(25,18,17,16); reg3 (11,10,14,13)|(27,26,30,29) (ms9 layout).
DEV void dq8(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t (&a)[4]) {
  const uint32_t M = 0x81C081C0u;
  a[0] = bmul2(w & M, s_lo);
  a[1] = bmul2((w << 3) & M, s_hi);
  a[2] = bmul2((w << 6) & M, s_lo);
  const uint32_t c9 = ((uint32_t)threadIdx.x >> 10) * 3u + 0x821u;  // == 0x821 (x1 + x32 + x2048), opaque: stays one IMAD
  a[3] = bmul2((((w >> 7) & 0x00D800D8u) * c9) & M, s_hi);
}
// two e4m3 bytes (lo = row r, hi = row r+8) -> bf16x2 {s,s} for each, times 2^119.
DEV void scales2(uint32_t b16, uint32_t& s_lo, uint32_t& s_hi) {
  uint32_t h2;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(h2) : "r"(b16));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  const float k = 6.646139978924579e+35f;  // 2^119
  float lo = __low2float(hh) * k, hi = __high2float(hh) * k;
  __nv_bfloat162 a = __floats2bfloat162_rn(lo, lo), b = __floats2bfloat162_rn(hi, hi);
  s_lo = *reinterpret_cast<uint32_t*>(&a);
  s_hi = *reinterpret_cast<uint32_t*>(&b);
}
DEV void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Weights: uint4 [E][IPE][64 groups][2 blocks][32 lanes] (one uint4 = 4 k-steps of one lane's A frags)
// Scales:  uint4 [E][IPE][8 warp8][32 lanes][2]  (bytes per lane: [gl 8][block 2][row half 2])
template <int NBMAX, int WARPS, bool G1>
__global__ void __launch_bounds__(WARPS * 32, (WARPS == 8 ? 2 : 1))
ms_gemm(const uint4* __restrict__ Wp, const uint4* __restrict__ Sp, const float* __restrict__ gs,
        const __nv_bfloat16* act, const int* ids, int npairs,
        __nv_bfloat16* inter_out, float* ybuf, float* ss, const __nv_bfloat16* __restrict__ pnw) {
  constexpr int GPW = 64 / WARPS;
  constexpr int IPE = G1 ? 256 : 128;
  __shared__ int s_cnt[32];
  __shared__ int s_list[32][32];
  __shared__ int s_act[128];  // (expert | first n-block << 8) work entries
  __shared__ int s_nact;
  __shared__ float s_ss[NBMAX * 8];
  extern __shared__ float4 s_red[];  // [WARPS][2][NBMAX][32]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, q = lane & 3;
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
  if (warp == 0) {
    // per-expert token lists in pair order (identical in every CTA: work entries split an expert's columns)
    for (int c0 = 0; c0 < npairs; c0 += 32) {
      const int p = c0 + lane;
      const int e = (p < npairs) ? ids[p] : -1;
      const unsigned mm = __match_any_sync(0xffffffffu, e);
      const int base = (e >= 0) ? s_cnt[e] : 0;
      const int rank = __popc(mm & ((1u << lane) - 1u));
      if (e >= 0) s_list[e][base + rank] = p;
      __syncwarp();
      if (e >= 0 && rank == 0) s_cnt[e] = base + __popc(mm);
      __syncwarp();
    }
  }
  __syncthreads();
  if (warp == 0) {
    // experts with more than NBMAX n-blocks get one work entry per NBMAX n-blocks
    const int c = s_cnt[lane];
    const int np = (((c + 7) >> 3) + NBMAX - 1) / NBMAX;
    int x = np;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += y;
    }
    for (int k = 0; k < np; ++k) s_act[x - np + k] = lane | ((k * NBMAX) << 8);
    if (lane == 31) s_nact = x;
  }
  __syncthreads();
  if (G1) griddep_launch();
  const int nitems = s_nact * IPE;
  bool waited = G1;
  for (int it = blockIdx.x; it < nitems; it += gridDim.x) {
    const int ent = s_act[it / IPE], item = it - (it / IPE) * IPE;
    const int e = ent & 0xff, jb = ent >> 8;
    const int te = s_cnt[e];
    const int nb = min(NBMAX, ((te + 7) >> 3) - jb);
    const uint4* wp = Wp + ((size_t)(e * IPE + item) * 64 + warp * GPW) * 64 + lane;
    uint4 wr[GPW][2];
#pragma unroll
    for (int g = 0; g < GPW; ++g) {
      wr[g][0] = ldg_w(wp + g * 64);
      wr[g][1] = ldg_w(wp + g * 64 + 32);
    }
    uint4 sr[(GPW + 3) / 4];
    {
      const int w8 = (WARPS == 8) ? warp : (warp >> 1);
      const uint4* sp = Sp + ((size_t)(e * IPE + item) * 8 + w8) * 64 + lane * 2 + ((WARPS == 8) ? 0 : (warp & 1));
#pragma unroll
      for (int i = 0; i < (GPW + 3) / 4; ++i) sr[i] = ldg_w(sp + i);
    }
    if (!waited) { griddep_wait(); waited = true; }
    // activation rows for B (column n = r of each n-block)
    const __nv_bfloat16* brow[NBMAX];
#pragma unroll
    for (int j = 0; j < NBMAX; ++j) {
      int idx = min(8 * (jb + j) + r, te - 1);
      int pr = s_list[e][idx];
      brow[j] = act + (size_t)(G1 ? (pr >> 3) : pr) * 4096 + q * 16;
    }
    float acc[2][NBMAX][4];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int j = 0; j < NBMAX; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[b][j][i] = 0.f;
#pragma unroll
    for (int g = 0; g < GPW; ++g) {
      const int kg = warp * GPW + g;
      uint4 bv[NBMAX][2];
#pragma unroll
      for (int j = 0; j < NBMAX; ++j) {
        if (j < nb) {
          const uint4* bp = reinterpret_cast<const uint4*>(brow[j] + kg * 64);
          bv[j][0] = bp[0];
          bv[j][1] = bp[1];
        }
      }
      const uint32_t sw = reinterpret_cast<const uint32_t*>(sr)[g];
      uint32_t s0l, s0h, s1l, s1h;
      scales2(sw & 0xffffu, s0l, s0h);
      scales2(sw >> 16, s1l, s1h);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a0[4], a1[4];
        const uint32_t w0 = reinterpret_cast<const uint32_t*>(&wr[g][0])[s];
        const uint32_t w1 = reinterpret_cast<const uint32_t*>(&wr[g][1])[s];
        dq8(w0, s0l, s0h, a0);
        dq8(w1, s1l, s1h, a1);
#pragma unroll
        for (int j = 0; j < NBMAX; ++j) {
          if (j < nb) {
            const uint32_t* bw = reinterpret_cast<const uint32_t*>(&bv[j][s >> 1]);
            const uint32_t b0 = bw[(s & 1) * 2], b1 = bw[(s & 1) * 2 + 1];
            mma16816(acc[0][j], a0, b0, b1);
            mma16816(acc[1][j], a1, b0, b1);
          }
        }
      }
    }
    // cross-warp reduction
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int j = 0; j < NBMAX; ++j)
        if (j < nb) s_red[((warp * 2 + b) * NBMAX + j) * 32 + lane] = make_float4(acc[b][j][0], acc[b][j][1], acc[b][j][2], acc[b][j][3]);
    if (!G1 && tid < NBMAX * 8) s_ss[tid] = 0.f;
    __syncthreads();
    const float sc = gs[e] * 128.0f;
    if (warp < 2 * nb) {
      const int b = warp / nb, j = warp - (warp / nb) * nb;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        float4 t = s_red[((w * 2 + b) * NBMAX + j) * 32 + lane];
        v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
      }
      const int c0 = 8 * (jb + j) + 2 * q;  // token-list index of cols c0, c0+1
      const int cl = 8 * j + 2 * q;          // column within this work item
      if (G1) {
        const int row = 16 * item + 8 * b + r;
        float g0 = v.x * sc, g1 = v.y * sc, u0 = v.z * sc, u1 = v.w * sc;
        float o0 = g0 / (1.f + __expf(-g0)) * u0;
        float o1 = g1 / (1.f + __expf(-g1)) * u1;
        if (c0 < te) inter_out[(size_t)s_list[e][c0] * 4096 + row] = __float2bfloat16_rn(o0);
        if (c0 + 1 < te) inter_out[(size_t)s_list[e][c0 + 1] * 4096 + row] = __float2bfloat16_rn(o1);
      } else {
        const int row = 32 * item + 16 * b + r;
        const float w0 = 1.f + __bfloat162float(pnw[row]);
        const float w8 = 1.f + __bfloat162float(pnw[row + 8]);
        float z0 = v.x * sc * w0, z1 = v.y * sc * w0, z2 = v.z * sc * w8, z3 = v.w * sc * w8;
        if (c0 < te) {
          float* yp = ybuf + (size_t)s_list[e][c0] * 4096;
          yp[row] = z0; yp[row + 8] = z2;
        }
        if (c0 + 1 < te) {
          float* yp = ybuf + (size_t)s_list[e][c0 + 1] * 4096;
          yp[row] = z1; yp[row + 8] = z3;
        }
        float p0 = z0 * z0 + z2 * z2, p1 = z1 * z1 + z3 * z3;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          p0 += __shfl_xor_sync(0xffffffffu, p0, o);
          p1 += __shfl_xor_sync(0xffffffffu, p1, o);
        }
        if (r == 0) { atomicAdd(&s_ss[cl], p0); atomicAdd(&s_ss[cl + 1], p1); }
      }
    }
    if (!G1) {
      __syncthreads();
      if (tid < 8 * nb && 8 * jb + tid < te) ss[(size_t)s_list[e][8 * jb + tid] * 128 + item] = s_ss[tid];
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) ms_final(const float* ybuf, const float* ss, const float* tw,
                                                const int* ids, __nv_bfloat16* out) {
  griddep_wait();
  const int t = blockIdx.x, part = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float coef[8];
  __shared__ int live[8];
  {
    const int pair = t * 8 + warp;
    const int e = ids[pair];
    float sum = 0.f;
    if (e >= 0) {
      float4 v = reinterpret_cast<const float4*>(ss + (size_t)pair * 128)[lane];
      sum = v.x + v.y + v.z + v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
      live[warp] = e >= 0;
      coef[warp] = (e >= 0) ? tw[pair] * rsqrtf(sum * (1.f / 4096.f) + 1e-8f) : 0.f;
    }
  }
  __syncthreads();
  const int col = part * 1024 + tid * 4;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (live[s]) {
      float4 v = *reinterpret_cast<const float4*>(ybuf + (size_t)(t * 8 + s) * 4096 + col);
      const float c = coef[s];
      a.x += c * v.x; a.y += c * v.y; a.z += c * v.z; a.w += c * v.w;
    }
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
  uint2 o;
  o.x = *reinterpret_cast<uint32_t*>(&lo);
  o.y = *reinterpret_cast<uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(out + (size_t)t * 4096 + col) = o;
}

template <typename K, typename... Args>
static void launch(K kern, dim3 grid, dim3 block, size_t smem, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

template <int NBMAX, int WARPS>
static void run_t(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                  torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
                  torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
                  torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
                  int grid1, int grid2, bool pdl) {
  const int T = x.size(0);
  const int npairs = T * 8;
  const size_t smem = (size_t)WARPS * 2 * NBMAX * 32 * sizeof(float4);
  auto k1 = ms_gemm<NBMAX, WARPS, true>;
  auto k2 = ms_gemm<NBMAX, WARPS, false>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(k2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    init = true;
  }
  launch(k1, dim3(grid1), dim3(WARPS * 32), smem, false,
         (const uint4*)w1.data_ptr(), (const uint4*)s1.data_ptr(), (const float*)g1.data_ptr(),
         (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr(), npairs,
         (__nv_bfloat16*)inter.data_ptr(), (float*)nullptr, (float*)nullptr, (const __nv_bfloat16*)nullptr);
  launch(k2, dim3(grid2), dim3(WARPS * 32), smem, pdl,
         (const uint4*)w2.data_ptr(), (const uint4*)s2.data_ptr(), (const float*)g2.data_ptr(),
         (const __nv_bfloat16*)inter.data_ptr(), (const int*)ids.data_ptr(), npairs,
         (__nv_bfloat16*)nullptr, (float*)ybuf.data_ptr(), (float*)ss.data_ptr(), (const __nv_bfloat16*)pnw.data_ptr());
  launch(ms_final, dim3(T, 4), dim3(256), 0, pdl,
         (const float*)ybuf.data_ptr(), (const float*)ss.data_ptr(), (const float*)tw.data_ptr(),
         (const int*)ids.data_ptr(), (__nv_bfloat16*)out.data_ptr());
}

void ms_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
            torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
            torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
            torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
            int64_t grid1, int64_t grid2, int64_t pdl) {
  const int T = x.size(0);
  if (T <= 8)
    run_t<1, 8>(x, ids, tw, w1, s1, g1, w2, s2, g2, pnw, inter, ybuf, ss, out, grid1, grid2, pdl != 0);
  else if (T <= 16)
    run_t<2, 8>(x, ids, tw, w1, s1, g1, w2, s2, g2, pnw, inter, ybuf, ss, out, grid1, grid2, pdl != 0);
  else if (MS_BIG16)
    run_t<4, 16>(x, ids, tw, w1, s1, g1, w2, s2, g2, pnw, inter, ybuf, ss, out, grid1, grid2, pdl != 0);
  else
    run_t<2, 8>(x, ids, tw, w1, s1, g1, w2, s2, g2, pnw, inter, ybuf, ss, out, grid1, grid2, pdl != 0);
}
"""

_MS_CPP = r"""
void ms_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
            torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
            torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnw,
            torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
            int64_t grid1, int64_t grid2, int64_t pdl);
"""

_MS_EXT = None


def _ms_ext():
    global _MS_EXT
    if _MS_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _MS_EXT = load_inline(name="s1_moe_small_ext_v9b_ms9_b%d" % _MS_BIG16, cpp_sources=_MS_CPP, cuda_sources=_MS_CUDA,
                              functions=["ms_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DMS_BIG16=%d" % _MS_BIG16],
                              verbose=False)
    return _MS_EXT


def _ms_repack(packed, sf, g1):
    """One expert: packed uint8 [R, 2048], sf e4m3 [R, 256] -> (int32 words [IPE*64*2*32*4], uint8 scales)."""
    t = _ms_torch
    R = packed.shape[0]
    p = packed.view(t.uint8)
    codes = t.stack((p & 0xF, p >> 4), dim=-1).reshape(R, 4096)
    kshape = (64, 4, 4, 2, 2)  # g q s jh jl  (k = 64g + 16q + 4s + 2jh + jl)
    if g1:  # row = rh*4096 + 16i + 8b + r
        c = codes.view(2, 256, 2, 8, *kshape)  # rh0 i1 b2 r3 g4 q5 s6 jh7 jl8
        c = c.permute(1, 4, 2, 3, 5, 6, 7, 8, 0)  # i g b r q s jh jl rh
        sv = sf.view(t.uint8).view(2, 256, 2, 8, 8, 8, 4)  # rh i b r w gl q
        sv = sv.permute(1, 4, 3, 6, 5, 2, 0)  # i w r q gl b rh
        ipe = 256
    else:   # row = 32i + 16b + 8rh + r
        c = codes.view(128, 2, 2, 8, *kshape)  # i0 b1 rh2 r3 g4 q5 s6 jh7 jl8
        c = c.permute(0, 4, 1, 3, 5, 6, 7, 8, 2)  # i g b r q s jh jl rh
        sv = sf.view(t.uint8).view(128, 2, 2, 8, 8, 8, 4)  # i b rh r w gl q
        sv = sv.permute(0, 4, 3, 6, 5, 1, 2)
        ipe = 128
    c = c.contiguous().to(t.int64)  # [..., jh, jl, rh]
    # (sign, c2, c1, c0) bit positions per reg (= 2*jh + rh) and half (= jl)
    # ms9: reg3 bit pairs {10,11} <-> {13,14} swapped (per half) so every decoder gets
    # a3 = (((w >> 7) & 0x00D800D8) * 0x821) & 0x81C081C0 (shift + 2 LOP3 + 1 IMAD). Same bits, same word.
    pos = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (12, 5, 4, 3), (1, 1): (28, 21, 20, 19),
           (2, 0): (9, 2, 1, 0), (2, 1): (25, 18, 17, 16), (3, 0): (11, 10, 14, 13), (3, 1): (27, 26, 30, 29)}
    words = t.zeros(c.shape[:-3], dtype=t.int64, device=c.device)
    for jh in range(2):
        for jl in range(2):
            for rh in range(2):
                v = c[..., jh, jl, rh]
                ps, p2, p1, p0 = pos[(2 * jh + rh, jl)]
                words |= ((v >> 3) & 1) << ps
                words |= ((v >> 2) & 1) << p2
                words |= ((v >> 1) & 1) << p1
                words |= (v & 1) << p0
    words = t.where(words >= 2**31, words - 2**32, words).to(t.int32)
    return words.contiguous(), sv.contiguous().view(-1)


def prepare_experts_small(weights, state):
    t = _ms_torch
    w1s, s1s, w2s, s2s = [], [], [], []
    for e in range(weights["w13"].shape[0]):
        a, b = _ms_repack(weights["w13"][e], weights["w13_sf"][e], True)
        w1s.append(a); s1s.append(b)
        a, b = _ms_repack(weights["w2"][e], weights["w2_sf"][e], False)
        w2s.append(a); s2s.append(b)
    dev = weights["w13"].device
    sm = t.cuda.get_device_properties(dev).multi_processor_count
    state["ms"] = {
        "w1": t.stack(w1s).contiguous(), "s1": t.stack(s1s).contiguous(),
        "w2": t.stack(w2s).contiguous(), "s2": t.stack(s2s).contiguous(),
        "g1": weights["w13_gs"].float().contiguous(), "g2": weights["w2_gs"].float().contiguous(),
        "pnw": weights["post_norm_w"].contiguous(),
        "sm": sm,
    }
    del w1s, s1s, w2s, s2s
    _ms_ext()
    t.cuda.synchronize()


def experts_small(x, topk_weights, local_ids, state, pdl=True, ctas=None):
    t = _ms_torch
    ms = state["ms"]
    T = x.shape[0]
    dev = x.device
    inter = t.empty((T * 8, 4096), dtype=t.bfloat16, device=dev)
    ybuf = t.empty((T * 8, 4096), dtype=t.float32, device=dev)
    ss = t.empty((T * 8, 128), dtype=t.float32, device=dev)
    out = t.empty((T, 4096), dtype=t.bfloat16, device=dev)
    if ctas is None:
        ctas = 1 if (T > 16 and _MS_BIG16) else 3
    c1, c2 = (ctas, ctas) if isinstance(ctas, int) else ctas
    _ms_ext().ms_run(x.contiguous(), local_ids.contiguous(), topk_weights.float().contiguous(),
                     ms["w1"], ms["s1"], ms["g1"], ms["w2"], ms["s2"], ms["g2"], ms["pnw"],
                     inter, ybuf, ss, out, ms["sm"] * c1, ms["sm"] * c2, 1 if pdl else 0)
    return out
# ==== S1 MOE_SMALL END ====


@triton.jit
def _s1_map_ids(GLOBAL, LOCAL, SIZE:tl.constexpr, START:tl.constexpr, COUNT:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    e=tl.load(GLOBAL+i,i<SIZE,0)-START
    tl.store(LOCAL+i,tl.where((e>=0)&(e<COUNT),e,-1),i<SIZE)


def _s1_local_ids(ids,start,count):
    out=torch.empty_like(ids)
    _s1_map_ids[(triton.cdiv(ids.numel(),256),)](ids,out,ids.numel(),start,count,256)
    return out


def _s1_local_view(state,start,count):
    local=dict(state)
    ms=state['ms']
    local['ms']={key:(value[start:start+count] if key in ('w1','s1','w2','s2','g1','g2') else value)
                 for key,value in ms.items()}
    if state['large_ok']:
        lg=state['large']
        local['large']={key:(value[start:start+count] if key in ('w13','w2','gs13','gs2') else value)
                        for key,value in lg.items()}
    whole=state['banks'][(0,256)]
    bank={key:(value[start:start+count] if key in ('w13','w13_s','w13_gs','w2','w2_s','w2_gs') else value)
          for key,value in whole.items()}
    bank['count']=count
    local['banks']={(start,count):bank}
    return local


def prepare(weights):
    state=_prepare_fallback(weights)
    state['post_expert_w']=state['norm_w']
    prepare_experts_small(weights,state)
    prepare_experts_large(weights,state)
    return state


def kernel_fn(data,state):
    cfg=data['config'];x=data['hidden_states']
    start,count=cfg['local_start'],cfg['local_count']
    if count!=32 or cfg['d_hidden']!=4096 or cfg['d_expert']!=4096 or cfg['top_k']!=8:
        raise ValueError('S1 expert kernels require a 32-expert local range, H=I=4096, top_k=8')
    local=_s1_local_view(state,start,count)
    if 32<x.shape[0]<=512 and state['large_ok']:
        return experts_large_ids(x,data['topk_weights'],data['topk_ids'],start,local)
    ids=_s1_local_ids(data['topk_ids'],start,count)
    if x.shape[0]<=32:
        return experts_small(x,data['topk_weights'],ids,local)
    if state['large_ok'] and x.shape[0]<=512:
        return experts_large(x,data['topk_weights'],ids,local)
    fallback=dict(data);fallback['_local_ids']=ids
    return _fallback_fn(fallback,local)


# ==== IID ROUTER BEGIN ====
_IID_ROUTES = []  # (lo, hi, prepare_fn, run_fn, raw)
_iid_base_prepare = prepare
_iid_base_kernel_fn = kernel_fn


def _cx_s1_ok(c):   # S3 S1-guard fix: False when the section's prepare declined (any nested {"ok": False})
    if not isinstance(c, dict):
        return c is not None
    if c.get("ok") is False:
        return False
    return all(_cx_s1_ok(v) for v in c.values() if isinstance(v, dict) and "ok" in v)


def prepare(weights):
    state = _iid_base_prepare(weights)
    for _lo, _hi, _prep, _run, _raw in reversed(_IID_ROUTES):   # S4 alloc order: T1, T8, T16, T256, T128, T32
        _prep(weights, state)
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    T = data['hidden_states'].shape[0]
    for lo, hi, _prep, run, raw in _IID_ROUTES:
        if lo <= T <= hi:
            if raw:
                return run(data, state)
            cfg = data['config']
            start, count = cfg['local_start'], cfg['local_count']
            ids = _s1_local_ids(data['topk_ids'], start, count)
            return run(data['hidden_states'], data['topk_weights'], ids, state, start, count)
    return _iid_base_kernel_fn(data, state)
# ==== IID ROUTER END ====

# ==== S1 PARALLEL PREBUILD BEGIN ====
def _s1_ext_getters():
    import inspect
    out = []
    for name, fn in list(globals().items()):
        if not inspect.isfunction(fn) or fn.__module__ != __name__ or 'load_inline' not in fn.__code__.co_names:
            continue
        ps = inspect.signature(fn).parameters.values()
        if all(p.default is not inspect.Parameter.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in ps):
            out.append(fn)
    return out


def _s1_prebuild():
    """Compile every load_inline extension of this file concurrently (nvcc runs in subprocesses, so threads overlap
    them); errors surface from the getter when the sequential prepare calls it again."""
    import concurrent.futures
    getters = _s1_ext_getters()
    if len(getters) < 2:
        return
    with concurrent.futures.ThreadPoolExecutor(len(getters)) as ex:
        futs = [ex.submit(g) for g in getters]
        for f in futs:
            try:
                f.result()
            except Exception:
                pass


_s1_serial_prepare = prepare


def prepare(weights):
    _s1_prebuild()
    return _s1_serial_prepare(weights)
# ==== S1 PARALLEL PREBUILD END ====


















































# ==== IID T1 BEGIN ====
# ==== CX T1 cxT1_t1r: t1v + transposed (butterfly) cross-t unit reduction, one STS per lane ====
# state fix (9114f): the 4 tensor maps are encoded at call time from the tensors passed (no per-state host cache)
import torch as cxT1_t1r_torch__T1

cxT1_t1r_SRC__T1 = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
#define CXV_STG 36864
#define CXV_XOFF 147456
#define CXV_IOFF 155648
#define CXV_ROFF 221184
#define CXV_SMEM 225280
#define CXV_SENT 0x40000000
#define CXV_BX 24
#define CXV_CG2 17

DEV void cxT1_t1r_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
}
DEV unsigned short cxT1_t1r_lds16(uint32_t addr) {
  unsigned short v;
  asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}
DEV void cxT1_t1r_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV int cxT1_t1r_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV int cxT1_t1r_ldcg_s32(const int* p) {
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEV float cxT1_t1r_ldcg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
DEV void cxT1_t1r_release_add(int* p) {
  asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p) : "memory");
}
DEV void cxT1_t1r_mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
DEV void cxT1_t1r_mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
DEV void cxT1_t1r_mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
DEV void cxT1_t1r_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// 2-D TMA tile copy (immutable weights): box at coordinates (c0 = u64 column, c1 = chunk row)
DEV void cxT1_t1r_tma(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void cxT1_t1r_mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (!done);
}
DEV void cxT1_t1r_named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
DEV uint32_t cxT1_t1r_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// candA (S5) layout decoder: one packed word -> 4 bf16x2 A-fragment registers holding e2m1 * 2^-126
DEV void cxT1_t1r_e2m1x8(uint32_t q, uint32_t (&r)[4]) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  r[0] = q & 0x81C081C0u;
  r[1] = (q & 0x10381038u) * 8u;
  r[2] = s5u & 0x81C081C0u;
  r[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
}
// two adjacent e4m3 block scales -> exact FP32
DEV void cxT1_t1r_e4m3x2_f32(unsigned short s, float& f0, float& f1) {
  asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }"
      : "=f"(f0), "=f"(f1) : "h"(s));
}
DEV void cxT1_t1r_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEV void cxT1_t1r_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void cxT1_t1r_mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                 "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
// immutable global scales / post-norm weight only
DEV uint32_t cxT1_t1r_ldg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEV uint32_t cxT1_t1r_ldg_u16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.b16 %0, [%1];" : "=h"(v) : "l"(p));
  return (uint32_t)v;
}
DEV uint32_t cxT1_t1r_late(uint32_t x) {
  uint32_t d;
  asm volatile("mov.b32 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
DEV uint32_t cxT1_t1r_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

__global__ void __launch_bounds__(544, 1)
cxT1_t1r_kernel(const __grid_constant__ CUtensorMap m1c, const __grid_constant__ CUtensorMap m1s,
              const __grid_constant__ CUtensorMap m2c, const __grid_constant__ CUtensorMap m2s,
              const float* __restrict__ gs1, const float* __restrict__ gs2,
              const __nv_bfloat16* __restrict__ pnw,
              const __nv_bfloat16* x, const int* gids, const float* tw, int id_start, int w_start, int count,
              __nv_bfloat16* inter, __nv_bfloat16* ybuf, float* ssacc, int* ctr, __nv_bfloat16* out, int trig) {
  extern __shared__ __align__(1024) uint8_t cxT1_t1r_smem[];
  __shared__ __align__(8) uint64_t s_bar[25];
  __shared__ __align__(16) uint4 s_zero[32];
  __shared__ int s_e[8];
  __shared__ float s_tw[8];
  __shared__ int s_nact;
  __shared__ volatile int s_uid[2];
  __shared__ volatile int s_fin;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(cxT1_t1r_smem);
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&s_bar[0]);
  int u_first = CXV_SENT;
  int u_pref = CXV_SENT;
  int u_st2 = 0;
  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 512) xv = __ldcg(reinterpret_cast<const uint4*>(x) + tid);

  if (warp == 16) {
    int graw = 0;
    float twv = 0.f;
    if (lane < 8) {
      graw = cxT1_t1r_ldcg_s32(gids + lane);
      twv = cxT1_t1r_ldcg_f32(tw + lane);
    }
    const int bx = (int)blockIdx.x;
    const int u2 = bx + (int)gridDim.x;
    const int it0 = bx & 255, it2 = u2 & 255;
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&m1c)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&m1s)) : "memory");
      s_fin = 0;
      for (int i = 0; i < 4; ++i) cxT1_t1r_mbar_init(bar0 + 8u * i, 1);
      for (int i = 0; i < 4; ++i) cxT1_t1r_mbar_init(bar0 + 8u * (4 + i), 8);
      for (int i = 0; i < 16; ++i) cxT1_t1r_mbar_init(bar0 + 8u * (8 + i), 1);
      cxT1_t1r_mbar_init(bar0 + 8u * CXV_BX, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    const int g = lane < 8 ? graw - id_start : -1;
    const bool v = lane < 8 && g >= 0 && g < count;
    const unsigned bal = __ballot_sync(0xffffffffu, v);
    const int nact_l = __popc(bal);
    const int f0 = __ffs(bal) - 1;
    const int f1 = __ffs(bal & (bal - 1u)) - 1;
    const int g0 = __shfl_sync(0xffffffffu, g, f0 & 31);
    const int g1s = __shfl_sync(0xffffffffu, g, f1 & 31);
    const int uf = nact_l > 0 ? bx : CXV_SENT;
    const int n1l = nact_l * 256;
    const int nul = nact_l * 384;
    const int sst = min(2 * (int)gridDim.x, n1l);
    const bool st2 = uf < n1l && u2 < sst;
    const int g2s = (u2 >> 8) ? g1s : g0;
    if (lane == 0) {
      u_first = uf;
      if (uf < n1l) {
        s_uid[0] = uf;
        const int r0 = ((w_start + g0) * 32 + (it0 >> 3)) * 32;
        const int cc0 = (it0 & 7) * 256, cs0 = 2048 + (it0 & 7) * 32;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t fb = bar0 + 8u * h;
          const uint32_t dst = sb + h * CXV_STG;
          cxT1_t1r_mbar_expect(fb, CXV_STG);
          cxT1_t1r_tma(dst, &m1c, cc0, r0 + 16 * h, fb);
          cxT1_t1r_tma(dst + 32768, &m1s, cs0, r0 + 16 * h, fb);
        }
        if (st2) {
          s_uid[1] = u2;
          const int r2 = ((w_start + g2s) * 32 + (it2 >> 3)) * 32;
          const int cc2 = (it2 & 7) * 256, cs2 = 2048 + (it2 & 7) * 32;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t fb = bar0 + 8u * (2 + h);
            const uint32_t dst = sb + (2 + h) * CXV_STG;
            cxT1_t1r_mbar_expect(fb, CXV_STG);
            cxT1_t1r_tma(dst, &m1c, cc2, r2 + 16 * h, fb);
            cxT1_t1r_tma(dst + 32768, &m1s, cs2, r2 + 16 * h, fb);
          }
          u_pref = u2;
          u_st2 = 1;
        } else {
          u_pref = atomicAdd(ctr, 1) + sst;
        }
      } else {
        s_uid[0] = (uf < nul) ? uf : CXV_SENT;
      }
      s_nact = nact_l;
    }
    if (v) {
      const int i = __popc(bal & ((1u << lane) - 1u));
      s_e[i] = w_start + g;
      s_tw[i] = twv;
    }
    __syncwarp();
  }
  if (tid < 32) s_zero[tid] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  const int nact = s_nact;
  const int n1 = nact * 256;
  const int nu = n1 + nact * 128;

  if (warp == 16) {
    if (lane == 0) {
      uint32_t loaded = 0;
      int nsent = 0;
      const bool pre = u_first < n1;
      const int sst = min(2 * (int)gridDim.x, n1);
      for (int j = 0;; ++j) {
        const int grp = j & 1, k = j >> 1, s0 = grp * 2;
        const uint32_t ep = (uint32_t)((k - 1) & 1);
        int raw = CXV_SENT;
        if (nsent == 0) {
          if (j == 0) raw = u_first;
          else if (j == 1 && pre) raw = u_pref;
          else {
            if (k >= 1) cxT1_t1r_mbar_wait(bar0 + 8u * s0, ep);
            raw = atomicAdd(ctr, 1) + sst;
          }
        }
        int u = CXV_SENT;
        if (nsent == 0) {
          u = raw;
          if (raw >= nu) {
            u = CXV_SENT;
            if (raw == nu) s_fin = 1;
            if (raw == nu + (int)gridDim.x - 1) {
              __threadfence();
              atomicExch(ctr, 0);
              __threadfence();
            }
          }
        }
        const bool st2j = (j == 1) && (u_st2 != 0);
        const bool issue = (u < nu) && !(j == 0 && pre) && !st2j;
        bool g2 = false, need_i = false;
        int a = 0, item = 0, pv = 0;
        if (issue) {
          g2 = u >= n1;
          const int vv = g2 ? u - n1 : u;
          a = g2 ? (vv >> 7) : (vv >> 8);
          item = g2 ? (vv & 127) : (vv & 255);
          need_i = g2 && !((loaded >> a) & 1u);
          if (need_i) pv = cxT1_t1r_acq(ctr + 1 + 2 * a);
        }
        if (k >= 1) cxT1_t1r_mbar_wait(bar0 + 8u * (4 + s0), ep);
        if (j != 0 && !st2j) s_uid[grp] = u;
        if (u < nu) {
          if (issue) {
            const int e = s_e[a];
            const int row0 = (e * (g2 ? 16 : 32) + (item >> 3)) * 32;
            const int cc = (item & 7) * 256, cs = 2048 + (item & 7) * 32;
            const CUtensorMap* mcp = g2 ? &m2c : &m1c;
            const CUtensorMap* msp = g2 ? &m2s : &m1s;
            for (int h = 0; h < 2; ++h) {
              if (h == 1 && k >= 1) cxT1_t1r_mbar_wait(bar0 + 8u * (5 + s0), ep);
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              const uint32_t fb = bar0 + 8u * (s0 + h);
              const uint32_t dst = sb + (s0 + h) * CXV_STG;
              cxT1_t1r_mbar_expect(fb, CXV_STG);
              cxT1_t1r_tma(dst, mcp, cc, row0 + 16 * h, fb);
              cxT1_t1r_tma(dst + 32768, msp, cs, row0 + 16 * h, fb);
              if (need_i) {
                while (pv < 128) { __nanosleep(32); pv = cxT1_t1r_acq(ctr + 1 + 2 * a + h); }
                asm volatile("fence.proxy.async.global;" ::: "memory");
                const uint32_t ibr = bar0 + 8u * (8 + 2 * a + h);
                cxT1_t1r_mbar_expect(ibr, 4096);
                cxT1_t1r_bulk(sb + CXV_IOFF + a * 8192 + h * 4096, inter + (size_t)a * 4096 + h * 2048, 4096, ibr);
                if (h == 0) pv = cxT1_t1r_acq(ctr + 1 + 2 * a + 1);
              }
            }
            if (need_i) loaded |= 1u << a;
          }
        } else {
          cxT1_t1r_mbar_arrive(bar0 + 8u * s0);
          if (k >= 1) cxT1_t1r_mbar_wait(bar0 + 8u * (5 + s0), ep);
          cxT1_t1r_mbar_arrive(bar0 + 8u * (s0 + 1));
        }
        if (u == CXV_SENT) {
          if (++nsent == 2) break;
        }
      }
    }
    __syncwarp();
  } else {
    {
      uint4 xs = xv;
      const uint32_t k32 = 0x4F804F80u;  // 2^32, exact
      xs.x = cxT1_t1r_bmul2(xs.x, k32); xs.y = cxT1_t1r_bmul2(xs.y, k32);
      xs.z = cxT1_t1r_bmul2(xs.z, k32); xs.w = cxT1_t1r_bmul2(xs.w, k32);
      cxT1_t1r_sts4(sb + CXV_XOFF + tid * 16, xs);
      cxT1_t1r_named_bar(3, 512);
    }
    const int grp = warp >> 3, w = warp & 7;
    const int g = lane >> 2, t = lane & 3;
    const bool tb0 = (t & 1) != 0, tb1 = (t & 2) != 0;
    // k-spread B: ldmatrix matrix (hi, kh) row n carries k-step 2p+hi of the chunk for column n == 2p+hi only.
    const int n8 = lane & 7, khf = (lane >> 3) & 1, hif = lane >> 4;
    const int dpk = n8 - hif;
    const int pk = (dpk >= 0 && (dpk & 1) == 0) ? (dpk >> 1) : -1;
    const uint32_t lrel = (uint32_t)(n8 * 32 + khf * 16);
    float* s_red = reinterpret_cast<float*>(cxT1_t1r_smem + CXV_ROFF);
    const uint32_t zaddr = (uint32_t)__cvta_generic_to_shared(&s_zero[0]);
    const uint32_t cofs = (uint32_t)(w * 4096 + lane * 16);
    const uint32_t sofs = (uint32_t)(32768 + w * 512 + g * 16 + 2 * t);
    // this lane's s_red slot after the transposed reduction: value v = t = mt * 2 + rh of row g
    const int rslot = (t >> 1) * 16 + (t & 1) * 8 + g;
    const float k72 = __int_as_float(0x63800000);  // 2^72, exact
    uint32_t imask = 0;
    int buf = 0;
    const int s0 = grp * 2;
    for (int k = 0;; ++k) {
      const uint32_t par = (uint32_t)(k & 1);
      cxT1_t1r_mbar_wait(bar0 + 8u * s0, par);
      const int u = s_uid[grp];
      if (u >= nu) break;
      const bool g2 = u >= n1;
      const int v = g2 ? u - n1 : u;
      const int a = g2 ? (v >> 7) : (v >> 8);
      const int item = g2 ? (v & 127) : (v & 255);
      const int e = s_e[a];
      uint32_t esc_raw = 0u, epw_raw = 0u;
      if (w == (k & 7)) {
        esc_raw = cxT1_t1r_ldg_u32(g2 ? (const void*)(gs2 + e) : (const void*)(gs1 + e));
        if (g2) {
          const int prow = (item >> 3) * 256 + (lane >> 4) * 128 + (item & 7) * 16 + (lane & 15);
          epw_raw = cxT1_t1r_ldg_u16(pnw + prow);
        }
      }
      const uint32_t bbase = g2 ? (sb + CXV_IOFF + a * 8192) : (sb + CXV_XOFF);
      float acc[2][2];
      acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = 0.f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int st = s0 + h;
        if (h == 1) cxT1_t1r_mbar_wait(bar0 + 8u * st, par);
        if (g2) {
          const int ibb = 2 * a + h;
          if (!((imask >> ibb) & 1u)) { cxT1_t1r_mbar_wait(bar0 + 8u * (8 + ibb), 0); imask |= 1u << ibb; }
        }
        __syncwarp();  // reconverge after the per-lane mbarrier spins before the .aligned ldmatrix / mma.sync
        const uint32_t stb = sb + st * CXV_STG;
        const uint32_t hb = bbase + (uint32_t)((16 * h + 2 * w) * 256) + lrel;
        uint32_t ap[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) ap[p] = (p == pk) ? hb : zaddr;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint32_t cb = stb + cofs + (uint32_t)(cc * 2048);
          uint4 q[2][2];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) cxT1_t1r_lds4(cb + (uint32_t)((mt * 2 + kg) * 512), q[mt][kg]);
          unsigned short sv[2][2];
          const uint32_t sa = stb + sofs + (uint32_t)(cc * 256);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) sv[mt][rh] = cxT1_t1r_lds16(sa + (uint32_t)(mt * 128 + rh * 8));
          float dE[2][4], dO[2][4];
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            uint32_t bb[4];
            cxT1_t1r_ldsm_x4(ap[p] + (uint32_t)(cc * 256), bb[0], bb[1], bb[2], bb[3]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int ks = 2 * p + i;
              const int kg = ks >> 2, jj = ks & 3;
              uint32_t af[2][4];
#pragma unroll
              for (int mt = 0; mt < 2; ++mt) cxT1_t1r_e2m1x8(cxT1_t1r_u4c(q[mt][kg], jj), af[mt]);
#pragma unroll
              for (int mt = 0; mt < 2; ++mt) {
                if (i == 0) {
                  if (p == 0) cxT1_t1r_mma0(dE[mt], af[mt], bb[0], bb[1]);
                  else cxT1_t1r_mma(dE[mt], af[mt], bb[0], bb[1]);
                } else {
                  if (p == 0) cxT1_t1r_mma0(dO[mt], af[mt], bb[2], bb[3]);
                  else cxT1_t1r_mma(dO[mt], af[mt], bb[2], bb[3]);
                }
              }
            }
          }
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
              float fe, fo;
              cxT1_t1r_e4m3x2_f32(sv[mt][rh], fe, fo);
              acc[mt][rh] = fmaf(dO[mt][2 * rh + 1], fo, fmaf(dE[mt][2 * rh], fe, acc[mt][rh]));
            }
        }
        __syncwarp();
        if (lane == 0) cxT1_t1r_mbar_arrive(bar0 + 8u * (4 + st));
      }
      // Transposed (butterfly) reduction over the 4 t lanes: value v = mt*2 + rh ends, fully summed over t, in lane
      // t == v. Round 1 (partner t^1) keeps the two values with (v & 1) == (t & 1); round 2 (partner t^2) keeps v == t.
      {
        const float snd0 = tb0 ? acc[0][0] : acc[0][1];
        const float snd1 = tb0 ? acc[1][0] : acc[1][1];
        const float kp0 = tb0 ? acc[0][1] : acc[0][0];
        const float kp1 = tb0 ? acc[1][1] : acc[1][0];
        const float r0 = __shfl_xor_sync(0xffffffffu, snd0, 1);
        const float r1 = __shfl_xor_sync(0xffffffffu, snd1, 1);
        const float k0 = kp0 + r0;   // v = t & 1
        const float k1 = kp1 + r1;   // v = 2 + (t & 1)
        const float r2 = __shfl_xor_sync(0xffffffffu, tb1 ? k0 : k1, 2);
        const float tot = (tb1 ? k1 : k0) + r2;
        s_red[((grp * 2 + buf) * 8 + w) * 32 + rslot] = tot;
      }
      cxT1_t1r_named_bar(1 + grp, 256);
      if (w == (k & 7)) {
        float s = 0.f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) s += s_red[((grp * 2 + buf) * 8 + ww) * 32 + lane];
        const float sc = __uint_as_float(cxT1_t1r_late(esc_raw)) * k72;
        if (!g2) {
          const float upv = __shfl_down_sync(0xffffffffu, s, 16);
          const float g0 = s * sc, u0 = upv * sc;
          const float o0 = g0 / (1.f + __expf(-g0)) * u0;
          const __nv_bfloat16 hb = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(o0)) * 4294967296.0f);
          if (lane < 16) inter[(size_t)a * 4096 + item * 16 + lane] = hb;
          asm volatile("fence.proxy.async.global;" ::: "memory");
          __syncwarp();
          if (lane == 0) cxT1_t1r_release_add(ctr + 1 + 2 * a + (item >> 7));
        } else {
          const uint32_t pw = cxT1_t1r_late(epw_raw);
          const float wv = 1.f + __uint_as_float(pw << 16);
          const float z = s * sc * wv;
          const int row = (item >> 3) * 256 + (lane >> 4) * 128 + (item & 7) * 16 + (lane & 15);
          ybuf[(size_t)a * 4096 + row] = __float2bfloat16_rn(z);
          float p0 = z * z;
#pragma unroll
          for (int o = 1; o < 32; o <<= 1) p0 += __shfl_xor_sync(0xffffffffu, p0, o);
          __syncwarp();
          if (lane == 0) atomicAdd(ssacc + a, p0);
          __syncwarp();
          if (lane == 0) {
            // per-route G2 completion release (this warp's y stores and its ssacc add precede it)
            asm volatile("fence.acq_rel.gpu;\n red.relaxed.gpu.global.add.s32 [%0], 1;\n"
                         :: "l"(ctr + CXV_CG2 + a) : "memory");
          }
        }
      }
      buf ^= 1;
    }
  }
  __syncthreads();
  if (s_fin) {
    __threadfence();
    if (tid < 512) {
      // Pipelined owner combine: each lane acquires the route's completion counter itself, then loads that
      // route's y slice and its complete FP32 sum of squares coherently. c = tw * rsqrt(ss/4096 + 1e-8) is finite.
      const int col = tid * 8;
      const __nv_bfloat16* yc = ybuf + col;
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
      for (int a = 0; a < nact; ++a) {
        const float twa = s_tw[a];
        const int* cp = ctr + CXV_CG2 + a;
        while (cxT1_t1r_acq(cp) < 128) __nanosleep(16);
        __syncwarp();
        const uint4 yv = __ldcg(reinterpret_cast<const uint4*>(yc + (size_t)a * 4096));
        const float ss = __ldcg(ssacc + a);
        const float c = twa * rsqrtf(fmaf(ss, 1.f / 4096.f, 1e-8f));
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&yv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(pv[i]);
          acc[2 * i] = fmaf(c, f.x, acc[2 * i]);
          acc[2 * i + 1] = fmaf(c, f.y, acc[2 * i + 1]);
        }
      }
      __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
      uint4 o;
      o.x = *reinterpret_cast<uint32_t*>(&b0);
      o.y = *reinterpret_cast<uint32_t*>(&b1);
      o.z = *reinterpret_cast<uint32_t*>(&b2);
      o.w = *reinterpret_cast<uint32_t*>(&b3);
      *reinterpret_cast<uint4*>(out + col) = o;
    }
    __syncthreads();
    // every warp of this CTA has acquired every route's completion (and read ssacc): restore state
    if (warp == 16) {
      if (lane < 8) ssacc[lane] = 0.f;
      else if (lane < 24) ctr[lane - 7] = 0;          // ctr[1..16]
      else ctr[CXV_CG2 + (lane - 24)] = 0;            // ctr[17..24]
    }
  } else if (nact == 0 && blockIdx.x == 0) {
    if (tid < 512) *reinterpret_cast<uint4*>(out + tid * 8) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

typedef CUresult (*cxT1_t1r_enc_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static int cxT1_t1r_grid = 0;
static int cxT1_t1r_coop = 0;
// Only the driver entry point is process-wide (state-independent). The tensor maps are encoded from the tensors passed
// on every call (review 08:16: cached maps keyed on prepare-time pointers failed every cloned / re-prepared state).
static cxT1_t1r_enc_t cxT1_t1r_encfn = nullptr;

static void cxT1_t1r_init() {
  if (cxT1_t1r_grid != 0) return;
  cudaFuncSetAttribute(cxT1_t1r_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, CXV_SMEM);
  int dev; cudaGetDevice(&dev);
  int sms = 132;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int dc = 0;
  if (cudaDeviceGetAttribute(&dc, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess) dc = 0;
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, cxT1_t1r_kernel, 544, CXV_SMEM) != cudaSuccess) nb = 0;
  cudaGetLastError();
  cxT1_t1r_coop = (dc != 0 && sms >= 1 && sms <= 256 && nb >= 1) ? 1 : 0;
  cxT1_t1r_grid = sms;
}

int64_t cxT1_t1r_coop_info(int64_t what) {
  cxT1_t1r_init();
  if (what == 1) return (int64_t)cxT1_t1r_grid;
  return (int64_t)cxT1_t1r_coop;
}

static bool cxT1_t1r_make(cxT1_t1r_enc_t enc, CUtensorMap* m, void* ptr, uint64_t rows, uint32_t box0) {
  cuuint64_t dims[2] = {(cuuint64_t)2304, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)18432};
  cuuint32_t box[2] = {box0, 16u};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = enc(m, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, ptr, dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

static cxT1_t1r_enc_t cxT1_t1r_enc() {
  if (cxT1_t1r_encfn != nullptr) return cxT1_t1r_encfn;
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
  if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &qres) != cudaSuccess ||
      qres != cudaDriverEntryPointSuccess || fn == nullptr) {
    cudaGetLastError();
    return nullptr;
  }
  cxT1_t1r_encfn = (cxT1_t1r_enc_t)fn;
  return cxT1_t1r_encfn;
}

// The 4 maps of THIS call's weights: w13 / w2 are contiguous [rows, 18432 B] uint64 rows (state['large'] layout).
static bool cxT1_t1r_maps_for(torch::Tensor w13, torch::Tensor w2, CUtensorMap* m) {
  cxT1_t1r_enc_t enc = cxT1_t1r_enc();
  if (enc == nullptr || !w13.is_contiguous() || !w2.is_contiguous()) return false;
  const uint64_t b13 = (uint64_t)w13.numel() * (uint64_t)w13.element_size();
  const uint64_t b2 = (uint64_t)w2.numel() * (uint64_t)w2.element_size();
  if (b13 == 0 || b2 == 0 || b13 % 18432ull != 0 || b2 % 18432ull != 0) return false;
  const uint64_t r13 = b13 / 18432ull, r2 = b2 / 18432ull;
  bool ok = cxT1_t1r_make(enc, &m[0], w13.data_ptr(), r13, 256u);
  ok = ok && cxT1_t1r_make(enc, &m[1], w13.data_ptr(), r13, 32u);
  ok = ok && cxT1_t1r_make(enc, &m[2], w2.data_ptr(), r2, 256u);
  ok = ok && cxT1_t1r_make(enc, &m[3], w2.data_ptr(), r2, 32u);
  return ok;
}

// Prepare-time check only (entry point + encodability of this state's weights); nothing is cached per state.
int64_t cxT1_t1r_set_maps(torch::Tensor w13, torch::Tensor w2) {
  CUtensorMap m[4];
  return cxT1_t1r_maps_for(w13, w2, m) ? 1 : 0;
}

void cxT1_t1r_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w13, torch::Tensor g1, torch::Tensor w2, torch::Tensor g2, torch::Tensor pnw,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ssacc, torch::Tensor ctr,
                torch::Tensor out, int64_t id_start, int64_t w_start, int64_t count, int64_t trig) {
  TORCH_CHECK(x.size(0) == 1, "cxT1_t1r path needs T == 1");
  cxT1_t1r_init();
  TORCH_CHECK(cxT1_t1r_coop == 1, "cxT1_t1r: the full grid cannot be launched cooperatively on this device");
  CUtensorMap mp[4];
  TORCH_CHECK(cxT1_t1r_maps_for(w13, w2, mp), "cxT1_t1r: tensor map encoding failed for these weights");
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)cxT1_t1r_grid, 1, 1);
  lc.blockDim = dim3(544, 1, 1);
  lc.dynamicSmemBytes = CXV_SMEM;
  lc.stream = stream;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeCooperative;
  la[0].val.cooperative = 1;
  lc.attrs = la;
  lc.numAttrs = 1;
  CUtensorMap a0 = mp[0], a1 = mp[1], a2 = mp[2], a3 = mp[3];
  const float* pg1 = (const float*)g1.data_ptr();
  const float* pg2 = (const float*)g2.data_ptr();
  const __nv_bfloat16* ppnw = (const __nv_bfloat16*)pnw.data_ptr();
  const __nv_bfloat16* px = (const __nv_bfloat16*)x.data_ptr();
  const int* pgids = (const int*)gids.data_ptr();
  const float* ptw = (const float*)tw.data_ptr();
  int ids0 = (int)id_start, ws0 = (int)w_start, cnt = (int)count;
  __nv_bfloat16* pinter = (__nv_bfloat16*)inter.data_ptr();
  __nv_bfloat16* pybuf = (__nv_bfloat16*)ybuf.data_ptr();
  float* pss = (float*)ssacc.data_ptr();
  int* pctr = (int*)ctr.data_ptr();
  __nv_bfloat16* pout = (__nv_bfloat16*)out.data_ptr();
  int trg = (int)trig;
  void* args[] = {&a0, &a1, &a2, &a3, &pg1, &pg2, &ppnw, &px, &pgids, &ptw, &ids0, &ws0, &cnt,
                  &pinter, &pybuf, &pss, &pctr, &pout, &trg};
  const cudaError_t le = cudaLaunchKernelExC(&lc, (const void*)cxT1_t1r_kernel, args);
  TORCH_CHECK(le == cudaSuccess, "cxT1_t1r cooperative launch failed: ", cudaGetErrorString(le));
}
"""

cxT1_t1r_CPP__T1 = r"""
void cxT1_t1r_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w13, torch::Tensor g1, torch::Tensor w2, torch::Tensor g2, torch::Tensor pnw,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ssacc, torch::Tensor ctr,
                torch::Tensor out, int64_t id_start, int64_t w_start, int64_t count, int64_t trig);
int64_t cxT1_t1r_coop_info(int64_t what);
int64_t cxT1_t1r_set_maps(torch::Tensor w13, torch::Tensor w2);
"""

cxT1_t1r_HOLD__T1 = [None]


def cxT1_t1r_ext__T1():
    if cxT1_t1r_HOLD__T1[0] is None:
        from torch.utils.cpp_extension import load_inline
        cxT1_t1r_HOLD__T1[0] = load_inline(
            name="cxT1_t1r_tma_candA_tred_callmaps_v1_ha5aa57dd", cpp_sources=cxT1_t1r_CPP__T1,
            cuda_sources=cxT1_t1r_SRC__T1, functions=["cxT1_t1r_run", "cxT1_t1r_coop_info", "cxT1_t1r_set_maps"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False)
    return cxT1_t1r_HOLD__T1[0]


def cxT1_t1r_go__T1(x, ids, tw, state, id_start, w_start, count):
    t = cxT1_t1r_torch__T1
    if ids.dtype != t.int32:
        ids = ids.to(t.int32)
    if tw.dtype != t.float32:
        tw = tw.float()
    L = state["large"]
    C = state["cxT1"]["t1r"]
    dev = x.device
    inter = t.empty((8, 4096), dtype=t.bfloat16, device=dev)
    ybuf = t.empty((8, 4096), dtype=t.bfloat16, device=dev)
    out = t.empty((1, 4096), dtype=t.bfloat16, device=dev)
    cxT1_t1r_ext__T1().cxT1_t1r_run(x.contiguous(), ids.contiguous(), tw.contiguous(),
                            L["w13"], L["gs13"], L["w2"], L["gs2"], C["pnw"],
                            inter, ybuf, C["ssacc"], C["ctr"], out, int(id_start), int(w_start), int(count), 0)
    return out


def cand_prepare_T1(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    t = cxT1_t1r_torch__T1
    if not state.get("large_ok", False) or "large" not in state:
        raise RuntimeError("cxT1_t1r needs the MOE_LARGE packing (positive normal E4M3 block scales)")
    dev = weights["w13"].device
    L = state["large"]
    ext = cxT1_t1r_ext__T1()
    if int(ext.cxT1_t1r_coop_info(0)) != 1:
        raise RuntimeError("cxT1_t1r: device cannot co-schedule the full grid cooperatively")
    if int(ext.cxT1_t1r_set_maps(L["w13"], L["w2"])) != 1:
        raise RuntimeError("cxT1_t1r: tensor map encoding failed")
    pnw = state["ms"]["pnw"] if "ms" in state else weights["post_norm_w"].contiguous()
    base = state.get("cxT1", {}).get("t1v")
    if base is not None and "ctr" in base and "ssacc" in base:
        # Reuse the T1 section's zero-at-rest counters / sums (every call restores them): no new workspace.
        ctr, ssacc = base["ctr"], base["ssacc"]
    else:
        ctr = t.zeros(64, dtype=t.int32, device=dev)
        ssacc = t.zeros(8, dtype=t.float32, device=dev)
    cx = state.setdefault("cxT1", {})
    cx["t1r"] = {"ctr": ctr, "ssacc": ssacc, "pnw": pnw}
    t.cuda.synchronize()
    return state


def cand_run_T1(data, state):
    if "cxT1" not in state or not _cx_s1_ok(state["cxT1"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    t = cxT1_t1r_torch__T1
    cfg = data["config"]
    start, count = int(cfg["local_start"]), int(cfg["local_count"])
    if count > 32 or count < 1:
        raise ValueError("cxT1_t1r supports 1..32 local experts")
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    T = x.shape[0]
    if T == 1:
        return cxT1_t1r_go__T1(x, ids, tw, state, start, start, count)
    outs = [cxT1_t1r_go__T1(x[i:i + 1], ids[i:i + 1], tw[i:i + 1], state, start, start, count) for i in range(T)]
    return t.cat(outs, dim=0)
# ==== CX T1 cxT1_t1r END ====

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 1 and r[1] == 1)]
_IID_ROUTES.insert(0, (1, 1, cand_prepare_T1, cand_run_T1, True))
# ==== IID T1 END ====


# ==== IID T8 BEGIN ====
# ==== CX T2-8 cxT8_t8m: t8w + 4-ballot count radix with lane-mask tie-break (fewer prologue instructions) ====
import torch as cxT8_t8m_torch__T8

cxT8_t8m_SRC__T8 = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#ifndef CX_G2_LDCG
#define CX_G2_LDCG 0
#endif
#define DEV __device__ __forceinline__
#define CXW_RB 1040
#define CXW_WBUF (8 * CXW_RB)
#define CXW_ZOFF (8 * CXW_WBUF + 2 * 8 * 2 * 32 * 16)
#define CXW_SMEM (CXW_ZOFF + 1024)
#define CXW_NCTR 257
#define CXW_TGT 32

DEV uint4 cxT8_t8m_ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// coherent L2 load (inter is produced by other CTAs of this grid; read only after the acquire)
DEV uint4 cxT8_t8m_ldcg(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
// immutable prepared tables only (global scales x 128, FP32 1 + post-norm weight)
DEV uint32_t cxT8_t8m_ldg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEV void cxT8_t8m_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEV void cxT8_t8m_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cxT8_t8m_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
DEV void cxT8_t8m_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
DEV void cxT8_t8m_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void cxT8_t8m_gd_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void cxT8_t8m_gd_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void cxT8_t8m_named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
DEV int cxT8_t8m_acq(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void cxT8_t8m_st_rel_cta(int* p, int v) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("st.release.cta.shared.b32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory");
}
DEV int cxT8_t8m_ld_acq_cta(const int* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  int v;
  asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
DEV void cxT8_t8m_release(int* p, int n) {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(n) : "memory");
}
DEV uint32_t cxT8_t8m_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
DEV uint32_t cxT8_t8m_mul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
DEV uint32_t cxT8_t8m_mul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
DEV uint32_t cxT8_t8m_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
template <int H>
DEV void cxT8_t8m_dq(uint32_t w, uint32_t SA, uint32_t SB, uint32_t (&a)[4], uint32_t m8, uint32_t m64, uint32_t m821) {
  const uint32_t r0 = w & 0x81C081C0u;
  const uint32_t r1 = (w & 0x10381038u) * m8;
  const uint32_t r2 = (w & 0x02070207u) * m64;
  const uint32_t r3 = (((w >> 7) & 0x00D800D8u) * m821) & 0x81C081C0u;  // ms9 layout (reg3 pairs swapped)
  if (H == 0) {
    a[0] = cxT8_t8m_mul_lo(r0, SA); a[1] = cxT8_t8m_mul_lo(r1, SB); a[2] = cxT8_t8m_mul_lo(r2, SA); a[3] = cxT8_t8m_mul_lo(r3, SB);
  } else {
    a[0] = cxT8_t8m_mul_hi(r0, SA); a[1] = cxT8_t8m_mul_hi(r1, SB); a[2] = cxT8_t8m_mul_hi(r2, SA); a[3] = cxT8_t8m_mul_hi(r3, SB);
  }
}
DEV void cxT8_t8m_dqr(uint32_t w, uint32_t (&a)[4], uint32_t m8, uint32_t m64, uint32_t m821) {
  a[0] = w & 0x81C081C0u;
  a[1] = (w & 0x10381038u) * m8;
  a[2] = (w & 0x02070207u) * m64;
  a[3] = (((w >> 7) & 0x00D800D8u) * m821) & 0x81C081C0u;  // ms9 layout (reg3 pairs swapped)
}
DEV void cxT8_t8m_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void cxT8_t8m_mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                 "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
DEV uint32_t cxT8_t8m_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
DEV int cxT8_t8m_local(const int* gids, int p, int start, int count) {
  const int g = gids[p] - start;
  return (g >= 0 && g < count) ? g : -1;
}

template <bool LDCG, bool POST, bool P2>
DEV void cxT8_t8m_main(float (&acc)[2][4], uint4 (&wr)[8][2], const uint4 (&sr)[2], const uint4* np, bool hn,
                     uint32_t baddr, const uint4* bgp, uint32_t m8, uint32_t m16, uint32_t m64, uint32_t m821,
                     uint32_t m20) {
  uint4 bv[8][2];
  if constexpr (LDCG) {
    bv[0][0] = cxT8_t8m_ldcg(bgp); bv[0][1] = cxT8_t8m_ldcg(bgp + 1);
    bv[1][0] = cxT8_t8m_ldcg(bgp + 8); bv[1][1] = cxT8_t8m_ldcg(bgp + 9);
  }
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    if constexpr (LDCG) {
      if (g + 2 < 8) {
        bv[g + 2][0] = cxT8_t8m_ldcg(bgp + (g + 2) * 8);
        bv[g + 2][1] = cxT8_t8m_ldcg(bgp + (g + 2) * 8 + 1);
      }
    }
    const uint32_t sw = (g < 4) ? cxT8_t8m_u4c(sr[0], g) : cxT8_t8m_u4c(sr[1], g - 4);
    uint4 bA, bB;
    if constexpr (LDCG) { bA = bv[g][0]; bB = bv[g][1]; }
    else { cxT8_t8m_lds4(baddr + g * 128, bA); cxT8_t8m_lds4(baddr + g * 128 + 16, bB); }
    if constexpr (POST) {
      float d0[4], d1[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t bb0 = s == 0 ? bA.x : s == 1 ? bA.z : s == 2 ? bB.x : bB.z;
        const uint32_t bb1 = s == 0 ? bA.y : s == 1 ? bA.w : s == 2 ? bB.y : bB.w;
        uint32_t a0[4], a1[4];
        cxT8_t8m_dqr(cxT8_t8m_u4c(wr[g][0], s), a0, m8, m64, m821);
        cxT8_t8m_dqr(cxT8_t8m_u4c(wr[g][1], s), a1, m8, m64, m821);
        if (s == 0) {
          cxT8_t8m_mma0(d0, a0, bb0, bb1);
          cxT8_t8m_mma0(d1, a1, bb0, bb1);
        } else {
          cxT8_t8m_mma(d0, a0, bb0, bb1);
          cxT8_t8m_mma(d1, a1, bb0, bb1);
        }
      }
      const float f0 = __uint_as_float(cxT8_t8m_prmt(sw, 0u, 0x4440u) * m20 + 0x67800000u);
      const float f1 = __uint_as_float(cxT8_t8m_prmt(sw, 0u, 0x4441u) * m20 + 0x67800000u);
      const float f2 = __uint_as_float(cxT8_t8m_prmt(sw, 0u, 0x4442u) * m20 + 0x67800000u);
      const float f3 = __uint_as_float(cxT8_t8m_prmt(sw, 0u, 0x4443u) * m20 + 0x67800000u);
      acc[0][0] = fmaf(d0[0], f0, acc[0][0]);
      acc[0][2] = fmaf(d0[2], f1, acc[0][2]);
      acc[1][0] = fmaf(d1[0], f2, acc[1][0]);
      acc[1][2] = fmaf(d1[2], f3, acc[1][2]);
      if constexpr (P2) {
        acc[0][1] = fmaf(d0[1], f0, acc[0][1]);
        acc[0][3] = fmaf(d0[3], f1, acc[0][3]);
        acc[1][1] = fmaf(d1[1], f2, acc[1][1]);
        acc[1][3] = fmaf(d1[3], f3, acc[1][3]);
      }
    } else {
      const uint32_t SA = (sw & 0x00FF00FFu) * m16 + 0x77807780u;
      const uint32_t SB = cxT8_t8m_prmt(sw, 0u, 0x4341u) * m16 + 0x77807780u;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t bb0 = s == 0 ? bA.x : s == 1 ? bA.z : s == 2 ? bB.x : bB.z;
        const uint32_t bb1 = s == 0 ? bA.y : s == 1 ? bA.w : s == 2 ? bB.y : bB.w;
        uint32_t a0[4], a1[4];
        cxT8_t8m_dq<0>(cxT8_t8m_u4c(wr[g][0], s), SA, SB, a0, m8, m64, m821);
        cxT8_t8m_dq<1>(cxT8_t8m_u4c(wr[g][1], s), SA, SB, a1, m8, m64, m821);
        cxT8_t8m_mma(acc[0], a0, bb0, bb1);
        cxT8_t8m_mma(acc[1], a1, bb0, bb1);
      }
    }
    if (hn) {
      wr[g][0] = cxT8_t8m_ldg_w(np + g * 64);
      wr[g][1] = cxT8_t8m_ldg_w(np + g * 64 + 32);
    }
  }
}

// gs1s / gs2s: global scales x 128 (exact); pnwf: FP32 1 + post-norm weight (same RN value as the in-kernel add).
// Expert order of the queue: route count descending, local id ascending (ballot ranks, identical in every CTA).
template <bool P2, bool CARRY>
__global__ void __launch_bounds__(256, 2)
cxT8_t8m_fused(const uint4* __restrict__ W1, const uint4* __restrict__ S1, const float* __restrict__ gs1s,
             const uint4* __restrict__ W2, const uint4* __restrict__ S2, const float* __restrict__ gs2s,
             const __nv_bfloat16* x, const int* gids, int T, int start, int count,
             __nv_bfloat16* inter, float* ybuf, float* ss, const float* __restrict__ pnwf, int* ctr,
             unsigned m8, unsigned m16, unsigned m64, unsigned m821, unsigned m20, int post_i) {
  __shared__ int s_cnt[32];
  __shared__ int s_list[32][8];
  __shared__ int s_act[32];
  __shared__ int s_q0;
  __shared__ int s_qb[2];
  __shared__ int s_pf[2];
  extern __shared__ __align__(16) uint8_t cxT8_t8m_smem[];
  float4* s_red = reinterpret_cast<float4*>(cxT8_t8m_smem + 8 * CXW_WBUF);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = lane >> 2, q = lane & 3;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(cxT8_t8m_smem);
  const uint32_t sxw = sbase + warp * CXW_WBUF;
  const uint32_t szero = sbase + CXW_ZOFF;
  const int npairs = T * 8;
  const bool post = post_i != 0;
  constexpr bool kLDCG = CX_G2_LDCG != 0;
  constexpr int kPMAX = P2 ? 2 : 1;
  const int eb = lane >> 4, er = (lane >> 1) & 7, erh = lane & 1;
  const int wslot = lane ^ ((lane >> 3) & 3);
  const unsigned full = 0xffffffffu;

  int q0r = 0;
  if (tid == 32) q0r = atomicAdd(ctr, 2);
  if (tid < 4) {
    const int li = (int)blockIdx.x + tid * (int)gridDim.x;
    if (li < T * 64) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + (size_t)li * 128));
  }
  if (tid < 64) cxT8_t8m_sts4(szero + tid * 16, make_uint4(0u, 0u, 0u, 0u));
  int ide0 = -1, ide1 = -1;
  if (lane < npairs) ide0 = cxT8_t8m_local(gids, lane, start, count);
  if (lane + 32 < npairs) ide1 = cxT8_t8m_local(gids, lane + 32, start, count);
  // Route count of local expert `lane` from 5-bit ballots (no shared memory, every warp identical).
  int ecnt;
  {
    unsigned eq0 = __ballot_sync(full, ide0 >= 0), eq1 = __ballot_sync(full, ide1 >= 0);
#pragma unroll
    for (int b = 0; b < 5; ++b) {
      const unsigned B0 = __ballot_sync(full, (ide0 >> b) & 1);
      const unsigned B1 = __ballot_sync(full, (ide1 >> b) & 1);
      const bool mb = (lane >> b) & 1;
      eq0 &= mb ? B0 : ~B0;
      eq1 &= mb ? B1 : ~B1;
    }
    ecnt = __popc(eq0) + __popc(eq1);
  }
  // Deterministic rank: count descending, local id ascending. Counts are <= T <= 8 (4 bits): 4-ballot radix on the
  // count, ties broken by the lane mask (lower id first) == the 9-bit key ((cnt << 5) | (31 - lane)) rank.
  int erank;
  {
    const int ck = min(ecnt, 8);
    unsigned eq = full, gt = 0u;
#pragma unroll
    for (int bit = 3; bit >= 0; --bit) {
      const bool mb = (ck >> bit) & 1;
      const unsigned bb = __ballot_sync(full, mb);
      if (mb) eq &= bb;
      else { gt |= eq & bb; eq &= ~bb; }
    }
    erank = __popc(gt) + __popc(eq & ((1u << lane) - 1u));
  }
  const int nact = __popc(__ballot_sync(full, ecnt > 0));
  if (warp == 0) s_cnt[lane] = 0;
  if (tid == 32) s_q0 = q0r;
  if (tid < 2) s_pf[tid] = 0;
  __syncthreads();
  const int n1s = nact * 128;
  const int n2i = nact * 128;
  const int nsg = min(n2i, 2 * (int)gridDim.x);
  const int np2 = (n2i - nsg) >> 1;
  const int npe = n1s + np2;
  const int total = npe + nsg;
  int slot = s_q0;
  if (slot >= total) { cxT8_t8m_wait_all(); return; }
  int nslot = slot + 1;

  auto dec_raw = [&](int sl, int sb, int& ai, int& item, bool& g2) {
    if (sl < n1s) { g2 = false; ai = sl >> 7; item = ((sl & 127) << 1) + sb; }
    else {
      g2 = true;
      const int s2 = sl - n1s;
      const int gi = (s2 < np2) ? ((s2 << 1) + sb) : (np2 + s2);
      ai = gi >> 7; item = gi & 127;
    }
  };
  const uint32_t wlo = ((uint32_t)warp << 9) | (uint32_t)lane;
  const uint32_t slo = ((uint32_t)warp << 6) | ((uint32_t)lane << 1);
  auto uidx = [&](bool g2, int e, int item) -> uint32_t {
    return ((uint32_t)e << (g2 ? 7 : 8)) + (uint32_t)item;
  };
  auto wptr = [&](bool g2, uint32_t ui) -> const uint4* { return (g2 ? W2 : W1) + ((ui << 12) | wlo); };
  auto sptr = [&](bool g2, uint32_t ui) -> const uint4* { return (g2 ? S2 : S1) + ((ui << 9) | slo); };

  uint4 wr[8][2];
  uint4 sr[2], srn[2];
  int staged = -2;
  bool pend = false;
  bool scl = false;
  {
    bool g2; int ai, item;
    dec_raw(slot, 0, ai, item, g2);
    const int e = __ffs(__ballot_sync(full, ecnt > 0 && erank == ai)) - 1;
    const uint32_t ui = uidx(g2, e, item);
    const uint4* wp = wptr(g2, ui);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      wr[g][0] = cxT8_t8m_ldg_w(wp + g * 64);
      wr[g][1] = cxT8_t8m_ldg_w(wp + g * 64 + 32);
    }
    const uint4* sp = sptr(g2, ui);
    sr[0] = cxT8_t8m_ldg_w(sp);
    sr[1] = cxT8_t8m_ldg_w(sp + 1);
    srn[0] = sr[0]; srn[1] = sr[1];
    if (!g2) {
      const unsigned b0 = __ballot_sync(full, ide0 == e);
      const unsigned b1 = __ballot_sync(full, ide1 == e);
      unsigned long long mm = (unsigned long long)b0 | ((unsigned long long)b1 << 32);
      int rr = 0;
      while (mm != 0ull && rr < 8) {
        const int p = __ffsll((long long)mm) - 1;
        mm &= mm - 1ull;
        const __nv_bfloat16* src = x + (size_t)(p >> 3) * 4096 + warp * 512;
        cxT8_t8m_cp16(sxw + rr * CXW_RB + lane * 16, src + lane * 8);
        cxT8_t8m_cp16(sxw + rr * CXW_RB + (lane + 32) * 16, src + (lane + 32) * 8);
        ++rr;
      }
      cxT8_t8m_commit();
      staged = e;
      pend = true;
      scl = post && rr <= kPMAX;
      __syncwarp();
    }
  }
  cxT8_t8m_gd_launch();
  if (warp == 0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      if (it * 32 >= npairs) break;
      const int p = it * 32 + lane;
      const int e = it ? ide1 : ide0;
      const unsigned mm = __match_any_sync(full, e);
      const int base = (e >= 0) ? s_cnt[e] : 0;
      const int rank = __popc(mm & ((1u << lane) - 1u));
      if (e >= 0 && base + rank < 8) s_list[e][base + rank] = p;
      __syncwarp();
      if (e >= 0 && rank == 0) s_cnt[e] = min(base + __popc(mm), 8);
      __syncwarp();
    }
    if (ecnt > 0) s_act[erank] = lane;
  }
  __syncthreads();

  auto decode = [&](int sl, int sb, int& e, int& item, bool& g2) {
    int ai;
    dec_raw(sl, sb, ai, item, g2);
    e = s_act[ai];
  };
  auto stage_rows = [&](int en, bool gg2) {
    const int nr = s_cnt[en];
    const uint32_t d0 = sxw + lane * 16;
    const __nv_bfloat16* xb = (gg2 ? (const __nv_bfloat16*)inter : x) + warp * 512 + lane * 8;
    const int sh = gg2 ? 0 : 3;
#pragma unroll 1
    for (int rr = 0; rr < nr; ++rr) {
      const int p = s_list[en][rr];
      const __nv_bfloat16* src = xb + ((p >> sh) << 12);
      const uint32_t dst = d0 + rr * CXW_RB;
      cxT8_t8m_cp16(dst, src);
      cxT8_t8m_cp16(dst + 512, src + 256);
    }
    cxT8_t8m_commit();
  };

  uint32_t ready = 0;
  int sub = 0, grabbed = 0;
  unsigned uc = 0;
  int cur = 0;
  if constexpr (CARRY) {
    int e0, it0; bool g20;
    decode(slot, 0, e0, it0, g20);
    cur = (int)uidx(g20, e0, it0) | (s_cnt[e0] << 16) | (g20 ? (1 << 24) : 0);
  }
  while (true) {
    const int buf = uc & 1;
    int e, item, te; bool g2;
    if constexpr (CARRY) {
      g2 = ((cur >> 24) & 1) != 0;
      const uint32_t cui = (uint32_t)cur & 0xFFFFu;
      e = (int)(cui >> (g2 ? 7 : 8));
      item = (int)(cui & (g2 ? 127u : 255u));
      te = (cur >> 16) & 0xFF;
    } else {
      decode(slot, sub, e, item, g2);
      te = s_cnt[e];
    }
    const int key = g2 ? e + 32 : e;
    const bool upost = post && te <= kPMAX && !(kLDCG && g2);
    const bool same = (sub == 0) && (slot < npe);
    const bool hn = same || nslot < total;
    const int ns = same ? slot : nslot;
    const int nsb = same ? 1 : 0;
    const bool grab = (!same) && hn;
    const uint4* np = W1;
    int nxt = 0;
    int pe = 0;
    bool pg2 = false;
    if (hn) {
      int e2, it2; bool g22;
      decode(ns, nsb, e2, it2, g22);
      pe = e2;
      pg2 = g22;
      const uint32_t ui = uidx(g22, e2, it2);
      np = wptr(g22, ui);
      const uint4* sp = sptr(g22, ui);
      srn[0] = cxT8_t8m_ldg_w(sp);
      srn[1] = cxT8_t8m_ldg_w(sp + 1);
      if constexpr (CARRY) nxt = (int)ui | (s_cnt[e2] << 16) | (g22 ? (1 << 24) : 0);
    }
    if (kLDCG && g2) {
      if (!((ready >> e) & 1u)) {
        while (cxT8_t8m_acq(ctr + 1 + e * 8 + warp) < CXW_TGT) __nanosleep(32);
        __syncwarp();
        ready |= 1u << e;
      }
    } else if (staged != key) {
      if (pend) cxT8_t8m_wait_all();
      if (g2) {
        while (cxT8_t8m_acq(ctr + 1 + e * 8 + warp) < CXW_TGT) __nanosleep(32);
      }
      __syncwarp();
      stage_rows(e, g2);
      staged = key;
      pend = true;
      scl = post && te <= kPMAX && !g2;  // G2 rows of post experts arrive pre-scaled by 2^32
    }
    if (pend) {
      cxT8_t8m_wait_all();
      __syncwarp();
      pend = false;
      if (scl) {
        const int nsc = P2 ? te * 64 : 64;
        for (int i = lane; i < nsc; i += 32) {
          const uint32_t sa = sxw + (uint32_t)(i >> 6) * CXW_RB + (uint32_t)(i & 63) * 16u;
          uint4 v;
          cxT8_t8m_lds4(sa, v);
          v.x = cxT8_t8m_bmul2(v.x, 0x4F804F80u); v.y = cxT8_t8m_bmul2(v.y, 0x4F804F80u);
          v.z = cxT8_t8m_bmul2(v.z, 0x4F804F80u); v.w = cxT8_t8m_bmul2(v.w, 0x4F804F80u);
          cxT8_t8m_sts4(sa, v);
        }
        __syncwarp();
        scl = false;
      }
    }
    if (grab && tid == 0) grabbed = atomicAdd(ctr, 1);
    if (!kLDCG && grab && pg2 && warp == 1 && (pe + 32) != key) {
      bool ok = true;
      if (lane < 8) ok = cxT8_t8m_acq(ctr + 1 + pe * 8 + lane) >= CXW_TGT;
      const bool all8 = __all_sync(full, ok);
      __syncwarp();  // lanes 0-7's gpu-scope acquires precede lane 0's release below
      if (lane == 0 && all8) cxT8_t8m_st_rel_cta(s_pf + buf, (int)uc + 1);
    }
    const int col = (warp - (int)(uc & 7u)) & 7;
    const bool is_ep = col < te;
    uint32_t esc_raw = 0u, pw_raw = 0u;
    if (is_ep) {
      esc_raw = cxT8_t8m_ldg_u32(g2 ? (const void*)(gs2s + e) : (const void*)(gs1s + e));
      if (g2) pw_raw = cxT8_t8m_ldg_u32(pnwf + 32 * item + 16 * eb + er + 8 * erh);
    }
    const int brow = min(r, te - 1);
    float acc[2][4];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[b][i] = 0.f;
    if (kLDCG && g2) {
      const int pr = s_list[e][brow];
      const uint4* bgp = reinterpret_cast<const uint4*>(inter + (size_t)pr * 4096 + warp * 512 + q * 16);
      cxT8_t8m_main<kLDCG, false, false>(acc, wr, sr, np, hn, 0u, bgp, m8, m16, m64, m821, m20);
    } else if (upost) {
      uint32_t ba = szero;
      if (r == 2 * q) ba = sxw + q * 32;
      else if (P2 && te == 2 && r == 2 * q + 1) ba = sxw + CXW_RB + q * 32;
      cxT8_t8m_main<false, true, P2>(acc, wr, sr, np, hn, ba, nullptr, m8, m16, m64, m821, m20);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v0 = acc[b][0], v2 = acc[b][2];
        v0 += __shfl_xor_sync(full, v0, 1);
        v2 += __shfl_xor_sync(full, v2, 1);
        v0 += __shfl_xor_sync(full, v0, 2);
        v2 += __shfl_xor_sync(full, v2, 2);
        acc[b][0] = v0; acc[b][2] = v2;
        if constexpr (P2) {
          float v1 = acc[b][1], v3 = acc[b][3];
          v1 += __shfl_xor_sync(full, v1, 1);
          v3 += __shfl_xor_sync(full, v3, 1);
          v1 += __shfl_xor_sync(full, v1, 2);
          v3 += __shfl_xor_sync(full, v3, 2);
          acc[b][1] = v1; acc[b][3] = v3;
        } else {
          acc[b][1] = 0.f; acc[b][3] = 0.f;
        }
      }
    } else {
      const uint32_t baddr = sxw + brow * CXW_RB + q * 32;
      cxT8_t8m_main<false, false, false>(acc, wr, sr, np, hn, baddr, nullptr, m8, m16, m64, m821, m20);
    }
    if (!same && hn) {
      int en, ten; bool g2n;
      if constexpr (CARRY) {
        g2n = ((nxt >> 24) & 1) != 0;
        en = (int)(((uint32_t)nxt & 0xFFFFu) >> (g2n ? 7 : 8));
        ten = (nxt >> 16) & 0xFF;
      } else {
        int itn;
        decode(nslot, 0, en, itn, g2n);
        ten = s_cnt[en];
      }
      const int keyn = g2n ? en + 32 : en;
      if (keyn != staged && !(kLDCG && g2n)) {
        bool ok = g2n ? (cxT8_t8m_ld_acq_cta(s_pf + buf) == (int)uc + 1) : true;
        // Second chance (per warp): this warp stages only its own 512 inter columns = G1 group `warp` of expert en;
        // every lane acquires that group counter itself (gpu scope) before its cp.async reads of inter.
        if (g2n && !__all_sync(full, ok)) ok = cxT8_t8m_acq(ctr + 1 + en * 8 + warp) >= CXW_TGT;
        if (__all_sync(full, ok)) {
          __syncwarp();
          stage_rows(en, g2n);
          staged = keyn;
          pend = true;
          scl = post && ten <= kPMAX && !g2n;  // G2 rows already carry the 2^32 offset
        }
      }
    }
#pragma unroll
    for (int b = 0; b < 2; ++b)
      s_red[((buf * 8 + warp) * 2 + b) * 32 + wslot] = make_float4(acc[b][0], acc[b][2], acc[b][1], acc[b][3]);
    if (grab && tid == 0) s_qb[buf] = grabbed;
    __syncthreads();
    const int newn = grab ? s_qb[buf] : nslot;
    if (is_ep) {
      const float2* rp = reinterpret_cast<const float2*>(
          s_red + (buf * 16 + eb) * 32 + (((er << 2) | (col >> 1)) ^ (er >> 1))) + (col & 1);
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float2 t2 = rp[w * 128];
        s0 += t2.x;
        s1 += t2.y;
      }
      const float sc = __uint_as_float(esc_raw);  // global scale x 128, prepared (exact power-of-two product)
      const uint32_t pr = (uint32_t)s_list[e][col];
      if (!g2) {
        const uint32_t row = (uint32_t)(16 * item + 8 * eb + er);
        const float gg = s0 * sc, uu = s1 * sc;
        // __fdividef: <= 2 ulp; denominator > 2^126 (gate < ~-87) gives 0 (the SiLU limit)
        const float o = __fdividef(gg, 1.f + __expf(-gg)) * uu;
        // experts with post-scaled G2 units read inter x 2^32 (exact power of two, same bf16 mantissa)
        const float osc = (!kLDCG && post && te <= kPMAX) ? 4294967296.0f : 1.0f;
        if (erh == 0) inter[(pr << 12) | row] = __float2bfloat16_rn(o * osc);
        if (sub == 1) {
          __syncwarp();
          cxT8_t8m_named_bar(1, 32 * te);
          if (col == 0 && lane == 0) cxT8_t8m_release(ctr + 1 + e * 8 + (item >> 5), 2);
        }
      } else {
        const uint32_t row = (uint32_t)(32 * item + 16 * eb + er + 8 * erh);
        const float wv = __uint_as_float(pw_raw);  // FP32 (1 + post_norm_w), prepared
        const float z = (erh ? s1 : s0) * sc * wv;
        ybuf[(pr << 12) | row] = z;
        float p = z * z;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) p += __shfl_xor_sync(full, p, o);
        __syncwarp();
        if (lane == 0) ss[(pr << 7) | (uint32_t)item] = p;
      }
    }
    sr[0] = srn[0];
    sr[1] = srn[1];
    ++uc;
    if constexpr (CARRY) cur = nxt;
    if (same) { sub = 1; }
    else {
      if (!hn) break;
      slot = nslot; nslot = newn; sub = 0;
    }
  }
  cxT8_t8m_wait_all();
  __syncthreads();
}

__global__ void __launch_bounds__(256) cxT8_t8m_final(const float* ybuf, const float* ss, const float* tw,
                                                    const int* gids, int start, int count, __nv_bfloat16* out,
                                                    int* ctr, int trig) {
  const int t = blockIdx.x, part = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float coef[8];
  __shared__ unsigned s_live;
  if (warp == 0) {
    int e = -1;
    if (lane < 8) e = cxT8_t8m_local(gids, t * 8 + lane, start, count);
    const unsigned m = __ballot_sync(0xffffffffu, lane < 8 && e >= 0);
    if (lane == 0) s_live = m;
  }
  const float twv = tw[t * 8 + warp];
  __syncthreads();
  const unsigned live = s_live;
  cxT8_t8m_gd_wait();
  if (trig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int col = part * 1024 + tid * 4;
  float4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s)
    yv[s] = ((live >> s) & 1u) ? *reinterpret_cast<const float4*>(ybuf + (size_t)(t * 8 + s) * 4096 + col)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
  {
    const int pair = t * 8 + warp;
    const bool lv = (live >> warp) & 1u;
    float sum = 0.f;
    if (lv) {
      const float4 v = reinterpret_cast<const float4*>(ss + (size_t)pair * 128)[lane];
      sum = (v.x + v.y) + (v.z + v.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) coef[warp] = lv ? twv * rsqrtf(sum * (1.f / 4096.f) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float c = coef[s];
    a0 += c * yv[s].x; a1 += c * yv[s].y; a2 += c * yv[s].z; a3 += c * yv[s].w;
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1), hi = __floats2bfloat162_rn(a2, a3);
  uint2 o;
  o.x = *reinterpret_cast<uint32_t*>(&lo);
  o.y = *reinterpret_cast<uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(out + (size_t)t * 4096 + col) = o;
  __syncthreads();
  if (t == 0 && part == 0) {
    for (int i = tid; i < CXW_NCTR; i += 256) ctr[i] = 0;  // fused grid complete: restore queue/counters
  }
}

template <typename K, typename... Args>
static void cxT8_t8m_launch(K kern, dim3 grid, dim3 block, size_t smem, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, args...);
}

static bool cxT8_t8m_init_done = false;
static void cxT8_t8m_init() {
  if (cxT8_t8m_init_done) return;
  cudaFuncSetAttribute(cxT8_t8m_fused<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXW_SMEM);
  cudaFuncSetAttribute(cxT8_t8m_fused<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXW_SMEM);
  cudaFuncSetAttribute(cxT8_t8m_fused<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, CXW_SMEM);
  cxT8_t8m_init_done = true;
}

int64_t cxT8_t8m_info(int64_t which) {
  cxT8_t8m_init();
  cudaFuncAttributes a;
  cudaError_t err;
  if (which <= 1) err = cudaFuncGetAttributes(&a, cxT8_t8m_fused<false, true>);
  else if (which == 2) err = cudaFuncGetAttributes(&a, cxT8_t8m_fused<true, true>);
  else err = cudaFuncGetAttributes(&a, cxT8_t8m_fused<false, false>);
  if (err != cudaSuccess) { cudaGetLastError(); return -1; }
  if (which == 1) return (int64_t)a.numRegs;
  return (int64_t)a.localSizeBytes;
}

void cxT8_t8m_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
                torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnwf,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
                torch::Tensor ctr, int64_t grid, int64_t start, int64_t count, int64_t trig, int64_t post,
                int64_t p2, int64_t carry) {
  const int T = x.size(0);
  TORCH_CHECK(T >= 1 && T <= 8, "cxT8_t8m path needs T <= 8");
  TORCH_CHECK(count >= 1 && count <= 32, "cxT8_t8m path needs <= 32 local experts");
  cxT8_t8m_init();
  const int st = (int)start, ct = (int)count;
  auto kern = carry ? (p2 ? cxT8_t8m_fused<true, true> : cxT8_t8m_fused<false, true>) : cxT8_t8m_fused<false, false>;
  cxT8_t8m_launch(kern, dim3((int)grid), dim3(256), CXW_SMEM, false,
                (const uint4*)w1.data_ptr(), (const uint4*)s1.data_ptr(), (const float*)g1.data_ptr(),
                (const uint4*)w2.data_ptr(), (const uint4*)s2.data_ptr(), (const float*)g2.data_ptr(),
                (const __nv_bfloat16*)x.data_ptr(), (const int*)gids.data_ptr(), T, st, ct,
                (__nv_bfloat16*)inter.data_ptr(), (float*)ybuf.data_ptr(), (float*)ss.data_ptr(),
                (const float*)pnwf.data_ptr(), (int*)ctr.data_ptr(),
                8u, 16u, 64u, 0x821u, 1u << 20, (int)post);
  cxT8_t8m_launch(cxT8_t8m_final, dim3(T, 4), dim3(256), 0, true,
                (const float*)ybuf.data_ptr(), (const float*)ss.data_ptr(), (const float*)tw.data_ptr(),
                (const int*)gids.data_ptr(), st, ct, (__nv_bfloat16*)out.data_ptr(), (int*)ctr.data_ptr(), (int)trig);
}
"""

cxT8_t8m_CPP__T8 = r"""
void cxT8_t8m_run(torch::Tensor x, torch::Tensor gids, torch::Tensor tw,
                torch::Tensor w1, torch::Tensor s1, torch::Tensor g1,
                torch::Tensor w2, torch::Tensor s2, torch::Tensor g2, torch::Tensor pnwf,
                torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out,
                torch::Tensor ctr, int64_t grid, int64_t start, int64_t count, int64_t trig, int64_t post,
                int64_t p2, int64_t carry);
int64_t cxT8_t8m_info(int64_t which);
"""

cxT8_t8m_HOLD__T8 = [None]


def cxT8_t8m_ext__T8():
    if cxT8_t8m_HOLD__T8[0] is None:
        from torch.utils.cpp_extension import load_inline
        cxT8_t8m_HOLD__T8[0] = load_inline(
            name="cxT8_t8m_lanerank_cnt4_v1_h8479b81a", cpp_sources=cxT8_t8m_CPP__T8, cuda_sources=cxT8_t8m_SRC__T8,
            functions=["cxT8_t8m_run", "cxT8_t8m_info"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DCX_G2_LDCG=0"],
            verbose=False)
    return cxT8_t8m_HOLD__T8[0]


def cxT8_t8m_go__T8(x, gids, tw, state, id_start, w_start, count, p2=None, carry=None):
    t = cxT8_t8m_torch__T8
    x = x.contiguous()
    if gids.dtype != t.int32:
        gids = gids.to(t.int32)
    gids = gids.contiguous()
    if tw.dtype != t.float32:
        tw = tw.float()
    tw = tw.contiguous()
    ms = state["ms"]
    C = state["cxT8"]["t8m"]
    T = x.shape[0]
    dev = x.device
    sl = slice(w_start, w_start + count)
    inter = t.empty((T * 8, 4096), dtype=t.bfloat16, device=dev)
    ybuf = t.empty((T * 8, 4096), dtype=t.float32, device=dev)
    ss = t.empty((T * 8, 128), dtype=t.float32, device=dev)
    out = t.empty((T, 4096), dtype=t.bfloat16, device=dev)
    pv = C["p2"] if p2 is None else int(p2)
    cv = C["carry"] if carry is None else int(carry)
    if not cv:
        pv = 0
    cxT8_t8m_ext__T8().cxT8_t8m_run(x, gids, tw,
                            ms["w1"][sl], ms["s1"][sl], C["g1s"][sl], ms["w2"][sl], ms["s2"][sl], C["g2s"][sl],
                            C["pnwf"], inter, ybuf, ss, out, C["ctr"], C["sm"] * 2, int(id_start), int(count),
                            0, int(C["post"]), int(pv), int(cv))
    return out


def cxT8_t8m_selftest__T8(state):
    t = cxT8_t8m_torch__T8
    dev = state["ms"]["w1"].device
    try:
        gen = t.Generator(device=dev)
        gen.manual_seed(1234567)
        cases = []
        ids = t.tensor([[(tk // 2) * 3 + j for j in range(3)] + [40 + j for j in range(5)] for tk in range(8)],
                       dtype=t.int32, device=dev)
        cases.append(ids)
        ids2 = t.tensor([[0, 1, 2, 3, 50, 60, 70, 80], [0, 1, 4, 5, 51, 61, 71, 81],
                         [6, 1, 7, 8, 52, 62, 72, 82], [9, 10, 11, 12, 13, 14, 15, 16],
                         [9, 17, 18, 19, 53, 63, 73, 83], [20, 21, 22, 23, 24, 25, 26, 27],
                         [20, 28, 29, 30, 31, 64, 74, 84], [28, 2, 5, 13, 54, 65, 75, 85]],
                        dtype=t.int32, device=dev)
        cases.append(ids2)
        for ids in cases:
            for T in (8, 3):
                x = t.randn((T, 4096), device=dev, generator=gen).to(t.bfloat16)
                tw = t.rand((T, 8), device=dev, generator=gen) + 0.05
                tw = (tw / tw.sum(-1, keepdim=True)).float()
                a = cxT8_t8m_go__T8(x, ids[:T], tw, state, 0, 0, 32, p2=0).float()
                b = cxT8_t8m_go__T8(x, ids[:T], tw, state, 0, 0, 32, p2=1).float()
                t.cuda.synchronize()
                if not bool(t.isfinite(a).all()) or not bool(t.isfinite(b).all()):
                    return False
                for i in range(T):
                    na = float(a[i].norm())
                    if na <= 0.0:
                        continue
                    if not (float((a[i] - b[i]).norm()) / na < 5e-3):
                        return False
        return True
    except Exception:
        return False


def cand_prepare_T8(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    t = cxT8_t8m_torch__T8
    if "ms" not in state:
        prepare_experts_small(weights, state)
    dev = weights["w13"].device
    sm = t.cuda.get_device_properties(dev).multi_processor_count
    if "large_ok" in state:
        norm = bool(state["large_ok"])
    else:
        norm = True
        for name in ("w13_sf", "w2_sf"):
            b = weights[name].view(t.uint8)
            if bool((((b & 0x78) == 0) | ((b & 0x7F) == 0x7F) | (b >= 0x80)).any()):
                norm = False
    ms = state["ms"]
    base = state.get("cxT8", {}).get("t8w")
    if base is not None and all(k in base for k in ("ctr", "g1s", "g2s", "pnwf")):
        # Reuse the T8 section's zero-at-rest counters and prepared scale tables (no new workspace).
        ctr, g1s, g2s, pnwf = base["ctr"], base["g1s"], base["g2s"], base["pnwf"]
    else:
        ctr = t.zeros(512, dtype=t.int32, device=dev)
        g1s = (ms["g1"].float() * 128.0).contiguous()
        g2s = (ms["g2"].float() * 128.0).contiguous()
        pnwf = (weights["post_norm_w"].float() + 1.0).contiguous()
    cx = state.setdefault("cxT8", {})
    cx["t8m"] = {"ok": True, "sm": sm, "ctr": ctr, "g1s": g1s, "g2s": g2s, "pnwf": pnwf,
                 "post": 1 if norm else 0, "p2": 0, "carry": 1}
    ext = cxT8_t8m_ext__T8()
    t.cuda.synchronize()
    cx["t8m"]["carry"] = 1 if int(ext.cxT8_t8m_info(0)) == 0 else 0
    if cx["t8m"]["carry"] and norm and int(ext.cxT8_t8m_info(2)) == 0 and cxT8_t8m_selftest__T8(state):
        cx["t8m"]["p2"] = 1
    cx["t8m"]["ctr"].zero_()
    t.cuda.synchronize()
    return state


def cand_run_T8(data, state):
    if "cxT8" not in state or not _cx_s1_ok(state["cxT8"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    C = state.get("cxT8", {}).get("t8m")
    if C is None or not C.get("ok", False):
        raise RuntimeError("cxT8_t8m: cand_prepare_T8 was not run")
    cfg = data["config"]
    start, count = int(cfg["local_start"]), int(cfg["local_count"])
    if data["hidden_states"].shape[0] > 8 or count > 32 or count < 1:
        raise ValueError("cxT8_t8m path supports T <= 8 and <= 32 local experts")
    return cxT8_t8m_go__T8(data["hidden_states"], data["topk_ids"], data["topk_weights"], state, start, start, count)
# ==== CX T2-8 cxT8_t8m END ====

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 2 and r[1] == 8)]
_IID_ROUTES.insert(0, (2, 8, cand_prepare_T8, cand_run_T8, True))
# ==== IID T8 END ====








# ==== IID T16 BEGIN ====
import torch as cxT16_t16b_torch__T16

cxT16_t16b_CUDA__T16 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CXB_KC 128
#define CXB_NCHUNK 32
#define CXB_WCHUNK 18432
#define CXB_CODEB 16384
#define CXB_HW 9216
#define CXB_S 4
#define CXB_TOKMAX 16
#define CXB_NTH 128
#define CXB_KSN 11
#define CXB_NL4 3
#define CXB_NL8 1
#define CXB_NGRP 8
#define CXB_GTGT 8
#define CXB_RTGT 1024
#define CXB_SMEM 54272

__device__ __forceinline__ void cxT16_t16b_cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ int cxT16_t16b_claim(int* p) {
  int r;
  asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 2147483647;\n" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void cxT16_t16b_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cxT16_t16b_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cxT16_t16b_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ int cxT16_t16b_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int cxT16_t16b_ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cxT16_t16b_red_add(int* p) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p) : "memory");
}
__device__ __forceinline__ void cxT16_t16b_red_addn(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int cxT16_t16b_atom_addn(int* p, int v) {
  int r;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
// one K-split piece of a per-route y (FP32 MMA sum) accumulated into the BF16 y workspace (rows lo, lo+1)
__device__ __forceinline__ void cxT16_t16b_red2(__nv_bfloat16* p, float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  const uint32_t u = *reinterpret_cast<uint32_t*>(&v);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(p), "r"(u) : "memory");
}
__device__ __forceinline__ void cxT16_t16b_unpack8(const uint4& r, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(p[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}
__device__ __forceinline__ void cxT16_t16b_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t cxT16_t16b_lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short cxT16_t16b_lds16(uint32_t addr) {
  unsigned short v;
  asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void cxT16_t16b_e4m3x2_f32(unsigned short s, float& f0, float& f1) {
  asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }"
      : "=f"(f0), "=f"(f1) : "h"(s));
}
__device__ __forceinline__ void cxT16_t16b_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t cxT16_t16b_ldg_u16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.b16 %0, [%1];" : "=h"(v) : "l"(p));
  return (uint32_t)v;
}
__device__ __forceinline__ uint32_t cxT16_t16b_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t cxT16_t16b_bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT16_t16b_bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT16_t16b_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// SiLU(g) = g / (1 + e^-g): ex2 argument clamped (fminf drops NaN): d in [1, 4.85e8], finite; rcp.approx in range.
// Error a few FP32 ulp; clamp region g < -20: |error| <= 2.07e-9 |g|.
__device__ __forceinline__ float cxT16_t16b_silu(float g) {
  const float a = fminf(g * -1.4426950408889634f, 28.853900817779268f);
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return g * r;
}
__device__ __forceinline__ void cxT16_t16b_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxT16_t16b_mma0(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
__device__ __forceinline__ void cxT16_t16b_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cxT16_t16b_dq_sp(uint32_t q, uint32_t sp, uint32_t* a) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = (q & 0x10381038u) * 8u;
  const uint32_t r2 = s5u & 0x81C081C0u;
  const uint32_t r3 = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
  a[0] = cxT16_t16b_bmul2_lo(r0, sp); a[1] = cxT16_t16b_bmul2_hi(r1, sp);
  a[2] = cxT16_t16b_bmul2_lo(r2, sp); a[3] = cxT16_t16b_bmul2_hi(r3, sp);
}
__device__ __forceinline__ void cxT16_t16b_dqr(uint32_t q, uint32_t* a) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  a[0] = q & 0x81C081C0u;
  a[1] = (q & 0x10381038u) * 8u;
  a[2] = s5u & 0x81C081C0u;
  a[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
}
__device__ __forceinline__ uint4 cxT16_t16b_scale_pair(uint32_t wa, uint32_t wb, uint32_t m16) {
  uint4 pr;
  pr.x = cxT16_t16b_prmt(wa, wb, 0xC480u) * m16 + 0x70007000u;
  pr.y = cxT16_t16b_prmt(wa, wb, 0xD591u) * m16 + 0x70007000u;
  pr.z = cxT16_t16b_prmt(wa, wb, 0xE6A2u) * m16 + 0x70007000u;
  pr.w = cxT16_t16b_prmt(wa, wb, 0xF7B3u) * m16 + 0x70007000u;
  return pr;
}
__device__ __forceinline__ uint32_t cxT16_t16b_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ float cxT16_t16b_f4c(float a0, float a1, float a2, float a3, int i) {
  return i == 0 ? a0 : i == 1 ? a1 : i == 2 ? a2 : a3;
}
__device__ __forceinline__ void cxT16_t16b_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT16_t16b_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT16_t16b_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void cxT16_t16b_wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
__device__ __forceinline__ void cxT16_t16b_wg_mma16(float* c, const uint32_t* a, uint64_t desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}

__device__ __forceinline__ uint32_t cxT16_t16b_ss(int m) { return (uint32_t)(CXB_HW + (m <= 8 ? 2048 : 4096)); }

__device__ __forceinline__ void cxT16_t16b_load_w(uint32_t sbase, uint32_t ss, const uint8_t* tb, int h, int c, int st, int tid) {
  const uint8_t* src = tb + (size_t)c * CXB_WCHUNK;
  const uint32_t dst = sbase + (uint32_t)st * ss;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * CXB_NTH;
    cxT16_t16b_cp16(dst + idx * 16, src + h * 8192 + idx * 16, 16);
  }
  if (tid < 64) cxT16_t16b_cp16(dst + 8192 + tid * 16, src + CXB_CODEB + h * 1024 + tid * 16, 16);
}
__device__ __forceinline__ void cxT16_t16b_load_w64(uint32_t sbase, uint32_t ss, const uint8_t* tb, int h, int c, int st, int pt) {
  const uint8_t* src = tb + (size_t)c * CXB_WCHUNK;
  const uint32_t dst = sbase + (uint32_t)st * ss;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = pt + i * 64;
    cxT16_t16b_cp16(dst + idx * 16, src + h * 8192 + idx * 16, 16);
  }
  cxT16_t16b_cp16(dst + 8192 + pt * 16, src + CXB_CODEB + h * 1024 + pt * 16, 16);
}

template <int NT, int PM>
__device__ __forceinline__ void cxT16_t16b_unit(const bool g2, const uint8_t* tb, int h, int c0, const __nv_bfloat16* act,
                                             const int* rows_s, const int* rid_s, const int m, int ob, float gsc,
                                             int tile, uint8_t* smem, __nv_bfloat16* inter, __nv_bfloat16* ybh,
                                             const __nv_bfloat16* __restrict__ pnw, int* qctr, int* s_unit,
                                             uint32_t m16, uint32_t m20, const int NC) {
  constexpr bool POST = PM != 0;
  static_assert(!POST || NT == 1, "post-scaled paths are n8");
  static_assert(NT == 1 || NT == 2, "T <= 16");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  constexpr int S = CXB_S;
  constexpr bool WG = NT >= 2;
  constexpr int ROWS = NT * 8;
  constexpr int XST = ROWS * 256;
  constexpr uint32_t SS = CXB_HW + XST;
  constexpr uint32_t SLAST = (uint32_t)(S - 1) * SS;
  constexpr uint32_t KGO = (uint32_t)(ROWS * 128);
  constexpr int MT = 2;
  static_assert(SS % 1024 == 0, "X slices stay 1024-B aligned");
  static_assert(S * SS + 1024 <= CXB_SMEM, "smem budget");
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (sw + 1023u) & ~1023u;
  const uint32_t sxb = sb + CXB_HW;
  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  const int W = h * 4 + warp;
  const uint32_t cthr = sb + (uint32_t)(warp * 2048 + lane * 16);
  const uint32_t pthr = sb + (uint32_t)(warp * 2048 + g * 32);
  const uint32_t sct = sb + 8192u + (uint32_t)(((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
  const uint32_t s2thr = sb + 8192u + (uint32_t)((warp * MT * 8 + g) * 16);
  const uint32_t h1thr = sb + 8192u + (uint32_t)((warp * MT * 8 + g) * 16 + 2 * t);
  uint32_t pwr[MT][2] = {{0u, 0u}, {0u, 0u}};
  if (g2) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        pwr[mt][hh] = cxT16_t16b_ldg_u16(pnw + tile * 256 + mt * 128 + W * 16 + g + 8 * hh);
  }

  constexpr int NSEG = ROWS / 8;
  const uint32_t xdst0 = (uint32_t)((tid >> 4) * 128 + (((tid & 7) ^ ((tid >> 4) & 7)) << 4) + ((tid & 8) ? KGO : 0u));
  const uint32_t xd0 = sxb + xdst0;
  int xoff[NSEG];
  unsigned okm = 0u;
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 8 * k;
    const int row = rows_s[r];
    if (row >= 0) okm |= 1u << k;
    xoff[k] = (row >= 0 ? row * 4096 + (tid & 15) * 8 : 0) + c0 * CXB_KC;
  }
  constexpr int XLIM = PM == 3 ? 64 : (PM == 1 ? 16 : 32);
  const bool xload = !POST || tid < XLIM || tid >= 112;
  auto load_x = [&](uint32_t so, bool first) {
    const uint32_t xdst = xd0 + so;
    if (xload) {
#pragma unroll
      for (int k = 0; k < NSEG; ++k) {
        const bool ok = ((okm >> k) & 1u) != 0u;
        if (ok || first) cxT16_t16b_cp16(xdst + k * 8 * 128, act + xoff[k], ok ? 16 : 0);
      }
    }
#pragma unroll
    for (int k = 0; k < NSEG; ++k) xoff[k] += CXB_KC;
  };
  const uint8_t* wnext = tb + (size_t)(c0 + S - 1) * CXB_WCHUNK + h * 8192 + tid * 16;
  const int soff = CXB_CODEB - h * 7168;
  const uint32_t wd0 = sb + tid * 16;
  auto issue_w = [&](const uint8_t* p, uint32_t so) {
    const uint32_t d = wd0 + so;
#pragma unroll
    for (int i = 0; i < 4; ++i) cxT16_t16b_cp16(d + i * 2048, p + i * 2048, 16);
    if (tid < 64) cxT16_t16b_cp16(d + 8192, p + soff, 16);
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    load_x((uint32_t)s * SS, true);
    cxT16_t16b_commit();
  }

  uint32_t pof[4] = {0u, 0u, 0u, 0u};
  if constexpr (PM == 1) {
    const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int ks = 2 * p + hi;
      const int kg = ks >> 2, j = ks & 3, R = (n == ks) ? 0 : 7;
      pof[p] = sxb + (uint32_t)kg * KGO + (uint32_t)(R * 128 + ((((j << 1) | kh) ^ R) << 4));
    }
  } else if constexpr (PM == 2) {
    const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg)
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const int j = 2 * pp + hi;
        const int R = ((n >> 1) == j) ? (n & 1) : 7;
        pof[kg * 2 + pp] = sxb + (uint32_t)kg * KGO + (uint32_t)(R * 128 + ((((j << 1) | kh) ^ R) << 4));
      }
  } else if constexpr (PM == 3) {
    const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int kg = p >> 1, jp = p & 1;
      const int j = 2 * jp + hi;
      const int R = ((n >> 2) == hi) ? (n & 3) : 7;
      pof[p] = sxb + (uint32_t)kg * KGO + (uint32_t)(R * 128 + ((((j << 1) | kh) ^ R) << 4));
    }
  } else if constexpr (NT == 1) {
    const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
#pragma unroll
    for (int kg = 0; kg < 2; ++kg)
#pragma unroll
      for (int p = 0; p < 2; ++p) pof[kg * 2 + p] = ((sxb + xlane1) ^ (uint32_t)(p << 6)) + (uint32_t)kg * KGO;
  }
  const uint32_t psel = 0x4440u | (uint32_t)t;
  const uint32_t pq0 = 0x4440u | (uint32_t)(t >> 1);
  const uint32_t pq1 = pq0 + 2u;

  uint32_t so = 0u, lo = SLAST;
  for (int c = 0; c < NC; ++c) {
    cxT16_t16b_wait<S - 2>();
    if constexpr (POST) {
      if (!g2 && tid < XLIM) {
        const uint32_t pa = xd0 + so;
        uint4 v;
        cxT16_t16b_lds4(pa, v);
        v.x = cxT16_t16b_bmul2(v.x, 0x4F804F80u); v.y = cxT16_t16b_bmul2(v.y, 0x4F804F80u);
        v.z = cxT16_t16b_bmul2(v.z, 0x4F804F80u); v.w = cxT16_t16b_bmul2(v.w, 0x4F804F80u);
        cxT16_t16b_sts4(pa, v);
      }
    }
    __syncthreads();
    if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    {
      if (c + S - 1 < NC) { issue_w(wnext, lo); wnext += CXB_WCHUNK; load_x(lo, c == 0); }
      cxT16_t16b_commit();
    }
    const uint32_t cso = cthr + so;
    uint4 q[MT];
    if constexpr (PM == 1) {
      unsigned short h0[MT], h8[MT];
      const uint32_t h1a = h1thr + so;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        h0[mt] = cxT16_t16b_lds16(h1a + (uint32_t)(mt * 128));
        h8[mt] = cxT16_t16b_lds16(h1a + (uint32_t)(mt * 128 + 8));
      }
      float d[MT][4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int kg = p >> 1;
        if ((p & 1) == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(cso + (uint32_t)((mt * 2 + kg) * 512), q[mt]);
        }
        uint32_t bb[4];
        cxT16_t16b_ldsm_x4(pof[p] + so, bb[0], bb[1], bb[2], bb[3]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = (p & 1) * 2 + i;
          uint32_t a[MT][4];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT16_t16b_dqr(cxT16_t16b_u4c(q[mt], j), a[mt]);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (p == 0 && i == 0) cxT16_t16b_mma0(d[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
            else cxT16_t16b_mma16816(d[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float fa0, fa1, fb0, fb1;
        cxT16_t16b_e4m3x2_f32(h0[mt], fa0, fa1);
        cxT16_t16b_e4m3x2_f32(h8[mt], fb0, fb1);
        acc[mt][0][0] = fmaf(d[mt][1], fa1, fmaf(d[mt][0], fa0, acc[mt][0][0]));
        acc[mt][0][2] = fmaf(d[mt][3], fb1, fmaf(d[mt][2], fb0, acc[mt][0][2]));
      }
    } else if constexpr (PM == 2) {
      uint4 sc[MT];
      const uint32_t s2a = s2thr + so;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(s2a + (uint32_t)(mt * 128), sc[mt]);
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
        float fa[MT], fb[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          cxT16_t16b_lds4(cso + (uint32_t)((mt * 2 + kg) * 512), q[mt]);
          const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
          const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
          fa[mt] = __uint_as_float(cxT16_t16b_prmt(wsg, 0u, psel) * m20 + 0x60000000u);
          fb[mt] = __uint_as_float(cxT16_t16b_prmt(wsg8, 0u, psel) * m20 + 0x60000000u);
        }
        float d[MT][4];
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          uint32_t bb[4];
          cxT16_t16b_ldsm_x4(pof[kg * 2 + pp] + so, bb[0], bb[1], bb[2], bb[3]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = 2 * pp + i;
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT16_t16b_dqr(cxT16_t16b_u4c(q[mt], j), a[mt]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (j == 0) cxT16_t16b_mma0(d[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
              else cxT16_t16b_mma16816(d[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          acc[mt][0][0] = fmaf(d[mt][0], fa[mt], acc[mt][0][0]);
          acc[mt][0][1] = fmaf(d[mt][1], fa[mt], acc[mt][0][1]);
          acc[mt][0][2] = fmaf(d[mt][2], fb[mt], acc[mt][0][2]);
          acc[mt][0][3] = fmaf(d[mt][3], fb[mt], acc[mt][0][3]);
        }
      }
    } else if constexpr (PM == 3) {
      uint4 sc[MT];
      const uint32_t s2a = s2thr + so;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(s2a + (uint32_t)(mt * 128), sc[mt]);
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(cso + (uint32_t)((mt * 2 + kg) * 512), q[mt]);
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
          uint32_t bb[4];
          cxT16_t16b_ldsm_x4(pof[kg * 2 + jp] + so, bb[0], bb[1], bb[2], bb[3]);
          float d[MT][4];
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = 2 * jp + i;
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT16_t16b_dqr(cxT16_t16b_u4c(q[mt], j), a[mt]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (i == 0) cxT16_t16b_mma0(d[mt], a[mt], bb[0], bb[1]);
              else cxT16_t16b_mma16816(d[mt], a[mt], bb[2], bb[3]);
            }
          }
          const uint32_t pqs = jp ? pq1 : pq0;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
            const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
            const float fa = __uint_as_float(cxT16_t16b_prmt(wsg, 0u, pqs) * m20 + 0x60000000u);
            const float fb = __uint_as_float(cxT16_t16b_prmt(wsg8, 0u, pqs) * m20 + 0x60000000u);
            acc[mt][0][0] = fmaf(d[mt][0], fa, acc[mt][0][0]);
            acc[mt][0][1] = fmaf(d[mt][1], fa, acc[mt][0][1]);
            acc[mt][0][2] = fmaf(d[mt][2], fb, acc[mt][0][2]);
            acc[mt][0][3] = fmaf(d[mt][3], fb, acc[mt][0][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(cso + (uint32_t)(mt * 1024), q[mt]);
      {
        const uint32_t wa = cxT16_t16b_lds32(sct + so), wb = cxT16_t16b_lds32(sct + so + 8u);
        const uint4 pr = cxT16_t16b_scale_pair(wa, wb, m16);
        __syncwarp();  // every lane's kg0 code loads precede the overwrite of the slot
        cxT16_t16b_sts4(cso, pr);
        __syncwarp();  // converted pairs visible to the whole warp
      }
      const uint32_t pso = pthr + so;
      uint4 ps[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT16_t16b_lds4(pso + (uint32_t)(mt * 256), ps[mt]);
      if constexpr (WG) {
        uint32_t afr[2][2][MT][4];
        const uint32_t xst = sxb + so;
        const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp == 2) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              cxT16_t16b_lds4(cso + (uint32_t)(mt * 1024 + 512), q[mt]);
              cxT16_t16b_lds4(pso + (uint32_t)(mt * 256 + 16), ps[mt]);
            }
          }
          if (kp >= 2) cxT16_t16b_wg_wait1();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              cxT16_t16b_dq_sp(cxT16_t16b_u4c(q[mt], j), cxT16_t16b_u4c(ps[mt], j), afr[kp & 1][i][mt]);
          }
          cxT16_t16b_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc = (uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo + (uint32_t)((kg * ROWS * 128 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT16_t16b_wg_mma16(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT16_t16b_wg_commit();
        }
        cxT16_t16b_wg_wait0();
      } else {
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
          if (kg == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              cxT16_t16b_lds4(cso + (uint32_t)(mt * 1024 + 512), q[mt]);
              cxT16_t16b_lds4(pso + (uint32_t)(mt * 256 + 16), ps[mt]);
            }
          }
          uint32_t bp[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if ((j & 1) == 0) cxT16_t16b_ldsm_x4(pof[kg * 2 + (j >> 1)] + so, bp[0], bp[1], bp[2], bp[3]);
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT16_t16b_dq_sp(cxT16_t16b_u4c(q[mt], j), cxT16_t16b_u4c(ps[mt], j), a[mt]);
            const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT16_t16b_mma16816(acc[mt][0], a[mt], b0, b1);
          }
        }
      }
    }
    lo = so;
    so = (so == SLAST) ? 0u : so + SS;
  }
  cxT16_t16b_wait<0>();
  __syncthreads();
  if constexpr (PM == 1 || PM == 2) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (PM == 2 || (i & 1) == 0) {
          float v = acc[mt][0][i];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          acc[mt][0][i] = v;
        }
      }
  } else if constexpr (PM == 3) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][0][i] += __shfl_xor_sync(0xffffffffu, acc[mt][0][i], 2);
  }
  int claimed = 0;
  if (tid == 0) claimed = cxT16_t16b_claim(qctr);
  const float gse = (PM == 1) ? gsc * __int_as_float(0x63800000) : gsc;
  const int od = g & 1;

  if (!g2) {
    const float osc = (m <= 4) ? 4294967296.0f : 1.0f;
    if constexpr (PM == 1) {
      // every lane of a quad holds the reduced sums: lane t -> row half hh = t & 1; lanes g / g^1 pair rows.
      const int hh = t & 1;
      const float ga = hh ? acc[0][0][2] : acc[0][0][0];
      const float ua = hh ? acc[1][0][2] : acc[1][0][0];
      const float gt = __bfloat162float(__float2bfloat16(ga * gse));
      const float up = __bfloat162float(__float2bfloat16(ua * gse));
      const float v = (cxT16_t16b_silu(gt) * up) * osc;
      const float recv = __shfl_xor_sync(0xffffffffu, v, 4);
      if (t < 2 && od == 0)
        *reinterpret_cast<__nv_bfloat162*>(inter + (size_t)ob * 4096 + tile * 128 + W * 16 + g + 8 * hh) =
            __floats2bfloat162_rn(v, recv);
    } else if constexpr (PM == 2) {
      const int hh = t >> 1, cc = t & 1;
      const float ga = cxT16_t16b_f4c(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], t);
      const float ua = cxT16_t16b_f4c(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], t);
      const float gt = __bfloat162float(__float2bfloat16(ga * gse));
      const float up = __bfloat162float(__float2bfloat16(ua * gse));
      const float v = (cxT16_t16b_silu(gt) * up) * osc;
      const float recv = __shfl_xor_sync(0xffffffffu, v, 4);
      if (od == 0 && cc < m)
        *reinterpret_cast<__nv_bfloat162*>(inter + (size_t)(ob + cc) * 4096 + tile * 128 + W * 16 + g + 8 * hh) =
            __floats2bfloat162_rn(v, recv);
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float gt = __bfloat162float(__float2bfloat16(acc[0][nt][i] * gse));
          const float up = __bfloat162float(__float2bfloat16(acc[1][nt][i] * gse));
          v[i] = (cxT16_t16b_silu(gt) * up) * osc;
        }
        const int tok = nt * 8 + 2 * t + od;
        __nv_bfloat16* ib = inter + (size_t)(ob + (tok < m ? tok : 0)) * 4096 + tile * 128 + W * 16 + (g & ~1);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float send = od ? v[2 * hh] : v[2 * hh + 1];
          const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
          const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, v[2 * hh + 1]) : __floats2bfloat162_rn(v[2 * hh], recv);
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(ib + 8 * hh) = pr;
        }
      }
    }
  } else {
    float pw[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        pw[mt][hh] = gse * (1.f + __uint_as_float(pwr[mt][hh] << 16));
    if constexpr (PM == 1 || PM == 2) {
      const int mt = t >> 1, hh = t & 1;
      const float w = mt ? (hh ? pw[1][1] : pw[1][0]) : (hh ? pw[0][1] : pw[0][0]);
      const float a0 = mt ? (hh ? acc[1][0][2] : acc[1][0][0]) : (hh ? acc[0][0][2] : acc[0][0][0]);
      const int roff = tile * 256 + W * 16 + (g & ~1) + mt * 128 + 8 * hh;
      const float z0 = a0 * w;
      if constexpr (PM == 1) {
        const float r0 = __shfl_xor_sync(0xffffffffu, z0, 4);
        if (od == 0) cxT16_t16b_red2(ybh + (size_t)rid_s[0] * 4096 + roff, z0, r0);
      } else {
        const float a1 = mt ? (hh ? acc[1][0][3] : acc[1][0][1]) : (hh ? acc[0][0][3] : acc[0][0][1]);
        const float z1 = a1 * w;
        const float send = od ? z0 : z1;
        const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
        if (od == 0) cxT16_t16b_red2(ybh + (size_t)rid_s[0] * 4096 + roff, z0, recv);
        else if (m > 1) cxT16_t16b_red2(ybh + (size_t)rid_s[1] * 4096 + roff, recv, z1);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int tok = nt * 8 + 2 * t + od;
        const int rt = tok < m ? rid_s[tok] : 0;
        __nv_bfloat16* yp = ybh + (size_t)rt * 4096 + tile * 256 + W * 16 + (g & ~1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float z0 = acc[mt][nt][hh * 2] * pw[mt][hh];
            const float z1 = acc[mt][nt][hh * 2 + 1] * pw[mt][hh];
            const float send = od ? z0 : z1;
            const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
            if (tok < m) {
              if (od) cxT16_t16b_red2(yp + mt * 128 + 8 * hh, recv, z1);
              else cxT16_t16b_red2(yp + mt * 128 + 8 * hh, z0, recv);
            }
          }
      }
    }
  }
  if (tid == 0) *s_unit = claimed;
}

__device__ __forceinline__ void cxT16_t16b_run_unit(const bool g2, const uint8_t* tb, int h, int c0, const __nv_bfloat16* act,
                                                 const int* rows_s, const int* rid_s, int m, int ob, float gsc, int tile,
                                                 uint8_t* smem, __nv_bfloat16* inter, __nv_bfloat16* ybh,
                                                 const __nv_bfloat16* __restrict__ pnw, int* qctr, int* s_unit,
                                                 uint32_t m16, uint32_t m20, int nc) {
  if (m == 1) cxT16_t16b_unit<1, 1>(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, qctr, s_unit, m16, m20, nc);
  else if (m <= 2) cxT16_t16b_unit<1, 2>(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, qctr, s_unit, m16, m20, nc);
  else if (m <= 4) cxT16_t16b_unit<1, 3>(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, qctr, s_unit, m16, m20, nc);
  else if (m <= 8) cxT16_t16b_unit<1, 0>(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, qctr, s_unit, m16, m20, nc);
  else cxT16_t16b_unit<2, 0>(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, qctr, s_unit, m16, m20, nc);
}

// Token worker over the BF16 y workspace: thread tid owns columns tid*8 + j*1024 (j < 4). Coherent 16-B loads
// after the per-route acquire, FP32 sum of squares / coef / combine, then re-zero (16-B stores) for the next call.
__device__ __forceinline__ void cxT16_t16b_worker(int t, __nv_bfloat16* ybh, const float* tw, const int* ids, int id_start,
                                               __nv_bfloat16* out, int* rtcnt, int* sbuf) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const unsigned full = 0xffffffffu;
  float* s_red = reinterpret_cast<float*>(sbuf);
  int* s_rdy = sbuf + 8;
  int el = -1;
  float wl = 0.f;
  if (lane < 8) {
    el = ids[t * 8 + lane] - id_start;
    wl = tw[t * 8 + lane];
  }
  const bool lvl = lane < 8 && el >= 0 && el < 32;
  if (!lvl) wl = 0.f;
  const unsigned live = __ballot_sync(full, lvl);
  int* rc = rtcnt + t * 8;
  __nv_bfloat16* yb = ybh + (size_t)t * 8 * 4096 + tid * 8;
  float acc[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  unsigned pend = live;
  while (pend) {
    if (tid == 0 && (pend & (pend - 1u)) == 0u) {
      const int sl = __ffs(pend) - 1;
      while (cxT16_t16b_ld_acquire(rc + sl) < CXB_RTGT) __nanosleep(32);
      *s_rdy = (int)pend;
    } else if (tid == 0) {
      unsigned rdy = 0u;
      while (true) {
        int c[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) c[s] = ((pend >> s) & 1u) ? cxT16_t16b_ld_relaxed(rc + s) : 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) rdy |= (((pend >> s) & 1u) && c[s] >= CXB_RTGT) ? (1u << s) : 0u;
        if (rdy) break;
        __nanosleep(32);
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");  // acquire pattern for the relaxed reads above
      *s_rdy = (int)rdy;
    }
    __syncthreads();
    unsigned rdy = (unsigned)*s_rdy;
    pend &= ~rdy;
    while (rdy) {
      const int sa = __ffs(rdy) - 1;
      rdy &= rdy - 1u;
      if (rdy) {
        const int sb = __ffs(rdy) - 1;
        rdy &= rdy - 1u;
        __nv_bfloat16* ya = yb + sa * 4096;
        __nv_bfloat16* ybb = yb + sb * 4096;
        uint4 ra[4], rb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ra[j] = __ldcg(reinterpret_cast<const uint4*>(ya + j * 1024));
#pragma unroll
        for (int j = 0; j < 4; ++j) rb[j] = __ldcg(reinterpret_cast<const uint4*>(ybb + j * 1024));
        const float wa = __shfl_sync(full, wl, sa);
        const float wb = __shfl_sync(full, wl, sb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          __stcg(reinterpret_cast<uint4*>(ya + j * 1024), z4);
          __stcg(reinterpret_cast<uint4*>(ybb + j * 1024), z4);
        }
        float va[4][8], vb[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { cxT16_t16b_unpack8(ra[j], va[j]); cxT16_t16b_unpack8(rb[j], vb[j]); }
        float qa = 0.f, qb = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) { qa += va[j][i] * va[j][i]; qb += vb[j][i] * vb[j][i]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          qa += __shfl_xor_sync(full, qa, o);
          qb += __shfl_xor_sync(full, qb, o);
        }
        if (lane == 0) { s_red[warp] = qa; s_red[4 + warp] = qb; }
        __syncthreads();
        const float ca = wa * rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.f / 4096.f) + 1e-8f);
        const float cb = wb * rsqrtf((s_red[4] + s_red[5] + s_red[6] + s_red[7]) * (1.f / 4096.f) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[j][i] += ca * va[j][i];
            acc[j][i] += cb * vb[j][i];
          }
        __syncthreads();
      } else {
        __nv_bfloat16* ya = yb + sa * 4096;
        uint4 ra[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) ra[j] = __ldcg(reinterpret_cast<const uint4*>(ya + j * 1024));
        const float wa = __shfl_sync(full, wl, sa);
#pragma unroll
        for (int j = 0; j < 4; ++j) __stcg(reinterpret_cast<uint4*>(ya + j * 1024), z4);
        float va[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) cxT16_t16b_unpack8(ra[j], va[j]);
        float qa = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) qa += va[j][i] * va[j][i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qa += __shfl_xor_sync(full, qa, o);
        if (lane == 0) s_red[warp] = qa;
        __syncthreads();
        const float ca = wa * rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.f / 4096.f) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[j][i] += ca * va[j][i];
        __syncthreads();
      }
    }
  }
  if (tid < 8 && ((live >> tid) & 1u)) rc[tid] = 0;
  __nv_bfloat16* op = out + (size_t)t * 4096 + tid * 8;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[j][0], acc[j][1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[j][2], acc[j][3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[j][4], acc[j][5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[j][6], acc[j][7]);
    uint4 o;
    o.x = *reinterpret_cast<uint32_t*>(&b0);
    o.y = *reinterpret_cast<uint32_t*>(&b1);
    o.z = *reinterpret_cast<uint32_t*>(&b2);
    o.w = *reinterpret_cast<uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(op + j * 1024) = o;
  }
}

__global__ void __launch_bounds__(CXB_NTH, 4)
cxT16_t16b_fused(const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
              const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
              const __nv_bfloat16* __restrict__ pnw,
              const __nv_bfloat16* x, const int* ids, int npairs, int id_start, int w_start,
              __nv_bfloat16* inter, __nv_bfloat16* ybh, int* meta, int* g1cnt, int* rtcnt,
              const float* tw, __nv_bfloat16* out,
              uint32_t m16, uint32_t m20) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint8_t s_list[32][CXB_TOKMAX];
  __shared__ int s_ie[32], s_im[32], s_io[32];
  __shared__ unsigned s_wm[4];
  __shared__ int s_unit;
  __shared__ int s_wc[4][32];
  __shared__ float s_gs[64];
  __shared__ int rows_s[CXB_TOKMAX], rid_s[CXB_TOKMAX];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const unsigned full = 0xffffffffu;
  const unsigned ltm = (1u << lane) - 1u;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (sw + 1023u) & ~1023u;
  const bool late = blockIdx.x >= 3 * (gridDim.x >> 2);
  const int p0 = warp * 32 + lane;
  int graw = 0;
  if (p0 < npairs) graw = ids[p0];
  float gsv = 0.f;
  if (tid < 64) gsv = tid < 32 ? gs13[w_start + tid] : gs2[w_start + tid - 32];
  if (tid < 8) {
    const int nl = (npairs >> 3) * 64;
    const int li = (int)blockIdx.x + tid * (int)gridDim.x;
    if (li < nl) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + (size_t)li * 128));
  } else if (tid < 12 && blockIdx.x == gridDim.x - 1) {
    const int li = tid - 8;
    if (li * 128 < npairs * 4) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(tw) + (size_t)li * 128));
  }
  if (tid == 32 && !late) s_unit = cxT16_t16b_claim(meta + 1);
  cxT16_t16b_pdl_wait();  // no-op (plain launch)
  int ev;
  unsigned bits = 0u;
  {
    int e = (p0 < npairs) ? graw - id_start : -1;
    if (e < 0 || e >= 32) e = -1;
    ev = e;
    if (e >= 0) bits |= 1u << e;
  }
  {
    const unsigned wm = __reduce_or_sync(full, bits);
    if (lane == 0) s_wm[warp] = wm;
  }
  s_wc[warp][lane] = 0;
  __syncwarp();
  int my_r;
  {
    const unsigned mm = __match_any_sync(full, ev);
    my_r = __popc(mm & ltm);
    if (ev >= 0 && my_r == 0) s_wc[warp][ev] = __popc(mm);
  }
  if (tid < 64) s_gs[tid] = gsv;
  __syncthreads();
  const unsigned emask = s_wm[0] | s_wm[1] | s_wm[2] | s_wm[3];
  const int ni = __popc(emask);
  const int n1 = ni * 64;
  int run = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b) run += s_wc[b][lane];
  int rank;
  {
    const int key = (run << 5) | (31 - lane);
    unsigned eq = full, gt = 0u;
#pragma unroll
    for (int bit = 10; bit >= 0; --bit) {
      const bool mb = (key >> bit) & 1;
      const unsigned bb = __ballot_sync(full, mb);
      if (mb) eq &= bb;
      else { gt |= eq & bb; eq &= ~bb; }
    }
    rank = __popc(gt);
  }
  bool pre = false;
  if (!late) {
    const int u0 = s_unit;
    if (u0 < n1) {
      const int it0 = u0 >> 6, ht0 = u0 & 63;
      const unsigned own = __ballot_sync(full, run > 0 && rank == it0);
      const int src = __ffs(own) - 1;
      const int m0 = __shfl_sync(full, run, src);
      const int eg0 = w_start + src;
      const uint32_t ss0 = cxT16_t16b_ss(m0);
      const uint8_t* tb0 = w13 + ((size_t)eg0 * 32 + (ht0 >> 1)) * CXB_NCHUNK * CXB_WCHUNK;
#pragma unroll
      for (int st = 0; st < CXB_S - 1; ++st) cxT16_t16b_load_w(sbase, ss0, tb0, ht0 & 1, st, st, tid);
      pre = true;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int rr = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) { const int c = s_wc[b][tid]; s_wc[b][tid] = rr; rr += c; }
    int inc = rr;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(full, inc, o);
      if (tid >= o) inc += v;
    }
    if (rr > 0) {
      s_ie[rank] = tid; s_im[rank] = min(rr, CXB_TOKMAX); s_io[rank] = inc - rr;
    }
  }
  __syncthreads();
  if (ev >= 0) {
    const int pos = s_wc[warp][ev] + my_r;
    if (pos < CXB_TOKMAX) s_list[ev][pos] = (uint8_t)(warp * 32 + lane);
  }
  __syncthreads();
  if (late) {
    if (tid == 0) {
      if (ni <= CXB_KSN) {
        int head;
        while (true) {
          asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(head) : "l"(meta + 1) : "memory");
          if (head >= ni * 64 || head == 0) break;
          __nanosleep(32);
        }
      }
      s_unit = cxT16_t16b_claim(meta + 1);
    }
    __syncthreads();
  }
  const int iB = ni - min(CXB_NL8, ni);
  const int iA = ni <= CXB_KSN ? 0 : iB - min(CXB_NL4, iB);
  const int nA = iA * 64, nB = nA + (iB - iA) * 128;
  const int nu = n1 + nB + (ni - iB) * 256;
  int rel_slot = -1;
  int pend_rt = 0, pend_amt = 0;
  while (true) {
    if (pend_amt) {
      __threadfence();
      cxT16_t16b_red_addn(rtcnt + pend_rt, pend_amt);
      pend_amt = 0;
    }
    const int u = s_unit;
    if (u >= nu) break;
    const bool g2 = u >= n1;
    int item, ht, kq, ncs = CXB_NCHUNK;
    if (g2) {
      const int uu = u - n1;
      int rem;
      if (uu < nA) { item = uu >> 6; rem = uu & 63; ncs = 16; }
      else if (uu < nB) { const int v = uu - nA; item = iA + (v >> 7); rem = v & 127; ncs = 8; }
      else { const int v = uu - nB; item = iB + (v >> 8); rem = v & 255; ncs = 4; }
      kq = rem >> 5;
      ht = rem & 31;
    } else {
      item = u >> 6;
      ht = u & 63;
      kq = 0;
    }
    const int tile = ht >> 1, h = ht & 1;
    const int e = s_ie[item], m = s_im[item], ob = s_io[item];
    const int eg = w_start + e;
    const uint8_t* tb = g2 ? w2 + ((size_t)eg * 16 + tile) * CXB_NCHUNK * CXB_WCHUNK
                           : w13 + ((size_t)eg * 32 + tile) * CXB_NCHUNK * CXB_WCHUNK;
    const int c0 = g2 ? kq * ncs : 0;
    if (!pre && (warp == 1 || warp == 2)) {
      const uint32_t ssu = cxT16_t16b_ss(m);
      const int pt = tid - 32;
#pragma unroll
      for (int st = 0; st < CXB_S - 1; ++st) cxT16_t16b_load_w64(sbase, ssu, tb, h, c0 + st, st, pt);
    }
    pre = false;
    if (tid == 0 && rel_slot >= 0) {
      __threadfence();
      cxT16_t16b_red_add(g1cnt + rel_slot);
      rel_slot = -1;
    }
    const float gsc = s_gs[g2 ? 32 + e : e];
    if (tid < CXB_TOKMAX) {
      const int r = tid < m ? (int)s_list[e][tid] : -1;
      rid_s[tid] = r;
      rows_s[tid] = tid < m ? (g2 ? (ob + tid) : (r >> 3)) : -1;
    }
    if (g2) {
      if (tid < CXB_NGRP) {
        const int glo = c0 >> 2, ghi = (c0 + ncs) >> 2;
        if (tid >= glo && tid < ghi) {
          const int* cp = g1cnt + item * CXB_NGRP + tid;
          while (cxT16_t16b_ld_acquire(cp) < CXB_GTGT) __nanosleep(32);
        }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    const __nv_bfloat16* act = g2 ? (const __nv_bfloat16*)inter : x;
    cxT16_t16b_run_unit(g2, tb, h, c0, act, rows_s, rid_s, m, ob, gsc, tile, smem, inter, ybh, pnw, meta + 1, &s_unit,
                     m16, m20, ncs);
    if (g2) {
      const int pi = tid - 96;
      if (pi >= 0 && pi < m) { pend_rt = rid_s[pi]; pend_amt = ncs; }
    } else {
      __syncthreads();
      if (tid == 0) rel_slot = item * CXB_NGRP + (ht >> 3);
    }
    __syncthreads();
  }
  if (tid == 0 && rel_slot >= 0) {
    __threadfence();
    cxT16_t16b_red_add(g1cnt + rel_slot);
    rel_slot = -1;
  }
  int xo = 0;
  {
    const int wt = s_unit - nu;
    if (wt < (npairs >> 3)) {
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        xo = cxT16_t16b_atom_addn(meta + 2, 1);
      }
      cxT16_t16b_worker(wt, ybh, tw, ids, id_start, out, rtcnt, &s_wc[2][0]);
    } else if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      xo = cxT16_t16b_atom_addn(meta + 2, 1);
    }
  }
  if (tid == 0 && xo == (int)gridDim.x - 1) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    meta[1] = 0;
#pragma unroll 4
    for (int i = 0; i < 64; ++i) reinterpret_cast<int4*>(g1cnt)[i] = make_int4(0, 0, 0, 0);
    meta[2] = 0;
  }
  cxT16_t16b_wait<0>();
}

static bool cxT16_t16b_attr = false;
static int cxT16_t16b_sms = 132;

void cxT16_t16b_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor ybh,
                 torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor rtcnt, torch::Tensor out,
                 int64_t id_start, int64_t w_start) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int T = x.size(0);
  const int npairs = T * 8;
  TORCH_CHECK(T >= 1 && T <= 16, "cxT16_t16b path supports T <= 16");
  TORCH_CHECK(g1cnt.numel() >= 256, "cxT16_t16b needs 256 group counters");
  TORCH_CHECK(rtcnt.numel() >= 128, "cxT16_t16b needs 128 route counters");
  TORCH_CHECK(ybh.numel() >= (int64_t)npairs * 4096, "cxT16_t16b y workspace too small");
  TORCH_CHECK(ybh.element_size() == 2, "cxT16_t16b y workspace must be a 16-bit view");
  TORCH_CHECK(gs13.numel() >= w_start + 32 && gs2.numel() >= w_start + 32, "cxT16_t16b global scales");
  if (!cxT16_t16b_attr) {
    cudaFuncSetAttribute(cxT16_t16b_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, CXB_SMEM);
    cudaFuncSetAttribute(cxT16_t16b_fused, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cxT16_t16b_sms, cudaDevAttrMultiProcessorCount, dev);
    cxT16_t16b_attr = true;
  }
  TORCH_CHECK(cxT16_t16b_sms * 4 - 8 >= T, "fold: every token needs an overshoot ticket");
  cxT16_t16b_fused<<<cxT16_t16b_sms * 4 - 8, CXB_NTH, CXB_SMEM, stream>>>(
      (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr(), (const uint8_t*)w2.data_ptr(),
      (const float*)gs2.data_ptr(), (const __nv_bfloat16*)pnw.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      (const int*)ids.data_ptr(), npairs, (int)id_start, (int)w_start, (__nv_bfloat16*)inter.data_ptr(),
      (__nv_bfloat16*)ybh.data_ptr(), (int*)meta.data_ptr(), (int*)g1cnt.data_ptr(), (int*)rtcnt.data_ptr(),
      (const float*)tw.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
      16u, 1048576u);
}
"""

cxT16_t16b_CPP__T16 = r"""
#include <torch/extension.h>
void cxT16_t16b_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor ybh,
                 torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor rtcnt, torch::Tensor out,
                 int64_t id_start, int64_t w_start);
"""

cxT16_t16b_HOLD__T16 = [None]


def cxT16_t16b_ext__T16():
    if cxT16_t16b_HOLD__T16[0] is None:
        from torch.utils.cpp_extension import load_inline
        cxT16_t16b_HOLD__T16[0] = load_inline(
            name="cxT16_t16b_bf16y_red2_v1_h19b5899e", cpp_sources=cxT16_t16b_CPP__T16, cuda_sources=cxT16_t16b_CUDA__T16,
            functions=["cxT16_t16b_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False)
    return cxT16_t16b_HOLD__T16[0]


def cand_prepare_T16(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    t = cxT16_t16b_torch__T16
    cx = state.setdefault("cxT16", {})
    if not state.get("large_ok", False) or "large" not in state:
        cx["t16b"] = {"ok": False}
        return state
    dev = weights["w13"].device
    base = state.get("cxT16", {}).get("t16x")
    if base is not None and base.get("ok", False):
        # Reuse the current T16 section's zero-at-rest buffers (all-zero bytes at rest in both layouts).
        meta, g1cnt, rtcnt, ybuf, pnw = base["meta"], base["g1cnt"], base["rtcnt"], base["ybuf"], base["pnw"]
    else:
        meta = t.zeros(4, dtype=t.int32, device=dev)
        g1cnt = t.zeros(256, dtype=t.int32, device=dev)
        rtcnt = t.zeros(256, dtype=t.int32, device=dev)
        ybuf = t.zeros((128, 4096), dtype=t.float32, device=dev)
        pnw = weights["post_norm_w"].to(t.bfloat16).contiguous()
    cx["t16b"] = {
        "ok": True, "meta": meta, "g1cnt": g1cnt, "rtcnt": rtcnt,
        "ybh": ybuf.view(t.bfloat16),  # 16-bit view of the existing FP32 y workspace (no new allocation)
        "pnw": pnw, "ext": cxT16_t16b_ext__T16(),
    }
    t.cuda.synchronize()
    return state


def cand_run_T16(data, state):
    if "cxT16" not in state or not _cx_s1_ok(state["cxT16"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    t = cxT16_t16b_torch__T16
    C = state.get("cxT16", {}).get("t16b")
    cfg = data["config"]
    if C is None or not C.get("ok", False) or "large" not in state:
        raise RuntimeError("cxT16_t16b path requires the MOE_LARGE packing (positive normal E4M3 block scales)")
    start, count = int(cfg["local_start"]), int(cfg["local_count"])
    if count != 32:
        raise ValueError("cxT16_t16b path requires 32 local experts")
    L = state["large"]
    x = data["hidden_states"].contiguous()
    T = x.shape[0]
    if T > 16:
        raise ValueError("cxT16_t16b path requires T <= 16")
    dev = x.device
    n = T * 8
    ids = data["topk_ids"]
    if ids.dtype != t.int32:
        ids = ids.to(t.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"]
    if tw.dtype != t.float32:
        tw = tw.float()
    tw = tw.contiguous()
    inter = t.empty((n, 4096), dtype=t.bfloat16, device=dev)
    out = t.empty((T, 4096), dtype=t.bfloat16, device=dev)
    C["ext"].cxT16_t16b_run(x, ids, tw, L["w13"], L["gs13"], L["w2"], L["gs2"], C["pnw"],
                         inter, C["ybh"], C["meta"], C["g1cnt"], C["rtcnt"], out, start, start)
    return out

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 9 and r[1] == 16)]
_IID_ROUTES.insert(0, (9, 16, cand_prepare_T16, cand_run_T16, True))
# ==== IID T16 END ====


# ==== IID T256 BEGIN ====
# ==== CX T193-512 cxT256_u1: 8187 (t9p) + DCN wgmma pipelined across the 2 chunks of a stage + X-wait/drain overlap
#      + dual FP32 accumulator chains in the DCN NT1 mma.sync loop ====
import torch as cxT256_u1_torch__T256

cxT256_u1_HOLD__T256 = [None]


def cxT256_u1_wg_src__T256():
    parts = []
    for nt in range(2, 9):
        nacc = nt * 4
        dl = ",".join("%%%d" % i for i in range(nacc))
        al = ",".join("%%%d" % (nacc + i) for i in range(4))
        outs = ", ".join('"+f"(c[%d])' % i for i in range(nacc))
        parts.append(
            '  if constexpr (NT == %d) {\n'
            '    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0; }"\n'
            '      : %s : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");\n'
            '  }\n' % (nt, nt * 8, dl, al, nacc + 4, outs))
    return ("template <int NT> __device__ __forceinline__ void cxT256_u1_wg_mma(float* c, const uint32_t* a, uint64_t desc) {\n"
            + "".join(parts) + "}\n")


cxT256_u1_HEAD__T256 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define KC 128
#define NCHUNK 32
#define WCHUNK 18432
#define CODEB 16384
#define STAGES 3
#define TOKMAX 64
#define KSPLIT_Q 2
#define KS_MAX 1024
#define KS4_E 2
#define WGMIN 2
#define XSTAGE (TOKMAX * 256)
#define MAX_ITEMS 160
#define MAX_IT 96
#define MAXR 2560
#define RK 10
#define T1 32
#define T2 16
#define DC_WST (2 * WCHUNK)
#define DC_XOFF 73728
#define DC_SBOFF 90112
#define CX_PAIRMAX 6
#define CX_DCMAXM 32
#define CX_ROWOFF (DC_XOFF + 2 * 4 * 4096)
#define SMEM_BYTES (CX_ROWOFF + 2 * TOKMAX * 4)
#define G1GRP_OFF 160
#define G1CNT_N 800
#define CX_POLL_TID 32
#define CX_TBL_TID 64
#define CX_HE_DIV 12

static_assert(STAGES == 3, "carried stage index assumes a 3-stage ring");
static_assert(STAGES * WCHUNK + STAGES * XSTAGE + 1024 <= CX_ROWOFF, "3-stage ring below the row tables");
static_assert(DC_SBOFF >= DC_XOFF + 2 * 2048 && DC_SBOFF + 8 * 512 <= CX_ROWOFF, "pair scale buffer placement");
static_assert(T1 == 32 && T2 == 16, "unit decode uses shifts for the tile counts");
static_assert(G1GRP_OFF + 4 * MAX_ITEMS <= G1CNT_N, "group counters fit");
static_assert(CX_TBL_TID + TOKMAX <= 256 && CX_POLL_TID < CX_TBL_TID && CX_POLL_TID >= 32, "prologue roles disjoint");
static_assert(8 * 256 * 8 <= TOKMAX * 256 * 2, "BF16 fragment-ordered piece fits in half an FP32 piece");
static_assert(MAXR < 4096, "12-bit count radix in the in-CTA routing path");

__device__ __forceinline__ int cxT256_u1_snext(int s) { return s == STAGES - 1 ? 0 : s + 1; }
__device__ __forceinline__ int cxT256_u1_sprev(int s) { return s == 0 ? STAGES - 1 : s - 1; }

__device__ __forceinline__ void cxT256_u1_cp_async16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cxT256_u1_cp16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cxT256_u1_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cxT256_u1_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cxT256_u1_mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void cxT256_u1_mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cxT256_u1_bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cxT256_u1_mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void cxT256_u1_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// d_i = 1 + exp(min(-g_i, 20)) in [1, 4.86e8]: pair products <= 2.4e17, product of all 4 <= 5.6e34 (finite), its
// IEEE reciprocal normal; result error <= a few ulp (fast exp + one rounding of the reciprocal).
__device__ __forceinline__ void cxT256_u1_silu4(const float* ga, const float* ua, float gsc, float* v) {
  float gt[4], up[4], d[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gt[i] = ga[i] * gsc;
    up[i] = ua[i] * gsc;
    d[i] = 1.0f + __expf(fminf(-gt[i], 20.0f));
  }
  const float p02 = d[0] * d[2], p13 = d[1] * d[3];
  const float rq = __frcp_rn(p02 * p13);
  const float r02 = p13 * rq, r13 = p02 * rq;
  v[0] = gt[0] * (d[2] * r02) * up[0];
  v[2] = gt[2] * (d[0] * r02) * up[2];
  v[1] = gt[1] * (d[3] * r13) * up[1];
  v[3] = gt[3] * (d[1] * r13) * up[3];
}
__device__ __forceinline__ float cxT256_u1_tanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void cxT256_u1_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ int cxT256_u1_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cxT256_u1_red2(__nv_bfloat16* p, __nv_bfloat162 v) {
  const uint32_t u = *reinterpret_cast<uint32_t*>(&v);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(p), "r"(u) : "memory");
}
__device__ __forceinline__ uint32_t cxT256_u1_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void cxT256_u1_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t cxT256_u1_lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short cxT256_u1_lds16(uint32_t addr) {
  unsigned short v;
  asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void cxT256_u1_e4m3x2_f32(unsigned short s, float& f0, float& f1) {
  asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }"
      : "=f"(f0), "=f"(f1) : "h"(s));
}
__device__ __forceinline__ void cxT256_u1_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t cxT256_u1_bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT256_u1_bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT256_u1_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void cxT256_u1_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxT256_u1_mma0(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
__device__ __forceinline__ void cxT256_u1_ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void cxT256_u1_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cxT256_u1_dq_sp(uint32_t q, uint32_t sp, uint32_t* a, uint32_t m16, uint32_t m64) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = (q & 0x10381038u) * 8u;
  const uint32_t r2 = s5u & 0x81C081C0u;
  const uint32_t r3 = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
  a[0] = cxT256_u1_bmul2_lo(r0, sp); a[1] = cxT256_u1_bmul2_hi(r1, sp);
  a[2] = cxT256_u1_bmul2_lo(r2, sp); a[3] = cxT256_u1_bmul2_hi(r3, sp);
}
__device__ __forceinline__ void cxT256_u1_dqr(uint32_t q, uint32_t* a, uint32_t m16, uint32_t m64) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  a[0] = q & 0x81C081C0u;
  a[1] = (q & 0x10381038u) * 8u;
  a[2] = s5u & 0x81C081C0u;
  a[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
}
__device__ __forceinline__ uint4 cxT256_u1_scale_pair(uint32_t wa, uint32_t wb, uint32_t m16) {
  uint4 pr;
  pr.x = cxT256_u1_prmt(wa, wb, 0xC480u) * m16 + 0x70007000u;
  pr.y = cxT256_u1_prmt(wa, wb, 0xD591u) * m16 + 0x70007000u;
  pr.z = cxT256_u1_prmt(wa, wb, 0xE6A2u) * m16 + 0x70007000u;
  pr.w = cxT256_u1_prmt(wa, wb, 0xF7B3u) * m16 + 0x70007000u;
  return pr;
}
__device__ __forceinline__ void cxT256_u1_scale_conv(const uint8_t* wst, uint4* sbuf, int warp, int lane, uint32_t m16) {
  const uint32_t* src = reinterpret_cast<const uint32_t*>(
      wst + CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
  const uint32_t wa = src[0], wb = src[2];
  sbuf[lane] = cxT256_u1_scale_pair(wa, wb, m16);
}
__device__ __forceinline__ uint32_t cxT256_u1_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ uint32_t cxT256_u1_pk2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 cxT256_u1_up2(uint32_t u) {
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u));
}
__device__ __forceinline__ int cxT256_u1_alt(int p, int n) { return (p & 1) ? (n - 1 - (p >> 1)) : (p >> 1); }
__device__ __forceinline__ int cxT256_u1_alt_tail(int p, int n, int w) {
  const int p0 = n > w ? n - w : 0;
  if (p < p0) return (p & 1) ? (n - 1 - (p >> 1)) : (p >> 1);
  return ((p0 + 1) >> 1) + (p - p0);
}
__device__ __forceinline__ int cxT256_u1_per(int c, int nch) { return nch > 0 ? ((((c + nch - 1) / nch) + 7) & ~7) : 0; }
__device__ __forceinline__ bool cxT256_u1_dc_sel(int k4, int m) { return k4 || m <= CX_DCMAXM; }
__device__ __forceinline__ int cxT256_u1_hs2(int gridf, int np) {
  return max(0, min(min((KSPLIT_Q * gridf) / 16, gridf >> 1), np));
}
__device__ __forceinline__ void cxT256_u1_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT256_u1_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT256_u1_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void cxT256_u1_wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

"""

cxT256_u1_BODY__T256 = r"""
__global__ void __launch_bounds__(1024) cxT256_u1_route_kernel(const int* ids, int n, int id_start, int gridf,
                                int* __restrict__ routes, int4* __restrict__ items,
                                int* __restrict__ meta, int* __restrict__ g1cnt, int* __restrict__ kscnt) {
  __shared__ int scnt[32], spos[32];
  const int tid = threadIdx.x, lane = tid & 31;
  const unsigned full = 0xffffffffu;
  const unsigned ltmask = (1u << lane) - 1u;
  int ev[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = tid + k * 1024;
    int e = r < n ? ids[r] - id_start : -1;
    if (e < 0 || e >= 32) e = -1;
    ev[k] = e;
  }
  cxT256_u1_pdl_trigger();
  if (tid < 32) scnt[tid] = 0;
  if (tid < G1CNT_N) g1cnt[tid] = 0;
  if (tid < KS_MAX) kscnt[tid] = 0;
  __syncthreads();
  unsigned mm[4];
  int rk[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    mm[k] = 0u; rk[k] = 0;
    if (k * 1024 < n) {
      mm[k] = __match_any_sync(full, ev[k]);
      rk[k] = __popc(mm[k] & ltmask);
      if (ev[k] >= 0 && rk[k] == 0) atomicAdd(&scnt[ev[k]], __popc(mm[k]));
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = scnt[tid];
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(full, inc, o);
      if (tid >= o) inc += v;
    }
    const int off = inc - c;
    spos[tid] = off;
    const int nch = (c + TOKMAX - 1) / TOKMAX;
    const int per = cxT256_u1_per(c, nch);
    int i0 = 0, total = 0;
    for (int j = 0; j < 32; ++j) {
      int cj = __shfl_sync(full, c, j);
      int nj = (cj + TOKMAX - 1) / TOKMAX;
      total += nj;
      if (cj > c || (cj == c && j < tid)) i0 += nj;
    }
    for (int k = 0; k < nch; ++k) {
      items[2 * (i0 + k)] = make_int4(tid, k * per, min(c - k * per, per), off + k * per);
      items[2 * (i0 + k) + 1] = make_int4(i0, nch, 0, 0);
    }
    const int nl = __popc(__ballot_sync(full, c > 0 && c <= 8));
    const int nh1 = (total - nl) * T1;
    const int n1 = nh1 + nl * (T1 / 2), n2 = total * T2;
    const int hs4 = min(min(min((KS4_E * gridf) / 8, nl * T2), n2), KS_MAX / 2);
    const int hs2 = cxT256_u1_hs2(gridf, n2 - hs4);
    const int he = min(hs4, gridf / CX_HE_DIV);
    if (tid == 31) {
      meta[0] = total;
      meta[2] = n1; meta[3] = n2; meta[4] = hs2; meta[5] = hs4;
      meta[6] = n1 + n2 - hs2 - hs4;
      meta[7] = n1 + n2 + hs2 + 3 * hs4 + 4 * he;
      meta[8] = nh1; meta[9] = total - nl;
      meta[10] = he;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k * 1024 < n) {
      int base = 0;
      if (ev[k] >= 0 && rk[k] == 0) base = atomicAdd(&spos[ev[k]], __popc(mm[k]));
      base = __shfl_sync(full, base, __ffs(mm[k]) - 1);
      if (ev[k] >= 0) routes[base + rk[k]] = tid + k * 1024;
    }
  }
  __syncthreads();
  __syncthreads();
}

template <int MODE, int NT, int KS>
__device__ __forceinline__ void cxT256_u1_gemm_unit(const uint8_t* __restrict__ wbase, const __nv_bfloat16* act,
                                          const int* rows_s, const int* rid_s, const int m, int out_base,
                                          float gsc, int tile, uint8_t* smem, __nv_bfloat16* out,
                                          int* qctr, int* s_next, int kbeg, float* part, int* kscnt, int* s_flag,
                                          uint32_t bar0, uint32_t& phases,
                                          const __nv_bfloat16* nw, float* __restrict__ ssp,
                                          uint32_t m16, uint32_t m64, uint32_t m20, const int* gwp, int wh, int nchr) {
  constexpr int NCH = KS == 4 ? NCHUNK / 4 : (KS ? NCHUNK / 2 : NCHUNK);
  static_assert(KS != 4 || (MODE == 1 && NT == 1), "K-split light pieces are G2 n8 units");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  uint8_t* smem_w = smem;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem_w);
  const uint32_t sx = ((uint32_t)__cvta_generic_to_shared(smem + STAGES * WCHUNK) + 1023u) & ~1023u;
  constexpr bool WG = NT >= WGMIN;
  constexpr bool SCB = NT <= 6;
  constexpr bool PF = WG && NT <= 4;
  constexpr bool PF2 = (NT == 1 || NT == 4 || NT == 5 || NT == 6);
  constexpr bool DCN = NT <= 4;
  constexpr bool WSB = WG && !DCN;
  constexpr int ROWS = NT * 8;
  constexpr int MT = 2;
  constexpr bool HW = (MODE == 1) && (NT <= 3);
  static_assert(!DCN || ROWS <= CX_DCMAXM, "double-chunk ring row limit");
  uint4* sbuf = reinterpret_cast<uint4*>(smem + (sx - sw) + ((warp >> 2) ? TOKMAX * 128 : 0) + 48 * 128 + (warp & 3) * 512);

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  float wv[2][2];
  if constexpr (HW) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < 2; ++h) wv[a][h] = gsc * __bfloat162float(__ldcg(nw + tile * 256 + a * 128 + warp * 16 + g + 8 * h));
  }

  auto load_w = [&](int c, int st) {
    if (tid == 0) {
      const uint32_t bar = bar0 + 8u * st;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      cxT256_u1_mbar_expect(bar, WCHUNK);
      cxT256_u1_bulk_g2s(sw + st * WCHUNK, wbase + (size_t)(kbeg + c) * WCHUNK, WCHUNK, bar);
    }
  };
  constexpr int NSEG = (ROWS + 15) / 16;
  const uint32_t xdst0 = (uint32_t)((tid >> 4) * 128 + (((tid & 7) ^ ((tid >> 4) & 7)) << 4) + ((tid & 8) ? TOKMAX * 128 : 0));
  int xsrc[NSEG];
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 16 * k;
    const int row = r < ROWS ? rows_s[r] : -2;
    xsrc[k] = row >= 0 ? row * 4096 + (tid & 15) * 8 : row;
  }
  const int xrow0 = rows_s[0];
  int xoff[NSEG];
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 16 * k;
    const int row = r < ROWS ? rows_s[r] : -2;
    xoff[k] = (row >= 0 ? row : xrow0) * 4096 + (tid & 15) * 8;
  }
  const __nv_bfloat16* xcur = act + kbeg * KC;
  const bool xlast = (tid >> 4) + 16 * (NSEG - 1) < ROWS;
  constexpr bool LT = NT <= 2;
  uint32_t xdl = sx + xdst0;
  const __nv_bfloat16* xgl = act + (xsrc[0] >= 0 ? xsrc[0] + kbeg * KC : 0);
  int xsl = xsrc[0] >= 0 ? KC : 0;
  int xby = xsrc[0] >= 0 ? 16 : 0;
  if constexpr (LT) asm volatile("" : "+r"(xdl), "+l"(xgl), "+r"(xsl), "+r"(xby));
  auto load_x = [&](int c, int st) {
    if constexpr (LT) {
      static_assert(NSEG == 1, "light units: one X segment");
      if (xsrc[0] >= -1) cxT256_u1_cp_async16(xdl + st * XSTAGE, xgl + c * xsl, xby);
    } else {
      const uint32_t xdst = sx + st * XSTAGE + xdst0;
#pragma unroll
      for (int k = 0; k < NSEG; ++k) {
        if ((ROWS % 16) == 0 || k + 1 < NSEG || xlast) cxT256_u1_cp16f(xdst + k * 16 * 128, xcur + xoff[k]);
      }
      xcur += KC;
    }
  };

  if constexpr (!DCN) {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load_x(s, s);
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) cxT256_u1_cp_commit();
  }

  const uint32_t xlane = (uint32_t)(((lane >> 4) * 8 + (lane & 7)) * 128 + ((((lane >> 3) & 1) ^ (lane & 7)) << 4));

  uint4 sc[MT], qa[MT], qb[MT], ps[MT];
  auto lds_codes = [&](uint4 (&qv)[MT], const uint8_t* wsrc, int kg) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      qv[mt] = *reinterpret_cast<const uint4*>(wsrc + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
  };
  auto lds_scales = [&](const uint8_t* wsrc) {
    if constexpr (SCB) {
      __syncwarp();
      cxT256_u1_scale_conv(wsrc, sbuf, warp, lane, m16);
      __syncwarp();
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        sc[mt] = *reinterpret_cast<const uint4*>(wsrc + CODEB + ((warp * MT + mt) * 8 + g) * 16);
    }
  };
  auto prep_scales = [&](int kg) {
    if constexpr (SCB) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[mt * 16 + g * 2 + kg];
    }
  };
  auto deq = [&](uint32_t (&a)[MT][4], const uint4 (&qv)[MT], int kg, int j) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint32_t qq = j == 0 ? qv[mt].x : j == 1 ? qv[mt].y : j == 2 ? qv[mt].z : qv[mt].w;
      uint32_t sp;
      if constexpr (SCB) {
        sp = cxT256_u1_u4c(ps[mt], j);
      } else {
        const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
        const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
        const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
        sp = cxT256_u1_prmt(wsg, wsg8, sel) * m16 + 0x70007000u;
      }
      cxT256_u1_dq_sp(qq, sp, a[mt], m16, m64);
    }
  };
  auto wg_chunk_plain = [&](uint32_t xst, const uint8_t* wst) {
    const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
    if constexpr (NT <= 6) {
      uint32_t afr[2][2][MT][4];
#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const int kg = kp >> 1;
        if ((kp & 1) == 0) { lds_codes(qa, wst, kg); prep_scales(kg); }
        if (kp >= 2) cxT256_u1_wg_wait1();
#pragma unroll
        for (int i = 0; i < 2; ++i) deq(afr[kp & 1][i], qa, kg, (kp & 1) * 2 + i);
        cxT256_u1_wg_fence();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = (kp & 1) * 2 + i;
          const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
        }
        cxT256_u1_wg_commit();
      }
      cxT256_u1_wg_wait0();
    } else {
      uint32_t afr[2][MT][4];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (j == 0) { lds_codes(qa, wst, kg); prep_scales(kg); }
        if (ks >= 2) cxT256_u1_wg_wait1();
        deq(afr[ks & 1], qa, kg, j);
        cxT256_u1_wg_fence();
        const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[ks & 1][mt], desc);
        cxT256_u1_wg_commit();
      }
      cxT256_u1_wg_wait0();
    }
  };
  auto mma_chunk = [&](uint32_t xst, const uint8_t* wst) {
    const uint32_t xbase = xst + xlane;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
      lds_codes(qa, wst, kg);
      prep_scales(kg);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ks = kg * 4 + j;
        uint32_t a[MT][4];
        deq(a, qa, kg, j);
        const uint32_t xa = (xbase ^ (uint32_t)((ks & 3) << 5)) + (ks >> 2) * TOKMAX * 128;
        uint32_t b0, b1;
        cxT256_u1_ldsm_x2(xa, b0, b1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT256_u1_mma16816(acc[mt][0], a[mt], b0, b1);
      }
    }
  };

  if constexpr (DCN) {
    const int ND = (KS == 4) ? (nchr >> 1) : (NCH / 2);
    constexpr int KQB = NT * 1024;
    constexpr int XSTD = NT * 4096;
    constexpr bool QR = NT >= 4;
    static_assert(KS == 4 || ((NCH / 2) % 4) == 0, "DC stage parity: even waits per stage for full units");
    static_assert(DC_XOFF + 2 * XSTD <= CX_ROWOFF, "DC X stages below the row tables");
    const uint32_t sxd = sw + DC_XOFF;
    const int xseg = tid & 31;
    const int xrw = tid >> 5;
    const uint32_t xdd0 = sxd + (uint32_t)((xseg >> 3) * KQB + xrw * 128 + (((xseg & 7) ^ (xrw & 7)) << 4));
    const __nv_bfloat16* xgd[NT];
    int xsd[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
      const int xr = rows_s[xrw + 8 * k];
      xgd[k] = act + (xr >= 0 ? (size_t)xr * 4096 + (size_t)kbeg * KC + (size_t)xseg * 8 : (size_t)0);
      xsd[k] = xr >= 0 ? 2 * KC : 0;
    }
    const uint8_t* wnd = wbase + (size_t)(kbeg + 2) * WCHUNK;
    auto load_wd = [&](uint32_t so, uint32_t bar) {
      if (tid == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cxT256_u1_mbar_expect(bar, DC_WST);
        cxT256_u1_bulk_g2s(sw + so, wnd, DC_WST, bar);
      }
      wnd += DC_WST;
    };
    auto load_xd = [&](uint32_t so) {
#pragma unroll
      for (int k = 0; k < NT; ++k) {
        cxT256_u1_cp_async16(xdd0 + (uint32_t)(k * 1024) + so, xgd[k], xsd[k] >> 4);  // 16 B or zero-fill
        xgd[k] += xsd[k];
      }
    };
    auto grp_wait = [&](int d) {
      if constexpr (MODE == 1) {
        if (gwp != nullptr) {
          const int kc = kbeg + 2 * d + 2;
          if (d + 1 < ND && (kc & 7) == 0) {
            while (cxT256_u1_ld_acquire(gwp + (kc >> 3)) < 8) __nanosleep(64);
          }
        }
      }
    };
    const uint32_t dcth = sw + (uint32_t)(warp * 2048 + lane * 16);
    const uint32_t dsth = sw + (uint32_t)(CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
    const uint32_t dpth = sw + (uint32_t)(warp * 2048 + g * 32);
    auto dc_codes = [&](uint4 (&qv)[MT], uint32_t so) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(dcth + so + (uint32_t)(mt * 1024), qv[mt]);
    };
    auto dc_fill = [&](uint4 (&qv)[MT], uint32_t so) {
      dc_codes(qv, so);
      const uint32_t wa = cxT256_u1_lds32(dsth + so);
      const uint32_t wb = cxT256_u1_lds32(dsth + so + 8u);
      __syncwarp();  // every lane's kg0 code loads of this half precede the overwrite of the slot
      cxT256_u1_sts4(dcth + so, cxT256_u1_scale_pair(wa, wb, m16));
      __syncwarp();  // converted pairs visible to the whole warp
    };
    auto dc_prep = [&](uint32_t so, int kg) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(dpth + so + (uint32_t)(mt * 256 + kg * 16), ps[mt]);
    };
    uint32_t barc = bar0, barn = bar0 + 8u;
    uint32_t pc = phases & 1u, pn = (phases >> 1) & 1u;
    load_xd(0u);
    cxT256_u1_cp_commit();
    uint32_t wso = 0u, xso = 0u;
    int d = 0;
    if constexpr (NT == 1) {
      bool post = false;
      if constexpr (MODE == 1) post = m <= 2 && wh;
      if (post) {
        uint32_t pf[4];
        {
          const int pn8 = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int ks = 2 * p + hi;
            const int kg = ks >> 2, j = ks & 3;
            const int R = ((pn8 >> 1) == p) ? (pn8 & 1) : 7;
            pf[p] = (uint32_t)(kg * KQB + R * 128 + ((((j << 1) | kh) ^ R) << 4));
          }
        }
        const uint32_t h1thr = sw + (uint32_t)(CODEB + (warp * MT * 8 + g) * 16 + 2 * t);
#pragma unroll 1
        do {
          cxT256_u1_cp_wait<0>();
          grp_wait(d);
          __syncthreads();
          const bool more = d + 1 < ND;
          const uint32_t nwso = wso ^ (uint32_t)DC_WST;
          if (more) { load_wd(nwso, barn); load_xd(xso ^ (uint32_t)XSTD); }
          cxT256_u1_cp_commit();
          cxT256_u1_mbar_wait(barc, pc);
          dc_codes(qa, wso);
          dc_codes(qb, wso + 512u);
          unsigned short s0[2][MT], s8[2][MT];
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              s0[h][mt] = cxT256_u1_lds16(h1thr + wso + (uint32_t)(h * WCHUNK + mt * 128));
              s8[h][mt] = cxT256_u1_lds16(h1thr + wso + (uint32_t)(h * WCHUNK + mt * 128 + 8));
            }
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t xb = sxd + xso + (uint32_t)(2 * h * KQB);
            float dE[MT][4], dO[MT][4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              uint32_t bb[4];
              cxT256_u1_ldsm_x4(xb + pf[p], bb[0], bb[1], bb[2], bb[3]);
#pragma unroll
              for (int i = 0; i < 2; ++i) {
                const int j = (p & 1) * 2 + i;
                uint32_t a[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) cxT256_u1_dqr(cxT256_u1_u4c(p < 2 ? qa[mt] : qb[mt], j), a[mt], m16, m64);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                  float* dd = i ? dO[mt] : dE[mt];
                  if (p == 0) cxT256_u1_mma0(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
                  else cxT256_u1_mma16816(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
                }
              }
              if (p == 1 && h == 0) dc_codes(qa, wso + (uint32_t)WCHUNK);
              if (p == 3 && h == 0) dc_codes(qb, wso + (uint32_t)WCHUNK + 512u);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              float fE0, fO0, fE8, fO8;
              cxT256_u1_e4m3x2_f32(s0[h][mt], fE0, fO0);
              cxT256_u1_e4m3x2_f32(s8[h][mt], fE8, fO8);
              acc[mt][0][0] = fmaf(dO[mt][0], fO0, fmaf(dE[mt][0], fE0, acc[mt][0][0]));
              acc[mt][0][1] = fmaf(dO[mt][1], fO0, fmaf(dE[mt][1], fE0, acc[mt][0][1]));
              acc[mt][0][2] = fmaf(dO[mt][2], fO8, fmaf(dE[mt][2], fE8, acc[mt][0][2]));
              acc[mt][0][3] = fmaf(dO[mt][3], fO8, fmaf(dE[mt][3], fE8, acc[mt][0][3]));
            }
          }
          wso = nwso;
          xso ^= (uint32_t)XSTD;
          {
            const uint32_t tb = barc; barc = barn; barn = tb;
            const uint32_t tp = pc; pc = pn; pn = tp ^ 1u;
          }
        } while (++d < ND);
        const float k72 = __int_as_float(0x63800000);  // 2^72, exact
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float v = acc[mt][0][i];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            acc[mt][0][i] = v * k72;
          }
      } else {
        const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
        uint32_t xl2[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) xl2[p] = (sxd + xlane1) ^ (uint32_t)(p << 6);
        asm volatile("" : "+r"(xl2[0]), "+r"(xl2[1]));
        // second FP32 accumulator chain (odd k-steps): halves the dependent mma.sync chain length; summed once below
        float accx[MT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
          for (int c = 0; c < 4; ++c) accx[a][c] = 0.f;
#pragma unroll 1
        do {
          cxT256_u1_cp_wait<0>();
          grp_wait(d);
          __syncthreads();
          const bool more = d + 1 < ND;
          const uint32_t nwso = wso ^ (uint32_t)DC_WST;
          if (more) { load_wd(nwso, barn); load_xd(xso ^ (uint32_t)XSTD); }
          cxT256_u1_cp_commit();
          cxT256_u1_mbar_wait(barc, pc);
          dc_fill(qa, wso);
          dc_codes(qb, wso + 512u);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t hso = wso + (uint32_t)(h * WCHUNK);
            dc_prep(hso, 0);
            uint32_t bp[4];
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
              if (kg == 1) dc_prep(hso, 1);
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                uint32_t a[MT][4];
                if (kg) deq(a, qb, 1, j);
                else deq(a, qa, 0, j);
                if ((j & 1) == 0) {
                  const uint32_t xa = xl2[j >> 1] + xso + (uint32_t)((2 * h + kg) * KQB);
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                               : "=r"(bp[0]), "=r"(bp[1]), "=r"(bp[2]), "=r"(bp[3]) : "r"(xa));
                }
                const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                  if (j & 1) cxT256_u1_mma16816(accx[mt], a[mt], b0, b1);
                  else cxT256_u1_mma16816(acc[mt][0], a[mt], b0, b1);
                }
                if (kg == 1 && j == 2 && h == 0) dc_fill(qa, wso + (uint32_t)WCHUNK);
                if (kg == 1 && j == 3 && h == 0) dc_codes(qb, wso + (uint32_t)WCHUNK + 512u);
              }
            }
          }
          wso = nwso;
          xso ^= (uint32_t)XSTD;
          {
            const uint32_t tb = barc; barc = barn; barn = tb;
            const uint32_t tp = pc; pc = pn; pn = tp ^ 1u;
          }
        } while (++d < ND);
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][0][c] += accx[a][c];
      }
    } else {
      const uint32_t dlod0 = ((sxd >> 4) & 0x3FFFu) | (1u << 16);
      const uint32_t dsum = 2u * dlod0 + (uint32_t)(XSTD >> 4);
      uint32_t dlo = dlod0;
#pragma unroll 1
      do {
        cxT256_u1_cp_wait<0>();
        grp_wait(d);
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const bool more = d + 1 < ND;
        const uint32_t nwso = wso ^ (uint32_t)DC_WST;
        if (more) { load_wd(nwso, barn); load_xd(xso ^ (uint32_t)XSTD); }
        cxT256_u1_cp_commit();
        cxT256_u1_mbar_wait(barc, pc);
        dc_fill(qa, wso);
        if constexpr (!QR) dc_codes(qb, wso + 512u);
        // A-fragment ping-pong shared by both chunks of the stage: one wgmma group stays in flight across the
        // chunk boundary (wait_group 1 at h == 1, kp 0/1 retires the group that read the buffer being refilled).
        uint32_t afr[2][2][MT][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t hso = wso + (uint32_t)(h * WCHUNK);
          dc_prep(hso, 0);
#pragma unroll
          for (int kp = 0; kp < 4; ++kp) {
            const int kg = kp >> 1;
            if (kp >= 2 || h == 1) cxT256_u1_wg_wait1();
            if (kp == 2) dc_prep(hso, 1);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int j = (kp & 1) * 2 + i;
              if constexpr (QR) {
                deq(afr[kp & 1][i], qa, kg, j);
              } else {
                if (kg) deq(afr[kp & 1][i], qb, 1, j);
                else deq(afr[kp & 1][i], qa, 0, j);
              }
            }
            cxT256_u1_wg_fence();
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const int j = (kp & 1) * 2 + i;
              const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)(((2 * h + kg) * KQB + j * 32) >> 4));
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
            }
            cxT256_u1_wg_commit();
            if constexpr (QR) {
              if (kp == 1) dc_codes(qa, hso + 512u);
              if (kp == 3 && h == 0) dc_fill(qa, wso + (uint32_t)WCHUNK);
            } else {
              if (kp == 2 && h == 0) dc_fill(qa, wso + (uint32_t)WCHUNK);
              if (kp == 3 && h == 0) dc_codes(qb, wso + (uint32_t)WCHUNK + 512u);
            }
          }
        }
        // this thread's next-stage X rows (committed above) land while the last wgmma groups drain; the loop-top
        // cp.async.wait_group 0 + barrier still precede every read of that stage
        cxT256_u1_cp_wait<0>();
        cxT256_u1_wg_wait0();  // both chunks' wgmmas complete before the next stage barrier / X refill
        wso = nwso;
        xso ^= (uint32_t)XSTD;
        dlo = dsum - dlo;
        {
          const uint32_t tb = barc; barc = barn; barn = tb;
          const uint32_t tp = pc; pc = pn; pn = tp ^ 1u;
        }
      } while (++d < ND);
    }
    if ((ND >> 1) & 1) phases ^= 3u;
  } else if constexpr (WSB) {
    const uint32_t wcth = sw + (uint32_t)(warp * 2048 + lane * 16);
    const uint32_t wpth = sw + (uint32_t)(warp * 2048 + g * 32);
    const uint32_t wsth = sw + (uint32_t)(CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
    const uint32_t dlo0 = ((sx >> 4) & 0x3FFFu) | (1u << 16);
    auto ws_fill = [&](uint32_t so) {
      const uint32_t cb = wcth + so;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(cb + (uint32_t)(mt * 1024), qa[mt]);
      const uint32_t wa = cxT256_u1_lds32(wsth + so);
      const uint32_t wb = cxT256_u1_lds32(wsth + so + 8u);
      __syncwarp();  // every lane's kg0 code loads precede the overwrite of the slot
      cxT256_u1_sts4(cb, cxT256_u1_scale_pair(wa, wb, m16));
      __syncwarp();  // converted pairs visible to the whole warp
    };
    auto ws_deq = [&](uint32_t (&a)[MT][4], const uint4 (&qv)[MT], int j) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT256_u1_dq_sp(cxT256_u1_u4c(qv[mt], j), cxT256_u1_u4c(ps[mt], j), a[mt], m16, m64);
    };
    cxT256_u1_mbar_wait(bar0, phases & 1u);
    phases ^= 1u;
    ws_fill(0u);
    int st = 0;
    uint32_t wso = 0u, dlo = dlo0;
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
      const int stn = cxT256_u1_snext(st);
      const uint32_t wson = (uint32_t)stn * (uint32_t)WCHUNK;
      cxT256_u1_cp_wait<STAGES - 2>();
      if constexpr (MODE == 1) {
        if (gwp != nullptr) {
          const int kc = kbeg + c + STAGES - 1;
          if (c + STAGES - 1 < NCH && (kc & 7) == 0) {
            while (cxT256_u1_ld_acquire(gwp + (kc >> 3)) < 8) __nanosleep(64);
          }
        }
      }
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      {
        const int nc = c + STAGES - 1;
        if (nc < NCH) { const int stl = cxT256_u1_sprev(st); load_w(nc, stl); load_x(nc, stl); }
        cxT256_u1_cp_commit();
      }
      const uint32_t wcb = wcth + wso;
      const uint32_t wpb = wpth + wso;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(wpb + (uint32_t)(mt * 256), ps[mt]);
      if constexpr (NT <= CX_PAIRMAX) {
        uint32_t afr[2][2][MT][4];
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp >= 2) cxT256_u1_wg_wait1();
#pragma unroll
          for (int i = 0; i < 2; ++i) ws_deq(afr[kp & 1][i], qa, (kp & 1) * 2 + i);
          cxT256_u1_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT256_u1_wg_commit();
          if (kp == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              cxT256_u1_lds4(wcb + (uint32_t)(mt * 1024 + 512), qa[mt]);
              cxT256_u1_lds4(wpb + (uint32_t)(mt * 256 + 16), ps[mt]);
            }
          }
          if (kp == 3 && c + 1 < NCH) {
            cxT256_u1_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
            phases ^= 1u << stn;
            ws_fill(wson);
          }
        }
        cxT256_u1_wg_wait0();
      } else {
        uint32_t afr[2][MT][4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kg = ks >> 2, j = ks & 3;
          if (ks >= 2) cxT256_u1_wg_wait1();
          ws_deq(afr[ks & 1], qa, j);
          cxT256_u1_wg_fence();
          const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[ks & 1][mt], desc);
          cxT256_u1_wg_commit();
          if (ks == 3) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              cxT256_u1_lds4(wcb + (uint32_t)(mt * 1024 + 512), qa[mt]);
              cxT256_u1_lds4(wpb + (uint32_t)(mt * 256 + 16), ps[mt]);
            }
          }
          if (ks == 7 && c + 1 < NCH) {
            cxT256_u1_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
            phases ^= 1u << stn;
            ws_fill(wson);
          }
        }
        cxT256_u1_wg_wait0();
      }
      st = stn;
      wso = wson;
      dlo = dlo0 + (uint32_t)stn * (uint32_t)(XSTAGE >> 4);
    }
  } else if constexpr (PF2) {
    const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
    uint32_t xl2[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) xl2[p] = (sx + xlane1) ^ (uint32_t)(p << 6);
    if constexpr (!WG) asm volatile("" : "+r"(xl2[0]), "+r"(xl2[1]));
    auto pf2_chunk = [&](int c, bool full, int st) {
      cxT256_u1_cp_wait<STAGES - 2>();
      __syncthreads();
      if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      {
        const int nc = c + STAGES - 1;
        if (full || nc < NCH) { const int stl = cxT256_u1_sprev(st); load_w(nc, stl); load_x(nc, stl); }
        cxT256_u1_cp_commit();
      }
      const uint8_t* wst = smem_w + st * WCHUNK;
      const uint32_t xst = sx + st * XSTAGE;
      lds_codes(qb, wst, 1);
      prep_scales(0);
      auto prefetch_next = [&]() {
        if (full || c + 1 < NCH) {
          const int stn = cxT256_u1_snext(st);
          cxT256_u1_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
          phases ^= 1u << stn;
          const uint8_t* wn = smem_w + stn * WCHUNK;
          lds_scales(wn);
          lds_codes(qa, wn, 0);
        }
      };
      if constexpr (WG) {
        uint32_t afr[2][MT][4];
        const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kg = ks >> 2, j = ks & 3;
          if (ks >= 2) cxT256_u1_wg_wait1();
          if (ks == 4) prep_scales(1);
          if (kg) deq(afr[ks & 1], qb, 1, j);
          else deq(afr[ks & 1], qa, 0, j);
          cxT256_u1_wg_fence();
          const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[ks & 1][mt], desc);
          cxT256_u1_wg_commit();
          if (ks == 4) prefetch_next();
        }
        cxT256_u1_wg_wait0();
      } else {
        const uint32_t xso = (uint32_t)(st * XSTAGE);
        uint32_t bp[4];
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
          if (kg == 1) prep_scales(1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a[MT][4];
            if (kg) deq(a, qb, 1, j);
            else deq(a, qa, 0, j);
            if ((j & 1) == 0) {
              const uint32_t xa = xl2[j >> 1] + xso + kg * TOKMAX * 128;
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(bp[0]), "=r"(bp[1]), "=r"(bp[2]), "=r"(bp[3]) : "r"(xa));
            }
            const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_mma16816(acc[mt][0], a[mt], b0, b1);
            if (kg == 1 && j == 1) prefetch_next();
          }
        }
      }
    };
    cxT256_u1_mbar_wait(bar0, phases & 1u);
    phases ^= 1u;
    lds_scales(smem_w);
    lds_codes(qa, smem_w, 0);
    int stc = 0;
    if constexpr (NT == 1) {
      static_assert(NCH >= STAGES, "peeled tail");
#pragma unroll 3
      for (int c = 0; c < NCH - 2; ++c) { pf2_chunk(c, true, stc); stc = cxT256_u1_snext(stc); }
      pf2_chunk(NCH - 2, false, stc);
      stc = cxT256_u1_snext(stc);
      pf2_chunk(NCH - 1, false, stc);
    } else {
#pragma unroll 1
      for (int c = 0; c < NCH; ++c) { pf2_chunk(c, false, stc); stc = cxT256_u1_snext(stc); }
    }
  } else if constexpr (NT == 5 || NT == 6 || NT == 7) {
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
      cxT256_u1_cp_wait<STAGES - 2>();
      {
        const int stw = c % STAGES;
        cxT256_u1_mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);
        phases ^= 1u << stw;
      }
      __syncthreads();
      if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      {
        const int nc = c + STAGES - 1;
        if (nc < NCH) { load_w(nc, nc % STAGES); load_x(nc, nc % STAGES); }
        cxT256_u1_cp_commit();
      }
      const int st = c % STAGES;
      const uint8_t* wst = smem_w + st * WCHUNK;
      lds_scales(wst);
      wg_chunk_plain(sx + st * XSTAGE, wst);
    }
  } else {
    if constexpr (PF) {
      cxT256_u1_mbar_wait(bar0, phases & 1u);
      phases ^= 1u;
      lds_scales(smem_w);
      lds_codes(qa, smem_w, 0);
    }
    int stc = 0;
#pragma unroll 3
    for (int c = 0; c < NCH; ++c) {
      const int st = stc;
      const int stn = cxT256_u1_snext(st);
      cxT256_u1_cp_wait<STAGES - 2>();
      if constexpr (!PF) {
        const int stw = st;
        cxT256_u1_mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);
        phases ^= 1u << stw;
      }
      __syncthreads();
      if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      {
        const int nc = c + STAGES - 1;
        if (nc < NCH) { const int stl = cxT256_u1_sprev(st); load_w(nc, stl); load_x(nc, stl); }
        cxT256_u1_cp_commit();
      }
      const uint8_t* wst = smem_w + st * WCHUNK;
      const uint32_t xst = sx + st * XSTAGE;
      if constexpr (PF) {
        uint32_t afr[2][2][MT][4];
        const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
        lds_codes(qb, wst, 1);
        prep_scales(0);
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp >= 2) cxT256_u1_wg_wait1();
          if (kp == 2) prep_scales(1);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            if (kg) deq(afr[kp & 1][i], qb, 1, j);
            else deq(afr[kp & 1][i], qa, 0, j);
          }
          cxT256_u1_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT256_u1_wg_commit();
          if (kp == 2 && c + 1 < NCH) {
            cxT256_u1_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
            phases ^= 1u << stn;
            const uint8_t* wn = smem_w + stn * WCHUNK;
            lds_scales(wn);
            lds_codes(qa, wn, 0);
          }
        }
        cxT256_u1_wg_wait0();
      } else if constexpr (WG) {
        lds_scales(wst);
        wg_chunk_plain(xst, wst);
      } else {
        lds_scales(wst);
        mma_chunk(xst, wst);
      }
      stc = stn;
    }
  }
  cxT256_u1_cp_wait<0>();
  __syncthreads();
  int claimed = 0;
  if (tid == 0) claimed = atomicAdd(qctr, 1);

  bool second = true;
  if constexpr (KS == 1) {
    __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(part);
    const int pid = kbeg ? 1 : 0;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      uint4 o;
      o.x = cxT256_u1_pk2(acc[0][nt][0], acc[1][nt][0]);
      o.y = cxT256_u1_pk2(acc[0][nt][1], acc[1][nt][1]);
      o.z = cxT256_u1_pk2(acc[0][nt][2], acc[1][nt][2]);
      o.w = cxT256_u1_pk2(acc[0][nt][3], acc[1][nt][3]);
      *reinterpret_cast<uint4*>(pb + ((size_t)(pid * NT + nt) * 256 + tid) * 8) = o;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(kscnt, 1);
      __threadfence();
      *s_flag = old;
    }
    __syncthreads();
    second = *s_flag == 1;
    if (second) {
      const int po = kbeg ? 0 : 1;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint4 r = __ldcg(reinterpret_cast<const uint4*>(pb + ((size_t)(po * NT + nt) * 256 + tid) * 8));
        const float2 f0 = cxT256_u1_up2(r.x), f1 = cxT256_u1_up2(r.y), f2 = cxT256_u1_up2(r.z), f3 = cxT256_u1_up2(r.w);
        acc[0][nt][0] += f0.x; acc[1][nt][0] += f0.y;
        acc[0][nt][1] += f1.x; acc[1][nt][1] += f1.y;
        acc[0][nt][2] += f2.x; acc[1][nt][2] += f2.y;
        acc[0][nt][3] += f3.x; acc[1][nt][3] += f3.y;
      }
    }
  }

  if (second) {
  const int od = g & 1;
  const int rp = warp * 16 + (g & ~1);
  if constexpr (MODE == 0) {
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    float v[4];
    cxT256_u1_silu4(acc[0][nt], acc[1][nt], gsc, v);
    const int tok = nt * 8 + 2 * t + od;
    __nv_bfloat16* ob = out + (size_t)(out_base + tok) * 4096 + tile * 128 + rp;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float send = od ? v[2 * h] : v[2 * h + 1];
      const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
      const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, v[2 * h + 1]) : __floats2bfloat162_rn(v[2 * h], recv);
      if (tok < m) *reinterpret_cast<__nv_bfloat162*>(ob + 8 * h) = pr;
    }
  }
  } else {
  if constexpr (!HW) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < 2; ++h) wv[a][h] = gsc * __bfloat162float(__ldcg(nw + tile * 256 + a * 128 + warp * 16 + g + 8 * h));
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tok = nt * 8 + 2 * t + od;
    const int rt = tok < m ? rid_s[tok] : 0;
    __nv_bfloat16* ob = out + (size_t)rt * 4096 + tile * 256 + rp;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float z0 = acc[a][nt][h * 2] * wv[a][h];
        const float z1 = acc[a][nt][h * 2 + 1] * wv[a][h];
        const float send = od ? z0 : z1;
        const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
        const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, z1) : __floats2bfloat162_rn(z0, recv);
        if (tok < m) {
          if constexpr (KS == 4) cxT256_u1_red2(ob + a * 128 + 8 * h, pr);
          else *reinterpret_cast<__nv_bfloat162*>(ob + a * 128 + 8 * h) = pr;
        }
      }
  }
  __syncthreads();
  }
  }
  if (tid == 0) *s_next = claimed;
}

#define CX_U1_ARGS (wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, qctr, s_next, kbeg, part, kscnt, s_flag, bar0, ph, nw, ssp, m16, m64, m20, gwp, wh, nchr)

template <int MODE, int KS>
__device__ __forceinline__ void cxT256_u1_run_unit(const uint8_t* wbase, const __nv_bfloat16* act, const int* rows_s,
                                         const int* rid_s, int m, int ob, float gsc, int tile, uint8_t* smem,
                                         __nv_bfloat16* out, int* qctr, int* s_next, int kbeg, float* part,
                                         int* kscnt, int* s_flag, uint32_t bar0, uint32_t& ph,
                                         const __nv_bfloat16* nw, float* __restrict__ ssp, uint32_t m16, uint32_t m64,
                                         uint32_t m20, const int* gwp, int wh, int nchr) {
  if constexpr (KS == 4) {
    cxT256_u1_gemm_unit<MODE, 1, 4> CX_U1_ARGS;
  } else {
    switch ((m + 7) >> 3) {
      case 1: cxT256_u1_gemm_unit<MODE, 1, KS> CX_U1_ARGS; break;
      case 2: cxT256_u1_gemm_unit<MODE, 2, KS> CX_U1_ARGS; break;
      case 3: cxT256_u1_gemm_unit<MODE, 3, KS> CX_U1_ARGS; break;
      case 4: cxT256_u1_gemm_unit<MODE, 4, KS> CX_U1_ARGS; break;
      case 5: cxT256_u1_gemm_unit<MODE, 5, KS> CX_U1_ARGS; break;
      case 6: cxT256_u1_gemm_unit<MODE, 6, KS> CX_U1_ARGS; break;
      case 7: cxT256_u1_gemm_unit<MODE, 7, KS> CX_U1_ARGS; break;
      default: cxT256_u1_gemm_unit<MODE, 8, KS> CX_U1_ARGS; break;
    }
  }
}

template <bool POST>
__device__ __forceinline__ void cxT256_u1_pair_unit(const uint8_t* __restrict__ wbase, const __nv_bfloat16* act,
                                          const int* rows_s, const int m, int out_base, float gsc, int tile,
                                          uint8_t* smem, __nv_bfloat16* out, int* qctr, int* s_next,
                                          uint32_t bar0, uint32_t& phases, uint32_t m16, uint32_t m64, uint32_t m20) {
  constexpr int MT = 2;
  constexpr int NCH = NCHUNK;
  constexpr int KQB = 1024;
  constexpr int XSTP = 2048;
  static_assert((NCH % 4) == 0, "each pair stage waited an even number of times per unit");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint8_t* wbB = wbase + (size_t)NCHUNK * WCHUNK;
  const uint32_t sxd = sw + DC_XOFF;

  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[h][a][c] = 0.f;

  const int xrow = (tid >> 4) & 7, xseg = tid & 15;
  const int xr = rows_s[xrow];
  uint32_t xdp = sxd + (uint32_t)((xseg >> 3) * KQB + xrow * 128 + (((xseg & 7) ^ xrow) << 4));
  const __nv_bfloat16* xgp = act + (xr >= 0 ? (size_t)xr * 4096 + (size_t)xseg * 8 : (size_t)0);
  int xsp = xr >= 0 ? KC : 0;
  int xbp = xr >= 0 ? 16 : 0;
  asm volatile("" : "+r"(xdp), "+l"(xgp), "+r"(xsp), "+r"(xbp));
  auto load_wp = [&](int c, int st) {
    if (tid == 0) {
      const uint32_t bar = bar0 + 8u * st;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      cxT256_u1_mbar_expect(bar, 2 * WCHUNK);
      cxT256_u1_bulk_g2s(sw + st * DC_WST, wbase + (size_t)c * WCHUNK, WCHUNK, bar);
      cxT256_u1_bulk_g2s(sw + st * DC_WST + WCHUNK, wbB + (size_t)c * WCHUNK, WCHUNK, bar);
    }
  };
  auto load_xp = [&](int c, int st) {
    if (tid < 128) cxT256_u1_cp_async16(xdp + st * XSTP, xgp + c * xsp, xbp);
  };

  const uint32_t pcth = sw + (uint32_t)(warp * 2048 + lane * 16);
  const uint32_t psth = sw + (uint32_t)(CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
  const uint32_t psbw = sw + (uint32_t)(DC_SBOFF + warp * 512 + lane * 16);
  const uint32_t psbr = sw + (uint32_t)(DC_SBOFF + warp * 512 + g * 32);
  const uint32_t ph1 = sw + (uint32_t)(CODEB + (warp * MT * 8 + g) * 16 + 2 * t);

  uint4 qa[MT], qb[MT], ps[MT];
  auto lds_codes = [&](uint4 (&qv)[MT], uint32_t so, int kg) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(pcth + so + (uint32_t)(mt * 1024 + kg * 512), qv[mt]);
  };
  auto lds_scales = [&](uint32_t so) {
    __syncwarp();  // every lane's reads of the previous scale pairs precede the overwrite
    const uint32_t wa = cxT256_u1_lds32(psth + so);
    const uint32_t wb = cxT256_u1_lds32(psth + so + 8u);
    cxT256_u1_sts4(psbw, cxT256_u1_scale_pair(wa, wb, m16));
    __syncwarp();  // converted pairs visible to the whole warp
  };
  auto prep_scales = [&](int kg) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(psbr + (uint32_t)(mt * 256 + kg * 16), ps[mt]);
  };
  auto deq = [&](uint32_t (&a)[MT][4], const uint4 (&qv)[MT], int j) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT256_u1_dq_sp(cxT256_u1_u4c(qv[mt], j), cxT256_u1_u4c(ps[mt], j), a[mt], m16, m64);
  };
  auto p_next = [&](uint32_t so) {
    lds_scales(so + (uint32_t)WCHUNK);
    lds_codes(qa, so + (uint32_t)WCHUNK, 0);
  };

  const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
  uint32_t xl2[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) xl2[p] = (sxd + xlane1) ^ (uint32_t)(p << 6);
  asm volatile("" : "+r"(xl2[0]), "+r"(xl2[1]));

  uint32_t pfo[4];
  {
    const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int ks = 2 * p + hi;
      const int kg = ks >> 2, j = ks & 3;
      const int R = ((n >> 1) == p) ? (n & 1) : 7;
      pfo[p] = (uint32_t)(kg * KQB + R * 128 + ((((j << 1) | kh) ^ R) << 4));
    }
  }

  load_xp(0, 0);
  cxT256_u1_cp_commit();
#pragma unroll 2
  for (int c = 0; c < NCH; ++c) {
    cxT256_u1_cp_wait<0>();
    if constexpr (POST) {
      if (tid < 32) {
        const uint32_t pa = xdp + (uint32_t)((c & 1) * XSTP);
        uint4 v;
        cxT256_u1_lds4(pa, v);
        v.x = cxT256_u1_bmul2(v.x, 0x4F804F80u); v.y = cxT256_u1_bmul2(v.y, 0x4F804F80u);
        v.z = cxT256_u1_bmul2(v.z, 0x4F804F80u); v.w = cxT256_u1_bmul2(v.w, 0x4F804F80u);
        cxT256_u1_sts4(pa, v);
      }
    }
    __syncthreads();
    if (c + 1 < NCH) { load_wp(c + 1, (c + 1) & 1); load_xp(c + 1, (c + 1) & 1); }
    cxT256_u1_cp_commit();
    const int st = c & 1;
    cxT256_u1_mbar_wait(bar0 + 8u * st, (phases >> st) & 1u);
    phases ^= 1u << st;
    const uint32_t so0 = (uint32_t)(st * DC_WST);
    if constexpr (!POST) {
      lds_scales(so0);
      lds_codes(qa, so0, 0);
      lds_codes(qb, so0, 1);
    }
    const uint32_t xso = (uint32_t)(st * XSTP);
    uint32_t bk[4][4];
    uint32_t bpf[2][2][4];
    uint4 qv0[MT], qv1[MT];
    if constexpr (POST) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        cxT256_u1_lds4(pcth + so0 + (uint32_t)(mt * 1024), qv0[mt]);
        cxT256_u1_lds4(pcth + so0 + (uint32_t)(mt * 1024 + 512), qv1[mt]);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t hso = so0 + (uint32_t)(h * WCHUNK);
      if constexpr (POST) {
        unsigned short s0[MT], s8[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          s0[mt] = cxT256_u1_lds16(ph1 + hso + (uint32_t)(mt * 128));
          s8[mt] = cxT256_u1_lds16(ph1 + hso + (uint32_t)(mt * 128 + 8));
        }
        float dE[MT][4], dO[MT][4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (h == 0) cxT256_u1_ldsm_x4(sxd + xso + pfo[p], bk[p][0], bk[p][1], bk[p][2], bk[p][3]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (p & 1) * 2 + i;
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_dqr(cxT256_u1_u4c(p < 2 ? qv0[mt] : qv1[mt], j), a[mt], m16, m64);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              float* dd = i ? dO[mt] : dE[mt];
              if (p == 0) cxT256_u1_mma0(dd, a[mt], bk[p][2 * i], bk[p][2 * i + 1]);
              else cxT256_u1_mma16816(dd, a[mt], bk[p][2 * i], bk[p][2 * i + 1]);
            }
          }
          if (p == 1 && h == 0) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(pcth + so0 + (uint32_t)(WCHUNK + mt * 1024), qv0[mt]);
          }
          if (p == 3 && h == 0) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_lds4(pcth + so0 + (uint32_t)(WCHUNK + mt * 1024 + 512), qv1[mt]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float fE0, fO0, fE8, fO8;
          cxT256_u1_e4m3x2_f32(s0[mt], fE0, fO0);
          cxT256_u1_e4m3x2_f32(s8[mt], fE8, fO8);
          acc[h][mt][0] = fmaf(dO[mt][0], fO0, fmaf(dE[mt][0], fE0, acc[h][mt][0]));
          acc[h][mt][1] = fmaf(dO[mt][1], fO0, fmaf(dE[mt][1], fE0, acc[h][mt][1]));
          acc[h][mt][2] = fmaf(dO[mt][2], fO8, fmaf(dE[mt][2], fE8, acc[h][mt][2]));
          acc[h][mt][3] = fmaf(dO[mt][3], fO8, fmaf(dE[mt][3], fE8, acc[h][mt][3]));
        }
      } else {
        prep_scales(0);
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
          if (kg == 1) prep_scales(1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t a[MT][4];
            if (kg) deq(a, qb, j);
            else deq(a, qa, j);
            if (h == 0 && (j & 1) == 0) {
              const uint32_t xa = xl2[j >> 1] + xso + (uint32_t)(kg * KQB);
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                           : "=r"(bpf[kg][j >> 1][0]), "=r"(bpf[kg][j >> 1][1]), "=r"(bpf[kg][j >> 1][2]),
                             "=r"(bpf[kg][j >> 1][3]) : "r"(xa));
            }
            const uint32_t b0 = bpf[kg][j >> 1][(j & 1) * 2], b1 = bpf[kg][j >> 1][(j & 1) * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT256_u1_mma16816(acc[h][mt], a[mt], b0, b1);
            if (h == 0 && kg == 1 && j == 1) p_next(hso);
            if (h == 0 && kg == 1 && j == 3) lds_codes(qb, hso + (uint32_t)WCHUNK, 1);
          }
        }
      }
    }
  }
  cxT256_u1_cp_wait<0>();
  __syncthreads();
  if constexpr (POST) {
    const float k72 = __int_as_float(0x63800000);  // 2^72, exact
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = acc[h][mt][i];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          acc[h][mt][i] = v * k72;
        }
  }
  int claimed = 0;
  if (tid == 0) claimed = atomicAdd(qctr, 1);
  const int od = g & 1;
  const int tok = 2 * t + od;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float v[4];
    if constexpr (POST) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gg = acc[h][0][i] * gsc, uu = acc[h][1][i] * gsc;
        v[i] = (gg * 2147483648.0f) * uu * (1.0f + cxT256_u1_tanh(0.5f * gg));
      }
    } else {
      cxT256_u1_silu4(acc[h][0], acc[h][1], gsc, v);
    }
    __nv_bfloat16* ob = out + (size_t)(out_base + tok) * 4096 + (tile + h) * 128 + warp * 16 + (g & ~1);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const float a0 = v[2 * hh], a1 = v[2 * hh + 1];
      const float send = od ? a0 : a1;
      const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
      const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, a1) : __floats2bfloat162_rn(a0, recv);
      if (tok < m) *reinterpret_cast<__nv_bfloat162*>(ob + 8 * hh) = pr;
    }
  }
  if (tid == 0) *s_next = claimed;
}

struct cxT256_u1_Unit { int g2, ks, k4, slot, kbeg, nchr, tile, item, e, m, ob, pair; };

__device__ __forceinline__ cxT256_u1_Unit cxT256_u1_decode(int u, const int* geo, const int4* sit, const int2* sgrp) {
  cxT256_u1_Unit U;
  const int n1 = geo[0], n2 = geo[1], hs2 = geo[2], hs4 = geo[3], nfull = geo[4], he = geo[8];
  U.g2 = u >= n1;
  U.ks = u >= nfull;
  const int v = u - nfull;
  U.k4 = U.ks && v >= 2 * hs2;
  const int w4 = v - 2 * hs2;
  const int hq = hs4 - he;
  U.slot = 0;
  U.kbeg = 0;
  U.nchr = NCHUNK;
  if (U.ks) {
    if (!U.k4) { U.slot = v >> 1; U.kbeg = (v & 1) * (NCHUNK / 2); U.nchr = NCHUNK / 2; }
    else if (w4 < 4 * hq) { U.slot = hs2 + (w4 >> 2); U.kbeg = (w4 & 3) * (NCHUNK / 4); U.nchr = NCHUNK / 4; }
    else { const int w8 = w4 - 4 * hq; U.slot = hs2 + hq + (w8 >> 3); U.kbeg = (w8 & 7) * (NCHUNK / 8); U.nchr = NCHUNK / 8; }
  }
  const int np = n2 - hs4;
  const int win = (int)(gridDim.x >> 1);
  int uu;
  if (U.ks) uu = U.k4 ? (np + (U.slot - hs2)) : cxT256_u1_alt_tail(np - hs2 + U.slot, np, win);
  else uu = U.g2 ? cxT256_u1_alt_tail(u - n1, np, win) : cxT256_u1_alt(u, n1);
  U.pair = 0;
  if (!U.g2 && uu >= geo[6]) {
    const int pv = uu - geo[6];
    U.pair = 1;
    U.item = geo[7] + (pv >> 4);
    U.tile = (pv & 15) * 2;
  } else {
    const int lg = U.g2 ? 4 : 5;
    const int2 grp = sgrp[sit[uu >> lg].x];
    const int local = uu - (grp.x << lg);
    U.tile = grp.y == 1 ? local : local / grp.y;
    U.item = grp.x + local - U.tile * grp.y;
  }
  const int4 it = sit[U.item];
  U.e = it.x; U.m = it.z; U.ob = it.w;
  return U;
}

template <bool INR>
__global__ void __launch_bounds__(256, 2)
cxT256_u1_fused_kernel(const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
                 const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
                 const __nv_bfloat16* x, __nv_bfloat16* inter, const int* routes, const int4* items,
                 int* meta, int* g1cnt, __nv_bfloat16* y, float* part, int* kscnt,
                 const __nv_bfloat16* nw, float* __restrict__ ssp, uint32_t m16, uint32_t m64,
                 const int* ids, int n, int id_start, uint32_t m20) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_next, s_flag;
  __shared__ int s_geo[10];
  __shared__ int4 s_it[MAX_IT];
  __shared__ int2 s_grp[32];
  __shared__ float s_gs[64];
  __shared__ __align__(8) uint64_t s_bar[STAGES];
  int* rows_s = reinterpret_cast<int*>(smem + CX_ROWOFF);
  int* rid_s = rows_s + TOKMAX;
  uint16_t* s_rt = reinterpret_cast<uint16_t*>(smem + SMEM_BYTES);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&s_bar[0]);
  int ev[RK];
  if constexpr (INR) {
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      const int r = k * 256 + tid;
      ev[k] = r < n ? ids[r] : (id_start - 1);
    }
  }
  float gsv = 0.f;
  if (tid < 64) gsv = __ldg(tid < 32 ? gs13 + tid : gs2 + (tid - 32));
  if (tid >= 64 && tid < 128) {
    const int nl = n * 8;
    for (int li = (int)blockIdx.x + (tid - 64) * (int)gridDim.x; li < nl; li += 64 * (int)gridDim.x)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + (size_t)li * 128));
  }
  int claim0 = 0;
  if (tid == 0) {
    claim0 = atomicAdd(meta + 1, 1);
#pragma unroll
    for (int s = 0; s < STAGES; ++s) cxT256_u1_mbar_init(bar0 + 8u * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cxT256_u1_pdl_trigger();
  if (tid < 64) s_gs[tid] = gsv;
  uint32_t phases = 0;
  bool pre = false;
  if constexpr (INR) {
    const unsigned full = 0xffffffffu;
    int* s_wc = reinterpret_cast<int*>(smem + STAGES * WCHUNK);
    int lp[RK];
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      int e = ev[k] - id_start;
      if (e < 0 || e >= 32) e = -1;
      ev[k] = e;
      lp[k] = 0;
    }
    s_wc[warp * 32 + lane] = 0;
    __syncwarp();
    const unsigned lt = (1u << lane) - 1u;
#pragma unroll
    for (int k = 0; k < RK; ++k) {
      if (k * 256 < n) {
        const unsigned mm = __match_any_sync(full, ev[k]);
        const int rk = __popc(mm & lt);
        const int base = ev[k] >= 0 ? s_wc[warp * 32 + ev[k]] : 0;
        lp[k] = base + rk;
        __syncwarp();
        if (ev[k] >= 0 && rk == 0) s_wc[warp * 32 + ev[k]] = base + __popc(mm);
        __syncwarp();
      }
    }
    if (tid == 0) s_next = claim0;
    cxT256_u1_pdl_wait();
    __syncthreads();
    if (warp == 0) {
      int c = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) c += s_wc[w * 32 + lane];
      const int nch = (c + TOKMAX - 1) / TOKMAX;
      int i0 = 0, total = 0;
      {
        unsigned eq = full, gt = 0u;
#pragma unroll
        for (int bit = 11; bit >= 0; --bit) {
          const bool mb = (c >> bit) & 1;
          const unsigned bb = __ballot_sync(full, mb);
          if (mb) eq &= bb;
          else { gt |= eq & bb; eq &= ~bb; }
        }
        gt |= eq & lt;
#pragma unroll
        for (int b = 0; b < 6; ++b) {
          const unsigned nb = __ballot_sync(full, (nch >> b) & 1);
          i0 += __popc(nb & gt) << b;
          total += __popc(nb) << b;
        }
      }
      const int nl = __popc(__ballot_sync(full, c > 0 && c <= 8));
      const int gridf = (int)gridDim.x;
      const int nh1 = (total - nl) * T1;
      const int n1 = nh1 + nl * (T1 / 2), n2 = total * T2;
      const int u0 = s_next;
      bool early = u0 < n1;
      if (early) {
        const int uu = cxT256_u1_alt(u0, n1);
        const bool pr = uu >= nh1;
        const int pv = uu - nh1;
        const int itp = pr ? (total - nl) + (pv >> 4) : (uu >> 5);
        const unsigned own = __ballot_sync(full, c > 0 && itp >= i0 && itp < i0 + nch);
        early = own != 0u;
        const int src = early ? __ffs(own) - 1 : 0;
        const int ci = __shfl_sync(full, c, src);
        const int gi0 = __shfl_sync(full, i0, src);
        const int gn = __shfl_sync(full, nch, src);
        if (early && lane == 0) {
          int tile0, mm0;
          if (pr) {
            tile0 = (pv & 15) * 2;
            mm0 = ci;
          } else {
            const int local = uu - (gi0 << 5);
            tile0 = gn == 1 ? local : local / gn;
            const int k = local - tile0 * gn;
            const int per0 = cxT256_u1_per(ci, gn);
            mm0 = min(ci - k * per0, per0);
          }
          const uint8_t* wb0 = w13 + (size_t)(src * T1 + tile0) * NCHUNK * WCHUNK;
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (pr) {
            cxT256_u1_mbar_expect(bar0, 2 * WCHUNK);
            cxT256_u1_bulk_g2s(sw, wb0, WCHUNK, bar0);
            cxT256_u1_bulk_g2s(sw + WCHUNK, wb0 + (size_t)NCHUNK * WCHUNK, WCHUNK, bar0);
          } else if (cxT256_u1_dc_sel(0, mm0)) {
            cxT256_u1_mbar_expect(bar0, DC_WST);
            cxT256_u1_bulk_g2s(sw, wb0, DC_WST, bar0);
          } else {
#pragma unroll
            for (int st = 0; st < STAGES - 1; ++st) {
              cxT256_u1_mbar_expect(bar0 + 8u * st, WCHUNK);
              cxT256_u1_bulk_g2s(sw + st * WCHUNK, wb0 + (size_t)st * WCHUNK, WCHUNK, bar0 + 8u * st);
            }
          }
        }
      }
      int run = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) { const int cw = s_wc[w * 32 + lane]; s_wc[w * 32 + lane] = run; run += cw; }
      int inc = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(full, inc, o);
        if (lane >= o) inc += v;
      }
      const int off = inc - c;
#pragma unroll
      for (int w = 0; w < 8; ++w) s_wc[w * 32 + lane] += off;
      const int per = cxT256_u1_per(c, nch);
      for (int k = 0; k < nch; ++k)
        s_it[i0 + k] = make_int4(lane, k * per, min(c - k * per, per), off + k * per);
      s_grp[lane] = make_int2(i0, nch);
      const int hs4 = min(min(min((KS4_E * gridf) / 8, nl * T2), n2), KS_MAX / 2);
      const int hs2 = cxT256_u1_hs2(gridf, n2 - hs4);
      const int he = min(hs4, gridf / CX_HE_DIV);
      if (lane == 31) {
        s_geo[0] = n1; s_geo[1] = n2; s_geo[2] = hs2; s_geo[3] = hs4;
        s_geo[4] = n1 + n2 - hs2 - hs4; s_geo[5] = n1 + n2 + hs2 + 3 * hs4 + 4 * he;
        s_geo[6] = nh1; s_geo[7] = total - nl; s_geo[8] = he;
      }
      __syncwarp();  // this warp's s_it / s_grp / s_geo visible to lane 0 (= tid 0, owner of the stage mbarriers)
      if (!early && lane == 0 && s_next < s_geo[5]) {
        const cxT256_u1_Unit U0 = cxT256_u1_decode(s_next, s_geo, s_it, s_grp);
        const int tiles0 = U0.g2 ? T2 : T1;
        const uint8_t* wb0 = (U0.g2 ? w2 : w13) + (size_t)(U0.e * tiles0 + U0.tile) * NCHUNK * WCHUNK;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (U0.pair) {
          cxT256_u1_mbar_expect(bar0, 2 * WCHUNK);
          cxT256_u1_bulk_g2s(sw, wb0, WCHUNK, bar0);
          cxT256_u1_bulk_g2s(sw + WCHUNK, wb0 + (size_t)NCHUNK * WCHUNK, WCHUNK, bar0);
        } else if (cxT256_u1_dc_sel(U0.k4, U0.m)) {
          cxT256_u1_mbar_expect(bar0, DC_WST);
          cxT256_u1_bulk_g2s(sw, wb0 + (size_t)U0.kbeg * WCHUNK, DC_WST, bar0);
        } else {
#pragma unroll
          for (int st = 0; st < STAGES - 1; ++st) {
            cxT256_u1_mbar_expect(bar0 + 8u * st, WCHUNK);
            cxT256_u1_bulk_g2s(sw + st * WCHUNK, wb0 + (size_t)(U0.kbeg + st) * WCHUNK, WCHUNK, bar0 + 8u * st);
          }
        }
      }
    }
    __syncthreads();
    pre = s_next < s_geo[5];
#pragma unroll
    for (int k = 0; k < RK; ++k)
      if (ev[k] >= 0) s_rt[s_wc[warp * 32 + ev[k]] + lp[k]] = (uint16_t)(k * 256 + tid);
    __syncthreads();
  } else {
    if (tid == 0) s_next = claim0;
    cxT256_u1_pdl_wait();
    const int n_items = meta[0];
    for (int i = tid; i < n_items; i += 256) {
      const int4 it = items[2 * i];
      s_it[i] = it;
      if (it.y == 0) {
        const int4 gg = items[2 * i + 1];
        s_grp[it.x] = make_int2(gg.x, gg.y);
      }
    }
    if (tid < 8) s_geo[tid] = meta[2 + tid];
    if (tid == 8) s_geo[8] = meta[10];
    __syncthreads();
  }
  const int nu = s_geo[5];
  const int nq0 = s_geo[1] - s_geo[3];
  int u = s_next;
  while (u < nu) {
    const cxT256_u1_Unit U = cxT256_u1_decode(u, s_geo, s_it, s_grp);
    const int tiles = U.g2 ? T2 : T1;
    const uint8_t* wbase = (U.g2 ? w2 : w13) + (size_t)(U.e * tiles + U.tile) * NCHUNK * WCHUNK;
    if (tid == 0 && !pre) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (U.pair) {
        cxT256_u1_mbar_expect(bar0, 2 * WCHUNK);
        cxT256_u1_bulk_g2s(sw, wbase, WCHUNK, bar0);
        cxT256_u1_bulk_g2s(sw + WCHUNK, wbase + (size_t)NCHUNK * WCHUNK, WCHUNK, bar0);
      } else if (cxT256_u1_dc_sel(U.k4, U.m)) {
        cxT256_u1_mbar_expect(bar0, DC_WST);
        cxT256_u1_bulk_g2s(sw, wbase + (size_t)U.kbeg * WCHUNK, DC_WST, bar0);
      } else {
#pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
          cxT256_u1_mbar_expect(bar0 + 8u * st, WCHUNK);
          cxT256_u1_bulk_g2s(sw + st * WCHUNK, wbase + (size_t)(U.kbeg + st) * WCHUNK, WCHUNK, bar0 + 8u * st);
        }
      }
    }
    pre = false;
    if (tid >= CX_TBL_TID && tid < CX_TBL_TID + TOKMAX) {
      const int i = tid - CX_TBL_TID;
      int r = -1;
      if (i < U.m) {
        if constexpr (INR) r = (int)s_rt[U.ob + i];
        else r = routes[U.ob + i];
      }
      rid_s[i] = r;
      rows_s[i] = i < U.m ? (U.g2 ? (U.ob + i) : (r >> 3)) : -1;
    }
    const float gsc = s_gs[U.g2 ? 32 + U.e : U.e];
    const int* gwp = nullptr;
    const int U_wh = s_it[U.item].y == 0;
    if (U.g2) {
      if (tid == CX_POLL_TID) {
        if (cxT256_u1_ld_acquire(g1cnt + U.item) < T1) {
          const int* gb = g1cnt + G1GRP_OFF + 4 * U.item;
          while (cxT256_u1_ld_acquire(gb + (U.kbeg >> 3)) < 8) __nanosleep(128);
          if (U.k4) {
            while (cxT256_u1_ld_acquire(gb + (U.tile >> 2)) < 8) __nanosleep(128);
          }
          gwp = gb;
        }
      }
      __syncthreads();
    }
    __syncthreads();
    if (U.g2) {
      if (U.k4) cxT256_u1_run_unit<1, 4>(wbase, inter, rows_s, rid_s, U.m, U.ob, gsc, U.tile, smem, y, meta + 1, &s_next, U.kbeg,
                             part, kscnt, &s_flag, bar0, phases, nw, ssp, m16, m64, m20, gwp, U_wh, U.nchr);
      else if (U.ks) cxT256_u1_run_unit<1, 1>(wbase, inter, rows_s, rid_s, U.m, U.ob, gsc, U.tile, smem, y, meta + 1, &s_next, U.kbeg,
                             part + (size_t)U.slot * 2 * TOKMAX * 256, kscnt + U.slot, &s_flag, bar0, phases, nw, ssp, m16, m64, m20, gwp, U_wh, NCHUNK / 2);
      else cxT256_u1_run_unit<1, 0>(wbase, inter, rows_s, rid_s, U.m, U.ob, gsc, U.tile, smem, y, meta + 1, &s_next, 0, nullptr, nullptr, &s_flag, bar0, phases, nw, ssp, m16, m64, m20, gwp, U_wh, NCHUNK);
    } else {
      if (U.pair) {
        const int j2 = U.tile >> 1;
        if (U.item * T2 + j2 >= nq0) {
          for (int i = tid; i < U.m * 32; i += 256) {
            const int r = i >> 5, s = i & 31;
            reinterpret_cast<uint4*>(y + (size_t)rid_s[r] * 4096 + j2 * 256)[s] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        if (U.m <= 2) cxT256_u1_pair_unit<true>(wbase, x, rows_s, U.m, U.ob, gsc, U.tile, smem, inter, meta + 1, &s_next, bar0, phases, m16, m64, m20);
        else cxT256_u1_pair_unit<false>(wbase, x, rows_s, U.m, U.ob, gsc, U.tile, smem, inter, meta + 1, &s_next, bar0, phases, m16, m64, m20);
      } else {
        cxT256_u1_run_unit<0, 0>(wbase, x, rows_s, rid_s, U.m, U.ob, gsc, U.tile, smem, inter, meta + 1, &s_next, 0, nullptr, nullptr, &s_flag, bar0, phases, nw, ssp, m16, m64, m20, nullptr, 1, NCHUNK);
      }
      __syncthreads();  // inter stores and y zeroing of this unit by every thread precede the release below
      if (tid == 0) {
        __threadfence();
        const int inc = U.pair ? 2 : 1;
        atomicAdd(g1cnt + G1GRP_OFF + 4 * U.item + (U.tile >> 3), inc);
        atomicAdd(g1cnt + U.item, inc);
      }
    }
    __syncthreads();
    u = s_next;
  }
}

__global__ void __launch_bounds__(512) cxT256_u1_final_kernel(const __nv_bfloat16* y, const float* tw,
                                                        const int* ids, int id_start, __nv_bfloat16* out, int* meta,
                                                        int* g1cnt, int* kscnt) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int col = tid * 8;
  __shared__ float s_q[16][8];
  __shared__ float coef[8];
  int el = -1;
  if (lane < 8) el = ids[t * 8 + lane] - id_start;
  const unsigned live = __ballot_sync(0xffffffffu, lane < 8 && el >= 0 && el < 32);
  const int nl = __popc(live);
  const int kq = tid >> 4;
  float tws = 0.f;
  if (tid < 128 && kq < nl) {
    unsigned mr = live;
    for (int j = 0; j < kq; ++j) mr &= mr - 1u;
    tws = tw[t * 8 + __ffs(mr) - 1];
  }
  cxT256_u1_pdl_wait();
  {
    const int gi = t * 512 + tid;
    if (gi < KS_MAX) kscnt[gi] = 0;
    if (gi < G1CNT_N) g1cnt[gi] = 0;
  }
  if (t == 0 && tid == 0) {
    meta[1] = 0;
    __threadfence();
  }
  __syncthreads();
  uint4 yv[8];
  {
    unsigned mrem = live;
    const __nv_bfloat16* yt = y + (size_t)t * 8 * 4096 + col;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k >= nl) break;
      const int s = __ffs(mrem) - 1;
      mrem &= mrem - 1u;
      yv[k] = __ldcg(reinterpret_cast<const uint4*>(yt + (size_t)s * 4096));
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k >= nl) break;
    const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&yv[k]);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(pv[i]);
      q = fmaf(f.x, f.x, q);
      q = fmaf(f.y, f.y, q);
    }
    q += __shfl_xor_sync(0xffffffffu, q, 16);
    q += __shfl_xor_sync(0xffffffffu, q, 8);
    q += __shfl_xor_sync(0xffffffffu, q, 4);
    q += __shfl_xor_sync(0xffffffffu, q, 2);
    q += __shfl_xor_sync(0xffffffffu, q, 1);
    if (lane == 0) s_q[warp][k] = q;
  }
  __syncthreads();
  if (tid < 128) {
    float v = kq < nl ? s_q[tid & 15][kq] : 0.f;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    if ((tid & 15) == 0 && kq < nl) coef[kq] = tws * rsqrtf(v * (1.f / 4096.f) + 1e-8f);
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k >= nl) break;
    const float c = coef[k];
    const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&yv[k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(pv[i]);
      acc[2 * i] += c * f.x;
      acc[2 * i + 1] += c * f.y;
    }
  }
  __syncthreads();
  __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[0], acc[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[2], acc[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[4], acc[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[6], acc[7]);
  uint4 o;
  o.x = *reinterpret_cast<uint32_t*>(&b0);
  o.y = *reinterpret_cast<uint32_t*>(&b1);
  o.z = *reinterpret_cast<uint32_t*>(&b2);
  o.w = *reinterpret_cast<uint32_t*>(&b3);
  *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + col) = o;
}

static bool cxT256_u1_attr_set = false;
static int cxT256_u1_sms = 132;
static int cxT256_u1_grid_inr = 264;
static int cxT256_u1_grid_rk = 264;

void cxT256_u1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor gs13,
              torch::Tensor w2, torch::Tensor gs2, torch::Tensor routes, torch::Tensor items,
              torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor inter, torch::Tensor y,
              torch::Tensor part, torch::Tensor kscnt, torch::Tensor tw, torch::Tensor nw, torch::Tensor ssp,
              torch::Tensor out, int64_t id_start) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)ids.numel();
  TORCH_CHECK(n <= 4096, "too many routes");
  TORCH_CHECK(g1cnt.numel() >= G1CNT_N, "cxT256_u1 needs item + group counters");
  TORCH_CHECK(meta.numel() >= 11, "cxT256_u1 needs 11 meta words");
  TORCH_CHECK((int64_t)x.size(0) * 512 >= KS_MAX, "cxT256_u1 final restores the counters: T >= 2");
  auto kin = cxT256_u1_fused_kernel<true>;
  auto krk = cxT256_u1_fused_kernel<false>;
  const int smem_inr = SMEM_BYTES + 2 * MAXR;
  if (!cxT256_u1_attr_set) {
    cudaFuncSetAttribute(kin, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_inr);
    cudaFuncSetAttribute(krk, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cxT256_u1_sms, cudaDevAttrMultiProcessorCount, dev);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kin, 256, smem_inr);
    cxT256_u1_grid_inr = cxT256_u1_sms * (occ < 1 ? 1 : (occ > 2 ? 2 : occ));
    occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, krk, 256, SMEM_BYTES);
    cxT256_u1_grid_rk = cxT256_u1_sms * (occ < 1 ? 1 : (occ > 2 ? 2 : occ));
    cxT256_u1_attr_set = true;
  }
  const int gmax = cxT256_u1_grid_inr > cxT256_u1_grid_rk ? cxT256_u1_grid_inr : cxT256_u1_grid_rk;
  TORCH_CHECK(part.size(0) * 4 >= (int64_t)gmax * 5, "cxT256_u1 partial buffer too small");
  const uint32_t m16 = 16u, m64 = 64u, m20 = 1u << 20;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  if (n <= MAXR) {
    kin<<<cxT256_u1_grid_inr, 256, smem_inr, stream>>>(
        (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr<float>(),
        (const uint8_t*)w2.data_ptr(), (const float*)gs2.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
        (const int*)routes.data_ptr<int>(), (const int4*)items.data_ptr<int>(),
        meta.data_ptr<int>(), g1cnt.data_ptr<int>(), (__nv_bfloat16*)y.data_ptr(),
        (float*)part.data_ptr(), kscnt.data_ptr<int>(), (const __nv_bfloat16*)nw.data_ptr(),
        (float*)ssp.data_ptr(), m16, m64, (const int*)ids.data_ptr<int>(), n, (int)id_start, m20);
  } else {
    const int gridf = cxT256_u1_grid_rk;
    cxT256_u1_route_kernel<<<1, 1024, 0, stream>>>(ids.data_ptr<int>(), n, (int)id_start, gridf, routes.data_ptr<int>(),
                                            (int4*)items.data_ptr<int>(), meta.data_ptr<int>(), g1cnt.data_ptr<int>(),
                                            kscnt.data_ptr<int>());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(gridf);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, krk, (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr<float>(),
                       (const uint8_t*)w2.data_ptr(), (const float*)gs2.data_ptr<float>(),
                       (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)inter.data_ptr(),
                       (const int*)routes.data_ptr<int>(), (const int4*)items.data_ptr<int>(),
                       meta.data_ptr<int>(), g1cnt.data_ptr<int>(), (__nv_bfloat16*)y.data_ptr(),
                       (float*)part.data_ptr(), kscnt.data_ptr<int>(), (const __nv_bfloat16*)nw.data_ptr(),
                       (float*)ssp.data_ptr(), m16, m64, (const int*)ids.data_ptr<int>(), n, (int)id_start, m20);
  }
  cudaLaunchConfig_t fcfg = {};
  fcfg.gridDim = dim3((int)x.size(0));
  fcfg.blockDim = dim3(512);
  fcfg.dynamicSmemBytes = 0;
  fcfg.stream = stream;
  fcfg.attrs = attr;
  fcfg.numAttrs = 1;
  cudaLaunchKernelEx(&fcfg, cxT256_u1_final_kernel, (const __nv_bfloat16*)y.data_ptr(),
                     (const float*)tw.data_ptr<float>(), (const int*)ids.data_ptr<int>(), (int)id_start,
                     (__nv_bfloat16*)out.data_ptr(), meta.data_ptr<int>(), g1cnt.data_ptr<int>(), kscnt.data_ptr<int>());
}
"""

cxT256_u1_CPP__T256 = r"""
#include <torch/extension.h>
void cxT256_u1_run(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor gs13,
              torch::Tensor w2, torch::Tensor gs2, torch::Tensor routes, torch::Tensor items,
              torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor inter, torch::Tensor y,
              torch::Tensor part, torch::Tensor kscnt, torch::Tensor tw, torch::Tensor nw, torch::Tensor ssp,
              torch::Tensor out, int64_t id_start);
"""


def cxT256_u1_ext__T256():
    if cxT256_u1_HOLD__T256[0] is None:
        from torch.utils.cpp_extension import load_inline
        src = cxT256_u1_HEAD__T256 + cxT256_u1_wg_src__T256() + cxT256_u1_BODY__T256
        cxT256_u1_HOLD__T256[0] = load_inline(
            name="cxT256_u1_dcpipe_nt1dual_v1_h0f6c383f", cpp_sources=cxT256_u1_CPP__T256, cuda_sources=src,
            functions=["cxT256_u1_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False)
    return cxT256_u1_HOLD__T256[0]


def cand_prepare_T256(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    t = cxT256_u1_torch__T256
    cx = state.setdefault("cxT256", {})
    if not state.get("large_ok", False) or "large" not in state:
        cx["u1"] = {"ok": False}
        return state
    dev = weights["w13"].device
    n_sm = t.cuda.get_device_properties(dev).multi_processor_count
    base = state.get("cxT256", {}).get("t9p")
    if base is None or not base.get("ok", False):
        base = state.get("cxT256", {}).get("t9g")
    if base is not None and base.get("ok", False):
        # zero-at-rest buffers of the current T256 section (every call's final restores them): no new workspace
        items, meta, g1cnt, kscnt, nwb = base["items"], base["meta"], base["g1cnt"], base["kscnt"], base["nw"]
        npart = base["npart"]
    else:
        nw = state["post_expert_w"] if "post_expert_w" in state else (weights["post_norm_w"].float() + 1.0).to(t.bfloat16)
        items = t.zeros((320, 4), dtype=t.int32, device=dev)
        meta = t.zeros(16, dtype=t.int32, device=dev)
        g1cnt = t.zeros(800, dtype=t.int32, device=dev)
        kscnt = t.zeros(1024, dtype=t.int32, device=dev)
        nwb = nw.to(t.bfloat16).contiguous()
        npart = (2 + 2) * n_sm
    cx["u1"] = {
        "ok": True, "items": items, "meta": meta, "g1cnt": g1cnt, "kscnt": kscnt, "nw": nwb,
        "npart": npart, "ext": cxT256_u1_ext__T256(),
    }
    t.cuda.synchronize()
    return state


def cand_run_T256(data, state):
    if "cxT256" not in state or not _cx_s1_ok(state["cxT256"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    t = cxT256_u1_torch__T256
    C = state.get("cxT256", {}).get("u1")
    if C is None or not C.get("ok", False) or "large" not in state:
        raise RuntimeError("cxT256_u1 path requires the MOE_LARGE packing (positive normal E4M3 block scales)")
    cfg = data["config"]
    start, count = int(cfg["local_start"]), int(cfg["local_count"])
    if count != 32:
        raise ValueError("cxT256_u1 path requires 32 local experts")
    L = state["large"]
    x = data["hidden_states"].contiguous()
    T = x.shape[0]
    if T * 8 > 4096 or T < 2:
        raise ValueError("cxT256_u1 path supports 2 <= T <= 512")
    dev = x.device
    n = T * 8
    ids = data["topk_ids"]
    if ids.dtype != t.int32:
        ids = ids.to(t.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"]
    if tw.dtype != t.float32:
        tw = tw.float()
    tw = tw.contiguous()
    sl = slice(start, start + 32)
    routes = t.empty(n, dtype=t.int32, device=dev)
    inter = t.empty((n, 4096), dtype=t.bfloat16, device=dev)
    y = t.empty((n, 4096), dtype=t.bfloat16, device=dev)
    ssp = t.empty((n, 16), dtype=t.float32, device=dev)
    out = t.empty((T, 4096), dtype=t.bfloat16, device=dev)
    part = t.empty((C["npart"], 64, 256), dtype=t.float32, device=dev)
    C["ext"].cxT256_u1_run(x, ids, L["w13"][sl], L["gs13"][sl], L["w2"][sl], L["gs2"][sl],
                       routes, C["items"], C["meta"], C["g1cnt"], inter, y, part, C["kscnt"],
                       tw, C["nw"], ssp, out, int(start))
    return out
# ==== CX T193-512 cxT256_u1 END ====

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 193 and r[1] == 512)]
_IID_ROUTES.insert(0, (193, 512, cand_prepare_T256, cand_run_T256, True))
# ==== IID T256 END ====




# ==== IID T128 BEGIN ====
# ==== CX T33-192 cxT128_qp: 4737 (cxT128_qd) + first-unit weight issue straight from the expert counts ====
import torch as cxT128_qp_torch__T128


def cxT128_qp_wg_src__T128():
    parts = []
    for nt in range(2, 9):
        nacc = nt * 4
        dl = ",".join("%%%d" % i for i in range(nacc))
        al = ",".join("%%%d" % (nacc + i) for i in range(4))
        outs = ", ".join('"+f"(c[%d])' % i for i in range(nacc))
        parts.append(
            '  if constexpr (NT == %d) {\n'
            '    asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0; }"\n'
            '      : %s : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");\n'
            '  }\n' % (nt, nt * 8, dl, al, nacc + 4, outs))
    return ("template <int NT> __device__ __forceinline__ void cxT128_qp_wg_mma(float* c, const uint32_t* a, uint64_t desc) {\n"
            + "".join(parts) + "}\n")


cxT128_qp_HEAD__T128 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CX_KC 128
#define CX_NCHUNK 32
#define CX_WCHUNK 18432
#define CX_CODEB 16384
#define CX_STAGES 3
#define CX_TOKMAX 64
#define CX_HS_NUM 1
#define CX_HS_DEN 3
#define CX_HE_DEN 12
#define CX_WGMIN 2
#define CX_WGPIPE 0
#define CX_PAIR_NT 4
#define CX_PAIRMAX 6
#define CX_PF_KP 2
#define CX_PF_KS 5
#define CX_XSTAGE (CX_TOKMAX * 256)
#define CX_SMEM_BYTES (CX_STAGES * CX_WCHUNK + CX_STAGES * CX_XSTAGE + 1024 + 2 * CX_TOKMAX * 4)
#define CX_MAX_ITEMS 64
#define CX_NGRP 4
#define CX_GTGT 8
#define CX_T1 32
#define CX_T2 16
#define CX_MAXR 1536
#define CX_KR 6
#define CX_NB 48
#define CX_DC_WST (2 * CX_WCHUNK)
#define CX_DC_XOFF 73728
#define CX_DC_XST 8192
#define CX_DC_SBOFF 92160
#define CX_RTGT 512
#define CX_RELW 192

static_assert(CX_STAGES == 3, "carried stage index assumes a 3-stage ring");
static_assert(CX_T1 == 32 && CX_T2 == 16, "unit decode uses shifts for the tile counts");
static_assert(CX_NGRP * CX_GTGT == CX_T1, "G1 groups cover every G1 tile");
static_assert(CX_RELW + CX_TOKMAX <= 256 && CX_RELW >= CX_TOKMAX, "release threads disjoint from table / poll threads");
static_assert(CX_MAXR < 2048, "11-bit count radix");

__device__ __forceinline__ int cxT128_qp_snext(int s) { return s == CX_STAGES - 1 ? 0 : s + 1; }
__device__ __forceinline__ int cxT128_qp_sprev(int s) { return s == 0 ? CX_STAGES - 1 : s - 1; }

__device__ __forceinline__ void cxT128_qp_cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cxT128_qp_cp16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cxT128_qp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cxT128_qp_cpwait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void cxT128_qp_mbar_init(uint32_t a, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void cxT128_qp_mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cxT128_qp_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cxT128_qp_mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void cxT128_qp_pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void cxT128_qp_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ int cxT128_qp_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int cxT128_qp_ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cxT128_qp_red_addn(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int cxT128_qp_atom_addn(int* p, int v) {
  int r;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void cxT128_qp_red2(__nv_bfloat16* p, __nv_bfloat162 v) {
  const uint32_t u = *reinterpret_cast<uint32_t*>(&v);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(p), "r"(u) : "memory");
}
__device__ __forceinline__ void cxT128_qp_unpack8(const uint4& r, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(p[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}
__device__ __forceinline__ void cxT128_qp_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
}
__device__ __forceinline__ void cxT128_qp_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t cxT128_qp_lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short cxT128_qp_lds16(uint32_t addr) {
  unsigned short v;
  asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void cxT128_qp_e4m3x2_f32(unsigned short s, float& f0, float& f1) {
  asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }"
      : "=f"(f0), "=f"(f1) : "h"(s));
}
__device__ __forceinline__ uint32_t cxT128_qp_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t cxT128_qp_bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {l, l};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT128_qp_bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n .reg .b32 t;\n mov.b32 {l, h}, %2;\n mov.b32 t, {h, h};\n mul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT128_qp_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void cxT128_qp_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxT128_qp_mma0(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
__device__ __forceinline__ void cxT128_qp_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cxT128_qp_ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void cxT128_qp_e2m1x8(uint32_t q, uint32_t* r) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  r[0] = q & 0x81C081C0u;
  r[1] = (q & 0x10381038u) * 8u;
  r[2] = s5u & 0x81C081C0u;
  r[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
}
__device__ __forceinline__ void cxT128_qp_dq(uint32_t q, uint32_t sp, uint32_t* a, uint32_t m16, uint32_t m64) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = (q & 0x10381038u) * 8u;
  const uint32_t r2 = s5u & 0x81C081C0u;
  const uint32_t r3 = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;  // S5 candA
  a[0] = cxT128_qp_bmul2_lo(r0, sp);
  a[1] = cxT128_qp_bmul2_hi(r1, sp);
  a[2] = cxT128_qp_bmul2_lo(r2, sp);
  a[3] = cxT128_qp_bmul2_hi(r3, sp);
}
__device__ __forceinline__ void cxT128_qp_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT128_qp_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void cxT128_qp_wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void cxT128_qp_wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

__device__ __forceinline__ void cxT128_qp_scale_conv(const uint8_t* wst, uint4* sbuf, int warp, int lane, uint32_t k16) {
  const uint32_t* src = reinterpret_cast<const uint32_t*>(
      wst + CX_CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
  const uint32_t wa = src[0], wb = src[2];
  uint4 pr;
  pr.x = cxT128_qp_prmt(wa, wb, 0xC480u) * k16 + 0x70007000u;
  pr.y = cxT128_qp_prmt(wa, wb, 0xD591u) * k16 + 0x70007000u;
  pr.z = cxT128_qp_prmt(wa, wb, 0xE6A2u) * k16 + 0x70007000u;
  pr.w = cxT128_qp_prmt(wa, wb, 0xF7B3u) * k16 + 0x70007000u;
  sbuf[lane] = pr;
}
__device__ __forceinline__ uint4 cxT128_qp_scale_pair(uint32_t wa, uint32_t wb, uint32_t k16) {
  uint4 pr;
  pr.x = cxT128_qp_prmt(wa, wb, 0xC480u) * k16 + 0x70007000u;
  pr.y = cxT128_qp_prmt(wa, wb, 0xD591u) * k16 + 0x70007000u;
  pr.z = cxT128_qp_prmt(wa, wb, 0xE6A2u) * k16 + 0x70007000u;
  pr.w = cxT128_qp_prmt(wa, wb, 0xF7B3u) * k16 + 0x70007000u;
  return pr;
}
__device__ __forceinline__ void cxT128_qp_scale_conv_ss(uint32_t src, uint32_t dst, uint32_t k16) {
  const uint32_t wa = cxT128_qp_lds32(src), wb = cxT128_qp_lds32(src + 8u);
  cxT128_qp_sts4(dst, cxT128_qp_scale_pair(wa, wb, k16));
}
__device__ __forceinline__ uint32_t cxT128_qp_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ int cxT128_qp_alt(int p, int n) { return (p & 1) ? (n - 1 - (p >> 1)) : (p >> 1); }
__device__ __forceinline__ int cxT128_qp_alt_inv(int gi, int n) {
  const int h = (n + 1) >> 1;
  return gi < h ? 2 * gi : 2 * (n - 1 - gi) + 1;
}
__device__ __forceinline__ int cxT128_qp_isz(int c, int nch) {
  if (nch <= 1) return CX_TOKMAX;
  int m1 = (c + nch - 1) / nch;
  m1 = min(CX_TOKMAX, (m1 + 7) & ~7);
  if (c - (nch - 1) * m1 <= 0) m1 = CX_TOKMAX;
  return m1;
}
// G1 epilogue, quad SiLU: d_i = 1 + __expf(min(-g_i, 20)) in [1, 4.86e8] (finite; fminf drops NaN), product of 4
// <= 5.6e34 finite, its __frcp_rn reciprocal normal; per-slot error <= ~4 ulp FP32; clamp region |err| <= 2.1e-9|gu|.
__device__ __forceinline__ void cxT128_qp_g1_store4(const float* ga, const float* ua, float gsc, int g, int t,
                                                  int warp, int nt, int m, int out_base, int tile,
                                                  __nv_bfloat16* out, float osc) {
  float gt[4], up[4], d[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gt[i] = __bfloat162float(__float2bfloat16(ga[i] * gsc));
    up[i] = __bfloat162float(__float2bfloat16(ua[i] * gsc));
    d[i] = 1.0f + __expf(fminf(-gt[i], 20.0f));
  }
  const float p01 = d[0] * d[1], p23 = d[2] * d[3];
  const float rq = __frcp_rn(p01 * p23);
  const float r01 = p23 * rq, r23 = p01 * rq;
  float v[4];
  v[0] = gt[0] * (d[1] * r01) * up[0] * osc;
  v[1] = gt[1] * (d[0] * r01) * up[1] * osc;
  v[2] = gt[2] * (d[3] * r23) * up[2] * osc;
  v[3] = gt[3] * (d[2] * r23) * up[3] * osc;
  const int od = g & 1;
  const int tok = nt * 8 + 2 * t + od;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float send = od ? v[2 * h] : v[2 * h + 1];
    const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
    const int r = warp * 16 + (g & ~1) + 8 * h;
    const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, v[2 * h + 1]) : __floats2bfloat162_rn(v[2 * h], recv);
    if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(out_base + tok) * 4096 + tile * 128 + r) = pr;
  }
}
template <int NT, bool RED>
__device__ __forceinline__ void cxT128_qp_g2_store(const float (&acc)[2][NT][4], const float (&wv)[2][2], const int* rid_s,
                                              int m, int g, int t, int warp, int tile, __nv_bfloat16* yf) {
  const int od = g & 1;
  const int rp = warp * 16 + (g & ~1);
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int tok = nt * 8 + 2 * t + od;
    const int rt = tok < m ? rid_s[tok] : 0;
    __nv_bfloat16* o = yf + (size_t)rt * 4096 + tile * 256 + rp;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float z0 = acc[a][nt][h * 2] * wv[a][h];
        const float z1 = acc[a][nt][h * 2 + 1] * wv[a][h];
        const float send = od ? z0 : z1;
        const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
        const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, z1) : __floats2bfloat162_rn(z0, recv);
        if (tok < m) {
          if constexpr (RED) cxT128_qp_red2(o + a * 128 + 8 * h, pr);
          else *reinterpret_cast<__nv_bfloat162*>(o + a * 128 + 8 * h) = pr;
        }
      }
  }
}

"""

cxT128_qp_BODY__T128 = r"""
template <int MODE, int NT, int KS>
__device__ __forceinline__ void cxT128_qp_gemm_unit(const uint8_t* __restrict__ wbase, const __nv_bfloat16* act,
                                             const int* rows_s, const int* rid_s, const int m, int out_base,
                                             float gsc, int tile, uint8_t* smem, __nv_bfloat16* out, __nv_bfloat16* yf,
                                             int* qctr, int* s_next, int kbeg, float* part, int* kscnt, int* s_flag,
                                             uint32_t bar0, uint32_t& phases, const __nv_bfloat16* __restrict__ nw,
                                             uint32_t m16, uint32_t m64, int nchr, int* relp, int relv) {
  constexpr int NCH = KS == 4 ? CX_NCHUNK / 4 : (KS ? CX_NCHUNK / 2 : CX_NCHUNK);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  uint8_t* smem_w = smem;
  const uint32_t k16 = ((uint32_t)threadIdx.x >> 10) * 3u + 16u;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem_w);
  const uint32_t sx = ((uint32_t)__cvta_generic_to_shared(smem + CX_STAGES * CX_WCHUNK) + 1023u) & ~1023u;
  constexpr bool WG = NT >= CX_WGMIN;
  constexpr int ROWS = NT * 8;
  constexpr int MT = 2;
  constexpr bool SCB = NT <= 6;
  constexpr bool WSB = WG && NT >= 3;
  static_assert(!SCB || ROWS <= 48, "sbuf rows 48..63 must be unused by the MMA");
  uint4* sbuf = reinterpret_cast<uint4*>(smem + (sx - sw) + ((warp >> 2) ? CX_TOKMAX * 128 : 0) + 48 * 128 + (warp & 3) * 512);

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  auto load_w = [&](int c, int st) {
    if (tid == 0) {
      const uint32_t bar = bar0 + 8u * st;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      cxT128_qp_mbar_expect(bar, CX_WCHUNK);
      cxT128_qp_bulk(sw + st * CX_WCHUNK, wbase + (size_t)(kbeg + c) * CX_WCHUNK, CX_WCHUNK, bar);
    }
  };
  constexpr int NSEG = (ROWS + 15) / 16;
  const uint32_t xdst0 = (uint32_t)((tid >> 4) * 128 + (((tid & 7) ^ ((tid >> 4) & 7)) << 4) + ((tid & 8) ? CX_TOKMAX * 128 : 0));
  int xsrc[NSEG];
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 16 * k;
    const int row = r < ROWS ? rows_s[r] : -2;
    xsrc[k] = row >= 0 ? row * 4096 + (tid & 15) * 8 : row;
  }
  const int xrow0 = rows_s[0];
  int xoff[NSEG];
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 16 * k;
    const int row = r < ROWS ? rows_s[r] : -2;
    xoff[k] = (row >= 0 ? row : xrow0) * 4096 + (tid & 15) * 8 + kbeg * CX_KC;
  }
  const bool xlast = (tid >> 4) + 16 * (NSEG - 1) < ROWS;
  constexpr bool LT = NT <= 2;
  uint32_t xdl = sx + xdst0;
  const __nv_bfloat16* xgl = act + (xsrc[0] >= 0 ? xsrc[0] + kbeg * CX_KC : 0);
  int xsl = xsrc[0] >= 0 ? CX_KC : 0;
  int xby = xsrc[0] >= 0 ? 16 : 0;
  if constexpr (LT) asm volatile("" : "+r"(xdl), "+l"(xgl), "+r"(xsl), "+r"(xby));
  const __nv_bfloat16* xcur = act;
  const uint32_t xd0 = sx + xdst0;
  auto load_x_at = [&](uint32_t xs) {
    const uint32_t xdst = xd0 + xs;
#pragma unroll
    for (int k = 0; k < NSEG; ++k) {
      if ((ROWS % 16) == 0 || k + 1 < NSEG || xlast) cxT128_qp_cp16f(xdst + k * 16 * 128, xcur + xoff[k]);
    }
    xcur += CX_KC;
  };
  auto load_x = [&](int c, int st) {
    if constexpr (LT) {
      static_assert(NSEG == 1, "light units: one X segment");
      if (xsrc[0] >= -1) cxT128_qp_cp16(xdl + st * CX_XSTAGE, xgl + c * xsl, xby);
    } else {
      load_x_at((uint32_t)st * (uint32_t)CX_XSTAGE);
    }
  };

#pragma unroll
  for (int s = 0; s < CX_STAGES - 1; ++s) load_x(s, s);
#pragma unroll
  for (int s = 0; s < CX_STAGES - 1; ++s) cxT128_qp_commit();
  // Deferred completion release of this CTA's previous unit (threads >= CX_RELW only; the released writes of the
  // previous unit precede its loop-end CTA barrier). The gpu-fence latency overlaps this unit's first stage wait.
  if (relv) {
    __threadfence();
    cxT128_qp_red_addn(relp, relv);
  }

  const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
  uint32_t xl2[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) xl2[p] = (sx + xlane1) ^ (uint32_t)(p << 6);
  if constexpr (!WG) asm volatile("" : "+r"(xl2[0]), "+r"(xl2[1]));

  auto pf_codes = [&](uint4 (&qv)[MT], const uint8_t* wsrc, int kg) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      qv[mt] = *reinterpret_cast<const uint4*>(wsrc + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
  };
  auto pf_scales = [&](const uint8_t* wsrc) {
    __syncwarp();
    cxT128_qp_scale_conv(wsrc, sbuf, warp, lane, k16);
    __syncwarp();
  };
  auto pf_deq = [&](uint32_t (&a)[MT][4], const uint4 (&qv)[MT], const uint4 (&pv)[MT], int j) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT128_qp_dq(cxT128_qp_u4c(qv[mt], j), cxT128_qp_u4c(pv[mt], j), a[mt], m16, m64);
  };
  auto pf_chunk = [&](int c, bool full, uint4 (&qa)[MT], uint4 (&qb)[MT], uint4 (&ps)[MT]) {
    cxT128_qp_cpwait<CX_STAGES - 2>();
    __syncthreads();
    if constexpr (NT >= CX_WGMIN) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    {
      const int nc = c + CX_STAGES - 1;
      if (full || nc < NCH) { load_w(nc, nc % CX_STAGES); load_x(nc, nc % CX_STAGES); }
      cxT128_qp_commit();
    }
    const int st = c % CX_STAGES;
    const uint8_t* wst = smem_w + st * CX_WCHUNK;
    const uint32_t xst = sx + st * CX_XSTAGE;
    pf_codes(qb, wst, 1);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[(mt * 8 + g) * 2];
    auto prefetch_next = [&]() {
      if (full || c + 1 < NCH) {
        const int stn = (c + 1) % CX_STAGES;
        cxT128_qp_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
        phases ^= 1u << stn;
        const uint8_t* wn = smem_w + stn * CX_WCHUNK;
        pf_scales(wn);
        pf_codes(qa, wn, 0);
      }
    };
    if constexpr (NT >= CX_WGMIN && NT <= CX_PAIR_NT) {
      uint32_t afr[2][2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
      for (int kp = 0; kp < 4; ++kp) {
        const int kg = kp >> 1;
        if (kp >= 2) cxT128_qp_wg_wait1();
        if (kp == 2) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[(mt * 8 + g) * 2 + 1];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = (kp & 1) * 2 + i;
          if (kg) pf_deq(afr[kp & 1][i], qb, ps, j);
          else pf_deq(afr[kp & 1][i], qa, ps, j);
        }
        cxT128_qp_wg_fence();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int j = (kp & 1) * 2 + i;
          const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
        }
        cxT128_qp_wg_commit();
        if (kp == CX_PF_KP) prefetch_next();
      }
      cxT128_qp_wg_wait0();
    } else if constexpr (NT >= CX_WGMIN) {
      uint32_t afr[2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (ks >= 2) cxT128_qp_wg_wait1();
        if (ks == 4) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[(mt * 8 + g) * 2 + 1];
        }
        if (kg) pf_deq(afr[ks & 1], qb, ps, j);
        else pf_deq(afr[ks & 1], qa, ps, j);
        cxT128_qp_wg_fence();
        const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], afr[ks & 1][mt], desc);
        cxT128_qp_wg_commit();
        if (ks == CX_PF_KS) prefetch_next();
      }
      cxT128_qp_wg_wait0();
    } else {
      const uint32_t xso = (uint32_t)(st * CX_XSTAGE);
      uint32_t bp[4];
#pragma unroll
      for (int kg = 0; kg < 2; ++kg) {
        if (kg == 1) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[(mt * 8 + g) * 2 + 1];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if ((j & 1) == 0) {
            const uint32_t xa = xl2[j >> 1] + xso + kg * CX_TOKMAX * 128;
            cxT128_qp_ldsm_x4(xa, bp[0], bp[1], bp[2], bp[3]);
          }
          uint32_t a[MT][4];
          if (kg) pf_deq(a, qb, ps, j);
          else pf_deq(a, qa, ps, j);
          const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT128_qp_mma16816(acc[mt][0], a[mt], b0, b1);
          if (kg == 1 && j == 1) prefetch_next();
        }
      }
    }
  };

  if constexpr (WSB) {
    const int NCHR = KS == 4 ? nchr : NCH;
    uint4 wq[MT], wps[MT];
    const uint32_t cthr = sw + (uint32_t)((warp * MT * 2 * 32 + lane) * 16);
    const uint32_t sthr = sw + (uint32_t)(CX_CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
    const uint32_t dthr = sw + (uint32_t)(warp * 2048 + lane * 16);
    const uint32_t pthr = sw + (uint32_t)(warp * 2048 + g * 32);
    auto ws_codes = [&](uint32_t wo, int kg) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT128_qp_lds4(cthr + wo + (uint32_t)((mt * 2 + kg) * 512), wq[mt]);
    };
    auto ws_pairs = [&](uint32_t wo, int kg) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT128_qp_lds4(pthr + wo + (uint32_t)(mt * 256 + kg * 16), wps[mt]);
    };
    auto ws_fill = [&](uint32_t wo) {
      ws_codes(wo, 0);
      __syncwarp();  // every lane's kg0 code loads precede the overwrite of the slot
      cxT128_qp_scale_conv_ss(sthr + wo, dthr + wo, k16);
      __syncwarp();  // converted pairs visible to the whole warp
    };
    auto ws_deq = [&](uint32_t (&a)[MT][4], int j) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) cxT128_qp_dq(cxT128_qp_u4c(wq[mt], j), cxT128_qp_u4c(wps[mt], j), a[mt], m16, m64);
    };
    cxT128_qp_mbar_wait(bar0, phases & 1u);
    phases ^= 1u;
    ws_fill(0u);
    int st = 0;
    uint32_t so = 0u, xso = 0u;
    const uint32_t dlo0 = ((sx >> 4) & 0x3FFFu) | (1u << 16);
    const uint64_t dhi = uint64_t(64u | (1u << 30)) << 32;
#pragma unroll 1
    for (int c = 0; c < NCHR; ++c) {
      const int stn = cxT128_qp_snext(st);
      const uint32_t son = (so == 2u * CX_WCHUNK) ? 0u : so + (uint32_t)CX_WCHUNK;
      cxT128_qp_cpwait<CX_STAGES - 2>();
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      {
        const int nc = c + CX_STAGES - 1;
        if (nc < NCHR) {
          const int stl = cxT128_qp_sprev(st);
          load_w(nc, stl);
          load_x_at(xso == 0u ? 2u * (uint32_t)CX_XSTAGE : xso - (uint32_t)CX_XSTAGE);
        }
        cxT128_qp_commit();
      }
      ws_pairs(so, 0);
      const uint32_t dlo = dlo0 + (xso >> 4);
      if constexpr (NT <= CX_PAIRMAX) {
        uint32_t afr[2][2][MT][4];
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp >= 2) cxT128_qp_wg_wait1();
#pragma unroll
          for (int i = 0; i < 2; ++i) ws_deq(afr[kp & 1][i], (kp & 1) * 2 + i);
          cxT128_qp_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc = ((dhi | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT128_qp_wg_commit();
          if (kp == 1) {
            ws_codes(so, 1);
            ws_pairs(so, 1);
          }
          if (kp == 3 && c + 1 < NCHR) {
            cxT128_qp_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
            phases ^= 1u << stn;
            ws_fill(son);
          }
        }
        cxT128_qp_wg_wait0();
      } else {
        uint32_t afr[2][MT][4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kg = ks >> 2, j = ks & 3;
          if (ks >= 2) cxT128_qp_wg_wait1();
          ws_deq(afr[ks & 1], j);
          cxT128_qp_wg_fence();
          const uint64_t desc = ((dhi | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], afr[ks & 1][mt], desc);
          cxT128_qp_wg_commit();
          if (ks == 3) {
            ws_codes(so, 1);
            ws_pairs(so, 1);
          }
          if (ks == 7 && c + 1 < NCHR) {
            cxT128_qp_mbar_wait(bar0 + 8u * stn, (phases >> stn) & 1u);
            phases ^= 1u << stn;
            ws_fill(son);
          }
        }
        cxT128_qp_wg_wait0();
      }
      st = stn;
      so = son;
      xso = (xso == 2u * (uint32_t)CX_XSTAGE) ? 0u : xso + (uint32_t)CX_XSTAGE;
    }
  } else if constexpr (SCB) {
    uint4 qa[MT], qb[MT], ps[MT];
    cxT128_qp_mbar_wait(bar0, phases & 1u);
    phases ^= 1u;
    pf_scales(smem_w);
    pf_codes(qa, smem_w, 0);
    if constexpr (NT == 1) {
      static_assert(NCH >= CX_STAGES, "peeled tail");
#pragma unroll 3
      for (int c = 0; c < NCH - 2; ++c) pf_chunk(c, true, qa, qb, ps);
      pf_chunk(NCH - 2, false, qa, qb, ps);
      pf_chunk(NCH - 1, false, qa, qb, ps);
    } else if constexpr (NT == 5 || NT == 6) {
#pragma unroll 1
      for (int c = 0; c < NCH; ++c) pf_chunk(c, false, qa, qb, ps);
    } else {
#pragma unroll 3
      for (int c = 0; c < NCH; ++c) pf_chunk(c, false, qa, qb, ps);
    }
  } else if constexpr (NT == 5 || NT == 6) {
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
    cxT128_qp_cpwait<CX_STAGES - 2>();
    {
      const int stw = c % CX_STAGES;
      cxT128_qp_mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);
      phases ^= 1u << stw;
    }
    __syncthreads();
    if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue_loads = [&]() {
      const int nc = c + CX_STAGES - 1;
      if (nc < NCH) { load_w(nc, nc % CX_STAGES); load_x(nc, nc % CX_STAGES); }
      cxT128_qp_commit();
    };
    if (!(WG && CX_WGPIPE)) issue_loads();
    const int st = c % CX_STAGES;
    const uint8_t* wst = smem_w + st * CX_WCHUNK;
    uint4 sc[MT];
    if constexpr (SCB) {
      cxT128_qp_scale_conv(wst, sbuf, warp, lane, k16);
      __syncwarp();
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sc[mt] = *reinterpret_cast<const uint4*>(wst + CX_CODEB + ((warp * MT + mt) * 8 + g) * 16);
    }
    const uint32_t xst = sx + st * CX_XSTAGE;
    if constexpr (WG) {
      uint32_t afr[2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
      uint4 q[MT], ps[MT];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (j == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
            if constexpr (SCB) ps[mt] = sbuf[(mt * 8 + g) * 2 + kg];
          }
        }
        if (CX_WGPIPE || ks >= 2) cxT128_qp_wg_wait1();
        if (CX_WGPIPE && ks == 1) {
          __syncthreads();
          issue_loads();
        }
        uint32_t (&a)[MT][4] = afr[ks & 1];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t sp;
          if constexpr (SCB) {
            sp = cxT128_qp_u4c(ps[mt], j);
          } else {
            const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
            const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
            const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
            sp = cxT128_qp_prmt(wsg, wsg8, sel) * k16 + 0x70007000u;
          }
          const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
          uint32_t rr[4];
          cxT128_qp_e2m1x8(qq, rr);
          a[mt][0] = cxT128_qp_bmul2_lo(rr[0], sp);
          a[mt][1] = cxT128_qp_bmul2_hi(rr[1], sp);
          a[mt][2] = cxT128_qp_bmul2_lo(rr[2], sp);
          a[mt][3] = cxT128_qp_bmul2_hi(rr[3], sp);
        }
        cxT128_qp_wg_fence();
        const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], a[mt], desc);
        cxT128_qp_wg_commit();
      }
      if (!CX_WGPIPE) cxT128_qp_wg_wait0();
    }
  }
  } else {
#pragma unroll 1
    for (int c = 0; c < NCH; ++c) {
    cxT128_qp_cpwait<CX_STAGES - 2>();
    {
      const int stw = c % CX_STAGES;
      cxT128_qp_mbar_wait(bar0 + 8u * stw, (phases >> stw) & 1u);
      phases ^= 1u << stw;
    }
    __syncthreads();
    if constexpr (WG) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    auto issue_loads = [&]() {
      const int nc = c + CX_STAGES - 1;
      if (nc < NCH) { load_w(nc, nc % CX_STAGES); load_x(nc, nc % CX_STAGES); }
      cxT128_qp_commit();
    };
    if (!(WG && CX_WGPIPE)) issue_loads();
    const int st = c % CX_STAGES;
    const uint8_t* wst = smem_w + st * CX_WCHUNK;
    uint4 sc[MT];
    if constexpr (SCB) {
      cxT128_qp_scale_conv(wst, sbuf, warp, lane, k16);
      __syncwarp();
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sc[mt] = *reinterpret_cast<const uint4*>(wst + CX_CODEB + ((warp * MT + mt) * 8 + g) * 16);
    }
    const uint32_t xst = sx + st * CX_XSTAGE;
    if constexpr (WG) {
      uint32_t afr[2][MT][4];
      const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
      uint4 q[MT];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kg = ks >> 2, j = ks & 3;
        if (j == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            q[mt] = *reinterpret_cast<const uint4*>(wst + (((warp * MT + mt) * 2 + kg) * 32 + lane) * 16);
        }
        if (CX_WGPIPE || ks >= 2) cxT128_qp_wg_wait1();
        if (CX_WGPIPE && ks == 1) {
          __syncthreads();
          issue_loads();
        }
        uint32_t (&a)[MT][4] = afr[ks & 1];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint32_t wsg = kg ? sc[mt].y : sc[mt].x;
          const uint32_t wsg8 = kg ? sc[mt].w : sc[mt].z;
          const uint32_t sel = (uint32_t)(j | ((8 | j) << 4) | ((4 + j) << 8) | ((8 | (4 + j)) << 12));
          const uint32_t sp = cxT128_qp_prmt(wsg, wsg8, sel) * k16 + 0x70007000u;
          const uint32_t qq = j == 0 ? q[mt].x : j == 1 ? q[mt].y : j == 2 ? q[mt].z : q[mt].w;
          uint32_t rr[4];
          cxT128_qp_e2m1x8(qq, rr);
          a[mt][0] = cxT128_qp_bmul2_lo(rr[0], sp);
          a[mt][1] = cxT128_qp_bmul2_hi(rr[1], sp);
          a[mt][2] = cxT128_qp_bmul2_lo(rr[2], sp);
          a[mt][3] = cxT128_qp_bmul2_hi(rr[3], sp);
        }
        cxT128_qp_wg_fence();
        const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * CX_TOKMAX * 128 + j * 32) >> 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], a[mt], desc);
        cxT128_qp_wg_commit();
      }
      if (!CX_WGPIPE) cxT128_qp_wg_wait0();
    }
  }
  }
  if constexpr (WG && CX_WGPIPE) cxT128_qp_wg_wait0();
  cxT128_qp_cpwait<0>();
  __syncthreads();
  int claimed = 0;
  if (tid == 0) claimed = atomicAdd(qctr, 1);

  bool second = true;
  if constexpr (KS == 1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const int tok = nt * 8 + 2 * t + cc;
          if (tok < m) {
            const int r = warp * 16 + g + 8 * h;
            float* pp = part + ((size_t)(kbeg ? 1 : 0) * CX_TOKMAX + tok) * 256 + r;
            pp[0] = acc[0][nt][h * 2 + cc];
            pp[128] = acc[1][nt][h * 2 + cc];
          }
        }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const int old = atomicAdd(kscnt, 1);
      __threadfence();
      *s_flag = old;
    }
    __syncthreads();
    second = *s_flag == 1;
    if (second) {
      const float* po = part + (size_t)(kbeg ? 0 : 1) * CX_TOKMAX * 256;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int cc = 0; cc < 2; ++cc) {
            const int tok = nt * 8 + 2 * t + cc;
            if (tok < m) {
              const int r = warp * 16 + g + 8 * h;
              const float* pp = po + (size_t)tok * 256 + r;
              acc[0][nt][h * 2 + cc] += __ldcg(pp);
              acc[1][nt][h * 2 + cc] += __ldcg(pp + 128);
            }
          }
    }
  }

  if (second) {
    if constexpr (MODE == 0) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        cxT128_qp_g1_store4(acc[0][nt], acc[1][nt], gsc, g, t, warp, nt, m, out_base, tile, out, 1.0f);
    } else {
      float wv[2][2];
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          wv[a][h] = fmaf(gsc, __bfloat162float(nw[tile * 256 + a * 128 + warp * 16 + g + 8 * h]), gsc);
      cxT128_qp_g2_store<NT, KS == 4>(acc, wv, rid_s, m, g, t, warp, tile, yf);
      __syncthreads();
    }
  }
  if (tid == 0) *s_next = claimed;
}

template <int MODE, int NT, int KS>
__device__ __forceinline__ void cxT128_qp_dcu_gemm_unit(const uint8_t* __restrict__ wbase, const __nv_bfloat16* act,
                                               const int* rows_s, const int* rid_s, const int m, int out_base,
                                               float gsc, int tile, uint8_t* smem, __nv_bfloat16* out, __nv_bfloat16* yf,
                                               int* qctr, int* s_next, int kbeg, uint32_t bar0, uint32_t& phases,
                                               const __nv_bfloat16* __restrict__ nw, uint32_t m16, uint32_t m64,
                                               int nchr, int* relp, int relv) {
  static_assert(NT <= 2, "double-chunk path: light units only");
  const int ND = (KS == 4 ? nchr : CX_NCHUNK) >> 1;
  static_assert(CX_DC_WST == 0x9000 && CX_DC_XST == 0x2000, "stage offsets toggle by XOR");
  constexpr int MT = 2;
  constexpr int ROWS = NT * 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t k16 = ((uint32_t)threadIdx.x >> 10) * 3u + 16u;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t dx = ((uint32_t)__cvta_generic_to_shared(smem + CX_DC_XOFF) + 1023u) & ~1023u;
  uint4* sbuf = reinterpret_cast<uint4*>(smem + CX_DC_SBOFF + warp * 1024);

  float wv[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
  if constexpr (MODE == 1) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        wv[a][h] = fmaf(gsc, __bfloat162float(nw[tile * 256 + a * 128 + warp * 16 + g + 8 * h]), gsc);
  }

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  float accx[MT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int c = 0; c < 4; ++c) accx[a][c] = 0.f;

  bool ksp = false;
  if constexpr (NT == 1) ksp = m <= 2;
  const int xr = tid >> 4, xs = tid & 15;
  const int xrow = xr < ROWS ? rows_s[xr] : -2;
  const bool xok = xrow >= 0;
  const bool xact = ksp ? (xok || xr == 7) : (xrow >= -1);
  const uint32_t xd = dx + (uint32_t)(xr * 128 + (((xs & 7) ^ (xr & 7)) << 4) + (xs >> 3) * 2048);
  const __nv_bfloat16* xg = act + (xok ? xrow * 4096 + kbeg * CX_KC + xs * 8 : 0);
  const int xsl = xok ? 2 * CX_KC : 0;
  const int xh = xok ? CX_KC : 0;
  const int xby = xok ? 16 : 0;

  auto load_w = [&](int d, uint32_t so, uint32_t bar) {
    if (tid == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      cxT128_qp_mbar_expect(bar, CX_DC_WST);
      cxT128_qp_bulk(sw + so, wbase + (size_t)(kbeg + 2 * d) * CX_WCHUNK, CX_DC_WST, bar);
    }
  };
  auto load_x = [&](int d, uint32_t so) {
    if (xact) {
      const __nv_bfloat16* s = xg + d * xsl;
      const uint32_t dd = xd + so;
      cxT128_qp_cp16(dd, s, xby);
      cxT128_qp_cp16(dd + 4096, s + xh, xby);
    }
  };
  load_x(0, 0u);
  cxT128_qp_commit();
  // Deferred completion release of this CTA's previous unit (threads >= CX_RELW only): overlaps the first chunk wait.
  if (relv) {
    __threadfence();
    cxT128_qp_red_addn(relp, relv);
  }

  const uint32_t xlane1 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) & 3) ^ (lane & 7)) << 4));
  uint32_t xl2[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) xl2[p] = (dx + xlane1) ^ (uint32_t)(p << 6);
  const uint32_t cthr = sw + (uint32_t)(warp * 2048 + lane * 16);
  const uint32_t sthr = sw + (uint32_t)(CX_CODEB + ((warp * 2 + (lane >> 4)) * 8 + ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);

  auto codes = [&](uint4 (&qv)[MT], uint32_t cb) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT128_qp_lds4(cb + (uint32_t)(mt * 1024), qv[mt]);
  };
  auto deq = [&](uint32_t (&a)[MT][4], const uint4 (&qv)[MT], const uint4 (&pv)[MT], int j) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) cxT128_qp_dq(cxT128_qp_u4c(qv[mt], j), cxT128_qp_u4c(pv[mt], j), a[mt], m16, m64);
  };

  uint4 qa[MT], qb[MT], ps[MT];
  uint32_t barc = bar0, barn = bar0 + 8u;
  uint32_t pc = phases & 1u, pn = (phases >> 1) & 1u;
  uint32_t wo = 0u, xo = 0u;
  if (ksp) {
    uint32_t pf[4];
    {
      const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int ks = 2 * p + hi;
        const int kg = ks >> 2, j = ks & 3;
        const int R = (((n >> 1) == p) && ((n & 1) < m)) ? (n & 1) : 7;
        pf[p] = (uint32_t)(kg * 2048 + R * 128 + ((((j << 1) | kh) ^ R) << 4));
      }
    }
    const uint32_t sthr1 = sw + (uint32_t)(CX_CODEB + (warp * 16 + g) * 16 + 2 * t);
#pragma unroll 1
    for (int d = 0; d < ND; ++d) {
      cxT128_qp_cpwait<0>();
      if (MODE == 0 && warp == 0) {
        const uint32_t pa = xd + xo;
        uint4 v;
        cxT128_qp_lds4(pa, v);
        v.x = cxT128_qp_bmul2(v.x, 0x4F804F80u); v.y = cxT128_qp_bmul2(v.y, 0x4F804F80u);
        v.z = cxT128_qp_bmul2(v.z, 0x4F804F80u); v.w = cxT128_qp_bmul2(v.w, 0x4F804F80u);
        cxT128_qp_sts4(pa, v);
        cxT128_qp_lds4(pa + 4096u, v);
        v.x = cxT128_qp_bmul2(v.x, 0x4F804F80u); v.y = cxT128_qp_bmul2(v.y, 0x4F804F80u);
        v.z = cxT128_qp_bmul2(v.z, 0x4F804F80u); v.w = cxT128_qp_bmul2(v.w, 0x4F804F80u);
        cxT128_qp_sts4(pa + 4096u, v);
      }
      __syncthreads();
      if (d + 1 < ND) { load_w(d + 1, wo ^ (uint32_t)CX_DC_WST, barn); load_x(d + 1, xo ^ (uint32_t)CX_DC_XST); }
      cxT128_qp_commit();
      cxT128_qp_mbar_wait(barc, pc);
      const uint32_t cb = cthr + wo;
      codes(qa, cb);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        codes(qb, cb + (uint32_t)(h * CX_WCHUNK + 512));
        const uint32_t sa = sthr1 + wo + (uint32_t)(h * CX_WCHUNK);
        unsigned short sg[MT], s8[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          sg[mt] = cxT128_qp_lds16(sa + (uint32_t)(mt * 128));
          s8[mt] = cxT128_qp_lds16(sa + (uint32_t)(mt * 128 + 8));
        }
        const uint32_t xb = dx + xo + (uint32_t)(h * 4096);
        float dE[MT][4], dO[MT][4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint32_t bb[4];
          cxT128_qp_ldsm_x4(xb + pf[p], bb[0], bb[1], bb[2], bb[3]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (p & 1) * 2 + i;
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT128_qp_e2m1x8(cxT128_qp_u4c(p < 2 ? qa[mt] : qb[mt], j), a[mt]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              float* dd = i ? dO[mt] : dE[mt];
              if (p == 0) cxT128_qp_mma0(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
              else cxT128_qp_mma16816(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
            }
          }
          if (p == 1 && h == 0) codes(qa, cb + (uint32_t)CX_WCHUNK);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float fEg, fOg, fE8, fO8;
          cxT128_qp_e4m3x2_f32(sg[mt], fEg, fOg);
          cxT128_qp_e4m3x2_f32(s8[mt], fE8, fO8);
          acc[mt][0][0] = fmaf(dO[mt][0], fOg, fmaf(dE[mt][0], fEg, acc[mt][0][0]));
          acc[mt][0][1] = fmaf(dO[mt][1], fOg, fmaf(dE[mt][1], fEg, acc[mt][0][1]));
          acc[mt][0][2] = fmaf(dO[mt][2], fO8, fmaf(dE[mt][2], fE8, acc[mt][0][2]));
          acc[mt][0][3] = fmaf(dO[mt][3], fO8, fmaf(dE[mt][3], fE8, acc[mt][0][3]));
        }
      }
      {
        const uint32_t tb = barc; barc = barn; barn = tb;
        const uint32_t tp = pc; pc = pn; pn = tp ^ 1u;
      }
      wo ^= (uint32_t)CX_DC_WST;
      xo ^= (uint32_t)CX_DC_XST;
    }
  } else {
#pragma unroll 1
  for (int d = 0; d < ND; ++d) {
    cxT128_qp_cpwait<0>();
    __syncthreads();
    if constexpr (NT >= CX_WGMIN) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (d + 1 < ND) { load_w(d + 1, wo ^ (uint32_t)CX_DC_WST, barn); load_x(d + 1, xo ^ (uint32_t)CX_DC_XST); }
    cxT128_qp_commit();
    cxT128_qp_mbar_wait(barc, pc);
    const uint32_t cb = cthr + wo;
    {
      const uint32_t sa = sthr + wo;
      const uint32_t a0 = cxT128_qp_lds32(sa), b0 = cxT128_qp_lds32(sa + 8u);
      const uint32_t a1 = cxT128_qp_lds32(sa + (uint32_t)CX_WCHUNK), b1 = cxT128_qp_lds32(sa + (uint32_t)CX_WCHUNK + 8u);
      __syncwarp();
      sbuf[lane] = cxT128_qp_scale_pair(a0, b0, k16);
      sbuf[32 + lane] = cxT128_qp_scale_pair(a1, b1, k16);
      __syncwarp();
    }
    codes(qa, cb);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      codes(qb, cb + (uint32_t)(h * CX_WCHUNK + 512));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[h * 32 + (mt * 8 + g) * 2];
      if constexpr (NT == 1) {
        const uint32_t xso = xo + (uint32_t)(h * 4096);
        uint32_t bp[4];
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
          if (kg == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[h * 32 + (mt * 8 + g) * 2 + 1];
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if ((j & 1) == 0) cxT128_qp_ldsm_x4(xl2[j >> 1] + xso + (uint32_t)(kg * 2048), bp[0], bp[1], bp[2], bp[3]);
            uint32_t a[MT][4];
            if (kg) deq(a, qb, ps, j);
            else deq(a, qa, ps, j);
            const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (j & 1) cxT128_qp_mma16816(accx[mt], a[mt], b0, b1);
              else cxT128_qp_mma16816(acc[mt][0], a[mt], b0, b1);
            }
            if (kg == 1 && j == 1 && h == 0) codes(qa, cb + (uint32_t)CX_WCHUNK);
          }
        }
      } else {
        uint32_t afr[2][2][MT][4];
        const uint32_t xsth = dx + xo + (uint32_t)(h * 4096);
        const uint32_t dlo = ((xsth >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp >= 2) cxT128_qp_wg_wait1();
          if (kp == 2) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[h * 32 + (mt * 8 + g) * 2 + 1];
          }
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            if (kg) deq(afr[kp & 1][i], qb, ps, j);
            else deq(afr[kp & 1][i], qa, ps, j);
          }
          cxT128_qp_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc = (((uint64_t(64u | (1u << 30)) << 32) | uint64_t(dlo)) + (uint64_t)(uint32_t)((kg * 2048 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) cxT128_qp_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT128_qp_wg_commit();
          if (kp == 2 && h == 0) codes(qa, cb + (uint32_t)CX_WCHUNK);
        }
        cxT128_qp_wg_wait0();
      }
    }
    {
      const uint32_t tb = barc; barc = barn; barn = tb;
      const uint32_t tp = pc; pc = pn; pn = tp ^ 1u;
    }
    wo ^= (uint32_t)CX_DC_WST;
    xo ^= (uint32_t)CX_DC_XST;
  }
  }
  if ((ND >> 1) & 1) phases ^= 3u;  // each DC stage waited an odd number of times (ND = 2): both parities flip
  cxT128_qp_cpwait<0>();
  __syncthreads();
  if constexpr (NT == 1) {
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][0][c] += accx[a][c];
    if (ksp) {
      const float k72 = __int_as_float(0x63800000);  // 2^72, exact
#pragma unroll
      for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          float v = acc[a][0][c];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          acc[a][0][c] = v * k72;
        }
    }
  }
  int claimed = 0;
  if (tid == 0) claimed = atomicAdd(qctr, 1);

  if constexpr (MODE == 0) {
    const float osc = (NT == 1 && m <= 2) ? 4294967296.0f : 1.0f;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
      cxT128_qp_g1_store4(acc[0][nt], acc[1][nt], gsc, g, t, warp, nt, m, out_base, tile, out, osc);
  } else {
    cxT128_qp_g2_store<NT, KS == 4>(acc, wv, rid_s, m, g, t, warp, tile, yf);
    __syncthreads();
  }
  if (tid == 0) *s_next = claimed;
}

template <int MODE, int KS>
__device__ __forceinline__ void cxT128_qp_run_unit(int ntsel, const uint8_t* wbase, const __nv_bfloat16* act,
                                            const int* rows_s, const int* rid_s, int m, int ob, float gsc, int tile,
                                            uint8_t* smem, __nv_bfloat16* out, __nv_bfloat16* yf, int* qctr, int* s_next,
                                            int kbeg, int nchr, int* s_flag, uint32_t bar0, uint32_t& ph,
                                            const __nv_bfloat16* __restrict__ nw, uint32_t m16, uint32_t m64,
                                            int* relp, int relv) {
  switch (ntsel) {
    case 1: cxT128_qp_dcu_gemm_unit<MODE, 1, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 2: cxT128_qp_dcu_gemm_unit<MODE, 2, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 3: cxT128_qp_gemm_unit<MODE, 3, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 4: cxT128_qp_gemm_unit<MODE, 4, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 5: cxT128_qp_gemm_unit<MODE, 5, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 6: cxT128_qp_gemm_unit<MODE, 6, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    case 7: cxT128_qp_gemm_unit<MODE, 7, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
    default: cxT128_qp_gemm_unit<MODE, 8, KS>(wbase, act, rows_s, rid_s, m, ob, gsc, tile, smem, out, yf, qctr, s_next, kbeg, nullptr, nullptr, s_flag, bar0, ph, nw, m16, m64, nchr, relp, relv); break;
  }
}

__device__ __forceinline__ void cxT128_qp_decode(const int4* s_items, int u, int n1, int n2, int hs, int hq, int nfull,
                                            int& g2, int& k4, int& kbeg, int& nchr, int& tile, int& item,
                                            int& gx, int& gy) {
  g2 = u >= n1;
  k4 = u >= nfull;
  const int v = u - nfull;
  int slot = 0;
  kbeg = 0;
  nchr = CX_NCHUNK;
  if (k4) {
    const int vq = 4 * hq;
    if (v < vq) { slot = v >> 2; kbeg = (v & 3) * (CX_NCHUNK / 4); nchr = CX_NCHUNK / 4; }
    else { const int w = v - vq; slot = hq + (w >> 3); kbeg = (w & 7) * (CX_NCHUNK / 8); nchr = CX_NCHUNK / 8; }
  }
  const int pos = k4 ? (n2 - hs + slot) : (g2 ? u - n1 : u);
  const int uu = g2 ? cxT128_qp_alt(pos, n2) : cxT128_qp_alt(pos, n1);
  const int lg = g2 ? 4 : 5;
  const int4 grp = s_items[2 * (uu >> lg) + 1];
  const int local = uu - (grp.x << lg);
  tile = grp.y == 1 ? local : local / grp.y;
  item = grp.x + local - tile * grp.y;
  gx = grp.x;
  gy = grp.y;
}

__device__ __forceinline__ void cxT128_qp_worker(int t, const __nv_bfloat16* yf, const float* tw, const int* ids, int id_start,
                                              __nv_bfloat16* out, int* rtcnt, float* s_wred, int* s_wrdy) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  unsigned live = 0u;
  float wv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int e = ids[t * 8 + s] - id_start;
    const bool lv = e >= 0 && e < 32;
    live |= lv ? (1u << s) : 0u;
    wv[s] = lv ? tw[t * 8 + s] : 0.f;
  }
  const __nv_bfloat16* yb = yf + (size_t)t * 8 * 4096 + tid * 8;
  float acc[2][8];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;
  unsigned pend = live;
  while (pend) {
    if (tid == 0 && (pend & (pend - 1u)) == 0u) {
      const int sl = __ffs(pend) - 1;
      while (cxT128_qp_ld_acquire(rtcnt + t * 8 + sl) < CX_RTGT) __nanosleep(32);
      *s_wrdy = (int)pend;
    } else if (tid == 0) {
      unsigned rdy = 0u;
      while (true) {
        int c[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) c[s] = ((pend >> s) & 1u) ? cxT128_qp_ld_relaxed(rtcnt + t * 8 + s) : 0;
#pragma unroll
        for (int s = 0; s < 8; ++s) rdy |= (((pend >> s) & 1u) && c[s] >= CX_RTGT) ? (1u << s) : 0u;
        if (rdy) break;
        __nanosleep(32);
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      *s_wrdy = (int)rdy;
    }
    __syncthreads();
    unsigned rdy = (unsigned)*s_wrdy;
    pend &= ~rdy;
    while (rdy) {
      const int sa = __ffs(rdy) - 1;
      rdy &= rdy - 1u;
      if (rdy) {
        const int sb = __ffs(rdy) - 1;
        rdy &= rdy - 1u;
        uint4 ra[2], rb[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) ra[j] = __ldcg(reinterpret_cast<const uint4*>(yb + sa * 4096 + j * 2048));
#pragma unroll
        for (int j = 0; j < 2; ++j) rb[j] = __ldcg(reinterpret_cast<const uint4*>(yb + sb * 4096 + j * 2048));
        float va[2][8], vb[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) { cxT128_qp_unpack8(ra[j], va[j]); cxT128_qp_unpack8(rb[j], vb[j]); }
        float qa = 0.f, qb = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) { qa += va[j][i] * va[j][i]; qb += vb[j][i] * vb[j][i]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          qa += __shfl_xor_sync(0xffffffffu, qa, o);
          qb += __shfl_xor_sync(0xffffffffu, qb, o);
        }
        if (lane == 0) { s_wred[warp] = qa; s_wred[8 + warp] = qb; }
        __syncthreads();
        float wa = 0.f, wb = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          if (s == sa) wa = wv[s];
          if (s == sb) wb = wv[s];
        }
        float tota = 0.f, totb = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { tota += s_wred[w]; totb += s_wred[8 + w]; }
        const float ca = wa * rsqrtf(tota * (1.f / 4096.f) + 1e-8f);
        const float cb = wb * rsqrtf(totb * (1.f / 4096.f) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[j][i] += ca * va[j][i] + cb * vb[j][i];
        __syncthreads();
      } else {
        uint4 ra[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) ra[j] = __ldcg(reinterpret_cast<const uint4*>(yb + sa * 4096 + j * 2048));
        float va[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) cxT128_qp_unpack8(ra[j], va[j]);
        float qa = 0.f;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) qa += va[j][i] * va[j][i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qa += __shfl_xor_sync(0xffffffffu, qa, o);
        if (lane == 0) s_wred[warp] = qa;
        __syncthreads();
        float wa = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) if (s == sa) wa = wv[s];
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wred[w];
        const float ca = wa * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[j][i] += ca * va[j][i];
        __syncthreads();
      }
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if ((live >> s) & 1u) rtcnt[t * 8 + s] = 0;
  }
  __nv_bfloat16* op = out + (size_t)t * 4096 + tid * 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[j][0], acc[j][1]);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[j][2], acc[j][3]);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[j][4], acc[j][5]);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(acc[j][6], acc[j][7]);
    uint4 o;
    o.x = *reinterpret_cast<uint32_t*>(&b0);
    o.y = *reinterpret_cast<uint32_t*>(&b1);
    o.z = *reinterpret_cast<uint32_t*>(&b2);
    o.w = *reinterpret_cast<uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(op + j * 2048) = o;
  }
}

__global__ void __launch_bounds__(256, 2)
cxT128_qp_fused_kernel(const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
                  const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
                  const __nv_bfloat16* x, const int* ids, int n, int id_start,
                  __nv_bfloat16* inter, int* meta, int* g1cnt, __nv_bfloat16* yf,
                  const __nv_bfloat16* __restrict__ nw, uint32_t m16, uint32_t m64,
                  const float* tw, __nv_bfloat16* outp, int* rtcnt) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_next, s_flag;
  __shared__ int s_nitems;
  __shared__ int4 s_items[2 * CX_MAX_ITEMS];
  __shared__ unsigned short s_routes[CX_MAXR];
  __shared__ int s_part[8][32];
  __shared__ int s_off[32];
  __shared__ int s_cnt[32];
  __shared__ float s_wred[16];
  __shared__ float s_gs[64];
  __shared__ int s_wrdy;
  __shared__ __align__(8) uint64_t s_bar[CX_STAGES];
  int* rows_s = reinterpret_cast<int*>(smem + CX_STAGES * CX_WCHUNK + CX_STAGES * CX_XSTAGE + 1024);
  int* rid_s = rows_s + CX_TOKMAX;
  int* s_wc = reinterpret_cast<int*>(smem + CX_STAGES * CX_WCHUNK);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(&s_bar[0]);
  cxT128_qp_pdl_wait();  // no-op (plain launch); ids / x are call inputs
  float gsv = 0.f;
  if (tid < 64) gsv = tid < 32 ? gs13[tid] : gs2[tid - 32];
  int ev[CX_KR];
#pragma unroll
  for (int k = 0; k < CX_KR; ++k) {
    const int r = tid + k * 256;
    ev[k] = r < n ? ids[r] : (id_start - 1);
  }
  if (tid >= 64 && tid < 96) {
    const int nl = (n >> 3) * 64;
    for (int li = (int)blockIdx.x + (tid - 64) * (int)gridDim.x; li < nl; li += 32 * (int)gridDim.x)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + (size_t)li * 128));
  }
  int claim0 = 0;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < CX_STAGES; ++s) cxT128_qp_mbar_init(bar0 + 8u * s, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    claim0 = atomicAdd(meta + 1, 1);
  }
  cxT128_qp_pdl_trigger();
  uint32_t phases = 0;
  for (int i = tid; i < CX_NB * 32; i += 256) s_wc[i] = 0;
  if (tid < 32) s_cnt[tid] = 0;
  if (tid < 64) s_gs[tid] = gsv;
#pragma unroll
  for (int k = 0; k < CX_KR; ++k) {
    int e = ev[k] - id_start;
    if (e < 0 || e >= 32) e = -1;
    ev[k] = e;
  }
  if (tid == 0) s_next = claim0;
  __syncthreads();
  int rk[CX_KR];
#pragma unroll
  for (int k = 0; k < CX_KR; ++k) {
    const int b = warp + 8 * k;
    const unsigned mm = __match_any_sync(0xffffffffu, ev[k]);
    rk[k] = __popc(mm & ((1u << lane) - 1u));
    if (ev[k] >= 0 && rk[k] == 0) {
      const int pc = __popc(mm);
      s_wc[b * 32 + ev[k]] = pc;
      atomicAdd(&s_cnt[ev[k]], pc);
    }
  }
  __syncthreads();
  const int hs_cap = (int)(gridDim.x * CX_HS_NUM) / CX_HS_DEN;
  const int he_cap = (int)gridDim.x / CX_HE_DEN;
  auto prologue = [&](const uint8_t* wb, int kb, bool dc) {
    if (tid == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (dc) {
        cxT128_qp_mbar_expect(bar0, CX_DC_WST);
        cxT128_qp_bulk(sw, wb + (size_t)kb * CX_WCHUNK, CX_DC_WST, bar0);
      } else {
#pragma unroll
        for (int st = 0; st < CX_STAGES - 1; ++st) {
          cxT128_qp_mbar_expect(bar0 + 8u * st, CX_WCHUNK);
          cxT128_qp_bulk(sw + st * CX_WCHUNK, wb + (size_t)(kb + st) * CX_WCHUNK, CX_WCHUNK, bar0 + 8u * st);
        }
      }
    }
  };
  if (warp == 0) {
    const unsigned full = 0xffffffffu;
    const int c = s_cnt[lane];
    const int nch = (c + CX_TOKMAX - 1) / CX_TOKMAX;
    // Deterministic expert order (identical in every CTA): count descending, local id ascending. 11-bit count radix
    // (c <= CX_MAXR < 2048), ties broken by the lane mask == the rank of the key (c << 5) | (31 - lane).
    unsigned gt = 0u;
    {
      unsigned eq = full;
#pragma unroll
      for (int bit = 10; bit >= 0; --bit) {
        const bool mb = (c >> bit) & 1;
        const unsigned bb = __ballot_sync(full, mb);
        if (mb) eq &= bb;
        else { gt |= eq & bb; eq &= ~bb; }
      }
      gt |= eq & ((1u << lane) - 1u);
    }
    int i0 = 0, total = 0;
#pragma unroll
    for (int b = 0; b < 5; ++b) {
      const unsigned nb = __ballot_sync(full, (nch >> b) & 1);
      i0 += __popc(nb & gt) << b;
      total += __popc(nb) << b;
    }
    const int msz = cxT128_qp_isz(c, nch);
    // First unit of this CTA (claimed at kernel entry): when it is a G1 unit, decode it straight from the counts
    // (expert = owning lane, tile and token chunk from the item geometry) and issue its weight loads now, before the
    // offset scan and the item / route tables are built; those finish while the loads are in flight.
    const int cl0 = __shfl_sync(full, claim0, 0);
    const int n1f = total * CX_T1;
    if (cl0 < n1f) {
      const int uu = cxT128_qp_alt(cl0, n1f);
      const int ix = uu >> 5;
      const unsigned own = __ballot_sync(full, nch > 0 && ix >= i0 && ix < i0 + nch);
      const int src = __ffs(own) - 1;
      const int gx = __shfl_sync(full, i0, src);
      const int gy = __shfl_sync(full, nch, src);
      const int cs = __shfl_sync(full, c, src);
      const int ms = __shfl_sync(full, msz, src);
      if (lane == 0) {
        const int local = uu - (gx << 5);
        const int tile = gy == 1 ? local : local / gy;
        const int k = local - tile * gy;
        const int m0 = min(cs - k * ms, ms);
        prologue(w13 + (size_t)(src * CX_T1 + tile) * CX_NCHUNK * CX_WCHUNK, 0, m0 <= 16);
      }
    }
    int inc = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(full, inc, o);
      if (lane >= o) inc += v;
    }
    const int off = inc - c;
    s_off[lane] = off;
    for (int k = 0; k < nch; ++k) {
      s_items[2 * (i0 + k)] = make_int4(lane, k * msz, min(c - k * msz, msz), off + k * msz);
      s_items[2 * (i0 + k) + 1] = make_int4(i0, nch, 0, 0);
    }
    if (lane == 0) s_nitems = total;
    __syncwarp();
    if (lane == 0 && cl0 >= n1f) {
      const int n2f = total * CX_T2;
      const int hsf = min(hs_cap, n2f);
      const int hef = min(he_cap, hsf);
      const int nfullf = n1f + n2f - hsf;
      const int nuf = n1f + n2f + 3 * hsf + 4 * hef;
      if (cl0 < nuf) {
        int g2, k4, kbeg, nchr, tile, item, gx, gy;
        cxT128_qp_decode(s_items, cl0, n1f, n2f, hsf, hsf - hef, nfullf, g2, k4, kbeg, nchr, tile, item, gx, gy);
        const int4 it0 = s_items[2 * item];
        const int e = it0.x;
        const int tiles = g2 ? CX_T2 : CX_T1;
        prologue((g2 ? w2 : w13) + (size_t)(e * tiles + tile) * CX_NCHUNK * CX_WCHUNK, kbeg, it0.z <= 16);
      }
    }
  }
  {
    int run = 0;
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int idx = (6 * warp + j) * 32 + lane;
      const int c = s_wc[idx];
      s_wc[idx] = run;
      run += c;
    }
    s_part[warp][lane] = run;
  }
  __syncthreads();
  if (warp == 0) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int v = s_part[w][lane];
      s_part[w][lane] = c;
      c += v;
    }
  }
  __syncthreads();
  const int n_items = s_nitems;
  const int n1 = n_items * CX_T1;
  const int n2 = n_items * CX_T2;
  const int hs4 = min(hs_cap, n2);
  const int he8 = min(he_cap, hs4);
  const int hq = hs4 - he8;
  const int nfull = n1 + n2 - hs4;
  const int nu = n1 + n2 + 3 * hs4 + 4 * he8;
  int u = s_next;
#pragma unroll
  for (int k = 0; k < CX_KR; ++k) {
    const int e = ev[k];
    if (e >= 0) {
      const int b = warp + 8 * k;
      const int pos = s_off[e] + s_part[b / 6][e] + s_wc[b * 32 + e] + rk[k];
      s_routes[pos] = (unsigned short)(tid + k * 256);
    }
  }
  __syncthreads();
  bool first = true;
  // Pending completion release of this thread (threads >= CX_RELW only): counter, amount, G1-or-route flag.
  int* relp = g1cnt;
  int relv = 0;
  bool relg1 = false;
  while (u < nu) {
    int g2, k4, kbeg, nchr, tile, item, gx, gy;
    cxT128_qp_decode(s_items, u, n1, n2, hs4, hq, nfull, g2, k4, kbeg, nchr, tile, item, gx, gy);
    const int4 it = s_items[2 * item];
    const int e = it.x, m = it.z, ob = it.w;
    const int tiles = g2 ? CX_T2 : CX_T1;
    const uint8_t* wbase = (g2 ? w2 : w13) + (size_t)(e * tiles + tile) * CX_NCHUNK * CX_WCHUNK;
    if (!first) prologue(wbase, kbeg, m <= 16);
    first = false;
    const float gsc = s_gs[g2 ? 32 + e : e];
    if (tid < CX_TOKMAX) {
      const int r = tid < m ? (int)s_routes[ob + tid] : -1;
      rid_s[tid] = r;
      rows_s[tid] = tid < m ? (g2 ? (ob + tid) : (r >> 3)) : -1;
    }
    if (g2) {
      // A pending G1 release is never held across this CTA's readiness poll (deadlock freedom): flush it now
      // (release thread, concurrently with the poll threads; its writes precede the previous loop-end barrier).
      if (relv && relg1) {
        __threadfence();
        cxT128_qp_red_addn(relp, relv);
        relv = 0;
      }
      if (tid < CX_NGRP) {
        const int gb = k4 ? (kbeg >> 3) : 0;
        const int ge = k4 ? ((kbeg + nchr - 1) >> 3) : (CX_NGRP - 1);
        if ((tid >= gb && tid <= ge) || (k4 && tid == (tile >> 2))) {  // + the group whose G1 tiles zeroed this split tile's y columns
          const int* cp = g1cnt + item * CX_NGRP + tid;
          while (cxT128_qp_ld_acquire(cp) < CX_GTGT) __nanosleep(64);
        }
      }
      __syncthreads();
    }
    __syncthreads();
    const int ntsel = (m + 7) >> 3;
    if (g2) {
      if (k4) cxT128_qp_run_unit<1, 4>(ntsel, wbase, inter, rows_s, rid_s, m, ob, gsc, tile, smem, inter, yf, meta + 1, &s_next, kbeg, nchr, &s_flag, bar0, phases, nw, m16, m64, relp, relv);
      else cxT128_qp_run_unit<1, 0>(ntsel, wbase, inter, rows_s, rid_s, m, ob, gsc, tile, smem, inter, yf, meta + 1, &s_next, 0, CX_NCHUNK, &s_flag, bar0, phases, nw, m16, m64, relp, relv);
      relv = 0;
      // record this unit's route releases (executed in the next unit or by the final flush)
      if (tid >= CX_RELW && tid - CX_RELW < m) {
        relp = rtcnt + rid_s[tid - CX_RELW];
        relv = k4 ? nchr : CX_NCHUNK;
        relg1 = false;
      }
    } else {
      const int gi = gx * CX_T2 + (tile >> 1) * gy + (item - gx);
      if (cxT128_qp_alt_inv(gi, n2) >= n2 - hs4) {
        uint4* yb = reinterpret_cast<uint4*>(yf + tile * 128);
        for (int i = tid; i < m * 16; i += 256) {
          const int r = i >> 4, s = i & 15;
          yb[(size_t)rid_s[r] * 512 + s] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cxT128_qp_run_unit<0, 0>(ntsel, wbase, x, rows_s, rid_s, m, ob, gsc, tile, smem, inter, yf, meta + 1, &s_next, 0, CX_NCHUNK, &s_flag, bar0, phases, nw, m16, m64, relp, relv);
      relv = 0;
      __syncthreads();  // all inter / y-zero stores of this unit precede the (deferred) release
      if (tid == CX_RELW) {
        relp = g1cnt + item * CX_NGRP + (tile >> 3);
        relv = 1;
        relg1 = true;
      }
    }
    __syncthreads();
    u = s_next;
  }
  // flush the last pending release before this CTA waits in a token worker
  if (relv) {
    __threadfence();
    cxT128_qp_red_addn(relp, relv);
    relv = 0;
  }
  const int wt = u - nu;
  int xo = 0;
  if (tid == 0) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    xo = cxT128_qp_atom_addn(meta + 2, 1);
  }
  if (wt < (n >> 3)) cxT128_qp_worker(wt, yf, tw, ids, id_start, outp, rtcnt, s_wred, &s_wrdy);
  if (tid == 0 && xo == (int)gridDim.x - 1) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    meta[1] = 0;
    for (int i = 0; i < CX_MAX_ITEMS; ++i) reinterpret_cast<int4*>(g1cnt)[i] = make_int4(0, 0, 0, 0);
    meta[2] = 0;
  }
}

static bool cxT128_qp_attr_set = false;
static int cxT128_qp_num_sms = 132;

void cxT128_qp_run(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor gs13,
                torch::Tensor w2, torch::Tensor gs2, torch::Tensor meta, torch::Tensor g1cnt,
                torch::Tensor inter, torch::Tensor yf, torch::Tensor tw, torch::Tensor nw,
                torch::Tensor rtcnt, torch::Tensor out, int64_t id_start, int64_t m16, int64_t m64) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int n = (int)ids.numel();
  TORCH_CHECK(n <= CX_MAXR, "cxT128_qp path supports T <= 192");
  TORCH_CHECK(rtcnt.numel() >= n, "cxT128_qp needs one route counter per route");
  TORCH_CHECK(g1cnt.numel() >= CX_MAX_ITEMS * CX_NGRP, "cxT128_qp needs 4 G1 group counters per item");
  if (!cxT128_qp_attr_set) {
    cudaFuncSetAttribute(cxT128_qp_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, CX_SMEM_BYTES);
    int dev; cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cxT128_qp_num_sms, cudaDevAttrMultiProcessorCount, dev);
    cxT128_qp_attr_set = true;
  }
  const int grid = cxT128_qp_num_sms * 2;
  TORCH_CHECK(grid >= (int)x.size(0), "cxT128_qp fold: every token needs an overshoot ticket (grid >= T)");
  cxT128_qp_fused_kernel<<<grid, 256, CX_SMEM_BYTES, stream>>>(
      (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr<float>(),
      (const uint8_t*)w2.data_ptr(), (const float*)gs2.data_ptr<float>(),
      (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(), n, (int)id_start,
      (__nv_bfloat16*)inter.data_ptr(), meta.data_ptr<int>(), g1cnt.data_ptr<int>(),
      (__nv_bfloat16*)yf.data_ptr(), (const __nv_bfloat16*)nw.data_ptr(), (uint32_t)m16, (uint32_t)m64,
      (const float*)tw.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), rtcnt.data_ptr<int>());
}
"""

cxT128_qp_CPP__T128 = r"""
#include <torch/extension.h>
void cxT128_qp_run(torch::Tensor x, torch::Tensor ids, torch::Tensor w13, torch::Tensor gs13,
                torch::Tensor w2, torch::Tensor gs2, torch::Tensor meta, torch::Tensor g1cnt,
                torch::Tensor inter, torch::Tensor yf, torch::Tensor tw, torch::Tensor nw,
                torch::Tensor rtcnt, torch::Tensor out, int64_t id_start, int64_t m16, int64_t m64);
"""

cxT128_qp_HOLD__T128 = [None]


def cxT128_qp_ext__T128():
    if cxT128_qp_HOLD__T128[0] is None:
        from torch.utils.cpp_extension import load_inline
        src = cxT128_qp_HEAD__T128 + cxT128_qp_wg_src__T128() + cxT128_qp_BODY__T128
        cxT128_qp_HOLD__T128[0] = load_inline(
            name="cxT128_t128_qp_firstissue_v1_h78535995", cpp_sources=cxT128_qp_CPP__T128, cuda_sources=src,
            functions=["cxT128_qp_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False)
    return cxT128_qp_HOLD__T128[0]


def cand_prepare_T128(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    t = cxT128_qp_torch__T128
    cx = state.setdefault("cxT128", {})
    if not state.get("large_ok", False) or "large" not in state:
        cx["qp"] = {"ok": False}
        return state
    dev = weights["w13"].device
    base = state.get("cxT128", {}).get("qd")
    if base is not None and base.get("ok", False):
        # zero-at-rest counters of the current T128 section (each call restores them): no new workspace
        meta, g1cnt, rtcnt, pnw = base["meta"], base["g1cnt"], base["rtcnt"], base["pnw"]
    else:
        meta = t.zeros(4, dtype=t.int32, device=dev)
        g1cnt = t.zeros(256, dtype=t.int32, device=dev)
        rtcnt = t.zeros(1536, dtype=t.int32, device=dev)
        pnw = weights["post_norm_w"].to(t.bfloat16).contiguous()
    cx["qp"] = {"ok": True, "meta": meta, "g1cnt": g1cnt, "rtcnt": rtcnt, "pnw": pnw, "ext": cxT128_qp_ext__T128()}
    t.cuda.synchronize()
    return state


def cand_run_T128(data, state):
    if "cxT128" not in state or not _cx_s1_ok(state["cxT128"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    t = cxT128_qp_torch__T128
    C = state.get("cxT128", {}).get("qp")
    if C is None or not C.get("ok", False) or "large" not in state:
        raise RuntimeError("cxT128_qp path needs the MOE_LARGE packing (positive normal E4M3 block scales)")
    cfg = data["config"]
    start, count = int(cfg["local_start"]), int(cfg["local_count"])
    if count != 32:
        raise ValueError("cxT128_qp path requires 32 local experts")
    L = state["large"]
    x = data["hidden_states"].contiguous()
    T = x.shape[0]
    if T > 192:
        raise ValueError("cxT128_qp path supports T <= 192")
    n = T * 8
    dev = x.device
    ids = data["topk_ids"]
    if ids.dtype != t.int32:
        ids = ids.to(t.int32)
    ids = ids.contiguous()
    tw = data["topk_weights"]
    if tw.dtype != t.float32:
        tw = tw.float()
    tw = tw.contiguous()
    sl = slice(start, start + 32)
    inter = t.empty((n, 4096), dtype=t.bfloat16, device=dev)
    yf = t.empty((n, 4096), dtype=t.bfloat16, device=dev)
    out = t.empty((T, 4096), dtype=t.bfloat16, device=dev)
    C["ext"].cxT128_qp_run(x, ids, L["w13"][sl], L["gs13"][sl], L["w2"][sl], L["gs2"][sl],
                       C["meta"], C["g1cnt"], inter, yf, tw, C["pnw"], C["rtcnt"], out, start, 16, 64)
    return out
# ==== CX T33-192 cxT128_qp END ====

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 33 and r[1] == 192)]
_IID_ROUTES.insert(0, (33, 192, cand_prepare_T128, cand_run_T128, True))
# ==== IID T128 END ====


# ==== IID T32 BEGIN ====
import torch as cxT32_n_torch__T32
import triton as cxT32_n_triton__T32
import triton.language as cxT32_n_tl__T32


@cxT32_n_triton__T32.jit
def cxT32_n_pack_pnw__T32(cxT32_src, cxT32_dst, cxT32_B: cxT32_n_tl__T32.constexpr):
    cxT32_i = cxT32_n_tl__T32.program_id(0) * cxT32_B + cxT32_n_tl__T32.arange(0, cxT32_B)
    cxT32_tile = cxT32_i // 256
    cxT32_w = (cxT32_i % 256) // 32
    cxT32_g = (cxT32_i // 4) % 8
    cxT32_mt = (cxT32_i // 2) % 2
    cxT32_h = cxT32_i % 2
    cxT32_row = cxT32_tile * 256 + cxT32_mt * 128 + cxT32_w * 16 + cxT32_g + cxT32_h * 8
    cxT32_v = cxT32_n_tl__T32.load(cxT32_src + cxT32_row, cxT32_i < 4096, 0)
    cxT32_n_tl__T32.store(cxT32_dst + cxT32_i, cxT32_v, cxT32_i < 4096)


cxT32_n_CUDA__T32 = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define cxT32_n_KC 128
#define cxT32_n_NCHUNK 32
#define cxT32_n_WCHUNK 18432
#define cxT32_n_CODEB 16384
#define cxT32_n_HW 9216
#define cxT32_n_TOKMAX 32
#define cxT32_n_NTH 128
#define cxT32_n_KSN 8
#define cxT32_n_NL4 3
#define cxT32_n_NL8 1
#define cxT32_n_NGRP 8
#define cxT32_n_GTGT 8
#define cxT32_n_SMEM 54272

__device__ __forceinline__ void cxT32_n_cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ int cxT32_n_claim(int* p) {
  int r;
  asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], 2147483647;\n"
               : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void cxT32_n_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cxT32_n_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void cxT32_n_pdl_wait() {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

// Quad reciprocal, with the incumbent's BF16 gate/up rounding points retained.
// d_i in [1, 1+exp(20)]: the four-way product is <= 5.6e34, finite,
// and its reciprocal is >= 1.8e-35, normal. Padding gives d_i=2.
// Reciprocal reconstruction contributes approximately <= 4 ulp FP32.
// For g < -20, the clamp changes SiLU by <= 2.07e-9 * |g*u|.
// Thus a large negative gate cannot overflow a shared denominator or
// underflow its reciprocal and contaminate another token.
__device__ __forceinline__ void cxT32_n_silu4(
    const float* ga, const float* ua, float gsc, float* v) {
  float gt[4], up[4], d[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gt[i] = __bfloat162float(__float2bfloat16_rn(ga[i] * gsc));
    up[i] = __bfloat162float(__float2bfloat16_rn(ua[i] * gsc));
    d[i] = 1.f + __expf(fminf(-gt[i], 20.f));
  }
  const float p02 = d[0] * d[2], p13 = d[1] * d[3];
  const float rq = __frcp_rn(p02 * p13);
  const float r02 = p13 * rq, r13 = p02 * rq;
  v[0] = gt[0] * (d[2] * r02) * up[0];
  v[2] = gt[2] * (d[0] * r02) * up[2];
  v[1] = gt[1] * (d[3] * r13) * up[1];
  v[3] = gt[3] * (d[1] * r13) * up[3];
}
__device__ __forceinline__ int cxT32_n_ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cxT32_n_red_add(int* p) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n"
               :: "l"(p) : "memory");
}
__device__ __forceinline__ void cxT32_n_red_addn(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"
               :: "l"(p), "r"(v) : "memory");
}
// Four elements of ONE route's split-K expert output; never a route sum.
__device__ __forceinline__ void cxT32_n_red2v(
    __nv_bfloat16* p, const uint32_t (&v)[2]) {
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1,%2};\n"
               :: "l"(p), "r"(v[0]), "r"(v[1]) : "memory");
}
__device__ __forceinline__ uint2 cxT32_n_load_pw(const __nv_bfloat16* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void cxT32_n_decode_pw(
    uint2 p, float scale, float (&pw)[2][2]) {
  const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&p.x);
  const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&p.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  pw[0][0] = scale * (1.f + f0.x);
  pw[0][1] = scale * (1.f + f0.y);
  pw[1][0] = scale * (1.f + f1.x);
  pw[1][1] = scale * (1.f + f1.y);
}
__device__ __forceinline__ void cxT32_n_unpack8(const uint4& r, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(p[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}
__device__ __forceinline__ void cxT32_n_lds4(uint32_t addr, uint4& v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr) : "memory");
}
__device__ __forceinline__ unsigned short cxT32_n_lds16(uint32_t addr) {
  unsigned short v;
  asm volatile("ld.shared.b16 %0, [%1];"
               : "=h"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void cxT32_n_e4m3x2_f32(
    unsigned short s, float& f0, float& f1) {
  asm("{ .reg .b32 p; .reg .b16 l, h; cvt.rn.f16x2.e4m3x2 p, %2; "
      "mov.b32 {l, h}, p; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }"
      : "=f"(f0), "=f"(f1) : "h"(s));
}
__device__ __forceinline__ void cxT32_n_sts4(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint32_t cxT32_n_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t cxT32_n_bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; "
      "mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT32_n_bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; "
      "mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t cxT32_n_prmt(
    uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void cxT32_n_mma16816(
    float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cxT32_n_mma0(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}
__device__ __forceinline__ void cxT32_n_ldsm_x4(
    uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
template <int OFF>
__device__ __forceinline__ void cxT32_n_ldsm_x4o(
    uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+%5];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr), "n"(OFF));
}
// Unchanged candA decoder; no code/scale repack.
__device__ __forceinline__ void cxT32_n_dq_sp(
    uint32_t q, uint32_t sp, uint32_t* a) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = (q & 0x10381038u) * 8u;
  const uint32_t r2 = s5u & 0x81C081C0u;
  const uint32_t r3 = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
  a[0] = cxT32_n_bmul2_lo(r0, sp);
  a[1] = cxT32_n_bmul2_hi(r1, sp);
  a[2] = cxT32_n_bmul2_lo(r2, sp);
  a[3] = cxT32_n_bmul2_hi(r3, sp);
}
__device__ __forceinline__ void cxT32_n_dqr(uint32_t q, uint32_t* a) {
  const uint32_t s5u = __funnelshift_r(q, q, 10);
  a[0] = q & 0x81C081C0u;
  a[1] = (q & 0x10381038u) * 8u;
  a[2] = s5u & 0x81C081C0u;
  a[3] = ((s5u & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
}
__device__ __forceinline__ void cxT32_n_scale_conv(
    const uint8_t* wst, uint4* sbuf, int warp, int lane, uint32_t m16) {
  const uint32_t* src = reinterpret_cast<const uint32_t*>(
      wst + 8192 + ((warp * 2 + (lane >> 4)) * 8 +
      ((lane >> 1) & 7)) * 16 + (lane & 1) * 4);
  const uint32_t wa = src[0], wb = src[2];
  uint4 pr;
  pr.x = cxT32_n_prmt(wa, wb, 0xC480u) * m16 + 0x70007000u;
  pr.y = cxT32_n_prmt(wa, wb, 0xD591u) * m16 + 0x70007000u;
  pr.z = cxT32_n_prmt(wa, wb, 0xE6A2u) * m16 + 0x70007000u;
  pr.w = cxT32_n_prmt(wa, wb, 0xF7B3u) * m16 + 0x70007000u;
  sbuf[lane] = pr;
}
__device__ __forceinline__ uint32_t cxT32_n_u4c(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ void cxT32_n_wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void cxT32_n_wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void cxT32_n_wg_wait0() {
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
__device__ __forceinline__ void cxT32_n_wg_wait1() {
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
template <int NT>
__device__ __forceinline__ void cxT32_n_wg_mma(
    float* c, const uint32_t* a, uint64_t desc) {
  if constexpr (NT == 2) {
    asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 3) {
    asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, "
      "{%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
        "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
  if constexpr (NT == 4) {
    asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, 1, 0; "
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
        "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
        "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
        "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
  }
}
__device__ __forceinline__ uint32_t cxT32_n_ss(int m) {
  const int nt = m <= 8 ? 1 : (m <= 16 ? 2 : (m <= 24 ? 3 : 4));
  return (uint32_t)(cxT32_n_HW + nt * 2048);
}
__device__ __forceinline__ int cxT32_n_npre(int m) {
  return m <= 16 ? 3 : 2;
}
__device__ __forceinline__ void cxT32_n_load_w(
    uint32_t sbase, uint32_t ss, const uint8_t* tb,
    int h, int c, int st, int tid) {
  const uint8_t* src = tb + (size_t)c * cxT32_n_WCHUNK;
  const uint32_t dst = sbase + (uint32_t)st * ss;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * cxT32_n_NTH;
    cxT32_n_cp16(dst + idx * 16, src + h * 8192 + idx * 16, 16);
  }
  if (tid < 64)
    cxT32_n_cp16(dst + 8192 + tid * 16,
              src + cxT32_n_CODEB + h * 1024 + tid * 16, 16);
}
__device__ __forceinline__ void cxT32_n_load_w64(
    uint32_t sbase, uint32_t ss, const uint8_t* tb,
    int h, int c, int st, int pt) {
  const uint8_t* src = tb + (size_t)c * cxT32_n_WCHUNK;
  const uint32_t dst = sbase + (uint32_t)st * ss;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = pt + i * 64;
    cxT32_n_cp16(dst + idx * 16, src + h * 8192 + idx * 16, 16);
  }
  cxT32_n_cp16(dst + 8192 + pt * 16,
            src + cxT32_n_CODEB + h * 1024 + pt * 16, 16);
}

template <int MODE, int NT, int NCT, int PM>
__device__ __forceinline__ void cxT32_n_unit(
    const uint8_t* tb, int h, int c0, const __nv_bfloat16* act,
    const int* rows_s, const int* rid_s, const int m, int ob, float gsc,
    int tile, uint8_t* smem, __nv_bfloat16* inter, __nv_bfloat16* ybf,
    const __nv_bfloat16* pnw, int* qctr, int* s_unit,
    uint32_t m16, uint32_t m64, uint32_t m20, int ncr) {
  constexpr bool POST = PM != 0;
  static_assert(!POST || NT == 1, "k-spread paths are n8");
  const int NC = NCT ? NCT : ncr;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int W = h * 4 + warp;
  constexpr int S = NT <= 2 ? 4 : 3;
  constexpr bool WG = NT >= 2;
  constexpr int ROWS = NT * 8;
  constexpr int XST = ROWS * 256;
  constexpr uint32_t SS = cxT32_n_HW + XST;
  constexpr uint32_t SLAST = (uint32_t)(S - 1) * SS;
  constexpr int MT = 2;
  constexpr int XL = PM == 1 ? 16 : 32;
  constexpr uint32_t TOKROWS = PM == 1 ? 0x022u : 0x8A2u;
  constexpr bool PWE = MODE == 1 && NT == 1;
  static_assert(SS % 1024 == 0, "X slices stay aligned");
  static_assert(S * SS + 1024 <= cxT32_n_SMEM, "smem budget");
  static_assert(NCT == 0 || NCT >= S - 1, "prologue within unit");
  static_assert(!POST || XST >= 13 * 128, "POST rows fit");

  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sb = (sw + 1023u) & ~1023u;
  uint8_t* wgb = smem + (sb - sw);
  const uint32_t sxb = sb + cxT32_n_HW;
  uint2 pwr = make_uint2(0u, 0u);
  if constexpr (PWE)
    pwr = cxT32_n_load_pw(pnw + tile * 256 + W * 32 + g * 4);

  float acc[MT][NT][4];
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  constexpr int NSEG = ROWS / 8;
  uint32_t xdst0;
  if constexpr (POST) {
    const int xr = (tid >> 4) & 1, xkg = (tid >> 3) & 1;
    xdst0 = (uint32_t)((1 + 4 * xkg + 6 * xr) * 128 +
                      (((tid & 7) ^ (2 * xkg + xr)) << 4));
  } else {
    xdst0 = (uint32_t)((tid >> 4) * 128 +
                      (((tid & 7) ^ ((tid >> 4) & 7)) << 4) +
                      ((tid & 8) ? ROWS * 128 : 0));
  }
  const uint32_t xd0 = sxb + xdst0;
  int xoff[NSEG];
  unsigned okm = 0u;
#pragma unroll
  for (int k = 0; k < NSEG; ++k) {
    const int r = (tid >> 4) + 8 * k;
    const int row = rows_s[r];
    if (row >= 0) okm |= 1u << k;
    xoff[k] = (row >= 0 ? row * 4096 + (tid & 15) * 8 : 0)
              + c0 * cxT32_n_KC;
  }
  const bool xload = !POST || tid < XL;
  auto load_x = [&](uint32_t so) {
    const uint32_t xdst = xd0 + so;
    if (xload) {
#pragma unroll
      for (int k = 0; k < NSEG; ++k)
        cxT32_n_cp16(xdst + k * 8 * 128, act + xoff[k],
                  ((okm >> k) & 1u) ? 16 : 0);
    }
#pragma unroll
    for (int k = 0; k < NSEG; ++k) xoff[k] += cxT32_n_KC;
  };
  const uint8_t* wnext = tb + (size_t)(c0 + S - 1) * cxT32_n_WCHUNK
                        + h * 8192 + tid * 16;
  const int soff = cxT32_n_CODEB - h * 7168;
  const uint32_t wd0 = sb + tid * 16;
  auto issue_w = [&](const uint8_t* p, uint32_t so) {
    const uint32_t d = wd0 + so;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cxT32_n_cp16(d + i * 2048, p + i * 2048, 16);
    if (tid < 64) cxT32_n_cp16(d + 8192, p + soff, 16);
  };
  if constexpr (POST) {
    if (tid < 104) {
      const int zr = tid >> 3;
      if (((TOKROWS >> zr) & 1u) == 0u) {
        const uint32_t za = sxb + (uint32_t)(zr * 128 + (tid & 7) * 16);
#pragma unroll
        for (int s = 0; s < S; ++s)
          cxT32_n_sts4(za + (uint32_t)s * SS, make_uint4(0u, 0u, 0u, 0u));
      }
    }
  }
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    load_x((uint32_t)s * SS);
    cxT32_n_commit();
  }

  uint32_t pA = 0u;
  if constexpr (POST) {
    const int n = lane & 7, kh = (lane >> 3) & 1, hi = lane >> 4;
    const int s = (hi << 1) | kh;
    const int p0 = n >> 1, kg0 = p0 >> 1;
    const int c = PM == 2 ? (n & 1) : 0;
    const bool match = PM == 2 || ((n & 1) == hi);
    const int trow = 1 + 4 * kg0 + 6 * c;
    const int sg = s ^ (4 * (p0 & 1)) ^ (2 * kg0 + c);
    pA = match ? sxb + (uint32_t)((trow - p0) * 128 + sg * 16)
               : sxb + (uint32_t)(8 * 128 + (s ^ 1) * 16);
  }
  const uint32_t cthr = sb + (uint32_t)(warp * 2048 + lane * 16);
  const uint32_t h1thr = sb + 8192u +
                        (uint32_t)((warp * MT * 8 + g) * 16 + 2 * t);
  const uint32_t xb1 = sxb + (uint32_t)((lane & 7) * 128 +
                      ((((lane >> 3) & 3) ^ (lane & 7)) << 4));

  uint32_t so = 0u, lo = SLAST;
  for (int c = 0; c < NC; ++c) {
    cxT32_n_wait<S - 2>();
    if constexpr (POST && MODE == 0) {
      if (tid < XL) {
        const uint32_t pa = xd0 + so;
        uint4 v;
        cxT32_n_lds4(pa, v);
        v.x = cxT32_n_bmul2(v.x, 0x4F804F80u);
        v.y = cxT32_n_bmul2(v.y, 0x4F804F80u);
        v.z = cxT32_n_bmul2(v.z, 0x4F804F80u);
        v.w = cxT32_n_bmul2(v.w, 0x4F804F80u);
        cxT32_n_sts4(pa, v);
      }
    }
    __syncthreads();
    if constexpr (WG)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    {
      if (c + S - 1 < NC) {
        issue_w(wnext, lo);
        wnext += cxT32_n_WCHUNK;
        load_x(lo);
      }
      cxT32_n_commit();
    }
    uint8_t* wst = wgb + so;
    const uint32_t xst = sxb + so;
    uint4 q[MT];
    if constexpr (POST) {
      unsigned short h0[MT], h8[MT];
      const uint32_t h1a = h1thr + so;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        h0[mt] = cxT32_n_lds16(h1a + (uint32_t)(mt * 128));
        h8[mt] = cxT32_n_lds16(h1a + (uint32_t)(mt * 128 + 8));
      }
      const uint32_t cso = cthr + so, pab = pA + so;
      float dE[MT][4], dO[MT][4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int kg = p >> 1;
        if ((p & 1) == 0) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            cxT32_n_lds4(cso + (uint32_t)((mt * 2 + kg) * 512), q[mt]);
        }
        uint32_t bb[4];
        if (p == 0) cxT32_n_ldsm_x4o<0>(pab, bb);
        else if (p == 1) cxT32_n_ldsm_x4o<128>(pab, bb);
        else if (p == 2) cxT32_n_ldsm_x4o<256>(pab, bb);
        else cxT32_n_ldsm_x4o<384>(pab, bb);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t a[MT][4];
          const int j = (p & 1) * 2 + i;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            cxT32_n_dqr(cxT32_n_u4c(q[mt], j), a[mt]);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if constexpr (PM == 1) {
              if (p == 0 && i == 0)
                cxT32_n_mma0(dE[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
              else
                cxT32_n_mma16816(dE[mt], a[mt], bb[2 * i], bb[2 * i + 1]);
            } else {
              float* dd = i ? dO[mt] : dE[mt];
              if (p == 0)
                cxT32_n_mma0(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
              else
                cxT32_n_mma16816(dd, a[mt], bb[2 * i], bb[2 * i + 1]);
            }
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float fa0, fa1, fb0, fb1;
        cxT32_n_e4m3x2_f32(h0[mt], fa0, fa1);
        cxT32_n_e4m3x2_f32(h8[mt], fb0, fb1);
        if constexpr (PM == 1) {
          acc[mt][0][0] = fmaf(dE[mt][1], fa1,
                                  fmaf(dE[mt][0], fa0, acc[mt][0][0]));
          acc[mt][0][2] = fmaf(dE[mt][3], fb1,
                                  fmaf(dE[mt][2], fb0, acc[mt][0][2]));
        } else {
          acc[mt][0][0] = fmaf(dO[mt][0], fa1,
                                  fmaf(dE[mt][0], fa0, acc[mt][0][0]));
          acc[mt][0][1] = fmaf(dO[mt][1], fa1,
                                  fmaf(dE[mt][1], fa0, acc[mt][0][1]));
          acc[mt][0][2] = fmaf(dO[mt][2], fb1,
                                  fmaf(dE[mt][2], fb0, acc[mt][0][2]));
          acc[mt][0][3] = fmaf(dO[mt][3], fb1,
                                  fmaf(dE[mt][3], fb0, acc[mt][0][3]));
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        q[mt] = *reinterpret_cast<const uint4*>(
            wst + (((warp * MT + mt) * 2) * 32 + lane) * 16);
      uint4* sbuf = reinterpret_cast<uint4*>(wst + warp * 2048);
      __syncwarp();
      cxT32_n_scale_conv(wst, sbuf, warp, lane, m16);
      __syncwarp();
      uint4 ps[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ps[mt] = sbuf[mt * 16 + g * 2];
      if constexpr (WG) {
        uint32_t afr[2][2][MT][4];
        const uint32_t dlo = ((xst >> 4) & 0x3FFFu) | (1u << 16);
#pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
          const int kg = kp >> 1;
          if (kp == 2) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              q[mt] = *reinterpret_cast<const uint4*>(
                  wst + (((warp * MT + mt) * 2 + 1) * 32 + lane) * 16);
              ps[mt] = sbuf[mt * 16 + g * 2 + 1];
            }
          }
          if (kp >= 2) cxT32_n_wg_wait1();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              cxT32_n_dq_sp(cxT32_n_u4c(q[mt], j), cxT32_n_u4c(ps[mt], j),
                         afr[kp & 1][i][mt]);
          }
          cxT32_n_wg_fence();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int j = (kp & 1) * 2 + i;
            const uint64_t desc =
                (uint64_t(64u | (1u << 30)) << 32) |
                uint64_t(dlo + (uint32_t)((kg * ROWS * 128 + j * 32) >> 4));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              cxT32_n_wg_mma<NT>(&acc[mt][0][0], afr[kp & 1][i][mt], desc);
          }
          cxT32_n_wg_commit();
        }
        cxT32_n_wg_wait0();
      } else {
        const uint32_t xb = xb1 + so;
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
          if (kg == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              q[mt] = *reinterpret_cast<const uint4*>(
                  wst + (((warp * MT + mt) * 2 + 1) * 32 + lane) * 16);
              ps[mt] = sbuf[mt * 16 + g * 2 + 1];
            }
          }
          uint32_t bp[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if ((j & 1) == 0)
              cxT32_n_ldsm_x4((xb ^ (uint32_t)((j >> 1) << 6)) +
                          (uint32_t)(kg * ROWS * 128), bp);
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              cxT32_n_dq_sp(cxT32_n_u4c(q[mt], j), cxT32_n_u4c(ps[mt], j), a[mt]);
            const uint32_t b0 = bp[(j & 1) * 2], b1 = bp[(j & 1) * 2 + 1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
              cxT32_n_mma16816(acc[mt][0], a[mt], b0, b1);
          }
        }
      }
    }
    so = so == SLAST ? 0u : so + SS;
    lo = lo == SLAST ? 0u : lo + SS;
  }
  if constexpr (MODE == 1 && !PWE)
    pwr = cxT32_n_load_pw(pnw + tile * 256 + W * 32 + g * 4);
  cxT32_n_wait<0>();
  __syncthreads();
  if constexpr (POST) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (PM == 2 || (i & 1) == 0) {
          float v = acc[mt][0][i];
          v += __shfl_xor_sync(0xffffffffu, v, 1);
          v += __shfl_xor_sync(0xffffffffu, v, 2);
          acc[mt][0][i] = v;
        }
      }
  }
  int claimed = 0;
  if (tid == 0) claimed = cxT32_n_claim(qctr);
  const float gse = POST ? gsc * __int_as_float(0x63800000) : gsc;

  if constexpr (MODE == 0) {
    const int od = g & 1;
    constexpr float osc = POST ? 4294967296.f : 1.f;
    const int rp = W * 16 + (g & ~1);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      float v[4];
      cxT32_n_silu4(acc[0][nt], acc[1][nt], gse, v);
      const int tok = nt * 8 + 2 * t + od;
      __nv_bfloat16* ip = inter + (size_t)(ob + tok) * 4096 + tile * 128 + rp;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float a0 = v[hh * 2] * osc, a1 = v[hh * 2 + 1] * osc;
        const float send = od ? a0 : a1;
        const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
        const __nv_bfloat162 pr = od ? __floats2bfloat162_rn(recv, a1)
                                    : __floats2bfloat162_rn(a0, recv);
        if (tok < m) *reinterpret_cast<__nv_bfloat162*>(ip + 8 * hh) = pr;
      }
    }
  } else {
    float pw[MT][2];
    cxT32_n_decode_pw(pwr, gse, pw);
    const uint32_t pofs = (uint32_t)(tile * 256 + W * 32 + g * 4);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int tok = nt * 8 + 2 * t + cc;
        if (tok < m) {
          uint32_t pk[2];
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const __nv_bfloat162 pr = __floats2bfloat162_rn(
                acc[mt][nt][cc] * pw[mt][0],
                acc[mt][nt][2 + cc] * pw[mt][1]);
            pk[mt] = *reinterpret_cast<const uint32_t*>(&pr);
          }
          cxT32_n_red2v(ybf + (size_t)rid_s[tok] * 4096 + pofs, pk);
        }
      }
    }
  }
  if (tid == 0) *s_unit = claimed;
}

template <int MODE, int NCT>
__device__ __forceinline__ void cxT32_n_run_unit(
    const uint8_t* tb, int h, int c0, const __nv_bfloat16* act,
    const int* rows_s, const int* rid_s, int m, int ob, float gsc, int tile,
    uint8_t* smem, __nv_bfloat16* inter, __nv_bfloat16* ybf,
    const __nv_bfloat16* pnw, int* qctr, int* s_unit,
    uint32_t m16, uint32_t m64, uint32_t m20, int ncr) {
  if (m == 1)
    cxT32_n_unit<MODE, 1, NCT, 1>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
  else if (m <= 2)
    cxT32_n_unit<MODE, 1, NCT, 2>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
  else if (m <= 8)
    cxT32_n_unit<MODE, 1, NCT, 0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
  else if (m <= 16)
    cxT32_n_unit<MODE, 2, NCT, 0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
  else if (m <= 24)
    cxT32_n_unit<MODE, 3, NCT, 0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
  else
    cxT32_n_unit<MODE, 4, NCT, 0>(tb,h,c0,act,rows_s,rid_s,m,ob,gsc,tile,
        smem,inter,ybf,pnw,qctr,s_unit,m16,m64,m20,ncr);
}
__device__ __forceinline__ int cxT32_n_atom_addn(int* p, int v) {
  int r;
  asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ int cxT32_n_ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
               : "=r"(v) : "l"(p) : "memory");
  return v;
}

// The fold's critical path, rather than the saturated G1 stream, is changed:
// one distributed routing/weight read per warp, shuffle-selected FP32 gate
// weight, and four independent eight-term FP32 square accumulators.
// All three incumbent worker CTA barriers remain at their original points.
__device__ __forceinline__ void cxT32_n_worker(
    int t, const __nv_bfloat16* ybf, const float* tw, const int* ids,
    int id_start, __nv_bfloat16* out, int* rtcnt, int* sbuf) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const unsigned full = 0xffffffffu;
  float* s_red = reinterpret_cast<float*>(sbuf);
  int* s_rdy = sbuf + 8;

  const int e = lane < 8 ? ids[t * 8 + lane] - id_start : -1;
  const bool lv = lane < 8 && e >= 0 && e < 32;
  const unsigned live = __ballot_sync(full, lv);
  const float my_weight = lv ? tw[t * 8 + lane] : 0.f;

  const __nv_bfloat16* yb = ybf + (size_t)t * 8 * 4096 + tid * 8;
  float acc[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[j][i] = 0.f;

  unsigned pend = live;
  while (pend) {
    if (tid == 0 && (pend & (pend - 1u)) == 0u) {
      const int sl = __ffs(pend) - 1;
      while (cxT32_n_ld_acquire(rtcnt + t * 8 + sl) < 1024) __nanosleep(32);
      *s_rdy = (int)pend;
    } else if (tid == 0) {
      unsigned rdy = 0u;
      while (true) {
        int c[8];
#pragma unroll
        for (int s = 0; s < 8; ++s)
          c[s] = ((pend >> s) & 1u)
              ? cxT32_n_ld_relaxed(rtcnt + t * 8 + s) : 0;
#pragma unroll
        for (int s = 0; s < 8; ++s)
          rdy |= (((pend >> s) & 1u) && c[s] >= 1024) ? (1u << s) : 0u;
        if (rdy) break;
        __nanosleep(32);
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      *s_rdy = (int)rdy;
    }
    __syncthreads();
    unsigned rdy = (unsigned)*s_rdy;
    pend &= ~rdy;
    while (rdy) {
      const int sa = __ffs(rdy) - 1;
      rdy &= rdy - 1u;
      const float wa = __shfl_sync(full, my_weight, sa);
      uint4 ra[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        ra[j] = __ldcg(reinterpret_cast<const uint4*>(
            yb + sa * 4096 + j * 1024));
      float va[4][8];
#pragma unroll
      for (int j = 0; j < 4; ++j) cxT32_n_unpack8(ra[j], va[j]);

      float qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          qs[j] = fmaf(va[j][i], va[j][i], qs[j]);
      }
      float qa = (qs[0] + qs[1]) + (qs[2] + qs[3]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        qa += __shfl_xor_sync(full, qa, o);
      if (lane == 0) s_red[warp] = qa;
      __syncthreads();
      const float ca = wa * rsqrtf(
          (s_red[0] + s_red[1] + s_red[2] + s_red[3]) *
          (1.f / 4096.f) + 1e-8f);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[j][i] = fmaf(ca, va[j][i], acc[j][i]);
      __syncthreads();
    }
  }
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if ((live >> s) & 1u) rtcnt[t * 8 + s] = 0;
  }
  // Inverse of [tile][W][g][mt][h]. Only here is the route sum rounded.
  __nv_bfloat16* ot = out + (size_t)t * 4096;
  const int lbase = (tid >> 5) * 256 +
                    ((tid & 31) >> 2) * 16 + (tid & 3) * 2;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __nv_bfloat16* op = ot + lbase + j * 1024;
    *reinterpret_cast<__nv_bfloat162*>(op) =
        __floats2bfloat162_rn(acc[j][0], acc[j][4]);
    *reinterpret_cast<__nv_bfloat162*>(op + 8) =
        __floats2bfloat162_rn(acc[j][1], acc[j][5]);
    *reinterpret_cast<__nv_bfloat162*>(op + 128) =
        __floats2bfloat162_rn(acc[j][2], acc[j][6]);
    *reinterpret_cast<__nv_bfloat162*>(op + 136) =
        __floats2bfloat162_rn(acc[j][3], acc[j][7]);
  }
}

__global__ void __launch_bounds__(cxT32_n_NTH, 4)
cxT32_n_fused(
    const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
    const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
    const __nv_bfloat16* pnw,
    const __nv_bfloat16* x, const int* ids, int npairs, int id_start, int w_start,
    __nv_bfloat16* inter, __nv_bfloat16* ybf,
    int* meta, int* g1cnt, int* rtcnt, const float* tw, __nv_bfloat16* out,
    uint32_t m16, uint32_t m64, uint32_t m20) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ uint8_t s_list[32][32];
  __shared__ int s_ie[32], s_im[32], s_io[32];
  __shared__ unsigned s_wm8[8];
  __shared__ int s_unit;
  __shared__ int s_wc[8][32];
  __shared__ int rows_s[cxT32_n_TOKMAX], rid_s[cxT32_n_TOKMAX];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const unsigned full = 0xffffffffu, ltm = (1u << lane) - 1u;
  const uint32_t sw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (sw + 1023u) & ~1023u;
  const bool late = blockIdx.x >= 3 * (gridDim.x >> 2);

  if (tid < 8) {
    const int nl = (npairs >> 3) * 64;
    const int li = (int)blockIdx.x + tid * (int)gridDim.x;
    if (li < nl)
      asm volatile("prefetch.global.L2 [%0];"
                   :: "l"(reinterpret_cast<const char*>(x) + (size_t)li * 128));
  }
  // EVERY first work unit is obtained from the same atomic queue.
  if (tid == 32 && !late) s_unit = cxT32_n_claim(meta + 1);
  cxT32_n_pdl_wait();
  int ev[2], my_r[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int p = (warp + 4 * k) * 32 + lane;
    int e = p < npairs ? ids[p] - id_start : -1;
    if (e < 0 || e >= 32) e = -1;
    ev[k] = e;
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int b = warp + 4 * k;
    const unsigned mm = __match_any_sync(full, ev[k]);
    my_r[k] = __popc(mm & ltm);
    if (ev[k] >= 0 && my_r[k] == 0) s_wc[b][ev[k]] = __popc(mm);
    const unsigned bm = __reduce_or_sync(
        full, ev[k] >= 0 ? (1u << ev[k]) : 0u);
    if (lane == 0) s_wm8[b] = bm;
  }
  __syncthreads();
  unsigned emask = 0u;
  int run = 0;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const unsigned wm = s_wm8[b];
    emask |= wm;
    if ((wm >> lane) & 1u) run += s_wc[b][lane];
  }
  const int ni = __popc(emask), n1 = ni * 64;
  int rank;
  {
    const int key = (run << 5) | (31 - lane);
    unsigned eq = full, gt = 0u;
#pragma unroll
    for (int bit = 10; bit >= 0; --bit) {
      const bool mb = (key >> bit) & 1;
      const unsigned bb = __ballot_sync(full, mb);
      if (mb) eq &= bb;
      else { gt |= eq & bb; eq &= ~bb; }
    }
    rank = __popc(gt);
  }
  bool pre = false;
  if (!late) {
    const int u0 = s_unit;
    if (u0 < n1) {
      const int it0 = u0 >> 6, ht0 = u0 & 63;
      const unsigned own = __ballot_sync(full, run > 0 && rank == it0);
      const int src = __ffs(own) - 1;
      const int m0 = __shfl_sync(full, run, src);
      const int eg0 = w_start + src;
      const uint32_t ss0 = cxT32_n_ss(m0);
      const int np0 = cxT32_n_npre(m0);
      const uint8_t* tb0 = w13 +
          ((size_t)eg0 * 32 + (ht0 >> 1)) * cxT32_n_NCHUNK * cxT32_n_WCHUNK;
#pragma unroll
      for (int st = 0; st < 3; ++st)
        if (st < np0)
          cxT32_n_load_w(sbase, ss0, tb0, ht0 & 1, st, st, tid);
      pre = true;
    }
  }
  __syncthreads();
  if (tid < 32) {
    int r2 = 0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int c = ((s_wm8[b] >> tid) & 1u) ? s_wc[b][tid] : 0;
      s_wc[b][tid] = r2;
      r2 += c;
    }
    int inc = run;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(full, inc, o);
      if (tid >= o) inc += v;
    }
    if (run > 0) {
      s_ie[rank] = tid;
      s_im[rank] = min(run, 32);
      s_io[rank] = inc - run;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int b = warp + 4 * k;
    if (ev[k] >= 0) {
      const int pos = s_wc[b][ev[k]] + my_r[k];
      if (pos < 32) s_list[ev[k]][pos] = (uint8_t)(b * 32 + lane);
    }
  }
  __syncthreads();
  if (late) {
    if (tid == 0) {
      if (ni <= cxT32_n_KSN) {
        int head;
        while (true) {
          asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];"
                       : "=r"(head) : "l"(meta + 1) : "memory");
          if (head >= ni * 64 || head == 0) break;
          __nanosleep(256);
        }
      }
      s_unit = cxT32_n_claim(meta + 1);
    }
    __syncthreads();
  }
  const int iB = ni - min(cxT32_n_NL8, ni);
  const int iA = ni <= cxT32_n_KSN ? 0 : iB - min(cxT32_n_NL4, iB);
  const int nA = iA * 64, nB = nA + (iB - iA) * 128;
  const int nu = n1 + nB + (ni - iB) * 256;
  int rel_slot = -1, pend_rt = 0, pend_amt = 0;

  while (true) {
    if (pend_amt) {
      __threadfence();
      cxT32_n_red_addn(rtcnt + pend_rt, pend_amt);
      pend_amt = 0;
    }
    const int u = s_unit;
    if (u >= nu) break;
    const bool g2 = u >= n1;
    int item, ht, kq, ncs = cxT32_n_NCHUNK;
    if (g2) {
      const int uu = u - n1;
      int rem;
      if (uu < nA) {
        item = uu >> 6; rem = uu & 63; ncs = 16;
      } else if (uu < nB) {
        const int v = uu - nA;
        item = iA + (v >> 7); rem = v & 127; ncs = 8;
      } else {
        const int v = uu - nB;
        item = iB + (v >> 8); rem = v & 255; ncs = 4;
      }
      kq = rem >> 5;
      ht = rem & 31;
    } else {
      item = u >> 6;
      ht = u & 63;
      kq = 0;
    }
    const int tile = ht >> 1, h = ht & 1;
    const int e = s_ie[item], m = s_im[item], ob = s_io[item];
    const int eg = w_start + e;
    const uint8_t* tb =
        g2 ? w2 + ((size_t)eg * 16 + tile) * cxT32_n_NCHUNK * cxT32_n_WCHUNK
           : w13 + ((size_t)eg * 32 + tile) * cxT32_n_NCHUNK * cxT32_n_WCHUNK;
    const int c0 = g2 ? kq * ncs : 0;
    if (!pre && (warp == 1 || warp == 2)) {
      const uint32_t ssu = cxT32_n_ss(m);
      const int npu = cxT32_n_npre(m), pt = tid - 32;
#pragma unroll
      for (int st = 0; st < 3; ++st)
        if (st < npu) cxT32_n_load_w64(sbase, ssu, tb, h, c0 + st, st, pt);
    }
    pre = false;
    const float gsc = g2 ? gs2[eg] : gs13[eg];
    if (tid == 0 && rel_slot >= 0) {
      __threadfence();
      cxT32_n_red_add(g1cnt + rel_slot);
      rel_slot = -1;
    }
    if (tid < cxT32_n_TOKMAX) {
      const int r = tid < m ? (int)s_list[e][tid] : -1;
      rid_s[tid] = r;
      rows_s[tid] = tid < m ? (g2 ? ob + tid : r >> 3) : -1;
    }
    if (g2) {
      if (tid < cxT32_n_NGRP) {
        const int gb = c0 >> 2, ge = (c0 + ncs - 1) >> 2;
        // Group zero releases ALL zeroing of this expert's y rows.
        // Every G2 K-piece acquires it, in addition to its activation groups.
        if (tid == 0 || (tid >= gb && tid <= ge)) {
          const int* cp = g1cnt + item * cxT32_n_NGRP + tid;
          while (cxT32_n_ld_acquire(cp) < cxT32_n_GTGT) __nanosleep(64);
        }
      }
      __syncthreads();
    } else {
      __syncthreads();
    }
    if (g2) {
      cxT32_n_run_unit<1, 0>(tb,h,c0,inter,rows_s,rid_s,m,ob,gsc,tile,
          smem,inter,ybf,pnw,meta+1,&s_unit,m16,m64,m20,ncs);
      const int pi = tid - 96;
      if (pi >= 0 && pi < m) {
        pend_rt = rid_s[pi];
        pend_amt = ncs;
      }
    } else {
      cxT32_n_run_unit<0, cxT32_n_NCHUNK>(tb,h,0,x,rows_s,rid_s,m,ob,gsc,tile,
          smem,inter,ybf,pnw,meta+1,&s_unit,m16,m64,m20,cxT32_n_NCHUNK);
      if (tile < 4) {
        for (int i = tid; i < m * 64; i += cxT32_n_NTH) {
          const int r = i >> 6, s = i & 63;
          reinterpret_cast<uint4*>(
              ybf + (size_t)rid_s[r] * 4096 + ht * 512)[s] =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      if (tid == 0) rel_slot = item * cxT32_n_NGRP + (tile >> 2);
    }
    __syncthreads();
  }
  if (tid == 0 && rel_slot >= 0) {
    __threadfence();
    cxT32_n_red_add(g1cnt + rel_slot);
    rel_slot = -1;
  }
  int xo = 0;
  {
    const int wt = s_unit - nu;
    if (wt < (npairs >> 3)) {
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        xo = cxT32_n_atom_addn(meta + 2, 1);
      }
      cxT32_n_worker(wt,ybf,tw,ids,id_start,out,rtcnt,&s_wc[2][0]);
    } else if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      xo = cxT32_n_atom_addn(meta + 2, 1);
    }
  }
  if (tid == 0 && xo == (int)gridDim.x - 1) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    meta[1] = 0;
#pragma unroll 4
    for (int i = 0; i < 64; ++i)
      reinterpret_cast<int4*>(g1cnt)[i] = make_int4(0, 0, 0, 0);
    meta[2] = 0;
  }
  cxT32_n_wait<0>();
}

static bool cxT32_n_attr_done = false;

void cxT32_n_run(
    torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
    torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2,
    torch::Tensor pnw, torch::Tensor inter, torch::Tensor ybuf,
    torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor rtcnt,
    torch::Tensor out, int64_t id_start, int64_t w_start, int64_t sms) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int T = (int)x.size(0), npairs = T * 8;
  TORCH_CHECK(T >= 17 && T <= 32, "cxT32_n_run requires 17 <= T <= 32");
  TORCH_CHECK(g1cnt.numel() >= 256 && rtcnt.numel() >= 256,
              "cxT32_n counters too small");
  TORCH_CHECK(ybuf.scalar_type() == at::kFloat &&
              ybuf.numel() == (int64_t)npairs * 4096,
              "cxT32_n must alias the unchanged FP32 y allocation");
  TORCH_CHECK(pnw.numel() == 4096, "cxT32_n packed postnorm size");
  TORCH_CHECK(sms * 4 - 8 >= T, "cxT32_n insufficient overshoot tickets");
  if (!cxT32_n_attr_done) {
    cudaFuncSetAttribute(cxT32_n_fused,
        cudaFuncAttributeMaxDynamicSharedMemorySize, cxT32_n_SMEM);
    cudaFuncSetAttribute(cxT32_n_fused,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cxT32_n_attr_done = true;
  }
  // First and only launch is plain. No PDL producer/consumer launch dependency.
  cxT32_n_fused<<<(int)(sms * 4 - 8), cxT32_n_NTH, cxT32_n_SMEM, stream>>>(
      (const uint8_t*)w13.data_ptr(), (const float*)gs13.data_ptr(),
      (const uint8_t*)w2.data_ptr(), (const float*)gs2.data_ptr(),
      (const __nv_bfloat16*)pnw.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
      (const int*)ids.data_ptr(), npairs, (int)id_start, (int)w_start,
      (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)ybuf.data_ptr(),
      (int*)meta.data_ptr(), (int*)g1cnt.data_ptr(), (int*)rtcnt.data_ptr(),
      (const float*)tw.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
      16u, 64u, 1u << 20);
}
"""

cxT32_n_CPP__T32 = r"""
#include <torch/extension.h>
void cxT32_n_run(
    torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
    torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2,
    torch::Tensor pnw, torch::Tensor inter, torch::Tensor ybuf,
    torch::Tensor meta, torch::Tensor g1cnt, torch::Tensor rtcnt,
    torch::Tensor out, int64_t id_start, int64_t w_start, int64_t sms);
"""

cxT32_n_HOLD__T32 = [None]


def cxT32_n_ext__T32():
    if cxT32_n_HOLD__T32[0] is None:
        from torch.utils.cpp_extension import load_inline
        cxT32_n_HOLD__T32[0] = load_inline(
            name="cxT32_n_t32_fragment_vred_fold4_v1_h7e82113d",
            cpp_sources=cxT32_n_CPP__T32,
            cuda_sources=cxT32_n_CUDA__T32,
            functions=["cxT32_n_run"],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-lineinfo",
            ],
            verbose=False,
        )
    return cxT32_n_HOLD__T32[0]


def cand_prepare_T32(weights, state):
    if not state.get("large_ok", False):
        return state  # S1 guard (restored, jrerank)
    cxT32_dev = weights["w13"].device
    # Own section state: no dependency on another IID section's preparation.
    # Same counter shapes and dtypes as the incumbent.
    cxT32_meta = cxT32_n_torch__T32.zeros(4, dtype=cxT32_n_torch__T32.int32, device=cxT32_dev)
    cxT32_g1cnt = cxT32_n_torch__T32.zeros(256, dtype=cxT32_n_torch__T32.int32, device=cxT32_dev)
    cxT32_rtcnt = cxT32_n_torch__T32.zeros(256, dtype=cxT32_n_torch__T32.int32, device=cxT32_dev)
    cxT32_pnw_src = weights["post_norm_w"].to(cxT32_n_torch__T32.bfloat16).contiguous()
    # Only an 8-KB postnorm permutation; no code/scale/weight copy.
    cxT32_pnw = cxT32_n_torch__T32.zeros(4096, dtype=cxT32_n_torch__T32.bfloat16, device=cxT32_dev)
    cxT32_n_pack_pnw__T32[(cxT32_n_triton__T32.cdiv(4096, 256),)](
        cxT32_pnw_src, cxT32_pnw, 256
    )
    state["cxT32"] = {
        "meta": cxT32_meta,
        "g1cnt": cxT32_g1cnt,
        "rtcnt": cxT32_rtcnt,
        "pnw": cxT32_pnw,
        "sm": cxT32_n_torch__T32.cuda.get_device_properties(cxT32_dev).multi_processor_count,
        "ext": cxT32_n_ext__T32(),
    }
    cxT32_n_torch__T32.cuda.synchronize()
    return state


def cand_run_T32(data, state):
    if "cxT32" not in state or not _cx_s1_ok(state["cxT32"]) or data["config"]["local_count"] != 32:  # S1 guard (restored, jrerank)
        return _iid_base_kernel_fn(data, state)
    cxT32_cfg = data["config"]
    cxT32_start = int(cxT32_cfg["local_start"])
    cxT32_count = int(cxT32_cfg["local_count"])
    if cxT32_count != 32:
        raise ValueError("cxT32_n requires 32 local experts")
    cxT32_x = data["hidden_states"].contiguous()
    cxT32_T = cxT32_x.shape[0]
    if not 17 <= cxT32_T <= 32:
        raise ValueError("cxT32_n supports 17 <= T <= 32")
    cxT32_ids = data["topk_ids"]
    if cxT32_ids.dtype != cxT32_n_torch__T32.int32:
        cxT32_ids = cxT32_ids.to(cxT32_n_torch__T32.int32)
    cxT32_ids = cxT32_ids.contiguous()
    cxT32_tw = data["topk_weights"]
    if cxT32_tw.dtype != cxT32_n_torch__T32.float32:
        cxT32_tw = cxT32_tw.to(cxT32_n_torch__T32.float32)
    cxT32_tw = cxT32_tw.contiguous()
    cxT32_C = state["cxT32"]
    cxT32_L = state["large"]
    cxT32_n = cxT32_T * 8
    cxT32_dev = cxT32_x.device

    # Preserve all incumbent per-call allocation shapes and dtypes.
    # ybuf's storage is viewed as BF16 only inside the CUDA kernel.
    cxT32_inter = cxT32_n_torch__T32.empty(
        (cxT32_n, 4096), dtype=cxT32_n_torch__T32.bfloat16, device=cxT32_dev
    )
    cxT32_ybuf = cxT32_n_torch__T32.empty(
        (cxT32_n, 4096), dtype=cxT32_n_torch__T32.float32, device=cxT32_dev
    )
    cxT32_out = cxT32_n_torch__T32.empty(
        (cxT32_T, 4096), dtype=cxT32_n_torch__T32.bfloat16, device=cxT32_dev
    )
    cxT32_C["ext"].cxT32_n_run(
        cxT32_x, cxT32_ids, cxT32_tw,
        cxT32_L["w13"], cxT32_L["gs13"], cxT32_L["w2"], cxT32_L["gs2"],
        cxT32_C["pnw"], cxT32_inter, cxT32_ybuf,
        cxT32_C["meta"], cxT32_C["g1cnt"], cxT32_C["rtcnt"], cxT32_out,
        cxT32_start, cxT32_start, cxT32_C["sm"],
    )
    return cxT32_out

_IID_ROUTES[:] = [r for r in _IID_ROUTES if not (r[0] == 17 and r[1] == 32)]
_IID_ROUTES.insert(0, (17, 32, cand_prepare_T32, cand_run_T32, True))
# ==== IID T32 END ====
