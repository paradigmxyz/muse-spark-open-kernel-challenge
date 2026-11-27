# okc: problem=muse_moe_w4a16
"""Routed experts (muse_moe_w4a16) on one H200: this GPU's 32 local experts (ep8: global ids 0-31), NVFP4 weights,
BF16 activations.

Form (Open Kernel Challenge rules): one Python file; every GPU kernel is CUDA C++ written below as readable source and
compiled at run time with torch.utils.cpp_extension.load_inline, which is the challenge's required/allowed form for
custom kernels; Python only orchestrates (prepare repacks the weights losslessly, kernel_fn launches the kernels).

Dispatch (on the config and on M = hidden_states.shape[0] only; every ep8 call runs one of the three paths below):
- M = 1..8 (section tiny): ONE plain launch of a persistent warp-specialized kernel, pf1_kernel at M = 1 and pf_kernel
  at M = 2..8 (2 CTAs per SM; a producer warp streams 35-36 KB weight tiles by TMA bulk copy, 8 consumer warps
  dequantize E2M1 x E4M3 exactly to BF16 in registers and run mma.sync m16n8k16 with FP32 accumulation, a reducer
  warp). Routing from topk_ids in every CTA's prologue; GEMM1 + SwiGLU, GEMM2, the post-expert norm and the weighted
  sum all run inside that launch.
- M = 9..48 (section mid): mid_ws3_kernel (the call's first kernel, plain launch; a persistent fused GEMM1 + GEMM2
  kernel, 3 CTAs per SM: every CTA reads topk_ids itself, one producer warp streams the repacked weights and the
  activation rows into a byte ring by bulk copy, 4 consumer warps dequantize exactly to BF16 and run mma.sync with
  FP32 accumulation) -> mid_combine3_kernel (PDL; post-expert norm + weighted sum).
- M >= 49 (section big): route_rank_kernel -> ws3_kernel (PDL; the same kernel family at 2 CTAs per SM, one queue
  item per weight pass, mma.sync for narrow passes and RS wgmma for wide ones, a publisher warp for GEMM1
  completions) -> combine4r_kernel (PDL).
- Any other config (not ep8): SGLang's kernel exactly as OKC's baseline.py runs it (Marlin W4A16 MoE).

Numerics, every path: each E2M1 code times its E4M3 block scale is exact in BF16 and is produced exactly in
registers, scaled by a power of two (2^-8, or 2^-14 with big's 6-bit scale codes); the FP32 global scale times the
inverse power of two multiplies the FP32 accumulators; SiLU(gate) * up is computed in FP32 and rounded to BF16 (as
SGLang's silu_and_mul output); GEMM2 runs on that BF16 intermediate with FP32 accumulation; y is kept in FP32 (tiny,
mid) or BF16 (big, as SGLang's GEMM2 output); y * (1 + post_norm_w) (computed in FP32), the RMSNorm (eps 1e-8), the
FP32 routing weights and the sum over a token's local routes run in FP32; the output is BF16, with exact zero rows
for tokens that have no local route.

Weights: prepare() repacks the 32 local experts once, losslessly. The E2M1 code bits of every 32-bit word are
permuted for the in-register dequant (prepare asserts the dequantized patterns bit-identical for every word); the
E4M3 scale bytes are permuted into the kernels' tile order and, when every local scale byte lies in [0x40, 0x7F],
stored as exact 6-bit codes (byte - 0x40; big in every 4-chunk stage, mid and tiny where their 5-bit codes do not
fit) or as exact 5-bit codes against one base byte (in mid per (128-row block, stage), in tiny per 16-row tile, when
every such group spans at most 32 byte values); otherwise those kernels are built for the 8-bit scale bytes. The FP32
global scales and post_norm_w are used as given.
"""

import time
import types
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline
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


# ------------------------------------------------------------------------------------------------ routing
# The ep8 layout every path assumes: local experts are global ids [0, 32), H = I = 4096, top-8 of 256.
FAST_LOCAL_START, FAST_LOCAL_COUNT, FAST_WIDTH, FAST_TOP_K = 0, 32, 4096, 8


def _fast_handles(cfg) -> bool:
    return (cfg["local_start"] == FAST_LOCAL_START and cfg["local_count"] == FAST_LOCAL_COUNT
            and cfg["d_hidden"] == FAST_WIDTH and cfg["d_expert"] == FAST_WIDTH and cfg["top_k"] == FAST_TOP_K
            and cfg["n_experts"] == 256)


# ------------------------------------------------------------------------------------------------ SGLang's path
# For non-ep8 configs only: OKC's baseline.py (SGLang commit a55ab7d5, MuseSpark1xFp4Experts._forward_marlin after the
# pre-expert norm), its prepare and kernel_fn unchanged.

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


def _sgl_prepare(weights):
    device = weights["w13"].device
    # One repacked bank: this GPU's 32 experts under EP8.
    banks = {}
    for start, count in ((0, 32),):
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


def _sgl_kernel_fn(data, state):
    cfg = data["config"]
    bank = state["banks"][(cfg["local_start"], cfg["local_count"])]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    expert_map = bank["expert_map"]

    local_ids = data["topk_ids"].to(torch.int32)
    if expert_map is not None:
        local_ids = expert_map[local_ids]
    local_ids = local_ids.contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()

    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / bank["count"] / block_size_m < 0.9:
            break
    if num_tokens == 1 and expert_map is None:
        from sglang.kernels.ops.moe.moe_align_single_token import moe_align_single_token

        sorted_ids, block_experts, n_padded = moe_align_single_token(local_ids, block_size_m)
    else:
        sorted_ids, block_experts, n_padded = moe_align_block_size(
            local_ids, block_size_m, N_EXPERTS if expert_map is not None else bank["count"])

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=expert_map is not None,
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


# ------------------------------------------------------------------------------------------------ repack helpers
# nvcc flags shared by the sections' extensions (a flag naming an arch keeps torch from adding its own list).
_CUDA_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "--use_fast_math", "-std=c++20"]


def _unpack_codes(w):
    """uint8 [R, K/2] -> uint8 codes [R, K] (element 2i = low nibble)."""
    lo = w & 0x0F
    hi = w >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# (h, j) -> placement of a 4-bit code into the 32-bit word (the dequant8 word layout the sections' repacks start from)
def _place(code, h, j):
    c = code.to(torch.int64)
    mag = c & 7
    sg = c >> 3
    if (h, j) == (0, 0):
        return (mag << 6) | (sg << 15)
    if (h, j) == (0, 1):
        return (mag << 22) | (sg << 31)
    if (h, j) == (1, 0):
        return (mag << 3) | (sg << 12)
    if (h, j) == (1, 1):
        return (mag << 19) | (sg << 28)
    if (h, j) == (0, 2):
        return mag | (sg << 9)
    if (h, j) == (0, 3):
        return (mag << 16) | (sg << 25)
    if (h, j) == (1, 2):
        return ((mag & 3) << 10) | ((mag >> 2) << 13) | (sg << 14)
    return ((mag & 3) << 26) | ((mag >> 2) << 29) | (sg << 30)


def _pack_expert(wq, sf, gated):
    """wq uint8 [R, 2048], sf fp8 [R, 256] -> (codes int32 [T*64*32*4], scales int32 [T/2*64*32])."""
    R = wq.shape[0]
    codes = _unpack_codes(wq)                                     # [R, 4096]
    sfb = sf.view(torch.uint8)                                    # [R, 256]
    T = R // 16
    if gated:  # tile T: rows 0-7 gate T*8.., rows 8-15 up 4096 + T*8..
        codes = codes.view(2, T, 8, 4096).permute(1, 0, 2, 3).reshape(R, 4096)
        sfb = sfb.view(2, T, 8, 256).permute(1, 0, 2, 3).reshape(R, 256)
    # codes [T, h, g, C, t, s, j] -> [T, C, g, t, s, h, j]
    c = codes.view(T, 2, 8, 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).contiguous()
    word = torch.zeros(c.shape[:5], dtype=torch.int64, device=c.device)
    for h in range(2):
        for j in range(4):
            word |= _place(c[..., h, j], h, j)
    word = word.to(torch.uint32).view(torch.int32) if hasattr(torch, "uint32") else \
        ((word + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)
    # scales [Tp, mtl, h, g, C, t] -> [Tp, C, g, t, mtl, h]
    s = sfb.view(T // 2, 2, 2, 8, 64, 4).permute(0, 4, 3, 5, 1, 2).contiguous()
    sw = s.reshape(-1, 4).view(torch.int32)                       # [Tp, C, g, t]
    return word.reshape(-1), sw.reshape(-1)


# ------------------------------------------------------------------------------------------------ path registry
# Section registry: each section after the SECTIONS BELOW marker (its own CUDA source, extension name, symbol
# prefix, prepare and kernel_fn) registers itself with _register_section(name, m_lo, m_hi, prepare_fn, kernel_fn);
# kernel_fn sends an ep8 call with m_lo <= M <= m_hi to that section. The sections cover every M >= 1.
# prepare_fn(weights) gets the given 256-expert weights (read-only: never modified in place) and returns the
# section's state; the sections' prepares run in threads.
_SECTIONS = []


class _SectionNotApplicable(ValueError):
    """Raised by a section's prepare when the weight set is outside what its kernels handle exactly; that
    section's M range then runs SGLang's path."""


def _register_section(name, m_lo, m_hi, prepare_fn, kernel_fn):
    assert all(n != name for n, *_ in _SECTIONS), f"section {name} registered twice"
    for n, lo, hi, *_ in _SECTIONS:
        assert hi < m_lo or m_hi < lo, f"section {name} [{m_lo}, {m_hi}] overlaps section {n} [{lo}, {hi}]"
    _SECTIONS.append((name, int(m_lo), int(m_hi), prepare_fn, kernel_fn))


def _sections_start(weights):
    """Start every section's prepare in its own thread."""
    if not _SECTIONS:
        return None
    import threading
    box = {}

    def run(name, p):
        try:
            box[name] = (True, p(weights))
        except BaseException as e:  # re-raised in _sections_join, in the caller's thread
            box[name] = (False, e)

    ths = [threading.Thread(target=run, args=(name, p), name=f"build-{name}") for name, _lo, _hi, p, _k in _SECTIONS]
    for th in ths:
        th.start()
    return ths, box


def _sections_join(started):
    if started is None:
        return {}
    ths, box = started
    for th in ths:
        th.join()
    out = {}
    for name, *_ in _SECTIONS:
        ok, val = box[name]
        if not ok:
            if isinstance(val, _SectionNotApplicable):
                print(f"[moe] section {name}: {val}; its M range runs SGLang's path", flush=True)
                continue
            raise RuntimeError(f"section {name}: prepare failed") from val
        out[name] = val
    torch.cuda.synchronize()
    return out


# ------------------------------------------------------------------------------------------------ OKC entry points
def prepare(weights: Weights):
    """Once, untimed: run every section's prepare (extension build + lossless repack of the 32 local experts) in a
    thread, and build SGLang's Marlin bank for non-ep8 configs (as baseline.prepare does)."""
    t0 = time.perf_counter()
    pending = _sections_start(weights)
    sgl = _sgl_prepare(weights)
    t1 = time.perf_counter()
    print(f"[moe] prepare: SGLang Marlin repack {t1 - t0:.1f} s", flush=True)
    section_states = _sections_join(pending)
    print(f"[moe] paths {[(n, lo, hi) for n, lo, hi, *_ in _SECTIONS if n in section_states]} ready "
          f"{time.perf_counter() - t0:.1f} s after prepare started", flush=True)
    return {"sgl": sgl, "sections": section_states}


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    """This GPU's share of the MoE output, bfloat16 [M, H]: an ep8 call runs the section that covers M; any other
    config (or an M range whose section declined the weight set in prepare) runs SGLang's kernel."""
    if _SECTIONS and _fast_handles(data["config"]):
        M = data["hidden_states"].shape[0]
        for name, lo, hi, _p, k in _SECTIONS:
            if lo <= M <= hi and name in state["sections"]:
                return k(data, state["sections"][name])
    return _sgl_kernel_fn(data, state["sgl"])


# ================================================================================================ SECTIONS BELOW

# ==== section big begin ====
# M >= 49 (verify 16 = M 128, verify 32 = M 256; tests bs 257 and skewed 128). Three launches chained with PDL:
# - route_rank_kernel (grid M, plain launch): per-expert pair blocks of ceil8(M) rows from topk_ids (ep8 local experts
#   0-31); a route's rank in its block is the number of earlier tokens routed to its expert (no atomics); ss rows
#   zeroed; the BF16 x row copied into each local pair row of X2 (stage-major [16 stages][rows][4 chunks][64], P-order,
#   swizzled by row & 7); CTA 0 zeroes this
#   call's ws counters and split flags and (M >= 224) writes the per-expert counts; below 224 the ws kernel counts
#   the routes itself from topk_ids before its PDL wait.
# - ws3_kernel (persistent, 2 CTAs/SM; 4 consumer warps + 1 producer warp + 1 publisher warp): LPT order of the local
#   experts; queue items = (expert, 128-row weight block, pass of <= 64 tokens below M 224, <= 104 from 224; a
#   multi-pass expert's passes get equal ceil8 token shares at every M, e.g. 100 tokens -> 56 + 44, not 64 + 36)
#   for GEMM1, then GEMM2 (each GEMM2 item waits for its expert's GEMM1 items through per-expert done counters); the
#   GEMM2 items of the trailing small experts are split into two K-halves (the first stores an FP32 partial and sets a
#   flag, the second adds it). A 110 KB byte ring per CTA, fed per stage with one cp.async.bulk of repacked NVFP4 codes
#   + E4M3 block scales and one copy of the pass's activation rows (mma.sync passes: one bulk copy of exactly its ntok
#   rows x 4 chunks, contiguous in the stage-major layout; RS-wgmma passes: a TMA box of 8 ntd rows through a 4D map
#   that lands as [chunk][row][64]). In every 4-chunk stage (both kernels;
#   the M >= 224 kernel's 2-chunk stages for 9..13 n-tiles stream the 8-bit tiles) the block scales stream as exact
#   6-bit codes (2.8% fewer bytes; checked in prepare, 8-bit fallback build). The consumers dequantize E2M1 x E4M3
#   exactly to BF16 in registers (value * 2^-8, or 2^-14 with the 6-bit codes, undone with the FP32 global scale; 8
#   integer ops + 4 HMUL2 per 8 codes, dq8) and run mma.sync or RS wgmma (from 3 n-tiles in both kernels; the RS
#   stage loop dequantizes the next k16 step into a third A buffer while two wgmma groups are in flight and prefetches
#   the next chunk's code words) with FP32 accumulation; the wgmma B descriptors are built from a warp-broadcast stage
#   base (uniform-datapath descriptor math). mma.sync passes load a whole stage (code words, scales, B fragments) into
#   registers and release it before computing it, with two accumulator chains per tile; RS passes of >= 4 n-tiles end
#   with a compact epilogue (the accumulators go through the drained last stage's smem, one rolled loop over the n-tiles
#   writes the outputs).
#   GEMM1 epilogue: SwiGLU in FP32 -> inter BF16 (stage-major like X2); GEMM2 epilogue: y BF16 + the per-pair FP32 sum of squares of
#   y * (1 + w) (w the BF16 post_norm_w, in FP32).
#   L2 policies: weights evict_first (single-pass experts) / evict_normal; inter rows evict_normal; X2 rows evict_last
#   (each pass's rows are re-read by its 64 GEMM1 row-block items) and, once a slot's GEMM1 items are all counted, the
#   publisher warp discards their lines (discard.global.L2: dead scratch, no write-back), so no line of this call
#   leaves it at evict_last priority.
# - combine4r_kernel (grid M x 4): out[t] = sum_k tw[t, k] * y[p_k] * (1 + w) * rsqrt(ss[p_k] / 4096 + 1e-8) in FP32
#   -> BF16; tokens without a local route get exact zeros; the pair rows p_k are recomputed from topk_ids before its
#   PDL wait; zeroes the per-expert counts for the next call.
_BIG_CU = r"""
// MoE experts at M >= 49: route_rank_kernel -> ws3_kernel (persistent fused GEMM1 + GEMM2, PDL) -> combine4r_kernel
// (PDL).
// NVFP4 (E2M1 codes + E4M3 block scales) weights dequantized exactly to BF16 in registers (E2M1 magnitude bits placed
// at bf16 bits 6..8, value * 2^-126, times the bf16 block scale * 2^118 -- 2^112 with the 6-bit scale codes; the
// FP32 global scale * 256 (* 2^14 with the 6-bit codes) restores it on the FP32 accumulators), BF16 activations,
// FP32 accumulation.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>

#define HID 4096
#define META_CTR1 2
#define META_DONE 100
#define META_GCNT 192
#define META_SPC 256   // per split GEMM2 item: first K-half published (flag), zeroed by route_rank_kernel every call

namespace moebig {

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#define CMASK 0x81C081C0u
// S = (row g scale | row g+8 scale << 16) as bf16 (the E4M3 byte * 16 + 0x77007700), broadcast by HMUL2 swizzles.
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
// dq8: the 8-op extraction of the code words re-placed in prepare (_big_dq8_words): pair 0 (row g, k 2t, 2t+1)
// at bits 6-8 / 22-24 + signs 15 / 31; pair 1 (row g+8) rotated left by 3 (bits 9-11 / 25-27 + 18 / 2) and pair 2
// (row g, k 2t+8, 2t+9) rotated left by 6 (12-14 / 28-30 + 21 / 5): one funnel shift + mask each; pair 3 (row g+8)
// at bits {3, 4, 0, 1} / {19, 20, 16, 17}: one multiply by 2^3 + 2^8 + 2^14 moves them onto bf16 bits {6, 7, 8, 15} /
// {22, 23, 24, 31} (the 24 partial products land on distinct bits: no carries) before the mask.
__device__ __forceinline__ void dequant10(uint32_t q, uint32_t S, uint32_t& A0, uint32_t& A1, uint32_t& A2,
                                          uint32_t& A3) {
  const uint32_t r0 = q & CMASK;
  const uint32_t r1 = __funnelshift_r(q, q, 3) & CMASK;
  const uint32_t r2 = __funnelshift_r(q, q, 6) & CMASK;
  uint32_t m3;
  asm("mul.lo.u32 %0, %1, 16648;" : "=r"(m3) : "r"(q & 0x001B001Bu));
  const uint32_t r3 = m3 & CMASK;
  A0 = bmul_lo(r0, S); A1 = bmul_hi(r1, S); A2 = bmul_lo(r2, S); A3 = bmul_hi(r3, S);
}
// S6 block-scale codes (4-chunk stages, XS6 1): a lane's 16 scale bytes of a 4-chunk stage as 6-bit codes b - 0x40 in 3
// words; multiplier j = 2 c + mt (chunk c, tile pair mt) = (its two codes at bits 4-9 / 20-25) | 0x78007800 (no
// overlap: the OR with the constant folds into the field extraction) = the 8-bit path's (b_lo | b_hi << 16) * 16 + 0x77007700
// - 0x03000300, i.e. the block scale * 2^112 instead of 2^118 (prepare checks every one; S6 passes multiply the
// global scale by another 64). j is a compile-time constant after unrolling.
#define XS6 1
#define S6_STAGE 17920   // 4 x 4096 B of code words + 3 x 128 x 4 B of scale codes
__device__ __forceinline__ uint32_t scl6(uint32_t w0, uint32_t w1, uint32_t w2, int j, uint32_t c6) {
  uint32_t v;
  if (j == 0) v = w0 & 0x03F003F0u;
  else if (j == 1) v = (w0 >> 6) & 0x03F003F0u;
  else if (j == 2) v = w1 & 0x03F003F0u;
  else if (j == 3) v = (w1 >> 6) & 0x03F003F0u;
  else if (j == 4) v = w2 & 0x03F003F0u;
  else if (j == 5) v = (w2 >> 6) & 0x03F003F0u;
  // j = 6, 7: fields of two words; the code bits and c6's never overlap, so + equals | (two integer multiply-adds)
  else if (j == 6) return (w0 & 0x000F000Fu) * 16u + ((w1 & 0x00030003u) * 256u + c6);
  else return (w1 & 0x000C000Cu) * 4u + ((w2 & 0x000F000Fu) * 64u + c6);
  return v | c6;   // c6 = 0x78007800 held in a register: the | folds into the field extraction
}
// P-order: within each 64-K chunk, physical k = 16 tt + 4 s + 2 kb + e is stored at 16 s + 8 kb + 2 tt + e, so the 16
// elements of k16 step s under the repacked weights' K permutation are contiguous (wgmma K-major rows) and an
// ldmatrix 8x8 matrix m = 2 s + kb holds exactly the mma.sync B-fragment pairs of (step s, half kb).
__device__ __forceinline__ int porder(int k) {
  return (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 1) & 1) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}
__device__ __forceinline__ uint4 ldsm4(uint32_t addr) {
  uint4 r;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}

__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int W> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(W) : "memory"); }
template <int NA> __device__ __forceinline__ void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void fence_a(uint32_t* a) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// SW128 K-major descriptor from its low word (the high word is constant: 1024-B stride, swizzle mode 1); built in C++
// so that a warp-uniform low word keeps the per-step descriptor math warp-uniform (no per-wgmma register moves)
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc_mk(uint32_t lo) {
  return (uint64_t)lo | ((uint64_t)0x40000040u << 32);
}
// wgmma m64nNk16 RS (A from registers, B from a shared-memory descriptor), bf16 x bf16 -> f32, accumulate.
template <int N> struct WGM;
template <> struct WGM<8> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<16> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<24> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<32> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<40> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<48> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<56> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<64> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<72> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<80> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<88> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<96> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<104> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51}, {%52, %53, %54, %55}, %56, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<112> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<120> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59}, {%60, %61, %62, %63}, %64, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<128> {
  __device__ __forceinline__ static void mma(float* d, const uint32_t* a, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n"
               "LAB_WAIT%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE%=;\n\t"
               "bra LAB_WAIT%=;\n"
               "DONE%=:\n\t}" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}
__device__ __forceinline__ void sts128f(uint32_t addr, const float* v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
__device__ __forceinline__ float4 lds128f(uint32_t addr) {
  float4 r;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(addr) : "memory");
  return r;
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

#define WS_CH 4608      // bytes per (128-row block, 64-K chunk): 8 tiles x 512 B code words + 4 pairs x 128 B scales
#define WS_CODE 4096
// X2 / inter are stage-major [16 stages][R2 rows][4 chunks][64]; the RS passes' boxes use 4D maps {64, R2, 4, 16}
// (strides 512 B, 128 B, 512 R2 B) and land as [chunk][row][64]. m: box {64, 8 ntd, 4, 1}; h: ntd 9..13, {64, 8 ntd, 2, 1}
struct alignas(64) ActMaps { CUtensorMap m[2][8]; CUtensorMap h[2][5]; };
__device__ __forceinline__ void tma_act(uint32_t dst, const CUtensorMap* tm, int row, int ch, uint32_t mbar,
                                        uint64_t pol) {   // ch: the first 64-K chunk of the box
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
               :: "r"(dst), "l"(tm), "r"(0), "r"(row), "r"(ch & 3), "r"(ch >> 2), "r"(mbar), "l"(pol)
               : "memory");
}

// One pass of a queue item: NT n-tiles of 8 tokens (ntok valid) over all 64 K-chunks of one 128-row weight block,
// read stage by stage from the byte ring (the stage's offset is in its slot header). g1 (run time) selects the item
// kind: it only changes the stage count (a split GEMM2 K-half has half the stages) and the epilogue, so GEMM1 and
// GEMM2 items share one stage-loop copy per NT. A pass's activation rows are rows [off + p0, off + p0 + ntok) of the
// stage-major X2 / inter: mma.sync passes copy exactly those (the rest of the stage's 8 ntd-row space holds stale ring
// bytes), RS passes a box of 8 ntd rows (rows past the expert's cnt are never written in this call); either way the
// extra rows only feed MMA output columns tk >= ntok, which the epilogues never store. RS wgmma from 3 n-tiles in
// both kernels (NTMAX 8, M < 224; NTMAX 13, M >= 224).
template <int NT, int KCH, int SMAX, int RINGB, int WG, int DCM, int S6>
__device__ __forceinline__ void ws3_pass(bool g1, uint32_t ring0, uint32_t bar0, int& chead, int sz, int& slot,
                                         uint32_t& phase, int w, int lane, int ntok, int off, int p0, int tile0,
                                         float sc, void* __restrict__ outp, float* __restrict__ ssq,
                                         const __nv_bfloat16* __restrict__ pnw, int R2, int sp,
                                         float* __restrict__ ysplit, const int* __restrict__ spf) {
  constexpr int WB = KCH * WS_CH;
  constexpr int WBA = (WB + 1023) & ~1023;   // activations start 1024-B aligned (SW128 atoms)
  constexpr int NSTG = 64 / KCH;
  if constexpr (S6) sc *= 64.0f;   // S6 multipliers are the block scale * 2^112 (8-bit path: 2^118)
  const uint32_t c6 = 0x78007800u | (uint32_t)(ntok >> 31);   // ntok >= 1: = 0x78007800, opaque to the compiler
  const int nstg = (NT <= 2 && !g1 && sp >= 0) ? NSTG / 2 : NSTG;   // sp >= 0: one K-half (2 s + half) of a split item
  const int g = lane >> 2, t = lane & 3;
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;
  // passes of >= EPI_NT n-tiles (RS) keep their last stage (its arrival deferred) as the compact epilogue's scratch
  constexpr int EPI_NT = 4;
  uint32_t lastsb = 0;
  int lastslot = 0;
  if constexpr (NT >= WG) {   // WG: the RS-wgmma threshold of this kernel
    // RS wgmma for many-token passes (tensor bound with mma.sync): per k16 step two wgmma.m64nNk16 (tiles 2w / 2w + 1
    // of each warp = m64 blocks {0,2,4,6} / {1,3,5,7}), A = the dequantized fragments (three buffers: step s + 1 is
    // dequantized while groups s - 1 and s are in flight, then wait<1>), B = the stage's P-order swizzled activation
    // rows (K-major SW128 descriptor). One accumulator chain per m64 half (DC, the seed's odd-step chain, is off).
    constexpr bool DC = false && NT <= DCM;
    float accx[2][DC ? NT : 1][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < (DC ? NT : 1); ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) accx[i][j][r] = 0.f;
    float* a0 = &acc[0][0][0];
    float* a1 = &acc[1][0][0];
    float* x0 = &accx[0][0][0];
    float* x1 = &accx[1][0][0];
    uint32_t A[3][2][4];   // [step % 3][m64 half][4]
#pragma unroll 1
    for (int ks = 0; ks < nstg; ++ks) {
      const int pos = (chead + sz <= RINGB) ? chead : 0;   // the producer's placement rule
      chead = pos + sz;
      const uint32_t sb = ring0 + pos;
      mb_wait(bar0 + 8 * slot, phase);
      uint32_t s6w[3] = {0u, 0u, 0u};
      if constexpr (S6) {   // the stage's 3 words of 6-bit scale codes (after the 4 chunks' code words)
#pragma unroll
        for (int i = 0; i < 3; ++i) s6w[i] = lds32(sb + KCH * WS_CODE + (i * 128 + w * 32 + lane) * 4);
      }
      const uint32_t dst0 = __shfl_sync(0xffffffffu, desc_lo(sb + WBA), 0);   // warp-uniform, once per stage
      uint4 q0 = lds128(sb + ((2 * w) * 32 + lane) * 16), q1 = lds128(sb + ((2 * w + 1) * 32 + lane) * 16);
      uint4 n0 = q0, n1 = q1;   // the next chunk's code words (prefetched one chunk ahead)
      uint32_t Sg[2];
      auto scales = [&](int c) {
        if constexpr (S6) {
          Sg[0] = scl6(s6w[0], s6w[1], s6w[2], 2 * c, c6);
          Sg[1] = scl6(s6w[0], s6w[1], s6w[2], 2 * c + 1, c6);
        } else {
          const uint32_t sw = lds32(sb + c * WS_CH + WS_CODE + (w * 32 + lane) * 4);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) Sg[mt] = __byte_perm(sw, 0, mt ? 0x4342 : 0x4140) * 16u + 0x77007700u;
        }
      };
      auto dq = [&](int st, uint32_t (&Ab)[2][4]) {
        const uint32_t w0 = st == 0 ? q0.x : st == 1 ? q0.y : st == 2 ? q0.z : q0.w;
        const uint32_t w1 = st == 0 ? q1.x : st == 1 ? q1.y : st == 2 ? q1.z : q1.w;
        dequant10(w0, Sg[0], Ab[0][0], Ab[0][1], Ab[0][2], Ab[0][3]);
        dequant10(w1, Sg[1], Ab[1][0], Ab[1][1], Ab[1][2], Ab[1][3]);
      };
      scales(0);
      if (KCH > 1) {
        const uint32_t cb1 = sb + 1 * (S6 ? WS_CODE : WS_CH);
        n0 = lds128(cb1 + ((2 * w) * 32 + lane) * 16); n1 = lds128(cb1 + ((2 * w + 1) * 32 + lane) * 16);
      }
      dq(0, A[0]);
#pragma unroll
      for (int s = 0; s < 4 * KCH; ++s) {
        const int c = s >> 2, st = s & 3;
        fence_acc<4 * NT>(a0); fence_acc<4 * NT>(a1);
        wg_fence();
        const uint64_t dd = desc_mk(dst0 + c * (NT * 64)) + 2u * st;   // the lo word never carries into the hi word
        WGM<8 * NT>::mma(a0, A[s % 3][0], dd);
        WGM<8 * NT>::mma(a1, A[s % 3][1], dd);
        wg_commit();
        if (s + 1 < 4 * KCH) {
          const int c1 = (s + 1) >> 2, st1 = (s + 1) & 3;
          if (st1 == 0) {   // entering chunk c1: its prefetched code words, its scales, prefetch chunk c1 + 1
            q0 = n0; q1 = n1;
            scales(c1);
            if (c1 + 1 < KCH) {
              const uint32_t cbn = sb + (c1 + 1) * (S6 ? WS_CODE : WS_CH);
              n0 = lds128(cbn + ((2 * w) * 32 + lane) * 16); n1 = lds128(cbn + ((2 * w + 1) * 32 + lane) * 16);
            }
          }
          dq(st1, A[(s + 1) % 3]);
        }
        wg_wait<1>();
        fence_acc<4 * NT>(a0); fence_acc<4 * NT>(a1);
        fence_a(A[(s + 2) % 3][0]); fence_a(A[(s + 2) % 3][1]);
      }
      wg_wait<0>();
      fence_acc<4 * NT>(a0); fence_acc<4 * NT>(a1);
      __syncwarp();
      if (NT < EPI_NT || ks + 1 < nstg) mb_arrive(bar0 + 8 * (SMAX + slot));   // every lane: its reads precede its arrival
      else { lastsb = sb; lastslot = slot; }
      if (++slot == SMAX) { slot = 0; phase ^= 1u; }
    }
    if constexpr (DC) {   // fold the odd-step chain into acc (after the pass's last wgmma completed)
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[i][j][r] += accx[i][j][r];
    }
  } else {
    // two accumulator chains per tile (the k16 halves of every 32-K step), folded after the pass
    float accy[2][NT][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) accy[i][j][r] = 0.f;
#pragma unroll 1
    for (int ks = 0; ks < nstg; ++ks) {
      const int pos = (chead + sz <= RINGB) ? chead : 0;   // the producer's placement rule
      chead = pos + sz;
      const uint32_t sb = ring0 + pos;
      mb_wait(bar0 + 8 * slot, phase);
      // the whole stage (code words, scales, B fragments) goes to registers first and the stage is released before
      // any dequant / MMA, so the producer refills the slot while this stage is computed
      uint32_t s6w[3] = {0u, 0u, 0u};
      if constexpr (S6) {   // the stage's 3 words of 6-bit scale codes (after the 4 chunks' code words)
#pragma unroll
        for (int i = 0; i < 3; ++i) s6w[i] = lds32(sb + KCH * WS_CODE + (i * 128 + w * 32 + lane) * 4);
      }
      uint4 qr[KCH][2], br[KCH][2][NT];
      uint32_t swr[KCH];
#pragma unroll
      for (int c = 0; c < KCH; ++c) {
        const uint32_t cb = sb + c * (S6 ? WS_CODE : WS_CH);
        qr[c][0] = lds128(cb + ((2 * w) * 32 + lane) * 16);
        qr[c][1] = lds128(cb + ((2 * w + 1) * 32 + lane) * 16);
        if constexpr (!S6) swr[c] = lds32(cb + WS_CODE + (w * 32 + lane) * 4);
        const uint32_t xb = sb + WBA + c * 128 + (lane & 7) * 512;   // exact copy: [row][chunk][64], rows of 512 B
#pragma unroll
        for (int jh = 0; jh < 2; ++jh)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            br[c][jh][nt] = ldsm4(xb + nt * 4096 + ((((jh << 2) | (lane >> 3)) ^ (lane & 7)) << 4));
      }
      __syncwarp();
      mb_arrive(bar0 + 8 * (SMAX + slot));   // every lane: its reads of the stage precede its own arrival
      if (++slot == SMAX) { slot = 0; phase ^= 1u; }
#pragma unroll
      for (int c = 0; c < KCH; ++c) {
        const uint4 q0 = qr[c][0], q1 = qr[c][1];
        uint32_t Sg[2];
        if constexpr (S6) {
          Sg[0] = scl6(s6w[0], s6w[1], s6w[2], 2 * c, c6);
          Sg[1] = scl6(s6w[0], s6w[1], s6w[2], 2 * c + 1, c6);
        } else {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) Sg[mt] = __byte_perm(swr[c], 0, mt ? 0x4342 : 0x4140) * 16u + 0x77007700u;
        }
#pragma unroll
        for (int jh = 0; jh < 2; ++jh) {
          uint32_t A[2][2][4];
          dequant10(jh ? q0.z : q0.x, Sg[0], A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
          dequant10(jh ? q0.w : q0.y, Sg[0], A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
          dequant10(jh ? q1.z : q1.x, Sg[1], A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
          dequant10(jh ? q1.w : q1.y, Sg[1], A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint4 b = br[c][jh][nt];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
              mma_bf16(acc[mt][nt], A[mt][0][0], A[mt][0][1], A[mt][0][2], A[mt][0][3], b.x, b.y);
              mma_bf16(accy[mt][nt], A[mt][1][0], A[mt][1][1], A[mt][1][2], A[mt][1][3], b.z, b.w);
            }
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[i][j][r] += accy[i][j][r];
  }
  if constexpr (NT >= EPI_NT) {
    // Compact epilogue: the accumulators go through the drained last stage's smem (thread-minor float4 per (m-tile,
    // n-tile), conflict-free) and one rolled loop over the n-tiles writes the outputs, instead of a fully unrolled
    // epilogue of 1-2 K instructions per n-tile count that ran once per item from a cold instruction cache.
    constexpr int SZC = ((KCH * WS_CH + 1023) / 1024) * 1024 + KCH * NT * 1024;   // the last stage's bytes
    constexpr int NP = NT * 4096 <= SZC ? 1 : 2;                                  // 2-chunk stages: two halves
    constexpr int NPN = (NT + NP - 1) / NP;
    const uint32_t eb = lastsb + (uint32_t)(w * 32 + lane) * 16u;
    // the 4 consumer warps have all finished reading the last stage (mma.sync warps run unsynchronized) before any
    // of them overwrites it
    asm volatile("bar.sync 1, 128;" ::: "memory");
    int jb[2] = {0, 0}, jx[2] = {0, 0};
    float w1a[2] = {0.f, 0.f}, w1b[2] = {0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      if (g1) {
        const int j = porder((tile0 + mt) * 8 + g);
        jb[mt] = (j >> 8) * R2 * 256 + ((j >> 6) & 3) * 64 + (j & 7);
        jx[mt] = (j >> 3) & 7;
      } else {
        w1a[mt] = 1.f + __bfloat162float(pnw[(tile0 + mt) * 16 + g]);
        w1b[mt] = 1.f + __bfloat162float(pnw[(tile0 + mt) * 16 + g + 8]);
      }
    }
#pragma unroll
    for (int part = 0; part < NP; ++part) {
      const int n0 = part * NPN;
#pragma unroll
      for (int i = 0; i < NPN; ++i) {
        if (n0 + i < NT) {
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) sts128f(eb + (uint32_t)((mt * NPN + i) * 2048), acc[mt][n0 + i < NT ? n0 + i : 0]);
        }
      }
      const int nn = NT - n0 < NPN ? NT - n0 : NPN;
#pragma unroll 1
      for (int i = 0; i < nn; ++i) {
        const int tk0 = (n0 + i) * 8 + 2 * t;
        const float4 v0 = lds128f(eb + (uint32_t)(i * 2048)), v1 = lds128f(eb + (uint32_t)((NPN + i) * 2048));
        if (g1) {   // GEMM1: SwiGLU in FP32 -> inter BF16 (stage-major, P-order, swizzled like X2)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tk = tk0 + h;
            if (tk < ntok) {
              const int pp = off + p0 + tk;
              __nv_bfloat16* ib = reinterpret_cast<__nv_bfloat16*>(outp) + (size_t)pp * 256;
#pragma unroll
              for (int mt = 0; mt < 2; ++mt) {
                const float4 v = mt ? v1 : v0;
                const float gt = (h ? v.y : v.x) * sc, up = (h ? v.w : v.z) * sc;
                ib[jb[mt] + ((jx[mt] ^ (pp & 7)) << 3)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              }
            }
          }
        } else {   // GEMM2: y BF16, and per pair the sum over this warp's 32 rows of (y (1 + w))^2 in FP32
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tk = tk0 + h;
            float sq = 0.f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
              const float4 v = mt ? v1 : v0;
              const float a = (h ? v.y : v.x) * sc, b = (h ? v.w : v.z) * sc;
              if (tk < ntok) {
                __nv_bfloat16* yy = reinterpret_cast<__nv_bfloat16*>(outp) + (size_t)(off + p0 + tk) * HID + (tile0 + mt) * 16 + g;
                yy[0] = __float2bfloat16(a);
                yy[8] = __float2bfloat16(b);
              }
              const float aw = a * w1a[mt], bw = b * w1b[mt];
              sq += aw * aw + bw * bw;
            }
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if (g == 0 && tk < ntok) atomicAdd(ssq + off + p0 + tk, sq);
          }
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem use, then the TMA refills the slot
    __syncwarp();
    mb_arrive(bar0 + 8 * (SMAX + lastslot));   // every lane: its scratch use of the last stage precedes its arrival
    return;
  }
  if constexpr (NT <= 2) {
    if (!g1 && sp >= 0 && (sp & 1)) {   // second K-half: add the first half's unscaled FP32 partial, then the usual epilogue
      if (lane == 0) { while (ld_acquire(spf + (sp >> 1)) == 0) __nanosleep(32); }
      __syncwarp();
      const float* pq = ysplit + (size_t)(sp >> 1) * 2048 + w * 32 + g;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tk = nt * 8 + 2 * t + h;
            if (tk < ntok) {
              acc[mt][nt][h] += __ldcg(pq + tk * 128 + mt * 16);
              acc[mt][nt][h + 2] += __ldcg(pq + tk * 128 + mt * 16 + 8);
            }
          }
    }
  }
  if (g1) {   // GEMM1: SwiGLU in FP32 -> inter BF16 (stage-major, P-order, swizzled like X2)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = nt * 8 + 2 * t + h;
          if (tk < ntok) {
            const float gt = acc[mt][nt][h] * sc, up = acc[mt][nt][h + 2] * sc;
            const float v = gt / (1.f + __expf(-gt)) * up;
            const int j = porder((tile0 + mt) * 8 + g), pp = off + p0 + tk;
            reinterpret_cast<__nv_bfloat16*>(outp)[((size_t)(j >> 8) * R2 + pp) * 256 + ((j >> 6) & 3) * 64 + ((((j >> 3) & 7) ^ (pp & 7)) << 3) + (j & 7)] =
                __float2bfloat16(v);
          }
        }
    return;
  }
  if (NT <= 2 && sp >= 0 && !(sp & 1)) {   // first K-half: unscaled FP32 partial ysplit[s][tk][row]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = nt * 8 + 2 * t + h;
          if (tk < ntok) {
            float* yp = ysplit + ((size_t)(sp >> 1) * 16 + tk) * 128 + w * 32 + mt * 16 + g;
            yp[0] = acc[mt][nt][h];
            yp[8] = acc[mt][nt][h + 2];
          }
        }
    return;
  }
  // GEMM2: y BF16, and per pair the sum over this warp's 32 rows of (y (1 + w))^2 in FP32 (post-expert norm)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = nt * 8 + 2 * t + h;
        if (tk < ntok) {
          __nv_bfloat16* yy = reinterpret_cast<__nv_bfloat16*>(outp) + (size_t)(off + p0 + tk) * HID + (tile0 + mt) * 16 + g;
          yy[0] = __float2bfloat16(acc[mt][nt][h] * sc);
          yy[8] = __float2bfloat16(acc[mt][nt][h + 2] * sc);
        }
      }
  float w1[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    w1[mt][0] = 1.f + __bfloat162float(pnw[(tile0 + mt) * 16 + g]);
    w1[mt][1] = 1.f + __bfloat162float(pnw[(tile0 + mt) * 16 + g + 8]);
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = 0.f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const float a = acc[mt][nt][h] * sc * w1[mt][0], b = acc[mt][nt][h + 2] * sc * w1[mt][1];
        v += a * a + b * b;
      }
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      const int tk = nt * 8 + 2 * t + h;
      if (g == 0 && tk < ntok) atomicAdd(ssq + off + p0 + tk, v);
    }
  }
}

// Dispatch on the pass's n-tile count: one inlined ws3_pass copy per NT that the kernel can see (NTMAX 8: 1..8;
// NTMAX 13: 1..13, the > 8 ones with KCHH-chunk stages).
template <int KCH, int NTMAX, int SMAX, int KCHH, int RINGB>
__device__ __forceinline__ void ws3_pass_nt(bool g1, int nt, uint32_t ring0, uint32_t bar0, int& chead, int& slot,
                                            uint32_t& phase, int w, int lane, int ntok, int off, int p0, int tile0,
                                            float sc, void* outp, float* ssq, const __nv_bfloat16* pnw, int R2,
                                            int sp, float* ysplit, const int* spf) {
#define WS_CASE(N, K) ws3_pass<N, K, SMAX, RINGB, 3, (NTMAX > 8 ? 4 : 0), ((K) == 4 ? XS6 : 0)>(g1, ring0, bar0, chead, ((K) * WS_CH + 1023) / 1024 * 1024 + (K) * (N) * 1024, slot, phase, w, lane, ntok, off, p0, tile0, sc, outp, ssq, pnw, R2, (N <= 2 ? sp : -1), (N <= 2 ? ysplit : nullptr), (N <= 2 ? spf : nullptr))
  if constexpr (NTMAX <= 8) {
    switch (nt) {
      case 1: WS_CASE(1, KCH); break;
      case 2: WS_CASE(2, KCH); break;
      case 3: WS_CASE(3, KCH); break;
      case 4: WS_CASE(4, KCH); break;
      case 5: WS_CASE(5, KCH); break;
      case 6: WS_CASE(6, KCH); break;
      case 7: WS_CASE(7, KCH); break;
      default: WS_CASE(8, KCH); break;
    }
  } else {
    static_assert(NTMAX == 13, "NTMAX 8 or 13");
    switch (nt) {
      case 1: WS_CASE(1, KCH); break;
      case 2: WS_CASE(2, KCH); break;
      case 3: WS_CASE(3, KCH); break;
      case 4: WS_CASE(4, KCH); break;
      case 5: WS_CASE(5, KCH); break;
      case 6: WS_CASE(6, KCH); break;
      case 7: WS_CASE(7, KCH); break;
      case 8: WS_CASE(8, KCH); break;
      case 9: WS_CASE(9, KCHH); break;
      case 10: WS_CASE(10, KCHH); break;
      case 11: WS_CASE(11, KCHH); break;
      case 12: WS_CASE(12, KCHH); break;
      default: WS_CASE(13, KCHH); break;
    }
  }
#undef WS_CASE
}

// The 32-bit mask of token i's local experts (global ids 0-31) from topk_ids (a call input that no kernel of the
// call writes; coherent loads).
__device__ __forceinline__ unsigned local_mask(const int* __restrict__ ids, int i) {
  const int4 p = __ldcg(reinterpret_cast<const int4*>(ids + i * 8));
  const int4 q = __ldcg(reinterpret_cast<const int4*>(ids + i * 8 + 4));
  const int v[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
  unsigned mk = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) mk |= (unsigned)v[k] < 32u ? (1u << v[k]) : 0u;
  return mk;
}

// ws3_kernel: the ring is a BYTE ring: a stage takes its weight bytes + 8 ntd rows x 128 B per chunk of activations,
// 1024-B aligned; SMAX slots (full / empty barrier + header each). Header of slot k: hdr[2k] = (item descriptor, p0,
// ntok, ks), hdr[2k + 1] = (byte offset of the stage in the ring, off, cnt, global scale * 256). The LPT order needs
// the routes per local expert: below M 224 (NTMAX 8) every CTA counts them from topk_ids (ids, M) before its PDL
// wait; from M 224 it reads the route kernel's counts (meta GCNT) after it.
template <int KCH, int NTMAX, int RINGB, int SMAX, int NB, int KCHH, int BAL>
__global__ void __launch_bounds__(192, NB) ws3_kernel(
    const uint8_t* __restrict__ w13, const float* __restrict__ gs13,
    const uint8_t* __restrict__ w2, const float* __restrict__ gs2,
    const __nv_bfloat16* __restrict__ X, int* __restrict__ meta,
    __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y, float* __restrict__ ssq,
    const __nv_bfloat16* __restrict__ pnw, int R2, const __grid_constant__ ActMaps am,
    float* __restrict__ ysplit, int splitcap, const int* __restrict__ ids, int M,
    const uint8_t* __restrict__ w13s, const uint8_t* __restrict__ w2s) {
  static_assert(KCH == 4 && (NTMAX <= 8 || KCHH == 2), "stage layouts: 4-chunk stages, 2-chunk above 8 n-tiles");
  static_assert((KCH * WS_CH) % 1024 == 0, "stage sizes: the consumers assume a 1024-B aligned weight part");
  constexpr int WB = KCH * WS_CH;
  constexpr int NSTG = 64 / KCH;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_pos[SMAX], s_sz[SMAX];
  __shared__ __align__(8) uint64_t s_pubfull[8], s_pubempty[8];   // consumer -> publisher ring
  __shared__ int4 s_pubinfo[8];   // (kind 0 GEMM1 / 1 split K-half / 2 end, slot, split index, row block)
  __shared__ int s_nsplit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t ring0 = su32(smem);
  int4* hdr = reinterpret_cast<int4*>(smem + RINGB);
  const uint32_t bar0 = su32(smem + RINGB + SMAX * 32);   // full[k] @ bar0 + 8 k, empty[k] @ bar0 + 8 (SMAX + k)
  constexpr bool PREC = NTMAX <= 8;   // M < 224: this kernel counts the routes itself (before its PDL wait)
  __shared__ int s_c0[32];
  if (PREC && tid < 32) s_c0[tid] = 0;
  __shared__ float s_gs[64];   // FP32 global scales * 256 (prepare-time weights): GEMM1 [0, 32), GEMM2 [32, 64)
  if (tid < 64) s_gs[tid] = __ldcg(tid < 32 ? gs13 + tid : gs2 + (tid - 32)) * 256.0f;
  if (tid == 0) {
    if (ring0 & 1023) __trap();
    // all-lane arrivals: empty[k] and pubfull[k] the 4 consumer warps' 128 lanes, pubempty[k] the publisher's 32
    for (int s = 0; s < SMAX; ++s) { mb_init(bar0 + 8 * s, 1); mb_init(bar0 + 8 * (SMAX + s), 128); }
    for (int k = 0; k < 8; ++k) { mb_init(su32(&s_pubfull[k]), 128); mb_init(su32(&s_pubempty[k]), 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (PREC) {   // routes per local expert from topk_ids (a call input that no kernel of the call writes)
    for (int i = tid; i < M; i += blockDim.x) {
      unsigned mk = local_mask(ids, i);
      while (mk) { atomicAdd(&s_c0[__ffs(mk) - 1], 1); mk &= mk - 1u; }
    }
    __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // M < 224 (PREC): the LPT order below needs only this CTA's own counts, so it is computed before the PDL wait
  if constexpr (!PREC) asm volatile("griddepcontrol.wait;" ::: "memory");
  __shared__ int s_exp[32], s_cnt[32], s_off[32], s_np[32], s_pst[32], s_p1[33], s_p2[33];
  if (warp == 0) {   // LPT order of the 32 local experts (count desc, then id); counts: own (M < 224) or the route kernel's
    const int c = PREC ? s_c0[lane] : __ldcg(meta + META_GCNT + lane);
    if (!PREC) { s_c0[lane] = c; __syncwarp(); }
    int rank = 0;
#pragma unroll
    for (int f = 0; f < 32; ++f) {
      const int cf = s_c0[f];   // broadcast smem reads instead of 32 shuffles
      rank += (cf > 0 && (cf > c || (cf == c && f < lane))) ? 1 : 0;
    }
    const unsigned nzm = __ballot_sync(0xffffffffu, c > 0);
    // np passes of pst pairs (balanced when BAL), every pass its own queue entry
    int np = 0, pst = NTMAX * 8;
    if (c > 0) {
      np = (c + NTMAX * 8 - 1) / (NTMAX * 8);
      if (BAL) pst = ((c + np - 1) / np + 7) & ~7;
      np = (c + pst - 1) / pst;
      s_exp[rank] = lane; s_cnt[rank] = c; s_off[rank] = lane * (R2 >> 5); s_np[rank] = np; s_pst[rank] = pst;
    }
    __syncwarp();
    const int nsl = __popc(nzm);
    const int own = lane < nsl ? s_np[lane] : 0;
    int v = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += u;
    }
    s_p1[lane] = 64 * (v - own);
    s_p2[lane] = 32 * (v - own);
    if (lane == 31) { s_p1[32] = 64 * v; s_p2[32] = 32 * v; }
    {   // K-split the GEMM2 items of the trailing LPT slots (one pass, <= 16 tokens): the queue's last items
      const bool ql = lane < nsl && s_np[lane] == 1 && s_cnt[lane] <= 16;
      const unsigned nq = __ballot_sync(0xffffffffu, lane < nsl && !ql);
      const int last = nq ? 31 - __clz((int)nq) : -1;
      const int ns0 = 32 * (nsl - 1 - last);
      const int ns = ns0 >= (int)(gridDim.x >> 1) ? min(ns0, splitcap) : 0;
      if (lane == 0) s_nsplit = ns;
    }
  }
  __syncthreads();
  if constexpr (PREC) asm volatile("griddepcontrol.wait;" ::: "memory");   // route_rank's X2, counters and ss
  const int nsp = s_nsplit;
  const int n1 = s_p1[32], n2 = s_p2[32];
  if (warp == 5) {   // publisher: GEMM1 item ends (fence + per-expert done count; the slot's last one discards its X2
                     // lines) and split first halves (fence + flag)
    for (int i = 0;; ++i) {
      const int k = i & 7;
      mb_wait(su32(&s_pubfull[k]), (uint32_t)((i >> 3) & 1));
      const volatile int* vpi = reinterpret_cast<volatile int*>(&s_pubinfo[k]);
      const int4 inf = make_int4(vpi[0], vpi[1], vpi[2], vpi[3]);
      if (inf.x == 2) break;
      int old = 0;
      if (inf.x == 0) {
        if (lane == 0) { __threadfence(); old = atomicAdd(meta + META_DONE + inf.y, 1); }
      } else {
        if (lane == 0) { __threadfence(); atomicAdd(meta + META_SPC + inf.z, 1); }
      }
      __syncwarp();
      mb_arrive(su32(&s_pubempty[k]));
      old = __shfl_sync(0xffffffffu, old, 0);
      if (inf.x == 0 && old + 1 == 64 * s_np[inf.y]) {   // the slot's last GEMM1 item: its X2 rows are dead
        // ws3 read them with an L2 evict_last policy: discard their lines (no write-back) so that none outlives the call
        __threadfence();
        const char* buf = reinterpret_cast<const char*>(X);
        const int rows = (s_cnt[inf.y] + 7) & ~7, r0 = s_off[inf.y];
#pragma unroll 1
        for (int q = lane; q < rows * 64; q += 32) {
          const char* a = buf + ((size_t)((q >> 2) & 15) * R2 + r0 + (q >> 6)) * 512 + (q & 3) * 128;
          asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
        }
      }
    }
    return;
  }
  if (warp == 4) {
    // ------------------------------------------------------------------ producer
    uint64_t pol_first, pol_last, pol_norm;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
    // The passes of a multi-pass expert run as separate queue items on any CTA in any order, so none of them is known
    // to be the last read: their weight copies use evict_normal (single-pass experts evict_first). evict_last is used
    // only for this call's X2 rows, which the publisher discards when the slot's GEMM1 items are done; inter rows are
    // read at evict_normal.
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    int slot = 0, tslot = 0, inflight = 0, head = 0;
    uint32_t tphase = 0;
    // byte-ring allocation (FIFO circular buffer). In-flight stages occupy [os, head) when the oldest one starts
    // below head (os < head), else [os, end) + [0, head) (os >= head, a wrap is pending); the free space is
    // [head, end) + [0, os) or [head, os). The stage goes at head, or at 0 when it fits there and not before the end;
    // otherwise the oldest stage is released (waited for, in order) and the test repeats. Returns the offset.
    auto alloc = [&](int sz) -> int {
      int cand;
      while (true) {
        if (inflight < SMAX) {
          if (inflight == 0) { cand = (head + sz <= RINGB) ? head : 0; break; }
          const int os = s_pos[tslot];
          if (os >= head) {
            if (head + sz <= os) { cand = head; break; }
          } else {
            if (head + sz <= RINGB) { cand = head; break; }
            if (sz <= os) { cand = 0; break; }
          }
        }
        mb_wait(bar0 + 8 * (SMAX + tslot), tphase);
        --inflight;
        if (++tslot == SMAX) { tslot = 0; tphase ^= 1u; }
      }
      if (lane == 0) { s_pos[slot] = cand; s_sz[slot] = sz; }
      __syncwarp();
      head = cand + sz; ++inflight;
      return cand;
    };
    bool first = true;
    while (true) {
      int item = 0;   // first item = blockIdx.x, then gridDim.x + the queue counter
      if (lane == 0) item = first ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(meta + META_CTR1, 1);
      item = __shfl_sync(0xffffffffu, item, 0);
      first = false;
      if (item >= n1 + n2 + nsp) {
        alloc(0);
        const uint32_t fb = bar0 + 8 * slot;
        if (lane == 0) hdr[2 * slot] = make_int4(-1, 0, 0, 0);
        __syncwarp();
        if (lane == 0) mb_arrive(fb);
        break;
      }
      const bool g1 = item < n1;
      int it = g1 ? item : item - n1;
      if (NTMAX > 8 && g1) {   // M >= 224: GEMM1 items zipped (first wave half LPT front / half LPT middle, then alternating)
        const int G = (int)gridDim.x, h = (n1 + 1) >> 1, hw = min(G >> 1, h);
        if (it < 2 * hw) it = it < hw ? it : h + (it - hw);
        else { const int r = it - 2 * hw; it = (r & 1) ? h + hw + (r >> 1) : hw + (r >> 1); }
      }
      int sph = 0;   // 0 = whole item; else 2 + (2 x split index + K-half)
      if (!g1 && it >= n2 - nsp) {   // [S first K-halves][S second K-halves]
        const int q = it - (n2 - nsp), hh = q >= nsp ? 1 : 0, s = q - hh * nsp;
        it = n2 - nsp + s; sph = 2 + 2 * s + hh;
      }
      const int* pfx = g1 ? s_p1 : s_p2;
      const int slt = __popc(__ballot_sync(0xffffffffu, pfx[lane] <= it)) - 1;
      const int npass = s_np[slt];
      const int jj = it - pfx[slt];
      const int rb = npass == 1 ? jj : jj / npass;
      const int ps = jj - rb * npass;
      const int desc = (g1 ? (1 << 30) : 0) | (sph << 16) | (slt << 8) | rb;
      const int e = s_exp[slt], cnt = s_cnt[slt];
      const int off = s_off[slt];
      const float scl = s_gs[(g1 ? 0 : 32) + e];
      constexpr bool S6K = XS6;   // every 4-chunk stage reads the S6 tiles w13s / w2s (17920 B); 2-chunk stages w13 / w2
      constexpr int WBC = S6K ? S6_STAGE : WB;                        // weight bytes per 4-chunk stage
      constexpr size_t BLKB = S6K ? (size_t)16 * S6_STAGE : (size_t)64 * WS_CH;   // bytes per 128-row block
      const uint8_t* wsrc = g1 ? w13s + ((size_t)e * 64 + rb) * BLKB : w2s + ((size_t)e * 32 + rb) * BLKB;
      const uint8_t* wsrc8 = g1 ? w13 + ((size_t)e * 64 + rb) * (64 * WS_CH) : w2 + ((size_t)e * 32 + rb) * (64 * WS_CH);
      if (!g1) {
        while (ld_acquire(meta + META_DONE + slt) < 64 * npass) __nanosleep(128);
        asm volatile("fence.proxy.async.global;" ::: "memory");   // inter (generic stores) is read by TMA
        __syncwarp();
      }
      const int pstep = s_pst[slt];
      const int p0 = ps * pstep;
      const int ntok = min(pstep, cnt - p0);
      const uint64_t pol = npass == 1 ? pol_first : pol_norm;
      const int ntd = (ntok + 7) >> 3;
      const int chb = ntd * 8 * 128;                         // activation bytes per 64-K chunk (dense rows)
      if (NTMAX <= 8 || ntd <= 8) {   // 4-chunk stages: one weight bulk copy + one activation tensor box per stage
        const int szc = (WB + KCH * chb + 1023) & ~1023;   // = the consumers' stage size for ntd n-tiles
        // mma.sync passes (ntd below the consumers' RS-wgmma threshold): one bulk copy of exactly ntok rows x 4 chunks
        // (contiguous in the stage-major layout); the stage keeps its ring size
        constexpr int WGT = 3;
        const bool exa = ntd < WGT;
        const uint32_t actb = exa ? (uint32_t)ntok * 512u : (uint32_t)(KCH * chb);
        const __nv_bfloat16* asrc = (g1 ? X : (const __nv_bfloat16*)inter) + (size_t)(off + p0) * 256;
        const int ks0 = sph ? ((sph - 2) & 1) * (NSTG / 2) : 0, ks1 = sph ? ks0 + NSTG / 2 : NSTG;
#pragma unroll 1
        for (int ks = ks0; ks < ks1; ++ks) {
          const int pos = alloc(szc);
          const uint32_t sb = ring0 + pos;
          const uint32_t fb = bar0 + 8 * slot;
          if (lane == 0) {
            hdr[2 * slot] = make_int4(desc, p0, ntok, ks);
            hdr[2 * slot + 1] = make_int4(pos, off, cnt, __float_as_int(scl));
            mb_expect(fb, WBC + actb);
            bulk_g2s(sb, wsrc + (size_t)ks * WBC, WBC, fb, pol);
            if (exa) bulk_g2s(sb + WB, asrc + (size_t)ks * R2 * 256, actb, fb, g1 ? pol_last : pol_norm);
            else tma_act(sb + WB, &am.m[g1 ? 0 : 1][ntd - 1], off + p0, ks * KCH, fb, g1 ? pol_last : pol_norm);
          }
          __syncwarp();
          if (++slot == SMAX) slot = 0;
        }
      } else if constexpr (NTMAX > 8) {   // > 8 n-tiles (ntd 9..13): KCHH-chunk stages (split items never get here)
        constexpr int WBH = KCHH * WS_CH, WBAH = (WBH + 1023) & ~1023, NSTGH = 64 / KCHH;
        const int szh = (WBAH + KCHH * chb + 1023) & ~1023;
#pragma unroll 1
        for (int ks = 0; ks < NSTGH; ++ks) {
          const int pos = alloc(szh);
          const uint32_t sb = ring0 + pos;
          const uint32_t fb = bar0 + 8 * slot;
          if (lane == 0) {
            hdr[2 * slot] = make_int4(desc, p0, ntok, ks);
            hdr[2 * slot + 1] = make_int4(pos, off, cnt, __float_as_int(scl));
            mb_expect(fb, WBH + KCHH * chb);
            bulk_g2s(sb, wsrc8 + (size_t)ks * WBH, WBH, fb, pol);
            tma_act(sb + WBAH, &am.h[g1 ? 0 : 1][ntd - 9], off + p0, ks * KCHH, fb, g1 ? pol_last : pol_norm);
          }
          __syncwarp();
          if (++slot == SMAX) slot = 0;
        }
      }
    }
    return;
  }
  // -------------------------------------------------------------------- consumers (warps 0-3)
  int npub = 0;   // entries handed to the publisher
  auto post = [&](int kind, int a, int b, int c) {
    const int k = npub & 7;
    if (npub >= 8) mb_wait(su32(&s_pubempty[k]), (uint32_t)(((npub >> 3) - 1) & 1));
    if (warp == 0 && lane == 0) s_pubinfo[k] = make_int4(kind, a, b, c);
    __syncwarp();
    mb_arrive(su32(&s_pubfull[k]));
    ++npub;
  };
  int slot = 0, chead = 0;   // chead: the consumers' copy of the producer's ring head
  uint32_t phase = 0;
  while (true) {
    mb_wait(bar0 + 8 * slot, phase);
    const int4 h = hdr[2 * slot];
    if (h.x < 0) { post(2, 0, 0, 0); break; }
    const int p0 = h.y, ntok = h.z;
    const bool g1 = (h.x >> 30) & 1;
    const int slt = (h.x >> 8) & 255, rb = h.x & 255;
    const int sph = (h.x >> 16) & 0x3FFF, sp = sph ? sph - 2 : -1;
    const int4 h2 = hdr[2 * slot + 1];
    const int off = h2.y;
    const float scl = __int_as_float(h2.w);
    const int tile0 = rb * 8 + warp * 2;
    const int nt = (ntok + 7) >> 3;
    ws3_pass_nt<KCH, NTMAX, SMAX, KCHH, RINGB>(g1, nt, ring0, bar0, chead, slot, phase, warp, lane, ntok, off, p0, tile0, scl,
                                        g1 ? (void*)inter : (void*)y, ssq, pnw, R2, sp, ysplit, meta + META_SPC);
    if (g1) post(0, slt, 0, 0);                                  // the publisher fences and counts it
    else if (sp >= 0 && !(sp & 1)) post(1, slt, sp >> 1, rb);    // a first K-half's partial: fence + flag
  }
}

// Deterministic pair rows (no atomics): the rank of token t's route to local expert e in e's pair block is the number
// of tokens t' < t whose 8 routes include e, and its pair row is e * Tp + rank (a token's 8 experts are distinct; a
// repeated one would just share a row). Every thread of a 256-thread CTA calls pair_rows(); s_pp[k] = the pair row of
// route k or -1 (non-local) afterwards. Reads only topk_ids, a call input that no kernel of the call writes.
__device__ __forceinline__ void pair_rows(const int* __restrict__ ids, int t, int Tp, int* s_pp, int (*s_part)[8]) {
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int4 a = __ldcg(reinterpret_cast<const int4*>(ids + t * 8));
  const int4 b = __ldcg(reinterpret_cast<const int4*>(ids + t * 8 + 4));
  const int me[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  int c[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // warp totals (ballot counts)
  for (int i0 = 0; i0 < t; i0 += 256) {   // CTA-uniform bound: every lane takes part in the ballots
    const unsigned mk = i0 + tid < t ? local_mask(ids, i0 + tid) : 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) c[k] += __popc(__ballot_sync(0xffffffffu, (mk >> (me[k] & 31)) & 1u));
  }
  if (l == 0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) s_part[w][k] = c[k];
  }
  __syncthreads();
  if (tid < 8) {
    int r = 0;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) r += s_part[ww][tid];
    const int e = __ldcg(ids + t * 8 + tid);
    s_pp[tid] = (unsigned)e < 32u ? e * Tp + r : -1;
  }
  __syncthreads();
}

// route_rank_kernel: grid M, 256 threads, one CTA per token (plain launch). Pair rows from pair_rows(); ss[pp] = 0
// (the GEMM2 epilogue accumulates the post-norm sum of squares there); every thread copies its 4 BF16 elements of the x row
// into each local pair row of X2 (stage-major): element k of pair pp at ((k >> 8) * R2 + pp) * 256 + ((k >> 6) & 3) * 64
// + ((((pk >> 3) & 7) ^ (pp & 7)) << 3) + (pk & 7), pk = porder(k). CTA 0 zeroes the ws kernel's item counter, per-slot GEMM1 done counters and split flags,
// and, from M 224 (hist), writes the per-expert route counts (GCNT, the NTMAX 13 ws kernel's LPT order) for this call
// (its own rank scan is empty); below M 224 the ws kernel counts the routes itself before its PDL wait.
__global__ void __launch_bounds__(256) route_rank_kernel(const __nv_bfloat16* __restrict__ x,
                                                        const int* __restrict__ ids, int T, int* __restrict__ meta,
                                                        float* __restrict__ ss, __nv_bfloat16* __restrict__ X,
                                                        int hist) {
  __shared__ int s_pp[8], s_part[8][8], s_hist[32];
  const int Tp = (T + 7) & ~7, R2 = 32 * Tp;
  const int tid = threadIdx.x;
  const int t = blockIdx.x;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t == 0 && tid < 32) {   // this call's ws kernel: zero item counter + GEMM1 done counters
    meta[META_DONE + tid] = 0;
    if (tid == 0) meta[META_CTR1] = 0;
  }
  if (t == 0) {   // split flags of this call's ws kernel
    meta[META_SPC + tid] = 0;
    meta[META_SPC + 256 + tid] = 0;
  }
  uint2 xv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xv[j] = __ldcg(reinterpret_cast<const uint2*>(x + (size_t)t * HID + (j * 256 + tid) * 4));
  if (hist && t == 0) {   // per-expert counts of this call (M >= 224: the ws kernel reads them)
    if (tid < 32) s_hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < T; i += 256) {
      unsigned mk = local_mask(ids, i);
      while (mk) { atomicAdd(&s_hist[__ffs(mk) - 1], 1); mk &= mk - 1u; }
    }
    __syncthreads();
    if (tid < 32) meta[META_GCNT + tid] = s_hist[tid];
  }
  pair_rows(ids, t, Tp, s_pp, s_part);
  if (tid < 8 && s_pp[tid] >= 0) ss[s_pp[tid]] = 0.f;
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    const int pp = s_pp[i];
    if (pp < 0) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int k = (j * 256 + tid) * 4, pk = porder(k);   // k, k+1 at pk; k+2, k+3 at pk + 8
      const size_t base = ((size_t)(k >> 8) * R2 + pp) * 256 + ((k >> 6) & 3) * 64;   // [16][R2][4][64]
      *reinterpret_cast<uint32_t*>(X + base + (((((pk >> 3) & 7)) ^ (pp & 7)) << 3) + (pk & 7)) = xv[j].x;
      *reinterpret_cast<uint32_t*>(X + base + (((((pk >> 3) & 7) + 1) ^ (pp & 7)) << 3) + (pk & 7)) = xv[j].y;
    }
  }
}

// combine4r_kernel: grid (M, 4), 256 threads: CTA (m, q) writes out[m, 1024 q .. 1024 q + 1023]; thread = 4
// consecutive columns: out = sum_k tw[m, k] * y[p_k] * (1 + w) * rsqrt(ss[p_k] / 4096 + 1e-8) (ss from the GEMM2
// epilogue). Before griddepcontrol.wait: (1 + w) from the BF16 weight, and the pair rows p_k (pair_rows(), the route
// kernel's rule) and tw from topk_ids / topk_weights, call inputs that no kernel of the call writes. After it: ss and y
// (predecessor outputs) with coherent loads; zeroes the per-expert counts for the next call.
__global__ void __launch_bounds__(256, 8) combine4r_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids,
                                                        int T, const float* __restrict__ topk_w,
                                                        const float* __restrict__ ss, const __nv_bfloat16* __restrict__ pnw,
                                                        __nv_bfloat16* __restrict__ out, int* __restrict__ meta_gcnt) {
  __shared__ int s_pp[8], s_part[8][8];
  __shared__ float s_tw[8];
  const int m = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x < 8) s_tw[threadIdx.x] = __ldcg(topk_w + m * 8 + threadIdx.x);
  pair_rows(ids, m, (T + 7) & ~7, s_pp, s_part);   // ends with __syncthreads: s_pp and s_tw are visible
  const uint2 raw = *reinterpret_cast<const uint2*>(pnw + col);   // (1 + w): a weight, read after the rank scan
  const __nv_bfloat162 wlo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 whi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  const float w0 = 1.f + __low2float(wlo), w1 = 1.f + __high2float(wlo);
  const float w2 = 1.f + __low2float(whi), w3 = 1.f + __high2float(whi);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (m == 0 && blockIdx.y == 0 && threadIdx.x < 32) meta_gcnt[threadIdx.x] = 0;   // the route's per-expert counts
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int pk = s_pp[k];
    if (pk < 0) continue;
    const float r = rsqrtf(__ldcg(ss + pk) * (1.f / HID) + 1e-8f) * s_tw[k];
    const uint2 q = __ldcg(reinterpret_cast<const uint2*>(y + (size_t)pk * HID + col));
    const __nv_bfloat162 qlo = *reinterpret_cast<const __nv_bfloat162*>(&q.x);
    const __nv_bfloat162 qhi = *reinterpret_cast<const __nv_bfloat162*>(&q.y);
    const float v0 = __low2float(qlo), v1 = __high2float(qlo), v2 = __low2float(qhi), v3 = __high2float(qhi);
    a0 += v0 * w0 * r; a1 += v1 * w1 * r; a2 += v2 * w2 * r; a3 += v3 * w3 * r;
  }
  __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1);
  __nv_bfloat162 hi = __floats2bfloat162_rn(a2, a3);
  uint2 pk2;
  pk2.x = *reinterpret_cast<uint32_t*>(&lo);
  pk2.y = *reinterpret_cast<uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(out + (size_t)m * HID + col) = pk2;
}

static cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream(); }
static int num_sms() {
  static int n = 0;
  if (n == 0) { int d = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); }
  return n;
}
static void set_pdl(cudaLaunchConfig_t& lc, cudaLaunchAttribute* la, int allow) {
  if (allow) {
    la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    la[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = la; lc.numAttrs = 1;
  } else {
    lc.attrs = nullptr; lc.numAttrs = 0;
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 tm_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (fn == nullptr) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
// X2 / inter are stage-major [16 stages][R2 rows][4 chunks][64 bf16] (16-B units pre-swizzled per pair row); the 4D
// maps {64, R2, 4, 16} (strides 512 B, 128 B, 512 R2 B) give one box per pass height (8 ntd rows) that lands as
// [chunk][row][64] in smem.
static void make_act_maps(ActMaps& am, const void* X, const void* inter, int R2) {
  auto enc = tm_encode();
  for (int b = 0; b < 2; ++b)
    for (int n = 1; n <= 8; ++n) {
      cuuint64_t dims[4] = {64, (cuuint64_t)R2, 4, 16};
      cuuint64_t strides[3] = {512, 128, (cuuint64_t)R2 * 512};
      cuuint32_t box[4] = {64, (cuuint32_t)(8 * n), 4, 1};
      cuuint32_t es[4] = {1, 1, 1, 1};
      CUresult r = enc(&am.m[b][n - 1], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(b ? inter : X), dims,
                       strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
    }
  for (int b = 0; b < 2; ++b)
    for (int i = 0; i < 5; ++i) {   // passes of 9..13 n-tiles, 2-chunk stages
      cuuint64_t dims[4] = {64, (cuuint64_t)R2, 4, 16};
      cuuint64_t strides[3] = {512, 128, (cuuint64_t)R2 * 512};
      cuuint32_t box[4] = {64, (cuuint32_t)(8 * (9 + i)), 2, 1};
      cuuint32_t es[4] = {1, 1, 1, 1};
      CUresult r = enc(&am.h[b][i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(b ? inter : X), dims,
                       strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
    }
}

template <int KCH, int NTMAX, int RINGB, int SMAX, int NB, int KCHH, int BAL>
static void launch_ws3(const torch::Tensor& w13, const torch::Tensor& gs13, const torch::Tensor& w2,
                       const torch::Tensor& gs2, const torch::Tensor& X, torch::Tensor& meta,
                       torch::Tensor& inter, torch::Tensor& y, float* ssq, const __nv_bfloat16* pnw, int R2,
                       float* ysplit, int splitcap, const int* ids, int M, const torch::Tensor& w13s,
                       const torch::Tensor& w2s) {
  constexpr int SMEM = RINGB + SMAX * 32 + SMAX * 16 + 64;
  ActMaps am;
  memset(&am, 0, sizeof(am));
  make_act_maps(am, X.data_ptr(), inter.data_ptr(), R2);
  auto kern = ws3_kernel<KCH, NTMAX, RINGB, SMAX, NB, KCHH, BAL>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
  static int nb = 0;
  if (nb == 0) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 192, SMEM);
    TORCH_CHECK(nb >= 1, "ws3_kernel does not fit on an SM");
    if (nb > NB) nb = NB;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(num_sms() * nb); lc.blockDim = dim3(192); lc.dynamicSmemBytes = SMEM; lc.stream = cur_stream();
  cudaLaunchAttribute la[1];
  set_pdl(lc, la, 1);
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint8_t*>(w13.data_ptr()), gs13.data_ptr<float>(),
                     reinterpret_cast<const uint8_t*>(w2.data_ptr()), gs2.data_ptr<float>(),
                     reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), meta.data_ptr<int>(),
                     reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ssq, pnw, R2, am, ysplit,
                     std::min(splitcap, num_sms() * nb), ids, M, reinterpret_cast<const uint8_t*>(w13s.data_ptr()),
                     reinterpret_cast<const uint8_t*>(w2s.data_ptr()));
}

}  // namespace moebig

// One MoE call at M >= 49 = route_rank_kernel (grid M) -> ws3_kernel (persistent, PDL) -> combine4r_kernel (PDL):
// NTMAX 13 (104-token) passes at M >= 224, NTMAX 8 below, balanced at every M; every 4-chunk stage reads the 6-bit-scale tiles (w13s / w2s, or
// the 8-bit ones in the fallback build), the NTMAX 13 kernel's 2-chunk stages the 8-bit tiles (w13 / w2).
void big_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                  torch::Tensor w2, torch::Tensor gs2, torch::Tensor w13s, torch::Tensor w2s, torch::Tensor pnw,
                  torch::Tensor meta, torch::Tensor ss, torch::Tensor X2, torch::Tensor inter, torch::Tensor y, torch::Tensor out) {
  const int M = (int)x.size(0);
  const int R2 = 32 * ((M + 7) & ~7);
  const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr());
  {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(M); lc.blockDim = dim3(256); lc.dynamicSmemBytes = 0; lc.stream = moebig::cur_stream();
    cudaLaunchAttribute la[1];
    moebig::set_pdl(lc, la, 0);
    cudaLaunchKernelEx(&lc, moebig::route_rank_kernel, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                       (const int*)ids.data_ptr<int>(), M, meta.data_ptr<int>(), ss.data_ptr<float>(),
                       reinterpret_cast<__nv_bfloat16*>(X2.data_ptr()), M >= 224 ? 1 : 0);
  }
  // FP32 K-half partials of the split GEMM2 items, [2 x SMs][16 tokens][128 rows]
  const int scap = 2 * moebig::num_sms();
  auto ysp = torch::empty({(int64_t)scap * 2048}, x.options().dtype(torch::kFloat32));
  TORCH_CHECK(meta.numel() >= META_SPC + 512 && scap <= 512, "meta too small for the split flags");
  if (M >= 224) moebig::launch_ws3<4, 13, 112640, 8, 2, 2, 1>(w13, gs13, w2, gs2, X2, meta, inter, y, ss.data_ptr<float>(), pw, R2, ysp.data_ptr<float>(), scap, (const int*)ids.data_ptr<int>(), M, w13s, w2s);
  else moebig::launch_ws3<4, 8, 112640, 4, 2, 4, 1>(w13, gs13, w2, gs2, X2, meta, inter, y, ss.data_ptr<float>(), pw, R2, ysp.data_ptr<float>(), scap, (const int*)ids.data_ptr<int>(), M, w13s, w2s);
  {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(M, 4); lc.blockDim = dim3(256); lc.dynamicSmemBytes = 0; lc.stream = moebig::cur_stream();
    cudaLaunchAttribute la[1];
    moebig::set_pdl(lc, la, 1);
    cudaLaunchKernelEx(&lc, moebig::combine4r_kernel, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                       (const int*)ids.data_ptr<int>(), M, (const float*)tw.data_ptr<float>(),
                       (const float*)ss.data_ptr<float>(), pw, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                       meta.data_ptr<int>() + META_GCNT);
  }
}

"""
_BIG_DECL = r"""
void big_run(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                  torch::Tensor w2, torch::Tensor gs2, torch::Tensor w13s, torch::Tensor w2s, torch::Tensor pnw,
                  torch::Tensor meta, torch::Tensor ss, torch::Tensor X2, torch::Tensor inter, torch::Tensor y, torch::Tensor out);
"""
_BIG_EXT_NAME = "muse_moe_bigk8_sm4b"


def _big_build(s6=True):
    """Build the extension: XS6 1 (S6 scale codes in every 4-chunk stage) or the 8-bit-scale fallback variant."""
    t0 = time.perf_counter()
    name = _BIG_EXT_NAME + ("" if s6 else "_s8")
    src = _BIG_CU if s6 else _BIG_CU.replace("#define XS6 1\n", "#define XS6 0\n")
    mod = load_inline(name=name, cpp_sources=_BIG_DECL, cuda_sources=src,
                      functions=["big_run"], extra_cuda_cflags=_CUDA_FLAGS, verbose=False)
    print(f"[moe M>=49] load_inline build of {name}: {time.perf_counter() - t0:.1f} s", flush=True)
    return mod


def _big_dq8r_words(w):
    """Code words (int32, _pack_expert's dequant8 layout) -> the dequant8r layout: a lossless re-placement of the 8 E2M1 codes of
    each word (pair 0 stays at bits 6-8 / 22-24 + signs 15 / 31; pair 1 -> 0-2 / 16-18 + 9 / 25; pair 2 -> 3-5 /
    19-21 + 10 / 26; pair 3 -> 11-13 / 27-29 + 14 / 30). Asserts that dequant8r's four extracted bf16x2 bit patterns
    equal dequant8's for every word, so every dequantized BF16 weight is unchanged."""
    M = 0x81C081C0
    q = w.to(torch.int64) & 0xFFFFFFFF
    r0 = q & M
    r1 = (q << 3) & M
    r2 = (q << 6) & M
    r3 = ((q >> 4) & 0x00C000C0) | ((q >> 5) & 0x01000100) | ((q << 1) & 0x80008000)
    n = (r0 | (r1 >> 6) | ((r2 & 0x01C001C0) >> 3) | ((r2 & 0x80008000) >> 5) | ((r3 & 0x01C001C0) << 5)
         | ((r3 & 0x80008000) >> 1))
    assert torch.equal(n & M, r0)
    assert torch.equal((n << 6) & M, r1)
    assert torch.equal(((n << 3) & 0x01C001C0) | ((n << 5) & 0x80008000), r2)
    assert torch.equal(((n >> 5) & 0x01C001C0) | ((n << 1) & 0x80008000), r3)
    return ((n + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _big_dq10_words(n):
    """dequant8r-layout code words (int32) -> the dq10 layout (dequant10): pair 0 stays at bits 6-8 /
    22-24 + signs 15 / 31; pair 1 -> 3-5 / 19-21 + 12 / 28; pair 2 -> magnitudes 0-2 / 16-18, signs 14 / 30; pair 3 ->
    magnitudes 9-11 / 25-27, signs 13 / 29. A lossless permutation of the 32 bits of every word; asserts that dequant10's
    four extracted bf16x2 patterns equal dequant8r's for every word (so every dequantized BF16 weight is unchanged)."""
    M = 0x81C081C0
    q = n.to(torch.int64) & 0xFFFFFFFF
    r0 = q & M
    r1 = (q << 6) & M
    r2 = ((q << 3) & 0x01C001C0) | ((q << 5) & 0x80008000)
    r3 = ((q >> 5) & 0x01C001C0) | ((q << 1) & 0x80008000)
    m = r0 | (r1 >> 3) | ((r2 & 0x01C001C0) >> 6) | ((r2 & 0x80008000) >> 1) | ((r3 & 0x01C001C0) << 3) | ((r3 & 0x80008000) >> 2)
    assert torch.equal(m & M, r0)
    assert torch.equal((m << 3) & M, r1)
    assert torch.equal((((m & 0x40074007) * 66) & 0xFFFFFFFF) & M, r2)
    assert torch.equal(((m >> 3) & 0x01C001C0) | ((m << 2) & 0x80008000), r3)
    return ((m + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _big_dq8_words(m):
    """dq10-layout code words (int32) -> the dq8 layout (dequant10's 8-op form): pair 0 stays at bits 6-8 / 22-24 +
    signs 15 / 31; pair 1 rotated left by 3, pair 2 rotated left by 6; pair 3's bf16 bits {6, 7, 8, 15} / {22, 23, 24,
    31} at bits {3, 4, 0, 1} / {19, 20, 16, 17} (one multiply by 2^3 + 2^8 + 2^14 moves them back). A lossless
    permutation of the 32 bits of every word; asserts that the four extracted bf16x2 patterns equal dq10's for every
    word (so every dequantized BF16 weight is unchanged)."""
    M, F = 0x81C081C0, 0xFFFFFFFF
    q = m.to(torch.int64) & F
    r0 = q & M
    r1 = (q << 3) & M
    r2 = (((q & 0x40074007) * 66) & F) & M
    r3 = ((q >> 3) & 0x01C001C0) | ((q << 2) & 0x80008000)

    def rotl(x, k):
        return ((x << k) | (x >> (32 - k))) & F

    def rotr(x, k):
        return ((x >> k) | (x << (32 - k))) & F
    w = r0 | rotl(r1, 3) | rotl(r2, 6)
    for t, s in ((6, 3), (7, 4), (8, 0), (15, 1), (22, 19), (23, 20), (24, 16), (31, 17)):
        w = w | (((r3 >> t) & 1) << s)
    assert torch.equal(w & M, r0)
    assert torch.equal(rotr(w, 3) & M, r1)
    assert torch.equal(rotr(w, 6) & M, r2)
    assert torch.equal((((w & 0x001B001B) * 16648) & F) & M, r3)
    return ((w + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _big_repack(q, s, nrb):
    """One expert: _pack_expert's words (code words q int32 [tiles * 64 * 32 * 4], scale words s int32
    [tiles / 2 * 64 * 32]) -> int32 [nrb, 64, 1152]: per (128-row block, 64-K chunk) 8 tiles x 512 B of code words
    (dq8 placement) then 4 tile pairs x 128 B of E4M3 scale bytes. A lossless permutation of the codes and
    scale bytes."""
    qq = q.view(nrb, 8, 64, 128).permute(0, 2, 1, 3).reshape(nrb, 64, 1024)
    ss = s.view(nrb, 4, 64, 32).permute(0, 2, 1, 3).reshape(nrb, 64, 128)
    return torch.cat([_big_dq8_words(_big_dq10_words(_big_dq8r_words(qq))), ss], dim=-1).contiguous()


def _big_s6_tiles(wb):
    """8-bit-scale tiles [E, nrb, 64 chunks, 1152 int32] (per chunk 1024 code words + 128 scale words, scale word L =
    lane w * 32 + l holding the bytes (tile 2w rows g / g+8, tile 2w+1 rows g / g+8)) -> S6 stage tiles
    [E, nrb, 16, 4480 int32]: per 4-chunk stage the 4 x 1024 code words, then 3 x 128 words of 6-bit scale codes (word
    i of lane L at i * 128 + L). None when a scale byte is outside [0x40, 0x7F] or a decoded multiplier differs from
    the 8-bit one (checked for every stage, lane, chunk and tile pair; then prepare keeps the 8-bit tiles)."""
    E, nrb = wb.shape[0], wb.shape[1]
    out = torch.empty((E, nrb, 16, 4480), dtype=torch.int32, device=wb.device)
    M32 = (1 << 32) - 1
    for e in range(E):
        t = wb[e]
        sc = t[:, :, 1024:].reshape(nrb, 16, 4, 128).to(torch.int64) & M32       # [blk, stage, chunk c, lane L]
        by = torch.stack([(sc >> (8 * i)) & 0xFF for i in range(4)], dim=-1)    # [blk, stage, c, L, byte]
        if int(by.min()) < 0x40 or int(by.max()) > 0x7F:
            return None
        a = by - 0x40

        def A(c, mt, h):
            return a[:, :, c, :, 2 * mt + h]
        w0 = ((A(0, 0, 0) << 4) | (A(0, 1, 0) << 10) | (A(3, 0, 0) & 0xF) |
              (A(0, 0, 1) << 20) | (A(0, 1, 1) << 26) | ((A(3, 0, 1) & 0xF) << 16)) & M32
        w1 = ((A(1, 0, 0) << 4) | (A(1, 1, 0) << 10) | (A(3, 0, 0) >> 4) | ((A(3, 1, 0) & 3) << 2) |
              (A(1, 0, 1) << 20) | (A(1, 1, 1) << 26) | ((A(3, 0, 1) >> 4) << 16) | ((A(3, 1, 1) & 3) << 18)) & M32
        w2 = ((A(2, 0, 0) << 4) | (A(2, 1, 0) << 10) | (A(3, 1, 0) >> 2) |
              (A(2, 0, 1) << 20) | (A(2, 1, 1) << 26) | ((A(3, 1, 1) >> 2) << 16)) & M32
        M, C = 0x03F003F0, 0x78007800
        dec = [w0 & M, (w0 >> 6) & M, w1 & M, (w1 >> 6) & M, w2 & M, (w2 >> 6) & M,
               ((w0 & 0x000F000F) << 4) | ((w1 & 0x00030003) << 8), ((w1 & 0x000C000C) << 2) | ((w2 & 0x000F000F) << 6)]
        for j in range(8):
            c, mt = j >> 1, j & 1
            if j >= 6:
                c, mt = 3, j - 6
            old = ((by[:, :, c, :, 2 * mt] | (by[:, :, c, :, 2 * mt + 1] << 16)) * 16 + 0x77007700) & M32
            if not torch.equal(dec[j] & C, torch.zeros_like(dec[j])) or not torch.equal(((dec[j] | C) + 0x03000300) & M32, old):
                return None
        words = torch.stack([w0, w1, w2], dim=2).reshape(nrb, 16, 384)
        words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
        out[e, :, :, :4096].copy_(t[:, :, :1024].reshape(nrb, 16, 4096))
        out[e, :, :, 4096:].copy_(words)
    return out

def _big_prepare(weights):
    """Build the section's extension, repack the 32 local experts (ep8: global ids 0-31) for it, zero its counters."""
    t0 = time.perf_counter()
    dev = weights["w13"].device
    E = FAST_LOCAL_COUNT
    sl = slice(FAST_LOCAL_START, FAST_LOCAL_START + E)
    s6 = min(int(weights["w13_sf"][sl].view(torch.uint8).min()), int(weights["w2_sf"][sl].view(torch.uint8).min())) >= 0x40
    mod = _big_build(s6)
    t1 = time.perf_counter()
    wb13 = torch.empty((E, 64, 64, 1152), dtype=torch.int32, device=dev)
    wb2 = torch.empty((E, 32, 64, 1152), dtype=torch.int32, device=dev)
    with torch.no_grad():
        for e in range(E):
            g = FAST_LOCAL_START + e
            q, s = _pack_expert(weights["w13"][g], weights["w13_sf"][g], True)
            wb13[e].copy_(_big_repack(q, s, 64))
            q, s = _pack_expert(weights["w2"][g], weights["w2_sf"][g], False)
            wb2[e].copy_(_big_repack(q, s, 32))
    sfmin = min(int(weights["w13_sf"][sl].view(torch.uint8).min()), int(weights["w2_sf"][sl].view(torch.uint8).min()))
    sfmax = max(int(weights["w13_sf"][sl].view(torch.uint8).max()), int(weights["w2_sf"][sl].view(torch.uint8).max()))
    # the in-kernel E4M3 -> BF16 scale conversion assumes positive normal block scales
    if not (sfmin >= 8 and sfmax <= 0x7E):
        raise _SectionNotApplicable(f"block scale bytes {sfmin:#x}..{sfmax:#x} outside [0x08, 0x7E]")
    wb13s = wb2s = None
    if s6:   # S6 stage tiles for every 4-chunk stage; the extension was built for them (XS6 1)
        with torch.no_grad():
            wb13s, wb2s = _big_s6_tiles(wb13), _big_s6_tiles(wb2)
        if wb13s is None or wb2s is None:   # a scale outside the 6-bit window: rebuild the 8-bit-scale variant
            mod, wb13s, wb2s = _big_build(False), None, None
    st = {"mod": mod, "wb13": wb13, "wb2": wb2,
          "wb13s": wb13 if wb13s is None else wb13s, "wb2s": wb2 if wb2s is None else wb2s,
          "gs13": weights["w13_gs"][sl].float().contiguous(), "gs2": weights["w2_gs"][sl].float().contiguous(),
          "pnw": weights["post_norm_w"].contiguous(),
          # item counter, per-slot GEMM1 done counters, split flags: zero for the first call, re-zeroed by route_rank_kernel
          # every call; per-expert counts (META_GCNT, M >= 224): set by route_rank_kernel, re-zeroed by
          # combine4r_kernel
          "meta": torch.zeros(1024, dtype=torch.int32, device=dev)}
    torch.cuda.synchronize()
    print(f"[moe M>=49] prepare: build {t1 - t0:.1f} s, repack {time.perf_counter() - t1:.1f} s, "
          f"S6 scale codes {int(wb13s is not None)}", flush=True)
    return st


def _big_kernel_fn(data, st):
    """M >= 49 (ep8): route_rank -> ws3 -> combine4r. Buffers sized by M; pair rows in per-expert blocks of ceil8(M)."""
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    dev = x.device
    R2 = 32 * ((M + 7) // 8 * 8)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    ss = torch.empty((R2,), dtype=torch.float32, device=dev)
    X2 = torch.empty((R2, 4096), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((R2, 4096), dtype=torch.bfloat16, device=dev)
    y = torch.empty((R2, 4096), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    st["mod"].big_run(x, ids, tw, st["wb13"], st["gs13"], st["wb2"], st["gs2"], st["wb13s"], st["wb2s"], st["pnw"],
                           st["meta"], ss, X2, inter, y, out)
    return out


_register_section("big", 49, 1 << 30, _big_prepare, _big_kernel_fn)
# ==== section big end ====

# ==== section tiny begin ====
# Section tiny (M = 1..8): ONE plain launch per call of a persistent fused MoE kernel (pf1_kernel at M = 1, pf_kernel at
# M = 2..8; 2 CTAs per SM, all co-resident): every CTA routes from topk_ids itself, streams its static share of the
# GEMM1 then GEMM2 weight tiles through a 2-stage TMA bulk ring (8 consumer warps: dequant + mma.sync; 1 producer warp;
# 1 reducer warp), publishes GEMM1 per expert slot to global done counters that gate GEMM2 (pf1: the last slot in two
# K halves, see pf1_kernel). pf_kernel deals its last phase (GEMM2 of the second half of the slots) by ticket instead:
# one counter per such slot, each CTA draining slot bid mod n first, so the CTAs that finish their static share first
# take more of it. pf ends with a fin barrier and an in-kernel one-pass combine (RMSNorm of y * (1 + post_norm_w),
# routing weights, sum); pf1 with every CTA writing its own GEMM2 column tile's output columns. No PDL.
# Weights: the 32 local experts repacked once (lossless permutation of the E2M1 codes and E4M3 scale bytes) into
# ring tiles of 16 rows x 4096 K: 32 KB code words + the block scales as 5-bit codes against one base byte per tile
# (35344 B read of a 128-B aligned 35456 B tile; S5) when every tile spans at most 32 scale byte values, else as 6-bit
# codes (35840 B; S6), or as the plain 4 KB of scale bytes (36864 B) when a weight set has a scale byte below 0x40.
_TINY_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace tiny {

#define TINY_HID 4096
#define TINY_TILE 36864
#define TINY_CODE 32768
#define TINY_TILE_C 35840  // S6 tiles: 32 KB codes + 3 KB of 6-bit scale codes
#define TINY_TILE_C5 35456  // S5 tile stride (128-B aligned): 32 KB codes + A, B words + H halfwords of 5-bit codes + 16 B (base)
#define TINY_TILE_C5B 35344  // S5 bytes copied per tile
#define TINY_RED_BYTES (2 * 8 * 4 * 32 * 4)
#define TINY_SMEM_OF(ST) ((ST) * TINY_TILE + TINY_RED_BYTES + 256)

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#define TINY_CMASK 0x81C081C0u
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
// dq8: the 8-op extraction of the re-placed code words (_tiny_dq8_words: pair 0 at bits 6-8 / 22-24 + signs 15 / 31,
// pairs 1 / 2 rotated left by 3 / 6, pair 3 moved onto its bf16 bits by one multiply by 2^3 + 2^8 + 2^14); S =
// bf16x2 (scale row g, scale row g+8) * 2^118
__device__ __forceinline__ void dequant10(uint32_t q, uint32_t S, uint32_t& A0, uint32_t& A1, uint32_t& A2,
                                          uint32_t& A3) {
  const uint32_t r0 = q & TINY_CMASK;
  const uint32_t r1 = __funnelshift_r(q, q, 3) & TINY_CMASK;
  const uint32_t r2 = __funnelshift_r(q, q, 6) & TINY_CMASK;
  uint32_t m3;
  asm("mul.lo.u32 %0, %1, 16648;" : "=r"(m3) : "r"(q & 0x001B001Bu));
  const uint32_t r3 = m3 & TINY_CMASK;
  A0 = bmul_lo(r0, S); A1 = bmul_hi(r1, S); A2 = bmul_lo(r2, S); A3 = bmul_hi(r3, S);
}
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n"
               "LAB_WAIT%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE%=;\n\t"
               "bra LAB_WAIT%=;\n"
               "DONE%=:\n\t}" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ void mb_expect_tx_only(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}
__device__ __forceinline__ uint32_t lds16t(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
// S5 tile scales of warp kw / lane: words a, b, halfword hh and the tile's base byte -> the 4 decode words + constant
struct S5w { uint32_t w0, w1, w2, z, k; };
__device__ __forceinline__ S5w s5_load(uint32_t sb, int kw, int lane) {
  S5w r;
  const uint32_t a = lds32(sb + TINY_CODE + (kw * 32 + lane) * 4), b = lds32(sb + TINY_CODE + 1024 + (kw * 32 + lane) * 4);
  const uint32_t hh = lds16t(sb + TINY_CODE + 2048 + (kw * 32 + lane) * 2);
  const uint32_t base = lds32(sb + TINY_CODE + 2560);
  const uint32_t sp = ((__byte_perm(a, b, 0x7531) >> 7) & 0x01010101u) * 0x408102u;   // A15 A31 B15 B31 -> 22..25
  r.w0 = a; r.w1 = b;
  r.w2 = ((a >> 10) & 0x001F001Fu) | ((b >> 5) & 0x03E003E0u);
  r.z = (hh & 0x3FFu) | ((hh << 6) & 0x3F0000u) | (sp & 0x03C00000u);
  r.k = (base * 16u + 0x7700u) * 0x10001u;
  return r;
}
// chunk c's multiplier (c a constant after unrolling): (code_g << 4 | code_g8 << 20) + k = the plain bytes' one
__device__ __forceinline__ uint32_t scl5(const S5w& s, int c) {
  const uint32_t v = c < 2 ? s.w0 : c < 4 ? s.w1 : c < 6 ? s.w2 : s.z;
  return (c & 1) ? ((v & 0x03E003E0u) >> 1) + s.k : ((v & 0x001F001Fu) << 4) + s.k;
}
// S6: the bf16x2 scale multiplier of chunk c from a lane's 3 words of 6-bit scale codes (c is a constant after
// unrolling); equal to (byte_lo | byte_hi << 16) * 16 + 0x77007700 for scale bytes in [0x40, 0x7F]
__device__ __forceinline__ uint32_t scl6(uint32_t w0, uint32_t w1, uint32_t w2, int c) {
  uint32_t v;
  if (c == 0) v = w0 & 0x03F003F0u;
  else if (c == 1) v = (w0 >> 6) & 0x03F003F0u;
  else if (c == 2) v = w1 & 0x03F003F0u;
  else if (c == 3) v = (w1 >> 6) & 0x03F003F0u;
  else if (c == 4) v = w2 & 0x03F003F0u;
  else if (c == 5) v = (w2 >> 6) & 0x03F003F0u;
  else if (c == 6) v = ((w0 & 0x000F000Fu) << 4) | ((w1 & 0x00030003u) << 8);
  else v = ((w1 & 0x000C000Cu) << 2) | ((w2 & 0x000F000Fu) << 6);
  return v + 0x7B007B00u;
}

// ---------------------------------------------------------------- persistent fused kernel, M = 2..8 (section tiny)
#define PF_THREADS 320
#define PF_FIN 32
#define PF_TK3 40  // pf_kernel's part-3 ticket counters, one per slot 0..15 of part 3 (in the call's counter set)

__device__ __forceinline__ void publish_add(int* p, int v) {
  // release: the caller's warp barrier orders the warp's earlier stores before this (cumulative) fence
  asm volatile("fence.acq_rel.gpu;\n\tred.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
#define PF_PAR 128
__device__ __forceinline__ void fin_arrive(int* sync_base, float* ssq_base, int P, int G) {
  // release this CTA's results (the caller's __syncwarp orders the warp's stores first) and count the arrival; the
  // call's last arrival (acquire) re-zeroes the previous call's counter set and flips the parity
  int old;
  asm volatile("fence.acq_rel.gpu;\n\tatom.relaxed.gpu.global.add.s32 %0, [%1], 1;"
               : "=r"(old) : "l"(sync_base + P * 64 + PF_FIN) : "memory");
  if (old == G - 1) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    int4* so = reinterpret_cast<int4*>(sync_base + (P ^ 1) * 64);
    float4* qo = reinterpret_cast<float4*>(ssq_base + (P ^ 1) * 64);
#pragma unroll
    for (int i = 0; i < 16; ++i) { so[i] = make_int4(0, 0, 0, 0); qo[i] = make_float4(0.f, 0.f, 0.f, 0.f); }
    sync_base[PF_PAR] = P ^ 1;
  }
}
// pf1's arrival: one red.release, no returned value to wait for; pf1's CTA 0 zeroes the next call's counter set during
// the call (fin_zero_next) and flips the parity once it has seen every arrival (either protocol leaves the next call's
// set zeroed and the parity flipped, so pf1 and pf calls interleave freely)
__device__ __forceinline__ void fin_arrive_rel(int* sync_base, int P) {
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(sync_base + P * 64 + PF_FIN) : "memory");
}
// CTA 0, 16 lanes: zero the other counter set (the previous call's, complete; this call never touches it)
__device__ __forceinline__ void fin_zero_next(int* sync_base, float* ssq_base, int P, int l) {
  reinterpret_cast<int4*>(sync_base + (P ^ 1) * 64)[l] = make_int4(0, 0, 0, 0);
  reinterpret_cast<float4*>(ssq_base + (P ^ 1) * 64)[l] = make_float4(0.f, 0.f, 0.f, 0.f);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int pf_vorder(int b, int G) {
  // virtual CTA order for the pf split, a permutation of [0, G) for every G (only the load balance depends on it):
  // CTAs that usually share an SM are adjacent. At G = 264 (2 CTAs on each of H200's 132 SMs) the block scheduler
  // was observed (%smid) to co-locate mostly (b, b + 132) and (b, b + 124).
  if (G != 264) return (G & 1) ? b : (b < (G >> 1) ? 2 * b : 2 * (b - (G >> 1)) + 1);  // odd G: identity
  const int hi = b >= 132 ? 1 : 0, bb = b - 132 * hi, r = bb & 7, k = bb >> 3;
  return (r <= 4 ? 34 * r : 136 + 32 * (r - 4)) + 2 * k + hi;
}
template <int ST, int CS>
__global__ void __launch_bounds__(PF_THREADS, 2) pf_kernel(
    const uint8_t* __restrict__ t13, const uint8_t* __restrict__ t2, const float* __restrict__ gs13,
    const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids,
    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ pnw, int M,
    __nv_bfloat16* inter, float* y, float* ssq_base, int* sync_base, __nv_bfloat16* __restrict__ out, int order) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int TT = CS == 2 ? TINY_TILE_C5 : CS ? TINY_TILE_C : TINY_TILE;  // global tile stride
  constexpr int TB = CS == 2 ? TINY_TILE_C5B : TT;  // bytes copied per tile
  // this call's counter set: loaded here, used after the routing barrier, so that its latency overlaps the routing
  // reads and the first weight copy instead of stalling every thread first
  const int Praw = __ldcg(sync_base + PF_PAR);
  __shared__ int s_exp[32], s_cnt[32], s_off[32], s_ca[32], s_cb[32], s_eoff[32], s_tp[64];
  __shared__ short s_ptok[64];
  __shared__ int s_nslot;
  __shared__ int2 s_dyn[ST], s_rinfo[2];  // dynamic part-3 items: per ring stage (producer -> consumers), per
                                          // partials buffer (consumers -> reducer); x < 0 marks the end
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, bid = blockIdx.x;
  float* red = reinterpret_cast<float*>(smem + ST * TINY_TILE);
  const uint32_t ring0 = su32(smem);
  const uint32_t bar0 = su32(smem + ST * TINY_TILE + TINY_RED_BYTES);
  // barriers: full[s] @ bar0 + 8 s, empty[s] @ + 8 (ST + s), rfull[b] @ + 8 (2 ST + b), rempty[b] @ + 8 (2 ST + 2 + b)
  int npre = 0;  // items issued by the producer before the routing barrier (at most item 0)
  if (warp == 8) {  // producer warp: barriers, its own quick routing, the first GEMM1(A) tile
    if (lane == 0) {
      // empty / rfull: the 8 consumer warps' 256 lanes, rempty: the reducer's 32 lanes (all-lane arrivals)
      for (int s = 0; s < ST; ++s) { mb_init(bar0 + 8 * s, 1); mb_init(bar0 + 8 * (ST + s), 256); }
      for (int b = 0; b < 2; ++b) { mb_init(bar0 + 8 * (2 * ST + b), 256); mb_init(bar0 + 8 * (2 * ST + 2 + b), 32); }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int n0 = M * 8;
    const int ea = lane < n0 ? ids[lane] : -1, eb = lane + 32 < n0 ? ids[lane + 32] : -1;
    const unsigned em = __reduce_or_sync(0xffffffffu, ((ea >= 0 && ea < 32) ? (1u << ea) : 0u) |
                                                      ((eb >= 0 && eb < 32) ? (1u << eb) : 0u));
    if (lane == 0 && em != 0u) {
      const int ns = __popc(em), N0 = (order ? (ns + 1) >> 1 : ns) * 512;
      const int v = pf_vorder(bid, G);  // the split's virtual CTA order
      const int lo0 = (v * N0) / G;
      if (((v + 1) * N0) / G > lo0) {
        unsigned m = em;
        for (int q = lo0 >> 9; q > 0; --q) m &= m - 1u;
        const uint8_t* src = t13 + ((size_t)(__ffs(m) - 1) * 512 + (lo0 & 511)) * TT;
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        mb_expect(bar0, TB);
        bulk_g2s(ring0, src, TINY_CODE, bar0, pol);
        bulk_g2s(ring0 + TINY_CODE, src + TINY_CODE, TB - TINY_CODE, bar0, pol);
        npre = 1;
      }
    }
  }
  const int n = M * 8;
  if (warp == 0) {
    // routing (identical in every CTA): slots = distinct local experts in id order; pairs ordered by (expert, entry
    // j = token * 8 + k); s_tp[j] = pair or -1, s_ptok[pair] = token
    const unsigned lt = (1u << lane) - 1u;
    const int ja = lane, jb = lane + 32;
    const int ea = ja < n ? ids[ja] : -1, eb = jb < n ? ids[jb] : -1;
    const bool la = ea >= 0 && ea < 32, lb = eb >= 0 && eb < 32;
    const unsigned pa = __match_any_sync(0xffffffffu, la ? ea : 64);
    const unsigned pb = __match_any_sync(0xffffffffu, lb ? eb : 64);
    s_ca[lane] = 0;
    s_cb[lane] = 0;
    __syncwarp();
    if (la && (pa & lt) == 0) s_ca[ea] = __popc(pa);
    if (lb && (pb & lt) == 0) s_cb[eb] = __popc(pb);
    __syncwarp();
    const int ca = s_ca[lane], c = ca + s_cb[lane];  // lane = expert
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int eoff = incl - c;
    const unsigned nzm = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) { const int r = __popc(nzm & lt); s_exp[r] = lane; s_cnt[r] = c; s_off[r] = eoff; }
    if (lane == 0) s_nslot = __popc(nzm);
    s_eoff[lane] = eoff;
    __syncwarp();
    if (ja < n) {
      const int p = la ? s_eoff[ea] + __popc(pa & lt) : -1;
      s_tp[ja] = p;
      if (la) s_ptok[p] = (short)(ja >> 3);
    }
    if (jb < n) {
      const int p = lb ? s_eoff[eb] + s_ca[eb] + __popc(pb & lt) : -1;
      s_tp[jb] = p;
      if (lb) s_ptok[p] = (short)(jb >> 3);
    }
  }
  __syncthreads();
  const int P = Praw & 1;
  int* sync = sync_base + P * 64;
  float* ssq = ssq_base + P * 64;
  const int nslot = s_nslot;
  // parts: 0 = G1 slots [0, h), 1 = G1 [h, n), 2 = G2 [0, h), 3 = G2 [h, n); this CTA's contiguous range of each
  const int h = order ? (nslot + 1) >> 1 : nslot;
  int plo0, pn0, plo1, pn1, plo2, pn2, plo3, pn3;
  {  // cumulative split over the virtual order v (SM partners adjacent): per-CTA and per-SM balanced
    const int v = pf_vorder(bid, G);
    const long long C0 = (long long)h * 512, C1 = C0 + (long long)(nslot - h) * 512;
    const long long C2 = C1 + (long long)h * 256, C3 = C2 + (long long)(nslot - h) * 256;
    const int a0 = (int)(v * C0 / G), b0 = (int)((v + 1) * C0 / G);
    const int a1 = (int)(v * C1 / G), b1 = (int)((v + 1) * C1 / G);
    const int a2 = (int)(v * C2 / G), b2 = (int)((v + 1) * C2 / G);
    const int a3 = (int)(v * C3 / G), b3 = (int)((v + 1) * C3 / G);
    plo0 = a0;      pn0 = b0 - a0;
    plo1 = a1 - a0; pn1 = (b1 - b0) - plo1;
    plo2 = a2 - a1; pn2 = (b2 - b1) - plo2;
    plo3 = a3 - a2; pn3 = (b3 - b2) - plo3;
    pn3 = 0;  // part 3 (GEMM2 of slots [h, n), the last phase) is dealt dynamically: see the producer
  }
  const int nit = pn0 + pn1 + pn2 + pn3;
  auto item = [&](int k, int& slot, int& T) -> bool {  // returns true for a GEMM1 item
    if (k < pn0) { const int i = plo0 + k; slot = i >> 9; T = i & 511; return true; }
    k -= pn0;
    if (k < pn1) { const int i = plo1 + k; slot = h + (i >> 9); T = i & 511; return true; }
    k -= pn1;
    if (k < pn2) { const int i = plo2 + k; slot = i >> 8; T = i & 255; return false; }
    k -= pn2;
    const int i = plo3 + k; slot = h + (i >> 8); T = i & 255; return false;
  };
  if (warp == 8) {  // producer
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      int g2slot = -1;
      for (int k = 0; k < nit; ++k) {
        if (k < npre) continue;  // issued before the routing barrier (GEMM1(A) tiles)
        const int s = k % ST;
        if (k > 1) mb_wait(bar0 + 8 * ((k - 1) % ST), ((k - 1) / ST) & 1);  // item k - 1 has landed
        mb_wait(bar0 + 8 * (ST + s), ((k / ST) & 1) ^ 1);
        const uint32_t fb = bar0 + 8 * s;
        int slot, T;
        const bool g1 = item(k, slot, T);
        const bool dep = !g1 && slot != g2slot;  // first tile of a GEMM2 run: arrive only once GEMM1 is complete
        if (dep) { g2slot = slot; mb_expect_tx_only(fb, TB); } else { mb_expect(fb, TB); }
        const uint8_t* src = g1 ? t13 + ((size_t)s_exp[slot] * 512 + T) * TT
                                : t2 + ((size_t)s_exp[slot] * 256 + T) * TT;
        bulk_g2s(ring0 + s * TINY_TILE, src, TINY_CODE, fb, pol);
        bulk_g2s(ring0 + s * TINY_TILE + TINY_CODE, src + TINY_CODE, TB - TINY_CODE, fb, pol);
        if (dep) {
          while (ld_acquire(sync + slot) < 512) {}
          mb_arrive(fb);  // release: the consumers' wait on this stage now orders after the acquire
        }
      }
      // Part 3 by ticket: the CTAs that finish their static share first take more of the last phase, so the
      // call's fin barrier is not set by the slowest CTA's static share. One ticket counter per part-3 slot j
      // (sync[PF_TK3 + j], tiles 0..255): a CTA drains slot bid mod nh first, then the next ones (few inter reloads).
      const int nh = nslot - h;
      int cur = nh > 0 ? bid % nh : 0, tried = 0;
      int u = nh > 0 ? atomicAdd(sync + PF_TK3 + cur, 1) : 256;
      for (int k = nit;; ++k) {
        while (u >= 256 && ++tried < nh) {  // this slot is dealt out: the next one
          if (++cur == nh) cur = 0;
          u = atomicAdd(sync + PF_TK3 + cur, 1);
        }
        const int s = k % ST;
        if (k > 1) mb_wait(bar0 + 8 * ((k - 1) % ST), ((k - 1) / ST) & 1);  // item k - 1 has landed
        mb_wait(bar0 + 8 * (ST + s), ((k / ST) & 1) ^ 1);
        const uint32_t fb = bar0 + 8 * s;
        if (u >= 256) {  // every part-3 slot is dealt out: the end marker
          s_dyn[s] = make_int2(-1, 0);
          mb_arrive(fb);
          break;
        }
        const int slot = h + cur, T = u;
        s_dyn[s] = make_int2(slot, T);
        const bool dep = slot != g2slot;
        if (dep) { g2slot = slot; mb_expect_tx_only(fb, TB); } else { mb_expect(fb, TB); }
        const uint8_t* src = t2 + ((size_t)s_exp[slot] * 256 + T) * TT;
        bulk_g2s(ring0 + s * TINY_TILE, src, TINY_CODE, fb, pol);
        bulk_g2s(ring0 + s * TINY_TILE + TINY_CODE, src + TINY_CODE, TB - TINY_CODE, fb, pol);
        u = atomicAdd(sync + PF_TK3 + cur, 1);  // the next ticket of this slot (its latency overlaps the waits)
        if (dep) {
          while (ld_acquire(sync + slot) < 512) {}
          mb_arrive(fb);
        }
      }
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  if (warp == 9) {  // reducer
    int run = 0;
    for (int k = 0;; ++k) {
      const int b = k & 1;
      int slot = 0, T = 0;
      bool g1 = false;
      float w0 = 1.f, w8 = 1.f;
      if (k < nit) {
        g1 = item(k, slot, T);
        const int pc = g1 ? g : T * 16 + g;  // post_norm_w columns of a GEMM2 tile (unused for GEMM1)
        w0 = 1.f + __bfloat162float(pnw[pc]); w8 = 1.f + __bfloat162float(pnw[pc + 8]);
        mb_wait(bar0 + 8 * (2 * ST + b), (k >> 1) & 1);
      } else {  // a dynamic part-3 item (GEMM2), or the end
        mb_wait(bar0 + 8 * (2 * ST + b), (k >> 1) & 1);
        const int2 d = s_rinfo[b];
        if (d.x < 0) break;
        slot = d.x; T = d.y;
        w0 = 1.f + __bfloat162float(pnw[T * 16 + g]); w8 = 1.f + __bfloat162float(pnw[T * 16 + g + 8]);
      }
      const int e = s_exp[slot], cnt = s_cnt[slot], off = s_off[slot];
      const float sc = (g1 ? gs13[e] : gs2[e]) * 256.0f;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float4 q4 = reinterpret_cast<const float4*>(red)[(b * 8 + w) * 32 + lane];
        v[0] += q4.x; v[1] += q4.y; v[2] += q4.z; v[3] += q4.w;
      }
      mb_arrive(bar0 + 8 * (2 * ST + 2 + b));  // every lane: its reads of the partials precede its own arrival
      if (g1) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int tk = 2 * t + hh;
          if (tk < cnt) {
            const float gt = v[hh] * sc, up = v[hh + 2] * sc;
            inter[(size_t)(off + tk) * TINY_HID + T * 8 + g] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
          }
        }
        ++run;
        int ns = -1, nT;
        const bool ng1 = k + 1 < nit ? item(k + 1, ns, nT) : false;
        if (!ng1 || ns != slot) {  // this CTA's last GEMM1 tile of the run: publish it
          __syncwarp();  // the warp's inter stores, then one thread's release: fence.acq_rel + relaxed red
          if (lane == 0) asm volatile("fence.acq_rel.gpu;\n\tred.relaxed.gpu.global.add.s32 [%0], %1;"
                                      :: "l"(sync + slot), "r"(run) : "memory");
          run = 0;
        }
      } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int tk = 2 * t + (r & 1);
          if (tk < cnt) y[(size_t)(off + tk) * TINY_HID + T * 16 + g + ((r >> 1) << 3)] = v[r] * sc;
        }
        const float a0 = (v[0] * sc) * w0, a1 = (v[1] * sc) * w0, a2 = (v[2] * sc) * w8, a3 = (v[3] * sc) * w8;
        float s0 = a0 * a0 + a2 * a2, s1 = a1 * a1 + a3 * a3;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          const int tk0 = 2 * t;
          if (tk0 < cnt) atomicAdd(ssq + off + tk0, s0);
          if (tk0 + 1 < cnt) atomicAdd(ssq + off + tk0 + 1, s1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) fin_arrive(sync_base, ssq_base, P, G);
    return;
  }
  // consumers: warp kw owns K range [kw * 512, kw * 512 + 512) of every tile
  const int kw = warp;
  int ld_key = -1;
  uint4 xr[8][2];
  for (int k = 0;; ++k) {
    int slot = 0, T = 0;
    bool g1 = false;
    if (k < nit) {
      g1 = item(k, slot, T);
    } else {  // a dynamic part-3 item: its stage carries (slot, tile), or the end marker
      const int s0 = k % ST;
      mb_wait(bar0 + 8 * s0, (k / ST) & 1);
      const int2 d = s_dyn[s0];
      if (d.x < 0) {  // the end: tell the reducer
        const int b = k & 1;
        mb_wait(bar0 + 8 * (2 * ST + 2 + b), ((k >> 1) & 1) ^ 1);
        if (kw == 0 && lane == 0) s_rinfo[b] = d;
        mb_arrive(bar0 + 8 * (2 * ST + b));
        break;
      }
      slot = d.x; T = d.y;
    }
    const int key = g1 ? slot : 32 + slot;
    if (key != ld_key) {
      ld_key = key;
      const int cnt = s_cnt[slot], off = s_off[slot];
      if (!g1) {  // GEMM1 completeness was checked by the producer before it released this run's first stage
        const int s0 = k % ST;
        mb_wait(bar0 + 8 * s0, (k / ST) & 1);
      }
      if (g < cnt) {
        if (g1) {
          const uint4* bp = reinterpret_cast<const uint4*>(X + (size_t)s_ptok[off + g] * TINY_HID + kw * 512 + t * 16);
#pragma unroll
          for (int c = 0; c < 8; ++c) { xr[c][0] = __ldg(bp + c * 8); xr[c][1] = __ldg(bp + c * 8 + 1); }
        } else {
          const uint4* bp = reinterpret_cast<const uint4*>(inter + (size_t)(off + g) * TINY_HID + kw * 512 + t * 16);
#pragma unroll
          for (int c = 0; c < 8; ++c) { xr[c][0] = __ldcg(bp + c * 8); xr[c][1] = __ldcg(bp + c * 8 + 1); }
        }
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) { xr[c][0] = make_uint4(0, 0, 0, 0); xr[c][1] = make_uint4(0, 0, 0, 0); }
      }
    }
    const int s = k % ST;
    mb_wait(bar0 + 8 * s, (k / ST) & 1);
    const uint32_t st = ring0 + s * TINY_TILE;
    float acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
    {
      uint4 qn = lds128(st + ((kw * 8 + 0) * 32 + lane) * 16);
      S5w s5 = {0u, 0u, 0u, 0u, 0u};
      if constexpr (CS == 2) s5 = s5_load(st, kw, lane);
      uint32_t swn = CS == 2 ? 0u : CS ? lds32(st + TINY_CODE + ((kw * 3 + 0) * 32 + lane) * 4)
                        : lds32(st + TINY_CODE + ((kw * 4 + 0) * 32 + lane) * 4);
      uint32_t sw1 = 0u, sw2 = 0u;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 q = qn;
        const uint32_t swd = swn;
        if (CS == 1 && c == 1) sw1 = lds32(st + TINY_CODE + ((kw * 3 + 1) * 32 + lane) * 4);
        if (CS == 1 && c == 3) sw2 = lds32(st + TINY_CODE + ((kw * 3 + 2) * 32 + lane) * 4);
        if (c + 1 < 8) {
          qn = lds128(st + ((kw * 8 + c + 1) * 32 + lane) * 16);
          if (!CS && (c & 1) == 1) swn = lds32(st + TINY_CODE + ((kw * 4 + ((c + 1) >> 1)) * 32 + lane) * 4);
        }
        uint32_t S_;
        if constexpr (CS == 2) {  // S5 5-bit scale codes
          S_ = scl5(s5, c);
        } else if constexpr (CS != 0) {  // S6 6-bit scale codes (swd = word 0)
          S_ = scl6(swd, sw1, sw2, c);
        } else {
          const uint32_t sp = __byte_perm(swd, 0, (c & 1) ? 0x4342 : 0x4140);
          S_ = sp * 16u + 0x77007700u;
        }
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {
          uint32_t A0, A1, A2, A3;
          dequant10(qw[s4], S_, A0, A1, A2, A3);
          const uint4& bb = xr[c][s4 >> 1];
          const uint32_t b0 = (s4 & 1) ? bb.z : bb.x, b1 = (s4 & 1) ? bb.w : bb.y;
          mma_bf16(acc[0], A0, A1, A2, A3, b0, b1);
        }
      }
    }
    mb_arrive(bar0 + 8 * (ST + s));  // every lane: its reads of the stage precede its own arrival
    const int b = k & 1;
    mb_wait(bar0 + 8 * (2 * ST + 2 + b), ((k >> 1) & 1) ^ 1);
    reinterpret_cast<float4*>(red)[(b * 8 + kw) * 32 + lane] =
        make_float4(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1], acc[0][2] + acc[1][2], acc[0][3] + acc[1][3]);
    if (k >= nit && kw == 0 && lane == 0) s_rinfo[b] = make_int2(slot, T);
    mb_arrive(bar0 + 8 * (2 * ST + b));  // every lane: its partials precede its own arrival
  }
  // one-pass combine on CTAs bid < 16 M, after every CTA's reducer has finished (fin == G)
  if (bid < M * 16) {
    const int m = bid >> 4, col = (bid & 15) * 256 + tid;
    const float w1 = 1.f + __bfloat162float(pnw[col]);  // weights / inputs: loaded before the fin wait
    int p[8];
    float a[8], r[8], twv[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) { p[kk] = s_tp[m * 8 + kk]; twv[kk] = p[kk] >= 0 ? tw[m * 8 + kk] : 0.f; }
    if (tid == 0) { while (ld_acquire(sync + PF_FIN) < G) {} }
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      a[kk] = 0.f; r[kk] = 0.f;
      if (p[kk] >= 0) {
        r[kk] = rsqrtf(__ldcg(ssq + p[kk]) * (1.f / TINY_HID) + 1e-8f) * twv[kk];
        a[kk] = __ldcg(y + (size_t)p[kk] * TINY_HID + col);
      }
    }
    float acc = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      if (p[kk] >= 0) acc += a[kk] * w1 * r[kk];
    out[(size_t)m * TINY_HID + col] = __float2bfloat16(acc);
  }
}


// ---------------------------------------------------------------- pf1_kernel: M = 1 (section tiny)
// The last expert slot's GEMM1 -> GEMM2 hand-off runs in two K halves. The low-bid CTAs (bid < G/2: the first CTA of
// each SM; their tiles land earlier and their warps win issue slots) compute the slot's GEMM1 tiles [0, 256) (inter
// columns [0, 2048) = GEMM2's K half 0), the high-bid CTAs [256, 512). Each CTA still publishes its run of the slot
// ONCE (reducer: __syncwarp, then lane 0 fence.acq_rel.gpu + red.relaxed.gpu; cumulative over the warp's inter
// stores), into its half's counter: sync[s] for half 0, sync[PF1_H1] for half 1. The producer stages the slot's inter
// row as two 4-KB bulk copies, each after an ld.acquire.gpu of its half's counter (== 256) and a
// fence.proxy.async.global, on its own mbarrier (hb0 / hb1); the GEMM2 consumer warps kw 0-3 wait for hb0, kw 4-7
// for hb1. So half of every CTA's warps run their part of the last GEMM2 tile while the slow CTAs still publish, and
// the other half then share the SM with half as many warps. No release is added (one per CTA and slot).
// GEMM2 tile i of every slot runs on the same CTA ((i + N1) mod G == bid, at most one per slot: G >= 256), so its
// reducer holds the token's y rows of those 16 output columns for every slot in registers. It adds each slot's sum of
// squares of y * (1 + post_norm_w) next to the fin counter (slots 0-2 at sync[PF_FIN + 1 + s], later slots in ssq),
// arrives on fin, then polls the counter with one 16-B ld.acquire that also returns slots 0-2's sums (same sector,
// updated before every arrival) and writes its 16 output columns: no y round trip and no separate combine pass.
#define PF1_X_OFF(ST) ((ST) * TINY_TILE + TINY_RED_BYTES)
#define PF1_A_OFF(ST) (PF1_X_OFF(ST) + 8192)
#define PF1_BAR_OFF(ST) (PF1_A_OFF(ST) + 16384)
#define PF1_SMEM(ST) (PF1_BAR_OFF(ST) + 256)
#define PF1_H1 16  // the last slot's K-half-1 counter (in the call's counter set)
// call-invariant inputs / weights (no CTA writes them during the call): pinned read-only loads, kept ahead of waits
__device__ __forceinline__ float pf1_ldg_bf16(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return __bfloat162float(__ushort_as_bfloat16(v));
}
__device__ __forceinline__ float pf1_ldg_f32(const float* p) {
  float v;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void sts_release(uint32_t a, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int lds_acquire(uint32_t a) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

template <int ST, int CS>
__global__ void __launch_bounds__(PF_THREADS, 2) pf1_kernel(
    const uint8_t* __restrict__ t13, const uint8_t* __restrict__ t2, const float* __restrict__ gs13,
    const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids,
    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ pnw,
    __nv_bfloat16* inter, float* y, float* ssq_base, int* sync_base, __nv_bfloat16* __restrict__ out) {
  extern __shared__ __align__(1024) uint8_t smem[];
  constexpr int TT = CS == 2 ? TINY_TILE_C5 : CS ? TINY_TILE_C : TINY_TILE;  // global tile stride
  constexpr int TB = CS == 2 ? TINY_TILE_C5B : TT;  // bytes copied per tile
  // this call's counter set: loaded here, used after the routing barrier, so that its latency overlaps the routing
  // reads and the first weight copy instead of stalling every thread first
  const int Praw = __ldcg(sync_base + PF_PAR);
  __shared__ int s_exp[8], s_cnt[8], s_off[8], s_tp[8];
  __shared__ int s_nslot;
  __shared__ int s_lp;
  __shared__ float s_tws[8];  // slot s's routing weight
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, bid = blockIdx.x;
  float* red = reinterpret_cast<float*>(smem + ST * TINY_TILE);
  const uint32_t ring0 = su32(smem);
  const uint32_t xs = su32(smem + PF1_X_OFF(ST)), as0 = su32(smem + PF1_A_OFF(ST));
  const uint32_t bar0 = su32(smem + PF1_BAR_OFF(ST));
  // the last slot's GEMM1 in two K halves: low-bid CTAs take tiles [0, 256), high-bid CTAs [256, 512); its staged
  // inter row arrives as two 4-KB halves on their own barriers hb0 / hb1
  const uint32_t hb0 = bar0 + 8 * (2 * ST + 4), hb1 = hb0 + 8;
  const int nlo = G >> 1, nhi = G - nlo;
  const bool hlo = bid < nlo;
  const int li0 = hlo ? bid : 256 + (bid - nlo), lend = hlo ? 256 : 512, lstep = hlo ? nlo : nhi;
  int npre = 0;  // items issued by the producer thread before the routing barrier
  if (tid == 256) {  // the producer thread: barriers, its own quick routing, the first GEMM1 tiles
    for (int s = 0; s < ST; ++s) { mb_init(bar0 + 8 * s, 1); mb_init(bar0 + 8 * (ST + s), 8 * 32); }
    for (int b = 0; b < 2; ++b) { mb_init(bar0 + 8 * (2 * ST + b), 8 * 32); mb_init(bar0 + 8 * (2 * ST + 2 + b), 32); }
    mb_init(hb0, 1);
    mb_init(hb1, 1);
    mb_init(hb0 + 16, 1);  // lpf: the reducer has published the last slot's GEMM1 (one arrival per call)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    int idv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) idv[j] = ids[j];
    unsigned em = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) em |= (idv[j] >= 0 && idv[j] < 32) ? (1u << idv[j]) : 0u;
    const int t0 = __popc(em) == 1 ? li0 : bid;  // item 0: slot 0's first tile (one slot: the last slot's dealing)
    if (em != 0u && G < 512 && ST >= 2 && t0 < (__popc(em) == 1 ? lend : 512)) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const int e0 = __ffs(em) - 1;
      const uint8_t* src = t13 + ((size_t)e0 * 512 + t0) * TT;  // item 0 (+ x row)
      mb_expect(bar0, TB + 8192);
      bulk_g2s(ring0, src, TINY_CODE, bar0, pol);
      bulk_g2s(ring0 + TINY_CODE, src + TINY_CODE, TB - TINY_CODE, bar0, pol);
      bulk_g2s(xs, X, 8192, bar0, pol);
      npre = 1;
    }
  }
  if (warp == 0) {  // routing of the single token: slots = its distinct local experts in id order
    const int e_l = lane < 8 ? ids[lane] : -1;
    const bool loc = e_l >= 0 && e_l < 32;
    const unsigned emask = __reduce_or_sync(0xffffffffu, loc ? (1u << e_l) : 0u);
    const int nslot = __popc(emask);
    unsigned m = emask;
    for (int j = 0; j < lane && m; ++j) m &= m - 1;
    const int my_exp = m ? __ffs(m) - 1 : 0;  // lane s (< nslot): slot s's expert
    int my_cnt = 0, my_off = 0, my_rank = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ej = __shfl_sync(0xffffffffu, e_l, j);
      const bool lj = ej >= 0 && ej < 32;
      my_cnt += (lj && ej == my_exp);
      my_off += (lj && ej < my_exp);
      my_rank += (lj && j < lane && ej == e_l);
    }
    // pair of (token 0, slot k = lane): pairs ordered by (expert, slot)
    int my_less = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ej = __shfl_sync(0xffffffffu, e_l, j);
      my_less += (ej >= 0 && ej < 32 && ej < e_l);
    }
    int kexp = 0;  // the topk position of slot lane's expert
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ej = __shfl_sync(0xffffffffu, e_l, j);
      if (ej == my_exp) kexp = j;
    }
    if (lane < nslot) {
      s_exp[lane] = my_exp; s_cnt[lane] = my_cnt; s_off[lane] = my_off;
      s_tws[lane] = pf1_ldg_f32(tw + kexp);
    }
    if (lane < 8) s_tp[lane] = loc ? my_less + my_rank : -1;
    if (lane == 0) { s_nslot = nslot; s_lp = 0; }
  }
  __syncthreads();
  const int P = Praw & 1;
  int* sync = sync_base + P * 64;
  float* ssq = ssq_base + P * 64;
  const int nslot = s_nslot;
  const int N1 = nslot * 512;
  const uint32_t lpf = hb0 + 16;  // mbarrier: last slot's GEMM1 published by this CTA
  if (warp == 8) {  // producer
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      int k = 0, run = -1;
      for (int ph = 0; ph < 2; ++ph) {
        const int TPE = ph ? 256 : 512;
        for (int s = 0; s < nslot; ++s) {
          const int R = ph ? N1 : s * 512;
          int i0 = (bid - R) % G, iend = TPE, istep = G;
          if (i0 < 0) i0 += G;
          if (ph == 0 && s == nslot - 1) { i0 = li0; iend = lend; istep = lstep; }  // the last slot's K halves
          const int e = s_exp[s];
          for (int i = i0; i < iend; i += istep, ++k) {
            if (k < npre) continue;  // issued before the routing barrier (always GEMM1 tiles)
            if (ph == 1 && s == nslot - 1 && i == i0) {  // keep the publish fence free of this copy
              mb_wait(lpf, 0);
            }
            const int st = k % ST;
            if (k > 1) mb_wait(bar0 + 8 * ((k - 1) % ST), ((k - 1) / ST) & 1);  // item k - 1 has landed
            mb_wait(bar0 + 8 * (ST + st), ((k / ST) & 1) ^ 1);
            const uint32_t fb = bar0 + 8 * st;
            const bool sx = k == 0, sa = ph == 1 && i == i0, sl = sa && s == nslot - 1;
            mb_expect(fb, TB + (sx ? 8192 : 0) + ((sa && !sl) ? 8192 : 0));
            const uint8_t* src = ph ? t2 + ((size_t)e * 256 + i) * TT : t13 + ((size_t)e * 512 + i) * TT;
            bulk_g2s(ring0 + st * TINY_TILE, src, TINY_CODE, fb, pol);
            bulk_g2s(ring0 + st * TINY_TILE + TINY_CODE, src + TINY_CODE, TB - TINY_CODE, fb, pol);
            if (sx) bulk_g2s(xs, X, 8192, fb, pol);
            if (sa) {  // the weights are on their way; the slot's GEMM1 must be complete everywhere before its inter row
              ++run;
              if (!sl) {
                while (ld_acquire(sync + s) < 512) __nanosleep(32);
                fence_proxy_async_global();
                bulk_g2s(as0 + (run & 1) * 8192, inter + (size_t)s_off[s] * TINY_HID, 8192, fb, pol);
              } else {  // the last slot: K half 0 (low-bid CTAs' tiles), then K half 1, each once its 256 tiles are in
                const __nv_bfloat16* irow = inter + (size_t)s_off[s] * TINY_HID;
                while (ld_acquire(sync + s) < 256) {}
                fence_proxy_async_global();
                mb_expect(hb0, 4096);
                bulk_g2s(as0 + (run & 1) * 8192, irow, 4096, hb0, pol);
                while (ld_acquire(sync + PF1_H1) < 256) {}
                fence_proxy_async_global();
                mb_expect(hb1, 4096);
                bulk_g2s(as0 + (run & 1) * 8192 + 4096, irow + 2048, 4096, hb1, pol);
              }
            }
          }
        }
      }
    }
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  if (warp == 9) {  // reducer
    if (bid == 0 && lane < 16) fin_zero_next(sync_base, ssq_base, P, lane);
    int k = 0;
    float ys0[8], ys8[8];  // this CTA's GEMM2 tile rows g / g + 8, per slot
    float pc0 = 0.f, pc8 = 0.f;  // 1 + post_norm_w of those rows
    int ctile = -1;  // the CTA's GEMM2 tile (the same for every slot)
#pragma unroll
    for (int j = 0; j < 8; ++j) { ys0[j] = 0.f; ys8[j] = 0.f; }
    for (int ph = 0; ph < 2; ++ph) {
      const int TPE = ph ? 256 : 512;
      for (int s = 0; s < nslot; ++s) {
        const int R = ph ? N1 : s * 512;
        int i0 = (bid - R) % G, iend = TPE, istep = G;
        if (i0 < 0) i0 += G;
        if (ph == 0 && s == nslot - 1) { i0 = li0; iend = lend; istep = lstep; }  // the last slot's K halves
        const int e = s_exp[s], cnt = s_cnt[s], off = s_off[s];
        const float sc = (ph ? gs2[e] : gs13[e]) * 256.0f;
        int nrun = 0;
        for (int i = i0; i < iend; i += istep, ++k) {
          const int b = k & 1;
          float pn0 = 0.f, pn8 = 0.f;  // GEMM2 epilogue: post_norm_w before the partials' wait
          if (ph) { pn0 = pf1_ldg_bf16(pnw + i * 16 + g); pn8 = pf1_ldg_bf16(pnw + i * 16 + g + 8); }
          mb_wait(bar0 + 8 * (2 * ST + b), (k >> 1) & 1);
          float v0 = 0.f, v2 = 0.f;  // M = 1: column 0 of rows g / g + 8 (every MMA column is the same token)
#pragma unroll
          for (int w = 0; w < 8; ++w) {  // float2 partials: [buffer][warp][lane]
            const float2 pv = reinterpret_cast<const float2*>(red)[(b * 8 + w) * 32 + lane];
            v0 += pv.x; v2 += pv.y;
          }
          __syncwarp();
          mb_arrive(bar0 + 8 * (2 * ST + 2 + b));  // every lane: its reads are released
          if (ph == 0) {
            if (2 * t < cnt) {  // one SiLU per lane (the token's columns are identical)
              const float gt = v0 * sc, up = v2 * sc;
              const __nv_bfloat16 iv = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
              inter[(size_t)(off + 2 * t) * TINY_HID + i * 8 + g] = iv;
              if (2 * t + 1 < cnt) inter[(size_t)(off + 2 * t + 1) * TINY_HID + i * 8 + g] = iv;
            }
          } else {
            const float y0 = v0 * sc, y8 = v2 * sc;
#pragma unroll
            for (int j = 0; j < 8; ++j)
              if (j == s) { ys0[j] = y0; ys8[j] = y8; }
            ctile = i;
            const float w0 = 1.f + pn0, w8 = 1.f + pn8;
            pc0 = w0; pc8 = w8;
            const float a0 = (v0 * sc) * w0, a2 = (v2 * sc) * w8;
            float s0 = a0 * a0 + a2 * a2;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            if (g == 0 && t == 0)  // M = 1: one pair per slot (off == s)
              atomicAdd(s < 3 ? reinterpret_cast<float*>(sync + PF_FIN + 1 + s) : ssq + off, s0);
          }
          ++nrun;
        }
        if (ph == 0 && nrun > 0) {  // publish this CTA's GEMM1 tiles of the slot
          __syncwarp();
          if (lane == 0) publish_add(sync + ((s == nslot - 1 && !hlo) ? PF1_H1 : s), nrun);  // half 1: own counter
        }
        if (ph == 0 && s == nslot - 1 && lane == 0) mb_arrive(lpf);  // the producer may now load the W2 tile
      }
    }
    __syncwarp();
    if (lane == 0) fin_arrive_rel(sync_base, P);
    if (ctile >= 0 || bid == 0) {  // this CTA's 16 output columns, once every CTA's sums of squares are in
      int4 f;
      while (true) {  // the counter and slots 0-2's sums in one 16-B acquire load
        asm volatile("ld.acquire.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "l"(sync + PF_FIN) : "memory");
        if (f.x >= G) break;
      }
      if (bid == 0 && lane == 0) sync_base[PF_PAR] = P ^ 1;   // every CTA has read this call's parity
      if (ctile < 0) return;
      float a0 = 0.f, a8 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < nslot) {
          const float q = j == 0 ? __int_as_float(f.y) : j == 1 ? __int_as_float(f.z)
                        : j == 2 ? __int_as_float(f.w) : __ldcg(ssq + j);
          const float r = rsqrtf(q * (1.f / TINY_HID) + 1e-8f) * s_tws[j];
          a0 += ys0[j] * pc0 * r;
          a8 += ys8[j] * pc8 * r;
        }
      }
      if (t == 0) {
        out[ctile * 16 + g] = __float2bfloat16(a0);
        out[ctile * 16 + g + 8] = __float2bfloat16(a8);
      }
    }
    return;
  }
  // consumers: warp kw owns K range [kw * 512, kw * 512 + 512); the B operand (all 8 columns = the token's
  // activation row) comes from shared memory: x for GEMM1, the slot's staged inter row for GEMM2
  const int kw = warp;
  {
    int k = 0, run = -1;
    for (int ph = 0; ph < 2; ++ph) {
      const int TPE = ph ? 256 : 512;
      for (int s = 0; s < nslot; ++s) {
        const int R = ph ? N1 : s * 512;
        int i0 = (bid - R) % G, iend = TPE, istep = G;
        if (i0 < 0) i0 += G;
        if (ph == 0 && s == nslot - 1) { i0 = li0; iend = lend; istep = lstep; }  // the last slot's K halves
        for (int i = i0; i < iend; i += istep, ++k) {
          if (ph == 1 && i == i0) ++run;
          const uint32_t ab = (ph ? as0 + (run & 1) * 8192 : xs) + kw * 1024 + t * 32;
          const int st = k % ST;
          mb_wait(bar0 + 8 * st, (k / ST) & 1);
          if (ph == 1 && i == i0 && s == nslot - 1) mb_wait(kw < 4 ? hb0 : hb1, 0);  // this warp's K half of the row
          const uint32_t sb = ring0 + st * TINY_TILE;
          float acc[2][4];
#pragma unroll
          for (int ii = 0; ii < 2; ++ii)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[ii][r] = 0.f;
          uint4 qn = lds128(sb + ((kw * 8 + 0) * 32 + lane) * 16);
          S5w s5 = {0u, 0u, 0u, 0u, 0u};
          if constexpr (CS == 2) s5 = s5_load(sb, kw, lane);
          uint32_t swn = CS == 2 ? 0u : CS ? lds32(sb + TINY_CODE + ((kw * 3 + 0) * 32 + lane) * 4)
                                           : lds32(sb + TINY_CODE + ((kw * 4 + 0) * 32 + lane) * 4);
          const uint32_t sw1 = CS == 1 ? lds32(sb + TINY_CODE + ((kw * 3 + 1) * 32 + lane) * 4) : 0u;
          const uint32_t sw2 = CS == 1 ? lds32(sb + TINY_CODE + ((kw * 3 + 2) * 32 + lane) * 4) : 0u;
          uint4 an0 = lds128(ab), an1 = lds128(ab + 16);
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const uint4 q = qn, a0 = an0, a1 = an1;
            const uint32_t swd = swn;
            if (c + 1 < 8) {
              qn = lds128(sb + ((kw * 8 + c + 1) * 32 + lane) * 16);
              if (!CS && (c & 1) == 1) swn = lds32(sb + TINY_CODE + ((kw * 4 + ((c + 1) >> 1)) * 32 + lane) * 4);
              an0 = lds128(ab + (c + 1) * 128);
              an1 = lds128(ab + (c + 1) * 128 + 16);
            }
            uint32_t S_;
            if constexpr (CS == 2) {  // S5 5-bit scale codes
              S_ = scl5(s5, c);
            } else if constexpr (CS != 0) {  // S6 6-bit scale codes (swd = word 0)
              S_ = scl6(swd, sw1, sw2, c);
            } else {
              const uint32_t sp = __byte_perm(swd, 0, (c & 1) ? 0x4342 : 0x4140);
              S_ = sp * 16u + 0x77007700u;
            }
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
              uint32_t A0, A1, A2, A3;
              dequant10(qw[s4], S_, A0, A1, A2, A3);
              const uint4& bb = (s4 >> 1) ? a1 : a0;
              const uint32_t b0 = (s4 & 1) ? bb.z : bb.x, b1 = (s4 & 1) ? bb.w : bb.y;
              mma_bf16(acc[c & 1], A0, A1, A2, A3, b0, b1);
            }
          }
          __syncwarp();
          mb_arrive(bar0 + 8 * (ST + st));  // every lane: its reads of the slot are released
          const int b = k & 1;
          mb_wait(bar0 + 8 * (2 * ST + 2 + b), ((k >> 1) & 1) ^ 1);
          reinterpret_cast<float2*>(red)[(b * 8 + kw) * 32 + lane] =
              make_float2(acc[0][0] + acc[1][0], acc[0][2] + acc[1][2]);  // M = 1: column 0 (all columns equal)
          __syncwarp();
          mb_arrive(bar0 + 8 * (2 * ST + b));  // every lane: its partials are released
        }
      }
    }
  }
  // a token with no local route: zero output (with local routes every GEMM2 tile owner writes its own columns)
  if (nslot == 0 && bid < 16) out[bid * 256 + tid] = __float2bfloat16(0.f);
}

static cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream(); }
static int num_sms() {
  static int n = 0;
  if (n == 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); }
  return n;
}
}  // namespace tiny

void tiny_pf(torch::Tensor X, torch::Tensor ids, torch::Tensor tw, torch::Tensor t13, torch::Tensor gs13,
             torch::Tensor t2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor y,
             torch::Tensor ssq, torch::Tensor sync, torch::Tensor out, int64_t order, int64_t cs) {
  using namespace tiny;
  const int M = (int)X.size(0);
  TORCH_CHECK(M >= 1 && M <= 8, "tiny pf: M out of range");
  if (M == 1) {
    constexpr int ST1 = 2;
    auto k1 = cs == 2 ? pf1_kernel<ST1, 2> : cs ? pf1_kernel<ST1, 1> : pf1_kernel<ST1, 0>;  // S5 / S6 / plain-scale tiles
    constexpr int SMEM1 = PF1_SMEM(ST1);
    static int grid1 = 0;
    if (grid1 == 0) {
      cudaFuncSetAttribute(pf1_kernel<ST1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1);
      cudaFuncSetAttribute(pf1_kernel<ST1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1);
      cudaFuncSetAttribute(pf1_kernel<ST1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM1);
      int nb = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k1, PF_THREADS, SMEM1);
      TORCH_CHECK(nb >= 1, "tiny pf1: the kernel does not fit on an SM");
      grid1 = num_sms() * (nb < 2 ? nb : 2);
      TORCH_CHECK(grid1 >= 256, "tiny pf1: needs at least 256 CTAs (one GEMM2 tile per CTA and slot)");
      grid1 = 256;  // 512 GEMM1 + 256 GEMM2 tiles per slot: exactly 2 + 1 per CTA (the fin barrier waits for no straggler)
    }
    k1<<<grid1, PF_THREADS, SMEM1, cur_stream()>>>(
        reinterpret_cast<const uint8_t*>(t13.data_ptr()), reinterpret_cast<const uint8_t*>(t2.data_ptr()),
        gs13.data_ptr<float>(), gs2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        ids.data_ptr<int>(), tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(), ssq.data_ptr<float>(),
        sync.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    return;
  }
  constexpr int ST = 2;
  auto kern = cs == 2 ? pf_kernel<ST, 2> : cs ? pf_kernel<ST, 1> : pf_kernel<ST, 0>;  // S5 / S6 / plain-scale tiles
  constexpr int SMEM = TINY_SMEM_OF(ST);
  static int grid = 0;
  if (grid == 0) {
    cudaFuncSetAttribute(pf_kernel<ST, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(pf_kernel<ST, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(pf_kernel<ST, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, PF_THREADS, SMEM);
    TORCH_CHECK(nb >= 1, "tiny pf: the kernel does not fit on an SM");
    grid = num_sms() * (nb < 2 ? nb : 2);  // every CTA co-resident (the kernel spins on other CTAs' progress)
  }
  kern<<<grid, PF_THREADS, SMEM, cur_stream()>>>(
      reinterpret_cast<const uint8_t*>(t13.data_ptr()), reinterpret_cast<const uint8_t*>(t2.data_ptr()),
      gs13.data_ptr<float>(), gs2.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
      ids.data_ptr<int>(), tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()), M,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(), ssq.data_ptr<float>(),
      sync.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)order);
}
"""

_TINY_DECL = r"""
void tiny_pf(torch::Tensor X, torch::Tensor ids, torch::Tensor tw, torch::Tensor t13, torch::Tensor gs13,
             torch::Tensor t2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor inter, torch::Tensor y,
             torch::Tensor ssq, torch::Tensor sync, torch::Tensor out, int64_t order, int64_t cs);
"""
_TINY_EXT_NAME = "muse_moe_tinyk12_g256f"
_TINY_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "--use_fast_math", "-std=c++20"]
_TINY_ORDER = 1  # pf_kernel (M = 2..8) item order: 0 contiguous, 1 two-phase
_TINY_CS = 1  # 1 = S5 / S6 tiles (5- or 6-bit block-scale codes) when the weights allow it, 0 = plain scale bytes
# ring-tile code-word layout of _tiny_ring_words: (row half h, code j of the 4-code group) -> (magnitude bit, sign bit);
# _tiny_dq10_words then re-places the bits for dequant10
_TINY_POS = {(0, 0): (6, 15), (0, 1): (22, 31), (1, 0): (0, 9), (1, 1): (16, 25),
             (0, 2): (3, 10), (0, 3): (19, 26), (1, 2): (11, 14), (1, 3): (27, 30)}


def _tiny_build():
    t0 = time.perf_counter()
    mod = load_inline(name=_TINY_EXT_NAME, cpp_sources=_TINY_DECL, cuda_sources=_TINY_CU, functions=["tiny_pf"],
                      extra_cuda_cflags=_TINY_FLAGS, verbose=False)
    print(f"[moe tiny] load_inline build {time.perf_counter() - t0:.1f} s", flush=True)
    return mod


def _tiny_ring_words(wq, gated):
    """uint8 [R, 2048] packed E2M1 -> int32 code words in mma.sync A-fragment order (the _TINY_POS layout)."""
    R = wq.shape[0]
    codes = torch.stack((wq & 0x0F, wq >> 4), dim=-1).flatten(-2)          # [R, 4096], element 2i = low nibble
    T = R // 16
    if gated:  # tile T: rows 0-7 gate T*8.., rows 8-15 up 4096 + T*8..
        codes = codes.view(2, T, 8, 4096).permute(1, 0, 2, 3).reshape(R, 4096)
    # codes [T, h, g, C, t, s, j] -> [T, C, g, t, s, h, j]
    c = codes.view(T, 2, 8, 64, 4, 4, 4).permute(0, 3, 2, 4, 5, 1, 6).contiguous()
    word = torch.zeros(c.shape[:5], dtype=torch.int64, device=c.device)
    for h in range(2):
        for j in range(4):
            cc = c[..., h, j].to(torch.int64)
            mb, sb = _TINY_POS[(h, j)]
            word |= ((cc & 7) << mb) | ((cc >> 3) << sb)
    word = ((word + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)
    return word.reshape(-1)


def _tiny_dq10_words(n):
    """_TINY_POS-layout code words (int32) -> the dq10 layout read by dequant10: a lossless permutation of the 32 bits
    of every word; asserts that dequant10's four extracted bf16x2 patterns equal the _TINY_POS layout's (a fixed
    bijection, exact for every word)."""
    M = 0x81C081C0
    q = n.to(torch.int64) & 0xFFFFFFFF
    r0 = q & M
    r1 = (q << 6) & M
    r2 = ((q << 3) & 0x01C001C0) | ((q << 5) & 0x80008000)
    r3 = ((q >> 5) & 0x01C001C0) | ((q << 1) & 0x80008000)
    m = r0 | (r1 >> 3) | ((r2 & 0x01C001C0) >> 6) | ((r2 & 0x80008000) >> 1) | ((r3 & 0x01C001C0) << 3) | ((r3 & 0x80008000) >> 2)
    assert torch.equal(m & M, r0)
    assert torch.equal((m << 3) & M, r1)
    assert torch.equal((((m & 0x40074007) * 66) & 0xFFFFFFFF) & M, r2)
    assert torch.equal(((m >> 3) & 0x01C001C0) | ((m << 2) & 0x80008000), r3)
    return ((m + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _tiny_dq8_words(m):
    """dq10-layout code words (int32) -> the dq8 layout read by dequant10's 8-op form: pair 0 stays at bits 6-8 /
    22-24 + signs 15 / 31; pair 1 rotated left by 3, pair 2 rotated left by 6; pair 3's bf16 bits {6, 7, 8, 15} /
    {22, 23, 24, 31} at bits {3, 4, 0, 1} / {19, 20, 16, 17} (one multiply by 2^3 + 2^8 + 2^14 moves them back). A
    lossless permutation of the 32 bits of every word; asserts that the four extracted bf16x2 patterns equal dq10's for
    every word (so every dequantized BF16 weight is unchanged)."""
    M, F = 0x81C081C0, 0xFFFFFFFF
    q = m.to(torch.int64) & F
    r0 = q & M
    r1 = (q << 3) & M
    r2 = (((q & 0x40074007) * 66) & F) & M
    r3 = ((q >> 3) & 0x01C001C0) | ((q << 2) & 0x80008000)

    def rotl(x, k):
        return ((x << k) | (x >> (32 - k))) & F

    def rotr(x, k):
        return ((x >> k) | (x << (32 - k))) & F
    w = r0 | rotl(r1, 3) | rotl(r2, 6)
    for t, s in ((6, 3), (7, 4), (8, 0), (15, 1), (22, 19), (23, 20), (24, 16), (31, 17)):
        w = w | (((r3 >> t) & 1) << s)
    assert torch.equal(w & M, r0)
    assert torch.equal(rotr(w, 3) & M, r1)
    assert torch.equal(rotr(w, 6) & M, r2)
    assert torch.equal((((w & 0x001B001B) * 16648) & F) & M, r3)
    return ((w + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _tiny_ring_tiles(q, sf, gated):
    """Per 16-row tile: its 32 KB of code words, then its 4 KB of E4M3 scale bytes as [kw 8][j 4][lane 32][c&1][h]."""
    R = sf.shape[0]
    T = R // 16
    sfb = sf.view(torch.uint8)
    if gated:
        sfb = sfb.view(2, T, 8, 256).permute(1, 0, 2, 3).reshape(R, 256)
    s = sfb.view(T, 2, 8, 32, 2, 4).permute(0, 3, 2, 5, 4, 1).contiguous().view(T, 4096)
    codes = q.view(torch.uint8).view(T, 32768)
    return torch.cat((codes, s), dim=1).contiguous()


def _tiny_s6_tiles(te):
    """S6: [NT, 36864] ring tiles -> [NT, 35840] tiles (the same 32 KB of code words + per (warp kw, lane) 3 words of
    6-bit scale codes b - 0x40, at [kw 8][word 3][lane 32]); None when a scale byte is outside [0x40, 0x7F] or when
    the kernel's decode (scl6) does not reproduce the plain bytes' bf16x2 multiplier for every tile, lane and chunk."""
    NT = te.shape[0]
    M32 = (1 << 32) - 1
    sc = te[:, 32768:].view(NT, 8, 4, 32, 2, 2).to(torch.int64)    # [tile, kw, j, lane, bb, h]
    if int(sc.min()) < 0x40 or int(sc.max()) > 0x7F:
        return None
    ab = sc.permute(0, 1, 3, 2, 4, 5).reshape(NT, 8, 32, 8, 2) - 0x40   # [tile, kw, lane, chunk c = 2 j + bb, h]
    a, b = ab[..., 0], ab[..., 1]
    w0 = ((a[..., 0] << 4) | (a[..., 1] << 10) | (a[..., 6] & 0xF) |
          (b[..., 0] << 20) | (b[..., 1] << 26) | ((b[..., 6] & 0xF) << 16)) & M32
    w1 = ((a[..., 2] << 4) | (a[..., 3] << 10) | (a[..., 6] >> 4) | ((a[..., 7] & 3) << 2) |
          (b[..., 2] << 20) | (b[..., 3] << 26) | ((b[..., 6] >> 4) << 16) | ((b[..., 7] & 3) << 18)) & M32
    w2 = ((a[..., 4] << 4) | (a[..., 5] << 10) | (a[..., 7] >> 2) |
          (b[..., 4] << 20) | (b[..., 5] << 26) | ((b[..., 7] >> 2) << 16)) & M32
    old = ((sc[..., 0] | (sc[..., 1] << 16)) * 16 + 0x77007700) & M32               # [tile, kw, j, lane, bb]
    old = old.permute(0, 1, 3, 2, 4).reshape(NT, 8, 32, 8)
    dec = torch.stack([w0 & 0x03F003F0, (w0 >> 6) & 0x03F003F0, w1 & 0x03F003F0, (w1 >> 6) & 0x03F003F0,
                       w2 & 0x03F003F0, (w2 >> 6) & 0x03F003F0,
                       ((w0 & 0x000F000F) << 4) | ((w1 & 0x00030003) << 8),
                       ((w1 & 0x000C000C) << 2) | ((w2 & 0x000F000F) << 6)], dim=-1)
    dec = (dec + 0x7B007B00) & M32
    if not torch.equal(dec, old):
        return None
    words = torch.stack([w0, w1, w2], dim=2)                                       # [tile, kw, word, lane]
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    return torch.cat((te[:, :32768], words.contiguous().view(NT, 768).view(torch.uint8)), dim=1).contiguous()


def _tiny_s5_tiles(te):
    """S5: [NT, 36864] ring tiles -> [NT, 35456] tiles (35344 B used) (the same 32 KB of code words, then per (warp kw, lane) the words
    A, B and the halfword H of 5-bit scale codes b - base (mid's S5 packing of 8 (row g, row g + 8) pairs: pair q =
    chunk c of the warp's K range), then 16 B holding the tile's base byte); None when a tile's scale bytes span more
    than 32 values or a decoded multiplier (code << 4) + (base * 16 + 0x7700) differs from the plain bytes' one."""
    NT = te.shape[0]
    M32 = (1 << 32) - 1
    sc = te[:, 32768:].view(NT, 8, 4, 32, 2, 2).to(torch.int64)    # [tile, kw, j, lane, bb, h]
    base = sc.amin(dim=(1, 2, 3, 4, 5))
    if int((sc.amax(dim=(1, 2, 3, 4, 5)) - base).max()) > 31:
        return None
    p = (sc - base[:, None, None, None, None, None]).permute(0, 1, 3, 2, 4, 5).reshape(NT, 8, 32, 8, 2)   # [.., c, h]
    lo, hi = p[..., 0], p[..., 1]
    h7 = hi[..., 7]
    A = (lo[..., 0] | (lo[..., 1] << 5) | (lo[..., 4] << 10) | (((h7 >> 1) & 1) << 15) |
         (hi[..., 0] << 16) | (hi[..., 1] << 21) | (hi[..., 4] << 26) | (((h7 >> 2) & 1) << 31))
    B = (lo[..., 2] | (lo[..., 3] << 5) | (lo[..., 5] << 10) | (((h7 >> 3) & 1) << 15) |
         (hi[..., 2] << 16) | (hi[..., 3] << 21) | (hi[..., 5] << 26) | (((h7 >> 4) & 1) << 31))
    H = lo[..., 6] | (lo[..., 7] << 5) | (hi[..., 6] << 10) | ((h7 & 1) << 15)
    K = ((base * 16 + 0x7700) * 0x10001) & M32
    sp = (((((A >> 15) & 1) | (((A >> 31) & 1) << 8) | (((B >> 15) & 1) << 16) | (((B >> 31) & 1) << 24))
           * 0x408102) & M32)
    W2 = ((A >> 10) & 0x001F001F) | ((B >> 5) & 0x03E003E0)
    W3 = (H & 0x3FF) | ((H << 6) & 0x3F0000) | (sp & 0x03C00000)
    Kb = K[:, None, None]
    dec = torch.stack([((v & 0x001F001F) << 4) + Kb if mt == 0 else ((v & 0x03E003E0) >> 1) + Kb
                       for v in (A, B, W2, W3) for mt in (0, 1)], dim=-1) & M32       # [tile, kw, lane, c]
    old = ((sc[..., 0] | (sc[..., 1] << 16)) * 16 + 0x77007700) & M32                 # [tile, kw, j, lane, bb]
    old = old.permute(0, 1, 3, 2, 4).reshape(NT, 8, 32, 8)
    if not torch.equal(dec, old):
        return None
    to32 = lambda x: torch.where(x >= (1 << 31), x - (1 << 32), x).to(torch.int32)
    Aw = to32(A.reshape(NT, 256)).view(torch.uint8)
    Bw = to32(B.reshape(NT, 256)).view(torch.uint8)
    Hp = H.reshape(NT, 128, 2)
    Hw = to32(Hp[..., 0] | (Hp[..., 1] << 16)).view(torch.uint8)
    bw = torch.zeros((NT, 4), dtype=torch.int32, device=te.device)
    bw[:, 0] = base.to(torch.int32)
    pad = torch.zeros((NT, 112), dtype=torch.uint8, device=te.device)   # 128-B aligned tile stride
    return torch.cat((te[:, :32768], Aw, Bw, Hw, bw.view(torch.uint8), pad), dim=1).contiguous()


def _tiny_prepare(weights):
    """The section's build + its lossless repack of the 32 local experts (read-only on the given weights)."""
    t0 = time.perf_counter()
    mod = _tiny_build()
    t1 = time.perf_counter()
    sl = slice(FAST_LOCAL_START, FAST_LOCAL_START + FAST_LOCAL_COUNT)
    w13, w13_sf, w2, w2_sf = weights["w13"][sl], weights["w13_sf"][sl], weights["w2"][sl], weights["w2_sf"][sl]
    sfmin = min(int(w13_sf.view(torch.uint8).min()), int(w2_sf.view(torch.uint8).min()))
    sfmax = max(int(w13_sf.view(torch.uint8).max()), int(w2_sf.view(torch.uint8).max()))
    # the in-kernel E4M3 -> bf16 scale conversion is exact for positive normal block scales (bytes 0x08-0x7E)
    if not (sfmin >= 8 and sfmax <= 0x7E):
        raise _SectionNotApplicable(f"block scale bytes {sfmin:#x}..{sfmax:#x} outside [0x08, 0x7E]")
    E = w13.shape[0]
    dev = w13.device
    t13 = torch.empty((E, 512, 36864), dtype=torch.uint8, device=dev)
    t2 = torch.empty((E, 256, 36864), dtype=torch.uint8, device=dev)
    for e in range(E):
        t13[e].copy_(_tiny_ring_tiles(_tiny_dq8_words(_tiny_dq10_words(_tiny_ring_words(w13[e], True))), w13_sf[e], True))
        t2[e].copy_(_tiny_ring_tiles(_tiny_dq8_words(_tiny_dq10_words(_tiny_ring_words(w2[e], False))), w2_sf[e], False))
    # S5 block-scale codes when every tile fits (one copy kept), else S6, else the plain-scale tiles (CS 2 / 1 / 0)
    cs = 0
    if _TINY_CS:
        t13c = torch.empty((E, 512, 35456), dtype=torch.uint8, device=dev)
        t2c = torch.empty((E, 256, 35456), dtype=torch.uint8, device=dev)
        cs = 2
        for e in range(E):
            a, b = _tiny_s5_tiles(t13[e]), _tiny_s5_tiles(t2[e])
            if a is None or b is None:
                cs = 0
                break
            t13c[e].copy_(a)
            t2c[e].copy_(b)
        if cs:
            t13, t2 = t13c, t2c
        t13c = t2c = None
    if _TINY_CS and cs == 0:
        t13c = torch.empty((E, 512, 35840), dtype=torch.uint8, device=dev)
        t2c = torch.empty((E, 256, 35840), dtype=torch.uint8, device=dev)
        cs = 1
        for e in range(E):
            a, b = _tiny_s6_tiles(t13[e]), _tiny_s6_tiles(t2[e])
            if a is None or b is None:
                cs = 0
                break
            t13c[e].copy_(a)
            t2c[e].copy_(b)
        if cs:
            t13, t2 = t13c, t2c
        else:
            print("[moe tiny] S6 scale codes not applicable (a scale byte below 0x40); plain-scale tiles", flush=True)
        t13c = t2c = None
    torch.cuda.synchronize()
    print(f"[moe tiny] prepare: build {t1 - t0:.1f} s, repack {time.perf_counter() - t1:.1f} s, scale codes {cs} (2 S5, 1 S6)",
          flush=True)
    # pf_kernel's scratch: inter / y rows for up to 64 pairs (rewritten every call), ssq and two counter sets + a
    # parity word (zeroed here for the first call; each call's last fin arrival re-zeroes the previous call's set)
    return {"mod": mod, "cs": cs, "t13": t13, "t2": t2, "gs13": weights["w13_gs"][sl].float().contiguous(),
            "gs2": weights["w2_gs"][sl].float().contiguous(), "pnw": weights["post_norm_w"].contiguous(),
            "inter": torch.empty((64, 4096), dtype=torch.bfloat16, device=dev),
            "y": torch.empty((64, 4096), dtype=torch.float32, device=dev),
            "ssq": torch.zeros((128,), dtype=torch.float32, device=dev),
            "sync": torch.zeros((192,), dtype=torch.int32, device=dev)}  # two counter sets + parity


def _tiny_kernel_fn(data, st):
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    dev = x.device
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    st["mod"].tiny_pf(x, ids, tw, st["t13"], st["gs13"], st["t2"], st["gs2"], st["pnw"], st["inter"], st["y"],
                      st["ssq"], st["sync"], out, _TINY_ORDER, st["cs"])
    return out


_register_section("tiny", 1, 8, _tiny_prepare, _tiny_kernel_fn)
# ==== section tiny end ====

# ==== section mid begin ====
# Section mid (M = 9..48): two launches per call.
# - mid_ws3_kernel (the call's first kernel, plain launch): a persistent warp-specialized fused MoE kernel, 3 CTAs per
#   SM, each 4 consumer warps + 1 producer warp. Every CTA reads topk_ids itself (per-expert token counts and token
#   masks, the local experts in LPT order; pair row pp = e * ceil8(M) + rank, rank = earlier tokens routed to e). The
#   prologue is kept short (the call's first weight copy waits for it): the LPT rank from 32 broadcast smem reads, the
#   cold global-scale loads stored to smem only before the LPT barrier, the k-th token of an expert by a popc select;
#   the producer issues its first item's first weight copy right after that barrier (its rows, header and arrival
#   follow in the producer loop).
#   One dynamic work queue: every GEMM1 item (expert, 128-row block of w13, 16 stages of 4 x 64 K) before every GEMM2
#   item (expert, 128-row block of w2, one K-quarter of 4 stages; the last LPT expert's GEMM2 work as 16 one-stage
#   K-parts per block, so the queue ends finely). The producer streams each stage's NVFP4 weights (one bulk copy) and
#   the pass's activation rows (one 512-B bulk copy per row: hidden_states rows of the expert's tokens for GEMM1, the
#   expert's inter rows for GEMM2) into a 72 KB byte ring; the consumers dequantize E2M1 x E4M3 exactly to BF16 in
#   registers and run mma.sync m16n8k16 with FP32 accumulation. GEMM1 writes SiLU(gate) * up as BF16 (inter, rounded
#   as SGLang's) and zeroes the pass's y rows in its 64 columns, then publishes the item (bar.sync, then one
#   red.release.gpu add by thread 0) for the expert's GEMM2 items; a GEMM2 item's producer may issue its first weight
#   stages (bytes posted with mbarrier.expect_tx, no arrival), waits for (acquires) the expert's 64 GEMM1 items, then
#   copies inter and arrives on those stages, so the consumers' wait on them orders after the acquire. GEMM2 red.adds
#   FP32 partial products (times the FP32 global scale) into y.
# - mid_combine3_kernel (PDL): per token, y * (1 + post_norm_w) in FP32, the post-expert RMSNorm (eps 1e-8) per local
#   route, the routing weights and the sum over the token's local routes -> BF16 (exact zero rows for tokens without a
#   local route); it also resets the work queue / GEMM1 counters for the next call (prepare zeroes them first) and,
#   once ws3 has completed, puts the L2 lines ws3 read with an evict_last hint (the token's hidden_states row and its
#   pair rows of inter, re-read by every weight block during the call) back to normal priority, so no line keeps
#   evict_last priority after the call. Weight copies: evict_first on a weight's last pass, evict_normal before it.
# Weights: a lossless permutation of the E2M1 code words (dq8 layout, bit-identity asserted in prepare), kept in
# two layouts with their own build of the same source: (1) E4M3 block scales as exact 6-bit codes (b - 0x40, MID_S6;
# every byte checked; a weight set with a scale byte outside [0x40, 0x7F] keeps 8-bit scales, MID_S6 0) for every M;
# (2) when every stage fits, 5-bit codes b - base with one base byte per (128-row block, stage) in a 64 KB table
# (MID_S5: every decoded multiplier checked against the 8-bit path's; the producer puts the stage's multiplier constant
# into the stage header), used for M <= _MID_S5_MMAX (fewer bytes; at larger M the passes are consumer-bound and the
# 5-bit decode costs more than the bytes save). FP32 global scales as given.
_MID_CU = r"""// Section mid (M = 9..48) of the muse_moe_w4a16 submission: mid_ws3_kernel (persistent fused GEMM1 + GEMM2, first kernel
// of the call) -> mid_combine3_kernel (PDL: post-expert RMSNorm, routing weights, sum over local routes).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef MID_S6
#define MID_S6 0       // 1: the stages carry 6-bit E4M3 scale codes (prepare checks they are exact)
#endif
#ifndef MID_S5
#define MID_S5 0       // 1: 5-bit scale codes, one base per (block, stage) in btab (prepare checks they are exact)
#endif
#define HID 4096
#define META_CTR1 2    // work-queue counter
#define META_DONE 100  // + LPT slot: finished GEMM1 items of the slot's expert (64 when complete)
#define MID_MMAX 48
#define MID_SMAX 8     // ring slots (stage headers / barrier pairs)
#define MID_RINGB 73728
#define MID_NB 3       // CTAs per SM
#define MID_NTMAX 4    // tokens per pass: 8 x NTMAX
#define WS_CH 4608     // 8-bit scales: bytes per (128-row block, 64-K chunk) = 8 x 512 B code words + 512 B scales
#define WS_CODE 4096
#define MID_AROW 528   // smem bytes per activation row of a stage (4 x 128 B + 16 B pad: conflict-free 16-byte shared loads)
#define MID_WB (MID_S5 ? 4 * WS_CODE + 1280 : MID_S6 ? 4 * WS_CODE + 1536 : 4 * WS_CH)   // weight bytes per stage
#define MID_WBA ((MID_WB + 1023) & ~1023)                  // a stage's activation rows start here

namespace moe_mid {

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#define CMASK 0x81C081C0u
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t s) {
  const __nv_bfloat162 sv = *reinterpret_cast<const __nv_bfloat162*>(&s);
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(sv));
  return *reinterpret_cast<uint32_t*>(&r);
}
// E2M1 x E4M3 -> exact BF16 pairs from one re-placed 32-bit code word (8 codes; 8 integer ops + 4 HMUL2, the dq8
// layout of _mid_dq8_words): pair 0 (row g) at bits 6-8 / 22-24 + signs 15 / 31; pair 1 (row g+8) rotated left by 3
// and pair 2 (row g) rotated left by 6 (one funnel shift + mask each); pair 3 (row g+8) at bits {3, 4, 0, 1} /
// {19, 20, 16, 17}: one multiply by 2^3 + 2^8 + 2^14 moves them onto bf16 bits {6, 7, 8, 15} / {22, 23, 24, 31}.
// The code value lands as bf16 * 2^-126 and S = the two rows' block scales as bf16 * 2^118; the FP32 global scale * 256
// restores the product on the FP32 accumulators.
__device__ __forceinline__ void dequant10(uint32_t q, uint32_t S, uint32_t& A0, uint32_t& A1, uint32_t& A2,
                                          uint32_t& A3) {
  const uint32_t r0 = q & CMASK;
  const uint32_t r1 = __funnelshift_r(q, q, 3) & CMASK;
  const uint32_t r2 = __funnelshift_r(q, q, 6) & CMASK;
  uint32_t m3;
  asm("mul.lo.u32 %0, %1, 16648;" : "=r"(m3) : "r"(q & 0x001B001Bu));
  const uint32_t r3 = m3 & CMASK;
  A0 = bmul_lo(r0, S); A1 = bmul_hi(r1, S); A2 = bmul_lo(r2, S); A3 = bmul_hi(r3, S);
}
__device__ __forceinline__ int nth_bit(uint32_t m, int k) {   // position of the (k + 1)-th set bit of m
  int pos = 0, c;
  c = __popc(m & 0xFFFFu); if (k >= c) { k -= c; pos += 16; m >>= 16; }
  c = __popc(m & 0xFFu);   if (k >= c) { k -= c; pos += 8;  m >>= 8; }
  c = __popc(m & 0xFu);    if (k >= c) { k -= c; pos += 4;  m >>= 4; }
  c = __popc(m & 0x3u);    if (k >= c) { k -= c; pos += 2;  m >>= 2; }
  c = (int)(m & 1u);       if (k >= c) { pos += 1; }
  return pos;
}
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_expect_tx_only(uint32_t a, uint32_t bytes) {   // no arrival
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ bool mb_test(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mb_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n"
               "LAB_WAIT%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra DONE%=;\n\t"
               "bra LAB_WAIT%=;\n"
               "DONE%=:\n\t}" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
// S5: the multiplier constant of stage kss from the item's 16 stage bases (bytes of bv)
__device__ __forceinline__ int s5_k(const uint4& bv, int kss) {
  const uint32_t w = kss < 8 ? (kss < 4 ? bv.x : bv.y) : (kss < 12 ? bv.z : bv.w);
  const uint32_t b = (w >> (8 * (kss & 3))) & 0xFFu;
  return (int)((b * 16u + 0x7700u) * 0x10001u);
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// One weight pass of NT 8-token n-tiles over `nst` stages: warp w owns the 2 m-tiles (32 rows) tile0, tile0 + 1 of
// the item's 128-row block; thread (g, t) holds rows g / g + 8 and k = 16 t .. 16 t + 15 of each 64-K chunk (the
// repacked weights' K permutation, one block scale per thread and row), so its B fragments of a chunk half are one
// 16-byte shared load of token g's natural-order row. Scales: with MID_S6, 3 words per lane and stage hold the 16 6-bit codes of
// the 4 chunks x 2 m-tiles x 2 rows (pair q = 2 c + mt; q 0 / 2 / 4 at bits 0-5 of words 0 / 1 / 2, q 1 / 3 / 5 at
// bits 6-11, q 6 / 7 split over the spare bits 12-15, re-assembled once per stage into z); the decoded multiplier
// (code_g << 4 | code_g8 << 20) + 0x7B007B00 equals the 8-bit path's (b_g | b_g8 << 16) * 16 + 0x77007700.
template <int NT>
__device__ __forceinline__ void ws3_pass(bool g1, uint32_t ring0, uint32_t bar0, const int4* hdr, int& slot,
                                         uint32_t& phase, int w, int lane, int ntok, int off, int p0, int tile0,
                                         float sc, void* __restrict__ outp, int nst) {
  const int g = lane >> 2, t = lane & 3;
  float acc[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;
#pragma unroll 1
  for (int ks = 0; ks < nst; ++ks) {
    mb_wait(bar0 + 8 * slot, phase);
    const uint32_t sb = ring0 + hdr[2 * slot + 1].x;
    uint32_t s6w0 = 0, s6w1 = 0, s6w2 = 0, s6z = 0, s5k = 0;
    if (MID_S5) {   // words of chunks 0 / 1 / 2 / 3: A, B, (A, B) bits 10-14 / 26-30, H + A / B spare bits
      const uint32_t sa = sb + 4 * WS_CODE + (w * 32 + lane) * 4;
      const uint32_t a = lds32(sa), b = lds32(sa + 512);
      const uint32_t hh = lds16(sb + 4 * WS_CODE + 1024 + (w * 32 + lane) * 2);
      s5k = (uint32_t)hdr[2 * slot].w;
      const uint32_t sp = ((__byte_perm(a, b, 0x7531) >> 7) & 0x01010101u) * 0x408102u;   // A15 A31 B15 B31 -> 22..25
      s6w0 = a; s6w1 = b;
      s6w2 = ((a >> 10) & 0x001F001Fu) | ((b >> 5) & 0x03E003E0u);
      s6z = (hh & 0x3FFu) | ((hh << 6) & 0x3F0000u) | (sp & 0x03C00000u);
    } else if (MID_S6) {
      const uint32_t sa = sb + 4 * WS_CODE + (w * 32 + lane) * 4;
      s6w0 = lds32(sa); s6w1 = lds32(sa + 512); s6w2 = lds32(sa + 1024);
      s6z = ((s6w0 >> 12) & 0x000F000Fu) | ((s6w1 >> 8) & 0x00F000F0u) | ((s6w2 >> 4) & 0x0F000F00u);
    }
#pragma unroll 1
    for (int c2 = 0; c2 < 4; c2 += 2) {   // two rolled chunk pairs per stage (one copy of the chunk code per pair half)
#pragma unroll
    for (int cu = 0; cu < 2; ++cu) {
      const int c = c2 + cu;
      const uint32_t cb = sb + c * ((MID_S6 || MID_S5) ? WS_CODE : WS_CH);
      const uint4 q0 = lds128(cb + ((2 * w) * 32 + lane) * 16);
      const uint4 q1 = lds128(cb + ((2 * w + 1) * 32 + lane) * 16);
      uint32_t Sg[2];
      if (MID_S5) {   // chunk c2 + cu's word; 5-bit fields at bits 0-4 | 16-20 (mt 0) and 5-9 | 21-25 (mt 1)
        const uint32_t v = cu ? (c2 ? s6z : s6w1) : (c2 ? s6w2 : s6w0);
        Sg[0] = ((v & 0x001F001Fu) << 4) + s5k;
        Sg[1] = ((v & 0x03E003E0u) >> 1) + s5k;
      } else if (MID_S6) {   // chunk c2 + cu's word: c2 0 -> w0 / w1, c2 2 -> w2 / z
        const uint32_t v = cu ? (c2 ? s6z : s6w1) : (c2 ? s6w2 : s6w0);
        Sg[0] = ((v & 0x003F003Fu) << 4) + 0x7B007B00u;
        Sg[1] = ((v & 0x0FC00FC0u) >> 2) + 0x7B007B00u;
      } else {
        const uint32_t sw = lds32(cb + WS_CODE + (w * 32 + lane) * 4);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) Sg[mt] = __byte_perm(sw, 0, mt ? 0x4342 : 0x4140) * 16u + 0x77007700u;
      }
      const uint32_t xb = sb + MID_WBA + (lane >> 2) * MID_AROW + c * 128 + (lane & 3) * 32;
#pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        uint32_t A[2][2][4];
        dequant10(jh ? q0.z : q0.x, Sg[0], A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
        dequant10(jh ? q0.w : q0.y, Sg[0], A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
        dequant10(jh ? q1.z : q1.x, Sg[1], A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
        dequant10(jh ? q1.w : q1.y, Sg[1], A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint4 b = lds128(xb + nt * (8 * MID_AROW) + jh * 16);   // k 16 t + 8 jh .. + 7 of token g
#pragma unroll
          for (int s2 = 0; s2 < 2; ++s2)
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
              mma_bf16(acc[mt][nt], A[mt][s2][0], A[mt][s2][1], A[mt][s2][2], A[mt][s2][3],
                       s2 ? b.z : b.x, s2 ? b.w : b.y);
        }
      }
    }
    }
    __syncwarp();
    if (lane == 0) mb_arrive(bar0 + 8 * (MID_SMAX + slot));
    if (++slot == MID_SMAX) { slot = 0; phase ^= 1u; }
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = nt * 8 + 2 * t + h;
        if (tk < ntok) {
          if (g1) {   // SiLU(gate) * up in FP32, rounded to BF16 into inter [pair][4096] (natural column order)
            const float gt = acc[mt][nt][h] * sc, up = acc[mt][nt][h + 2] * sc;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(outp)[(size_t)(off + p0 + tk) * HID + (tile0 + mt) * 8 + g] =
                __float2bfloat16(v);
          } else {   // a GEMM2 K-part: FP32 partial products red.added into y
            float* yy = reinterpret_cast<float*>(outp) + (size_t)(off + p0 + tk) * HID + (tile0 + mt) * 16 + g;
            atomicAdd(yy, acc[mt][nt][h] * sc);
            atomicAdd(yy + 8, acc[mt][nt][h + 2] * sc);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void mid_pass_nt(bool g1, int nt, uint32_t ring0, uint32_t bar0, const int4* hdr, int& slot,
                                            uint32_t& phase, int w, int lane, int ntok, int off, int p0, int tile0,
                                            float sc, void* outp, int nst) {
  switch (nt) {   // one inlined pass per n-tile count, shared by GEMM1 and GEMM2 items
    case 1: ws3_pass<1>(g1, ring0, bar0, hdr, slot, phase, w, lane, ntok, off, p0, tile0, sc, outp, nst); break;
    case 2: ws3_pass<2>(g1, ring0, bar0, hdr, slot, phase, w, lane, ntok, off, p0, tile0, sc, outp, nst); break;
    case 3: ws3_pass<3>(g1, ring0, bar0, hdr, slot, phase, w, lane, ntok, off, p0, tile0, sc, outp, nst); break;
    default: ws3_pass<4>(g1, ring0, bar0, hdr, slot, phase, w, lane, ntok, off, p0, tile0, sc, outp, nst); break;
  }
}

// Ring: MID_SMAX stage slots; slot k's header (2 int4: item / p0 / ntok / stage, ring offset / pair offset / count /
// FP32 scale) at smem + MID_RINGB + 32 k, its full barrier (1 arrival + the copies' bytes) and empty barrier (4
// consumer warps) at bar0 + 8 k and bar0 + 8 (MID_SMAX + k). Stages of variable size live in a byte ring.
__global__ void __launch_bounds__(160, MID_NB) mid_ws3_kernel(
    const uint8_t* __restrict__ w13, const float* __restrict__ gs13, const uint8_t* __restrict__ w2,
    const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ X, int* __restrict__ meta,
    const int* __restrict__ ids, int M, __nv_bfloat16* __restrict__ inter, float* __restrict__ y,
    const uint8_t* __restrict__ btab) {
  constexpr int WB = MID_WB, WBA = MID_WBA, NSTG = 16;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_pos[MID_SMAX];
  __shared__ int s_exp[32], s_cnt[32], s_off[32], s_c0[32], s_nslot;
  __shared__ float s_gs[64];                 // gs13 * 256 (0..31), gs2 * 256 (32..63)
  __shared__ unsigned s_mlo[32], s_mhi[32];  // tokens 0-31 / 32-47 routed to local expert e
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int Tp = (M + 7) & ~7;
  const uint32_t ring0 = su32(smem);
  int4* hdr = reinterpret_cast<int4*>(smem + MID_RINGB);
  const uint32_t bar0 = su32(smem + MID_RINGB + MID_SMAX * 32);
  int my_e[3];   // this thread's topk ids (M * 8 <= 384 over 160 threads), loaded before the init barrier
#pragma unroll
  for (int k = 0; k < 3; ++k) my_e[k] = (tid + 160 * k < M * 8) ? __ldcg(ids + tid + 160 * k) : -1;
  if (tid < 32) { s_c0[tid] = 0; s_mlo[tid] = 0u; s_mhi[tid] = 0u; }
  const float gsv = tid < 64 ? (tid < 32 ? gs13[tid] : gs2[tid - 32]) : 0.f;   // stored before the LPT barrier
  if (tid == 0) {
    if (ring0 & 1023) __trap();
#pragma unroll
    for (int s = 0; s < MID_SMAX; ++s) { mb_init(bar0 + 8 * s, 1); mb_init(bar0 + 8 * (MID_SMAX + s), 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 3; ++k) {   // per-expert route counts and token masks
    const int e = my_e[k];
    if ((unsigned)e < 32u) {
      atomicAdd(&s_c0[e], 1);
      const int t = (tid + 160 * k) >> 3;
      atomicOr(t < 32 ? &s_mlo[e] : &s_mhi[e], 1u << (t & 31));
    }
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid < 64) s_gs[tid] = gsv * 256.0f;
  if (warp == 0) {   // LPT order of the local experts (count desc, then id)
    const int c = s_c0[lane];
    int rank = 0;   // (lanes with c == 0 never use it; for c > 0, cf >= c implies cf > 0)
#pragma unroll
    for (int f = 0; f < 32; ++f) {
      const int cf = s_c0[f];
      rank += (cf > c || (cf == c && f < lane)) ? 1 : 0;
    }
    const unsigned nzm = __ballot_sync(0xffffffffu, c > 0);
    if (c > 0) { s_exp[rank] = lane; s_cnt[rank] = c; s_off[rank] = lane * Tp; }
    if (lane == 0) s_nslot = __popc(nzm);
  }
  __syncthreads();
  const int nslot = s_nslot;
  // the last LPT slot's GEMM2 work is 32 blocks x 16 one-stage K-parts (the end of the queue); the others' 32 x 4
  const int nfin = min(1, nslot), nco_s = nslot - nfin, nco = nco_s * 32 * 4;
  const int n1 = nslot * 64, n2 = nco + nfin * 32 * 16;
  if (warp == 4) {
    // ------------------------------------------------------------------ producer
    uint64_t pol_first, pol_last, pol_norm;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_last));
    // weight copies: evict_first on a weight's last pass, evict_normal on the earlier passes of a multi-pass expert
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    // the first item (= blockIdx.x) of a GEMM1 start: its stage-0 weight copy now, into ring offset 0 / slot 0
    bool ew = (int)blockIdx.x < n1;
    if (ew && lane == 0) {
      const int slt0 = (int)blockIdx.x >> 6;
      const uint8_t* src0 = w13 + ((size_t)s_exp[slt0] * NSTG * 64 + ((int)blockIdx.x & 63)) * WB;
      mb_expect_tx_only(bar0, WB);
      bulk_g2s(ring0, src0, WB, bar0, s_cnt[slt0] <= MID_NTMAX * 8 ? pol_first : pol_norm);
    }
    int slot = 0, tslot = 0, inflight = 0, head = 0;
    uint32_t tphase = 0;
    // byte-ring allocation (FIFO circular buffer). In-flight stages occupy [os, head) when the oldest one starts
    // below head (os < head), else [os, end) + [0, head) (os >= head, a wrap is pending); the free space is
    // [head, end) + [0, os) or [head, os). The stage goes at head, or at 0 when it fits there and not before the end;
    // otherwise the oldest stage is released (waited for, in order) and the test repeats. Returns the offset.
    auto alloc = [&](int sz) -> int {
      int cand;
      while (true) {
        if (inflight < MID_SMAX) {
          if (inflight == 0) { cand = (head + sz <= MID_RINGB) ? head : 0; break; }
          const int os = s_pos[tslot];
          if (os >= head) {
            if (head + sz <= os) { cand = head; break; }
          } else {
            if (head + sz <= MID_RINGB) { cand = head; break; }
            if (sz <= os) { cand = 0; break; }
          }
        }
        mb_wait(bar0 + 8 * (MID_SMAX + tslot), tphase);
        --inflight;
        if (++tslot == MID_SMAX) { tslot = 0; tphase ^= 1u; }
      }
      if (lane == 0) s_pos[slot] = cand;
      __syncwarp();
      head = cand + sz; ++inflight;
      return cand;
    };
    // alloc's placement rule without blocking: released stages are retired with test_wait; -1 when no room now
    auto try_alloc = [&](int sz) -> int {
      int cand = -1;
      while (true) {
        if (inflight < MID_SMAX) {
          if (inflight == 0) { cand = (head + sz <= MID_RINGB) ? head : 0; break; }
          const int os = s_pos[tslot];
          if (os >= head) {
            if (head + sz <= os) { cand = head; break; }
          } else {
            if (head + sz <= MID_RINGB) { cand = head; break; }
            if (sz <= os) { cand = 0; break; }
          }
        }
        const int rel = __shfl_sync(0xffffffffu, mb_test(bar0 + 8 * (MID_SMAX + tslot), tphase) ? 1 : 0, 0);
        if (!rel) return -1;
        --inflight;
        if (++tslot == MID_SMAX) { tslot = 0; tphase ^= 1u; }
      }
      if (lane == 0) s_pos[slot] = cand;
      __syncwarp();
      head = cand + sz; ++inflight;
      return cand;
    };
    int pre_n = 0;   // stages of the current item already issued before its dependency wait
    bool first = true;
    while (true) {
      int item = 0;   // first item = blockIdx.x, then gridDim.x + the queue counter
      if (lane == 0) item = first ? (int)blockIdx.x : (int)gridDim.x + atomicAdd(meta + META_CTR1, 1);
      item = __shfl_sync(0xffffffffu, item, 0);
      first = false;
      if (item >= n1 + n2) {   // no work left: an end marker for the consumers
        alloc(0);
        const uint32_t fb = bar0 + 8 * slot;
        if (lane == 0) hdr[2 * slot] = make_int4(-1, 0, 0, 0);
        __syncwarp();
        if (lane == 0) mb_arrive(fb);
        break;
      }
      const bool g1 = item < n1;
      const int it = g1 ? item : item - n1;
      const bool fine = !g1 && it >= nco;
      const int i2 = it - nco;
      const int slt = g1 ? (it >> 6) : (fine ? nco_s + (i2 >> 9) : (it >> 7));
      const int rb = g1 ? (it & 63) : (fine ? ((i2 >> 4) & 31) : ((it >> 2) & 31));
      const int part = g1 ? 0 : (fine ? (i2 & 15) : (it & 3));
      const int e = s_exp[slt], cnt = s_cnt[slt];
      const int off = s_off[slt];
      uint4 bv = make_uint4(0u, 0u, 0u, 0u);   // S5: the item's 16 stage bases (lane 0)
      if (MID_S5 && lane == 0) bv = __ldg(reinterpret_cast<const uint4*>(btab + ((size_t)((g1 ? 0 : 32) + e) * 64 + rb) * 16));
      const float scl = s_gs[g1 ? e : 32 + e];
      // weights stage-major per expert: stage kss of block rb at ((e * NSTG + kss) * nrb + rb) * WB
      const int nrb = g1 ? 64 : 32;
      const uint8_t* wsrc = (g1 ? w13 : w2) + ((size_t)e * NSTG * nrb + rb) * WB;
      const size_t wstride = (size_t)nrb * WB;   // bytes from stage kss to stage kss + 1 of the same block
      if (!g1) {
        // a GEMM2 item reads its expert's inter rows: if the expert's GEMM1 is still running, allocate up to 3
        // stages of the item's first pass without blocking and issue their WEIGHT copies now; their inter rows follow
        // after the dependency wait (lane 0's acquire, warp-uniform)
        const int d0 = ld_acquire(meta + META_DONE + slt);   // this lane's acquire
        const int g2nr = __shfl_sync(0xffffffffu, d0 < 64 ? 1 : 0, 0);
        if (g2nr) {
          const int ntok0 = min(MID_NTMAX * 8, cnt), ntd0 = (ntok0 + 7) >> 3;
          const int szc0 = (WBA + ntd0 * 8 * MID_AROW + 127) & ~127;
          const int nst0 = fine ? 1 : 4, ks00 = part * nst0;
          const uint64_t pol0 = (ntok0 >= cnt) ? pol_first : pol_norm;
          int wpos[3], wslot[3];
          const int nwmax = min(min(3, nst0), MID_RINGB / szc0);
          int nw = 0;
#pragma unroll
          for (int j = 0; j < 3; ++j) {
            if (j >= nwmax) break;
            const int pos = try_alloc(szc0);   // never waits: a pre-issued stage must not wait for another one
            if (pos < 0) break;
            nw = j + 1;
            const uint32_t sb = ring0 + pos, fb = bar0 + 8 * slot;
            if (lane == 0) {
              hdr[2 * slot] = make_int4(item, 0, ntok0, MID_S5 ? s5_k(bv, ks00 + j) : j);
              hdr[2 * slot + 1] = make_int4(pos, off, cnt, __float_as_int(scl));
              mb_expect_tx_only(fb, WB + ntok0 * 512);   // its arrival follows the dependency acquire
              bulk_g2s(sb, wsrc + (size_t)(ks00 + j) * wstride, WB, fb, pol0);
            }
            wpos[j] = pos; wslot[j] = slot;
            __syncwarp();
            if (++slot == MID_SMAX) slot = 0;
          }
          while (ld_acquire(meta + META_DONE + slt) < 64) __nanosleep(128);
          asm volatile("fence.proxy.async.global;" ::: "memory");   // inter (generic stores) is read by bulk copies
          if (lane < ntok0) {
            const char* asrc = reinterpret_cast<const char*>(inter + (size_t)(off + lane) * HID);
#pragma unroll
            for (int j = 0; j < 3; ++j)
              if (j < nw) bulk_g2s(ring0 + wpos[j] + WBA + lane * MID_AROW, asrc + (size_t)(ks00 + j) * 512, 512, bar0 + 8 * wslot[j], pol_last);
          }
          if (lane == 0) {   // release: the consumers' wait on each pre-issued stage now orders after the acquire
#pragma unroll
            for (int j = 0; j < 3; ++j)
              if (j < nw) mb_arrive(bar0 + 8 * wslot[j]);
          }
          __syncwarp();
          pre_n = nw;
        } else {
          if (d0 < 64)   // only a lane whose first acquire raced the last publish polls again
            while (ld_acquire(meta + META_DONE + slt) < 64) __nanosleep(128);
          asm volatile("fence.proxy.async.global;" ::: "memory");   // inter (generic stores) is read by bulk copies
          __syncwarp();
        }
      }
      const int pstep = MID_NTMAX * 8;   // passes of up to 32 tokens
      for (int p0 = 0; p0 < cnt; p0 += pstep) {
        const int ntok = min(pstep, cnt - p0);
        const uint64_t pol = (p0 + ntok >= cnt) ? pol_first : pol_norm;   // a weight's last pass: evict_first
        const int ntd = (ntok + 7) >> 3;
        // lane r < ntok copies activation row r of every stage: GEMM1 the token of the expert's rank p0 + r (the
        // (p0 + r)-th set bit of its token mask) from hidden_states, GEMM2 pair row off + p0 + r of inter
        const char* asrc = nullptr;
        if (lane < ntok) {
          int tk = p0 + lane;
          if (g1) {
            const unsigned mlo = s_mlo[e], nlo = __popc(mlo);
            tk = tk < (int)nlo ? nth_bit(mlo, tk) : 32 + nth_bit(s_mhi[e], tk - (int)nlo);
          }
          asrc = g1 ? reinterpret_cast<const char*>(X + (size_t)tk * HID)
                    : reinterpret_cast<const char*>(inter + (size_t)(off + tk) * HID);
        }
        const int szc = (WBA + ntd * 8 * MID_AROW + 127) & ~127;
        const int nst = g1 ? NSTG : (fine ? 1 : 4), ks0 = part * nst;
        const int ks_begin = pre_n;
        pre_n = 0;
#pragma unroll 1
        for (int ks = ks_begin; ks < nst; ++ks) {
          const int kss = ks0 + ks;
          const int pos = alloc(szc);
          const uint32_t sb = ring0 + pos;
          const uint32_t fb = bar0 + 8 * slot;
          if (lane == 0) {   // bytes first, copies, then the header and the arrival (release) that publishes it
            if (ew) {   // the first stage's weight copy is in flight already (EWC)
              mb_expect_tx_only(fb, ntok * 512);
            } else {
              mb_expect_tx_only(fb, WB + ntok * 512);
              bulk_g2s(sb, wsrc + (size_t)kss * wstride, WB, fb, pol);
            }
          }
          ew = false;
          __syncwarp();
          if (lane < ntok) bulk_g2s(sb + WBA + lane * MID_AROW, asrc + (size_t)kss * 512, 512, fb, pol_last);
          if (lane == 0) {
            hdr[2 * slot] = make_int4(item, p0, ntok, MID_S5 ? s5_k(bv, kss) : ks);
            hdr[2 * slot + 1] = make_int4(pos, off, cnt, __float_as_int(scl));
            mb_arrive(fb);
          }
          __syncwarp();
          if (++slot == MID_SMAX) slot = 0;
        }
      }
    }
    return;
  }
  // -------------------------------------------------------------------- consumers (warps 0-3)
  int slot = 0;
  uint32_t phase = 0;
  while (true) {
    mb_wait(bar0 + 8 * slot, phase);
    const int4 h = hdr[2 * slot];
    if (h.x < 0) break;
    const int item = h.x, p0 = h.y, ntok = h.z;
    const bool g1 = item < n1;
    const int it = g1 ? item : item - n1;
    const bool fine = !g1 && it >= nco;
    const int i2 = it - nco;
    const int slt = g1 ? (it >> 6) : (fine ? nco_s + (i2 >> 9) : (it >> 7));
    const int rb = g1 ? (it & 63) : (fine ? ((i2 >> 4) & 31) : ((it >> 2) & 31));
    const int4 h2 = hdr[2 * slot + 1];
    const int off = h2.y, cnt = h2.z;
    const float scl = __int_as_float(h2.w);
    const int tile0 = rb * 8 + warp * 2;
    const int nt = (ntok + 7) >> 3;
    mid_pass_nt(g1, nt, ring0, bar0, hdr, slot, phase, warp, lane, ntok, off, p0, tile0, scl,
                g1 ? (void*)inter : (void*)y, g1 ? NSTG : (fine ? 1 : 4));
    if (g1) {
      // zero this pass's y rows in this warp's 16 columns: the expert's GEMM2 red.adds follow its GEMM1 publish
      float* yz = y + (size_t)(off + p0) * HID + rb * 64 + warp * 16;
      for (int i = lane; i < ntok * 4; i += 32)
        *reinterpret_cast<float4*>(yz + (size_t)(i >> 2) * HID + (i & 3) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (p0 + ntok >= cnt) {   // the item's last pass: publish it (every consumer's stores before one release)
        asm volatile("bar.sync 1, 128;" ::: "memory");
        if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(meta + META_DONE + slt) : "memory");
      }
    }
  }
}

// mid_combine3_kernel: grid M, 512 threads, 8 columns per thread. Before griddepcontrol.wait (call inputs and weights
// only): (1 + post_norm_w) of its columns in FP32, the token's routing weights and its local pair rows recomputed
// from topk_ids (pp = e * ceil8(M) + number of earlier tokens routed to e, the ws kernel's rule). After the wait: one
// round of y loads (all pairs in registers), per-pair sums of squares of y * (1 + w) (block reduction), the weighted
// sum -> BF16; CTA 0 resets the ws kernel's queue and GEMM1 counters for the next call; every CTA applies
// applypriority.global.L2::evict_normal to the lines of its token's hidden_states row and pair rows of inter.
__global__ void __launch_bounds__(512) mid_combine3_kernel(const float* __restrict__ y, const int* __restrict__ ids, int M,
                                                         const float* __restrict__ topk_w,
                                                         const __nv_bfloat16* __restrict__ pnw,
                                                         __nv_bfloat16* __restrict__ out, int* __restrict__ meta,
                                                         const __nv_bfloat16* __restrict__ X,
                                                         const __nv_bfloat16* __restrict__ inter) {
  __shared__ int s_id[8], s_rk[8];
  __shared__ float s_ss[8][16];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int Tp = (M + 7) & ~7;
  if (tid < 8) { s_id[tid] = __ldcg(ids + m * 8 + tid); s_rk[tid] = 0; }
  float w1[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(pnw + tid * 8);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) { w1[2 * q] = 1.f + __low2float(b2[q]); w1[2 * q + 1] = 1.f + __high2float(b2[q]); }
  }
  __syncthreads();
  for (int i = tid; i < m * 8; i += 512) {
    const int e = __ldcg(ids + i);
    if ((unsigned)e < 32u) {
#pragma unroll
      for (int k = 0; k < 8; ++k) if (e == s_id[k]) atomicAdd(&s_rk[k], 1);
    }
  }
  __syncthreads();
  int pp[8];
  float tw[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = s_id[k];
    pp[k] = ((unsigned)e < 32u) ? e * Tp + s_rk[k] : -1;
    tw[k] = __ldcg(topk_w + m * 8 + k);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (m == 0 && tid < 32) {   // the ws kernel has completed: its counters start the next call at zero
    meta[META_DONE + tid] = 0;
    if (tid == 0) meta[META_CTR1] = 0;
  }
  {   // ws3 read this token's hidden_states row and its pair rows of inter with evict_last (re-read by every weight
      // block); now that ws3 has completed, put those 128-B lines back to normal priority
    const int k = tid >> 6, ln = tid & 63;
    const int ek = s_id[k];
    if ((unsigned)ek < 32u)
      asm volatile("applypriority.global.L2::evict_normal [%0], 128;"
                   :: "l"(inter + (size_t)(ek * Tp + s_rk[k]) * HID + ln * 64) : "memory");
    if (tid < 64)
      asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(X + (size_t)m * HID + tid * 64) : "memory");
  }
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c) v[k][c] = 0.f;
    if (pp[k] >= 0) {
      const float* yr = y + (size_t)pp[k] * HID + tid * 8;
      const float4 a = __ldcg(reinterpret_cast<const float4*>(yr));
      const float4 b = __ldcg(reinterpret_cast<const float4*>(yr + 4));
      v[k][0] = a.x * w1[0]; v[k][1] = a.y * w1[1]; v[k][2] = a.z * w1[2]; v[k][3] = a.w * w1[3];
      v[k][4] = b.x * w1[4]; v[k][5] = b.y * w1[5]; v[k][6] = b.z * w1[6]; v[k][7] = b.w * w1[7];
#pragma unroll
      for (int c = 0; c < 8; ++c) ss[k] += v[k][c] * v[k][c];
    }
  }
  {   // transposing butterfly: lane l ends with pair (l >> 2)'s warp sum (lanes 4p..4p+3 hold the same value)
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    float a4[4], a2[2], a1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {   // keep pairs (h16 ? 4..7 : 0..3), send the other half
      const float send = h16 ? ss[i] : ss[i + 4], keep = h16 ? ss[i + 4] : ss[i];
      a4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float send = h8 ? a4[i] : a4[i + 2], keep = h8 ? a4[i + 2] : a4[i];
      a2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    {
      const float send = h4 ? a2[0] : a2[1], keep = h4 ? a2[1] : a2[0];
      a1 = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    // lane l holds pair ((l >> 4) & 1) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1) = l >> 2
    if ((lane & 3) == 0) s_ss[lane >> 2][warp] = a1;
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {   // one 1 / rms per pair
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_ss[lane][w];
    s_ss[lane][0] = rsqrtf(tot * (1.f / HID) + 1e-8f);
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) acc[c] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pp[k] < 0) continue;
    const float r = s_ss[k][0] * tw[k];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] += v[k][c] * r;
  }
  uint4 o4;
  {
    __nv_bfloat162 q0 = __floats2bfloat162_rn(acc[0], acc[1]), q1 = __floats2bfloat162_rn(acc[2], acc[3]);
    __nv_bfloat162 q2 = __floats2bfloat162_rn(acc[4], acc[5]), q3 = __floats2bfloat162_rn(acc[6], acc[7]);
    o4.x = *reinterpret_cast<uint32_t*>(&q0); o4.y = *reinterpret_cast<uint32_t*>(&q1);
    o4.z = *reinterpret_cast<uint32_t*>(&q2); o4.w = *reinterpret_cast<uint32_t*>(&q3);
  }
  *reinterpret_cast<uint4*>(out + (size_t)m * HID + tid * 8) = o4;
}

static int num_sms() {
  static int n = 0;
  if (n == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}
static int ws3_smem() { return MID_RINGB + MID_SMAX * 32 + MID_SMAX * 16 + 64; }
static int ws3_prep() {   // sets the dynamic smem attribute once; returns CTAs per SM (at most MID_NB)
  static int nb = -1;
  if (nb < 0) {
    cudaFuncSetAttribute(mid_ws3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws3_smem());
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mid_ws3_kernel, 160, ws3_smem());
    TORCH_CHECK(n >= 1, "mid_ws3_kernel does not fit on an SM");
    nb = n > MID_NB ? MID_NB : n;
  }
  return nb;
}

}  // namespace moe_mid

// One call: ws3 (plain launch, the call's first kernel) -> combine3 (PDL).
void mid_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor meta, torch::Tensor inter,
                 torch::Tensor y, torch::Tensor out, torch::Tensor btab) {
  using namespace moe_mid;
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= MID_MMAX, "mid_forward: M out of range");
  TORCH_CHECK(ids.size(0) == M && ids.size(1) == 8 && tw.size(0) == M, "mid_forward: bad routing shapes");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int nb = ws3_prep();
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(num_sms() * nb); lc.blockDim = dim3(160); lc.dynamicSmemBytes = ws3_smem(); lc.stream = st;
  lc.attrs = nullptr; lc.numAttrs = 0;
  cudaLaunchKernelEx(&lc, mid_ws3_kernel, reinterpret_cast<const uint8_t*>(w13.data_ptr()), gs13.data_ptr<float>(),
                     reinterpret_cast<const uint8_t*>(w2.data_ptr()), gs2.data_ptr<float>(),
                     reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), meta.data_ptr<int>(), ids.data_ptr<int>(),
                     M, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), y.data_ptr<float>(),
                     reinterpret_cast<const uint8_t*>(btab.data_ptr()));
  cudaLaunchConfig_t lc2 = {};
  lc2.gridDim = dim3(M); lc2.blockDim = dim3(512); lc2.dynamicSmemBytes = 0; lc2.stream = st;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  lc2.attrs = la; lc2.numAttrs = 1;
  cudaLaunchKernelEx(&lc2, mid_combine3_kernel, (const float*)y.data_ptr<float>(), (const int*)ids.data_ptr<int>(), M,
                     (const float*)tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), meta.data_ptr<int>(),
                     reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr()));
}
"""

_MID_DECL = r"""
void mid_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor gs13,
                 torch::Tensor w2, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor meta, torch::Tensor inter,
                 torch::Tensor y, torch::Tensor out, torch::Tensor btab);
"""
_MID_EXT_NAME = "muse_moe_midk4_"
_MID_FLAGS = ["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "--use_fast_math", "-std=c++20"]
_MID_MMAX = 48                      # buffers sized for M <= 48 (R2 = 32 * ceil8(M) pair rows)
_MID_R2MAX = 32 * _MID_MMAX


def _mid_l1_words(w):
    """Code words (int32, _pack_expert's layout) -> layout L1: a lossless re-placement of the 8 E2M1 codes of each
    word (pair 0 at bits 6-8 / 22-24 + signs 15 / 31, pairs 1-3 placed so that shifts by 6 / 3 / -5 extract them).
    Asserts that L1's four extracted bf16x2 bit patterns equal the original layout's for every word, so every
    dequantized BF16 weight is unchanged."""
    M = 0x81C081C0
    q = w.to(torch.int64) & 0xFFFFFFFF
    r0 = q & M
    r1 = (q << 3) & M
    r2 = (q << 6) & M
    r3 = ((q >> 4) & 0x00C000C0) | ((q >> 5) & 0x01000100) | ((q << 1) & 0x80008000)
    n = (r0 | (r1 >> 6) | ((r2 & 0x01C001C0) >> 3) | ((r2 & 0x80008000) >> 5) | ((r3 & 0x01C001C0) << 5)
         | ((r3 & 0x80008000) >> 1))
    assert torch.equal(n & M, r0)
    assert torch.equal((n << 6) & M, r1)
    assert torch.equal(((n << 3) & 0x01C001C0) | ((n << 5) & 0x80008000), r2)
    assert torch.equal(((n >> 5) & 0x01C001C0) | ((n << 1) & 0x80008000), r3)
    return ((n + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _mid_dq10_words(n):
    """L1-layout code words (int32) -> the dequant10 layout: pair 0 stays at bits 6-8 / 22-24 + signs 15 / 31;
    pair 1 -> 3-5 / 19-21 + 12 / 28; pair 2 -> magnitudes 0-2 / 16-18, signs 14 / 30; pair 3 -> magnitudes 9-11 /
    25-27, signs 13 / 29. A lossless permutation of the 32 bits of every word; asserts that dequant10's four extracted
    bf16x2 patterns equal L1's for every word (so every dequantized BF16 weight is unchanged)."""
    M = 0x81C081C0
    q = n.to(torch.int64) & 0xFFFFFFFF
    r0 = q & M
    r1 = (q << 6) & M
    r2 = ((q << 3) & 0x01C001C0) | ((q << 5) & 0x80008000)
    r3 = ((q >> 5) & 0x01C001C0) | ((q << 1) & 0x80008000)
    m = r0 | (r1 >> 3) | ((r2 & 0x01C001C0) >> 6) | ((r2 & 0x80008000) >> 1) | ((r3 & 0x01C001C0) << 3) | ((r3 & 0x80008000) >> 2)
    assert torch.equal(m & M, r0)
    assert torch.equal((m << 3) & M, r1)
    assert torch.equal((((m & 0x40074007) * 66) & 0xFFFFFFFF) & M, r2)
    assert torch.equal(((m >> 3) & 0x01C001C0) | ((m << 2) & 0x80008000), r3)
    return ((m + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _mid_dq8_words(m):
    """dq10-layout code words (int32) -> the dq8 layout read by dequant10's 8-op form: pair 0 stays at bits 6-8 /
    22-24 + signs 15 / 31; pair 1 rotated left by 3, pair 2 rotated left by 6; pair 3's bf16 bits {6, 7, 8, 15} /
    {22, 23, 24, 31} at bits {3, 4, 0, 1} / {19, 20, 16, 17} (one multiply by 2^3 + 2^8 + 2^14 moves them back). A
    lossless permutation of the 32 bits of every word; asserts that the four extracted bf16x2 patterns equal dq10's for
    every word (so every dequantized BF16 weight is unchanged)."""
    M, F = 0x81C081C0, 0xFFFFFFFF
    q = m.to(torch.int64) & F
    r0 = q & M
    r1 = (q << 3) & M
    r2 = (((q & 0x40074007) * 66) & F) & M
    r3 = ((q >> 3) & 0x01C001C0) | ((q << 2) & 0x80008000)

    def rotl(x, k):
        return ((x << k) | (x >> (32 - k))) & F

    def rotr(x, k):
        return ((x >> k) | (x << (32 - k))) & F
    w = r0 | rotl(r1, 3) | rotl(r2, 6)
    for t, s in ((6, 3), (7, 4), (8, 0), (15, 1), (22, 19), (23, 20), (24, 16), (31, 17)):
        w = w | (((r3 >> t) & 1) << s)
    assert torch.equal(w & M, r0)
    assert torch.equal(rotr(w, 3) & M, r1)
    assert torch.equal(rotr(w, 6) & M, r2)
    assert torch.equal((((w & 0x001B001B) * 16648) & F) & M, r3)
    return ((w + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _mid_block(q, s, nrb):
    """8-bit-scale stages of one expert: _pack_expert's words (codes [nrb*8 tiles*64*32*4], scales [nrb*4*64*32]
    int32) -> [nrb, 64, 1152] int32: per (128-row block, 64-K chunk) 8 tiles x 512 B of dq8 code words, then 4
    tile pairs x 128 B of E4M3 scale bytes."""
    qq = q.view(nrb, 8, 64, 128).permute(0, 2, 1, 3).reshape(nrb, 64, 1024)
    ss = s.view(nrb, 4, 64, 32).permute(0, 2, 1, 3).reshape(nrb, 64, 128)
    return torch.cat([_mid_dq8_words(_mid_dq10_words(_mid_l1_words(qq))), ss], dim=-1).contiguous()


def _mid_s6_stages(qq, ss, nrb):
    """6-bit-scale stages of one expert: code words [nrb, 64, 1024] (dq8 layout) + 8-bit scale words [nrb, 64,
    128] -> [nrb, 16, 4480] int32 (4 chunks x 1024 code words, then 3 x 128 words of 6-bit scale codes: see ws3_pass),
    or None when a scale byte is outside [0x40, 0x7F] or any decoded multiplier differs. Checks, for every stage,
    warp, lane and pair, that the kernel's decoded bf16x2 multiplier equals the 8-bit path's
    (b_g | b_g8 << 16) * 16 + 0x77007700 exactly."""
    M32 = (1 << 32) - 1
    b = ss.contiguous().view(torch.uint8).view(nrb, 16, 4, 128, 4).to(torch.int64)    # [rb, st, c, wl, k]
    if int(b.min()) < 0x40 or int(b.max()) > 0x7F:
        return None
    p = b.permute(0, 1, 3, 2, 4).reshape(nrb, 16, 128, 8, 2) - 0x40                # [rb, st, wl, q = 2c + mt, h]
    lo, hi = p[..., 0], p[..., 1]
    w0 = (lo[..., 0] | (lo[..., 1] << 6) | ((lo[..., 6] & 0xF) << 12) |
          (hi[..., 0] << 16) | (hi[..., 1] << 22) | ((hi[..., 6] & 0xF) << 28))
    w1 = (lo[..., 2] | (lo[..., 3] << 6) | ((lo[..., 6] >> 4) << 12) | ((lo[..., 7] & 3) << 14) |
          (hi[..., 2] << 16) | (hi[..., 3] << 22) | ((hi[..., 6] >> 4) << 28) | ((hi[..., 7] & 3) << 30))
    w2 = (lo[..., 4] | (lo[..., 5] << 6) | ((lo[..., 7] >> 2) << 12) |
          (hi[..., 4] << 16) | (hi[..., 5] << 22) | ((hi[..., 7] >> 2) << 28))
    # the kernel's decode: chunk pair (c2 = 0, 2) uses (w0, w1) / (w2, z), z = the spare bits 12-15 re-assembled
    z = ((w0 >> 12) & 0x000F000F) | ((w1 >> 8) & 0x00F000F0) | ((w2 >> 4) & 0x0F000F00)
    dec = torch.stack([(v & 0x003F003F) << 4 if mt == 0 else (v & 0x0FC00FC0) >> 2
                       for v in (w0, w1, w2, z) for mt in (0, 1)], dim=-1)
    dec = (dec + 0x7B007B00) & M32                                                    # [rb, st, wl, q]
    old = ((b[..., 0::2] | (b[..., 1::2] << 16)) * 16 + 0x77007700) & M32             # [rb, st, c, wl, mt]
    old = old.permute(0, 1, 3, 2, 4).reshape(nrb, 16, 128, 8)
    if not torch.equal(dec, old):
        return None
    sw = torch.stack([w0, w1, w2], dim=2)                                             # [rb, st, i, wl]
    sw = torch.where(sw >= (1 << 31), sw - (1 << 32), sw).to(torch.int32).reshape(nrb, 16, 384)
    return torch.cat([qq.reshape(nrb, 16, 4096), sw], dim=-1).contiguous()


def _mid_s5_stages(qq, ss, nrb):
    """5-bit-scale stages of one expert: code words [nrb, 64, 1024] (dq8 layout) + 8-bit scale words [nrb, 64,
    128] -> ([nrb, 16, 4416] int32: 4 chunks x 1024 code words, A [128], B [128], H [64 words = 128 u16]; [nrb, 16]
    stage bases), or None when a stage's scale bytes span more than 32 codes or any decoded multiplier differs.
    Checks, for every stage, lane, chunk and m-tile, that the kernel's decoded bf16x2 multiplier (code << 4) + K, K =
    (base * 16 + 0x7700) * 0x10001, equals the 8-bit path's (b_g | b_g8 << 16) * 16 + 0x77007700 exactly."""
    M32 = (1 << 32) - 1
    b = ss.contiguous().view(torch.uint8).view(nrb, 16, 4, 128, 4).to(torch.int64)    # [rb, st, c, wl, k = 2 mt + h]
    base = b.amin(dim=(2, 3, 4))                                                       # [rb, st]
    if int((b.amax(dim=(2, 3, 4)) - base).max()) > 31:
        return None
    p = b.permute(0, 1, 3, 2, 4).reshape(nrb, 16, 128, 8, 2) - base[:, :, None, None, None]   # [rb, st, wl, q, h]
    lo, hi = p[..., 0], p[..., 1]
    h7 = hi[..., 7]
    A = (lo[..., 0] | (lo[..., 1] << 5) | (lo[..., 4] << 10) | (((h7 >> 1) & 1) << 15) |
         (hi[..., 0] << 16) | (hi[..., 1] << 21) | (hi[..., 4] << 26) | (((h7 >> 2) & 1) << 31))
    B = (lo[..., 2] | (lo[..., 3] << 5) | (lo[..., 5] << 10) | (((h7 >> 3) & 1) << 15) |
         (hi[..., 2] << 16) | (hi[..., 3] << 21) | (hi[..., 5] << 26) | (((h7 >> 4) & 1) << 31))
    H = lo[..., 6] | (lo[..., 7] << 5) | (hi[..., 6] << 10) | ((h7 & 1) << 15)
    K = ((base * 16 + 0x7700) * 0x10001) & M32                                        # [rb, st]
    sp = (((((A >> 15) & 1) | (((A >> 31) & 1) << 8) | (((B >> 15) & 1) << 16) | (((B >> 31) & 1) << 24))
           * 0x408102) & M32)
    W2 = ((A >> 10) & 0x001F001F) | ((B >> 5) & 0x03E003E0)
    W3 = (H & 0x3FF) | ((H << 6) & 0x3F0000) | (sp & 0x03C00000)
    Kb = K[:, :, None]
    dec = torch.stack([((v & 0x001F001F) << 4) + Kb if mt == 0 else ((v & 0x03E003E0) >> 1) + Kb
                       for v in (A, B, W2, W3) for mt in (0, 1)], dim=-1) & M32          # [rb, st, wl, q]
    old = ((b[..., 0::2] | (b[..., 1::2] << 16)) * 16 + 0x77007700) & M32             # [rb, st, c, wl, mt]
    old = old.permute(0, 1, 3, 2, 4).reshape(nrb, 16, 128, 8)
    if not torch.equal(dec, old):
        return None
    Hw = H[..., 0::2] | (H[..., 1::2] << 16)                                           # [rb, st, 64]
    sw = torch.cat([A, B, Hw], dim=-1)                                                 # [rb, st, 320]
    sw = torch.where(sw >= (1 << 31), sw - (1 << 32), sw).to(torch.int32)
    return torch.cat([qq.reshape(nrb, 16, 4096), sw], dim=-1).contiguous(), base.to(torch.uint8)


_MID_S5_MMAX = 24   # calls with M <= this use the 5-bit-scale build (when it applies), larger M the 6-/8-bit one


def _mid_prepare(weights):
    """Repack experts 0-31 (read-only on the given weights) twice: with 5-bit scale codes + per-(block, stage) bases
    when every stage fits and decodes exactly (for M <= _MID_S5_MMAX), and with 6-bit scale codes when every local
    scale byte fits and decodes exactly, else 8-bit scales (for the other M); build the matching extensions."""
    t0 = time.perf_counter()
    w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
    dev = w13.device
    sl = slice(0, 32)
    sfmin = min(int(w13_sf[sl].view(torch.uint8).min()), int(w2_sf[sl].view(torch.uint8).min()))
    sfmax = max(int(w13_sf[sl].view(torch.uint8).max()), int(w2_sf[sl].view(torch.uint8).max()))
    # the in-kernel E4M3 -> bf16 scale conversion is exact for positive normal block scales (bytes 0x08-0x7E)
    if not (sfmin >= 8 and sfmax <= 0x7E):
        raise _SectionNotApplicable(f"block scale bytes {sfmin:#x}..{sfmax:#x} outside [0x08, 0x7E]")
    s5 = True
    wb13 = torch.empty((32, 16, 64, 4416), dtype=torch.int32, device=dev)   # [expert][stage][block][...]
    wb2 = torch.empty((32, 16, 32, 4416), dtype=torch.int32, device=dev)
    btab = torch.zeros((2, 32, 64, 16), dtype=torch.uint8, device=dev)     # [w13 / w2][expert][block][stage] bases
    for e in range(32):
        for wq, sf, gated, nrb, dst, wi in ((w13, w13_sf, True, 64, wb13, 0), (w2, w2_sf, False, 32, wb2, 1)):
            q, s = _pack_expert(wq[e], sf[e], gated)
            qq = q.view(nrb, 8, 64, 128).permute(0, 2, 1, 3).reshape(nrb, 64, 1024)
            ss = s.view(nrb, 4, 64, 32).permute(0, 2, 1, 3).reshape(nrb, 64, 128)
            t = _mid_s5_stages(_mid_dq8_words(_mid_dq10_words(_mid_l1_words(qq))), ss, nrb)
            if t is None:
                s5 = False
                break
            dst[e].copy_(t[0].permute(1, 0, 2))
            btab[wi, e, :nrb].copy_(t[1])
        if not s5:
            break
    wb13_5, wb2_5 = (wb13, wb2) if s5 else (None, None)
    if not s5:
        btab = None
    s6 = sfmin >= 0x40 and sfmax <= 0x7F
    if s6:
        wb13 = torch.empty((32, 16, 64, 4480), dtype=torch.int32, device=dev)   # [expert][stage][block][...]
        wb2 = torch.empty((32, 16, 32, 4480), dtype=torch.int32, device=dev)
        for e in range(32):
            for wq, sf, gated, nrb, dst in ((w13, w13_sf, True, 64, wb13), (w2, w2_sf, False, 32, wb2)):
                q, s = _pack_expert(wq[e], sf[e], gated)
                qq = q.view(nrb, 8, 64, 128).permute(0, 2, 1, 3).reshape(nrb, 64, 1024)
                ss = s.view(nrb, 4, 64, 32).permute(0, 2, 1, 3).reshape(nrb, 64, 128)
                t = _mid_s6_stages(_mid_dq8_words(_mid_dq10_words(_mid_l1_words(qq))), ss, nrb)
                if t is None:
                    s6 = False
                    break
                dst[e].copy_(t.permute(1, 0, 2))
            if not s6:
                break
    if not s6:
        wb13 = torch.empty((32, 16, 64, 4608), dtype=torch.int32, device=dev)   # [expert][stage][block][...]
        wb2 = torch.empty((32, 16, 32, 4608), dtype=torch.int32, device=dev)
        for e in range(32):
            q, s = _pack_expert(w13[e], w13_sf[e], True)
            wb13[e].copy_(_mid_block(q, s, 64).view(64, 16, 4608).permute(1, 0, 2))
            q, s = _pack_expert(w2[e], w2_sf[e], False)
            wb2[e].copy_(_mid_block(q, s, 32).view(32, 16, 4608).permute(1, 0, 2))
    t1 = time.perf_counter()
    mod = load_inline(name=_MID_EXT_NAME + ("s6" if s6 else "s8"), cpp_sources=_MID_DECL, cuda_sources=_MID_CU,
                      functions=["mid_forward"],
                      extra_cuda_cflags=_MID_FLAGS + ["-DMID_S6=%d" % int(s6), "-DMID_S5=0"], verbose=False)
    mod5 = None
    if s5:
        mod5 = load_inline(name=_MID_EXT_NAME + "s5", cpp_sources=_MID_DECL, cuda_sources=_MID_CU,
                           functions=["mid_forward"],
                           extra_cuda_cflags=_MID_FLAGS + ["-DMID_S6=0", "-DMID_S5=1"], verbose=False)
    st = {
        "mod": mod, "wb13": wb13, "wb2": wb2,
        "mod5": mod5, "wb13_5": wb13_5, "wb2_5": wb2_5,
        "btab": btab if btab is not None else torch.zeros(16, dtype=torch.uint8, device=dev),   # read by mod5 only
        "gs13": weights["w13_gs"][sl].float().clone().contiguous(),
        "gs2": weights["w2_gs"][sl].float().clone().contiguous(),
        "pnw": weights["post_norm_w"].to(torch.bfloat16).clone().contiguous(),
        "meta": torch.zeros(256, dtype=torch.int32, device=dev),   # queue / GEMM1 counters: zero before every call
        "inter": torch.zeros(_MID_R2MAX * 4096, dtype=torch.bfloat16, device=dev),
        "y": torch.zeros(_MID_R2MAX * 4096, dtype=torch.float32, device=dev),
    }
    torch.cuda.synchronize()
    print(f"[moe mid] repack {t1 - t0:.1f} s (scale codes: {'6-bit' if s6 else '8-bit'}; 5-bit for M <= "
          f"{_MID_S5_MMAX}: {s5}), build {time.perf_counter() - t1:.1f} s", flush=True)
    return st


def _mid_kernel_fn(data, st):
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    if M <= _MID_S5_MMAX and st["mod5"] is not None:   # branch on the shape only
        st["mod5"].mid_forward(x, ids, tw, st["wb13_5"], st["gs13"], st["wb2_5"], st["gs2"], st["pnw"], st["meta"],
                               st["inter"], st["y"], out, st["btab"])
    else:
        st["mod"].mid_forward(x, ids, tw, st["wb13"], st["gs13"], st["wb2"], st["gs2"], st["pnw"], st["meta"],
                              st["inter"], st["y"], out, st["btab"])
    return out


_register_section("mid", 9, 48, _mid_prepare, _mid_kernel_fn)
# ==== section mid end ====

# run copy 13 of 19
