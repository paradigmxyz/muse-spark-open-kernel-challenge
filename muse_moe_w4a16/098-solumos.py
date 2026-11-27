# okc: problem=muse_moe_w4a16
"""Experiment: exact paired FP4 conversion for one-token expert GEMVs.

Derived from the official SGLang baseline at commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f. Marlin W4A16 GEMMs,
FP32 reductions, NVFP4 weight preparation and EP masking are retained.
Uses the baseline expert alignment. Dispatch depends only on token count.
"""

from typing import TypedDict

import types
import functools
import hashlib
from pathlib import Path
import tempfile

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    _post_expert_norm_weighted_sum_kernel,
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


_NATIVE_SOURCE = '\n#include "gemm/marlin_moe/moe_wna16_marlin.cuh"\nnamespace sglang {\nvoid openk_marlin(tvm::ffi::TensorView a, tvm::ffi::TensorView c,\n                  tvm::ffi::TensorView b, tvm::ffi::TensorView scales,\n                  tvm::ffi::TensorView global_scale, tvm::ffi::TensorView workspace,\n                  tvm::ffi::TensorView sorted_ids, tvm::ffi::TensorView expert_ids,\n                  tvm::ffi::TensorView padded, tvm::ffi::TensorView topk_weights,\n                  tvm::ffi::TensorView temporary, int64_t block_m, int64_t top_k,\n                  int64_t m, int64_t n, int64_t k, int64_t waves) {\n    namespace mm = device::marlin_moe;\n    int dev = a.device().device_id, sms = 0, maximum_shared = 0;\n    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));\n    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&maximum_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));\n    auto stream = host::LaunchKernel::resolve_device(a.device());\n    int shared = maximum_shared / waves - mm::kSharedMemoryLaunchReserve;\n    int threads = 128, thread_m = (block_m + 15) / 16;\n    host::RuntimeCheck(mm::is_valid_config(mm::thread_config_t{64, 128, threads},\n        block_m == 8, thread_m, m, n, k, 4, 16, false, true, false, false, shared));\n    auto kernel = block_m == 8\n        ? mm::Marlin<nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(), 128, 1, 8, 4, true, 8, 1, false, true, false>\n        : mm::Marlin<nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(), 128, 1, 8, 4, false, 8, 1, false, true, false>;\n    host::RuntimeCheck(kernel != mm::MarlinDefault);\n    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));\n    kernel<<<sms * waves, threads, shared, stream>>>(\n        (const int4*)a.data_ptr(), (const int4*)b.data_ptr(), (int4*)c.data_ptr(),\n        (int4*)temporary.data_ptr(), nullptr, (const int4*)scales.data_ptr(),\n        (const uint16_t*)global_scale.data_ptr(), nullptr, nullptr,\n        (const int32_t*)sorted_ids.data_ptr(), (const int32_t*)expert_ids.data_ptr(),\n        (const int32_t*)padded.data_ptr(), (const float*)topk_weights.data_ptr(),\n        top_k, false, true, k / 16, m, n, k, (int*)workspace.data_ptr(), false, false, true, shared);\n    host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'
# threads, K tile, N tile, pipeline stages, resident waves.
UP_CONFIG = (128, 64, 128, 8, 2)
DOWN_CONFIG = (256, 128, 128, 4, 2)


@functools.lru_cache(None)
def _load_native(config):
    threads, tile_k, tile_n, stages, waves = config
    source_text = _NATIVE_SOURCE.replace("int threads = 128", f"int threads = {threads}")
    source_text = source_text.replace("mm::thread_config_t{64, 128, threads}",
                                      f"mm::thread_config_t{{{tile_k}, {tile_n}, threads}}")
    source_text = source_text.replace("128, 1, 8, 4, true, 8, 1",
        f"{threads}, 1, {tile_n // 16}, {tile_k // 16}, true, {stages}, 1")
    source_text = source_text.replace("128, 1, 8, 4, false, 8, 1",
        f"{threads}, 1, {tile_n // 16}, {tile_k // 16}, false, {stages}, 1")
    digest = hashlib.sha256(source_text.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ("openk_marlin_" + digest + ".cuh")
    source.write_text(source_text)
    return load_jit("openk_marlin", digest, cuda_files=[str(source)],
                    cuda_wrappers=[("run", "openk_marlin")],
                    extra_include_paths=[str(KERNEL_PATH / "csrc")])


def _configured_marlin(a, c, b, bias, scales, global_scale, zeros, g_idx, perm,
                       workspace, sorted_ids, expert_ids, padded, topk_weights,
                       *, moe_block_size, top_k, size_m, size_n, size_k, **unused):
    tokens = size_m if top_k == TOP_K else size_m // TOP_K
    config = (UP_CONFIG if top_k == TOP_K else DOWN_CONFIG) if tokens == 1 else None
    if moe_block_size > 16 or config is None:
        return moe_wna16_marlin_gemm(a,c,b,bias,scales,global_scale,zeros,g_idx,perm,
            workspace,sorted_ids,expert_ids,padded,topk_weights,moe_block_size=moe_block_size,
            top_k=top_k,size_m=size_m,size_n=size_n,size_k=size_k,**unused)
    sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    temporary_size = min(size_n * sorted_ids.numel(), sms * 4 * moe_block_size * 256)
    if moe_block_size == 8:
        temporary_size *= 2
    temporary = torch.empty(temporary_size, device=a.device, dtype=torch.float32)
    _load_native(config).run(a,c,b,scales,global_scale,workspace,sorted_ids,expert_ids,padded,topk_weights,
                temporary,moe_block_size,top_k,size_m,size_n,size_k,config[-1])
    return c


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


def prepare(weights):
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


def _small_m_finalize(expert_output, topk_scores, norm_weight, local_ids):
    """Run SGLang's existing fused math for the small-M path as an experiment.

    The stock wrapper uses separate PyTorch ops below 32 tokens. Calling its
    Triton kernel directly changes the launch path, not the normalization order
    or the masking of nonlocal slots. One CTA handles each token.
    """
    x = expert_output.contiguous()
    tokens, topk, hidden = x.shape
    out = torch.empty((tokens, hidden), dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    block_h = triton.next_power_of_2(hidden)
    _post_expert_norm_weighted_sum_kernel[(tokens,)](
        x,
        norm_weight,
        topk_scores.contiguous(),
        out,
        local_ids,
        TOPK=topk,
        H=hidden,
        eps=POST_NORM_EPS,
        APPLY_NORM=True,
        HAS_WEIGHT=True,
        WEIGHT_FIRST=True,
        HAS_IDS=True,
        BLOCK_H=block_h,
        num_warps=8 if block_h >= 4096 else 4,
        num_stages=2,
    )
    return out


# Adapted from SGLang moe_align_small_numel.py at the challenge base.
@triton.jit
def _map_align_small(
    LOCAL_IDS, START: tl.constexpr, COUNT: tl.constexpr,
    topk_ids_ptr,  # [numel] int, flattened (token, slot) expert ids, -1 = filtered
    sorted_token_ids_ptr,  # [max_num_tokens_padded] int32
    expert_ids_ptr,  # [max_num_m_blocks] int32
    num_tokens_post_pad_ptr,  # [1] int32
    num_experts,  # E + 1 (the "+1 offset" convention's bucket count)
    block_size,
    numel,
    NP: tl.constexpr,  # power-of-2 >= numel
    NB: tl.constexpr,  # power-of-2 >= max blocks used
    USE_GDC: tl.constexpr = False,
):
    """Single-CTA moe_align for tiny batches with MANY experts.

    Everything works on the PAIR axis ([NP, NP] pairwise comparisons plus a
    rank-0 representative per bucket) -- an expert-axis formulation (histogram
    / cumsum over ~1k buckets) is ~3x more single-SM work and measured slower
    than the two-kernel path it replaces.

    Reference semantics reproduced:
    - "+1 offset" convention: expert -1 (EP-filtered) maps to bucket 0 and its
      blocks get expert_ids = -1 (skipped by fused_moe's filter_expert);
    - every bucket is padded to a block_size multiple, offsets in bucket order;
    - pad slots inside [0, num_tokens_post_pad) hold `numel`.

    Intended deviations, both invisible to fused_moe:
    - intra-bucket order is stable in pair index (the reference's atomicAdd
      order is scheduling-dependent; every pair writes its own output row);
    - sorted_token_ids beyond num_tokens_post_pad is left unwritten (the
      reference pre-fills the whole buffer; consumers only read below the
      published total).
    """
    if USE_GDC:
        # Consumer side of the router top-k that produced topk_ids.
        tl.extra.cuda.gdc_wait()

    offs_p = tl.arange(0, NP)
    mask_p = offs_p < numel
    ids = tl.load(topk_ids_ptr + offs_p, mask=mask_p, other=-2)
    mapped = ids - START
    ids = tl.where((mapped >= 0) & (mapped < COUNT), mapped, -1)
    tl.store(LOCAL_IDS + offs_p, ids, mask_p)
    mask_p = mask_p & (ids >= 0)
    # Padded lanes get an out-of-range bucket and are masked out everywhere.
    bucket = tl.where(mask_p, (ids + 1).to(tl.int32), num_experts)

    # Pairwise stats: stable rank within the bucket and bucket population.
    same = (bucket[None, :] == bucket[:, None]) & mask_p[None, :] & mask_p[:, None]
    earlier = offs_p[None, :] < offs_p[:, None]
    rank = tl.sum((same & earlier).to(tl.int32), axis=1)  # [NP]
    cnt = tl.sum(same.to(tl.int32), axis=1)  # [NP], own-bucket population
    padded_cnt = ((cnt + block_size - 1) // block_size) * block_size
    is_rep = (rank == 0) & mask_p  # one representative pair per bucket

    # Bucket-ordered exclusive offsets: sum the padded counts of every
    # representative with a strictly smaller bucket id.
    smaller_rep = (bucket[None, :] < bucket[:, None]) & is_rep[None, :]
    excl = tl.sum(smaller_rep.to(tl.int32) * padded_cnt[None, :], axis=1)  # [NP]

    total = tl.sum(tl.where(is_rep, padded_cnt, 0), axis=0)
    tl.store(num_tokens_post_pad_ptr, total.to(tl.int32))

    # expert_ids per used block: representative r owns blocks
    # [excl[r], excl[r] + padded_cnt[r]); the written id is bucket - 1
    # (bucket 0 = filtered -> -1).
    offs_b = tl.arange(0, NB)
    block_start = offs_b * block_size
    in_range = (
        (block_start[:, None] >= excl[None, :])
        & (block_start[:, None] < (excl + padded_cnt)[None, :])
        & is_rep[None, :]
    )
    eid = tl.sum(in_range.to(tl.int32) * (bucket[None, :] - 1), axis=1)
    tl.store(expert_ids_ptr + offs_b, eid.to(tl.int32), mask=block_start < total)

    # Fill the used region's pad slots with `numel`, then scatter the real
    # pair indices over them. The barrier is required: fill and scatter run on
    # different warps of this CTA, and a scatter store must not be overtaken
    # by a later-warp fill store to the same address.
    n_fill = (total + NP - 1) // NP
    for it in range(n_fill):
        f_offs = it * NP + offs_p
        tl.store(
            sorted_token_ids_ptr + f_offs,
            tl.full([NP], 0, tl.int32) + numel,
            mask=f_offs < total,
        )
    tl.debug_barrier()
    pos = excl + rank
    tl.store(sorted_token_ids_ptr + pos, offs_p.to(tl.int32), mask=mask_p)

    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


def _mapped_small_routes(topk_ids, start, count, block):
    pairs = topk_ids.numel()
    local = torch.empty_like(topk_ids, dtype=torch.int32)
    sorted_ids = torch.empty(pairs * block, device=topk_ids.device, dtype=torch.int32)
    experts = torch.empty(pairs, device=topk_ids.device, dtype=torch.int32)
    padded = torch.empty(1, device=topk_ids.device, dtype=torch.int32)
    _map_align_small[(1,)](local, start, count, topk_ids, sorted_ids, experts, padded,
        257, block, pairs, triton.next_power_of_2(max(pairs, 2)),
        triton.next_power_of_2(max(pairs, 2)), num_warps=4)
    return local, sorted_ids, experts, padded


def kernel_fn(data, state):
    cfg = data["config"]
    bank = state["banks"][(cfg["local_start"], cfg["local_count"])]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    expert_map = bank["expert_map"]

    topk_weights = data["topk_weights"].to(torch.float32).contiguous()

    block_size_m = 16 if 32 <= num_tokens <= 512 else None
    if block_size_m is None:
        for block_size_m in BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * TOP_K / bank["count"] / block_size_m < 0.9:
                break
    if num_tokens <= 8:
        local_ids, sorted_ids, block_experts, n_padded = _mapped_small_routes(
            data["topk_ids"], cfg["local_start"], cfg["local_count"], block_size_m)
    else:
        local_ids, sorted_ids, block_experts, n_padded = _local_compact_routes(
            data['topk_ids'], cfg['local_start'], cfg['local_count'], block_size_m)

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=False,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = _configured_marlin(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = _configured_marlin(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    if num_tokens < 32:
        return _small_m_finalize(y, topk_weights, state["norm_w"], local_ids)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


_marlin_prepare = prepare
_marlin_kernel = kernel_fn


@triton.jit
def _local_histogram(IDS, LOCAL, COUNTS, START: tl.constexpr, COUNT: tl.constexpr,
                     PAIRS: tl.constexpr, BM: tl.constexpr, B: tl.constexpr):
    expert = tl.program_id(0)
    slots = tl.arange(0, B)
    ids = tl.load(IDS + slots, slots < PAIRS, -1) - START
    valid = (ids >= 0) & (ids < COUNT) & (slots < PAIRS)
    count = tl.sum(((ids == expert) & valid).to(tl.int32), 0)
    tl.store(COUNTS + expert, tl.cdiv(count, BM) * BM)
    if expert == 0:
        tl.store(LOCAL + slots, tl.where(valid, ids, -1), slots < PAIRS)


@triton.jit
def _local_scatter_align(LOCAL, COUNTS, SORTED, EXPERTS, PADDED,
                         COUNT: tl.constexpr, PAIRS: tl.constexpr,
                         BM: tl.constexpr, B: tl.constexpr, BE: tl.constexpr):
    expert = tl.program_id(0)
    experts = tl.arange(0, BE)
    counts = tl.load(COUNTS + experts, experts < COUNT, 0)
    offset = tl.sum(tl.where(experts < expert, counts, 0), 0)
    total = tl.sum(counts, 0)
    own = tl.load(COUNTS + expert)
    if expert == 0:
        tl.store(PADDED, total)
    if own > 0:
        slots = tl.arange(0, B)
        ids = tl.load(LOCAL + slots, slots < PAIRS, -1)
        live = (ids == expert) & (slots < PAIRS)
        rank = tl.cumsum(live.to(tl.int32), 0) - 1
        for chunk in range(tl.cdiv(own, B)):
            positions = chunk * B + slots
            tl.store(SORTED + offset + positions, PAIRS, positions < own)
        tl.store(EXPERTS + offset // BM + slots, expert, slots < own // BM)
        tl.debug_barrier()
        tl.store(SORTED + offset + rank, slots, live)


def _local_compact_routes(ids, start, count, block):
    pairs = ids.numel()
    capacity = pairs + count * (block - 1)
    local = torch.empty_like(ids, dtype=torch.int32)
    counts = torch.empty(count, device=ids.device, dtype=torch.int32)
    sorted_ids = torch.empty(capacity, device=ids.device, dtype=torch.int32)
    experts = torch.empty(triton.cdiv(capacity,block), device=ids.device, dtype=torch.int32)
    padded = torch.empty(1, device=ids.device, dtype=torch.int32)
    b = triton.next_power_of_2(max(pairs,2))
    _local_histogram[(count,)](ids,local,counts,start,count,pairs,block,b,num_warps=4)
    _local_scatter_align[(count,)](local,counts,sorted_ids,experts,padded,
        count,pairs,block,b,triton.next_power_of_2(count),num_warps=4)
    return local, sorted_ids, experts, padded

_PAIR_SOURCE = '\n#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda_bf16.h>\n#include <cuda_fp8.h>\nnamespace sglang {\n// Losslessly permuted NVFP4 words decode to four BF16 pairs. The\n// power-of-two factor keeps the conversion exact and is undone in gs.\n__device__ __forceinline__ unsigned int scale8(unsigned char v) {\n    unsigned int factor = v == 0 ? 0 : v == 255 ? 0x7fc0 : (unsigned(v) << 4) + 0x7300;\n    return factor * 0x10001u;\n}\n__device__ __forceinline__ unsigned int expand_pair(unsigned int w, unsigned int factor, int Pair) {\n    unsigned int bits;\n    if (Pair == 0) bits = w & 0x81c081c0u;\n    if (Pair == 1) bits = (w << 3) & 0x81c081c0u;\n    if (Pair == 2) bits = (w << 6) & 0x81c081c0u;\n    if (Pair == 3) bits = ((w << 1) & 0x80008000u) |\n        ((w >> 3) & 0x01800180u) | ((w >> 7) & 0x00400040u);\n    unsigned int result;\n    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(bits), "r"(factor));\n    return result;\n}\ntemplate<bool Gated>\n__global__ __launch_bounds__(256, 4) void fp4_vector(\n    const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,\n    const unsigned char* __restrict__ sf, const float* __restrict__ gs,\n    const int* __restrict__ ids, int* __restrict__ local_ids, __nv_bfloat16* __restrict__ out,\n    int n, int k, int start, int count) {\n    int lane = threadIdx.x % 32;\n    int ex = lane < 8 ? ids[lane] - start : -1;\n    unsigned int active = __ballot_sync(0xffffffff, lane < 8 && ex >= 0 && ex < count);\n    if constexpr (Gated) {\n        if (blockIdx.x == 0 && threadIdx.x < 8) local_ids[lane] = ex >= 0 && ex < count ? ex : -1;\n    }\n    int tiles = (n + 7) / 8;\n    int total = __popc(active) * tiles;\n    for (int task = blockIdx.x; task < total; task += gridDim.x) {\n    int rank = task / tiles;\n    unsigned int selected = active;\n    for (int at = 0; at < rank; ++at) selected &= selected - 1;\n    int slot = __ffs(selected) - 1;\n    int expert = ids[slot] - start;\n    int row = (task % tiles) * 8 + threadIdx.x / 32;\n    const __nv_bfloat16* xr = x + (Gated ? slot / 8 : slot) * k;\n    if (row >= n) return;\n    int full_n = Gated ? n * 2 : n;\n    size_t row_base = size_t(expert) * full_n + row;\n    float sum = 0.f, up = 0.f;\n    for (int offset = lane * 16; offset < k; offset += 32 * 16) {\n        uint2 packed = __ldcs(reinterpret_cast<const uint2*>(w + row_base * (k / 2) + offset / 2));\n        unsigned int sc = scale8(sf[row_base * (k / 16) + offset / 16]);\n        uint2 packed_up; unsigned int sc_up = 0;\n        if constexpr(Gated) {\n            packed_up = __ldcs(reinterpret_cast<const uint2*>(w + (row_base + n) * (k / 2) + offset / 2));\n            sc_up = scale8(sf[(row_base + n) * (k / 16) + offset / 16]);\n        }\n        uint4 ax0 = __ldg(reinterpret_cast<const uint4*>(xr + offset));\n        uint4 ax1 = __ldg(reinterpret_cast<const uint4*>(xr + offset + 8));\n        unsigned int xb[8] = {ax0.x,ax0.y,ax0.z,ax0.w,ax1.x,ax1.y,ax1.z,ax1.w};\n        float parts[4] = {0.f,0.f,0.f,0.f};\n        float parts_up[4] = {0.f,0.f,0.f,0.f};\n        #pragma unroll\n        for (int j = 0; j < 8; ++j) {\n            unsigned int word = j < 4 ? packed.x : packed.y;\n            unsigned int pair = expand_pair(word, sc, j % 4);\n            float a0 = __uint_as_float(xb[j] << 16);\n            float a1 = __uint_as_float(xb[j] & 0xffff0000u);\n            parts[j % 4] = fmaf(__uint_as_float(pair << 16), a0, parts[j % 4]);\n            parts[j % 4] = fmaf(__uint_as_float(pair & 0xffff0000u), a1, parts[j % 4]);\n            if constexpr(Gated) {\n                unsigned int word_up = j < 4 ? packed_up.x : packed_up.y;\n                unsigned int pair_up = expand_pair(word_up, sc_up, j % 4);\n                parts_up[j % 4] = fmaf(__uint_as_float(pair_up << 16), a0, parts_up[j % 4]);\n                parts_up[j % 4] = fmaf(__uint_as_float(pair_up & 0xffff0000u), a1, parts_up[j % 4]);\n            }\n        }\n        sum += (parts[0] + parts[1]) + (parts[2] + parts[3]);\n        if constexpr(Gated) up += (parts_up[0] + parts_up[1]) + (parts_up[2] + parts_up[3]);\n    }\n    #pragma unroll\n    for (int offset = 16; offset; offset /= 2) {\n        sum += __shfl_down_sync(0xffffffff, sum, offset);\n        if constexpr(Gated) up += __shfl_down_sync(0xffffffff, up, offset);\n    }\n    if (lane == 0) {\n        sum = __bfloat162float(__float2bfloat16(sum * gs[expert]));\n        if constexpr(Gated) {\n            up = __bfloat162float(__float2bfloat16(up * gs[expert]));\n            sum = sum / (1.f + __expf(-sum)) * up;\n        }\n        out[slot * n + row] = __float2bfloat16(sum);\n    }\n    }\n}\nvoid openk_fp4_vector(tvm::ffi::TensorView x, tvm::ffi::TensorView w,\n    tvm::ffi::TensorView sf, tvm::ffi::TensorView gs, tvm::ffi::TensorView ids,\n    tvm::ffi::TensorView out, tvm::ffi::TensorView local_ids, int64_t n, int64_t k, int64_t start, int64_t count, bool gated) {\n    host::RuntimeCheck(k == 4096);\n    auto stream = host::LaunchKernel::resolve_device(x.device());\n    auto kernel = gated ? fp4_vector<true> : fp4_vector<false>;\n    int sms = 0;\n    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.device().device_id));\n    kernel<<<sms * 4, 256, 0, stream>>>(\n        (const __nv_bfloat16*)x.data_ptr(), (const unsigned char*)w.data_ptr(),\n        (const unsigned char*)sf.data_ptr(), (const float*)gs.data_ptr(),\n        (const int*)ids.data_ptr(), (int*)local_ids.data_ptr(), (__nv_bfloat16*)out.data_ptr(), n, k, start, count);\n    host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'

_PAIR_MODULE = None

@functools.lru_cache(None)
def _load_pair_native(config=(256,4)):
    global _PAIR_MODULE
    threads, waves = config
    rows = threads // 32
    code = _PAIR_SOURCE.replace('__launch_bounds__(256, 4)', f'__launch_bounds__({threads}, {waves})')
    code = code.replace('(n + 7) / 8', f'(n + {rows-1}) / {rows}')
    code = code.replace('(task % tiles) * 8 +', f'(task % tiles) * {rows} +')
    code = code.replace('kernel<<<sms * 4, 256, 0, stream>>>', f'kernel<<<sms * {waves}, {threads}, 0, stream>>>')
    digest = hashlib.sha256(code.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ("openk_fp4_vector_" + digest + ".cuh")
    source.write_text(code)
    _PAIR_MODULE = load_jit("openk_fp4_vector", digest, cuda_files=[str(source)],
        cuda_wrappers=[("run", "openk_fp4_vector")], extra_cuda_cflags=["-O3", "-ftz=false"])
    return _PAIR_MODULE
def _gemv_experts(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    m, hidden = x.shape
    width = cfg["d_expert"]
    w = state["native_weights"]
    intermediate = torch.empty((m * 8, width), device=x.device, dtype=x.dtype)
    experts = torch.empty((m, 8, hidden), device=x.device, dtype=x.dtype)
    local_ids = torch.empty_like(data["topk_ids"])
    _PAIR_MODULE.run(x, w["w13"], w["w13_sf"], w["w13_gs"], data["topk_ids"], intermediate, local_ids,
        width, hidden, cfg["local_start"], cfg["local_count"], True)
    _PAIR_MODULE.run(intermediate, w["w2"], w["w2_sf"], w["w2_gs"], data["topk_ids"], experts, local_ids,
        hidden, width, cfg["local_start"], cfg["local_count"], False)
    return _small_m_finalize(experts, data["topk_weights"], state["norm_w"], local_ids)

@triton.jit
def _pack_pairs(RAW, OUT, WORDS: tl.constexpr, B: tl.constexpr):
    offsets = tl.program_id(0) * B + tl.arange(0, B)
    w = tl.load(RAW + offsets, offsets < WORDS, 0).to(tl.uint32)
    v = ((w & 7) << 6) | ((w & 8) << 12)
    v |= ((w >> 4) & 7) << 22 | ((w >> 4) & 8) << 28
    v |= ((w >> 8) & 7) << 3 | ((w >> 8) & 8) << 9
    v |= ((w >> 12) & 7) << 19 | ((w >> 12) & 8) << 25
    v |= ((w >> 16) & 7) | ((w >> 16) & 8) << 6
    v |= ((w >> 20) & 7) << 16 | ((w >> 20) & 8) << 22
    v |= ((w >> 24) & 1) << 13 | ((w >> 24) & 6) << 9 | ((w >> 24) & 8) << 11
    v |= ((w >> 28) & 1) << 29 | ((w >> 28) & 6) << 25 | ((w >> 28) & 8) << 27
    tl.store(OUT + offsets, v, offsets < WORDS)


def prepare(weights):
    state = _marlin_prepare(weights)
    _load_pair_native()
    eligible = not any(bool(torch.any(weights[name][:32].view(torch.uint8) >= 128))
                       for name in ('w13_sf', 'w2_sf'))
    state['pairwise_eligible'] = eligible
    if eligible:
        bank = {}
        for name in ('w13', 'w2'):
            raw = weights[name][:32].contiguous().view(torch.int32)
            packed = torch.empty_like(raw)
            _pack_pairs[(triton.cdiv(raw.numel(),1024),)](raw,packed,raw.numel(),1024)
            bank[name] = packed.view(torch.uint8)
            hb = weights[name + '_sf'][:32].to(torch.float16).view(torch.int16)
            bank[name + '_sf'] = ((hb >> 7) & 255).to(torch.uint8)
            bank[name + '_gs'] = weights[name + '_gs'][:32].contiguous() * 256.0
        state['native_weights'] = bank
    return state


def kernel_fn(data, state):
    cfg = data['config']
    if (data['hidden_states'].shape[0] == 1 and state['pairwise_eligible']
            and cfg['local_start'] == 0 and cfg['local_count'] == 32):
        return _gemv_experts(data, state)
    return _marlin_kernel(data, state)


_MMA_NATIVE_SOURCE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda_bf16.h>\nnamespace sglang {\n__device__ __forceinline__ unsigned int scale8(unsigned char v) {\n unsigned int f=v==0 ? 0 : v==255 ? 0x7fc0 : (unsigned(v)<<4)+0x7300;\n return f*0x10001u;\n}\ntemplate<int Pair>\n__device__ __forceinline__ unsigned int expand_pair(unsigned int w,unsigned int f) {\n unsigned int b;\n if constexpr(Pair==0) b=w&0x81c081c0u;\n if constexpr(Pair==1) b=(w<<3)&0x81c081c0u;\n if constexpr(Pair==2) b=(w<<6)&0x81c081c0u;\n if constexpr(Pair==3) b=((__byte_perm(w,w,0x3311)<<1)&0x80408040u)|((w>>3)&0x01800180u);\n unsigned int r;\n asm("mul.rn.bf16x2 %0,%1,%2;":"=r"(r):"r"(b),"r"(f));\n return r;\n}\n__device__ __forceinline__ void mma(float* c,unsigned w,unsigned f0,unsigned f1,unsigned b0,unsigned b1) {\n unsigned a0=expand_pair<0>(w,f0),a1=expand_pair<1>(w,f1);\n unsigned a2=expand_pair<2>(w,f0),a3=expand_pair<3>(w,f1);\n asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"\n :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])\n :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));\n}\ntemplate<bool Gated,int Warps,int Prefetch>\n__global__ __launch_bounds__(Warps*32) void fp4_mma(\n const __nv_bfloat16* __restrict__ x,const unsigned int* __restrict__ w,\n const unsigned char* __restrict__ sf,const float* __restrict__ gs,\n const int* __restrict__ ids,int* __restrict__ local_ids,__nv_bfloat16* __restrict__ out,\n int n,int k,int start,int count) {\n int lane=threadIdx.x%32,warp=threadIdx.x/32;\n int ex=lane<8 ? ids[lane]-start : -1;\n unsigned active=__ballot_sync(0xffffffff,lane<8 && ex>=0 && ex<count);\n if constexpr(Gated) {\n  if(blockIdx.x==0 && threadIdx.x<8) local_ids[lane]=ex>=0 && ex<count ? ex : -1;\n }\n int tiles=n/16,total=__popc(active)*tiles;\n __shared__ float partial[Warps][2][16];\n for(int task=blockIdx.x;task<total;task+=gridDim.x) {\n  int rank=task/tiles;\n  unsigned selected=active;\n  for(int at=0;at<rank;++at) selected&=selected-1;\n  int slot=__ffs(selected)-1,expert=ids[slot]-start;\n  int tile=task%tiles;\n  int fulln=Gated ? 2*n : n;\n  int fragment_offset=(expert*(fulln/16)+tile)*256;\n  const __nv_bfloat16* xr=x+(Gated ? 0 : slot)*4096;\n  float c[4]={},u[4]={};\n  constexpr int Steps=256/Warps;\n  #pragma unroll 1\n  for(int base=0;base<Steps;base+=Prefetch) {\n   unsigned words[Prefetch],words_up[Prefetch];\n   unsigned f0[Prefetch],f1[Prefetch],g0[Prefetch],g1[Prefetch];\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kt=warp*Steps+base+p;\n    int off=fragment_offset+kt;\n    words[p]=__ldcs(w+off*32+lane);\n    f0[p]=scale8(sf[off*16+lane/4]);\n    f1[p]=scale8(sf[off*16+lane/4+8]);\n    if constexpr(Gated) {\n     int upoff=off+(n/16)*256;\n     words_up[p]=__ldcs(w+upoff*32+lane);\n     g0[p]=scale8(sf[upoff*16+lane/4]);\n     g1[p]=scale8(sf[upoff*16+lane/4+8]);\n    }\n   }\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kk=(warp*Steps+base+p)*16+(lane%4)*2;\n    unsigned b0=__ldg(reinterpret_cast<const unsigned*>(xr+kk));\n    unsigned b1=__ldg(reinterpret_cast<const unsigned*>(xr+kk+8));\n    mma(c,words[p],f0[p],f1[p],b0,b1);\n    if constexpr(Gated) mma(u,words_up[p],g0[p],g1[p],b0,b1);\n   }\n  }\n  if(lane%4==0) {\n   partial[warp][0][lane/4]=c[0];partial[warp][0][lane/4+8]=c[2];\n   if constexpr(Gated) { partial[warp][1][lane/4]=u[0];partial[warp][1][lane/4+8]=u[2]; }\n  }\n  __syncthreads();\n  if(threadIdx.x<16) {\n   float sum=0,up=0;\n   #pragma unroll\n   for(int p=0;p<Warps;++p) {\n    sum+=partial[p][0][threadIdx.x];\n    if constexpr(Gated) up+=partial[p][1][threadIdx.x];\n   }\n   sum=__bfloat162float(__float2bfloat16(sum*gs[expert]));\n   if constexpr(Gated) {\n    up=__bfloat162float(__float2bfloat16(up*gs[expert]));\n    sum=sum/(1.f+__expf(-sum))*up;\n   }\n   out[slot*n+tile*16+threadIdx.x]=__float2bfloat16(sum);\n  }\n  __syncthreads();\n }\n}\nvoid openk_fp4_vector(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView ids,\n tvm::ffi::TensorView out,tvm::ffi::TensorView local_ids,int64_t n,int64_t k,\n int64_t start,int64_t count,bool gated) {\n host::RuntimeCheck(k==4096 && n%16==0);\n constexpr int Warps=4,Prefetch=4,Waves=4;\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;\n host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n auto kernel=gated ? fp4_mma<true,Warps,Prefetch> : fp4_mma<false,Warps,Prefetch>;\n kernel<<<sms*Waves,Warps*32,0,stream>>>((const __nv_bfloat16*)x.data_ptr(),\n (const unsigned*)w.data_ptr(),(const unsigned char*)sf.data_ptr(),(const float*)gs.data_ptr(),\n (const int*)ids.data_ptr(),(int*)local_ids.data_ptr(),(__nv_bfloat16*)out.data_ptr(),n,k,start,count);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'

_MMA_NATIVE = None

@functools.lru_cache(None)
def _load_mma_native(config=(16,8,2)):
    global _MMA_NATIVE
    warps,prefetch,waves=config
    code=_MMA_NATIVE_SOURCE.replace('Warps=4,Prefetch=4,Waves=4',f'Warps={warps},Prefetch={prefetch},Waves={waves}')
    digest=hashlib.sha256(code.encode()).hexdigest()[:16]
    source=Path(tempfile.gettempdir())/('openk_fp4_mma_'+digest+'.cuh')
    source.write_text(code)
    _MMA_NATIVE=load_jit('openk_fp4_mma',digest,cuda_files=[str(source)],
        cuda_wrappers=[('run','openk_fp4_vector')],extra_cuda_cflags=['-O3','-ftz=false'])
    return _MMA_NATIVE

def _mma_gemv_experts(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    m, hidden = x.shape
    width = cfg["d_expert"]
    w = state["native_weights"]
    intermediate = torch.empty((m * 8, width), device=x.device, dtype=x.dtype)
    experts = torch.empty((m, 8, hidden), device=x.device, dtype=x.dtype)
    local_ids = torch.empty_like(data["topk_ids"])
    state['mma_module'].run(x, w["w13"], w["w13_sf"], w["w13_gs"], data["topk_ids"], intermediate, local_ids,
        width, hidden, cfg["local_start"], cfg["local_count"], True)
    state['mma_module'].run(intermediate, w["w2"], w["w2_sf"], w["w2_gs"], data["topk_ids"], experts, local_ids,
        hidden, width, cfg["local_start"], cfg["local_count"], False)
    return _small_m_finalize(experts, data["topk_weights"], state["norm_w"], local_ids)

@triton.jit
def _mma_repack(RAW,OUT,N:tl.constexpr,K:tl.constexpr,WORDS:tl.constexpr,B:tl.constexpr):
    offsets=tl.program_id(0)*B+tl.arange(0,B)
    lane=offsets%32
    tile_k=(offsets//32)%(K//16)
    tile_n=(offsets//(32*(K//16)))%(N//16)
    expert=offsets//(32*(K//16)*(N//16))
    row=expert*N+tile_n*16+lane//4
    col=tile_k*16+(lane%4)*2
    b0=tl.load(RAW+row*(K//2)+col//2,offsets<WORDS,0).to(tl.uint32)
    b1=tl.load(RAW+(row+8)*(K//2)+col//2,offsets<WORDS,0).to(tl.uint32)
    b2=tl.load(RAW+row*(K//2)+(col+8)//2,offsets<WORDS,0).to(tl.uint32)
    b3=tl.load(RAW+(row+8)*(K//2)+(col+8)//2,offsets<WORDS,0).to(tl.uint32)
    w=b0|(b1<<8)|(b2<<16)|(b3<<24)
    v = ((w & 7) << 6) | ((w & 8) << 12)
    v |= ((w >> 4) & 7) << 22 | ((w >> 4) & 8) << 28
    v |= ((w >> 8) & 7) << 3 | ((w >> 8) & 8) << 9
    v |= ((w >> 12) & 7) << 19 | ((w >> 12) & 8) << 25
    v |= ((w >> 16) & 7) | ((w >> 16) & 8) << 6
    v |= ((w >> 20) & 7) << 16 | ((w >> 20) & 8) << 22
    v |= ((w >> 24) & 1) << 13 | ((w >> 24) & 6) << 9 | ((w >> 24) & 8) << 11
    v |= ((w >> 28) & 1) << 29 | ((w >> 28) & 6) << 25 | ((w >> 28) & 8) << 27
    tl.store(OUT + offsets, v, offsets < WORDS)

from humming.config import LayerConfig
from humming.forward import humming_forward
from humming.transform import transform_humming_tensors

def _humming_prepare(weights):
    banks = {}
    for name in ('w13','w2'):
        raw = weights[name][:32].contiguous()
        config = LayerConfig(shape_n=raw.shape[1], shape_k=raw.shape[2]*2,
            num_experts=32, a_dtype='bfloat16', b_dtype='float4e2m1',
            c_dtype='bfloat16', bs_dtype='float8e4m3',
            weight_scale_type='group', weight_scale_group_size=16,
            weight_scale_2_type='tensor', use_int_weight_scale=False,
            use_fused_e8m0_scale=False)
        packed = transform_humming_tensors(config, dict(weight=raw.view(torch.int32),
            weight_scale=weights[name+'_sf'][:32].contiguous(),
            weight_scale_2=weights[name+'_gs'][:32].contiguous()))
        banks[name] = dict(config=config, tensors=packed,
            locks=torch.zeros(1024,dtype=torch.int32,device=raw.device))
    return dict(humming=banks,norm_w=(weights['post_norm_w'].float()+1).to(torch.bfloat16))

def _humming_kernel(data,state):
    x = data['hidden_states']
    m,h = x.shape
    cfg = data['config']
    i = cfg['d_expert']
    block = 8 if m <= 32 else 32
    tuning = state.get('tuning', dict(block_shape=(block,256,128),
        warp_shape=(block,32,64), use_stream_k=True, num_stages=4,
        num_ctas_per_sm=1, use_warp_spec=True, use_mbarrier=True, use_tma=True,
        use_tma_a=False, use_tma_c=False, use_tma_as=False))
    block = tuning['block_shape'][0]
    local, sorted_ids, experts, padded = _local_compact_routes(data['topk_ids'],
        cfg['local_start'],cfg['local_count'],block)
    up = torch.empty((m*8,2*i),dtype=x.dtype,device=x.device)
    mid = torch.empty((m*8,i),dtype=x.dtype,device=x.device)
    down = torch.empty((m*8,h),dtype=x.dtype,device=x.device)
    common = dict(sorted_ids=sorted_ids, expert_ids=experts, num_tokens_padded=padded,
        compute_config=dict(gemm_type='indexed',use_f16_accum=False),tuning_config=tuning)
    bank = state['humming']['w13']
    humming_forward(bank['config'],x,**bank['tensors'],outputs=up,
        locks=bank['locks'],top_k=8,**common)
    silu_and_mul(up,mid,expert_ids=local.view(-1),expert_step=1)
    bank = state['humming']['w2']
    humming_forward(bank['config'],mid,**bank['tensors'],outputs=down,
        locks=bank['locks'],top_k=1,**common)
    return _small_m_finalize(down.view(m,8,h),data['topk_weights'],state['norm_w'],local)


_hybrid_base_prepare=prepare
_hybrid_base_kernel=kernel_fn


def prepare(weights):
    state=_hybrid_base_prepare(weights)
    if state['pairwise_eligible']:
        state['mma_module']=_load_mma_native()
        bank=state['native_weights']
        for name in ('w13','w2'):
            raw=weights[name][:32].contiguous()
            n,k=raw.shape[1],raw.shape[2]*2
            packed=torch.empty((32,n//16,k//16,32),device=raw.device,dtype=torch.int32)
            _mma_repack[(triton.cdiv(packed.numel(),512),)](raw,packed,n,k,packed.numel(),512)
            bank[name]=packed
            sf=bank[name+'_sf']
            bank[name+'_sf']=sf.view(32,n//16,16,k//16).permute(0,1,3,2).contiguous()
    state['humming']=_humming_prepare(weights)['humming']
    return state


def kernel_fn(data,state):
    m=data['hidden_states'].shape[0]
    cfg=data['config']
    local=cfg['local_start']==0 and cfg['local_count']==32
    if local and m==1 and state['pairwise_eligible']:
        return _mma_gemv_experts(data,state)
    if local and m>=192:
        return _humming_kernel(data,state)
    return _hybrid_base_kernel(data,state)

_OPENK_HUMMING_HEADERS = {'openk_scheduler.cuh': '#pragma once\n\n#include <humming/utils/all.cuh>\n\ntemplate <class Ctx>\nclass Scheduler {\nprivate:\n  using ProblemShape = typename Ctx::ProblemShape;\n  using BlockShape = typename Ctx::BlockShape;\n\n  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;\n  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;\n  static constexpr bool kUseStreamK = Ctx::kUseStreamK;\n  static constexpr bool kIsDenseGemm = Ctx::kIsDenseGemm;\n  static constexpr bool kIsIndexedGemm = Ctx::kIsIndexedGemm;\n  static constexpr bool kIsGroupedGemm = Ctx::kIsGroupedGemm;\n  static constexpr bool kIsGroupedContiguousGemm = Ctx::kIsGroupedContiguousGemm;\n  static constexpr uint32_t kNumExperts = Ctx::kNumExperts;\n  static constexpr uint32_t kNumThreads = Ctx::kNumThreads;\n  static constexpr uint32_t kNumMathThreads = Ctx::kNumMathThreads;\n  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;\n  static constexpr uint32_t kLoadThreadOffset = kNumThreads - kNumLoadThreads;\n  static constexpr uint32_t kMultiCastSizeA = Ctx::kMultiCastSizeA;\n  static constexpr uint32_t kMultiCastSizeB = Ctx::kMultiCastSizeB;\n  static constexpr uint32_t kMultiCastSize = kMultiCastSizeA * kMultiCastSizeB;\n\n  static constexpr uint32_t kInputScaleGroupSize = Ctx::kInputScaleGroupSize > 0 ? Ctx::kInputScaleGroupSize : 1;\n  static constexpr uint32_t kWeightScaleGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : 1;\n  static constexpr uint32_t kMaxGroupSize = MAX(kInputScaleGroupSize, kWeightScaleGroupSize);\n\n  static constexpr bool kUseMxmma = Ctx::kUseMxmma;\n  static constexpr uint32_t kAsBlocksPerWord = kUseMxmma ? MAX(1u, 4 * kInputScaleGroupSize / BlockShape::K) : 1;\n\n  static constexpr uint32_t N_BLOCKS = ProblemShape::N / BlockShape::N / kMultiCastSizeA;\n  static constexpr uint32_t K_BLOCKS = ProblemShape::K / BlockShape::K;\n\n  static constexpr uint32_t kRasterGroupM = Ctx::kRasterGroupM;\n  static constexpr uint32_t kNumStages = Ctx::TuningConfig::kNumStages;\n\n  static constexpr int32_t ct_gcd(int32_t a, int32_t b) { return b == 0 ? a : ct_gcd(b, a % b); }\n\n  uint32_t m_blocks;\n  uint32_t mn_blocks;\n  uint32_t mnk_blocks;\n\n  uint32_t streamk_mnk_total_iters;\n  uint32_t streamk_mnk_iters;\n  uint32_t streamk_mnk_next_index;\n  uint32_t dp_mn_total_iters;\n  uint32_t dp_mn_iters;\n  uint32_t dp_mn_next_index;\n\npublic:\n  Ctx &ctx;\n\n  uint32_t m_block_id;\n  uint32_t n_block_id;\n  uint32_t k_block_id;\n  uint32_t old_m_block_id = 0;\n\n  // for stream-k\n  uint32_t slice_iters;\n  uint32_t slice_count;\n  uint32_t slice_id;\n  uint32_t locks_offset;\n\n  // for tma multi-cast\n  uint32_t cluster_rank = blockIdx.x % kMultiCastSize;\n\n  // for moe gemm (indexed gemm or grouped gemm)\n  uint32_t old_expert_id = (1 << 30);\n  uint32_t expert_id = 0;\n\n  // for grouped gemm\n  uint32_t current_shape_m;\n  uint32_t expert_max_num_tokens;\n  uint32_t offset_in_expert = 0;\n  uint32_t m_offset = 0;\n\n  CUDA_INLINE\n  Scheduler(Ctx &ctx) : ctx(ctx) {\n\n    if constexpr (kIsGroupedGemm && Ctx::kUseTmaC) {\n      if (threadIdx.x == 0) ctx.smem.tensor_map_buffer[0] = reinterpret_cast<const CUtensorMap *>(ctx.params.c)[0];\n      __syncwarp();\n    }\n\n    current_shape_m = ctx.params.shape_m;\n    expert_max_num_tokens = ctx.params.shape_m / Ctx::kNumExperts;\n    calc_m_blocks();\n    mn_blocks = m_blocks * N_BLOCKS;\n    mnk_blocks = mn_blocks * K_BLOCKS;\n    uint32_t kNumCtaGroups = gridDim.x / kMultiCastSize;\n\n    if constexpr (kUseStreamK) {\n      uint32_t streamk_mn_blocks = mn_blocks;\n      if (mn_blocks > kNumCtaGroups) {\n        streamk_mn_blocks = mn_blocks % kNumCtaGroups;\n        if (streamk_mn_blocks && streamk_mn_blocks * 10 <= kNumCtaGroups) streamk_mn_blocks += kNumCtaGroups;\n      }\n\n      dp_mn_iters = (mn_blocks - streamk_mn_blocks) / kNumCtaGroups;\n\n      uint32_t streamk_mnk_blocks = streamk_mn_blocks * K_BLOCKS;\n\n      streamk_mnk_total_iters = CEIL_DIV(streamk_mnk_blocks, kNumCtaGroups);\n\n      constexpr int32_t blocks_per_group = MAX(kMaxGroupSize / BlockShape::K, kAsBlocksPerWord);\n      constexpr int32_t bpg = blocks_per_group > 1 ? blocks_per_group : 1;\n      constexpr int32_t align_iters = bpg / ct_gcd(bpg, (int32_t)kNumStages) * (int32_t)kNumStages;\n      if constexpr (align_iters > 1) {\n        streamk_mnk_total_iters = align_iters * CEIL_DIV(streamk_mnk_total_iters, align_iters);\n      };\n\n      streamk_mnk_next_index = kNumCtaGroups * dp_mn_iters * K_BLOCKS + streamk_mnk_total_iters * (blockIdx.x / kMultiCastSize);\n\n      if (streamk_mnk_next_index >= mnk_blocks) {\n        streamk_mnk_iters = 0;\n      } else {\n        streamk_mnk_iters = mnk_blocks - streamk_mnk_next_index;\n        if (streamk_mnk_iters > streamk_mnk_total_iters) streamk_mnk_iters = streamk_mnk_total_iters;\n      };\n    } else {\n      dp_mn_iters = mn_blocks / kNumCtaGroups;\n      if (blockIdx.x / kMultiCastSize < mn_blocks % kNumCtaGroups) { dp_mn_iters += 1; };\n    }\n\n    dp_mn_total_iters = dp_mn_iters;\n    slice_count = 1;\n    slice_id = 0;\n\n    if (dp_mn_iters) { dp_mn_next_index = blockIdx.x / kMultiCastSize; };\n  };\n\n  CUDA_INLINE\n  void calc_m_blocks() {\n    if constexpr (kIsDenseGemm) {\n      m_blocks = CEIL_DIV(ctx.params.shape_m, BlockShape::M * kMultiCastSizeB);\n    } else if constexpr (kIsIndexedGemm) {\n      uint32_t padded_shape_m = ctx.params.num_tokens_padded_ptr[0];\n      m_blocks = CEIL_DIV(padded_shape_m, BlockShape::M * kMultiCastSizeB);\n    } else if constexpr (kIsGroupedGemm) {\n      auto &expert_layout = ctx.params.expert_layout_ptr;\n      if constexpr (kIsGroupedContiguousGemm) {\n        if (ctx.params.use_int64_expert_layout)\n          legacy_load_2d<kUseCpAsync, kNumExperts + 1, kNumThreads, 2, 1>(expert_layout, ctx.smem.expert_offset);\n        else\n          legacy_load_2d<kUseCpAsync, kNumExperts + 1, kNumThreads, 1, 1>(expert_layout, ctx.smem.expert_offset);\n      } else {\n        if (ctx.params.use_int64_expert_layout)\n          legacy_load_2d<kUseCpAsync, kNumExperts, kNumThreads, 2, 1>(expert_layout, ctx.smem.expert_tokens);\n        else\n          legacy_load_2d<kUseCpAsync, kNumExperts, kNumThreads, 1, 1>(expert_layout, ctx.smem.expert_tokens);\n      }\n      if constexpr (kUseCpAsync) cp_async_commit_group();\n      if constexpr (kUseCpAsync) cp_async_wait_group<0>();\n      __syncthreads();\n\n      if constexpr (kIsGroupedContiguousGemm) {\n        ctx.smem.expert_tokens[kNumExperts - 1] = ctx.params.shape_m - ctx.smem.expert_offset[kNumExperts - 1];\n        PRAGMA_UNROLL\n        for (uint32_t i = 0; i < CEIL_DIV(kNumExperts - 1, kNumThreads); i++) {\n          uint32_t index = kNumThreads * i + threadIdx.x;\n          if (index < kNumExperts - 1) {\n            ctx.smem.expert_tokens[index] = ctx.smem.expert_offset[index + 1] - ctx.smem.expert_offset[index];\n          }\n        }\n\n        __syncthreads();\n      }\n\n      if (ctx.warp_id() == 0) {\n        uint32_t tmp_m_blocks = 0;\n        PRAGMA_UNROLL\n        for (uint32_t i = 0; i < CEIL_DIV(kNumExperts, 32); i++) {\n          uint32_t index = 32 * i + threadIdx.x;\n          if (index < kNumExperts) {\n            tmp_m_blocks += CEIL_DIV(ctx.smem.expert_tokens[index], BlockShape::M);\n          }\n        }\n\n        __syncwarp();\n        m_blocks = warp_reduce_add(tmp_m_blocks);\n        if (threadIdx.x == 0) ctx.smem.total_m_blocks[0] = m_blocks;\n      }\n\n      __syncthreads();\n      m_blocks = ctx.smem.total_m_blocks[0];\n    }\n  }\n\n  CUDA_INLINE\n  void map_mn_block(uint32_t mn_index, uint32_t &m_id, uint32_t &n_id) {\n    if constexpr (kRasterGroupM <= 1 || !kIsDenseGemm) {\n      m_id = mn_index / N_BLOCKS;\n      n_id = mn_index % N_BLOCKS;\n    } else {\n      const uint32_t blocks_per_group = kRasterGroupM * N_BLOCKS;\n      const uint32_t group_id = mn_index / blocks_per_group;\n      const uint32_t first_m = group_id * kRasterGroupM;\n      const uint32_t group_m = MIN(m_blocks - first_m, kRasterGroupM);\n      const uint32_t idx_in_group = mn_index - group_id * blocks_per_group;\n      m_id = first_m + idx_in_group % group_m;\n      n_id = idx_in_group / group_m;\n    }\n  }\n\n  CUDA_INLINE\n  bool get_next_block() {\n    bool has_next_block = false;\n    if (dp_mn_iters) {\n      slice_iters = K_BLOCKS;\n\n      map_mn_block(dp_mn_next_index, m_block_id, n_block_id);\n\n      if constexpr (kMultiCastSizeB > 1) {\n        m_block_id = m_block_id * kMultiCastSizeB + cluster_rank;\n      } else if constexpr (kMultiCastSizeA > 1) {\n        n_block_id = n_block_id * kMultiCastSizeA + cluster_rank;\n      }\n      k_block_id = 0;\n      dp_mn_next_index += gridDim.x / kMultiCastSize;\n      dp_mn_iters--;\n      has_next_block = true;\n    } else if constexpr (kUseStreamK) {\n      has_next_block = get_streamk_next_block();\n    }\n\n    if constexpr (kIsIndexedGemm) {\n      if (has_next_block) fetch_moe_index_block();\n    }\n    if constexpr (kIsGroupedGemm) {\n      if (has_next_block) fetch_moe_group_block();\n    }\n\n    return has_next_block;\n  };\n\n  CUDA_INLINE\n  bool get_streamk_next_block() {\n    if (!streamk_mnk_iters) return false;\n    uint32_t streamk_mn_index = streamk_mnk_next_index / K_BLOCKS;\n\n    map_mn_block(streamk_mn_index, m_block_id, n_block_id);\n    if constexpr (kMultiCastSizeB > 1) {\n      m_block_id = m_block_id * kMultiCastSizeB + cluster_rank;\n    } else if constexpr (kMultiCastSizeA > 1) {\n      n_block_id = n_block_id * kMultiCastSizeA + cluster_rank;\n    }\n    k_block_id = streamk_mnk_next_index - streamk_mn_index * K_BLOCKS;\n\n    slice_iters = K_BLOCKS - k_block_id;\n    slice_iters = slice_iters > streamk_mnk_iters ? streamk_mnk_iters : slice_iters;\n\n    streamk_mnk_iters -= slice_iters;\n    streamk_mnk_next_index += slice_iters;\n\n    if (k_block_id == 0) {\n      slice_id = 0;\n      slice_count = CEIL_DIV(K_BLOCKS - slice_iters, streamk_mnk_total_iters) + 1;\n    } else {\n      slice_id = k_block_id / streamk_mnk_total_iters;\n      uint32_t slice_first_block_iters = k_block_id - slice_id * streamk_mnk_total_iters;\n      slice_count = CEIL_DIV(K_BLOCKS - slice_first_block_iters, streamk_mnk_total_iters);\n      if (slice_first_block_iters) {\n        slice_id++;\n        slice_count++;\n      }\n    }\n\n    slice_id = slice_count - 1 - slice_id;\n\n    locks_offset = streamk_mn_index - dp_mn_total_iters * gridDim.x / kMultiCastSize;\n    locks_offset = locks_offset * kMultiCastSize + cluster_rank;\n\n    return true;\n  };\n\n  CUDA_INLINE\n  void fetch_moe_group_block() {\n    uint32_t delta_m_block_id = m_block_id - old_m_block_id;\n    offset_in_expert += delta_m_block_id * BlockShape::M;\n\n    while (offset_in_expert >= ctx.smem.expert_tokens[expert_id]) {\n      offset_in_expert -= CEIL_DIV(ctx.smem.expert_tokens[expert_id], BlockShape::M) * BlockShape::M;\n      expert_id++;\n    }\n\n    old_m_block_id = m_block_id;\n    if constexpr (Ctx::kIsGroupedMaskedGemm) {\n      m_offset = expert_id * expert_max_num_tokens + offset_in_expert;\n      current_shape_m = expert_id * expert_max_num_tokens + ctx.smem.expert_tokens[expert_id];\n    } else if constexpr (Ctx::kIsGroupedContiguousGemm) {\n      m_offset = ctx.smem.expert_offset[expert_id] + offset_in_expert;\n      current_shape_m = ctx.smem.expert_offset[expert_id] + ctx.smem.expert_tokens[expert_id];\n    }\n\n    if (old_expert_id != expert_id) update_tensor_map_c();\n    old_expert_id = expert_id;\n  };\n\n  CUDA_INLINE\n  void fetch_moe_index_block() {\n    // Math threads need the expert index for the FP32 global-scale epilogue.\n    expert_id = ctx.params.expert_ids_ptr[m_block_id];\n    if (kUseWarpSpec && ctx.is_math_thread()) return;\n\n    const uint32_t *gmem_ptr = ctx.params.sorted_ids_ptr + m_block_id * BlockShape::M;\n    const int4 *gmem_ptr_load = reinterpret_cast<const int4 *>(gmem_ptr);\n    int4 *smem_ptr_load = reinterpret_cast<int4 *>(ctx.smem.wr_row_index);\n\n    legacy_load_1d<kUseCpAsync, BlockShape::M / 4, kNumLoadThreads, kLoadThreadOffset>(gmem_ptr_load, smem_ptr_load);\n    if constexpr (kUseCpAsync) cp_async_commit_group();\n    if constexpr (kUseCpAsync) cp_async_wait_group<0>();\n\n    ctx.sync_load_threads();\n\n    uint32_t thread_id = threadIdx.x;\n    if constexpr (kUseWarpSpec) thread_id = thread_id - kNumMathThreads;\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < CEIL_DIV(BlockShape::M, kNumLoadThreads); i++) {\n      uint32_t index = kNumLoadThreads * i + thread_id;\n      if (index < BlockShape::M) {\n        uint32_t idx = ctx.smem.wr_row_index[index];\n        ctx.smem.rd_row_index[index] = idx / ctx.params.top_k;\n      };\n    }\n\n    ctx.sync_load_threads();\n  };\n\n  CUDA_INLINE\n  void update_tensor_map_c() {\n    if constexpr (kIsGroupedGemm && Ctx::kUseTmaC) {\n      if (threadIdx.x < 32) {\n        __syncwarp();\n        if (threadIdx.x == 0) {\n          tensor_map_replace_global_dim<1>(ctx.smem.tensor_map_buffer, current_shape_m);\n          ctx.params.tensor_map_buffer[blockIdx.x] = ctx.smem.tensor_map_buffer[0];\n          tensor_map_release_cta();\n          tensor_map_acquire_cta(ctx.params.tensor_map_buffer + blockIdx.x);\n        }\n        __syncwarp();\n      }\n    }\n  }\n};\n', 'openk_humming_ws.cuh': '#pragma once\n\n#include "openk_scheduler.cuh"\n#include <humming/utils/all.cuh>\n\n#include <humming/arith/epilogue_arith.cuh>\n#include <humming/arith/mainloop_arith.cuh>\n\n#include <humming/epilogue/pipeline.cuh>\n#include <humming/memory/g2s_pipeline.cuh>\n#include <humming/memory/s2r_pipeline.cuh>\n#include <humming/mma/all.cuh>\n\n#include <humming/datatype/dequant.cuh>\n\n\ntemplate <bool kUseTma>\nclass KernelTensorParamType {\npublic:\n  using Type = std::conditional_t<kUseTma, CUtensorMap const, void *const>;\n};\n\nCUDA_INLINE const void *param_to_ptr(const CUtensorMap &x) { return &x; }\nCUDA_INLINE const void *param_to_ptr(void *const &x) { return x; }\n\n\ntemplate <\n    class MmaOpClass,\n    class ProblemShape, class BlockShape, class WarpShape, class PadShape,\n    class ElementA, class ElementB, class ElementC, class ElementBS,\n    class LayerConfig, class ComputeConfig, class TuningConfig>\n__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaA>::Type A,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaB>::Type B,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaC>::Type C,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaAS>::Type AS,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS>::Type BS,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBZP>::Type BZP,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBias>::Type Bias,\n    const __grid_constant__ typename KernelTensorParamType<TuningConfig::kUseTmaBS2>::Type BS2,\n    const uint32_t *sorted_ids_ptr,\n    const uint32_t *expert_ids_ptr,\n    const uint32_t *num_tokens_padded_ptr,\n    const uint32_t *expert_layout_ptr,\n    CUtensorMap *tensor_map_buffer,\n    int32_t *locks,\n    uint32_t shape_m,\n    uint32_t top_k,\n    bool use_int64_expert_layout) {\n\n  uint64_t debug_start_clock = debug_kernel_timer_start();\n  constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n  constexpr bool kReduceOverlapLastStageOnly = TuningConfig::kReduceOverlapLastStageOnly;\n  constexpr uint32_t kLoadThreadRegisters = TuningConfig::kNumMathThreads > 256 || (TuningConfig::kNumCtasPerSm == 1 && ElementA::kBits != 16) ? 40 : 24;\n\n  using SharedStorage = SharedStorage<\n      MmaOpClass, BlockShape, WarpShape, ElementA, ElementB, ElementBS,\n      LayerConfig, ComputeConfig, TuningConfig>;\n  using Ctx = KernelContext<\n      MmaOpClass, ProblemShape, BlockShape, WarpShape, PadShape,\n      ElementA, ElementB, ElementC, ElementBS,\n      LayerConfig, ComputeConfig, TuningConfig>;\n  using Scheduler = Scheduler<Ctx>;\n  using ProducerPipeline = ProducerPipeline<Ctx>;\n  using ConsumerPipeline = ConsumerPipeline<Ctx>;\n  using MainloopArithmetic = MainloopArithmetic<Ctx>;\n  using EpilogueArithmetic = EpilogueArithmetic<Ctx>;\n  using MMA = Mma<Ctx, MainloopArithmetic>;\n  using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;\n  using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;\n  constexpr bool kUseTwoStageReduceBarrier = SharedStorage::kUseTwoStageReduceBarrier;\n  static_assert(Ctx::kWarpIters >= 2, "warp-specialized mainloop requires at least two warp iterations");\n\n  extern __shared__ int4 shared_memory[];\n  auto &smem = *reinterpret_cast<SharedStorage *>(shared_memory);\n\n  const KernelParams params{\n      shape_m, top_k, use_int64_expert_layout,\n      param_to_ptr(A), param_to_ptr(B), param_to_ptr(AS), param_to_ptr(BS),\n      param_to_ptr(BZP), param_to_ptr(Bias), param_to_ptr(C), param_to_ptr(BS2),\n      sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr, expert_layout_ptr,\n      tensor_map_buffer, locks};\n  auto ctx = Ctx(smem, params);\n\n  auto scheduler = Scheduler(ctx);\n  if (ctx.is_load_thread()) ProducerPipeline::init_mbarrier(ctx);\n\n  mbarrier_init_sync<((TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB) > 1)>();\n\n  if (ctx.is_load_thread()) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(kLoadThreadRegisters));\n\n    auto producer = ProducerPipeline(ctx);\n    if constexpr (Ctx::kIsIndexedGemm) producer.wait_math_epilogue();\n    while (scheduler.get_next_block()) {\n      debug_kernel_timeout_check(debug_start_clock);\n      uint32_t &slice_iters = scheduler.slice_iters;\n\n      producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);\n      if constexpr (!Ctx::kIsIndexedGemm) producer.wait_math_epilogue();\n      producer.load_stage<true, true>(0);\n      if constexpr (kUseTwoStageReduceBarrier) producer.wait_reduce_epilogue();\n      PRAGMA_UNROLL\n      for (uint32_t stage_id = 1; stage_id < MAX(kNumStages - 1, 2); stage_id++) {\n        producer.load_stage(stage_id, stage_id < slice_iters);\n      };\n\n      while (slice_iters) {\n        debug_kernel_timeout_check(debug_start_clock);\n        PRAGMA_UNROLL\n        for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n          debug_kernel_timeout_check(debug_start_clock);\n          if (slice_iters == 1) producer.load_channel();\n          producer.wait_stage(stage_id);\n          if constexpr (kNumStages == 2) {\n            producer.load_stage(stage_id, slice_iters > kNumStages);\n          } else {\n            producer.load_stage(stage_id + kNumStages - 1, slice_iters >= kNumStages);\n          }\n          slice_iters--;\n          if (!slice_iters) break;\n        }\n      }\n      if constexpr (Ctx::kIsIndexedGemm) producer.wait_math_epilogue();\n    }\n  } else {\n    constexpr uint32_t kPreferredMathThreadRegisters = TuningConfig::kNumMathThreads > 256 ? 96 : 232;\n    constexpr uint32_t kNumWarps = TuningConfig::kNumThreads / 32;\n    constexpr uint32_t kRegisterAllocationGranularityPerWarp = 256;\n    constexpr uint32_t kRegisterBudgetPerWarp =\n        (64 * 1024) / (kNumWarps * TuningConfig::kNumCtasPerSm) /\n        kRegisterAllocationGranularityPerWarp * kRegisterAllocationGranularityPerWarp;\n    constexpr uint32_t kRegisterBudgetPerCta = kRegisterBudgetPerWarp * kNumWarps;\n    constexpr uint32_t kLoadThreadRegisterUsage = TuningConfig::kNumLoadThreads * kLoadThreadRegisters;\n    constexpr uint32_t kRegistersAvailableForMath = kRegisterBudgetPerCta > kLoadThreadRegisterUsage ? kRegisterBudgetPerCta - kLoadThreadRegisterUsage : 0;\n    constexpr uint32_t kMathThreadRegisters = MIN(kPreferredMathThreadRegisters, MAX(24, kRegistersAvailableForMath / TuningConfig::kNumMathThreads / 8 * 8));\n    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(kMathThreadRegisters));\n\n    auto mainloop_arith = MainloopArithmetic();\n    auto epilogue_arith = EpilogueArithmetic();\n    auto mma = MMA(ctx, mainloop_arith);\n    auto epilogue = Epilogue(ctx, epilogue_arith);\n    auto consumer = ConsumerPipeline(ctx);\n    auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);\n\n    consumer.arrive(kNumStages);\n    if constexpr (kUseTwoStageReduceBarrier) consumer.arrive(kNumStages + 1);\n\n    while (scheduler.get_next_block()) {\n      debug_kernel_timeout_check(debug_start_clock);\n      mma.zero_accum();\n\n      uint32_t &slice_iters = scheduler.slice_iters;\n      epilogue.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset);\n      epilogue.set_streamk_state(scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);\n\n      consumer.wait_stage<true>(kNumStages);\n      s2r_pipe.load_stage_iter<true>(0, 0);\n      mma.transform_b(0, 0);\n\n      while (slice_iters) {\n        debug_kernel_timeout_check(debug_start_clock);\n        PRAGMA_UNROLL\n        for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n          debug_kernel_timeout_check(debug_start_clock);\n          PRAGMA_UNROLL\n          for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {\n            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);\n            mma.run(stage_id, warp_iter_id);\n            if (warp_iter_id == Ctx::kWarpIters - 2) {\n              consumer.arrive(stage_id);\n              if (slice_iters > 1) {\n                consumer.wait_stage((stage_id + 1) % kNumStages);\n              }\n            }\n            mma.transform_b(\n                (warp_iter_id + 1) % 2,\n                (warp_iter_id + 1) % Ctx::kWarpIters);\n          }\n\n          slice_iters--;\n          if (!slice_iters) break;\n        };\n      };\n\n      consumer.wait_channel();\n      s2r_pipe.load_channel(scheduler.slice_id);\n\n      if constexpr (kReduceOverlapLastStageOnly) consumer.arrive(kNumStages);\n      epilogue.call(mma.final_regs_c_as_ptr());\n      if constexpr (TuningConfig::kUseTmaC) tma_wait_store_group<0, true>();\n      if constexpr (kUseTwoStageReduceBarrier) consumer.arrive(kNumStages + 1);\n      if constexpr (!kReduceOverlapLastStageOnly) consumer.arrive(kNumStages);\n    }\n  }\n\n  __syncthreads();\n  if constexpr (TuningConfig::kMultiCastSizeA * TuningConfig::kMultiCastSizeB > 1) {\n    asm volatile("barrier.cluster.arrive;\\n");\n    asm volatile("barrier.cluster.wait;\\n");\n  }\n};\n', 'LICENSE': '                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      "License" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n      "Licensor" shall mean the copyright owner or entity authorized by\n      the copyright owner that is granting the License.\n\n      "Legal Entity" shall mean the union of the acting entity and all\n      other entities that control, are controlled by, or are under common\n      control with that entity. For the purposes of this definition,\n      "control" means (i) the power, direct or indirect, to cause the\n      direction or management of such entity, whether by contract or\n      otherwise, or (ii) ownership of fifty percent (50%) or more of the\n      outstanding shares, or (iii) beneficial ownership of such entity.\n\n      "You" (or "Your") shall mean an individual or Legal Entity\n      exercising permissions granted by this License.\n\n      "Source" form shall mean the preferred form for making modifications,\n      including but not limited to software source code, documentation\n      source, and configuration files.\n\n      "Object" form shall mean any form resulting from mechanical\n      transformation or translation of a Source form, including but\n      not limited to compiled object code, generated documentation,\n      and conversions to other media types.\n\n      "Work" shall mean the work of authorship, whether in Source or\n      Object form, made available under the License, as indicated by a\n      copyright notice that is included in or attached to the work\n      (an example is provided in the Appendix below).\n\n      "Derivative Works" shall mean any work, whether in Source or Object\n      form, that is based on (or derived from) the Work and for which the\n      editorial revisions, annotations, elaborations, or other modifications\n      represent, as a whole, an original work of authorship. For the purposes\n      of this License, Derivative Works shall not include works that remain\n      separable from, or merely link (or bind by name) to the interfaces of,\n      the Work and Derivative Works thereof.\n\n      "Contribution" shall mean any work of authorship, including\n      the original version of the Work and any modifications or additions\n      to that Work or Derivative Works thereof, that is intentionally\n      submitted to Licensor for inclusion in the Work by the copyright owner\n      or by an individual or Legal Entity authorized to submit on behalf of\n      the copyright owner. For the purposes of this definition, "submitted"\n      means any form of electronic, verbal, or written communication sent\n      to the Licensor or its representatives, including but not limited to\n      communication on electronic mailing lists, source code control systems,\n      and issue tracking systems that are managed by, or on behalf of, the\n      Licensor for the purpose of discussing and improving the Work, but\n      excluding communication that is conspicuously marked or otherwise\n      designated in writing by the copyright owner as "Not a Contribution."\n\n      "Contributor" shall mean Licensor and any individual or Legal Entity\n      on behalf of whom a Contribution has been received by Licensor and\n      subsequently incorporated within the Work.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n      publicly display, publicly perform, sublicense, and distribute the\n      Work and such Derivative Works in Source or Object form.\n\n   3. Grant of Patent License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      (except as stated in this section) patent license to make, have made,\n      use, offer to sell, sell, import, and otherwise transfer the Work,\n      where such license applies only to those patent claims licensable\n      by such Contributor that are necessarily infringed by their\n      Contribution(s) alone or by combination of their Contribution(s)\n      with the Work to which such Contribution(s) was submitted. If You\n      institute patent litigation against any entity (including a\n      cross-claim or counterclaim in a lawsuit) alleging that the Work\n      or a Contribution incorporated within the Work constitutes direct\n      or contributory patent infringement, then any patent licenses\n      granted to You under this License for that Work shall terminate\n      as of the date such litigation is filed.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n      Work or Derivative Works thereof in any medium, with or without\n      modifications, and in Source or Object form, provided that You\n      meet the following conditions:\n\n      (a) You must give any other recipients of the Work or\n          Derivative Works a copy of this License; and\n\n      (b) You must cause any modified files to carry prominent notices\n          stating that You changed the files; and\n\n      (c) You must retain, in the Source form of any Derivative Works\n          that You distribute, all copyright, patent, trademark, and\n          attribution notices from the Source form of the Work,\n          excluding those notices that do not pertain to any part of\n          the Derivative Works; and\n\n      (d) If the Work includes a "NOTICE" text file as part of its\n          distribution, then any Derivative Works that You distribute must\n          include a readable copy of the attribution notices contained\n          within such NOTICE file, excluding those notices that do not\n          pertain to any part of the Derivative Works, in at least one\n          of the following places: within a NOTICE text file distributed\n          as part of the Derivative Works; within the Source form or\n          documentation, if provided along with the Derivative Works; or,\n          within a display generated by the Derivative Works, if and\n          wherever such third-party notices normally appear. The contents\n          of the NOTICE file are for informational purposes only and\n          do not modify the License. You may add Your own attribution\n          notices within Derivative Works that You distribute, alongside\n          or as an addendum to the NOTICE text from the Work, provided\n          that such additional attribution notices cannot be construed\n          as modifying the License.\n\n      You may add Your own copyright statement to Your modifications and\n      may provide additional or different license terms and conditions\n      for use, reproduction, or distribution of Your modifications, or\n      for any such Derivative Works as a whole, provided Your use,\n      reproduction, and distribution of the Work otherwise complies with\n      the conditions stated in this License.\n\n   5. Submission of Contributions. Unless You explicitly state otherwise,\n      any Contribution intentionally submitted for inclusion in the Work\n      by You to the Licensor shall be under the terms and conditions of\n      this License, without any additional terms or conditions.\n      Notwithstanding the above, nothing herein shall supersede or modify\n      the terms of any separate license agreement you may have executed\n      with Licensor regarding such Contributions.\n\n   6. Trademarks. This License does not grant permission to use the trade\n      names, trademarks, service marks, or product names of the Licensor,\n      except as required for reasonable and customary use in describing the\n      origin of the Work and reproducing the content of the NOTICE file.\n\n   7. Disclaimer of Warranty. Unless required by applicable law or\n      agreed to in writing, Licensor provides the Work (and each\n      Contributor provides its Contributions) on an "AS IS" BASIS,\n      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or\n      implied, including, without limitation, any warranties or conditions\n      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A\n      PARTICULAR PURPOSE. You are solely responsible for determining the\n      appropriateness of using or redistributing the Work and assume any\n      risks associated with Your exercise of permissions under this License.\n\n   8. Limitation of Liability. In no event and under no legal theory,\n      whether in tort (including negligence), contract, or otherwise,\n      unless required by applicable law (such as deliberate and grossly\n      negligent acts) or agreed to in writing, shall any Contributor be\n      liable to You for damages, including any direct, indirect, special,\n      incidental, or consequential damages of any character arising as a\n      result of this License or out of the use or inability to use the\n      Work (including but not limited to damages for loss of goodwill,\n      work stoppage, computer failure or malfunction, or any and all\n      other commercial damages or losses), even if such Contributor\n      has been advised of the possibility of such damages.\n\n   9. Accepting Warranty or Additional Liability. While redistributing\n      the Work or Derivative Works thereof, You may choose to offer,\n      and charge a fee for, acceptance of support, warranty, indemnity,\n      or other liability obligations and/or rights consistent with this\n      License. However, in accepting such obligations, You may act only\n      on Your own behalf and on Your sole responsibility, not on behalf\n      of any other Contributor, and only if You agree to indemnify,\n      defend, and hold each Contributor harmless for any liability\n      incurred by, or claims asserted against, such Contributor by reason\n      of your accepting any such warranty or additional liability.\n\n   END OF TERMS AND CONDITIONS\n\n   APPENDIX: How to apply the Apache License to your work.\n\n      To apply the Apache License to your work, attach the following\n      boilerplate notice, with the fields enclosed by brackets "[]"\n      replaced with your own identifying information. (Don\'t include\n      the brackets!)  The text should be enclosed in the appropriate\n      comment syntax for the file format. We also recommend that a\n      file or class name and description of purpose be included on the\n      same "printed page" as the copyright notice for easier\n      identification within third-party archives.\n\n   Copyright [yyyy] [name of copyright owner]\n\n   Licensed under the Apache License, Version 2.0 (the "License");\n   you may not use this file except in compliance with the License.\n   You may obtain a copy of the License at\n\n       http://www.apache.org/licenses/LICENSE-2.0\n\n   Unless required by applicable law or agreed to in writing, software\n   distributed under the License is distributed on an "AS IS" BASIS,\n   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n   See the License for the specific language governing permissions and\n   limitations under the License.\n\n'}

# A private Humming 0.1.12 scheduler fixes per-expert FP32 global-scale loads.
# Its math threads must read expert_ids before the loader-only early return.
# Installed modules and their sources remain untouched.
import json
from humming.kernel.humming import HummingKernel
from humming import ops as _humming_ops


class _OpenKHummingKernel(HummingKernel):
    _instances = {}
    _id2kernel = {}
    _str2kernel_cache = {}

    def prepare(self):
        digest = hashlib.sha256(repr(_OPENK_HUMMING_HEADERS).encode()).hexdigest()[:16]
        root = Path(tempfile.gettempdir()) / ('openk_humming_' + digest)
        root.mkdir(exist_ok=True)
        for name, contents in _OPENK_HUMMING_HEADERS.items():
            (root / name).write_text(contents)
        self.code = self.code.replace('#include <humming/kernel/humming_ws.cuh>',
            '#include "' + str(root / 'openk_humming_ws.cuh') + '"')
        super().prepare()


def _private_humming_forward(config, inputs, *, openk_configs, **kw):
    kw.pop('compute_config', None)
    kw.pop('tuning_config', None)
    return _humming_ops.launch_kernel(configs=openk_configs, inputs=inputs, **kw)


_humming_original_prepare = _humming_prepare

def _humming_prepare(weights):
    state = _humming_original_prepare(weights)
    tuning = dict(block_shape=(32,256,128), warp_shape=(32,32,64),
        use_stream_k=True, num_stages=4, num_ctas_per_sm=1, use_warp_spec=True,
        use_mbarrier=True, use_tma=True, use_tma_a=False, use_tma_c=False,
        use_tma_as=False)
    for bank in state['humming'].values():
        config = json.loads(bank['config'].to_str())
        kernel = _OpenKHummingKernel(**(config | dict(gemm_type='indexed',
            use_f16_accum=False) | tuning))
        bank['tensors']['openk_configs'] = torch.tensor([0, 1 << 30, kernel.kernel_id, 0],
            dtype=torch.int64, device='cpu')
        bank['kernel'] = kernel
    return state


humming_forward = _private_humming_forward


# Indexed MMA derived from Novita Labs Chord 6199d44a; original license retained.

_INDEXED_HEADERS = {'humming/scheduler.cuh': "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n\ntemplate <\n    class SharedStorage,\n    class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass Scheduler {\nprivate:\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr uint32_t kNBlocks = ProblemShape::N / BlockShape::N;\n  static constexpr uint32_t kKBlocks = ProblemShape::K / BlockShape::K;\n\n  // Data-parallel iteration state: whole-K blocks handed out round-robin.\n  uint32_t dp_mn_iters;\n  uint32_t dp_mn_next_index;\n  uint32_t dp_mn_total_iters;\n\n  // Stream-K iteration state: a flat run of mnk (mn-tile x k-block) iterations\n  // split evenly across CTAs, so one output tile's K dimension is shared.\n  uint32_t mn_blocks;\n  uint32_t mnk_blocks;\n  uint32_t streamk_mnk_total_iters;\n  uint32_t streamk_mnk_iters;\n  uint32_t streamk_mnk_next_index;\n\n  const uint32_t *sorted_ids;\n  const uint32_t *expert_ids;\n  uint32_t top_k;\n\npublic:\n  // Stream-K geometry the FP32 fixup uses to locate the partials of a tile:\n  // CTA c owns mnk iterations [base + c * iters, base + (c + 1) * iters).\n  uint32_t streamk_base = 0;\n  uint32_t streamk_iters_per_cta = 0;\n  uint32_t streamk_mn_index = 0;\n\n  SharedStorage &smem;\n  uint32_t expert_id;\n  uint32_t m_block_id;\n  uint32_t n_block_id;\n  uint32_t k_block_id;\n  uint32_t slice_iters;\n\n  // Stream-K reduction bookkeeping consumed by the epilogue.  slice_count==1 is\n  // the data-parallel fast path (one CTA owns the whole tile, plain write).\n  uint32_t slice_count;\n  uint32_t slice_id;\n  uint32_t locks_offset;\n\n  CUDA_INLINE\n  Scheduler(\n      SharedStorage &smem,\n      uint32_t top_k,\n      const uint32_t *sorted_ids,\n      const uint32_t *expert_ids,\n      const uint32_t *num_tokens_padded)\n      : smem(smem),\n        sorted_ids(sorted_ids),\n        expert_ids(expert_ids),\n        top_k(top_k) {\n    const uint32_t m_blocks =\n        CEIL_DIV(num_tokens_padded[0], BlockShape::M);\n    mn_blocks = m_blocks * kNBlocks;\n    mnk_blocks = mn_blocks * kKBlocks;\n\n    if constexpr (kUseStreamK) {\n      // Peel off a tail of mn-tiles for K-splitting; the rest stay data\n      // parallel.  When the tail is a small fraction of the grid, fold in one\n      // more grid's worth so each stream-K CTA still gets a useful slice.\n      uint32_t streamk_mn_blocks = mn_blocks;\n      if (mn_blocks > gridDim.x) {\n        streamk_mn_blocks = mn_blocks % gridDim.x;\n        if (streamk_mn_blocks && streamk_mn_blocks * 10 <= gridDim.x) {\n          streamk_mn_blocks += gridDim.x;\n        }\n      }\n\n      dp_mn_iters = (mn_blocks - streamk_mn_blocks) / gridDim.x;\n\n      const uint32_t streamk_mnk_blocks = streamk_mn_blocks * kKBlocks;\n      streamk_mnk_total_iters = CEIL_DIV(streamk_mnk_blocks, gridDim.x);\n      streamk_base = gridDim.x * dp_mn_iters * kKBlocks;\n      streamk_iters_per_cta = streamk_mnk_total_iters;\n      streamk_mnk_next_index =\n          streamk_base + streamk_mnk_total_iters * blockIdx.x;\n\n      if (streamk_mnk_next_index >= mnk_blocks) {\n        streamk_mnk_iters = 0;\n      } else {\n        streamk_mnk_iters = mnk_blocks - streamk_mnk_next_index;\n        if (streamk_mnk_iters > streamk_mnk_total_iters) {\n          streamk_mnk_iters = streamk_mnk_total_iters;\n        }\n      }\n    } else {\n      dp_mn_iters = mn_blocks / gridDim.x;\n      if (blockIdx.x < mn_blocks % gridDim.x) ++dp_mn_iters;\n    }\n\n    dp_mn_total_iters = dp_mn_iters;\n    slice_count = 1;\n    slice_id = 0;\n    if (dp_mn_iters) dp_mn_next_index = blockIdx.x;\n  }\n\n  CUDA_INLINE\n  bool get_next_block() {\n    bool has_next_block = false;\n    if (dp_mn_iters) {\n      // Data-parallel tile: one CTA computes the whole K in one pass.\n      slice_iters = kKBlocks;\n      m_block_id = dp_mn_next_index / kNBlocks;\n      n_block_id = dp_mn_next_index % kNBlocks;\n      k_block_id = 0;\n      slice_count = 1;\n      slice_id = 0;\n      dp_mn_next_index += gridDim.x;\n      --dp_mn_iters;\n      has_next_block = true;\n    } else if constexpr (kUseStreamK) {\n      has_next_block = get_streamk_next_block();\n    }\n\n    if (has_next_block) load_routing_block();\n    return has_next_block;\n  }\n\nprivate:\n  CUDA_INLINE\n  bool get_streamk_next_block() {\n    if (!streamk_mnk_iters) return false;\n\n    streamk_mn_index = streamk_mnk_next_index / kKBlocks;\n    m_block_id = streamk_mn_index / kNBlocks;\n    n_block_id = streamk_mn_index % kNBlocks;\n    k_block_id = streamk_mnk_next_index - streamk_mn_index * kKBlocks;\n\n    // Run from k_block_id to the end of this tile's K, but no further than the\n    // even share this CTA was handed.\n    slice_iters = kKBlocks - k_block_id;\n    if (slice_iters > streamk_mnk_iters) slice_iters = streamk_mnk_iters;\n\n    streamk_mnk_iters -= slice_iters;\n    streamk_mnk_next_index += slice_iters;\n\n    // How many CTAs cover this tile, and which one this is.  The flip makes\n    // slice_id==0 the segment that plain-writes C (the others accumulate).\n    if (k_block_id == 0) {\n      slice_id = 0;\n      slice_count = CEIL_DIV(kKBlocks - slice_iters, streamk_mnk_total_iters) + 1;\n    } else {\n      slice_id = k_block_id / streamk_mnk_total_iters;\n      const uint32_t slice_first_block_iters =\n          k_block_id - slice_id * streamk_mnk_total_iters;\n      slice_count = CEIL_DIV(kKBlocks - slice_first_block_iters, streamk_mnk_total_iters);\n      if (slice_first_block_iters) {\n        ++slice_id;\n        ++slice_count;\n      }\n    }\n    slice_id = slice_count - 1 - slice_id;\n\n    // One lock word per stream-K tile, indexed past the data-parallel tiles.\n    locks_offset = streamk_mn_index - dp_mn_total_iters * gridDim.x;\n    return true;\n  }\n\n  CUDA_INLINE\n  void load_routing_block() {\n    expert_id = expert_ids[m_block_id];\n\n    const uint32_t *global = sorted_ids + m_block_id * BlockShape::M;\n    cp_async_load_1d<BlockShape::M / 4, kNumThreads>(\n        reinterpret_cast<const int4 *>(global),\n        reinterpret_cast<int4 *>(smem.wr_row_index));\n    cp_async_commit_group();\n    cp_async_wait_group<0>();\n    __syncthreads();\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < CEIL_DIV(BlockShape::M, kNumThreads); ++i) {\n      const uint32_t index = kNumThreads * i + threadIdx.x;\n      if (index < BlockShape::M) {\n        smem.rd_row_index[index] = smem.wr_row_index[index] / top_k;\n      }\n    }\n    __syncthreads();\n  }\n};\n", 'humming/kernel/humming.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/scheduler.cuh>\n#include <humming/utils/base.cuh>\n#include <humming/utils/storage.cuh>\n\n#include <humming/arith/mainloop_arith.cuh>\n\n#include <humming/epilogue/pipeline.cuh>\n#include <humming/memory/g2s_pipeline.cuh>\n#include <humming/memory/s2r_pipeline.cuh>\n#include <humming/mma/wgmma.cuh>\n#include <humming/mma/wmma.cuh>\n\n#include <type_traits>\n\n\ntemplate <\n    class MmaOpClass,\n    class ProblemShape, class BlockShape, class WarpShape,\n    class TuningConfig>\n__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(\n    const void *A,\n    const void *B,\n    void *C,\n    const void *BS,\n    const float *GS,\n    const uint32_t *sorted_ids_ptr,\n    const uint32_t *expert_ids_ptr,\n    const uint32_t *num_tokens_padded_ptr,\n    int *locks,\n    float *streamk_ws,\n    uint32_t shape_m,\n    uint32_t top_k) {\n\n  constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using Storage = SharedStorage<BlockShape, WarpShape, TuningConfig>;\n  using Scheduler = Scheduler<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using ProducerPipeline = ProducerPipeline<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using Consumer = ConsumerPipeline<TuningConfig>;\n  using Arithmetic = MainloopArithmetic<WarpShape>;\n  using MmaSync = WMMA<\n      MmaOpClass, Storage, Arithmetic,\n      WarpShape, TuningConfig>;\n  using WarpGroupMma = WGMMA<\n      MmaOpClass, Storage, Arithmetic,\n      BlockShape, WarpShape>;\n  using Mma = std::conditional_t<\n      MmaOpClass::kUseWgmma, WarpGroupMma, MmaSync>;\n  using Epilogue = EpiloguePipeline<\n      MmaOpClass, Storage, ProblemShape, BlockShape, WarpShape,\n      TuningConfig>;\n  using S2RMemoryPipeline = S2RMemoryPipeline<\n      Storage, Mma, BlockShape, WarpShape, TuningConfig>;\n\n  extern __shared__ int4 shared_memory[];\n  auto &smem = *reinterpret_cast<Storage *>(shared_memory);\n\n  auto scheduler = Scheduler(\n      smem, top_k, sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr);\n  auto mainloop_arith = Arithmetic();\n  auto mma = Mma(smem, mainloop_arith);\n  auto epilogue = Epilogue(smem, C, shape_m, top_k, locks, streamk_ws);\n  auto producer = ProducerPipeline(smem, A, B, BS, shape_m);\n  auto consumer = Consumer();\n  auto s2r_pipe = S2RMemoryPipeline(smem, mma);\n\n  __syncthreads();\n\n  while (scheduler.get_next_block()) {\n    mma.zero_accum();\n    __syncthreads();\n\n    uint32_t &slice_iters = scheduler.slice_iters;\n    // A stream-K segment starts partway into K; a data-parallel block has\n    // k_block_id == 0 and covers the whole reduction.\n    producer.seek(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);\n    epilogue.seek(scheduler.n_block_id);\n    epilogue.expert_scale=GS[scheduler.expert_id];\n    epilogue.set_streamk_state(\n        scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);\n    if constexpr (TuningConfig::kUseStreamK && TuningConfig::kStreamKFp32) {\n      epilogue.set_streamk_geometry(\n          scheduler.k_block_id, scheduler.streamk_mn_index * (ProblemShape::K / BlockShape::K),\n          scheduler.streamk_base, scheduler.streamk_iters_per_cta);\n    }\n\n    // swap-AB: count populated 8-token mma-N tiles of this m-block. Tokens are\n    // front-packed per expert with sentinel >= shape_m*top_k, so tile j is all\n    // padding iff its first token wr_row_index[8j] is the sentinel. Feeds the\n    // semi-static run() guard (see wmma.cuh): bounds j>=1 tiles to the populated\n    // count so 1-tile blocks stay correct, while j=0 always runs.\n    uint32_t num_token_tiles = 0;\n    if constexpr (Mma::kSwapAb) {\n      const uint32_t output_shape_m = shape_m * top_k;\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < Mma::kNumBColTiles; j++) {\n        if (smem.wr_row_index[MmaOpClass::MmaShape::N * j] < output_shape_m) {\n          num_token_tiles = j + 1;\n        }\n      }\n    }\n\n    producer.load_stage(0);\n    PRAGMA_UNROLL\n    for (uint32_t stage_id = 1; stage_id < MAX(kNumStages - 1, 2); stage_id++) {\n      producer.load_stage(stage_id, stage_id < slice_iters);\n    };\n\n    consumer.wait_stage();\n    s2r_pipe.load_stage_iter(0, 0);\n    mma.transform_b(0);\n\n    while (slice_iters) {\n      PRAGMA_UNROLL\n      for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n        constexpr uint32_t kPartMmaShapeK = 16;\n        constexpr uint32_t warp_k_iters = WarpShape::K / kPartMmaShapeK;\n\n        PRAGMA_UNROLL\n        for (uint32_t warp_k_iter_id = 0; warp_k_iter_id < warp_k_iters; warp_k_iter_id++) {\n          s2r_pipe.load_stage_iter(stage_id, warp_k_iter_id + 1);\n          mma.run(stage_id, warp_k_iter_id, num_token_tiles);\n          if (warp_k_iter_id == warp_k_iters - 2) {\n            if constexpr (kNumStages == 2) {\n              __syncthreads();\n              if (slice_iters > 1) consumer.wait_stage();\n              producer.load_stage(stage_id, slice_iters > kNumStages);\n            } else {\n              producer.load_stage(stage_id + kNumStages - 1, slice_iters >= kNumStages);\n              if (slice_iters > 1) consumer.wait_stage();\n            }\n          }\n\n          mma.transform_b((warp_k_iter_id + 1) % 2);\n        }\n\n        slice_iters--;\n        if (!slice_iters) break;\n      };\n    };\n\n    __syncthreads();\n    epilogue.call(mma.final_regs_c_as_ptr());\n  }\n};\n', 'humming/kernel/repack.cuh': "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\nCUDA_INLINE void pack_w4a16_fragment(\n    const uint32_t *input, uint32_t *output, uint32_t interleave_mode) {\n  auto interleaved_index = [](uint32_t index) {\n    return (index % 4) * 2 + index / 4;\n  };\n\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < 4; ++i) {\n    PRAGMA_UNROLL\n    for (uint32_t bit = 0; bit < 4; ++bit) {\n      uint32_t packed = 0;\n      PRAGMA_UNROLL\n      for (uint32_t k = 0; k < 8; ++k) {\n        const uint32_t permuted_k = interleaved_index(k);\n        const uint32_t low_source =\n            interleave_mode % 2 == 0 ? k : permuted_k;\n        const uint32_t high_source =\n            interleave_mode / 2 == 0 ? k : permuted_k;\n        const uint32_t base = i * 32 + bit * 8;\n        packed |= (input[base + low_source] & 0x7) << (k * 4);\n        packed |= (input[base + high_source] & 0x8) << (k * 4);\n      }\n      output[i * 4 + bit] = packed;\n    }\n  }\n}\n\n\ntemplate <bool kPackedInput>\nCUDA_INLINE uint32_t load_uint4(const uint32_t *row, uint32_t index) {\n  if constexpr (kPackedInput) {\n    return (row[index / 8] >> ((index % 8) * 4)) & 0xF;\n  }\n  return row[index];\n}\n\n\n// One layout serves both MMA families: mma.sync reads each word's nibble pairs\n// as its B fragment (and swap-AB as its A fragment), and WGMMA scatters them\n// into its register-A fragment order while dequantizing (see mma/wgmma.cuh).\ntemplate <bool kPackedInput>\n__global__ void repack_w4a16(\n    const uint32_t *input, uint32_t *output,\n    uint32_t shape_n, uint32_t shape_k,\n    uint32_t padded_shape_n, uint32_t padded_shape_k,\n    uint32_t interleave_mode) {\n  constexpr uint32_t kInputBits = kPackedInput ? 4 : 32;\n  constexpr uint32_t kSmemStride = 64 * kInputBits / 32;\n  const uint32_t gmem_stride = shape_k * kInputBits / 32;\n\n  static_assert(kSmemStride == 8 || kSmemStride == 64);\n  assert(padded_shape_n % 64 == 0);\n  // K % 32 is the BF16-activation packing requirement; it also covers the\n  // padded_shape_k % 16 == 0 the output-row arithmetic below needs.\n  assert(padded_shape_k % 32 == 0);\n  assert(blockDim.x == 32);\n\n  __shared__ uint32_t smem[64][kSmemStride];\n  uint32_t *smem_flat = reinterpret_cast<uint32_t *>(smem);\n  constexpr uint32_t kLoadIterations = sizeof(smem) / sizeof(uint32_t) / 32;\n\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < kLoadIterations; ++i) {\n    const uint32_t smem_offset = i * 32 + threadIdx.x;\n    const uint32_t row = smem_offset / kSmemStride + blockIdx.x * 64;\n    const uint32_t col =\n        smem_offset % kSmemStride + blockIdx.y * kSmemStride;\n    const uint64_t gmem_offset =\n        row * gmem_stride + col +\n        blockIdx.z * static_cast<uint64_t>(gmem_stride) * shape_n;\n    smem_flat[smem_offset] =\n        row < shape_n && col < gmem_stride ? input[gmem_offset] : 0;\n  }\n  __syncthreads();\n\n  // One repack tile covers 64 output rows by 16 logical K values.\n  uint32_t fragment[4][1][4][2][2][2];\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < 8; ++i) {\n    const uint32_t row = i * 8 + threadIdx.x / 4;\n    const uint32_t *smem_row = smem[row];\n    PRAGMA_UNROLL\n    for (uint32_t j = 0; j < 8; ++j) {\n      PRAGMA_UNROLL\n      for (uint32_t k = 0; k < 2; ++k) {\n        const uint32_t index = j * 8 + (threadIdx.x % 4) * 2 + k;\n        const uint32_t value = load_uint4<kPackedInput>(smem_row, index);\n        const uint32_t i1 = j / 2;\n        const uint32_t i3 = (i * 8) % 64 / 16;\n        const uint32_t i4 = i % 2;\n        const uint32_t i5 = j % 2;\n        fragment[i1][0][i3][i4][i5][k] = value;\n      }\n    }\n  }\n\n  uint32_t packed[16];\n  pack_w4a16_fragment(\n      reinterpret_cast<const uint32_t *>(fragment), packed, interleave_mode);\n\n  const uint32_t output_stride = padded_shape_n * 2;\n  const uint32_t output_col_base = blockIdx.x * 128;\n  const uint32_t output_rows = gridDim.z * padded_shape_k / 16;\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < 4; ++i) {\n    const uint32_t row = blockIdx.y * 4 + blockIdx.z * padded_shape_k / 16 + i;\n    if (row >= output_rows) continue;\n    PRAGMA_UNROLL\n    for (uint32_t k = 0; k < 4; ++k) {\n      const uint32_t col = output_col_base + threadIdx.x * 4 + k;\n      output[row * output_stride + col] = packed[i * 4 + k];\n    }\n  }\n}\n", 'humming/mma/wmma.cuh': "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class MmaOpClass_, class SharedStorage, class ArithClass,\n    class WarpShape,\n    class TuningConfig>\nstruct WMMA {\npublic:\n  static constexpr uint32_t kPartMmaShapeK = 16;\n\n  // swap-AB: weights fill mma.sync operand A (M=16=n_out), activations fill\n  // operand B (N=tokens). The PTX m16n8k16 is symmetric so only which data\n  // lands in a[]/b[] (and the regs_c orientation) changes — see the emitter in\n  // chord_kernels/operator/config/mma.py.\n  static constexpr bool kSwapAb = TuningConfig::kSwapAb;\n\n  using MmaOpClass = MmaOpClass_;\n  using MmaShape = typename MmaOpClass::MmaShape;\n\n  // Non-swap (default):\n  //   regs_a = activations [M tokens], regs_b = weights [N n_out].\n  // Swap:\n  //   regs_a = weights, tiled by n_out on mma-M (WarpShape::N / 16 tiles);\n  //   regs_b = activations, tiled by tokens on mma-N (WarpShape::M / 8 tiles);\n  //   regs_c is n_out-major (mirror of WGMMA): [n_out tiles][token tiles].\n  static constexpr uint32_t kNumARowTiles =\n      kSwapAb ? MAX(WarpShape::N / MmaShape::M, 1u) : MAX(WarpShape::M / MmaShape::M, 1u);\n  static constexpr uint32_t kNumBColTiles =\n      kSwapAb ? MAX(WarpShape::M / MmaShape::N, 1u) : MAX(WarpShape::N / MmaShape::N, 1u);\n  static constexpr uint32_t kNumCRowTiles = kNumARowTiles;\n  static constexpr uint32_t kNumCColTiles = kNumBColTiles;\n\n  ArithClass &arith;\n  typename MmaOpClass::ARegisters regs_a[2][kNumARowTiles][kPartMmaShapeK / MmaShape::K];\n  uint32_t regs_qb[2][4];\n  typename MmaOpClass::BRegisters regs_b[2][kNumBColTiles][kPartMmaShapeK / MmaShape::K];\n  typename MmaOpClass::CRegisters regs_c[kNumCRowTiles][kNumCColTiles];\n\n  CUDA_INLINE\n  WMMA(SharedStorage &smem, ArithClass &arith)\n      : arith(arith) { (void)smem; }\n\n  CUDA_INLINE\n  void zero_accum() {\n    uint32_t *regs_c_ptr = regs_c_as_ptr();\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {\n      regs_c_ptr[i] = 0;\n    };\n  };\n\n  CUDA_INLINE\n  void transform_b(uint32_t buffer_id) {\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < WarpShape::N / 16; i++) {\n      if constexpr (kSwapAb) {\n        // swap-AB: dequant n_out-block i directly into A-frag M-tile i.\n        uint32_t *regs_a_ptr = reinterpret_cast<uint32_t *>(regs_a[buffer_id][i]);\n        arith.dequant_uint4_bf16_and_apply_group_bs_on_a(\n            regs_qb[buffer_id], regs_a_ptr, i, buffer_id);\n      } else {\n        uint32_t *regs_b_ptr =\n            reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);\n        arith.dequant_uint4_bf16_and_apply_group_bs_on_b(\n            regs_qb[buffer_id], regs_b_ptr, i, buffer_id);\n      }\n    };\n  };\n\n  CUDA_INLINE\n  void run(uint32_t stage_id, uint32_t iter_id, uint32_t num_token_tiles = 0) {\n    (void)stage_id;\n    uint32_t buffer_id = iter_id % 2;\n    if constexpr (kSwapAb) {\n      // Weight (dequanted once in transform_b) stays in regs_a; iterate it over\n      // the token mma-N tiles. num_token_tiles is this m-block's populated\n      // 8-token tile count (counted in humming.cuh); 0 means run all tiles.\n      //\n      // Semi-static schedule: j=0 is unconditional because every m-block holds\n      // at least one populated tile, which gives ptxas a predicate-free anchor\n      // to schedule the guarded j>=1 tiles around. Padding rows are masked\n      // again in the epilogue via the wr_row_index sentinel.\n      const uint32_t jmax = num_token_tiles ? num_token_tiles : kNumBColTiles;\n      for (uint32_t k = 0; k < kPartMmaShapeK / MmaShape::K; k++) {\n        PRAGMA_UNROLL\n        for (uint32_t j = 0; j < kNumBColTiles; j++) {\n          if (j != 0 && j >= jmax) continue;\n          PRAGMA_UNROLL\n          for (uint32_t m = 0; m < kNumARowTiles; m++) {\n            MmaOpClass::fma(\n                regs_a[buffer_id][m][k], regs_b[buffer_id][j][k],\n                regs_c[m][j], regs_c[m][j]);\n          }\n        }\n      }\n    } else {\n      PRAGMA_UNROLL\n      for (uint32_t k = 0; k < kPartMmaShapeK / MmaShape::K; k++) {\n        PRAGMA_UNROLL\n        for (uint32_t j = 0; j < kNumBColTiles; j++) {\n          PRAGMA_UNROLL\n          for (uint32_t m = 0; m < kNumARowTiles; m++) {\n            MmaOpClass::fma(\n                regs_a[buffer_id][m][k], regs_b[buffer_id][j][k],\n                regs_c[m][j], regs_c[m][j]);\n          }\n        }\n      }\n    }\n  };\n\n  CUDA_INLINE uint32_t *regs_a_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_a[buffer_id]);\n  };\n\n  CUDA_INLINE uint32_t *regs_qb_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_qb[buffer_id]);\n  };\n\n  // Per-buffer B-frag pointer (used by the swap-AB activation s2r read).\n  CUDA_INLINE uint32_t *regs_b_buf_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_b[buffer_id]);\n  };\n\n  CUDA_INLINE uint32_t *regs_c_as_ptr() {\n    return reinterpret_cast<uint32_t *>(regs_c);\n  };\n\n  CUDA_INLINE uint32_t *final_regs_c_as_ptr() {\n    return regs_c_as_ptr();\n  };\n};\n", 'humming/mma/wgmma.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/datatype/dequant.cuh>\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/wgmma.cuh>\n\n#include <cstddef>\n\n\nCUDA_INLINE uint64_t make_wgmma_smem_desc(uint32_t addr) {\n  constexpr uint64_t desc_base = (uint64_t{1} << 62) | (uint64_t{64} << 32);\n\n  uint64_t desc = desc_base;\n  reinterpret_cast<uint32_t *>(&desc)[0] = (addr >> 4);\n\n  return desc;\n};\n\n\ntemplate <\n    class MmaOpClass_, class SharedStorage, class ArithClass,\n    class BlockShape, class WarpShape>\nstruct WGMMA {\npublic:\n  using MmaOpClass = MmaOpClass_;\n  using MmaShape = typename MmaOpClass::MmaShape;\n\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n  static constexpr uint32_t K_WARPS = BlockShape::K / WarpShape::K;\n  static constexpr uint32_t kSwizzleBytes = 128;\n\n  // WGMMA never uses the swap-AB token-tile schedule.  Both members are still\n  // required by the shared mainloop\'s `if constexpr (MMA::kSwapAb ...)`.\n  static constexpr bool kSwapAb = false;\n  static constexpr uint32_t kNumBColTiles = 1;\n\n  static_assert(BlockShape::K >= 64);\n\n  SharedStorage &smem;\n  ArithClass &arith;\n  uint32_t regs_qb[2][4];\n  typename MmaOpClass::BRegisters regs_b[2][WarpShape::N * 4 / MmaShape::N][kPartMmaShapeK / MmaShape::K];\n  typename MmaOpClass::CRegisters regs_c[WarpShape::N * 4 / MmaShape::N][WarpShape::M / MmaShape::M];\n  uint32_t smem_offset = 0;\n\n  CUDA_INLINE\n  WGMMA(SharedStorage &smem, ArithClass &arith)\n      : smem(smem), arith(arith) {\n    uint32_t warp_id = threadIdx.x / 32;\n    uint32_t m_warp_id = warp_id / N_WARPS % M_WARPS;\n    uint32_t k_warp_id = warp_id / (N_WARPS * M_WARPS);\n\n    constexpr uint32_t kSwizzleSizeK = 64;\n    static_assert(kSwizzleSizeK >= WarpShape::K);\n\n    const uint32_t row_offset = M_WARPS > 1 ? WarpShape::M * m_warp_id : 0;\n    const uint32_t col_offset = K_WARPS > 1 ? WarpShape::K * k_warp_id : 0;\n\n    smem_offset = row_offset * (kSwizzleBytes / 16);\n    smem_offset += (col_offset % kSwizzleSizeK) / 8;\n    smem_offset += (col_offset / kSwizzleSizeK) * (BlockShape::M * kSwizzleBytes / 16);\n    smem_offset = smem_offset * sizeof(int4);\n  }\n\n  CUDA_INLINE\n  void zero_accum() {\n    uint32_t *regs_c_ptr = regs_c_as_ptr();\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {\n      regs_c_ptr[i] = 0;\n    };\n  };\n\n  CUDA_INLINE\n  void transform_b(uint32_t buffer_id) {\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < WarpShape::N / (MmaShape::N / 4); i++) {\n      uint32_t *regs_b_ptr =\n          reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 64 / MmaShape::N]);\n      // The weight is in the MMA layout, whose nibble pairs come in mma.sync\n      // B-fragment order (row r k-lo, r k-hi, r+8 k-lo, r+8 k-hi).  WGMMA\'s\n      // register operand A wants (r k-lo, r+8 k-lo, r k-hi, r+8 k-hi), so the\n      // dequant reads the pairs in that order: only shift immediates change,\n      // and the math stays the single-rounding RN((w - 8) * bs).  Upstream\n      // Humming swaps the middle registers after dequant instead; folding the\n      // permutation into the extraction keeps ptxas\' schedule unchanged.\n      dequant_uint4_to_bf16</*kWgmmaOrder=*/true>(regs_qb[buffer_id], regs_b_ptr, i);\n      arith.apply_group_scale_on_b(regs_b_ptr, i, buffer_id);\n    };\n  };\n\n  CUDA_INLINE\n  void run(uint32_t stage_id, uint32_t iter_id, uint32_t num_token_tiles = 0) {\n    static_assert(WarpShape::M == MmaShape::M);\n    (void)num_token_tiles;\n    uint32_t buffer_id = iter_id % 2;\n\n    const uint32_t smem_base = cast_smem_ptr_to_uint(&smem);\n\n    PRAGMA_UNROLL\n    for (uint32_t k = 0; k < kPartMmaShapeK / MmaShape::K; k++) {\n      uint32_t smem_addr = smem_base + offsetof(SharedStorage, stages) + stage_id * sizeof(typename SharedStorage::StageStorage);\n      smem_addr += (iter_id * 2 + k) * sizeof(int4) + smem_offset;\n      uint64_t desc = make_wgmma_smem_desc(smem_addr);\n\n      constexpr uint32_t kNumIters = WarpShape::N / (MmaShape::N / 4);\n\n      wgmma_fence();\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < kNumIters; j++) {\n        MmaOpClass::fma(\n            desc, regs_b[buffer_id][j][k], regs_c[j][0], true);\n      }\n      wgmma_commit();\n      // regs_b is double-buffered and regs_c is only read by the epilogue, so\n      // keeping one group in flight overlaps WGMMA with the next load/dequant.\n      wgmma_wait<1>();\n    }\n  };\n\n  CUDA_INLINE uint32_t *regs_qb_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_qb[buffer_id]);\n  };\n\n  CUDA_INLINE uint32_t *regs_c_as_ptr() {\n    return reinterpret_cast<uint32_t *>(regs_c);\n  };\n\n  CUDA_INLINE uint32_t *final_regs_c_as_ptr() {\n    // Drain the group left in flight before the epilogue reads the accumulator.\n    wgmma_wait<0>();\n    // The wait has no register operands, so without a fence the compiler may\n    // move accumulator reads above it (CUTLASS\'s warpgroup_fence_operand).\n    float *regs_c_ptr = reinterpret_cast<float *>(regs_c);\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < sizeof(regs_c) / sizeof(float); i++) {\n      asm volatile("" : "+f"(regs_c_ptr[i])::"memory");\n    }\n    return regs_c_as_ptr();\n  };\n};\n', 'humming/epilogue/pipeline.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/epilogue/gmem_writer.cuh>\n#include <humming/epilogue/smem_reducer.cuh>\n#include <humming/epilogue/smem_writer.cuh>\n#include <humming/utils/ptx/barrier.cuh>\n\n\ntemplate <\n    class MmaOpClass, class SharedStorage,\n    class ProblemShape, class BlockShape, class WarpShape,\n    class TuningConfig>\nclass EpiloguePipeline {\nprivate:\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  static constexpr bool kStreamKFp32 = TuningConfig::kStreamKFp32;\n\n  using SmemReducer =\n      EpilogueSmemReducer<MmaOpClass, BlockShape, WarpShape, TuningConfig>;\n  using SmemWriter = EpilogueSmemWriter<\n      SharedStorage, MmaOpClass, BlockShape, WarpShape, TuningConfig>;\n  using GmemWriter = EpilogueGmemWriter<\n      SharedStorage, ProblemShape, BlockShape, TuningConfig>;\n\n  // FP32 stream-K workspace: one tile of floats per stream-K tile, laid out\n  // [register][thread] so every CTA sharing a tile (same kernel, same thread ->\n  // element mapping) reads back exactly the floats it would have held.\n  // The reducer writes into the union of the stage ring and `reduce`.\n  static_assert(SmemReducer::kSmemInt4s * sizeof(int4) <=\n                    MAX(sizeof(SharedStorage::stages), sizeof(SharedStorage::reduce)),\n                "the split-K reduction does not fit the epilogue buffer");\n\n  static constexpr uint32_t kTileElems = BlockShape::M * BlockShape::N;\n  static_assert(\n      !kStreamKFp32 ||\n          SmemWriter::kNumCRegs * SmemWriter::kNumRegThreads == kTileElems,\n      "FP32 stream-K expects the reduced accumulators to cover the tile once");\n\npublic:\n  float expert_scale=1.0f;\n  SmemReducer smem_reducer;\n  SmemWriter smem_writer;\n  GmemWriter gmem_writer;\n\n  // Per-tile stream-K state.  slice_count==1 is the data-parallel fast path.\n  int *locks = nullptr;\n  float *streamk_ws = nullptr;\n  uint32_t slice_count = 1;\n  uint32_t slice_id = 0;\n  uint32_t locks_offset = 0;\n\n  CUDA_INLINE\n  EpiloguePipeline(\n      SharedStorage &smem, void *output_ptr,\n      uint32_t output_shape_m, uint32_t top_k, int *locks, float *streamk_ws)\n      : smem_reducer(smem.reduce),\n        smem_writer(smem.reduce),\n        gmem_writer(smem.reduce, output_ptr, smem, output_shape_m, top_k),\n        locks(locks),\n        streamk_ws(streamk_ws) {\n    sync_math_threads();\n  }\n\n  CUDA_INLINE\n  void set_streamk_state(\n      uint32_t slice_count_, uint32_t slice_id_, uint32_t locks_offset_) {\n    slice_count = slice_count_;\n    slice_id = slice_id_;\n    locks_offset = locks_offset_;\n    gmem_writer.set_streamk_state(slice_count_, slice_id_);\n  }\n\n  CUDA_INLINE\n  void call(uint32_t *regs_c_ptr) {\n    sync_math_threads();\n    if constexpr (BlockShape::K > WarpShape::K) {\n      smem_reducer.reduce(regs_c_ptr);\n    }\n    if constexpr (kUseStreamK && kStreamKFp32) {\n      // Sum the slices\' FP32 partials in the workspace in slice order, so the\n      // tile is rounded to BF16 once and the result is deterministic.  Only\n      // the last slice goes on to write C.\n      if (slice_count > 1 && !reduce_fp32_partial(regs_c_ptr)) return;\n    }\n    if (threadIdx.x < SmemWriter::kNumRegThreads) {\n      float *values=reinterpret_cast<float*>(regs_c_ptr);\n      PRAGMA_UNROLL\n      for (uint32_t i=0;i<SmemWriter::kNumCRegs;++i) values[i]*=expert_scale;\n    }\n    smem_writer.write(regs_c_ptr);\n    sync_math_threads();\n    // Serialize the CTAs sharing this output tile: acquire before writing,\n    // release after, so each segment\'s partial lands in a defined order.\n    if constexpr (kUseStreamK && !kStreamKFp32) {\n      if (slice_count > 1) acquire_gmem_barrier();\n    }\n    gmem_writer.write();\n    if constexpr (kUseStreamK && !kStreamKFp32) {\n      if (slice_count > 1) release_gmem_barrier();\n    }\n    sync_math_threads();\n  }\n\n  // Stream-K geometry for the FP32 fixup (see reduce_fp32_partial).\n  uint32_t k_block_id = 0;\n  uint32_t tile_mnk_begin = 0;\n  uint32_t streamk_base = 0;\n  uint32_t streamk_iters_per_cta = 0;\n\n  CUDA_INLINE\n  void set_streamk_geometry(\n      uint32_t k_block_id_, uint32_t tile_mnk_begin_, uint32_t streamk_base_,\n      uint32_t streamk_iters_per_cta_) {\n    k_block_id = k_block_id_;\n    tile_mnk_begin = tile_mnk_begin_;\n    streamk_base = streamk_base_;\n    streamk_iters_per_cta = streamk_iters_per_cta_;\n  }\n\n  // Only segments that start mid-tile (k_block_id != 0) store a partial, and a\n  // CTA has at most one: its first segment.  Every later segment starts at\n  // k = 0, so one workspace tile per CTA suffices.\n  CUDA_INLINE\n  float *partial_slot(uint32_t cta) {\n    return streamk_ws + cta * kTileElems;\n  }\n\n  // FP32 fixup.  Every segment but the k = 0 one stores its FP32 partial to\n  // its slot and bumps the tile\'s lock, without waiting.  The k = 0 segment\n  // (the last segment of its CTA, so normally the last to finish) waits until\n  // the other slice_count - 1 have arrived, then adds their partials to its\n  // own in CTA order: one fixed summation order, one BF16 rounding.  Returns\n  // true on the CTA that goes on to write the tile.  Slots are read only after\n  // being written in the same launch, so the workspace needs no zeroing; the\n  // lock returns to 0.\n  CUDA_INLINE\n  bool reduce_fp32_partial(uint32_t *regs_c_ptr) {\n    float *regs = reinterpret_cast<float *>(regs_c_ptr);\n    const bool active = threadIdx.x < SmemWriter::kNumRegThreads;\n    const uint32_t cta_first =\n        (tile_mnk_begin - streamk_base) / streamk_iters_per_cta;\n    if (k_block_id != 0) {\n      const uint32_t cta =\n          (tile_mnk_begin + k_block_id - streamk_base) / streamk_iters_per_cta;\n      if (active) {\n        float *slot = partial_slot(cta) + threadIdx.x;\n        PRAGMA_UNROLL\n        for (uint32_t i = 0; i < SmemWriter::kNumCRegs; i++) {\n          __stcg(slot + i * SmemWriter::kNumRegThreads, regs[i]);\n        }\n      }\n      barrier_release2(&locks[locks_offset], 1);\n      return false;\n    }\n    barrier_acquire(&locks[locks_offset], static_cast<int>(slice_count) - 1);\n    if (active) {\n      for (uint32_t c = cta_first + 1; c < cta_first + slice_count; c++) {\n        const float *slot = partial_slot(c) + threadIdx.x;\n        PRAGMA_UNROLL\n        for (uint32_t i = 0; i < SmemWriter::kNumCRegs; i++) {\n          regs[i] += __ldcg(slot + i * SmemWriter::kNumRegThreads);\n        }\n      }\n    }\n    if (threadIdx.x == 0) __stcg(&locks[locks_offset], 0);\n    return true;\n  }\n\n  CUDA_INLINE\n  void acquire_gmem_barrier() {\n    if (slice_count > 3) {\n      // Counter protocol: slice_id==0 passes immediately (count 0), the rest\n      // wait until it releases the lock negative.\n      const int count = slice_id == 0 ? 0 : -1;\n      barrier_acquire2(&locks[locks_offset], count);\n    } else {\n      // Serial chain: wait until it is this slice\'s turn.\n      barrier_acquire(&locks[locks_offset], slice_id);\n    }\n  }\n\n  CUDA_INLINE\n  void release_gmem_barrier() {\n    if (slice_count > 3) {\n      const int32_t val =\n          slice_id == 0 ? 1 - static_cast<int32_t>(slice_count) : 0;\n      barrier_release2(&locks[locks_offset], val);\n    } else {\n      barrier_release(&locks[locks_offset], slice_id == slice_count - 1);\n    }\n  }\n\n  CUDA_INLINE\n  void sync_math_threads() {\n    __syncthreads();\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t n_block_id) {\n    gmem_writer.seek(n_block_id);\n  }\n};\n', 'humming/epilogue/smem_reducer.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n#include <type_traits>\n\ntemplate <class MmaOpClass, class BlockShape, class WarpShape, class TuningConfig>\nclass EpilogueSmemReducer {\nprivate:\n  using MmaShape = typename MmaOpClass::MmaShape;\n\n  static constexpr bool kUseWgmma = MmaOpClass::kUseWgmma;\n  using CRegistersType = typename MmaOpClass::CRegisters;\n  using MMA_CRegistersArrayType = CRegistersType[MAX(WarpShape::M / MmaShape::M, 1)][MAX(WarpShape::N / MmaShape::N, 1)];\n  using WGMMA_CRegistersArrayType = CRegistersType[WarpShape::N * 4 / MmaShape::N][MAX(WarpShape::M / MmaShape::M, 1)];\n  using CRegistersArrayType = std::conditional_t<kUseWgmma, WGMMA_CRegistersArrayType, MMA_CRegistersArrayType>;\n\npublic:\n  int4 *smem_ptr;\n\n  CUDA_INLINE\n  EpilogueSmemReducer(int4 *smem_ptr)\n      : smem_ptr(smem_ptr) {}\n\n  // The accumulator is reduced in kNumChunks rounds of kChunkInt4s int4s each.\n  // A WGMMA warp-M of 16q+8 (56, 72, 88, ...) holds warp_m / 4 int4s, which\n  // q rounds do not divide evenly: the chunk rounds up and the last round\n  // skips the indices past the end, so every register is reduced.\n  static constexpr uint32_t kNumInt4s = sizeof(CRegistersArrayType) / 16;\n  static constexpr uint32_t kNumChunks = MAX(WarpShape::M / 16, 1);\n  static constexpr uint32_t kChunkInt4s = CEIL_DIV(kNumInt4s, kNumChunks);\n  static constexpr uint32_t kGroupNumWarps = BlockShape::K / WarpShape::K;\n  // int4s of shared memory reduce() touches; the caller checks it fits.\n  static constexpr uint32_t kSmemInt4s =\n      kGroupNumWarps / 2 * (TuningConfig::kNumThreads / 32 / kGroupNumWarps) * kChunkInt4s * 32;\n\n  CUDA_INLINE\n  void reduce(uint32_t *regs_ptr) {\n    constexpr uint32_t num_int4s_per_time = kChunkInt4s;\n    constexpr uint32_t group_num_warps = kGroupNumWarps;\n    constexpr uint32_t num_groups = TuningConfig::kNumThreads / 32 / group_num_warps;\n    uint32_t group_id = threadIdx.x / 32 % num_groups;\n    uint32_t group_warp_id = threadIdx.x / (32 * num_groups);\n    uint32_t laneid = threadIdx.x % 32;\n\n    using ReductionSmemType = int4[group_num_warps / 2][num_groups][num_int4s_per_time][32];\n    auto &smem_arr = *reinterpret_cast<ReductionSmemType *>(smem_ptr);\n\n    auto write_to_smem = [&](uint32_t buffer_id, uint32_t m) {\n      int4 *regs_int4_ptr = reinterpret_cast<int4 *>(regs_ptr) + m * num_int4s_per_time;\n\n      PRAGMA_UNROLL\n      for (uint32_t i = 0; i < num_int4s_per_time; i++) {\n        if (m * num_int4s_per_time + i < kNumInt4s) {\n          smem_arr[buffer_id][group_id][i][laneid] = regs_int4_ptr[i];\n        }\n      };\n    };\n\n    auto read_from_smem_and_reduce = [&](uint32_t buffer_id, uint32_t m) {\n      int4 *regs_int4_ptr = reinterpret_cast<int4 *>(regs_ptr) + m * num_int4s_per_time;\n\n      PRAGMA_UNROLL\n      for (uint32_t i = 0; i < num_int4s_per_time; i++) {\n        if (m * num_int4s_per_time + i >= kNumInt4s) continue;\n        int4 val = smem_arr[buffer_id][group_id][i][laneid];\n\n        float *sval_scalar_ptr = reinterpret_cast<float *>(&val);\n        float *regs_scalar_ptr = reinterpret_cast<float *>(regs_int4_ptr + i);\n\n        PRAGMA_UNROLL\n        for (uint32_t j = 0; j < 4; j++) {\n          regs_scalar_ptr[j] += sval_scalar_ptr[j];\n        }\n      };\n    };\n\n    PRAGMA_UNROLL\n    for (uint32_t m = 0; m < MAX(WarpShape::M / 16, 1); m++) {\n      PRAGMA_UNROLL\n      for (uint32_t i = 1; i < group_num_warps; i *= 2) {\n        uint32_t buffer_id = group_warp_id % (group_num_warps / (2 * i));\n        if (group_warp_id >= group_num_warps / i) {\n          __syncthreads();\n        } else if (group_warp_id >= group_num_warps / (2 * i)) {\n          write_to_smem(buffer_id, m);\n          __syncthreads();\n        } else {\n          __syncthreads();\n          read_from_smem_and_reduce(buffer_id, m);\n        };\n\n        __syncthreads();\n      };\n    };\n  };\n};\n', 'humming/epilogue/gmem_writer.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n\n#include <humming/utils/base.cuh>\n\n\n// Non-atomic add of two int4-packed BF16x2 registers.  Used on the serial-chain\n// stream-K path, where the lock already serializes the CTAs sharing a tile.\nCUDA_INLINE int4 reduce_add_bf162(int4 a, int4 b) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *bp = reinterpret_cast<__nv_bfloat162 *>(&b);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) ap[i] = __hadd2(ap[i], bp[i]);\n  return a;\n}\n\n// Atomic add of an int4-packed BF16x2 register into C.  Used on the counter\n// stream-K path, where CTAs accumulate concurrently.\nCUDA_INLINE void atomic_reduce_add_bf162(int4 a, int4 *dst) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *dp = reinterpret_cast<__nv_bfloat162 *>(dst);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) atomicAdd(&dp[i], ap[i]);\n}\n\n\ntemplate <\n    class SharedStorage, class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass EpilogueGmemWriter {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  // FP32 stream-K reduction: only the last slice reaches write(), with the\n  // whole tile already summed, so it always plain-stores.\n  static constexpr bool kStreamKFp32 = TuningConfig::kStreamKFp32;\n\npublic:\n  SharedStorage &smem;\n  int4 *smem_ptr;\n  int4 *gmem_ptr_raw;\n  int4 *gmem_ptr;\n  uint32_t output_shape_m;\n\n  // Stream-K state, set per output tile before write(); slice_count==1 is the\n  // data-parallel fast path (plain store, no reduction).\n  uint32_t slice_count = 1;\n  uint32_t slice_id = 0;\n\n  CUDA_INLINE\n  EpilogueGmemWriter(\n      int4 *smem_ptr, void *output_ptr, SharedStorage &smem,\n      uint32_t shape_m, uint32_t top_k)\n      : smem(smem),\n        smem_ptr(smem_ptr),\n        gmem_ptr_raw(reinterpret_cast<int4 *>(output_ptr)),\n        output_shape_m(shape_m * top_k) {}\n\n  CUDA_INLINE\n  void set_streamk_state(uint32_t slice_count_, uint32_t slice_id_) {\n    slice_count = slice_count_;\n    slice_id = slice_id_;\n  }\n\n  CUDA_INLINE\n  void write() {\n    constexpr uint32_t kTotalWriteInt4s =\n        BlockShape::M * BlockShape::N * 2 / 16;\n    constexpr bool kEvenIterations =\n        kTotalWriteInt4s % kNumThreads == 0;\n    constexpr uint32_t kIterations =\n        CEIL_DIV(kTotalWriteInt4s, kNumThreads);\n    constexpr uint32_t kOutputStride = ProblemShape::N / 8;\n    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kIterations; ++i) {\n      const uint32_t smem_offset = threadIdx.x + kNumThreads * i;\n      if (!kEvenIterations && i == kIterations - 1 &&\n          smem_offset >= kTotalWriteInt4s) {\n        continue;\n      }\n\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t smem_col = smem_offset % 8;\n      const uint32_t smem_col_swizzled =\n          smem_col ^ ((smem_row + smem_base) % 8);\n      const uint32_t smem_offset_swizzled =\n          smem_row * 8 + smem_col_swizzled;\n      const uint32_t routed_row = smem.wr_row_index[smem_row % BlockShape::M];\n      const uint32_t output_col =\n          smem_row / BlockShape::M * 8 + smem_col;\n\n      if (routed_row >= output_shape_m) continue;\n\n      const uint32_t output_offset = routed_row * kOutputStride + output_col;\n      const int4 val = smem_ptr[smem_offset_swizzled];\n      if (!kUseStreamK || kStreamKFp32 || slice_count == 1 || slice_id == 0) {\n        // Data-parallel, or the segment that initializes this tile: plain store.\n        gmem_ptr[output_offset] = val;\n      } else if (slice_count > 3) {\n        // Many segments accumulate concurrently under the counter protocol.\n        atomic_reduce_add_bf162(val, &gmem_ptr[output_offset]);\n      } else {\n        // Few segments run serially under the chain protocol, so a plain\n        // read-modify-write is safe and cheaper than an atomic.\n        gmem_ptr[output_offset] =\n            reduce_add_bf162(val, gmem_ptr[output_offset]);\n      }\n    }\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t n_block_id) {\n    gmem_ptr = gmem_ptr_raw + n_block_id * (BlockShape::N * 2 / 16);\n  }\n};\n', 'humming/epilogue/smem_writer.cuh': "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\n\n#include <cstddef>\n#include <type_traits>\n\n\nCUDA_INLINE void shlf_trans_mma_c(float2 &vals) {\n  uint32_t *vals_uint_ptr = reinterpret_cast<uint32_t *>(&vals);\n\n  uint32_t val;\n  uint32_t idx = (threadIdx.x / 4) % 2;\n  switch (idx) {\n    case 0: {\n      val = vals_uint_ptr[1];\n      break;\n    };\n    case 1: {\n      val = vals_uint_ptr[0];\n      break;\n    }\n  }\n\n  uint32_t swapped_val = __shfl_xor_sync(0xffffffff, val, 4);\n\n  switch (idx) {\n    case 0: {\n      vals_uint_ptr[1] = swapped_val;\n      break;\n    };\n    case 1: {\n      vals_uint_ptr[0] = swapped_val;\n      break;\n    }\n  }\n}\n\n\ntemplate <\n    class SharedStorage, class MmaOpClass,\n    class BlockShape, class WarpShape, class TuningConfig>\nclass EpilogueSmemWriter {\nprivate:\n  static constexpr bool kUseWgmma = MmaOpClass::kUseWgmma;\n  // swap-AB: regs_c is [n_out, token] (n_out-major), like the WGMMA path.\n  static constexpr bool kSwapAb = TuningConfig::kSwapAb;\n\n  using scalar_t2 = nv_bfloat162;\n  using MmaShape = typename MmaOpClass::MmaShape;\n  using CRegistersType = typename MmaOpClass::CRegisters;\n  using MMA_CRegistersArrayType = CRegistersType[MAX(WarpShape::M / MmaShape::M, 1)][MAX(WarpShape::N / MmaShape::N, 1)];\n  using WGMMA_CRegistersArrayType = CRegistersType[WarpShape::N * 4 / MmaShape::N][MAX(WarpShape::M / MmaShape::M, 1)];\n  // swap: n_out tiles (WarpShape::N/16) x token tiles (WarpShape::M/8).\n  using SWAP_CRegistersArrayType = CRegistersType[MAX(WarpShape::N / 16, 1)][MAX(WarpShape::M / 8, 1)];\n  using CRegistersArrayType = std::conditional_t<\n      kSwapAb, SWAP_CRegistersArrayType,\n      std::conditional_t<kUseWgmma, WGMMA_CRegistersArrayType, MMA_CRegistersArrayType>>;\n\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n  static constexpr uint32_t K_WARPS = BlockShape::K / WarpShape::K;\n\npublic:\n  // FP32 accumulator floats per thread, and how many threads hold the CTA's\n  // partial once the K-warps are reduced (write() ignores the rest).  The\n  // stream-K FP32 reduction exchanges exactly these registers.\n  static constexpr uint32_t kNumCRegs = sizeof(CRegistersArrayType) / sizeof(float);\n  static constexpr uint32_t kNumRegThreads = kNumThreads / K_WARPS;\n\n  int4 *smem_ptr;\n\n  CUDA_INLINE\n  EpilogueSmemWriter(int4 *smem_ptr)\n      : smem_ptr(smem_ptr) {}\n\n  CUDA_INLINE\n  void write(uint32_t *regs_ptr) {\n    if (threadIdx.x >= kNumThreads / K_WARPS) return;\n\n    auto &regs = *reinterpret_cast<CRegistersArrayType *>(regs_ptr);\n    scalar_t2 *smem_bf16_pair_ptr =\n        reinterpret_cast<scalar_t2 *>(smem_ptr);\n    uint32_t smem = offsetof(SharedStorage, reduce) / 128 % 8;\n    using PackTypeC = float2;\n\n    uint32_t laneid = threadIdx.x % 32;\n    uint32_t warpid = threadIdx.x / 32;\n    uint32_t warp_delta_row = (warpid / N_WARPS % M_WARPS) * WarpShape::M;\n    uint32_t n_warp_id = warpid % N_WARPS;\n    auto write_to_smem = [&](PackTypeC val, uint32_t row_8x8block, uint32_t col_8x8block) {\n      scalar_t2 val_bf16_pair;\n\n      if constexpr (kUseWgmma || kSwapAb) shlf_trans_mma_c(val);\n      val_bf16_pair = __float22bfloat162_rn(val);\n\n      if constexpr (!kUseWgmma && !kSwapAb) {\n        uint32_t sub_row = laneid / 4;\n        uint32_t row = warp_delta_row + 8 * row_8x8block + sub_row;\n        uint32_t col = col_8x8block * 4 + WarpShape::N / 2 * n_warp_id;\n\n        row = row + BlockShape::M * (col / 32);\n        col = ((col % 32 / 4) ^ ((sub_row + smem) % 8)) * 4 + laneid % 4;\n\n        uint32_t idx = row * 32 + col;\n        smem_bf16_pair_ptr[idx] = val_bf16_pair;\n      } else {\n        uint32_t sub_row = (laneid % 4) * 2 + (laneid % 8) / 4;\n        uint32_t row = warp_delta_row + 8 * col_8x8block + sub_row;\n\n        uint32_t count = (64 / WarpShape::N);\n        uint32_t col1 = ((n_warp_id % count * (8 / count) + row_8x8block) ^ ((sub_row + smem) % 8)) * 4 + laneid / 8;\n        uint32_t col2 = (n_warp_id / count) * (BlockShape::M * 64 / 2);\n        uint32_t idx = row * 32 + col1 + col2;\n        smem_bf16_pair_ptr[idx] = val_bf16_pair;\n      }\n    };\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < sizeof(regs) / sizeof(regs[0]); i++) {\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < sizeof(regs[0]) / sizeof(regs[0][0]); j++) {\n        auto part_regs = reinterpret_cast<PackTypeC *>(&regs[i][j]);\n        if constexpr (kSwapAb) {\n          // regs[i][j] = n_out-tile i (16 rows = two 8-blocks p) x token-tile j.\n          // C-frag float[4]: d0,d1 -> n_out row lane/4 (8-block p=0); d2,d3 ->\n          // row lane/4+8 (8-block p=1); both at token col (lane%4)*2 {+0,+1}.\n          // Feed write_to_smem(val, row_8x8block=2*i+p, col_8x8block=j) so the\n          // shared kUseWgmma formula transposes [n_out,token] -> [token,n_out].\n          PRAGMA_UNROLL\n          for (uint32_t p = 0; p < 2; p++) {\n            write_to_smem(part_regs[p], 2 * i + p, j);\n          }\n          continue;\n        }\n        constexpr uint32_t inner_m = (kUseWgmma ? (MmaShape::N / 4) : MmaShape::M) / 8;\n        constexpr uint32_t inner_n = sizeof(regs[0][0]) / sizeof(PackTypeC) / inner_m;\n\n        PRAGMA_UNROLL\n        for (uint32_t m = 0; m < inner_m; m++) {\n          PRAGMA_UNROLL\n          for (uint32_t n = 0; n < inner_n; n++) {\n            uint32_t row_index = i * inner_m + m;\n            uint32_t col_index = j * inner_n + n;\n            write_to_smem(part_regs[n * inner_m + m], row_index, col_index);\n          }\n        }\n      }\n    }\n  }\n};\n", 'humming/datatype/dequant.cuh': "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/math.cuh>\n\n\n// Each packed word holds four nibble pairs; pair p (shift 4p) is the two\n// adjacent-K values of the p-th (row-half, K-half) slot in mma.sync B-fragment\n// order: p = row-half * 2 + K-half.  ``kWgmmaOrder`` writes result[i] from\n// pair {0, 2, 1, 3}[i] instead, which is WGMMA's register-A order\n// (K-half * 2 + row-half).  Only the shift immediates differ, so both orders\n// cost the same instructions.\ntemplate <bool kWgmmaOrder = false>\nCUDA_INLINE void dequant_uint4_to_bf16(\n    const uint32_t *packed, uint32_t *result, uint32_t tile) {\n  constexpr uint32_t kBf16Base = 0x43004300;\n  // Codes are stored unsigned and re-centered at 8 -- giving the signed INT4\n  // range [-8, 7] -- before the BF16 group scale is applied.\n  constexpr uint32_t kBf16Center = 0x43084308;\n  constexpr uint32_t kNibbleMask = 0x000F000F;\n\n  const uint32_t values = packed[tile];\n  const nv_bfloat162 center =\n      *reinterpret_cast<const nv_bfloat162 *>(&kBf16Center);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < 4; ++i) {\n    const uint32_t slot = kWgmmaOrder ? (i % 2) * 2 + i / 2 : i;\n    const uint32_t shifted = values >> (4 * slot);\n    const uint32_t extracted = lop3_and_or(shifted, kNibbleMask, kBf16Base);\n    nv_bfloat162 pair = *reinterpret_cast<const nv_bfloat162 *>(&extracted);\n    pair = __hsub2(pair, center);\n    result[i] = *reinterpret_cast<uint32_t *>(&pair);\n  }\n}\n", 'humming/utils/base.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cstdint>\n#include <vector_types.h>\n\n\n#define MAX(a, b) ((a) > (b) ? (a) : (b))\n#define CEIL_DIV(a, b) ((a + b - 1) / (b))\n\n#define STR(x) #x\n#define PRAGMA_UNROLL _Pragma(STR(unroll))\n#define CUDA_INLINE __device__ __forceinline__\n\n\ntemplate <typename T>\nCUDA_INLINE uint32_t cast_smem_ptr_to_uint(T *smem_ptr) {\n  return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));\n};\n\ntemplate <int kBytes>\nstruct LoadTypeChooser;\n\ntemplate <>\nstruct LoadTypeChooser<8> {\n  using Type = uint2;\n};\n\ntemplate <>\nstruct LoadTypeChooser<16> {\n  using Type = uint4;\n};\n\ntemplate <uint32_t M_, uint32_t N_, uint32_t K_>\nstruct Shape {\n  static constexpr uint32_t M = M_;\n  static constexpr uint32_t N = N_;\n  static constexpr uint32_t K = K_;\n};\n', 'humming/utils/storage.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class BlockShape, class WarpShape,\n    class TuningConfig>\nstruct SharedStorage {\n  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n  static constexpr uint32_t kStageSizeA =\n      BlockShape::M * BlockShape::K / 8;\n  static constexpr uint32_t kStageSizeB =\n      BlockShape::K * BlockShape::N / 32;\n  static constexpr uint32_t kStageSizeBS =\n      CEIL_DIV(BlockShape::K, 16) * BlockShape::N / 8;\n\n  static constexpr uint32_t kMWarps = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t kKWarps = BlockShape::K / WarpShape::K;\n  static constexpr uint32_t kWarpReduceSize =\n      kMWarps * 16 * BlockShape::N * 32 / 128 * (kKWarps / 2);\n  static constexpr uint32_t kBlockOutputSize =\n      BlockShape::M * BlockShape::N / 8;\n\n  struct StageStorage {\n    alignas(128) int4 a[kStageSizeA];\n    alignas(128) int4 b[kStageSizeB];\n    alignas(128) int4 bs[kStageSizeBS];\n  };\n\n  union alignas(1024) {\n    StageStorage stages[kNumStages];\n    alignas(128) int4 reduce[MAX(kWarpReduceSize, kBlockOutputSize)];\n  };\n\n  uint32_t rd_row_index[BlockShape::M];\n  uint32_t wr_row_index[BlockShape::M];\n};\n', 'humming/memory/s2r_pipeline.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/memory/s2r_loader/loader_a.cuh>\n#include <humming/memory/s2r_loader/loader_b.cuh>\n#include <humming/memory/s2r_loader/loader_bs.cuh>\n\n\ntemplate <\n    class SharedStorage, class MMA,\n    class BlockShape, class WarpShape,\n    class TuningConfig>\nclass S2RMemoryPipeline {\nprivate:\n  static constexpr bool kUseWgmma = MMA::MmaOpClass::kUseWgmma;\n  static constexpr bool kSwapAb = TuningConfig::kSwapAb;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t kWarpItersK = WarpShape::K / kPartMmaShapeK;\n  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using MmaOpClass = typename MMA::MmaOpClass;\n  using LoaderA = S2RMemoryLoaderA<\n      SharedStorage, MmaOpClass, BlockShape, WarpShape>;\n  using LoaderB = S2RMemoryLoaderB<\n      BlockShape, WarpShape, TuningConfig>;\n  using LoaderBS = S2RMemoryLoaderBS<\n      MmaOpClass, BlockShape, WarpShape>;\n\npublic:\n  SharedStorage &smem;\n  MMA &mma;\n  LoaderA loader_a;\n  LoaderB loader_b;\n  LoaderBS loader_bs;\n\n  CUDA_INLINE\n  S2RMemoryPipeline(SharedStorage &smem, MMA &mma)\n      : smem(smem), mma(mma) {}\n\n  CUDA_INLINE void load_stage_iter(uint32_t stage_id, uint32_t iter_id) {\n    stage_id = (stage_id + iter_id / kWarpItersK) % kNumStages;\n    iter_id %= kWarpItersK;\n    const uint32_t buffer_id = iter_id % 2;\n\n    loader_b.load(\n        smem.stages[stage_id].b,\n        mma.regs_qb_as_ptr(buffer_id),\n        iter_id);\n    if constexpr (kSwapAb) {\n      loader_a.load_swap_act(\n          smem.stages[stage_id].a,\n          mma.regs_b_buf_as_ptr(buffer_id),\n          iter_id);\n    } else if constexpr (!kUseWgmma) {\n      loader_a.load(\n          smem.stages[stage_id].a,\n          mma.regs_a_as_ptr(buffer_id),\n          iter_id,\n          stage_id);\n    }\n    loader_bs.load(\n        smem.stages[stage_id].bs,\n        mma.arith.regs_bs_as_ptr(buffer_id),\n        iter_id);\n  }\n};\n', 'humming/memory/g2s_pipeline.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/memory/g2s_loader/loader_a.cuh>\n#include <humming/memory/g2s_loader/loader_b.cuh>\n#include <humming/memory/g2s_loader/loader_bs.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n\ntemplate <\n    class SharedStorage,\n    class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass ProducerPipeline {\nprivate:\n  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using LoaderA = G2SMemoryLoaderA<\n      SharedStorage, ProblemShape, BlockShape, TuningConfig>;\n  using LoaderB = G2SMemoryLoaderB<\n      ProblemShape, BlockShape, TuningConfig>;\n  using LoaderBS = G2SMemoryLoaderBS<\n      ProblemShape, BlockShape, TuningConfig>;\n\npublic:\n  SharedStorage &smem;\n  LoaderA loader_a;\n  LoaderB loader_b;\n  LoaderBS loader_bs;\n\n  CUDA_INLINE\n  ProducerPipeline(\n      SharedStorage &smem,\n      const void *ptr_a, const void *ptr_b, const void *ptr_bs,\n      uint32_t shape_m)\n      : smem(smem),\n        loader_a(ptr_a, smem, shape_m),\n        loader_b(ptr_b),\n        loader_bs(ptr_bs) {\n  }\n\n  CUDA_INLINE void load_stage(uint32_t stage_id, bool pred = true) {\n    stage_id %= kNumStages;\n    if (pred) {\n      loader_a.load(smem.stages[stage_id].a, stage_id);\n      loader_b.load(smem.stages[stage_id].b);\n      loader_bs.load(smem.stages[stage_id].bs);\n    }\n    cp_async_commit_group();\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id = 0) {\n    loader_a.seek(k_block_id);\n    loader_b.seek(expert_id, n_block_id, k_block_id);\n    loader_bs.seek(expert_id, n_block_id, k_block_id);\n  }\n};\n\n\ntemplate <class TuningConfig>\nclass ConsumerPipeline {\nprivate:\n  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\npublic:\n  CUDA_INLINE void wait_stage() {\n    cp_async_wait_group<kNumStages - 2>();\n    __syncthreads();\n  }\n};\n', 'humming/arith/mainloop_arith.cuh': '// Derived from inclusionAI/humming and novitalabs/chord (Apache-2.0).\n// OpenK: original NVFP4 bits, lossless scale metadata and FP32 epilogue scaling.\n#pragma once\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\ntemplate<int Pair>\n__device__ __forceinline__ uint32_t openk_expand(uint32_t w, uint32_t factor) {\n    uint32_t bits;\n    if constexpr (Pair == 0) bits = w & 0x81c081c0u;\n    if constexpr (Pair == 1) bits = (w << 3) & 0x81c081c0u;\n    if constexpr (Pair == 2) bits = (w << 6) & 0x81c081c0u;\n    if constexpr (Pair == 3) {\n        // Duplicate each upper source byte: the sign and low magnitude bit\n        // then share one shift and mask. This is the same eight source bits.\n        const uint32_t sign_low = __byte_perm(w, w, 0x3311) << 1;\n        bits = (sign_low & 0x80408040u) | ((w >> 3) & 0x01800180u);\n    }\n    uint32_t result;\n    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits),"r"(factor));\n    return result;\n}\ntemplate<class WarpShape> class MainloopArithmetic {\n public:\n  static constexpr uint32_t kNumScaleWords=MAX(WarpShape::N/8,8)/2;\n  uint32_t bs[2][kNumScaleWords];\n  CUDA_INLINE uint32_t *regs_bs_as_ptr(uint32_t id) {return bs[id];}\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_a(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    const uint32_t pair=bs[id][j];\n    // Express exact halfword broadcasts so ptxas can select HMUL2 operands.\n    uint32_t s0,s1;\n    asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"\n        : "=r"(s0),"=r"(s1) : "r"(pair));\n    out[0]=openk_expand<0>(qb[j],s0);\n    out[1]=openk_expand<1>(qb[j],s1);\n    out[2]=openk_expand<2>(qb[j],s0);\n    out[3]=openk_expand<3>(qb[j],s1);\n  }\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_b(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    uint32_t tmp[4];dequant_uint4_bf16_and_apply_group_bs_on_a(qb,tmp,j,id);\n    out[0]=tmp[0];out[1]=tmp[2];out[2]=tmp[1];out[3]=tmp[3];\n  }\n  CUDA_INLINE void apply_group_scale_on_b(uint32_t*,uint32_t,uint32_t) {}\n};\n', 'humming/utils/ptx/math.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\ntemplate <uint32_t lut>\nCUDA_INLINE uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {\n  uint32_t res;\n  asm volatile("lop3.b32 %0, %1, %2, %3, %4;\\n"\n               : "=r"(res)\n               : "r"(a), "r"(b), "r"(c), "n"(lut));\n  return res;\n};\n\nCUDA_INLINE uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {\n  return lop3<(0xF0 & 0xCC) | 0xAA>(a, b, c);\n};\n', 'humming/utils/ptx/cp_async.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\nCUDA_INLINE void cp_async_load(const int4 *gmem_ptr, int4 *smem_ptr) {\n  const uint32_t smem = cast_smem_ptr_to_uint(smem_ptr);\n  asm volatile(\n      "cp.async.cg.shared.global [%0], [%1], 16;\\n"\n      :\n      : "r"(smem), "l"(gmem_ptr)\n      : "memory");\n}\n\n\nCUDA_INLINE void cp_async_load_pred(\n    const int4 *gmem_ptr, int4 *smem_ptr, bool pred) {\n  const uint32_t smem = cast_smem_ptr_to_uint(smem_ptr);\n  asm volatile(\n      "{\\n"\n      "  .reg .pred p;\\n"\n      "  setp.ne.s32 p, %0, 0;\\n"\n      "  @p cp.async.cg.shared.global [%1], [%2], 16;\\n"\n      "}\\n"\n      :\n      : "r"(static_cast<uint32_t>(pred)), "r"(smem), "l"(gmem_ptr)\n      : "memory");\n}\n\n\ntemplate <\n    uint32_t kNumInt4s, uint32_t kNumThreads>\nCUDA_INLINE void cp_async_load_1d(\n    const int4 *gmem_ptr, int4 *smem_ptr) {\n  constexpr uint32_t kIterations = CEIL_DIV(kNumInt4s, kNumThreads);\n  const uint32_t thread_id = threadIdx.x;\n\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < kIterations; ++i) {\n    const uint32_t index = i * kNumThreads + thread_id;\n    if (kNumInt4s % kNumThreads == 0 ||\n        i != kIterations - 1 ||\n        index < kNumInt4s) {\n      cp_async_load(gmem_ptr + index, smem_ptr + index);\n    }\n  }\n}\n\n\ntemplate <\n    uint32_t kNumInt4s, uint32_t kNumThreads,\n    uint32_t kGmemStride, uint32_t kSmemStride>\nCUDA_INLINE void cp_async_load_2d(\n    const int4 *gmem_ptr, int4 *smem_ptr) {\n  static_assert(kNumInt4s % kSmemStride == 0);\n  const uint32_t thread_id = threadIdx.x;\n\n  if constexpr (\n      kSmemStride % kNumThreads == 0 ||\n      kNumInt4s < kSmemStride) {\n    constexpr uint32_t kLineIterations = kSmemStride / kNumThreads;\n    constexpr uint32_t kNumLines = kNumInt4s / kSmemStride;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kNumLines; ++i) {\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < kLineIterations; ++j) {\n        const uint32_t smem_offset =\n            (i * kLineIterations + j) * kNumThreads + thread_id;\n        const uint32_t gmem_offset =\n            i * kGmemStride + j * kNumThreads + thread_id;\n        cp_async_load(\n            gmem_ptr + gmem_offset,\n            smem_ptr + smem_offset);\n      }\n    }\n  } else {\n    constexpr uint32_t kIterations =\n        CEIL_DIV(kNumInt4s, kNumThreads);\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kIterations; ++i) {\n      const uint32_t smem_offset = i * kNumThreads + thread_id;\n      const uint32_t gmem_row = smem_offset / kSmemStride;\n      const uint32_t gmem_offset =\n          smem_offset + (kGmemStride - kSmemStride) * gmem_row;\n\n      if (kNumInt4s % kNumThreads == 0 ||\n          i != kIterations - 1) {\n        cp_async_load(\n            gmem_ptr + gmem_offset,\n            smem_ptr + smem_offset);\n      } else {\n        cp_async_load_pred(\n            gmem_ptr + gmem_offset,\n            smem_ptr + smem_offset,\n            smem_offset < kNumInt4s);\n      }\n    }\n  }\n}\n\n\nCUDA_INLINE void cp_async_commit_group() {\n  asm volatile("cp.async.commit_group;\\n");\n}\n\n\ntemplate <uint32_t N>\nCUDA_INLINE void cp_async_wait_group() {\n  asm volatile("cp.async.wait_group %0;\\n" ::"n"(N));\n}\n', 'humming/utils/ptx/shared.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\ntemplate <int count>\nCUDA_INLINE void ld_shared(const int4 *smem_ptr, int4 *regs_ptr) {\n  uint32_t *a = reinterpret_cast<uint32_t *>(regs_ptr);\n  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));\n  if constexpr (count == 4) {\n    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])\n                 : "r"(smem));\n  } else {\n    static_assert(count == 2, "ldmatrix count must be 2 or 4");\n    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"\n                 : "=r"(a[0]), "=r"(a[1])\n                 : "r"(smem));\n  }\n}\n', 'humming/utils/ptx/wgmma.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\nCUDA_INLINE void wgmma_fence() {\n  asm volatile("wgmma.fence.sync.aligned;\\n" ::\n                   : "memory");\n}\n\nCUDA_INLINE void wgmma_commit() {\n  asm volatile("wgmma.commit_group.sync.aligned;\\n" ::\n                   : "memory");\n}\n\ntemplate <uint32_t N>\nCUDA_INLINE void wgmma_wait() {\n  asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N)\n               : "memory");\n}\n', 'humming/utils/ptx/barrier.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n//\n// Global-memory barriers used by the stream-K epilogue to sequence the CTAs that\n// share one output tile.  Two protocols, selected by slice count:\n//\n//   * serial chain (slice_count <= 3): each CTA waits until the lock word equals\n//     its slice_id, adds its partial with a plain read-modify-write, then bumps\n//     the lock by one; the final slice resets the word to 0.  The lock enforces\n//     order, so the add need not be atomic.\n//\n//   * counter (slice_count > 3): the slice_id==0 CTA writes the tile and sets the\n//     lock negative to release the rest, which then accumulate concurrently with\n//     atomicAdd and bump the lock back toward 0.\n//\n// Both leave the lock at 0 when the tile is finished, so a zero-initialized lock\n// buffer can be reused across launches without a reset.  Uses ld.acquire + red /\n// st.cg + fence.acq_rel; no atom.cas.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\n// Every thread here is a math thread (no warp specialization), so sequencing the\n// stream-K slices needs nothing narrower than a full block barrier.\nCUDA_INLINE void sync_streamk_threads() {\n  __syncthreads();\n}\n\n// Serial-chain acquire: spin until the lock reaches this slice\'s turn.\nCUDA_INLINE void barrier_acquire(int *lock, int count) {\n  if (threadIdx.x == 0) {\n    int state = -1;\n    do {\n      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\\n"\n                   : "=r"(state)\n                   : "l"(lock));\n    } while (state != count);\n  }\n  sync_streamk_threads();\n}\n\n// Counter acquire: spin until the lock has been released (state <= count).\nCUDA_INLINE void barrier_acquire2(int *lock, int count) {\n  if (threadIdx.x == 0) {\n    int state = 1;\n    do {\n      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\\n"\n                   : "=r"(state)\n                   : "l"(lock));\n    } while (state > count);\n  }\n  sync_streamk_threads();\n}\n\n// Serial-chain release: bump the lock by one, or reset it to 0 on the last slice.\nCUDA_INLINE void barrier_release(int *lock, bool reset = false) {\n  sync_streamk_threads();\n  if (threadIdx.x == 0) {\n    if (reset) {\n      __stcg(&lock[0], 0);\n    } else {\n      int32_t val = 1;\n      asm volatile("fence.acq_rel.gpu;\\n");\n      asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\\n"\n                   :\n                   : "l"(lock), "r"(val));\n    }\n  }\n}\n\n// Counter release: slice_id==0 stores the lock negative (1 - slice_count) to\n// release the others; the rest add one, summing back to 0 when all have run.\nCUDA_INLINE void barrier_release2(int *lock, int32_t val) {\n  sync_streamk_threads();\n  if (threadIdx.x == 0) {\n    if (val < 0) {\n      asm volatile("fence.acq_rel.gpu;\\n");\n      __stcg(&lock[0], val);\n    } else {\n      int32_t val2 = 1;\n      asm volatile("fence.acq_rel.gpu;\\n");\n      asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\\n"\n                   :\n                   : "l"(lock), "r"(val2));\n    }\n  }\n}\n', 'humming/memory/g2s_loader/loader_bs.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// BF16 group-32 weight-scale loader for indexed W4A16.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n\ntemplate <\n    class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass G2SMemoryLoaderBS {\nprivate:\n  static constexpr uint32_t kGroupSize = 16;\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr uint32_t kSmemStride = BlockShape::N / 8;\n  static constexpr uint32_t kGmemStride = ProblemShape::N / 8;\n  static constexpr uint32_t kProblemNumGroups =\n      ProblemShape::K / kGroupSize;\n  static constexpr uint32_t kGmemExpertStride =\n      kGmemStride * kProblemNumGroups;\n  static constexpr uint32_t kNumGroups = BlockShape::K / kGroupSize;\n  static constexpr uint32_t kNumInt4s = kSmemStride * kNumGroups;\n\n  static_assert(ProblemShape::K % kGroupSize == 0);\n  static_assert(BlockShape::K % kGroupSize == 0);\n\npublic:\n  const int4 *gmem_ptr_raw;\n  const int4 *gmem_ptr;\n\n  CUDA_INLINE\n  explicit G2SMemoryLoaderBS(const void *ptr)\n      : gmem_ptr_raw(reinterpret_cast<const int4 *>(ptr)) {}\n\n  CUDA_INLINE void load(int4 *smem_ptr) {\n    cp_async_load_2d<\n        kNumInt4s, kNumThreads,\n        kGmemStride, kSmemStride>(\n        gmem_ptr, smem_ptr);\n    advance();\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id = 0) {\n    const uint32_t group_offset =\n        expert_id * kProblemNumGroups;\n    uint64_t gmem_offset =\n        static_cast<uint64_t>(group_offset) * kGmemStride +\n        n_block_id * kSmemStride;\n    // Skip the scale groups for the k-blocks before this stream-K segment.\n    gmem_offset += static_cast<uint64_t>(k_block_id) * kKBlockStride;\n    gmem_ptr = gmem_ptr_raw + gmem_offset;\n  }\n\nprivate:\n  static constexpr uint32_t kKBlockStride = kGmemStride * kNumGroups;\n\n  CUDA_INLINE\n  void advance() {\n    gmem_ptr += kKBlockStride;\n  }\n};\n', 'humming/memory/g2s_loader/loader_b.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// Indexed W4A16 packed-weight loader.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n\ntemplate <\n    class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass G2SMemoryLoaderB {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t kSmemStride = BlockShape::N / 2;\n  static constexpr uint32_t kGmemStride = ProblemShape::N / 2;\n  static constexpr uint32_t kGmemExpertStride =\n      ProblemShape::N * ProblemShape::K / 32;\n  static constexpr uint32_t kNumInt4s =\n      kSmemStride * BlockShape::K / kPartMmaShapeK;\n\npublic:\n  const int4 *gmem_ptr_raw;\n  const int4 *gmem_ptr;\n\n  CUDA_INLINE\n  explicit G2SMemoryLoaderB(const void *ptr)\n      : gmem_ptr_raw(reinterpret_cast<const int4 *>(ptr)) {}\n\n  CUDA_INLINE void load(int4 *smem_ptr) {\n    cp_async_load_2d<\n        kNumInt4s, kNumThreads,\n        kGmemStride, kSmemStride>(\n        gmem_ptr, smem_ptr);\n    advance();\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id = 0) {\n    uint64_t gmem_offset =\n        static_cast<uint64_t>(expert_id) * kGmemExpertStride;\n    gmem_offset += n_block_id * kSmemStride;\n    // A stream-K segment starts k_block_id blocks into the K reduction.\n    gmem_offset += static_cast<uint64_t>(k_block_id) * kKBlockStride;\n    gmem_ptr = gmem_ptr_raw + gmem_offset;\n  }\n\nprivate:\n  static constexpr uint32_t kKBlockStride =\n      kGmemStride * BlockShape::K / kPartMmaShapeK;\n\n  CUDA_INLINE\n  void advance() {\n    gmem_ptr += kKBlockStride;\n  }\n};\n', 'humming/memory/g2s_loader/loader_a.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// Indexed W4A16 activation loader.\n//\n// The indexed kernel always gathers BF16 activation rows through the routing\n// indices loaded by Scheduler, using the 128-byte shared-memory swizzle and\n// cp.async.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n#include <cstddef>\n\n\ntemplate <\n    class SharedStorage, class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass G2SMemoryLoaderA {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n\n  // BF16 activation tiles are always at least 64 columns wide (see the\n  // static_assert below), so the 128-byte swizzle is the only layout needed.\n  static constexpr uint32_t kSmemStride = BlockShape::K / 8;\n  static constexpr uint32_t kGmemStride = ProblemShape::K / 8;\n  static constexpr uint32_t kNumInt4s = kSmemStride * BlockShape::M;\n  static constexpr uint32_t kNumLoadIters = CEIL_DIV(kNumInt4s, kNumThreads);\n\n  static_assert(BlockShape::K >= 64);\n\npublic:\n  SharedStorage &smem;\n  const int4 *gmem_ptr_raw;\n  const int4 *gmem_ptr;\n\n  uint32_t shape_m;\n  uint32_t load_row_index[kNumLoadIters];\n\n  CUDA_INLINE\n  G2SMemoryLoaderA(const void *ptr, SharedStorage &smem, uint32_t shape_m)\n      : smem(smem),\n        gmem_ptr_raw(reinterpret_cast<const int4 *>(ptr)),\n        shape_m(shape_m) {}\n\n  CUDA_INLINE void load(int4 *smem_ptr, uint32_t stage_id) {\n    load_cp_async(smem_ptr, stage_id);\n    advance();\n  }\n\nprivate:\n  CUDA_INLINE\n  void load_cp_async(int4 *smem_ptr, uint32_t stage_id) {\n    const uint32_t smem_uint =\n        offsetof(SharedStorage, stages) +\n        stage_id * sizeof(typename SharedStorage::StageStorage);\n    const uint32_t smem_base = smem_uint / 128 % 8;\n    const uint32_t smem_swizzled_col =\n        (threadIdx.x % 8) ^ (((threadIdx.x % 64) / 8 + smem_base) % 8);\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kNumLoadIters; i++) {\n      const uint32_t smem_offset = i * kNumThreads + threadIdx.x;\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t smem_col = smem_offset % 8;\n      const uint32_t smem_swizzled_offset =\n          smem_row * 8 + smem_swizzled_col;\n\n      const uint32_t gmem_col = smem_row / BlockShape::M * 8 + smem_col;\n      const uint32_t gmem_row = load_row_index[i];\n      const uint32_t gmem_offset = gmem_row * kGmemStride + gmem_col;\n\n      const bool pred_load =\n          kNumInt4s % kNumThreads == 0 ||\n          i != kNumLoadIters - 1 ||\n          smem_offset < kNumInt4s;\n      const bool pred_row = gmem_row < shape_m;\n\n      cp_async_load_pred(\n          gmem_ptr + gmem_offset,\n          smem_ptr + smem_swizzled_offset,\n          pred_load && pred_row);\n    }\n  }\n\n  CUDA_INLINE\n  void advance() {\n    gmem_ptr += kSmemStride;\n  }\n\npublic:\n  CUDA_INLINE\n  void seek(uint32_t k_block_id = 0) {\n    // Data-parallel blocks start at K=0; a stream-K segment starts at its\n    // assigned k-block, offset by that many BlockShape::K columns.\n    gmem_ptr = gmem_ptr_raw + k_block_id * kSmemStride;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kNumLoadIters; i++) {\n      const uint32_t smem_offset = i * kNumThreads + threadIdx.x;\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t gmem_row = smem_row % BlockShape::M;\n      load_row_index[i] = smem.rd_row_index[gmem_row];\n    }\n  }\n};\n', 'humming/memory/s2r_loader/loader_bs.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// BF16 group-32 scale shared-memory to register loader.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class MmaOpClass,\n    class BlockShape, class WarpShape>\nclass S2RMemoryLoaderBS {\nprivate:\n  static constexpr uint32_t kGroupSize = 16;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n\n  // The packed scale permutation supplies two BF16 scales per 16 output\n  // columns.  WGMMA Warp-N 32 shares a mini-block between two warps, while\n  // MMA Warp-N 64 consumes it from one warp.\n  static constexpr uint32_t kNumScalesPerSubBlock = 2;\n  static constexpr uint32_t kNumScales = WarpShape::N / 8;\n  static constexpr uint32_t kNumBytesPerThread = kNumScales * 2;\n  static constexpr uint32_t kNumWarpsPerMiniBlock = 64 / WarpShape::N;\n  static constexpr uint32_t kLoadBytes = 16 / kNumWarpsPerMiniBlock;\n  using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;\n\n  static constexpr uint32_t kSmemStride = BlockShape::N / 8;\n  static constexpr uint32_t kSmemStrideLoadType =\n      kSmemStride * sizeof(int4) / sizeof(LoadType);\n\n  static_assert(WarpShape::N == 32 || WarpShape::N == 64);\n  static_assert(kNumBytesPerThread == sizeof(LoadType));\n  static_assert(MmaOpClass::kUseWgmma == (WarpShape::N == 32));\n\npublic:\n  CUDA_INLINE\n  void load(const int4 *smem_ptr, uint32_t *regs_ptr, int32_t iter_id) {\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t n_warp_id =\n        (warp_id % N_WARPS) / kNumWarpsPerMiniBlock;\n\n    constexpr uint32_t kWarpLoadDelta = 16 / kNumScalesPerSubBlock;\n    uint32_t source_index =\n        kWarpLoadDelta * kNumWarpsPerMiniBlock * n_warp_id;\n    source_index +=\n        (threadIdx.x % 32) / 4 * kNumWarpsPerMiniBlock +\n        warp_id % kNumWarpsPerMiniBlock;\n\n    const uint32_t k_index =\n        (warp_id / (M_WARPS * N_WARPS)) * WarpShape::K +\n        iter_id * kPartMmaShapeK;\n    source_index += (k_index / kGroupSize) * kSmemStrideLoadType;\n\n    const LoadType *source =\n        reinterpret_cast<const LoadType *>(smem_ptr);\n    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);\n    destination[0] = source[source_index];\n  }\n};\n', 'humming/memory/s2r_loader/loader_b.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// Packed INT4 shared-memory to register loader.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class BlockShape, class WarpShape,\n    class TuningConfig>\nclass S2RMemoryLoaderB {\nprivate:\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t kWarpItersK = WarpShape::K / kPartMmaShapeK;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n  static constexpr uint32_t K_WARPS = BlockShape::K / WarpShape::K;\n\n  // WGMMA uses Warp-N 32: pairs of warps each load half of one packed\n  // 16-byte weight fragment.  MMA uses Warp-N 64 and loads a full fragment.\n  static constexpr bool kLoadHalfFragment = WarpShape::N == 32;\n  static constexpr uint32_t kTrueNWarps =\n      kLoadHalfFragment ? N_WARPS / 2 : N_WARPS;\n  static constexpr uint32_t kSmemStride =\n      BlockShape::N * kPartMmaShapeK * 4 / 32 / 4;\n  static constexpr uint32_t kLoadBytes =\n      kLoadHalfFragment ? sizeof(uint2) : sizeof(uint4);\n  using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;\n\n  static_assert(WarpShape::N == 32 || WarpShape::N == 64);\n  static_assert(!kLoadHalfFragment || N_WARPS % 2 == 0);\n\npublic:\n  CUDA_INLINE\n  void load(const int4 *smem_ptr, uint32_t *regs_ptr, uint32_t iter_id) {\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t lane_id = threadIdx.x % 32;\n    uint32_t n_warp_id = warp_id % N_WARPS;\n    if constexpr (kLoadHalfFragment) n_warp_id /= 2;\n\n    uint32_t index = 32 * n_warp_id + lane_id;\n    if constexpr (K_WARPS > 1) {\n      const uint32_t k_warp_id =\n          threadIdx.x / (TuningConfig::kNumThreads / K_WARPS);\n      index +=\n          kTrueNWarps * 32 * kWarpItersK * k_warp_id;\n    }\n\n    const LoadType *source = reinterpret_cast<const LoadType *>(\n        smem_ptr + kSmemStride * iter_id);\n    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);\n    if constexpr (kLoadHalfFragment) {\n      destination[0] = source[index * 2 + warp_id % 2];\n    } else {\n      destination[0] = source[index];\n    }\n  }\n};\n', 'humming/memory/s2r_loader/loader_a.cuh': '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/shared.cuh>\n\n#include <cstddef>\n\n\ntemplate <\n    class SharedStorage, class MmaOpClass,\n    class BlockShape, class WarpShape>\nclass S2RMemoryLoaderA {\nprivate:\n  using MmaShape = typename MmaOpClass::MmaShape;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n  static constexpr uint32_t kWarpItersK = WarpShape::K / kPartMmaShapeK;\n\n  static_assert(BlockShape::K >= 64);\n\npublic:\n  CUDA_INLINE\n  void load(const int4 *smem_ptr, uint32_t *regs_ptr, uint32_t iter_id, uint32_t stage_id = 0) {\n    const uint32_t lane_id = threadIdx.x % 32;\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t m_iter_id = M_WARPS > 1 ? warp_id / N_WARPS % M_WARPS : 0;\n    const uint32_t k_warp_id = warp_id / (M_WARPS * N_WARPS);\n    uint32_t smem_uint = offsetof(SharedStorage, stages) + stage_id * sizeof(typename SharedStorage::StageStorage);\n    uint32_t smem_base = smem_uint / 128 % 8;\n\n    PRAGMA_UNROLL\n    for (uint32_t load_iter_id = 0; load_iter_id < CEIL_DIV(WarpShape::M, 16); load_iter_id++) {\n\n      uint32_t row = m_iter_id * (BlockShape::M / M_WARPS) + load_iter_id * 16;\n      uint32_t col = iter_id * 2 + k_warp_id * (kWarpItersK * 2);\n\n      if constexpr (MmaShape::M == 8) {\n        row += (lane_id / 16) * 8 + lane_id % 8;\n        col += (lane_id / 8) % 2;\n      } else {\n        row += lane_id % 16;\n        col += lane_id / 16;\n      }\n\n      if constexpr (BlockShape::K > 64) {\n        row = BlockShape::M * (col / 8) + row;\n        col = (col % 8) ^ ((row + smem_base) % 8);\n      } else {\n        static_assert(BlockShape::K == 64);\n        col = col ^ ((row + smem_base) % 8);\n      }\n\n      uint32_t a_sh_rd = row * 8 + col;\n\n      if ((load_iter_id == CEIL_DIV(WarpShape::M, 16) - 1) && WarpShape::M % 16 == 8) {\n        ld_shared<2>(smem_ptr + a_sh_rd, reinterpret_cast<int4 *>(regs_ptr) + load_iter_id);\n      } else {\n        ld_shared<4>(smem_ptr + a_sh_rd, reinterpret_cast<int4 *>(regs_ptr) + load_iter_id);\n      }\n    };\n  };\n\n  // swap-AB: read the activation tile (tokens, k) into mma.sync B-frag (tokens\n  // on N=8). ldmatrix.x2 (non-trans) over an 8x16 tile gives lane-ownership\n  // token=lane/4, k=(lane%4)*2 — exactly the B-frag layout. Reuses the same\n  // smem swizzle the g2s loader wrote. Only valid for the (BlockShape::K == 64)\n  // decode tile; static_assert guards other shapes.\n  CUDA_INLINE\n  void load_swap_act(const int4 *smem_ptr, uint32_t *regs_ptr, uint32_t iter_id) {\n    static_assert(BlockShape::K == 64,\n                  "swap-AB activation read only implemented for the 64-wide-K decode tile");\n    const uint32_t lane_id = threadIdx.x % 32;\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t k_warp_id = warp_id / (M_WARPS * N_WARPS);\n    uint32_t smem = cast_smem_ptr_to_uint(smem_ptr) / 128;\n\n    // lanes 0..15 address the two 8x8 matrices (k-block 0/1); lanes 16..31\n    // alias the same rows (ldmatrix.x2 only consumes the first 16 addresses).\n    uint32_t token = lane_id % 8;\n    uint32_t kblk = (lane_id / 8) % 2;  // 0 -> k[0,8), 1 -> k[8,16)\n    uint32_t col = iter_id * 2 + k_warp_id * (kWarpItersK * 2) + kblk;\n    // Tokens on mma-N=8: WarpShape::M tokens span WarpShape::M/8 tiles, each\n    // taking its own 8 token-rows [8t,8t+8) into B-frag tile t (2 uint32).\n    // block_m=8 fills one tile, block_m=16 both; either way the weight is\n    // dequanted once in transform_b and reused across the token tiles in run().\n    PRAGMA_UNROLL\n    for (uint32_t t = 0; t < MAX(WarpShape::M / MmaShape::N, 1u); t++) {\n      uint32_t row = token + t * MmaShape::N;\n      uint32_t col_sw = col ^ ((row + smem) % 8);\n      uint32_t a_sh_rd = row * 8 + col_sw;\n      ld_shared<2>(smem_ptr + a_sh_rd, reinterpret_cast<int4 *>(regs_ptr + t * 2));\n    }\n  };\n};\n', 'LICENSE': '                                 Apache License\n                           Version 2.0, January 2004\n                        http://www.apache.org/licenses/\n\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n\n   1. Definitions.\n\n      "License" shall mean the terms and conditions for use, reproduction,\n      and distribution as defined by Sections 1 through 9 of this document.\n\n      "Licensor" shall mean the copyright owner or entity authorized by\n      the copyright owner that is granting the License.\n\n      "Legal Entity" shall mean the union of the acting entity and all\n      other entities that control, are controlled by, or are under common\n      control with that entity. For the purposes of this definition,\n      "control" means (i) the power, direct or indirect, to cause the\n      direction or management of such entity, whether by contract or\n      otherwise, or (ii) ownership of fifty percent (50%) or more of the\n      outstanding shares, or (iii) beneficial ownership of such entity.\n\n      "You" (or "Your") shall mean an individual or Legal Entity\n      exercising permissions granted by this License.\n\n      "Source" form shall mean the preferred form for making modifications,\n      including but not limited to software source code, documentation\n      source, and configuration files.\n\n      "Object" form shall mean any form resulting from mechanical\n      transformation or translation of a Source form, including but\n      not limited to compiled object code, generated documentation,\n      and conversions to other media types.\n\n      "Work" shall mean the work of authorship, whether in Source or\n      Object form, made available under the License, as indicated by a\n      copyright notice that is included in or attached to the work\n      (an example is provided in the Appendix below).\n\n      "Derivative Works" shall mean any work, whether in Source or Object\n      form, that is based on (or derived from) the Work and for which the\n      editorial revisions, annotations, elaborations, or other modifications\n      represent, as a whole, an original work of authorship. For the purposes\n      of this License, Derivative Works shall not include works that remain\n      separable from, or merely link (or bind by name) to the interfaces of,\n      the Work and Derivative Works thereof.\n\n      "Contribution" shall mean any work of authorship, including\n      the original version of the Work and any modifications or additions\n      to that Work or Derivative Works thereof, that is intentionally\n      submitted to Licensor for inclusion in the Work by the copyright owner\n      or by an individual or Legal Entity authorized to submit on behalf of\n      the copyright owner. For the purposes of this definition, "submitted"\n      means any form of electronic, verbal, or written communication sent\n      to the Licensor or its representatives, including but not limited to\n      communication on electronic mailing lists, source code control systems,\n      and issue tracking systems that are managed by, or on behalf of, the\n      Licensor for the purpose of discussing and improving the Work, but\n      excluding communication that is conspicuously marked or otherwise\n      designated in writing by the copyright owner as "Not a Contribution."\n\n      "Contributor" shall mean Licensor and any individual or Legal Entity\n      on behalf of whom a Contribution has been received by Licensor and\n      subsequently incorporated within the Work.\n\n   2. Grant of Copyright License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      copyright license to reproduce, prepare Derivative Works of,\n      publicly display, publicly perform, sublicense, and distribute the\n      Work and such Derivative Works in Source or Object form.\n\n   3. Grant of Patent License. Subject to the terms and conditions of\n      this License, each Contributor hereby grants to You a perpetual,\n      worldwide, non-exclusive, no-charge, royalty-free, irrevocable\n      (except as stated in this section) patent license to make, have made,\n      use, offer to sell, sell, import, and otherwise transfer the Work,\n      where such license applies only to those patent claims licensable\n      by such Contributor that are necessarily infringed by their\n      Contribution(s) alone or by combination of their Contribution(s)\n      with the Work to which such Contribution(s) was submitted. If You\n      institute patent litigation against any entity (including a\n      cross-claim or counterclaim in a lawsuit) alleging that the Work\n      or a Contribution incorporated within the Work constitutes direct\n      or contributory patent infringement, then any patent licenses\n      granted to You under this License for that Work shall terminate\n      as of the date such litigation is filed.\n\n   4. Redistribution. You may reproduce and distribute copies of the\n      Work or Derivative Works thereof in any medium, with or without\n      modifications, and in Source or Object form, provided that You\n      meet the following conditions:\n\n      (a) You must give any other recipients of the Work or\n          Derivative Works a copy of this License; and\n\n      (b) You must cause any modified files to carry prominent notices\n          stating that You changed the files; and\n\n      (c) You must retain, in the Source form of any Derivative Works\n          that You distribute, all copyright, patent, trademark, and\n          attribution notices from the Source form of the Work,\n          excluding those notices that do not pertain to any part of\n          the Derivative Works; and\n\n      (d) If the Work includes a "NOTICE" text file as part of its\n          distribution, then any Derivative Works that You distribute must\n          include a readable copy of the attribution notices contained\n          within such NOTICE file, excluding those notices that do not\n          pertain to any part of the Derivative Works, in at least one\n          of the following places: within a NOTICE text file distributed\n          as part of the Derivative Works; within the Source form or\n          documentation, if provided along with the Derivative Works; or,\n          within a display generated by the Derivative Works, if and\n          wherever such third-party notices normally appear. The contents\n          of the NOTICE file are for informational purposes only and\n          do not modify the License. You may add Your own attribution\n          notices within Derivative Works that You distribute, alongside\n          or as an addendum to the NOTICE text from the Work, provided\n          that such additional attribution notices cannot be construed\n          as modifying the License.\n\n      You may add Your own copyright statement to Your modifications and\n      may provide additional or different license terms and conditions\n      for use, reproduction, or distribution of Your modifications, or\n      for any such Derivative Works as a whole, provided Your use,\n      reproduction, and distribution of the Work otherwise complies with\n      the conditions stated in this License.\n\n   5. Submission of Contributions. Unless You explicitly state otherwise,\n      any Contribution intentionally submitted for inclusion in the Work\n      by You to the Licensor shall be under the terms and conditions of\n      this License, without any additional terms or conditions.\n      Notwithstanding the above, nothing herein shall supersede or modify\n      the terms of any separate license agreement you may have executed\n      with Licensor regarding such Contributions.\n\n   6. Trademarks. This License does not grant permission to use the trade\n      names, trademarks, service marks, or product names of the Licensor,\n      except as required for reasonable and customary use in describing the\n      origin of the Work and reproducing the content of the NOTICE file.\n\n   7. Disclaimer of Warranty. Unless required by applicable law or\n      agreed to in writing, Licensor provides the Work (and each\n      Contributor provides its Contributions) on an "AS IS" BASIS,\n      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or\n      implied, including, without limitation, any warranties or conditions\n      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A\n      PARTICULAR PURPOSE. You are solely responsible for determining the\n      appropriateness of using or redistributing the Work and assume any\n      risks associated with Your exercise of permissions under this License.\n\n   8. Limitation of Liability. In no event and under no legal theory,\n      whether in tort (including negligence), contract, or otherwise,\n      unless required by applicable law (such as deliberate and grossly\n      negligent acts) or agreed to in writing, shall any Contributor be\n      liable to You for damages, including any direct, indirect, special,\n      incidental, or consequential damages of any character arising as a\n      result of this License or out of the use or inability to use the\n      Work (including but not limited to damages for loss of goodwill,\n      work stoppage, computer failure or malfunction, or any and all\n      other commercial damages or losses), even if such Contributor\n      has been advised of the possibility of such damages.\n\n   9. Accepting Warranty or Additional Liability. While redistributing\n      the Work or Derivative Works thereof, You may choose to offer,\n      and charge a fee for, acceptance of support, warranty, indemnity,\n      or other liability obligations and/or rights consistent with this\n      License. However, in accepting such obligations, You may act only\n      on Your own behalf and on Your sole responsibility, not on behalf\n      of any other Contributor, and only if You agree to indemnify,\n      defend, and hold each Contributor harmless for any liability\n      incurred by, or claims asserted against, such Contributor by reason\n      of your accepting any such warranty or additional liability.\n\n   END OF TERMS AND CONDITIONS\n\n   APPENDIX: How to apply the Apache License to your work.\n\n      To apply the Apache License to your work, attach the following\n      boilerplate notice, with the fields enclosed by brackets "[]"\n      replaced with your own identifying information. (Don\'t include\n      the brackets!)  The text should be enclosed in the appropriate\n      comment syntax for the file format. We also recommend that a\n      file or class name and description of purpose be included on the\n      same "printed page" as the copyright notice for easier\n      identification within third-party archives.\n\n   Copyright [yyyy] [name of copyright owner]\n\n   Licensed under the Apache License, Version 2.0 (the "License");\n   you may not use this file except in compliance with the License.\n   You may obtain a copy of the License at\n\n       http://www.apache.org/licenses/LICENSE-2.0\n\n   Unless required by applicable law or agreed to in writing, software\n   distributed under the License is distributed on an "AS IS" BASIS,\n   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n   See the License for the specific language governing permissions and\n   limitations under the License.\n\n'}
_INDEXED_SOURCE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <humming/kernel/humming.cuh>\nnamespace sglang {\nclass MmaOpClass { public:\n  static constexpr bool kUseWgmma = false;\n  using MmaShape = Shape<16, 8, 16>;\n  using ARegisters = uint32_t[4];\n  using BRegisters = uint32_t[2];\n  using CRegisters = float[4];\n\n  CUDA_INLINE\n  static void fma(uint32_t *a, uint32_t *b, float *c, float *d) {\n    asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),\n         "r"(b[0]),  "r"(b[1]),\n         "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])\n    );\n  };\n};\nconstexpr int BM=8,BN=256,BK=64,Stages=4,CTAs=4;\nstruct TuningConfig {\n static constexpr uint32_t kNumStages=Stages,kNumCtasPerSm=CTAs,kNumThreads=BN/64*32;\n static constexpr bool kSwapAb=true,kUseStreamK=true,kStreamKFp32=true;\n};\ntemplate<int N> void launch_indexed(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView y,\n tvm::ffi::TensorView sorted,tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace,int64_t topk) {\n using Block=Shape<BM,BN,BK>;using Warp=Shape<BM,64,BK>;\n using Storage=SharedStorage<Block,Warp,TuningConfig>;\n auto kernel=humming<MmaOpClass,Shape<0,N,4096>,Block,Warp,TuningConfig>;\n host::RuntimeCheck(sizeof(Storage)<=232448/CTAs,"Indexed tile exceeds its shared-memory budget");\n host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n kernel<<<sms*CTAs,TuningConfig::kNumThreads,sizeof(Storage),stream>>>(x.data_ptr(),w.data_ptr(),y.data_ptr(),sf.data_ptr(),\n   static_cast<float const*>(gs.data_ptr()),static_cast<uint32_t const*>(sorted.data_ptr()),\n   static_cast<uint32_t const*>(experts.data_ptr()),static_cast<uint32_t const*>(padded.data_ptr()),\n   static_cast<int*>(locks.data_ptr()),static_cast<float*>(workspace.data_ptr()),x.size(0),topk);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\nvoid openk_indexed(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,\n tvm::ffi::TensorView gs,tvm::ffi::TensorView y,tvm::ffi::TensorView sorted,\n tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace,int64_t topk,int64_t n) {\n host::RuntimeCheck(x.size(1)==4096);\n if(n==8192)launch_indexed<8192>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace,topk);\n else if(n==4096)launch_indexed<4096>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace,topk);\n else host::RuntimeCheck(false,"Unsupported indexed output width");\n}\n}\n'

@triton.jit
def _chord_repack(RAW,OUT,N:tl.constexpr,K:tl.constexpr,WORDS:tl.constexpr,B:tl.constexpr):
    offsets=tl.program_id(0)*B+tl.arange(0,B)
    slab=offsets%4
    lane=(offsets//4)%32
    atom=(offsets//128)%(N//64)
    tile_k=(offsets//(2*N))%(K//16)
    expert=offsets//((K//16)*2*N)
    row=expert*N+atom*64+slab*16+lane//4
    col=tile_k*16+(lane%4)*2
    b0=tl.load(RAW+row*(K//2)+col//2,offsets<WORDS,0).to(tl.uint32)
    b1=tl.load(RAW+(row+8)*(K//2)+col//2,offsets<WORDS,0).to(tl.uint32)
    b2=tl.load(RAW+row*(K//2)+(col+8)//2,offsets<WORDS,0).to(tl.uint32)
    b3=tl.load(RAW+(row+8)*(K//2)+(col+8)//2,offsets<WORDS,0).to(tl.uint32)
    w=b0|(b1<<8)|(b2<<16)|(b3<<24)
    v = ((w & 7) << 6) | ((w & 8) << 12)
    v |= ((w >> 4) & 7) << 22 | ((w >> 4) & 8) << 28
    v |= ((w >> 8) & 7) << 3 | ((w >> 8) & 8) << 9
    v |= ((w >> 12) & 7) << 19 | ((w >> 12) & 8) << 25
    v |= ((w >> 16) & 7) | ((w >> 16) & 8) << 6
    v |= ((w >> 20) & 7) << 16 | ((w >> 20) & 8) << 22
    v |= ((w >> 24) & 1) << 13 | ((w >> 24) & 6) << 9 | ((w >> 24) & 8) << 11
    v |= ((w >> 28) & 1) << 29 | ((w >> 28) & 6) << 25 | ((w >> 28) & 8) << 27
    tl.store(OUT + offsets, v, offsets < WORDS)

import functools

@functools.lru_cache(None)
def _load_indexed(config=(8,256,64,4,4,True)):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    digest=hashlib.sha256((source+repr(_INDEXED_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_indexed_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _INDEXED_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_indexed',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])

_indexed_previous_prepare=prepare
_indexed_previous_kernel=kernel_fn

def prepare(weights):
    state=_indexed_previous_prepare(weights)
    if state['pairwise_eligible']:
        bank={}
        for name in ('w13','w2'):
            raw=weights[name][:32].contiguous()
            n,k=raw.shape[1],raw.shape[2]*2
            packed=torch.empty((32,k//16,2*n),device=raw.device,dtype=torch.int32)
            _chord_repack[(triton.cdiv(packed.numel(),512),)](raw,packed,n,k,packed.numel(),512)
            bank[name]=packed
            code=((weights[name+'_sf'][:32].to(torch.float16).view(torch.int16)>>7)&255).to(torch.int32)
            expanded=torch.where(code==0,0,torch.where(code==255,0x7fc0,(code<<4)+0x7300)).to(torch.uint16)
            bank[name+'_sf']=expanded.view(32,n//64,8,8,k//16).permute(0,4,1,3,2).contiguous().view(32,k//16,n)
            bank[name+'_gs']=weights[name+'_gs'][:32].contiguous()*256.
        state['indexed_bank']=bank
        state['indexed_config']=(8,128,64,4,4,True)
        state['indexed_sms']=torch.cuda.get_device_properties(weights['w13'].device).multi_processor_count
        state['indexed_module']=_load_indexed(state['indexed_config'])
        state['indexed_medium_config']=(16,256,64,4,4,True)
        state['indexed_medium_module']=_load_indexed(state['indexed_medium_config'])
        state['indexed_large_config']=(24,256,64,4,4,False)
        state['indexed_large_module']=_load_indexed(state['indexed_large_config'])
    return state


def _indexed_kernel(data,state):
    x=data['hidden_states'];m,h=x.shape;i=data['config']['d_expert']
    group='indexed_large' if m>=192 else 'indexed_medium' if m>=64 else 'indexed'
    config=state[group+'_config']
    bm=config[0]
    local,sorted_ids,experts,padded=_local_compact_routes(data['topk_ids'],0,32,bm)
    up=torch.empty((m*8,2*i),device=x.device,dtype=x.dtype)
    mid=torch.empty((m*8,i),device=x.device,dtype=x.dtype)
    down=torch.empty((m*8,h),device=x.device,dtype=x.dtype)
    bank=state['indexed_bank'];module=state[group+'_module']
    grid=state['indexed_sms']*config[4]
    locks=torch.zeros(2*grid if config[5] else 0,device=x.device,dtype=torch.int32)
    workspace=torch.empty(grid*config[0]*config[1] if config[5] else 0,device=x.device,dtype=torch.float32)
    module.run(x,bank['w13'],bank['w13_sf'],bank['w13_gs'],up,sorted_ids,experts,padded,locks,workspace,8,2*i)
    silu_and_mul(up,mid,expert_ids=local.view(-1),expert_step=1)
    module.run(mid,bank['w2'],bank['w2_sf'],bank['w2_gs'],down,sorted_ids,experts,padded,locks,workspace,1,h)
    return _small_m_finalize(down.view(m,8,h),data['topk_weights'],state['norm_w'],local)


def kernel_fn(data,state):
    cfg=data['config'];m=data['hidden_states'].shape[0]
    if (1<m<=512 and cfg['local_start']==0 and cfg['local_count']==32 and state['pairwise_eligible']):
        return _indexed_kernel(data,state)
    return _indexed_previous_kernel(data,state)


# Lossless eight-bit scales only for the existing small indexed tile.
_SF8_HEADERS = dict(_INDEXED_HEADERS)
_SF8_HEADERS['humming/memory/g2s_loader/loader_bs.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// Lossless eight-bit group-16 weight-scale loader for indexed W4A16.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n#include <humming/utils/ptx/cp_async.cuh>\n\n\ntemplate <\n    class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass G2SMemoryLoaderBS {\nprivate:\n  static constexpr uint32_t kGroupSize = 16;\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr uint32_t kSmemStride = BlockShape::N / 16;\n  static constexpr uint32_t kGmemStride = ProblemShape::N / 16;\n  static constexpr uint32_t kProblemNumGroups =\n      ProblemShape::K / kGroupSize;\n  static constexpr uint32_t kGmemExpertStride =\n      kGmemStride * kProblemNumGroups;\n  static constexpr uint32_t kNumGroups = BlockShape::K / kGroupSize;\n  static constexpr uint32_t kNumInt4s = kSmemStride * kNumGroups;\n\n  static_assert(ProblemShape::K % kGroupSize == 0);\n  static_assert(BlockShape::K % kGroupSize == 0);\n\npublic:\n  const int4 *gmem_ptr_raw;\n  const int4 *gmem_ptr;\n\n  CUDA_INLINE\n  explicit G2SMemoryLoaderBS(const void *ptr)\n      : gmem_ptr_raw(reinterpret_cast<const int4 *>(ptr)) {}\n\n  CUDA_INLINE void load(int4 *smem_ptr) {\n    cp_async_load_2d<\n        kNumInt4s, kNumThreads,\n        kGmemStride, kSmemStride>(\n        gmem_ptr, smem_ptr);\n    advance();\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id = 0) {\n    const uint32_t group_offset =\n        expert_id * kProblemNumGroups;\n    uint64_t gmem_offset =\n        static_cast<uint64_t>(group_offset) * kGmemStride +\n        n_block_id * kSmemStride;\n    // Skip the scale groups for the k-blocks before this stream-K segment.\n    gmem_offset += static_cast<uint64_t>(k_block_id) * kKBlockStride;\n    gmem_ptr = gmem_ptr_raw + gmem_offset;\n  }\n\nprivate:\n  static constexpr uint32_t kKBlockStride = kGmemStride * kNumGroups;\n\n  CUDA_INLINE\n  void advance() {\n    gmem_ptr += kKBlockStride;\n  }\n};\n'
_SF8_HEADERS['humming/memory/s2r_loader/loader_bs.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// Lossless eight-bit group-16 scale shared-memory to register loader.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class MmaOpClass,\n    class BlockShape, class WarpShape>\nclass S2RMemoryLoaderBS {\nprivate:\n  static constexpr uint32_t kGroupSize = 16;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n\n  // The packed scale permutation supplies two BF16 scales per 16 output\n  // columns.  WGMMA Warp-N 32 shares a mini-block between two warps, while\n  // MMA Warp-N 64 consumes it from one warp.\n  static constexpr uint32_t kNumScalesPerSubBlock = 2;\n  static constexpr uint32_t kNumScales = WarpShape::N / 8;\n  static constexpr uint32_t kNumBytesPerThread = kNumScales;\n  static constexpr uint32_t kNumWarpsPerMiniBlock = 64 / WarpShape::N;\n  static constexpr uint32_t kLoadBytes = 8 / kNumWarpsPerMiniBlock;\n  using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;\n\n  static constexpr uint32_t kSmemStride = BlockShape::N / 16;\n  static constexpr uint32_t kSmemStrideLoadType =\n      kSmemStride * sizeof(int4) / sizeof(LoadType);\n\n  static_assert(WarpShape::N == 32 || WarpShape::N == 64);\n  static_assert(kNumBytesPerThread == sizeof(LoadType));\n  static_assert(MmaOpClass::kUseWgmma == (WarpShape::N == 32));\n\npublic:\n  CUDA_INLINE\n  void load(const int4 *smem_ptr, uint32_t *regs_ptr, int32_t iter_id) {\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t n_warp_id =\n        (warp_id % N_WARPS) / kNumWarpsPerMiniBlock;\n\n    constexpr uint32_t kWarpLoadDelta = 16 / kNumScalesPerSubBlock;\n    uint32_t source_index =\n        kWarpLoadDelta * kNumWarpsPerMiniBlock * n_warp_id;\n    source_index +=\n        (threadIdx.x % 32) / 4 * kNumWarpsPerMiniBlock +\n        warp_id % kNumWarpsPerMiniBlock;\n\n    const uint32_t k_index =\n        (warp_id / (M_WARPS * N_WARPS)) * WarpShape::K +\n        iter_id * kPartMmaShapeK;\n    source_index += (k_index / kGroupSize) * kSmemStrideLoadType;\n\n    const LoadType *source =\n        reinterpret_cast<const LoadType *>(smem_ptr);\n    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);\n    destination[0] = source[source_index];\n  }\n};\n'
_SF8_HEADERS['humming/utils/storage.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class BlockShape, class WarpShape,\n    class TuningConfig>\nstruct SharedStorage {\n  static constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n  static constexpr uint32_t kStageSizeA =\n      BlockShape::M * BlockShape::K / 8;\n  static constexpr uint32_t kStageSizeB =\n      BlockShape::K * BlockShape::N / 32;\n  static constexpr uint32_t kStageSizeBS =\n      CEIL_DIV(BlockShape::K, 16) * BlockShape::N / 16;\n\n  static constexpr uint32_t kMWarps = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t kKWarps = BlockShape::K / WarpShape::K;\n  static constexpr uint32_t kWarpReduceSize =\n      kMWarps * 16 * BlockShape::N * 32 / 128 * (kKWarps / 2);\n  static constexpr uint32_t kBlockOutputSize =\n      BlockShape::M * BlockShape::N / 8;\n\n  struct StageStorage {\n    alignas(128) int4 a[kStageSizeA];\n    alignas(128) int4 b[kStageSizeB];\n    alignas(128) int4 bs[kStageSizeBS];\n  };\n\n  union alignas(1024) {\n    StageStorage stages[kNumStages];\n    alignas(128) int4 reduce[MAX(kWarpReduceSize, kBlockOutputSize)];\n  };\n\n  uint32_t rd_row_index[BlockShape::M];\n  uint32_t wr_row_index[BlockShape::M];\n};\n'
_SF8_HEADERS['humming/arith/mainloop_arith.cuh'] = '// Derived from inclusionAI/humming and novitalabs/chord (Apache-2.0).\n// OpenK: original NVFP4 bits, lossless scale metadata and FP32 epilogue scaling.\n#pragma once\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\ntemplate<int Pair>\n__device__ __forceinline__ uint32_t openk_expand(uint32_t w, uint32_t factor) {\n    uint32_t bits;\n    if constexpr (Pair == 0) bits = w & 0x81c081c0u;\n    if constexpr (Pair == 1) bits = (w << 3) & 0x81c081c0u;\n    if constexpr (Pair == 2) bits = (w << 6) & 0x81c081c0u;\n    if constexpr (Pair == 3) {\n        // Duplicate each upper source byte: the sign and low magnitude bit\n        // then share one shift and mask. This is the same eight source bits.\n        const uint32_t sign_low = __byte_perm(w, w, 0x3311) << 1;\n        bits = (sign_low & 0x80408040u) | ((w >> 3) & 0x01800180u);\n    }\n    uint32_t result;\n    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits),"r"(factor));\n    return result;\n}\ntemplate<class WarpShape> class MainloopArithmetic {\n public:\n  static constexpr uint32_t kNumScaleWords=MAX(WarpShape::N/8,8)/4;\n  uint32_t bs[2][kNumScaleWords];\n  CUDA_INLINE uint32_t *regs_bs_as_ptr(uint32_t id) {return bs[id];}\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_a(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    const uint32_t codes=bs[id][j/2];\n    const uint32_t expanded=__byte_perm(codes,0,(j%2)==0?0x4140:0x4342);\n    const uint32_t pair=(expanded<<4)+0x73007300u;\n    // Express exact halfword broadcasts so ptxas can select HMUL2 operands.\n    uint32_t s0,s1;\n    asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"\n        : "=r"(s0),"=r"(s1) : "r"(pair));\n    out[0]=openk_expand<0>(qb[j],s0);\n    out[1]=openk_expand<1>(qb[j],s1);\n    out[2]=openk_expand<2>(qb[j],s0);\n    out[3]=openk_expand<3>(qb[j],s1);\n  }\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_b(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    uint32_t tmp[4];dequant_uint4_bf16_and_apply_group_bs_on_a(qb,tmp,j,id);\n    out[0]=tmp[0];out[1]=tmp[2];out[2]=tmp[1];out[3]=tmp[3];\n  }\n  CUDA_INLINE void apply_group_scale_on_b(uint32_t*,uint32_t,uint32_t) {}\n};\n'


@functools.lru_cache(None)
def _load_indexed_sf8(config=(8,128,64,4,4,True)):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    digest=hashlib.sha256((source+repr(_SF8_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_indexed_sf8_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _SF8_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_indexed_sf8',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])


_sf8_previous_prepare = prepare
_sf8_previous_kernel = kernel_fn


def prepare(weights):
    state = _sf8_previous_prepare(weights)
    state['sf8_small_state'] = None
    if not state['pairwise_eligible']:
        return state
    bank = dict(state['indexed_bank'])
    for name in ('w13', 'w2'):
        code = ((weights[name + '_sf'][:32].to(torch.float16).view(torch.int16) >> 7) & 255).to(torch.uint8)
        # This weights-only prepare guard preserves the original general path
        # for zeros and exceptional scale encodings. No data-dependent host work.
        if bool(torch.any((code == 0) | (code == 255))):
            return state
        n, k = weights[name].shape[1], weights[name].shape[2] * 2
        bank[name + '_sf'] = code.view(32, n // 64, 8, 8, k // 16).permute(0, 4, 1, 3, 2).contiguous().view(32, k // 16, n)
    small = dict(state)
    small['indexed_bank'] = bank
    small['indexed_module'] = _load_indexed_sf8(small['indexed_config'])
    state['sf8_small_state'] = small
    return state


def kernel_fn(data, state):
    cfg = data['config']
    m = data['hidden_states'].shape[0]
    small = state['sf8_small_state']
    if 1 < m < 64 and cfg['local_start'] == 0 and cfg['local_count'] == 32 and small is not None:
        return _indexed_kernel(data, small)
    return _sf8_previous_kernel(data, state)


# Pair the two scale codes consumed by each warp lane; weight and activation
# precision, the MMA order and all BF16 rounding boundaries stay unchanged.
_SINGLE_PAIRED_SOURCE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda_bf16.h>\nnamespace sglang {\n// Each half holds a losslessly encoded scale. prepare() retains the general\n// implementation if any scale code is zero or exceptional.\n__device__ __forceinline__ unsigned int scale_pair(unsigned short pair) {\n unsigned int separated=__byte_perm(unsigned(pair),0u,0x4140);\n return (separated<<4)+0x73007300u;\n}\ntemplate<int Pair>\n__device__ __forceinline__ unsigned int expand_pair(unsigned int w,unsigned int f) {\n unsigned int b;\n if constexpr(Pair==0) b=w&0x81c081c0u;\n if constexpr(Pair==1) b=(w<<3)&0x81c081c0u;\n if constexpr(Pair==2) b=(w<<6)&0x81c081c0u;\n if constexpr(Pair==3) b=((__byte_perm(w,w,0x3311)<<1)&0x80408040u)|((w>>3)&0x01800180u);\n unsigned int r;\n if constexpr(Pair==0 || Pair==2) {\n  asm("{ .reg .b16 lo,hi; .reg .b32 factor; mov.b32 {lo,hi},%2; "\n      "mov.b32 factor,{lo,lo}; mul.rn.bf16x2 %0,%1,factor; }"\n      :"=r"(r):"r"(b),"r"(f));\n } else {\n  asm("{ .reg .b16 lo,hi; .reg .b32 factor; mov.b32 {lo,hi},%2; "\n      "mov.b32 factor,{hi,hi}; mul.rn.bf16x2 %0,%1,factor; }"\n      :"=r"(r):"r"(b),"r"(f));\n }\n return r;\n}\n__device__ __forceinline__ void mma(float* c,unsigned w,unsigned factors,unsigned b0,unsigned b1) {\n unsigned a0=expand_pair<0>(w,factors),a1=expand_pair<1>(w,factors);\n unsigned a2=expand_pair<2>(w,factors),a3=expand_pair<3>(w,factors);\n asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"\n :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])\n :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));\n}\ntemplate<bool Gated,int Warps,int Prefetch>\n__global__ __launch_bounds__(Warps*32) void fp4_mma_paired(\n const __nv_bfloat16* __restrict__ x,const unsigned int* __restrict__ w,\n const unsigned char* __restrict__ sf,const float* __restrict__ gs,\n const int* __restrict__ ids,int* __restrict__ local_ids,__nv_bfloat16* __restrict__ out,\n int n,int k,int start,int count) {\n int lane=threadIdx.x%32,warp=threadIdx.x/32;\n int ex=lane<8 ? ids[lane]-start : -1;\n unsigned active=__ballot_sync(0xffffffff,lane<8 && ex>=0 && ex<count);\n if constexpr(Gated) {\n  if(blockIdx.x==0 && threadIdx.x<8) local_ids[lane]=ex>=0 && ex<count ? ex : -1;\n }\n int tiles=n/16,total=__popc(active)*tiles;\n __shared__ float partial[Warps][2][16];\n for(int task=blockIdx.x;task<total;task+=gridDim.x) {\n  int rank=task/tiles;\n  unsigned selected=active;\n  for(int at=0;at<rank;++at) selected&=selected-1;\n  int slot=__ffs(selected)-1,expert=ids[slot]-start;\n  int tile=task%tiles;\n  int fulln=Gated ? 2*n : n;\n  int fragment_offset=(expert*(fulln/16)+tile)*256;\n  const __nv_bfloat16* xr=x+(Gated ? 0 : slot)*4096;\n  float c[4]={},u[4]={};\n  constexpr int Steps=256/Warps;\n  #pragma unroll 1\n  for(int base=0;base<Steps;base+=Prefetch) {\n   unsigned words[Prefetch],words_up[Prefetch];\n   unsigned factors[Prefetch],up_factors[Prefetch];\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kt=warp*Steps+base+p;\n    int off=fragment_offset+kt;\n    words[p]=__ldcs(w+off*32+lane);\n    factors[p]=scale_pair(__ldg(reinterpret_cast<const unsigned short*>(sf)+off*8+lane/4));\n    if constexpr(Gated) {\n     int upoff=off+(n/16)*256;\n     words_up[p]=__ldcs(w+upoff*32+lane);\n     up_factors[p]=scale_pair(__ldg(reinterpret_cast<const unsigned short*>(sf)+upoff*8+lane/4));\n    }\n   }\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kk=(warp*Steps+base+p)*16+(lane%4)*2;\n    unsigned b0=__ldg(reinterpret_cast<const unsigned*>(xr+kk));\n    unsigned b1=__ldg(reinterpret_cast<const unsigned*>(xr+kk+8));\n    mma(c,words[p],factors[p],b0,b1);\n    if constexpr(Gated) mma(u,words_up[p],up_factors[p],b0,b1);\n   }\n  }\n  if(lane%4==0) {\n   partial[warp][0][lane/4]=c[0];partial[warp][0][lane/4+8]=c[2];\n   if constexpr(Gated) { partial[warp][1][lane/4]=u[0];partial[warp][1][lane/4+8]=u[2]; }\n  }\n  __syncthreads();\n  if(threadIdx.x<16) {\n   float sum=0,up=0;\n   #pragma unroll\n   for(int p=0;p<Warps;++p) {\n    sum+=partial[p][0][threadIdx.x];\n    if constexpr(Gated) up+=partial[p][1][threadIdx.x];\n   }\n   sum=__bfloat162float(__float2bfloat16(sum*gs[expert]));\n   if constexpr(Gated) {\n    up=__bfloat162float(__float2bfloat16(up*gs[expert]));\n    sum=sum/(1.f+__expf(-sum))*up;\n   }\n   out[slot*n+tile*16+threadIdx.x]=__float2bfloat16(sum);\n  }\n  __syncthreads();\n }\n}\nvoid openk_fp4_vector(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView ids,\n tvm::ffi::TensorView out,tvm::ffi::TensorView local_ids,int64_t n,int64_t k,\n int64_t start,int64_t count,bool gated) {\n host::RuntimeCheck(k==4096 && n%16==0);\n constexpr int Warps=4,Prefetch=4,Waves=4;\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;\n host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n auto kernel=gated ? fp4_mma_paired<true,Warps,Prefetch> : fp4_mma_paired<false,Warps,Prefetch>;\n kernel<<<sms*Waves,Warps*32,0,stream>>>((const __nv_bfloat16*)x.data_ptr(),\n (const unsigned*)w.data_ptr(),(const unsigned char*)sf.data_ptr(),(const float*)gs.data_ptr(),\n (const int*)ids.data_ptr(),(int*)local_ids.data_ptr(),(__nv_bfloat16*)out.data_ptr(),n,k,start,count);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'
_single_paired_previous_prepare = prepare
_single_unpaired_load_mma = _load_mma_native


@functools.lru_cache(None)
def _load_mma_native(config=(16, 8, 2)):
    warps, prefetch, waves = config
    code = _SINGLE_PAIRED_SOURCE.replace(
        'Warps=4,Prefetch=4,Waves=4',
        f'Warps={warps},Prefetch={prefetch},Waves={waves}')
    digest = hashlib.sha256(code.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_fp4_paired_scales_' + digest + '.cuh')
    source.write_text(code)
    return load_jit('openk_fp4_paired_scales', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('run', 'openk_fp4_vector')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


def prepare(weights):
    state = _single_paired_previous_prepare(weights)
    state['single_paired_eligible'] = False
    if not state['pairwise_eligible']:
        return state
    # The existing weights-only guard covers both banks and excludes zero and
    # exceptional codes. Its general-path fallback preserves those encodings.
    if state['sf8_small_state'] is None:
        state['mma_module'] = _single_unpaired_load_mma()
        return state
    bank = state['native_weights']
    for name in ('w13', 'w2'):
        codes = bank[name + '_sf']
        assert codes.shape[-1] == 16
        low = codes[..., :8].to(torch.int32)
        high = codes[..., 8:].to(torch.int32)
        bank[name + '_sf'] = (low | (high << 8)).to(torch.uint16).contiguous()
    state['single_paired_eligible'] = True
    return state


# Decode one fragment at its MMA use site, preserving each output K reduction.
_INLINE_HEADERS = dict(_INDEXED_HEADERS)
_INLINE_HEADERS['humming/mma/wmma.cuh'] = "// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class MmaOpClass_, class SharedStorage, class ArithClass,\n    class WarpShape,\n    class TuningConfig>\nstruct WMMA {\npublic:\n  static constexpr uint32_t kPartMmaShapeK = 16;\n\n  // swap-AB: weights fill mma.sync operand A (M=16=n_out), activations fill\n  // operand B (N=tokens). The PTX m16n8k16 is symmetric so only which data\n  // lands in a[]/b[] (and the regs_c orientation) changes — see the emitter in\n  // chord_kernels/operator/config/mma.py.\n  static constexpr bool kSwapAb = TuningConfig::kSwapAb;\n\n  using MmaOpClass = MmaOpClass_;\n  using MmaShape = typename MmaOpClass::MmaShape;\n\n  // Non-swap (default):\n  //   regs_a = activations [M tokens], regs_b = weights [N n_out].\n  // Swap:\n  //   regs_a = weights, tiled by n_out on mma-M (WarpShape::N / 16 tiles);\n  //   regs_b = activations, tiled by tokens on mma-N (WarpShape::M / 8 tiles);\n  //   regs_c is n_out-major (mirror of WGMMA): [n_out tiles][token tiles].\n  static constexpr uint32_t kNumARowTiles =\n      kSwapAb ? MAX(WarpShape::N / MmaShape::M, 1u) : MAX(WarpShape::M / MmaShape::M, 1u);\n  static constexpr uint32_t kNumBColTiles =\n      kSwapAb ? MAX(WarpShape::M / MmaShape::N, 1u) : MAX(WarpShape::N / MmaShape::N, 1u);\n  static constexpr uint32_t kNumCRowTiles = kNumARowTiles;\n  static constexpr uint32_t kNumCColTiles = kNumBColTiles;\n\n  ArithClass &arith;\n  typename MmaOpClass::ARegisters regs_a[2][kNumARowTiles][kPartMmaShapeK / MmaShape::K];\n  uint32_t regs_qb[2][4];\n  typename MmaOpClass::BRegisters regs_b[2][kNumBColTiles][kPartMmaShapeK / MmaShape::K];\n  typename MmaOpClass::CRegisters regs_c[kNumCRowTiles][kNumCColTiles];\n\n  CUDA_INLINE\n  WMMA(SharedStorage &smem, ArithClass &arith)\n      : arith(arith) { (void)smem; }\n\n  CUDA_INLINE\n  void zero_accum() {\n    uint32_t *regs_c_ptr = regs_c_as_ptr();\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {\n      regs_c_ptr[i] = 0;\n    };\n  };\n\n  CUDA_INLINE\n  void transform_b(uint32_t buffer_id) {\n    static_assert(kSwapAb);\n    (void)buffer_id;\n    // Keep only packed words live between iterations. Decode each N16 fragment\n    // where it is consumed and reuse it over this tile's populated token rows.\n  }\n\n  CUDA_INLINE\n  void run(uint32_t stage_id, uint32_t iter_id, uint32_t num_token_tiles = 0) {\n    static_assert(kSwapAb && kPartMmaShapeK == MmaShape::K);\n    (void)stage_id;\n    const uint32_t buffer_id = iter_id % 2;\n    const uint32_t jmax = num_token_tiles ? num_token_tiles : kNumBColTiles;\n    PRAGMA_UNROLL\n    for (uint32_t m = 0; m < kNumARowTiles; ++m) {\n      uint32_t fragment[4];\n      arith.dequant_uint4_bf16_and_apply_group_bs_on_a(\n          regs_qb[buffer_id], fragment, m, buffer_id);\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < kNumBColTiles; ++j) {\n        if (j != 0 && j >= jmax) continue;\n        MmaOpClass::fma(fragment, regs_b[buffer_id][j][0],\n                        regs_c[m][j], regs_c[m][j]);\n      }\n    }\n  }\n\n  CUDA_INLINE uint32_t *regs_a_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_a[buffer_id]);\n  };\n\n  CUDA_INLINE uint32_t *regs_qb_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_qb[buffer_id]);\n  };\n\n  // Per-buffer B-frag pointer (used by the swap-AB activation s2r read).\n  CUDA_INLINE uint32_t *regs_b_buf_as_ptr(uint32_t buffer_id) {\n    return reinterpret_cast<uint32_t *>(regs_b[buffer_id]);\n  };\n\n  CUDA_INLINE uint32_t *regs_c_as_ptr() {\n    return reinterpret_cast<uint32_t *>(regs_c);\n  };\n\n  CUDA_INLINE uint32_t *final_regs_c_as_ptr() {\n    return regs_c_as_ptr();\n  };\n};\n"
_INLINE_HEADERS['humming/memory/s2r_loader/loader_bs.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n// BF16 group-32 scale shared-memory to register loader.\n\n#pragma once\n\n#include <humming/utils/base.cuh>\n\n\ntemplate <\n    class MmaOpClass,\n    class BlockShape, class WarpShape>\nclass S2RMemoryLoaderBS {\nprivate:\n  static constexpr uint32_t kGroupSize = 16;\n  static constexpr uint32_t kPartMmaShapeK = 16;\n  static constexpr uint32_t M_WARPS = BlockShape::M / WarpShape::M;\n  static constexpr uint32_t N_WARPS = BlockShape::N / WarpShape::N;\n\n  // The packed scale permutation supplies two BF16 scales per 16 output\n  // columns.  WGMMA Warp-N 32 shares a mini-block between two warps, while\n  // MMA Warp-N 64 consumes it from one warp.\n  static constexpr uint32_t kNumScalesPerSubBlock = 2;\n  static constexpr uint32_t kNumScales = WarpShape::N / 8;\n  static constexpr uint32_t kNumBytesPerThread = kNumScales * 2;\n  static constexpr uint32_t kNumWarpsPerMiniBlock = 64 / WarpShape::N;\n  static constexpr uint32_t kLoadBytes = 16 / kNumWarpsPerMiniBlock;\n  using LoadType = typename LoadTypeChooser<kLoadBytes>::Type;\n\n  static constexpr uint32_t kSmemStride = BlockShape::N / 8;\n  static constexpr uint32_t kSmemStrideLoadType =\n      kSmemStride * sizeof(int4) / sizeof(LoadType);\n\n  static_assert(WarpShape::N == 32 || WarpShape::N == 64);\n  static_assert(kNumBytesPerThread == sizeof(LoadType));\n  static_assert(!MmaOpClass::kUseWgmma || WarpShape::N == 32);\n\npublic:\n  CUDA_INLINE\n  void load(const int4 *smem_ptr, uint32_t *regs_ptr, int32_t iter_id) {\n    const uint32_t warp_id = threadIdx.x / 32;\n    const uint32_t n_warp_id =\n        (warp_id % N_WARPS) / kNumWarpsPerMiniBlock;\n\n    constexpr uint32_t kWarpLoadDelta = 16 / kNumScalesPerSubBlock;\n    uint32_t source_index =\n        kWarpLoadDelta * kNumWarpsPerMiniBlock * n_warp_id;\n    source_index +=\n        (threadIdx.x % 32) / 4 * kNumWarpsPerMiniBlock +\n        warp_id % kNumWarpsPerMiniBlock;\n\n    const uint32_t k_index =\n        (warp_id / (M_WARPS * N_WARPS)) * WarpShape::K +\n        iter_id * kPartMmaShapeK;\n    source_index += (k_index / kGroupSize) * kSmemStrideLoadType;\n\n    const LoadType *source =\n        reinterpret_cast<const LoadType *>(smem_ptr);\n    LoadType *destination = reinterpret_cast<LoadType *>(regs_ptr);\n    destination[0] = source[source_index];\n  }\n};\n'

@functools.lru_cache(None)
def _load_inline_indexed(config=(8,256,64,4,4,True), warp_n=64):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    if warp_n == 32:
        source = source.replace('using Warp=Shape<BM,64,BK>', 'using Warp=Shape<BM,32,BK>').replace('kNumThreads=BN/64*32', 'kNumThreads=BN/32*32')
    elif warp_n != 64:
        raise ValueError('Unsupported warp width')
    digest=hashlib.sha256((source+repr(_INLINE_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_inline_indexed_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _INLINE_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_inline_indexed',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])

_inline_previous_prepare = prepare
_inline_previous_kernel = kernel_fn


def prepare(weights):
    state = _inline_previous_prepare(weights)
    state['inline_experts'] = None
    if state['pairwise_eligible']:
        inline = dict(state)
        inline['indexed_medium_config'] = (16, 256, 64, 4, 4, True)
        inline['indexed_large_config'] = (24, 256, 64, 4, 4, False)
        for group in ('indexed_medium', 'indexed_large'):
            inline[group + '_module'] = _load_inline_indexed(inline[group + '_config'])
        state['inline_experts'] = inline
    return state


def kernel_fn(data, state):
    m = data['hidden_states'].shape[0]
    cfg = data['config']
    inline = state['inline_experts']
    if (192 <= m <= 512 and cfg['local_start'] == 0 and cfg['local_count'] == 32
            and inline is not None):
        return _indexed_kernel(data, inline)
    return _inline_previous_kernel(data, state)


# Lossless bit permutation: simplify unpack while retaining the selected pipeline.
_FRAGMENT_HEADERS = dict(_INLINE_HEADERS)
_FRAGMENT_HEADERS['humming/arith/mainloop_arith.cuh'] = '// Derived from inclusionAI/humming and novitalabs/chord (Apache-2.0).\n// OpenK: original NVFP4 bits, lossless scale metadata and FP32 epilogue scaling.\n#pragma once\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\ntemplate<int Pair>\n__device__ __forceinline__ uint32_t openk_expand(uint32_t w, uint32_t factor) {\n    uint32_t bits;\n    if constexpr (Pair == 0) bits = w & 0x81c081c0u;\n    if constexpr (Pair == 1) bits = (w << 4) & 0x81c081c0u;\n    if constexpr (Pair == 2) bits = __funnelshift_l(w, w, 10) & 0x81c081c0u;\n    if constexpr (Pair == 3)\n        bits = ((w << 6) & 0x80c080c0u) | ((w >> 2) & 0x01000100u);\n    uint32_t result;\n    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits),"r"(factor));\n    return result;\n}\ntemplate<class WarpShape> class MainloopArithmetic {\n public:\n  static constexpr uint32_t kNumScaleWords=MAX(WarpShape::N/8,8)/2;\n  uint32_t bs[2][kNumScaleWords];\n  CUDA_INLINE uint32_t *regs_bs_as_ptr(uint32_t id) {return bs[id];}\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_a(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    const uint32_t pair=bs[id][j];\n    // Express exact halfword broadcasts so ptxas can select HMUL2 operands.\n    uint32_t s0,s1;\n    asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"\n        : "=r"(s0),"=r"(s1) : "r"(pair));\n    out[0]=openk_expand<0>(qb[j],s0);\n    out[1]=openk_expand<1>(qb[j],s1);\n    out[2]=openk_expand<2>(qb[j],s0);\n    out[3]=openk_expand<3>(qb[j],s1);\n  }\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_b(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    uint32_t tmp[4];dequant_uint4_bf16_and_apply_group_bs_on_a(qb,tmp,j,id);\n    out[0]=tmp[0];out[1]=tmp[2];out[2]=tmp[1];out[3]=tmp[3];\n  }\n  CUDA_INLINE void apply_group_scale_on_b(uint32_t*,uint32_t,uint32_t) {}\n};\n'

def _load_fragment_indexed(config=(8,256,64,4,4,True), warp_n=64):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    if warp_n == 32:
        source = source.replace('using Warp=Shape<BM,64,BK>', 'using Warp=Shape<BM,32,BK>').replace('kNumThreads=BN/64*32', 'kNumThreads=BN/32*32')
    elif warp_n != 64:
        raise ValueError('Unsupported warp width')
    digest=hashlib.sha256((source+repr(_FRAGMENT_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_fragment_indexed_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _FRAGMENT_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_fragment_indexed',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])


@triton.jit
def _fragment_repack_words(src, dst, N: tl.constexpr, INVERSE: tl.constexpr,
                           BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(src + offset, offset < N, other=0).to(tl.uint32)
    if INVERSE:
        result = ((word & 0x70000000) >> 28) | (word & 0x81c081c0) | ((word & 0x0c1c0c1c) << 1) | ((word & 0x00207020) << 4) | ((word & 0x02000200) << 5) | ((word & 0x00020002) << 9) | ((word & 0x00010001) << 13)
    else:
        result = ((word & 0x20002000) >> 13) | ((word & 0x04000400) >> 9) | ((word & 0x40004000) >> 5) | ((word & 0x02070200) >> 4) | ((word & 0x18381838) >> 1) | (word & 0x81c081c0) | ((word & 0x00000007) << 28)
    tl.store(dst + offset, result.to(tl.int32, bitcast=True), offset < N)


_fragment_previous_prepare = prepare


def prepare(weights):
    state = _fragment_previous_prepare(weights)
    original = state['inline_experts']
    if original is None:
        return state
    inline = dict(original)
    bank = dict(original['indexed_bank'])
    for name in ('w13', 'w2'):
        packed = bank[name]
        if packed.dtype != torch.int32 or not packed.is_contiguous():
            raise ValueError('Fragment repack requires contiguous int32 weight words')
        repacked = torch.empty_like(packed)
        restored = torch.empty_like(packed)
        grid = (triton.cdiv(packed.numel(), 1024),)
        _fragment_repack_words[grid](packed, repacked, packed.numel(), False, 1024)
        _fragment_repack_words[grid](repacked, restored, packed.numel(), True, 1024)
        # Weight-only verification in untimed prepare; never read timed inputs here.
        if not torch.equal(packed, restored):
            raise ValueError('Lossless FP4 word round trip failed')
        bank[name] = repacked
        del restored
    inline['indexed_bank'] = bank
    inline['indexed_large_module'] = _load_fragment_indexed(inline['indexed_large_config'])
    state['inline_experts'] = inline
    return state


# Keep each selected execution pipeline; change only lossless packed words.
_ALL_FRAGMENT_NATIVE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <cuda_bf16.h>\nnamespace sglang {\n// Each half holds a losslessly encoded scale. prepare() retains the general\n// implementation if any scale code is zero or exceptional.\n__device__ __forceinline__ unsigned int scale_pair(unsigned short pair) {\n unsigned int separated=__byte_perm(unsigned(pair),0u,0x4140);\n return (separated<<4)+0x73007300u;\n}\ntemplate<int Pair>\n__device__ __forceinline__ unsigned int expand_pair(unsigned int w,unsigned int f) {\n unsigned int b;\n if constexpr(Pair==0) b=w&0x81c081c0u;\n if constexpr(Pair==1) b=(w<<4)&0x81c081c0u;\n if constexpr(Pair==2) b=__funnelshift_l(w,w,10)&0x81c081c0u;\n if constexpr(Pair==3) b=((w<<6)&0x80c080c0u)|((w>>2)&0x01000100u);\n unsigned int r;\n if constexpr(Pair==0 || Pair==2) {\n  asm("{ .reg .b16 lo,hi; .reg .b32 factor; mov.b32 {lo,hi},%2; "\n      "mov.b32 factor,{lo,lo}; mul.rn.bf16x2 %0,%1,factor; }"\n      :"=r"(r):"r"(b),"r"(f));\n } else {\n  asm("{ .reg .b16 lo,hi; .reg .b32 factor; mov.b32 {lo,hi},%2; "\n      "mov.b32 factor,{hi,hi}; mul.rn.bf16x2 %0,%1,factor; }"\n      :"=r"(r):"r"(b),"r"(f));\n }\n return r;\n}\n__device__ __forceinline__ void mma(float* c,unsigned w,unsigned factors,unsigned b0,unsigned b1) {\n unsigned a0=expand_pair<0>(w,factors),a1=expand_pair<1>(w,factors);\n unsigned a2=expand_pair<2>(w,factors),a3=expand_pair<3>(w,factors);\n asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"\n :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])\n :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));\n}\ntemplate<bool Gated,int Warps,int Prefetch>\n__global__ __launch_bounds__(Warps*32) void fp4_mma_paired(\n const __nv_bfloat16* __restrict__ x,const unsigned int* __restrict__ w,\n const unsigned char* __restrict__ sf,const float* __restrict__ gs,\n const int* __restrict__ ids,int* __restrict__ local_ids,__nv_bfloat16* __restrict__ out,\n int n,int k,int start,int count) {\n int lane=threadIdx.x%32,warp=threadIdx.x/32;\n int ex=lane<8 ? ids[lane]-start : -1;\n unsigned active=__ballot_sync(0xffffffff,lane<8 && ex>=0 && ex<count);\n if constexpr(Gated) {\n  if(blockIdx.x==0 && threadIdx.x<8) local_ids[lane]=ex>=0 && ex<count ? ex : -1;\n }\n int tiles=n/16,total=__popc(active)*tiles;\n __shared__ float partial[Warps][2][16];\n for(int task=blockIdx.x;task<total;task+=gridDim.x) {\n  int rank=task/tiles;\n  unsigned selected=active;\n  for(int at=0;at<rank;++at) selected&=selected-1;\n  int slot=__ffs(selected)-1,expert=ids[slot]-start;\n  int tile=task%tiles;\n  int fulln=Gated ? 2*n : n;\n  int fragment_offset=(expert*(fulln/16)+tile)*256;\n  const __nv_bfloat16* xr=x+(Gated ? 0 : slot)*4096;\n  float c[4]={},u[4]={};\n  constexpr int Steps=256/Warps;\n  #pragma unroll 1\n  for(int base=0;base<Steps;base+=Prefetch) {\n   unsigned words[Prefetch],words_up[Prefetch];\n   unsigned factors[Prefetch],up_factors[Prefetch];\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kt=warp*Steps+base+p;\n    int off=fragment_offset+kt;\n    words[p]=__ldcs(w+off*32+lane);\n    factors[p]=scale_pair(__ldg(reinterpret_cast<const unsigned short*>(sf)+off*8+lane/4));\n    if constexpr(Gated) {\n     int upoff=off+(n/16)*256;\n     words_up[p]=__ldcs(w+upoff*32+lane);\n     up_factors[p]=scale_pair(__ldg(reinterpret_cast<const unsigned short*>(sf)+upoff*8+lane/4));\n    }\n   }\n   #pragma unroll\n   for(int p=0;p<Prefetch;++p) {\n    int kk=(warp*Steps+base+p)*16+(lane%4)*2;\n    unsigned b0=__ldg(reinterpret_cast<const unsigned*>(xr+kk));\n    unsigned b1=__ldg(reinterpret_cast<const unsigned*>(xr+kk+8));\n    mma(c,words[p],factors[p],b0,b1);\n    if constexpr(Gated) mma(u,words_up[p],up_factors[p],b0,b1);\n   }\n  }\n  if(lane%4==0) {\n   partial[warp][0][lane/4]=c[0];partial[warp][0][lane/4+8]=c[2];\n   if constexpr(Gated) { partial[warp][1][lane/4]=u[0];partial[warp][1][lane/4+8]=u[2]; }\n  }\n  __syncthreads();\n  if(threadIdx.x<16) {\n   float sum=0,up=0;\n   #pragma unroll\n   for(int p=0;p<Warps;++p) {\n    sum+=partial[p][0][threadIdx.x];\n    if constexpr(Gated) up+=partial[p][1][threadIdx.x];\n   }\n   sum=__bfloat162float(__float2bfloat16(sum*gs[expert]));\n   if constexpr(Gated) {\n    up=__bfloat162float(__float2bfloat16(up*gs[expert]));\n    sum=sum/(1.f+__expf(-sum))*up;\n   }\n   out[slot*n+tile*16+threadIdx.x]=__float2bfloat16(sum);\n  }\n  __syncthreads();\n }\n}\nvoid openk_fp4_vector(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView ids,\n tvm::ffi::TensorView out,tvm::ffi::TensorView local_ids,int64_t n,int64_t k,\n int64_t start,int64_t count,bool gated) {\n host::RuntimeCheck(k==4096 && n%16==0);\n constexpr int Warps=4,Prefetch=4,Waves=4;\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;\n host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n auto kernel=gated ? fp4_mma_paired<true,Warps,Prefetch> : fp4_mma_paired<false,Warps,Prefetch>;\n kernel<<<sms*Waves,Warps*32,0,stream>>>((const __nv_bfloat16*)x.data_ptr(),\n (const unsigned*)w.data_ptr(),(const unsigned char*)sf.data_ptr(),(const float*)gs.data_ptr(),\n (const int*)ids.data_ptr(),(int*)local_ids.data_ptr(),(__nv_bfloat16*)out.data_ptr(),n,k,start,count);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'
_ALL_FRAGMENT_SF8_HEADERS = dict(_SF8_HEADERS)
_ALL_FRAGMENT_SF8_HEADERS['humming/arith/mainloop_arith.cuh'] = '// Derived from inclusionAI/humming and novitalabs/chord (Apache-2.0).\n// OpenK: original NVFP4 bits, lossless scale metadata and FP32 epilogue scaling.\n#pragma once\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\ntemplate<int Pair>\n__device__ __forceinline__ uint32_t openk_expand(uint32_t w, uint32_t factor) {\n    uint32_t bits;\n    if constexpr (Pair == 0) bits = w & 0x81c081c0u;\n    if constexpr (Pair == 1) bits = (w << 4) & 0x81c081c0u;\n    if constexpr (Pair == 2) bits = __funnelshift_l(w, w, 10) & 0x81c081c0u;\n    if constexpr (Pair == 3)\n        bits = ((w << 6) & 0x80c080c0u) | ((w >> 2) & 0x01000100u);\n    uint32_t result;\n    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits),"r"(factor));\n    return result;\n}\ntemplate<class WarpShape> class MainloopArithmetic {\n public:\n  static constexpr uint32_t kNumScaleWords=MAX(WarpShape::N/8,8)/4;\n  uint32_t bs[2][kNumScaleWords];\n  CUDA_INLINE uint32_t *regs_bs_as_ptr(uint32_t id) {return bs[id];}\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_a(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    const uint32_t codes=bs[id][j/2];\n    const uint32_t expanded=__byte_perm(codes,0,(j%2)==0?0x4140:0x4342);\n    const uint32_t pair=(expanded<<4)+0x73007300u;\n    // Express exact halfword broadcasts so ptxas can select HMUL2 operands.\n    uint32_t s0,s1;\n    asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"\n        : "=r"(s0),"=r"(s1) : "r"(pair));\n    out[0]=openk_expand<0>(qb[j],s0);\n    out[1]=openk_expand<1>(qb[j],s1);\n    out[2]=openk_expand<2>(qb[j],s0);\n    out[3]=openk_expand<3>(qb[j],s1);\n  }\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_b(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    uint32_t tmp[4];dequant_uint4_bf16_and_apply_group_bs_on_a(qb,tmp,j,id);\n    out[0]=tmp[0];out[1]=tmp[2];out[2]=tmp[1];out[3]=tmp[3];\n  }\n  CUDA_INLINE void apply_group_scale_on_b(uint32_t*,uint32_t,uint32_t) {}\n};\n'
_ALL_FRAGMENT_MEDIUM_HEADERS = dict(_INDEXED_HEADERS)
_ALL_FRAGMENT_MEDIUM_HEADERS['humming/arith/mainloop_arith.cuh'] = '// Derived from inclusionAI/humming and novitalabs/chord (Apache-2.0).\n// OpenK: original NVFP4 bits, lossless scale metadata and FP32 epilogue scaling.\n#pragma once\n#include <cuda_bf16.h>\n#include <humming/utils/base.cuh>\ntemplate<int Pair>\n__device__ __forceinline__ uint32_t openk_expand(uint32_t w, uint32_t factor) {\n    uint32_t bits;\n    if constexpr (Pair == 0) bits = w & 0x81c081c0u;\n    if constexpr (Pair == 1) bits = (w << 4) & 0x81c081c0u;\n    if constexpr (Pair == 2) bits = __funnelshift_l(w, w, 10) & 0x81c081c0u;\n    if constexpr (Pair == 3)\n        bits = ((w << 6) & 0x80c080c0u) | ((w >> 2) & 0x01000100u);\n    uint32_t result;\n    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result) : "r"(bits),"r"(factor));\n    return result;\n}\ntemplate<class WarpShape> class MainloopArithmetic {\n public:\n  static constexpr uint32_t kNumScaleWords=MAX(WarpShape::N/8,8)/2;\n  uint32_t bs[2][kNumScaleWords];\n  CUDA_INLINE uint32_t *regs_bs_as_ptr(uint32_t id) {return bs[id];}\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_a(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    const uint32_t pair=bs[id][j];\n    // Express exact halfword broadcasts so ptxas can select HMUL2 operands.\n    uint32_t s0,s1;\n    asm("{.reg .b16 l,h; mov.b32 {l,h}, %2; mov.b32 %0, {l,l}; mov.b32 %1, {h,h};}"\n        : "=r"(s0),"=r"(s1) : "r"(pair));\n    out[0]=openk_expand<0>(qb[j],s0);\n    out[1]=openk_expand<1>(qb[j],s1);\n    out[2]=openk_expand<2>(qb[j],s0);\n    out[3]=openk_expand<3>(qb[j],s1);\n  }\n  CUDA_INLINE void dequant_uint4_bf16_and_apply_group_bs_on_b(\n      const uint32_t *qb,uint32_t *out,uint32_t j,uint32_t id) {\n    uint32_t tmp[4];dequant_uint4_bf16_and_apply_group_bs_on_a(qb,tmp,j,id);\n    out[0]=tmp[0];out[1]=tmp[2];out[2]=tmp[1];out[3]=tmp[3];\n  }\n  CUDA_INLINE void apply_group_scale_on_b(uint32_t*,uint32_t,uint32_t) {}\n};\n'

def _load_all_fragment_native(config=(16, 8, 2)):
    warps, prefetch, waves = config
    code = _ALL_FRAGMENT_NATIVE.replace(
        'Warps=4,Prefetch=4,Waves=4',
        f'Warps={warps},Prefetch={prefetch},Waves={waves}')
    digest = hashlib.sha256(code.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_fp4_fragment_all_' + digest + '.cuh')
    source.write_text(code)
    return load_jit('openk_fp4_fragment_all', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('run', 'openk_fp4_vector')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])

def _load_all_fragment_small(config=(8,128,64,4,4,True)):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    digest=hashlib.sha256((source+repr(_ALL_FRAGMENT_SF8_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_fragment_all_sf8_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _ALL_FRAGMENT_SF8_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_fragment_all_sf8',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])

def _load_all_fragment_medium(config=(8,256,64,4,4,True)):
    bm,bn,bk,stages,ctas,streamk=config
    source=_INDEXED_SOURCE.replace('kUseStreamK=true,kStreamKFp32=true',
        'kUseStreamK='+str(streamk).lower()+',kStreamKFp32='+str(streamk).lower()).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')
    digest=hashlib.sha256((source+repr(_ALL_FRAGMENT_MEDIUM_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_fragment_all_medium_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _ALL_FRAGMENT_MEDIUM_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(source)
    return load_jit('openk_fragment_all_medium',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','openk_indexed')],extra_include_paths=[str(root)],
        extra_cuda_cflags=['-O3','-ftz=false'])


def _all_fragment_bank(original):
    bank = dict(original)
    for name in ('w13', 'w2'):
        packed = bank[name]
        if packed.dtype != torch.int32 or not packed.is_contiguous():
            raise ValueError('Fragment repack requires contiguous int32 weight words')
        repacked, restored = torch.empty_like(packed), torch.empty_like(packed)
        grid = (triton.cdiv(packed.numel(), 1024),)
        _fragment_repack_words[grid](packed, repacked, packed.numel(), False, 1024)
        _fragment_repack_words[grid](repacked, restored, packed.numel(), True, 1024)
        if not torch.equal(packed, restored):
            raise ValueError('Lossless FP4 word round trip failed')
        bank[name] = repacked
    return bank


_all_fragment_previous_prepare = prepare


def prepare(weights):
    state = _all_fragment_previous_prepare(weights)
    if not state['pairwise_eligible']:
        return state
    bank = _all_fragment_bank(state['indexed_bank'])
    state['indexed_bank'] = bank
    for group in ('indexed', 'indexed_medium'):
        state[group + '_module'] = _load_all_fragment_medium(state[group + '_config'])
    small = state['sf8_small_state']
    if small is not None:
        small = dict(small)
        small_bank = dict(small['indexed_bank'])
        for name in ('w13', 'w2'):
            small_bank[name] = bank[name]
        small['indexed_bank'] = small_bank
        small['indexed_module'] = _load_all_fragment_small(small['indexed_config'])
        state['sf8_small_state'] = small
    if state['single_paired_eligible']:
        state['native_weights'] = _all_fragment_bank(state['native_weights'])
        state['mma_module'] = _load_all_fragment_native()
    return state


# Preserve selected SF8 math; fuse its final BF16 activation store.
_CE_HEADERS = dict(_ALL_FRAGMENT_SF8_HEADERS)
_CE_HEADERS['humming/kernel/humming.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n#define humming openk_small_epilogue_humming\n\n#include <humming/scheduler.cuh>\n#include <humming/utils/base.cuh>\n#include <humming/utils/storage.cuh>\n\n#include <humming/arith/mainloop_arith.cuh>\n\n#include <humming/epilogue/pipeline.cuh>\n#include <humming/memory/g2s_pipeline.cuh>\n#include <humming/memory/s2r_pipeline.cuh>\n#include <humming/mma/wgmma.cuh>\n#include <humming/mma/wmma.cuh>\n\n#include <type_traits>\n\n\ntemplate <\n    class MmaOpClass,\n    class ProblemShape, class BlockShape, class WarpShape,\n    class TuningConfig>\n__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(\n    const void *A,\n    const void *B,\n    void *C,\n    const void *BS,\n    const float *GS,\n    const uint32_t *sorted_ids_ptr,\n    const uint32_t *expert_ids_ptr,\n    const uint32_t *num_tokens_padded_ptr,\n    int *locks,\n    float *streamk_ws,\n    uint32_t shape_m,\n    uint32_t top_k) {\n\n  constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using Storage = SharedStorage<BlockShape, WarpShape, TuningConfig>;\n  using Scheduler = Scheduler<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using ProducerPipeline = ProducerPipeline<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using Consumer = ConsumerPipeline<TuningConfig>;\n  using Arithmetic = MainloopArithmetic<WarpShape>;\n  using MmaSync = WMMA<\n      MmaOpClass, Storage, Arithmetic,\n      WarpShape, TuningConfig>;\n  using WarpGroupMma = WGMMA<\n      MmaOpClass, Storage, Arithmetic,\n      BlockShape, WarpShape>;\n  using Mma = std::conditional_t<\n      MmaOpClass::kUseWgmma, WarpGroupMma, MmaSync>;\n  using Epilogue = EpiloguePipeline<\n      MmaOpClass, Storage, ProblemShape, BlockShape, WarpShape,\n      TuningConfig>;\n  using S2RMemoryPipeline = S2RMemoryPipeline<\n      Storage, Mma, BlockShape, WarpShape, TuningConfig>;\n\n  extern __shared__ int4 shared_memory[];\n  auto &smem = *reinterpret_cast<Storage *>(shared_memory);\n\n  auto scheduler = Scheduler(\n      smem, top_k, sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr);\n  auto mainloop_arith = Arithmetic();\n  auto mma = Mma(smem, mainloop_arith);\n  auto epilogue = Epilogue(smem, C, shape_m, top_k, locks, streamk_ws);\n  auto producer = ProducerPipeline(smem, A, B, BS, shape_m);\n  auto consumer = Consumer();\n  auto s2r_pipe = S2RMemoryPipeline(smem, mma);\n\n  __syncthreads();\n\n  while (scheduler.get_next_block()) {\n    mma.zero_accum();\n    __syncthreads();\n\n    uint32_t &slice_iters = scheduler.slice_iters;\n    // A stream-K segment starts partway into K; a data-parallel block has\n    // k_block_id == 0 and covers the whole reduction.\n    producer.seek(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);\n    epilogue.seek(scheduler.n_block_id);\n    epilogue.expert_scale=GS[scheduler.expert_id];\n    epilogue.set_streamk_state(\n        scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);\n    if constexpr (TuningConfig::kUseStreamK && TuningConfig::kStreamKFp32) {\n      epilogue.set_streamk_geometry(\n          scheduler.k_block_id, scheduler.streamk_mn_index * (ProblemShape::K / BlockShape::K),\n          scheduler.streamk_base, scheduler.streamk_iters_per_cta);\n    }\n\n    // swap-AB: count populated 8-token mma-N tiles of this m-block. Tokens are\n    // front-packed per expert with sentinel >= shape_m*top_k, so tile j is all\n    // padding iff its first token wr_row_index[8j] is the sentinel. Feeds the\n    // semi-static run() guard (see wmma.cuh): bounds j>=1 tiles to the populated\n    // count so 1-tile blocks stay correct, while j=0 always runs.\n    uint32_t num_token_tiles = 0;\n    if constexpr (Mma::kSwapAb) {\n      const uint32_t output_shape_m = shape_m * top_k;\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < Mma::kNumBColTiles; j++) {\n        if (smem.wr_row_index[MmaOpClass::MmaShape::N * j] < output_shape_m) {\n          num_token_tiles = j + 1;\n        }\n      }\n    }\n\n    producer.load_stage(0);\n    PRAGMA_UNROLL\n    for (uint32_t stage_id = 1; stage_id < MAX(kNumStages - 1, 2); stage_id++) {\n      producer.load_stage(stage_id, stage_id < slice_iters);\n    };\n\n    consumer.wait_stage();\n    s2r_pipe.load_stage_iter(0, 0);\n    mma.transform_b(0);\n\n    while (slice_iters) {\n      PRAGMA_UNROLL\n      for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n        constexpr uint32_t kPartMmaShapeK = 16;\n        constexpr uint32_t warp_k_iters = WarpShape::K / kPartMmaShapeK;\n\n        PRAGMA_UNROLL\n        for (uint32_t warp_k_iter_id = 0; warp_k_iter_id < warp_k_iters; warp_k_iter_id++) {\n          s2r_pipe.load_stage_iter(stage_id, warp_k_iter_id + 1);\n          mma.run(stage_id, warp_k_iter_id, num_token_tiles);\n          if (warp_k_iter_id == warp_k_iters - 2) {\n            if constexpr (kNumStages == 2) {\n              __syncthreads();\n              if (slice_iters > 1) consumer.wait_stage();\n              producer.load_stage(stage_id, slice_iters > kNumStages);\n            } else {\n              producer.load_stage(stage_id + kNumStages - 1, slice_iters >= kNumStages);\n              if (slice_iters > 1) consumer.wait_stage();\n            }\n          }\n\n          mma.transform_b((warp_k_iter_id + 1) % 2);\n        }\n\n        slice_iters--;\n        if (!slice_iters) break;\n      };\n    };\n\n    __syncthreads();\n    epilogue.call(mma.final_regs_c_as_ptr());\n  }\n};\n'
_CE_HEADERS['humming/epilogue/gmem_writer.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n\n#include <humming/utils/base.cuh>\n\n\n// Non-atomic add of two int4-packed BF16x2 registers.  Used on the serial-chain\n// stream-K path, where the lock already serializes the CTAs sharing a tile.\nCUDA_INLINE int4 reduce_add_bf162(int4 a, int4 b) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *bp = reinterpret_cast<__nv_bfloat162 *>(&b);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) ap[i] = __hadd2(ap[i], bp[i]);\n  return a;\n}\n\n// Atomic add of an int4-packed BF16x2 register into C.  Used on the counter\n// stream-K path, where CTAs accumulate concurrently.\nCUDA_INLINE void atomic_reduce_add_bf162(int4 a, int4 *dst) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *dp = reinterpret_cast<__nv_bfloat162 *>(dst);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) atomicAdd(&dp[i], ap[i]);\n}\n\n\n\n// Copied explicit SGLang fast-math formula from the peer\'s frozen SwiGLU prototype.\n// Preserve BF16 gate/up rounding before calling, and BF16 result rounding here.\n__device__ __forceinline__ __nv_bfloat16 ce_silu_mul(float g, float u) {\n  unsigned short h;\n  asm("{\\n\\t.reg .f32 t,e,d,s,p;\\n\\t"\n      "mul.ftz.f32 t, %1, 0fBFB8AA3B;\\n\\t"\n      "ex2.approx.ftz.f32 e, t;\\n\\t"\n      "add.ftz.f32 d, e, 0f3F800000;\\n\\t"\n      "div.approx.ftz.f32 s, %1, d;\\n\\t"\n      "mul.ftz.f32 p, %2, s;\\n\\t"\n      "cvt.rn.bf16.f32 %0, p;\\n\\t}"\n      : "=h"(h) : "f"(g), "f"(u));\n  return __ushort_as_bfloat16(h);\n}\n\n// Two BF16 values per word. Expanding their bits to FP32 is exact.\nCUDA_INLINE uint32_t ce_silu_word(uint32_t gate, uint32_t up) {\n  const float g0=__uint_as_float(gate<<16), g1=__uint_as_float(gate&0xffff0000u);\n  const float u0=__uint_as_float(up<<16), u1=__uint_as_float(up&0xffff0000u);\n  const uint32_t lo=__bfloat16_as_ushort(ce_silu_mul(g0,u0));\n  const uint32_t hi=__bfloat16_as_ushort(ce_silu_mul(g1,u1));\n  return lo|(hi<<16);\n}\n\nCUDA_INLINE int4 ce_silu_vector(int4 gate, int4 up) {\n  return make_int4(ce_silu_word(gate.x,up.x),ce_silu_word(gate.y,up.y),\n                   ce_silu_word(gate.z,up.z),ce_silu_word(gate.w,up.w));\n}\n\n\ntemplate <\n    class SharedStorage, class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass EpilogueGmemWriter {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  // FP32 stream-K reduction: only the last slice reaches write(), with the\n  // whole tile already summed, so it always plain-stores.\n  static constexpr bool kStreamKFp32 = TuningConfig::kStreamKFp32;\n\npublic:\n  SharedStorage &smem;\n  int4 *smem_ptr;\n  int4 *gmem_ptr_raw;\n  int4 *gmem_ptr;\n  uint32_t output_shape_m;\n\n  // Stream-K state, set per output tile before write(); slice_count==1 is the\n  // data-parallel fast path (plain store, no reduction).\n  uint32_t slice_count = 1;\n  uint32_t slice_id = 0;\n\n  CUDA_INLINE\n  EpilogueGmemWriter(\n      int4 *smem_ptr, void *output_ptr, SharedStorage &smem,\n      uint32_t shape_m, uint32_t top_k)\n      : smem(smem),\n        smem_ptr(smem_ptr),\n        gmem_ptr_raw(reinterpret_cast<int4 *>(output_ptr)),\n        output_shape_m(shape_m * top_k) {}\n\n  CUDA_INLINE\n  void set_streamk_state(uint32_t slice_count_, uint32_t slice_id_) {\n    slice_count = slice_count_;\n    slice_id = slice_id_;\n  }\n\n  CUDA_INLINE\n  void write() {\n    if constexpr (TuningConfig::kSiluFused) {\n      static_assert(ProblemShape::N==8192 && BlockShape::M==8 && BlockShape::N==128,\n                    "Fused epilogue requires paired 64-row atoms in the small tile");\n      static_assert(kUseStreamK && kStreamKFp32,\n                    "Activation runs only after the final FP32 reduction");\n      // The unchanged shared writer already rounded both halves to BF16.\n      constexpr uint32_t kHalfInt4s=BlockShape::M*BlockShape::N/16;\n      constexpr uint32_t kOutputStride=ProblemShape::N/16;\n      const uint32_t smem_base=offsetof(SharedStorage,reduce)/128%8;\n      PRAGMA_UNROLL\n      for(uint32_t i=0;i<CEIL_DIV(kHalfInt4s,kNumThreads);++i) {\n        const uint32_t index=threadIdx.x+i*kNumThreads;\n        if(index>=kHalfInt4s) continue;\n        const uint32_t gate_row=index/8, col=index%8;\n        const uint32_t up_row=(index+kHalfInt4s)/8;\n        const uint32_t gate_offset=gate_row*8+(col^((gate_row+smem_base)%8));\n        const uint32_t up_offset=up_row*8+(col^((up_row+smem_base)%8));\n        const uint32_t row=smem.wr_row_index[gate_row%BlockShape::M];\n        if(row>=output_shape_m) continue;\n        const uint32_t output_col=(gate_row/BlockShape::M)*8+col;\n        const int4 value=ce_silu_vector(smem_ptr[gate_offset],smem_ptr[up_offset]);\n        gmem_ptr[row*kOutputStride+output_col]=value;\n      }\n      return;\n    }\n    constexpr uint32_t kTotalWriteInt4s =\n        BlockShape::M * BlockShape::N * 2 / 16;\n    constexpr bool kEvenIterations =\n        kTotalWriteInt4s % kNumThreads == 0;\n    constexpr uint32_t kIterations =\n        CEIL_DIV(kTotalWriteInt4s, kNumThreads);\n    constexpr uint32_t kOutputStride = ProblemShape::N / 8;\n    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kIterations; ++i) {\n      const uint32_t smem_offset = threadIdx.x + kNumThreads * i;\n      if (!kEvenIterations && i == kIterations - 1 &&\n          smem_offset >= kTotalWriteInt4s) {\n        continue;\n      }\n\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t smem_col = smem_offset % 8;\n      const uint32_t smem_col_swizzled =\n          smem_col ^ ((smem_row + smem_base) % 8);\n      const uint32_t smem_offset_swizzled =\n          smem_row * 8 + smem_col_swizzled;\n      const uint32_t routed_row = smem.wr_row_index[smem_row % BlockShape::M];\n      const uint32_t output_col =\n          smem_row / BlockShape::M * 8 + smem_col;\n\n      if (routed_row >= output_shape_m) continue;\n\n      const uint32_t output_offset = routed_row * kOutputStride + output_col;\n      const int4 val = smem_ptr[smem_offset_swizzled];\n      if (!kUseStreamK || kStreamKFp32 || slice_count == 1 || slice_id == 0) {\n        // Data-parallel, or the segment that initializes this tile: plain store.\n        gmem_ptr[output_offset] = val;\n      } else if (slice_count > 3) {\n        // Many segments accumulate concurrently under the counter protocol.\n        atomic_reduce_add_bf162(val, &gmem_ptr[output_offset]);\n      } else {\n        // Few segments run serially under the chain protocol, so a plain\n        // read-modify-write is safe and cheaper than an atomic.\n        gmem_ptr[output_offset] =\n            reduce_add_bf162(val, gmem_ptr[output_offset]);\n      }\n    }\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t n_block_id) {\n    gmem_ptr = gmem_ptr_raw + n_block_id * (BlockShape::N * 2 / 16)\n        / (TuningConfig::kSiluFused ? 2 : 1);\n  }\n};\n'
_CE_NATIVE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <humming/kernel/humming.cuh>\nnamespace sglang {\nclass MmaOpClass { public:\n  static constexpr bool kUseWgmma = false;\n  using MmaShape = Shape<16, 8, 16>;\n  using ARegisters = uint32_t[4];\n  using BRegisters = uint32_t[2];\n  using CRegisters = float[4];\n\n  CUDA_INLINE\n  static void fma(uint32_t *a, uint32_t *b, float *c, float *d) {\n    asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),\n         "r"(b[0]),  "r"(b[1]),\n         "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])\n    );\n  };\n};\n\ntemplate<bool Fuse> struct CETuningConfig {\n static constexpr uint32_t kNumStages=4,kNumCtasPerSm=4,kNumThreads=64;\n static constexpr bool kSwapAb=true,kUseStreamK=true,kStreamKFp32=true,kSiluFused=Fuse;\n};\ntemplate<bool Fuse> void ce_launch(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView y,\n tvm::ffi::TensorView sorted,tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n using Config=CETuningConfig<Fuse>;\n using Block=Shape<8,128,64>;using Warp=Shape<8,64,64>;\n using Storage=SharedStorage<Block,Warp,Config>;\n auto kernel=humming<MmaOpClass,Shape<0,8192,4096>,Block,Warp,Config>;\n host::RuntimeCheck(x.size(1)==4096 && y.size(0)==x.size(0)*8);\n host::RuntimeCheck(y.size(1)==(Fuse?4096:8192));\n host::RuntimeCheck(sizeof(Storage)<=232448/4,"Small fused tile exceeds shared budget");\n host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n kernel<<<sms*4,Config::kNumThreads,sizeof(Storage),stream>>>(x.data_ptr(),w.data_ptr(),y.data_ptr(),sf.data_ptr(),\n   static_cast<float const*>(gs.data_ptr()),static_cast<uint32_t const*>(sorted.data_ptr()),\n   static_cast<uint32_t const*>(experts.data_ptr()),static_cast<uint32_t const*>(padded.data_ptr()),\n   static_cast<int*>(locks.data_ptr()),static_cast<float*>(workspace.data_ptr()),x.size(0),8);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\nvoid ce_run(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,\n tvm::ffi::TensorView gs,tvm::ffi::TensorView y,tvm::ffi::TensorView sorted,\n tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n ce_launch<true>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace);\n}\n// Untimed diagnostic entry: same permuted weights/mainloop, original BF16 store.\nvoid ce_control(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,\n tvm::ffi::TensorView gs,tvm::ffi::TensorView y,tvm::ffi::TensorView sorted,\n tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n ce_launch<false>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace);\n}\ntemplate<bool Fuse> void ce_resource_impl(int64_t *out) {\n using Config=CETuningConfig<Fuse>;\n using Block=Shape<8,128,64>;using Warp=Shape<8,64,64>;\n using Storage=SharedStorage<Block,Warp,Config>;\n auto kernel=humming<MmaOpClass,Shape<0,8192,4096>,Block,Warp,Config>;\n host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));\n cudaFuncAttributes attr;int blocks=0;\n host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr,kernel));\n host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,Config::kNumThreads,sizeof(Storage)));\n out[0]=attr.numRegs;out[1]=attr.localSizeBytes;out[2]=attr.sharedSizeBytes;\n out[3]=sizeof(Storage);out[4]=blocks;out[5]=Config::kNumThreads;out[6]=attr.maxThreadsPerBlock;\n}\nvoid ce_resources(tvm::ffi::TensorView output) {\n host::RuntimeCheck(output.device().device_type==1 && output.size(0)==14);\n auto out=static_cast<int64_t*>(output.data_ptr());\n ce_resource_impl<true>(out);ce_resource_impl<false>(out+7);\n}\n}\n'

_ce_previous_prepare = prepare
_ce_previous_kernel = kernel_fn


def _ce_load():
    digest=hashlib.sha256((_CE_NATIVE+repr(_CE_HEADERS)).encode()).hexdigest()[:16]
    root=Path(tempfile.gettempdir())/('openk_small_epilogue_'+digest)
    root.mkdir(exist_ok=True)
    for name,content in _CE_HEADERS.items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    entry=root/'entry.cuh';entry.write_text(_CE_NATIVE)
    return load_jit('openk_small_epilogue',digest,cuda_files=[str(entry)],
        cuda_wrappers=[('run','ce_run'),('control','ce_control'),('resources','ce_resources')],
        extra_include_paths=[str(root)],extra_cuda_cflags=['-O3','-ftz=false'])


def _ce_bank(original):
    bank=dict(original)
    atoms=torch.arange(64,device=bank['w13'].device,dtype=torch.int64)
    order=torch.stack((atoms,atoms+64),dim=1).reshape(128)
    inverse=torch.argsort(order)
    for name,width in (('w13',128),('w13_sf',64)):
        old=bank[name]
        view=old.view(32,256,128,width)
        paired=view.index_select(2,order)
        if not torch.equal(view,paired.index_select(2,inverse)):
            raise ValueError('Small epilogue lossless row permutation failed')
        bank[name]=paired.reshape_as(old)
    return bank


def _ce_install(state):
    state['ce_small_state']=None
    small=state['sf8_small_state']
    if small is None or small['indexed_config']!=(8,128,64,4,4,True):
        return state
    fused=dict(small)
    fused['indexed_bank']=_ce_bank(small['indexed_bank'])
    fused['ce_module']=_ce_load()
    metadata=torch.empty(14,device='cpu',dtype=torch.int64)
    fused['ce_module'].resources(metadata)
    fused['ce_resources']=metadata.reshape(2,7).tolist()
    state['ce_small_state']=fused
    return state


def prepare(weights):
    return _ce_install(_ce_previous_prepare(weights))


def ce_enabled(data,state):
    m,h=data['hidden_states'].shape
    cfg=data['config']
    return (1<m<64 and h==4096 and cfg['d_expert']==4096
            and cfg['local_start']==0 and cfg['local_count']==32
            and state['ce_small_state'] is not None)


def ce_components(data,state):
    x=data['hidden_states'];m,h=x.shape
    small=state['ce_small_state'];config=small['indexed_config']
    local,sorted_ids,experts,padded,locks=_moe_v2_aux_pack_routes(data['topk_ids'],config[0],2*small['indexed_sms']*config[4])
    mid=torch.empty((m*8,4096),device=x.device,dtype=x.dtype)
    down=torch.empty((m*8,h),device=x.device,dtype=x.dtype)
    bank=small['indexed_bank'];grid=small['indexed_sms']*config[4]
    workspace=torch.empty(grid*config[0]*config[1],device=x.device,dtype=torch.float32)
    small['ce_module'].run(x,bank['w13'],bank['w13_sf'],bank['w13_gs'],mid,
        sorted_ids,experts,padded,locks,workspace)
    small['indexed_module'].run(mid,bank['w2'],bank['w2_sf'],bank['w2_gs'],down,
        sorted_ids,experts,padded,locks,workspace,1,h)
    result=_small_m_finalize(down.view(m,8,h),data['topk_weights'],small['norm_w'],local)
    return result,dict(mid=mid,down=down,local=local,sorted=sorted_ids,experts=experts,
                       padded=padded,locks=locks,workspace=workspace)


def kernel_fn(data,state):
    if ce_enabled(data,state):
        return ce_components(data,state)[0]
    return _ce_previous_kernel(data,state)


# ---- moe_v2_aux_pack: donor block, byte-exact copy of kernels/muse_decode_layer/submission.py
# sha256 ba730c2ba8288c84f8cd11c382b1dbb25b384fa40988b097084db78aa220e1fc lines 2177-2207. Do not edit; the builder asserts equality.
_ROUTE_PACK_SOURCE = '\n#include <cuda_runtime.h>\n#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <type_traits>\nnamespace sglang {\n// All blocks independently derive the same expert offsets. No inter-block\n// barrier or persistent counters are needed. Stable rank preserves slot order.\ntemplate<int BM>\n__global__ __launch_bounds__(128) void openk_route_pack(\n    const int* __restrict__ ids, int* __restrict__ local, int* __restrict__ sorted,\n    int* __restrict__ experts, int* __restrict__ padded, int* __restrict__ locks,\n    int pairs, int lock_count) {\n  const int e=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32;\n  __shared__ int counts[32], warp_counts[4], own_offset, own_padded, running;\n  if(tid<32) counts[tid]=0;\n  if(tid==0) running=0;\n  for(int j=e*128+tid;j<lock_count;j+=32*128) locks[j]=0;\n  __syncthreads();\n  for(int slot=tid;slot<pairs;slot+=128) {\n    const int id=ids[slot];\n    if(id>=0 && id<32) atomicAdd(counts+id,1);\n    if(e==0) local[slot]=(id>=0 && id<32)?id:-1;\n  }\n  __syncthreads();\n  if(tid<32) {\n    const int own=((counts[tid]+BM-1)/BM)*BM;\n    int prefix=own;\n    #pragma unroll\n    for(int shift=1;shift<32;shift*=2) {\n      const int previous=__shfl_up_sync(0xffffffff,prefix,shift);\n      if(lane>=shift) prefix+=previous;\n    }\n    if(tid==e) { own_offset=prefix-own; own_padded=own; }\n    if(e==0 && tid==31) *padded=prefix;\n  }\n  __syncthreads();\n  const int offset=own_offset, size=own_padded;\n  for(int j=tid;j<size;j+=128) sorted[offset+j]=pairs;\n  for(int j=tid;j<size/BM;j+=128) experts[offset/BM+j]=e;\n  __syncthreads();\n  for(int base=0;base<pairs;base+=128) {\n    const int slot=base+tid;\n    const bool live=slot<pairs && ids[slot]==e;\n    const unsigned mask=__ballot_sync(0xffffffff,live);\n    const int rank=__popc(mask&((1u<<lane)-1));\n    if(lane==0) warp_counts[warp]=__popc(mask);\n    __syncthreads();\n    int before=0,total=0;\n    #pragma unroll\n    for(int r=0;r<4;++r) { if(r<warp) before+=warp_counts[r]; total+=warp_counts[r]; }\n    const int position=offset+running+before+rank;\n    if(live) sorted[position]=slot;\n    __syncthreads();\n    if(tid==0) running+=total;\n    __syncthreads();\n  }\n}\nvoid route_pack(tvm::ffi::TensorView ids,tvm::ffi::TensorView local,\n    tvm::ffi::TensorView sorted,tvm::ffi::TensorView experts,\n    tvm::ffi::TensorView padded,tvm::ffi::TensorView locks,int64_t bm) {\n  auto stream=host::LaunchKernel::resolve_device(ids.device());\n  const int pairs=ids.size(0)*ids.size(1), lock_count=locks.size(0);\n  const auto launch=[&](auto tag) {\n    openk_route_pack<decltype(tag)::value><<<32,128,0,stream>>>(\n      static_cast<const int*>(ids.data_ptr()),static_cast<int*>(local.data_ptr()),\n      static_cast<int*>(sorted.data_ptr()),static_cast<int*>(experts.data_ptr()),\n      static_cast<int*>(padded.data_ptr()),static_cast<int*>(locks.data_ptr()),pairs,lock_count);\n  };\n  if(bm==8) launch(std::integral_constant<int,8>{});\n  else if(bm==16) launch(std::integral_constant<int,16>{});\n  else if(bm==24) launch(std::integral_constant<int,24>{});\n  else launch(std::integral_constant<int,32>{});\n  host::RuntimeDeviceCheck(cudaGetLastError());\n}\n}\n'


@functools.lru_cache(None)
def _load_route_pack():
    digest = hashlib.sha256(_ROUTE_PACK_SOURCE.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ("openk_route_pack_" + digest + ".cuh")
    source.write_text(_ROUTE_PACK_SOURCE)
    return load_jit("openk_route_pack", digest, cuda_files=[str(source)],
                    cuda_wrappers=[("run", "route_pack")], extra_cuda_cflags=["-O3", "-ftz=false"])


_route_pack_prepare_previous = prepare


def prepare(weights):
    state = _route_pack_prepare_previous(weights)
    _load_route_pack()
    return state


def _packed_routes_with_locks(ids, block, lock_count):
    pairs = ids.numel()
    capacity = pairs + 32 * (block - 1)
    local = torch.empty_like(ids, dtype=torch.int32)
    sorted_ids = torch.empty(capacity, device=ids.device, dtype=torch.int32)
    experts = torch.empty(triton.cdiv(capacity, block), device=ids.device, dtype=torch.int32)
    padded = torch.empty(1, device=ids.device, dtype=torch.int32)
    locks = torch.empty(lock_count, device=ids.device, dtype=torch.int32)
    _load_route_pack().run(ids, local, sorted_ids, experts, padded, locks, block)
    return local, sorted_ids, experts, padded, locks


# moe_v2_aux_pack thin wrapper (not donor text). The donor kernel reads int32
# [M,8] ids as a raw pointer and supports BM 8/16/24/32 with a fixed 32-expert
# grid; anything else keeps C1's original two-kernel compaction and lock fill.
def _moe_v2_aux_pack_routes(ids, block, lock_count):
    if (ids.dtype == torch.int32 and ids.dim() == 2 and ids.is_contiguous()
            and block in (8, 16, 24, 32) and lock_count > 0):
        return _packed_routes_with_locks(ids, block, lock_count)
    local, sorted_ids, experts, padded = _local_compact_routes(ids, 0, 32, block)
    locks = torch.zeros(lock_count, device=ids.device, dtype=torch.int32)
    return local, sorted_ids, experts, padded, locks

# ---- moe_v2_swiglu_large_p2: C1's fused SwiGLU up epilogue on the M64-512 indexed paths (appended block) ----
# results/fanout-claude/moe-big-lever/recommendation.md section 3 (P2). The selected medium (BM16/BN256, FP32
# Stream-K) and large (BM24/BN256, complete K) up GEMMs write silu(gate)*up into mid with C1's writer: _CE_HEADERS'
# humming.cuh and gmem_writer.cuh with a unique kernel name and two relaxed asserts (BN%128; Stream-K only with the
# FP32 reduction). Untimed prepare losslessly interleaves 128-row (BN/2) gate/up atoms of the consumed w13 bank.
# Mainloop, tile, stages, CTAs/SM, Stream-K flag, grid, workspace, locks, routes, down GEMM and finalize are the
# selected ones; the up buffer and the act_and_mul launch go away. Undo: delete this block.
_CL_MEDIUM_HEADERS = dict(_ALL_FRAGMENT_MEDIUM_HEADERS)
_CL_MEDIUM_HEADERS['humming/kernel/humming.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n#define humming openk_large_epilogue_humming_medium\n\n#include <humming/scheduler.cuh>\n#include <humming/utils/base.cuh>\n#include <humming/utils/storage.cuh>\n\n#include <humming/arith/mainloop_arith.cuh>\n\n#include <humming/epilogue/pipeline.cuh>\n#include <humming/memory/g2s_pipeline.cuh>\n#include <humming/memory/s2r_pipeline.cuh>\n#include <humming/mma/wgmma.cuh>\n#include <humming/mma/wmma.cuh>\n\n#include <type_traits>\n\n\ntemplate <\n    class MmaOpClass,\n    class ProblemShape, class BlockShape, class WarpShape,\n    class TuningConfig>\n__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(\n    const void *A,\n    const void *B,\n    void *C,\n    const void *BS,\n    const float *GS,\n    const uint32_t *sorted_ids_ptr,\n    const uint32_t *expert_ids_ptr,\n    const uint32_t *num_tokens_padded_ptr,\n    int *locks,\n    float *streamk_ws,\n    uint32_t shape_m,\n    uint32_t top_k) {\n\n  constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using Storage = SharedStorage<BlockShape, WarpShape, TuningConfig>;\n  using Scheduler = Scheduler<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using ProducerPipeline = ProducerPipeline<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using Consumer = ConsumerPipeline<TuningConfig>;\n  using Arithmetic = MainloopArithmetic<WarpShape>;\n  using MmaSync = WMMA<\n      MmaOpClass, Storage, Arithmetic,\n      WarpShape, TuningConfig>;\n  using WarpGroupMma = WGMMA<\n      MmaOpClass, Storage, Arithmetic,\n      BlockShape, WarpShape>;\n  using Mma = std::conditional_t<\n      MmaOpClass::kUseWgmma, WarpGroupMma, MmaSync>;\n  using Epilogue = EpiloguePipeline<\n      MmaOpClass, Storage, ProblemShape, BlockShape, WarpShape,\n      TuningConfig>;\n  using S2RMemoryPipeline = S2RMemoryPipeline<\n      Storage, Mma, BlockShape, WarpShape, TuningConfig>;\n\n  extern __shared__ int4 shared_memory[];\n  auto &smem = *reinterpret_cast<Storage *>(shared_memory);\n\n  auto scheduler = Scheduler(\n      smem, top_k, sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr);\n  auto mainloop_arith = Arithmetic();\n  auto mma = Mma(smem, mainloop_arith);\n  auto epilogue = Epilogue(smem, C, shape_m, top_k, locks, streamk_ws);\n  auto producer = ProducerPipeline(smem, A, B, BS, shape_m);\n  auto consumer = Consumer();\n  auto s2r_pipe = S2RMemoryPipeline(smem, mma);\n\n  __syncthreads();\n\n  while (scheduler.get_next_block()) {\n    mma.zero_accum();\n    __syncthreads();\n\n    uint32_t &slice_iters = scheduler.slice_iters;\n    // A stream-K segment starts partway into K; a data-parallel block has\n    // k_block_id == 0 and covers the whole reduction.\n    producer.seek(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);\n    epilogue.seek(scheduler.n_block_id);\n    epilogue.expert_scale=GS[scheduler.expert_id];\n    epilogue.set_streamk_state(\n        scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);\n    if constexpr (TuningConfig::kUseStreamK && TuningConfig::kStreamKFp32) {\n      epilogue.set_streamk_geometry(\n          scheduler.k_block_id, scheduler.streamk_mn_index * (ProblemShape::K / BlockShape::K),\n          scheduler.streamk_base, scheduler.streamk_iters_per_cta);\n    }\n\n    // swap-AB: count populated 8-token mma-N tiles of this m-block. Tokens are\n    // front-packed per expert with sentinel >= shape_m*top_k, so tile j is all\n    // padding iff its first token wr_row_index[8j] is the sentinel. Feeds the\n    // semi-static run() guard (see wmma.cuh): bounds j>=1 tiles to the populated\n    // count so 1-tile blocks stay correct, while j=0 always runs.\n    uint32_t num_token_tiles = 0;\n    if constexpr (Mma::kSwapAb) {\n      const uint32_t output_shape_m = shape_m * top_k;\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < Mma::kNumBColTiles; j++) {\n        if (smem.wr_row_index[MmaOpClass::MmaShape::N * j] < output_shape_m) {\n          num_token_tiles = j + 1;\n        }\n      }\n    }\n\n    producer.load_stage(0);\n    PRAGMA_UNROLL\n    for (uint32_t stage_id = 1; stage_id < MAX(kNumStages - 1, 2); stage_id++) {\n      producer.load_stage(stage_id, stage_id < slice_iters);\n    };\n\n    consumer.wait_stage();\n    s2r_pipe.load_stage_iter(0, 0);\n    mma.transform_b(0);\n\n    while (slice_iters) {\n      PRAGMA_UNROLL\n      for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n        constexpr uint32_t kPartMmaShapeK = 16;\n        constexpr uint32_t warp_k_iters = WarpShape::K / kPartMmaShapeK;\n\n        PRAGMA_UNROLL\n        for (uint32_t warp_k_iter_id = 0; warp_k_iter_id < warp_k_iters; warp_k_iter_id++) {\n          s2r_pipe.load_stage_iter(stage_id, warp_k_iter_id + 1);\n          mma.run(stage_id, warp_k_iter_id, num_token_tiles);\n          if (warp_k_iter_id == warp_k_iters - 2) {\n            if constexpr (kNumStages == 2) {\n              __syncthreads();\n              if (slice_iters > 1) consumer.wait_stage();\n              producer.load_stage(stage_id, slice_iters > kNumStages);\n            } else {\n              producer.load_stage(stage_id + kNumStages - 1, slice_iters >= kNumStages);\n              if (slice_iters > 1) consumer.wait_stage();\n            }\n          }\n\n          mma.transform_b((warp_k_iter_id + 1) % 2);\n        }\n\n        slice_iters--;\n        if (!slice_iters) break;\n      };\n    };\n\n    __syncthreads();\n    epilogue.call(mma.final_regs_c_as_ptr());\n  }\n};\n'
_CL_MEDIUM_HEADERS['humming/epilogue/gmem_writer.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n\n#include <humming/utils/base.cuh>\n\n\n// Non-atomic add of two int4-packed BF16x2 registers.  Used on the serial-chain\n// stream-K path, where the lock already serializes the CTAs sharing a tile.\nCUDA_INLINE int4 reduce_add_bf162(int4 a, int4 b) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *bp = reinterpret_cast<__nv_bfloat162 *>(&b);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) ap[i] = __hadd2(ap[i], bp[i]);\n  return a;\n}\n\n// Atomic add of an int4-packed BF16x2 register into C.  Used on the counter\n// stream-K path, where CTAs accumulate concurrently.\nCUDA_INLINE void atomic_reduce_add_bf162(int4 a, int4 *dst) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *dp = reinterpret_cast<__nv_bfloat162 *>(dst);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) atomicAdd(&dp[i], ap[i]);\n}\n\n\n\n// Copied explicit SGLang fast-math formula from the peer\'s frozen SwiGLU prototype.\n// Preserve BF16 gate/up rounding before calling, and BF16 result rounding here.\n__device__ __forceinline__ __nv_bfloat16 ce_silu_mul(float g, float u) {\n  unsigned short h;\n  asm("{\\n\\t.reg .f32 t,e,d,s,p;\\n\\t"\n      "mul.ftz.f32 t, %1, 0fBFB8AA3B;\\n\\t"\n      "ex2.approx.ftz.f32 e, t;\\n\\t"\n      "add.ftz.f32 d, e, 0f3F800000;\\n\\t"\n      "div.approx.ftz.f32 s, %1, d;\\n\\t"\n      "mul.ftz.f32 p, %2, s;\\n\\t"\n      "cvt.rn.bf16.f32 %0, p;\\n\\t}"\n      : "=h"(h) : "f"(g), "f"(u));\n  return __ushort_as_bfloat16(h);\n}\n\n// Two BF16 values per word. Expanding their bits to FP32 is exact.\nCUDA_INLINE uint32_t ce_silu_word(uint32_t gate, uint32_t up) {\n  const float g0=__uint_as_float(gate<<16), g1=__uint_as_float(gate&0xffff0000u);\n  const float u0=__uint_as_float(up<<16), u1=__uint_as_float(up&0xffff0000u);\n  const uint32_t lo=__bfloat16_as_ushort(ce_silu_mul(g0,u0));\n  const uint32_t hi=__bfloat16_as_ushort(ce_silu_mul(g1,u1));\n  return lo|(hi<<16);\n}\n\nCUDA_INLINE int4 ce_silu_vector(int4 gate, int4 up) {\n  return make_int4(ce_silu_word(gate.x,up.x),ce_silu_word(gate.y,up.y),\n                   ce_silu_word(gate.z,up.z),ce_silu_word(gate.w,up.w));\n}\n\n\ntemplate <\n    class SharedStorage, class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass EpilogueGmemWriter {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  // FP32 stream-K reduction: only the last slice reaches write(), with the\n  // whole tile already summed, so it always plain-stores.\n  static constexpr bool kStreamKFp32 = TuningConfig::kStreamKFp32;\n\npublic:\n  SharedStorage &smem;\n  int4 *smem_ptr;\n  int4 *gmem_ptr_raw;\n  int4 *gmem_ptr;\n  uint32_t output_shape_m;\n\n  // Stream-K state, set per output tile before write(); slice_count==1 is the\n  // data-parallel fast path (plain store, no reduction).\n  uint32_t slice_count = 1;\n  uint32_t slice_id = 0;\n\n  CUDA_INLINE\n  EpilogueGmemWriter(\n      int4 *smem_ptr, void *output_ptr, SharedStorage &smem,\n      uint32_t shape_m, uint32_t top_k)\n      : smem(smem),\n        smem_ptr(smem_ptr),\n        gmem_ptr_raw(reinterpret_cast<int4 *>(output_ptr)),\n        output_shape_m(shape_m * top_k) {}\n\n  CUDA_INLINE\n  void set_streamk_state(uint32_t slice_count_, uint32_t slice_id_) {\n    slice_count = slice_count_;\n    slice_id = slice_id_;\n  }\n\n  CUDA_INLINE\n  void write() {\n    if constexpr (TuningConfig::kSiluFused) {\n      static_assert(ProblemShape::N==8192 && BlockShape::N%128==0,\n                    "Fused epilogue requires BN/2 gate rows then BN/2 up rows per tile");\n      static_assert(!kUseStreamK || kStreamKFp32,\n                    "Activation runs only after the final FP32 reduction");\n      // The unchanged shared writer already rounded both halves to BF16.\n      constexpr uint32_t kHalfInt4s=BlockShape::M*BlockShape::N/16;\n      constexpr uint32_t kOutputStride=ProblemShape::N/16;\n      const uint32_t smem_base=offsetof(SharedStorage,reduce)/128%8;\n      PRAGMA_UNROLL\n      for(uint32_t i=0;i<CEIL_DIV(kHalfInt4s,kNumThreads);++i) {\n        const uint32_t index=threadIdx.x+i*kNumThreads;\n        if(index>=kHalfInt4s) continue;\n        const uint32_t gate_row=index/8, col=index%8;\n        const uint32_t up_row=(index+kHalfInt4s)/8;\n        const uint32_t gate_offset=gate_row*8+(col^((gate_row+smem_base)%8));\n        const uint32_t up_offset=up_row*8+(col^((up_row+smem_base)%8));\n        const uint32_t row=smem.wr_row_index[gate_row%BlockShape::M];\n        if(row>=output_shape_m) continue;\n        const uint32_t output_col=(gate_row/BlockShape::M)*8+col;\n        const int4 value=ce_silu_vector(smem_ptr[gate_offset],smem_ptr[up_offset]);\n        gmem_ptr[row*kOutputStride+output_col]=value;\n      }\n      return;\n    }\n    constexpr uint32_t kTotalWriteInt4s =\n        BlockShape::M * BlockShape::N * 2 / 16;\n    constexpr bool kEvenIterations =\n        kTotalWriteInt4s % kNumThreads == 0;\n    constexpr uint32_t kIterations =\n        CEIL_DIV(kTotalWriteInt4s, kNumThreads);\n    constexpr uint32_t kOutputStride = ProblemShape::N / 8;\n    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kIterations; ++i) {\n      const uint32_t smem_offset = threadIdx.x + kNumThreads * i;\n      if (!kEvenIterations && i == kIterations - 1 &&\n          smem_offset >= kTotalWriteInt4s) {\n        continue;\n      }\n\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t smem_col = smem_offset % 8;\n      const uint32_t smem_col_swizzled =\n          smem_col ^ ((smem_row + smem_base) % 8);\n      const uint32_t smem_offset_swizzled =\n          smem_row * 8 + smem_col_swizzled;\n      const uint32_t routed_row = smem.wr_row_index[smem_row % BlockShape::M];\n      const uint32_t output_col =\n          smem_row / BlockShape::M * 8 + smem_col;\n\n      if (routed_row >= output_shape_m) continue;\n\n      const uint32_t output_offset = routed_row * kOutputStride + output_col;\n      const int4 val = smem_ptr[smem_offset_swizzled];\n      if (!kUseStreamK || kStreamKFp32 || slice_count == 1 || slice_id == 0) {\n        // Data-parallel, or the segment that initializes this tile: plain store.\n        gmem_ptr[output_offset] = val;\n      } else if (slice_count > 3) {\n        // Many segments accumulate concurrently under the counter protocol.\n        atomic_reduce_add_bf162(val, &gmem_ptr[output_offset]);\n      } else {\n        // Few segments run serially under the chain protocol, so a plain\n        // read-modify-write is safe and cheaper than an atomic.\n        gmem_ptr[output_offset] =\n            reduce_add_bf162(val, gmem_ptr[output_offset]);\n      }\n    }\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t n_block_id) {\n    gmem_ptr = gmem_ptr_raw + n_block_id * (BlockShape::N * 2 / 16)\n        / (TuningConfig::kSiluFused ? 2 : 1);\n  }\n};\n'
_CL_LARGE_HEADERS = dict(_FRAGMENT_HEADERS)
_CL_LARGE_HEADERS['humming/kernel/humming.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n#define humming openk_large_epilogue_humming_large\n\n#include <humming/scheduler.cuh>\n#include <humming/utils/base.cuh>\n#include <humming/utils/storage.cuh>\n\n#include <humming/arith/mainloop_arith.cuh>\n\n#include <humming/epilogue/pipeline.cuh>\n#include <humming/memory/g2s_pipeline.cuh>\n#include <humming/memory/s2r_pipeline.cuh>\n#include <humming/mma/wgmma.cuh>\n#include <humming/mma/wmma.cuh>\n\n#include <type_traits>\n\n\ntemplate <\n    class MmaOpClass,\n    class ProblemShape, class BlockShape, class WarpShape,\n    class TuningConfig>\n__global__ __launch_bounds__(TuningConfig::kNumThreads, TuningConfig::kNumCtasPerSm) void humming(\n    const void *A,\n    const void *B,\n    void *C,\n    const void *BS,\n    const float *GS,\n    const uint32_t *sorted_ids_ptr,\n    const uint32_t *expert_ids_ptr,\n    const uint32_t *num_tokens_padded_ptr,\n    int *locks,\n    float *streamk_ws,\n    uint32_t shape_m,\n    uint32_t top_k) {\n\n  constexpr uint32_t kNumStages = TuningConfig::kNumStages;\n\n  using Storage = SharedStorage<BlockShape, WarpShape, TuningConfig>;\n  using Scheduler = Scheduler<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using ProducerPipeline = ProducerPipeline<\n      Storage, ProblemShape, BlockShape, TuningConfig>;\n  using Consumer = ConsumerPipeline<TuningConfig>;\n  using Arithmetic = MainloopArithmetic<WarpShape>;\n  using MmaSync = WMMA<\n      MmaOpClass, Storage, Arithmetic,\n      WarpShape, TuningConfig>;\n  using WarpGroupMma = WGMMA<\n      MmaOpClass, Storage, Arithmetic,\n      BlockShape, WarpShape>;\n  using Mma = std::conditional_t<\n      MmaOpClass::kUseWgmma, WarpGroupMma, MmaSync>;\n  using Epilogue = EpiloguePipeline<\n      MmaOpClass, Storage, ProblemShape, BlockShape, WarpShape,\n      TuningConfig>;\n  using S2RMemoryPipeline = S2RMemoryPipeline<\n      Storage, Mma, BlockShape, WarpShape, TuningConfig>;\n\n  extern __shared__ int4 shared_memory[];\n  auto &smem = *reinterpret_cast<Storage *>(shared_memory);\n\n  auto scheduler = Scheduler(\n      smem, top_k, sorted_ids_ptr, expert_ids_ptr, num_tokens_padded_ptr);\n  auto mainloop_arith = Arithmetic();\n  auto mma = Mma(smem, mainloop_arith);\n  auto epilogue = Epilogue(smem, C, shape_m, top_k, locks, streamk_ws);\n  auto producer = ProducerPipeline(smem, A, B, BS, shape_m);\n  auto consumer = Consumer();\n  auto s2r_pipe = S2RMemoryPipeline(smem, mma);\n\n  __syncthreads();\n\n  while (scheduler.get_next_block()) {\n    mma.zero_accum();\n    __syncthreads();\n\n    uint32_t &slice_iters = scheduler.slice_iters;\n    // A stream-K segment starts partway into K; a data-parallel block has\n    // k_block_id == 0 and covers the whole reduction.\n    producer.seek(scheduler.expert_id, scheduler.n_block_id, scheduler.k_block_id);\n    epilogue.seek(scheduler.n_block_id);\n    epilogue.expert_scale=GS[scheduler.expert_id];\n    epilogue.set_streamk_state(\n        scheduler.slice_count, scheduler.slice_id, scheduler.locks_offset);\n    if constexpr (TuningConfig::kUseStreamK && TuningConfig::kStreamKFp32) {\n      epilogue.set_streamk_geometry(\n          scheduler.k_block_id, scheduler.streamk_mn_index * (ProblemShape::K / BlockShape::K),\n          scheduler.streamk_base, scheduler.streamk_iters_per_cta);\n    }\n\n    // swap-AB: count populated 8-token mma-N tiles of this m-block. Tokens are\n    // front-packed per expert with sentinel >= shape_m*top_k, so tile j is all\n    // padding iff its first token wr_row_index[8j] is the sentinel. Feeds the\n    // semi-static run() guard (see wmma.cuh): bounds j>=1 tiles to the populated\n    // count so 1-tile blocks stay correct, while j=0 always runs.\n    uint32_t num_token_tiles = 0;\n    if constexpr (Mma::kSwapAb) {\n      const uint32_t output_shape_m = shape_m * top_k;\n      PRAGMA_UNROLL\n      for (uint32_t j = 0; j < Mma::kNumBColTiles; j++) {\n        if (smem.wr_row_index[MmaOpClass::MmaShape::N * j] < output_shape_m) {\n          num_token_tiles = j + 1;\n        }\n      }\n    }\n\n    producer.load_stage(0);\n    PRAGMA_UNROLL\n    for (uint32_t stage_id = 1; stage_id < MAX(kNumStages - 1, 2); stage_id++) {\n      producer.load_stage(stage_id, stage_id < slice_iters);\n    };\n\n    consumer.wait_stage();\n    s2r_pipe.load_stage_iter(0, 0);\n    mma.transform_b(0);\n\n    while (slice_iters) {\n      PRAGMA_UNROLL\n      for (uint32_t stage_id = 0; stage_id < kNumStages; stage_id++) {\n        constexpr uint32_t kPartMmaShapeK = 16;\n        constexpr uint32_t warp_k_iters = WarpShape::K / kPartMmaShapeK;\n\n        PRAGMA_UNROLL\n        for (uint32_t warp_k_iter_id = 0; warp_k_iter_id < warp_k_iters; warp_k_iter_id++) {\n          s2r_pipe.load_stage_iter(stage_id, warp_k_iter_id + 1);\n          mma.run(stage_id, warp_k_iter_id, num_token_tiles);\n          if (warp_k_iter_id == warp_k_iters - 2) {\n            if constexpr (kNumStages == 2) {\n              __syncthreads();\n              if (slice_iters > 1) consumer.wait_stage();\n              producer.load_stage(stage_id, slice_iters > kNumStages);\n            } else {\n              producer.load_stage(stage_id + kNumStages - 1, slice_iters >= kNumStages);\n              if (slice_iters > 1) consumer.wait_stage();\n            }\n          }\n\n          mma.transform_b((warp_k_iter_id + 1) % 2);\n        }\n\n        slice_iters--;\n        if (!slice_iters) break;\n      };\n    };\n\n    __syncthreads();\n    epilogue.call(mma.final_regs_c_as_ptr());\n  }\n};\n'
_CL_LARGE_HEADERS['humming/epilogue/gmem_writer.cuh'] = '// Derived from inclusionAI/humming; modified for chord_kernels.\n\n#pragma once\n\n#include <cuda_bf16.h>\n\n#include <humming/utils/base.cuh>\n\n\n// Non-atomic add of two int4-packed BF16x2 registers.  Used on the serial-chain\n// stream-K path, where the lock already serializes the CTAs sharing a tile.\nCUDA_INLINE int4 reduce_add_bf162(int4 a, int4 b) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *bp = reinterpret_cast<__nv_bfloat162 *>(&b);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) ap[i] = __hadd2(ap[i], bp[i]);\n  return a;\n}\n\n// Atomic add of an int4-packed BF16x2 register into C.  Used on the counter\n// stream-K path, where CTAs accumulate concurrently.\nCUDA_INLINE void atomic_reduce_add_bf162(int4 a, int4 *dst) {\n  __nv_bfloat162 *ap = reinterpret_cast<__nv_bfloat162 *>(&a);\n  __nv_bfloat162 *dp = reinterpret_cast<__nv_bfloat162 *>(dst);\n  PRAGMA_UNROLL\n  for (uint32_t i = 0; i < sizeof(int4) / 4; ++i) atomicAdd(&dp[i], ap[i]);\n}\n\n\n\n// Copied explicit SGLang fast-math formula from the peer\'s frozen SwiGLU prototype.\n// Preserve BF16 gate/up rounding before calling, and BF16 result rounding here.\n__device__ __forceinline__ __nv_bfloat16 ce_silu_mul(float g, float u) {\n  unsigned short h;\n  asm("{\\n\\t.reg .f32 t,e,d,s,p;\\n\\t"\n      "mul.ftz.f32 t, %1, 0fBFB8AA3B;\\n\\t"\n      "ex2.approx.ftz.f32 e, t;\\n\\t"\n      "add.ftz.f32 d, e, 0f3F800000;\\n\\t"\n      "div.approx.ftz.f32 s, %1, d;\\n\\t"\n      "mul.ftz.f32 p, %2, s;\\n\\t"\n      "cvt.rn.bf16.f32 %0, p;\\n\\t}"\n      : "=h"(h) : "f"(g), "f"(u));\n  return __ushort_as_bfloat16(h);\n}\n\n// Two BF16 values per word. Expanding their bits to FP32 is exact.\nCUDA_INLINE uint32_t ce_silu_word(uint32_t gate, uint32_t up) {\n  const float g0=__uint_as_float(gate<<16), g1=__uint_as_float(gate&0xffff0000u);\n  const float u0=__uint_as_float(up<<16), u1=__uint_as_float(up&0xffff0000u);\n  const uint32_t lo=__bfloat16_as_ushort(ce_silu_mul(g0,u0));\n  const uint32_t hi=__bfloat16_as_ushort(ce_silu_mul(g1,u1));\n  return lo|(hi<<16);\n}\n\nCUDA_INLINE int4 ce_silu_vector(int4 gate, int4 up) {\n  return make_int4(ce_silu_word(gate.x,up.x),ce_silu_word(gate.y,up.y),\n                   ce_silu_word(gate.z,up.z),ce_silu_word(gate.w,up.w));\n}\n\n\ntemplate <\n    class SharedStorage, class ProblemShape, class BlockShape,\n    class TuningConfig>\nclass EpilogueGmemWriter {\nprivate:\n  static constexpr uint32_t kNumThreads = TuningConfig::kNumThreads;\n  static constexpr bool kUseStreamK = TuningConfig::kUseStreamK;\n  // FP32 stream-K reduction: only the last slice reaches write(), with the\n  // whole tile already summed, so it always plain-stores.\n  static constexpr bool kStreamKFp32 = TuningConfig::kStreamKFp32;\n\npublic:\n  SharedStorage &smem;\n  int4 *smem_ptr;\n  int4 *gmem_ptr_raw;\n  int4 *gmem_ptr;\n  uint32_t output_shape_m;\n\n  // Stream-K state, set per output tile before write(); slice_count==1 is the\n  // data-parallel fast path (plain store, no reduction).\n  uint32_t slice_count = 1;\n  uint32_t slice_id = 0;\n\n  CUDA_INLINE\n  EpilogueGmemWriter(\n      int4 *smem_ptr, void *output_ptr, SharedStorage &smem,\n      uint32_t shape_m, uint32_t top_k)\n      : smem(smem),\n        smem_ptr(smem_ptr),\n        gmem_ptr_raw(reinterpret_cast<int4 *>(output_ptr)),\n        output_shape_m(shape_m * top_k) {}\n\n  CUDA_INLINE\n  void set_streamk_state(uint32_t slice_count_, uint32_t slice_id_) {\n    slice_count = slice_count_;\n    slice_id = slice_id_;\n  }\n\n  CUDA_INLINE\n  void write() {\n    if constexpr (TuningConfig::kSiluFused) {\n      static_assert(ProblemShape::N==8192 && BlockShape::N%128==0,\n                    "Fused epilogue requires BN/2 gate rows then BN/2 up rows per tile");\n      static_assert(!kUseStreamK || kStreamKFp32,\n                    "Activation runs only after the final FP32 reduction");\n      // The unchanged shared writer already rounded both halves to BF16.\n      constexpr uint32_t kHalfInt4s=BlockShape::M*BlockShape::N/16;\n      constexpr uint32_t kOutputStride=ProblemShape::N/16;\n      const uint32_t smem_base=offsetof(SharedStorage,reduce)/128%8;\n      PRAGMA_UNROLL\n      for(uint32_t i=0;i<CEIL_DIV(kHalfInt4s,kNumThreads);++i) {\n        const uint32_t index=threadIdx.x+i*kNumThreads;\n        if(index>=kHalfInt4s) continue;\n        const uint32_t gate_row=index/8, col=index%8;\n        const uint32_t up_row=(index+kHalfInt4s)/8;\n        const uint32_t gate_offset=gate_row*8+(col^((gate_row+smem_base)%8));\n        const uint32_t up_offset=up_row*8+(col^((up_row+smem_base)%8));\n        const uint32_t row=smem.wr_row_index[gate_row%BlockShape::M];\n        if(row>=output_shape_m) continue;\n        const uint32_t output_col=(gate_row/BlockShape::M)*8+col;\n        const int4 value=ce_silu_vector(smem_ptr[gate_offset],smem_ptr[up_offset]);\n        gmem_ptr[row*kOutputStride+output_col]=value;\n      }\n      return;\n    }\n    constexpr uint32_t kTotalWriteInt4s =\n        BlockShape::M * BlockShape::N * 2 / 16;\n    constexpr bool kEvenIterations =\n        kTotalWriteInt4s % kNumThreads == 0;\n    constexpr uint32_t kIterations =\n        CEIL_DIV(kTotalWriteInt4s, kNumThreads);\n    constexpr uint32_t kOutputStride = ProblemShape::N / 8;\n    const uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;\n\n    PRAGMA_UNROLL\n    for (uint32_t i = 0; i < kIterations; ++i) {\n      const uint32_t smem_offset = threadIdx.x + kNumThreads * i;\n      if (!kEvenIterations && i == kIterations - 1 &&\n          smem_offset >= kTotalWriteInt4s) {\n        continue;\n      }\n\n      const uint32_t smem_row = smem_offset / 8;\n      const uint32_t smem_col = smem_offset % 8;\n      const uint32_t smem_col_swizzled =\n          smem_col ^ ((smem_row + smem_base) % 8);\n      const uint32_t smem_offset_swizzled =\n          smem_row * 8 + smem_col_swizzled;\n      const uint32_t routed_row = smem.wr_row_index[smem_row % BlockShape::M];\n      const uint32_t output_col =\n          smem_row / BlockShape::M * 8 + smem_col;\n\n      if (routed_row >= output_shape_m) continue;\n\n      const uint32_t output_offset = routed_row * kOutputStride + output_col;\n      const int4 val = smem_ptr[smem_offset_swizzled];\n      if (!kUseStreamK || kStreamKFp32 || slice_count == 1 || slice_id == 0) {\n        // Data-parallel, or the segment that initializes this tile: plain store.\n        gmem_ptr[output_offset] = val;\n      } else if (slice_count > 3) {\n        // Many segments accumulate concurrently under the counter protocol.\n        atomic_reduce_add_bf162(val, &gmem_ptr[output_offset]);\n      } else {\n        // Few segments run serially under the chain protocol, so a plain\n        // read-modify-write is safe and cheaper than an atomic.\n        gmem_ptr[output_offset] =\n            reduce_add_bf162(val, gmem_ptr[output_offset]);\n      }\n    }\n  }\n\n  CUDA_INLINE\n  void seek(uint32_t n_block_id) {\n    gmem_ptr = gmem_ptr_raw + n_block_id * (BlockShape::N * 2 / 16)\n        / (TuningConfig::kSiluFused ? 2 : 1);\n  }\n};\n'
_CL_NATIVE = '#include <sgl_kernel/tensor.h>\n#include <sgl_kernel/utils.h>\n#include <sgl_kernel/type.cuh>\n#include <sgl_kernel/utils.cuh>\n#include <tvm/ffi/container/tensor.h>\n#include <humming/kernel/humming.cuh>\nnamespace sglang {\nclass MmaOpClass { public:\n  static constexpr bool kUseWgmma = false;\n  using MmaShape = Shape<16, 8, 16>;\n  using ARegisters = uint32_t[4];\n  using BRegisters = uint32_t[2];\n  using CRegisters = float[4];\n\n  CUDA_INLINE\n  static void fma(uint32_t *a, uint32_t *b, float *c, float *d) {\n    asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "\n      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),\n         "r"(b[0]),  "r"(b[1]),\n         "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])\n    );\n  };\n};\nconstexpr int BM=8,BN=256,BK=64,Stages=4,CTAs=4;\ntemplate<bool Fuse> struct CLTuningConfig {\n static constexpr uint32_t kNumStages=Stages,kNumCtasPerSm=CTAs,kNumThreads=BN/64*32;\n static constexpr bool kSwapAb=true,kUseStreamK=true,kStreamKFp32=true,kSiluFused=Fuse;\n};\ntemplate<bool Fuse> void cl_launch(tvm::ffi::TensorView x,tvm::ffi::TensorView w,\n tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,tvm::ffi::TensorView y,\n tvm::ffi::TensorView sorted,tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n using Config=CLTuningConfig<Fuse>;\n using Block=Shape<BM,BN,BK>;using Warp=Shape<BM,64,BK>;\n using Storage=SharedStorage<Block,Warp,Config>;\n auto kernel=humming<MmaOpClass,Shape<0,8192,4096>,Block,Warp,Config>;\n host::RuntimeCheck(x.size(1)==4096 && y.size(0)==x.size(0)*8);\n host::RuntimeCheck(y.size(1)==(Fuse?4096:8192));\n host::RuntimeCheck(sizeof(Storage)<=232448/CTAs,"Indexed tile exceeds its shared-memory budget");\n host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));\n auto stream=host::LaunchKernel::resolve_device(x.device());\n int sms=0;host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));\n kernel<<<sms*CTAs,Config::kNumThreads,sizeof(Storage),stream>>>(x.data_ptr(),w.data_ptr(),y.data_ptr(),sf.data_ptr(),\n   static_cast<float const*>(gs.data_ptr()),static_cast<uint32_t const*>(sorted.data_ptr()),\n   static_cast<uint32_t const*>(experts.data_ptr()),static_cast<uint32_t const*>(padded.data_ptr()),\n   static_cast<int*>(locks.data_ptr()),static_cast<float*>(workspace.data_ptr()),x.size(0),8);\n host::RuntimeDeviceCheck(cudaGetLastError());\n}\nvoid cl_run(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,\n tvm::ffi::TensorView gs,tvm::ffi::TensorView y,tvm::ffi::TensorView sorted,\n tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n cl_launch<true>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace);\n}\n// Untimed diagnostic entry: same permuted weights/mainloop, original BF16 store.\nvoid cl_control(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,\n tvm::ffi::TensorView gs,tvm::ffi::TensorView y,tvm::ffi::TensorView sorted,\n tvm::ffi::TensorView experts,tvm::ffi::TensorView padded,\n tvm::ffi::TensorView locks,tvm::ffi::TensorView workspace) {\n cl_launch<false>(x,w,sf,gs,y,sorted,experts,padded,locks,workspace);\n}\ntemplate<bool Fuse> void cl_resource_impl(int64_t *out) {\n using Config=CLTuningConfig<Fuse>;\n using Block=Shape<BM,BN,BK>;using Warp=Shape<BM,64,BK>;\n using Storage=SharedStorage<Block,Warp,Config>;\n auto kernel=humming<MmaOpClass,Shape<0,8192,4096>,Block,Warp,Config>;\n host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)));\n cudaFuncAttributes attr;int blocks=0;\n host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr,kernel));\n host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,Config::kNumThreads,sizeof(Storage)));\n out[0]=attr.numRegs;out[1]=attr.localSizeBytes;out[2]=attr.sharedSizeBytes;\n out[3]=sizeof(Storage);out[4]=blocks;out[5]=Config::kNumThreads;out[6]=attr.maxThreadsPerBlock;\n}\nvoid cl_resources(tvm::ffi::TensorView output) {\n host::RuntimeCheck(output.device().device_type==1 && output.size(0)==14);\n auto out=static_cast<int64_t*>(output.data_ptr());\n cl_resource_impl<true>(out);cl_resource_impl<false>(out+7);\n}\n}\n'


_CL_ATOM = 128  # interleave atom = BN/2 rows of the selected BN256 medium/large tiles
_CL_GROUPS = (('medium', 'indexed_medium'), ('large', 'indexed_large'))


def _cl_source(config):
    """_load_indexed's exact string edits, applied to _CL_NATIVE."""
    bm, bn, bk, stages, ctas, streamk = config
    flag = str(streamk).lower()
    return _CL_NATIVE.replace('kUseStreamK=true,kStreamKFp32=true', 'kUseStreamK=' + flag + ',kStreamKFp32=' + flag
                              ).replace('BM=8,BN=256,BK=64,Stages=4,CTAs=4',
                                        f'BM={bm},BN={bn},BK={bk},Stages={stages},CTAs={ctas}')


@functools.lru_cache(None)
def _cl_load(tag, config):
    headers = _CL_MEDIUM_HEADERS if tag == 'medium' else _CL_LARGE_HEADERS
    source = _cl_source(config)
    digest = hashlib.sha256((source + repr(headers)).encode()).hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / ('openk_large_epilogue_' + tag + '_' + digest)
    root.mkdir(exist_ok=True)
    for name, content in headers.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    entry = root / 'entry.cuh'
    entry.write_text(source)
    return load_jit('openk_large_epilogue_' + tag, digest, cuda_files=[str(entry)],
                    cuda_wrappers=[('run', 'cl_run'), ('control', 'cl_control'), ('resources', 'cl_resources')],
                    extra_include_paths=[str(root)], extra_cuda_cflags=['-O3', '-ftz=false'])


def _cl_bits(tensor):
    """The same bytes as a signed/unsigned integer view of equal width (index_select/equal on every dtype)."""
    return tensor.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[tensor.element_size()])


def _cl_bank(original):
    """C1's _ce_bank with 128-row atoms: chord atoms (64 rows) 2j, 2j+1 of gate then 64+2j, 65+2j of up, j < 32.
    Lossless (inverse round trip checked in untimed prepare); every other bank entry is unchanged."""
    bank = dict(original)
    atoms = torch.arange(32, device=bank['w13'].device, dtype=torch.int64) * 2
    order = torch.stack((atoms, atoms + 1, atoms + 64, atoms + 65), dim=1).reshape(128)
    inverse = torch.argsort(order)
    for name, width in (('w13', 128), ('w13_sf', 64)):
        old = bank[name]
        view = _cl_bits(old).view(32, 256, 128, width)
        paired = view.index_select(2, order)
        if not torch.equal(view, paired.index_select(2, inverse)):
            raise ValueError('Large epilogue lossless row permutation failed')
        bank[name] = paired.reshape(_cl_bits(old).shape).view(old.dtype)
    return bank


def _cl_install(state):
    state['cl_state'] = None
    inline = state.get('inline_experts')
    if not state.get('pairwise_eligible') or inline is None:
        return state
    owners = dict(medium=state, large=inline)
    if any(tuple(owners[tag][group + '_config'])[1] != 2 * _CL_ATOM for tag, group in _CL_GROUPS):
        return state
    medium, large = state['indexed_bank'], inline['indexed_bank']
    banks = dict(medium=_cl_bank(medium))
    shared = all(torch.equal(_cl_bits(medium[n]), _cl_bits(large[n])) for n in ('w13', 'w13_sf'))
    banks['large'] = dict(large, w13=banks['medium']['w13'], w13_sf=banks['medium']['w13_sf']) if shared \
        else _cl_bank(large)
    groups = {}
    for tag, group in _CL_GROUPS:
        owner = owners[tag]
        config = tuple(owner[group + '_config'])
        module = _cl_load(tag, config)
        metadata = torch.empty(14, device='cpu', dtype=torch.int64)
        module.resources(metadata)
        groups[tag] = dict(config=config, sms=owner['indexed_sms'], norm_w=owner['norm_w'], bank=banks[tag],
                           up_module=module, down_module=owner[group + '_module'],
                           resources=metadata.reshape(2, 7).tolist(), shared_bank=shared)
    state['cl_state'] = groups
    return state


_cl_previous_prepare = prepare
_cl_previous_kernel = kernel_fn


def prepare(weights):
    return _cl_install(_cl_previous_prepare(weights))


def cl_enabled(data, state):
    m, h = data['hidden_states'].shape
    cfg = data['config']
    return (64 <= m <= 512 and h == 4096 and cfg['d_expert'] == 4096
            and cfg['local_start'] == 0 and cfg['local_count'] == 32 and state.get('cl_state') is not None)


def cl_components(data, state):
    """The selected _indexed_kernel for M64-512 with the up GEMM writing silu(gate)*up into mid: same routes,
    locks, workspace, down module and finalize; no up buffer and no activation kernel."""
    x = data['hidden_states']
    m, h = x.shape
    spec = state['cl_state']['large' if m >= 192 else 'medium']
    config = spec['config']
    local, sorted_ids, experts, padded = _local_compact_routes(data['topk_ids'], 0, 32, config[0])
    mid = torch.empty((m * 8, 4096), device=x.device, dtype=x.dtype)
    down = torch.empty((m * 8, h), device=x.device, dtype=x.dtype)
    bank = spec['bank']
    grid = spec['sms'] * config[4]
    locks = torch.zeros(2 * grid if config[5] else 0, device=x.device, dtype=torch.int32)
    workspace = torch.empty(grid * config[0] * config[1] if config[5] else 0, device=x.device, dtype=torch.float32)
    spec['up_module'].run(x, bank['w13'], bank['w13_sf'], bank['w13_gs'], mid, sorted_ids, experts, padded, locks,
                          workspace)
    spec['down_module'].run(mid, bank['w2'], bank['w2_sf'], bank['w2_gs'], down, sorted_ids, experts, padded, locks,
                            workspace, 1, h)
    result = _small_m_finalize(down.view(m, 8, h), data['topk_weights'], spec['norm_w'], local)
    return result, dict(mid=mid, down=down, local=local, sorted=sorted_ids, experts=experts, padded=padded,
                        locks=locks, workspace=workspace)


def kernel_fn(data, state):
    if cl_enabled(data, state):
        return cl_components(data, state)[0]
    return _cl_previous_kernel(data, state)


# ---- claude_moe_v4: small-path occupancy (M16-63) and pointer-addressed M1 GEMVs (appended block; delete to
# restore the P2 candidate) ----
# 1) The CE fused up (BM8/BN128 humming + SwiGLU epilogue) and the all-fragment SF8 down run 64-thread CTAs, four per
#    SM. Six CTAs/SM at four stages is faster for both GEMMs at M16/M32 on the shared H200, but not at M8, so only
#    16 <= M < 64 uses it (results/claude-root/moe/report.md). Only the launch bound, grid (SMs x 6) and per-CTA
#    shared budget check change; workspace and locks follow the config tuple, as in ce_components.
# 2) M1: the selected all-fragment fp4_mma_paired with 64-bit base pointers and constant per-step offsets, paired
#    scale loads (lossless scale-bank permutation) and an operand-order intermediate. Same values, K order,
#    cross-warp reduction and epilogue math, so outputs are bit-identical; fewer instructions per MMA (the kernels
#    are issue-bound). Up keeps 16 warps / prefetch 8 under a 2-CTA/SM register cap; down uses prefetch 16.
_CLAUDE_SMALL_CTAS = 6
_CLAUDE_SMALL_MIN_M = 16


def _claude_ce_native(ctas):
    native = _CE_NATIVE
    for old, new in (('kNumStages=4,kNumCtasPerSm=4,kNumThreads=64',
                      f'kNumStages=4,kNumCtasPerSm={ctas},kNumThreads=64'),
                     ('sizeof(Storage)<=232448/4', f'sizeof(Storage)<=232448/{ctas}'),
                     ('kernel<<<sms*4,', f'kernel<<<sms*{ctas},')):
        if native.count(old) != 1:
            raise ValueError('CE native text changed: ' + old)
        native = native.replace(old, new)
    return native


@functools.lru_cache(None)
def _claude_ce_load(ctas):
    native = _claude_ce_native(ctas)
    digest = hashlib.sha256((native + repr(_CE_HEADERS)).encode()).hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / ('openk_small_epilogue_' + digest)
    root.mkdir(exist_ok=True)
    for name, content in _CE_HEADERS.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    entry = root / 'entry.cuh'
    entry.write_text(native)
    return load_jit('openk_small_epilogue', digest, cuda_files=[str(entry)],
                    cuda_wrappers=[('run', 'ce_run'), ('control', 'ce_control'), ('resources', 'ce_resources')],
                    extra_include_paths=[str(root)], extra_cuda_cflags=['-O3', '-ftz=false'])


def _claude_small_install(state):
    state['claude_small6_state'] = None
    small = state.get('ce_small_state')
    if small is None or tuple(small['indexed_config']) != (8, 128, 64, 4, 4, True):
        return state
    six = dict(small)
    config = (8, 128, 64, 4, _CLAUDE_SMALL_CTAS, True)
    six['indexed_config'] = config
    six['ce_module'] = _claude_ce_load(_CLAUDE_SMALL_CTAS)
    six['indexed_module'] = _load_all_fragment_small(config)
    metadata = torch.empty(14, device='cpu', dtype=torch.int64)
    six['ce_module'].resources(metadata)
    six['ce_resources'] = metadata.reshape(2, 7).tolist()
    if six['ce_resources'][0][4] < _CLAUDE_SMALL_CTAS:
        return state
    state['claude_small6_state'] = six
    return state


_CLAUDE_M1_SOURCE = _ALL_FRAGMENT_NATIVE[:_ALL_FRAGMENT_NATIVE.index('template<bool Gated,int Warps,int Prefetch>')] + r"""
// Selected all-fragment fp4_mma_paired with (1) 64-bit base pointers and constant per-step offsets, (2) scales of
// fragments 2j and 2j+1 interleaved per row so one 32-bit load feeds two k-steps (lossless prepare-time
// permutation of the M1 scale bank), (3) the intermediate stored with each 16-column group in MMA B-operand
// order [2t,2t+1,2t+8,2t+9] (t=0..3), written by the up epilogue and read by down with one 64-bit load,
// (4) up: each warp stages its own activation slice in shared memory in that operand order (one LDS.64 per
// k-step), and (5) down with Fin: the post-expert norm and weighted sum (SGLang's finalize math) run in the
// last CTA to finish, from per-(slot, tile) partial sums of squares reduced in a fixed order.
// GEMM values, K order and reductions are the selected ones (expert outputs are bit-identical).
template<bool Gated,int Warps,int Prefetch,int MinBlocks,bool Fin>
__global__ __launch_bounds__(Warps*32,MinBlocks) void fp4_mma_ptr(
 const __nv_bfloat16* __restrict__ x,const unsigned int* __restrict__ w,
 const unsigned short* __restrict__ sf,const float* __restrict__ gs,
 const int* __restrict__ ids,int* __restrict__ local_ids,__nv_bfloat16* __restrict__ out,
 int n,int start,int count,float* __restrict__ part,unsigned* __restrict__ counter,
 const float* __restrict__ scores,const __nv_bfloat16* __restrict__ normw,__nv_bfloat16* __restrict__ final_out) {
 static_assert(Prefetch%2==0,"paired scales need an even prefetch");
 static_assert(!Fin || (!Gated && Warps>=8),"finalize runs in the down kernel with at least 8 warps");
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 int ex=lane<8 ? ids[lane]-start : -1;
 unsigned active=__ballot_sync(0xffffffff,lane<8 && ex>=0 && ex<count);
 if constexpr(Gated) {
  if(blockIdx.x==0 && threadIdx.x<8) local_ids[lane]=ex>=0 && ex<count ? ex : -1;
 }
 int tiles=n/16,total=__popc(active)*tiles;
 constexpr int Steps=256/Warps;
 const long long upw=(long long)(n/16)*256*32,ups=(long long)(n/16)*256*8;
 __shared__ float partial[Warps][2][16];
 __shared__ uint2 xs[Gated ? Warps*Steps*4 : 1];
 if constexpr(Gated) {
  if(total>0) {
   for(int e=lane;e<Steps*4;e+=32) {
    const unsigned* xr=reinterpret_cast<const unsigned*>(x)+(warp*Steps+e/4)*8+e%4;
    xs[warp*Steps*4+e]=make_uint2(__ldg(xr),__ldg(xr+4));
   }
   __syncwarp();
  }
 }
 for(int task=blockIdx.x;task<total;task+=gridDim.x) {
  int rank=task/tiles;
  unsigned selected=active;
  for(int at=0;at<rank;++at) selected&=selected-1;
  int slot=__ffs(selected)-1,expert=__shfl_sync(0xffffffff,ex,slot);
  int tile=task%tiles;
  int fulln=Gated ? 2*n : n;
  const long long frag=(long long)(expert*(fulln/16)+tile)*256+warp*Steps;
  const unsigned* wp=w+frag*32+lane;
  const unsigned short* sp=sf+frag*8+2*(lane/4);
  const __nv_bfloat16* xrow=x+(Gated ? 0 : slot)*4096+warp*Steps*16;
  float c[4]={},u[4]={};
  #pragma unroll 1
  for(int base=0;base<Steps;base+=Prefetch) {
   unsigned words[Prefetch],words_up[Prefetch];
   unsigned factors[Prefetch],up_factors[Prefetch];
   const unsigned* wb=wp+base*32;
   const unsigned short* sb=sp+base*8;
   #pragma unroll
   for(int p=0;p<Prefetch;++p) {
    words[p]=__ldcs(wb+p*32);
    if constexpr(Gated) words_up[p]=__ldcs(wb+upw+p*32);
    if(p%2==0) {
     const unsigned v=__ldg(reinterpret_cast<const unsigned*>(sb+p*8));
     factors[p]=(__byte_perm(v,0u,0x4140)<<4)+0x73007300u;
     factors[p+1]=(__byte_perm(v,0u,0x4342)<<4)+0x73007300u;
     if constexpr(Gated) {
      const unsigned vu=__ldg(reinterpret_cast<const unsigned*>(sb+ups+p*8));
      up_factors[p]=(__byte_perm(vu,0u,0x4140)<<4)+0x73007300u;
      up_factors[p+1]=(__byte_perm(vu,0u,0x4342)<<4)+0x73007300u;
     }
    }
   }
   #pragma unroll
   for(int p=0;p<Prefetch;++p) {
    uint2 bv;
    if constexpr(Gated) bv=xs[(warp*Steps+base+p)*4+lane%4];
    else bv=__ldg(reinterpret_cast<const uint2*>(xrow+(base+p)*16+(lane%4)*4));
    mma(c,words[p],factors[p],bv.x,bv.y);
    if constexpr(Gated) mma(u,words_up[p],up_factors[p],bv.x,bv.y);
   }
  }
  if(lane%4==0) {
   partial[warp][0][lane/4]=c[0];partial[warp][0][lane/4+8]=c[2];
   if constexpr(Gated) { partial[warp][1][lane/4]=u[0];partial[warp][1][lane/4+8]=u[2]; }
  }
  __syncthreads();
  if(threadIdx.x<16) {
   float sum=0,up=0;
   #pragma unroll
   for(int p=0;p<Warps;++p) {
    sum+=partial[p][0][threadIdx.x];
    if constexpr(Gated) up+=partial[p][1][threadIdx.x];
   }
   sum=__bfloat162float(__float2bfloat16(sum*gs[expert]));
   const int j=threadIdx.x;
   int col=j;
   if constexpr(Gated) {
    up=__bfloat162float(__float2bfloat16(up*gs[expert]));
    sum=sum/(1.f+__expf(-sum))*up;
    col=((j%8)/2)*4+(j/8)*2+(j%2);
   }
   const __nv_bfloat16 yb=__float2bfloat16(sum);
   out[slot*n+tile*16+col]=yb;
   if constexpr(Fin) {
    const float t=__bfloat162float(yb)*__bfloat162float(normw[tile*16+j]);
    float q=t*t;
    #pragma unroll
    for(int o=8;o>0;o>>=1) q+=__shfl_down_sync(0x0000ffffu,q,o);
    if(j==0) part[slot*256+tile]=q;
   }
  }
  __syncthreads();
 }
 if constexpr(Fin) {
  __shared__ unsigned last;
  __shared__ float rs[8],sc[8];
  __syncthreads();
  if(threadIdx.x==0) {
   __threadfence();
   last=atomicAdd(counter,1u)==gridDim.x-1;
  }
  __syncthreads();
  if(last) {
   __threadfence();
   if(warp<8) {
    const bool live=(active>>warp)&1u;
    float q=0.f;
    if(live) {
     for(int i=lane;i<256;i+=32) q+=__ldcg(part+warp*256+i);
     #pragma unroll
     for(int o=16;o>0;o>>=1) q+=__shfl_xor_sync(0xffffffffu,q,o);
    }
    if(lane==0) { rs[warp]=live ? rsqrtf(q/4096.f+1e-8f) : 0.f; sc[warp]=live ? scores[warp] : 0.f; }
   }
   __syncthreads();
   for(int h0=threadIdx.x*8;h0<4096;h0+=blockDim.x*8) {
    const uint4 wv=*reinterpret_cast<const uint4*>(normw+h0);
    const __nv_bfloat16* wb16=reinterpret_cast<const __nv_bfloat16*>(&wv);
    float acc[8]={};
    #pragma unroll
    for(int s=0;s<8;++s) {
     if(!((active>>s)&1u)) continue;
     const uint4 yv=__ldcg(reinterpret_cast<const uint4*>(out+s*4096+h0));
     const __nv_bfloat16* y16=reinterpret_cast<const __nv_bfloat16*>(&yv);
     #pragma unroll
     for(int i=0;i<8;++i) acc[i]+=(__bfloat162float(y16[i])*__bfloat162float(wb16[i]))*rs[s]*sc[s];
    }
    uint4 ov;
    __nv_bfloat16* o16=reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for(int i=0;i<8;++i) o16[i]=__float2bfloat16(acc[i]);
    *reinterpret_cast<uint4*>(final_out+h0)=ov;
   }
   if(threadIdx.x==0) *counter=0u;
  }
 }
}
template<bool Gated,int Prefetch,bool Fin>
void m1_launch(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView out,int* local_ids,int64_t n,int64_t start,int64_t count,
 float* part,unsigned* counter,const float* scores,const __nv_bfloat16* normw,__nv_bfloat16* final_out) {
 host::RuntimeCheck(x.size(-1)==4096 && n%16==0);
 auto stream=host::LaunchKernel::resolve_device(x.device());
 int sms=0;
 host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));
 fp4_mma_ptr<Gated,16,Prefetch,2,Fin><<<sms*2,512,0,stream>>>((const __nv_bfloat16*)x.data_ptr(),
  (const unsigned*)w.data_ptr(),(const unsigned short*)sf.data_ptr(),(const float*)gs.data_ptr(),
  (const int*)ids.data_ptr(),local_ids,(__nv_bfloat16*)out.data_ptr(),(int)n,(int)start,(int)count,
  part,counter,scores,normw,final_out);
 host::RuntimeDeviceCheck(cudaGetLastError());
}
// Up: 16 warps / prefetch 8 (2 CTAs/SM register cap), SMs x 2; writes the operand-order intermediate.
void openk_m1_up(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView out,tvm::ffi::TensorView local_ids,int64_t n,int64_t start,
 int64_t count) {
 m1_launch<true,8,false>(x,w,sf,gs,ids,out,(int*)local_ids.data_ptr(),n,start,count,nullptr,nullptr,nullptr,
  nullptr,nullptr);
}
// Down: 16 warps / prefetch 16, SMs x 2; expert rows to y, then the last CTA writes the finalized [1, 4096] row.
void openk_m1_down(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView sf,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView y,tvm::ffi::TensorView part,tvm::ffi::TensorView counter,
 tvm::ffi::TensorView scores,tvm::ffi::TensorView normw,tvm::ffi::TensorView final_out,int64_t n,int64_t start,
 int64_t count) {
 host::RuntimeCheck(n==4096 && part.size(0)==8*256 && final_out.size(-1)==4096 && normw.size(0)==4096);
 m1_launch<false,16,true>(x,w,sf,gs,ids,y,nullptr,n,start,count,(float*)part.data_ptr(),
  (unsigned*)counter.data_ptr(),(const float*)scores.data_ptr(),(const __nv_bfloat16*)normw.data_ptr(),
  (__nv_bfloat16*)final_out.data_ptr());
}
}
"""


@functools.lru_cache(None)
def _claude_m1_load():
    digest = hashlib.sha256(_CLAUDE_M1_SOURCE.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_fp4_m1_fused_' + digest + '.cuh')
    source.write_text(_CLAUDE_M1_SOURCE)
    return load_jit('openk_fp4_m1_fused', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('up', 'openk_m1_up'), ('down', 'openk_m1_down')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


def _claude_pair_scales(sf):
    """Lossless permutation of the all-fragment M1 scale bank: per pair of consecutive fragments, the 8 row codes
    of each are interleaved ([2j][r], [2j+1][r] adjacent). Inverse round trip checked."""
    flat = sf.contiguous().view(torch.int16).view(-1)
    paired = flat.view(-1, 2, 8).permute(0, 2, 1).contiguous()
    if not torch.equal(paired.permute(0, 2, 1).reshape(-1), flat):
        raise ValueError('M1 scale pairing round trip failed')
    return paired.view(-1).view(sf.dtype).view(sf.shape)


def _claude_m1_install(state):
    state['claude_m1'] = None
    if not state.get('single_paired_eligible') or 'mma_module' not in state:
        return state
    norm_w = state.get('norm_w')
    if norm_w is None or norm_w.dtype != torch.bfloat16 or norm_w.numel() != 4096 or not norm_w.is_contiguous():
        return state
    bank = dict(state['native_weights'])
    for name in ('w13_sf', 'w2_sf'):
        if bank[name].dtype != torch.uint16 or bank[name].numel() % 16:
            return state
        bank[name] = _claude_pair_scales(bank[name])
    # Arrival counter of the fused-finalize down kernel; its last CTA resets it to zero every call.
    counter = torch.zeros(1, device=norm_w.device, dtype=torch.int32)
    state['claude_m1'] = dict(bank=bank, module=_claude_m1_load(), counter=counter)
    return state


def _claude_m1_experts(data, state):
    """M1: up GEMV (operand-order intermediate), then down GEMV whose last CTA applies the post-expert norm and
    the routing-weighted sum (SGLang's finalize math) and writes the [1, 4096] output."""
    cfg = data["config"]
    x = data["hidden_states"]
    m, hidden = x.shape
    width = cfg["d_expert"]
    spec = state['claude_m1']
    w, module = spec['bank'], spec['module']
    intermediate = torch.empty((m * 8, width), device=x.device, dtype=x.dtype)
    experts = torch.empty((m * 8, hidden), device=x.device, dtype=x.dtype)
    local_ids = torch.empty_like(data["topk_ids"])
    part = torch.empty(8 * 256, device=x.device, dtype=torch.float32)
    out = torch.empty((m, hidden), device=x.device, dtype=x.dtype)
    module.up(x, w["w13"], w["w13_sf"], w["w13_gs"], data["topk_ids"], intermediate, local_ids,
              width, cfg["local_start"], cfg["local_count"])
    module.down(intermediate, w["w2"], w["w2_sf"], w["w2_gs"], data["topk_ids"], experts, part, spec['counter'],
                data["topk_weights"].contiguous(), state["norm_w"], out, hidden, cfg["local_start"],
                cfg["local_count"])
    return out


_claude_previous_prepare = prepare
_claude_previous_kernel = kernel_fn


def prepare(weights):
    return _claude_m1_install(_claude_small_install(_claude_previous_prepare(weights)))


def kernel_fn(data, state):
    m, h = data['hidden_states'].shape
    cfg = data['config']
    if (m == 1 and state.get('claude_m1') is not None and h == 4096 and cfg['d_expert'] == 4096
            and cfg['local_start'] == 0 and cfg['local_count'] == 32):
        return _claude_m1_experts(data, state)
    six = state.get('claude_small6_state')
    if six is not None and _CLAUDE_SMALL_MIN_M <= m and ce_enabled(data, state):
        return ce_components(data, dict(state, ce_small_state=six))[0]
    return _claude_previous_kernel(data, state)


# ---- claude_moe_v5: M1 GEMVs fed by a cp.async.bulk (1-D TMA) shared-memory ring (appended block; delete to
# restore claude_moe_v4) ----
# v4's M1 kernels (fp4_mma_ptr, 2 CTAs/SM) load every fragment with per-thread LDG in lockstep rounds: a CTA issues
# one prefetch round, waits a full HBM round trip, then computes, so memory and decode do not overlap. Here each
# GEMV runs one CTA per SM with 18 warps:
#  - a producer warp streams every task (16-row tile x full K: 72 KB up, 36 KB down) as Q=4 contiguous bulk
#    copies (18 / 9 KB) into a ring of task slots, each copy completing on its own mbarrier, with at most Depth
#    copies in flight (72 KB per SM); in-order issue matters because a bulk copy completes with its last byte;
#  - 16 consumer warps keep v4's work split (warp kw owns k-steps 16kw..16kw+15, one sequential MMA chain per
#    accumulator) and v4's decode, reading words and paired scales with LDS; they never wait on each other;
#  - a reducer warp sums the 16 partials per task in v4's order, applies v4's epilogue (and the fused-finalize
#    partial sums of squares), then frees the slot for the producer.
# Down chunks also carry their 2 KB slice of the slot's operand-order intermediate row (from L2) on the same
# barrier. Down is launched as a programmatic dependent of up: its CTAs start on SMs as up CTAs retire and
# prefetch their first task's weights; intermediate reads wait for griddepcontrol.wait. The decode's scale
# factor uses a runtime x16 (IMAD) instead of a shift (LEA): same value, less load on the saturated ALU pipe.
# Values, K order, reductions and the finalize are v4's, so expert outputs and the result are bit-identical.
# prepare() adds a lossless task-contiguous copy of the v4 M1 bank: per (expert, tile, chunk) the gate words, up
# words, gate paired scales and up paired scales of that chunk's warps (down: words, scales). Round trip checked;
# NVFP4 codes and E4M3 scales are only moved. Evidence: bench/claude/moe/m1_ring_bench.py (diagnostic build
# bench/claude/moe/m1_ring_diag_candidate.py), results/claude-root/gpu-jobs/*m1ring*.
_CLAUDE_V5_RING = (('UpQ', 4), ('UpSlots', 3), ('UpDepth', 4), ('UpHint', 1), ('UpBatch', 8),
                   ('DnQ', 4), ('DnSlots', 4), ('DnDepth', 8), ('DnHint', 1), ('DnBatch', 16), ('Pdl', 1))

_CLAUDE_V5_SOURCE = _ALL_FRAGMENT_NATIVE[:_ALL_FRAGMENT_NATIVE.index('template<bool Gated,int Warps,int Prefetch>')] + r"""
constexpr int UpQ=4,UpSlots=3,UpDepth=4,UpHint=1,UpBatch=8,DnQ=4,DnSlots=4,DnDepth=8,DnHint=1,DnBatch=16,Pdl=1;
__device__ __forceinline__ unsigned v5_su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void v5_wait(const unsigned long long* bar,unsigned parity) {
 asm volatile("{\n.reg .pred q;\nV5W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra V5W_%=;\n}"
  ::"r"(v5_su(bar)),"r"(parity):"memory");
}
template<int Hint>
__device__ __forceinline__ void v5_copy(void* dst,const void* src,unsigned bytes,unsigned long long* bar) {
 if constexpr(Hint!=0) {
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(policy));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
   ::"r"(v5_su(dst)),"l"(src),"r"(bytes),"r"(v5_su(bar)),"l"(policy):"memory");
 } else {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
   ::"r"(v5_su(dst)),"l"(src),"r"(bytes),"r"(v5_su(bar)):"memory");
 }
}
// Task-contiguous M1 bank geometry (words): per chunk [gate words CW][up words CW][gate scales CS][up scales CS].
template<bool Gated,int Q> struct V5Geom {
 static constexpr int Warps=16,Steps=16,WPC=Warps/Q;
 static constexpr int CW=WPC*Steps*32,CS=WPC*Steps*4;
 static constexpr int Chunk=(Gated?2:1)*(CW+CS);
 static constexpr int Task=Q*Chunk;
 // Shared-memory chunk: the chunk's bank words, then (down) its slice of the intermediate row.
 static constexpr int XW=Gated ? 0 : WPC*Steps*8;
 static constexpr int SChunk=Chunk+XW,STask=Q*SChunk;
};
// Warp-specialized: 16 consumer warps (v4's k-split: warp kw owns 16 k-steps, one sequential MMA chain per
// accumulator), one producer warp and one reducer warp.
// Producer: issues chunks in order, keeping at most Depth in flight (a bulk copy completes only when its last
// byte lands, so issuing everything at once delays every chunk; the producer also absorbs the stalls of a full
// bulk-copy queue), and refills slot s once its task has been reduced (empty[s]). Down chunks also carry the
// chunk's 2 KB slice of the slot's operand-order intermediate row (from L2), on the same barrier.
// Consumers: wait for their chunk, run the MMA chains, store partials and arrive on done[s]; nothing else.
// Reducer: waits done[s] per task in order, reduces the 16 warps' partials in v4's order with v4's epilogue
// (and the fused-finalize partial sums of squares), then releases the slot.
template<bool Gated,int Q,int Slots,int Depth,bool Fin,int Hint,int Batch>
__global__ __launch_bounds__(18*32,1) void fp4_mma_ring(
 const __nv_bfloat16* __restrict__ x,const unsigned* __restrict__ w,const float* __restrict__ gs,
 const int* __restrict__ ids,int* __restrict__ local_ids,__nv_bfloat16* __restrict__ out,
 int n,int start,int count,float* __restrict__ part,unsigned* __restrict__ counter,
 const float* __restrict__ scores,const __nv_bfloat16* __restrict__ normw,__nv_bfloat16* __restrict__ final_out) {
 using G=V5Geom<Gated,Q>;
 constexpr int Warps=G::Warps,Steps=G::Steps,WPC=G::WPC;
 static_assert(Warps%Q==0 && (Steps*WPC)%2==0,"chunks split the warps evenly and keep scale pairs whole");
 static_assert(Steps%Batch==0 && Batch%2==0,"batches keep scale pairs whole");
 static_assert(Depth>=(Gated ? 1 : Q) && Depth<=Slots*Q,"in-flight chunks fit the ring; down's first task never waits on itself");
 static_assert(!Fin || !Gated,"finalize runs in the down kernel");
 extern __shared__ __align__(128) unsigned ring[];
 __shared__ __align__(8) unsigned long long full[Slots*Q],empty[Slots],done[Slots];
 __shared__ float partial[Slots][Gated ? 2 : 1][Warps][16];
 const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 // Up lets the down kernel (launched as its programmatic dependent) start its weight prefetch on SMs as soon
 // as up CTAs retire; down waits for up's completion before it reads the intermediate.
 if constexpr(Gated) asm volatile("griddepcontrol.launch_dependents;");
 const int ex=lane<8 ? ids[lane]-start : -1;
 const unsigned active=__ballot_sync(0xffffffff,lane<8 && ex>=0 && ex<count);
 if constexpr(Gated) {
  if(blockIdx.x==0 && threadIdx.x<8) local_ids[lane]=ex>=0 && ex<count ? ex : -1;
 }
 const int tiles=n/16,total=__popc(active)*tiles;
 const int mine=(int)blockIdx.x<total ? (total-1-(int)blockIdx.x)/(int)gridDim.x+1 : 0;
 // The i-th task of this CTA: global task blockIdx.x + i*gridDim.x -> (token-expert slot, expert, tile).
 auto locate=[&](int i,int& slot,int& expert,int& tile) {
  const int task=blockIdx.x+i*gridDim.x,rank=task/tiles;
  tile=task%tiles;
  unsigned selected=active;
  for(int at=0;at<rank;++at) selected&=selected-1;
  slot=__ffs(selected)-1;
  expert=__shfl_sync(0xffffffff,ex,slot);
 };
 if(warp==Warps && lane==0) {
  for(int b=0;b<Slots*Q;++b) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(v5_su(&full[b])):"memory");
  for(int b=0;b<Slots;++b) {
   asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(v5_su(&empty[b])):"memory");
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(v5_su(&done[b])),"r"(Warps):"memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
 }
 __syncthreads();
 if(warp==Warps) {
  // Producer. Task i -> slot i%Slots; its chunk c (chunk j=i*Q+c of the CTA's stream) completes on
  // full[slot][c] (the chunk's weights and, for down, its slice of the intermediate row). At most Depth chunks
  // are in flight. Down runs as a programmatic dependent of up: its first task's weights are issued before
  // griddepcontrol.wait, every intermediate read (the only data up produces) after it.
  for(int i=0;i<mine;++i) {
   const int s=i%Slots;
   int slot,expert,tile;
   locate(i,slot,expert,tile);
   if(i>=Slots) v5_wait(&empty[s],(unsigned)((i/Slots-1)&1));
   const unsigned* src=w+(long long)(expert*tiles+tile)*G::Task;
   const unsigned* xsrc=reinterpret_cast<const unsigned*>(x)+slot*2048;
   unsigned* dst=ring+s*G::STask;
   const bool early=!Gated && i==0;
   for(int c=0;c<Q;++c) {
    const int j=i*Q+c;
    if(j>=Depth) {
     const int jj=j-Depth;
     v5_wait(&full[((jj/Q)%Slots)*Q+jj%Q],(unsigned)((jj/Q/Slots)&1));
    }
    if(lane==0) {
     unsigned long long* bar=&full[s*Q+c];
     asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(v5_su(bar)),
                  "r"((G::Chunk+G::XW)*4):"memory");
     v5_copy<Hint>(dst+c*G::SChunk,src+c*G::Chunk,G::Chunk*4,bar);
     if constexpr(!Gated) { if(!early) v5_copy<0>(dst+c*G::SChunk+G::Chunk,xsrc+c*G::XW,G::XW*4,bar); }
    }
    __syncwarp();
   }
   if(early) {
    asm volatile("griddepcontrol.wait;":::"memory");
    if(lane==0) {
     for(int c=0;c<Q;++c) v5_copy<0>(dst+c*G::SChunk+G::Chunk,xsrc+c*G::XW,G::XW*4,&full[s*Q+c]);
    }
    __syncwarp();
   }
  }
 } else if(warp==Warps+1) {
  // Reducer.
  for(int i=0;i<mine;++i) {
   const int s=i%Slots;
   int slot,expert,tile;
   locate(i,slot,expert,tile);
   const float gsv=__ldg(gs+expert);
   float nw=0.f;
   if constexpr(Fin) { if(lane<16) nw=__bfloat162float(normw[tile*16+lane]); }
   v5_wait(&done[s],(unsigned)((i/Slots)&1));
   if(lane<16) {
    float sum=0,up=0;
    #pragma unroll
    for(int p=0;p<Warps;++p) {
     sum+=partial[s][0][p][lane];
     if constexpr(Gated) up+=partial[s][1][p][lane];
    }
    sum=__bfloat162float(__float2bfloat16(sum*gsv));
    const int j=lane;
    int col=j;
    if constexpr(Gated) {
     up=__bfloat162float(__float2bfloat16(up*gsv));
     sum=sum/(1.f+__expf(-sum))*up;
     col=((j%8)/2)*4+(j/8)*2+(j%2);
    }
    const __nv_bfloat16 yb=__float2bfloat16(sum);
    out[slot*n+tile*16+col]=yb;
    if constexpr(Fin) {
     const float t=__bfloat162float(yb)*nw;
     float q=t*t;
     #pragma unroll
     for(int o=8;o>0;o>>=1) q+=__shfl_down_sync(0x0000ffffu,q,o);
     if(j==0) part[slot*256+tile]=q;
    }
   }
   __syncwarp();
   if(lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(v5_su(&empty[s])):"memory");
  }
 } else {
  // Consumer warp kw.
  const int kw=warp;
  // 16 (n is 4096, checked on the host) as a runtime value: x*16 becomes IMAD on the FMA pipe instead of LEA on
  // the integer ALU pipe, which the decode saturates. Same value as v4's (x<<4).
  const unsigned k16=(unsigned)n>>8;
  uint2 xg[Gated ? Steps : 1];
  if constexpr(Gated) {
   const unsigned* x32=reinterpret_cast<const unsigned*>(x)+kw*Steps*8;
   #pragma unroll
   for(int p=0;p<Steps;++p) xg[p]=make_uint2(__ldg(x32+p*8+lane%4),__ldg(x32+p*8+lane%4+4));
  }
  for(int i=0;i<mine;++i) {
   const int s=i%Slots;
   const unsigned* cb=ring+s*G::STask+(kw/WPC)*G::SChunk;
   const unsigned* wq=cb+(kw%WPC)*Steps*32+lane;
   const unsigned* sq=cb+(Gated?2:1)*G::CW+(kw%WPC)*Steps*4+lane/4;
   const uint2* xq=reinterpret_cast<const uint2*>(cb+G::Chunk+(kw%WPC)*Steps*8)+lane%4;
   float c[4]={},u[4]={};
   v5_wait(&full[s*Q+kw/WPC],(unsigned)((i/Slots)&1));
   #pragma unroll
   for(int base=0;base<Steps;base+=Batch) {
    unsigned words[Batch],words_up[Gated ? Batch : 1],factors[Batch],up_factors[Gated ? Batch : 1];
    uint2 bx[Gated ? 1 : Batch];
    #pragma unroll
    for(int p=0;p<Batch;++p) {
     words[p]=wq[(base+p)*32];
     if constexpr(Gated) words_up[p]=wq[G::CW+(base+p)*32];
     else bx[p]=xq[(base+p)*4];
     if(p%2==0) {
      const unsigned v=sq[(base+p)*4];
      factors[p]=__byte_perm(v,0u,0x4140)*k16+0x73007300u;
      factors[p+1]=__byte_perm(v,0u,0x4342)*k16+0x73007300u;
      if constexpr(Gated) {
       const unsigned vu=sq[G::CS+(base+p)*4];
       up_factors[p]=__byte_perm(vu,0u,0x4140)*k16+0x73007300u;
       up_factors[p+1]=__byte_perm(vu,0u,0x4342)*k16+0x73007300u;
      }
     }
    }
    #pragma unroll
    for(int p=0;p<Batch;++p) {
     const uint2 bv=Gated ? xg[base+p] : bx[Gated ? 0 : p];
     mma(c,words[p],factors[p],bv.x,bv.y);
     if constexpr(Gated) mma(u,words_up[p],up_factors[p],bv.x,bv.y);
    }
   }
   if(lane%4==0) {
    partial[s][0][kw][lane/4]=c[0];partial[s][0][kw][lane/4+8]=c[2];
    if constexpr(Gated) { partial[s][1][kw][lane/4]=u[0];partial[s][1][kw][lane/4+8]=u[2]; }
   }
   __syncwarp();
   if(lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(v5_su(&done[s])):"memory");
  }
 }
 if constexpr(Fin) {
  __shared__ unsigned last;
  __shared__ float rs[8],sc[8];
  __syncthreads();
  if(threadIdx.x==0) {
   __threadfence();
   last=atomicAdd(counter,1u)==gridDim.x-1;
  }
  __syncthreads();
  if(last) {
   __threadfence();
   if(warp<8) {
    const bool live=(active>>warp)&1u;
    float q=0.f;
    if(live) {
     for(int i=lane;i<256;i+=32) q+=__ldcg(part+warp*256+i);
     #pragma unroll
     for(int o=16;o>0;o>>=1) q+=__shfl_xor_sync(0xffffffffu,q,o);
    }
    if(lane==0) { rs[warp]=live ? rsqrtf(q/4096.f+1e-8f) : 0.f; sc[warp]=live ? scores[warp] : 0.f; }
   }
   __syncthreads();
   for(int h0=threadIdx.x*8;h0<4096;h0+=blockDim.x*8) {
    const uint4 wv=*reinterpret_cast<const uint4*>(normw+h0);
    const __nv_bfloat16* wb16=reinterpret_cast<const __nv_bfloat16*>(&wv);
    float acc[8]={};
    #pragma unroll
    for(int s=0;s<8;++s) {
     if(!((active>>s)&1u)) continue;
     const uint4 yv=__ldcg(reinterpret_cast<const uint4*>(out+s*4096+h0));
     const __nv_bfloat16* y16=reinterpret_cast<const __nv_bfloat16*>(&yv);
     #pragma unroll
     for(int i=0;i<8;++i) acc[i]+=(__bfloat162float(y16[i])*__bfloat162float(wb16[i]))*rs[s]*sc[s];
    }
    uint4 ov;
    __nv_bfloat16* o16=reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for(int i=0;i<8;++i) o16[i]=__float2bfloat16(acc[i]);
    *reinterpret_cast<uint4*>(final_out+h0)=ov;
   }
   if(threadIdx.x==0) *counter=0u;
  }
 }
}
template<bool Gated,int Q,int Slots,int Depth,bool Fin,int Hint,int Batch>
void ring_launch(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,tvm::ffi::TensorView ids,
 tvm::ffi::TensorView out,int* local_ids,int64_t n,int64_t start,int64_t count,float* part,unsigned* counter,
 const float* scores,const __nv_bfloat16* normw,__nv_bfloat16* final_out) {
 using G=V5Geom<Gated,Q>;
 constexpr int bytes=Slots*G::STask*4;
 host::RuntimeCheck(x.size(-1)==4096 && n==4096 && w.numel()==32LL*(n/16)*G::Task);
 auto kernel=fp4_mma_ring<Gated,Q,Slots,Depth,Fin,Hint,Batch>;
 host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 auto stream=host::LaunchKernel::resolve_device(x.device());
 int sms=0;
 host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));
 cudaLaunchConfig_t config={};
 config.gridDim=dim3(sms);config.blockDim=dim3(18*32);config.dynamicSmemBytes=bytes;config.stream=stream;
 cudaLaunchAttribute attribute[1];
 attribute[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
 attribute[0].val.programmaticStreamSerializationAllowed=1;
 config.attrs=attribute;config.numAttrs=(!Gated && Pdl) ? 1 : 0;
 host::RuntimeDeviceCheck(cudaLaunchKernelEx(&config,kernel,(const __nv_bfloat16*)x.data_ptr(),
  (const unsigned*)w.data_ptr(),(const float*)gs.data_ptr(),(const int*)ids.data_ptr(),local_ids,
  (__nv_bfloat16*)out.data_ptr(),(int)n,(int)start,(int)count,part,counter,scores,normw,final_out));
 host::RuntimeDeviceCheck(cudaGetLastError());
}
#define V5_UP true,UpQ,UpSlots,UpDepth,false,UpHint,UpBatch
#define V5_DN false,DnQ,DnSlots,DnDepth,true,DnHint,DnBatch
void openk_m1_ring_up(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView out,tvm::ffi::TensorView local_ids,int64_t n,int64_t start,
 int64_t count) {
 ring_launch<V5_UP>(x,w,gs,ids,out,(int*)local_ids.data_ptr(),n,start,count,nullptr,nullptr,nullptr,nullptr,nullptr);
}
void openk_m1_ring_down(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView y,tvm::ffi::TensorView part,tvm::ffi::TensorView counter,
 tvm::ffi::TensorView scores,tvm::ffi::TensorView normw,tvm::ffi::TensorView final_out,int64_t n,int64_t start,
 int64_t count) {
 host::RuntimeCheck(part.size(0)==8*256 && final_out.size(-1)==4096 && normw.size(0)==4096);
 ring_launch<V5_DN>(x,w,gs,ids,y,nullptr,n,start,count,(float*)part.data_ptr(),(unsigned*)counter.data_ptr(),
  (const float*)scores.data_ptr(),(const __nv_bfloat16*)normw.data_ptr(),(__nv_bfloat16*)final_out.data_ptr());
}
template<bool Gated,int Q,int Slots,int Depth,bool Fin,int Hint,int Batch>
void ring_resource(int64_t* out) {
 using G=V5Geom<Gated,Q>;
 constexpr int bytes=Slots*G::STask*4;
 auto kernel=fp4_mma_ring<Gated,Q,Slots,Depth,Fin,Hint,Batch>;
 host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 cudaFuncAttributes attr;int blocks=0;
 host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr,kernel));
 host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,18*32,bytes));
 out[0]=attr.numRegs;out[1]=attr.localSizeBytes;out[2]=attr.sharedSizeBytes;out[3]=bytes;out[4]=blocks;out[5]=1;
}
// [up; down] x [registers, local bytes, static smem, dynamic smem, resident CTAs/SM, required CTAs/SM]
void openk_m1_ring_resources(tvm::ffi::TensorView output) {
 host::RuntimeCheck(output.device().device_type==1 && output.size(0)==12);
 auto out=static_cast<int64_t*>(output.data_ptr());
 ring_resource<V5_UP>(out);
 ring_resource<V5_DN>(out+6);
}
}
"""


def _claude_v5_source(config):
    line = 'constexpr int UpQ=4,UpSlots=3,UpDepth=4,UpHint=1,UpBatch=8,DnQ=4,DnSlots=4,DnDepth=8,DnHint=1,DnBatch=16,Pdl=1;'
    if _CLAUDE_V5_SOURCE.count(line) != 1:
        raise ValueError('v5 ring source changed')
    return _CLAUDE_V5_SOURCE.replace(line, 'constexpr int ' + ','.join(f'{k}={v}' for k, v in config) + ';')


@functools.lru_cache(None)
def _claude_v5_load(config=_CLAUDE_V5_RING):
    source_text = _claude_v5_source(config)
    digest = hashlib.sha256(source_text.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_fp4_m1_ring_' + digest + '.cuh')
    source.write_text(source_text)
    return load_jit('openk_fp4_m1_ring', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('up', 'openk_m1_ring_up'), ('down', 'openk_m1_ring_down'),
                                   ('resources', 'openk_m1_ring_resources')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


def _claude_v5_ring_bank(bank, up_q, down_q, experts=32, tiles=256):
    """Lossless task-contiguous copy of the v4 M1 bank (fragment words, paired scales). Per (expert, tile,
    chunk): [gate words][up words][gate scales][up scales] of the chunk's 256/Q fragments (down: words, scales).
    Returns flat int32 banks; every part is compared back against its source."""
    ring = {}
    for name, halves, q in (('w13', 2, up_q), ('w2', 1, down_q)):
        words = bank[name]
        codes = bank[name + '_sf']
        if words.dtype != torch.int32 or codes.dtype != torch.uint16 or 256 % q or (256 // q) % 2:
            return None
        per = 256 // q
        if words.numel() != experts * halves * tiles * 256 * 32 or codes.numel() != experts * halves * tiles * 256 * 8:
            return None
        w = words.contiguous().view(experts, halves, tiles, q, per * 32)
        s = codes.contiguous().view(torch.int16).reshape(-1).view(torch.int32).view(experts, halves, tiles, q, per * 4)
        parts = [w[:, h] for h in range(halves)] + [s[:, h] for h in range(halves)]
        packed = torch.cat(parts, dim=-1).contiguous()
        offset = 0
        for part in parts:
            width = part.shape[-1]
            if not torch.equal(packed[..., offset:offset + width], part):
                raise ValueError('M1 ring bank round trip failed')
            offset += width
        ring[name] = packed.view(-1)
    return ring


def _claude_v5_install(state, config=_CLAUDE_V5_RING):
    state['claude_v5_ring'] = None
    spec = state.get('claude_m1')
    if spec is None:
        return state
    cfg = dict(config)
    bank = _claude_v5_ring_bank(spec['bank'], cfg['UpQ'], cfg['DnQ'])
    if bank is None:
        return state
    module = _claude_v5_load(config)
    resources = torch.zeros(12, dtype=torch.int64)
    module.resources(resources)
    up, down = resources.view(2, 6).tolist()
    if up[4] < up[5] or down[4] < down[5] or up[1] or down[1]:
        return state
    state['claude_v5_ring'] = dict(bank=bank, module=module, resources=(up, down))
    return state


def _claude_v5_m1_experts(data, state):
    """M1 through the bulk-copy ring kernels; same buffers and outputs as _claude_m1_experts."""
    cfg = data["config"]
    x = data["hidden_states"]
    m, hidden = x.shape
    width = cfg["d_expert"]
    spec, ring = state['claude_m1'], state['claude_v5_ring']
    w, module = spec['bank'], ring['module']
    intermediate = torch.empty((m * 8, width), device=x.device, dtype=x.dtype)
    experts = torch.empty((m * 8, hidden), device=x.device, dtype=x.dtype)
    local_ids = torch.empty_like(data["topk_ids"])
    part = torch.empty(8 * 256, device=x.device, dtype=torch.float32)
    out = torch.empty((m, hidden), device=x.device, dtype=x.dtype)
    module.up(x, ring['bank']['w13'], w["w13_gs"], data["topk_ids"], intermediate, local_ids,
              width, cfg["local_start"], cfg["local_count"])
    module.down(intermediate, ring['bank']['w2'], w["w2_gs"], data["topk_ids"], experts, part, spec['counter'],
                data["topk_weights"].contiguous(), state["norm_w"], out, hidden, cfg["local_start"],
                cfg["local_count"])
    return out


_claude_v4_prepare = prepare
_claude_v4_kernel = kernel_fn


def prepare(weights):
    return _claude_v5_install(_claude_v4_prepare(weights))


def kernel_fn(data, state):
    m, h = data['hidden_states'].shape
    cfg = data['config']
    if (m == 1 and state.get('claude_v5_ring') is not None and h == 4096 and cfg['d_expert'] == 4096
            and cfg['local_start'] == 0 and cfg['local_count'] == 32):
        return _claude_v5_m1_experts(data, state)
    return _claude_v4_kernel(data, state)


# ---- claude_moe_v6: the small path (2 <= M < 64) on v5's bulk-copy ring (appended block; delete to restore
# claude_moe_v5) ----
# Both GEMMs of the small path run on the M1 ring design (producer warp with in-order bulk copies, 16 consumer
# warps, reducer warp; weights from v5's task-contiguous M1 bank) and replace v5's route pack, CE up and humming
# down; SGLang's finalize (v5's Triton call) is unchanged.
#  - Routes are planned in-kernel by every CTA (v5's route pack order: pairs of each local expert in slot order,
#    padded to blocks of 8), so no route-pack launch precedes the GEMMs.
#  - A task is (route block, 16-row tile x full K). Each CTA runs a contiguous task range, so consecutive tasks
#    share a block and each consumer warp keeps the block's B operands (8 token / pair rows over its 16 k-steps)
#    in registers, reloading them only when the block changes.
#  - Partials go into the warp's own, already consumed weight words in the slot (fence.proxy.async before the
#    slot is refilled), which leaves room for three 72 KB up slots.
#  - Up writes silu(gate)*up rows of mid (natural column order) and the local-id map; down is its programmatic
#    dependent (weights stream before griddepcontrol.wait; mid reads after) and writes the expert rows y.
# Not bit-identical to v5 (different K-reduction order); checked against the reference.
_CLAUDE_V6_ROUTES = (2, 64)   # M range [lo, hi) routed to the ring up GEMM
_CLAUDE_V6_DOWN = (2, 64)     # M range [lo, hi) whose down GEMM also runs on the ring
_CLAUDE_V6_RING = (('SSlots', 3), ('SDepth', 4), ('SHint', 1), ('SBatch', 8), ('SOrder', 0), ('SChains', 1),
                   ('DSlots', 6), ('DDepth', 8), ('DBatch', 16), ('DChains', 1), ('DPdl', 1))

_CLAUDE_V6_SOURCE = _CLAUDE_V5_SOURCE[:_CLAUDE_V5_SOURCE.index('// Warp-specialized: 16 consumer warps')] + r"""
constexpr int SSlots=3,SDepth=4,SHint=1,SBatch=8,SOrder=0,SChains=1,DSlots=6,DDepth=8,DBatch=16,DChains=1,DPdl=1;
// In-kernel route planning (every CTA, identically): v5's route pack with BM 8 for the 32 local experts. Pairs
// of each expert in slot order, padded to blocks of 8 with the sentinel `pairs`; block b belongs to blocks[b].
constexpr int PlanCap=64*8+32*7,PlanBlocks=PlanCap/8;
struct SmallPlan { int sorted[PlanCap]; int blocks[PlanBlocks]; int wc[18][32]; int off[32]; int count; };
__device__ __forceinline__ void small_plan(SmallPlan& sp,const int* __restrict__ ids,int pairs,
 int* __restrict__ local) {
 const int tid=threadIdx.x,lane=tid%32,warp=tid/32;
 const int id=tid<pairs ? __ldg(ids+tid) : -1;
 const int e=tid<pairs ? (id>=0 && id<32 ? id : -1) : -2;
 if(local!=nullptr && blockIdx.x==0 && tid<pairs) local[tid]=e;
 sp.wc[warp][lane]=0;
 const unsigned peers=__match_any_sync(0xffffffffu,e);
 const int rank=__popc(peers&((1u<<lane)-1));
 __syncthreads();
 if(e>=0 && rank==0) sp.wc[warp][e]=__popc(peers);
 __syncthreads();
 if(warp==0) {
  int run=0;
  for(int w=0;w<18;++w) { const int c=sp.wc[w][lane]; sp.wc[w][lane]=run; run+=c; }
  const int own=(run+7)/8*8;
  int prefix=own;
  #pragma unroll
  for(int sh=1;sh<32;sh*=2) { const int v=__shfl_up_sync(0xffffffffu,prefix,sh); if(lane>=sh) prefix+=v; }
  sp.off[lane]=prefix-own;
  for(int j=0;j<own;++j) sp.sorted[prefix-own+j]=pairs;
  for(int j=0;j<own/8;++j) sp.blocks[(prefix-own)/8+j]=lane;
  if(lane==31) sp.count=prefix/8;
 }
 __syncthreads();
 if(e>=0) sp.sorted[sp.off[e]+sp.wc[warp][e]+rank]=tid;
 __syncthreads();
}
// Gated: up GEMM (B = token rows of x, reducer writes silu(gate)*up into mid). !Gated: down GEMM (B = pair rows
// of mid, reducer writes the expert output rows y). Chains: independent accumulators per warp and matrix
// (k-steps interleaved), summed before the cross-warp reduction.
template<bool Gated,int Slots,int Depth,int Hint,int Batch,int Order,int Chains>
__global__ __launch_bounds__(18*32,1) void fp4_ring_small(
 const __nv_bfloat16* __restrict__ x,const unsigned* __restrict__ w,const float* __restrict__ gs,
 const int* __restrict__ ids,int* __restrict__ local,__nv_bfloat16* __restrict__ out,int pairs) {
 constexpr int Q=4;
 using G=V5Geom<Gated,Q>;
 constexpr int Warps=G::Warps,Steps=G::Steps,WPC=G::WPC,SCh=G::Chunk,STk=Q*SCh;
 static_assert(Steps%Batch==0 && Batch%2==0 && Batch%Chains==0 && Depth>=1 && Depth<=Slots*Q,"ring geometry");
 static_assert(Steps*32>=64*4,"a warp's partials fit in its own weight words");
 extern __shared__ __align__(128) unsigned ring[];
 __shared__ __align__(8) unsigned long long full[Slots*Q],empty[Slots],done[Slots];
 __shared__ SmallPlan sp;
 const int lane=threadIdx.x%32,warp=threadIdx.x/32;
 // Up lets down (its programmatic dependent) start streaming weights on SMs as up CTAs retire; down's
 // consumers wait for up's completion before their first read of mid.
 if constexpr(Gated) asm volatile("griddepcontrol.launch_dependents;");
 small_plan(sp,ids,pairs,Gated ? local : nullptr);
 const int* sorted=sp.sorted;
 const int* blocks=sp.blocks;
 const int total=sp.count*256;
 const int lo=(int)((long long)total*blockIdx.x/gridDim.x),hi=(int)((long long)total*(blockIdx.x+1)/gridDim.x);
 // Order 0: contiguous task ranges per CTA (route blocks change rarely); 1: strided like v5's M1.
 const int mine=Order==0 ? hi-lo : ((int)blockIdx.x<total ? (total-1-(int)blockIdx.x)/(int)gridDim.x+1 : 0);
 auto at=[&](int i) { return Order==0 ? lo+i : (int)blockIdx.x+i*(int)gridDim.x; };
 // Warp kw's own weight words in slot s; once the warp has read them they hold its float4 partials
 // (lanes 0-31; up: 32-63), so partials need no shared memory of their own.
 auto own=[&](int s,int kw) {
  return reinterpret_cast<float4*>(ring+s*STk+(kw/WPC)*SCh+(kw%WPC)*Steps*32);
 };
 if(warp==Warps && lane==0) {
  for(int b=0;b<Slots*Q;++b) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(v5_su(&full[b])):"memory");
  for(int b=0;b<Slots;++b) {
   asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(v5_su(&empty[b])):"memory");
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(v5_su(&done[b])),"r"(Warps):"memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
 }
 __syncthreads();
 if(warp==Warps) {
  // Producer: task at(i) = (route block, tile) -> slot i%Slots, Q chunk copies, at most Depth in flight.
  for(int i=0;i<mine;++i) {
   const int s=i%Slots,task=at(i),tile=task&255;
   const int expert=blocks[task>>8];
   if(i>=Slots) {
    v5_wait(&empty[s],(unsigned)((i/Slots-1)&1));
    // The slot held generic-proxy partial stores; order them before the bulk copies overwrite it.
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
   }
   const unsigned* src=w+(long long)(expert*256+tile)*G::Task;
   unsigned* dst=ring+s*STk;
   for(int c=0;c<Q;++c) {
    const int j=i*Q+c;
    if(j>=Depth) {
     const int jj=j-Depth;
     v5_wait(&full[((jj/Q)%Slots)*Q+jj%Q],(unsigned)((jj/Q/Slots)&1));
    }
    if(lane==0) {
     unsigned long long* bar=&full[s*Q+c];
     asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(v5_su(bar)),"r"(SCh*4):"memory");
     v5_copy<Hint>(dst+c*SCh,src+c*SCh,SCh*4,bar);
    }
    __syncwarp();
   }
  }
 } else if(warp==Warps+1) {
  // Reducer: lane owns rows lane/4 and lane/4+8, columns (pairs) 2(lane%4) and 2(lane%4)+1 of the 16x8 tile.
  const int r=lane/4,j=lane%4;
  for(int i=0;i<mine;++i) {
   const int s=i%Slots,task=at(i),tile=task&255,block=task>>8;
   const float gsv=__ldg(gs+blocks[block]);
   const int p0=sorted[block*8+2*j],p1=sorted[block*8+2*j+1];
   v5_wait(&done[s],(unsigned)((i/Slots)&1));
   float4 g=own(s,0)[lane],u=Gated ? own(s,0)[32+lane] : g;
   #pragma unroll
   for(int p=1;p<Warps;++p) {
    const float4 a=own(s,p)[lane];
    g.x+=a.x;g.y+=a.y;g.z+=a.z;g.w+=a.w;
    if constexpr(Gated) { const float4 b=own(s,p)[32+lane]; u.x+=b.x;u.y+=b.y;u.z+=b.z;u.w+=b.w; }
   }
   __syncwarp();
   if(lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(v5_su(&empty[s])):"memory");
   const float gv[4]={g.x,g.y,g.z,g.w},uv[4]={u.x,u.y,u.z,u.w};
   #pragma unroll
   for(int q=0;q<4;++q) {
    const int p=q%2 ? p1 : p0,row=tile*16+r+(q/2)*8;
    if(p>=pairs) continue;
    float a=__bfloat162float(__float2bfloat16(gv[q]*gsv));
    if constexpr(Gated) {
     const float b=__bfloat162float(__float2bfloat16(uv[q]*gsv));
     a=a/(1.f+__expf(-a))*b;
    }
    out[(long long)p*4096+row]=__float2bfloat16(a);
   }
  }
 } else {
  const int kw=warp;
  const unsigned k16=16u+(unsigned)(pairs>>30);  // runtime 16: IMAD instead of LEA (see v5)
  uint2 xg[Steps];
  int current=-1;
  if constexpr(!Gated) asm volatile("griddepcontrol.wait;":::"memory");
  for(int i=0;i<mine;++i) {
   const int s=i%Slots,task=at(i),block=task>>8;
   if(block!=current) {
    // B operands of this route block: column lane/4 is pair sorted[block*8+lane/4] (zero for padding).
    current=block;
    const int p=sorted[block*8+lane/4];
    const bool live=p<pairs;
    const unsigned* x32=reinterpret_cast<const unsigned*>(x)+(long long)(live ? (Gated ? p/8 : p) : 0)*2048
                        +kw*Steps*8+lane%4;
    #pragma unroll
    for(int q=0;q<Steps;++q) xg[q]=live ? make_uint2(__ldg(x32+q*8),__ldg(x32+q*8+4)) : make_uint2(0u,0u);
   }
   const unsigned* cb=ring+s*STk+(kw/WPC)*SCh;
   const unsigned* wq=cb+(kw%WPC)*Steps*32+lane;
   const unsigned* sq=cb+(Gated?2:1)*G::CW+(kw%WPC)*Steps*4+lane/4;
   float c[Chains][4]={},u[Chains][4]={};
   v5_wait(&full[s*Q+kw/WPC],(unsigned)((i/Slots)&1));
   #pragma unroll
   for(int base=0;base<Steps;base+=Batch) {
    unsigned words[Batch],words_up[Gated ? Batch : 1],factors[Batch],up_factors[Gated ? Batch : 1];
    #pragma unroll
    for(int q=0;q<Batch;++q) {
     words[q]=wq[(base+q)*32];
     if constexpr(Gated) words_up[q]=wq[G::CW+(base+q)*32];
     if(q%2==0) {
      const unsigned v=sq[(base+q)*4];
      factors[q]=__byte_perm(v,0u,0x4140)*k16+0x73007300u;
      factors[q+1]=__byte_perm(v,0u,0x4342)*k16+0x73007300u;
      if constexpr(Gated) {
       const unsigned vu=sq[G::CS+(base+q)*4];
       up_factors[q]=__byte_perm(vu,0u,0x4140)*k16+0x73007300u;
       up_factors[q+1]=__byte_perm(vu,0u,0x4342)*k16+0x73007300u;
      }
     }
    }
    #pragma unroll
    for(int q=0;q<Batch;++q) {
     mma(c[q%Chains],words[q],factors[q],xg[base+q].x,xg[base+q].y);
     if constexpr(Gated) mma(u[q%Chains],words_up[q],up_factors[q],xg[base+q].x,xg[base+q].y);
    }
   }
   #pragma unroll
   for(int h=1;h<Chains;++h) {
    #pragma unroll
    for(int e=0;e<4;++e) { c[0][e]+=c[h][e]; u[0][e]+=u[h][e]; }
   }
   __syncwarp();  // every lane has read its words before the region is reused for partials
   float4* mine4=own(s,kw);
   mine4[lane]=make_float4(c[0][0],c[0][1],c[0][2],c[0][3]);
   if constexpr(Gated) mine4[32+lane]=make_float4(u[0][0],u[0][1],u[0][2],u[0][3]);
   __syncwarp();
   if(lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(v5_su(&done[s])):"memory");
  }
 }
}
template<bool Gated,int Slots,int Depth,int Hint,int Batch,int Order,int Chains>
void small_launch(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,tvm::ffi::TensorView ids,
 int* local,tvm::ffi::TensorView out) {
 using G=V5Geom<Gated,4>;
 constexpr int bytes=Slots*4*G::Chunk*4;
 const int pairs=(int)(ids.size(0)*ids.size(1));
 host::RuntimeCheck(ids.size(1)==8 && pairs<=63*8 && x.size(-1)==4096 && out.size(-1)==4096 && out.size(0)==pairs
                    && w.numel()==32LL*256*G::Task);
 auto kernel=fp4_ring_small<Gated,Slots,Depth,Hint,Batch,Order,Chains>;
 host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 auto stream=host::LaunchKernel::resolve_device(x.device());
 int sms=0;
 host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,x.device().device_id));
 cudaLaunchConfig_t config={};
 config.gridDim=dim3(sms);config.blockDim=dim3(18*32);config.dynamicSmemBytes=bytes;config.stream=stream;
 cudaLaunchAttribute attribute[1];
 attribute[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
 attribute[0].val.programmaticStreamSerializationAllowed=1;
 config.attrs=attribute;config.numAttrs=(!Gated && DPdl) ? 1 : 0;
 host::RuntimeDeviceCheck(cudaLaunchKernelEx(&config,kernel,(const __nv_bfloat16*)x.data_ptr(),
  (const unsigned*)w.data_ptr(),(const float*)gs.data_ptr(),(const int*)ids.data_ptr(),local,
  (__nv_bfloat16*)out.data_ptr(),pairs));
}
#define V6_UP true,SSlots,SDepth,SHint,SBatch,SOrder,SChains
#define V6_DN false,DSlots,DDepth,SHint,DBatch,SOrder,DChains
// Up: x [M,4096] -> mid [M*8,4096] (rows of live pairs) and local [M,8] (local expert or -1, for the finalize).
void openk_small_ring_up(tvm::ffi::TensorView x,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView local,tvm::ffi::TensorView mid) {
 host::RuntimeCheck(local.size(0)==ids.size(0) && local.size(1)==8);
 small_launch<V6_UP>(x,w,gs,ids,(int*)local.data_ptr(),mid);
}
// Down: mid [M*8,4096] -> y [M*8,4096] (rows of live pairs).
void openk_small_ring_down(tvm::ffi::TensorView mid,tvm::ffi::TensorView w,tvm::ffi::TensorView gs,
 tvm::ffi::TensorView ids,tvm::ffi::TensorView y) {
 small_launch<V6_DN>(mid,w,gs,ids,nullptr,y);
}
template<bool Gated,int Slots,int Depth,int Hint,int Batch,int Order,int Chains>
void small_resource(int64_t* out) {
 using G=V5Geom<Gated,4>;
 constexpr int bytes=Slots*4*G::Chunk*4;
 auto kernel=fp4_ring_small<Gated,Slots,Depth,Hint,Batch,Order,Chains>;
 host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
 cudaFuncAttributes attr;int blocks=0;
 host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr,kernel));
 host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,18*32,bytes));
 out[0]=attr.numRegs;out[1]=attr.localSizeBytes;out[2]=attr.sharedSizeBytes;out[3]=bytes;out[4]=blocks;
}
// [up; down] x [registers, local bytes, static smem, dynamic smem, resident CTAs/SM]
void openk_small_ring_resources(tvm::ffi::TensorView output) {
 host::RuntimeCheck(output.device().device_type==1 && output.size(0)==10);
 auto out=static_cast<int64_t*>(output.data_ptr());
 small_resource<V6_UP>(out);
 small_resource<V6_DN>(out+5);
}
}
"""


def _claude_v6_source(config):
    line = 'constexpr int SSlots=3,SDepth=4,SHint=1,SBatch=8,SOrder=0,SChains=1,DSlots=6,DDepth=8,DBatch=16,DChains=1,DPdl=1;'
    if _CLAUDE_V6_SOURCE.count(line) != 1:
        raise ValueError('v6 small ring source changed')
    return _CLAUDE_V6_SOURCE.replace(line, 'constexpr int ' + ','.join(f'{k}={v}' for k, v in config) + ';')


@functools.lru_cache(None)
def _claude_v6_load(config=_CLAUDE_V6_RING):
    source_text = _claude_v6_source(config)
    digest = hashlib.sha256(source_text.encode()).hexdigest()[:16]
    source = Path(tempfile.gettempdir()) / ('openk_fp4_small_ring_' + digest + '.cuh')
    source.write_text(source_text)
    return load_jit('openk_fp4_small_ring', digest, cuda_files=[str(source)],
                    cuda_wrappers=[('up', 'openk_small_ring_up'), ('down', 'openk_small_ring_down'),
                                   ('resources', 'openk_small_ring_resources')],
                    extra_cuda_cflags=['-O3', '-ftz=false'])


def _claude_v6_install(state, config=_CLAUDE_V6_RING):
    state['claude_v6_small'] = None
    ring = state.get('claude_v5_ring')
    if ring is None or state.get('ce_small_state') is None:
        return state
    module = _claude_v6_load(config)
    resources = torch.zeros(10, dtype=torch.int64)
    module.resources(resources)
    up, down = resources.view(2, 5).tolist()
    if min(up[4], down[4]) < 1 or up[1] or down[1]:
        return state
    m1 = state['claude_m1']['bank']
    state['claude_v6_small'] = dict(module=module, w13=ring['bank']['w13'], gs=m1['w13_gs'], w2=ring['bank']['w2'],
                                    gs2=m1['w2_gs'], resources=(up, down))
    return state


def _claude_v6_small(data, state, small):
    """v5's ce_components on the ring kernels. Up and down GEMMs plan the routes in-kernel (v5's route pack order,
    blocks of 8), down runs as the programmatic dependent of up, and SGLang's finalize follows. Outside
    _CLAUDE_V6_DOWN the down GEMM is v5's humming kernel, fed by v5's route pack."""
    x = data['hidden_states']
    ids = data['topk_ids']
    m, h = x.shape
    ring = state['claude_v6_small']
    mid = torch.empty((m * 8, 4096), device=x.device, dtype=x.dtype)
    down = torch.empty((m * 8, h), device=x.device, dtype=x.dtype)
    local = torch.empty((m, 8), device=x.device, dtype=torch.int32)
    ring['module'].up(x, ring['w13'], ring['gs'], ids, local, mid)
    if _CLAUDE_V6_DOWN[0] <= m < _CLAUDE_V6_DOWN[1]:
        ring['module'].down(mid, ring['w2'], ring['gs2'], ids, down)
    else:
        config = small['indexed_config']
        local, sorted_ids, experts, padded, locks = _moe_v2_aux_pack_routes(
            ids, config[0], 2 * small['indexed_sms'] * config[4])
        bank = small['indexed_bank']
        grid = small['indexed_sms'] * config[4]
        workspace = torch.empty(grid * config[0] * config[1], device=x.device, dtype=torch.float32)
        small['indexed_module'].run(mid, bank['w2'], bank['w2_sf'], bank['w2_gs'], down,
                                    sorted_ids, experts, padded, locks, workspace, 1, h)
    return _small_m_finalize(down.view(m, 8, h), data['topk_weights'], small['norm_w'], local)


_claude_v5_prepare = prepare
_claude_v5_kernel = kernel_fn


def prepare(weights):
    return _claude_v6_install(_claude_v5_prepare(weights))


def kernel_fn(data, state):
    m = data['hidden_states'].shape[0]
    ids = data['topk_ids']
    if (_CLAUDE_V6_ROUTES[0] <= m < _CLAUDE_V6_ROUTES[1] and state.get('claude_v6_small') is not None
            and ce_enabled(data, state) and ids.dtype == torch.int32 and ids.is_contiguous()
            and tuple(ids.shape) == (m, 8)):
        six = state.get('claude_small6_state')
        small = six if six is not None and m >= _CLAUDE_SMALL_MIN_M else state['ce_small_state']
        return _claude_v6_small(data, state, small)
    return _claude_v5_kernel(data, state)
