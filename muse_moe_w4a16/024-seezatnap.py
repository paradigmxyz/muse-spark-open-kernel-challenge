# okc: problem=muse_moe_w4a16
# Portions adapted from vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e), Apache License 2.0.
# (The vjeux file is embedded unmodified as _VG_SRC below and used only for M == 1 and the bs ~256 band; see
#  the WS-TOP25 VG block at the end. Everything else is the team's own kernels.)
# robust_zr: the vjeux MAIN build compiles that source plus one zero-local-route guard (wgs_ranges); see the VG block.
# G39: use the checked G33 N128/K256 path at1..4 tokens, G34 elsewhere.
# Parent baseline SHA256: 4fc48bd9cdfd749863c93a2dbf4e556e0c38fb04acc4fa48a53ef34cbf6c92a1
# Local finalizer adapted from SGLang commit a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f,
# python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py
# Upstream SHA256: 9b816e971817f96a22d2d09424dc8dfa6f6020e18de73fb895674c76494fe591
# Changes: guard 1<=M<=8/EP8 bank(0,32), upper-bound local-id check, masked Y loads,
# fixed launch and enable_fp_fusion=False. Stock BF16-rounded gain is unchanged.
# Modifications (team v2 w79): proxy fence on the mm_k and moe_x rings between generic reads of a slot and the bulk copy into it.
# Modifications (team v2 w146, w147): moe_x's finalize reads y with a plain load.
# Modifications (team v2 w163, w165): moe_x's final pass keeps the live-route mask in its own shared word, apart from the claimed-token word.
# Modifications (team v2 w232): T=1 finalizer uses 8 column partitions (tested w73 alternative).
# Modifications (team v2 w209): mm_k's dev-only phase stamps (PST, never active: the launcher passes no stamp buffer) are compiled out.
"""SGLang's NVFP4 expert path for Muse Spark Open on H200 (Marlin MoE runner), at SGLang commit
a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f: MuseSpark1xFp4Experts._forward_marlin, starting after the pre-expert norm.

prepare() repacks the experts into Marlin's layout with prepare_moe_nvfp4_layer_for_marlin,
as SGLang does at load. kernel_fn runs moe_align_block_size, two moe_wna16_marlin_gemm
(W4A16, FP32 reduce), silu_and_mul and the Triton post-expert-norm weighted sum.

Differs from SGLang: the expert all-reduce is not run."""

from typing import TypedDict

import types

import torch
import triton
import triton.language as tl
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


def _g4_prepare(weights):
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


@triton.jit
def _g3_post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            local_id = tl.load(ids_ptr + tok * TOPK + k)
            live = (local_id >= 0) & (local_id < 32)
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask & live, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)



# G62 is the checked G3 finalizer with only its local-route predicate
# changed to use fresh global expert IDs.
@triton.jit
def _g62_post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    LOCAL_START: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            gid = tl.load(ids_ptr + tok * TOPK + k)
            live = (gid >= LOCAL_START) & (gid < LOCAL_START + 32)
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask & live, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)



# The included Marlin source is supplied by the pinned SGLang image. Renaming
# the device entry point gives this submission its own kernel/launch attributes.
_G34_CUDA = r"""
#include <sgl_kernel/tensor.h>
#include <cstdio>
#define Marlin Goal34Marlin
#include "gemm/marlin_moe/marlin_template.h"
#undef Marlin

using tvm::ffi::TensorView;
using namespace sglang;

template <bool Eight>
void g34_launch(TensorView a, TensorView c, TensorView b, TensorView scales,
               TensorView gs, TensorView workspace, TensorView sorted,
               TensorView experts, TensorView padded, TensorView weights,
               TensorView temp, int top_k, int n, int sms, int shared_mem) {
  auto kernel = device::marlin_moe::Goal34Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 16, 8, Eight, 4, 1, false, false, false>;
  const int m = a.size(0);
  const int k = a.size(1);
  cudaStream_t stream = host::LaunchKernel::resolve_device(a.device());
  kernel<<<sms, 256, shared_mem, stream>>>(
      static_cast<const int4*>(a.data_ptr()),
      static_cast<const int4*>(b.data_ptr()),
      static_cast<int4*>(c.data_ptr()),
      static_cast<int4*>(temp.data_ptr()),
      nullptr,
      static_cast<const int4*>(scales.data_ptr()),
      static_cast<const uint16_t*>(gs.data_ptr()),
      nullptr, nullptr,
      static_cast<const int32_t*>(sorted.data_ptr()),
      static_cast<const int32_t*>(experts.data_ptr()),
      static_cast<const int32_t*>(padded.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      top_k, false, false, k / 16, m, n, k,
      static_cast<int*>(workspace.data_ptr()), false, false, true, shared_mem);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

void g34_setup(int64_t shared_mem) {
  auto k8 = device::marlin_moe::Goal34Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 16, 8, true, 4, 1, false, false, false>;
  auto k16 = device::marlin_moe::Goal34Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 16, 8, false, 4, 1, false, false, false>;
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem));
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem));
}

int64_t g34_resources(int64_t shared_mem, int64_t block_m) {
  auto k8 = device::marlin_moe::Goal34Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 16, 8, true, 4, 1, false, false, false>;
  auto k16 = device::marlin_moe::Goal34Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 16, 8, false, 4, 1, false, false, false>;
  auto kernel = block_m == 8 ? k8 : k16;
  cudaFuncAttributes attr;
  int occupancy = 0;
  host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr, kernel));
  host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, 256, shared_mem));
  std::printf("G34 N256/K128 M%lld regs=%d local=%zu dynamic_shared=%lld occupancy=%d\n",
              static_cast<long long>(block_m), attr.numRegs, attr.localSizeBytes, static_cast<long long>(shared_mem), occupancy);
  return occupancy;
}

void g34_gemm(TensorView a, TensorView c, TensorView b, TensorView scales,
             TensorView gs, TensorView workspace, TensorView sorted,
             TensorView experts, TensorView padded, TensorView weights,
             TensorView temp, int64_t block_m, int64_t top_k, int64_t n,
             int64_t sms, int64_t shared_mem) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, 4096}).with_dtype<bf16_t>().with_device(device).verify(a);
  TensorMatcher({a.size(0) * top_k, n}).with_dtype<bf16_t>().with_device(device).verify(c);
  TensorMatcher({32, 256, n * 2}).with_dtype<int32_t>().with_device(device).verify(b);
  TensorMatcher({32, 256, n}).with_dtype<fp8_e4m3_t>().with_device(device).verify(scales);
  TensorMatcher({32}).with_dtype<bf16_t>().with_device(device).verify(gs);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(workspace);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(experts);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(padded);
  TensorMatcher({-1, 8}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(temp);
  RuntimeCheck(n == 4096 || n == 8192, "unsupported output width");
  RuntimeCheck(block_m == 8 || block_m == 16, "unsupported route tile");
  RuntimeCheck(top_k == 1 || top_k == 8, "unsupported route multiplier");
  RuntimeCheck(sms > 0 && sms <= 512, "unsupported SM count");
  RuntimeCheck(shared_mem >= 98304, "insufficient shared memory");
  RuntimeCheck(workspace.size(0) >= sms, "workspace too small");
  RuntimeCheck(temp.size(0) >= sms * 16 * 256, "FP32 scratch too small");
  if (block_m == 8)
    g34_launch<true>(a, c, b, scales, gs, workspace, sorted, experts, padded,
                    weights, temp, top_k, n, sms, shared_mem);
  else
    g34_launch<false>(a, c, b, scales, gs, workspace, sorted, experts, padded,
                     weights, temp, top_k, n, sms, shared_mem);
}
"""


from functools import lru_cache


@lru_cache(maxsize=1)
def _g34_module():
    from tvm_ffi.cpp import load_inline
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
    return load_inline(
        name="okc_goal34_marlin_occupancy_v1",
        cuda_sources=_G34_CUDA,
        functions=["g34_setup", "g34_gemm", "g34_resources"],
        extra_include_paths=[str(KERNEL_PATH / "include"), str(KERNEL_PATH / "csrc")],
        extra_cuda_cflags=["-std=c++20", "--maxrregcount=128", "-O3", "--expt-relaxed-constexpr", "-DSGL_CUDA_ARCH=900"],
    )


def prepare(weights):
    state = _g4_prepare(weights)
    device = weights["w13"].device
    props = torch.cuda.get_device_properties(device)
    state["g34_plan"] = None
    if (props.major, props.minor) == (9, 0) and props.shared_memory_per_block_optin >= 133120:
        with torch.cuda.device(device):
            module = _g34_module()
            module.g34_setup(props.shared_memory_per_block_optin)
        shared_mem = props.shared_memory_per_block_optin
        half8 = module.g34_resources(shared_mem // 2 - 1024, 8)
        half16 = module.g34_resources(shared_mem // 2 - 1024, 16)
        state["g34_plan"] = (module, props.multi_processor_count, shared_mem, half8, half16)
    return state


def _g34_marlin_gemm(a, c, b, bias, scales, gs, zeros, g_idx, perm, workspace,
                    sorted_ids, experts, padded, weights, *, g34_plan=None, **kwargs):
    custom = (
        g34_plan is not None and kwargs["moe_block_size"] in (8, 16)
        and kwargs["size_k"] == 4096 and kwargs["size_n"] in (4096, 8192)
        and kwargs["top_k"] in (1, 8) and kwargs["is_ep"]
        and kwargs["b_q_type"] == scalar_types.float4_e2m1f
        and kwargs["is_k_full"] and kwargs["use_fp32_reduce"]
        and not kwargs["use_atomic_add"] and not kwargs["mul_topk_weights"]
        and not kwargs["is_zp_float"]
        and bias is None and zeros is None and g_idx is None and perm is None
        and a.is_cuda and a.dtype == torch.bfloat16 and a.is_contiguous()
        and b.shape[0] == 32
    )
    if not custom:
        return moe_wna16_marlin_gemm(a, c, b, bias, scales, gs, zeros, g_idx, perm,
                                    workspace, sorted_ids, experts, padded, weights, **kwargs)
    module, sms, shared_mem, half8, half16 = g34_plan
    half_occupancy = half8 if kwargs["moe_block_size"] == 8 else half16
    # Fresh reduction scratch; never retain activation-derived contents in state.
    temp = torch.empty(sms * 4 * 16 * 256, dtype=torch.float32, device=a.device)
    # weights retains the original [tokens, 8] shape for both GEMMs.
    # The M1 result favors one CTA; more tokens need additional latency hiding.
    ctas_per_sm = 1 if weights.shape[0] <= 4 or half_occupancy < 2 or shared_mem // 2 - 1024 < 98304 else 2
    launch_shared_mem = shared_mem if ctas_per_sm == 1 else shared_mem // 2 - 1024
    module.g34_gemm(a, c, b, scales, gs, workspace, sorted_ids, experts, padded,
                   weights, temp, kwargs["moe_block_size"], kwargs["top_k"],
                   kwargs["size_n"], sms * ctas_per_sm, launch_shared_mem)
    return c



@triton.jit
def _g34_compact_kernel(Sorted, Experts, Padded, SortedOut, ExpertsOut, PaddedOut,
                        CAP: tl.constexpr, NB: tl.constexpr, BM: tl.constexpr,
                        BB: tl.constexpr):
    b = tl.arange(0, BB)
    padded = tl.load(Padded)
    valid_block = (b < NB) & (b * BM < padded)
    e = tl.load(Experts + b, valid_block, -1)
    live = valid_block & (e >= 0) & (e < 32)
    dst = tl.cumsum(live.to(tl.int32), 0) - 1
    count = tl.sum(live.to(tl.int32), 0)
    tl.store(PaddedOut, count * BM)
    tl.store(ExpertsOut + dst, e, mask=live)
    row = tl.arange(0, BM)
    off = b[:, None] * BM + row[None, :]
    values = tl.load(Sorted + off, mask=live[:, None] & (off < CAP), other=0)
    tl.store(SortedOut + dst[:, None] * BM + row[None, :], values,
             mask=live[:, None] & (off < CAP))


def _g34_compact(sorted_ids, experts, padded, block_m):
    new_sorted = torch.empty_like(sorted_ids)
    new_experts = torch.empty_like(experts)
    new_padded = torch.empty_like(padded)
    _g34_compact_kernel[(1,)](
        sorted_ids, experts, padded, new_sorted, new_experts, new_padded,
        CAP=sorted_ids.numel(), NB=experts.numel(), BM=block_m,
        BB=triton.next_power_of_2(experts.numel()), num_warps=4,
    )
    return new_sorted, new_experts, new_padded


def kernel_fn(data, state):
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
        # Estimate routes per expert over the global router, not all routes over
        # this GPU's local bank. This only selects a valid Marlin tile size;
        # moe_align still groups every fresh local route, including skewed loads.
        if num_tokens * TOP_K / N_EXPERTS / block_size_m < 0.9:
            break
    # Reuse each expert weight tile over up to16 routes at larger batches.
    if num_tokens >= 64 and block_size_m == 8:
        block_size_m = 16
    if num_tokens == 1 and expert_map is None:
        from sglang.kernels.ops.moe.moe_align_single_token import moe_align_single_token

        sorted_ids, block_experts, n_padded = moe_align_single_token(local_ids, block_size_m)
    else:
        sorted_ids, block_experts, n_padded = moe_align_block_size(
            local_ids, block_size_m, N_EXPERTS if expert_map is not None else bank["count"])

    if state["g34_plan"] is not None and block_size_m in (8, 16):
        sorted_ids, block_experts, n_padded = _g34_compact(
            sorted_ids, block_experts, n_padded, block_size_m)

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=expert_map is not None,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False, g34_plan=state["g34_plan"])
    ws = state["workspace"]
    cache1 = _g34_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = _g34_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    if (1 <= num_tokens < 32 and size_k == 4096 and size_n == 4096
            and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096
            and cfg["top_k"] == 8 and cfg["n_experts"] == 256
            and cfg["sharding"] == "ep8"
            and cfg["local_start"] == 0 and cfg["local_count"] == 32):
        out = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
        _g3_post_expert_norm_weighted_sum_kernel[(num_tokens,)](
            y, state["norm_w"], topk_weights, out, local_ids,
            TOPK=8, H=4096, eps=POST_NORM_EPS,
            APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
            BLOCK_H=4096, num_warps=8, num_stages=2, enable_fp_fusion=False,
        )
        return out
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# G33 small-token donor; unchanged CUDA/math, selected by shape only.
_G33_CUDA = r"""
#include <sgl_kernel/tensor.h>
#include <cstdio>
#define Marlin Goal33Marlin
#include "gemm/marlin_moe/marlin_template.h"
#undef Marlin

using tvm::ffi::TensorView;
using namespace sglang;

template <bool Eight>
void g33_launch(TensorView a, TensorView c, TensorView b, TensorView scales,
               TensorView gs, TensorView workspace, TensorView sorted,
               TensorView experts, TensorView padded, TensorView weights,
               TensorView temp, int top_k, int n, int sms, int shared_mem) {
  auto kernel = device::marlin_moe::Goal33Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 8, 16, Eight, 4, 1, false, true, false>;
  const int m = a.size(0);
  const int k = a.size(1);
  cudaStream_t stream = host::LaunchKernel::resolve_device(a.device());
  kernel<<<sms, 256, shared_mem, stream>>>(
      static_cast<const int4*>(a.data_ptr()),
      static_cast<const int4*>(b.data_ptr()),
      static_cast<int4*>(c.data_ptr()),
      static_cast<int4*>(temp.data_ptr()),
      nullptr,
      static_cast<const int4*>(scales.data_ptr()),
      static_cast<const uint16_t*>(gs.data_ptr()),
      nullptr, nullptr,
      static_cast<const int32_t*>(sorted.data_ptr()),
      static_cast<const int32_t*>(experts.data_ptr()),
      static_cast<const int32_t*>(padded.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      top_k, false, true, k / 16, m, n, k,
      static_cast<int*>(workspace.data_ptr()), false, false, true, shared_mem);
  host::RuntimeDeviceCheck(cudaGetLastError());
}

void g33_setup(int64_t shared_mem) {
  auto k8 = device::marlin_moe::Goal33Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 8, 16, true, 4, 1, false, true, false>;
  auto k16 = device::marlin_moe::Goal33Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 8, 16, false, 4, 1, false, true, false>;
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem));
  host::RuntimeDeviceCheck(cudaFuncSetAttribute(k16, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem));
}

int64_t g33_resources(int64_t shared_mem, int64_t block_m) {
  auto k8 = device::marlin_moe::Goal33Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 8, 16, true, 4, 1, false, true, false>;
  auto k16 = device::marlin_moe::Goal33Marlin<
      __nv_bfloat16, host::kFE2M1f.id(), host::kFE4M3fn.id(),
      256, 1, 8, 16, false, 4, 1, false, true, false>;
  auto kernel = block_m == 8 ? k8 : k16;
  cudaFuncAttributes attr;
  int occupancy = 0;
  host::RuntimeDeviceCheck(cudaFuncGetAttributes(&attr, kernel));
  host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, kernel, 256, shared_mem));
  std::printf("G33 N128/K256 M%lld regs=%d local=%zu dynamic_shared=%lld occupancy=%d\n",
              static_cast<long long>(block_m), attr.numRegs, attr.localSizeBytes, static_cast<long long>(shared_mem), occupancy);
  return occupancy;
}

void g33_gemm(TensorView a, TensorView c, TensorView b, TensorView scales,
             TensorView gs, TensorView workspace, TensorView sorted,
             TensorView experts, TensorView padded, TensorView weights,
             TensorView temp, int64_t block_m, int64_t top_k, int64_t n,
             int64_t sms, int64_t shared_mem) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1, 4096}).with_dtype<bf16_t>().with_device(device).verify(a);
  TensorMatcher({a.size(0) * top_k, n}).with_dtype<bf16_t>().with_device(device).verify(c);
  TensorMatcher({32, 256, n * 2}).with_dtype<int32_t>().with_device(device).verify(b);
  TensorMatcher({32, 256, n}).with_dtype<fp8_e4m3_t>().with_device(device).verify(scales);
  TensorMatcher({32}).with_dtype<bf16_t>().with_device(device).verify(gs);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(workspace);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(experts);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(padded);
  TensorMatcher({-1, 8}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(temp);
  RuntimeCheck(n == 4096 || n == 8192, "unsupported output width");
  RuntimeCheck(block_m == 8 || block_m == 16, "unsupported route tile");
  RuntimeCheck(top_k == 1 || top_k == 8, "unsupported route multiplier");
  RuntimeCheck(sms > 0 && sms <= 512, "unsupported SM count");
  RuntimeCheck(shared_mem >= 114688, "insufficient shared memory");
  RuntimeCheck(workspace.size(0) >= sms, "workspace too small");
  RuntimeCheck(temp.size(0) >= sms * 16 * 256, "FP32 scratch too small");
  if (block_m == 8)
    g33_launch<true>(a, c, b, scales, gs, workspace, sorted, experts, padded,
                    weights, temp, top_k, n, sms, shared_mem);
  else
    g33_launch<false>(a, c, b, scales, gs, workspace, sorted, experts, padded,
                     weights, temp, top_k, n, sms, shared_mem);
}
"""

@lru_cache(maxsize=1)
def _g33_module():
    from tvm_ffi.cpp import load_inline
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
    return load_inline(
        name="okc_goal33_marlin_occupancy_v1",
        cuda_sources=_G33_CUDA,
        functions=["g33_setup", "g33_gemm", "g33_resources"],
        extra_include_paths=[str(KERNEL_PATH / "include"), str(KERNEL_PATH / "csrc")],
        extra_cuda_cflags=["-std=c++20", "--maxrregcount=128", "-O3", "--expt-relaxed-constexpr", "-DSGL_CUDA_ARCH=900"],
    )

def _g33_marlin_gemm(a, c, b, bias, scales, gs, zeros, g_idx, perm, workspace,
                    sorted_ids, experts, padded, weights, *, g33_plan=None, **kwargs):
    custom = (
        g33_plan is not None and kwargs["moe_block_size"] in (8, 16)
        and kwargs["size_k"] == 4096 and kwargs["size_n"] in (4096, 8192)
        and kwargs["top_k"] in (1, 8) and kwargs["is_ep"]
        and kwargs["b_q_type"] == scalar_types.float4_e2m1f
        and kwargs["is_k_full"] and kwargs["use_fp32_reduce"]
        and not kwargs["use_atomic_add"] and not kwargs["mul_topk_weights"]
        and not kwargs["is_zp_float"]
        and bias is None and zeros is None and g_idx is None and perm is None
        and a.is_cuda and a.dtype == torch.bfloat16 and a.is_contiguous()
        and b.shape[0] == 32
    )
    if not custom:
        return moe_wna16_marlin_gemm(a, c, b, bias, scales, gs, zeros, g_idx, perm,
                                    workspace, sorted_ids, experts, padded, weights, **kwargs)
    module, sms, shared_mem, half8, half16 = g33_plan
    half_occupancy = half8 if kwargs["moe_block_size"] == 8 else half16
    # Fresh reduction scratch; never retain activation-derived contents in state.
    temp = torch.empty(sms * 4 * 16 * 256, dtype=torch.float32, device=a.device)
    # weights retains the original [tokens, 8] shape for both GEMMs.
    # The M1 result favors one CTA; more tokens need additional latency hiding.
    ctas_per_sm = 1 if weights.shape[0] <= 4 or half_occupancy < 2 or shared_mem // 2 - 1024 < 114688 else 2
    launch_shared_mem = shared_mem if ctas_per_sm == 1 else shared_mem // 2 - 1024
    module.g33_gemm(a, c, b, scales, gs, workspace, sorted_ids, experts, padded,
                   weights, temp, kwargs["moe_block_size"], kwargs["top_k"],
                   kwargs["size_n"], sms * ctas_per_sm, launch_shared_mem)
    return c

def _g39_add_small_plan(weights, state):
    device = weights["w13"].device
    props = torch.cuda.get_device_properties(device)
    state["g33_plan"] = None
    if (props.major, props.minor) == (9, 0) and props.shared_memory_per_block_optin >= 133120:
        with torch.cuda.device(device):
            module = _g33_module()
            module.g33_setup(props.shared_memory_per_block_optin)
        shared_mem = props.shared_memory_per_block_optin
        half8 = module.g33_resources(shared_mem // 2 - 1024, 8)
        half16 = module.g33_resources(shared_mem // 2 - 1024, 16)
        state["g33_plan"] = (module, props.multi_processor_count, shared_mem, half8, half16)
    return state

def _g39_small_kernel(data, state):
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
        # Estimate routes per expert over the global router, not all routes over
        # this GPU's local bank. This only selects a valid Marlin tile size;
        # moe_align still groups every fresh local route, including skewed loads.
        if num_tokens * TOP_K / N_EXPERTS / block_size_m < 0.9:
            break
    # Reuse each expert weight tile over up to16 routes at larger batches.
    if num_tokens >= 64 and block_size_m == 8:
        block_size_m = 16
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
                  use_fp32_reduce=True, is_zp_float=False, g33_plan=state["g33_plan"])
    ws = state["workspace"]
    cache1 = _g33_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = _g33_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    if (1 <= num_tokens < 32 and size_k == 4096 and size_n == 4096
            and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096
            and cfg["top_k"] == 8 and cfg["n_experts"] == 256
            and cfg["sharding"] == "ep8"
            and cfg["local_start"] == 0 and cfg["local_count"] == 32):
        out = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
        _g3_post_expert_norm_weighted_sum_kernel[(num_tokens,)](
            y, state["norm_w"], topk_weights, out, local_ids,
            TOPK=8, H=4096, eps=POST_NORM_EPS,
            APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
            BLOCK_H=4096, num_warps=8, num_stages=2, enable_fp_fusion=False,
        )
        return out
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


_g39_parent_prepare = prepare
_g39_parent_kernel = kernel_fn


def prepare(weights):
    return _g39_add_small_plan(weights, _g39_parent_prepare(weights))


def kernel_fn(data, state):
    if 1 <= data['hidden_states'].shape[0] <= 4:
        return _g39_small_kernel(data, state)
    return _g39_parent_kernel(data, state)

# G42 CTA load ring adapted from Lee Penkman, Copyright 2026, Apache-2.0.
# Source: https://github.com/lee101/openkernels at95494eb99cf1c0264b71cdd9f2c87285a4df4843
# Modified: separate ordered GEMM phases, fresh queues, BF16 intermediates,
# stock finalizer, explicit async fences and barrier retirement. No global completion spins.
# 
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
# 
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
# 
#    1. Definitions.
# 
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
# 
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
# 
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
# 
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
# 
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
# 
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
# 
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
# 
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
# 
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
# 
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
# 
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
# 
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
# 
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
# 
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
# 
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
# 
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
# 
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
# 
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
# 
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
# 
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
# 
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
# 
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
# 
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
# 
#    END OF TERMS AND CONDITIONS
# 
#    APPENDIX: How to apply the Apache License to your work.
# 
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
# 
#    Copyright [yyyy] [name of copyright owner]
# 
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# 

_G42_CUDA = r"""

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <c10/cuda/CUDAException.h>

#define HD 4096
#define NLOC 32
#define HSB 2304
#define NHS 16
#ifndef TP
#define TP 32
#endif
#define XROW 528
#ifndef NCW
#define NCW 8
#endif
#define NTH ((NCW + 1) * 32)
#define TPR (NCW * RPW)
#define WB (TPR * HSB)
#define SLOTB (WB + TP * XROW)
#define NRB1 (8192 / (16 * TPR))
#define NRB2 (4096 / (16 * TPR))
#define C_Q 0
#ifndef CPB
#define CPB 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TMA 1
#define FULLCNT 33
#else
#define TMA 0
#define FULLCNT 32
#endif

struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const __nv_bfloat16* x; const int* ids;
  __nv_bfloat16* inter; __nv_bfloat16* y; int* ctr;
  int M, lo;
};
struct Hdr { int g, e, rb, ps, s, ntok, flags, pad; };
struct Sm {
  Hdr hdr[NSLOT];
  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], base[NLOC];
  int segst[2 * NLOC + 1], segk[2 * NLOC];
  int nseg, na, ntot, nw2, flag;
  int wc[NTH / 32][NLOC];
};

__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g) : "memory"); }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }
__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {
#if TMA
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#endif
}
#if TMA
__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(n) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
#endif

template <int NT>
__device__ __forceinline__ void stage(float (&acc)[RPW][4][4], const uint8_t* wsm, const uint8_t* xs, int lane) {
  const int g = lane >> 2, t = lane & 3;
  uint2 sc[RPW];
#pragma unroll
  for (int r = 0; r < RPW; r++) sc[r] = *(const uint2*)(wsm + r * HSB + 2048 + lane * 8);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    uint4 w[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) w[r] = *(const uint4*)(wsm + r * HSB + c * 512 + lane * 16);
    uint4 b[NT][2];
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) b[n][h] = *(const uint4*)(xs + (n * 8 + g) * XROW + c * 128 + t * 32 + h * 16);
    uint32_t sA[RPW], sB[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      const uint32_t sw = c < 2 ? sc[r].x : sc[r].y;
      sA[r] = sc2(sw, (c & 1) ? 0x4242 : 0x4040); sB[r] = sc2(sw, (c & 1) ? 0x4343 : 0x4141);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
      for (int r = 0; r < RPW; r++) {
        const uint32_t q = j == 0 ? w[r].x : j == 1 ? w[r].y : j == 2 ? w[r].z : w[r].w;
        const uint32_t a0 = bmul(q & 0x81C081C0u, sA[r]);
        const uint32_t a1 = bmul(((q << 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sB[r]);
        const uint32_t a2 = bmul((q << 6) & 0x81C081C0u, sA[r]);
        const uint32_t a3 = bmul(((q >> 5) & 0x01C001C0u) | ((q << 5) & 0x80008000u), sB[r]);
        constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];
          mma(acc[r][n * CH + j % CH], a0, a1, a2, a3, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
        }
      }
    }
  }
}


// Each phase owns its output rows; no split-K accumulation or global completion counter.
template <int NT>
__device__ __forceinline__ void epilogue(const P& p, Sm* sm, const uint16_t* list,
    float (&acc)[RPW][4][4], const Hdr& h, int wid, int lane) {
  const int g = lane >> 2, t = lane & 3, e = h.e, ntok = h.ntok;
  const uint16_t* lst = list + sm->off[e] + h.ps * TP;
  constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
  if (CH > 1) {
#pragma unroll
    for (int r = 0; r < RPW; r++) {
#pragma unroll
      for (int n = 0; n < NT; n++) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float v = acc[r][n * CH][i];
#pragma unroll
          for (int k = 1; k < CH; k++) v += acc[r][n * CH + k][i];
          acc[r][n][i] = v;
        }
      }
    }
  }
  const float gs = h.g ? p.g2[p.lo + e] : p.g1[p.lo + e];
#pragma unroll
  for (int r = 0; r < RPW; r++) {
    const int mt = h.rb * TPR + wid * RPW + r;
#pragma unroll
    for (int n = 0; n < NT; n++) {
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int tok = n * 8 + 2 * t + hh;
        if (tok < ntok) {
          if (!h.g) {
            // Match the two BF16 GEMM outputs before the stock SwiGLU arithmetic.
            const float gate = __bfloat162float(__float2bfloat16(acc[r][n][hh] * gs));
            const float up = __bfloat162float(__float2bfloat16(acc[r][n][2 + hh] * gs));
            p.inter[(size_t)lst[tok] * HD + mt * 8 + g] =
                __float2bfloat16(gate / (1.f + __expf(-gate)) * up);
          } else {
            // Raw BF16 expert result; the unchanged finalizer applies norm and route weights.
            __nv_bfloat16* row = p.y + (size_t)lst[tok] * HD + mt * 16 + g;
            row[0] = __float2bfloat16(acc[r][n][hh] * gs);
            row[8] = __float2bfloat16(acc[r][n][2 + hh] * gs);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ void decode(const Sm* sm, int ks, int u, int& g, int& e, int& rb, int& kp, int& ps) {
  int k = 0;
  while (sm->segst[k + 1] <= u) k++;
  const int code = sm->segk[k];
  g = code >> 6; e = sm->act[code & 63];
  const int np = sm->np[e];
  int v = u - sm->segst[k];
  kp = v % ks; v /= ks; ps = v % np; rb = v / np;
}

template <int PHASE>
__global__ void __launch_bounds__(NTH, CPB) moe_kernel(P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = p.M * 8;
  constexpr int ks = 1;
  Sm* sm = (Sm*)(smem + NSLOT * SLOTB + NSLOT * 16);
  uint16_t* list = (uint16_t*)(sm + 1);
  uint8_t* lid = smem;                       // prologue scratch in the ring
  uint16_t* posi = (uint16_t*)(smem + 4096);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t fullb = sbase + NSLOT * SLOTB, emptyb = fullb + NSLOT * 8;
  if (tid < NSLOT) { mbinit(fullb + tid * 8, FULLCNT); mbinit(emptyb + tid * 8, NCW); }
  if (tid < NLOC) sm->base[tid] = 0;
#if TMA
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
  int u = 0, nx = 0;
  if (tid == NCW * 32) u = atomicAdd(p.ctr + C_Q, 1);
  for (int i = tid; i < R; i += NTH) { unsigned e = p.ids[i] - p.lo; lid[i] = e < NLOC ? e : 0xff; }
  __syncthreads();
  const unsigned ltm = (1u << lane) - 1;
  for (int c0 = 0; c0 < R; c0 += NTH) {  // stable per-expert lists (route order), identical in every CTA
    const int i = c0 + tid;
    const int e = i < R ? lid[i] : 0xff;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    sm->wc[wid][lane] = 0;
    __syncwarp();
    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);
    __syncthreads();
    if (tid < NLOC) { int s = sm->base[tid];
      for (int w = 0; w < NTH / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }
      sm->base[tid] = s; }
    __syncthreads();
    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);
    __syncthreads();
  }
  if (wid == 0) {
    const int c = sm->base[lane];
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TP - 1) / TP;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
    if (c > 0) sm->act[rk] = lane;
    const unsigned am = __ballot_sync(0xffffffffu, c > 0);
    int w2 = c > 0 ? NRB2 * ((c + TP - 1) / TP) * NCW : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    __syncwarp();
    if (lane == 0) {
      const int na = __popc(am);
      int ns = 0, u = 0;
      auto push = [&](int g, int a) { sm->segst[ns] = u; sm->segk[ns] = g * 64 + a; u += (g ? NRB2 : NRB1) * ks * sm->np[sm->act[a]]; ns++; };
      for (int a = 0; a < na; a++) push(PHASE, a);
      sm->segst[ns] = u; sm->nseg = ns; sm->ntot = u; sm->na = na; sm->nw2 = w2;
    }
  }
  __syncthreads();
  for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) list[sm->off[e] + posi[i]] = i; }
  __syncthreads();
  // Prologue aliases the raw-load ring. Publish its generic accesses before TMA reuse.
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const int ntot = sm->ntot;
  if (wid == NCW) {  // producer
    u = __shfl_sync(0xffffffffu, u, 0); nx = __shfl_sync(0xffffffffu, nx, 0);
    const int nst = NHS / ks;
    int seq = 0;
    for (; u < ntot;) {
      int g, e, rb, kp, ps; decode(sm, ks, u, g, e, rb, kp, ps);
      const int ntok = min(TP, sm->cnt[e] - ps * TP);
      const uint16_t* lst = list + sm->off[e] + ps * TP;
      const uint8_t* wsrc = (g ? p.w2 + (size_t)((p.lo + e) * 256 + rb * TPR) * NHS * HSB
                               : p.w1 + (size_t)((p.lo + e) * 512 + rb * TPR) * NHS * HSB);
      const uint8_t* xsrc = g ? (const uint8_t*)p.inter : (const uint8_t*)p.x;
      int myrow = -1;
      if (lane < ntok) { const int r = lst[lane]; myrow = g ? r : r >> 3; }
      for (int i = 0; i < nst; i++, seq++) {
        const int slot = seq % NSLOT, s = kp * nst + i;
        if (i == nst - 1 && lane == 0) nx = atomicAdd(p.ctr + C_Q, 1);
        if (seq >= NSLOT) mbwait(emptyb + slot * 8, ((seq / NSLOT) - 1) & 1);
        if (lane == 0) { sm->hdr[slot] = Hdr{g, e, rb, ps, s, ntok, (i == 0 ? 1 : 0) | (i == nst - 1 ? 2 : 0) | ((!g && rb == 0 && kp == 0) ? 4 : 0), 0}; __threadfence_block(); }
        const uint32_t dst = sbase + slot * SLOTB;
        const uint32_t fb = fullb + slot * 8;
#if TMA
        if (lane == 0) expect_tx(fb, WB);
        __syncwarp();
        if (lane < TPR) bulk(dst + lane * HSB, wsrc + ((size_t)lane * NHS + s) * HSB, HSB, fb);
#else
        for (int q = lane; q < WB / 16; q += 32) {
          const int tile = q / (HSB / 16), o = q % (HSB / 16);
          cp16(dst + tile * HSB + o * 16, wsrc + ((size_t)tile * NHS + s) * HSB + o * 16);
        }
#endif
        for (int rw = 0; rw < ntok; rw++) {
          const int row = __shfl_sync(0xffffffffu, myrow, rw);
          cp16(dst + WB + rw * XROW + lane * 16, xsrc + (size_t)row * (HD * 2) + s * 512 + lane * 16);
        }
        cpa_arrive(fb);
      }
      u = __shfl_sync(0xffffffffu, nx, 0);
    }
    const int slot = seq % NSLOT;
    if (seq >= NSLOT) mbwait(emptyb + slot * 8, ((seq / NSLOT) - 1) & 1);
    if (lane == 0) sm->hdr[slot].g = -1;
#if TMA
    if (lane == 0) mbarrive(fullb + slot * 8);
#endif
    cpa_arrive(fullb + slot * 8);
  } else {  // consumers
    float acc[RPW][4][4];
    for (int q = 0;; q++) {
      const int slot = q % NSLOT;
      mbwait(fullb + slot * 8, (q / NSLOT) & 1);
      const Hdr h = sm->hdr[slot];
      if (h.g < 0) break;
      if (h.flags & 1) {
#pragma unroll
        for (int r = 0; r < RPW; r++)
#pragma unroll
          for (int n = 0; n < 4; n++) acc[r][n][0] = acc[r][n][1] = acc[r][n][2] = acc[r][n][3] = 0.f;
      }
      const uint8_t* sl = smem + slot * SLOTB;
      const uint8_t* wsm = sl + wid * RPW * HSB;
      const uint8_t* xs = sl + WB;
      const int nt = (h.ntok + 7) >> 3;
      if (nt == 1) stage<1>(acc, wsm, xs, lane);
      else if (nt == 2) stage<2>(acc, wsm, xs, lane);
      else if (nt == 3) stage<3>(acc, wsm, xs, lane);
      else stage<4>(acc, wsm, xs, lane);
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if (lane == 0) mbarrive(emptyb + slot * 8);
      if (h.flags & 2) {
        if (nt == 1) epilogue<1>(p, sm, list, acc, h, wid, lane);
        else if (nt == 2) epilogue<2>(p, sm, list, acc, h, wid, lane);
        else if (nt == 3) epilogue<3>(p, sm, list, acc, h, wid, lane);
        else epilogue<4>(p, sm, list, acc, h, wid, lane);
      }
    }
  }
  __syncthreads();
  if (tid < NSLOT) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(fullb + tid * 8) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(emptyb + tid * 8) : "memory");
  }
}

static size_t smem_bytes(int M) {
  return (size_t)NSLOT * SLOTB + NSLOT * 16 + sizeof(Sm) + (size_t)M * 8 * 2;
}

void setup() {
  int dev, mx;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  TORCH_CHECK(smem_bytes(512) <= mx, "G42 shared-memory capacity");
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  // G48 reports its own compiled resources during preparation only.
  cudaFuncAttributes a, b;
  int oa, ob;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, moe_kernel<0>));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&b, moe_kernel<1>));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oa, moe_kernel<0>, NTH, smem_bytes(512)));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ob, moe_kernel<1>, NTH, smem_bytes(512)));
  printf("G48 phase0 regs=%d local=%zu blocks=%d phase1 regs=%d local=%zu blocks=%d shared512=%zu\n",
         a.numRegs, a.localSizeBytes, oa, b.numRegs, b.localSizeBytes, ob, smem_bytes(512));
}

void run(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor g1, torch::Tensor g2, torch::Tensor inter, torch::Tensor y,
    torch::Tensor queues, int64_t lo, int64_t grid) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= 512, "G42 route capacity");
  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),
      (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(),
      (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), queues.data_ptr<int>(), M, (int)lo};
  auto stream = at::cuda::getCurrentCUDAStream();
  moe_kernel<0><<<grid, NTH, smem_bytes(M), stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  p.ctr += 64;
  moe_kernel<1><<<grid, NTH, smem_bytes(M), stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""

from torch.utils.cpp_extension import load_inline as _g42_load_inline
_G42_ROT = ((0, 0), (3, 1), (6, 6), (-5, 5))
def _g42_place(word, code, pair, hi):
    de, ds = _G42_ROT[pair]
    for bit, tgt, d in ((0, 6, de), (1, 7, de), (2, 8, de), (3, 15, ds)):
        word |= ((code >> bit) & 1) << ((tgt + 16 * hi - d) % 32)
    return word

def _g42_repack(w, sf, perm):
    """w uint8 [R, K/2], sf e4m3 [R, K/16] -> uint8 [R/16, K/256, 2304]: per 16-row tile and 256-K half stage, 4 x 512 B of
    mma A fragments (lane-major uint4) then 32 lanes x 8 B of block scales."""
    R, K = w.shape[0], w.shape[1] * 2
    MT, NS = R // 16, K // 512
    codes = torch.stack((w & 15, w >> 4), -1).view(R, K)[perm].to(torch.int64)
    s8 = sf.view(torch.uint8)[perm].to(torch.int64)
    # Positive normal E4M3 scales checked once in prepare; original code/scale bits retained.
    C = codes.view(MT, 16, NS, 8, 4, 4, 4)
    a, b = C[:, :8], C[:, 8:]
    word = torch.zeros(a.shape[:-1], dtype=torch.int64, device=w.device)
    for pair, (src, e0) in enumerate(((a, 0), (b, 0), (a, 2), (b, 2))):
        word = _g42_place(word, src[..., e0], pair, 0)
        word = _g42_place(word, src[..., e0 + 1], pair, 1)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    word = word.permute(0, 2, 3, 1, 4, 5).contiguous().view(torch.uint8).view(MT, NS, 2, 4, 512)
    S = s8.to(torch.uint8).view(MT, 16, NS, 8, 4)
    sc = torch.stack((S[:, :8], S[:, 8:]), -1).permute(0, 2, 1, 4, 3, 5).contiguous().view(MT, NS, 32, 2, 8)
    sc = sc.permute(0, 1, 3, 2, 4).contiguous()
    return torch.cat((word.view(MT, NS, 2, 2048), sc.view(MT, NS, 2, 256)), -1).contiguous().view(MT, NS * 2, 2304)

_g42_parent_prepare = prepare
_g42_parent_kernel = kernel_fn

def prepare(weights):
    state = _g42_parent_prepare(weights)
    state["g42_plan"] = None
    device = weights["w13"].device
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (9, 0):
        return state
    e, r1, kh = weights["w13"].shape
    if r1 != 8192 or kh != 2048 or tuple(weights["w2"].shape) != (e, 4096, 2048):
        return state
    # Only weight-dependent preparation; unsupported encodings retain exact G39.
    for key in ("w13_sf", "w2_sf"):
        sf = weights[key].view(torch.uint8)
        if not bool(((sf >= 8) & (sf <= 126)).all()):
            return state
    g1 = weights["w13_gs"].float() * 256.0
    g2 = weights["w2_gs"].float() * 256.0
    if not bool(torch.isfinite(g1).all() & torch.isfinite(g2).all()):
        return state
    perm1 = torch.stack((torch.arange(4096, device=device).view(-1, 8),
                        4096 + torch.arange(4096, device=device).view(-1, 8)), 1).reshape(-1)
    perm2 = torch.arange(4096, device=device)
    w1 = torch.empty((e, 512, 16, 2304), dtype=torch.uint8, device=device)
    w2 = torch.empty((e, 256, 16, 2304), dtype=torch.uint8, device=device)
    for expert in range(e):
        w1[expert] = _g42_repack(weights["w13"][expert], weights["w13_sf"][expert], perm1)
        w2[expert] = _g42_repack(weights["w2"][expert], weights["w2_sf"][expert], perm2)
    with torch.cuda.device(device):
        module = _g42_load_inline(
            "okc_g48_expert_two_cta_ring", cpp_sources=["void setup();", "void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);"],
            cuda_sources=_G42_CUDA, functions=["setup", "run"],
            extra_cuda_cflags=["-O3", "-lineinfo", "-DRPW=2", "-DNCW=4", "-DNSLOT=3", "-DCPB=2", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
        module.setup()
    state["g42_plan"] = (module, w1, w2, g1.contiguous(), g2.contiguous(), props.multi_processor_count, e)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    plan = state.get("g42_plan")
    if not (plan is not None and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
            and x.dim() == 2 and 65 <= x.shape[0] <= 512 and x.shape[1] == 4096
            and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096
            and cfg["local_count"] == 32 and cfg["top_k"] == 8
            and 0 <= cfg["local_start"] <= plan[6] - 32):
        return _g42_parent_kernel(data, state)
    module, w1, w2, g1, g2, grid, _ = plan
    m = x.shape[0]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    inter = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    y = torch.empty_like(inter)
    # A fresh device initialization is part of every timed call and every graph replay.
    queues = torch.zeros((128,), dtype=torch.int32, device=x.device)
    module.run(x, ids, w1, w2, g1, g2, inter, y, queues, cfg["local_start"], 2 * grid)
    bank = state["banks"][(cfg["local_start"], cfg["local_count"])]
    local_ids = bank["expert_map"][ids].contiguous()
    return fused_post_expert_norm_weighted_sum(
        y.view(m, 8, 4096), tw, norm_weight=state["norm_w"], eps=POST_NORM_EPS,
        weight_first=True, slot_expert_ids=local_ids)


# G45: per-warp ring adapted from the same Apache-2.0 Lee Penkman v30
# source pinned/attributed above. Changes: separate ordered phases; fresh queues;
# no split-K/global completion/norm statistics; explicit BF16 boundaries;
# generic-to-async proxy fence on reused stages; final barrier invalidation.

_G45_CUDA = r"""

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>
#include <c10/cuda/CUDAException.h>

#define HD 4096
#define NLOC 32
#define STG 4608
#define SPT 8
#define T1E 512
#define T2E 256
#ifndef NTM
#define NTM 2
#endif
#ifndef SCR
#define SCR 1024
#endif
#define KSM 4
#ifndef KSF
#define KSF 0
#endif
#ifndef EARLYREL
#define EARLYREL 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TMA 1
#else
#define TMA 0
#endif

struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const __nv_bfloat16* x; const int* ids;
  __nv_bfloat16* inter; __nv_bfloat16* y; int* ctr;
  int M, lo;
};

__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }
__device__ __forceinline__ void cpc() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cpw() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }
#if TMA
__device__ __forceinline__ void mb_init(uint32_t b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(b)); }
__device__ __forceinline__ void tma_ld(uint32_t dst, const void* src, uint32_t bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "n"(STG) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "n"(STG), "r"(bar) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
#endif

#ifndef HEAVY1
#define HEAVY1 1
#endif
struct Sm { int cnt[NLOC], off[NLOC], fill[NLOC], act[NLOC], na, ks, maxc; int ids[16][4]; };

template <int S>
struct Ctx {
  const P* p; Sm* sm; const uint16_t* list; uint32_t ring, bars; int lane, N1, N, gi, gj, ks;
  int q; unsigned long long wcyc;
  int pi, pp, ps;  // producer: group tile index, pass, stage
  __device__ __forceinline__ int tid_of(int i) const { return ((volatile int*)sm->ids[gi])[i & 3]; }
  __device__ __forceinline__ void item(int u, int& g2, int& e, int& mt) const {
    if (u < N1) { g2 = 0; e = sm->act[u >> 9]; mt = u & 511; }
    else { int v = u - N1; g2 = 1; e = sm->act[v >> 8]; mt = v & 255; }
  }
  __device__ __forceinline__ void issue(int slot) {
    const int u = tid_of(pi);
    if (u < N) {
      int g2, e, mt; item(u, g2, e, mt);
      const int span = SPT / ks, s = gj * span + ps;
      const uint8_t* src = g2 ? p->w2 + ((size_t)((p->lo + e) * T2E + mt) * SPT + s) * STG
                              : p->w1 + ((size_t)((p->lo + e) * T1E + mt) * SPT + s) * STG;
#if TMA
      if (lane == 0) tma_ld(ring + slot * STG, src, bars + slot * 8);
#else
      uint32_t d = ring + slot * STG + lane * 16; src += lane * 16;
#pragma unroll
      for (int k = 0; k < 9; k++) cp16(d + k * 512, src + k * 512);
#endif
      if (++ps == span) { ps = 0; if (++pp == (sm->cnt[e] + 8 * NTM - 1) / (8 * NTM)) { pp = 0; pi++; } }
    }
#if !TMA
    cpc();
#endif
  }
  __device__ __forceinline__ uint32_t acquire() {  // wait for stage q, refill the slot freed last iteration
    const int slot = q % S;
#if TMA
    mb_wait(bars + slot * 8, (q / S) & 1);
    __syncwarp();
#else
    cpw<S - 2>();
#endif
#if !EARLYREL
    issue((q + S - 1) % S);
#endif
    q++;
    return ring + slot * STG + lane * 16;
  }
  __device__ __forceinline__ void release() {  // stage q - 1 consumed: refill its slot now, before any epilogue
#if EARLYREL
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    issue((q - 1) % S);
#endif
  }
};

template <int NT, int G2, int S>
__device__ __forceinline__ bool run(Ctx<S>& C, int e, int mt, int pass, int ti, int s0, int s1) {
  const P& p = *C.p;
  const int lane = C.lane, g = lane >> 2, t = lane & 3;
  const int cnt = C.sm->cnt[e], off = C.sm->off[e];
  constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
#ifndef BD1
#define BD1 7
#endif
  constexpr int D = 1;  // B prefetch distance in chunks; (D + 1) divides 8 so slots stay static
  const uint4* rp[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) {
    int i = pass * 8 * NTM + n * 8 + g; int r = C.list[off + (i < cnt ? i : 0)];
    rp[n] = (const uint4*)((G2 ? p.inter + (size_t)r * HD : p.x + (size_t)(r >> 3) * HD) + t * 16);
  }
  uint4 B[D + 1][NT][2];
  auto ldb = [&](uint4 (&b)[NT][2], int s, int c) {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      const uint4* q = rp[n] + s * 64 + c * 8;
      if (G2) { b[n][0] = __ldca(q); b[n][1] = __ldca(q + 1); } else { b[n][0] = __ldg(q); b[n][1] = __ldg(q + 1); }
    }
  };
  float acc[NT][CH][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;
#pragma unroll
  for (int c = 0; c < D; c++) ldb(B[c], s0, c);
  for (int s = s0; s < s1; s++) {
    const uint32_t slot = C.acquire();
    const uint2 sh0 = lds64(slot - lane * 8 + 2048), sh1 = lds64(slot - lane * 8 + 4352);  // slot = stage + lane * 16
    const uint4 sc = make_uint4(sh0.x, sh0.y, sh1.x, sh1.y);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      const uint4 w = lds(slot + c * 512 + (c >= 4 ? 256 : 0));
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w));
      const uint32_t sA = sc2(sw, (c & 1) ? 0x4242 : 0x4040), sB = sc2(sw, (c & 1) ? 0x4343 : 0x4141);
      if (c + D < 8) ldb(B[(c + D) % (D + 1)], s, c + D);
      else if (s + 1 < s1) ldb(B[(c + D) % (D + 1)], s + 1, c + D - 8);
      const uint4 (&bc)[NT][2] = B[c % (D + 1)];
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t q = ww[j];
        const uint32_t a0 = bmul(q & 0x81C081C0u, sA);
        const uint32_t a1 = bmul(((q << 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sB);
        const uint32_t a2 = bmul((q << 6) & 0x81C081C0u, sA);
        const uint32_t a3 = bmul(((q >> 5) & 0x01C001C0u) | ((q << 5) & 0x80008000u), sB);
#pragma unroll
        for (int n = 0; n < NT; n++) {
          const uint32_t* bb = (const uint32_t*)&bc[n][j >> 1];
          mma(acc[n][j % CH], a0, a1, a2, a3, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);
        }
      }
    }
    C.release();
  }
  extern __shared__ __align__(16) uint8_t smem[];
  float f[NT][4];
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int i = 0; i < 4; i++) { float v = 0.f;
#pragma unroll
      for (int h = 0; h < CH; h++) v += acc[n][h][i];
      f[n][i] = v; }
  __nv_bfloat16* scr = (__nv_bfloat16*)(smem + (size_t)WPC * S * STG + (threadIdx.x >> 5) * SCR);
  const float gs = G2 ? p.g2[p.lo + e] : p.g1[p.lo + e];
  if (!G2) {
#pragma unroll
    for (int n = 0; n < NT; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float gate = __bfloat162float(__float2bfloat16(f[n][h] * gs));
        const float up = __bfloat162float(__float2bfloat16(f[n][2 + h] * gs));
        scr[(n * 8 + 2 * t + h) * 8 + g] = __float2bfloat16(gate / (1.f + __expf(-gate)) * up);
      }
    __syncwarp();
    for (int i = lane; i < NT * 8; i += 32) {
      const int ii = pass * 8 * NTM + i;
      if (ii < cnt) { const int r = C.list[off + ii]; *(uint4*)(p.inter + (size_t)r * HD + mt * 8) = *(uint4*)(scr + i * 8); }
    }
  } else {
#pragma unroll
    for (int n = 0; n < NT; n++) {
      scr[(n * 8 + 2 * t) * 16 + g] = __float2bfloat16(f[n][0] * gs);
      scr[(n * 8 + 2 * t + 1) * 16 + g] = __float2bfloat16(f[n][1] * gs);
      scr[(n * 8 + 2 * t) * 16 + g + 8] = __float2bfloat16(f[n][2] * gs);
      scr[(n * 8 + 2 * t + 1) * 16 + g + 8] = __float2bfloat16(f[n][3] * gs);
    }
    __syncwarp();
    for (int i = lane; i < NT * 16; i += 32) {
      const int ii = pass * 8 * NTM + (i >> 1);
      if (ii < cnt) { const int r = C.list[off + ii]; *(uint4*)(p.y + (size_t)r * HD + mt * 16 + (i & 1) * 8) = *(uint4*)(scr + i * 8); }
    }
  }
  __syncwarp();
  return true;
}

template <int G2, int S>
__device__ __forceinline__ bool dispatch(Ctx<S>& C, int nt, int e, int mt, int pass, int ti, int s0, int s1) {
  if (nt <= 1) return run<1, G2, S>(C, e, mt, pass, ti, s0, s1);
  // NTM=2 bounds every pass to16 routes; larger groups get additional passes.
  return run<2, G2, S>(C, e, mt, pass, ti, s0, s1);
}


template <int PHASE>
__global__ void __launch_bounds__(WPC * 32, 1) moe_kernel(P p) {
  constexpr int S = NSTG;
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = p.M * 8;
  Sm* sm = (Sm*)(smem + WPC * S * STG + WPC * SCR + WPC * S * 8);
  uint16_t* list = (uint16_t*)(sm + 1);
  uint8_t* lid = (uint8_t*)(list + R);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
#if TMA
  if (lane < S) mb_init(sbase + WPC * S * STG + WPC * SCR + (wid * S + lane) * 8);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
  if (tid < NLOC) sm->cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += blockDim.x) {
    unsigned e = p.ids[i] - p.lo;
    lid[i] = e < NLOC ? e : 0xff;
    if (e < NLOC) atomicAdd(&sm->cnt[e], 1);
  }
  __syncthreads();
  if (wid == 0) {
    int c = sm->cnt[lane], v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    sm->off[lane] = v - c; sm->fill[lane] = v - c;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int other = __shfl_sync(0xffffffffu, c, j); rank += (other > c) || (other == c && j < lane); }
    if (c > 0) sm->act[rank] = lane;
    const unsigned mask = __ballot_sync(0xffffffffu, c > 0);
    if (lane == 0) sm->na = __popc(mask);
  }
  __syncthreads();
  for (int i = tid; i < R; i += blockDim.x) {
    const unsigned e = lid[i];
    if (e < NLOC) list[atomicAdd(&sm->fill[e], 1)] = i;
  }
  Ctx<S> C;
  C.p = &p; C.sm = sm; C.list = list; C.lane = lane;
  C.ks = 1; C.gi = wid; C.gj = 0;
  C.N1 = PHASE == 0 ? sm->na * T1E : 0;
  C.N = sm->na * (PHASE == 0 ? T1E : T2E);
  C.ring = sbase + wid * S * STG;
  C.bars = sbase + WPC * S * STG + WPC * SCR + wid * S * 8;
  C.q = 0; C.wcyc = 0; C.pi = 0; C.pp = 0; C.ps = 0;
  if (lane == 0) {
    sm->ids[wid][0] = atomicAdd(p.ctr, 1);
    sm->ids[wid][1] = atomicAdd(p.ctr, 1);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < S; i++) C.issue(i);
  for (int i = 0;; i++) {
    const int u = C.tid_of(i);
    if (u >= C.N) break;
    int next = 0;
    if (lane == 0) next = atomicAdd(p.ctr, 1);
    int g2, e, mt; C.item(u, g2, e, mt);
    if (lane == 0) sm->ids[wid][(i + 2) & 3] = next;
    __syncwarp();
    const int cnt = sm->cnt[e], np = (cnt + 8 * NTM - 1) / (8 * NTM);
    for (int pass = 0; pass < np; pass++) {
      const int nt = min(NTM, (cnt - pass * 8 * NTM + 7) >> 3);
      dispatch<PHASE, S>(C, nt, e, mt, pass, i, 0, SPT);
    }
  }
  __syncthreads();
  if (lane < S) {
    const uint32_t bar = C.bars + lane * 8;
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
  }
}

static size_t smem_bytes(int M) {
  return (size_t)WPC * NSTG * STG + WPC * SCR + WPC * NSTG * 8 + sizeof(Sm) + (size_t)M * 8 * 3;
}

void setup() {
  int dev, mx;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  TORCH_CHECK(smem_bytes(64) <= mx, "G45 shared-memory capacity");
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  cudaFuncAttributes a, b;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, moe_kernel<0>));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&b, moe_kernel<1>));
  printf("G45 resources phase0 regs=%d local=%zu phase1 regs=%d local=%zu shared64=%zu\n", a.numRegs, a.localSizeBytes, b.numRegs, b.localSizeBytes, smem_bytes(64));
}

void run(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor g1, torch::Tensor g2, torch::Tensor inter, torch::Tensor y,
    torch::Tensor queues, int64_t lo, int64_t grid) {
  const int M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= 64, "G45 route capacity");
  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),
      (const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(),
      (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), queues.data_ptr<int>(), M, (int)lo};
  auto stream = at::cuda::getCurrentCUDAStream();
  moe_kernel<0><<<grid, WPC * 32, smem_bytes(M), stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  p.ctr += 64;
  moe_kernel<1><<<grid, WPC * 32, smem_bytes(M), stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""


_g45_parent_prepare = prepare
_g45_parent_kernel = kernel_fn


def prepare(weights):
    state = _g45_parent_prepare(weights)
    state["g44_module"] = None
    if state.get("g42_plan") is None:
        return state
    with torch.cuda.device(weights["w13"].device):
        module = _g42_load_inline(
            "okc_g46_expert_ntm2_ring", cpp_sources=["void setup();", "void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);"],
            cuda_sources=_G45_CUDA, functions=["setup", "run"],
            extra_cuda_cflags=["-O3", "-lineinfo", "-DWPC=16", "-DNSTG=2", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
        module.setup()
    state["g44_module"] = module
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    plan, module = state.get("g42_plan"), state.get("g44_module")
    if not (plan is not None and module is not None and x.is_cuda and x.is_contiguous()
            and x.dtype == torch.bfloat16 and x.dim() == 2 and 9 <= x.shape[0] <= 64
            and x.shape[1] == 4096 and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096
            and cfg["local_count"] == 32 and cfg["top_k"] == 8
            and 0 <= cfg["local_start"] <= plan[6] - 32):
        return _g45_parent_kernel(data, state)
    _, w1, w2, g1, g2, grid, _ = plan
    m = x.shape[0]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    inter = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    y = torch.empty_like(inter)
    queues = torch.zeros((128,), dtype=torch.int32, device=x.device)
    module.run(x, ids, w1, w2, g1, g2, inter, y, queues, cfg["local_start"], grid)
    # Remote route outputs are uninitialized; finalizers test global IDs first.
    out = torch.empty((m, 4096), device=x.device, dtype=x.dtype)
    if m < 32:
        _g62_post_expert_norm_weighted_sum_kernel[(m,)](
            y, state["norm_w"], tw, out, ids,
            TOPK=8, H=4096, LOCAL_START=cfg["local_start"], eps=POST_NORM_EPS,
            APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
            BLOCK_H=4096, num_warps=8, num_stages=2, enable_fp_fusion=False,
        )
    else:
        _g61_post_expert_norm_weighted_sum_kernel[(m,)](
            y, state["norm_w"], tw, out, ids,
            TOPK=8, H=4096, LOCAL_START=cfg["local_start"], eps=POST_NORM_EPS,
            APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
            BLOCK_H=4096, num_warps=8, num_stages=2,
        )
    return out

# G49: compose exact G47 medium-token and G48 large-token expert paths.

# G52 four-chunk WGMMA expert pipeline adapted from Lee Penkman, Copyright 2026,
# Apache-2.0 (license reproduced above). Pinned source:
# https://github.com/lee101/openkernels/blob/601c65413496cf63f942b4f15ca087839ef2f5cc/muse_moe_w4a16/submission_v43.py
# Changes: restore BF16 gate/up and second-GEMM boundaries; use the existing
# checked finalizer; fresh counters/scratch; setup/occupancy checks; shared proxy
# fence; local-bank views; G49 fallback outside large-token Hopper eligibility.
_G52_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdio>
#include <cuda_bf16.h>
#include <stdint.h>

// v43 "wx": one ring of 4-chunk group slots; NCW consumer warps (8 or 16), RPW m64 blocks per warpgroup: one pass per (expert, 128-row block) over ALL the expert's tokens (N <= 256): every weight is dequantized
// once per expert. Slots are 64-K chunks: [activation tile N x 128 B, SW128-swizzled, from a per-call gathered buffer]
// [8 tiles x 576 B of weights (512 B mma A-fragment words + 64 B block scales)], both by TMA. Two consumer warpgroups
// (m64 each) run wgmma RS: A = dequantized fragment in registers, B = the activation tile; per k16 step
// wait<3> / dequant / fence / wgmma / commit (CUTLASS mixed-input RS order: four A register sets in rotation).
#define HD 4096
#define NLOC 32
#define TPU 8
#define REC 576
#define WREC (TPU * REC)
#define NCH 64
#ifndef NCW
#define NCW 8
#endif
#ifndef RPW
#define RPW 1  // m64 blocks per consumer warpgroup: unit = 128 * RPW rows sharing each activation tile
#endif
#ifndef TPX
#define TPX ((RPW == 1 && NCW == 8) ? 128 : 64)  // tokens per pass (accumulators RPW * TPX / 2 per thread)
#endif
#define XB (TPX * 128)
#define WCH 4                      // 64-K chunks per slot
#define UBL ((NCW / 8) * RPW)      // 128-row blocks per unit
#define WSB (WCH * WREC * UBL)
#define ASB (WCH * XB)
#define GSB (((ASB + WSB) + 1023) & ~1023)
#ifndef NSL
#define NSL (GSB <= 73728 ? 3 : 2)
#endif
#define RING (NSL * GSB)
#define NRB1 (64 / UBL)
#define NRB2 (32 / UBL)
#define NTH ((NCW + 1) * 32)
#define C_W2 32
#define C_Q 33
#define C_DONE 34
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define TMA 1
#else
#define TMA 0
#endif

struct P {
  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;
  const uint8_t* xg; uint8_t* ig; const int* ids; const float* tw; const float* nw;
  __nv_bfloat16* y; float* ss; __nv_bfloat16* out; int* ctr;
  int M, lo; unsigned long long* prof;
};
struct Hdr { int g, e, rb, ps, c, ntok, flags, pad; };
struct Sm {
  Hdr hdr[NSL];
  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], base[NLOC], npad[NLOC];
  long long xoff[NLOC];
  int segst[2 * NLOC + 1], segk[2 * NLOC];
  int nseg, na, ntot, nw2;
  int wc[NTH / 32][NLOC];
};

// Fresh per-call metadata, generated once on the same CUDA stream. No weights
// or input-dependent values survive a graph replay.
struct RouteMeta {
  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], npad[NLOC];
  long long xoff[NLOC];
  int segst[2 * NLOC + 1], segk[2 * NLOC];
  int nseg, na, ntot, nw2;
};
static_assert(sizeof(RouteMeta) <= 8192, "G59 metadata header allocation");

#ifdef PROF
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define PSET(k, v) do { if (lane == 0 && p.prof) p.prof[(blockIdx.x * (NTH / 32) + wid) * 16 + (k)] = (v); } while (0)
#else
#define PSET(k, v)
#endif

__device__ __forceinline__ int kperm(int col) {  // wgmma K order inside each 64-K chunk
  const int a = col & 63;
  return (col & ~63) | (((a >> 2) & 3) << 4) | (((a & 3) >> 1) << 3) | ((a >> 4) << 1) | (a & 1);
}
__device__ __forceinline__ uint32_t xaddr_of(int pcol, int pos, int npad) {  // byte offset in an expert's gathered block
  const int b = (pcol & 63) * 2;
  return ((uint32_t)(pcol >> 6) * npad + pos) * 128u + ((((b >> 4) ^ (pos & 7))) << 4) + (b & 15);
}
__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g) : "memory"); }
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }
__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {
#if TMA
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#else
  asm volatile("{\n.reg .pred p;\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}\n" :: "r"(b), "r"(ph) : "memory");
#endif
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }

#if TMA
__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(n) : "memory"); }
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) {  // K-major SW128: LBO 16, SBO 1024
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd);
template <int N> __device__ __forceinline__ void fence_acc(float* d);
template <> __device__ __forceinline__ void wg_rs<8>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<8>(float* d) {
#pragma unroll
  for (int i = 0; i < 4; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<16>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<16>(float* d) {
#pragma unroll
  for (int i = 0; i < 8; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<32>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<32>(float* d) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<64>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<64>(float* d) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<128>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<128>(float* d) {
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <> __device__ __forceinline__ void wg_rs<256>(float* d, const uint32_t* a, uint64_t db, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
template <> __device__ __forceinline__ void fence_acc<256>(float* d) {
#pragma unroll
  for (int i = 0; i < 128; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}

#else
// sm_80/86 emulation: each warp runs mma.sync for its 16 rows on the same swizzled B tile
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) { return saddr; }
__device__ __forceinline__ void wg_fence() {}
__device__ __forceinline__ void wg_commit() {}
template <int K> __device__ __forceinline__ void wg_wait() {}
template <int N> __device__ __forceinline__ void fence_acc(float* d) {}
template <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t baddr = (uint32_t)db, atom = baddr & ~127u, kc = (baddr & 127u) >> 4;
  if (!sd) {
#pragma unroll
    for (int i = 0; i < N / 2; i++) d[i] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < N / 8; i++) {
    const int row = i * 8 + g;
    const uint32_t rb = atom + row * 128;
    mma(d + i * 4, a[0], a[1], a[2], a[3], lds32(rb + ((kc ^ (row & 7)) << 4) + t * 4), lds32(rb + (((kc + 1) ^ (row & 7)) << 4) + t * 4));
  }
}
#endif

// gather: route i of a local expert e -> row pos(i) of e's block, K in the wgmma order, 16-B chunks swizzled

__device__ __forceinline__ void route_prep(const int* ids, int M, int lo, uint8_t* out) {
  extern __shared__ __align__(16) uint8_t scratch[];
  Sm* sm = (Sm*)scratch;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
  uint8_t* lid = (uint8_t*)(sm + 1);
  uint16_t* posi = (uint16_t*)(lid + R);
  RouteMeta* dst = (RouteMeta*)out;
  uint16_t* list = (uint16_t*)(dst + 1);
  uint16_t* positions = list + R;
  if (tid < NLOC) sm->base[tid] = 0;
  for (int i = tid; i < R; i += NTH) { unsigned e = ids[i] - lo; lid[i] = e < NLOC ? e : 0xff; }
  __syncthreads();
  const unsigned ltm = (1u << lane) - 1;
  for (int c0 = 0; c0 < R; c0 += NTH) {  // stable per-expert lists (route order), identical in every CTA and in xgather
    const int i = c0 + tid;
    const int e = i < R ? lid[i] : 0xff;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    sm->wc[wid][lane] = 0;
    __syncwarp();
    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);
    __syncthreads();
    if (tid < NLOC) { int s = sm->base[tid];
      for (int w = 0; w < NTH / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }
      sm->base[tid] = s; }
    __syncthreads();
    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);
    __syncthreads();
  }
  if (wid == 0) {
    const int c = sm->base[lane];
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TPX - 1) / TPX;
    const int pd = (c + 7) & ~7;
    int vp = pd;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, vp, o); if (lane >= o) vp += n; }
    sm->npad[lane] = pd; sm->xoff[lane] = (long long)(vp - pd) * NCH * 128;
    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }
    if (c > 0) sm->act[rk] = lane;
    const unsigned am = __ballot_sync(0xffffffffu, c > 0);
    int w2 = c > 0 ? NRB2 * ((c + TPX - 1) / TPX) * NCW : 0;
#pragma unroll
    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    __syncwarp();
    if (lane == 0) {
      const int na = __popc(am);
      int ns = 0, uu = 0;
      for (int g = 0; g < 2; g++)  // all W13 units (heaviest expert first), then all W2 units
        for (int a = 0; a < na; a++) { sm->segst[ns] = uu; sm->segk[ns] = g * 64 + a; uu += (g ? NRB2 : NRB1) * sm->np[sm->act[a]]; ns++; }
      sm->segst[ns] = uu; sm->nseg = ns; sm->ntot = uu; sm->na = na; sm->nw2 = w2;
    }
  }
  __syncthreads();
  for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) { list[sm->off[e] + posi[i]] = i; positions[i] = posi[i]; } }
  __syncthreads();
  if (tid < NLOC) {
    dst->cnt[tid] = sm->cnt[tid]; dst->off[tid] = sm->off[tid];
    dst->np[tid] = sm->np[tid]; dst->npad[tid] = sm->npad[tid];
    dst->xoff[tid] = sm->xoff[tid];
    if (tid < sm->na) dst->act[tid] = sm->act[tid];
  }
  if (tid <= sm->nseg) dst->segst[tid] = sm->segst[tid];
  if (tid < sm->nseg) dst->segk[tid] = sm->segk[tid];
  if (tid == 0) { dst->nseg = sm->nseg; dst->na = sm->na; dst->ntot = sm->ntot; dst->nw2 = sm->nw2; }
}

__global__ void __launch_bounds__(NTH, 1) xgather(const __nv_bfloat16* x, const int* ids, int M, int lo, uint8_t* xg, uint8_t* metadata) {
  // CTA zero prepares fresh metadata for the later same-stream expert kernel.
  // Other CTAs use the original independent gather; nobody waits on CTA zero.
  if (blockIdx.x == 0) {
    route_prep(ids, M, lo, metadata);
    __syncthreads();  // CTA zero's own metadata consumers follow its writers
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, R = M * 8;
  const RouteMeta* meta = (const RouteMeta*)metadata;
  const uint16_t* positions = (const uint16_t*)(meta + 1) + R;
  if (wid >= 8) return;
  const int i = blockIdx.x * 8 + wid;
  if (i >= R) return;
  const unsigned e = ids[i] - lo;
  if (e >= NLOC) return;
  const int pos = positions[i];
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + meta->xoff[e];
  const int npad = meta->npad[e];
  for (int q = lane; q < HD / 2; q += 32) {
    const uint32_t v = __ldg(src + q);
    *(uint32_t*)(dst + xaddr_of(kperm(q * 2), pos, npad)) = v;
  }
  } else {
  __shared__ int cnt[NLOC];
  __shared__ long long xo[NLOC];
  __shared__ int npad[NLOC];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;
  if (tid < NLOC) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += NTH) { const unsigned e = ids[i] - lo; if (e < NLOC) atomicAdd(&cnt[e], 1); }
  __syncthreads();
  if (tid == 0) { long long o = 0; for (int e = 0; e < NLOC; e++) { npad[e] = (cnt[e] + 7) & ~7; xo[e] = o; o += (long long)npad[e] * NCH * 128; } }
  __syncthreads();
  if (wid >= 8) return;
  const int i = blockIdx.x * 8 + wid;
  if (i >= R) return;
  const unsigned e = ids[i] - lo;
  if (e >= NLOC) return;
  int pos = 0;
  for (int j0 = 0; j0 < i; j0 += 32) {
    const int j = j0 + lane;
    const bool m = j < i && (unsigned)(ids[j] - lo) == e;
    pos += __popc(__ballot_sync(0xffffffffu, m));
  }
  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);
  uint8_t* dst = xg + xo[e];
  for (int q = lane; q < HD / 2; q += 32) {
    const uint32_t v = __ldg(src + q);
    *(uint32_t*)(dst + xaddr_of(kperm(q * 2), pos, npad[e])) = v;
  }
  }
}

template <int N>
__device__ __forceinline__ void epilogue(const P& p, const Sm* sm, const uint16_t* list, float* acc, const Hdr& h, int mt, int lane) {
  const int g = lane >> 2, t = lane & 3, e = h.e, ntok = h.ntok;
  const uint16_t* lst = list + sm->off[e] + h.ps * TPX;
  if (!h.g) {
    const float gs = p.g1[p.lo + e];
    uint8_t* ib = p.ig + sm->xoff[e];
    const int pc = kperm(mt * 8 + g), npad = sm->npad[e];
#pragma unroll
    for (int i = 0; i < N / 8; i++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int tok = i * 8 + 2 * t + hh;
        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + hh] * gs));
        const float up = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + 2 + hh] * gs));
        if (tok < ntok) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
      }
  } else {
    // Store the BF16 second-GEMM output. The existing checked finalizer owns
    // effective norm-weight rounding, FP32 RMSNorm and the weighted route sum.
    const float gs = p.g2[p.lo + e];
#pragma unroll
    for (int i = 0; i < N / 8; i++) {
      const int t0 = i * 8 + 2 * t;
      if (t0 < ntok) {
        __nv_bfloat16* yr = p.y + (size_t)lst[t0] * HD + mt * 16 + g;
        yr[0] = __float2bfloat16_rn(acc[i * 4] * gs);
        yr[8] = __float2bfloat16_rn(acc[i * 4 + 2] * gs);
      }
      if (t0 + 1 < ntok) {
        __nv_bfloat16* yr = p.y + (size_t)lst[t0 + 1] * HD + mt * 16 + g;
        yr[0] = __float2bfloat16_rn(acc[i * 4 + 1] * gs);
        yr[8] = __float2bfloat16_rn(acc[i * 4 + 3] * gs);
      }
    }
  }
}

// G56: each slot has four K64 chunks, each with two paired K16 groups.
// Two groups rotate over the same four A register/descriptor sets.
// The previous slot releases after its last pair retires in chunk0/pair1.
// FG: the unit's first slot (scale-d 0 on its first step, nothing to release).
template <int N, bool FG>
__device__ __forceinline__ void group(float (&acc)[RPW][N / 2], uint32_t (&A)[RPW][4][4], uint64_t (&db)[4], int& qs, int& ps_,
                                      uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane) {
  const int s = qs % NSL;
  mbwait(full + s * 8, (qs / NSL) & 1);
  qs++;
  const uint32_t sb = sbase + s * GSB;
#pragma unroll
  for (int cc = 0; cc < WCH; cc++) {
    const uint32_t xa = sb + cc * XB;
    uint32_t ww[RPW][4], sA[RPW], sB[RPW];
#pragma unroll
    for (int r = 0; r < RPW; r++) {
      const uint32_t wb = sb + ASB + (((wid >> 3) * RPW + r) * WCH + cc) * WREC + (wid & 7) * REC;
      const uint4 w = lds128(wb + lane * 16);
      const uint32_t s16 = lds16(wb + 512 + lane * 2);
      sA[r] = sc2(s16, 0x4040); sB[r] = sc2(s16, 0x4141);
      ww[r][0] = w.x; ww[r][1] = w.y; ww[r][2] = w.z; ww[r][3] = w.w;
    }
// Pair two K16 operations per group: the two pending groups still cover
// four A register sets. wait<1> retires the older pair before either set is
// overwritten. Both pairs from the previous slot have retired at pair1/cc0.
// PTX wgmma.fence/commit_group/wait_group:
// https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html
#pragma unroll
    for (int pair = 0; pair < 2; pair++) {
      wg_wait<1>();
      if (!FG && cc == 0 && pair == 1) mbarrive(empty + ps_ * 8);
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
        for (int r = 0; r < RPW; r++) {
          const uint32_t qq = ww[r][j];
#if defined(NOCOMP)
          A[r][j][0] = qq ^ sA[r]; A[r][j][1] = qq ^ sB[r]; A[r][j][2] = qq + sA[r]; A[r][j][3] = qq + sB[r];
#else
          A[r][j][0] = bmul(qq & 0x81C081C0u, sA[r]);
          A[r][j][1] = bmul(((qq << 3) & 0x01C001C0u) | ((qq << 1) & 0x80008000u), sB[r]);
          A[r][j][2] = bmul((qq << 6) & 0x81C081C0u, sA[r]);
          A[r][j][3] = bmul(((qq >> 5) & 0x01C001C0u) | ((qq << 5) & 0x80008000u), sB[r]);
#endif
        }
        db[j] = gdesc(xa + j * 32);
      }
#if defined(NOMMA) || defined(NOCOMP)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
        for (int r = 0; r < RPW; r++) acc[r][j] += __uint_as_float((A[r][j][0] ^ A[r][j][1] ^ A[r][j][2] ^ A[r][j][3] ^ (uint32_t)db[j]) & 0x3fffffffu);
      }
#else
#pragma unroll
      for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);
      wg_fence();
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int j = pair * 2 + u;
#pragma unroll
        for (int r = 0; r < RPW; r++) wg_rs<N>(acc[r], A[r][j], db[j], (FG && cc == 0 && j == 0) ? 0 : 1);
      }
      wg_commit();
#endif
    }
  }
  ps_ = s;
}

template <int N>
__device__ __forceinline__ void unit(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,
                                     int& qs, int wid, int lane, const Hdr& h0) {
  float acc[RPW][N / 2];
  uint32_t A[RPW][4][4];
  uint64_t db[4] = {0, 0, 0, 0};
  int ps_ = 0;
#if defined(NOMMA) || defined(NOCOMP)
#pragma unroll
  for (int r = 0; r < RPW; r++)
#pragma unroll
    for (int i = 0; i < N / 2; i++) acc[r][i] = 0.f;
#endif
  group<N, true>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane);
#pragma unroll 1
  for (int c4 = 1; c4 < NCH / WCH; c4++) group<N, false>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane);
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);
  mbarrive(empty + ps_ * 8);
#ifndef NOCOMP
#pragma unroll
  for (int r = 0; r < RPW; r++) epilogue<N>(p, sm, list, acc[r], h0, ((h0.rb * UBL) + (wid >> 3) * RPW + r) * TPU + (wid & 7), lane);
#else
  if (acc[0][0] == 1234.5f) p.y[0] = __float2bfloat16(acc[0][1]);
#endif
  __syncwarp();
#if TMA
  if (!h0.g) asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the W2 producer reads inter with TMA
#endif
  __syncwarp();
  if (lane == 0) red_rel(p.ctr + (h0.g ? C_W2 : h0.e), 1);
}

__device__ __forceinline__ void decode(const Sm* sm, int u, int& g, int& e, int& rb, int& ps) {
  int k = 0;
  while (sm->segst[k + 1] <= u) k++;
  const int code = sm->segk[k];
  g = code >> 6; e = sm->act[code & 63];
  const int np = sm->np[e];
  const int v = u - sm->segst[k];
  ps = v % np; rb = v / np;
}

__global__ void __launch_bounds__(NTH, 1) moe_x(P p, const uint8_t* metadata) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = p.M * 8;
  Sm* sm = (Sm*)(smem + RING + 2 * NSL * 8);
  uint16_t* list = (uint16_t*)(sm + 1);
  uint8_t* lid = smem;
  uint16_t* posi = (uint16_t*)(smem + 4096);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t full = sbase + RING, empty = full + NSL * 8;
#ifdef PROF
  PSET(0, gtime()); PSET(8, clock64());
#endif
  if (tid < NSL) { mbinit(full + tid * 8, TMA ? 1 : 32); mbinit(empty + tid * 8, NCW * 32); }
#if TMA
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
  int u = 0, nx = 0;
  if (tid == NCW * 32) u = atomicAdd(p.ctr + C_Q, 1);
  const RouteMeta* meta = (const RouteMeta*)metadata;
  if (tid < NLOC) {
    sm->cnt[tid] = meta->cnt[tid]; sm->off[tid] = meta->off[tid];
    sm->np[tid] = meta->np[tid]; sm->npad[tid] = meta->npad[tid];
    sm->xoff[tid] = meta->xoff[tid];
    if (tid < meta->na) sm->act[tid] = meta->act[tid];
  }
  if (tid <= meta->nseg) sm->segst[tid] = meta->segst[tid];
  if (tid < meta->nseg) sm->segk[tid] = meta->segk[tid];
  if (tid == 0) { sm->nseg = meta->nseg; sm->na = meta->na; sm->ntot = meta->ntot; sm->nw2 = meta->nw2; }
  const uint16_t* source_list = (const uint16_t*)(meta + 1);
  const int total = meta->off[NLOC - 1] + meta->cnt[NLOC - 1];
  for (int i = tid; i < total; i += NTH) list[i] = source_list[i];
  __syncthreads();
#ifdef PROF
  PSET(1, gtime());
#endif
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  const int ntot = sm->ntot;
  if (wid == NCW) {  // producer warp
    u = __shfl_sync(0xffffffffu, u, 0);
    unsigned depok = 0;
    int sq = 0;
    for (; u < ntot;) {
      int g, e, rb, ps; decode(sm, u, g, e, rb, ps);
      const int ntok = min(TPX, sm->cnt[e] - ps * TPX), rows = (ntok + 7) & ~7;
      const uint8_t* wsrc = (g ? p.w2 + ((size_t)e * 32 + rb * UBL) * NCH * WREC : p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC);
      const uint8_t* xsrc = (g ? p.ig : p.xg) + sm->xoff[e] + (size_t)ps * TPX * 128;
      const int npad = sm->npad[e];
      if (g && !(depok >> e & 1)) {  // W2 needs every W13 unit of e (all its inter columns)
        if (lane == 0) { const int tgt = NRB1 * sm->np[e] * NCW; while (ldacq(p.ctr + e) < tgt) __nanosleep(64); }
        __syncwarp();
#if TMA
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
#endif
        depok |= 1u << e;
      }
      if (lane == 0) nx = atomicAdd(p.ctr + C_Q, 1);
      for (int c = 0; c < NCH; c += WCH, sq++) {
        const int s = sq % NSL;
        if (sq >= NSL) mbwait(empty + s * 8, ((sq / NSL) - 1) & 1);
        if (lane == 0) { sm->hdr[s] = Hdr{g, e, rb, ps, c, ntok, (c == 0 ? 1 : 0) | ((!g && rb == 0) ? 4 : 0), 0}; __threadfence_block(); }
        const uint32_t dst = sbase + s * GSB, fb = full + s * 8;
#if TMA
        if (lane == 0) {
          uint32_t bytes = 0;
#ifndef NOACT
          bytes += WCH * rows * 128;
#endif
#ifndef NOWGT
          bytes += WSB;
#endif
          expect_tx(fb, bytes);
#ifndef NOACT
#pragma unroll
          for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * XB, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);
#endif
#ifndef NOWGT
#pragma unroll
          for (int b2 = 0; b2 < UBL; b2++) bulk(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * NCH + c) * WREC, WCH * WREC, fb);
#endif
        }
#else
        for (int cc = 0; cc < WCH; cc++)
          for (int k = lane; k < rows * 8; k += 32) cp16(dst + cc * XB + k * 16, xsrc + (size_t)(c + cc) * npad * 128 + k * 16);
        for (int b2 = 0; b2 < UBL; b2++)
          for (int k = lane; k < WCH * WREC / 16; k += 32) cp16(dst + ASB + b2 * WCH * WREC + k * 16, wsrc + ((size_t)b2 * NCH + c) * WREC + k * 16);
        cpa_arrive(fb);
#endif
      }
      u = __shfl_sync(0xffffffffu, nx, 0);
    }
    const int s = sq % NSL;
    if (sq >= NSL) mbwait(empty + s * 8, ((sq / NSL) - 1) & 1);
    if (lane == 0) sm->hdr[s].g = -1;
#if TMA
    if (lane == 0) mbarrive(full + s * 8);
#else
    cpa_arrive(full + s * 8);
#endif
#ifdef PROF
    PSET(2, gtime());
#endif
  } else {  // consumers: two warpgroups, warp wid owns tile wid of every unit
    int qs = 0;
    for (;;) {
      const int s = qs % NSL;
      mbwait(full + s * 8, (qs / NSL) & 1);
      const Hdr h = sm->hdr[s];
      if (h.g < 0) break;
      const int n8 = (h.ntok + 7) >> 3;
      if (n8 <= 1) unit<8>(p, sm, list, sbase, full, empty, qs, wid, lane, h);
      else if (n8 <= 2) unit<16>(p, sm, list, sbase, full, empty, qs, wid, lane, h);
      else if (n8 <= 4) unit<32>(p, sm, list, sbase, full, empty, qs, wid, lane, h);
      else if (n8 <= 8) { if constexpr (TPX >= 64) unit<64>(p, sm, list, sbase, full, empty, qs, wid, lane, h); }
      else if (n8 <= 16) { if constexpr (TPX >= 128) unit<128>(p, sm, list, sbase, full, empty, qs, wid, lane, h); }
      else { if constexpr (TPX >= 256) unit<256>(p, sm, list, sbase, full, empty, qs, wid, lane, h); }
    }
#ifdef PROF
    PSET(2, gtime());
#endif
  }
  // A separate same-stream finalizer waits for the whole kernel. Counters are
  // fresh for each invocation, so no global spin/last-arriver reset is needed here.
  __syncthreads();
  if (tid < NSL) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(full + tid * 8) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(empty + tid * 8) : "memory");
  }
}

static int g_gridX = 0;
static size_t smem_x(int M) { return (size_t)RING + 2 * NSL * 8 + sizeof(Sm) + (size_t)M * 8 * 2 + 1024; }

void setup() {
  int dev, mx;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&g_gridX, cudaDevAttrMultiProcessorCount, dev));
  TORCH_CHECK(smem_x(512) <= mx, "G59 shared-memory capacity");
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_x, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
  cudaFuncAttributes info;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&info, moe_x));
  for (int m : {128, 256, 512}) {
    int active = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_x, NTH, smem_x(m)));
    TORCH_CHECK(active >= 1, "G59 persistent grid requires one resident block per SM");
    printf("G59 M=%d regs=%d local=%zu shared=%zu active_blocks=%d\n", m, info.numRegs, info.localSizeBytes, smem_x(m), active);
  }
}
void run(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,
         torch::Tensor g1, torch::Tensor g2, torch::Tensor xg, torch::Tensor ig,
         torch::Tensor y, torch::Tensor ctr, torch::Tensor metadata, int64_t lo) {
  const int M = x.size(0);
  TORCH_CHECK(g_gridX > 0 && M >= 1 && M <= 512 && M * 8 * 3 + 4096 <= RING, "G59 route capacity/setup");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(metadata.numel() >= sizeof(RouteMeta) + (size_t)M * 8 * 4, "G59 metadata capacity");
  xgather<<<(M * 8 + 7) / 8, NTH, sizeof(Sm) + (size_t)M * 8 * 3, st>>>((const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, (int)lo, xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),
      xg.data_ptr<uint8_t>(), ig.data_ptr<uint8_t>(), ids.data_ptr<int>(), nullptr, nullptr,
      (__nv_bfloat16*)y.data_ptr(), nullptr, nullptr, ctr.data_ptr<int>(), M, (int)lo, nullptr};
  moe_x<<<g_gridX, NTH, smem_x(M), st>>>(p, metadata.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

def _g52_repack(w):
    """[E, tiles, 16 half-stages, 2304] -> [E, tiles / 8, 64 chunks, 8 tiles, 576]: per 16-row tile and 64-K chunk the
    512 B of mma A-fragment words (lane-major uint4) then the 32 lanes x 2 B block scales (row g, row g + 8)"""
    E, T = w.shape[0], w.shape[1]
    words = w[..., :2048].reshape(E, T, 64, 512)
    sc = w[..., 2048:].reshape(E, T, 16, 32, 4, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, T, 64, 64)
    return torch.cat((words, sc), -1).view(E, T // 8, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous()

_g52_parent_prepare = prepare
_g52_parent_kernel = kernel_fn


def prepare(weights):
    state = _g52_parent_prepare(weights)
    state["g52_plan"] = None
    plan = state.get("g42_plan")
    if plan is None:
        return state
    _, w1, w2, g1, g2, grid, experts = plan
    device = weights["w13"].device
    with torch.cuda.device(device):
        module = _g42_load_inline(
            "okc_g59_fused_route_gather",
            cpp_sources=["void setup();", "void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);"],
            cuda_sources=_G52_CUDA, functions=["setup", "run"],
            extra_cuda_cflags=["-O3", "-lineinfo", "-DNCW=16", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
        module.setup()
        state["g52_plan"] = (module, _g52_repack(w1), _g52_repack(w2), g1, g2, grid, experts)
    return state


# G61 uses the pinned stock Triton finalizer (SGLang commit
# a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f); only the live-route
# predicate changes to operate on fresh global expert IDs.
@triton.jit
def _g61_post_expert_norm_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    ids_ptr,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    LOCAL_START: tl.constexpr,
    eps,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
    HAS_IDS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for k in tl.static_range(TOPK):
        base = (tok * TOPK + k) * H
        live = True
        if HAS_IDS:
            gid = tl.load(ids_ptr + tok * TOPK + k)
            live = (gid >= LOCAL_START) & (gid < LOCAL_START + 32)
        if live:
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / H
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / H
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x

            s = tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
            acc += y * s

    tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    plan = state.get("g52_plan")
    if not (plan is not None and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
            and x.dim() == 2 and 65 <= x.shape[0] <= 512 and x.shape[1] == 4096
            and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096
            and cfg["local_count"] == 32 and cfg["top_k"] == 8
            and 0 <= cfg["local_start"] <= plan[6] - 32):
        return _g52_parent_kernel(data, state)
    module, w1, w2, g1, g2, _, _ = plan
    m, lo = x.shape[0], cfg["local_start"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    rows = m * 8 + 32 * 7
    xg = torch.empty((rows * 8192,), dtype=torch.uint8, device=x.device)
    ig = torch.empty_like(xg)
    y = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    counters = torch.zeros((64,), dtype=torch.int32, device=x.device)
    metadata = torch.empty((8192 + m * 8 * 4,), dtype=torch.uint8, device=x.device)
    module.run(x, ids, w1[lo:lo + 32], w2[lo:lo + 32], g1, g2, xg, ig, y, counters, metadata, lo)
    out = torch.empty((m, 4096), device=x.device, dtype=x.dtype)
    _g61_post_expert_norm_weighted_sum_kernel[(m,)](
        y, state["norm_w"], tw, out, ids,
        TOPK=8, H=4096, LOCAL_START=lo, eps=POST_NORM_EPS,
        APPLY_NORM=True, HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True,
        BLOCK_H=4096, num_warps=8, num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# WS-MOEC (rev2d) + WS-MOE2 (rev2e): port of the decoder-layer expert kernels (candidates/rev2/pack/layer_d2.py) to this problem.
# - 1..32 tokens (WS-MOE2: including 1 token): WS-MID/WS-MID2 "mm_k" (mm6): one persistent cooperative launch with in-kernel routing (live
#   local_start), W13 + SiLU*up (BF16 gate/up/inter boundaries), W2 (BF16 y) and the FP32 post-expert norm and
#   weighted route sum. It reads the G42 repack already built above (g42_plan, experts [lo, lo + 32)).
# - 65..512 tokens: moe_x with WS-LRG descriptor/xgather16 changes and the WS-DQ rot5 decode (the G52 four-chunk
#   WGMMA pipeline adapted from Lee Penkman's Apache-2.0 v43, license reproduced above). prepare re-places the 8 E2M1
#   code bits inside each 32-bit A-fragment word of the local g52 copies (a lossless bit permutation; NVFP4 codes and
#   E4M3 scales unchanged, decoded BF16 registers identical). The existing checked G61 finalizer follows.
# WS-MOE2: mm_k = mm9 (CTA-range boundaries by 4 warps beside the route scatter, a partition cost VSC at each virtual
# expert start, parallel finalize counter waits, hoisted norm-weight loads); xgather positions from shared memory and a
# warp-parallel route_prep (identical metadata); the post-expert norm + weighted sum runs in moe_x's tail (XFF 3): CTA b
# finalizes tokens b, b + G, ... as soon as their experts' W2 units have arrived (per-expert counters), replacing the
# separate G61 Triton finalizer (same FP32 formula and element order).
# WS-MOE3: mm_k = mm11 (mm9 + FCS): the W2 reducers accumulate each route's sum((bf16(y) w)^2) (norm weights staged in
# shared memory) and add it with FP32 atomics into ss = counters[128:]; the finalize is split by columns over T * C CTAs
# (no full-row y loads, no cross-warp reduction); SELFRESET arrival right after each CTA's last counter access (SRE)
# and no trailing fence after the re-zeroing (kernel completion orders it, SRF 0), done by thread 480 (a warp without
# finalize columns, SRT) with no barrier after the last finalize job (FLB 0). Not bit-identical to m2 (FP32
# sum-of-squares order); same formula out = bf16(sum_k tw * rsqrt(ss_k / 4096 + 1e-8) * y_k w).
# Launch overheads: mm_k keeps its dependency counters in a persistent buffer re-zeroed by the last CTA of each launch
# (SELFRESET), and xgather zeroes moe_x's counters, so neither path needs a separate memset node.
# Native modules are built with torch load_inline in a thread pool started at import and collected in prepare; any
# build or setup failure keeps the G62 paths above. Every other shape/config keeps G62.
from concurrent.futures import ThreadPoolExecutor as _mc_Pool

_MC_MM_CUDA = '// WS-TILE mm13 = WS-MOE3 mm11_m4 with the ring bulk copies issued by thread 480 (warp 15, never a reducer) instead of\n// thread 0 (a reducer warp): the issue path leaves the reducers\' critical path after each tile barrier.\n// WS-MOE3 mm11 = mm9 (m2) + FCS (default off): the W2 reducers accumulate each route\'s sum((bf16(y) w)^2) over their\n// columns (norm weights staged in shared memory by one bulk copy), warp-reduce it and add it with FP32 atomics into\n// ss = (float*)(ctr + 128) (zeroed by the CTA holding the virtual expert\'s first W13 unit, before its W13 publish);\n// the W2 publish orders those adds. The finalize is then split by columns over T * C CTAs: each thread reads the\n// token\'s 8 route sums and its 8 columns of each y row (no full-row loads, no cross-warp reduction, no barriers).\n// Not bit-identical to m2 (sum-of-squares order); same formula: out = bf16(sum_k tw * rsqrt(ss_k / 4096 + 1e-8) * y_k w).\n// WS-MOE2 mm9 = mm6r5 + PART (CTA ranges by 4 warps, overlapped with the route scatter) + PFW (parallel finalize\n// counter waits) + FNW (finalize norm-weight loads hoisted before the waits). WS-DQ2 mm6r5 (rot5 decode; c1 mm_k + 32-bit partition math + counter publish by thread 32). WS-MID "mm" fused routed-expert kernel for 1..32 tokens: one persistent cooperative launch per expert stage.\n// Weights: the G42 repack already in L91 state (g42_plan w1 [32][512][16][2304], w2 [32][256][16][2304]); a 16-row tile\n// is 36 KB contiguous = 16 pieces of 16 rows x 256 K (4 x 512 B lane-major mma A fragments + 256 B E4M3 scales).\n// Routing (in-kernel, deterministic): local routes sorted by expert, split into virtual experts of <= 16 routes.\n// Work: W13 tiles then W2 tiles of all virtual experts, cut into contiguous cost-weighted CTA ranges. A CTA streams its\n// tiles through a DEPTH-slot ring (one bulk copy per tile). Warp w owns K slice w (NWC = 16: one piece; NWC = 32: half a\n// piece); its route activations for the current virtual expert stay in registers as mma B fragments (n-tiles of 8\n// routes), the dequantized weights (exact L76 moe_k decode) are the A operand. Per tile the NWC K-slice partials are\n// summed in a fixed order through shared memory: W13 -> inter = bf16(silu(bf16 gate) * bf16 up) (L76 order), W2 -> y =\n// bf16(acc * gs2). Per-virtual-expert counters order W13 -> W2 -> finalize (no grid barrier); the finalize computes\n// out = bf16(sum_k tw * rsqrt(mean((y w)^2) + 1e-8) * y w) in FP32 per token.\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n#define HD 4096\n#define NLOC 32\n#ifndef NWC\n#define NWC 16\n#endif\n#define NTH (NWC * 32)\n#define NCH (64 / NWC)         // 64-K chunks per warp per tile (4 or 2)\n#ifndef S5\n#define S5 0                   // w23: NT=1 tiles carry lossless 5-bit block scales: E4M3 code = 96 - 4 sel + index, stored first in the weight\n#endif                         // buffers; NT=2 tiles are compute-bound and keep the G42 bytes, stored behind (prepare checks the window)\n#define PC 2304\n#define PS (S5 ? 2224 : PC)    // piece of a 1-n-tile tile\n#define TILEB (16 * PC)\n#ifndef DEPTH\n#define DEPTH 3\n#endif\n#define MAXT 32\n#define MAXR (MAXT * 8)\n#define MAXV 48\n#define RW (MAXR / 32)\n#ifndef CW2\n#define CW2 10                 // partition cost of a 2-n-tile tile (a 1-n-tile tile costs 8)\n#endif\n#ifndef ROT\n#define ROT 0                  // rotate the reducer warp group every tile\n#endif\n#ifndef SELFRESET\n#define SELFRESET 0            // 1: counters live in a persistent zeroed buffer; the last CTA to finish re-zeroes them\n#endif\n#ifndef EVF\n#define EVF 1                  // 1: L2 evict_first policy on the streamed weight copies\n#endif\n#ifndef VSC\n#define VSC 0                  // partition cost charged at each virtual expert\'s first unit (segment start)\n#endif\n#ifndef PART\n#define PART 1\n#endif\n#ifndef PFW\n#define PFW 1\n#endif\n#ifndef FNW\n#define FNW 1\n#endif\n#ifndef SRE\n#define SRE 0                  // FCS: SELFRESET arrival right after the CTA\'s last counter access (before the finalize body)\n#endif\n#ifndef SRF\n#define SRF 1                  // trailing fence after the last CTA re-zeroes the counters (kernel completion suffices)\n#endif\n#ifndef SRT\n#define SRT 0                  // thread doing the SELFRESET arrival (FCS: 480 = a warp without finalize columns when T * C <= 128... cols <= 1024)\n#endif\n#ifndef NOFENCE\n#define NOFENCE 0              // diagnostic: W13/W2 counter publishes without the preceding fence (unordered)\n#endif\n#ifndef FLB\n#define FLB 1                  // FCS finalize: barrier after each job (0: only between jobs)\n#endif\n#ifndef PUBF\n#define PUBF 0                 // counter publish: 0 = __threadfence + atomicAdd; 1 = fence.acq_rel.gpu + relaxed red; 2 = red.release.gpu\n#endif\n#ifndef LPUB\n#define LPUB 0                 // 1: a segment\'s counter publish (fence + add) is issued by the next segment of the same phase\n#endif                         //    after its activation loads (the last segment of each phase publishes at once)\n#ifndef RSUM\n#define RSUM 1                 // reduction chains per output (1: sequential, bit-identical to m2)\n#endif\n#ifndef FCS\n#define FCS 0\n#endif\n#if LPUB && FCS == 2\n#error LPUB: FCS 0/1\n#endif\n#if SRE && FCS != 1\n#error SRE: FCS 1 only\n#endif\n#if FCS && (ROT || NWC != 16 || !SELFRESET || !PART)\n#error FCS: NWC 16, ROT 0, SELFRESET 1 (counter buffer >= 384 ints)\n#endif\n#ifndef MMSP\n#define MMSP 1  // WS-TOP25: piece(): next chunk\'s weight words loaded before this chunk\'s decode + one combined scale register\n#endif\n#ifndef NOWAIT\n#define NOWAIT 0               // diagnostic: never wait for / issue weight copies (compute on stale smem)\n#endif\n\nstruct P {\n  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;\n  const __nv_bfloat16* x; const int* ids; const int* rank; const float* tw; const float* nw;\n  __nv_bfloat16* inter; __nv_bfloat16* y; __nv_bfloat16* out; int* ctr; int T; unsigned long long* prof;\n};\n\nstruct Sm {\n  int hist[RW][NLOC];\n  int eoff[NLOC], evoff[NLOC];\n  int nv, nr;\n  int vexp[MAXV], vr0[MAXV], vcnt[MAXV], vnb[MAXV];\n  const uint8_t* vb[MAXV][2];  // first W13 / W2 tile of each virtual expert, in the format of its n-tile count\n  float vgs1[MAXV], vgs2[MAXV];\n  int rtok[MAXR];\n  float rtw[MAXR];\n  unsigned char rv[MAXR];\n  short tr[MAXT][8];\n  float ssw[NWC][8];\n  float coef[8];\n  int part[4];\n#if FCS == 2\n  float sred[16][4];\n  int pvc[MAXV];\n  int c2;\n#endif\n};\n\n#define NBARX (DEPTH + (FCS ? 1 : 0))\n#define RING_OFF ((NBARX * 8 + (int)sizeof(Sm) + 127) & ~127)\n#define RED_OFF (RING_OFF + DEPTH * TILEB)\n#define NW_OFF (RED_OFF + 2 * NWC * 256 * 4)\n#define SMEM_BYTES (NW_OFF + (FCS ? HD * 4 : 0))\n\n__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }\n__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];\\n" : "=r"(v) : "r"(a)); return v; }\n__device__ __forceinline__ uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\\n" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }\n__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }\n__device__ __forceinline__ uint32_t n8x(uint32_t q) {\n  const uint32_t t = __funnelshift_l(q, q, 4); uint32_t x;\n  asm("lop3.b32 %0, %1, %2, %3, 0xCA;\\n" : "=r"(x) : "r"(0x32233223u), "r"(q), "r"(t));\n  return x;\n}\n__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }\n// combined [row g | row g+8] multiplier, halves broadcast into the HMUL2 operands (idea: candidates/top25/decode_research)\n__device__ __forceinline__ uint32_t bc_lo(uint32_t s) { uint32_t d; asm("{\\n.reg .b16 l, h;\\nmov.b32 {l, h}, %1;\\nmov.b32 %0, {l, l};\\n}\\n" : "=r"(d) : "r"(s)); return d; }\n__device__ __forceinline__ uint32_t bc_hi(uint32_t s) { uint32_t d; asm("{\\n.reg .b16 l, h;\\nmov.b32 {l, h}, %1;\\nmov.b32 %0, {h, h};\\n}\\n" : "=r"(d) : "r"(s)); return d; }\n__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory"); return v; }\n__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n)); }\n__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16(v)); }\n__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n#ifndef PROFST\n#define PROFST 0               // w209: 1 = dev phase stamps into p.prof; 0 compiles them out (mm_launch_py passes nullptr)\n#endif\n#if PROFST\n#define PST(k) do { if (tid == 0 && p.prof) p.prof[(size_t)b * 8 + (k)] = gtime(); } while (0)\n#else\n#define PST(k) do { } while (0)\n#endif\n#ifndef SPIN_LIMIT\n#define SPIN_LIMIT (1u << 24)  // ~1+ s of polling: a dependency that never completes traps instead of hanging\n#endif\n__device__ __forceinline__ void spin_ge(const int* p, int target) {\n  unsigned it = 0;\n  while (ldacq(p) < target) { __nanosleep(64); if (++it > SPIN_LIMIT) asm volatile("trap;"); }\n}\n\n// FP4 (G42 rotated encoding) x E4M3 block scale -> exact BF16 products (identical to L76 moe_k).\n#define DQ(q, sA, sB, a0, a1, a2, a3) \\\n  const uint32_t a0 = bmul((q) & 0x81C081C0u, sA); \\\n  const uint32_t a1 = bmul(((q) << 6) & 0x81C081C0u, sB); \\\n  const uint32_t a2 = bmul(__funnelshift_l((q), (q), 12) & 0x81C081C0u, sA); \\\n  const uint32_t a3 = bmul((__funnelshift_l((q), (q), 10) & 0x81808180u) | (((q) << 2) & 0x00400040u), sB);\n\n\n// NCH chunks (from chunk cb) of one piece against NT n-tiles of register-resident route fragments\ntemplate <int NT>\n__device__ __forceinline__ void piece(uint32_t pb, int cb, int lane, const uint32_t (&X)[NT][NCH][8], float (&C)[NT][2][4], uint32_t oa, uint32_t ob, uint32_t shb) {\n  // lane word: 3 chunks x 2 row halves x 5-bit index, bits 15 / 31 lower that row half\'s window by 4 codes; group word: chunk 3 of 3 lanes\n  uint32_t sa = 0, sc3 = 0, sk = 0;\n  uint2 sh = make_uint2(0u, 0u);\n  if (S5 && NT == 1) {\n    sa = lds32(pb + 2048 + oa); sc3 = lds32(pb + 2048 + ob) >> shb;\n    sk = 0x7D007D00u - ((sa >> 9) & 0x00400040u);\n  } else sh = lds64(pb + 2048 + lane * 8);\n#if MMSP\n  uint4 wn = lds(pb + cb * 512 + lane * 16);\n#endif\n#pragma unroll\n  for (int c = 0; c < NCH; c++) {\n    const int cc = cb + c;\n#if MMSP\n    const uint4 w = wn;\n    if (c + 1 < NCH) wn = lds(pb + (cc + 1) * 512 + lane * 16);\n    const uint32_t sw = cc < 2 ? sh.x : sh.y;\n    const uint32_t sp = (S5 && NT == 1) ? ((cc == 3 ? sc3 : sa >> (5 * cc)) & 0x001F001Fu) * 16u + sk\n                                        : __byte_perm(sw, 0, (cc & 1) ? 0x4342 : 0x4140) * 16u + 0x77007700u;\n    const uint32_t sA = bc_lo(sp), sB = bc_hi(sp);\n#else\n    const uint4 w = lds(pb + cc * 512 + lane * 16);\n    const uint32_t sw = cc < 2 ? sh.x : sh.y;\n    const uint32_t sA = sc2(sw, (cc & 1) ? 0x4242 : 0x4040), sB = sc2(sw, (cc & 1) ? 0x4343 : 0x4141);\n#endif\n    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n#pragma unroll\n    for (int j = 0; j < 4; j++) {\n      // NT=2 tiles are compute-bound: w22\'s 8-op word layout (x = mux(0x32233223, q, rot4 q); windows q, x << 6, x, rot10 x)\n      const bool GX = (S5);\n      const uint32_t qq = ww[j], xx = (S5 && NT == 2 && !GX) ? n8x(qq) : 0u, r8 = GX ? __funnelshift_l(qq, qq, 8) : 0u;\n      const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);\n      const uint32_t a1 = bmul(GX ? ((r8 ^ (qq << 2)) & 0x81C081C0u) : (((S5 && NT == 2 ? xx : qq) << 6) & 0x81C081C0u), sB);\n      const uint32_t a2 = bmul((S5 && NT == 2 && !GX ? xx : __funnelshift_l(qq, qq, 12)) & 0x81C081C0u, sA);\n      const uint32_t a3 = bmul(GX ? ((r8 ^ (qq << 6)) & 0x81C081C0u) : (S5 && NT == 2) ? (__funnelshift_l(xx, xx, 10) & 0x81C081C0u)\n                                               : ((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u)), sB);\n#pragma unroll\n      for (int n = 0; n < NT; n++) mma(C[n][j & 1], a0, a1, a2, a3, X[n][c][2 * j], X[n][c][2 * j + 1]);\n    }\n  }\n}\n\ntemplate <int NT, bool CG>\n__device__ __forceinline__ void load_x(uint32_t (&X)[NT][NCH][8], const __nv_bfloat16* (&rp)[NT], int koff) {\n#pragma unroll\n  for (int n = 0; n < NT; n++)\n#pragma unroll\n    for (int c = 0; c < NCH; c++) {\n      uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = u0;\n      if (rp[n]) {\n        const uint4* s = (const uint4*)(rp[n] + koff + c * 64);\n        if (CG) { u0 = __ldcg(s); u1 = __ldcg(s + 1); } else { u0 = __ldg(s); u1 = __ldg(s + 1); }\n      }\n      X[n][c][0] = u0.x; X[n][c][1] = u0.y; X[n][c][2] = u0.z; X[n][c][3] = u0.w;\n      X[n][c][4] = u1.x; X[n][c][5] = u1.y; X[n][c][6] = u1.z; X[n][c][7] = u1.w;\n    }\n}\n\nstruct Ctx {\n  P p; Sm* sm; float* red; uint32_t bars, ringw, ring0, oa, ob, shb; int tid, lane, wid, cb, koff, a13, b13, a2, b2, n13, n; uint64_t pol;\n};\n\n// Ring slot reuse, proxy rule: every thread reads the tile with generic loads (W words, scales), then thread 480 overwrites the\n// slot with the async proxy. Order: LDS -> (register dependency) mma.sync -> reduction store -> __syncthreads -> the fence here\n// -> cp.async.bulk. The two ends use different proxies, so a proxy fence between them is what makes this order legal (CCCL\n// for_each_canceled: "generic->async release + acquire synchronization of prior reads"; CUTLASS\'s epilogue and FMHA\'s circular\n// buffer fence the same pair on the reader). Without it no stale value was ever seen, and every LDS value is consumed before\n// the barrier, but that is the machine\'s behaviour, not a guarantee. Thread 480 only: the tile loop is unchanged on the reducers.\n// Landing needs none: complete_tx -> try_wait (acquire), then LDS, as CUTLASS\'s epilogue reads.\n__device__ __forceinline__ void issue(const Ctx& k, int qi, int s, bool reuse = false) {\n  if (NOWAIT || k.tid != 480 || qi >= k.n) return;  // WS-TILE: warp 15 (never a reducer) issues the ring copies\n  if (reuse) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  const uint8_t* src;\n  uint32_t nb;\n  if (qi < k.n13) { const int u = k.a13 + qi, v = u >> 9; nb = k.sm->vnb[v]; src = k.sm->vb[v][0] + (uint32_t)(u & 511) * nb; }\n  else { const int u = k.a2 + qi - k.n13, v = u >> 8; nb = k.sm->vnb[v]; src = k.sm->vb[v][1] + (uint32_t)(u & 255) * nb; }\n  const uint32_t bar = k.bars + s * 8, dst = k.ring0 + s * TILEB;\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"(nb) : "memory");\n#if EVF\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(dst), "l"(src), "r"(nb), "r"(bar), "l"(k.pol) : "memory");\n#else\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               :: "r"(dst), "l"(src), "r"(nb), "r"(bar) : "memory");\n#endif\n}\n\n#if FCS == 2\n// W2 range owner of the unit with start cost s: max b with floor(b C2 / G) <= s; first/last owner of virtual expert v\n__device__ __forceinline__ int w2_owner(int s, int c2, int G) { return min(G - 1, (int)((unsigned)((s + 1) * G - 1) / (unsigned)c2)); }\n__device__ __forceinline__ int w2_first(const Sm* sm, int v, int G) { return w2_owner(sm->pvc[v] * 256 + (v + 1) * VSC, sm->c2, G); }\n__device__ __forceinline__ int w2_last(const Sm* sm, int v, int G) {\n  return w2_owner(sm->pvc[v] * 256 + (v + 1) * VSC + 255 * (sm->vcnt[v] > 8 ? CW2 : 8), sm->c2, G);\n}\n#endif\n\n// publish n units on a dependency counter: ordered after this CTA\'s prior writes (the caller\'s barrier + release)\n__device__ __forceinline__ void publish(int* c, int n) {\n#if NOFENCE\n  atomicAdd(c, n);\n#elif PUBF == 1\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\\n" :: "l"(c), "r"(n) : "memory");\n#elif PUBF == 2\n  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" :: "l"(c), "r"(n) : "memory");\n#else\n  __threadfence();\n  atomicAdd(c, n);\n#endif\n}\n\n// SELFRESET arrival (thread 0, after a barrier that follows the CTA\'s last counter access); the last CTA re-zeroes\n__device__ __forceinline__ void sr_arrive(const P& p, int tid, int G) {\n#if SELFRESET\n  if (tid == SRT) {\n    __threadfence();\n    if (atomicAdd(p.ctr + 2 * MAXV, 1) == G - 1) {  // every CTA is past its last counter access\n      for (int i = 0; i < 2 * MAXV; i++) p.ctr[i] = 0;\n      p.ctr[2 * MAXV] = 0;\n      if (SRF) __threadfence();\n    }\n  }\n#endif\n}\n\n// one segment (units [u, ue) of virtual expert v) with NT n-tiles; PH 0 = W13, 1 = W2\ntemplate <int NT, int PH>\n__device__ __forceinline__ void segment(const Ctx& k, int v, int u, int ue, int& q, int& par, int& sidx, int* pc, int pn) {\n  Sm* sm = k.sm;\n  const int r0 = sm->vr0[v], cnt = sm->vcnt[v], g = k.lane >> 2;\n  const float gs = PH ? sm->vgs2[v] : sm->vgs1[v];\n  uint32_t X[NT][NCH][8];\n  {\n    const __nv_bfloat16* rp[NT];\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const int m = 8 * n + g;\n      rp[n] = m < cnt ? (PH ? k.p.inter + (size_t)(r0 + m) * HD : k.p.x + (size_t)sm->rtok[r0 + m] * HD) : nullptr;\n    }\n    load_x<NT, PH == 1>(X, rp, k.koff);\n  }\n  if (PH == 0 && q == 0 && k.tid == 480) {\n#pragma unroll\n    for (int i = 2; i < DEPTH; i++) issue(k, i, i);\n  }\n  constexpr int SPAN = 128 * NT, NG = NTH / SPAN;\n#if FCS == 1\n  float* const ssb = (float*)(k.p.ctr + 128);\n  if (PH == 0 && (u & 511) == 0 && k.tid < cnt) ssb[r0 + k.tid] = 0.f;  // ordered before this segment\'s W13 publish\n#endif\n#if FCS\n  float acc = 0.f;\n#endif\n  uint32_t rw = k.ring0 + k.wid * (NT == 1 ? PS : PC);\n  asm volatile("" : "+r"(rw));  // opaque: LLVM would recompute the slot base inside the tile loop\n  for (; u < ue; u++, q++, par ^= 1, sidx++) {\n    float C[NT][2][4];\n#pragma unroll\n    for (int n = 0; n < NT; n++)\n#pragma unroll\n      for (int h = 0; h < 2; h++) C[n][h][0] = C[n][h][1] = C[n][h][2] = C[n][h][3] = 0.f;\n    const int sl = q % DEPTH;\n    if (!NOWAIT) mb_wait(k.bars + sl * 8, (q / DEPTH) & 1);\n    piece<NT>(rw + sl * TILEB, k.cb, k.lane, X, C, k.oa, k.ob, k.shb);\n    float* rb = k.red + par * NWC * 256;\n#pragma unroll\n    for (int n = 0; n < NT; n++)\n      *(float4*)(rb + k.wid * 256 + n * 128 + k.lane * 4) =\n          make_float4(C[n][0][0] + C[n][1][0], C[n][0][1] + C[n][1][1], C[n][0][2] + C[n][1][2], C[n][0][3] + C[n][1][3]);\n    __syncthreads();\n    issue(k, q + DEPTH, sl, true);\n    const int loc = k.tid - (ROT ? (sidx & (NG - 1)) * SPAN : 0);\n    if (loc >= 0 && loc < SPAN) {\n      const int rn = loc >> 7, rL = (loc >> 2) & 31, rci = loc & 3, rg = rL >> 2;\n      const int route = 8 * rn + 2 * (rL & 3) + (rci & 1);\n#if RSUM > 1\n      // RSUM interleaved partial chains over the NWC K-slice partials, combined pairwise (not bit-identical to RSUM 1)\n      float sp[RSUM];\n#pragma unroll\n      for (int c = 0; c < RSUM; c++) sp[c] = rb[c * 256 + loc];\n#pragma unroll\n      for (int w = RSUM; w < NWC; w += RSUM)\n#pragma unroll\n        for (int c = 0; c < RSUM; c++) sp[c] += rb[(w + c) * 256 + loc];\n#pragma unroll\n      for (int h = RSUM / 2; h; h >>= 1)\n#pragma unroll\n        for (int c = 0; c < h; c++) sp[c] += sp[c + h];\n      const float s = sp[0];\n#else\n      float s = 0.f;\n#pragma unroll\n      for (int w = 0; w < NWC; w++) s += rb[w * 256 + loc];\n#endif\n      if (PH == 0) {\n        const float up = __shfl_down_sync(0xffffffffu, s, 2);\n        if (rci < 2 && route < cnt) {\n          const float gt = bfr(s * gs), uu = bfr(up * gs);\n          k.p.inter[(size_t)(r0 + route) * HD + (u & 511) * 8 + rg] = __float2bfloat16(gt / (1.f + __expf(-gt)) * uu);\n        }\n      } else {\n#if FCS\n        const int col = (u & 255) * 16 + rg + 8 * (rci >> 1);\n        const __nv_bfloat16 yb = __float2bfloat16(s * gs);\n        if (route < cnt) k.p.y[(size_t)(r0 + route) * HD + col] = yb;\n        float nwc;\n        asm volatile("ld.shared.f32 %0, [%1];\\n" : "=f"(nwc) : "r"(k.ring0 + (NW_OFF - RING_OFF) + col * 4));\n        const float z = __bfloat162float(yb) * nwc;\n        acc = fmaf(z, z, acc);\n#else\n        if (route < cnt) k.p.y[(size_t)(r0 + route) * HD + (u & 255) * 16 + rg + 8 * (rci >> 1)] = __float2bfloat16(s * gs);\n#endif\n      }\n    }\n  }\n#if FCS\n  if (PH == 1) {  // this segment\'s per-route sums: lanes differing in bits 1 and 4, then one add per warp of the n-tile\n    acc += __shfl_xor_sync(0xffffffffu, acc, 2);\n    acc += __shfl_xor_sync(0xffffffffu, acc, 16);\n    const int route = 8 * (k.tid >> 7) + 2 * ((k.lane >> 2) & 3) + (k.lane & 1);\n#if FCS == 2\n    if (k.tid < SPAN && (k.lane & 0x12) == 0) sm->sred[route][(k.tid >> 5) & 3] = acc;  // summed after the caller\'s barrier\n#else\n    if (k.tid < SPAN && (k.lane & 0x12) == 0 && route < cnt) atomicAdd(ssb + r0 + route, acc);\n#endif\n  }\n#endif\n}\n\n__global__ void __launch_bounds__(NTH, 1) mm_k(P p) {\n  extern __shared__ __align__(128) uint8_t smem[];\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, G = gridDim.x, b = blockIdx.x;\n  const int R = p.T * 8;\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  PST(0);\n  const uint32_t bars = sb;\n  Sm* sm = (Sm*)(smem + NBARX * 8);\n  float* red = (float*)(smem + RED_OFF);\n\n  if (wid == 0 && lane < DEPTH) mb_init(bars + lane * 8, 1);\n#if FCS\n  if (tid == 0) mb_init(bars + DEPTH * 8, 1);\n#endif\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n\n  // ---- routing: route slots ordered by local expert, then pair order; virtual experts of <= 16 routes\n  int e = -1, rk = 0;\n  float twv = 0.f, g1l = 0.f, g2l = 0.f;\n  if (wid == 0) { g1l = __ldg(p.g1 + lane); g2l = __ldg(p.g2 + lane); }\n  if (wid < RW) {\n    if (tid < R) { twv = __ldg(p.tw + tid); const int u = (__ldg(p.ids + tid) - __ldg(p.rank)) & 255; e = u < NLOC ? u : -1; }\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    rk = __popc(peers & ((1u << lane) - 1));\n    sm->hist[wid][lane] = 0;\n    __syncwarp();\n    if (e >= 0 && rk == 0) sm->hist[wid][e] = __popc(peers);\n  }\n  if (tid < MAXT * 8) sm->tr[tid >> 3][tid & 7] = -1;\n  __syncthreads();\n  if (wid == 0) {\n    int c = 0;\n#pragma unroll\n    for (int w = 0; w < RW; w++) { const int h = sm->hist[w][lane]; sm->hist[w][lane] = c; c += h; }\n    const int nvir = (c + 15) >> 4;\n    int ic = c, iv = nvir;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) {\n      const int n1 = __shfl_up_sync(0xffffffffu, ic, o), n2 = __shfl_up_sync(0xffffffffu, iv, o);\n      if (lane >= o) { ic += n1; iv += n2; }\n    }\n    const int a0 = ic - c, v0 = iv - nvir;\n    sm->eoff[lane] = a0; sm->evoff[lane] = v0;\n    for (int i = 0; i < nvir; i++) {\n      const int v = v0 + i;\n      const int vc = min(16, c - 16 * i);\n      const bool gt8 = vc > 8;\n      const uint32_t nb = gt8 ? TILEB : 16 * PS;\n      sm->vexp[v] = lane; sm->vr0[v] = a0 + 16 * i; sm->vcnt[v] = vc; sm->vnb[v] = nb;\n      sm->vb[v][0] = p.w1 + (S5 && gt8 ? (size_t)NLOC * 512 * 16 * PS : 0) + (size_t)(lane * 512) * nb;\n      sm->vb[v][1] = p.w2 + (S5 && gt8 ? (size_t)NLOC * 256 * 16 * PS : 0) + (size_t)(lane * 256) * nb;\n      sm->vgs1[v] = g1l; sm->vgs2[v] = g2l;\n    }\n    if (lane == 31) { sm->nv = iv; sm->nr = ic; }\n#if PART\n  }\n  __syncthreads();\n  if (wid < RW && e >= 0) {\n    const int k = sm->hist[wid][e] + rk, r = sm->eoff[e] + k;\n    sm->rtok[r] = tid >> 3; sm->rtw[r] = twv; sm->rv[r] = (unsigned char)(sm->evoff[e] + (k >> 4));\n    sm->tr[tid >> 3][tid & 7] = (short)r;\n  }\n  if (wid >= RW && wid < RW + 4) {  // warp RW + 2 ph + side computes one CTA-range boundary\n    const int nvt = sm->nv;\n    // cost-weighted contiguous unit ranges (warp-parallel): unit k of virtual expert v costs 8 (<= 8 routes) or CW2;\n    // CTA b takes the units whose start cost lies in [b C / G, (b + 1) C / G). Lane l covers v = l and v = l + 32.\n    int cv[2], pv[2], tot = 0;\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n      const int v = lane + 32 * h;\n      cv[h] = v < nvt ? (sm->vcnt[v] > 8 ? CW2 : 8) : 0;\n      int sc = cv[h];\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, sc, o); if (lane >= o) sc += nb; }\n      pv[h] = tot + sc - cv[h];\n      tot += __shfl_sync(0xffffffffu, sc, 31);\n    }\n    {\n      const int ph = (wid - RW) >> 1;\n      const int upv = ph ? 256 : 512;\n      const int C = tot * upv + nvt * VSC;  // <= 48 * 10 * 512 + 48 * VSC\n      {\n        const int side = (wid - RW) & 1;\n        const int xx = (int)((unsigned)((b + side) * C) / (unsigned)G);  // (b + 1) C < 2^31\n        int bnd = 0;\n#pragma unroll\n        for (int h = 0; h < 2; h++) {\n          const int v = lane + 32 * h;\n          // the last v with start cost < xx holds the boundary\n          const bool in = v < nvt && pv[h] * upv + v * VSC < xx;\n          const unsigned m = __ballot_sync(0xffffffffu, in);\n          if (m) {\n            const int src = 31 - __clz(m);\n            const int ps = __shfl_sync(0xffffffffu, pv[h], src), cs = __shfl_sync(0xffffffffu, cv[h], src);\n            const int st = ps * upv + (src + 32 * h) * VSC + VSC;  // first unit\'s start cost (after the segment cost)\n            bnd = (src + 32 * h) * upv + (xx <= st ? 0 : min(upv, (int)((unsigned)(xx - st + cs - 1) / (unsigned)cs)));\n          }\n        }\n        if (lane == 0) sm->part[ph * 2 + side] = bnd;\n#if FCS == 2\n        if (ph == 1 && side == 0) {  // W2 unit-cost prefix per virtual expert and the W2 total cost (CTA-range owners)\n#pragma unroll\n          for (int h = 0; h < 2; h++) if (lane + 32 * h < nvt) sm->pvc[lane + 32 * h] = pv[h];\n          if (lane == 0) sm->c2 = C;\n        }\n#endif\n      }\n    }\n  }\n  __syncthreads();\n#else\n    const int nvt = __shfl_sync(0xffffffffu, iv, 31);\n    __syncwarp();\n    // cost-weighted contiguous unit ranges (warp-parallel): unit k of virtual expert v costs 8 (<= 8 routes) or CW2;\n    // CTA b takes the units whose start cost lies in [b C / G, (b + 1) C / G). Lane l covers v = l and v = l + 32.\n    int cv[2], pv[2], tot = 0;\n#pragma unroll\n    for (int h = 0; h < 2; h++) {\n      const int v = lane + 32 * h;\n      cv[h] = v < nvt ? (sm->vcnt[v] > 8 ? CW2 : 8) : 0;\n      int sc = cv[h];\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) { const int nb = __shfl_up_sync(0xffffffffu, sc, o); if (lane >= o) sc += nb; }\n      pv[h] = tot + sc - cv[h];\n      tot += __shfl_sync(0xffffffffu, sc, 31);\n    }\n#pragma unroll\n    for (int ph = 0; ph < 2; ph++) {\n      const int upv = ph ? 256 : 512;\n      const int C = tot * upv;  // <= 48 * 10 * 512\n#pragma unroll\n      for (int side = 0; side < 2; side++) {\n        const int xx = (int)((unsigned)((b + side) * C) / (unsigned)G);  // (b + 1) C < 2^31\n        int bnd = 0;\n#pragma unroll\n        for (int h = 0; h < 2; h++) {\n          const int v = lane + 32 * h;\n          // the last v with start cost < xx holds the boundary\n          const bool in = v < nvt && pv[h] * upv < xx;\n          const unsigned m = __ballot_sync(0xffffffffu, in);\n          if (m) {\n            const int src = 31 - __clz(m);\n            const int ps = __shfl_sync(0xffffffffu, pv[h], src), cs = __shfl_sync(0xffffffffu, cv[h], src);\n            bnd = (src + 32 * h) * upv + min(upv, (int)((unsigned)(xx - ps * upv + cs - 1) / (unsigned)cs));\n          }\n        }\n        if (lane == 0) sm->part[ph * 2 + side] = bnd;\n      }\n    }\n  }\n  __syncthreads();\n  if (wid < RW && e >= 0) {\n    const int k = sm->hist[wid][e] + rk, r = sm->eoff[e] + k;\n    sm->rtok[r] = tid >> 3; sm->rtw[r] = twv; sm->rv[r] = (unsigned char)(sm->evoff[e] + (k >> 4));\n    sm->tr[tid >> 3][tid & 7] = (short)r;\n  }\n  __syncthreads();\n#endif\n\n  // ---- contiguous, byte-balanced unit ranges: W13 tiles (v, t < 512), then W2 tiles (v, t < 256)\n  Ctx k;\n  k.p = p; k.sm = sm; k.red = red; k.bars = bars; k.ring0 = sb + RING_OFF;\n  k.tid = tid; k.lane = lane; k.wid = wid;\n  { const int g3 = lane / 3, i3 = lane - 3 * g3; k.oa = g3 * 16 + i3 * 4; k.ob = g3 * 16 + 12; k.shb = 5 * i3; }\n  // warp w: piece w * NCH / 4, chunks [cb, cb + NCH)\n  k.ringw = sb + RING_OFF + (wid * NCH / 4) * PC; k.cb = (wid * NCH) & 3;\n  k.koff = (wid * NCH / 4) * 256 + k.cb * 64 + (lane & 3) * 16;\n  k.a13 = sm->part[0]; k.b13 = sm->part[1]; k.a2 = sm->part[2]; k.b2 = sm->part[3];\n  k.n13 = k.b13 - k.a13; k.n = k.n13 + (k.b2 - k.a2);\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(k.pol));\n  PST(1);\n#pragma unroll\n  for (int i = 0; i < DEPTH; i++) if (i < 2 || k.n13 == 0) issue(k, i, i);\n#if FCS\n  if (tid == 0) {  // norm weights (16 KiB) into shared memory for the W2 sums of squares\n    const uint32_t nb = bars + DEPTH * 8;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(nb), "n"(HD * 4) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                 :: "r"(sb + NW_OFF), "l"(p.nw), "n"(HD * 4), "r"(nb) : "memory");\n  }\n#endif\n  int q = 0, par = 0, sidx = 0;\n  int* pc = nullptr;\n  int pn = 0;\n  for (int u = k.a13; u < k.b13;) {\n    const int v = u >> 9, ue = min(k.b13, (v + 1) * 512);\n    if (sm->vcnt[v] > 8) segment<2, 0>(k, v, u, ue, q, par, sidx, pc, pn); else segment<1, 0>(k, v, u, ue, q, par, sidx, pc, pn);\n    __syncthreads();\n    if (LPUB && ue < k.b13) { pc = p.ctr + v; pn = ue - u; }\n    else { pc = nullptr; if (tid == 32) publish(p.ctr + v, ue - u); }  // not thread 0: it issues the bulk copies\n    u = ue;\n  }\n  PST(2);\n#if FCS\n  if (k.a2 < k.b2) mb_wait(bars + DEPTH * 8, 0);\n#endif\n  for (int u = k.a2; u < k.b2;) {\n    const int v = u >> 8, ue = min(k.b2, (v + 1) * 256);\n    if (tid == 0) spin_ge(p.ctr + v, 512);\n    __syncthreads();\n    if (u == k.a2) PST(3);\n    if (sm->vcnt[v] > 8) segment<2, 1>(k, v, u, ue, q, par, sidx, pc, pn); else segment<1, 1>(k, v, u, ue, q, par, sidx, pc, pn);\n    __syncthreads();\n#if FCS == 2\n    if (tid == 32) {  // this CTA\'s per-route sums into its owner slot (plain stores), then the W2 publish\n      const int slot = b - w2_first(sm, v, G), r0 = sm->vr0[v];\n      for (int t = 0; t < sm->vcnt[v]; t++)\n        ((float*)(p.ctr + 128))[(size_t)(r0 + t) * G + slot] = (sm->sred[t][0] + sm->sred[t][1]) + (sm->sred[t][2] + sm->sred[t][3]);\n      __threadfence();\n      atomicAdd(p.ctr + MAXV + v, ue - u);\n    }\n#else\n    if (LPUB && ue < k.b2) { pc = p.ctr + MAXV + v; pn = ue - u; }\n    else { pc = nullptr; if (tid == 32) publish(p.ctr + MAXV + v, ue - u); }\n#endif\n    u = ue;\n  }\n  PST(4);\n\n#if FCS == 2\n  // ---- column-split finalize: job = (token, column chunk); ss_k = the route\'s owner-slot partials summed in slot order\n  {\n    const int C = p.T <= 8 ? 16 : (p.T <= 16 ? 8 : 4), cols = HD / C, J = p.T * C;\n    const float* pss = (const float*)(p.ctr + 128);\n    for (int job = b; job < J; job += G) {\n      const int tk = job / C, ch = job - tk * C;\n      if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }\n      __syncthreads();\n      PST(5);\n      const bool act = tid * 8 < cols;\n      const int c0 = ch * cols + (act ? tid * 8 : 0);\n      uint4 yv[8];\n#pragma unroll\n      for (int k = 0; k < 8; k++) {\n        const int r = sm->tr[tk][k];\n        yv[k] = (act && r >= 0) ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);\n      }\n      if (wid < 8) {  // warp k: route k\'s sum of squares over its owner slots\n        const int r = sm->tr[tk][wid];\n        float a = 0.f;\n        if (r >= 0) {\n          const int v = sm->rv[r], nb = w2_last(sm, v, G) - w2_first(sm, v, G) + 1;\n          for (int j = lane; j < nb; j += 32) a += __ldcg(pss + (size_t)r * G + j);\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n        if (lane == 0) sm->coef[wid] = r >= 0 ? sm->rtw[r] * rsqrtf(a * (1.f / HD) + 1e-8f) : 0.f;\n      }\n      __syncthreads();\n      if (act) {\n        const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);\n        const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};\n        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n        for (int k = 0; k < 8; k++) {\n          const float cf = sm->coef[k];\n          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n          for (int j = 0; j < 8; j++) o[j] += cf * (__bfloat162float(h[j]) * nwv[j]);\n        }\n        uint4 ov;\n        __nv_bfloat16* oh = (__nv_bfloat16*)&ov;\n#pragma unroll\n        for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);\n        *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;\n      }\n      __syncthreads();\n    }\n  }\n#elif FCS\n  // ---- column-split finalize: job = (token, column chunk); out = bf16(sum_k tw * rsqrt(ss_k / HD + 1e-8) * y_k w)\n  {\n    const int C = p.T == 1 ? 8 : p.T <= 8 ? 16 : (p.T <= 16 ? 8 : 4), cols = HD / C, J = p.T * C;\n    const float* ssb = (const float*)(p.ctr + 128);\n#if SELFRESET && SRE\n    if (b >= J) { __syncthreads(); sr_arrive(p, tid, G); }  // the W2 publishes were this CTA\'s last counter accesses\n#endif\n    for (int job = b; job < J; job += G) {\n      const int tk = job / C, ch = job - tk * C;\n      if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }\n      __syncthreads();\n#if SELFRESET && SRE\n      if (job + G >= J) sr_arrive(p, tid, G);\n#endif\n      PST(5);\n      if (tid * 8 < cols) {\n        const int c0 = ch * cols + tid * 8;\n        const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);\n        const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};\n        uint4 yv[8];\n        float cf[8];\n#pragma unroll\n        for (int k = 0; k < 8; k++) {\n          const int r = sm->tr[tk][k];\n          yv[k] = r >= 0 ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);\n          cf[k] = r >= 0 ? sm->rtw[r] * rsqrtf(__ldcg(ssb + r) * (1.f / HD) + 1e-8f) : 0.f;\n        }\n        float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n        for (int k = 0; k < 8; k++) {\n          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n          for (int j = 0; j < 8; j++) o[j] += cf[k] * (__bfloat162float(h[j]) * nwv[j]);\n        }\n        uint4 ov;\n        __nv_bfloat16* oh = (__nv_bfloat16*)&ov;\n#pragma unroll\n        for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);\n        *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;\n      }\n      if (FLB || job + G < J) __syncthreads();\n    }\n  }\n#else\n  // ---- finalize token tk: out = bf16(sum_k tw * rsqrt(mean((y w)^2) + 1e-8) * y w), FP32 (L76 / G3 semantics)\n  for (int tk = b; tk < p.T; tk += G) {\n    const bool act = tid * 8 < HD;  // NWC = 32: the upper half of the CTA idles here\n    const int c0 = act ? tid * 8 : 0;\n#if FNW\n    const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);\n#endif\n#if PFW\n    if (tid < 8) { const int r = sm->tr[tk][tid]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }\n#else\n    if (tid == 0) {\n      for (int k = 0; k < 8; k++) { const int r = sm->tr[tk][k]; if (r >= 0) spin_ge(p.ctr + MAXV + sm->rv[r], 256); }\n    }\n#endif\n    __syncthreads();\n    PST(5);\n#if !FNW\n    const float4 n0 = __ldg((const float4*)(p.nw + c0)), n1 = __ldg((const float4*)(p.nw + c0) + 1);\n#endif\n    const float nwv[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};\n    uint4 yv[8];\n    float ss[8];\n#pragma unroll\n    for (int k = 0; k < 8; k++) {\n      const int r = sm->tr[tk][k];\n      yv[k] = (act && r >= 0) ? __ldcg((const uint4*)(p.y + (size_t)r * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);\n    }\n#pragma unroll\n    for (int k = 0; k < 8; k++) {\n      const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n      float a = 0.f;\n#pragma unroll\n      for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * nwv[j]; a += z * z; }\n#pragma unroll\n      for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n      ss[k] = a;\n    }\n    if (lane == 0) {\n#pragma unroll\n      for (int k = 0; k < 8; k++) sm->ssw[wid][k] = ss[k];\n    }\n    __syncthreads();\n    if (tid < 8) {\n      const int r = sm->tr[tk][tid];\n      float s = 0.f;\n      for (int w = 0; w < NWC; w++) s += sm->ssw[w][tid];\n      sm->coef[tid] = r >= 0 ? sm->rtw[r] * rsqrtf(s * (1.f / HD) + 1e-8f) : 0.f;\n    }\n    __syncthreads();\n    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int k = 0; k < 8; k++) {\n      if (sm->tr[tk][k] >= 0) {\n        const float cf = sm->coef[k];\n        const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n        for (int j = 0; j < 8; j++) o[j] += cf * (__bfloat162float(h[j]) * nwv[j]);\n      }\n    }\n    uint4 ov;\n    __nv_bfloat16* oh = (__nv_bfloat16*)&ov;\n#pragma unroll\n    for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(o[j]);\n    if (act) *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;\n    __syncthreads();\n  }\n#endif\n  PST(6);\n#if SELFRESET && !SRE\n  __syncthreads();\n  sr_arrive(p, tid, G);\n#endif\n  if (PROFST && tid == 0 && p.prof) p.prof[(size_t)b * 8 + 7] = (unsigned long long)k.n13 | ((unsigned long long)(k.n - k.n13) << 32);\n}\n\nstatic int g_ready = 0, g_grid = 0;\nextern "C" int mm_setup(int* info) {\n  int dev, sms, coop, mx, active = 0;\n  cudaError_t err;\n  if ((err = cudaGetDevice(&dev))) return (int)err;\n  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);\n  cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n  info[0] = SMEM_BYTES; info[1] = mx; info[2] = sms; info[3] = coop;\n  if (!coop || SMEM_BYTES > mx) return -1;\n  if ((err = cudaFuncSetAttribute(mm_k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES))) return (int)err;\n  if ((err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, mm_k, NTH, SMEM_BYTES))) return (int)err;\n  cudaFuncAttributes fa;\n  if ((err = cudaFuncGetAttributes(&fa, mm_k))) return (int)err;\n  info[4] = active; info[5] = fa.numRegs; info[6] = (int)fa.localSizeBytes; info[7] = (int)sizeof(Sm);\n  if (active < 1) return -2;\n  g_grid = sms; g_ready = 1;\n  return 0;\n}\n\nextern "C" int mm_launch(const void* w1, const void* w2, const void* g1, const void* g2, const void* x, const void* ids,\n                         const void* rank, const void* tw, const void* nw, void* inter, void* y, void* out, void* ctr,\n                         int T, void* stream, void* prof) {\n  if (!g_ready || T < 1 || T > MAXT) return -1;\n  P p{(const uint8_t*)w1, (const uint8_t*)w2, (const float*)g1, (const float*)g2, (const __nv_bfloat16*)x,\n      (const int*)ids, (const int*)rank, (const float*)tw, (const float*)nw, (__nv_bfloat16*)inter,\n      (__nv_bfloat16*)y, (__nv_bfloat16*)out, (int*)ctr, T, (unsigned long long*)prof};\n  cudaLaunchConfig_t c = {};\n  c.gridDim = dim3(g_grid); c.blockDim = dim3(NTH); c.dynamicSmemBytes = SMEM_BYTES; c.stream = (cudaStream_t)stream;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeCooperative; at[0].val.cooperative = 1;\n  c.attrs = at; c.numAttrs = 1;\n  return (int)cudaLaunchKernelEx(&c, mm_k, p);\n}\n\nint mm_setup_py() { int info[8]; return mm_setup(info); }\nint mm_launch_py(int64_t w1, int64_t w2, int64_t g1, int64_t g2, int64_t x, int64_t ids, int64_t rank, int64_t tw,\n                 int64_t nw, int64_t inter, int64_t y, int64_t out, int64_t ctr, int T, int64_t stream) {\n  return mm_launch((const void*)w1, (const void*)w2, (const void*)g1, (const void*)g2, (const void*)x, (const void*)ids,\n                   (const void*)rank, (const void*)tw, (const void*)nw, (void*)inter, (void*)y, (void*)out, (void*)ctr,\n                   T, (void*)stream, nullptr);\n}\n'
_MC_DQ_CUDA = '#define C1W 1\n#define C1X 1\n#define HD1 1\n#define SC 1\n#define PF3 1\n#define PF4 1\n#define SP 1\n#define ZZ 1\n#define NL 1\n#define EY 1\n#define FL 1\n#define STGE 1\n#define DD 3\n#define MSN 8\n#ifndef NI\n#define NI 0  // w22: unit bodies behind __noinline__ calls\n#endif\n#ifndef MSN\n#define MSN 16\n#endif\n#ifndef SP\n#define SP 0  // w22: group<>: one scale register (H0/H1 swizzles), as unit_ms\n#endif\n#ifndef DD\n#define DD 0  // w22: group<>: running 64-bit descriptor, one 32-bit add per wgmma\n#endif\n#ifndef WH\n#define WH 0  // w22: group<>: weight offset of this warp computed once per unit\n#endif\n#ifndef CC\n#define CC 0  // w22: consumers track slot and parity by counter (no qs % 3 per slot)\n#endif\n#ifndef FL\n#define FL 0  // w37: final pass: routes, tw and the wait in warp 0; live mask in shared memory\n#endif\n#ifndef FTK\n#define FTK 1  // w22: dynamic token claim in the fused final pass when M > grid\n#endif\n#ifndef NL\n#define NL 0  // w22: n8 word layout in the moe_x consumers\n#endif\n#ifndef PFAST\n#define PFAST 0\n#endif\n#ifndef NOFG\n#define NOFG 0\n#endif\n#ifndef DOR\n#define DOR 0\n#endif\n#ifndef BINX\n#define BINX 0\n#endif\n#ifndef PF3\n#define PF3 0\n#endif\n#ifndef PF4\n#define PF4 0\n#endif\n#ifndef HD1\n#define HD1 0\n#endif\n#ifndef SC\n#define SC 0\n#endif\n#ifndef HU\n#define HU 0  // w9: last HU W2 units of trailing light experts run as two half units\n#endif\n#ifndef HUN\n#define HUN 16\n#endif\n#ifndef C1W\n#define C1W 0  // w9: one weight TMA per slot (units stored in slot order by prepare)\n#endif\n#ifndef C1X\n#define C1X 0  // w9: one x TMA per slot\n#endif\n#define XL16 1  // moe_x10 xl2\n#define LDEF 1  // moe_x10 xl2\n#define MH 1  // moe_x10 xl2\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cstdio>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define EPD 1  // WS-TOP25: SiLU with __fdividef\n#define WEF 1  // WS-TOP25: L2 evict_first on weight TMA\n#ifndef MSSP\n#define MSSP 1  // WS-TOP25: MS units: combined [row g | row g+8] scale register + next-chunk loads before the decode\n#endif\n#ifndef GST\n#define GST 0  // WS-TOP25: wgmma units: one commit group per 64-K chunk into a chunk-parity A buffer, wait<1> after commit\n#endif\n#ifndef XPDL\n#define XPDL 1  // WS-TOP25: moe_x launched with programmatic stream serialization behind the gather kernel\n#endif\n#ifndef ZZS\n#define ZZS 4\n#endif\n#define ZPOS(rk, na_) (ZZ == 2 ? ((rk) % ZZS) * ((na_) / ZZS) + min((rk) % ZZS, (na_) % ZZS) + (rk) / ZZS : \\\n  ZZ == 3 ? ((rk) < ((na_) + 2) / 3 ? 3 * (rk) : ((na_) - 1 - (rk)) + ((na_) - 1 - (rk)) / 2 + 1) : \\\n  ZZ == 4 ? ((rk) >= (na_) - (na_) / 3 ? 3 * ((na_) - 1 - (rk)) + 2 : (rk) + (rk) / 2) : \\\n  ((rk) < ((na_) + 1) / 2 ? 2 * (rk) : 2 * ((na_) - 1 - (rk)) + 1))\n#ifndef ZZ\n#define ZZ 0\n#endif\n#ifndef XL16\n#define XL16 0\n#endif\n#ifndef LDEF\n#define LDEF 0\n#endif\n#ifndef NWPF\n#define NWPF 0\n#endif\n#ifndef MH\n#define MH 0\n#endif\n#ifndef TSNI\n#define TSNI 0\n#endif\n#ifndef EW\n#define EW 0\n#endif\n#ifndef TS\n#define TS 0\n#endif\n#if TS\n#define TSX (((hfl & 8) << 3) | ((hfl & 16) << 3))\n#else\n#define TSX 0\n#endif\n#ifndef XMD\n#define XMD 1  // WS-TOP25: every gather CTA writes its routes\' list / positions / local ids; CTA 0 the header\n#endif\n#if XMD && !XPOS\n#error XMD needs the XPOS gather\n#endif\n\n// v43 "wx": one ring of 4-chunk group slots; NCW consumer warps (8 or 16), RPW m64 blocks per warpgroup: one pass per (expert, 128-row block) over ALL the expert\'s tokens (N <= 256): every weight is dequantized\n// once per expert. Slots are 64-K chunks: [activation tile N x 128 B, SW128-swizzled, from a per-call gathered buffer]\n// [8 tiles x 576 B of weights (512 B mma A-fragment words + 64 B block scales)], both by TMA. Two consumer warpgroups\n// (m64 each) run wgmma RS: A = dequantized fragment in registers, B = the activation tile; per k16 step\n// wait<3> / dequant / fence / wgmma / commit (CUTLASS mixed-input RS order: four A register sets in rotation).\n#ifndef RP\n#define RP 0  // w32: W13 rows stored in W2\'s K order at prepare: inter lands at its natural slot, no kperm in the epilogue\n#endif\n#ifndef ES\n#define ES 0  // w32: W13 epilogue: FP32 silu by tanh, one bf16 conversion per 2 elements, stmatrix + 16-B stores\n#endif\n#ifndef EY\n#define EY 0  // w32: W2 epilogue: stmatrix + 16-B stores\n#endif\n#ifndef SF\n#define SF 0  // w32: W13 epilogue: FP32 silu by tanh, same 2-B stores\n#endif\n#ifndef XZ\n#define XZ 0  // w32: xgather zeroes rows [cnt, npad) of each expert in NLOC extra CTAs\n#endif\n#ifndef IZ\n#define IZ 0  // w32: W13 epilogue also writes rows [ntok, rows) of inter (zero when x is)\n#endif\n#ifndef BZ\n#define BZ 0  // w32: the producer zeroes rows [rows, bin) of the first NSL slots of a unit in shared memory\n#endif\n#define HD 4096\n#define NLOC 32\n#define TPU 8\n#define REC 576\n#define WREC (TPU * REC)\n#define NCH 64\n#ifndef FINPDL\n#define FINPDL 1\n#endif\n#ifndef XDIAG\n#define XDIAG 0\n#endif\n#ifndef RPF\n#define RPF 1\n#endif\n#ifndef XPOS\n#define XPOS 1\n#endif\n#ifndef NCW\n#define NCW 8\n#endif\n#ifndef RPW\n#define RPW 1  // m64 blocks per consumer warpgroup: unit = 128 * RPW rows sharing each activation tile\n#endif\n#ifndef TPX\n#define TPX ((RPW == 1 && NCW == 8) ? 128 : 64)  // tokens per pass (accumulators RPW * TPX / 2 per thread)\n#endif\n#define XB (TPX * 128)\n#define XN(n) (C1X ? (n) * 128 : XB)  // w9: x tile stride of an N-token unit\n#define PADB(c) (C1X && (c) <= 64 ? ((c) <= 8 ? 8 : (c) <= 16 ? 16 : (BINX && (c) <= 24) ? 24 : (c) <= 32 ? 32 : (BINX && (c) <= 48) ? 48 : 64) : (((c) + 7) & ~7))\n#ifndef WCH\n#define WCH 4                      // 64-K chunks per slot\n#endif\n#define UBL ((NCW / 8) * RPW)      // 128-row blocks per unit\n#define WSB (WCH * WREC * UBL)\n#define ASB (WCH * XB)\n#define GSB (((ASB + WSB) + 1023) & ~1023)\n#ifndef NSL\n#define NSL (GSB <= 73728 ? 3 : 2)\n#endif\n#define RING (NSL * GSB)\n#define STGB ((ES || EY) ? 8192 : 0)  // w32: 16 warps x 512 B of epilogue stage behind the barriers\n#define DNO (NSL * 8 + STGB)  // w72: unit-done barrier, from `empty`\n#define SMO (RING + 2 * NSL * 8 + STGB + 16)\n#ifndef STGE\n#define STGE 0\n#endif\n#if STGE == 0\n#define STGA (full + 2 * NSL * 8 + wid * 512)\n#elif STGE == 3\n#define STGA ((uint32_t)wid * 512)\n#else\n#define STGA (empty + NSL * 8 + wid * 512)\n#endif\n#define NRB1 (64 / UBL)\n#define NRB2 (32 / UBL)\n#define NTH ((NCW + 1) * 32)\n#define C_W2 32\n#define C_Q 33\n#define C_DONE 34\n#define C_G 35\n#define C_W2E 64  // XFF 3: per-expert W2 arrival counters [64, 96)\n#ifndef XFG\n#define XFG 1\n#endif\n#ifndef XFF\n#define XFF 0\n#endif\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#define TMA 1\n#else\n#define TMA 0\n#endif\n\nstruct P {\n  const uint8_t* w1; const uint8_t* w2; const float* g1; const float* g2;\n  const uint8_t* xg; uint8_t* ig; const int* ids; const float* tw; const float* nw;\n  __nv_bfloat16* y; float* ss; __nv_bfloat16* out; int* ctr;\n  int M, lo; unsigned long long* prof;\n  const __nv_bfloat16* x; uint8_t* xgw; const int* rank;\n#if DD == 3\n#define DTN (MSN == 16 ? 2 : 4)\n#define DTI(n) (MSN == 16 ? ((n) == 64 ? 1 : 0) : ((n) == 64 ? 3 : (n) == 32 ? 2 : (n) == 16 ? 1 : 0))\n  unsigned long long dt[DTN][NSL][16];\n#endif\n};\nstruct Hdr { int g, e, rb, ps, c, ntok, flags, pad; };\n#if HU\n#define RBU(h) ((h).rb)  // w9: header carries rb * UBL + half\n#else\n#define RBU(h) ((h).rb * UBL)\n#endif\nstruct Sm {\n  Hdr hdr[NSL];\n  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], base[NLOC], npad[NLOC];\n  long long xoff[NLOC];\n  int segst[2 * NLOC + 1], segk[2 * NLOC];\n  int nseg, na, ntot, nw2;\n  int wc[NTH / 32][NLOC];\n#if NI\n  P pc;\n#endif\n};\n\n// Fresh per-call metadata, generated once on the same CUDA stream. No weights\n// or input-dependent values survive a graph replay.\nstruct RouteMeta {\n  int cnt[NLOC], off[NLOC], act[NLOC], np[NLOC], npad[NLOC];\n  long long xoff[NLOC];\n  int segst[2 * NLOC + 1], segk[2 * NLOC];\n  int nseg, na, ntot, nw2;\n};\nstatic_assert(sizeof(RouteMeta) <= 8192, "G59 metadata header allocation");\n\n#ifdef PROF\n__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }\n#define PSET(k, v) do { if (lane == 0 && p.prof) p.prof[(blockIdx.x * (NTH / 32) + wid) * 16 + (k)] = (v); } while (0)\n#else\n#define PSET(k, v)\n#endif\n#ifdef PROF\n__device__ unsigned long long g_prof[132 * 128];\n__device__ unsigned long long g_xprof[512 * 4];\n__device__ __forceinline__ unsigned smid_() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }\n#define PB(k, v) do { if (blockIdx.x < 132) g_prof[blockIdx.x * 128 + (k)] = (unsigned long long)(v); } while (0)\n#define XB_(k, v) do { if (blockIdx.x < 512) g_xprof[blockIdx.x * 4 + (k)] = (unsigned long long)(v); } while (0)\n__device__ unsigned long long g_fw[132], g_ep[132];\n#define FW0() const unsigned long long tw0_ = (wid == 0) ? gtime() : 0ull\n#define FW1() do { if (wid == 0 && lane == 0 && blockIdx.x < 132) g_fw[blockIdx.x] += gtime() - tw0_; } while (0)\n#define EPS() do { if (wid == 0 && lane == 0 && blockIdx.x < 132) g_ep[blockIdx.x] = gtime(); } while (0)\n#else\n#define FW0()\n#define FW1()\n#define EPS()\n#endif\n\n__device__ __forceinline__ int kperm(int col) {  // wgmma K order inside each 64-K chunk\n  const int a = col & 63;\n  return (col & ~63) | (((a >> 2) & 3) << 4) | (((a & 3) >> 1) << 3) | ((a >> 4) << 1) | (a & 1);\n}\n__device__ __forceinline__ uint32_t xaddr_of(int pcol, int pos, int npad) {  // byte offset in an expert\'s gathered block\n  const int b = (pcol & 63) * 2;\n  return ((uint32_t)(pcol >> 6) * npad + pos) * 128u + ((((b >> 4) ^ (pos & 7))) << 4) + (b & 15);\n}\n__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(g) : "memory"); }\n__device__ __forceinline__ uint32_t bfma(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }\n__constant__ uint32_t c_k[5] = {8u, 2u, 64u, 32u, 1u << 27};  // opaque multipliers (not constant-folded)\n__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) { uint32_t d; asm("fma.rn.bf16x2 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u)); return d; }\n__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ int ldacq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory"); return v; }\n__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" :: "l"(p), "r"(v) : "memory"); }\n__device__ __forceinline__ uint32_t n8x(uint32_t q) {\n  const uint32_t t = __funnelshift_l(q, q, 4); uint32_t x;\n  asm("lop3.b32 %0, %1, %2, %3, 0xCA;\\n" : "=r"(x) : "r"(0x32233223u), "r"(q), "r"(t));\n  return x;\n}\n__device__ __forceinline__ uint32_t sc2(uint32_t w, uint32_t sel) { return __byte_perm(w, 0, sel) * 16u + 0x77007700u; }\n// Ideas from candidates/top25/decode_research (nvfp4_decode_sm90.cuh db80e7de): one combined scale register, halves\n// broadcast into the HMUL2 operands (exactly sc2(w, 0x4040) / sc2(w, 0x4141)).\n__device__ __forceinline__ uint32_t bc_lo(uint32_t s) { uint32_t d; asm("{\\n.reg .b16 l, h;\\nmov.b32 {l, h}, %1;\\nmov.b32 %0, {l, l};\\n}\\n" : "=r"(d) : "r"(s)); return d; }\n__device__ __forceinline__ uint32_t bc_hi(uint32_t s) { uint32_t d; asm("{\\n.reg .b16 l, h;\\nmov.b32 {l, h}, %1;\\nmov.b32 %0, {h, h};\\n}\\n" : "=r"(d) : "r"(s)); return d; }\n__device__ __forceinline__ void scale_pair(uint32_t s16, uint32_t& sA, uint32_t& sB) {\n  const uint32_t s = __byte_perm(s16, 0, 0x4140) * 16u + 0x77007700u;\n  sA = bc_lo(s); sB = bc_hi(s);\n}\n// Ring slot reuse, proxy rule. Consumers read a slot\'s weights (LDS) and, in unit_ms, its x (LDSM) with generic loads, then the async\n// proxy overwrites the slot. Order for one slot: generic reads -> every lane\'s arrive on empty[s] (release) -> the producer\'s try_wait\n// (acquire) -> ring_fence -> cp.async.bulk. The two ends use different proxies, so a proxy fence between them is what makes this order\n// legal (CCCL for_each_canceled: "generic->async release + acquire synchronization of prior reads"; CUTLASS\'s epilogue and FMHA\'s\n// circular buffer fence the same pair on the reader). Without it no stale value was ever seen, but that is the machine\'s behaviour,\n// not a guarantee: on the wgmma paths every LDS value is consumed before its slot\'s arrive, while unit_ms\'s last x load can still be\n// in flight at its arrive, because ptxas keeps the issue order of the two and nothing more. The landing direction needs no such fence:\n// complete_tx -> try_wait (acquire), then LDS, as CUTLASS\'s epilogue reads. wgmma\'s reads of x share the async proxy.\n// Issued by the producer warp behind the empty wait: no access through `sm`, nothing else in that branch or any loop changes.\n__device__ __forceinline__ void ring_fence() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\n__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n)); }\n__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void cpa_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {\n#if TMA\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#else\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#endif\n}\n__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];\\n" : "=r"(v) : "r"(a)); return v; }\n__device__ __forceinline__ uint32_t lds16(uint32_t a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];\\n" : "=h"(v) : "r"(a)); return v; }\n__device__ __forceinline__ uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }\n\n#if TMA\n__device__ __forceinline__ void expect_tx(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"(n) : "memory"); }\n__device__ __forceinline__ void bulk_ef(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {  // WS-TOP25 WEF\n  uint64_t pol;\n  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pol));\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void bulk_el(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {  // WS-TOP25 AEL\n  uint64_t pol;\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(pol));\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void bulk_pw(uint32_t dst, const void* src, uint32_t bar, uint64_t pol) {  // w9 PFAST: one slot\'s weights, immediate size\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(dst), "l"(src), "n"(WSB), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void bulk_pn(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"\n               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) {  // K-major SW128: LBO 16, SBO 1024\n  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" :: "n"(K) : "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd);\ntemplate <int N> __device__ __forceinline__ void fence_acc(float* d);\ntemplate <> __device__ __forceinline__ void wg_rs<8>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %9, 0;\\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<8>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 4; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rs<16>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %13, 0;\\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<16>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 8; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rs<32>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %21, 0;\\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<32>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 16; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rs<64>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<64>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rs<128>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<128>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rs<256>(float* d, const uint32_t* a, uint64_t db, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %133, 0;\\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<256>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 128; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\n\ntemplate <int N> __device__ __forceinline__ void wg_rsl(float* d, const uint32_t* a, uint32_t dl, int sd);\ntemplate <> __device__ __forceinline__ void wg_rsl<8>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %9, 0;\\ncvt.u64.u32 dd, %8;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<16>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %13, 0;\\ncvt.u64.u32 dd, %12;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<32>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %21, 0;\\ncvt.u64.u32 dd, %20;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<64>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %37, 0;\\ncvt.u64.u32 dd, %36;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<128>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %69, 0;\\ncvt.u64.u32 dd, %68;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<256>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %133, 0;\\ncvt.u64.u32 dd, %132;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\n\n#if BINX\ntemplate <> __device__ __forceinline__ void wg_rsl<24>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %17, 0;\\ncvt.u64.u32 dd, %16;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<24>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 12; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <> __device__ __forceinline__ void wg_rsl<48>(float* d, const uint32_t* a, uint32_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\n.reg .b64 dd;\\nsetp.ne.b32 p, %29, 0;\\ncvt.u64.u32 dd, %28;\\nor.b64 dd, dd, 0x4000004000000000;\\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, dd, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void fence_acc<48>(float* d) {\n#pragma unroll\n  for (int i = 0; i < 24; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\n#endif\ntemplate <int N> __device__ __forceinline__ void wg_rd(float* d, const uint32_t* a, uint64_t dl, int sd);\ntemplate <> __device__ __forceinline__ void wg_rd<8>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %9, 0;\\nwgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rd<16>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %13, 0;\\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rd<32>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %21, 0;\\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rd<64>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %37, 0;\\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rd<128>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %69, 0;\\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\ntemplate <> __device__ __forceinline__ void wg_rd<256>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %133, 0;\\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, {%128,%129,%130,%131}, %132, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\n#if BINX\ntemplate <> __device__ __forceinline__ void wg_rd<24>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %17, 0;\\nwgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\n#endif\n#if BINX\ntemplate <> __device__ __forceinline__ void wg_rd<48>(float* d, const uint32_t* a, uint64_t dl, int sd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %29, 0;\\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\\n}\\n"\n    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(dl), "r"(sd));\n}\n#endif\n__device__ __forceinline__ void ddr(uint64_t& dd, uint32_t st) { asm volatile("{\\n.reg .b32 l_, h_;\\nmov.b64 {l_, h_}, %0;\\nadd.u32 l_, l_, %1;\\nmov.b64 %0, {l_, h_};\\n}\\n" : "+l"(dd) : "r"(st)); }\ntemplate <int K> __device__ __forceinline__ void dda(uint64_t& dd) { asm volatile("{\\n.reg .b32 l_, h_;\\nmov.b64 {l_, h_}, %0;\\nadd.u32 l_, l_, %1;\\nmov.b64 %0, {l_, h_};\\n}\\n" : "+l"(dd) : "n"(K)); }\n#else\ntemplate <int N> __device__ __forceinline__ void wg_rd(float*, const uint32_t*, uint64_t, int) {}\ntemplate <int K> __device__ __forceinline__ void dda(uint64_t&) {}\n__device__ __forceinline__ void ddr(uint64_t&, uint32_t) {}\n// sm_80/86 emulation: each warp runs mma.sync for its 16 rows on the same swizzled B tile\n__device__ __forceinline__ uint64_t gdesc(uint32_t saddr) { return saddr; }\n__device__ __forceinline__ void wg_fence() {}\n__device__ __forceinline__ void wg_commit() {}\ntemplate <int K> __device__ __forceinline__ void wg_wait() {}\ntemplate <int N> __device__ __forceinline__ void fence_acc(float* d) {}\ntemplate <int N> __device__ __forceinline__ void wg_rs(float* d, const uint32_t* a, uint64_t db, int sd) {\n  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const uint32_t baddr = (uint32_t)db, atom = baddr & ~127u, kc = (baddr & 127u) >> 4;\n  if (!sd) {\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) d[i] = 0.f;\n  }\n#pragma unroll\n  for (int i = 0; i < N / 8; i++) {\n    const int row = i * 8 + g;\n    const uint32_t rb = atom + row * 128;\n    mma(d + i * 4, a[0], a[1], a[2], a[3], lds32(rb + ((kc ^ (row & 7)) << 4) + t * 4), lds32(rb + (((kc + 1) ^ (row & 7)) << 4) + t * 4));\n  }\n}\n#endif\n\n// gather: route i of a local expert e -> row pos(i) of e\'s block, K in the wgmma order, 16-B chunks swizzled\n\n// routing metadata in shared memory (sm fields, lid, posi); ends with a CTA barrier\n__device__ __forceinline__ void route_core(const int* ids, int M, int lo, Sm* sm, uint8_t* lid, uint16_t* posi, int* local_ids) {\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;\n  if (tid < NLOC) sm->base[tid] = 0;\n  // Every output slot is written on this call, including nonlocal slots.\n  for (int i = tid; i < R; i += NTH) {\n    unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n    lid[i] = e < NLOC ? e : 0xff;\n    if (local_ids) local_ids[i] = e < NLOC ? (int)e : -1;\n  }\n  __syncthreads();\n  const unsigned ltm = (1u << lane) - 1;\n#if RPF\n  {  // WS-MOE2: per-warp contiguous route blocks, running per-expert ranks, one cross-warp prefix (same posi values)\n    constexpr int NW = NTH / 32;\n    const int B = ((R + NW * 32 - 1) / (NW * 32)) * 32;\n    if (lane < NLOC) sm->wc[wid][lane] = 0;\n    __syncwarp();\n    for (int s0 = 0; s0 < B; s0 += 32) {\n      const int i = wid * B + s0 + lane;\n      const int e = i < R ? lid[i] : 0xff;\n      const unsigned m = __match_any_sync(0xffffffffu, e);\n      const int rb = e < NLOC ? sm->wc[wid][e] : 0;\n      __syncwarp();\n      if (e < NLOC) { posi[i] = (uint16_t)(rb + __popc(m & ltm)); if ((m & ltm) == 0) sm->wc[wid][e] = rb + __popc(m); }\n      __syncwarp();\n    }\n    __syncthreads();\n    if (tid < NLOC) { int s = 0; for (int w = 0; w < NW; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; } sm->base[tid] = s; }\n    __syncthreads();\n    for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) posi[i] = (uint16_t)(posi[i] + sm->wc[i / B][e]); }\n  }\n#else\n  for (int c0 = 0; c0 < R; c0 += NTH) {  // stable per-expert lists (route order), identical in every CTA and in xgather\n    const int i = c0 + tid;\n    const int e = i < R ? lid[i] : 0xff;\n    const unsigned m = __match_any_sync(0xffffffffu, e);\n    sm->wc[wid][lane] = 0;\n    __syncwarp();\n    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);\n    __syncthreads();\n    if (tid < NLOC) { int s = sm->base[tid];\n      for (int w = 0; w < NTH / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }\n      sm->base[tid] = s; }\n    __syncthreads();\n    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);\n    __syncthreads();\n  }\n#endif\n  if (wid == 0) {\n    const int c = sm->base[lane];\n    int v = c;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }\n    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TPX - 1) / TPX;\n    const int pd = PADB(c);\n    int vp = pd;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, vp, o); if (lane >= o) vp += n; }\n    sm->npad[lane] = pd; sm->xoff[lane] = (long long)(vp - pd) * NCH * 128;\n    int rk = 0;\n#pragma unroll\n    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }\n    if (c > 0) sm->act[rk] = lane;\n    const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n    int w2 = c > 0 ? NRB2 * ((c + TPX - 1) / TPX) * NCW : 0;\n#pragma unroll\n    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n    __syncwarp();\n#if RPF\n    {  // warp-parallel segment prefix: all W13 units (heaviest expert first), then all W2 units\n      const int na = __popc(am);\n      const int npa = lane < na ? sm->np[sm->act[lane]] : 0;\n      const int s1 = NRB1 * npa, s2 = NRB2 * npa;\n      int i1 = s1, i2 = s2;\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) {\n        const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);\n        if (lane >= o) { i1 += n1; i2 += n2; }\n      }\n      const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);\n      if (lane < na) { sm->segst[lane] = i1 - s1; sm->segk[lane] = lane; sm->segst[na + lane] = t1 + i2 - s2; sm->segk[na + lane] = 64 + lane; }\n      if (lane == 0) { sm->segst[2 * na] = t1 + t2; sm->nseg = 2 * na; sm->ntot = t1 + t2; sm->na = na; sm->nw2 = w2; }\n    }\n#else\n    if (lane == 0) {\n      const int na = __popc(am);\n      int ns = 0, uu = 0;\n      for (int g = 0; g < 2; g++)  // all W13 units (heaviest expert first), then all W2 units\n        for (int a = 0; a < na; a++) { sm->segst[ns] = uu; sm->segk[ns] = g * 64 + a; uu += (g ? NRB2 : NRB1) * sm->np[sm->act[a]]; ns++; }\n      sm->segst[ns] = uu; sm->nseg = ns; sm->ntot = uu; sm->na = na; sm->nw2 = w2;\n    }\n#endif\n  }\n  __syncthreads();\n}\n\n__device__ __forceinline__ void route_prep(const int* ids, int M, int lo, uint8_t* out, int* local_ids) {\n  extern __shared__ __align__(16) uint8_t scratch[];\n  Sm* sm = (Sm*)scratch;\n  const int tid = threadIdx.x, R = M * 8;\n  uint8_t* lid = (uint8_t*)(sm + 1);\n  uint16_t* posi = (uint16_t*)(lid + R);\n  RouteMeta* dst = (RouteMeta*)out;\n  uint16_t* list = (uint16_t*)(dst + 1);\n  uint16_t* positions = list + R;\n  route_core(ids, M, lo, sm, lid, posi, local_ids);\n  for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) { list[sm->off[e] + posi[i]] = i; positions[i] = posi[i]; } }\n  __syncthreads();\n  if (tid < NLOC) {\n    dst->cnt[tid] = sm->cnt[tid]; dst->off[tid] = sm->off[tid];\n    dst->np[tid] = sm->np[tid]; dst->npad[tid] = sm->npad[tid];\n    dst->xoff[tid] = sm->xoff[tid];\n    if (tid < sm->na) dst->act[tid] = sm->act[tid];\n  }\n  if (tid <= sm->nseg) dst->segst[tid] = sm->segst[tid];\n  if (tid < sm->nseg) dst->segk[tid] = sm->segk[tid];\n  if (tid == 0) { dst->nseg = sm->nseg; dst->na = sm->na; dst->ntot = sm->ntot; dst->nw2 = sm->nw2; }\n}\n\n__global__ void __launch_bounds__(NTH, 1) xgather(const __nv_bfloat16* x, const int* ids, int M, const int* rank, uint8_t* xg, uint8_t* metadata, int* local_ids, int* ctr) {\n#if XPDL\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // let moe_x CTAs launch as SMs free up\n#endif\n#ifdef PROF\n  if (threadIdx.x == 0) { XB_(0, gtime()); XB_(3, smid_()); }\n#endif\n  const int lo = rank[0];  // fresh device value on each graph replay\n  // WS-MOEC: fresh moe_x counters, written before the later same-stream moe_x launch (replaces a memset node).\n  if (blockIdx.x == 0 && threadIdx.x < (XFF == 3 ? 96 : 64)) ctr[threadIdx.x] = 0;\n  // CTA zero prepares fresh metadata for the later same-stream expert kernel.\n  // Other CTAs use the original independent gather; nobody waits on CTA zero.\n#if XDIAG == 1\n  if (blockIdx.x != 0) return;\n#endif\n  if (!XMD && blockIdx.x == 0) {\n#if XDIAG != 2\n    route_prep(ids, M, lo, metadata, local_ids);\n#endif\n    __syncthreads();  // CTA zero\'s own metadata consumers follow its writers\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, R = M * 8;\n  const RouteMeta* meta = (const RouteMeta*)metadata;\n  const uint16_t* positions = (const uint16_t*)(meta + 1) + R;\n  if (wid >= 8) return;\n  const int i = blockIdx.x * 8 + wid;\n  if (i >= R) return;\n  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n  if (e >= NLOC) return;\n  const int pos = positions[i];\n  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);\n  uint8_t* dst = xg + meta->xoff[e];\n  const int npad = meta->npad[e];\n  {\n    const int npd = npad;\n    const uint4* src4 = (const uint4*)src;\n#pragma unroll 4\n    for (int q = lane; q < HD / 8; q += 32) {\n      const uint4 v = __ldg(src4 + q);\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;\n    }\n  }\n  } else {\n  __shared__ int cnt[NLOC];\n  __shared__ long long xo[NLOC];\n  __shared__ int npad[NLOC];\n#if XMD\n  __shared__ int offs[NLOC], actS[NLOC];\n#endif\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;\n#if XPOS\n  // WS-MOE2: local expert ids staged in shared memory (byte per route, padded to 128); warp-parallel prefix;\n  // route position = byte-compare count over the staged ids (same values as the global ballot loop).\n  extern __shared__ __align__(16) uint8_t lidx[];\n  const int Rp = (R + 127) & ~127;\n  if (tid < NLOC) cnt[tid] = 0;\n  __syncthreads();\n  for (int i = tid; i < Rp; i += NTH) {\n    const unsigned e = i < R ? (((unsigned)ids[i] - (unsigned)lo) & 255u) : 255u;\n    lidx[i] = e < NLOC ? (uint8_t)e : (uint8_t)0xff;\n    if (e < NLOC) atomicAdd(&cnt[e], 1);\n  }\n  __syncthreads();\n  if (wid == 0) {\n    const int pd = (cnt[lane] + 7) & ~7;\n    int v = pd;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }\n    npad[lane] = pd; xo[lane] = (long long)(v - pd) * NCH * 128;\n#if XMD\n    {  // same values as route_core\'s warp-0 section (the counts are identical)\n      const int c = cnt[lane];\n      int vc = c;\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, vc, o); if (lane >= o) vc += n; }\n      offs[lane] = vc - c;\n      if (blockIdx.x == 0) {\n        RouteMeta* dm = (RouteMeta*)metadata;\n        const int npl = (c + TPX - 1) / TPX;\n        dm->cnt[lane] = c; dm->off[lane] = vc - c; dm->np[lane] = npl; dm->npad[lane] = pd; dm->xoff[lane] = (long long)(v - pd) * NCH * 128;\n        int rk = 0;\n#pragma unroll\n        for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }\n#if ZZ\n        const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n        { const int na_ = __popc(am); if (c > 0) actS[ZPOS(rk, na_)] = lane; }\n#else\n        if (c > 0) actS[rk] = lane;\n        const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n#endif\n        int w2 = c > 0 ? NRB2 * npl * NCW : 0;\n#pragma unroll\n        for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n        __syncwarp();\n        const int na = __popc(am);\n        const int ea = lane < na ? actS[lane] : 0;\n        const int npe = __shfl_sync(0xffffffffu, npl, ea);\n        const int npa = lane < na ? npe : 0;\n        const int s1 = NRB1 * npa, s2 = NRB2 * npa;\n        int i1 = s1, i2 = s2;\n#pragma unroll\n        for (int o = 1; o < 32; o <<= 1) {\n          const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);\n          if (lane >= o) { i1 += n1; i2 += n2; }\n        }\n        const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);\n        if (lane < na) { dm->act[lane] = ea; dm->segst[lane] = i1 - s1; dm->segk[lane] = lane; dm->segst[na + lane] = t1 + i2 - s2; dm->segk[na + lane] = 64 + lane; }\n        if (lane == 0) { dm->segst[2 * na] = t1 + t2; dm->nseg = 2 * na; dm->ntot = t1 + t2; dm->na = na; dm->nw2 = w2; }\n      }\n    }\n#endif\n  }\n  __syncthreads();\n#ifdef PROF\n  if (tid == 0) XB_(1, gtime());\n#endif\n#if XZ\n  { const int e_ = blockIdx.x - (gridDim.x - NLOC);\n    if (e_ >= 0) {\n      const int np_ = npad[e_], pr_ = cnt[e_] + wid;\n      if (wid < 8 && pr_ < np_) {\n        uint8_t* d_ = xg + xo[e_];\n#pragma unroll\n        for (int k = 0; k < HD / 256; k++) *(uint4*)(d_ + xaddr_of((lane + 32 * k) * 8, pr_, np_)) = make_uint4(0u, 0u, 0u, 0u);\n      }\n      return;\n    }\n  }\n#endif\n  if (wid >= 8) return;\n#if EW\n  for (int i = blockIdx.x * 8 + wid; i < R; i += gridDim.x * 8) {\n#else\n  const int i = blockIdx.x * 8 + wid;\n  if (i >= R) return;\n#endif\n  const unsigned e = lidx[i];\n#if XMD\n  if (lane == 0) local_ids[i] = e < NLOC ? (int)e : -1;\n#endif\n#if EW\n  if (e >= NLOC) continue;\n#else\n  if (e >= NLOC) return;\n#endif\n  const uint32_t ee = e * 0x01010101u;\n  int pc = 0;\n  for (int j0 = 0; j0 < i; j0 += 128) {\n    const int j = j0 + lane * 4;\n    uint32_t eq = __vcmpeq4(*(const uint32_t*)(lidx + j), ee);\n    const int lim = i - j;\n    if (lim < 4) eq = lim <= 0 ? 0u : (eq & ((1u << (8 * lim)) - 1u));\n    pc += __popc(eq) >> 3;\n  }\n  const int pos = __reduce_add_sync(0xffffffffu, pc);\n#if XMD\n  if (lane == 0) {\n    uint16_t* mlist = (uint16_t*)((RouteMeta*)metadata + 1);\n    mlist[offs[e] + pos] = (uint16_t)i; mlist[R + i] = (uint16_t)pos;\n  }\n#endif\n#else\n  if (tid < NLOC) cnt[tid] = 0;\n  __syncthreads();\n  for (int i = tid; i < R; i += NTH) { const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u; if (e < NLOC) atomicAdd(&cnt[e], 1); }\n  __syncthreads();\n  if (tid == 0) { long long o = 0; for (int e = 0; e < NLOC; e++) { npad[e] = (cnt[e] + 7) & ~7; xo[e] = o; o += (long long)npad[e] * NCH * 128; } }\n  __syncthreads();\n  if (wid >= 8) return;\n  const int i = blockIdx.x * 8 + wid;\n  if (i >= R) return;\n  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n  if (e >= NLOC) return;\n  int pos = 0;\n  for (int j0 = 0; j0 < i; j0 += 32) {\n    const int j = j0 + lane;\n    const bool m = j < i && (((unsigned)ids[j] - (unsigned)lo) & 255u) == e;\n    pos += __popc(__ballot_sync(0xffffffffu, m));\n  }\n#endif\n  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);\n  uint8_t* dst = xg + xo[e];\n  {\n    const int npd = npad[e];\n    const uint4* src4 = (const uint4*)src;\n#if XL16\n    uint4 vv[HD / 256];\n#pragma unroll\n    for (int k = 0; k < HD / 256; k++) vv[k] = __ldg(src4 + lane + 32 * k);\n#pragma unroll\n    for (int k = 0; k < HD / 256; k++) {\n      const int q = lane + 32 * k;\n      const uint4 v = vv[k];\n#else\n#pragma unroll 4\n    for (int q = lane; q < HD / 8; q += 32) {\n      const uint4 v = __ldg(src4 + q);\n#endif\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;\n    }\n  }\n#if EW\n  }\n#endif\n#ifdef PROF\n  if (lane == 0 && blockIdx.x < 512) atomicMax(&g_xprof[blockIdx.x * 4 + 2], gtime());\n#endif\n  }\n}\n\n// routing metadata in shared memory (sm fields, lid, posi); ends with a CTA barrier\n__device__ __forceinline__ void route_core_512(const int* ids, int M, int lo, Sm* sm, uint8_t* lid, uint16_t* posi, int* local_ids) {\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;\n  if (tid < NLOC) sm->base[tid] = 0;\n  // Every output slot is written on this call, including nonlocal slots.\n  for (int i = tid; i < R; i += 512) {\n    unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n    lid[i] = e < NLOC ? e : 0xff;\n    if (local_ids) local_ids[i] = e < NLOC ? (int)e : -1;\n  }\n  __syncthreads();\n  const unsigned ltm = (1u << lane) - 1;\n#if RPF\n  {  // WS-MOE2: per-warp contiguous route blocks, running per-expert ranks, one cross-warp prefix (same posi values)\n    constexpr int NW = 512 / 32;\n    const int B = ((R + NW * 32 - 1) / (NW * 32)) * 32;\n    if (lane < NLOC) sm->wc[wid][lane] = 0;\n    __syncwarp();\n    for (int s0 = 0; s0 < B; s0 += 32) {\n      const int i = wid * B + s0 + lane;\n      const int e = i < R ? lid[i] : 0xff;\n      const unsigned m = __match_any_sync(0xffffffffu, e);\n      const int rb = e < NLOC ? sm->wc[wid][e] : 0;\n      __syncwarp();\n      if (e < NLOC) { posi[i] = (uint16_t)(rb + __popc(m & ltm)); if ((m & ltm) == 0) sm->wc[wid][e] = rb + __popc(m); }\n      __syncwarp();\n    }\n    __syncthreads();\n    if (tid < NLOC) { int s = 0; for (int w = 0; w < NW; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; } sm->base[tid] = s; }\n    __syncthreads();\n    for (int i = tid; i < R; i += 512) { const int e = lid[i]; if (e < NLOC) posi[i] = (uint16_t)(posi[i] + sm->wc[i / B][e]); }\n  }\n#else\n  for (int c0 = 0; c0 < R; c0 += 512) {  // stable per-expert lists (route order), identical in every CTA and in xgather_512\n    const int i = c0 + tid;\n    const int e = i < R ? lid[i] : 0xff;\n    const unsigned m = __match_any_sync(0xffffffffu, e);\n    sm->wc[wid][lane] = 0;\n    __syncwarp();\n    if (e < NLOC && (m & ltm) == 0) sm->wc[wid][e] = __popc(m);\n    __syncthreads();\n    if (tid < NLOC) { int s = sm->base[tid];\n      for (int w = 0; w < 512 / 32; w++) { const int v = sm->wc[w][tid]; sm->wc[w][tid] = s; s += v; }\n      sm->base[tid] = s; }\n    __syncthreads();\n    if (e < NLOC) posi[i] = sm->wc[wid][e] + __popc(m & ltm);\n    __syncthreads();\n  }\n#endif\n  if (wid == 0) {\n    const int c = sm->base[lane];\n    int v = c;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }\n    sm->cnt[lane] = c; sm->off[lane] = v - c; sm->np[lane] = (c + TPX - 1) / TPX;\n    const int pd = PADB(c);\n    int vp = pd;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, vp, o); if (lane >= o) vp += n; }\n    sm->npad[lane] = pd; sm->xoff[lane] = (long long)(vp - pd) * NCH * 128;\n    int rk = 0;\n#pragma unroll\n    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }\n    if (c > 0) sm->act[rk] = lane;\n    const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n    int w2 = c > 0 ? NRB2 * ((c + TPX - 1) / TPX) * NCW : 0;\n#pragma unroll\n    for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n    __syncwarp();\n#if RPF\n    {  // warp-parallel segment prefix: all W13 units (heaviest expert first), then all W2 units\n      const int na = __popc(am);\n      const int npa = lane < na ? sm->np[sm->act[lane]] : 0;\n      const int s1 = NRB1 * npa, s2 = NRB2 * npa;\n      int i1 = s1, i2 = s2;\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) {\n        const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);\n        if (lane >= o) { i1 += n1; i2 += n2; }\n      }\n      const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);\n      if (lane < na) { sm->segst[lane] = i1 - s1; sm->segk[lane] = lane; sm->segst[na + lane] = t1 + i2 - s2; sm->segk[na + lane] = 64 + lane; }\n      if (lane == 0) { sm->segst[2 * na] = t1 + t2; sm->nseg = 2 * na; sm->ntot = t1 + t2; sm->na = na; sm->nw2 = w2; }\n    }\n#else\n    if (lane == 0) {\n      const int na = __popc(am);\n      int ns = 0, uu = 0;\n      for (int g = 0; g < 2; g++)  // all W13 units (heaviest expert first), then all W2 units\n        for (int a = 0; a < na; a++) { sm->segst[ns] = uu; sm->segk[ns] = g * 64 + a; uu += (g ? NRB2 : NRB1) * sm->np[sm->act[a]]; ns++; }\n      sm->segst[ns] = uu; sm->nseg = ns; sm->ntot = uu; sm->na = na; sm->nw2 = w2;\n    }\n#endif\n  }\n  __syncthreads();\n}\n\n__device__ __forceinline__ void route_prep_512(const int* ids, int M, int lo, uint8_t* out, int* local_ids) {\n  extern __shared__ __align__(16) uint8_t scratch[];\n  Sm* sm = (Sm*)scratch;\n  const int tid = threadIdx.x, R = M * 8;\n  uint8_t* lid = (uint8_t*)(sm + 1);\n  uint16_t* posi = (uint16_t*)(lid + R);\n  RouteMeta* dst = (RouteMeta*)out;\n  uint16_t* list = (uint16_t*)(dst + 1);\n  uint16_t* positions = list + R;\n  route_core_512(ids, M, lo, sm, lid, posi, local_ids);\n  for (int i = tid; i < R; i += 512) { const int e = lid[i]; if (e < NLOC) { list[sm->off[e] + posi[i]] = i; positions[i] = posi[i]; } }\n  __syncthreads();\n  if (tid < NLOC) {\n    dst->cnt[tid] = sm->cnt[tid]; dst->off[tid] = sm->off[tid];\n    dst->np[tid] = sm->np[tid]; dst->npad[tid] = sm->npad[tid];\n    dst->xoff[tid] = sm->xoff[tid];\n    if (tid < sm->na) dst->act[tid] = sm->act[tid];\n  }\n  if (tid <= sm->nseg) dst->segst[tid] = sm->segst[tid];\n  if (tid < sm->nseg) dst->segk[tid] = sm->segk[tid];\n  if (tid == 0) { dst->nseg = sm->nseg; dst->na = sm->na; dst->ntot = sm->ntot; dst->nw2 = sm->nw2; }\n}\n\n__global__ void __launch_bounds__(512, 1) xgather_512(const __nv_bfloat16* x, const int* ids, int M, const int* rank, uint8_t* xg, uint8_t* metadata, int* local_ids, int* ctr) {\n#if XPDL\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // let moe_x CTAs launch as SMs free up\n#endif\n#ifdef PROF\n  if (threadIdx.x == 0) { XB_(0, gtime()); XB_(3, smid_()); }\n#endif\n  const int lo = rank[0];  // fresh device value on each graph replay\n  // WS-MOEC: fresh moe_x counters, written before the later same-stream moe_x launch (replaces a memset node).\n  if (blockIdx.x == 0 && threadIdx.x < (XFF == 3 ? 96 : 64)) ctr[threadIdx.x] = 0;\n  // CTA zero prepares fresh metadata for the later same-stream expert kernel.\n  // Other CTAs use the original independent gather; nobody waits on CTA zero.\n#if XDIAG == 1\n  if (blockIdx.x != 0) return;\n#endif\n  if (!XMD && blockIdx.x == 0) {\n#if XDIAG != 2\n    route_prep_512(ids, M, lo, metadata, local_ids);\n#endif\n    __syncthreads();  // CTA zero\'s own metadata consumers follow its writers\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, R = M * 8;\n  const RouteMeta* meta = (const RouteMeta*)metadata;\n  const uint16_t* positions = (const uint16_t*)(meta + 1) + R;\n  if (wid >= 16) return;\n  const int i = blockIdx.x * 16 + wid;\n  if (i >= R) return;\n  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n  if (e >= NLOC) return;\n  const int pos = positions[i];\n  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);\n  uint8_t* dst = xg + meta->xoff[e];\n  const int npad = meta->npad[e];\n  {\n    const int npd = npad;\n    const uint4* src4 = (const uint4*)src;\n#pragma unroll 4\n    for (int q = lane; q < HD / 8; q += 32) {\n      const uint4 v = __ldg(src4 + q);\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;\n    }\n  }\n  } else {\n  __shared__ int cnt[NLOC];\n  __shared__ long long xo[NLOC];\n  __shared__ int npad[NLOC];\n#if XMD\n  __shared__ int offs[NLOC], actS[NLOC];\n#endif\n  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, R = M * 8;\n#if XPOS\n  // WS-MOE2: local expert ids staged in shared memory (byte per route, padded to 128); warp-parallel prefix;\n  // route position = byte-compare count over the staged ids (same values as the global ballot loop).\n  extern __shared__ __align__(16) uint8_t lidx[];\n  const int Rp = (R + 127) & ~127;\n  if (tid < NLOC) cnt[tid] = 0;\n  __syncthreads();\n  for (int i = tid; i < Rp; i += 512) {\n    const unsigned e = i < R ? (((unsigned)ids[i] - (unsigned)lo) & 255u) : 255u;\n    lidx[i] = e < NLOC ? (uint8_t)e : (uint8_t)0xff;\n    if (e < NLOC) atomicAdd(&cnt[e], 1);\n  }\n  __syncthreads();\n  if (wid == 0) {\n    const int pd = (cnt[lane] + 7) & ~7;\n    int v = pd;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }\n    npad[lane] = pd; xo[lane] = (long long)(v - pd) * NCH * 128;\n#if XMD\n    {  // same values as route_core\'s warp-0 section (the counts are identical)\n      const int c = cnt[lane];\n      int vc = c;\n#pragma unroll\n      for (int o = 1; o < 32; o <<= 1) { const int n = __shfl_up_sync(0xffffffffu, vc, o); if (lane >= o) vc += n; }\n      offs[lane] = vc - c;\n      if (blockIdx.x == 0) {\n        RouteMeta* dm = (RouteMeta*)metadata;\n        const int npl = (c + TPX - 1) / TPX;\n        dm->cnt[lane] = c; dm->off[lane] = vc - c; dm->np[lane] = npl; dm->npad[lane] = pd; dm->xoff[lane] = (long long)(v - pd) * NCH * 128;\n        int rk = 0;\n#pragma unroll\n        for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }\n#if ZZ\n        const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n        { const int na_ = __popc(am); if (c > 0) actS[ZPOS(rk, na_)] = lane; }\n#else\n        if (c > 0) actS[rk] = lane;\n        const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n#endif\n        int w2 = c > 0 ? NRB2 * npl * NCW : 0;\n#pragma unroll\n        for (int o = 16; o; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n        __syncwarp();\n        const int na = __popc(am);\n        const int ea = lane < na ? actS[lane] : 0;\n        const int npe = __shfl_sync(0xffffffffu, npl, ea);\n        const int npa = lane < na ? npe : 0;\n        const int s1 = NRB1 * npa, s2 = NRB2 * npa;\n        int i1 = s1, i2 = s2;\n#pragma unroll\n        for (int o = 1; o < 32; o <<= 1) {\n          const int n1 = __shfl_up_sync(0xffffffffu, i1, o), n2 = __shfl_up_sync(0xffffffffu, i2, o);\n          if (lane >= o) { i1 += n1; i2 += n2; }\n        }\n        const int t1 = __shfl_sync(0xffffffffu, i1, 31), t2 = __shfl_sync(0xffffffffu, i2, 31);\n        if (lane < na) { dm->act[lane] = ea; dm->segst[lane] = i1 - s1; dm->segk[lane] = lane; dm->segst[na + lane] = t1 + i2 - s2; dm->segk[na + lane] = 64 + lane; }\n        if (lane == 0) { dm->segst[2 * na] = t1 + t2; dm->nseg = 2 * na; dm->ntot = t1 + t2; dm->na = na; dm->nw2 = w2; }\n      }\n    }\n#endif\n  }\n  __syncthreads();\n#ifdef PROF\n  if (tid == 0) XB_(1, gtime());\n#endif\n#if XZ\n  { const int e_ = blockIdx.x - (gridDim.x - NLOC);\n    if (e_ >= 0) {\n      const int np_ = npad[e_], pr_ = cnt[e_] + wid;\n      if (wid < 8 && pr_ < np_) {\n        uint8_t* d_ = xg + xo[e_];\n#pragma unroll\n        for (int k = 0; k < HD / 256; k++) *(uint4*)(d_ + xaddr_of((lane + 32 * k) * 8, pr_, np_)) = make_uint4(0u, 0u, 0u, 0u);\n      }\n      return;\n    }\n  }\n#endif\n  if (wid >= 16) return;\n#if EW\n  for (int i = blockIdx.x * 16 + wid; i < R; i += gridDim.x * 16) {\n#else\n  const int i = blockIdx.x * 16 + wid;\n  if (i >= R) return;\n#endif\n  const unsigned e = lidx[i];\n#if XMD\n  if (lane == 0) local_ids[i] = e < NLOC ? (int)e : -1;\n#endif\n#if EW\n  if (e >= NLOC) continue;\n#else\n  if (e >= NLOC) return;\n#endif\n  const uint32_t ee = e * 0x01010101u;\n  int pc = 0;\n  for (int j0 = 0; j0 < i; j0 += 128) {\n    const int j = j0 + lane * 4;\n    uint32_t eq = __vcmpeq4(*(const uint32_t*)(lidx + j), ee);\n    const int lim = i - j;\n    if (lim < 4) eq = lim <= 0 ? 0u : (eq & ((1u << (8 * lim)) - 1u));\n    pc += __popc(eq) >> 3;\n  }\n  const int pos = __reduce_add_sync(0xffffffffu, pc);\n#if XMD\n  if (lane == 0) {\n    uint16_t* mlist = (uint16_t*)((RouteMeta*)metadata + 1);\n    mlist[offs[e] + pos] = (uint16_t)i; mlist[R + i] = (uint16_t)pos;\n  }\n#endif\n#else\n  if (tid < NLOC) cnt[tid] = 0;\n  __syncthreads();\n  for (int i = tid; i < R; i += 512) { const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u; if (e < NLOC) atomicAdd(&cnt[e], 1); }\n  __syncthreads();\n  if (tid == 0) { long long o = 0; for (int e = 0; e < NLOC; e++) { npad[e] = (cnt[e] + 7) & ~7; xo[e] = o; o += (long long)npad[e] * NCH * 128; } }\n  __syncthreads();\n  if (wid >= 16) return;\n  const int i = blockIdx.x * 16 + wid;\n  if (i >= R) return;\n  const unsigned e = ((unsigned)ids[i] - (unsigned)lo) & 255u;\n  if (e >= NLOC) return;\n  int pos = 0;\n  for (int j0 = 0; j0 < i; j0 += 32) {\n    const int j = j0 + lane;\n    const bool m = j < i && (((unsigned)ids[j] - (unsigned)lo) & 255u) == e;\n    pos += __popc(__ballot_sync(0xffffffffu, m));\n  }\n#endif\n  const uint32_t* src = (const uint32_t*)(x + (size_t)(i >> 3) * HD);\n  uint8_t* dst = xg + xo[e];\n  {\n    const int npd = npad[e];\n    const uint4* src4 = (const uint4*)src;\n#if XL16\n    uint4 vv[HD / 256];\n#pragma unroll\n    for (int k = 0; k < HD / 256; k++) vv[k] = __ldg(src4 + lane + 32 * k);\n#pragma unroll\n    for (int k = 0; k < HD / 256; k++) {\n      const int q = lane + 32 * k;\n      const uint4 v = vv[k];\n#else\n#pragma unroll 4\n    for (int q = lane; q < HD / 8; q += 32) {\n      const uint4 v = __ldg(src4 + q);\n#endif\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;\n      *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;\n    }\n  }\n#if EW\n  }\n#endif\n#ifdef PROF\n  if (lane == 0 && blockIdx.x < 512) atomicMax(&g_xprof[blockIdx.x * 4 + 2], gtime());\n#endif\n  }\n}\n\n\n__device__ __forceinline__ float silu_ft(float x) {  // w32: x sigmoid(x) = x (1 + tanh(x / 2)) / 2, as prefill: one MUFU op\n  const float hx = 0.5f * x; float t;\n  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(hx));\n  return hx * (1.f + t);\n}\n__device__ __forceinline__ void stm_x4(uint32_t a, const uint32_t (&r)[4]) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");\n}\ntemplate <int N>\n__device__ __forceinline__ void epilogue(const P& p, const Sm* sm, const uint16_t* list, float* acc, const Hdr& h, int mt, int lane, uint32_t stg) {\n  const int g = lane >> 2, t = lane & 3, e = h.e, ntok = h.ntok;\n  const uint16_t* lst = list + sm->off[e] + h.ps * TPX;\n#if STGE == 2\n  asm volatile("" : "+r"(stg));\n#elif STGE == 3\n  stg += (uint32_t)__cvta_generic_to_shared(sm) - STGB;\n#endif\n#if ES\n  if (!h.g) {\n    const float gs = p.g1[p.lo + e];\n    uint8_t* ib = p.ig + sm->xoff[e] + ((size_t)(mt >> 3) * sm->npad[e] + h.ps * TPX) * 128;\n    const int q = mt & 7;\n    const uint32_t ad = stg + (lane >> 3) * 128 + (lane & 7) * 16;\n#pragma unroll\n    for (int j4 = 0; j4 < (N + 31) / 32; j4++) {\n      uint32_t r[4];\n#pragma unroll\n      for (int u = 0; u < 4; u++) {\n        const int jj = j4 * 4 + u;\n        if (jj < N / 8) {\n          const float h0 = silu_ft(acc[jj * 4] * gs) * (acc[jj * 4 + 2] * gs);\n          const float h1 = silu_ft(acc[jj * 4 + 1] * gs) * (acc[jj * 4 + 3] * gs);\n          const __nv_bfloat162 v = __floats2bfloat162_rn(h0, h1);\n          r[u] = *(const uint32_t*)&v;\n        } else r[u] = 0;\n      }\n      stm_x4(ad, r);\n      const int tok = j4 * 32 + lane;\n      if (tok < (IZ ? (ntok + 7) & ~7 : ntok)) {\n        const uint4 v = lds128(stg + lane * 16);\n        *(uint4*)(ib + (size_t)tok * 128 + ((q ^ (lane & 7)) << 4)) = v;\n      }\n    }\n    return;\n  }\n#endif\n#if EY\n  if (h.g) {\n    const float gs = p.g2[p.lo + e];\n    __nv_bfloat16* yb = p.y + mt * 16 + 8 * (lane & 1);\n    const int m = lane >> 3;\n    const uint32_t ad = stg + (8 * (m >> 1) + (lane & 7)) * 32 + 16 * (m & 1);\n#pragma unroll\n    for (int j2 = 0; j2 < (N + 15) / 16; j2++) {\n      uint32_t r[4];\n#pragma unroll\n      for (int u = 0; u < 2; u++) {\n        const int ai = 4 * (2 * j2 + u);\n        if (2 * j2 + u < N / 8) {\n          const __nv_bfloat162 a = __floats2bfloat162_rn(acc[ai] * gs, acc[ai + 1] * gs), b = __floats2bfloat162_rn(acc[ai + 2] * gs, acc[ai + 3] * gs);\n          r[2 * u] = *(const uint32_t*)&a; r[2 * u + 1] = *(const uint32_t*)&b;\n        } else { r[2 * u] = 0; r[2 * u + 1] = 0; }\n      }\n      stm_x4(ad, r);\n      const int tok = j2 * 16 + (lane >> 1);\n      if (tok < ntok) {\n        const uint4 v = lds128(stg + lane * 16);\n        *(uint4*)(yb + (size_t)lst[tok] * HD) = v;\n      }\n    }\n    return;\n  }\n#endif\n  if (!h.g) {\n    const float gs = p.g1[p.lo + e];\n    uint8_t* ib = p.ig + sm->xoff[e];\n    const int pc = RP ? mt * 8 + g : kperm(mt * 8 + g), npad = sm->npad[e];\n#pragma unroll\n    for (int i = 0; i < N / 8; i++)\n#pragma unroll\n      for (int hh = 0; hh < 2; hh++) {\n        const int tok = i * 8 + 2 * t + hh;\n#if SF\n        const float gt = acc[i * 4 + hh] * gs, up = acc[i * 4 + 2 + hh] * gs;\n        if (tok < (IZ ? (ntok + 7) & ~7 : ntok)) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16_rn(silu_ft(gt) * up);\n#else\n        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + hh] * gs));\n        const float up = __bfloat162float(__float2bfloat16_rn(acc[i * 4 + 2 + hh] * gs));\n#ifdef EPD\n        if (tok < (IZ ? (ntok + 7) & ~7 : ntok)) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);\n#else\n        if (tok < (IZ ? (ntok + 7) & ~7 : ntok)) *(__nv_bfloat16*)(ib + xaddr_of(pc, h.ps * TPX + tok, npad)) = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);\n#endif\n#endif\n      }\n  } else {\n    // Store the BF16 second-GEMM output. The existing checked finalizer owns\n    // effective norm-weight rounding, FP32 RMSNorm and the weighted route sum.\n    const float gs = p.g2[p.lo + e];\n#pragma unroll\n    for (int i = 0; i < N / 8; i++) {\n      const int t0 = i * 8 + 2 * t;\n      if (t0 < ntok) {\n        __nv_bfloat16* yr = p.y + (size_t)lst[t0] * HD + mt * 16 + g;\n        yr[0] = __float2bfloat16_rn(acc[i * 4] * gs);\n        yr[8] = __float2bfloat16_rn(acc[i * 4 + 2] * gs);\n      }\n      if (t0 + 1 < ntok) {\n        __nv_bfloat16* yr = p.y + (size_t)lst[t0 + 1] * HD + mt * 16 + g;\n        yr[0] = __float2bfloat16_rn(acc[i * 4 + 1] * gs);\n        yr[8] = __float2bfloat16_rn(acc[i * 4 + 3] * gs);\n      }\n    }\n  }\n}\n\n// G56: each slot has four K64 chunks, each with two paired K16 groups.\n// Two groups rotate over the same four A register/descriptor sets.\n// The previous slot releases after its last pair retires in chunk0/pair1.\n// FG: the unit\'s first slot (scale-d 0 on its first step, nothing to release).\n#if CC\n#define SLOT_NEXT() do { sl_ = sl_ == NSL - 1 ? 0 : sl_ + 1; par_ ^= (sl_ == 0) ? 1u : 0u; } while (0)\n#endif\ntemplate <int N, bool FG>\n__device__ __forceinline__ void group(float (&acc)[RPW][N / 2], uint32_t (&A)[RPW][4][4], uint32_t (&db)[4], int& qs, int& ps_,\n                                      uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane, uint32_t wofs, int& sl_, uint32_t& par_, uint32_t st2, const P& p) {\n#if CC\n  const int s = sl_;\n  FW0();\n  mbwait(full + s * 8, par_);\n  FW1();\n  SLOT_NEXT();\n#else\n  const int s = qs % NSL;\n  FW0();\n  mbwait(full + s * 8, (qs / NSL) & 1);\n  FW1();\n  qs++;\n#endif\n  const uint32_t sb = sbase + s * GSB;\n  const uint32_t dsl = (sb >> 4) + 0x10000u;\n#if DD && DD != 3\n  uint64_t dd = 0x4000004000000000ull | (uint64_t)dsl;\n#endif\n#pragma unroll\n  for (int cc = 0; cc < WCH; cc++) {\n    const uint32_t xa = sb + cc * XN(N);\n    uint32_t ww[RPW][4], sA[RPW], sB[RPW];\n#pragma unroll\n    for (int r = 0; r < RPW; r++) {\n#if WH\n      static_assert(RPW == 1, "WH");\n      const uint32_t wb = sb + ASB + wofs + cc * WREC;\n#else\n      const uint32_t wb = sb + ASB + (((wid >> 3) * RPW + r) * WCH + cc) * WREC + (wid & 7) * REC;\n#endif\n      const uint4 w = lds128(wb + lane * 16);\n      const uint32_t s16 = lds16(wb + 512 + lane * 2);\n#if SP\n      scale_pair(s16, sA[r], sB[r]);\n#else\n      sA[r] = sc2(s16, 0x4040); sB[r] = sc2(s16, 0x4141);\n#endif\n      ww[r][0] = w.x; ww[r][1] = w.y; ww[r][2] = w.z; ww[r][3] = w.w;\n    }\n// Pair two K16 operations per group: the two pending groups still cover\n// four A register sets. wait<1> retires the older pair before either set is\n// overwritten. Both pairs from the previous slot have retired at pair1/cc0.\n// PTX wgmma.fence/commit_group/wait_group:\n// https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html\n#pragma unroll\n    for (int pair = 0; pair < 2; pair++) {\n      wg_wait<1>();\n      if (!FG && cc == 0 && pair == 1 && (!NOFG || ps_ >= 0)) mbarrive(empty + ps_ * 8);\n#pragma unroll\n      for (int u = 0; u < 2; u++) {\n        const int j = pair * 2 + u;\n#pragma unroll\n        for (int r = 0; r < RPW; r++) {\n          const uint32_t qq = ww[r][j];\n#if defined(NOCOMP)\n          A[r][j][0] = qq ^ sA[r]; A[r][j][1] = qq ^ sB[r]; A[r][j][2] = qq + sA[r]; A[r][j][3] = qq + sB[r];\n#elif NL\n          const uint32_t r8 = __funnelshift_l(qq, qq, 8);\n          A[r][j][0] = bmul(qq & 0x81C081C0u, sA[r]);\n          A[r][j][1] = bmul((r8 ^ (qq << 2)) & 0x81C081C0u, sB[r]);\n          A[r][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA[r]);\n          A[r][j][3] = bmul((r8 ^ (qq << 6)) & 0x81C081C0u, sB[r]);\n#else\n          A[r][j][0] = bmul(qq & 0x81C081C0u, sA[r]);\n          A[r][j][1] = bmul((qq << 6) & 0x81C081C0u, sB[r]);\n          A[r][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA[r]);\n          A[r][j][3] = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB[r]);\n#endif\n        }\n#if !DD\n        db[j] = dsl + ((cc * XN(N) + j * 32) >> 4);\n#endif\n      }\n#if defined(NOMMA) || defined(NOCOMP)\n#pragma unroll\n      for (int u = 0; u < 2; u++) {\n        const int j = pair * 2 + u;\n#pragma unroll\n        for (int r = 0; r < RPW; r++) acc[r][j] += __uint_as_float((A[r][j][0] ^ A[r][j][1] ^ A[r][j][2] ^ A[r][j][3] ^ (uint32_t)db[j]) & 0x3fffffffu);\n      }\n#else\n#pragma unroll\n      for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);\n      wg_fence();\n#pragma unroll\n      for (int u = 0; u < 2; u++) {\n        const int j = pair * 2 + u;\n#pragma unroll\n#if DD == 3\n        wg_rd<N>(acc[0], A[0][j], p.dt[DTI(N)][s][cc * 4 + j], (FG && cc == 0 && j == 0) ? 0 : 1);\n#elif DD\n        { static_assert(RPW == 1, "DD");\n          wg_rd<N>(acc[0], A[0][j], dd, (FG && cc == 0 && j == 0) ? 0 : 1);\n#if DD == 2\n          if (j < 3) ddr(dd, st2); else if (cc + 1 < WCH) dda<XN(N) / 16 - 6>(dd); }\n#else\n          if (j < 3) dda<2>(dd); else if (cc + 1 < WCH) dda<XN(N) / 16 - 6>(dd); }\n#endif\n#else\n        for (int r = 0; r < RPW; r++) wg_rsl<N>(acc[r], A[r][j], db[j], (FG && cc == 0 && j == 0) ? 0 : 1);\n#endif\n      }\n      wg_commit();\n#endif\n    }\n  }\n  ps_ = s;\n}\n\ntemplate <int N>\n__device__ __forceinline__ void unit(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,\n                                     int& qs, int wid, int lane, const Hdr& h0) {\n  float acc[RPW][N / 2];\n  uint32_t A[RPW][4][4];\n  uint32_t db[4] = {0, 0, 0, 0};\n  int ps_ = 0;\n  const uint32_t wofs = ((wid >> 3) * RPW) * WCH * WREC + (wid & 7) * REC;\n  int sl_ = qs % NSL; uint32_t par_ = (qs / NSL) & 1;\n  const uint32_t st2 = 2u + ((uint32_t)p.M >> 31);\n#if defined(NOMMA) || defined(NOCOMP)\n#pragma unroll\n  for (int r = 0; r < RPW; r++)\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) acc[r][i] = 0.f;\n#endif\n#if NOFG\n  ps_ = -1;\n#pragma unroll\n  for (int r = 0; r < RPW; r++)\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) acc[r][i] = 0.f;\n#pragma unroll 1\n  for (int c4 = 0; c4 < NCH / WCH; c4++) group<N, false>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane, wofs, sl_, par_, st2, p);\n#else\n  group<N, true>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane, wofs, sl_, par_, st2, p);\n#pragma unroll 1\n  for (int c4 = 1; c4 < NCH / WCH; c4++) group<N, false>(acc, A, db, qs, ps_, sbase, full, empty, wid, lane, wofs, sl_, par_, st2, p);\n#endif\n  wg_wait<0>();\n#pragma unroll\n  for (int r = 0; r < RPW; r++) fence_acc<N>(acc[r]);\n  mbarrive(empty + ps_ * 8);\n  EPS();\n#ifndef NOCOMP\n#pragma unroll\n  for (int r = 0; r < RPW; r++) epilogue<N>(p, sm, list, acc[r], h0, (RBU(h0) + (wid >> 3) * RPW + r) * TPU + (wid & 7), lane, STGA);\n#else\n  if (acc[0][0] == 1234.5f) p.y[0] = __float2bfloat16(acc[0][1]);\n#endif\n  mbarrive(empty + DNO);\n}\n\n#if HU\n__device__ __forceinline__ void unit_skip(uint32_t full, uint32_t empty, int& qs) {\n#pragma unroll 1\n  for (int c4 = 0; c4 < NCH / WCH; c4++) { const int s = qs % NSL; mbwait(full + s * 8, (qs / NSL) & 1); qs++; mbarrive(empty + s * 8); }\n  mbarrive(empty + DNO);\n}\n#endif\n#ifndef MSN\n#define MSN 16\n#endif\n#ifndef MSC\n#define MSC 1  // accumulator chains for a one-n-tile unit\n#endif\n#if MSN && TMA\nstatic_assert(RPW == 1 && UBL == 2, "MS path: 16 consumer warps, one m64 block per warpgroup");\n__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t (&r)[4]) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));\n}\n// WS-TOP25 MS: a unit with N <= MSN tokens runs per-warp mma.sync m16n8k16 instead of wgmma. A = the same decoded\n// registers (the RS wgmma A fragment of each warp has the mma.m16n8k16 A layout; same as the sm_80 emulation above);\n// B fragments come from the same swizzled activation tile with ldmatrix (one x4 = two k16 steps of one n-tile). With\n// one chain per n-tile the k16 steps accumulate in the wgmma order. Every consumer\n// thread releases a slot after it has issued its last read (NCW * 32 arrivals per use, as before); see ring_fence. Epilogue and publish unchanged.\ntemplate <int N>\n__device__ __forceinline__ void unit_ms(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,\n                                        int& qs, int wid, int lane, const Hdr& h0) {\n  constexpr int NT = N / 8, CH = NT == 1 ? MSC : 1;\n  float acc[CH][N / 2];\n#pragma unroll\n  for (int c = 0; c < CH; c++)\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) acc[c][i] = 0.f;\n  const int lr = lane & 7, lm = lane >> 3;\n  const uint32_t wofs = ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;\n#if CC\n  int sl_ = qs % NSL; uint32_t par_ = (qs / NSL) & 1;\n#endif\n#pragma unroll 1\n  for (int c4 = 0; c4 < NCH / WCH; c4++) {\n#if CC\n    const int s = sl_;\n    FW0();\n    mbwait(full + s * 8, par_);\n    FW1();\n    SLOT_NEXT();\n#else\n    const int s = qs % NSL;\n    FW0();\n    mbwait(full + s * 8, (qs / NSL) & 1);\n    FW1();\n    qs++;\n#endif\n    const uint32_t sb = sbase + s * GSB;\n#if MSSP\n    uint4 wn = lds128(sb + ASB + wofs + lane * 16);\n    uint32_t sn = lds16(sb + ASB + wofs + 512 + lane * 2);\n#endif\n#if MSSP >= 2\n    uint32_t bn[NT][2][4];\n#pragma unroll\n    for (int i = 0; i < NT; i++)\n#pragma unroll\n      for (int hh = 0; hh < 2; hh++) ldsm4(sb + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bn[i][hh]);\n#endif\n#pragma unroll\n    for (int cc = 0; cc < WCH; cc++) {\n      const uint32_t xa = sb + cc * XN(N);\n#if MSSP\n      const uint4 w = wn;\n      const uint32_t s16 = sn;\n      if (cc + 1 < WCH) {  // next chunk\'s weight words and scales in flight during this chunk\'s decode\n        wn = lds128(sb + ASB + wofs + (cc + 1) * WREC + lane * 16);\n        sn = lds16(sb + ASB + wofs + (cc + 1) * WREC + 512 + lane * 2);\n      }\n      uint32_t sA, sB;\n      scale_pair(s16, sA, sB);\n#else\n      const uint32_t wb = sb + ASB + wofs + cc * WREC;\n      const uint4 w = lds128(wb + lane * 16);\n      const uint32_t s16 = lds16(wb + 512 + lane * 2);\n      const uint32_t sA = sc2(s16, 0x4040), sB = sc2(s16, 0x4141);\n#endif\n#if MSSP >= 2\n      uint32_t bf[NT][2][4];\n#pragma unroll\n      for (int i = 0; i < NT; i++)\n#pragma unroll\n        for (int hh = 0; hh < 2; hh++)\n#pragma unroll\n          for (int q = 0; q < 4; q++) bf[i][hh][q] = bn[i][hh][q];\n      if (cc + 1 < WCH) {  // next chunk\'s B fragments too\n#pragma unroll\n        for (int i = 0; i < NT; i++)\n#pragma unroll\n          for (int hh = 0; hh < 2; hh++) ldsm4(xa + XN(N) + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bn[i][hh]);\n      }\n#else\n      uint32_t bf[NT][2][4];\n#pragma unroll\n      for (int i = 0; i < NT; i++)\n#pragma unroll\n        for (int hh = 0; hh < 2; hh++) ldsm4(xa + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bf[i][hh]);\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n#pragma unroll\n      for (int j = 0; j < 4; j++) {\n        const uint32_t qq = ww[j];\n#if NL\n        const uint32_t r8 = __funnelshift_l(qq, qq, 8);\n        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);\n        const uint32_t a1 = bmul((r8 ^ (qq << 2)) & 0x81C081C0u, sB);\n        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);\n        const uint32_t a3 = bmul((r8 ^ (qq << 6)) & 0x81C081C0u, sB);\n#else\n        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);\n        const uint32_t a1 = bmul((qq << 6) & 0x81C081C0u, sB);\n        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);\n        const uint32_t a3 = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);\n#endif\n#pragma unroll\n        for (int i = 0; i < NT; i++)\n          mma(acc[CH == 2 ? (j & 1) : 0] + i * 4, a0, a1, a2, a3, bf[i][j >> 1][(j & 1) * 2], bf[i][j >> 1][(j & 1) * 2 + 1]);\n      }\n    }\n    mbarrive(empty + s * 8);\n  }\n  if (CH == 2) {\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) acc[0][i] += acc[CH - 1][i];\n  }\n  EPS();\n  epilogue<N>(p, sm, list, acc[0], h0, (RBU(h0) + (wid >> 3) * RPW) * TPU + (wid & 7), lane, STGA);\n  mbarrive(empty + DNO);\n}\n#define MS_ON(n) (MSN >= (n))\n#else\n#define MS_ON(n) 0\n#endif\n\n\n#if GST && TMA\n// Stage loop (schedule from candidates/top25/decode_research NOTES section 5 / nvfp4_decode_sm90.cuh): per 64-K chunk\n// decode all 4 k16 words into A[chunk parity], one commit group of 4 wgmma, then wait<1> (the previous chunk\'s group\n// retired: its A buffer and, at chunk 0, the previous slot are free); next chunk\'s LDS issued before this decode.\n// Each accumulator still adds k16 steps in K order: outputs are unchanged.\ntemplate <int N, bool FG>\n__device__ __forceinline__ void group_st(float (&acc)[N / 2], uint32_t (&A)[2][4][4], int& qs, int& ps_,\n                                         uint32_t sbase, uint32_t full, uint32_t empty, int wid, int lane) {\n  const int s = qs % NSL;\n  mbwait(full + s * 8, (qs / NSL) & 1);\n  qs++;\n  const uint32_t sb = sbase + s * GSB;\n  const uint32_t dsl = (sb >> 4) + 0x10000u;\n  const uint32_t wb0 = sb + ASB + ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;\n  uint4 wn = lds128(wb0 + lane * 16);\n  uint32_t sn = lds16(wb0 + 512 + lane * 2);\n#pragma unroll\n  for (int cc = 0; cc < WCH; cc++) {\n    const uint4 w = wn;\n    const uint32_t s16 = sn;\n    if (cc + 1 < WCH) { wn = lds128(wb0 + (cc + 1) * WREC + lane * 16); sn = lds16(wb0 + (cc + 1) * WREC + 512 + lane * 2); }\n    uint32_t sA, sB;\n    scale_pair(s16, sA, sB);\n    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n#pragma unroll\n    for (int j = 0; j < 4; j++) {\n      const uint32_t qq = ww[j];\n      A[cc & 1][j][0] = bmul(qq & 0x81C081C0u, sA);\n      A[cc & 1][j][1] = bmul((qq << 6) & 0x81C081C0u, sB);\n      A[cc & 1][j][2] = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);\n      A[cc & 1][j][3] = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);\n    }\n    fence_acc<N>(acc);\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; j++) wg_rsl<N>(acc, A[cc & 1][j], dsl + ((cc * XN(N) + j * 32) >> 4), (FG && cc == 0 && j == 0) ? 0 : 1);\n    wg_commit();\n    wg_wait<1>();\n    if (!FG && cc == 0) mbarrive(empty + ps_ * 8);\n  }\n  ps_ = s;\n}\n\ntemplate <int N>\n__device__ __forceinline__ void unit_st(const P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,\n                                        int& qs, int wid, int lane, const Hdr& h0) {\n  static_assert(RPW == 1 && WCH % 2 == 0, "GST: one slab per warpgroup, even chunks per slot");\n  float acc[N / 2];\n  uint32_t A[2][4][4];\n  int ps_ = 0;\n  group_st<N, true>(acc, A, qs, ps_, sbase, full, empty, wid, lane);\n#pragma unroll 1\n  for (int c4 = 1; c4 < NCH / WCH; c4++) group_st<N, false>(acc, A, qs, ps_, sbase, full, empty, wid, lane);\n  wg_wait<0>();\n  fence_acc<N>(acc);\n  mbarrive(empty + ps_ * 8);\n  epilogue<N>(p, sm, list, acc, h0, (RBU(h0) + (wid >> 3) * RPW) * TPU + (wid & 7), lane, STGA);\n  __syncwarp();\n  if (!h0.g) asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n  __syncwarp();\n  if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);\n}\n#define UNIT_W(n) unit_st<n>\n#else\n#define UNIT_W(n) unit<n>\n#endif\n\n#ifdef MEMONLY\n__device__ __forceinline__ void unit_mem(const P& p, uint32_t full, uint32_t empty, int& qs, int lane, const Hdr& h0) {\n#pragma unroll 1\n  for (int c4 = 0; c4 < NCH / WCH; c4++) { const int s = qs % NSL; mbwait(full + s * 8, (qs / NSL) & 1); qs++; mbarrive(empty + s * 8); }\n  __syncwarp();\n  if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);\n}\n#endif\n#if TS && MSN && TMA\ntemplate <int N>\n#if TSNI\n__device__ __noinline__ void unit_msk(\n#else\n__device__ __forceinline__ void unit_msk(\n#endif\nconst P& p, const Sm* sm, const uint16_t* list, uint32_t sbase, uint32_t full, uint32_t empty,\n                                         int& qs, int wid, int lane, const Hdr& h0, float* kred) {\n  constexpr int NT = N / 8;\n  float acc[N / 2];\n#pragma unroll\n  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;\n  const int lr = lane & 7, lm = lane >> 3;\n  const uint32_t wofs = ((wid >> 3) * WCH) * WREC + (wid & 7) * REC;\n  const uint32_t xko = (wid >> 3) ? 4096u : 0u;\n#pragma unroll 1\n  for (int c4 = 0; c4 < NCH / WCH / 2; c4++) {\n    const int s = qs % NSL;\n    mbwait(full + s * 8, (qs / NSL) & 1);\n    qs++;\n    const uint32_t sb = sbase + s * GSB;\n    uint4 wn = lds128(sb + ASB + wofs + lane * 16);\n    uint32_t sn = lds16(sb + ASB + wofs + 512 + lane * 2);\n#pragma unroll\n    for (int cc = 0; cc < WCH; cc++) {\n      const uint32_t xa = sb + cc * XB + xko;\n      const uint4 w = wn;\n      const uint32_t s16 = sn;\n      if (cc + 1 < WCH) {\n        wn = lds128(sb + ASB + wofs + (cc + 1) * WREC + lane * 16);\n        sn = lds16(sb + ASB + wofs + (cc + 1) * WREC + 512 + lane * 2);\n      }\n      uint32_t sA, sB;\n      scale_pair(s16, sA, sB);\n      uint32_t bf[NT][2][4];\n#pragma unroll\n      for (int i = 0; i < NT; i++)\n#pragma unroll\n        for (int hh = 0; hh < 2; hh++) ldsm4(xa + (i * 8 + lr) * 128 + (((hh * 4 + lm) ^ lr) << 4), bf[i][hh]);\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n#pragma unroll\n      for (int j = 0; j < 4; j++) {\n        const uint32_t qq = ww[j];\n        const uint32_t a0 = bmul(qq & 0x81C081C0u, sA);\n        const uint32_t a1 = bmul((qq << 6) & 0x81C081C0u, sB);\n        const uint32_t a2 = bmul(__funnelshift_l(qq, qq, 12) & 0x81C081C0u, sA);\n        const uint32_t a3 = bmul((__funnelshift_l(qq, qq, 10) & 0x81808180u) | ((qq << 2) & 0x00400040u), sB);\n#pragma unroll\n        for (int i = 0; i < NT; i++) mma(acc + i * 4, a0, a1, a2, a3, bf[i][j >> 1][(j & 1) * 2], bf[i][j >> 1][(j & 1) * 2 + 1]);\n      }\n    }\n    mbarrive(empty + s * 8);\n  }\n  float* kr = kred + (wid & 7) * 32 + lane;  // [N / 2][256], conflict-free\n  if (wid >= 8) {\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) kr[i * 256] = acc[i];\n  }\n  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");\n  if (wid < 8) {\n#pragma unroll\n    for (int i = 0; i < N / 2; i++) acc[i] += kr[i * 256];\n  }\n  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");\n  if (wid < 8) {\n    EPS();\n    epilogue<N>(p, sm, list, acc, h0, ((h0.rb * UBL) + ((h0.flags >> 4) & 1)) * TPU + (wid & 7), lane, STGA);\n    __syncwarp();\n    if (!h0.g) asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n    __syncwarp();\n    if (lane == 0) red_rel(p.ctr + (h0.g ? (XFF == 3 ? C_W2E + h0.e : C_W2) : h0.e), 1);\n  }\n}\n#endif\n#if NI\ntemplate <int N, int MS>\n__device__ __noinline__ void unit_ni(int qs_, int s) {\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const int tid = threadIdx.x, lane = tid & 31;\n  const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0);\n  Sm* sm = (Sm*)(smem + SMO);\n  const uint16_t* list = (const uint16_t*)(sm + 1);\n  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);\n  const uint32_t full = sbase + RING, empty = full + NSL * 8;\n  int qq = __shfl_sync(0xffffffffu, qs_, 0);\n  const Hdr h = sm->hdr[__shfl_sync(0xffffffffu, s, 0)];\n  const P& p = sm->pc;\n  if constexpr (MS) unit_ms<N>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n  else UNIT_W(N)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n}\n#endif\n__device__ __forceinline__ void decode(const Sm* sm, int u, int& g, int& e, int& rb, int& ps, int& k) {\n  while (sm->segst[k + 1] <= u) k++;\n  const int code = sm->segk[k];\n  g = code >> 6; e = sm->act[code & 63];\n  const int np = sm->np[e];\n  const int v = u - sm->segst[k];\n  if (np == 1) { ps = 0; rb = v; } else { ps = v % np; rb = v / np; }\n}\n\n__global__ void __launch_bounds__(NTH, 1) moe_x(P p, const uint8_t* metadata) {\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const int tid = threadIdx.x, lane = tid & 31, R = p.M * 8;\n#if FINPDL\n  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n#endif\n  const int wid = __shfl_sync(0xffffffffu, tid >> 5, 0);  // DQ2: warp-uniform for ptxas (uniform datapath)\n  Sm* sm = (Sm*)(smem + SMO);\n  uint16_t* list = (uint16_t*)(sm + 1);\n#if TS\n  float* kred = (float*)(((uintptr_t)(list + R) + 15) & ~(uintptr_t)15);\n#endif\n  uint8_t* lid = smem;\n  uint16_t* posi = (uint16_t*)(smem + 4096);\n  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);\n  const uint32_t full = sbase + RING, empty = full + NSL * 8;\n#ifdef PROF\n  PSET(0, gtime()); PSET(8, clock64());\n  if (tid == 0) { PB(0, gtime()); PB(7, clock64()); PB(9, smid_()); }\n#endif\n  if (tid < NSL) { mbinit(full + tid * 8, TMA ? 1 : 32); mbinit(empty + tid * 8, NCW * 32); }\n  if (tid == NSL) mbinit(empty + DNO, NCW * 32);\n#if TMA\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if EW && TMA\n  int ewu = -1;\n  __syncthreads();  // barriers initialized before the producer\'s early arrive\n  if (wid == NCW) {\n    int* lc = &sm->wc[0][0]; int* la = &sm->wc[1][0];\n    if (lane < NLOC) lc[lane] = 0;\n    __syncwarp();\n    { const int lo_ = p.rank[0];\n#pragma unroll 4\n      for (int i = lane; i < R; i += 32) { const unsigned e = ((unsigned)p.ids[i] - (unsigned)lo_) & 255u; if (e < NLOC) atomicAdd(&lc[e], 1); } }\n    __syncwarp();\n    const int c = lc[lane];\n    int rk = 0;\n#pragma unroll\n    for (int j = 0; j < 32; j++) { const int cj = __shfl_sync(0xffffffffu, c, j); rk += (cj > c) || (cj == c && j < lane); }\n    if (c > 0) la[rk] = lane;\n    const unsigned am = __ballot_sync(0xffffffffu, c > 0);\n    __syncwarp();\n    const int na = __popc(am);\n    const int ea = lane < na ? la[lane] : 0;\n    const int npl = (c + TPX - 1) / TPX;\n    const int npe = __shfl_sync(0xffffffffu, npl, ea);\n    const int s1 = lane < na ? NRB1 * npe : 0;\n    int i1 = s1;\n#pragma unroll\n    for (int o = 1; o < 32; o <<= 1) { const int n1 = __shfl_up_sync(0xffffffffu, i1, o); if (lane >= o) i1 += n1; }\n    const int u0 = blockIdx.x;\n    const unsigned hit = __ballot_sync(0xffffffffu, lane < na && i1 - s1 <= u0 && u0 < i1);\n    if (hit) {\n      const int a = __ffs(hit) - 1;\n      const int e = __shfl_sync(0xffffffffu, ea, a), npx = __shfl_sync(0xffffffffu, npe, a), st = __shfl_sync(0xffffffffu, i1 - s1, a);\n      const int ce = __shfl_sync(0xffffffffu, c, e);\n      const int v = u0 - st, ps = v % npx, rb = v / npx;\n      const int ntok = min(TPX, ce - ps * TPX), rows = (ntok + 7) & ~7;\n      const uint8_t* wsrc = p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC;\n      if (lane == 0) {\n        for (int s = 0; s < NSL; s++) {\n          const int cc0 = s * WCH;\n          sm->hdr[s] = Hdr{0, e, rb, ps, cc0, ntok, (cc0 == 0 ? 1 : 0) | (rb == 0 ? 4 : 0), 0};\n          __threadfence_block();\n          const uint32_t dst = sbase + s * GSB, fb = full + s * 8;\n          expect_tx(fb, WCH * rows * 128 + WSB);\n#pragma unroll\n          for (int b2 = 0; b2 < UBL; b2++) bulk_ef(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * NCH + cc0) * WREC, WCH * WREC, fb);\n        }\n#ifdef PROF\n        PB(14, gtime());\n#endif\n      }\n      ewu = u0;\n    }\n  }\n#endif\n#if XPDL\n  asm volatile("griddepcontrol.wait;" ::: "memory");  // gather kernel complete: counters zeroed, metadata and xg visible\n#endif\n#ifdef PROF\n  if (tid == 0) PB(1, gtime());\n#endif\n  int u = 0, nx = 0, pvc = -1;\n#if EW && TMA\n  if (tid == NCW * 32) u = blockIdx.x;\n#elif SC\n  if (tid == NCW * 32) u = blockIdx.x;\n#else\n  if (tid == NCW * 32) u = atomicAdd(p.ctr + C_Q, 1);\n#endif\n#if XFG\n  {  // WS-MOE2: routing metadata computed in every CTA (no xgather kernel), then this CTA\'s share of the activation\n     // gather into xg (kperm order, swizzled); a grid counter (C_G) gates the first activation TMA loads.\n    const int lo = p.rank[0];\n    route_core(p.ids, p.M, lo, sm, lid, posi, nullptr);\n    for (int i = tid; i < R; i += NTH) { const int e = lid[i]; if (e < NLOC) list[sm->off[e] + posi[i]] = (uint16_t)i; }\n    const int G = gridDim.x, i0 = (int)(((long long)blockIdx.x * R) / G), i1 = (int)(((long long)(blockIdx.x + 1) * R) / G);\n    for (int i = i0 + wid; i < i1; i += NTH / 32) {\n      const int e = lid[i];\n      if (e >= NLOC) continue;\n      const int pos = posi[i], npd = sm->npad[e];\n      const uint4* src4 = (const uint4*)(p.x + (size_t)(i >> 3) * HD);\n      uint8_t* dst = p.xgw + sm->xoff[e];\n#pragma unroll 4\n      for (int q = lane; q < HD / 8; q += 32) {\n        const uint4 v = __ldg(src4 + q);\n        *(uint32_t*)(dst + xaddr_of(kperm(q * 8), pos, npd)) = v.x;\n        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 2), pos, npd)) = v.y;\n        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 4), pos, npd)) = v.z;\n        *(uint32_t*)(dst + xaddr_of(kperm(q * 8 + 6), pos, npd)) = v.w;\n      }\n    }\n    __syncthreads();\n    if (tid == 0) { __threadfence(); red_rel(p.ctr + C_G, 1); }\n  }\n#else\n  const RouteMeta* meta = (const RouteMeta*)metadata;\n  if (tid < NLOC) {\n    sm->cnt[tid] = meta->cnt[tid]; sm->off[tid] = meta->off[tid];\n    sm->np[tid] = meta->np[tid]; sm->npad[tid] = meta->npad[tid];\n    sm->xoff[tid] = meta->xoff[tid];\n#if MH\n    sm->act[tid] = meta->act[tid];\n  }\n  if (tid < 2 * NLOC + 1) sm->segst[tid] = meta->segst[tid];\n  if (tid < 2 * NLOC) sm->segk[tid] = meta->segk[tid];\n#else\n    if (tid < meta->na) sm->act[tid] = meta->act[tid];\n  }\n  if (tid <= meta->nseg) sm->segst[tid] = meta->segst[tid];\n  if (tid < meta->nseg) sm->segk[tid] = meta->segk[tid];\n#endif\n  if (tid == 0) { sm->nseg = meta->nseg; sm->na = meta->na; sm->ntot = meta->ntot; sm->nw2 = meta->nw2; }\n  const uint16_t* source_list = (const uint16_t*)(meta + 1);\n  const int total = meta->off[NLOC - 1] + meta->cnt[NLOC - 1];\n#if !LDEF\n  for (int i = tid; i < total; i += NTH) list[i] = source_list[i];\n#else\n  (void)total; (void)source_list;\n#endif\n  __syncthreads();\n#endif\n#ifdef PROF\n  PSET(1, gtime());\n  if (tid == 0) PB(2, gtime());\n#endif\n#if NI\n  if (tid == 0) sm->pc = p;\n#endif\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  __syncthreads();\n  const int ntot = sm->ntot;\n  if (wid == NCW) {  // producer warp\n    u = __shfl_sync(0xffffffffu, u, 0);\n    unsigned depok = 0;\n    int sq = 0;\n#if PF4\n    int sl4 = 0; uint32_t pa4 = 1;\n    uint64_t pol0;\n    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pol0));\n    int k0 = 0;\n#endif\n#if PFAST && TMA\n    int sl = 0; uint32_t pa = 1;\n    uint64_t wpol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(wpol));\n#endif\n    bool gok = !XFG;\n#ifdef PROF\n    int pfirst = 0; unsigned long long pemp = 0, pdep = 0;\n#endif\n#if TS\n    int nsp0 = ntot, nall = ntot;\n#if TSNI\n    { const int a_ = sm->na - 1 - lane; const unsigned bl_ = __ballot_sync(0xffffffffu, a_ >= 0 && sm->cnt[sm->act[a_ < 0 ? 0 : a_]] <= 16);\n      const int tr_ = __ffs(~bl_) - 1; const int K = min(TS, NRB2 * (tr_ < 0 ? 32 : tr_)); nsp0 = ntot - K; nall = ntot + K; }\n#else\n    { int K = 0; for (int a = sm->na - 1; a >= 0 && K < TS; a--) { if (sm->cnt[sm->act[a]] > 16) break; K += NRB2; }\n      K = min(K, TS); nsp0 = ntot - K; nall = ntot + K; }\n#endif\n#elif HU\n    int nsp0, nall;\n    { const int a_ = sm->na - 1 - lane; const unsigned bl_ = __ballot_sync(0xffffffffu, a_ >= 0 && sm->cnt[sm->act[a_ < 0 ? 0 : a_]] <= HUN);\n      const int tr_ = __ffs(~bl_) - 1; const int K = min(HU, NRB2 * (tr_ < 0 ? 32 : tr_)); nsp0 = ntot - K; nall = ntot + K; }\n#else\n    const int nall = ntot;\n#endif\n    for (; u < nall;) {\n      int g, e, rb, ps;\n#if TS\n      int half = 0; bool split = false;\n      { int uu = u; if (u >= nsp0) { const int v = u - nsp0; uu = nsp0 + (v >> 1); half = v & 1; split = true; } decode(sm, uu, g, e, rb, ps); }\n#elif HU\n      int hhalf = 0; bool hs = false;\n      { int uu = u; if (u >= nsp0) { const int v = u - nsp0; uu = nsp0 + (v >> 1); hhalf = v & 1; hs = true; } decode(sm, uu, g, e, rb, ps, k0); }\n      constexpr bool split = false; constexpr int half = 0;\n#else\n      decode(sm, u, g, e, rb, ps, k0);\n      constexpr bool split = false; constexpr int half = 0;\n#endif\n      const int bstr = split ? NCH / 2 : NCH;\n#ifdef PROF\n      if (lane == 0 && !pfirst) { pfirst = 1; PB(3, gtime()); }\n#endif\n      const int ntok = min(TPX, sm->cnt[e] - ps * TPX), rows = (ntok + 7) & ~7;\n#if C1X\n      const int binr = PADB(rows);\n#else\n      const int binr = rows;\n#endif\n      const uint8_t* wsrc = (g ? p.w2 + ((size_t)e * 32 + rb * UBL + half) * NCH * WREC : p.w1 + ((size_t)e * 64 + rb * UBL) * NCH * WREC);\n      const uint8_t* xsrc = (g ? p.ig : p.xg) + sm->xoff[e] + (size_t)ps * TPX * 128;\n      const int npad = sm->npad[e];\n      const bool x1 = C1X && npad == binr;\n      if (g && !(depok >> e & 1)) {  // W2 needs every W13 unit of e (all its inter columns)\n#ifdef PROF\n        const unsigned long long tdp = gtime();\n#endif\n        if (lane == 0) {\n          const int tgt = NRB1 * sm->np[e] * NCW;\n          if (ldacq(p.ctr + e) < tgt) {\n            if (pvc >= 0) { mbwait(empty + DNO, (uint32_t)((sq >> 4) - 1) & 1u); red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8)); pvc = -1; }\n            while (ldacq(p.ctr + e) < tgt) __nanosleep(64);\n          }\n        }\n#ifdef PROF\n        pdep += gtime() - tdp;\n#endif\n        __syncwarp();\n#if TMA\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n#endif\n        depok |= 1u << e;\n      }\n#if EW && TMA\n      if (lane == 0) nx = gridDim.x + atomicAdd(p.ctr + C_Q, 1);\n      const bool ewf = (u == ewu);\n#else\n      if (lane == 0) nx = (SC ? gridDim.x : 0) + atomicAdd(p.ctr + C_Q, 1);\n      constexpr bool ewf = false;\n#endif\n#if PFAST && TMA\n      {\n        const uint32_t xb_ = WCH * (x1 ? binr : rows) * 128, tb_ = xb_ + WSB;\n        const size_t xst = (size_t)WCH * npad * 128;\n        const uint8_t* ws_ = wsrc;\n        const uint8_t* xs_ = xsrc;\n        if (lane == 0)\n#pragma unroll 1\n        for (int c = 0; c < NCH; c += WCH) {\n          if (sq >= NSL) { mbwait(empty + sl * 8, pa); ring_fence(); }\n          {\n            if (c == 0) { sm->hdr[sl] = Hdr{g, e, rb, ps, 0, ntok, 1 | ((!g && rb == 0) ? 4 : 0), 0}; __threadfence_block(); }\n            const uint32_t dst = sbase + sl * GSB, fb = full + sl * 8;\n            expect_tx(fb, tb_);\n#if PFAST == 2\n            bulk_ef(dst + ASB, ws_, WSB, fb);\n#else\n            bulk_pw(dst + ASB, ws_, fb, wpol);\n#endif\n            if (x1) bulk(dst, xs_, xb_, fb);\n            else\n#pragma unroll\n              for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * binr * 128, xs_ + (size_t)cc * npad * 128, rows * 128, fb);\n          }\n          ws_ += WSB; xs_ += xst; sq++;\n          if (++sl == NSL) { sl = 0; pa ^= 1; }\n        }\n      }\n#else\n#if PF3\n      const uint32_t wby = hs ? WSB / 2 : WSB;\n      const uint8_t* ws3 = wsrc + hhalf * (WSB / 2); const uint8_t* xs3 = xsrc; const size_t xst3 = (size_t)WCH * npad * 128;\n#endif\n      for (int c = 0; c < (split ? NCH / 2 : NCH); c += WCH, sq++) {\n#if PF4\n        const int s = sl4;\n#else\n        const int s = sq % NSL;\n#endif\n#ifdef PROF\n        const unsigned long long tem = gtime();\n#endif\n#if PF4\n        if (sq >= NSL) { mbwait(empty + s * 8, pa4); ring_fence(); }\n#else\n        if (sq >= NSL) { mbwait(empty + s * 8, ((sq / NSL) - 1) & 1); ring_fence(); }\n#endif\n#ifdef PROF\n        pemp += gtime() - tem;\n#endif\n        const bool pre = ewf && sq < NSL;\n        #if HU\n        if (lane == 0 && !pre && (!HD1 || c == 0)) { sm->hdr[s] = Hdr{g, e, rb * UBL + hhalf, ps, c, ntok, (c == 0 ? 1 : 0) | ((!g && rb == 0) ? 4 : 0) | (hs ? 8 : 0), 0}; __threadfence_block(); }\n#else\n        if (lane == 0 && !pre && (!HD1 || c == 0)) { sm->hdr[s] = Hdr{g, e, rb, ps, c, ntok, (c == 0 ? 1 : 0) | ((!g && rb == 0) ? 4 : 0) | (split ? 8 : 0) | (half << 4), 0}; __threadfence_block(); }\n#endif\n        const uint32_t dst = sbase + s * GSB, fb = full + s * 8;\n#if TMA\n        if (lane == 0 && !pre) {\n          uint32_t bytes = 0;\n#ifndef NOACT\n          bytes += WCH * (x1 ? binr : rows) * 128 * (split ? 2 : 1);\n#endif\n#ifndef NOWGT\n#if HU\n          bytes += wby;\n#else\n          bytes += WSB;\n#endif\n#endif\n          expect_tx(fb, bytes);\n#ifndef NOWGT\n#pragma unroll\n#ifdef WEF\n#if C1W\n#if PF3\n          bulk_pn(dst + ASB, ws3, wby, fb, pol0);\n#else\n          bulk_ef(dst + ASB, wsrc + (size_t)(c / WCH) * WSB, WSB, fb);\n#endif\n#else\n          for (int b2 = 0; b2 < UBL; b2++) bulk_ef(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * bstr + c) * WREC, WCH * WREC, fb);\n#endif\n#else\n          for (int b2 = 0; b2 < UBL; b2++) bulk(dst + ASB + b2 * WCH * WREC, wsrc + ((size_t)b2 * bstr + c) * WREC, WCH * WREC, fb);\n#endif\n#endif\n        }\n        if (!gok) {  // FG: every CTA has gathered its activation rows\n          if (lane == 0) { const int G = gridDim.x; while (ldacq(p.ctr + C_G) < G) __nanosleep(32); }\n          __syncwarp();\n          asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n          gok = true;\n        }\n#if BZ\n        if (binr > rows && c < NSL * WCH)\n#pragma unroll\n          for (int cc = 0; cc < WCH; cc++)\n            for (int r = rows; r < binr; r += 4) *(uint4*)(smem + s * GSB + (cc * binr + r) * 128 + lane * 16) = make_uint4(0u, 0u, 0u, 0u);\n#endif\n        if (lane == 0) {\n#ifndef NOACT\n#pragma unroll\n#ifdef AEL\n          for (int cc = 0; cc < WCH; cc++) bulk_el(dst + cc * XB, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);\n#else\n#if C1X\n#if PF3\n          if (x1) bulk(dst, xs3, WCH * binr * 128, fb);\n#else\n          if (x1) bulk(dst, xsrc + (size_t)c * npad * 128, WCH * binr * 128, fb);\n#endif\n          else\n#pragma unroll\n            for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * binr * 128, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);\n#else\n          for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * XB, xsrc + (size_t)(c + cc) * npad * 128, rows * 128, fb);\n#endif\n          if (split)\n#pragma unroll\n            for (int cc = 0; cc < WCH; cc++) bulk(dst + cc * XB + 4096, xsrc + (size_t)(NCH / 2 + c + cc) * npad * 128, rows * 128, fb);\n#endif\n#endif\n        }\n#else\n        for (int cc = 0; cc < WCH; cc++)\n          for (int k = lane; k < rows * 8; k += 32) cp16(dst + cc * XB + k * 16, xsrc + (size_t)(c + cc) * npad * 128 + k * 16);\n        for (int b2 = 0; b2 < UBL; b2++)\n          for (int k = lane; k < WCH * WREC / 16; k += 32) cp16(dst + ASB + b2 * WCH * WREC + k * 16, wsrc + ((size_t)b2 * bstr + c) * WREC + k * 16);\n        cpa_arrive(fb);\n#endif\n#if PF3\n        ws3 += WSB; xs3 += xst3;\n        if (c == NSL * WCH && lane == 0) { if (pvc >= 0) red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8)); pvc = (g ? C_W2E + e : e) | (hs ? 256 : 0); }\n#endif\n#if PF4\n        if (++sl4 == NSL) { sl4 = 0; pa4 ^= 1; }\n#endif\n      }\n#endif\n      u = __shfl_sync(0xffffffffu, nx, 0);\n    }\n#if PFAST && TMA\n    if (lane == 0) { if (sq >= NSL) mbwait(empty + sl * 8, pa); sm->hdr[sl].g = -1; mbarrive(full + sl * 8); }\n#else\n    const int s = sq % NSL;\n    if (sq >= NSL) mbwait(empty + s * 8, ((sq / NSL) - 1) & 1);\n    if (lane == 0) sm->hdr[s].g = -1;\n#endif\n#if TMA\n#if !(PFAST && TMA)\n    if (lane == 0) mbarrive(full + s * 8);\n#endif\n#endif\n#ifdef PROF\n    PSET(2, gtime());\n    if (lane == 0) { PB(4, gtime()); PB(10, pemp); PB(11, pdep); }\n#endif\n  } else {  // consumers: two warpgroups, warp wid owns tile wid of every unit\n#if LDEF && !XFG\n    { const uint16_t* sl_ = (const uint16_t*)((const RouteMeta*)metadata + 1);\n      const int tot_ = sm->off[NLOC - 1] + sm->cnt[NLOC - 1];\n      for (int i = tid; i < tot_; i += NCW * 32) list[i] = sl_[i];\n      asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory"); }\n#endif\n    int qs = 0;\n#ifdef PROF\n    int nu = 0;\n#endif\n    for (;;) {\n      const int s = qs % NSL;\n      mbwait(full + s * 8, (qs / NSL) & 1);\n      Hdr h = sm->hdr[s];\n#ifdef PROF\n      const unsigned long long tus = (wid == 0) ? gtime() : 0ull;\n      const unsigned long long fw0 = (wid == 0 && blockIdx.x < 132) ? g_fw[blockIdx.x] : 0ull;\n#endif\n      h.g = __shfl_sync(0xffffffffu, h.g, 0);  // DQ2: uniform branch conditions keep qs / ring descriptors uniform\n      if (h.g < 0) break;\n      const int n8 = __shfl_sync(0xffffffffu, (h.ntok + 7) >> 3, 0);\n      int qq = qs;  // DQ2: per-unit copy; qs advances uniformly below\n#if HU\n      if (wid >= 8 && (__shfl_sync(0xffffffffu, h.flags, 0) & 8)) unit_skip(full, empty, qq); else\n#endif\n#if TS\n      const int hfl = __shfl_sync(0xffffffffu, h.flags, 0);\n#if MSN && TMA\n      if (hfl & 8) { if (n8 <= 1) unit_msk<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h, kred);\n                     else unit_msk<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h, kred); } else\n#endif\n#endif\n#ifdef MEMONLY\n      unit_mem(p, full, empty, qq, lane, h);\n      if (0)\n#endif\n#if NI\n#if BINX\n      if (n8 <= 1) unit_ni<8, 1>(qq, s);\n      else if (n8 <= 2) unit_ni<16, 1>(qq, s);\n      else if (n8 == 3) unit_ni<24, 0>(qq, s);\n      else if (n8 == 4) unit_ni<32, 0>(qq, s);\n      else if (n8 <= 6) unit_ni<48, 0>(qq, s);\n      else unit_ni<64, 0>(qq, s);\n#else\n      if (n8 <= 1) unit_ni<8, 1>(qq, s);\n      else if (n8 <= 2) unit_ni<16, 1>(qq, s);\n      else if (n8 <= 4) unit_ni<32, 0>(qq, s);\n      else unit_ni<64, 0>(qq, s);\n#endif\n      if (0) {}\n#elif DOR == 1 && TMA\n      if (n8 <= 2) { if (n8 <= 1) unit_ms<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h); else unit_ms<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h); }\n      else { if (n8 <= 4) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h); else UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h); }\n      if (0) {}\n#elif DOR == 2 && TMA\n      if (n8 > 4) UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      else if (n8 > 2) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      else if (n8 > 1) unit_ms<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      else unit_ms<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      if (0) {}\n#else\n#if MS_ON(8)\n      if (n8 <= 1) unit_ms<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#else\n      if (n8 <= 1) unit<8>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#endif\n#if MS_ON(16)\n      else if (n8 <= 2) unit_ms<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#else\n      else if (n8 <= 2) unit<16>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#endif\n#if MS_ON(32)\n      else if (n8 <= 4) unit_ms<32>(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#else\n#if BINX\n      else if (n8 == 4) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#else\n      else if (n8 <= 4) UNIT_W(32)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#endif\n#endif\n#if BINX\n      else if (n8 > 6) UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      else if (n8 == 3) UNIT_W(24)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n      else if (n8 <= 6) UNIT_W(48)(p, sm, list, sbase, full, empty, qq, wid, lane, h);\n#else\n      else if (n8 <= 8) { if constexpr (TPX >= 64) UNIT_W(64)(p, sm, list, sbase, full, empty, qq, wid, lane, h); }\n#endif\n      else if (n8 <= 16) { if constexpr (TPX >= 128) unit<128>(p, sm, list, sbase, full, empty, qq, wid, lane, h); }\n      else { if constexpr (TPX >= 256) unit<256>(p, sm, list, sbase, full, empty, qq, wid, lane, h); }\n#endif\n#ifdef PROF\n      if (wid == 0 && lane == 0) {\n        if (nu < 37 && blockIdx.x < 132) { const unsigned long long te = gtime();\n          PB(16 + 3 * nu, tus); PB(17 + 3 * nu, (te - tus) | ((g_ep[blockIdx.x] - tus) << 32));\n          PB(18 + 3 * nu, ((unsigned long long)((unsigned)h.g | ((unsigned)h.e << 1) | ((unsigned)(n8 | TSX) << 8) | ((unsigned)h.rb << 16) | ((unsigned)h.ps << 24))) | ((g_fw[blockIdx.x] - fw0) << 32)); }\n        nu++;\n      }\n#endif\n#if TS\n      qs += (hfl & 8) ? NCH / WCH / 2 : NCH / WCH;\n#else\n      qs += NCH / WCH;\n#endif\n    }\n#ifdef PROF\n    PSET(2, gtime());\n    if (wid == 0 && lane == 0) { PB(5, gtime()); PB(12, nu); }\n#endif\n  }\n  // A separate same-stream finalizer waits for the whole kernel. Counters are\n  // fresh for each invocation, so no global spin/last-arriver reset is needed here.\n  __syncthreads();\n  if (tid == NCW * 32 && pvc >= 0) red_rel(p.ctr + (pvc & 255), NCW >> (pvc >> 8));  // last unit of this CTA\n  if (tid == NSL) asm volatile("mbarrier.inval.shared::cta.b64 [%0];\\n" :: "r"(empty + DNO) : "memory");\n  if (tid < NSL) {\n    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\\n" :: "r"(full + tid * 8) : "memory");\n    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\\n" :: "r"(empty + tid * 8) : "memory");\n  }\n#ifdef PROF\n  if (tid == 0) PB(13, gtime());\n#endif\n#if XFF\n  // WS-MOE2 fused finalizer: once every CTA has finished (all y rows written), CTA b finalizes tokens b, b + G, ...\n  // out[t] = bf16(sum_k s_k * (y_k w) * rsqrt(mean((y_k w)^2) + eps)), G61 element order, FP32.\n#if XFF != 3\n  if (tid == 0) { __threadfence(); red_rel(p.ctr + C_DONE, 1); }\n#endif\n  if (p.out) {\n    float* ssw = (float*)smem;          // [16][8] (ring area: idle now)\n    float* coef = ssw + 16 * 8;\n    const bool act = tid < 512;\n    const int c0 = (tid & 511) * 8;\n    const int lo = p.lo;\n    float w[8];\n    {\n      const float4 a = *(const float4*)(p.nw + c0), b = *((const float4*)(p.nw + c0) + 1);\n      w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;\n    }\n#if XFF != 3\n    if (tid == 0) { const int G = gridDim.x; while (ldacq(p.ctr + C_DONE) < G) __nanosleep(32); }\n    __syncthreads();\n#endif\n#if FTK\n    int* tkb = (int*)(ssw + 16 * 8 + 8);\n    unsigned* lvb = (unsigned*)(coef + 9);  // w165: live-route mask in its own word (tkb at coef + 8 is read after the claim barrier, with no barrier before the next mask write)\n    const bool ftk = p.M > gridDim.x;\n    for (int tk = ftk ? (blockIdx.x < p.M ? blockIdx.x : p.M) : blockIdx.x; tk < p.M; ) {\n#else\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n#endif\n#if XFF == 3 && FL\n      if (wid == 0) {  // wait for the W2 units of this token\'s local experts; the rest of the CTA reads one word\n        bool l = false;\n        if (lane < 8) {\n          const int g = p.ids[tk * 8 + lane];\n          const float twl = p.tw[tk * 8 + lane];  // same round trip as ids\n          l = g >= lo && g < lo + NLOC;\n          coef[lane] = twl;\n          if (l) { const int e = g - lo, tgt = NRB2 * sm->np[e] * NCW; while (ldacq(p.ctr + C_W2E + e) < tgt) __nanosleep(32); }\n        }\n        const unsigned m = __ballot_sync(0xffffffffu, l);\n        if (lane == 0) *lvb = m;\n      }\n      __syncthreads();\n      const unsigned live = *lvb;\n#else\n#if XFF == 3\n      if (tid < 8) {  // wait for the W2 units of this token\'s local experts (every consumer warp of each unit arrives)\n        const int g = p.ids[tk * 8 + tid];\n        if (g >= lo && g < lo + NLOC) { const int e = g - lo, tgt = NRB2 * sm->np[e] * NCW; while (ldacq(p.ctr + C_W2E + e) < tgt) __nanosleep(32); }\n      }\n      __syncthreads();\n#endif\n      unsigned live = 0;\n#pragma unroll\n      for (int k = 0; k < 8; k++) { const int g = p.ids[tk * 8 + k]; if (g >= lo && g < lo + NLOC) live |= 1u << k; }\n#endif\n      uint4 yv[8];\n#pragma unroll\n      for (int k = 0; k < 8; k++) yv[k] = (act && ((live >> k) & 1)) ? *(const uint4*)(p.y + (size_t)(tk * 8 + k) * HD + c0) : make_uint4(0u, 0u, 0u, 0u);  // L1-cacheable: a line of y is read once, behind the W2 acquire and the CTA barrier\n#pragma unroll\n      for (int k = 0; k < 8; k++) {\n        float a = 0.f;\n        // Route presence is uniform across this CTA; nonlocal rows contribute exact zero.\n        if ((live >> k) & 1) {\n          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n          for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * w[j]; a += z * z; }\n#pragma unroll\n          for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n        }\n        if (lane == 0 && act) ssw[wid * 8 + k] = a;\n      }\n      __syncthreads();\n      if (tid < 8) {\n        float sum = 0.f;\n        for (int i = 0; i < 16; i++) sum += ssw[i * 8 + tid];\n#if FL\n        coef[tid] = ((live >> tid) & 1) ? rsqrtf(sum * (1.f / HD) + 1e-8f) * coef[tid] : 0.f;\n#else\n        coef[tid] = ((live >> tid) & 1) ? rsqrtf(sum * (1.f / HD) + 1e-8f) : 0.f;\n#endif\n      }\n      __syncthreads();\n      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n      for (int k = 0; k < 8; k++) {\n        if ((live >> k) & 1) {\n#if FL\n          const float r = coef[k];\n          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n          for (int j = 0; j < 8; j++) acc[j] += (__bfloat162float(h[j]) * w[j]) * r;\n#else\n          const float r = coef[k], sk = p.tw[tk * 8 + k];\n          const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n          for (int j = 0; j < 8; j++) acc[j] += ((__bfloat162float(h[j]) * w[j]) * r) * sk;\n#endif\n        }\n      }\n      uint4 ov;\n      __nv_bfloat16* oh = (__nv_bfloat16*)&ov;\n#pragma unroll\n      for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[j]);\n      if (act) *(uint4*)(p.out + (size_t)tk * HD + c0) = ov;\n      __syncthreads();\n#if FTK\n      if (ftk) {\n        if (tid == 0) *tkb = gridDim.x + atomicAdd(p.ctr + C_DONE, 1);\n        __syncthreads();\n        tk = *tkb;\n      } else tk += gridDim.x;\n#endif\n    }\n  }\n#endif\n#ifdef PROF\n  if (tid == 0) { PB(6, gtime()); PB(8, clock64()); }\n#endif\n}\n\nstatic int g_gridX = 0;\n#if DD == 3\n// w22: the shared-window base of moe_x, read once on the device, for the descriptor table in the kernel parameters.\nstatic uint32_t g_sb = 0;\n__global__ void sb_probe(uint32_t* o) {\n  extern __shared__ __align__(1024) uint8_t smem[];\n  if (threadIdx.x == 0) o[blockIdx.x] = (uint32_t)__cvta_generic_to_shared(smem);\n}\n#endif\nstatic size_t smem_x(int M) { return (size_t)SMO + sizeof(Sm) + (size_t)M * 8 * 2 + 1024 + (TS ? 8192 + 16 : 0); }\n\n#ifdef PROF\ntorch::Tensor prof_t() { void* a; C10_CUDA_CHECK(cudaGetSymbolAddress(&a, g_prof));\n  return torch::from_blob(a, {132 * 128}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA)); }\ntorch::Tensor xprof_t() { void* a; C10_CUDA_CHECK(cudaGetSymbolAddress(&a, g_xprof));\n  return torch::from_blob(a, {512 * 4}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA)); }\n#endif\nvoid setup() {\n  int dev, mx;\n  C10_CUDA_CHECK(cudaGetDevice(&dev));\n  C10_CUDA_CHECK(cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));\n  C10_CUDA_CHECK(cudaDeviceGetAttribute(&g_gridX, cudaDevAttrMultiProcessorCount, dev));\n  TORCH_CHECK(smem_x(512) <= mx, "G59 shared-memory capacity");\n  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_x, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));\n  cudaFuncAttributes info;\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&info, moe_x));\n#if DD == 3\n  {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(sb_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));\n    uint32_t* po; static uint32_t ph[1024];\n    TORCH_CHECK(g_gridX <= 1024, "grid");\n    C10_CUDA_CHECK(cudaMalloc(&po, g_gridX * sizeof(uint32_t)));\n    sb_probe<<<g_gridX, NTH, smem_x(512)>>>(po);\n    C10_CUDA_CHECK(cudaDeviceSynchronize());\n    C10_CUDA_CHECK(cudaMemcpy(ph, po, g_gridX * sizeof(uint32_t), cudaMemcpyDeviceToHost));\n    C10_CUDA_CHECK(cudaFree(po));\n    for (int i = 1; i < g_gridX; i++) TORCH_CHECK(ph[i] == ph[0], "shared window base differs per CTA");\n    g_sb = ph[0];\n  }\n#endif\n  for (int m : {128, 256, 512}) {\n    int active = 0;\n    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_x, NTH, smem_x(m)));\n    TORCH_CHECK(active >= 1, "G59 persistent grid requires one resident block per SM");\n    printf("G59 M=%d regs=%d local=%zu shared=%zu active_blocks=%d\\n", m, info.numRegs, info.localSizeBytes, smem_x(m), active);\n  }\n}\nvoid run(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,\n         torch::Tensor g1, torch::Tensor g2, torch::Tensor xg, torch::Tensor ig,\n         torch::Tensor y, torch::Tensor ctr, torch::Tensor metadata, torch::Tensor rank, torch::Tensor local_ids, int64_t lo) {\n  const int M = x.size(0);\n  TORCH_CHECK(g_gridX > 0 && M >= 1 && M <= 512 && M * 8 * 3 + 4096 <= RING, "G59 route capacity/setup");\n  auto st = at::cuda::getCurrentCUDAStream();\n  TORCH_CHECK(metadata.numel() >= sizeof(RouteMeta) + (size_t)M * 8 * 4, "G59 metadata capacity");\n  TORCH_CHECK(rank.numel() == 1 && local_ids.numel() == M * 8 && ctr.numel() >= (XFF == 3 ? 96 : 64), "L72 rank/remap capacity");\n#if XFG\n  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr<int>(), 0, (XFF == 3 ? 96 : 64) * sizeof(int), st));  // fresh counters (no xgather)\n#else\n  if (M > g_gridX) {\n  xgather_512<<<EW ? min((M * 8 + 15) / 16, EW) : (M * 8 + 15) / 16 + XZ * NLOC, 512, sizeof(Sm) + (size_t)M * 8 * 3, st>>>((const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>());\n  } else {\n  xgather<<<EW ? min((M * 8 + 7) / 8, EW) : (M * 8 + 7) / 8 + XZ * NLOC, NTH, sizeof(Sm) + (size_t)M * 8 * 3, st>>>((const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>());\n  }\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n#endif\n  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),\n      xg.data_ptr<uint8_t>(), ig.data_ptr<uint8_t>(), ids.data_ptr<int>(), nullptr, nullptr,\n      (__nv_bfloat16*)y.data_ptr(), nullptr, nullptr, ctr.data_ptr<int>(), M, (int)lo, nullptr,\n      (const __nv_bfloat16*)x.data_ptr(), xg.data_ptr<uint8_t>(), rank.data_ptr<int>()};\n#if DD == 3\n  for (int b_ = 0; b_ < DTN; b_++) for (int s_ = 0; s_ < NSL; s_++) for (int q_ = 0; q_ < 16; q_++)\n    p.dt[b_][s_][q_] = 0x4000004000000000ull | (unsigned long long)(((g_sb + s_ * GSB) >> 4) + 0x10000u + (((q_ >> 2) * XN(MSN == 16 ? (b_ ? 64 : 32) : (8 << b_)) + (q_ & 3) * 32) >> 4));\n#endif\n#ifndef XONLY\n#if XPDL\n  {\n    cudaLaunchConfig_t c = {};\n    c.gridDim = dim3(g_gridX); c.blockDim = dim3(NTH); c.dynamicSmemBytes = smem_x(M); c.stream = st;\n    cudaLaunchAttribute at[1];\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;\n    c.attrs = at; c.numAttrs = 1;\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&c, moe_x, p, (const uint8_t*)metadata.data_ptr<uint8_t>()));\n  }\n#else\n  moe_x<<<g_gridX, NTH, smem_x(M), st>>>(p, metadata.data_ptr<uint8_t>());\n#endif\n#endif\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid run2(torch::Tensor x, torch::Tensor ids, torch::Tensor w1, torch::Tensor w2,\n         torch::Tensor g1, torch::Tensor g2, torch::Tensor xg, torch::Tensor ig,\n         torch::Tensor y, torch::Tensor ctr, torch::Tensor metadata, torch::Tensor rank, torch::Tensor local_ids, torch::Tensor tw, torch::Tensor nwf, torch::Tensor out, int64_t lo) {\n  TORCH_CHECK(XFF && nwf.numel() == HD && nwf.dtype() == torch::kFloat32 && tw.numel() == x.size(0) * 8, "run2 needs FF");\n  const int M = x.size(0);\n  TORCH_CHECK(g_gridX > 0 && M >= 1 && M <= 512 && M * 8 * 3 + 4096 <= RING, "G59 route capacity/setup");\n  auto st = at::cuda::getCurrentCUDAStream();\n  TORCH_CHECK(metadata.numel() >= sizeof(RouteMeta) + (size_t)M * 8 * 4, "G59 metadata capacity");\n  TORCH_CHECK(rank.numel() == 1 && local_ids.numel() == M * 8 && ctr.numel() >= (XFF == 3 ? 96 : 64), "L72 rank/remap capacity");\n#if XFG\n  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr<int>(), 0, (XFF == 3 ? 96 : 64) * sizeof(int), st));  // fresh counters (no xgather)\n#else\n  if (M > g_gridX) {\n  xgather_512<<<EW ? min((M * 8 + 15) / 16, EW) : (M * 8 + 15) / 16 + XZ * NLOC, 512, sizeof(Sm) + (size_t)M * 8 * 3, st>>>((const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>());\n  } else {\n  xgather<<<EW ? min((M * 8 + 7) / 8, EW) : (M * 8 + 7) / 8 + XZ * NLOC, NTH, sizeof(Sm) + (size_t)M * 8 * 3, st>>>((const __nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), M, rank.data_ptr<int>(), xg.data_ptr<uint8_t>(), metadata.data_ptr<uint8_t>(), local_ids.data_ptr<int>(), ctr.data_ptr<int>());\n  }\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n#endif\n  P p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), g1.data_ptr<float>(), g2.data_ptr<float>(),\n      xg.data_ptr<uint8_t>(), ig.data_ptr<uint8_t>(), ids.data_ptr<int>(), tw.data_ptr<float>(), nwf.data_ptr<float>(),\n      (__nv_bfloat16*)y.data_ptr(), nullptr, (__nv_bfloat16*)out.data_ptr(), ctr.data_ptr<int>(), M, (int)lo, nullptr,\n      (const __nv_bfloat16*)x.data_ptr(), xg.data_ptr<uint8_t>(), rank.data_ptr<int>()};\n#if DD == 3\n  for (int b_ = 0; b_ < DTN; b_++) for (int s_ = 0; s_ < NSL; s_++) for (int q_ = 0; q_ < 16; q_++)\n    p.dt[b_][s_][q_] = 0x4000004000000000ull | (unsigned long long)(((g_sb + s_ * GSB) >> 4) + 0x10000u + (((q_ >> 2) * XN(MSN == 16 ? (b_ ? 64 : 32) : (8 << b_)) + (q_ & 3) * 32) >> 4));\n#endif\n#ifndef XONLY\n#if XPDL\n  {\n    cudaLaunchConfig_t c = {};\n    c.gridDim = dim3(g_gridX); c.blockDim = dim3(NTH); c.dynamicSmemBytes = smem_x(M); c.stream = st;\n    cudaLaunchAttribute at[1];\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;\n    c.attrs = at; c.numAttrs = 1;\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&c, moe_x, p, (const uint8_t*)metadata.data_ptr<uint8_t>()));\n  }\n#else\n  moe_x<<<g_gridX, NTH, smem_x(M), st>>>(p, metadata.data_ptr<uint8_t>());\n#endif\n#endif\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// WS-MOE2 finalizer (replaces the Triton G61 kernel): out[t] = bf16(sum_k s_k * (y_k w) * rsqrt(mean((y_k w)^2) + eps))\n// over the token\'s local routes, FP32, G61 element order (y = x w; y * rsqrt(var + eps); acc += y * s). All live route\n// rows are loaded at once. With PDL the grid is queued behind moe_x and waits (griddepcontrol.wait) before reading y.\n__global__ void __launch_bounds__(512) fin_k(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ nwb,\n                                             const float* __restrict__ tw, const int* __restrict__ ids, const int* __restrict__ rank,\n                                             __nv_bfloat16* __restrict__ out) {\n  __shared__ float ssw[16][8];\n  __shared__ float coef[8];\n  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, c0 = tid * 8;\n  const int lo = rank[0];\n  unsigned live = 0;\n#pragma unroll\n  for (int k = 0; k < 8; k++) { const int g = ids[tk * 8 + k]; if (g >= lo && g < lo + NLOC) live |= 1u << k; }\n  const uint4 wr = *(const uint4*)(nwb + c0);\n  const __nv_bfloat16* wh = (const __nv_bfloat16*)&wr;\n  float w[8];\n#pragma unroll\n  for (int j = 0; j < 8; j++) w[j] = __bfloat162float(wh[j]);\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n  uint4 yv[8];\n#pragma unroll\n  for (int k = 0; k < 8; k++) yv[k] = ((live >> k) & 1) ? __ldcg((const uint4*)(y + (size_t)(tk * 8 + k) * HD + c0)) : make_uint4(0u, 0u, 0u, 0u);\n#pragma unroll\n  for (int k = 0; k < 8; k++) {\n    const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n    float a = 0.f;\n#pragma unroll\n    for (int j = 0; j < 8; j++) { const float z = __bfloat162float(h[j]) * w[j]; a += z * z; }\n#pragma unroll\n    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);\n    if (lane == 0) ssw[wid][k] = a;\n  }\n  __syncthreads();\n  if (tid < 8) {\n    float sum = 0.f;\n    for (int i = 0; i < 16; i++) sum += ssw[i][tid];\n    coef[tid] = ((live >> tid) & 1) ? rsqrtf(sum * (1.f / HD) + 1e-8f) : 0.f;\n  }\n  __syncthreads();\n  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n  for (int k = 0; k < 8; k++) {\n    if ((live >> k) & 1) {\n      const float r = coef[k], sk = tw[tk * 8 + k];\n      const __nv_bfloat16* h = (const __nv_bfloat16*)&yv[k];\n#pragma unroll\n      for (int j = 0; j < 8; j++) acc[j] += ((__bfloat162float(h[j]) * w[j]) * r) * sk;\n    }\n  }\n  uint4 ov;\n  __nv_bfloat16* oh = (__nv_bfloat16*)&ov;\n#pragma unroll\n  for (int j = 0; j < 8; j++) oh[j] = __float2bfloat16(acc[j]);\n  *(uint4*)(out + (size_t)tk * HD + c0) = ov;\n}\n\nvoid fin(torch::Tensor y, torch::Tensor nw, torch::Tensor tw, torch::Tensor ids, torch::Tensor rank, torch::Tensor out, int64_t pdl) {\n  const int M = out.size(0);\n  TORCH_CHECK(y.numel() >= (int64_t)M * 8 * HD && nw.numel() == HD && tw.numel() == M * 8 && ids.numel() == M * 8, "fin shapes");\n  cudaLaunchConfig_t c = {};\n  c.gridDim = dim3(M); c.blockDim = dim3(512); c.dynamicSmemBytes = 0; c.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;\n  c.attrs = at; c.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fin_k, (const __nv_bfloat16*)y.data_ptr(), (const __nv_bfloat16*)nw.data_ptr(),\n                                    tw.data_ptr<float>(), ids.data_ptr<int>(), rank.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr()));\n}\n'
_MC_MM_R5 = True  # mm_k source decodes the rot5 word layout
_MC_MM_CPP = ("\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint mm_setup_py();\nint mm_launch_py("
              + ", ".join(["int64_t"] * 13) + ", int T, int64_t stream);\n")
_MC_MM_BUILD = dict(cpp_sources=_MC_MM_CPP, cuda_sources=_MC_MM_CUDA, functions=["mm_setup_py", "mm_launch_py"],
                    extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a", "-DSELFRESET=1",
                                       "-DVSC=16", "-DFCS=1", "-DSRE=1", "-DSRF=0",
                                       "-DSRT=480", "-DFLB=0", "-DS5=1"],
                    no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
_MC_DQ_BUILD = dict(cpp_sources=["void setup();", "void run(" + ",".join(["torch::Tensor"] * 13) + ",int64_t);",
                                  "void run2(" + ",".join(["torch::Tensor"] * 16) + ",int64_t);"],
                    cuda_sources=_MC_DQ_CUDA, functions=["setup", "run", "run2"],
                    extra_cuda_cflags=["-O3", "-lineinfo", "-DNCW=16", "-gencode=arch=compute_90a,code=sm_90a", "-DXFG=0",
                                       "-DXPOS=1", "-DRPF=1", "-DXFF=3", "-DFINPDL=0", "-DHU=24"],
                    verbose=False)
_MC_BUILDS = {"mm": ('okc_w232_c8_mm_v1', _MC_MM_BUILD), "dq": ('okc_w165_lz_dq_v1', _MC_DQ_BUILD)}
_MC_S5_FLAGS = ('-DS5=1',)
_mc_pending = {}
_MC_ACTIVE = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
if _MC_ACTIVE:
    _mc_pool = _mc_Pool(max_workers=3)
    for _mc_key, (_mc_name, _mc_kw) in _MC_BUILDS.items():
        _mc_pending[_mc_key] = _mc_pool.submit(_g42_load_inline, _mc_name, **_mc_kw)


def _mc_module(key):
    fut = _mc_pending.get(key)
    if fut is not None:
        try:
            return fut.result()
        except Exception as exc:
            print("WS-MOEC build", key, "failed:", repr(exc)[:300])
    name, kw = _MC_BUILDS[key]
    return _g42_load_inline(name, **kw)


# rot5: per register, per code bit (mantissa, e0, e1, sign) right-rotation; g42 placement order (register, half).
_MC_ROT5 = ((0, 0, 0, 0), (6, 6, 6, 6), (12, 12, 12, 12), (2, 10, 10, 10))
_MC_SLOTS = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1))


def _mc_r5_word(old):
    w = torch.zeros_like(old)
    for k, h in _MC_SLOTS:
        de, ds = _G42_ROT[k]
        for b, tgt in enumerate((6, 7, 8, 15)):
            bit = (old >> ((tgt + 16 * h - (ds if b == 3 else de)) % 32)) & 1
            w = w | (bit << ((tgt + 16 * h - _MC_ROT5[k][b]) % 32))
    return w


def _mc_n8_pos(k, p):
    # w22: stream bit of register k, position p, in the 8-op word layout (x = mux(0x32233223, q, rot4 q); windows q, x << 6, x, rot10 x)
    sel = lambda r: (r % 32) if (0x32233223 >> (r % 32)) & 1 else (r - 4) % 32
    return (p, sel(p - 6), sel(p), sel(p - 10))[k]


def _mc_n8_word(old):
    w = torch.zeros_like(old)
    for k, h in _MC_SLOTS:
        de, ds = _G42_ROT[k]
        for b, tgt in enumerate((6, 7, 8, 15)):
            bit = (old >> ((tgt + 16 * h - (ds if b == 3 else de)) % 32)) & 1
            w = w | (bit << _mc_n8_pos(k, tgt + 16 * h))
    return w


def _mc_relayout(W):
    """g52 records [E, ..., 576]: re-place the code bits of the 512 B of A-fragment words (scales untouched)."""
    out = W.clone()
    for e in range(W.shape[0]):
        rec = out[e].view(-1, 576)
        words = rec[:, :512].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neww = _mc_gx_word(_mc_r5_word(words))
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        rec[:, :512] = neww.view(-1, 512)
    return out


def _mc_relayout_g42(W):
    """G42 pieces [E, ..., 2304]: re-place the code bits of the 2048 B of A-fragment words (scales untouched)."""
    out = W.clone()
    for e in range(W.shape[0]):
        r = out[e].view(-1, 2304)
        words = r[:, :2048].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neww = _mc_r5_word(words)
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        r[:, :2048] = neww.view(-1, 2048)
    return out


def _mc_s5(W):
    """w23 S5, lossless repack of mm_k's block scales: G42 pieces [E, ..., 2304] -> [E, ..., 2224] (256 B -> 176 B of scales).
    Code c = 96 - 4 sel + 5-bit index; sel is per lane and row half. 11 groups of 4 words: three lane words (chunks 0-2 of two
    row halves, 5-bit fields, bits 15 / 31 = sel), then chunk 3 of those lanes. Weights that do not fit (wide scales) raise, and
    the caller keeps the exact non-mm path."""
    sh = W.shape
    out = torch.empty((*sh[:-1], 2224), dtype=torch.uint8, device=W.device)
    for e in range(sh[0]):
        r = W[e].reshape(-1, 2304)
        s = r[:, 2048:].view(-1, 32, 8).to(torch.int64)
        idx = torch.zeros_like(s)
        sel = []
        for h in (0, 1):
            f = s[..., h::2]
            lo = f.amin(-1) < 96
            idx[..., h::2] = f - (96 - 4 * lo.to(torch.int64)).unsqueeze(-1)
            sel.append(lo.to(torch.int64))
        if bool(((idx < 0) | (idx > 31)).any()):
            raise ValueError("block scales outside the S5 window")
        A = (idx[..., 0] | (idx[..., 2] << 5) | (idx[..., 4] << 10) | (sel[0] << 15)
             | (idx[..., 1] << 16) | (idx[..., 3] << 21) | (idx[..., 5] << 26) | (sel[1] << 31))
        B = idx[..., 6] | (idx[..., 7] << 16)
        grp = torch.zeros((s.shape[0], 11, 4), dtype=torch.int64, device=W.device)
        for lane in range(32):
            g, i = lane // 3, lane % 3
            grp[:, g, i] = A[:, lane]
            grp[:, g, 3] |= B[:, lane] << (5 * i)
        grp = torch.where(grp >= 2 ** 31, grp - 2 ** 32, grp).to(torch.int32).contiguous().view(torch.uint8).view(-1, 176)
        out[e] = torch.cat((r[:, :2048], grp), -1).view(sh[1:-1] + (2224,))
    return out


def _mc_relayout_n8(W):
    """G42 pieces [E, ..., 2304]: code bits in the 8-op word layout, for mm_k's 2-n-tile tiles (scales untouched)."""
    out = W.clone()
    for e in range(W.shape[0]):
        r = out[e].view(-1, 2304)
        words = r[:, :2048].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neww = _mc_n8_word(words)
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        r[:, :2048] = neww.view(-1, 2048)
    return out


def _mc_slot_order(W):
    """[E, blocks, 64 chunks, 8, 576] -> same shape in memory order [E, units, 16 slots, 2 blocks, 4 chunks, 4608 B]."""
    E, B = W.shape[0], W.shape[1]
    return W.view(E, B // 2, 2, 16, 4, 8 * 576).permute(0, 1, 3, 2, 4, 5).contiguous().view(W.shape)



def _mc_gx_word(r):
    # w63: r5 word -> stored word p with four masks per word: a0 = p, a1 = rot8 p ^ p << 2, a2 = rot12 p, a3 = rot8 p ^ p << 6, all & 0x81C081C0.
    # A GF(2) linear, invertible re-coding of the same code bits (lossless); the 16 unknown bits below solve the system in order.
    M = 0x81C081C0
    m32 = 0xFFFFFFFF
    b = lambda x, i: (x >> i) & 1
    A0 = r & M
    A1 = (r << 6) & M
    A2 = (((r << 12) | (r >> 20)) & m32) & M
    A3 = (((r << 10) | (r >> 22)) & 0x81808180) | ((r << 2) & 0x00400040)
    p = {}
    for i in (6, 7, 8, 15, 22, 23, 24, 31):
        p[i] = b(A0, i)
        p[(i - 12) % 32] = b(A2, i)
    X, Y = lambda i: b(A1, i), lambda i: b(A3, i)
    p[0] = X(8) ^ p[6]; p[2] = Y(8) ^ p[0]; p[30] = Y(6) ^ p[0]; p[4] = X(6) ^ p[30]; p[5] = X(7) ^ p[31]; p[1] = Y(7) ^ p[31]
    p[13] = X(15) ^ p[7]; p[9] = Y(15) ^ p[7]; p[16] = X(24) ^ p[22]; p[18] = Y(24) ^ p[16]; p[14] = Y(22) ^ p[16]; p[20] = X(22) ^ p[14]
    p[21] = X(23) ^ p[15]; p[17] = Y(23) ^ p[15]; p[29] = X(31) ^ p[23]; p[25] = Y(31) ^ p[23]
    w = 0 * r
    for i in range(32):
        w = w | (p[i] << i)
    return w


def _mc_gx(W, pc):
    """[E, ..., pc] pieces with r5 words in the first 2048 B: words -> _mc_gx_word (scales untouched)."""
    out = W.clone()
    for e in range(W.shape[0]):
        r = out[e].view(-1, pc)
        words = r[:, :2048].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        neww = _mc_gx_word(words)
        neww = torch.where(neww >= 2 ** 31, neww - 2 ** 32, neww).to(torch.int32).contiguous().view(torch.uint8)
        r[:, :2048] = neww.view(-1, 2048)
    return out


_mc_parent_prepare = prepare
_mc_parent_kernel = kernel_fn


def prepare(weights):
    state = _mc_parent_prepare(weights)
    state["mc_mm"] = None
    state["mc_dq"] = None
    if not _MC_ACTIVE:
        return state
    device = weights["w13"].device
    lo = 0  # ep8: this GPU holds experts [0, 32)
    state["mc_rank"] = torch.full((1,), lo, dtype=torch.int32, device=device)
    p42 = state.get("g42_plan")
    if p42 is not None and p42[6] >= lo + 32:
        try:
            with torch.cuda.device(device):
                lib = _mc_module("mm")
                if lib.mm_setup_py() == 0:
                    # SELFRESET: persistent zeroed dependency counters; the last CTA of every launch re-zeroes them
                    # [0, 128): dependency counters; [128, 384): FP32 per-route sums of squares (FCS)
                    state["mc_ctr"] = torch.zeros((384,), dtype=torch.int32, device=device)
                    w1, w2 = p42[1][lo:lo + 32], p42[2][lo:lo + 32]
                    gw1, gw2 = w1, w2
                    if _MC_MM_R5:
                        w1, w2 = _mc_relayout_g42(w1), _mc_relayout_g42(w2)
                    try:
                        # NT=1 tiles in S5 first, NT=2 tiles in G42 bytes behind them (mm_k adds the constant offset)
                        w1, w2 = torch.cat((_mc_gx(_mc_s5(w1), 2224).reshape(-1), _mc_gx(_mc_relayout_g42(gw1), 2304).reshape(-1))), torch.cat((_mc_gx(_mc_s5(w2), 2224).reshape(-1), _mc_gx(_mc_relayout_g42(gw2), 2304).reshape(-1)))
                    except ValueError:  # same source with the byte layout of G42: exact, ~2% slower at bs 8-32
                        kw = dict(_MC_MM_BUILD, extra_cuda_cflags=[f for f in _MC_MM_BUILD["extra_cuda_cflags"] if f not in _MC_S5_FLAGS])
                        lib = _g42_load_inline(_MC_BUILDS["mm"][0] + "_g42", **kw)
                        if lib.mm_setup_py() != 0:
                            raise
                    state["mc_mm"] = (lib, w1, w2,
                                      p42[3][lo:lo + 32].contiguous(), p42[4][lo:lo + 32].contiguous(),
                                      state["norm_w"].float().contiguous())
        except Exception as exc:
            print("WS-MOEC mm unavailable:", repr(exc)[:300])
    p52 = state.get("g52_plan")
    if p52 is not None and p52[6] >= lo + 32:
        try:
            with torch.cuda.device(device):
                mod = _mc_module("dq")
                mod.setup()
                # w9: one weight copy per ring slot: each 256-row unit stored in slot order (lossless byte permutation)
                w1 = _mc_slot_order(_mc_relayout(p52[1][lo:lo + 32]))
                w2 = _mc_slot_order(_mc_relayout(p52[2][lo:lo + 32]))
                state["mc_dq"] = (mod, w1, w2, p52[3][lo:lo + 32].contiguous(), p52[4][lo:lo + 32].contiguous(),
                                  state["norm_w"].float().contiguous())
        except Exception as exc:
            print("WS-MOEC dq unavailable:", repr(exc)[:300])
    torch.cuda.synchronize(device)
    return state


def _mc_mm(x, ids, tw, state):
    lib, w1, w2, g1, g2, nw = state["mc_mm"]
    m = x.shape[0]
    inter = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
    ctr = state["mc_ctr"]  # zero at entry: prepare zeroes it and every launch's last CTA re-zeroes it
    rc = lib.mm_launch_py(w1.data_ptr(), w2.data_ptr(), g1.data_ptr(), g2.data_ptr(), x.data_ptr(), ids.data_ptr(),
                          state["mc_rank"].data_ptr(), tw.data_ptr(), nw.data_ptr(), inter.data_ptr(), y.data_ptr(),
                          out.data_ptr(), ctr.data_ptr(), m, torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"WS-MOEC mm launch failed ({rc})")
    return out


def _mc_dq(x, ids, tw, state, lo):
    mod, w1, w2, g1, g2, nwf = state["mc_dq"]
    m = x.shape[0]
    rows = m * 16 + 32 * 8  # w9: gathered blocks padded to the unit bin (<= 2 c + 8 tokens per expert)
    xg = torch.empty((rows * 8192,), dtype=torch.uint8, device=x.device)
    ig = torch.empty_like(xg)
    y = torch.empty((m * 8, 4096), dtype=torch.bfloat16, device=x.device)
    counters = torch.empty((128,), dtype=torch.int32, device=x.device)  # [0, 96) zeroed by xgather before moe_x
    metadata = torch.empty((8192 + m * 8 * 4,), dtype=torch.uint8, device=x.device)
    local_ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
    out = torch.empty((m, 4096), device=x.device, dtype=x.dtype)
    # moe_x's tail writes out = bf16(sum_k tw * norm(y_k * w)) (G61 formula), lo = 0 (ep8 busiest rank)
    mod.run2(x, ids, w1, w2, g1, g2, xg, ig, y, counters, metadata, state["mc_rank"], local_ids, tw, nwf, out, lo)
    return out


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    m = x.shape[0]
    ok = (cfg["local_start"] == 0 and cfg["local_count"] == 32 and cfg["top_k"] == 8 and cfg["d_hidden"] == 4096
          and cfg["d_expert"] == 4096 and cfg["n_experts"] == 256 and x.is_cuda and x.dtype == torch.bfloat16
          and x.dim() == 2 and x.shape[1] == 4096 and x.is_contiguous())
    if ok and 1 <= m <= 32 and state.get("mc_mm") is not None:
        ids = data["topk_ids"].to(torch.int32).contiguous()
        tw = data["topk_weights"].to(torch.float32).contiguous()
        return _mc_mm(x, ids, tw, state)
    if ok and 33 <= m <= 512 and state.get("mc_dq") is not None:  # WS-TOP25: 33..64 too (was the G62 fallback)
        ids = data["topk_ids"].to(torch.int32).contiguous()
        tw = data["topk_weights"].to(torch.float32).contiguous()
        return _mc_dq(x, ids, tw, state, 0)
    return _mc_parent_kernel(data, state)


# ---------------------------------------------------------------------------------------------------------------------
# WS-TOP25 VG: per-shape graft of vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e, Apache License 2.0).
# Paired H200 probes: its tiny build is ~0.5% faster at M == 1 and its RS-wgmma MAIN build ~1.1% faster at M == 256;
# our mm_k / moe_x paths win at M = 2..32 (1-10%) and are tied or faster elsewhere. Its file text is executed in a
# private module namespace; prepare() only repacks the NVFP4 weights (bit/byte permutations, never requantized).
_VG_SRC = '# okc: problem=muse_moe_w4a16\n"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel.\n\nAlgorithm\n---------\nFor each token, up to ``TOP_K`` of the 256 experts are active, and this rank\nowns ``LOCAL_EXPERTS`` of them. The work is a gated MLP per expert:\n\n1.  Routing (``route`` in the CUDA source): every CTA redundantly builds the\n    same per-expert token lists from ``topk_ids`` -- counts, offsets, and a\n    sorted ``(token, slot)`` entry list -- plus a job list. An expert with\n    more than ``SKINNY_MAX_TOKENS`` tokens becomes one or more *fat* jobs\n    (chunks of ``FAT_MAX_TOKENS`` tokens); the rest become *skinny* jobs.\n    Fat jobs are listed first, largest first.\n2.  Phase A (gate + up, ``GEMM1 + SwiGLU``): each job\'s tokens are\n    multiplied by the expert\'s packed NVFP4 gate/up weights. A *skinny* unit\n    is 16 rows x full K with warps splitting K and ``mma.sync``; a *fat*\n    unit is 256 rows x full K streamed through shared memory in K-stages.\n    The SwiGLU output lands in ``inter`` (bf16).\n3.  Phase B (down, ``GEMM2``): the same jobs run again with the expert\'s\n    down weights, reading ``inter``. The epilogue multiplies by\n    ``1 + post_norm_w`` (the post-expert RMSNorm weight, kept bf16 as given)\n    and writes fp32 rows to ``ybuf`` plus each route\'s sum of squares to\n    ``ss`` (double-buffered per launch generation).\n4.  Final pass: ``out[t] = sum_s topk_w[t, s] * rsqrt(ss[pos] / HIDDEN + eps)\n    * ybuf[pos]``. A grid barrier between the phases and the final pass\n    makes every CTA\'s phase-B writes visible to every CTA.\n\nScheduling: one persistent grid (one CTA per SM) runs both phases. Fat\nunits go first (round-robin over CTAs); skinny units are split by cost so\nevery CTA carries the same total cost, with a small run-time pool of tail\nunits claimed atomically (stream-K). With no fat jobs, phase A\'s last ring\nrefills already prefetch this CTA\'s first phase-B units (cross-phase\nprefill).\n\nWhich kernel runs depends on the batch: ``kernel_fn`` picks one of four\ncompile-time variants of the same source (``MAIN`` / ``TINY`` / ``TINY2`` /\n``MID``), selected by token count; the large-batch variant additionally\nswitches to an RS-wgmma implementation (``OKC_WGS``) for the main band.\nWeights are only repacked (bit/byte permutations) in ``prepare`` -- never\nrequantized -- into the four layouts the kernel reads: packed\nmma.sync order, fat order, unit-contiguous order, and natural-k / WGS\norder.\n\nConstraints the code preserves (OKC rules)\n------------------------------------------\n* One Python file; native CUDA only, via ``torch.utils.cpp_extension.\n  load_inline``.\n* CUDA-graph capturable: no host synchronisation in the timed path.\n  ``kernel_fn`` allocates a fresh ``out`` every call, reads no tensor\n  back to host, and launches only ``okc_run``. Host syncs exist only in\n  ``prepare`` (one-time setup) and in the ``DIAG`` diagnostics, both\n  outside the timed path.\n* Fresh inputs each call, no caching across calls: the only\n  module-level cache is ``_EXTS``, which maps a compile-time define\n  tuple to its compiled extension module. It caches compiled code,\n  never activations, weights, or outputs.\n"""\n\nfrom typing import TypedDict\n\nimport torch\nfrom torch.utils.cpp_extension import load_inline\n\n\nclass Weights(TypedDict):\n    w13: torch.Tensor\n    w13_sf: torch.Tensor\n    w13_gs: torch.Tensor\n    w2: torch.Tensor\n    w2_sf: torch.Tensor\n    w2_gs: torch.Tensor\n    post_norm_w: torch.Tensor\n\n\nclass Config(TypedDict):\n    bs: int\n    d_hidden: int\n    d_expert: int\n    n_experts: int\n    local_start: int\n    local_count: int\n    top_k: int\n    sharding: str\n\n\nclass Inputs(TypedDict):\n    hidden_states: torch.Tensor\n    topk_ids: torch.Tensor\n    topk_weights: torch.Tensor\n    config: Config\n\n\n# ---------------------------------------------------------------- model shape\n# These are the task\'s model dimensions, not tunables. The CUDA source has\n# its own copies (HD / ID) because it is compiled standalone; keep them in\n# sync by hand -- there is no mechanism to share a constant across the\n# Python/CUDA boundary in a load_inline submission.\nHIDDEN = 4096            # d_hidden and d_expert (the MoE is square)\nTOP_K = 8                # routes per token\nN_EXPERTS_TOTAL = 256    # experts across all ranks\nLOCAL_START = 0          # first expert owned by this rank\nLOCAL_EXPERTS = 32       # experts owned by this rank (ep8 sharding)\nSHARDING = "ep8"\n\n# ------------------------------------------------------- per-call chunking\n# kernel_fn runs the kernel in slices of at most this many tokens: the\n# kernel\'s scratch (inter / ybuf / ss) is sized for this bound.\nCHUNK_TOKENS = 384\nEMAX = CHUNK_TOKENS * TOP_K          # max (token, route) entries per chunk\nJMAX = 32 + EMAX // 64 + 8           # max jobs per chunk (upper bound)\n\n# ------------------------------------------------------------- WGS scratch\n# Stream-K fixup area: mirror of the CUDA-side WGS_FIXF / WGS_XROWS.\nWGS_SLOTS = 160                      # fixup slots per phase (>= grid + 1)\nWGS_FIXW = 4096                      # floats per (slot, warpgroup) fixup\nWGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16\nWGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)\n\n# ------------------------------------------- compile-time variant selection\n# The four variants are the same CUDA source compiled with different\n# -D flags -- i.e. different tile / scheduling choices, not different code.\n# Flag tuples are part of the submission\'s tuned behaviour; do not edit\n# them without re-gating on GPU. kernel_fn picks by token count M.\nMAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")\n# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,\n# so there are no fat units.\nTINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",\n                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",\n                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")\nTINY_MAX_M = 4\n# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter\n# helper-warp tail.\nTINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",\n                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",\n                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")\nTINY2_MAX_M = 8\n# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than\n# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.\nMID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",\n               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",\n               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",\n               "-DOKC_FINPF=1")\nMID_MAX_M = 16\n# M 17..63 runs on the WGS MAIN build; M >= 64 is MAIN by default below.\n# The skinny ring\'s slot count when the caller does not pin -DOKC_NS.\nMAIN_NS = 3\n\n# The M >= 64 build used when the scale bytes rule out the PRMT decode\n# (the WGS kernel needs it): the mma.sync kernel with the same shapes.\nMAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",\n                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",\n                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")\n\n# ------------------------------------------------------------- feature flags\n# Programmatic dependent launch for embedders whose graph runs this kernel\n# right after other kernels (the kernel waits on griddepcontrol.wait before\n# touching their outputs). Off: one launch per call gains nothing.\nPDL = False\n# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when\n# every block-scale byte of the local experts is a positive normal e4m3\n# value (0x08..0x7E). prepare() checks the actual weights and keeps the\n# LUT build otherwise.\nPRMT_SCALES = True\n# DQ7: the bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights\n# (the kernel gets -DOKC_DQ7=1 via _ext).\nDQ7 = True\n\n# ---------------------------------------------------------------- diagnostics\n# All off in a submission run. DIAG makes prepare() print an H200 timing\n# table (untimed); DIAG_BW additionally runs the BW_SRC microbenchmarks.\nDIAG = False\nDIAG_VARIANTS = {}         # name -> defines, timed in diag mode\nDIAG_BW = False\nDIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))\n\n# Extension-point for out-of-tree experiments: "@name" in a defines tuple\n# swaps the compiled source to ALT_SRCS[name]. Empty in a submission.\nALT_SRCS = {}\n\n# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of\n# one lane: register R (0..3) is (h, j0) = (0,0) (1,0) (0,2) (1,2): rows\n# g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)\n# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the\n# per-register rotation used by dq4().\n_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]\n\n\nCUDA_SRC = r\'\'\'\n// ---------------------------------------------------------------- roadmap\n// Compile-time knobs (the OKC_* values the host actually passes, plus\n// defaults for the rest) -> Params / Smem -> small helpers (dequant,\n// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:\n// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +\n// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,\n// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.\n// v2: dead #if branches pruned for the only builds the host compiles\n// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus\n// the MAIN fallback; BW with no -D), sm_90a only; dead functions,\n// defines and BW switch cases removed. Taken-path code is unchanged.\n// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.\n#include <cuda_bf16.h>\n#include <type_traits>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#define OKC_DEBUG 0\n#define OKC_USE_TMA 1\n#ifndef OKC_NACC\n#define OKC_NACC 2\n#endif\n#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores\n                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)\n#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0\'s barrier inits\n#define OKC_WGSFINSS 1  // WGS: the final pass forms each route\'s sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_FINCOL\n#define OKC_FINCOL 1\n#endif\n#define OKC_WGMIN 9\n#define OKC_XPRE 1\n#define FAST1_ARCH 1\n#ifndef OKC_FAST1\n#define OKC_FAST1 3\n#endif\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\n#ifndef OKC_CPFF\n#define OKC_CPFF 1\n#endif\n#ifndef OKC_FCOSTBB\n#define OKC_FCOSTBB OKC_FCOSTB\n#endif\n#define OKC_FCOSTSB OKC_FCOST\n#define OKC_DYN 1\n#ifndef OKC_DYNK\n#define OKC_DYNK 4\n#endif\n#define OKC_TDYN 0\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\n#define OKC_FT_T 64\n#ifndef OKC_SPLIT\n#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)\n#endif\n#ifndef OKC_TINY\n#define OKC_TINY 0\n#endif\n#ifndef OKC_NW\n#define OKC_NW 8\n#endif\n#ifndef OKC_EARLYN\n#define OKC_EARLYN 1\n#endif\n#define OKC_BIGM 64\n#define OKC_XPF 0\n#ifndef OKC_CPF\n#define OKC_CPF 1\n#endif\n#define OKC_FATSTATIC 1\n#define OKC_FCOST 40\n#ifndef OKC_FCOSTB\n#define OKC_FCOSTB 40\n#endif\n#ifndef OKC_WS\n#define OKC_WS 0  // tiny build: one extra helper warp issues the ring\'s TMA copies and runs every skinny epilogue\n#endif\n#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped\n#ifndef OKC_WGS\n#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp\n#endif\n#define SILU_DIV(a, b) __fdividef((a), (b))\n#ifndef OKC_UWARP\n#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers\n#endif\n#if OKC_UWARP\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\n#else\n#define WARP_IDX(t) ((t) >> 5)\n#endif\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#ifndef OKC_FINPF\n#define OKC_FINPF 0   // skinny builds: final item\'s topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)\n#endif\n#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp\n#define OKC_NOLOAD 0\n\nnamespace okc {\n\n#ifndef OKC_L2H\n#define OKC_L2H 1\n#endif\n#if OKC_L2H\n// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in\n// the same call (evict last). Hints only: the math and the memory traffic\'s results are unchanged.\n#define L2H_SUFFIX ".L2::cache_hint"\n#define L2H_OPERAND ", %4"\n#define L2H_ARG , "l"(0x12F0000000000000ull)\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\n  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");\n}\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\n  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");\n}\n#else\n#define L2H_SUFFIX ""\n#define L2H_OPERAND ""\n#define L2H_ARG\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\n#endif\n\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n#else\n#define CTA_SYNC() __syncthreads()\n#endif\nconstexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)\n#define OKC_SKT 8\nconstexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\nconstexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\nconstexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A\n// dynamic tail: the last pool units of a phase\'s skinny work are claimed at run time (OKC_DYNK per CTA)\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\nconstexpr int KS = 256;         // fat: K per x stage (4 chunks)\nconstexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)\nconstexpr float TWO62 = 4.611686018427388e18f;\n\nstruct Params {\n  const uint4* wA; const uint4* sA; const float* gsA;\n  const uint4* wB; const uint4* sB; const float* gsB;\n  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here\n  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)\n  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)\n  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)\n  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]\n  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]\n  int* xready;                           // WGS: per job, rows of xA written\n  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n  uint32_t zero;  // always 0 (opaque to the compiler)\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\n  int M, lo, nloc;\n  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit\n  int* doneA;      // [JMAX]\n  __nv_bfloat16* inter;  // [EMAX, ID]\n  float* ybuf;     // [EMAX, HD]\n  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1\n  float* ss1;      // [EMAX]\n  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n\nstruct Smem {\n  uint32_t lut[256];\n#if !OKC_WGS\n  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums\n#else\n  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)\n#endif\n#if OKC_WS\n  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free\n  int wsr[4];                          // WS: this CTA\'s phase A and phase B unit ranges\n#endif\n#if OKC_WGS\n  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job\n  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job\n  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)\n  uint32_t wtot;      // WGS: phase-A total cost\n  uint32_t wtotB;     // WGS: phase-B total cost\n#else\n  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)\n#endif\n#if OKC_WGS\n  int wgr[4];         // WGS: this CTA\'s phase A and phase B unit ranges\n#endif\n  int seq, fseq, preissued, preissuedB;\n  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue\'s job -> expert map)\n  void* xbuf_ptr;\n  int cnt[64], off[64];\n  int wc[NW][32];\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\n  int njF, njS;\n  int gen;          // the grid barrier\'s generation at launch start (+1 per launch): picks this launch\'s ss copy\n  float* ssp;       // this launch\'s ss copy\n  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)\n  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)\n  signed char eid[EMAX];\n  short ent[EMAX];   // sorted entries (token*8+slot) by expert\n  short pos[EMAX];   // entry -> pair position, -1 if not local\n};\n\n// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide\n// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\n  const int p = a * c;\n  int q = __float2int_rz((float)p * rG);\n  if (q * G > p) --q;\n  else if ((q + 1) * G <= p) ++q;\n  return q;\n}\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\n                                         uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\n  int sz = valid ? 16 : 0;\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));\n}\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }\ntemplate <int N>\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }\n__device__ __forceinline__ unsigned long long gtimer() {\n  unsigned long long t;\n  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));\n  return t;\n}\n#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)\nextern __shared__ __align__(16) unsigned char smem_raw[];\n__device__ __forceinline__ float* ss_cur();  // this launch\'s ss copy (defined after Smem users)\n__device__ __forceinline__ int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));\n  return v;\n}\n\n// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).\n// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,\n// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  constexpr uint32_t M = 0x81C081C0u;\n  r0 = q & M;\n  r1 = __funnelshift_r(q, q, 6) & M;\n  r2 = __funnelshift_r(q, q, 10) & M;\n  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:\n  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)\n  r1 = (q * 16u) & M;\n  r2 = __funnelshift_l(q, q, 10) & M;\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  return;\n  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe\n  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\n}\n\n\n// ---------------------------------------------------------------- routing prologue (every CTA, identical result)\n__device__ void early_issue(const Params& p, Smem& S);\n__device__ void route(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int E = p.M * 8;\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\n  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;\n#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)\n  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores\n    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;\n    int4 ev[LPT];\n    const int E4 = E >> 2;\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);\n    }\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      if (i4 < E4) {\n        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};\n        char4 c;\n        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);\n        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);\n        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);\n        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);\n        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;\n      }\n    }\n  }\n#else\n#pragma unroll 8\n  for (int i = tid; i < E; i += NT) {\n    int e = __ldg(p.topk_ids + i) - p.lo;\n    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);\n  }\n#endif\n  CTA_SYNC();\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n  }\n  CTA_SYNC();\n  if (warp == 0) {\n    int c[NW];\n    int tot = 0;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\n    int incl = tot;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\n    int off = incl - tot;\n    S.cnt[lane] = tot;\n    S.off[lane] = off;\n    int o2 = off;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\n    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each\n#if OKC_SPLIT\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\n    const int nfj = 0;\n    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights\n#else\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\n#endif\n    int fi = nfj, si = nsj;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\n      if (lane >= d) { fi += v1; si += v2; }\n    }\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\n    int fj = fi - nfj, sj = nfTot + si - nsj;\n    for (int q = 0; q < nfj; ++q) {\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n    }\n#if OKC_SPLIT\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\n#else\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\n#endif\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n#if !OKC_WGS  // (the WGS build has no fat queue)\n    // fat queue order: largest n-tile count first (LPT), stable by job index\n    int pos = 0;\n    for (int key = FT_T / 8; key >= 1; --key) {\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\n        const int f = f0 + lane;\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\n        pos += __popc(bal);\n      }\n    }\n#endif\n  }\n  CTA_SYNC();\n  early_issue(p, S);\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0) {\n      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));\n      S.ent[q] = (short)i;\n      S.pos[i] = (short)q;\n    } else if (i < i1) {\n      S.pos[i] = -1;\n    }\n    __syncwarp();\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n    __syncwarp();\n  }\n  CTA_SYNC();\n}\n\n// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)\n// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile\n__device__ __forceinline__ float probe_q(float v) {\n  return v;\n}\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    if (tk < ntok) {\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\n    }\n  }\n}\n// returns per-token partial sum of squares (2 values) for this lane\'s two tokens\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\n                                      float* sq) {\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\n    sq[h] = v0 * v0 + v1 * v1;\n    if (tk < ntok) {\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\n    }\n  }\n}\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\n  }\n  if (g == 0) {\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\n  }\n}\n\n\n\n// ---------------------------------------------------------------- skinny path: shared-memory weight ring\n// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.\n// Units of the CTA\'s range stream through OKC_NS smem slots (TMA bulk copies on sm_90).\n// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\n\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n#if OKC_PRMTSC\n// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the\n// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes\n// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\n// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the\n// ALU pipe, which the FP4 decode saturates\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));\n}\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\n                                            uint4 (&x)[2 * NCH]) {\n  const int g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], st = S.jS[j];\n  {\n    const int r = g;\n    if (r < cnt) {\n      const __nv_bfloat16* row;\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\n      }\n    } else {\n#pragma unroll\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\n    }\n  }\n}\n\nconstexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16\ntemplate <bool PB>\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\n                                             __nv_bfloat16* x1s) {\n  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4\n  const int cnt = S.jC[j], st = S.jS[j];\n  for (int i = lane; i < 8 * 64; i += 32) {\n    const int r = i >> 6, c = i & 63;\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (8 + r < cnt) {\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\n      v = PB ? __ldcg(src) : __ldg(src);\n    }\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\n  }\n  __syncwarp();\n}\n\n// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units\n// from a run-time atomic pool, the #else variant issues a fixed static\n// range. The bodies share most of their epilogue code, but the pool-claim\n// logic interleaves with the ring refill in ways a merge would risk\n// changing; keep them in sync by hand.\n#if SKDYN\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\n  bool exh = poolBase >= nSall;\n  int* pctr = p.ctr + (PB ? 1 : 0);\n  auto take = [&]() -> int {\n    if (snext < v1) return snext++;\n    if (exh) return -1;\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\n    const int v = poolBase + cl;\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\n    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill\n    if (!PB) {\n      const int jj = njF + (v >> rsh);\n      S.dync[jj] += 1;\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\n    }\n    return v;\n  };\n  auto refill = [&](int sl) {\n    const int v = take();\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\n    else if (cpf && preB < nB) {\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\n      S.uslot[sl] = BFLAG | (v0B + preB);\n      ++preB;\n    } else {\n      S.uslot[sl] = -1;\n    }\n  };\n  if (tid == 0)\n    for (int i = pre; i < OKC_NS; ++i) {\n      const int sl = (seq0 + i) % OKC_NS;\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) {\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n  }\n  int nproc = 0;\n  for (int i = 0;; ++i) {\n    int v;\n    if (i < nU) {\n      v = v0 + i;  // static units: no slot lookup\n    } else {\n      v = S.uslot[(seq0 + i) % OKC_NS];\n      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B\'s prefetched units follow)\n      v &= ~BFLAG;\n    }\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\n    float nwn0 = 0.f, nwn1 = 0.f;\n    int vn = -1;\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\n    if (PB && tid < 128 && vn >= 0) {\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n#if OKC_NW == 16\n    // a warp covers half of an 8-warp K slice: its 4 chunks\' scale bytes are 8 of the slice lane\'s 16\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\n#else\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n#endif\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (tid == 0) {\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n    ++nproc;\n  }\n  seq = seq0 + nproc;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      if (nU > 0) {\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\n        for (int jj = jf; jj <= jl; ++jj) {\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n          atomicAdd(p.doneA + jj, b - a);\n        }\n      }\n      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units\n        const int k = S.dync[jj];\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#else  // static skinny_ring: fixed range, no run-time pool\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  if (nU <= 0) return;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  for (int i = pre; i < OKC_NS; ++i) {\n    const int sl = (seq0 + i) % OKC_NS;\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\n  }\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    float nwn0 = 0.f, nwn1 = 0.f;\n    if (PB && tid < 128 && i + 1 < nU) {\n      const int rbq = (v + 1) % rbs;\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i + OKC_NS - nU < nB) {\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\n      ++preB;\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n  }\n  seq = seq0 + nU;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\n      for (int jj = jf; jj <= jl; ++jj) {\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n        atomicAdd(p.doneA + jj, b - a);\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#endif\n\n// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens\n// ---------------------------------------------------------------- fat unit through the smem ring\n// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x\n// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile\n// for the stage is staged by cp.async into two buffers that live in slots 3..4.\nconstexpr int NSF = OKC_NSF;\ntemplate <bool PB>\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\n  const int nub = PB ? UB_B : UB_A;\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\n  if (threadIdx.x == 0) {\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n  }\n}\n\n// ---------------------------------------------------------------- fat units: one continuous stream per CTA\n// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps\n// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit\'s weights).\n// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\n}\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N>\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\ntemplate <int NTT> struct WG;\ntemplate <> struct WG<1> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<2> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<3> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<4> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<5> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<6> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<7> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<8> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\n\n// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from\n// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\n  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads\n  // k block cc at byte offset 32 st\n  const int g = lane >> 2;\n  const uint32_t xb = smem_u32(xs);\n  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired\n  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int sb = cc & 1;\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact\n      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2\n      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\n#define FMG0(r) bmul2((r), sg0)\n#define FMG80(r) bmul2((r), sg80)\n#define FMG1(r) bmul2((r), sg1)\n#define FMG81(r) bmul2((r), sg81)\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\n      dq4((&w0.x)[st], r0, r1, r2, r3);\n      dq4((&w1.x)[st], q0, q1, q2, q3);\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\n#undef FMG0\n#undef FMG80\n#undef FMG1\n#undef FMG81\n    }\n    wg_fence();\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\n    }\n    wg_commit();\n    if (cc >= 1) {\n      wg_wait<1>();  // the previous chunk\'s group retired: its register set may be rewritten\n#pragma unroll\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\n  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f\n}\n\n// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\n  const int g = lane >> 2, t = lane & 3;\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\n#if OKC_NW == 8\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\n#endif\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n#if OKC_NW == 8\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n#endif\n#if OKC_PRMTSC\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\n#if OKC_NW == 8\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\n#endif\n#else\n    const int sh = (cc & 1) * 16;\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n#endif\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\n#pragma unroll\n    for (int sp = 0; sp < 2; ++sp) {\n      uint32_t a0[2][4], a1[2][4];\n      (void)a1;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int s2 = 2 * sp + h;\n        uint32_t r0, r1, r2, r3;\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\n#if OKC_NW == 8\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\n#endif\n      }\n#pragma unroll\n      for (int nt = 0; nt < NTT; ++nt) {\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\n#endif\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\n#endif\n      }\n    }\n  }\n}\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const int g = lane >> 2, t = lane & 3;\n  int* ctr = p.ctr + (PB ? 1 : 0);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n  uint64_t* fb = S.bars + 5;\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\n  constexpr int NKS = HD / KS;  // 16\n  int u = blockIdx.x;\n  (void)ctr;\n  if (u >= nF) return;\n  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)\n  (void)ubs;\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\n  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete\n    if (PB) {\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\n      CTA_SYNC();\n    }\n  };\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\n  auto stage_x = [&](int j, int ks, int xsl) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int ntl = (cnt + 7) >> 3;\n    const int nrow = ntl * 8;\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n    const int per = nrow * (KS / 8);\n    if (is_nat(j)) {\n      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\n      for (int i = tid; i < per; i += NT) {\n        const int r = i >> 5, ch = i & 31;\n        const bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\n      }\n    } else {\n      for (int i = tid; i < per; i += NT) {\n        int r = i / (KS / 8), c = i - r * (KS / 8);\n        bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\n      }\n    }\n    cp_commit();\n  };\n  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)\n  const __nv_bfloat16* xsrc[8];\n  uint32_t xdst[8];\n  uint32_t xval = 0;\n  int xn = 0;\n  auto prep_x = [&](int j) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\n    xval = 0;\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int i = tid + k * NT;\n      const int r = i >> 5, c = i & 31;\n      const bool v = i < per && r < cnt;\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\n      xdst[k] = r * XP_FT + c * 8;\n      if (v) xval |= 1u << k;\n    }\n  };\n  auto stage_xp = [&](int ks, int xsl) {\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\n    cp_commit();\n  };\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  int f = S.fseq;  // ring position of the current unit\'s k-stage 0\n  int xq = 0;      // x stage parity counter\n  int j, ub;\n  job_of(u, j, ub);\n#pragma unroll\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\n  wait_A(j);\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\n  while (true) {\n    const int un = u + gridDim.x;\n    int jn = 0, ubn = 0;\n    if (un < nF) job_of(un, jn, ubn);\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\n    const int ntile = (cnt + 7) >> 3;\n    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)\n    const bool nat = is_nat(j);\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\n#pragma unroll\n    for (int i = 0; i < FT_T / 8; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\n    for (int ks = 0; ks < NKS; ++ks) {\n      if (OKC_XPRE) {\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\n        else cp_commit();\n      } else {\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\n        else cp_commit();\n      }\n      cp_wait<1>();\n      const int q = f + ks, sl = q % NSF;\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes -> wgmma reads\n      CTA_SYNC();  // x stage visible to every warp\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\n      if (nat) {\n        switch (ntc) {\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n        }\n      } else {\n        switch (ntc) {\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\n        }\n      }\n      CTA_SYNC();  // slot sl and the x stage consumed\n      ++xq;\n      // refill: the stage NSF ahead, in this unit or the next one\n      const int kn = ks + NSF;\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\n    }\n    // epilogue of unit u (registers -> global)\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\n    if (!PB) {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\n#if OKC_NW == 8\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\n#endif\n        }\n      __threadfence();\n      CTA_SYNC();\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\n    } else {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          float sq0[2], sq1[2];\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\n#if OKC_NW == 8\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\n#else\n          (void)sq1;\n#endif\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\n        }\n    }\n    f += NKS;\n    if (un >= nF) break;\n    u = un; j = jn; ub = ubn;\n  }\n  cp_wait<0>();\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  if (tid == 0) S.fseq = f;\n  CTA_SYNC();\n}\n\ntemplate <bool PB>\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\n}\n\n\n\n// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)\n__device__ void early_issue(const Params& p, Smem& S) {\n#if FAST1_ON || OKC_WGS\n  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring\n#endif\n  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region\n    if (threadIdx.x == 0) S.preissued = 0;\n    return;\n  }\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\n  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in\n  // skinny_ring issues the rest after routing, so every CTA\'s first unit is served ahead of the second ones\n  const int n = min(OKC_EARLYN, v1 - v0);\n  if (threadIdx.x == NT - 32) {\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\n    S.preissued = n > 0 ? n : 0;\n  }\n}\n\n// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost\n#if OKC_WS\n// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)\n// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper\n// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit\'s\n// epilogue, so no CTA-wide barrier sits in the per-unit loop.\n// the last WSBLK units keep their partial buffers until the compute warps\' own epilogues: WSBLK > WSNR deadlocks the\n// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\n#define OKC_WSRF 0\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  const int seq0 = seq;\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  float lgs = 0.f;                             // the last phase-B unit\'s epilogue constants (warp 0)\n  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs;\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\n    }\n    if (j != curj) {\n      curj = j;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n    }\n    const int q = seq0 + i;\n    const int sl = q % OKC_NS;\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n        dq4(ww[st], r0, r1, r2, r3);\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop\'s CTA barrier per unit (slot consumed + partials visible), thread 0\n    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop\n    const int bb = q % NRB;\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer\'s previous unit\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA\'s last units: epilogues here, not behind the helper\'s queue\n    const int ul = nU - 1 - warp;\n    const int q = seq0 + ul, bb = q % NRB;\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\n    const int gg = lane >> 2, tt = lane & 3;\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    const int n0 = rb * 16 + gg;\n    const float gsc = lgs * TWO62;\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = 2 * tt + h;\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n      float sq = v0f * v0f + v1f * v1f;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n  }\n  seq = seq0 + nU;\n}\n\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\n  const int sl = q % OKC_NS;\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\n}\n\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = threadIdx.x & 31;\n  WS_JOIN();  // routing tables and this CTA\'s ranges are ready\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n  for (int q = 0; q < Nh; ++q) {\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q\'s slot once every compute warp released it\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\n    }\n    const bool PB = q >= nA;\n    const int v = PB ? b0 + (q - nA) : a0 + q;\n    const int rbs = PB ? RB_B : RB_A;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    const int bb = q % NRB;\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    if (!PB) {\n      const float gsc = p.gsA[ce] * TWO62;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        if (tk < cnt) {\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      }\n      if (q == nA - 1) {  // this CTA\'s phase A is done: credit its units to the jobs\' counters\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\n          for (int jj = jf; jj <= jl; ++jj) {\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\n            atomicAdd(p.doneA + jj, b - a);\n          }\n        }\n      }\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n      const int n0 = rb * 16 + gg;\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\ntemplate <bool BIG, bool PB>\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\n  const float rG = __fdividef(1.f, (float)G);\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\n  auto fcost = [](long long k) -> long long {\n    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B\'s skinny units are slower, so its ratio is lower)\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\n    return k > 0 ? (long long)fc * k : 0;\n  };\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\n  const long long WG = W(G);\n  if (nF > 0 && WG > 0) {\n    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))\n    const float sc = __fdividef((float)nS, (float)WG);\n    auto split = [&](int x) -> int {\n      if (x >= G) return nS;\n      const int v = __float2int_rz((float)W(x) * sc);\n      return v < nS ? v : nS;\n    };\n    v0 = split(c); v1 = split(c + 1);\n  } else {\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\n  }\n}\n\n#if OKC_WGS\n// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)\n// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,\n// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales\n// [grp][warp][g][h][j]; the stage\'s x slice (the job\'s token rows, rounded up to 8, x 256 K as wgmma B core matrices\n// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16\n// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).\n// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a\n// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.\n#define OKC_WGSNX 3                             // x ring slots\nconstexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\nconstexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage\'s last wgmma retired)\nconstexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job\nconstexpr int WGS_PIECE = 9216;                 // one warpgroup\'s weights in a stage\nconstexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\nconstexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)\nconstexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n}\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n}\n// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at\n// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\n  unsigned long long r = 0;\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\n  return r;\n}\nconstexpr int WGS_CA[8] = {OKC_WGSA};\nconstexpr int WGS_CB[8] = {OKC_WGSB};\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\n}\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time\n#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather\n#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B\n#define OKC_WGSFCI 3\n#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\n  (void)tag;\n  mbar_wait(bar, parity);\n}\ntemplate <int NTT> struct WGSMMA;\ntemplate <> struct WGSMMA<1> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<2> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<3> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<4> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<5> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<6> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<7> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<8> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\n// two producer warps: the weights warp streams every stage\'s 36 KB through the weight ring (TMA, lane 0), the x warp\n// gathers every stage\'s x slice into the x ring (cp.async) and, in phase B, first waits for the job\'s phase-A units;\n// so the weights run ahead by the whole ring even while x waits\n// Phase A runs a CTA\'s trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit\'s\n// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase\n// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the\n// order (its first stages wait for phase A\'s units in order).\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range\'s last stage\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\n}\n__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  int ws = 0, n = 0;\n  uint32_t wph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job\n    const unsigned char* base = pb ? p.wBs : p.wAs;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\n      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n    }\n  }\n}\n// x producer: one bulk copy per stage (lane 0): the job\'s x slice for the stage is contiguous in xA (phase A, written\n// by every CTA\'s gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the\n  // stage ranges while the consumers gather phase A\'s x\n  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");\n  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((threadIdx.x & 31) != 0) return;\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\n    int curj = -1, npad = 8;\n    const __nv_bfloat16* jb = xsrc;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {\n        curj = j;\n        npad = ((S.jC[j] + 7) >> 3) << 3;\n        jb = xsrc + (size_t)S.jrow[j] * HD;\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n      }\n      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n// phase A\'s x gather (all consumer threads of every CTA, once, at the start): this CTA\'s share of the jobs\' padded rows\n// copied into xA\'s per-stage wgmma layout, then counted into xready (padding rows are counted, not written)\n__device__ void wgs_gather(const Params& p, Smem& S) {\n  const int tid = threadIdx.x, nj = S.njF + S.njS;\n  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      const int q = qb + k;\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        if (r < cnt) {\n          const int ntt = (cnt + 7) >> 3;\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job (release: the CTA\'s stores are ordered before by the barrier)\n    int jj = 0;\n    for (int q = q0; q < q1;) {\n      while (S.jrow[jj + 1] <= q) ++jj;\n      const int e = min(q1, S.jrow[jj + 1]);\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\n      q = e;\n    }\n  }\n}\n// Work left from the previous segment, done after the next segment\'s first wgmma group (so the stores and atomics it\n// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split\n// unit\'s share and, if that completes the unit, read the summed partials back and run its epilogue.\nstruct WgsPend { int kind, u, slot, nst; };\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\n  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\n  if (!PB) {\n    // SwiGLU straight into xB (phase B\'s per-stage wgmma B layout) instead of row-major inter\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\n    const float gsc = p.gsA[e] * TWO62;\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = nt * 8 + 2 * t + h;\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n    }\n  } else {\n    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\n    const float gsc = p.gsB[e] * TWO62;\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = tok0 + h;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);\n      }\n    }\n  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\n  if (pd.kind == 0) return;\n  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  if (pd.kind == 1) {\n    // release (cumulative over the warpgroup\'s epilogue stores ordered by the barrier); pairs with the producer\'s\n    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n  if constexpr (DF) {\n  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the\n  // unit\'s last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA\'s end). The others just\n  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts\n  if (pd.kind == 2) {\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  pd.kind = 0;\n  } else {\n  if (wt == 0) {\n    int old;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\n    S.wglast[wg] = old + pd.nst == 16;\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  const bool last = S.wglast[wg];\n  pd.kind = 0;\n  if (!last) return;\n  }\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  // two n-tiles\' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load\n  // waits behind the previous tile\'s stores (they may alias), ntt serialized L2 round trips under full HBM load\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\n      }\n  }\n  if (wt == 0) *fc = 0;\n  if (!PB) {\n    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n  }\n}\n// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {\n  const int tid = threadIdx.x, lane = tid & 31;\n  const int warp = WARP_IDX(tid);\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode\'s multiply stays an IMAD (FMA pipe)\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas\n  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time\n  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read\n  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot\'s offset (the address field cannot\n  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n  auto stage = [&](auto first) {\n    constexpr bool FIRST = decltype(first)::value;\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\n    // codes and scales one 4-step group at a time (fewer live registers)\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;\n      const uint2 scg = scn;\n      if (lg < 3) {\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n      }\n#pragma unroll\n      for (int h = 0; h < 4 / GS; ++h) {\n        const int ci = lg * (4 / GS) + h;  // commit group index in the stage\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          const int js = h * GS + jj;      // k16 step within the 4-step load group\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows\' scales in\n          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\n        }\n        wg_fence();\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\n          else\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n        }\n        wg_commit();\n        wg_wait<1>();\n        if (ci == 0) {\n          if (prev >= 0) {  // the previous stage\'s last group just retired: its x slot is free\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n            prev = -1;\n          }\n        }\n        // the previous segment\'s deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG\'s\n        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n      }\n    }\n    prev = xs;\n    ++seq;\n  };\n  stage(std::true_type{});\n#pragma unroll 1\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\n  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n    // phase B the one holding stage 0\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n  }\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\n#pragma unroll\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\n  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)\n  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};\n#pragma unroll 1\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\n    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\n    }\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\n    // a unit split between CTAs: its fixup slot is the CTA holding its first stage\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\n    switch (ntt) {\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n    }\n    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}\n// cost-weighted stage ranges: per-stage cost by the job\'s n-tiles, a prefix per job and phase (S.wcp, S.wcpB)\n// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run\n// from a cold instruction cache at the start of every launch\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\n  uint32_t acc = 0, accB = 0;\n  for (int j = 0; j < nj; ++j) {\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\n    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;\n    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;\n  }\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\n  S.wtot = acc; S.wtotB = accB;\n}\n// stage at cost position x (phase pb), the stage whose cost interval holds x\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;\n  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n}\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\n}\n// this CTA\'s stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n  const int nj = S.njF + S.njS;\n  wgs_prefix(S, nj);\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\n}\n// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  const int j = s >> (9 - pb);\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\n  // largest c with floor(tot * c / G) < xe\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\n  if (c > G - 1) c = G - 1;\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\n  return c;\n}\n#endif\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\n  const int njF = S.njF, njS = S.njS;\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\n  const int nS = njS * rbs, nF = njF * ubs;\n  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost\n#if OKC_TINY\n  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units\n#else\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\n#endif\n  const int G = gridDim.x, c = blockIdx.x;\n  int v0, v1;\n  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\n  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A\'s last ring\n  // refills already fetch those units (same split function as phase B uses)\n  int cB0 = 0, cBn = 0;\n  bool cpf = false;\n  if (!PB) {\n    const int nFB = njF * UB_B;\n    if (c >= nFB) {\n      int b1;\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\n      cBn = b1 - cB0;\n      cpf = OKC_CPFF || njF == 0;\n    }\n  }\n#if OKC_WS\n  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n#else\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\n#endif\n}\n\n// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register\n// cap: spills)\n__device__ __forceinline__ float* ss_cur() {\n#if OKC_WGS\n  unsigned long long v;\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\n  return reinterpret_cast<float*>(v);\n#else\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist\n#endif\n}\ntemplate <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\n  const int tid = threadIdx.x;\n  DBG(0);\n  // programmatic dependent launch: everything below reads the previous kernel\'s outputs (routing, x) or writes\n  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n  if (tid >= NT) {\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;\n  }\n#endif\n#if FAST1_ON\n  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA\'s first units follow\n  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path\n  if (tid >= NT - 32) {\n    const int ln = tid & 31;\n#if OKC_SPLIT\n    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)\n    S.fcnt[ln] = 0;\n    __syncwarp();\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\n      const int i = i0 + ln;\n      int e = -1;\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\n    }\n    __syncwarp();\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\n    const int n1 = min(OKC_FAST1, v11 - v01);\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\n#pragma unroll\n    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#elif OKC_F1EARLY\n    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the\n    // barriers while they are in flight (the inits used to wait behind the cold loads)\n    uint32_t m = 0;\n    const int E8 = p.M * 8;\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\n    if (ln == 0) {\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)\n      const int e = __ldg(p.topk_ids + i) - p.lo;\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\n    }\n    m = __reduce_or_sync(0xffffffffu, m);\n#endif\n    if (ln == 0) {\n#if OKC_SPLIT || !OKC_F1EARLY\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if OKC_SPLIT\n      const int v0 = v01, n = n1;\n#else\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)\n      const float rG = __fdividef(1.f, (float)gridDim.x);\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n      const int n = min(OKC_FAST1, v1 - v0);\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if OKC_SPLIT\n#pragma unroll\n      for (int i = 0; i < OKC_FAST1; ++i) {\n        if (i >= n) break;\n        const int v = v0 + i;\n        const int e = fex[i];\n#else\n      for (int i = 0; i < n; ++i) {\n        const int v = v0 + i;\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\n#endif\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\n      }\n      S.preissued = n > 0 ? n : 0;\n    }\n  }\n#endif\n  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\n    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\n    uint32_t b;\n    if (ex == 15 && mt == 7) {\n      b = 0xFFFFu;\n    } else {\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\n      v *= 0x1p64f;\n      b = __float_as_uint(sgn ? -v : v) >> 16;\n    }\n    S.lut[i] = b | (b << 16);\n  }\n  if (tid == 0) {\n#if !FAST1_ON\n#if OKC_WGS\n    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),\n    // partial buffer free (the epilogue warpgroup)\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n#else\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    S.preissued = 0;\n#endif\n    S.seq = 0;\n    S.fseq = 0;\n    S.preissuedB = 0;\n    S.xbuf_ptr = xbuf;\n    // the generation can only change at this launch\'s grid barrier, which every CTA reaches after this point\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n    S.gen = gen;\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\n  }\n#if SKDYN\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\n#endif\n  route(p, S);\n#if OKC_WGS && OKC_WGSPR\n  __threadfence_block();\n  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges\n#endif\n  DBG(1);\n  {  // the previous launch\'s ss copy and barrier counter are the next launch\'s: zero them now (this CTA\'s share)\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n  }\n#if OKC_WS\n  if (tid == 0) {  // this CTA\'s unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)\n    const int G = gridDim.x, c = blockIdx.x;\n    const float rG = __fdividef(1.f, (float)G);\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n  }\n  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)\n    const int nj = S.njF + S.njS;\n    int carry = 0;\n    for (int j0 = 0; j0 < nj; j0 += 32) {\n      const int j = j0 + tid;\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\n      if (j < nj) S.jrow[j] = carry + incl - v;\n      carry += __shfl_sync(0xffffffffu, incl, 31);\n    }\n    if (tid == 0) S.jrow[nj] = carry;\n  }\n  CTA_SYNC();\n  // phase A\'s x into xA (this CTA\'s share of the rows), before the producers start: its x reads do not queue behind\n  // every CTA\'s first weight stages\n  wgs_gather(p, S);\n  DBG(7);\n  WS_JOIN();\n  DBG(6);\n  {\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n    int seq = 0;\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n    DBG(2);\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\n    DBG(3);\n  }\n#else\n  run_phase<false, BIG>(p, S, xbuf);\n  DBG(2);\n  run_phase<true, BIG>(p, S, xbuf);\n  DBG(3);\n#endif\n#if OKC_WS\n  WS_JOIN();  // the helper\'s last epilogue stores are visible\n#endif\n  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still\n  // waits for this whole grid to finish and its writes to be visible)\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n  // grid barrier on this launch\'s counter (two, by generation: the other one was zeroed by this launch for the next);\n  // the last arriver bumps the generation, which no CTA of this launch reads again\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS\n  // the CTA\'s first final item: its routing (pos) and route weights are inputs, so they load before the barrier\n  constexpr int FSEGP = HD / (NT * 4);\n  const int itp = blockIdx.x;\n  const bool hasp = itp < p.M * FSEGP;\n  const int tkp = hasp ? itp / FSEGP : 0;\n  int qvp[8];\n  float wvp[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) {\n    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;\n    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;\n  }\n#endif\n  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n    const int old = atomicAdd(bc, 1);\n    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n  }\n  CTA_SYNC();\n  DBG(4);\n  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA\'s share)\n  {\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\n    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\n#if OKC_WGS\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\n#endif\n  }\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n#if OKC_WGS && OKC_WGSFINSS\n  // item = one token\'s whole row (thread = 8 columns): pass 1 sums each local route\'s y^2 over the row (warp\n  // shuffles, then the 16 warps\' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)\n  {\n    static_assert(HD == NT * 8, "8 columns per thread");\n    float* red = reinterpret_cast<float*>(xbuf);\n    const int lane = tid & 31, warp = WARP_IDX(tid);\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n      int qv[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n      float ps[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) {\n        ps[sl] = 0.f;\n        if (qv[sl] >= 0) {\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\n        }\n      }\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {  // uniform over the CTA (one token)\n#pragma unroll\n          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\n        }\n      if (lane == 0) {\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\n      }\n      CTA_SYNC();\n      if (tid < 8) {\n        float tsum = 0.f;\n        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n        red[NW * 8 + tid] = tsum;\n      }\n      CTA_SYNC();\n      float acc[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {\n          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\n          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\n        }\n      uint4 o;\n      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n        ow[i] = *reinterpret_cast<uint32_t*>(&v);\n      }\n      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\n      CTA_SYNC();  // red is reused by the next token\n    }\n  }\n#elif OKC_FINCOL\n  // column-parallel: item = (token, 1024-column segment); thread = 4 columns\n  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)\n  int it0 = blockIdx.x;\n  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math\n    const int col = (itp % FSEG) * (NT * 4) + tid * 4;\n    float ssv[8];\n    float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;\n      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (qvp[s] >= 0) {\n        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);\n        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;\n  }\n  it0 += gridDim.x;\n  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {\n    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));\n        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;\n  }\n#else\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n    float acc[16];\n#pragma unroll\n    for (int i = 0; i < 16; ++i) acc[i] = 0.f;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          float4 v = __ldcg(src + i);\n          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;\n        }\n      }\n    }\n    uint4 o[2];\n    uint32_t* ow = reinterpret_cast<uint32_t*>(o);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\n    }\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);\n    dst[0] = o[0]; dst[1] = o[1];\n  }\n#endif\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n}\n\n}  // namespace okc\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n\nstatic size_t okc_smem_bytes() {\n  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;\n#if OKC_WGS\n  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;\n#endif\n  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);\n  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\n  return base + (xa > xb ? xa : xb);\n}\n\nstatic int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)\n\nvoid okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {\n  okc::Params p;\n  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();\n  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();\n  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();\n  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();\n  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();\n  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }\n  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)\n#if OKC_WGS\n  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");\n  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,\n              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");\n  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\n#else\n  p.wAs = nullptr; p.wBs = nullptr;\n#endif\n  p.zero = 0;\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();\n  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;\n#if OKC_WGS && OKC_RLOAD\n  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");\n#endif\n  int* ib = (int*)scratch[0].data_ptr();\n  p.ctr = ib; p.doneA = ib + 8;\n  p.ss = (float*)scratch[1].data_ptr();\n  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");\n  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\n  p.ybuf = p.ss + okc::EMAX;\n  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\n#if OKC_WGS\n  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,\n              "OKC_WGS needs xA / xB after inter (scratch[2])");\n  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;\n  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;\n  p.xready = ib + 8 + 512;\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;\n#else\n  p.xA = p.xB = nullptr;\n  p.xready = nullptr;\n  p.doneAs = nullptr;\n#endif\n  p.out = (__nv_bfloat16*)out.data_ptr();\n  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;\n  static bool attr = false;\n  size_t sm = okc_smem_bytes();\n  if (!attr) {\n    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    (void)e0; (void)e1;\n    attr = true;\n  }\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which\n  // leaves the skinny loop\'s code and registers as tuned\n  if (g_okc_pdl) {\n    cudaLaunchConfig_t cfg = {};\n    cfg.gridDim = dim3((unsigned)grid);\n    cfg.blockDim = dim3(okc::NTL);\n    cfg.dynamicSmemBytes = sm;\n    cfg.stream = st;\n    cudaLaunchAttribute at[1];\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n    at[0].val.programmaticStreamSerializationAllowed = 1;\n    cfg.attrs = at;\n    cfg.numAttrs = 1;\n    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);\n    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);\n    return;\n  }\n  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\n  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\n}\n\n\n\'\'\'\n\nBW_SRC = r\'\'\'\n// H200 memory-pipeline microbenchmarks (diagnostics only).\n#include <cuda_runtime.h>\n#include <stdint.h>\n\nnamespace bw {\n\n\n\n\n\n\n// TMA bulk (cp.async.bulk) ring: thread 0 issues 16 KB bulk copies into NS stages, full/empty mbarriers.\ntemplate <int NS>\n__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {\n  extern __shared__ __align__(128) uint4 sm[];\n  __shared__ __align__(8) uint64_t full[NS];\n  const int tid = threadIdx.x;\n  constexpr int ST16 = 1024;\n  const size_t stages = n16 / ST16;\n  const size_t per = (stages + gridDim.x - 1) / gridDim.x;\n  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;\n  if (tid == 0) {\n    for (int k = 0; k < NS; ++k) {\n      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" ::"r"(b));\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::);\n  }\n  __syncthreads();\n  auto issue = [&](size_t s, int slot) {\n    if (s < s1) {\n      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);\n      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(b), "r"(16384));\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");\n    }\n  };\n  if (tid == 0)\n    for (int k = 0; k < NS; ++k) issue(s0 + k, k);\n  unsigned acc = 0;\n  for (size_t s = s0; s < s1; ++s) {\n    const int slot = (int)((s - s0) % NS);\n    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);\n    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);\n    asm volatile(\n        "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n        ::"r"(b), "r"(phase));\n    const uint4* st = sm + slot * ST16;\n#pragma unroll\n    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }\n    __syncthreads();\n    if (tid == 0) issue(s + NS, slot);\n  }\n  if (acc == 0x12345678u) out[0] = acc;\n}\n\n\ntemplate <int SB, int NS, int P, bool MIX>\n__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {\n  extern __shared__ __align__(128) uint4 sm[];\n  __shared__ __align__(8) uint64_t full[NS];\n  const int tid = threadIdx.x;\n  constexpr int ST16 = SB / 16;\n  const size_t stages = n16 / ST16;\n  const size_t per = (stages + gridDim.x - 1) / gridDim.x;\n  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;\n  if (tid == 0) {\n    for (int k = 0; k < NS; ++k) {\n      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(b), "r"(MIX ? 257 : 1));\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::);\n  }\n  __syncthreads();\n  auto issue = [&](size_t s, int slot) {\n    if (s < s1) {\n      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);\n      constexpr int TB = MIX ? SB / 2 : SB;  // bytes via TMA\n      if (tid == 0) {\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(b), "r"(TB));\n        for (int k = 0; k < P; ++k) {\n          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));\n          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");\n        }\n      }\n      if (MIX) {\n        for (int i = tid; i < (SB - TB) / 16; i += 256) {\n          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));\n        }\n        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" ::"r"(b) : "memory");\n      }\n    } else if (MIX) {\n      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);\n      (void)b;\n    }\n  };\n  for (int k = 0; k < NS; ++k) issue(s0 + k, k);\n  unsigned acc = 0;\n  for (size_t s = s0; s < s1; ++s) {\n    const int slot = (int)((s - s0) % NS);\n    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);\n    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);\n    asm volatile(\n        "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n        ::"r"(b), "r"(phase));\n    const uint4* st = sm + slot * ST16;\n    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }\n    __syncthreads();\n    issue(s + NS, slot);\n  }\n  if (acc == 0x12345678u) out[0] = acc;\n}\n\n\n\n}  // namespace bw\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {\n  const uint4* p = (const uint4*)src.data_ptr();\n  size_t n16 = src.numel() * src.element_size() / 16;\n  unsigned* o = (unsigned*)out.data_ptr();\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  switch (mode) {\n    case 5: {\n      size_t sm = 6 * 16384;\n      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;\n    }\n    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }\n    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }\n    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;\n      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }\n  }\n}\n\n\'\'\'\n\nCPP_SRC = r\'\'\'\n#include <torch/extension.h>\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\nvoid okc_set_pdl(int64_t on);\n\'\'\'\n\n\n# ------------------------------------------------------------------ extension\n# Compiled extensions, keyed by their define tuple. This caches compiled\n# code only -- never weights, activations, or outputs.\n_EXTS = {}\n\n\ndef _ext(defines=None):\n    """Compile (once per define tuple) and return the extension module."""\n    defines = tuple(MAIN_DEFINES if defines is None else defines)\n    if DQ7 and "-DOKC_DQ7=1" not in defines:\n        defines = defines + ("-DOKC_DQ7=1",)\n    if defines not in _EXTS:\n        src = CUDA_SRC\n        defs = [d for d in defines if not d.startswith("@")]\n        if torch.cuda.get_device_capability()[0] < 9:\n            # Small-smem dev GPUs: keep the ring at 1 slot.\n            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]\n        for d in defines:\n            if d.startswith("@"):\n                src = ALT_SRCS[d[1:]]\n        major, minor = torch.cuda.get_device_capability()\n        arch = f"{major}{minor}" + ("a" if major == 9 else "")\n        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"\n        _EXTS[defines] = load_inline(\n            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",\n            cpp_sources=CPP_SRC,\n            cuda_sources=src,\n            functions=["okc_run", "okc_set_pdl"],\n            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",\n                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),\n                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],\n            verbose=False,\n        )\n        _EXTS[defines].okc_set_pdl(1 if PDL else 0)\n    return _EXTS[defines]\n\n\n# ------------------------------------------------------------- weight packing\ndef _scales_prmt_exact(*sfs):\n    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),\n    which is what makes the PRMT scale decode exact."""\n    for sf in sfs:\n        b = sf.contiguous().view(torch.uint8)\n        if bool(((b < 0x08) | (b > 0x7E)).any()):\n            return False\n    return True\n\n\ndef _stored_pos():\n    """(register, upper-half, code-bit) -> source bit of the packed word.\n\n    The packers scatter each 4-bit code\'s bits into a 32-bit word at these\n    positions; the kernel\'s dq4() rotates them back. The positions must be\n    a permutation of 0..31, which the assert checks.\n    """\n    pos = {}\n    for R in range(4):\n        for up in range(2):\n            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit\n            for b, o in outb.items():\n                if DQ7:\n                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,\n                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14\n                    d = (0, 28, 22, 18 if b == 2 else 26)[R]\n                elif R == 0:\n                    d = 0\n                elif R == 1:\n                    d = 6\n                elif R == 2:\n                    d = 10\n                else:\n                    d = 4 if b == 0 else 28   # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28\n                pos[(R, up, b)] = (o + d) % 32\n    assert sorted(pos.values()) == list(range(32))\n    return pos\n\n\n_POS = _stored_pos()\n\n\ndef _split_nibbles(codes, rows):\n    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).\n\n    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.\n    """\n    c = codes.index_select(0, rows)\n    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)\n    return nib, c.shape[0]\n\n\ndef _scatter_code_bits(word, code, reg, up):\n    """OR one code\'s 4 bits into `word` at the positions for (reg, up)."""\n    for b in range(4):\n        word |= ((code >> b) & 1) << _POS[(reg, up, b)]\n    return word\n\n\ndef _pack_codes(codes, rows):\n    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words\n    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""\n    nib, R = _split_nibbles(codes, rows)\n    nb = R // 16\n    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j\n    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j\n    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)\n    for Rg, (h, j0) in enumerate(_REG_HJ):\n        for up in range(2):\n            code = n[..., h, j0 + up]\n            word = _scatter_code_bits(word, code, Rg, up)\n    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)\n    return word.contiguous().view(-1)\n\n\ndef _pack_scales(sf, rows):\n    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""\n    s = sf.view(torch.uint8).index_select(0, rows)\n    R = s.shape[0]\n    nb = R // 16\n    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t\n    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h\n    return s.contiguous().view(-1)\n\n\ndef _fat_order(codes, scales):\n    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:\n    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""\n    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)\n    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()\n    c = c.view(torch.uint8).view(nub, 16, 32768)\n    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)\n    return torch.cat([c, s], dim=2).contiguous().view(-1)\n\n\ndef _unit_order(codes, scales):\n    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""\n    nblk = codes.numel() // (8 * 8 * 32 * 4)\n    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)\n    s = scales.contiguous().view(nblk, 4096)\n    return torch.cat([c, s], dim=1).contiguous().view(-1)\n\n\ndef _pack_codes_nat(codes, rows):\n    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):\n    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""\n    nib, R = _split_nibbles(codes, rows)\n    nb = R // 16\n    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e\n    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e\n    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)\n    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):\n        for up in range(2):\n            code = n[..., h, q, up]\n            word = _scatter_code_bits(word, code, Rg, up)\n    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)\n    return word.contiguous().view(-1)\n\n\ndef _wgs_copy(codes, sf, rows):\n    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q\n    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]\n    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel\'s OKC_WGSSC2 layout)."""\n    wn = _pack_codes_nat(codes, rows)\n    R = rows.numel()\n    nb, nub = R // 16, R // 256\n    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s\n    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)\n    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane\n    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j\n    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)\n    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K\n    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j\n    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, grp, warp, g, j, h (OKC_WGSSC2)\n    return torch.cat([cb, s], dim=3).contiguous().view(-1)\n\n\ndef _main_defines(sfx):\n    """The MAIN variant\'s defines for this weight set: the WGS build needs\n    the PRMT scale decode, so without it fall back to the mma.sync build."""\n    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):\n        return MAIN_FALLBACK_DEFINES\n    return MAIN_DEFINES\n\n\ndef _wgs_on():\n    """True if any compiled variant uses the WGS (RS-wgmma) kernel, which\n    needs the extra WGS weight copies in state["w"]."""\n    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))\n\n\n# ---------------------------------------------------------------------- setup\ndef prepare(weights):\n    """Repack weights (bit/byte permutations only, never requantized) into\n    the layouts the kernel reads, allocate scratch, and compile the\n    variants kernel_fn may pick. Called once; not on the timed path."""\n    dev = weights["w13"].device\n    lo, cnt = LOCAL_START, LOCAL_EXPERTS\n    I = weights["w13"].shape[1] // 2   # gate+up rows: w13 stacks [gate; up]\n    H = weights["w2"].shape[1]         # down rows\n    assert I == HIDDEN and H == HIDDEN\n    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)\n    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given\n    # rowsA: gate rows and up rows interleaved in 8-row groups (the mma\n    # row-group size); rowsB: down rows in order.\n    rb = torch.arange(I // 8, device=dev)\n    g = torch.arange(8, device=dev)\n    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)\n    rowsB = torch.arange(H, device=dev)\n    wA, sA, wB, sB = [], [], [], []\n    for e in range(lo, lo + cnt):\n        wA.append(_pack_codes(weights["w13"][e], rowsA))\n        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))\n        wB.append(_pack_codes(weights["w2"][e], rowsB))\n        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))\n    # LUT: fp8 e4m3 byte -> bf16x2(value * 2^64), packed into one int32.\n    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()\n           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF\n    lut = (lut | (lut << 16)).to(torch.int32)\n    state = {\n        # w: [packed gate/up codes, scales, group scales,\n        #     packed down codes, scales, group scales,\n        #     e4m3 LUT, post_norm_w (bf16 as given; kernel forms 1 + w in FP32),\n        #     fat-order gate/up, fat-order down,\n        #     unit-order gate/up, unit-order down,\n        #     (+ WGS copies appended below, w[12] / w[13], when any variant uses WGS)]\n        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),\n              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),\n              lut.contiguous(), weights["post_norm_w"].contiguous(),\n              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),\n              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],\n        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),\n        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,\n    }\n    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)\n        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in range(lo, lo + cnt)]))\n        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))\n    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])\n    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()\n    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]\n    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):\n        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode\n            mods.append(tuple(d) + state["sfx"])\n    for d in mods:\n        _ext(d)\n    torch.cuda.synchronize()\n    if DIAG:\n        _diag(state, weights)\n    return state\n\n\ndef _make_scratch(dev):\n    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by\n    the CUDA launcher (okc_run), which indexes scratch[0]/[1]/[2] as:\n    [0] int32: 8 counters + 1024 doneA slots + the second ss copy\n    (ss1, EMAX floats viewed as int32 -- the launcher takes its address\n    as ib + 8 + 1024);\n    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;\n    [2] bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).\n    Zeroed here so the first call starts from a clean grid barrier state;\n    the kernel re-zeroes what it needs between launches.\n    """\n    return [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),\n            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),\n            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]\n\n\n# ------------------------------------------------------------------ timed path\ndef kernel_fn(data, state):\n    """Run one MoE layer. Fresh output every call; no host syncs; the only\n    per-call work is picking the compiled variant by token count and\n    launching it in CHUNK_TOKENS-token slices."""\n    cfg = data["config"]\n    x = data["hidden_states"].contiguous()\n    M = x.shape[0]\n    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]\n    ids = data["topk_ids"].to(torch.int32).contiguous()\n    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)\n        ids = ids.clone()\n    tw = data["topk_weights"].to(torch.float32).contiguous()\n    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)\n    sfx = state.get("sfx", ())\n    if TINY_DEFINES and M <= TINY_MAX_M:\n        ext = _ext(tuple(TINY_DEFINES) + sfx)\n    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):\n        ext = _ext(tuple(TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)\n    elif MID_DEFINES and M <= MID_MAX_M:\n        ext = _ext(tuple(MID_DEFINES) + sfx)\n    else:\n        ext = _ext(tuple(_main_defines(sfx)) + sfx)\n    for m0 in range(0, M, CHUNK_TOKENS):\n        m1 = min(M, m0 + CHUNK_TOKENS)\n        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],\n                    state["lo"], state["cnt"], state["grid"])\n    return out\n\n\n# ---------------------------------------------------------------------------------------------- diagnostics\n# Everything below runs only when DIAG is set (prepare) or when called\n# directly. It is development tooling, not part of the submission\'s timed\n# path, and it is the only place host synchronisation appears besides\n# prepare()\'s one-time compile wait.\ndef _gen_input(bs, seed, dev):\n    """Same distribution as the task\'s generate_input (normal dist, busiest-GPU relabel), written here."""\n    gen = torch.Generator(device=dev).manual_seed(seed)\n    x = torch.randn((bs, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)\n    scores = torch.rand((bs, N_EXPERTS_TOTAL), generator=gen, device=dev)\n    z = torch.randn((N_EXPERTS_TOTAL,), generator=gen, device=dev)\n    u = torch.rand((N_EXPERTS_TOTAL,), generator=gen, device=dev).clamp(min=1e-12)\n    scores = scores + 0.03 * z / (-u.log()).sqrt()\n    routed = scores.topk(TOP_K, dim=-1)\n    ids = routed.indices\n    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=TOP_K)\n    ids = (ids - LOCAL_EXPERTS * pairs.argmax()) % N_EXPERTS_TOTAL\n    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),\n            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),\n            "config": {"bs": bs, "d_hidden": HIDDEN, "d_expert": HIDDEN, "n_experts": N_EXPERTS_TOTAL, "local_start": LOCAL_START,\n                       "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": SHARDING}}\n\n\ndef _time_graph(fn, reps=40):\n    """Median / min CUDA-graph replay time of fn in microseconds."""\n    dev = torch.device("cuda")\n    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)\n    s = torch.cuda.Stream()\n    s.wait_stream(torch.cuda.current_stream())\n    with torch.cuda.stream(s):\n        for _ in range(3):\n            fn()\n    torch.cuda.current_stream().wait_stream(s)\n    g = torch.cuda.CUDAGraph()\n    with torch.cuda.graph(g):\n        fn()\n    ts = []\n    for _ in range(reps):\n        flush.add_(1)\n        e0 = torch.cuda.Event(enable_timing=True)\n        e1 = torch.cuda.Event(enable_timing=True)\n        e0.record()\n        g.replay()\n        e1.record()\n        torch.cuda.synchronize()\n        ts.append(e0.elapsed_time(e1) * 1000.0)\n    ts.sort()\n    del g\n    return ts[len(ts) // 2], ts[0]\n\n\ndef _diag_bw(state):\n    major, minor = torch.cuda.get_device_capability()\n    arch = f"{major}{minor}" + ("a" if major == 9 else "")\n    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",\n                      cuda_sources=BW_SRC, functions=["bw_run"],\n                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)\n    src = state["w"][0]\n    nbytes = src.numel() * src.element_size()\n    out = torch.zeros(4, dtype=torch.int32, device=src.device)\n    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)\n    names = {5: "tma 6x16KB", 8: "tma 4x32KB", 12: "tma 4x16KB 2cta/sm", 16: "tma 5x36KB",\n             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",\n             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}\n    for mode in DIAG_BW_MODES:\n        if mode >= 5 and mode != 7 and major < 9:\n            continue\n        ts = []\n        for _ in range(5):\n            flush.add_(1)\n            e0 = torch.cuda.Event(enable_timing=True)\n            e1 = torch.cuda.Event(enable_timing=True)\n            e0.record()\n            ext.bw_run(src, out, mode, state["grid"])\n            e1.record()\n            torch.cuda.synchronize()\n            ts.append(e0.elapsed_time(e1) * 1000.0)\n        ts.sort()\n        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)\n\n\ndef _diag(state, weights):\n    import time\n    dev = weights["w13"].device\n    t0 = time.time()\n    if DIAG_BW:\n        try:\n            _diag_bw(state)\n        except Exception as ex:  # diagnostics must never break the run\n            print(f"[diag-bw] failed: {ex}", flush=True)\n    shapes = [1, 16, 32, 8, 128, 256]\n    variants = {"main": tuple(MAIN_DEFINES)}\n    variants.update(DIAG_VARIANTS)\n    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)\n    import concurrent.futures\n    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:\n        list(ex.map(_ext, [d for d in variants.values() if tuple(d) not in _EXTS]))\n    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)\n    lines = []\n    for bs in shapes:\n        d = _gen_input(bs, 1234 + bs, dev)\n        ids = d["topk_ids"]\n        touched = int(torch.unique(ids[(ids >= 0) & (ids < LOCAL_EXPERTS)]).numel())\n        row = [f"bs={bs:3d} touched={touched:2d}"]\n        for name, defs in variants.items():\n            ext = _ext(defs)\n            x = d["hidden_states"]\n            idt = ids.to(torch.int32).contiguous()\n            tw = d["topk_weights"].float().contiguous()\n            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)\n\n            def fn():\n                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, state["grid"])\n\n            med, mn = _time_graph(fn)\n            # 28.31 MB: approx. weight bytes streamed per touched expert\n            # (NVFP4 codes + scales for gate/up + down), diagnostic only.\n            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")\n        lines.append("  ".join(row))\n        print("[diag] " + lines[-1], flush=True)\n    # timeline of the main variant with debug timestamps\n    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:\n        ext = _ext(variants[dbgname])\n        G = state["grid"]\n        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)\n        sc = list(state["scratch"]) + [dbg]\n        names = ["start", "routed", "A done", "B done", "barrier", "final"]\n        for bs in shapes:\n            d = _gen_input(bs, 1234 + bs, dev)\n            x = d["hidden_states"]\n            idt = d["topk_ids"].to(torch.int32).contiguous()\n            tw = d["topk_weights"].float().contiguous()\n            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)\n            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)\n            for _ in range(3):\n                flush.add_(1)\n                dbg.zero_()\n                torch.cuda.synchronize()\n                ext.okc_run(state["w"], sc, x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, G)\n                torch.cuda.synchronize()\n            tt = dbg[:G * 8].view(G, 8).cpu().double()\n            t00 = tt[:, 0][tt[:, 0] > 0].min()\n            parts = []\n            for k, n in enumerate(names):\n                col = tt[:, k][tt[:, k] > 0]\n                if col.numel():\n                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")\n            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)\n    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)\n'
_VG_LO, _VG_HI, _VG_ONE = 193, 192, False
import types as _vg_types, threading as _vg_threading
_vg = _vg_types.ModuleType("_okc_vjeux_f35a41e")
exec(compile(_VG_SRC, "vjeux_okc_2026_f35a41e_muse_moe_w4a16.py", "exec"), _vg.__dict__)
# robust_zr (top10): zero-local-route guard for vjeux MAIN (WGS build, used here for M = 193..256). With no route to a
# local expert (njF + njS == 0) wgs_ranges() read S.jC[0], which route() never writes for zero jobs (stale shared memory):
# a zero stage cost divides by zero, the last CTA gets the stage range [-1, 0) and its x producer spins on xready[-1]
# forever (grid-barrier hang). The guard (one thread, inside the __noinline__ wgs_ranges) gives every CTA empty ranges, so
# the final pass writes zeros. Launches with >= 1 local route run the unchanged code. Only the MAIN build gets the
# guarded text (its build name gains 'srczr'); the TINY build and CUDA_SRC stay vjeux's unmodified source.
_VG_ZR_OLD = "  const int nj = S.njF + S.njS;\n  wgs_prefix(S, nj);\n"
_VG_ZR_NEW = ("  const int nj = S.njF + S.njS;\n"
              "  if (nj == 0) { S.wgr[0] = 0; S.wgr[1] = 0; S.wgr[2] = 0; S.wgr[3] = 0; return; }  // robust_zr\n"
              "  wgs_prefix(S, nj);\n")
if _vg.CUDA_SRC.count(_VG_ZR_OLD) != 1:
    raise RuntimeError("robust_zr: wgs_ranges anchor not found")
_vg.ALT_SRCS = dict(_vg.ALT_SRCS, zr=_vg.CUDA_SRC.replace(_VG_ZR_OLD, _VG_ZR_NEW))
_vg.MAIN_DEFINES = tuple(_vg.MAIN_DEFINES) + ("@zr",)  # vjeux's ALT_SRCS hook: the MAIN build compiles the guarded text
_vg.TINY2_DEFINES = ()  # only the TINY (M == 1) and MAIN builds are used
_vg.MID_DEFINES = ()
_vg_warm = []
if _MC_ACTIVE:
    def _vg_prewarm(d):
        try:
            _vg._ext(d)
        except Exception as exc:  # prepare() compiles (or falls back) itself
            print("WS-TOP25 VG prewarm failed:", repr(exc)[:200])
    _vg_sfx = ("-DOKC_PRMTSC=1",)  # the PRMT scale decode prepare() selects for positive-normal E4M3 scales
    for _vg_d in (tuple(_vg.TINY_DEFINES) + _vg_sfx, tuple(_vg._main_defines(_vg_sfx)) + _vg_sfx):
        _t = _vg_threading.Thread(target=_vg_prewarm, args=(_vg_d,), daemon=True)
        _t.start()
        _vg_warm.append(_t)
_vg_parent_prepare = prepare
_vg_parent_kernel = kernel_fn


def prepare(weights):
    state = _vg_parent_prepare(weights)
    state["vg"] = None
    if _MC_ACTIVE:
        try:
            for t in _vg_warm:
                t.join()
            state["vg"] = _vg.prepare(weights)
        except Exception as exc:
            print("WS-TOP25 VG unavailable:", repr(exc)[:300])
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    m = data["hidden_states"].shape[0]
    if (state.get("vg") is not None and (( _VG_ONE and m == 1) or _VG_LO <= m <= _VG_HI)
            and cfg["local_start"] == 0 and cfg["local_count"] == 32 and cfg["sharding"] == "ep8"
            and cfg["top_k"] == 8 and cfg["d_hidden"] == 4096 and cfg["d_expert"] == 4096 and cfg["n_experts"] == 256):
        return _vg.kernel_fn(data, state["vg"])
    return _vg_parent_kernel(data, state)
