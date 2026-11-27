# SPDX-License-Identifier: Apache-2.0
"""Fuse pooler RMSNorm and counter setup, which need no route, while routing runs.

Prepare 2 to 256 contiguous BF16 CUDA rows of width 4096 for persistent
NVFP4 Marlin experts with MuseSpark1xRMSNorm. Other calls use normal dispatch.
Fused and standalone RMSNorm square, sum and multiply in FP32 and store BF16.
Each call allocates its own counters: streams and graphs share no request data.
"""

import torch
import triton
import triton.language as tl


class PreparedInput:
    def __init__(self, source, normalized, counters):
        self.source = source
        self.normalized = normalized
        self.counters = counters


@triton.jit
def _norm_and_counters(X, W, Y, C, M: tl.constexpr, H: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        h = tl.arange(0, H)
        x = tl.load(X + row * H + h).to(tl.float32)
        weight = tl.load(W + h).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
        tl.store(Y + row * H + h, (x * inv) * weight)
    # Zero the launcher's 64 KiB counter row, even when M is below 16.
    if row < 16:
        col = row * 1024 + tl.arange(0, 1024)
        tl.store(C + col, 0)


def _plain(module):
    return (
        not module._forward_pre_hooks
        and not module._forward_hooks
        and "forward" not in module.__dict__
        and not getattr(module, "_compiled_call_impl", None)
    )


def prepare(experts, x, norm):
    """Return a PreparedInput tied to x, or None."""
    from torch.nn.modules import module as hooks

    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    # Direct launches bypass hooks, autograd, compiled forwards and tensor overrides.
    if (
        not getattr(experts, "use_marlin", False)
        or experts.__dict__.get("_persistent_nvfp4") is None
        or any(
            experts.__dict__.get("_persistent_nvfp4_" + name) is not None
            for name in ("regs", "ack", "halves")
        )
        or type(norm) is not MuseSpark1xRMSNorm
        or not _plain(norm)
        or not _plain(experts)
        or hooks._global_forward_pre_hooks
        or hooks._global_forward_hooks
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch._C._len_torch_dispatch_stack()
        or torch._C._is_torch_function_mode_enabled()
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != 4096
        or not 2 <= x.shape[0] <= 256
        or not x.is_contiguous()
    ):
        return None
    weight = norm._get_effective_weight()
    if (
        type(weight) is not torch.Tensor
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.shape != (x.shape[1],)
        or not weight.is_contiguous()
    ):
        return None
    y = torch.empty_like(x)
    counters = torch.empty((1, 16384), dtype=torch.int32, device=x.device)
    _norm_and_counters[(max(16, x.shape[0]),)](
        x,
        weight,
        y,
        counters,
        x.shape[0],
        x.shape[1],
        norm.eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return PreparedInput(x, y, counters)


def run(experts, prepared, ids, scores, post_norm):
    """Return the weighted local sum using this stream's prepared input."""
    from sglang.srt.layers.moe import nvfp4_persistent as persistent

    if experts._post_expert_norm is not post_norm:
        experts.set_post_expert_norm(post_norm)
    source = experts._post_expert_norm_weight
    if (
        source is None
        or not experts._post_expert_norm_weight_first
        or experts._post_expert_norm_eps != persistent.NORM_EPS
    ):
        # persistent.run raises the usual error for unsupported norms.
        return persistent.run(experts, prepared.normalized, ids, scores)
    state = experts._persistent_nvfp4
    if state.get("norm_source") is not source:
        state["norm_source"] = source
        state["norm_weight"] = source.float().contiguous()
    x = prepared.normalized
    ids = ids.to(torch.int32).contiguous()
    scores = scores.float().contiguous()
    out = torch.empty_like(x)
    weights = (
        experts.w13_weight.data_ptr(),
        experts.w13_weight_scale.data_ptr(),
        experts.w13_weight_scale_2.data_ptr(),
        experts.w2_weight.data_ptr(),
        experts.w2_weight_scale.data_ptr(),
        experts.w2_weight_scale_2.data_ptr(),
        state["norm_weight"].data_ptr(),
    )
    config = next(c for c in persistent._CONFIGS if x.shape[0] <= c[1])
    persistent._launch(
        state["module"],
        config,
        experts,
        x,
        ids,
        scores,
        out,
        prepared.counters,
        weights,
        state["sms"],
    )
    return out
