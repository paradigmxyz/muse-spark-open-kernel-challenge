"""BF16 routed experts on sm_90a: weight prep, launch and the weighted-sum combine."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

HIDDEN_SIZE = 4096
# Must match WIDE, NLOCAL and TOPK in bf16_moe_sm90.cuh.
TILE_TOKENS = 128
MAX_LOCAL_EXPERTS = 64
MAX_TOP_K = 8


@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_bf16_moe_sm90",
        cuda_files=["muse_spark/bf16_moe_sm90.cuh"],
        cuda_wrappers=[("run", "sglang::muse_spark_bf16_moe_sm90::run")],
    )


@cache_once
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def is_supported(gate_up: torch.Tensor, down: torch.Tensor, top_k: int) -> bool:
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or not gate_up.is_cuda
    ):
        return False
    num_local = gate_up.shape[0]
    return (
        torch.cuda.get_device_capability(gate_up.device) == (9, 0)
        and gate_up.dtype == down.dtype == torch.bfloat16
        and tuple(gate_up.shape) == (num_local, 2 * HIDDEN_SIZE, HIDDEN_SIZE)
        and tuple(down.shape) == (num_local, HIDDEN_SIZE, HIDDEN_SIZE)
        and gate_up.is_contiguous()
        and down.is_contiguous()
        and 1 <= num_local <= MAX_LOCAL_EXPERTS
        and 1 <= top_k <= MAX_TOP_K
    )


# The norm and weighted sum of _post_expert_norm_weighted_sum_kernel, reading route rows through pos.
@triton.jit
def _norm_weighted_sum(
    y_ptr,
    pos_ptr,
    tw_ptr,
    nw_ptr,
    out_ptr,
    eps,
    D: tl.constexpr,
    K: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    WEIGHT_FIRST: tl.constexpr,
):
    t = tl.program_id(0)
    j = tl.arange(0, D)
    if HAS_WEIGHT:
        w = tl.load(nw_ptr + j).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(K):
        p = tl.load(pos_ptr + t * K + k)
        if p >= 0:
            x = tl.load(y_ptr + p.to(tl.int64) * D + j).to(tl.float32)
            if APPLY_NORM:
                if HAS_WEIGHT and WEIGHT_FIRST:
                    y = x * w
                    var = tl.sum(y * y, axis=0) / D
                    y = y * tl.rsqrt(var + eps)
                elif HAS_WEIGHT:
                    var = tl.sum(x * x, axis=0) / D
                    y = x * tl.rsqrt(var + eps) * w
                else:
                    var = tl.sum(x * x, axis=0) / D
                    y = x * tl.rsqrt(var + eps)
            else:
                y = x
            acc += y * tl.load(tw_ptr + t * K + k).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * D + j, acc.to(out_ptr.dtype.element_ty))


def muse_spark_bf16_moe_sm90(
    x,
    topk_ids,
    topk_weights,
    w13,
    w2,
    norm_weight,
    eps,
    weight_first,
    apply_norm,
    lstart,
):
    """Local BF16 experts: per-route norm and weighted sum of this rank's routes."""
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.contiguous()
    num_tokens, top_k = ids.shape
    out = torch.empty((num_tokens, HIDDEN_SIZE), dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return out
    routes = num_tokens * top_k
    pos = torch.empty((routes,), dtype=torch.int32, device=x.device)
    work = torch.empty(
        (4 + 4 * (routes // TILE_TOKENS + 2 * w13.shape[0]),),
        dtype=torch.int32,
        device=x.device,
    )
    # Expert-sorted input (later the output) and SwiGLU output; a tile may read TILE_TOKENS rows past the end.
    buf = torch.empty(
        (2, routes + TILE_TOKENS, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device
    )
    _jit_module().run(x, ids, w13, w2, pos, work, buf, lstart, _num_sms(x.device.index))
    _norm_weighted_sum[(num_tokens,)](
        buf[0],
        pos,
        tw,
        norm_weight if norm_weight is not None else tw,
        out,
        eps,
        D=HIDDEN_SIZE,
        K=top_k,
        APPLY_NORM=apply_norm,
        HAS_WEIGHT=norm_weight is not None,
        WEIGHT_FIRST=weight_first,
        num_warps=8,
        num_stages=2,
    )
    return out
