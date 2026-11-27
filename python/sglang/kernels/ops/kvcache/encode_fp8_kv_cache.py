"""Store unscaled BF16 K/V directly as E4M3FN in a token-major KV cache."""

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _bf16_to_e4m3fn_bits(value):
    """Match PyTorch's CUDA 13+ hardware RNE/SATFINITE conversion."""
    return value.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _encode_fp8_kv_cache(
    k,
    v,
    k_cache,
    v_cache,
    slots,
    slot_count,
    query,
    query_out,
    K_WIDTH: tl.constexpr,
    V_WIDTH: tl.constexpr,
    Q_WIDTH: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    SLOTS_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    col = start + tl.arange(0, BLOCK)
    if Q_WIDTH > 0:
        q = tl.load(query + token * Q_STRIDE + col, mask=col < Q_WIDTH, other=0)
        tl.store(
            query_out + token * Q_WIDTH + col,
            _bf16_to_e4m3fn_bits(q),
            col < Q_WIDTH,
        )
    if Q_WIDTH == 0 or start < K_WIDTH or start < V_WIDTH:
        slot = tl.load(slots + token * SLOTS_STRIDE).to(tl.int64)
        valid = (slot >= 0) & (slot < slot_count)
        tl.device_assert(valid, "FP8 KV cache write slot out of bounds")

        if valid & (slot != 0):
            key = tl.load(k + token * K_STRIDE + col, mask=col < K_WIDTH, other=0)
            value = tl.load(v + token * V_STRIDE + col, mask=col < V_WIDTH, other=0)
            tl.store(
                k_cache + slot * K_WIDTH + col, _bf16_to_e4m3fn_bits(key), col < K_WIDTH
            )
            tl.store(
                v_cache + slot * V_WIDTH + col,
                _bf16_to_e4m3fn_bits(value),
                col < V_WIDTH,
            )


def _launch_encode(
    k, v, k_cache, v_cache, slots, slot_count, query=None, query_out=None
):
    tokens, k_width = k.shape
    v_width = v.shape[1]
    q_width = query.shape[1] if query is not None else 0
    width = max(k_width, v_width, q_width)
    block = min(256, triton.next_power_of_2(width))
    _encode_fp8_kv_cache[(tokens, triton.cdiv(width, block))](
        k,
        v,
        k_cache,
        v_cache,
        slots,
        slot_count,
        query,
        query_out,
        K_WIDTH=k_width,
        V_WIDTH=v_width,
        Q_WIDTH=q_width,
        K_STRIDE=k.stride(0),
        V_STRIDE=v.stride(0),
        Q_STRIDE=query.stride(0) if query is not None else 0,
        SLOTS_STRIDE=slots.stride(0),
        BLOCK=block,
        num_warps=4,
        debug=True,
    )


@register_custom_op(mutates_args=["k_cache", "v_cache"])
def encode_fp8_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    slot_count: int,
) -> None:
    """Cast BF16 rows and scatter them into uint8 backing buffers in one launch.

    Source rows may be views into a larger projection. Cache rows and the
    source inner dimensions are contiguous. Live destination slots are unique.
    """
    _launch_encode(k, v, k_cache, v_cache, slots, slot_count)


@register_custom_op(mutates_args=["k_cache", "v_cache", "query_out"])
def encode_fp8_qkv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    slot_count: int,
    query: torch.Tensor,
    query_out: torch.Tensor,
) -> None:
    """Write contiguous E4M3FN query and the live KV rows in the same launch.

    Query and query_out are two-dimensional BF16 and uint8 views, respectively.
    Query is converted for every row, including rows with a padding KV slot.
    """
    _launch_encode(k, v, k_cache, v_cache, slots, slot_count, query, query_out)
