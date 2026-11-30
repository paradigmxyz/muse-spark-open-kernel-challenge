"""Large-prefill path for Marlin NVFP4 experts: dequantize, then BF16 grouped GEMM.

Chunks of local experts are expanded into Marlin's own BF16 MMA operands
(``fp4 * scale * 2^-119``) in one buffer shared by every layer, and the Triton
fused-MoE GEMMs run on them; the epilogue rounds to BF16 and then multiplies by
the BF16 per-expert global scale, as Marlin does. Outputs match
``_marlin_expert_outputs`` up to FP32 summation order.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.runtime_context import get_buffer

# Estimated, not measured: public H200 numbers put the GEMM crossover near 8K
# tokens at top-8 over 256 experts; dequantizing all 32 local Muse experts writes
# 3.2 GB of BF16 per layer, so the gate sits at 12K tokens (12288 * 8 / 256).
DENSE_MIN_ROUTES_PER_EXPERT = 384
# Arbitrary, inside the 2 GiB headroom: 16 Muse gate/up experts of 2 * 4096 * 4096
# BF16 (64 MiB each), so Muse runs 2 chunks and peaks at +1 GiB plus ~4 MiB of ids.
_DEQUANT_BUFFER_BYTES = 1 << 30
# moe_align_kernel.cu's large-batch kernel scans one bucket per thread of 1024,
# and the aligner adds a bucket for -1 routes.
_MAX_CHUNK_EXPERTS = 1023
# Copied from triton_3_5_1/E=32,N=1792,device_name=NVIDIA_H100_80GB_HBM3.json M=8192;
# not tuned here. 4 stages of 128x64 + 64x256 BF16 tiles take 192 KiB of the
# 227 KiB per-block shared memory on H100/H200.
_GEMM_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 256,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 32,
    "num_warps": 8,
    "num_stages": 4,
}


def dense_chunk_experts(*, hidden_size: int, intermediate_size: int) -> Optional[int]:
    """Experts per dequant chunk; None when one expert overflows the buffer."""
    gate_up_bytes = 2 * intermediate_size * hidden_size * torch.bfloat16.itemsize
    return min(_DEQUANT_BUFFER_BYTES // gate_up_bytes, _MAX_CHUNK_EXPERTS) or None


def chunk_route_ids(local_topk_ids: torch.Tensor, start: int, size: int):
    """Chunk-relative expert ids; -1 for routes outside ``[start, start + size)``."""
    in_chunk = (local_topk_ids >= start) & (local_topk_ids < start + size)
    return torch.where(in_chunk, local_topk_ids - start, -1).to(torch.int32)


def dense_dequant_buffer(device: torch.device) -> torch.Tensor:
    """The BF16 weight buffer every layer on ``device`` shares.

    It assumes expert layers on a device run in one stream order.
    """
    return get_buffer(
        f"muse_spark_nvfp4_dequant:{device}",
        lambda: torch.empty(
            _DEQUANT_BUFFER_BYTES // torch.bfloat16.itemsize,
            dtype=torch.bfloat16,
            device=device,
        ),
    )


def _chunked_grouped_gemm(
    chunks, *, qweight, scales, buffer, a, out, route_scale, top_k
):
    """Dequantize each expert chunk into ``buffer``, then GEMM its routes only."""
    import triton.language as tl

    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        invoke_fused_moe_kernel,
    )
    from sglang.kernels.ops.quantization.marlin_nvfp4_dequant import (
        dequant_marlin_nvfp4,
    )

    size_n, size_k = out.shape[-1], a.shape[-1]
    for start, size, chunk_ids, align in chunks:
        weight = buffer[: size * size_n * size_k].view(size, size_n, size_k)
        dequant_marlin_nvfp4(
            qweight[start : start + size], scales[start : start + size], weight
        )
        invoke_fused_moe_kernel(
            a,
            weight,
            None,
            out,
            None,
            None,
            None,
            route_scale,
            chunk_ids,
            *align,
            mul_routed_weight=True,
            top_k=top_k,
            config=_GEMM_CONFIG,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            round_before_routed_weight=True,
        )


def dense_expert_outputs(
    *,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    intermediate_size: int,
    chunk_experts: int,
) -> torch.Tensor:
    """Per-route outputs ``[tokens, top_k, hidden]``; rows of -1 routes are undefined.

    ``w13`` and ``w2`` are Marlin ``(weight, scale, global_scale)`` triples.
    """
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size

    num_tokens, hidden = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    num_local = w13[0].shape[0]
    num_routes = num_tokens * top_k
    chunks = []
    for start in range(0, num_local, chunk_experts):
        size = min(chunk_experts, num_local - start)
        chunk_ids = chunk_route_ids(local_topk_ids, start, size)
        # Dropping -1 routes keeps the GEMM from zero-filling other chunks' rows.
        align = moe_align_block_size(
            chunk_ids, _GEMM_CONFIG["BLOCK_SIZE_M"], size, ignore_invalid_expert=True
        )
        chunks.append((start, size, chunk_ids, align))

    route_experts = local_topk_ids.clamp(min=0).long()
    buffer = dense_dequant_buffer(hidden_states.device)
    cache13 = hidden_states.new_empty(num_routes * max(2 * intermediate_size, hidden))
    cache1 = cache13[: num_routes * 2 * intermediate_size].view(num_routes, -1)
    cache2 = hidden_states.new_empty((num_routes, intermediate_size))
    cache3 = cache13[: num_routes * hidden].view(num_tokens, top_k, hidden)

    # Every gate/up chunk runs before any down chunk, since cache3 aliases cache1.
    _chunked_grouped_gemm(
        chunks,
        qweight=w13[0],
        scales=w13[1],
        buffer=buffer,
        a=hidden_states,
        out=cache1,
        route_scale=w13[2].float()[route_experts],
        top_k=top_k,
    )
    silu_and_mul(cache1, cache2, expert_ids=local_topk_ids.view(-1), expert_step=1)
    _chunked_grouped_gemm(
        chunks,
        qweight=w2[0],
        scales=w2[1],
        buffer=buffer,
        a=cache2,
        out=cache3,
        route_scale=w2[2].float()[route_experts],
        top_k=1,
    )
    return cache3
