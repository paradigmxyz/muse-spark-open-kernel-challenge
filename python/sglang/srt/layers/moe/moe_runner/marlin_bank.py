"""Dense grouped GEMMs over a Marlin NVFP4 weight bank, for long prefill forwards.

Marlin decodes each 4-bit weight block every time a CTA multiplies by it. With many
routes per expert it is faster to expand a layer's bank once and run a dense GEMM.

Per call: sort this rank's routes by expert on the device (no host sync, so a CUDA graph
can hold it) and gather their rows; expand the first matrix's gate rows to BF16 and
grouped_mm, then its up rows into the same scratch and grouped_mm; the epilogue and the
gated SiLU as one kernel; expand the second matrix; grouped_mm; the epilogue folded into
the scatter back to route slots. The caller runs the post-expert norm on the result, as
after Marlin.

Taking the first matrix in two halves keeps the scratch at E x I x H, the second
matrix's size. The halves split the GEMM's output columns, not its sums: each output
still sums one input row against one weight row over all of K, from the same expanded
bits. So the result is the bits one grouped_mm over all 2I rows would give, when each
half runs the same kernel and K order as that call. torch picks the kernel from the rows
per group and the output width, and takes another one when either is 128 or less, so at
I = 128 the halves can run a different kernel than a 2I-wide call would. This file does
not check which one runs.

Against Marlin:
- The expansion writes each weight as e2m1 x e4m3 x 2^-7 in BF16 (the block scale; the
  global scale comes in the epilogue). A nonzero product has at most 6 significant bits
  (2 from e2m1, 4 from e4m3) and is at least 2^-17, so the BF16 multiply that forms it
  does not round. For a normal or zero scale Marlin forms the same product times
  2^-112, and its global scale carries the 2^112.
- For a block whose e4m3 scale is subnormal, Marlin's BF16 scale decode makes the
  product round to zero; this path keeps the block's value.
- The GEMMs are torch grouped_mm on BF16 operands, accumulating in FP32 and rounding to
  BF16 at the output, where Marlin's epilogue rounds. The epilogue is Marlin's,
  bf16(bf16(acc) x bf16(gs) x 2^7).
- The two kernels sum in different orders, and Marlin's accumulator sits 2^-112 below
  this one, so where it is subnormal Marlin rounds more coarsely. The result is close to
  Marlin's, not bit-equal.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.moe.marlin_bank import (
    build_marlin_bank_kernels,
    marlin_bank_gather,
    marlin_bank_scale_scatter,
    marlin_bank_scale_silu,
)
from sglang.kernels.ops.quantization.marlin_bank_dequant import marlin_bank_dequant
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer, max_prefill_buffer_tokens
from sglang.srt.utils.common import (
    get_device_capability,
    is_cuda,
    log_info_on_rank0,
    print_warning_once,
)

logger = logging.getLogger(__name__)

# Routes per global expert from which a forward leaves Marlin: the lowest size that won
# every timed pair on H200 (v0.5.23, 8 GPUs, 32 local experts). Re-tune with the kernels.
MARLIN_BANK_MIN_ROUTES_PER_GLOBAL_EXPERT = 192
# The scratch's budget per GPU, a choice: 1 GiB, which Muse's 32 x 4096 x 4096 BF16
# experts per rank fill exactly at EP 8; below EP 8 the layer stays on Marlin.
_MAX_SCRATCH_BYTES = 1 << 30


def _scratch_numel(layer) -> int:
    # One half of the first matrix, E x I x H, or the second matrix, E x H x I.
    return (
        layer.num_local_experts
        * layer.intermediate_size_per_partition
        * layer.hidden_size
    )


def _bank_mismatch(layer) -> Optional[str]:
    # Triton block widths and the SiLU kernel's vectors need powers of two; the
    # expansion's 8 warps need K / 16 a multiple of 8 tiles and R a multiple of 64.
    e, h, i = (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
    )
    if layer.params_dtype != torch.bfloat16:
        return f"params dtype {layer.params_dtype}"
    if any(n < 128 or n & (n - 1) for n in (h, i)):
        return f"hidden {h} and intermediate {i} must be powers of two of at least 128"
    if _scratch_numel(layer) * 2 > _MAX_SCRATCH_BYTES:
        return f"{_scratch_numel(layer) * 2 / 2**30:g} GiB of scratch per GPU"
    want = (
        (layer.w13_weight.shape, (e, h // 16, 4 * i)),
        (layer.w2_weight.shape, (e, i // 16, 2 * h)),
        (layer.w13_weight_scale.shape, (e, h // 16, 2 * i)),
        (layer.w2_weight_scale.shape, (e, i // 16, h)),
    )
    for got, need in want:
        if tuple(got) != need:
            return f"bank shape {tuple(got)}, expected {need}"
    for words, codes in (
        (layer.w13_weight, layer.w13_weight_scale),
        (layer.w2_weight, layer.w2_weight_scale),
    ):
        if words.dtype != torch.int32 or codes.element_size() != 1:
            return f"bank dtypes {words.dtype}, {codes.dtype}"
    if layer.w13_weight_scale_2.numel() != e or layer.w2_weight_scale_2.numel() != e:
        return "global scales are not per expert"
    return None


def _floor_out_of_reach(layer) -> Optional[str]:
    # The largest prefill forward is the chunk when chunked prefill is on; off (0), a
    # forward is bounded only by the prompt, and the scratch stays.
    tokens = max_prefill_buffer_tokens()
    routes = tokens * layer.top_k / layer.global_num_experts
    if 0 < tokens and routes < MARLIN_BANK_MIN_ROUTES_PER_GLOBAL_EXPERT:
        return (
            f"the largest prefill forward, {tokens} tokens, reaches {routes:g} routes "
            f"per global expert, under {MARLIN_BANK_MIN_ROUTES_PER_GLOBAL_EXPERT}"
        )
    return None


def _allocate_scratch(device: torch.device, numel: int) -> torch.Tensor:
    log_info_on_rank0(
        logger,
        "Marlin bank expansion: %.2f GiB of scratch per GPU, from %d routes per "
        "global expert" % (numel * 2 / 2**30, MARLIN_BANK_MIN_ROUTES_PER_GLOBAL_EXPERT),
    )
    return torch.empty(numel, dtype=torch.bfloat16, device=device)


def _warm_marlin_bank_moves(
    num_experts: int, hidden_size: int, top_k: int, device: torch.device
) -> None:
    # Compile the Triton gather and scatter here, on one token with every expert empty.
    x = torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=device)
    order = torch.arange(top_k, device=device)
    offs = torch.zeros(num_experts, dtype=torch.int32, device=device)
    rows = torch.empty((top_k, hidden_size), dtype=torch.bfloat16, device=device)
    marlin_bank_gather(x, order, offs, rows)
    marlin_bank_scale_scatter(
        rows,
        order,
        offs,
        torch.full((top_k,), -1, dtype=torch.int32, device=device),
        torch.zeros(num_experts, dtype=torch.float32, device=device),
        torch.empty((1, top_k, hidden_size), dtype=torch.bfloat16, device=device),
    )


def prepare_marlin_bank(layer) -> None:
    """Call after the Marlin repack and before the KV pool is sized, so the pool leaves
    room for the scratch. Leaves the layer on Marlin at every size if the path is off."""
    # The kernels use Hopper's instruction forms, and the rate is measured there.
    if (
        not envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_BANK.get()
        or not is_cuda()
        or get_device_capability(layer.w13_weight.device.index)[0] != 9
    ):
        return
    why = _bank_mismatch(layer) or _floor_out_of_reach(layer)
    if why is not None:
        print_warning_once(f"Marlin bank expansion off, keeping Marlin: {why}")
        return
    # Build here, not inside the first long forward.
    build_marlin_bank_kernels()
    device = layer.w13_weight.device
    _warm_marlin_bank_moves(
        layer.num_local_experts, layer.hidden_size, layer.top_k, device
    )
    # The bank stores bf16(gs) x 2^119; the epilogue wants bf16(gs) x 2^7.
    layer._marlin_bank_g13 = (
        layer.w13_weight_scale_2.float().reshape(-1) * 2.0**-112
    ).contiguous()
    layer._marlin_bank_g2 = (
        layer.w2_weight_scale_2.float().reshape(-1) * 2.0**-112
    ).contiguous()
    # One half of w13 or all of w2 at a time, shared by the rank's same-shaped layers: a
    # forward runs them in sequence, and each expands into it before reading it.
    numel = _scratch_numel(layer)
    layer._marlin_bank_scratch = get_buffer(
        f"marlin_bank_scratch_{numel}_{device}",
        lambda: _allocate_scratch(device, numel),
    )


def _sort_routes(
    local_ids: torch.Tensor, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # order int64 [n]: slots in expert order, other GPUs' last; offs int32 [E]: row ends;
    # e_sorted int32 [n]: each sorted row's expert, -1 past the local routes.
    flat = local_ids.view(-1)
    n, e = flat.numel(), num_experts
    key = torch.where(flat >= 0, flat, e).long()
    slot = torch.arange(n, device=flat.device)
    cell = key * n + slot
    cs = (
        torch.zeros((e + 1) * n, dtype=torch.int32, device=flat.device)
        .scatter_(0, cell, 1)
        .cumsum(0, dtype=torch.int32)
    )
    order = torch.empty(n, dtype=torch.int64, device=flat.device).scatter_(
        0, cs[cell].long() - 1, slot
    )
    offs = cs.view(e + 1, n)[:e, -1].contiguous()
    k = key[order]
    return order, offs, torch.where(k < e, k, -1).to(torch.int32)


def marlin_bank_expert_outputs(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    g13: torch.Tensor,
    g2: torch.Tensor,
    scratch: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expert outputs [M, top_k, H] bf16 (other GPUs' rows unwritten) and local ids
    [M, top_k] int32 (-1 for other GPUs' routes), as Marlin's path returns them."""
    x = hidden_states.contiguous()
    m, h = x.shape
    e, i, top_k = num_experts, intermediate_size, topk_ids.shape[1]
    rows = m * top_k
    local_ids = topk_ids.to(torch.int32)
    if expert_map is not None:
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )

        local_ids = _map_topk_ids_to_local_experts(local_ids, expert_map)
    local_ids = local_ids.contiguous()
    order, offs, e_sorted = _sort_routes(local_ids, e)

    a1 = torch.empty((rows, h), device=x.device, dtype=x.dtype)
    marlin_bank_gather(x, order, offs, a1)
    w1 = scratch.view(e, i, h)
    # Gate rows 0 .. I - 1, then up rows I .. 2I - 1, each [rows, I]; rows past offs[-1]
    # unwritten. The second expansion overwrites the first after its GEMM read it.
    marlin_bank_dequant(w13, w13_scale, w1, 0)
    h_gate = torch.nn.functional.grouped_mm(a1, w1.transpose(-2, -1), offs=offs)
    marlin_bank_dequant(w13, w13_scale, w1, i)
    h_up = torch.nn.functional.grouped_mm(a1, w1.transpose(-2, -1), offs=offs)
    del a1
    a2 = torch.empty((rows, i), device=x.device, dtype=x.dtype)
    marlin_bank_scale_silu(h_gate, h_up, a2, e_sorted, g13, offs)
    del h_gate, h_up
    w2_dense = scratch.view(e, h, i)
    marlin_bank_dequant(w2, w2_scale, w2_dense, 0)
    ys = torch.nn.functional.grouped_mm(a2, w2_dense.transpose(-2, -1), offs=offs)
    del a2
    y = torch.empty((m, top_k, h), device=x.device, dtype=x.dtype)
    marlin_bank_scale_scatter(ys, order, offs, e_sorted, g2, y)
    return y, local_ids
