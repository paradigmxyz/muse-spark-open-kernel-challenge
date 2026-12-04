from typing import Callable, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_candidate_bf16_id16_kernel(
    vals_ptr,
    ids_ptr,
    packed_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    vals = tl.load(vals_ptr + offsets, mask=mask, other=0.0)
    ids = tl.load(ids_ptr + offsets, mask=mask, other=0)
    value_bits = vals.to(tl.uint16, bitcast=True).to(tl.uint32)
    packed = (value_bits << 16) | ids.to(tl.uint32)
    tl.store(packed_ptr + offsets, packed.to(tl.int32, bitcast=True), mask=mask)


@triton.jit
def _select_candidate_bf16_id16_kernel(
    packed_ptr,
    indices_ptr,
    output_ids_ptr,
    output_vals_ptr,
    numel,
    gathered_width,
    local_k,
    k,
    num_org,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    row = offsets // k
    selected = tl.load(indices_ptr + offsets, mask=mask, other=0)
    word = tl.load(packed_ptr + row * gathered_width + selected, mask=mask, other=0)
    local_id = (word & 0xFFFF).to(tl.int64)
    rank = selected // local_k
    tl.store(output_ids_ptr + offsets, local_id + rank * num_org, mask=mask)
    value = (word & -65536).to(tl.float32, bitcast=True)
    tl.store(output_vals_ptr + offsets, value, mask=mask)


def pack_candidate_topk_bf16_id16(
    vals: torch.Tensor, ids: torch.Tensor
) -> Optional[torch.Tensor]:
    """Pack a BF16 bit pattern and its local uint16 ID into each int32 word."""
    if not (
        vals.is_cuda
        and ids.is_cuda
        and vals.device == ids.device
        and vals.dtype == torch.bfloat16
        and ids.dtype in (torch.int32, torch.int64)
        and vals.dim() == 2
        and ids.shape == vals.shape
        and vals.shape[0] >= 7
        and vals.shape[1] > 0
        and vals.is_contiguous()
        and ids.is_contiguous()
    ):
        return None
    packed = torch.empty(vals.shape, dtype=torch.int32, device=vals.device)
    numel = vals.numel()
    _pack_candidate_bf16_id16_kernel[(triton.cdiv(numel, 256),)](
        vals, ids, packed, numel, BLOCK=256, num_warps=4
    )
    return packed


def select_candidate_topk_bf16_id16(
    gathered: torch.Tensor, k: int, tp_size: int, num_org: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select from strided BF16 values, then restore selected FP32 values and IDs."""
    local_k = gathered.shape[1] // tp_size
    gathered_vals = gathered.view(torch.bfloat16)[:, 1::2]
    _, selected = torch.topk(gathered_vals, k, dim=-1)
    output_ids = torch.empty(selected.shape, dtype=torch.int64, device=selected.device)
    output_vals = torch.empty(selected.shape, dtype=torch.float32, device=selected.device)
    numel = selected.numel()
    _select_candidate_bf16_id16_kernel[(triton.cdiv(numel, 256),)](
        gathered,
        selected,
        output_ids,
        output_vals,
        numel,
        tp_size * local_k,
        local_k,
        k,
        num_org,
        BLOCK=256,
        num_warps=4,
    )
    return output_ids, output_vals


def compact_candidate_topk(
    vals: torch.Tensor,
    ids: torch.Tensor,
    *,
    k: int,
    num_org: int,
    org_vocab_size: int,
    org_vocab_start: int,
    tp_size: int,
    tp_rank: int,
    all_gather: Callable[..., torch.Tensor],
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Use one half-payload TP gather when the uniform vocab layout permits it."""
    if not (
        tp_size > 1
        and 0 < num_org <= 65536
        and org_vocab_size == tp_size * num_org
        and org_vocab_start == tp_rank * num_org
        and vals.dim() == 2
        and 0 < k <= vals.shape[1]
    ):
        return None
    packed = pack_candidate_topk_bf16_id16(vals, ids)
    if packed is None:
        return None
    gathered = all_gather(packed, dim=-1)
    if not (
        gathered.is_contiguous()
        and gathered.dtype == torch.int32
        and gathered.dim() == 2
        and gathered.shape == (vals.shape[0], tp_size * vals.shape[1])
    ):
        raise RuntimeError("Compact DFlash candidate gather returned an invalid layout")
    return select_candidate_topk_bf16_id16(gathered, k, tp_size, num_org)
