"""Lossless packing of FP32 logits and 31-bit vocabulary IDs for all-gather."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_kernel(values, indices, out, size, col_offset, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    value = tl.load(values + offsets, valid, other=0).to(tl.float32)
    index = tl.load(indices + offsets, valid, other=0).to(tl.int64)
    bits = value.to(tl.uint32, bitcast=True).to(tl.int64)
    word = ((index + col_offset.to(tl.int64)) << 32) | bits
    tl.store(out + offsets, word, valid)


@triton.jit
def _unpack_values_kernel(packed, out, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(packed + offsets, offsets < size, other=0)
    value = word.to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(out + offsets, value, offsets < size)


@triton.jit
def _select_ids_kernel(packed, selection, out, size, selected_width, source_width, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    row = offsets // selected_width
    index = tl.load(selection + offsets, valid, other=0).to(tl.int64)
    word = tl.load(packed + row.to(tl.int64) * source_width + index, valid, other=0)
    tl.store(out + offsets, word >> 32, valid)


def pack_vocab_topk(values, indices, col_offset):
    """Pack unchanged FP32 value bits and a nonnegative global ID below 2**31.

    The caller checks the global vocabulary size uniformly across TP ranks.
    Using integer words avoids any floating-point conversion of token IDs.
    """
    assert values.ndim == 2 and indices.shape == values.shape
    assert values.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert indices.dtype in (torch.int32, torch.int64)
    assert values.is_contiguous() and indices.is_contiguous()
    out = torch.empty(values.shape, dtype=torch.int64, device=values.device)
    if values.numel():
        _pack_kernel[(triton.cdiv(values.numel(), 256),)](
            values, indices, out, values.numel(), col_offset, BLOCK=256
        )
    return out


def unpack_vocab_topk_values(packed):
    """Restore contiguous FP32 keys so Torch top-k uses its original layout."""
    assert packed.dtype == torch.int64 and packed.is_contiguous()
    out = torch.empty(packed.shape, dtype=torch.float32, device=packed.device)
    if packed.numel():
        _unpack_values_kernel[(triton.cdiv(packed.numel(), 256),)](
            packed, out, packed.numel(), BLOCK=256
        )
    return out


def select_packed_vocab_topk_ids(packed, selection):
    """Gather IDs using the unchanged Torch top-k selection indices."""
    assert packed.dtype == torch.int64 and packed.ndim == selection.ndim == 2
    assert packed.shape[0] == selection.shape[0]
    assert packed.is_contiguous() and selection.is_contiguous()
    out = torch.empty(selection.shape, dtype=torch.int64, device=packed.device)
    if selection.numel():
        _select_ids_kernel[(triton.cdiv(selection.numel(), 256),)](
            packed, selection, out, selection.numel(), selection.shape[1], packed.shape[1], BLOCK=256
        )
    return out
