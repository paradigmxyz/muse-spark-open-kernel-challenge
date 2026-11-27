"""One-shot NVLink collectives over a symmetric-memory buffer (layers/layernorm_sp.py)."""

import torch
import triton
import triton.language as tl

_PUSH_BLOCK_WORDS = 4096
_SUM_BLOCK = 2048
_PULL_BLOCK_ROWS = 8


@triton.jit
def _push_kernel(
    src, ptr_table, num_words, src_stride, dst_offset, rank, world, BLOCK: tl.constexpr
):
    # Consecutive programs store to different ranks (from rank + 1): all peer links stay busy.
    pid = tl.program_id(0)
    dst = (pid + rank + 1) % world
    idx = (pid // world).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < num_words
    v = tl.load(src + dst.to(tl.int64) * src_stride + idx, mask=mask)
    # Without the alignment hint the peer stores are not vectorized.
    base = tl.multiple_of(tl.load(ptr_table + dst).to(tl.pointer_type(tl.int32)), 16)
    tl.store(base + dst_offset + idx, v, mask=mask)


@triton.jit
def _pull_rows_kernel(
    ptr_table,
    out,
    src_offset,
    num_rows,
    rank,
    world,
    ROW_WORDS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    src = (pid + rank + 1) % world
    row = ((pid // world) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)[:, None]
    col = tl.arange(0, ROW_WORDS)[None, :]
    mask = row < num_rows
    base = tl.multiple_of(tl.load(ptr_table + src).to(tl.pointer_type(tl.int32)), 16)
    v = tl.load(base + src_offset + row * ROW_WORDS + col, mask=mask)
    tl.store(out + row * (world * ROW_WORDS) + src * ROW_WORDS + col, v, mask=mask)


@triton.jit
def _sum_slots_kernel(
    slots, out, num_elements, slot_stride, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < num_elements
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(WORLD):
        acc += tl.load(slots + s * slot_stride + idx, mask=mask).to(tl.float32)
    tl.store(out + idx, acc.to(tl.bfloat16), mask=mask)


def push(symm, src: torch.Tensor, dst_offset_words: int, to_owners: bool = False):
    """Store ``src`` at word ``dst_offset_words`` of every rank's ``symm`` buffer (to_owners: block d to rank d)."""
    assert src.is_contiguous() and src.nbytes % 16 == 0
    words = src.view(-1).view(torch.int32)
    world = symm.world_size
    n = words.numel() // world if to_owners else words.numel()
    _push_kernel[(world * triton.cdiv(n, _PUSH_BLOCK_WORDS),)](
        words,
        symm.ptr_table,
        n,
        n if to_owners else 0,
        dst_offset_words,
        symm.rank,
        world,
        BLOCK=_PUSH_BLOCK_WORDS,
        num_warps=8,
    )


def pull_rows_supported(width: int) -> bool:
    """Whether ``pull_rows`` handles rows of ``width`` bf16 elements per rank."""
    return width % 8 == 0 and (width & (width - 1)) == 0


def pull_rows(symm, out: torch.Tensor, src_offset: int):
    world = symm.world_size
    rows, width = out.shape[0], out.shape[1] // world
    assert out.is_contiguous() and pull_rows_supported(width) and src_offset % 8 == 0
    _pull_rows_kernel[(world * triton.cdiv(rows, _PULL_BLOCK_ROWS),)](
        symm.ptr_table,
        out.view(torch.int32),
        src_offset // 2,
        rows,
        symm.rank,
        world,
        ROW_WORDS=width // 2,
        BLOCK_ROWS=_PULL_BLOCK_ROWS,
        num_warps=4,
    )
    return out


def sum_slots(
    slots: torch.Tensor, out: torch.Tensor, slot_stride: int, world: int
) -> torch.Tensor:
    """``out`` = the FP32 sum of bf16 ``slots[s * slot_stride:]`` in order ``s``, rounded once."""
    n = out.numel()
    _sum_slots_kernel[(triton.cdiv(n, _SUM_BLOCK),)](
        slots, out, n, slot_stride, WORLD=world, BLOCK=_SUM_BLOCK, num_warps=8
    )
    return out
