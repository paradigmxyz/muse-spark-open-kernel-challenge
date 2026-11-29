# SPDX-License-Identifier: Apache-2.0
"""Find request-local draft continuations with rolling hashes."""

import torch
import triton
import triton.language as tl

HASH_BASE = 65599
HASH_MODULUS = 1 << 64
LOOKUP_WIDTHS = (8, 16)
SCAN_BLOCK = 4096
PREFIX_BLOCK = 256
PREFIX_POWER = pow(HASH_BASE, PREFIX_BLOCK, HASH_MODULUS)
_HASH_BASE = tl.constexpr(HASH_BASE)
_PREFIX_POWER = tl.constexpr(PREFIX_POWER)


@triton.jit
def _resolve_slot(Slots, SlotMap, row, MAPPED: tl.constexpr):
    slot = tl.load(Slots + row)
    if MAPPED:
        slot = tl.load(SlotMap + slot, slot >= 0, other=-1)
    return slot


@triton.jit(do_not_specialize_on_alignment=["Slots", "Drafts"])
def _select_match(
    Tape,
    Hashes,
    Lengths,
    Slots,
    SlotMap,
    Drafts,
    CAP: tl.constexpr,
    K: tl.constexpr,
    MAPPED: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    slot = _resolve_slot(Slots, SlotMap, row, MAPPED)
    n = tl.load(Lengths + slot, slot >= 0, other=-1)
    end = tl.full((), -1, tl.int32)
    if n >= K + WIDTH - 1:
        query = tl.load(Hashes + slot * CAP + n - 1)
        for tile in range(tl.cdiv(n, BLOCK)):
            ends = tile * BLOCK + tl.arange(0, BLOCK)
            valid = (ends >= K - 1) & (ends + WIDTH - 1 < n)
            keys = tl.load(Hashes + slot * CAP + ends, valid, other=0)
            end = tl.maximum(
                end, tl.max(tl.where(valid & (keys == query), ends, -1), 0)
            )
    # Confirm the suffix match because rolling hashes can collide.
    mismatch = tl.full((), 0, tl.int32)
    if end >= K - 1:
        for tile in range(tl.cdiv(K, BLOCK)):
            offsets = tile * BLOCK + tl.arange(0, BLOCK)
            source = tl.load(
                Tape + slot * CAP + end - K + 1 + offsets, offsets < K, other=0
            )
            suffix = tl.load(Tape + slot * CAP + n - K + offsets, offsets < K, other=0)
            mismatch += tl.sum(((offsets < K) & (source != suffix)).to(tl.int32), 0)
    offsets = tl.arange(0, WIDTH)
    valid = (end >= K - 1) & (mismatch == 0) & (offsets > 0)
    tokens = tl.load(Tape + slot * CAP + end + offsets, valid, other=0)
    # Preserve the anchor at position zero.
    tl.store(Drafts + row * WIDTH + offsets, tokens, valid)


@triton.jit(
    do_not_specialize=["stride"],
    do_not_specialize_on_alignment=["Slots", "Tokens", "Counts"],
)
def _append_tokens(
    Tape,
    Hashes,
    Lengths,
    Slots,
    SlotMap,
    Tokens,
    Counts,
    stride,
    CAP: tl.constexpr,
    K: tl.constexpr,
    POWER: tl.constexpr,
    WIDTH: tl.constexpr,
    MAPPED: tl.constexpr,
):
    row = tl.program_id(0)
    slot = _resolve_slot(Slots, SlotMap, row, MAPPED)
    n = tl.load(Lengths + slot, slot >= 0, other=-1)
    count = tl.load(Counts + row)
    valid = (slot >= 0) & (n >= 0) & (n + count <= CAP)
    key = tl.load(Hashes + slot * CAP + n - 1, valid & (n > 0), other=0).to(tl.uint64)
    for i in range(WIDTH):
        write = valid & (i < count)
        token = tl.load(Tokens + row * stride + i, write, other=0)
        old = tl.load(Tape + slot * CAP + n + i - K, write & (n + i >= K), other=0).to(
            tl.uint64
        )
        key = (
            key * _HASH_BASE + token.to(tl.uint64) - old * tl.full((), POWER, tl.uint64)
        )
        tl.store(Tape + slot * CAP + n + i, token, write)
        tl.store(Hashes + slot * CAP + n + i, key, write)
    tl.store(Lengths + slot, tl.where(valid, n + count, -1), slot >= 0)


@triton.jit
def _combine_hash(left, left_power, right, right_power):
    return left * right_power + right, left_power * right_power


@triton.jit
def _hash_power(exponent):
    value = tl.full(exponent.shape, 1, tl.uint64)
    base = tl.full((), _HASH_BASE, tl.uint64)
    while tl.sum((exponent > 0).to(tl.int32), 0) > 0:
        value *= tl.where((exponent & 1) != 0, base, 1)
        base *= base
        exponent = exponent >> 1
    return value


@triton.jit(do_not_specialize=["n", "slot"])
def _prompt_prefix(
    Tape, Prefix, Totals, n, slot, CAP: tl.constexpr, BLOCK: tl.constexpr
):
    tile = tl.program_id(0)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Tape + slot * CAP + offsets, offsets < n, other=0).to(tl.uint64)
    powers = tl.full((BLOCK,), _HASH_BASE, tl.uint64)
    prefix, _ = tl.associative_scan((values, powers), 0, _combine_hash)
    tl.store(Prefix + offsets, prefix, offsets < n)
    tl.store(
        Totals + tile, tl.sum(tl.where(tl.arange(0, BLOCK) == BLOCK - 1, prefix, 0), 0)
    )


@triton.jit(do_not_specialize=["num_tiles"])
def _prompt_carries(Totals, Carries, num_tiles, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(Totals + offsets, offsets < num_tiles, other=0).to(tl.uint64)
    powers = tl.full((BLOCK,), _PREFIX_POWER, tl.uint64)
    prefix, _ = tl.associative_scan((values, powers), 0, _combine_hash)
    tl.store(Carries, 0)
    tl.store(Carries + offsets + 1, prefix, offsets < num_tiles)


@triton.jit(do_not_specialize=["n", "slot"])
def _prompt_hashes(
    Prefix,
    Carries,
    Hashes,
    n,
    slot,
    CAP: tl.constexpr,
    K: tl.constexpr,
    POWER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    prefix = tl.load(Prefix + offsets, offsets < n, other=0).to(tl.uint64)
    carry = tl.load(Carries + offsets // BLOCK).to(tl.uint64)
    value = prefix + carry * _hash_power(offsets % BLOCK + 1)
    old_pos = offsets - K
    old_prefix = tl.load(Prefix + old_pos, (old_pos >= 0) & (offsets < n), other=0).to(
        tl.uint64
    )
    old_carry = tl.load(Carries + old_pos // BLOCK, old_pos >= 0, other=0).to(tl.uint64)
    old = old_prefix + old_carry * _hash_power(old_pos % BLOCK + 1)
    value -= old * tl.full((), POWER, tl.uint64)
    tl.store(Hashes + slot * CAP + offsets, value, offsets < n)


def select_lookup(
    tape: torch.Tensor,
    hashes: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    drafts: torch.Tensor,
    *,
    k: int,
    slot_map: torch.Tensor | None = None,
) -> None:
    width = drafts.shape[1]
    if width not in LOOKUP_WIDTHS or not drafts.is_contiguous():
        raise ValueError("lookup requires contiguous drafts of a supported width")
    _select_match[(slots.numel(),)](
        tape,
        hashes,
        lengths,
        slots,
        slots if slot_map is None else slot_map,
        drafts,
        tape.shape[1],
        k,
        slot_map is not None,
        SCAN_BLOCK,
        width,
    )


def append_lookup(
    tape: torch.Tensor,
    hashes: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    *,
    k: int,
    slot_map: torch.Tensor | None = None,
) -> None:
    _append_tokens[(slots.numel(),)](
        tape,
        hashes,
        lengths,
        slots,
        slots if slot_map is None else slot_map,
        tokens,
        counts,
        tokens.stride(0),
        tape.shape[1],
        k,
        pow(HASH_BASE, k, HASH_MODULUS),
        tokens.shape[1],
        slot_map is not None,
    )


def build_prompt_hashes(
    tape: torch.Tensor,
    hashes: torch.Tensor,
    prefix: torch.Tensor,
    totals: torch.Tensor,
    carries: torch.Tensor,
    *,
    n: int,
    slot: int,
    k: int,
) -> None:
    tiles = triton.cdiv(n, PREFIX_BLOCK)
    grid = (max(1, tiles),)
    _prompt_prefix[grid](tape, prefix, totals, n, slot, tape.shape[1], PREFIX_BLOCK)
    _prompt_carries[(1,)](
        totals, carries, tiles, triton.next_power_of_2(totals.numel())
    )
    _prompt_hashes[grid](
        prefix,
        carries,
        hashes,
        n,
        slot,
        tape.shape[1],
        k,
        pow(HASH_BASE, k, HASH_MODULUS),
        PREFIX_BLOCK,
    )
