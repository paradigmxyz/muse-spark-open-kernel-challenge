"""Hybrid n-gram plus model drafting for DFLASH: prompt lookup from a request's own text.

When a request's last block of ids (its bonus token and the ids before it; the
match length is the verify block size) occurred earlier in its own prompt or
output with a block of ids after it, those ids are verified instead of the
draft model's drafts; of several such occurrences, the one whose match with the
request's own recent ids goes on furthest back (up to eight blocks; ties to the
latest). The draft model still runs and writes its KV as before, the verify
keeps its width, and the target's greedy accept decides every committed token;
every TP rank computes the same lookup.

A request's ids live in an int32 row indexed by its req_pool_idx, as
req_to_token is: each prefill rewrites the row from the request's own ids and
zeroes the rest, each verify writes the bonus and the committed tokens, and the
lookup reads only below the request's own length. Tile results
are per-call scratch, fully written before the merge and never kept on the worker.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN
from sglang.srt.utils.common import is_pin_memory_available


@triton.jit
def _match_length(row, prefix, pos, MATCH: tl.constexpr, SPAN: tl.constexpr, SPAN_P2: tl.constexpr):
    back = tl.arange(0, SPAN_P2)
    extend = (back >= MATCH) & (back < SPAN)
    mine = tl.load(row + prefix - back, mask=extend & (prefix >= back), other=-1)
    prior = tl.load(row + pos - back, mask=extend & (pos >= back), other=-2)
    mismatch = extend & ((prefix < back) | (pos < back) | (mine != prior))
    return tl.min(tl.where(mismatch, back, SPAN), 0)


@triton.jit
def _lookup_tiles_kernel(ids, stride, slots, prefix_lens, drafts, drafts_stride, keys,
                         PARTS: tl.constexpr, MATCH: tl.constexpr, SPAN: tl.constexpr,
                         SPAN_P2: tl.constexpr, BLOCK: tl.constexpr):
    b, tile = tl.program_id(0), tl.program_id(1)
    row = ids + tl.load(slots + b).to(tl.int64) * stride
    prefix = tl.load(prefix_lens + b).to(tl.int64)
    bonus = tl.load(drafts + b * drafts_stride).to(tl.int32)
    p = MATCH - 1 + tile * BLOCK + tl.arange(0, BLOCK)
    # A candidate ends at p and has MATCH - 1 known ids after it, all below
    # this request's prefix. The current bonus comes from drafts, not history.
    hit = p < prefix - MATCH + 1
    hit &= tl.load(row + p, mask=hit, other=-1) == bonus
    for k in tl.static_range(1, MATCH):
        mine = tl.load(row + prefix - k, mask=prefix >= k, other=-1)
        hit &= tl.load(row + p - k, mask=hit, other=-2) == mine
    key = tl.full((), -1, tl.int64)
    if tl.max(hit.to(tl.int32), 0) > 0:
        pos = tl.max(tl.where(hit, p, -1), 0)
        length = _match_length(row, prefix, pos, MATCH, SPAN, SPAN_P2)
        key = length.to(tl.int64) * stride + pos
        # A full-span match at the latest position is the exact maximum of
        # both sort keys. This also handles dense repetitive histories cheaply.
        if length < SPAN:
            count = tl.sum(hit.to(tl.int32), 0)
            if count <= 4:
                # For a few matches, compare their backward tokens in parallel
                # instead of issuing one dependent load per preceding token.
                remaining = hit & (p != pos)
                for _ in range(count - 1):
                    pos = tl.max(tl.where(remaining, p, -1), 0)
                    length = _match_length(row, prefix, pos, MATCH, SPAN, SPAN_P2)
                    key = tl.maximum(key, length.to(tl.int64) * stride + pos)
                    remaining &= p != pos
            else:
                # Bound the work for many short matches: extend all hit lanes
                # together, so the loop count depends only on the span bound.
                lengths = tl.full((BLOCK,), MATCH, tl.int32)
                alive = hit
                for back in tl.static_range(MATCH, SPAN):
                    alive &= (p >= back) & (prefix >= back)
                    mine = tl.load(row + prefix - back, mask=prefix >= back, other=-1)
                    alive &= tl.load(row + p - back, mask=alive, other=-2) == mine
                    lengths += alive.to(tl.int32)
                key = tl.max(tl.where(hit, lengths.to(tl.int64) * stride + p, -1), 0)
    # Every tile writes, including tiles past the current request's length.
    tl.store(keys + b * PARTS + tile, key)


@triton.jit
def _lookup_merge_kernel(ids, stride, slots, drafts, drafts_stride, keys,
                         PARTS: tl.constexpr, PARTS_P2: tl.constexpr,
                         MATCH: tl.constexpr, CONT_P2: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, PARTS_P2)
    key = tl.max(tl.load(keys + b * PARTS + j, mask=j < PARTS, other=-1), 0)
    pos = key % stride
    row = ids + tl.load(slots + b).to(tl.int64) * stride
    k = tl.arange(0, CONT_P2)
    take = (key >= 0) & (k < MATCH - 1)
    token = tl.load(row + pos + 1 + k, mask=take, other=0)
    tl.store(drafts + b * drafts_stride + 1 + k, token.to(drafts.dtype.element_ty), mask=take)


@triton.jit
def _record_kernel(ids, stride, slots, prefix_lens, drafts, drafts_stride, out, out_stride,
                   commit_lens, WIDTH: tl.constexpr, WIDTH_P2: tl.constexpr):
    b = tl.program_id(0)
    row = ids + tl.load(slots + b).to(tl.int64) * stride + tl.load(prefix_lens + b).to(tl.int64)
    tl.store(row, tl.load(drafts + b * drafts_stride).to(tl.int32))
    j = tl.arange(0, WIDTH_P2)
    take = (j < tl.load(commit_lens + b)) & (j < WIDTH)
    tl.store(row + 1 + j, tl.load(out + b * out_stride + j, mask=take, other=0).to(tl.int32), mask=take)


def _rows(worker):
    """The rows, kept only where the worker runs its Triton accept kernel and
    they cost at most 1 GiB (a second req_to_token, one int32 per position)."""
    if not worker._use_triton_accept_bonus:
        return None
    rows = worker.__dict__.get("_prompt_lookup_rows")
    if rows is None:
        r2t = worker.model_runner.req_to_token_pool.req_to_token
        if r2t.shape[0] * (r2t.shape[1] + worker.block_size + 1) > 1 << 28:
            return None
        # Room for one verify block past the longest prefix.
        rows = torch.zeros((r2t.shape[0], r2t.shape[1] + worker.block_size + 1), dtype=torch.int32, device=r2t.device)
        worker._prompt_lookup_rows = rows
    return rows


def record_prefill(worker, batch) -> None:
    rows = _rows(worker)
    if rows is None:
        return
    pin = is_pin_memory_available(rows.device)
    for req in batch.reqs:
        fill_ids = req.get_fill_ids()
        n = min(len(fill_ids), rows.shape[1])
        row = rows[req.kv.req_pool_idx]
        if n:
            src = torch.frombuffer(fill_ids, dtype=torch.int64)[:n].to(torch.int32)
            row[:n].copy_(src.pin_memory() if pin else src, non_blocking=pin)
        row[n:].zero_()


def propose(worker, batch, drafts, prefix_lens) -> None:
    # Only for plain greedy verification of a linear chain, and only where every
    # running request's row is current (no disaggregated decode, no mixed chunk).
    rows = _rows(worker)
    if (
        rows is None
        or SIMULATE_ACC_LEN > 0
        or not (batch.sampling_info is None or batch.sampling_info.is_all_greedy)
        or batch.has_grammar
        or batch.return_logprob
        or worker._selector_sample is not None
        or worker._is_domino
        or worker.lilicorr is not None
        or worker._need_mamba_verify_commit
        or get_parallel().attn_dp_enabled
        or get_parallel().pp_size != 1
        or get_disagg().disaggregation_mode != "null"
        or get_schedule().enable_mixed_chunk
    ):
        return
    # Only real requests enter the grid: a padded row never touches a slot.
    n, width = min(drafts.shape[0], batch.req_pool_indices.shape[0]), drafts.shape[1]
    if n == 0 or width < 2:
        return
    # Keep the existing scan tile width; parallel tiles avoid a long serial
    # prompt walk on one SM. Scratch belongs only to this call (or graph replay).
    parts = triton.cdiv(rows.shape[1], 8192)
    keys = torch.empty((n, parts), dtype=torch.int64, device=rows.device)
    _lookup_tiles_kernel[(n, parts)](
        rows, rows.stride(0), batch.req_pool_indices, prefix_lens, drafts, drafts.stride(0), keys,
        PARTS=parts, MATCH=width, SPAN=8 * width, SPAN_P2=triton.next_power_of_2(8 * width),
        BLOCK=8192, num_warps=16,
    )
    _lookup_merge_kernel[(n,)](
        rows, rows.stride(0), batch.req_pool_indices, drafts, drafts.stride(0), keys,
        PARTS=parts, PARTS_P2=triton.next_power_of_2(parts), MATCH=width,
        CONT_P2=triton.next_power_of_2(width - 1),
    )


def record_verify(worker, batch, drafts, out_tokens, commit_lens, prefix_lens) -> None:
    rows = _rows(worker)
    if rows is not None:
        n, width = min(out_tokens.shape[0], batch.req_pool_indices.shape[0]), out_tokens.shape[1]
        _record_kernel[(n,)](
            rows, rows.stride(0), batch.req_pool_indices, prefix_lens, drafts, drafts.stride(0),
            out_tokens, out_tokens.stride(0), commit_lens, WIDTH=width, WIDTH_P2=triton.next_power_of_2(width),
        )
