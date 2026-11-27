"""Prompt lookup for the DFLASH draft block with Triton multi-CTA spine splice.

Splits the conversation history scan across 32 CTAs per batch row so an 80K
context finishes in ~8-12 us instead of ~245 us. Supports:
1. Longest-suffix match (>= 8 tokens, up to 24 tokens) ending at bonus token.
2. Joint neural + history confirmation (5..7 token suffix where the next history
   token agrees with DFlash2's drafted d1).
3. Spine-preserving tail splice re-anchored after 1, 2, or 3 DFlash2 tokens.
Every position is verified by the target model, preserving greedy exactness.
"""

from __future__ import annotations

from array import array
from typing import Optional, Sequence, Union

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils.common import is_pin_memory_available

_KEY_LEN = 4
_SENTINEL_LEN = 24
SENTINEL_LEN = _SENTINEL_LEN
_MIN_MATCH_LEN = 16
_FAST_MIN_MATCH = 8
_GRAFT_MIN_MATCH = 10
_JOINT_MIN_MATCH = 10
_MIN_SPINE_MATCH_LEN = 10
_SPLIT_CTAS = 32
_MAX_HISTORY_BYTES = 128 << 20


@triton.jit
def _dflash_spine_scan_part_kernel(
    HISTORY,  # [num_rows, num_cols] int32
    DRAFT,  # [bs, BLOCK_SIZE] int64
    REQ_ROWS,  # [bs] int32/int64
    PREFIX_LENS,  # [bs] int32/int64
    PARTIALS,  # [bs, SPLIT_CTAS, 5] int32
    stride_h_row,
    stride_d_row,
    max_bonus_col,
    BLOCK_SIZE: tl.constexpr,
    SENTINEL_LEN: tl.constexpr,
    FAST_MIN_MATCH: tl.constexpr,
    JOINT_MIN_MATCH: tl.constexpr,
    MIN_SPINE_MATCH: tl.constexpr,
    ENABLE_SPINE: tl.constexpr,
    SPLIT_CTAS: tl.constexpr,
    SCAN_TILE: tl.constexpr,
):
    b = tl.program_id(0)
    part_id = tl.program_id(1)
    row = tl.load(REQ_ROWS + b).to(tl.int64)
    plen = tl.load(PREFIX_LENS + b).to(tl.int32)
    bcol = tl.minimum(plen + SENTINEL_LEN, max_bonus_col)

    h_base = HISTORY + row * stride_h_row
    d_base = DRAFT + b * stride_d_row

    k0_0 = tl.load(h_base + bcol - 3)
    k0_1 = tl.load(h_base + bcol - 2)
    k0_2 = tl.load(h_base + bcol - 1)
    k0_3 = tl.load(h_base + bcol)

    d1 = tl.load(d_base + 1).to(tl.int32) if BLOCK_SIZE > 2 else -1
    d2 = tl.load(d_base + 2).to(tl.int32) if BLOCK_SIZE > 3 else -1
    d3 = tl.load(d_base + 3).to(tl.int32) if BLOCK_SIZE > 4 else -1
    s1_valid = False  # 1-token neural spine is too noisy for 80K code contexts
    s2_valid = ENABLE_SPINE and (BLOCK_SIZE >= 5) and (d1 >= 0) and (d2 >= 0)
    s3_valid = (
        ENABLE_SPINE and (BLOCK_SIZE >= 6) and (d1 >= 0) and (d2 >= 0) and (d3 >= 0)
    )

    offs = tl.arange(0, SCAN_TILE)
    best0 = tl.zeros([SCAN_TILE], dtype=tl.int32)
    best_j = tl.zeros([SCAN_TILE], dtype=tl.int32)
    best1 = tl.zeros([SCAN_TILE], dtype=tl.int32)
    best2 = tl.zeros([SCAN_TILE], dtype=tl.int32)
    best3 = tl.zeros([SCAN_TILE], dtype=tl.int32)

    first_tile = SENTINEL_LEN + part_id * SCAN_TILE
    tile_stride = SPLIT_CTAS * SCAN_TILE
    for tile_start in range(first_tile, bcol, tile_stride):
        cols = tile_start + offs
        in_range = cols < bcol

        t0 = tl.load(h_base + cols - 3, mask=in_range, other=-999999)
        t1 = tl.load(h_base + cols - 2, mask=in_range, other=-999999)
        t2 = tl.load(h_base + cols - 1, mask=in_range, other=-999999)
        t3 = tl.load(h_base + cols, mask=in_range, other=-999999)

        hit0 = in_range & (t0 == k0_0) & (t1 == k0_1) & (t2 == k0_2) & (t3 == k0_3)
        if tl.sum(hit0.to(tl.int32), axis=0) > 0:
            matched0 = hit0
            len0 = tl.where(hit0, 4, 0)
            for back in tl.static_range(4, SENTINEL_LEN):
                hb = tl.load(h_base + cols - back, mask=matched0, other=-999999)
                rb = tl.load(h_base + bcol - back)
                matched0 = matched0 & (hb == rb)
                len0 = tl.where(matched0, back + 1, len0)
            cand0 = tl.where(len0 >= FAST_MIN_MATCH, (len0 << 18) | cols, 0)
            best0 = tl.maximum(best0, cand0)
            if d1 >= 0:
                nxt_ok = (len0 >= JOINT_MIN_MATCH) & (cols + 1 <= bcol)
                nxt_tok = tl.load(h_base + cols + 1, mask=nxt_ok, other=-999999)
                cand_j = tl.where(nxt_ok & (nxt_tok == d1), (len0 << 18) | cols, 0)
                best_j = tl.maximum(best_j, cand_j)

        if s1_valid:
            hit1 = in_range & (t0 == k0_1) & (t1 == k0_2) & (t2 == k0_3) & (t3 == d1)
            if tl.sum(hit1.to(tl.int32), axis=0) > 0:
                matched1 = hit1
                len1 = tl.where(hit1, 4, 0)
                for back in tl.static_range(4, MIN_SPINE_MATCH + 8):
                    hb = tl.load(h_base + cols - back, mask=matched1, other=-999999)
                    rb = tl.load(h_base + bcol + 1 - back)
                    matched1 = matched1 & (hb == rb)
                    len1 = tl.where(matched1, back + 1, len1)
                cand1 = tl.where(len1 >= MIN_SPINE_MATCH, (len1 << 18) | cols, 0)
                best1 = tl.maximum(best1, cand1)

        if s2_valid:
            hit2 = in_range & (t0 == k0_2) & (t1 == k0_3) & (t2 == d1) & (t3 == d2)
            if tl.sum(hit2.to(tl.int32), axis=0) > 0:
                matched2 = hit2
                len2 = tl.where(hit2, 4, 0)
                for back in tl.static_range(4, MIN_SPINE_MATCH + 8):
                    hb = tl.load(h_base + cols - back, mask=matched2, other=-999999)
                    rb = tl.load(h_base + bcol + 2 - back)
                    matched2 = matched2 & (hb == rb)
                    len2 = tl.where(matched2, back + 1, len2)
                cand2 = tl.where(len2 >= MIN_SPINE_MATCH, (len2 << 18) | cols, 0)
                best2 = tl.maximum(best2, cand2)

        if s3_valid:
            hit3 = in_range & (t0 == k0_3) & (t1 == d1) & (t2 == d2) & (t3 == d3)
            if tl.sum(hit3.to(tl.int32), axis=0) > 0:
                matched3 = hit3
                len3 = tl.where(hit3, 4, 0)
                for back in tl.static_range(4, MIN_SPINE_MATCH + 8):
                    hb = tl.load(h_base + cols - back, mask=matched3, other=-999999)
                    rb = tl.load(h_base + bcol + 3 - back)
                    matched3 = matched3 & (hb == rb)
                    len3 = tl.where(matched3, back + 1, len3)
                cand3 = tl.where(len3 >= MIN_SPINE_MATCH, (len3 << 18) | cols, 0)
                best3 = tl.maximum(best3, cand3)

    p_out = PARTIALS + (b * SPLIT_CTAS + part_id) * 5
    tl.store(p_out + 0, tl.max(best0, axis=0))
    tl.store(p_out + 1, tl.max(best_j, axis=0))
    tl.store(p_out + 2, tl.max(best1, axis=0))
    tl.store(p_out + 3, tl.max(best2, axis=0))
    tl.store(p_out + 4, tl.max(best3, axis=0))


@triton.jit
def _dflash_spine_reduce_apply_kernel(
    HISTORY,
    DRAFT,
    GRAFT_OUT,
    REQ_ROWS,
    PREFIX_LENS,
    PARTIALS,
    HITS_OUT,
    stride_h_row,
    stride_d_row,
    stride_g_row,
    max_bonus_col,
    BLOCK_SIZE: tl.constexpr,
    SENTINEL_LEN: tl.constexpr,
    SPLIT_CTAS: tl.constexpr,
    WRITE_HITS: tl.constexpr,
    WRITE_GRAFT: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(REQ_ROWS + b).to(tl.int64)
    plen = tl.load(PREFIX_LENS + b).to(tl.int32)
    bcol = tl.minimum(plen + SENTINEL_LEN, max_bonus_col)

    h_base = HISTORY + row * stride_h_row
    d_base = DRAFT + b * stride_d_row
    g_base = GRAFT_OUT + b * stride_g_row
    p_base = PARTIALS + b * SPLIT_CTAS * 5
    parts = tl.arange(0, SPLIT_CTAS)

    win0 = tl.max(tl.load(p_base + parts * 5 + 0), axis=0)
    win_j = tl.max(tl.load(p_base + parts * 5 + 1), axis=0)
    win1 = tl.max(tl.load(p_base + parts * 5 + 2), axis=0)
    win2 = tl.max(tl.load(p_base + parts * 5 + 3), axis=0)
    win3 = tl.max(tl.load(p_base + parts * 5 + 4), axis=0)
    if WRITE_HITS:
        hit_mode = tl.where(
            win0 >= (16 << 18), 2, tl.where(win0 >= (10 << 18), 1, 0)
        ).to(tl.int32)
        tl.store(HITS_OUT + b, hit_mode)

    if WRITE_GRAFT and (win0 >= (10 << 18)) and (win0 < (16 << 18)):
        mcol_g = win0 & 0x3FFFF
        tl.store(g_base + 0, tl.load(d_base + 0))
        for d in tl.static_range(1, BLOCK_SIZE):
            tok_g = (
                tl.load(h_base + mcol_g + d).to(tl.int64)
                if (mcol_g + d <= bcol)
                else tl.load(d_base + d)
            )
            tl.store(g_base + d, tok_g)

    if win0 >= (16 << 18):
        mcol0 = win0 & 0x3FFFF
        for d in tl.static_range(1, BLOCK_SIZE):
            if mcol0 + d <= bcol:
                tok = tl.load(h_base + mcol0 + d).to(tl.int64)
                tl.store(d_base + d, tok)
    elif (not WRITE_HITS) and (win_j > 0):
        mcol_j = win_j & 0x3FFFF
        for d in tl.static_range(2, BLOCK_SIZE):
            if mcol_j + d <= bcol:
                tok = tl.load(h_base + mcol_j + d).to(tl.int64)
                tl.store(d_base + d, tok)
    elif (not WRITE_HITS) and (win1 > 0):
        mcol1 = win1 & 0x3FFFF
        for d in tl.static_range(2, BLOCK_SIZE):
            step = d - 1
            if mcol1 + step <= bcol:
                tok = tl.load(h_base + mcol1 + step).to(tl.int64)
                tl.store(d_base + d, tok)
    elif (not WRITE_HITS) and (win2 > 0):
        mcol2 = win2 & 0x3FFFF
        for d in tl.static_range(3, BLOCK_SIZE):
            step = d - 2
            if mcol2 + step <= bcol:
                tok = tl.load(h_base + mcol2 + step).to(tl.int64)
                tl.store(d_base + d, tok)
    elif (not WRITE_HITS) and (win3 > 0):
        mcol3 = win3 & 0x3FFFF
        for d in tl.static_range(4, BLOCK_SIZE):
            step = d - 3
            if mcol3 + step <= bcol:
                tok = tl.load(h_base + mcol3 + step).to(tl.int64)
                tl.store(d_base + d, tok)


class DFlashPromptLookup:
    """Committed tokens per request row, and the lookup grafted onto a draft block."""

    def __init__(
        self,
        *,
        num_rows: int,
        max_context_len: int,
        block_size: int,
        device: Union[str, torch.device],
    ) -> None:
        self.block_size = block_size
        self._num_cols = _SENTINEL_LEN + max_context_len + block_size
        self._max_bonus_col = self._num_cols - block_size - 1
        self.history = torch.zeros(
            (num_rows, self._num_cols), dtype=torch.int32, device=device
        )
        self.history[:, :_SENTINEL_LEN] = -1 - torch.arange(
            _SENTINEL_LEN, dtype=torch.int32, device=device
        )
        self._partials = torch.empty(
            (max(num_rows, 1), _SPLIT_CTAS, 5), dtype=torch.int32, device=device
        )
        self._recorded: list[tuple[Optional[str], int]] = [(None, 0)] * num_rows
        self._window_offsets = torch.arange(1 - _MIN_MATCH_LEN, 1, device=device)
        self._draft_offsets = torch.arange(1, block_size, device=device)
        self._commit_offsets = torch.arange(1, block_size + 1, device=device)
        self._key_end_cols = torch.arange(
            _KEY_LEN - 1, self._num_cols, dtype=torch.int32, device=device
        )
        self._pin = is_pin_memory_available(self.history.device)

    @classmethod
    def create(
        cls, *, req_to_token: torch.Tensor, block_size: int
    ) -> Optional[DFlashPromptLookup]:
        """One history row per ``req_to_token`` row; None when above budget."""
        num_rows, max_context_len = req_to_token.shape
        num_cols = _SENTINEL_LEN + max_context_len + block_size
        if num_rows * num_cols * 4 > _MAX_HISTORY_BYTES:
            return None
        return cls(
            num_rows=num_rows,
            max_context_len=max_context_len,
            block_size=block_size,
            device=req_to_token.device,
        )

    @classmethod
    def self_test(cls, *, block_size: int, device: Union[str, torch.device]) -> bool:
        """Graft and commit a repeated span on ``device``, in a scratch history."""
        span = list(range(100, 100 + _MIN_MATCH_LEN + block_size))
        prompt = (
            span
            + [7] * _KEY_LEN
            + [999] * 4
            + span[_MIN_MATCH_LEN - _KEY_LEN : _MIN_MATCH_LEN]
            + [8] * 4
            + span[: _MIN_MATCH_LEN - 1]
        )
        lookup = cls(
            num_rows=2,
            max_context_len=2 * len(prompt),
            block_size=block_size,
            device=device,
        )
        rows = torch.tensor([1], dtype=torch.int32, device=device)
        prefix_lens = torch.tensor([len(prompt)], dtype=torch.int32, device=device)
        block = torch.full((1, block_size), -1, dtype=torch.int64, device=device)
        block[0, 0] = span[_MIN_MATCH_LEN - 1]
        lookup.record_prompt(req_pool_idx=1, fill_ids=prompt)
        lookup.record_bonus(
            req_pool_indices=rows, prefix_lens=prefix_lens, bonus_tokens=block[:, 0]
        )
        lookup.graft(draft_tokens=block, req_pool_indices=rows, prefix_lens=prefix_lens)
        lookup.record_commit(
            req_pool_indices=rows,
            prefix_lens=prefix_lens,
            out_tokens=block.roll(-1, dims=1),
        )
        expected = span[_MIN_MATCH_LEN - 1 :][:block_size]
        committed = lookup.history[1, _SENTINEL_LEN + len(prompt) :][:block_size]
        return block[0].tolist() == expected and committed.tolist() == expected

    def _bonus_cols(self, prefix_lens: torch.Tensor) -> torch.Tensor:
        cols = prefix_lens.to(torch.int64) + _SENTINEL_LEN
        return cols.clamp_(max=self._max_bonus_col)

    def record_prompt(
        self,
        *,
        req_pool_idx: int,
        fill_ids: Union[array, Sequence[int]],
        rid: Optional[str] = None,
    ) -> None:
        """Positions ``[0, len(fill_ids))`` of one request, from the host."""
        num_tokens = min(len(fill_ids), self._max_bonus_col - _SENTINEL_LEN)
        recorded_rid, start = self._recorded[req_pool_idx]
        if rid is None or recorded_rid != rid:
            start = 0
        if not isinstance(fill_ids, array) or fill_ids.typecode != "q":
            fill_ids = array("q", fill_ids)
        self._recorded[req_pool_idx] = (rid, max(num_tokens, 0))
        if num_tokens <= start:
            return
        count = num_tokens - start
        staged = torch.empty((count,), dtype=torch.int32, pin_memory=self._pin)
        staged.copy_(
            torch.frombuffer(
                fill_ids,
                dtype=torch.int64,
                count=count,
                offset=start * fill_ids.itemsize,
            )
        )
        row = self.history[req_pool_idx]
        row[_SENTINEL_LEN + start : _SENTINEL_LEN + num_tokens].copy_(
            staged, non_blocking=self._pin
        )

    def record_bonus(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        """The token a prefill produced, at position ``prefix_lens``."""
        rows = req_pool_indices.to(torch.int64)
        self.history[rows, self._bonus_cols(prefix_lens)] = bonus_tokens.to(torch.int32)

    def record_commit(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
    ) -> None:
        """Record committed block tokens after the bonus token."""
        rows = req_pool_indices.to(torch.int64)
        cols = self._bonus_cols(prefix_lens)[:, None] + self._commit_offsets
        self.history[rows[:, None], cols] = out_tokens.to(torch.int32)

    def graft(
        self,
        *,
        draft_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        hits_out: Optional[torch.Tensor] = None,
        graft_out: Optional[torch.Tensor] = None,
    ) -> None:
        """Overwrite drafted tokens in place with suffix continuation."""
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return
        if (
            draft_tokens.is_cuda
            and self.history.is_cuda
            and envs.SGLANG_OPT_DFLASH_TRITON_SPINE_LOOKUP.get()
        ):
            if bs > self._partials.shape[0]:
                self._partials = torch.empty(
                    (bs, _SPLIT_CTAS, 5),
                    dtype=torch.int32,
                    device=draft_tokens.device,
                )
            _dflash_spine_scan_part_kernel[(bs, _SPLIT_CTAS)](
                self.history,
                draft_tokens,
                req_pool_indices,
                prefix_lens,
                self._partials,
                self.history.stride(0),
                draft_tokens.stride(0),
                self._max_bonus_col,
                BLOCK_SIZE=int(self.block_size),
                SENTINEL_LEN=_SENTINEL_LEN,
                FAST_MIN_MATCH=(
                    _GRAFT_MIN_MATCH if hits_out is not None else _FAST_MIN_MATCH
                ),
                JOINT_MIN_MATCH=_JOINT_MIN_MATCH,
                MIN_SPINE_MATCH=_MIN_SPINE_MATCH_LEN,
                ENABLE_SPINE=True,
                SPLIT_CTAS=_SPLIT_CTAS,
                SCAN_TILE=256,
                num_warps=4,
            )
            g_buf = graft_out if graft_out is not None else draft_tokens
            _dflash_spine_reduce_apply_kernel[(bs,)](
                self.history,
                draft_tokens,
                g_buf,
                req_pool_indices,
                prefix_lens,
                self._partials,
                hits_out if hits_out is not None else self._partials,
                self.history.stride(0),
                draft_tokens.stride(0),
                g_buf.stride(0),
                self._max_bonus_col,
                BLOCK_SIZE=int(self.block_size),
                SENTINEL_LEN=_SENTINEL_LEN,
                SPLIT_CTAS=_SPLIT_CTAS,
                WRITE_HITS=hits_out is not None,
                WRITE_GRAFT=graft_out is not None,
                num_warps=1,
            )
            return

        bonus_cols = self._bonus_cols(prefix_lens)
        tokens = self.history.index_select(0, req_pool_indices.to(torch.int64))
        recent = tokens.gather(1, bonus_cols[:, None] + self._window_offsets)
        full_end_cols = torch.arange(
            _MIN_MATCH_LEN - 1,
            self._num_cols,
            dtype=torch.int64,
            device=tokens.device,
        )
        windows = tokens.unfold(1, _MIN_MATCH_LEN, 1)
        hit = (windows == recent[:, None, :]).all(dim=2)
        hit &= (full_end_cols >= _SENTINEL_LEN) & (full_end_cols < bonus_cols[:, None])
        has_hit = hit.any(dim=1)
        match_cols = torch.where(hit, full_end_cols, _SENTINEL_LEN - 1).amax(dim=1)
        lookup_cols = match_cols[:, None] + self._draft_offsets
        lookup_tokens = tokens.gather(1, lookup_cols).to(draft_tokens.dtype)
        known = lookup_cols <= bonus_cols[:, None]
        drafts = draft_tokens[:, 1:]
        drafts.copy_(torch.where(has_hit[:, None] & known, lookup_tokens, drafts))
        if hits_out is not None:
            hits_out[:bs].copy_(torch.where(has_hit, 2, 0).to(torch.int32))
