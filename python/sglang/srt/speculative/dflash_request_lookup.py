"""Request-local suffix drafts for DFLASH.

Each verify step checks the same 8-token chain per request. The DFLASH drafter
attends to a sliding window of its own context and picks from a short candidate
list, so text that a request copies from far back in its own context (a file it
read, a path, an earlier tool call) is often out of its reach. This module keeps
every request's token history on the GPU, finds the longest earlier occurrence of
its current suffix, and offers the tokens that followed it as an alternative
chain. A request takes that chain instead of the drafter's when the measured
acceptance for its match class (match length, and whether the source lies beyond
the drafter's window) is higher. Verification is unchanged, so outputs are too.

Sources are the request's own prompt and output only. The choice uses acceptance
counts aggregated over requests (by match class, never token content), kept as
integers so every TP rank makes the same choice. Both chains are scored after each
verify: the one verified exactly, the other by its agreement with the committed
tokens (a lower bound when it agrees with all of them).

The match scan follows the request-local suffix scan of vLLM's GPU suffix
speculator (vllm/v1/worker/gpu/spec_decode/suffix/speculator.py, Apache-2.0).

Disable with SGLANG_DFLASH_REQUEST_LOOKUP=0.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils import (
    async_h2d,
    get_bool_env_var,
    is_cuda,
    is_hip,
    is_pin_memory_available,
)

logger = logging.getLogger(__name__)

_MAX_DEPTH = 32  # longest suffix compared, in tokens
_MIN_MATCH = 4  # shorter matches lose to the drafter (SuffixDecoding, SGLang #37237)
_SCAN_BLOCK = 1024
# Match classes: length 4-7, 8-15, 16+; source inside or beyond the drafter's window.
_NUM_CLASSES = 6
# Prior mean accepted drafts (lookup, drafter) per class, worth _PRIOR_WEIGHT steps.
# Inside its window the drafter can copy too; beyond it only the lookup can.
_PRIOR = (
    (1.5, 4.0),
    (3.0, 4.5),
    (5.0, 5.0),
    (2.0, 3.0),
    (3.5, 3.0),
    (5.5, 3.0),
)
_PRIOR_WEIGHT = 4.0
_DECAY_STEPS = 1 << 16  # halve the counts this often; keeps them current and in int32
_LOG_STEPS = 4096
_MAX_HISTORY_BYTES = 256 << 20


@triton.jit
def _lookup_scan_kernel(
    hist_ptr,
    hist_stride,
    width,
    rows_ptr,
    prefix_lens_ptr,
    scratch_ptr,
    scratch_stride,
    MAX_DEPTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Grid (bs, blocks). Per block: the longest suffix match ending before each
    # position, packed as length << 32 | position so a max picks the longest and,
    # among those, the latest.
    b = tl.program_id(0)
    blk = tl.program_id(1)
    row = tl.load(rows_ptr + b).to(tl.int64)
    # The history holds the committed tokens and the anchor: positions [0, n).
    n = tl.minimum(tl.load(prefix_lens_ptr + b).to(tl.int64) + 1, width)
    base = hist_ptr + row * hist_stride
    pos = blk.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # A candidate continues at pos, so its match ends at pos - 1; pos == n would
    # be the history matching itself.
    live = (pos >= 1) & (pos < n)
    length = tl.zeros([BLOCK], dtype=tl.int64)
    for t in range(MAX_DEPTH):
        q = pos - 1 - t
        r = n - 1 - t
        ok = live & (q >= 0) & (r >= 0)
        a = tl.load(base + q, mask=ok, other=-1)
        p = tl.load(base + tl.maximum(r, 0))
        live = ok & (a == p)
        length += live.to(tl.int64)
    packed = tl.where(length > 0, (length << 32) + pos, 0)
    tl.store(scratch_ptr + b * scratch_stride + blk, tl.max(packed, axis=0))


@triton.jit
def _lookup_select_kernel(
    hist_ptr,
    hist_stride,
    width,
    rows_ptr,
    prefix_lens_ptr,
    scratch_ptr,
    scratch_stride,
    num_blocks,
    draft_ptr,
    draft_stride,
    last_ptr,
    last_stride,
    stats_ptr,
    prior_ptr,
    prior_weight,
    min_match,
    far,
    enable,
    K: tl.constexpr,
    KP: tl.constexpr,
    NBP: tl.constexpr,
):
    # Grid (bs,). Builds the lookup chain, picks a chain, and records the one not
    # verified for scoring after the verify.
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    n = tl.minimum(tl.load(prefix_lens_ptr + b).to(tl.int64) + 1, width)
    offs = tl.arange(0, NBP)
    packed = tl.load(
        scratch_ptr + b * scratch_stride + offs, mask=offs < num_blocks, other=0
    )
    best = tl.max(packed, axis=0)
    length = best >> 32
    end = best - (length << 32)
    found = length > 0
    dist = tl.where(found, n - end, 1)
    k = tl.arange(0, KP)
    kmask = k < K
    # Past the end of the history the chain repeats the matched period, which
    # covers runs like "abcabc".
    src = end + (k % dist)
    g = tl.load(
        hist_ptr + row * hist_stride + src, mask=kmask & found & (src < n), other=0
    ).to(tl.int64)
    usable = length >= min_match
    cls = (length >= 8).to(tl.int32) + (length >= 16).to(tl.int32)
    cls += 3 * (dist > far).to(tl.int32)
    sum_lookup = tl.load(stats_ptr + cls * 4 + 0).to(tl.float32)
    sum_draft = tl.load(stats_ptr + cls * 4 + 1).to(tl.float32)
    count = tl.load(stats_ptr + cls * 4 + 2).to(tl.float32)
    mean_lookup = (tl.load(prior_ptr + cls * 2 + 0) * prior_weight + sum_lookup) / (
        prior_weight + count
    )
    mean_draft = (tl.load(prior_ptr + cls * 2 + 1) * prior_weight + sum_draft) / (
        prior_weight + count
    )
    use = usable & (mean_lookup > mean_draft) & (enable != 0)
    d = tl.load(draft_ptr + b * draft_stride + 1 + k, mask=kmask, other=0)
    tl.store(last_ptr + b * last_stride + k, tl.where(use, d, g), mask=kmask)
    tl.store(last_ptr + b * last_stride + K, tl.where(usable, cls, -1).to(tl.int64))
    tl.store(last_ptr + b * last_stride + K + 1, use.to(tl.int64))
    tl.store(draft_ptr + b * draft_stride + 1 + k, g, mask=kmask & use)


@triton.jit
def _lookup_commit_kernel(
    hist_ptr,
    hist_stride,
    width,
    rows_ptr,
    prefix_lens_ptr,
    out_ptr,
    out_stride,
    commit_ptr,
    last_ptr,
    last_stride,
    stats_ptr,
    score,
    K: tl.constexpr,
    KP1: tl.constexpr,
):
    # Grid (bs,). Appends the committed tokens (accepted drafts, then the new
    # anchor) and scores both chains of this step.
    b = tl.program_id(0)
    row = tl.load(rows_ptr + b).to(tl.int64)
    p = tl.load(prefix_lens_ptr + b).to(tl.int64)
    c = tl.load(commit_ptr + b).to(tl.int64)
    j = tl.arange(0, KP1)
    jm = j < c
    tok = tl.load(out_ptr + b * out_stride + j, mask=jm, other=-1).to(tl.int64)
    dst = p + 1 + j
    tl.store(
        hist_ptr + row * hist_stride + dst,
        tok.to(tl.int32),
        mask=jm & (dst >= 0) & (dst < width),
    )
    cls = tl.load(last_ptr + b * last_stride + K)
    valid = (cls >= 0) & (score != 0)
    use = tl.load(last_ptr + b * last_stride + K + 1)
    other = tl.load(last_ptr + b * last_stride + j, mask=j < K, other=-2)
    agree = (other == tok) & jm & (j < K)
    a_other = tl.min(tl.where(agree, KP1, j), axis=0).to(tl.int64)
    a_used = c - 1
    a_lookup = tl.where(use != 0, a_used, a_other)
    a_draft = tl.where(use != 0, a_other, a_used)
    slot = stats_ptr + tl.maximum(cls, 0) * 4
    tl.atomic_add(slot + 0, a_lookup.to(tl.int32), mask=valid)
    tl.atomic_add(slot + 1, a_draft.to(tl.int32), mask=valid)
    tl.atomic_add(slot + 2, 1, mask=valid)
    tl.atomic_add(slot + 3, use.to(tl.int32), mask=valid)


def _next_pow2(x: int) -> int:
    return 1 << max(0, int(x) - 1).bit_length()


class DFlashRequestLookup:
    """Per-request token history on the GPU and the suffix-chain choice."""

    def __init__(
        self,
        *,
        device: torch.device,
        rows: int,
        width: int,
        block_size: int,
        far: Optional[int],
        log: bool,
    ):
        self.device = device
        self.k = int(block_size) - 1
        self.width = int(width)
        self.far = int(far) if far else (1 << 40)
        self.num_blocks = triton.cdiv(self.width, _SCAN_BLOCK)
        self.hist = torch.zeros((int(rows), self.width), dtype=torch.int32, device=device)
        self.stats = torch.zeros((_NUM_CLASSES, 4), dtype=torch.int32, device=device)
        self.prior = torch.tensor(_PRIOR, dtype=torch.float32, device=device)
        self._scratch: Optional[torch.Tensor] = None
        self._last: Optional[torch.Tensor] = None
        self._cap = 0
        self._selected = False
        # Host view of each history row: row -> (rid, tokens written from the host).
        self._owner: Dict[int, Tuple[str, int]] = {}
        self._steps = 0
        self._log = log
        self._pending_log: Optional[Tuple[torch.Tensor, torch.cuda.Event]] = None

    @classmethod
    def maybe_create(cls, worker) -> Tuple[Optional["DFlashRequestLookup"], str]:
        if not get_bool_env_var("SGLANG_DFLASH_REQUEST_LOOKUP", "true"):
            return None, "off (SGLANG_DFLASH_REQUEST_LOOKUP=0)"
        if not (is_cuda() or is_hip()):
            return None, "off (needs CUDA or ROCm)"
        try:
            req_to_token = worker.target_worker.model_runner.req_to_token_pool.req_to_token
            width = req_to_token.shape[1] + 2 * int(worker.block_size)
            history_bytes = req_to_token.shape[0] * width * 4
            if history_bytes > _MAX_HISTORY_BYTES:
                return None, f"off (history would take {history_bytes >> 20} MiB)"
            far = None
            window = getattr(worker.draft_model, "get_attention_sliding_window_size", None)
            if callable(window):
                far = window()
            lookup = cls(
                device=worker.device,
                rows=req_to_token.shape[0],
                width=width,
                block_size=int(worker.block_size),
                far=far,
                log=worker._target_tp_rank == 0,
            )
            problem = lookup.self_test()
        except Exception as exc:  # noqa: BLE001 - the drafter alone still works
            return None, f"off ({type(exc).__name__}: {exc})"
        if problem:
            return None, f"off (self-test: {problem})"
        return lookup, (
            f"on: {lookup.hist.shape[0]} rows x {lookup.width} tokens, "
            f"drafter window {far}"
        )

    def _ensure(self, bs: int) -> None:
        if bs <= self._cap:
            return
        self._cap = max(int(bs), 2 * self._cap)
        self._scratch = torch.zeros(
            (self._cap, self.num_blocks), dtype=torch.int64, device=self.device
        )
        self._last = torch.zeros(
            (self._cap, self.k + 2), dtype=torch.int64, device=self.device
        )

    def reset(self) -> None:
        self._owner.clear()

    def on_prefill(self, batch, next_token_ids: torch.Tensor) -> None:
        """Copies each extended request's tokens from the host and writes its anchor."""
        reqs = batch.reqs
        if (
            not reqs
            or batch.prefix_lens is None
            or batch.extend_lens is None
            or len(batch.prefix_lens) != len(reqs)
            or len(batch.extend_lens) != len(reqs)
            or next_token_ids.numel() != len(reqs)
        ):
            for req in reqs or ():
                self._owner.pop(getattr(req.kv, "req_pool_idx", None), None)
            return
        segments: List[Tuple[int, int, int]] = []
        host: List = []
        anchor_rows: List[int] = []
        anchor_pos: List[int] = []
        anchor_idx: List[int] = []
        total = 0
        for i, req in enumerate(reqs):
            row = req.kv.req_pool_idx
            if row is None:
                continue
            end = int(batch.prefix_lens[i]) + int(batch.extend_lens[i])
            if end + 1 > self.width:
                self._owner.pop(row, None)
                continue
            owner = self._owner.get(row)
            start = owner[1] if owner is not None and owner[0] == req.rid else 0
            start = min(start, end)
            if end > start:
                ids = req.get_fill_ids()[start:end]
                if len(ids) != end - start:
                    self._owner.pop(row, None)
                    continue
                segments.append((row, start, end - start))
                host.append(ids)
                total += end - start
            self._owner[row] = (req.rid, end)
            anchor_rows.append(row)
            anchor_pos.append(end)
            anchor_idx.append(i)
        if total:
            pin = is_pin_memory_available(self.device)
            staged = torch.empty((total,), dtype=torch.int64, pin_memory=pin)
            offset = 0
            for ids in host:
                staged[offset : offset + len(ids)].copy_(
                    torch.frombuffer(ids, dtype=torch.int64)
                )
                offset += len(ids)
            tokens = staged.to(self.device, non_blocking=pin)
            offset = 0
            for row, start, count in segments:
                self.hist[row, start : start + count].copy_(
                    tokens[offset : offset + count]
                )
                offset += count
        if anchor_rows:
            # Pinned staging keeps these copies off the host's critical path.
            rows = async_h2d(anchor_rows, dtype=torch.int64, device=self.device)
            pos = async_h2d(anchor_pos, dtype=torch.int64, device=self.device)
            idx = async_h2d(anchor_idx, dtype=torch.int64, device=self.device)
            self.hist[rows, pos] = next_token_ids.view(-1)[idx].to(torch.int32)

    def scan(self, rows: torch.Tensor, prefix_lens: torch.Tensor, bs: int) -> None:
        """Finds each request's longest earlier match of its current suffix."""
        self._selected = False
        if bs <= 0:
            return
        self._ensure(bs)
        _lookup_scan_kernel[(bs, self.num_blocks)](
            self.hist,
            self.hist.stride(0),
            self.width,
            rows,
            prefix_lens,
            self._scratch,
            self._scratch.stride(0),
            MAX_DEPTH=_MAX_DEPTH,
            BLOCK=_SCAN_BLOCK,
            num_warps=8,
        )

    def select(
        self,
        rows: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        bs: int,
        enable: bool,
    ) -> None:
        """Overwrites draft_tokens[:, 1:] in the rows whose lookup chain wins."""
        if bs <= 0 or self._scratch is None:
            return
        _lookup_select_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            self.width,
            rows,
            prefix_lens,
            self._scratch,
            self._scratch.stride(0),
            self.num_blocks,
            draft_tokens,
            draft_tokens.stride(0),
            self._last,
            self._last.stride(0),
            self.stats,
            self.prior,
            _PRIOR_WEIGHT,
            _MIN_MATCH,
            self.far,
            int(bool(enable)),
            K=self.k,
            KP=_next_pow2(self.k),
            NBP=_next_pow2(self.num_blocks),
        )
        self._selected = True

    def commit(
        self,
        rows: torch.Tensor,
        prefix_lens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        bs: int,
    ) -> None:
        """Appends the committed tokens and scores this step's two chains."""
        if bs <= 0 or self._last is None:
            return
        _lookup_commit_kernel[(bs,)](
            self.hist,
            self.hist.stride(0),
            self.width,
            rows,
            prefix_lens,
            out_tokens,
            out_tokens.stride(0),
            commit_lens,
            self._last,
            self._last.stride(0),
            self.stats,
            int(self._selected),
            K=self.k,
            KP1=_next_pow2(self.k + 1),
        )
        self._selected = False
        self._steps += 1
        if self._steps % _DECAY_STEPS == 0:
            torch.div(self.stats, 2, rounding_mode="floor", out=self.stats)
        if self._log and self._steps % _LOG_STEPS == 0:
            self._log_stats()

    def _log_stats(self) -> None:
        # Report the previous snapshot once its copy has landed; never wait on it.
        if self._pending_log is not None and self._pending_log[1].query():
            stats = self._pending_log[0].tolist()
            parts = []
            for c, (s_lookup, s_draft, count, used) in enumerate(stats):
                if count:
                    parts.append(
                        f"{'far' if c >= 3 else 'near'}{(4, 8, 16)[c % 3]}+ n={count} "
                        f"lookup={s_lookup / count:.2f} draft={s_draft / count:.2f} "
                        f"used={used / count:.2f}"
                    )
            logger.info(
                "DFLASH request lookup after %d steps, accepted drafts by match class: %s",
                self._steps,
                "; ".join(parts) or "no matches",
            )
        host = torch.empty(
            self.stats.shape,
            dtype=self.stats.dtype,
            pin_memory=is_pin_memory_available(self.device),
        )
        host.copy_(self.stats, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._pending_log = (host, event)

    def self_test(self) -> Optional[str]:
        """Checks the kernels against a host reference on a synthetic history."""
        gen = torch.Generator().manual_seed(1234)
        k = self.k
        rows, lens = [1, 3], [700, 300]
        hist = torch.randint(0, 50, (4, self.width), generator=gen)
        hist = hist.to(torch.int32)
        # Plant long copies so both rows have a usable match, one with a period
        # shorter than the chain.
        hist[1, 650:701] = hist[1, 100:151].clone()
        hist[3, 280:301] = torch.tensor([7, 8, 9] * 7, dtype=torch.int32)
        saved = (self.hist, self.stats)
        try:
            self.hist = hist.to(self.device)
            self.stats = torch.zeros_like(saved[1])
            self.stats[:, 0] = 1000  # lookup wins every class
            rows_t = torch.tensor(rows, dtype=torch.int64, device=self.device)
            lens_t = torch.tensor(lens, dtype=torch.int64, device=self.device)
            draft = torch.full((2, k + 1), -5, dtype=torch.int64, device=self.device)
            self.scan(rows_t, lens_t, 2)
            self.select(rows_t, lens_t, draft, 2, enable=True)
            out = torch.zeros((2, k + 1), dtype=torch.int64, device=self.device)
            commit = torch.tensor([3, k + 1], dtype=torch.int32, device=self.device)
            for b in range(2):
                out[b, : int(commit[b])] = 900 + torch.arange(int(commit[b]))
            self.commit(rows_t, lens_t, out, commit, 2)
            got_draft = draft.cpu()
            got_hist = self.hist.cpu()
            got_stats = self.stats.cpu()
        finally:
            self.hist, self.stats = saved
            self._steps = 0
            self._owner.clear()
        for b, (row, plen) in enumerate(zip(rows, lens)):
            seq = hist[row, : plen + 1].tolist()
            n = len(seq)
            best = (0, 0)
            for pos in range(1, n):
                length = 0
                while (
                    length < _MAX_DEPTH
                    and pos - 1 - length >= 0
                    and seq[pos - 1 - length] == seq[n - 1 - length]
                ):
                    length += 1
                if length and (length, pos) > best:
                    best = (length, pos)
            length, end = best
            if length < _MIN_MATCH:
                return f"row {row}: planted match not found ({length})"
            want = [seq[end + (i % (n - end))] for i in range(k)]
            if got_draft[b, 1:].tolist() != want or int(got_draft[b, 0]) != -5:
                return f"row {row}: chain {got_draft[b].tolist()} != {want}"
            c = int(commit[b])
            if got_hist[row, plen + 1 : plen + 1 + c].tolist() != list(range(900, 900 + c)):
                return f"row {row}: committed tokens not appended"
        if int(got_stats[:, 2].sum()) != 2 or int(got_stats[:, 3].sum()) != 2:
            return f"scores not recorded: {got_stats.tolist()}"
        return None
