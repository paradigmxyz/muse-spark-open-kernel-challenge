"""Per-request prompt lookup for greedy DFlash verification."""

import logging

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None

logger = logging.getLogger(__name__)


def reference_match(history, length, max_match):
    """Return the best (match length, most recent end) using torch on CPU."""
    ends = torch.arange(length - 1, device=history.device)
    if ends.numel() == 0:
        return 0, -1
    alive = torch.ones_like(ends, dtype=torch.bool)
    matches = torch.zeros_like(ends)
    for s in range(min(max_match, length)):
        alive &= (ends >= s) & (
            history[(ends - s).clamp_min(0)] == history[length - 1 - s]
        )
        matches += alive
    key = ((matches << 32) | ends).max().item()
    return key >> 32, key & 0xFFFFFFFF


def reference_propose(
    hist, draft_tokens, prefix_lens, rows, min_match, max_match, valid=None
):
    """Replace whole proposal rows in place; column zero is always preserved.

    A row is only eligible when ``valid[row] >= prefix``: its history holds every
    committed token of the current request.
    """
    used = torch.zeros(len(rows), dtype=torch.int32, device=draft_tokens.device)
    for b in range(len(rows)):
        row, prefix = int(rows[b]), int(prefix_lens[b])
        hist[row, prefix] = draft_tokens[b, 0]
        if valid is not None and int(valid[row]) < prefix:
            continue
        m, end = reference_match(hist[row], prefix + 1, max_match)
        if m >= min_match:
            offsets = torch.arange(draft_tokens.shape[1] - 1, device=hist.device)
            draft_tokens[b, 1:] = hist[row, end + 1 + offsets % (prefix - end)]
            used[b] = 1
    return used


if triton is not None:

    @triton.jit(do_not_specialize=["chunks"])
    def _search_chunks(
        Hist,
        Prefix,
        Rows,
        Partial,
        chunks,
        STRIDE: tl.constexpr,
        MAX_MATCH: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        b, chunk = tl.program_id(0), tl.program_id(1)
        prefix = tl.load(Prefix + b)
        best = tl.full((), -1, tl.int64)
        if chunk * CHUNK < prefix:
            row = tl.load(Rows + b).to(tl.int64)
            ends = chunk * CHUNK + tl.arange(0, CHUNK)
            alive = ends < prefix
            matches = tl.full((CHUNK,), 0, tl.int32)
            for s in range(MAX_MATCH):
                # ends < prefix and ends >= s already imply prefix > s.
                valid = alive & (ends >= s)
                prior = tl.load(Hist + row * STRIDE + ends - s, valid, other=-1)
                # Clamped unmasked scalar load; masked-off lanes ignore it.
                suffix = tl.load(Hist + row * STRIDE + tl.maximum(prefix - s, 0))
                alive = valid & (prior == suffix)
                matches += alive.to(tl.int32)
            keys = (matches.to(tl.int64) << 32) | ends.to(tl.int64)
            best = tl.max(tl.where(ends < prefix, keys, -1), 0)
        tl.store(Partial + b * chunks + chunk, best)

    @triton.jit(do_not_specialize=["chunks"])
    def _select_continuation(
        Hist,
        Prefix,
        Rows,
        Valid,
        Partial,
        Draft,
        Used,
        chunks,
        STRIDE: tl.constexpr,
        REDUCE: tl.constexpr,
        MIN_MATCH: tl.constexpr,
        B: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs = tl.arange(0, REDUCE)
        key = tl.max(tl.load(Partial + b * chunks + offs, offs < chunks, other=-1), 0)
        prefix = tl.load(Prefix + b)
        row = tl.load(Rows + b).to(tl.int64)
        # Only rows whose history covers every committed token are eligible.
        known = tl.load(Valid + row)
        use = ((key >> 32) >= MIN_MATCH) & (known >= prefix)
        tl.store(Used + b, use.to(tl.int32))
        i = tl.arange(0, WIDTH)
        # Broadcast the decision to a vector mask (scalar & vector masks are avoided).
        zeros = tl.zeros((WIDTH,), tl.int64)
        use_vec = ((zeros + (key >> 32)) >= MIN_MATCH) & ((zeros + known) >= prefix)
        end = key & 0xFFFFFFFF
        period = tl.maximum(prefix - end, 1)
        continuation = tl.load(
            Hist + row * STRIDE + end + 1 + i % period, use_vec & (i < B - 1), other=0
        )
        # A row selects exactly one drafter; never splice two continuations.
        original = tl.load(Draft + b * B + i + 1, i < B - 1, other=0)
        tl.store(
            Draft + b * B + i + 1, tl.where(use_vec, continuation, original), i < B - 1
        )

    @triton.jit
    def _commit_history(
        Hist,
        Prefix,
        Rows,
        Valid,
        Draft,
        Out,
        Commit,
        STRIDE: tl.constexpr,
        B: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        """Write the verified bonus (position prefix) and committed outputs
        (prefix+1 .. prefix+count); extend the row's valid length only when its
        history was already contiguous up to prefix."""
        b = tl.program_id(0)
        row = tl.load(Rows + b).to(tl.int64)
        prefix, count = tl.load(Prefix + b), tl.load(Commit + b)
        tl.store(Hist + row * STRIDE + prefix, tl.load(Draft + b * B))
        j = tl.arange(0, WIDTH)
        valid = (j < B) & (j < count)
        tokens = tl.load(Out + b * B + j, valid, other=0)
        tl.store(Hist + row * STRIDE + prefix + 1 + j, tokens, valid)
        known = tl.load(Valid + row)
        tl.store(Valid + row, tl.where(known >= prefix, prefix + 1 + count, known))


def triton_propose(
    hist,
    draft_tokens,
    prefix_lens,
    rows,
    host_len_bound,
    min_match,
    max_match,
    chunk_size=2048,
    valid=None,
):
    """Run the two-stage search; host_len_bound includes the current bonus."""
    bs, block_size = draft_tokens.shape
    used = torch.empty(bs, dtype=torch.int32, device=hist.device)
    if bs == 0:
        return used
    if valid is None:
        valid = torch.full((hist.shape[0],), hist.shape[1], dtype=torch.int64, device=hist.device)
    hist[rows.long(), prefix_lens.long()] = draft_tokens[:, 0].to(hist.dtype)
    # Chunk counts are runtime arguments so growing contexts never recompile;
    # REDUCE is fixed by the history width.
    chunks = max(1, triton.cdiv(min(host_len_bound, hist.shape[1]), chunk_size))
    reduce = triton.next_power_of_2(triton.cdiv(hist.shape[1], chunk_size))
    partial = torch.empty((bs, chunks), dtype=torch.int64, device=hist.device)
    _search_chunks[(bs, chunks)](
        hist, prefix_lens, rows, partial, chunks, hist.shape[1], max_match, chunk_size
    )
    _select_continuation[(bs,)](
        hist,
        prefix_lens,
        rows,
        valid,
        partial,
        draft_tokens,
        used,
        chunks,
        hist.shape[1],
        reduce,
        min_match,
        block_size,
        triton.next_power_of_2(block_size),
    )
    return used


class DFlashNgramDrafter:
    """Own the GPU history and asynchronous cumulative acceptance statistics."""

    def __init__(
        self,
        *,
        context_len,
        block_size,
        min_match=4,
        max_match=8,
        device="cpu",
        num_rows=None,
        model_runner=None,
        tp_rank=0,
        tp_group=None,
        max_history_bytes=1 << 30,
        stats_interval=1000,
    ):
        self.width = context_len + 2 * block_size
        self.block_size = block_size
        self.min_match, self.max_match = min_match, max_match
        self.device = torch.device(device)
        self.num_rows, self.model_runner = num_rows, model_runner
        self.tp_rank, self.tp_group = tp_rank, tp_group
        self.max_history_bytes = max_history_bytes
        self.stats_interval = stats_interval
        self.hist = None
        # valid[row]: leading history positions known to hold the CURRENT request's
        # tokens. Set by on_extend, extended by on_commit, never trusted otherwise.
        self.valid = None
        self.enabled = True
        self.counters = None
        self._snapshot = None
        self._event = None
        self._steps = 0

    @classmethod
    def from_worker(cls, worker):
        from sglang.srt.layers.dp_attention import get_dp_tp_group
        from sglang.srt.runtime_context import get_parallel, get_spec

        spec = get_spec()
        runner = worker.target_worker.model_runner
        drafter = cls(
            context_len=runner.model_config.context_len,
            block_size=worker.block_size,
            min_match=spec.speculative_dflash_ngram_min_match,
            max_match=spec.speculative_dflash_ngram_max_match,
            device=worker.device,
            model_runner=runner,
            tp_rank=get_parallel().tp_rank,
            tp_group=get_dp_tp_group(),
        )
        drafter.prewarm()
        drafter.agree_enabled()
        return drafter

    def agree_enabled(self):
        """All TP ranks must enable lookup together: propose() issues a collective."""
        group = self.tp_group
        if group is None or getattr(group, "world_size", 1) <= 1:
            return
        flag = torch.tensor([int(self.enabled)], dtype=torch.int32)
        torch.distributed.all_reduce(
            flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        if not bool(flag.item()) and self.enabled:
            self._disable("disabled on another TP rank")

    def prewarm(self):
        """Compile the Triton kernels at worker init with the serving dtypes and
        widths, so the first decode step never JIT-compiles. Failure disables lookup."""
        if self.device.type != "cuda" or not self.enabled:
            return
        if triton is None:
            self._disable("Triton is unavailable")
            return
        try:
            b = self.block_size
            hist = torch.zeros((1, self.width), dtype=torch.int32, device=self.device)
            valid = torch.zeros((1,), dtype=torch.int64, device=self.device)
            draft = torch.zeros((1, b), dtype=torch.int64, device=self.device)
            idx = torch.zeros((1,), dtype=torch.int64, device=self.device)
            prefix = torch.full((1,), 2 * b, dtype=torch.int64, device=self.device)
            commit = torch.ones((1,), dtype=torch.int32, device=self.device)
            triton_propose(
                hist, draft, prefix, idx, 2 * b + 1, self.min_match, self.max_match,
                valid=valid,
            )
            self._launch_commit(hist, valid, prefix, idx, draft, draft, commit)
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # never fail server start-up for an optimization
            self._disable(f"kernel prewarm failed: {exc}")

    def _disable(self, reason):
        self.enabled = False
        if self.tp_rank == 0:
            logger.warning("DFLASH prompt lookup disabled: %s", reason)

    def _launch_commit(self, hist, valid, prefix, rows, draft, out, commit):
        _commit_history[(out.shape[0],)](
            hist, prefix, rows, valid, draft, out, commit, hist.shape[1],
            self.block_size, triton.next_power_of_2(self.block_size),
        )

    def host_len_bound(self, batch, draft_input):
        """Use CPU reservation bounds, including headroom for overlap's lag."""
        bounds = [1]
        if batch.seq_lens_cpu is not None and batch.seq_lens_cpu.numel():
            assert batch.seq_lens_cpu.device.type == "cpu"
            bounds.append(int(batch.seq_lens_cpu.max()) + self.block_size + 1)
        reserved = draft_input.nxt_kv_lens_cpu
        if reserved is not None and reserved.numel():
            assert reserved.device.type == "cpu"
            bounds.append(int(reserved.max()) + 1)
        if len(bounds) == 1:
            bounds.extend(req.kv.kv_allocated_len + 1 for req in batch.reqs)
        return min(max(bounds), self.width)

    def _ensure_history(self):
        if not self.enabled:
            return False
        if self.device.type == "cuda" and triton is None:
            self._disable("Triton is unavailable")
            return False
        if self.hist is None:
            # The target pool is allocated after worker construction.
            rows = self.num_rows
            if rows is None:
                rows = self.model_runner.req_to_token_pool.req_to_token.shape[0]
            size = rows * self.width * 4
            if size > self.max_history_bytes:
                self.enabled = False
                if self.tp_rank == 0:
                    logger.warning(
                        "DFLASH prompt lookup disabled: history needs %d bytes "
                        "(cap %d)",
                        size,
                        self.max_history_bytes,
                    )
                return False
            # The CPU n-gram trie would see stale host tokens under spec-v2 overlap
            # or require a D2H synchronization each step. Keep history on device.
            self.hist = torch.zeros(
                (rows, self.width), dtype=torch.int32, device=self.device
            )
            self.valid = torch.zeros((rows,), dtype=torch.int64, device=self.device)
            self.counters = torch.zeros(4, dtype=torch.int64, device=self.device)
            if self.tp_rank == 0:
                logger.info(
                    "DFLASH prompt lookup history: %.2f MiB (%d x %d int32)",
                    size / (1 << 20),
                    rows,
                    self.width,
                )
        return True

    def on_extend(self, batch, next_token_ids, seq_lens):
        """Seed each row with its request's full known sequence (cached prefix +
        this chunk) and mark that many positions valid. One pinned transfer.

        Every request reaches decode through the DFLASH extend branch, which also
        materializes its draft KV (a DFLASH requirement), so every admission path
        (fresh prefill, full or partial prefix-cache hit, HiCache load, chunked
        prefill, retract/resume re-prefill) seeds its row here. Rows that are not
        seeded, or whose fill is shorter than the decode prefix, stay ineligible.
        """
        if batch.forward_mode.is_idle() or not batch.reqs or not self._ensure_history():
            return
        fills = [req.get_fill_ids() for req in batch.reqs]
        # Rows longer than the history (impossible within context_len) stay invalid.
        lengths = [len(ids) if len(ids) <= self.width - 1 else 0 for ids in fills]
        total = sum(lengths)
        # Token, batch-row and position planes plus the per-row valid lengths
        # (appended to plane 0) share ONE H2D transfer.
        host = torch.empty(
            (3, total + len(fills)),
            dtype=torch.int64,
            pin_memory=self.device.type == "cuda",
        )
        host[:, total:] = 0
        host[0, total:] = torch.tensor(lengths, dtype=torch.int64)
        offset = 0
        for b, (ids, length) in enumerate(zip(fills, lengths)):
            if length:
                host[0, offset : offset + length].copy_(
                    torch.frombuffer(ids, dtype=torch.int64)
                )
                host[1, offset : offset + length].fill_(b)
                host[2, offset : offset + length].copy_(torch.arange(length))
            offset += length
        packed = host.to(self.device, non_blocking=self.device.type == "cuda")
        rows = batch.req_pool_indices.long()
        tokens, owners = packed[0, :total], packed[1, :total]
        indices = rows[owners] * self.width + packed[2, :total]
        self.hist.view(-1).index_copy_(0, indices, tokens.to(torch.int32))
        self.valid[rows] = packed[0, total:]
        bonus_pos = seq_lens.long().clamp(max=self.width - 1)
        self.hist[rows, bonus_pos] = next_token_ids.to(torch.int32)

    def propose(self, draft_tokens, prefix_lens, req_pool_indices, host_len_bound):
        if draft_tokens.shape[0] == 0 or not self._ensure_history():
            return None
        prefix_lens = prefix_lens.to(torch.int64)
        req_pool_indices = req_pool_indices.to(torch.int64)
        if self.device.type != "cuda":
            used = reference_propose(
                self.hist,
                draft_tokens,
                prefix_lens,
                req_pool_indices,
                self.min_match,
                self.max_match,
                valid=self.valid,
            )
        else:
            used = triton_propose(
                self.hist,
                draft_tokens,
                prefix_lens,
                req_pool_indices,
                host_len_bound,
                self.min_match,
                self.max_match,
                valid=self.valid,
            )
        # Every TP rank computes the same decision from identical, replicated inputs
        # (scheduler-broadcast requests, identical committed tokens) with deterministic
        # integer kernels. Broadcasting rank 0's block anyway makes divergence
        # impossible for ~bs*B int64s: target verify must see identical tokens on every
        # rank. All ranks reach this call under the same host-side condition.
        group = self.tp_group
        if group is not None and getattr(group, "world_size", 1) > 1:
            group.broadcast(draft_tokens, src=0)
        return used

    def on_commit(
        self, prefix_lens, req_pool_indices, draft_tokens, out_tokens, commit_lens, used
    ):
        """Write the verified block at the OLD prefix: the bonus (draft column 0) at
        prefix, outputs at prefix+1 .. prefix+commit_len; extend contiguous validity."""
        bs = out_tokens.shape[0]
        if bs == 0 or not self._ensure_history():
            return
        prefix_lens = prefix_lens.to(torch.int64)
        req_pool_indices = req_pool_indices.to(torch.int64)
        commit_lens = commit_lens.to(torch.int32)
        out_tokens = out_tokens.to(torch.int64)
        if self.device.type == "cuda":
            self._launch_commit(
                self.hist, self.valid, prefix_lens, req_pool_indices,
                draft_tokens, out_tokens, commit_lens,
            )
        else:
            for b in range(bs):
                row, prefix = int(req_pool_indices[b]), int(prefix_lens[b])
                count = int(commit_lens[b])
                self.hist[row, prefix] = draft_tokens[b, 0]
                self.hist[row, prefix + 1 : prefix + 1 + count] = out_tokens[b, :count]
                if int(self.valid[row]) >= prefix:
                    self.valid[row] = prefix + 1 + count
        # Sampling steps still update history, so a later greedy batch is current.
        if used is None:
            used = torch.zeros_like(commit_lens)
        used = used.to(torch.int64)
        commits = commit_lens.to(torch.int64)
        self.counters.add_(
            torch.stack(
                (
                    used.sum(),
                    used.new_full((), bs),
                    (commits * used).sum(),
                    (commits * (1 - used)).sum(),
                )
            )
        )
        self._steps += 1
        self._maybe_log_stats()

    def _maybe_log_stats(self):
        if self.device.type != "cuda" or self.tp_rank != 0:
            return
        if self._event is not None and self._event.query():
            ngram, total, ngram_tokens, dflash_tokens = self._snapshot.tolist()
            logger.info(
                "DFLASH prompt lookup: rows %.2f%%, mean commit ngram=%.3f dflash=%.3f",
                100 * ngram / max(total, 1),
                ngram_tokens / max(ngram, 1),
                dflash_tokens / max(total - ngram, 1),
            )
            self._event = None
        if self._steps % self.stats_interval == 0 and self._event is None:
            if self._snapshot is None:
                self._snapshot = torch.empty(4, dtype=torch.int64, pin_memory=True)
            self._snapshot.copy_(self.counters, non_blocking=True)
            self._event = torch.cuda.Event()
            self._event.record(torch.cuda.current_stream(self.device))
