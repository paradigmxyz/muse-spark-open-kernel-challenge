from __future__ import annotations

import dataclasses
from itertools import accumulate
from types import SimpleNamespace
from typing import NamedTuple, Optional

import torch

from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
    copy_extension_lookup_kernel,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    resolve_ragged_verify_layout,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import async_h2d

EXTENSION_ROWS = 24
MAX_WIDENED_REQS = 2
HISTORY = 4096
SUFFIX = 4
RECENT = 3
SLOTS = 3
NO_MATCH = -1
NO_EVENT = SimpleNamespace(record=lambda: None, synchronize=lambda: None)


def enabled() -> bool:
    algorithm = get_spec().speculative_algorithm
    return (
        algorithm is not None
        and SpeculativeAlgorithm.from_string(algorithm).is_dflash()
        and not get_exec().deterministic.enable_deterministic_inference
    )


def verify_width(block_size: int) -> int:
    return block_size + EXTENSION_ROWS if enabled() else block_size


TILE = 128
FIRE_COST = (
    (8, 0.52),
    (16, 0.72),
    (32, 1.15),
    (64, 1.93),
    (96, 2.61),
    (104, 3.13),
    (136, 5.0),
)
NO_FIRE_T = 136


WAIT_SHARE = ((8, 0.025), (32, 0.017), (256, 0.013))


def interp(points, t: int) -> float:
    for (t0, c0), (t1, c1) in zip(points, points[1:]):
        if t < t1:
            return c0 + (c1 - c0) * max(t - t0, 0) / (t1 - t0)
    return points[-1][1]


def crosses(t: int, t_wide: int) -> bool:
    return -(-t_wide // TILE) > -(-t // TILE)


def fire_cost(t: int) -> float:
    return interp(FIRE_COST, t)


def can_fire(t: int, t_wide: int) -> bool:
    return t < NO_FIRE_T and not crosses(t, t_wide)


def worth(benefit: float, bs: int, t: int, t_wide: int) -> bool:
    return can_fire(t, t_wide) and benefit > fire_cost(t) + bs * interp(WAIT_SHARE, t)


def widened_ks(bs: int, block: int) -> list:
    t = bs * block
    ks = range(1, min(bs, MAX_WIDENED_REQS) + 1)
    return [k for k in ks if can_fire(t, t + EXTENSION_ROWS * k)]


def widened_tokens(capture_bs, block: int) -> int:
    return max(
        (
            b * block + EXTENSION_ROWS * k
            for b in capture_bs
            for k in widened_ks(b, block)
        ),
        default=0,
    )


class TokenHistory:
    def __init__(self, n, device, vocab_size: int, size=HISTORY, max_bs=0):
        self.device, self.size, self.vocab_size = device, size, vocab_size
        self.appended, self.owner = False, {}
        self.cuda = torch.device(device).type == "cuda"
        self.events = [
            torch.cuda.Event() if self.cuda else NO_EVENT for _ in range(SLOTS)
        ]
        self.slot_reqs = [None] * SLOTS
        self.step, self.agreed = 0, {}
        d, cap = device, max(n, max_bs)
        self.tokens = torch.full((n, size + 1), NO_MATCH, dtype=torch.int32, device=d)
        self.count = torch.zeros(n, dtype=torch.int64, device=d)
        self.stats = torch.zeros((n, 4), device=d)
        self.prior = torch.tensor([0.0, 0, 1, EXTENSION_ROWS], device=d)
        self.ext_tokens = torch.zeros(
            (cap, EXTENSION_ROWS), dtype=torch.int64, device=d
        )
        self.flags_dev = torch.zeros((cap, 2), device=d)
        self.flags = torch.zeros((SLOTS, cap, 2), pin_memory=self.cuda)

    @classmethod
    def create(cls, worker) -> Optional[TokenHistory]:
        mr = worker.target_worker.model_runner
        if (
            not enabled()
            or worker.lilicorr is not None
            or worker.use_compact_draft_cache
            or get_parallel().attn_dp_enabled
            or mr.model_config.model_is_mrope
        ):
            return None
        rows = mr.req_to_token_pool.req_to_token.shape[0]
        max_bs = max(get_exec().graph.cuda_graph_config.decode.bs or [0])
        return cls(rows, worker.device, mr.model_config.vocab_size, max_bs=max_bs)

    def owns(self, req) -> bool:
        return self.owner.get(req.kv.req_pool_idx) == req.rid

    def lookup(self, rows: torch.Tensor, drafts: torch.Tensor) -> None:
        copy_extension_lookup_kernel[(drafts.shape[0],)](
            rows,
            drafts,
            drafts.stride(0),
            self.tokens,
            self.count,
            self.stats,
            self.ext_tokens,
            self.flags_dev,
            drafts.shape[1],
            SIZE=self.size,
            SUFFIX=SUFFIX,
            EXT=EXTENSION_ROWS,
            WIDTH=1 << (max(EXTENSION_ROWS, drafts.shape[1]) - 1).bit_length(),
            num_warps=8,
        )

    def accept_args(self, rows: torch.Tensor):
        return rows, self.tokens, self.count, self.stats

    def fill(self, reqs, next_tokens: torch.Tensor) -> None:
        seqs = [
            (list(r.origin_input_ids[-self.size :]) + list(r.output_ids))[-self.size :]
            for r in reqs
        ]
        lens, rows = [len(s) for s in seqs], [r.kv.req_pool_idx for r in reqs]
        flat = [t for s in seqs for t in s] + lens + rows
        flat = async_h2d(flat, dtype=torch.int64, device=self.device)
        n, bs = sum(lens), len(reqs)
        ids, lens_t, rows_t = flat[:n], flat[n : n + bs], flat[n + bs :]
        ids = torch.where((ids >= 0) & (ids < self.vocab_size), ids, NO_MATCH).int()
        for row, start, k in zip(rows, [0] + list(accumulate(lens)), lens):
            self.tokens[row, :k] = ids[start : start + k]
        self.count[rows_t] = lens_t
        self.owner.update((row, r.rid) for row, r in zip(rows, reqs))
        self.append(rows_t, next_tokens.view(-1, 1), torch.ones_like(rows_t))
        self.stats[rows_t] = self.prior

    def append(self, rows, tokens, counts, widened=None) -> None:
        if self.appended:
            self.appended = False
            return
        cols = torch.arange(tokens.shape[1], device=tokens.device)
        pos = (self.count[rows, None] + cols) % self.size
        pos = torch.where(cols < counts[:, None], pos, self.size)
        self.tokens[rows[:, None], pos] = tokens.to(torch.int32)
        self.count.index_add_(0, rows, counts.to(torch.int64))
        self.stats[rows, :2] += torch.stack([torch.ones_like(counts), counts], 1)
        if widened is not None:
            gain = (counts - tokens.shape[1] + EXTENSION_ROWS).clamp(min=0) * widened
            self.stats[rows, 2:] += torch.stack([widened.int(), gain], 1)


def post(h: TokenHistory, reqs, t: int):
    j = h.step
    old = (j - 2) % SLOTS
    if h.slot_reqs[old] is not None:
        h.events[old].synchronize()
        seen = h.slot_reqs[old]
        flags = h.flags[old, : len(seen)].numpy()
        for i in flags[:, 0].nonzero()[0]:
            if h.owns(seen[i]):
                h.agreed[seen[i].rid] = (j - 2, *flags[i, 1:].tolist())
        h.slot_reqs[old] = None
    h.agreed = {r: a for r, a in h.agreed.items() if a[0] >= j - 1 - RECENT}
    slot, bs = j % SLOTS, len(reqs)
    host = h.flags[slot, :bs]
    host.copy_(h.flags_dev[:bs], non_blocking=True)
    h.events[slot].record()
    h.slot_reqs[slot], h.step = reqs[:], j + 1
    rec = [h.agreed[r.rid] for r in reqs if r.rid in h.agreed] if h.agreed else ()
    wait = any(worth(b, bs, t, t + EXTENSION_ROWS) for _, b in rec)
    return (host, h.events[slot]) if wait else None


def init_history(worker) -> None:
    h = worker._copy_ext_history = TokenHistory.create(worker)
    sampler, block = worker._draft_sampler, worker.block_size
    if h is None or sampler is None:
        return

    def hook(runner, out, forward_batch, num_tokens):
        bs = forward_batch.batch_size
        drafts = sampler.out[: bs * (block - 1)].view(bs, block - 1)
        h.lookup(forward_batch.req_pool_indices, drafts)

    worker.draft_model_runner.capture_tail_hooks.append(hook)


def build_layout(*, bs, widened, block, graph_bs, device) -> RaggedVerifyLayout:
    lens = [block + EXTENSION_ROWS * (i in widened) for i in range(bs)]
    grid = [graph_bs * block + EXTENSION_ROWS * len(widened)]
    return RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=lens, device=device, grid=grid
    )


def graph_widens(runner) -> bool:
    mr = runner.model_runner
    plain = not (
        mr.is_draft_worker
        or mr.lora_manager is not None
        or runner.ragged_verify_mode
        or runner.enable_two_batch_overlap
        or runner.enable_pdmux
        or runner.enable_torch_compile
        or runner.disable_padding
        or runner.require_gathered_buffer
    )
    return plain and enabled() and runner.capture_forward_mode.is_target_verify()


def graph_widened(runner, forward_batch) -> int:
    layout = resolve_ragged_verify_layout(forward_batch)
    if not runner.widens or layout is None:
        return 0
    extra = layout.total_verify_tokens - runner.captured_req_width * layout.bs
    return max(0, extra) // EXTENSION_ROWS


def widen_spec_info(spec_info, layout, **fields):
    width = spec_info.draft_token_num + EXTENSION_ROWS
    return dataclasses.replace(
        spec_info,
        draft_token_num=width,
        num_tokens_per_req=width,
        ragged_verify_layout=layout,
        **fields,
    )


def capture_spec_info(spec_info, num_tokens: int, bs: int, device):
    block = spec_info.draft_token_num
    wide = range(bs - (num_tokens - block * bs) // EXTENSION_ROWS, bs)
    layout = build_layout(bs=bs, widened=wide, block=block, graph_bs=bs, device=device)
    return widen_spec_info(spec_info, layout)


def logits_rows(model_runner, rows: int, capture_bs, block: int) -> int:
    gathered = any(model_runner.decode_graph_gather_requirements())
    if gathered or not enabled() or model_runner.is_draft_worker:
        return rows
    return max(rows, widened_tokens(capture_bs, block))


def graph_tokens(worker, bs: int, block: int) -> int:
    runner = worker.target_worker.model_runner.decode_cuda_graph_runner
    if runner is not None and runner.widens and bs <= runner.max_bs:
        bs = runner._pad_to_bucket(bs, runner.capture_bs)
    return bs * block


def launch(worker, batch, draft_tokens: torch.Tensor, in_graph: bool = False):
    h = worker._copy_ext_history
    if (
        h is None
        or worker._need_mamba_verify_commit
        or not worker._can_skip_verify_logits(batch, batch.sampling_info)
    ):
        return None
    if not in_graph:
        h.lookup(batch.req_pool_indices, draft_tokens[:, 1:])
    return post(h, batch.reqs, graph_tokens(worker, *draft_tokens.shape))


def finish(pending, worker, batch, draft_tokens) -> Optional[WideVerify]:
    if pending is None:
        return None
    host, event = pending
    event.synchronize()
    h = worker._copy_ext_history
    bs, block = draft_tokens.shape
    t, widened = graph_tokens(worker, bs, block), []
    for i, (n, b) in enumerate(host.tolist()):
        k = len(widened) + 1
        if (
            n > 0
            and k <= MAX_WIDENED_REQS
            and h.owns(batch.reqs[i])
            and worth(b, bs, t, t + EXTENSION_ROWS * k)
        ):
            widened.append(i)
    if not widened:
        return None
    layout = build_layout(
        bs=bs, widened=widened, block=block, graph_bs=t // block, device=batch.device
    )
    ext_tokens, ext_len = h.ext_tokens[:bs], h.flags_dev[:bs, 0]
    return WideVerify.build(layout, draft_tokens, ext_tokens, ext_len, batch, worker)


class WideVerify(NamedTuple):
    layout: RaggedVerifyLayout
    rows: torch.Tensor
    cols: torch.Tensor
    input_ids: torch.Tensor
    positions: torch.Tensor
    out_cache_loc: torch.Tensor
    plan: object
    candidates: torch.Tensor

    @classmethod
    def build(cls, layout, draft_tokens, ext_tokens, ext_len, batch, worker):
        block = draft_tokens.shape[1]
        width, n = block + EXTENSION_ROWS, layout.total_verify_tokens
        rows = torch.arange(layout.bs, device=batch.device)
        rows = rows.repeat_interleave(layout.verify_lens.long(), output_size=n)
        cols = torch.arange(n, device=batch.device) - layout.extend_start_loc[rows]
        ids = torch.cat([draft_tokens, ext_tokens.to(draft_tokens.dtype)], dim=1)
        ext = torch.where(layout.verify_lens > block, ext_len, 0)
        past = torch.arange(width, device=batch.device) >= block + ext[:, None]
        positions = batch.seq_lens[rows] + cols
        runner = worker.target_worker.model_runner
        req_to_token = runner.req_to_token_pool.req_to_token
        loc = req_to_token[batch.req_pool_indices[rows], positions].to(torch.int64)
        plan = runner.kv_index_translator.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=batch.seq_lens_cpu,
            write_virtual=loc,
            read_extent=width,
        )
        candidates = ids.masked_fill(past, NO_MATCH)
        return cls(
            layout, rows, cols, ids[rows, cols], positions, loc, plan, candidates
        )

    @property
    def width(self) -> int:
        return self.candidates.shape[1]

    def prepare(self, verify_input, uniform, batch, target_worker):
        host = uniform.seq_lens_cpu - verify_input.draft_token_num
        saved = batch.seq_lens_cpu, batch.seq_lens_sum
        batch.out_cache_loc = self.out_cache_loc
        batch.seq_lens_cpu = host + torch.tensor(self.layout.verify_lens_cpu)
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        ids, pos, plan = self.input_ids, self.positions, self.plan
        spec = widen_spec_info(
            verify_input, self.layout, draft_token=ids, positions=pos, kv_loc_plan=plan
        )
        forward_batch, _ = spec.prepare_for_verify(batch, target_worker)
        batch.seq_lens_cpu, batch.seq_lens_sum = saved
        return forward_batch

    def accept(self, target_predict, next_token_logits):
        if target_predict is None:
            target_predict = torch.argmax(next_token_logits, dim=-1)
        cols = torch.arange(self.width, device=target_predict.device)
        index = self.layout.extend_start_loc[:, None] + cols
        dense = target_predict[index.clamp_(max=target_predict.shape[0] - 1)]
        return compute_dflash_correct_drafts_and_bonus(
            candidates=self.candidates, target_predict=dense
        )

    def committed_only(self, ids: torch.Tensor, commit_lens: torch.Tensor):
        return torch.where(self.cols < commit_lens[self.rows], ids, 0)
