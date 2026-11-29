"""Long copy chains: a copy accepted whole may verify a longer one in more rows."""

from typing import List, Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
    BuildRaggedVerifyWindow,
    ScatterCompactToStrided,
)
from sglang.srt.environ import envs
from sglang.srt.speculative.dflash_prompt_lookup import PromptLookup, chain_rows
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout, round_up_grid
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN
from sglang.srt.utils import async_h2d


def verify_rows(copied: int, block_size: int) -> int:
    """Target rows to verify `copied` tokens: anchor + candidates, in whole blocks."""
    return -(-(max(copied, block_size - 1) + 1) // block_size) * block_size


def plan_chain_grants(
    wanted: List[int], *, budget: int, turn: int, block_size: int, bound: int
) -> List[int]:
    """Copied tokens each request verifies in `budget` rows, given `wanted` (0: none).
    Each keeps a block; spare rows grow chains tier by tier, round robin from `turn`."""
    short = block_size - 1
    grants = [min(k, short) for k in wanted]
    left = budget - block_size * len(wanted)
    length = 2 * short + 1
    while length < bound:
        for step in range(len(wanted)):
            i = (turn + step) % len(wanted)
            longer = min(wanted[i], length)
            more = verify_rows(longer, block_size) - verify_rows(grants[i], block_size)
            if wanted[i] > grants[i] and more <= left:
                left -= more
                grants[i] = longer
        length = 2 * length + 1
    return grants


def chain_after(
    limits,
    grants,
    num_correct_drafts,
    *,
    block_size: int,
    bound: int,
    armed=None,
    earned=None,
):
    """Next chain limits: grow after a full-limit chain accepted whole, keep after a
    shorter one accepted whole, else back to a block's drafts. With `armed` (a strict
    step), a block's copy grows only after another one; returns (limits, armed).
    `earned`: the ramp's limits when a fast step read `limits` longer."""
    whole = (grants > 0) & (num_correct_drafts >= grants)
    if earned is None:
        earned = limits
    longer = torch.clamp(2 * earned + 1, max=bound - 1)
    grow = grants == limits
    if armed is not None:
        first = grow & whole & (limits == block_size - 1)
        grow = grow & (armed | ~first)
        armed = first & ~armed
    kept = torch.where(grow, longer, earned).masked_fill(~whole, block_size - 1)
    return kept if armed is None else (kept, armed)


class CopyChains:
    """Per-slot chain limits; a decode step calls begin, candidates, unpack, settle."""

    def __init__(
        self, lookup: Optional[PromptLookup], block_size: int, context_len: int
    ):
        self.block_size = block_size
        self.context_len = context_len
        self.bound = max(chain_rows(), block_size)
        self.lookup = lookup
        # [pool rows] int32 copy limits; simulated acceptance ignores valid lengths.
        self.limits = None
        # Recorded after the lookup, whose host copy lengths arrive by a queued copy.
        self._ready = None
        if lookup is not None and self.bound > block_size and SIMULATE_ACC_LEN <= 0:
            self.limits = torch.full_like(lookup.chain_len, block_size - 1)
            # Host: rows whose limit may exceed a block's drafts (False is proof). A
            # step with none fetches no limit and reads copy lengths after the launch.
            self._hot = torch.zeros(self.limits.shape[0], dtype=torch.bool)
            if lookup.tokens.is_cuda:
                self._ready = torch.cuda.Event()
        self._turn = 0
        self.max_bs = envs.SGLANG_DFLASH_PROMPT_LOOKUP_CHAIN_MAX_BS.get()
        self.strict = self.limits is not None and (
            envs.SGLANG_DFLASH_PROMPT_LOOKUP_CHAIN_STRICT.get()
        )
        self.fast = envs.SGLANG_DFLASH_PROMPT_LOOKUP_CHAIN_FAST.get()
        # The step's row budget (the largest verify tier), read while `fast`.
        self._top = 0
        if self.strict:
            # Rows whose last step accepted a whole block's copy at the first limit;
            # the host's copy is an upper bound, like `_hot`.
            self._armed = torch.zeros_like(self.limits, dtype=torch.bool)
            self._armed_host = torch.zeros_like(self._hot)
        self._strict = False
        self._tokens = self._limits = self._earned = self._used = self._plan = None
        # Accept must stop inside the drafter's block.
        self._short_stop = False
        # Host rows of a step with no hot row (planned in unpack), else None.
        self._cold_rows = None

    def reset(self, batch) -> None:
        """A row's limit belongs to the request that prefilled it last."""
        rows = batch.req_pool_indices_cpu
        if self.limits is not None and self._hot[rows].any():
            # Not `limits[rows] = n`: an indexed scalar store waits for the stream.
            self.limits.index_fill_(0, batch.req_pool_indices, self.block_size - 1)
            self._hot.index_fill_(0, rows, False)
        self._disarm(batch)

    def _disarm(self, batch) -> None:
        rows = batch.req_pool_indices_cpu
        if self.strict and self._armed_host[rows].any():
            self._armed.index_fill_(0, batch.req_pool_indices, False)
            self._armed_host.index_fill_(0, rows, False)

    def begin(self, batch, last, plain: bool) -> bool:
        """Run the lookup ahead of the draft forward; False if the step cannot chain.
        `plain`: the step commits the target's argmax whatever is proposed."""
        if self.limits is None:
            return False
        # The overlap scheduler's penalty buffers, which `plain` does not cover.
        sampling_info = batch.sampling_info
        penalties = sampling_info is not None and not (
            sampling_info.acc_additive_penalties is None
            and sampling_info.acc_scaling_penalties is None
        )
        crowded = 0 < self.max_bs < len(batch.req_pool_indices_cpu)
        if penalties or not plain or crowded:
            self.reset(batch)
            return False
        rows = batch.req_pool_indices
        bs, block = rows.shape[0], self.block_size
        if self._tokens is None or self._tokens.shape[0] < bs:
            self._tokens = rows.new_empty((bs, self.bound), dtype=torch.long)
            self._block_limits = self.limits.new_full((bs,), block - 1)
        tokens = self._tokens[:bs]
        host_rows = batch.req_pool_indices_cpu
        self._strict = self.strict and bs > 1
        self._cold_rows = None if self._hot[host_rows].any() else host_rows
        if self._cold_rows is not None:
            limit = self._limits = self._earned = self._block_limits[:bs]
        else:
            # Verified filler after a chain needs token ids, not an earlier -1 stop.
            tokens[:, block:].zero_()
            self._limits = self._earned = self.limits[rows]
            # Fast: while every request of the step could run the longest chain, one
            # that has grown may; the ramp's limits stay as earned.
            if bs * self.bound <= self._top:
                self._limits = self._earned.masked_fill(
                    self._earned >= block, self.bound - 1
                )
            # No chain where its rows could pass the context end.
            near_end = last > self.context_len - self.bound
            limit = self._limits.masked_fill(near_end, block - 1)
            # Nor past the reply: output stops at max_new_tokens, and the target adds a
            # bonus token after the last accepted copy (`last` includes every commit).
            left = self.lookup.reply_end[rows] - last - 2
            limit = torch.minimum(left.clamp_(min=block - 1), limit).to(limit.dtype)
        self._used = self.lookup.propose(
            rows, last, tokens[:, 1:block], limit, tokens[:, block:]
        )
        if self._ready is not None:
            self._ready.record()
        return True

    def candidates(self, batch, block_tokens, model_runner, plan):
        """Returns (block with copies, None, None, `plan`), or for a long chain
        ([bs, bound] candidates, layout, window, `bound`-slot plan)."""
        bs, block = block_tokens.shape[0], self.block_size
        if self.fast:
            self._top = model_runner.decode_cuda_graph_runner.capture_num_tokens[-1]
        if self._cold_rows is not None:
            # Planned in unpack after the launch; hot until then in case it never runs.
            self._hot.index_fill_(0, self._cold_rows, True)
            self._turn += 1
            self._plan, self._short_stop = None, False
            # The lookup's limits were the block's: the copy fits in the block.
            tokens = self._tokens[:bs]
            block_tokens[:, 1:] = torch.where(
                self._used[:, : block - 1], tokens[:, 1:block], block_tokens[:, 1:]
            )
            return block_tokens, None, None, plan
        # One host read: waits for the lookup (queued before the draft), not the draft.
        if self._ready is not None:
            self._ready.synchronize()
        rows = batch.req_pool_indices_cpu
        wanted = self.lookup.chain_len_host[rows]
        # Verify graph row tiers, ascending; the largest is the step's row budget.
        tiers = model_runner.decode_cuda_graph_runner.capture_num_tokens
        grants = plan_chain_grants(
            wanted.tolist(),
            budget=tiers[-1],
            turn=self._turn,
            block_size=block,
            bound=self.bound,
        )
        self._turn += 1
        self._plan, self._short_stop = None, False
        if not any(grants):
            return block_tokens, None, None, plan
        # Hot next step: after a block's copy, or a shorter one under a longer limit.
        self._hot[rows] = self._grows(rows, wanted >= block - 1) | (
            self._hot[rows] & (wanted > 0)
        )
        lens = [verify_rows(k, block) for k in grants]
        # Accept stops before the filler after a copy (in the block: drafter tokens).
        valid = [k + 1 if k else block for k in grants]
        self._plan = async_h2d(
            [lens, valid, grants], dtype=torch.int32, device=block_tokens.device
        )
        tokens = self._tokens[:bs]
        block_tokens[:, 1:] = torch.where(
            self._used[:, : block - 1], tokens[:, 1:block], block_tokens[:, 1:]
        )
        total = sum(lens)
        if total == block * bs:
            self._short_stop = min(valid) < block
            return block_tokens, None, None, plan
        tokens[:, :block] = block_tokens
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=self._plan[0], graph_num_tokens=round_up_grid(total, tiers)
        )
        layout = msgspec.structs.replace(
            layout, verify_lens_cpu=lens, total_verify_tokens=total
        )
        window = BuildRaggedVerifyWindow.execute(
            batch=batch,
            layout=layout,
            # The packer reads anchors at the drafts' row stride.
            draft_block_ids=tokens[:, :-1],
            draft_tokens=tokens[:, 1:],
            bs=bs,
            device=tokens.device,
            verify_num_draft_tokens=self.bound,
            model_runner=model_runner,
        )
        self._stop(tokens)
        plan = model_runner.kv_index_translator.plan_uniform_extend(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            seq_lens_cpu=plan.seq_lens_cpu,
            width=self.bound,
        )
        return tokens, layout, window, plan

    def _grows(self, rows, full):
        """Host bound of the rows a planned step's block copy (`full`) may promote; on
        a strict step only armed rows grow, and the full ones are armed next."""
        if not self._strict:
            return full
        grows = full & self._armed_host[rows]
        self._armed_host[rows] = full
        return grows

    def _stop(self, candidates) -> None:
        # Once rows are taken: -1 matches no token, so accept stops at the valid length.
        cols = torch.arange(candidates.shape[1], device=candidates.device)
        candidates.masked_fill_(cols == self._plan[1][:, None], -1)

    def unpack(self, logits_output, target_predict, layout, candidates):
        """With a layout, the [bs, bound] argmax (-1 past a request's rows)."""
        if self._cold_rows is not None:
            # No new stall: the scheduler waits for the previous step after the launch
            # anyway, and the lookup follows it on the stream.
            if self._ready is not None:
                self._ready.synchronize()
            copied = self.lookup.chain_len_host[self._cold_rows]
            grants, block = copied.tolist(), self.block_size
            # Every limit was the block's: only a block's copy can raise one.
            full = copied >= block - 1
            self._hot[self._cold_rows] = (
                self._grows(self._cold_rows, full) if any(grants) else full
            )
            if any(grants):
                valid = [k + 1 if k else block for k in grants]
                self._plan = async_h2d(
                    [[block] * len(grants), valid, grants],
                    dtype=torch.int32,
                    device=candidates.device,
                )
                self._short_stop = min(valid) < block
        if layout is None:
            if self._short_stop:
                self._stop(candidates)
            return target_predict
        if target_predict is None:
            target_predict = torch.argmax(logits_output.next_token_logits, dim=-1)
            logits_output.next_token_logits = None
        return ScatterCompactToStrided.execute(
            compact=target_predict.view(-1, 1),
            layout=layout,
            fill_value=-1,
            verify_num_draft_tokens=self.bound,
        )

    def settle(
        self, batch, num_correct_drafts, window_index, commit_lens
    ) -> torch.Tensor:
        """Set next limits; return draft-KV commit lengths (0 / 1 per packed row)."""
        rows = batch.req_pool_indices
        if self._plan is None:
            self.reset(batch)
        elif self._strict:
            self.limits[rows], self._armed[rows] = chain_after(
                self._limits,
                self._plan[2],
                num_correct_drafts,
                block_size=self.block_size,
                bound=self.bound,
                armed=self._armed[rows],
                earned=self._earned,
            )
        else:
            self.limits[rows] = chain_after(
                self._limits,
                self._plan[2],
                num_correct_drafts,
                block_size=self.block_size,
                bound=self.bound,
                earned=self._earned,
            )
            # One request: its block copy grew without arming.
            self._disarm(batch)
        if window_index is None:
            return commit_lens
        row = window_index.clamp(min=0)
        written = row % self.bound < commit_lens[row // self.bound]
        return ((window_index >= 0) & written).int()
