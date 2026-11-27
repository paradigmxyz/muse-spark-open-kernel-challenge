"""Admission and scheduler bookkeeping for a whole DFLASH cohort alongside a prompt."""

import hashlib
import struct
from copy import copy

import torch
import torch.distributed as dist

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


def _candidate_geometry(scheduler, prompt, decode, chunk_budget):
    worker = scheduler.draft_worker
    runner = scheduler.tp_worker.model_runner
    prefill = runner.prefill_cuda_graph_runner
    verify = runner.decode_cuda_graph_runner
    if (
        not scheduler.enable_overlap
        or scheduler.is_mixed_chunk
        or scheduler.require_mlp_sync  # Per-role cross-DP execution needs separate coordination.
        or scheduler.page_size != 1
        or scheduler.enable_hisparse
        or scheduler.enable_unified_memory  # A compacting pool needs the exact combined write set.
        or scheduler.disaggregation_mode != DisaggregationMode.NULL
        or scheduler.dllm_config is not None
        or not scheduler.spec_algorithm.is_dflash()
        or worker is None
        or worker is not scheduler.model_worker
        or not isinstance(prefill, PrefillCudaGraphRunner)
        or not isinstance(verify, DecodeCudaGraphRunner)
        or not prefill._uses_eager_prefill_tail()
        or prefill.enable_cp_bcg_capture
        or verify.ragged_verify_mode
        or verify.enable_pdmux
        or verify.require_mlp_tp_gather
        or verify.enable_two_batch_overlap
        or decode.is_extend_in_batch
        or decode.spec_info is None
        or prompt.spec_info is not None
        or scheduler._reqs_finishing_inflight(decode)
        or prompt.input_embeds is not None
        or prompt.replace_embeds is not None
        or any(
            req.multimodal_inputs is not None or req.is_retracted or req.finished()
            for req in (*prompt.reqs, *decode.reqs)
        )
    ):
        return None

    # A just-promoted running cohort can still have EXTEND mode. Check its
    # original sampling state in its intended role before preparing any slots.
    probe = copy(decode)
    probe.forward_mode = ForwardMode.DECODE
    if not worker.can_settle_mixed_verify(prompt, probe):
        return None
    prompts, tails, width = len(prompt.reqs), len(decode.reqs), worker.block_size
    prompt_tokens = prompt.extend_num_tokens
    if (
        width != verify.captured_req_width
        or width < 2
        or prompts + tails > prefill.max_bs
        or tails > verify.max_bs
        or len(prompt.extend_lens) != prompts
        or len(prompt.prefix_lens) != prompts
        or any(length < 1 for length in prompt.extend_lens)
        or prompt_tokens != sum(prompt.extend_lens)
    ):
        return None
    total = prompt_tokens + width * tails
    if (
        total > prefill.max_num_tokens
        or total > scheduler.max_prefill_tokens
        or (chunk_budget is not None and chunk_budget > 0 and total > chunk_budget)
    ):
        return None
    prompt_rows = prefill._pad_to_bucket(prompt_tokens, prefill.capture_num_tokens)
    verify_bs = verify._pad_to_bucket(tails, verify.capture_bs)
    mixed_rows = prefill._pad_to_bucket(total, prefill.capture_num_tokens)
    if (verify.disable_padding and verify_bs != tails) or mixed_rows > prompt_rows + verify_bs * width:
        return None

    allocator = decode.token_to_kv_pool_allocator
    # Ordinary capacity checking can evict. At this point accept directly free
    # slots only, for an allocator whose native capacity gate has no extra demand.
    if (
        allocator is not prompt.token_to_kv_pool_allocator
        or type(allocator).check_decode_capacity is not BaseTokenToKVPoolAllocator.check_decode_capacity
        or allocator.available_size() < decode.new_tokens_required_next_decode()
    ):
        return None
    pool = decode.req_to_token_pool
    if pool is not prompt.req_to_token_pool or pool is not runner.req_to_token_pool:
        return None
    table_rows, context = pool.req_to_token.shape
    identities = [req.kv.req_pool_idx for req in (*prompt.reqs, *decode.reqs)]
    if (
        any(type(row) is not int or not 0 < row < table_rows for row in identities)
        or len(set(identities)) != prompts + tails
        or any(
            not 0 <= req.kv.kv_committed_len <= req.kv.kv_allocated_len <= context
            or req.kv.kv_committed_len + 2 * width > context
            for req in decode.reqs
        )
    ):
        return None
    # The ordered physical rows identify current requests. Include real lengths
    # and bucket costs because distinct shapes can round into the same graph.
    facts = [prompts, tails, width, prompt_rows, verify_bs, mixed_rows, *identities,
             *prompt.prefix_lens, *prompt.extend_lens]
    facts.extend(req.kv.kv_committed_len for req in decode.reqs)
    tag = hashlib.blake2b(struct.pack(f"<{len(facts)}q", *facts), digest_size=16).digest()
    return list(struct.unpack("<4I", tag))


def _continuation_budget(scheduler, decode, req, adder):
    """Leave space for the running verify block without adding a final prompt bucket."""
    runner = scheduler.tp_worker.model_runner
    prefill = runner.prefill_cuda_graph_runner
    verify = runner.decode_cuda_graph_runner
    worker = scheduler.draft_worker
    cap = adder.rem_chunk_tokens
    if (
        not cap or cap <= 0 or cap != scheduler.chunked_prefill_size
        or adder.chunked_req_limit is not None or scheduler.dynamic_chunk_sizer is not None
        or not scheduler.enable_overlap or scheduler.is_mixed_chunk or scheduler.require_mlp_sync
        or scheduler.page_size != 1 or scheduler.enable_unified_memory or scheduler.enable_hisparse
        or scheduler.disaggregation_mode != DisaggregationMode.NULL or scheduler.dllm_config is not None
        or adder.kv_shard_granule or adder.mamba_chunk_grid != 1 or scheduler.enable_lora
        or not scheduler.spec_algorithm.is_dflash() or worker is None or worker is not scheduler.model_worker
        or not isinstance(prefill, PrefillCudaGraphRunner) or not isinstance(verify, DecodeCudaGraphRunner)
        or not prefill._uses_eager_prefill_tail() or prefill.enable_cp_bcg_capture
        or verify.ragged_verify_mode or verify.enable_pdmux or verify.require_mlp_tp_gather
        or verify.enable_two_batch_overlap or decode.spec_info is None or decode.is_extend_in_batch
        or decode.sampling_info is None or not worker._can_skip_verify_logits(decode, decode.sampling_info)
        or scheduler._reqs_finishing_inflight(decode)
        or type(req.kv.req_pool_idx) is not int or req.kv.req_pool_idx <= 0
        or req.sampling_params.top_k > 1 or req.return_logprob or req.grammar is not None
        or any(r.is_retracted or r.finished() or r.multimodal_inputs is not None
               or r.beam_group is not None for r in (req, *decode.reqs))
    ):
        return None
    width = worker.block_size
    count = len(decode.reqs)
    reserved = count * width
    remaining = len(req.full_untruncated_fill_ids) - req.prefix_len
    if (
        width < 2 or width != verify.captured_req_width or count < 1 or count > verify.max_bs
        or count + 1 > prefill.max_bs or not 0 < reserved < cap or remaining <= cap
        or cap > min(prefill.max_num_tokens, scheduler.max_prefill_tokens, adder.rem_input_tokens)
        or cap not in prefill.capture_num_tokens or (verify.disable_padding and count not in verify.capture_bs)
    ):
        return None
    # Moving rows to the final partial chunk must preserve both its capture bucket
    # and the number of forwards under the configured chunk size.
    last = (remaining - 1) % cap + 1
    if last + reserved > cap:
        return None
    buckets = prefill.capture_num_tokens
    if prefill._pad_to_bucket(last, buckets) != prefill._pad_to_bucket(last + reserved, buckets):
        return None
    if prefill._pad_to_bucket(cap - reserved, buckets) + verify._pad_to_bucket(count, verify.capture_bs) * width < cap:
        return None
    budget = adder.memory_budget
    available = budget.available_chunk_tokens(cap)
    if available is None or available < cap:
        return None
    if budget.fit_chunk(extend_input_len=remaining, max_new_tokens=adder._swa_new_tokens(req), chunk_limit=cap) != cap:
        return None
    return (cap - reserved, cap, remaining, req.kv.req_pool_idx, req.prefix_len, count, width)


def reserve_mixed_continuation(scheduler, decode, req, adder):
    parallel = get_parallel()
    if (parallel.dp_size, parallel.pp_size, parallel.attn_cp_size, parallel.attn_dcp_size) != (1, 1, 1, 1):
        return
    proposal = _continuation_budget(scheduler, decode, req, adder)
    if scheduler.tp_group.world_size > 1:
        # A rank can be short of memory even when its peers could carry the full chunk.
        shape = list(proposal) if proposal is not None else [-1] * 7
        with torch.inference_mode(False):
            vote = torch.tensor(shape + [-n for n in shape], device="cpu", dtype=torch.int64)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=scheduler.tp_group.cpu_group)
        result = vote.tolist()
        if result[0] < 0 or result[:7] != [-n for n in result[7:]]:
            return
    if proposal is not None:
        # Only this iteration's prompt budget changes. The mixed admission and allocator
        # still see the complete configured budget and validate both request roles.
        adder.rem_chunk_tokens = proposal[0]


def admit_mixed_dflash(scheduler, prompt, decode, chunk_budget):
    parallel = get_parallel()
    if (parallel.dp_size, parallel.pp_size, parallel.attn_cp_size, parallel.attn_dcp_size) != (1, 1, 1, 1):
        return False
    local = _candidate_geometry(scheduler, prompt, decode, chunk_budget)
    group = scheduler.tp_group
    if group.world_size == 1:
        return local is not None
    tag = [-1] * 4 if local is None else local
    vote = torch.tensor(tag + [-value for value in tag], device="cpu", dtype=torch.int64)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group.cpu_group)
    extrema = vote.tolist()
    return extrema[0] >= 0 and extrema[:4] == [-value for value in extrema[4:]]


def build_mixed_dflash_batch(prompt, decode, width):
    # The outer batch owns scheduler iteration, future indices and counters.
    # Real model inputs and exact prefix positions resolve on the original roles.
    outer = copy(prompt)
    outer.sampling_info = SamplingBatchInfo.from_schedule_batch(outer, outer.model_config.vocab_size)
    outer.merge_batch(decode)
    outer.forward_mode = ForwardMode.MIXED
    outer.input_ids = None
    outer.decoding_reqs = decode.reqs
    outer.prefix_lens = [*prompt.prefix_lens, *(req.kv.kv_committed_len for req in decode.reqs)]
    outer.extend_lens = [*prompt.extend_lens, *([width] * len(decode.reqs))]
    outer.extend_num_tokens = sum(outer.extend_lens)
    outer.extend_logprob_start_lens = [*prompt.extend_logprob_start_lens, *([width - 1] * len(decode.reqs))]
    outer.mixed_dflash_roles = (prompt, decode)
    return outer
