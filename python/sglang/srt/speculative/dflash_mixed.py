# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Mixed DFLASH"""

import copy
import logging

import torch

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

logger = logging.getLogger(__name__)
MAX_RIDE_TOKENS = 512


def can_mix(sched, prefill, running):
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("ltm") or not allowed("ride") and (prefill.chunked_req is not None or not all(prefill.prefix_lens)
                                or sum(prefill.extend_lens) > 2048
                                or any(getattr(r, "inflight_middle_chunks", 0) for r in prefill.reqs)):
        return False
    parallel = get_parallel()
    worker = sched.model_worker
    runner = sched.tp_worker.model_runner
    if (
        not sched.spec_algorithm.is_dflash()
        or running.is_empty()
        or not sched.enable_overlap
        or worker.block_size <= 1
        or not str(sched.device).startswith("cuda")
        or parallel.attn_dp_enabled
        or (parallel.pp_size, parallel.attn_cp_size) != (1, 1)
        or get_exec().overlap.enable_two_batch_overlap
        or getattr(sched, "enable_unified_memory", False)
        or getattr(sched, "enable_pdmux", False)
        or getattr(sched, "enable_hisparse", False)
        or sched.disaggregation_mode.value != "null"
        or worker._need_mamba_verify_commit
        or worker.lilicorr is not None
        or runner.lora_manager is not None
        or type(runner.attn_backend).__name__ != "FlashAttentionBackend"
        or runner.prefill_aware_swa
        or runner.model_config.is_encoder_decoder
        or runner.model_config.model_is_mrope
        or runner.ngram_embedding_manager.enabled
        or runner.watermark_state is not None
        or runner.sampling_observer is not None
        or prefill.spec_info is not None
        or prefill.prefill_input_ids_cpu is None
        or prefill.prefill_input_ids_cpu.numel() != sum(prefill.extend_lens)
        or prefill.out_cache_loc.numel() != sum(prefill.extend_lens)
        or not prefill.prefix_lens
        or not 0 < sum(prefill.extend_lens)
        or len(running.reqs) * max(worker.block_size, getattr(worker, "speculative_num_draft_tokens", worker.block_size)) > MAX_RIDE_TOKENS
    ):
        return False
    for batch in (prefill, running):
        sampling = batch.sampling_info
        if (
            batch.return_logprob
            or batch.return_hidden_states
            or batch.has_grammar
            or batch.is_prefill_only
            or batch.input_embeds is not None
            or batch.replace_embeds is not None
            or batch.replace_positions is not None
            or not sampling.is_all_greedy
            or sampling.has_custom_logit_processor
            or sampling.penalizer_orchestrator.is_required
            or batch.beam_tail is not None
            or any(x is not None for x in (batch.multimodal_inputs or ()))
        ):
            return False
        for req in batch.reqs:
            if (batch is running and getattr(req, "inflight_middle_chunks", 0)) or any(getattr(req, name, False) for name in (
                "return_sampling_mask", "return_routed_experts", "return_indexer_topk",
                "lora_id", "beam_group",
            )):
                return False
    return True


def run_mixed(sched, prefill):
    future = sched.future_map
    running = prefill.mixed_peer
    prefill.mixed_peer = None
    with sched.forward_stream_ctx:
        sched.forward_stream.wait_stream(sched.schedule_stream)
        resolve_forward_inputs(prefill, future)
    running.mixed_peer = prefill
    was_cpu = future.needs_cpu_seq_lens
    future.needs_cpu_seq_lens = True
    try:
        decode = sched.run_batch(running)
    finally:
        future.needs_cpu_seq_lens = was_cpu
        running.mixed_peer = None
    result = decode.prefill_result
    decode.prefill_result = None
    result.decode_result = (running.copy(), decode)
    for name in ("forward_iter", "launch_ts", "after_idle_gap"):
        setattr(prefill, name, getattr(running, name))
    sched.processed_tokens_counter += prefill.extend_num_tokens
    with sched.forward_stream_ctx:
        future.publish(prefill.req_pool_indices, result.new_seq_lens)
        sched._relay_forward_payload(prefill, prefill.req_pool_indices, result)
        result.copy_done = sched.device_module.Event()
        sched._copy_result_to_cpu(result, prefill)
    prefill.spec_info = result.next_draft_input
    prefill.spec_info.future_indices = prefill.req_pool_indices
    prefill.input_ids = None
    return result


def forward_mixed_target(worker, running, *, forward_batch, **_):
    verify = forward_batch
    prefill = running.mixed_peer
    width = getattr(verify.spec_info, "draft_token_num", worker.block_size)
    rows = sum(prefill.extend_lens)
    bs = len(running.reqs)
    count = len(prefill.reqs)

    target = worker.target_worker
    runner = target.model_runner
    target.set_hicache_consumer(prefill.hicache_consumer_index)
    view = copy.copy(prefill)
    view.sampling_info = prefill.sampling_info.copy_for_forward()
    extend = ForwardBatch.init_new(
        view, runner, capture_hidden_mode=CaptureHiddenMode.FULL,
        return_hidden_states_before_norm=False,
    )
    fb = copy.copy(extend)
    fb._muse_ltm = True
    fb.batch_size += bs
    for name in ("input_ids", "positions", "req_pool_indices"):
        setattr(fb, name, torch.cat([getattr(extend, name), getattr(verify, name)]))
    fb.req_pool_indices_cpu = torch.cat([prefill.req_pool_indices_cpu, running.req_pool_indices_cpu])
    fb.seq_lens = torch.cat([extend.seq_lens, verify.seq_lens + width])
    fb.seq_lens_cpu = torch.cat([prefill.seq_lens_cpu, running.seq_lens_cpu + width])
    fb.seq_lens_sum = int(fb.seq_lens_cpu.sum())
    fb.orig_seq_lens = fb.seq_lens
    fb.extend_seq_lens_cpu = prefill.extend_lens + [width] * bs
    fb.extend_prefix_lens_cpu = prefill.prefix_lens + running.seq_lens_cpu.tolist()
    for name in ("extend_seq_lens", "extend_prefix_lens"):
        values = getattr(fb, name + "_cpu")
        setattr(fb, name, torch.tensor(values, dtype=torch.int32, device=verify.input_ids.device))
    fb.extend_start_loc = torch.cumsum(fb.extend_seq_lens, 0).int() - fb.extend_seq_lens
    fb.extend_num_tokens = rows + bs * width
    if fb.num_token_non_padded is not None:
        fb.num_token_non_padded = fb.num_token_non_padded.new_full((), rows + bs * width)
    fb.global_num_token_non_padded_cpu = rows + bs * width
    fb.out_cache_loc = torch.cat([prefill.out_cache_loc, verify.kv_loc_plan.virtual_write_ids()])
    runner.kv_index_translator.own_plan(fb).bind(fb, runner.kv_index_translator)

    fb.logits_indices = torch.cat([
        torch.cumsum(fb.extend_seq_lens[:count], dim=0) - 1,
        torch.arange(rows, fb.extend_num_tokens, device=verify.input_ids.device),
    ]).long()
    out = target.forward_batch_generation(
        batch=None, forward_batch=fb, is_verify=True
    )
    logits = out.logits_output
    prompt_logits = copy.copy(logits)
    prompt_logits.next_token_logits = logits.next_token_logits[:count]
    prompt_logits.hidden_states = None

    token_ids = runner.sample(prompt_logits, extend)
    worker._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, token_ids)
    worker._wait_for_fused_hicache_load(prefill)
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=logits.hidden_states[:rows],
        cache_loc=worker._draft_write_ids(fb.kv_loc_plan)[:rows],
        positions=fb.positions[:rows],
        extend_lens=fb.extend_seq_lens[:count],
    )
    prompt_logits.next_token_logits = None
    result = GenerationBatchResult(
        logits_output=prompt_logits, next_token_ids=token_ids,
        new_seq_lens=prefill.seq_lens, can_run_cuda_graph=out.can_run_cuda_graph,
        next_draft_input=worker._make_next_draft_input_prefill(
            bonus_tokens=token_ids, seq_lens=prefill.seq_lens,
        ),
    )

    logits.next_token_logits = logits.next_token_logits[count:]
    logits.hidden_states = logits.hidden_states[rows:rows + bs * width]
    out.prefill_result = result
    out.extra_keep_alive_refs = [fb, extend, prefill]
    cold = sum(n for req, n in zip(prefill.reqs, prefill.extend_lens) if req.cached_tokens * 2 <= len(req.origin_input_ids))
    stats = getattr(worker, "_ltm_stats", (0,) * 5)
    stats = (stats[0] + 1, stats[1] + rows, stats[2] + bs * width, stats[3] + bool(cold), stats[4] + cold)
    worker._ltm_stats = stats
    if stats[0] & (stats[0] - 1) == 0:
        logger.info("MUSE_KERNELS[ltm] ltm=on(mixed=%d,later_rows=%d,verify_kept=%d,cold_rides=%d,cold_rows=%d)", *stats)
    return out
