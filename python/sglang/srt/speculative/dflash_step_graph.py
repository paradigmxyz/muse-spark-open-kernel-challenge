# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Exact-shape DFlash step capture using the decode runners' original forwards."""

import copy
import logging

import torch

from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.model_executor.runner_utils.pool import graph_pool_capture_scope, graph_pool_replay_scope

logger = logging.getLogger(__name__)
_STATS = {"buckets": 0, "nodes": "?", "calls": 0, "reason": "pending"}


def status_text():
    s = _STATS
    if not s["buckets"]:
        return "off(" + s["reason"] + ")"
    return f"on(buckets={s['buckets']},nodes={s['nodes']},host_reads=0,calls={s['calls']})"


def eligible(w, b, static=True):
    p = get_parallel()
    s = b.sampling_info
    if (not str(w.device).startswith("cuda") or not b.forward_mode.is_decode()
            or b.mixed_peer is not None or b.has_grammar or b.return_logprob
            or b.return_hidden_states or not b.can_run_decode_cuda_graph
            or p.attn_dp_enabled or p.pp_size != 1 or p.attn_cp_size != 1
            or get_exec().overlap.enable_two_batch_overlap or w.use_compact_draft_cache
            or w._need_mamba_verify_commit or w.lilicorr is not None
            or w._selector_sample is not None
            or s is None or not s.is_all_greedy or s.has_custom_logit_processor
            or s.penalizer_orchestrator.is_required or b.beam_tail is not None
            or any(getattr(s, n, None) is not None for n in (
                "logit_bias", "acc_linear_penalties", "grammar_mask"))
            or any(x is not None for x in (b.multimodal_inputs or ()))
            or any(getattr(r, n, False) for r in b.reqs for n in (
                "return_sampling_mask", "return_routed_experts", "return_indexer_topk", "lora_id"))):
        return False
    if not static:
        return True
    if w._draft_sampler is None or not w._use_triton_prepare_block or not w._use_triton_accept_bonus:
        return False
    helper = w._fused_kv_helper
    if not w._use_fused_kv_materialize or helper is None or helper.max_position_hint is None:
        return False
    for runner in (w.target_worker.model_runner, w.draft_model_runner):
        cg = runner.decode_cuda_graph_runner
        if (cg is None or not getattr(cg, "step_forwards", None)
                or len(b.seq_lens) not in cg.capture_bs or cg.enable_pdmux
                or cg.ragged_verify_mode or runner.lora_manager is not None
                or type(cg.backend).__name__ != "FullCudaGraphBackend"
                or type(runner.attn_backend).__name__ != "FlashAttentionBackend"
                or runner.attn_backend.needs_cpu_seq_lens
                or getattr(runner.model_config, "model_is_mrope", False)
                or getattr(runner.model_config, "is_encoder_decoder", False)
                or getattr(runner, "watermark_state", None) is not None
                or getattr(runner, "sampling_observer", None) is not None):
            return False
    group = w._tp_sync._tp_group
    layout = w.draft_parallel_layout
    return ((group.world_size == 1 or group.pynccl_comm is not None)
            and (layout.tp_group is None or layout.tp_group is group))


class StepGraph:
    def __init__(self, w, batch):
        w._ensure_draft_block_buffers(max(w.target_worker.model_runner.decode_cuda_graph_runner.capture_bs))
        w._ensure_accept_bonus_buffers(max(w.target_worker.model_runner.decode_cuda_graph_runner.capture_bs))
        self.batch = copy.copy(batch)
        b = self.batch
        b.req_pool_indices = batch.req_pool_indices.clone()
        b.seq_lens = batch.seq_lens.clone()
        self.draft_input = copy.copy(batch.spec_info)
        self.draft_input.bonus_tokens = batch.spec_info.bonus_tokens.clone()
        bound = w.target_worker.model_runner.model_config.context_len - int(w.block_size)
        b.seq_lens_cpu = torch.full((len(b.seq_lens),), bound, dtype=torch.int64)
        b.seq_lens_sum = bound * len(b.seq_lens)
        self.draft_input.nxt_kv_lens_cpu = b.seq_lens_cpu + int(w.block_size)
        self.draft_input.nxt_kv_lens_sum = int(self.draft_input.nxt_kv_lens_cpu.sum())
        mode = batch.forward_mode
        target = w.target_worker.model_runner.decode_cuda_graph_runner
        draft = w.draft_model_runner.decode_cuda_graph_runner
        self.graph = torch.cuda.CUDAGraph()

        def run():
            b.forward_mode, b.spec_info = mode, self.draft_input
            return w.forward_batch_generation(b)

        original_helper = w._fused_kv_helper
        self.helper = copy.copy(original_helper)
        self.helper._ensure_workspace(len(b.seq_lens) * int(w.block_size), original_helper.flat_kv_weight_t.dtype)
        w._fused_kv_helper = self.helper
        w._pstep_building = True
        target.step_capture = draft.step_capture = True
        try:
            with graph_capture(stream=target.backend._capture_stream) as ctx, torch.cuda.stream(ctx.stream):
                for _ in range(2):
                    run()
                ctx.stream.synchronize()
                with graph_pool_capture_scope(), torch.cuda.graph(self.graph, pool=target.backend._pool, stream=ctx.stream):
                    self.output = run()
                    from sglang.srt.layers.communication.muse_spark_gemm_ag import record_capture_nodes, _CAPTURE_NODES

                    rows = len(b.seq_lens) * int(w.block_size)
                    record_capture_nodes(rows)
                    _STATS["nodes"] = _CAPTURE_NODES.get(rows, "?")
        finally:
            target.step_capture = draft.step_capture = False
            w._pstep_building = False
            w._fused_kv_helper = original_helper

    def replay(self, w, batch, on_publish):
        self.batch.req_pool_indices.copy_(batch.req_pool_indices)
        self.batch.seq_lens.copy_(batch.seq_lens)
        self.draft_input.bonus_tokens.copy_(batch.spec_info.bonus_tokens)
        with graph_pool_replay_scope():
            self.graph.replay()
        batch.out_cache_loc = self.batch.out_cache_loc
        batch.input_ids = self.batch.input_ids
        batch.spec_info = self.batch.spec_info
        batch.forward_mode = self.batch.forward_mode
        out = copy.copy(self.output)
        out.next_token_ids = out.next_token_ids.clone()
        out.accept_lens = out.accept_lens.clone()
        out.new_seq_lens = out.new_seq_lens.clone()
        out.next_draft_input = w._make_next_draft_input_decode(
            bonus_tokens=out.next_draft_input.bonus_tokens.clone(), new_seq_lens=out.new_seq_lens)
        out.logits_output = copy.copy(out.logits_output)
        out.logits_output.next_token_logits = None
        if on_publish is not None:
            on_publish(out.new_seq_lens)
        _STATS["calls"] += 1
        return out


def _vote(group, value):
    if group.world_size == 1:
        return value
    vote = torch.tensor([int(value)], dtype=torch.int32)
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(vote[0])


def try_step(w, batch, on_publish=None):
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("dec") or getattr(w, "_acc_tree", False):
        _STATS["reason"] = "acc-tree" if getattr(w, "_acc_tree", False) else "selftest"
        return None
    if get_parallel().attn_dp_enabled or batch.mixed_peer is not None:
        return None
    w._pstep_stats = _STATS
    cache = getattr(w, "_step_graphs", None)
    if cache is None:
        cache = w._step_graphs = {}
    key = (len(batch.seq_lens), int(w.block_size))
    can = eligible(w, batch, static=cache.get(key) is None)
    if key not in cache:
        group = w._tp_sync._tp_group
        cache[key] = None
        if not _vote(group, can):
            return None
        candidate = None
        try:
            candidate = StepGraph(w, batch)
        except Exception as e:
            _STATS["reason"] = type(e).__name__
            logger.warning("DFlash step capture refused; keeping two-segment path: %s", e)
        if _vote(group, candidate is not None):
            cache[key] = candidate
            _STATS["buckets"] += 1
            logger.info("MUSE_KERNELS[pstep]: pstep=%s", status_text())
    step = cache[key]
    return step.replay(w, batch, on_publish) if can and step is not None else None
