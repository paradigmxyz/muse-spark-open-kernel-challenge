from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Callable, Optional

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_flags, get_forward, get_parallel

if TYPE_CHECKING:
	from sglang.srt.managers.schedule_batch import ScheduleBatch
	from sglang.srt.managers.scheduler import Scheduler

LAYER_GROUP = 8

_callback: Optional[Callable[[], None]] = None


def _arm_boundary(callback):
	global _callback
	_callback = callback


def armed():
	return _callback is not None


def boundary(layer_idx, num_layers):
	if (_callback is not None and (layer_idx + 1) % LAYER_GROUP == 0 and layer_idx + 1 < num_layers):
		_callback()


class _DeferredPassRows:
	def __init__(self, recorder):
		self.recorder = recorder
		self.rows = 0

	def on_forward_pass_end(self):
		self.rows += self.recorder.pass_rows
		self.recorder.pass_rows = 0


@contextlib.contextmanager
def nested_forward_scope(model_runner, device=None):
	import torch

	from sglang.kernels.ops.moe import muse_spark_fp4_experts
	from sglang.srt.eplb.expert_distribution import (get_global_expert_distribution_recorder,)
	from sglang.srt.layers import layernorm_sp
	from sglang.srt.model_executor import forward_context

	flags = get_forward()
	saved = {name: getattr(flags, name) for name in flags._DEFAULTS}
	sp_tokens = layernorm_sp.sp_num_tokens()
	backend = forward_context.get_attn_backend()
	metadata = backend.forward_metadata
	counter = getattr(backend.token_to_kv_pool, "layer_transfer_counter", None)
	if counter is not None and counter.consumer_index >= 0:
		counter.wait_until(counter.num_layers - 1)
		counter.set_consumer(-1)
	if device is None:
		device = torch.device("cuda", torch.cuda.current_device())
	muse_spark_fp4_experts.assert_no_aborted_call(device)
	recorder = get_global_expert_distribution_recorder()
	rows = getattr(recorder, "pass_rows", None)
	manager = model_runner.eplb_manager
	deferred = None
	if manager is not None and rows is not None:
		deferred = _DeferredPassRows(recorder)
	model_runner.eplb_manager = deferred
	outer = forward_context.set_forward_context(None)
	for name, default in flags._DEFAULTS.items():
		flags.set(name, default)
	try:
		yield
	finally:
		forward_context.set_forward_context(outer)
		model_runner.eplb_manager = manager
		if rows is not None:
			recorder.pass_rows = rows + (deferred.rows if deferred else 0)
		if counter is not None:
			counter.set_consumer(-1)
		backend.forward_metadata = metadata
		republish = getattr(backend, "_copy_swa_write_loc", None)
		if republish is not None and metadata is not None:
			republish(getattr(metadata, "swa_out_cache_loc", None))
		layernorm_sp.set_sp_num_tokens(sp_tokens)
		for name, value in saved.items():
			flags.set(name, value)


class _LongPass:
	def __init__(self, scheduler: Scheduler, rows, event):
		self.scheduler = scheduler
		self.rows = rows
		self.event = event
		self.slot: Optional[int] = None
		self.last_extend: Optional[ScheduleBatch] = None


_active: Optional[_LongPass] = None


def _graph_rows(s: Scheduler):
	return getattr(s.tp_worker.model_runner.prefill_cuda_graph_runner, "max_num_tokens", None)


def long_pass_live():
	return _active is not None


def _runtime_supports_yield(model_runner):
	from sglang.srt.environ import envs
	from sglang.srt.eplb.expert_distribution import (_ExpertDistributionRecorderNoop, get_global_expert_distribution_recorder)
	from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
	from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
	from sglang.srt.runtime_context import get_observability
	from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

	recorder = get_global_expert_distribution_recorder()
	return (
		isinstance(model_runner.model, MuseSparkTextForCausalLM)
		and type(model_runner.attn_backend) is FlashAttentionBackend
		and getattr(model_runner, "canary_manager", None) is None
		and get_global_experts_capturer() is None
		and (isinstance(recorder, _ExpertDistributionRecorderNoop) or hasattr(recorder, "pass_rows"))
		and not envs.SGLANG_ENABLE_METRICS_DEVICE_TIMER.get()
		and not get_observability().enable_forward_pass_metrics
	)


def _launch_supports_yield(s: Scheduler):
	return (
		_graph_rows(s) is not None
		and bool(get_flags().muse_spark_sm90)
		and s.enable_overlap
		and isinstance(s.chunked_prefill_size, int)
		and s.chunked_prefill_size > 0
		and not s.require_mlp_sync
		and not s.enable_unified_memory
		and not getattr(s.tree_cache, "disable", True)
		and (s.spec_algorithm.is_none() or s.spec_algorithm.is_dflash())
		and not s.enable_priority_scheduling
		and not s.prefill_decode_interval
		and not s.enable_lora
		and _runtime_supports_yield(s.tp_worker.model_runner)
	)


def armable(s: Scheduler, batch):
	if (
		batch.forward_mode != ForwardMode.EXTEND
		or batch.rider is not None
		or batch.decoding_reqs is not None
		or batch.input_embeds is not None
		or batch.return_logprob
	):
		return False
	capable = getattr(s, "_yield_capable", None)
	if capable is None:
		capable = s._yield_capable = _launch_supports_yield(s)
	return capable and batch.extend_num_tokens > _graph_rows(s)


def arm(s: Scheduler):
	global _active
	event = s.device_module.Event()
	event.record(s.forward_stream)
	_active = _LongPass(s, _graph_rows(s), event)
	_arm_boundary(_boundary)


def finish(s: Scheduler):
	global _active
	lp = _active
	if lp is None:
		return False
	_active = None
	_arm_boundary(None)
	_process_results(s)
	_merge_last_extend(s, lp)
	return True


def _boundary():
	lp = _active
	s = lp.scheduler
	if s._engine_paused or s.gracefully_exit:
		return
	_arm_boundary(None)
	if lp.slot is None:
		lp.slot = s.batch_record_ct
	outer_stream = s.forward_stream_ctx.src_prev_stream
	try:
		event = s.device_module.Event()
		event.record(s.forward_stream)
		lp.event, previous = event, lp.event
		previous.synchronize()
		s._apply_war_barrier()
		stream = s.device_module.StreamContext
		with stream(s.schedule_stream):
			_process_results(s)
			s._process_hicache_events(should_retry_storage_prefetch=False)
			_ingest_generate_requests(s)
			batch = None if s._deferred_input_requests else _select(s, lp)
		if batch is not None:
			with (nested_forward_scope(s.tp_worker.model_runner), stream(s.schedule_stream)):
				_launch(s, lp, batch)
	finally:
		s.forward_stream_ctx.src_prev_stream = outer_stream
		_arm_boundary(_boundary)


def _process_results(s: Scheduler):
	while s.result_queue:
		batch, result = s.result_queue.popleft()
		s.process_batch_result(batch, result)


def _nests(req):
	from sglang.srt.managers.io_struct import (BatchTokenizedGenerateReqInput, TokenizedGenerateReqInput)

	return isinstance(req, (TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput)) and all(
		getattr(r, "session_id", None) is None
		and getattr(r, "session_params", None) is None
		for r in getattr(req, "batch", None) or [req]
	)


def _ingest_generate_requests(s: Scheduler):
	pending = s._deferred_input_requests
	local_reqs, p = [], get_parallel()
	if not pending and p.pp_rank == p.attn_tp_rank == p.attn_cp_rank == 0:
		local_reqs = s._poll_timeout_aborts()
	pending.extend(s.request_receiver.recv_requests(local_reqs=local_reqs))
	n = 0
	while n < len(pending) and _nests(pending[n]):
		n += 1
	if n:
		reqs = pending[:n]
		del pending[:n]
		s.process_input_requests(reqs, reap_sessions=False)


def _merge_last_extend(s: Scheduler, lp):
	last, lp.last_extend = lp.last_extend, None
	running = s.running_batch
	if last is not None:
		last.filter_batch()
		if not last.is_empty():
			if running.is_empty():
				running = last
			else:
				running.merge_batch(last)
	bs = running.batch_size()
	running.filter_batch()
	if running.batch_size() < bs:
		running.batch_is_full = False
	s.running_batch = running


def _select(s: Scheduler, lp):
	from sglang.srt.observability.req_time_stats import set_schedule_time_batch

	_merge_last_extend(s, lp)
	chunk, s.chunked_req = s.chunked_req, None
	held = s._last_pass_held_chunk
	mixed, size = s.is_mixed_chunk, s.chunked_prefill_size
	s.is_mixed_chunk = False
	s.chunked_prefill_size = min(size, lp.rows)
	s._pass_yield_whole_only = True
	try:
		batch, s.running_batch = s._get_new_batch_prefill_raw(None, s.running_batch)
	finally:
		s._pass_yield_whole_only = False
		s.chunked_prefill_size = size
		s.is_mixed_chunk = mixed
		s._last_pass_held_chunk = held
		s.chunked_req = chunk
	if batch is not None:
		batch.chunk_yield_pass = False
		set_schedule_time_batch(batch)
	return batch


def _launch(s: Scheduler, lp, batch):
	result = s.run_batch(batch)
	s.batch_record_ct = lp.slot
	s._apply_war_barrier()
	s.result_queue.append((batch.copy(), result))
	if s.is_generation:
		s.launch_batch_sample_if_needed(result, batch)
	lp.last_extend = batch
