from __future__ import annotations
import functools
import torch
from sglang.kernels.ops.attention import muse_spark_attention as verify_attn
from sglang.kernels.ops.communication import sp_collective
from sglang.kernels.ops.communication.muse_spark_all_gather import HOPPER_PROJECTION_MAX_TOKENS
from sglang.kernels.ops.gemm import muse_spark_router_splitk
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import moe_rows
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication.muse_spark_gemm_ag import reserve_projection_workspace
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.muse_spark import muse_spark_ep as muse_ep
from sglang.srt.layers.muse_spark import muse_spark_experts as moe_w4a16
from sglang.srt.layers.muse_spark import muse_spark_sp_dispatch as muse_sp_dispatch
from sglang.srt.layers.muse_spark import muse_spark_tp_gemm_ar as muse_tp_gemm_ar
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph
from sglang.srt.model_executor.forward_context import get_attn_backend, get_forward_context, has_forward_context
from sglang.srt.runtime_context import get_disagg, get_forward, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.common import is_cuda


def _ms():
	from sglang.srt.models import muse_spark

	return muse_spark


def _real_row_bound():
	if not has_forward_context() or (get_bound := get_forward_context().moe_num_token_non_padded) is None:
		return None
	bound = get_bound()
	return bound.view(1) if bound is not None and bound.dtype == torch.int32 and bound.numel() == 1 else None


@functools.lru_cache(maxsize=1)
def _hopper():
	return is_cuda() and torch.cuda.get_device_capability()[0] == 9


def _pre_expert_rms_norm(norm, x):
	w = norm._get_effective_weight()
	if not x.shape[0] or w.dtype != x.dtype:
		return norm(x)
	from sglang.kernels.ops.layernorm.norm import rmsnorm

	out = torch.empty_like(x)
	rmsnorm(x, w, out, norm.eps)
	return out


def _sp_norm_rows(norm, x):
	c = muse_sp_dispatch._comm
	if (
		norm is None
		or c is None
		or c.rows is None
		or torch.cuda.is_current_stream_capturing()
		or not x.is_contiguous()
		or x.shape[0] > c.shard
		or x.shape[1] != muse_sp_dispatch.HIDDEN
		or x.dtype != torch.bfloat16
		or (w := norm._get_effective_weight()).dtype != torch.bfloat16
	):
		return None
	moe_rows().moe_norm(x, w, out := c.symm[: len(x)], norm.eps)
	return out


def _split2_fused(router, x):
	(m, k), n, c = x.shape, router.weight.shape[0], 8
	if m > 1024:
		return None
	if (logits := muse_spark_router_splitk.router_splitk(x, router._split2_hilo)) is not None:
		return logits
	prod = torch.bmm(x.view(m, c, k // c).transpose(0, 1), router._split2_hilo.view(c, k // c, 2 * n), out_dtype=torch.float32)
	return prod.view(c, m, 2, n).sum((0, 2))


_PREFILL_QK_NORM_LAYOUT = (16, 2, 64)


@functools.lru_cache(maxsize=None)
def _prefill_qk_norm_module(rope):
	from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args

	args = make_cpp_args(rope, is_arch_support_pdl())
	return load_jit(
		"muse_spark_prefill_qk_norm_rope_store",
		*args,
		cuda_files=["muse_spark_prefill/qk_norm_rope_store.cuh"],
		cuda_wrappers=[("run", f"sglang::muse_spark_prefill_qk_norm_rope_store<{args}>")],
	)


def _prefill_qk_norm(qkv, positions, cos_sin_cache, kv_store, eps):
	k_cache, v_cache, cache_loc = kv_store
	num_q, num_kv, head_dim = _PREFILL_QK_NORM_LAYOUT
	q_out = torch.empty((qkv.shape[0], num_q * head_dim), dtype=torch.float8_e4m3fn, device=qkv.device)
	k_out = torch.empty((qkv.shape[0], num_kv * head_dim), dtype=torch.bfloat16, device=qkv.device)
	cache_loc = cache_loc.to(torch.int64).contiguous()
	rope = positions is not None
	_prefill_qk_norm_module(rope).run(
		qkv,
		positions.to(torch.int64).contiguous() if rope else cache_loc,
		cos_sin_cache.contiguous() if rope else qkv,
		cache_loc,
		q_out,
		k_out,
		k_cache,
		v_cache,
		float(eps),
	)
	return q_out, k_out


def _install_sp_gathered_o_proj(layers):
	tp_group = get_parallel().tp_group
	if not layernorm_sp.layernorm_sp_enabled() or not layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED or tp_group.world_size == 1 or not _hopper():
		return
	from sglang.kernels.ops.communication.sp_gathered_o_proj import SpGatheredOProj, SymmBuffersRefused
	from sglang.srt.runtime_context import max_prefill_buffer_tokens

	try:
		op = SpGatheredOProj(
			weights=[layer.self_attn.o_proj.weight for layer in layers],
			group=tp_group.device_group,
			cpu_group=tp_group.cpu_group,
			max_tokens=max(max_prefill_buffer_tokens(), _SP_FUSED_MIN_TOKENS),
		)
	except SymmBuffersRefused:
		torch.cuda.empty_cache()
		return
	for layer in layers:
		layer.self_attn.sp_gathered_o_proj, layer.self_attn.sp_gathered_o_proj_for = op, layer.self_attn.o_proj
		if isinstance(layer.mlp, _MoEExt):
			layer.mlp.sp_gathered_o_proj = op


def _marlin_experts(moe):
	return isinstance(moe.experts, MuseSpark1xFp4Experts) and moe.experts.use_marlin


_SP_FUSED_MIN_TOKENS = 8192


def _fp32_input_norm(layer, stream):
	norm = layer.input_layernorm
	weight = norm._get_effective_weight()
	if weight.dtype == torch.float32:
		return None
	if getattr(layer, "_input_norm_w32", None) is None:
		layer._input_norm_w32 = weight.float()
	return torch.nn.functional.rms_norm(stream, (norm.hidden_size,), layer._input_norm_w32, norm.eps).to(layer.operator_dtype)


_NO_ROWS = torch.empty(0, dtype=torch.int64)


class _AttentionExt:
	sp_gathered_o_proj = o_proj_out = None
	kv_only = _verify_attention = prefill_qk_norm_available = False

	def _skip_layer(self, gathered_o_proj):
		if gathered_o_proj is not None:
			gathered_o_proj.skip(self.layer_idx)

	def _tp_gemm_ar(self, output, forward_batch):
		if self.o_proj_out is not None:
			return torch.mm(output, self.o_proj.weight.t(), out=self.o_proj_out)
		verify = forward_batch.forward_mode.is_target_verify()
		fused = (muse_tp_gemm_ar.select_verify if verify else muse_tp_gemm_ar.select)(self.o_proj, output)
		return None if fused is None else fused(output, self.o_proj.weight)

	def _fa_fused_kv_store(self, backend, forward_batch):
		mode = forward_batch.forward_mode
		capturing = torch.cuda.is_current_stream_capturing()
		if not (
			mode.is_decode()
			or mode.is_target_verify()
			or (get_forward().sp_active and not capturing)
			or (capturing and mode.is_extend_or_draft_extend_or_mixed() and is_in_breakable_cuda_graph() and backend.prefill_graph_write_locs_stable())
		):
			return None
		buffers = backend.get_fused_kv_write_buffers(self.attn, forward_batch, allow_fp8=True)
		if buffers is None:
			return None
		k_cache, v_cache, cache_loc = buffers
		return k_cache.view(k_cache.shape[0], -1), v_cache.view(v_cache.shape[0], -1), cache_loc

	def _qk_norm(self, qkv, positions, v, kv_store, forward_batch):
		verify_inputs = self._verify_attention_inputs(qkv, forward_batch, kv_store) if self._verify_attention and kv_store is not None else None
		norm = self._fused_qk_norm
		norm.skip_k_out = skip_kv = kv_store is not None and isinstance(get_attn_backend(), FlashAttentionBackend)
		norm.early_pdl_trigger = verify_inputs is not None and verify_attn.early_release(forward_batch.batch_size)
		cos_sin = self.rotary_emb.cos_sin_cache if positions is not None else None
		if (
			self.prefill_qk_norm_available
			and kv_store is not None
			and get_forward().sp_active
			and qkv.stride(1) == 1
			and qkv.stride(0) % 8 == 0
			and qkv.data_ptr() % 16 == 0
		):
			q, k = _prefill_qk_norm(qkv, positions, cos_sin, kv_store, self.norm_eps)
		else:
			q, k = norm(qkv, positions, cos_sin, kv_store=kv_store)
		norm.early_pdl_trigger = False
		return (q, None, None, verify_inputs) if skip_kv else (q, k, v, verify_inputs)

	def _verify_attention_inputs(self, qkv, forward_batch, kv_store):
		if not (forward_batch.forward_mode.is_target_verify() and qkv.shape[0] == forward_batch.batch_size * verify_attn.VERIFY_TOKENS):
			return None
		backend = get_attn_backend()
		metadata, window = backend.forward_metadata, max(self.attn.sliding_window_size, 0)
		page_table = metadata.swa_page_table if window and backend.use_sliding_window_kv_pool else metadata.page_table
		if page_table is None or not verify_attn.plannable(metadata.cache_seqlens_int32.shape[0], page_table.shape[1], window, qkv.device):
			return None
		return (page_table, *backend.get_paged_mha_kv_cache(self.attn), window)

	def _verify_attention_out(self, q, qkv, forward_batch, inputs):
		page_table, k_cache, v_cache, window = inputs
		backend = get_attn_backend()
		return verify_attn.verify_attention(
			q8=q,
			qkv=qkv,
			cache_seqlens=backend.forward_metadata.cache_seqlens_int32,
			page_table=page_table,
			k_cache=k_cache,
			v_cache=v_cache,
			sm_scale=self.attn.scaling,
			window=window,
			max_context=backend.max_context_len,
			early=verify_attn.early_release(forward_batch.batch_size),
		)

	def _select_gathered_o_proj(self):
		op = self.sp_gathered_o_proj
		if (
			op is None
			or self.o_proj is not self.sp_gathered_o_proj_for
			or not get_forward().sp_active
			or torch.cuda.is_current_stream_capturing()
			or not self.o_proj.input_size // 2 <= layernorm_sp.sp_num_tokens() <= op.max_rows
		):
			return None
		op.prefetch(self.layer_idx)
		return op


class _MoEExt:
	read_rows = sp_gathered_o_proj = None
	sp_replicated_routing = unpool_local = False

	def _reserve_hopper_projection(self):
		if self.pre_expert_proj is not None and self.tp_size == 8 and _hopper():
			reserve_projection_workspace(
				get_parallel().tp_group.ca_comm, max(self.expert_hidden_size, self.hidden_size), max_tokens=HOPPER_PROJECTION_MAX_TOKENS
			)

	def _forward_moe_ar(self, hidden_states, router_input, forward_batch):
		if forward_batch is not None and forward_batch.forward_mode.is_target_verify():
			return None
		moe_ar = muse_tp_gemm_ar.select_moe(self, hidden_states)
		if moe_ar is None:
			return None
		target = self.experts._finalize_out = moe_ar.rows(hidden_states.shape[0], self.expert_hidden_size)
		output = self._forward_experts(hidden_states, router_input)
		self.experts._finalize_out = None
		return self._reduce_and_unpool(moe_ar.all_reduce_rows(output, target), already_reduced=True)

	def _count_routes(self, topk_ids, side_stream, main_stream):
		with torch.cuda.stream(side_stream):
			muse_ep.count(self.experts, topk_ids)
		if main_stream is not None:
			main_stream.wait_stream(side_stream)

	@property
	def skips_unread_rows(self):
		return isinstance(self.experts, MuseSpark1xBf16Experts) and self.experts.use_triton

	def _ids_of_read_rows(self, topk_ids):
		rows = self.read_rows
		if rows is None or not self.skips_unread_rows:
			return topk_ids
		routed = torch.full_like(topk_ids, -1)
		routed[rows] = topk_ids[rows]
		return routed

	def _forward_sp_replicated_routing(self, expert_input, topk_scores, topk_ids):
		num_tokens = layernorm_sp.sp_num_tokens()
		if _marlin_experts(self) and muse_sp_dispatch.armed(self.experts, num_tokens, expert_input, self.experts.post_expert_norm):
			return muse_sp_dispatch.forward(self.experts, expert_input, topk_scores, topk_ids, num_tokens, o_proj=self.sp_gathered_o_proj)
		gathered, scores, ids = layernorm_sp.sp_exit_gather_many((expert_input, topk_scores, topk_ids), num_tokens=num_tokens)
		if self.sp_gathered_o_proj is not None:
			self.sp_gathered_o_proj.issue_pending()
		ids, kwargs = self._ids_of_read_rows(ids), {}
		if _marlin_experts(self):
			muse_ep.count(self.experts, ids)
			if (helped := muse_ep.plan_ids(self.experts, ids)) is not None:
				ids, kwargs = helped, {"ids_local": True}
		partial = self.experts(gathered, scores, ids, self.experts.post_expert_norm, **kwargs)
		ca = get_parallel().tp_group.ca_comm
		if ca is not None and not ca.disabled and ca.should_custom_ar(partial):
			return layernorm_sp.sp_entry_scatter(tensor_model_parallel_all_reduce(partial))
		return layernorm_sp.sp_reduce_scatter(partial)


class _ModelExt:
	_sharded = None

	def _ext_setup(self, config):
		from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
		from sglang.srt.runtime_context import get_exec, get_flags

		par, moes = get_parallel(), [layer.mlp for layer in self.layers if layer.is_moe_layer]
		comm, nvfp4 = par.tp_group.ca_comm, [m for m in moes if m.nvfp4_checkpoint]
		ca = isinstance(comm, CustomAllReduceV2) and not comm.disabled
		if self._finalize_ar_workspace is None and _hopper() and nvfp4 and par.tp_size == 8 and ca:
			self._finalize_ar_workspace = moe_w4a16.HopperMoePushWorkspace(comm)
			for m in nvfp4:
				m.set_finalize_ar_workspace(self._finalize_ar_workspace)
		if layernorm_sp.layernorm_sp_enabled():
			marlin = any(map(_marlin_experts, moes))
			if marlin:
				ca_tokens = comm.max_size // (2 * config.hidden_size) if ca else 0
				prefill = get_exec().graph.cuda_graph_config.prefill
				graph = prefill.backend != "disabled" and (prefill.backend != "breakable" or not ca_tokens)
				get_flags().sp.min_tokens = max(ca_tokens, (max(prefill.bs) if prefill.bs else prefill.max_bs or 0) if graph else 0) + 1
			for layer in self.layers:
				for linear in [layer.self_attn.qkv_proj, layer.self_attn.o_proj] + (
					[] if layer.is_moe_layer else [layer.mlp.gate_up_proj, layer.mlp.down_proj]
				):
					linear._sp_use_cutlass, linear._sp_fused_min_tokens = False, _SP_FUSED_MIN_TOKENS
			for m in moes:
				m.sp_replicated_routing = marlin
		last = self.layers[-1]
		last._ffn_pre_norm_dtype = self.operator_dtype
		last._fused_ffn_boundary = _ms()._fused_norm_boundary(last.post_feedforward_layernorm, last.post_feedforward_residual_gate, self.norm)

	def _forward_sharded(self, positions, stream, attn_input, forward_batch):
		mod, op, m, last = self._sharded, muse_tp_gemm_ar._OP, stream.shape[0], self.layers[-1]
		if mod is None or not 192 <= m <= 256 or m % 8 or not forward_batch.forward_mode.is_cuda_graph():
			return None
		comm, n, rows = get_parallel().tp_group.ca_comm, m // 8, op.buf[: 3 * 256 * op.width].view(3, 256, op.width)

		def boundary(f, branch, stream, region, pre_bf16=False, *, post_eps, pre_eps, post_weight, pre_weight, alpha, beta, **_):
			new = torch.empty_like(stream)
			f(comm.obj, branch, stream, new, post_weight, pre_weight, alpha, beta, post_eps, pre_eps, pre_bf16, op.mc)
			return rows[region, :m], new

		stream, aux = stream[comm.rank * n : (comm.rank + 1) * n], []
		for i, layer in enumerate(self.layers):
			layer.self_attn.o_proj_out, layer.mlp.unpool_local = rows[0, :m], True
			partial = layer.self_attn(positions, attn_input, forward_batch)
			ffn_input, stream = boundary(mod.rs, partial, stream, 1, **layer._fused_attn_boundary.jit_kernel_kwargs())
			ffn_slice = layer.mlp(ffn_input, None, forward_batch)
			layer.self_attn.o_proj_out, layer.mlp.unpool_local = None, False
			attn_input, stream = boundary(mod.a2a, ffn_slice, stream, 2, layer is last, **layer._fused_ffn_boundary.jit_kernel_kwargs())
			if i in self.layers_to_capture:
				aux.append(rows.new_empty(m, op.width))
				sp_collective._jit_module(8).all_gather(comm.obj, stream.to(torch.bfloat16).view(-1), aux[-1].view(-1), comm.config.num_push_blocks - 1, 512)
		return (attn_input, aux) if aux else attn_input

	def set_final_layer_read_rows(self, read_rows):
		kv_only = self.layers[-1].self_attn.kv_only = read_rows is not None and read_rows.numel() == 0
		if not self.layers[-1].is_moe_layer or not self.layers[-1].mlp.skips_unread_rows:
			return
		self.layers[-1].mlp.read_rows = None if kv_only else read_rows


class _CausalLMExt:
	stable_prefill_swa_write_locations = True
	aux_projector = None

	def _post_load(self):
		layers = self.model.language_model.layers
		_install_sp_gathered_o_proj(layers)
		muse_tp_gemm_ar.install(layers)
		if not _hopper():
			return
		lm, par, op = self.model.language_model, get_parallel(), muse_tp_gemm_ar._OP
		if (
			op is not None
			and par.tp_size == par.attn_tp_size
			and min(par.tp_group.ca_comm.max_push_size * 8, par.tp_group.ca_comm.max_pull_size) >= 256 * op.width * 2
			and all(layer.is_moe_layer and layer.mlp.post_expert_proj is not None for layer in lm.layers)
		):
			from sglang.kernels.jit.utils import load_jit, make_cpp_args

			args = make_cpp_args(op.width, 512)
			run = f"&sglang::MuseSparkSharded<{args}>::run"
			wrappers = [("rs", f"{run}<false>"), ("a2a", f"{run}<true>")]
			lm._sharded = load_jit("muse_spark_sharded", *args, cuda_files=["muse_spark/sharded_boundary.cuh"], cuda_wrappers=wrappers)
			sp_collective._jit_module(8)
		from sglang.kernels.ops.layernorm.norm import rmsnorm

		device = torch.device("cuda", torch.cuda.current_device())
		for size in {layer.mlp.pre_expert_norm.hidden_size for layer in layers if getattr(layer.mlp, "pre_expert_norm", None) is not None}:
			x = torch.zeros(8, size, dtype=torch.bfloat16, device=device)
			rmsnorm(x, torch.ones_like(x[0]), torch.empty_like(x), 1e-6)
		moe_rows()
		gate = next((layer.mlp.gate for layer in layers if layer.is_moe_layer), None)
		if gate is not None and not get_disagg().enable_pdmux:
			muse_spark_router_splitk.prepare(gate.weight.shape[1], gate.weight.shape[0], device)
		for layer in layers:
			attn = layer.self_attn
			heads = (attn.num_heads, attn.num_kv_heads, attn.head_dim)
			attn._verify_attention = (
				attn.use_o_gate
				and attn.use_o_norm
				and attn.norm_eps == verify_attn.NORM_EPS
				and heads == (verify_attn.NUM_Q_HEADS, verify_attn.NUM_KV_HEADS, verify_attn.HEAD_DIM)
			)
			if attn._fused_qk_norm is not None:
				attn._fused_qk_norm.store_block_m_cap = 16
				attn.prefill_qk_norm_available = heads == _PREFILL_QK_NORM_LAYOUT
				for rope in (True, False) if attn.prefill_qk_norm_available else ():
					_prefill_qk_norm_module(rope)

	def _final_layer_read_rows(self, forward_batch, num_tokens):
		if num_tokens <= 1 or torch.cuda.is_current_stream_capturing():
			return None
		rows = self.logits_processor.hidden_rows_read(forward_batch, has_aux_hidden_states=self.capture_aux_hidden_states)
		lm = self.model.language_model
		if rows is None or len(lm.layers) - 1 in lm.layers_to_capture or get_global_experts_capturer() is not None:
			return None
		fb, sampling = forward_batch, forward_batch.sampling_info
		if (
			not fb.contains_last_prefill_chunk
			and not fb.return_logprob
			and fb.logits_select_index is None
			and fb.batch_size == 1
			and fb.forward_mode.name == "EXTEND"
			and not (sampling is not None and sampling.has_custom_logit_processor)
		):
			return _NO_ROWS
		if not 0 < rows.numel() < num_tokens:
			return None
		return rows.to(torch.int64)
