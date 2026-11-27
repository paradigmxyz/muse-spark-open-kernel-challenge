from __future__ import annotations
import contextlib
import logging
from typing import Optional,Tuple
import torch
from sglang.kernels.ops.communication.muse_spark_all_gather import (
	MAX_TOKENS as GEMM_AG_MAX_TOKENS,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch,ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
	is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_exec,get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
_FA3_SM90_BLOCK_M = 192
STATS = {"forwards": 0}
logger = logging.getLogger(__name__)
def _use_split_bf16_router(num_tokens: int) -> bool:
	from sglang.srt.models.muse_spark import _use_split_bf16_router as use_split
	return use_split(num_tokens)
def batch_refusal(model,forward_batch: ForwardBatch) -> Optional[str]:
	if forward_batch.forward_mode!=ForwardMode.EXTEND:
		return "mode"
	if forward_batch.extend_seq_lens is None:
		return "no extend lens"
	if forward_batch.return_logprob and any(
		extend_len-start_len>0
		for extend_len,start_len in zip(
		forward_batch.extend_seq_lens_cpu,
		forward_batch.extend_logprob_start_lens_cpu,
		)
	):
		return "input logprobs"
	if (
		getattr(forward_batch,"multi_item_delimiter_indices",None) is not None
		or getattr(forward_batch,"token_indices_to_pool",None) is not None
	):
		return "scoring"
	if forward_batch.capture_hidden_mode.is_full() and not model.layers_to_capture:
		return "full hidden capture"
	return None
def static_refusal(model) -> Optional[str]:
	if not envs.SGLANG_MUSE_SPARK_LAST_LAYER_ROWS.get():
		return "disabled"
	if get_exec().features.aux_hidden_state_capture is not None:
		return "aux capture mode"
	if get_global_experts_capturer() is not None:
		return "routed experts capture"
	if is_dp_attention_enabled() or getattr(get_parallel(),"pp_size",1)>1:
		return "dp attention or pp"
	layer = model.layers[-1]
	if len(model.layers)-1 in model.layers_to_capture:
		return "last layer is a tap"
	if layer._fused_ffn_boundary is not None:
		return "fused ffn boundary"
	if layer.is_moe_layer and not _moe_rows_supported(layer.mlp):
		return "moe"
	attn = layer.self_attn
	if attn.attn.is_cross_attention or (
		attn.attn.sliding_window_size is not None and attn.attn.sliding_window_size>=0
	):
		return "not full attention"
	if attn._fused_qk_norm is None:
		return "no fused qk norm"
	return None
def _forward_refusal(model,forward_batch: ForwardBatch,num_tokens: int,num_slots: int):
	refusal = static_refusal(model) or batch_refusal(model,forward_batch)
	if refusal is not None:
		return refusal
	if layernorm_sp.runs_sp(forward_batch.forward_mode) or is_cp_active(forward_batch):
		return "layernorm sp or cp"
	from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
	backend = get_attn_backend()
	if not isinstance(backend,FlashAttentionBackend) or not (
		backend.fa_impl_ver==3
		and not backend.use_mla
		and not backend.fa_skip_kv_cache
		and backend.local_attn_builder is None
	):
		return "attention backend"
	if num_tokens<=max(
		GEMM_AG_MAX_TOKENS,attention_query_rows(model.layers[-1].self_attn.attn)*num_slots
	):
		return "small batch"
	return None
def last_layer_out_rows(
		model,forward_batch: ForwardBatch,num_tokens: int
) -> Optional[Tuple[torch.Tensor,torch.Tensor]]:
	if torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
		return None
	lens = forward_batch.extend_seq_lens
	if lens is None:
		return None
	refusal = _forward_refusal(model,forward_batch,num_tokens,lens.shape[0])
	if refusal is not None:
		return None
	rows = (torch.cumsum(lens,dim=0)-1).clamp_(0,num_tokens-1)
	STATS["forwards"] += 1
	return rows,lens>0
def _moe_rows_supported(moe) -> bool:
	return (
		moe.moe_tp_size==1
		and not moe.use_megamoe
		and moe.sp_dispatcher is None
		and moe.finalize_ar_workspace is None
	)
@contextlib.contextmanager
def fp32_split_k_reductions():
	matmul = torch.backends.cuda.matmul
	previous = matmul.allow_bf16_reduced_precision_reduction
	matmul.allow_bf16_reduced_precision_reduction = False
	try:
		yield
	finally:
		matmul.allow_bf16_reduced_precision_reduction = previous
def attention_query_rows(layer) -> int:
	group = max(1,layer.tp_q_head_num//layer.tp_k_head_num)
	return -(-_FA3_SM90_BLOCK_M//group)
def qk_norm_rope(attn,qkv: torch.Tensor,positions: torch.Tensor):
	return attn._fused_qk_norm(qkv,kv_store=None)
def attention_forward_rows(
		attn,positions,qkv: torch.Tensor,forward_batch: ForwardBatch,rows,valid
) -> torch.Tensor:
	split_sizes = [attn.q_size,attn.kv_size,attn.kv_size,attn.q_size]
	_,_,v,o_gate = qkv.split(split_sizes,dim=-1)
	q,k = qk_norm_rope(attn,qkv,positions)
	n = attention_query_rows(attn.attn)
	offsets = torch.arange(n-1,-1,-1,device=rows.device)
	q_index = (rows[:,None]-offsets[None,:]).clamp_min(0).reshape(-1)
	output = attn.attn(
		q.index_select(0,q_index),k,v,forward_batch,save_kv_cache=True,
		query_rows=n,
	)
	output = torch.where(valid[:,None],output.view(rows.shape[0],n,-1)[:,-1],0)
	output = attn._fused_o_norm_gate(output,o_gate.index_select(0,rows))
	with fp32_split_k_reductions():
		output,_ = attn.o_proj(output)
	return output
def moe_forward_rows(moe,hidden_states,router_input,num_tokens: int) -> torch.Tensor:
	use_split2 = (
		moe.router_in_fp32
		and _use_split_bf16_router(num_tokens)
		and moe.gate.weight.dtype==torch.float32
		and hidden_states.dtype in (torch.bfloat16,torch.float16)
	)
	if not use_split2 and router_input is None:
		router_input = hidden_states.float() if moe.router_in_fp32 else hidden_states
	main_stream = torch.cuda.current_stream()
	side_stream = moe._side_stream()
	side_stream.wait_stream(main_stream)
	if moe.pre_expert_proj is None:
		expert_input = hidden_states
	else:
		expert_input = bf16_gemm_dispatch(hidden_states,moe.pre_expert_proj.weight,None)
	with torch.cuda.stream(side_stream):
		router_logits = (
		moe.gate.forward_split2(hidden_states)
		if use_split2
		else moe.gate(router_input)
		)
		topk_scores,topk_ids,packed_topk_ids = moe._routing_op()(
			None,router_logits,moe.top_k,True,want_packed=True
		)
	main_stream.wait_stream(side_stream)
	if not torch.cuda.is_current_stream_capturing():
		for tensor in (topk_scores,topk_ids,packed_topk_ids):
			if tensor is not None:
				tensor.record_stream(main_stream)
	if moe.pre_expert_norm is not None:
		expert_input = moe.pre_expert_norm(expert_input)
	output = moe.experts(
		expert_input,
		topk_scores,
		topk_ids,
		moe.experts.post_expert_norm,
		packed_topk_ids=packed_topk_ids,
		ar_workspace=None,
	)
	if moe.tp_size>1:
		output = tensor_model_parallel_all_reduce(output)
	if moe.post_expert_proj is not None:
		output = bf16_gemm_dispatch(output,moe.post_expert_proj.weight,None)
	return output
def _tail_rows(layer,stream_rows,attn_output,num_tokens: int) -> torch.Tensor:
	router_dtype = layer._router_dtype
	if router_dtype is not None and _use_split_bf16_router(num_tokens):
		router_dtype = None
	ffn_input,stream_rows,router_input = layer._fused_attn_boundary(
		stream_rows,attn_output,branch_dtype=layer.operator_dtype,router_dtype=router_dtype
	)
	with fp32_split_k_reductions():
		if layer.is_moe_layer:
			ffn_output = moe_forward_rows(layer.mlp,ffn_input,router_input,num_tokens)
		else:
			ffn_output = layer.mlp(ffn_input)
	return layer.post_feedforward_residual_gate(
		stream_rows,layer.post_feedforward_layernorm(ffn_output)
	)
def _final_hidden(model,stream_rows,out_rows,num_tokens: int) -> torch.Tensor:
	rows,valid = out_rows
	hidden_rows = model.norm(stream_rows.to(model.operator_dtype)).to(model.operator_dtype)
	hidden = hidden_rows.new_zeros((num_tokens+1,hidden_rows.shape[1]))
	hidden.index_copy_(0,torch.where(valid,rows,num_tokens),hidden_rows)
	return hidden[:num_tokens]
SP_STREAM_ROWS = True
def own_rows_sum(stream,rows):
	from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
	from sglang.srt.distributed import tensor_model_parallel_all_reduce
	n = stream.shape[0]
	local = rows-get_tensor_model_parallel_rank()*n
	mine = (local>=0)&(local<n)
	part = torch.where(mine[:,None],stream.index_select(0,local.clamp(0,n-1)),0.0)
	return tensor_model_parallel_all_reduce(part)
def forward_last_layer(model,layer,positions,stream,attn_input,forward_batch,out_rows,stream_rows=None):
	rows,valid = out_rows
	num_tokens = attn_input.shape[0]
	qkv,_ = layer.self_attn.qkv_proj(attn_input)
	attn_output = attention_forward_rows(layer.self_attn,positions,qkv,forward_batch,rows,valid)
	stream_rows = _tail_rows(layer,stream.index_select(0,rows) if stream_rows is None else stream_rows,attn_output,
		num_tokens)
	return _final_hidden(model,stream_rows,out_rows,num_tokens)
