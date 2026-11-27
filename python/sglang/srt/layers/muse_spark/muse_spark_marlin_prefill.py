# Large-batch prefill paths for Muse Spark's routed experts on Hopper.
"""Large-batch prefill paths for Muse Spark's routed experts on Hopper.

Prefills above FUSED_MIN_TOKENS run the NVFP4 experts with a fused W4A16 wgmma kernel on the repacked u8 blocks (dequantized
in registers, Marlin's epilogue rounding, bit-identically); elsewhere or without the repack, Marlin."""
from __future__ import annotations
import functools
import torch
import triton.language as tl
from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as moe_w4a16
from sglang.kernels.ops.moe import nvfp4_w4a16_moe_sm90 as fused_w4a16
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_ep_rebalance as ep_help
from sglang.srt.layers.muse_spark import muse_spark_row_pull as row_pull
from sglang.srt.utils.common import is_cuda, print_info_once
PREFILL_GRAPH_MAX_TOKENS = 2048
FUSED_MIN_TOKENS = moe_w4a16.MAX_TOKENS
def size_k(layer):
	return layer.w13_weight.shape[2] * 128
def prepare(layer):
	layer._fused_w4a16 = False
	if not layer._moe_w4a16: return
	hidden = size_k(layer)
	layer._fused_max_tokens = fused_w4a16.max_tokens(layer.top_k, layer.w13_weight.shape[0], hidden, layer.intermediate_size_per_partition)
	try: fused_w4a16.compile_module()
	except Exception as err:
		print_info_once(f"Muse Spark prefill experts: fused NVFP4 W4A16 expert GEMM unavailable ({err})")
		return
	layer._fused_w4a16 = True
def fused_min_tokens():
	override = envs.SGLANG_MUSE_SPARK_FUSED_W4A16_MIN_TOKENS.get()
	return override if override > 0 else FUSED_MIN_TOKENS
def supported(layer, num_tokens, hidden_states):
	return (layer._fused_w4a16 and fused_min_tokens() < num_tokens <= layer._fused_max_tokens and hidden_states.dtype == torch.bfloat16)
def sort_routes(layer, local_topk_ids):
	help_state = ep_help.take(layer)
	num_experts = layer.w13_weight.shape[0] + (help_state.slots if help_state is not None else 0)
	return help_state, num_experts, fused_w4a16.sort_routes(local_topk_ids, num_experts)
def expert_outputs(layer, hidden_states, local_topk_ids, owners=None, routes=None, work=None):
	num_tokens, size_k = hidden_states.shape
	topk = local_topk_ids.shape[1]
	num_routes = num_tokens * topk
	device = hidden_states.device
	help_state, num_experts, (sorted_ids, expert_ids, tiles, num_tiles) = routes or sort_routes(layer, local_topk_ids)
	w13, w2 = _operands(functools.partial(getattr, layer))
	w13_extra = w2_extra = None
	if help_state is not None: w13_extra, w2_extra = _operands(help_state.replicas.__getitem__)
	mid = torch.empty((sorted_ids.numel(), layer.intermediate_size_per_partition), device=device, dtype=torch.bfloat16)
	gemm = functools.partial(fused_w4a16.moe_gemm, sorted_ids=sorted_ids, expert_ids=expert_ids, tiles=tiles, num_tiles=num_tiles, num_valid=num_routes)
	staged = row_pull.take(hidden_states)
	if staged is None: gemm(hidden_states, *w13, out=mid, topk=topk, swiglu=True, extra=w13_extra)
	else:
		def gemm1(ready_count, num_ctas):
			fused_w4a16.moe_gemm1_pulled(hidden_states, *w13, sorted_ids=sorted_ids, expert_ids=expert_ids, tiles=tiles, num_tiles=num_tiles, out=mid, num_valid=num_routes, topk=topk, ready=ready_count, extra=w13_extra, num_ctas=num_ctas)
		row_pull.gemm1(staged, sorted_ids=sorted_ids, topk_ids=local_topk_ids, num_experts=num_experts, num_valid=num_routes, topk=topk, run=gemm1, work=work)
	if owners is not None:
		gemm(mid, *w2, out=owners[2], topk=0, swiglu=False, extra=w2_extra, owners=owners[:2])
		return owners[2]
	out = torch.empty((num_tokens, topk, size_k), device=device, dtype=torch.bfloat16)
	gemm(mid, *w2, out=out.view(num_routes, size_k), topk=0, swiglu=False, extra=w2_extra)
	return out
def _operands(get):
	return [(get(f"{p}_weight"), get(f"{p}_weight_scale_2").float().reshape(-1)) for p in ("w13", "w2")]
BF16_WEIGHTS_MIN_TOKENS = PREFILL_GRAPH_MAX_TOKENS
MOE_GEMM_CONFIG = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_warps=8, num_stages=4)
def prepare_bf16_weights(layer):
	w13 = layer.gate_up_proj
	layer._bf16_weights_gemm_ready = (is_cuda() and w13.is_cuda and torch.cuda.get_device_capability(w13.device)[0] == 9 and w13.dtype == layer.down_proj.dtype == torch.bfloat16 and w13.is_contiguous())
	if layer._bf16_weights_gemm_ready:
		for w in w13.data: w.copy_(w.view(2, -1, w.shape[1]).transpose(0, 1).reshape(w.shape))
		for n in (2048, 2049):
			bf16_weights_expert_outputs(layer, w13.new_zeros(n, w13.shape[2]), w13.new_full((n, layer.top_k), -1, dtype=torch.int32))
def bf16_weights_supported(layer, hidden_states):
	return hidden_states.shape[0] >= BF16_WEIGHTS_MIN_TOKENS and layer._bf16_weights_gemm_ready
def bf16_weights_expert_outputs(layer, hidden_states, local_topk_ids):
	from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
	from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size
	num_tokens, topk = local_topk_ids.shape
	w13, w2 = layer.gate_up_proj, layer.down_proj
	ids = moe_align_block_size(local_topk_ids, MOE_GEMM_CONFIG["BLOCK_SIZE_M"], w13.shape[0], ignore_invalid_expert=True)
	no_quant = dict.fromkeys(("use_fp8_w8a8", "use_int8_w8a8", "use_int8_w8a16", "use_int4_w4a16", "per_channel_quant"), False)
	mid = hidden_states.new_empty((num_tokens * topk, w2.shape[2]))
	out = hidden_states.new_empty((num_tokens, topk, w2.shape[1]))
	for a, w, c, k, swiglu in ((hidden_states, w13, mid, topk, True), (mid, w2, out, 1, False)):
		invoke_fused_moe_kernel(a, w, None, c, None, None, None, local_topk_ids, local_topk_ids, *ids, False, k, MOE_GEMM_CONFIG, compute_type=tl.bfloat16, b_use_tma=True, fuse_swiglu=swiglu, **no_quant)
	return out
