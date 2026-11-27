# Hopper W4A16 MoE expert GEMMs on NVFP4 weights for prefill-sized batches.
from __future__ import annotations
import torch
from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit
BLOCK_ROWS = 64
@cache_once
def _module():
	return load_jit("nvfp4_w4a16_moe_sm90", cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"], cuda_wrappers=[("sort_routes", "sglang::Nvfp4W4A16MoeSm90::sort_routes"), ("gemm", "sglang::Nvfp4W4A16MoeSm90::gemm"), ("gemm_pulled", "sglang::Nvfp4W4A16MoeSm90::gemm_pulled"), ("prepare_kernels", "sglang::Nvfp4W4A16MoeSm90::prepare_kernels")], extra_cuda_cflags=["-O3"])
_FAILURE: list = []
def compile_module():
	if _FAILURE: raise _FAILURE[0]
	try: _module().prepare_kernels()
	except Exception as err:
		_FAILURE.append(err)
		raise
def max_tokens(top_k, num_experts, hidden_size, intermediate_size):
	limit = (1 << 32) - 1
	by_hidden = limit // (2 * hidden_size)
	max_rows = limit // (2 * intermediate_size) // 4 * 4
	by_mid = (max_rows - (num_experts + 1) * (BLOCK_ROWS - 1)) // top_k
	return max(0, min(by_hidden, by_mid))
@cache_once
def _num_sms(device_index):
	return torch.cuda.get_device_properties(device_index).multi_processor_count
def sort_routes(topk_ids, num_experts):
	numel = topk_ids.numel()
	device = topk_ids.device
	rows = (numel + (num_experts + 1) * (BLOCK_ROWS - 1) + 3) // 4 * 4
	sorted_ids = torch.empty(rows, dtype=torch.int32, device=device)
	expert_ids = torch.empty((rows + BLOCK_ROWS - 1) // BLOCK_ROWS, dtype=torch.int32, device=device)
	tiles = torch.empty_like(expert_ids)
	num_tiles = torch.empty(2, dtype=torch.int32, device=device)
	ctas = max(1, min(_num_sms(device.index or 0), (numel + 511) // 512))
	cta_counts = torch.empty(ctas * num_experts, dtype=torch.int32, device=device)
	_module().sort_routes(topk_ids.view(-1), sorted_ids, expert_ids, tiles, num_tiles, cta_counts, num_experts)
	return sorted_ids, expert_ids, tiles, num_tiles
def moe_gemm(x, w, w_global_scale, sorted_ids, expert_ids, tiles, num_tiles, out, num_valid, topk, swiglu, extra=None, owners=None):
	w = w.view(w.shape[0], -1)
	w_extra, gs_extra = (w, w_global_scale) if extra is None else extra
	_module().gemm(x, w, w_global_scale, w_extra.view(w_extra.shape[0], -1), gs_extra, sorted_ids, expert_ids, tiles, num_tiles, out, num_valid, topk, swiglu, empty_sentinel(x.device, torch.int64) if owners is None else owners[0], 0 if owners is None else owners[1], _num_sms(x.device.index or 0))
def moe_gemm1_pulled(x, w, w_global_scale, sorted_ids, expert_ids, tiles, num_tiles, out, num_valid, topk, ready, extra=None, num_ctas=None):
	w = w.view(w.shape[0], -1)
	w_extra, gs_extra = (w, w_global_scale) if extra is None else extra
	_module().gemm_pulled(x, w, w_global_scale, w_extra.view(w_extra.shape[0], -1), gs_extra, sorted_ids, expert_ids, tiles, num_tiles, out, num_valid, topk, ready, _num_sms(x.device.index or 0) if num_ctas is None else num_ctas)
