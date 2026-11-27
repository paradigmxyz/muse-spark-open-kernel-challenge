from __future__ import annotations
import torch
from sglang.kernels.jit.utils import cache_once, empty_sentinel, load_jit
from types import SimpleNamespace
from typing import NamedTuple, Optional, TYPE_CHECKING
if TYPE_CHECKING:
	from tvm_ffi.module import Module
GROUP_ROWS = 256
SLAB_ROWS = 16
CHUNK_K = 64
BLOCK_K = 16
_CODE_BITS = ((15, 8, 7, 6), (31, 24, 23, 22), (18, 11, 10, 9), (2, 27, 26, 25), (21, 14, 13, 12), (5, 30, 29, 28), (3, 1, 0, 4), (19, 17, 16, 20))
def nvfp4_moe_sm90_layout_supported(*, num_rows, size_k, group_size):
	return group_size == BLOCK_K and num_rows % GROUP_ROWS == 0 and size_k % (2 * CHUNK_K) == 0
def block_scales_are_positive_normal(scales):
	b = scales.view(torch.uint8)
	exponent = (b >> 3) & 0xF
	return bool(((exponent != 0) & (b < 0x7F)).all())
def _slab_row_order(num_rows, gated, device):
	rows = torch.arange(num_rows, device=device)
	if not gated:
		return rows
	inter = num_rows // 2
	slab, r = rows // SLAB_ROWS, rows % SLAB_ROWS
	return torch.where(r < 8, 8 * slab + r, inter + 8 * slab + r - 8)
def repack_nvfp4_codes(codes, *, gated):
	num_experts, num_rows, half_k = codes.shape
	size_k = 2 * half_k
	order = _slab_row_order(num_rows, gated, codes.device)
	nib = codes.index_select(1, order)
	nib = torch.stack((nib & 0xF, nib >> 4), dim=-1).to(torch.int32)
	nib = nib.view(num_experts, num_rows // GROUP_ROWS, 16, 2, 8, size_k // CHUNK_K, 4, 2, 4, 2)
	words = torch.zeros((num_experts, num_rows // GROUP_ROWS, size_k // CHUNK_K, 16, 8, 4, 4), dtype=torch.int32, device=codes.device)
	for half in range(2):
		for k_half in range(2):
			for elem in range(2):
				code = nib[:, :, :, half, :, :, :, k_half, :, elem].permute(0, 1, 4, 2, 3, 6, 5)
				bits = _CODE_BITS[2 * (half + 2 * k_half) + elem]
				for b, pos in zip((3, 2, 1, 0), bits):
					words |= ((code >> b) & 1) << pos
	return words.view(torch.uint8).reshape(num_experts, num_rows, half_k)
def repack_nvfp4_block_scales(scales, *, gated):
	num_experts, num_rows, num_blocks = scales.shape
	order = _slab_row_order(num_rows, gated, scales.device)
	s = scales.view(torch.uint8).index_select(1, order)
	s = s.view(num_experts, num_rows // GROUP_ROWS, 16, 2, 8, num_blocks // 4, 4)
	s = s.permute(0, 1, 5, 2, 4, 6, 3)
	return s.contiguous().view(scales.dtype).reshape(num_experts, num_rows, num_blocks)
_STAGES = {16: 16, 32: 12, 64: 8, 128: 6}
_MAX_CALL_TOKENS = 16384
_LIST_MAX_ROUTES = 8192
@cache_once
def _wgmma_module():
	wrappers = [("sort", "nvfp4_moe_wgmma_sort"), ("window", "nvfp4_moe_wgmma_window")]
	for block_n, stages in _STAGES.items():
		for name, gate_up in (("gate_up", "true"), ("down", "false")):
			half = "true" if block_n in (32, 64) else "false"
			cl = ", 2" if block_n == 128 else ""
			wrappers.append((f"{name}_{block_n}", f"nvfp4_moe_wgmma_gemm<{block_n}, {stages}, {gate_up}, {half}{cl}>"))
	return load_jit(
		"nvfp4_moe_sm90_wgmma",
		cuda_files=["gemm/nvfp4_moe_sm90/moe_wgmma.cuh"],
		cuda_wrappers=wrappers,
		extra_cuda_cflags=["--use_fast_math"],
	)
class BorrowedExperts(NamedTuple):
	w13_codes: torch.Tensor
	w13_scales: torch.Tensor
	w13_global_scale: torch.Tensor
	w2_codes: torch.Tensor
	w2_scales: torch.Tensor
	w2_global_scale: torch.Tensor
	owner_tags: Optional[torch.Tensor] = None
	pull: Optional[torch.Tensor] = None
	pull_done: Optional[torch.Tensor] = None
def build_wgmma_kernels():
	_wgmma_module()
@cache_once
def _num_sms(device_index):
	return torch.cuda.get_device_properties(device_index).multi_processor_count
def nvfp4_moe_sm90_wgmma_block_n(routes_per_expert):
	if routes_per_expert <= 2:
		return 16
	if routes_per_expert < 13:
		return 32
	if routes_per_expert < 56:
		return 64
	return 128
def nvfp4_moe_sm90_wgmma(hidden_states, topk_ids, *, w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale, local_expert_start, block_n, borrowed=None, scatter_to=None, pull_rows=None):
	num_tokens, hidden = hidden_states.shape
	top_k = topk_ids.shape[1]
	device = hidden_states.device
	ptrs = empty_sentinel(device, torch.int64)
	none_i32 = empty_sentinel(device, torch.int32)
	if borrowed is None:
		scales = empty_sentinel(device, torch.bfloat16)
		borrowed = BorrowedExperts(ptrs, ptrs, scales, ptrs, ptrs, scales)
	num_experts = w13.shape[0] + borrowed.w13_codes.shape[0]
	inter = w13.shape[1] // 2
	num_routes = num_tokens * top_k
	module = _wgmma_module()
	num_sms = _num_sms(device.index)
	num_rows = num_routes + num_experts * (block_n - 1)
	window = num_rows
	if scatter_to is not None and num_tokens > _MAX_CALL_TOKENS:
		window = (_MAX_CALL_TOKENS * top_k + num_experts * (block_n - 1)) // block_n * block_n
	counts = torch.empty(num_experts, dtype=torch.int32, device=device)
	offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
	cursor = torch.empty(num_experts, dtype=torch.int32, device=device)
	sorted_routes = torch.empty(num_rows, dtype=torch.int32, device=device)
	out = torch.empty((window, hidden), dtype=torch.bfloat16, device=device)
	inter_out = torch.empty((window, inter), dtype=torch.bfloat16, device=device)
	no_scatter = (ptrs, 0, -1)
	tags = borrowed.owner_tags if borrowed.owner_tags is not None else none_i32
	no_pull = (ptrs, none_i32)
	no_row_pull = (ptrs, none_i32, 0, 0)
	hidden_states = hidden_states.contiguous()
	module.sort(topk_ids.to(torch.int32).contiguous(), hidden_states, local_expert_start, block_n, counts, offsets, cursor, sorted_routes, out if window == num_rows and pull_rows is None else out[:0], num_sms)
	pull = no_pull if borrowed.pull is None else (borrowed.pull, borrowed.pull_done)
	windowed = window < num_rows or (pull_rows is not None and num_routes > _LIST_MAX_ROUTES)
	row_pull = no_row_pull
	if pull_rows is not None:
		if pull_rows[0].numel() * pull_rows[1] < num_tokens:
			raise ValueError("pull_rows does not cover every token")
		row_ready = torch.empty((window // block_n + 1) * (1 if scatter_to is None else 2), dtype=torch.int32, device=device)
		row_pull = (pull_rows[0], row_ready, top_k, pull_rows[1])
	offsets_w, counts_w = offsets, counts
	if windowed:
		offsets_w, counts_w = torch.empty_like(offsets), torch.empty_like(counts)
	for w0 in range(0, num_rows, window):
		if windowed:
			source = hidden_states if pull_rows is None else hidden_states[:0]
			module.window(offsets, counts, block_n, w0, sorted_routes, offsets_w, counts_w, top_k, source, out, num_sms)
		if pull_rows is not None:
			row_ready.zero_()
		getattr(module, f"gate_up_{block_n}")(out, w13, w13_scale, w13_global_scale, offsets_w, counts_w, sorted_routes[w0:], inter_out, borrowed.w13_codes, borrowed.w13_scales, borrowed.w13_global_scale, num_sms, *no_scatter, tags, *(pull if w0 == 0 else no_pull), *row_pull)
		getattr(module, f"down_{block_n}")(inter_out, w2, w2_scale, w2_global_scale, offsets_w, counts_w, sorted_routes[w0:], out, borrowed.w2_codes, borrowed.w2_scales, borrowed.w2_global_scale, num_sms, *(scatter_to if scatter_to is not None else no_scatter), tags, *no_pull, *(no_row_pull if pull_rows is None or scatter_to is None else (no_row_pull[0], row_ready, 0, 0)))
	if scatter_to is not None:
		return None
	return out[:num_routes].view(num_tokens, top_k, hidden)
_MAX_ROUTES, _STREAM_MAX_TOKENS, _PARTIAL_ROW, _NUM_COUNTERS = 32768, 64, 1024, 5154
_PARTIAL_BYTES_PER_SM = 2 * 2 * 512 * 16
_WORKSPACE_ROUTES = 4096
_MAX_BORROWED, _MAX_PULL_ITEMS, _PULL_CHUNK, _SPLIT_COUNTERS = 8, 256, 4 << 20, 4608
DVKX_COLD_ROUTES = 32
_PLAN_MAX_ROUTES, _MAX_LOCAL_EXPERTS = 4096, 32
@cache_once
def _dvkx_module():
	return load_jit(
		"nvfp4_moe_sm90_dvkx",
		cuda_files=["gemm/nvfp4_moe_sm90/moe_fp4_dvkx.cuh"],
		cuda_wrappers=[("dvkx", "host::dvkx::dvkx_moe"), ("plan", "host::dvk::ep_replica_plan")],
		extra_cuda_cflags=["--use_fast_math"],
	)
class DvkxWorkspace:
	def __init__(self, device, *, inter):
		self._device, self._inter, self._buffers = device, inter, {}
		self.buffers()
	def buffers(self):
		stream = torch.cuda.current_stream(self._device).cuda_stream
		if stream not in self._buffers:
			device, inter = self._device, self._inter
			partial_rows = (_PARTIAL_BYTES_PER_SM * _num_sms(device.index) + 2 * inter - 1) // (2 * inter)
			rows = max(_WORKSPACE_ROUTES + 7 * 32, _PARTIAL_ROW + partial_rows)
			self._buffers[stream] = SimpleNamespace(counters=torch.zeros(_NUM_COUNTERS, dtype=torch.int32, device=device), routes=torch.empty(_MAX_ROUTES, dtype=torch.int16, device=device), h=torch.empty((rows, inter), dtype=torch.bfloat16, device=device))
		return self._buffers[stream]
@cache_once
def get_dvkx_workspace(device, *, inter):
	return DvkxWorkspace(device, inter=inter)
def dvkx_supported(*, num_tokens, top_k, num_local_experts, hidden, inter, num_borrowed=0, scatter=False):
	routes = num_tokens * top_k
	if not (1 <= num_local_experts <= 32 and num_borrowed <= _MAX_BORROWED and routes <= _MAX_ROUTES):
		return False
	if num_tokens <= _STREAM_MAX_TOKENS and num_borrowed == 0 and not scatter:
		return (hidden % 256 == 0 and inter % 256 == 0 and routes + 7 * num_local_experts <= _PARTIAL_ROW and (num_local_experts + (routes + 7) // 8) * ((2 * inter + hidden) // 256) <= _SPLIT_COUNTERS)
	tensor_bytes = (inter * hidden, inter * hidden // 8, inter * hidden // 2, inter * hidden // 16)
	pull_items = num_borrowed * sum(-(-b // _PULL_CHUNK) for b in tensor_bytes)
	return hidden % 2048 == 0 and inter % 2048 == 0 and pull_items <= _MAX_PULL_ITEMS
def fp4_moe_sm90_dvkx(hidden_states, topk_ids, *, w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale, workspace, borrowed=None, scatter_to=None, slot_table=None):
	num_tokens, hidden = hidden_states.shape
	top_k = topk_ids.shape[1]
	device = hidden_states.device
	buffers = workspace.buffers()
	i64, i32 = empty_sentinel(device, torch.int64), empty_sentinel(device, torch.int32)
	bf16 = empty_sentinel(device, torch.bfloat16)
	table = slot_table if slot_table is not None else (i64, empty_sentinel(device, torch.int16))
	slots, tags, pull, num_slots = (i64, i64, bf16, i64, i64, bf16), i32, i64, w13.shape[0]
	if borrowed is not None:
		slots = borrowed[:6]
		tags = borrowed.owner_tags if borrowed.owner_tags is not None else i32
		pull = borrowed.pull if borrowed.pull is not None else i64
		num_slots += borrowed.w13_codes.shape[0]
	out = torch.empty((num_tokens, top_k, hidden), dtype=torch.bfloat16, device=device) if scatter_to is None else bf16
	peers, rows_per_peer, route_tag = scatter_to if scatter_to is not None else (i64, 0, 0)
	h, h_rows = buffers.h, num_tokens * top_k + 7 * num_slots
	if h_rows > h.shape[0]:
		h = torch.empty((h_rows, w13.shape[1] // 2), dtype=torch.bfloat16, device=device)
	_dvkx_module().dvkx(hidden_states.contiguous(), topk_ids.to(torch.int32).contiguous(), w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale, *slots, tags, pull, peers, h, buffers.routes, buffers.counters, out, *table, int(rows_per_peer), int(route_tag), _num_sms(device.index))
	return None if scatter_to is not None else out
