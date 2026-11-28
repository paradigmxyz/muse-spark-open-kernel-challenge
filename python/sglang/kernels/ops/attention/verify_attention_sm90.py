from __future__ import annotations
from typing import TYPE_CHECKING, Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import get_device_capability
if TYPE_CHECKING:
	from tvm_ffi.module import Module
_MAX_ROWS = 512
_MIN_KV_BYTES = 128e3
@cache_once
def _jit_module():
	return load_jit(
		"verify_attention_sm90",
		cuda_files=["attention/verify_attention_sm90.cuh"],
		cuda_wrappers=[("run", "host::verify_attn::run")],
		extra_cuda_cflags=["--use_fast_math"],
	)
@cache_once
def _num_sms(device_index):
	return torch.cuda.get_device_properties(device_index).multi_processor_count
def verify_attention_supported(*, num_q_heads, num_kv_heads, head_dim, q_len, kv_dtype, page_size):
	major, _ = get_device_capability()
	return (major == 9 and kv_dtype == torch.float8_e4m3fn and num_kv_heads == 2 and num_q_heads == 16 and head_dim == 64 and 1 <= q_len <= 8 and page_size >= 1 and page_size & (page_size - 1) == 0)
class VerifyAttentionWorkspace:
	def __init__(self, device, *, max_rows, q_len):
		self.max_rows = min(max_rows, _MAX_ROWS)
		slots = _num_sms(device.index) + self.max_rows
		self.part_o = torch.empty((slots, q_len * 16, 64), dtype=torch.float32, device=device)
		self.part_ml = torch.empty((slots, q_len * 16, 2), dtype=torch.float32, device=device)
		self.ones = torch.ones((), dtype=torch.float32, device=device)
		self.no_tree = torch.empty((0,), dtype=torch.int32, device=device)
		_jit_module()
def verify_attention_preferred(rows, keys_per_row, window):
	keys = min(keys_per_row, window) if window > 0 else keys_per_row
	return rows * keys * 2 * 128 >= _MIN_KV_BYTES
def verify_attention_sm90(q, k_cache, v_cache, page_table, seq_lens, *, q_len, new_keys, window, softmax_scale, k_scale, v_scale, workspace, out, tree=None):
	one = workspace.ones
	_jit_module().run(q, k_cache, v_cache, page_table, seq_lens, one if k_scale is None else k_scale.reshape(()), one if v_scale is None else v_scale.reshape(()), workspace.part_o, workspace.part_ml, out, workspace.no_tree if tree is None else tree, q_len, new_keys, window, softmax_scale, _num_sms(q.device.index))
	return out
