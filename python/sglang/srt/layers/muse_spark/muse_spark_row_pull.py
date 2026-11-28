# SP prefill owner path: the experts' input rows pulled from the ranks' shards beside GEMM 1
from __future__ import annotations
import logging
from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
logger = logging.getLogger(__name__)
_FLAG_BYTES = 64
HIDDEN = 4096
@cache_once
def _module():
	return load_jit("muse_spark_row_pull", cuda_files=["distributed/muse_spark_row_pull.cuh"], extra_cuda_cflags=["-O3"], cuda_wrappers=[(f, f"sglang::MuseSparkRowPull::{f}") for f in "stage build_list pull wait_started wait".split()])
XP_MIN_ROWS = 16384
XPL_MIN_ROWS = 16384
_STATE: Optional["_RowPull"] = None
_ACTIVE: Optional["_Staged"] = None
class _RowPull:
	def __init__(self, buf, ptrs, rank):
		rows = (buf.numel() * 2 - _FLAG_BYTES) // (HIDDEN * 2)
		device = buf.device
		self.symm = buf[: rows * HIDDEN].view(rows, HIDDEN)
		self.flags = buf[rows * HIDDEN :].view(torch.int32)
		self.peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
		self.flag_ptrs = self.peers + rows * HIDDEN * 2
		self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
		self.done_ctas = torch.zeros(1, dtype=torch.int32, device=device)
		self.ready = torch.zeros(2, dtype=torch.int32, device=device)
		self.rank = rank
		self.ctas = 4
		self.sms = torch.cuda.get_device_properties(device).multi_processor_count
		self.stream = torch.cuda.Stream(device, priority=-3)
		self.fetch_stream = torch.cuda.Stream(device)
class _Staged:
	def __init__(self, state, x, shard_rows):
		self.state, self.x, self.shard_rows = state, x, shard_rows
		self.fetch = None
def xp_on(num_tokens):
	return bool(num_tokens >= XP_MIN_ROWS and _STATE is not None and not torch.cuda.is_current_stream_capturing())
def wanted(max_tokens):
	return max_tokens >= XP_MIN_ROWS
def buffer(rows, hidden, device, max_tokens):
	if not wanted(max_tokens) or hidden != HIDDEN: return None
	try:
		import torch.distributed._symmetric_memory as symm_mem
		_module()
		buf = symm_mem.empty(rows * hidden + _FLAG_BYTES // 2, dtype=torch.bfloat16, device=device)
		buf[rows * hidden :].zero_()
		return buf
	except Exception as err:
		logger.warning("Muse Spark SP prefill: experts' row pull unavailable (%r)", err)
		return None
def arm(buf, ptrs, rank):
	global _STATE
	_STATE = _RowPull(buf, ptrs, rank)
def fits(num_tokens, shard_rows):
	return xp_on(num_tokens) and shard_rows <= _STATE.symm.shape[0]
def stage(expert_input, num_tokens, x=None):
	global _ACTIVE
	s = _STATE
	if _ACTIVE is not None: raise RuntimeError("SP row pull: a staged x was never read by GEMM 1")
	if not fits(num_tokens, expert_input.shape[0]): return None
	shard = expert_input.contiguous()
	_module().stage(shard, s.symm, s.epoch, s.done_ctas, s.flag_ptrs, s.rank, 4 * s.sms)
	if x is None: x = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=expert_input.device)
	_ACTIVE = _Staged(s, x, expert_input.shape[0])
	return x
def fetch_after_pull(num_tokens, o_proj):
	if num_tokens < XPL_MIN_ROWS or o_proj is None or o_proj._pending is None or _ACTIVE is None: return False
	_ACTIVE.fetch = o_proj
	return True
def _issue_fetch(s, o_proj):
	s.fetch_stream.wait_stream(s.stream)
	with torch.cuda.stream(s.fetch_stream): o_proj.issue_pending(own_last=True)
def take(hidden_states):
	global _ACTIVE
	staged = _ACTIVE
	if staged is None or staged.x.data_ptr() != hidden_states.data_ptr(): return None
	_ACTIVE = None
	return staged
def lists(x, *, sorted_ids, topk_ids, num_experts, num_valid, topk, shard_rows):
	s = _STATE
	tokens = x.shape[0]
	nblk = (sorted_ids.numel() + 63) // 64
	firstpos = torch.full((tokens,), 0x7F7F7F7F, dtype=torch.int32, device=x.device)
	work = torch.empty(2 * tokens + nblk + (3 * nblk + 2 * tokens + 2) // 2 + 1, dtype=torch.int64, device=x.device)
	ext = torch.empty(num_experts, dtype=torch.int32, device=x.device)
	_module().build_list(sorted_ids, topk_ids, num_experts, num_valid, topk, shard_rows, s.peers, x, firstpos, ext, work, s.ready)
	return work
def gemm1(staged, *, sorted_ids, topk_ids, num_experts, num_valid, topk, run, work=None):
	s, x = staged.state, staged.x
	tokens = x.shape[0]
	m = _module()
	if work is None:
		work = lists(x, sorted_ids=sorted_ids, topk_ids=topk_ids, num_experts=num_experts, num_valid=num_valid, topk=topk, shard_rows=staged.shard_rows)
	main = torch.cuda.current_stream()
	s.stream.wait_stream(main)
	with torch.cuda.stream(s.stream): m.pull(sorted_ids, tokens, work, s.epoch, s.flags, s.ready, s.ctas)
	if staged.fetch is not None:
		_issue_fetch(s, staged.fetch)
		staged.fetch = None
	m.wait_started(s.ready, s.ctas)
	run(s.ready, s.sms - s.ctas)
	main.wait_stream(s.stream)
