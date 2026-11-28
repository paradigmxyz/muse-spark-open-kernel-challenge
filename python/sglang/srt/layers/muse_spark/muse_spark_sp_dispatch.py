from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.distributed.parallel_state import all_ranks_ok
from sglang.srt.utils.common import temp_set_env

MIN_TOKENS = 2561


class _Comm:
	def __init__(self, group, max_tokens, hidden, topk, device):
		import torch.distributed._symmetric_memory as symm_mem

		self.world, self.rank = group.world_size, group.rank_in_group
		self.shard = -(-max_tokens // self.world)
		self.max_tokens = self.shard * self.world
		self.hidden, self.topk = hidden, topk
		self.comb = symm_mem.empty(self.shard * topk * hidden, dtype=torch.bfloat16, device=device)
		self.rows = None
		if self.max_tokens >= XP_MIN_ROWS and hidden == HIDDEN:
			try:
				_module()
				buf = symm_mem.empty(self.shard * (hidden + 16) + _FLAG_BYTES // 2, dtype=torch.bfloat16, device=device)
				buf[self.shard * hidden :].zero_()
				self.rows = buf
			except Exception:  # noqa: BLE001
				pass
		torch.cuda.synchronize(device)

	def connect(self, group):
		import torch.distributed._symmetric_memory as symm_mem

		name = group.device_group.group_name
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			self._handles = handles = [symm_mem.rendezvous(t, name) for t in (self.comb, self.rows) if t is not None]
		self.peer_comb = torch.tensor(
			[handles[0].get_buffer(p, (self.comb.numel(),), torch.bfloat16).data_ptr() for p in range(self.world)], dtype=torch.int64, device=self.comb.device
		)
		if self.rows is not None:
			n, m, dev = self.shard * HIDDEN, self.shard * (HIDDEN + 16), self.rows.device
			self.symm, self.flags = self.rows[:n].view(self.shard, HIDDEN), self.rows[m:].view(torch.int32)
			self.ids = self.rows[n:m].view(torch.int32).view(-1, 8)
			self.row_peers = torch.tensor(
				[handles[1].get_buffer(p, (self.rows.numel(),), torch.bfloat16).data_ptr() for p in range(self.world)], dtype=torch.int64, device=dev
			)
			self.flag_ptrs = self.row_peers + m * 2
			self.epoch, self.done_ctas, self.ready = (torch.zeros(k, dtype=torch.int32, device=dev) for k in (1, 1, 2))
			self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
			self.stream, self.fetch, self.late = torch.cuda.Stream(dev, priority=-3), torch.cuda.Stream(dev), None


_comm: Optional[_Comm] = None


def reserve(model_config):
	global _comm
	from sglang.srt.runtime_context import get_parallel, max_prefill_buffer_tokens

	if _comm is not None or not torch.cuda.is_available():
		return
	group = get_parallel().tp_group
	tokens = max_prefill_buffer_tokens()
	if group.world_size < 2 or tokens < MIN_TOKENS:
		return
	text = model_config.hf_text_config
	device = torch.device("cuda", torch.cuda.current_device())
	devices = [torch.zeros(1, dtype=torch.int32) for _ in range(group.world_size)]
	torch.distributed.all_gather(devices, torch.tensor([device.index], dtype=torch.int32), group=group.cpu_group)
	if not all_ranks_ok(group.cpu_group, all(torch.cuda.can_device_access_peer(device.index, int(d)) for d in {int(t) for t in devices} - {device.index})):
		return
	comm = None
	try:
		comm = _Comm(group, tokens, text.moe_hidden_size, text.num_experts_per_tok, device)
	except Exception:  # noqa: BLE001
		pass
	if not all_ranks_ok(group.cpu_group, comm is not None):
		return
	if comm.max_tokens >= XP_MIN_ROWS and not all_ranks_ok(group.cpu_group, comm.rows is not None):
		comm.rows = None
	ok = True
	try:
		comm.connect(group)
	except Exception:  # noqa: BLE001
		ok = False
	if all_ranks_ok(group.cpu_group, ok):
		_comm = comm


def armed(experts, num_tokens, hidden_states, post_expert_norm):
	from sglang.srt.runtime_context import get_parallel

	if _comm is None or not MIN_TOKENS <= num_tokens <= _comm.max_tokens:
		return False
	if post_expert_norm is not None and experts._post_expert_norm is not post_expert_norm:
		experts.set_post_expert_norm(post_expert_norm)
	if experts not in _FUSED_ALL:
		_FUSED_ALL[experts] = all_ranks_ok(get_parallel().tp_group.cpu_group, experts._moe_w4a16)
	return (
		_FUSED_ALL[experts]
		and -(-num_tokens // _comm.world) == hidden_states.shape[0] <= _comm.shard
		and hidden_states.shape[1] == _comm.hidden
		and experts._post_expert_norm_weight is not None
	)


_FUSED_ALL: dict = {}
_ZERO_SLOTS: dict = {}


def forward(experts, shard_x, shard_scores, shard_ids, num_tokens, o_proj=None):
	from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
	from sglang.srt.layers import layernorm_sp
	from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
	from sglang.srt.layers.muse_spark import muse_spark_ep as ep_help
	from sglang.srt.layers.muse_spark import muse_spark_experts as marlin_prefill

	c = _comm
	shard, topk, hidden = shard_x.shape[0], c.topk, c.hidden
	gathered, mapped = stage(shard_x, num_tokens, shard_ids), None
	if gathered is None:
		gathered, ids = layernorm_sp.sp_exit_gather_many((shard_x, shard_ids), num_tokens=num_tokens)
	else:
		ids, mapped = torch.empty((2, shard * c.world, topk), dtype=torch.int32, device=shard_x.device)
		_module().ids(c.row_peers, c.shard * hidden * 2, c.flags, c.epoch, experts._expert_map, ids, mapped)
		ids, mapped = ids[:num_tokens], mapped[:num_tokens]
		if num_tokens >= XPL_MIN_ROWS and o_proj is not None and o_proj._pending is not None:
			c.late, o_proj = o_proj, None
	if o_proj is not None:
		o_proj.issue_pending()
	ep_help.count(experts, ids)
	lid = ep_help.plan_ids(experts, ids)
	if lid is None:
		lid = _map_topk_ids_to_local_experts(ids.to(torch.int32), experts._expert_map) if mapped is None else mapped
	comb = c.comb[: shard * topk * hidden].view(shard * topk, hidden)
	lid = lid.to(torch.int32).contiguous()
	ep_help.mark("a", num_tokens, lid)
	marlin_prefill.expert_outputs(experts, gathered, lid, owners=(c.peer_comb, shard * topk, comb))
	ep_help.mark("b")
	c._handles[0].barrier(channel=0)
	own = max(0, min(shard, num_tokens - c.rank * shard))
	z = _ZERO_SLOTS.get(comb.device)
	if z is None or z.shape[0] < own:
		z = _ZERO_SLOTS[comb.device] = torch.zeros((max(own, 1), topk), dtype=torch.int32, device=comb.device)
	out = fused_post_expert_norm_weighted_sum(
		comb.view(shard, topk, hidden)[:own],
		shard_scores[:own],
		norm_weight=experts._post_expert_norm_weight,
		eps=experts._post_expert_norm_eps,
		weight_first=experts._post_expert_norm_weight_first,
		slot_expert_ids=z[:own],
	)
	if own < shard:
		out = torch.cat([out, out.new_zeros((shard - own, hidden))])
	return out


_FLAG_BYTES = 64
HIDDEN = 4096
XP_MIN_ROWS = 4096
XPL_MIN_ROWS = 16384
CTAS = 4
PRE = 2048
_ACTIVE = None


@cache_once
def _module():
	return load_jit(
		"muse_spark_row_pull",
		cuda_files=["distributed/muse_spark_row_pull.cuh"],
		cuda_wrappers=[(n, f"sglang::MuseSparkRowPull::{n}") for n in ("stage", "build_list", "pull", "wait_started", "ids")],
		extra_cuda_cflags=["-O3"],
		extra_dependencies=["cutlass"],
	)


def stage(expert_input, num_tokens, ids):
	global _ACTIVE
	s = _comm
	if num_tokens >= XP_MIN_ROWS and s.rows is not None and not torch.cuda.is_current_stream_capturing():
		s.ids[: ids.shape[0]].copy_(ids)
	else:
		return None
	e = expert_input.contiguous()
	_module().stage(e[:0] if e.data_ptr() == s.symm.data_ptr() else e, s.symm, s.epoch, s.done_ctas, s.flag_ptrs, s.rank, s.sms)
	x = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=expert_input.device)
	_ACTIVE = (x, expert_input.shape[0])
	return x


def take(hidden_states):
	global _ACTIVE
	staged = _ACTIVE
	if staged is None or staged[0].data_ptr() != hidden_states.data_ptr():
		return None
	_ACTIVE = None
	return staged


def gemm1(staged, sorted_ids, topk_ids, num_experts, num_valid, topk, run):
	s, (x, shard_rows) = _comm, staged
	tokens = x.shape[0]
	nblk = -(-sorted_ids.numel() // 64)
	firstpos = torch.full((tokens,), 0x7F7F7F7F, dtype=torch.int32, device=x.device)
	work = torch.empty(2 * tokens + nblk + (3 * nblk + 1 + 2 * tokens + 1) // 2 + 1, dtype=torch.int64, device=x.device)
	ext = torch.empty(num_experts, dtype=torch.int32, device=x.device)
	_module().build_list(sorted_ids, topk_ids, num_experts, num_valid, topk, shard_rows, s.row_peers, x, firstpos, ext, work, s.ready)
	_module().pull(sorted_ids, tokens, work, s.epoch, s.flags, s.ready, s.sms, PRE, False)
	main = torch.cuda.current_stream()
	s.stream.wait_stream(main)
	with torch.cuda.stream(s.stream):
		_module().pull(sorted_ids, tokens, work, s.epoch, s.flags, s.ready, CTAS, PRE, True)
	if s.late is not None:
		s.fetch.wait_stream(s.stream)
		with torch.cuda.stream(s.fetch):
			s.late.issue_pending(own_last=True)
		s.late = None
	_module().wait_started(s.ready, CTAS)
	run(s.ready, s.sms - CTAS)
	main.wait_stream(s.stream)


_AG_MIN_BYTES, _AG_MIN_BYTES_IN_GRAPHS = 40 << 20, 21 << 20


class _AgMatmul:
	def __init__(self, group, numel, dtype):
		import torch.distributed._symmetric_memory as symm_mem
		from sglang.kernels.jit.utils import load_jit

		rank, self.world, self.capacity, self.dtype = group.rank_in_group, group.world_size, numel, dtype
		err = None
		try:
			self.staging = symm_mem.empty(numel, dtype=dtype, device=torch.cuda.current_device())
		except Exception as e:  # noqa: BLE001
			err = e
		if not all_ranks_ok(group.cpu_group, err is None):
			raise err or RuntimeError("symmetric memory refused on another rank of the TP group")
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			handle = symm_mem.rendezvous(self.staging, group.device_group.group_name)
		self.copy_stream = torch.cuda.Stream(priority=-1)
		self.module = load_jit(
			"sp_ag_copy", cuda_files=["distributed/sp_ag_copy.cuh"], cuda_wrappers=[(n, f"sglang::sp_ag_{n}") for n in ("setup", "issue", "wait_rest")]
		)
		self.module.setup(
			torch.tensor(handle.buffer_ptrs, dtype=torch.int64),
			torch.tensor(handle.signal_pad_ptrs, dtype=torch.int64),
			self.copy_stream.cuda_stream,
			rank,
			self.world,
		)
		self.first_half = rank // (self.world // 2)

	def __call__(self, x, linear):
		from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

		weight = linear.weight
		if (
			not isinstance(linear.quant_method, UnquantizedLinearMethod)
			or x.dtype != self.dtype
			or weight.dtype != self.dtype
			or x.ndim != 2
			or x.numel() > self.capacity
		):
			return None
		floor = _AG_MIN_BYTES_IN_GRAPHS if torch.cuda.is_current_stream_capturing() else _AG_MIN_BYTES
		if x.numel() * x.element_size() * self.world < floor:
			return None
		x = x.contiguous()
		rows = x.shape[0] * self.world
		gathered, out = x.new_empty((rows, x.shape[1])), x.new_empty((rows, weight.shape[0]))
		self.module.issue(x, gathered)
		half = rows // 2
		first = self.first_half * half
		second = half - first
		weight_t = weight.t()
		torch.mm(gathered[first : first + half], weight_t, out=out[first : first + half])
		self.module.wait_rest(gathered)
		torch.mm(gathered[second : second + half], weight_t, out=out[second : second + half])
		return out


def ag_matmul(group, numel, dtype):
	op = None
	try:
		op = _AgMatmul(group, numel, dtype)
	except Exception:  # noqa: BLE001
		pass
	return op if all_ranks_ok(group.cpu_group, op is not None) else None
