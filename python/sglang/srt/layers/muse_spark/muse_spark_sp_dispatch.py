# Owner combine for long sequence-parallel MoE prefills (Muse Spark, replicated routing).
from __future__ import annotations
import logging
import os
from typing import Optional
import torch
import triton
import triton.language as tl
from sglang.srt.layers.muse_spark import muse_spark_row_pull as row_pull
from sglang.srt.layers.muse_spark.muse_spark_ep_rebalance import _agree
from sglang.srt.utils.common import temp_set_env
logger = logging.getLogger(__name__)
MIN_TOKENS = 2561
WAIT_BOUND_MS = 10000
PUSH_MAX_TOKENS = 16383
@triton.jit
def _pick(d, b0, b1, b2, b3, b4, b5, b6, b7):
	b = tl.where(d == 0, b0, b1)
	b = tl.where(d == 2, b2, b)
	b = tl.where(d == 3, b3, b)
	b = tl.where(d == 4, b4, b)
	b = tl.where(d == 5, b5, b)
	b = tl.where(d == 6, b6, b)
	return tl.where(d == 7, b7, b)
@triton.jit(do_not_specialize=["shard", "rank", "slots", "dense"])
def _push_kernel(x_ptr, ids_ptr, owner_ptr, rep_ptr, x0, x1, x2, x3, x4, x5, x6, x7, i0, i1, i2, i3, i4, i5, i6, i7,
				shard, rank, slots, dense, H: tl.constexpr, TOPK: tl.constexpr, WORLD: tl.constexpr):
	row = tl.program_id(0)
	offs = tl.arange(0, H)
	v = tl.load(x_ptr + row.to(tl.int64) * H + offs)
	k = tl.arange(0, TOPK)
	e = tl.load(ids_ptr + row * TOPK + k)
	owner = tl.load(owner_ptr + e, mask=e >= 0, other=-1)
	rep = tl.load(rep_ptr + e, mask=e >= 0, other=-1)
	holder = tl.where(rep >= 0, rep // slots, -1)
	dst = (rank * shard + row).to(tl.int64)
	for j in tl.static_range(WORLD):
		d = (rank + j + row) % WORLD
		if dense + tl.sum(((owner == d) | (holder == d)).to(tl.int32), axis=0) > 0:
			tl.store(_pick(d, x0, x1, x2, x3, x4, x5, x6, x7) + dst * H + offs, v)
		tl.store(_pick(d, i0, i1, i2, i3, i4, i5, i6, i7) + dst * TOPK + k, e)
def _push(x, ids, owner, rep, slots, xb, ib, rows, shard, rank, dense):
	n = len(xb)
	if rows > 0:
		_push_kernel[(rows,)](x, ids, owner, rep, *xb, *[xb[rank]] * (8 - n), *ib, *[ib[rank]] * (8 - n), shard, rank, max(slots, 1), dense, H=x.shape[1], TOPK=ids.shape[1], WORLD=n, num_warps=8)
class _Comm:
	def __init__(self, group, max_tokens, hidden, topk, device):
		import torch.distributed._symmetric_memory as symm_mem
		self.world, self.rank = group.world_size, group.rank_in_group
		self.shard = -(-max_tokens // self.world)
		self.max_tokens = self.shard * self.world
		self.hidden, self.topk = hidden, topk
		self.comb = symm_mem.empty(self.shard * topk * hidden, dtype=torch.bfloat16, device=device)
		self.cnt = symm_mem.empty(self.world, dtype=torch.int32, device=device)
		self.cnt.zero_()
		self.rows = row_pull.buffer(self.shard, hidden, device, self.max_tokens)
		self.s_cap = self.shard * topk // (topk + self.world)
		cap = min(PUSH_MAX_TOKENS, self.s_cap * self.world, row_pull.XP_MIN_ROWS - 1 if row_pull.XP_MIN_ROWS else self.max_tokens)
		self.push_tokens = cap if cap >= MIN_TOKENS and hidden & (hidden - 1) == 0 and 2 <= self.world <= 8 else 0
		self.push_ids = symm_mem.empty(self.s_cap * self.world * topk, dtype=torch.int32, device=device)
		self.push_cnt = symm_mem.empty(self.world, dtype=torch.int32, device=device)
		self.push_cnt.zero_()
		torch.cuda.synchronize(device)
		self.gen = 0
		from cuda.bindings import driver as drv
		self._drv = drv
		self.wait_kernel = None
		try: self.wait_kernel = row_pull._module().wait
		except Exception as e:
			logger.warning("Muse Spark SP dispatch: the owner's bounded wait is unavailable (%r), the stream memory wait stays", e)
	def connect(self, group):
		import torch.distributed._symmetric_memory as symm_mem
		name = group.device_group.group_name
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			self._handles = [symm_mem.rendezvous(t, name) for t in (self.comb, self.cnt, self.rows) if t is not None]
		bufs = zip(self._handles, (self.comb, self.cnt, self.rows))
		ptrs = [[h.get_buffer(p, (t.numel(),), t.dtype).data_ptr() for p in range(self.world)] for h, t in bufs]
		self.peer_comb = torch.tensor(ptrs[0], dtype=torch.int64, device=self.comb.device)
		self.peer_cnt = ptrs[1]
		if self.rows is not None: row_pull.arm(self.rows, ptrs[2], self.rank)
		self.peers = [(self.rank + k) % self.world for k in range(1, self.world)]
		self.done_ops = [(self.peer_cnt[d] + 4 * self.rank, False) for d in self.peers]
		self.done_waits = [(self.peer_cnt[self.rank] + 4 * d, True) for d in self.peers]
		self.wait_slots = torch.tensor(self.peers, dtype=torch.int32, device=self.cnt.device)
		self.sig = torch.tensor([self.peer_cnt[d] + 4 * self.rank for d in self.peers], dtype=torch.int64, device=self.cnt.device)
		with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
			hi, hc = (symm_mem.rendezvous(t, name) for t in (self.push_ids, self.push_cnt))
		self._handles += [hi, hc]
		n, off = self.s_cap * self.world, self.s_cap * self.topk * self.hidden
		self.push_x = [self._handles[0].get_buffer(p, (n * self.hidden,), torch.bfloat16, off) for p in range(self.world)]
		self.push_i = [hi.get_buffer(p, (n * self.topk,), torch.int32) for p in range(self.world)]
		pc = [hc.get_buffer(p, (self.world,), torch.int32).data_ptr() for p in range(self.world)]
		self.push_ops = [(pc[d] + 4 * self.rank, False) for d in self.peers]
		self.push_waits = [(pc[self.rank] + 4 * d, True) for d in self.peers]
		self.push_gen = 0
		if self.push_tokens:
			z = torch.zeros((1, self.topk), dtype=torch.int32, device=self.cnt.device)
			_push(torch.zeros((1, self.hidden), dtype=torch.bfloat16, device=z.device), z, z[0] + self.rank, z[0] - 1, 1, [self.push_x[self.rank]] * self.world, [self.push_i[self.rank]] * self.world, 1, 1, 0, 0)
	def memops(self, stream, ops, value):
		drv, s = self._drv, self._drv.CUstream(stream.cuda_stream)
		for address, wait in ops:
			r = (drv.cuStreamWaitValue32 if wait else drv.cuStreamWriteValue32)(s, address, value, 0)[0]
			if r != drv.CUresult.CUDA_SUCCESS:
				raise RuntimeError(f"Muse Spark SP dispatch: stream memory operation failed ({r})")
	def wait_done(self, stream, value):
		if self.wait_kernel is not None: self.wait_kernel(self.cnt, self.wait_slots, value, WAIT_BOUND_MS, 0)
		else: self.memops(stream, self.done_waits, value)
def _push_rows(experts, x, ids, num_tokens):
	c, st = _comm, experts._ep_help
	shard = x.shape[0]
	if (not c.push_tokens or num_tokens > c.push_tokens or st is None or x.dtype != torch.bfloat16 or ids.dtype != torch.int32 or not x.is_contiguous() or not ids.is_contiguous()): return None
	c.push_gen += 1
	main = torch.cuda.current_stream()
	_push(x, ids, st.owner, st.rep_idx, st.slots, c.push_x, c.push_i, max(0, min(shard, num_tokens - c.rank * shard)), shard, c.rank, int(not st.ready))
	c.memops(main, c.push_ops, c.push_gen)
	if c.wait_kernel is not None: c.wait_kernel(c.push_cnt, c.wait_slots, c.push_gen, WAIT_BOUND_MS, 0)
	else: c.memops(main, c.push_waits, c.push_gen)
	return c.push_x[c.rank][: num_tokens * c.hidden].view(num_tokens, c.hidden), c.push_i[c.rank][: num_tokens * c.topk].view(num_tokens, c.topk)
def _owner_sync(c, stream, gen):
	if c.wait_kernel is not None and os.environ.get("SGLANG_MUSE_SPARK_SP_DISPATCH_SIGNAL_IN_WAIT", "1") != "0":
		c.wait_kernel(c.cnt, c.wait_slots, gen + 1, WAIT_BOUND_MS, c.sig.data_ptr())
		return
	c.memops(stream, c.done_ops, gen + 1)
	c.wait_done(stream, gen + 1)
_comm: Optional[_Comm] = None
def reserve(model_config):
	global _comm
	from sglang.srt.runtime_context import get_parallel, max_prefill_buffer_tokens
	if _comm is not None or not torch.cuda.is_available(): return
	group = get_parallel().tp_group
	tokens = max_prefill_buffer_tokens()
	if group.world_size < 2 or tokens < MIN_TOKENS: return
	text = model_config.hf_text_config
	device = torch.device("cuda", torch.cuda.current_device())
	if not _agree(group, _peer_access(group, device)):
		logger.info("Muse Spark SP dispatch: off (a peer GPU is not peer-to-peer accessible)")
		return
	try:
		comm = _Comm(group, tokens, text.moe_hidden_size, text.num_experts_per_tok, device)
		ok = True
	except Exception as e:
		logger.warning("Muse Spark SP dispatch: off (%r)", e)
		comm, ok = None, False
	if not _agree(group, ok): return
	if row_pull.wanted(comm.max_tokens) and not _agree(group, comm.rows is not None): comm.rows = None
	try:
		comm.connect(group)
		ok = True
	except Exception as e:
		logger.warning("Muse Spark SP dispatch: off (rendezvous: %r)", e)
		ok = False
	if not _agree(group, ok): return
	_comm = comm
def _peer_access(group, device):
	devices = [torch.zeros(1, dtype=torch.int32) for _ in range(group.world_size)]
	torch.distributed.all_gather(devices, torch.tensor([device.index], dtype=torch.int32), group=group.cpu_group)
	return all(torch.cuda.can_device_access_peer(device.index, int(d)) for d in {int(t) for t in devices} - {device.index})
def armed(experts, num_tokens, hidden_states, post_expert_norm):
	from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill as marlin_prefill
	if _comm is None or not MIN_TOKENS <= num_tokens <= _comm.max_tokens: return False
	if torch.cuda.is_current_stream_capturing(): return False
	if post_expert_norm is not None and experts._post_expert_norm is not post_expert_norm:
		experts.set_post_expert_norm(post_expert_norm)
	return (_fused_on_every_rank(experts) and -(-num_tokens // _comm.world) == hidden_states.shape[0] <= _comm.shard and hidden_states.shape[1] == _comm.hidden and experts._post_expert_norm_weight is not None and marlin_prefill.supported(experts, num_tokens, hidden_states))
def pulls(experts, num_tokens, probe, post_expert_norm):
	return armed(experts, num_tokens, probe, post_expert_norm) and row_pull.fits(num_tokens, probe.shape[0])
_FUSED_ALL: dict = {}
def _fused_on_every_rank(experts):
	agreed = _FUSED_ALL.get(experts)
	if agreed is None:
		from sglang.srt.runtime_context import get_parallel
		agreed = _FUSED_ALL[experts] = _agree(get_parallel().tp_group, experts._fused_w4a16)
	return agreed
def _local_ids(experts, ids, gathered):
	from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
	from sglang.srt.layers.muse_spark import muse_spark_ep_rebalance as rebalance
	rebalance.count(experts, ids)
	lid = rebalance.plan_ids(experts, ids, gathered)
	if lid is None: lid = _map_topk_ids_to_local_experts(ids.to(torch.int32), experts._expert_map)
	return lid.to(torch.int32).contiguous()
def front(experts, shard_ids, num_tokens, x, consumer):
	from sglang.srt.layers import layernorm_sp
	from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill as marlin_prefill
	(ids,) = layernorm_sp.sp_exit_gather_many((shard_ids,), num_tokens=num_tokens)
	lid = _local_ids(experts, ids, x)
	routes = marlin_prefill.sort_routes(experts, lid)
	work = row_pull.lists(x, sorted_ids=routes[2][0], topk_ids=lid, num_experts=routes[1], num_valid=lid.numel(), topk=lid.shape[1], shard_rows=-(-num_tokens // _comm.world))
	for t in (lid, work, *routes[2]): t.record_stream(consumer)
	return x, lid, routes, work
def forward(experts, shard_x: torch.Tensor, shard_scores: torch.Tensor, shard_ids: torch.Tensor, num_tokens: int, o_proj=None, planned=None) -> torch.Tensor:
	from sglang.srt.layers import layernorm_sp
	from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill as marlin_prefill
	from sglang.srt.layers.muse_spark import muse_spark_ep_rebalance as ep_help
	c = _comm
	shard = shard_x.shape[0]
	x, lid, routes, work = planned[0] if planned is not None else (None,) * 4
	gathered = row_pull.stage(shard_x, num_tokens, x=x)
	if gathered is None:
		assert planned is None
		gathered, ids = _push_rows(experts, shard_x, shard_ids, num_tokens) or layernorm_sp.sp_exit_gather_many((shard_x, shard_ids), num_tokens=num_tokens)
	else:
		if planned is not None: torch.cuda.current_stream().wait_stream(planned[1])
		else: (ids,) = layernorm_sp.sp_exit_gather_many((shard_ids,), num_tokens=num_tokens)
		if row_pull.fetch_after_pull(num_tokens, o_proj): o_proj = None
	if o_proj is not None: o_proj.issue_pending()
	if lid is None: lid = _local_ids(experts, ids, gathered)
	gen = c.gen
	c.gen += 1
	comb = c.comb[: shard * c.topk * c.hidden].view(shard * c.topk, c.hidden)
	lid = lid.to(torch.int32).contiguous()
	ep_help.mark("a", num_tokens, lid)
	marlin_prefill.expert_outputs(experts, gathered, lid, owners=(c.peer_comb, shard * c.topk, comb), routes=routes, work=work)
	ep_help.mark("b")
	return _owner_finalize(experts, comb, shard_scores, gen, num_tokens)
def _owner_finalize(experts, comb, shard_scores, gen, num_tokens):
	from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
	c = _comm
	shard, topk, hidden = shard_scores.shape[0], c.topk, c.hidden
	main = torch.cuda.current_stream(comb.device)
	_owner_sync(c, main, gen)
	own = max(0, min(shard, num_tokens - c.rank * shard))
	out = fused_post_expert_norm_weighted_sum(comb.view(shard, topk, hidden)[:own], shard_scores[:own], norm_weight=experts._post_expert_norm_weight, eps=experts._post_expert_norm_eps, weight_first=experts._post_expert_norm_weight_first, slot_expert_ids=_ZERO_SLOTS.rows(comb.device, own, topk))
	if own < shard: out = torch.cat([out, out.new_zeros((shard - own, hidden))])
	return out
class _ZeroSlots(dict):
	def rows(self, device, rows, topk):
		t = self.get(device)
		if t is None or t.shape[0] < rows:
			t = self[device] = torch.zeros((max(rows, 1), topk), dtype=torch.int32, device=device)
		return t[:rows]
_ZERO_SLOTS = _ZeroSlots()
