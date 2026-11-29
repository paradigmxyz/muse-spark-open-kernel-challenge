from __future__ import annotations

import logging

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.moe.nvfp4_small_moe import BIG_MIN_TOKENS
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

REPLAN_INTERVAL_MS = 4e3
APPLY_DELAY_MS = 1e3
PROFILE_HALF_LIFE_MS = (128e3, 4e3)
MIX_HALF_LIFE_MS = 16e3
DECODE_MAX_TOKENS = 320
MIN_GAIN = 5e-3
ROUND_GAIN = (1.0, 1.0, 4.0, 4.0)
MAX_INCOMING = 9
MOVE_ROUNDS = 2
MOVE_ROUNDS_AFTER_LARGE = 6
LARGE_FORWARD_TOKENS = 4096
RECORD_TOKENS = 256
STAGING_MIN_BYTES = 30 << 20
_COST = (
	(8, 8, (2.979, 2.979, 0.0, 0.022)),
	(24, 8, (0.0, 6.544, 0.0, 0.0)),
	(BIG_MIN_TOKENS - 1, 16, (0.0, 7.132, 0.0, 0.053)),
	(159, 128, (6.070, 0.0, 0.105, 0.245)),
	(320, 128, (5.979, 0.0, 0.126, 0.095)),
	(383, 128, (4.061, 3.008, 0.078, 0.046)),
	(4095, 128, (3.197, 3.821, 0.055, 0.072)),
	(16384, 128, (2.532, 5.777, 0.080, 0.026)),
)
_BF16_COST = (
	(96, 16, (13.5, 9.0, 0.0, 0.0)),
	(DECODE_MAX_TOKENS, 32, (13.5, 9.0, 0.0, 0.0)),
	(575, 64, (13.5, 9.0, 0.0, 0.0)),
	(16384, 128, (0.0, 9.0, 0.0, 0.34)),
)


def _kind(t, cost):
	return next((k for k, row in enumerate(cost) if t <= row[0]), len(cost) - 1)


def _work_ms(t):
	return 9.5 + 20.8 * max(t - 8, 0) / 248 if t <= 256 else 30.3 + 472.6 * min(t, 16384) / 16384


@triton.jit(do_not_specialize=["rows", "layer_stride"])
def _count_kernel(ids, lop, counts, rows, valid, layer_stride, E: tl.constexpr, TOP_K: tl.constexpr,
				  BLOCK: tl.constexpr):
	l, offs = tl.program_id(0), tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
	m = offs < tl.minimum(rows, tl.load(valid)) * TOP_K
	slot = tl.load(ids + l * layer_stride + offs, mask=m, other=-1)
	m &= (slot >= 0) & (slot < E)
	e = tl.load(lop + l * E + tl.where(m, slot, 0), mask=m, other=0)
	h, b = tl.histogram(tl.where(m, e, E), 2 * E), tl.arange(0, 2 * E)
	tl.atomic_add(counts + l * E + b, h, mask=(b < E) & (h > 0), sem="relaxed")


@triton.jit(do_not_specialize=["kind", "add", "unit"])
def _fold_kernel(counts, sums, wts, d_dec, d_pre, d_mix, kind, add, a_hit, a_unit, a_pad, a_route, unit,
				 N: tl.constexpr, KINDS: tl.constexpr, DEC: tl.constexpr):
	offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
	m = offs < N
	c = tl.load(counts + offs, mask=m, other=0)
	full = c // unit
	rest = c - full * unit
	pad = tl.where(rest > 64, (rest + 31) // 32 * 32, tl.where(rest > 8, (rest + 15) // 16 * 16, (rest > 0) * 8))
	units, routes = full + (rest > 0), full * unit + pad
	cost = a_hit * (c > 0).to(tl.float32) + a_unit * units.to(tl.float32) + a_pad * routes.to(tl.float32)
	cost += a_route * c.to(tl.float32)
	for k in tl.static_range(KINDS):
		s = tl.load(sums + k * N + offs, mask=m, other=0.0) * tl.where(k < DEC, d_dec, d_pre)
		tl.store(sums + k * N + offs, tl.where(k == kind, s + cost, s), mask=m)
	tl.store(counts + offs, c * 0, mask=m)
	if tl.program_id(0) == 0:
		ks = tl.arange(0, KINDS)
		hit = ((ks == kind) & (add != 0)).to(tl.float32)
		tl.store(wts + ks, tl.load(wts + ks) * tl.where(ks < DEC, d_dec, d_pre) + hit)
		tl.store(wts + KINDS + ks, tl.load(wts + KINDS + ks) * d_mix + hit)


@triton.jit(do_not_specialize=["mult"])
def _plan_score(snap, wts, lop, frozen, res_j, res_i, min_gain, mult, LAYERS: tl.constexpr, KINDS: tl.constexpr,
				E: tl.constexpr, W: tl.constexpr, LOCAL: tl.constexpr, PAIRS: tl.constexpr):
	l, pr = tl.program_id(0), tl.program_id(1)
	a = pr * 0
	for r in tl.static_range(1, W - 1):
		a += (pr >= r * (2 * W - r - 1) // 2).to(tl.int32)
	b = pr - a * (2 * W - a - 1) // 2 + a + 1
	w, i = tl.arange(0, W), tl.arange(0, LOCAL)
	experts = tl.load(lop + l * E + tl.arange(0, E))
	ea, eb = tl.load(lop + l * E + a * LOCAL + i), tl.load(lop + l * E + b * LOCAL + i)
	j_all = tl.zeros([LOCAL, LOCAL], tl.float32)
	j_now = 0.0
	mean_sum = 0.0
	for k in tl.static_range(KINDS):
		nk = tl.load(wts + k)
		scale = tl.where(nk > 0, tl.load(wts + KINDS + k) / tl.maximum(nk, 1e-30), 0.0)
		row = snap + (k * LAYERS + l) * E
		load = tl.sum(tl.reshape(tl.load(row + experts), [W, LOCAL]), axis=1) * scale
		mean = tl.sum(load, axis=0) / W
		var = tl.sum((load - mean) * (load - mean), axis=0)
		inv = tl.where(mean > 0, 1.0 / (W * tl.maximum(mean, 1e-12)), 0.0)
		j_now += tl.max(load, axis=0) + inv * var
		mean_sum += mean
		la = tl.sum(tl.where(w == a, load, 0.0), axis=0)
		lb = tl.sum(tl.where(w == b, load, 0.0), axis=0)
		rest = tl.max(tl.where((w != a) & (w != b), load, float("-inf")), axis=0)
		da, db = la - mean, lb - mean
		d = (tl.load(row + ea)[:, None] - tl.load(row + eb)[None, :]) * scale
		j_all += tl.maximum(rest, tl.maximum(la - d, lb + d))
		j_all += inv * (var + (da - d) * (da - d) + (db + d) * (db + d) - da * da - db * db)
	thr = mult * (min_gain * mean_sum)
	fa, fb = tl.load(frozen + l * E + a * LOCAL + i) != 0, tl.load(frozen + l * E + b * LOCAL + i) != 0
	flat = tl.reshape(tl.where(fa[:, None] | fb[None, :] | (j_now - j_all <= thr), float("inf"), j_all), [LOCAL * LOCAL])
	best = tl.argmin(flat, axis=0, tie_break_left=True)
	tl.store(res_j + l * PAIRS + pr, tl.min(flat, axis=0))
	tl.store(res_i + l * PAIRS + pr, (a * LOCAL + best // LOCAL) * E + b * LOCAL + best % LOCAL)


@triton.jit(do_not_specialize=["rnd"])
def _plan_apply(lop, frozen, res_j, res_i, out, rnd, ROUNDS: tl.constexpr, E: tl.constexpr, PAIRS: tl.constexpr,
				PAIRS_POW2: tl.constexpr):
	l, pr = tl.program_id(0), tl.arange(0, PAIRS_POW2)
	js = tl.load(res_j + l * PAIRS + pr, mask=pr < PAIRS, other=float("inf"))
	pq = tl.load(res_i + l * PAIRS + tl.argmin(js, axis=0, tie_break_left=True))
	p, q = pq // E, pq % E
	take = tl.min(js, axis=0) < float("inf")
	if take:
		ep, eq = tl.load(lop + l * E + p), tl.load(lop + l * E + q)
		tl.store(lop + l * E + p, eq)
		tl.store(lop + l * E + q, ep)
		tl.store(frozen + l * E + p, 1)
		tl.store(frozen + l * E + q, 1)
	tl.store(out + (l * ROUNDS + rnd) * 2, tl.where(take, p, -1))
	tl.store(out + (l * ROUNDS + rnd) * 2 + 1, tl.where(take, q, -1))


@triton.jit
def _copy_kernel(base, desc, VEC: tl.constexpr, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
	r, c, offs = tl.program_id(0), tl.program_id(1), tl.arange(0, BLOCK)
	src, dst = tl.multiple_of(tl.load(desc + 3 * r), VEC), tl.multiple_of(tl.load(desc + 3 * r + 1), VEC)
	n = tl.multiple_of(tl.load(desc + 3 * r + 2), VEC)
	for start in range(c * CHUNK, tl.minimum(n, c * CHUNK + CHUNK), BLOCK):
		m = start + offs < n
		tl.store(base + dst + start + offs, tl.load(base + src + start + offs, mask=m), mask=m)


def _to_device(rows, like):
	return torch.tensor(rows, dtype=torch.int64).pin_memory().to(like.device, non_blocking=True)


def _slot_bytes(moe):
	local = moe.num_local_experts
	return sum(-(-p[0].nbytes // 256) * 256 for p in moe.experts.parameters(recurse=False) if p.dim() and p.shape[0] == local)


class ExpertRebalancer:
	def __init__(self, moes, staging, tp_group, cost=_COST, label=""):
		self.moes, self.group, self.rank, n = moes, tp_group.cpu_group, moes[0].ep_rank, len(moes)
		self.cost, self.label = cost, label
		self.decode_kinds = sum(max_tokens <= DECODE_MAX_TOKENS for max_tokens, _, _ in cost)
		self.world, self.num_experts, self.top_k = moes[0].ep_size, moes[0].num_experts, moes[0].top_k
		self.local, self.pairs = self.num_experts // self.world, self.world * (self.world - 1) // 2
		self.src, dev = dist.get_global_rank(self.group, 0), moes[0].gate.weight.device
		self.lop = torch.arange(self.num_experts, dtype=torch.int32, device=dev).repeat(n, 1)
		self.pol = self.lop.clone()
		self.lop_host = self.lop.cpu().numpy()
		self.records = self.lop.new_full((n, RECORD_TOKENS, self.top_k), -1)
		self.counts = self.lop.new_zeros(n, self.num_experts)
		self.sums = torch.zeros(len(cost), n, self.num_experts, dtype=torch.float32, device=dev)
		self.wts = torch.zeros(2, len(cost), dtype=torch.float32, device=dev)
		self.plan = self.lop.new_full((n, len(ROUND_GAIN), 2), -1)
		self.all_rows = self.lop.new_full((1,), 1 << 30)
		banks = [getattr(m.experts, "tile_bank", None) for m in moes]
		self.nrep = len(banks[0].w2_global_scale) - self.local if banks[0] is not None else 0
		self.reps = self.lop.new_full((n, self.world * self.nrep), -1)
		self.reps_host = self.reps.cpu().numpy()
		self.slots = []
		for i, m in enumerate(moes):
			m.bind_expert_rebalancer(
				physical_of_logical=self.pol[i], logical_of_physical=self.lop[i], routing_record=self.records[i],
				count_routes=lambda ids, i=i: self._count(ids, i, 1),
			)
			m.experts.replicas = (self.reps[i], self.pol[i]) if self.nrep else None
			ts = [p.data for p in m.experts.parameters(recurse=False) if p.dim() and p.shape[0] == self.local]
			bank = [getattr(banks[i], f)[: self.local] for f in banks[i].__struct_fields__] if banks[i] is not None else []
			aliased = {x.data_ptr() for x in ts}
			self.slots.append(ts + [t for t in bank if t.data_ptr() not in aliased])
			if any(t.shape[0] != self.local for t in bank) or not all(t.is_contiguous() for t in self.slots[-1]):
				raise RuntimeError("expert tensors must be contiguous and indexed by the local expert slot")
		self.sizes = [t[0].nbytes for t in self.slots[0]]
		if any([t[0].nbytes for t in ts] != self.sizes for ts in self.slots):
			raise RuntimeError("re-placed layers differ in their per-slot tensors")
		self.offsets = np.cumsum([0] + [-(-s // 256) * 256 for s in self.sizes]).tolist()
		self.staging, self.hdl = staging.comm_buff.view(-1).view(torch.int32), staging.symm_mem_hdl
		self.capacity = min(MAX_INCOMING, self.staging.numel() * 4 // self.offsets[-1])
		self.peer_words = [(self.hdl.buffer_ptrs[r] - self.staging.data_ptr()) // 4 for r in range(self.world)]
		self.side, self.event = torch.cuda.Stream() if self.rank == 0 else None, torch.cuda.Event()
		self._warm_up()

	@classmethod
	def maybe_create(cls, moes, projection_shard):
		if not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_REBALANCE.get():
			return None
		st = projection_shard and projection_shard._mm_states[max(projection_shard._mm_states)]
		ok = st is not None and st.comm_buff.data_ptr() == st.symm_mem_hdl.buffer_ptrs[st.rank_in_group] and st.comm_buff.nbytes >= STAGING_MIN_BYTES
		bf16 = [
			ok and not m.use_megamoe and m.moe_tp_size == 1
			and isinstance(m.experts, MuseSpark1xBf16Experts) and m.experts.use_triton and 2 * _slot_bytes(m) <= st.comm_buff.nbytes for m in moes
		]
		flags, group = torch.tensor([ok] + [m.supports_expert_placement() for m in moes] + bf16, dtype=torch.int32), get_parallel().tp_group
		dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group.cpu_group)
		flags, n = flags.tolist(), len(moes)
		planned = [m for m, f in zip(moes, flags[1 : n + 1]) if f and flags[0]]
		planned_bf16 = [m for m, f in zip(moes, flags[n + 1 :]) if f]
		logger.info("Muse expert re-placement: %d layers, %d BF16 layers", len(planned), len(planned_bf16))
		parts = [cls(planned, st, group)] if planned else []
		parts += [cls(planned_bf16, st, group, cost=_BF16_COST, label="BF16 ")] if planned_bf16 else []
		return (parts[0] if len(parts) == 1 else ExpertRebalancers(parts)) if parts else None

	def begin_forward(self, forward_batch, num_tokens):
		self.valid = next((v for v in (forward_batch.num_token_non_padded, forward_batch.global_num_token_non_padded) if v is not None), self.all_rows)
		self.num_tokens = num_tokens

	def _count(self, ids, layer, layers):
		rows = ids.shape[-2]
		_count_kernel[(layers, triton.cdiv(rows * self.top_k, 2048))](
			ids, self.lop[layer], self.counts[layer], rows, self.valid, RECORD_TOKENS * self.top_k, E=self.num_experts, TOP_K=self.top_k, BLOCK=2048,
		)

	def end_forward(self, token_sharded):
		t = self.num_tokens
		if not token_sharded and t <= RECORD_TOKENS:
			self._count(self.records[:, :t], 0, len(self.moes))
		kind = _kind(t, self.cost)
		_, unit, coef = self.cost[kind]
		decays = (0.5 ** (_work_ms(t) / h) for h in (*PROFILE_HALF_LIFE_MS, MIX_HALF_LIFE_MS))
		_fold_kernel[(triton.cdiv(self.counts.numel(), 1024),)](
			self.counts, self.sums, self.wts, *decays, kind, int(token_sharded or t <= RECORD_TOKENS), *coef,
			unit, N=self.counts.numel(), KINDS=len(self.cost), DEC=self.decode_kinds,
		)

	def on_forward_pass_end(self, forward_batch):
		if forward_batch.input_ids is None or not (t := forward_batch.input_ids.shape[0]):
			return
		if not self.started:
			self.counts.zero_()
			self.sums.zero_()
			self.wts.zero_()
			self.started = True
		self.forwards, self.work = self.forwards + 1, self.work + _work_ms(t)
		if self.state == "check":
			self.event.synchronize()
			dist.all_reduce(self.host, op=dist.ReduceOp.MAX, group=self.group)
			hi, neg_lo = self.host.tolist()
			if hi != -neg_lo:
				raise RuntimeError(f"Muse expert re-placement: id maps differ across ranks ({hi}, {-neg_lo})")
			if self.rank == 0:
				logger.info("Muse %sexpert re-placement %d: %d swaps, %d replicas, done at forward %d (work %.0f ms), "
							"checksum %d", self.label, self.replans, len(self.swaps), self.copies, self.forwards, self.work, hi)
			self.state = "idle"
		elif self.state == "planned" and self.work >= self.due:
			if self.rank == 0:
				self.event.synchronize()
			dist.broadcast(self.host, src=self.src, group=self.group)
			r2, cap, e = 2 * len(ROUND_GAIN), self.capacity, self.num_experts
			rows, self.new_reps = self.host[:, :r2].tolist(), self.host[:, r2:].numpy().copy()
			self.swaps = [(i, p, q) for i, row in enumerate(rows) for p, q in zip(row[::2], row[1::2]) if p >= 0]
			new = [(i, int(self.new_reps[i, k]), e + int(k)) for i, k in np.argwhere(self.new_reps != self.reps_host)]
			self.copies = len(new)
			if new:
				self.reps_host = np.where(self.new_reps == self.reps_host, self.reps_host, -1)
				self.reps.copy_(_to_device(self.reps_host.tolist(), self.reps))
			self.pending = [self.swaps[k : k + cap] for k in range(0, len(self.swaps), cap)]
			seen, rounds = [0] * self.world, {}
			for x in new:
				r = (x[2] - e) % self.world
				rounds.setdefault(seen[r] // cap, []).append(x)
				seen[r] += 1
			self.pending += list(rounds.values())
			self.state, self.replans = "moving", self.replans + 1
		if self.state == "moving":
			rounds = MOVE_ROUNDS_AFTER_LARGE if t >= LARGE_FORWARD_TOKENS else MOVE_ROUNDS
			for _ in range(min(rounds, len(self.pending))):
				self._move_round(self.pending.pop(0))
			if not self.pending:
				if (self.reps_host != self.new_reps).any():
					self.reps_host = self.new_reps
					self.reps.copy_(_to_device(self.reps_host.tolist(), self.reps))
				pol = self.pol.view(-1).long()
				ck = (pol * (torch.arange(pol.numel(), device=pol.device) * 1000003 % 2**31)).sum()
				self.host = torch.empty(2, dtype=torch.int64, pin_memory=True)
				self.host.copy_(torch.stack([ck, -ck]), non_blocking=True)
				self.event.record()
				self.state = "check"
		if self.state == "idle" and self.work >= self.next_snapshot:
			self._snapshot()

	def _snapshot(self):
		self.next_snapshot, self.due, self.state = self.work + REPLAN_INTERVAL_MS, self.work + APPLY_DELAY_MS, "planned"
		n, rounds = len(self.moes), len(ROUND_GAIN)
		self.host = torch.full((n, 2 * rounds + self.reps.shape[1]), -1, dtype=torch.int32, pin_memory=True)
		if self.rank != 0:
			return
		f32, i32, e = self.sums.new_empty, self.lop.new_empty, self.num_experts
		self.ws = self.ws or [f32(self.sums.shape), f32(self.wts.shape), i32(n, e), i32(n, e), f32(n, self.pairs), i32(n, self.pairs)]
		snap, wts, lop, frozen, *rest = self.ws
		snap.copy_(self.sums)
		wts.copy_(self.wts)
		self.event.record()
		self.side.wait_event(self.event)
		with torch.cuda.stream(self.side):
			lop.copy_(self.lop)
			frozen.zero_()
			for rnd, mult in enumerate(ROUND_GAIN):
				_plan_score[(n, self.pairs)](
					snap, wts, lop, frozen, *rest, MIN_GAIN, mult, LAYERS=n, KINDS=len(self.cost), E=e, W=self.world, LOCAL=self.local, PAIRS=self.pairs,
				)
				_plan_apply[(n,)](
					lop, frozen, *rest, self.plan, rnd, ROUNDS=rounds, E=e, PAIRS=self.pairs, PAIRS_POW2=triton.next_power_of_2(self.pairs), num_warps=1,
				)
			out = [self.plan.view(n, -1)]
			if self.nrep:
				hot = snap[: self.decode_kinds].sum(0).gather(1, lop.long()).view(n, self.world, -1)
				top = lop.view(n, self.world, -1).gather(2, hot.topk(self.nrep, 2).indices)
				out += [top[..., j].roll(j + 1, 1) for j in range(self.nrep)]
			self.host.copy_(torch.cat(out, 1), non_blocking=True)
			self.event.record(self.side)

	def _move_round(self, swaps):
		fill, push, pull, lop_upd, pol_upd, E = [0] * self.world, [], [], [], [], self.num_experts
		for i, p, q in swaps:
			for src, dst in ((p, q), (q, p)) if q < E else ((int((self.lop_host[i] == p).argmax()), q),):
				rank, row = divmod(dst, self.local) if dst < E else ((dst - E) % self.world, (dst - E) // self.world + self.local)
				stage = self.peer_words[rank] + fill[rank] * self.offsets[-1] // 4
				fill[rank] += 1
				for t, size, off in zip(self.slots[i], self.sizes, self.offsets):
					words = (t.data_ptr() - self.staging.data_ptr()) // 4
					if src // self.local == self.rank:
						push.append((words + src % self.local * size // 4, stage + off // 4, size // 4))
					if rank == self.rank:
						pull.append((stage + off // 4, words + row * size // 4, size // 4))
			if q >= E:
				continue
			e, f = int(self.lop_host[i, p]), int(self.lop_host[i, q])
			self.lop_host[i, p], self.lop_host[i, q] = f, e
			lop_upd += [(i * E + p, f), (i * E + q, e)]
			pol_upd += [(i * E + e, q), (i * E + f, p)]
		self.hdl.barrier(channel=0)
		self._copy(push)
		self.hdl.barrier(channel=0)
		self._copy(pull)
		upd, k = _to_device(lop_upd + pol_upd, self.lop).view(-1, 2), len(lop_upd)
		self.lop.view(-1).index_copy_(0, upd[:k, 0], upd[:k, 1].int())
		self.pol.view(-1).index_copy_(0, upd[k:, 0], upd[k:, 1].int())
		self.hdl.barrier(channel=0)

	def _copy(self, rows):
		for vec in (4, 1):
			desc = [row for row in rows if ((row[0] | row[1] | row[2]) % 4 == 0) == (vec == 4)]
			if desc:
				grid = (len(desc), triton.cdiv(max(row[2] for row in desc), 1 << 16))
				_copy_kernel[grid](self.staging, _to_device(desc, self.lop), VEC=vec, BLOCK=4096, CHUNK=1 << 16, num_warps=8)

	def reset(self):
		self.event.synchronize()
		self.reps.fill_(-1)
		self.reps_host[:] = -1
		step = self.capacity // 2
		assert step, "the staging buffer holds one expert"
		while True:
			swaps = []
			for i, lop in enumerate(self.lop_host):
				used = set()
				for p in map(int, np.flatnonzero(lop != np.arange(len(lop)))):
					q = int((lop == p).argmax())
					if not {p, q} & used:
						used |= {p, q}
						swaps.append((i, p, q))
			if not swaps:
				break
			for k in range(0, len(swaps), step):
				self._move_round(swaps[k : k + step])
		self._warm_up()

	def _warm_up(self):
		self.ws, self.started, self.forwards, self.work, self.replans = None, False, 0, 0.0, 0
		self.valid, self.num_tokens = self.all_rows, 8
		self.end_forward(token_sharded=False)
		self._snapshot()
		self._copy([(0, 0, 4), (0, 0, 1)])
		self.hdl.barrier(channel=0)
		torch.cuda.synchronize()
		self.ws, self.state = None, "idle"


class ExpertRebalancers:
	def __init__(self, parts):
		self.parts = parts

	def begin_forward(self, forward_batch, num_tokens):
		for p in self.parts:
			p.begin_forward(forward_batch, num_tokens)

	def end_forward(self, token_sharded):
		for p in self.parts:
			p.end_forward(token_sharded)

	def on_forward_pass_end(self, forward_batch):
		for p in self.parts:
			p.on_forward_pass_end(forward_batch)

	def reset(self):
		for p in self.parts:
			p.reset()
