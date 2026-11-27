import types
import torch
import torch.distributed as dist
import triton
import triton.language as tl

CUT_BLOCKS = 64
MIN_TOKENS = 2049
SLOTS = 8
FIRST_PLANS = (1024, 2048, 4096, 8192)
REPLAN_EVERY = 8192
DECAY = 0.5
DECODE_WEIGHT = 0.6
_COUNT_BINS = 64
_PARAMS = ("w13_weight", "w13_weight_scale_2", "w2_weight", "w2_weight_scale_2")
BF16_SLOTS, BF16_A, BF16_B, BF16_HELP_TOKENS = 4, 24300, 140, 1024
_BF16: list = []


@triton.jit(do_not_specialize=["n_routes", "tb"])
def _hist_kernel(ids_ptr, n_routes, rep_idx_ptr, g_ptr, bh_ptr, tb, TOPK: tl.constexpr, NE: tl.constexpr, NTB: tl.constexpr, BLOCK: tl.constexpr):
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n_routes
	e = tl.load(ids_ptr + offs, mask=m, other=0)
	ok = m & (e >= 0) & (e < NE)
	e = tl.where(ok, e, 0)
	h = tl.histogram(tl.where(ok, e, NE), 2 * NE)
	tl.atomic_add(g_ptr + tl.arange(0, 2 * NE), h, mask=tl.arange(0, 2 * NE) < NE)
	j = tl.load(rep_idx_ptr + e, mask=ok, other=-1)
	blk = tl.minimum((offs // TOPK) // tb, NTB - 1)
	tl.atomic_add(bh_ptr + j * NTB + blk, tl.full([BLOCK], 1, tl.int32), mask=ok & (j >= 0))


@triton.jit(do_not_specialize=["tb"])
def _plan_kernel(
	g_ptr,
	bh_ptr,
	owner_ptr,
	rep_e_ptr,
	cut_ptr,
	w_ptr,
	tb,
	S: tl.constexpr,
	R: tl.constexpr,
	RP: tl.constexpr,
	NE: tl.constexpr,
	NJ: tl.constexpr,
	NTB: tl.constexpr,
	ITERS: tl.constexpr,
):
	e = tl.arange(0, NE)
	g = tl.load(g_ptr + e)
	own = tl.load(owner_ptr + e)
	r = tl.arange(0, RP)
	wr = tl.load(w_ptr + r, mask=r < R, other=1)
	load = tl.sum(tl.where(own[None, :] == r[:, None], g[None, :], 0), axis=1) * wr
	big = 1 << 30
	j = tl.arange(0, NJ)
	re = tl.load(rep_e_ptr + j)
	valid = re >= 0
	rs = tl.where(valid, re, 0)
	left = tl.where(valid, tl.load(g_ptr + rs), 0)
	oj = tl.where(valid, tl.load(owner_ptr + rs), -1)
	hj = j // S
	give = tl.zeros([NJ], dtype=tl.int32)
	it, x = 0, 1
	while (it < ITERS) & (x > 0):
		it += 1
		lm = tl.where(r < R, load, -1)
		b = tl.argmax(lm, axis=0)
		lb = tl.max(lm, axis=0)
		hl = tl.sum(tl.where(r[None, :] == hj[:, None], load[None, :], 0), axis=1)
		key = tl.where(valid & (oj == b) & (left > 0) & (hl < lb), hl, big)
		js = tl.argmin(key, axis=0)
		kmin = tl.min(key, axis=0)
		lj = tl.sum(tl.where(j == js, left, 0), axis=0)
		wb, wh = tl.sum(tl.where(r == b, wr, 0), axis=0), tl.sum(tl.where(r == js // S, wr, 0), axis=0)
		x = tl.where(kmin < big, tl.minimum(lj, (lb - kmin) // (wb + wh)), 0)
		load = load + tl.where(r == js // S, x * wh, 0) - tl.where(r == b, x * wb, 0)
		left = left - tl.where(j == js, x, 0)
		give = give + tl.where(j == js, x, 0)
	t = tl.arange(0, NTB)
	bh = tl.load(bh_ptr + j[:, None] * NTB + t[None, :])
	suffix = tl.sum(bh, axis=1)[:, None] - tl.cumsum(bh, axis=1) + bh
	tl.store(cut_ptr + j, (NTB - tl.sum((suffix <= give[:, None]).to(tl.int32), axis=1)) * tb)
	tl.store(g_ptr + e, tl.zeros([NE], dtype=tl.int32))
	tl.store(bh_ptr + j[:, None] * NTB + t[None, :], tl.zeros([NJ, NTB], dtype=tl.int32))


@triton.jit(do_not_specialize=["n_routes", "tb"])
def _map_kernel(
	ids_ptr,
	out_ptr,
	n_routes,
	map_ptr,
	rep_idx_ptr,
	cut_ptr,
	me,
	tb,
	TOPK: tl.constexpr,
	S: tl.constexpr,
	P: tl.constexpr,
	NE: tl.constexpr,
	BLOCK: tl.constexpr,
):
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n_routes
	e = tl.load(ids_ptr + offs, mask=m, other=0)
	ok = m & (e >= 0) & (e < NE)
	e = tl.where(ok, e, 0)
	loc = tl.load(map_ptr + e, mask=ok, other=-1)
	j = tl.load(rep_idx_ptr + e, mask=ok, other=-1)
	cut = tl.load(cut_ptr + j, mask=j >= 0, other=1 << 30)
	loc = tl.where((j >= 0) & ((offs // TOPK) >= cut), tl.where(j // S == me, P + j % S, -1), loc)
	tl.store(out_ptr + offs, loc, mask=m)


class HelpState:
	def __init__(self, layer, rank):
		dev = layer.w13_weight.device
		self.rank = rank
		self.tensors = [getattr(layer, n).data[:1].expand((SLOTS,) + getattr(layer, n).shape[1:]).contiguous() for n in _PARAMS]
		self.tables = torch.full((576,), -1, dtype=torch.int32, device=dev)
		self.owner, self.rep_idx, self.rep_e = self.tables.split((256, 256, 64))
		self.g = torch.zeros(256, dtype=torch.int32, device=dev)
		self.bh = torch.zeros(64 * CUT_BLOCKS, dtype=torch.int32, device=dev)
		self.cut = torch.zeros(64, dtype=torch.int32, device=dev)
		self.table = [-1] * 64
		self.ready = self.pending = False
		_plan(layer, self, torch.zeros((1, 8), dtype=torch.int32, device=dev))
		self.plan_out = torch.empty(288, dtype=torch.int32, device=dev)


def plan_ids(experts, ids):
	st = experts._ep_help
	if st is None or not (st.ready or torch.cuda.is_current_stream_capturing()) or ids.shape[0] < MIN_TOKENS:
		return None
	st.pending = True
	return _plan(experts, st, ids)


def take(layer):
	st = layer._ep_help
	if st is None or not st.pending:
		return None
	st.pending = False
	return st


def _plan(experts, st, ids):
	num_tokens = ids.shape[0]
	flat = ids.reshape(-1).to(torch.int32).contiguous()
	n, tb = flat.numel(), -(-num_tokens // CUT_BLOCKS)
	grid = (triton.cdiv(n, 2048),)
	_hist_kernel[grid](flat, n, st.rep_idx, st.g, st.bh, tb, TOPK=8, NE=256, NTB=CUT_BLOCKS, BLOCK=2048, num_warps=4)
	if _S.w is None:
		_S.w = torch.full((64,), 1024, dtype=torch.int32, device=flat.device)
	_plan_kernel[(1,)](st.g, st.bh, st.owner, st.rep_e, st.cut, _S.w, tb, S=SLOTS, R=8, RP=8, NE=256, NJ=64, NTB=CUT_BLOCKS, ITERS=64, num_warps=1)
	out = torch.empty((num_tokens, 8), dtype=torch.int32, device=flat.device)
	_map_kernel[grid](flat, out, n, experts._expert_map, st.rep_idx, st.cut, st.rank, tb, TOPK=8, S=SLOTS, P=32, NE=256, BLOCK=2048, num_warps=4)
	return out


class _S:
	w = None
	vals = [1024] * 8
	cur = None
	pend: list = []
	sums = [0.0, 0.0, 0.0]


def mark(stage, num_tokens=0, local_ids=None):
	if torch.cuda.is_current_stream_capturing() or (stage == "b" and _S.cur is None):
		return
	if stage == "a":
		_S.cur = [torch.cuda.Event(enable_timing=True), (local_ids >= 0).sum()] if num_tokens >= 8192 else None
		if _S.cur:
			_S.cur[0].record()
		return
	b = torch.cuda.Event(enable_timing=True)
	b.record()
	_S.pend.append((_S.cur[0], b, _S.cur[1]))
	_S.cur = None
	if len(_S.pend) > 4096:
		_drain()


def _drain():
	done, keep = [], []
	for x in _S.pend:
		(done if x[1].query() else keep).append(x)
	_S.pend = keep
	if done:
		routes = torch.stack([r for _, _, r in done]).sum().item()
		_S.sums = [_S.sums[0] + sum(a.elapsed_time(b) for a, b, _ in done), _S.sums[1] + routes, _S.sums[2] + len(done)]


def _update_speed(group):
	torch.cuda.current_stream().synchronize()
	_drain()
	every = [torch.zeros(3, dtype=torch.float64) for _ in range(8)]
	dist.all_gather(every, torch.tensor(_S.sums, dtype=torch.float64), group=group.cpu_group)
	st = torch.stack(every)
	if float(st[:, 2].min()) < 120 or float(st[:, 1].min()) <= 0:
		return
	per = st[:, 0] / st[:, 1]
	v = [min(1126, max(922, round((x + t) / 2))) for x, t in zip(_S.vals, (1024 * per / per.mean()).tolist())]
	_S.vals = [min(1126, max(922, x + 1024 - round(sum(v) / 8))) for x in v]
	_S.w[:8].copy_(torch.tensor(_S.vals, dtype=torch.int32))
	_S.sums = [0.0, 0.0, 0.0]


@triton.jit(do_not_specialize=["n_routes"])
def _count_kernel(ids_ptr, n_routes, map_ptr, cnt_ptr, cls, NB: tl.constexpr, BLOCK: tl.constexpr):
	tl.extra.cuda.gdc_wait()
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n_routes
	gid = tl.load(ids_ptr + offs, mask=m, other=-1)
	ids = tl.load(map_ptr + gid, mask=m & (gid >= 0), other=-1) + 1
	ids = tl.where((ids >= 0) & (ids < NB), ids, 0)
	b = tl.arange(0, NB)
	sum_ptr = cnt_ptr + 2 * NB
	cnt_ptr = cnt_ptr + cls
	tl.atomic_add(sum_ptr + b, tl.histogram(ids, NB), mask=b >= 1)
	tl.debug_barrier()
	if tl.atomic_add(sum_ptr, 1) == tl.num_programs(0) - 1:
		tot = tl.atomic_xchg(sum_ptr + b, tl.zeros([NB], dtype=tl.int32))
		c = tl.load(cnt_ptr + b, mask=b >= 1)
		tl.store(cnt_ptr + b, c + (tot + 15) // 16, mask=b >= 1)


class _State:
	order: list = []
	slots = hist = group = staging = None
	rank = plans = 0
	next_plan = FIRST_PLANS[0]
	served = False


def arm(layer):
	from sglang.srt.runtime_context import get_parallel

	if not layer._moe_w4a16:
		return
	g = get_parallel().tp_group
	layer._ep_counts = torch.zeros(3 * _COUNT_BINS, dtype=torch.int32, device=layer.w13_weight.device)
	if not _State.order:
		count(layer, torch.zeros(1, dtype=torch.int32, device=layer.w13_weight.device))
		layer._ep_counts.zero_()
	_State.order.append(layer)
	_State.rank, _State.group = g.rank_in_group, g
	layer._ep_help = HelpState(layer, g.rank_in_group)


def count(experts, topk_ids):
	if experts._ep_counts is None:
		return
	ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
	n = ids.numel()
	_count_kernel[(max(1, triton.cdiv(n, 1024)),)](
		ids, n, experts._expert_map, experts._ep_counts, 0 if n <= 2048 else _COUNT_BINS, NB=_COUNT_BINS, BLOCK=1024, num_warps=4, launch_pdl=True
	)


def on_forward(step):
	if not _State.order:
		return
	if not _State.served:
		_State.served = True
		for x in _State.order:
			x._ep_counts.zero_()
		for x in _BF16:
			x._bf16_help.counts.zero_()
	if step >= _State.next_plan:
		_State.next_plan = next((s for s in FIRST_PLANS if s > step), step + REPLAN_EVERY)
		_replan()


def _plan_swaps(load_e, slots, max_swaps):
	per = slots.shape[1]
	p = load_e[slots]
	out = []
	for _ in range(max_swaps):
		rl = p.sum(1)
		ra, rb = int(torch.argmax(rl)), int(torch.argmin(rl))
		d = float(rl[ra] - rl[rb])
		if d <= 0:
			break
		diff = p[ra][:, None] - p[rb][None, :]
		gain = torch.minimum(diff, d - diff)
		if float(gain.max()) <= max(0.02 * d, 0.005 * float(rl.mean())):
			break
		ja, jb = divmod(int(torch.argmax(gain)), per)
		out.append((ra, ja, rb, jb))
		p[[ra, rb], [ja, jb]] = p[[rb, ra], [jb, ja]]
	return out


def _replan():
	g, L, R, per = _State.group, len(_State.order), 8, 32
	if _State.slots is None:
		_State.slots = torch.arange(R * per).view(1, R, per).repeat(L, 1, 1)
		_State.hist = torch.zeros((2, L, R, per), dtype=torch.float64)
	local = torch.stack([x._ep_counts[: 2 * _COUNT_BINS] for x in _State.order], 1)
	local = local.view(2, _COUNT_BINS, L)[:, 1 : per + 1].mT
	gathered = torch.empty((R, 2, L, per), dtype=torch.int32, device=local.device)
	dist.all_gather_into_tensor(gathered, local.contiguous(), group=g.device_group)
	for x in _State.order:
		x._ep_counts.zero_()
	_State.hist.mul_(DECAY).add_(gathered.permute(1, 2, 0, 3).to(torch.float64).cpu())
	for l, layer in enumerate(_State.order):
		mix = torch.zeros((R, per), dtype=torch.float64)
		for c, w in ((0, DECODE_WEIGHT), (1, 1.0 - DECODE_WEIGHT)):
			h = _State.hist[c, l]
			if float(h.sum()) > 0:
				mix += w * h / h.sum()
		sw = _plan_swaps(mix.reshape(-1)[_State.slots[l].reshape(-1).argsort()], _State.slots[l], 12 if _State.plans == 0 else 4)
		for ra, ja, rb, jb in sw:
			_swap(layer, ra, ja, rb, jb)
			s, h = _State.slots[l], _State.hist[:, l]
			s[[ra, rb], [ja, jb]] = s[[rb, ra], [jb, ja]]
			h[:, [ra, rb], [ja, jb]] = h[:, [rb, ra], [jb, ja]]
		if sw:
			m = torch.full((layer._expert_map.numel(),), -1, dtype=layer._expert_map.dtype)
			m[_State.slots[l][_State.rank]] = torch.arange(per, dtype=layer._expert_map.dtype)
			layer._expert_map.copy_(m)
	_update_speed(g)
	_State.plans += 1
	for l, x in enumerate(_State.order):
		st = x._ep_help
		table = _replica_table(l, st)
		for jj, (old, new) in enumerate(zip(st.table, table)):
			if new >= 0 and new != old:
				ro, jo = tuple((_State.slots[l] == new).nonzero()[0].tolist())
				tensors = [getattr(x, n) for n in _PARAMS]
				sa, _ = _staging(tensors)
				if _State.rank == ro:
					_pack(tensors, jo, sa)
				dist.broadcast(sa, src=g.ranks[ro], group=g.device_group)
				if _State.rank == jj // SLOTS:
					_unpack(st.tensors, jj % SLOTS, sa)
		st.table = table
		slots_l = _State.slots[l].reshape(-1)
		st.owner.copy_(slots_l.argsort() // per)
		st.rep_e.copy_(torch.tensor(table))
		rep_idx = torch.full_like(slots_l, -1)
		for j, e in enumerate(table):
			if e >= 0:
				rep_idx[e] = j
		st.rep_idx.copy_(rep_idx)
		st.ready = True
	torch.cuda.current_stream().synchronize()
	_bf16_replan()


def _replica_table(l, st):
	R, S = 8, SLOTS
	h = _State.hist[1, l]
	if float(h.sum()) <= 0:
		return list(st.table)
	slots_l, h = _State.slots[l], h / h.sum()
	le = dict(zip(slots_l.reshape(-1).tolist(), h.reshape(-1).tolist()))
	avg = [float(x.sum()) for x in h]
	top = [sorted((-le[e], e, r) for e in slots_l[r].tolist())[:S] for r in range(R)]
	assign, cnt, cur = {}, [0] * R, {e: j // S for j, e in enumerate(st.table) if e >= 0}
	for v, e, o in sorted(sum(top, [])):
		if v >= 0:
			break
		cands = [r for r in range(R) if r != o and cnt[r] < S]
		if cands:
			hr = cur[e] if cur.get(e) in cands else min(cands, key=lambda r: (avg[r], r))
			assign[e] = hr
			cnt[hr] += 1
			avg[hr] -= v / 2
			avg[o] += v / 2
	table = [e if assign.get(e) == j // S else -1 for j, e in enumerate(st.table)]
	for e, hr in assign.items():
		if e not in table:
			table[table.index(-1, hr * S)] = e
	return table


def _staging(tensors):
	n = sum(t[0].nbytes for t in tensors)
	if _State.staging is None:
		_State.staging = torch.empty(2 * n, dtype=torch.uint8, device=tensors[0].device)
	return _State.staging[:n], _State.staging[n:]


def _pack(tensors, j, out):
	torch.cat([t[j].reshape(-1).view(torch.uint8) for t in tensors], out=out)


def _unpack(tensors, j, src):
	for t, v in zip(tensors, src.split([t[0].nbytes for t in tensors])):
		t[j].reshape(-1).view(torch.uint8).copy_(v)


def _swap(layer, ra, ja, rb, jb):
	me, g = _State.rank, _State.group
	tensors = [getattr(layer, n) for n in _PARAMS]
	sa, sb = _staging(tensors)
	if me == ra:
		_pack(tensors, ja, sa)
	if me == rb:
		_pack(tensors, jb, sb)
	dist.broadcast(sa, src=g.ranks[ra], group=g.device_group)
	dist.broadcast(sb, src=g.ranks[rb], group=g.device_group)
	if me in (ra, rb):
		_unpack(tensors, ja if me == ra else jb, sb if me == ra else sa)


@triton.jit
def _bf16_plan_kernel(
	ids_ptr,
	out_ptr,
	cnt_ptr,
	scratch_ptr,
	rep_e_ptr,
	n,
	me,
	offset,
	S: tl.constexpr,
	R: tl.constexpr,
	NJ: tl.constexpr,
	NE: tl.constexpr,
	P: tl.constexpr,
	A: tl.constexpr,
	B: tl.constexpr,
	BLOCK: tl.constexpr,
):
	e_idx = tl.arange(0, NE)
	cnt = tl.zeros([NE], dtype=tl.int32)
	for start in range(0, n, BLOCK):
		offs = start + tl.arange(0, BLOCK)
		e = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
		ok = (offs < n) & (e >= 0) & (e < NE)
		cnt += tl.histogram(tl.where(ok, e, 0), NE, mask=ok)
	tl.store(cnt_ptr + e_idx, tl.load(cnt_ptr + e_idx) + cnt)
	t = tl.sum(tl.reshape(tl.where(cnt > 0, A + B * cnt, 0).to(tl.int64), [R, P]), axis=1)
	r = tl.arange(0, R)
	j = tl.arange(0, NJ)
	re = tl.load(rep_e_ptr + j, mask=j < R * S, other=-1)
	rc = tl.where((re >= 0) & (re < NE), re, 0)
	cj = tl.gather(cnt, rc, 0)
	oj = tl.where((re >= 0) & (re < NE) & (cj > 0), rc // P, -1)
	wj = tl.where(oj >= 0, A + B * cj, 0).to(tl.int64)
	hj = tl.where(j < R * S, j // S, 0)
	th = tl.gather(t, hj, 0)
	moved = j < 0
	it = 0
	go = True
	while go & (it <= R * S):
		it += 1
		kt = tl.max(t * R + (R - 1 - r), axis=0)
		tb = kt // R
		rb = R - 1 - kt % R
		g = tl.where((~moved) & (oj == rb) & (hj != rb), tb - tl.maximum(tb - wj, th + wj), 0)
		kg = tl.max((g << 40) | ((NJ - 1 - j).to(tl.int64) << 32) | wj, axis=0)
		go = (kg >> 40) > 0
		js = NJ - 1 - ((kg >> 32) & 0xFF)
		dt = tl.where(go, kg & 0xFFFFFFFF, 0)
		t = t - tl.where(r == rb, dt, 0) + tl.where(r == js // S, dt, 0)
		th = th - tl.where(hj == rb, dt, 0) + tl.where(hj == js // S, dt, 0)
		moved = moved | ((j == js) & go)
	tl.store(scratch_ptr + e_idx, tl.where((e_idx >= offset) & (e_idx < offset + P), e_idx - offset, -1))
	tl.debug_barrier()
	tl.store(scratch_ptr + rc, tl.where(hj == me, P + j % S, -1), mask=moved)
	tl.debug_barrier()
	for start in range(0, n, BLOCK):
		offs = start + tl.arange(0, BLOCK)
		e = tl.load(ids_ptr + offs, mask=offs < n, other=-1)
		ok = (offs < n) & (e >= 0) & (e < NE)
		v = tl.load(scratch_ptr + tl.where(ok, e, 0), mask=ok, other=-1)
		tl.store(out_ptr + offs, tl.where(ok, v, -1), mask=offs < n)


def bf16_slots(num_local_experts, num_experts):
	return BF16_SLOTS if torch.cuda.get_device_capability()[0] == 9 and num_local_experts < num_experts else 0


def bf16_arm(layer):
	from sglang.srt.runtime_context import get_parallel

	if layer.gate_up_proj.shape[0] == layer.num_local_experts:
		return
	g, dev = get_parallel().tp_group, layer.gate_up_proj.device
	layer._bf16_help = st = types.SimpleNamespace(
		rank=g.rank_in_group,
		group=g,
		offset=layer.local_expert_offset,
		rep_e=torch.full((32,), -1, dtype=torch.int32, device=dev),
		scratch=torch.empty(256, dtype=torch.int32, device=dev),
		counts=torch.zeros(256, dtype=torch.int32, device=dev),
		hist=torch.zeros(256, dtype=torch.float64),
		table=[-1] * 32,
	)
	for n in (1, 2):
		bf16_plan(layer, torch.zeros((n, 8), dtype=torch.int32, device=dev))
	torch.cuda.current_stream().synchronize()
	st.counts.zero_()
	layer.down_proj.config_num_experts = layer.num_local_experts
	_BF16.append(layer)


def bf16_plan(layer, topk_ids):
	st = getattr(layer, "_bf16_help", None)
	if st is None or topk_ids.shape[0] > BF16_HELP_TOKENS:
		return None
	flat = topk_ids.reshape(-1).to(torch.int32).contiguous()
	out = torch.empty_like(flat)
	_bf16_plan_kernel[(1,)](
		flat,
		out,
		st.counts,
		st.scratch,
		st.rep_e,
		flat.numel(),
		st.rank,
		st.offset,
		S=BF16_SLOTS,
		R=8,
		NJ=32,
		NE=256,
		P=32,
		A=BF16_A,
		B=BF16_B,
		BLOCK=1024,
		num_warps=8,
	)
	return out.view(topk_ids.shape)


def _bf16_table(hist, prev):
	S = BF16_SLOTS
	if float(hist.sum()) <= 0:
		return list(prev)
	le = (hist / hist.sum()).tolist()
	avg = [sum(le[r * 32 : (r + 1) * 32]) for r in range(8)]
	top = [e for r in range(8) for e in sorted(range(r * 32, (r + 1) * 32), key=lambda e: (-le[e], e))[:S]]
	assign, cnt = {}, [0] * 8
	for e in sorted(top, key=lambda e: (-le[e], e)):
		cands = [r for r in range(8) if r != e // 32 and cnt[r] < S]
		if le[e] <= 0 or not cands:
			continue
		hr = min(cands, key=lambda r: (avg[r], r))
		assign[e], cnt[hr] = hr, cnt[hr] + 1
		avg[hr] += le[e] / 2
		avg[e // 32] -= le[e] / 2
	table = []
	for hr in range(8):
		mine = [e for e, x in assign.items() if x == hr]
		keep = [v if v in mine else -1 for v in prev[hr * S : (hr + 1) * S]]
		rest = [e for e in mine if e not in keep]
		table += [v if v >= 0 or not rest else rest.pop(0) for v in keep]
	return table


def _bf16_replan():
	if not _BF16:
		return
	_staging([getattr(_State.order[0], n) for n in _PARAMS])
	stage = _State.staging
	for layer in _BF16:
		st = layer._bf16_help
		counts = st.counts.clone()
		dist.all_reduce(counts, group=st.group.device_group)
		st.counts.zero_()
		st.hist.mul_(0.5).add_(counts.to(torch.float64).cpu())
		table = _bf16_table(st.hist, st.table)
		st.rep_e.copy_(torch.tensor([v if v == o else -1 for v, o in zip(table, st.table)], dtype=torch.int32))
		for j, (old, e) in enumerate(zip(st.table, table)):
			if e < 0 or e == old:
				continue
			for w in (layer.gate_up_proj, layer.down_proj):
				src, dst = (w.data[i].view(-1).view(torch.uint8).split(stage.numel()) for i in (e % 32, 32 + j % BF16_SLOTS))
				for s, d in zip(src, dst):
					b = stage[: s.numel()]
					if st.rank == e // 32:
						b.copy_(s)
					dist.broadcast(b, src=st.group.ranks[e // 32], group=st.group.device_group)
					if st.rank == j // BF16_SLOTS:
						d.copy_(b)
		torch.cuda.current_stream().synchronize()
		st.table = table
		st.rep_e.copy_(torch.tensor(table, dtype=torch.int32))
