# Adaptive expert-parallel re-placement for Muse Spark on one node, and per-forward expert help through its replica slots.
from __future__ import annotations
import logging
import time
from typing import Optional
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from sglang.srt.environ import envs
from sglang.srt.utils.common import print_info_once
from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok
logger = logging.getLogger(__name__)
FIRST_PLANS = (1024, 2048, 4096, 8192)
REPLAN_EVERY = 8192
MAX_SWAPS = 12
MAX_SWAPS_LATER = 4
DECAY = 0.5
DECODE_WEIGHT = 0.6
_DECODE_MAX_ROUTES = 256 * 8
_BLOCK_ROWS = 16
_COUNT_BINS = 64
_PARAMS = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2", "w2_weight", "w2_weight_scale", "w2_weight_scale_2",)
_PARAMS_W4A16 = ("w13_weight", "w13_weight_scale_2", "w2_weight", "w2_weight_scale_2")
def expert_params(layer):
	return _PARAMS_W4A16 if layer._moe_w4a16 else _PARAMS
@triton.jit(
	do_not_specialize=["n_routes"]
)
def _count_kernel(
	ids_ptr,
	n_routes,
	map_ptr,
	cnt_ptr,
	cls,
	NB: tl.constexpr,
	BLOCK: tl.constexpr,
	BROWS: tl.constexpr,
):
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
		tl.store(cnt_ptr + b, c + (tot + (BROWS - 1)) // BROWS, mask=b >= 1)
class _State:
	order: list = []
	slots = None
	hist = None
	rank = 0
	world = 1
	group = None
	plans = 0
	next_plan = FIRST_PLANS[0]
	disabled = False
	staging = None
	served = False
	peer_stage = None
def enabled():
	return not _State.disabled
def arm(layer):
	if not enabled() or getattr(layer, "_expert_map", None) is None: return
	from sglang.srt.runtime_context import get_parallel
	g = get_parallel().tp_group
	per = layer.w13_weight.shape[0]
	if g.world_size < 2 or per * g.world_size != layer._expert_map.numel(): return
	if per >= _COUNT_BINS:
		print_info_once(f"Muse Spark EP re-placement: not armed, {per} slots")
		return
	if not _State.order and not _agree(g, _build_count(layer)):
		_State.disabled = True
		logger.warning("Muse Spark EP re-placement: not armed: the count kernel did not build on every rank")
		return
	layer._ep_counts = torch.zeros(3 * _COUNT_BINS, dtype=torch.int32, device=layer.w13_weight.device)
	_State.order.append(layer)
	_State.rank, _State.world, _State.group = g.rank_in_group, g.world_size, g
	_arm_help(layer)
	_arm_peer_fill(layer)
	if _State.peer_stage is None:
		_State.peer_stage = _peer_staging(sum(getattr(layer, n)[0].numel() * getattr(layer, n).element_size() for n in expert_params(layer)))
def _build_count(layer):
	try:
		ids = torch.zeros(1, dtype=torch.int32, device=layer.w13_weight.device)
		cnt = torch.zeros(3 * _COUNT_BINS, dtype=torch.int32, device=ids.device)
		_count(ids, 1, layer._expert_map, cnt, 0)
		return True
	except Exception as e:
		logger.warning("Muse Spark EP re-placement: count kernel unavailable on this rank: %s", e)
		return False
def _agree(g, ok):
	return all_ranks_ok(g.cpu_group, ok)
def _arm_help(layer):
	slots = configured_slots()
	per = layer.w13_weight.shape[0]
	if per + slots >= _COUNT_BINS: return
	st = None
	try:
		if getattr(layer, "_fused_w4a16", False):
			st = HelpState(layer, slots, expert_params(layer), _State.world, _State.rank)
			compile_at_load(layer, st)
	except Exception as e:
		logger.warning("Muse Spark EP help: not armed: %s", e)
		st = None
	armed = [int(st is not None), int(st is not None and st.plan_out is not None)]
	if not _same_on_all_ranks(armed, "cpu") or st is None:
		if st is not None: logger.warning("Muse Spark EP help: not armed: another rank could not arm this layer")
		return
	layer._ep_help = st
def count(experts, topk_ids):
	if not enabled() or experts._ep_counts is None: return
	ids = topk_ids.reshape(-1)
	if ids.dtype != torch.int32 or not ids.is_contiguous(): ids = ids.to(torch.int32).contiguous()
	n = ids.numel()
	_count(ids, n, experts._expert_map, experts._ep_counts, 0 if n <= _DECODE_MAX_ROUTES else _COUNT_BINS)
def _count(ids, n, emap, cnt, cls):
	_count_kernel[(max(1, triton.cdiv(n, 1024)),)](ids, n, emap, cnt, cls, NB=_COUNT_BINS, BLOCK=1024, BROWS=_BLOCK_ROWS, num_warps=4)
def on_forward(step):
	if not enabled() or not _State.order: return
	if not _State.served:
		_State.served = True
		for x in _State.order: x._ep_counts.zero_()
		clear_speed()
	if step < _State.next_plan: return
	_State.next_plan = next((s for s in FIRST_PLANS if s > step), step + REPLAN_EVERY)
	try: _replan()
	except Exception as e:
		_State.disabled = True
		stop(_State.order)
		logger.warning("Muse Spark EP re-placement: re-plan failed, stopped: %s", e)
def _plan_swaps(load_e, slots, max_swaps):
	per = slots.shape[1]
	p = load_e[slots]
	out = []
	for _ in range(max_swaps):
		rl = p.sum(1)
		ra = int(torch.argmax(rl))
		rb = int(torch.argmin(rl))
		d = float(rl[ra] - rl[rb])
		if d <= 0: break
		diff = p[ra][:, None] - p[rb][None, :]
		gain = torch.minimum(diff, d - diff)
		best = float(gain.max())
		if best <= max(0.02 * d, 0.005 * float(rl.mean())): break
		ja, jb = divmod(int(torch.argmax(gain)), per)
		out.append((ra, ja, rb, jb))
		p[[ra, rb], [ja, jb]] = p[[rb, ra], [jb, ja]]
	return out
def _replan():
	t0 = time.perf_counter()
	g = _State.group
	L, R = len(_State.order), _State.world
	if _State.slots is None:
		per = _State.order[0].w13_weight.shape[0]
		_State.slots = torch.arange(R * per).view(1, R, per).repeat(L, 1, 1)
		_State.hist = torch.zeros((2, L, R, per), dtype=torch.float64)
	per = _State.slots.shape[2]
	local = torch.stack([x._ep_counts[: 2 * _COUNT_BINS] for x in _State.order], 1)
	local = local.view(2, _COUNT_BINS, L)[:, 1 : per + 1].mT
	gathered = torch.empty((R, 2, L, per), dtype=torch.int32, device=local.device)
	dist.all_gather_into_tensor(gathered, local.contiguous(), group=g.device_group)
	for x in _State.order: x._ep_counts.zero_()
	_State.hist.mul_(DECAY).add_(gathered.permute(1, 2, 0, 3).to(torch.float64).cpu())
	plans = []
	limit = MAX_SWAPS if _State.plans == 0 else MAX_SWAPS_LATER
	for l in range(L):
		mix = torch.zeros((R, per), dtype=torch.float64)
		for c, w in ((0, DECODE_WEIGHT), (1, 1.0 - DECODE_WEIGHT)):
			h = _State.hist[c, l]
			if float(h.sum()) > 0: mix += w * h / h.sum()
		load_e = mix.reshape(-1)[_State.slots[l].reshape(-1).argsort()]
		plans.append(_plan_swaps(load_e, _State.slots[l], limit))
	flat = [_stage()] + [v for l, sw in enumerate(plans) for s in sw for v in (l,) + s]
	if not _same_on_all_ranks(flat, local.device):
		_State.disabled = True
		logger.warning("Muse Spark EP re-placement: plans differ across ranks, stopped")
		return
	swaps = 0
	for l, sw in enumerate(plans):
		if not sw: continue
		layer = _State.order[l]
		peer = _peer_swaps(layer, sw)
		for ra, ja, rb, jb in sw:
			if not peer: _swap(layer, ra, ja, rb, jb)
			s, h = _State.slots[l], _State.hist[:, l]
			s[[ra, rb], [ja, jb]] = s[[rb, ra], [jb, ja]]
			h[:, [ra, rb], [ja, jb]] = h[:, [rb, ra], [jb, ja]]
			swaps += 1
		m = torch.full((layer._expert_map.numel(),), -1, dtype=layer._expert_map.dtype)
		m[_State.slots[l][_State.rank]] = torch.arange(per, dtype=layer._expert_map.dtype)
		layer._expert_map.copy_(m)
	_State.plans += 1
	torch.cuda.current_stream().synchronize()
	logger.info("Muse Spark EP re-placement: re-plan #%d: %d swaps, %.1f ms", _State.plans, swaps, 1e3 * (time.perf_counter() - t0))
	_update_speed(local.device)
	_place_replicas()
def _update_speed(device):
	R, g = _State.world, _State.group
	sums = drain_speed()
	every = [torch.zeros(3, dtype=torch.float64) for _ in range(R)]
	dist.all_gather(every, torch.tensor(sums, dtype=torch.float64), group=g.cpu_group)
	st = torch.stack(every)
	ok = float(st[:, 2].min()) >= 2 * len(_State.order) and float(st[:, 1].min()) > 0
	if not _agree(g, ok): return
	per = st[:, 0] / st[:, 1]
	if not _agree(g, float(per.mean()) > 0): return
	vals = compute_weights(per, R)
	if not _same_on_all_ranks(vals, device): return
	set_weights(vals, device, triton.next_power_of_2(R))
	logger.info("Muse Spark EP pace: re-plan #%d weights %s", _State.plans, vals)
def _same_on_all_ranks(values, device):
	flat = torch.tensor(values or [0], dtype=torch.int64)
	chk = int((flat * torch.arange(1, flat.numel() + 1)).sum()) % (1 << 40)
	t = torch.tensor([chk, -chk], dtype=torch.int64, device=device)
	g = _State.group
	dist.all_reduce(t, op=dist.ReduceOp.MAX, group=g.cpu_group if device == "cpu" else g.device_group)
	return int(t[0]) == -int(t[1])
def _place_replicas():
	layers = [(l, x) for l, x in enumerate(_State.order) if x._ep_help is not None]
	if not layers: return
	t0 = time.perf_counter()
	tables = {l: _replica_table(l, x._ep_help) for l, x in layers}
	flat = [v + 1 for l, _ in layers for v in tables[l]]
	if not _same_on_all_ranks(flat, layers[0][1].w13_weight.device):
		stop([x for _, x in layers])
		logger.warning("Muse Spark EP help: replica tables differ across ranks, help stopped")
		return
	fills = 0
	peer = []
	for l, x in layers:
		st = x._ep_help
		for jj, (old, new) in enumerate(zip(st.table, tables[l])):
			if new >= 0 and new != old:
				ro, jo = (_State.slots[l] == new).nonzero()[0].tolist()
				if st.peer is None: _copy_to_replica(x, st, ro, jo, jj // st.slots, jj % st.slots)
				else: peer.append((x, st, ro, jo, jj // st.slots, jj % st.slots))
				fills += 1
		st.table = tables[l]
		slots_l = _State.slots[l].reshape(-1)
		st.owner.copy_(slots_l.argsort() // _State.slots.shape[2])
		st.rep_e.copy_(torch.tensor(st.table + [-1] * (st.nj - len(st.table))))
		rep_idx = torch.full_like(slots_l, -1)
		for j, e in enumerate(st.table):
			if e >= 0: rep_idx[e] = j
		st.rep_idx.copy_(rep_idx)
		st.ready = True
	_peer_fill(peer)
	torch.cuda.current_stream().synchronize()
	logger.info("Muse Spark EP help: re-plan #%d filled %d replicas in %.1f ms%s", _State.plans, fills, 1e3 * (time.perf_counter() - t0), " (peer copies)" if peer else "")
def _arm_peer_fill(layer):
	st = getattr(layer, "_ep_help", None)
	if st is not None: st.peer = None
	if configured_slots() and all_ranks_ok(_State.group.cpu_group, st is not None): st.peer = _symmetric_replicas(st)
def _symmetric_replicas(st):
	import torch.distributed._symmetric_memory as symm_mem
	from sglang.srt.utils.common import temp_set_env
	offs, total = [], 0
	for t in st.tensors:
		offs.append(total)
		total += -(-t.numel() * t.element_size() // 256) * 256
	buf = h = None
	with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
		try: buf = symm_mem.empty((total,), dtype=torch.uint8, device=st.tensors[0].device)
		except Exception as e: print_info_once(f"Muse Spark EP help: replica slots stay private ({e})")
		if not all_ranks_ok(_State.group.cpu_group, buf is not None): return None
		try: h = symm_mem.rendezvous(buf, _State.group.device_group.group_name)
		except Exception as e: print_info_once(f"Muse Spark EP help: replica slots stay private ({e})")
		if not all_ranks_ok(_State.group.cpu_group, h is not None): return None
	for (n, t), o in zip(list(st.replicas.items()), offs):
		v = buf[o : o + t.numel() * t.element_size()].view(t.dtype).view(t.shape)
		v.copy_(t)
		st.replicas[n] = v
	st.tensors = list(st.replicas.values())
	print_info_once("Muse Spark EP help: replica slots in symmetric memory, filled by their owners")
	return h, [h.get_buffer(r, [total], torch.uint8) for r in range(_State.world)], offs
_FILL_STREAMS: list = []
def _peer_fill(fills):
	if not fills: return
	cur = torch.cuda.current_stream()
	if not _FILL_STREAMS: _FILL_STREAMS.extend(torch.cuda.Stream() for _ in range(_State.world))
	for s in _FILL_STREAMS: s.wait_stream(cur)
	for layer, st, ro, jo, rh, jh in fills:
		if ro != _State.rank: continue
		_, views, offs = st.peer
		with torch.cuda.stream(_FILL_STREAMS[rh]):
			for src, rep, o in zip([getattr(layer, n) for n in expert_params(layer)], st.tensors, offs):
				b = rep[0].numel() * rep.element_size()
				views[rh][o + jh * b : o + (jh + 1) * b].copy_(src[jo].reshape(-1).view(torch.uint8))
	for s in _FILL_STREAMS: cur.wait_stream(s)
	dist.all_reduce(torch.zeros(1, dtype=torch.int32, device=cur.device), group=_State.group.device_group)
def _replica_table(l, st):
	R, S = _State.world, st.slots
	h = _State.hist[1, l]
	if float(h.sum()) <= 0: return list(st.table)
	slots_l, h = _State.slots[l], h / h.sum()
	le = dict(zip(slots_l.reshape(-1).tolist(), h.reshape(-1).tolist()))
	w = pace_vals(R)
	avg = [float(x.sum()) * wr for x, wr in zip(h, w)]
	top = [sorted((-le[e], e, r) for e in slots_l[r].tolist())[:S] for r in range(R)]
	assign, cnt = {}, [0] * R
	held = {e: j // S for j, e in enumerate(st.table) if e >= 0}
	for v, e, o in sorted(sum(top, []), key=lambda c: (c[0] >= 0 or held.get(c[1], c[2]) == c[2], c)):
		if v >= 0: break
		cands = [r for r in range(R) if r != o and cnt[r] < S]
		if cands:
			hr = held[e] if held.get(e, o) != o else min(cands, key=lambda r: (avg[r], r))
			assign[e] = hr
			cnt[hr] += 1
			avg[hr] -= v / 2 * w[hr]
			avg[o] += v / 2 * w[o]
	table = [e if assign.get(e) == j // S else -1 for j, e in enumerate(st.table)]
	for e, hr in assign.items():
		if e not in table: table[table.index(-1, hr * S)] = e
	return table
def _stage():
	try: return max(_staging([getattr(x, n) for n in expert_params(x)])[0].numel() for x in _State.order)
	except torch.cuda.OutOfMemoryError: return -1
def _staging(tensors):
	nbytes = sum(t[0].numel() * t.element_size() for t in tensors)
	if _State.staging is None or _State.staging.numel() < 2 * nbytes:
		_State.staging = torch.empty(2 * nbytes, dtype=torch.uint8, device=tensors[0].device)
	return _State.staging[:nbytes], _State.staging[nbytes : 2 * nbytes]
def _pack(tensors, j, out):
	torch.cat([t[j].reshape(-1).view(torch.uint8) for t in tensors], out=out)
def _unpack(tensors, j, src):
	off = 0
	for t in tensors:
		v = t[j].reshape(-1).view(torch.uint8)
		v.copy_(src[off : off + v.numel()])
		off += v.numel()
def _bcast(tensors, src, j, buf):
	if _State.rank == src: _pack(tensors, j, buf)
	dist.broadcast(buf, src=_State.group.ranks[src], group=_State.group.device_group)
def _copy_to_replica(layer, st, ro, jo, rh, jh):
	tensors = [getattr(layer, n) for n in expert_params(layer)]
	sa, _ = _staging(tensors)
	_bcast(tensors, ro, jo, sa)
	if _State.rank == rh: _unpack(st.tensors, jh, sa)
def _swap(layer, ra, ja, rb, jb):
	me = _State.rank
	tensors = [getattr(layer, n) for n in expert_params(layer)]
	sa, sb = _staging(tensors)
	_bcast(tensors, ra, ja, sa)
	_bcast(tensors, rb, jb, sb)
	if me == ra: _unpack(tensors, ja, sb)
	elif me == rb: _unpack(tensors, jb, sa)
_PEER_SLOTS = 4
def _peer_staging(nbytes):
	import torch.distributed._symmetric_memory as symm_mem
	from sglang.srt.utils.common import temp_set_env
	g, buf, h = _State.group, None, None
	with temp_set_env(TORCH_SYMM_MEM_DISABLE_MULTICAST="1"):
		try: buf = symm_mem.empty((_PEER_SLOTS * nbytes,), dtype=torch.uint8, device=_State.order[0].w13_weight.device)
		except Exception as e: print_info_once(f"Muse Spark EP re-placement: swaps stay broadcasts ({e})")
		if not all_ranks_ok(g.cpu_group, buf is not None): return False
		try: h = symm_mem.rendezvous(buf, g.device_group.group_name)
		except Exception as e: print_info_once(f"Muse Spark EP re-placement: swaps stay broadcasts ({e})")
		if not all_ranks_ok(g.cpu_group, h is not None): return False
	print_info_once("Muse Spark EP re-placement: swaps by peer copies through a symmetric staging")
	return nbytes, [h.get_buffer(r, [_PEER_SLOTS * nbytes], torch.uint8) for r in range(_State.world)], h, buf
def _peer_swaps(layer, sw):
	tensors = [getattr(layer, n) for n in expert_params(layer)]
	nbytes = sum(t[0].numel() * t.element_size() for t in tensors)
	if not _State.peer_stage or nbytes > _State.peer_stage[0]: return False
	src = {}
	for ra, ja, rb, jb in sw:
		a, b = (ra, ja), (rb, jb)
		src[a], src[b] = src.get(b, b), src.get(a, a)
	groups, left = [], {p: q for p, q in src.items() if p != q}
	while left:
		cyc, p = [], next(iter(left))
		while p in left:
			cyc.append(p)
			p = left.pop(p)
		use = [sum(1 for q in cyc if q[0] == r) for r in range(_State.world)]
		if max(use) > _PEER_SLOTS: return False
		if not groups or any(a + b > _PEER_SLOTS for a, b in zip(groups[-1][1], use)): groups.append(([], [0] * _State.world))
		groups[-1][0].extend(cyc)
		groups[-1][1][:] = [a + b for a, b in zip(groups[-1][1], use)]
	me, views = _State.rank, _State.peer_stage[1]
	cur = torch.cuda.current_stream()
	if not _FILL_STREAMS: _FILL_STREAMS.extend(torch.cuda.Stream() for _ in range(_State.world))
	flag = torch.zeros(1, dtype=torch.int32, device=cur.device)
	for cyc, _ in groups:
		slot, k = {}, [0] * _State.world
		for p in cyc:
			slot[p] = k[p[0]]
			k[p[0]] += 1
		for s in _FILL_STREAMS: s.wait_stream(cur)
		for p in cyc:
			q = src[p]
			if q[0] == me:
				off = slot[p] * nbytes
				with torch.cuda.stream(_FILL_STREAMS[p[0]]):
					for t in tensors:
						v = t[q[1]].reshape(-1).view(torch.uint8)
						views[p[0]][off : off + v.numel()].copy_(v)
						off += v.numel()
		for s in _FILL_STREAMS: cur.wait_stream(s)
		dist.all_reduce(flag, group=_State.group.device_group)
		for p in cyc:
			if p[0] == me: _unpack(tensors, p[1], views[me][slot[p] * nbytes : (slot[p] + 1) * nbytes])
		dist.all_reduce(flag, group=_State.group.device_group)
	return True
CUT_BLOCKS = 64
MIN_TOKENS = 4096
_UNIT = 1024
_MIN_MARK_TOKENS = 2 * MIN_TOKENS
class _S:
	w: Optional[torch.Tensor] = None
	u: Optional[torch.Tensor] = None
	vals: list = []
	cur = None
	pend: list = []
	sums = [0.0, 0.0, 0.0]
def pace_vals(world):
	if len(_S.vals) != world: return [_UNIT] * world
	return list(_S.vals)
def clear_speed():
	_S.cur = None
	_S.pend.clear()
	_S.sums = [0.0, 0.0, 0.0]
def reset_speed():
	clear_speed()
	_S.vals = []
	if _S.w is not None: _S.w.fill_(_UNIT)
def mark(stage, num_tokens=0, local_ids=None):
	if torch.cuda.is_current_stream_capturing():
		_S.cur = None
		return
	if stage == "a":
		if num_tokens < _MIN_MARK_TOKENS or local_ids is None:
			_S.cur = None
			return
		ev = torch.cuda.Event(enable_timing=True)
		ev.record()
		_S.cur = (ev, (local_ids >= 0).sum())
		return
	if _S.cur is None: return
	a, r = _S.cur
	_S.cur = None
	b = torch.cuda.Event(enable_timing=True)
	b.record()
	_S.pend.append((a, b, r))
	if len(_S.pend) >= MIN_TOKENS: _drain()
def _drain():
	done, keep = [], []
	for x in _S.pend: (done if x[1].query() else keep).append(x)
	_S.pend = keep
	if done:
		routes = float(torch.stack([r for _, _, r in done]).sum().item())
		elapsed = sum(a.elapsed_time(b) for a, b, _ in done)
		_S.sums = [_S.sums[0] + elapsed, _S.sums[1] + routes, _S.sums[2] + len(done)]
def drain_speed():
	_drain()
	return list(_S.sums)
def compute_weights(per, world):
	lo, hi = _UNIT // 2, 2 * _UNIT
	prev = _S.vals if len(_S.vals) == world else [_UNIT] * world
	raw = (_UNIT * per / per.mean()).tolist()
	v = [min(hi, max(lo, round((x + t) / 2))) for x, t in zip(prev, raw)]
	shift = _UNIT - round(sum(v) / world)
	return [min(hi, max(lo, x + shift)) for x in v]
def set_weights(vals, device, rp):
	_ensure_w(device, max(rp, len(vals)))
	_S.vals = list(vals)
	_S.w[: len(vals)].copy_(torch.tensor(vals, dtype=torch.int32, device=device))
	_S.sums = [0.0, 0.0, 0.0]
def _ensure_w(device, n):
	if _S.w is None or _S.w.device != device or _S.w.numel() < n:
		_S.w = torch.full((n,), _UNIT, dtype=torch.int32, device=device)
		_S.u = torch.full((n,), _UNIT, dtype=torch.int32, device=device)
		if _S.vals:
			k = min(len(_S.vals), n)
			_S.w[:k].copy_(torch.tensor(_S.vals[:k], dtype=torch.int32, device=device))
@triton.jit(do_not_specialize=["n_routes", "tb"])
def _hist_kernel(
	ids_ptr,
	n_routes,
	rep_idx_ptr,
	g_ptr,
	bh_ptr,
	tb,
	TOPK: tl.constexpr,
	NE: tl.constexpr,
	NTB: tl.constexpr,
	BLOCK: tl.constexpr,
	NJ: tl.constexpr,
	K: tl.constexpr = 8,
):
	offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
	m = offs < n_routes
	e = tl.load(ids_ptr + offs, mask=m, other=0)
	ok = m & (e >= 0) & (e < NE)
	e = tl.where(ok, e, 0)
	h = tl.histogram(tl.where(ok, e, NE), 2 * NE)
	tl.atomic_add(g_ptr + tl.arange(0, 2 * NE), h, mask=tl.arange(0, 2 * NE) < NE)
	j = tl.load(rep_idx_ptr + e, mask=ok, other=-1)
	rep = ok & (j >= 0)
	blk = tl.minimum((offs // TOPK) // tb, NTB - 1)
	b0 = tl.minimum((tl.program_id(0) * BLOCK // TOPK) // tb, NTB - 1)
	k = blk - b0
	tl.atomic_add(bh_ptr + j * NTB + blk, tl.full([BLOCK], 1, tl.int32), mask=rep & (k >= K))
	hb = tl.histogram(tl.where(rep & (k < K), j * K + k, NJ * K), 2 * NJ * K)
	q = tl.arange(0, 2 * NJ * K)
	tl.atomic_add(bh_ptr + (q // K) * NTB + tl.minimum(b0 + q % K, NTB - 1), hb, mask=(q < NJ * K) & (hb > 0))
@triton.jit(do_not_specialize=["me", "tb"])
def _plan_kernel(
	g_ptr,
	bh_ptr,
	owner_ptr,
	rep_e_ptr,
	cut_ptr,
	go_ptr,
	w_ptr,
	me,
	tb,
	S: tl.constexpr,
	R: tl.constexpr,
	RP: tl.constexpr,
	NE: tl.constexpr,
	NJ: tl.constexpr,
	NTB: tl.constexpr,
	ITERS: tl.constexpr,
	PAIR: tl.constexpr,
):
	e = tl.arange(0, NE)
	g = tl.load(g_ptr + e)
	own = tl.load(owner_ptr + e)
	r = tl.arange(0, RP)
	wr = tl.load(w_ptr + r, mask=r < R, other=1024)
	load = tl.sum(tl.where(own[None, :] == r[:, None], g[None, :], 0), axis=1) * wr
	big = (1 << 31) - 1
	j = tl.arange(0, NJ)
	re = tl.load(rep_e_ptr + j)
	valid = re >= 0
	rs = tl.where(valid, re, 0)
	left = tl.where(valid, tl.load(g_ptr + rs), 0)
	oj = tl.where(valid, tl.load(owner_ptr + rs), -1)
	hj = j // S
	wo = tl.sum(tl.where(r[None, :] == oj[:, None], wr[None, :], 0), axis=1)
	wh = tl.sum(tl.where(r[None, :] == hj[:, None], wr[None, :], 0), axis=1)
	denom = tl.maximum(wo + wh, 1)
	give = tl.zeros([NJ], dtype=tl.int32)
	for _ in range(ITERS):
		lm = tl.where(r < R, load, -1)
		b = tl.argmax(lm, axis=0)
		ol = tl.sum(tl.where(r[None, :] == oj[:, None], load[None, :], 0), axis=1)
		hl = tl.sum(tl.where(r[None, :] == hj[:, None], load[None, :], 0), axis=1)
		xs = tl.where(valid & (hj < R), tl.minimum(left, tl.maximum(ol - hl, 0) // denom), 0)
		kb = tl.where((oj == b) & (xs > 0), hl, big)
		kmin = tl.min(kb, axis=0)
		if PAIR:
			gp = tl.where(xs > 0, xs * wo, -1)
			js = tl.where(kmin < big, tl.argmin(kb, axis=0), tl.argmax(gp, axis=0))
			x = tl.sum(tl.where(j == js, xs, 0), axis=0)
		else:
			js = tl.argmin(kb, axis=0)
			x = tl.where(kmin < big, tl.sum(tl.where(j == js, xs, 0), axis=0), 0)
		os = tl.sum(tl.where(j == js, oj, 0), axis=0)
		hs = js // S
		wos = tl.sum(tl.where(j == js, wo, 0), axis=0)
		whs = tl.sum(tl.where(j == js, wh, 0), axis=0)
		load = load + tl.where(r == hs, x * whs, 0) - tl.where(r == os, x * wos, 0)
		left = left - tl.where(j == js, x, 0)
		give = give + tl.where(j == js, x, 0)
	t = tl.arange(0, NTB)
	bh = tl.load(bh_ptr + j[:, None] * NTB + t[None, :])
	suffix = tl.sum(bh, axis=1)[:, None] - tl.cumsum(bh, axis=1) + bh
	c = NTB - tl.sum((suffix <= give[:, None]).to(tl.int32), axis=1)
	given = tl.sum(tl.where(t[None, :] >= c[:, None], bh, 0), axis=1)
	tl.store(cut_ptr + j, c * tb)
	mine = tl.sum(tl.where(valid & (hj == me), given, 0), axis=0)
	tl.store(go_ptr, (mine > 0).to(tl.int32))
	tl.store(g_ptr + e, tl.zeros([NE], dtype=tl.int32))
	tl.store(
		bh_ptr + j[:, None] * NTB + t[None, :], tl.zeros([NJ, NTB], dtype=tl.int32)
	)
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
	moved = (j >= 0) & ((offs // TOPK) >= cut)
	loc = tl.where(moved, tl.where(j // S == me, P + j % S, -1), loc)
	tl.store(out_ptr + offs, loc, mask=m)
class HelpState:
	def __init__(self, layer, slots, params, world, rank):
		dev = layer.w13_weight.device
		self.slots, self.world, self.rank = slots, world, rank
		self.local = layer.w13_weight.shape[0]
		self.num_experts = layer._expert_map.numel()
		self.nj = triton.next_power_of_2(world * slots)
		self.replicas = {}
		for n in params:
			p = getattr(layer, n).data
			rep = torch.empty((slots,) + tuple(p.shape[1:]), dtype=p.dtype, device=dev)
			rep.copy_(p[:1].expand_as(rep))
			self.replicas[n] = rep
		self.tensors = [self.replicas[n] for n in params]
		ne = self.num_experts
		self.tables = torch.full((2 * ne + self.nj,), -1, dtype=torch.int32, device=dev)
		self.owner, self.rep_idx, self.rep_e = self.tables.split((ne, ne, self.nj))
		self.g = torch.zeros(self.num_experts, dtype=torch.int32, device=dev)
		self.bh = torch.zeros(self.nj * CUT_BLOCKS, dtype=torch.int32, device=dev)
		self.cut = torch.zeros(self.nj, dtype=torch.int32, device=dev)
		self.go = torch.zeros(1, dtype=torch.int32, device=dev)
		self.max_tokens = 0
		self.table = [-1] * (world * slots)
		self.ready = False
		self.pending = False
		self.plan_out = None
def configured_slots():
	return 3
def plan_ids(experts, ids, hidden_states):
	from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill as marlin_prefill
	st = experts._ep_help
	num_tokens = ids.shape[0]
	if (st is None or not st.ready or not enabled() or not MIN_TOKENS <= num_tokens <= st.max_tokens or not marlin_prefill.supported(experts, num_tokens, hidden_states) or torch.cuda.is_current_stream_capturing()):
		return None
	out = _plan(experts, st, ids)
	st.pending = True
	return out
def decode_help(experts, num_tokens):
	from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as moe_w4a16
	st = experts._ep_help
	if st is None or st.plan_out is None or num_tokens > moe_w4a16.HELP_MAX_TOKENS or not enabled(): return None
	return st
def stop(layers):
	reset_speed()
	for x in layers:
		st = getattr(x, "_ep_help", None)
		if st is not None:
			st.ready = False
			st.table = [-1] * len(st.table)
			st.tables[st.num_experts :].fill_(-1)
def take(layer):
	st = layer._ep_help
	if st is None or not st.pending: return None
	st.pending = False
	return st
def compile_at_load(layer, st):
	from sglang.kernels.ops.moe import nvfp4_w4a16_moe_sm90 as fused_w4a16
	from sglang.srt.layers.muse_spark import muse_spark_marlin_prefill as marlin_prefill
	dev = layer.w13_weight.device
	_plan(layer, st, torch.zeros((1, layer.top_k), dtype=torch.int32, device=dev))
	if layer._moe_w4a16 and st.world * st.slots <= 32 and st.world <= 8 and st.num_experts <= 256:
		st.plan_out = torch.empty(st.num_experts + 32, dtype=torch.int32, device=dev)
		print_info_once("Muse Spark EP help: decode forwards move the busiest rank's replicated experts to their holders, " "planned per step on the GPU" + (", and between other ranks when that lowers their max" if envs.SGLANG_MUSE_SPARK_EP_HELP_PAIR_PLAN.get() else ""))
	st.max_tokens = fused_w4a16.max_tokens(layer.top_k, st.local + st.slots, marlin_prefill.size_k(layer), layer.intermediate_size_per_partition)
def _plan(experts, st, ids):
	num_tokens, topk = ids.shape
	flat = ids.reshape(-1)
	if flat.dtype != torch.int32 or not flat.is_contiguous(): flat = flat.to(torch.int32).contiguous()
	n = flat.numel()
	tb = -(-num_tokens // CUT_BLOCKS)
	block = 2048
	grid = (triton.cdiv(n, block),)
	_hist_kernel[grid](flat, n, st.rep_idx, st.g, st.bh, tb, TOPK=topk, NE=st.num_experts, NTB=CUT_BLOCKS, BLOCK=block, NJ=st.nj, num_warps=4)
	rp = triton.next_power_of_2(st.world)
	_ensure_w(flat.device, max(rp, st.world))
	paced = True
	_plan_kernel[(1,)](st.g, st.bh, st.owner, st.rep_e, st.cut, st.go, _S.w if paced else _S.u, st.rank, tb, S=st.slots, R=st.world, RP=rp, NE=st.num_experts, NJ=st.nj, NTB=CUT_BLOCKS, ITERS=(2 if paced else 1) * st.world * st.slots, PAIR=paced, num_warps=1)
	out = torch.empty((num_tokens, topk), dtype=torch.int32, device=flat.device)
	_map_kernel[grid](flat, out, n, experts._expert_map, st.rep_idx, st.cut, st.rank, tb, TOPK=topk, S=st.slots, P=st.local, NE=st.num_experts, BLOCK=block, num_warps=4)
	return out
