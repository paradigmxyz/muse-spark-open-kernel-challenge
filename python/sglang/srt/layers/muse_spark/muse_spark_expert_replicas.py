from __future__ import annotations

import functools
import logging
import operator
import os
import time
import zlib
from typing import Optional, Sequence

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.kernels.ops.moe import muse_spark_moe_s6_prefill as moe_s6_prefill
from sglang.kernels.ops.moe.muse_spark_s6_layout import HIDDEN, W2_BYTES, W13_BYTES
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_rank_agree import first_failed_step
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
 breakable_cuda_graph as bcg,
)
from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

logger = logging.getLogger(__name__)

SLOTS = 2
# Measured on H200 (S6 prefill expert GEMMs): a second call's ~105 us fixed cost is ~704 routes of ~0.15 us.
_RECV_COST_ROUTES = 704
_MIN_MOVE_ROUTES = 512
_PULL_ROUTES = 1024
# Measured on one H200: a planned call costs ~170-190 us (drain estimated), ~1,536 routes at ~0.124 us each.
_GATE_ROUTES = 1536
_GATE_MAX_SKIP = 32
_SELF_TEST_TIMEOUT_S = 120
_EQUAL = 1024
_W_STEP, _W_MAX, _W_ENTRY, _W_UP_GAP, _W_DOWN_GAP = 16, 1088, 32, 16, -40
_EVIDENCE_CHUNKS = 3
_MIN_TIMED_CALLS = 16


@triton.jit
def _plan_kernel(
 COUNTS,
 EXPERTS,
 OUT,
 RANKS: tl.constexpr,
 LOCAL: tl.constexpr,
 SLOTS: tl.constexpr,
 RECV_COST: tl.constexpr,
 MIN_MOVE: tl.constexpr,
 PULL: tl.constexpr,
):
 E: tl.constexpr = RANKS * LOCAL
 ex = tl.arange(0, E)
 rk = tl.arange(0, RANKS)
 rs = tl.arange(0, RANKS * SLOTS)
 cnt = tl.load(COUNTS + ex).to(tl.int32)
 w = tl.load(EXPERTS + 3 * E + rk).to(tl.int64)
 owner = ex // LOCAL
 load = tl.sum(tl.where(owner[None, :] == rk[:, None], cnt[None, :], 0), axis=1)
 base = load
 tl.store(OUT + RANKS * SLOTS + rk, load)
 used = tl.zeros([RANKS], tl.int32)
 pulls = tl.zeros([RANKS], tl.int32)
 recv = tl.full([E], -1, tl.int32)
 frac = tl.zeros([E], tl.int32)
 slot = tl.zeros([E], tl.int32)
 slot_expert = tl.full([RANKS * SLOTS], -1, tl.int32)
 go = tl.full([], 1, tl.int32)
 for _ in tl.static_range((RANKS - 1) * SLOTS):
  cost = load * w
  top = tl.max(cost, 0)
  busiest = tl.argmax(cost, 0)
  npull = tl.sum(tl.where(rk == busiest, pulls, 0), 0)
  fix = tl.where(used == 0, RECV_COST, 0)
  cand = (used < SLOTS) & (rk != busiest) & (PULL * (npull + 1) <= base)
  eff = tl.where(cand, (load + fix) * w, 2**62)
  target = tl.argmin(eff, 0)
  bottom = tl.min(eff, 0)
  hot = tl.where((owner == busiest) & (recv < 0), cnt, -1)
  expert = tl.argmax(hot, 0)
  routes = tl.max(hot, 0)
  pair = tl.sum(tl.where((rk == busiest) | (rk == target), w, 0), 0)
  move = tl.maximum(tl.minimum((top - bottom) // pair, routes), 0) // 64 * 64
  move = move.to(tl.int32)
  go = tl.where((move >= MIN_MOVE) & (bottom < 2**62), go, 0)
  take = (go != 0) & (rk == target)
  give = (go != 0) & (rk == busiest)
  tslot = tl.sum(tl.where(rk == target, used, 0), 0)
  tfix = tl.sum(tl.where(rk == target, fix, 0), 0)
  load = tl.where(give, load - move, load)
  load = tl.where(take, load + move + tfix, load)
  used = tl.where(take, used + 1, used)
  pulls = tl.where(give, pulls + 1, pulls)
  hit = (go != 0) & (ex == expert)
  recv = tl.where(hit, target, recv)
  frac = tl.where(hit, move * 4096 // tl.maximum(routes, 1), frac)
  slot = tl.where(hit, tslot, slot)
  new = (go != 0) & (rs == target * SLOTS + tslot)
  slot_expert = tl.where(new, expert, slot_expert)
 tl.store(EXPERTS + ex, recv)
 tl.store(EXPERTS + E + ex, frac)
 tl.store(EXPERTS + 2 * E + ex, slot)
 tl.store(OUT + rs, slot_expert)
 tl.store(OUT + RANKS * SLOTS + RANKS + rk, load)


@triton.jit
def _remap_kernel(IDS, LOCAL_IDS, EXPERTS, MAIN, REPLICA, n, rank, E: tl.constexpr):
 offs = tl.program_id(0) * 1024 + tl.arange(0, 1024)
 m = offs < n
 ids = tl.load(IDS + offs, mask=m, other=-1)
 valid = m & (ids >= 0) & (ids < E)
 e = tl.where(valid, ids, 0)
 recv = tl.load(EXPERTS + e, mask=valid, other=-1)
 frac = tl.load(EXPERTS + E + e, mask=valid, other=0)
 slot = tl.load(EXPERTS + 2 * E + e, mask=valid, other=0)
 # Knuth's multiplicative hash; arbitrary, any odd 32-bit constant spreads the route indices.
 moved = (
  valid & (recv >= 0) & ((((offs.to(tl.int64) * 2654435761) >> 20) & 4095) < frac)
 )
 loc = tl.load(LOCAL_IDS + offs, mask=m, other=-1)
 tl.store(MAIN + offs, tl.where(moved, -1, loc), mask=m)
 tl.store(REPLICA + offs, tl.where(moved & (recv == rank), slot, -1), mask=m)


class _Bank:
 def __init__(self, *, ipc, peers, gs, rank: int, max_routes: int):
  self.ipc, self.peers, self.gs, self.rank = ipc, peers, gs, rank
  self.world, device = len(peers[0]), gs.device
  i32 = dict(dtype=torch.int32, device=device)
  self.w13 = torch.empty((SLOTS, W13_BYTES), dtype=torch.uint8, device=device)
  self.w2 = torch.empty((SLOTS, W2_BYTES), dtype=torch.uint8, device=device)
  self.bank_gs = torch.ones((2, SLOTS), dtype=torch.bfloat16, device=device)
  self.counts = torch.empty(gs.shape[-1], device=device)
  self.experts = torch.empty((4, gs.shape[-1]), **i32)
  self.experts[3].fill_(_EQUAL)
  self.weights = [_EQUAL] * self.world
  self.speed: Optional[_SpeedWeights] = None
  self.out = torch.empty((self.world * (SLOTS + 2),), **i32)
  self.host = torch.empty(self.out.shape, dtype=torch.int32, pin_memory=True)
  self.ids = torch.empty((2, max_routes), **i32)
  self.stream = torch.cuda.Stream(device=device)
  self.planned, self.copied, self.free = (torch.cuda.Event() for _ in range(3))
  self.gate = {}

 def plan(
  self, topk_ids: torch.Tensor, local_ids: torch.Tensor
 ) -> Optional[torch.Tensor]:
  if topk_ids.numel() > self.ids.shape[1]:
   return None
  return self._routes(topk_ids.to(torch.int32).contiguous(), local_ids)

 def _plan(self, ids: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
  out = self._routes(ids, local_ids)
  self._queue_read()
  return out

 def _queue_read(self) -> None:
  self.host.copy_(self.out, non_blocking=True)
  self.planned.record()

 def _routes(self, ids: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
  n, e = ids.numel(), self.counts.numel()
  torch.histc(ids.float(), bins=e, min=0, max=e, out=self.counts)
  _plan_kernel[(1,)](
   self.counts,
   self.experts,
   self.out,
   RANKS=self.world,
   LOCAL=e // self.world,
   SLOTS=SLOTS,
   RECV_COST=_RECV_COST_ROUTES,
   MIN_MOVE=_MIN_MOVE_ROUTES,
   PULL=_PULL_ROUTES,
   num_warps=4,
  )
  out = self.ids[:, :n]
  _remap_kernel[(triton.cdiv(n, 1024),)](
   ids, local_ids, self.experts, out[0], out[1], n, self.rank, E=e
  )
  return out.view(2, *local_ids.shape)

 def expert_outputs_push(self, layer, x, local_ids, *, topk_ids, plan=None, **push):
  n = topk_ids.numel()
  gate, speed = [0, 1], None
  if bcg._current_capture_var.get() is not None:
   plan = None
  elif bcg._current_stream_var.get() is not None:
   gate = self.gate.setdefault((layer, n.bit_length()), gate)
   speed = self.speed
  chunk_start = speed is not None and layer == 0
  if chunk_start and self._set_weights(speed.take()):
   plan = None
  if gate[0] or n > self.ids.shape[1]:
   gate[0] = max(gate[0] - 1, 0)
   moe_s6_prefill.expert_outputs_push(x, local_ids, **push)
   if chunk_start:
    speed.exchange()
   return
  if plan is None:
   plan = self._plan(topk_ids.to(torch.int32).contiguous(), local_ids)
  else:
   self._queue_read()
  main, replica = plan
  start = speed.start() if speed is not None else None
  moe_s6_prefill.expert_outputs_push(x, main, **push)
  if chunk_start:
   speed.exchange()
  self.planned.synchronize()
  plan = self.host.tolist()
  before, after = plan[-2 * self.world : -self.world], plan[-self.world :]
  w = self.weights
  if max(map(operator.mul, before, w)) - max(map(operator.mul, after, w)) >= (
   _GATE_ROUTES * _EQUAL
  ):
   gate[1] = 1
  else:
   gate[:] = gate[1], min(2 * gate[1], _GATE_MAX_SKIP)
  own = plan[self.rank * SLOTS :][:SLOTS]
  own = [(slot, expert) for slot, expert in enumerate(own) if expert >= 0]
  if own:
   self._replicas(layer, x, replica, own, push)
  if start is not None:
   speed.stop(start, units=after[self.rank])

 def _replicas(self, layer, x, replica, own, push) -> None:
  self.stream.wait_event(self.free)
  with torch.cuda.stream(self.stream):
   for slot, expert in own:
    w13, w2 = self.peers[layer][expert // moe_s6_prefill.LOCAL_EXPERTS]
    local = expert % moe_s6_prefill.LOCAL_EXPERTS
    self.w13[slot].copy_(w13[local])
    self.w2[slot].copy_(w2[local])
    self.bank_gs[:, slot].copy_(self.gs[layer, :, expert])
   self.copied.record()
  torch.cuda.current_stream().wait_event(self.copied)
  gs13, gs2 = self.bank_gs
  bank = dict(w13=self.w13, w13_global_scale=gs13, w2=self.w2, w2_global_scale=gs2)
  moe_s6_prefill.expert_outputs_push(x, replica, **{**push, **bank})
  self.free.record()

 def _set_weights(self, weights: Optional[list]) -> bool:
  if weights is None:
   return False
  self.weights = weights
  host = torch.tensor(weights, dtype=torch.int32).pin_memory()
  self.experts[3, : self.world].copy_(host, non_blocking=True)
  return True


class _SpeedWeights:
 def __init__(self, *, world: int, cpu_group):
  self.world, self.cpu_group = world, cpu_group
  self.timed, self.units, self.ns, self.calls, self.ok = [], 0, 0, 0, 1
  self.weights = [_EQUAL] * world
  self.ups, self.downs = [0] * world, [0] * world
  self.new: Optional[list] = None
  self.on = True

 def start(self) -> Optional[torch.cuda.Event]:
  if not self.on:
   return None
  event = torch.cuda.Event(enable_timing=True)
  event.record()
  return event

 def stop(self, start: torch.cuda.Event, *, units: int) -> None:
  end = torch.cuda.Event(enable_timing=True)
  end.record()
  self.timed.append((start, end, units))

 def take(self) -> Optional[list]:
  new, self.new = self.new, None
  return new

 def exchange(self) -> None:
  if not self.on:
   return
  try:
   while self.timed and self.timed[0][1].query():
    start, end, units = self.timed.pop(0)
    self.units += units
    self.ns += round(start.elapsed_time(end) * 1e6)
    self.calls += 1
   crc = zlib.crc32(str(self.weights).encode())
   row = [self.units, self.ns, self.calls, self.ok, crc]
  except Exception:
   self.ok, row = 0, [0] * 5
  mine = torch.tensor(row, dtype=torch.int64)
  rows = [torch.empty_like(mine) for _ in range(self.world)]
  dist.all_gather(rows, mine, group=self.cpu_group)
  self.units = self.ns = self.calls = 0
  self._decide([r.tolist() for r in rows])

 def _decide(self, rows: list) -> None:
  units, ns, calls, ok, crc = zip(*rows)
  if not all(ok) or len(set(crc)) > 1:
   return self._off()
  if min(calls) < _MIN_TIMED_CALLS or min(units) <= 0:
   return
  t = [s * 2**20 // u for s, u in zip(ns, units)]
  mid = sorted(t)[(self.world - 1) // 2 : self.world // 2 + 1]
  med = sum(mid) // len(mid)
  if not all(0 < med <= 2 * x <= 4 * med for x in t):
   return self._off()
  w = list(self.weights)
  for r, x in enumerate(t):
   excess = _EQUAL * (x - med) // med
   gap = excess - (w[r] - _EQUAL)
   up = excess >= _W_ENTRY and gap >= _W_UP_GAP and w[r] < _W_MAX
   down = w[r] > _EQUAL and gap <= _W_DOWN_GAP
   self.ups[r] = (self.ups[r] + 1) * up
   self.downs[r] = (self.downs[r] + 1) * down
   if max(self.ups[r], self.downs[r]) >= _EVIDENCE_CHUNKS:
    w[r] += _W_STEP if up else -_W_STEP
    self.ups[r] = self.downs[r] = 0
  if w != self.weights:
   self.weights = self.new = w

 def _off(self) -> None:
  self.on = False
  self.timed.clear()
  if self.weights != [_EQUAL] * self.world:
   self.weights = self.new = [_EQUAL] * self.world


def setup(experts: Sequence, *, push, tp_group) -> None:
 layers = [e for e in experts if e.s6 is not None]
 if not layers or not envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_EXPERT_REPLICAS.get():
  return
 from sglang.kernels.ops.communication.all_reduce import IPCManager

 rank, world = tp_group.rank_in_group, tp_group.world_size
 blocks = [t for e in layers for t in (e.w13_weight, e.w2_weight)]
 device = blocks[0].device
 state = {}

 def export() -> None:
  state["ipc"] = IPCManager()
  handles = state["ipc"].batch_get_handles([t.data_ptr() for t in blocks])
  gs = [torch.stack((e.w13_weight_scale_2, e.w2_weight_scale_2)) for e in layers]
  mine = [(list(h), int(o)) for h, o in handles]
  state["mine"] = mine, torch.stack(gs).cpu(), _probe(blocks)

 def open_peers() -> Optional[str]:
  gathered = [None] * world
  dist.all_gather_object(gathered, state["mine"], group=tp_group.cpu_group)
  views = [blocks] * world
  for r, (handles, _, _) in enumerate(gathered):
   if r != rank:
    ptrs = state["ipc"].batch_open_handles(handles)
    views[r] = [
     tensor_from_pointer(
      p, t.nbytes, shape=t.shape, device_id=device.index
     )
     for p, t in zip(ptrs, blocks)
    ]
  state["bank"] = _Bank(
   ipc=state["ipc"],
   peers=[[v[2 * i : 2 * i + 2] for v in views] for i in range(len(layers))],
   gs=torch.cat([g for _, g, _ in gathered], dim=-1).to(device),
   rank=rank,
   max_routes=push.rows_per_rank * world * moe_s6_prefill.TOP_K,
  )
  bad = [
   r
   for r, (*_, p) in enumerate(gathered)
   if not torch.equal(_probe(views[r]), p)
  ]
  return f"blocks of rank(s) {bad} differ through the mappings" if bad else None

 def test() -> Optional[str]:
  return _self_test(state["bank"], layers[0], push, rank)

 failed = first_failed_step(
  what="Muse prefill expert replicas",
  steps=(("export", export), ("open", open_peers), ("self-test", test)),
  cpu_group=tp_group.cpu_group,
  rank=rank,
 )
 plan_first = envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_EXPERT_PLAN_FIRST.get()
 for i, e in enumerate(layers if failed is None else ()):
  e.expert_replicas = functools.partial(state["bank"].expert_outputs_push, i)
  e.replica_plan = state["bank"].plan if plan_first else None
 if failed is None and envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_EXPERT_SPEED_WEIGHTS.get():
  state["bank"].speed = _SpeedWeights(world=world, cpu_group=tp_group.cpu_group)
 state.clear()
 torch.cuda.empty_cache()
 if rank == 0:
  on = f"on for {len(layers)}/{len(experts)} layers"
  logger.info(
   "Muse prefill expert replicas: "
   + ("off (%s: %s)" % failed if failed else on)
  )


def _wait(rank: int) -> None:
 done, deadline = torch.cuda.Event(), time.monotonic() + _SELF_TEST_TIMEOUT_S
 done.record()
 while not done.query():
  if time.monotonic() > deadline:
   logger.error(
    "Muse prefill expert replicas: self-test timeout, rank %d", rank
   )
   os._exit(1)
  time.sleep(0.01)


def _probe(blocks) -> torch.Tensor:
 return torch.stack([b.view(-1)[:: b.numel() // 64][:64] for b in blocks]).cpu()


def _self_test(bank: _Bank, experts, push, rank: int) -> Optional[str]:
 world, tper = push.world_size, push.rows_per_rank
 local_n, slots, errors = moe_s6_prefill.LOCAL_EXPERTS, push.recv(tper), []
 num_experts = world * local_n
 gen = torch.Generator(device=slots.device).manual_seed(0)
 x = torch.randn((tper * world, HIDDEN), generator=gen, device=gen.device)
 x = x.bfloat16()
 t = torch.arange(tper * world, device=slots.device).view(-1, 1)
 k = torch.arange(1, moe_s6_prefill.TOP_K, device=t.device)
 ids = torch.cat([0 * t, 1 + (7 * t + 31 * k) % (num_experts - 1)], 1)
 kw = dict(experts._s6_prefill_weights(), dsts=push.dsts, tokens_per_owner=tper)

 def guarded(fn, *args):
  try:
   return fn(*args)
  except Exception as e:
   errors.append(repr(e))

 def call(ids, replicas: bool) -> None:
  local = experts.local_topk_ids(ids)
  if replicas:
   plan = None
   if envs.SGLANG_ENABLE_MUSE_SPARK_PREFILL_EXPERT_PLAN_FIRST.get():
    plan = bank.plan(ids, local)
   bank.expert_outputs_push(0, x, local, topk_ids=ids, plan=plan, **kw)
  else:
   moe_s6_prefill.expert_outputs_push(x, local, **kw)

 def run(ids, replicas: bool) -> Optional[torch.Tensor]:
  guarded(slots.fill_, float("nan"))
  push.barrier()
  _wait(rank)
  guarded(call, ids, replicas)
  push.barrier()
  _wait(rank)
  return guarded(lambda: slots.view(torch.int16).clone())

 def compare(hot: int, plain, got) -> None:
  if not (bank.host[: world * SLOTS] >= 0).any():
   errors.append(f"owner {hot}: no move")
  if not torch.equal(got, plain) or got.view(torch.bfloat16).isnan().any():
   errors.append(f"owner {hot}: slots differ from the plain call")

 for hot in range(world):
  hot_ids = ((ids + local_n * hot) % num_experts).int()
  guarded(bank.experts[3].fill_, _EQUAL)
  guarded(bank.experts[3, hot].fill_, _W_MAX if hot % 2 else _EQUAL)
  plain, got = run(hot_ids, replicas=False), run(hot_ids, replicas=True)
  guarded(compare, hot, plain, got)
 guarded(bank.experts[3].fill_, _EQUAL)
 guarded(slots.zero_)
 _wait(rank)
 return "; ".join(errors) or None
