from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from sglang.kernels.ops.moe import muse_spark_moe_s6_prefill as moe_s6_prefill
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_expert_replicas
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_rank_agree import (
 first_failed_step,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.common import ceil_align

_ROUTING, _ROWS = "routing", "rows"
_REGION_ALIGN = 4096
_GATHER_CHANNEL, _ROUTING_CHANNEL, _PUSH_CHANNEL = 3, 4, 0
_BARRIER_TIMEOUT_MS = 600_000
MIN_PIECE_ROWS = 448
_EXTRA_PIECE_ROWS = 1024
_TOP_K = 8
_SELF_TEST_ROWS = 8
_SELF_TEST_TOKENS_PER_OWNER = 8
_NAN_BF16_BITS = 0x7FC0


def _pack_rows(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
 return torch.cat([t.contiguous().view(torch.int32) for t in tensors], dim=1)


class GatherBuffer:
 def __init__(
  self, *, max_tokens: int, width: int, top_k: int, tp_group, device: torch.device
 ):
  self.group_name = tp_group.device_group.group_name
  self.rank, self.world_size = tp_group.rank_in_group, tp_group.world_size
  rows = ceil_align(max_tokens, self.world_size)
  self.region_bytes = {_ROUTING: rows * 2 * top_k * 4, _ROWS: rows * width * 2}
  self.offsets, self.nbytes = {}, 0
  for name, nbytes in self.region_bytes.items():
   self.offsets[name] = self.nbytes
   self.nbytes += ceil_align(nbytes, _REGION_ALIGN)
  self.flat = self.handle = None
  self.max_pieces = envs.SGLANG_MUSE_SPARK_MOE_GATHER_PIECES.get()
  self.routing_first = (
   envs.SGLANG_ENABLE_MUSE_SPARK_MOE_GATHER_ROUTING_FIRST.get()
  )
  self.side_stream = torch.cuda.Stream(
   device=device, priority=min(torch.cuda.Stream.priority_range())
  )
  failed = first_failed_step(
   what="Muse MoE gather buffer",
   steps=(
    ("allocate", lambda: self._allocate(device)),
    ("rendezvous", lambda: self._rendezvous(device)),
   ),
   cpu_group=tp_group.cpu_group,
   rank=self.rank,
  )
  self.ok = failed is None
  if self.ok:
   self.flat.zero_()
   torch.cuda.synchronize(device)
  else:
   self.flat = self.handle = None

 def _allocate(self, device: torch.device) -> None:
  from torch._C._distributed_c10d import _SymmetricMemory

  self.flat = _SymmetricMemory.empty_strided_p2p(
   (self.nbytes // 2,), (1,), torch.bfloat16, device, self.group_name
  )

 def _rendezvous(self, device: torch.device) -> Optional[str]:
  import torch.distributed._symmetric_memory as symm_mem
  from torch._C._distributed_c10d import _SymmetricMemory

  self.handle = _SymmetricMemory.rendezvous(self.flat, self.group_name)
  multicast = (
   _SymmetricMemory.has_multicast_support(
    symm_mem.DeviceType.CUDA, device.index
   )
   and int(self.handle.multicast_ptr) != 0
  )
  return None if multicast else "no multicast symmetric memory"

 def _view(
  self, name: str, shape: Sequence[int], dtype: torch.dtype
 ) -> torch.Tensor:
  nbytes = dtype.itemsize
  for d in shape:
   nbytes *= d
  assert nbytes <= self.region_bytes[name], (name, shape, dtype)
  start = self.offsets[name] // 2
  return self.flat[start : start + nbytes // 2].view(dtype).view(tuple(shape))

 def _put_rows(self, src: torch.Tensor, name: str, row0: int) -> None:
  flat = src.contiguous().reshape(-1).view(torch.uint8)
  offset = row0 * src[0].numel() * src.element_size()
  assert offset + flat.numel() <= self.region_bytes[name], (name, row0)
  assert flat.numel() % 2 == 0 and offset % 2 == 0
  torch.ops.symm_mem.memcpy_to_multicast_(
   self.flat,
   flat.view(torch.bfloat16),
   self.offsets[name] + offset,
   self.group_name,
  )

 def takes(
  self, *, experts, hidden_states: torch.Tensor, width: int, top_k: int
 ) -> bool:
  rows = hidden_states.shape[0]
  num_tokens = rows * self.world_size
  return (
   isinstance(experts, MuseSpark1xFp4Experts)
   and rows >= 2 * MIN_PIECE_ROWS
   and experts.overlaps_comm(num_tokens)
   and not get_exec().deterministic.enable_deterministic_inference
   and hidden_states.dtype == torch.bfloat16
   and num_tokens * width * 2 <= self.region_bytes[_ROWS]
   and num_tokens * top_k * 8 <= self.region_bytes[_ROUTING]
  )

 def pool_and_put(
  self,
  hidden_states: torch.Tensor,
  *,
  pool: Callable[[torch.Tensor], torch.Tensor],
  norm: Optional[Callable[[torch.Tensor], torch.Tensor]],
 ) -> tuple[list[torch.Tensor], torch.cuda.Event]:
  rows = hidden_states.shape[0]
  main, side = torch.cuda.current_stream(), self.side_stream
  side.wait_stream(main)
  with torch.cuda.stream(side):
   self.handle.barrier(channel=_GATHER_CHANNEL, timeout_ms=_BARRIER_TIMEOUT_MS)
  started = side.record_event()
  pieces = []
  count = max(2, min(self.max_pieces, rows // _EXTRA_PIECE_ROWS))
  cuts = [k * (rows // count // 8 * 8) for k in range(count)] + [rows]
  for a, b in zip(cuts, cuts[1:]):
   piece = pool(hidden_states[a:b])
   if norm is not None:
    piece = norm(piece)
   pieces.append(piece)
   if self.routing_first and b == rows:
    break
   self._put_piece(piece, name=_ROWS, row0=self.rank * rows + a)
  return pieces, started

 def _put_piece(self, piece: torch.Tensor, *, name: str, row0: int) -> None:
  side = self.side_stream
  side.wait_stream(torch.cuda.current_stream())
  if not torch.cuda.is_current_stream_capturing():
   piece.record_stream(side)
  with torch.cuda.stream(side):
   self._put_rows(piece, name, row0)

 def finish_and_gather(
  self,
  put: tuple[list[torch.Tensor], torch.cuda.Event],
  *,
  topk_scores: torch.Tensor,
  topk_ids: torch.Tensor,
 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  pieces, started = put
  assert topk_scores.element_size() == 4 and topk_ids.element_size() == 4, (
   topk_scores.dtype,
   topk_ids.dtype,
  )
  rows, width = sum(p.shape[0] for p in pieces), pieces[0].shape[1]
  num_tokens, top_k = rows * self.world_size, topk_ids.shape[1]
  main, side = torch.cuda.current_stream(), self.side_stream
  routing = _pack_rows((topk_scores, topk_ids))
  if self.routing_first:
   self._put_piece(routing, name=_ROUTING, row0=self.rank * rows)
   main.wait_stream(side)
   last = pieces[-1]
   self._put_piece(
    last, name=_ROWS, row0=self.rank * rows + rows - last.shape[0]
   )
  else:
   main.wait_event(started)
   self._put_rows(routing, _ROUTING, self.rank * rows)
  self.handle.barrier(channel=_ROUTING_CHANNEL, timeout_ms=_BARRIER_TIMEOUT_MS)
  side.wait_stream(main)
  with torch.cuda.stream(side):
   self.handle.barrier(channel=_GATHER_CHANNEL, timeout_ms=_BARRIER_TIMEOUT_MS)
  routing = self._view(_ROUTING, (num_tokens, 2 * top_k), torch.int32)
  return (
   self._view(_ROWS, (num_tokens, width), pieces[0].dtype),
   routing[:, :top_k].contiguous().view(topk_scores.dtype),
   routing[:, top_k:].contiguous().view(topk_ids.dtype),
  )

 def join_rows(self) -> None:
  torch.cuda.current_stream().wait_stream(self.side_stream)


def _self_test_pattern(src: int, dst: int, numel: int, device) -> torch.Tensor:
 i = torch.arange(numel, dtype=torch.int32, device=device)
 return ((i * 7 + src * 977 + dst * 131) & 0x3FFF).to(torch.int16)


def _partition_mismatch(
 experts: Sequence[MuseSpark1xFp4Experts], rank: int
) -> Optional[str]:
 for i, e in enumerate(experts):
  local, total = e.num_local_experts, e.global_num_experts
  want = torch.full((total,), -1, dtype=torch.int32, device="cpu")
  want[rank * local : (rank + 1) * local] = torch.arange(
   local, dtype=torch.int32, device="cpu"
  )
  if (
   e._expert_map is None
   or total != 8 * local
   or not torch.equal(e._expert_map.detach().to("cpu", torch.int32), want)
  ):
   return f"FP4 layer {i}: experts are not rank {rank}'s block of an 8-way partition"
 return None


class ExpertPush:
 def __init__(
  self,
  *,
  max_tokens: int,
  width: int,
  experts: Sequence[MuseSpark1xFp4Experts],
  tp_group,
  device: torch.device,
 ):
  self.group_name = tp_group.device_group.group_name
  self.rank, self.world_size = tp_group.rank_in_group, tp_group.world_size
  self.width = width
  self.rows_per_rank = -(-max_tokens // self.world_size)
  self.flat = self.handle = self.dsts = None
  self.failed = first_failed_step(
   what="Muse MoE expert push",
   steps=(
    ("build", self._build),
    ("expert layout", lambda: _partition_mismatch(experts, self.rank)),
    ("allocate", lambda: self._allocate(device)),
    ("rendezvous", self._rendezvous),
    ("self-test", lambda: self._self_test(device)),
   ),
   cpu_group=tp_group.cpu_group,
   rank=self.rank,
  )
  if self.failed is None:
   self.flat.zero_()
   torch.cuda.synchronize(device)
  else:
   self.flat = self.handle = self.dsts = None

 def _build(self) -> Optional[str]:
  if self.world_size != 8:
   return f"TP size {self.world_size} (the GEMM2 epilogue packs 8 owners)"
  moe_s6_prefill.warm()
  return None

 def _allocate(self, device: torch.device) -> None:
  from torch._C._distributed_c10d import _SymmetricMemory

  numel = self.rows_per_rank * _TOP_K * self.width
  self.flat = _SymmetricMemory.empty_strided_p2p(
   (numel,), (1,), torch.bfloat16, device, self.group_name
  )

 def _rendezvous(self) -> Optional[str]:
  from torch._C._distributed_c10d import _SymmetricMemory

  self.handle = _SymmetricMemory.rendezvous(self.flat, self.group_name)
  ptrs = [int(p) for p in self.handle.buffer_ptrs]
  if (
   len(ptrs) != self.world_size
   or ptrs[self.rank] != self.flat.data_ptr()
   or any(p % 16 for p in ptrs)
  ):
   return f"peer pointer table mismatch: {len(ptrs)} pointers"
  self.dsts = torch.tensor(ptrs, dtype=torch.int64, device="cpu")
  return None

 def _self_test(self, device: torch.device) -> Optional[str]:
  errors = []
  n = _SELF_TEST_ROWS * self.width
  own = self.flat[: self.world_size * n].view(torch.int16)
  own.fill_(_NAN_BF16_BITS)
  self.barrier()
  try:
   for dst in range(self.world_size):
    peer = self.handle.get_buffer(
     dst, (self.world_size * n,), torch.bfloat16
    ).view(torch.int16)
    block = peer[self.rank * n : (self.rank + 1) * n]
    torch.neg(-_self_test_pattern(self.rank, dst, n, device), out=block)
  except Exception as e:
   errors.append(f"pattern store: {e!r}")
  self.barrier()
  try:
   bad = [
    src
    for src in range(self.world_size)
    if not torch.equal(
     own[src * n : (src + 1) * n],
     _self_test_pattern(src, self.rank, n, device),
    )
   ]
   if bad:
    errors.append(f"pattern from rank(s) {bad} not delivered")
  except Exception as e:
   errors.append(f"pattern compare: {e!r}")
  tokens = _SELF_TEST_TOKENS_PER_OWNER
  slots = self.flat[: tokens * _TOP_K * self.width].view(torch.int16)
  slots.fill_(_NAN_BF16_BITS)
  self.barrier()
  try:
   moe_s6_prefill.push_self_test(
    dsts=self.dsts, rank=self.rank, tokens_per_owner=tokens, device=device
   )
  except Exception as e:
   errors.append(f"push GEMM2 launch: {e!r}")
  self.barrier()
  try:
   unwritten = slots.view(torch.bfloat16).isnan().view(-1, self.width).any(-1)
   if unwritten.any():
    errors.append(
     f"push GEMM2 left {int(unwritten.sum())} of {tokens * _TOP_K} slot rows unwritten"
    )
  except Exception as e:
   errors.append(f"push GEMM2 compare: {e!r}")
  return "; ".join(errors) or None

 def fits(self, num_tokens: int) -> bool:
  return (
   num_tokens > 0
   and num_tokens % self.world_size == 0
   and num_tokens // self.world_size <= self.rows_per_rank
  )

 def recv(self, tokens_per_owner: int) -> torch.Tensor:
  n = tokens_per_owner * _TOP_K * self.width
  return self.flat[:n].view(tokens_per_owner, _TOP_K, self.width)

 def barrier(self) -> None:
  self.handle.barrier(channel=_PUSH_CHANNEL, timeout_ms=_BARRIER_TIMEOUT_MS)


def setup(*, moe_layers: Sequence, max_tokens: int, tp_group) -> Optional[GatherBuffer]:
 experts = [
  m.experts for m in moe_layers if isinstance(m.experts, MuseSpark1xFp4Experts)
 ]
 if (
  not any(e.s6 is not None for e in experts)
  or max_tokens <= 0
  or tp_group.world_size < 2
 ):
  return None
 device = torch.device("cuda", torch.cuda.current_device())
 width = moe_layers[0].expert_hidden_size
 gather = GatherBuffer(
  max_tokens=max_tokens,
  width=width,
  top_k=experts[0].top_k,
  tp_group=tp_group,
  device=device,
 )
 push = ExpertPush(
  max_tokens=max_tokens,
  width=width,
  experts=experts,
  tp_group=tp_group,
  device=device,
 )
 if push.failed is None:
  for e in experts:
   e.expert_push = push
  muse_spark_expert_replicas.setup(experts, push=push, tp_group=tp_group)
 return gather if gather.ok else None
