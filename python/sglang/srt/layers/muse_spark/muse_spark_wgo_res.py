from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.distributed as dist

from sglang.srt.layers.muse_spark.muse_spark_rank_agree import first_failed_step

logger = logging.getLogger(__name__)

CHANNEL = 1
TIMEOUT_MS = 600_000
MIN_TOKENS = 8192
POOL_TRADE_BYTES = 9_400_000_000
UNCOUNTED_BYTES = 190_000_000
SELF_TEST_ROWS = 16


class WgoRes:
 def __init__(self, *, tp: int, rank: int, rows_max: int, peers, handle):
  self.tp, self.rank, self.rows_max = tp, rank, rows_max
  self.peers, self.handle = peers, handle
  self.a = peers[rank]

 def fits(self, padded: int) -> bool:
  return (
   padded >= MIN_TOKENS
   and padded % self.tp == 0
   and padded // self.tp <= self.rows_max
  )

 def barrier(self) -> None:
  self.handle.barrier(channel=CHANNEL, timeout_ms=TIMEOUT_MS)

 def push(self, x: torch.Tensor) -> None:
  rows, kw = x.shape[0] // self.tp, x.shape[1]
  cols = slice(self.rank * kw, (self.rank + 1) * kw)
  for i in range(self.tp):
   d = (self.rank + i) % self.tp
   self.peers[d][:rows, cols].copy_(x[d * rows : (d + 1) * rows])

 def gemm(self, rows: int, w_full: torch.Tensor) -> torch.Tensor:
  return torch.mm(self.a[:rows], w_full.t())

 def matmul(self, x: torch.Tensor, w_full: torch.Tensor) -> torch.Tensor:
  self.barrier()
  self.push(x)
  self.barrier()
  return self.gemm(x.shape[0] // self.tp, w_full)


def _unsupported(linears, tp) -> Optional[str]:
 from sglang.srt.distributed.utils import get_group_rank_size
 from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

 shape = tuple(linears[0].weight.shape)
 for lin in linears:
  w = lin.weight
  if (
   lin.bias is not None
   or not isinstance(lin.quant_method, UnquantizedLinearMethod)
   or w.dtype != torch.bfloat16
   or not w.is_contiguous()
   or tuple(w.shape) != shape
   or getattr(lin, "_sp_use_cutlass", False)
  ):
   return f"o_proj shape / dtype / path ({tuple(w.shape)}, {w.dtype})"
  if tuple(get_group_rank_size(lin.tp_group)) != (
   tp.rank_in_group,
   tp.world_size,
  ):
   return "o_proj group is not the TP group"
 return None


def _standing_bytes(layers, device: torch.device) -> int:
 from sglang.kernels.ops.moe import muse_spark_moe_s6 as moe_s6
 from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
  MuseSpark1xFp4Experts,
 )

 total, buffers, width = moe_s6.scratch_bytes(device), {}, 0
 for layer in layers:
  attn = layer.self_attn
  linears = [attn.qkv_proj, attn.o_proj]
  if layer.is_moe_layer:
   experts = layer.mlp.experts
   for buf in (
    layer.mlp.sp_ce_gather,
    experts.expert_push
    if isinstance(experts, MuseSpark1xFp4Experts)
    else None,
   ):
    if buf is not None:
     buffers[id(buf)] = buf.flat.nbytes
  else:
   linears += [layer.mlp.gate_up_proj, layer.mlp.down_proj]
  width = max(width, *(max(lin.weight.shape) for lin in linears))
 rows = getattr(layers[0].self_attn.o_proj, "_sp_fused_max_rows", 0)
 return total + sum(buffers.values()) + 2 * rows * width * 2


def setup(layers) -> None:
 from torch._C._distributed_c10d import _SymmetricMemory

 from sglang.srt.layers import layernorm_sp
 from sglang.srt.runtime_context import get_parallel, get_schedule

 tp = get_parallel().tp_group
 world, rank = tp.world_size, tp.rank_in_group
 max_chunk = get_schedule().chunked_prefill_size or 0
 if (
  world < 2
  or not torch.cuda.is_available()
  or not layernorm_sp.layernorm_sp_enabled()
  or max_chunk < MIN_TOKENS
  or not layers
 ):
  return
 nout, kw = layers[0].self_attn.o_proj.weight.shape
 k, dev = kw * world, layers[0].self_attn.o_proj.weight.device
 rows_max = -(-max_chunk // world)
 other = _standing_bytes(layers, dev) + rows_max * k * 2
 room = POOL_TRADE_BYTES - UNCOUNTED_BYTES - other
 linears = [
  layer.self_attn.o_proj for layer in layers[: max(0, room // (nout * k * 2))]
 ]
 if not linears:
  return
 fulls, held = [], {}

 def allocate() -> Optional[str]:
  why = _unsupported(linears, tp)
  if why is not None:
   return why
  held["a"] = _SymmetricMemory.empty_strided_p2p(
   (rows_max, k), (k, 1), torch.bfloat16, dev, tp.device_group.group_name
  )
  for _ in linears:
   fulls.append(torch.empty((nout, k), dtype=torch.bfloat16, device=dev))
  held["tmp"] = torch.empty((world * nout, kw), dtype=torch.bfloat16, device=dev)
  held["test"] = tuple(
   torch.empty(sh, dtype=torch.bfloat16, device=dev)
   for sh in (
    (SELF_TEST_ROWS * world, kw),
    (SELF_TEST_ROWS * world, nout),
    (SELF_TEST_ROWS, nout),
   )
  )
  return None

 def rendezvous() -> Optional[str]:
  handle = _SymmetricMemory.rendezvous(held["a"], tp.device_group.group_name)
  peers = [
   handle.get_buffer(d, (rows_max, k), torch.bfloat16) for d in range(world)
  ]
  held["state"] = WgoRes(
   tp=world, rank=rank, rows_max=rows_max, peers=peers, handle=handle
  )
  if peers[rank].data_ptr() != held["a"].data_ptr():
   return "peer pointer table mismatch"
  return None

 def gather_and_test() -> Optional[str]:
  why = None
  tmp = held.pop("tmp")
  with torch.no_grad():
   for lin, full in zip(linears, fulls):
    dist.all_gather_into_tensor(tmp, lin.weight.data, group=tp.device_group)
    try:
     full.view(nout, world, kw).copy_(
      tmp.view(world, nout, kw).permute(1, 0, 2)
     )
    except Exception as e:
     why = why or f"gather copy: {e!r}"
   del tmp
   return _self_test(
    held["state"], linears[0], fulls[0], tp, why, held["test"]
   )

 failed = first_failed_step(
  what="Muse WGO resident",
  steps=(
   ("gate / allocate", allocate),
   ("rendezvous", rendezvous),
   ("self-test", gather_and_test),
  ),
  cpu_group=tp.cpu_group,
  rank=rank,
 )
 torch.cuda.synchronize()
 state = held.get("state")
 held.clear()
 if failed is not None:
  fulls.clear()
  state = None
  torch.cuda.empty_cache()
  if rank == 0:
   logger.warning("Muse WGO resident: off (%s: %s)", *failed)
  return
 torch.cuda.empty_cache()
 for lin, full in zip(linears, fulls):
  lin._wgo_res = (state, full)


def _self_test(state: WgoRes, lin, full: torch.Tensor, tp, why, bufs) -> Optional[str]:
 x, part, ref = bufs
 errors = []
 try:
  g = torch.Generator(device=full.device).manual_seed(1234 + state.rank)
  x.copy_(torch.randn(x.shape, generator=g, device=full.device))
  torch.mm(x, lin.weight.t(), out=part)
 except Exception as e:
  errors.append(f"inputs: {e!r}")
 dist.reduce_scatter_tensor(ref, part, group=tp.device_group)
 state.barrier()
 try:
  state.push(x)
 except Exception as e:
  errors.append(f"push: {e!r}")
 state.barrier()
 try:
  got = state.gemm(x.shape[0] // state.tp, full)
  err = float((got.float() - ref.float()).norm())
  bound = 2e-2 * float(ref.float().norm()) + 1e-6
  if not err <= bound:
   errors.append(
    f"self-test vs the reduce-scatter: error {err:.3g} > {bound:.3g}"
   )
 except Exception as e:
  errors.append(f"compare: {e!r}")
 return why or ("; ".join(errors) if errors else None)
