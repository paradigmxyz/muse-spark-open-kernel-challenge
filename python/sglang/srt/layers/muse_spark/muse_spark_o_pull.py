"""O-REPLICA-A2A, pulled: Muse SM90 SP prefill o_proj without the 8,192-wide reduce-scatter.

Each row owner gets the other ranks' head outputs for its own T/8 rows (all-to-all, 8x fewer bytes than the
reduce-scatter of T x 8192 BF16 partials) and applies the whole o_proj once (cuBLAS, FP32 accumulation over all
8,192 inputs, one rounding; the same FLOPs). While layer l's experts run, a side stream copies layer l + 1's 8
shards (CUDA IPC, read-only peer weights, copy engines) into one buffer; the main stream joins it before layer
l + 1's attention, in the same graph segment. SGLANG_MUSE_O_PULL=0: stock path, no IPC, no buffer.
"""
from __future__ import annotations
import ctypes
import logging
import os
import torch
import torch.nn.functional as F
logger = logging.getLogger(__name__)
O_MIN = 8192
_S: dict = {"on": False, "live": False, "pend": None, "ready": -1}
def setup(layers) -> None:
 """At load, before KV sizing (the pool pays for the buffer); every rank, same order. The last layer is left out."""
 ws = [layer.self_attn.o_proj.weight for layer in layers]
 if _S["on"]:
  if [w.data_ptr() for w in ws] != _S["own"]:
   raise RuntimeError("O-PULL: o_proj weights moved after setup; set SGLANG_MUSE_O_PULL=0")
  return
 if os.environ.get("SGLANG_MUSE_O_PULL", "1") == "0":
  return
 import torch.distributed as dist
 from torch.multiprocessing.reductions import reduce_tensor
 from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
 from sglang.srt.runtime_context import get_parallel
 g, w0 = get_parallel().tp_group, ws[0]
 n, k = w0.shape
 if g.world_size != 8 or n != 8 * k or any(w.shape != w0.shape or not w.is_contiguous() for w in ws):
  raise RuntimeError(f"O-PULL needs TP8, o_proj [8k, k] (tp {g.world_size}, {tuple(w0.shape)}); set SGLANG_MUSE_O_PULL=0")
 dev, got = w0.device.index, [None] * 8
 dist.all_gather_object(got, ([reduce_tensor(w) for w in ws], dev), group=g.cpu_group)
 keep = []
 for r, (red, pd) in enumerate(got):
  if r == g.rank_in_group:
   keep.append(ws)
   continue
  if pd == dev or not torch.cuda.can_device_access_peer(dev, pd) or any(a[6] != pd for _, a in red):
   raise RuntimeError(f"O-PULL: no peer access {dev}->{pd}; set SGLANG_MUSE_O_PULL=0")
  keep.append([fn(*a[:6], dev, *a[7:]) for fn, a in red])
 pc = g.pynccl_comm
 if pc is None or not pc.available:
  raise RuntimeError("O-PULL: the captured all-to-all needs PyNCCL; set SGLANG_MUSE_O_PULL=0")
 x = torch.empty(8 << 23, dtype=torch.uint8, device=w0.device)
 with pc.change_state(enable=True):
  pc.all_to_all_single(torch.empty_like(x), x)
 torch.cuda.synchronize()
 del x
 torch.cuda.empty_cache()
 cp = CudaRTLibrary().lib.cudaMemcpy2DAsync
 cp.restype = ctypes.c_int
 cp.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 2 + [ctypes.c_size_t] * 2 + [ctypes.c_int, ctypes.c_void_p]
 _S.update(
  keep=keep, cp=cp, k=k, n=len(ws), own=[w.data_ptr() for w in ws],
  src=[[t[i].data_ptr() for t in keep] for i in range(len(ws))],
  buf=torch.empty(n, n, dtype=w0.dtype, device=w0.device), side=torch.cuda.Stream(device=w0.device), on=True,
 )
 for i, layer in enumerate(layers):
  assert layer.self_attn.layer_idx == i
  layer.self_attn.o_proj.o_pull_li = i
 logger.info("O-PULL ready: rank %d layers %d", g.rank_in_group, len(ws))
def _issue(j: int) -> None:
 """Side stream, after all main-stream work so far: layer j's shard s into buf[:, s*k:(s+1)*k]."""
 side, b, k = _S["side"], _S["buf"], _S["k"]
 side.wait_stream(torch.cuda.current_stream())
 e = b.element_size()
 for s, p in enumerate(_S["src"][j]):
  if rc := _S["cp"](b.data_ptr() + s * k * e, b.shape[1] * e, p, k * e, k * e, b.shape[0], 4, side.cuda_stream):
   raise RuntimeError(f"O-PULL: cudaMemcpy2DAsync layer {j} shard {s} returned {rc}")
 _S["pend"] = (j, side.record_event())
def start(sp: bool, rows: int) -> None:
 """Every forward, before layer 0."""
 _S["pend"], _S["ready"] = None, -1
 _S["live"] = _S["on"] and sp and rows >= O_MIN
 if _S["live"]:
  _issue(0)
def prefetch(j: int) -> None:
 """From layer j - 1's SP experts, after its route all-gather: the copy runs beside the experts."""
 if _S["live"] and j < _S["n"]:
  _issue(j)
def join(j: int) -> None:
 """Before layer j's attention, a graph break: the copy joins the segment it forked in."""
 if _S["live"] and j < _S["n"]:
  if _S["pend"] is None or _S["pend"][0] != j:
   _issue(j)
  torch.cuda.current_stream().wait_event(_S["pend"][1])
  _S["pend"], _S["ready"] = None, j
def gbar(linear, x: torch.Tensor):
 """o_proj g-bar on padded rows x [T, k] -> this rank's [T/8, 8k]; None = the stock path."""
 j = getattr(linear, "o_pull_li", None)
 if j is None or not _S["live"]:
  return None
 if _S["ready"] != j:
  raise RuntimeError(f"O-PULL: layer {j}'s buffer not joined (ready {_S['ready']})")
 from sglang.srt.runtime_context import get_parallel
 _S["ready"], m = -1, x.shape[0] // 8
 y = torch.empty_like(x)
 pc = get_parallel().tp_group.pynccl_comm
 with pc.change_state(enable=True):
  pc.all_to_all_single(y.view(-1), x.view(-1))
 return F.linear(y.view(8, m, -1).transpose(0, 1).reshape(m, -1), _S["buf"])
