"""DFLASH verify->draft seam as CUDA graphs (DRAFT-SEAM-CAPTURE).

After the target verify graph, a greedy DFLASH step issues its post-verify chain eagerly on every rank: the
deferred-gather argmax (Triton + all-gather + argmax/gather), the rank-0 broadcast of target_predict
(SGLANG_SPEC_TP_SYNC), the Triton accept/bonus, then the draft-KV materialize (fc + hidden_norm + batched KV
projection + norm/RoPE + one prefix-valid write per draft layer). This replays the same calls as two graphs per
(bs, accept slot): "accept" (argmax -> broadcast -> accept) and "kv" (the KV materialize), with the FutureMap publish
left eager between them, so the stream order is stock's. Same kernels, inputs and order: bitwise. Captured, the
collectives run through pynccl, the pin's graph-mode NCCL path (graph_capture()); both only move data.

Per key, every TP rank reaches each state on the same step (bs and the slot are replicated host state):
  1st use   the stock eager code (the caller runs it; warms Triton / cuBLAS)
  2nd use   this step's work runs eagerly on the capture stream, then the graph is captured (records only)
  later     per-step inputs are staged into owned buffers and the graph replays
Inputs whose storage must not move (verify-graph outputs, worker buffers) are pinned by data_ptr / shape / stride /
dtype (read after the capture, so growth inside the warm-up is recorded); a change drops that graph and re-runs
step 2, at most MAX_RECAPTURE times per graph, then raises. A capture error raises. Nothing falls back silently.

Rank invariant: the stock-vs-graph choice (eligibility + first use) reads only replicated host state, so every rank
runs the same collectives on the same communicator (torch.distributed eager, pynccl in graph mode). Capture-vs-replay
can differ per rank (pointer moves are local) without harm: both run the same pynccl ops; capture itself sends none.

Batch sizes (DSEAM-BS32): every bs up to MAX_BS = 32 (the judge flags' decode-graph max bs) has its own exact-bs keys,
so a captured body has the shapes stock runs (no padding, no bucket). Keys are seen lazily; at most MAX_KEYS (bs, slot)
keys are ever admitted (64 = every bs <= 32 x 2 slots). A key first seen past the cap runs the stock code on every use
and is counted ineligible, like bs > MAX_BS; the count of seen keys follows replicated host state, so all ranks agree.

Witness: each capture logs the graph's kernel / node counts (read from the kept cudaGraph_t); the stats line counts
seam steps by path (replay, capture, stock, ineligible, wide = ragged long verify) and kernels launched from graphs.
"""
import contextlib
import ctypes
import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import torch
logger = logging.getLogger(__name__)
MAX_BS = 32  # DSEAM-BS32: every decode-graph bs (cuda-graph-max-bs-decode 32); larger steps keep the stock path
MAX_KEYS = 64  # admitted (bs, slot) keys; a new key past it keeps the stock path (counted ineligible)
MAX_RECAPTURE = 32  # moves come from monotone buffer growth (log2-bounded); more means an unstable owner
STATS_EVERY = 1024
STOCK, GRAPH = "stock", "graph"
def _sig(t: torch.Tensor) -> Tuple:
 return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)
def _cap(t: torch.Tensor) -> int:
 return t.untyped_storage().nbytes()  # grows on a buffer regrow (growth event)
def graph_node_counts(raw_graph: int) -> Tuple[int, int]:
 """(kernel nodes, all nodes) of a cudaGraph_t, by the driver API (CU_GRAPH_NODE_TYPE_KERNEL = 0)."""
 cu = ctypes.CDLL("libcuda.so.1")
 g, n = ctypes.c_void_p(raw_graph), ctypes.c_size_t(0)
 if cu.cuGraphGetNodes(g, None, ctypes.byref(n)) != 0:
  raise RuntimeError("cuGraphGetNodes failed")
 nodes = (ctypes.c_void_p * n.value)()
 if n.value and cu.cuGraphGetNodes(g, nodes, ctypes.byref(n)) != 0:
  raise RuntimeError("cuGraphGetNodes failed")
 kinds = ctypes.c_int(0)
 kernels = 0
 for node in nodes[: n.value]:
  if cu.cuGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(kinds)) != 0:
   raise RuntimeError("cuGraphNodeGetType failed")
  kernels += kinds.value == 0
 return kernels, int(n.value)
class _CudaBackend:
 def __init__(self, device):
  self.stream = torch.cuda.Stream(device=device)
  self.pool = torch.cuda.graph_pool_handle()
 def capture(self, fn: Callable[[], None], nccl_on: Callable) -> "torch.cuda.CUDAGraph":
  cur = torch.cuda.current_stream()
  s = self.stream
  s.wait_stream(cur)
  g = torch.cuda.CUDAGraph(keep_graph=True)  # kept for the witness's node count
  with torch.cuda.stream(s), nccl_on():
   fn()  # this step's work, eager on the capture stream
   g.capture_begin(pool=self.pool, capture_error_mode="thread_local")
   try:
    fn()
   except BaseException as e:
    with contextlib.suppress(BaseException):
     g.capture_end()
    raise RuntimeError(f"DFLASH-SEAM-GRAPH capture failed: {e!r}") from e
   g.capture_end()
   g.instantiate()
  cur.wait_stream(s)
  return g
 def kernels(self, g) -> Tuple[int, int]:
  return graph_node_counts(g.raw_cuda_graph())
 def replay(self, g) -> None:
  g.replay()
 def drop(self, g) -> None:
  g.reset()
class DFlashSeamGraphs:
 def __init__(
  self,
  *,
  device,
  rank: int,
  block_size: int,
  nccl_comms: Sequence = (),
  max_bs: int = MAX_BS,
  max_keys: int = MAX_KEYS,
  backend=None,
 ):
  self.max_bs = int(max_bs)
  self.max_keys = int(max_keys)
  self._capped = set()  # keys first seen past max_keys: stock on every use
  self.rank = int(rank)
  self._block = int(block_size)
  self._device = device
  self._comms = [c for c in nccl_comms if c is not None]
  self._backend = backend if backend is not None else _CudaBackend(device)
  self._seen = set()
  self._graphs: Dict[Tuple, Tuple] = {}  # (kind, bs, slot) -> (graph, pinned sigs, kernels)
  self._caps: Dict[Tuple, Dict] = {}  # (kind, bs, slot) -> pinned storage bytes
  self._recaptures: Dict[Tuple, int] = {}
  self._staged: Dict[Tuple, torch.Tensor] = {}
  self.counts = {"replay": 0, "capture": 0, "recapture": 0, "stock": 0, "ineligible": 0, "wide": 0, "graph_kernels": 0}
  self._steps = 0
 @contextlib.contextmanager
 def _nccl_on(self):
  with contextlib.ExitStack() as st:
   for c in self._comms:
    st.enter_context(c.change_state(enable=True))
   yield
 def _stage(self, name: str, src: torch.Tensor, cap: int) -> torch.Tensor:
  key = (name, src.dtype)
  buf = self._staged.get(key)
  if buf is None:
   buf = torch.empty((cap,), dtype=src.dtype, device=self._device)
   self._staged[key] = buf
  n = src.numel()
  if n > cap:
   raise RuntimeError(f"DFLASH-SEAM-GRAPH: staged {name} has {n} > {cap} elements")
  dst = buf[:n]
  dst.copy_(src.reshape(-1))
  return dst
 def note_ineligible(self) -> None:
  self.counts["ineligible"] += 1
  self._tick()
 def note_wide(self) -> None:
  self.counts["wide"] += 1
  self._tick()
 def begin(self, bs: int, slot: int) -> str:
  """STOCK on a key's first use (the caller runs the stock code), else GRAPH (capture or replay)."""
  key = (int(bs), int(slot))
  self._tick()
  if key in self._capped or (key not in self._seen and len(self._seen) >= self.max_keys):
   if key not in self._capped:
    self._capped.add(key)
    logger.info("DFLASH-SEAM-KEYCAP: rank %d bs=%d slot=%d first seen past %d keys; runs stock",
       self.rank, key[0], key[1], self.max_keys)
   self.counts["ineligible"] += 1
   return STOCK
  if key not in self._seen:
   self._seen.add(key)
   self.counts["stock"] += 1
   return STOCK
  return GRAPH
 def _run(self, kind: str, bs: int, slot: int, fn: Callable[[], None], pinned: Callable[[], Dict]):
  gkey = (kind, int(bs), int(slot))
  pins = pinned()
  sigs = {n: _sig(t) for n, t in pins.items()}
  held = self._graphs.get(gkey)
  if held is not None and held[1] == sigs:
   self._backend.replay(held[0])
   self.counts["replay"] += 1
   self.counts["graph_kernels"] += held[2] or 0
   return
  if held is not None:
   moved = sorted(n for n in sigs if held[1].get(n) != sigs[n])
   old = self._caps.get(gkey, {})
   grown = sorted(n for n in moved if _cap(pins[n]) > old.get(n, 1 << 62))
   n = self._recaptures.get(gkey, 0) + 1
   if n > MAX_RECAPTURE:
    raise RuntimeError(
     f"DFLASH-SEAM-GRAPH: {kind} bs={bs} slot={slot} inputs moved {n} times ({moved}); "
     "a pinned buffer is not stable, so the graph cannot be trusted. Fix the buffer owner."
    )
   self._recaptures[gkey] = n
   self.counts["recapture"] += 1
   logger.info("DFLASH-SEAM-GRAPH recapture: rank %d kind=%s bs=%d slot=%d moved=%s grown=%s",
      self.rank, kind, bs, slot, moved, grown)
   self._backend.drop(held[0])
   del self._graphs[gkey]
  g = self._backend.capture(fn, self._nccl_on)
  try:
   kernels, nodes = self._backend.kernels(g)
  except Exception as e:  # the witness only; the graph itself is captured and valid
   kernels, nodes = None, None
   logger.warning("DFLASH-SEAM-GRAPH witness: rank %d kind=%s node count unavailable: %r", self.rank, kind, e)
  pins = pinned()
  self._graphs[gkey] = (g, {n: _sig(t) for n, t in pins.items()}, kernels)
  self._caps[gkey] = {n: _cap(t) for n, t in pins.items()}
  self.counts["capture"] += 1
  logger.info("DFLASH-SEAM-GRAPH engaged: rank %d kind=%s bs=%d slot=%d kernels=%s nodes=%s",
     self.rank, kind, bs, slot, "?" if kernels is None else kernels, "?" if nodes is None else nodes)
 def run_accept(self, *, bs, slot, prefix_lens, body: Callable[[torch.Tensor], None], pinned: Callable[[], Dict]) -> None:
  prefix = self._stage("prefix_lens", prefix_lens, self.max_bs)
  self._run("accept", bs, slot, lambda: body(prefix), lambda: dict(pinned(), prefix=prefix))
 def run_kv(self, *, bs, slot, cache_loc, body: Callable[[torch.Tensor], None], pinned: Callable[[], Dict]) -> None:
  loc = self._stage("cache_loc", cache_loc, self.max_bs * self._block)
  self._run("kv", bs, slot, lambda: body(loc), lambda: dict(pinned(), loc=loc))
 def _tick(self) -> None:
  self._steps += 1
  if self._steps % STATS_EVERY == 0:
   logger.info("DFLASH-SEAM-GRAPH stats: rank %d steps=%d %s graphs=%d", self.rank, self._steps,
      " ".join(f"{k}={v}" for k, v in self.counts.items()), len(self._graphs))
def seam_static_disabled_reason(*, is_cuda: bool, graphs_on: bool, worker) -> Optional[str]:
 """Why the seam graphs cannot run on this deployment (None = they can). Logged once at init."""
 if not is_cuda:
  return "not CUDA"
 if not graphs_on:
  return "decode CUDA graphs are off"
 if worker._target_logits_processor is None:
  return "the verify logits gather is not deferred"
 # SELECTOR-COMPAT: the DFlash2 selector only changes the draft phase; a sampled selector step sets
 # _selector_sample, which _seam_step_ok refuses per step (stock path).
 if worker.lilicorr is not None or worker._is_domino:
  return "a lilicorr / domino draft head is configured"
 if not (worker._use_triton_accept_bonus and worker._use_fused_kv_materialize and worker._fused_kv_helper is not None):
  return "Triton accept or the fused KV materialize is off"
 return None
def nccl_comms_or_reason(groups: List) -> Tuple[List, Optional[str]]:
 """The pynccl communicators the captured collectives need (one per distinct group of size > 1)."""
 comms, seen = [], set()
 for g in groups:
  if g is None or g.world_size <= 1 or id(g) in seen:
   continue
  seen.add(id(g))
  c = getattr(g, "pynccl_comm", None)
  if c is None:
   return [], f"group {getattr(g, 'unique_name', '?')} has no pynccl communicator (graph-mode NCCL)"
  comms.append(c)
 return comms, None
