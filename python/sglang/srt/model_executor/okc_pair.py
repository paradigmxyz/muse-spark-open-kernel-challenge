# OKC_PAIR: a prefill pass of up to 2x16384 tokens runs as two halves interleaved on two streams (A on a second runner).
import contextlib
import contextvars
import copy
import logging
import threading
import torch
from sglang.srt import okc_flags
logger = logging.getLogger(__name__)
N = 16384
_pair = None
def enabled():
 return okc_flags.get("OKC_PAIR") == "1" and _pair is not None
def budget(sched, chunk, max_prefill):
 if not enabled() or chunk != N or max_prefill != N:
  return chunk, max_prefill
 reqs = list(sched.waiting_queue) + ([sched.chunked_req] if sched.chunked_req is not None else [])
 if any(r.return_logprob or r.multimodal_inputs is not None or getattr(r, "input_embeds", None) is not None for r in reqs):
  return chunk, max_prefill
 return 2 * N, 2 * N
def mark(batch, forward_batch, capture_hidden_mode, model_runner):
 if enabled() and _pair.mr is model_runner and forward_batch.forward_mode.is_extend() and len(forward_batch.input_ids) > N:
  forward_batch.okc_pair_src = (batch, capture_hidden_mode)
def _swap_attr(objs, attr, values):
 old = [getattr(o, attr) for o in objs]
 for o, v in zip(objs, values):
  setattr(o, attr, v)
 return old
class _Pair:
 def __init__(self, model_runner, runner1):
  from sglang.srt.model_executor import input_buffers
  from sglang.srt.runtime_context import get_exec, get_parallel
  self.mr, self.r1 = model_runner, runner1
  groups = [get_parallel().tp_group]
  rep = next((m._okc_o_replication for m in model_runner.model.modules() if hasattr(m, "_okc_o_replication")), None)
  if rep is not None and okc_flags.get("OKC_PAIR_OCOMM") == "1":
   groups += [rep.exchange, rep.reduction]
  from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
  comms = [g.pynccl_comm and PyNcclCommunicator(group=g.cpu_group, device=g.device, is_symmetric_memory_enabled=g.is_symmetric_memory_enabled()) for g in groups]
  states = [m._okc_d2u["shadow"] for m in model_runner.model.modules() if isinstance(getattr(m, "_okc_d2u", None), dict) and m._okc_d2u.get("shadow")]
  arena = None
  if states:
   a = states[0]["arena"]
   arena = dict({k: torch.empty_like(a[k]) for k in ("w13", "w2", "gs13", "gs2")}, stream=torch.cuda.Stream(), released=torch.cuda.Event(), used=False)
  cfg = get_exec().graph.cuda_graph_config.prefill
  bs, pool = cfg.bs, input_buffers._forward_input_buffer_pool
  old_comm = _swap_attr(groups, "pynccl_comm", comms)
  old_arena = _swap_attr_dicts(states, "arena", arena)
  cfg.bs, input_buffers._forward_input_buffer_pool = [N], {}
  # OKC_DRAFT_SKIP=2: runner2 records no taps; a half A the draft reads runs on runner1 instead
  self.tapfree = [m for m in model_runner.model.modules() if hasattr(m, "layers_to_capture")] if okc_flags.get("OKC_DRAFT_SKIP") == "2" else []
  for m in self.tapfree:
   m._okc_no_taps = True
  try:
   self.r2 = _make_runner2(type(runner1))(model_runner)
  finally:
   for m in self.tapfree:
    m._okc_no_taps = False
   cfg.bs, input_buffers._forward_input_buffer_pool = bs, pool
   _swap_attr_dicts(states, "arena", old_arena)
   _swap_attr(groups, "pynccl_comm", old_comm)
  self.arena, self.comms = arena, comms
  self.streams = (torch.cuda.Stream(), torch.cuda.Stream())
  from sglang.srt.model_executor import forward_context
  from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import context
  be = model_runner.attn_backend
  self.swaps = [(forward_context, "_current"), (context, "_in_breakable_cuda_graph")]
  self.swaps += [(be, k) for k in ("forward_metadata", "forward_metadata_spec_decode_expand") if hasattr(be, k)]
  from sglang.srt.model_executor.runner.shape_key import ShapeKey
  g1, g2 = (r.backend._graphs.get(ShapeKey(size=N)) for r in (runner1, self.r2))
  self.aligned = bool(g1 and g2 and len(g1._segments) == len(g2._segments) and g1._okc_tail == g2._okc_tail)
  if not self.aligned:
   logger.warning("OKC_PAIR: the two %d graphs differ in segment structure; every pass runs serially", N)
def _swap_attr_dicts(states, key, value):
 if not states:
  return None
 old = states[0][key]
 for s in states:
  s[key] = value
 return old
class _Held:
 out = None
def _make_runner2(base):
 from sglang.srt.distributed.parallel_state import graph_capture
 class PairRunner(base):
  def _next_token_logits_buffer(self, rows):
   return None
  def _capture(self):
   be = self.backend
   be._pool = torch.cuda.graph_pool_handle()
   slice_ = be._slice_output
   be._alloc_full_buffer = lambda output, size: _Held()
   be._copy_output_to_buffer = lambda output, buffer, rows: setattr(buffer, "out", output)
   be._slice_output = lambda out, rows: slice_(out.out if isinstance(out, _Held) else out, rows)
   with graph_capture(stream=torch.cuda.Stream()) as ctx:
    self.stream = ctx.stream
    with self.backend.capture_session(self.stream):
     self._capture_one_stream()
 return PairRunner
def setup(model_runner, runner1):
 global _pair
 if okc_flags.get("OKC_PAIR") != "1" or runner1 is None or model_runner.is_draft_worker:
  return
 if N not in getattr(runner1, "capture_num_tokens", ()):
  logger.warning("OKC_PAIR off: no %d bucket", N)
  return
 free0 = torch.cuda.mem_get_info()[0]
 _pair = _Pair(model_runner, runner1)
 logger.info("OKC_PAIR on: second %d-token prefill runner, %.2f GiB", N, (free0 - torch.cuda.mem_get_info()[0]) / 2**30)
def _half(batch, lo, hi, dev):
 ext, pre, start, idx, lens, pres = list(batch.extend_lens), list(batch.prefix_lens), 0, [], [], []
 for j, e in enumerate(ext):
  a, b = max(lo, start), min(hi, start + e)
  if a < b:
   idx.append(j)
   lens.append(b - a)
   pres.append(pre[j] + a - start)
   ends = b == start + e
  start += e
 sl = slice(idx[0], idx[-1] + 1)
 sb = copy.copy(batch)
 sb.reqs, sb.extend_lens, sb.prefix_lens = batch.reqs[sl], lens, pres
 seq = torch.tensor([p + e for p, e in zip(pres, lens)], dtype=batch.seq_lens_cpu.dtype)
 sb.seq_lens_cpu, sb.seq_lens, sb.seq_lens_sum = seq, seq.to(dev, non_blocking=True), int(seq.sum())
 if batch.orig_seq_lens is not None:
  sb.orig_seq_lens = sb.seq_lens.to(batch.orig_seq_lens.dtype)
 sb.req_pool_indices = batch.req_pool_indices[sl]
 if getattr(batch, "req_pool_indices_cpu", None) is not None:
  sb.req_pool_indices_cpu = batch.req_pool_indices_cpu[sl]
 if getattr(batch, "max_seq_len_host", None) is not None:
  sb.max_seq_len_host = int(seq.max())
 sb.input_ids, sb.out_cache_loc, sb.extend_num_tokens = batch.input_ids[lo:hi], batch.out_cache_loc[lo:hi], hi - lo
 for k in ("extend_logprob_start_lens", "multimodal_inputs", "top_logprobs_nums", "token_ids_logprobs"):
  v = getattr(batch, k, None)
  if isinstance(v, list):
   setattr(sb, k, v[sl])
 return sb, ends
class _Ctl:
 def __init__(self, swaps):
  self.cv, self.turn, self.done = threading.Condition(), 0, [False, False]
  self.swaps = swaps
  snap = [getattr(o, a) for o, a in swaps]
  self.main, self.saved = snap, [list(snap), list(snap)]
  self.seg, self.brk = [[None, None], [None, None]], None
 def _load(self, x):
  for (o, a), v in zip(self.swaps, self.saved[x]):
   setattr(o, a, v)
 def wait(self, x):
  with self.cv:
   while self.turn != x and not self.done[1 - x]:
    self.cv.wait()
 def pass_turn(self, x, finished=False):
  self.saved[x] = [getattr(o, a) for o, a in self.swaps]
  with self.cv:
   self.done[x] |= finished
   self.turn = 1 - x
   self.cv.notify_all()
   if not finished:
    while self.turn != x and not self.done[1 - x]:
     self.cv.wait()
  if not finished:
   self._load(x)
 def hook(self, x, i, phase):
  cur = torch.cuda.current_stream()
  if phase == 0:
   if not self.done[1 - x]:
    self.pass_turn(x)
   w = self.seg[1 - x][x]
   if w is not None:
    cur.wait_event(w)
   return
  if phase == 1 or x == 0:
   e = torch.cuda.Event()
   e.record()
   if phase == 1:
    self.seg[x] = [self.seg[x][1], e]
   else:
    self.brk = e
  if x == 1 and phase == 1 and self.brk is not None:
   cur.wait_event(self.brk)
def _run(runner, fb, mr):
 kwargs = mr._extend_forward_kwargs(fb, None)
 if runner.can_run_graph(fb):
  return runner.execute(fb, **kwargs)
 return mr.eager_runner.execute(fb, pp_proxy_tensors=None)
def execute(mr, fb):
 from sglang.srt.layers.logits_processor import LogitsProcessorOutput
 from sglang.srt.model_executor.forward_batch_info import ForwardBatch
 from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import okc_step_hook
 p = _pair
 batch, chm = fb.okc_pair_src
 total = len(fb.input_ids)
 halves = []
 for lo, hi in ((0, N), (N, total)):
  sb, ends = _half(batch, lo, hi, fb.input_ids.device)
  h = ForwardBatch.init_new(sb, mr, capture_hidden_mode=chm, return_hidden_states_before_norm=False)
  if not ends:
   h.contains_last_prefill_chunk = any(r.extend_end == len(r.full_untruncated_fill_ids) for r in sb.reqs[:-1])
  h.okc_skip_taps = okc_flags.dskip(sb)
  mr._prepare_eager_forward_batch(h)
  halves.append((h, ends))
 runners, outs = (p.r1 if p.tapfree and not halves[0][0].okc_skip_taps else p.r2, p.r1), [None, None]
 if total != 2 * N or not p.aligned or runners[0] is p.r1 or not (runners[0].can_run_graph(halves[0][0]) and p.r1.can_run_graph(halves[1][0])):
  outs[0] = _run(runners[0], halves[0][0], mr)
  outs[0].next_token_logits = outs[0].next_token_logits.clone()
  outs[1] = _run(p.r1, halves[1][0], mr)
 else:
  ctl, cur, errs = _Ctl(p.swaps), torch.cuda.current_stream(), []
  dev, inf, grad = torch.cuda.current_device(), torch.is_inference_mode_enabled(), torch.is_grad_enabled()
  def body(x):
   torch.cuda.set_device(dev)
   try:
    with torch.inference_mode(inf), torch.set_grad_enabled(grad), torch.cuda.stream(p.streams[x]):
     okc_step_hook.set(lambda i, ph: ctl.hook(x, i, ph))
     ctl.wait(x)
     ctl._load(x)
     if x:
      torch.cuda.current_stream().wait_stream(p.streams[0])
     outs[x] = _run(runners[x], halves[x][0], mr)
   except BaseException as exc:
    errs.append(exc)
   finally:
    ctl.pass_turn(x, finished=True)
  for s in p.streams:
   s.wait_stream(cur)
  threads = [threading.Thread(target=contextvars.copy_context().run, args=(body, x)) for x in (0, 1)]
  from sglang.srt.model_executor.runner_backend import breakable_cuda_graph_backend as bb
  with bb.graph_pool_replay_scope():
   scope, bb.graph_pool_replay_scope = bb.graph_pool_replay_scope, contextlib.nullcontext
   try:
    for t in threads:
     t.start()
    for t in threads:
     t.join()
   finally:
    bb.graph_pool_replay_scope = scope
  ctl.saved[0] = ctl.saved[1] = ctl.main
  ctl._load(0)
  for s in p.streams:
   cur.wait_stream(s)
  if errs:
   raise errs[0]
 a, b = outs
 keep = halves[0][0].batch_size - (0 if halves[0][1] else 1)
 logits = torch.cat([a.next_token_logits[:keep], b.next_token_logits])
 hs, sa, sb = a.hidden_states, halves[0][0].okc_skip_taps, halves[1][0].okc_skip_taps
 if hs is not None and not sb:  # a half the draft never reads is not concatenated
  hs = b.hidden_states if sa else torch.cat([hs, b.hidden_states])
 out = LogitsProcessorOutput(next_token_logits=logits, hidden_states=hs)
 out.okc_row0 = N if hs is not None and sa and not sb else 0
 return out
