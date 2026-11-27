"""Hopper SP prefill MoE: copy-engine all-gather -> experts -> reduce-scatter, pipelined (no SMs spent on comm).

Under plain-NCCL sequence parallelism (layers/layernorm_sp.py) every MoE layer gathers the normed input and routing
of all tokens, runs this rank's experts and reduce-scatters the partial sums:

- Each rank stages its shard (x, top-k scores, top-k ids) in a symmetric send buffer; the experts run on groups of
  rank shards while the next group is pulled (a token's result does not depend on the grouping).
- Shards of >= ``_GROUP_TOKENS / 2`` rows run as [own shard], [next 6], [last]: the first call waits for no pull, the
  middle one is large. Smaller shards run as equal groups of ``g`` shards (>= ``_GROUP_TOKENS`` tokens) in a per-rank rotated order.
- Output rows go straight to their owners' receive slots; after a barrier each rank sums its slots in fp32 in rank
  order (NCCL's ring sums in bf16). Fused W4A16 experts: the last call's finalize writes its owner's slot over NVLink,
  rows of tokens without a local expert are left alone, and pf_rsum sums only the slots of ranks holding one of the
  token's experts, in torch's order (bit-identical to the plain sum).
- Guests (full chunks, ``share_experts``): every rank plans alike from the shards' expert histograms; a slow rank's
  expert runs for some shards in the middle call of a rank holding it as an EP replica, in that rank's partial (sum
  order only); launches are plan-free.

SGLANG_MUSE_SPARK_PREFILL_SP_MOE_PIPE=0 keeps the NCCL path (and the reduce-scatter o_proj).
"""

from __future__ import annotations

from typing import Callable, List, Optional

import torch

ExpertsFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

_GROUP_TOKENS = 4096  # tokens per experts call (the prefill path's chunk)


class SPMoEPipe:
    def __init__(self, group_name: str, rank: int, world: int, max_rows: int, hidden: int, topk: int):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank, self.world, self.max_rows, self.hidden, self.topk, self.group = rank, world, max_rows, hidden, topk, group_name
        # send: x bf16 [max_rows, hidden] | scores fp32 [max_rows, topk] | ids (up to 8 bytes) [max_rows, topk]
        self.x_bytes = max_rows * hidden * 2
        self.s_bytes = max_rows * topk * 4
        self.i_bytes = max_rows * topk * 8
        self.recv_off = self.x_bytes + self.s_bytes + self.i_bytes
        self.slot_bytes = max_rows * hidden * 2
        total = self.hist = self.recv_off + world * self.slot_bytes
        total += 1024  # the shard's expert histogram
        device = torch.device("cuda", torch.cuda.current_device())
        self.buf = symm_mem.empty(total, dtype=torch.uint8, device=device)
        self.handle = symm_mem.rendezvous(self.buf, group_name)
        self.peers = [self.handle.get_buffer(r, (total,), torch.uint8, 0) for r in range(world)]
        self.pull_stream = torch.cuda.Stream(device=device)
        self.push_stream = torch.cuda.Stream(device=device)
        self.prefetch = None  # SPOProj's weight gather, after the pulls
        self.stage = None  # guests: gd (guest row, plan), histogram addresses

    def supports(self, rows: int, hidden: int) -> bool:
        # Equal groups: every experts call gets a full chunk (no smaller expert launches than the NCCL path), in >= 2 steps.
        g = self._group(rows)
        return hidden == self.hidden and rows <= self.max_rows and g * rows >= _GROUP_TOKENS and self.world // g >= 2

    def _group(self, rows: int) -> int:
        g = 1
        while g * 2 <= self.world // 2 and g * rows < _GROUP_TOKENS:
            g *= 2
        return g

    def _calls(self, rows: int, large_calls: bool) -> List[List[int]]:
        """The rank shards of every experts call, in this rank's order."""
        g, world = self._group(rows), self.world
        if large_calls and world == 8 and 2 * rows >= _GROUP_TOKENS:
            walk = [(self.rank + k) % world for k in range(world)]
            return [walk[:1], walk[1:-1], walk[-1:]]
        # Equal groups in a rotated order, so a source or destination rank serves g peers at a time.
        n = world // g
        return [[q * g + (j + self.rank) % g for j in range(g)] for q in ((self.rank // g + k) % n for k in range(n))]

    def _send_views(self, b: torch.Tensor, rows: int, ids_dtype: torch.dtype):
        x = b[: self.x_bytes].view(torch.bfloat16)[: rows * self.hidden].view(rows, self.hidden)
        s = b[self.x_bytes : self.x_bytes + self.s_bytes].view(torch.float32)
        i = b[self.x_bytes + self.s_bytes : self.recv_off].view(ids_dtype)
        n = rows * self.topk
        return x, s[:n].view(rows, self.topk), i[:n].view(rows, self.topk)

    def _slot(self, b: torch.Tensor, slot: int, rows: int) -> torch.Tensor:
        a = self.recv_off + slot * self.slot_bytes
        return b[a : a + rows * self.hidden * 2].view(torch.bfloat16).view(rows, self.hidden)

    def __call__(
        self,
        x: torch.Tensor,
        scores: torch.Tensor,
        ids: torch.Tensor,
        experts: ExpertsFn,
        large_calls: bool = False,
        guest: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x bf16 [rows, hidden], scores fp32 / ids int [rows, topk]: this rank's shard. Returns the reduced shard.

        ``experts(x, scores, ids, out)`` returns the experts' output for a group, written into ``out`` when it can.
        ``large_calls``: the experts take a 6-shard call without token-proportional temporaries (fused W4A16 path).
        ``guest``: the layer's EP replica table (``share_experts``); experts then take ``skip`` as 5th argument."""
        rows, world = x.shape[0], self.world
        ids_dtype = ids.dtype
        assert x.dtype == torch.bfloat16 and scores.dtype == torch.float32 and ids.element_size() <= 8
        main = torch.cuda.current_stream()
        sx, ss, si = self._send_views(self.buf, rows, ids_dtype)
        if sx.data_ptr() != x.data_ptr():  # else sp_stage wrote it
            sx.copy_(x)
        ss.copy_(scores)
        si.copy_(ids)
        calls = self._calls(rows, large_calls)
        own_first = calls[0] == [self.rank]  # the first call runs on this rank's inputs and writes its own receive slot
        g = guest is not None and len(calls) == 3
        if large_calls:
            from sglang.kernels.ops.moe.muse_spark_fused_moe_w4a16 import _pf_module

            pf, ids32 = _pf_module(), ids.to(torch.int32).contiguous()
            gd, hp = self.stage or (ids32,) * 2
        if g:
            pf.pf_plan(ids32, self.buf[self.hist :].view(torch.int32), ids32[:0], 0)
        self.handle.barrier(channel=0)
        # Gathered inputs and outputs in call order, so every call is one contiguous range.
        n = world * rows
        gx = torch.empty((n, self.hidden), dtype=torch.bfloat16, device=x.device)
        gs = torch.empty((n, self.topk), dtype=torch.float32, device=x.device)
        gi = torch.empty((n, self.topk), dtype=ids_dtype, device=x.device)
        out = torch.empty((n, self.hidden), dtype=torch.bfloat16, device=x.device)
        bounds = [sum(len(c) for c in calls[:i]) for i in range(len(calls) + 1)]
        pulled = [torch.cuda.Event() for _ in calls]
        self.pull_stream.wait_stream(main)
        with torch.cuda.stream(self.pull_stream):
            for i, shards in enumerate(calls):
                for k, r in enumerate(shards, bounds[i]):
                    if own_first and i == 0:
                        continue
                    px, ps, pi = self._send_views(self.peers[r], rows, ids_dtype)
                    gx[k * rows : (k + 1) * rows].copy_(px)
                    gs[k * rows : (k + 1) * rows].copy_(ps)
                    gi[k * rows : (k + 1) * rows].copy_(pi)
                pulled[i].record()
            if self.prefetch is not None:
                self.prefetch()
                self.prefetch = None
        self.push_stream.wait_stream(main)
        for i, shards in enumerate(calls):
            a, b = bounds[i] * rows, bounds[i + 1] * rows
            if own_first and i == 0:
                slot = self._slot(self.buf, self.rank, rows)
                y = experts(x, scores, ids, slot)
                if y.data_ptr() != slot.data_ptr():
                    slot.copy_(y)
                if g:  # plan-free own call; the plan follows it on this stream (no launch-order assumption)
                    pf.pf_plan(hp, gd, guest, self.rank)
                continue
            main.wait_event(pulled[i])
            ex = experts
            if g:
                ex = lambda *a: experts(*a, (gd, shards[0], rows))
            if own_first and large_calls and i == len(calls) - 1:
                ex(gx[a:b], gs[a:b], gi[a:b], self._slot(self.peers[shards[0]], self.rank, rows))
                continue
            y = ex(gx[a:b], gs[a:b], gi[a:b], out[a:b])
            if y.data_ptr() != out[a:b].data_ptr():
                out[a:b].copy_(y)
            done = torch.cuda.Event()
            done.record()
            self.push_stream.wait_event(done)
            with torch.cuda.stream(self.push_stream):
                for k, r in enumerate(shards, bounds[i]):
                    self._slot(self.peers[r], self.rank, rows).copy_(out[k * rows : (k + 1) * rows])
        # Join both copy streams before anything is freed: the temporaries were allocated on `main`, so later
        # reuse is ordered after these copies without record_stream.
        main.wait_stream(self.pull_stream)
        main.wait_stream(self.push_stream)
        self.handle.barrier(channel=0)
        slots = self.buf[self.recv_off : self.recv_off + world * self.slot_bytes].view(torch.bfloat16)
        if large_calls:
            y = x.new_empty((rows, self.hidden))
            pf.pf_sum(slots, self.max_rows * self.hidden, ids32, y, world, gd, self.rank if g else -1)
            return y
        slots = slots.view(world, self.max_rows, self.hidden)[:, :rows]
        return slots.sum(0, dtype=torch.float32).to(torch.bfloat16)


class SPOProj:
    """SP prefill o_proj as an all-to-all + one full-K GEMM, not a reduce-scatter of tp bf16 partials: ranks stage their
    heads' output in the pipe's receive slots (by layer parity; peers read it before their next barrier) and pull their
    token rows. The next layer's full weight is gathered from symmetric shards behind the MoE pipe's pulls."""

    def __init__(self, pipe: SPMoEPipe, linears):
        import torch.distributed._symmetric_memory as symm_mem

        w = linears[0].weight
        self.p, self.n, self.i, self.w = pipe, len(linears), None, w.new_empty((pipe.world, *w.shape))
        self.buf = symm_mem.empty((self.n, *w.shape), dtype=w.dtype, device=w.device)
        h = symm_mem.rendezvous(self.buf, pipe.group)
        self.peers = [h.get_buffer(r, self.buf.shape, w.dtype) for r in range(pipe.world)]
        for j, linear in enumerate(linears):  # decode uses the shards in place
            self.buf[j].copy_(linear.weight)
            linear.weight.data, linear.sp_oproj = self.buf[j], j

    def _pull(self, dst, src):  # copy engines, rotated over peers
        for d in range(self.p.world):
            r = (self.p.rank + d) % self.p.world
            dst[r].copy_(src(r))

    def _fetch(self, j: int):
        self._pull(self.w, lambda r: self.peers[r][j])
        self.i = j

    def view(self, j: int, t: int, k: int):  # layer j's staging slots [world, t / world, k] in a rank's buffer
        a = self.p.recv_off + (j & 1) * self.p.world * self.p.slot_bytes // 2
        return lambda b: b[a : a + t * k * 2].view(torch.bfloat16).view(self.p.world, -1, k)

    def __call__(self, j: int, x):
        from sglang.kernels.ops.gemm.muse_spark_skinny_gemm import blocked_gemm

        P, (t, k) = self.p, x.shape
        if self.i != j:
            self._fetch(j)
        view = self.view(j, t, k)
        if x.data_ptr() != view(P.buf).data_ptr():
            view(P.buf).view(t, k).copy_(x)
        P.handle.barrier(channel=0)
        g = torch.empty_like(view(P.buf))
        self._pull(g, lambda r: view(P.peers[r])[P.rank])
        out = blocked_gemm(g, self.w)
        P.prefetch = (lambda: self._fetch(j + 1)) if j + 1 < self.n else None
        return out


def share_experts(layer) -> None:
    """Guests use the layer's EP replicas (_ep_rep: [32 + copies]-row buffers behind the parameters, their table).
    SGLANG_MUSE_SPARK_SP_GUEST=0: off."""
    from sglang.srt.utils import get_bool_env_var

    P, rep = _pipe, getattr(layer, "_ep_rep", None)
    if P is None or P.world != 8 or rep is None or not len(rep[1]) or not get_bool_env_var("SGLANG_MUSE_SPARK_SP_GUEST", "true"):
        return
    layer.sp_guest = rep[1]
    if P.stage is None:
        dev = rep[1].device
        g = torch.full((256,), -1, dtype=torch.int32, device=dev)
        g[96:128] = torch.arange(32)  # guest calls' slot -> weight row map (pf_moe)
        P.stage = g, torch.tensor([p.data_ptr() + P.hist for p in P.peers], device=dev)


_pipe: Optional[SPMoEPipe] = None
_oproj: Optional[SPOProj] = None


def init_sp_oproj(linears):
    """Collective, after weight loading."""
    global _oproj
    w = linears[0].weight
    if _pipe and not _oproj and w.dtype == torch.bfloat16 and 2 * w.shape[1] <= _pipe.hidden and w.shape[0] % 256 == w.shape[1] % 64 == 0:
        _oproj = SPOProj(_pipe, linears)
        torch.cuda.empty_cache()


def sp_oproj(linear, x: torch.Tensor) -> Optional[torch.Tensor]:
    j = getattr(linear, "sp_oproj", None)  # needs the pipe (prefetch)
    if j is None or not _pipe.supports(x.shape[0] // _pipe.world, _pipe.hidden):
        return None
    return _oproj(j, x)


def sp_oproj_norm_gate(linear, op, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``op(x, g)`` (FusedRMSNormGate), written straight into the staging slots when ``linear`` runs as SPOProj."""
    from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
    from sglang.kernels.spec import KernelBackend
    from sglang.srt.runtime_context import get_forward

    j, (t, k) = getattr(linear, "sp_oproj", None), x.shape
    if j is None or not get_forward().sp_active or t % _pipe.world or not _pipe.supports(t // _pipe.world, _pipe.hidden) or not op.backend_eligible(KernelBackend.JIT, x, g):
        return op(x, g)
    out = _oproj.view(j, t, k)(_pipe.buf).view(t, k)
    return rms_norm_gate(x, g if op._use_o_gate else None, op._effective_weight, head_dim=op._head_dim, eps=op._eps, has_norm=op._use_o_norm, out=out)


def init_sp_moe_pipe(tp_group, max_tokens: int, hidden: int, topk: int) -> None:
    """Collective: allocate the symmetric buffers once, at model construction (never during graph capture)."""
    global _pipe
    world = tp_group.world_size
    max_rows = -(-max_tokens // world)
    _pipe = SPMoEPipe(tp_group.device_group.group_name, tp_group.rank_in_group, world, max_rows, hidden, topk)


def sp_stage(moe, x: torch.Tensor) -> torch.Tensor:
    """The pre-expert norm, written straight into the send buffer for a pipe shard (bit-exact F.rms_norm)."""
    from sglang.kernels.ops.moe.muse_spark_fused_moe_w4a16 import _pf_module

    n, P = moe.pre_expert_norm, _pipe  # the pipe implies plain-NCCL SP
    w = n._get_effective_weight()
    if P and not moe.use_megamoe and w.dtype == x.dtype == torch.bfloat16 and x.is_contiguous() and P.supports(*x.shape):
        _pf_module().pf_rms(x, w, y := P._send_views(P.buf, len(x), x.dtype)[0], n.eps)
        return y
    return n(x)


def get_sp_moe_pipe(x: torch.Tensor, scores: torch.Tensor) -> Optional[SPMoEPipe]:
    if _pipe is None or scores.dtype != torch.float32 or x.dtype != torch.bfloat16:
        return None
    return _pipe if _pipe.supports(x.shape[0], x.shape[1]) else None
