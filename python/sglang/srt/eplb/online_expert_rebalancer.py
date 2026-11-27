"""Online expert load balancer swapping physical MoE experts across EP ranks."""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from sglang.srt.distributed.parallel_state import get_moe_ep_group
from sglang.srt.environ import envs

# fmt: off
logger = logging.getLogger(__name__)
TOUCH_COST, ROUTE_COST, TOKENS_PER_PASS = 6.4, 0.15, 1024
class ExpertLoadCounter(nn.Module):
    def __init__(self, *, physical_to_logical, num_local_experts, ep_rank, device, expert_stacks, swap_router_rows=None, disable_hits=None):
        super().__init__()
        self.num_local_experts, self.ep_rank, self.physical_to_logical = num_local_experts, ep_rank, (p2l := physical_to_logical.to("cpu", torch.int64))
        bufs = torch.zeros((2, num_local_experts, 2), dtype=torch.int32, device=device), p2l.to(device, torch.int32), torch.argsort(p2l).to(device, torch.int32)
        for k, v in zip(("hits", "physical_to_logical_device", "logical_to_physical_device"), bufs): self.register_buffer(k, v, persistent=False)
        self.expert_stacks, self.swap_router_rows, self.disable_hits = expert_stacks, swap_router_rows, disable_hits
    @torch.no_grad()
    def swap_experts_(self, swaps, group):
        if not (sts := self.expert_stacks()): return
        n, rk = self.num_local_experts, self.ep_rank
        xf = [(s[u % n], torch.empty_like(s[u % n]), v // n) for p, q in swaps if rk in (p // n, q // n) for u, v in [(p, q) if rk == p // n else (q, p)] for s in sts]
        _send_recv_peers(xf, group)
        for d, b, _ in xf: d.copy_(b)
        for p, q in swaps:
            lp, lq = int(self.physical_to_logical[p]), int(self.physical_to_logical[q])
            if self.swap_router_rows: self.swap_router_rows(p, q)
            swap_expert_rows_((self.physical_to_logical, self.physical_to_logical_device), p, q)
            swap_expert_rows_((self.logical_to_physical_device,), lp, lq)
def swap_expert_rows_(tensors, a, b, *, dim=0):
    for t in tensors:
        r = t.movedim(dim, 0)
        r[[a, b]] = r[[b, a]]
def _send_recv_peers(xf, g):
    if not xf: return
    if g is not None and not isinstance(g, dist.ProcessGroup):
        with g.change_state(enable=True):
            g.group_start()
            for s, r, p in xf:
                for fn, b in ((g.send, s), (g.recv, r)):
                    if b is not None: fn(b.reshape(-1).view(torch.uint8), p)
            g.group_end()
        return
    for w in dist.batch_isend_irecv([dist.P2POp(fn, b, dist.get_global_rank(g, p), g) for s, r, p in xf for fn, b in ((dist.isend, s), (dist.irecv, r)) if b is not None]): w.wait()
def plan_swaps_per_forward_class(cost, *, ep_size, max_swaps, min_gain):
    c, sq = cost.to("cpu", torch.float64).numpy().copy(), np.square
    nc, ne = c.shape
    nl, mv, ld = ne // ep_size, np.zeros(ne, bool), c.reshape(nc, ep_size, -1).sum(2)
    st = bm = ld.max(1).sum()
    tm, sc, sw, bk = min_gain * ld.mean(1).sum(), 1e-6 / max(float(ld.mean()), 1e-12), [], 0
    for _ in range(max_swaps):
        ss0, bs = sq(ld).sum(), None
        best = ld.max(1).sum() + sc * ss0 - 1e-12
        for hi, lo in sorted({(int(h), int(l)) for r in ld for o in [np.argsort(r)] for h in o[-2:] for l in o[:2] if h != l}):
            a, b, oth = np.arange(hi * nl, (hi + 1) * nl), np.arange(lo * nl, (lo + 1) * nl), ld.copy()
            d, oth[:, [hi, lo]] = c[:, a, None] - c[:, None, b], -np.inf
            nh, nl0 = ld[:, hi, None, None] - d, ld[:, lo, None, None] + d
            ob = np.maximum(np.maximum(nh, nl0), oth.max(1)[:, None, None]).sum(0) + sc * (ss0 - sq(ld[:, [hi, lo]]).sum() + (sq(nh) + sq(nl0)).sum(0))
            ob[mv[a]] = ob[:, mv[b]] = np.inf
            if ob.flat[i := int(ob.argmin())] < best: best, bs = ob.flat[i], (int(a[i // nl]), int(b[i % nl]))
        if bs is None: break
        p, q = bs
        d = c[:, p] - c[:, q]
        ld[:, p // nl] -= d
        ld[:, q // nl] += d
        c[:, [p, q]], mv[[p, q]] = c[:, [q, p]], True
        sw.append(bs)
        if (m := ld.max(1).sum()) < bm - 1e-9: bm, bk = m, len(sw)
    return [] if st - bm < tm else sw[:bk]
class OnlineExpertRebalancer:
    interval, max_swaps, min_gain, decay = 256, 16, 0.01, 0.75
    def __init__(self, counters, group, *, first_interval=None, max_swaps=None):
        s, fi = self, self.interval if first_interval is None else first_interval
        s.max_swaps = envs.SGLANG_MUSE_SPARK_EPLB_MAX_SWAPS.get() if max_swaps is None else max_swaps
        s.counters, s.group, s.first_interval, s.pynccl_comm = counters, group, fi, (pc := getattr(group, "pynccl_comm", None))
        s._p2p, s.num_forward_passes, s._pending, s.num_events = pc or getattr(group, "device_group", None), s.interval - fi, None, 0
        s.max_events = mx = envs.SGLANG_MUSE_SPARK_EPLB_MAX_EVENTS.get()
        s._done, s.active = mx <= 0, mx > 0
        nc, nl = counters[0].hits.shape[:2]
        s.cost = torch.zeros((len(counters), nc, nl * group.world_size), dtype=torch.float64, device="cpu")
        if s._done: s._stop_hits()
    def _stop_hits(self):
        for c in self.counters:
            if c.disable_hits: c.disable_hits()
    @staticmethod
    def from_model(model):
        if not (cs := [m for m in model.modules() if isinstance(m, ExpertLoadCounter) and m.expert_stacks()]): return None
        (r := OnlineExpertRebalancer(cs, get_moe_ep_group(), first_interval=envs.SGLANG_MUSE_SPARK_EPLB_FIRST_INTERVAL.get())).warm_up_communication()
        r.active = False
        return r
    def reset(self, startup_calib=False):
        for c in self.counters:
            if not c.hits.is_meta: c.hits.zero_()
        self.cost.zero_()
        self.num_forward_passes, self._pending, self.active = self.interval - (1 if startup_calib else self.first_interval), None, not self._done
    @torch.no_grad()
    def warm_up_communication(self):
        if (ws := self.group.world_size) > 1:
            z, rk = self.counters[0].hits.new_zeros(1), self.group.rank_in_group
            self._all_gather(z.new_empty((ws,)), z)
            rcv = z.new_empty((ws, 1))
            _send_recv_peers([(z, rcv[p], p) for p in range(ws) if p != rk], self._p2p)
    def _all_gather(self, out, inp):
        if (pc := self.pynccl_comm) is None: self.group.all_gather_into_tensor(out, inp)
        else:
            with pc.change_state(enable=True): pc.all_gather(out, inp)
    def on_forward_pass_end(self, num_tokens=0):
        s = self
        if s._done or not s.active or torch.cuda.is_current_stream_capturing(): return
        if s._pending is not None:
            s._apply_counts()
            if s._done: return
        pr = s.num_forward_passes
        s.num_forward_passes += 1 + num_tokens // TOKENS_PER_PASS
        if s.num_forward_passes // s.interval != pr // s.interval: s._gather_counts()
    @torch.no_grad()
    def _gather_counts(self):
        h, ws = torch.stack([c.hits for c in self.counters]), self.group.world_size
        for c in self.counters: c.hits.zero_()
        self._all_gather(g := h.new_empty((ws * h.numel(),)), h.view(-1))
        g = g.view(ws, *h.shape).permute(1, 2, 0, 3, 4).flatten(2, 3)
        if not g.is_cuda:
            self._pending = g, None
            return
        cp, ev = torch.empty(g.shape, dtype=g.dtype, pin_memory=True).copy_(g, non_blocking=True), torch.cuda.Event()
        ev.record()
        self._pending = cp, ev
    @torch.no_grad()
    def _apply_counts(self):
        s, (g, ev), self._pending = self, self._pending, None
        if ev is not None: ev.synchronize()
        fw, rt = g.double().unbind(-1)
        s.cost, ns, ep = s.decay * s.cost + (TOUCH_COST * fw + ROUTE_COST * rt), 0, s.group.world_size
        for i, c in enumerate(s.counters):
            if sw := plan_swaps_per_forward_class(s.cost[i], ep_size=ep, max_swaps=s.max_swaps, min_gain=s.min_gain):
                c.swap_experts_(sw, s._p2p)
                for p, q in sw: swap_expert_rows_((s.cost[i],), p, q, dim=1)
                ns += len(sw)
        if ns: logger.info("Online EPLB: %d swaps", ns)
        s.num_events += 1
        if s.num_events >= s.max_events:
            s._done, s.active = True, False
            s._stop_hits()
