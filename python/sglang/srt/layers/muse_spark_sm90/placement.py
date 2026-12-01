"""Online expert placement across the TP ranks (EP8), calibrated on the traffic being served."""

import logging

import numpy as np
import torch

from sglang.srt.distributed.parallel_state import get_tp_group

logger = logging.getLogger(__name__)

NE, G, LOCAL, TILE = 256, 8, 32, 256
A_US, B_US = 0.126, 9.4
WINDOW, REFIT, SWAPS, MIN_GAIN = 32, 2, 4, 0.005
ACTIVE = None


class Sm90Placement:
    def __init__(self, blocks, min_tokens: int):
        """min_tokens: the smallest extend that runs the prefill experts (smaller ones are not counted)."""
        self.blocks = blocks
        self.min_tokens = min_tokens
        self.L = len(blocks)
        dev = blocks[0].router_bias.device
        self.hist = torch.zeros((self.L, NE), dtype=torch.int32, device=dev)
        ones = torch.ones(8 * 65536, dtype=torch.int32, device=dev)
        tp = get_tp_group()
        self.tp, self.rank = tp, tp.rank_in_group
        for i, b in enumerate(blocks):
            if int(b.start.item()) != self.rank * LOCAL:
                raise ValueError(
                    "Expert placement: EP rank != TP rank (peers are addressed by TP rank)"
                )
            b.hist, b.hist_ones = self.hist[i], ones
            b.hist_counts_all = self.rank == 0
        self.log_of_phys = np.tile(np.arange(NE), (self.L, 1))
        self.extends = 0
        self.staging = None
        if self.rank == 0:
            self.ring = torch.zeros(
                (WINDOW, self.L, NE), dtype=torch.float32, device=dev
            )
            self.filled = 0
            self.lop_dev = torch.as_tensor(self.log_of_phys, device=dev)
            self.pending = None
        self.plan = torch.zeros(1 + self.L * SWAPS * 3, dtype=torch.int32)
        self.stats = []

    def after_extend(self, tokens: int):
        if tokens < self.min_tokens:
            return
        self.extends += 1
        torch.distributed.all_reduce(self.hist, group=self.tp.device_group)
        if self.rank == 0:
            k = self.filled % WINDOW
            self.ring[k].zero_()
            self.ring[k].scatter_add_(1, self.lop_dev, self.hist.float())
            self.filled += 1
        self.hist.zero_()
        if self.extends % REFIT:
            return
        self.plan[0] = 0
        if self.rank == 0:
            if self.pending is not None and self.pending[0].query():
                self._encode(self.pending[1].numpy())
                self.pending = None
        torch.distributed.broadcast(
            self.plan, src=self.tp.ranks[0], group=self.tp.cpu_group
        )
        if int(self.plan[0]):
            self._apply(self.plan[1 : 1 + 3 * int(self.plan[0])].view(-1, 3).numpy())
        if self.rank == 0 and self.pending is None:
            swaps = _refit(
                self.ring[: min(self.filled, WINDOW)],
                torch.as_tensor(self.log_of_phys, device=self.ring.device),
            )
            host = torch.empty(swaps.shape, dtype=swaps.dtype, pin_memory=True)
            host.copy_(swaps, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self.pending = (ev, host)

    def _encode(self, swaps):
        n = 0
        for layer in range(self.L):
            phys = np.empty(NE, dtype=np.int64)
            phys[self.log_of_phys[layer]] = np.arange(NE)
            for a, b in swaps[layer]:
                if a < 0:
                    break
                self.plan[1 + 3 * n : 4 + 3 * n] = torch.tensor(
                    [layer, phys[a], phys[b]], dtype=torch.int32
                )
                n += 1
        self.plan[0] = n

    @torch.no_grad()
    def _apply(self, plan):
        nccl = self.tp.pynccl_comm
        for layer in np.unique(plan[:, 0]):
            blk = self.blocks[layer]
            rows = plan[plan[:, 0] == layer][:, 1:]
            mine = [
                (int(pa), int(pb))
                for pa, pb in rows
                if pa // LOCAL == self.rank or pb // LOCAL == self.rank
            ]
            if mine:
                tensors = (blk.w13, blk.w2, blk.gs13, blk.gs2)
                if self.staging is None:
                    self.staging = [
                        torch.empty(
                            (SWAPS, *t.shape[1:]), dtype=t.dtype, device=t.device
                        )
                        for t in tensors
                    ]
                with nccl.change_state(enable=True):
                    nccl.group_start()
                    for k, (pa, pb) in enumerate(mine):
                        here, there = (pa, pb) if pa // LOCAL == self.rank else (pb, pa)
                        for t, s in zip(tensors, self.staging):
                            nccl.send(t[here % LOCAL], there // LOCAL)
                            nccl.recv(s[k], there // LOCAL)
                    nccl.group_end()
                for k, (pa, pb) in enumerate(mine):
                    here = pa if pa // LOCAL == self.rank else pb
                    for t, s in zip(tensors, self.staging):
                        t[here % LOCAL].copy_(s[k])
            a = torch.as_tensor(
                rows[:, 0], dtype=torch.long, device=blk.router_bias.device
            )
            b = torch.as_tensor(
                rows[:, 1], dtype=torch.long, device=blk.router_bias.device
            )
            ab, ba = torch.cat([a, b]), torch.cat([b, a])
            pr = blk.pooler_router
            for off in (pr.shape[0] - 2 * NE, pr.shape[0] - NE):
                pr[off + ab] = pr[off + ba].clone()
            blk.router_lo_tf32[ab] = blk.router_lo_tf32[ba].clone()
            blk.router_bias[ab] = blk.router_bias[ba].clone()
            if blk.shard_router is not None:
                for off in range(
                    blk.shard_router.shape[0] - 3 * NE, blk.shard_router.shape[0], NE
                ):
                    blk.shard_router[off + ab] = blk.shard_router[off + ba].clone()
            gate = blk.gate
            w = gate.weight.data
            if w.numel():
                w[ab] = w[ba].clone()
                hi = getattr(gate, "_split2_hi", None)
                if hi is not None:
                    hi[:, ab] = hi[:, ba].clone()
                    gate._split2_lo[:, ab] = gate._split2_lo[:, ba].clone()
            bias = gate.e_score_correction_bias.data
            if bias.data_ptr() != blk.router_bias.data_ptr():
                bias[ab] = bias[ba].clone()
            lop = self.log_of_phys[layer]
            lop[rows[:, 0]], lop[rows[:, 1]] = (
                lop[rows[:, 1]].copy(),
                lop[rows[:, 0]].copy(),
            )
        if self.rank == 0:
            self.lop_dev.copy_(torch.as_tensor(self.log_of_phys))
            self.stats.append(len(plan))
            if len(self.stats) <= 3 or len(self.stats) % 50 == 0:
                logger.info(
                    f"Expert placement: refit {len(self.stats)} applied, {len(plan)} swaps "
                    f"(mean {np.mean(self.stats):.1f} per refit)"
                )


@torch.no_grad()
def _refit(counts, log_of_phys, chunk=8):
    W, L, _ = counts.shape
    t = (A_US * counts + B_US * torch.ceil(counts / TILE)).permute(1, 0, 2)
    members = log_of_phys.view(L, G, LOCAL).clone()
    pairs = [(a, b) for a in range(G) for b in range(a + 1, G)]
    pa = torch.tensor([p[0] for p in pairs], device=counts.device)
    pb = torch.tensor([p[1] for p in pairs], device=counts.device)
    swaps = torch.full((L, SWAPS, 2), -1, dtype=torch.long, device=counts.device)
    for c0 in range(0, L, chunk):
        tl, mem = t[c0 : c0 + chunk], members[c0 : c0 + chunk]
        n = tl.shape[0]
        used = torch.zeros((n, NE), dtype=torch.bool, device=counts.device)
        ar = torch.arange(n, device=counts.device)
        for s in range(SWAPS):
            tm = torch.gather(tl, 2, mem.reshape(n, 1, NE).expand(n, W, NE)).view(
                n, W, G, LOCAL
            )
            B = tm.sum(-1)
            obj = B.max(-1).values.sum(-1)
            v, i = B.topk(3, dim=-1)
            keep = [(i[..., k, None] != pa) & (i[..., k, None] != pb) for k in range(3)]
            rest = torch.where(
                keep[0],
                v[..., 0, None],
                torch.where(keep[1], v[..., 1, None], v[..., 2, None]),
            )
            d = tm[:, :, pb, None, :] - tm[:, :, pa, :, None]
            new = torch.maximum(
                torch.maximum(B[:, :, pa, None, None] + d, B[:, :, pb, None, None] - d),
                rest[..., None, None],
            ).sum(1)
            ua = torch.gather(used, 1, mem[:, pa].reshape(n, -1)).view(
                n, len(pairs), LOCAL
            )
            ub = torch.gather(used, 1, mem[:, pb].reshape(n, -1)).view(
                n, len(pairs), LOCAL
            )
            new = new.masked_fill(ua[..., :, None] | ub[..., None, :], float("inf"))
            best, idx = new.view(n, -1).min(-1)
            ok = best < obj * (1 - MIN_GAIN)
            p, ii, jj = idx // (LOCAL * LOCAL), (idx // LOCAL) % LOCAL, idx % LOCAL
            a, b = pa[p], pb[p]
            ea, eb = mem[ar, a, ii], mem[ar, b, jj]
            swaps[c0 : c0 + n, s, 0] = torch.where(ok, ea, -1)
            swaps[c0 : c0 + n, s, 1] = torch.where(ok, eb, -1)
            mem[ar, a, ii] = torch.where(ok, eb, ea)
            mem[ar, b, jj] = torch.where(ok, ea, eb)
            used[ar, ea] |= ok
            used[ar, eb] |= ok
    order = torch.argsort((swaps[..., 0] < 0).to(torch.int8), dim=1, stable=True)
    return torch.gather(swaps, 1, order[..., None].expand(-1, -1, 2))
