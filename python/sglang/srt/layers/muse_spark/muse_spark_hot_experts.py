"""Cross-rank helpers for the Muse Spark EP8 MoE, all on CUDA IPC mappings over NVLink (graph-safe, on device).

Hot-expert copies (SGLANG_MUSE_MOE_HOT_COPIES=K): every SP prefill L256 call plans, on every rank alike, a copy of the
busiest rank's hottest expert on the least loaded rank (real routes: busiest rank 1.64x the mean), pulls its weights
from the owner and runs it as local id 32+; the layer's last copy is kept (SGLANG_MUSE_MOE_HOT_COPY_CACHE).
Fused collectives (SGLANG_MUSE_SP_MOE_FUSED_COMM): the L256 gather reads routed rows from their owners' input buffers
and the combine pushes partials to the owners, who sum their 8 slots in rank order (no all-gather / reduce-scatter).
In-kernel decode id map (SGLANG_MUSE_MOE_DECODE_REPLICAS=0; -1 = off): the small-M kernel maps global expert ids itself.
"""

from __future__ import annotations

import os

import ctypes
import logging
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

PER_RANK = 32
EXPERTS = 256


class HotExpertCopies:
    def __init__(self, slots: int, rank: int, world: int, device: torch.device):
        self.k, self.rank, self.world, self.device = slots, rank, world, device
        self.layers: dict[int, object] = {}  # layer_idx -> MuseSpark1xFp4Experts
        self.order: list[int] = []
        self.ready = False
        self.failed = False
        self._keep: list = []  # peer IPC mappings (kept alive)
        self.state: dict[int, dict] = {}
        self.fc: Optional[dict] = None
        self.dr_k = min(int(envs.SGLANG_MUSE_MOE_DECODE_REPLICAS.get()), 0)  # 0: in-kernel id map, -1: off
        self.dr0: dict[int, dict] = {}

    def register(self, layer_idx: int, experts) -> None:
        self.layers[layer_idx] = experts
        self.order = sorted(self.layers)
        if self.dr_k >= 0:
            experts._dr_mgr = self
            experts._dr_layer = layer_idx

    @torch.no_grad()
    def _build_dr0(self) -> bool:
        """Empty replica tensors for every layer, once, eager, after the weights exist (decode graphs bake them)."""
        if self.dr0 or self.dr_k < 0:
            return bool(self.dr0)
        if torch.cuda.is_current_stream_capturing():
            return False
        e = lambda t: torch.zeros((0, *t.shape[1:]), dtype=t.dtype, device=self.device)
        for i in self.order:
            ex = self.layers[i]
            self.dr0[i] = dict(
                w13=e(ex.w13_weight), s13=e(ex.w13_weight_scale), w2=e(ex.w2_weight),
                s2=e(ex.w2_weight_scale), gs=torch.zeros(0, dtype=torch.float32, device=self.device),
                table=torch.zeros(0, dtype=torch.int32, device=self.device),
            )
        return True

    def decode_replicas(self, layer_idx: int, topk_ids: torch.Tensor) -> Optional[dict]:
        """Kernel arguments for a small-M MoE call with the in-kernel id map (global ids + this rank)."""
        if layer_idx not in self.layers or not self._build_dr0():
            return None
        return dict(self.dr0[layer_idx], gids=topk_ids.to(torch.int32).contiguous(), rank=self.rank)

    @torch.no_grad()
    def setup(self, group) -> None:
        """Collective, eager, once (first non-capturing SP forward, before the prefill graphs are captured): map every
        rank's expert weights (CUDA IPC), gather every expert's global scales, allocate the shared slot buffers."""
        from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t

        if self.ready or self.failed:
            return
        try:
            names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

            def export(t):
                st = t.untyped_storage()._share_cuda_()
                hb = bytes(st[1])
                if len(hb) == 66:
                    if hb[1:2] != b"c":
                        raise RuntimeError("expert weights are not in a cudaMalloc segment (expandable segments?)")
                    hb = hb[2:]
                return hb, int(st[3]) + t.storage_offset() * t.element_size()

            mine = [[export(getattr(self.layers[i], n)) for n in names] for i in self.order]
            fc_buf = None
            if envs.SGLANG_MUSE_SP_MOE_FUSED_COMM.get():
                rows = 16384 // self.world
                xb, sb, fb = rows * 4096 * 2, self.world * rows * 4096 * 2, self.world * rows * 4
                fc_buf = torch.zeros(xb + sb + fb + 4096, dtype=torch.uint8, device=self.device)
                fc_layout = (rows, xb, sb, fb)
                mine.append([export(fc_buf)])
            allh = [None] * self.world
            torch.distributed.all_gather_object(allh, mine, group=group.cpu_group)
            lib = CudaRTLibrary()
            torch.cuda.set_device(self.device)
            opened: dict = {}

            def peer(r, li, t, mine_t):
                if r == self.rank:
                    return mine_t.data_ptr()
                hb, off = allh[r][li][t]
                if (r, hb) not in opened:
                    h = cudaIpcMemHandle_t()
                    ctypes.memmove(ctypes.addressof(h), hb, len(hb))
                    opened[(r, hb)] = lib.cudaIpcOpenMemHandle(h).value
                return opened[(r, hb)] + off

            peers = {i: torch.zeros((4, 8), dtype=torch.int64) for i in self.order}
            for r in range(self.world):
                for li, i in enumerate(self.order):
                    for t, n in enumerate(names):
                        peers[i][t, r] = peer(r, li, t, getattr(self.layers[i], n))
            if fc_buf is not None:
                rows, xb, sb, fb = fc_layout
                base = [peer(r, -1, 0, fc_buf) for r in range(self.world)]
                me, w = self.rank, self.world
                ptrs = torch.zeros((4, 8), dtype=torch.int64)
                for r in range(w):
                    ptrs[0, r] = base[r]                                   # rank r's input shard
                    ptrs[1, r] = base[r] + xb + me * rows * 4096 * 2       # my slot in rank r
                    ptrs[2, r] = base[r] + xb + sb + me * rows * 4         # my flags in rank r
                    ptrs[3, r] = base[r] + xb + sb + fb + me * 4           # my epoch word in rank r
                self.fc = dict(
                    rows=rows, ptrs=ptrs, buf=fc_buf,
                    x=fc_buf[:xb].view(torch.bfloat16).view(rows, 4096),
                    slots=fc_buf[xb:xb + sb].view(torch.bfloat16).view(w, rows, 4096),
                    flags=fc_buf[xb + sb:xb + sb + fb].view(torch.int32).view(w, rows),
                    epochs=fc_buf[xb + sb + fb:xb + sb + fb + 4 * w].view(torch.int32),
                    state=torch.zeros(4, dtype=torch.int32, device=self.device),
                    own=(4 | me << 8) if envs.SGLANG_MUSE_SP_MOE_OWNER_COMBINE.get() else 0,
                )
            self._keep.append(opened)
            gs = torch.stack([torch.stack((self.layers[i]._sm90_gs13_gate, self.layers[i]._sm90_gs13_up, self.layers[i]._sm90_gs2)) for i in self.order])
            full = gs.new_empty((self.world, *gs.shape))
            torch.distributed.all_gather_into_tensor(full, gs.contiguous(), group=group.device_group)
            ex0 = self.layers[self.order[0]]
            k, dev = self.k, self.device
            copy = dict(
                w13_weight=torch.zeros((k, *ex0.w13_weight.shape[1:]), dtype=ex0.w13_weight.dtype, device=dev),
                w13_weight_scale=torch.zeros((k, *ex0.w13_weight_scale.shape[1:]), dtype=ex0.w13_weight_scale.dtype, device=dev),
                w2_weight=torch.zeros((k, *ex0.w2_weight.shape[1:]), dtype=ex0.w2_weight.dtype, device=dev),
                w2_weight_scale=torch.zeros((k, *ex0.w2_weight_scale.shape[1:]), dtype=ex0.w2_weight_scale.dtype, device=dev),
            )
            cache = bool(envs.SGLANG_MUSE_MOE_HOT_COPY_CACHE.get()) and (torch.cuda.get_device_properties(self.device).total_memory
                     >= 100 << 30 or os.environ.get("SGLANG_MUSE_MOE_HOT_COPY_CACHE") == "1")
            shared = dict(
                k=k,
                copy=copy,
                cached=torch.empty(0, dtype=torch.int32, device=dev),
                counts=torch.zeros(EXPERTS, dtype=torch.int32, device=dev),
                frac=torch.zeros(EXPERTS, dtype=torch.int32, device=dev),
                slot=torch.full((EXPERTS,), -1, dtype=torch.int32, device=dev),
                fetch=torch.full((k,), -1, dtype=torch.int32, device=dev),
                gsc=torch.zeros(3 * k, dtype=torch.float32, device=dev),
            )
            for li, i in enumerate(self.order):
                gs_all = full[:, li].permute(1, 0, 2).reshape(3, EXPERTS).contiguous()
                self.state[i] = dict(shared, gs_all=gs_all, peers=peers[i])
                if cache:  # own slots + cached expert ids per layer, so a repeated expert needs no pull
                    lc = {n: torch.zeros_like(t) for n, t in copy.items()}
                    self.state[i].update(copy=lc, cached=torch.full((k,), -1, dtype=torch.int32, device=dev))
            g = shared["gsc"]
            self.copy_w = dict(copy, gs13_gate=g[0:k], gs13_up=g[k:2 * k], gs2=g[2 * k:3 * k])
            self._build_dr0()
            self.ready = True
            if self.rank == 0:
                logger.info("Hot-expert copies: %d slot(s) per rank (%.1f MB), %d MoE layers mapped over CUDA IPC, owner combine %s",
                            k, sum(v.numel() * v.element_size() for v in copy.values()) / 1e6, len(self.order),
                            bool(self.fc and self.fc["own"]))
        except Exception as exc:  # stay on the plain path rather than break serving
            self.failed = True
            logger.warning("Hot-expert copies disabled: %s", exc)

    def local_ids(self, layer_idx: int, ids: torch.Tensor) -> torch.Tensor:
        """Plan + pull this call's copies, return this rank's local ids (own 0..31, copies 32..32+K-1, else -1)."""
        from sglang.kernels.ops.moe.muse_moe_w4a16_sm90 import muse_moe_hot_prepare

        return muse_moe_hot_prepare(ids, self.rank, self.state[layer_idx])

    def copy_weights(self, layer_idx: int) -> dict:
        st = self.state.get(layer_idx)
        if st is not None and st["cached"].numel():
            return dict(self.copy_w, **st["copy"])
        return self.copy_w

    def fused_comm(self, shard: torch.Tensor) -> Optional[dict]:
        """Copy this rank's input shard to its IPC buffer and return the fused-collectives args, or None."""
        fc = self.fc
        if fc is None or shard.shape[0] > fc["rows"] or shard.dtype != torch.bfloat16:
            return None
        rows = shard.shape[0]
        fc["x"][:rows].copy_(shard)
        return dict(fc, rows=rows)


_hot: Optional[HotExpertCopies] = None
_hot_checked = False


def get_hot_experts() -> Optional[HotExpertCopies]:
    """The process-wide manager, or None when SGLANG_MUSE_MOE_HOT_COPIES is 0 / not EP8 on SM90."""
    global _hot, _hot_checked
    if _hot_checked:
        return _hot
    _hot_checked = True
    k = envs.SGLANG_MUSE_MOE_HOT_COPIES.get()
    if k <= 0 or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return None
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    if p.tp_size != 8 or p.moe_ep_size != 8:
        return None
    _hot = HotExpertCopies(min(k, 32), p.tp_group.rank_in_group, p.tp_size, torch.device("cuda", torch.cuda.current_device()))
    return _hot
