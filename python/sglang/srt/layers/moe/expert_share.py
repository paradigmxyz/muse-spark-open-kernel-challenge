"""Lend the busiest rank's routed experts to less loaded ranks in large prefills.

With EP and no all-to-all (every rank holds all tokens and the router output,
computes its own experts' rows; an all-reduce sums the partials), a MoE layer
ends when the most loaded rank does. Every rank derives the same per-layer plan
from the router output (expert_share_plan: whole experts of the busiest rank
move into helper slots whose own expert has no rows); the helper pulls the
expert's packed tensors from the owner through CUDA IPC peer mappings and
computes its rows with the same kernel on the same bits; the owner skips them.
Each (token, expert) output is unchanged, only the rank whose partial sum it
joins. No per-forward communication or host reads (CUDA graph safe). Mappings
are exchanged once after loading; unless all ranks can share, none does.
"""

import logging
import math
import socket

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Cost model of a move: packed experts are pulled at ~340 GB/s over NVLink and
# the large-batch expert kernels run at ~670 TFLOP/s (both measured on H200).
_PULL_BYTES_PER_S, _EXPERT_FLOP_PER_S = 340e9, 670e12
_SLOTS = 32  # width of the expert kernels' slot table
_share, _count = None, 0


def _tensors(experts):
    return [experts.w13_weight, experts.w13_weight_scale, experts.w13_weight_scale_2,
            experts.w2_weight, experts.w2_weight_scale, experts.w2_weight_scale_2]  # fmt: skip


def _expert_bytes(t: torch.Tensor) -> int:
    return t[0].numel() * t.element_size() if t.dim() > 1 else t.element_size()


class ExpertShare:
    def __init__(self) -> None:
        self.layers, self.tables, self.enabled = [], [], None

    def setup(self, cpu_group=None, max_tokens=None) -> bool:
        """Map the peers' expert tensors (all ranks of the EP group call it once)."""
        if self.enabled is not None:
            return self.enabled
        from sglang.kernels.ops.communication.all_reduce import IPCManager
        from sglang.srt.distributed.parallel_state import get_moe_ep_group

        group = cpu_group or get_moe_ep_group().cpu_group
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        dev = torch.cuda.current_device()
        ptrs = [t.data_ptr() for e in self.layers for t in _tensors(e)]
        try:  # any failure here must still reach the exchange below, or the other ranks would wait
            self.ipc = IPCManager()
            handles = [(list(h), int(o)) for h, o in self.ipc.batch_get_handles(ptrs)]
        except Exception as e:  # e.g. expandable segments: no cudaIpc handle
            logger.info("Expert sharing off: %s", e)
            handles = None
        info = [None] * self.world
        # all ranks must register the same layers: tables index peers by position
        keys = [e.expert_share_key for e in self.layers]
        dist.all_gather_object(info, (socket.gethostname(), dev, handles, keys), group=group)
        ok = bool(keys) and all(h is not None and host == info[0][0] and k == keys for host, _, h, k in info)
        ok = ok and all(d == dev or torch.cuda.can_device_access_peer(dev, d) for _, d, _, _ in info)
        try:
            peer = [ptrs if r == self.rank else list(self.ipc.batch_open_handles(h)) for r, (_, _, h, _) in enumerate(info)] if ok else None
        except Exception as e:
            logger.info("Expert sharing off: %s", e)
            ok = False
        oks = [None] * self.world
        dist.all_gather_object(oks, ok, group=group)
        self.enabled = all(oks)
        if not self.enabled:
            return False
        for i, experts in enumerate(self.layers):  # [6, E] addresses of each expert's tensors in this process
            size = [_expert_bytes(t) for t in _tensors(experts)]
            self.tables.append(torch.tensor([[peer[g][6 * i + r] + j * size[r] for g in range(self.world) for j in range(_SLOTS)] for r in range(6)], device=dev))
        if max_tokens is None:
            from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

            max_tokens = max(max_prefill_buffer_tokens() or 0, get_schedule().max_prefill_tokens or 0, 1)
        first, moves = self.layers[0], envs.SGLANG_MOE_EXPERT_SHARE_MAX_MOVES.get()
        nbytes = [_expert_bytes(t) for t in _tensors(first)]
        self.buffers = [torch.empty((moves, -(-b // 256) * 256), dtype=torch.uint8, device=dev) for b in nbytes]
        self.pull = (torch.tensor([[b[k].data_ptr() for k in range(moves)] for b in self.buffers], device=dev), torch.tensor(nbytes, device=dev))
        # plan outputs outside the CUDA graph pool, for the largest prefill batch
        self.out = (torch.empty(max_tokens * first.top_k, dtype=torch.int32, device=dev),
                    torch.empty((6, _SLOTS), dtype=torch.int64, device=dev),
                    torch.empty((moves + 1, 4), dtype=torch.int32, device=dev))  # fmt: skip
        self.plan(first, torch.zeros((1, first.top_k), dtype=torch.int32, device=dev))  # JIT now, not in capture
        torch.cuda.synchronize()
        logger.info("Expert sharing on: %d layers, borrow buffer %d MB", len(self.layers), sum(b.numel() for b in self.buffers) >> 20)
        return True

    def plan(self, experts, topk_ids: torch.Tensor):
        """(local_ids, slot_addr) of this rank from the global ``topk_ids``."""
        from sglang.kernels.ops.moe.expert_share_plan import expert_share_plan

        ids = topk_ids.to(torch.int32).contiguous()
        out = (self.out[0][: ids.numel()].view(ids.shape), *self.out[1:]) if ids.numel() <= self.out[0].numel() else None
        local_ids, slot_addr, _ = expert_share_plan(
            ids, self.tables[experts.expert_share_index], self.rank, self.world, self.pull[0].shape[1], 0,
            experts.expert_share_move_cost_rows, out, self.pull,
        )  # fmt: skip
        return local_ids, slot_addr


def configure(experts, world: int, rank: int) -> bool:
    """Whether a layer can share; sets its move cost (rows) and batch threshold (pairs)."""
    per_rank, moves = experts.num_local_experts, envs.SGLANG_MOE_EXPERT_SHARE_MAX_MOVES.get()
    if not (0 < moves <= 8 and 1 < world <= 8 and per_rank == _SLOTS and per_rank * world == experts.global_num_experts
            and experts.local_expert_offset == rank * per_rank):  # fmt: skip
        return False
    pull_s = sum(_expert_bytes(t) for t in _tensors(experts)) / _PULL_BYTES_PER_S
    row_s = 6 * experts.hidden_size * experts.intermediate_size_per_partition / _EXPERT_FLOP_PER_S
    experts.expert_share_move_cost_rows = math.ceil(pull_s / row_s)
    # Plan only if an average expert has a move's cost / top_k rows: below that no expert is large enough to pay.
    experts.expert_share_min_pairs = experts.global_num_experts * experts.expert_share_move_cost_rows // experts.top_k
    return True


def maybe_register(experts) -> None:
    """Called for every expert layer once its weights are final, in the same order on every rank."""
    global _share, _count
    if hasattr(experts, "expert_share_index"):
        return
    _share = _share or ExpertShare()  # on every rank, so that every rank joins setup()
    experts.expert_share_key, _count, experts.expert_share_index = _count, _count + 1, None
    from sglang.srt.distributed.parallel_state import get_moe_ep_group
    from sglang.srt.runtime_context import get_exec

    ex, group = get_exec(), get_moe_ep_group()  # peer pointers would go stale if expert weights move after load
    if (getattr(experts, "nvfp4_hopper_layout", False) and envs.SGLANG_MOE_EXPERT_SHARE.get()
            and not (ex.moe.enable_eplb or ex.moe.elastic_ep_backend or ex.features.enable_memory_saver)
            and configure(experts, group.world_size, group.rank_in_group)):  # fmt: skip
        _share.layers.append(experts)
        experts.expert_share_index = len(_share.layers) - 1


def setup_after_loading() -> None:
    """On every rank, after loading and before CUDA graph capture."""
    if _share is not None:
        _share.setup()


def share_applies(experts, num_tokens: int) -> bool:
    return (_share is not None and _share.enabled and getattr(experts, "expert_share_index", None) is not None
            and num_tokens * experts.top_k >= experts.expert_share_min_pairs)  # fmt: skip


def share_plan(experts, topk_ids: torch.Tensor):
    return _share.plan(experts, topk_ids)
