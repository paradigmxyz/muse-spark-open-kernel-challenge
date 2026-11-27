from __future__ import annotations

import atexit
import logging
from typing import Optional

import torch

from sglang.kernels.ops.communication.all_reduce import IPCManager
from sglang.kernels.ops.communication.muse_spark_ep_live_pull import (
    DESC_WIDTH,
    MAX_TENSORS,
    ep_live_pull,
)
from sglang.kernels.ops.moe.moe_align_map import (
    moe_align_map,
    moe_align_map_build,
    moe_align_map_supported,
)
from sglang.kernels.ops.moe.muse_spark_ep_live import ep_live_choose, ep_live_tick

logger = logging.getLogger(__name__)

MAX_GIVE = 3
VERIFY_GIVE = 2
VERIFY_EVERY = 256
VERIFY_FIRST = 32


LIVE_REPLICA_MIN_ROWS = {((9, 0), 8): 295.0 / (0.15 * 0.325)}


def live_replica_rule(capability, ep_size: int) -> Optional[float]:
    return LIVE_REPLICA_MIN_ROWS.get((tuple(capability), ep_size))


def live_replica_experts(num_experts: int, ep_size: int, ep_rank: int) -> torch.Tensor:
    local = num_experts // ep_size
    return torch.arange(ep_rank * local, ep_rank * local + local + 1) % num_experts


PULL_CTAS = 16
STEP_S = 60


def _entry_s() -> int:
    from sglang.srt.model_executor.model_runner_components.load_model_utils import (
        UNBALANCED_MODEL_LOADING_TIMEOUT_S,
    )

    return UNBALANCED_MODEL_LOADING_TIMEOUT_S


def _group(ranks):
    from datetime import timedelta

    import torch.distributed as dist

    g = dist.new_group(
        ranks, timedelta(seconds=_entry_s()), "gloo", use_local_synchronization=True
    )
    dist.set_timeout(timedelta(seconds=STEP_S), g)
    return g


def _rank(group) -> int:
    import torch.distributed as dist

    return dist.get_rank(group)


def _gather(obj, group) -> list:
    import torch.distributed as dist

    out = [[None] for _ in range(dist.get_world_size(group))]
    out[dist.get_rank(group)][0] = obj
    for i, o in enumerate(out):
        src = dist.get_global_rank(group, i)
        dist.broadcast_object_list(o, src=src, group=group, device="cpu")
    return [o[0] for o in out]


def _self_test(d: DynamicReplicas, bases, weights) -> bool:
    h, n = d.spare_expert // d.local, [w[0].numel() * w.element_size() for w in weights]
    out = torch.empty(sum(n), dtype=torch.uint8, device=weights[0].device)
    ptrs = torch.zeros(len(n), d.world, dtype=torch.int64)
    ptrs[:, h] = torch.tensor([b[h] for b in bases])
    ptrs[:, d.rank] = out.data_ptr() + torch.tensor([0, *n[:-1]]).cumsum(0)
    slot = d.spare_expert - h * d.local
    desc = [[k, h, slot * m // 2, 0, m // 2] for k, m in enumerate(n)]
    desc = torch.tensor(desc, device=out.device)
    ep_live_pull(ptrs.to(out.device), desc, d.rank, PULL_CTAS)
    got = [w[d.local].reshape(-1).view(torch.uint8) for w in weights]
    return torch.equal(out, torch.cat(got))


class DynamicReplicas:
    def __init__(self, num_experts, world, rank, local, spare_expert):
        self.num_experts, self.world, self.rank = num_experts, world, rank
        self.local, self.spare_expert = local, spare_expert
        self.ptrs = self.words = self.table = None
        self.desc = self.resident = self.counts = None
        self.hist = self.replica = self.next = self.step = None

    def _attach(self, bases, weights) -> None:
        device = weights[0].device
        words = [w[0].numel() * w.element_size() // 2 for w in weights]
        self.ptrs = torch.tensor(bases, dtype=torch.int64, device=device)
        self.words = torch.tensor(words, dtype=torch.int64, device=device)
        rows = self.num_experts + 1 + self.world
        self.table = torch.empty(rows, self.world, dtype=torch.int32, device=device)
        self.desc = torch.zeros(
            len(weights), DESC_WIDTH, dtype=torch.int64, device=device
        )
        self.resident = torch.tensor([self.spare_expert], device=device).int()
        self.counts = torch.zeros(self.num_experts, dtype=torch.int32, device=device)

    def choose(self, topk_ids: torch.Tensor) -> torch.Tensor:
        return ep_live_choose(
            topk_ids, self.counts, self.table, self.desc, self.words, self.resident,
            self.rank, self.local, MAX_GIVE,
        )  # fmt: skip

    def pull(self) -> None:
        ep_live_pull(self.ptrs, self.desc, self.rank, PULL_CTAS)

    def align(self, topk_ids, block_size, num_experts, **kw):
        from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

        n, slots = topk_ids.numel(), self.local + 1
        if not moe_align_map_supported(n, slots + 1):
            return moe_align_block_size(topk_ids, block_size, num_experts, **kw)
        padded = -(-min(n * block_size, n + (slots + 1) * (block_size - 1)) // 4) * 4
        out = [topk_ids.new_empty(m) for m in (padded, -(-padded // block_size), 1)]
        moe_align_map(
            topk_ids, kw["expert_map"], kw["mapped_topk_ids"], slots, block_size,
            *out, replica=self.replica, hist=self.hist,
        )  # fmt: skip
        return out


class VerifyReplicas:
    def __init__(self, layers: list[DynamicReplicas], stream):
        self.first, self.stream, n = layers[0], stream, len(layers)
        d = self.first
        self.ptrs = torch.stack([x.ptrs for x in layers])
        self.desc = torch.stack([x.desc for x in layers])
        self.resident = torch.stack([x.resident for x in layers])
        self.hist = d.counts.new_zeros(n, d.num_experts)
        self.replica = d.counts.new_full((n, d.world), -1)
        self.next = d.counts.new_full((n, d.world), -1)
        self.step = d.counts.new_zeros(n)
        for i, x in enumerate(layers):
            x.ptrs, x.desc, x.resident = self.ptrs[i], self.desc[i], self.resident[i]
            x.hist, x.replica, x.next = self.hist[i], self.replica[i], self.next[i]
            x.step = self.step[i : i + 1]
        moe_align_map_build()
        logger.info("Using live EP replicas at verify (NVFP4 Marlin)")

    def start(self) -> None:
        d = self.first
        ep_live_tick(
            self.step, self.hist, self.replica, self.next, self.desc, d.words,
            self.resident, d.rank, d.local, VERIFY_GIVE, VERIFY_EVERY,
        )  # fmt: skip
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            ep_live_pull(self.ptrs, self.desc, d.rank, PULL_CTAS)

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)


class LiveReplicaPeers:
    def __init__(self, ranks):
        self.ranks, self.ipc, self.group, self.stream = ranks, None, None, None
        self.verify: Optional[VerifyReplicas] = None
        self.own: list[int] = []
        self.outcome = "off (not prepared)"

    def prepare(self, layers, weights, ok: bool = True) -> bool:
        err, mine, voted = None if ok and layers else "not prepared here", None, False
        if err is None:
            try:
                mine = self._export(weights)
            except Exception as e:
                err = e
        try:
            self.group = _group(self.ranks)
            atexit.register(self.close)
            metas = _gather(mine, self.group)
            if err is None:
                try:
                    bases = self._open(layers, weights, metas)
                    if not all(map(_self_test, layers, bases, weights)):
                        err = "the self-test pulled other bytes"
                except Exception as e:
                    err = e
            voted = self._vote(err)
        except Exception as e:
            err = err or e
        if not voted:
            self._close_blocks()
            self.outcome = f"off (a rank voted no; here: {err})"
            logger.warning("Live EP replicas %s", self.outcome)
            return False
        self.outcome = f"on, {len(layers)} layers"
        for d, b, ws in zip(layers, bases, weights):
            d._attach(b, ws)
        return True

    def _export(self, weights) -> list:
        if len(weights[0]) > MAX_TENSORS:
            raise ValueError(f"the pull handles up to {MAX_TENSORS} tensors")
        if any(w[0].numel() * w.element_size() % 2 for ws in weights for w in ws):
            raise ValueError("the pull copies 2-byte words: an expert's bytes are odd")
        self.own, self.ipc = [w.data_ptr() for ws in weights for w in ws], IPCManager()
        return [(list(h), int(o)) for h, o in self.ipc.batch_get_handles(self.own)]

    def _open(self, layers, weights, metas) -> list:
        if not all(m and len(m) == len(self.own) for m in metas):
            raise RuntimeError("a peer exported no or other weights")
        me, n = _rank(self.group), len(weights[0])
        addr = [
            self.own if r == me else list(self.ipc.batch_open_handles(m))
            for r, m in enumerate(metas)
        ]
        return [
            [[a[i * n + k] for a in addr] for k in range(n)] for i in range(len(layers))
        ]

    def _vote(self, err) -> bool:
        ok = torch.tensor([int(err is None)], dtype=torch.int32)
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=self.group
        )
        return bool(ok.item())

    def _close_blocks(self) -> None:
        ipc, self.ipc = self.ipc, None
        if ipc is not None:
            try:
                ipc.destroy()
            except RuntimeError:
                pass

    def close(self) -> None:
        import torch.distributed as dist

        self._close_blocks()
        group, self.group = self.group, None
        if group is not None and dist.is_initialized():
            dist.destroy_process_group(group)
