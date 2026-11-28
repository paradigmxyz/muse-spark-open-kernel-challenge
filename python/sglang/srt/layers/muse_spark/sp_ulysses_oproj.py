# SPDX-License-Identifier: Apache-2.0
"""Owner-side o_proj for sequence-parallel prefill, summed once in FP32."""

import logging
import socket
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.layers.muse_spark.sp_chunked_gather import (
    all_ranks_agree,
    fp32_split_reduction,
)

logger = logging.getLogger(__name__)


def choose_layers(
    layer_types: Sequence[str], eligible: Sequence[int], count: int
) -> List[int]:
    """The ``count`` layers that get a full o_proj copy: full-attention layers first."""
    full = [i for i in eligible if layer_types[i] != "sliding_attention"]
    sliding = [i for i in eligible if layer_types[i] == "sliding_attention"]
    picked = full[: max(0, count)]
    if (n := min(count - len(picked), len(sliding))) > 0:
        picked += [sliding[(2 * j + 1) * len(sliding) // (2 * n)] for j in range(n)]
    return sorted(picked)


def graph_all_to_all(group) -> Optional[Callable[[torch.Tensor, torch.Tensor], None]]:
    """The group's all-to-all on the graph-captured communicator, eager too (one set of NCCL p2p buffers)."""
    comm = getattr(group, "pynccl_comm", None)
    if comm is None or not getattr(comm, "available", False):
        return None

    def all_to_all(output: torch.Tensor, input: torch.Tensor) -> None:
        if (
            not comm.disabled
        ):  # inside a capture: the stock dispatch already records pynccl
            group.all_to_all_single(output, input)
            return
        with comm.change_state(enable=True):
            comm.all_to_all_single(output, input)

    return all_to_all


class SPUlyssesOProj:
    """Full o_proj weights for the chosen layers, and the owner-side o_proj."""

    def __init__(
        self,
        rank: int,
        world: int,
        weights: Dict[int, torch.Tensor],
        all_to_all: Callable[[torch.Tensor, torch.Tensor], None],
    ):
        self.rank, self.world, self.weights = rank, world, weights
        self.all_to_all = all_to_all
        self.k = next(iter(weights.values())).shape[1] // world

    GATHER_ROWS = 1024  # weight rows per all-gather at load: bounds the staging buffer

    def covers(self, layer: int) -> bool:
        return layer in self.weights

    def release(self, n: int, layer_types: Sequence[str]) -> None:
        """Free ``n`` layers' weights; recapture the graphs after."""
        keep = choose_layers(layer_types, sorted(self.weights), len(self.weights) - n)
        for layer in set(self.weights).difference(keep):
            del self.weights[layer]

    def gather_weights(
        self,
        linears: Dict[int, torch.nn.Module],
        group,
        stage: Optional[torch.Tensor] = None,
    ) -> None:
        """Fill the full weights from every member's shards, in place: a captured
        graph keeps reading the same tensors after the weights are reloaded."""
        world, k = self.world, self.k
        if not self.weights:  # every layer was released for KV
            return
        hidden = next(iter(self.weights.values())).shape[0]
        step = min(self.GATHER_ROWS, hidden)
        if stage is None:
            stage = next(iter(self.weights.values())).new_empty((world * step, k))
        for layer, full in self.weights.items():
            shard = linears[layer].weight.data
            for lo in range(0, hidden, step):
                rows = min(step, hidden - lo)
                # stage is [member, rows, k]; the weight wants [rows, member, k].
                group.all_gather_into_tensor(
                    stage[: world * rows], shard[lo : lo + rows]
                )
                full[lo : lo + rows].view(rows, world, k).copy_(
                    stage[: world * rows].view(world, rows, k).transpose(0, 1)
                )

    def o_proj(self, layer: int, attn: torch.Tensor) -> torch.Tensor:
        world, k, weight = self.world, self.k, self.weights[layer]
        rows = -(-attn.shape[0] // world)
        if pad := rows * world - attn.shape[0]:
            attn = F.pad(attn, (0, 0, 0, pad))
        attn = attn.contiguous()

        def gemm(x: torch.Tensor) -> torch.Tensor:
            with fp32_split_reduction():
                return F.linear(x, weight)

        recv = attn.new_empty((world, rows, k))
        # pynccl splits numel evenly but narrows dim 0: pass flat views.
        self.all_to_all(recv.view(-1), attn.view(-1))
        return gemm(recv.transpose(0, 1).reshape(rows, world * k))

    def _probe(self, rows: int = 4) -> None:
        """Raise unless the all-to-all delivers member p's block at position p."""
        world, k = self.world, self.k
        dev = next(iter(self.weights.values())).device
        # Member s sends s * world + owner to each owner: exact in BF16 up to 16 ranks.
        owner = torch.arange(world, device=dev, dtype=torch.bfloat16).repeat_interleave(
            rows
        )[:, None]
        send = (self.rank * world + owner).expand(world * rows, k).contiguous()
        recv = send.new_full((world, rows, k), -1.0)
        self.all_to_all(recv.view(-1), send.view(-1))
        want = (
            torch.arange(world, device=dev, dtype=torch.bfloat16)[:, None, None] * world
            + self.rank
        )
        if world > 16 or not torch.equal(recv, want.expand_as(recv)):
            raise RuntimeError("all-to-all blocks landed wrongly")

    @classmethod
    def create(
        cls,
        linears: Dict[int, torch.nn.Module],
        layer_types: Sequence[str],
        group,
        budget_mib: int,
    ) -> Optional["SPUlyssesOProj"]:
        """Gather a full o_proj weight for as many of ``linears`` as ``budget_mib``
        pays for. Returns None on every rank if any rank cannot run it."""
        rank, world, cpu_group = group.rank_in_group, group.world_size, group.cpu_group
        dev = torch.cuda.current_device()
        shards = [m.weight for m in linears.values()]
        hidden, k = shards[0].shape
        per_layer = hidden * k * world * shards[0].element_size()
        layers = choose_layers(
            layer_types, list(linears), (budget_mib << 20) // per_layer
        )
        members: list = [None] * world
        dist.all_gather_object(
            members,
            (socket.gethostname(), dev, tuple(shards[0].shape)),
            group=cpu_group,
        )
        reason = ""
        if not layers:
            reason = f"budget of {budget_mib} MiB is under one weight ({per_layer >> 20} MiB)"
        elif len({shape for _, _, shape in members}) != 1:
            reason = "o_proj shards differ in shape"
        elif any(
            w.shape != shards[0].shape or w.dtype != torch.bfloat16 for w in shards
        ):
            reason = "o_proj weights are not all the same BF16 shape"
        if not all_ranks_agree(cpu_group, reason, "SP owner-side o_proj"):
            return None
        # Allocate before any device collective, so an out-of-memory rank opts out while its peers can follow.
        weights, stage, reason = {}, None, ""
        try:
            for layer in layers:
                weights[layer] = torch.empty(
                    (hidden, world * k), dtype=torch.bfloat16, device=dev
                )
            stage = torch.empty(
                (world * min(cls.GATHER_ROWS, hidden), k),
                dtype=torch.bfloat16,
                device=dev,
            )
        except Exception as e:  # noqa: BLE001 - any failure disables it
            reason = f"allocation failed ({e})"
        if not all_ranks_agree(cpu_group, reason, "SP owner-side o_proj"):
            return None
        # The stock dispatch: pynccl in a captured graph, torch.distributed eagerly.
        graph_a2a = graph_all_to_all(group)
        ul = cls(rank, world, weights, graph_a2a or group.all_to_all_single)
        ul.gather_weights(linears, group, stage)
        del stage
        comm = getattr(group, "pynccl_comm", None)
        free = torch.cuda.mem_get_info(dev)[0]
        try:
            ul._probe()
            if (
                graph_a2a is None
                and comm is not None
                and getattr(comm, "available", False)
            ):
                with comm.change_state(
                    enable=True
                ):  # the backend a captured graph records
                    ul._probe()
        except Exception as e:  # noqa: BLE001
            reason = f"probe failed ({e})"
        if not all_ranks_agree(cpu_group, reason, "SP owner-side o_proj"):
            return None
        logger.info(
            "Muse Spark: SP o_proj on row owners, %d of %d layers (%s; %d MiB, budget %d MiB; all-to-all on %s, %d MiB).",
            len(layers),
            len(linears),
            ",".join(map(str, layers)),
            (len(layers) * per_layer) >> 20,
            budget_mib,
            "the graph communicator" if graph_a2a else "each backend",
            (free - torch.cuda.mem_get_info(dev)[0]) >> 20,
        )
        return ul
