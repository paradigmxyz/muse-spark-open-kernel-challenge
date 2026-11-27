"""Token-sharded prefill region for Muse Spark under TP = EP."""

from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.layers.muse_spark.muse_spark_sp_overlap import (
    MatmulInto,
    SpExpertOverlap,
    SpPrefillOverlap,
)
from sglang.srt.utils.common import ceil_align


def sp_prefill_enabled(*, tp_size: int, ep_size: int, moe_tp_size: int) -> bool:
    """Static gate: TP = EP > 1 with whole experts per rank."""
    return tp_size > 1 and tp_size == ep_size and moe_tp_size == 1


class MuseSparkSpPrefill:
    """Per-forward state and collectives of the region; one per model."""

    def __init__(
        self,
        tp_group,
        *,
        # Stock all-reduces these [M, 4096] bf16 partials with the custom all-reduce (fp32, one rounding) up to its 16 MiB default cap
        # (2048 rows), NCCL above; the region starts one row past it, as its NCCL reduce-scatter (layers without the expert push) rounds at each hop.
        min_tokens: int = 2049,
    ):
        self.tp_group = tp_group
        self.world_size: int = tp_group.world_size
        self.rank: int = tp_group.rank_in_group
        self.min_tokens = min_tokens
        self.grouped_gather = tp_group.pynccl_comm is not None
        self.active = False
        self.num_tokens = 0
        self.padded_tokens = 0
        self.overlap: Optional[SpPrefillOverlap] = None
        self.expert_overlap: Optional[SpExpertOverlap] = None

    def runs(self, forward_mode, num_tokens: int) -> bool:
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        return (
            forward_mode == ForwardMode.EXTEND
            and num_tokens >= self.min_tokens
            and self.world_size > 1
        )

    def enter(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Keep this rank's token shard of the replicated [M, h] input."""
        num_tokens = hidden_states.shape[0]
        self.num_tokens = num_tokens
        self.padded_tokens = ceil_align(num_tokens, self.world_size)
        self.active = True
        hidden_states = self._pad_rows(hidden_states)
        shard = self.padded_tokens // self.world_size
        return hidden_states.narrow(0, self.rank * shard, shard).contiguous()

    def leave(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: List[torch.Tensor],
        *,
        gather_hidden: bool = True,
    ) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """All-gather the shards back to [M, h] and close the region."""
        if gather_hidden:
            hidden_states = self.gather_rows(hidden_states)
        aux_hidden_states = [self.gather_rows(t) for t in aux_hidden_states]
        self.active = False
        return hidden_states, aux_hidden_states

    def _pad_rows(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.padded_tokens - x.shape[0]
        if pad == 0:
            return x
        return torch.nn.functional.pad(x, (0, 0, 0, pad))

    def gather_rows(self, shard: torch.Tensor) -> torch.Tensor:
        """[Ms, ...] on every rank -> the full [M, ...] (padding rows dropped)."""
        shard = shard.contiguous()
        full = shard.new_empty((shard.shape[0] * self.world_size, *shard.shape[1:]))
        self.tp_group.all_gather_into_tensor(full, shard)
        return full[: self.num_tokens]

    def gather_expert_rows(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The expert runners take every token's input and routes, as in stock."""
        if self.grouped_gather:
            gathered = self.tp_group.all_gatherv(
                [t.contiguous() for t in (expert_input, topk_scores, topk_ids)]
            )
            return tuple(t[: self.num_tokens] for t in gathered)
        return (
            self.gather_rows(expert_input),
            self.gather_rows(topk_scores),
            self.gather_rows(topk_ids),
        )

    def overlaps_gather(self, shard: torch.Tensor) -> bool:
        return (
            self.overlap is not None
            and self.overlap.fits(shard.shape[0], shard.shape[1])
        )

    def overlaps_scatter(self, out_cols: int) -> bool:
        return (
            self.overlap is not None
            and self.overlap.fits(self.padded_tokens // self.world_size, out_cols)
        )

    def gather_rows_matmul(
        self, shard: torch.Tensor, matmul_into: MatmulInto, *, out_cols: int
    ) -> torch.Tensor:
        """``matmul(gather_rows(shard))``, each source block multiplied once it arrives."""
        out = self.overlap.gather_matmul(
            shard.contiguous(), matmul_into, out_cols=out_cols
        )
        return out[: self.num_tokens]

    def matmul_reduce_scatter_rows(
        self, x: torch.Tensor, matmul_into: MatmulInto, *, out_cols: int
    ) -> torch.Tensor:
        """``reduce_scatter_rows(matmul(x))``, each owner block pushed once computed."""
        return self.overlap.matmul_reduce_scatter(
            self._pad_rows(x.contiguous()), matmul_into, out_cols=out_cols
        )

    def pushes_rows(self, cols: int) -> bool:
        """``push_rows_matmul`` can take ``[M, cols]`` inputs."""
        return (
            self.overlap is not None
            and self.overlap.fits_push(self.padded_tokens // self.world_size, cols)
        )

    def push_rows_matmul(
        self, x: torch.Tensor, matmul_into: MatmulInto, *, out_cols: int
    ) -> torch.Tensor:
        """``reduce_scatter_rows`` of the row-parallel matmul of ``x``, run on this rank's rows of every rank's ``x``."""
        return self.overlap.push_matmul(
            self._pad_rows(x.contiguous()), matmul_into, out_cols=out_cols
        )

    def reduce_scatter_rows(self, partial: torch.Tensor) -> torch.Tensor:
        """Sum the per-rank [M, ...] partials; keep this rank's [Ms, ...] rows."""
        partial = self._pad_rows(partial.contiguous())
        shard = self.padded_tokens // self.world_size
        output = partial.new_empty((shard, *partial.shape[1:]))
        self.tp_group.reduce_scatter_tensor(output, partial)
        return output

    @property
    def _shard_rows(self) -> int:
        return self.padded_tokens // self.world_size

    def gathers_expert_rows(self, width: int) -> bool:
        overlap = self.expert_overlap
        return (
            overlap is not None
            and overlap.gather
            and overlap.fits(self._shard_rows, width)
        )

    def project_expert_rows(
        self, shard: torch.Tensor, matmul_into: MatmulInto, *, routed_only: bool = False
    ) -> bool:
        """First half of ``gather_expert_rows``: project and push this rank's rows."""
        sparse = routed_only and self.expert_overlap.sparse_push
        self.expert_overlap.project_and_push(shard.contiguous(), matmul_into, sparse=sparse)
        return sparse

    def push_routed_expert_rows(self, topk_ids: torch.Tensor) -> None:
        self.expert_overlap.push_routed_rows(topk_ids, rows=self._shard_rows)

    def push_expert_routes(self, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> None:
        self.expert_overlap.push_routes(topk_scores, topk_ids)

    def finish_expert_gather(
        self, *, top_k: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """What ``gather_expert_rows`` returns, from the pushed rows and routes."""
        return self.expert_overlap.finish_gather(
            rows=self._shard_rows, top_k=top_k, num_tokens=self.num_tokens
        )

    def pushes_expert_rows(self, width: int) -> bool:
        overlap = self.expert_overlap
        return (
            overlap is not None
            and overlap.scatter
            and overlap.fits(self._shard_rows, width)
        )

    def expert_scatter_target(self) -> tuple[torch.Tensor, int, int]:
        return self.expert_overlap.scatter_target(self._shard_rows)

    def stores_expert_pairs(self, top_k: int) -> bool:
        return self.expert_overlap.stores_pairs(self._shard_rows, top_k)

    def expert_pair_target(self) -> tuple[torch.Tensor, None, int]:
        return self.expert_overlap.pair_target(self._shard_rows)

    def fold_expert_pairs(
        self, topk_ids: torch.Tensor, topk_scores: torch.Tensor, norm: tuple[torch.Tensor, float, bool]
    ) -> torch.Tensor:
        """``fold_expert_rows`` from the pair rows the expert kernels stored here."""
        return self.expert_overlap.fold_pairs(
            topk_ids.to(torch.int32).contiguous(),
            topk_scores.to(torch.float32).contiguous(),
            rows=self._shard_rows,
            norm=norm,
        )

    def fold_expert_rows(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """``reduce_scatter_rows`` of the expert output whose routed rows were stored here."""
        return self.expert_overlap.fold_scatter(
            topk_ids.to(torch.int32).contiguous(), rows=self._shard_rows
        )
