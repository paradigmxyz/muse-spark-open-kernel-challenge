"""Tensor-parallel shards of the DFLASH context projection.

The residual stream of K target layers is concatenated per token and projected to the draft hidden size by
``fc``, a weight every rank holds in full; unsharded, N ranks do the same work N times. Two splits:

* rows (``project_rows``): in the target's sequence-parallel prefill a rank projects the taps of its 1/N of
  the tokens, and the group gathers the projected rows instead of the K times wider taps.
* columns (``project_columns``): where the taps are replicated, a rank computes 1/N of the output features
  with its slice of the weight's rows, and the group gathers the slices.

Both compute the dot products of the unsharded projection in the same precision (the weight's dtype for the
operands, the GEMM's FP32 accumulation, one rounding to the weight's dtype); the order of the accumulation
is the GEMM library's choice for each shape. The normalization that follows is per token and unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import is_cuda


class DFlashContextProjector:
    """Runs a draft model's context projection in shards of the tensor-parallel group."""

    def __init__(self, draft_model: nn.Module) -> None:
        self.draft_model = draft_model
        self.out_features = int(draft_model.fc.out_features)
        self._columns_ready = False
        self._group = None
        self._world = 1
        # The rows of ``fc.weight`` that produce this rank's output features.
        self._weight_rows: Optional[slice] = None

    @classmethod
    def create(cls, draft_model: nn.Module) -> Optional["DFlashContextProjector"]:
        """A projector if ``draft_model`` projects with a plain ``fc`` + ``hidden_norm``, else ``None``."""
        from sglang.srt.models.dflash import DFlashDraftModel

        fc = getattr(draft_model, "fc", None)
        if not (
            envs.SGLANG_DFLASH_SHARDED_CONTEXT_PROJECTION.get()
            and is_cuda()
            and isinstance(fc, nn.Linear)
            and fc.bias is None
            # The projected width must tell projected features from taps.
            and fc.in_features != fc.out_features
            and type(draft_model).project_target_hidden
            is DFlashDraftModel.project_target_hidden
            and not getattr(draft_model, "quantizable", False)
        ):
            return None
        return cls(draft_model)

    def is_projected(self, features: torch.Tensor) -> bool:
        """Whether ``features`` already went through ``project_rows`` (in the target's forward)."""
        return int(features.shape[-1]) == self.out_features

    def project_rows(self, taps: torch.Tensor) -> torch.Tensor:
        """Project the taps of this rank's tokens; the caller gathers the result over the ranks."""
        return self.draft_model.project_target_hidden(taps)

    def _prepare_columns(self) -> bool:
        """Bind the draft's tensor-parallel group; called inside the draft's parallel scope."""
        if not self._columns_ready:
            self._columns_ready = True
            parallel = get_parallel()
            group = parallel.tp_group
            world = int(group.world_size)
            if world > 1 and self.out_features % world == 0:
                width = self.out_features // world
                rank = int(parallel.tp_rank)
                self._group = group
                self._world = world
                self._weight_rows = slice(rank * width, (rank + 1) * width)
        return self._weight_rows is not None

    def project_columns(self, taps: torch.Tensor) -> torch.Tensor:
        """Project replicated taps: every rank computes its slice of the output features."""
        if not self._prepare_columns():
            return self.draft_model.project_target_hidden(taps)
        rows = int(taps.shape[0])
        part = F.linear(taps, self.draft_model.fc.weight[self._weight_rows])
        gathered = part.new_empty((self._world * rows, part.shape[-1]))
        self._group.all_gather_into_tensor(gathered, part.contiguous())
        projected = (
            gathered.view(self._world, rows, -1)
            .transpose(0, 1)
            .reshape(rows, self.out_features)
        )
        return self.draft_model.hidden_norm(projected)
