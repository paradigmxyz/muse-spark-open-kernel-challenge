"""Prompt lookup inside the DFLASH verify block."""

from typing import List, Optional

import torch

BINS = 8
# Unrecorded slots hold -1, which matches nothing.
_UNRECORDED = -1


def parse_table(spec: str, name: str) -> List[float]:
    values = [float(x) for x in spec.split(",") if x.strip()]
    if len(values) != BINS or min(values) < 0:
        raise ValueError(f"{name} needs {BINS} non-negative numbers, got {spec!r}")
    return values


class DFlashPromptLookup:
    """The token history and the per-round merge for one worker."""

    def __init__(
        self,
        *,
        min_match: int,
        max_match: int,
        weights: List[float],
        floors: List[float],
        device,
    ):
        if min_match < 1 or max_match < min_match:
            raise ValueError(
                f"prompt lookup needs 1 <= min_match <= max_match, got {min_match}, {max_match}"
            )
        self.min_match = int(min_match)
        self.max_match = int(max_match)
        self.device = device
        self.tables = torch.tensor(
            list(weights) + list(floors), dtype=torch.float32, device=device
        )
        self.hist = torch.full((1,), _UNRECORDED, dtype=torch.int32, device=device)
        self._no_cand = torch.zeros((1, 1, 1), dtype=torch.int64, device=device)
        self._no_probs = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
        self._module = None
        # Until warm() has built the kernels every call is a no-op: nothing here may run eagerly in capture.
        self.ready = False

    def warm(self) -> None:
        """Build the kernels and run each once, so no request pays the compile."""
        from sglang.kernels.jit.utils import load_jit

        self._module = load_jit(
            "dflash_prompt_lookup",
            cuda_files=["speculative/dflash_prompt_lookup.cuh"],
            cuda_wrappers=[
                ("lookup", "dflash_prompt_lookup"),
                ("record", "dflash_prompt_record"),
            ],
        )
        self.ready = True
        hist, dev = self.hist, self.device
        self.hist = torch.full((16,), _UNRECORDED, dtype=torch.int32, device=dev)
        slots = torch.arange(1, 9, dtype=torch.int64, device=dev)
        self.record(slots=slots, ids=slots % 2)
        cand = torch.zeros((1, 7, 4), dtype=torch.int64, device=dev)
        for probs in (None, torch.full((1, 7, 4), 0.25, device=dev)):
            self.merge(
                req_to_token=torch.arange(16, dtype=torch.int32, device=dev).view(
                    1, 16
                ),
                req_pool_indices=torch.zeros((1,), dtype=torch.int64, device=dev),
                prefix_lens=torch.full((1,), 8, dtype=torch.int64, device=dev),
                draft=torch.zeros((1, 8), dtype=torch.int64, device=dev),
                cache_loc=torch.arange(8, 16, dtype=torch.int64, device=dev).view(1, 8),
                cand=cand,
                probs=probs,
                overwrite=True,
            )
        self.hist = hist

    def ensure_capacity(self, num_slots: int) -> None:
        if num_slots <= self.hist.numel():
            return
        hist = torch.full(
            (int(num_slots),), _UNRECORDED, dtype=torch.int32, device=self.device
        )
        hist[: self.hist.numel()].copy_(self.hist)
        self.hist = hist

    def record(self, *, slots: torch.Tensor, ids: torch.Tensor) -> None:
        """hist[slots] = ids for prompt tokens; slots outside the history are skipped."""
        if self.ready:
            self._module.record(
                self.hist,
                slots.reshape(-1).to(torch.int64),
                ids.reshape(-1).to(torch.int64),
            )

    def merge(
        self,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft: torch.Tensor,
        cache_loc: torch.Tensor,
        cand: Optional[torch.Tensor],
        probs: Optional[torch.Tensor],
        overwrite: bool,
    ) -> None:
        """Rewrite ``draft`` [bs, block] in place where the rule applies, then record the
        block at ``cache_loc`` (``overwrite=False``: record only). No host sync."""
        if not self.ready:
            return
        use_cand = cand is not None and probs is not None
        self._module.lookup(
            self.hist,
            req_to_token,
            req_pool_indices.reshape(-1).to(torch.int64),
            prefix_lens.reshape(-1).to(torch.int64),
            draft,
            cache_loc,
            cand if use_cand else self._no_cand,
            probs if use_cand else self._no_probs,
            self.tables,
            self.min_match if overwrite else 0,
            self.max_match,
            int(use_cand),
        )
