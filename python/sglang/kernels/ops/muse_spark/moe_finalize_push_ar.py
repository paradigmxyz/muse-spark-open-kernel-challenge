"""Fused MoE finalize + one-shot push all-reduce for the Hopper Marlin path.

One kernel replaces the Triton finalize
(``fused_post_expert_norm_weighted_sum``) plus the TP all-reduce that follows
it: each rank normalizes its local expert rows (weight-first post-expert
RMSNorm), forms the top-k weighted sum in fp32 registers, and exchanges the
bf16 partial through the custom-AR v2 push plane (Lamport slots), reducing
with the stock all-reduce's rank-order arithmetic.

Mechanism adapted from the in-tree CuTe-DSL finalize-AR fusion
(``fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py``, FlashInfer path);
cross-checked against the TRT-LLM reference (feat/musespark-open,
``musespark_open_finalize_ar.py``) and upstream sglang#46724.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Widest block that maps onto one 16B vec per thread (hidden % (threads*8)==0).
_THREAD_CHOICES = (512, 256, 128)


def _block_threads(hidden: int) -> int:
    for threads in _THREAD_CHOICES:
        if hidden % (threads * 8) == 0:
            return threads
    raise RuntimeError(
        f"moe_finalize_push_ar: hidden={hidden} must be a multiple of "
        f"{_THREAD_CHOICES[-1] * 8}"
    )


@cache_once
def _jit_moe_finalize_push_ar_module(
    dtype: torch.dtype, world_size: int, topk: int, hidden: int, use_pdl: bool
) -> Module:
    args = make_cpp_args(
        dtype, world_size, topk, hidden, _block_threads(hidden), use_pdl
    )
    return load_jit(
        "muse_spark_moe_finalize_push_ar",
        *args,
        cuda_files=["muse_spark/moe_finalize_push_ar.cuh"],
        cuda_wrappers=[
            ("moe_finalize_push_ar", f"MoeFinalizePushAR<{args}>::run"),
        ],
    )


class MoeFinalizePushARWorkspace:
    """The SM90 finalize-AR fusion's slice of the TP custom-AR push plane.

    Mirrors ``FinalizePushWorkspace`` (the Blackwell CuTe-DSL fusion): it
    borrows the push slots and phase counters of the TP group's
    ``CustomAllReduceV2`` and reuses them from the fused kernel, without
    changing any all-reduce dispatch threshold. All ranks must construct it
    symmetrically during model init, before CUDA graph capture.
    """

    def __init__(
        self,
        communicator,
        device_group: dist.ProcessGroup,
        *,
        hidden_dim: int,
        topk: int,
        max_tokens_cap: int,
    ) -> None:
        self.communicator = communicator  # keeps the allocation owner alive
        self.group = device_group
        self.rank = communicator.rank
        self.world_size = communicator.world_size
        self.device = communicator.device
        self.hidden_dim = hidden_dim
        self.topk = topk
        if max_tokens_cap <= 0:
            raise ValueError("max_tokens_cap must be positive")
        if hidden_dim <= 0 or hidden_dim % (8 * _block_threads(hidden_dim)):
            raise ValueError("hidden_dim must be a positive multiple of 1024")
        # The config check runs before the reserve so a rank-mismatched cap
        # fails construction instead of half-reserving the plane. The equality
        # tuple holds only rank-invariant fields: every rank compares its
        # peers' configs against its own, so a per-rank value compared for
        # equality would make every rank see "mismatched" peers and disable
        # the lane on every rank. The rank travels along only for the
        # membership check.
        config = (self.controller_count, hidden_dim, topk, max_tokens_cap)
        identities = [None] * self.world_size
        dist.all_gather_object(identities, (self.rank, config), group=communicator.group)
        if {identity[0] for identity in identities} != set(range(self.world_size)):
            raise ValueError("TP group does not hold one rank per member")
        if any(identity[1] != config for identity in identities):
            raise ValueError("Finalize AR workspace configuration must match across ranks")
        capacity = -(-max_tokens_cap * hidden_dim * 2 // 1024) * 1024
        communicator.reserve_push_capacity(capacity)
        self.slot_bytes = communicator.max_push_size
        self.max_tokens = min(max_tokens_cap, self.slot_bytes // (hidden_dim * 2))
        if self.max_tokens <= 0:
            raise ValueError("push plane too small for one token")
        self.fallback_logged = False

    @property
    def controller_count(self) -> int:
        return self.communicator._push_counter.numel()

    def uses_one_shot_push(self, num_tokens: int) -> bool:
        return self.communicator.uses_one_shot_push(num_tokens * self.hidden_dim * 2)

    def can_fuse(self, tp_group, num_tokens: int) -> bool:
        """Fuse only when the standalone all-reduce would stay on the custom-AR
        (ca) path, so the fusion never replaces a cheaper collective."""
        if torch.compiler.is_compiling():
            return False
        comm = self.communicator
        if comm is not tp_group.ca_comm or comm.disabled:
            return False
        if not 0 < num_tokens <= self.max_tokens:
            return False
        output = (
            comm._push_workspaces[comm.rank]
            .view(torch.bfloat16)
            .view(-1)[: num_tokens * self.hidden_dim]
            .view(num_tokens, self.hidden_dim)
        )
        return (
            not tp_group._can_use_flashinfer_allreduce(output)
            and tp_group._resolve_outplace_all_reduce_method(output) == "ca"
            and (comm.override_algo is None or self.uses_one_shot_push(num_tokens))
        )

    def probe(self) -> None:
        """Eagerly JIT-compile the fused kernel so a compile failure surfaces
        at workspace construction (inside the caller's try/except), not at the
        first fused call inside decode-graph capture."""
        _jit_moe_finalize_push_ar_module(
            torch.bfloat16,
            self.world_size,
            self.topk,
            self.hidden_dim,
            is_arch_support_pdl(),
        )

    def finalize_ar(
        self,
        expert_outputs: torch.Tensor,
        topk_scores: torch.Tensor,
        slot_ids: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        module = _jit_moe_finalize_push_ar_module(
            expert_outputs.dtype,
            self.world_size,
            self.topk,
            self.hidden_dim,
            is_arch_support_pdl(),
        )
        out = module.moe_finalize_push_ar(
            self.communicator.obj,
            expert_outputs,
            topk_scores,
            slot_ids,
            norm_weight,
            float(eps),
        )
        return torch.from_dlpack(out)


__all__ = ["MoeFinalizePushARWorkspace"]
