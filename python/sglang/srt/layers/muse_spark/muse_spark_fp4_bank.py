# SPDX-License-Identifier: Apache-2.0
"""Muse Spark NVFP4 experts on Hopper: the K256 expert bank and verify/prefill dispatch."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.moe.muse_spark_prefill_moe import (
    MAX_TOKENS as PREFILL_MAX_TOKENS,
    prefill_expert_outputs,
)
from sglang.kernels.ops.moe.muse_spark_verify_moe import (
    MAX_TOKENS as VERIFY_MAX_TOKENS,
    VerifyBank,
    VerifyWorkspace,
    allocate_verify_workspace,
    verify_expert_outputs,
)
from sglang.srt.runtime_context import get_buffer

logger = logging.getLogger(__name__)

KERNEL_SHAPE = (32, 4096, 4096, 8)
_HIDDEN, _TOP_K = KERNEL_SHAPE[1], KERNEL_SHAPE[3]


def bank_workspace(*, bank: VerifyBank) -> VerifyWorkspace:
    device = bank.w13.device

    def build() -> VerifyWorkspace:
        torch.cuda.empty_cache()
        workspace = allocate_verify_workspace(device=device)
        _run_each_specialization(bank=bank, workspace=workspace)
        return workspace

    return get_buffer(f"muse_spark_fp4_bank_workspace:{device}", build)


def bank_expert_outputs(
    *,
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    local_start: int,
    bank: VerifyBank,
    workspace: VerifyWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = x.shape[0]
    if tokens <= VERIFY_MAX_TOKENS:
        return verify_expert_outputs(
            x=x,
            expert_ids=expert_ids,
            local_start=local_start,
            bank=bank,
            workspace=workspace,
        )

    def prefill(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        return prefill_expert_outputs(
            x=x[start:stop],
            expert_ids=expert_ids[start:stop],
            local_start=local_start,
            w13=bank.w13,
            w2=bank.w2,
            gs13=bank.gs13,
            gs2=bank.gs2,
            sm_count=workspace.sm_count,
        )

    if tokens <= PREFILL_MAX_TOKENS:
        return prefill(0, tokens)
    rows, slots = zip(
        *(
            prefill(start, min(start + PREFILL_MAX_TOKENS, tokens))
            for start in range(0, tokens, PREFILL_MAX_TOKENS)
        )
    )
    return torch.cat(rows), torch.cat(slots)


def _run_each_specialization(*, bank: VerifyBank, workspace: VerifyWorkspace) -> None:
    # A specialization's first call sets its function's shared memory attribute on the
    # host, which must not happen inside graph capture.
    device = bank.w13.device
    # The verify plans end at 32, 128 and 256 tokens, the prefill tiles at 512 and 4096.
    for tokens in (8, 128, VERIFY_MAX_TOKENS, 512, 4096, 4097):
        x = torch.zeros((tokens, _HIDDEN), dtype=torch.bfloat16, device=device)
        expert_ids = torch.full((tokens, _TOP_K), -1, dtype=torch.int32, device=device)
        expert_ids[:, 0] = torch.arange(tokens, dtype=torch.int32, device=device) % KERNEL_SHAPE[0]
        bank_expert_outputs(
            x=x, expert_ids=expert_ids, local_start=0, bank=bank, workspace=workspace
        )
    torch.cuda.synchronize(device)
    logger.info("Muse FP4 bank: verify and prefill kernels built and warmed on %s", device)
