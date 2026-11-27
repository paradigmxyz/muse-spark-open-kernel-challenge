# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright 2026 alygg77; portions Copyright vjeux
# Adapted from https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a, kernels/muse_bf16_proj.py): the
# small-router weight layout and the rk split table. Modified for SGLang: hi + lo pair kept next to the FP32 weight
# (repacked on reload), SGLang's router up to 8 tokens, split2 above 256 tokens and the fallback to SGLang's router.
# _pack_small (between the SPDX-SnippetBegin and SPDX-SnippetEnd lines) is under the MIT License.
# The upstream NOTICE file's attribution notices are quoted in kernels/jit/csrc/muse_spark/sm90_router.cu.
"""Muse Spark MoE router GEMM on Hopper (kernels/jit/csrc/muse_spark/sm90_router.cu), for 9 to 256 tokens.

Where SGLang's own router runs its split2 path (above 8 tokens: the BF16 hidden state times the FP32 weight as a BF16
hi + lo pair, FP32 accumulation), these kernels compute the same products: rr_small for up to 32 tokens and rk for
33..256; longer batches run SGLang's split2 GEMMs on the same hi + lo pair. Up to 8 tokens SGLang's own path runs
unchanged (the FP32 router input times the FP32 weight, which this module leaves as loaded).

The kernels and the small-router weight layout are derived from alygg77/okc-muse-spark-kernels (Apache License 2.0).
Disable with SGLANG_ENABLE_MUSE_SPARK_SM90_ROUTER=0; --enable-deterministic-inference keeps SGLang's router.
"""

from __future__ import annotations

import functools
import logging

import torch

from sglang.kernels.ops.gemm import muse_spark_sm90_router as router_op
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_sm90_jit import (
    build_kernels,
    toolchain_missing,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

# rk's token tiles are 64 wide (wgmma n = 64) and _RK_SPLITS covers 1..4 of them, so it takes up to 256 tokens
MAX_TOKENS = 256
# rr_small is built for 1..4 tiles of 8 tokens (mma n = 8), so it takes up to 32 tokens
_SMALL_MAX = 32
_EXPERTS, _HIDDEN = 256, 8192
_RK_SPLITS = {
    1: 16,
    2: 12,
    3: 10,
    4: 8,
}  # 64-token tiles -> K splits (grid = 4 x tiles x splits, one CTA per SM)


_build_failed = False


@functools.lru_cache(maxsize=1)
def _supported() -> bool:
    if not envs.SGLANG_ENABLE_MUSE_SPARK_SM90_ROUTER.get() or not is_cuda():
        return False
    # Not batch-invariant (rr_small / rk / split2 by batch size; rk merges its K-splits in arrival order), so
    # deterministic inference keeps SGLang's router, as SGLang's own fused router gates do.
    return (
        torch.cuda.get_device_capability() == (9, 0)
        and not get_exec().deterministic.enable_deterministic_inference
    )


def enabled() -> bool:
    """NVIDIA SM90 only (a ROCm device that reports capability (9, 0) keeps SGLang's router), unless disabled with
    SGLANG_ENABLE_MUSE_SPARK_SM90_ROUTER=0, under --enable-deterministic-inference, or the kernel failed to build."""
    return not _build_failed and _supported()


@functools.lru_cache(maxsize=None)
def _shared(device: torch.device):
    """rk's grid counters (one per token-tile count; they only grow, so no reset is needed) and the SM count."""
    zc = torch.zeros(8, dtype=torch.int64, device=device)
    return zc, torch.cuda.get_device_properties(device).multi_processor_count


# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: Copyright (c) 2026 Nathen Fernandes <https://github.com/NathenFernandes/muse-bf16-proj>
# SPDX-License-Identifier: MIT
# Adapted from NathenFernandes/muse-bf16-proj, through alygg77/okc-muse-spark-kernels (commit 6cae49a),
# kernels/muse_bf16_proj.py: rr_small's weight layout. Changes: written as torch view/permute ops.
# License text: the MIT notice in kernels/jit/csrc/muse_spark/sm90_router.cu.
def _pack_small(
    hi: torch.Tensor, lo: torch.Tensor, s: int = 16, wk: int = 8
) -> torch.Tensor:
    """rr_small's layout: per (row block, k unit) the mma.m16n8k16 A fragments of hi and lo, lane-major."""

    def units(v):
        v = (
            v.view(16, 2, 8, 128, 4, 4, 2, 2)
            .permute(0, 3, 2, 4, 5, 6, 1, 7)
            .reshape(16, 128, 32, 4, 8)
        )
        return v.permute(0, 1, 3, 2, 4)

    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


# SPDX-SnippetEnd


class MuseSpark1xSm90Router:
    def __init__(self, weight: torch.Tensor):
        w = weight.detach()
        # The kernels read the weight as a BF16 hi + lo pair with lo = bf16(w - hi): [256, 2 x 8192] (8 MiB, what
        # SGLang's split2 path holds as separate hi / lo copies); rr_small reads its own fragment layout of the pair.
        # The FP32 weight stays as loaded for SGLang's router up to 8 tokens. A reloaded weight comes in through load().
        self.cat = torch.empty(
            (_EXPERTS, 2 * _HIDDEN), dtype=torch.bfloat16, device=w.device
        )
        self.small = None
        self._pack(w)
        self.zc, self.nsm = _shared(w.device)
        router_op.load()

    @torch.no_grad()
    def _pack(self, w: torch.Tensor) -> None:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        small = _pack_small(hi, lo)
        if self.small is None:
            self.small = small
        else:  # same addresses, so CUDA graphs captured before a reload stay valid
            self.small.copy_(small)
        self.cat.copy_(torch.cat([hi, lo], dim=1))

    def load(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        """weight_loader of the router weight after try_prepare: load a reloaded FP32 weight and repack the pair."""
        if tuple(loaded_weight.shape) != (_EXPERTS, _HIDDEN):
            raise ValueError(
                f"router weight shape {tuple(loaded_weight.shape)}, expected {(_EXPERTS, _HIDDEN)}"
            )
        param.data.copy_(loaded_weight)
        self._pack(param.data)

    def split2(self, x: torch.Tensor) -> torch.Tensor:
        """Batches above MAX_TOKENS: SGLang's split2 (two BF16 GEMMs, FP32 accumulation) on views of the pair."""
        x = x.to(torch.bfloat16)
        acc = torch.mm(x, self.cat[:, :_HIDDEN].t(), out_dtype=torch.float32)
        acc += torch.mm(x, self.cat[:, _HIDDEN:].t(), out_dtype=torch.float32)
        return acc

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        m = x.shape[0]
        x = x.to(torch.bfloat16).contiguous()
        if x.data_ptr() % 16:
            x = x.clone()
        out = torch.empty((m, _EXPERTS), dtype=torch.float32, device=x.device)
        if m <= _SMALL_MAX:
            rc = router_op.rr_small(
                self.small.data_ptr(),
                x.data_ptr(),
                out.data_ptr(),
                m,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise RuntimeError(
                    f"Muse Spark SM90 router: rr_small launch failed ({rc})"
                )
        else:
            ntt = (m + 63) // 64
            router_op.rk(
                self.cat,
                x,
                out,
                max(1, min(_RK_SPLITS[ntt], self.nsm // (4 * ntt))),
                self.zc,
            )
        return out


def try_prepare(gate) -> bool:
    """Attach the fast router to a MuseSpark1xRouter after its weight is loaded (once: post_load_weights also runs
    after a reload, and the repacked weight's own loader handles a reloaded router weight)."""
    global _build_failed
    if gate._sm90_router is not None:
        return True
    w = gate.weight
    if not (
        enabled()
        and w.is_cuda
        and w.dtype == torch.float32
        and tuple(w.shape) == (_EXPERTS, _HIDDEN)
    ):
        return False
    missing = toolchain_missing()
    if (
        missing
    ):  # checked before the weight is repacked, so SGLang's router stays untouched
        _build_failed = True
        logger.warning(
            "Muse Spark SM90 router: cannot build the kernel (%s), using SGLang's router",
            missing,
        )
        return False
    build_kernels()
    router_op.load()
    gate._sm90_router = MuseSpark1xSm90Router(w)
    w.weight_loader = gate._sm90_router.load
    return True
