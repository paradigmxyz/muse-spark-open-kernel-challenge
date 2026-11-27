"""Few-row BF16 GEMM on SM90 for decode and speculative verify, and its split-2 variant for FP32 router logits; see
``gemm/bf16_skinny_gemm_sm90.cuh``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# These four must match kMaxTokens, kStageK, kRows and kMaxSplits in
# bf16_skinny_gemm_sm90.cuh.
MAX_M = 32
_STAGE_K = 512  # K elements per bulk-copy stage
_ROWS_PER_CTA = 16
_MAX_SPLITS = 8  # portable thread-block cluster size


@cache_once
def _jit_module(use_pdl: bool) -> Module:
    pdl = "true" if use_pdl else "false"
    module = load_jit(
        "bf16_skinny_gemm_sm90",
        pdl,
        cuda_files=["gemm/bf16_skinny_gemm_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::bf16_skinny_gemm<{pdl}>"),
            ("run_split2", f"sglang::bf16_split2_gemm_f32<{pdl}>"),
            ("prepare", f"sglang::bf16_skinny_gemm_prepare<{pdl}>"),
        ],
    )
    module.prepare()  # shared-memory limits of every variant, before the first launch
    return module


@cache_once  # a failed build is not retried by every caller
def try_build() -> bool:
    """Compile the kernel now (at startup, outside graph capture); False if the build fails."""
    try:
        _jit_module(is_arch_support_pdl())
    except Exception:  # a broken toolchain keeps cuBLAS
        logger.warning("few-row BF16 GEMM failed to build; using cuBLAS", exc_info=True)
        return False
    return True


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def choose_splits(n: int, k: int, num_sms: int) -> int:
    """K splits across a cluster: the fewest that give about 2 CTAs per SM (H100: 256 CTAs beat 128 and 512 for
    32-64 blocks of 16 rows), keeping whole 512-element stages per split."""
    splits = 1
    while (
        splits < _MAX_SPLITS
        and (n // _ROWS_PER_CTA) * splits * 8 < 15 * num_sms  # CTAs < 1.875 x SMs
        and k % (_STAGE_K * splits * 2) == 0
    ):
        splits *= 2
    return splits


def use_bf16_skinny_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Shapes where the kernel beat cuBLAS, measured on an H100 (graph chains, cold weights); re-measure on another GPU
    or cuBLAS version: m <= 8 at 1024 <= K <= 16384, and up to 32 rows for N <= 1024 at K >= 2048 (above 16 rows only
    when the launch grid has at most 2 stages per CTA and at most 2 x num_sms CTAs)."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    # The tensor export rejects tensors that require grad.
    if not (x.is_cuda and weight.is_cuda) or x.requires_grad or weight.requires_grad:
        return False
    n, k = weight.shape
    if x.shape[-1] != k or not 1024 <= k <= 16384:
        return False
    m = x.numel() // k
    if not (
        1 <= m <= MAX_M
        and n >= _ROWS_PER_CTA
        and n % _ROWS_PER_CTA == 0
        and k % _STAGE_K == 0
        and (m <= 8 or (n <= 1024 and k >= 2048))
        # Wide, short-K weights (N > 3 K) lose to cuBLAS on an H100 (8192 x 1024, 14336 x 4096).
        and n <= 3 * k
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        return False
    if m <= 16:
        return True
    # Above 16 rows, cold weights on an H100: more than 2 stages per CTA (1024 x 8192, 256 x 7168)
    # or a grid of more than 2 x num_sms CTAs (768 x 4096 at 25-32 rows) lose to cuBLAS.
    num_sms = _num_sms(x.device.index)
    splits = choose_splits(n, k, num_sms)
    stages_per_cta = k // (_STAGE_K * splits)
    return stages_per_cta <= 2 and (n // _ROWS_PER_CTA) * splits <= 2 * num_sms


def bf16_skinny_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``x @ weight.T`` for x [m, k] with 1 <= m <= 32 and weight [n, k], BF16, contiguous, 16-byte aligned;
    ``out``, if given, is a contiguous BF16 [m, n]."""
    m, k = x.shape
    n = weight.shape[0]
    if splits is None:
        splits = choose_splits(n, k, _num_sms(x.device.index))
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    _jit_module(is_arch_support_pdl()).run(x, weight, out, splits)
    return out


SPLIT2_MAX_M = 256  # kSplit2MaxTokens in bf16_skinny_gemm_sm90.cuh
# Measured bound for use_bf16_split2_gemm_f32: above two 32-row chunks every chunk re-reads the weight.
_SPLIT2_FAST_M = 64


def use_bf16_split2_gemm_f32(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Shapes where bf16_split2_gemm_f32 beat two cuBLAS GEMMs with FP32 output and an add, measured on an H100 (graph
    chains, cold weights): BF16 x [m, k] with 1 <= m <= 64 (two 32-row chunks; above that every chunk re-reads the
    weight and a 256 x 8192 router loses), FP32 w [n, k] with n % 16 == 0, 1024 <= k <= 16384, k % 512 == 0; both
    CUDA, contiguous, 16-byte aligned, neither requiring grad."""
    if (
        x.dtype != torch.bfloat16
        or w.dtype != torch.float32
        or x.dim() != 2
        or w.dim() != 2
    ):
        return False
    if not (x.is_cuda and w.is_cuda) or x.requires_grad or w.requires_grad:
        return False
    n, k = w.shape
    return (
        x.shape[1] == k
        and 1 <= x.shape[0] <= _SPLIT2_FAST_M
        and n >= _ROWS_PER_CTA
        and n % _ROWS_PER_CTA == 0
        and k % _STAGE_K == 0
        and 1024 <= k <= 16384
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def bf16_split2_gemm_f32(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """FP32 ``x @ hi.T + x @ lo.T`` with the FP32 weight split into BF16 halves hi = bf16(w), lo = bf16(w - hi) (the
    split forms them on the fly): BF16 products, each dot product accumulated in FP32, the two added once in FP32.
    x is BF16 [m, k] with m <= SPLIT2_MAX_M, w FP32 [n, k]; ``out``, if given, is a contiguous FP32 [m, n]."""
    m, k = x.shape
    n = w.shape[0]
    if splits is None:
        splits = choose_splits(n, k, _num_sms(x.device.index))
    if out is None:
        out = torch.empty(m, n, dtype=torch.float32, device=x.device)
    _jit_module(is_arch_support_pdl()).run_split2(x, w, out, splits)
    return out
