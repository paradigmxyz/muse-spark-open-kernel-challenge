"""Skinny BF16 GEMM for decode / speculative-verify token counts on Hopper (M <= 8, and small matrices up to 16).

``out [M, N] = x [M, K] @ W [N, K]^T`` with BF16 inputs and output, FP32 accumulation, and a fixed-order FP32
split-K reduction (run-to-run identical); see ``sglang/kernels/jit/csrc/gemm/skinny_bf16_gemm.cuh``. W is read as
stored, so no weight copy is made.

The launch shape is a rule of (M, N, K) and the SM count (``skinny_bf16_gemm_config``):
* aim for one wave of about two CTAs per SM, so every SM streams its share of W from the start;
* matrices with many 16-row tiles use 32-row CTAs; matrices with few tiles split K over a thread-block cluster
  (2, 4 or 8 CTAs reduced through distributed shared memory) until there are enough CTAs;
* long per-CTA k ranges use 512-wide stages (1 KB row bursts), short ones 256-wide stages so the pipeline fills.

Where it applies (measured on H200 against cuBLAS, CUDA graphs with a cold L2): up to 8 tokens it was 2-30% faster
on every weight shape tried (8.4-117 MB); at 9-16 tokens only small matrices (the ones that need a 4-8 CTA K split)
still gained 10-20%; above 16 tokens cuBLAS wins, so the rule returns None and the caller uses cuBLAS.

On SM90 the kernel is launched with Programmatic Dependent Launch (``SGLANG_ENABLE_SKINNY_BF16_GEMM_PDL``): it
streams its first weight stages while the previous kernel finishes and reads the tokens only after
``griddepcontrol.wait``, so the output is unchanged.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs

# Per launch variant (see the CUDA source): weight rows per CTA and k per pipeline stage.
VARIANT_ROWS = (16, 32, 16, 64)
VARIANT_KB = (256, 256, 512, 256)


@cache_once
def _module(use_pdl: bool):
    args = make_cpp_args(use_pdl)
    return load_jit(
        "skinny_bf16_gemm",
        *args,
        cuda_files=["gemm/skinny_bf16_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::skinny_bf16_gemm::run<{args}>")],
    )


@functools.lru_cache(maxsize=1)
def _use_pdl() -> bool:
    return is_arch_support_pdl() and envs.SGLANG_ENABLE_SKINNY_BF16_GEMM_PDL.get()


def skinny_bf16_gemm_config(m: int, n: int, k: int, num_sms: int) -> Optional[Tuple[int, int]]:
    """(variant, cluster size) for out [m, n] = x [m, k] @ W [n, k]^T, or None where cuBLAS is the better choice."""
    if not 1 <= m <= 16 or n < 16 or k % 256:
        return None
    tiles = (n + 15) // 16
    target = 2 * num_sms  # about two co-resident CTAs per SM
    if tiles >= target * 3 // 2:
        variant, cluster = 1, 1  # tall matrix: 32-row CTAs, no split-K
    else:
        cluster = 1
        while cluster < 8 and tiles * cluster < target * 3 // 4 and k % (2 * cluster * 256) == 0:
            cluster *= 2
        variant = 2 if (k // cluster) >= 4096 and (k // cluster) % 512 == 0 else 0
    if m > 8 and cluster < 4:
        return None  # 9-16 tokens: only matrices small enough to need a wide K split beat cuBLAS
    return (variant, cluster)


def use_skinny_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether out = x @ weight^T should run here: contiguous, 16-byte aligned BF16 and a shape the rule covers."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    if not (x.is_contiguous() and weight.is_contiguous()) or x.data_ptr() % 16 or weight.data_ptr() % 16:
        return False
    m, k = x.shape
    return (
        weight.shape[1] == k
        and skinny_bf16_gemm_config(m, weight.shape[0], k, _num_sms(x.device.index)) is not None
    )


@functools.lru_cache(maxsize=None)
def _num_sms(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def skinny_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    config: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """out [M, N] = x [M, K] @ weight [N, K]^T for contiguous BF16 CUDA tensors (``config`` overrides the rule)."""
    m, k = x.shape
    n = weight.shape[0]
    if config is None:
        config = skinny_bf16_gemm_config(m, n, k, _num_sms(x.device.index))
        assert config is not None, f"skinny_bf16_gemm does not cover m={m}, n={n}, k={k}"
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _module(_use_pdl()).run(x, weight, out, int(config[0]), int(config[1]))
    return out
