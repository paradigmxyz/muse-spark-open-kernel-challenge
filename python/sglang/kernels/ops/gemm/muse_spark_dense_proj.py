"""Routing, compilation and launch of MuseSpark's SM90 dense BF16 projections (``x @ w.T``, no bias).

The two CuTe DSL kernels read the weight in place (``muse_spark_dense_gemv_cutedsl`` for m <= 16,
``muse_spark_dense_wgmma_cutedsl`` for 17 <= m <= 128). Which one serves a (weight shape, m) is a fixed table below:
the same on every rank, never measured at run time. Anything else (m past the table, other shapes, other dtypes or
layouts) is left to the caller's cuBLAS path.

Cold start compiles ten kernels: nine GEMVs (a geometry per weight shape at 8 and 16 padded tokens, the rank slice
at 8 only; the unpooler's slice and full weight share K but not the geometry) and one wgmma kernel for every shape.
``warm`` runs each once so that neither capture nor serving compiles or loads a module.
"""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from typing import Iterable, Optional

import torch

logger = logging.getLogger(__name__)

# (n, k) of the per-GPU weight -> (GEMV geometry (weight tiles per warp, warps splitting K, steps in flight),
# largest m on the GEMV kernel, largest m on the wgmma kernel). The pooler and the unpooler are replicated: every rank
# computes them separately, so the table and the kernels' summation order must be identical on all ranks.
# Weight tiles per warp > 1 where there are CTAs to spare (pooler, unpooler): x is read from L2 by every CTA.
_ROUTES = {
    # Measured on an H200 (one call per CUDA graph, cold L2, against cuBLAS): the GEMV wins 1 to 3 us where it is
    # kept; it loses for qkv at 16 tokens and for the full unpooler, and the wgmma kernel loses at every size
    # (17..128 tokens), so those cases stay on cuBLAS (largest m = 0).
    (2304, 8192): ((1, 16, 4), 8, 0),  # qkv_gate, TP8
    (8192, 1024): ((1, 4, 4), 16, 0),  # o_proj, TP8
    (4096, 8192): ((2, 8, 4), 16, 0),  # pre_expert_proj (pooler)
    (8192, 4096): ((2, 8, 4), 0, 0),  # post_expert_proj (unpooler): cuBLAS
    (1024, 4096): ((1, 16, 4), 8, 0),  # the unpooler's rank slice (gemm_local, m <= 8)
}
_POOLER = (4096, 8192)  # its geometry can be switched by env (_gemv_geometry), the per-output sum order is kept
_GEMV_TOKEN_TILES = (8, 16)  # padded token counts of the compiled GEMV kernels
_WGMMA_STAGES = 8
_ALIGN = 16


def _gemv_tokens(m: int) -> int:
    return next(t for t in _GEMV_TOKEN_TILES if m <= t)


def _gemv_geometry(n: int, k: int) -> tuple:
    """The table's GEMV geometry, or for the pooler the one the env selects now.

    Only the weight tiles per warp and the steps in flight change, never the warps splitting K: every output keeps the
    same k slices and the same order of adds, so the bits are the same.
    """
    rt, wk, depth = _ROUTES[(n, k)][0]
    if (n, k) == _POOLER:
        from sglang.srt.environ import envs

        # (1, 8, 4) alone spills 16 B (ptxas picks 64 registers); (1, 8, 8) and (2, 8, 8) do not
        if envs.SGLANG_MUSE_SPARK_POOLER_GEMV_WIDE.get():
            rt, depth = 1, 8
        elif envs.SGLANG_MUSE_SPARK_POOLER_GEMV_DEPTH8.get():
            depth = 8
    return rt, wk, depth


def route(m: int, n: int, k: int) -> Optional[str]:
    """``"gemv"``, ``"wgmma"`` or ``None`` (use cuBLAS)."""
    entry = _ROUTES.get((n, k))
    if entry is None or m < 1:
        return None
    if m <= entry[1]:
        return "gemv"
    return "wgmma" if m <= entry[2] else None


def use_dense_proj(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``x @ weight.T`` (bias-free) is one of the table's cases and the operands fit the kernels."""
    if weight.dim() != 2 or x.shape[-1] != weight.shape[1]:
        return False
    m = x.numel() // x.shape[-1]
    return (
        route(m, weight.shape[0], weight.shape[1]) is not None
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % _ALIGN == 0
        and weight.data_ptr() % _ALIGN == 0
    )


def dense_proj(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for a case ``use_dense_proj`` accepted; ``x`` is ``[m, K]``."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if route(m, n, k) == "gemv":
        _compiled(("gemv", k, *_gemv_geometry(n, k), _gemv_tokens(m)))(x, weight, out)
    else:
        _compiled(("wgmma",))(x, weight, out)
    return out


@cache
def _jit_cache():
    from sglang.kernels.jit.cute_aot_cache import get_jit_cache

    here = Path(__file__).parent
    sources = tuple(
        str(here / f"muse_spark_dense_{name}_cutedsl.py") for name in ("gemv", "wgmma")
    )
    return get_jit_cache("muse_spark_dense_proj", source_paths=sources, enable_tvm_ffi=True)


@cache
def _compiled(kind: tuple):
    from sglang.kernels.jit.utils import is_arch_support_pdl

    use_pdl = is_arch_support_pdl()
    try:
        jit_cache = _jit_cache()
        key = (*kind, use_pdl)
        if key not in jit_cache:
            jit_cache[key] = build(kind, use_pdl)
        return jit_cache[key]
    except Exception as error:  # a broken persistent cache must not cost the kernel
        logger.warning("dense projection %s: persistent JIT cache unavailable (%s); compiling in process", kind, error)
        return build(kind, use_pdl)


def build(kind: tuple, use_pdl: bool):
    """Compile one kernel variant for sm_90a with fake tensors (no CUDA context needed)."""
    import cutlass
    import cutlass.cute as cute

    def fake(*shape, align):
        return cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, shape, stride_order=(1, 0), assumed_align=align
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    out = fake(cute.sym_int(), cute.sym_int(), align=4)
    if kind[0] == "gemv":
        from sglang.kernels.ops.gemm.muse_spark_dense_gemv_cutedsl import DenseGemv

        _, k, rt, wk, depth, tokens = kind
        kernel = DenseGemv(k, wk, depth, rt, tokens // 8, use_pdl)
        x = fake(cute.sym_int(), k, align=_ALIGN)
        w = fake(cute.sym_int(), k, align=_ALIGN)
    else:
        from sglang.kernels.ops.gemm.muse_spark_dense_wgmma_cutedsl import DenseWgmma

        kernel = DenseWgmma(_WGMMA_STAGES, use_pdl)
        x = fake(cute.sym_int(), cute.sym_int(divisibility=64), align=_ALIGN)
        w = fake(cute.sym_int(divisibility=64), cute.sym_int(divisibility=64), align=_ALIGN)
    return cute.compile(kernel, x, w, out, stream, options="--enable-tvm-ffi")


def warm(weights: Iterable[torch.Tensor]) -> int:
    """Compile and run once every kernel the table can pick for these weights (one tensor per shape is enough).

    Runs on the current stream with zero inputs; the caller synchronizes. Returns the number of launches.
    """
    launches = 0
    for weight in weights:
        entry = _ROUTES.get(tuple(weight.shape))
        if entry is None:
            continue
        probes = [t for t in _GEMV_TOKEN_TILES if entry[1] >= t] + ([entry[2]] if entry[2] > entry[1] else [])
        for m in probes:
            x = torch.zeros((m, weight.shape[1]), dtype=torch.bfloat16, device=weight.device)
            if use_dense_proj(x, weight):
                dense_proj(x, weight)
                launches += 1
    return launches
