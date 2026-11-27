"""Pinned cuBLASLt plans for decode-sized BF16 GEMMs on Hopper (part of ``--bf16-gemm-backend skinny``).

For the GEMMs of a decode or speculative-verify step with 32 .. 256 tokens (fewer tokens go to the skinny kernel,
skinny_bf16_gemm.py), cuBLAS's own heuristic often does not pick the fastest configuration cuBLASLt offers. A plan
table maps a weight shape (N, K) and a token count M to one cuBLASLt configuration (algorithm, tile, stages,
split-K, reduction, swizzle, custom option, inner shape, cluster shape). The table is one JSON file per device name under ``configs/cublaslt_bf16/``, made by an
offline search that timed every candidate the way serving runs it (CUDA-graph replay, cold L2); a plan is kept only
where it beat ``F.linear`` by >= 3% in two independent timing runs. The file records the cuBLASLt version it was
searched with.

A plan is used only when the table has this exact (M, N, K), the runtime cuBLASLt version matches the table's,
``cublasLtMatmulAlgoCheck`` accepts the configuration on this device, and x, W and the output are contiguous BF16
with 256-byte aligned pointers (as in the search). Everything else runs ``F.linear``.

Numerics: weights as stored ([N, K], no copy), BF16 inputs and output, FP32 compute and scale (CUBLAS_COMPUTE_32F).
Split-K plans must reduce in FP32 (CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE): the loader drops any other reduction
scheme, so no partial sum is rounded below FP32.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "cublaslt_bf16")
_REDUCTION_NONE, _REDUCTION_COMPUTE_TYPE = 0, 2  # cublasLtReductionScheme_t values
_WORKSPACE_BYTES = 16 << 20  # per (device, stream); split-K plans in the H200 table need up to about 5 MiB
_ALIGN = 256

_plans: Dict[int, Dict[Tuple[int, int, int], torch.Tensor]] = {}  # device -> (m, n, k) -> config (CPU int64 [9])
_usable: Dict[Tuple[int, int, int, int], int] = {}  # (device, m, n, k) -> workspace bytes, or -1 if rejected
_workspaces: Dict[Tuple[int, int], torch.Tensor] = {}  # (device, stream) -> workspace


@cache_once
def _module():
    return load_jit(
        "cublaslt_bf16",
        cuda_files=["gemm/cublaslt_bf16.cuh"],
        cuda_wrappers=[
            ("run", "sglang::cublaslt_bf16::run"),
            ("check", "sglang::cublaslt_bf16::check"),
            ("version", "sglang::cublaslt_bf16::version"),
        ],
        extra_ldflags=["-lcublasLt"],
    )


def _table_path(device_name: str) -> str:
    return os.path.join(_CONFIG_DIR, device_name.replace(" ", "_") + ".json")


def _load_plans(device: int) -> Dict[Tuple[int, int, int], torch.Tensor]:
    plans = _plans.get(device)
    if plans is not None:
        return plans
    plans = {}
    path = _table_path(torch.cuda.get_device_name(device))
    runtime = None
    if os.path.exists(path):
        try:
            runtime = int(_module().version())
        except Exception as e:  # e.g. no cuBLASLt to link against: stay on cuBLAS
            logger.warning("cuBLASLt BF16 GEMM plans disabled: %s", e)
    if runtime is not None:
        with open(path) as f:
            table = json.load(f)
        if int(table["cublaslt_version"]) != runtime:
            logger.warning(
                "cuBLASLt plan table %s was searched with cuBLASLt %s, runtime is %s: not used.",
                path,
                table["cublaslt_version"],
                runtime,
            )
        else:
            for nk, by_m in table["plans"].items():
                n, k = (int(v) for v in nk.split(","))
                for m, cfg in by_m.items():
                    if len(cfg) != 9:
                        continue
                    split_k, reduction = int(cfg[3]), int(cfg[4])
                    if reduction != (_REDUCTION_COMPUTE_TYPE if split_k > 1 else _REDUCTION_NONE):
                        continue  # partial sums must stay FP32
                    plans[(int(m), n, k)] = torch.tensor(cfg, dtype=torch.int64)
            logger.info("Loaded %d cuBLASLt BF16 GEMM plans from %s", len(plans), path)
    _plans[device] = plans
    return plans


def _workspace(device: int, need: int) -> Optional[torch.Tensor]:
    stream = torch.cuda.current_stream(device).cuda_stream
    ws = _workspaces.get((device, stream))
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never allocate inside a capture; the eager warm-up on this stream allocates it
        ws = torch.empty(max(_WORKSPACE_BYTES, need), dtype=torch.uint8, device=device)
        _workspaces[(device, stream)] = ws
    return ws if ws.numel() >= need else None


def use_cublaslt_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether out = x @ weight^T has a usable pinned plan (see the module docstring)."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if not (x.is_contiguous() and weight.is_contiguous()):
        return False
    if x.data_ptr() % _ALIGN or weight.data_ptr() % _ALIGN:
        return False
    device = x.device.index
    m, k = x.shape
    n = weight.shape[0]
    key = (device, m, n, k)
    need = _usable.get(key)
    if need is None:
        cfg = _load_plans(device).get((m, n, k))
        need = -1 if cfg is None else int(_module().check(device, m, n, k, cfg))
        _usable[key] = need
    return need >= 0


def cublaslt_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """out [M, N] = x [M, K] @ weight [N, K]^T with the pinned plan; F.linear if it cannot run here."""
    device = x.device.index
    m, k = x.shape
    n = weight.shape[0]
    need = _usable.get((device, m, n, k), -1)
    ws = _workspace(device, need) if need >= 0 else None
    if ws is None:
        return torch.nn.functional.linear(x, weight)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _module().run(x, weight, out, ws, _plans[device][(m, n, k)])
    return out
