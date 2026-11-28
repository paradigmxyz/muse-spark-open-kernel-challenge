"""Small-M weight-streaming GEMM for Hopper (H200 M=8, 8 MiB weights: 5 us vs cuBLAS 8-10)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_M = 16
# cuBLAS streams larger weights at 2.4+ TB/s, as fast as this kernel (H200).
_MAX_WEIGHT_BYTES = 16 << 20
_WARPS = 8
# K per warp weight-load batch (4 x 16 B per lane).
_BATCH_K = {torch.bfloat16: 128, torch.float32: 64}
_CPP_TYPE = {torch.bfloat16: "__nv_bfloat16", torch.float32: "float"}
_TYPE_TAG = {torch.bfloat16: "bf16", torch.float32: "fp32"}


@cache_once
def _jit_module(dtype: torch.dtype) -> Module:
    name = f"hopper_skinny_gemm::HopperSkinnyGemm<{_CPP_TYPE[dtype]}>"
    return load_jit(
        "hopper_skinny_gemm",
        _TYPE_TAG[dtype],
        cuda_files=["gemm/hopper_skinny_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::{name}::run")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _device_limits(device_index: int) -> Tuple[int, int]:
    """(SM count, opt-in shared memory per block in bytes)."""
    props = torch.cuda.get_device_properties(device_index)
    return props.multi_processor_count, props.shared_memory_per_block_optin


def _smem_bytes(m: int, k_cta: int, dtype: torch.dtype) -> int:
    """smem_bytes() of the .cuh."""
    rows = 8 * ((m + 7) // 8)
    return (
        rows * (k_cta + 16 // dtype.itemsize) * dtype.itemsize
        + 2 * _WARPS * rows * 64
        + 40
    )


@cache_once
def _launch_config(
    n: int, k: int, dtype: torch.dtype, num_sms: int
) -> Optional[Tuple[int, int]]:
    """(warps_n, num_splits) filling every SM (measured on H200), or None."""
    for warps_n in (4, 2, 1):
        if n % (16 * warps_n):
            continue
        warp_k = (_WARPS // warps_n) * _BATCH_K[dtype]
        splits = next((s for s in (8, 4, 2, 1) if k % (s * warp_k) == 0), None)
        if splits is not None and 10 * (n // (16 * warps_n)) * splits >= 9 * num_sms:
            return warps_n, splits
    return None


def hopper_skinny_gemm_config(
    m: int, n: int, k: int, dtype: torch.dtype, device: torch.device
) -> Optional[Tuple[int, int]]:
    """The launch config if ``x[m, k] @ w[n, k]^T`` should run here, else None."""
    if dtype not in _BATCH_K or not 1 <= m <= MAX_M:
        return None
    if n * k * dtype.itemsize >= _MAX_WEIGHT_BYTES:
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    num_sms, smem_limit = _device_limits(index)
    config = _launch_config(n, k, dtype, num_sms)
    # One CTA per SM, so a cluster fits whenever a CTA's shared memory does.
    if config is None or _smem_bytes(m, k // config[1], dtype) > smem_limit:
        return None
    return config


def hopper_skinny_gemm_operands_config(
    x: torch.Tensor, w: torch.Tensor
) -> Optional[Tuple[int, int]]:
    """The config for contiguous, 16-byte aligned, same-dtype ``x``, ``w``; else None."""
    if not (
        x.dtype == w.dtype
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    ):
        return None
    m = x.numel() // x.shape[-1]
    return hopper_skinny_gemm_config(m, w.shape[0], w.shape[1], x.dtype, x.device)


def hopper_skinny_gemm(
    x: torch.Tensor, w: torch.Tensor, config: Tuple[int, int]
) -> torch.Tensor:
    """``x[M, K] @ w[N, K]^T``, input dtype, FP32 as TF32; operands as the config checked."""
    out = x.new_empty((x.shape[0], w.shape[0]))
    warps_n, num_splits = config
    _jit_module(x.dtype).run(x, w, out, warps_n, num_splits)
    return out
