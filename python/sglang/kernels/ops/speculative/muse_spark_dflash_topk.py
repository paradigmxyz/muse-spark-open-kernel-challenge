# SPDX-License-Identifier: Apache-2.0
"""Hopper NVLS PullPlane multicast top-k gather & speculative decision broadcast."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_VAL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SUPPORTED_ID_DTYPES = (torch.int32, torch.int64)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_dflash_topk",
        cuda_files=["muse_spark/dflash_topk_gather.cuh"],
        cuda_wrappers=[
            ("topk_gather", "MuseSparkDFlashTopk::topk_gather"),
            ("broadcast_pair", "MuseSparkDFlashTopk::broadcast_pair"),
            (
                "broadcast_commit_accept",
                "MuseSparkDFlashTopk::broadcast_commit_accept",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _resolve_multicast_pull_comm(tp_group: Any, req_bytes: int) -> Optional[Any]:
    if tp_group is None:
        return None
    ca_comm = getattr(tp_group, "ca_comm", None)
    if ca_comm is None or getattr(ca_comm, "disabled", True):
        return None
    if not (
        getattr(ca_comm, "pull_enabled", False)
        and getattr(ca_comm, "has_multicast", False)
    ):
        return None
    world_size = int(getattr(ca_comm, "world_size", 0))
    if world_size not in (4, 8):
        return None
    max_pull = int(getattr(ca_comm, "max_pull_size", 0))
    if req_bytes <= 0 or req_bytes > max_pull:
        return None
    cfg = getattr(ca_comm, "config", None)
    if cfg is not None and int(getattr(cfg, "num_pull_blocks", 0)) <= 0:
        return None
    return getattr(ca_comm, "obj", None)


def try_pull_topk_gather(
    vals: torch.Tensor,
    local_ids: torch.Tensor,
    k: int,
    *,
    col_offset: int,
    tp_group: Any,
    output_multiplier: float = 1.0,
    softcap: Optional[float] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Gather `[N, k]` local top-k across TP via NVLS PullPlane and select global top-k.

    Returns `(out_ids: int64 [N, k], out_vals: float32 [N, k])`, or `None` if ineligible.
    """
    if (
        not vals.is_cuda
        or not local_ids.is_cuda
        or vals.ndim != 2
        or local_ids.shape != vals.shape
        or vals.dtype not in _SUPPORTED_VAL_DTYPES
        or local_ids.dtype not in _SUPPORTED_ID_DTYPES
    ):
        return None
    num_rows, width = vals.shape
    k = int(k)
    if width != k or not (1 <= k <= 256):
        return None
    if num_rows == 0:
        return (
            torch.empty((0, k), dtype=torch.int64, device=vals.device),
            torch.empty((0, k), dtype=torch.float32, device=vals.device),
        )
    if torch.cuda.get_device_capability(vals.device) != (9, 0):
        return None
    if float(output_multiplier) <= 0.0 or (
        softcap is not None and float(softcap) <= 0.0
    ):
        return None
    world_size = int(getattr(tp_group, "world_size", 0))
    k_pad = (k + 1) & ~1
    total_cands = world_size * k_pad
    if total_cands > 2048:
        return None
    req_bytes = num_rows * total_cands * 8
    comm_obj = _resolve_multicast_pull_comm(tp_group, req_bytes)
    if comm_obj is None:
        return None

    vals_c = vals if vals.is_contiguous() else vals.contiguous()
    ids_c = local_ids if local_ids.is_contiguous() else local_ids.contiguous()
    out_ids = torch.empty((num_rows, k), dtype=torch.int64, device=vals.device)
    out_vals = torch.empty((num_rows, k), dtype=torch.float32, device=vals.device)

    apply_mul = float(output_multiplier) != 1.0
    apply_softcap = softcap is not None and float(softcap) > 0.0
    softcap_val = float(softcap) if apply_softcap else 0.0

    _jit_module().topk_gather(
        vals_c,
        ids_c,
        out_ids,
        out_vals,
        int(col_offset),
        bool(apply_mul),
        float(output_multiplier),
        bool(apply_softcap),
        float(softcap_val),
        comm_obj,
    )
    return out_ids, out_vals


def try_pull_broadcast_accept_bonus(
    accept_len: torch.Tensor,
    bonus: torch.Tensor,
    tp_group: Any,
) -> bool:
    """Broadcast `(accept_len [bs] int32, bonus [bs] int64)` from rank 0 via PullPlane."""
    if (
        not accept_len.is_cuda
        or not bonus.is_cuda
        or accept_len.ndim != 1
        or bonus.shape != accept_len.shape
        or accept_len.dtype != torch.int32
        or bonus.dtype != torch.int64
        or not accept_len.is_contiguous()
        or not bonus.is_contiguous()
    ):
        return False
    bs = int(accept_len.shape[0])
    if bs <= 0:
        return True
    if bs > 4096 or torch.cuda.get_device_capability(accept_len.device) != (9, 0):
        return False
    comm_obj = _resolve_multicast_pull_comm(tp_group, bs * 16)
    if comm_obj is None:
        return False
    _jit_module().broadcast_pair(accept_len, bonus, comm_obj)
    return True


def try_pull_broadcast_commit_accept(
    accept_len: torch.Tensor,
    bonus: torch.Tensor,
    candidates: torch.Tensor,
    prefix_lens: torch.Tensor,
    commit_lens_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    new_seq_lens_out: torch.Tensor,
    tp_group: Any,
) -> bool:
    """Broadcast `(accept_len, bonus)` from rank 0 and materialize committed outputs."""
    if (
        not accept_len.is_cuda
        or not bonus.is_cuda
        or not candidates.is_cuda
        or not prefix_lens.is_cuda
        or accept_len.ndim != 1
        or bonus.shape != accept_len.shape
        or prefix_lens.shape != accept_len.shape
        or commit_lens_out.shape != accept_len.shape
        or new_seq_lens_out.shape != accept_len.shape
        or candidates.ndim != 2
        or candidates.shape[0] != accept_len.shape[0]
        or out_tokens_out.shape != candidates.shape
        or accept_len.dtype != torch.int32
        or bonus.dtype != torch.int64
        or candidates.dtype != torch.int64
        or prefix_lens.dtype not in _SUPPORTED_ID_DTYPES
        or commit_lens_out.dtype != torch.int32
        or out_tokens_out.dtype != torch.int64
        or new_seq_lens_out.dtype != torch.int64
        or not accept_len.is_contiguous()
        or not bonus.is_contiguous()
        or not candidates.is_contiguous()
        or not commit_lens_out.is_contiguous()
        or not out_tokens_out.is_contiguous()
        or not new_seq_lens_out.is_contiguous()
    ):
        return False
    bs, block_size = candidates.shape
    if bs <= 0 or block_size <= 0:
        return True
    if bs > 4096 or torch.cuda.get_device_capability(accept_len.device) != (9, 0):
        return False
    comm_obj = _resolve_multicast_pull_comm(tp_group, int(bs) * 16)
    if comm_obj is None:
        return False
    _jit_module().broadcast_commit_accept(
        accept_len,
        bonus,
        candidates,
        prefix_lens,
        commit_lens_out,
        out_tokens_out,
        new_seq_lens_out,
        comm_obj,
    )
    return True
