"""SM90 NVFP4 W4A16 grouped MoE experts (``csrc/muse_spark/moe_w4a16.cuh``).

Marlin's two expert GEMMs and the SiLU between them, for one EP rank, on ``muse_spark_w4a16_units`` weights.
Same operand values and rounding points as Marlin and ``silu_and_mul``; only the FP32 summation order differs,
fixed per output on each side of _LONG_CHAIN_MIN_TOKENS (batch-invariant there; Marlin's is not).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.moe.muse_spark_w4a16_units import UNIT_K

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Kernel limits (moe_w4a16.cuh): one scatter thread per local expert (and 8 bits in a work item); the scatter copies
# a hidden row as 256 threads x 16 B chunks; rows per GEMM group (the widest wgmma N), per-expert row padding, ctl words.
_MAX_LOCAL_EXPERTS = 256
_HIDDEN_MULTIPLE = 2048
_GROUP_ROWS = 64
_ROW_ALIGN = 8
_CTL_INTS = 24
# The wgmma N step: every group but an expert's last holds at least this many rows, whatever the call's group size.
_MIN_GROUP_ROWS = 16
# Units (128 K each) per tensor-core accumulator chain, chosen per call (_chain_units): the longest chain whose error
# against an FP64 reference with the same rounding points stays at or below Marlin's at that call size, enforced by
# test_muse_spark_w4a16.py::test_accuracy_at_least_marlins: 2 units, or 4 from 1,024 tokens, where pair groups start
# (kPairMinTokens in moe_w4a16.cuh) and Marlin's own accumulators span 1,024-2,048 K.
_CHAIN_UNITS = 2
_LONG_CHAIN_UNITS = 4
_LONG_CHAIN_MIN_TOKENS = 1024


def w4a16_experts_unsupported_reason(
    *, num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> str | None:
    """Why the kernels cannot run on this GPU with these expert shapes, or None when they can."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "an SM90 GPU is required"
    if not 0 < num_local_experts <= _MAX_LOCAL_EXPERTS:
        return f"1 to {_MAX_LOCAL_EXPERTS} local experts are supported (got {num_local_experts})"
    if hidden_size % _HIDDEN_MULTIPLE != 0:
        return f"the hidden size must be divisible by {_HIDDEN_MULTIPLE} (got {hidden_size})"
    # Both GEMMs' K must be a whole number of accumulator chains (_CHAIN_UNITS * UNIT_K wide).
    if intermediate_size % (_CHAIN_UNITS * UNIT_K) != 0:
        return f"the intermediate size must be divisible by {_CHAIN_UNITS * UNIT_K} (got {intermediate_size})"
    if top_k <= 0:
        return f"top_k must be positive (got {top_k})"
    return None


def w4a16_experts_supported(
    *, num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    reason = w4a16_experts_unsupported_reason(
        num_local_experts=num_local_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
    )
    return reason is None


def _chain_units(num_tokens: int, intermediate_size: int) -> int:
    """A call's chain length: _LONG_CHAIN_UNITS from _LONG_CHAIN_MIN_TOKENS tokens when it divides both GEMMs' K
    (the hidden size always does), else _CHAIN_UNITS."""
    long_ok = intermediate_size % (_LONG_CHAIN_UNITS * UNIT_K) == 0
    if long_ok and num_tokens >= _LONG_CHAIN_MIN_TOKENS:
        return _LONG_CHAIN_UNITS
    return _CHAIN_UNITS


@cache_once
def _jit_module(
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    second_table: bool = False,
    chain_units: int = _CHAIN_UNITS,
) -> Module:
    # second_table builds a separate module (EP work stealing's staged experts); the default one is unchanged.
    args = make_cpp_args(
        hidden_size,
        intermediate_size,
        top_k,
        chain_units,
        *([True] if second_table else []),
    )
    kernel = f"muse_spark::w4a16::MoeW4A16Kernel<{args}>"
    gemms = (
        ("gemms_second", f"{kernel}::gemms_second")
        if second_table
        else ("gemms", f"{kernel}::gemms")
    )
    return load_jit(
        "muse_spark_moe_w4a16",
        *args,
        cuda_files=["muse_spark/moe_w4a16.cuh"],
        cuda_wrappers=[
            ("route", f"{kernel}::route"),
            gemms,
            ("silu_mul_rows", f"{kernel}::silu_mul_rows"),
        ],
        extra_dependencies=["cutlass"],
    )


def prepare_w4a16_experts(
    *, hidden_size: int, intermediate_size: int, top_k: int, second_table: bool = False
) -> None:
    """Build the kernel (``second_table``: the build that also reads ``second``); run before CUDA graph capture."""
    # A second table is only passed at EP work stealing's sizes, all from _LONG_CHAIN_MIN_TOKENS on (checked in
    # init_ep_steal).
    long_chain = _chain_units(_LONG_CHAIN_MIN_TOKENS, intermediate_size)
    chains = {long_chain} if second_table else {_CHAIN_UNITS, long_chain}
    for chain_units in sorted(chains):
        _jit_module(hidden_size, intermediate_size, top_k, second_table, chain_units)


def w4a16_expert_outputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w13_units: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_units: torch.Tensor,
    w2_scale: torch.Tensor,
    local_expert_offset: int,
    second: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert outputs ``[num_tokens * top_k, hidden]`` (BF16) of this rank's routes (non-local rows left
    unwritten, as Marlin's under EP), and each route's local expert id ``[num_tokens, top_k]`` (int32, -1 when
    remote). ``second`` (w13_units, w13_scale, w2_units, w2_scale of more experts) serves ids from num_local on.
    """
    num_tokens, hidden = hidden_states.shape
    top_k = topk_ids.shape[1]
    inter = w2_units.shape[2] * UNIT_K
    num_routes = num_tokens * top_k
    device = hidden_states.device
    out = torch.empty((num_routes, hidden), dtype=torch.bfloat16, device=device)
    local_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    if num_tokens == 0:
        return out, local_ids
    num_local = w13_units.shape[0] + (
        0 if second is None else second["w13_units"].shape[0]
    )
    # Worst case every route is local: rows padded per expert, plus one group of bulk-copy over-read.
    rows_cap = num_routes + num_local * _ROW_ALIGN + _GROUP_ROWS
    max_groups = num_routes // _MIN_GROUP_ROWS + num_local + 1
    row_route = torch.empty((rows_cap,), dtype=torch.int32, device=device)
    groups = torch.empty((max_groups, 4), dtype=torch.int32, device=device)
    done = torch.empty((max_groups,), dtype=torch.int32, device=device)
    ctl = torch.empty((_CTL_INTS,), dtype=torch.int32, device=device)
    rank = torch.empty((num_routes,), dtype=torch.int32, device=device)
    counts = torch.empty((_MAX_LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    xs = torch.empty((hidden // 64, rows_cap, 64), dtype=torch.bfloat16, device=device)
    inter_act = torch.empty(
        (inter // 64, rows_cap, 64), dtype=torch.bfloat16, device=device
    )
    chain_units = _chain_units(num_tokens, inter)
    module = _jit_module(hidden, inter, top_k, second is not None, chain_units)
    module.route(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        local_ids.view(-1),
        counts,
        rank,
        xs,
        row_route,
        groups,
        ctl,
        done,
        local_expert_offset,
        num_local,
    )
    gemms = module.gemms if second is None else module.gemms_second
    tables = (
        []
        if second is None
        else [second[k] for k in ("w13_units", "w2_units", "w13_scale", "w2_scale")]
    )
    gemms(
        w13_units,
        w2_units,
        w13_scale,
        w2_scale,
        *tables,
        xs,
        inter_act,
        row_route,
        groups,
        ctl,
        done,
        out,
    )
    return out, local_ids


__all__ = [
    "prepare_w4a16_experts",
    "w4a16_expert_outputs",
    "w4a16_experts_supported",
    "w4a16_experts_unsupported_reason",
]
