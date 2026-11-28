"""Grouped NVFP4 or BF16 MoE GEMMs for prefill-size batches on SM90; see ``nvfp4_moe_wgmma.cuh``."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_TILE_COLS = 256


def nvfp4_moe_wgmma_supported(*, hidden_size: int, intermediate_size: int) -> bool:
    # Gate/up jobs pair 128 gate columns with the matching 128 up columns.
    return hidden_size % _TILE_COLS == 0 and intermediate_size % (_TILE_COLS // 2) == 0


def nvfp4_moe_wgmma_block_m(num_tokens: int) -> int:
    """Routes per block: the block size to sort routes into with ``moe_align_block_size``."""
    return 128 if num_tokens >= 1280 else 64


def _stages(block_m: int, bf16: bool) -> int:
    if bf16:
        # All that fit the shared memory.
        return 3 if block_m == 128 else 4
    return 5 if block_m == 128 else 8


@cache_once
def _jit_module(
    w_cols: int,
    size_k: int,
    gate_up: bool,
    block_m: int,
    stages: int,
    bf16: bool,
) -> Module:
    args = make_cpp_args(w_cols, size_k, block_m, stages, gate_up, bf16)
    return load_jit(
        "nvfp4_moe_wgmma",
        *args,
        cuda_files=["gemm/marlin_moe/nvfp4_moe_wgmma.cuh"],
        cuda_wrappers=[
            ("run", f"Nvfp4MoeWgmma<{args}>::run"),
            ("gather", f"Nvfp4MoeWgmma<{args}>::gather"),
        ],
        # The SiLU epilogue must build under silu_and_mul's fast-math flags to match.
        extra_cuda_cflags=get_activation_cuda_cflags(),
        extra_dependencies=["cutlass"],
    )


def nvfp4_moe_wgmma_load(
    *, hidden_size: int, intermediate_size: int, bf16: bool = False
) -> None:
    """Compile and load the kernels of every batch size; must run before graph capture."""
    for block_m in (64, 128):
        stages = _stages(block_m, bf16)
        _jit_module(2 * intermediate_size, hidden_size, True, block_m, stages, bf16)
        _jit_module(hidden_size, intermediate_size, False, block_m, stages, bf16)


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache_once
def _no_owner_rows(device_index: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.int64, device=f"cuda:{device_index}")


def nvfp4_moe_wgmma_experts(
    hidden_states: torch.Tensor,
    *,
    top_k: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    experts: tuple[torch.Tensor, ...],
    intermediate_size: int,
) -> torch.Tensor:
    """Per-route outputs ``[num_tokens, top_k, hidden]`` as the NVFP4 Marlin path; other ranks' rows hold no result."""
    num_tokens, hidden_size = hidden_states.shape
    out = nvfp4_moe_wgmma_experts_to_owners(
        hidden_states,
        owner_rows=_no_owner_rows(hidden_states.device.index),
        rows_per_owner=0,
        receive_rows=None,
        top_k=top_k,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_padded=num_padded,
        experts=experts,
        intermediate_size=intermediate_size,
    )
    return out.view(num_tokens, top_k, hidden_size)


def nvfp4_moe_wgmma_experts_to_owners(
    hidden_states: torch.Tensor,
    *,
    owner_rows: torch.Tensor,
    rows_per_owner: int,
    receive_rows: Optional[torch.Tensor],
    top_k: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_padded: torch.Tensor,
    experts: tuple[torch.Tensor, ...],
    intermediate_size: int,
    landed: Optional[tuple[torch.cuda.Stream, int, int]] = None,
    wait_rows: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    """``nvfp4_moe_wgmma_experts`` with each route written to ``owner_rows[r]``; ``landed`` rows sort before ``wait_rows``."""
    num_tokens, hidden_size = hidden_states.shape
    bf16 = len(experts) == 2
    if bf16:
        # No scales: each weight stands in for the two tensors the kernel does not read.
        experts = experts[:1] * 3 + experts[1:] * 3
    num_routes = num_tokens * top_k
    block_m = nvfp4_moe_wgmma_block_m(num_tokens)
    stages = _stages(block_m, bf16)
    num_ctas = _num_sms(hidden_states.device.index)
    # One size at multiples of 512 tokens: the allocator cannot hand a freed BF16 block to larger NVFP4 requests.
    rows = -(-sorted_ids.numel() // 4096) * 4096

    gate_up_gemm = _jit_module(
        2 * intermediate_size, hidden_size, True, block_m, stages, bf16
    )
    a_sorted = hidden_states.new_empty(rows, hidden_size)
    gather = functools.partial(
        gate_up_gemm.gather,
        hidden_states.contiguous(),
        a_sorted,
        sorted_ids,
        num_padded,
        num_routes,
        top_k,
        # Blocks per SM; measured on H200 at 20,480 tokens.
        16 * num_ctas,
    )
    lo = hi = wraps = 0
    if landed is not None:
        # Read in place, in two parts: a copy made above would hold the rows that had not landed.
        assert rows_per_owner and wait_rows and hidden_states.is_contiguous()
        stream, lo, count = landed
        hi, all_rows = lo + count, rows_per_owner * owner_rows.numel()
        wraps = int(hi > all_rows)
        if wraps:
            lo, hi = hi - all_rows, lo
        torch.cuda.current_stream().wait_stream(stream)
        gather(lo, hi, 1 - wraps)
    if wait_rows is not None:
        wait_rows()
    gather(lo, hi, wraps)
    # silu(gate) * up per sorted route row; padding rows may stay unwritten.
    intermediate = hidden_states.new_empty(rows, intermediate_size)
    gate_up_gemm.run(
        a_sorted,
        intermediate,
        *experts[:3],
        sorted_ids,
        expert_ids,
        num_padded,
        num_routes,
        num_ctas,
        _no_owner_rows(hidden_states.device.index),
        0,
        top_k,
        *experts[:3],
        -1,
    )
    if receive_rows is None:
        # moe_align_block_size sizes its ids for every route: the sorted rows cover the routes.
        receive_rows = a_sorted[:num_routes]
    _jit_module(hidden_size, intermediate_size, False, block_m, stages, bf16).run(
        intermediate,
        receive_rows,
        *experts[3:],
        sorted_ids,
        expert_ids,
        num_padded,
        num_routes,
        num_ctas,
        owner_rows,
        rows_per_owner,
        top_k,
        *experts[3:],
        -1,
    )
    return receive_rows
