from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from sgl_kernel.scalar_type import ScalarType
    from tvm_ffi.module import Module

# Constants matching device::marlin_moe:: in marlin.cuh
_MAX_THREAD_N = 256


@cache_once
def _jit_moe_wna16_marlin_module(
    dtype: torch.dtype,
    is_ep: bool,
    has_bias: bool,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
    packed_fp4_bits: bool = False,
) -> Module:
    args = make_cpp_args(
        dtype,
        is_ep,
        has_bias,
        expert_ids_are_sorted,
        zero_inactive_output,
        has_inactive_prefix_count,
        packed_fp4_bits,
    )
    return load_jit(
        "moe_wna16_marlin",
        *args,
        cuda_files=["gemm/marlin_moe/moe_wna16_marlin.cuh"],
        cuda_wrappers=[
            (
                "moe_wna16_marlin_gemm",
                f"moe_wna16_marlin_gemm<{args}>",
            ),
            ("fp4_bit_layout_supported", "marlin_fp4_bit_layout_supported"),
        ],
    )


@cache_once
def marlin_fp4_bit_layout_supported(device_index: int) -> bool:
    with torch.cuda.device(device_index):
        return _jit_moe_wna16_marlin_module(
            torch.bfloat16, True, False, True, False, False, True
        ).fp4_bit_layout_supported()


def _or_empty(
    t: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return t if t is not None else torch.empty(0, device=device, dtype=dtype)


@debug_kernel_api
def moe_wna16_marlin_gemm(
    a: torch.Tensor,
    c_or_none: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias_or_none: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    global_scale_or_none: Optional[torch.Tensor],
    b_zeros_or_none: Optional[torch.Tensor],
    g_idx_or_none: Optional[torch.Tensor],
    perm_or_none: Optional[torch.Tensor],
    workspace: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    is_ep: bool,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
    packed_fp4_bits: bool = False,
) -> torch.Tensor:
    """Project routes, preserving inactive rows in a caller-provided output.

    Inactive rows are zero when this function allocates the output. With
    ``zero_inactive_output=True``, the GEMM also zeros caller-owned rows present
    in inactive routing blocks; omitted routes remain untouched.
    ``expert_ids_are_sorted`` certifies ascending block expert IDs within the
    padded token count, with any -1 blocks first. Unused tail entries are ignored.
    Leave it false after remapping that can produce scattered inactive blocks.
    Sorted EP IDs must be mapped to local IDs before alignment.
    ``has_inactive_prefix_count`` additionally certifies that a supporting
    producer wrote an aligned int32 pair ``[padded_tokens, inactive_blocks]``
    for these tables and this block size. It is ignored outside sorted non-EP.
    ``packed_fp4_bits`` requires the exact lossless layout from
    ``repack_marlin_fp4_bits`` and its preparation-time resource check.
    """
    if packed_fp4_bits and (
        a.dtype != torch.bfloat16 or not is_ep or b_bias_or_none is not None
        or c_or_none is None or zero_inactive_output or has_inactive_prefix_count
        or g_idx_or_none is not None or b_zeros_or_none is not None
    ):
        raise ValueError("Packed FP4 bits require BF16 EP with caller-owned output and no bias/act-order/zeros")
    device = a.device

    # Allocate output if not provided
    if c_or_none is not None:
        c = c_or_none
    else:
        c = torch.zeros((size_m * top_k, size_n), dtype=a.dtype, device=device)

    # Early return for zero-size M
    if size_m == 0:
        return c

    # Determine activation ordering
    has_act_order = (
        g_idx_or_none is not None
        and perm_or_none is not None
        and g_idx_or_none.numel() > 0
        and perm_or_none.numel() > 0
        and g_idx_or_none.size(-1) > 0
        and perm_or_none.size(-1) > 0
    )

    # Determine has_zp
    has_zp = b_zeros_or_none is not None and b_zeros_or_none.numel() > 0

    # Determine has_bias
    has_bias = b_bias_or_none is not None

    # Derive num_groups and group_size from b_scales
    num_groups = b_scales.size(1)
    if has_act_order:
        if is_k_full:
            group_size = size_k // num_groups
        else:
            group_size = 0
    else:
        if num_groups > 1:
            group_size = size_k // num_groups
        else:
            group_size = -1

    # Allocate a_tmp for act_order column permutation
    if has_act_order:
        a_tmp = torch.empty((size_m * top_k, size_k), dtype=a.dtype, device=device)
    else:
        a_tmp = torch.empty(0, dtype=a.dtype, device=device)

    # Allocate c_tmp for fp32 reduce
    if use_fp32_reduce and not use_atomic_add:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        # max num of threadblocks is sms * 4
        max_c_tmp_size = min(
            size_n * sorted_token_ids.size(0),
            sms * 4 * moe_block_size * _MAX_THREAD_N,
        )
        if moe_block_size == 8:
            max_c_tmp_size *= 2
        c_tmp = torch.empty(max_c_tmp_size, dtype=torch.float32, device=device)
    else:
        c_tmp = torch.empty(0, dtype=torch.float32, device=device)

    # Convert Optional tensors to empty tensors
    g_idx_t = _or_empty(g_idx_or_none, device, torch.int32)
    perm_t = _or_empty(perm_or_none, device, torch.int32)
    b_zeros_t = _or_empty(b_zeros_or_none, device, a.dtype)
    b_bias_t = _or_empty(b_bias_or_none, device, a.dtype)
    global_scale_t = _or_empty(global_scale_or_none, device, a.dtype)

    module = _jit_moe_wna16_marlin_module(
        a.dtype,
        is_ep,
        has_bias,
        expert_ids_are_sorted,
        zero_inactive_output,
        has_inactive_prefix_count and expert_ids_are_sorted and not is_ep,
        packed_fp4_bits,
    )
    module.moe_wna16_marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias_t,
        b_scales,
        global_scale_t,
        b_zeros_t,
        g_idx_t,
        perm_t,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        a_tmp,
        c_tmp,
        moe_block_size,
        top_k,
        mul_topk_weights,
        is_ep,
        b_q_type.id,
        size_m,
        size_n,
        size_k,
        has_act_order,
        has_bias,
        is_k_full,
        has_zp,
        num_groups,
        group_size,
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
    )

    return c



# Rows per routing block of the wgmma kernel; pass it to moe_align_block_size.
WGMMA_BLOCK_SIZE = 256
# Routing block of the kernel's second tile geometry (192 rows x 192 features)
# for batches with few rows per expert.
WGMMA_SHORT_BLOCK_SIZE = 192
# Width of the kernel's tiles in features: K and N of both GEMMs are at least
# twice it and multiples of 256.
WGMMA_TILE_FEATURES = 128


@cache_once
def _jit_moe_wna16_wgmma_module() -> Module:
    return load_jit(
        "moe_wna16_wgmma",
        cuda_files=["gemm/marlin_moe/moe_wna16_wgmma_sm90.cuh"],
        cuda_wrappers=[
            ("moe_wna16_wgmma_gemm", "moe_wna16_wgmma_gemm"),
            ("moe_wna16_wgmma_supported", "moe_wna16_wgmma_supported"),
        ],
    )


@cache_once
def _jit_moe_wna16_wgmma_stage_module() -> Module:
    from sglang.kernels.jit.utils import get_activation_cuda_cflags

    # Same flags as the activation module: the SwiGLU must round identically.
    return load_jit(
        "moe_wna16_wgmma_stage",
        cuda_files=["gemm/marlin_moe/moe_wna16_wgmma_stage.cuh"],
        cuda_wrappers=[
            ("moe_wna16_wgmma_gather", "moe_wna16_wgmma_gather"),
            ("moe_wna16_wgmma_swiglu", "moe_wna16_wgmma_swiglu"),
            ("moe_align_local", "moe_align_local"),
            ("moe_table_rows", "moe_table_rows"),
            ("moe_map_count", "moe_map_count"),
        ],
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )


@cache_once
def moe_wna16_wgmma_supported(device_index: int) -> bool:
    if torch.cuda.get_device_capability(device_index) != (9, 0):
        return False
    with torch.cuda.device(device_index):
        return _jit_moe_wna16_wgmma_module().moe_wna16_wgmma_supported()


def preload_moe_wna16_wgmma() -> None:
    _jit_moe_wna16_wgmma_module()
    _jit_moe_wna16_wgmma_stage_module()


@debug_kernel_api
def moe_wna16_wgmma_gather(
    a: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    num_routes: int,
    block_rows: int = WGMMA_BLOCK_SIZE,
) -> torch.Tensor:
    """Write the routed rows ``a[route // top_k]`` in wgmma stage order.

    ``out``: one row per entry of ``sorted_token_ids``; padding entries
    (``>= num_routes``) are zero-filled.
    """
    _jit_moe_wna16_wgmma_stage_module().moe_wna16_wgmma_gather(
        a,
        out,
        sorted_token_ids,
        num_tokens_post_padded,
        top_k,
        num_routes,
        block_rows,
    )
    return out


@debug_kernel_api
def moe_wna16_wgmma_swiglu(
    gate_up: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_routes: int,
    block_rows: int = WGMMA_BLOCK_SIZE,
) -> torch.Tensor:
    """``silu(gate) * up`` of position-ordered rows, written in wgmma stage order.

    Bit-identical to ``silu_and_mul``; only the layout differs.
    """
    _jit_moe_wna16_wgmma_stage_module().moe_wna16_wgmma_swiglu(
        gate_up, out, sorted_token_ids, num_tokens_post_padded, num_routes, block_rows
    )
    return out


MOE_ALIGN_LOCAL_EXPERTS = 64  # kAlignExperts of the stage file


def moe_align_local(local_ids: torch.Tensor, block_size: int) -> tuple:
    """``moe_align_block_size`` tables of expert-parallel local ids in one PDL launch."""
    capacity = local_ids.numel() + MOE_ALIGN_LOCAL_EXPERTS * (block_size - 1)
    tables = tuple(
        torch.empty((n,), dtype=torch.int32, device=local_ids.device)
        for n in (capacity, capacity // block_size, 1)
    )
    _jit_moe_wna16_wgmma_stage_module().moe_align_local(
        local_ids.view(-1), *tables, block_size
    )
    return tables


def moe_map_count(
    topk_ids: torch.Tensor,
    local_expert_mapping: torch.Tensor,
    placement: Optional[torch.Tensor],
    counts: torch.Tensor,
) -> torch.Tensor:
    """``map_topk_ids`` of int32 ids plus ``counts[id] += 1`` (int32 ``[experts]``) in one launch."""
    out = torch.empty_like(topk_ids)
    _jit_moe_wna16_wgmma_stage_module().moe_map_count(
        topk_ids.view(-1), out.view(-1), local_expert_mapping, placement, counts
    )
    return out


def wgmma_stage_rows(
    num_routes: int, num_local_experts: int, block_rows: int = WGMMA_BLOCK_SIZE
) -> int:
    """Rows of a routed batch's stage buffers: every route plus one partial block per local expert."""
    rows = num_routes + num_local_experts * (block_rows - 1)
    return (rows + block_rows - 1) // block_rows * block_rows


def moe_table_rows(
    a: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    block_rows: int,
    num_experts: int,
) -> tuple:
    """Write the routed rows ``a[route // top_k]`` in table order (padding zero-filled).

    Returns the end of every expert's rows (an empty expert ends where it would
    start) and, per route, its row (-1: not in the table).
    """
    ends = torch.zeros((num_experts,), dtype=torch.int32, device=a.device)
    slot_rows = torch.full(
        (a.shape[0] * top_k,), -1, dtype=torch.int32, device=a.device
    )
    _jit_moe_wna16_wgmma_stage_module().moe_table_rows(
        a,
        out,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        ends,
        slot_rows,
        top_k,
        block_rows,
    )
    return ends, slot_rows


@debug_kernel_api
def moe_wna16_wgmma_gemm(
    x: torch.Tensor,
    c: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_routes: int,
    size_n: int,
    size_k: int,
    compact_output: bool,
    block_rows: int = WGMMA_BLOCK_SIZE,
) -> torch.Tensor:
    """``c = x @ expert`` per routing block with wgmma (BF16 NVFP4 experts, SM90).

    The large-batch form of ``moe_wna16_marlin_gemm``; only the FP32 summation
    order differs. ``x``: the routed rows in stage order. Table position ``p``
    goes to row ``p`` of ``c`` with ``compact_output``, else to ``sorted_token_ids[p]``.
    """
    _jit_moe_wna16_wgmma_module().moe_wna16_wgmma_gemm(
        x,
        c,
        b_q_weight,
        b_scales,
        global_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_routes,
        size_n,
        size_k,
        compact_output,
        block_rows,
    )
    return c
