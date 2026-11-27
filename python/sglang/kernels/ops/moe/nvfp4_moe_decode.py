"""NVFP4 MoE experts for decode-size batches on SM90; see ``nvfp4_moe_decode.cuh``."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.arch import get_activation_cuda_cflags

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_STAGES = 3
_MAX_K = 4096
_MAX_ROUTES = 2048
_MAX_LOCAL_EXPERTS = 256
_MAX_GLOBAL_EXPERTS = 1024
# kWorkspaceInts in nvfp4_moe_decode.cuh.
_WORKSPACE_INTS = 2 + 2 * (_MAX_LOCAL_EXPERTS + _MAX_ROUTES // 8)
_WGMMA_MIN_TOKENS = 73


# layernorm_sp's SYMM_MEM_FUSED_MIN_TOKENS: the split is rated and its plan timed from there on (measured there).
RATED_MIN_TOKENS = 8192


class DecodeReplicas(NamedTuple):
    """Decode replica tables: the kernel plans each launch which EP rank runs each selected home slot."""

    # [<= 32, 2] int32: (home slot, spare slot) in plan order, -1 pads.
    replica_pairs: torch.Tensor
    experts_per_rank: int
    spares_per_rank: int
    ep_rank: int
    # [num_ranks + 2] int32: a job's time on each rank in percent, the same on every rank; then SplitParams' own two.
    rank_times: Optional[torch.Tensor] = None


# Nibble (bits 4i..4i+3 = m, e0, e1, sign) Marlin's FP4 dequant reads for register R, half h (0 = low bf16).
_MARLIN_NIBBLE = {
    (0, 0): 0,
    (0, 1): 4,
    (1, 0): 2,
    (1, 1): 6,
    (2, 0): 1,
    (2, 1): 5,
    (3, 0): 3,
    (3, 1): 7,
}
# Decode-layout bits of that code's (sign, e1, e0, m), which dequant_dq6 lands on bf16 bits (15, 8, 7, 6).
_DQ6_BITS = {
    (0, 0): (15, 8, 7, 6),
    (0, 1): (31, 24, 23, 22),
    (1, 0): (12, 5, 4, 3),
    (1, 1): (28, 21, 20, 19),
    (2, 0): (9, 2, 1, 0),
    (2, 1): (25, 18, 17, 16),
    (3, 0): (27, 26, 30, 29),
    (3, 1): (11, 10, 14, 13),
}


def nvfp4_moe_decode_bit_moves() -> list[tuple[int, int]]:
    """(Marlin code word bit, decode-layout word bit) for all 32 bits."""
    moves = []
    for key, nibble in _MARLIN_NIBBLE.items():
        for b, dst in zip((3, 2, 1, 0), _DQ6_BITS[key]):
            moves.append((4 * nibble + b, dst))
    return moves


def nvfp4_moe_decode_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    max_tokens: int,
    num_local_experts: int,
    num_global_experts: int,
) -> bool:
    """Whether ``nvfp4_moe_decode_experts`` takes these experts up to ``max_tokens``."""
    return (
        # Sixteen warps each own a multiple of 64 of K, for both GEMMs.
        hidden_size % 1024 == 0
        and intermediate_size % 1024 == 0
        and max(hidden_size, intermediate_size) <= _MAX_K
        and top_k * max_tokens <= _MAX_ROUTES
        and num_local_experts <= _MAX_LOCAL_EXPERTS
        and num_global_experts <= _MAX_GLOBAL_EXPERTS
    )


def nvfp4_moe_decode_scales_supported(scales: torch.Tensor) -> bool:
    """Whether every scale byte has bit 7 set (positive normal e4m3), as the decode needs."""
    return bool((scales.view(torch.uint8) >= 0x80).all())


@cache_once
def _repack_module() -> Module:
    return load_jit(
        "nvfp4_moe_decode_repack",
        cuda_files=["gemm/marlin_moe/nvfp4_decode_layout.cuh"],
        cuda_wrappers=[("repack", "Nvfp4DecodeLayoutRepack::run")],
    )


def nvfp4_moe_decode_repack(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack Marlin NVFP4 weights in place, losslessly: codes [E, N / 16, K / 64, 32, 4] int32, scales [.., 8, 8]."""
    num_experts, k16, two_n = codes.shape
    regions = two_n // 128
    bit_to = [0] * 32
    for src, dst in nvfp4_moe_decode_bit_moves():
        bit_to[src] = dst
    assert sorted(bit_to) == list(range(32)), "the bit moves must be a permutation"
    moves = torch.tensor(bit_to, dtype=torch.int32, device=codes.device)
    out = codes.view(num_experts, regions * 4, k16 // 4, 32, 4)
    staged = torch.empty_like(codes[0])
    for e in range(num_experts):
        staged.copy_(codes[e])
        _repack_module().repack(staged, out[e], moves)
    # Marlin scale bytes regrouped as [block, kg, lane group, w2, byte]: block j = 2k + jj of region r is 4r + j.
    scale_bytes = scales.view(torch.uint8)
    scales_out = scale_bytes.view(num_experts, regions * 4, k16 // 4, 8, 8)
    staged_scales = torch.empty_like(scale_bytes[0])
    for e in range(num_experts):
        staged_scales.copy_(scale_bytes[e])
        blocks = staged_scales.view(k16 // 4, 2, 2, regions, 8, 2, 2, 2).permute(
            3, 5, 7, 0, 4, 1, 6, 2
        )
        scales_out[e].copy_(blocks.reshape(regions * 4, k16 // 4, 8, 8))
    return out, scales_out.view(scales.dtype)


def _wgmma_supported(hidden_size: int, intermediate_size: int) -> bool:
    # WgConfig in nvfp4_moe_decode.cuh finds groups and stages by shifts: powers of two.
    return (hidden_size * intermediate_size).bit_count() == 1


@cache_once
def _jit_module(hidden_size: int, intermediate_size: int, wgmma: bool) -> Module:
    args = make_cpp_args(hidden_size, intermediate_size, _STAGES, wgmma)
    return load_jit(
        "nvfp4_moe_decode",
        *args,
        cuda_files=["gemm/marlin_moe/nvfp4_moe_decode.cuh"],
        cuda_wrappers=[("run", f"Nvfp4MoeDecode<{args}>::run")],
        # The SiLU epilogue must build under silu_and_mul's fast-math flags to match.
        extra_cuda_cflags=get_activation_cuda_cflags(),
        extra_dependencies=["cutlass"],
    )


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def nvfp4_moe_decode_load(*, hidden_size: int, intermediate_size: int) -> None:
    """Compile and load the kernels; must run before CUDA graph capture."""
    _repack_module()
    _jit_module(hidden_size, intermediate_size, False)
    if _wgmma_supported(hidden_size, intermediate_size):
        _jit_module(hidden_size, intermediate_size, True)


def nvfp4_moe_decode_workspace(device: torch.device | None) -> torch.Tensor:
    """Per-layer kernel state: zeroed once, then each launch leaves it ready for the next."""
    return torch.zeros(_WORKSPACE_INTS, dtype=torch.int32, device=device)


def nvfp4_moe_decode_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    workspace: torch.Tensor,
    *,
    experts: tuple[torch.Tensor, ...],
    wgmma: Optional[bool] = None,
    replicas: Optional[DecodeReplicas] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-route outputs ``[num_tokens, top_k, hidden]`` and local expert ids; every rank must run the same build."""
    num_tokens, hidden_size = hidden_states.shape
    top_k = topk_ids.shape[1]
    if num_tokens == 0:
        return (
            hidden_states.new_empty(0, top_k, hidden_size),
            topk_ids.new_empty(0, top_k, dtype=torch.int32),
        )
    intermediate_size = experts[3].shape[2] * 64
    ids = topk_ids.reshape(-1).to(torch.int32)
    local_ids = torch.empty_like(ids)
    num_routes = num_tokens * top_k
    num_ctas = _num_sms(hidden_states.device.index)
    if wgmma is None:
        wgmma = num_tokens >= _WGMMA_MIN_TOKENS and _wgmma_supported(
            hidden_size, intermediate_size
        )
    # wgmma build: both buffers are indexed by route slot (at most 7 more per expert), plus the CTAs' handed-on sums.
    slots = num_routes
    hand_rows = 0
    if wgmma:
        slots += 7 * min(experts[0].shape[0], num_routes)
        hand_rows = -(-num_ctas * 512 * 16 * 4 // (2 * intermediate_size))
    intermediate = hidden_states.new_empty(slots + hand_rows, intermediate_size)
    out = hidden_states.new_empty(slots, hidden_size)
    _jit_module(hidden_size, intermediate_size, wgmma).run(
        hidden_states.contiguous(),
        intermediate,
        out,
        *experts,
        ids,
        expert_map,
        local_ids,
        workspace,
        num_ctas,
        # DecodeReplicas in field order.
        *(replicas or (None, 0, 0, 0))[:4],
    )
    return (
        out[:num_routes].view(num_tokens, top_k, hidden_size),
        local_ids.view(num_tokens, top_k),
    )
