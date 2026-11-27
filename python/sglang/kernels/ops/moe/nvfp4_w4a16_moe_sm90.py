"""NVFP4-weight, BF16-activation (W4A16) routed experts on Hopper (SM90a).

E2M1 weights with E4M3 block scales (one per 16 K-elements) are dequantized exactly into BF16;
accumulation and the per-expert global scale are FP32. GEMM1 fuses SwiGLU (gate and up rounded to
BF16 first, like an unfused silu_and_mul); GEMM2 writes each route to its (token, slot) row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Experts per call are bounded by the scheduler's one-lane-per-expert layout.
MAX_LOCAL_EXPERTS = 32
SUPPORTED_HIDDEN = 4096
# Ticket counters, zeroed by route() and placed after the [E + 1] expert offsets.
_NUM_COUNTERS = 4  # a (GEMM1, GEMM2) pair per concurrent expert subset
# Calls of this many tokens run experts with more than _WIDE_ROWS rows on the 256-row
# configuration and the rest on the 128-row one on a side stream; each fills the other's tail.
# 1536 is the crossover measured on H100: below it the extra launches cost more.
_SPLIT_TOKENS = (1536, 8192)
_WIDE_ROWS = 128
# route() also keeps 32 per-expert counts for every kRoutesPerBlock (2048) routes after the counters.
_ROUTES_PER_BLOCK = 2048


class _GemmConfig(NamedTuple):
    rows_max: int  # largest wgmma N (activation rows per work unit)
    stages: int
    consumer_wgs: int
    k_per_stage: int
    direct_epilogue: bool


# Picked by the expected local rows of a call (an upper bound, see the caller); from a sweep on H100
# with K = 4096, 32 local experts. The last bound was measured at the power-capped clocks of prefill.
_CONFIGS = (
    (192, _GemmConfig(16, 16, 2, 1, True)),
    (8192, _GemmConfig(128, 8, 4, 1, True)),
    (1 << 62, _GemmConfig(256, 4, 2, 1, False)),
)

# Pass these as ``expected_local_rows`` to reach every configuration (e.g. to compile before capture).
GEMM_CONFIG_ROW_BOUNDS = tuple(bound for bound, _ in _CONFIGS)

# Calls with at most this many tokens run the single-launch fused kernel (H = I = 4096, top_k = 8).
# Measured on H100 / H200 with 32 local experts: faster than route + gather + 2 GEMMs up to 256 tokens.
FUSED_MAX_TOKENS = 256
_FUSED_SIZE = 4096
_FUSED_TOP_K = 8
# Scheduler counters of the fused kernel (ticket, done, per-expert GEMM1 units); see the .cuh.
_FUSED_WORKSPACE_INTS = 2 + MAX_LOCAL_EXPERTS


def _cuda_flags() -> list[str]:
    # fast-math only changes expf in SwiGLU, matching silu_and_mul's own build flags.
    return ["--use_fast_math", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED"]


def nvfp4_w4a16_moe_sm90_supported(
    hidden_size: int, intermediate_size: int, num_local_experts: int
) -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        hidden_size == SUPPORTED_HIDDEN
        and intermediate_size % 2048 == 0
        and 1 <= num_local_experts <= MAX_LOCAL_EXPERTS
    )


@cache_once
def _jit_utils_module() -> Module:
    return load_jit(
        "nvfp4_w4a16_moe_sm90_utils",
        cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"],
        cuda_wrappers=[
            ("route", "Nvfp4W4A16MoeSm90Utils::route"),
            ("gather", "Nvfp4W4A16MoeSm90Utils::gather"),
            ("repack", "Nvfp4W4A16MoeSm90Utils::repack"),
        ],
        extra_cuda_cflags=_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


@cache_once
def _jit_gemm_module(k: int, config: _GemmConfig, exact_scales: bool) -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("nvfp4_w4a16_moe_sm90 requires an SM90 (Hopper) GPU")
    args = make_cpp_args(k, *config, exact_scales)
    return load_jit(
        "nvfp4_w4a16_moe_sm90_gemm",
        *args,
        cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"],
        cuda_wrappers=[("run", f"Nvfp4W4A16MoeSm90Gemm<{args}>::run")],
        extra_cuda_cflags=_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


@cache_once
def _jit_fused_module(exact_scales: bool) -> Module:
    args = make_cpp_args(exact_scales)
    return load_jit(
        "nvfp4_w4a16_moe_sm90_fused",
        *args,
        cuda_files=["moe/nvfp4_w4a16_moe_sm90_fused.cuh"],
        cuda_wrappers=[("run", f"Nvfp4W4A16MoeSm90Fused<{args}>::run")],
        extra_cuda_cflags=_cuda_flags(),
        extra_dependencies=["cutlass"],
    )


# The fused kernel leaves its workspace zeroed, so one per device is allocated once (before any
# graph capture, by the first call) and shared by all layers; launches on a device are serialized.
_FUSED_WORKSPACES: dict[int, torch.Tensor] = {}


def _fused_workspace(device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    workspace = _FUSED_WORKSPACES.get(index)
    if workspace is None:
        workspace = torch.zeros(_FUSED_WORKSPACE_INTS, dtype=torch.int32, device=device)
        _FUSED_WORKSPACES[index] = workspace
    return workspace


def use_fused_nvfp4_w4a16_moe_sm90(
    num_tokens: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    return (
        num_tokens <= FUSED_MAX_TOKENS
        and hidden_size == _FUSED_SIZE
        and intermediate_size == _FUSED_SIZE
        and top_k == _FUSED_TOP_K
    )


def _select_config(expected_rows: int) -> _GemmConfig:
    return next(cfg for bound, cfg in _CONFIGS if expected_rows <= bound)


@cache_once
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device)


def repack_nvfp4_w4a16_moe_sm90_weights(
    weight: torch.Tensor, weight_scale: torch.Tensor, *, gated: bool
) -> tuple[torch.Tensor, bool]:
    """Repack [E, N, K/2] uint8 E2M1 codes and [E, N, K/16] E4M3 scales.

    Lossless: codes and scale bytes are only reordered. ``gated`` weights hold
    [gate; up] row halves. Returns the packed bytes and whether some block scale
    is zero, subnormal, negative or NaN, which needs the exact-scale kernels.
    """
    num_experts, n, k_half = weight.shape
    k = 2 * k_half
    scale_bytes = weight_scale.contiguous().view(torch.uint8)
    exact_scales = bool(
        (
            ((scale_bytes & 0x80) != 0)
            | ((scale_bytes & 0x78) == 0)
            | ((scale_bytes & 0x7F) == 0x7F)
        )
        .any()
        .item()
    )
    num_n_blocks = -(-n // 128)
    packed = torch.empty(
        num_experts * num_n_blocks * (k // 64) * 4608,
        dtype=torch.uint8,
        device=weight.device,
    )
    _jit_utils_module().repack(weight.contiguous(), scale_bytes, packed, gated)
    return packed, exact_scales


def nvfp4_w4a16_moe_sm90(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    num_local_experts: int,
    intermediate_size: int,
    exact_scales: bool,
    expected_local_rows: int,
    expert_route_counts: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    max_local_routes: Optional[int] = None,
    routed: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Per-route expert outputs [T, top_k, H] bf16; rows of routes with ids outside
    [0, num_local_experts) are left undefined.

    hidden_states [T, H] bf16; local_topk_ids [T, top_k] int32; w13 / w2 from
    ``repack_nvfp4_w4a16_moe_sm90_weights``; global scales fp32, [E, 2] (gate, up) and [E, 1].
    ``expected_local_rows`` only picks the grouped-GEMM configuration; decode-size calls (see
    ``use_fused_nvfp4_w4a16_moe_sm90``) run one fused kernel. ``expert_route_counts`` [E] int64:
    grouped calls add each expert's route count. ``out``: written in place, other rows kept;
    grouped calls then size buffers by ``max_local_routes``. ``routed``: the route step's result.
    """
    num_tokens, hidden_size = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    num_routes = num_tokens * top_k
    device = hidden_states.device
    if use_fused_nvfp4_w4a16_moe_sm90(
        num_tokens, hidden_size, intermediate_size, top_k
    ):
        out = hidden_states.new_empty((num_tokens, top_k, hidden_size))
        _jit_fused_module(exact_scales).run(
            hidden_states,
            local_topk_ids,
            w13,
            w13_global_scale,
            w2,
            w2_global_scale,
            hidden_states.new_empty((num_routes, intermediate_size)),
            out,
            _fused_workspace(device),
        )
        return out
    utils = _jit_utils_module()
    route_blocks = max(1, -(-num_routes // _ROUTES_PER_BLOCK))
    workspace = torch.empty(
        num_local_experts + 1 + _NUM_COUNTERS + 32 * route_blocks,
        dtype=torch.int32,
        device=device,
    )
    sorted_routes = torch.empty(num_routes, dtype=torch.int32, device=device)
    if routed is not None:
        workspace, sorted_routes = routed
    else:
        utils.route(
            local_topk_ids.view(-1),
            workspace,
            sorted_routes,
            num_local_experts,
            _NUM_COUNTERS,
        )
        if expert_route_counts is not None:
            # workspace[: E + 1] holds the exclusive prefix sums of the per-expert routes.
            expert_route_counts.add_(
                workspace[1 : num_local_experts + 1] - workspace[:num_local_experts]
            )
    local_routes = num_routes if out is None else max_local_routes
    split = out is None and _SPLIT_TOKENS[0] <= num_tokens <= _SPLIT_TOKENS[1]
    rows = hidden_states.new_empty((local_routes, hidden_size))
    # GEMM2 reuses the gathered rows unless the two subsets' GEMMs overlap.
    xs = hidden_states.new_empty(rows.shape) if split else rows
    sorted_routes = sorted_routes[:local_routes]
    utils.gather(hidden_states, sorted_routes, workspace, xs, num_local_experts, top_k)
    act = hidden_states.new_empty((local_routes, intermediate_size))
    if out is not None:
        rows = out.view(num_routes, hidden_size)

    def gemms(config: _GemmConfig, slot: int, min_rows: int, max_rows: int) -> None:
        gemm1 = _jit_gemm_module(hidden_size, config, exact_scales).run
        gemm2 = _jit_gemm_module(intermediate_size, config, exact_scales).run
        e, i = num_local_experts, intermediate_size
        args = (min_rows, max_rows)
        gemm1(
            xs,
            workspace,
            2 * slot,
            w13,
            w13_global_scale,
            act,
            sorted_routes[:0],
            e,
            2 * i,
            True,
            *args,
        )
        gemm2(
            act,
            workspace,
            2 * slot + 1,
            w2,
            w2_global_scale,
            rows,
            sorted_routes,
            e,
            hidden_size,
            False,
            *args,
        )

    if not split:
        gemms(_select_config(expected_local_rows), 0, 0, 1 << 30)
    else:
        side = _side_stream(device)
        side.wait_stream(torch.cuda.current_stream())
        gemms(_CONFIGS[-1][1], 0, _WIDE_ROWS + 1, 1 << 30)
        with torch.cuda.stream(side):
            gemms(_CONFIGS[1][1], 1, 0, _WIDE_ROWS)
        torch.cuda.current_stream().wait_stream(side)
    return rows.view(num_tokens, top_k, hidden_size)
