"""Fused NVFP4 W4A16 routed experts with the post-expert RMSNorm for SM90.

One kernel launch computes, for the local experts of a rank, GEMM1 with SwiGLU, GEMM2, the
weight-first post-expert RMSNorm and the weighted sum over the top-k slots, reading the NVFP4
weights in a layout made once by `repack_experts`. It replaces the Marlin path
(`moe_wna16_marlin_gemm` twice, `silu_and_mul` and the Triton finalize) for the shapes it is
compiled for; `supports` says which. The launch uses every SM and synchronizes them through a
grid barrier, so it must not run concurrently with other kernels on the same GPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
# The host wrapper splits a forward into launches of at most 4,096 tokens and runs a launch of
# at most 512 tokens on the smaller kernel; the workspace covers the larger launch.
_SMALL_LAUNCH_ROUTES = 512 * TOP_K
_MAX_ROUTES = 4096 * TOP_K
_MAX_JOBS = MAX_LOCAL_EXPERTS + _MAX_ROUTES // 64
_TILE_BYTES = 65536
_STAGE_BYTES = 36864

# Bit position of each E2M1 code bit (mantissa, exponent low, exponent high, sign) for the 8
# codes of a repacked 32-bit word, in fragment order: register j's low then high bf16. The
# kernel's dequant shifts and masks these positions into BF16 values without a lookup table.
_CODE_BIT_POSITIONS = (
    (6, 7, 8, 15),
    (22, 23, 24, 31),
    (0, 1, 2, 9),
    (16, 17, 18, 25),
    (12, 13, 14, 21),
    (28, 29, 30, 5),
    (10, 3, 4, 11),
    (26, 19, 20, 27),
)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "nvfp4_w4a16_moe_sm90",
        cuda_files=["moe/nvfp4_w4a16_moe_sm90.cuh"],
        cuda_wrappers=[("nvfp4_w4a16_moe_sm90", "nvfp4_w4a16_moe_sm90")],
    )


def fold_supports(norm_weight: Optional[torch.Tensor], x: torch.Tensor) -> bool:
    """Whether the kernel can apply F.rms_norm(x, (4096,), norm_weight, eps) itself."""
    return (
        norm_weight is not None
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.shape == (HIDDEN_SIZE,)
        and norm_weight.is_contiguous()
        and norm_weight.device == x.device
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.shape[1] == HIDDEN_SIZE
        and x.is_contiguous()
    )


def block_scales_supported(scales: torch.Tensor) -> bool:
    """True when every E4M3 block scale is positive and normal.

    The kernel forms code * scale in BF16 by adding the scale's exponent bits, which is exact
    only for those values (not zero, subnormal, negative or NaN).
    """
    b = scales.view(torch.uint8)
    sign_clear, exponent_set = (b & 0x80) == 0, (b & 0x78) != 0
    return bool(sign_clear.all() and exponent_set.all() and (b != 0x7F).all())


def supports(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_local_experts: int,
    num_experts: int,
    device: torch.device,
) -> bool:
    """Whether the fused kernel covers this layer; callers keep their own path otherwise."""
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return (
        hidden_size == HIDDEN_SIZE
        and intermediate_size == INTERMEDIATE_SIZE
        and top_k == TOP_K
        and num_local_experts <= MAX_LOCAL_EXPERTS
        and num_local_experts < num_experts
    )


def _unit_rows(a: torch.Tensor, kind: int) -> torch.Tensor:
    """Group rows into 16-row blocks: gate rows 8b..8b+7 then their up rows for GEMM1."""
    n = a.shape[0]
    if kind == 1:
        return a.reshape(2, n // 16, 8, *a.shape[1:]).permute(1, 0, 2, 3)
    return a.reshape(n // 16, 2, 8, *a.shape[1:])


def _repack_expert(
    packed: torch.Tensor, scales: torch.Tensor, kind: int, out: torch.Tensor
):
    """One expert's NVFP4 [N, K/2] codes and [N, K/16] E4M3 scales into `out` [N/256, 16, 36864].

    Each entry is one 256-row unit by one 256-K stage: codes as 32-bit words
    [warpgroup 4][warp 4][chunk 4][lane 32][step 4], each word one lane's register fragment
    for an m64nNk16 wgmma, then the scales [warpgroup][warp][lane][chunk][half], one byte per
    row and 16-K block.
    """
    n, k = packed.shape[0], packed.shape[1] * 2
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, k)
    units = n // 256
    c = _unit_rows(codes, kind).reshape(units, 4, 4, 2, 8, 16, 4, 4, 4, 2, 2)
    c = c.permute(0, 5, 1, 2, 6, 4, 7, 8, 9, 3, 10).reshape(-1, 8).to(torch.int32)
    words = torch.zeros(c.shape[0], dtype=torch.int32, device=c.device)
    for slot, positions in enumerate(_CODE_BIT_POSITIONS):
        for bit, position in enumerate(positions):
            words |= ((c[:, slot] >> bit) & 1) << position
    del c
    s = _unit_rows(scales.view(torch.uint8), kind).reshape(units, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 7, 6, 3).reshape(units, 16, 4096)
    out[:, :, :32768] = words.view(torch.uint8).reshape(units, 16, 32768)
    out[:, :, 32768:] = s


def repack_experts(
    weight: torch.Tensor, scales: torch.Tensor, kind: int
) -> torch.Tensor:
    """[E, N, K/2] uint8 codes and [E, N, K/16] E4M3 scales -> [E, N/256, 16, 36864] uint8.

    kind 1 is the gate-and-up weight (gate rows first), kind 2 the down weight. One expert's
    temporaries live at a time, about 9 bytes per weight element.
    """
    experts, n = weight.shape[0], weight.shape[1]
    out = torch.empty(
        (experts, n // 256, 16, _STAGE_BYTES), dtype=torch.uint8, device=weight.device
    )
    for e in range(experts):
        _repack_expert(weight[e], scales[e], kind, out[e])
    return out


class _Workspace:
    """Scratch shared by every layer on a device; launches on one stream reuse it in turn."""

    def __init__(self, device: torch.device):
        tile_bytes = (_MAX_ROUTES // 8 + _MAX_JOBS) * _TILE_BYTES
        sms = torch.cuda.get_device_properties(device).multi_processor_count

        def zeros(size, dtype):
            return torch.zeros(size, dtype=dtype, device=device)

        # One BF16 row per route for the larger launch; the smaller one keeps FP32 rows of its
        # 4,096 routes in the same buffer.
        self.ybuf = zeros(_MAX_ROUTES * HIDDEN_SIZE // 2, torch.float32)
        self.sum_sq = zeros(2 * _SMALL_LAUNCH_ROUTES, torch.float32)
        self.counters = zeros(64, torch.int32)
        self.x_tiles = zeros(tile_bytes, torch.uint8)
        self.act_tiles = zeros(tile_bytes, torch.uint8)
        self.x_ready = zeros(_MAX_JOBS, torch.int32)
        self.stage_done = zeros(_MAX_JOBS * 16, torch.int32)
        # Each CTA's routing tables for the larger launch: a 2-byte row and a 1-byte expert
        # per route.
        self.route_tables = zeros(sms * _MAX_ROUTES * 3, torch.uint8)


_WORKSPACES: Dict[torch.device, _Workspace] = {}


def workspace(device: torch.device) -> _Workspace:
    """The device's scratch, allocated on first use (about 850 MiB); call it outside capture.

    Captured launches keep pointers into it, so it is never freed or resized.
    """
    if device not in _WORKSPACES:
        _WORKSPACES[device] = _Workspace(device)
    return _WORKSPACES[device]


def spin_timeouts(device: torch.device) -> int:
    """Launches whose grid barrier gave up since the workspace was made (each is wrong)."""
    return int(workspace(device).counters[8].item())


_WARMED_UP = set()


def warm_up(device: torch.device) -> None:
    """Build the kernel and launch it once eagerly, before any CUDA graph capture.

    The first launch of each kernel variant (plain and with the pre-expert norm, at each
    launch size) sets its shared-memory limit and loads the kernel; doing it here keeps those
    host calls out of capture. The launches route no tokens, so they only exercise the grid
    barrier.
    """
    if device in _WARMED_UP:
        return
    for tokens in (1, _SMALL_LAUNCH_ROUTES // TOP_K + 1):
        _launch_without_routes(tokens, device)
    torch.cuda.synchronize(device)
    if spin_timeouts(device):
        raise RuntimeError("fused MoE warm-up launch hit the grid barrier timeout")
    _WARMED_UP.add(device)


def _launch_without_routes(tokens: int, device: torch.device) -> None:
    x = torch.zeros((tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    ids = torch.full((tokens, TOP_K), -1, dtype=torch.int32, device=device)
    weights = torch.zeros((tokens, TOP_K), dtype=torch.float32, device=device)
    w13 = torch.zeros(
        (1, 2 * INTERMEDIATE_SIZE // 256, 16, _STAGE_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    w2 = torch.zeros(
        (1, HIDDEN_SIZE // 256, 16, _STAGE_BYTES), dtype=torch.uint8, device=device
    )
    ones = torch.ones(1, dtype=torch.float32, device=device)
    norm = torch.ones(HIDDEN_SIZE, dtype=torch.float32, device=device)
    in_norm = torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    nvfp4_w4a16_moe_sm90(x, ids, weights, w13, w2, ones, ones, norm, 0, 1e-8)
    nvfp4_w4a16_moe_sm90(
        x, ids, weights, w13, w2, ones, ones, norm, 0, 1e-8, in_norm_weight=in_norm
    )


def nvfp4_w4a16_moe_sm90(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
    eps: float,
    out: Optional[torch.Tensor] = None,
    in_norm_weight: Optional[torch.Tensor] = None,
    in_eps: float = 0.0,
) -> torch.Tensor:
    """sum_s topk_weights[t, s] * rms_norm(norm_weight * expert(x[t])), over local slots.

    `topk_ids` are global expert ids; slots outside
    [local_expert_offset, local_expert_offset + E) contribute nothing. `norm_weight` is the
    weight-first norm's weight in FP32. With `in_norm_weight` (see `fold_supports`), x is
    first replaced by F.rms_norm(x, (4096,), in_norm_weight, in_eps) inside the kernel.
    """
    ws = workspace(hidden_states.device)
    if out is None:
        out = torch.empty_like(hidden_states)
    _jit_module().nvfp4_w4a16_moe_sm90(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        w13,
        w2,
        w13_global_scale,
        w2_global_scale,
        norm_weight,
        ws.ybuf,
        ws.sum_sq,
        ws.counters,
        ws.x_tiles,
        ws.act_tiles,
        ws.x_ready,
        ws.stage_done,
        ws.route_tables,
        out,
        int(local_expert_offset),
        int(w13.shape[0]),
        float(eps),
        in_norm_weight,
        float(in_eps),
    )
    return out
