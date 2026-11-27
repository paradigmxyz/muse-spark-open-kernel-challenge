from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    get_jit_cuda_arch,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_EXPERTS = 64
_COUNTERS: dict[int, torch.Tensor] = {}


@cache_once
def w4a16_grouped_mm_supported(num_experts: int, n: int, k: int) -> bool:
    """Whether w4a16_grouped_mm handles [E, K/16, 2N] Marlin weights on this device."""
    return (
        get_jit_cuda_arch().major == 9
        and 1 <= num_experts <= _MAX_EXPERTS
        and n % 128 == 0
        and k % 128 == 0
    )


@cache_once
def _jit_w4a16_grouped_gemm_module(
    tokens_per_tile: int, swiglu: bool, use_pdl: bool
) -> Module:
    if get_jit_cuda_arch().major != 9:
        raise RuntimeError("w4a16_grouped_mm needs an SM90 (Hopper) GPU")
    args = make_cpp_args(tokens_per_tile, swiglu, use_pdl)
    return load_jit(
        "w4a16_grouped_gemm",
        *args,
        cuda_files=["moe/w4a16_grouped_gemm.cuh"],
        cuda_wrappers=[("run", f"sglang::W4A16GroupedGemm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _tile_counters(device: torch.device) -> torch.Tensor:
    # Self-resetting tile-claim counters, kept per device when allocated outside graph capture.
    counters = _COUNTERS.get(device.index)
    if counters is None:
        counters = torch.zeros(2, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _COUNTERS[device.index] = counters
    return counters


def w4a16_grouped_mm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    offs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    tokens_per_tile: int = 256,
    swiglu: bool = False,
    expert_scale: Optional[torch.Tensor] = None,
    scale_multiplier: float = 1.0,
) -> torch.Tensor:
    """Grouped x @ dequant(Marlin NVFP4 weights) per expert, rows sorted by expert.

    qweight [E, K/16, 2N] int32 Marlin words, scales [E, K/16, N] Marlin FP8 scales,
    offs [E] int32 cumulative rows (rows past offs[-1] untouched). bf16 expert_scale
    [E]: y -> bf16(y * scale_multiplier * expert_scale[e]); swiglu: out [rows, N/2] =
    bf16(silu(gate) * up) of the scaled halves. No host sync.
    """
    n = qweight.shape[2] // 2
    if out is None:
        out = x.new_empty((x.shape[0], n // 2 if swiglu else n))
    module = _jit_w4a16_grouped_gemm_module(
        tokens_per_tile, swiglu, is_arch_support_pdl()
    )
    counters = _tile_counters(x.device)
    module.run(x, qweight, scales, offs, out, expert_scale, scale_multiplier, counters)
    return out


@cache_once
def _jit_w4a16_route_module() -> Module:
    return load_jit(
        "w4a16_route",
        cuda_files=["moe/w4a16_grouped_gemm.cuh"],
        cuda_wrappers=[
            ("count", "sglang::W4A16Route::count"),
            ("place", "sglang::W4A16Route::place"),
            ("gather", "sglang::W4A16Route::gather"),
        ],
        extra_cuda_cflags=["-O3"],
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def w4a16_moe_route(
    x: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, sync_free: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable sort of the routes by local expert: (routed rows, offs, slot_rows).

    Ids < 0 or >= num_experts are not routed (slot row -1). With sync_free there is
    a row per route (rows past offs[-1] undefined), else one per active route.
    """
    ids = topk_ids.reshape(-1)
    num_slots = ids.numel()
    device = x.device
    module = _jit_w4a16_route_module()
    hist = torch.empty(
        (-(-num_slots // 1024), num_experts), dtype=torch.int32, device=device
    )
    offs = torch.zeros(num_experts, dtype=torch.int32, device=device)
    slot_rows = torch.empty(num_slots, dtype=torch.int64, device=device)
    src = torch.empty(num_slots, dtype=torch.int32, device=device)
    module.count(ids, hist)
    module.place(ids, hist, offs, slot_rows, src, topk_ids.shape[-1])
    rows = num_slots if sync_free else int(offs[-1])
    if callable(x):  # x(slot_rows, rows) gathers the rows itself (SP all-to-all)
        return x(slot_rows, rows), offs, slot_rows.view(topk_ids.shape)
    routed = x.new_empty((rows, x.shape[1]))
    module.gather(x, src, offs, routed)
    return routed, offs, slot_rows.view(topk_ids.shape)
