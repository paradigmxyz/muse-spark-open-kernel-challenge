"""JIT bindings for the Muse Spark Hopper routed-expert kernels (``muse_spark/moe_w4a16_sm90.cuh``).

The kernels come from the OKC 2026 kernel-track MoE file of team adamleex (Apache-2.0), which derives
from alygg77/okc-muse-spark-kernels and vjeux/okc-2026 (Apache-2.0); the .cuh header lists what was kept
and what changed. Layout: per local expert, 16-row blocks ("units") of 32 KB E2M1 codes in mma.sync
fragment order plus 4 KB of E4M3 block scales; the gate/up matrix interleaves 8 gate rows and 8 up rows
per unit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

UNIT_BYTES = 36864  # one 16-row block x 4096 K: 32 KB codes + 4 KB scales
MAX_TOKENS = 1024  # tokens per phase launch (the routing tables in shared memory are sized for this)
TOP_K = 8
WIDTH = 4096  # hidden size and expert intermediate size


@cache_once
def _module() -> Module:
    cls = "sglang::MuseSparkMoeW4A16"
    return load_jit(
        "muse_spark_moe_w4a16_sm90",
        cuda_files=["muse_spark/moe_w4a16_sm90.cuh"],
        cuda_wrappers=[
            ("phase_a", f"{cls}::phase_a"),
            ("phase_b", f"{cls}::phase_b"),
            ("pack", f"{cls}::pack"),
            ("dequant", f"{cls}::dequant"),
            ("wg_route", f"{cls}::wg_route"),
            ("wg_gather", f"{cls}::wg_gather"),
            ("wg_phase", f"{cls}::wg_phase"),
        ],
    )


def load_module() -> Module:
    return _module()


def pack_units(codes: torch.Tensor, scales: torch.Tensor, gated: bool) -> torch.Tensor:
    """Checkpoint NVFP4 ``codes`` [E, R, K/2] uint8 (low nibble first) and ``scales`` [E, R, K/16]
    float8_e4m3fn -> units uint8 [E, R/16, UNIT_BYTES]. A permutation of bits and bytes only."""
    e, r, kh = codes.shape
    assert kh * 2 == WIDTH and scales.shape == (e, r, WIDTH // 16) and r % 128 == 0
    out = torch.empty((e, r // 16, UNIT_BYTES), dtype=torch.uint8, device=codes.device)
    _module().pack(
        codes.contiguous().view(torch.uint8),
        scales.contiguous().view(torch.uint8),
        out,
        int(gated),
    )
    return out


def dequant_units(units: torch.Tensor, expert_ids: torch.Tensor, out: torch.Tensor, gated: bool) -> torch.Tensor:
    """out[g] = W[expert_ids[g]] as BF16 [K, R] (E2M1 x block scale, exact; no global scale), for the
    int32 device ids of the routed experts."""
    assert out.dtype == torch.bfloat16 and out.is_contiguous() and units.is_contiguous()
    assert expert_ids.dtype == torch.int32 and expert_ids.numel() <= out.shape[0]
    _module().dequant(units, expert_ids, out, int(gated))
    return out


def phase_a(
    units13: torch.Tensor,
    gs13: torch.Tensor,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    inter: torch.Tensor,
    local_ids: torch.Tensor,
    local_start: int,
    num_local: int,
    grid: int,
    fat: bool = False,
) -> None:
    """inter[route position] = SwiGLU(x @ W13^T) for the <= MAX_TOKENS tokens of x; local_ids[token * 8 +
    slot] = the route's local expert id, -1 if it is another rank's. fat: a fat launch (experts with more than
    16 routes get jobs of up to 48 routes); phase A and phase B of a batch must agree."""
    _module().phase_a(units13, gs13, x, topk_ids, inter, local_ids, local_start, num_local, grid, int(fat))


def phase_b(
    units2: torch.Tensor,
    gs2: torch.Tensor,
    topk_ids: torch.Tensor,
    inter: torch.Tensor,
    y: torch.Tensor,
    local_start: int,
    num_local: int,
    grid: int,
    pdl: bool,
    fat: bool = False,
) -> None:
    """y[token * 8 + slot] = inter[route position] @ W2^T for every local route (others untouched)."""
    _module().phase_b(units2, gs2, topk_ids, inter, y, local_start, num_local, grid, int(pdl), int(fat))


def route_meta_size(routes: int) -> int:
    """int32 entries of wg_route's meta for ``routes`` (token, slot) pairs: 96 + 32 per block of 2048."""
    return 96 + 32 * max(1, (routes + 2047) // 2048)


def wg_route(
    topk_ids: torch.Tensor, meta: torch.Tensor, srt: torch.Tensor, local_ids: torch.Tensor, local_start: int,
    num_local: int,
) -> None:
    """Prefill build: the local routes sorted by expert, stable (srt[position] = token * 8 + slot; meta: counts [32],
    first positions [32], total, then scratch: route_meta_size entries) and the routes' local ids (-1: another
    rank's)."""
    _module().wg_route(topk_ids, meta, srt, local_ids, local_start, num_local)


def wg_gather(x: torch.Tensor, srt: torch.Tensor, xs: torch.Tensor, pos0: int, pos1: int) -> None:
    """Prefill build: xs[position] = x[token of the local route at that position] for the positions [pos0, pos1),
    each 64-column chunk in the order the weights' A fragments read K (wg_phase's B operand)."""
    _module().wg_gather(x, srt, xs, pos0, pos1)


def wg_phase(
    units: torch.Tensor, gs: torch.Tensor, x: torch.Tensor, meta: torch.Tensor, srt: torch.Tensor, out: torch.Tensor,
    num_local: int, grid: int, pb: bool,
) -> None:
    """Prefill build, one launch for the whole batch (wgmma grouped GEMM, the weights decoded into its register A
    operand): phase A (pb False) out[position] = SwiGLU(x[position] @ W13^T) with x = wg_gather's rows, phase B
    out[token * 8 + slot] = x[position] @ W2^T with x = phase A's out. x: contiguous [routes, 4096] (a TMA source)."""
    _module().wg_phase(units, gs, x, meta, srt, out, num_local, grid, int(pb))


__all__ = [
    "MAX_TOKENS",
    "UNIT_BYTES",
    "dequant_units",
    "load_module",
    "pack_units",
    "phase_a",
    "phase_b",
    "route_meta_size",
    "wg_gather",
    "wg_phase",
    "wg_route",
]
