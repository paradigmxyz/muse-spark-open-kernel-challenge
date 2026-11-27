# SPDX-License-Identifier: Apache-2.0
"""Muse Spark verify-step experts (up to 256 tokens) on the K256 bank, with Marlin's arithmetic.

The bank holds the 32 local experts as 64-row x 256-column pieces of 9216 bytes, W13's gate and up
rows interleaved by 8; blocks whose E4M3 scale is zero or subnormal get zero codes, as the stock's
decode makes them zero. The kernel rounds where the stock Marlin path rounds: BF16(BF16(acc) * gs)
after each GEMM, gate and up apart, and SiLU * up as the stock's fast-math silu_and_mul; its output,
one BF16 row per local (token, slot), goes to the stock's fused_post_expert_norm_weighted_sum.
The caller owns one workspace per serialized stream, allocated and warmed before graph capture; a
call allocates nothing and does not synchronize with the host.
"""

import logging
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

MAX_TOKENS = 256
_EXPERTS, _HIDDEN, _INTER = 32, 4096, 4096
# Shared with verify_moe.cuh's buffers: tiles of inter and gathered x, the flags of inter's row
# blocks (a tile an expert of up to 8 pairs, one a 32 pairs of each larger expert; 16 slices of 8
# row blocks a tile), route's counts, offsets and pair maps.
_TILE_ELEMENTS = (8 * MAX_TOKENS + _EXPERTS * 128) * 16 * (256 + 8)
_READY_ELEMENTS = (2 * _EXPERTS + 8 * MAX_TOKENS // 32) * 16 * 8
# route: the experts' counts and offsets, then each pair's token and each slot's pair, 8 T apiece.
_ROUTE_HEADER = 72
_ROUTE_ELEMENTS = _ROUTE_HEADER + 16 * MAX_TOKENS + 8


class VerifyBank(msgspec.Struct, frozen=True, kw_only=True):
    w13: torch.Tensor
    w2: torch.Tensor
    gs13: torch.Tensor
    gs2: torch.Tensor


class VerifyWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    sm_count: int
    inter: torch.Tensor
    gathered: torch.Tensor
    expert_outputs: torch.Tensor
    slot_of: torch.Tensor
    route: torch.Tensor
    ready: torch.Tensor


@cache_once
def _jit_module() -> "Module":
    return load_jit(
        "muse_spark_verify_moe",
        cuda_files=["muse_spark/verify_moe.cuh"],
        cuda_wrappers=[("run", "sglang::muse_verify_moe"), ("repack", "sglang::muse_verify_repack")],
        extra_cuda_cflags=["-O3"],
    )


def _global_scale(gs: torch.Tensor) -> torch.Tensor:
    # The stock's Marlin branch keeps W13's gate column and rounds both scales through BF16.
    gs = gs[:, 0] if gs.dim() == 2 else gs
    return gs.reshape(_EXPERTS).bfloat16().float().contiguous()


def pack_verify_bank(
    *,
    gate_up_proj: torch.Tensor,
    gate_up_sf: torch.Tensor,
    gs13: torch.Tensor,
    down_proj: torch.Tensor,
    down_sf: torch.Tensor,
    gs2: torch.Tensor,
) -> VerifyBank:
    """The bank from a layer's native ModelOpt NVFP4 tensors: gate_up_proj [32, 8192, 2048] and
    down_proj [32, 4096, 2048] uint8 (two E2M1 codes a byte, low nibble first), their E4M3 block
    scales [32, R, 256], and the global scales (W13's [32] or [32, 2], W2's [32]).

    Raises ValueError on negative or NaN block scales, which the bank cannot hold; the layer then
    stays on the stock path. Synchronizes once to log the blocks whose codes were zeroed."""
    if torch.cuda.get_device_capability(gate_up_proj.device) != (9, 0):
        raise ValueError("verify MoE requires Hopper sm_90a")
    counts = torch.zeros(2, dtype=torch.int32, device=gate_up_proj.device)
    banks = []
    for codes, sf, rows, swiglu in (
        (gate_up_proj, gate_up_sf, 2 * _INTER, 1),
        (down_proj, down_sf, _HIDDEN, 0),
    ):
        if codes.shape != (_EXPERTS, rows, _HIDDEN // 2) or sf.shape != (_EXPERTS, rows, _HIDDEN // 16):
            raise ValueError(f"expected codes [32, {rows}, 2048] and scales [32, {rows}, 256]")
        bank = torch.empty((_EXPERTS, rows // 64, 16, 9216), dtype=torch.uint8, device=codes.device)
        _jit_module().repack(codes.contiguous(), sf.contiguous().view(torch.uint8), bank, counts, swiglu)
        banks.append(bank)
    zeroed, invalid = counts.tolist()
    if invalid:
        raise ValueError(f"verify MoE bank: {invalid} blocks with negative or NaN scales")
    if zeroed:
        logger.info("verify MoE bank: %d blocks with zero or subnormal scales, their codes zeroed", zeroed)
    return VerifyBank(w13=banks[0], w2=banks[1], gs13=_global_scale(gs13), gs2=_global_scale(gs2))


def allocate_verify_workspace(*, device: torch.device) -> VerifyWorkspace:
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise ValueError("verify MoE requires Hopper sm_90a")
    _jit_module()
    return VerifyWorkspace(
        sm_count=torch.cuda.get_device_properties(device).multi_processor_count,
        inter=torch.empty(_TILE_ELEMENTS, dtype=torch.bfloat16, device=device),
        gathered=torch.empty(_TILE_ELEMENTS, dtype=torch.bfloat16, device=device),
        expert_outputs=torch.empty((MAX_TOKENS, 8, _HIDDEN), dtype=torch.bfloat16, device=device),
        slot_of=torch.empty(8 * MAX_TOKENS, dtype=torch.int32, device=device),
        route=torch.empty(_ROUTE_ELEMENTS, dtype=torch.int32, device=device),
        # The route kernel zeroes the flags a call uses.
        ready=torch.empty(_READY_ELEMENTS, dtype=torch.int32, device=device),
    )


def verify_expert_outputs(
    *,
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    local_start: int,
    bank: VerifyBank,
    workspace: VerifyWorkspace,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, 8, 4096] BF16 for x [T, 4096] BF16 and the router's expert_ids [T, 8] int32, of which
    local_start..local_start + 31 are the bank's experts (the other slots' rows are left as they
    were), and [T, 8] int32, negative on those other slots; views of the workspace, live until
    its next call."""
    tokens = x.shape[0]
    if tokens > MAX_TOKENS:
        raise ValueError(f"verify MoE takes up to {MAX_TOKENS} tokens")
    if x.shape != (tokens, _HIDDEN) or expert_ids.shape != (tokens, 8):
        raise ValueError("expected x[T,4096] and expert_ids[T,8]")
    if x.dtype != torch.bfloat16 or expert_ids.dtype != torch.int32:
        raise TypeError("expected BF16 activations and int32 expert IDs")
    if not x.is_contiguous() or not expert_ids.is_contiguous():
        raise ValueError("expected contiguous x and expert_ids")
    output = workspace.expert_outputs[:tokens]
    first = _ROUTE_HEADER + 8 * tokens
    slot_pairs = workspace.route[first : first + 8 * tokens].view(tokens, 8)
    if tokens:
        _jit_module().run(
            bank.w13, bank.w2, bank.gs13, bank.gs2, x, expert_ids, output,
            workspace.inter, workspace.gathered, workspace.slot_of, workspace.route,
            workspace.ready, local_start, workspace.sm_count,
        )
    return output, slot_pairs
