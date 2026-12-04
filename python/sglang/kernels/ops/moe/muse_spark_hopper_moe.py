"""Hopper NVFP4 MoE engines for Muse Spark: one weight bank, a decode and a prefill kernel.

Both engines reproduce stock Marlin W4A16 numerics (BF16-rounded accumulator times the BF16 global
scale, fast-math SwiGLU) and return the per-slot BF16 expert rows [T, 8, H] the stock post-expert
finalize consumes. The bank replaces Marlin's repacked weights, so it is built once per layer at
load time and the native parameters keep their names and shapes as views into it; see
``nvfp4_common.cuh`` for its layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_LOCAL_EXPERTS = 32
HIDDEN = 4096
TOP_K = 8
# The decode engine stages at most 4096 (token, slot) pairs; above this the prefill engine runs.
MAX_DECODE_TOKENS = 256
_MAX_SLOTS = 4096
_META_INTS = 160
_NAT_MAX_PAIRS = 512
_NAT_SPLITS = 4


@cache_once
def _decode_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "muse_spark_nvfp4_decode",
        *args,
        cuda_files=["muse_spark/nvfp4_decode.cuh"],
        cuda_wrappers=[
            ("run", f"MuseNvfp4DecodeMoe<{args}>::run"),
            ("pack", "MuseNvfp4PackBank::run"),
        ],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _prefill_module() -> Module:
    return load_jit(
        "muse_spark_nvfp4_prefill",
        cuda_files=["muse_spark/nvfp4_prefill.cuh"],
        cuda_wrappers=[("run", "MuseNvfp4PrefillMoe::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def build_modules() -> None:
    """Compile both engines now, so neither nvcc build lands inside a request."""
    _decode_module()
    _prefill_module()


def marlin_scale_bytes(scale: torch.Tensor) -> torch.Tensor:
    """E4M3 block scales to the bytes stock ``nvfp4_marlin_process_scales`` keeps, per element."""
    shifted = (scale.to(torch.half) * 128).view(torch.int16) << 1
    return shifted.view(torch.uint8)[..., 1::2]


@cache_once
def _scale_lut(device_index: int) -> torch.Tensor:
    codes = torch.arange(
        256, dtype=torch.uint8, device=torch.device("cuda", device_index)
    )
    return marlin_scale_bytes(codes.view(torch.float8_e4m3fn)).contiguous()


def pack_nvfp4_bank(
    weight: torch.Tensor, scale: torch.Tensor, *, gate_up: bool
) -> torch.Tensor:
    """Repack [E, rows, K/2] E2M1 codes and [E, rows, K/16] E4M3 scales into one engine bank.

    ``gate_up``: the rows are W13's [gate; up]. The bank has the inputs' total byte count.
    """
    num_experts, rows, half_k = weight.shape
    assert half_k * 2 == HIDDEN and rows % 16 == 0, (rows, half_k)
    bank = torch.empty(
        weight.numel() + scale.numel(), dtype=torch.uint8, device=weight.device
    )
    _decode_module().pack(
        weight.contiguous(),
        scale.contiguous().view(torch.uint8),
        _scale_lut(weight.device.index),
        bank,
        gate_up,
    )
    return bank


@torch.no_grad()
def adopt_bank_storage(
    bank: torch.Tensor, weight: torch.nn.Parameter, scale: torch.nn.Parameter
) -> None:
    """Point the native weight and scale parameters at disjoint views of their bank.

    Names, shapes and dtypes stay registered unchanged while the unpacked tensors are freed; the
    views hold bank bytes, so only the engines read them.
    """
    num_weight = weight.numel() * weight.element_size()
    assert bank.numel() == num_weight + scale.numel() * scale.element_size()
    weight.data = bank[:num_weight].view(weight.dtype).view(weight.shape)
    scale.data = bank[num_weight:].view(scale.dtype).view(scale.shape)


class DecodeWorkspace:
    """Scratch the decode engine shares across all layers of one device.

    ``iws`` must start at zero; the engine leaves its counters zero between calls.
    """

    def __init__(self, device: torch.device):
        self.xs = torch.empty(_MAX_SLOTS * HIDDEN, dtype=torch.bfloat16, device=device)
        self.inter = torch.empty_like(self.xs)
        # FP32 partials of the W2 k pieces; every entry the combine reads is written first.
        self.yw = torch.empty(
            _NAT_SPLITS * _NAT_MAX_PAIRS * HIDDEN, dtype=torch.float32, device=device
        )
        self.iws = torch.zeros(
            _META_INTS + _MAX_SLOTS + 128, dtype=torch.int32, device=device
        )


@cache_once
def decode_workspace(device_index: int) -> DecodeWorkspace:
    """One workspace per device; allocate it before CUDA graph capture."""
    return DecodeWorkspace(torch.device("cuda", device_index))


def nvfp4_experts(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    banks: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    workspace: DecodeWorkspace,
) -> torch.Tensor:
    """Per-slot BF16 expert rows [T, 8, H] for local expert ids [T, 8] (-1: not on this rank)."""
    w13, w2, g13, g2 = banks
    num_tokens = hidden_states.shape[0]
    if num_tokens <= MAX_DECODE_TOKENS:
        out = hidden_states.new_empty((num_tokens, TOP_K, HIDDEN))
        _decode_module().run(
            hidden_states,
            local_topk_ids,
            w13,
            w2,
            g13,
            g2,
            workspace.xs,
            workspace.inter,
            workspace.yw,
            workspace.iws,
            out,
            0,
        )
        return out
    rcap = num_tokens * TOP_K + 256
    device = hidden_states.device
    atoms = torch.empty((HIDDEN // 64, rcap, 64), dtype=torch.bfloat16, device=device)
    inter = torch.empty_like(atoms)
    # W2 writes its output after W13 has read the atoms for the last time.
    out = atoms.view(-1)[: num_tokens * TOP_K * HIDDEN].view(num_tokens, TOP_K, HIDDEN)
    route = torch.empty(num_tokens * TOP_K, dtype=torch.int32, device=device)
    counts = torch.zeros(NUM_LOCAL_EXPERTS + 1, dtype=torch.int32, device=device)
    plan = torch.empty(98, dtype=torch.int32, device=device)
    row_slot = torch.empty(rcap, dtype=torch.int32, device=device)
    _prefill_module().run(
        hidden_states,
        local_topk_ids,
        w13,
        w2,
        g13,
        g2,
        atoms,
        inter,
        route,
        counts,
        plan,
        row_slot,
        out,
        0,
    )
    return out
