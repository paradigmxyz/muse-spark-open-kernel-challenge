"""NVFP4 MoE experts on Hopper (SM90) from a decode-friendly packing.

Marlin's NVFP4 packing costs about 140 instructions per 512 bytes of weights
to decode, which bounds the expert GEMMs well below the memory bandwidth at
decode and verify batch sizes. After the weights are packed for Marlin, this
module re-packs each expert's weights and scales in place (the same bytes, no
second copy) into a layout that decodes with half the instructions.

The values are Marlin's: the same BF16 operands (up to an exact power of two),
FP32 accumulation, and Marlin's BF16 rounding points and global scales, then
SGLang's silu_and_mul arithmetic; only the FP32 summation order differs from
Marlin, and it is fixed. Small batches run on K-split weight-streaming mma.sync
kernels, larger ones on a persistent wgmma engine (measured faster than Marlin
and than a dequantize-once grouped GEMM from 33 up to 16K tokens on H200). All
work is planned on the device, so the path is CUDA graph safe.

Once re-packed, Marlin can no longer read a layer's weights, so every batch size
of that layer runs here; only layers the wgmma engine covers are re-packed.

Scope: SM90, BF16 activations, gated experts with hidden and intermediate size
4096 (the kernels are built for 4096 x 4096 expert GEMMs), at most 1023 local
experts, and block scales that are positive normal E4M3 values. Layers outside
that scope keep Marlin's layout and path; see is_nvfp4_hopper_moe_supported.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Hidden and intermediate size the kernels are built for.
_DIM = 4096
_MAX_EXPERTS = 1023
_SEG_OFF = 16
_SEG_ROWS = 16
# From this many tokens on (and with at most 32 local experts and top-k 8), the
# wgmma engine runs the experts: tokens are then spread over enough rows per
# expert for its 64-row m64nNk16 tiles to pay.
_WG_MIN_TOKENS = 33
_WG_MAX_EXPERTS = 32
# From this many expected rows per expert (tokens * top_k / global experts), the
# single-chain wgmma engine runs 128-token chunks (N up to 128): half the weight
# decoding per MMA; below it, 64-token chunks waste less on padding. On H200 the
# busiest rank (skewed routing, which sets the step time) gains from 20 rows;
# evenly routed ranks lose up to 7% between 20 and 40.
_WG_WIDE_MIN_ROWS = 20
# Work counters of the wgmma engine (zeroed once, reset by every launch).
_WG_COUNTERS = 16 + 2 * 32768
_wg_counters: dict = {}
# The wgmma engine's shared memory per CTA, with margin.
_MIN_SHARED_MEMORY_BYTES = 190 * 1024


@cache_once
def _jit_module() -> Module:
    # SiLU-and-mul in the up GEMM's epilogue is SGLang's silu_and_mul; build it
    # with the same flags so the activation is bit-identical.
    return load_jit(
        "nvfp4_hopper_moe",
        cuda_files=["moe/nvfp4_hopper_moe.cuh"],
        cuda_wrappers=[
            ("plan", "Nvfp4HopperMoeKernel::plan"),
            ("gemm", "Nvfp4HopperMoeKernel::gemm"),
            ("repack", "Nvfp4HopperMoeKernel::repack"),
            ("dequant", "Nvfp4HopperMoeKernel::dequant"),
            ("wg_plan", "Nvfp4HopperMoeKernel::wg_plan"),
            ("wg_fits", "Nvfp4HopperMoeKernel::wg_fits"),
            ("wg_gemm", "Nvfp4HopperMoeKernel::wg_gemm"),
        ],
        extra_cuda_cflags=["-O3", *get_activation_cuda_cflags()],
    )


@functools.lru_cache(maxsize=None)
def _device_supported(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    return (props.major, props.minor) == (9, 0) and (
        props.shared_memory_per_block_optin >= _MIN_SHARED_MEMORY_BYTES
    )


def is_nvfp4_hopper_moe_supported(
    device: torch.device, hidden_size: int, intermediate_size: int, num_experts: int
) -> bool:
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and hidden_size == _DIM
        and intermediate_size == _DIM
        and 0 < num_experts <= _MAX_EXPERTS
        and _device_supported(device.index or 0)
    )


def wg_counters(device: torch.device) -> torch.Tensor:
    """Allocated (zeroed) when a layer is re-packed, i.e. before any CUDA graph
    capture; every launch leaves it zero again."""
    key = device.index or 0
    if key not in _wg_counters:
        _wg_counters[key] = torch.zeros(_WG_COUNTERS, dtype=torch.int32, device=device)
    return _wg_counters[key]


def marlin_scales_supported(marlin_scales: torch.Tensor) -> bool:
    """The packed layout stores raw E4M3 codes of positive normal scales (Marlin's
    processed byte minus 0x78); layers with other scales keep Marlin's layout."""
    codes = marlin_scales.view(torch.uint8).int() - 0x78
    return bool(((codes >= 0x08) & (codes <= 0x7E)).all())


def repack_marlin_moe_weight_(
    weight: torch.Tensor, scale: torch.Tensor, rows: int, k: int, gated: bool
) -> None:
    """Re-pack Marlin-packed NVFP4 experts ``[E, K/16, 2 * rows]`` (int32) and
    their Marlin scales ``[E, K/16, rows]`` in place, one expert at a time
    (temporary memory: one expert)."""
    module = _jit_module()
    wg_counters(weight.device)
    tmp_w = torch.empty_like(weight[0])
    tmp_s = torch.empty_like(scale[0])
    for e in range(weight.shape[0]):
        tmp_w.copy_(weight[e])
        tmp_s.copy_(scale[e])
        module.repack(tmp_w, tmp_s, weight[e], scale[e], rows, k, gated)


def dequantize_nvfp4_hopper(
    weight: torch.Tensor,
    scale: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    first_expert: int,
    rows: int,
    k: int,
    gated: bool,
) -> None:
    """``out[i]`` = BF16 ``[rows, k]`` operands of expert ``first_expert + i``, the
    values Marlin computes with (global scale not applied); for tests and
    debugging. Experts whose ``offsets`` range is empty are skipped (pass an
    empty tensor to decode all)."""
    _jit_module().dequant(weight, scale, offsets, out, first_expert, rows, k, gated)


def nvfp4_hopper_moe_experts(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
    wgmma_two_chains: bool = True,
    num_global_experts: int = 0,
    slot_addr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Un-combined expert outputs ``[num_tokens, top_k, hidden]`` in BF16 from
    re-packed weights; computes what Marlin's up GEMM, silu_and_mul and down GEMM
    compute. ``local_topk_ids`` holds local expert ids or -1; rows of those slots
    are left undefined, as in the Marlin path. ``wgmma_two_chains``: from 33
    tokens, sum the even and the odd k16 steps in two FP32 chains instead of
    one. ``num_global_experts``: for the chunk size of large batches (0: the
    local experts). ``slot_addr``: int64 ``[6, 32]`` per-slot addresses of the
    w13 then w2 weights, block scales and global scale (0: own expert), for
    experts lent by other ranks (layers/moe/expert_share.py)."""
    num_tokens = hidden_states.shape[0]
    top_k = local_topk_ids.shape[1]
    num_experts = w13_weight.shape[0]
    device = hidden_states.device
    num_pairs = num_tokens * top_k
    module = _jit_module()

    if num_tokens >= _WG_MIN_TOKENS and wgmma_engine_supported(num_experts, top_k):
        return _wg_experts(hidden_states, local_topk_ids, w13_weight, w13_weight_scale, w13_weight_scale_2,
                           w2_weight, w2_weight_scale, w2_weight_scale_2, wgmma_two_chains,
                           num_global_experts or num_experts, slot_addr)  # fmt: skip
    segments = num_pairs // _SEG_ROWS + min(num_pairs, num_experts) + 1
    meta = torch.empty(_SEG_OFF + 4 * segments, dtype=torch.int32, device=device)
    pair_tok = torch.empty(num_pairs, dtype=torch.int32, device=device)
    pair_orig = torch.empty(num_pairs, dtype=torch.int32, device=device)
    module.plan(local_topk_ids.reshape(-1), meta, pair_tok, pair_orig, num_experts, top_k)
    inter = torch.empty(num_pairs, _DIM, dtype=torch.bfloat16, device=device)
    module.gemm(
        1, w13_weight, w13_weight_scale, w13_weight_scale_2, hidden_states,
        meta, pair_tok, pair_orig, inter, num_tokens,
    )  # fmt: skip
    out = torch.empty(num_pairs, _DIM, dtype=torch.bfloat16, device=device)
    module.gemm(
        2, w2_weight, w2_weight_scale, w2_weight_scale_2, inter,
        meta, pair_tok, pair_orig, out, num_tokens,
    )  # fmt: skip
    return out.view(num_tokens, top_k, _DIM)


def wgmma_engine_supported(num_experts: int, top_k: int) -> bool:
    """Whether batches of 33 tokens or more run on the wgmma engine (else on the
    mma.sync kernels, which are slower there). Its CTAs wait on each other, so
    all of them must fit on the GPU at once (checked once per device)."""
    return num_experts <= _WG_MAX_EXPERTS and top_k == 8 and _wg_fits(torch.cuda.current_device())


@functools.lru_cache(maxsize=None)
def _wg_fits(device_index: int) -> bool:
    return bool(_jit_module().wg_fits(device_index))


def wgmma_two_chains(
    num_tokens: int, top_k: int, num_global_experts: int, single_chain_min_rows: int
) -> bool:
    """Two accumulator chains in the wgmma engine (shorter FP32 chains: about
    half the difference to Marlin's results of one chain) unless experts expect at least
    ``single_chain_min_rows`` rows (0: always two chains). Depends only on the
    shapes, so CUDA graph capture fixes it per batch size."""
    if single_chain_min_rows <= 0:
        return True
    return num_tokens * top_k < single_chain_min_rows * num_global_experts


def _wg_experts(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
    two_chains: bool,
    num_global_experts: int,
    slot_addr: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    device = hidden_states.device
    pmax = num_tokens * 8
    ppad = pmax + 128  # activation slabs read up to 7 rows past an expert's last pair
    module = _jit_module()
    meta = torch.empty(320 + 32 * 32, dtype=torch.int32, device=device)
    counters = wg_counters(device)
    pair_tok, pair_orig = torch.empty(2, pmax, dtype=torch.int32, device=device)
    wide = num_tokens * 8 >= _WG_WIDE_MIN_ROWS * num_global_experts
    chunk = 32 if two_chains else (128 if wide else 64)
    module.wg_plan(local_topk_ids.reshape(-1), meta, pair_tok, pair_orig, counters, 8, chunk)
    # Chunk-major activation slabs [64 K chunks][ppad][64]: gathered x, then inter.
    xg = torch.empty(64 * ppad * 64, dtype=torch.bfloat16, device=device)
    inter = torch.empty(64 * ppad * 64, dtype=torch.bfloat16, device=device)
    out = torch.empty(pmax, _DIM, dtype=torch.bfloat16, device=device)
    for mode, w, s, gs, act in (
        (1, w13_weight, w13_weight_scale, w13_weight_scale_2, xg),
        (2, w2_weight, w2_weight_scale, w2_weight_scale_2, inter),
    ):
        slots = 0 if slot_addr is None else slot_addr[3 * (mode - 1)].data_ptr()
        module.wg_gemm(
            mode, w, s, gs, act, meta, counters, inter, out, hidden_states,
            pair_tok, pair_orig, ppad, pmax, chunk, slots,
        )  # fmt: skip
    return out.view(num_tokens, 8, _DIM)
