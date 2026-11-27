"""Muse Spark routed experts on Hopper: one fused NVFP4 W4A16 kernel (``muse_spark/w4a16_moe.cuh``).

The kernel reads the experts in its own layout ("WGS"), which ``pack_muse_spark_w4a16`` builds from the
checkpoint's NVFP4 tensors by permuting bits, bytes and rows only: the stored values are the checkpoint's.
``muse_spark_w4a16_dequant`` expands one expert of that layout into the dense bf16 operand of a cuBLAS GEMM.

Fixed shapes: expert hidden 4096, expert intermediate 4096, top-8, at most 32 local experts, sm_90a.

The kernel and this packing derive from alygg77/okc-muse-spark-kernels and vjeux/okc-2026 (Apache-2.0); see the
notice in the kernel source.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import tvm_ffi

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
# The fused kernel's dequantized weights carry 2^-62 (e2m1 * 2^-126 times e4m3 * 2^64): a dense GEMM over the
# expanded operand is scaled back by the global scale times this.
DEQUANT_SCALE = 2.0**62


@cache_once
def _jit_module() -> Module:
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("the Muse Spark W4A16 MoE kernel needs an sm_90 (Hopper) device")
    return load_jit(
        "muse_spark_w4a16_moe",
        cuda_files=["muse_spark/w4a16_moe.cuh"],
        cuda_wrappers=[
            ("run", "MuseSparkW4A16Moe::run"),
            ("dequant_gate_up", "MuseSparkW4A16Moe::dequant_gate_up"),
            ("dequant_down", "MuseSparkW4A16Moe::dequant_down"),
            ("workspace_numel", "MuseSparkW4A16Moe::workspace_numel"),
            ("max_tokens", "MuseSparkW4A16Moe::max_tokens"),
        ],
    )


def muse_spark_w4a16_max_tokens() -> int:
    """Most tokens one ``muse_spark_w4a16_moe`` call takes (larger batches are split by the caller)."""
    return int(_jit_module().max_tokens())


_WORKSPACES: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def muse_spark_w4a16_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kernel's workspaces on ``device``, zero-filled at first use and then left ready by every call.

    Shared by every layer and call on the device (one rank's calls run in stream order). Create it before
    graph capture, on the stream that will own it.
    """
    ws = _WORKSPACES.get(device.index)
    if ws is None:
        module = _jit_module()
        ws = tuple(
            torch.zeros(int(module.workspace_numel(i)), dtype=dtype, device=device)
            for i, dtype in enumerate((torch.int32, torch.float32, torch.bfloat16))
        )
        _WORKSPACES[device.index] = ws
    return ws


def muse_spark_w4a16_moe(
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    local_expert_offset: int,
    eps: float,
) -> torch.Tensor:
    """``out[t] = sum over local routes s of topk_weights[t, s] * RMSNorm(norm_weight * expert_s(x[t]))``.

    ``w13`` / ``w2`` are uint8 [local experts, bytes] in the WGS layout, ``gs13`` / ``gs2`` the fp32 global
    scales, ``norm_weight`` the post-expert norm's effective bf16 weight (weight-first form). ``hidden_states``
    is bf16 [T, 4096] with T <= ``muse_spark_w4a16_max_tokens()``; ``topk_ids`` int32 [T, 8] global ids, 16-byte
    aligned; ``topk_weights`` fp32 [T, 8]; ``out`` bf16 or fp32 [T, 4096]. Routes to other ranks' experts add
    nothing. CUDA-graph capturable.
    """
    workspace = muse_spark_w4a16_workspace(hidden_states.device)
    with tvm_ffi.use_torch_stream():
        _jit_module().run(
            w13,
            w2,
            gs13,
            gs2,
            norm_weight,
            *workspace,
            hidden_states,
            topk_ids,
            topk_weights,
            out,
            local_expert_offset,
            eps,
        )
    return out


def muse_spark_w4a16_dequant(
    packed: torch.Tensor, out: torch.Tensor, expert: int, *, gate_up: bool, max_blocks: int = 0
) -> torch.Tensor:
    """Expand local expert ``expert`` of a WGS-packed matrix into its dense bf16 operand ``out``.

    ``out`` is [8192, 4096] (``gate_up``: gate rows then up rows, as in the checkpoint) or [4096, 4096], with
    each value ``DEQUANT_SCALE`` times smaller than the checkpoint's e2m1 * e4m3 product (exact in bf16). It
    launches on the current torch stream: tvm_ffi takes the stream of a call from its tensor arguments' framework,
    over any tvm_ffi stream context, so the large-batch loop moves it by switching the torch stream alone.
    ``max_blocks`` caps the grid (0: one block per 8 of the matrix's pieces), so that a dequant overlapping a
    GEMM on another stream occupies a few SMs only; the result is the same for every grid.
    """
    module = _jit_module()
    (module.dequant_gate_up if gate_up else module.dequant_down)(packed, out, expert, max_blocks)
    return out


# ------------------------------------------------------------------------------ packing
# Word bits of the 4 code bits of each of the 8 e2m1 codes of one A-fragment word, per (register, upper half).
# The kernel's dq4() extracts register r with r0 = q & M, r1 = (q << 4) & M, r2 = rotl(q, 10) & M,
# r3 = ((q << 6) & 0x80C080C0) | (rotl(q, 14) & 0x01000100), M = 0x81C081C0, putting a code's bits at bf16 bits
# 6, 7, 8 (magnitude) and 15 (sign) of its half: the value e2m1 * 2^-126.
def _code_bit_positions() -> dict[tuple[int, int], tuple[int, ...]]:
    positions = {
        (reg, up): tuple(
            (target + 16 * up + (0, 28, 22, 18 if bit == 2 else 26)[reg]) % 32
            for bit, target in enumerate((6, 7, 8, 15))
        )
        for reg in range(4)
        for up in range(2)
    }
    assert sorted(sum(positions.values(), ())) == list(range(32))
    return positions


_CODE_BITS = _code_bit_positions()
# A-fragment registers as (row half h: rows g / g + 8, k half kh: k 2t.. / 2t + 8..).
_REG_ROW_K = ((0, 0), (1, 0), (0, 1), (1, 1))


def _kperm(device: torch.device) -> torch.Tensor:
    """KPERM3: stage position p -> stage column. Lane t's columns of k16 step j in every 4-step load group are
    then exactly the 16-column scale block 4 t + j, so a lane's scales for a stage come in one load."""
    p = torch.arange(256, device=device)
    s, c = p >> 4, p & 15
    return 16 * (4 * ((c >> 1) & 3) + (s & 3)) + 4 * (s >> 2) + ((c & 1) | ((c >> 3) << 1))


def _gate_up_rows(intermediate: int, device: torch.device) -> torch.Tensor:
    """Packed row order of the [gate; up] matrix: 16-row block b holds gate rows c(8 b .. 8 b + 7) then the
    matching up rows, c(P) = 256 (P >> 8) + KPERM3(P & 255), so that phase A writes phase B's K order."""
    positions = torch.arange(intermediate, device=device)
    cols = (positions >> 8) * 256 + _kperm(device)[positions & 255]
    return torch.stack((cols.view(-1, 8), intermediate + cols.view(-1, 8)), 1).reshape(-1)


def _pack_expert(codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert's matrix (codes uint8 [R, 2048], two e2m1 per byte, low nibble first; e4m3 scales [R, 256])
    -> WGS bytes [R / 256 units][16 stages][4 warpgroups][8 KB codes + 1 KB scales]."""
    num_rows = rows.numel()
    units = num_rows // 256
    nib = torch.stack((codes & 0xF, codes >> 4), -1).view(codes.shape[0], 16, 256)
    nib = nib.index_select(2, _kperm(codes.device)).index_select(0, rows)
    # row = 256 unit + 64 warpgroup + 16 warp + 8 h + g; stage k = 256 (2 w + c_hi) + 64 c_lo... as the k16 step
    # (2 w + c_hi, c_lo, s) and column 8 kh + 2 t + e: one word per (unit, stage, warpgroup, c_lo = load group,
    # warp, lane = 4 g + t, s = word), holding the 8 codes (h, kh, e)
    nib = nib.view(units, 4, 4, 2, 8, 8, 2, 4, 4, 2, 4, 2)
    nib = nib.permute(0, 5, 6, 1, 7, 2, 4, 10, 8, 3, 9, 11).contiguous()
    words = torch.zeros(nib.shape[:-3], dtype=torch.int64, device=codes.device)
    for (reg, up), positions in _CODE_BITS.items():
        h, kh = _REG_ROW_K[reg]
        code = nib[..., h, kh, up].to(torch.int64)
        for bit, pos in enumerate(positions):
            words |= ((code >> bit) & 1) << pos
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    code_bytes = words.view(torch.uint8).view(units, 16, 4, 8192)
    sf = scales.view(torch.uint8).index_select(0, rows).view(units, 4, 4, 2, 8, 16, 4, 4)
    sf = sf.permute(0, 5, 1, 2, 4, 6, 7, 3).reshape(units, 16, 4, 1024)
    return torch.cat((code_bytes, sf), dim=3).view(-1)


def pack_muse_spark_w4a16(
    codes: torch.Tensor, scales: torch.Tensor, out: torch.Tensor, *, gate_up: bool
) -> None:
    """Repack every local expert of one NVFP4 matrix into the WGS layout, into ``out`` (uint8 [experts, bytes]).

    ``codes`` uint8 [experts, rows, 2048] and ``scales`` float8_e4m3fn [experts, rows, 256] as the checkpoint
    stores them; ``gate_up`` selects the [gate; up] matrix (rows 8192) over the down matrix (rows 4096).
    """
    num_rows = codes.shape[1]
    rows = (
        _gate_up_rows(num_rows // 2, codes.device)
        if gate_up
        else torch.arange(num_rows, device=codes.device)
    )
    for expert in range(codes.shape[0]):
        out[expert].copy_(_pack_expert(codes[expert], scales[expert], rows))


def wgs_scales_exact(codes: torch.Tensor, scales: torch.Tensor) -> bool:
    """Whether the kernel's PRMT scale decode reproduces every block: it is exact for positive normal e4m3
    bytes (0x08..0x7E) only, so any other scale byte must belong to a block of zero codes."""
    sf = scales.view(torch.uint8)
    bad = (sf < 0x08) | (sf > 0x7E)
    if not bool(bad.any()):
        return True
    blocks = codes.view(*codes.shape[:-1], codes.shape[-1] // 8, 8)
    return not bool((bad & ((blocks & 0x77) != 0).any(-1)).any())
