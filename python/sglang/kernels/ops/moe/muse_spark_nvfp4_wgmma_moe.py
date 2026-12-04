"""NVFP4 W4A16 routed experts for Muse Spark on Hopper, fused with the post-expert norm.

A Hopper replacement for the Marlin W4A16 expert path of ``MuseSpark1xFp4Experts``
(two ``moe_wna16_marlin_gemm`` calls, ``silu_and_mul`` and the post-expert-norm
weighted sum). It computes the same math -- NVFP4 weights dequantized to bf16,
fp32 accumulation, SwiGLU, the weight-first post-expert RMSNorm and the top-k sum --
in one persistent RS-wgmma kernel plus a small combine kernel
(``jit/csrc/moe/muse_spark_nvfp4_wgmma_moe.cuh``).

Supported layer shape: 32 local experts, expert hidden and intermediate size 4096,
top-k 8, bf16 activations, SM90. ``pack_experts`` returns None for weights it cannot
represent exactly (block scales outside the positive normal e4m3 range), and the
caller keeps Marlin for that layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
INTERMEDIATE = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8

# Mirrors KC<BIG> in the CUDA source.
_JOB_SLOTS = {0: 448, 1: 1152}
# The 64-token config stages routing in shared memory: at most 3072 tokens.
_SMALL_CONFIG_MAX_ROUTES = 24576
# The 128-token config re-reads x less often; it wins from about 2K tokens up.
_BIG_CONFIG_MIN_TOKENS = 2048
# Larger batches run in slices: each call's job table holds at most 1152 jobs, and the
# scratch (x slices, inter, y) grows with the slice.
_MAX_TOKENS_PER_CALL = 16384

# Source bit of (mantissa, exp bit 0, exp bit 1, sign) of each e2m1 code inside the
# stored 32-bit word, for the 4 bf16x2 A-fragment registers (a) and their halves; the
# kernel's dq4 recovers each register with one mask (see the CUDA source).
_CODE_BIT_POSITIONS = [
    ((6, 7, 8, 15), (22, 23, 24, 31)),  # v0 = q & M
    ((2, 3, 4, 11), (18, 19, 20, 27)),  # v1 = (q << 4) & M
    ((28, 29, 30, 5), (12, 13, 14, 21)),  # v2 = rotl(q, 10) & M
    ((0, 1, 10, 9), (16, 17, 26, 25)),  # v3 = (q << 6) & 0x80C080C0 | (q >> 2) & 0x01000100
]
# The kernel decodes a block-scale byte with one byte permute and one integer
# multiply-add, which is exact for positive normal e4m3 values only.
_MIN_NORMAL_E4M3 = 0x08
_MAX_E4M3 = 0x7E
_ONE_E4M3 = 0x38


def _pack_codes(w: torch.Tensor) -> torch.Tensor:
    """uint8 [N, K/2] (low nibble = even k) -> uint8 [N/16, K/64, 32 lanes, 16 B] in
    m16n8k16 A-fragment order, with the code bits placed for dq4."""
    n, k = w.shape[0], w.shape[1] * 2
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, k)
    # [mt, hi, g, c, t, s, e_hi, e_lo] -> [mt, c, g, t, s, e_hi, hi, e_lo]
    c = (
        codes.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
        .permute(0, 3, 2, 4, 5, 6, 1, 7)
        .reshape(-1, 8)
        .int()
    )
    word = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for el in range(8):
        reg, half = el // 2, el % 2
        for bit, pos in enumerate(_CODE_BIT_POSITIONS[reg][half]):
            word |= ((c[:, el] >> bit) & 1).long() << pos
    word = torch.where(word >= 2**31, word - 2**32, word).int()
    return word.view(torch.uint8)


def _pack_scales(sf: torch.Tensor) -> torch.Tensor:
    """e4m3 bytes [N, K/16] -> uint8 [N/16, K/512, 32 lanes, 8 chunks, 2 (rows g, g + 8)]."""
    n, kg = sf.shape
    s = sf.view(n // 16, 2, 8, kg // 32, 8, 4).permute(0, 3, 2, 5, 4, 1)
    return s.reshape(-1)


def _pack_stages(codes: torch.Tensor, scales: torch.Tensor, rows: int) -> torch.Tensor:
    """Regroup per 256-row unit, per 256-K stage, per consumer warpgroup: 8192 B of
    codes [chunk][warp][lane][16 B] then 1024 B of scales [warp][lane][chunk][2]."""
    units = rows // 256
    c = codes.view(units, 4, 4, 16, 4, 32, 16).permute(0, 3, 1, 4, 2, 5, 6)
    c = c.reshape(units, 16, 4, 8192)
    s = scales.view(units, 4, 4, 8, 32, 2, 4, 2).permute(0, 3, 5, 1, 2, 4, 6, 7)
    s = s.reshape(units, 16, 4, 1024)
    return torch.cat([c, s], 3).reshape(-1)


def _normalize_zero_blocks(
    w: torch.Tensor, sf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A block whose scale is +-0 dequantizes to zeros whatever its codes are; give it
    zero codes and scale 1.0 instead, which dequantizes to the same zeros."""
    sf_bytes = sf.view(torch.uint8)
    zero = (sf_bytes & 0x7F) == 0
    if not bool(zero.any()):
        return w, sf_bytes
    w = w.masked_fill(zero.repeat_interleave(8, dim=-1), 0)
    return w, sf_bytes.masked_fill(zero, _ONE_E4M3)


def _scales_supported(sf_bytes: torch.Tensor) -> bool:
    return bool(((sf_bytes >= _MIN_NORMAL_E4M3) & (sf_bytes <= _MAX_E4M3)).all())


def is_supported_shape(
    num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        num_local_experts == NUM_LOCAL_EXPERTS
        and hidden_size == HIDDEN
        and intermediate_size == INTERMEDIATE
        and top_k == TOP_K
    )


def _pack_rows(w: torch.Tensor, sf: torch.Tensor, out: torch.Tensor) -> bool:
    """Pack one expert's rows into ``out``; False if a block scale is unsupported."""
    w, sf_bytes = _normalize_zero_blocks(w, sf)
    if not _scales_supported(sf_bytes):
        return False
    out.copy_(_pack_stages(_pack_codes(w), _pack_scales(sf_bytes), w.shape[0]))
    return True


def _gate_up_rows(inter: int, device: torch.device) -> torch.Tensor:
    # Interleave gate and up rows by 8, so one 16-row tile carries 8 gate rows and the
    # matching 8 up rows and SwiGLU runs in the GEMM1 epilogue.
    rb = torch.arange(inter // 8, device=device)
    g = torch.arange(8, device=device)
    return torch.stack((8 * rb[:, None] + g, inter + 8 * rb[:, None] + g), 1).reshape(-1)


def _pack_gate_up(w13: torch.Tensor, w13_scale: torch.Tensor, out: torch.Tensor) -> bool:
    rows = _gate_up_rows(w13.shape[1] // 2, w13.device)
    size = w13[0].numel() + w13_scale[0].numel()
    return all(
        _pack_rows(w13[e][rows], w13_scale[e][rows], out[e * size : (e + 1) * size])
        for e in range(w13.shape[0])
    )


def _pack_down(w2: torch.Tensor, w2_scale: torch.Tensor, out: torch.Tensor) -> bool:
    size = w2[0].numel() + w2_scale[0].numel()
    return all(
        _pack_rows(w2[e], w2_scale[e], out[e * size : (e + 1) * size])
        for e in range(w2.shape[0])
    )


@torch.no_grad()
def pack_experts(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Repack checkpoint NVFP4 experts for the kernel, losslessly.

    w13 uint8 [E, 2I, H/2] (gate rows, then up rows), w13_scale e4m3 [E, 2I, H/16],
    w2 uint8 [E, H, I/2], w2_scale e4m3 [E, H, I/16]. Returns the packed (w13, w2)
    byte tensors (same size as codes + scales), or None if some block scale is not
    exactly representable by the kernel's scale decode.
    """
    out13 = torch.empty(w13.numel() + w13_scale.numel(), dtype=torch.uint8, device=w13.device)
    out2 = torch.empty(w2.numel() + w2_scale.numel(), dtype=torch.uint8, device=w2.device)
    if not (_pack_gate_up(w13, w13_scale, out13) and _pack_down(w2, w2_scale, out2)):
        return None
    return out13, out2


def _whole_buffer(codes: torch.Tensor, scales: torch.Tensor) -> Optional[torch.Tensor]:
    """The uint8 buffer holding codes then scales back to back, if they share one allocation."""
    storage = codes.untyped_storage()
    if (
        scales.untyped_storage().data_ptr() != storage.data_ptr()
        or codes.storage_offset() != 0
        or scales.storage_offset() != codes.numel()
        or storage.nbytes() != codes.numel() + scales.numel()
    ):
        return None
    return torch.empty(0, dtype=torch.uint8, device=codes.device).set_(storage)


@torch.no_grad()
def pack_experts_in_place(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """``pack_experts`` without a second resident copy.

    Each projection's codes and scales must be views of one buffer (see
    MuseSparkNvFp4FusedMoEMethod.create_weights); the packed layout has exactly that
    size, so it is written back into the same buffer from a temporary copy. The copy
    has the same size for every layer, so the caching allocator reuses one block.
    Returns the two packed buffers, or None (weights untouched) if a block scale is not
    exactly representable by the kernel's scale decode.
    """
    bufs = (_whole_buffer(w13, w13_scale), _whole_buffer(w2, w2_scale))
    if bufs[0] is None or bufs[1] is None:
        return pack_experts(w13, w13_scale, w2, w2_scale)
    for sf in (w13_scale, w2_scale):
        sf_bytes = sf.view(torch.uint8)
        nonzero = (sf_bytes & 0x7F) != 0
        if not bool((~nonzero | ((sf_bytes >= _MIN_NORMAL_E4M3) & (sf_bytes <= _MAX_E4M3))).all()):
            return None
    scratch = torch.empty(bufs[0].numel(), dtype=torch.uint8, device=w13.device)
    for buf, codes, scales, pack in (
        (bufs[0], w13, w13_scale, _pack_gate_up),
        (bufs[1], w2, w2_scale, _pack_down),
    ):
        src = scratch[: buf.numel()]
        src.copy_(buf)
        src_codes = src[: codes.numel()].view(codes.shape)
        src_scales = src[codes.numel() :].view(torch.float8_e4m3fn).view(scales.shape)
        pack(src_codes, src_scales, buf)
    del scratch
    return bufs


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_nvfp4_wgmma_moe",
        cuda_files=["moe/muse_spark_nvfp4_wgmma_moe.cuh"],
        cuda_wrappers=[("run", "sglang::muse_spark_nvfp4_wgmma_moe::run")],
        extra_cuda_cflags=["-O3"],
    )


def _carve(device: torch.device, *shapes) -> list[torch.Tensor]:
    """Views of one uint8 buffer, each (rows, cols, dtype) slice 256-byte aligned."""
    sizes = [(r * c * dt.itemsize + 255) // 256 * 256 for r, c, dt in shapes]
    buf = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
    views, off = [], 0
    for (r, c, dt), n in zip(shapes, sizes):
        v = buf[off : off + r * c * dt.itemsize].view(dt)
        views.append(v.view(r, c) if c > 1 else v)
        off += n
    return views


def _run_slice(
    out, x, topk_ids, topk_weights, w13, w2, w13_gs, w2_gs, norm_weight, local_start, eps
) -> torch.Tensor:
    m = x.shape[0]
    big = 1 if m >= _BIG_CONFIG_MIN_TOKENS or m * TOP_K > _SMALL_CONFIG_MAX_ROUTES else 0
    job_slots = _JOB_SLOTS[big]
    routes = m * TOP_K
    slice_rows = routes + 8 * job_slots
    rt_ints = (((routes + 255) // 256 + 7) // 8) * 8 * 32 + 16 + 4 * (job_slots + 1) if big else 1
    # All scratch lives in one allocation, so the caching allocator (and a CUDA graph pool shared
    # by many captured batch sizes) sees one block per call instead of several differently sized
    # ones that fragment each other.
    x_slices, inter_slices, y, ctr, route_list, rt = _carve(
        x.device,
        (slice_rows, HIDDEN, torch.bfloat16),
        (slice_rows, INTERMEDIATE, torch.bfloat16),
        (routes, HIDDEN, torch.bfloat16),
        (1 + 33 * job_slots, 1, torch.int32),
        (routes, 1, torch.int32),
        (rt_ints, 1, torch.int32),
    )
    ctr.zero_()
    if out is None:
        # Allocated after the scratch, as Marlin's path allocates its output while its caches are
        # live: the output then never splits the previous layer's freed scratch block.
        out = torch.empty_like(x)
    _jit_module().run(
        x, topk_ids, topk_weights, w13, w2, w13_gs, w2_gs, norm_weight, out,
        ctr, route_list, x_slices, inter_slices, y, rt, local_start, big, eps,
    )  # fmt: skip
    return out


def muse_spark_nvfp4_wgmma_moe(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    local_start: int,
    eps: float,
) -> torch.Tensor:
    """Routed experts + weight-first post-expert RMSNorm + top-k weighted sum.

    hidden_states bf16 [M, H]; topk_ids [M, 8] global expert ids (non-local ids are
    skipped); topk_weights [M, 8]; w13 / w2 from ``pack_experts``; global scales fp32
    [32]; norm_weight fp32 [H]. Returns bf16 [M, H]; rows with no local route are 0.
    """
    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    m = hidden_states.shape[0]
    args = (w13, w2, w13_global_scale, w2_global_scale, norm_weight, local_start, eps)
    if m <= _MAX_TOKENS_PER_CALL:
        return _run_slice(None, hidden_states, topk_ids, topk_weights, *args)
    out = torch.empty_like(hidden_states)
    for s in range(0, m, _MAX_TOKENS_PER_CALL):
        e = min(m, s + _MAX_TOKENS_PER_CALL)
        _run_slice(out[s:e], hidden_states[s:e], topk_ids[s:e], topk_weights[s:e], *args)
    return out
