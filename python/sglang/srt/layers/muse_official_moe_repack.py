"""Lossless canonical-Marlin <-> published WGS code/scale layout transforms.

The WGS arrangement and DQ7 bit positions follow jsaurabh's accepted MoE
submission b803b884ca264c7d (SHA f9acbb28b45d9da1a9c6a10ec46089248ec28247039b181789d957d7ef1b96e4).
Only integer bits move; NVFP4 values and block scales are not dequantized.
"""

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _fast_offset(e, ub, k16, wg, wp, lane, N: tl.constexpr):
    stage = k16 // 16
    inner = k16 % 16
    return (
        ((e * (N // 256) + ub) * 16 + stage) * 9216
        + (inner // 4) * 2304
        + (wg // 2) * 1152
        + (wg % 2) * 512
        + wp * 128
        + lane * 4
        + inner % 4
    )


@tr.jit
def _decoded_nibble(word, R: tl.constexpr, HI: tl.constexpr):
    value = tl.full(word.shape, 0, tl.uint32)
    for bit in tl.static_range(4):
        outbit = (6 if bit == 0 else 7 if bit == 1 else 8 if bit == 2 else 15) + 16 * HI
        delta = 0 if R == 0 else 28 if R == 1 else 22 if R == 2 else 18 if bit == 2 else 26
        pos = (outbit + delta) % 32
        value |= ((word >> pos) & 1) << bit
    return value


@tr.jit
def _pack_codes(
    CODES, PACKED, E: tl.constexpr, N: tl.constexpr, PB: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count: tl.constexpr = E * N * 512
    js, lane, wp = i % 4, (i // 4) % 32, (i // 128) % 4
    lg, wg = (i // 512) % 4, (i // 2048) % 4
    stage, ub = (i // 8192) % 16, (i // 131072) % (N // 256)
    e = i // (131072 * (N // 256))
    k16 = stage * 16 + lg * 4 + js
    g = lane // 4
    if PB:
        n = ub * 256 + wg * 64 + wp * 16 + g
    else:
        n = ub * 128 + wg * 32 + wp * 8 + g
    aidx = (e * 256 + k16) * (N * 2) + (n // 64) * 128 + lane * 4 + (n % 64) // 16
    a = tl.load(CODES + aidx, i < count, 0).to(tl.uint32)
    if PB:
        b = a
        h1 = 8
    else:
        b = tl.load(CODES + aidx + (N // 2) * 2, i < count, 0).to(tl.uint32)
        h1 = ((n % 16) // 8) * 8
    h0 = ((n % 16) // 8) * 8
    word = tl.full((BLOCK,), 0, tl.uint32)
    for R in tl.static_range(4):
        value = a if R == 0 or R == 2 else b
        shift = (h0 if R == 0 or R == 2 else h1) + (4 if R >= 2 else 0)
        for hi in tl.static_range(2):
            nibble = (value >> (shift + 16 * hi)) & 15
            for bit in tl.static_range(4):
                outbit = (6 if bit == 0 else 7 if bit == 1 else 8 if bit == 2 else 15) + 16 * hi
                delta = 0 if R == 0 else 28 if R == 1 else 22 if R == 2 else 18 if bit == 2 else 26
                pos = (outbit + delta) % 32
                word |= ((nibble >> bit) & 1) << pos
    dst = _fast_offset(e, ub, k16, wg, wp, lane, N)
    tl.store(PACKED + dst, word.to(tl.int32), i < count)


@tr.jit
def _unpack_codes(
    PACKED, CODES, E: tl.constexpr, N: tl.constexpr, PB: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count: tl.constexpr = E * N * 512
    e = i // (256 * N * 2)
    k16 = (i // (N * 2)) % 256
    row = i % (N * 2)
    lane, wpword = (row % 128) // 4, row % 4
    n = (row // 128) * 64 + wpword * 16 + lane // 4
    word = tl.full((BLOCK,), 0, tl.uint32)
    if PB:
        ub, wg, wp = n // 256, (n // 64) % 4, (n // 16) % 4
        packed = tl.load(PACKED + _fast_offset(e, ub, k16, wg, wp, lane, N), i < count, 0).to(tl.uint32)
        for R in tl.static_range(4):
            base = 0 if R == 0 else 8 if R == 1 else 4 if R == 2 else 12
            for hi in tl.static_range(2):
                word |= _decoded_nibble(packed, R, hi) << (base + 16 * hi)
    else:
        is_up = n >= N // 2
        g = n % (N // 2)
        ub, wg, wp = g // 128, (g // 32) % 4, (g // 8) % 4
        for half in tl.static_range(2):
            packed = tl.load(PACKED + _fast_offset(e, ub, k16, wg, wp + half, lane, N), i < count, 0).to(tl.uint32)
            for hi in tl.static_range(2):
                c0 = tl.where(is_up, _decoded_nibble(packed, 1, hi), _decoded_nibble(packed, 0, hi))
                c1 = tl.where(is_up, _decoded_nibble(packed, 3, hi), _decoded_nibble(packed, 2, hi))
                word |= c0 << (half * 8 + hi * 16)
                word |= c1 << (half * 8 + hi * 16 + 4)
    tl.store(CODES + i, word.to(tl.int32), i < count)


@tr.jit
def _scales(
    SCALE,
    PACKED,
    E: tl.constexpr,
    N: tl.constexpr,
    PB: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count: tl.constexpr = E * N * 256
    # Natural WGS scale order [e, unit, stage, wg, lg, wp, g, js, h].
    h, js, g = i % 2, (i // 2) % 4, (i // 8) % 8
    wp, lg, wg = (i // 64) % 4, (i // 256) % 4, (i // 1024) % 4
    stage = (i // 4096) % 16
    ub = (i // 65536) % (N // 256)
    e = i // (65536 * (N // 256))
    k16 = stage * 16 + lg * 4 + js
    if PB:
        n = ub * 256 + wg * 64 + wp * 16 + h * 8 + g
    else:
        n = ub * 128 + wg * 32 + wp * 8 + g + h * (N // 2)
    r = n % 64
    q = (r % 8) * 8 + r // 8
    v = q % 4
    sw = tl.where(v == 1, 2, tl.where(v == 2, 1, v))
    canonical = (e * 256 + k16) * N + (n // 64) * 64 + (q // 4) * 4 + sw
    fast = (
        ((e * (N // 256) + ub) * 16 + stage) * 36864
        + lg * 9216
        + (wg // 2) * 4608
        + 4096
        + (wg % 2) * 256
        + wp * 64
        + g * 8
        + js * 2
        + h
    )
    if INVERSE:
        value = tl.load(PACKED + fast, i < count, 0).to(tl.uint32) + 120
        tl.store(SCALE + canonical, value.to(tl.uint8), i < count)
    else:
        value = tl.load(SCALE + canonical, i < count, 0).to(tl.uint32) - 120
        tl.store(PACKED + fast, value.to(tl.uint8), i < count)


def pack(codes, scale, phase_b=False, out=None):
    e, _, n = scale.shape
    size = codes.numel() * codes.element_size() + scale.numel()
    if out is None:
        packed = torch.empty(size, device=codes.device, dtype=torch.uint8)
    else:
        if (
            out.numel() != size or out.dtype != torch.uint8
            or out.device != codes.device or not out.is_contiguous()
        ):
            raise ValueError("Packed expert output has incompatible storage")
        packed = out
    _pack_codes[(tr.cdiv(codes.numel(), 256),)](codes, packed.view(torch.int32), e, n, phase_b, 256)
    _scales[tr.cdiv(scale.numel(), 256),](scale.view(torch.uint8), packed, e, n, phase_b, False, 256)
    return packed


def unpack(packed, experts, n, phase_b=False):
    codes = torch.empty((experts, 256, n * 2), device=packed.device, dtype=torch.int32)
    scale = torch.empty((experts, 256, n), device=packed.device, dtype=torch.uint8)
    _unpack_codes[tr.cdiv(codes.numel(), 256),](packed.view(torch.int32), codes, experts, n, phase_b, 256)
    _scales[(tr.cdiv(scale.numel(), 256),)](scale, packed, experts, n, phase_b, True, 256)
    return codes, scale.view(torch.float8_e4m3fn)


def warmup_inverse(packed, codes, scale, phase_b=False):
    """Compile weight-only fallback kernels without executing or retaining outputs."""
    e, _, n = scale.shape
    _unpack_codes.warmup(packed.view(torch.int32), codes, e, n, phase_b, 256, grid=(tr.cdiv(codes.numel(), 256),))
    _scales.warmup(scale.view(torch.uint8), packed, e, n, phase_b, True, 256, grid=(tr.cdiv(scale.numel(), 256),))
