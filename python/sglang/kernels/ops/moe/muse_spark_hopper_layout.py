"""Lossless native NVFP4 -> Hopper VX layout, and VX -> exact BF16.

The six-bit scale fields encode an exact, checked exponent window. Unsupported
scale ranges retain the stock Marlin path. No quantization occurs here.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit


@triton.jit
def _pack_weights(W, P, N: tl.constexpr, GATED: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.program_id(1)
    mask = i < N * 4096 // 8
    e = i % 4
    lane = i // 4 % 32
    b = i // 128 % 4
    d = i // 512 % 4
    q = i // 2048 % 4
    stage = i // 8192 % 16
    unit = i // 131072
    row0 = unit * 256 + q * 64 + b * 16 + lane // 4
    k0 = stage * 256 + d * 64 + lane % 4 * 16 + e * 4
    result = tl.full((B,), 0, tl.uint32)
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    value = tl.load(W + expert * N * 2048 + row * 2048 + k0 // 2 + 0, mask, 0).to(
        tl.uint32
    )
    result ^= ((value >> 0) & 1) * tl.full((), 257, tl.uint32)
    result ^= ((value >> 1) & 1) * tl.full((), 512, tl.uint32)
    result ^= ((value >> 2) & 1) * tl.full((), 1024, tl.uint32)
    result ^= ((value >> 3) & 1) * tl.full((), 131072, tl.uint32)
    result ^= ((value >> 4) & 1) * tl.full((), 16842752, tl.uint32)
    result ^= ((value >> 5) & 1) * tl.full((), 33554432, tl.uint32)
    result ^= ((value >> 6) & 1) * tl.full((), 67108864, tl.uint32)
    result ^= ((value >> 7) & 1) * tl.full((), 2, tl.uint32)
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    value = tl.load(W + expert * N * 2048 + row * 2048 + k0 // 2 + 0, mask, 0).to(
        tl.uint32
    )
    result ^= ((value >> 0) & 1) * tl.full((), 4096, tl.uint32)
    result ^= ((value >> 1) & 1) * tl.full((), 8192, tl.uint32)
    result ^= ((value >> 2) & 1) * tl.full((), 4210688, tl.uint32)
    result ^= ((value >> 3) & 1) * tl.full((), 2097152, tl.uint32)
    result ^= ((value >> 4) & 1) * tl.full((), 268435456, tl.uint32)
    result ^= ((value >> 5) & 1) * tl.full((), 536870912, tl.uint32)
    result ^= ((value >> 6) & 1) * tl.full((), 1073741824, tl.uint32)
    result ^= ((value >> 7) & 1) * tl.full((), 32, tl.uint32)
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    value = tl.load(W + expert * N * 2048 + row * 2048 + k0 // 2 + 1, mask, 0).to(
        tl.uint32
    )
    result ^= ((value >> 0) & 1) * tl.full((), 4, tl.uint32)
    result ^= ((value >> 1) & 1) * tl.full((), 8, tl.uint32)
    result ^= ((value >> 2) & 1) * tl.full((), 16, tl.uint32)
    result ^= ((value >> 3) & 1) * tl.full((), 2048, tl.uint32)
    result ^= ((value >> 4) & 1) * tl.full((), 262144, tl.uint32)
    result ^= ((value >> 5) & 1) * tl.full((), 524288, tl.uint32)
    result ^= ((value >> 6) & 1) * tl.full((), 1048576, tl.uint32)
    result ^= ((value >> 7) & 1) * tl.full((), 134217728, tl.uint32)
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    value = tl.load(W + expert * N * 2048 + row * 2048 + k0 // 2 + 1, mask, 0).to(
        tl.uint32
    )
    result ^= ((value >> 0) & 1) * tl.full((), 64, tl.uint32)
    result ^= ((value >> 1) & 1) * tl.full((), 2155905152, tl.uint32)
    result ^= ((value >> 2) & 1) * tl.full((), 1, tl.uint32)
    result ^= ((value >> 3) & 1) * tl.full((), 2155905024, tl.uint32)
    result ^= ((value >> 4) & 1) * tl.full((), 4194304, tl.uint32)
    result ^= ((value >> 5) & 1) * tl.full((), 2155872256, tl.uint32)
    result ^= ((value >> 6) & 1) * tl.full((), 65536, tl.uint32)
    result ^= ((value >> 7) & 1) * tl.full((), 2147483648, tl.uint32)
    block = (unit * 16 + stage) * 4 + q
    offset = block * 2240 + ((d * 4 + b) * 32 + lane) * 4 + e
    tl.store(P + expert * (N // 256 * 16 * 4 * 2240) + offset, result, mask)


@triton.jit
def _pack_scales(S, BASE, P, N: tl.constexpr, GATED: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    expert = tl.program_id(1)
    mask = i < N * 256 // 16
    pair = i % 2
    g = i // 2 % 8
    warp = i // 16 % 4
    q = i // 64 % 4
    stage = i // 256 % 16
    unit = i // 4096
    base = tl.load(BASE + expert)
    row0 = unit * 256 + q * 64 + warp * 16 + g
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f0_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 0 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f0_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 0 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f1_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 4 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f1_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 4 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f2_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 8 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f2_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 8 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f3_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 12 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f3_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 12 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f4_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 1 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f4_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 1 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f5_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 5 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f5_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 5 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f6_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 9 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f6_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 9 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 0
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f7_0 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 13 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    row = row0 + 8
    if GATED:
        row = row // 16 * 8 + row % 8 + row % 16 // 8 * 4096
    f7_1 = (
        tl.load(
            S + expert * N * 256 + row * 256 + stage * 16 + 13 + pair * 2, mask, 0
        ).to(tl.uint32)
        - base
    )
    w0 = tl.full((B,), 0, tl.uint32)
    w0 |= ((f0_0 >> 0) & 1) << 0
    w0 |= ((f0_0 >> 1) & 1) << 1
    w0 |= ((f0_0 >> 2) & 1) << 2
    w0 |= ((f0_0 >> 3) & 1) << 3
    w0 |= ((f0_0 >> 4) & 1) << 4
    w0 |= ((f0_0 >> 5) & 1) << 5
    w0 |= ((f0_1 >> 0) & 1) << 16
    w0 |= ((f0_1 >> 1) & 1) << 17
    w0 |= ((f0_1 >> 2) & 1) << 18
    w0 |= ((f0_1 >> 3) & 1) << 19
    w0 |= ((f0_1 >> 4) & 1) << 20
    w0 |= ((f0_1 >> 5) & 1) << 21
    w0 |= ((f1_0 >> 0) & 1) << 6
    w0 |= ((f1_0 >> 1) & 1) << 7
    w0 |= ((f1_0 >> 2) & 1) << 8
    w0 |= ((f1_0 >> 3) & 1) << 9
    w0 |= ((f1_0 >> 4) & 1) << 10
    w0 |= ((f1_0 >> 5) & 1) << 11
    w0 |= ((f1_1 >> 0) & 1) << 22
    w0 |= ((f1_1 >> 1) & 1) << 23
    w0 |= ((f1_1 >> 2) & 1) << 24
    w0 |= ((f1_1 >> 3) & 1) << 25
    w0 |= ((f1_1 >> 4) & 1) << 26
    w0 |= ((f1_1 >> 5) & 1) << 27
    w0 |= ((f6_0 >> 0) & 1) << 12
    w0 |= ((f6_0 >> 1) & 1) << 13
    w0 |= ((f6_0 >> 2) & 1) << 14
    w0 |= ((f6_0 >> 3) & 1) << 15
    w0 |= ((f6_1 >> 0) & 1) << 28
    w0 |= ((f6_1 >> 1) & 1) << 29
    w0 |= ((f6_1 >> 2) & 1) << 30
    w0 |= ((f6_1 >> 3) & 1) << 31
    w1 = tl.full((B,), 0, tl.uint32)
    w1 |= ((f2_0 >> 0) & 1) << 2
    w1 |= ((f2_0 >> 1) & 1) << 3
    w1 |= ((f2_0 >> 2) & 1) << 4
    w1 |= ((f2_0 >> 3) & 1) << 5
    w1 |= ((f2_0 >> 4) & 1) << 6
    w1 |= ((f2_0 >> 5) & 1) << 7
    w1 |= ((f2_1 >> 0) & 1) << 18
    w1 |= ((f2_1 >> 1) & 1) << 19
    w1 |= ((f2_1 >> 2) & 1) << 20
    w1 |= ((f2_1 >> 3) & 1) << 21
    w1 |= ((f2_1 >> 4) & 1) << 22
    w1 |= ((f2_1 >> 5) & 1) << 23
    w1 |= ((f3_0 >> 0) & 1) << 10
    w1 |= ((f3_0 >> 1) & 1) << 11
    w1 |= ((f3_0 >> 2) & 1) << 12
    w1 |= ((f3_0 >> 3) & 1) << 13
    w1 |= ((f3_0 >> 4) & 1) << 14
    w1 |= ((f3_0 >> 5) & 1) << 15
    w1 |= ((f3_1 >> 0) & 1) << 26
    w1 |= ((f3_1 >> 1) & 1) << 27
    w1 |= ((f3_1 >> 2) & 1) << 28
    w1 |= ((f3_1 >> 3) & 1) << 29
    w1 |= ((f3_1 >> 4) & 1) << 30
    w1 |= ((f3_1 >> 5) & 1) << 31
    w1 |= ((f6_0 >> 4) & 1) << 0
    w1 |= ((f6_0 >> 5) & 1) << 1
    w1 |= ((f6_1 >> 4) & 1) << 24
    w1 |= ((f6_1 >> 5) & 1) << 25
    w1 |= ((f7_0 >> 4) & 1) << 8
    w1 |= ((f7_0 >> 5) & 1) << 9
    w1 |= ((f7_1 >> 4) & 1) << 16
    w1 |= ((f7_1 >> 5) & 1) << 17
    w2 = tl.full((B,), 0, tl.uint32)
    w2 |= ((f4_0 >> 0) & 1) << 8
    w2 |= ((f4_0 >> 1) & 1) << 9
    w2 |= ((f4_0 >> 2) & 1) << 10
    w2 |= ((f4_0 >> 3) & 1) << 11
    w2 |= ((f4_0 >> 4) & 1) << 12
    w2 |= ((f4_0 >> 5) & 1) << 13
    w2 |= ((f4_1 >> 0) & 1) << 24
    w2 |= ((f4_1 >> 1) & 1) << 25
    w2 |= ((f4_1 >> 2) & 1) << 26
    w2 |= ((f4_1 >> 3) & 1) << 27
    w2 |= ((f4_1 >> 4) & 1) << 28
    w2 |= ((f4_1 >> 5) & 1) << 29
    w2 |= ((f5_1 >> 2) & 1) << 0
    w2 |= ((f5_1 >> 3) & 1) << 1
    w2 |= ((f5_1 >> 4) & 1) << 2
    w2 |= ((f5_1 >> 5) & 1) << 3
    w2 |= ((f5_0 >> 0) & 1) << 14
    w2 |= ((f5_0 >> 1) & 1) << 15
    w2 |= ((f5_0 >> 2) & 1) << 16
    w2 |= ((f5_0 >> 3) & 1) << 17
    w2 |= ((f5_0 >> 4) & 1) << 18
    w2 |= ((f5_0 >> 5) & 1) << 19
    w2 |= ((f5_1 >> 0) & 1) << 30
    w2 |= ((f5_1 >> 1) & 1) << 31
    w2 |= ((f7_0 >> 0) & 1) << 4
    w2 |= ((f7_0 >> 1) & 1) << 5
    w2 |= ((f7_0 >> 2) & 1) << 6
    w2 |= ((f7_0 >> 3) & 1) << 7
    w2 |= ((f7_1 >> 0) & 1) << 20
    w2 |= ((f7_1 >> 1) & 1) << 21
    w2 |= ((f7_1 >> 2) & 1) << 22
    w2 |= ((f7_1 >> 3) & 1) << 23
    offset = (
        ((unit * 16 + stage) * 4 + q) * 2240 + 2048 + ((warp * 8 + g) * 2 + pair) * 3
    )
    offset += expert * (N // 256 * 16 * 4 * 2240)
    tl.store(P + offset, w0, mask)
    tl.store(P + offset + 1, w1, mask)
    tl.store(P + offset + 2, w2, mask)


def scale_bases(scales):
    """Return exact scale windows or None; called only while loading weights."""
    raw = scales.view(torch.uint8).flatten(1)
    lo, hi = raw.amin(1).int(), raw.amax(1).int()
    bases = torch.minimum(torch.full_like(lo, 64), lo & ~7)
    if not bool(((hi - bases <= 63) & (hi < 127) & (lo >= 8)).all()):
        return None
    return bases.contiguous()


def packed_bytes(n: int) -> int:
    """Bytes of one expert's packed [n, 4096] projection."""
    return n // 256 * 16 * 4 * 8960


def pack_native(weight, scales, bases, gated, out=None):
    experts, n, _ = weight.shape
    packed = out
    if packed is None:
        packed = torch.empty(
            (experts, packed_bytes(n)), dtype=torch.uint8, device=weight.device
        )
    words = packed.view(torch.int32)
    _pack_weights[(triton.cdiv(n * 4096 // 8, 256), experts)](
        weight, words, n, gated, 256
    )
    _pack_scales[(triton.cdiv(n * 256 // 16, 128), experts)](
        scales.view(torch.uint8), bases, words, n, gated, 128
    )
    return packed


@cache_once
def _bf16_module():
    return load_jit(
        "muse_spark_hopper_layout",
        cuda_files=["moe/muse_spark_hopper_layout.cuh"],
        cuda_wrappers=[("run", "muse_hopper_to_bf16")],
    )


def packed_to_bf16(packed, bases, out, gated):
    """Write the exact BF16 weights ``out[e, n, k]`` of packed experts."""
    _bf16_module().run(packed, bases, out, gated)
    return out
