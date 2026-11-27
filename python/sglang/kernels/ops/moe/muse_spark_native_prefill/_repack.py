"""Stored-Marlin code/SF integer permutation into final storage; GPU UNVERIFIED."""
import torch
import triton
import triton.language as tl

from ._layout import BIT_POSITIONS


@triton.jit
def _code_words(SOURCE, TARGET, N: tl.constexpr, FIRST, EXPERTS, POSITIONS: tl.constexpr, BLOCK: tl.constexpr):
    tile_linear = tl.program_id(0)
    kstage = tile_linear % 64
    ntile = tile_linear // 64 % (N // 128)
    local_expert = tile_linear // (64 * (N // 128))
    expert = FIRST + local_expert
    word = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = (word < 1024) & (local_expert < EXPERTS)
    d6, d8 = word % 4, word // 4 % 4
    d4, d2, d1 = word // 16 % 8, word // 128 % 4, word // 512
    result = tl.full((BLOCK,), 0, tl.uint32)
    for j in tl.static_range(8):
        d3 = j // 4
        d7 = (j // 2) % 2
        d9 = j % 2
        if N == 8192:
            row = ntile * 64 + d1 * 32 + d2 * 8 + d4 + d3 * 4096
        else:
            row = ntile * 128 + d1 * 64 + d2 * 16 + d3 * 8 + d4
        col = kstage * 64 + d6 * 16 + d7 * 8 + d8 * 2 + d9
        address = (expert.to(tl.int64) * (N * 4096 // 8)
                   + (col // 16) * (N * 2) + (row // 64) * 128
                   + (row % 8) * 16 + ((col % 8) // 2) * 4 + (row % 64) // 16)
        nibble = (col % 2) * 4 + (col % 16) // 8 + ((row % 16) // 8) * 2
        packed = tl.load(SOURCE + address, valid, 0).to(tl.uint32)
        code = (packed >> (nibble * 4)) & 15

        p0 = POSITIONS[j][0]
        p1 = POSITIONS[j][1]
        p2 = POSITIONS[j][2]
        p3 = POSITIONS[j][3]
        result |= ((code & 1) << p0) | (((code >> 1) & 1) << p1)
        result |= (((code >> 2) & 1) << p2) | (((code >> 3) & 1) << p3)
    destination = tile_linear.to(tl.int64) * 1152 + word
    tl.store(TARGET + destination, result, valid)


@triton.jit
def _scale_bytes(SOURCE, TARGET, N: tl.constexpr, FIRST, EXPERTS, BLOCK: tl.constexpr):
    tile_linear = tl.program_id(0)
    kstage = tile_linear % 64
    ntile = tile_linear // 64 % (N // 128)
    local_expert = tile_linear // (64 * (N // 128))
    expert = FIRST + local_expert
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = (offset < 512) & (local_expert < EXPERTS)
    d3, d6 = offset % 2, offset // 2 % 4
    d4, d2, d1 = offset // 8 % 8, offset // 64 % 4, offset // 256
    if N == 8192:
        row = ntile * 64 + d1 * 32 + d2 * 8 + d4 + d3 * 4096
    else:
        row = ntile * 128 + d1 * 64 + d2 * 16 + d3 * 8 + d4
    group = kstage * 4 + d6
    transposed = row//64*64 + row%8*8 + row%64//8
    position = transposed//4*4 + transposed%2*2 + transposed%4//2
    address = expert.to(tl.int64) * (N * 4096 // 16) + group * N + position
    encoded = tl.load(SOURCE + address, valid, 0).to(tl.int32)

    raw = encoded
    destination = tile_linear.to(tl.int64) * 4608 + 4096 + offset
    tl.store(TARGET + destination, raw.to(tl.uint8), valid)


def repack_projection(code, sf, output, *, n):
    """Integer-only stored-Marlin permutation into final caller-owned storage."""
    if (n not in (8192,4096) or code.dtype != torch.int32
        or tuple(code.shape) != (32,256,n*2)
        or tuple(sf.shape) != (32,256,n) or sf.element_size() != 1
        or tuple(output.shape) != (32,n//128,64,4608)
        or output.dtype != torch.uint8
        or not all(t.is_contiguous() and t.device == output.device for t in (code,sf))):
        raise ValueError("Expected standard prepared Marlin projection")
    tiles = 32*(n//128)*64
    _code_words[(tiles,4)](code,output.view(torch.int32),n,0,32,BIT_POSITIONS,256)
    _scale_bytes[(tiles,2)](sf.view(torch.uint8),output,n,0,32,256)
