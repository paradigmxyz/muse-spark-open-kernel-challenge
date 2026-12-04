# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Decode one expert's Marlin-packed NVFP4 weight into a dense BF16 matrix.

Large prefill batches can run routed experts as ordinary BF16 GEMMs: each
expert is decoded once instead of once per Marlin M-block. The layout inverted
here is ``gptq_marlin_repack`` (4-bit) for the codes and
``marlin_permute_scales`` plus ``nvfp4_marlin_process_scales`` for the group
scales.
"""

import torch
import triton
import triton.language as tl

# Marlin packs 16 x 64 (k x n) tiles of 128 int32 words; NVFP4 groups are 16 along k.
_TILE_K = 16
_TILE_N = 64
# Tiles per program: 512 output columns (1 KB rows). Measured on H200 for Muse's
# 4096 x 8192 and 4096 x 4096 experts; re-tune if the shapes change.
_TILES_PER_PROGRAM = 8


@triton.jit
def _expand_marlin_nvfp4_kernel(
    qweight_ptr, scales_ptr, out_ptr, size_n, TILES: tl.constexpr
):
    tile_k = tl.program_id(0)
    col0 = tl.program_id(1) * (64 * TILES)
    k = tl.arange(0, 16)[:, None]
    n = tl.arange(0, 64 * TILES)[None, :]

    # gptq_marlin_repack (4-bit) in closed form: column n % 64 of a tile reads
    # word 4 * (4 * (n % 8) + (k % 8) // 2) + (n % 64) // 16 of its 128, at the
    # nibble below (the 0, 2, 4, 6, 1, 3, 5, 7 interleave).
    word = 128 * (n // 64) + 4 * (4 * (n % 8) + (k % 8) // 2) + (n % 64) // 16
    nibble = 2 * ((n % 16) // 8) + k // 8 + 4 * (k % 2)
    words = tl.load(qweight_ptr + tile_k * (2 * size_n) + 2 * col0 + word)
    code = (words >> (nibble * 4)) & 0xF

    # E2M1: twice the magnitude is 0, 1, 2, 3, 4, 6, 8 or 12; the exact products below fit BF16.
    exponent = (code >> 1) & 0x3
    mantissa = code & 0x1
    twice = tl.where(
        exponent == 0, mantissa, (2 + mantissa) << tl.maximum(exponent - 1, 0)
    )
    value = twice.to(tl.float32) * 0.5
    value = tl.where((code & 0x8) != 0, -value, value)

    # marlin_permute_scales stores column c of a tile at s = 8 * (c % 8) + c // 8;
    # nvfp4_marlin_process_scales then swaps the middle pair of every 4 (bits 0 and 1 of s).
    c = n % 64
    s = 8 * (c % 8) + c // 8
    stored = 64 * (n // 64) + ((s & ~3) | ((s & 1) << 1) | ((s >> 1) & 1))
    scale_byte = tl.load(scales_ptr + tile_k * size_n + col0 + stored)
    # The stored byte is bits 14..7 of the FP16 value scale * 2**7 (non-negative).
    scale_half = (scale_byte.to(tl.int16) << 7).to(tl.float16, bitcast=True)
    scale = scale_half.to(tl.float32) * 0.0078125

    tl.store(
        out_ptr + (tile_k * 16 + k).to(tl.int64) * size_n + col0 + n,
        (value * scale).to(tl.bfloat16),
    )


def expand_marlin_nvfp4(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write ``out[k, n]`` = FP4 code x FP8 group scale for one Marlin NVFP4 weight.

    ``qweight`` is the [size_k // 16, 2 * size_n] int32 tensor from
    ``gptq_marlin_repack`` and ``scales`` the [size_k // 16, size_n] bytes from
    ``nvfp4_marlin_process_scales``. Every value is exact in BF16; the
    per-tensor global scale is left to the caller, as Marlin applies it to the
    accumulator.
    """
    # A single 16-row group (size_k == 16) gets marlin_permute_scales' other permutation.
    assert size_k % _TILE_K == 0 and size_k > _TILE_K and size_n % _TILE_N == 0
    assert qweight.dtype == torch.int32 and qweight.is_contiguous()
    assert qweight.shape == (size_k // _TILE_K, 2 * size_n)
    assert scales.shape == (size_k // _TILE_K, size_n) and scales.is_contiguous()
    assert out.dtype == torch.bfloat16 and out.shape == (size_k, size_n)
    assert out.is_contiguous()
    tiles = _TILES_PER_PROGRAM
    while (size_n // _TILE_N) % tiles:
        tiles //= 2
    _expand_marlin_nvfp4_kernel[(size_k // _TILE_K, size_n // (_TILE_N * tiles))](
        qweight,
        scales.view(torch.uint8),
        out,
        size_n,
        TILES=tiles,
        num_warps=4,
    )
    return out


@triton.jit
def _scale_silu_and_mul_kernel(gate_up_ptr, out_ptr, scale, HALF: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HALF
    gate = tl.load(gate_up_ptr + row * (2 * HALF) + cols, mask=mask, other=0.0)
    up = tl.load(gate_up_ptr + row * (2 * HALF) + HALF + cols, mask=mask, other=0.0)
    # The global scale on the FP32 accumulator, rounded to BF16 as Marlin's GEMM output,
    # then SGLang's silu_and_mul arithmetic: x / (1 + exp(-x)) times up in FP32.
    gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
    up = (up * scale).to(tl.bfloat16).to(tl.float32)
    silu = gate / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + row * HALF + cols, (silu * up).to(tl.bfloat16), mask=mask)


@triton.jit
def _scale_scatter_rows_kernel(src_ptr, rows_ptr, out_ptr, scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    value = tl.load(src_ptr + row.to(tl.int64) * WIDTH + cols, mask=mask, other=0.0)
    dst = tl.load(rows_ptr + row).to(tl.int64)
    tl.store(out_ptr + dst * WIDTH + cols, (value * scale).to(tl.bfloat16), mask=mask)


_EPILOGUE_BLOCK = 1024


def scale_silu_and_mul(gate_up: torch.Tensor, scale: float, out: torch.Tensor) -> torch.Tensor:
    """``out = silu_and_mul(bf16(gate_up * scale))`` for an FP32 [rows, 2 * half] accumulator."""
    rows, width = gate_up.shape
    half = width // 2
    assert gate_up.dtype == torch.float32 and gate_up.is_contiguous()
    assert out.dtype == torch.bfloat16 and out.shape == (rows, half) and out.is_contiguous()
    _scale_silu_and_mul_kernel[(rows, triton.cdiv(half, _EPILOGUE_BLOCK))](
        gate_up, out, scale, HALF=half, BLOCK=_EPILOGUE_BLOCK, num_warps=4
    )
    return out


def scale_scatter_rows(src: torch.Tensor, rows: torch.Tensor, scale: float, out: torch.Tensor) -> torch.Tensor:
    """``out[rows[i]] = bf16(src[i] * scale)`` for an FP32 [n, width] accumulator."""
    n, width = src.shape
    assert src.dtype == torch.float32 and src.is_contiguous()
    assert rows.shape == (n,) and rows.is_contiguous()
    assert out.dtype == torch.bfloat16 and out.shape[1] == width and out.is_contiguous()
    _scale_scatter_rows_kernel[(n, triton.cdiv(width, _EPILOGUE_BLOCK))](
        src, rows, out, scale, WIDTH=width, BLOCK=_EPILOGUE_BLOCK, num_warps=4
    )
    return out
