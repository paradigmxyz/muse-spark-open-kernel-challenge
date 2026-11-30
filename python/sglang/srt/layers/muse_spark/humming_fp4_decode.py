"""Cheaper dequant of humming's NVFP4 x BF16 weights for the Muse experts on sm90.

humming 0.1.12 turns each 32-bit word of eight E2M1 codes into four BF16x2
registers (``dequant_b1248`` in ``humming/datatype/dequant.cuh``) with about 15
integer instructions, then multiplies every register by 2^124 and by its block
scale. Shadow copies of three humming headers make that cheaper, bit-exactly:

- the expert weights are re-encoded once at load by a GF(2)-linear bijection
  of each word's 32 bits, which decodes to the same registers in 8 instructions;
- the 2^124 moves onto the decoded block scale (two exact multiplies per scale
  instead of one per weight register) and 2^5 of it into the fp32 epilogue. The
  BF16 weights then differ from stock only by an exact power of two, which the
  epilogue's multiply by the FP32 global scale undoes exactly.

The shadow headers replace humming's E2M1 x BF16 path for every humming kernel
this process compiles afterwards, so they are only installed for Muse, whose
experts are the only humming NVFP4 x BF16 weights it serves.
"""

import functools
import hashlib
from pathlib import Path

import torch

_SHADOW_INCLUDE_DIR = (
    Path(__file__).resolve().parents[3]
    / "kernels"
    / "jit"
    / "csrc"
    / "muse_spark"
    / "humming_fp4"
)
# The shadow headers are copies of these exact humming 0.1.12 files plus the changes.
_STOCK_HEADER_SHA256 = {
    "humming/datatype/dequant.cuh": (
        "0533cd1ce425a3c071babeed20bc69814057cc3a8bab7c6baf1f03f7436fe3f4"
    ),
    "humming/arith/exp_offset.cuh": (
        "d2c71a8538a6cb2a9364a05f8615b3001b749acea5756559d153d5efc1754729"
    ),
    "humming/arith/mainloop_arith.cuh": (
        "315d2c6b0bc965dd77485a15b522c96585b11de15e39a69108cdb3b3de02f75b"
    ),
}
# BF16x2 bits a decoded E2M1 pair occupies: signs 15/31, value bits 6-8/22-24.
_DECODED_BITS_MASK = 0x81C081C0
_WORD_MASK = 0xFFFFFFFF
# Words re-encoded per step, to bound the temporaries (~5 x 64 MiB).
_REENCODE_CHUNK_WORDS = 1 << 24


def _rotate_right(word: int, shift: int) -> int:
    return ((word >> shift) | (word << (32 - shift))) & _WORD_MASK


def _stock_decode(word: int) -> tuple[int, ...]:
    # humming's dequant_b1248<Float4E2M1, BFloat16>: register 3 - i holds the
    # word shifted left by 4 * i, i.e. codes i and i + 4 counted from the top.
    regs = [0] * 4
    for i in range(4):
        shifted = (word << (4 * i)) & _WORD_MASK
        regs[3 - i] = (shifted & 0x80008000) | ((shifted & 0x70007000) >> 6)
    return tuple(regs)


def _shadow_decode(word: int) -> tuple[int, ...]:
    # dequant_e2m1_bf16_reencoded in the shadow dequant.cuh.
    rot6 = _rotate_right(word, 6)
    rot2 = _rotate_right(word, 2)
    return tuple(
        reg & _DECODED_BITS_MASK
        for reg in (
            rot6 ^ rot2,
            word ^ ((word << 4) & _WORD_MASK),
            rot6,
            word ^ ((word << 6) & _WORD_MASK),
        )
    )


def _compress(regs: tuple[int, ...]) -> int:
    # The 4 x 8 decoded bits of a word, as one 32-bit vector.
    bits = [b for b in range(32) if (_DECODED_BITS_MASK >> b) & 1]
    out = 0
    for r, reg in enumerate(regs):
        for i, b in enumerate(bits):
            out |= ((reg >> b) & 1) << (8 * r + i)
    return out


def _invert_gf2(columns: list[int]) -> list[int]:
    # columns[i] is the image of input bit i; returns the inverse map's columns.
    rows = []
    for out_bit in range(32):
        row = 0
        for in_bit, col in enumerate(columns):
            row |= ((col >> out_bit) & 1) << in_bit
        rows.append(row | (1 << (32 + out_bit)))
    for col in range(32):
        pivot = next(r for r in range(col, 32) if (rows[r] >> col) & 1)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(32):
            if r != col and (rows[r] >> col) & 1:
                rows[r] ^= rows[col]
    # rows now read inverse[col] = rows[col] >> 32, as an output-bit-indexed matrix.
    inverse_rows = [row >> 32 for row in rows]
    return [
        sum(((inverse_rows[r] >> c) & 1) << r for r in range(32)) for c in range(32)
    ]


@functools.cache
def _encode_columns() -> tuple[int, ...]:
    """Image of each input bit under encode = shadow_decode^-1 o stock_decode."""
    shadow = [_compress(_shadow_decode(1 << b)) for b in range(32)]
    shadow_inverse = _invert_gf2(shadow)
    columns = []
    for b in range(32):
        target = _compress(_stock_decode(1 << b))
        word = 0
        for bit in range(32):
            if (target >> bit) & 1:
                word ^= shadow_inverse[bit]
        columns.append(word)
    return tuple(columns)


def encode_word(word: int) -> int:
    out = 0
    for b, column in enumerate(_encode_columns()):
        if (word >> b) & 1:
            out ^= column
    return out


@functools.cache
def _encode_byte_tables(device: torch.device) -> torch.Tensor:
    # encode is linear, so a word's image is the XOR of its four bytes' images.
    tables = [
        [encode_word(value << (8 * byte)) for value in range(256)] for byte in range(4)
    ]
    signed = [[v - (1 << 32) if v >= 1 << 31 else v for v in t] for t in tables]
    return torch.tensor(signed, dtype=torch.int32, device=device)


@functools.cache
def is_supported() -> bool:
    if torch.cuda.get_device_capability()[0] != 9:
        return False
    from humming.jit.compiler import Compiler

    include_dir = Path(Compiler.humming_include_dir())
    for header, sha256 in _STOCK_HEADER_SHA256.items():
        stock = include_dir / header
        if not stock.is_file():
            return False
        if hashlib.sha256(stock.read_bytes()).hexdigest() != sha256:
            return False
    return True


@functools.cache
def install_shadow_decode() -> None:
    """Make humming compile the re-encoded decode; call before any kernel build."""
    from humming.jit.compiler import Compiler

    digest = hashlib.sha256()
    for header in sorted(_SHADOW_INCLUDE_DIR.rglob("*.cuh")):
        digest.update(str(header.relative_to(_SHADOW_INCLUDE_DIR)).encode())
        digest.update(header.read_bytes())
    shadow_sha256 = digest.hexdigest()
    stock_include_dirs = Compiler.include_dirs
    stock_header_times = Compiler.cuh_last_update_time
    Compiler.include_dirs = staticmethod(
        lambda: [str(_SHADOW_INCLUDE_DIR), *stock_include_dirs()]
    )
    # humming keys its cubin cache on its own headers' mtimes only.
    Compiler.cuh_last_update_time = staticmethod(
        lambda: f"{stock_header_times()}$$sglang-fp4-decode:{shadow_sha256}"
    )


def reencode_weight_(weight: torch.Tensor) -> None:
    """Re-encode a humming-packed NVFP4 weight in place for the shadow decode."""
    assert weight.is_contiguous() and weight.numel() * weight.element_size() % 4 == 0
    words = weight.view(-1).view(torch.int32)
    tables = _encode_byte_tables(words.device)
    for start in range(0, words.numel(), _REENCODE_CHUNK_WORDS):
        chunk = words[start : start + _REENCODE_CHUNK_WORDS]
        encoded = tables[0].index_select(0, chunk & 0xFF)
        for byte in range(1, 4):
            encoded ^= tables[byte].index_select(0, (chunk >> (8 * byte)) & 0xFF)
        chunk.copy_(encoded)
