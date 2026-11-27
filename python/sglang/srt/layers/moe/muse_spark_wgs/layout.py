# Adapted from AshishKumar4/open-kernel-challenge (commit 103ca7b9a016e2e518b69213a1eee51aa74c9a5a,
# kernels/decode_layer_src/src/layer.py), Copyright 2026 Ashish Kumar Singh, Apache License 2.0, a modified
# version of team keell0renz's https://github.com/keell0renz/muse-open-kernel-challenge, Copyright 2026 team
# keell0renz (Bohdan Agarkov), Apache License 2.0. Their NOTICE credits vjeux/okc-2026 (commit f35a41e),
# alygg77/okc-muse-spark-kernels (commit 6cae49a), chenwainuo/okc, ZhimaoL/sglang,
# Madhavan113/ParadigmKernelChallenge and Matsvei under the Apache License 2.0, and
# NathenFernandes/muse-bf16-proj under the MIT License (none of its code is used here).
# "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
# Apache License 2.0." "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
# Modified for SGLang: codes and scales kept in separate buffers, an 8-bit scale format for checkpoints
# outside the six-bit range, and exact inverses.
"""Weight layout of the Hopper NVFP4 expert kernel (``muse_spark_wgs/moe_wgs.cuh``).

A ``rows x K`` matrix of E2M1 codes (two per byte, low nibble first) with one
E4M3 scale per 16 codes is stored per expert as 256-row units of K / 256 stages.
A stage is 32 KB of codes, 32-bit words ordered [warpgroup][load group][warp]
[lane][k16 step], and 4 KB of scales, bytes ordered [warpgroup][warp][lane]
[k16 step][row half]: the order in which the kernel's warpgroup matrix
multiply-accumulate (MMA) instructions consume them. Inside a stage K is permuted (``_stage_kperm``) so that each lane's k16
steps use one scale per row. When every scale byte is 0x40 + a six-bit value the
scales are stored in 3 KB per stage (``_to_six_bit``). ``unpack_*`` invert the
layout exactly.
"""

from __future__ import annotations

from typing import Optional

import torch

UNIT_ROWS = 256
STAGE_K = 256
SCALE_GROUP = 16
# Indexed as the kernel's kScaleSixBit, kScaleByte and kScaleTable (moe_wgs.cuh).
SCALE_FORMATS = ("six_bit", "byte", "table")
# Bytes of one warpgroup's six-bit scales in a stage: 128 threads x 8 scales x 6 bits.
_SIX_BIT_PIECE_BYTES = 768

# Image in the stored 32-bit word of code-vector bit 8 r + m, where byte r of the
# code vector is the checkpoint byte of MMA A-fragment register r (row half
# r & 1, k half r >> 1). The kernel's dq4() inverts this into bf16 E2M1 * 2^-126.
_CODE_BIT_IMAGES = (
    0x440, 0x200A80, 0x5115, 0x200A8000, 0x4400000, 0xA800020, 0x51150000, 0x8000200A,
    0x400, 0x200A00, 0x5015, 0x200A0000, 0x4000000, 0xA000020, 0x50150000, 0x200A,
    0x4014, 0x2002, 0x10, 0x200200, 0x40140000, 0x20020000, 0x100000, 0x2000020,
    0x1, 0x2, 0x4010, 0x200, 0x10000, 0x20000, 0x40100000, 0x2000000,
)  # fmt: skip


def _gf2_inverse(columns: tuple[int, ...]) -> list[int]:
    """Rows of the inverse of the 32 x 32 bit matrix whose column i is ``columns[i]``."""
    n = len(columns)
    rows = [sum(((columns[i] >> b) & 1) << i for i in range(n)) for b in range(n)]
    inverse = [1 << b for b in range(n)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if (rows[r] >> col) & 1)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse[col], inverse[pivot] = inverse[pivot], inverse[col]
        for r in range(n):
            if r != col and (rows[r] >> col) & 1:
                rows[r] ^= rows[col]
                inverse[r] ^= inverse[col]
    return inverse


def _transpose_bits(rows: list[int]) -> list[int]:
    n = len(rows)
    return [sum(((rows[i] >> b) & 1) << i for i in range(n)) for b in range(n)]


# Row i of the inverse map: code-vector bit i is the parity of (word & mask i).
_CODE_DECODE_MASKS = tuple(_gf2_inverse(_CODE_BIT_IMAGES))


def _signed32(value: int) -> int:
    return value - (1 << 32) if value >= 1 << 31 else value


def _byte_tables(columns: tuple[int, ...] | list[int]) -> list[list[int]]:
    """table[k][v]: image of byte k of the input having value v, for a linear bit map."""
    return [
        [
            _signed32(_xor_of(columns[8 * k + m] for m in range(8) if (v >> m) & 1))
            for v in range(256)
        ]
        for k in range(4)
    ]


def _xor_of(values) -> int:
    out = 0
    for value in values:
        out ^= value
    return out


_ENCODE_TABLES = _byte_tables(_CODE_BIT_IMAGES)
_DECODE_TABLES = _byte_tables(_transpose_bits(list(_CODE_DECODE_MASKS)))


def code_decode_masks(device: torch.device) -> torch.Tensor:
    """int32 [32] masks for moe_wgs.cuh's unpack kernel (see ``_CODE_DECODE_MASKS``)."""
    return torch.tensor(
        [_signed32(m) for m in _CODE_DECODE_MASKS], dtype=torch.int32, device=device
    )


def _apply_byte_tables(words: torch.Tensor, tables: list[list[int]]) -> torch.Tensor:
    """int32 [N] -> int32 [N]: XOR over the four bytes of each word of their table images."""
    table = torch.tensor(tables, dtype=torch.int32, device=words.device)
    data = words.view(torch.uint8).view(-1, 4).long()
    out = table[0].index_select(0, data[:, 0])
    for k in range(1, 4):
        out ^= table[k].index_select(0, data[:, k])
    return out


def _stage_kperm() -> torch.Tensor:
    """Stage position 16 s + c (k16 step s = 4 lg + j) -> stage column 16 (4 t + j) + 4 lg + i,
    t = (c >> 1) & 3, i = (c & 1) | (c >> 3) << 1: lane t's columns of step j are scale block 4 t + j.
    """
    p = torch.arange(STAGE_K)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _stage_byte_perm(device: torch.device) -> torch.Tensor:
    # The permutation keeps each (even, odd) column pair together, so it moves whole bytes.
    return (_stage_kperm()[0::2] >> 1).to(device)


def gate_up_row_order(intermediate_size: int, device: torch.device) -> torch.Tensor:
    """Row order of the checkpoint's [gate; up] matrix: 16-row block b holds in rows g
    and 8 + g the gate and up rows of the intermediate column that the down projection
    reads at its permuted K position 8 b + g."""
    if intermediate_size % STAGE_K:
        raise ValueError(
            f"intermediate size {intermediate_size} is not a multiple of {STAGE_K}"
        )
    p = torch.arange(intermediate_size)
    col = ((p >> 8) * STAGE_K + _stage_kperm()[p & (STAGE_K - 1)]).view(-1, 8)
    return torch.stack((col, col + intermediate_size), 1).reshape(-1).to(device)


def identity_row_order(num_rows: int, device: torch.device) -> torch.Tensor:
    return torch.arange(num_rows, device=device)


def _check_shape(num_rows: int, k: int) -> None:
    if num_rows % UNIT_ROWS or k % (2 * STAGE_K):
        raise ValueError(
            f"[{num_rows}, {k}] is not a multiple of [{UNIT_ROWS}, {2 * STAGE_K}]"
        )


def pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K / 2] codes in checkpoint order -> uint8 [R * K / 2] in stage order."""
    num_rows, k = codes.shape[0], 2 * codes.shape[1]
    _check_shape(num_rows, k)
    nb, nub = num_rows // 16, num_rows // UNIT_ROWS
    b = codes.view(torch.uint8).index_select(0, rows)
    b = b.view(num_rows, k // STAGE_K, STAGE_K // 2)
    b = b.index_select(2, _stage_byte_perm(codes.device))
    # [block, h, g, w, c, s, q, t] -> words [block, w, c, g, t, s] of bytes r = 2 q + h
    b = b.view(nb, 2, 8, k // 512, 8, 4, 2, 4).permute(0, 3, 4, 2, 7, 5, 6, 1)
    words = _apply_byte_tables(b.reshape(-1, 4).view(torch.int32), _ENCODE_TABLES)
    words = words.view(nb, k // 512, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4)
    words = words.reshape(nub, 4, 4, k // STAGE_K, 4, 4, 32)
    # [unit, q, warp, stage, grp, j, lane] -> [unit, stage, q, grp, warp, lane, j]
    words = words.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    return words.view(torch.uint8).view(-1)


def unpack_codes(packed: torch.Tensor, rows: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of ``pack_codes``: uint8 [R * K / 2] -> uint8 [R, K / 2]."""
    num_rows = rows.numel()
    _check_shape(num_rows, k)
    nb, nub = num_rows // 16, num_rows // UNIT_ROWS
    words = packed.view(torch.int32).view(nub, k // STAGE_K, 4, 4, 4, 32, 4)
    words = words.permute(0, 2, 4, 1, 3, 6, 5).reshape(nb, k // 512, 8, 4, 8, 4)
    words = words.permute(0, 1, 2, 4, 5, 3).contiguous().view(-1)
    b = _apply_byte_tables(words, _DECODE_TABLES).view(torch.uint8)
    b = b.view(nb, k // 512, 8, 8, 4, 4, 2, 2).permute(0, 7, 3, 1, 2, 5, 6, 4)
    b = b.reshape(num_rows, k // STAGE_K, STAGE_K // 2)
    b = b.index_select(2, torch.argsort(_stage_byte_perm(packed.device)))
    return b.reshape(num_rows, k // 2).index_select(0, torch.argsort(rows))


def _to_six_bit(packed: torch.Tensor) -> torch.Tensor:
    """Stage-order scale bytes, all in 0x40..0x7F, -> 3/4 the bytes.

    Per 1 KB warpgroup piece (128 threads x 8 bytes, v_i = byte i - 0x40): plane W,
    a uint32 per thread whose byte n is (v_n << 2) | p_n, then plane H, a uint16 per
    thread whose byte n is (v_(4 + n) << 2) | p_(4 + n). p_0..p_5 are the 2-bit fields
    of v_6 and then v_7, low bits first.
    """
    v = packed.view(-1, 128, 8).to(torch.int32) - 0x40
    v6, v7 = v[..., 6], v[..., 7]
    piece = (v6 & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3)
    plane_w = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1)
    plane_h = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1)
    out = torch.cat([plane_w.reshape(-1, 512), plane_h.reshape(-1, 256)], -1)
    return out.to(torch.uint8).view(-1)


def _from_six_bit(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``_to_six_bit``."""
    pieces = packed.view(-1, _SIX_BIT_PIECE_BYTES).to(torch.int32)
    plane_w = pieces[:, :512].reshape(-1, 128, 4)
    plane_h = pieces[:, 512:].reshape(-1, 128, 2)
    low = torch.cat([plane_w & 3, plane_h & 3], -1)
    v6 = low[..., 0] | (low[..., 1] << 2) | (low[..., 2] << 4)
    v7 = low[..., 3] | (low[..., 4] << 2) | (low[..., 5] << 4)
    v = torch.cat([plane_w >> 2, plane_h >> 2, v6[..., None], v7[..., None]], -1)
    return (v + 0x40).to(torch.uint8).view(-1)


def packed_scale_bytes(num_rows: int, k: int, scale_format: str) -> int:
    """Bytes of a [num_rows, k] matrix's scales in the kernel layout."""
    num_bytes = num_rows * k // SCALE_GROUP
    return num_bytes // 4 * 3 if scale_format == "six_bit" else num_bytes


def pack_scales(
    scales: torch.Tensor, rows: torch.Tensor, scale_format: str
) -> torch.Tensor:
    """E4M3 [R, K / 16] block scales -> uint8 [packed_scale_bytes(R, K)] in stage order."""
    num_rows, k = scales.shape[0], scales.shape[1] * SCALE_GROUP
    _check_shape(num_rows, k)
    s = scales.view(torch.uint8).index_select(0, rows)
    s = s.view(num_rows // UNIT_ROWS, 4, 4, 2, 8, k // STAGE_K, 4, 4)
    # [unit, q, warp, h, g, stage, t, j] -> [unit, stage, q, warp, g, t, j, h]
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(-1)
    return _to_six_bit(s) if scale_format == "six_bit" else s


def unpack_scales(
    packed: torch.Tensor, rows: torch.Tensor, k: int, scale_format: str
) -> torch.Tensor:
    """Inverse of ``pack_scales``: uint8 [packed_scale_bytes(R, K)] -> uint8 [R, K / 16]."""
    num_rows = rows.numel()
    _check_shape(num_rows, k)
    if scale_format == "six_bit":
        packed = _from_six_bit(packed)
    s = packed.view(num_rows // UNIT_ROWS, k // STAGE_K, 4, 4, 8, 4, 4, 2)
    s = s.permute(0, 2, 3, 7, 4, 1, 5, 6).reshape(num_rows, k // SCALE_GROUP)
    return s.index_select(0, torch.argsort(rows))


@torch.no_grad()
def pack_expert_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 [E, R, K / 2] -> uint8 [E, R * K / 2] in stage order, one expert at a time."""
    out = torch.empty(
        (codes.shape[0], codes[0].numel()), dtype=torch.uint8, device=codes.device
    )
    for e in range(codes.shape[0]):
        out[e].copy_(pack_codes(codes[e], rows))
    return out


@torch.no_grad()
def pack_expert_scales(
    scales: torch.Tensor, rows: torch.Tensor, scale_format: str
) -> torch.Tensor:
    """E4M3 [E, R, K / 16] -> uint8 [E, packed_scale_bytes(R, K)] in stage order."""
    num_experts, num_rows, k = scales.shape[0], scales.shape[1], scales.shape[2] * 16
    out = torch.empty(
        (num_experts, packed_scale_bytes(num_rows, k, scale_format)),
        dtype=torch.uint8,
        device=scales.device,
    )
    for e in range(num_experts):
        out[e].copy_(pack_scales(scales[e], rows, scale_format))
    return out


def scale_format(*scales: torch.Tensor) -> Optional[str]:
    """The most compact of ``SCALE_FORMATS`` that holds every E4M3 block-scale byte exactly.

    "six_bit": every byte is in 0x40..0x7E. "byte": every byte is a positive normal
    (0x08..0x7E), decoded with one byte permute and one integer multiply-add.
    "table": zero or subnormal bytes occur, decoded through a 256-entry table.
    None: NaN or negative bytes, which Marlin's scale encoding treats differently
    (it drops the sign), so the layer stays on Marlin.
    """
    lo, hi = 0xFF, 0x00
    for s in scales:
        b = s.view(torch.uint8)
        lo = min(lo, int(b.min()))
        hi = max(hi, int(b.max()))
    if hi > 0x7E:
        return None
    if lo >= 0x40:
        return "six_bit"
    return "byte" if lo >= 0x08 else "table"
