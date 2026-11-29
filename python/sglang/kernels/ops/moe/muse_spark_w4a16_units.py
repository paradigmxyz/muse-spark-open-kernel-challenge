"""Weight units of the Muse Spark NVFP4 W4A16 expert kernels (``csrc/muse_spark/moe_w4a16.cuh``).

An expert weight ``[N, K]`` (NVFP4) becomes ``[N / 256 tiles, K / 128 units, UNIT_BYTES]`` (layout in
the .cuh header). The repack is lossless: ``repack_experts`` checks every expert round-trips.
"""

from __future__ import annotations

import functools

import torch

TILE_ROWS = 256
GROUP_K = 64
UNIT_K = 128
CODE_BYTES = TILE_ROWS * GROUP_K // 2
SCALE_BYTES = TILE_ROWS * GROUP_K // 16
UNIT_BYTES = 2 * (CODE_BYTES + SCALE_BYTES)

# (row half h, column pair cp) -> bit positions of the low / high column's 4-bit code in a fragment word;
# dequant_word() in the kernel extracts them with masks 0x81C081C0 and 0x001B001B.
_BITPOS = {
    (0, 0): ([6, 7, 8, 15], [22, 23, 24, 31]),
    (1, 0): ([28, 29, 30, 5], [12, 13, 14, 21]),
    (0, 1): ([25, 26, 27, 2], [9, 10, 11, 18]),
    (1, 1): ([3, 4, 0, 1], [19, 20, 16, 17]),
}
# e5m3 byte = (exponent + 9) * 8 + 3-bit mantissa; it covers every positive E4M3 value exactly.
_SCALE_EXP_BIAS = 9
# Codes per repack pass: its temporaries are a few times this, so the load's peak stays near one expert's.
_PASS_CODE_BYTES = 64 << 20


@functools.cache
def _word_bit_luts(*, inverse: bool) -> torch.Tensor:
    """Two 65536-entry int32 CPU tables moving a word's bits as _BITPOS says (or back); table k maps source bits
    [16 k, 16 k + 16). Source byte 2 h + cp holds two codes, column 0 in its low nibble."""
    dst = torch.empty(32, dtype=torch.int64)
    for (h, cp), positions in _BITPOS.items():
        for cl, pos in enumerate(positions):
            for b in range(4):
                dst[8 * (2 * h + cp) + 4 * cl + b] = pos[b]
    if inverse:
        dst = torch.empty_like(dst).scatter_(0, dst, torch.arange(32))
    v = torch.arange(1 << 16, dtype=torch.int64).view(-1, 1)
    bit = torch.arange(16).view(1, -1)
    luts = [(((v >> bit) & 1) << dst[16 * k : 16 * k + 16]).sum(-1) for k in (0, 1)]
    return torch.stack(luts).to(torch.uint32).view(torch.int32)


def _move_word_bits(x: torch.Tensor, luts: torch.Tensor) -> torch.Tensor:
    """int32 words -> int32 words with every bit moved as `luts` (from _word_bit_luts) says."""
    lo = luts[0].index_select(0, (x & 0xFFFF).flatten())
    hi = luts[1].index_select(0, ((x >> 16) & 0xFFFF).flatten())
    return (lo | hi).view(x.shape)


def _encode_scales(sf: torch.Tensor) -> torch.Tensor:
    """E4M3 [..., K / 16] -> e5m3 bytes. A zero scale encodes as byte 0; its block's codes are zeroed by the caller."""
    f = sf.float()
    if not torch.isfinite(f).all() or (f < 0).any():
        raise ValueError(
            "NVFP4 block scales must be finite and non-negative for the muse_spark_w4a16 weight units; "
            "use --moe-runner-backend marlin for this checkpoint"
        )
    nz = f > 0
    e = torch.floor(torch.log2(torch.where(nz, f, torch.ones_like(f))))
    m8 = torch.where(nz, (f / torch.exp2(e) - 1.0) * 8, torch.zeros_like(f))
    byte = torch.where(nz, (e + _SCALE_EXP_BIAS) * 8 + m8, torch.zeros_like(f))
    return byte.to(torch.uint8)


def _decode_scales(byte: torch.Tensor) -> torch.Tensor:
    b = byte.to(torch.int32)
    return (
        torch.exp2((b >> 3).float() - _SCALE_EXP_BIAS) * (1 + (b & 7).float() / 8)
    ).to(torch.float8_e4m3fn)


def _row_perm(rows: int, *, gated: bool, device: torch.device) -> torch.Tensor:
    """Row order inside each 256-row tile.

    gated (gate_up, [2 I, K]): m16 tile mi = v * 8 + b * 4 + w (v warpgroup, b 0 gate / 1 up, w warp) holds
    columns T * 128 + v * 64 + q of half b, q = 16 w + 4 (g >> 1) + 2 (g & 1) + (rho >= 8), g = rho & 7: a lane's
    gate and up values meet in one thread, and its output columns are adjacent in GEMM2's K order.
    down ([H, I]): rows rho and rho + 8 of each m16 tile are outputs 2 rho and 2 rho + 1 (one BF16x2 store).
    """
    if gated:
        inter = rows // 2
        T = torch.arange(inter // 128, device=device).view(-1, 1, 1, 1, 1)
        v = torch.arange(2, device=device).view(1, -1, 1, 1, 1)
        b = torch.arange(2, device=device).view(1, 1, -1, 1, 1)
        w = torch.arange(4, device=device).view(1, 1, 1, -1, 1)
        rho = torch.arange(16, device=device).view(1, 1, 1, 1, -1)
        g = rho & 7
        q = 16 * w + 4 * (g >> 1) + 2 * (g & 1) + (rho >= 8).long()
        return (T * 128 + v * 64 + q + b * inter).reshape(-1)
    rho = torch.arange(16, device=device)
    src = torch.where(rho < 8, 2 * rho, 2 * (rho - 8) + 1)
    return (
        torch.arange(rows // 16, device=device).view(-1, 1) * 16 + src.view(1, -1)
    ).reshape(-1)


def _pack(w: torch.Tensor, sf: torch.Tensor, *, gated: bool) -> torch.Tensor:
    """Experts: uint8 [n, R, K / 2] codes + E4M3 [n, R, K / 16] scales -> uint8 [n, R / 256, K / 128, UNIT_BYTES]."""
    n, R, K = w.shape[0], w.shape[1], w.shape[2] * 2
    perm = _row_perm(R, gated=gated, device=w.device)
    zero = (sf.view(torch.uint8) & 0x7F) == 0
    codes = w.view(n, R, K // 16, 8).masked_fill(zero.unsqueeze(-1), 0)[:, perm]
    # [n, m16 tile, row half h, row g, K group, lane col, word, col pair cp] -> the lane's 4 bytes, in (h, cp) order
    lane_bytes = codes.view(n, R // 16, 2, 8, K // 64, 4, 4, 2).permute(
        0, 1, 4, 3, 5, 6, 2, 7
    )
    lane_words = lane_bytes.reshape(n, R // 16, K // 64, 8, 4, 4, 4).view(torch.int32)
    words = _move_word_bits(lane_words, _word_bit_luts(inverse=False).to(w.device))
    cb = (
        words.view(n, R // TILE_ROWS, 16, K // 64, 32, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(torch.uint8)
        .reshape(n, R // TILE_ROWS, K // UNIT_K, 2 * CODE_BYTES)
    )
    # lane (g, t) of m16 tile mi owns scale bytes of rows g and g + 8, K block 4 G + t (G the K group)
    sc = (
        _encode_scales(sf[:, perm])
        .view(n, R // TILE_ROWS, 2, 2, 4, 2, 8, K // 64, 4)
        .permute(0, 1, 7, 2, 4, 6, 8, 3, 5)
    )
    sb = sc.contiguous().reshape(n, R // TILE_ROWS, K // UNIT_K, 2 * SCALE_BYTES)
    return torch.cat((cb, sb), dim=-1)


def _unpack(units: torch.Tensor, *, gated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of _pack: (codes [n, R, K / 2], E4M3 scales [n, R, K / 16]); zero-scale blocks have zero codes."""
    n, n_t, n_u = units.shape[:3]
    R, K = n_t * TILE_ROWS, n_u * UNIT_K
    cb, sb = units[..., : 2 * CODE_BYTES], units[..., 2 * CODE_BYTES :]
    words = (
        cb.contiguous()
        .view(torch.int32)
        .view(n, n_t, K // 64, 16, 32, 4)
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
    )
    lane_bytes = _move_word_bits(words, _word_bit_luts(inverse=True).to(units.device))
    codes = (
        lane_bytes.view(torch.uint8)
        .view(n, R // 16, K // 64, 8, 4, 4, 2, 2)
        .permute(0, 1, 6, 3, 2, 4, 5, 7)
        .reshape(n, R, K // 2)
    )
    sc = (
        sb.contiguous()
        .view(n, n_t, K // 64, 2, 4, 8, 4, 2, 2)
        .permute(0, 1, 3, 7, 4, 8, 5, 2, 6)
    )
    sf = _decode_scales(sc.reshape(n, R, K // 16))
    perm = _row_perm(R, gated=gated, device=units.device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(R, device=units.device)
    return codes[:, inv], sf[:, inv]


def pack_matrix(w: torch.Tensor, sf: torch.Tensor, *, gated: bool) -> torch.Tensor:
    """One expert: uint8 [R, K / 2] codes + E4M3 [R, K / 16] scales -> uint8 [R / 256, K / 128, UNIT_BYTES]."""
    return _pack(w.unsqueeze(0), sf.unsqueeze(0), gated=gated)[0]


def unpack_matrix(
    units: torch.Tensor, *, gated: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of pack_matrix: (packed codes [R, K / 2], E4M3 scales [R, K / 16]); zero-scale blocks have zero codes."""
    w, sf = _unpack(units.unsqueeze(0), gated=gated)
    return w[0], sf[0]


def _units_like(w: torch.Tensor) -> torch.Tensor:
    E, R, K = w.shape[0], w.shape[1], w.shape[2] * 2
    return torch.empty(
        (E, R // TILE_ROWS, K // UNIT_K, UNIT_BYTES), dtype=torch.uint8, device=w.device
    )


def _repack(
    w: torch.Tensor, sf: torch.Tensor, out: torch.Tensor, *, gated: bool
) -> None:
    """A few experts per pass, each pass checked by unpacking it again."""
    step = max(1, _PASS_CODE_BYTES // w[0].numel())
    for e in range(0, w.shape[0], step):
        out[e : e + step] = _pack(w[e : e + step], sf[e : e + step], gated=gated)
        w_back, sf_back = _unpack(out[e : e + step], gated=gated)
        zero = (sf[e : e + step].view(torch.uint8) & 0x7F) == 0
        codes = w[e : e + step].view(*zero.shape, 8).masked_fill(zero.unsqueeze(-1), 0)
        same_codes = torch.equal(w_back.view(*zero.shape, 8), codes)
        same_scales = torch.equal(
            sf_back.view(torch.uint8).masked_fill(zero, 0),
            sf[e : e + step].view(torch.uint8).masked_fill(zero, 0),
        )
        if not (same_codes and same_scales):
            raise ValueError(
                "NVFP4 expert weights do not round-trip through the W4A16 unit layout; "
                "use --moe-runner-backend marlin for this checkpoint"
            )


@torch.no_grad()
def repack_experts(
    w13: torch.Tensor, w13_sf: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local experts' gate_up [E, 2 I, H / 2] and down [E, H, I / 2] (+ E4M3 scales) -> units, same byte count.
    Raises ValueError for a negative or non-finite scale, or an expert that does not round-trip."""
    w13_sf, w2_sf = w13_sf.view(torch.float8_e4m3fn), w2_sf.view(torch.float8_e4m3fn)
    # Both outputs first, before any pass's temporaries, so neither is carved out of a freed temporary.
    out13, out2 = _units_like(w13), _units_like(w2)
    _repack(w13, w13_sf, out13, gated=True)
    _repack(w2, w2_sf, out2, gated=False)
    return out13, out2


def units_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """bf16(scale) * 2^119: exactly what ``nvfp4_marlin_process_global_scale`` gives Marlin (2^119 undoes the
    dequant offset)."""
    return (
        (scale_2.to(torch.bfloat16).float() * 2.0**119).to(torch.bfloat16).contiguous()
    )
