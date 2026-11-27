import torch

from sglang.kernels.kda_kernels.muse_spark_sm90 import nvfp4_pack as pack

AS_STOCK = True
DEC4 = True
_TABLES: dict = {}


def tables(device):
    key = (str(device), bool(AS_STOCK), bool(DEC4))
    if key not in _TABLES:
        value = torch.arange(1 << 16, dtype=torch.int64, device=device)
        halves = []
        for half in (0, 1):
            word = torch.zeros(1 << 16, dtype=torch.int64, device=device)
            for i in range(4):
                name, shift, sign_bit = pack.CODE_FIELDS[(half, i)]
                code = (value >> (4 * i)) & 0xF
                if DEC4:
                    c, sign = code & 7, code >> 3
                    register, high = half + 2 * (i // 2), i % 2
                    if register < 3:
                        word |= (c << (6 - 3 * register + 16 * high)) | (
                            sign << (15 - 3 * register + 16 * high)
                        )
                    else:
                        at = 16 * (1 - high)
                        word |= (
                            (((c >> 1) & 1) << (10 + at))
                            | (((c >> 2) & 1) << (11 + at))
                            | (sign << (13 + at))
                            | ((c & 1) << (14 + at))
                        )
                    continue
                index = pack._index_lut(
                    pack.TABLE_A if name == "A" else pack.TABLE_B, device
                )[code & 7]
                field = (index << shift) | ((code >> 3) << sign_bit)
                word |= (field | (field >> 32)) & 0xFFFFFFFF
            halves.append(
                torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)
            )
        scale = (
            torch.arange(256, dtype=torch.int64, device=device)
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            .double()
        )
        valid = torch.isfinite(scale)
        magnitude = torch.where(
            valid & (scale != 0), scale.abs(), torch.ones_like(scale)
        )
        fraction, exponent = torch.frexp(magnitude)
        exponent = exponent.long() - 1
        mantissa = torch.round((fraction * 2 - 1) * 8).long()
        valid &= (exponent >= -9) & (exponent <= 8) & (mantissa >= 0) & (mantissa <= 7)
        valid &= (
            torch.exp2(exponent.double()) * (1 + mantissa.double() / 8) == magnitude
        )
        code = (((exponent + 9) << 3) | mantissa).to(torch.int32)
        flip = torch.where(scale < 0, 0x8888, 0).to(torch.int32)
        keep = torch.where(scale == 0, 0x8888, 0xFFFF).to(torch.int32)
        if AS_STOCK:
            flip = torch.zeros_like(flip)
            keep = torch.where(valid & (scale.abs() < 2.0**-6), 0x8888, keep).to(
                torch.int32
            )
        _TABLES[key] = (halves[0], halves[1], code, flip, keep, valid)
    return _TABLES[key]


def pack_expert(packed: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor):
    half0, half1, code, flip, keep, valid = tables(packed.device)
    tiles, groups = rows.shape[0], packed.shape[1] * 2 // 64
    byte = sf.contiguous().view(torch.uint8).int()
    if not bool(valid[byte].all()):
        raise ValueError("a block scale is not an FP8 E4M3 value")
    pieces = packed.contiguous().view(torch.int16).int() & 0xFFFF
    pieces = (
        pieces.view(byte.shape[0], byte.shape[1], 4) ^ flip[byte][..., None]
    ) & keep[byte][..., None]
    order = rows.reshape(-1)
    pieces = pieces[order].view(tiles, 2, 8, groups, 4, 4)
    word = half0[pieces[:, 0]] | half1[pieces[:, 1]]
    word = word.permute(0, 2, 1, 3, 4).reshape(tiles, groups, 32, 4)
    stored = code[byte][order].view(tiles, 2, 8, groups, 4)
    pair = (
        (stored[:, 0] | (stored[:, 1] << 8))
        .permute(0, 2, 1, 3)
        .reshape(tiles, groups, 32)
    )
    pair = torch.where(pair >= 1 << 15, pair - (1 << 16), pair).to(torch.int16)
    return word.contiguous(), pair.contiguous()


def pack_layer(
    packed: torch.Tensor,
    sf: torch.Tensor,
    rows: torch.Tensor,
    start: int = 0,
    count: int | None = None,
):
    count = packed.shape[0] - start if count is None else count
    tiles, groups = rows.shape[0], packed.shape[2] * 2 // 64
    codes = torch.empty(
        (count, tiles, groups, 32, 4), dtype=torch.int32, device=packed.device
    )
    scales = torch.empty(
        (count, tiles, groups, 32), dtype=torch.int16, device=packed.device
    )
    for e in range(count):
        codes[e], scales[e] = pack_expert(packed[start + e], sf[start + e], rows)
    return codes, scales
