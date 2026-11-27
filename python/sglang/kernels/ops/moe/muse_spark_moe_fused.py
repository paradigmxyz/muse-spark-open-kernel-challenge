"""Fused NVFP4 expert forward for Muse Spark."""
from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple, Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.arch import get_sm_count
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.utils import ceil_div
if TYPE_CHECKING:
    from tvm_ffi.module import Module
LARGE_MAX_TOKENS = 384
PREFILL_MAX_TOKENS = 8192
TINY_MAX_TOKENS = 1
SMALL_MAX_TOKENS = 8
MID_MAX_TOKENS = 36
PREFILL_MIN_TOKENS = LARGE_MAX_TOKENS + MID_MAX_TOKENS + 1
HIDDEN_SIZE = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
SCALE_BYTE_MIN, SCALE_BYTE_MAX = 0x08, 0x7E
_JOB_TOKENS = 64
_FIXUP_SLOTS = 160
_PACKED_SCALE_SPAN = 64
_MID_ROWS = 16
_MID_TILE_PAIR = 512
_MID_ROW_PAD = 8
_PREFILL_TILE_ROWS = 256
_PREFILL_ROUTE_PAIRS = 256
_SLOT_HALF_QUARTER = ((0, 0), (1, 0), (0, 1), (1, 1))
_CODE_BIT_POSITIONS = (6, 7, 8, 15)
_CODE_BITS_MASK = sum(
    1 << (half * 16 + bit) for half in range(2) for bit in _CODE_BIT_POSITIONS
)
_DEFINES = {
    "MUSE_HIDDEN_SIZE": HIDDEN_SIZE,
    "MUSE_TOP_K": TOP_K,
    "MUSE_LARGE_MAX_TOKENS": LARGE_MAX_TOKENS,
    "MUSE_SMALL_MAX_TOKENS": SMALL_MAX_TOKENS,
    "MUSE_MID_MAX_TOKENS": MID_MAX_TOKENS,
    "MUSE_MID_ROWS": _MID_ROWS,
    "MUSE_MID_TILE_PAIR": _MID_TILE_PAIR,
    "MUSE_MID_ROW_PAD": _MID_ROW_PAD,
    "MUSE_JOB_TOKENS": _JOB_TOKENS,
    "MUSE_FIXUP_SLOTS": _FIXUP_SLOTS,
    "MUSE_SCALE_BYTE_MAX": SCALE_BYTE_MAX,
    "MUSE_LOCAL_EXPERTS": LOCAL_EXPERTS,
    "MUSE_PREFILL_TILE_ROWS": _PREFILL_TILE_ROWS,
    "MUSE_PREFILL_ROUTE_PAIRS": _PREFILL_ROUTE_PAIRS,
    "MUSE_CODE_BITS_MASK": _CODE_BITS_MASK,
}
def _rotate_left(value: int, shift: int) -> int:
    return (((value << 32) | value) << (shift & 31) >> 32) & 0xFFFFFFFF
def _byte_perm(a: int, b: int, select: int) -> int:
    data = [(a >> (8 * i)) & 0xFF for i in range(4)]
    data += [(b >> (8 * i)) & 0xFF for i in range(4)]
    return sum(data[(select >> (4 * i)) & 0x7] << (8 * i) for i in range(4))
def _unpack(q0: int, q1: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    mixed = _byte_perm(q0, q1, 0x6341)
    mask = _CODE_BITS_MASK
    return (
        (
            q0 & mask,
            (q0 << 6) & 0xFFFFFFFF & mask,
            _rotate_left(q0, 12) & mask,
            ((q0 << 2) & 0xFFFFFFFF ^ mixed) & mask,
        ),
        (
            q1 & mask,
            (q1 << 4) & 0xFFFFFFFF & mask,
            _rotate_left(q1, 10) & mask,
            (_rotate_left(q1, 14) ^ mixed) & mask,
        ),
    )
def _code_mask(word: int, reg: int, bit: int) -> int:
    mask = 0
    for code in range(64):
        low = 1 << code if code < 32 else 0
        high = 1 << (code - 32) if code >= 32 else 0
        if (_unpack(low, high)[word][reg] >> bit) & 1:
            mask |= 1 << code
    return mask
_Placement = tuple[tuple[tuple[int, int], ...], ...]
@cache_once
def _nibble_placement() -> _Placement:
    rows = [
        (word * 4 + reg, half * 4 + slot, _code_mask(word, reg, half * 16 + target))
        for word in range(2)
        for reg in range(4)
        for half in range(2)
        for slot, target in enumerate(_CODE_BIT_POSITIONS)
    ]
    return _invert_placement(rows)
def _invert_placement(rows: list[tuple[int, int, int]]) -> _Placement:
    width = 64
    augmented = [row | (1 << (width + n)) for n, (_, _, row) in enumerate(rows)]
    for col in range(width):
        pivot = next(n for n in range(col, width) if (augmented[n] >> col) & 1)
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        for n in range(width):
            if n != col and (augmented[n] >> col) & 1:
                augmented[n] ^= augmented[col]
    inverse = {
        next(c for c in range(width) if (a >> c) & 1): a >> width for a in augmented
    }
    return tuple(
        tuple(
            (rows[n][0], rows[n][1]) for n in range(width) if (inverse[source] >> n) & 1
        )
        for source in range(width)
    )
def _words(nibbles: torch.Tensor) -> torch.Tensor:
    word = torch.zeros(nibbles.shape[:-3], dtype=torch.int64, device=nibbles.device)
    for pair in range(2):
        for source, terms in enumerate(_nibble_placement()):
            bit = 0
            for slot, nibble in terms:
                high, quarter = _SLOT_HALF_QUARTER[slot % 4]
                lane = nibbles.select(-4, 2 * pair + slot // 4)[
                    ..., high, quarter, nibble // 4
                ]
                bit = bit ^ ((lane >> (nibble % 4)) & 1)
            word[..., 2 * pair + source // 32] |= bit << (source % 32)
    return (
        torch.where(word >= 2**31, word - 2**32, word)
        .to(torch.int32)
        .contiguous()
        .view(-1)
    )
def _column_perm(device: torch.device) -> torch.Tensor:
    index = torch.arange(256, device=device)
    s, c = index >> 4, index & 15
    return (
        16 * (4 * ((c >> 1) & 3) + (s & 3)) + 4 * (s >> 2) + ((c & 1) | ((c >> 3) << 1))
    )
def _permute_code_columns(codes: torch.Tensor) -> torch.Tensor:
    rows, columns = codes.shape[0], codes.shape[1] * 2
    nibbles = torch.stack((codes & 0xF, codes >> 4), -1).reshape(
        rows, columns // 256, 256
    )
    nibbles = nibbles.index_select(2, _column_perm(codes.device)).reshape(
        rows, columns // 2, 2
    )
    return (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
def _permute_scale_rows(rows: torch.Tensor) -> torch.Tensor:
    tiles = rows.view(-1, 2, 8)
    gate, up = tiles[:, 0, :].reshape(-1), tiles[:, 1, :].reshape(-1)
    index = torch.arange(gate.numel(), device=rows.device)
    columns = (index >> 8) * 256 + _column_perm(rows.device)[index & 255]
    return torch.stack(
        (
            gate.index_select(0, columns).view(-1, 8),
            up.index_select(0, columns).view(-1, 8),
        ),
        1,
    ).reshape(-1)
def _pack_scales_6bit(scales: torch.Tensor, base: int) -> torch.Tensor:
    delta = scales.to(torch.int64) - base
    a0, b0, a1, b1, a2, b2, a3, b3 = delta.unbind(-1)
    low = a0 | a1 << 6 | (a2 & 15) << 12 | b0 << 16 | b1 << 22 | (b2 & 15) << 28
    high = a2 >> 4 | a3 << 2 | (b2 >> 4) << 8 | b3 << 10
    low = torch.where(low >= 2**31, low - 2**32, low).to(torch.int32).contiguous()
    high = high.to(torch.uint16).contiguous()
    return torch.cat(
        [
            low.view(torch.uint8).view(*scales.shape[:-2], -1),
            high.view(torch.uint8).view(*scales.shape[:-2], -1),
        ],
        dim=-1,
    )
def _pack_expert(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor, base: int | None
) -> torch.Tensor:
    selected = _permute_code_columns(codes).index_select(0, rows)
    nibbles = torch.stack((selected & 0xF, selected >> 4), -1).reshape(
        selected.shape[0], -1
    )
    tiles = nibbles.view(nibbles.shape[0] // 16, 2, 8, 8, 8, 4, 2, 4, 2)
    words = _words(tiles.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64))
    blocks, units = rows.numel() // 16, rows.numel() // 256
    words = (
        words.view(blocks, 8, 8, 8, 4, 4)
        .permute(0, 1, 2, 5, 3, 4)
        .contiguous()
        .view(blocks, 256, 32)
    )
    words = (
        words.view(units, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 2, 4, 6, 5).contiguous()
    )
    tiled = (
        scales.view(torch.uint8).index_select(0, rows).view(units, 4, 4, 2, 8, 16, 4, 4)
    )
    tiled = tiled.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous()
    tiled = (
        tiled.view(units, 16, 4, 4, 256)
        if base is None
        else _pack_scales_6bit(tiled.view(units, 16, 4, 4, 32, 8), base)
    )
    return (
        torch.cat([words.view(torch.uint8).view(units, 16, 4, 4, 2048), tiled], dim=4)
        .contiguous()
        .view(-1)
    )
def _pack_experts(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor, base: int | None
) -> torch.Tensor:
    scale_bytes = codes.shape[-1] // 8 if base is None else codes.shape[-1] * 6 // 64
    size = rows.numel() * (codes.shape[-1] + scale_bytes)
    out = torch.empty(codes.shape[0] * size, dtype=torch.uint8, device=codes.device)
    for e in range(codes.shape[0]):
        out[e * size : (e + 1) * size].copy_(
            _pack_expert(codes[e], scales[e], rows, base)
        )
    return out
def pack_w13(
    codes: torch.Tensor, scales: torch.Tensor, base: int | None
) -> torch.Tensor:
    """Pack gate-then-up [E, 2N, K/2] codes and [E, 2N, K/16] scales into kernel order."""
    intermediate = codes.shape[1] // 2
    tile, group = (
        torch.arange(intermediate // 8, device=codes.device),
        torch.arange(8, device=codes.device),
    )
    rows = torch.stack(
        (
            8 * tile[:, None] + group[None, :],
            intermediate + 8 * tile[:, None] + group[None, :],
        ),
        1,
    )
    rows = _permute_scale_rows(rows.reshape(-1))
    return _pack_experts(codes, scales, rows, base)
def pack_w2(
    codes: torch.Tensor, scales: torch.Tensor, base: int | None
) -> torch.Tensor:
    """Pack down [E, N, K/2] codes and [E, N, K/16] scales into kernel order."""
    rows = torch.arange(codes.shape[1], device=codes.device)
    return _pack_experts(codes, scales, rows, base)
def scale_span(*scales: torch.Tensor) -> tuple[int, int]:
    """The lowest and highest scale byte over all the scale tensors."""
    return (
        min(int(s.view(torch.uint8).min()) for s in scales),
        max(int(s.view(torch.uint8).max()) for s in scales),
    )
def scales_supported(span: tuple[int, int]) -> bool:
    """The kernel decodes normal FP8 scale bytes only."""
    return span[0] >= SCALE_BYTE_MIN and span[1] <= SCALE_BYTE_MAX
def scale_base(span: tuple[int, int]) -> int | None:
    """The lowest scale byte if every scale byte fits a 6-bit offset from it, else None."""
    return span[0] if span[1] - span[0] < _PACKED_SCALE_SPAN else None
class _Kernel(NamedTuple):
    source: str
    entry: str
    exports: tuple[str, ...] = ("scratch",)
_KERNELS = {
    "large": _Kernel("muse_spark/moe_fused.cuh", "MuseSparkMoeFused::run"),
    "tiny": _Kernel("muse_spark/moe_fused_small.cuh", "MuseSparkMoeSmall<false>::run"),
    "small": _Kernel("muse_spark/moe_fused_small.cuh", "MuseSparkMoeSmall<true>::run"),
    "mid": _Kernel("muse_spark/moe_fused_mid.cuh", "MuseSparkMoeMid::run"),
    "prefill": _Kernel(
        "muse_spark/moe_prefill.cuh", "MuseSparkMoePrefill::run", ("sizes",)
    ),
}
_SCRATCH_DTYPES = (torch.int32, torch.float32, torch.bfloat16)
@cache_once
def _jit_module(kind: str, packed_scales: bool) -> Module:
    kernel = _KERNELS[kind]
    owner = kernel.entry.rsplit("::", 1)[0]
    defines = {"MUSE_PACKED_SCALES": int(packed_scales), **_DEFINES}
    return load_jit(
        f"muse_spark_moe_{kind}_packed{int(packed_scales)}",
        cuda_files=[kernel.source],
        cuda_wrappers=[("run", kernel.entry), *((n, f"{owner}::{n}") for n in kernel.exports)],
        extra_cuda_cflags=["-O3", *(f"-D{k}={v}" for k, v in defines.items())],
    )
@cache_once
def _zeroed_scratch(
    kind: str, sizes: tuple[int, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    return tuple(torch.zeros(n, dtype=dt, device=device) for n, dt in zip(sizes, _SCRATCH_DTYPES))
@cache_once
def _scratch(
    kind: str, packed_scales: bool, device: torch.device
) -> tuple[torch.Tensor, ...]:
    sizes = tuple(int(n) for n in _jit_module(kind, packed_scales).scratch())
    return _zeroed_scratch(kind, sizes, device)
def _kind(tokens: int) -> str:
    if tokens <= TINY_MAX_TOKENS:
        return "tiny"
    if tokens <= SMALL_MAX_TOKENS:
        return "small"
    return "mid" if tokens <= MID_MAX_TOKENS else "large"
def _scale_base_arg(base: int | None) -> int:
    return -1 if base is None else base
def _decode_chunks(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    base = layer.fused_moe_scale_base
    sms = get_sm_count(x.device.index)
    weights = (
        layer.w13_weight_scale_2,
        layer.w2_weight_scale_2,
        layer._post_expert_norm_weight,
        layer.w13_weight,
        layer.w2_weight,
    )
    for start in range(0, x.shape[0], LARGE_MAX_TOKENS):
        end = min(start + LARGE_MAX_TOKENS, x.shape[0])
        kind = _kind(end - start)
        _jit_module(kind, base is not None).run(
            *weights,
            *_scratch(kind, base is not None, x.device),
            x[start:end],
            topk_ids[start:end],
            topk_weights[start:end],
            out[start:end],
            layer._post_expert_norm_eps,
            LOCAL_EXPERTS,
            layer.local_expert_offset,
            _scale_base_arg(base),
            sms,
        )
def _prefill_chunk(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    tokens, base = x.shape[0], layer.fused_moe_scale_base
    mod = _jit_module("prefill", base is not None)
    pairs, rows, plan, zeroed = (int(v) for v in mod.sizes(tokens))
    ints = torch.empty(plan + 2 * pairs + zeroed, dtype=torch.int32, device=x.device)
    plan, routes, zeroed = ints.split([plan, 2 * pairs, zeroed])
    routes = routes.view(2, tokens, TOP_K)
    rows_out = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
    inter = torch.empty((rows, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
    mod.run(
        layer.w13_weight_scale_2,
        layer.w2_weight_scale_2,
        layer.w13_weight,
        layer.w2_weight,
        x,
        topk_ids,
        plan,
        routes,
        zeroed,
        rows_out,
        inter,
        layer.local_expert_offset,
        _scale_base_arg(base),
        get_sm_count(x.device.index),
    )
    fused_post_expert_norm_weighted_sum(
        rows_out,
        topk_weights,
        norm_weight=layer._post_expert_norm_weight,
        eps=layer._post_expert_norm_eps,
        weight_first=layer._post_expert_norm_weight_first,
        route_rows=routes[1],
        out=out,
    )
def fused_moe(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted, normed output [M, H] bf16 of this rank's experts for global top-k ids."""
    if out is None:
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    tokens = x.shape[0]
    chunks = max(1, ceil_div(tokens, PREFILL_MAX_TOKENS))
    step = max(1, ceil_div(tokens, chunks))
    for start in range(0, tokens, step):
        end = min(start + step, tokens)
        chunk = (
            x[start:end],
            topk_ids[start:end],
            topk_weights[start:end],
            out[start:end],
        )
        if end - start >= PREFILL_MIN_TOKENS:
            _prefill_chunk(layer, *chunk)
        else:
            _decode_chunks(layer, *chunk)
    return out
