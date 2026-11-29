from __future__ import annotations
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
HIDDEN_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
NUM_COUNTERS = 64
_UNIT_K = 64
_UNIT_ROWS = 64
_SUBTILE_ROWS = 16
_GROUP_SIZE = 16
_TILES_SMALL = (64, 16, 2)
_TILES_MEDIUM = (128, 16, 2)
_TILES_LARGE = (256, 64, 64)
_TILES_LONG = (256, 128, 256)
_TILES_WIDE = (256, 128, 512)
_MAX_TOKENS_LARGE = 32 * _TILES_LARGE[2]
_MAX_TOKENS_LONG = 32 * _TILES_LONG[2]
_MAX_TOKENS_PER_LAUNCH = 32 * _TILES_WIDE[2]
_MAX_TOKENS_MMA = 32 * _TILES_SMALL[2] - 1
_MIN_PAIRS_PER_SM_MEDIUM = 16 / 132
_MIN_PAIRS_PER_SM_LARGE = 64 / 132
_PAIR_PADDING = MAX_LOCAL_EXPERTS * 8
_E5M3_BIAS = 22
_CODE_BITS = (((15, 8, 7, 6), (31, 24, 23, 22)), ((11, 4, 3, 2), (27, 20, 19, 18)), ((21, 14, 13, 12), (5, 30, 29, 28)),
    ((9, 10, 1, 0), (25, 26, 17, 16)))
def _entry_name(tiles: tuple[int, int, int]) -> str:
    return "experts_%dx%dx%d" % tiles
@cache_once
def _jit_module():
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(
            "muse_spark_nvfp4_experts requires an SM90 (Hopper) device: it uses wgmma and "
            "the 227 KB shared-memory budget"
        )
    return load_jit("muse_spark_nvfp4_experts_sm90", cuda_files=["muse_spark/nvfp4_experts_sm90.cuh"],
        cuda_wrappers=[(_entry_name(t), f"muse_spark_nvfp4_experts<{', '.join(map(str, t))}>") for t
        in (_TILES_SMALL, _TILES_MEDIUM, _TILES_LARGE, _TILES_LONG, _TILES_WIDE)])
def load_kernel() -> None:
    _jit_module()
def block_scales_packable(scale: torch.Tensor) -> bool:
    return scale.dtype == torch.float8_e4m3fn and bool(scale.float().isfinite().all())
def _encode_block_scales(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    value = scale.float()
    mantissa, exponent = torch.frexp(value.abs())
    fraction = (mantissa * 16 - 8).to(torch.int32)
    encoded = ((exponent - 1 + _E5M3_BIAS) << 3) | fraction
    return torch.where(value != 0, encoded, 0).to(torch.uint8), value < 0
def _pack_one_expert(weight: torch.Tensor, scale: torch.Tensor, *, gated: bool) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = weight.shape[0], weight.shape[1] * 2
    scale_bytes, negative = _encode_block_scales(scale)
    codes = torch.stack((weight & 0xF, weight >> 4), dim=-1).reshape(rows, k)
    codes ^= negative.repeat_interleave(_GROUP_SIZE, dim=1).to(torch.uint8) << 3
    codes *= (scale_bytes != 0).repeat_interleave(_GROUP_SIZE, dim=1)
    def to_subtiles(t: torch.Tensor) -> torch.Tensor:
        if not gated:
            return t.reshape(rows // _SUBTILE_ROWS, _SUBTILE_ROWS, t.shape[1])
        gate, up = t[: rows // 2], t[rows // 2 :]
        return torch.cat((gate.reshape(-1, 8, t.shape[1]), up.reshape(-1, 8, t.shape[1])), dim=1)
    codes, scale_bytes = to_subtiles(codes), to_subtiles(scale_bytes)
    subtiles, k64 = codes.shape[0], k // _UNIT_K
    codes = codes.reshape(subtiles, 2, 8, k64, 4, 2, 4, 2)
    codes = codes.permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(subtiles, k64, 32, 4, 8)
    words = torch.zeros(codes.shape[:-1], dtype=torch.int32, device=codes.device)
    for index in range(8):
        register = (index >> 2) + 2 * ((index >> 1) & 1)
        code = codes[..., index].to(torch.int32)
        for field, bit in zip((3, 2, 1, 0), _CODE_BITS[register][index & 1]):
            words |= ((code >> field) & 1) << bit
    words ^= (((words >> 8) & 0x30203) ^ ((words >> 16) & 0x202) ^ ((words >> 24) & 2) ^ ((words << 8) & 0x4000400))
    code_bytes = words.view(torch.uint8).reshape(subtiles, k64, 512)
    scale_bytes = scale_bytes.reshape(subtiles, 2, 8, k64, 4).permute(0, 3, 2, 4, 1)
    scale_bytes = scale_bytes.reshape(subtiles, k64, 64)
    def to_units(t: torch.Tensor) -> torch.Tensor:
        blocks = subtiles * _SUBTILE_ROWS // _UNIT_ROWS
        t = t.reshape(blocks, 4, k64, -1).permute(0, 2, 1, 3)
        return t.reshape(blocks, k64, -1)
    return to_units(code_bytes), to_units(scale_bytes)
def pack_nvfp4_expert_weights(weight: torch.Tensor, scale: torch.Tensor, *, gated: bool) -> tuple[torch.Tensor,
        torch.Tensor]:
    num_experts, rows, half_k = weight.shape
    blocks, k64 = rows // _UNIT_ROWS, 2 * half_k // _UNIT_K
    codes = weight.view(num_experts, blocks, k64, -1)
    scales = scale.view(torch.uint8).view(num_experts, blocks, k64, -1)
    for expert in range(num_experts):
        codes[expert], scales[expert] = _pack_one_expert(weight[expert], scale[expert], gated=gated)
    return codes, scales
def _tile_shape(num_tokens: int, local_fraction: float, num_sms: int) -> tuple[int, int, int]:
    if num_tokens > _MAX_TOKENS_LARGE:
        return _TILES_LONG
    pairs_per_sm = num_tokens * TOP_K * local_fraction / num_sms
    if num_tokens > _MAX_TOKENS_MMA or pairs_per_sm >= _MIN_PAIRS_PER_SM_LARGE:
        return _TILES_LARGE
    if pairs_per_sm >= _MIN_PAIRS_PER_SM_MEDIUM:
        return _TILES_MEDIUM
    return _TILES_SMALL
def muse_spark_nvfp4_experts(hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, *,
        w13: tuple[torch.Tensor, torch.Tensor], w2: tuple[torch.Tensor, torch.Tensor], w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor, norm_weight: torch.Tensor, eps: float, local_start: int, local_fraction: float,
        num_sms: int) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    out = torch.empty_like(hidden_states)
    module = _jit_module()
    num_launches = -(-num_tokens // _MAX_TOKENS_PER_LAUNCH)
    launch_tokens = -(-num_tokens // max(num_launches, 1))
    wide = launch_tokens > _MAX_TOKENS_LONG
    pair_capacity = (-(-launch_tokens // 2) if wide else launch_tokens) * TOP_K + _PAIR_PADDING
    device = hidden_states.device
    x_sorted = torch.empty((64, pair_capacity, 64), dtype=torch.bfloat16, device=device)
    act = torch.empty_like(x_sorted)
    y = torch.empty((pair_capacity, HIDDEN_SIZE), dtype=torch.float32, device=device)
    counters = torch.empty(NUM_COUNTERS, dtype=torch.int32, device=device)
    spans = []
    for start in range(0, num_tokens, launch_tokens):
        stop = min(start + launch_tokens, num_tokens)
        spans.append((start, stop, 0))
        if wide:
            mid = start + -(-(stop - start) // 2)
            spans += [(start, mid, 1), (mid, stop, 2)]
    for start, stop, overflow_pass in spans:
        tiles = _TILES_WIDE if wide else _tile_shape(stop - start, local_fraction, num_sms)
        getattr(module, _entry_name(tiles))(out[start:stop], hidden_states[start:stop], topk_ids[start:stop],
            topk_weights[start:stop], *w13, *w2, w13_global_scale, w2_global_scale, norm_weight, counters, x_sorted,
            act, y, local_start, eps, num_sms, num_sms, overflow_pass)
    return out
