"""Routed NVFP4 experts on Hopper as one fused kernel, from the pre-expert norm's output to the weighted route sum.

Portions adapted from Lee Penkman (https://github.com/lee101/openkernels, Apache-2.0) and vjeux/okc-2026
(https://github.com/vjeux/okc-2026, commit f35a41e, Apache License 2.0); full notices are in moe_x1.cuh.

Stock's Marlin arithmetic and signed zeros on losslessly moved NVFP4 codes and scales; only the summation order differs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from torch import nn
    from tvm_ffi.module import Module

MAX_TOKENS = 512
MAX_LARGE_T_TOKENS = 32768
WIDE_MIN_TOKENS = 1025
HIDDEN = 4096
EXPERTS = 32
TOPK = 8
ROUTE_BINS = 48
replica_forwards = [0, 0]
_E4M3_BYTE_MAX = 126
_E4M3_MIN_NORMAL_BYTE = 8


class MoeXBank(msgspec.Struct):
    w1: torch.Tensor
    w2: torch.Tensor
    g1: torch.Tensor
    g2: torch.Tensor
    norm_weight: torch.Tensor
    rank: torch.Tensor
    eps: float
    lo: int
    pre_norm: Optional[nn.Module] = None
    pre_weight: Optional[torch.Tensor] = None
    pre_eps: float = 0.0
    rep: Optional[torch.Tensor] = None
    ranks: Optional[torch.Tensor] = None

    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.w1, self.w2, self.g1, self.g2, self.norm_weight, self.rank)


@cache_once
def _module() -> Module:
    return load_jit(
        "muse_spark_moe_x1",
        cuda_files=["muse_spark/moe_x1.cuh"],
        cuda_wrappers=[
            ("muse_spark_moe_x1_setup", "muse_spark_moe_x1_setup"),
            ("muse_spark_moe_x1_run", "muse_spark_moe_x1_run"),
            ("muse_spark_moe_x1_run_big", "muse_spark_moe_x1_run_big"),
        ],
    )


@cache_once
def _setup(device_index: int) -> tuple[bool, bool, bool]:
    with torch.cuda.device(device_index):
        ready = int(_module().muse_spark_moe_x1_setup())
    return ready >= 1, ready >= 2, ready >= 3


def _jit_module(device_index: Optional[int] = None) -> tuple[Module, bool, bool, bool]:
    index = torch.cuda.current_device() if device_index is None else device_index
    return (_module(), *_setup(index))


def moe_x_path(tokens: int, device_index: Optional[int] = None) -> str:
    if tokens <= MAX_TOKENS:
        return "512-token launches"
    ready = _jit_module(device_index)
    if ready[2]:
        wide = ready[3] and tokens >= WIDE_MIN_TOKENS
        return "large-T schedule, wide tiles" if wide else "large-T schedule"
    return "512-token launches, large-T schedule unavailable"


_POS = (6, 7, 8, 15)
_R5_ROT = ((0, 0, 0, 0), (6, 6, 6, 6), (12, 12, 12, 12), (2, 10, 10, 10))


def _r5_word(pair: int, hi: int, code: torch.Tensor) -> torch.Tensor:
    word = torch.zeros_like(code)
    for bit, (target, rot) in enumerate(zip(_POS, _R5_ROT[pair])):
        word |= ((code >> bit) & 1) << ((target + 16 * hi - rot) % 32)
    return word


def _gx_word(r: torch.Tensor) -> torch.Tensor:
    """Linear GF(2) recoding of a rotated word into the stored masks: invertible, so lossless."""
    mask = 0x81C081C0

    def bit(v, i):
        return (v >> i) & 1

    a0 = r & mask
    a1 = (r << 6) & mask
    a2 = ((r << 12) | (r >> 20)) & mask
    a3 = (((r << 10) | (r >> 22)) & 0x81808180) | ((r << 2) & 0x00400040)
    p = {}
    for i in (6, 7, 8, 15, 22, 23, 24, 31):
        p[i] = bit(a0, i)
        p[(i - 12) % 32] = bit(a2, i)

    def x(i):
        return bit(a1, i)

    def y(i):
        return bit(a3, i)

    p[0] = x(8) ^ p[6]
    p[2] = y(8) ^ p[0]
    p[30] = y(6) ^ p[0]
    p[4] = x(6) ^ p[30]
    p[5] = x(7) ^ p[31]
    p[1] = y(7) ^ p[31]
    p[13] = x(15) ^ p[7]
    p[9] = y(15) ^ p[7]
    p[16] = x(24) ^ p[22]
    p[18] = y(24) ^ p[16]
    p[14] = y(22) ^ p[16]
    p[20] = x(22) ^ p[14]
    p[21] = x(23) ^ p[15]
    p[17] = y(23) ^ p[15]
    p[29] = x(31) ^ p[23]
    p[25] = y(31) ^ p[23]
    word = torch.zeros_like(r)
    for i in range(32):
        word = word | (p[i] << i)
    return word


def _code_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    v = torch.arange(65536, dtype=torch.int64, device=device)
    tables = []
    for pairs in ((0, 2), (1, 3)):
        word = torch.zeros_like(v)
        for j, (pair, hi) in enumerate(((pairs[0], 0), (pairs[0], 1), (pairs[1], 0), (pairs[1], 1))):
            word |= _r5_word(pair, hi, (v >> (4 * j)) & 15)
        tables.append(_gx_word(word))
    return tables[0], tables[1]


def _as_i32(word: torch.Tensor) -> torch.Tensor:
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _records(
    weight: torch.Tensor,
    scale: torch.Tensor,
    perm: torch.Tensor,
    tables: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    rows, half_k = weight.shape
    tiles, stages = rows // 16, half_k // 256
    pairs = weight[perm].contiguous().view(torch.int16).reshape(tiles, 16, stages, 8, 4, 4)
    pairs = pairs.to(torch.int64) & 0xFFFF
    word = tables[0][pairs[:, :8]] ^ tables[1][pairs[:, 8:]]
    del pairs
    word = _as_i32(word).permute(0, 2, 3, 1, 4, 5).contiguous().view(torch.uint8)
    word = word.view(tiles, stages * 8, 512)
    s = scale[perm].contiguous().view(tiles, 16, stages, 8, 4)
    s = torch.stack((s[:, :8], s[:, 8:]), -1).permute(0, 2, 1, 4, 3, 5).contiguous()
    s = s.view(tiles, stages, 32, 2, 8).permute(0, 1, 3, 2, 4).contiguous()
    s = s.view(tiles, stages * 2, 32, 4, 2).permute(0, 1, 3, 2, 4).contiguous().view(tiles, stages * 8, 64)
    rec = torch.cat((word, s), -1).view(tiles // 8, 8, 64, 576).permute(0, 2, 1, 3).contiguous()
    blocks = tiles // 8
    return rec.view(blocks // 2, 2, 16, 4, 8 * 576).permute(0, 2, 1, 3, 4).contiguous().view(blocks, 64, 8, 576)


def _scale_bytes_ok(scale: torch.Tensor) -> bool:
    """Every block scale has an exact byte the kernel decodes (no negative or NaN E4M3 scale)."""
    return not bool((scale.view(torch.uint8) > _E4M3_BYTE_MAX).any())


def _prepared_scale(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Blocks stock reads as zero keep only each code's sign bit (stock's signed zeros)."""
    b = scale.view(torch.uint8)
    zero = b < _E4M3_MIN_NORMAL_BYTE
    if bool(zero.any()):
        mask = zero.repeat_interleave(8, dim=-1)
        weight[mask] &= 0x88
        b = b.clone()
        b[zero] = _E4M3_MIN_NORMAL_BYTE
    return b


def build_bank(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    lo: int,
    replica_slot: bool = False,
) -> MoeXBank | None:
    """Repack NVFP4 experts [lo, lo + EXPERTS) into a bank (+ a replica slot); None leaves the layer on stock's path."""
    device = w13.device
    if (
        tuple(w13.shape) != (EXPERTS, 2 * HIDDEN, HIDDEN // 2)
        or tuple(w2.shape) != (EXPERTS, HIDDEN, HIDDEN // 2)
        or tuple(w13_scale.shape) != (EXPERTS, 2 * HIDDEN, HIDDEN // 16)
        or tuple(w2_scale.shape) != (EXPERTS, HIDDEN, HIDDEN // 16)
        or tuple(g1.shape) != (EXPERTS,)
        or tuple(g2.shape) != (EXPERTS,)
        or tuple(norm_weight.shape) != (HIDDEN,)
    ):
        return None
    g1, g2 = ((g.to(torch.bfloat16) * 2.0**119).float() for g in (g1, g2))
    if not bool(torch.isfinite(g1).all() & torch.isfinite(g2).all()):
        return None
    if not _jit_module(device.index)[1]:
        return None
    slots = EXPERTS + replica_slot
    b1 = torch.empty((slots, 64, 64, 8, 576), dtype=torch.uint8, device=device)
    b2 = torch.empty((slots, 32, 64, 8, 576), dtype=torch.uint8, device=device)
    g1, g2 = (torch.cat((g, g[:replica_slot])) for g in (g1, g2))
    if not (_scale_bytes_ok(w13_scale) and _scale_bytes_ok(w2_scale)):
        return None
    s13 = _prepared_scale(w13, w13_scale)
    s2 = _prepared_scale(w2, w2_scale)
    tables = _code_tables(device)
    i8 = torch.arange(HIDDEN, device=device).view(-1, 8)
    perm1 = torch.stack((i8, HIDDEN + i8), 1).reshape(-1)
    perm2 = torch.arange(HIDDEN, device=device)
    for e in range(EXPERTS):
        b1[e] = _records(w13[e], s13[e], perm1, tables)
        b2[e] = _records(w2[e], s2[e], perm2, tables)
    return MoeXBank(
        w1=b1,
        w2=b2,
        g1=g1.contiguous(),
        g2=g2.contiguous(),
        norm_weight=norm_weight.float().contiguous(),
        rank=torch.full((1,), lo, dtype=torch.int32, device=device),
        eps=float(eps),
        lo=lo,
    )


def moe_x_forward(
    bank: MoeXBank,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    fused_pre_norm: bool = False,
    out: Optional[torch.Tensor] = None,
    peer_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 [T, 4096] -> this rank's route sum, BF16 [T, 4096]; branches on shapes only (replays in a CUDA graph)."""
    if peer_table is None:
        _check_inputs(bank, hidden_states, topk_ids, topk_scores, fused_pre_norm)
    if hidden_states.device.index == torch.cuda.current_device():
        return _forward(bank, hidden_states, topk_ids, topk_scores, fused_pre_norm, out, peer_table)
    with torch.cuda.device(hidden_states.device):
        return _forward(bank, hidden_states, topk_ids, topk_scores, fused_pre_norm, out, peer_table)


_FLOATS = (torch.bfloat16, torch.float16, torch.float32)


def _check_inputs(
    bank: MoeXBank,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    fused_pre_norm: bool,
) -> None:
    tokens = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
    expected = {
        "hidden_states": (hidden_states, (tokens, HIDDEN), _FLOATS),
        "topk_ids": (topk_ids, (tokens, TOPK), (torch.int32, torch.int64)),
        "topk_scores": (topk_scores, (tokens, TOPK), _FLOATS),
    }
    for name, (t, shape, dtypes) in expected.items():
        if tuple(t.shape) != shape or t.dtype not in dtypes or t.device != bank.w1.device:
            raise ValueError(
                f"fused MoE: {name} is {tuple(t.shape)} {t.dtype} on {t.device}; expected {shape} "
                f"{' or '.join(str(d) for d in dtypes)} on {bank.w1.device}"
            )
    if fused_pre_norm and bank.pre_weight is None:
        raise ValueError("fused MoE: fused_pre_norm without the bank's pre-norm weight")


def _forward(
    bank: MoeXBank,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    fused_pre_norm: bool,
    out: Optional[torch.Tensor] = None,
    peer_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    module, _, large_t, _ = _jit_module(hidden_states.device.index)
    x = hidden_states.contiguous().to(torch.bfloat16)
    if fused_pre_norm and x.data_ptr() & 15:
        x = x.clone()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_scores.to(torch.float32).contiguous()
    device, tokens = x.device, ids.shape[0]
    if tokens > MAX_TOKENS and large_t:
        return _forward_large_t(module, bank, x, ids, weights, fused_pre_norm, peer_table).to(hidden_states.dtype)
    assert peer_table is None
    chunk = min(tokens, MAX_TOKENS)
    rows = chunk * 16 + EXPERTS * 8
    gathered = torch.empty((rows * 8192,), dtype=torch.uint8, device=device)
    inter = torch.empty_like(gathered)
    y = torch.empty((chunk * 8, HIDDEN), dtype=torch.bfloat16, device=device)
    counters = torch.empty((128,), dtype=torch.int32, device=device)
    metadata = torch.empty((8192 + chunk * 8 * 4,), dtype=torch.uint8, device=device)
    local_ids = torch.empty((chunk, 8), dtype=torch.int32, device=device)
    if out is None:
        out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device).cuda_stream
    pre_w = bank.pre_weight.data_ptr() if fused_pre_norm else 0
    for start in range(0, tokens, MAX_TOKENS):
        module.muse_spark_moe_x1_run(
            x.data_ptr() + start * HIDDEN * 2,
            ids.data_ptr() + start * 8 * 4,
            weights.data_ptr() + start * 8 * 4,
            *[t.data_ptr() for t in bank.tensors()],
            gathered.data_ptr(),
            inter.data_ptr(),
            y.data_ptr(),
            counters.data_ptr(),
            metadata.data_ptr(),
            local_ids.data_ptr(),
            out.data_ptr() + start * HIDDEN * 2,
            min(tokens - start, MAX_TOKENS),
            bank.lo,
            bank.eps,
            stream,
            pre_w,
            bank.pre_eps,
        )
    return out.to(hidden_states.dtype)


def _forward_large_t(
    module: Module,
    bank: MoeXBank,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    fused_pre_norm: bool,
    peer_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    device, tokens = x.device, ids.shape[0]
    launches = -(-tokens // MAX_LARGE_T_TOKENS)
    chunk = -(-tokens // launches)
    routes = chunk * 8
    rows = routes + bank.w1.shape[0] * 8
    gathered = torch.empty((rows * 8192,), dtype=torch.uint8, device=device)
    inter = torch.empty_like(gathered)
    counters = torch.empty((128,), dtype=torch.int32, device=device)
    metadata = torch.empty((8192,), dtype=torch.uint8, device=device)
    blocks = torch.empty(((routes + 1023) // 1024 * ROUTE_BINS,), dtype=torch.int32, device=device)
    rep = bank.rep if peer_table is not None else None
    if bank.rep is not None and torch.cuda.is_current_stream_capturing():
        replica_forwards[rep is None] += 1
    bank.ranks = None if rep is None else torch.empty((tokens * 8,), dtype=torch.uint8, device=device)
    local_ids = torch.empty((routes,), dtype=torch.int32, device=device)
    positions = torch.empty((routes,), dtype=torch.int32, device=device)
    out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device).cuda_stream
    pre_w = bank.pre_weight.data_ptr() if fused_pre_norm else 0
    for start in range(0, tokens, chunk):
        module.muse_spark_moe_x1_run_big(
            x.data_ptr() + start * HIDDEN * 2 if peer_table is None else peer_table.data_ptr(),
            ids.data_ptr() + start * 8 * 4,
            weights.data_ptr() + start * 8 * 4,
            *[t.data_ptr() for t in bank.tensors()],
            gathered.data_ptr(),
            inter.data_ptr(),
            counters.data_ptr(),
            metadata.data_ptr(),
            blocks.data_ptr(),
            local_ids.data_ptr(),
            positions.data_ptr(),
            out.data_ptr() + start * HIDDEN * 2,
            min(tokens - start, chunk),
            bank.lo,
            bank.eps,
            stream,
            pre_w,
            bank.pre_eps,
            int(chunk >= WIDE_MIN_TOKENS),
            0 if peer_table is None else x.shape[0],
            start,
            0 if rep is None else rep.data_ptr(),
            0 if rep is None else bank.ranks.data_ptr() + start * 8,
        )
    return out
