from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
MAX_TOKENS_PER_LAUNCH = 384
# Measured on H200 (modal/logs/moe_threshold1.log): above 384 the small kernel needs two launches.
LARGE_M_KERNEL_THRESHOLD = MAX_TOKENS_PER_LAUNCH + 1
_LARGE_TILE_ROWS = 128
_LARGE_META_WORDS = 72
POST_NORM_EPS = 1e-8

_EMAX = MAX_TOKENS_PER_LAUNCH * TOP_K
_JMAX = 32 + _EMAX // 64 + 8
_WGS_SLOTS, _WGS_FIXW = 160, 8 * 512
_WGS_FIXF = 2 * _WGS_SLOTS * 4 * _WGS_FIXW + 2 * _WGS_SLOTS * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * _JMAX
_CTR_WORDS = 8 + 2 * 512
_F32_WORDS = _EMAX * HIDDEN + _WGS_FIXF
_BF16_WORDS = 2 * _WGS_XROWS * HIDDEN
W13_BYTES_PER_EXPERT = 32 * 16 * 4 * 9216
W2_BYTES_PER_EXPERT = 16 * 16 * 4 * 9216

_REG_HJ = ((0, 0), (1, 0), (0, 1), (1, 1))


@cache_once
def _large_jit_module() -> Module:
    return load_jit(
        "muse_spark_nvfp4_moe_large",
        cuda_files=["moe/muse_spark_nvfp4/muse_nvfp4_moe_large.cuh"],
        cuda_wrappers=[("run_large", "muse_nvfp4_moe_large_run")],
    )


@cache_once
def _jit_module() -> Module:
    if torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("the Muse NVFP4 MoE kernel is written for SM90 (wgmma, TMA bulk copies)")
    return load_jit(
        "muse_spark_nvfp4_moe",
        cuda_files=["moe/muse_spark_nvfp4/muse_nvfp4_moe.cuh"],
        cuda_wrappers=[("run", "muse_nvfp4_moe_run")],
    )


@cache_once
def _stored_bit(device: torch.device) -> torch.Tensor:
    pos = torch.zeros(4, 2, 4, dtype=torch.int64)
    for reg in range(4):
        for up in range(2):
            for bit, out_bit in enumerate((6, 7, 8, 15)):
                shift = (0, 28, 22, 18 if bit == 2 else 26)[reg]
                pos[reg, up, bit] = (out_bit + 16 * up + shift) % 32
    assert sorted(pos.flatten().tolist()) == list(range(32))
    return pos.to(device)


@cache_once
def _kperm_src(device: torch.device) -> torch.Tensor:
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k.to(device)


def _kperm_codes(codes: torch.Tensor) -> torch.Tensor:
    rows, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(rows, k // 256, 256)
    nib = nib.index_select(2, _kperm_src(codes.device)).reshape(rows, k // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _pack_codes_nat(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    nb = c.shape[0] // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    pos = _stored_bit(codes.device)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, q, up]
            for bit in range(4):
                word |= ((code >> bit) & 1) << pos[reg, up, bit]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wgs_copy(codes: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    n_rows = rows.numel()
    nb, nub = n_rows // 16, n_rows // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _gate_up_rows(device: torch.device) -> torch.Tensor:
    rb = torch.arange(INTERMEDIATE // 8, device=device)
    g = torch.arange(8, device=device)
    gate = (8 * rb[:, None] + g[None, :]).reshape(-1)
    p = torch.arange(gate.numel(), device=device)
    colmap = (p >> 8) * 256 + _kperm_src(device)[p & 255]
    gate = gate.index_select(0, colmap)
    return torch.stack((gate.view(-1, 8), INTERMEDIATE + gate.view(-1, 8)), 1).reshape(-1)


def scales_decode_exactly(*block_scales: torch.Tensor) -> bool:
    for sf in block_scales:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def normalize_zero_blocks(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    b = sf.contiguous().view(torch.uint8)
    zero_codes = (codes.view(*codes.shape[:-1], -1, 8) == 0).all(-1)
    fixable = (b == 0) & zero_codes.view_as(b)
    return torch.where(fixable, torch.full_like(b, 0x08), b).view(sf.dtype)


def packed_expert_bytes(num_experts: int) -> Tuple[int, int]:
    return num_experts * W13_BYTES_PER_EXPERT, num_experts * W2_BYTES_PER_EXPERT


def pack_experts(
    gate_up: torch.Tensor,
    gate_up_sf: torch.Tensor,
    down: torch.Tensor,
    down_sf: torch.Tensor,
    *,
    w13_out: Optional[torch.Tensor] = None,
    w2_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_experts, two_i, half_h = gate_up.shape
    if (two_i, half_h) != (2 * INTERMEDIATE, HIDDEN // 2) or tuple(down.shape[1:]) != (HIDDEN, INTERMEDIATE // 2):
        raise ValueError(f"unsupported expert shape gate_up {tuple(gate_up.shape)} down {tuple(down.shape)}")
    device = gate_up.device
    rows_a = _gate_up_rows(device)
    rows_b = torch.arange(HIDDEN, device=device)
    w13_bytes, w2_bytes = packed_expert_bytes(num_experts)
    w13 = torch.empty(w13_bytes, dtype=torch.uint8, device=device) if w13_out is None else w13_out
    w2 = torch.empty(w2_bytes, dtype=torch.uint8, device=device) if w2_out is None else w2_out
    if w13.numel() != w13_bytes or w2.numel() != w2_bytes or w13.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise ValueError("w13_out / w2_out must be flat uint8 of packed_expert_bytes(num_experts)")
    for e in range(num_experts):
        sf13 = normalize_zero_blocks(gate_up[e], gate_up_sf[e])
        sf2 = normalize_zero_blocks(down[e], down_sf[e])
        if not scales_decode_exactly(sf13, sf2):
            raise ValueError(
                f"expert {e} has a block scale outside the positive normal e4m3 range; "
                "the Muse NVFP4 MoE kernel cannot decode it exactly"
            )
        w13[e * W13_BYTES_PER_EXPERT : (e + 1) * W13_BYTES_PER_EXPERT] = _wgs_copy(gate_up[e], sf13, rows_a)
        w2[e * W2_BYTES_PER_EXPERT : (e + 1) * W2_BYTES_PER_EXPERT] = _wgs_copy(down[e], sf2, rows_b)
    return w13, w2


class MoeWorkspace:

    def __init__(self, device: torch.device):
        self.ctr = torch.zeros(_CTR_WORDS, dtype=torch.int32, device=device)
        self.f32 = torch.zeros(_F32_WORDS, dtype=torch.float32, device=device)
        self.bf16 = torch.zeros(_BF16_WORDS, dtype=torch.bfloat16, device=device)


_workspaces: Dict[torch.device, MoeWorkspace] = {}


def get_workspace(device: torch.device) -> MoeWorkspace:
    ws = _workspaces.get(device)
    if ws is None:
        ws = MoeWorkspace(device)
        _workspaces[device] = ws
    return ws


_no_peer_tables: dict = {}


def _no_ready(device: torch.device) -> torch.Tensor:
    key = ("ready", device)
    t = _no_peer_tables.get(key)
    if t is None:
        t = _no_peer_tables[key] = torch.empty((0,), dtype=torch.int32, device=device)
    return t


def _no_peers(device: torch.device) -> torch.Tensor:
    t = _no_peer_tables.get(device)
    if t is None:
        t = _no_peer_tables[device] = torch.empty((0,), dtype=torch.int64, device=device)
    return t


def _large_m_experts(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    local_expert_start: int,
) -> torch.Tensor:
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    device = hidden_states.device
    num_tokens = hidden_states.shape[0]
    routes = num_tokens * TOP_K
    rows = -(-(routes + LOCAL_EXPERTS * (_LARGE_TILE_ROWS - 1)) // _LARGE_TILE_ROWS) * _LARGE_TILE_ROWS
    tiles = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    inter = torch.empty((rows, INTERMEDIATE), dtype=torch.bfloat16, device=device)
    expert_outputs = tiles.view(-1)[: routes * HIDDEN].view(routes, HIDDEN)
    row_route = torch.empty((rows,), dtype=torch.int32, device=device)
    slot_local = torch.empty((routes,), dtype=torch.int32, device=device)
    meta = torch.empty((_LARGE_META_WORDS,), dtype=torch.int32, device=device)
    from sglang.srt.layers.muse_spark import muse_spark_sp_remote

    remote = muse_spark_sp_remote.lookup(hidden_states)
    peers, shard_rows = remote if remote is not None else (_no_peers(device), 0)
    overlap_sms = muse_spark_sp_remote.overlap_sms(num_tokens) if remote is not None else 0
    tile_ready = (
        torch.empty((rows // _LARGE_TILE_ROWS,), dtype=torch.int32, device=device)
        if overlap_sms > 0
        else _no_ready(device)
    )
    _large_jit_module().run_large(
        w13, w2, gs13, gs2, hidden_states, topk_ids, row_route, slot_local, meta, tiles, inter, expert_outputs,
        local_expert_start, peers, shard_rows, tile_ready, overlap_sms,
        int(envs.SGLANG_MUSE_SPARK_MOE_SNAKE.get()),
    )
    return fused_post_expert_norm_weighted_sum(
        expert_outputs.view(num_tokens, TOP_K, HIDDEN), topk_weights, norm_weight=norm_weight, eps=POST_NORM_EPS,
        weight_first=True, slot_expert_ids=slot_local.view(num_tokens, TOP_K),
    )


def muse_nvfp4_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    local_expert_start: int,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
    large_m_kernel: Optional[bool] = None,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    if large_m_kernel is None:
        large_m_kernel = num_tokens >= LARGE_M_KERNEL_THRESHOLD
    if large_m_kernel and num_tokens > 0:
        result = _large_m_experts(
            hidden_states, topk_ids, topk_weights, w13, w2, gs13, gs2, norm_weight, local_expert_start,
        )
        if out is None:
            return result
        out.copy_(result)
        return out
    from sglang.srt.layers.muse_spark import muse_spark_sp_remote

    if muse_spark_sp_remote.is_placeholder(hidden_states):
        raise RuntimeError("SP remote-gather placeholder reached the small-M MoE kernel; it has no data")
    if out is None:
        out = torch.empty_like(hidden_states)
    if num_tokens == 0:
        return out
    ws = get_workspace(hidden_states.device)
    module = _jit_module()
    num_chunks = -(-num_tokens // MAX_TOKENS_PER_LAUNCH)
    for c in range(num_chunks):
        m0, m1 = num_tokens * c // num_chunks, num_tokens * (c + 1) // num_chunks
        module.run(
            w13, w2, gs13, gs2, norm_weight,
            hidden_states[m0:m1], topk_ids[m0:m1], topk_weights[m0:m1], out[m0:m1],
            ws.ctr, ws.f32, ws.bf16, local_expert_start, use_pdl,
        )
    return out


__all__ = [
    "HIDDEN",
    "INTERMEDIATE",
    "LARGE_M_KERNEL_THRESHOLD",
    "LOCAL_EXPERTS",
    "MAX_TOKENS_PER_LAUNCH",
    "TOP_K",
    "W13_BYTES_PER_EXPERT",
    "W2_BYTES_PER_EXPERT",
    "muse_nvfp4_moe",
    "normalize_zero_blocks",
    "pack_experts",
    "packed_expert_bytes",
    "scales_decode_exactly",
]
