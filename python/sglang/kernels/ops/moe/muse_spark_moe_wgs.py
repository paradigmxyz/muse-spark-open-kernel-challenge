"""Muse Spark routed experts on Hopper (``moe_wgs.cuh``, math in the header): replaces Marlin + SwiGLU +
the post-expert norm weighted sum for the NVFP4 experts; batches above 2048 tokens run on ``moe_tile.cuh``.

Provenance: weight packing ported from team c0dn's kernel-round layer code (Apache-2.0), which builds the layout of
the vjeux/okc-2026 muse_moe_w4a16 kernel (commit f35a41e, Apache-2.0, https://github.com/vjeux/okc-2026) extended
with the WGS copies, KPERM3 scale order and the DQ8 bit permutation."""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING, Dict

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
MAX_TOKENS_PER_LAUNCH = 384
PREFILL_TOKENS_PER_LAUNCH = 1024
WIDE_TOKENS_PER_LAUNCH = 2048
_B4FIN_MAX_TOKENS = 32
POST_NORM_EPS = 1e-8
_WGS_SLOTS, _WGS_FIXW = 160, 8 * 512


def _scratch_words(mmax: int) -> tuple[int, int, int]:
    """(int32, fp32, bf16) words of one build's scratch; must match MuseSparkMoeWgsScratch in moe_wgs.cuh."""
    emax = mmax * TOP_K
    jmax = 32 + emax // 64 + 8
    prefill = mmax > MAX_TOKENS_PER_LAUNCH
    fixf = 2 * _WGS_SLOTS * 4 * _WGS_FIXW + 2 * _WGS_SLOTS * 4 + max(jmax, 136) * 16
    xrows = emax + 8 * jmax
    rtab = _WGS_SLOTS * emax * 5 // 4 if prefill else 0
    return 8 + 1024 + emax + rtab, emax + emax * HIDDEN + fixf, 2 * xrows * HIDDEN


@cache_once
def _jit_module(b4fin: bool, mmax: int) -> Module:
    args = make_cpp_args(b4fin, is_arch_support_pdl(), mmax)
    flags = [f"-DOKC_B4FIN={int(b4fin)}"]
    name = "muse_spark_moe_wgs"
    if mmax != MAX_TOKENS_PER_LAUNCH:
        flags.append(f"-DOKC_MMAX={mmax}")
        name += f"_m{mmax}"
    return load_jit(
        name,
        *args,
        cuda_files=["muse_spark/moe_wgs.cuh"],
        cuda_wrappers=[("run", f"MuseSparkMoeWgs<{args}>::run")],
        extra_cuda_cflags=flags,
    )


_prepared: set = set()


def prepare(device: torch.device) -> None:
    """Build the kernels and allocate the scratch at load (not inside graph capture)."""
    if device in _prepared:
        return
    _jit_module(False, MAX_TOKENS_PER_LAUNCH)
    _jit_module(True, MAX_TOKENS_PER_LAUNCH)
    _jit_module(False, PREFILL_TOKENS_PER_LAUNCH)
    _jit_module(False, WIDE_TOKENS_PER_LAUNCH)
    _get_scratch(device, MAX_TOKENS_PER_LAUNCH)
    _get_scratch(device, PREFILL_TOKENS_PER_LAUNCH)
    _get_scratch(device, WIDE_TOKENS_PER_LAUNCH)
    _prepare_tile(device)
    _prepared.add(device)


_scratch: Dict[torch.device, tuple] = {}

TILE_TOKENS_PER_CALL = 16384
TILE_TOKENS_PER_PART = 4096
TILE_PAD_ROWS = 95
_tile_ready: Dict[torch.device, tuple] = {}


@cache_once
def _tile_jit_module(bf16: bool = False) -> Module:
    mmax, part = TILE_TOKENS_PER_CALL, TILE_TOKENS_PER_PART
    args = make_cpp_args(is_arch_support_pdl(), mmax, part, *([True] if bf16 else []))
    return load_jit(
        f"muse_spark_moe_tile_m{mmax}_p{part}" + ("_bf16" if bf16 else ""),
        *args,
        cuda_files=["muse_spark/moe_tile.cuh"],
        cuda_wrappers=[("run", f"MuseSparkMoeTile<{args}>::run"), ("rs_reduce", f"MuseSparkMoeTile<{args}>::rs_reduce"),
                       ("sp_push", f"MuseSparkMoeTile<{args}>::sp_push")],
        extra_cuda_cflags=[f"-DOKC_TILE_MMAX={mmax}", f"-DOKC_TILE_PART={part}"] + (["-DOKC_TILE_BF16=1"] if bf16 else []),
    )


def _tile_scratch_words() -> tuple[int, int]:
    """(int32, bf16) words; must match okc_tile::INT_WORDS / BF16_WORDS in moe_tile.cuh."""
    mmax, part = TILE_TOKENS_PER_CALL, TILE_TOKENS_PER_PART
    max_rows = part * TOP_K + LOCAL_EXPERTS * TILE_PAD_ROWS
    max_tiles = max_rows // 64
    a_done = 200 + 4 * max_tiles
    area = (a_done + max_tiles + 7) // 8 * 8
    i_rows = 8 + 4 * area
    i_rt = (i_rows + mmax * TOP_K + 1) // 2 * 2
    route_blocks = 4 * -(-part // 256)
    return i_rt + 1 + route_blocks * LOCAL_EXPERTS, 3 * max_rows * HIDDEN


def _prepare_tile(device: torch.device) -> None:
    try:
        _tile_jit_module()
        ints, bf16s = _tile_scratch_words()
        _tile_ready[device] = (
            torch.zeros(ints, dtype=torch.int32, device=device),
            torch.zeros(bf16s, dtype=torch.bfloat16, device=device),
        )
    except Exception as exc:
        _tile_ready.pop(device, None)
        first = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
        logger.warning("WGS MoE: tile engine unavailable (%s); using 1024-token WGS launches", first)


def _tile_forward(x, topk_ids, topk_weights, w13, w2, gs13, gs2, norm_weight, expert_start,
                  prenorm=None, scatter=None, out=None, bf16=False) -> torch.Tensor:
    """prenorm = (bf16 weight, eps): the gather applies the pre-expert norm. scatter = (peers, rank, shard,
        sparse): the combine writes the peers' mailboxes, not out. bf16: the build for BF16 experts."""
    num_tokens = x.shape[0]
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
    ints, bf16s = _tile_ready[x.device]
    mod = _tile_jit_module(bf16)
    pre_w, pre_eps = prenorm if prenorm is not None else (norm_weight, 0.0)
    peers, rank, shard, sparse = (scatter[0].data_ptr(), *scatter[1:]) if scatter is not None else (0, 0, 0, 0)
    assert scatter is None or num_tokens <= TILE_TOKENS_PER_CALL
    chunks = -(-num_tokens // TILE_TOKENS_PER_CALL)
    step = -(-num_tokens // chunks)
    for m0 in range(0, num_tokens, step):
        m1 = min(num_tokens, m0 + step)
        mod.run(x[m0:m1], topk_ids[m0:m1], topk_weights[m0:m1], out[m0:m1], w13, w2, gs13, gs2, norm_weight,
                ints, bf16s, pre_w, int(prenorm is not None), float(pre_eps), expert_start, _num_ctas(x.device.index),
                peers, rank, shard, int(sparse))
    return out


def moe_tile_rs_reduce(mailbox: torch.Tensor, valid: int, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    """mailbox [world, shard, 4096]: fp32 sum of the slots in rank order, rounded once; rows >= valid are 0.
        ids (shard routing): unwritten slots count as +0."""
    out = torch.empty(mailbox.shape[1:], dtype=torch.bfloat16, device=mailbox.device)
    _tile_jit_module().rs_reduce(mailbox, out, valid, 0 if ids is None else ids.data_ptr())
    return out


def moe_tile_sp_push(x: torch.Tensor, ids: torch.Tensor, peers: torch.Tensor, rank: int, valid: int) -> None:
    """x [shard, 4096] rows to the x buffers of the ranks hosting one of their experts; they read after the caller's
        symmetric-memory barrier (as for a scattering tile call)."""
    _tile_jit_module().sp_push(x, ids.data_ptr(), peers.data_ptr(), rank, valid)


def moe_tile_takes(x: torch.Tensor) -> bool:
    """Whether this batch runs on the tile engine."""
    return x.shape[0] > WIDE_TOKENS_PER_LAUNCH and x.device in _tile_ready


_tile_bf16: Dict[torch.device, torch.Tensor] = {}


def prepare_tile_bf16(device: torch.device) -> bool:
    """Build it at load, after prepare(); False keeps the caller's own path."""
    if device in _tile_ready and device not in _tile_bf16:
        try:
            _tile_jit_module(True)
            _tile_bf16[device] = torch.ones(LOCAL_EXPERTS, device=device)
        except Exception as exc:
            logger.warning("BF16 MoE: tile engine unavailable (%s)", str(exc)[:200])
    return device in _tile_bf16


def moe_tile_bf16_forward(x, topk_ids, topk_weights, w13, w2, norm_weight, expert_start, prenorm=None, scatter=None):
    """moe_wgs_forward's sum for BF16 experts as loaded: w13 [32, 8192, 4096] (gate rows, then up), w2 [32, 4096, 4096]."""
    one = _tile_bf16[x.device]
    return _tile_forward(x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.float().contiguous(),
                         w13, w2, one, one, norm_weight, expert_start, prenorm, scatter, None, True)


def _get_scratch(device: torch.device, mmax: int) -> tuple:
    """One zeroed scratch set per device and build, shared by all MoE layers (one stream)."""
    key = (device, mmax)
    s = _scratch.get(key)
    if s is None:
        ints, floats, bf16s = _scratch_words(mmax)
        s = (
            torch.zeros(ints, dtype=torch.int32, device=device),
            torch.zeros(floats, dtype=torch.float32, device=device),
            torch.zeros(bf16s, dtype=torch.bfloat16, device=device),
        )
        _scratch[key] = s
    return s


@cache_once
def _num_ctas(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count



_REG_HJ = ((0, 0), (1, 0), (0, 1), (1, 1))
_DQ8_PERM = (4, 0, 28, 29, 30, 2, 6, 7, 8, 3, 17, 5, 9, 10, 11, 15, 20, 16, 12, 13, 14, 18, 22, 23, 24, 19, 1, 21, 25,
             26, 27, 31)


def _stored_bit_positions() -> dict:
    """(register, up, code bit) -> bit of the stored 32-bit word."""
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bit = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bit.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[reg]
                pos[(reg, up, b)] = _DQ8_PERM[(o + d) % 32]
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_bit_positions()


def _kperm() -> torch.Tensor:
    """Stage position p -> stage column k (KPERM3)."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes: torch.Tensor, kperm: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    rows, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(rows, k // 256, 256)
    nib = nib.index_select(2, kperm).reshape(rows, k // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _gate_up_rows(device: torch.device, kperm: torch.Tensor) -> torch.Tensor:
    """Gate/up row order: 16-row blocks of 8 gate then 8 up rows, KPERM3-permuted."""
    rb = torch.arange(INTERMEDIATE // 8, device=device)
    g = torch.arange(8, device=device)
    rows = torch.stack((8 * rb[:, None] + g, INTERMEDIATE + 8 * rb[:, None] + g), 1).reshape(-1, 2, 8)
    gate, up = rows[:, 0, :].reshape(-1), rows[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=device)
    col = (p >> 8) * 256 + kperm[p & 255]
    return torch.stack((gate.index_select(0, col).view(-1, 8), up.index_select(0, col).view(-1, 8)), 1).reshape(-1)


def _pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """codes uint8 [R0, K/2] -> int32 words [rb][w][c][g][t][s] holding k = 64c + 16s + 8q + 2t + e of rows g / g+8."""
    c = codes.index_select(0, rows)
    r = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(r, -1)
    n = nib.view(r // 16, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_matrix(codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor, kperm: torch.Tensor) -> torch.Tensor:
    """One expert's matrix -> [256-row unit][16 stages][4 warpgroups][8 KB codes + 1 KB scales] (uint8)."""
    words = _pack_codes(_kperm_codes(codes, kperm), rows)
    nrows = rows.numel()
    nb, nub = nrows // 16, nrows // 256
    w = words.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    code_bytes = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([code_bytes, s], dim=3).contiguous().view(-1)


def wgs_scales_supported(*scales: torch.Tensor) -> bool:
    """Exact only for e4m3 scale bytes 0x08..0x7E (all released scales); else stay on stock."""
    for sf in scales:
        b = sf.view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


@torch.no_grad()
def pack_wgs_weights(
    w13: torch.Tensor, w13_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint NVFP4 experts -> the kernel's layout: w13 uint8 [E, 2I, H/2] (gate rows, then up), w2 uint8
    [E, H, I/2], their e4m3 block scales [.., K/16]. Returns two flat uint8 tensors."""
    num_experts = w13.shape[0]
    assert num_experts == LOCAL_EXPERTS
    assert w13.shape == (num_experts, 2 * INTERMEDIATE, HIDDEN // 2), w13.shape
    assert w2.shape == (num_experts, HIDDEN, INTERMEDIATE // 2), w2.shape
    device = w13.device
    kperm = _kperm().to(device)
    rows13 = _gate_up_rows(device, kperm)
    rows2 = torch.arange(HIDDEN, device=device)
    per13 = 2 * INTERMEDIATE * HIDDEN * 9 // 16
    per2 = HIDDEN * INTERMEDIATE * 9 // 16
    out13 = torch.empty(num_experts * per13, dtype=torch.uint8, device=device)
    out2 = torch.empty(num_experts * per2, dtype=torch.uint8, device=device)
    for e in range(num_experts):
        out13[e * per13 : (e + 1) * per13] = _pack_matrix(w13[e].view(torch.uint8), w13_scale[e], rows13, kperm)
        out2[e * per2 : (e + 1) * per2] = _pack_matrix(w2[e].view(torch.uint8), w2_scale[e], rows2, kperm)
    return out13, out2


def moe_wgs_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    expert_start: int,
    prenorm: Optional[tuple] = None,
    scatter: Optional[tuple] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum over this rank's routes of w * postnorm(W2 @ (silu(gate) * up)): x bf16 [M, 4096] pre-expert-normed (or
    normed by the tile gather with prenorm), topk_ids int32 [M, 8] global, topk_weights fp32 [M, 8], norm_weight = raw
    g; experts outside [expert_start, +32) contribute nothing. Graph-capturable."""
    num_tokens = x.shape[0]
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
    assert out.shape == (num_tokens, HIDDEN) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if num_tokens == 0:
        return out
    x = x.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    if x.device not in _prepared:
        raise RuntimeError("moe_wgs.prepare() did not run")
    num_ctas = _num_ctas(x.device.index)
    if moe_tile_takes(x):
        return _tile_forward(x, topk_ids, topk_weights, w13, w2, w13_global_scale, w2_global_scale, norm_weight,
                             expert_start, prenorm, scatter, out)
    assert prenorm is None and scatter is None
    return _wgs_forward(x, topk_ids, topk_weights, w13, w2, w13_global_scale, w2_global_scale, norm_weight,
                        expert_start, num_ctas, out)


def _wgs_forward(x, topk_ids, topk_weights, w13, w2, w13_global_scale, w2_global_scale, norm_weight, expert_start,
                 num_ctas, out) -> torch.Tensor:
    num_tokens = x.shape[0]
    mmax = next((m for m in (MAX_TOKENS_PER_LAUNCH, PREFILL_TOKENS_PER_LAUNCH, WIDE_TOKENS_PER_LAUNCH)
                 if num_tokens <= m), PREFILL_TOKENS_PER_LAUNCH)
    scratch = _get_scratch(x.device, mmax)
    chunks = -(-num_tokens // mmax)
    step = -(-num_tokens // chunks)
    for m0 in range(0, num_tokens, step):
        m1 = min(num_tokens, m0 + step)
        ids = topk_ids[m0:m1]
        if m0 and ids.data_ptr() % 16:
            ids = ids.clone()
        _jit_module(m1 - m0 <= _B4FIN_MAX_TOKENS, mmax).run(
            x[m0:m1],
            ids,
            topk_weights[m0:m1],
            out[m0:m1],
            w13,
            w2,
            w13_global_scale,
            w2_global_scale,
            norm_weight,
            *scratch,
            expert_start,
            num_ctas,
        )
    return out
