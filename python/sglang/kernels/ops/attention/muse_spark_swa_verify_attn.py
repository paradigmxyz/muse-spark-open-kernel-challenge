"""MuseSpark1x target verify on SM90 (FP8 E4M3 KV cache, page size 1): FusedQKNorm -> KV store -> q cast -> FA3 ->
rms_norm_gate in one kernel, with FA3's FP8 numerics and stock's roundings; only the splits differ."""

from __future__ import annotations

import functools
import struct
from pathlib import Path

import torch
import triton
import triton.language as tl

_SRC = (Path(__file__).resolve().parents[2] / "jit" / "csrc" / "attention" / "muse_spark_swa_verify_attn.cu")
_DECL = (
    "void nvs(torch::Tensor qkv, torch::Tensor cs, torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, "
    "torch::Tensor loc, torch::Tensor pt, torch::Tensor seq, torch::Tensor pacc, torch::Tensor pml, "
    "torch::Tensor out, double qk_scale, int64_t S, int64_t ch, int64_t win, int64_t cl, int64_t skip);"
    "void vtk_verify(torch::Tensor qkv, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, "
    "torch::Tensor pt, torch::Tensor seq, torch::Tensor out, double qk_scale, int64_t skip);"
)
Q_LEN = 8
# Upstream H200 tuning: vtk for one request, nvs above, its cluster build from 32.
CLUSTER_MIN_BATCH = 32
VTK_MAX_BATCH = 1


def is_supported(*, num_q_heads: int, num_kv_heads: int, head_dim: int, eps: float) -> bool:
    return num_q_heads == 16 and num_kv_heads == 2 and head_dim == 64 and eps == 1e-5


@functools.cache
def _ext():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="muse_spark_swa_verify_attn", cpp_sources=_DECL, cuda_sources=_SRC.read_text(),
        functions=["nvs", "vtk_verify"], extra_cflags=["-O3"],
        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3"],
    )


def build() -> None:
    """Build the extension (before graph capture); raises on failure."""
    _ext()


@functools.cache
def _window_splits(device: torch.device, bs: int, window: int) -> int:
    """Sliding-layer splits per (request, KV head): the largest power of two in one wave, in [2, window / 128]."""
    per_sm = torch.cuda.get_device_properties(device).multi_processor_count // (2 * bs)
    return 1 << (min(max(per_sm, 2), max(window // 128, 1)).bit_length() - 1)


@functools.cache
def _full_splits(device: torch.device, bs: int) -> int:
    """Full-layer splits per (request, KV head): largest power of two <= 64 with 2 * bs * splits <= #SMs, or 1."""
    per_sm = torch.cuda.get_device_properties(device).multi_processor_count // (2 * bs)
    return 1 << (min(max(per_sm, 1), 64).bit_length() - 1)


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


@triton.jit
def _merge_splits(qkv_ptr, pacc_ptr, pml_ptr, out_ptr, qkv_stride, S: tl.constexpr, HB: tl.constexpr):
    # (token, HB q heads): FA3's split combine in a fixed order, BF16, then RMSNorm x sigmoid(gate).
    tok = tl.program_id(0)
    head0 = tl.program_id(1) * HB
    d = tl.arange(0, 64)
    hb = tl.arange(0, HB)
    col = (head0 + hb)[:, None] * 64 + d[None, :]
    gate = tl.load(qkv_ptr + tok * qkv_stride + 20 * 64 + col).to(tl.float32)
    tl.extra.cuda.gdc_wait()
    # Partial rows: [request, KV head, split, token * 8 + q head in group].
    row = ((tok // 8) * 2 + head0 // 8) * S * 64 + (tok % 8) * 8 + head0 % 8 + hb
    at = row[None, :] + (tl.arange(0, S) * 64)[:, None]
    m = tl.load(pml_ptr + at * 2)
    l = tl.load(pml_ptr + at * 2 + 1)
    a = tl.load(pacc_ptr + at[:, :, None] * 64 + d[None, None, :])
    m_max = tl.max(m, 0)
    w = tl.exp2(m - m_max[None, :])
    denom = tl.sum(w * l, 0)
    acc = tl.sum(w[:, :, None] * a, 0)
    o = (acc / denom[:, None]).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + 1e-5)[:, None]
    tl.store(out_ptr + tok * 1024 + col, (o * tl.sigmoid(gate)).to(tl.bfloat16))


def muse_spark_swa_verify_attention(
    qkv: torch.Tensor,  # [tokens, 2304] bf16: q | k | v | gate, 8 tokens per request
    positions: torch.Tensor,  # [tokens] int64
    cos_sin_cache: torch.Tensor | None,  # [max_pos, 64] fp32 cos | sin; None: no RoPE
    k_cache: torch.Tensor,  # [slots, 2, 64] fp8 e4m3 rows of this layer, unit scale
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,  # [tokens] int64 write slots
    page_table: torch.Tensor,  # [bs, >= max length] int32 slots (page size 1)
    cache_seqlens: torch.Tensor,  # [bs] int32, FA3's: cached tokens + 8
    *,
    window: int,  # keys per query incl. its own; 0: every key (full layer)
    softmax_scale: float,
    reserved_skip_index: int = 0,  # new rows for this slot are not stored (store_cache); -1: none
) -> torch.Tensor:
    """The o_proj input [tokens, 16 * 64] bf16; stores the new K / V rows."""
    bs = cache_seqlens.shape[0]
    out = qkv.new_empty((qkv.shape[0], 16 * 64))
    # FA3's scale_softmax_log2, as float.
    scale_log2 = _f32(_f32(softmax_scale) * 1.4426950408889634)
    # vtk tiles exactly 2048 window keys, with RoPE
    if bs <= VTK_MAX_BATCH and window == 2048 and cos_sin_cache is not None:
        _ext().vtk_verify(
            qkv, cos_sin_cache, k_cache, v_cache, cache_loc, page_table, cache_seqlens, out, scale_log2,
            reserved_skip_index,
        )
        return out
    if window > 0:
        splits = _window_splits(qkv.device, bs, window)
        cluster = splits == 2 and bs >= CLUSTER_MIN_BATCH
        chunk = triton.cdiv(triton.cdiv(window, splits), 128) * 128
    else:  # the kernel sizes each request's chunks from its length (chunk 0)
        splits = _full_splits(qkv.device, bs)
        cluster = splits == 2 and bs >= CLUSTER_MIN_BATCH
        chunk = 0
    if cos_sin_cache is None:
        cos_sin_cache = qkv.new_empty(0, dtype=torch.float32)
    rows = 0 if cluster else bs * 2 * splits * 64
    pacc = torch.empty((rows, 64), dtype=torch.float32, device=qkv.device)
    pml = torch.empty((rows, 2), dtype=torch.float32, device=qkv.device)
    _ext().nvs(
        qkv, cos_sin_cache, positions, k_cache, v_cache, cache_loc, page_table, cache_seqlens, pacc, pml, out,
        scale_log2, splits, chunk, window, int(cluster), reserved_skip_index,
    )
    if not cluster:
        _merge_splits[(qkv.shape[0], 8)](
            qkv, pacc, pml, out, qkv.stride(0), S=splits, HB=2, num_warps=max(1, min(8, splits // 4)), launch_pdl=True,
        )
    return out
