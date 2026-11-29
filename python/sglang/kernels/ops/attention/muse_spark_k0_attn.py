"""Muse Spark verify attention for 8-token DFlash blocks (1-4 requests) as one kernel, ``muse_spark/k0_attn.cuh``.

One launch replaces the verify path's FusedQKNorm (q / k RMS norm, RoPE, FP8 K / V store), FA3 and FusedRMSNormGate:
split-KV attention over the paged FP8 cache plus the block's own new keys, then rmsnorm(o) * sigmoid(gate). The
numerics are FA3's FP8 path or finer: e4m3 Q / K / V / P, FP32 scores, P = 2^(s * scale - (max * scale - 8)) by
ex2.approx.f32, FP32 row sums of the unrounded P, FP32 split merge, one BF16 rounding of the output.

Sliding layers and one-request full layers run one CTA per (request, split). Multi-request full layers use FA3. Splits merge into a persistent FP32 workspace that every launch leaves zeroed;
with ``coop`` the grid is wholly resident and every CTA finalizes a slice of the rows after a grid-wide count.
Adapted from the OKC kernel-track decode attention (vjeux/okc-2026, Apache-2.0).
"""

from __future__ import annotations

import os
import struct

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

Q_LEN = 8
HEAD_DIM = 64
MAX_BATCH = 4
WS_ROWS = 1 << 15  # workspace rows of 64 floats; the kernel's counters use int slots up to 30022
_LOG2E = 1.4426950408889634  # M_LOG2E


def _scale_log2(scale: float) -> float:
    """FA3's float(float(softmax_scale) * M_LOG2E) (sgl-attn mainloop_fwd_sm90_tma_gmma_ws.hpp:632), bit for bit"""
    return struct.unpack("f", struct.pack("f", scale))[0] * _LOG2E


def _knob(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) != "0"


ENABLED = _knob("SGLANG_MUSE_K0_ATTN")
_COOP = _knob("SGLANG_MUSE_K0_ATTN_COOP")
_COOP_LAUNCH = _knob("SGLANG_MUSE_K0_ATTN_COOPLAUNCH")
_OLD_OFFSET = os.environ.get("SGLANG_MUSE_K0_ATTN_OLD_OFFSET", "0") == "1"  # gate only: k0's original P offset
_QDUMP = os.environ.get("SGLANG_MUSE_K0_ATTN_QDUMP", "0") == "1"  # gate only: e4m3 q rows at workspace.acc[2^20:]


@cache_once
def _module(tree: bool = False):
    return load_jit(
        "muse_spark_k0_attn",
        f"o{int(_OLD_OFFSET)}q{int(_QDUMP)}" + ("tree" if tree else ""),
        cuda_files=["muse_spark/k0_attn.cuh"],
        cuda_wrappers=[("run", "sglang::MuseSparkK0Attn::run")],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", f"-DK0_OLD_OFFSET={int(_OLD_OFFSET)}",
                           f"-DK0_QDUMP={int(_QDUMP)}", f"-DK0_TREE_VERIFY={int(tree)}"],
    )


@cache_once
def _num_sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def supported(*, num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int, kv_dtype: torch.dtype,
              device: torch.device) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_q_heads == 8 * num_kv_heads
        and num_kv_heads % 2 == 0
        and page_size > 0
        and page_size & (page_size - 1) == 0
        and kv_dtype == torch.float8_e4m3fn
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def layer_enabled(batch: int, sliding: bool) -> bool:
    return 1 <= batch <= MAX_BATCH and (sliding or batch == 1)


class Workspace:
    """FP32 split sums, row sums and counters (zero between launches: each launch leaves them so), unit scales."""

    __slots__ = ("acc", "l", "cnt", "ones")

    def __init__(self, device: torch.device):
        self.acc = torch.zeros(WS_ROWS * HEAD_DIM, dtype=torch.float32, device=device)
        self.l = torch.zeros(WS_ROWS, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(WS_ROWS, dtype=torch.int32, device=device)
        self.ones = torch.ones(2, dtype=torch.float32, device=device)


_WS: dict = {}


def get_workspace(device: torch.device) -> Workspace | None:
    """The workspace of (device, current stream), created on first use; None when that would happen inside a graph
    capture (its zeroing would only run at replay): the caller then takes the stock path."""
    index = _index(device)
    key = (index, torch.cuda.current_stream(index).cuda_stream)
    ws = _WS.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = _WS[key] = Workspace(torch.device("cuda", index))
    return ws


def plan(batch: int, pairs: int, window: int, max_pages: int, page_size: int, device: torch.device) -> dict:
    """Launch plan from shapes only (CUDA-graph safe): splits per (request, KV pair), workspace copies, cooperative finalize. The kernel track's q_len 8 plan, tuned on H200."""
    sms = _num_sms(_index(device))
    target = 2 * sms
    if not window and batch > 1:
        raise ValueError("multi-request full attention uses FA3")
    keys = min(window + Q_LEN - 1, max_pages * page_size) if window else max_pages * page_size
    tiles = max(1, -(-keys // 64))
    reqs = batch * pairs
    if not window:
        n = max(1, min(tiles, (target * 21 // 22) // reqs))
        return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)), coop=int(_COOP and n >= 64 and n * reqs <= target))
    n = max(1, min(tiles, (target if reqs < 16 or reqs >= 24 else sms) // reqs))
    return dict(n_splits=n, flat=0, nc=1, coop=int(_COOP))


def verify_attention(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    page_size: int,
    window: int,
    scale: float,
    eps: float,
    workspace: Workspace,
    out: torch.Tensor | None = None,
    tree=None,
) -> torch.Tensor:
    """rmsnorm(attention(q, K, V)) * sigmoid(gate) for B requests of 8 tokens, [B * 8, Hq * 64] BF16; writes the
    block's FP8 K / V rows at cache_loc (except slot 0). qkv: [B * 8, (2 Hq + 2 Hkv) * 64] BF16 rows q | k | v | gate;
    cache_seqlens: int32 [B] = prefix + 8; page_table: int32 [B, pages] page ids of k_cache / v_cache's rows;
    cos_sin_cache: fp32 [positions, 64] (cos | sin) on RoPE layers, else None; window: sliding window (0: full)."""
    hq, hkv = num_q_heads, num_kv_heads
    batch = cache_seqlens.shape[0]
    tokens = batch * Q_LEN
    row = hkv * HEAD_DIM
    rope = cos_sin_cache is not None
    if not (
        qkv.dtype == torch.bfloat16
        and qkv.dim() == 2
        and qkv.shape == (tokens, (2 * hq + 2 * hkv) * HEAD_DIM)
        and qkv.stride(1) == 1
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.is_contiguous()
        and cache_loc.dtype == torch.int64
        and cache_loc.numel() == tokens
        and cache_loc.is_contiguous()
        and k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and k_cache.shape == v_cache.shape
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.numel() % row == 0
        and k_cache.numel() // row < (1 << 31)
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.shape[0] == batch
        and page_table.stride() == (page_table.shape[1], 1)
        and (not rope or (cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
                          and cos_sin_cache.shape[-1] == HEAD_DIM))
        and 1 <= batch <= 32
    ):
        raise RuntimeError("k0 verify attention: unsupported inputs")
    if out is None:
        out = torch.empty((tokens, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    cfg = plan(batch, hkv // 2, window, page_table.shape[1], page_size, qkv.device)
    ws = workspace
    tree_args = (tree.depths, tree.paths) if tree is not None else ()
    _module(tree is not None).run(
        qkv, cache_seqlens, cache_loc, k_cache.view(torch.uint8), v_cache.view(torch.uint8), page_table,
        cos_sin_cache if rope else ws.ones, out, ws.acc, ws.l, ws.cnt, ws.ones, *tree_args,
        batch, qkv.stride(0), hq, hkv, page_size, page_table.shape[1], k_cache.numel() // row, window, int(rope),
        cfg["n_splits"], cfg["flat"], cfg["nc"], cfg["coop"], int(_COOP_LAUNCH), _scale_log2(scale), eps,
    )
    return out
