# Copyright 2026 vjeux (https://github.com/vjeux/okc-2026), adamleex (https://github.com/adamleex/okc-2026-muse-kernels)
# and the SGLang Team. Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
# the specific language governing permissions and limitations under the License.
"""Fused decode / speculative-verify attention for Muse Spark on Hopper (sm_90a).

One kernel per layer and step replaces the stock chain between the QKV and output projections
(FusedQKNorm, set_kv_buffer, the FP8 query cast, FA3 flash_attn_with_kvcache, rms_norm_gate):

    q, k = rmsnorm(q), rmsnorm(k); q, k = rope(q, k)  # RoPE on sliding-window layers
    k_cache[loc], v_cache[loc] = fp8(k), fp8(v)
    o = softmax(q k^T * scaling) v                    # paged FP8 cache, causal, window or full
    out = rmsnorm(o) * sigmoid(gate)

for q_len 1 (decode) and q_len 8 (speculative verify) with page size 1. Numerics follow FA3's FP8 path:
E4M3 queries and keys on FP8 tensor cores with FP32 accumulation, FP32 softmax with ex2.approx, P in
E4M3 scaled by 2^8 below the running row max for the q_len 8 FP8 P.V (FP16 P, exact FP16 V and FP32
accumulation for q_len 1), FP32 row sums of the unrounded P, FP32 split-KV partials. The norms, RoPE
(SGLang's own fp32 cos / sin table) and the gate run in FP32 without the stock path's intermediate bf16
roundings.

The CUDA source, muse_spark_decode_attention.cu, is a modified copy of vjeux/okc-2026 (commit
f35a41ee1c13e316dabbf772830d47b23b453393, muse_attention_decode.py), the base of team adamleex's
OKC 2026 kernel (adamleex/okc-2026-muse-kernels, commit fbaef1085c67fbfa4b5131257f08f94aa880c469).
Both are Apache-2.0; see the header of the .cu file for the list of changes.

The kernel is compiled on first use (torch load_inline, sm_90a) and checked once against a PyTorch
reference on the GPU before any CUDA graph is captured; a failed build or check leaves the stock path on.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

HEAD_DIM = 64
TILE_KEYS = 64
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512  # the flat kernel's per-call request limit
FLAT_MAX_SEGMENTS = 64  # the flat kernel lists at most this many requests per CTA (MAXSEG)
FLAT_MIN_VERIFY_REQS = 5  # verify launches with fewer (request, KV pair)s split per request
FLAT_MAX_VERIFY_REQS = 16  # and so do verify launches with this many or more (one wave of CTAs)
MAX_REQUEST_PAIRS = 4096  # requests x KV-head pairs: the counter workspace's slots
WORKSPACE_ROWS = 1 << 15  # FP32 partial rows (64 floats each); the kernel zeroes them after use
LOG2E = 1.4426950408889634
RMS_EPS = 1e-5  # the kernel's QK-norm and output-norm epsilon
# The split merge rescales partials to the fixed reference 2^0, which needs bounded logits: QK-norm keeps
# |q.k| <= 64 (x the E4M3 rounding), so scaling * 64 * 1.2 * log2(e) must stay well inside FP32's exponent.
MAX_SCALING = 0.99

_CPP_SRC = """
void run(torch::Tensor qkv, torch::Tensor cache_seqlens, torch::Tensor positions, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor cos_sin, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t window, int64_t rope,
         int64_t n_splits, int64_t flat, int64_t nc, double scale_log2);
"""


class _State:
    module = None
    status: Optional[bool] = None  # None: not prepared yet; True: ready; False: stock path
    device: Optional[torch.device] = None
    num_sms = 0
    workspace = None
    ones = None
    no_rope = None
    warned = False


_STATE = _State()


def _build():
    from torch.utils.cpp_extension import load_inline

    source = Path(__file__).with_suffix(".cu").read_text()
    return load_inline(
        name="sglang_muse_spark_decode_attention_v1",
        cpp_sources=_CPP_SRC,
        cuda_sources=source,
        functions=["run"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--expt-relaxed-constexpr",
        ],
        verbose=False,
    )


def _plan(B: int, pairs: int, L: int, window: int, max_pages: int, sms: int):
    """(n_splits, flat, workspace copies). Per-request split-KV grids or, for full layers with several
    requests, the flat grid (2 CTAs per SM over all requests' keys); the last CTA of each request
    finalizes it (no cooperative grid barriers). Verify launches (L = 8) with few requests keep
    per-request grids with a single workspace copy: their L query rows already spread the merge. So do
    verify launches with many requests, where target // reqs splits per request fill one wave and beat the
    flat grid (H200, 88K keys: 131 vs 145 us at 16 requests, 241 vs 262 us at 32)."""
    target = 2 * sms
    reqs = B * pairs
    if not window and 1 < B <= MAX_BATCH and (L != 8 or FLAT_MIN_VERIFY_REQS <= reqs < FLAT_MAX_VERIFY_REQS):
        return max(1, target // pairs), 1, 1
    keys_max = min(window + L - 1, max_pages) if window else max_pages
    tiles = max(1, -(-keys_max // TILE_KEYS))

    def splits(quota: int) -> int:
        return max(1, min(tiles, quota))

    if not window:  # few requests, full context
        if L == 8:
            return splits(target // reqs), 0, 1
        n = splits(target // reqs)
        return n, 0, max(1, min(n, 4))
    if L == 8 and 16 <= reqs < 24:
        return splits(sms // reqs), 0, 1
    return splits(target // reqs), 0, 1


def _launch(
    qkv: torch.Tensor,
    cache_seqlens: torch.Tensor,
    positions: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    q_len: int,
    window: int,
    scaling: float,
) -> Optional[torch.Tensor]:
    B = cache_seqlens.shape[0]
    pairs = num_kv_heads // 2
    n_splits, flat, nc = _plan(
        B, pairs, q_len, window, page_table.shape[1], _STATE.num_sms
    )
    if B * pairs * nc * q_len * 16 > WORKSPACE_ROWS or (flat and B > FLAT_MAX_SEGMENTS):
        return None
    ws_acc, ws_l, ws_cnt = _STATE.workspace
    out = torch.empty(
        (qkv.shape[0], num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device
    )
    _STATE.module.run(
        qkv,
        cache_seqlens,
        positions,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        k_scale,
        v_scale,
        cos_sin if cos_sin is not None else _STATE.no_rope,
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        B,
        q_len,
        num_q_heads,
        num_kv_heads,
        window,
        1 if cos_sin is not None else 0,
        n_splits,
        flat,
        nc,
        scaling * LOG2E,
    )
    return out


# ---------------------------------------------------------------------------
# One-time check on the GPU against a PyTorch reference (before any capture)
# ---------------------------------------------------------------------------


def _reference(qkv, positions, seqs, L, Hq, Hkv, window, cos_sin, k_cache, v_cache, table, loc, scaling):
    """FP32 reference with the FP8 cache (and, for q_len 8, E4M3 queries as FA3 rounds them; q_len 1 keeps
    FP16 queries). Returns (out, k rows, v rows) of the block."""
    T, D = qkv.shape[0], HEAD_DIM
    fp8 = torch.float8_e4m3fn
    x = qkv.float()
    q = x[:, : Hq * D].reshape(T, Hq, D)
    k = x[:, Hq * D : (Hq + Hkv) * D].reshape(T, Hkv, D)
    v = x[:, (Hq + Hkv) * D : (Hq + 2 * Hkv) * D].reshape(T, Hkv, D)
    gate = x[:, (Hq + 2 * Hkv) * D :].reshape(T, Hq, D)
    q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    if cos_sin is not None:
        cs = cos_sin[positions]
        cos, sin = cs[:, None, : D // 2], cs[:, None, D // 2 :]

        def rope(t):
            even, odd = t[..., 0::2], t[..., 1::2]
            return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)

        q, k = rope(q), rope(k)
    k8, v8 = k.to(fp8), v.to(fp8)
    kc, vc = k_cache.clone(), v_cache.clone()
    kc[loc], vc[loc] = k8, v8
    q8 = q.to(fp8).float() if L == 8 else q
    out = torch.empty(T, Hq, D, device=qkv.device)
    for b, seq in enumerate(seqs):
        slots = table[b, : seq + L].long()
        keys, vals = kc[slots].float(), vc[slots].float()
        for j in range(L):
            t, pos = b * L + j, seq + j
            lo = max(0, pos - window + 1) if window else 0
            qh = q8[t].reshape(Hkv, Hq // Hkv, D)
            s = torch.einsum("hgd,shd->hgs", qh, keys[lo : pos + 1]) * scaling
            out[t] = torch.einsum("hgs,shd->hgd", s.softmax(-1), vals[lo : pos + 1]).reshape(Hq, D)
    out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + RMS_EPS) * torch.sigmoid(gate)
    return out.reshape(T, Hq * D), k8.float(), v8.float()


def _check_case(device, Hq, Hkv, L, seqs, window, scaling, gen) -> Optional[str]:
    D, B = HEAD_DIM, len(seqs)
    T = B * L
    fp8 = torch.float8_e4m3fn
    width = max(seqs) + L + 37
    slots_needed = sum(s + L for s in seqs)
    n_slots = slots_needed + 1 + 100
    perm = torch.randperm(n_slots - 1, generator=gen)[:slots_needed] + 1
    # page table: a row slice of a wider buffer (as CUDA-graph metadata is); unused entries point at slot 0
    table_buf = torch.zeros(B + 1, width + 64, dtype=torch.int32)
    loc = torch.empty(T, dtype=torch.int64)
    off = 0
    for b, seq in enumerate(seqs):
        row = perm[off : off + seq + L]
        off += seq + L
        table_buf[b, : seq + L] = row.to(torch.int32)
        loc[b * L : (b + 1) * L] = row[seq:]
    table = table_buf.to(device)[:B, :width]
    loc = loc.to(device)
    # keys share a direction (attention spreads over many keys), values are random
    kdir = torch.randn(Hkv, D, generator=gen)
    k_rows = kdir + 0.8 * torch.randn(n_slots, Hkv, D, generator=gen)
    k_rows = k_rows * torch.rsqrt(k_rows.pow(2).mean(-1, keepdim=True))
    k_cache = k_rows.to(fp8).to(device)
    v_cache = torch.randn(n_slots, Hkv, D, generator=gen).to(fp8).to(device)
    qkv = torch.randn(T, (2 * Hq + 2 * Hkv) * D, generator=gen)
    qkv[:, Hq * D : (Hq + Hkv) * D] += kdir.reshape(-1).repeat(1, 1) * 1.0
    qkv = qkv.to(torch.bfloat16).to(device)
    seq_t = torch.tensor(seqs, dtype=torch.int64)
    positions = (seq_t[:, None] + torch.arange(L)[None, :]).reshape(-1).to(device)
    cache_seqlens = (seq_t + L).to(torch.int32).to(device)
    cos_sin = None
    if window:
        inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float) / D))
        t = torch.arange(max(seqs) + L + 8, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(device)
    ref, k_ref, v_ref = _reference(
        qkv, positions, seqs, L, Hq, Hkv, window, cos_sin, k_cache, v_cache, table, loc, scaling
    )
    k_before, v_before = k_cache.clone(), v_cache.clone()
    out = _launch(
        qkv,
        cache_seqlens,
        positions,
        loc,
        k_cache,
        v_cache,
        table,
        _STATE.ones,
        _STATE.ones,
        cos_sin,
        Hq,
        Hkv,
        L,
        window,
        scaling,
    )
    if out is None:
        return "no launch plan"
    torch.cuda.synchronize(device)
    out = out.float()
    if not torch.isfinite(out).all():
        return "non-finite output"
    err = ((out - ref).norm() / ref.norm()).item()
    rows = (out - ref).reshape(-1, D).norm(dim=-1) / ref.reshape(-1, D).norm(dim=-1).clamp_min(1e-3)
    row_err = rows.max().item()
    tol, row_tol = (0.02, 0.1) if L == 1 else (0.06, 0.3)
    if err > tol or row_err > row_tol:
        return f"output error {err:.4f} (worst row {row_err:.4f})"
    k_new, v_new = k_cache[loc].float(), v_cache[loc].float()
    cache_err = max(
        ((k_new - k_ref).norm() / k_ref.norm()).item(),
        ((v_new - v_ref).norm() / v_ref.norm()).item(),
    )
    if cache_err > 0.02:
        return f"cache write error {cache_err:.4f}"
    untouched = torch.ones(n_slots, dtype=torch.bool, device=device)
    untouched[loc] = False
    if not (
        torch.equal(k_cache.view(torch.uint8)[untouched], k_before.view(torch.uint8)[untouched])
        and torch.equal(v_cache.view(torch.uint8)[untouched], v_before.view(torch.uint8)[untouched])
    ):
        return "stray cache writes"
    return None


def _self_test(device, Hq: int, Hkv: int, scaling: float) -> Optional[str]:
    gen = torch.Generator().manual_seed(1234)
    w = 2048
    cases = [  # (q_len, cache lengths, window): every launch shape the plan can pick
        (8, [3001], 0),  # one request, full: per-request split-KV, 8 workspace copies
        (8, [1500, 40, 4100], 0),  # several requests, full: flat
        (8, [3000, 100], w),  # sliding, few requests: one tile per split
        (8, [50 + 97 * i for i in range(17)], w),  # sliding, 17 requests: several tiles per split
        (1, [5000], 0),
        (1, [700, 3, 2600, 1200, 64], 0),  # flat q_len 1 (producer warps, bulk page-index loads)
        (1, [2047, 9], w),
        (1, [30 + 101 * i for i in range(26)], w),
    ]
    for L, seqs, window in cases:
        msg = _check_case(device, Hq, Hkv, L, seqs, window, scaling, gen)
        if msg is not None:
            return f"q_len {L}, cache lengths {seqs[:4]}..., window {window}: {msg}"
    return None


def prepare(layer) -> bool:
    """Build and check the kernel for this process (outside graph capture); True when the fused path is on."""
    if _STATE.status is None and not torch.cuda.is_current_stream_capturing():
        device = torch.device("cuda", torch.cuda.current_device())
        _prepare(device, layer.num_heads, layer.num_kv_heads, layer.attn.scaling)
    return bool(_STATE.status)


def _prepare(device: torch.device, Hq: int, Hkv: int, scaling: float) -> bool:
    """Build and check the kernel once per process. Never runs during graph capture."""
    if _STATE.status is not None:
        return _STATE.status
    _STATE.status = False
    try:
        _STATE.module = _build()
        _STATE.device = device
        _STATE.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        _STATE.workspace = (
            torch.zeros(WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(WORKSPACE_ROWS, dtype=torch.float32, device=device),
            torch.zeros(WORKSPACE_ROWS, dtype=torch.int32, device=device),
        )
        _STATE.ones = torch.ones(1, dtype=torch.float32, device=device)
        _STATE.no_rope = torch.zeros(1, HEAD_DIM, dtype=torch.float32, device=device)
        failure = _self_test(device, Hq, Hkv, scaling)
    except Exception as e:  # a missing toolchain or a failed build keeps the stock path
        failure = f"{type(e).__name__}: {e}"
    if failure is not None:
        logger.warning(
            "Muse Spark fused decode attention disabled, using the FA3 path (%s)", failure
        )
        return False
    logger.info("Muse Spark fused decode attention enabled (sm_90a)")
    _STATE.status = True
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def layer_supported(layer) -> bool:
    """Static checks for a MuseSpark1xAttention layer (no step inputs involved)."""
    try:
        return _layer_supported(layer)
    except (AttributeError, RuntimeError):
        return False


def _layer_supported(layer) -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    attn = layer.attn
    rope = layer.rotary_emb
    return (
        layer.head_dim == HEAD_DIM
        and layer.num_kv_heads % 2 == 0
        and layer.num_heads == 8 * layer.num_kv_heads
        and layer.use_qk_norm
        and layer.use_o_norm
        and layer.use_o_gate
        and abs(layer.norm_eps - RMS_EPS) <= 1e-12
        and not attn.logit_cap
        and 0 < attn.scaling <= MAX_SCALING
        and (
            rope is None
            or (
                not rope.is_neox_style
                and rope.rotary_dim == HEAD_DIM
                and rope.cos_sin_cache.dtype == torch.float32
            )
        )
    )


def _backend_supported(backend) -> bool:
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    translator = getattr(backend, "kv_index_translator", None)
    return (
        type(backend) is FlashAttentionBackend
        and backend.fa_impl_ver == 3
        and backend.page_size == 1
        and not backend.use_mla
        and backend.topk <= 1
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and not backend.kv_cache_is_mxfp8
        and not backend.fa_skip_kv_cache
        and not getattr(backend, "is_prefill_aware_swa", False)
        and backend.local_attn_builder is None
        and getattr(backend, "_kv_shard_pool", None) is None
        and (translator is None or not translator.is_translating)
    )


def fused_decode_attention(
    layer, qkv: torch.Tensor, positions: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """The input of the output projection for a decode or uniform 8-token verify step on the FA3 backend,
    or None when the step is not one the kernel covers (the caller then runs the stock path)."""
    if _STATE.status is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        prepare(layer)
    if not _STATE.status or qkv.device != _STATE.device:
        return None
    try:
        args = _step_inputs(layer, qkv, positions, forward_batch)
    except (AttributeError, TypeError) as e:  # a backend / metadata layout this port does not know
        if not _STATE.warned:
            _STATE.warned = True
            logger.warning("Muse Spark fused decode attention skipped: %s", e)
        return None
    return None if args is None else _launch(*args)


def _step_inputs(layer, qkv: torch.Tensor, positions: torch.Tensor, forward_batch):
    """The kernel's arguments for this step, or None when the step must take the stock path."""
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_memory
    from sglang.srt.speculative.ragged_verify import resolve_ragged_verify_layout

    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    backend = get_attn_backend()
    if not _backend_supported(backend) or get_memory().enable_unified_memory:
        return None
    if is_cp_active(forward_batch) or forward_batch.dcp_kv_mask is not None:
        return None
    if mode.is_target_verify() and resolve_ragged_verify_layout(forward_batch) is not None:
        return None
    metadata = backend.forward_metadata
    if metadata is None or metadata.cache_seqlens_int32 is None or metadata.page_table is None:
        return None
    L = metadata.max_seq_len_q
    if not isinstance(L, int) or L not in SUPPORTED_Q_LENS or (mode.is_decode() and L != 1):
        return None
    cache_seqlens = metadata.cache_seqlens_int32
    B, T = cache_seqlens.shape[0], qkv.shape[0]
    if T != B * L or B > MAX_BATCH or B * (layer.num_kv_heads // 2) > MAX_REQUEST_PAIRS:
        return None
    if metadata.cu_seqlens_q is None or metadata.cu_seqlens_q.shape[0] != B + 1:
        return None

    attn = layer.attn
    window = attn.sliding_window_size + 1 if attn.sliding_window_size > -1 else 0
    page_table, cache_loc = metadata.page_table, forward_batch.out_cache_loc
    if window and backend.use_sliding_window_kv_pool:
        if mode.is_target_verify() and metadata.swa_spec_metadata is not None:
            return None
        page_table, cache_loc = metadata.swa_page_table, metadata.swa_out_cache_loc
    if page_table is None or cache_loc is None:
        return None
    pool = backend.token_to_kv_pool
    k_cache = pool.get_key_buffer(attn.layer_id)
    v_cache = pool.get_value_buffer(attn.layer_id)
    k_scale, v_scale = attn.k_scale, attn.v_scale
    if (k_scale is None) != (v_scale is None):
        return None
    if k_scale is None:
        k_scale = v_scale = _STATE.ones
    rope = layer.rotary_emb
    cos_sin = rope.cos_sin_cache if rope is not None else None
    if not (
        qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and qkv.data_ptr() % 16 == 0  # 16-byte cp.async of q / k / v / gate rows
        and qkv.shape[1] == (2 * layer.num_heads + 2 * layer.num_kv_heads) * HEAD_DIM
        and positions.dtype == torch.int64
        and positions.shape == (T,)
        and positions.is_contiguous()
        and cache_loc.dtype == torch.int64
        and cache_loc.shape == (T,)
        and cache_loc.is_contiguous()
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.is_contiguous()
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.shape[0] == B
        and page_table.stride(1) == 1
        and page_table.data_ptr() % 16 == 0  # bulk copies of page-index rows
        and k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == torch.float8_e4m3fn
        and k_cache.shape == v_cache.shape
        and k_cache.shape[1:] == (layer.num_kv_heads, HEAD_DIM)
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and k_cache.device == qkv.device
        and k_scale.dtype == torch.float32
        and v_scale.dtype == torch.float32
        and k_scale.numel() == 1
        and v_scale.numel() == 1
        and (
            cos_sin is None
            or (
                cos_sin.dtype == torch.float32
                and cos_sin.shape[-1] == HEAD_DIM
                and cos_sin.is_contiguous()
                and cos_sin.device == qkv.device
            )
        )
    ):
        return None
    if cos_sin is not None and not window:
        return None  # RoPE on a full-attention layer: not a layout this kernel was checked on
    return (
        qkv,
        cache_seqlens,
        positions,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        k_scale,
        v_scale,
        cos_sin,
        layer.num_heads,
        layer.num_kv_heads,
        L,
        window,
        attn.scaling,
    )
