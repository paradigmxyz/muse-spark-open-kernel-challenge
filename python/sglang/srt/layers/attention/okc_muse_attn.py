"""Muse Spark target-verify attention on the OKC kernel (muse_attention_decode, q_len 8).

Replaces everything ``MuseSpark1xAttention.forward`` does between the QKV and the output
projections for a DFlash TARGET_VERIFY batch (8 draft tokens per request, causal inside the block):
QK RMSNorm (+ interleaved RoPE on sliding layers), the FP8 E4M3 K/V store at the step's cache rows,
paged attention over the FP8 cache (window 2048 on sliding layers, everything on full ones) and the
weightless o-norm x sigmoid(gate). One kernel launch per layer; inputs are the backend's own step
metadata (cache_seqlens, page table, out_cache_loc), so the launch is CUDA-graph capturable.

Anything else (prefill/extend, decode, the DFlash draft model, topk > 1, ragged verify, SWA spec
metadata, CP, scaled KV, other head layouts, page size != 1, B > 64) returns None and the caller
keeps the stock FA3 path. SGLANG_OKC_MUSE_ATTN=0 disables.

Queries: the kernel rounds the RMS-normalized (and rotated) FP32 query straight to E4M3; stock
rounds it to BF16 in FusedQKNorm first and then to E4M3 (same precision class, rare one-ulp ties).

Workspace: one FP32 accumulator / counter workspace per device shared by all layers (layers run in
stream order); it is zero at rest: the last CTA of each call restores what it used.
"""

from __future__ import annotations

import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_CU = os.path.join(_HERE, "okc_muse_attn.cu")
CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma, torch::Tensor reg);
"""
L_Q = 8
HEAD_DIM = 64
MAX_B = 64
WS_ROWS = 1 << 15  # >= B * pairs * nc * 8 * 16 for every plan below, and the counters' 30023 ints
LOG2E = 1.4426950408889634
COOP_BIT, PDL_BIT = 1, 16
# (batch, sliding, kv pairs) -> plan overrides measured on H200 (kernel track)
TUNED = {(32, True, 1): dict(n_splits=4, nc=1, coop=1)}

_EXT = None
_LOCK = threading.Lock()
_PREBUILD = {"thread": None, "error": None}
_STATE = {}
_FAILED = set()


def enabled() -> bool:
    # Off unless asked for: in-model (TP8) the verify graph faults with an illegal memory access (2026-11-10).
    if os.environ.get("SGLANG_OKC_MUSE_ATTN", "1") in ("0", "false", "False"):
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0) and os.path.exists(_CU)


def _ext():
    global _EXT
    with _LOCK:
        if _EXT is None:
            from torch.utils.cpp_extension import load_inline

            _EXT = load_inline(
                name="okc_p3_muse_attn_v1",
                cpp_sources=CPP_SRC,
                cuda_sources=open(_CU).read(),
                functions=["run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
                verbose=False,
            )
    return _EXT


def _prebuild_main():
    _ext_or_none()


def _ext_or_none():
    """The extension, or None (once, with a warning) when it cannot be built; nothing has launched yet."""
    if _PREBUILD["error"] is not None:
        return None
    try:
        return _ext()
    except Exception as e:  # noqa: BLE001
        _PREBUILD["error"] = e
        logger.warning("OKC muse attention unavailable (stock FA3 kept): %s", e)
        return None


def prebuild_async() -> None:
    """Start compiling once per process (idempotent), overlapping weight loading."""
    if _PREBUILD["thread"] is not None or not enabled():
        return
    t = threading.Thread(target=_prebuild_main, name="okc-attn-build", daemon=True)
    _PREBUILD["thread"] = t
    t.start()


def _state(dev: torch.device):
    key = dev.index
    st = _STATE.get(key)
    if st is None:
        props = torch.cuda.get_device_properties(dev)
        st = _STATE[key] = dict(
            sms=props.multi_processor_count,
            acc=torch.zeros(WS_ROWS * HEAD_DIM, dtype=torch.float32, device=dev),
            l=torch.zeros(WS_ROWS, dtype=torch.float32, device=dev),
            cnt=torch.zeros(WS_ROWS, dtype=torch.int32, device=dev),
            reg=torch.zeros(256, dtype=torch.int64, device=dev),  # per-SM slot words (flat a6 split)
            one=torch.ones((), dtype=torch.float32, device=dev),
            inv={},
        )
    return st


def _inv_freq(st, theta: float, dev):
    t = st["inv"].get(theta)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, device=dev).float() / HEAD_DIM))
        else:
            t = torch.zeros(HEAD_DIM // 2, device=dev)
        t = st["inv"][theta] = t.float().contiguous()
    return t


def plan(B: int, pairs: int, window: int, max_pages: int, sms: int) -> dict:
    """The kernel track's VJ_plan for q_len 8 (page size 1)."""
    target = 2 * sms
    tuned = TUNED.get((B, bool(window), pairs))
    if not window and B > 1:
        p = dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    else:
        keys = min(window + L_Q - 1, max_pages) if window else max_pages
        tiles = max(1, (keys + 63) // 64)
        reqs = B * pairs
        if not window:
            n = max(1, min(tiles, (target * 21 // 22) // reqs))
            p = dict(n_splits=n, flat=0, nc=max(1, min(n, 8)))
        else:
            quota = target // reqs if reqs < 16 else (target if reqs >= 24 else sms) // reqs
            p = dict(n_splits=max(1, min(tiles, quota)), flat=0, nc=1, coop=1)
    if tuned:
        p.update(tuned)
    if p["flat"]:
        coop = p.get("coop", int(p["n_splits"] * pairs <= target))
    else:
        coop = p.get("coop", 0 if p["n_splits"] < 64 else int(p["n_splits"] * B * pairs <= target))
    p["coop"] = int(coop)
    return p


def attend(qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, *, num_q_heads: int, num_kv_heads: int,
           window: int, rope_theta: float, sm_scale: float, out=None):
    """qkv bf16 [B*8, (2Hq+2Hkv)*64] (q | k | v | gate); seq_lens int32 [B] cached tokens before the block;
    cache_loc int64 [B*8]; k/v caches FP8 E4M3 with rows of Hkv*64 bytes (page size 1); page_table int32
    [B, W] contiguous. Writes the block's K/V rows and returns bf16 [B*8, Hq*64]."""
    dev = qkv.device
    st = _state(dev)
    B = seq_lens.shape[0]
    pairs = num_kv_heads // 2
    p = plan(B, pairs, window, page_table.shape[1], st["sms"])
    if out is None:
        out = torch.empty((B * L_Q, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=dev)
    one = st["one"]
    _ext().run(qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, one, one, _inv_freq(st, rope_theta, dev),
               out, st["acc"], st["l"], st["cnt"], B, L_Q, num_q_heads, num_kv_heads, 1, window,
               1 if rope_theta else 0, p["n_splits"], p["flat"], p["nc"], sm_scale * LOG2E, None, 0, 1,
               p["coop"] << COOP_BIT, st["reg"])
    return out


def _step_inputs(forward_batch, metadata, swa: bool, capturing: bool):
    """seq_lens (int32, cached tokens before the block) and int64 cache rows (the SWA sub-pool's on
    sliding layers of a hybrid pool), built once per forward and shared by its layers.

    The cache is keyed by ``capturing``: SGLang's graph runner runs the same ForwardBatch through two eager
    warmups and then the capture. A seq_lens tensor built in a warmup is plain allocator memory that no graph
    node refreshes; a captured launch would read it stale (and dangling once the batch is dropped)."""
    cached = getattr(forward_batch, "_okc_attn_step", None)
    if cached is None or cached[0] is not metadata.cache_seqlens_int32 or cached[1] != capturing:
        cached = (metadata.cache_seqlens_int32, capturing, metadata.cache_seqlens_int32 - L_Q, {})
        forward_batch._okc_attn_step = cached
    locs = cached[3]
    if swa not in locs:
        loc = metadata.swa_out_cache_loc if swa else forward_batch.out_cache_loc
        locs[swa] = loc if loc.dtype == torch.int64 else loc.to(torch.int64)
    return cached[2], locs[swa]


def _page_table(be, md, swa: bool):
    """The table FA3 reads for this layer (forward_extend's choice for a non-local, non-spec-SWA layer)."""
    if not swa:
        return md.page_table
    if md.swa_page_table is not None:
        return md.swa_page_table
    return be.token_to_kv_pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)


def verify_attention(attn, qkv: torch.Tensor, forward_batch):
    """Attention output (before o_proj) for a supported TARGET_VERIFY batch, else None."""
    try:
        prebuild_async()
        if not forward_batch.forward_mode.is_target_verify():
            return None
        from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
        from sglang.srt.layers.cp.utils import is_cp_active
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_context import get_attn_backend

        be = get_attn_backend()
        layer = attn.attn
        if not (isinstance(be, FlashAttentionBackend) and be.topk <= 1 and not be.use_mla
                and be.page_size == 1 and be.speculative_num_draft_tokens == L_Q
                and be.kv_cache_dtype == torch.float8_e4m3fn and not be.kv_cache_is_mxfp8
                and not be.fa_skip_kv_cache and be.local_attn_builder is None
                and be._kv_shard_pool is None and be.fa_impl_ver == 3 and not be.kv_index_translator.is_translating):
            return None
        if not (attn.use_o_gate and attn.use_o_norm and attn.use_qk_norm and attn.head_dim == HEAD_DIM
                and attn.num_heads == 8 * attn.num_kv_heads and attn.num_kv_heads % 2 == 0
                and layer.k_scale is None and layer.v_scale is None and abs(attn.norm_eps - 1e-5) < 1e-12):
            return None
        md = be.forward_metadata
        if md is None or md.swa_spec_metadata is not None or getattr(md, "local_attn_metadata", None) is not None:
            return None
        if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
            return None
        if forward_batch.dcp_kv_mask is not None or is_cp_active(forward_batch):
            return None
        if getattr(forward_batch, "_attn_output", None) is not None:
            return None
        T = qkv.shape[0]
        B = md.cache_seqlens_int32.shape[0]
        if T != B * L_Q or B > MAX_B or B == 0 or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
            return None
        sw = layer.sliding_window_size
        swa = bool(be.use_sliding_window_kv_pool and sw is not None and sw > -1)
        if swa and md.swa_out_cache_loc is None:
            return None
        pt = _page_table(be, md, swa)
        if pt.dtype != torch.int32 or pt.dim() != 2 or pt.shape[0] != B or pt.stride(1) != 1 or pt.stride(0) != pt.shape[1]:
            return None
        if sw is not None and sw > -1:
            if sw != 2047 or attn.rotary_emb is None:
                return None
            window = 2048
            rope = attn.rotary_emb
            if rope.is_neox_style or rope.rotary_dim != HEAD_DIM:
                return None
            theta = float(rope.base)
        else:
            if attn.rotary_emb is not None:
                return None
            window, theta = 0, 0.0
        pool = be.token_to_kv_pool
        if isinstance(pool, SWAKVPool):
            sub_pool = pool.swa_kv_pool if pool.layers_mapping[layer.layer_id][1] else pool.full_kv_pool
        else:
            sub_pool = pool
        if not isinstance(sub_pool, MHATokenToKVPool) or sub_pool.kv_cache_layout != "nhd" or sub_pool.is_quantized_kv_cache:
            return None
        k_cache = pool.get_key_buffer(layer.layer_id)
        v_cache = pool.get_value_buffer(layer.layer_id)
        rowb = attn.num_kv_heads * HEAD_DIM
        for c in (k_cache, v_cache):
            if c.dtype != torch.float8_e4m3fn or not c.is_contiguous() or c.numel() % rowb:
                return None
        if not enabled() or layer.layer_id in _FAILED or _ext_or_none() is None:
            return None
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and torch.cuda.current_device() not in _STATE:
            return None  # the workspace must exist before capture (a warmup creates it); never allocate inside a graph
        seq, loc = _step_inputs(forward_batch, md, swa, capturing)
        if not _PREBUILD.get("logged"):
            _PREBUILD["logged"] = True
            logger.info("OKC muse attention active (layer %d, B=%d, %s).", layer.layer_id, B, "sliding" if window else "full")
        return attend(qkv, seq, loc, k_cache, v_cache, pt, num_q_heads=attn.num_heads,
                      num_kv_heads=attn.num_kv_heads, window=window, rope_theta=theta, sm_scale=attn.scaling)
    except Exception as e:  # noqa: BLE001
        if torch.cuda.is_current_stream_capturing():
            raise
        _FAILED.add(getattr(getattr(attn, "attn", None), "layer_id", -1))
        logger.warning("OKC muse attention disabled for a layer (stock FA3 kept): %s", e)
        return None
