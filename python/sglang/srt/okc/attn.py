"""okc attention for Muse Spark's target model on the FA3 backend (TP8: 16 query / 2 KV heads, head_dim 64).

``verify`` replaces everything ``MuseSpark1xAttention.gated_attention`` runs between the QKV and output projections on a
TARGET_VERIFY batch (8 tokens per request): FusedQKNorm (+ RoPE on sliding layers), the FP8 KV store, the FP8 query cast,
FA3 and FusedRMSNormGate, by one kernel (``csrc/attn_verify.cu``, vjeux's fused attention with FP32 score accumulation and
the BF16 rounding of the attention output before the per-head RMS, as stock).

The kernel reads the step's FA3 metadata (``forward_metadata``: page_table / swa_page_table, cache_seqlens_int32) and the
write rows (out_cache_loc / swa_out_cache_loc), so it is graph-safe: every per-step value is a device tensor that the verify
graph refreshes before replay; the Python below runs at capture time only. ``verify`` returns None when the call is not ours
(feature off, module not built, other shapes or metadata layouts); the caller then runs stock.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt import okc

HQ, HKV, HD = 16, 2, 64
QKV_WIDTH = (2 * HQ + 2 * HKV) * HD
VERIFY_LEN = 8
LOG2E = 1.4426950408889634
WINDOW = 2048  # sliding layers: the current token and the 2047 before it (stock window_size (2047, 0))

# `tma` mode bits of the kernel's run(): bit 1 cooperative finalize, bit 2 no speculative single-request build, bit 16 PDL.
COOP_BIT, NOSPEC = 1, 4
TILE_KEYS = 64  # keys per pipeline tile
MAX_BATCH = 32  # largest captured verify batch (--cuda-graph-max-bs-decode 32)
WS_ROWS = 1 << 16  # workspace rows (each 64 FP32 accumulators); the largest plan needs 32 * 8 * 8 * 16 = 32768
PLAN_HEADROOM_NUM, PLAN_HEADROOM_DEN = 21, 22

# Per-shape launch overrides tuned on H200: (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (16, 8, True, 1): dict(n_splits=8, nc=2, coop=1),
    (1, 8, False, 1): dict(tma=NOSPEC),
}

_mod_cache: dict = {}


def _module():
    """The built extension (cached), or None."""
    if "m" not in _mod_cache:
        _mod_cache["m"] = okc.load("attn") if okc.enabled("attn_verify") else None
    return _mod_cache["m"]


class _Buffers:
    """Per-device scratch shared by every layer (layers run in stream order): the FP32 split accumulators and counters
    (zero between calls: the last CTA of each request resets what it used), unit k/v scales, RoPE frequencies."""

    def __init__(self, device: torch.device):
        self.ws_acc = torch.zeros(WS_ROWS * HD, dtype=torch.float32, device=device)
        self.ws_l = torch.zeros(WS_ROWS, dtype=torch.float32, device=device)
        self.ws_cnt = torch.zeros(WS_ROWS, dtype=torch.int32, device=device)
        self.one = torch.ones(HD // 2, dtype=torch.float32, device=device)  # [0] = unit k/v scale; 32 floats: the kernel prefetches inv_freq[0:32] also on full layers
        self.inv_freq: dict = {}
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count


_bufs: dict = {}


def prepare(device: torch.device) -> None:
    """Allocate the scratch before CUDA-graph capture (called from precompile_kernels_after_loading)."""
    if _module() is not None and device not in _bufs:
        _bufs[device] = _Buffers(device)


def _inv_freq(bufs: _Buffers, rotary) -> Optional[torch.Tensor]:
    """The layer's RoPE inverse frequencies (FP32), cached per base. Stock builds ``cos_sin_cache`` from ``_compute_inv_freq`` on the device it
    was constructed on (GPU pow differs from CPU pow by an ulp, i.e. up to ~5e-3 rad at position 1e5), so recompute on the cache's device and
    accept only if cos/sin of pos * inv_freq reproduce the cache rows (host sync: warm-up only, never inside a graph capture)."""
    key = float(rotary.base)
    t = bufs.inv_freq.get(key)
    if t is None:
        cache = rotary.cos_sin_cache
        if torch.cuda.is_current_stream_capturing() or cache.dtype != torch.float32 or cache.dim() != 2 or cache.shape[1] != HD:
            return None
        with torch.device(cache.device):
            inv = rotary._compute_inv_freq(rotary.base)
        t = inv.to(device=bufs.one.device, dtype=torch.float32).contiguous()
        if t.shape != (HD // 2,):
            return None
        pos = torch.tensor([min(p, cache.shape[0] - 1) for p in (1, 7, 1000, 4095, 65535, cache.shape[0] - 1)], device=cache.device)
        ang = pos.float()[:, None] * t.to(cache.device)[None, :]
        if float(torch.maximum((ang.cos() - cache[pos, : HD // 2]).abs().max(), (ang.sin() - cache[pos, HD // 2 :]).abs().max())) > 1e-4:
            return None
        bufs.inv_freq[key] = t
    return t


def _plan(B: int, window: int, max_pages: int, sms: int) -> dict:
    """Launch plan heuristic for q_len 8, page size 1, one KV pair: n_splits CTAs per (request, KV pair) or,
    flat, per KV pair over all requests; clusters of cs CTAs reduce through DSMEM; nc workspace copies."""
    target = 2 * sms
    pairs, L = 1, VERIFY_LEN
    if not window and 1 < B:
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages) if window else max_pages
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        n = max(1, min(tiles, ((target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
    if reqs < 16:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)


def _launch_plan(B: int, sliding: bool, max_pages: int, sms: int) -> tuple:
    """-> (n_splits, flat, nc, tma) for run()."""
    plan = _plan(B, WINDOW if sliding else 0, max_pages, sms)
    over = _TUNED.get((B, VERIFY_LEN, sliding, 1))
    if over:
        plan = dict(plan, **over)
        if "n_splits" in over and "nc" not in over:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    n_splits, flat, nc = plan["n_splits"], plan["flat"], plan["nc"]
    if flat:  # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(n_splits <= 2 * sms)))
    else:
        coop = int(plan.get("coop", 0 if n_splits < 64 else int(n_splits * B <= 2 * sms)))
    # NOSPEC always: the single-request speculative-length build guesses seq = page-table width - 8, which never holds
    # for SGLang's 131072-wide table (it would verify, miss and re-run on every call)
    return n_splits, flat, nc, int(plan.get("tma", 0)) | NOSPEC | (coop << COOP_BIT)


def _miss(reason: str) -> None:
    okc.note("attn_verify", False, reason)
    return None


def _fa3_backend():
    """The FA3 backend whose forward_metadata this verify step uses, plus why not if its layout is not ours."""
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_memory

    be = get_attn_backend()
    if type(be) is not FlashAttentionBackend:
        return None, f"attention backend {type(be).__name__}"
    for bad, why in (
        (getattr(be, "fa_impl_ver", 3) != 3, f"fa{getattr(be, 'fa_impl_ver', '?')} (stock skips the FP8 query cast)"),
        (be.page_size != 1, f"page_size {be.page_size}"),
        (be.topk > 1, "topk > 1"),
        (be.speculative_num_draft_tokens != VERIFY_LEN, f"draft tokens {be.speculative_num_draft_tokens}"),
        (be.kv_cache_dtype != torch.float8_e4m3fn, f"kv dtype {be.kv_cache_dtype}"),
        (getattr(be, "kv_cache_is_mxfp8", False), "mxfp8 kv (scale buffers)"),
        (getattr(get_memory(), "enable_unified_memory", False), "unified memory pools (layer-interleaved rows)"),
        (be.kv_index_translator.is_translating, "kv index translation"),
        (be.local_attn_builder is not None, "local attention"),
        (getattr(be, "_kv_shard_pool", None) is not None, "sharded kv pool"),
        (be.use_mla, "MLA"),
    ):
        if bad:
            return None, why
    return be, ""


def verify(attn, qkv: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """``MuseSpark1xAttention.gated_attention`` for a TARGET_VERIFY batch: RMSNorm(attn) * sigmoid(gate)
    [T, 1024] bf16, the step's K/V written to the layer's pool as stock writes them; None -> stock."""
    mod = _module()
    if mod is None:
        return None  # feature off or module not built (logged once by okc.wait_all)
    from sglang.srt.layers.cp.utils import is_cp_active

    be, why = _fa3_backend()
    if be is None:
        return _miss(why)
    if abs(float(attn.norm_eps) - 1e-5) > 1e-9:  # the kernel's QK-norm and output norm hard-code eps 1e-5
        return _miss(f"norm eps {attn.norm_eps}")
    if is_cp_active(forward_batch) or forward_batch.dcp_kv_mask is not None:
        return _miss("context/decode-context parallel")
    if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
        return _miss("ragged verify layout")
    md = be.forward_metadata
    layer = attn.attn
    bs = forward_batch.batch_size
    if md is None:
        return _miss("no forward_metadata")
    for bad, why in (
        (bs < 1 or bs > MAX_BATCH, f"batch size {bs}"),
        (md.swa_spec_metadata is not None or md.local_attn_metadata is not None, "spec-swa / local-attn metadata"),
        (layer.k_scale is not None or layer.v_scale is not None, "k/v scales"),
        (bool(layer.logit_cap), "logit cap"),
        ((attn.num_heads, attn.num_kv_heads, attn.head_dim) != (HQ, HKV, HD),
         f"heads {attn.num_heads}/{attn.num_kv_heads}x{attn.head_dim}"),
        (tuple(qkv.shape) != (bs * VERIFY_LEN, QKV_WIDTH) or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous(),
         f"qkv {tuple(qkv.shape)} {qkv.dtype}"),
        (md.cache_seqlens_int32 is None or md.cache_seqlens_int32.dtype != torch.int32
         or md.cache_seqlens_int32.shape[0] < bs, "cache_seqlens_int32"),
    ):
        if bad:
            return _miss(why)
    bufs = _bufs.get(qkv.device)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            return _miss("scratch not prepared before graph capture")
        bufs = _bufs[qkv.device] = _Buffers(qkv.device)
    sliding = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    inv_freq = bufs.one  # unused by full layers (rope = 0)
    if sliding:
        rot = attn.rotary_emb
        if layer.sliding_window_size != WINDOW - 1 or rot is None:
            return _miss(f"sliding window {layer.sliding_window_size}")
        if getattr(rot, "is_neox_style", True) or rot.rotary_dim != HD:
            return _miss("rotary layout")
        inv_freq = _inv_freq(bufs, rot)
        if inv_freq is None:
            return _miss("rotary frequencies")
    elif attn.rotary_emb is not None:
        return _miss("rope on a full layer")
    swa_pool = sliding and be.use_sliding_window_kv_pool
    page_table = md.swa_page_table if swa_pool else md.page_table
    cache_loc = md.swa_out_cache_loc if swa_pool else forward_batch.out_cache_loc
    if page_table is None or cache_loc is None or page_table.dtype != torch.int32 or page_table.dim() != 2:
        return _miss("page table / cache rows missing")
    # the kernel addresses row b at b * page_table.size(1) and loads 16-byte groups from the row start
    if page_table.stride(-1) != 1 or page_table.stride(0) != page_table.shape[1] or page_table.data_ptr() % 16:
        return _miss("page table is not a dense, 16-byte aligned [rows, width] tensor")
    if page_table.shape[0] < bs or cache_loc.shape[0] < bs * VERIFY_LEN:
        return _miss("page table / cache rows shorter than the batch")
    if cache_loc.dtype != torch.int64 or not cache_loc.is_contiguous():
        cache_loc = cache_loc.to(torch.int64).contiguous()  # (eager paths only; graphs bind int64 buffers)
    # the layer's pool buffers (SWAKVPool maps SWA layers to its SWA pool; HiCache's per-layer wait)
    k_cache, v_cache = be.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if k_cache.element_size() != 1 or not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return _miss("kv buffers are not dense 1-byte tensors")
    if tuple(k_cache.shape[-2:]) != (HKV, HD) or tuple(v_cache.shape[-2:]) != (HKV, HD):
        return _miss(f"kv buffer shape {tuple(k_cache.shape)}")
    n_splits, flat, nc, tma = _launch_plan(bs, sliding, page_table.shape[1], bufs.sms)
    if bs * nc * VERIFY_LEN * 16 > WS_ROWS:
        return _miss("workspace too small for the plan")
    out = torch.empty(bs * VERIFY_LEN, HQ * HD, dtype=torch.bfloat16, device=qkv.device)
    mod.run(
        qkv, md.cache_seqlens_int32, cache_loc, k_cache, v_cache, page_table, bufs.one, bufs.one, inv_freq, out,
        bufs.ws_acc, bufs.ws_l, bufs.ws_cnt, bs, VERIFY_LEN, HQ, HKV, 1, WINDOW if sliding else 0, 1 if sliding else 0,
        n_splits, flat, nc, float(layer.scaling) * LOG2E, None, 0, 1, tma, VERIFY_LEN,  # seq = cache_seqlens - 8, subtracted in the kernel
    )
    okc.note("attn_verify", True, f"sliding={sliding} swa_pool={swa_pool} page-table width {page_table.shape[1]}")
    return out
