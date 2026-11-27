"""Muse Spark 8-token speculative-verify attention on SM90 (FA3 backend, FP8 KV cache).

One fused kernel per layer does the QK norm (+ RoPE on sliding layers) of the step's queries and keys, writes the new
FP8 K/V rows to the cache, attends over the cache and applies the output RMSNorm x sigmoid(gate). It replaces, for the
Muse attention layers only: FusedQKNorm, set_kv_buffer, q.to(fp8), flash_attn_with_kvcache and FusedRMSNormGate.
RoPE comes from stock's cos_sin_cache and the new K is rounded to BF16 before the FP8 cast as in stock, so the KV cache
bytes match stock; queries are FP8 (E4M3) in the QK product, as FA3. Kernel families (verify_attention.cu), picked per
(batch, KV-head pairs, window): vr (every sliding batch, and full layers at one request: one CTA group per request and
KV-head pair, split over the cache), fv (other full-layer batches: flat key partition over the requests).
Anything outside the supported envelope (other backends, prefill/extend, decode, page sizes that are not powers of two,
KV scales, CP/DCP, topk > 1 drafts) runs the stock path. SGLANG_MUSE_SPARK_SM90_ATTENTION=0 disables it.
"""

from __future__ import annotations

import logging
import os
import threading

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
_DIR = os.path.dirname(os.path.abspath(__file__))
LOG2E = 1.4426950408889634
_INV_FREQ = {}
_NUM_SMS = {}
_MOD = []
_OCC = {}
_CNT = {}
_WSA = {}
_VRW = {}
_CST = {}
_LOCK = threading.Lock()


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_SM90_ATTENTION.get()


def _mod():
    if _MOD:
        return _MOD[0]
    with _LOCK:
        if not _MOD:
            from torch.utils.cpp_extension import load_inline

            with open(os.path.join(_DIR, "verify_attention.cu")) as f:
                cu = f.read()
            _MOD.append(load_inline("muse_verify_attention", cpp_sources="", cuda_sources=cu,
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_include_paths=[_DIR],
                                    verbose=False))
    return _MOD[0]


def _inv_freq(theta, d, device):
    key = (theta, d, str(device))
    t = _INV_FREQ.get(key)
    if t is None:
        t = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        _INV_FREQ[key] = t
    return t


def _num_sms(device):
    i = device.index if device.index is not None else torch.cuda.current_device()
    if i not in _NUM_SMS:
        _NUM_SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NUM_SMS[i]


def _occupancy(kernel):
    """Resident CTAs per SM of a kernel family ("fv" or "vr"), probed once."""
    if kernel not in _OCC:
        _OCC[kernel] = max(1, getattr(_mod(), kernel + "_occupancy")())
    return _OCC[kernel]


def _dispatch(qkv, cache_loc, cache_seqlens, k_cache, v_cache, page_table, k_scale, v_scale, batch, hq, hkv, page, window,
              rope_theta, sm_scale, qk_scale_factor):
    length, d = 8, 64
    device = qkv.device
    rope = bool(rope_theta)
    inv_freq = _inv_freq(rope_theta if rope else 1.0, d, device)
    m = length * 8
    # vr: one CTA group per (request, KV-head pair), split over the cache
    if ((page & (page - 1)) == 0 and batch * (hkv // 2) <= 4096
            and k_cache.numel() < (1 << 32) and v_cache.numel() < (1 << 32)):
        sms = _num_sms(device)
        reqs = batch * (hkv // 2)
        width = page_table.shape[1]
        vrn = 0
        if not window and batch == 1 and hkv == 2:
            tiles = max(1, -(-(width * page) // 64))
            vrn = max(1, min(tiles, ((2 * sms * 21) // 22) // reqs)); vrc = max(1, min(vrn, 8)); vco = int(vrn >= 64)
        elif window:
            tiles = max(1, -(-min(window + length - 1, width * page) // 64))
            vrn = max(1, min(tiles, sms // reqs)); vrc = 1; vco = 1
        if vrn:
            if vrn * batch * (hkv // 2) > _occupancy("vr") * sms:
                vco = 0
            vstm = 1 if (window and reqs >= 24) else 0
            # two workspaces: the reds merge needs zero at entry (its finalize re-zeroes); the store merge leaves its
            # slots written (one per split), so it must never share the reds' rows. One counter set (shape-agnostic protocol)
            rows = max(batch * (hkv // 2) * (vrn if vstm else vrc) * 128, 1 << 13)
            w = _VRW.get((device, vstm))
            if w is None or w[1].numel() < rows:
                w = _VRW[(device, vstm)] = (torch.zeros(rows * 64, dtype=torch.float32, device=device), torch.zeros(rows, dtype=torch.float32, device=device))
            vcnt = _VRW.get((device, "cnt"))
            if vcnt is None:
                vcnt = _VRW[(device, "cnt")] = torch.zeros(16384, dtype=torch.int32, device=device)
            out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
            ssc = float(sm_scale) * LOG2E * float(qk_scale_factor)
            spec = int(batch == 1 and page == 1 and width >= length)
            if vstm: spec = 0
            _mod().vr_launch(qkv.data_ptr(), cache_seqlens.data_ptr(), cache_loc.data_ptr(), k_cache.data_ptr(),
                             v_cache.data_ptr(), page_table.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
                             inv_freq.data_ptr(), out.data_ptr(), w[0].data_ptr(), w[1].data_ptr(), vcnt.data_ptr(), batch, hq, hkv,
                             page, width, qkv.shape[-1], window, int(rope), vrn, vrc, ssc, 64.0 * ssc, spec, vco, vstm,
                             torch.cuda.current_stream().cuda_stream)
            return out
    cnt = _CNT.get(device)
    if cnt is None:
        cnt = _CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
    wsa = _WSA.get(device)
    # full layers: fv, grid = resident CTAs (2 per SM) per KV-head pair; flat key partition over the requests
    nsplit = max(1, (_occupancy("fv") * _num_sms(device)) // (hkv // 2))
    if wsa is None or wsa[1].numel() < batch * hkv * m:
        # in-kernel merge into a persistent workspace, zero at entry and exit
        n = max(batch * hkv * m, 1 << 13)
        wsa = _WSA[device] = (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device))
    o_part, lse_part = wsa
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
    _mod().attn_launch(qkv.data_ptr(), cache_loc.data_ptr(), inv_freq.data_ptr(), k_cache.data_ptr(),
                       v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(),
                       k_scale.data_ptr(), v_scale.data_ptr(), o_part.data_ptr(), lse_part.data_ptr(),
                       out.data_ptr(), cnt.data_ptr(), page_table.stride(0), hq, hkv, page, window, nsplit,
                       float(sm_scale) * LOG2E, float(qk_scale_factor), batch,
                       torch.cuda.current_stream().cuda_stream)
    return out


def _ready(device, cst) -> bool:
    """Per-device one-time state, created outside graph capture: module, RoPE table pointer, workspaces."""
    key = str(device)
    if _CST.get(key) is not None and (cst is None or _CST[key] == cst.data_ptr()):
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    m = _mod()
    if cst is not None:
        m.bd_set_cst(cst.data_ptr(), cst.shape[0])
        _CST[key] = cst.data_ptr()
    else:
        m.bd_set_cst(0, 0)
        _CST[key] = 0
    # every workspace at its largest size (batch <= 64), so no captured graph keeps a pointer to a buffer that later grows
    # (the dispatch reallocates a smaller one when a larger batch arrives). Zero at entry and exit of every launch.
    n = 1 << 15
    _CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
    _WSA[device] = (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device))
    for stm in (0, 1):
        _VRW[(device, stm)] = (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device))
    _VRW[(device, "cnt")] = torch.zeros(16384, dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)
    logger.info("Muse SM90 verify attention ready (RoPE table rows: %s)", cst.shape[0] if cst is not None else 0)
    return True


def verify(qkv, cache_loc, cache_seqlens, k_cache, v_cache, page_table, *, batch, hq, hkv, page, window, rope_theta, sm_scale,
           qk_scale_factor, k_scale, v_scale, cos_sin_cache):
    """q_len-8 verify attention, or None (the caller runs the stock path). The workspaces and occupancy probes must
    exist before graph capture: an unprepared shape returns None while capturing."""
    if not (1 <= batch <= 64 and hq == 8 * hkv and hkv % 2 == 0) or page_table.stride(1) != 1 or not page_table.is_contiguous():
        return None
    if page & (page - 1):  # the vr / svq / fv split needs power-of-two pages
        return None
    if k_cache.numel() >= (1 << 32) or v_cache.numel() >= (1 << 32):
        return None
    if not _ready(qkv.device, cos_sin_cache if rope_theta else None):
        return None
    if torch.cuda.is_current_stream_capturing() and not _WARM.get((str(qkv.device), batch, bool(window))):
        return None
    if k_scale is None or v_scale is None:
        ones = _ONE.get(qkv.device)
        if ones is None:  # made by the eager warm-up call, so a replay has no fill node per layer
            ones = _ONE[qkv.device] = torch.ones((), dtype=torch.float32, device=qkv.device)
        k_scale = ones if k_scale is None else k_scale
        v_scale = ones if v_scale is None else v_scale
    out = _dispatch(qkv.view(batch, 8, -1), cache_loc, cache_seqlens, k_cache, v_cache, page_table, k_scale, v_scale, batch,
                    hq, hkv, page, window, rope_theta, sm_scale, qk_scale_factor)
    if not torch.cuda.is_current_stream_capturing():
        _WARM[(str(qkv.device), batch, bool(window))] = True
    return out.view(batch * 8, hq * 64)


_WARM = {}
_ONE = {}


def _is_pow2(n):
    return n >= 1 and (n & (n - 1)) == 0


def try_forward_muse(attn_module, qkv: torch.Tensor, forward_batch):
    """The fused path for MuseSpark1xAttention.gated_attention, or None for the stock path."""
    if not enabled():
        return None
    if not forward_batch.forward_mode.is_target_verify():
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

    backend = get_attn_backend()
    if type(backend) is not FlashAttentionBackend or getattr(backend, "fa_impl_ver", 3) != 3:
        return None
    if backend.use_mla or getattr(backend, "local_attn_builder", None) is not None:
        return None
    if getattr(backend, "topk", 1) > 1:
        return None
    if getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return None
    from sglang.srt.layers.cp.utils import is_cp_active

    if is_cp_active(forward_batch):
        return None
    m = attn_module
    layer = m.attn
    hq, hkv, d = m.num_heads, m.num_kv_heads, m.head_dim
    if d != 64 or hq != 8 * hkv or hkv % 2 or not (m.use_o_gate and m.use_o_norm and m.use_qk_norm):
        return None
    if abs(m.norm_eps - 1e-5) > 1e-12 or layer.k_scale is not None or layer.v_scale is not None:
        return None
    if getattr(backend, "kv_cache_is_mxfp8", False):
        return None
    page = backend.page_size
    if not _is_pow2(page) or page > 128:
        return None
    if qkv.dim() != 2 or qkv.dtype != torch.bfloat16 or qkv.shape[1] != (2 * hq + 2 * hkv) * d or not qkv.is_contiguous():
        return None
    md = backend.forward_metadata
    if md is None or md.cache_seqlens_int32 is None or md.page_table is None:
        return None
    if md.swa_spec_metadata is not None:
        return None
    cache_seqlens = md.cache_seqlens_int32
    B = cache_seqlens.shape[0]
    T = qkv.shape[0]
    if B == 0 or T % B:
        return None
    L = T // B
    if L != 8 or L != backend.speculative_num_draft_tokens:
        return None
    pool = get_token_to_kv_pool()
    if getattr(pool, "dtype", None) != torch.float8_e4m3fn:
        return None
    is_swa_win = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    mapping = getattr(pool, "layers_mapping", None)
    is_swa_pool = bool(mapping[layer.layer_id][1]) if mapping is not None else False
    page_table = md.page_table
    if is_swa_win and backend.use_sliding_window_kv_pool:
        if md.swa_page_table is not None:
            page_table = md.swa_page_table
        else:
            return None
    if page_table.dtype != torch.int32 or page_table.shape[0] != B or page_table.stride(1) != 1:
        return None
    loc = forward_batch.out_cache_loc
    if is_swa_pool:
        loc = md.swa_out_cache_loc
        if loc is None:
            return None
    if loc.shape[0] < T:
        return None
    loc = loc[:T]
    if loc.dtype != torch.int64:
        loc = loc.to(torch.int64)
    k_cache = pool.get_key_buffer(layer.layer_id)
    v_cache = pool.get_value_buffer(layer.layer_id)
    if k_cache.dtype not in (torch.float8_e4m3fn, torch.uint8) or k_cache[0].numel() * page != hkv * d * page:
        return None
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        return None
    theta = 0.0
    cst = None
    if m.rotary_emb is not None:
        theta = float(m.rotary_emb.base)
        if getattr(m.rotary_emb, "is_neox_style", False) or m.rotary_emb.rotary_dim != d:
            return None
        cst = m.rotary_emb.cos_sin_cache
        if cst.dtype != torch.float32 or cst.device != qkv.device or not cst.is_contiguous() or cst.shape[-1] != d:
            return None
    window = layer.sliding_window_size + 1 if is_swa_win else 0
    return verify(
        qkv, loc, cache_seqlens, k_cache, v_cache, page_table, batch=B, hq=hq, hkv=hkv, page=page, window=window,
        rope_theta=theta, sm_scale=d ** -0.5, qk_scale_factor=m.scale_query_by, k_scale=None, v_scale=None,
        cos_sin_cache=cst,
    )


def prefill(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_q, window, sm_scale, out=None):
    """Extend attention (pf kernels) on FA3's arguments; window = FA3's left window (0: full). -> [T, HQ, 64] bf16."""
    (B, NP), (page, hkv), (T, hq) = page_table.shape, k_cache.shape[1:3], q.shape[:2]
    dev = q.device
    nt, mt, sms = -(-NP * page // 128), -(-max_q // 24), _num_sms(dev)
    items = B * hkv * mt
    if window:
        nsplit = 2 if 2 * items <= sms else 1
    elif items >= 2 * sms:
        nsplit = 1
    else:
        nsplit = min(range(1, max(1, min(16, NP * page // 1024)) + 1), key=lambda n: (-(-items * n // sms) / n + (n > 1) * 0.02, n))
    kg = torch.empty((2, B, hkv, nt, 8192), dtype=torch.uint8, device=dev)  # K tiles, V^T tiles
    out = torch.empty((T, hq, 64), dtype=torch.bfloat16, device=dev) if out is None else out
    part = lse = out
    if nsplit > 1:
        part = torch.empty((nsplit, T * hq, 64), dtype=torch.float32, device=dev)
        lse = torch.empty((nsplit, T * hq), dtype=torch.float32, device=dev)
    _mod().pf_launch(q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(),
                     cu_seqlens_q.data_ptr(), kg[0].data_ptr(), kg[1].data_ptr(), out.data_ptr(), part.data_ptr(), lse.data_ptr(),
                     B, hq, hkv, NP, page, nt, min(nt, (window + max_q) // 128 + 2) if window else nt, mt, nsplit, window,
                     sm_scale * LOG2E, T * hq, torch.cuda.current_stream().cuda_stream)
    return out


def try_extend(backend, layer, forward_batch, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q,
               window_size, causal, out):
    """The pf kernels for one causal FA3 extend call on FP8 KV, or None (flash_attn_with_kvcache)."""
    hq, hkv, pt = layer.tp_q_head_num, layer.tp_k_head_num, page_table
    if not (enabled() and causal and backend.fa_impl_ver == 3 and not layer.logit_cap and window_size[1] in (0, -1)
            and window_size[0] != 0 and not forward_batch.forward_mode.is_target_verify()
            and not torch.cuda.is_current_stream_capturing() and layer.head_dim == layer.v_head_dim == 64 and hq == 8 * hkv
            and hkv % 2 == 0 and isinstance(max_seqlen_q, int) and q.dtype == torch.float8_e4m3fn and k_cache.dim() == 4
            and k_cache.dtype in (torch.float8_e4m3fn, torch.uint8) and k_cache.is_contiguous() and v_cache.is_contiguous()
            and pt.is_contiguous() and pt.dtype == cu_seqlens_q.dtype == torch.int32
            and torch.cuda.get_device_capability(q.device) == (9, 0)
            and pt.shape[0] * hkv * pt.shape[1] * k_cache.shape[1] <= (1 << 22)):  # tiles <= 1 GB
        return None
    q = q.contiguous().view(-1, hq, 64)
    if out is not None and not (out.is_contiguous() and out.shape == q.shape and out.dtype == torch.bfloat16):
        return None
    return prefill(q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, max(window_size[0], 0),
                   layer.scaling, out)


__all__ = ["enabled", "try_extend", "try_forward_muse", "verify"]
