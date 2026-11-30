# SPDX-License-Identifier: Apache-2.0
"""Fused decode attention for Muse Spark on the FlashAttention-3 backend's paged FP8 KV cache.

One launch does QK-norm, RoPE, the FP8 KV write, split-KV FP8 attention, the merge and the per-head
RMSNorm * sigmoid(gate) that feeds o_proj. Decode (1 query per request) and verify (8-token blocks)
batches use it; anything else keeps the stock path. Launch planning follows the verified public
kernel (vjeux -> alygg77 -> keell0renz, Apache-2.0).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOG2E = 1.4426950408889634
_HEAD_DIM = 64
_RMS_EPS = 1e-5  # compiled into the kernel
_WS_ROWS = 1 << 17  # workspace rows (one row = 64 fp32 accumulators)
_CLUSTER_FLOATS = 1 << 22
_CPP_DECL = """#include <torch/extension.h>
#include <optional>
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma, int64_t pf_ptr, int64_t pf_bytes);
"""

# Per-shape plans measured on H200 by the kernel authors: (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}
_W0_L1, _W0_PR, _W0_L8 = 1024, 1024, 1135

_module = None
_buffers: dict = {}
_dummy_table: dict = {}
_disabled_reason: Optional[str] = None


def _load():
    global _module
    if _module is None:
        from torch.utils.cpp_extension import load_inline

        with open(os.path.join(_HERE, "attn_decode.cu")) as f:
            source = f.read()
        _module = load_inline(
            name="dlattn_v1",
            cpp_sources=_CPP_DECL,
            cuda_sources=source,
            functions=["run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
            verbose=False,
        )
    return _module


def _device_buffers(device: torch.device):
    # Persistent zero-state workspaces: the kernel's last CTA resets them, layers run in order on one stream.
    if device not in _buffers:
        _buffers[device] = dict(
            ws_acc=torch.zeros(_WS_ROWS * 64, dtype=torch.float32, device=device),
            ws_l=torch.zeros(_WS_ROWS, dtype=torch.float32, device=device),
            ws_cnt=torch.zeros(_WS_ROWS, dtype=torch.int32, device=device),
            scratch=torch.zeros(_CLUSTER_FLOATS, dtype=torch.float32, device=device),
            bar=torch.zeros(1 << 12, dtype=torch.int32, device=device),
            one=torch.ones((), dtype=torch.float32, device=device),
            num_sms=torch.cuda.get_device_properties(device).multi_processor_count,
        )
    return _buffers[device]


def _rope_table(attn, device: torch.device) -> Optional[torch.Tensor]:
    """The official RoPE cos|sin table (fp32 [positions, 64]) -- the kernel reads the rows the stock QK-norm kernel reads.

    NoPE layers get a dummy row (never read). Returns None for a table the kernel cannot index like the stock path.
    """
    rope = attn.rotary_emb
    if rope is None:
        if device not in _dummy_table:
            _dummy_table[device] = torch.zeros(_HEAD_DIM, dtype=torch.float32, device=device)
        return _dummy_table[device]
    t = rope.cos_sin_cache
    if t.dtype != torch.float32 or t.dim() != 2 or t.shape[1] != _HEAD_DIM or not t.is_contiguous() or t.device != device:
        return None
    return t


def warm() -> None:
    """Build the kernel and allocate its workspaces at load time, so no JIT compile or allocation happens in a forward or a graph capture."""
    if not envs.SGLANG_MUSE_DECODE_LAYER_ATTN.get() or not torch.cuda.is_available():
        return
    if torch.cuda.get_device_capability() != (9, 0):
        return
    _load()
    _device_buffers(torch.device("cuda", torch.cuda.current_device()))


def plan_launch(batch: int, pairs: int, q_len: int, window: int, max_pages: int, page: int, sms: int) -> dict:
    """Split-KV launch plan for a shape (n_splits CTAs per request and KV pair, clusters, workspace copies)."""
    target = 2 * sms
    if not window and 1 < batch <= 512:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + q_len - 1, max_pages * page) if window else max_pages * page
    tiles = max(1, (keys_max + 63) // 64)
    reqs = batch * pairs
    if not window:
        if q_len == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if q_len == 1 and reqs < 24:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if q_len == 8 and reqs < 16:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if q_len == 8:
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    n = max(1, min(tiles, target // reqs))  # q_len 1, many requests
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)


def _finish_plan(plan: dict, batch: int, pairs: int, q_len: int, window: int, sms: int) -> dict:
    tuned = _TUNED.get((batch, q_len, bool(window), pairs))
    if tuned:
        plan = dict(plan, **tuned)
        if "nc" not in tuned:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    flat, n_splits = plan["flat"], plan["n_splits"]
    if flat:
        coop = int(plan.get("coop", int(q_len == 8 and n_splits * pairs <= 2 * sms)))
        w0_default = (_W0_L1 if q_len == 1 else _W0_L8) if (coop or q_len == 1) else 1024
    else:
        coop = int(plan.get("coop", 0 if (plan["cs"] > 1 or n_splits < 64) else int(n_splits * batch * pairs <= 2 * sms)))
        w0_default = _W0_PR if (coop and batch * pairs == 1) else 1024
    plan["coop"] = coop
    plan["w0"] = int(plan.get("w0", w0_default))
    return plan


def launch(*, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, batch, q_len, num_q_heads,
           num_kv_heads, page, window, rope_table, rope_on, sm_scale_log2) -> Optional[torch.Tensor]:
    """Run the fused kernel; returns [T, num_q_heads * 64] BF16, or None when the shape needs the stock path."""
    device = qkv.device
    bufs = _device_buffers(device)
    pairs = num_kv_heads // 2
    plan = _finish_plan(
        plan_launch(batch, pairs, q_len, window, page_table.shape[1], page, bufs["num_sms"]),
        batch, pairs, q_len, window, bufs["num_sms"],
    )
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    if cs > 1:
        flat = 0
    n_ctas = n_splits * (1 if flat else batch) * pairs
    if batch * pairs * nc * q_len * 16 > _WS_ROWS or (cs > 1 and n_ctas * (q_len * 16 * 64 + 1024) > _CLUSTER_FLOATS):
        return None
    if flat or cs <= 1:
        cs, ncl = 0, 1
    tma = int(plan.get("tma", 0)) | (plan["coop"] << 1) | (min(max(plan["w0"], 0), 4095) << 2)
    out = torch.empty((batch, q_len, num_q_heads * _HEAD_DIM), dtype=torch.bfloat16, device=device)
    _load().run(
        qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, rope_table, out,
        bufs["ws_acc"], bufs["ws_l"], bufs["ws_cnt"], batch, q_len, num_q_heads, num_kv_heads, page, window,
        1 if rope_on else 0, n_splits, flat, nc, sm_scale_log2, None, cs, ncl, bufs["scratch"], bufs["bar"], tma, 0, 0,
    )
    return out.view(batch * q_len, num_q_heads * _HEAD_DIM)


def run_layer(attn, qkv: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The layer's pre-o_proj activations through the fused kernel, or None to use the stock attention path.

    attn is the MuseSpark1xAttention module; qkv its qkv_proj output ([T, q | k | v | gate]).
    """
    if _disabled_reason is not None or not envs.SGLANG_MUSE_DECODE_LAYER_ATTN.get():
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if not isinstance(backend, FlashAttentionBackend) or backend.fa_impl_ver != 3:
        return None
    layer = attn.attn
    md = backend.forward_metadata
    pool = backend.token_to_kv_pool
    tokens = qkv.shape[0]
    q_len = 1 if mode.is_decode() else backend.speculative_num_draft_tokens
    if (
        tokens == 0 or tokens % q_len or q_len not in (1, 8) or backend.page_size != 1 or backend.topk > 1
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
        or md is None or md.cache_seqlens_int32 is None
        or (backend.local_attn_builder is not None and backend.local_attn_builder.applies(layer, md))
        or backend.is_prefill_aware_swa
        or attn.head_dim != _HEAD_DIM or attn.norm_eps != _RMS_EPS
        or attn.num_heads != 8 * attn.num_kv_heads or attn.num_kv_heads % 2
        or layer.k_scale is not None or layer.v_scale is not None
        or forward_batch.dcp_kv_mask is not None
        or qkv.dtype != torch.bfloat16 or not qkv.is_contiguous()
        or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0)
    ):
        return None
    is_swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    window = layer.sliding_window_size + 1 if is_swa else 0
    page_table, write_loc = md.page_table, forward_batch.out_cache_loc
    if is_swa and backend.use_sliding_window_kv_pool:
        page_table = md.swa_page_table
        if page_table is None:
            page_table = pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
        write_loc = md.swa_out_cache_loc
    if write_loc is None or write_loc.shape[0] != tokens:
        return None
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if (
        k_cache.dtype != torch.float8_e4m3fn or not (k_cache.is_contiguous() and v_cache.is_contiguous())
        or k_cache.shape[-2:] != (attn.num_kv_heads, _HEAD_DIM) or k_cache.shape[1] != 1
        or k_cache.numel() >= 1 << 32 or v_cache.numel() >= 1 << 32 or page_table.numel() >= 1 << 31
    ):
        return None
    table = _rope_table(attn, qkv.device)
    if table is None:
        return None
    batch = tokens // q_len
    seq_lens = (md.cache_seqlens_int32[:batch] - q_len).to(torch.int32)
    ones = _device_buffers(qkv.device)["one"]
    return launch(
        qkv=qkv, seq_lens=seq_lens, cache_loc=write_loc.to(torch.int64) if write_loc.dtype != torch.int64 else write_loc,
        k_cache=k_cache, v_cache=v_cache, page_table=page_table[:batch], k_scale=ones, v_scale=ones, batch=batch,
        q_len=q_len, num_q_heads=attn.num_heads, num_kv_heads=attn.num_kv_heads, page=1, window=window,
        rope_table=table, rope_on=attn.rotary_emb is not None, sm_scale_log2=attn.scaling * _LOG2E,
    )
