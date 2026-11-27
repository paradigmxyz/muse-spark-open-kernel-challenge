# SPDX-License-Identifier: Apache-2.0
"""Fused gated attention for Muse Spark's DFLASH verify blocks (8 tokens per request) on sm_90a.

One launch replaces, per layer, stock's QK-norm (+RoPE) Triton kernel, the FP8 K/V store, the
FP8 query cast, FA3 and the fused o-norm x sigmoid(gate): ``MuseSpark1xAttention.gated_attention``
from the QKV-gate projection output to the o_proj input. It reads the same FA3 metadata stock
reads (page tables, SWA write locations, cache lengths), keeps the FP8 E4M3 KV cache, rounds the
query to E4M3 as FA3 does, and attends to every key in the 2,048-token window (sliding layers)
or the whole context (full layers).

The kernel rounds q, k and the attention output to BF16 at stock's rounding points. Host-side launch
planning below is ported from the Open Kernel Challenge muse_attention_decode kernel (see
verify_attention.cu for its attribution): base github.com/alygg77/okc-muse-spark-kernels
(commit 6cae49a) = github.com/vjeux/okc-2026 (commit f35a41e), Apache License 2.0. Portions
Copyright vjeux. Integrated into SGLang by Krish-Parmar22 under the Apache License 2.0.

Only TARGET_VERIFY batches whose every static property matches the kernel's contract take this
path; everything else (prefill, the drafter, other layouts) stays on the stock path. The kernel
is built and self-tested at model load; a failure disables the path for the run.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch

logger = logging.getLogger(__name__)

HEAD_DIM = 64
Q_HEADS = 16  # per TP rank under TP8: one KV-head pair, the kernel's unit of work
KV_HEADS = 2
Q_LEN = 8  # DFLASH --speculative-num-draft-tokens 8: verify blocks of 8 tokens
MAX_BATCH = 32  # the largest captured verify batch (--cuda-graph-max-bs-decode 32)
QKV_WIDTH = (2 * Q_HEADS + 2 * KV_HEADS) * HEAD_DIM  # q | k | v | gate = 2304
NORM_EPS = 1e-5  # the kernel's QK-norm and o-norm eps
WINDOW = 2048
Q_HEADS_PER_PAIR = 16
TILE_KEYS = 64
WORKSPACE_MIN_ROWS = 1 << 15
LOG2E = 1.4426950408889634
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22
COOP_BIT = 1
PDL_BIT = 16

# Per-shape launch override measured on the judge's H200: (batch, q_len, sliding, kv pairs) -> plan fields.
_TUNED = {(32, 8, True, 1): dict(n_splits=4, nc=1)}
# The board build's cooperative finalize spins on a grid-wide barrier under an ordinary launch; in a serving
# process other streams (HiCache transfers) can hold SMs, so v0 always uses the last-CTA finalize instead.
USE_COOP = False

_CPP_DECL = """
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""
_CUDA_FLAGS = ("-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr")

_RT: Optional["_Runtime"] = None


# ------------------------------------------------------------------------------------- launch plan
def _splits(tiles, quota):
    return max(1, min(tiles, quota))


def _copies(n, cap):
    return max(1, min(n, cap))


def _headroom(target):
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(B, pairs, L, window, max_pages, P, sms):
    """Launch plan for a shape (shapes only, never values: safe under CUDA graphs)."""
    target = 2 * sms
    if not window and 1 < B:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        n = _splits(tiles, _headroom(target) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 8))
    if reqs < 16:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    n = _splits(tiles, (target if reqs >= 24 else sms) // reqs)
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)


class _Runtime:
    """The compiled module and its persistent workspace. The workspace is shared by every layer and every captured
    graph: correct because the target model's forwards (eager or graph replays) run serially on one stream."""

    def __init__(self, mod, device):
        self.mod = mod
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        n = WORKSPACE_MIN_ROWS
        # Persistent FP32 accumulators: zero between calls (the last CTA of each call resets them).
        self.ws = (
            torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        self.one = torch.ones((), dtype=torch.float32, device=device)
        self._inv_freq = {}

    def inv_freq(self, theta: float) -> torch.Tensor:
        t = self._inv_freq.get(theta)
        if t is None:
            if theta:
                ar = torch.arange(0, HEAD_DIM, 2, device=self.device).float() / HEAD_DIM
                t = (1.0 / (theta**ar)).float().contiguous()
            else:
                t = torch.zeros(HEAD_DIM // 2, dtype=torch.float32, device=self.device)
            self._inv_freq[theta] = t
        return t

    def launch(self, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, B, window, theta, scale):
        """qkv [B*8, 2304] bf16; seq_lens int32 [B] (cached tokens before the block); cache_loc int64 [B*8];
        k/v_cache fp8 [rows, 1, 2, 64]; page_table int32 [B, max_pages] (page size 1). Returns [B*8, 1024]."""
        L, pairs = Q_LEN, KV_HEADS // 2
        plan = _plan(B, pairs, L, window, page_table.shape[1], 1, self.sms)
        tuned = _TUNED.get((B, L, bool(window), pairs))
        if tuned:
            plan = dict(plan, **tuned)
        n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
        if flat:
            coop = int(plan.get("coop", int(n_splits * pairs <= 2 * self.sms)))
        else:
            coop = int(plan.get("coop", 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * self.sms)))
        if not USE_COOP:
            coop = 0
        tma = coop << COOP_BIT
        if flat or cs <= 1:
            cs, ncl = 0, 1
        assert B * pairs * nc * L * Q_HEADS_PER_PAIR <= WORKSPACE_MIN_ROWS
        out = torch.empty((B * L, Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        ws_acc, ws_l, ws_cnt = self.ws
        self.mod.run(qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, self.one, self.one,
                     self.inv_freq(theta), out, ws_acc, ws_l, ws_cnt, B, L, Q_HEADS, KV_HEADS, 1, window,
                     1 if theta else 0, n_splits, flat, nc, scale * LOG2E, None, cs, ncl, tma)
        return out


# ------------------------------------------------------------------------------------- reference + self-test
def _rms(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)


def _rope(x, pos, inv_freq):
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _reference(qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, B, window, inv_freq, scale, q8=False):
    """Gated attention with stock's rounding points (q, k and the attention output in BF16; FP8 K/V) and FP32
    math elsewhere (QK-norm, RoPE, softmax, o-norm x gate);
    q8 rounds the query to E4M3 as FA3 does with an FP8 cache. Writes the new K/V into k_cache/v_cache like
    the kernel. Used only by the load-time self-test."""
    L, hq, hkv, d = Q_LEN, Q_HEADS, KV_HEADS, HEAD_DIM
    q_in, k_in, v_in, gate = qkv.view(B, L, -1).split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = seq_lens.long()[:, None] + torch.arange(L, device=qkv.device)[None, :]
    q = _rms(q_in.reshape(B, L, hq, d))
    k = _rms(k_in.reshape(B, L, hkv, d))
    if inv_freq is not None:
        q, k = _rope(q, pos, inv_freq), _rope(k, pos, inv_freq)
    q = q.to(torch.bfloat16)
    if q8:
        q = q.to(torch.float8_e4m3fn).float()
    kc, vc = k_cache.view(-1, hkv, d), v_cache.view(-1, hkv, d)
    slots = cache_loc.view(B, L)
    kc[slots] = k.to(torch.bfloat16).to(torch.float8_e4m3fn)
    vc[slots] = v_in.reshape(B, L, hkv, d).to(torch.float8_e4m3fn)
    out = torch.empty((B, L, hq, d), dtype=torch.float32, device=qkv.device)
    for b in range(B):
        n = int(seq_lens[b]) + L
        t = torch.arange(n, device=qkv.device)
        rows = page_table[b, :n].long()
        keys, vals = kc[rows].float(), vc[rows].float()
        vis = t[None, :] <= pos[b][:, None]
        if window:
            vis &= t[None, :] > pos[b][:, None] - window
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(L, hkv, hq // hkv, d).float(), keys) * scale
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(L, hq, d)
    out = _rms(out.to(torch.bfloat16)) * torch.sigmoid(gate.float()).view(B, L, hq, d)  # FA3's output is BF16
    return out.reshape(B * L, hq * d)


def _self_test(rt: _Runtime, scale: float, theta: float) -> tuple:
    """Kernel vs FP32 reference on serving-like inputs: page size 1, wide page tables whose unused tail
    holds stale valid rows (as captured graphs' tables do), every plan the verify batches use. The bounds
    are the muse_attention_decode board's: output within 2.5x the FP8-query reference's own error + 1.5%,
    clamped to [3%, 15%], against FP32; new cache entries within 8%. Returns (ok, worst ratio to bound)."""
    dev = rt.device
    gen = torch.Generator(device=dev).manual_seed(1234)
    worst = 0.0
    for B, sliding in ((1, True), (1, False), (3, True), (4, False), (16, True), (17, False), (32, True), (32, False)):
        lens = torch.randint(1, 5000, (B,), generator=gen, device=dev, dtype=torch.int32)
        lens[0] = 4100
        # B = 1 full layers plan by table width: make it wide like the graphs' tables (131K context)
        width = 32768 if B == 1 else 8192
        rows = B * width + 64
        perm = torch.randperm(rows - 1, generator=gen, device=dev)[: B * width].view(B, width) + 1
        page_table = perm.to(torch.int32).contiguous()
        k_cache = (torch.randn((rows, 1, KV_HEADS, HEAD_DIM), generator=gen, device=dev) * 0.5).to(torch.float8_e4m3fn)
        v_cache = torch.randn((rows, 1, KV_HEADS, HEAD_DIM), generator=gen, device=dev).to(torch.float8_e4m3fn)
        idx = lens.long()[:, None] + torch.arange(Q_LEN, device=dev)[None, :]
        cache_loc = torch.gather(page_table.long(), 1, idx).reshape(-1).contiguous()
        qkv = torch.randn((B * Q_LEN, QKV_WIDTH), generator=gen, device=dev).to(torch.bfloat16)
        window = WINDOW if sliding else 0
        th = theta if sliding else 0.0
        kc2, vc2 = k_cache.clone(), v_cache.clone()
        kc3, vc3 = k_cache.clone(), v_cache.clone()
        out = rt.launch(qkv, lens, cache_loc, k_cache, v_cache, page_table, B, window, th, scale)
        inv = rt.inv_freq(th) if th else None
        ref = _reference(qkv, lens, cache_loc, kc2, vc2, page_table, B, window, inv, scale)
        ref8 = _reference(qkv, lens, cache_loc, kc3, vc3, page_table, B, window, inv, scale, q8=True)
        torch.cuda.synchronize(dev)
        if not torch.isfinite(out.float()).all():
            return False, math.inf
        err = ((out.float() - ref).norm() / ref.norm()).item()
        err8 = ((ref8 - ref).norm() / ref.norm()).item()
        bound = min(max(2.5 * err8 + 0.015, 0.03), 0.15)
        new_k = k_cache.view(-1, KV_HEADS * HEAD_DIM)[cache_loc].float()
        new_v = v_cache.view(-1, KV_HEADS * HEAD_DIM)[cache_loc].float()
        ref_k = kc2.view(-1, KV_HEADS * HEAD_DIM)[cache_loc].float()
        ref_v = vc2.view(-1, KV_HEADS * HEAD_DIM)[cache_loc].float()
        kerr = ((new_k - ref_k).norm() / ref_k.norm()).item()
        verr = ((new_v - ref_v).norm() / ref_v.norm()).item()
        worst = max(worst, err / bound, kerr / 0.08, verr / 0.08)
    # Serving-length contexts under CUDA-graph capture and replay, with a padded dummy row (seq 1, table row of
    # zeros) as the graph runner pads: replays must match eager launches on the same inputs.
    for sliding in (True, False):
        B, width = 4, 81920
        lens = torch.tensor([80000, 61234, 1, 30001], dtype=torch.int32, device=dev)
        rows = B * width + 64
        perm = torch.randperm(rows - 1, generator=gen, device=dev)[: B * width].view(B, width) + 1
        page_table = perm.to(torch.int32)
        page_table[2].zero_()
        page_table = page_table.contiguous()
        k_cache = (torch.randn((rows, 1, KV_HEADS, HEAD_DIM), generator=gen, device=dev) * 0.5).to(torch.float8_e4m3fn)
        v_cache = torch.randn((rows, 1, KV_HEADS, HEAD_DIM), generator=gen, device=dev).to(torch.float8_e4m3fn)
        idx = lens.long()[:, None] + torch.arange(Q_LEN, device=dev)[None, :]
        cache_loc = torch.gather(page_table.long(), 1, idx).reshape(-1).contiguous()
        qkv = torch.randn((B * Q_LEN, QKV_WIDTH), generator=gen, device=dev).to(torch.bfloat16)
        window = WINDOW if sliding else 0
        th = theta if sliding else 0.0
        args = (lens, cache_loc, k_cache, v_cache, page_table, B, window, th, scale)
        keep = torch.ones(B * Q_LEN, dtype=torch.bool, device=dev)
        keep[2 * Q_LEN : 3 * Q_LEN] = False  # the dummy row's 8 tokens race on one slot, as padded rows do
        eager = rt.launch(qkv, *args).float()[keep]
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            rt.launch(qkv, *args)
        torch.cuda.current_stream(dev).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = rt.launch(qkv, *args)
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize(dev)
            gerr = ((captured.float()[keep] - eager).norm() / eager.norm()).item()
            if not gerr <= 1e-3:
                return False, max(worst, gerr / 1e-3)
        qkv.copy_(torch.randn((B * Q_LEN, QKV_WIDTH), generator=gen, device=dev).to(torch.bfloat16))
        graph.replay()
        again = rt.launch(qkv, *args).float()[keep]
        torch.cuda.synchronize(dev)
        gerr = ((captured.float()[keep] - again).norm() / again.norm()).item()
        if not gerr <= 1e-3:
            return False, max(worst, gerr / 1e-3)
        del graph
    return worst <= 1.0, worst


# ------------------------------------------------------------------------------------- serving glue
def prepare(model) -> None:
    """Build, self-test and bind the kernel to every eligible MuseSpark1xAttention. Called from
    post_load_weights, i.e. before any CUDA graph is captured."""
    global _RT
    from sglang.srt.layers import okc

    if not okc.enabled("verify_attn") or not torch.cuda.is_available():
        return
    if torch.cuda.get_device_capability() != (9, 0):
        logger.info("okc verify attention: not sm_90, using stock attention")
        return
    attns = [m for m in model.modules() if type(m).__name__ == "MuseSpark1xAttention"]
    eligible = [a for a in attns if _static_spec(a) is not None]
    if not eligible:
        logger.info("okc verify attention: no eligible layers, using stock attention")
        return
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        from sglang.srt.layers.okc import jit

        mod = jit.build("verify_attn", "verify_attention.cu", _CPP_DECL, ["run"], _CUDA_FLAGS)
        rt = _Runtime(mod, device)
        specs = [_static_spec(a) for a in eligible]
        thetas = sorted({s[2] for s in specs if s[2]})
        ok, worst = _self_test(rt, specs[0][3], thetas[0] if thetas else 500000.0)
    except Exception as e:  # never take the server down: stock attention still works
        logger.warning("okc verify attention disabled: build or self-test failed: %r", e)
        return
    finally:
        torch.cuda.empty_cache()  # return the self-test's scratch before the KV pool is sized
    if not ok:
        logger.warning("okc verify attention disabled: self-test error %.3g x its bound", worst)
        return
    for a in eligible:
        object.__setattr__(a, "_okc_attn_spec", _static_spec(a))
    _RT = rt
    logger.info("okc verify attention: %d/%d layers, self-test error %.3g x its bound", len(eligible), len(attns), worst)


def _static_spec(attn) -> Optional[tuple]:
    """(window, layer_id, rope theta, softmax scale) if the layer matches the kernel's contract, else None."""
    sliding = attn.attn.sliding_window_size is not None and attn.attn.sliding_window_size > -1
    if not (
        attn.head_dim == HEAD_DIM
        and attn.num_heads == Q_HEADS
        and attn.num_kv_heads == KV_HEADS
        and attn.use_o_gate
        and attn.use_o_norm
        and attn._fused_qk_norm is not None
        and abs(float(attn.norm_eps) - NORM_EPS) < 1e-12
        and getattr(attn.attn, "logit_cap", 0) in (0, 0.0, None)
        and (not sliding or attn.attn.sliding_window_size + 1 == WINDOW)
        and sliding == attn.use_rope  # the kernel's two layer kinds: sliding + RoPE, full + no RoPE
    ):
        return None
    theta = 0.0
    if attn.use_rope:
        rope = attn.rotary_emb
        if rope is None or getattr(rope, "is_neox_style", True) or getattr(rope, "rotary_dim", HEAD_DIM) != HEAD_DIM:
            return None
        theta = float(rope.base)
    return (WINDOW if sliding else 0, attn.attn.layer_id, theta, float(attn.scaling))


def _backend_ok(backend) -> bool:
    ok = getattr(backend, "_okc_attn_ok", None)
    if ok is None:
        from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

        translator = getattr(backend, "kv_index_translator", None)
        ok = (
            type(backend) is FlashAttentionBackend
            and not getattr(backend, "is_draft_runner", True)
            and (getattr(backend, "topk", 0) or 0) <= 1
            and backend.page_size == 1
            and not backend.use_mla
            and not getattr(backend, "kv_cache_is_mxfp8", False)
            and not getattr(backend, "fa_skip_kv_cache", False)
            and getattr(backend, "speculative_num_draft_tokens", None) == Q_LEN
            and (translator is None or not getattr(translator, "is_translating", False))
            and getattr(backend, "_kv_shard_pool", None) is None
            and getattr(backend, "local_attn_builder", None) is None
            and backend.kv_cache_dtype == torch.float8_e4m3fn
        )
        backend._okc_attn_ok = ok
    return ok


def begin_forward(forward_batch) -> None:
    """Once per model forward (also while a CUDA graph is captured, so the op is recorded): the block's start
    position per request, int32, as the kernel reads it."""
    if _RT is None:
        return
    forward_batch._okc_attn_seq = None
    if not forward_batch.forward_mode.is_target_verify():
        return
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if not _backend_ok(backend):
        return
    md = getattr(backend, "forward_metadata", None)
    cs = getattr(md, "cache_seqlens_int32", None)
    if cs is None or cs.dtype != torch.int32 or cs.dim() != 1 or cs.shape[0] != forward_batch.batch_size:
        return
    forward_batch._okc_attn_seq = cs - Q_LEN


def try_forward(attn, qkv: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The o_proj input [T, 1024] for a verify batch, or None to run the stock path."""
    spec = getattr(attn, "_okc_attn_spec", None)
    if spec is None or _RT is None:
        return None
    seq = getattr(forward_batch, "_okc_attn_seq", None)
    if seq is None or not forward_batch.forward_mode.is_target_verify():
        return None
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

    backend = get_attn_backend()
    md = getattr(backend, "forward_metadata", None)
    B = forward_batch.batch_size
    if (
        md is None
        or not _backend_ok(backend)
        or getattr(md, "swa_spec_metadata", None) is not None
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
        or getattr(forward_batch, "dcp_kv_mask", None) is not None
        or is_cp_active(forward_batch)
        or not 1 <= B <= MAX_BATCH
        or qkv.dim() != 2
        or qkv.shape[0] != B * Q_LEN
        or qkv.shape[1] != QKV_WIDTH
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or attn.attn.k_scale is not None
        or attn.attn.v_scale is not None
    ):
        return None
    window, layer_id, theta, scale = spec
    if window and backend.use_sliding_window_kv_pool:
        page_table, cache_loc = md.swa_page_table, md.swa_out_cache_loc
    else:
        page_table, cache_loc = md.page_table, forward_batch.out_cache_loc
    if (
        page_table is None
        or cache_loc is None
        or page_table.dtype != torch.int32
        or page_table.dim() != 2
        or page_table.shape[0] != B
        or not page_table.is_contiguous()
        or cache_loc.dtype != torch.int64
        or cache_loc.numel() != B * Q_LEN
        or not cache_loc.is_contiguous()
    ):
        return None
    k_buf, v_buf = get_token_to_kv_pool().get_kv_buffer(layer_id)
    if (
        k_buf.dtype != torch.float8_e4m3fn
        or v_buf.dtype != torch.float8_e4m3fn
        or not k_buf.is_contiguous()
        or not v_buf.is_contiguous()
        or k_buf.numel() % (KV_HEADS * HEAD_DIM)
        or k_buf.numel() != v_buf.numel()
    ):
        return None
    k_cache = k_buf.view(-1, 1, KV_HEADS, HEAD_DIM)
    v_cache = v_buf.view(-1, 1, KV_HEADS, HEAD_DIM)
    return _RT.launch(qkv, seq, cache_loc, k_cache, v_cache, page_table, B, window, theta, scale)
