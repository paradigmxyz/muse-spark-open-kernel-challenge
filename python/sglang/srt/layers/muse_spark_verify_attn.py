# Derived from muse_attention_decode.py (https://github.com/vjeux/okc-2026 @ f35a41ee1c13e316dabbf772830d47b23b453393,
# author: vjeux), licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified: verify blocks only, integration with SGLang. Redistributed under the same license.
"""Dispatch for the Muse Spark verify-block attention kernel: decides per layer whether it can run, else the stock path runs.

SGLANG_MUSE_SPARK_VERIFY_ATTENTION=0 turns it off. At startup it builds the kernel and checks it against a reference that rounds as stock does (K/V cache bytes and
output), eagerly and as a replayed CUDA graph;
any failure leaves every call on stock.
"""
import logging
import time

import torch

from sglang.kernels.ops.attention.muse_spark_verify import (
    HEAD_DIM,
    MAX_BATCH,
    Q_LEN,
    WORKSPACE_MAX_ROWS,
    check_error,
    load_module,
    muse_spark_verify_attention,
    reserve_workspace,
    rope_inv_freq,
    supported_gpu,
    unsupported_reason,
)
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_context import get_attn_backend

logger = logging.getLogger(__name__)

REF_CHUNK_KEYS = 16384         # streaming online-softmax key tile (<24 MiB peak VRAM even at 1M ctx)

RMS_EPS = 1e-5

FP8_E4M3 = torch.float8_e4m3fn



def _rms(x, eps=RMS_EPS):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)



def _rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = rope_inv_freq(theta, x.device, d // 2)
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)



def _bf16(x):
    return x.to(torch.bfloat16).float()


def _fp32_exact_ref(data, t0=None, deadline=None, stock_rounding=False):
    """Exact streamed FP32 reference (unrounded FP32 Q vs FP8-rounded Q, plus expected KV cache writes).
    stock_rounding: Q and K round to bf16 after the norm and after rope, as stock's FusedQKNorm does, so the FP8 Q and
    the expected K-cache writes are stock's own."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    group = hq // hkv
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    rnd = _bf16 if stock_rounding else (lambda x: x)
    qf = rnd(_rms(q_in.reshape(batch, length, hq, d)))
    kf = rnd(_rms(k_in.reshape(batch, length, hkv, d)))
    if cfg["rope_theta"]:
        qf = rnd(_rope(qf, pos, cfg["rope_theta"]))
        kf = rnd(_rope(kf, pos, cfg["rope_theta"]))
    # FP8 rounds the unit-RMS query before qk_scale_factor (reference.py:312), straight from the unit-RMS values: a
    # (x * s) / s round trip in fp32 can tip a round-to-nearest-even tie.
    q8 = qf.to(FP8_E4M3).float() * cfg["qk_scale_factor"]
    qf = qf * cfg["qk_scale_factor"]
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    ref_k_deq = (kf / k_scale).to(FP8_E4M3).float() * k_scale
    ref_v_deq = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(FP8_E4M3).float() * v_scale
    table = data["page_table"].long()
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    out32 = torch.empty((batch, length, hq, d), dtype=torch.float32, device=qf.device)
    out8 = torch.empty((batch, length, hq, d), dtype=torch.float32, device=qf.device)
    for b in range(batch):
        max_t = int(pos[b].max().item()) + 1
        min_t = max(0, int(pos[b].min().item()) - cfg["window"] + 1) if cfg["window"] else 0
        qb32 = qf[b].view(length, hkv, group, d)
        qb8 = q8[b].view(length, hkv, group, d)
        m32 = torch.full((length, hkv, group, 1), float("-inf"), dtype=torch.float32, device=qf.device)
        l32 = torch.zeros((length, hkv, group, 1), dtype=torch.float32, device=qf.device)
        a32 = torch.zeros((length, hkv, group, d), dtype=torch.float32, device=qf.device)
        m8 = torch.full((length, hkv, group, 1), float("-inf"), dtype=torch.float32, device=qf.device)
        l8 = torch.zeros((length, hkv, group, 1), dtype=torch.float32, device=qf.device)
        a8 = torch.zeros((length, hkv, group, d), dtype=torch.float32, device=qf.device)
        for s0 in range(min_t, max_t, REF_CHUNK_KEYS):
            if deadline is not None and t0 is not None and (time.perf_counter() - t0) >= deadline:
                return None
            s1 = min(max_t, s0 + REF_CHUNK_KEYS)
            t = torch.arange(s0, s1, device=qf.device)
            rows = table[b, t // page].clamp(min=0) * page + (t % page)
            keys = k_cache[rows].float() * k_scale
            vals = v_cache[rows].float() * v_scale
            vis = t[None, :] <= pos[b][:, None]
            if cfg["window"]:
                vis &= t[None, :] > (pos[b][:, None] - cfg["window"])
            mask = ~vis[:, None, None, :]
            for qb, m, l_sum, acc in ((qb32, m32, l32, a32), (qb8, m8, l8, a8)):
                scores = (torch.einsum("lkgd,skd->lkgs", qb, keys) * cfg["sm_scale"]).masked_fill(mask, float("-inf"))
                chunk_m = scores.amax(dim=-1, keepdim=True)
                new_m = torch.maximum(m, chunk_m)
                safe_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
                alpha = torch.exp(torch.where(torch.isfinite(m), m - safe_m, torch.full_like(m, float("-inf"))))
                p = torch.exp(scores - safe_m)
                acc.mul_(alpha).add_(torch.einsum("lkgs,skd->lkgd", p, vals))
                l_sum.mul_(alpha).add_(p.sum(dim=-1, keepdim=True))
                m.copy_(new_m)
        out32[b] = (a32 / l32.clamp(min=1e-30)).reshape(length, hq, d)
        out8[b] = (a8 / l8.clamp(min=1e-30)).reshape(length, hq, d)
    g = torch.sigmoid(gate.float()).view(batch, length, hq, d)
    ref32 = (_rms(out32) * g).reshape(batch, length, hq * d)
    ref8 = (_rms(out8) * g).reshape(batch, length, hq * d)
    return ref32, ref8, ref_k_deq, ref_v_deq



def _rel_and_worst_row(cand_f, ref_f):
    """Relative L2 and worst-row relative L2 (near-zero rows floored at 0.1 * mean row norm)."""
    diff = cand_f - ref_f
    r_norm = torch.linalg.vector_norm(ref_f).clamp(min=1e-6)
    rel_l2 = float((torch.linalg.vector_norm(diff) / r_norm).item())
    row_diff = torch.linalg.vector_norm(diff, dim=-1)
    row_ref = torch.linalg.vector_norm(ref_f, dim=-1)
    floor = 0.1 * row_ref.mean()
    worst_row = float((row_diff / torch.maximum(row_ref, floor).clamp(min=1e-6)).max().item())
    return rel_l2, worst_row



_READY = False

_TRIED = False

_SEQ, _ONE, _WHY = {}, {}, {}

_ST_CASES = (  # B, window, seq_lens of the first requests (the rest repeat the last); short ones under a full-width table
    (1, 0, (40,)), (1, 2048, (3000,)), (4, 2048, (3000, 1, 2055, 64)), (2, 0, (5000, 1)),
    (16, 0, (4000, 1, 700)), (16, 2048, (4000, 1, 2100)), (32, 2048, (2500, 1)), (32, 0, (900, 1)),
)

_ST_PAGES = 131072 + 64  # self-test page table as wide as a 128K context: _plan sizes tiles from the width

_ST_TOL = 0.15  # allowed error against FP32 (L=8 is ~8% off FP32 by design: FP8 queries)

_ST_TOL_STOCK = 0.04  # allowed error against the stock-rounded reference (same FP8 Q and keys as stock; split-K floor ~1e-2)

_ST_BYTES = 0.002  # allowed share of K/V cache bytes that differ from stock's (C1's fp32 rounding: 2.4-4.7%; stock's: ~0)



def _say(msg):
    logger.info(msg)



def _backend_name(backend):
    return f"{type(backend).__name__} fa_impl_ver={getattr(backend, 'fa_impl_ver', None)}"


def _why(key, msg):
    """Each reason a call stays on FA3 prints once, so a patch that never engages shows in the log."""
    if key not in _WHY:
        _WHY[key] = msg
        _say(f"stays on FA3: {msg}")
    return None



def _ones(dev):
    key = str(dev)
    if key not in _ONE:
        _ONE[key] = torch.ones((), dtype=torch.float32, device=dev)
    return _ONE[key]



def _st_input(dev, seed, B, window, lens):
    gen = torch.Generator(device=dev).manual_seed(seed)
    seq = torch.tensor((list(lens) + [lens[-1]] * B)[:B], dtype=torch.int32, device=dev)
    rows = 1 + int((seq + Q_LEN).sum())
    k_f = torch.randn((rows, 2, HEAD_DIM), generator=gen, device=dev)
    v_f = torch.randn((rows, 2, HEAD_DIM), generator=gen, device=dev)
    k_c = k_f.to(FP8_E4M3).view(rows, 1, 2, HEAD_DIM).contiguous()
    v_c = v_f.to(FP8_E4M3).view(rows, 1, 2, HEAD_DIM).contiguous()
    table = torch.zeros((B, _ST_PAGES), dtype=torch.int32, device=dev)  # row 0: SGLang's padding row
    perm = 1 + torch.randperm(rows - 1, generator=gen, device=dev)
    at = 0
    for b in range(B):
        n = int(seq[b]) + Q_LEN
        table[b, :n] = perm[at:at + n].to(torch.int32)
        at += n
    pos = (seq.long()[:, None] + torch.arange(Q_LEN, device=dev)).reshape(-1)
    loc = torch.gather(table.long(), 1, pos.view(B, Q_LEN)).reshape(-1)
    qkv = torch.randn((B * Q_LEN, (2 * 16 + 2 * 2) * HEAD_DIM), generator=gen, device=dev).to(torch.bfloat16)
    cfg = dict(batch=B, q_len=Q_LEN, num_q_heads=16, num_kv_heads=2, head_dim=HEAD_DIM, page_size=1, window=window,
               rope_theta=500000.0 if window else 0.0, qk_scale_factor=5.473, sm_scale=0.125, kv_scale=1.0)
    one = _ones(dev)
    return dict(qkv=qkv, positions=pos, cache_loc=loc, k_cache=k_c, v_cache=v_c, k_scale=one, v_scale=one,
                page_table=table, seq_lens=seq, config=cfg)



def _selftest(dev):
    """Against an FP32 reference, eager and as a replayed CUDA graph, on inputs the fast paths could get wrong: a table as
    wide as the context, requests of one token (graph padding), lengths below the window."""
    for i, (B, window, lens) in enumerate(_ST_CASES):
        data = _st_input(dev, 7100 + i, B, window, lens)
        why = unsupported_reason(data)
        if why:
            raise RuntimeError(f"self-test input refused: {why}")
        out = muse_spark_verify_attention(data)
        # After the launch: the references read the block's own keys back from the cache.
        ref32 = _fp32_exact_ref(data)[0]
        _, ref_st, k_st, v_st = _fp32_exact_ref(data, stock_rounding=True)
        loc = data["cache_loc"]
        kc = data["k_cache"].view(-1, 2, HEAD_DIM)[loc].float() * data["k_scale"]
        vc = data["v_cache"].view(-1, 2, HEAD_DIM)[loc].float() * data["v_scale"]
        kbytes = float((kc != k_st.reshape(kc.shape)).float().mean().item())
        vbytes = float((vc != v_st.reshape(vc.shape)).float().mean().item())
        rel, worst = _rel_and_worst_row(out.float().view(B * Q_LEN, -1), ref32.view(B * Q_LEN, -1))
        rel_s, worst_s = _rel_and_worst_row(out.float().view(B * Q_LEN, -1), ref_st.view(B * Q_LEN, -1))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = muse_spark_verify_attention(data)
        g.replay()
        rel_g, worst_g = _rel_and_worst_row(out_g.float().view(B * Q_LEN, -1), ref32.view(B * Q_LEN, -1))
        rel_sg, worst_sg = _rel_and_worst_row(out_g.float().view(B * Q_LEN, -1), ref_st.view(B * Q_LEN, -1))
        del g
        bad = check_error()
        _say(f"selftest B={B} window={window} vs stock rounding: kbytes={kbytes:.2e} vbytes={vbytes:.2e} "
             f"rel={rel_s:.2e}/{rel_sg:.2e} worst={worst_s:.2e}/{worst_sg:.2e}; vs FP32: rel={rel:.2e}/{rel_g:.2e} "
             f"worst={worst:.2e}/{worst_g:.2e}")
        if (bad or not max(kbytes, vbytes) <= _ST_BYTES
                or not max(rel_s, rel_sg) <= _ST_TOL_STOCK or not max(worst_s, worst_sg) <= 5 * _ST_TOL_STOCK
                or not max(rel, rel_g) <= _ST_TOL or not max(worst, worst_g) <= 5 * _ST_TOL):
            raise RuntimeError(f"self-test B={B} window={window} kbytes {kbytes} vbytes {vbytes} rel_stock {rel_s} {rel_sg} "
                               f"worst_stock {worst_s} {worst_sg} rel {rel} {rel_g} worst {worst} {worst_g} err {bad}")



def prepare():
    """Build and self-test once per process, after the weights are in. Any failure leaves every call on FA3."""
    global _READY, _TRIED
    if not envs.SGLANG_MUSE_SPARK_VERIFY_ATTENTION.get() or _READY or _TRIED:
        return
    if not supported_gpu():
        _say("off: needs Hopper")
        return
    try:
        from sglang.srt.speculative.ragged_verify import read_ragged_verify_mode

        mode = read_ragged_verify_mode().value
        if mode != "static":
            _say(f"off: ragged verify mode {mode}")  # the kernel has one q_len
            return
        t0 = time.perf_counter()
        dev = torch.device("cuda", torch.cuda.current_device())
        load_module()
        _TRIED = True
        reserve_workspace(WORKSPACE_MAX_ROWS, dev)
        _selftest(dev)
        _READY = True
        _say(f"ready in {time.perf_counter() - t0:.1f} s")
    except Exception as ex:  # a failed build or self-test must never reach traffic
        _READY = False
        _say(f"off: {ex!r}")



def _layer_config(attn, backend, B):
    window = attn.attn.sliding_window_size
    window = window + 1 if window is not None and window > -1 else 0
    theta = float(attn.rotary_emb.base) if attn.rotary_emb is not None else 0.0
    return dict(batch=B, q_len=Q_LEN, num_q_heads=attn.num_heads, num_kv_heads=attn.num_kv_heads, head_dim=attn.head_dim,
                page_size=backend.page_size, window=window, rope_theta=theta, qk_scale_factor=1.0,
                sm_scale=float(attn.scaling), kv_scale=1.0)  # the 5.473 query factor is already in attn.scaling



def forward(attn, qkv, fb, positions=None):
    """gated_attention on our kernel, or None = run stock. Any exception here stays on stock: this path never raises into a forward."""
    try:
        return _forward(attn, qkv, fb)  # positions are derived in the kernel as seq_lens + j
    except Exception as ex:
        return _why("exc", repr(ex))



_ROW2 = {"fb": None, "at": 999, "loc": {}}
ROW2_LABEL = "row2"


class Row2GraphVariants:
    """Verify graphs without and with the second-block launch (SGLANG_DFLASH_COPY_LONG)."""

    capture_labels = ("row2_off", ROW2_LABEL)

    def select(self, forward_batch):
        return ROW2_LABEL if getattr(forward_batch.spec_info, "row2", False) else "row2_off"


def row2_variants():
    """The two verify graphs, or None while the fused attention is off. Stock attention stores every row's K/V before
    any row attends, so one graph serves both blocks there; and a backend that keeps its verify state per batch size
    (flashinfer's wrappers) would leave the first of two graphs of a size reading a stale plan."""
    return Row2GraphVariants() if _READY else None


def _row2_mask(dev):
    key = "m" + str(dev)
    if key not in _SEQ:
        _SEQ[key] = torch.zeros(MAX_BATCH, dtype=torch.int32, device=dev)
    return _SEQ[key]


def row2_arm(fb, n, live):
    """Rows n.. of verify batch fb are second blocks of copy rows: 2 = live (reads its request's first block), 1 = unused."""
    mask = _row2_mask(live.device)
    mask.zero_()
    mask[n : n + live.numel()] = live.to(torch.int32) + 1
    _ROW2["fb"] = fb


def _row2_launch(data, B, T, lid):
    """Two launches: the first blocks, then the second blocks, which read the K/V the first launch has just stored.
    A row sits out the other launch at length 1 with the sink slot (id 0) as its store, like a padded row."""
    dev = data["qkv"].device
    for name in ("a", "b"):
        if name + str(dev) not in _SEQ:
            _SEQ[name + str(dev)] = torch.ones(MAX_BATCH, dtype=torch.int32, device=dev)
    mask, seq, rows, lm = _row2_mask(dev)[:B], data["seq_lens"], data["cache_loc"], _ROW2["loc"]
    seq_a, seq_b = _SEQ["a" + str(dev)][:B], _SEQ["b" + str(dev)][:B]
    if lid <= _ROW2["at"]:  # rider_gate: ok graph
        lm.clear()
        _ROW2["m"] = second, live = mask > 0, mask == 2
        seq_a.copy_(torch.where(second, 1, seq))
        seq_b.copy_(torch.where(live, seq, 1))
    second, live = _ROW2["m"]
    _ROW2["at"], p = lid, rows.data_ptr()
    if p not in lm:
        rows2 = rows.view(B, -1)
        lm[p] = (torch.where(second.view(B, 1), 0, rows2).view_as(rows), torch.where(live.view(B, 1), rows2, 0).view_as(rows))
    loc_a, loc_b = lm[p]
    one = muse_spark_verify_attention(dict(data, seq_lens=seq_a, cache_loc=loc_a))
    # seq_b + 0 is a plain launch between the two: the second (a PDL launch) can't start before the first's K/V stores land
    two = muse_spark_verify_attention(dict(data, seq_lens=seq_b + 0, cache_loc=loc_b))
    return torch.where(live.view(B, 1, 1), two, one).view(T, -1)


def _forward(attn, qkv, fb):
    """QK norm, RoPE, FP8 KV store, attention, norm and gate. None = run stock."""
    if not _READY or not fb.forward_mode.is_target_verify():
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor.runner_utils.capture_mode import get_capture_attention_variant

    backend = get_attn_backend()
    if not isinstance(backend, FlashAttentionBackend) or backend.fa_impl_ver != 3:
        return _why("backend", f"backend {_backend_name(backend)}")
    if backend.use_mla or backend.topk > 1 or backend.local_attn_builder is not None or backend.fa_skip_kv_cache or backend.is_prefill_aware_swa:
        return _why("mode", "mla, topk, local attention, skip-kv or prefill-aware swa")
    spec = fb.spec_info
    if spec is not None and getattr(spec, "ragged_verify_layout", None) is not None:
        return _why("ragged", "ragged verify")
    if fb.dcp_kv_mask is not None or is_cp_active(fb):
        return _why("cp", "cp or dcp")
    T = qkv.shape[0]
    B = T // Q_LEN
    md = backend.forward_metadata
    if T % Q_LEN or md.max_seq_len_q != Q_LEN or md.cache_seqlens_int32.numel() != B or B > MAX_BATCH:
        return _why("tokens", f"T={T} q={md.max_seq_len_q} lens={md.cache_seqlens_int32.numel()}")
    dev = qkv.device
    key = str(dev)
    if key not in _SEQ:
        _SEQ[key] = torch.zeros(MAX_BATCH, dtype=torch.int32, device=dev)
    seq = _SEQ[key][:B]
    if attn.layer_idx == 0:  # once a step, recorded in the graph: FA3's lengths minus the block
        _ROW2["at"] = 999
        torch.sub(md.cache_seqlens_int32, Q_LEN, out=seq)
    if attn.attn.k_scale is not None or attn.attn.v_scale is not None:
        return _why("scale", "kv scales")
    if not attn.use_qk_norm or not attn.use_o_gate or not attn.use_o_norm:
        return _why("form", "another norm form")
    if abs(float(attn.norm_eps) - RMS_EPS) > 1e-9:
        return _why("eps", f"norm eps {attn.norm_eps}")  # literal in the kernel
    is_swa = attn.attn.sliding_window_size is not None and attn.attn.sliding_window_size > -1
    if is_swa and md.swa_spec_metadata is not None:
        return _why("swaspec", "swa spec metadata")
    table, loc = md.page_table, KVWriteLoc.for_layer(fb, attn.attn, swa_loc=md.swa_out_cache_loc)
    if backend.use_sliding_window_kv_pool:
        if is_swa and (md.swa_page_table is None or loc.swa_loc is None):
            return _why("swa", "no swa table")
        table = md.swa_page_table if is_swa else table
        rows = loc.swa_loc if is_swa else (loc.full_loc if loc.full_loc is not None else loc.loc)
    else:
        rows = loc.loc
    k_cache, v_cache = backend.get_paged_mha_kv_cache(attn.attn)
    one = _ones(dev)
    data = dict(qkv=qkv, cache_loc=rows, k_cache=k_cache, v_cache=v_cache, k_scale=one, v_scale=one, page_table=table,
                seq_lens=seq, config=_layer_config(attn, backend, B))
    why = unsupported_reason(data)
    if why:
        return _why("fits" + why[:12], why)
    if _ROW2["fb"] is fb or get_capture_attention_variant() == ROW2_LABEL:
        return _row2_launch(data, B, T, attn.layer_idx)
    return muse_spark_verify_attention(data).view(T, -1)
