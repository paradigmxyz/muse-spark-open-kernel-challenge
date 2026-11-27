"""Glue between MuseSpark1xAttention.forward and the public fused decode / verify attention kernel (sm_90).

Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0;
submitted by alygg77 under the Apache License 2.0 with this notice retained (the kernel is in kernels/jit/csrc/muse_spark/
attention_decode_sm90.cuh, see its header). The reference math in ``_reference`` follows that file's torch fallback.

SGLANG_MUSE_SPARK_SM90_ATTN (default off). When on, ``prepare_model`` (from muse_spark_sm90_kernels, before KV sizing and capture)
compiles the kernel, runs a GPU self test against a torch reference (both q_lens, sliding and full, batches 1..32, plus a graph
capture / replay on fresh inputs and a workspace-clean check), takes the MIN verdict over the TP ranks, and only then marks the
attention layers. ``attention`` returns None for anything it does not cover and the stock FA3 path runs, so every fallback is
decided per call from shapes and Python state only (it is baked into a CUDA graph at capture, like the stock path).

Where it takes over: decode (q_len 1) and TARGET_VERIFY (q_len = draft tokens, 8) of the FA3 backend with topk 1 and an FP8
cache. Prefill, draft-extend, ragged verify, CP and DCP stay on FA3.
"""

from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.attention import muse_spark_attention_sm90 as attn_pub
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_sm90_kernels as sm90

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn
HQ, HKV, HD = 16, 2, 64  # per rank under TP8; the kernel supports exactly this head layout (and any hq = 8 hkv)
EPS = attn_pub.RMS_EPS

# seq_lens = cache_seqlens - q_len: one subtraction per forward into a PERSISTENT buffer, shared by all 62 layers. It must be
# recomputed by the first layer of EVERY forward, including each warmup run and the capture run of one CUDA graph: they all
# reuse one metadata object (the per-bs static metadata), so keying a cache on that object alone would let the capture run
# reuse the warmup's eager result, record no subtraction node, and replay a frozen seq_lens (garbage attention).
_seq_bufs: Dict[Tuple[int, torch.device], torch.Tensor] = {}
_seq_md: Optional[object] = None
_seq_q = 0
_seq_fresh = True
_last_layer = -1
_first_use: set = set()
_counts: Dict[str, int] = {}


def _count(reason: str) -> None:
    n = _counts.get(reason, 0)
    _counts[reason] = n + 1
    if n == 0 and reason == "fired":
        logger.info("Muse Spark sm90 attention: first call served by the sm90 kernel")
    elif n == 0 and reason != "mode":  # a silent fallback is a failed check: make the first one of each kind visible
        logger.warning("Muse Spark sm90 attention: first fallback to FA3, reason=%s", reason)


def _note_layer(layer_idx: int) -> None:
    """Layers run in increasing order inside one forward: a layer index that does not increase starts a new forward."""
    global _last_layer, _seq_fresh
    if layer_idx <= _last_layer:
        _seq_fresh = True
    _last_layer = layer_idx


def counts() -> Dict[str, int]:
    return dict(_counts)


def _qlens() -> frozenset:
    picked = frozenset(int(p) for p in envs.SGLANG_MUSE_SPARK_SM90_ATTN_QLENS.get().split(",") if p.strip())
    return picked or frozenset(attn_pub.SUPPORTED_Q_LENS)


# ----------------------------------------------------------------------------- dispatch


def attention(module, qkv: torch.Tensor, forward_batch: "ForwardBatch") -> Optional[torch.Tensor]:
    """BF16 [tokens, 1024] = rmsnorm(attention) * sigmoid(gate), K / V of the step written to the cache; or None (stock path)."""
    cfg = module._sm90_attn_cfg
    if cfg is None:
        return None
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend

    _note_layer(module.layer_idx)
    backend = get_attn_backend()
    mode = forward_batch.forward_mode
    if not isinstance(backend, FlashAttentionBackend):
        _count("backend")
        return None
    if mode.is_decode():
        q_len = 1
    elif mode.is_target_verify() and backend.topk <= 1:
        q_len = backend.speculative_num_draft_tokens
    else:
        _count("mode")
        return None
    md = backend.forward_metadata
    layer = module.attn
    if (
        q_len not in _qlens()
        or md.swa_spec_metadata is not None
        or forward_batch.dcp_kv_mask is not None
        or is_cp_active(forward_batch)
        or backend.is_prefill_aware_swa  # decode would read pa_swa tables with an unbounded window
        or backend.local_attn_builder is not None
        or backend.kv_index_translator.is_translating
        or backend._kv_shard_pool is not None
        or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
        or layer.k_scale is not None
        or layer.v_scale is not None
    ):
        _count("state")
        return None
    tokens = qkv.shape[0]
    batch = tokens // q_len
    if (
        tokens != batch * q_len
        or batch > attn_pub.MAX_BATCH
        or md.cache_seqlens_int32.shape[0] != batch
        or md.cache_seqlens_int32.dtype != torch.int32
        or qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or qkv.shape[1] != (2 * HQ + 2 * HKV) * HD
    ):
        _count("shape")
        return None
    swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    use_swa_tables = swa and backend.use_sliding_window_kv_pool and md.swa_page_table is not None
    page_table = md.swa_page_table if use_swa_tables else md.page_table
    cache_loc = (md.swa_out_cache_loc if swa and backend.use_sliding_window_kv_pool else forward_batch.out_cache_loc)
    if swa and backend.use_sliding_window_kv_pool and not use_swa_tables:
        _count("swa_table")
        return None
    if (
        cache_loc is None
        or cache_loc.dtype != torch.int64
        or cache_loc.shape[0] < tokens
        or page_table.dtype != torch.int32
        or not page_table.is_contiguous()
        or page_table.shape[0] != batch
    ):
        _count("tables")
        return None
    k_cache, v_cache = backend.get_paged_mha_kv_cache(layer)
    if k_cache.dtype != FP8 or not k_cache.is_contiguous() or not v_cache.is_contiguous() or k_cache.shape[2:] != (HKV, HD):
        _count("kv_layout")
        return None
    page_size = k_cache.shape[1]
    seq_lens = _seq_lens(md, q_len, batch, qkv.device)
    if seq_lens is None:
        _count("seq_buf")
        return None
    key = (q_len, batch, swa)
    if key not in _first_use:
        _first_use.add(key)
        logger.info("Muse Spark sm90 attention: first use q_len=%d batch=%d sliding=%s page_size=%d", q_len, batch, swa, page_size)
        if envs.SGLANG_MUSE_SPARK_SM90_ATTN_VALIDATE.get() and not torch.cuda.is_current_stream_capturing():
            _validate_positions(forward_batch, md, q_len, batch)
    out = attn_pub.run(
        qkv,
        seq_lens,
        cache_loc[:tokens],
        k_cache.view(torch.uint8).view(-1, HKV * HD),
        v_cache.view(torch.uint8).view(-1, HKV * HD),
        page_table,
        batch=batch,
        q_len=q_len,
        window=cfg.window,
        rope_theta=cfg.theta,
        scale=layer.scaling,
        page_size=page_size,
        hq=HQ,
        hkv=HKV,
    )
    if out is None:
        _count("workspace")
        return None
    _count("fired")
    return out


def _reset_seq_state() -> None:
    global _seq_md, _seq_q, _seq_fresh, _last_layer
    _seq_md, _seq_q, _seq_fresh, _last_layer = None, 0, True, -1


def _seq_lens(md, q_len: int, batch: int, device: torch.device) -> Optional[torch.Tensor]:
    global _seq_md, _seq_q, _seq_fresh
    buf = _seq_bufs.get((q_len, device))
    if buf is None:
        return None
    out = buf[:batch]
    if _seq_fresh or _seq_md is not md or _seq_q != q_len:
        torch.sub(md.cache_seqlens_int32, q_len, out=out)
        _seq_md, _seq_q, _seq_fresh = md, q_len, False
    return out


def _validate_positions(forward_batch, md, q_len: int, batch: int) -> None:
    """Eager-only: the kernel derives each token's position as seq_len + j; SGLang's positions must agree."""
    pos = forward_batch.positions[: batch * q_len].view(batch, q_len)
    expect = (md.cache_seqlens_int32 - q_len).view(batch, 1).to(pos.dtype) + torch.arange(q_len, device=pos.device).view(1, q_len)
    bad = int((pos != expect).sum())
    log = logger.error if bad else logger.info
    log("Muse Spark sm90 attention: positions vs seq_len + j mismatches: %d of %d (q_len=%d)", bad, pos.numel(), q_len)


# ----------------------------------------------------------------------------- load-time preparation


class LayerCfg(tuple):
    """(window, theta) of one attention layer; window 0 = full attention, theta 0 = no RoPE."""

    __slots__ = ()

    def __new__(cls, window: int, theta: float):
        return tuple.__new__(cls, (window, theta))

    window = property(lambda self: self[0])
    theta = property(lambda self: self[1])


def _layer_cfg(module) -> Optional[LayerCfg]:
    layer = module.attn
    if (
        module.num_heads != HQ
        or module.num_kv_heads != HKV
        or module.head_dim != HD
        or module.norm_eps != EPS
        or not module.use_qk_norm
        or not module.use_o_gate
        or not module.use_o_norm
    ):
        return None
    window = layer.sliding_window_size + 1 if layer.sliding_window_size is not None and layer.sliding_window_size > -1 else 0
    theta = float(module.rotary_emb.base) if module.rotary_emb is not None else 0.0
    if bool(window) != bool(theta):
        return None  # the kernel's two layer kinds are sliding + RoPE and full + no RoPE (Muse Spark's layers)
    return LayerCfg(window, theta)


def prepare_model(model: torch.nn.Module) -> None:
    from sglang.srt.models.muse_spark import MuseSpark1xAttention

    # Rank-independent conditions only before the collective below (the switch, the GPU generation).
    if not (envs.SGLANG_MUSE_SPARK_SM90_ATTN.get() and sm90.sm90()):
        return
    device = torch.device("cuda", torch.cuda.current_device())
    mods = [m for m in model.modules() if isinstance(m, MuseSpark1xAttention)]
    cfgs: List[Optional[LayerCfg]] = [_layer_cfg(m) for m in mods]
    ok = bool(mods) and all(c is not None for c in cfgs)
    if not ok:
        logger.error("Muse Spark sm90 attention: unsupported attention layout (%d layers), keeping FA3", len(mods))
    else:
        thetas = sorted({c.theta for c in cfgs})
        scales = sorted({float(m.attn.scaling) for m in mods})
        try:
            attn_pub.build_module()
            attn_pub.prepare(device, thetas=tuple(thetas))
            attn_pub.set_guard(envs.SGLANG_MUSE_SPARK_SM90_ATTN_GUARD.get())
            for q in attn_pub.SUPPORTED_Q_LENS:  # persistent, allocated outside any capture
                _seq_bufs[(q, device)] = torch.zeros(attn_pub.MAX_BATCH, dtype=torch.int32, device=device)
            ok = _self_test(device, thetas[-1], scales[0])
            _reset_seq_state()
        except Exception:
            logger.exception("Muse Spark sm90 attention: build / self test failed")
            ok = False
    agreed = sm90.all_ranks_ok(ok, device)
    if agreed:
        kinds = envs.SGLANG_MUSE_SPARK_SM90_ATTN_LAYERS.get().strip() or "all"
        picked = 0
        for m, c in zip(mods, cfgs):
            take = kinds == "all" or (kinds == "sliding" and c.window) or (kinds == "full" and not c.window)
            m._sm90_attn_cfg = c if take else None
            picked += bool(take)
        logger.info("Muse Spark sm90 attention: ON for %d of %d layers (%s), q_lens %s, guard %s", picked, len(mods), kinds, sorted(_qlens()),
                    "on" if attn_pub._guard else "off")  # fmt: skip
    else:
        for m in mods:
            m._sm90_attn_cfg = None
        logger.error("Muse Spark sm90 attention: OFF (local verdict %s, every rank must agree); FA3 stays", ok)


# ----------------------------------------------------------------------------- self test

# (batch, q_len, sliding, context tokens): both layer kinds, both query lengths, batches 1 .. 32.
_CASES = [
    (1, 8, True, 3000), (1, 8, False, 5000), (3, 8, False, 4000), (5, 8, True, 3000), (16, 8, True, 3000), (16, 8, False, 3000),
    (32, 8, True, 2600), (32, 8, False, 2500), (1, 1, True, 3000), (1, 1, False, 5000), (4, 1, False, 4000), (16, 1, False, 3000),
    (32, 1, True, 2600),
]  # fmt: skip


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def _rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
    ang = pos.float()[..., None] * inv
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _reference(qkv, seq_lens, cache_loc, kc, vc, page_table, window, theta, scale, round_q):
    """FP32 reference of the layer's attention (page size 1). Writes the quantized new K / V into kc / vc (FP8 [rows, HKV, HD])."""
    batch = seq_lens.shape[0]
    q_len = qkv.shape[0] // batch
    q, k, v, gate = qkv.float().split([HQ * HD, HKV * HD, HKV * HD, HQ * HD], -1)
    pos = seq_lens.view(batch, 1) + torch.arange(q_len, device=qkv.device).view(1, q_len)
    q, k = _rms(q.view(batch, q_len, HQ, HD)), _rms(k.view(batch, q_len, HKV, HD))
    if theta:
        q, k = _rope(q, pos, theta), _rope(k, pos, theta)
    k8, v8 = k.to(FP8), v.view(batch, q_len, HKV, HD).to(FP8)
    kc[cache_loc.view(-1)] = k8.view(-1, HKV, HD)
    vc[cache_loc.view(-1)] = v8.view(-1, HKV, HD)
    if round_q:
        q = q.to(FP8).float()
    out = torch.empty(batch, q_len, HQ, HD, device=qkv.device)
    for b in range(batch):
        n = int(seq_lens[b]) + q_len
        slots = page_table[b, :n].long()
        keys, vals = kc[slots].float(), vc[slots].float()
        t = torch.arange(n, device=qkv.device)
        vis = t[None, :] <= pos[b][:, None]
        if window:
            vis &= t[None, :] > pos[b][:, None] - window
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(q_len, HKV, HQ // HKV, HD), keys) * scale
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(q_len, HQ, HD)
    out = _rms(out) * torch.sigmoid(gate).view(batch, q_len, HQ, HD)
    return out.reshape(batch * q_len, HQ * HD), k8.view(-1, HKV, HD), v8.view(-1, HKV, HD)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _make_case(batch, q_len, ctx, device, gen):
    seq = torch.randint(ctx // 2, ctx, (batch,), device=device, generator=gen, dtype=torch.int32)
    seq[0] = ctx - 1
    n_max = int(seq.max()) + q_len
    rows = batch * n_max + 8
    perm = (torch.randperm(rows - 1, device=device, generator=gen) + 1)[: batch * n_max].view(batch, n_max)
    page_table = torch.zeros(batch, n_max + 16, dtype=torch.int32, device=device)
    page_table[:, :n_max] = perm.to(torch.int32)
    idx = (seq.long().view(batch, 1) + torch.arange(q_len, device=device).view(1, q_len))
    cache_loc = torch.gather(page_table.long(), 1, idx).reshape(-1).contiguous()
    kc = torch.randn(rows, HKV, HD, device=device, generator=gen).to(FP8)
    vc = torch.randn(rows, HKV, HD, device=device, generator=gen).to(FP8)
    qkv = torch.randn(batch * q_len, (2 * HQ + 2 * HKV) * HD, device=device, generator=gen).to(torch.bfloat16)
    return seq, page_table, cache_loc, kc, vc, qkv


def _launch(qkv, seq, cache_loc, kc, vc, page_table, batch, q_len, window, theta, scale, inject=0):
    return attn_pub.run(
        qkv, seq, cache_loc, kc.view(torch.uint8).view(-1, HKV * HD), vc.view(torch.uint8).view(-1, HKV * HD), page_table,
        batch=batch, q_len=q_len, window=window, rope_theta=theta, scale=scale, page_size=1, hq=HQ, hkv=HKV, inject=inject,
    )  # fmt: skip


def _self_test(device: torch.device, theta: float, scale: float) -> bool:
    gen = torch.Generator(device=device).manual_seed(1234)
    ok = True
    with torch.no_grad():
        for batch, q_len, sliding, ctx in _CASES:
            window, th = (2048, theta) if sliding else (0, 0.0)
            seq, pt, loc, kc, vc, qkv = _make_case(batch, q_len, ctx, device, gen)
            kc_ref, vc_ref = kc.clone(), vc.clone()
            ref, k8, v8 = _reference(qkv, seq, loc, kc_ref, vc_ref, pt, window, th, scale, round_q=False)
            ref_q8, _, _ = _reference(qkv, seq, loc, kc_ref.clone(), vc_ref.clone(), pt, window, th, scale, round_q=True)
            bound = min(0.15, max(0.03, 2.5 * _rel(ref_q8, ref) + 0.015))
            for rep in range(2):  # the second launch checks that the workspace was left clean
                out = _launch(qkv, seq, loc, kc, vc, pt, batch, q_len, window, th, scale)
                err = _rel(out, ref) if out is not None else 9.0
                new_err = max(_rel(kc[loc], k8), _rel(vc[loc], v8))
                good = out is not None and err <= bound and new_err <= 0.08 and bool(torch.isfinite(out.float()).all())
                if not good:
                    logger.error(
                        "Muse Spark sm90 attention self test FAIL B=%d L=%d sliding=%s rep=%d: err %.4f (bound %.4f), cache err %.4f",
                        batch, q_len, sliding, rep, err, bound, new_err,
                    )  # fmt: skip
                    ok = False
            if device.type == "cuda":
                torch.cuda.synchronize()
            if not attn_pub.workspace_clean(device):
                logger.error("Muse Spark sm90 attention self test: workspace not clean after B=%d L=%d sliding=%s", batch, q_len, sliding)
                ok = False
        ok = _graph_replay_check(device, theta, scale, gen) and ok
        if ok and envs.SGLANG_MUSE_SPARK_SM90_ATTN_FAULT_TEST.get():
            ok = _fault_test(device, theta, scale, gen)
    logger.info("Muse Spark sm90 attention self test %s", "passed" if ok else "FAILED")
    return ok


def _fault_test(device: torch.device, theta: float, scale: float, gen) -> bool:
    """SGLANG_MUSE_SPARK_SM90_ATTN_FAULT_TEST: force the cooperative barrier's timeout (CTA 0 skips its arrival; about 0.1 s of bounded
    waiting) on the plans that have one, and require: NaN in the faulting launch, the fault words set, the guard making every later
    launch (another plan) NaN, and, after ``reset_faults``, the original result back. A plan the launcher made non-cooperative (grid
    not resident) cannot be exercised; if none of the cases is cooperative the test is inconclusive and passes with a warning."""
    prev_guard = attn_pub._guard
    exercised = False
    try:
        for batch, sliding, ctx in ((16, True, 3000), (32, True, 2600)):
            window, th = (2048, theta) if sliding else (0, 0.0)
            seq, pt, loc, kc, vc, qkv = _make_case(batch, 8, ctx, device, gen)
            base = _launch(qkv, seq, loc, kc, vc, pt, batch, 8, window, th, scale)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if base is None or not bool(torch.isfinite(base.float()).all()) or attn_pub.fault_counters(device).any().item():
                logger.error("Muse Spark sm90 attention fault test: healthy launch not clean before injection (B=%d)", batch)
                return False
            bad = _launch(qkv, seq, loc, kc, vc, pt, batch, 8, window, th, scale, inject=1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            hl = attn_pub.fault_counters(device).cpu().tolist()
            if hl[1] == 0:
                continue  # the plan is not cooperative here: nothing waited
            exercised = True
            attn_pub.set_guard(True)
            other = _launch(qkv[:8], seq[:1], loc[:8], kc, vc, pt[:1], 1, 8, window, th, scale)  # another plan
            if device.type == "cuda":
                torch.cuda.synchronize()
            sticky = other is not None and bool(torch.isnan(other.float()).all())
            attn_pub.set_guard(prev_guard)
            attn_pub.reset_faults(device)
            again = _launch(qkv, seq, loc, kc, vc, pt, batch, 8, window, th, scale)
            if device.type == "cuda":
                torch.cuda.synchronize()
            back = again is not None and bool(torch.isfinite(again.float()).all()) and _rel(again, base) <= 2e-3
            good = bool(torch.isnan(bad.float()).any()) and (hl[1] & 3) != 0 and hl[0] >= 1 and sticky and back
            logger.info("Muse Spark sm90 attention fault test B=%d: NaN %s, counters %s, guard sticky %s, recovered %s", batch,
                        bool(torch.isnan(bad.float()).any()), hl, sticky, back)  # fmt: skip
            if not good:
                logger.error("Muse Spark sm90 attention fault test FAILED (B=%d)", batch)
                return False
        if not exercised:
            logger.warning("Muse Spark sm90 attention fault test: no cooperative plan among the cases, inconclusive")
        return True
    finally:
        attn_pub.set_guard(prev_guard)
        attn_pub.reset_faults(device)


def _loc_of(pt: torch.Tensor, seq: torch.Tensor, q_len: int) -> torch.Tensor:
    idx = seq.long().view(-1, 1) + torch.arange(q_len, device=seq.device).view(1, q_len)
    return torch.gather(pt.long(), 1, idx).reshape(-1)


def _graph_replay_check(device: torch.device, theta: float, scale: float, gen) -> bool:
    """Capture two launches with the production seq_lens sequence (two eager warmups, then the capture, on one persistent metadata
    object), replay on fresh inputs AND a changed seq_lens / cache_loc written in place, compare with an eager launch."""
    ok = True
    for batch, sliding in ((16, False), (32, True)):
        window, th = (2048, theta) if sliding else (0, 0.0)
        seq, pt, loc, kc, vc, qkv = _make_case(batch, 8, 3000, device, gen)
        md = types.SimpleNamespace(cache_seqlens_int32=(seq + 8).to(torch.int32))  # like the static per-bs graph metadata

        def forward():  # what two attention layers of one forward do
            outs = []
            for layer_idx in (0, 1):
                _note_layer(layer_idx)
                outs.append(_launch(qkv, _seq_lens(md, 8, batch, device), loc, kc, vc, pt, batch, 8, window, th, scale))
            return outs[-1]

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            forward()
            forward()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = forward()
        for rep in range(2):
            seq_new = (seq - 5 * (rep + 1)).to(torch.int32)
            md.cache_seqlens_int32.copy_(seq_new + 8)
            loc.copy_(_loc_of(pt, seq_new, 8))
            qkv.copy_(torch.randn(qkv.shape, device=device, generator=gen).to(torch.bfloat16))
            graph.replay()
            eager = _launch(qkv, seq_new, loc, kc, vc, pt, batch, 8, window, th, scale)
            if device.type == "cuda":
                torch.cuda.synchronize()
            err = _rel(out_g, eager)
            if not (err <= 2e-3 and bool(torch.isfinite(out_g.float()).all())):
                logger.error("Muse Spark sm90 attention graph replay mismatch B=%d sliding=%s rep=%d: %.5f", batch, sliding, rep, err)
                ok = False
        if not attn_pub.workspace_clean(device):
            logger.error("Muse Spark sm90 attention: workspace dirty after graph replay B=%d", batch)
            ok = False
    return ok
