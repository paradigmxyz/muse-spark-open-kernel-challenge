"""okc verify layer: ``MuseSpark1xDecoderLayer.forward`` on TARGET_VERIFY batches (T = 8 bs <= 256; TP8 / EP8).

The layer is split at stock's collectives:

  qkv -> gated_attention (okc attn_verify, else stock FA3) -> o -> all-reduce (attention TP)
  -> boundary 1 -> side stream (high priority at HI_PRIORITY_TOKENS): router [hi | lo] K-slice GEMM + rsum,
     FusedMuseSparkRouting, okc moe routing ahead  ||  main: pooler (plain launch)
  -> join -> pre-expert norm (okc moe prep) -> experts (okc moe bank, routed ahead; else stock's experts)
  -> all-reduce (TP) -> unpooler (where stock gathers, T <= 8: this rank's column slice + stock's all-gather)
  -> boundary 2.

Components (features.json; each falls back to stock's op when off or unsupported):
- ``layer_verify``: the whole path (module ``layer``); off -> stock ``forward``.
- ``layer_proj``: qkv and pooler on lossless 12-bit weights: RR streaming at the 8- and 16-token shapes, SKC at the
  other buckets up to 32 tokens; SGLang's bf16 dispatch elsewhere and for o / unpooler. RR reads the same grouped
  bank as SKC. The bf16 originals stay for prefill and the fallbacks.
- ``layer_boundary``: both residual boundaries on one fused kernel each, preserving stock's BF16 branch round-trips,
  FP32 stream update and direct reduction of the updated residual's squared magnitude.
- ``layer_router``: the [hi | lo] router as a batched K-slice GEMM plus a fixed-order sum on the side stream.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt import okc
from sglang.srt.okc import moe as okc_moe

HIDDEN, EXPERT, N_EXPERTS, TOPK, VERIFY_LEN = 8192, 4096, 256, 8, 8
SLICE_MAX_TOKENS = 8  # stock's gemm_ag.SMALL_PROJECTION_MAX_TOKENS
# Our boundary kernel (8-CTA clusters up to BOUNDARY_CS8_MAX tokens, 4-CTA above) runs up to BOUNDARY_MAX_TOKENS;
# stock's fused op is faster above that.
BOUNDARY_CS8_MAX, BOUNDARY_MAX_TOKENS = 16, 56
HI_PRIORITY_TOKENS = (32,)  # token counts whose router side stream runs at high priority
SKC_SMEM = 232448 - 1024

# Bank layout per weight (row tiles per cluster group, cluster size along K); RR addresses these same units.
PACK = {"qkv": (6, 8), "pooler": (4, 2)}
# SKC plans by (weight, tokens): (warps per tile along K, ring stages, chunks per stage).
PLANS = {
    ("qkv", 8): (1, 3, 1), ("qkv", 16): (1, 3, 1), ("qkv", 24): (1, 3, 1), ("qkv", 32): (1, 3, 1),
    ("pooler", 8): (2, 6, 2), ("pooler", 16): (1, 6, 2), ("pooler", 24): (2, 6, 2), ("pooler", 32): (2, 6, 2),
}
# RR plans by (weight, tokens): (kernel variant, (R, WK, MT, S, NCH)). The SKC plans above remain the fallback if an
# RR escape block does not fit in shared memory.
RR_PLANS = {
    ("qkv", 8): (0, (1, 8, 1, 1, 16)),
    ("qkv", 16): (1, (2, 2, 1, 8, 8)),
    ("pooler", 8): (2, (1, 8, 1, 1, 16)),
    ("pooler", 16): (3, (2, 8, 1, 1, 16)),
}


def _feat(name: str) -> dict:
    return okc.config()["features"].get(name, {})


def _mod():
    return okc.load("layer") if okc.flag("layer_verify") else None


# ---- lossless 12-bit weights in skc order ----


def _frag(w: torch.Tensor) -> torch.Tensor:
    """[N, K] -> [N / 16, K / 64, 4 steps, 32 lanes, 8] in mma A-fragment order (K permuted within 64-chunks)."""
    N, K = w.shape
    return w.view(N // 16, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(N // 16, K // 64, 4, 32, 8)


def _codewords(nib: torch.Tensor) -> torch.Tensor:
    """[..., 8] nibbles (sign, c3, c2, c1) -> int32 words: register j, half h keeps bit b of (15, 10, 9, 8) at
    (16 h + b - 4 j) mod 32."""
    nib = nib.to(torch.int64)
    word = torch.zeros(nib.shape[:-1], dtype=torch.int64, device=nib.device)
    for e in range(8):
        for kk, b in enumerate((15, 10, 9, 8)):
            word |= ((nib[..., e] >> (3 - kk)) & 1) << ((16 * (e % 2) + b - 4 * (e // 2)) % 32)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


class Packed:
    """One weight [N, K] bf16 in skc's 12-bit packing: 1536 B per 16 x 64 unit, grouped [N / 16 tpc][cs]
    [K / 64 cs][tpc]; bf16 exponents E in the 16-binade window [e0, e0 + 16) are coded. Escapes store the original
    and clamped BF16 values divided by scale. Their FP32 difference must also be exactly representable;
    otherwise projection stays stock."""

    def __init__(self, w: torch.Tensor, tpc: int, cs: int):
        N, K = w.shape
        bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        E = (bits >> 7) & 0xFF
        csum = torch.cumsum(torch.bincount(E.flatten(), minlength=256), 0)
        e0 = int(torch.argmax(csum[16:255] - csum[0:239]).item()) + 1  # sum of hist[i : i + 16], i = 1 .. 239
        c = (E - e0).clamp(0, 15)
        esc = (E - e0) != c
        s = (bits >> 15) & 1
        self.scale = 2.0 ** (e0 - 112)
        wd = ((s << 15) | ((112 + c) << 7) | (bits & 0x7F)).to(torch.int16).view(torch.bfloat16).float() * self.scale
        wf = w.float()
        if not torch.equal(wd[~esc], wf[~esc]):
            raise RuntimeError("okc layer: 12-bit packing is not lossless")
        pb = _frag((((c & 1) << 7) | (bits & 0x7F)).to(torch.uint8))
        pn = _frag(((s << 3) | (c >> 1)).to(torch.uint8))
        T, C = pb.shape[:2]
        bp = pb.view(T, C, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, C, 1024)
        cw = _codewords(pn).permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, C, 512)
        self.blob = torch.cat([bp, cw], dim=2).view(T // tpc, tpc, cs, C // cs, 1536).permute(0, 2, 3, 1, 4).contiguous()
        self.rows, self.cols = esc.nonzero(as_tuple=True)
        original, clamped = wf[self.rows, self.cols], wd[self.rows, self.cols]
        hi = (original / self.scale).to(torch.bfloat16)
        lo = (clamped / self.scale).to(torch.bfloat16)
        hi32, lo32 = hi.float(), lo.float()
        if not torch.equal(hi32 * self.scale, original) or not torch.equal(lo32 * self.scale, clamped):
            raise RuntimeError("okc layer: 12-bit escape pair not exact")
        # CUDA subtracts the pair in FP32. Exact BF16 storage alone does not
        # preserve a small member; check both subtraction round-trips.
        delta = hi32 - lo32
        if not torch.equal(delta + lo32, hi32) or not torch.equal(hi32 - delta, lo32):
            raise RuntimeError("okc layer: escape correction is not representable in FP32")
        hb, lb = hi.view(torch.int16).to(torch.int64) & 0xFFFF, lo.view(torch.int16).to(torch.int64) & 0xFFFF
        pair = (hb << 16) | lb
        self.dsc = torch.where(pair >= 2**31, pair - 2**32, pair).to(torch.int32)
        self.N, self.K, self.tpc, self.cs = N, K, tpc, cs
        self.esc: dict = {}
        self.plans: dict = {}
        self.rr_esc: dict = {}
        self.rr_plans: dict = {}

    def esc_blocks(self, cps: int) -> torch.Tensor:
        """int32 [G cs, 16 + 2 cap]: per CTA a header (entry count), then (word0, word1) sorted by ring stage."""
        if cps not in self.esc:
            tpc, cs = self.tpc, self.cs
            rows, cols = self.rows.long(), self.cols.long()
            cpc, R = self.K // 64 // cs, 16 * tpc
            ncta = (self.N // R) * cs
            rr, ch, cl = rows % R, cols // 64, cols % 64
            stage, cc = (ch % cpc) // cps, (ch % cpc) % cps
            cta = (rows // R) * cs + ch // cpc
            w0 = cl | (rr << 6) | (cc << 14) | (stage << 18)
            cnt = torch.bincount(cta, minlength=ncta)
            cap = max(2, int(cnt.max()) if rows.numel() else 0)
            cap += cap % 2
            blk = torch.zeros(ncta, 16 + 2 * cap, dtype=torch.int32, device=rows.device)
            blk[:, 0] = cnt.to(torch.int32)
            if rows.numel():
                order = torch.argsort(cta * (1 << 26) + stage * (1 << 14) + rr * 64 + cl)
                co = cta[order]
                pos = torch.arange(order.numel(), device=rows.device) - (torch.cumsum(cnt, 0) - cnt)[co]
                blk[co, 16 + 2 * pos] = w0[order].to(torch.int32)
                blk[co, 17 + 2 * pos] = self.dsc[order].contiguous().view(torch.int32)
            self.esc[cps] = blk
        return self.esc[cps]

    def rr_blocks(self, plan: tuple) -> torch.Tensor:
        """Escape entries grouped by the RR CTA; the weight bank itself stays in SKC order."""
        if plan not in self.rr_esc:
            R, WK, MT, S, NCH = plan
            rows, cols = self.rows.long(), self.cols.long()
            nr, kc = 16 * R * MT, WK * NCH * 64
            if self.N % nr or self.K != kc * S:
                raise RuntimeError("okc layer: unsupported RR escape layout")
            cta = (rows // nr) * S + cols // kc
            cnt = torch.bincount(cta, minlength=self.N // nr * S)
            cap = max(2, int(cnt.max()) if rows.numel() else 0)
            cap += cap % 2
            blk = torch.zeros(cnt.numel(), 16 + 2 * cap, dtype=torch.int32, device=rows.device)
            blk[:, 0] = cnt.to(torch.int32)
            if rows.numel():
                order = torch.argsort(cta, stable=True)
                co = cta[order]
                pos = torch.arange(order.numel(), device=rows.device) - (torch.cumsum(cnt, 0) - cnt)[co]
                w0 = (cols % kc) | ((rows % nr) << 14)
                blk[co, 16 + 2 * pos] = w0[order].to(torch.int32)
                blk[co, 17 + 2 * pos] = self.dsc[order]
            self.rr_esc[plan] = blk
        return self.rr_esc[plan]

    def add_plans(self, mod, name: str) -> None:
        """Keep the compiled plans of this weight whose shared memory fits (escape blocks included)."""
        limit = min(SKC_SMEM, mod.device_smem())
        for (wn, m), (wk, st, cps) in PLANS.items():
            if wn == name:
                e = self.esc_blocks(cps)
                need = mod.skc_plan_smem(m, self.tpc, self.cs, wk, st, cps, e.shape[1] * 4)
                if 0 < need <= limit:
                    self.plans[m] = (wk, st, cps)
        for (wn, m), (var, plan) in RR_PLANS.items():
            if wn == name:
                e = self.rr_blocks(plan)
                if 0 < mod.rr_plan_smem(var, e.shape[1]) <= limit:
                    self.rr_plans[m] = (var, plan)
                    self.plans.setdefault(m, None)
        self.rows = self.cols = self.dsc = None

    def run(self, mod, x: torch.Tensor, out: torch.Tensor, pdl: bool) -> torch.Tensor:
        if x.shape[0] in self.rr_plans:
            var, plan = self.rr_plans[x.shape[0]]
            mod.rr_forward(self.blob, x, out, self.rr_esc[plan], self.scale, var, pdl)
            return out
        wk, st, cps = self.plans[x.shape[0]]
        mod.skc_forward(self.blob, self.esc[cps], self.scale, x, out, self.tpc, self.cs, wk, st, cps, pdl)
        return out


# ---- collectives ----


class Comm:
    """Stock's verify collectives: the attention all-reduce, the MoE all-reduce, and the unpooler's all-gather
    where stock gathers (custom AR v2 multicast, T <= 8)."""

    def __init__(self):
        from sglang.srt.runtime_context import get_parallel

        self.par = get_parallel()
        self.world = self.par.tp_group.world_size
        self.rank = self.par.tp_group.rank_in_group

    def all_reduce_attn(self, x: torch.Tensor) -> torch.Tensor:  # o_proj's (use_dp_attention_reduce)
        return self.par.attn_tp_group.all_reduce(x)

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:  # the MoE's
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        return tensor_model_parallel_all_reduce(x)

    def unpool_comm(self, y: torch.Tensor, w: torch.Tensor):
        from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported

        ca = self.par.tp_group.ca_comm if self.world > 1 else None
        return ca if gemm_ag_supported(ca, y, w) else None

    def all_gather_cols(self, ca, local: torch.Tensor, n: int) -> torch.Tensor:
        from sglang.kernels.ops.communication.muse_spark_all_gather import all_gather

        return all_gather(ca, local, local.new_empty((local.shape[0], n)))


_comm: Optional[Comm] = None


def comm() -> Comm:
    global _comm
    if _comm is None:
        _comm = Comm()
    return _comm


# ---- per-layer state ----


def router_hilo(gate) -> torch.Tensor:
    """The FP32 router as [hi | lo]^T bf16 [8192, 512] (SGLang's hi + lo split), cached on the router."""
    t = getattr(gate, "_okc_hilo", None)
    if t is None:
        w = gate.weight.data.float()
        hi = w.to(torch.bfloat16)
        t = gate._okc_hilo = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)], dim=0).t().contiguous()
    return t


_hi_streams: dict = {}


def _boundary_args(fb, post_weight: bool):
    """(alpha, beta, gb, gh) FP32 for our boundary kernel, or None if the stock op's math is not ours."""
    fb._ensure_cached_weights(torch.bfloat16)
    if (
        fb._post_norm_is_input_scale != post_weight
        or not fb._use_residual_gate
        or fb._cc_alpha.numel() != HIDDEN
        or fb._cc_pre_weight.numel() != HIDDEN
        or fb._cc_post_weight.numel() != (HIDDEN if post_weight else 0)
        or float(fb._post_norm.eps) != 1e-8
        or float(fb._pre_norm.eps) != 1e-5
    ):
        return None
    gb = fb._cc_post_weight.float().contiguous() if post_weight else fb._cc_alpha.new_empty(0)
    return fb._cc_alpha, fb._cc_beta, gb, fb._cc_pre_weight.float().contiguous()


class _State:
    def __init__(self, layer, rank: int):
        att, mlp = layer.self_attn, layer.mlp
        dev = att.qkv_proj.weight.device
        self.ab = _boundary_args(layer._fused_attn_boundary, False)
        self.fb = _boundary_args(layer._fused_ffn_boundary, True)
        self.w = {"qkv": att.qkv_proj.weight, "o": att.o_proj.weight, "pooler": mlp.pre_expert_proj.weight,
                  "unpooler": mlp.post_expert_proj.weight,
                  "unpool_slice": mlp.post_expert_proj.weight[rank * (HIDDEN // 8) : (rank + 1) * (HIDDEN // 8)]}
        self.dense = {}
        if okc.flag("layer_proj"):
            mod = _mod()
            for name in [n for n in _feat("layer_proj").get("weights", ("qkv", "pooler")) if n in PACK]:
                try:
                    p = Packed(self.w[name], *PACK[name])
                except RuntimeError as e:
                    okc.note("layer_proj", False, f"{name}: {e}")
                    continue  # stays on cuBLAS
                p.add_plans(mod, name)
                if p.plans:
                    self.dense[name] = p
        self.hilo = router_hilo(mlp.gate) if okc.flag("layer_router") else None
        if dev not in _hi_streams:
            _hi_streams[dev] = torch.cuda.Stream(dev, priority=-5)  # clamped to the device's highest priority
        self.side_hi = _hi_streams[dev]
        ex = mlp.experts
        self.bank = okc_moe.has_bank(ex) and okc.flag("moe")
        if self.bank:
            if ex._post_expert_norm is not ex.post_expert_norm:
                ex.set_post_expert_norm(ex.post_expert_norm)
            eff = mlp.pre_expert_norm._get_effective_weight()
            self.prew = (torch.ones(EXPERT, device=dev) if eff is None else eff).to(torch.bfloat16).contiguous()
            self.pre_eps = float(mlp.pre_expert_norm.eps)
            self.pw1 = ex._post_expert_norm_weight.float().contiguous()
            self.post_eps = float(ex._post_expert_norm_eps)
            self.ls = torch.tensor([int(ex.local_expert_offset)], dtype=torch.int32, device=dev)


def supports(layer) -> bool:
    att, mlp = layer.self_attn, getattr(layer, "mlp", None)
    return (
        getattr(layer, "is_moe_layer", False)
        and layer._fused_ffn_boundary is not None
        and isinstance(mlp.pre_expert_proj, torch.nn.Linear)
        and isinstance(mlp.post_expert_proj, torch.nn.Linear)
        and mlp.moe_tp_size == 1
        and mlp.top_k == TOPK
        and att.use_o_gate
        and att.num_heads == 16
        and att.num_kv_heads == 2
        and att.qkv_proj.weight.dtype == torch.bfloat16
        and tuple(att.qkv_proj.weight.shape) == (2304, HIDDEN)
        and att.o_proj.weight.dtype == torch.bfloat16
        and mlp.pre_expert_proj.weight.dtype == torch.bfloat16
        and mlp.post_expert_proj.weight.dtype == torch.bfloat16
        and tuple(att.o_proj.weight.shape) == (HIDDEN, 1024)
        and tuple(mlp.pre_expert_proj.weight.shape) == (EXPERT, HIDDEN)
        and tuple(mlp.post_expert_proj.weight.shape) == (HIDDEN, EXPERT)
        and mlp.gate.weight.dtype == torch.float32
        and tuple(mlp.gate.weight.shape) == (N_EXPERTS, HIDDEN)
    )


def _state(layer, cm: Comm):
    st = getattr(layer, "_okc_vf", None)
    if st is None:
        st = layer._okc_vf = _State(layer, cm.rank) if supports(layer) else False
    return st


@torch.no_grad()
def process_weights(layers, cm: Optional[Comm] = None) -> None:
    """After loading, before KV sizing and graph capture: the 12-bit copies and per-layer constants."""
    if _mod() is None:
        return
    cm = cm or comm()
    for layer in layers:
        _state(layer, cm)
    torch.cuda.empty_cache()


# ---- the layer ----


def _gemm(st, name: str, x: torch.Tensor, pdl: bool) -> torch.Tensor:
    p = st.dense.get(name)
    if p is not None and x.shape[0] in p.plans and okc.flag("layer_proj"):
        return p.run(_mod(), x, torch.empty((x.shape[0], p.N), dtype=torch.bfloat16, device=x.device), pdl)
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    return bf16_gemm_dispatch(x, st.w[name], None)


def _boundary(st, args, fused, stream, branch, router_dtype: Optional[torch.dtype] = None):
    if router_dtype is not None or args is None or not okc.flag("layer_boundary") or stream.shape[0] > BOUNDARY_MAX_TOKENS:
        # Stock retains a separate FP32 normalization result for non-split routing.
        return fused(stream, branch, branch_dtype=torch.bfloat16, router_dtype=router_dtype)
    h = torch.empty((stream.shape[0], HIDDEN), dtype=torch.bfloat16, device=stream.device)
    s = torch.empty_like(stream)
    _mod().boundary(stream, branch, *args, s, h, BOUNDARY_CS8_MAX)
    return h, s, None


def _router(st, mlp, x: torch.Tensor, router_input: Optional[torch.Tensor]) -> torch.Tensor:
    if router_input is not None:
        return mlp.gate(router_input)
    T = x.shape[0]
    if st.hilo is None or not okc.flag("layer_router"):  # stock's split router ops
        return mlp.gate.forward_split2(x)
    # K-slice partials of x . [hi | lo]^T, then a fixed-order sum (no atomics): the logits are bitwise reproducible, so
    # every TP rank picks the same top-8 experts.
    S = 8 if T <= 128 else 4
    part = torch.bmm(x.view(T, S, HIDDEN // S).transpose(0, 1), st.hilo.view(S, HIDDEN // S, 2 * N_EXPERTS),
                     out_dtype=torch.float32)
    logits = torch.empty((T, N_EXPERTS), dtype=torch.float32, device=x.device)
    _mod().rsum_forward(part, logits)
    return logits


def use(layer, forward_batch, num_tokens: int) -> bool:
    """Host-side choice (graph-safe: mode and shapes only)."""
    if not forward_batch.forward_mode.is_target_verify() or _mod() is None:
        return False
    if num_tokens == 0 or num_tokens % VERIFY_LEN or num_tokens > int(_feat("layer_verify").get("max_tokens", 256)):
        return False
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_forward

    if is_dp_attention_enabled() or getattr(get_forward(), "sp_active", False):  # stock's other MoE paths
        return False
    ok = bool(_state(layer, comm()))
    okc.note("layer_verify", ok, "" if ok else f"layer {getattr(layer, 'layer_idx', '?')} not supported (stock layer)")
    return ok


def forward(layer, positions, stream, attn_input, forward_batch, cm: Optional[Comm] = None):
    """``MuseSpark1xDecoderLayer.forward`` on a TARGET_VERIFY batch -> (stream, next attention input)."""
    from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
    from sglang.srt.models.muse_spark import _use_split_bf16_router
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    cm = cm or comm()
    st = _state(layer, cm)
    att, mlp = layer.self_attn, layer.mlp
    T, dev = attn_input.shape[0], attn_input.device
    qkv = _gemm(st, "qkv", attn_input, pdl=True)
    a = att.gated_attention(positions, qkv, forward_batch)
    with use_symmetric_memory(get_parallel().attn_tp_group):
        o = _gemm(st, "o", a, pdl=True)
    router_dtype = None if _use_split_bf16_router(T) else layer._router_dtype
    ffn_input, s1, router_input = _boundary(
        st, st.ab, layer._fused_attn_boundary, stream, cm.all_reduce_attn(o), router_dtype=router_dtype
    )

    # router + routing (+ the experts' routing ahead) on the side stream, the pooler on main (plain launch)
    bank = st.bank and okc.flag("moe")
    if bank:
        mm = okc.load("moe")
        v, hot = okc_moe.dec_variant(T)
        scr = okc_moe.DecScratch(T, dev, v)  # allocated on main, which uses it after the join
        local = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
    main = torch.cuda.current_stream()
    side = st.side_hi if T in HI_PRIORITY_TOKENS else mlp._side_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        logits = _router(st, mlp, ffn_input, router_input)
        scores, ids = mlp._routing_op()(None, logits, mlp.top_k, True)
        ids32 = ids.to(torch.int32)
        if bank:
            mm.moe_route(ids32, st.ls, scr.info, scr.route_tok, scr.pos_of, local)
    expert_input = _gemm(st, "pooler", ffn_input, pdl=False)
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for t in (logits, scores, ids, ids32):
            t.record_stream(main)
    if (capturer := get_global_experts_capturer()) is not None:
        capturer.capture(layer_id=mlp.layer_idx, topk_indices=ids)
    if bank:
        xp = torch.empty_like(expert_input)
        mm.moe_prep(expert_input, st.prew, st.pre_eps, xp)  # plain launch after the join
        y = torch.empty((T, EXPERT), dtype=torch.bfloat16, device=dev)
        ex = mlp.experts
        mm.moe_dec_forward(xp, local, scores.float().contiguous(), ex.okc_w13, ex.okc_gs13, ex.okc_w2, ex.okc_gs2,
                           st.pw1, y, scr.info, scr.route_tok, scr.pos_of, scr.inter, scr.y, scr.xs,
                           okc_moe._err(dev), 0, v, hot, 2, st.post_eps, False)
    elif mlp.nvfp4_checkpoint:
        y = mlp.experts(expert_input, scores, ids, mlp.experts.post_expert_norm, pre_expert_norm=mlp.pre_expert_norm)
    else:
        y = mlp.experts(mlp.pre_expert_norm(expert_input), scores, ids, mlp.experts.post_expert_norm)
    y = cm.all_reduce(y)

    ca = cm.unpool_comm(y, st.w["unpooler"]) if T <= SLICE_MAX_TOKENS else None
    if ca is not None:
        f = cm.all_gather_cols(ca, _gemm(st, "unpool_slice", y, pdl=True), HIDDEN)
    else:
        f = _gemm(st, "unpooler", y, pdl=True)
    next_attn_input, s2, _ = _boundary(st, st.fb, layer._fused_ffn_boundary, s1, f)
    return s2, next_attn_input
