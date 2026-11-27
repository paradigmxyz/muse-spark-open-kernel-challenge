"""Muse Spark's MoE layer on the SM90 path."""

import logging

import torch

from sglang.kernels.ops.moe import muse_spark_sm90 as sm90_ops
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.runtime_context import get_schedule

logger = logging.getLogger(__name__)

HIDDEN, D_EXPERT, N_EXPERTS, TOP_K, LOCAL_EXPERTS = 8192, 4096, 256, 8, 32
MOE_T1, MOE_T2 = D_EXPERT // 64, D_EXPERT // 128
MOE_MAXP, MOE_MAXB = 2056, 168
DECODE_MAX = MOE_MAXP // TOP_K // 8 * 8
PF_MAX_TOKENS = 65536
SP_MIN_TOKENS = DECODE_MAX
SP_MAX_ROWS = 16384
POST_EPS, PRE_EPS = 1e-8, 1e-5
ROUTER_TF32_MAX = 8
STRIP_MAX_M = 32

_SCRATCH: dict = {}

_CNT_SCRATCH = {}


def _cnt_scratch(device):
    if device not in _CNT_SCRATCH:
        _CNT_SCRATCH[device] = torch.zeros(
            LOCAL_EXPERTS, dtype=torch.int32, device=device
        )
    return _CNT_SCRATCH[device]


def kernels():
    """The MoE and block-glue kernels."""
    return sm90_ops.kernels("moe")


def build_extensions() -> None:
    kernels()


class StripRM:
    """out [M, N] = x [M, K] @ weight[N, K].T for 1 <= M <= STRIP_MAX_M (the weight stays referenced)."""

    def __init__(self, weight: torch.Tensor, out_dtype=torch.bfloat16):
        self.weight = weight
        self.n = weight.shape[0]
        self.out_dtype = out_dtype
        self._mod = kernels()
        self.plan = self._mod.strip_rm_plan(weight, int(out_dtype == torch.float32), 0)

    def __call__(self, x: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
        if out is None:
            out = torch.empty(
                (x.shape[0], self.n), dtype=self.out_dtype, device=x.device
            )
        self._mod.strip_rm_run(
            self.plan, x if x.is_contiguous() else x.contiguous(), out
        )
        return out


def strip_for_weight(w: torch.Tensor, out_dtype=torch.bfloat16):
    if (
        not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or not w.is_contiguous()
    ):
        return None
    n, k = w.shape
    if k % 256 or n % 8 or n < 8:
        return None
    return StripRM(w.data if isinstance(w, torch.nn.Parameter) else w, out_dtype)


def strip_maybe_apply(layer, x: torch.Tensor, bias):
    """The layer's projection of x on strip_rm when it applies (else None)."""
    if (
        bias is not None
        or x.dim() != 2
        or not 1 <= x.shape[0] <= STRIP_MAX_M
        or x.dtype != torch.bfloat16
    ):
        return None
    s = getattr(layer, "_sm90_strip", None)
    if s is None:
        s = layer._sm90_strip = strip_for_weight(layer.weight) or False
    return s(x) if s else None


def _unit_rows(device):
    f = torch.arange(128, device=device)
    w_, g_ = f // 16, f % 8
    j13 = (
        torch.arange(MOE_T1, device=device)[:, None] * 64
        + 16 * (g_ // 2)
        + 4 * (w_ // 2)
        + 2 * (w_ % 2)
        + g_ % 2
    )
    rows13 = torch.where(f % 16 < 8, j13, j13 + D_EXPERT)
    rows2 = torch.arange(MOE_T2, device=device)[:, None] * 128 + f
    return rows13, rows2


@torch.no_grad()
def pack_experts(layer) -> None:
    """MuseSpark1xFp4Experts after loading (native HF tensors)."""
    w13, sf13 = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, sf2 = layer.down_proj.data, layer.down_proj_weight_scale.data
    gs13, gs2 = (
        layer.gate_up_proj_weight_scale_2.data.float(),
        layer.down_proj_weight_scale_2.data.float(),
    )
    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    gs13, gs2 = gs13.bfloat16().float(), gs2.bfloat16().float()
    for sf in (sf13, sf2):
        b = sf.view(torch.uint8)
        if not bool(((b & 0x80) == 0).all()) or not bool(((b & 0x78) != 0).all()):
            raise ValueError("SM90 experts: block scales not all positive normal E4M3")
    rows13, rows2 = _unit_rows(w13.device)
    n = w13.shape[0]
    packed13 = torch.empty(
        (n, *_pack_moe_units(w13[0], sf13[0], rows13).shape),
        dtype=torch.uint8,
        device=w13.device,
    )
    packed2 = torch.empty(
        (n, *_pack_moe_units(w2[0], sf2[0], rows2).shape),
        dtype=torch.uint8,
        device=w2.device,
    )
    for e in range(n):
        packed13[e].copy_(_pack_moe_units(w13[e], sf13[e], rows13))
        packed2[e].copy_(_pack_moe_units(w2[e], sf2[e], rows2))
    del w13, w2, sf13, sf2
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
    ):
        delattr(layer, name)
    layer.register_buffer("sm90_w13", packed13, persistent=False)
    layer.register_buffer("sm90_w2", packed2, persistent=False)
    layer.register_buffer("sm90_gs13", (gs13 * 256.0).contiguous(), persistent=False)
    layer.register_buffer("sm90_gs2", (gs2 * 256.0).contiguous(), persistent=False)
    torch.cuda.empty_cache()


def _moe_scratch(device):
    key = ("moe", device)
    if key not in _SCRATCH:
        grid = torch.cuda.get_device_properties(device).multi_processor_count
        bf = dict(dtype=torch.bfloat16, device=device)
        _SCRATCH[key] = (
            grid,
            torch.empty((MOE_MAXP, D_EXPERT), **bf),
            torch.empty((MOE_MAXP, D_EXPERT), **bf),
            torch.empty((MOE_MAXP, D_EXPERT), **bf),
            torch.empty(2 * 320 * 128 * 16, dtype=torch.float32, device=device),
            torch.zeros(
                2 * (MOE_MAXB * (16 + 2) + 2 + 2 * 320),
                dtype=torch.int32,
                device=device,
            ),
            torch.zeros(2, dtype=torch.int32, device=device),
        )
    return _SCRATCH[key]


def _no_gate(device):
    key = ("nogate", device)
    if key not in _SCRATCH:
        _SCRATCH[key] = torch.empty(0, dtype=torch.int32, device=device)
    return _SCRATCH[key]


def _prefill_counters(device):
    key = ("pf", device)
    if key not in _SCRATCH:
        nrt = (TOP_K * PF_MAX_TOKENS + 255) // 256 + LOCAL_EXPERTS
        _SCRATCH[key] = torch.zeros(
            16 + 2 * (16 + 16 * nrt), dtype=torch.int32, device=device
        )
    return _SCRATCH[key]


def _tp_size() -> int:
    return get_tp_group().world_size


def _gain(norm) -> torch.Tensor:
    return norm._get_effective_weight().detach().float().contiguous()


def _coefficients(residual):
    if residual._alpha is None:
        residual.precompute_coefficients()
    alpha = residual._alpha.float().reshape(-1).expand(HIDDEN).contiguous()
    return alpha, residual._beta.float().reshape(-1).contiguous()


class Sm90MoEBlock:
    def __init__(self, layer, next_layer, ep_rank: int, bf16: bool = False):
        """bf16: the layer's experts are BF16 (sequence-parallel prefill only; other forwards stay stock); next_layer:
        None for the last layer (its attention input is not used)."""
        mlp = layer.mlp
        experts = mlp.experts
        self.bf16 = bf16
        norms = [
            (layer.post_attn_norm, POST_EPS),
            (layer.pre_feedforward_layernorm, PRE_EPS),
            (mlp.pre_expert_norm, PRE_EPS),
            (experts.post_expert_norm, POST_EPS),
            (layer.post_feedforward_layernorm, POST_EPS),
        ]
        if next_layer is not None:
            norms.append((next_layer.input_layernorm, PRE_EPS))
        for norm, eps in norms:
            if abs(float(norm.eps) - eps) > 1e-12:
                raise ValueError(
                    f"SM90 MoE block: norm eps {norm.eps}, the kernels' {eps}"
                )
        if (
            mlp.num_local_experts != LOCAL_EXPERTS
            or mlp.top_k != TOP_K
            or mlp.num_experts != N_EXPERTS
        ):
            raise ValueError("SM90 MoE block: 256 experts, top 8, 32 per GPU expected")
        if abs(float(mlp.router_multiplier) - 0.1767766952966369) > 1e-9:
            raise ValueError(
                "SM90 MoE block: the routing kernels' router multiplier is 1 / sqrt(32)"
            )
        with torch.no_grad():
            router = mlp.gate.weight.data.float()
            hi = router.to(torch.bfloat16)
            lo = (router - hi.float()).to(torch.bfloat16)
            self.pooler_router = torch.cat(
                [mlp.pre_expert_proj.weight.data, hi, lo], 0
            ).contiguous()
            ri = router.view(torch.int32)
            tf32 = ((ri + 0x1000) & -0x2000).view(torch.float32)
            self.router_lo_tf32 = (tf32 - hi.float()).to(torch.bfloat16).contiguous()
            if not torch.equal(hi.float() + self.router_lo_tf32.float(), tf32):
                raise ValueError(
                    "SM90 MoE block: the TF32 router weights are not exact in BF16 hi + lo"
                )
            if not bf16:
                mlp.pre_expert_proj.weight.data = self.pooler_router[:D_EXPERT]
        self.unpooler = mlp.post_expert_proj.weight.data
        self.router_bias = mlp.gate.e_score_correction_bias.data.float().contiguous()
        self.gate = mlp.gate
        self.alpha1, self.beta1 = _coefficients(layer.post_attention_residual_gate)
        self.alpha2, self.beta2 = _coefficients(layer.post_feedforward_residual_gate)
        self.pre_ffn_gain = _gain(layer.pre_feedforward_layernorm)
        self.pre_expert_gain = _gain(mlp.pre_expert_norm)
        self.post_expert_gain = _gain(experts.post_expert_norm).bfloat16().float()
        self.post_ffn_gain = _gain(layer.post_feedforward_layernorm)
        self.next_gain = (
            _gain(next_layer.input_layernorm)
            if next_layer is not None
            else torch.ones(HIDDEN, dtype=torch.float32, device=router.device)
        )
        self.start = torch.tensor(
            [ep_rank * LOCAL_EXPERTS], dtype=torch.int32, device=router.device
        )
        self._experts = experts
        self.dec_last = True
        self.hist = self.hist_ones = None
        self.hist_counts_all = False
        self._st = None
        self.shard_router = None
        if _tp_size() > 1:
            spf_setup()
            dar_setup()
        self.layer_idx = layer.layer_idx
        Sm90MoEBlock._run_first = min(
            getattr(Sm90MoEBlock, "_run_first", self.layer_idx), self.layer_idx
        )

    @property
    def w13(self):
        return self._experts.sm90_w13

    @property
    def w2(self):
        return self._experts.sm90_w2

    @property
    def gs13(self):
        return self._experts.sm90_gs13

    @property
    def gs2(self):
        return self._experts.sm90_gs2

    def fused_reduce(self, tokens: int) -> bool:
        """Whether a forward of this many tokens takes the attention output unreduced."""
        return tokens <= DECODE_MAX

    def __call__(
        self,
        stream: torch.Tensor,
        a: torch.Tensor,
        forward_batch=None,
        partial: bool = False,
    ):
        if a.shape[0] <= DECODE_MAX:
            return self._decode(stream, a, partial)
        return self._prefill(stream, a)

    def _decode(self, stream, a, partial=False):
        """The residual stream column-sharded across the ranks (this rank's HIDDEN / 8 columns): the boundaries
        reduce their row statistics in the switch and broadcast BF16 rows; up to STRIP_MAX_M tokens each rank also
        reads 1 / 8 of the pooler and unpooler weights."""
        tokens, device = a.shape[0], a.device
        glue, d, k = kernels(), DAR_ACTIVE, self.layer_idx % 2
        bf = dict(dtype=torch.bfloat16, device=device)
        sn = HIDDEN // 8
        a_own = torch.empty((tokens, sn), **bf)
        ra = torch.empty(tokens, dtype=torch.float32, device=device)
        glue.sattn(
            a,
            d.slots[k],
            d.slot_mc[k],
            d.ast[k],
            d.ast_mc[k],
            d.ha_mc[k],
            d.asig,
            d.asig_mc,
            d.aepoch,
            d.world,
            d.rank,
            stream,
            self.alpha1,
            self.beta1,
            self.pre_ffn_gain,
            a_own,
            ra,
            _cnt_scratch(device),
        )
        h = d.ha[k][: tokens * HIDDEN].view(tokens, HIDDEN)
        w, shard = self._weights(), tokens <= STRIP_MAX_M
        if shard:
            # one GEMM: this rank's pooler slice, the router's hi and lo halves and its TF32 lo half
            pr, sp = self._mm(h, w["shard"], torch.float32), D_EXPERT // 8
            pool, rhi = pr[:, :sp], pr[:, sp : sp + N_EXPERTS]
            lo = sp + (2 if tokens <= ROUTER_TF32_MAX else 1) * N_EXPERTS
            rlo = pr[:, lo : lo + N_EXPERTS]
        else:
            pr = self._mm(h, w["all"], torch.float32)
            pool, rhi, rlo = (
                pr[:, :D_EXPERT],
                pr[:, D_EXPERT : D_EXPERT + N_EXPERTS],
                pr[:, D_EXPERT + N_EXPERTS :],
            )
        expert_in = torch.empty((tokens, D_EXPERT), **bf)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
        glue.routing_decode(
            pool,
            rhi,
            rlo,
            shard,
            d.pg[k],
            d.pg_mc[k],
            d.rsig,
            d.rsig_mc,
            d.repoch,
            d.world,
            d.rank,
            self.router_bias,
            self.pre_expert_gain,
            self.start,
            expert_in,
            topk_ids,
            local_ids,
            topk_weights,
        )
        grid, xg, inter, ybuf, part, cnt, gbar = _moe_scratch(device)
        moe = torch.empty((tokens, D_EXPERT), **bf)
        glue.moe(
            expert_in,
            local_ids,
            topk_weights,
            self.w13,
            self.w2,
            self.gs13,
            self.gs2,
            self.post_expert_gain,
            moe,
            xg,
            inter,
            ybuf,
            part,
            cnt,
            gbar,
            0,
            grid,
        )
        moe = tensor_model_parallel_all_reduce(moe)
        f = self._mm(moe, w["unpool"] if shard else w["unpool_all"], torch.bfloat16)
        s2 = torch.empty((tokens, sn), dtype=torch.float32, device=device)
        full = self.full_stream_out()
        glue.sffn(
            f,
            d.bst[k],
            d.bst_mc[k],
            d.fg_mc[k],
            d.bsig,
            d.bsig_mc,
            d.bepoch,
            d.world,
            d.rank,
            stream,
            a_own,
            ra,
            self.alpha1,
            self.beta1,
            self.alpha2,
            self.beta2,
            self.post_ffn_gain,
            self.next_gain,
            s2,
            d.sfull_mc[k] if full else 0,
        )
        hidden = d.fg[k][: tokens * HIDDEN].view(tokens, HIDDEN)
        return (
            d.sfull[k][: tokens * HIDDEN].view(tokens, HIDDEN) if full else s2
        ), hidden

    def full_stream_out(self) -> bool:
        """Whether this layer hands on every column of the stream: the run's last layer and the drafter's taps."""
        return self.dec_last or self.layer_idx in (
            getattr(self.lm, "layers_to_capture", None) or ()
        )

    def _weights(self):
        if self._st is None:
            r, pr = DAR_ACTIVE.rank, self.pooler_router
            self.shard_router = torch.cat(
                [
                    pr[r * (D_EXPERT // 8) : (r + 1) * (D_EXPERT // 8)],
                    pr[D_EXPERT:],
                    self.router_lo_tf32,
                ],
                0,
            ).contiguous()
            views = {
                "shard": (self.shard_router, torch.float32),
                "unpool": (
                    self.unpooler[r * (HIDDEN // 8) : (r + 1) * (HIDDEN // 8)],
                    torch.bfloat16,
                ),
                "all": (pr, torch.float32),
                "unpool_all": (self.unpooler, torch.bfloat16),
            }
            self._st = {n: (v, strip_for_weight(v, dt)) for n, (v, dt) in views.items()}
        return self._st

    @staticmethod
    def _mm(x, wst, dtype):
        w, st = wst
        if st and x.shape[0] <= STRIP_MAX_M:
            return st(x)
        return (
            torch.mm(x, w.t(), out_dtype=dtype)
            if dtype == torch.float32
            else torch.mm(x, w.t())
        )

    def _prefill(self, stream, a):
        tokens, device = a.shape[0], a.device
        if tokens > PF_MAX_TOKENS:
            raise ValueError(
                f"SM90 MoE block: {tokens} tokens in one forward (moe_prefill takes {PF_MAX_TOKENS})"
            )
        glue = kernels()
        bf = dict(dtype=torch.bfloat16, device=device)
        rmax = TOP_K * tokens
        xs = torch.empty((LOCAL_EXPERTS * tokens, D_EXPERT), **bf)
        z = torch.empty((rmax + 32 * LOCAL_EXPERTS, D_EXPERT), **bf)
        y = torch.empty((rmax + 32 * LOCAL_EXPERTS, D_EXPERT), **bf)
        cnt = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device)
        ra = torch.empty(tokens, dtype=torch.float32, device=device)
        h = torch.empty((tokens, HIDDEN), **bf)
        glue.attn_boundary(
            a, stream, self.alpha1, self.beta1, self.pre_ffn_gain, ra, h, cnt
        )
        pr = torch.mm(h, self.pooler_router.t(), out_dtype=torch.float32)
        topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=device)
        rank = torch.empty((tokens, TOP_K), dtype=torch.int32, device=device)
        glue.routing(
            pr,
            self.router_bias,
            self.pre_expert_gain,
            self.start,
            xs,
            topk_ids,
            topk_weights,
            cnt,
            rank,
            tokens,
        )
        if self.hist is not None and self.hist_counts_all:
            self.hist.index_add_(
                0, topk_ids.reshape(-1), self.hist_ones[: tokens * TOP_K]
            )
        kernels().moe_prefill(
            xs,
            cnt,
            self.w13,
            self.w2,
            self.gs13,
            self.gs2,
            z,
            y,
            _prefill_counters(device),
            rmax,
            tokens,
        )
        moe = torch.empty((tokens, D_EXPERT), **bf)
        glue.combine(
            y, topk_ids, rank, topk_weights, self.post_expert_gain, cnt, self.start, moe
        )
        moe = tensor_model_parallel_all_reduce(moe)
        f = torch.mm(moe, self.unpooler.t())
        stream2 = torch.empty_like(stream)
        hidden = torch.empty((tokens, HIDDEN), **bf)
        glue.ffn_boundary(
            f,
            stream,
            a,
            ra,
            self.alpha1,
            self.beta1,
            self.alpha2,
            self.beta2,
            self.post_ffn_gain,
            self.next_gain,
            stream2,
            hidden,
        )
        return stream2, hidden

    def sp_experts(self, expert_input, topk_weights, topk_ids):
        """The sequence-parallel expert step on this rank's rows: each normed row pushed to its experts' owners, this
        rank's experts run on the rows it received, and the weighted, normed sums taken back by the token owners."""
        from sglang.srt.layers import layernorm_sp

        sp, glue = SPF, kernels()
        tp, r = sp.world, sp.rank
        n, device = expert_input.shape[0], expert_input.device
        if n * tp > sp.cap:
            raise ValueError(
                f"SM90 SP experts: {n * tp} rows in one forward (buffers for {sp.cap})"
            )
        glue.dispatch_push(
            expert_input.contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            sp.ptrs,
            sp.st,
            sp.cap,
            r,
            layernorm_sp.sp_num_tokens(),
            sp.ranks_hit,
            self.hist if self.hist is not None else _no_gate(device),
            self.bf16,
        )
        glue.wait_ranks(sp.done[0:1], sp.st[0:1], tp, 10)
        self._experts_sp(sp, n * tp, n)
        out = torch.empty((n, D_EXPERT), dtype=torch.bfloat16, device=device)
        glue.wait_ranks(sp.done[1:2], sp.st[2:3], tp, 20)
        glue.take_sums(sp.ptrs, sp.st, sp.cap, r, sp.ranks_hit, out)
        return out

    def _experts_sp(self, sp, ta, n) -> None:
        """This rank's experts on the rows routed into its slots, their weighted sums stored at the token owners."""
        glue, device = kernels(), sp.xs.device
        bf = dict(dtype=torch.bfloat16, device=device)
        rmax = TOP_K * ta
        if self.bf16:
            a = torch.empty((rmax + 16 * LOCAL_EXPERTS, D_EXPERT), **bf)
            ends = torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=device)
            glue.pack_slots(sp.xs, sp.cnt, sp.cap, a, ends)
            ex = self._experts
            gu = torch._grouped_mm(a, ex.gate_up_proj.transpose(-2, -1), offs=ends)
            act = torch.empty((a.shape[0], gu.shape[1] // 2), **bf)
            glue.silu_mul(gu, act, ends[-1:])
            del gu
            y = torch._grouped_mm(act, ex.down_proj.transpose(-2, -1), offs=ends)
            glue.combine_push(
                y, sp.ptrs, sp.st, sp.cap, n, sp.rank, self.post_expert_gain, 15
            )
            return
        y = torch.empty((rmax + 32 * LOCAL_EXPERTS, D_EXPERT), **bf)
        z = torch.empty_like(y)
        kernels().moe_prefill(
            sp.xs,
            sp.cnt,
            self.w13,
            self.w2,
            self.gs13,
            self.gs2,
            z,
            y,
            _prefill_counters(device),
            rmax,
            sp.cap,
        )
        glue.combine_push(
            y, sp.ptrs, sp.st, sp.cap, n, sp.rank, self.post_expert_gain, 31
        )


_MOE_PLACE = (
    ((6, 15), (22, 31)),
    ((3, 12), (19, 28)),
    ((0, 13), (16, 29)),
    ((9, 14), (25, 30)),
)


def _pack_moe_units(
    packed: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    dev = packed.device
    p = packed.view(torch.uint8)
    codes = torch.stack((p & 15, p >> 4), -1).flatten(-2)
    tiles, kc = rows.shape[0], codes.shape[1] // 256
    ar = lambda n: torch.arange(n, device=dev)  # noqa: E731
    lane = ar(32)
    g, t = lane // 4, lane % 4
    reg = ar(4)
    rflat = (
        16 * ar(8)[:, None, None] + g[None, :, None] + (8 * (reg % 2))[None, None, :]
    )
    row_idx = rows[:, rflat.flatten()].view(tiles, 8, 32, 4)[
        :, None, :, None, :, None, :, None
    ]
    k_idx = (
        (256 * ar(kc)).view(kc, 1, 1, 1, 1, 1)
        + (64 * ar(4)).view(1, 4, 1, 1, 1, 1)
        + (16 * t).view(1, 1, 32, 1, 1, 1)
        + (4 * ar(4)).view(1, 1, 1, 4, 1, 1)
        + (2 * (reg // 2)).view(1, 1, 1, 1, 4, 1)
        + ar(2).view(1, 1, 1, 1, 1, 2)
    )
    k_idx = k_idx.view(1, kc, 1, 4, 32, 4, 4, 2)
    c = codes[row_idx, k_idx].long()
    mag, sgn = c & 7, c >> 3
    word = torch.zeros(c.shape[:-2], dtype=torch.int64, device=dev)
    for j, ((ml, sl), (mh, sh)) in enumerate(_MOE_PLACE):
        word += (
            (mag[..., j, 0] << ml)
            + (sgn[..., j, 0] << sl)
            + (mag[..., j, 1] << mh)
            + (sgn[..., j, 1] << sh)
        )
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    code_bytes = word.view(tiles, kc, -1).view(torch.uint8)
    s = sf.view(torch.uint8)
    srow = 16 * ar(8)[:, None, None] + g[None, :, None] + 8 * ar(2)[None, None, :]
    srow_idx = rows[:, srow.flatten()].view(tiles, 8, 32, 2)[:, None, :, :, None, :]
    sblk_idx = (
        (16 * ar(kc)).view(kc, 1, 1) + t.view(1, 32, 1) + (4 * ar(4)).view(1, 1, 4)
    ).view(1, kc, 1, 32, 4, 1)
    scale_bytes = s[srow_idx, sblk_idx].reshape(tiles, kc, -1)
    return torch.cat(
        [
            code_bytes[..., :8192],
            scale_bytes[..., :1024],
            code_bytes[..., 8192:],
            scale_bytes[..., 1024:],
        ],
        -1,
    ).contiguous()


def _agree(cpu_group, ok: bool) -> bool:
    import torch.distributed as dist

    t = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(t.item())


DAR_MAX_CTAS = 256
DAR_ACTIVE = None


class DecodeAR:
    """Two multicast-mapped slots for the attention output's partial sums and the per-CTA signal counters of the
    fused all-reduce + attention boundary."""

    def __init__(self, group, cpu_group, world: int, rank: int, device):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            _allocate_symmetric_memory,
        )

        self.world, self.rank = world, rank
        slot, pslot, sig = (
            DECODE_MAX * HIDDEN * 2,
            DECODE_MAX * D_EXPERT * 2,
            DAR_MAX_CTAS * 4,
        )
        stat = DECODE_MAX * 16
        total = 10 * slot + 2 * pslot + 5 * sig + 4 * stat
        buf = handle = err = None
        try:
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.cuda.device(device),
            ):
                buf, handle = _allocate_symmetric_memory(
                    total, torch.device(device), group
                )
        except Exception as e:
            err = e
        ok = buf is not None and int(getattr(handle, "multicast_ptr", 0) or 0) != 0
        if not _agree(cpu_group, ok):
            raise RuntimeError(
                f"SM90 MoE block: no multicast symmetric buffer for the fused all-reduce ({err})"
            )
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):
            buf.zero_()
            torch.cuda.synchronize(device)
        _agree(cpu_group, True)
        mc = int(handle.multicast_ptr)
        self.buf, self.handle = buf, handle
        self.slots = [
            buf[k * slot : (k + 1) * slot].view(torch.bfloat16) for k in (0, 1)
        ]
        self.slot_mc = [mc + k * slot for k in (0, 1)]
        self.fg = [
            buf[(2 + k) * slot : (3 + k) * slot].view(torch.bfloat16) for k in (0, 1)
        ]
        self.fg_mc = [mc + (2 + k) * slot for k in (0, 1)]
        o = 4 * slot
        self.pg = [
            buf[o + k * pslot : o + (k + 1) * pslot].view(torch.bfloat16)
            for k in (0, 1)
        ]
        self.pg_mc = [mc + o + k * pslot for k in (0, 1)]
        o += 2 * pslot
        self.sig, self.fsig, self.rsig, self.asig, self.bsig = (
            buf[o + i * sig : o + (i + 1) * sig].view(torch.int32) for i in range(5)
        )
        self.sig_mc, self.fsig_mc, self.rsig_mc, self.asig_mc, self.bsig_mc = (
            mc + o + i * sig for i in range(5)
        )
        self.epoch, self.fepoch, self.repoch, self.aepoch, self.bepoch = (
            torch.zeros(DAR_MAX_CTAS, dtype=torch.int32, device=device)
            for _ in range(5)
        )
        o += 5 * sig
        self.ast = [
            buf[o + k * stat : o + (k + 1) * stat].view(torch.float32) for k in (0, 1)
        ]
        self.ast_mc = [mc + o + k * stat for k in (0, 1)]
        self.bst = [
            buf[o + (2 + k) * stat : o + (3 + k) * stat].view(torch.float32)
            for k in (0, 1)
        ]
        self.bst_mc = [mc + o + (2 + k) * stat for k in (0, 1)]
        o += 4 * stat
        self.ha = [
            buf[o + k * slot : o + (k + 1) * slot].view(torch.bfloat16) for k in (0, 1)
        ]
        self.ha_mc = [mc + o + k * slot for k in (0, 1)]
        o += 2 * slot
        self.sfull = [
            buf[o + 2 * k * slot : o + 2 * (k + 1) * slot].view(torch.float32)
            for k in (0, 1)
        ]
        self.sfull_mc = [mc + o + 2 * k * slot for k in (0, 1)]
        o += 4 * slot


def dar_setup() -> None:
    global DAR_ACTIVE
    if DAR_ACTIVE is not None:
        return
    g = get_tp_group()
    DAR_ACTIVE = DecodeAR(
        g.device_group, g.cpu_group, g.world_size, g.rank_in_group, g.device
    )


SPF = None


class SPFused:
    """The sequence-parallel prefill's symmetric buffers: the experts' input slots, slot tables and counters, the token
    owners' per-source expert sums, the routed / summed counters, the gathered attention input, the o projection's
    per-source partials and the barrier counters."""

    def __init__(self, group, cpu_group, world: int, rank: int, device):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            _allocate_symmetric_memory,
        )

        sched = get_schedule()
        chunk = sched.chunked_prefill_size
        cap = min(
            SP_MAX_ROWS, chunk if chunk and chunk > 0 else sched.max_prefill_tokens
        )
        cap = -(-cap // world) * world
        self.world, self.rank, self.cap = world, rank, cap
        rows = self.rows = cap // world
        sizes = dict(
            xs=LOCAL_EXPERTS * cap * D_EXPERT * 2,
            meta=3 * cap * TOP_K * 4,
            cnt=LOCAL_EXPERTS * 4,
            acc=rows * 8 * D_EXPERT * 2,
            done=8,
            h=cap * HIDDEN * 2,
            o=cap * HIDDEN * 2,
            sig=2 * 128,
        )
        off, total = {}, 0
        for k, s in sizes.items():
            off[k] = total
            total += -(-s // (1 << 20)) * (1 << 20)
        buf = handle = err = None
        try:
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.cuda.device(device),
            ):
                buf, handle = _allocate_symmetric_memory(
                    total, torch.device(device), group
                )
        except Exception as e:
            err = e
        ok = buf is not None and int(getattr(handle, "multicast_ptr", 0) or 0) != 0
        if not _agree(cpu_group, ok):
            raise RuntimeError(
                f"SM90 SP experts: no multicast symmetric buffer ({err})"
            )
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):
            buf.zero_()
            torch.cuda.synchronize(device)
        _agree(cpu_group, True)
        mc = int(handle.multicast_ptr)
        peers = [
            handle.get_buffer(i, [total], torch.uint8).data_ptr() for i in range(world)
        ]
        self.buf, self.handle = buf, handle
        part = lambda k, dt: buf[off[k] : off[k] + sizes[k]].view(dt)
        self.xs = part("xs", torch.bfloat16).view(LOCAL_EXPERTS * cap, D_EXPERT)
        self.cnt = part("cnt", torch.int32)
        self.done = part("done", torch.int32)
        self.ptrs = torch.tensor(
            [q + off[k] for k in ("xs", "meta", "cnt", "acc") for q in peers]
            + [mc + off["done"]],
            dtype=torch.int64,
        )
        self.st = torch.zeros(4, dtype=torch.int32, device=device)
        self.ranks_hit = torch.zeros(rows, dtype=torch.int32, device=device)
        self.h, self.h_mc = part("h", torch.bfloat16), mc + off["h"]
        self.o_peer = [
            handle.get_buffer(i, [total], torch.uint8)[off["o"] : off["o"] + sizes["o"]]
            .view(torch.bfloat16)
            .view(world, -1, HIDDEN)
            for i in range(world)
        ]
        sig = part("sig", torch.int32)
        self.sig = [sig[i * 32 : (i + 1) * 32] for i in range(2)]
        self.sig_mc = [mc + off["sig"] + i * 128 for i in range(2)]
        self.epoch = [
            torch.zeros(4, dtype=torch.int32, device=device) for _ in range(2)
        ]
        self.total = total


def sp_all_gather_matmul(linear, x: torch.Tensor):
    """Megatron SP g for the qkv projection: this rank's rows written to every rank's gathered rows, then the GEMM.
    None when the forward does not fit the buffers."""
    sp = SPF
    if (
        sp is None
        or x.shape[1] != HIDDEN
        or x.dtype != torch.bfloat16
        or x.shape[0] * sp.world > sp.cap
    ):
        return None
    n = x.shape[0]
    rows = n * sp.world
    kernels().bcast_rows(
        x.contiguous(),
        sp.h_mc,
        sp.rank * n,
        sp.sig[0],
        sp.sig_mc[0],
        sp.epoch[0],
        sp.world,
    )
    return torch.mm(sp.h[: rows * HIDDEN].view(rows, HIDDEN), linear.weight.t())


def sp_matmul_reduce_scatter(linear, x: torch.Tensor):
    """Megatron SP g-bar for the o projection: each owner's row block projected straight into that owner's slot for
    this rank, then the owner sums its slots in rank order. None when the forward does not fit the buffers."""
    sp = SPF
    if (
        sp is None
        or linear.weight.shape[0] != HIDDEN
        or x.dtype != torch.bfloat16
        or x.shape[0] > sp.cap
    ):
        return None
    tp, r = sp.world, sp.rank
    n = x.shape[0] // tp
    wt = linear.weight.t()
    for k in range(1, tp + 1):
        d = (r + k) % tp
        torch.mm(x[d * n : (d + 1) * n], wt, out=sp.o_peer[d][r, :n])
    glue = kernels()
    glue.xbar(sp.sig[1], sp.sig_mc[1], sp.epoch[1], tp, 0, 30)
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    glue.sum_slots(sp.o_peer[r], out)
    return out


def spf_setup() -> None:
    global SPF
    if SPF is not None:
        return
    g = get_tp_group()
    SPF = SPFused(g.device_group, g.cpu_group, g.world_size, g.rank_in_group, g.device)
    if g.rank_in_group == 0:
        logger.info(f"SM90 SP experts: {SPF.total >> 20} MiB symmetric per GPU")
