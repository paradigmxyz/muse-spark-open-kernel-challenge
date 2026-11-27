"""okc routed experts for Muse Spark NVFP4 (EP8: 32 local experts, hidden 4096, expert width 4096, top-8).

One weight bank per GPU in the canonical record layout of ``csrc/moe_common.cuh``, read by every okc MoE kernel.
``process_weights`` builds it once from the native ``gate_up_proj`` / ``down_proj`` NVFP4 tensors using stock
Marlin's scale preparation after loading (Marlin's own weight copy is then never built).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

LOCAL_EXPERTS = 32
HIDDEN = 4096
TOPK = 8
REC = 4608

# Sign and magnitude (3 bits, high to low) bit positions of a k16 step's eight codes in its 32-bit word, in the order
# (row g: k 2t, 2t + 1, 2t + 8, 2t + 9), (row g + 8: the same): the 9-integer-op dequant layout.
_SIGN = (15, 31, 19, 3, 9, 25, 13, 29)
_MAG = ((8, 7, 6), (24, 23, 22), (12, 11, 10), (28, 27, 26), (2, 1, 0), (18, 17, 16), (14, 5, 4), (30, 21, 20))


def encode_scales(sf: torch.Tensor) -> torch.Tensor:
    """Encode block scales with stock Marlin's FP16 rebias, in natural order."""
    from sglang.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_scales

    if bool((sf.view(torch.uint8) & 0x80).any()):
        raise ValueError("okc moe: negative NVFP4 block scales are not supported")
    # Stock permutes each group of four. Undo only that layout transform: retain
    # its exact rebias bytes, including the low-scale exponent discontinuity.
    encoded = nvfp4_marlin_process_scales(sf.to(torch.bfloat16).reshape(-1, 4)).view(torch.uint8)
    return encoded[:, [0, 2, 1, 3]].reshape(sf.shape)


def pack_bank(w: torch.Tensor, sf: torch.Tensor, gate_up: bool, chunk: int = 4, out: torch.Tensor | None = None) -> torch.Tensor:
    """Native NVFP4 experts -> canonical records.

    w: uint8 [E, N, 2048] (two E2M1 codes per byte, low nibble first); sf: float8_e4m3fn [E, N, 256].
    gate_up: rows [0, N/2) are gate (w1), [N/2, N) up (w3); each 16-row tile gets 8 gate then 8 up rows.
    Returns uint8 [E, N / 128, 64, 4608].
    """
    E, N, KB = w.shape
    if KB != HIDDEN // 2 or sf.shape != (E, N, HIDDEN // 16) or N % 128:
        raise ValueError(f"okc moe: unexpected expert shapes {tuple(w.shape)} / {tuple(sf.shape)}")
    dev = w.device
    tiles, fb = N // 16, N // 128
    if out is None:
        out = torch.empty((E, fb, 64, REC), dtype=torch.uint8, device=dev)
    perm = torch.arange(N, device=dev).view(2, N // 16, 8).permute(1, 0, 2).reshape(-1) if gate_up else None
    for e0 in range(0, E, chunk):
        ww, ss = w[e0 : e0 + chunk], sf[e0 : e0 + chunk]
        ee = ww.shape[0]
        if perm is not None:
            ww, ss = ww[:, perm], ss[:, perm]
        codes = torch.stack((ww & 0xF, ww >> 4), dim=-1).view(ee, tiles, 2, 8, 64, 4, 2, 4, 2).to(torch.int32)
        # [E, tile, h, g, c, s, hi, t, lo] -> [E, tile, c, g, t, s, (h, hi, lo)]
        codes = codes.permute(0, 1, 4, 3, 7, 5, 2, 6, 8).reshape(ee, tiles, 64, 8, 4, 4, 8)
        word = torch.zeros(codes.shape[:-1], dtype=torch.int32, device=dev)
        for slot in range(8):
            c = codes[..., slot]
            word |= ((c >> 3) & 1) << _SIGN[slot]
            for bit, pos in zip((2, 1, 0), _MAG[slot]):
                word |= ((c >> bit) & 1) << pos
        del codes
        out[e0 : e0 + ee, :, :, :4096] = (
            word.view(torch.uint8).view(ee, fb, 8, 64, 512).permute(0, 1, 3, 2, 4).reshape(ee, fb, 64, 4096)
        )
        del word
        out[e0 : e0 + ee, :, :, 4096:] = (
            encode_scales(ss).view(ee, fb, 8, 2, 8, 64, 4).permute(0, 1, 5, 2, 4, 6, 3).reshape(ee, fb, 64, 512)
        )
    return out


@dataclass
class ExpertBank:
    """Canonical records plus widened stock BF16-rebiased global scales.

    gs13 [32, 2] duplicates the gate scale, as stock Marlin does. The kernels take FP32 scales; every value is
    exactly BF16.
    """

    w13: torch.Tensor  # uint8 [32, 64, 64, 4608]
    w2: torch.Tensor  # uint8 [32, 32, 64, 4608]
    gs13: torch.Tensor  # fp32 [32, 2]
    gs2: torch.Tensor  # fp32 [32]

    def pf_scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Stock gate and down scales, contiguous, as the prefill kernel takes them."""
        return self.gs13[:, 0].contiguous(), self.gs2.contiguous()

    @staticmethod
    def from_native(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs) -> "ExpertBank":
        from sglang.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_global_scale

        gate_scale = w13_gs.reshape(w13.shape[0], -1)[:, 0].to(torch.bfloat16)
        gs13 = nvfp4_marlin_process_global_scale(gate_scale).float()
        gs2 = nvfp4_marlin_process_global_scale(w2_gs.reshape(-1).to(torch.bfloat16)).float()
        # w13 and w2 records share ONE allocation: two allocations let the caching allocator carve the smaller from a
        # freed native's segment and strand the rest (~0.2 GiB of reserved memory per layer, 13 GiB over 60 layers).
        e, f13, f2 = w13.shape[0], w13.shape[1] // 128, w2.shape[1] // 128
        buf = torch.empty(e * (f13 + f2) * 64 * REC, dtype=torch.uint8, device=w13.device)
        n13 = e * f13 * 64 * REC
        return ExpertBank(
            w13=pack_bank(w13, w13_sf, gate_up=True, out=buf[:n13].view(e, f13, 64, REC)),
            w2=pack_bank(w2, w2_sf, gate_up=False, out=buf[n13:].view(e, f2, 64, REC)),
            gs13=gs13[:, None].expand(-1, 2).contiguous(),
            gs2=gs2.contiguous(),
        )


MAX_TOKENS = 16384  # per kernel call (the wgmma unit list); larger batches run in slices


def dec_variant(m: int) -> tuple[int, int]:
    """Decode-family kernel variant and hot-expert threshold for m tokens (see ``forward_impl`` in moe_dec.cu).

    Below 32 tokens: one n-tile with folded routing (variant 0). From 32: the hybrid variant 11, where experts with
    more than 8 routes run on the wgmma kernels (hot pass weight 6) and the rest on one-n-tile mma.sync kernels.
    """
    if m < 32:
        return 0, 0
    return 11, 8 + (5 << 16)


class DecScratch:
    """Per-call scratch of the decode family, sized for m tokens (allocate per call; graph pools reuse it)."""

    def __init__(self, m: int, device, variant: int):
        r = m * TOPK
        self.info = torch.empty(168, dtype=torch.int32, device=device)
        self.route_tok = torch.empty(r, dtype=torch.int32, device=device)
        self.pos_of = torch.empty(r, dtype=torch.int32, device=device)
        self.inter = torch.empty((r, HIDDEN), dtype=torch.bfloat16, device=device)
        self.y = torch.empty((r, HIDDEN), dtype=torch.float32, device=device)
        self.xs = torch.empty((r if variant >= 7 else 1, HIDDEN), dtype=torch.bfloat16, device=device)


def dec_forward(mod, x, ids, tw, bank: ExpertBank, pw1, err, ls: int, eps: float, std_order: bool) -> torch.Tensor:
    """Decode-family forward: x bf16 [m, 4096] (permuted K order unless std_order), ids int32 [m, 8] global,
    tw fp32 [m, 8], pw1 fp32 [4096], err int32 [>= 16] zeroed once. Returns bf16 [m, 4096]."""
    m = x.shape[0]
    if m > MAX_TOKENS:  # tokens are independent: run slices
        return torch.cat([dec_forward(mod, x[i : i + MAX_TOKENS], ids[i : i + MAX_TOKENS], tw[i : i + MAX_TOKENS],
                                      bank, pw1, err, ls, eps, std_order)
                          for i in range(0, m, MAX_TOKENS)])
    v, h = dec_variant(m)
    s = DecScratch(m, x.device, v)
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=x.device)
    mod.moe_dec_forward(x, ids, tw, bank.w13, bank.gs13, bank.w2, bank.gs2, pw1, out, s.info, s.route_tok,
                        s.pos_of, s.inter, s.y, s.xs, err, ls, v, h, 0, eps, std_order)
    return out


# Prefill family (moe_pf.cu): EXTEND batches from PF_MIN_TOKENS tokens; the fused hybrid kernel up to PF_FUSED_MAX
# tokens, the two-launch 256-route GEMMs above. Per-device scratch the kernels leave zeroed: the fused kernel's
# per-tile counters and the routing's slot reservations.
PF_MIN_TOKENS = 384
PF_FUSED_MAX = 4096
PF_SYNC_INTS = 32 * 64 + 2
PF_ROUTE_SCR_INTS = 2 * LOCAL_EXPERTS + 1
_PF_SCR: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _pf_scratch(device):
    t = _PF_SCR.get(device)
    if t is None:
        z = lambda n: torch.zeros(n, dtype=torch.int32, device=device)  # noqa: E731
        t = _PF_SCR[device] = (z(PF_SYNC_INTS), z(PF_ROUTE_SCR_INTS), z(1))
    return t


def pf_forward(mod, x, ids, tw, bank: ExpertBank, gs13w1, gs2r, ls_dev, pre_w1, pre_eps, post_w1, post_eps):
    """Prefill-family forward: x bf16 [m, 4096] before the pre-expert norm (fused into the gather), ids int32 [m, 8]
    global, tw fp32 [m, 8], ls_dev int32 [1] (first local expert, on the device), pre_w1 / post_w1 fp32 [4096]
    effective norm weights. Returns bf16 [m, 4096]."""
    m = x.shape[0]
    if m > MAX_TOKENS:
        return torch.cat([pf_forward(mod, x[i : i + MAX_TOKENS], ids[i : i + MAX_TOKENS], tw[i : i + MAX_TOKENS],
                                     bank, gs13w1, gs2r, ls_dev, pre_w1, pre_eps, post_w1, post_eps)
                          for i in range(0, m, MAX_TOKENS)])
    sync, scr, err = _pf_scratch(x.device)
    r = m * TOPK
    dev = x.device
    info = torch.empty(64, dtype=torch.int32, device=dev)
    route_tok = torch.empty(r, dtype=torch.int32, device=dev)
    pos_of = torch.empty(r, dtype=torch.int32, device=dev)
    xs = torch.empty((r, HIDDEN), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((r, HIDDEN), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)
    mod.moe_pf_route(ids, ls_dev, info, route_tok, pos_of, scr)
    mod.moe_pf_norm_gather(x, pre_w1, pre_eps, pos_of, xs)
    if m <= PF_FUSED_MAX:  # y reuses xs: a down unit overwrites only its own tile's rows, after their gate/up
        mod.moe_pf_moe2(xs, bank.w13, gs13w1, inter, bank.w2, gs2r, xs, info, sync, 0, 0, 0, err)
    else:
        mod.moe_pf_gemm(1, xs, bank.w13, gs13w1, info, inter, err)
        mod.moe_pf_gemm(2, inter, bank.w2, gs2r, info, xs, err)
    mod.moe_pf_combine(xs, pos_of, tw, post_w1, post_eps, out)
    return out


# SGLang glue: MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading (Marlin branch) and
# MuseSpark1xFp4Experts._forward_marlin call these when the "moe" feature is on.

_NATIVE = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
)
_ERR: dict[torch.device, torch.Tensor] = {}


def _module():
    from sglang.srt import okc

    return okc.load("moe") if okc.flag("moe") else None


def supports(layer) -> bool:
    """BF16 activations, EP8 (32 local experts of 256), width 4096 and top-8."""
    return (
        layer.params_dtype == torch.bfloat16
        and layer.num_local_experts == LOCAL_EXPERTS
        and layer.hidden_size == HIDDEN
        and layer.intermediate_size_per_partition == HIDDEN
        and layer.top_k == TOPK
        and tuple(layer.gate_up_proj.shape) == (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 2)
        and tuple(layer.gate_up_proj_weight_scale_2.shape) in ((LOCAL_EXPERTS, 2), (LOCAL_EXPERTS,))
    )


@torch.no_grad()
def process_weights(layer) -> bool:
    """Repack the native experts into the canonical bank (okc_w13 / okc_w2 / okc_gs13 / okc_gs2 buffers) and free
    the natives. False (nothing changed) when the feature is off, the module failed to build or dtype/shapes differ:
    the caller then builds stock Marlin's bank.
    """
    if has_bank(layer):  # already repacked (a second process_weights_after_loading call)
        return True
    from sglang.srt import okc

    if not supports(layer):
        okc.note("moe", False, "experts are not BF16 / EP8 / 4096 / top-8: stock Marlin bank")
        return False
    if _module() is None:
        okc.note("moe", False, "feature off or module not built: stock Marlin bank")
        return False
    bank = None
    try:
        bank = ExpertBank.from_native(
            layer.gate_up_proj.data,
            layer.gate_up_proj_weight_scale.data,
            layer.gate_up_proj_weight_scale_2.data,
            layer.down_proj.data,
            layer.down_proj_weight_scale.data,
            layer.down_proj_weight_scale_2.data,
        )
    except Exception as e:  # unsupported values (negative block scales), OOM, ...: natives untouched, stock Marlin takes over
        okc.note("moe", False, f"repack failed ({type(e).__name__}: {e}): stock Marlin bank")
    if bank is None:
        torch.cuda.empty_cache()  # the failed attempt's partial buffers died with the exception
        return False
    for name in _NATIVE:
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)
    layer.register_buffer("okc_w13", bank.w13, persistent=False)
    layer.register_buffer("okc_w2", bank.w2, persistent=False)
    layer.register_buffer("okc_gs13", bank.gs13, persistent=False)
    layer.register_buffer("okc_gs2", bank.gs2, persistent=False)
    torch.cuda.empty_cache()
    okc.note("moe", True, "canonical bank built, natives freed (first layer)")
    return True


def has_bank(layer) -> bool:
    return getattr(layer, "okc_w13", None) is not None


def _err(device) -> torch.Tensor:
    # The folded GEMMs' persistent unit counters (zero between calls; the combine resets them). One per device:
    # MoE layers run one at a time on the forward stream.
    t = _ERR.get(device)
    if t is None:
        t = _ERR[device] = torch.zeros(64, dtype=torch.int32, device=device)
    return t


def forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm) -> torch.Tensor:
    """MuseSpark1xFp4Experts._forward_marlin on the canonical bank: pre-expert norm (permuting K), routing, both
    GEMMs, post-expert norm and the weighted sum. bf16 [T, 4096]."""
    mod = _module()
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    if not layer._post_expert_norm_weight_first:
        raise ValueError("okc moe: the post-expert norm must be weight-first (MuseSpark1xRMSNormWithInputScale)")
    pw1 = getattr(layer, "_okc_pw1", None)
    if pw1 is None or pw1.device != hidden_states.device:
        pw1 = layer._post_expert_norm_weight.float().contiguous()
        layer._okc_pw1 = pw1
    x = hidden_states.contiguous()
    m = x.shape[0]
    if m == 0:
        return torch.empty_like(x)
    bank = ExpertBank(layer.okc_w13, layer.okc_w2, layer.okc_gs13, layer.okc_gs2)
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    if m >= PF_MIN_TOKENS and pre_expert_norm is not None:
        c = getattr(layer, "_okc_pf", None)
        if c is None or c[0].device != x.device:
            eff = pre_expert_norm._get_effective_weight()
            pre_w1 = (torch.ones(HIDDEN, device=x.device) if eff is None else eff.float()).contiguous()
            ls_dev = torch.tensor([int(layer.local_expert_offset)], dtype=torch.int32, device=x.device)
            c = layer._okc_pf = (ls_dev, pre_w1, *bank.pf_scales())
        ls_dev, pre_w1, gs13w1, gs2r = c
        return pf_forward(mod, x, ids, tw, bank, gs13w1, gs2r, ls_dev, pre_w1, float(pre_expert_norm.eps), pw1,
                          float(layer._post_expert_norm_eps))
    if pre_expert_norm is not None:
        w = getattr(layer, "_okc_prew", None)
        if w is None or w.device != x.device:
            eff = pre_expert_norm._get_effective_weight()
            w = (torch.ones(HIDDEN, device=x.device) if eff is None else eff).to(torch.bfloat16).contiguous()
            layer._okc_prew = w
        xp = torch.empty_like(x)
        mod.moe_prep(x, w, float(pre_expert_norm.eps), xp)
        x, std = xp, False
    else:
        std = True
    return dec_forward(
        mod,
        x,
        ids,
        tw,
        bank,
        pw1,
        _err(x.device),
        int(layer.local_expert_offset),
        float(layer._post_expert_norm_eps),
        std,
    )
