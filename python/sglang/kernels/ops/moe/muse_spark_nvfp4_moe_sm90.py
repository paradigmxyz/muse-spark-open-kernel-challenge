"""Routed NVFP4 experts for Muse Spark on Hopper: streaming weight kernels.

The kernels (``csrc/moe/muse_spark_nvfp4_moe_sm90.cuh``) stream each active expert's
weights once per chunk of routed pairs through a TMA ring and dequantize in registers,
which beats Marlin's token-tiled GEMMs from 1 to a few hundred tokens per rank (decode
and verify steps). Prefill-sized batches run on the wgmma variant with 128-pair chunks.

``permute_experts`` builds the kernels' weight layout once after loading; ``MoeRunner``
runs routing, both GEMMs and the weighted post-expert-norm combine for one layer call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Layout constants shared with the header.
_KCH = 64
_WBLK = 1152
_WGRP = 8
_DESC_INTS = 132
_TOP_K = 8

# Fragment order of the eight codes of a lane's word: (row g + ROW_OFF, k 2t + K_OFF).
_ROW_OFF = (0, 8, 0, 8, 0, 8, 0, 8)
_K_OFF = (0, 0, 8, 8, 1, 1, 9, 9)
# Bit positions (m, e0, e1, s) of code i inside the scattered word; see dequant_word in the header.
_DQ_POS = (
    (6, 7, 8, 15),
    (2, 3, 4, 11),
    (28, 29, 30, 5),
    (0, 25, 26, 1),
    (22, 23, 24, 31),
    (18, 19, 20, 27),
    (12, 13, 14, 21),
    (16, 9, 10, 17),
)

# Warp-specialized configurations by step size: (nt, tp1, stg1, cps1, ks1, tp2, stg2, cps2, ks2,
# gemm2_fp32_atomic, gemm1_fp32_atomic, minb). Measured on H200 in the kernel challenge (v76).
_WS_TABLE = (
    (8, (1, 2, 3, 2, 4, 1, 3, 2, 4, True, True, 3)),
    (16, (1, 2, 3, 2, 2, 1, 3, 2, 4, True, True, 3)),
    (32, (1, 2, 3, 2, 1, 2, 3, 2, 4, True, False, 3)),
    (256, (2, 2, 3, 2, 1, 2, 3, 2, 1, False, False, 3)),
)
# Measured on H200 in the kernel challenge (us per layer, Marlin in parentheses). Verify batches
# route a sequence's 8 draft tokens alike, so from 256 tokens the wider wgmma chunks beat the ws
# kernel's 16-pair chunks (judge's verify-32: wg32 323 vs ws 353); the ws kernel wins at 128 and
# below (verify-16: 248 vs wg64 251). 32-pair chunks at 3 CTAs/SM up to 384 tokens (406 vs 413 for
# 64-pair chunks), 64-pair chunks at 2 CTAs/SM up to 4096 (753 tokens: 679 vs 1000; 4096: 1926 vs
# 2447), 128-pair chunks at 1 CTA/SM above (16384: 6787 vs 9100).
WS_MAX_TOKENS = 128
WG32_MAX_TOKENS = 384
WG64_MAX_TOKENS = 4096
_WG_CFG = {
    32: (3, 1, 2, 3),
    64: (3, 1, 2, 2),
    128: (3, 1, 2, 1),
}  # nmax -> (stages, tp, cps, minb)


def _ws_export(
    gemm1: bool, nt: int, tp: int, stg: int, cps: int, of: bool, minb: int, dep: int
) -> tuple[str, str]:
    name = f"ws_{'g1' if gemm1 else 'g2'}_nt{nt}_tp{tp}_stg{stg}_cps{cps}_f32{int(of)}_x{minb}_dep{dep}"
    args = f"{str(gemm1).lower()}, {nt}, {tp}, {stg}, {cps}, false, {str(of).lower()}, {minb}, {dep}"
    return name, f"muse_nvfp4_moe::MoeWs<{args}>::run"


def _wg_export(
    gemm1: bool, stg: int, tp: int, cps: int, minb: int, nmax: int
) -> tuple[str, str]:
    name = f"wg_{'g1' if gemm1 else 'g2'}_stg{stg}_tp{tp}_cps{cps}_x{minb}_n{nmax}"
    args = f"{str(gemm1).lower()}, {stg}, {tp}, {cps}, {minb}, {nmax}"
    return name, f"muse_nvfp4_moe::MoeWg<{args}>::run"


def _exports() -> list[tuple[str, str]]:
    out = [
        ("route", "muse_nvfp4_moe::MoeRoute::run"),
        ("silu", "muse_nvfp4_moe::MoeSilu::run"),
        ("combine_f32", "muse_nvfp4_moe::MoeCombine<true, 1>::run"),
        ("combine_bf16", "muse_nvfp4_moe::MoeCombine<false, 1>::run"),
        ("gather", "muse_nvfp4_moe::MoeGather::run"),
    ]
    seen = set()
    for _, cfg in _WS_TABLE:
        nt, tp1, stg1, cps1, _, tp2, stg2, cps2, _, g2f32, g1f32, minb = cfg
        dep = not g1f32
        for export in (
            _ws_export(True, nt, tp1, stg1, cps1, g1f32, minb, 1 if dep else 0),
            _ws_export(False, nt, tp2, stg2, cps2, g2f32, minb, 2 if dep else 0),
        ):
            if export[0] not in seen:
                seen.add(export[0])
                out.append(export)
    for nmax, (stg, tp, cps, minb) in _WG_CFG.items():
        out.append(_wg_export(True, stg, tp, cps, minb, nmax))
        out.append(_wg_export(False, stg, tp, cps, minb, nmax))
    return out


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_nvfp4_moe_sm90",
        cuda_files=["moe/muse_spark_nvfp4_moe_sm90.cuh"],
        cuda_wrappers=_exports(),
    )


def sm90_streaming_supported(
    *, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    """Hopper only; the combine kernel is written for H = 4096 and top-8, the weight
    layout groups 8 tile pairs (256 rows) per chunk block."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return (
        major == 9
        and hidden_size == 4096
        and top_k == _TOP_K
        and intermediate_size % 256 == 0
        and hidden_size % 256 == 0
    )


# ---------------------------------------------------------------- weight layout


def _perm_indices(
    n_rows: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    rt = torch.arange(n_rows // 16, device=device)
    kc = torch.arange(k // _KCH, device=device)
    lane = torch.arange(32, device=device)
    j = torch.arange(4, device=device)
    g, t = lane // 4, lane % 4
    ro = torch.tensor(_ROW_OFF, device=device)
    ko = torch.tensor(_K_OFF, device=device)
    row = (
        (16 * rt)[:, None, None, None, None]
        + g[None, None, :, None, None]
        + ro[None, None, None, None, :]
    )
    kk = (
        (_KCH * kc)[None, :, None, None, None]
        + (16 * j)[None, None, None, :, None]
        + (2 * t)[None, None, :, None, None]
        + ko[None, None, None, None, :]
    )
    shape = (len(rt), len(kc), 32, 4, 8)
    return row.expand(shape), kk.expand(shape)


def _scale_indices(
    n_rows: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lane scale bytes in row-major order: [s(g, 0..3) s(g+8, 0..3)]."""
    rt = torch.arange(n_rows // 16, device=device)
    kc = torch.arange(k // _KCH, device=device)
    lane = torch.arange(32, device=device)
    q = torch.arange(8, device=device)
    g = lane // 4
    row = (
        (16 * rt)[:, None, None, None]
        + g[None, None, :, None]
        + (8 * (q // 4))[None, None, None, :]
    )
    blk = (4 * kc)[None, :, None, None] + (q % 4)[None, None, None, :]
    shape = (len(rt), len(kc), 32, 8)
    return row.expand(shape), blk.expand(shape)


def _permute_codes(
    w: torch.Tensor, row_idx: torch.Tensor, k_idx: torch.Tensor
) -> torch.Tensor:
    """uint8 [N, K/2] packed E2M1 -> uint8 [RT, KC, 32, 16] in fragment order."""
    n, kb = w.shape
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).view(n, 2 * kb)
    nib = codes[row_idx, k_idx].view(row_idx.shape[0], row_idx.shape[1], 32, 4, 4, 2)
    packed = nib[..., 0] | (nib[..., 1] << 4)
    return packed.reshape(row_idx.shape[0], row_idx.shape[1], 32, 16)


def _scatter_words(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 16] fragment-order words -> the same codes with their bits scattered per _DQ_POS."""
    w = packed.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(w)
    for i, pos in enumerate(_DQ_POS):
        code = (w >> (4 * i)) & 0xF
        for b, p in enumerate(pos):
            out |= ((code >> b) & 1) << p
    out = out - ((out >> 31) & 1) * (1 << 32)  # two's complement for the int32 view
    return out.to(torch.int32).view(torch.uint8)


@torch.no_grad()
def permute_experts(
    w: torch.Tensor, sf: torch.Tensor, *, gate_up: bool
) -> torch.Tensor:
    """Build the streaming layout of one projection for all local experts.

    ``w``: uint8 [E, N, K/2] packed E2M1 (two codes per byte, low nibble first).
    ``sf``: float8_e4m3fn [E, N, K/16] block scales.
    ``gate_up``: pair tile r with tile r + RT/2 (gate rows then up rows); else adjacent tiles.
    Returns uint8 [E, RT/2/8, KC, 8, 1152]: [expert][tile pair / 8][chunk][tile pair % 8][block].
    """
    e_count, n, kb = w.shape
    k = 2 * kb
    assert n % 32 == 0 and k % _KCH == 0 and sf.shape == (e_count, n, k // 16)
    rt, kc, half = n // 16, k // _KCH, n // 32
    assert half % _WGRP == 0
    device = w.device
    ri, ki = _perm_indices(n, k, device)
    sri, sbi = _scale_indices(n, k, device)
    sfb = sf.view(torch.uint8)
    out = torch.empty(
        (e_count, half // _WGRP, kc, _WGRP, _WBLK), dtype=torch.uint8, device=device
    )
    if gate_up:
        t0, t1 = slice(0, half), slice(half, rt)
    else:
        t0, t1 = slice(0, rt, 2), slice(1, rt, 2)
    for e in range(e_count):
        wp = _scatter_words(_permute_codes(w[e], ri, ki))  # [RT, KC, 32, 16]
        sp = sfb[e][sri, sbi][:, :, ::4, :]  # [RT, KC, 8, 8]: one lane per row group g
        blocks = torch.cat(
            [
                wp[t0].reshape(half, kc, 512),
                wp[t1].reshape(half, kc, 512),
                sp[t0].reshape(half, kc, 64),
                sp[t1].reshape(half, kc, 64),
            ],
            dim=-1,
        )  # [half, KC, 1152]
        out[e].copy_(blocks.view(half // _WGRP, _WGRP, kc, _WBLK).transpose(1, 2))
    return out


# ---------------------------------------------------------------- forward


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


class MoeRunner:
    """One MoE layer's routed experts on the streaming kernels (weights in the permuted layout)."""

    def __init__(
        self,
        *,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
        local_expert_offset: int,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        assert hidden_size == 4096, "the combine kernel is written for H = 4096"
        self.w13 = w13
        self.w2 = w2
        # [E, 2] (gate, up) and [E] fp32; the kernels read them per local expert.
        if w13_global_scale.dim() == 1:
            w13_global_scale = w13_global_scale[:, None].expand(-1, 2)
        self.w13_gs = w13_global_scale.to(torch.float32).contiguous()
        self.w2_gs = w2_global_scale.to(torch.float32).contiguous()
        self.lo = local_expert_offset
        self.count = num_local_experts
        self.hidden = hidden_size
        self.inter = intermediate_size
        self.device = w13.device
        self.pdl = is_arch_support_pdl()
        # Split-K completion counters, self-resetting; sized for the largest grid.
        self.ctr = torch.zeros((1 << 18,), dtype=torch.int32, device=self.device)
        self.empty_f32 = torch.empty((0,), dtype=torch.float32, device=self.device)
        self.empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        self.module = _jit_module()

    def _route(self, ids: torch.Tensor, m: int, maxp: int, zero: torch.Tensor):
        pairs = m * _TOP_K
        chunks = _cdiv(m, maxp)
        zmax = min(self.count, pairs)
        dstr = 4 + 2 * maxp if maxp > 64 else _DESC_INTS
        dev = self.device
        counts = torch.empty((self.count,), dtype=torch.int32, device=dev)
        sorted_pairs = torch.empty((self.count, m), dtype=torch.int32, device=dev)
        active = torch.empty((self.count,), dtype=torch.int32, device=dev)
        nact = torch.empty((2,), dtype=torch.int32, device=dev)
        desc = torch.empty((zmax * chunks * dstr,), dtype=torch.int32, device=dev)
        srow = torch.empty((pairs,), dtype=torch.int32, device=dev)
        ready = torch.empty((zmax,), dtype=torch.int32, device=dev)
        self.module.route(
            ids,
            counts,
            sorted_pairs,
            active,
            nact,
            desc,
            zero,
            srow,
            ready,
            self.lo,
            self.count,
            m,
            _TOP_K,
            maxp,
            chunks,
            zmax,
            self.pdl,
        )
        return desc, srow, nact, ready, chunks, zmax

    def _forward_ws(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        tw: torch.Tensor,
        nw: torch.Tensor,
        eps: float,
    ):
        m = x.shape[0]
        cfg = next(c for cap, c in _WS_TABLE if m <= cap)
        nt, tp1, stg1, cps1, ks1, tp2, stg2, cps2, ks2, g2f32, g1f32, minb = cfg
        H, I, dev = self.hidden, self.inter, self.device
        pairs = m * _TOP_K
        g1buf = (
            torch.empty((pairs, 2 * I), dtype=torch.float32, device=dev)
            if g1f32
            else self.empty_f32
        )
        desc, _, _, ready, chunks, zmax = self._route(ids, m, 8 * nt, g1buf)
        inter = torch.empty((pairs, I), dtype=torch.bfloat16, device=dev)
        y = torch.empty(
            (pairs, H), dtype=torch.float32 if g2f32 else torch.bfloat16, device=dev
        )
        out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
        dep = not g1f32
        need = ((I // 16) // (4 * tp1)) * chunks * ks1 if dep else 0
        gemm1 = getattr(
            self.module,
            _ws_export(True, nt, tp1, stg1, cps1, g1f32, minb, 1 if dep else 0)[0],
        )
        gemm2 = getattr(
            self.module,
            _ws_export(False, nt, tp2, stg2, cps2, g2f32, minb, 2 if dep else 0)[0],
        )
        # GEMM1 CTAs also zero y when GEMM2 accumulates fp32 into it.
        gemm1(
            self.w13,
            self.w13_gs,
            x,
            desc,
            self.empty_bf16 if g1f32 else inter,
            self.empty_f32,
            self.ctr,
            g1buf,
            y if g2f32 else self.empty_f32,
            ready,
            0,
            m,
            H,
            I,
            _TOP_K,
            chunks,
            zmax,
            ks1,
            0,
            self.pdl,
        )
        if g1f32:
            self.module.silu(g1buf, inter, self.pdl)
        gemm2(
            self.w2,
            self.w2_gs,
            inter,
            desc,
            self.empty_bf16 if g2f32 else y,
            self.empty_f32,
            self.ctr,
            y if g2f32 else self.empty_f32,
            self.empty_f32,
            ready,
            0,
            m,
            I,
            H,
            _TOP_K,
            chunks,
            zmax,
            ks2,
            need,
            self.pdl,
        )
        combine = self.module.combine_f32 if g2f32 else self.module.combine_bf16
        combine(y, ids, tw, nw, out, self.lo, self.count, eps, self.pdl)
        return out

    def _forward_wg(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        tw: torch.Tensor,
        nw: torch.Tensor,
        eps: float,
        nmax: int,
    ):
        m = x.shape[0]
        stg, tp, cps, minb = _WG_CFG[nmax]
        H, I, dev = self.hidden, self.inter, self.device
        pairs = m * _TOP_K
        desc, srow, nact, _, chunks, zmax = self._route(ids, m, nmax, self.empty_f32)
        xg = torch.empty((pairs, H), dtype=torch.bfloat16, device=dev)
        self.module.gather(x, xg, srow, nact, self.pdl)
        inter = torch.empty((pairs, I), dtype=torch.bfloat16, device=dev)
        gemm1 = getattr(self.module, _wg_export(True, stg, tp, cps, minb, nmax)[0])
        gemm2 = getattr(self.module, _wg_export(False, stg, tp, cps, minb, nmax)[0])
        gemm1(
            self.w13,
            self.w13_gs,
            xg,
            desc,
            inter,
            0,
            m,
            H,
            I,
            _TOP_K,
            chunks,
            zmax,
            self.pdl,
        )
        y = torch.empty((pairs, H), dtype=torch.bfloat16, device=dev)
        gemm2(
            self.w2,
            self.w2_gs,
            inter,
            desc,
            y,
            0,
            m,
            I,
            H,
            _TOP_K,
            chunks,
            zmax,
            self.pdl,
        )
        out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
        self.module.combine_bf16(
            y, ids, tw, nw, out, self.lo, self.count, eps, self.pdl
        )
        return out

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        post_norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """``[M, H]`` bf16 -> ``[M, H]`` bf16: sum over this rank's routed slots of
        weight * rms_norm(post_norm_weight * expert(x)); rows without a local expert are zero."""
        x = hidden_states.contiguous()
        m = x.shape[0]
        if m == 0:
            return x.new_zeros((0, self.hidden))
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        nw = post_norm_weight
        if m <= WS_MAX_TOKENS:
            return self._forward_ws(x, ids, tw, nw, eps)
        if m <= WG32_MAX_TOKENS:
            nmax = 32
        elif m <= WG64_MAX_TOKENS:
            nmax = 64
        else:
            nmax = 128
        return self._forward_wg(x, ids, tw, nw, eps, nmax)
