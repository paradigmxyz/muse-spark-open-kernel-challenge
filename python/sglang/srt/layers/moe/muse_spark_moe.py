# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 vjeux
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Derived from vjeux/okc-2026 commit f35a41ee1c13, muse_moe_w4a16.py.
# The serving adapter, the single resident bank and the one RS-wgmma build are
# SGLang integration changes.
# The 6-bit block-scale encoding (_pack_s6: field = byte - 0x40) follows
# gauravjain14/muse-okc-submissions commit 30a2bcf (muse_moe_w4a16 build.py,
# MOE_S6O), Apache-2.0; its per-thread layout is ours.
"""NVFP4 routed experts on Hopper from a resident, repacked (never requantized) bank."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import torch

from sglang.kernels.ops.moe.muse_spark_moe_grouped import (
    moe_grouped,
    moe_grouped_module,
)
from sglang.kernels.ops.moe.muse_spark_moe_wgs import moe_wgs, moe_wgs_module
from sglang.srt.layers.muse_spark_proj import chain_pre_norm, pdl_chain_on
from sglang.srt.layers.muse_spark_switches import (
    MUSE_SPARK_CONV_PREFILL_ENABLED,
    MUSE_SPARK_CONV_PREFILL_ROWS_PER_EXPERT,
    MUSE_SPARK_GEMM_RACE,
    MUSE_SPARK_INCHUNK,
    MUSE_SPARK_INCHUNK_SLOTS,
    MUSE_SPARK_LOG_MEMORY,
    MUSE_SPARK_MOE_ENABLED,
    MUSE_SPARK_MOE_SCALES_6BIT,
    MUSE_SPARK_PDL_CHAIN,
    MUSE_SPARK_VERIFY_ROW_CUT,
)
from sglang.srt.runtime_context import get_buffer

logger = logging.getLogger(__name__)

_PREPARE_FAILED = False
# MUSE_SPARK_VERIFY_ROW_CUT: one flag per DFLASH verify row (bool, fixed address), written by the draft graph.
VERIFY_ROW_KEEP: Optional[torch.Tensor] = None


# Muse Spark's expert geometry (checked by _eligible_layer); moe_wgs.cuh has its own copies.
HIDDEN = 4096  # d_hidden and d_expert
TOP_K = 8
N_EXPERTS_TOTAL = 256
LOCAL_EXPERTS = 32  # per rank (EP 8)

# Tokens per kernel launch (sizes the scratch).
CHUNK_TOKENS = 384
MOE_SMEM_SM90 = 227 * 1024  # grouped prefill smem
EMAX = CHUNK_TOKENS * TOP_K

# Stream-K fixup area, as moe_wgs.cuh's WGS_FIXF / WGS_XROWS.
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)


def _scales_prmt_exact(*sfs, codes=()):
    """Every scale byte is 0x08..0x7E (exact under PRMT + IMAD), or 0 over 16 +-0 codes."""
    for i, sf in enumerate(sfs):
        b = sf.contiguous().view(torch.uint8)
        if bool(((b != 0) & ((b < 0x08) | (b > 0x7E))).any()):
            return False
        zero = b == 0
        if bool(zero.any()):
            if not codes:
                return False
            blocks = codes[i].contiguous().view(*b.shape, 8)[zero]
            if bool((blocks & 0x77).any()):
                return False
    return True


def _scale_bits(*sfs):
    """6 if every scale byte is 0 or >= 0x40 (exact as byte - 0x40), else 8."""
    if not MUSE_SPARK_MOE_SCALES_6BIT:
        return 8
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b != 0) & (b < 0x40)).any()):
            return 8
    return 6


# dq4 (moe_wgs.cuh) reads code bit b of register R, half up, at bit (6, 7, 8, 15)[b] + 16 up: an XOR of stored bits.
# The 32 x 32 GF(2) map is invertible: _DQX_SRC[j] = the (R, up, b) whose XOR is stored bit j.
_DQX_VIEWS = ((("id", 0), ("shl", 8)), (("shl", 4),), (("rotl", 10),), (("rotl", 14),))


def _dqx_src():
    rows, keys = [], []
    for R in range(4):
        for up in range(2):
            for b in range(4):
                o = (6, 7, 8, 15)[b] + 16 * up
                m = 0
                for kind, sh in _DQX_VIEWS[R]:
                    j = (
                        o
                        if kind == "id"
                        else (
                            o - sh
                            if kind == "shl" and o >= sh
                            else ((o - sh) % 32 if kind == "rotl" else None)
                        )
                    )
                    if j is not None:
                        m ^= 1 << j
                rows.append(m)
                keys.append((R, up, b))
    # Gauss-Jordan on [A | I] over GF(2)
    n = 32
    A = [
        [(rows[i] >> j) & 1 for j in range(n)] + [1 if k == i else 0 for k in range(n)]
        for i in range(n)
    ]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c])
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c and A[r][c]:
                A[r] = [x ^ y for x, y in zip(A[r], A[c])]
    return [[keys[k] for k in range(n) if A[j][n + k]] for j in range(n)]


_DQX_SRC = _dqx_src()


def _dqx_word(code_of):
    bit = {}
    for R in range(4):
        for up in range(2):
            c = code_of(R, up)
            for b in range(4):
                bit[(R, up, b)] = (c >> b) & 1
    word = None
    for j, src in enumerate(_DQX_SRC):
        v = bit[src[0]]
        for s in src[1:]:
            v = v ^ bit[s]
        word = (v << j) if word is None else (word | (v << j))
    return word


def _split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _pack_codes_nat(codes, rows):
    """Natural mma k order: word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g / g + 8."""
    nib, R = _split_nibbles(codes=codes, rows=rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    _HQ = ((0, 0), (1, 0), (0, 1), (1, 1))
    word = _dqx_word(lambda Rg, up: n[..., _HQ[Rg][0], _HQ[Rg][1], up])
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wks_perm(K, dev):
    """The bank's K order within each 64-K group."""
    ks = torch.arange(K, device=dev)
    G, kk = ks // 64, ks % 64
    s_, r = kk // 16, kk % 16
    h, t, e = r // 8, (r % 8) // 2, r % 2
    return 64 * G + 16 * t + 4 * s_ + 2 * h + e


def _pack_s6(s):
    """Scale bytes [..., 1024] ([warp][g][t][grp][h]) -> [..., 768] for ld_scales: fields byte - 0x40 (0 stays 0)."""
    f = s.view(*s.shape[:-1], 128, 4, 2).to(torch.int64)
    f = torch.where(f == 0, f, f - 0x40)
    g, g8 = f[..., 0], f[..., 1]  # [..., thread, grp] of rows g and g + 8
    word = (g[..., 0] << 4) | (g[..., 1] << 10) | (g[..., 2] & 15)
    word |= (g8[..., 0] << 20) | (g8[..., 1] << 26) | ((g8[..., 2] & 15) << 16)
    half = (g[..., 2] >> 4) | (g[..., 3] << 2)
    half |= ((g8[..., 2] >> 4) << 8) | (g8[..., 3] << 10)

    def le(v, n):  # little-endian bytes
        return torch.stack([(v >> (8 * i)) & 255 for i in range(n)], -1).flatten(-2)

    return torch.cat((le(word, 4), le(half, 2)), -1).to(torch.uint8)


def _wgs_copy(codes, sf, rows, scale_bits=8):
    """One expert: [256-row unit][256-K stage][warpgroup] codes [grp][warp][lane][4 words], then scales."""
    K = codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(codes.shape[0], K)[
        :, _wks_perm(K=K, dev=codes.device)
    ]
    codes = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).contiguous()
    wn = _pack_codes_nat(codes=codes, rows=rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = (
        w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    )  # rb16, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)  # [R, 256]
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, grp, j
    s = s.permute(0, 5, 1, 2, 4, 7, 6, 3).contiguous().view(nub, 16, 4, 1024)
    if scale_bits == 6:
        s = _pack_s6(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# Bank bytes per layer and per 16-row full-K unit.
PACKED_BYTES_PER_LAYER = {8: 905_969_664, 6: 880_803_840}
UNIT_BYTES = {8: 36 * 1024, 6: 35 * 1024}


def _buffer_name(dev: torch.device, what: str) -> str:
    return f"muse_spark.moe_wgs.{what}:{torch.cuda.current_device() if dev.index is None else dev.index}"


def prepare(weights, local_start: int = 0, local_count: int = LOCAL_EXPERTS):
    """This EP rank's bank (and kernel build); None if a block scale is not PRMT-exact."""
    dev = weights["w13"].device
    lo, cnt = local_start, local_count
    I = weights["w13"].shape[1] // 2  # w13 stacks [gate; up]
    H = weights["w2"].shape[1]
    assert I == HIDDEN and H == HIDDEN
    assert weights["w13"].shape[0] == cnt
    assert weights["w2"].shape[0] == cnt
    assert weights["post_norm_w"].dtype == torch.bfloat16
    assert (
        weights["w13_gs"].dtype == torch.float32
        and weights["w2_gs"].dtype == torch.float32
    )
    if not _scales_prmt_exact(
        weights["w13_sf"], weights["w2_sf"], codes=(weights["w13"], weights["w2"])
    ):
        return None
    bits = _scale_bits(weights["w13_sf"], weights["w2_sf"])
    # rowsA: gate and up rows interleaved by 8, in W2's stored K order; rowsB: down rows.
    _F = _wks_perm(K=I, dev=dev).view(I // 8, 8)
    rowsA = torch.stack((_F, I + _F), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    scratch_name = _buffer_name(dev=dev, what="scratch")
    # Bank and scratch before the per-expert temporaries (no stranded blocks).
    torch.cuda.empty_cache()
    # In-chunk balancing: replica slots follow the local experts in the same allocation (one bank per kernel).
    blocks = cnt + (MUSE_SPARK_INCHUNK_SLOTS if MUSE_SPARK_INCHUNK else 0)
    bank_a = torch.empty(
        (blocks * rowsA.numel() // 16 * UNIT_BYTES[bits],),
        dtype=torch.uint8,
        device=dev,
    )
    bank_b = torch.empty(
        (blocks * rowsB.numel() // 16 * UNIT_BYTES[bits],),
        dtype=torch.uint8,
        device=dev,
    )
    scratch = get_buffer(scratch_name, lambda: _make_scratch(dev))
    for e in range(cnt):
        unit = _wgs_copy(
            codes=weights["w13"][e],
            sf=weights["w13_sf"][e],
            rows=rowsA,
            scale_bits=bits,
        )
        bank_a[e * unit.numel() : (e + 1) * unit.numel()] = unit
        unit = _wgs_copy(
            codes=weights["w2"][e], sf=weights["w2_sf"][e], rows=rowsB, scale_bits=bits
        )
        bank_b[e * unit.numel() : (e + 1) * unit.numel()] = unit
    bank = (bank_a, bank_b)
    state = {
        # The local experts' blocks: all that decode and non-SP prefill read.
        "bank": (
            tuple(b[: b.numel() // blocks * cnt] for b in bank)
            if blocks > cnt
            else bank
        ),
        "scale_bits": bits,
        "gs": (weights["w13_gs"].contiguous(), weights["w2_gs"].contiguous()),
        "normw": weights["post_norm_w"].contiguous(),
        "lo": lo,
        "cnt": cnt,
        "scratch": scratch,
        # Layers run serially on one stream: shared decode outputs.
        "outputs": get_buffer(_buffer_name(dev=dev, what="outputs"), dict),
    }
    if blocks > cnt:
        state["bank_x"] = bank
    moe_wgs_module(bits)
    payload_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in state["bank"]
    )
    if payload_bytes != PACKED_BYTES_PER_LAYER[bits]:
        raise RuntimeError(
            f"Muse shared MoE payload mismatch: {payload_bytes} != {PACKED_BYTES_PER_LAYER[bits]}"
        )
    torch.cuda.synchronize()
    return state


def _make_scratch(dev):
    """Zeroed once; the kernel re-zeroes what it uses."""
    return [
        torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),
        torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
        torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


def reserve_verify_row_keep(rows: int, device) -> None:
    """Before capture: the flags every verify graph's experts read, all set until a draft graph writes them."""
    global VERIFY_ROW_KEEP
    if MUSE_SPARK_VERIFY_ROW_CUT > 0 and VERIFY_ROW_KEEP is None:
        VERIFY_ROW_KEEP = torch.ones(rows, dtype=torch.bool, device=device)


def verify_row_keep(forward_batch, rows: int) -> Optional[torch.Tensor]:
    """VERIFY_ROW_KEEP's first ``rows`` flags in a DFLASH verify forward, else None."""
    keep = VERIFY_ROW_KEEP
    if (
        keep is None
        or forward_batch is None
        or rows > keep.shape[0]
        or not forward_batch.forward_mode.is_target_verify()
    ):
        return None
    return keep[:rows]


def run_experts(
    state,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    keep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One MoE layer; allocation-free when ``out`` is given. ``keep``: moe_wgs's per-token flags."""
    x = hidden_states.contiguous()
    M = x.shape[0]
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    if out is None:
        out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    else:
        assert out.shape == (M, HIDDEN) and out.dtype == torch.bfloat16
    if ids.data_ptr() & 15:  # routing reads 16 B at a time
        ids = ids.clone()
    use_pdl = MUSE_SPARK_PDL_CHAIN and M <= CHUNK_TOKENS and pdl_chain_on()
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        moe_wgs(
            x=x[m0:m1],
            topk_ids=ids[m0:m1],
            topk_weights=tw[m0:m1],
            out=out[m0:m1],
            bank=state["bank"],
            global_scales=state["gs"],
            post_norm_weight=state["normw"],
            scratch=state["scratch"],
            local_start=state["lo"],
            scale_bits=state["scale_bits"],
            use_pdl=use_pdl,
            keep=None if keep is None else keep[m0:m1],
        )
    return out


def prepare_conv_prefill(decode_state):
    # Compile and configure now: the caller frees the canonical weights next.
    moe_grouped_module(MOE_SMEM_SM90, decode_state["scale_bits"])
    return {"smem": MOE_SMEM_SM90}


def conv_prefill_forward(
    decode_state,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    pre_norm_delta: torch.Tensor,
    post_norm_delta: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
):
    """Run grouped experts on this layer's resident bank."""
    st = decode_state.get("conv_prefill")
    if st is None:
        raise RuntimeError("Muse prefill MoE was not prepared before dispatch")
    return moe_grouped(
        x=hidden_states.contiguous(),
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        pre_delta=pre_norm_delta.contiguous(),
        post_delta=post_norm_delta.contiguous(),
        bank=decode_state["bank"],
        global_scales=decode_state["gs"],
        local_start=decode_state["lo"],
        smem=st["smem"],
        scale_bits=decode_state["scale_bits"],
        out=out,
        tune=GEMM_PICK.get(
            (decode_state["scale_bits"], hidden_states.shape[0] >= GEMM_BIG_T), ()
        ),
    )


def _canonical_global_scale(scale: torch.Tensor, *, gate: bool) -> torch.Tensor:
    if gate and scale.ndim == 2:
        scale = scale[:, 0]
    return scale.reshape(-1).to(torch.float32).contiguous()


def _eligible_layer(layer: Any) -> bool:
    if (
        not MUSE_SPARK_MOE_ENABLED
        or _PREPARE_FAILED
        or not torch.cuda.is_available()
        or torch.version.hip is not None  # ROCm reports gfx90a as (9, 0)
    ):
        return False
    if torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0):
        return False
    return (
        layer._enable_spark_moe_layout
        and layer.use_marlin
        and layer.global_num_experts == N_EXPERTS_TOTAL
        and layer.num_local_experts == LOCAL_EXPERTS
        and layer.hidden_size == HIDDEN
        and layer.intermediate_size_per_partition == HIDDEN
        and layer.top_k == TOP_K
        and layer.params_dtype == torch.bfloat16
        and layer.quant_config.group_size == 16
        and layer.gate_up_proj.dtype == torch.uint8
        and layer.down_proj.dtype == torch.uint8
        and layer.gate_up_proj_weight_scale.dtype == torch.float8_e4m3fn
        and layer.down_proj_weight_scale.dtype == torch.float8_e4m3fn
        and layer.gate_up_proj_weight_scale_2.dtype == torch.float32
        and layer.down_proj_weight_scale_2.dtype == torch.float32
        and tuple(layer.gate_up_proj.shape) == (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 2)
        and tuple(layer.down_proj.shape) == (LOCAL_EXPERTS, HIDDEN, HIDDEN // 2)
        and tuple(layer.gate_up_proj_weight_scale.shape)
        == (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 16)
        and tuple(layer.down_proj_weight_scale.shape)
        == (LOCAL_EXPERTS, HIDDEN, HIDDEN // 16)
        and tuple(layer.gate_up_proj_weight_scale_2.shape) == (LOCAL_EXPERTS, 2)
        and tuple(layer.down_proj_weight_scale_2.shape) == (LOCAL_EXPERTS,)
    )


def _drop_canonical_parameters(layer: Any) -> None:
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
        "gate_up_proj_weight_scale_2",
        "down_proj_weight_scale_2",
        "gate_up_proj_input_scale",
        "down_proj_input_scale",
    ):
        if name in layer._parameters:
            del layer._parameters[name]
        elif hasattr(layer, name):
            delattr(layer, name)


@torch.no_grad()
def try_prepare_muse_spark_moe(layer: Any) -> bool:
    """Before Marlin repacking; True when the bank replaces Marlin's (canonical tensors freed)."""
    global _PREPARE_FAILED
    if not _eligible_layer(layer):
        return False
    post_norm = layer.post_expert_norm
    if (
        post_norm is None
        or post_norm.weight is None
        or post_norm.weight.dtype != torch.bfloat16
        or not post_norm.zero_centered_gamma
        or float(post_norm.gain_center) != 1.0
        or float(post_norm.eps) != 1e-8
    ):
        return False
    weights = {
        "w13": layer.gate_up_proj.detach(),
        "w13_sf": layer.gate_up_proj_weight_scale.detach(),
        # As stock Marlin: the gate global scale for both W13 halves (post RMSNorm removes the gain).
        "w13_gs": _canonical_global_scale(
            scale=layer.gate_up_proj_weight_scale_2.detach(), gate=True
        ),
        "w2": layer.down_proj.detach(),
        "w2_sf": layer.down_proj_weight_scale.detach(),
        "w2_gs": _canonical_global_scale(
            scale=layer.down_proj_weight_scale_2.detach(), gate=False
        ),
        "post_norm_w": post_norm._get_effective_weight().detach().contiguous(),
    }
    try:
        state = prepare(
            weights=weights,
            local_start=layer.local_expert_offset,
            local_count=layer.num_local_experts,
        )
        if MUSE_SPARK_CONV_PREFILL_ENABLED and state is not None:
            state["conv_prefill"] = prepare_conv_prefill(state)
    except Exception as e:  # before anything is freed
        _PREPARE_FAILED = True
        logger.warning(
            "Muse Spark MoE preparation failed, this and later layers keep stock Marlin: %.300r",
            e,
        )
        return False
    if state is None:
        logger.warning(
            "Muse Spark MoE: block scales outside 0x08..0x7E: this layer keeps stock Marlin"
        )
        return False
    if state["scale_bits"] == 8 and MUSE_SPARK_MOE_SCALES_6BIT:
        logger.info(
            "Muse Spark MoE: block scales below 0x40: this layer keeps 8-bit scales"
        )
    state["post_norm"] = post_norm
    object.__setattr__(layer, "_muse_spark_moe_state", state)
    if not MUSE_SPARK_CONV_PREFILL_ENABLED:
        return False  # decode only; Marlin runs prefill
    _drop_canonical_parameters(layer)
    return True


@torch.no_grad()
def log_muse_spark_memory(tag: str) -> None:
    """Allocator state on this rank."""
    if not MUSE_SPARK_LOG_MEMORY or not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    stats = torch.cuda.memory_stats()
    gib = 1 << 30
    free, _ = torch.cuda.mem_get_info()
    logger.info(
        "Muse Spark memory %s: allocated %.3f GiB, reserved %.3f GiB, inactive split %.3f GiB, driver free %.3f GiB",
        tag,
        torch.cuda.memory_allocated() / gib,
        torch.cuda.memory_reserved() / gib,
        (
            stats.get("inactive_split_bytes.large_pool.current", 0)
            + stats.get("inactive_split_bytes.small_pool.current", 0)
        )
        / gib,
        free / gib,
    )


# Builds of the grouped kernel with a deeper L2 prefetch and / or a 5-stage ring (MSP_* in moe_grouped.cuh): the same
# MMAs in the same order. The race keeps one per size class only if its output bits equal the default build's.
GEMM_TUNES = {"r5pf6": ("NSLOT=5", "L2PF=6"), "pf3": ("L2PF=3",), "r5": ("NSLOT=5",)}
GEMM_BIG_T = 2048  # size classes: first-turn chunks at or above, later turns below
GEMM_PICK: dict = {}  # (scale_bits, T >= GEMM_BIG_T) -> kept build
GEMM_RACE_T = (16384, 768)  # first-turn chunk and later-turn bucket
GEMM_RACE_ROUNDS = 8
GEMM_RACE_MIN_GAIN = 0.015  # below this a build is not kept (timing noise)
GEMM_RACE_BUDGET_S = 30.0  # no further build is compiled past this
_GEMM_RACED = set()


@torch.no_grad()
def _gemm_race(state, pre_delta: torch.Tensor, post_delta: torch.Tensor) -> None:
    """Once per rank and scale width, before graph capture: time GEMM_TUNES on this layer's bank and fill GEMM_PICK.

    Only a build whose every output equals the default build's bits on every raced size is eligible; one that fails
    to compile, launch or match is dropped. Logs one "MSPDIAG gm" line: microseconds per build and size (e = equal).
    """
    bits, dev, t0 = state["scale_bits"], state["bank"][0].device, time.monotonic()
    rank = state["lo"] // LOCAL_EXPERTS
    try:
        us, bad, built, parts = {}, set(), set(), []
        for T in GEMM_RACE_T:
            # xt, inter and y of the launch (bf16), plus headroom
            need = (T * TOP_K + 8192) * HIDDEN * 6 + (2 << 30)
            if torch.cuda.mem_get_info(dev)[0] < need:
                parts.append(f"{T}[mem]")
                continue
            gen = torch.Generator(device=dev).manual_seed(T)
            x = torch.randn((T, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
            # T local rows, skewed so that every tile width (32 .. 256 rows) occurs: expert j gets ~ (j + 1)^2 of them
            far = state["lo"] + LOCAL_EXPERTS  # another rank's experts fill the rest
            ids = torch.arange(far, far + TOP_K, device=dev) % N_EXPERTS_TOTAL
            ids = ids.to(torch.int32).repeat(T, 1)
            at = [0] * TOP_K
            for j in range(LOCAL_EXPERTS):
                n, k = T * (j + 1) ** 2 // 11440, j % TOP_K
                ids[at[k] : at[k] + n, k] = state["lo"] + j
                at[k] += n
            w = torch.rand((T, TOP_K), generator=gen, device=dev)

            def run(tune):
                out = moe_grouped(
                    x=x,
                    topk_ids=ids,
                    topk_weights=w,
                    pre_delta=pre_delta,
                    post_delta=post_delta,
                    bank=state["bank"],
                    global_scales=state["gs"],
                    local_start=state["lo"],
                    smem=MOE_SMEM_SM90,
                    scale_bits=bits,
                    tune=tune,
                )
                torch.cuda.synchronize(dev)
                return out.view(torch.int16)

            ref = run(())
            live = {"base": ()}
            for name, tune in GEMM_TUNES.items():
                late = name not in built and time.monotonic() - t0 > GEMM_RACE_BUDGET_S
                if name in bad or late:
                    bad.add(name)
                    continue
                built.add(name)
                try:  # first run: compile, launch
                    if not torch.equal(run(tune), ref):
                        raise ValueError(f"output bits differ at {T} tokens")
                    live[name] = tune
                except Exception as e:
                    bad.add(name)
                    logger.warning("MSPDIAG gm r%d %s: %.200r", rank, name, e)
            best = {}
            for _ in range(GEMM_RACE_ROUNDS):
                for name, tune in live.items():
                    torch.cuda.synchronize(dev)
                    t1 = time.perf_counter()
                    out = run(tune)
                    best[name] = min(best.get(name, 1e9), time.perf_counter() - t1)
                    if not torch.equal(out, ref):
                        bad.add(name)
            us[T] = best
            cells = [
                f"{n}={best[n] * 1e6:.0f}{'x' if n in bad else 'e'}"
                for n in ("base", *GEMM_TUNES)
                if n in best
            ]
            parts.append(f"{T}[{' '.join(cells)}]")
        picks = []
        for T, best in us.items():
            # "base" in bad: the default build itself is not repeatable
            ok = [n for n in best if n not in bad]
            name = min(ok, key=best.get) if "base" in ok else "base"
            if best[name] > best["base"] * (1.0 - GEMM_RACE_MIN_GAIN):
                name = "base"
            if name != "base":
                GEMM_PICK[(bits, T >= GEMM_BIG_T)] = GEMM_TUNES[name]
            picks.append(name)
        logger.info(
            "MSPDIAG gm r%d bits=%d s=%.1f pick=%s %s",
            rank,
            bits,
            time.monotonic() - t0,
            ",".join(picks) or "-",
            " ".join(parts),
        )
    except Exception as e:  # the default build serves
        for big in (False, True):
            GEMM_PICK.pop((bits, big), None)
        logger.warning("MSPDIAG gm r%d err: %.300r", rank, e)


def reserve_muse_spark_moe_outputs(
    layer: Any, token_counts, pre_expert_norm: Optional[Any] = None
) -> None:
    """Per-layer decode outputs, reserved before CUDA graph capture."""
    state = layer._muse_spark_moe_state
    if state is None:
        return
    if state.get("conv_prefill") is not None and _grouped_pre_norm(pre_expert_norm):
        deltas = _conv_norm_deltas(state=state, pre_norm=pre_expert_norm)
        if MUSE_SPARK_GEMM_RACE and state["scale_bits"] not in _GEMM_RACED:
            _GEMM_RACED.add(state["scale_bits"])
            _gemm_race(state, *deltas)
            torch.cuda.empty_cache()  # the race's buffers
    device = state["bank"][0].device
    outputs = state["outputs"]
    for count in sorted({int(n) for n in token_counts if 0 < int(n) <= CHUNK_TOKENS}):
        if count not in outputs:
            outputs[count] = torch.empty(
                (count, HIDDEN), dtype=torch.bfloat16, device=device
            )


@torch.no_grad()
def _conv_norm_deltas(state, pre_norm: Any):
    """BF16 d with fp32 (1 + d) == stock's BF16 effective weight; cached before graph capture."""
    key = (id(pre_norm), id(state["post_norm"]))
    cached = state.get("conv_norm_deltas")
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    deltas = []
    for norm in (pre_norm, state["post_norm"]):
        eff = norm._get_effective_weight().to(torch.bfloat16)
        delta = (eff.float() - 1.0).to(torch.bfloat16)
        if not torch.equal((delta.float() + 1.0).to(torch.bfloat16), eff):
            delta = norm.weight.detach().to(torch.bfloat16)
        deltas.append(delta.contiguous())
    state["conv_norm_deltas"] = (key, deltas[0], deltas[1])
    return deltas[0], deltas[1]


def _grouped_pre_norm(norm: Any) -> bool:
    return (
        norm is not None
        and norm.weight is not None
        and norm.weight.dtype == torch.bfloat16
        and norm.zero_centered_gamma
        and float(norm.gain_center) == 1.0
        and float(norm.eps) == 1e-5
    )


def try_muse_spark_moe_forward(
    layer: Any,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm: Any,
    pre_expert_norm: Optional[Any] = None,
    *,
    use_custom_kernel: bool = False,
    use_shared_prefill: bool = False,
    row_keep: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Local expert sum, or ``None`` for stock Marlin. ``row_keep``: VERIFY_ROW_KEEP rows (decode kernel only)."""
    state = layer._muse_spark_moe_state
    if state is None:
        return None
    conv = state.get("conv_prefill") is not None
    if conv:
        # No Marlin bank: pick a custom path by size and by the pre norm the grouped kernel fuses.
        use_shared_prefill = (
            hidden_states.shape[0] * TOP_K
            >= MUSE_SPARK_CONV_PREFILL_ROWS_PER_EXPERT * N_EXPERTS_TOTAL
            and _grouped_pre_norm(pre_expert_norm)
        )
        use_custom_kernel = not use_shared_prefill
    elif not use_custom_kernel:
        return None
    else:
        use_shared_prefill = False
    if post_expert_norm is not state["post_norm"]:
        raise RuntimeError("Muse Spark MoE post-expert norm changed after packing")
    if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[-1] != HIDDEN:
        raise RuntimeError("Muse Spark MoE requires BF16 [M,4096] activations")
    if topk_ids.shape != (hidden_states.shape[0], TOP_K):
        raise RuntimeError("Muse Spark MoE requires exactly 8 routed experts")
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        raise RuntimeError("Muse Spark MoE requires contiguous INT32 route IDs")
    if topk_scores.dtype != torch.float32 or not topk_scores.is_contiguous():
        raise RuntimeError("Muse Spark MoE requires contiguous FP32 route weights")
    if pre_expert_norm is not None:
        if use_shared_prefill:
            pre_delta, post_delta = _conv_norm_deltas(
                state=state, pre_norm=pre_expert_norm
            )
            return conv_prefill_forward(
                decode_state=state,
                hidden_states=hidden_states,
                topk_weights=topk_scores,
                topk_ids=topk_ids,
                pre_norm_delta=pre_delta,
                post_norm_delta=post_delta,
            )
        hidden_states = chain_pre_norm(hidden_states, pre_expert_norm)
    hidden_states = hidden_states.contiguous()
    count = hidden_states.shape[0]
    if count == 0:
        return hidden_states.new_zeros((0, HIDDEN))
    out = state["outputs"].get(count)
    return run_experts(
        state, hidden_states, topk_ids, topk_scores, out=out, keep=row_keep
    )
