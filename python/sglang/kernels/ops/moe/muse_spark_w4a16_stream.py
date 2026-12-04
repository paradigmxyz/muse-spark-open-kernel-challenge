"""Routed experts for Muse Spark decode / verify batches as one persistent weight-streaming kernel (SM90).

The kernel (jit/csrc/moe/muse_spark_w4a16_stream.cuh) reads a rank's NVFP4 experts in its own layout, built once at
load by `repack_experts`. The repack is lossless: every E2M1 code and E4M3 block scale is kept, only re-encoded (a
GF(2) bijection on each 32-bit word of codes, scales as unsigned E5M3) so the kernel dequantizes with a few bit
operations per BF16 pair. One call runs routing, GEMM1 + SiLU-and-mul, GEMM2, the post-expert RMSNorm and the
routing-weighted sum.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
NUM_LOCAL_EXPERTS = 32
# Tokens per kernel launch; longer batches run as consecutive launches.
MAX_TOKENS = 256
# From here on muse_spark_w4a16_stream_dense (BF16 GEMMs over experts dequantized on the fly) is faster; measured
# on H200 against 256-token launches (14 launches ~ one dequant pass of every expert).
DENSE_TOKENS = 3584

_KS = 16  # k stages per row block (4096 / 256)
_STAGE_W = 18432  # bytes per weight stage: 128 rows x 256 k codes (16 KB) + their block scales (2 KB)
_WIDE_TOKENS = 128  # from this many tokens the kernel runs 64-token tiles over gathered activations
_GATHER_TOKENS = 64
_M_POS = (6, 7, 8, 15, 22, 23, 24, 31)
# Operand i of a code word is XOR over these transforms of the word, masked to _M_POS:
# a shift (negative: right) or, from 100 on, a left rotation by (value - 100). Must match dec4 in the kernel.
_TERMS = ((0,), (6,), (2, -6), (112,))


class StreamExperts(msgspec.Struct, frozen=True):
    """One rank's experts in the kernel's layout; w1 / w2: [32, row blocks, 16, 18432] uint8, gs: [32] fp32."""

    w1: torch.Tensor
    w2: torch.Tensor
    gs1: torch.Tensor
    gs2: torch.Tensor
    # host copies of gs1 / gs2 times 128 (the dequantized weights are W / 128), for the dense path's GEMM alpha
    alpha1: tuple[float, ...]
    alpha2: tuple[float, ...]


def is_supported(
    *,
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
) -> bool:
    return (
        torch.cuda.get_device_capability(device) == (9, 0)
        and hidden_size == HIDDEN
        and intermediate_size == INTERMEDIATE
        and num_local_experts == NUM_LOCAL_EXPERTS
        and top_k == TOP_K
    )


@cache_once
def _module() -> Module:
    return load_jit(
        "muse_spark_w4a16_stream",
        cuda_files=["moe/muse_spark_w4a16_stream.cuh"],
        cuda_wrappers=[
            ("forward", "muse_spark_w4a16_stream_forward"),
            ("dequant", "muse_spark_w4a16_dequant"),
        ],
    )


@functools.cache
def _decode_masks() -> tuple[tuple[int, ...], ...]:
    """For each of the 32 code-word bits, the masks of the 4 operand words whose XOR gives it (inverse of dec4)."""
    rows = []
    for terms in _TERMS:
        for p in _M_POS:
            v = 0
            for sh in terms:
                q = (p - (sh - 100)) % 32 if sh >= 100 else p - sh
                if 0 <= q < 32:
                    v ^= 1 << q
            rows.append(v)
    aug = [(rows[i], 1 << i) for i in range(32)]
    for col in range(32):
        piv = next(i for i in range(col, 32) if aug[i][0] >> col & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for i in range(32):
            if i != col and aug[i][0] >> col & 1:
                aug[i] = (aug[i][0] ^ aug[col][0], aug[i][1] ^ aug[col][1])
    masks = []
    for i in range(32):
        assert aug[i][0] == 1 << i
        m = [0, 0, 0, 0]
        for q in range(32):
            if aug[i][1] >> q & 1:
                m[q // 8] |= 1 << _M_POS[q % 8]
        masks.append(tuple(m))
    return tuple(masks)


@functools.cache
def _e5m3_codes() -> tuple[int, ...]:
    """E4M3 magnitude byte -> unsigned E5M3 code with the same value (subnormals normalized); 127 (NaN) -> -1."""
    lut = []
    subnormal = {1: (13, 0), 2: (14, 0), 3: (14, 4), 4: (15, 0), 5: (15, 2), 6: (15, 4), 7: (15, 6)}
    for b in range(128):
        e, m = b >> 3, b & 7
        if b == 0:
            lut.append(0)
        elif b == 127:
            lut.append(-1)
        elif e > 0:
            lut.append(((e + 15) << 3) | m)
        else:
            se, sm = subnormal[m]
            lut.append((se << 3) | sm)
    return tuple(lut)


def _scale_words(sc: torch.Tensor) -> torch.Tensor:
    """[..., half, jlo] E5M3 codes -> the 4 bytes of each nibble-rotated scale word (see scale_pair in the kernel)."""
    a, b, c, d = sc[..., 0, 0].long(), sc[..., 0, 1].long(), sc[..., 1, 0].long(), sc[..., 1, 1].long()
    x = (a << 4) | (b >> 4) | ((b & 15) << 28) | ((d & 15) << 12) | ((d >> 4) << 16) | (c << 20)
    x = torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)
    return x.view(torch.uint8).reshape(*sc.shape[:-2], 4)


def _pack_matrix(codes: torch.Tensor, block_scales: torch.Tensor, perm: torch.Tensor, row_blocks: int) -> torch.Tensor:
    """One expert matrix: codes uint8 [N, 2048] (two E2M1 per byte), scales E4M3 [N, 256] -> [row_blocks, 16, 18432]."""
    dev = codes.device
    masks = torch.tensor(_decode_masks(), dtype=torch.int64, device=dev)
    lut = torch.tensor(_e5m3_codes(), dtype=torch.int64, device=dev)
    q = codes[perm]
    nib = torch.stack((q & 15, q >> 4), -1).reshape(q.shape[0], 4096)
    s = block_scales[perm].view(torch.uint8)
    neg = (s >> 7).to(torch.uint8)
    mag = (s & 0x7F).long()
    v = lut[mag]
    if bool((v < 0).any()):
        raise ValueError("NaN NVFP4 block scale")
    # a negative scale moves into the codes' sign bits; a zero scale zeroes its codes (-0 * x == 0 either way)
    nib = nib ^ (neg.repeat_interleave(16, dim=1) << 3)
    nib = torch.where(mag.eq(0).repeat_interleave(16, dim=1), torch.zeros_like(nib), nib)
    # codes: [rb, warp, row, ks, kb, j, kk] -> [rb, ks, warp, kb, j, row, kk]
    n7 = nib.reshape(row_blocks, 8, 16, _KS, 4, 4, 16).permute(0, 3, 1, 4, 5, 2, 6)
    lane = torch.arange(32, device=dev)
    g, qd = lane // 4, lane % 4
    mi = torch.stack((g, g, g + 8, g + 8, g, g, g + 8, g + 8), -1)
    ki = torch.stack((2 * qd, 2 * qd + 1, 2 * qd, 2 * qd + 1, 2 * qd + 8, 2 * qd + 9, 2 * qd + 8, 2 * qd + 9), -1)
    a = n7[..., mi, ki].to(torch.int64)  # the mma.sync A-fragment order: [rb, ks, warp, kb, j, lane, 8]
    half = ((a >> 3) & 1) << 15 | (a & 7) << 6
    operands = [half[..., 2 * i] | (half[..., 2 * i + 1] << 16) for i in range(4)]
    word = torch.zeros_like(operands[0])
    for bit in range(32):
        x = functools.reduce(torch.bitwise_xor, (operands[i] & int(masks[bit, i]) for i in range(4)))
        for sh in (16, 8, 4, 2, 1):
            x = x ^ (x >> sh)
        word |= (x & 1) << bit
    word = torch.where(word >= 2**31, word - 2**32, word)
    word = word.permute(0, 1, 2, 3, 5, 4).contiguous().to(torch.int32)  # [rb, ks, warp, kb, lane, j]
    code_bytes = word.view(torch.uint8).reshape(row_blocks, _KS, 16384)
    # scales: [rb, warp, row, ks, kb, j] -> words of {row g, g + 8} x {k16 block pairs}
    v6 = v.reshape(row_blocks, 8, 16, _KS, 4, 4).permute(0, 3, 1, 4, 2, 5).to(torch.int32)
    sc = v6.reshape(row_blocks, _KS, 8, 4, 2, 8, 2, 2).permute(0, 1, 2, 3, 5, 6, 4, 7)
    scale_bytes = _scale_words(sc).to(torch.uint8).reshape(row_blocks, _KS, 2048)
    return torch.cat((code_bytes, scale_bytes), dim=-1).contiguous()


@torch.no_grad()
def repack_experts(
    *,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    gate_up_global_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    down_global_scale: torch.Tensor,
) -> StreamExperts:
    """Repack a rank's checkpoint experts: gate_up [E, 2I, H / 2] uint8 (gate rows, then up rows), scales E4M3
    [E, 2I, H / 16]; down [E, H, I / 2], [E, H, I / 16]. Global scales are per expert, gate column first."""
    dev = gate_up.device
    n_exp = gate_up.shape[0]
    j = torch.arange(INTERMEDIATE, device=dev).view(64, 8, 8)
    # each warp's 16 rows of a GEMM1 row block: 8 gate rows, then the same 8 columns' up rows
    perm1 = torch.cat((j, j + INTERMEDIATE), dim=-1).reshape(-1)
    perm2 = torch.arange(HIDDEN, device=dev)
    w1 = torch.empty((n_exp, 64, _KS, _STAGE_W), dtype=torch.uint8, device=dev)
    w2 = torch.empty((n_exp, 32, _KS, _STAGE_W), dtype=torch.uint8, device=dev)
    for e in range(n_exp):
        w1[e] = _pack_matrix(gate_up[e], gate_up_scale[e], perm1, 64)
        w2[e] = _pack_matrix(down[e], down_scale[e], perm2, 32)
    # One global scale per expert, rounded to BF16, as stock's Marlin path applies it; the post-expert norm cancels
    # the gate/up ratio this drops.
    gs1 = gate_up_global_scale.reshape(n_exp, -1)[:, 0].to(torch.bfloat16).float().contiguous()
    gs2 = down_global_scale.reshape(n_exp).to(torch.bfloat16).float().contiguous()
    return StreamExperts(
        w1=w1,
        w2=w2,
        gs1=gs1,
        gs2=gs2,
        alpha1=tuple((gs1 * 128).tolist()),
        alpha2=tuple((gs2 * 128).tolist()),
    )


class _Scratch(msgspec.Struct, frozen=True):
    """Per-device buffers shared by every layer (calls are stream-ordered); the counters reset themselves."""

    num_sms: int
    yacc: torch.Tensor
    ss: torch.Tensor
    done: torch.Tensor
    sync: torch.Tensor
    tcnt: torch.Tensor
    acc1: torch.Tensor
    acc2: torch.Tensor
    maxtiles: int


@functools.cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device)


@functools.cache
def _scratch(device: torch.device) -> _Scratch:
    max_slots = MAX_TOKENS * TOP_K + 256
    # split-tile partial sums: only launches of <= 8 tokens split tiles, into at most 4 pieces
    blocks_small = (8 * TOP_K + 32 * 8) // 8
    maxtiles = 64 * (32 + MAX_TOKENS)
    return _Scratch(
        num_sms=torch.cuda.get_device_properties(device).multi_processor_count,
        # GEMM2 pieces of 9-127-token launches accumulate here; zeroed again by the finalize that reads it
        yacc=torch.zeros((1024 * HIDDEN,), dtype=torch.float32, device=device),
        ss=torch.zeros((max_slots,), dtype=torch.float32, device=device),
        done=torch.zeros((64,), dtype=torch.int32, device=device),
        sync=torch.zeros((4,), dtype=torch.int32, device=device),
        tcnt=torch.zeros((2 * maxtiles * 16,), dtype=torch.int32, device=device),
        acc1=torch.empty((3 * blocks_small * 64 * 8 * 32 * 4,), dtype=torch.float32, device=device),
        acc2=torch.empty((3 * blocks_small * 32 * 8 * 32 * 4,), dtype=torch.float32, device=device),
        maxtiles=maxtiles,
    )


def muse_spark_w4a16_stream(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    experts: StreamExperts,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
) -> torch.Tensor:
    """sum_k topk_weights[t, k] * rms_norm(norm_weight * expert_k(x[t])) over this rank's experts (eps 1e-8).

    hidden_states [T, 4096] bf16 (after the pre-expert norm), topk_ids [T, 8] global expert ids, topk_weights [T, 8];
    norm_weight [4096] fp32, the post-expert norm's effective weight. Returns [T, 4096] bf16.
    """
    num_tokens = hidden_states.shape[0]
    if num_tokens <= MAX_TOKENS:
        if num_tokens == 0:
            return hidden_states.new_empty((0, HIDDEN))
        return _launch(hidden_states, topk_weights, topk_ids, experts=experts, norm_weight=norm_weight,
                       local_expert_offset=local_expert_offset)
    # equal chunks, so the last one is not a sliver
    chunk = -(-num_tokens // -(-num_tokens // MAX_TOKENS))
    return torch.cat([
        _launch(hidden_states[i : i + chunk], topk_weights[i : i + chunk], topk_ids[i : i + chunk], experts=experts,
                norm_weight=norm_weight, local_expert_offset=local_expert_offset)
        for i in range(0, num_tokens, chunk)
    ])


def _launch(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    experts: StreamExperts,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    dev = hidden_states.device
    scratch = _scratch(dev)
    gather = num_tokens >= _GATHER_TOKENS
    max_slots = num_tokens * TOP_K + (256 if num_tokens >= _WIDE_TOKENS else 0)
    out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    xs = torch.empty((max_slots * HIDDEN if gather else 8,), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((max_slots * HIDDEN,), dtype=torch.bfloat16, device=dev)
    y = torch.empty((max_slots * HIDDEN,), dtype=torch.bfloat16, device=dev)
    _module().forward(
        hidden_states.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        experts.w1,
        experts.w2,
        experts.gs1,
        experts.gs2,
        norm_weight,
        out,
        xs,
        inter,
        y,
        scratch.ss,
        scratch.acc1,
        scratch.acc2,
        scratch.tcnt,
        scratch.done,
        scratch.sync,
        scratch.yacc,
        local_expert_offset,
        scratch.num_sms,
        int(gather),
        scratch.maxtiles,
    )
    return out


def muse_spark_w4a16_stream_dense(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    experts: StreamExperts,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
) -> torch.Tensor:
    """muse_spark_w4a16_stream for prefill chunks: per local expert, dequantize to BF16 and run cuBLAS GEMMs.

    Reads the routing on the host, so it cannot be captured; under capture it falls back to muse_spark_w4a16_stream.
    """
    if torch.cuda.is_current_stream_capturing():
        return muse_spark_w4a16_stream(hidden_states, topk_weights, topk_ids, experts=experts,
                                       norm_weight=norm_weight, local_expert_offset=local_expert_offset)
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum

    num_tokens = hidden_states.shape[0]
    dev = hidden_states.device
    local = topk_ids.to(torch.int64) - local_expert_offset
    local = torch.where((local >= 0) & (local < NUM_LOCAL_EXPERTS), local, -1)
    flat = local.reshape(-1)
    order = torch.argsort(torch.where(flat < 0, NUM_LOCAL_EXPERTS, flat), stable=True)
    counts = torch.bincount(flat + 1, minlength=NUM_LOCAL_EXPERTS + 1)[1:].tolist()
    active = [(e, n) for e, n in enumerate(counts) if n]
    routed = order[: sum(counts)]
    # this rank's routes grouped by expert: one gather in, one scatter out
    xs = hidden_states[routed // TOP_K]
    ys = torch.empty_like(xs)
    y = torch.empty((num_tokens * TOP_K, HIDDEN), dtype=torch.bfloat16, device=dev)
    # two weight buffers: a side stream dequantizes the next expert while this one's GEMMs run
    bufs = [
        (torch.empty((1, 2 * INTERMEDIATE, HIDDEN), dtype=torch.bfloat16, device=dev),
         torch.empty((1, HIDDEN, INTERMEDIATE), dtype=torch.bfloat16, device=dev))
        for _ in range(2)
    ]
    ready = [torch.cuda.Event() for _ in range(2)]
    free = [torch.cuda.Event() for _ in range(2)]
    main, side = torch.cuda.current_stream(dev), _side_stream(dev)
    side.wait_stream(main)
    mod = _module()

    def dequant(i: int) -> None:
        e = active[i][0]
        with torch.cuda.stream(side):
            if i >= 2:
                side.wait_event(free[i % 2])
            mod.dequant(experts.w1[e : e + 1], bufs[i % 2][0], 1)
            mod.dequant(experts.w2[e : e + 1], bufs[i % 2][1], 0)
            ready[i % 2].record(side)

    if active:
        dequant(0)
    start = 0
    for i, (e, n) in enumerate(active):
        if i + 1 < len(active):
            dequant(i + 1)
        main.wait_event(ready[i % 2])
        w1, w2 = bufs[i % 2]
        h = torch.addmm(xs.new_empty(()), xs[start : start + n], w1[0].t(), beta=0, alpha=experts.alpha1[e])
        torch.addmm(ys.new_empty(()), silu_and_mul(h), w2[0].t(), beta=0, alpha=experts.alpha2[e],
                    out=ys[start : start + n])
        free[i % 2].record(main)
        start += n
    y[routed] = ys
    return fused_post_expert_norm_weighted_sum(
        y.view(num_tokens, TOP_K, HIDDEN),
        topk_weights,
        norm_weight=norm_weight.to(torch.bfloat16),
        eps=1e-8,
        weight_first=True,
        slot_expert_ids=local.to(torch.int32),
    )
