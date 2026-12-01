"""Routed NVFP4 experts on Hopper from one lossless weight bank, at any token count.

Derived from adrian's Muse Spark open kernels (Apache-2.0).
Changes (row 25): routing ids outside [0, num_experts) are dropped in _route_kernel and counted (bad_id_poll);
the permute never writes a slot at or past n_routes (belt and braces; it cannot fire with consistent counts). bad_id_poll never blocks the host (review 3).
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

W4_KB = 4096 // 64  # k blocks of 64
W4_CHUNK = 2304  # one m64 weight tile's k block: 2048 B of code words, 256 B of E4M3 scales
_DIM = 4096
_LOCAL_EXPERTS = 32  # the kernel's shared memory holds this many expert offsets and scales
_TOP_K = 8
_MAX_ROWS = 131072  # Sizes the kernel's counters: 16384 tokens of 8 routes, the largest prefill chunk.
_NARROW_MAX_TOKENS = 256  # Measured on H200: the narrow build gains up to here and loses at 512.

logger = logging.getLogger(__name__)
# row 25: routing ids outside [0, num_experts) seen by _route_kernel on this device since start (int32 [1] per
# device, made at weight load so CUDA graphs capture a fixed address). Read only by bad_id_poll, outside graphs.
_BAD_IDS: dict = {}
_BAD_POLL = {"seen": 0, "at": 0.0, "host": None, "done": None}
_BAD_POLL_S = float(os.environ.get("SGLANG_W4MOE_BAD_ID_POLL_S", "10"))


def _bad_ids(device) -> torch.Tensor:
    t = _BAD_IDS.get(device)
    if t is None:  # banks made outside nvfp4_w4moe_prepare (tests): eager only
        t = _BAD_IDS[device] = torch.zeros(1, dtype=torch.int32, device=device)
    return t


def bad_id_poll() -> None:
    """Log (on this rank) when the count of out-of-range routing ids has grown; at most every SGLANG_W4MOE_BAD_ID_POLL_S.

    Never blocks the host: each poll reads the copy the previous poll started (if it has landed) and starts the
    next one with a non-blocking copy into pinned memory, so the scheduler stream's wait on the forward in flight
    can't stall the event loop. The count lags by one poll interval; the counter is monotone, so that's harmless."""
    if not _BAD_IDS or _BAD_POLL_S <= 0:
        return
    now = time.monotonic()
    if now - _BAD_POLL["at"] < _BAD_POLL_S:
        return
    _BAD_POLL["at"] = now
    host, done = _BAD_POLL["host"], _BAD_POLL["done"]
    if done is not None:
        if not done.query():
            return  # previous copy still queued behind the forward; try again next interval
        n = int(host.sum())
        if n != _BAD_POLL["seen"]:
            logger.warning(
                "w4moe: %d routing ids outside [0, num_experts) since start (+%d), dropped",
                n, n - _BAD_POLL["seen"],
            )
            _BAD_POLL["seen"] = n
    counters = list(_BAD_IDS.values())
    if host is None or host.numel() != len(counters):
        host = _BAD_POLL["host"] = torch.zeros(len(counters), dtype=torch.int32, pin_memory=True)
    for i, t in enumerate(counters):
        host[i : i + 1].copy_(t, non_blocking=True)
    done = _BAD_POLL["done"] = torch.cuda.Event()
    done.record()


def nvfp4_w4moe_supports(
    *, hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int
) -> bool:
    return (
        hidden_size == _DIM
        and intermediate_size == _DIM
        and num_local_experts == _LOCAL_EXPERTS
        and top_k == _TOP_K
    )


class NvFp4W4MoeBank(msgspec.Struct, frozen=True):
    """Repacked weights and the kernel's scratch counters of one MoE layer."""

    w13: torch.Tensor  # uint8 [32, 64, 64, 4608]: pairs of m64 tiles per k block
    w2: torch.Tensor  # uint8 [32, 32, 64, 4608]
    g13: torch.Tensor  # fp32 [32]; includes 2^8, a factor the code decode leaves
    g2: torch.Tensor  # fp32 [32]
    ctl: torch.Tensor  # int32, zero between launches
    counts: torch.Tensor  # int32 [32] routes per local expert, zero between calls
    grid: int  # CTAs: one per SM


@cache_once
def _jit_nvfp4_w4moe_module(narrow: bool) -> Module:
    return load_jit(
        "nvfp4_w4moe_narrow" if narrow else "nvfp4_w4moe",
        cuda_files=["moe/nvfp4_w4moe.cuh"],
        cuda_wrappers=[("nvfp4_w4moe_run", "nvfp4_w4moe_run")],
        # SwiGLU's exp and division, in the epilogues.
        extra_cuda_cflags=["--use_fast_math", f"-DSGL_W4MOE_NARROW={int(narrow)}"],
        extra_ldflags=["-lcuda"],
    )


def _unpack_codes(packed):
    p = packed.view(torch.uint8)
    return torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)


# Code words: decode_word computes register r's meaningful bits (_MBITS of each BF16x2 register) as a GF(2)-linear
# map F of the 32-bit word (the views below: shifts, xor-combined). The packer stores w = F^-1 T, T = the target bits.
_MBITS = [6, 7, 8, 15, 22, 23, 24, 31]
_VIEWS = [
    [("shl", 0)],
    [("shl", 3)],
    [("shl", 1), ("shl", 6)],
    [("shl", 2), ("shr", 3)],
]


def _decode_matrix():
    """Rows: output bit j = 8 r + i (register r, bit _MBITS[i]) as a 32-bit mask over input word bits."""
    rows = []
    for vs in _VIEWS:
        for p in _MBITS:
            m = 0
            for kind, k in vs:
                q = p - k if kind == "shl" else p + k
                if 0 <= q < 32:
                    m ^= 1 << q
            rows.append(m)
    return rows


def _gf2_inverse(rows):
    """Inverse of a 32x32 GF(2) matrix given as row masks: returns rows of F^-1 (input bit q = parity(T & inv[q]))."""
    n = len(rows)
    a = [(rows[i], 1 << i) for i in range(n)]
    for col in range(n):
        piv = next(i for i in range(col, n) if a[i][0] >> col & 1)
        a[col], a[piv] = a[piv], a[col]
        for i in range(n):
            if i != col and a[i][0] >> col & 1:
                a[i] = (a[i][0] ^ a[col][0], a[i][1] ^ a[col][1])
    return [a[q][1] for q in range(n)]


_FINV = _gf2_inverse(_decode_matrix())


def _target_bits(lo, hi):
    """lo / hi codes [..., 4 registers] -> T (int64): bit 8 r + i is bit _MBITS[i] of register r's BF16 pair
    (lo: magnitude at 6-8, sign at 15; hi: magnitude at 22-24, sign at 31)."""
    t = 0
    for r in range(4):
        for i in range(4):
            t = (
                t
                + (((lo[..., r] >> i) & 1) << (8 * r + i))
                + (((hi[..., r] >> i) & 1) << (8 * r + 4 + i))
            )
    return t


def _parity(x):
    for sh in (32, 16, 8, 4, 2, 1):
        x = x ^ (x >> sh)
    return x & 1


def _encode(t):
    """w = F^-1 T over GF(2), elementwise on an int64 tensor of 32-bit targets."""
    w = 0
    for q, row in enumerate(_FINV):
        w = w + (_parity(t & row) << q)
    return w


def pack_weights(w, sf, swiglu):
    """w uint8 [E, N, K/2], sf e4m3 [E, N, K/16] -> chunks uint8 [E, NT, W4_KB, W4_CHUNK] (lossless).

    Weight tile t is one m64 tile. Row w*16+i (i < 8) / w*16+8+i of the tile:
      SwiGLU: gate / up of feature 32t + 8w + i     (N rows = gate [0, N/2) then up [N/2, N))
      plain:  features 64t + 16w + i / 64t + 16w + 8 + i
    Per k block: thread tid's 4 code words (k16 steps) at tid * 16, then the E4M3 scale bytes for rows r and r + 8 of
    each (warp, quad). Value-preserving canonicalization for the kernel's scale conversion (scales_bf16): a negative
    scale's sign moves into its block's codes (-s * c = s * -c) and a zero-scale block's codes become +0 (its values are
    0 either way), so every stored scale is a non-negative E4M3 byte.
    """
    E, N, _ = w.shape
    dev = w.device
    codes = _unpack_codes(w)
    wq = torch.arange(4, device=dev)[:, None]
    i8 = torch.arange(8, device=dev)[None, :]
    if swiglu:
        half = N // 2
        NT = half // 32
        t = torch.arange(NT, device=dev)[:, None, None]
        feat = 32 * t + (8 * wq + i8)[None]  # [NT, 4, 8]
        rows = torch.cat((feat, feat + half), dim=2)  # [NT, 4, 16]: i<8 gate, i>=8 up
    else:
        NT = N // 64
        t = torch.arange(NT, device=dev)[:, None, None]
        f0 = 64 * t + (16 * wq + i8)[None]
        rows = torch.cat((f0, f0 + 8), dim=2)
    rows = rows.reshape(NT, 64)  # tile row index -> weight row
    tid = torch.arange(128, device=dev)
    warp, lane = tid // 32, tid % 32
    rr = warp * 16 + lane // 4
    cc = (lane % 4) * 2
    reg_row = torch.tensor([0, 8, 0, 8], device=dev)
    reg_col = torch.tensor([0, 0, 8, 8], device=dev)
    kb = torch.arange(W4_KB, device=dev)
    s = torch.arange(4, device=dev)
    col = (
        kb[:, None, None, None] * 64
        + s[None, :, None, None] * 16
        + cc[None, None, :, None]
        + reg_col
    )  # [kb, s, tid, reg]
    # Gather indices, the same for every expert. Codes: [NT, W4_KB, step, tid, register] weight row and column.
    g = rows[:, rr[:, None] + reg_row[None, :]][:, None, None].expand(
        NT, W4_KB, 4, 128, 4
    )
    cl = col[None].expand(NT, W4_KB, 4, 128, 4)
    # Scales: [NT, W4_KB, (warp, quad), group] weight rows r / r + 8 and scale group.
    grp = (kb[:, None] * 4 + torch.arange(4, device=dev)[None, :])[
        None, :, None, :
    ].expand(NT, W4_KB, 32, 4)
    r0 = rows[:, (wq * 16 + i8).reshape(-1)][:, None, :, None].expand(NT, W4_KB, 32, 4)
    r8 = rows[:, (wq * 16 + i8 + 8).reshape(-1)][:, None, :, None].expand(
        NT, W4_KB, 32, 4
    )
    out = torch.empty((E, NT, W4_KB, W4_CHUNK), dtype=torch.uint8, device=dev)
    if torch.isnan(
        sf.float()
    ).any():  # invalid NVFP4; scales_bf16 would also corrupt the NaN's partner scale
        raise ValueError("NaN block scale in the expert weights")
    for e in range(E):
        sfb = sf[e].view(torch.uint8)
        blocks = codes[e].view(N, -1, 16)
        blocks = torch.where(
            ((sfb & 0x80) != 0)[..., None], blocks ^ 8, blocks
        )  # sign into the codes
        blocks = torch.where(
            ((sfb & 0x7F) == 0)[..., None], torch.zeros_like(blocks), blocks
        )
        ce = blocks.view(N, -1)
        sfe = sfb & 0x7F
        word = _encode(
            _target_bits(ce[g, cl].to(torch.int64), ce[g, cl + 1].to(torch.int64))
        )  # [NT, W4_KB, s, tid]
        wb = (word - (word >= 2**31).to(torch.int64) * 2**32).to(torch.int32)
        out[e, :, :, :2048] = (
            wb.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(NT, W4_KB, 2048)
        )
        sc = torch.stack((sfe[r0, grp], sfe[r8, grp]), dim=-2)
        out[e, :, :, 2048:] = sc.contiguous().reshape(NT, W4_KB, 256)
    return out


def pack_pairs(w, sf, swiglu):
    """Tiles regrouped as pairs: [E, NT/2, W4_KB, 2 * W4_CHUNK] (tile 2t then 2t+1 per k block)."""
    t = pack_weights(w, sf, swiglu)  # [E, NT, W4_KB, W4_CHUNK]
    E, NT = t.shape[:2]
    pairs = t.view(E, NT // 2, 2, W4_KB, W4_CHUNK).permute(0, 1, 3, 2, 4)
    return pairs.contiguous().view(E, NT // 2, W4_KB, 2 * W4_CHUNK)


def nvfp4_w4moe_prepare(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> NvFp4W4MoeBank:
    """Repack NVFP4 experts as the loader holds them; each global scale is [num_experts] fp32."""
    device = w13.device
    bank = NvFp4W4MoeBank(
        w13=pack_pairs(w13, w13_scale, swiglu=True),
        w2=pack_pairs(w2, w2_scale, swiglu=False),
        g13=(w13_global_scale.float() * 256.0).contiguous(),
        g2=(w2_global_scale.float() * 256.0).contiguous(),
        ctl=torch.zeros(2 + _MAX_ROWS // 256 + _LOCAL_EXPERTS, dtype=torch.int32, device=device),
        counts=torch.zeros(_LOCAL_EXPERTS, dtype=torch.int32, device=device),
        grid=torch.cuda.get_device_properties(device).multi_processor_count,
    )
    if device not in _BAD_IDS:
        _BAD_IDS[device] = torch.zeros(1, dtype=torch.int32, device=device)
    _jit_nvfp4_w4moe_module(narrow=False)
    _jit_nvfp4_w4moe_module(narrow=True)
    return bank


@triton.jit
def _route_kernel(
    ids_ptr,
    code_ptr,
    counts_ptr,
    bad_ptr,
    local_start,
    NE: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """Each local route's rank within its expert (an atomic count), coded e * 65536 + rank; others -1."""
    t = tl.program_id(0)
    ks = tl.arange(0, TOPK)
    ids = tl.load(ids_ptr + t * TOPK + ks)
    # row 25: an id outside [0, NE) (NaN router logits, garbage rows) used to give e < 0 under C-style %, count as
    # local and atomic_add before counts (into the bank's ctl), poisoning later calls. Such ids are now dropped.
    valid = (ids >= 0) & (ids < NE)
    nbad = tl.sum((~valid).to(tl.int32), axis=0)
    if nbad > 0:
        tl.atomic_add(bad_ptr, nbad)
    e = (ids - local_start + NE) % NE
    local = valid & (e >= 0) & (e < E)
    rank = tl.atomic_add(
        counts_ptr + tl.where(local, e, 0), tl.full((TOPK,), 1, tl.int32), mask=local
    )
    tl.store(code_ptr + t * TOPK + ks, tl.where(local, e * 65536 + rank, -1))


@triton.jit
def _permute_kernel(
    x_ptr,
    code_ptr,
    counts_ptr,
    slot_ptr,
    layout_ptr,
    rows_ptr,
    ss_ptr,
    n_routes,
    norm_w_ptr,
    norm_eps,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
    PRE_NORM: tl.constexpr,
):
    """Write each token's rows into its local routes' slots, expert-major and ending at row n_routes.

    PRE_NORM: the rows are RMSNorm(x) * w first, in FP32 and rounded to BF16 once, as torch's F.rms_norm does."""
    t = tl.program_id(0)
    experts = tl.arange(0, E)
    counts = tl.load(counts_ptr + experts)
    offsets = n_routes - tl.sum(counts, axis=0) + tl.cumsum(counts, axis=0) - counts
    if t == 0:
        tl.store(layout_ptr + experts, offsets.to(tl.int64))
        tl.store(layout_ptr + E, n_routes.to(tl.int64))
    cols = tl.arange(0, D)
    x = tl.load(x_ptr + t.to(tl.int64) * D + cols)
    if PRE_NORM:
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + norm_eps)
        x = (xf * rstd * tl.load(norm_w_ptr + cols).to(tl.float32)).to(tl.bfloat16)
    ks = tl.arange(0, TOPK)
    codes = tl.load(code_ptr + t * TOPK + ks)
    local = codes >= 0
    starts = tl.gather(offsets, tl.where(local, codes // 65536, 0), axis=0)
    slots = tl.where(local, starts + codes % 65536, -1)
    slots = tl.where(slots < n_routes, slots, -1)  # row 25: never write past the routed rows
    tl.store(slot_ptr + t * TOPK + ks, slots)
    for j in tl.static_range(TOPK):
        slot = tl.sum(tl.where(ks == j, slots, 0), axis=0)
        if slot >= 0:
            tl.store(rows_ptr + slot.to(tl.int64) * D + cols, x)
            tl.store(ss_ptr + slot, tl.zeros((), dtype=tl.int64))


@triton.jit
def _norm_sum_kernel(
    y_ptr,
    slot_ptr,
    scores_ptr,
    norm_weight_ptr,
    ss_ptr,
    out_ptr,
    counts_ptr,
    eps,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    E: tl.constexpr,
):
    """Post-expert RMS norm from the sums of squares ss, and the routing-weighted sum per token."""
    t = tl.program_id(0)
    if t == 0:
        # Every writer of the counts has finished: clear them for the next call.
        tl.store(counts_ptr + tl.arange(0, E), tl.zeros((E,), dtype=tl.int32))
    cols = tl.arange(0, D)
    w = tl.load(norm_weight_ptr + cols).to(tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)
    for j in tl.static_range(TOPK):
        s = tl.load(slot_ptr + t * TOPK + j)
        if s >= 0:
            # 32.32 fixed point.
            ssq = (tl.load(ss_ptr + s).to(tl.float64) * 2.3283064365386963e-10).to(tl.float32)
            y = tl.load(y_ptr + s.to(tl.int64) * D + cols).to(tl.float32) * w
            acc += y * (tl.rsqrt(ssq / D + eps) * tl.load(scores_ptr + t * TOPK + j))
    tl.store(out_ptr + t.to(tl.int64) * D + cols, acc.to(tl.bfloat16))


def nvfp4_w4moe_forward(
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    bank: NvFp4W4MoeBank,
    local_expert_offset: int,
    num_experts: int,
    ss_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    pre_norm_weight: Optional[torch.Tensor] = None,
    pre_norm_eps: float = 0.0,
) -> torch.Tensor:
    """[T, 4096] BF16 output of this GPU's routed experts, for [T, 4096] BF16 normed input.

    Each route's output y is normed by rsqrt(mean((y * ss_weight)^2) + eps) and multiplied by norm_weight.
    With pre_norm_weight, the input is raw and its RMSNorm (that weight, pre_norm_eps) is fused into the permute.
    """
    x = hidden_states.contiguous()
    tokens = x.shape[0]
    if tokens == 0:
        return x
    n_routes = tokens * _TOP_K
    device = x.device
    ids = topk_ids.to(torch.int32).contiguous()
    scores = topk_scores.to(torch.float32).contiguous()
    codes = torch.empty(n_routes, dtype=torch.int32, device=device)
    slots = torch.empty(n_routes, dtype=torch.int32, device=device)
    layout = torch.empty(_LOCAL_EXPERTS + 1, dtype=torch.int64, device=device)
    ss = torch.empty(n_routes, dtype=torch.int64, device=device)
    rows = torch.empty((n_routes, _DIM), dtype=torch.bfloat16, device=device)
    act = torch.empty_like(rows)
    y = torch.empty_like(rows)
    out = torch.empty_like(x)
    _route_kernel[(tokens,)](
        ids,
        codes,
        bank.counts,
        _bad_ids(device),
        local_expert_offset,
        NE=num_experts,
        TOPK=_TOP_K,
        E=_LOCAL_EXPERTS,
        num_warps=1,
    )
    _permute_kernel[(tokens,)](
        x,
        codes,
        bank.counts,
        slots,
        layout,
        rows,
        ss,
        n_routes,
        pre_norm_weight if pre_norm_weight is not None else x,
        pre_norm_eps,
        D=_DIM,
        TOPK=_TOP_K,
        E=_LOCAL_EXPERTS,
        PRE_NORM=pre_norm_weight is not None,
        num_warps=4,
    )
    _jit_nvfp4_w4moe_module(narrow=tokens <= _NARROW_MAX_TOKENS).nvfp4_w4moe_run(
        rows,
        act,
        y,
        bank.w13,
        bank.w2,
        bank.g13,
        bank.g2,
        layout,
        bank.ctl,
        bank.grid,
        ss_weight,
        ss,
    )
    _norm_sum_kernel[(tokens,)](
        y,
        slots,
        scores,
        norm_weight,
        ss,
        out,
        bank.counts,
        eps,
        D=_DIM,
        TOPK=_TOP_K,
        E=_LOCAL_EXPERTS,
        num_warps=8,
    )
    return out
