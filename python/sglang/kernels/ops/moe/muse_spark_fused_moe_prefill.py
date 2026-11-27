"""Hopper prefill MoE: NVFP4 experts, both GEMMs in one kernel; BF16, grouped GEMMs."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit
from sglang.kernels.ops.moe import muse_spark_w4a16_moe as w4a16

HIDDEN = w4a16.HIDDEN  # also intermediate size: both GEMMs have K = 4096
TOP_K = w4a16.TOP_K
MAX_EXPERTS = w4a16.MAX_LOCAL_EXPERTS  # route histograms: 32 wide
# Beats the W4A16 kernels from here, extra launches included (H200).
MIN_TOKENS = 400
ROUTE_TOKENS = 256  # tokens per route-stage CTA (fused_moe_prefill.cuh)


@cache_once
def load_module():
    names = ("init", "routes", "fused")
    module = load_jit(
        "muse_spark_fused_moe_prefill",
        cuda_files=["muse_spark/fused_moe_prefill.cuh"],
        cuda_wrappers=[(name, f"muse_moe::FusedMoE::{name}") for name in names],
        # silu_and_mul's flags: SiLU(gate) * up rounds as in the Marlin path
        extra_cuda_cflags=get_activation_cuda_cflags(),
    )
    module.init()
    return module


@cache_once
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def prepare_routes(topk_ids: torch.Tensor, start: int, num_experts: int, plan=(0,) * 12):
    """Per expert: first row; per route t * TOP_K + k: expert-order row (-1: remote)."""
    ids = topk_ids.to(torch.int32).contiguous()
    tokens = len(ids)
    hist = ids.new_empty((max(1, triton.cdiv(tokens, ROUTE_TOKENS)), 32))
    offsets, inv = ids.new_empty(33), ids.new_empty(tokens * TOP_K)
    load_module().routes(ids, hist, offsets, inv, start, num_experts, *plan)
    return offsets, inv


@triton.jit
def _combine(
    y_ptr, inv_ptr, s_ptr, w_ptr, out_ptr, eps, K: tl.constexpr, H: tl.constexpr
):
    """Weight-first post-expert RMSNorm, weighted sum; rows via ``inv``."""
    tok, offs = tl.program_id(0), tl.arange(0, H)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(K):
        pos = tl.load(inv_ptr + tok * K + k)
        if pos >= 0:
            # Re-read per route (L1-hot): holding w costs registers, so tokens in flight.
            w = tl.load(w_ptr + offs).to(tl.float32)
            y = tl.load(y_ptr + pos.to(tl.int64) * H + offs).to(tl.float32) * w
            y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
            acc += y * tl.load(s_ptr + tok * K + k).to(tl.float32)
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(out_ptr.dtype.element_ty))


def combine(y, *, inv, weights, norm, out=None, **options):
    """``norm``: (weight, eps); ``options``: Triton's."""
    tokens, top_k = weights.shape
    if top_k != TOP_K:
        weights = F.pad(weights, (0, TOP_K - top_k))
    out = y.new_empty((tokens, y.shape[1])) if out is None else out
    args = y, inv, weights.to(torch.float32).contiguous(), norm[0], out, norm[1]
    _combine[(tokens,)](*args, K=TOP_K, H=y.shape[1], num_warps=8, **options)
    return out


def forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    bank: w4a16.W4A16Experts,
    norm_weight: torch.Tensor,
    eps: float,
    owner_slots: Optional[tuple] = None,
    out: Optional[torch.Tensor] = None,
    input_slots: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """This rank's MoE partial sum; ``w4a16_moe_forward``'s contract.
    ``owner_slots`` = (bases, n, routes or None): token t's route k stores its W2 row
    at row (t % n) * TOP_K + k of bases[t // n]; returns None. Given routes, row i is
    route routes[i], with its token's input row.
    ``input_slots`` = (bases, n): token t's input row is row t of bases[t // n], not x's."""
    tokens = topk_ids.shape[0]
    routes, device = topk_ids.numel(), x.device  # a guest call's ids are top-1
    # Each expert pads its last token tile by <= 63 rows.
    rows = routes + 63 * min(bank.num_experts, routes)
    xt = x.new_empty((rows, HIDDEN))
    inter = torch.empty_like(xt)
    # Owner slots take the W2 rows: the kernel writes no y, so xt stands in for it.
    y = xt if owner_slots else torch.empty_like(xt[:routes])
    max_tiles = triton.cdiv(routes, 256) + MAX_EXPERTS
    i32 = dict(dtype=torch.int32, device=device)
    tiles = torch.empty((max_tiles, 4), **i32)
    num_tiles = torch.empty(1, **i32)
    # Item claim, W2's per-tile counts, gather's row claim, its per-tile counts.
    counters = torch.empty(2 * max_tiles + 2, **i32)
    row_src = torch.empty(routes, dtype=torch.int64, device=device)
    num_sms = _num_sms(device)
    x = x.contiguous()
    in_bases, in_rows = input_slots or (None, tokens)
    bases, n, guest = owner_slots or (None, 1, None)
    row_dst = None if bases is None else torch.empty_like(row_src)
    ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    plan = (
        tiles.data_ptr(), num_tiles.data_ptr(), counters.data_ptr(), counters.numel(),
        row_src.data_ptr(), x.data_ptr(), ptr(in_bases), in_rows, ptr(bases), n, ptr(guest), ptr(row_dst),
    )
    _, inv = prepare_routes(topk_ids, bank.local_start, bank.num_experts, plan)
    module = load_module()
    experts = [t.view(torch.uint8) for t in (bank.w13, bank.s13, bank.w2, bank.s2)]
    work = (xt, inter, y, tiles, num_tiles, counters, row_src, num_sms)
    module.fused(*experts, bank.g13, bank.g2, *work, ptr(row_dst))
    if row_dst is not None:
        return None
    # 40 registers: 6 tokens in flight per SM without spills (measured on H200).
    return combine(
        y, inv=inv, weights=topk_weights, norm=(norm_weight, eps), out=out, maxnreg=40
    )


# BF16 experts (layers 0, 61): grouped GEMMs beat the Triton fused MoE from here (H200).
BF16_MIN_TOKENS = 2048


def bf16_supported(w13: torch.Tensor, top_k: int) -> bool:
    num_experts, two_i, hidden = w13.shape
    return (
        torch.cuda.get_device_capability(w13.device)[0] == 9
        and hasattr(F, "grouped_mm")
        and w13.dtype == torch.bfloat16
        and 1 <= num_experts <= MAX_EXPERTS
        and 1 <= top_k <= TOP_K
        and all(n >= 16 and n & (n - 1) == 0 for n in (hidden, two_i // 2))
    )


@triton.jit
def _move_rows(
    x_ptr,
    xs_ptr,
    bases,
    n,
    inv_ptr,
    routes,
    K: tl.constexpr,
    H: tl.constexpr,
    SLOTS: tl.constexpr,
    ROUTES: tl.constexpr,
    GATHER: tl.constexpr,
):
    # Token t's local routes (ROUTES: t is route routes[tok]'s): its input row t into
    # their xs rows (GATHER), or those rows to their owner slots in bases[t // n].
    tok, offs = tl.program_id(0), tl.arange(0, H)
    if tl.max(tl.load(inv_ptr + tok * K + tl.arange(0, K))) >= 0:
        s = tok * K
        if ROUTES:
            s = tl.load(routes + tok)
        t = s // K
        if SLOTS:
            x_ptr = tl.load(bases + t // n).to(tl.pointer_type(xs_ptr.dtype.element_ty))
        if GATHER:
            row = tl.load(x_ptr + t.to(tl.int64) * H + offs)
        for k in tl.static_range(K):
            pos = tl.load(inv_ptr + tok * K + k)
            if pos >= 0:
                xs = xs_ptr + pos.to(tl.int64) * H + offs
                if GATHER:
                    tl.store(xs, row)
                else:
                    slot = t % n * K + (s + k) % K
                    tl.store(x_ptr + slot.to(tl.int64) * H + offs, tl.load(xs))


@triton.jit
def _silu_and_mul(h_ptr, out_ptr, total_ptr, N: tl.constexpr):
    """FP32, rounded once; only the rows the route stage filled."""
    row, offs = tl.program_id(0), tl.arange(0, N)
    if row < tl.load(total_ptr):
        base = h_ptr + row.to(tl.int64) * 2 * N
        gate = tl.load(base + offs).to(tl.float32)
        up = tl.load(base + N + offs).to(tl.float32)
        out = gate / (1.0 + tl.exp(-gate)) * up
        tl.store(out_ptr + row.to(tl.int64) * N + offs, out.to(tl.bfloat16))


def bf16_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    local_start: int,
    norm_weight: torch.Tensor,
    eps: float,
    owner_slots: Optional[tuple] = None,
    input_slots: Optional[tuple] = None,
) -> Optional[torch.Tensor]:
    """This rank's MoE partial sum; ``w13`` [E, 2I, H] (gate; up), ``w2`` [E, H, I]."""
    tokens = topk_ids.shape[0]
    num_experts, two_i, hidden = w13.shape
    routes = tokens * TOP_K
    offsets, inv = prepare_routes(topk_ids, local_start, num_experts)
    # Sized for all routes (count stays on device); rows past offsets[-1]: unused.
    xs = x.new_empty((routes, hidden))
    bases, n = input_slots or (inv, 1)
    guest = owner_slots and owner_slots[2]
    move = (inv, inv if guest is None else guest, TOP_K, hidden)
    gather = (x.contiguous(), xs, bases, n, *move, bool(input_slots), guest is not None)
    _move_rows[(tokens,)](*gather, True, num_warps=8)
    ends = offsets[1 : num_experts + 1]
    h = F.grouped_mm(xs, w13.transpose(1, 2), offs=ends)
    del xs
    act = x.new_empty((routes, two_i // 2))
    _silu_and_mul[(routes,)](h, act, offsets[MAX_EXPERTS:], N=two_i // 2, num_warps=8)
    del h
    y = F.grouped_mm(act, w2.transpose(1, 2), offs=ends)
    del act
    if owner_slots is not None:
        store = (x, y, *owner_slots[:2], *move, True, guest is not None, False)
        _move_rows[(tokens,)](*store, num_warps=8)
        return None
    return combine(y, inv=inv, weights=topk_weights, norm=(norm_weight, eps))
