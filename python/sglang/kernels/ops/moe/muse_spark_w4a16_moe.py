"""Muse Spark NVFP4 x BF16 (W4A16) routed experts."""

from __future__ import annotations

import functools
from typing import Dict, Tuple

import msgspec
import torch
import triton

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32  # GEMM kernels pack a slot index in 5 bits
MAX_TOKENS = 256  # decode, verify: the MoE prologue writes their route table
GEMM_MAXNREG = 168  # 3 CTAs/SM: 168 regs x 128 threads x 3 <= 64K
# 4 x 8 KB weight + 2 x 2 KB scale + 4 x 8 KB activation ring slots, rounded up
GEMM_SMEM_BYTES = 70 * 1024
# Up to this many tokens, split-K the units past the last full wave (fixed FP32 order).
SPLIT_K_MAX_TOKENS = 32
DECODE_SPLIT_K = 2

# Repacked layout, read by fused_moe_prefill.cuh too; codes decode to E2M1 x 2^-126,
# scales to E4M3 x 2^112, global scales carry 2^14. Per element, bits m, e, e, s at:
CODE_BIT_POSITIONS = (
    (6, 7, 8, 15),
    (22, 23, 24, 31),
    (28, 29, 30, 5),
    (12, 13, 14, 21),
    (25, 26, 27, 2),
    (9, 10, 11, 18),
    (4, 0, 1, 3),
    (20, 16, 17, 19),
)


# Element e of word (t, c) of a 128-K stage, at 32 t + 8 c + e, reads this checkpoint K.
def _k_permutation() -> torch.Tensor:
    j = torch.arange(128)
    t, c, e = j // 32, j // 8 % 4, j % 8
    return (e & 1) | (c & 1) << 1 | (e >> 1 & 3) << 2 | t << 4 | (c >> 1) << 6


# Checkpoint row of each kernel row; W13 tiles interleave 8 gate and 8 up rows.
def _row_order(rows: int, gated: bool, device) -> torch.Tensor:
    r = torch.arange(rows, device=device)
    if not gated:
        return r
    return 8 * (r // 16) + r % 8 + rows // 2 * (r // 8 % 2)


@torch.no_grad()
def repack_expert_(codes, scales, gated: bool) -> None:
    """codes: uint8 [R, K/2]; scales: [R, K/16]."""
    rows, k, dev = codes.shape[0], 2 * codes.shape[1], codes.device
    src_codes, src_scales = codes.clone(), scales.clone()
    order = _row_order(rows, gated, dev)
    k_perm = _k_permutation().to(dev)
    vals = torch.arange(16, device=dev)
    luts = [
        sum((vals >> b & 1) << p for b, p in enumerate(e)) for e in CODE_BIT_POSITIONS
    ]
    words_out = codes.view(torch.int32).view(rows // 128, 128 * k // 8)
    scales_out = scales.view(rows // 128, 128 * k // 16)
    # 8 tiles at a time: bounds the int64 temporaries.
    for t0 in range(0, rows // 128, 8):
        nt = min(8, rows // 128 - t0)
        src = order[t0 * 128 : (t0 + nt) * 128]
        b = src_codes[src].to(torch.int64)
        nib = torch.stack((b & 15, b >> 4), -1).view(-1, k // 128, 128)[:, :, k_perm]
        nib = nib.view(-1, k // 128, 16, 8)
        w = sum(luts[e][nib[..., e]] for e in range(8))
        w = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
        # [tile, row (v0, w4, v1, r3), stage, t, c1, c0]
        # -> [tile, stage, c1, v0, w4, r3, t, v1, c0]
        w = w.view(nt, 2, 4, 2, 8, k // 128, 4, 2, 2).permute(0, 5, 7, 1, 2, 4, 6, 3, 8)
        # [tile, row (v0, w4, v1, r3), 64-K block, t]
        # -> [tile, block, w4, r3, t, v0, v1]
        s = src_scales[src].view(nt, 2, 4, 2, 8, k // 64, 4)
        s = s.permute(0, 5, 2, 4, 6, 1, 3)
        words_out[t0 : t0 + nt] = w.reshape(nt, -1)
        scales_out[t0 : t0 + nt] = s.reshape(nt, -1)


def scales_supported(codes: torch.Tensor, scales: torch.Tensor) -> bool:
    """Scales decode: positive normal E4M3, or zero on an all-zero block."""
    for e in range(scales.shape[0]):
        b = scales[e].view(torch.uint8)
        zero = b == 0
        bad = (b & 0x80 != 0) | ((b & 0x78 == 0) & ~zero) | (b & 0x7F == 0x7F)
        blocks = codes[e].view(torch.uint8).view(*b.shape, 8)
        if bad.any() or (blocks[zero] & 0x77 != 0).any():
            return False
    return True


class W4A16Experts(msgspec.Struct, frozen=True):
    """Int32 views of a repacked layer's experts; FP32 [E] scales."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    num_experts: int
    local_start: int
    # Global scales x 2^14.
    g13: torch.Tensor
    g2: torch.Tensor

    def expert_tensors(self) -> Dict[str, torch.Tensor]:
        """Tensor fields, one row per expert."""
        fields = msgspec.structs.asdict(self).items()
        return {name: t for name, t in fields if isinstance(t, torch.Tensor)}


@functools.cache
def _grid(device: torch.device) -> int:
    """SMs x CTAs per SM (at most 3: register limit)."""
    props = torch.cuda.get_device_properties(device)
    # CUDA reserves 1 KB of smem per CTA.
    per_sm = props.shared_memory_per_multiprocessor // (GEMM_SMEM_BYTES + 1024)
    return props.multi_processor_count * max(1, min(3, per_sm))


class Workspace(msgspec.Struct, frozen=True):
    table: torch.Tensor  # slot table, then route lists
    queues: torch.Tensor  # W13 and W2 unit queue counters
    chunks: torch.Tensor  # finished W13 tiles per (slot, 32-route chunk)
    ssq: torch.Tensor  # sums of z^2 per (route, W2 tile)
    inter: torch.Tensor
    z: torch.Tensor
    # Split-K FP32 partials and arrival counts, W13 units then W2 units (decode only).
    part: torch.Tensor = None
    arrivals: torch.Tensor = None
    rows: torch.Tensor = None  # decode routes' bank rows with copies (-1: not here)


def new_workspace(routes: int, num_chunks: int, device, decode=False) -> Workspace:
    alloc = torch.zeros if decode else torch.empty
    int32 = dict(dtype=torch.int32, device=device)
    table = alloc(3 * MAX_LOCAL_EXPERTS + routes, **int32)
    ssq = torch.empty(routes, 32, dtype=torch.float32, device=device)
    inter = torch.empty(routes, INTERMEDIATE, dtype=torch.bfloat16, device=device)
    z = torch.empty(routes, HIDDEN, dtype=torch.bfloat16, device=device)
    queues = alloc(2, **int32)
    chunks = alloc(num_chunks, **int32)
    if not decode:
        return Workspace(table, queues, chunks, ssq, inter, z)
    units = MAX_LOCAL_EXPERTS * (64 + 32)
    part = torch.empty(units * DECODE_SPLIT_K * 128 * 32, device=device)
    arrivals = torch.zeros(units, **int32)
    rows = torch.empty(routes, **int32)
    return Workspace(table, queues, chunks, ssq, inter, z, part, arrivals, rows)


@functools.cache
def decode_workspace(device: torch.device, stream: int) -> Workspace:
    """A stream's workspace, shared by its graphs: each call resets what it reads."""
    routes = TOP_K * MAX_TOKENS
    return new_workspace(routes, MAX_LOCAL_EXPERTS * routes // 32, device, True)


def route_config(routes: int) -> Tuple[int, int, int]:
    """Route launch's (route block, 32-route chunks per slot, warps)."""
    block = max(64, triton.next_power_of_2(routes))
    return block, block // 32, 8 if block >= 512 else 4


def bank_rows(topk_ids, stats, hot, local_start, num_experts):
    """Each route's bank row (-1: another rank's), as the decode prologue plans it."""
    from sglang.kernels.ops.moe.muse_spark_w4a16_moe_kernels import bank_rows_kernel

    ids = topk_ids.to(torch.int32).contiguous()
    rows = torch.empty_like(ids)
    block, _, num_warps = route_config(ids.numel())
    args = (ids, stats, hot, rows, ids.numel(), local_start // num_experts)
    bank_rows_kernel[(1,)](
        *args, NE=num_experts, BLOCK=block, RDUP=len(hot) // 8, num_warps=num_warps
    )
    return rows


def w4a16_moe_forward(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    experts: W4A16Experts,
    norm_weight: torch.Tensor,
    eps: float,
    prologue: tuple | None = None,
    out: torch.Tensor | None = None,
    hot: torch.Tensor | None = None,
) -> torch.Tensor:
    """This rank's routed-expert partial sum, without a host sync. ``prologue``: (norm
    weight, eps, stats) norms ``hidden_states``, writes the route table in one launch;
    ``stats``: int32 [1 + experts], counts while [0] != 0; ``hot``: relabel's copies."""
    # Lazy: only the GPUs that run the kernels need Triton Gluon.
    from sglang.kernels.ops.moe import muse_spark_w4a16_moe_kernels as kernels

    num_tokens = hidden_states.shape[0]
    assert hidden_states.dtype == torch.bfloat16 and hidden_states.shape[1] == HIDDEN
    assert topk_ids.shape == topk_weights.shape == (num_tokens, TOP_K)
    # One route block: calls from fused_moe_prefill.MIN_TOKENS (400) take its kernel.
    assert 1 <= num_tokens <= 4096 // TOP_K
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    num_experts, local_start = experts.num_experts, experts.local_start
    routes = TOP_K * num_tokens
    block, chunks_per_slot, num_warps = route_config(routes)
    if prologue is None:
        ws = new_workspace(routes, num_experts * chunks_per_slot, x.device)
    else:
        ws = decode_workspace(x.device, torch.cuda.current_stream(x.device).cuda_stream)
    route = (ids, ws.table, ws.queues, ws.chunks, routes, local_start, chunks_per_slot)
    launch = dict(NE=num_experts, BLOCK=block, num_warps=num_warps)
    if prologue is None:
        kernels.route_kernel[(num_experts,)](*route, **launch)
    else:
        pre_weight, pre_eps, stats = prologue
        rdup = 0 if hot is None else hot.numel() // 8
        normed = torch.empty_like(x)
        args = (*route, x, pre_weight, normed, pre_eps)
        rows = dict(stats_ptr=stats, hot_ptr=hot, rows_ptr=ws.rows, RDUP=rdup)
        kernels.moe_prologue_kernel[(num_experts + rdup + num_tokens,)](
            *args, D=HIDDEN, **rows, **launch, launch_pdl=True
        )
        x = normed
    grid = (_grid(x.device),)
    shared = (ws.ssq, ws.queues, ws.chunks, chunks_per_slot)
    split = DECODE_SPLIT_K if prologue and num_tokens <= SPLIT_K_MAX_TOKENS else 1
    gemm = dict(NE=num_experts, maxnreg=GEMM_MAXNREG, launch_pdl=True, num_warps=4)
    parts = ((ws.queues,) * 2,) * 2  # unread
    if split > 1:
        cut = MAX_LOCAL_EXPERTS * 64
        part, arrivals = ws.part, ws.arrivals
        parts = (part, arrivals), (part[cut * split * 4096 :], arrivals[cut:])
    w13 = (x, experts.w13, experts.s13, experts.g13, norm_weight, ws.table, ws.inter)
    kernels.expert_gemm_kernel[grid](*w13, *shared, *parts[0], W2=False, SPLIT=split, **gemm)
    w2 = (ws.inter, experts.w2, experts.s2, experts.g2, norm_weight, ws.table, ws.z)
    kernels.expert_gemm_kernel[grid](*w2, *shared, *parts[1], W2=True, SPLIT=split, **gemm)
    if out is None:
        out = x.new_empty((num_tokens, HIDDEN))
    # Tokens per finalize program: the most (<= 4) leaving over 32 blocks.
    block_t = min(4, triton.next_power_of_2(triton.cdiv(num_tokens, 64)))
    grid = (triton.cdiv(num_tokens, block_t) * (HIDDEN // 256),)
    if hot is not None:  # finalize sums the routes the prologue put here
        ids, local_start, num_experts = ws.rows, 0, num_experts + hot.numel() // 8
    args = (ids, weights, ws.ssq, ws.z, out, num_tokens, local_start, eps)
    kernels.finalize_kernel[grid](
        *args, NE=num_experts, BLOCK_T=block_t, launch_pdl=True, num_warps=4
    )
    return out
