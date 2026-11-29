"""Hopper NVFP4 MoE specialization with fused weight-first RMSNorm and route sum.

Uses stock Marlin's packed weights/scales directly, with no additional storage.
The native N256/K64 tile consumes the stock Marlin layout (Apache-2.0).
Unsupported shapes, devices and norms use the stock path and the same weights.
"""

import logging
import math
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

TOP_K = 8
# Upper bound of the measured small-batch schedule on Hopper.
MAX_FAST_PATH_TOKENS = 256
logger = logging.getLogger(__name__)
_WARMED_DEVICES = set()
_FAILED_DEVICES = set()
_ACTIVE_LOGGED = False


@lru_cache(maxsize=1)
def _load_native():
    # Called only by prepare_layer, at post-load. PyTorch's build-directory lock
    # serializes compilation when the eight worker processes start together.
    import tvm_ffi
    from torch.utils.cpp_extension import load

    from sglang.kernels.jit.utils import KERNEL_PATH

    return load(
        name="sglang_muse_marlin_shared",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        extra_include_paths=[
            str(KERNEL_PATH / "include"),
            str(KERNEL_PATH / "csrc" / "gemm" / "marlin_moe"),
            str(KERNEL_PATH / "csrc" / "gemm" / "marlin"),
            tvm_ffi.libinfo.find_include_path(),
            tvm_ffi.libinfo.find_dlpack_include_path(),
        ],
        extra_ldflags=[tvm_ffi.libinfo.find_libtvm_ffi()],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DSGL_CUDA_ARCH=900",
            "-gencode=arch=compute_90,code=sm_90",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def prepare_layer(layer):
    """Prepare after the quantization method's standard Marlin repack."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    layer._muse_marlin_state = None
    if not (
        layer.use_marlin
        and parallel.moe_ep_size == 8
        and parallel.moe_tp_size == 1
        and layer.global_num_experts == 256
        and layer.num_local_experts == 32
        and layer.local_expert_offset in range(0, 256, 32)
        and layer.hidden_size == layer.intermediate_size_per_partition == 4096
        and layer.top_k == 8
        and layer.params_dtype == torch.bfloat16
        and layer.quant_config.group_size == 16
        and layer.w13_weight.is_cuda
        and torch.cuda.get_device_capability(layer.w13_weight.device) == (9, 0)
        and layer.w13_weight_scale.dtype == torch.float8_e4m3fn
        and layer.w2_weight_scale.dtype == torch.float8_e4m3fn
    ):
        return
    device = layer.w13_weight.device
    if device in _FAILED_DEVICES:
        return
    try:
        with torch.cuda.device(device), torch.no_grad():
            native = _load_native()
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            workers = sms * native.occupancy()
            if workers <= 0:
                raise RuntimeError("native Marlin has no resident workers")
            state = {
                "native": native,
                "workers": workers,
                "count": 32,
                "size_n": 4096,
                "rank_zero": parallel.tp_rank == 0,
            }
            # Alias the exact parameters consumed by stock. Warmup retains no
            # tensors, and no weight reorder or copy belongs to this fast path.
            for name in ("w13", "w2"):
                state[name] = getattr(layer, name + "_weight")
                state[name + "_s"] = getattr(layer, name + "_weight_scale")
                state[name + "_gs"] = getattr(layer, name + "_weight_scale_2")
            if device not in _WARMED_DEVICES:
                _warmup(state, device, layer.local_expert_offset)
                torch.cuda.synchronize(device)
                _WARMED_DEVICES.add(device)
    except Exception as exc:
        # A toolchain or occupancy failure must not prevent model loading.
        # Remember failure so later layers neither retry nor repeat the warning.
        _FAILED_DEVICES.add(device)
        logger.warning("muse_marlin initialization failed; using stock Marlin: %s", exc)
        return
    layer._muse_marlin_state = state


def _warmup(state, device, local_start):
    # One representative for each alignment padding bucket: small route/pos/
    # block pads, then parallel route pads, then adaptive M16/M32. The complete
    # pipeline also primes stock Marlin and activation JITs before capture.
    warm = dict(state)
    warm["norm_w"] = torch.ones(4096, device=device, dtype=torch.bfloat16)
    warm["norm_eps"] = 1e-8
    for m in (1, 2, 3, 5, 9, 17, 33, 65, 129, 192):
        warm["workspace"] = marlin_make_workspace(device, max_blocks_per_sm=4)
        data = {
            "hidden_states": torch.zeros(
                (m, 4096), device=device, dtype=torch.bfloat16
            ),
            "topk_ids": (
                torch.arange(m * 8, device=device, dtype=torch.int32) % 32 + local_start
            ).view(m, 8),
            "topk_weights": torch.full((m, 8), 0.125, device=device),
            "config": {"local_start": local_start},
        }
        _run(data, warm)


def can_run(layer, hidden_states, topk_scores, topk_ids):
    return (
        layer._muse_marlin_state is not None
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == 4096
        and 0 < hidden_states.shape[0] <= min(MAX_FAST_PATH_TOKENS, 256)
        and topk_ids.shape == topk_scores.shape == (hidden_states.shape[0], 8)
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_scores.dtype == torch.float32
        and layer._post_expert_norm_weight is not None
        and layer._post_expert_norm_weight_first
        and math.isclose(layer._post_expert_norm_eps, 1e-8, rel_tol=1e-6, abs_tol=0.0)
    )


def forward(layer, hidden_states, topk_scores, topk_ids):
    # Scratch must belong to this invocation / captured graph, not the layer:
    # persistent Marlin reduction locks may alias across graphs or streams.
    state = dict(layer._muse_marlin_state)
    global _ACTIVE_LOGGED
    if state["rank_zero"] and not _ACTIVE_LOGGED:
        logger.info("muse_marlin fast path active")
        _ACTIVE_LOGGED = True
    state["workspace"] = marlin_make_workspace(
        hidden_states.device, max_blocks_per_sm=4
    )
    state["norm_w"] = layer._post_expert_norm_weight
    state["norm_eps"] = layer._post_expert_norm_eps
    data = {
        "hidden_states": hidden_states.contiguous(),
        "topk_ids": topk_ids.to(torch.int32).contiguous(),
        "topk_weights": topk_scores.contiguous(),
        "config": {"local_start": layer.local_expert_offset},
    }
    return _run(data, state)


@triton.jit(do_not_specialize=["START", "N_ROUTES", "N_POS", "N_BLOCKS"])
def _align_small(
    Ids,
    START,
    LocalIds,
    SortedIds,
    BlockExperts,
    NPadded,
    N_ROUTES,
    R_PAD: tl.constexpr,
    N_LOCAL: tl.constexpr,
    BLOCK: tl.constexpr,
    N_POS,
    POS_PAD: tl.constexpr,
    N_BLOCKS,
    BLK_PAD: tl.constexpr,
):
    r = tl.arange(0, R_PAD)
    ee = tl.arange(0, N_LOCAL)
    ids = tl.load(Ids + r, r < N_ROUTES, other=-1) - START
    local = (ids >= 0) & (ids < N_LOCAL)
    tl.store(LocalIds + r, tl.where(local, ids, -1), r < N_ROUTES)
    match = (ee[:, None] == ids[None, :]) & (r < N_ROUTES)[None, :]
    rank = tl.cumsum(match.to(tl.int32), 1) - 1
    counts = tl.sum(match.to(tl.int32), 1)
    nb = tl.cdiv(counts, BLOCK)
    ends = tl.cumsum(nb, 0)
    starts = ends - nb
    total = tl.sum(nb, 0)
    p = tl.arange(0, POS_PAD)
    tl.store(SortedIds + p, N_ROUTES, p < N_POS)
    tl.debug_barrier()
    tl.store(
        SortedIds + starts[:, None] * BLOCK + rank,
        tl.broadcast_to(r[None, :], (N_LOCAL, R_PAD)),
        match,
    )
    b = tl.arange(0, BLK_PAD)
    expert = tl.sum((ends[None, :] <= b[:, None]).to(tl.int32), 1)
    tl.store(BlockExperts + b, tl.where(b < total, expert, -1), b < N_BLOCKS)
    tl.store(NPadded, total * BLOCK)


@triton.jit(do_not_specialize=["START", "EPS"])
def _finish(Y, Ids, G, Norm, Out, H: tl.constexpr, START, EPS):
    t = tl.program_id(0)
    slots = tl.arange(0, 8)
    r = t * 8 + slots
    n = tl.arange(0, H)
    e = tl.load(Ids + r) - START
    local = (e >= 0) & (e < 32)
    y = tl.load(Y + r[:, None] * H + n[None, :], local[:, None], other=0).to(tl.float32)
    y *= tl.load(Norm + n).to(tl.float32)[None, :]
    inv = tl.rsqrt(tl.sum(y * y, 1) / H + EPS)
    weight = tl.load(G + r)
    # Stock skips inactive slots entirely, including non-finite routing scores.
    products = tl.where(local[:, None], (y * inv[:, None]) * weight[:, None], 0.0)
    out = tl.sum(products, 0)
    tl.store(Out + t * H + n, out.to(tl.bfloat16))


@triton.jit(do_not_specialize=["R", "START"])
def _count_routes(Ids, Routes, Counts, Local, R, RP: tl.constexpr, START):
    e = tl.program_id(0)
    j = tl.arange(0, RP)
    ids = tl.load(Ids + j, j < R, other=-1) - START
    match = (j < R) & (ids == e)
    rank = tl.cumsum(match.to(tl.int32), 0) - 1
    tl.store(Routes + e * R + rank, j, match)
    tl.store(Counts + e, tl.sum(match.to(tl.int32), 0))
    if e == 0:
        tl.store(Local + j, tl.where((ids >= 0) & (ids < 32), ids, -1), j < R)


@triton.jit(do_not_specialize=["R"])
def _emit_alignment(
    Routes,
    Counts,
    S0,
    E0,
    P0,
    S1,
    E1,
    P1,
    R,
    RP: tl.constexpr,
    BLOCK: tl.constexpr,
    ADAPT: tl.constexpr,
    BLP: tl.constexpr,
):
    e = tl.program_id(0)
    ee = tl.arange(0, 32)
    cc = tl.load(Counts + ee)
    count = tl.load(Counts + e)
    if ADAPT:
        hot = cc > 16
        nb0 = tl.where(hot, 0, tl.cdiv(cc, 16))
        nb1 = tl.where(hot, tl.cdiv(cc, 32), 0)
    else:
        nb0 = tl.cdiv(cc, BLOCK)
        nb1 = tl.full((32,), 0, tl.int32)
    first0 = tl.sum(tl.where(ee < e, nb0, 0), 0)
    first1 = tl.sum(tl.where(ee < e, nb1, 0), 0)
    if e == 0:
        tl.store(P0, tl.sum(nb0, 0) * (16 if ADAPT else BLOCK))
        if ADAPT:
            tl.store(P1, tl.sum(nb1, 0) * 32)
    jj = tl.arange(0, RP)
    rr = tl.load(Routes + e * R + jj, jj < count, other=R)
    bb = tl.arange(0, BLP)
    if ADAPT and count > 16:
        tl.store(S1 + first1 * 32 + jj, rr, jj < tl.cdiv(count, 32) * 32)
        tl.store(E1 + first1 + bb, e, bb < tl.cdiv(count, 32))
    else:
        block: tl.constexpr = 16 if ADAPT else BLOCK
        tl.store(S0 + first0 * block + jj, rr, jj < tl.cdiv(count, block) * block)
        tl.store(E0 + first0 + bb, e, bb < tl.cdiv(count, block))


def _parallel_alignment(data, state, block):
    m = data["hidden_states"].shape[0]
    r = m * 8
    device = data["hidden_states"].device
    routes = torch.empty((32, r), device=device, dtype=torch.int32)
    counts = torch.empty((32,), device=device, dtype=torch.int32)
    local = torch.empty_like(data["topk_ids"])
    np = triton.cdiv(r + 32 * (block - 1), block) * block
    sorted = torch.empty((np,), device=device, dtype=torch.int32)
    experts = torch.empty((np // block,), device=device, dtype=torch.int32)
    padded = torch.empty((1,), device=device, dtype=torch.int32)
    rp = triton.next_power_of_2(r)
    _count_routes[(32,)](
        data["topk_ids"],
        routes,
        counts,
        local,
        r,
        rp,
        data["config"]["local_start"],
        num_warps=4,
    )
    _emit_alignment[(32,)](
        routes,
        counts,
        sorted,
        experts,
        padded,
        sorted,
        experts,
        padded,
        r,
        rp,
        block,
        False,
        triton.next_power_of_2(triton.cdiv(r, block)),
        num_warps=4,
    )
    return local, sorted, experts, padded


def _small_alignment(data, bank, block_size_m):
    x = data["hidden_states"]
    num_tokens = x.shape[0]
    n_routes = num_tokens * TOP_K
    n_pos = (
        triton.cdiv(
            n_routes + min(bank["count"], n_routes) * (block_size_m - 1),
            block_size_m,
        )
        * block_size_m
    )
    n_blocks = n_pos // block_size_m
    local_ids = torch.empty((num_tokens, TOP_K), device=x.device, dtype=torch.int32)
    sorted_ids = torch.empty((n_pos,), device=x.device, dtype=torch.int32)
    block_experts = torch.empty((n_blocks,), device=x.device, dtype=torch.int32)
    n_padded = torch.empty((1,), device=x.device, dtype=torch.int32)
    _align_small[(1,)](
        data["topk_ids"],
        data["config"]["local_start"],
        local_ids,
        sorted_ids,
        block_experts,
        n_padded,
        N_ROUTES=n_routes,
        R_PAD=triton.next_power_of_2(n_routes),
        N_LOCAL=bank["count"],
        BLOCK=block_size_m,
        N_POS=n_pos,
        POS_PAD=triton.next_power_of_2(n_pos),
        N_BLOCKS=n_blocks,
        BLK_PAD=triton.next_power_of_2(n_blocks),
        num_warps=1 if n_routes <= 8 else 4,
    )
    return local_ids, sorted_ids, block_experts, n_padded


def _direct(data, state):
    bank = state  # one bank: this GPU's 32 experts
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n

    topk_weights = data["topk_weights"].to(torch.float32).contiguous()

    block_size_m = 8 if num_tokens <= 16 else 16
    if num_tokens <= 16:
        local_ids, sorted_ids, block_experts, n_padded = _small_alignment(
            data, bank, block_size_m
        )
    else:
        local_ids, sorted_ids, block_experts, n_padded = _parallel_alignment(
            data, state, block_size_m
        )

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty(
        (num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype
    )
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    tmp = torch.empty(
        (state["workers"] * 64 * 128,), device=x.device, dtype=torch.float32
    )
    workers = state["workers"] * (-1 if block_size_m == 8 else 1)
    state["native"].direct(
        x,
        bank["w13"],
        cache1,
        bank["w13_s"],
        bank["w13_gs"],
        state["workspace"],
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        tmp,
        8,
        num_tokens,
        gemm1_n,
        size_k,
        workers,
    )
    silu_and_mul(cache1, cache2, expert_ids=local_ids.view(-1), expert_step=1)
    state["native"].direct(
        cache2,
        bank["w2"],
        cache3,
        bank["w2_s"],
        bank["w2_gs"],
        state["workspace"],
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        tmp,
        1,
        num_tokens * 8,
        size_k,
        size_n,
        workers,
    )
    y = cache3
    out = torch.empty_like(x)
    _finish[(num_tokens,)](
        y,
        data["topk_ids"],
        topk_weights,
        state["norm_w"],
        out,
        size_k,
        data["config"]["local_start"],
        state["norm_eps"],
        num_warps=16,
    )
    return out


def _library(data, state):
    bank = state  # one bank: this GPU's 32 experts
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n

    topk_weights = data["topk_weights"].to(torch.float32).contiguous()

    block_size_m = 8 if num_tokens <= 16 else 16
    if num_tokens <= 32:
        local_ids, sorted_ids, block_experts, n_padded = _small_alignment(
            data, bank, block_size_m
        )
    else:
        local_ids, sorted_ids, block_experts, n_padded = _parallel_alignment(
            data, state, block_size_m
        )

    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty(
        (num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype
    )
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    # Preserve FP32 partial reductions and BF16 projection outputs.
    common = dict(
        moe_block_size=block_size_m,
        mul_topk_weights=False,
        is_ep=True,
        b_q_type=scalar_types.float4_e2m1f,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x,
        cache1,
        bank["w13"],
        None,
        bank["w13_s"],
        bank["w13_gs"],
        None,
        None,
        None,
        ws,
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        top_k=TOP_K,
        size_m=num_tokens,
        size_n=gemm1_n,
        size_k=size_k,
        **common,
    )
    silu_and_mul(
        cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1
    )
    y = moe_wna16_marlin_gemm(
        cache2,
        cache3,
        bank["w2"],
        None,
        bank["w2_s"],
        bank["w2_gs"],
        None,
        None,
        None,
        ws,
        sorted_ids,
        block_experts,
        n_padded,
        topk_weights,
        top_k=1,
        size_m=num_tokens * TOP_K,
        size_n=size_k,
        size_k=size_n,
        **common,
    ).view(num_tokens, TOP_K, size_k)
    out = torch.empty_like(x)
    _finish[(num_tokens,)](
        y,
        data["topk_ids"],
        topk_weights,
        state["norm_w"],
        out,
        size_k,
        data["config"]["local_start"],
        state["norm_eps"],
        num_warps=16,
    )
    return out


def _adaptive_alignment(data):
    x = data["hidden_states"]
    r = x.shape[0] * TOP_K
    routes = torch.empty((32, r), device=x.device, dtype=torch.int32)
    counts = torch.empty((32,), device=x.device, dtype=torch.int32)
    local = torch.empty_like(data["topk_ids"])
    _count_routes[(32,)](
        data["topk_ids"],
        routes,
        counts,
        local,
        r,
        triton.next_power_of_2(r),
        data["config"]["local_start"],
    )
    groups = []
    for block in (16, 32):
        np = triton.cdiv(r + 32 * (block - 1), block) * block
        sorted = torch.empty((np,), device=x.device, dtype=torch.int32)
        experts = torch.empty((np // block,), device=x.device, dtype=torch.int32)
        padded = torch.empty((1,), device=x.device, dtype=torch.int32)
        groups.append((None, sorted, experts, padded, block))
    _emit_alignment[(32,)](
        routes,
        counts,
        groups[0][1],
        groups[0][2],
        groups[0][3],
        groups[1][1],
        groups[1][2],
        groups[1][3],
        r,
        triton.next_power_of_2(r),
        16,
        True,
        triton.next_power_of_2(triton.cdiv(r, 16)),
    )
    return local, groups


def _run(data, state):
    x = data["hidden_states"]
    m, h = x.shape
    # M8 preserves stock accumulation order; N256/K64 and adaptive M16/M32
    # tiles cover larger batches measured on Hopper.
    if m <= 16:
        return _library(data, state)
    if m < 192:
        return _direct(data, state)
    r = m * 8
    local, groups = _adaptive_alignment(data)
    p = torch.empty((r, 2 * h), device=x.device, dtype=x.dtype)
    inter = torch.empty((r, h), device=x.device, dtype=x.dtype)
    y = torch.empty((r, h), device=x.device, dtype=x.dtype)
    g = data["topk_weights"]
    common = dict(
        mul_topk_weights=False,
        is_ep=True,
        b_q_type=scalar_types.float4_e2m1f,
        is_k_full=True,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    for _, sorted, experts, padded, block in groups:
        moe_wna16_marlin_gemm(
            x,
            p,
            state["w13"],
            None,
            state["w13_s"],
            state["w13_gs"],
            None,
            None,
            None,
            state["workspace"],
            sorted,
            experts,
            padded,
            g,
            top_k=8,
            size_m=m,
            size_n=2 * h,
            size_k=h,
            moe_block_size=block,
            **common,
        )
    silu_and_mul(p, inter, expert_ids=local.view(-1), expert_step=1)
    for _, sorted, experts, padded, block in groups:
        moe_wna16_marlin_gemm(
            inter,
            y,
            state["w2"],
            None,
            state["w2_s"],
            state["w2_gs"],
            None,
            None,
            None,
            state["workspace"],
            sorted,
            experts,
            padded,
            g,
            top_k=1,
            size_m=r,
            size_n=h,
            size_k=h,
            moe_block_size=block,
            **common,
        )
    out = torch.empty_like(x)
    _finish[(m,)](
        y,
        data["topk_ids"],
        g,
        state["norm_w"],
        out,
        h,
        data["config"]["local_start"],
        state["norm_eps"],
        num_warps=16,
    )
    return out
