from __future__ import annotations
import functools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING
import torch
from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
logger = logging.getLogger(__name__)
_TIGHT_BOUND_LOGGED_SHAPES = set()
if TYPE_CHECKING:
    from tvm_ffi.module import Module
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
GROUP_SIZE = 16
_META_INTS = 196 + 32 * 4
_SPLIT_PARTIAL_FLOATS = 2 * (4096 * 2 * 2 * 128) * 4
_COUNTER_INTS = 4096
_STAGED_PLANS = (
    (8, (8, 4, 4, 0, 2, 0, 2)),
    (16, (16, 1, 4, 0, 2, 128, 4)),
    (96, (16, 1, 4, 32, 3, 128, 4)),
    (128, (48, 1, 3, 72, 2, 96, 4)),
    (2048, (48, 1, 3, 96, 2, 96, 4)),
    (8192, (48, 1, 3, 128, 2, 96, 4)),
    (None, (64, 1, 3, 128, 2, 96, 4)),
)
def is_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    top_k: int,
    is_gated: bool,
    device: torch.device | None = None,
) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    return (
        hidden_size == HIDDEN_SIZE
        and intermediate_size == INTERMEDIATE_SIZE
        and num_local_experts == NUM_LOCAL_EXPERTS
        and top_k == TOP_K
        and is_gated
    )
@cache_once
def _bs1_module(num_sms: int) -> Module:
    return load_jit(
        "muse_spark_w4a16_moe_bs1",
        *make_cpp_args(num_sms),
        cuda_files=["moe/muse_spark_w4a16/gemm.cuh"],
        cuda_wrappers=[
            ("run", f"muse_spark_w4a16::bs1_moe<{4 * num_sms}, {2 * num_sms}>")
        ],
    )
_META_INTS_FLIP = _META_INTS + 36
_FLIP_FBASE = 1 << 20
@cache_once
def _staged_module(plan: tuple) -> Module:
    args = make_cpp_args(*plan)
    wraps = [
        ("run", f"muse_spark_w4a16::staged_moe<{args}>"),
        ("run_perm", f"muse_spark_w4a16::staged_moe<{args}, true>"),
    ]
    if plan[0] >= 48 and plan[1] == 1 and plan[3] > 0:
        wraps += [
            ("run_flip", f"muse_spark_w4a16::staged_moe_flip<{args}>"),
            ("run_flip_perm", f"muse_spark_w4a16::staged_moe_flip<{args}, true>"),
        ]
    return load_jit(
        "muse_spark_w4a16_moe_staged",
        *args,
        cuda_files=["moe/muse_spark_w4a16/gemm.cuh"],
        cuda_wrappers=wraps,
    )
@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count
def _lps_k(p: torch.Tensor) -> torch.Tensor:
    return ((p >> 1) & 3) << 5 | ((p >> 4) & 7) << 2 | ((p >> 3) & 1) << 1 | (p & 1)
@functools.cache
def _bitpos() -> dict:
    table = {}
    for r in range(4):
        for half in range(2):
            for b in range(4):
                t = (6, 7, 8, 15)[b] + 16 * half
                table[(r, half, b)] = (
                    t,
                    t - 4,
                    (t + 6) % 32,
                    t + 2 if t in (8, 24) else t - 6,
                )[r]
    assert sorted(table.values()) == list(range(32))
    return table
@functools.cache
def _row_order(gated: bool, device: torch.device) -> torch.Tensor:
    tiles = 2 * INTERMEDIATE_SIZE // 128 if gated else HIDDEN_SIZE // 128
    c, w, mf, r = torch.meshgrid(
        torch.arange(tiles),
        torch.arange(4),
        torch.arange(2),
        torch.arange(16),
        indexing="ij",
    )
    if gated:
        p = (c & 1) * 64 + w * 16 + 2 * (r & 7) + (r >> 3)
        rows = mf * INTERMEDIATE_SIZE + (c >> 1) * 128 + _lps_k(p)
    else:
        rows = c * 128 + w * 32 + 4 * (r & 7) + 2 * (r >> 3) + mf
    return rows.flatten().to(device)
@functools.cache
def _k_order(k: int, device: torch.device) -> torch.Tensor:
    blocks = torch.arange(k // 128)[:, None] * 128
    return (blocks + _lps_k(torch.arange(128))[None, :]).flatten().to(device)
def _pack_matrix(
    codes: torch.Tensor,
    scales: torch.Tensor,
    row_order: torch.Tensor,
    kperm: torch.Tensor,
) -> torch.Tensor:
    R, K = codes.shape[0], codes.shape[1] * 2
    G, KT = R // 16, K // 128
    s = scales[row_order].float()
    if not bool((s >= 0).all()):
        raise ValueError("NVFP4 W4A16 MoE requires non-negative block scales")
    c = codes[row_order].masked_fill(
        (s == 0).repeat_interleave(GROUP_SIZE // 2, dim=1), 0
    )
    nib = torch.stack((c & 0xF, c >> 4), dim=-1).reshape(R, K).to(torch.int32)[:, kperm]
    nib = nib.view(G, 2, 8, KT, 2, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 6, 1, 8)
    word = torch.zeros(nib.shape[:6], dtype=torch.int32, device=codes.device)
    for (r, half, b), pos in _bitpos().items():
        ch, rh = r >> 1, r & 1
        word |= ((nib[..., ch, rh, half] >> b) & 1) << pos
    del nib
    code_bytes = word.contiguous().view(torch.uint8).view(G, KT, 1024)
    enc = (((s * 128.0).half().view(torch.int16).to(torch.int32) >> 7) & 0xFF).to(
        torch.uint8
    )
    enc = enc.view(G, 2, 8, KT, 8).permute(0, 3, 2, 4, 1).reshape(G, KT, 128)
    blocks = torch.cat((code_bytes, enc), dim=-1)
    return (
        blocks.view(R // 128, 8, KT, 1152)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(R // 128, KT, 9216)
    )
def packed_weight_shape(weight: torch.Tensor) -> tuple[int, int, int, int]:
    E, N, K2 = weight.shape
    return (E, N // 128, 2 * K2 // 128, 9216)
def pack_muse_w4a16_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    gated: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    E, N, K2 = weight.shape
    K = 2 * K2
    expect = (
        (2 * INTERMEDIATE_SIZE, HIDDEN_SIZE)
        if gated
        else (HIDDEN_SIZE, INTERMEDIATE_SIZE)
    )
    if (N, K) != expect or weight_scale.shape != (E, N, K // GROUP_SIZE):
        raise ValueError(f"unexpected NVFP4 expert shape {tuple(weight.shape)}")
    if weight_scale.dtype != torch.float8_e4m3fn:
        raise ValueError("NVFP4 W4A16 MoE requires float8_e4m3fn block scales")
    shape = packed_weight_shape(weight)
    if out is None:
        out = torch.empty(shape, dtype=torch.uint8, device=weight.device)
    elif out.shape != shape or out.dtype != torch.uint8 or not out.is_contiguous():
        raise ValueError(f"out must be a contiguous uint8 tensor of shape {shape}")
    rows = _row_order(gated, weight.device)
    kperm = _k_order(K, weight.device)
    for e in range(E):
        out[e] = _pack_matrix(weight[e], weight_scale[e], rows, kperm)
    return out
def global_scale_for_kernel(global_scale: torch.Tensor) -> torch.Tensor:
    return (global_scale.float() * 128.0).contiguous()
@dataclass
class MuseW4A16MoEState:
    counters: torch.Tensor
def make_state(device: torch.device) -> MuseW4A16MoEState:
    device = torch.device(device)
    num_sms = _num_sms(device)
    parallel_compile(
        [functools.partial(_bs1_module, num_sms)]
        + [functools.partial(_staged_module, plan) for _, plan in _STAGED_PLANS]
    )
    _warm_up(device)
    return MuseW4A16MoEState(
        counters=torch.zeros(_COUNTER_INTS, dtype=torch.int32, device=device)
    )
@cache_once
def _warm_up(device: torch.device) -> None:
    probe = MuseW4A16MoEState(
        counters=torch.zeros(_COUNTER_INTS, dtype=torch.int32, device=device)
    )
    unused = torch.empty(1, dtype=torch.uint8, device=device)
    ones = torch.ones(
        max(NUM_LOCAL_EXPERTS, HIDDEN_SIZE), dtype=torch.float32, device=device
    )
    for m in [1, 2] + [limit + 1 for limit, _ in _STAGED_PLANS if limit is not None]:
        muse_spark_w4a16_moe(
            torch.zeros((m, HIDDEN_SIZE), dtype=torch.bfloat16, device=device),
            torch.full((m, TOP_K), -1, dtype=torch.int32, device=device),
            torch.zeros((m, TOP_K), dtype=torch.float32, device=device),
            unused,
            unused,
            ones,
            ones,
            ones,
            probe,
            local_expert_offset=0,
            eps=1e-6,
        )
    torch.cuda.synchronize(device)
def muse_spark_w4a16_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    state: MuseW4A16MoEState,
    *,
    local_expert_offset: int,
    eps: float,
    pre_permuted_xp: torch.Tensor | None = None,
    flip_ctx: tuple | None = None,
) -> torch.Tensor:
    m = hidden_states.shape[0]
    device = hidden_states.device
    out = torch.empty((m, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    if m == 0:
        return out
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    weights = (w13, w2, w13_global_scale, w2_global_scale, norm_weight)
    lo = int(local_expert_offset)
    if m == 1:
        inter = torch.empty(
            (TOP_K, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device
        )
        y = torch.empty((TOP_K, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        _bs1_module(_num_sms(device)).run(x, ids, tw, *weights, inter, y, out, lo, eps)
        return out
    assert pre_permuted_xp is None or m >= 2, "pre-permuted Xp needs the staged path"
    plan = next(p for limit, p in _STAGED_PLANS if limit is None or m <= limit)
    if plan[0] == 64 and m > 8192 and m not in _TIGHT_BOUND_LOGGED_SHAPES:
        _TIGHT_BOUND_LOGGED_SHAPES.add(m)
        logger.info("staged tight-bound grid engaged: (m=%d, slots=%d)" % (m, 2 * _num_sms(device)))
        logger.info("finalize regdiet engaged: regs=70, gs=2")
    npairs = m * TOP_K
    use_flip = flip_ctx is not None and plan[0] >= 48 and plan[1] == 1 and plan[3] > 0
    meta = torch.empty((_META_INTS_FLIP if use_flip else _META_INTS) + npairs, dtype=torch.int32, device=device)
    inter = torch.empty(
        (npairs, INTERMEDIATE_SIZE), dtype=torch.bfloat16, device=device
    )
    y = torch.empty((npairs, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    partials = torch.empty(_SPLIT_PARTIAL_FLOATS, dtype=torch.float32, device=device)
    if use_flip:
        w13s, w2s, gs13s, gs2s, ptgt, pslot, hdev, haddr, rank = flip_ctx
        ids_rw = torch.empty_like(ids)
        x_perm = pre_permuted_xp if pre_permuted_xp is not None else torch.empty_like(x)
        mod = _staged_module(plan)
        fn = mod.run_flip_perm if pre_permuted_xp is not None else mod.run_flip
        fn(
            x, ids, tw, *weights, state.counters, meta, inter, y, partials, x_perm, out,
            w13s, w2s, gs13s, gs2s, ptgt, pslot, hdev, ids_rw, haddr, lo, rank, _FLIP_FBASE, eps,
        )
        return out
    if pre_permuted_xp is not None:
        x_perm = pre_permuted_xp
        _staged_module(plan).run_perm(
            x,
            ids,
            tw,
            *weights,
            state.counters,
            meta,
            inter,
            y,
            partials,
            x_perm,
            out,
            lo,
            eps,
        )
        return out
    x_perm = torch.empty_like(x)
    _staged_module(plan).run(
        x,
        ids,
        tw,
        *weights,
        state.counters,
        meta,
        inter,
        y,
        partials,
        x_perm,
        out,
        lo,
        eps,
    )
    return out
__all__ = [
    "MuseW4A16MoEState",
    "global_scale_for_kernel",
    "is_supported",
    "make_state",
    "muse_spark_w4a16_moe",
    "pack_muse_w4a16_weight",
    "packed_weight_shape",
]
