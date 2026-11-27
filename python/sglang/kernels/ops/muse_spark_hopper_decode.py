"""Hopper (SM90+) fused decode & verify kernels for Muse Spark Open."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    cls = f"sglang::MuseHopperDecodeOps<{args}>"
    return load_jit(
        "muse_hopper_decode_ops_v3",
        *args,
        cuda_files=["muse_spark/hopper_decode_ops.cuh"],
        cuda_wrappers=[
            ("qknorm_rope_kvstore_fp8", f"{cls}::qknorm_rope_kvstore_fp8"),
            ("rmsnorm_4096_bf16", f"{cls}::rmsnorm_4096_bf16"),
            ("router_fp32_gemv_8192", f"{cls}::router_fp32_gemv_8192"),
            ("routing_top8_256", f"{cls}::routing_top8_256"),
            ("moe_route_align_local32", f"{cls}::moe_route_align_local32"),
            ("silu_and_mul_indexed_4096", f"{cls}::silu_and_mul_indexed_4096"),
            ("post_expert_norm_sum_4096", f"{cls}::post_expert_norm_sum_4096"),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_moe_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    cls = f"sglang::MuseHopperNvfp4MoeOps<{args}>"
    return load_jit(
        "muse_hopper_nvfp4_moe_v27_4_cluster",
        *args,
        cuda_files=["muse_spark/hopper_nvfp4_moe.cuh"],
        cuda_wrappers=[
            ("repack_nvfp4_hopper", f"{cls}::repack_nvfp4_hopper"),
            ("moe_build_chunks_local32", f"{cls}::moe_build_chunks_local32"),
            ("nvfp4_moe_forward", f"{cls}::nvfp4_moe_forward"),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_gqa_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    cls = f"sglang::MuseHopperFp8GqaOps<{args}>"
    return load_jit(
        "muse_hopper_fp8_gqa_v17",
        *args,
        cuda_files=["muse_spark/hopper_fp8_gqa.cuh"],
        cuda_wrappers=[
            ("fp8_gqa_norm_gate", f"{cls}::fp8_gqa_norm_gate"),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_marlin_moe_module() -> Module:
    return load_jit(
        "muse_hopper_marlin_moe_v4",
        cuda_files=["muse_spark/hopper_marlin_moe.cuh"],
        cuda_wrappers=[
            (
                "fused_moe_marlin_w4a16",
                "sglang::MuseHopperMarlinMoeOps::fused_moe_marlin_w4a16",
            ),
            (
                "moe_route_align_dual_local32",
                "sglang::MuseHopperMarlinMoeOps::moe_route_align_dual_local32",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def _jit_skinny_gemm_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    cls = f"sglang::MuseHopperSkinnyGemmOps<{args}>"
    return load_jit(
        "muse_hopper_skinny_gemm_v1",
        *args,
        cuda_files=["muse_spark/hopper_bf16_skinny_gemm.cuh"],
        cuda_wrappers=[
            ("skinny_bf16_gemm", f"{cls}::skinny_bf16_gemm"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def hopper_skinny_bf16_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    partial_f32: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    split_k: int = 4,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    if out is None:
        out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    if norm_weight is not None and split_k < 2:
        split_k = 2
    _jit_skinny_gemm_module().skinny_bf16_gemm(
        x, w, partial_f32, out, norm_weight, split_k, norm_eps
    )
    return out


def choose_fp8_gqa_splits(batch: int, q_len: int, window: int, max_kv_cap: int) -> int:
    eff_kv = min(max_kv_cap, window + q_len) if window > 0 else max_kv_cap
    est_blocks = max(1, (eff_kv + 63) // 64)
    if window > 0:
        if q_len == 1:
            sp = 16 if batch <= 2 else max(4, 128 // max(1, batch))
        else:
            sp = 16 if batch <= 2 else max(8, 128 // max(1, batch))
        return max(1, min(16, est_blocks, sp))
    if q_len == 1:
        target_ctas = 118 if batch == 1 else 512
    else:
        target_ctas = 118 if batch == 1 else 512
    return max(1, min(118, est_blocks, max(1, target_ctas // max(1, batch))))


def hopper_fp8_gqa_norm_gate(
    q_fp8: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    gate: torch.Tensor,
    *,
    batch: int,
    q_len: int,
    page_size: int,
    window: int,
    softmax_scale: float,
    norm_eps: float = 1e-5,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    partial_o: Optional[torch.Tensor] = None,
    partial_lse: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    max_kv_cap = page_table.shape[1] * page_size
    if num_splits is None:
        num_splits = choose_fp8_gqa_splits(batch, q_len, window, max_kv_cap)
    tokens = batch * q_len
    dev = q_fp8.device
    if partial_o is None:
        partial_o = torch.empty(
            (num_splits, tokens, 16, 64), dtype=torch.float32, device=dev
        )
    if partial_lse is None:
        partial_lse = torch.empty(
            (num_splits, tokens, 16), dtype=torch.float32, device=dev
        )
    if out is None:
        out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    _jit_gqa_module().fp8_gqa_norm_gate(
        q_fp8.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        page_table,
        cache_seqlens,
        k_scale,
        v_scale,
        gate,
        partial_o,
        partial_lse,
        out,
        batch,
        q_len,
        page_size,
        window,
        num_splits,
        softmax_scale,
        norm_eps,
    )
    return out


def fused_qknorm_rope_kvstore_fp8(
    qkv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float = 1e-5,
    positions: Optional[torch.Tensor] = None,
    cos_sin: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    skip_loc: int = 0,
    q_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tokens = qkv.shape[0]
    if q_out is None:
        q_out = torch.empty(
            (tokens, num_q_heads, 64), dtype=torch.float8_e4m3fn, device=qkv.device
        )
    _jit_module().qknorm_rope_kvstore_fp8(
        qkv,
        q_out.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        positions,
        cos_sin,
        cache_loc,
        k_scale,
        v_scale,
        skip_loc,
        num_q_heads,
        num_kv_heads,
        eps,
    )
    return q_out


def rmsnorm_4096_bf16(
    x: torch.Tensor,
    effective_weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    _jit_module().rmsnorm_4096_bf16(x, effective_weight, out, eps)
    return out


def router_fp32_gemv_8192(
    x: torch.Tensor, w: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if out is None:
        out = torch.empty(
            (x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device
        )
    _jit_module().router_fp32_gemv_8192(x, w, out)
    return out


def routing_top8_256(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    *,
    sum_hilo: bool = False,
    router_output_multiplier: float = 0.1767766952966369,
    route_scale: float = 1.0,
    division_eps: float = 1e-15,
    outputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    tokens = gating_output.shape[0]
    if outputs is None:
        dev = gating_output.device
        topk_weights = torch.empty((tokens, 8), dtype=torch.float32, device=dev)
        topk_ids = torch.empty((tokens, 8), dtype=torch.int32, device=dev)
    else:
        topk_weights, topk_ids = outputs
    _jit_module().routing_top8_256(
        gating_output,
        bias,
        topk_weights,
        topk_ids,
        sum_hilo,
        router_output_multiplier,
        route_scale,
        division_eps,
    )
    return topk_weights, topk_ids


def moe_route_align_local32(
    topk_ids: torch.Tensor,
    local_start: torch.Tensor,
    block_size: int,
    *,
    buffers: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    numel = topk_ids.numel()
    max_padded = ((numel + 33 * (block_size - 1) + 3) // 4) * 4
    max_blocks = (max_padded + block_size - 1) // block_size
    if buffers is None:
        dev = topk_ids.device
        local_ids = torch.empty((numel,), dtype=torch.int32, device=dev)
        sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=dev)
        expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=dev)
        n_padded = torch.empty((2,), dtype=torch.int32, device=dev)
        active_routes = torch.empty((numel,), dtype=torch.int32, device=dev)
        num_active = torch.empty((1,), dtype=torch.int32, device=dev)
    else:
        local_ids, sorted_ids, expert_ids, n_padded, active_routes, num_active = buffers
    _jit_module().moe_route_align_local32(
        topk_ids,
        local_start,
        local_ids,
        sorted_ids,
        expert_ids,
        n_padded,
        active_routes,
        num_active,
        block_size,
    )
    return local_ids, sorted_ids, expert_ids, n_padded, active_routes, num_active


def silu_and_mul_indexed_4096(
    cache1: torch.Tensor,
    cache2: torch.Tensor,
    active_routes: torch.Tensor,
    num_active: torch.Tensor,
) -> torch.Tensor:
    _jit_module().silu_and_mul_indexed_4096(cache1, cache2, active_routes, num_active)
    return cache2


def post_expert_norm_sum_4096(
    expert_out: torch.Tensor,
    topk_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    local_ids: torch.Tensor,
    eps: float = 1e-8,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(
            (expert_out.shape[0], expert_out.shape[2]),
            dtype=expert_out.dtype,
            device=expert_out.device,
        )
    _jit_module().post_expert_norm_sum_4096(
        expert_out, topk_weights, norm_weight, local_ids, out, eps
    )
    return out


def repack_nvfp4_for_hopper(
    w_raw: torch.Tensor, sf_raw: torch.Tensor, *, is_gated: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_experts = w_raw.shape[0]
    threads = 256 if is_gated else 128
    sf_elems = 64 if is_gated else 32
    dev = w_raw.device
    w_out = torch.empty(
        (num_experts, 64, 64, threads, 4), dtype=torch.int32, device=dev
    )
    sf_out = torch.empty(
        (num_experts, 64, 64, sf_elems, 2), dtype=torch.int32, device=dev
    )
    _jit_moe_module().repack_nvfp4_hopper(
        w_raw.contiguous().view(torch.uint8),
        sf_raw.contiguous().view(torch.uint8),
        w_out,
        sf_out,
        is_gated,
    )
    return w_out, sf_out


def prepare_hopper_nvfp4_bank(weights: dict) -> dict:
    w13, sf13 = repack_nvfp4_for_hopper(
        weights["w13"], weights["w13_sf"], is_gated=True
    )
    w2, sf2 = repack_nvfp4_for_hopper(weights["w2"], weights["w2_sf"], is_gated=False)
    sms = torch.cuda.get_device_properties(w13.device).multi_processor_count
    return {
        "w13": w13,
        "sf13": sf13,
        "gs13": (weights["w13_gs"].float() * 256.0).contiguous(),
        "w2": w2,
        "sf2": sf2,
        "gs2": (weights["w2_gs"].float() * 256.0).contiguous(),
        "num_sms": sms,
    }


def moe_build_chunks_local32(
    topk_ids: torch.Tensor,
    local_start: torch.Tensor,
    chunk_max_m: int,
    *,
    buffers: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    slot_dense_pos, sorted_route_ids, chunk_info, num_chunks = buffers
    _jit_moe_module().moe_build_chunks_local32(
        topk_ids,
        local_start,
        slot_dense_pos,
        sorted_route_ids,
        chunk_info,
        num_chunks,
        chunk_max_m,
    )
    return slot_dense_pos, sorted_route_ids, chunk_info, num_chunks


def nvfp4_moe_forward(
    x: torch.Tensor,
    hopper_bank: dict,
    chunk_meta: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    topk_weights: torch.Tensor,
    post_expert_w: torch.Tensor,
    inter_buf: torch.Tensor,
    dense_exp_out: torch.Tensor,
    partial_f32: torch.Tensor,
    out: torch.Tensor,
    *,
    chunk_max_m: int,
    split_k1: int = 1,
    split_k2: int = 1,
    post_eps: float = 1e-8,
    reduce_comm=None,
) -> torch.Tensor:
    slot_dense_pos, sorted_route_ids, chunk_info, num_chunks = chunk_meta
    _jit_moe_module().nvfp4_moe_forward(
        x,
        hopper_bank["w13"],
        hopper_bank["sf13"],
        hopper_bank["gs13"],
        hopper_bank["w2"],
        hopper_bank["sf2"],
        hopper_bank["gs2"],
        slot_dense_pos,
        sorted_route_ids,
        chunk_info,
        num_chunks,
        topk_weights,
        post_expert_w,
        inter_buf,
        dense_exp_out,
        partial_f32,
        out,
        chunk_max_m,
        split_k1,
        split_k2,
        hopper_bank["num_sms"],
        post_eps,
        reduce_comm.obj if reduce_comm is not None else None,
    )
    return out


def fused_moe_marlin_w4a16(
    a: torch.Tensor,
    w13: torch.Tensor,
    w13_s: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    w2_gs: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_padded: torch.Tensor,
    workspace: torch.Tensor,
    c_tmp: torch.Tensor,
    cache2_dense: torch.Tensor,
    y_out: torch.Tensor,
    *,
    moe_block_size: int,
    top_k: int = 8,
    w13_bps: int = 0,
    w13_cfg: int = 2,
    w2_bps: int = 0,
    w2_cfg: int = 2,
) -> torch.Tensor:
    _jit_marlin_moe_module().fused_moe_marlin_w4a16(
        a,
        w13,
        w13_s,
        w13_gs,
        w2,
        w2_s,
        w2_gs,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        workspace,
        c_tmp,
        cache2_dense,
        y_out,
        moe_block_size,
        top_k,
        w13_bps,
        w13_cfg,
        w2_bps,
        w2_cfg,
    )
    return y_out


# Eager calls on the same stream execute serially. Captures allocate from the
# graph pool so independent graphs can replay concurrently on different streams.
_expert_scratch = {}


def hopper_expert_forward(x, bank, local_start, scores, ids, norm_weight, eps, reduce_comm=None):
    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    device = x.device
    capturing = torch.cuda.is_current_stream_capturing()
    large_prefill = x.shape[0] > 512
    capacity = min(x.shape[0], 4096) if capturing or large_prefill else 512
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    scratch = None if capturing or large_prefill else _expert_scratch.get(key)
    if scratch is None:
        routes = capacity * 8
        metadata = (
            torch.empty(routes, dtype=torch.int32, device=device),
            torch.empty(routes, dtype=torch.int32, device=device),
            torch.empty((routes // 8 + 32, 4), dtype=torch.int32, device=device),
            torch.empty(4, dtype=torch.int32, device=device),
        )
        scratch = (
            metadata,
            x.new_empty((routes, 4096)),
            x.new_empty((routes, 4096)),
            torch.empty(
                (max(16 * 8 * 8, min(128, capacity) * 8 * 2) * 4096,),
                dtype=torch.float32,
                device=device,
            ),
        )
        if not (capturing or large_prefill):
            _expert_scratch[key] = scratch
    metadata, intermediate, expert_out, partial = scratch
    for offset in range(0, x.shape[0], capacity):
        tile = x[offset : offset + capacity]
        rows = tile.shape[0]
        chunk = 8 if rows <= 8 else 16 if rows <= 32 else 64
        sk1 = 4 if rows == 1 else 2 if rows <= 16 else 1
        sk2 = 8 if rows == 1 else 2 if rows <= 128 else 1
        chunk_meta = moe_build_chunks_local32(
            ids[offset : offset + rows], local_start, chunk, buffers=metadata
        )
        nvfp4_moe_forward(
            tile,
            bank,
            chunk_meta,
            scores[offset : offset + rows],
            norm_weight,
            intermediate,
            expert_out,
            partial,
            output[offset : offset + rows],
            chunk_max_m=chunk,
            split_k1=sk1,
            split_k2=sk2,
            post_eps=eps,
            reduce_comm=reduce_comm,
        )
    return output
