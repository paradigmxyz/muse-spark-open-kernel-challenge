from __future__ import annotations

import types

import torch

from sglang.kernels.ops.moe.muse_spark_nvfp4_moe import (
    HIDDEN,
    INTERMEDIATE,
    LOCAL_EXPERTS,
    TOP_K,
    pack_experts,
)

NUM_EXPERTS = 256
POST_NORM_EPS = 1e-8
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def random_nvfp4(rows: int, cols: int, experts: int, gen: torch.Generator, device: torch.device):
    codes = torch.randint(0, 256, (experts, rows, cols // 2), generator=gen, device=device, dtype=torch.int32)
    codes = codes.to(torch.uint8)
    sf = torch.randint(0x38, 0x58, (experts, rows, cols // 16), generator=gen, device=device, dtype=torch.int32)
    sf = sf.to(torch.uint8).view(torch.float8_e4m3fn)
    gs = 0.02 * (1.0 + 0.5 * torch.rand((experts,), generator=gen, device=device))
    return codes, sf, gs


def dequant(codes: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    grid = torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)
    nib = torch.stack((codes & 0xF, codes >> 4), -1).flatten(-2).long()
    mag = grid[nib & 7]
    val = torch.where((nib & 8) != 0, -mag, mag)
    rows, k = val.shape
    scale = sf.view(torch.float8_e4m3fn).float() * gs
    return (val.view(rows, k // 16, 16) * scale.unsqueeze(-1)).view(rows, k)


def publish_test_context() -> None:
    from sglang.test.test_utils import publish_build_topology

    publish_build_topology(tp_size=1, ep_size=1, pp_size=1)


def make_weights(seed: int = 5252, device: torch.device = torch.device("cuda")) -> dict:
    publish_test_context()
    gen = torch.Generator(device=device).manual_seed(seed)
    gate_up, gate_up_sf, gs13_gate = random_nvfp4(2 * INTERMEDIATE, HIDDEN, LOCAL_EXPERTS, gen, device)
    down, down_sf, gs2 = random_nvfp4(HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, gen, device)
    gs13 = torch.stack((gs13_gate, gs13_gate * 1.25), 1).contiguous()
    post_norm_w = (1.0 + 0.1 * torch.randn((HIDDEN,), generator=gen, device=device)).to(torch.bfloat16)
    w13, w2 = pack_experts(gate_up, gate_up_sf, down, down_sf)
    return dict(
        gate_up=gate_up, gate_up_sf=gate_up_sf, gs13=gs13, down=down, down_sf=down_sf, gs2=gs2,
        post_norm_w=post_norm_w, w13=w13, w2=w2,
    )


def routing(num_tokens: int, seed: int, device: torch.device = torch.device("cuda")):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((num_tokens, HIDDEN), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((num_tokens, NUM_EXPERTS), generator=gen, device=device)
    z = torch.randn((NUM_EXPERTS,), generator=gen, device=device)
    u = torch.rand((NUM_EXPERTS,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    per_rank = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=NUM_EXPERTS // LOCAL_EXPERTS)
    ids = (ids - LOCAL_EXPERTS * per_rank.argmax()) % NUM_EXPERTS
    weights = (routed.values / routed.values.sum(-1, keepdim=True)).float()
    return x, ids.to(torch.int32).contiguous(), weights.contiguous()


def reference(x, ids, topk_w, w) -> torch.Tensor:
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf = x.float()
    ids = ids.long()
    for e in torch.unique(ids).tolist():
        if e >= LOCAL_EXPERTS:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        gate = xf[tok] @ dequant(w["gate_up"][e][:INTERMEDIATE], w["gate_up_sf"][e][:INTERMEDIATE], w["gs13"][e, 0]).T
        up = xf[tok] @ dequant(w["gate_up"][e][INTERMEDIATE:], w["gate_up_sf"][e][INTERMEDIATE:], w["gs13"][e, 1]).T
        inter = torch.nn.functional.silu(gate) * up
        y = inter @ dequant(w["down"][e], w["down_sf"][e], w["gs2"][e]).T
        y = y * w["post_norm_w"].float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * topk_w[tok, slot].unsqueeze(1))
    return out


def marlin_bank(w) -> dict:
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
        w13_weight=w["gate_up"].clone(),
        w2_weight=w["down"].clone(),
        w13_weight_scale=w["gate_up_sf"].clone(),
        w2_weight_scale=w["down_sf"].clone(),
        w13_weight_scale_2=w["gs13"][:, 0].contiguous().clone(),
        w2_weight_scale_2=w["gs2"].clone(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    device = w["gate_up"].device
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return dict(layer=layer, expert_map=expert_map, workspace=marlin_make_workspace(device, max_blocks_per_sm=4),
                norm_weight=w["post_norm_w"])


def marlin_experts(x, ids, topk_w, bank) -> torch.Tensor:
    from sgl_kernel.scalar_type import scalar_types

    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    layer = bank["layer"]
    num_tokens = x.shape[0]
    local_ids = bank["expert_map"][ids.long()].contiguous()
    for block_size_m in (8, 16, 32, 48, 64):
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, NUM_EXPERTS)
    cache1 = torch.empty((num_tokens * TOP_K, 2 * INTERMEDIATE), device=x.device, dtype=x.dtype)
    cache2 = torch.empty((num_tokens * TOP_K, INTERMEDIATE), device=x.device, dtype=x.dtype)
    cache3 = torch.empty((num_tokens * TOP_K, HIDDEN), device=x.device, dtype=x.dtype)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False,
                  expert_ids_are_sorted=True, has_inactive_prefix_count=False)
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, layer.w13_weight, None, layer.w13_weight_scale, layer.w13_weight_scale_2, None, None, None,
        bank["workspace"], sorted_ids, block_experts, n_padded, topk_w, top_k=TOP_K,
        size_m=num_tokens, size_n=2 * INTERMEDIATE, size_k=HIDDEN, **common)
    silu_and_mul(cache1.view(-1, 2 * INTERMEDIATE), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, layer.w2_weight, None, layer.w2_weight_scale, layer.w2_weight_scale_2, None, None, None,
        bank["workspace"], sorted_ids, block_experts, n_padded, topk_w, top_k=1,
        size_m=num_tokens * TOP_K, size_n=HIDDEN, size_k=INTERMEDIATE, **common).view(num_tokens, TOP_K, HIDDEN)
    return fused_post_expert_norm_weighted_sum(
        y, topk_w, norm_weight=bank["norm_weight"], eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)


def rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-12)).item()
