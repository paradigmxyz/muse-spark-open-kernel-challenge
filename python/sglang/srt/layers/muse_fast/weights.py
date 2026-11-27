
from __future__ import annotations

import logging
from typing import Optional

import msgspec
import torch

log = logging.getLogger(__name__)

_NATIVE = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
)


class LayerW(msgspec.Struct):

    idx: int
    sliding: bool
    cos_sin: Optional[torch.Tensor]
    scaling: float
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    attn_alpha: torch.Tensor
    attn_beta: torch.Tensor
    w_pre_ffn: torch.Tensor
    router_w: torch.Tensor
    router_bias: torch.Tensor
    pool_cat: torch.Tensor
    w_pre_exp: torch.Tensor
    post_w: torch.Tensor
    experts: object
    unpool_w: torch.Tensor
    w_post_ffn: torch.Tensor
    ffn_alpha: torch.Tensor
    ffn_beta: torch.Tensor
    w_next: Optional[torch.Tensor]
    layer: object


class ModelW(msgspec.Struct):
    rank: int
    world: int
    local_start: int
    layers: list


def _f32(norm) -> torch.Tensor:
    w = norm._get_effective_weight()
    return w.detach().float().contiguous()


def _coeffs(gate):
    return gate._alpha.reshape(-1).float().contiguous(), gate._beta.reshape(-1).float().contiguous()


@torch.no_grad()
def _pool_cat(mlp) -> torch.Tensor:
    pool = mlp.pre_expert_proj.weight
    wr = mlp.gate.weight.data.float()
    hi = wr.to(torch.bfloat16)
    lo = (wr - hi.float()).to(torch.bfloat16)
    cat = torch.cat([pool.data, hi, lo], dim=0).contiguous()
    mlp.pre_expert_proj.weight = torch.nn.Parameter(cat[: pool.shape[0]], requires_grad=False)
    pool.data = torch.empty(0, dtype=pool.dtype, device=pool.device)
    return cat


@torch.no_grad()
def relayout_experts(layer) -> None:
    from sglang.srt.layers.muse_fast.ops.moe import relayout

    torch.cuda.empty_cache()
    layer.mf_weights = relayout(*(getattr(layer, n) for n in _NATIVE))
    for n in _NATIVE:
        if n in layer._parameters:
            del layer._parameters[n]
        elif hasattr(layer, n):
            delattr(layer, n)
    torch.cuda.empty_cache()


@torch.no_grad()
def prepare_model(model) -> None:
    from sglang.srt.layers.muse_fast import spx
    from sglang.srt.layers.muse_fast.comm import MuseComm
    from sglang.srt.layers.muse_fast.ops import ar2, attn_prefill, attn_verify, gemm, glue, moe
    from sglang.srt.runtime_context import get_schedule

    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    lm = model.model.language_model
    for layer in lm.layers:
        assert layer.is_moe_layer and layer.mlp.pre_expert_proj is not None, "Muse layers are all routed MoE"
        object.__setattr__(layer, "_mf_pool_cat", _pool_cat(layer.mlp))
        experts = layer.mlp.experts
        if isinstance(experts, MuseSpark1xFp4Experts):
            experts.mf_post_w = _f32(experts.post_expert_norm)
    object.__setattr__(lm, "_mf", None)
    MuseComm.init(t_max=_max_forward_tokens())
    ar2.init(MuseComm.get())
    moe.init_state(torch.cuda.current_device(), t_max=MuseComm.get().t_max)
    spx.init(lm, MuseComm.get())
    page_size = get_schedule().page_size
    if page_size in attn_verify.PAGE_SIZES:
        attn_verify.warmup(page_size=page_size)
    gemm._ext()
    glue._ext()
    attn_prefill._ext()


def _max_forward_tokens() -> int:
    from sglang.srt.layers.muse_fast.comm import T_MAX
    from sglang.srt.runtime_context import get_schedule, max_prefill_buffer_tokens

    s = get_schedule()
    prefill = max(max_prefill_buffer_tokens(), s.chunked_prefill_size or 0, s.max_prefill_tokens or 0)
    return min(T_MAX, prefill + 8 * min(s.max_running_requests or 32, 32))


def _layer_w(lm, i) -> LayerW:
    layer = lm.layers[i]
    attn = layer.self_attn
    mlp = layer.mlp
    nxt = lm.layers[i + 1].input_layernorm if i + 1 < len(lm.layers) else None
    a_alpha, a_beta = _coeffs(layer.post_attention_residual_gate)
    f_alpha, f_beta = _coeffs(layer.post_feedforward_residual_gate)
    experts = mlp.experts
    return LayerW(
        idx=i,
        sliding=attn.attn.sliding_window_size > 0,
        cos_sin=attn.rotary_emb.cos_sin_cache if attn.rotary_emb is not None else None,
        scaling=float(attn.attn.scaling),
        qkv_w=attn.qkv_proj.weight,
        o_w=attn.o_proj.weight,
        attn_alpha=a_alpha,
        attn_beta=a_beta,
        w_pre_ffn=_f32(layer.pre_feedforward_layernorm),
        router_w=mlp.gate.weight,
        router_bias=mlp.gate.e_score_correction_bias.float().contiguous(),
        pool_cat=layer._mf_pool_cat,
        w_pre_exp=_f32(mlp.pre_expert_norm),
        post_w=_f32(experts.post_expert_norm),
        experts=getattr(experts, "mf_weights", None),
        unpool_w=mlp.post_expert_proj.weight,
        w_post_ffn=_f32(layer.post_feedforward_layernorm),
        ffn_alpha=f_alpha,
        ffn_beta=f_beta,
        w_next=_f32(nxt) if nxt is not None else None,
        layer=layer,
    )


def model_weights(lm) -> ModelW:
    mw = lm._mf
    if mw is None:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        mw = ModelW(
            rank=parallel.tp_rank,
            world=parallel.tp_size,
            local_start=parallel.moe_ep_rank * (lm.config.num_local_experts // parallel.moe_ep_size),
            layers=[_layer_w(lm, i) for i in range(len(lm.layers))],
        )
        object.__setattr__(lm, "_mf", mw)
    return mw
