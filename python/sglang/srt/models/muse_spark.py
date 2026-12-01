"""Torch-native Muse 1.2 / Muse Spark text model for SGLang.

BF16 checkpoints run a plain ``torch.nn.functional.linear`` expert loop.
Serialized ModelOpt NVFP4 expert weights stay packed and are executed by the
public FlashInfer TRT-LLM MoE kernel via the public ModelOpt quant method. Muse
applies its post-expert norm between GEMM2 and the top-k combine, which that
kernel fuses together, so the combine is finished separately by the CuTeDSL op
in ``sglang_meta_common/ops`` (with a torch fallback).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import weakref
from typing import Iterable, List, Optional, Tuple

import torch
import torch.distributed
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS,
    gemm_ag_supported,
    large_projection_device,
)
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
    all_gather_norm_residual,
    all_gather_norm_residual_supported,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    MAX_TOKENS as ROUTER_GEMM_MAX_TOKENS,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
    router_gemv_cute,
    router_gemv_cute_eligible,
    router_gemv_cute_fits,
)
from sglang.kernels.ops.gemm.muse_spark_router_mma import (
    MAX_TOKENS as ROUTER_MMA_MAX_TOKENS,
    MIN_TOKENS as ROUTER_MMA_MIN_TOKENS,
    router_mma,
    router_mma_fits,
    router_mma_pack,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.layernorm.muse_spark_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
)
from sglang.srt.configs.muse_spark import (
    MuseSparkTextConfig,
    should_skip_weight_loading,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    gemm_ag,
    gemm_local,
    reserve_projection_workspace,
)
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor as OSSLogitsProcessor
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.muse_spark import muse_spark_expert_placement as expert_placement
from sglang.srt.layers.muse_spark import muse_spark_expert_rebalance as expert_rebalance
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    ROUTE_PREP_EARLY_NORM,
    ROUTE_PREP_LOCAL_IDS,
    ROUTE_PREP_SIDE_ALIGN,
    MuseSpark1xFp4Experts,
    _resolve_moe_runner_backend,
)
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
    QKVOGateParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_forward, get_memory, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


class MuseSpark1xLogitsProcessor(OSSLogitsProcessor):
    """Public logits pipeline with the checkpoint-requested accumulator dtype."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.use_fp32_output = True

    def _compute_lm_head(
        self, hidden_states, lm_head, embedding_bias=None, *, out=None
    ):
        if not hasattr(lm_head, "weight"):
            return super()._compute_lm_head(
                hidden_states, lm_head, embedding_bias, out=out
            )
        output_dtype = torch.float32 if self.use_fp32_output else lm_head.weight.dtype
        if use_intel_amx_backend(lm_head):
            # ParallelLMHead swaps in PackWeightMethod on CPU+AMX, which repacks
            # .weight into a VNNI blocked layout *without changing its shape*, so
            # a plain mm silently returns garbage instead of failing.
            logits = torch.ops.sgl_kernel.weight_packed_linear(
                hidden_states.to(lm_head.weight.dtype),
                lm_head.weight,
                None,
                True,
            ).to(output_dtype)
        else:
            if out is not None and out.shape != (
                hidden_states.shape[0],
                lm_head.weight.shape[0],
            ):
                out = None
            logits = torch.mm(
                hidden_states.to(lm_head.weight.dtype),
                lm_head.weight.T,
                out_dtype=output_dtype,
                out=out,
            )
        if embedding_bias is not None:
            logits = logits + embedding_bias
        return logits


def _quantization_name(quant_config: Optional[QuantizationConfig]) -> Optional[str]:
    if quant_config is None:
        return None
    get_name = getattr(quant_config, "get_name", None)
    return get_name() if get_name is not None else type(quant_config).__name__


def _uses_nvfp4_experts(
    quant_config: Optional[QuantizationConfig], layer_prefix: str
) -> bool:
    if _quantization_name(quant_config) != "modelopt_fp4":
        return False
    excluded = getattr(quant_config, "exclude_modules", None) or []
    return not is_layer_skipped(add_prefix("mlp.experts", layer_prefix), excluded)


def _uses_gptq_int4_experts(
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the CPU quant config selects the GPTQ-packed expert path."""
    if not _is_cpu or quant_config is None:
        return False
    quant_name = _quantization_name(quant_config)
    if quant_name == "gptq":
        return True
    if quant_name != "auto-round":
        return False
    return "gptq" in getattr(quant_config, "packing_format", "") or "gptq" in getattr(
        quant_config, "backend", ""
    )


@functools.lru_cache(maxsize=1)
def _is_hopper() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


@functools.lru_cache(maxsize=1)
def _route_prep_mask() -> int:
    field = envs.SGLANG_MUSE_SPARK_SM90_ROUTE_PREP
    raw = os.getenv(field.name)
    try:
        mask = field.default if raw is None else int(raw)
    except ValueError:
        mask = -1
    if not 0 <= mask <= 15:
        logger.warning(
            "Invalid %s=%r, using the default %d", field.name, raw, field.default
        )
        mask = field.default
    return mask


def _split_bf16_router_supported() -> bool:
    return _is_hopper()


def _use_split_bf16_router(num_tokens: int) -> bool:
    if num_tokens <= ROUTER_GEMM_MAX_TOKENS or not _split_bf16_router_supported():
        return False
    return True


def _router_num_tokens(hidden_states: torch.Tensor) -> int:
    if getattr(get_forward(), "sp_active", False):
        return layernorm_sp.sp_num_tokens()
    return hidden_states.shape[0]


def _inplace_ar_buffer(
    comm, rows: int, cols: int, dtype: torch.dtype
) -> Optional[torch.Tensor]:
    take = getattr(comm, "inplace_buffer", None)
    if (
        take is None
        or rows <= 0
        or getattr(get_forward(), "sp_active", False)
        or torch.compiler.is_compiling()
    ):
        return None
    return take((rows, cols), dtype)


def _writes_into_like_apply(linear: nn.Module) -> bool:
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedLinearMethod,
        get_bf16_gemm_backend,
    )

    backend = get_bf16_gemm_backend()
    return (
        type(linear.quant_method) is UnquantizedLinearMethod
        and linear.weight.dtype == torch.bfloat16
        and linear.bias is None
        and not use_intel_amx_backend(linear)
        and not (backend.is_cutedsl() or backend.is_gemv())
    )


def _placement_unsupported(experts: nn.Module) -> Optional[str]:
    """Why a layer's experts cannot take a placement table, or None.

    A table only moves whole experts, which is exact when nothing reduces over the local experts.
    """
    if isinstance(experts, MuseSpark1xBf16Experts):
        if getattr(experts, "use_megamoe", False):
            return (
                "its BF16 experts run the MegaMoE path, which rebuilds their "
                "weights in a layout placement has not been checked against"
            )
        return None
    if not isinstance(experts, MuseSpark1xFp4Experts):
        return f"it holds {type(experts).__name__}, not packed NVFP4 or BF16 experts"
    if getattr(experts.quant_config, "use_per_token_activation", False):
        return None
    if getattr(experts, "use_marlin", False) and not getattr(
        experts, "use_megamoe", False
    ):
        return None
    return (
        "its experts run the TRT-LLM or MegaMoE path with static activation "
        "scales, taken as the max over the rank's local experts; placement "
        "needs the Marlin path or per-token activation scales"
    )


def _replicas_unsupported(
    nvfp4_checkpoint: bool, int4_checkpoint: bool, use_megamoe: bool
) -> Optional[str]:
    if not nvfp4_checkpoint or int4_checkpoint:
        return "its experts are not packed NVFP4 (BF16 and int4 experts take no replica)"
    if use_megamoe:
        return "its experts run the MegaMoE path"
    if not _resolve_moe_runner_backend().is_marlin():
        return "its experts run the TRT-LLM path; replicas need the Marlin weights"
    if not is_cuda() or get_device_capability() != (9, 0):
        return "replica slots are served by the SM90 wgmma kernel only"
    return None


def _placement_logical_ids(
    phys_to_logical: torch.Tensor, ids: torch.Tensor
) -> torch.Tensor:
    logical = phys_to_logical[ids.clamp(min=0).long()]
    return torch.where(ids >= 0, logical.to(ids.dtype), ids)


def _placed_moe_layers(model: nn.Module) -> dict:
    return {
        prefix: module
        for prefix, module in model.named_modules()
        if isinstance(module, MuseSpark1xMoE) and module.expert_placement is not None
    }


def _placement_router_rows(
    placed: dict, name: str, loaded_weight: torch.Tensor
) -> Optional[torch.Tensor]:
    prefix, sep, leaf = name.rpartition(".gate.")
    moe = placed.get(prefix) if sep else None
    if moe is None or leaf not in ("weight", "e_score_correction_bias"):
        return None
    if loaded_weight.shape[0] != moe.num_experts:
        raise RuntimeError(
            f"Expert placement needs the full router for {name}: "
            f"checkpoint rows={loaded_weight.shape[0]}, experts={moe.num_experts}"
        )
    rows = torch.tensor(
        moe.expert_placement, dtype=torch.long, device=loaded_weight.device
    )
    return loaded_weight.index_select(0, rows)


def _placement_expert_leaves(moe: nn.Module) -> set:
    slots = getattr(moe.experts, "num_slots", moe.num_local_experts)
    return {
        f"experts.{name}"
        for name, param in moe.experts.named_parameters(recurse=False)
        if param.dim() >= 1 and param.shape[0] == slots
    }


def _replica_entries(moes) -> dict:
    return {
        moe.layer_idx: {
            "pairs": [list(p) for p in moe.expert_replicas],
            "served": bool(moe.replicas_served),
        }
        for moe in moes
        if moe.expert_replicas
    }


def _check_placement_loads(model: nn.Module, placed: dict, loads: dict) -> None:
    if not getattr(model, "_placement_first_load_checked", False):
        model._placement_first_load_checked = True
        parallel = get_parallel()
        group = parallel.tp_group if getattr(parallel, "tp_size", 1) > 1 else None
        expert_placement.check_ranks_agree(
            group,
            {moe.layer_idx: moe.expert_placement for moe in placed.values()},
            _replica_entries(placed.values()),
        )
        for prefix, moe in placed.items():
            got = loads.get(prefix)
            if not got:
                continue
            missing = (_placement_expert_leaves(moe) | {"gate.weight"}) - got
            if missing:
                raise RuntimeError(
                    f"Expert placement: {prefix} loaded {sorted(got)} in physical "
                    f"order but not {sorted(missing)}"
                )
        unplaced = sorted(
            set(expert_placement.table_layers())
            - {moe.layer_idx for moe in placed.values()}
        )
        if unplaced:
            (logger.warning if expert_placement.strict() else logger.info)(
                "Muse expert placement: table layers %s are not placed (dense, "
                "unquantized, out of range, or refused: %s); they keep the "
                "identity placement",
                unplaced,
                expert_placement.refused_layers(),
            )
    if loads:
        logger.info(
            "Muse expert placement loaded: %d of %d placed layers, %d tensors",
            len(loads),
            len(placed),
            sum(len(v) for v in loads.values()),
        )
        replicated = [moe for moe in placed.values() if moe.expert_replicas]
        if replicated:
            served = {moe.layer_idx: moe.expert_replicas for moe in replicated}
            logger.info(
                "Muse expert replicas loaded: rank %d, %d layers (%d served), %d "
                "replica slots a layer, %d bytes, replica digest %s",
                replicated[0].ep_rank,
                len(replicated),
                sum(1 for moe in replicated if moe.replicas_served),
                expert_placement.REPLICAS_PER_RANK,
                sum(moe.replica_bytes_loaded for moe in replicated),
                expert_placement.replica_digest(served)[:16],
            )


# Hopper router logits at the verify sizes of one to four requests.
# The CuTe GEMV that this router already runs on Blackwell gets the operands rounded to
# TF32 the way cuBLAS rounds them. Every product is then the one cuBLAS forms and is
# exact in FP32, so only the order of the FP32 sum differs.
# The router unit of this team's kernel-track entry
# (kernels/ops/gemm/muse_spark_router_mma.py) forms the same BF16 products in one launch
# and adds them in another order.
# Ranks on different summation orders can resolve a near-tie differently, and the
# all-reduced output is then a wrong sum.
_SM90_GEMV_TOKENS = ROUTER_GEMM_MAX_TOKENS
_TF32_RULES = ("nearest", "truncate", "even")
_SM90_STOCK = {"gemv": None, "mma": False, "gemv_fused": False}


def _sm90_router_switch(raw: Optional[str]) -> Tuple[frozenset, str]:
    tokens = set((raw or "").lower().replace(" ", "").split(",")) - {""}
    if tokens and tokens <= {"gemv", "mma"}:
        return frozenset(tokens), ""
    if tokens and tokens <= {"0", "off", "false", "no"}:
        return frozenset(), ""
    if tokens <= {"1", "on", "true", "yes"}:
        return frozenset(("gemv", "mma")), ""
    return frozenset(("gemv", "mma")), f" (unknown value {raw!r}, using the default: on)"


_SM90_PATHS, _SM90_SWITCH_NOTE = _sm90_router_switch(
    os.getenv("SGLANG_MUSE_SPARK_SM90_ROUTER")
)
_SM90_ROUTERS: list = []
_SM90: dict = {"decision": None, "mode_logged": False, "deferred_logged": False}


def _tp_rank_for_log() -> int:
    try:
        return int(get_parallel().tp_rank)
    except Exception:
        return -1


def _sm90_log_mode() -> None:
    if _SM90["mode_logged"] or not _is_hopper():
        return
    _SM90["mode_logged"] = True
    (logger.warning if _SM90_SWITCH_NOTE else logger.info)(
        "Router logits on sm_90: rank=%d, SGLANG_MUSE_SPARK_SM90_ROUTER selects %s%s",
        _tp_rank_for_log(),
        "+".join(sorted(_SM90_PATHS)) or "stock",
        _SM90_SWITCH_NOTE,
    )


def _round_tf32(t: torch.Tensor, rule: str) -> torch.Tensor:
    """FP32 values rounded to TF32 (10 mantissa bits), as a new FP32 tensor."""
    bits = t.view(torch.int32)
    if rule == "truncate":
        return (bits & -0x2000).view(torch.float32)
    # "nearest" sends ties away from zero, "even" to the even neighbour.
    half = 0x1000 if rule == "nearest" else 0xFFF + ((bits >> 13) & 1)
    return (bits + half).bitwise_and_(-0x2000).view(torch.float32)


def _sm90_replayed(fn, x: torch.Tensor) -> torch.Tensor:
    eager = fn(x)
    if not torch.equal(fn(x), eager):
        raise RuntimeError("two launches differ")
    static = torch.zeros_like(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(static)
    static.copy_(x)
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        if not torch.equal(out, eager):
            raise RuntimeError("a graph replay differs from the eager launch")
    return eager


@torch.no_grad()
def _sm90_gemv_self_check(device: torch.device, experts: int, hidden: int) -> str:
    """The operand rounding of the stock 8-token product; raises if unusable.

    Small integers make every partial sum exact, so the kernel has to return the stock bits there in
    whatever order it adds.
    """
    tokens = _SM90_GEMV_TOKENS
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    xi = torch.randint(-8, 9, (tokens, hidden), generator=gen, device=device).float()
    wi = torch.randint(-8, 9, (experts, hidden), generator=gen, device=device).float()
    if not router_gemv_cute_fits(xi, wi):
        raise RuntimeError("shape outside router_gemv_cute")
    if not torch.equal(router_gemv_cute(xi, wi), F.linear(xi, wi)):
        raise RuntimeError("kernel differs from F.linear on exactly summable inputs")
    fp32 = torch.float32
    xv = torch.randn(tokens, generator=gen, device=device, dtype=fp32)
    wv = torch.randn(experts, tokens, generator=gen, device=device, dtype=fp32)
    low = torch.tensor(
        [0x1000, 0x3000, 0x1001, 0x0FFF], dtype=torch.int32, device=device
    )
    xb, wb = xv.view(torch.int32), wv.view(torch.int32)
    xb[:4] = (xb[:4] & -0x4000) | low
    wb[:4] = (wb[:4] & -0x4000) | low[:, None]
    step = hidden // tokens
    cols = [i * step + i * 37 % step for i in range(tokens)]
    x = torch.zeros(tokens, hidden, device=device, dtype=fp32)
    w = torch.zeros(experts, hidden, device=device, dtype=fp32)
    x[list(range(tokens)), cols] = xv
    w[:, cols] = wv
    stock = F.linear(x, w)
    for rule in _TF32_RULES:
        fast = router_gemv_cute(_round_tf32(x, rule), _round_tf32(w, rule))
        if torch.equal(fast, stock):
            break
    else:
        raise RuntimeError("no TF32 operand rounding reproduces F.linear")
    w = torch.randn(experts, hidden, generator=gen, device=device, dtype=fp32)
    x = torch.randn(tokens, hidden, generator=gen, device=device, dtype=fp32)
    wr = _round_tf32(w, rule)
    out = _sm90_replayed(lambda t: router_gemv_cute(_round_tf32(t, rule), wr), x)
    ref = F.linear(x, w)
    err = float((out - ref).norm() / ref.norm())
    if not err <= 3e-5:
        raise RuntimeError(f"path differs from F.linear by {err:.1e} on normal inputs")
    return rule


@torch.no_grad()
def _sm90_gemv_fused_check(w: torch.Tensor, rule: str) -> str:
    device, n = w.device, _SM90_GEMV_TOKENS * w.shape[1]
    try:
        gen = torch.Generator(device=device)
        gen.manual_seed(1)

        def draw(high: int) -> torch.Tensor:
            return torch.randint(0, high, (n,), generator=gen, device=device)

        mantissa = draw(1 << 9)
        mantissa[::7] = (1 << 9) - 1
        bits = draw(2) << 31 | draw(168) << 23 | mantissa << 14
        bits |= torch.arange(n, device=device) % (1 << 14)
        bits = torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32)
        normal = torch.randn(n, generator=gen, device=device, dtype=torch.float32)
        for x in (normal, bits.view(torch.float32)):
            x = x.view(_SM90_GEMV_TOKENS, -1)
            ref = router_gemv_cute(_round_tf32(x, rule), w)
            out = _sm90_replayed(lambda t: router_gemv_cute(t, w, tf32_round=rule), x)
            if not torch.equal(out.view(torch.int32), ref.view(torch.int32)):
                return "the kernel's rounding differs from _round_tf32"
        return ""
    except Exception as error:
        _drain_cuda_error(device)
        return f"{type(error).__name__}: {error}"


@torch.no_grad()
def _sm90_mma_self_check(device: torch.device, shape: tuple) -> None:
    def planes(w: torch.Tensor):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        return hi.t().contiguous(), lo.t().contiguous()

    def stock(x: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
        acc = torch.mm(x, hi, out_dtype=torch.float32)
        acc += torch.mm(x, lo, out_dtype=torch.float32)
        return acc

    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    wd = torch.randint(-512, 513, shape, generator=gen, device=device).float() / 256
    wn = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    exact_planes, exact_pack = planes(wd), router_mma_pack(wd)
    normal_planes, normal_pack = planes(wn), router_mma_pack(wn)
    for tokens in range(ROUTER_MMA_MIN_TOKENS, ROUTER_MMA_MAX_TOKENS + 1):
        xs = (tokens, shape[1])
        x = torch.randint(-1, 2, xs, generator=gen, device=device).to(torch.bfloat16)
        if not torch.equal(router_mma(x, exact_pack), stock(x, *exact_planes)):
            raise RuntimeError(f"unit differs on exact sums at {tokens} tokens")
        x = torch.randn(xs, generator=gen, device=device, dtype=torch.float32)
        x = x.to(torch.bfloat16)
        out = _sm90_replayed(lambda t: router_mma(t, normal_pack), x)
        ref = stock(x, *normal_planes)
        err = float((out - ref).norm() / ref.norm())
        if not err <= 1e-4:
            raise RuntimeError(f"unit differs by {err:.1e} at {tokens} tokens")


def _sm90_weights(device: torch.device, routers: list) -> tuple:
    shape = tuple(routers[0].weight.shape)
    for router in routers:
        w = router.weight
        if tuple(w.shape) != shape or w.dtype != torch.float32 or w.device != device:
            raise RuntimeError("router weights are not uniform FP32 on this device")
    return shape


@torch.no_grad()
def _sm90_gemv_build(device: torch.device, routers: list) -> tuple:
    experts, hidden = _sm90_weights(device, routers)
    rule = _sm90_gemv_self_check(device, experts, hidden)
    block = torch.empty(
        (len(routers), experts, hidden), dtype=torch.float32, device=device
    )
    for i, router in enumerate(routers):
        block[i] = _round_tf32(router.weight.data, rule)
    return rule, block, _sm90_gemv_fused_check(block[0], rule)


@torch.no_grad()
def _sm90_mma_build(device: torch.device, routers: list) -> tuple:
    shape = _sm90_weights(device, routers)
    _sm90_mma_self_check(device, shape)
    block = torch.empty(
        (len(routers), 2 * shape[0] * shape[1]), dtype=torch.bfloat16, device=device
    )
    for i, router in enumerate(routers):
        block[i] = router_mma_pack(router.weight.data)
    return True, block


def _drain_cuda_error(device: torch.device) -> None:
    for _ in range(3):
        try:
            torch.ones(1, device=device).add_(1)
            torch.cuda.synchronize(device)
            return
        except Exception:
            continue


def _sm90_tp_group() -> tuple:
    try:
        tp_group = get_parallel().tp_group
        size = int(tp_group.world_size)
        return size, (tp_group.cpu_group if size > 1 else None)
    except Exception:
        return 0, None


def _sm90_router_decide(device: torch.device) -> dict:
    """Decide the Hopper router paths once, for every rank of the TP group together.

    Where the GEMV rounds its input is each rank's own: both ways give the same bits.
    """
    routers = [r for r in (ref() for ref in _SM90_ROUTERS) if r is not None]
    rank = _tp_rank_for_log()
    builders = {"gemv": _sm90_gemv_build, "mma": _sm90_mma_build}
    built, why = {}, {}
    for path in sorted(_SM90_PATHS):
        try:
            built[path] = builders[path](device, routers)
        except Exception as error:
            why[path] = f"{type(error).__name__}: {error}"
            _drain_cuda_error(device)
    code = _TF32_RULES.index(built["gemv"][0]) + 1 if "gemv" in built else 0
    flags = [code, -code, int("mma" in built)]
    size, group = _sm90_tp_group()
    if size > 1 and group is not None:
        reduced = torch.tensor(flags, dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(
            reduced, op=torch.distributed.ReduceOp.MIN, group=group
        )
        flags = reduced.tolist()
    elif size != 1:
        flags = [0, 0, 0]
        why = dict.fromkeys(_SM90_PATHS, "no tensor-parallel group to agree over")
    keep = {"gemv": flags[0] > 0 and flags[0] == -flags[1], "mma": flags[2] > 0}
    decision = {
        "gemv": _TF32_RULES[flags[0] - 1] if keep["gemv"] else None,
        "mma": keep["mma"],
        "gemv_fused": keep["gemv"] and not built["gemv"][2],
    }
    names = {
        "gemv": (
            "GEMV path",
            str(_SM90_GEMV_TOKENS),
            f"stock TF32 products (operands rounded {decision['gemv']}"
            f"{', the input in the kernel' if decision['gemv_fused'] else ''}) "
            "added in FP32 by router_gemv_cute",
            "_sm90_wt",
        ),
        "mma": (
            "mma unit",
            f"{ROUTER_MMA_MIN_TOKENS}-{ROUTER_MMA_MAX_TOKENS}",
            "stock BF16 hi and lo products added in FP32 by rm::small_kernel",
            "_sm90_wp",
        ),
    }
    for path in sorted(_SM90_PATHS):
        name, tokens, arithmetic, attr = names[path]
        if keep[path]:
            block = built[path][1]
            for i, router in enumerate(routers):
                setattr(router, attr, block[i])
                router._sm90_key = (router.weight.data_ptr(), router.weight._version)
            logger.info(
                "Router logits %s on sm_90: rank=%d, tokens=%s, arithmetic=%s, "
                "passed on all %d ranks, %d layers, %d bytes",
                name,
                rank,
                tokens,
                arithmetic,
                size,
                len(routers),
                block.numel() * block.element_size(),
            )
            if path == "gemv" and not decision["gemv_fused"]:
                logger.warning(
                    "Router logits GEMV path on sm_90 rounds its input in a "
                    "separate pass: rank=%d, reason=%s",
                    rank,
                    built["gemv"][2],
                )
        else:
            logger.warning(
                "Router logits %s on sm_90 unavailable on every rank, stock kept: "
                "rank=%d, reason=%s",
                name,
                rank,
                why.get(path, "a peer rank failed its check or found another rounding"),
            )
    del built
    try:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    except Exception:
        pass
    return decision


def _sm90_router_decision(device: torch.device) -> dict:
    decision = _SM90["decision"]
    if decision is None:
        if torch.cuda.is_current_stream_capturing():
            if not _SM90["deferred_logged"]:
                _SM90["deferred_logged"] = True
                logger.warning(
                    "Router logits on sm_90 unavailable so far: rank=%d, the first "
                    "call of an eligible size is inside a graph capture; stock "
                    "until an eager call decides",
                    _tp_rank_for_log(),
                )
            return _SM90_STOCK
        decision = _SM90["decision"] = _sm90_router_decide(device)
    return decision


def _fused_norm_boundary(
    post_norm: nn.Module, residual_add: nn.Module, pre_norm: nn.Module
) -> FusedPostNormResidualPreNorm:
    return FusedPostNormResidualPreNorm(
        post_norm,
        residual_add,
        pre_norm,
        post_norm_is_input_scale=isinstance(
            post_norm, MuseSpark1xRMSNormWithInputScale
        ),
        use_residual_gate=isinstance(
            residual_add, MuseSpark1xNormPreservingResidualConnection
        ),
    )


class MuseSpark1xRouter(nn.Module):
    """Router stored in HF linear layout: ``[experts, hidden]``."""

    def __init__(self, hidden_size: int, num_experts: int, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=dtype), requires_grad=False
        )

        self.register_buffer(
            "e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32)
        )
        self._split2_hi = None
        self._split2_lo = None
        self._split2_key = None
        self._sm90_wt = None
        self._sm90_wp = None
        self._sm90_key = None
        _SM90_ROUTERS.append(weakref.ref(self))
        _sm90_log_mode()

    @torch.no_grad()
    def _sm90_sync(self) -> None:
        key = (self.weight.data_ptr(), self.weight._version)
        if self._sm90_key != key:
            w = self.weight.data
            if self._sm90_wt is not None:
                self._sm90_wt.copy_(_round_tf32(w, _SM90["decision"]["gemv"]))
            if self._sm90_wp is not None:
                self._sm90_wp.copy_(router_mma_pack(w))
            self._sm90_key = key

    def _sm90_gemv_logits(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Hopper 8-token logits from the CuTe GEMV; None keeps F.linear.

        The kernel rounds the input itself when the decision allows it and the input's layout fits;
        otherwise a separate pass rounds it first, with the same bits.
        """
        if (
            not _is_hopper()
            or "gemv" not in _SM90_PATHS
            or x.dim() != 2
            or x.shape[0] != _SM90_GEMV_TOKENS
            or x.dtype != torch.float32
            or getattr(get_forward(), "sp_active", False)
        ):
            return None
        decision = _sm90_router_decision(x.device)
        rule = decision["gemv"]
        if rule is None or self._sm90_wt is None:
            return None
        self._sm90_sync()
        if decision.get("gemv_fused") and router_gemv_cute_fits(x, self._sm90_wt):
            return router_gemv_cute(x, self._sm90_wt, tf32_round=rule)
        x = _round_tf32(x, rule)
        if not router_gemv_cute_fits(x, self._sm90_wt):
            raise RuntimeError("router input outside router_gemv_cute")
        return router_gemv_cute(x, self._sm90_wt)

    def _sm90_mma_logits(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if (
            not _is_hopper()
            or "mma" not in _SM90_PATHS
            or not router_mma_fits(x)
            or getattr(get_forward(), "sp_active", False)
        ):
            return None
        if not _sm90_router_decision(x.device)["mma"] or self._sm90_wp is None:
            return None
        self._sm90_sync()
        return router_mma(x.contiguous(), self._sm90_wp)

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hi = hi.t().contiguous()
        self._split2_lo = lo.t().contiguous()
        self._split2_key = key

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        """Rebuild in place what was derived from the weight, after its rows moved."""
        w = self.weight.data
        if self._split2_hi is not None:
            hi = w.to(torch.bfloat16)
            self._split2_hi.copy_(hi.t())
            self._split2_lo.copy_((w - hi.to(torch.float32)).to(torch.bfloat16).t())
            self._split2_key = (w.data_ptr(), w.shape, w._version)
        self._sm90_key = None
        self._sm90_sync()

    def forward_split2(self, hidden_states: torch.Tensor, side: int = 0) -> torch.Tensor:
        logits = self._sm90_mma_logits(hidden_states)
        if logits is not None:
            return logits
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        if side and x.shape[0] > 32:
            if "lo" not in _SM90:
                _SM90["lo"] = torch.cuda.Stream()
            router, aside = torch.cuda.current_stream(), _SM90["lo"]
            lo = x.new_empty((x.shape[0], self._split2_lo.shape[1]), dtype=torch.float32)
            aside.wait_stream(router)
            with torch.cuda.stream(aside):
                torch.mm(x, self._split2_lo, out_dtype=torch.float32, out=lo)
            acc = torch.mm(x, self._split2_hi, out_dtype=torch.float32)
            router.wait_stream(aside)
            acc += lo
            return acc
        acc = torch.mm(x, self._split2_hi, out_dtype=torch.float32)
        acc += torch.mm(x, self._split2_lo, out_dtype=torch.float32)
        return acc

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
        if router_gemv_cute_eligible(hidden_states, self.weight):
            return router_gemv_cute(hidden_states, self.weight)
        logits = self._sm90_gemv_logits(hidden_states)
        if logits is not None:
            return logits
        return F.linear(hidden_states, self.weight)


class MuseSpark1xAttention(nn.Module):
    def __init__(self, config: MuseSparkTextConfig, layer_idx: int, prefix: str):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.use_o_gate = True
        self.use_o_norm = True
        self.use_qk_norm = True
        self.use_rope = config.layer_rope_theta[layer_idx] > 0
        sliding_window = (
            config.sliding_window - 1
            if config.layer_types[layer_idx] == "sliding_attention"
            else None
        )

        parallel = get_parallel()
        tp_size = parallel.attn_tp_size
        if config.num_attention_heads % tp_size:
            raise ValueError("num_attention_heads must be divisible by attention TP")
        if config.num_key_value_heads >= tp_size:
            if config.num_key_value_heads % tp_size:
                raise ValueError(
                    "num_key_value_heads must be divisible by attention TP"
                )
        elif tp_size % config.num_key_value_heads:
            raise ValueError("attention TP must divide replicated KV heads")
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.scale_query_by = config.qk_scale_factor
        if self.use_qk_norm:
            # RoPE is a rotation, so this post-QK-norm scalar commutes into the
            # softmax scale instead of being multiplied onto q.
            self.scaling *= self.scale_query_by

        if self.use_o_gate:
            self.qkv_proj = QKVOGateParallelLinear(
                hidden_size=config.hidden_size,
                head_size=self.head_dim,
                total_num_heads=config.num_attention_heads,
                total_num_kv_heads=config.num_key_value_heads,
                bias=False,
                prefix=add_prefix("qkv_proj", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                hidden_size=config.hidden_size,
                head_size=self.head_dim,
                total_num_heads=config.num_attention_heads,
                total_num_kv_heads=config.num_key_value_heads,
                bias=False,
                quant_config=None,
                prefix=add_prefix("qkv_proj", prefix),
                parallel_group="attn_tp",
            )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            reduce_results=True,
            quant_config=None,
            prefix=add_prefix("o_proj", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=getattr(
                    config, "context_len", config.max_position_embeddings
                ),
                base=config.layer_rope_theta[layer_idx],
                is_neox_style=False,
                dtype=torch.float32,
            )
            if self.use_rope
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_idx,
            prefix=add_prefix("attn", prefix),
            use_irope=self.use_rope,
            sliding_window_size=sliding_window or -1,
        )
        self.norm_eps = config.rms_norm_eps
        # The output norm and the sigmoid gate are one fused kernel. The norm is
        # weightless here, so this module carries no parameters -- it exists to
        # hand the op its eps.
        self._o_norm_module = (
            MuseSpark1xRMSNorm(self.head_dim, eps=self.norm_eps, has_weight=False)
            if self.use_o_norm
            else None
        )
        self._fused_o_norm_gate = FusedRMSNormGate(
            self._o_norm_module, self.use_o_gate, self.head_dim
        )
        self._fused_qk_norm = (
            FusedQKNorm(
                head_dim=self.head_dim,
                num_q_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                eps=self.norm_eps,
            )
            if self.use_qk_norm
            else None
        )

    def _fused_kv_store(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], bool]:
        # Unified pools interleave layers in each token row. Reuse the prefill
        # path, whose attention-backend cache writer supports these strides.
        if get_memory().enable_unified_memory:
            return None, False
        if not (
            self.attn.k_scale is None
            and self.attn.v_scale is None
            and forward_batch.dcp_kv_mask is None
            # Prefill excluded: the fused store segfaults at breakable prefill replay.
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not is_cp_active(forward_batch)
        ):
            return None, False
        backend = get_attn_backend()
        if isinstance(backend, TRTLLMHAAttnBackend):
            pool = get_token_to_kv_pool()
            if not (
                backend.data_type in (torch.bfloat16, torch.float8_e4m3fn)
                and pool.dtype == backend.data_type
                and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)
            ):
                return None, False
            cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
            k_cache = pool.get_key_buffer(self.layer_idx)
            v_cache = pool.get_value_buffer(self.layer_idx)
            match_unfused = False
        else:
            if not _is_hopper() or not self._fused_qk_norm.can_match_unfused(
                num_tokens
            ):
                return None, False
            buffers = backend.get_fused_kv_write_buffers(
                self.attn, forward_batch, allow_fp8_e4m3=True
            )
            if buffers is None or buffers[0].dtype != torch.float8_e4m3fn:
                return None, False
            k_cache, v_cache, cache_loc = buffers
            match_unfused = True
        kv_store = (
            k_cache.view(k_cache.shape[0], -1),
            v_cache.view(v_cache.shape[0], -1),
            cache_loc,
        )
        return kv_store, match_unfused

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.qkv_proj(hidden_states)
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
        kv_store, match_unfused = (
            self._fused_kv_store(forward_batch, qkv.shape[0])
            if self._fused_qk_norm is not None
            and (self.rotary_emb is None or fuse_rope)
            else (None, False)
        )
        if fuse_rope:
            q, k = self._fused_qk_norm(
                qkv,
                positions,
                self.rotary_emb.cos_sin_cache,
                kv_store=kv_store,
                match_unfused=match_unfused,
            )
        elif self._fused_qk_norm is not None:
            q, k = self._fused_qk_norm(
                qkv, kv_store=kv_store, match_unfused=match_unfused
            )
        if self.rotary_emb is not None and not fuse_rope:
            q, k = self.rotary_emb(positions, q, k)
        output = self._muse_sliding_route(q, forward_batch, kv_store)
        if output is None:
            output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
        output = self._fused_o_norm_gate(output, o_gate)
        out = self._o_proj_out(output)
        if out is not None:
            return self.o_proj(output, output_tensor=out)[0]
        output, _ = self.o_proj(output)
        return output

    def _o_proj_out(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        group = get_parallel().attn_tp_group
        if x.ndim != 2 or group.world_size == 1 or not _writes_into_like_apply(self.o_proj):
            return None
        return _inplace_ar_buffer(
            group.ca_comm, x.shape[0], self.o_proj.weight.shape[0], x.dtype
        )

    _muse_sliding = {"on": False, "seen": False}

    def _muse_sliding_route(
        self,
        q: torch.Tensor,
        forward_batch: ForwardBatch,
        kv_store: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        """Serving P8: the attention output of a sliding layer's target-verify step from the
        muse_attention_decode cluster kernels, or None for the stock FA3 call.

        The kernel reads the 2,048-token window through the page table and writes [tokens, heads, 64] BF16 before
        the output norm and gate, as FA3 does, with FP16 probabilities in P x V (FA3's FP8 path rounds them to
        E4M3).
        """
        state = MuseSpark1xAttention._muse_sliding
        if not state["on"] or kv_store is None or self.attn.sliding_window_size != 2047:
            return None
        if not forward_batch.forward_mode.is_target_verify() or getattr(get_forward(), "sp_active", False):
            return None
        q_len = 8
        backend = get_attn_backend()
        if type(backend).__name__ != "FlashAttentionBackend" or getattr(backend, "fa_impl_ver", 0) != 3:
            return None
        if (
            getattr(backend, "kv_cache_dtype", None) != torch.float8_e4m3fn
            or getattr(backend, "use_mla", False)
            or getattr(backend, "kv_cache_is_mxfp8", False)
            or getattr(backend, "topk", 0) > 1
            or getattr(backend, "is_prefill_aware_swa", False)
            or getattr(backend, "page_size", None) != 1
            or getattr(backend, "fa_skip_kv_cache", False)
        ):
            return None
        if getattr(backend, "speculative_num_draft_tokens", 0) != 8:
            return None
        spec_info = getattr(forward_batch, "spec_info", None)
        if getattr(spec_info, "ragged_verify_layout", None) is not None:
            return None
        metadata = getattr(backend, "forward_metadata", None)
        if metadata is None or getattr(metadata, "pa_swa_page_table", None) is not None:
            return None
        page_table = (
            metadata.swa_page_table
            if getattr(backend, "use_sliding_window_kv_pool", False)
            else metadata.page_table
        )
        cache_seqlens = getattr(metadata, "cache_seqlens_int32", None)
        if page_table is None or cache_seqlens is None or metadata.max_seq_len_q != 8:
            return None
        if (q.dim() != 2 or not q.is_contiguous() or q.shape[1] != self.num_heads * self.head_dim
                or page_table.dim() != 2 or cache_seqlens.dim() != 1):
            return None
        batch = cache_seqlens.shape[0]
        tokens = q.shape[0]
        if tokens != batch * q_len or page_table.shape[0] != batch:
            return None
        k_cache, v_cache, loc = kv_store
        pool = get_token_to_kv_pool()
        k_buf = pool.get_key_buffer(self.layer_idx)
        v_buf = pool.get_value_buffer(self.layer_idx)
        if (
            k_buf.data_ptr() != k_cache.data_ptr()
            or v_buf.data_ptr() != v_cache.data_ptr()
            or k_buf.dim() != 3
            or v_buf.dim() != 3
            or k_buf.shape != v_buf.shape
        ):
            return None
        from sglang.srt.layers.muse_attn import sliding as muse_sliding

        q8 = q.view(tokens, self.num_heads, self.head_dim)
        if not muse_sliding.supported(
            q_len, self.num_heads, self.num_kv_heads, self.head_dim, page_table, cache_seqlens, loc, q8, k_buf, v_buf
        ):
            return None
        if not muse_sliding.ready(q.device):
            return None
        try:
            held = getattr(forward_batch, "muse_loc32", None)
            if held is None or held[0] is not loc:
                held = forward_batch.muse_loc32 = (loc, loc.to(torch.int32))
            output = muse_sliding.sliding_attention(
                q8, k_buf, v_buf, page_table, cache_seqlens, held[1], q_len, self.attn.sliding_window_size + 1,
                self.attn.scaling,
            )
        except Exception as exc:
            if torch.cuda.is_current_stream_capturing():
                raise
            state["on"] = False
            logger.warning("Muse sliding attention unavailable on rank %d for shapes not yet captured (graphs captured "
                           "before keep the kernel), FA3 from here on: %r", get_parallel().tp_rank, exc)
            return None
        if not state["seen"]:
            state["seen"] = True
            logger.info("Muse sliding attention in use on rank %d: first routed verify block at layer %d, "
                        "%d requests of %d tokens", get_parallel().tp_rank, self.layer_idx, batch, q_len)
        return output.view(tokens, self.num_heads * self.head_dim)


class MuseSpark1xMLP(nn.Module):
    def __init__(self, config: MuseSparkTextConfig, prefix: str):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=config.hidden_size,
            output_sizes=[config.intermediate_size] * 2,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=config.intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=add_prefix("down_proj", prefix),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        gate, up = gate_up.chunk(2, dim=-1)
        output, _ = self.down_proj(F.silu(gate) * up)
        return output


class MuseSpark1xMoE(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        nvfp4_checkpoint: bool,
        prefix: str,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        if config.num_shared_experts:
            raise ValueError("Muse Spark OSS supports routed experts only")
        parallel = get_parallel()
        int4_checkpoint = _uses_gptq_int4_experts(quant_config)
        if parallel.moe_tp_size != 1:
            if not int4_checkpoint:
                raise ValueError(
                    "The torch-native Muse MoE requires expert TP1; use EP equal "
                    "to TP. Expert TP is implemented for int4 checkpoints only."
                )
            if parallel.moe_ep_size != 1:
                raise ValueError(
                    "Muse int4 experts support either expert TP or EP, not both"
                )
        if config.num_local_experts % parallel.moe_ep_size:
            raise ValueError("num_experts must be divisible by expert parallel size")
        self.layer_idx = layer_idx
        self.tp_size = parallel.tp_size
        self.ep_size = parallel.moe_ep_size
        self.ep_rank = parallel.moe_ep_rank
        self.moe_tp_size = parallel.moe_tp_size
        # Reading the rank resolves the MoE-TP process group, which need not
        # exist when expert TP is off.
        self.moe_tp_rank = parallel.moe_tp_rank if self.moe_tp_size != 1 else 0
        self.num_experts = config.num_local_experts
        self.num_local_experts = self.num_experts // self.ep_size
        self.local_expert_start = self.ep_rank * self.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.routed_scaling_factor
        self.route_eps = 1e-15
        self.router_multiplier = config.output_multiplier
        self.router_in_fp32 = True
        self.hidden_size = config.hidden_size
        self.expert_hidden_size = config.moe_hidden_size
        self.intermediate_size = config.moe_intermediate_size
        router_dtype = (
            torch.float32 if self.router_in_fp32 else torch.get_default_dtype()
        )
        self.gate = MuseSpark1xRouter(
            self.hidden_size, self.num_experts, dtype=router_dtype
        )

        if self.expert_hidden_size != self.hidden_size:
            if _is_cpu:
                self.pre_expert_proj = ReplicatedLinear(
                    self.hidden_size,
                    self.expert_hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=add_prefix("pre_expert_proj", prefix),
                )
                self.post_expert_proj = ReplicatedLinear(
                    self.expert_hidden_size,
                    self.hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=add_prefix("post_expert_proj", prefix),
                )
            else:
                self.pre_expert_proj = nn.Linear(
                    self.hidden_size, self.expert_hidden_size, bias=False
                )
                self.post_expert_proj = nn.Linear(
                    self.expert_hidden_size, self.hidden_size, bias=False
                )
                for linear in (self.pre_expert_proj, self.post_expert_proj):
                    # The CuTe-DSL GEMM exports weights via DLPack, which rejects requires_grad.
                    linear.weight.requires_grad_(False)
        else:
            self.pre_expert_proj = None
            self.post_expert_proj = None
        if (
            self.pre_expert_proj is not None
            and self.tp_size in (4, 8)
            and torch.cuda.is_available()
            and large_projection_device()
        ):
            ca_comm = get_parallel().tp_group.ca_comm
            reserve_projection_workspace(
                ca_comm, max(self.expert_hidden_size, self.hidden_size)
            )
        self.pre_expert_norm = MuseSpark1xRMSNorm(
            self.expert_hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            residual_id=2 * layer_idx + 2,
        )
        norm_cls = MuseSpark1xRMSNormWithInputScale
        post_expert_norm = norm_cls(
            self.expert_hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 2,
        )
        self.nvfp4_checkpoint = nvfp4_checkpoint
        self.use_megamoe = getattr(parallel, "enable_megamoe_for_layernorm_sp", False)
        self.expert_replicas = None
        if expert_placement.replicas_listed(layer_idx):
            self.expert_replicas = expert_placement.load_replicas(
                layer_idx,
                self.num_experts,
                self.ep_size,
                unsupported=_replicas_unsupported(
                    nvfp4_checkpoint, int4_checkpoint, self.use_megamoe
                ),
            )
        replica_slots = (
            expert_placement.REPLICAS_PER_RANK if self.expert_replicas else 0
        )
        self.runtime_replicas = (
            not self.expert_replicas
            and _replicas_unsupported(nvfp4_checkpoint, int4_checkpoint, self.use_megamoe)
            is None
            and expert_rebalance.replicas_wanted()
        )
        if self.runtime_replicas:
            replica_slots = expert_placement.REPLICAS_PER_RANK
        if int4_checkpoint:
            from sglang.srt.layers.muse_spark.muse_spark_int4_moe import (
                MuseSpark1xInt4Experts,
            )

            self.experts = MuseSpark1xInt4Experts(
                num_experts=self.num_experts,
                expert_hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                layer_id=layer_idx,
                quant_config=quant_config,
                prefix=add_prefix("experts", prefix),
            )
        elif nvfp4_checkpoint:
            # Packed NVFP4: the FlashInfer TRT-LLM kernel runs the experts and we
            # finalize in torch so the post-expert norm lands before the top-k sum.
            self.experts = MuseSpark1xFp4Experts(
                num_experts=self.num_experts,
                num_local_experts=self.num_local_experts,
                local_expert_offset=self.local_expert_start,
                hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
                quant_config=quant_config,
                num_replica_slots=replica_slots,
            )
        else:
            self.experts = MuseSpark1xBf16Experts(
                num_experts=self.num_experts,
                num_local_experts=self.num_local_experts,
                local_expert_offset=self.local_expert_start,
                expert_hidden_size=self.expert_hidden_size,
                intermediate_size=self.intermediate_size,
                top_k=self.top_k,
            )
        self.experts.post_expert_norm = post_expert_norm
        self.experts.use_megamoe = self.use_megamoe
        self.placement_unsupported = _placement_unsupported(self.experts)
        self.expert_placement = expert_placement.load_placement(
            layer_idx,
            self.num_experts,
            self.ep_size,
            unsupported=self.placement_unsupported,
        )
        self.placement_phys_to_logical = None
        self.route_counter = None
        self.route_counter_row = 0
        self.replica_rows = None
        if self.runtime_replicas:
            self.replica_active = 0
        self.replicas_served = False
        self.replica_split = None
        self.decode_replicas = False
        self.replica_digest = ""
        self.replica_bytes_loaded = 0
        if self.expert_replicas:
            if self.expert_placement is None:
                raise expert_placement.PlacementError(
                    f"Muse expert replicas of layer {layer_idx} need its placement "
                    "row, which these experts refused"
                )
            if getattr(self.experts, "_use_wgmma", False):
                self.replicas_served = True
            else:
                expert_placement.replicas_unusable(
                    layer_idx, "the SM90 wgmma kernel is unavailable on this rank"
                )
        elif self.runtime_replicas:
            self.replicas_served = getattr(self.experts, "_use_wgmma", False)
        self.sp_dispatcher = None
        self.sp_gathers_experts = False
        self.finalize_ar_workspace = None
        self.unpool_gather_boundary: Optional[FusedPostNormResidualPreNorm] = None
        self.side_stream = None

    def set_sp_dispatcher(self, dispatcher) -> None:
        """Bind the model-scoped FlashInfer A2A workspace to this MoE layer."""
        self.sp_dispatcher = dispatcher

    def set_finalize_ar_workspace(self, workspace) -> None:
        """Bind the model-scoped decode finalize/all-reduce workspace."""
        self.finalize_ar_workspace = workspace

    def set_unpool_gather_boundary(
        self, boundary: FusedPostNormResidualPreNorm
    ) -> None:
        """Bind the FFN boundary that can absorb the unpooler all-gather."""
        self.unpool_gather_boundary = boundary

    def _side_stream(self) -> torch.cuda.Stream:
        if self.side_stream is None:
            self.side_stream = torch.cuda.Stream()
        return self.side_stream

    _replicas_logged = False
    _replica_split_warm = False
    _decode_replicas_logged = False

    def bind_replica_split(self, digest: str) -> None:
        """The device side of this layer's replicas: the split and the replica map."""
        from sglang.kernels.ops.moe.muse_spark_replica_split import ReplicaSplit

        device = self.gate.weight.device
        if self.expert_replicas:
            edges = expert_placement.replica_edges(
                self.expert_placement, self.expert_replicas, self.num_experts, self.ep_size
            )
            replica_map = expert_placement.prefill_expert_map(
                self.expert_replicas, self.ep_rank, self.num_experts, self.ep_size
            )
        else:
            edges, replica_map = expert_rebalance.idle_replicas(
                self.num_experts, self.ep_size, self.ep_rank, expert_placement.REPLICAS_PER_RANK
            )
        self.replica_split = ReplicaSplit(
            primary_phys=edges["primary_phys"],
            primary_rank=edges["primary_rank"],
            replica_rank=edges["replica_rank"],
            replica_phys=edges["replica_phys"],
            num_ranks=self.ep_size,
            slots_per_rank=self.num_local_experts,
            device=device,
        )
        self.experts.set_replica_map(
            torch.tensor(replica_map, dtype=torch.int32, device=device)
        )
        from sglang.kernels.ops.moe.muse_spark_replica_decode import replica_slot_map

        self.decode_replicas = envs.SGLANG_MUSE_EXPERT_DECODE_REPLICAS.get() and list(
            replica_map
        ) == replica_slot_map(
            self.num_experts, self.ep_size, expert_placement.REPLICAS_PER_RANK, self.ep_rank
        )
        self.replica_digest = digest
        if not MuseSpark1xMoE._replica_split_warm:
            MuseSpark1xMoE._replica_split_warm = True
            self.replica_split(
                torch.zeros((1, self.top_k), dtype=torch.int32, device=device)
            )
        if not self.sp_gathers_experts:
            logger.warning(
                "Muse expert replicas of layer %d stay idle: only the "
                "sequence-parallel prefill that gathers for its experts uses them",
                self.layer_idx,
            )

    def _log_replicas_in_use(self, num_tokens: int) -> None:
        if MuseSpark1xMoE._replicas_logged or not getattr(self, "replica_active", 1):
            return
        MuseSpark1xMoE._replicas_logged = True
        logger.info(
            "Muse expert replicas in use: rank %d, layer %d, %d gathered tokens, "
            "replica digest %s",
            self.ep_rank,
            self.layer_idx,
            num_tokens,
            self.replica_digest[:16],
        )

    def _decode_replica_split(self, hidden_states: torch.Tensor):
        split = self.replica_split
        if split is None or not self.decode_replicas:
            return None
        if not self.experts.replicas_serve_decode(hidden_states):
            return None
        if not MuseSpark1xMoE._decode_replicas_logged:
            MuseSpark1xMoE._decode_replicas_logged = True
            logger.info(
                "Muse expert replicas take decode and verify routes: rank %d, layer %d, "
                "%d tokens, replica digest %s",
                *(self.ep_rank, self.layer_idx, hidden_states.shape[0]),
                self.replica_digest[:16],
            )
        return split

    def _routing_op(self) -> FusedMuseSparkRouting:
        """The fused router: sigmoid, biased top-k, gather, renormalise, scale.

        Built lazily and rebound if ``expert_bias`` is replaced, because
        ``Module._apply`` (``.to()``, ``.cuda()``) swaps the buffer for a new
        tensor and the op holds a direct reference to it.
        """
        op = getattr(self, "_fused_routing_op", None)
        if op is None or op.expert_bias is not self.gate.e_score_correction_bias:
            op = FusedMuseSparkRouting(
                expert_bias=self.gate.e_score_correction_bias,
                route_scale=self.route_scale,
                router_output_multiplier=self.router_multiplier,
                router_score_division_eps=self.route_eps,
            )
            self._fused_routing_op = op
        return op

    def _route(
        self,
        router_logits: torch.Tensor,
        route_prep: int,
        capturing: bool,
        decode_split=None,
    ):
        op = self._routing_op()
        fp4 = MuseSpark1xFp4Experts
        route = functools.partial(
            op, None, router_logits, self.top_k, True, want_packed=True
        )
        if decode_split is not None:
            op.set_local_expert_mapping(None)
            routed = route()
            routes = self.experts.marlin_replica_routes(
                routed[1], decode_split, self.ep_rank
            )
            return routed, routes, route_prep
        if route_prep & ROUTE_PREP_LOCAL_IDS & ~fp4.route_prep_checked:
            if not capturing:
                self._check_local_ids(op, route)
            if not fp4.route_prep_checked & ROUTE_PREP_LOCAL_IDS:
                route_prep &= ~ROUTE_PREP_LOCAL_IDS
        local_ids = route_prep & ROUTE_PREP_LOCAL_IDS
        op.set_local_expert_mapping(self.experts._expert_map if local_ids else None)
        routed = route()
        routes = None
        if route_prep & ROUTE_PREP_SIDE_ALIGN:
            try:
                routes = self.experts.marlin_routes(routed[1], local_ids)
            except Exception as error:
                if capturing or fp4.route_prep_checked & ROUTE_PREP_SIDE_ALIGN:
                    raise
                self._route_prep_unavailable(ROUTE_PREP_SIDE_ALIGN, error)
                route_prep &= ~ROUTE_PREP_SIDE_ALIGN
            else:
                if not capturing:
                    fp4.route_prep_checked |= ROUTE_PREP_SIDE_ALIGN
        return routed, routes, route_prep

    def _check_local_ids(self, op, route) -> None:
        """Eager first use of the router's expert map, once per process.

        Its ids and scores must equal, bit for bit and for the experts of other ranks too, the stock
        route followed by the stock mapping.
        """
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            _map_topk_ids_to_local_experts,
        )

        expert_map = self.experts._expert_map
        try:
            op.set_local_expert_mapping(expert_map)
            scores, ids, _ = route()
            op.set_local_expert_mapping(None)
            stock_scores, stock_ids, _ = route()
            stock_ids = _map_topk_ids_to_local_experts(
                stock_ids.to(torch.int32), expert_map
            )
            same = torch.equal(ids, stock_ids) and torch.equal(
                scores.view(torch.int32), stock_scores.view(torch.int32)
            )
            error = None if same else "ids or scores differ from the stock mapping"
        except Exception as raised:
            error = raised
        if error is None:
            MuseSpark1xFp4Experts.route_prep_checked |= ROUTE_PREP_LOCAL_IDS
        else:
            self._route_prep_unavailable(ROUTE_PREP_LOCAL_IDS, error)

    def _route_prep_unavailable(self, parts: int, error) -> None:
        MuseSpark1xFp4Experts.route_prep_off |= parts
        logger.warning(
            "Fused route prep unavailable on rank %d, parts %d stay stock: %s",
            *(self.ep_rank, parts, error),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        if (
            forward_batch is not None
            and is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
        ):
            return self._forward_dp_attention(hidden_states, forward_batch)
        return self._forward_tp(hidden_states, router_input, forward_batch)

    def _forward_tp(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        ar_workspace = self.finalize_ar_workspace
        # All TP ranks must select the same reduction owner.
        if ar_workspace is not None and not (
            forward_batch is not None
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and self.moe_tp_size == 1
            and not get_forward().sp_active
            and hidden_states.dtype == torch.bfloat16
            and 0 < hidden_states.shape[0] <= ar_workspace.max_tokens
            and ar_workspace.can_fuse(get_parallel().tp_group, hidden_states.shape[0])
        ):
            if (
                forward_batch is not None
                and (
                    forward_batch.forward_mode.is_decode()
                    or forward_batch.forward_mode.is_target_verify()
                )
                and not ar_workspace.fallback_logged
            ):
                logger.warning(
                    "Finalize AR fusion unavailable for this decode/verify batch "
                    "(SP=%s, dtype=%s, tokens=%s, capacity=%s); "
                    "requires non-SP BF16 decode/verify within capacity and custom "
                    "AR with a compatible push workspace. Using separate finalize and AR.",
                    get_forward().sp_active,
                    hidden_states.dtype,
                    hidden_states.shape[0],
                    ar_workspace.max_tokens,
                )
                ar_workspace.fallback_logged = True
            ar_workspace = None
        decode = forward_batch is not None and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        out = None
        if (
            decode
            and ar_workspace is None
            and self.tp_size > 1
            and self.moe_tp_size == 1
            and isinstance(self.experts, MuseSpark1xFp4Experts)
        ):
            out = _inplace_ar_buffer(
                get_parallel().tp_group.ca_comm,
                hidden_states.shape[0],
                self.expert_hidden_size,
                hidden_states.dtype,
            )
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            decode=decode,
            out=out,
        )
        return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None)

    def _reduce_and_unpool(
        self, output: torch.Tensor, *, already_reduced: bool = False
    ) -> torch.Tensor:
        # Expert TP already reduced across ranks, before its post-expert norm.
        if (
            self.tp_size > 1
            and self.moe_tp_size == 1
            and not getattr(get_forward(), "sp_active", False)
            and not already_reduced
        ):
            output = tensor_model_parallel_all_reduce(output)
        if self.post_expert_proj is not None:
            if _is_cpu:
                output, _ = self.post_expert_proj(output)
                return output
            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None
            if not getattr(get_forward(), "sp_active", False) and gemm_ag_supported(
                comm, output, self.post_expert_proj.weight
            ):
                # Returns this rank's [M, H / world] slice; the FFN boundary gathers it.
                if self._defers_unpool_gather(comm, output.shape[0]):
                    return gemm_local(comm, output, self.post_expert_proj.weight)
                return gemm_ag(comm, output, self.post_expert_proj.weight)
            output = bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
        return output

    def _defers_unpool_gather(self, comm, num_tokens: int) -> bool:
        boundary = self.unpool_gather_boundary
        return (
            boundary is not None
            and boundary.jit_selected()
            and all_gather_norm_residual_supported(
                comm=comm, num_tokens=num_tokens, hidden_size=self.hidden_size
            )
        )

    def _forward_dp_attention(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        # Every rank runs the experts on the same DP-replicated global batch,
        # so the full-TP all-reduce below stays correct.
        tp_group = get_parallel().tp_group
        global_hidden = get_global_dp_buffer(tp_group)
        dp_gather_replicate(global_hidden, hidden_states, forward_batch)
        output = self._forward_experts(global_hidden)
        if self.tp_size > 1 and (not _is_cpu or self.moe_tp_size == 1):
            output = tensor_model_parallel_all_reduce(output)
        if self.post_expert_proj is not None:
            if _is_cpu:
                output, _ = self.post_expert_proj(output)
            else:
                output = self.post_expert_proj(output)
        local_output = get_local_dp_buffer(tp_group)
        dp_scatter(local_output, output, forward_batch)
        return local_output

    def _forward_experts(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        *,
        ar_workspace=None,
        decode: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:
            return hidden_states.new_zeros((0, self.expert_hidden_size))
        use_split2 = (
            self.router_in_fp32
            and _use_split_bf16_router(_router_num_tokens(hidden_states))
            and self.gate.weight.dtype == torch.float32
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
        )
        if not use_split2 and router_input is None:
            router_input = (
                hidden_states.float() if self.router_in_fp32 else hidden_states
            )
        sp_active = getattr(get_forward(), "sp_active", False)
        prepare_early = (
            self.nvfp4_checkpoint
            # Measured to help up to 128 tokens (decode c<=128); untested above.
            and hidden_states.shape[0] <= 128
            and not sp_active
            and not getattr(self.experts, "use_marlin", False)
        )
        route_prep = 0
        decode_split = None
        if decode and not sp_active and isinstance(self.experts, MuseSpark1xFp4Experts):
            if get_global_experts_capturer() is None:
                route_prep = self.experts.route_prep_parts(
                    hidden_states, self.top_k, _route_prep_mask()
                )
                decode_split = self._decode_replica_split(hidden_states)
        capturing = bool(route_prep) and torch.cuda.is_current_stream_capturing()
        pre_expert_norm = self.pre_expert_norm
        prepared_input = None
        use_side_stream = not _is_cpu and torch.cuda.is_available()
        main_stream = torch.cuda.current_stream() if use_side_stream else None
        side_stream = self._side_stream() if use_side_stream else None
        if use_side_stream:
            side_stream.wait_stream(main_stream)
        # nn.Linear bypasses the bf16 GEMM dispatcher.
        if self.pre_expert_proj is None:
            expert_input = hidden_states
        elif _is_cpu:
            expert_input, _ = self.pre_expert_proj(hidden_states)
        else:
            comm = get_parallel().tp_group.ca_comm if self.tp_size > 1 else None
            if (
                self.tp_size in (4, 8)
                and not sp_active
                and large_projection_device(hidden_states.device)
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
            else:
                expert_input = bf16_gemm_dispatch(
                    hidden_states, self.pre_expert_proj.weight, None
                )
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, self.pre_expert_norm
            )
        with (
            torch.cuda.stream(side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            router_logits = (
                self.gate.forward_split2(hidden_states, route_prep)
                if use_split2
                else self.gate(router_input)
            )
            (topk_scores, topk_ids, packed_topk_ids), marlin_routes, route_prep = (
                self._route(router_logits, route_prep, capturing, decode_split)
            )
        if route_prep & ROUTE_PREP_EARLY_NORM and pre_expert_norm is not None:
            expert_input = pre_expert_norm(expert_input)
            pre_expert_norm = None
        if marlin_routes is not None:
            with torch.cuda.stream(side_stream):
                marlin_routes += (self.experts.marlin_workspace(hidden_states.device, route_prep),)
        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():
            cross_stream_tensors = (
                (router_logits, topk_scores, topk_ids)
                if getattr(get_forward(), "sp_active", False)
                else (topk_scores, topk_ids, packed_topk_ids)
            )
            if marlin_routes is not None:
                cross_stream_tensors += marlin_routes[1:]
            for tensor in cross_stream_tensors:
                if tensor is not None:
                    tensor.record_stream(main_stream)

        if (capturer := get_global_experts_capturer()) is not None:
            # Capture on main after the router join, in full unpadded token order.
            # SP experts below still consume the local ids.
            capture_topk_ids = topk_ids
            if sp_active:
                capture_topk_ids = layernorm_sp.sp_exit_gather(
                    topk_ids, num_tokens=layernorm_sp.sp_num_tokens()
                )
            if self.placement_phys_to_logical is not None:
                capture_topk_ids = _placement_logical_ids(
                    self.placement_phys_to_logical, capture_topk_ids
                )
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if self.route_counter is not None and self.route_counter.counting:
            self.route_counter.count(self.route_counter_row, topk_ids)
        if getattr(get_forward(), "sp_active", False):
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        if self.nvfp4_checkpoint:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                route_prep=route_prep,
                marlin_routes=marlin_routes,
                out=out,
            )
            if route_prep and route_prep != MuseSpark1xFp4Experts.route_prep_logged:
                MuseSpark1xFp4Experts.route_prep_logged = route_prep
                logger.info(
                    "Fused route prep on sm_90: rank=%d, tokens=%d, parts=%d",
                    *(self.ep_rank, hidden_states.shape[0], route_prep),
                )
        else:
            if self.pre_expert_norm is not None:
                expert_input = self.pre_expert_norm(expert_input)
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
            )
        return output

    def _forward_sp_experts(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Return combined source-token shards, before the nonlinear FFN tail."""
        if self.pre_expert_norm is not None:
            expert_input = self.pre_expert_norm(expert_input)
        if self.use_megamoe:
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import forward_megamoe

            return forward_megamoe(
                self.experts,
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
            )
        if self.sp_gathers_experts:
            return self._forward_sp_gathered(expert_input, topk_scores, topk_ids)
        if self.sp_dispatcher is None:
            raise RuntimeError(
                "Muse Spark SP prefill requires an initialized FlashInfer A2A dispatcher."
            )
        dispatch_output = self.sp_dispatcher.dispatch(
            expert_input, StandardTopKOutput(topk_scores, topk_ids, router_logits)
        )
        combine_input = self.experts.forward_dispatched(
            dispatch_output, self.experts.post_expert_norm
        )
        return self.sp_dispatcher.combine(combine_input)

    def _forward_sp_gathered(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = layernorm_sp.sp_num_tokens()
        top_k = topk_ids.shape[1]
        routes = torch.cat(
            (topk_ids.to(torch.int32), topk_scores.float().view(torch.int32)), dim=1
        )
        routes = layernorm_sp.sp_exit_gather(routes, num_tokens=num_tokens)
        hidden_states = layernorm_sp.sp_exit_gather(expert_input, num_tokens=num_tokens)
        scores = routes[:, top_k:].contiguous().view(torch.float32)
        ids = routes[:, :top_k].contiguous()
        split = self.replica_split
        if split is not None and self.experts.replicas_serve(hidden_states, ids):
            output = self.experts(
                hidden_states,
                scores,
                split(ids),
                self.experts.post_expert_norm,
                replica_ids=True,
            )
            self._log_replicas_in_use(num_tokens)
        else:
            output = self.experts(
                hidden_states, scores, ids, self.experts.post_expert_norm
            )
        return layernorm_sp.sp_reduce_scatter(output)


class MuseSpark1xDecoderLayer(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        layer_idx: int,
        nvfp4_checkpoint: bool,
        prefix: str,
        quant_config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.operator_dtype = config.dtype
        self.self_attn = MuseSpark1xAttention(
            config, layer_idx, add_prefix("self_attn", prefix)
        )
        self.post_attn_norm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=False,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 1,
        )
        self.pre_feedforward_layernorm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            residual_id=2 * layer_idx + 2,
        )
        ffn_norm_cls = MuseSpark1xRMSNormWithInputScale
        self.post_feedforward_layernorm = ffn_norm_cls(
            config.hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=2 * layer_idx + 2,
        )
        self.is_moe_layer = self._is_moe_layer(config, layer_idx)
        self._router_dtype = torch.float32 if self.is_moe_layer else None
        self.mlp = (
            MuseSpark1xMoE(
                config,
                layer_idx,
                nvfp4_checkpoint,
                add_prefix("mlp", prefix),
                quant_config,
            )
            if self.is_moe_layer
            else MuseSpark1xMLP(config, add_prefix("mlp", prefix))
        )
        residual_cls = MuseSpark1xNormPreservingResidualConnection
        self.post_attention_residual_gate = residual_cls(
            config.hidden_size, temperature=config.residual_gate_temperature
        )
        self.post_feedforward_residual_gate = residual_cls(
            config.hidden_size, temperature=config.residual_gate_temperature
        )
        # Each boundary -- post-norm, residual add, next pre-norm -- is one fused
        # kernel. The FFN boundary's pre-norm belongs to the next layer, so the
        # model binds it in bind_next_pre_attn_norm once every layer exists.
        self._fused_attn_boundary = _fused_norm_boundary(
            self.post_attn_norm,
            self.post_attention_residual_gate,
            self.pre_feedforward_layernorm,
        )
        self._fused_ffn_boundary = None

    @staticmethod
    def _is_moe_layer(config: MuseSparkTextConfig, layer_idx: int) -> bool:
        return config.mlp_layer_types[layer_idx] == "sparse"

    def bind_next_pre_attn_norm(self, next_pre_attn_norm: MuseSpark1xRMSNorm) -> None:
        self._fused_ffn_boundary = _fused_norm_boundary(
            self.post_feedforward_layernorm,
            self.post_feedforward_residual_gate,
            next_pre_attn_norm,
        )
        if (
            self.is_moe_layer
            and self.operator_dtype == torch.bfloat16
            and envs.SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION.get()
        ):
            self.mlp.set_unpool_gather_boundary(self._fused_ffn_boundary)

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        attn_output = self.self_attn(positions, attn_input, forward_batch)
        router_dtype = self._router_dtype
        if router_dtype is not None and _use_split_bf16_router(
            _router_num_tokens(attn_output)
        ):
            router_dtype = None
        ffn_input, stream, router_input = self._fused_attn_boundary(
            stream,
            attn_output,
            branch_dtype=self.operator_dtype,
            router_dtype=router_dtype,
        )
        if self.is_moe_layer:
            ffn_output = self.mlp(ffn_input, router_input, forward_batch)
        else:
            ffn_output = self.mlp(ffn_input)
        # A TP-sliced branch means the unpooler gather was deferred to the FFN boundary.
        if ffn_output.shape[-1] != stream.shape[-1]:
            next_attn_input, stream = all_gather_norm_residual(
                get_parallel().tp_group.ca_comm,
                ffn_output,
                stream,
                **self._fused_ffn_boundary.jit_kernel_kwargs(),
            )
            return stream, next_attn_input
        if self._fused_ffn_boundary is None:
            return self.post_feedforward_residual_gate(
                stream, self.post_feedforward_layernorm(ffn_output)
            ), None
        next_attn_input, stream, _ = self._fused_ffn_boundary(
            stream, ffn_output, branch_dtype=self.operator_dtype
        )
        return stream, next_attn_input

    def self_attn_input_norm(self, stream: torch.Tensor) -> torch.Tensor:
        return self.input_layernorm(stream).to(self.operator_dtype)


# Register the input norm at the decoder layer, as in the HF checkpoint.
def _install_pre_attn_norm(
    config: MuseSparkTextConfig, layer: MuseSpark1xDecoderLayer
) -> None:
    layer.input_layernorm = MuseSpark1xRMSNorm(
        config.hidden_size,
        eps=config.rms_norm_eps,
        has_weight=True,
        zero_centered_gamma=True,
        residual_id=2 * layer.layer_idx + 1,
    )


class MuseSpark1xModel(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.operator_dtype = config.dtype
        self.residual_dtype = torch.float32
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
            **get_embedding_tp_kwargs(),
        )
        self.embed_norm = MuseSpark1xRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )
        self.layers = nn.ModuleList()
        # Safe to share: each MoE joins its side work before returning.
        # torch.cuda.Stream() raises outright in a CPU-only build, so the CPU
        # path never builds one; _forward_experts skips the overlap there.
        side_stream = None if _is_cpu else torch.cuda.Stream()
        for layer_idx in range(config.num_hidden_layers):
            layer_prefix = add_prefix(f"layers.{layer_idx}", prefix)
            layer = MuseSpark1xDecoderLayer(
                config,
                layer_idx,
                _uses_nvfp4_experts(quant_config, layer_prefix),
                layer_prefix,
                quant_config,
            )
            if layer.is_moe_layer:
                layer.mlp.side_stream = side_stream
            _install_pre_attn_norm(config, layer)
            self.layers.append(layer)
        for layer, next_layer in zip(self.layers[:-1], self.layers[1:]):
            layer.bind_next_pre_attn_norm(next_layer.input_layernorm)
        self._sp_moe_dispatcher = None
        if is_cuda() and get_parallel().tp_size > 1:
            reserve = getattr(
                get_parallel().tp_group.ca_comm, "reserve_inplace_buffers", None
            )
            if reserve is not None:
                width = max(
                    [config.hidden_size]
                    + [
                        layer.mlp.expert_hidden_size
                        for layer in self.layers
                        if layer.is_moe_layer
                    ]
                )
                reserve(MAX_TOKENS * width * self.operator_dtype.itemsize, count=2)
        self._finalize_ar_workspace = None
        if is_cuda() and envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR.get():
            from sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce_cutedsl import (
                HAS_CUTEDSL,
            )
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
                CustomAllReduceV2,
            )
            from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
                FinalizePushWorkspace,
            )

            tp_group = get_parallel().tp_group
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            sm_major = torch.cuda.get_device_capability()[0]
            if sm_major == 9:
                moe_layers = [
                    moe_layer
                    for moe_layer in moe_layers
                    if getattr(moe_layer.experts, "use_marlin", False)
                ]
            if (
                get_parallel().tp_size not in (4, 8)
                or get_parallel().moe_ep_size != get_parallel().tp_size
                or is_dp_attention_enabled()
                or sm_major not in (9, 10)
                or (sm_major == 9 and (get_parallel().tp_size != 8 or not moe_layers))
            ):
                logger.warning(
                    "Finalize AR fusion unavailable: requires Blackwell TP4/EP4 or TP8/EP8, "
                    "or Hopper TP8/EP8 with the Marlin NVFP4 runner, without DP attention. "
                    "Using separate finalize and AR."
                )
            else:
                comm = tp_group.ca_comm
                if not moe_layers:
                    logger.warning("Finalize AR fusion unavailable: no MoE layers")
                elif sm_major == 9 and not HAS_CUTEDSL:
                    logger.warning(
                        "Finalize AR fusion unavailable: the Marlin runner needs the "
                        "CuTeDSL finalize kernel. Using separate finalize and AR."
                    )
                elif not isinstance(comm, CustomAllReduceV2) or comm.disabled:
                    logger.warning(
                        "Finalize AR fusion unavailable: custom AR v2 is required. "
                        "Using separate finalize and AR."
                    )
                elif (
                    moe_layers[0].expert_hidden_size <= 0
                    or moe_layers[0].expert_hidden_size % 256
                    or comm.max_push_size < moe_layers[0].expert_hidden_size * 2
                    or not 0
                    < comm._push_counter.numel()
                    <= torch.cuda.get_device_properties(
                        comm.device
                    ).multi_processor_count
                ):
                    logger.warning(
                        "Finalize AR fusion unavailable: unsupported hidden size "
                        "or push workspace capacity. Using separate finalize and AR."
                    )
                else:
                    self._finalize_ar_workspace = FinalizePushWorkspace(
                        comm,
                        tp_group.device_group,
                        hidden_dim=moe_layers[0].expert_hidden_size,
                        multicast=comm.world_size > 4 and comm.has_multicast,
                    )
                for moe_layer in moe_layers:
                    moe_layer.set_finalize_ar_workspace(self._finalize_ar_workspace)
        if layernorm_sp.layernorm_sp_enabled():
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            use_marlin = any(
                getattr(moe_layer.experts, "use_marlin", False)
                for moe_layer in moe_layers
            )
            for moe_layer in moe_layers:
                moe_layer.sp_gathers_experts = use_marlin
            # With plain collectives the gathers before the column-parallel linears and
            # the reduce-scatters after the row-parallel ones may go over the copy
            # engines, overlapped with their GEMM, where that is bitwise equal
            # (communication/sp_overlap_gather.py).
            overlap = (
                use_marlin and envs.SGLANG_ENABLE_MUSE_SPARK_SP_OVERLAP_GATHER.get()
            )
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_collectives = "plain" if use_marlin else "cutlass"
                    if overlap:
                        linear._sp_collectives = "overlap"
            if (
                moe_layers
                and not use_marlin
                and not getattr(
                    get_parallel(), "enable_megamoe_for_layernorm_sp", False
                )
            ):
                from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
                    FlashinferDispatcher,
                )

                first_moe = moe_layers[0]
                self._sp_moe_dispatcher = FlashinferDispatcher(
                    group=get_parallel().tp_group.device_group,
                    router_topk=first_moe.top_k,
                    num_experts=first_moe.num_experts,
                    num_local_experts=first_moe.num_local_experts,
                    hidden_size=first_moe.expert_hidden_size,
                    moe_runner_config=first_moe.experts.moe_runner_config,
                    enable_sp_prefill_a2a=True,
                )
                for moe_layer in moe_layers:
                    moe_layer.set_sp_dispatcher(self._sp_moe_dispatcher)
        self.norm = MuseSpark1xRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=True,
            zero_centered_gamma=True,
            output_norm_gain_center_type="zero",
            residual_id=-1,
        )
        # Layer indices whose output residual stream feeds the DFLASH draft context.
        self.layers_to_capture: List[int] = []
        self.expert_rebalancer = None
        self.expert_rebalance_checked = False

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if input_embeds is None and self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
        get_forward().set("sp_active", sp_active)
        forward_batch.muse_loc32 = None
        if self.expert_rebalancer is not None:
            self.expert_rebalancer.begin_body(
                forward_batch.forward_mode, hidden_states.shape[0], sp_active
            )
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        aux_hidden_states = []
        for layer_idx, layer in enumerate(self.layers):
            stream, attn_input = layer(positions, stream, attn_input, forward_batch)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream.to(self.operator_dtype))
        norm_input = stream.to(self.operator_dtype)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        if sp_active:
            get_forward().set("sp_active", False)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class MuseSparkModel(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.language_model = MuseSpark1xModel(
            config, quant_config, add_prefix("language_model", prefix)
        )

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.language_model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )

    @property
    def layers(self):
        return self.language_model.layers


class MuseSparkTextForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: MuseSparkTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        if getattr(config, "inference_moe_w13_interleaved", False):
            raise ValueError("Interleaved expert checkpoints are not supported")
        quant_name = _quantization_name(quant_config)
        int4_checkpoint = _uses_gptq_int4_experts(quant_config)
        if quant_name not in (None, "modelopt_fp4") and not int4_checkpoint:
            raise ValueError(
                "Only BF16, serialized ModelOpt NVFP4 and AutoGPTQ int4 are "
                f"supported, got {quant_name}"
            )
        self.config = config
        self.quant_config = quant_config
        self.nvfp4_checkpoint = quant_name == "modelopt_fp4"
        self.int4_checkpoint = int4_checkpoint
        self.model = MuseSparkModel(config, quant_config, add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        if config.tie_word_embeddings:
            self.lm_head.tie_weights(self.model.language_model.embed_tokens)
        self.logits_processor = MuseSpark1xLogitsProcessor(
            config, logit_scale=config.output_multiplier
        )
        self.capture_aux_hidden_states = False

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        rebalancer = getattr(self.model.language_model, "expert_rebalancer", None)
        if rebalancer is not None:
            rows = input_ids if input_ids is not None else input_embeds
            rebalancer.begin_forward(forward_batch.forward_mode, rows.shape[0])
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )
        if rebalancer is not None:
            rebalancer.end_forward()
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        if aux_hidden_states is not None and layernorm_sp.runs_sp(
            forward_batch.forward_mode
        ):
            # DFLASH consumes every prompt token in replicated token order.
            # Gather the taps before logits pruning applies full-token indices;
            # FULL capture also needs the entry-scatter padding removed.
            num_tokens = (
                input_ids.shape[0] if input_ids is not None else input_embeds.shape[0]
            )
            # Pack while sequence-sharded so the logits processor does not
            # duplicate the full replicated draft context with torch.cat.
            # Release the tap list before allocating the gathered output.
            aux_hidden_states = pack_aux_hidden_states(aux_hidden_states)
            aux_hidden_states = layernorm_sp.sp_exit_gather(
                aux_hidden_states, num_tokens=num_tokens
            )
        # Omni prefill calls the language model with materialized embeddings and
        # ``input_ids=None``. The generic logits processor cannot infer the full
        # token count in that form, so close the SP region here using the
        # replicated embedding length before it indexes last-token positions.
        if (
            input_ids is None
            and input_embeds is not None
            and layernorm_sp.runs_sp(forward_batch.forward_mode)
        ):
            hidden_states = layernorm_sp.sp_exit_gather(
                hidden_states, num_tokens=input_embeds.shape[0]
            )
            get_forward().set("sp_active", False)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]) -> None:
        """Capture the residual stream after each listed decoder layer.

        DFLASH drafts consume the target hidden state produced by layer
        ``layer_ids[k]`` (HF ``hidden_states[layer_ids[k] + 1]``).
        """
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.language_model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Spark target."
            )
        self.capture_aux_hidden_states = True
        self.model.language_model.layers_to_capture = list(layer_ids)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_layers(self):
        return self.model.language_model.layers

    def get_attention_sliding_window_size(self) -> Optional[int]:
        if "sliding_attention" in self.config.layer_types:
            return self.config.sliding_window - 1
        return None

    def _copy_expert_stack(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        name: str,
        placed: Optional[dict] = None,
    ) -> None:
        moe = placed.get(name.rpartition(".experts.")[0]) if placed else None
        extra = param.shape[0] - loaded_weight.shape[0] // get_parallel().moe_ep_size
        if moe is None and extra == expert_placement.REPLICAS_PER_RANK:
            owner = self.get_submodule(name.rpartition(".experts.")[0])
            moe = owner if getattr(owner, "runtime_replicas", False) else None
        if moe is not None:
            if loaded_weight.shape[0] != self.config.num_local_experts:
                raise RuntimeError(
                    f"Expert placement needs the full expert stack for {name}: "
                    f"checkpoint={tuple(loaded_weight.shape)}"
                )
            replicas = getattr(moe, "expert_replicas", None)
            rows = expert_placement.local_slot_logical_ids(
                moe.expert_placement or range(moe.num_experts), moe.ep_rank, moe.num_local_experts, replicas
            )
            if moe.runtime_replicas:
                held = moe.replica_rows or [-1] * (param.shape[0] - len(rows))
                rows += [e if e >= 0 else rows[0] for e in held]
            expert_placement.copy_expert_rows(param, loaded_weight, rows)
            if replicas:
                row_bytes = loaded_weight[0].numel() * loaded_weight.element_size()
                moe.replica_bytes_loaded += (len(rows) - moe.num_local_experts) * row_bytes
            return
        if param.shape == loaded_weight.shape:
            param.data.copy_(loaded_weight)
            return
        parallel = get_parallel()
        if loaded_weight.shape[0] == self.config.num_local_experts:
            local = loaded_weight.shape[0] // parallel.moe_ep_size
            start = parallel.moe_ep_rank * local
            loaded_weight = loaded_weight.narrow(0, start, local)
        if param.shape != loaded_weight.shape:
            raise RuntimeError(
                f"Expert weight shape mismatch for {name}: "
                f"parameter={tuple(param.shape)}, checkpoint={tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)

    @staticmethod
    def _load_int4_expert_tensor(
        param: torch.Tensor,
        param_name: str,
        loaded_weight: torch.Tensor,
        projection: str,
        suffix: str,
        expert_id: int,
    ) -> None:
        loader = getattr(param, "weight_loader", None)
        if loader is None:
            raise ValueError(f"Parameter '{param_name}' has no expert weight loader")

        if projection == "w13" and suffix != "g_idx":
            gate, up = loaded_weight.chunk(2, dim=-1)
            loader(param, gate, param_name, shard_id="w1", expert_id=expert_id)
            loader(param, up, param_name, shard_id="w3", expert_id=expert_id)
        else:
            loader(
                param,
                loaded_weight,
                param_name,
                shard_id="w1" if projection == "w13" else "w2",
                expert_id=expert_id,
            )

    def _load_packed_int4_expert(
        self,
        params: dict[str, torch.Tensor],
        name: str,
        loaded_weight: torch.Tensor,
    ) -> bool:
        """Load fused per-expert or native stacked GPTQ tensors."""
        import re

        suffix_pattern = r"(qweight|qzeros|scales|g_idx)"
        per_expert = re.match(
            rf"^(.*\.experts)\.(\d+)\."
            rf"(w13_weight|w2_weight|gate_up_proj)\.{suffix_pattern}$",
            name,
        )
        if per_expert is not None:
            prefix, expert_raw, checkpoint_projection, suffix = per_expert.groups()
            projection = (
                "w13"
                if checkpoint_projection in ("w13_weight", "gate_up_proj")
                else "w2"
            )
            param_name = f"{prefix}.{projection}_{suffix}"
            param = params.get(param_name)
            if param is None:
                raise ValueError(
                    f"Checkpoint weight '{name}' has no parameter '{param_name}'"
                )
            self._load_int4_expert_tensor(
                param,
                param_name,
                loaded_weight,
                projection,
                suffix,
                int(expert_raw),
            )
            return True

        stacked = re.match(
            rf"^(.*\.experts)\.(gate_up_proj|down_proj)\.{suffix_pattern}$",
            name,
        )
        if stacked is not None:
            prefix, checkpoint_projection, suffix = stacked.groups()
            projection = "w13" if checkpoint_projection == "gate_up_proj" else "w2"
        else:
            stacked = re.match(
                rf"^(.*\.experts)\.(w13|w2)_{suffix_pattern}$",
                name,
            )
            if stacked is None:
                return False
            prefix, projection, suffix = stacked.groups()
        param_name = f"{prefix}.{projection}_{suffix}"
        param = params.get(param_name)
        if param is None:
            raise ValueError(
                f"Checkpoint weight '{name}' has no parameter '{param_name}'"
            )
        if loaded_weight.shape[0] != self.config.num_local_experts:
            raise RuntimeError(
                f"Expert count mismatch for {name}: "
                f"checkpoint={loaded_weight.shape[0]}, "
                f"config={self.config.num_local_experts}"
            )
        for expert_id, expert_weight in enumerate(loaded_weight):
            self._load_int4_expert_tensor(
                param,
                param_name,
                expert_weight,
                projection,
                suffix,
                expert_id,
            )
        return True

    def _load_expert_projection(
        self,
        params: dict[str, torch.Tensor],
        name: str,
        loaded_weight: torch.Tensor,
    ) -> bool:
        import re

        match = re.match(
            r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)$", name
        )
        if match is None:
            return False
        prefix, expert_raw, projection, suffix = match.groups()
        expert_id = int(expert_raw)
        if expert_id >= self.config.num_local_experts:
            return False
        is_down = projection == "down_proj"
        if self.int4_checkpoint:
            param_name = f"{prefix}.{'w2' if is_down else 'w13'}_{suffix}"
        elif suffix == "weight":
            param_name = f"{prefix}.{'down_proj' if is_down else 'gate_up_proj'}"
        else:
            return False
        param = params.get(param_name)
        if param is None:
            return False
        param.weight_loader(
            param,
            loaded_weight,
            param_name,
            shard_id=_EXPERT_SHARD_IDS[projection],
            expert_id=expert_id,
        )
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        params.update(
            {name: value for name, value in self.named_buffers() if name not in params}
        )
        stacked = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        stacked.append((".qkv_proj", ".gate_proj", "g"))
        placed = _placed_moe_layers(self)
        placement_loads: dict = {}

        skipped = 0
        for raw_name, loaded_weight in weights:
            name = raw_name
            if name.endswith((".self_attn.q_proj.weight", ".self_attn.k_proj.weight")):
                # For below, using padding logic will have this "original_",
                # and currently it only exists under CPU path. Thus no impacts on others paths.
                heads = (
                    getattr(
                        self.config,
                        "original_num_attention_heads",
                        self.config.num_attention_heads,
                    )
                    if name.endswith(".q_proj.weight")
                    else getattr(
                        self.config,
                        "original_total_num_kv_heads",
                        self.config.num_key_value_heads,
                    )
                )
                shape = loaded_weight.shape
                loaded_weight = (
                    loaded_weight.reshape(heads, 2, shape[0] // heads // 2, *shape[1:])
                    .transpose(1, 2)
                    .reshape(shape)
                    .contiguous()
                )
            if should_skip_weight_loading(name, self.config):
                skipped += 1
                continue
            if name.endswith(
                (".self_attn.q_scale", ".self_attn.k_scale", ".self_attn.v_scale")
            ):
                skipped += 1
                continue
            # Expert activation scales are only meaningful when the experts stay
            # packed: the FP4 quant method turns them into w13/w2_input_scale_quant
            # and g1_scale_c. A BF16 expert loop has no use for them.
            if name.endswith((".gate_up_proj_input_scale", ".down_proj_input_scale")):
                if not self.nvfp4_checkpoint:
                    skipped += 1
                    continue
            # Packed NVFP4 experts reuse the BF16 parameter names without an
            # expert weight loader.
            if not self.nvfp4_checkpoint and self._load_expert_projection(
                params, name, loaded_weight
            ):
                continue
            if self.int4_checkpoint and self._load_packed_int4_expert(
                params, name, loaded_weight
            ):
                continue
            handled = False
            original_name = name
            for param_pattern, weight_pattern, shard_id in stacked:
                if weight_pattern not in name:
                    continue
                candidate = name.replace(weight_pattern, param_pattern)
                param = params.get(candidate)
                if param is None:
                    continue
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight, shard_id)
                handled = True
                break
            if handled:
                continue
            name = original_name
            param = params.get(name)
            if param is None:
                raise ValueError(
                    f"Checkpoint weight '{raw_name}' is outside the Muse Spark text model"
                )
            if ".experts." in name and ".post_expert_norm." not in name:
                self._copy_expert_stack(param, loaded_weight, name, placed)
                if placed:
                    prefix, _, leaf = name.rpartition(".experts.")
                    if prefix in placed:
                        placement_loads.setdefault(prefix, set()).add("experts." + leaf)
            else:
                if placed:
                    routed = _placement_router_rows(placed, name, loaded_weight)
                    if routed is not None:
                        loaded_weight = routed
                        prefix, _, leaf = name.rpartition(".gate.")
                        placement_loads.setdefault(prefix, set()).add("gate." + leaf)
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        if expert_placement.check_needed(bool(placed)):
            _check_placement_loads(self, placed, placement_loads)
        self.post_load_weights()

    def precompile_kernels_after_loading(self) -> None:
        """Prepare optional Hopper attention on every rank before graph setup."""
        if not envs.SGLANG_ENABLE_MUSE_SPARK_SLIDING_ATTN.get():
            return
        from sglang.srt.layers.muse_attn import sliding as muse_sliding

        devices = set()
        for module in self.modules():
            if (not isinstance(module, MuseSpark1xAttention)
                    or module.attn.sliding_window_size != 2047
                    or module.head_dim != 64 or module.num_heads != 8 * module.num_kv_heads):
                continue
            weight = getattr(module.qkv_proj, "weight", None)
            if weight is None or weight.device.type != "cuda" or weight.device in devices:
                continue
            devices.add(weight.device)
            if muse_sliding.hopper_supported(weight.device):
                rank, reason = get_parallel().tp_rank, None
                try:
                    available = muse_sliding.initialize(weight.device)
                except Exception as exc:
                    available, reason = False, repr(exc)
                if available:
                    logger.info("Muse sliding attention ready on rank %d (%s): verify blocks of up to %d requests use "
                                "the cluster kernel, everything else keeps FA3",
                                rank, weight.device, muse_sliding.VERIFY_MAX_BATCH)
                else:
                    logger.warning("Muse sliding attention unavailable on rank %d (%s), FA3 serves this rank: %s",
                                   rank, weight.device,
                                   reason or muse_sliding.failure(weight.device) or "no reason recorded")
                MuseSpark1xAttention._muse_sliding["on"] = available

    @torch.no_grad()
    def post_load_weights(self) -> None:
        for layer in self.model.language_model.layers:
            for residual in (
                layer.post_attention_residual_gate,
                layer.post_feedforward_residual_gate,
            ):
                if isinstance(residual, MuseSpark1xNormPreservingResidualConnection):
                    residual.precompute_coefficients()
        for module in self.modules():
            if isinstance(module, MuseSpark1xRMSNorm):
                module.precompute_effective_weight()
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)
        moe_layers = [m for m in self.modules() if isinstance(m, MuseSpark1xMoE)]
        for module in moe_layers:
            if module.expert_placement is not None:
                table = torch.tensor(
                    module.expert_placement,
                    dtype=torch.int32,
                    device=module.gate.weight.device,
                )
                if module.placement_phys_to_logical is None:
                    module.placement_phys_to_logical = table
                else:
                    module.placement_phys_to_logical.copy_(table)
        served = [
            module
            for module in self.modules()
            if isinstance(module, MuseSpark1xMoE) and module.replicas_served
        ]
        if served:
            digest = expert_placement.replica_digest(
                {module.layer_idx: module.expert_replicas for module in served}
            )
            for module in served:
                if module.replica_split is None:
                    module.bind_replica_split(digest)
        language_model = self.model.language_model
        if getattr(language_model, "expert_rebalance_checked", True) is False:
            language_model.expert_rebalance_checked = True
            language_model.expert_rebalancer = expert_rebalance.arm(
                moe_layers, table=expert_placement.table_info()
            )


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
