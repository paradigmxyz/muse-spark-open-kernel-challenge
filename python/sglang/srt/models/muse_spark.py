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
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    gemm_ag_supported,
    wide_projection_supported,
)
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
    all_gather_norm_residual,
    all_gather_norm_residual_supported,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    MAX_TOKENS as ROUTER_GEMM_MAX_TOKENS,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
    router_gemm,
    router_gemm_supported,
)
from sglang.kernels.ops.gemm.muse_spark_router_gemv_cutedsl import (
    router_gemv_cute,
    router_gemv_cute_eligible,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.layernorm.muse_spark_norm_residual import (
    FusedPostNormResidualPreNorm,
)
from sglang.kernels.ops.moe.muse_spark_routing import (
    FusedMuseSparkRouting,
)
from sglang.kernels.spec import KernelBackend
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
from sglang.srt.layers.muse_spark.expert_placement import (
    expert_order_from_router,
    select_experts,
)
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
    QKVOGateParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    bf16_gemm_fp32_out_sm90,
    sm90_warp_splitk_enabled,
)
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
from sglang.srt.utils import (
    add_prefix,
    broadcast_pyobj,
    is_cpu,
    use_intel_amx_backend,
)
from sglang.srt.utils.common import get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
# Smallest expert all-reduce payload that takes the row-split pooler/unpooler.
_ROW_SPLIT_MIN_BYTES = 16 * 1024 * 1024
# Row-sharded prefills of at least this many tokens take the weight-gathered
# o_proj: below it the previous layer's work is too short to hide the weight
# prefetch.
_GATHERED_O_PROJ_MIN_TOKENS = 8192
# Row sub-blocks of the pooler in a row-sharded forward: each one's all-gather
# runs under the next one's GEMM (``SymmetricRowGather``).
_ROW_GATHER_BLOCKS = 4
_ROW_GATHER_MIN_BLOCK_ROWS = 128
_ROW_GATHER_MIN_TOKENS = 15360


def _gather_rows(local: torch.Tensor) -> torch.Tensor:
    """All-gather token rows across TP: [rows, ...] -> [rows * tp, ...]."""
    tp_group = get_parallel().tp_group
    output = local.new_empty((local.shape[0] * tp_group.world_size, *local.shape[1:]))
    tp_group.all_gather_into_tensor(output, local.contiguous())
    return output


def _scatter_rows(partial: torch.Tensor) -> torch.Tensor:
    """Reduce-scatter token rows across TP: [rows * tp, ...] -> [rows, ...]."""
    tp_group = get_parallel().tp_group
    output = partial.new_empty(
        (partial.shape[0] // tp_group.world_size, *partial.shape[1:])
    )
    tp_group.reduce_scatter_tensor(output, partial.contiguous())
    return output


def _scatter_rows_fp32(partial: torch.Tensor) -> torch.Tensor:
    """``_scatter_rows`` with the ranks' partials summed in fp32 and rounded once
    (as ``_matmul_scatter_rows`` sums a row-parallel linear's partials), not per
    NCCL hop: PyTorch's symmetric-memory all-to-all and partial reduction."""
    import torch.distributed._symmetric_memory as symm_mem

    tp_group = get_parallel().tp_group
    world_size = tp_group.world_size
    partial = partial.contiguous()
    shards = partial.chunk(world_size)
    stacked = torch.empty_like(partial)

    def produce(rank: int, out: torch.Tensor) -> None:
        out.copy_(shards[rank])

    symm_mem._pipelined_produce_and_all2all(
        produce, stacked, tp_group.device_group.group_name
    )
    return symm_mem.reduce_partials(
        stacked.view(world_size, -1, partial.shape[-1]),
        dim=0,
        reduce_op="sum",
        output_dtype=partial.dtype,
        group_size=world_size,
    )


def _symm_mem_fusable(linear: nn.Module) -> bool:
    """Whether a TP linear can overlap its row gather / scatter with the GEMM.

    Uses PyTorch's symmetric-memory fused ops: the all-gather + matmul output is
    bit-identical to gather-then-matmul, and the matmul + reduce-scatter sums the
    per-rank partials in fp32 with one bf16 rounding (NCCL rounds per hop).
    """
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return (
        layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED
        and is_cuda()
        and linear.bias is None
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
        and linear.weight.dtype in (torch.bfloat16, torch.float16)
    )


def _gather_rows_matmul(
    local: torch.Tensor, linear: nn.Module, gather=None
) -> torch.Tensor:
    """``linear(all_gather(local))`` for a column-parallel linear. ``gather`` (a
    SymmetricRowGather for ``local``'s rows): the peers' rows are copied on its
    side stream and each rank's rows are projected as they arrive, the per-rank
    GEMMs of the fused all-gather matmul behind one barrier."""
    if (
        gather is not None
        and _symm_mem_fusable(linear)
        and local.dim() == 2
        and gather.supports(local.shape[0], local.shape[1], local.dtype)
    ):
        rows = local.shape[0]
        rank = gather.rank
        weight_t = linear.weight.t()
        output = local.new_empty((rows * gather.world, linear.weight.shape[0]))
        gather.begin(rows).copy_(local)
        arrivals = gather.publish_each()
        main = torch.cuda.current_stream()
        torch.matmul(local, weight_t, out=output[rank * rows : (rank + 1) * rows])
        gathered = gather.out
        for peer, event in arrivals:
            main.wait_event(event)
            torch.matmul(
                gathered[peer * rows : (peer + 1) * rows],
                weight_t,
                out=output[peer * rows : (peer + 1) * rows],
            )
        gather.finish()
        return output
    if _symm_mem_fusable(linear):
        _, outputs = torch.ops.symm_mem.fused_all_gather_matmul(
            local.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=get_parallel().tp_group.device_group.group_name,
        )
        return outputs[0]
    output, _ = linear(_gather_rows(local))
    return output


def _matmul_scatter_rows(x: torch.Tensor, linear: nn.Module) -> torch.Tensor:
    """This rank's token rows of the TP sum of a row-parallel linear."""
    if _symm_mem_fusable(linear):
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x.contiguous(),
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=get_parallel().tp_group.device_group.group_name,
        )
    output, _ = linear(x, skip_all_reduce=True)
    return _scatter_rows(output)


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
def _split_bf16_router_supported() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


def _use_split_bf16_router(num_tokens: int) -> bool:
    if num_tokens <= ROUTER_GEMM_MAX_TOKENS or not _split_bf16_router_supported():
        return False
    return True


def _fa3_fused_kv_store_eligible(attn, backend, pool, forward_batch) -> bool:
    """FA3 (SM90) decode/verify: let the QK-norm kernel quantize q and store K/V.

    The fused kernel writes the same FP8 E4M3 K/V rows (and the FP8 q) that FA3's
    own cast + store would, so the backend skips its store and its q cast.
    """
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    return (
        isinstance(backend, FlashAttentionBackend)
        and backend.fa_impl_ver == 3
        and backend.page_size == 1
        and not backend.kv_cache_is_mxfp8
        and pool.dtype == torch.float8_e4m3fn
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and attn.k_scale is None
        and attn.v_scale is None
        and not attn.is_cross_attention
        and forward_batch.dcp_kv_mask is None
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
        and not is_cp_active(forward_batch)
    )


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
        self._split2_hilo = None
        self._split2_hilo_rows = None
        self._split2_key = None

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        hilo = torch.cat((hi, lo), dim=0)
        # [hidden, 2 * experts]: both halves in one GEMM, columns hi then lo.
        self._split2_hilo = hilo.t().contiguous()
        # The same values as [2 * experts, hidden] rows, the layout the SM90 warp
        # split-K GEMM reads (verify-sized row counts).
        self._split2_hilo_rows = hilo if sm90_warp_splitk_enabled() else None
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        acc = None
        if self._split2_hilo_rows is not None:
            # Up to 32 rows on SM90: one warp split-K launch (FP32 accumulation and
            # output) instead of cuBLAS split-K plus its reduce kernel.
            acc = bf16_gemm_fp32_out_sm90(x, self._split2_hilo_rows)
        if acc is None:
            acc = torch.mm(x, self._split2_hilo, out_dtype=torch.float32)
        num_experts = self.weight.shape[0]
        return acc[:, :num_experts] + acc[:, num_experts:]

    @torch.no_grad()
    def use_skinny_fp32_gemm(self) -> None:
        """Keep the FP32 weight K-major (``self.weight`` stays an ``[experts, hidden]``
        view of ``[hidden, experts]`` storage) for the skinny FP32 router GEMM.

        On SM90, cuBLAS runs decode-sized multi-row logits (2..MAX_TOKENS rows) as a
        TF32 GEMM; the skinny kernel accumulates in full FP32 (fixed order) instead.
        """
        w = self.weight.data
        if w.dtype == torch.float32 and w.is_cuda and w.is_contiguous():
            self.weight.data = w.t().contiguous().t()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
        if router_gemv_cute_eligible(hidden_states, self.weight):
            return router_gemv_cute(hidden_states, self.weight)
        if self.weight.stride(0) == 1 and router_gemm_supported(
            hidden_states, self.weight.t()
        ):
            return router_gemm(hidden_states, self.weight.t())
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
        self, forward_batch: ForwardBatch
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Unified pools interleave layers in each token row. Reuse the prefill
        # path, whose attention-backend cache writer supports these strides.
        if get_memory().enable_unified_memory:
            return None
        backend = get_attn_backend()
        pool = get_token_to_kv_pool()
        if _fa3_fused_kv_store_eligible(self.attn, backend, pool, forward_batch):
            cache_loc = backend.layer_write_loc(self.attn, forward_batch)
            k_cache = pool.get_key_buffer(self.layer_idx)
            v_cache = pool.get_value_buffer(self.layer_idx)
            return (
                k_cache.view(k_cache.shape[0], -1),
                v_cache.view(v_cache.shape[0], -1),
                cache_loc,
            )
        if not (
            isinstance(backend, TRTLLMHAAttnBackend)
            and backend.data_type in (torch.bfloat16, torch.float8_e4m3fn)
            and pool.dtype == backend.data_type
            and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)
            and self.attn.k_scale is None
            and self.attn.v_scale is None
            and forward_batch.dcp_kv_mask is None
            # Prefill excluded: the fused store segfaults at breakable prefill replay.
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not is_cp_active(forward_batch)
        ):
            return None
        cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
        k_cache = pool.get_key_buffer(self.layer_idx)
        v_cache = pool.get_value_buffer(self.layer_idx)
        return (
            k_cache.view(k_cache.shape[0], -1),
            v_cache.view(v_cache.shape[0], -1),
            cache_loc,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        reduce_scatter: bool = False,
        o_proj_gather=None,
        defer_o_proj: bool = False,
    ) -> torch.Tensor:
        """``defer_o_proj`` (with ``o_proj_gather``): returns the gathered o_proj
        input rows and the full weight instead of the projection (the caller
        projects them in row blocks).
        ``reduce_scatter``: ``hidden_states`` holds this rank's token rows; they
        are gathered into the qkv projection and the output is this rank's token
        rows of the o_proj sum. ``o_proj_gather`` (a WeightGatheredRowParallel, with
        this layer's weight prefetched) computes those rows with the full o_proj
        weight instead of a reduce-scatter, and prefetches the next layer's."""
        if hidden_states.shape[0] == 0:
            return hidden_states
        if reduce_scatter:
            qkv = _gather_rows_matmul(
                hidden_states, self.qkv_proj, getattr(self, "stream_gather", None)
            )
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        if self.use_o_gate:
            q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        else:
            q, k, v = qkv.split(split_sizes, dim=-1)
            o_gate = None
        fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
        kv_store = (
            self._fused_kv_store(forward_batch)
            if self._fused_qk_norm is not None
            and (self.rotary_emb is None or fuse_rope)
            else None
        )
        if fuse_rope:
            q, k = self._fused_qk_norm(
                qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store
            )
        elif self._fused_qk_norm is not None:
            q, k = self._fused_qk_norm(qkv, kv_store=kv_store)
        if self.rotary_emb is not None and not fuse_rope:
            q, k = self.rotary_emb(positions, q, k)
        if o_proj_gather is not None:
            # Join the weight prefetch before attention (a graph break under
            # breakable prefill CUDA graphs closes the captured segment).
            o_proj_gather.join()
        output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
        output = self._fused_o_norm_gate(output, o_gate)
        if o_proj_gather is not None:
            output = (
                o_proj_gather.gathered_input(output, self.layer_idx)
                if defer_o_proj
                else o_proj_gather.forward(output, self.layer_idx)
            )
            if self.layer_idx + 1 < o_proj_gather.num_layers:
                # launched once the expert all-gathers are issued (see the MoE)
                o_proj_gather.defer_prefetch(self.layer_idx + 1)
            return output
        if reduce_scatter:
            return _matmul_scatter_rows(output, self.o_proj)
        output, _ = self.o_proj(output, output_tensor=self._o_proj_staging(output))
        return output

    def _o_proj_staging(self, attn_out: torch.Tensor) -> Optional[torch.Tensor]:
        """The all-reduce plane's staging view when this batch's o_proj partial is
        reduced in place there (``CustomAllReduceV2.pull_staging``): the projection
        writes it and the boundary kernel reads the sum from it."""
        o_proj = self.o_proj
        comm = getattr(get_parallel().attn_tp_group, "ca_comm", None)
        if (
            _is_cpu
            or attn_out.dim() != 2
            or attn_out.dtype != torch.bfloat16
            or not o_proj.reduce_results
            or not o_proj.use_dp_attention_reduce
            or o_proj.bias is not None
            or getattr(get_forward(), "sp_active", False)
            or getattr(get_forward(), "mlp_reduce_scatter", False)
            or not hasattr(comm, "pull_staging")
            or not hasattr(o_proj.quant_method, "apply_into")
            or torch.compiler.is_compiling()
        ):
            return None
        staging = comm.pull_staging(
            (attn_out.shape[0], o_proj.output_size), attn_out.dtype
        )
        if staging is None or not comm.should_custom_ar(staging):
            return None
        return staging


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
        # Row-sharded expert sums that skip the cross-rank pull combine reduce in
        # fp32 from the weight-gathered o_proj's size on (``_scatter_rows_fp32``).
        self.fp32_scatter_rows = (
            is_cuda() and layernorm_sp._HAS_TORCH_SYMM_MEM_FUSED
        )
        self.hidden_size = config.hidden_size
        self.expert_hidden_size = config.moe_hidden_size
        self.intermediate_size = config.moe_intermediate_size
        router_dtype = (
            torch.float32 if self.router_in_fp32 else torch.get_default_dtype()
        )
        # Expert placement (``expert_placement``): the checkpoint expert behind each
        # routed id, set when the weights load; None keeps the checkpoint's order.
        self.expert_order: Optional[torch.Tensor] = None
        self._placed_ids: Optional[torch.Tensor] = None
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
            and wide_projection_supported()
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
        self.sp_dispatcher = None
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

    def _routing_op(self) -> FusedMuseSparkRouting:
        """The fused router: sigmoid, biased top-k, gather, renormalise, scale.

        Built lazily and rebound if ``expert_bias`` is replaced, because
        ``Module._apply`` (``.to()``, ``.cuda()``) swaps the buffer for a new
        tensor and the op holds a direct reference to it.
        """
        op = getattr(self, "_fused_routing_op", None)
        if (
            op is None
            or op.expert_bias is not self.gate.e_score_correction_bias
            or (op.local_expert_mapping is None and self.expert_order is not None)
        ):
            op = FusedMuseSparkRouting(
                expert_bias=self.gate.e_score_correction_bias,
                route_scale=self.route_scale,
                router_output_multiplier=self.router_multiplier,
                router_score_division_eps=self.route_eps,
            )
            op.set_local_expert_mapping(self._placed_expert_ids())
            self._fused_routing_op = op
        return op

    def _placed_expert_ids(self) -> Optional[torch.Tensor]:
        """Expert placement: the placed position of each checkpoint expert, as the
        routing op's id mapping (None without a placement). The router keeps the
        checkpoint's rows and score bias, so its top-k is the checkpoint's, exact
        score ties included; only the ids it emits are renamed."""
        order = self.expert_order
        if order is None:
            return None
        device = self.gate.e_score_correction_bias.device
        placed = self._placed_ids
        if placed is None or placed.device != device:
            # One table per device: a rebuilt op keeps the address graphs captured.
            order = order.cpu()
            placed = torch.empty_like(order)
            placed[order] = torch.arange(order.numel(), dtype=order.dtype)
            placed = placed.to(device=device, dtype=torch.int32)
            self._placed_ids = placed
        return placed

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
        row_shard: bool = False,
        after_gather=None,
        pending_pool=None,
    ) -> torch.Tensor:
        """``row_shard``: inputs and output are this rank's token rows (prefill).
        ``after_gather`` runs once the expert inputs and routes are gathered.
        ``pending_pool``: the pooled rows' gather in flight, when the caller pooled
        ``hidden_states`` already (see ``pools_in_blocks``)."""
        if row_shard:
            output = self._forward_experts(
                hidden_states,
                router_input,
                row_shard=True,
                after_gather=after_gather,
                pending_pool=pending_pool,
            )
            # Reduce the expert sum to this rank's token rows (unless the experts
            # already returned them) and unpool them.
            if output.shape[0] != hidden_states.shape[0]:
                output = (
                    _scatter_rows_fp32(output)
                    if self.fp32_scatter_rows
                    and output.dtype in (torch.bfloat16, torch.float16)
                    and output.shape[0] >= _GATHERED_O_PROJ_MIN_TOKENS
                    else _scatter_rows(output)
                )
            return bf16_gemm_dispatch(output, self.post_expert_proj.weight, None)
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
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            stage_reduce=ar_workspace is None,
        )
        return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None)

    def _expert_sum_staging(self, num_tokens: int) -> Optional[torch.Tensor]:
        """The all-reduce plane's staging view when ``_reduce_and_unpool`` reduces this
        batch's expert partial in place there (``CustomAllReduceV2.pull_staging``)."""
        comm = getattr(get_parallel().tp_group, "ca_comm", None)
        if (
            _is_cpu
            or self.tp_size <= 1
            or self.moe_tp_size != 1
            or getattr(get_forward(), "sp_active", False)
            or not getattr(self.experts, "sm90_w4a16_ready", False)
            or not hasattr(comm, "pull_staging")
            or self._row_split_projections(num_tokens)
            or torch.compiler.is_compiling()
        ):
            return None
        staging = comm.pull_staging(
            (num_tokens, self.expert_hidden_size), torch.bfloat16
        )
        if staging is None or not comm.should_custom_ar(staging):
            return None
        return staging

    def _reduce_and_unpool(
        self, output: torch.Tensor, *, already_reduced: bool = False
    ) -> torch.Tensor:
        if (
            not already_reduced
            and self.post_expert_proj is not None
            and self._row_split_projections(output.shape[0])
        ):
            # Reduce-scatter the expert sum, unpool this rank's token rows, gather.
            return _gather_rows(
                bf16_gemm_dispatch(
                    _scatter_rows(output), self.post_expert_proj.weight, None
                )
            )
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

    def pools_in_blocks(self, rows: int, dtype: torch.dtype) -> bool:
        """Whether a row-sharded forward of ``rows`` rows per rank takes the
        symmetric-memory gather of the pooled rows, so that the layer may pool them
        in row sub-blocks itself and pass the gather in flight to ``forward``."""
        gather = getattr(self, "pooled_gather", None)
        return (
            gather is not None
            and self.pre_expert_proj is not None
            and gather.supports(rows, self.pre_expert_proj.weight.shape[0], dtype)
        )

    def _pool_gather_rows(self, hidden_states: torch.Tensor):
        """The pooled rows of every rank from this rank's residual rows, as
        ``(rows, None)``, or ``(None, gather)`` with the symmetric-memory gather set
        up: this rank's rows go out in sub-blocks, the peers' copies of one running
        under the pooler GEMM of the next, and ``gather.finish()`` returns the rows."""
        weight = self.pre_expert_proj.weight
        rows = hidden_states.shape[0]
        gather = getattr(self, "pooled_gather", None)
        if gather is None or not gather.supports(rows, weight.shape[0], hidden_states.dtype):
            return _gather_rows(bf16_gemm_dispatch(hidden_states, weight, None)), None
        local = gather.begin(rows)
        step = max(_ROW_GATHER_MIN_BLOCK_ROWS, -(-rows // _ROW_GATHER_BLOCKS))
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            local[start:stop].copy_(
                bf16_gemm_dispatch(hidden_states[start:stop], weight, None)
            )
            gather.publish(start, stop)
        return None, gather

    def _row_split_projections(self, num_tokens: int) -> bool:
        """Split the replicated pooler/unpooler GEMMs by token rows across TP.

        Only for batches whose expert all-reduce exceeds the range the custom
        all-reduce is built with (``_ROW_SPLIT_MIN_BYTES``), where stock reduces
        it with NCCL: the reduce-scatter + all-gather pair moves the same bytes
        and each rank runs 1/TP of the projection rows instead of all of them.
        A plane grown for other reduces does not move this bound: from it on the
        row-sharded forward is the faster one (H200, 2304 to 4096 tokens).
        """
        if (
            _is_cpu
            or self.tp_size <= 1
            or self.moe_tp_size != 1
            or num_tokens % self.tp_size
            or getattr(get_forward(), "sp_active", False)
        ):
            return False
        return num_tokens * self.expert_hidden_size * 2 > _ROW_SPLIT_MIN_BYTES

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
        row_shard: bool = False,
        after_gather=None,
        stage_reduce: bool = False,
        pending_pool=None,
    ) -> torch.Tensor:
        """``stage_reduce``: the caller all-reduces the result over the TP group next,
        so the experts may produce it in the all-reduce plane's staging view."""
        if hidden_states.shape[0] == 0:
            return hidden_states.new_zeros((0, self.expert_hidden_size))
        use_split2 = (
            self.router_in_fp32
            and _use_split_bf16_router(hidden_states.shape[0])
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
            if row_shard and pending_pool is not None:
                expert_input = None  # pooled by the caller: joined below
            elif row_shard:
                expert_input, pending_pool = self._pool_gather_rows(hidden_states)
            elif (
                self.tp_size in (4, 8)
                and not sp_active
                and wide_projection_supported(hidden_states.device)
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
            elif self._row_split_projections(hidden_states.shape[0]):
                rows = hidden_states.shape[0] // self.tp_size
                start = get_parallel().tp_group.rank_in_group * rows
                expert_input = _gather_rows(
                    bf16_gemm_dispatch(
                        hidden_states[start : start + rows],
                        self.pre_expert_proj.weight,
                        None,
                    )
                )
            else:
                expert_input = bf16_gemm_dispatch(
                    hidden_states, self.pre_expert_proj.weight, None
                )
        if prepare_early and pending_pool is not None:
            expert_input, pending_pool = pending_pool.finish(), None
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
                self.gate.forward_split2(hidden_states)
                if use_split2
                else self.gate(router_input)
            )
            topk_scores, topk_ids, packed_topk_ids = self._routing_op()(
                None, router_logits, self.top_k, True, want_packed=True
            )
        if use_side_stream:
            main_stream.wait_stream(side_stream)
        if use_side_stream and not torch.cuda.is_current_stream_capturing():
            cross_stream_tensors = (
                (router_logits, topk_scores, topk_ids)
                if getattr(get_forward(), "sp_active", False)
                else (topk_scores, topk_ids, packed_topk_ids)
            )
            for tensor in cross_stream_tensors:
                if tensor is not None:
                    tensor.record_stream(main_stream)
        if row_shard:
            topk_scores = _gather_rows(topk_scores)
            topk_ids = _gather_rows(topk_ids)
            if pending_pool is not None:
                # Joined here: the copies of the last sub-block ran under the router and the route gathers.
                expert_input, pending_pool = pending_pool.finish(), None
            if getattr(self.experts, "use_marlin", False):
                # The Marlin W4A16 experts route from topk_ids alone.
                packed_topk_ids = None
            elif packed_topk_ids is not None:
                packed_topk_ids = _gather_rows(packed_topk_ids)
            if after_gather is not None:
                after_gather()

        if (capturer := get_global_experts_capturer()) is not None:
            # Capture on main after the router join, in full unpadded token order.
            # SP experts below still consume the local ids.
            capture_topk_ids = topk_ids
            if sp_active:
                capture_topk_ids = layernorm_sp.sp_exit_gather(
                    topk_ids, num_tokens=layernorm_sp.sp_num_tokens()
                )
            if self.expert_order is not None:
                # Report checkpoint expert ids, not the placed ones the router emits.
                if self.expert_order.device != capture_topk_ids.device:
                    self.expert_order = self.expert_order.to(capture_topk_ids.device)
                capture_topk_ids = self.expert_order[capture_topk_ids.long()].to(
                    capture_topk_ids.dtype
                )
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
            if self.expert_order is not None:
                # The logits in the order of the placed ids the router emits.
                router_logits = router_logits.index_select(
                    -1, self.expert_order.to(router_logits.device)
                )
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        if self.nvfp4_checkpoint:
            staging = (
                self._expert_sum_staging(expert_input.shape[0])
                if stage_reduce and not row_shard
                else None
            )
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=self.pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                scatter_rows=row_shard,
                **({} if staging is None else {"output_tensor": staging}),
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

    def _boundary_pool_blocks(self, stream, o_proj_input, router_dtype):
        """o_proj, the attention boundary and the pooler in row sub-blocks: the
        pooled rows of a sub-block leave for the peers as soon as they are written,
        and their copies run under the next sub-block's GEMMs. Returns the boundary's
        outputs and the pooled rows' gather in flight."""
        x_rows, o_weight = o_proj_input
        gather = self.mlp.pooled_gather
        pool_weight = self.mlp.pre_expert_proj.weight
        rows = stream.shape[0]
        # The JIT boundary kernel writes each sub-block into its rows of the
        # outputs; the sub-block outputs of any other backend are concatenated.
        joined = None
        if self._fused_attn_boundary.jit_selected():
            joined = (
                stream.new_empty(stream.shape, dtype=self.operator_dtype),
                torch.empty_like(stream),
                None
                if router_dtype is None
                else stream.new_empty(stream.shape, dtype=router_dtype),
            )
        local = gather.begin(rows)
        step = max(_ROW_GATHER_MIN_BLOCK_ROWS, -(-rows // _ROW_GATHER_BLOCKS))
        ffn, streams, router = [], [], []
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            attn_output = torch.nn.functional.linear(x_rows[start:stop], o_weight)
            into = {}
            if joined is not None:
                block = tuple(t if t is None else t[start:stop] for t in joined)
                into = dict(backend=KernelBackend.JIT, out=block)
            ffn_rows, stream_rows, router_rows = self._fused_attn_boundary(
                stream[start:stop],
                attn_output,
                branch_dtype=self.operator_dtype,
                router_dtype=router_dtype,
                **into,
            )
            local[start:stop].copy_(bf16_gemm_dispatch(ffn_rows, pool_weight, None))
            gather.publish(start, stop)
            ffn.append(ffn_rows)
            streams.append(stream_rows)
            router.append(router_rows)
        if joined is not None:
            return *joined, gather
        router_input = None if router[0] is None else torch.cat(router)
        return torch.cat(ffn), torch.cat(streams), router_input, gather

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
        row_shard: bool = False,
        o_proj_gather=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input.

        ``row_shard``: ``stream`` and ``attn_input`` hold this rank's token rows
        only; the attention input is gathered inside the qkv projection.
        """
        pool_blocks = (
            row_shard
            and o_proj_gather is not None
            and self.is_moe_layer
            and self.mlp.pools_in_blocks(stream.shape[0], self.operator_dtype)
        )
        attn_output = self.self_attn(
            positions,
            attn_input,
            forward_batch,
            reduce_scatter=row_shard,
            o_proj_gather=o_proj_gather,
            defer_o_proj=pool_blocks,
        )
        router_dtype = self._router_dtype
        if router_dtype is not None and _use_split_bf16_router(stream.shape[0]):
            router_dtype = None
        pending_pool = None
        if pool_blocks:
            ffn_input, stream, router_input, pending_pool = self._boundary_pool_blocks(
                stream, attn_output, router_dtype
            )
        else:
            ffn_input, stream, router_input = self._fused_attn_boundary(
                stream,
                attn_output,
                branch_dtype=self.operator_dtype,
                router_dtype=router_dtype,
            )
        if self.is_moe_layer:
            ffn_output = self.mlp(
                ffn_input,
                router_input,
                forward_batch,
                row_shard=row_shard,
                after_gather=(
                    o_proj_gather.launch_deferred if o_proj_gather is not None else None
                ),
                pending_pool=pending_pool,
            )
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
        self._finalize_ar_workspace = None
        if is_cuda() and envs.SGLANG_ENABLE_MUSE_SPARK_FINALIZE_AR.get():
            from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
                CustomAllReduceV2,
            )
            from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
                FinalizePushWorkspace,
            )

            tp_group = get_parallel().tp_group
            if (
                get_parallel().tp_size not in (4, 8)
                or get_parallel().moe_ep_size != get_parallel().tp_size
                or is_dp_attention_enabled()
                or torch.cuda.get_device_capability()[0] != 10
            ):
                logger.warning(
                    "Finalize AR fusion unavailable: requires Blackwell TP4/EP4 or TP8/EP8 "
                    "without DP attention. Using separate finalize and AR."
                )
            else:
                moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
                comm = tp_group.ca_comm
                if not moe_layers:
                    logger.warning("Finalize AR fusion unavailable: no MoE layers")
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
            # Scope CUTLASS collectives to Muse; leave the generic Qwen SP
            # path unchanged. Decode never calls the SP participant hooks.
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_use_cutlass = True
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            if moe_layers and not getattr(
                get_parallel(), "enable_megamoe_for_layernorm_sp", False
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
        # Set by a consumer that takes a row-sharded forward's taps as this rank's
        # token rows (it projects them and gathers the projection): no all-gather
        # of every tapped layer.
        self.aux_rows_local = False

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
        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
        get_forward().set("sp_active", sp_active)
        row_shard = not sp_active and self._row_shard_eligible(
            hidden_states.shape[0], forward_batch
        )
        rows = 0
        if row_shard:
            # Each rank keeps only its token rows of the residual stream, from the
            # embedding's (all-reduced) rows on: the input norms are per row.
            rows = hidden_states.shape[0] // get_parallel().tp_size
            start = get_parallel().tp_group.rank_in_group * rows
            hidden_states = hidden_states[start : start + rows]
        if input_embeds is None and self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        o_proj_gather = None
        if row_shard and self._gathers_o_proj(rows * get_parallel().tp_size):
            o_proj_gather = self.o_proj_gather
            o_proj_gather.prefetch(0)
        aux_hidden_states = []
        for layer_idx, layer in enumerate(self.layers):
            stream, attn_input = layer(
                positions,
                stream,
                attn_input,
                forward_batch,
                row_shard=row_shard,
                o_proj_gather=o_proj_gather,
            )
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux = stream.to(self.operator_dtype)
                aux_hidden_states.append(
                    _gather_rows(aux) if row_shard and not self.aux_rows_local else aux
                )
        norm_input = stream.to(self.operator_dtype)
        if row_shard:
            norm_input = _gather_rows(norm_input)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _gathers_o_proj(self, num_tokens: int) -> bool:
        """Row-sharded prefills that reduce with NCCL (``_row_split_projections``)
        take the weight-gathered o_proj when it was set up on every rank."""
        gather = getattr(self, "o_proj_gather", None)
        return (
            gather is not None
            and num_tokens >= _GATHERED_O_PROJ_MIN_TOKENS
            and gather.supports(num_tokens)
            and self.layers[0].mlp._row_split_projections(num_tokens)
        )

    def fp32_row_shard_min_tokens(self) -> int:
        """Fewest tokens of a row-sharded forward whose every cross-rank sum
        accumulates in FP32, as the custom all-reduce of a smaller forward does
        (0: none): the weight-gathered o_proj is one GEMM per token row, the
        balanced experts' pull combine sums a token's routes in FP32, and the
        other experts' partials meet in ``_scatter_rows_fp32``."""
        from sglang.srt.layers.muse_spark import muse_spark_w4a16_moe_sm90 as sm90

        pull = sm90.ExpertBalance._pull
        if getattr(self, "o_proj_gather", None) is None or pull is None:
            return 0
        tp_size = get_parallel().tp_size
        tokens = max(_GATHERED_O_PROJ_MIN_TOKENS, sm90.BALANCE_MIN_TOKENS)
        tokens = -(-tokens // tp_size) * tp_size
        if tokens > pull.max_tokens or not self._gathers_o_proj(tokens):
            return 0
        if not all(
            getattr(layer.mlp.experts, "sm90_balance", None) is not None
            or layer.mlp.fp32_scatter_rows
            for layer in self.layers
        ):
            return 0
        return tokens

    def setup_o_proj_gather(self) -> None:
        """Collective over TP: map every rank's o_proj shards for the weight-gathered
        prefill o_proj (CUDA, unquantized bf16 o_proj without bias, TP > 1)."""
        from sglang.srt.layers.communication.muse_spark_weight_gather import (
            WeightGatheredRowParallel,
        )
        from sglang.srt.runtime_context import max_prefill_buffer_tokens

        if getattr(self, "o_proj_gather", None) is not None:
            return
        self.o_proj_gather = None
        parallel = get_parallel()
        if (
            not envs.SGLANG_MUSE_SPARK_GATHERED_O_PROJ.get()
            or parallel.tp_size <= 1
            or parallel.attn_dp_size != 1
            or not all(_symm_mem_fusable(layer.self_attn.o_proj) for layer in self.layers)
        ):
            return
        max_rows = max_prefill_buffer_tokens() // parallel.tp_size
        weights = [layer.self_attn.o_proj.weight.data for layer in self.layers]
        gather = WeightGatheredRowParallel.create(weights, parallel.tp_group, max_rows)
        if gather is not None:
            gather.num_layers = len(self.layers)
            logger.info("Muse Spark prefill o_proj: weight-gathered (%d rows max)", max_rows)
        self.o_proj_gather = gather
        self._setup_row_gathers(max_rows)

    def _setup_row_gathers(self, max_rows: int) -> None:
        """Collective over TP: the symmetric-memory gather of the row-sharded
        MoE's pooled rows, shared by the layers."""
        from sglang.srt.layers.communication.muse_spark_weight_gather import (
            SymmetricRowGather,
        )

        mlp = self.layers[0].mlp
        if not all(
            layer.is_moe_layer and layer.mlp.pre_expert_proj is not None
            for layer in self.layers
        ):
            return
        group = get_parallel().tp_group
        weight = mlp.pre_expert_proj.weight
        # Measured on H200: faster at 16K tokens, slower at 8K to 16K (the sub-block copies get too small).
        min_rows = _ROW_GATHER_MIN_TOKENS // group.world_size
        pooled_gather = SymmetricRowGather(
            group, max_rows, weight.shape[0], weight.dtype, weight.device, min_rows
        )
        stream_gather = SymmetricRowGather(
            group, max_rows, self.layers[0].self_attn.qkv_proj.weight.shape[1], weight.dtype, weight.device, min_rows
        )
        for layer in self.layers:
            layer.mlp.pooled_gather = pooled_gather
            layer.self_attn.stream_gather = stream_gather
        logger.info("Muse Spark prefill MoE: symmetric-memory pooled-row gather (%d rows max)", max_rows)

    def _row_shard_eligible(self, num_tokens: int, forward_batch: ForwardBatch) -> bool:
        """Shard the residual stream by token rows across TP for large prefills.

        The o_proj and expert all-reduces become reduce-scatters, the norms,
        router and pooler/unpooler run on 1/TP of the rows, and the attention
        and expert inputs are all-gathered: the same bytes as the all-reduces it
        replaces, so it is taken only where stock already reduces with NCCL
        (see ``MuseSpark1xMoE._row_split_projections``).
        """
        mode = forward_batch.forward_mode
        if (
            mode.is_decode_or_idle()
            or mode.is_target_verify()
            or is_cp_active(forward_batch)
            or get_parallel().attn_dp_size != 1
        ):
            return False
        capable = getattr(self, "_row_shard_capable", None)
        if capable is None:
            capable = all(
                layer.is_moe_layer
                and layer.mlp.post_expert_proj is not None
                and not layer.mlp.use_megamoe
                for layer in self.layers
            )
            self._row_shard_capable = capable
        if not capable:
            return False
        return self.layers[0].mlp._row_split_projections(num_tokens)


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
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )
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
        order: Optional[torch.Tensor] = None,
    ) -> None:
        """``order`` (``expert_placement``): the checkpoint expert at each placed
        position; this rank then takes its block of positions, not of the
        checkpoint's order."""
        if param.shape == loaded_weight.shape and order is None:
            param.data.copy_(loaded_weight)
            return
        parallel = get_parallel()
        if loaded_weight.shape[0] == self.config.num_local_experts:
            local = loaded_weight.shape[0] // parallel.moe_ep_size
            start = parallel.moe_ep_rank * local
            if order is None:
                loaded_weight = loaded_weight.narrow(0, start, local)
            else:
                loaded_weight = select_experts(
                    loaded_weight, order[start : start + local]
                )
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

    def _places_experts(self, params: dict, mlp_prefix: str) -> bool:
        """Whether the MoE layer ``mlp_prefix`` takes a router-derived expert
        placement: expert-parallel ranks over the expert stacks of an NVFP4
        checkpoint, packed or BF16 (the stacks wait in host memory for the
        layer's router weight)."""
        parallel = get_parallel()
        packed = params.get(f"{mlp_prefix}.experts.gate_up_proj")
        return (
            envs.SGLANG_MUSE_SPARK_EXPERT_PLACEMENT.get()
            and self.nvfp4_checkpoint
            and parallel.moe_ep_size > 1
            and parallel.moe_ep_size == parallel.tp_size
            and parallel.pp_size == 1
            and not parallel.attn_dp_enabled
            and packed is not None
        )

    def _expert_order(self, router_weight: torch.Tensor) -> torch.Tensor:
        """One placement for all ranks: the first rank derives it and broadcasts it."""
        parallel = get_parallel()
        tp_group = parallel.tp_group
        order = None
        if tp_group.rank_in_group == 0:
            order = expert_order_from_router(
                router_weight, parallel.moe_ep_size
            ).tolist()
        order = broadcast_pyobj(
            [order],
            tp_group.ranks[tp_group.rank_in_group],
            tp_group.cpu_group,
            src=tp_group.ranks[0],
        )[0]
        return torch.tensor(order, dtype=torch.int64)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        params.update(
            {name: value for name, value in self.named_buffers() if name not in params}
        )
        # Expert placement: per MoE layer, the order once its router weight has
        # loaded, and the expert-indexed tensors that arrived before it.
        expert_orders: dict = {}
        waiting_for_router: dict = {}
        stacked = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        stacked.append((".qkv_proj", ".gate_proj", "g"))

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
            is_expert_stack = ".experts." in name and ".post_expert_norm." not in name
            mlp_prefix = name.split(".mlp.")[0] + ".mlp" if ".mlp." in name else None
            # The router keeps the checkpoint's rows and score bias; its weight
            # decides where the expert stacks go.
            is_router = (
                mlp_prefix is not None and name == f"{mlp_prefix}.gate.weight"
            )
            order = None
            if (
                (is_expert_stack or is_router)
                and loaded_weight.shape[0] == self.config.num_local_experts
                and self._places_experts(params, mlp_prefix)
            ):
                if name.endswith(".gate.weight"):
                    order = expert_orders[mlp_prefix] = self._expert_order(
                        loaded_weight
                    )
                    self.get_submodule(mlp_prefix).expert_order = order
                elif mlp_prefix in expert_orders:
                    order = expert_orders[mlp_prefix]
                else:
                    waiting_for_router.setdefault(mlp_prefix, []).append(
                        (name, param, loaded_weight, is_expert_stack)
                    )
                    continue
            self._load_placed(param, loaded_weight, name, is_expert_stack, order)
            if order is not None and name.endswith(".gate.weight"):
                for held in waiting_for_router.pop(mlp_prefix, ()):
                    self._load_placed(held[1], held[2], held[0], held[3], order)
        for mlp_prefix, held_tensors in waiting_for_router.items():
            # No router weight came for this layer: the checkpoint's order.
            for held in held_tensors:
                self._load_placed(held[1], held[2], held[0], held[3], None)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        self.post_load_weights()

    def _load_placed(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        name: str,
        is_expert_stack: bool,
        order: Optional[torch.Tensor],
    ) -> None:
        if is_expert_stack:
            self._copy_expert_stack(param, loaded_weight, name, order)
            return
        # The router itself stays in the checkpoint's order: its top-k, ties
        # included, is the checkpoint's (``MuseSpark1xMoE._placed_expert_ids``).
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(param, loaded_weight)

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
            elif (
                isinstance(module, MuseSpark1xRouter)
                and _split_bf16_router_supported()
            ):
                module.use_skinny_fp32_gemm()
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)
        for module in self.modules():
            if isinstance(module, MuseSpark1xMoE):
                module._placed_expert_ids()
        if is_cuda():
            self.model.language_model.setup_o_proj_gather()


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
