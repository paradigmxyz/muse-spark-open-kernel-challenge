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
from contextvars import ContextVar
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    MAX_TOKENS as MULTICAST_GATHER_MAX_TOKENS,
    gemm_ag_unsupported_reason,
    split_projection_arch_supported,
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
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.attention.graph_utils import attention_input_scope
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    DFlashContextProjection,
    all_gather_rows,
    gemm_ag,
    gemm_local,
    gemm_rows_ag,
    gemm_rows_ag_unsupported_reason,
    peer_table,
    pull_embed,
    pull_row_kv,
    pull_rows,
    reduce_scatter_rows,
    reserve_projection_workspace,
    row_shard,
    rows_split_unsupported_reason,
    sum_rows,
    tap_table,
    vocab_table,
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
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_expert_placement import (
    build_expert_placement,
)
from sglang.srt.layers.muse_spark.muse_spark_fused_moe import (
    MAX_TOKENS as FUSED_MOE_MAX_TOKENS,
    bind_fused_moe_layers,
)
from sglang.srt.layers.muse_spark.muse_spark_fused_verify_attn import (
    bind_fused_verify_attention,
    fused_verify_attention,
)
from sglang.srt.layers.muse_spark.muse_spark_kernel_paths import note_path
from sglang.srt.layers.muse_spark.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
    QKVOGateParallelLinear,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    hopper_warp_splitk,
    hopper_warp_tactic,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_forward, get_memory, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
# Shards under muse_spark_norm_residual_jit._SMALL_M (192) rows take that kernel's small-M launch (another sum-of-squares order).
SEQ_SPLIT_MIN_ROWS_PER_RANK = 128
ROW_ATTENTION_QUERY_TILE = 24
# One sliding window (config.sliding_window) per rank: a row's keys then lie in its rank's block and the one before.
ROW_ATTENTION_MIN_ROWS_PER_RANK = 2048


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


_ROUTER_BATCH_TOKENS = [0]


def _use_split_bf16_router(num_tokens: int) -> bool:
    num_tokens = max(num_tokens, _ROUTER_BATCH_TOKENS[0])
    if num_tokens <= ROUTER_GEMM_MAX_TOKENS or not _split_bf16_router_supported():
        return False
    return True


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
        self._pair = None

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
    def _pair_stacked(self) -> torch.Tensor:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._pair is None or self._pair[0] != key:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
            self._pair = (key, torch.cat([hi, lo]))
        return self._pair[1]

    def forward_split2(self, hidden_states: torch.Tensor, pair: bool = False) -> torch.Tensor:
        # pair: return the one-launch forms' [T, 2E] halves unadded (the JIT routing kernel adds them: the same FP32 add).
        x = hidden_states.to(torch.bfloat16)
        # Both halves in one Hopper launch: the same products and FP32 sums.
        n, k = self.weight.shape
        if x.ndim == 2 and hopper_warp_tactic(x.shape[0], 2 * n, k, False) is not None:
            both = hopper_warp_splitk(x, self._pair_stacked(), torch.float32, False)
            if both is not None:
                return both if pair else both[:, :n] + both[:, n:]
        if x.ndim == 2 and x.shape[0] <= 256:
            # Both halves in one GEMM, FP32 out, then added.
            note_path("router", "one GEMM", x.shape[0])
            both = torch.mm(x, self._pair_stacked().t(), out_dtype=torch.float32)
            return both if pair else both[:, :n] + both[:, n:]
        note_path("router", "split2", x.shape[0])
        self._build_split2()
        acc = torch.mm(x, self._split2_hi, out_dtype=torch.float32)
        acc += torch.mm(x, self._split2_lo, out_dtype=torch.float32)
        return acc

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
        if router_gemv_cute_eligible(hidden_states, self.weight):
            return router_gemv_cute(hidden_states, self.weight)
        return F.linear(hidden_states, self.weight)


def _staged_all_reduce_input(num_tokens: int, width: int) -> Optional[torch.Tensor]:
    parallel = get_parallel()
    if (
        parallel.tp_size < 2
        or parallel.attn_tp_group is not parallel.tp_group
        or getattr(get_forward(), "sp_active", False)
        or should_skip_mlp_all_reduce()
    ):
        return None
    comm = parallel.tp_group.ca_comm
    if not isinstance(comm, CustomAllReduceV2):
        return None
    return comm.staged_input((num_tokens, width), torch.bfloat16)


def _breaks_prefill_graph() -> bool:
    return is_in_prefill_graph_scope() and (
        is_in_breakable_cuda_graph() or is_in_full_prefill_graph()
    )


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
        self.fused_verify_attn_reason: Optional[str] = "unbound"
        self.rows_wanted = ""
        self.save_kv = True
        self.rows_loaded: set = set()
        self.rows_q_size = config.num_attention_heads * self.head_dim
        self.rows_kv_size = config.num_key_value_heads * self.head_dim
        self.register_buffer("rows_qkv", None, persistent=False)
        self.register_buffer("rows_o", None, persistent=False)
        self.rows_halo: Optional[torch.Tensor] = None
        self._rows_qk_norm = FusedQKNorm(
            head_dim=self.head_dim,
            num_q_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            eps=self.norm_eps,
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
        seq_tokens: Optional[int] = None,
        own_rows: bool = False,
        one_seq: bool = False,
    ) -> torch.Tensor:
        if own_rows and self.rows_ready:
            return self._forward_rows(positions, hidden_states, forward_batch, seq_tokens)
        if seq_tokens is not None:
            shard_rows = hidden_states.shape[0]
            hidden_states = all_gather_rows(
                get_parallel().tp_group, hidden_states, seq_tokens
            )
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.qkv_proj(hidden_states)
        fused = (
            fused_verify_attention(self, positions, qkv, forward_batch)
            if seq_tokens is None
            else None
        )
        if fused is not None:
            return self._staged_o_proj(fused)
        q, k, v, o_gate, kv_store = self._qkv_heads(positions, qkv, forward_batch)
        if one_seq and kv_store is None and self._contiguous_ok(forward_batch):
            backend = get_attn_backend()
            args = (
                self.attn,
                backend.prepare_paged_mha_query(
                    q, None, None, self.attn, logical_batch_size=1, kv_head_num=self.num_kv_heads, is_prefill=True
                )[0],
                k,
                v,
                q.new_empty((q.shape[0], self.q_size)),
            )
            _run_on_batch(_contiguous_attention, self.attn, args, forward_batch, seq_tokens)
            output = args[4]
        else:
            output = self.attn(q, k, v, forward_batch, save_kv_cache=self.save_kv and kv_store is None)
        output = self._fused_o_norm_gate(output, o_gate)
        if seq_tokens is not None:
            output, _ = self.o_proj(output, skip_all_reduce=True)
            return reduce_scatter_rows(get_parallel().tp_group, output, shard_rows)
        return self._staged_o_proj(output)

    def _staged_o_proj(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.o_proj(x, output_tensor=_staged_all_reduce_input(x.shape[0], self.hidden_size))
        return output

    def _contiguous_ok(self, forward_batch: ForwardBatch) -> bool:
        backend, attn = get_attn_backend(), self.attn
        return (
            attn.sliding_window_size < 0
            and forward_batch.batch_size == 1
            and self.kv_only_supported(forward_batch)
            and backend.fa_impl_ver == 3
            and backend.page_size == 1
            and backend._kv_shard_pool is None
            and not backend.kv_index_translator.is_translating
            and not get_memory().enable_unified_memory
            and attn.k_scale is None
            and forward_batch.dcp_kv_mask is None
            and not forward_batch.mha_return_lse
        )

    @property
    def rows_ready(self) -> bool:
        return self.rows_loaded == {"q", "k", "v", "g", "o"}

    @torch.no_grad()
    def keep_rows(self, shard_id: str, weight: torch.Tensor) -> None:
        own = self.qkv_proj.weight
        nq, nkv = self.rows_q_size, self.rows_kv_size
        skip = nq * (self.rows_wanted == "kv")
        if shard_id not in self.rows_wanted:
            return
        if shard_id == "o":
            if weight.shape == (own.shape[1], nq):
                self.rows_o = weight.to(own.device, own.dtype).contiguous()
                self.rows_loaded.add("o")
            return
        if self.rows_qkv is None:
            self.rows_qkv = own.new_empty((2 * (nq + nkv - skip), own.shape[1]))
        start = {"q": 0, "k": nq, "v": nq + nkv, "g": nq + 2 * nkv}[shard_id] - skip
        if weight.shape == (nkv if shard_id in "kv" else nq, own.shape[1]):
            self.rows_qkv[start : start + weight.shape[0]].copy_(weight)
            self.rows_loaded.add(shard_id)

    def alias_rows(self) -> int:
        """o_proj.weight becomes this rank's columns of rows_o (equal bytes); returns the shard bytes freed."""
        own, whole = self.o_proj.weight, self.rows_o
        if whole is None or whole.shape[1] % 16 or not envs.SGLANG_MUSE_SPARK_ROW_ALIAS.get():
            return 0
        start = get_parallel().tp_group.rank_in_group * own.shape[1]
        view = whole[:, start : start + own.shape[1]]
        if view.shape != own.shape or view.data_ptr() % 32 or not torch.equal(view, own.data):
            return 0
        own.data = view
        return own.numel() * own.element_size()

    def _forward_rows(
        self,
        positions: torch.Tensor,
        shard: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_tokens: int,
    ) -> torch.Tensor:
        """Sliding attention on this rank's rows; only K / V and a query tile cross ranks (bytes only). o_proj: one GEMM over
        all heads, FP32 accumulation, one rounding (stock rounds each rank's partial to bf16 before its all-reduce)."""
        group = get_parallel().tp_group
        world, rank = group.world_size, group.rank_in_group
        rows, tile = shard.shape[0], ROW_ATTENTION_QUERY_TILE
        nq, nkv, own = self.rows_q_size, self.rows_kv_size, self.kv_size
        qkv = bf16_gemm_dispatch(shard, self.rows_qkv, None)
        rope = () if self.rotary_emb is None else (row_shard(group, positions), self.rotary_emb.cos_sin_cache)
        q, k = self._rows_qk_norm(qkv, *rope)
        kv = torch.cat([k, qkv[:, nq + nkv : nq + 2 * nkv]], dim=1)
        backend = get_attn_backend()

        def cast(t):
            return backend.prepare_paged_mha_query(
                t, None, None, self.attn, logical_batch_size=1, kv_head_num=nkv // self.head_dim, is_prefill=True
            )[0]

        own_q = q.new_empty((tile + rows, nq), dtype=cast(q[:0]).dtype if self._kv_cast_ok(backend) else q.dtype)
        own_q[tile:] = q
        q = own_q[tile:]
        if self._kv_cast_ok(backend):
            kv = kv.to(backend.kv_cache_dtype)
        size = kv.shape[1] * kv.dtype.itemsize
        halo = _halo(self.attn, self.rows_halo).view(torch.uint8).reshape(-1, size)
        packed = torch.cat([kv.view(torch.uint8), q[rows - tile :].view(torch.uint8).reshape(-1, size), halo])
        # Only the blocks _rows_attention reads (keys [k0, k1)).
        lo = rank * rows - tile + 1 - self.attn.sliding_window_size
        low = max(lo // rows, 0)
        outs = pull_row_kv(group, packed, own_q[:tile].view(torch.uint8), halo.numel(), rows, nkv, own, low, lo, kv.dtype.itemsize == 1 and (nkv | own) % 16 == 0)
        note_path("row attention keys", f"blocks {low}..{rank} of {world}, {'pulled' if outs else 'gathered'}", seq_tokens)
        if outs:
            keys, mine, halo = outs[:2], [m.view(kv.dtype) for m in outs[2:4]], outs[4].view(world, self.rows_halo.shape[0], -1)
        else:
            blocks = all_gather_rows(group, packed, world * packed.shape[0]).view(world, -1, size)
            end = packed.shape[0] - halo.shape[0]
            halo = blocks[:, end:].reshape(world, self.rows_halo.shape[0], -1)
            kv = blocks[:, :rows].view(kv.dtype)
            own_q[:tile] = blocks[rank - 1, rows:end].reshape(-1).view(q.dtype).view(tile, nq)
            keys = [_bytes(kv[low : rank + 1, :, c : c + nkv].to(backend.kv_cache_dtype).reshape(-1, nkv)) for c in (0, nkv)]
            mine = [kv[:, :, c + rank * own : c + (rank + 1) * own].reshape(-1, own) for c in (0, nkv)]
        q = cast(own_q)
        output = qkv.new_empty((rows, nq))
        args = (self, q, keys[0], keys[1], mine[0], mine[1], output, halo)
        _run_on_batch(_rows_attention, self.attn, args, forward_batch, seq_tokens)
        output = self._fused_o_norm_gate(output, qkv[:, nq + 2 * nkv :])
        return bf16_gemm_dispatch(output, self.rows_o, None)

    def _kv_cast_ok(self, backend) -> bool:
        """K / V may cross ranks in the cache's dtype: its write is that cast alone and a cast commutes with a copy."""
        return (
            self.attn.k_scale is None
            and self.attn.v_scale is None
            and backend.get_paged_mha_kv_cache(self.attn)[0].dtype == backend.kv_cache_dtype
        )

    def _qkv_heads(self, positions: torch.Tensor, qkv: torch.Tensor, forward_batch):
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
        return q, k, v, o_gate, kv_store

    def kv_only_supported(self, forward_batch: ForwardBatch) -> bool:
        """Whether store_kv writes exactly what forward's attention call would."""
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        backend = get_attn_backend()
        return (
            type(backend) is FlashAttentionBackend
            and not backend.use_mla
            and not backend.fa_skip_kv_cache
            and not backend.kv_cache_is_mxfp8
            and not is_cp_active(forward_batch)
        )

    def store_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_tokens: Optional[int] = None,
    ) -> None:
        """Only this layer's cache write, as forward and FlashAttentionBackend.forward_extend make it."""
        kv_store = None
        if seq_tokens is not None and self.rows_loaded == {"k", "v"}:
            k, v = self._kv_rows(positions, hidden_states, seq_tokens)
        else:
            if seq_tokens is not None:
                hidden_states = all_gather_rows(get_parallel().tp_group, hidden_states, seq_tokens)
            qkv, _ = self.qkv_proj(hidden_states)
            _, k, v, _, kv_store = self._qkv_heads(positions, qkv, forward_batch)
        if kv_store is None:
            if self.attn.use_prefill_attention_wrapper and _breaks_prefill_graph():
                _eager_on_batch(_store_rows, self.attn, k, v)
            else:
                _store_kv(self.attn, k, v, forward_batch)

    def _kv_rows(self, positions: torch.Tensor, shard: torch.Tensor, seq_tokens: int):
        group, backend = get_parallel().tp_group, get_attn_backend()
        nkv, own, rank = self.rows_kv_size, self.kv_size, group.rank_in_group
        kv = bf16_gemm_dispatch(shard, self.rows_qkv, None)
        rope = () if self.rotary_emb is None else (row_shard(group, positions), self.rotary_emb.cos_sin_cache)
        kv = torch.cat([self._rows_qk_norm(kv, *rope)[0], kv[:, nkv:]], dim=1)
        if self._kv_cast_ok(backend):
            kv = kv.to(backend.kv_cache_dtype)
        kv = all_gather_rows(group, _bytes(kv), seq_tokens).view(kv.dtype)
        return [kv[:, c + rank * own : c + (rank + 1) * own].contiguous() for c in (0, nkv)]


def _store_kv(attn: RadixAttention, k, v, forward_batch: ForwardBatch) -> None:
    backend = get_attn_backend()
    backend.token_to_kv_pool.set_kv_buffer(
        attn,
        KVWriteLoc.for_layer(
            forward_batch, attn, swa_loc=backend.forward_metadata.swa_out_cache_loc
        ),
        k.view(-1, attn.tp_k_head_num, attn.qk_head_dim),
        v.view(-1, attn.tp_v_head_num, attn.v_head_dim),
        attn.k_scale,
        attn.v_scale,
    )


def _store_rows(attn: RadixAttention, k, v, forward_batch: ForwardBatch, n: int) -> None:
    with attention_input_scope(forward_batch, k, n, n, {}, cache_tokens=n):
        _store_kv(attn, k[:n], v[:n], forward_batch)


def _run_on_batch(fn, attn: RadixAttention, args, forward_batch: ForwardBatch, n: int) -> None:
    if attn.use_prefill_attention_wrapper and _breaks_prefill_graph():
        _eager_on_batch(fn, *args)
    else:
        fn(*args, forward_batch, n)


@eager_on_graph
def _eager_on_batch(fn, *args) -> None:
    forward_batch = get_forward_batch()
    fn(*args, forward_batch, forward_batch.global_num_token_non_padded_cpu)


def _contiguous_attention(attn, q, k, v, output, forward_batch, n: int) -> None:
    backend = get_attn_backend()
    _store_rows(attn, k, v, forward_batch, n)
    total = forward_batch.extend_prefix_lens_cpu[0] + n
    slots = backend.forward_metadata.page_table[0, :total].long()
    keys, values = (
        _bytes(c)[slots].view(c.dtype).view(total, -1, c.shape[-1])
        for c in backend.get_paged_mha_kv_cache(attn)
    )
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

    note_path("full attention", "fixed-length contiguous K/V", n)
    query = q[:n].view(1, n, -1, keys.shape[-1])
    target = output[:n].view_as(query)
    result = flash_attn_with_kvcache(
        query, keys.unsqueeze(0), values.unsqueeze(0), softmax_scale=attn.scaling,
        causal=True, softcap=attn.logit_cap, num_splits=backend.num_splits,
        pack_gqa=False, ver=backend.fa_impl_ver, out=target,
    )
    target.copy_(result)  # Older FA3 builds may return a separate tensor.
    output[n:].zero_()


def _fa3_contiguous(attn, backend, q, keys, values, window, cu) -> torch.Tensor:
    """Attend over packed sliding-window sequences."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func

    cu_q, cu_k, max_q, max_k = cu
    result = flash_attn_varlen_func(
        q=q.view(q.shape[0], -1, keys.shape[-1]),
        k=keys,
        v=values,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softmax_scale=attn.scaling,
        causal=True,
        window_size=window,
        softcap=attn.logit_cap,
        num_splits=backend.num_splits,
        ver=backend.fa_impl_ver,
    )
    return result[0] if isinstance(result, tuple) else result


def _halo(attn: RadixAttention, slots: torch.Tensor) -> torch.Tensor:
    caches = get_attn_backend().get_paged_mha_kv_cache(attn)
    return torch.cat([_bytes(c)[slots].reshape(slots.shape[0], -1) for c in caches], dim=1)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8) if t.dtype.itemsize == 1 else t


# With the real-row count (EP > 1) a replayed graph's padded rows get expert id -1, as stock masks them under EP.
def _live_rows(block: bool, rows: int) -> Optional[torch.Tensor]:
    try:
        fb = get_forward_batch()
    except RuntimeError:
        return None
    if fb.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return None
    if block:
        live = getattr(fb, "live_rows_block", None)
    else:
        live = None if getattr(fb, "attn_tp_sequence_sharded", False) else fb.num_token_non_padded
    if live is not None:
        note_path("prefill router", "padded rows to expert id -1", rows)
    return live


def _block_live_rows(fb: ForwardBatch, num_tokens: int) -> Optional[torch.Tensor]:
    n = fb.num_token_non_padded
    if n is None or getattr(fb, "attn_tp_sequence_sharded", False):
        return n
    tp = get_parallel().tp_group
    rows = -(-num_tokens // tp.world_size)
    return (n - tp.rank_in_group * rows).clamp(0, rows)


def _rows_plan(attn: RadixAttention, forward_batch: ForwardBatch, n: int, rows: int, slot_buf):
    key = (attn.sliding_window_size, rows, n)
    plan = getattr(forward_batch, "rows_plan", None)
    if plan is not None and plan[0] == key:
        return plan
    backend = get_attn_backend()
    tile, win = ROW_ATTENTION_QUERY_TILE, key[0]
    table = backend.forward_metadata.page_table
    if backend.use_sliding_window_kv_pool:
        table = backend.forward_metadata.swa_page_table
        if table is None:
            table = backend.token_to_kv_pool.translate_loc_from_full_to_swa(
                backend.forward_metadata.page_table
            )
    first = get_parallel().tp_group.rank_in_group * rows
    last = min(first + rows, n)
    slots, runs, q_lens, k_lens = [], [], [], []
    halo = start = lead = 0
    lens = zip(forward_batch.extend_prefix_lens_cpu, forward_batch.extend_seq_lens_cpu)
    for i, (prefix, length) in enumerate(lens):
        end = min(start + length, n)
        cached = min(win, prefix) if end > start else 0
        if cached:
            slots.append(table[i, prefix - cached : prefix])
        q0, q1 = max(start, first), min(end, last)
        if q0 < q1:
            q0 -= (q0 - start) % tile
            if not runs:
                lead = first - q0
            k0 = max(q0 - win, start)
            reach = min(cached, max(win - (q0 - start), 0))
            runs.append((halo + cached - reach, halo + cached, k0, q1))
            q_lens.append(q1 - q0)
            k_lens.append(reach + q1 - k0)
        halo += cached
        start = end
    cu = host = None
    if runs:
        ends = [[sum(v[:j]) for j in range(len(v) + 1)] for v in (q_lens, k_lens)]
        host = torch.tensor(ends, dtype=torch.int32).pin_memory()
        cu = (*host.to(table.device, non_blocking=True), max(q_lens), max(k_lens))
    slots = torch.cat(slots).long() if slots else None
    if slots is not None and slots.shape[0] <= slot_buf.shape[0]:
        slot_buf[: slots.shape[0]] = slots
    plan = (key, slots, lead, last - first, runs, cu, host)
    forward_batch.rows_plan = plan
    return plan


def _rows_attention(layer, q, k_keys, v_keys, k_own, v_own, output, halo, forward_batch, n: int) -> None:
    attn, backend, group = layer.attn, get_attn_backend(), get_parallel().tp_group
    world, nkv, own = group.world_size, layer.rows_kv_size, layer.kv_size
    tile, win = ROW_ATTENTION_QUERY_TILE, attn.sliding_window_size
    fresh = getattr(forward_batch, "rows_plan", None) is None
    _, slots, lead, mine, runs, cu, _ = _rows_plan(attn, forward_batch, n, output.shape[0], layer.rows_halo)
    _store_rows(attn, k_own, v_own, forward_batch, n)
    k_pool, v_pool = backend.get_paged_mha_kv_cache(attn)
    if slots is not None and (fresh or slots.shape[0] > halo.shape[1]):
        halo = all_gather_rows(group, _halo(attn, slots), world * slots.shape[0]).view(world, slots.shape[0], -1)
    halo = _bytes(halo.view(k_pool.dtype))
    if mine <= 0:
        output.zero_()
        return
    caches = []
    base = (group.rank_in_group + 1) * output.shape[0] - k_keys.shape[0]
    for pool, part, at in ((k_pool, k_keys, 0), (v_pool, v_keys, own)):
        parts = []
        for h0, h1, k0, k1 in runs:
            if h1 > h0:
                parts.append(halo[:, h0:h1, at : at + own].permute(1, 0, 2).reshape(h1 - h0, nkv))
            assert k0 >= base, "row attention read a key block that was not kept"
            parts.append(part[k0 - base : k1 - base])
        part = (parts[0] if len(parts) == 1 else torch.cat(parts)).contiguous().view(pool.dtype)
        caches.append(part.view(part.shape[0], -1, layer.head_dim))
    result = _fa3_contiguous(
        attn, backend, q[tile - lead : tile + mine], caches[0], caches[1], (win, 0), cu
    )
    output[:mine].copy_(result[lead:].reshape(mine, -1))
    output[mine:].zero_()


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
        self.reserved_push = None
        if (
            self.pre_expert_proj is not None
            and self.tp_size in (4, 8)
            and split_projection_arch_supported(
                next(self.pre_expert_proj.parameters()).device
            )
        ):
            ca_comm = get_parallel().tp_group.ca_comm
            nbytes = reserve_projection_workspace(
                ca_comm, max(self.expert_hidden_size, self.hidden_size)
            )
            if nbytes:
                self.reserved_push = (ca_comm, nbytes)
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
        self.expert_placement = None
        self.expert_l2p: Optional[torch.Tensor] = None

    def set_expert_placement(self, placement, logical_to_physical: torch.Tensor) -> None:
        self.expert_placement = placement
        self.expert_l2p = logical_to_physical
        op = getattr(self, "_fused_routing_op", None)
        if op is not None:
            op.set_local_expert_mapping(logical_to_physical)

    def _note_routes(self, topk_ids: torch.Tensor) -> None:
        placement = self.expert_placement
        if placement is not None:
            placement.record(self.layer_idx, topk_ids)
        if (capturer := get_global_experts_capturer()) is not None:
            if placement is not None:
                topk_ids = placement.to_logical(self.layer_idx, topk_ids)
            capturer.capture(layer_id=self.layer_idx, topk_indices=topk_ids)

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

    def _routing_op(self, live: Optional[torch.Tensor] = None) -> FusedMuseSparkRouting:
        """The fused router: sigmoid, biased top-k, gather, renormalise, scale.

        Built lazily and rebound if ``expert_bias`` is replaced, because
        ``Module._apply`` (``.to()``, ``.cuda()``) swaps the buffer for a new
        tensor and the op holds a direct reference to it. Rows from ``live`` on (a device count) get expert id -1.
        """
        op = getattr(self, "_fused_routing_op", None)
        if op is None or op.expert_bias is not self.gate.e_score_correction_bias:
            op = FusedMuseSparkRouting(
                expert_bias=self.gate.e_score_correction_bias,
                route_scale=self.route_scale,
                router_output_multiplier=self.router_multiplier,
                router_score_division_eps=self.route_eps,
            )
            op.set_local_expert_mapping(self.expert_l2p)
            self._fused_routing_op = op
        op.set_num_valid_tokens(live)
        return op

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_input: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
        seq_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        if seq_tokens is not None:
            return self._forward_seq_split(hidden_states, router_input, seq_tokens)
        if (
            forward_batch is not None
            and is_dp_attention_enabled()
            and get_parallel().attn_dp_size > 1
        ):
            return self._forward_dp_attention(hidden_states, forward_batch)
        return self._forward_tp(hidden_states, router_input, forward_batch)

    def _forward_seq_split(
        self,
        shard: torch.Tensor,
        router_input: Optional[torch.Tensor],
        num_tokens: int,
    ) -> torch.Tensor:
        tp_group = get_parallel().tp_group
        rows = shard.shape[0]
        main_stream = torch.cuda.current_stream()
        side_stream = self._side_stream()
        side_stream.wait_stream(main_stream)
        pooled = bf16_gemm_dispatch(shard, self.pre_expert_proj.weight, None)
        use_split2 = (
            self.router_in_fp32
            and _use_split_bf16_router(num_tokens)
            and self.gate.weight.dtype == torch.float32
            and shard.dtype in (torch.bfloat16, torch.float16)
        )
        if not use_split2 and router_input is None:
            router_input = shard.float() if self.router_in_fp32 else shard
        with torch.cuda.stream(side_stream):
            router_logits = (
                self.gate.forward_split2(shard)
                if use_split2
                else self.gate(router_input)
            )
            route = torch.cat(
                [
                    t.view(torch.int32)
                    for t in self._routing_op(_live_rows(True, len(router_logits)))(
                        None, router_logits, self.top_k, True, want_packed=True
                    )
                ],
                dim=1,
            )
        # A captured large batch may read pooled rows from their owners: the bytes all_gather_rows delivers.
        pull = (
            envs.SGLANG_MUSE_SPARK_EXPERT_PULL.get()
            if num_tokens > FUSED_MOE_MAX_TOKENS and getattr(self.experts, "fused_moe_bank", None) is not None
            else 0
        )
        peers = peer_table(tp_group, pooled) if pull else None
        expert_input = pooled if peers is not None else all_gather_rows(tp_group, pooled, num_tokens)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            route.record_stream(main_stream)
        route = all_gather_rows(tp_group, route, num_tokens)
        k = self.top_k
        topk_scores, topk_ids, packed_topk_ids = route.view(-1, 3, k).transpose(0, 1).contiguous()
        topk_scores = topk_scores.view(torch.float32)
        self._note_routes(topk_ids)
        output = self._run_experts(expert_input, topk_scores, topk_ids, packed_topk_ids, peer_table=peers)
        reduced = None
        if peers is not None and pull > 1:
            ranks = getattr(getattr(self.experts, "fused_moe_bank", None), "ranks", None)
            reduced = sum_rows(tp_group, output, topk_ids, rows, self.num_local_experts, ranks)
            note_path("expert sum", "NCCL" if reduced is None else "rows from their ranks", num_tokens)
        if reduced is None:
            reduced = reduce_scatter_rows(tp_group, output, rows)
        return bf16_gemm_dispatch(reduced, self.post_expert_proj.weight, None)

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
        staged = None
        if (
            ar_workspace is None
            and self.nvfp4_checkpoint
            and self.moe_tp_size == 1
            and self.experts.fused_moe_bank is not None
        ):
            staged = _staged_all_reduce_input(
                hidden_states.shape[0], self.expert_hidden_size
            )
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            out=staged,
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
            split = self._split_gemm("split unpooler", comm, output, self.post_expert_proj.weight)
            if split is not None:
                return split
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

    def _split_gemm(self, path: str, comm, x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        num_tokens = x.shape[0]
        by_rows = num_tokens > MULTICAST_GATHER_MAX_TOKENS
        if getattr(get_forward(), "sp_active", False):
            reason = "sequence parallel"
        elif by_rows:
            reason = gemm_rows_ag_unsupported_reason(get_parallel().tp_group, x, weight)
        elif path == "split pooler" and self.tp_size not in (4, 8):
            reason = "TP size not 4 or 8"
        elif path == "split pooler" and not split_projection_arch_supported(x.device):
            reason = "GPU not enabled"
        else:
            reason = gemm_ag_unsupported_reason(comm, x, weight)
        if reason is not None:
            note_path(path, f"replicated ({reason})", num_tokens)
            return None
        if by_rows:
            note_path(path, "row split, TP all-gather", num_tokens)
            return gemm_rows_ag(get_parallel().tp_group, x, weight)
        if path == "split unpooler" and self._defers_unpool_gather(comm, num_tokens):
            note_path(path, "split, gather in boundary", num_tokens)
            return gemm_local(comm, x, weight)
        note_path(path, "split", num_tokens)
        return gemm_ag(comm, x, weight)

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
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
            expert_input = self._split_gemm("split pooler", comm, hidden_states, self.pre_expert_proj.weight)
            if expert_input is None:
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
            op = self._routing_op(_live_rows(False, len(hidden_states)))
            pair = (
                use_split2
                and not sp_active
                and envs.SGLANG_MUSE_SPARK_ROUTER_PAIR.get()
                and get_fused_op_backend() in (None, KernelBackend.JIT)
                and not op.is_torch_compile
                and op.backend_eligible(KernelBackend.JIT, None, op.expert_bias, self.top_k, True, True)
            )
            if use_split2:
                note_path("router halves", "added in the routing kernel" if pair else "torch add", len(hidden_states))
            router_logits = (
                self.gate.forward_split2(hidden_states, pair)
                if use_split2
                else self.gate(router_input)
            )
            topk_scores, topk_ids, packed_topk_ids = op(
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

        if not sp_active:
            self._note_routes(topk_ids)
        elif (capturer := get_global_experts_capturer()) is not None:
            # Capture on main after the router join, in full unpadded token order.
            # SP experts below still consume the local ids.
            capture_topk_ids = topk_ids
            if sp_active:
                capture_topk_ids = layernorm_sp.sp_exit_gather(
                    topk_ids, num_tokens=layernorm_sp.sp_num_tokens()
                )
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if getattr(get_forward(), "sp_active", False):
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits
            )
        return self._run_experts(
            expert_input,
            topk_scores,
            topk_ids,
            packed_topk_ids,
            prepared_input=prepared_input,
            ar_workspace=ar_workspace,
            out=out,
        )

    def _run_experts(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        packed_topk_ids: Optional[torch.Tensor],
        *,
        prepared_input=None,
        ar_workspace=None,
        out: Optional[torch.Tensor] = None,
        peer_table: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.nvfp4_checkpoint:
            output = self.experts(
                expert_input,
                topk_scores,
                topk_ids,
                self.experts.post_expert_norm,
                pre_expert_norm=self.pre_expert_norm,
                prepared_input=prepared_input,
                packed_topk_ids=packed_topk_ids,
                ar_workspace=ar_workspace,
                out=out,
                **({} if peer_table is None else {"peer_table": peer_table}),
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
        seq_tokens: Optional[int] = None,
        own_rows: bool = False,
        one_seq: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns the updated residual stream and the next layer's attention input."""
        attn_output = self.self_attn(
            positions, attn_input, forward_batch, seq_tokens=seq_tokens, own_rows=own_rows, one_seq=one_seq
        )
        router_dtype = self._router_dtype
        num_tokens = attn_output.shape[0] if seq_tokens is None else seq_tokens
        if router_dtype is not None and _use_split_bf16_router(num_tokens):
            router_dtype = None
        ffn_input, stream, router_input = self._fused_attn_boundary(
            stream,
            attn_output,
            branch_dtype=self.operator_dtype,
            router_dtype=router_dtype,
        )
        if self.is_moe_layer:
            ffn_output = self.mlp(
                ffn_input, router_input, forward_batch, seq_tokens=seq_tokens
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
        self._row_layers = self._select_row_attention_layers(config)
        # Layer indices whose output residual stream feeds the DFLASH draft context.
        self.layers_to_capture: List[int] = []
        self.dflash_tail_rows = 0
        self.tap_all_rows = False
        self.slot_rows: set = set()
        # The draft's fc projection, the last fc_keep tap rows it is given (0: all), the rows _fc_taps filled.
        self.fc_proj, self.fc_keep, self.tap_rows = None, 0, None
        self.embed_peers = None
        self.reader, self.rows_graph = None, False
        self._seq_split_layers = all(
            layer.is_moe_layer
            and isinstance(layer.mlp.pre_expert_proj, nn.Linear)
            and isinstance(layer.mlp.post_expert_proj, nn.Linear)
            and not layer.mlp.use_megamoe
            for layer in self.layers
        )

    def _select_row_attention_layers(self, config: MuseSparkTextConfig) -> int:
        budget = envs.SGLANG_MUSE_SPARK_ROW_ATTENTION_GB.get()
        parallel = get_parallel()
        attn = self.layers[0].self_attn
        nq, nkv = attn.rows_q_size, attn.rows_kv_size
        if (
            budget == 0
            or _is_cpu
            or parallel.tp_size < 2
            or parallel.attn_tp_size != parallel.tp_size
            or config.num_key_value_heads % parallel.tp_size
            or nq != 8 * nkv
            or (ROW_ATTENTION_QUERY_TILE * nq) % (2 * nkv)
        ):
            return 0
        per_layer = (3 * nq + 2 * nkv) * config.hidden_size * 2
        if budget < 0:
            device = torch.cuda.current_device()
            budget = 0.04 * torch.cuda.get_device_properties(device).total_memory / 2**30
        left = int(budget * 2**30 // per_layer)
        chosen = 0
        step = 2 * parallel.tp_size
        halo = attn.qkv_proj.weight.new_zeros(-(-config.sliding_window // step) * step, dtype=torch.long)
        for layer in self.layers[:-1]:
            if left > chosen and layer.self_attn.attn.sliding_window_size > 0 and layer.self_attn.use_qk_norm:
                layer.self_attn.rows_wanted = "qkvgo"
                layer.self_attn.rows_halo = halo
                chosen += 1
        last, heads = self.layers[-1].self_attn, config.num_key_value_heads
        if budget * 2**30 - chosen * per_layer >= 4 * nkv * config.hidden_size and last.use_qk_norm:
            last.rows_wanted = "kv"
            last._rows_qk_norm = FusedQKNorm(head_dim=attn.head_dim, num_q_heads=heads, num_kv_heads=heads, eps=attn.norm_eps)
        if chosen:
            logger.info(
                "Muse Spark row attention: %d sliding layers keep whole qkv / o_proj (%.2f GiB)",
                chosen,
                chosen * per_layer / 2**30,
            )
        return chosen

    def _own_rows_attention(self, num_tokens: int, one_seq: bool):
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        least = ROW_ATTENTION_MIN_ROWS_PER_RANK * get_parallel().tp_group.world_size
        if not self._row_layers or not (one_seq or num_tokens >= least):
            return False, False
        backend = get_attn_backend()
        ok = (
            type(backend) is FlashAttentionBackend
            and backend.fa_impl_ver == 3
            and backend.local_attn_builder is None
            and not backend.kv_index_translator.is_translating
            and not get_memory().enable_unified_memory
        )
        note_path(
            "sliding attention",
            "own rows, every head" if ok else "head-parallel (attention backend)",
            num_tokens,
        )
        return ok, ok and one_seq

    def output_rows(self, forward_batch: ForwardBatch) -> int:
        """Rows read past the last layer's K/V. 2: none (middle chunks only, no verify tail: the scheduler drops
        their sampled token). 1: only the logits processor's: each sequence's last and, with its verify_tail =
        (sequences, rows), those trailing sequences. 0: any other reader (input logprobs, ...), so every row."""
        capture, mode = forward_batch.capture_hidden_mode, forward_batch.forward_mode
        reader = self.reader and self.reader()
        tail = reader and reader.verify_tail
        # 2 needs a lone sequence: a mixed batch can reach the model as EXTEND, with its decode tails read.
        alone = mode == ForwardMode.EXTEND and forward_batch.batch_size == 1 and not tail and not self.tap_all_rows
        return (1 + (alone and not forward_batch.contains_last_prefill_chunk)) * (
            reader is not None
            and mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
            and not forward_batch.is_prefill_only
            and not (
                forward_batch.return_logprob
                and any(
                    n > start
                    for n, start in zip(
                        forward_batch.extend_seq_lens_cpu,
                        forward_batch.extend_logprob_start_lens_cpu or [0] * forward_batch.batch_size,
                    )
                )
            )
            and (not tail or sum(forward_batch.extend_seq_lens_cpu[-tail[0] :]) == tail[1])
            and len(self.layers) - 1 not in self.layers_to_capture
            and (
                capture is None
                or not capture.need_capture()
                or (
                    bool(self.layers_to_capture)
                    and get_exec().features.aux_hidden_state_capture is None
                )
            )
            and get_global_experts_capturer() is None
            and not is_dp_attention_enabled()
            and get_parallel().pp_size == 1
            and forward_batch.global_num_tokens_cpu is None
        )

    def _last_layer_kv_only(self, forward_batch: ForwardBatch) -> int:
        rows = self.output_rows(forward_batch) * self.layers[-1].self_attn.kv_only_supported(forward_batch)
        graph = is_in_prefill_graph_scope() and not is_in_breakable_cuda_graph()
        if rows == 1 and (graph or get_attn_backend().local_attn_builder is not None):
            return 0
        return rows

    def _seq_split_reason(self, forward_batch: ForwardBatch) -> Optional[str]:
        parallel = get_parallel()
        if layernorm_sp.runs_sp(forward_batch.forward_mode):
            return "LayerNorm SP"
        if is_dp_attention_enabled() or parallel.attn_tp_size != parallel.tp_size:
            return "DP attention"
        if parallel.moe_ep_size != parallel.tp_size or parallel.moe_tp_size != 1:
            return "expert TP"
        if parallel.pp_size != 1:
            return "pipeline parallel"
        if is_cp_active(forward_batch):
            return "context parallel"
        if not self._seq_split_layers or self.operator_dtype != torch.bfloat16:
            return "layer kinds"
        return rows_split_unsupported_reason(
            parallel.tp_group, forward_batch.seq_lens.device
        )

    def _seq_split_tokens(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> Optional[int]:
        world_size = get_parallel().tp_group.world_size
        if (
            forward_batch.forward_mode != ForwardMode.EXTEND
            or num_tokens < SEQ_SPLIT_MIN_ROWS_PER_RANK * world_size
        ):
            return None
        reason = self._seq_split_reason(forward_batch)
        note_path(
            "sequence-split prefill",
            "row shards, TP reduce-scatter" if reason is None else f"replicated ({reason})",
            num_tokens,
        )
        return num_tokens if reason is None else None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not layernorm_sp.runs_sp(forward_batch.forward_mode):
            num_tokens = (input_ids if input_embeds is None else input_embeds).shape[0]
            seq_tokens = self._seq_split_tokens(forward_batch, num_tokens)
            if seq_tokens is not None:
                get_forward().set("sp_active", False)
                forward_batch.live_rows_block = _block_live_rows(forward_batch, seq_tokens)
                return self._forward_seq_split(
                    positions,
                    self._embed_row_shard(input_ids, input_embeds),
                    forward_batch,
                    seq_tokens,
                )
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if input_embeds is None and self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
        get_forward().set("sp_active", sp_active)
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
            self._seq_split_tokens(forward_batch, hidden_states.shape[0])
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        aux_hidden_states = []
        kv_only = not sp_active and self._last_layer_kv_only(forward_batch)
        for layer_idx, layer in enumerate(self.layers):
            if kv_only and layer_idx == len(self.layers) - 1:
                layer.self_attn.store_kv(positions, attn_input, forward_batch)
                hidden_states = torch.zeros_like(attn_input)
                _read_rows(self, positions, stream, attn_input, hidden_states, forward_batch)
                break
            stream, attn_input = layer(positions, stream, attn_input, forward_batch)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream.to(self.operator_dtype))
        if not kv_only:
            norm_input = stream.to(self.operator_dtype)
            hidden_states = self.norm(norm_input).to(self.operator_dtype)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _embed_row_shard(
        self, input_ids: torch.Tensor, input_embeds: Optional[torch.Tensor]
    ) -> torch.Tensor:
        tp_group = get_parallel().tp_group
        if input_embeds is not None:
            if is_in_prefill_graph_scope():
                self.slot_rows.add(input_embeds.shape[0])
                if self.embed_peers is None and torch.cuda.is_current_stream_capturing():
                    self.embed_peers = vocab_table(tp_group, self.embed_tokens, input_embeds)
            return row_shard(tp_group, input_embeds)
        embed = self.embed_tokens
        if embed.tp_size == tp_group.world_size and not embed.use_attn_tp_group:
            note_path("input embeddings", "own row block (reduce-scatter)", input_ids.shape[0])
            rows = -(-input_ids.shape[0] // tp_group.world_size)
            hidden_states = reduce_scatter_rows(tp_group, embed(input_ids, skip_all_reduce=True), rows)
        else:
            hidden_states = row_shard(tp_group, embed(input_ids))
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)
        return hidden_states

    def _forward_seq_split(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ):
        tp_group = get_parallel().tp_group
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        aux_hidden_states = []
        kv_only = self._last_layer_kv_only(forward_batch)
        own_rows, one_seq = self._own_rows_attention(num_tokens, kv_only == 2)
        for layer_idx, layer in enumerate(self.layers):
            if kv_only and layer_idx == len(self.layers) - 1:
                layer.self_attn.store_kv(positions, attn_input, forward_batch, seq_tokens=num_tokens)
                hidden_states = attn_input.new_zeros((num_tokens, attn_input.shape[1]))
                _read_rows(self, positions, stream, attn_input, hidden_states, forward_batch, num_tokens)
                break
            stream, attn_input = layer(
                positions,
                stream,
                attn_input,
                forward_batch,
                seq_tokens=num_tokens,
                own_rows=own_rows,
                one_seq=one_seq,
            )
            if layer_idx in self.layers_to_capture:
                aux_hidden_states.append(stream.to(self.operator_dtype))
        if not kv_only:
            hidden_states = self.norm(stream.to(self.operator_dtype)).to(
                self.operator_dtype
            )
            hidden_states = all_gather_rows(tp_group, hidden_states, num_tokens)
        if aux_hidden_states:
            keep = self.dflash_tail_rows
            table = tap_table(tp_group, aux_hidden_states) if self.fc_proj is not None and is_in_breakable_cuda_graph() else None
            note_path("DFlash taps", "rows the fc reads, pulled" if table is not None else "gathered", num_tokens)
            if table is not None:
                out = aux_hidden_states[0].new_empty((len(aux_hidden_states), num_tokens, aux_hidden_states[0].shape[1]))
                _fc_taps(self, table, out, aux_hidden_states[0].shape[0])
                return hidden_states, list(out)
            if one_seq and keep:
                outs = [a.new_empty((num_tokens, a.shape[1])) for a in aux_hidden_states]
                if _breaks_prefill_graph():
                    _tail_taps_eager(keep, *outs, *aux_hidden_states)
                else:
                    _tail_taps(keep, num_tokens, *outs, *aux_hidden_states)
                return hidden_states, outs
            return hidden_states, [
                all_gather_rows(tp_group, a, num_tokens) for a in aux_hidden_states
            ]
        return hidden_states


@eager_on_graph(capture_stub=lambda lm, *args: setattr(lm, "rows_graph", True))
def _read_rows(lm, positions, stream, attn_input, out, forward_batch, seq_tokens=None):
    """The last layer (after store_kv) and the final norm on the rows read only; in a prefill graph an eager break."""
    if is_in_prefill_graph_scope():
        forward_batch = get_forward_batch()
    if lm.output_rows(forward_batch) == 2:
        return
    lm.rows_graph = lm.rows_graph or is_in_prefill_graph_scope()
    lens, cpu, layer = forward_batch.extend_seq_lens, forward_batch.extend_seq_lens_cpu, lm.layers[-1]
    tail = lm.reader().verify_tail
    width = max([8] + cpu[-tail[0] :]) if tail else 8
    queries, count = lens.clamp(max=width), sum(min(n, width) for n in cpu)
    ends = torch.cumsum(queries, dim=0, dtype=torch.int32)
    steps = torch.arange(count, device=lens.device)
    rows = steps + torch.repeat_interleave(torch.cumsum(lens, dim=0) - ends, queries, output_size=count)
    per, hid = stream.shape
    at = rows % per if seq_tokens else rows
    sent = torch.cat([stream[at], attn_input[at].to(stream.dtype)], dim=1)
    if seq_tokens:
        group = get_parallel().tp_group
        sent = all_gather_rows(group, sent, group.world_size * count)
        sent = sent.view(-1, count, 2 * hid)[rows // per, steps]
    stream, attn_input = sent[:, :hid].contiguous(), sent[:, hid:].to(attn_input.dtype)
    meta = get_attn_backend().forward_metadata
    kept = meta.cu_seqlens_q, meta.max_seq_len_q
    meta.cu_seqlens_q, meta.max_seq_len_q = F.pad(ends, (1, 0)), min(width, max(cpu))
    layer.self_attn.save_kv, _ROUTER_BATCH_TOKENS[0] = False, sum(cpu)
    try:
        stream, _ = layer(positions[rows], stream, attn_input, forward_batch)
    finally:
        meta.cu_seqlens_q, meta.max_seq_len_q, layer.self_attn.save_kv = *kept, True
        _ROUTER_BATCH_TOKENS[0] = 0
    out[rows] = lm.norm(stream.to(out.dtype)).to(out.dtype)


def _tail_taps(keep: int, n: int, *tensors: torch.Tensor) -> None:
    group, half = get_parallel().tp_group, len(tensors) // 2
    outs, taps = tensors[:half], tensors[half:]
    rows, width = taps[0].shape
    first, low = group.rank_in_group * rows, max(n - keep, 0)
    lo, hi = max(low, first), min(n, first + rows)
    tail = taps[0].new_zeros((n - low, half * width))
    if hi > lo:
        for i, tap in enumerate(taps):
            tail[lo - low : hi - low, i * width : (i + 1) * width] = tap[lo - first : hi - first]
    # The owner's row plus +0.0 from every other rank: exact, except that -0.0 comes back +0.0.
    tail = group.all_reduce(tail)
    for i, out in enumerate(outs):
        out[low:n] = tail[:, i * width : (i + 1) * width]


@eager_on_graph
def _tail_taps_eager(keep: int, *tensors: torch.Tensor) -> None:
    _tail_taps(keep, get_forward_batch().global_num_token_non_padded_cpu, *tensors)


@eager_on_graph(capture_stub=lambda *args: None)
def _fc_taps(lm, table, out, rows: int) -> None:
    """Fill the rows of ``out`` the draft's fc reads (its row split, else every row it is given) from the ranks holding
    them: the bytes the all-gather delivered (the tail all-reduce also turned -0.0 into +0.0); other rows are never read."""
    n = get_forward_batch().global_num_token_non_padded_cpu
    start = max(n - lm.fc_keep, 0) if lm.fc_keep else 0
    split = lm.fc_proj.rows_read(n - start)
    lm.tap_rows = (start + split[0], start + split[1]) if split else (start, n)
    pull_rows(get_parallel().tp_group, table, out, rows, *lm.tap_rows)


# Tap ownership. The breakable prefill graph captures MuseSparkModel.forward, so a tap list returned from it is a
# graph output kept at full height for the graph's life. The call below is a graph break instead: capture records it
# (the stub copies nothing; the consumer does not run during capture), and every replay runs it between two graph
# segments, where it packs the graph's taps into a tensor that the consumer forward, which set _prefill_taps, owns.
_prefill_taps = ContextVar("muse_prefill_taps", default=None)


@eager_on_graph(capture_stub=lambda *args: None)
def _export_prefill_taps(lm, *taps):
    handoff = _prefill_taps.get()
    if handoff is not None:
        model, outputs = handoff
        if model.model is not lm or outputs:
            raise RuntimeError("Unexpected prefill tap producer")
        batch = get_forward_batch()
        if batch.capture_hidden_mode.is_full() and not layernorm_sp.runs_sp(batch.forward_mode):
            out = taps[0].new_empty((len(taps[0]), sum(a.shape[1] for a in taps)))
            model._copy_taps(taps, batch, out)
        else:
            out = torch.cat(taps, dim=-1)
        outputs.append(out)


class MuseSparkModel(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.language_model = MuseSpark1xModel(
            config, quant_config, add_prefix("language_model", prefix)
        )

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        output = self.language_model(input_ids, positions, forward_batch, input_embeds=input_embeds)
        if (
            isinstance(output, tuple)
            and is_in_prefill_graph_scope()
            and is_in_breakable_cuda_graph()
            and get_parallel().attn_cp_size == 1
        ):
            hidden, taps = output
            if isinstance(taps, list) and len(taps) > 1:
                _export_prefill_taps(self, *taps)
                # Keep the leading dimension for the backend's output slicing.
                return hidden, taps[0].new_empty((len(taps[0]), 0))
        return output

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
        self.model.language_model.reader = lambda: self.logits_processor
        self._packed_taps = None
        self._tap_rows = 0
        self.expert_placement = None

    def prepare_for_forward(self, forward_batch: ForwardBatch) -> None:
        """Called by the model runner before every forward, outside CUDA graphs."""
        placement = getattr(self, "expert_placement", None)
        if placement is not None:
            placement.before_forward(forward_batch)
        # Tap rows the draft reads: the last ``dflash_tail_rows`` of a one-request middle chunk (0: all).
        lm = self.model.language_model
        self._tap_rows = lm.dflash_tail_rows if lm.output_rows(forward_batch) == 2 else 0
        lm.tap_rows = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        sink = []
        receive = self.capture_aux_hidden_states and is_in_prefill_graph_scope() and is_in_breakable_cuda_graph()
        token = _prefill_taps.set((self, sink)) if receive else None
        try:
            hidden_states = self.model(input_ids, positions, forward_batch, input_embeds=input_embeds)
        finally:
            if token is not None:
                _prefill_taps.reset(token)
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
            if receive and torch.is_tensor(aux_hidden_states) and aux_hidden_states.shape[1] == 0:
                rows = len(aux_hidden_states)
                if len(sink) != 1 or len(sink[0]) < rows:
                    raise RuntimeError("Missing packed prefill taps")
                aux_hidden_states = sink[0][:rows]
            if receive:
                note_path("prefill tap export", "owned packed result" if sink else "ordinary capture", hidden_states.shape[0])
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
        if (
            isinstance(aux_hidden_states, list)
            and len(aux_hidden_states) > 1
            and forward_batch.capture_hidden_mode.is_full()
            and not torch.cuda.is_current_stream_capturing()
        ):
            rows = aux_hidden_states[0].shape[0]
            if self._packed_taps is None or self._packed_taps.shape[0] < rows:
                self._packed_taps = None
                width = sum(a.shape[1] for a in aux_hidden_states)
                self._packed_taps = aux_hidden_states[0].new_empty((rows, width))
            self._copy_taps(aux_hidden_states, forward_batch, self._packed_taps)
            aux_hidden_states = self._packed_taps[:rows]
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def _copy_taps(self, aux_hidden_states, forward_batch, out):
        """Pack tap rows [first, last) into ``out``; its other rows stay unwritten and are never read: the draft worker
        projects only the last ``_tap_rows`` rows of a one-request middle chunk (the draft K/V slots before them are
        freed before any draft step), and this rank's fc row split reads only ``tap_rows`` of those (_fc_taps)."""
        rows = len(aux_hidden_states[0])
        keep = self._tap_rows
        first = max((forward_batch.global_num_token_non_padded_cpu or rows) - keep, 0) if keep else 0
        first, last = self.model.language_model.tap_rows or (first, rows)
        torch.cat([a[first:last] for a in aux_hidden_states], dim=-1, out=out[first:last])

    def own_input_embeds(self, input_ids: torch.Tensor, slot: torch.Tensor) -> bool:
        """Fill only this rank's row block of a row-split prefill graph's ``slot``: its body reads no other row.
        Each value is the all-reduce's exact sum (one owner, +0.0 terms), normalised as get_input_embeddings() is;
        False: the caller fills."""
        lm, group = self.model.language_model, get_parallel().tp_group
        embed, n = lm.embed_tokens, slot.shape[0]
        if (
            n not in lm.slot_rows
            or input_ids.shape[0] != n
            or embed.tp_size != group.world_size
            or embed.use_attn_tp_group
        ):
            return False
        rows = -(-n // group.world_size)
        first, table = group.rank_in_group * rows, lm.embed_peers
        if isinstance(table, torch.Tensor) and group.ca_comm.graph_row_ready(table) and input_ids.dtype in (torch.int32, torch.int64):
            block = slot.new_empty((rows, slot.shape[1]))
            pull_embed(group, table, input_ids[first:], block, max(min(rows, n - first), 0), embed)
            note_path("input embeddings", "rows from their vocab shards", n)
        else:
            block = reduce_scatter_rows(group, embed(input_ids, skip_all_reduce=True), rows)
        if lm.embed_norm is not None and self.get_input_embeddings() is not embed:
            block = lm.embed_norm(block)
        if first < n:
            slot[first : first + rows] = block[: n - first]
        note_path("input embeddings", "own row block (graph slot)", n)
        return True

    def prefill_graph_variant(self, forward_batch: ForwardBatch) -> Optional[str]:
        """The prefill graph a batch needs: "kv-only tail", or "all rows" if a _read_rows graph skips rows it reads."""
        lm = self.model.language_model
        rows = lm.output_rows(forward_batch)
        if lm.rows_graph and not rows:
            return "all rows"
        if rows == 2:
            return "kv-only tail"
        return None

    def get_dflash_context_projection(self, tp_group) -> DFlashContextProjection:
        """The DFLASH draft's context projection (fc), split over ``tp_group``."""
        reserved = next(
            (
                layer.mlp.reserved_push
                for layer in self.get_layers()
                if getattr(getattr(layer, "mlp", None), "reserved_push", None)
            ),
            (None, 0),
        )
        proj, tp = DFlashContextProjection(tp_group, *reserved), get_parallel().tp_group
        if (tp_group.world_size, tp_group.rank_in_group) == (tp.world_size, tp.rank_in_group):
            self.model.language_model.fc_proj = proj  # _fc_taps pulls the tap rows its row split reads
        return proj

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
        self, param: torch.Tensor, loaded_weight: torch.Tensor, name: str
    ) -> None:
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

        row_attn = {}
        for module_name, module in self.named_modules():
            if isinstance(module, MuseSpark1xAttention) and module.rows_wanted:
                row_attn[f"{module_name}.qkv_proj.weight"] = module
                row_attn[f"{module_name}.o_proj.weight"] = module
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
                if candidate in row_attn:
                    row_attn[candidate].keep_rows(shard_id, loaded_weight)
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
                self._copy_expert_stack(param, loaded_weight, name)
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
                if name in row_attn:
                    row_attn[name].keep_rows("o", loaded_weight)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        self.post_load_weights()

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
        freed = sum(m.alias_rows() for m in self.modules() if isinstance(m, MuseSpark1xAttention))
        logger.info("Muse Spark row attention: o_proj views the whole copy, %d shard bytes freed", freed)
        bind_fused_verify_attention(
            module
            for module in self.modules()
            if isinstance(module, MuseSpark1xAttention)
        )
        # Must follow precompute_effective_weight: the finalize op binds the weight.
        for module in self.modules():
            if (
                isinstance(module, MuseSpark1xMoE)
                and not module.nvfp4_checkpoint
                and not self.int4_checkpoint
            ):
                module.experts.prepare_trtllm_weights(module.experts.post_expert_norm)
        bind_fused_moe_layers(
            (module.experts, module.pre_expert_norm)
            for module in self.modules()
            if isinstance(module, MuseSpark1xMoE) and module.nvfp4_checkpoint
        )
        self.expert_placement = build_expert_placement(
            module for module in self.modules() if isinstance(module, MuseSpark1xMoE)
        )


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
