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
    all_gather,
    gemm_ag_supported,
    large_projection_gather_supported,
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
from sglang.srt.configs.muse_spark import (
    MuseSparkTextConfig,
    should_skip_weight_loading,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states
from sglang.srt.layers.communication.expert_offload import LoanPlan
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    gemm_ag,
    gemm_local,
    reserve_projection_workspace,
)
from sglang.srt.layers.communication.peer_maps import peer_access
from sglang.srt.layers.communication.sp_gathered_weight import SPGatheredWeights
from sglang.srt.layers.communication.sp_row_exchange import RowExchangeUnavailable, SPRowExchange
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
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.quantization.marlin_utils_fp4 import fp4_kperm_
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
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_forward_context,
    get_token_to_kv_pool,
    has_forward_context,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_forward, get_memory, get_parallel, get_schedule
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import add_prefix, is_cpu, use_intel_amx_backend
from sglang.srt.utils.common import ceil_align, get_device_capability, is_cuda

_is_cpu = is_cpu()

logger = logging.getLogger(__name__)

# FusedMoE shard ids that expert weight loaders expect per checkpoint projection.
_EXPERT_SHARD_IDS = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_SP_FUSED_MATMUL_MIN_TOKENS = 4096
_SP_IPC_GATHER_MAX_TOKENS = 4096
_SP_GATHERED_O_PROJ_MIN_TOKENS = 4096
_TAIL_ROWS = 2048
_SP_LATE_PROJ_MAX_ROWS = 512


def _logit_read_rows(fb, device):
    if fb.is_prefill_only and (fb.token_indices_to_pool is not None or fb.multi_item_delimiter_indices is not None):
        return None
    lens, starts = fb.extend_seq_lens_cpu, fb.extend_logprob_start_lens_cpu
    ends = torch.tensor(lens).cumsum(0).tolist()
    if fb.return_logprob and any(n > s for n, s in zip(lens, starts)):
        return torch.cat([torch.arange(e - n + min(s, n - 1), e) for e, n, s in zip(ends, lens, starts)]).to(device)
    tails = list(range(ends[-1] - fb.mix_tail_rows, ends[-1]))
    return torch.tensor([e - 1 for e in ends[:len(ends) - fb.mix_tails]] + tails, device=device)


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


class MuseSpark1xEmbedding(VocabParallelEmbedding):
    def forward(self, input_):
        try:
            batch = get_forward_batch()
            sp = self.tp_size > 1 and len(input_) == len(batch.input_ids)
            sp = sp and layernorm_sp.runs_sp(batch.forward_mode, len(batch.input_ids))
        except RuntimeError:
            sp = False
        if not sp:
            return super().forward(input_)
        n, rank = input_.shape[0], get_parallel().tp_group.rank_in_group
        rows = -(-n // self.tp_size)
        partial = self._embed_local_shard(F.pad(input_, (0, rows * self.tp_size - n)))
        out = batch.input_embeds
        if out is None or out.shape != partial.shape:
            out = torch.empty_like(partial)
        y, y.sp_rows = out[:n], out[rank * rows : (rank + 1) * rows]
        layernorm_sp.sp_reduce_scatter(y.sp_rows, partial)
        return y


class _EmbedNorm(MuseSpark1xRMSNorm):
    def forward(self, x):
        if not hasattr(x, "sp_rows"):
            return super().forward(x)
        x.sp_rows.copy_(super().forward(x.sp_rows))
        return x


def _moe_real_rows():
    from sglang.srt.layers.moe.utils import is_moe_input_scattered_across_dp_ranks

    if not has_forward_context() or is_moe_input_scattered_across_dp_ranks():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    bound = get_bound and get_bound()
    return bound.reshape(1) if bound is not None else None


@functools.lru_cache(maxsize=1)
def _split_bf16_router_supported() -> bool:
    return is_cuda() and get_device_capability()[0] == 9


def _use_split_bf16_router(num_tokens: int) -> bool:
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
        self._split2_hi_lo = None
        self._split2_key = None

    @torch.no_grad()
    def _build_split2(self) -> None:
        w = self.weight.data
        key = (w.data_ptr(), w.shape, w._version)
        if self._split2_key == key:
            return
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        self._split2_hi_lo = torch.cat([hi, lo])
        self._split2_key = key

    def forward_split2(self, hidden_states: torch.Tensor, hi_lo=None, *, halves: bool = False) -> torch.Tensor:
        self._build_split2()
        x = hidden_states.to(torch.bfloat16)
        hi_lo = torch.mm(x, self._split2_hi_lo.t(), out_dtype=torch.float32) if hi_lo is None else hi_lo
        num_experts = hi_lo.shape[1] // 2
        return hi_lo if halves else hi_lo[:, :num_experts] + hi_lo[:, num_experts:]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Decode-sized FP32 logits: one CuTe GEMV instead of cuBLAS split-K + reduce.
        if router_gemv_cute_eligible(hidden_states, self.weight):
            return router_gemv_cute(hidden_states, self.weight)
        return F.linear(hidden_states, self.weight)


_SWA_LOC = []


def _swa_loc_once(pool, cache_loc):
    if not (_SWA_LOC and _SWA_LOC[0] is pool and _SWA_LOC[1] is cache_loc):
        _SWA_LOC[:] = [pool, cache_loc, pool.translate_loc_from_full_to_swa(cache_loc)]
    return _SWA_LOC[2]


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
                token_tiles=not get_exec().deterministic.enable_deterministic_inference,
            )
            if self.use_qk_norm
            else None
        )
        self.sp_gathered_o_proj: Optional[SPGatheredWeights] = None

    def _fused_kv_store(
        self, forward_batch: ForwardBatch
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        # Unified pools interleave layers in each token row. Reuse the prefill
        # path, whose attention-backend cache writer supports these strides.
        if get_memory().enable_unified_memory:
            return None
        backend = get_attn_backend()
        pool = get_token_to_kv_pool()
        mode = forward_batch.forward_mode
        prefill = mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        if not (
            self.attn.k_scale is None
            and self.attn.v_scale is None
            and forward_batch.dcp_kv_mask is None
            and (
                mode.is_decode() or mode.is_target_verify() or prefill
            )
            and not is_cp_active(forward_batch)
        ):
            return None
        if isinstance(backend, TRTLLMHAAttnBackend):
            if prefill or not (
                backend.data_type in (torch.bfloat16, torch.float8_e4m3fn) and pool.dtype == backend.data_type
                and (pool.dtype == torch.bfloat16 or not backend.is_xqa_impl)):
                return None
            cache_loc = backend._get_layer_cache_loc(self.attn, forward_batch)
        elif isinstance(backend, FlashAttentionBackend):
            if not (
                is_cuda() and backend.fa_impl_ver == 3 and not backend.use_mla and not backend.kv_cache_is_mxfp8
                and backend.kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
                and pool.dtype == backend.kv_cache_dtype and not backend.fa_skip_kv_cache):
                return None
            cache_loc = forward_batch.out_cache_loc
            if isinstance(pool, SWAKVPool) and pool.layers_mapping[self.layer_idx][1]:
                swa_loc = _swa_loc_once(pool, cache_loc) if prefill else backend.forward_metadata.swa_out_cache_loc
                if swa_loc is None:
                    return None
                cache_loc = swa_loc[: cache_loc.shape[0]]
        else:
            return None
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
        gathered = self.sp_gathered_o_proj
        if gathered is not None and gathered.active:
            gathered.join()
        fold = [o_gate, self.norm_eps]
        kw = {"o_norm_gate": fold} if forward_batch.forward_mode.is_target_verify() and isinstance(
            b := get_attn_backend(), FlashAttentionBackend) and b.use_gqa_decode_fp8 else {}
        output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None, **kw)
        if fold:
            output = self._fused_o_norm_gate(output, o_gate)
        if get_forward().sp_active and getattr(self.attn, "logit_rows_only", False) and gathered is not None:
            tp = get_parallel().attn_tp_size
            return (F.pad(output, (0, 0, 0, -output.shape[0] % tp)).view(-1, tp * output.shape[1]),)
        if gathered is not None and gathered.active:
            return self._gathered_o_proj(gathered, output)
        view = layernorm_sp.ar_pull_view(
            get_parallel().attn_tp_group, (output.shape[0], self.hidden_size), output.dtype, forward_batch, self.o_proj)
        output, _ = self.o_proj(output) if view is None else self.o_proj(output, output_tensor=view)
        return output

    def _gathered_o_proj(self, gathered, attn_out: torch.Tensor) -> torch.Tensor:
        num_tokens = attn_out.shape[0]
        padded = ceil_align(num_tokens, get_parallel().attn_tp_size)
        if padded != num_tokens:
            attn_out = F.pad(attn_out, (0, 0, 0, padded - num_tokens))
        return gathered.matmul(self.layer_idx, attn_out.contiguous())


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
            and large_projection_gather_supported(torch.cuda.current_device())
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
        self.verify_route_mask: Optional[torch.Tensor] = None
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
                routed_layer=not self.use_megamoe and self.pre_expert_proj is not None,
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
        self.sp_gathered_o_proj: Optional[SPGatheredWeights] = None
        self.sp_expert_exchange: Optional[SPRowExchange] = None
        self.expert_owner: Optional[torch.Tensor] = None
        self.sp_route_exchange: Optional[SPRowExchange] = None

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

    @torch.no_grad()
    def request_fp4_kperm(self):
        experts = self.experts
        if (
            isinstance(experts, MuseSpark1xFp4Experts) and experts.use_marlin and not self.use_megamoe
            and self.pre_expert_proj is not None and experts.routed_kernels_take_every_batch()):
            fp4_kperm_(self.pre_expert_proj.weight.data)
            fp4_kperm_(self.pre_expert_norm.weight.data)
            experts.fp4_kperm = True

    def _side_stream(self) -> torch.cuda.Stream:
        if self.side_stream is None:
            self.side_stream = torch.cuda.Stream()
        return self.side_stream

    def _experts_skip_pad_ids(self):
        experts = self.experts
        return (isinstance(experts, MuseSpark1xFp4Experts) and experts.use_marlin) or (
            isinstance(experts, MuseSpark1xBf16Experts) and experts.use_triton)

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
        route_mask = self.verify_route_mask
        if route_mask is not None and not (
            forward_batch is not None and forward_batch.forward_mode.is_target_verify()
            and hidden_states.shape[0] <= route_mask.numel()):
            route_mask = None
        out = None
        if ar_workspace is None and self.tp_size > 1 and self.moe_tp_size == 1:
            shape = (hidden_states.shape[0], self.expert_hidden_size)
            out = layernorm_sp.ar_pull_view(get_parallel().tp_group, shape, hidden_states.dtype, forward_batch)
        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            route_mask=route_mask, out=out,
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
                    local, self._post_pushed = gemm_local(comm, output, self.post_expert_proj.weight)
                    return local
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
        route_mask: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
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
        prepared_input = hi_lo = local = None
        swap = late_proj = False
        use_side_stream = not _is_cpu and torch.cuda.is_available()
        main_stream = torch.cuda.current_stream() if use_side_stream else None
        side_stream = self._side_stream() if use_side_stream else None
        if use_side_stream:
            side_stream.wait_stream(main_stream)
        routes_out = None
        if sp_active and use_side_stream and self.sp_route_exchange is not None and isinstance(
            self.experts, MuseSpark1xFp4Experts):
            n = get_parallel().tp_group.world_size * hidden_states.shape[0]
            routes_out = torch.empty((2, n, self.top_k), dtype=torch.int32, device=hidden_states.device)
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
                and large_projection_gather_supported(hidden_states.device)
                and gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)
            ):
                if use_split2 and use_side_stream:
                    from sglang.srt.layers.quantization.unquant import decode_gemm
                    self.gate._build_split2()
                    n = self.pre_expert_proj.weight.shape[0] // comm.world_size
                    w = self.pre_expert_proj.weight[comm.rank * n : (comm.rank + 1) * n]
                    local, hi_lo = decode_gemm(hidden_states, w, self.gate._split2_hi_lo, push=comm) or (None, None)
                    side_stream.wait_stream(main_stream)
                # The router's chain is the experts' long pole. It stays on main, a PDL chain whose first kernel
                # starts up under main's last one (the split GEMM, or what precedes the router GEMV), and the
                # projection's rest, which has the slack, takes the side stream: the gather and the norm, and at
                # the GEMV's rows the projection GEMM too. Only where Marlin takes the normalized input and the
                # norm runs its JIT kernel into a buffer of main's (torch's norm would allocate on that stream).
                norm, rows, width = self.pre_expert_norm, len(hidden_states), self.pre_expert_proj.weight.shape[0]
                swap = (
                    (local is not None or rows <= ROUTER_GEMM_MAX_TOKENS and _split_bf16_router_supported())
                    and self.nvfp4_checkpoint and isinstance(self.experts, MuseSpark1xFp4Experts)
                    and self.experts.use_marlin and norm is not None and rows * width <= norm._jit_max_numel)
                if swap:
                    expert_input = hidden_states.new_empty(rows, width)
                    normed = torch.empty_like(expert_input)
                elif local is None:
                    expert_input = gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
                else:
                    expert_input = all_gather(comm, local, local.new_empty(rows, width), pushed=True)
            elif sp_active and use_side_stream and len(hidden_states) <= _SP_LATE_PROJ_MAX_ROWS:
                late_proj = True
            else:
                expert_input = bf16_gemm_dispatch(
                    hidden_states, self.pre_expert_proj.weight, None
                )
        pre_expert_norm = None if swap else self.pre_expert_norm
        if prepare_early:
            prepared_input = self.experts.prepare_input(
                expert_input, pre_expert_norm
            )
        elif (
            self.nvfp4_checkpoint and isinstance(self.experts, MuseSpark1xFp4Experts) and self.experts.use_marlin
            and pre_expert_norm is not None and not sp_active):
            expert_input = pre_expert_norm(expert_input)
            pre_expert_norm = None
        with (
            torch.cuda.stream(main_stream if swap else side_stream)
            if use_side_stream
            else contextlib.nullcontext()
        ):
            fold = use_split2 and (not sp_active or self.sp_dispatcher is None)
            router_logits = (
                self.gate.forward_split2(hidden_states, hi_lo, halves=fold)
                if use_split2
                else self.gate(router_input)
            )
            if late_proj:
                logits_ready = torch.cuda.Event()
                logits_ready.record()
            routing_op = self._routing_op()
            routing_op.halves = fold
            routing_op.set_num_valid_tokens(
                _moe_real_rows() if not sp_active and self._experts_skip_pad_ids() else None)
            routing_op.row_mask = route_mask
            topk_scores, topk_ids, packed_topk_ids = routing_op(
                None, router_logits, self.top_k, True, want_packed=True
            )
            route_plan = (
                self.experts.plan_swapab_routes(topk_ids) if use_side_stream and self.nvfp4_checkpoint and not sp_active
                and isinstance(self.experts, MuseSpark1xFp4Experts) else None)
            sp_routes = routed = None
            if routes_out is not None:
                routed = torch.cuda.Event()
                routed.record()
                ids, scores = self._gather_routes(get_parallel().tp_group, topk_ids, topk_scores, out=routes_out)
                o_proj = self.sp_gathered_o_proj
                times = self.sp_route_exchange.times if o_proj is not None and o_proj.active else None
                loan = self.experts.plan_loans(ids, times) if self.experts.plans_loans_for(ids.numel()) else None
                planned = torch.cuda.Event()
                planned.record()
                sp_routes = ids, scores, loan, planned
        if swap:
            with torch.cuda.stream(side_stream):
                if local is None:
                    gemm_ag(comm, hidden_states, self.pre_expert_proj.weight, out=expert_input)
                else:
                    all_gather(comm, local, expert_input, pushed=True)
                normed = norm(expert_input, out=normed)
        if late_proj:
            main_stream.wait_event(logits_ready)
            expert_input = bf16_gemm_dispatch(hidden_states, self.pre_expert_proj.weight, None)
        if sp_routes is not None:
            main_stream.wait_event(routed)
        elif use_side_stream:
            main_stream.wait_stream(side_stream)
        if swap:
            expert_input = normed
        if use_side_stream and not torch.cuda.is_current_stream_capturing():
            cross_stream_tensors = (
                (router_logits, topk_scores, topk_ids)
                if getattr(get_forward(), "sp_active", False)
                else (topk_scores, topk_ids, packed_topk_ids)
            )
            if route_plan is not None:
                cross_stream_tensors += (*route_plan[0], route_plan[1])
            if sp_routes is not None:
                cross_stream_tensors = (topk_ids,) if get_global_experts_capturer() is not None else ()
                if loan is not None:
                    cross_stream_tensors += (loan.local_map, loan.dest, loan.stage_src)
            if swap:
                cross_stream_tensors = (expert_input,)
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
            capturer.capture(layer_id=self.layer_idx, topk_indices=capture_topk_ids)
        if route_mask is not None:
            packed_topk_ids = None
        if getattr(get_forward(), "sp_active", False):
            mask, tp = getattr(self, "logit_row_mask", None), get_parallel().tp_group
            if (mask is not None and getattr(self.experts, "use_triton", 0) and self.sp_dispatcher is None
                    and mask.numel() >= tp.world_size * len(topk_ids)):
                mask = mask.narrow(0, tp.rank_in_group * len(topk_ids), len(topk_ids))
                topk_ids = topk_ids.masked_fill(~mask.unsqueeze(1), -1)
            return self._forward_sp_experts(
                expert_input, topk_scores, topk_ids, router_logits, routes=sp_routes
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
                out=out, **({"route_plan": route_plan} if route_plan is not None else {}),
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
        routes=None,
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
            return self._forward_gathered_sp_experts(
                expert_input, topk_scores, topk_ids, routes=routes
            )
        dispatch_output = self.sp_dispatcher.dispatch(
            expert_input, StandardTopKOutput(topk_scores, topk_ids, router_logits)
        )
        combine_input = self.experts.forward_dispatched(
            dispatch_output, self.experts.post_expert_norm
        )
        return self.sp_dispatcher.combine(combine_input)

    def _forward_gathered_sp_experts(
        self, expert_input: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor, routes=None
    ) -> torch.Tensor:
        if not isinstance(self.experts, (MuseSpark1xFp4Experts, MuseSpark1xBf16Experts)):
            raise RuntimeError("experts")
        tp_group = get_parallel().tp_group
        if routes is None:
            gathered_ids, gathered_scores = self._gather_routes(tp_group, topk_ids, topk_scores)
            plan = None
            if isinstance(self.experts, MuseSpark1xFp4Experts) and self.experts.plans_loans_for(gathered_ids.numel()):
                plan = self.experts.plan_loans(gathered_ids)
        else:
            gathered_ids, gathered_scores, plan, planned = routes
            torch.cuda.current_stream().wait_event(planned)
        expert_input = expert_input.contiguous()
        num_tokens, top_k = gathered_ids.shape
        exchange = self.sp_expert_exchange
        if exchange is not None and not exchange.accepts(
            rows=expert_input.shape[0], width=expert_input.shape[1], dtype=expert_input.dtype, top_k=top_k):
            exchange = None
        if plan is not None and (
                exchange is None or exchange.route_targets(batch_rows=num_tokens, top_k=top_k) is None):
            plan = None
        arrived = None
        if exchange is not None:
            dest = self.expert_owner if plan is None else plan.dest
            side_stream = self._side_stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                gathered_input = exchange.dispatch(expert_input, ids=gathered_ids, dest=dest)
                arrived = torch.cuda.Event()
                arrived.record()
        else:
            gathered_input = expert_input.new_empty((num_tokens, expert_input.shape[1]))
            tp_group.all_gather_into_tensor(gathered_input, expert_input)
        start = self._start_experts(plan, arrived)
        if exchange is not None and isinstance(self.experts, MuseSpark1xFp4Experts):
            shard = self._scatter_sp_experts(exchange, gathered_input, gathered_scores, gathered_ids, start)
            if shard is not None:
                return shard
        output = self.experts(gathered_input, gathered_scores, gathered_ids, self.experts.post_expert_norm, **start)
        if exchange is not None:
            return exchange.combine(output, ids=gathered_ids, dest=dest)
        shard = output.new_empty((expert_input.shape[0], output.shape[1]))
        layernorm_sp.sp_reduce_scatter(shard, output.contiguous())
        return shard

    def _scatter_sp_experts(
        self, exchange, gathered_input: torch.Tensor, gathered_scores: torch.Tensor, gathered_ids: torch.Tensor,
        start: dict) -> Optional[torch.Tensor]:
        targets = exchange.route_targets(batch_rows=gathered_ids.shape[0], top_k=gathered_ids.shape[1])
        norm = (
            self.experts.scatter_routes(
                gathered_input, gathered_ids, self.experts.post_expert_norm, scatter=targets, **start
            ) if targets is not None else None)
        if norm is None:
            return None
        weight, eps, weight_first = norm
        return exchange.finish_routes(gathered_scores, norm_weight=weight, eps=eps, weight_first=weight_first)

    def _gather_routes(
        self, tp_group, topk_ids: torch.Tensor, topk_scores: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        top_k = topk_ids.shape[1]
        routes = torch.cat((topk_ids.to(torch.int32), topk_scores.float().view(torch.int32)), dim=1)
        exchange = self.sp_route_exchange
        if exchange is not None and exchange.accepts(rows=routes.shape[0], width=routes.shape[1], dtype=routes.dtype):
            gathered_routes = exchange.all_gather(routes)
        else:
            gathered_routes = routes.new_empty((routes.shape[0] * tp_group.world_size, 2 * top_k))
            tp_group.all_gather_into_tensor(gathered_routes, routes)
        split = gathered_routes.view(-1, 2, top_k).transpose(0, 1)
        split = split.contiguous() if out is None else out.copy_(split)
        return split[0], split[1].view(torch.float32)

    def _start_experts(self, plan: Optional[LoanPlan], arrived: Optional[torch.cuda.Event] = None) -> dict:
        kwargs = {}
        input_ready = arrived
        if isinstance(self.experts, MuseSpark1xFp4Experts):
            if plan is not None:
                kwargs["loan"] = plan
            if not _is_cpu and input_ready is None:
                input_ready = torch.cuda.Event()
                input_ready.record()
            if input_ready is not None:
                kwargs["input_ready"] = input_ready
        elif arrived is not None:
            torch.cuda.current_stream().wait_event(arrived)
        self._start_next_o_proj_weight(input_ready)
        return kwargs

    def _start_next_o_proj_weight(self, input_ready: Optional[torch.cuda.Event]) -> None:
        gathered = self.sp_gathered_o_proj
        if gathered is None or not gathered.active or self.layer_idx + 1 >= gathered.num_linears:
            return
        gathered.start(self.layer_idx + 1, after=input_ready)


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
        if isinstance(attn_output, tuple):
            return (stream, *attn_output), None
        return self.finish(stream, attn_output, forward_batch)

    def finish(self, stream, attn_output, forward_batch):
        router_dtype = self._router_dtype
        if router_dtype is not None and _use_split_bf16_router(attn_output.shape[0]):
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
                pushed=self.mlp.__dict__.pop("_post_pushed", False),
            )
            return stream, next_attn_input
        if self._fused_ffn_boundary is None:
            return self.post_feedforward_residual_gate(
                stream, self.post_feedforward_layernorm(ffn_output)
            ), None
        boundary = self._fused_ffn_boundary
        slot = layernorm_sp.sp_fused_input_slot(self.self_attn.qkv_proj, ffn_output, boundary)
        next_attn_input, stream, _ = (boundary.forward_jit if slot else boundary)(
            stream, ffn_output, branch_dtype=self.operator_dtype, **slot
        )
        return stream, next_attn_input

    def self_attn_input_norm(self, stream: torch.Tensor) -> torch.Tensor:
        n = self.input_layernorm
        w = n._get_effective_weight()
        if w.dtype == torch.bfloat16 and _split_bf16_router_supported():
            return F.rms_norm(stream, (n.hidden_size,), w.float(), n.eps).to(self.operator_dtype)
        return n(stream).to(self.operator_dtype)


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
        self.embed_tokens = MuseSpark1xEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
            **get_embedding_tp_kwargs(),
        )
        self.embed_norm = _EmbedNorm(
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
        self._sp_gathered_o_proj: Optional[SPGatheredWeights] = None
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
                    if not getattr(moe_layer.experts, "use_marlin", False):
                        moe_layer.set_finalize_ar_workspace(self._finalize_ar_workspace)
        if layernorm_sp.layernorm_sp_enabled():
            # Scope CUTLASS collectives to Muse; leave the generic Qwen SP
            # path unchanged. Decode never calls the SP participant hooks.
            use_cutlass = is_cuda() and torch.cuda.get_device_capability()[0] == 10
            for layer in self.layers:
                linears = [layer.self_attn.qkv_proj, layer.self_attn.o_proj]
                if not layer.is_moe_layer:
                    linears.extend([layer.mlp.gate_up_proj, layer.mlp.down_proj])
                for linear in linears:
                    linear._sp_use_cutlass = use_cutlass
                    if not use_cutlass:
                        linear._sp_fused_min_tokens = _SP_FUSED_MATMUL_MIN_TOKENS
            moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
            marlin_experts = any(
                isinstance(moe.experts, MuseSpark1xFp4Experts) and moe.experts.use_marlin for moe in moe_layers)
            if (
                moe_layers and not marlin_experts
                and not getattr(get_parallel(), "enable_megamoe_for_layernorm_sp", False)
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
        self.layers[-1].bind_next_pre_attn_norm(self.norm)
        # Layer indices whose output residual stream feeds the DFLASH draft context.
        self.layers_to_capture: List[int] = []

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
        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode, len(forward_batch.input_ids))
        get_forward().set("sp_active", sp_active)
        gathered = self._sp_gathered_o_proj
        if gathered is not None:
            gathered.active = sp_active and hidden_states.shape[0] >= _SP_GATHERED_O_PROJ_MIN_TOKENS
        if sp_active:
            hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        if gathered is not None and gathered.active:
            gathered.start(0)
        stream = hidden_states.to(self.residual_dtype)
        attn_input = self.layers[0].self_attn_input_norm(stream)
        aux_hidden_states = []
        verify = forward_batch.forward_mode.is_target_verify()
        _SWA_LOC.clear()
        for layer_idx, layer in enumerate(self.layers):
            stream, attn_input = layer(positions, stream, attn_input, forward_batch)
            if layer_idx in self.layers_to_capture:
                # Draft context projection reads operator dtype, not residual_dtype.
                aux_hidden_states.append(stream if verify else stream.to(self.operator_dtype))
        if verify:
            aux_hidden_states = [tap.to(self.operator_dtype) for tap in aux_hidden_states]
        if isinstance(stream, tuple):
            return (stream, aux_hidden_states) if aux_hidden_states else stream
        norm_input = stream.to(self.operator_dtype)
        hidden_states = self.norm(norm_input).to(self.operator_dtype)
        last = self.layers[-1].self_attn
        if (
            not sp_active and layernorm_sp.runs_sp(forward_batch.forward_mode) and gathered is not None
            and getattr(last.attn, "logit_rows_only", False)):
            width = get_parallel().attn_tp_size * last.q_size
            hidden_states = (hidden_states, hidden_states.new_empty((hidden_states.shape[0], width)))
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def finish_last_layer(self, stream, attn, forward_batch):
        layer, r = self.layers[-1], stream.shape[0]
        attn, rows = attn.view(r * get_parallel().attn_tp_size, -1), layer.self_attn.attn.logit_rows
        mode = forward_batch.capture_hidden_mode
        if rows is None and (self.layers_to_capture or mode is None or not mode.is_full()):
            rows = _logit_read_rows(forward_batch, attn.device)
        get_forward().set("sp_active", rows is None)
        if rows is None:
            return self._finish_rows(layer, stream, attn, None, forward_batch), None
        out = None
        for part in rows.split(_TAIL_ROWS):
            h = self._finish_rows(layer, stream, attn, part, forward_batch)
            if out is None:
                out = h.new_empty((sum(forward_batch.extend_seq_lens_cpu), h.shape[1]))
            out.index_copy_(0, part, h)
        return out, rows

    def _finish_rows(self, layer, stream, attn, rows, forward_batch):
        tp, r, sa = get_parallel().tp_group, stream.shape[0], layer.self_attn
        if rows is not None:
            local = rows - tp.rank_in_group * r
            stream = torch.where(((local >= 0) & (local < r))[:, None], stream[local.clamp(0, r - 1)], 0)
            torch.distributed.all_reduce(stream.view(torch.int32), group=tp.device_group)
            attn = attn[rows]
        g = sa.sp_gathered_o_proj if r * tp.world_size >= _SP_GATHERED_O_PROJ_MIN_TOKENS else None
        if g is None:
            out = sa.o_proj(attn)[0]
        elif rows is None:
            out = sa._gathered_o_proj(g, attn)
        else:
            heads = attn.new_empty((tp.world_size, *attn.shape))
            tp.all_gather_into_tensor(heads, attn.contiguous())
            if g._buffered != sa.layer_idx:
                g.start(sa.layer_idx)
            g.join()
            out = torch.mm(heads.transpose(0, 1).reshape(attn.shape[0], -1), g._full.t())
        stream, _ = layer.finish(stream, out, forward_batch)
        return self.norm(stream.to(self.operator_dtype)).to(self.operator_dtype)

    def enable_sp_ipc(self) -> None:
        from sglang.srt.runtime_context import get_exec, get_lora, max_prefill_buffer_tokens

        parallel = get_parallel()
        if not (
            layernorm_sp.layernorm_sp_enabled() and is_cuda() and torch.cuda.get_device_capability()[0] == 9
            and parallel.tp_size > 1 and parallel.attn_tp_size == parallel.tp_size and not is_dp_attention_enabled()):
            return
        device = torch.device("cuda", torch.cuda.current_device())
        if not peer_access(cpu_group=parallel.tp_group.cpu_group, device=device, user="SP IPC"):
            return
        linears = [layer.self_attn.o_proj for layer in self.layers]
        max_tokens = max_prefill_buffer_tokens()
        if not (get_exec().deterministic.enable_deterministic_inference or get_lora().enable_lora) and all(
            linear.weight.dtype == torch.bfloat16 for linear in linears):
            self._enable_sp_gathered_o_proj(linears, max_tokens)
        self._enable_sp_attention_exchange(device=device)
        self._enable_sp_expert_exchange(device=device, max_tokens=max_tokens)

    def _enable_sp_gathered_o_proj(self, linears: List[nn.Module], max_tokens: int) -> None:
        tp = get_parallel().tp_size
        try:
            gathered = SPGatheredWeights(
                linears, group=get_parallel().tp_group, max_rows=ceil_align(max_tokens, tp) // tp)
        except RowExchangeUnavailable as e:
            logger.warning("SP gathered o_proj off: %s", e)
            return
        self._sp_gathered_o_proj = gathered
        for layer in self.layers:
            layer.self_attn.sp_gathered_o_proj = gathered
            if isinstance(layer.mlp, MuseSpark1xMoE):
                layer.mlp.sp_gathered_o_proj = gathered

    @staticmethod
    def _row_exchange(tokens: int, **kwargs) -> SPRowExchange:
        parallel = get_parallel()
        return SPRowExchange(
            group=parallel.tp_group, max_rows=ceil_align(tokens, parallel.tp_size) // parallel.tp_size, **kwargs)

    def _enable_sp_attention_exchange(self, *, device: torch.device) -> None:
        attns = [layer.self_attn for layer in self.layers]
        width = attns[0].qkv_proj.input_size
        if not all(a.qkv_proj.input_size == width and a.o_proj.output_size == width for a in attns):
            return
        common = dict(width=width, dtype=self.operator_dtype, device=device)
        try:
            gather = self._row_exchange(_SP_IPC_GATHER_MAX_TOKENS, **common, gather=True, reduce=False)
            reduce = self._row_exchange(_SP_FUSED_MATMUL_MIN_TOKENS, **common, gather=False, reduce=True)
        except RowExchangeUnavailable as e:
            logger.warning("SP attention row exchange off: %s", e)
            return
        for attn in attns:
            attn.qkv_proj._sp_row_exchange = gather
            attn.o_proj._sp_row_exchange = reduce

    def _enable_sp_expert_exchange(self, *, device: torch.device, max_tokens: int) -> None:
        parallel = get_parallel()
        moes = [layer.mlp for layer in self.layers if isinstance(layer.mlp, MuseSpark1xMoE)]
        rank = parallel.tp_group.rank_in_group
        if not (
            moes and parallel.moe_tp_size == 1 and parallel.moe_ep_size == parallel.tp_size
            and all(
                moe.sp_dispatcher is None and not moe.use_megamoe and moe.ep_rank == rank
                and moe.expert_hidden_size == moes[0].expert_hidden_size and moe.top_k == moes[0].top_k for moe in moes
            )):
            return
        try:
            exchange = self._row_exchange(
                max_tokens, width=moes[0].expert_hidden_size, dtype=self.operator_dtype, device=device, reduce=True)
            o_proj = self._sp_gathered_o_proj
            routes = self._row_exchange(
                max_tokens, width=2 * moes[0].top_k, dtype=torch.int32, device=device, reduce=False,
                opened=None if o_proj is None else o_proj.rows_end)
        except RowExchangeUnavailable as e:
            logger.warning("SP expert exchange off: %s", e)
            return
        for moe in moes:
            moe.sp_expert_exchange = exchange
            moe.sp_route_exchange = routes
            moe.expert_owner = torch.arange(moe.num_experts, dtype=torch.int32, device=device) // moe.num_local_experts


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
    supports_verify_route_mask = True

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
        self._dflash_context_projection = None
        self._derived_weight_cache_error = "Muse Spark: online weight updates would leave its load-derived weights stale."

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        self.model.language_model.layers[-1].self_attn.attn.logit_rows = None
        hidden_states = self.model(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        if aux_hidden_states is not None and layernorm_sp.runs_sp(
            forward_batch.forward_mode, len(forward_batch.input_ids)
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
            if self._dflash_context_projection is not None:
                aux_hidden_states = self._dflash_context_projection(aux_hidden_states)
            aux_hidden_states = layernorm_sp.sp_exit_gather(
                aux_hidden_states, num_tokens=num_tokens
            )
        if isinstance(hidden_states, tuple):
            lm = self.model.language_model
            if not layernorm_sp.runs_sp(forward_batch.forward_mode, len(forward_batch.input_ids)):
                hidden_states = hidden_states[0].to(lm.operator_dtype)
            else:
                hidden_states, rows = lm.finish_last_layer(*hidden_states, forward_batch)
                if rows is not None:
                    return self.logits_processor(None, hidden_states, self.lm_head, forward_batch, aux_hidden_states)
        # Omni prefill calls the language model with materialized embeddings and
        # ``input_ids=None``. The generic logits processor cannot infer the full
        # token count in that form, so close the SP region here using the
        # replicated embedding length before it indexes last-token positions.
        if (
            input_ids is None
            and input_embeds is not None
            and layernorm_sp.runs_sp(forward_batch.forward_mode, len(forward_batch.input_ids))
        ):
            hidden_states = layernorm_sp.sp_exit_gather(
                hidden_states, num_tokens=input_embeds.shape[0]
            )
            get_forward().set("sp_active", False)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_context_projection(self, project) -> None:
        self._dflash_context_projection = project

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
        last = self.model.language_model.layers[-1]
        attn, moe = last.self_attn.attn, last.mlp
        feats = get_exec().features
        attn.logit_rows_only = (
            num_layers - 1 not in layer_ids and not feats.enable_return_routed_experts
            and feats.aux_hidden_state_capture is None)
        if attn.logit_rows_only and isinstance(getattr(moe, "experts", None), MuseSpark1xBf16Experts):
            size = max(get_schedule().max_prefill_tokens or 0, get_schedule().chunked_prefill_size or 0)
            attn.logit_row_mask = moe.logit_row_mask = torch.ones(size, dtype=torch.bool, device=moe.experts.down_proj.device)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_layers(self):
        return self.model.language_model.layers

    def make_verify_route_mask(self, *, max_tokens: int, device) -> Optional[torch.Tensor]:
        moes = [layer.mlp for layer in self.get_layers() if layer.is_moe_layer and layer.mlp._experts_skip_pad_ids()]
        if not moes or max_tokens <= 0 or (is_dp_attention_enabled() and get_parallel().attn_dp_size > 1):
            return None
        tokens = min(max_tokens, 2 * moes[0].num_experts // moes[0].top_k)
        mask = torch.zeros((tokens,), dtype=torch.bool, device=device)
        for moe in moes:
            moe.verify_route_mask = mask
        return mask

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
            replicas = getattr(self.get_submodule(name.rsplit(".", 1)[0]), "replica_experts", ())
            if replicas and param.shape[1:] == loaded_weight.shape[1:]:
                if param.shape[0] != local + len(replicas):
                    raise RuntimeError(f"slots {name}: {param.shape[0]}")
                param.data[:local].copy_(loaded_weight.narrow(0, start, local))
                for j, expert in enumerate(replicas):
                    param.data[local + j].copy_(loaded_weight[expert])
                return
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
                self._copy_expert_stack(param, loaded_weight, name)
            else:
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
        if skipped:
            logger.info("Skipped %d non-text or unused checkpoint tensors", skipped)
        self.post_load_weights()

    @torch.no_grad()
    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, MuseSpark1xMoE):
                module.request_fp4_kperm()
                if _split_bf16_router_supported():  # the router copy, before the pair's PDL reads it
                    module.gate._build_split2()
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
        self.model.language_model.enable_sp_ipc()


__all__ = [
    "MuseSparkTextForCausalLM",
    "MuseSparkTextConfig",
]
