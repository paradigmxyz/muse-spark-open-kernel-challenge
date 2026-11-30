"""Muse Spark NVFP4 routed experts on Humming W4A16 (SM80-SM90).

A drop-in for the Marlin W4A16 expert GEMMs with one weight layout for prefill
and decode. Humming reads the checkpoint's e2m1 codes, e4m3 group-16 scales and
FP32 per-expert global scales as stored; activations stay BF16 and the GEMMs
accumulate in FP32. Routing, the SwiGLU, the post-expert norm and the weighted
sum are the Marlin path's, so only the two GEMMs change.
"""

from __future__ import annotations

import json
import math

import torch
from humming.config import GemmType, WeightScale2Type
from humming.kernel.humming import HummingKernel
from humming.layer import HummingMethod
from humming.ops import launch_kernel
from humming.schema import BaseWeightSchema
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark.muse_spark_decode_moe import MuseSparkDecodeMoE

# The checkpoint layout, as Humming's ModelOpt converter names it.
_NVFP4_WEIGHT_CONFIG = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
# FP32 accumulation, as the Marlin path's use_fp32_reduce=True.
_COMPUTE_CONFIG = json.dumps(
    {"use_f16_accum": False, "gemm_type": GemmType.INDEXED.value}
)
# H200 (SM90) tiles for these expert shapes, picked by a CUDA-graph sweep of
# the whole MoE forward on H200: (largest local route count, block_m, block_n,
# block_k). Humming's heuristics are kept between
# _SM90_TILES[-1] and _SM90_LARGE_FROM; one large-M tile is used above.
_SM90_TILES = (
    (12, 8, 128, 256),
    (24, 24, 128, 256),
    (48, 32, 128, 256),
    (96, 24, 256, 128),
    (160, 32, 256, 128),
    (224, 24, 256, 128),
    (320, 32, 256, 128),
)
_SM90_LARGE_FROM, _SM90_LARGE_TILE = 4096, (128, 256, 64)
# Humming's stream-K tile counters per layer, sized as in humming_utils.
_NUM_LOCKS = 1024


class MuseSparkHummingExperts(nn.Module):
    """One layer's routed-expert GEMMs, repacked from NVFP4 for Humming.

    Every kernel the forward can select is compiled, and the stream-K locks
    are allocated, before the first forward, so CUDA graph capture only
    records launches of state that already exists.
    """

    def __init__(
        self,
        *,
        num_local_experts: int,
        global_num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        # Humming's 256-row N and 128-column K tiles, without padding: a padded
        # w13 would put the pad between gate and up for silu_and_mul.
        if hidden_size % 256 != 0 or intermediate_size % 128 != 0:
            raise ValueError(
                "Humming NVFP4 experts need hidden_size % 256 == 0 and "
                f"intermediate_size % 128 == 0, got {hidden_size} and "
                f"{intermediate_size}."
            )
        self.num_local_experts = num_local_experts
        self.global_num_experts = global_num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.params_dtype = params_dtype
        # Filled per sublayer by HummingMethod.prepare_layer_meta.
        self.humming_metas = {}
        # Humming's kernels return the counters to zero; w13 and w2 run in
        # stream order, so they share one buffer, as in humming_utils.
        self.register_buffer(
            "locks", torch.zeros(_NUM_LOCKS, dtype=torch.int32, device=device)
        )
        self._launch_configs: dict[str, torch.Tensor] = {}
        self._block_size_m_table: tuple[tuple[int, int], ...] = ()
        # Built by compile_kernels for small batches on SM90.
        self.decode_moe: MuseSparkDecodeMoE | None = None

    def load_nvfp4(
        self,
        sublayer: str,
        *,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
    ) -> None:
        """Repack one sublayer ("w13" or "w2") from the checkpoint layout.

        ``weight`` is uint8 [E, N, K // 2], ``weight_scale`` e4m3 [E, N, K // 16]
        and ``weight_scale_2`` FP32 [E]. The caller drops its references once
        this returns, so only the repacked copy stays resident.
        """
        if sublayer == "w13":
            shape_n, shape_k = 2 * self.intermediate_size, self.hidden_size
            shape_n_stacks = [self.intermediate_size] * 2
        else:
            shape_n, shape_k = self.hidden_size, self.intermediate_size
            shape_n_stacks = [shape_n]
        weight_schema, tensors = BaseWeightSchema.from_config(
            _NVFP4_WEIGHT_CONFIG
        ).convert_humming(
            tensors={
                "weight": weight,
                "weight_scale": weight_scale,
                "weight_scale_2": weight_scale_2,
            },
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=[shape_k],
            param_dtype=self.params_dtype,
            num_experts=self.num_local_experts,
        )
        # Any finer global scale would be folded into BF16 group scales: more
        # memory than the checkpoint and a rounding the Marlin path lacks.
        if weight_schema.weight_scale_2_type != WeightScale2Type.TENSOR:
            raise ValueError(
                f"Humming {sublayer} needs one NVFP4 global scale per expert, got "
                f"weight_scale_2 of shape {tuple(weight_scale_2.shape)}."
            )
        for name, tensor in tensors.items():
            setattr(
                self,
                f"{sublayer}_{name}",
                nn.Parameter(tensor, requires_grad=False),
            )
        # No input schema: BF16 activations, no activation quantization.
        HummingMethod.prepare_layer_meta(
            layer=self,
            shape_n=shape_n,
            shape_k=shape_k,
            weight_schema=weight_schema,
            num_experts=self.num_local_experts,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            torch_dtype=self.params_dtype,
            sublayer_name=sublayer,
        )
        HummingMethod.transform_humming_layer(self, sublayer_name=sublayer)

    def compile_kernels(self) -> None:
        """Build the launch table of every shape range, compiling on a cache miss."""
        tables = {}
        for sublayer in ("w13", "w2"):
            # The batch-invariant heuristics turn stream-K off. With it on,
            # Humming adds split-K partial sums in BF16 (atomically past three
            # slices), so outputs would vary from run to run.
            tuning_configs = HummingMethod.get_default_tuning_configs(
                layer=self,
                use_batch_invariant=True,
                gemm_type=GemmType.INDEXED,
                sublayer_name=sublayer,
            )
            if torch.cuda.get_device_capability(self.locks.device) == (9, 0):
                tuning_configs = _with_sm90_tiles(tuning_configs)
            self._launch_configs[sublayer] = HummingKernel.prepare_kernels(
                self.humming_metas[sublayer].to_str(),
                _COMPUTE_CONFIG,
                json.dumps(tuning_configs),
            )
            tables[sublayer] = tuple(
                (max_shape_m, config["block_shape"][0])
                for _, max_shape_m, config in tuning_configs
            )
        # w13 and w2 share one moe_align_block_size layout, so both tables must
        # pick the same block_m everywhere; each is constant between its bounds.
        bounds = {max_shape_m for table in tables.values() for max_shape_m, _ in table}
        for shape_m in bounds:
            if _lookup_block_size_m(tables["w13"], shape_m) != _lookup_block_size_m(
                tables["w2"], shape_m
            ):
                raise ValueError(
                    f"Humming w13 and w2 pick different block_m at shape_m {shape_m}."
                )
        self._block_size_m_table = tables["w13"]
        max_tokens = envs.SGLANG_MUSE_SPARK_DECODE_MOE_MAX_TOKENS.get()
        if max_tokens > 0 and MuseSparkDecodeMoE.supported(self):
            self.decode_moe = MuseSparkDecodeMoE(self, max_tokens=max_tokens)

    def prepare_routing(self, local_topk_ids: torch.Tensor) -> dict | None:
        """The aligned routing of ``forward``; None where ``forward`` aligns none.

        Reads only ``local_topk_ids``, so it may run before the expert input exists.
        """
        num_tokens, top_k = local_topk_ids.shape
        if num_tokens == 0 or (
            self.decode_moe is not None and self.decode_moe.handles(num_tokens, top_k)
        ):
            return None
        # Under EP a local expert expects num_slots / global_num_experts routes;
        # the kernel tuning and block_m follow that count, not num_slots.
        num_slots = num_tokens * top_k
        valid_shape_m = max(
            1, math.ceil(num_slots * self.num_local_experts / self.global_num_experts)
        )
        block_size_m = _lookup_block_size_m(self._block_size_m_table, valid_shape_m)
        # Remote slots (-1) are dropped from the sorted layout entirely.
        sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
            topk_ids=local_topk_ids,
            block_size=block_size_m,
            num_experts=self.num_local_experts,
            ignore_invalid_expert=True,
        )
        return {
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_tokens_padded": num_tokens_padded,
            "locks": self.locks,
            "valid_shape_m": valid_shape_m,
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        routing: dict | None = None,
    ) -> torch.Tensor:
        """[M, top_k, hidden] BF16 expert outputs; rows of ``-1`` slots are left unwritten.

        ``routing`` is ``prepare_routing(local_topk_ids)``, or None to align here.
        """
        num_tokens = hidden_states.shape[0]
        top_k = local_topk_ids.shape[1]
        num_slots = num_tokens * top_k
        if num_tokens == 0:
            return hidden_states.new_empty((0, top_k, self.hidden_size))
        hidden_states = hidden_states.contiguous()
        if self.decode_moe is not None and self.decode_moe.handles(num_tokens, top_k):
            return self.decode_moe(hidden_states, local_topk_ids)
        if routing is None:
            routing = self.prepare_routing(local_topk_ids)
        gemm1_n = 2 * self.intermediate_size
        # GEMM1's output is dead once activated, so GEMM2 writes into it, as the
        # Marlin path's cache13.
        cache13 = torch.empty(
            (num_slots * max(gemm1_n, self.hidden_size),),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        gate_up = cache13[: num_slots * gemm1_n].view(num_slots, gemm1_n)
        down = cache13[: num_slots * self.hidden_size].view(num_slots, self.hidden_size)
        activated = torch.empty(
            (num_slots, self.intermediate_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        launch_kernel(
            configs=self._launch_configs["w13"],
            inputs=hidden_states,
            weight=self.w13_weight,
            weight_scale=self.w13_weight_scale,
            weight_scale_2=self.w13_weight_scale_2,
            outputs=gate_up,
            top_k=top_k,
            **routing,
        )
        silu_and_mul(
            gate_up, activated, expert_ids=local_topk_ids.view(-1), expert_step=1
        )
        launch_kernel(
            configs=self._launch_configs["w2"],
            inputs=activated,
            weight=self.w2_weight,
            weight_scale=self.w2_weight_scale,
            weight_scale_2=self.w2_weight_scale_2,
            outputs=down,
            top_k=1,
            **routing,
        )
        return down.view(num_tokens, top_k, self.hidden_size)


def _sm90_tile(block_m: int, block_n: int, block_k: int) -> dict:
    return {
        "block_shape": (block_m, block_n, block_k),
        "warp_shape": (block_m, 32, 64),
        "use_stream_k": False,
        "use_f16_accum": False,
        "num_stages": 4,
    }


def _with_sm90_tiles(default: list) -> list:
    """Humming's [low, high, config] ranges with the measured SM90 tiles at both ends."""
    out, low = [], 0
    for high, *tile in _SM90_TILES:
        out.append([low, high, _sm90_tile(*tile)])
        low = high
    for start, end, config in default:
        if end <= low:
            continue
        if start >= _SM90_LARGE_FROM:
            break
        out.append([max(start, low), min(end, _SM90_LARGE_FROM), config])
        low = min(end, _SM90_LARGE_FROM)
    out.append([low, 1 << 30, _sm90_tile(*_SM90_LARGE_TILE)])
    return out


def _lookup_block_size_m(table: tuple[tuple[int, int], ...], valid_shape_m: int) -> int:
    for max_shape_m, block_size_m in table:
        if valid_shape_m <= max_shape_m:
            return block_size_m
    raise ValueError(f"No Humming tuning range covers shape_m {valid_shape_m}.")


__all__ = ["MuseSparkHummingExperts"]
