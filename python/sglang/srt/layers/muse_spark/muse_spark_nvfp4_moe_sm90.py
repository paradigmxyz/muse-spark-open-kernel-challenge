"""Fused NVFP4 execution for Muse Spark's expert-parallel layers on SM90."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.kernels.ops.moe.muse_spark_nvfp4_moe_sm90 import (
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    MAX_TOKENS_PER_PASS,
    MIN_TILE_ROWS,
    NUM_LOCAL_EXPERTS,
    SMALL_MIN_TILE_ROWS,
    TOP_K,
    load_module,
    muse_spark_nvfp4_moe_sm90,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.distributed.startup_vote import uniform_adoption
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_K_STAGES = 64
_WEIGHT_BLOCK_BYTES = (
    4608  # 4096 code bytes and 512 scale bytes per tile
)
# E4M3 encoding of 1.0.
_ZERO_BLOCK_SCALE = 0x38
_NATIVE_NAMES = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
# Bit positions for each NVFP4 code in the word decoded by convert8.
_CODE_BITS = {
    3: (6, 7, 8, 15),
    7: (22, 23, 24, 31),
    2: (2, 3, 4, 11),
    6: (18, 19, 20, 27),
    1: (28, 29, 30, 5),
    5: (12, 13, 14, 21),
    0: (0, 1, 26, 9),
    4: (16, 17, 10, 25),
}
_SLOT_ORDER = (3, 7, 1, 5, 2, 6, 0, 4)  # word slot (half, hk, b) -> nibble slot


def _gated_row_order(num_rows: int, device: torch.device) -> torch.Tensor:
    nt = torch.arange(num_rows // 128, device=device).view(-1, 1, 1)
    q = torch.arange(8, device=device).view(1, 8, 1)
    lr = torch.arange(16, device=device).view(1, 1, 16)
    half = num_rows // 2
    # Each 16-row group holds 8 gate rows and their 8 matching up rows.
    return torch.where(
        lr < 8, 64 * nt + 8 * q + lr, half + 64 * nt + 8 * q + lr - 8
    ).reshape(-1)


def repack_weights(
    weight: torch.Tensor, scale: torch.Tensor, *, gated: bool, chunk: int = 2
) -> torch.Tensor:
    """Repack NVFP4 weights into a uint8 tensor of shape [E, N // 128, 64, 4608].

    Each 128-by-64 tile stores WGMMA A-fragment codes followed by E4M3 scales.
    """
    num_experts, num_rows, half_k = weight.shape
    if (
        2 * half_k != _K_STAGES * 64
        or num_rows % 128
        or scale.shape
        != (
            num_experts,
            num_rows,
            half_k // 8,
        )
    ):
        raise ValueError(
            f"repack_weights: unsupported shapes {tuple(weight.shape)} / {tuple(scale.shape)}"
        )
    num_blocks = num_rows // 128
    device = weight.device
    order = (
        _gated_row_order(num_rows, device)
        if gated
        else torch.arange(num_rows, device=device)
    )
    out = torch.empty(
        (num_experts, num_blocks, _K_STAGES, _WEIGHT_BLOCK_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    scale_bytes = scale.view(torch.uint8)
    for e0 in range(0, num_experts, chunk):
        e1 = min(num_experts, e0 + chunk)
        n = e1 - e0
        codes = weight[e0:e1].index_select(1, order)
        # Marlin ignores scale signs and flushes subnormals to signed-zero products.
        sc = scale_bytes[e0:e1].index_select(1, order) & 0x7F
        zero_block = sc <= 7
        codes = torch.where(
            zero_block.repeat_interleave(8, dim=-1), codes & 0x88, codes
        )
        sc = sc.masked_fill(zero_block, _ZERO_BLOCK_SCALE)
        out[e0:e1, :, :, :4096] = _pack_codes(codes, n, num_rows, num_blocks)
        del codes
        # rows [nt, wg, w, half, g], k [ks, j] -> [nt, ks, wg, w, g, j, half]
        sc = sc.view(n, num_blocks, 2, 4, 2, 8, _K_STAGES, 4)
        out[e0:e1, :, :, 4096:] = sc.permute(0, 1, 6, 2, 3, 5, 7, 4).reshape(
            n, num_blocks, _K_STAGES, 512
        )
    return out


def _pack_codes(
    codes: torch.Tensor, n: int, num_rows: int, num_blocks: int
) -> torch.Tensor:
    c = torch.stack((codes & 15, codes >> 4), dim=-1).view(n, num_rows, 4096)
    # rows [nt, wg, w, half, g], k [ks, j, hk, t, b] -> [nt, ks, wg, w, g, t, j, (half, hk, b)]
    c = c.view(n, num_blocks, 2, 4, 2, 8, _K_STAGES, 4, 2, 4, 2)
    c = c.permute(0, 1, 6, 2, 3, 5, 9, 7, 4, 8, 10).reshape(
        n, num_blocks, _K_STAGES, 2, 4, 8, 4, 4, 8
    )
    words = torch.zeros(c.shape[:-1] + (4,), dtype=torch.uint8, device=c.device)
    for slot, nibble in enumerate(_SLOT_ORDER):
        cs = c[..., slot]
        for bit, pos in enumerate(_CODE_BITS[nibble]):
            words[..., pos // 8] |= ((cs >> bit) & 1) << (pos % 8)
    return words.view(n, num_blocks, _K_STAGES, 4096)


def marlin_block_scales(scale: torch.Tensor) -> torch.Tensor:
    """Decode E4M3 scale magnitudes, flushing subnormals to zero as in Marlin."""
    mag = scale.view(torch.uint8) & 0x7F
    return torch.where(mag <= 7, 0.0, mag.view(torch.float8_e4m3fn).float())


def marlin_global_scales(layer: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Use ModelOpt's Marlin convention for gate/up scales and round to BF16."""
    gs13 = layer.gate_up_proj_weight_scale_2
    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    gs2 = layer.down_proj_weight_scale_2.reshape(-1)
    return (
        gs13.to(torch.bfloat16).float().contiguous(),
        gs2.to(torch.bfloat16).float().contiguous(),
    )


def unsupported_reason(layer: torch.nn.Module) -> str:
    """Return the reason to keep a layer on Marlin, or an empty string."""
    if not envs.SGLANG_ENABLE_MUSE_SPARK_SM90_FUSED_MOE.get():
        return "disabled by SGLANG_ENABLE_MUSE_SPARK_SM90_FUSED_MOE"
    if torch.cuda.get_device_capability(layer.gate_up_proj.device) != (9, 0):
        return "not an SM90 GPU"
    config = layer.moe_runner_config
    if not config.is_gated or config.activation != "silu":
        return "not a SwiGLU MoE"
    if layer._expert_map is None or layer.num_local_experts != NUM_LOCAL_EXPERTS:
        return f"not EP with {NUM_LOCAL_EXPERTS} local experts"
    if layer.top_k != TOP_K or layer.params_dtype != torch.bfloat16:
        return "not top-8 with BF16 activations"
    if (layer.hidden_size, layer.intermediate_size_per_partition) != (
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
    ):
        return "expert shape is not 4096 x 4096"
    if layer.quant_config.group_size != 16:
        return "NVFP4 group size is not 16"
    e = NUM_LOCAL_EXPERTS
    expected = (
        (layer.gate_up_proj, (e, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2), torch.uint8),
        (layer.down_proj, (e, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2), torch.uint8),
        (
            layer.gate_up_proj_weight_scale,
            (e, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 16),
            torch.float8_e4m3fn,
        ),
        (
            layer.down_proj_weight_scale,
            (e, HIDDEN_SIZE, INTERMEDIATE_SIZE // 16),
            torch.float8_e4m3fn,
        ),
    )
    for tensor, shape, dtype in expected:
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            return f"weight {tuple(tensor.shape)} {tensor.dtype} is not {shape} {dtype}"
    for scale in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        # Leave NaN scales to Marlin's FP16 scale repacking.
        if bool(((scale.view(torch.uint8) & 0x7F) == 0x7F).any()):
            return "NaN block scales"
    return ""


class MuseSparkNvFp4MoESm90:
    """SM90 runner and packed weights for one NVFP4 expert layer."""

    def __init__(
        self,
        *,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
        expert_map: torch.Tensor,
    ) -> None:
        self.w13 = w13
        self.w2 = w2
        self.w13_global_scale = w13_global_scale
        self.w2_global_scale = w2_global_scale
        self.expert_map = expert_map.to(torch.int32).contiguous()
        self.num_ctas = torch.cuda.get_device_properties(
            w13.device
        ).multi_processor_count
        self.min_tile_rows = (
            SMALL_MIN_TILE_ROWS
            if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_SMALL_TILES.get()
            else MIN_TILE_ROWS
        )

    def expert_outputs(
        self, x: torch.Tensor, topk_ids: torch.Tensor, *, sp_gather=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local expert outputs and a per-slot row map with -1 for remote routes."""
        return muse_spark_nvfp4_moe_sm90(
            x,
            topk_ids,
            self.expert_map,
            self.w13,
            self.w2,
            self.w13_global_scale,
            self.w2_global_scale,
            self.num_ctas,
            min_tile_rows=self.min_tile_rows,
            sp_gather=sp_gather,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        norm_weight: Optional[torch.Tensor],
        norm_eps: float,
        norm_weight_first: bool,
        post_expert_norm: torch.nn.Module,
        sp_gather=None,
    ) -> torch.Tensor:
        """Run local experts, apply post-expert normalization, and sum weighted outputs."""
        num_tokens = hidden_states.shape[0]
        if num_tokens <= MAX_TOKENS_PER_PASS:
            return self._combined(
                hidden_states,
                topk_scores,
                topk_ids,
                norm_weight,
                norm_eps,
                norm_weight_first,
                post_expert_norm,
                sp_gather=sp_gather,
            )
        out = torch.empty_like(hidden_states)
        for start in range(0, num_tokens, MAX_TOKENS_PER_PASS):
            end = min(num_tokens, start + MAX_TOKENS_PER_PASS)
            out[start:end] = self._combined(
                hidden_states[start:end],
                topk_scores[start:end],
                topk_ids[start:end],
                norm_weight,
                norm_eps,
                norm_weight_first,
                post_expert_norm,
            )
        return out

    def _combined(
        self,
        x,
        topk_scores,
        topk_ids,
        norm_weight,
        norm_eps,
        norm_weight_first,
        post_expert_norm,
        *,
        sp_gather=None,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, HIDDEN_SIZE))
        y, route_rows = self.expert_outputs(x, topk_ids, sp_gather=sp_gather)
        if norm_weight is not None:
            return fused_post_expert_norm_weighted_sum(
                y,
                topk_scores,
                norm_weight=norm_weight,
                eps=norm_eps,
                weight_first=norm_weight_first,
                expert_rows=route_rows,
            )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            finalize_identity_with_post_expert_norm,
        )

        expert_outputs = y.index_select(0, route_rows.clamp(min=0).flatten())
        return finalize_identity_with_post_expert_norm(
            expert_outputs=expert_outputs.view(x.shape[0], TOP_K, HIDDEN_SIZE),
            topk_scores=topk_scores,
            post_expert_norm=post_expert_norm,
            out_dtype=x.dtype,
            slot_expert_ids=route_rows,
        )


_FIRST_LAYER_CHECKED: list[bool] = []


def try_adopt(layer: torch.nn.Module) -> bool:
    """Validate and install the fused runner while checkpoint weights are available."""
    full_check = not _FIRST_LAYER_CHECKED
    runner = None
    small_tiles_exact = False
    failure = "previous full check failed" if _FIRST_LAYER_CHECKED == [False] else ""
    try:
        from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe_sm90_check import (
            check_layer,
            exact_min_tile_rows,
        )

        failure = failure or unsupported_reason(layer)
        if not failure:
            load_module()
            if not full_check:
                torch.cuda.empty_cache()
            w13_gs, w2_gs = marlin_global_scales(layer)
            runner = MuseSparkNvFp4MoESm90(
                w13=repack_weights(
                    layer.gate_up_proj.data,
                    layer.gate_up_proj_weight_scale.data,
                    gated=True,
                ),
                w2=repack_weights(
                    layer.down_proj.data, layer.down_proj_weight_scale.data, gated=False
                ),
                w13_global_scale=w13_gs,
                w2_global_scale=w2_gs,
                expert_map=layer._expert_map,
            )
            small_tiles_exact = exact_min_tile_rows(runner) < MIN_TILE_ROWS
    except Exception as error:  # noqa: BLE001
        failure = f"{type(error).__name__}: {error}"
    # Agree on the tile plan before checking parity. Failed ranks still vote.
    small_tiles = uniform_adoption(small_tiles_exact)
    try:
        if not failure:
            runner.min_tile_rows = SMALL_MIN_TILE_ROWS if small_tiles else MIN_TILE_ROWS
            report = check_layer(runner, layer, full=full_check)
            failure = report.failure
    except Exception as error:  # noqa: BLE001
        failure = f"{type(error).__name__}: {error}"
    adopted = uniform_adoption(not failure)
    if full_check:
        _FIRST_LAYER_CHECKED.append(adopted)
        torch.cuda.empty_cache()
        if adopted and (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        ):
            logger.info(
                "Muse SM90 fused MoE: full check passed; FP64 error <= %.4fx Marlin's "
                "(Marlin relL2 %.3e), distance to Marlin <= %.4fx; minimum tile rows %d",
                report.worst_parity,
                report.stock_error,
                report.worst_agreement,
                SMALL_MIN_TILE_ROWS if small_tiles else MIN_TILE_ROWS,
            )
    if not adopted:
        logger.warning(
            "Muse SM90 fused MoE: %s on stock Marlin (%s)",
            "every layer stays" if full_check else "this layer stays",
            failure or "another TP rank rejected adoption",
        )
        return False
    _bind(layer, runner)
    return True


def _bind(layer: torch.nn.Module, runner: MuseSparkNvFp4MoESm90) -> None:
    for name in _NATIVE_NAMES:
        del layer._parameters[name]
    layer.register_parameter(
        "gate_up_proj_sm90", torch.nn.Parameter(runner.w13, requires_grad=False)
    )
    layer.register_parameter(
        "down_proj_sm90", torch.nn.Parameter(runner.w2, requires_grad=False)
    )
    layer.nvfp4_moe_sm90 = runner


__all__ = [
    "MuseSparkNvFp4MoESm90",
    "repack_weights",
    "try_adopt",
    "unsupported_reason",
]
