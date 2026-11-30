"""Decode-size Muse Spark routed experts on Humming's NVFP4 tensors, one launch per layer (SM90).

For small batches (decode and DFlash verify) the align step, the two Humming
GEMMs and silu_and_mul are replaced by one persistent kernel
(``decode_moe.cuh``) that reads the same repacked weights Humming uses, so
there is no second weight copy. NVFP4 stays NVFP4, activations stay BF16, the
GEMMs accumulate in FP32 and the gate/up output is rounded to BF16 before the
SwiGLU, as on the Humming path; only the accumulation order differs. Outputs do
not depend on the launch schedule (fixed-order reductions).
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

_MAX_EXPERTS = 32
_MAX_SLOTS = 2048
# decode_moe.cuh's kSyncWords: next unit, CTAs done, finished gate/up units per expert.
_SYNC_WORDS = 2 + _MAX_EXPERTS
# Kernel variant by batch size: (largest token count, (8-slot tiles per pass, k-blocks per register buffer,
# CTAs per SM)). Measured with CUDA-graph replays of the whole MoE layer on H100 and H200: one tile with deep
# buffers while experts hold few slots, three CTAs per SM from 17 tokens, two tiles once hot experts hold
# dozens of slots.
_VARIANTS = (
    (16, (1, 2, 2)),
    (64, (1, 1, 3)),
    (1 << 30, (2, 1, 2)),
)


@cache_once
def _module(tiles: int, depth: int, normal_scales: bool, ctas_per_sm: int):
    args = make_cpp_args(tiles, depth, normal_scales, ctas_per_sm)
    return load_jit(
        "muse_spark_decode_moe",
        *args,
        cuda_files=["muse_spark/decode_moe.cuh"],
        cuda_wrappers=[
            ("forward", f"decode_moe_forward<{args}>"),
            ("occupancy", f"decode_moe_occupancy<{args}>"),
        ],
    )


def _variant(num_tokens: int, normal_scales: bool) -> tuple[int, int, bool, int]:
    for max_tokens, (tiles, depth, ctas) in _VARIANTS:
        if num_tokens <= max_tokens:
            return tiles, depth, normal_scales, ctas
    raise AssertionError("unreachable")


class MuseSparkDecodeMoE:
    """Small-batch path over one MuseSparkHummingExperts' tensors.

    Every kernel variant that batches up to ``max_tokens`` select is compiled
    here, so CUDA graph capture only records launches.
    """

    def __init__(self, experts, max_tokens: int) -> None:
        self.hidden = experts.hidden_size
        self.inter = experts.intermediate_size
        self.max_tokens = max_tokens
        self.w13 = experts.w13_weight
        self.w2 = experts.w2_weight
        self.s13 = experts.w13_weight_scale.view(torch.uint8)
        self.s2 = experts.w2_weight_scale.view(torch.uint8)
        self.g13 = experts.w13_weight_scale_2.reshape(-1).float().contiguous()
        self.g2 = experts.w2_weight_scale_2.reshape(-1).float().contiguous()
        # The faster scale path needs normal, non-negative e4m3 scales (0x08..0x7E);
        # the exact path also takes zero and subnormal scales.
        self.normal_scales = all(
            bool(((s >= 0x08) & (s <= 0x7E)).all()) for s in (self.s13, self.s2)
        )
        self.sync = torch.zeros(_SYNC_WORDS, dtype=torch.int32, device=self.w13.device)
        self._sms = torch.cuda.get_device_properties(self.w13.device).multi_processor_count
        self._grid = {}
        low = 0
        for max_tokens_v, _ in _VARIANTS:
            if low >= max_tokens:
                break
            self._grid_of(_variant(max_tokens_v, self.normal_scales))
            low = max_tokens_v

    def _grid_of(self, variant: tuple[int, int, bool, int]) -> int:
        grid = self._grid.get(variant)
        if grid is None:
            grid = self._grid[variant] = self._sms * int(_module(*variant).occupancy())
        return grid

    @staticmethod
    def supported(experts) -> bool:
        if torch.cuda.get_device_capability(experts.locks.device) != (9, 0):
            return False
        return (
            experts.num_local_experts <= _MAX_EXPERTS
            and experts.hidden_size % 256 == 0
            and experts.intermediate_size % 256 == 0
            and experts.w13_weight.dtype == torch.int32
            and experts.w13_weight.shape[1:]
            == (experts.hidden_size // 16, 4 * experts.intermediate_size)
            and experts.w2_weight.shape[1:]
            == (experts.intermediate_size // 16, 2 * experts.hidden_size)
            and experts.w13_weight_scale.element_size() == 1
            and experts.w2_weight_scale.element_size() == 1
            and experts.w13_weight_scale_2.numel() == experts.num_local_experts
            and experts.w2_weight_scale_2.numel() == experts.num_local_experts
        )

    def handles(self, num_tokens: int, top_k: int) -> bool:
        return 0 < num_tokens <= self.max_tokens and num_tokens * top_k <= _MAX_SLOTS

    def __call__(
        self,
        hidden_states: torch.Tensor,
        local_topk_ids: torch.Tensor,
        *,
        variant: tuple[int, int, bool, int] | None = None,
        timeline: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[M, top_k, hidden] BF16 expert outputs; rows of ``-1`` slots are left unwritten."""
        num_tokens, top_k = local_topk_ids.shape
        slots = num_tokens * top_k
        if variant is None:
            variant = _variant(num_tokens, self.normal_scales)
        act = hidden_states.new_empty((slots, self.inter))
        out = hidden_states.new_empty((slots, self.hidden))
        _module(*variant).forward(
            hidden_states,
            local_topk_ids.reshape(-1),
            self.w13,
            self.s13,
            self.g13,
            self.w2,
            self.s2,
            self.g2,
            act,
            out,
            self.sync,
            top_k,
            self._grid_of(variant),
            timeline,
        )
        return out.view(num_tokens, top_k, self.hidden)


__all__ = ["MuseSparkDecodeMoE"]
