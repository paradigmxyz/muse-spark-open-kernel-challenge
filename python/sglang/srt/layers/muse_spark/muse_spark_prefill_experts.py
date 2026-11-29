"""Prefill routed experts on SM90: Marlin NVFP4 weights dequantized to BF16, then grouped GEMMs.

Marlin's W4A16 MoE GEMM reaches ~230 TFLOPS at prefill sizes on H200, while BF16
``torch._grouped_mm`` reaches ~630. For large forwards it is faster to dequantize the
layer's local experts on the fly (about 1.4 ms for 32 experts) and run dense grouped GEMMs.
The saving is largest on the most-loaded EP rank, which every rank waits for at the next
all-reduce.

Experts are processed ``EXPERTS_PER_CHUNK`` at a time. A token routes to at most that many
rows of a chunk, so every intermediate is bounded by ``EXPERTS_PER_CHUNK * num_tokens`` rows
and the dequantized weights by that many experts; the peak stays below Marlin's own scratch.
All offsets stay on the device, so the path is CUDA-graph capturable.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
from sglang.srt.layers.quantization.marlin_utils import get_scale_perms
from sglang.srt.utils.common import get_device_capability
from torch import nn

EXPERTS_PER_CHUNK = 4
# BF16 weights need no dequant scratch, so larger groups only bound the row buffers.
BF16_EXPERTS_PER_CHUNK = 8
# Forwards with at least this many tokens take the BF16 path; 0 disables it. Measured on
# H200 per EP8 rank: 0.70x Marlin at 4K tokens, 1.05x at 8K, 1.58x at 16K, 1.88x at 24K.
PREFILL_MIN_TOKENS = int(
    os.environ.get("MUSE_SPARK_BF16_PREFILL_EXPERTS_MIN_TOKENS", "8192")
)
# On SM90 every Muse expert forward runs the NVFP4 W4A16 WGMMA op (nvfp4_w4a16_sm90) on weights repacked at load,
# replacing Marlin, the stream kernel and the BF16 path; 0 keeps them. H200 per EP8 rank vs those paths: 1.12x at 8
# tokens, 1.37x at 32, 1.4-2.9x over Marlin's 128-8191, 1.50x at 57K.
SM90_MOE = os.environ.get("SGLANG_MUSE_SM90_MOE", "1") != "0"
# The op's per-route scratch scales with tokens x top_k, so larger forwards run in slices of this many tokens.
SM90_MOE_SLICE_TOKENS = int(os.environ.get("SGLANG_MUSE_SM90_MOE_SLICE_TOKENS", "8192"))


def use_sm90_moe(hidden: int, intermediate: int) -> bool:
    capability = get_device_capability()
    return (
        SM90_MOE
        and capability is not None
        and capability[0] == 9
        and hidden % 256 == 0
        and intermediate % 128 == 0
    )


# nvfp4_marlin_process_global_scale multiplies the BF16 global scale by 2 ** 119.
_MARLIN_BF16_GLOBAL_SCALE_FACTOR = 2.0**-119
_ROW_KERNEL_PROGRAMS = 1024


@triton.jit
def _dequant_marlin_nvfp4_kernel(
    q_ptr,
    s_ptr,
    inv_perm_ptr,
    out_ptr,
    size_n,
    size_k,
    expert_base,
    TILES_N: tl.constexpr,
    KB: tl.constexpr,
):
    """KB 16-wide k tiles x 64*TILES_N n rows of one expert: Marlin NVFP4 -> BF16 [n, k].

    No global scale. E2M1 codes become BF16 bit patterns directly; e2m1 x e4m3 products are
    exact in BF16, so the output matches an fp32 dequant bit for bit.
    """
    e = tl.program_id(0)
    kb0 = tl.program_id(1) * KB
    nb = tl.program_id(2)
    n_tiles = size_n // 64
    q_expert = q_ptr + (expert_base + e).to(tl.int64) * (size_k // 16) * (size_n * 2)
    s_expert = s_ptr + (expert_base + e).to(tl.int64) * (size_k // 16) * size_n
    out_expert = out_ptr + e.to(tl.int64) * size_n * size_k
    inv = tl.load(inv_perm_ptr + tl.arange(0, 64))
    shifts = tl.arange(0, 8) * 4
    kts = kb0 + tl.arange(0, KB)
    for j in tl.static_range(TILES_N):
        nt = nb * TILES_N + j
        words = tl.load(
            q_expert + (kts[:, None] * n_tiles + nt) * 128 + tl.arange(0, 128)[None, :]
        )
        nib = (words[:, :, None] >> shifts[None, None, :]) & 15
        # word p = (c*4 + r)*4 + w, nibble i = b*4 + a1*2 + a0  ->  n = 16w + 8a1 + c, k = 8a0 + 2r + b
        nib = tl.reshape(nib, (KB, 8, 4, 4, 2, 2, 2))
        nib = tl.permute(nib, (3, 5, 1, 0, 6, 2, 4))
        nib = tl.reshape(nib, (64, KB, 16))
        mag_e = (nib >> 1) & 3
        mant = nib & 1
        bits = tl.where(mag_e == 0, mant * (126 << 7), ((mag_e + 126) << 7) | (mant << 6))
        bits = bits | ((nib >> 3) << 15)
        val = bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        raw = tl.load(s_expert + kts[None, :] * size_n + nt * 64 + inv[:, None]).to(tl.int16)
        scale = (raw << 7).to(tl.float16, bitcast=True).to(tl.float32) * (1.0 / 128.0)
        out = tl.reshape((val * scale[:, :, None]).to(tl.bfloat16), (64, KB * 16))
        rows = nt * 64 + tl.arange(0, 64)
        tl.store(
            out_expert + rows[:, None] * size_k + kb0 * 16 + tl.arange(0, KB * 16)[None, :],
            out,
        )


@triton.jit
def _chunk_row_expert(starts_ptr, chunk_first, row_abs, CHUNK: tl.constexpr):
    expert = chunk_first
    for i in tl.static_range(1, CHUNK):
        expert += (row_abs >= tl.load(starts_ptr + chunk_first + i)).to(tl.int32)
    return expert


@triton.jit
def _gather_chunk_rows_kernel(
    x_ptr,
    order_ptr,
    starts_ptr,
    out_ptr,
    chunk_first,
    topk,
    HIDDEN: tl.constexpr,
    CHUNK: tl.constexpr,
):
    lo = tl.load(starts_ptr + chunk_first)
    hi = tl.load(starts_ptr + chunk_first + CHUNK)
    cols = tl.arange(0, HIDDEN)
    for row in range(tl.program_id(0), hi - lo, tl.num_programs(0)):
        token = tl.load(order_ptr + lo + row) // topk
        values = tl.load(x_ptr + token.to(tl.int64) * HIDDEN + cols)
        tl.store(out_ptr + row.to(tl.int64) * HIDDEN + cols, values)


@triton.jit
def _scaled_silu_mul_kernel(
    h1_ptr,
    out_ptr,
    starts_ptr,
    alpha_ptr,
    chunk_first,
    N: tl.constexpr,
    CHUNK: tl.constexpr,
):
    lo = tl.load(starts_ptr + chunk_first)
    hi = tl.load(starts_ptr + chunk_first + CHUNK)
    cols = tl.arange(0, N)
    for row in range(tl.program_id(0), hi - lo, tl.num_programs(0)):
        alpha = tl.load(
            alpha_ptr + _chunk_row_expert(starts_ptr, chunk_first, lo + row, CHUNK)
        )
        base = h1_ptr + row.to(tl.int64) * (2 * N)
        gate = tl.load(base + cols).to(tl.float32) * alpha
        up = tl.load(base + N + cols).to(tl.float32) * alpha
        out = gate * tl.sigmoid(gate) * up
        tl.store(out_ptr + row.to(tl.int64) * N + cols, out.to(tl.bfloat16))


@triton.jit
def _scatter_chunk_rows_kernel(
    src_ptr,
    order_ptr,
    starts_ptr,
    alpha_ptr,
    out_ptr,
    chunk_first,
    HIDDEN: tl.constexpr,
    CHUNK: tl.constexpr,
):
    lo = tl.load(starts_ptr + chunk_first)
    hi = tl.load(starts_ptr + chunk_first + CHUNK)
    cols = tl.arange(0, HIDDEN)
    for row in range(tl.program_id(0), hi - lo, tl.num_programs(0)):
        alpha = tl.load(
            alpha_ptr + _chunk_row_expert(starts_ptr, chunk_first, lo + row, CHUNK)
        )
        slot = tl.load(order_ptr + lo + row)
        values = tl.load(src_ptr + row.to(tl.int64) * HIDDEN + cols).to(tl.float32)
        tl.store(
            out_ptr + slot.to(tl.int64) * HIDDEN + cols, (values * alpha).to(tl.bfloat16)
        )


@functools.cache
def _pinned_capacity_for(device_index: int) -> torch.Tensor:
    return torch.zeros((), dtype=torch.int32, device="cpu", pin_memory=True)


def _pinned_capacity() -> torch.Tensor:
    return _pinned_capacity_for(torch.cuda.current_device())


@functools.cache
def _capacity_event_for(device_index: int) -> torch.cuda.Event:
    return torch.cuda.Event()


def _capacity_event() -> torch.cuda.Event:
    return _capacity_event_for(torch.cuda.current_device())


def _marlin_scale_inverse_permutation(device: torch.device) -> torch.Tensor:
    scale_perm, _ = get_scale_perms()
    forward = [scale_perm[(j // 4) * 4 + (0, 2, 1, 3)[j % 4]] for j in range(64)]
    inverse = [0] * 64
    for j, source in enumerate(forward):
        inverse[source] = j
    return torch.tensor(inverse, dtype=torch.int32, device=device)


class _GroupedPrefillExperts:
    """Expert outputs from BF16 grouped GEMMs over ``chunk`` local experts at a time.

    Subclasses provide each chunk's ``[chunk, 2I, H]`` and ``[chunk, H, I]`` BF16 weights and
    the per-expert scales applied after each GEMM.
    """

    chunk: int
    num_local_experts: int
    hidden_size: int
    intermediate_size: int
    expert_ids: torch.Tensor

    def _alphas(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _weight_scratch(self, device: torch.device) -> torch.Tensor | None:
        return None

    def _w13(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        raise NotImplementedError

    def _w2(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        raise NotImplementedError

    def expert_outputs(
        self, hidden_states: torch.Tensor, local_topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """``[num_tokens, topk, hidden]`` expert outputs; slots with local id -1 stay undefined."""
        num_tokens, topk = local_topk_ids.shape
        hidden, inter = self.hidden_size, self.intermediate_size
        num_experts = self.num_local_experts
        device = hidden_states.device
        chunk = self.chunk

        keys = local_topk_ids.reshape(-1)
        keys = torch.where(keys >= 0, keys, num_experts)
        sorted_keys, order = torch.sort(keys, stable=True)
        order = order.to(torch.int32)
        starts = torch.searchsorted(sorted_keys, self.expert_ids, out_int32=True)

        capacity_host = None
        if not torch.cuda.is_current_stream_capturing():
            # Rows routed to the busiest expert chunk; typically a small fraction of
            # the worst case (every slot of every token in one chunk). The host reads it
            # after queueing work that does not depend on it, so the GPU does not drain.
            chunk_rows = starts[chunk::chunk] - starts[:-1:chunk]
            capacity_host = _pinned_capacity()
            capacity_host.copy_(chunk_rows.max(), non_blocking=True)
            _capacity_event().record()
        outputs = torch.empty(
            (num_tokens * topk, hidden), device=device, dtype=torch.bfloat16
        )
        scratch = self._weight_scratch(device)
        w13_alpha, w2_alpha = self._alphas()
        first_w13 = self._w13(scratch, 0)
        if capacity_host is None:
            capacity = num_tokens * min(topk, chunk)
        else:
            _capacity_event().synchronize()
            capacity = max(int(capacity_host.item()), 1)
        rows = torch.empty(
            (capacity * max(hidden, inter),), device=device, dtype=torch.bfloat16
        )
        x_rows = rows[: capacity * hidden].view(capacity, hidden)
        h2_rows = rows[: capacity * inter].view(capacity, inter)
        grid = (min(capacity, _ROW_KERNEL_PROGRAMS),)
        for first in range(0, num_experts, chunk):
            offs = starts[first + 1 : first + chunk + 1] - starts[first]
            _gather_chunk_rows_kernel[grid](
                hidden_states, order, starts, x_rows, first, topk,
                HIDDEN=hidden, CHUNK=chunk, num_warps=4,
            )
            w13 = first_w13 if first == 0 else self._w13(scratch, first)
            h1 = torch._grouped_mm(x_rows, w13.transpose(-2, -1), offs=offs)
            _scaled_silu_mul_kernel[grid](
                h1, h2_rows, starts, w13_alpha, first,
                N=inter, CHUNK=chunk, num_warps=8,
            )
            del h1
            w2 = self._w2(scratch, first)
            h3 = torch._grouped_mm(h2_rows, w2.transpose(-2, -1), offs=offs)
            _scatter_chunk_rows_kernel[grid](
                h3, order, starts, w2_alpha, outputs, first,
                HIDDEN=hidden, CHUNK=chunk, num_warps=4,
            )
            del h3
        return outputs.view(num_tokens, topk, hidden)


class MarlinNvfp4PrefillExperts(_GroupedPrefillExperts):
    """BF16 grouped-GEMM expert outputs for one layer's Marlin-repacked NVFP4 weights."""

    def __init__(
        self,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w13_weight_scale_2: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w2_weight_scale_2: torch.Tensor,
        num_local_experts: int,
        hidden_size: int,
        intermediate_size: int,
        experts_per_chunk: int = EXPERTS_PER_CHUNK,
    ) -> None:
        if num_local_experts % experts_per_chunk:
            raise ValueError(
                f"{num_local_experts} local experts is not a multiple of {experts_per_chunk}"
            )
        self.chunk = experts_per_chunk
        self.w13_weight = w13_weight
        self.w13_weight_scale = w13_weight_scale.view(torch.uint8)
        self.w2_weight = w2_weight
        self.w2_weight_scale = w2_weight_scale.view(torch.uint8)
        # Keep the layer's tensors, not derived copies: EPLB rewrites them in place
        # when experts move, and a cached per-expert scale would go stale.
        self.w13_weight_scale_2 = w13_weight_scale_2
        self.w2_weight_scale_2 = w2_weight_scale_2
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.inv_perm = _marlin_scale_inverse_permutation(w13_weight.device)
        self.expert_ids = torch.arange(
            num_local_experts + 1, dtype=torch.int32, device=w13_weight.device
        )

    def _dequant(
        self,
        q: torch.Tensor,
        s: torch.Tensor,
        out: torch.Tensor,
        size_n: int,
        size_k: int,
        first: int,
    ) -> None:
        _dequant_marlin_nvfp4_kernel[(self.chunk, size_k // 32, size_n // 128)](
            q, s, self.inv_perm, out, size_n, size_k, first, TILES_N=2, KB=2, num_warps=2
        )

    def _alphas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.w13_weight_scale_2.float() * _MARLIN_BF16_GLOBAL_SCALE_FACTOR,
            self.w2_weight_scale_2.float() * _MARLIN_BF16_GLOBAL_SCALE_FACTOR,
        )

    def _weight_scratch(self, device: torch.device) -> torch.Tensor | None:
        size = self.chunk * 2 * self.intermediate_size * self.hidden_size
        return torch.empty((size,), device=device, dtype=torch.bfloat16)

    def _w13(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        hidden, inter = self.hidden_size, self.intermediate_size
        w13 = scratch.view(self.chunk, 2 * inter, hidden)
        self._dequant(self.w13_weight, self.w13_weight_scale, w13, 2 * inter, hidden, first)
        return w13

    def _w2(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        hidden, inter = self.hidden_size, self.intermediate_size
        w2 = scratch[: self.chunk * hidden * inter].view(self.chunk, hidden, inter)
        self._dequant(self.w2_weight, self.w2_weight_scale, w2, hidden, inter, first)
        return w2


class Bf16PrefillExperts(_GroupedPrefillExperts):
    """Grouped-GEMM expert outputs for one layer's BF16 ``[E, 2I, H]`` / ``[E, H, I]`` weights."""

    def __init__(
        self,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        experts_per_chunk: int = BF16_EXPERTS_PER_CHUNK,
    ) -> None:
        num_local_experts, double_inter, hidden = gate_up_proj.shape
        if num_local_experts % experts_per_chunk:
            raise ValueError(
                f"{num_local_experts} local experts is not a multiple of {experts_per_chunk}"
            )
        self.chunk = experts_per_chunk
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden
        self.intermediate_size = double_inter // 2
        self.expert_ids = torch.arange(
            num_local_experts + 1, dtype=torch.int32, device=gate_up_proj.device
        )
        self.ones = torch.ones(
            num_local_experts, dtype=torch.float32, device=gate_up_proj.device
        )

    def _alphas(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.ones, self.ones

    def _w13(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        return self.gate_up_proj[first : first + self.chunk]

    def _w2(self, scratch: torch.Tensor | None, first: int) -> torch.Tensor:
        return self.down_proj[first : first + self.chunk]


def _is_power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def build_marlin_nvfp4_prefill_experts(
    layer: nn.Module,
) -> MarlinNvfp4PrefillExperts | None:
    """The BF16 prefill path for a Marlin-prepared NVFP4 MoE layer, or None where it does not apply."""
    capability = get_device_capability()
    hidden = layer.hidden_size
    inter = layer.intermediate_size_per_partition
    if (
        PREFILL_MIN_TOKENS <= 0
        or capability is None
        or capability[0] != 9
        or layer.params_dtype != torch.bfloat16
        or layer.num_local_experts % EXPERTS_PER_CHUNK
        or not _is_power_of_two(hidden)
        or not _is_power_of_two(inter)
    ):
        return None
    return MarlinNvfp4PrefillExperts(
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w13_weight_scale_2,
        layer.w2_weight,
        layer.w2_weight_scale,
        layer.w2_weight_scale_2,
        num_local_experts=layer.num_local_experts,
        hidden_size=hidden,
        intermediate_size=inter,
    )


def build_bf16_prefill_experts(
    gate_up_proj: torch.Tensor, down_proj: torch.Tensor
) -> Bf16PrefillExperts | None:
    """The grouped-GEMM prefill path for a layer's BF16 experts, or None where it does not apply."""
    capability = get_device_capability()
    num_local_experts, double_inter, hidden = gate_up_proj.shape
    if (
        PREFILL_MIN_TOKENS <= 0
        or capability is None
        or capability[0] != 9
        or gate_up_proj.dtype != torch.bfloat16
        or num_local_experts % BF16_EXPERTS_PER_CHUNK
        or not _is_power_of_two(hidden)
        or not _is_power_of_two(double_inter // 2)
    ):
        return None
    return Bf16PrefillExperts(gate_up_proj, down_proj)
