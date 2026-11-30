"""Opt-in eager grouped NVFP4 experts, decoding Marlin weights in registers.

The BF16 dot result is rounded before multiplying by the BF16 global scale.
Neither global scales nor SiLU may be folded into the FP32 accumulator.
"""

from __future__ import annotations

import logging
import os
from functools import cache

import torch
from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import (
    E2M1_VALUES,
    MIN_TOKENS,
    marlin_fp4_scale_map,
)
from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import (
    _prepare_candidate as _prepare_dequant_candidate,
)

logger = logging.getLogger(__name__)
_DISABLED = False

# Serving calls that took this path (load-time self-tests are below MIN_TOKENS).
# Read by the opt-in /server_info status (moe_probe.internal_state).
STATS = {"calls": 0, "tokens": 0}


@cache
def _get_grouped_kernel():
    # Import lazily: flag-off serving and CPU routing tests need no Triton.
    import triton
    import triton.language as tl

    @triton.jit
    def grouped_gemm(
        W,
        S,
        P,
        ScaleMap,
        Lut,
        GS,
        X,
        Pairs,
        Schedule,
        Out,
        N: tl.constexpr,
        K: tl.constexpr,
        X_STRIDE_0: tl.constexpr,
        X_STRIDE_1: tl.constexpr,
        TOPK: tl.constexpr,
        GATHER: tl.constexpr,
        SCATTER: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        INTERPRETER: tl.constexpr,
        PADDED_SCHEDULE: tl.constexpr = False,
    ):
        tile = tl.program_id(0)
        expert = tl.load(Schedule + tile * 3).to(tl.int64)
        start = tl.load(Schedule + tile * 3 + 1).to(tl.int64)
        rows = tl.load(Schedule + tile * 3 + 2)
        if PADDED_SCHEDULE:
            if rows == 0:
                return
        m = tl.arange(0, BLOCK_M)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        pair = tl.load(Pairs + start + m, m < rows, 0)
        if GATHER:
            xrow = pair // TOPK
        else:
            xrow = start + m
        # Swap operands: [weight rows, K] @ [K, tokens].
        acc = tl.full((BLOCK_N, BLOCK_M), 0, tl.float32)
        for kb in range(tl.cdiv(K, BLOCK_K)):
            k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            valid = (n[:, None] < N) & (k[None, :] < K)
            p = tl.load(P + (k[None, :] % 16) * 64 + n[:, None] % 64)
            pos = (k[None, :] // 16) * (16 * N) + (n[:, None] // 64) * 1024 + p
            word = tl.load(W + expert * (N * K // 8) + pos // 8, valid, 0).to(tl.uint32)
            code = (word >> (4 * (pos % 8))) & 15
            value = tl.load(Lut + code)
            logical = (k[None, :] // 16) * N + n[:, None]
            if K > 16:
                q = (logical // 64) * 64 + (logical % 8) * 8 + (logical % 64) // 8
                scale_pos = (q // 4) * 4 + (q % 2) * 2 + (q % 4) // 2
            else:
                scale_pos = tl.load(ScaleMap + logical, valid, 0)
            b = tl.load(S + expert * (N * K // 16) + scale_pos, valid, 0).to(tl.uint16)
            bits = ((b >> 3) << 10) | ((b & 7) << 7)
            scale = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            weight = (value * (scale * (1.0 / 128))).to(tl.bfloat16)
            x = tl.load(
                X + xrow[None, :] * X_STRIDE_0 + k[:, None] * X_STRIDE_1,
                (k[:, None] < K) & (m[None, :] < rows),
                0,
            )
            if INTERPRETER:
                # The CPU interpreter mishandles BF16 dot operands. BF16 values and
                # their products are exact in FP32, so this is the same math.
                acc = tl.dot(
                    weight.to(tl.float32), x.to(tl.float32), acc, input_precision="ieee"
                )
            else:
                acc = tl.dot(weight, x, acc)
        gs = tl.load(GS + expert).to(tl.float32)
        if INTERPRETER:
            # The CPU interpreter truncates FP32->BF16; GPUs round to nearest even.
            bits = acc.to(tl.uint32, bitcast=True)
            bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
            acc = bits.to(tl.float32, bitcast=True)
        y = acc.to(tl.bfloat16).to(tl.float32) * gs
        if INTERPRETER:
            bits = y.to(tl.uint32, bitcast=True)
            bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
            y = bits.to(tl.float32, bitcast=True)
        y = y.to(tl.bfloat16)
        if SCATTER:
            outrow = pair
        else:
            outrow = start + m
        tl.store(
            Out + outrow[None, :] * N + n[:, None],
            y,
            (n[:, None] < N) & (m[None, :] < rows),
        )

    return grouped_gemm


def eligible(layer, hidden_states, flag):
    return (
        flag
        and not _DISABLED
        and getattr(layer, "_nvfp4_triton", None) is not None
        and hidden_states.shape[0] >= MIN_TOKENS
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    )


def _tile_schedule(counts, block_m, device):
    tiles, begin = [], 0
    for expert, count in enumerate(counts):
        tiles.extend(
            (expert, begin + row, min(block_m, count - row))
            for row in range(0, count, block_m)
        )
        begin += count
    # A single upload; no per-expert synchronization or activation gather copy.
    schedule = torch.tensor(
        tiles, dtype=torch.int64, device="cpu", pin_memory=device.type == "cuda"
    ).reshape(-1, 3)
    return schedule.to(device=device, non_blocking=True), begin


class NvFp4TritonMoE:
    def __init__(
        self,
        layout13,
        layout2,
        gs13,
        gs2,
        *,
        block_m=128,
        block_n=128,
        block_k=64,
        num_warps=8,
        num_stages=3,
    ):
        if (
            any(b < 16 or b & (b - 1) for b in (block_m, block_n, block_k))
            or block_k % 64
            or num_warps not in (4, 8)
            or num_stages < 1
        ):
            raise ValueError("invalid grouped NVFP4 tile configuration")
        self.layout13, self.layout2 = layout13, layout2
        self.gs13, self.gs2 = gs13.reshape(-1), gs2.reshape(-1)
        self.block_m, self.block_n, self.block_k = block_m, block_n, block_k
        self.num_warps, self.num_stages = num_warps, num_stages
        device = gs13.device
        self.maps = [
            marlin_fp4_scale_map(layout.n, layout.k, device)
            if layout.k == 16
            else torch.empty(0, device=device, dtype=torch.int32)
            for layout in (layout13, layout2)
        ]
        self.lut = torch.tensor(E2M1_VALUES, device=device, dtype=torch.float32)

    def _gemm(self, w, s, layout, mapping, gs, x, pairs, schedule, out, topk, first):
        _get_grouped_kernel()[
            (schedule.shape[0], (layout.n + self.block_n - 1) // self.block_n)
        ](
            w,
            s.view(torch.uint8),
            layout.p,
            mapping,
            self.lut,
            gs,
            x,
            pairs,
            schedule,
            out,
            layout.n,
            layout.k,
            *x.stride(),
            topk,
            first,
            not first,
            self.block_m,
            self.block_n,
            self.block_k,
            os.environ.get("TRITON_INTERPRET") == "1",
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )

    @torch.no_grad()
    def expert_outputs(self, layer, hidden_states, topk_ids_local):
        t, hidden = hidden_states.shape
        if t >= MIN_TOKENS:
            STATS["calls"] += 1
            STATS["tokens"] += t
        topk = topk_ids_local.shape[1]
        experts = layer.num_local_experts
        ids = topk_ids_local.reshape(-1).long()
        ids = torch.where(ids >= 0, ids, experts)
        pairs = torch.argsort(ids, stable=True)
        counts = torch.zeros(experts + 1, device=ids.device, dtype=torch.int64)
        counts.scatter_add_(0, ids, torch.ones_like(ids))
        counts = counts.tolist()  # The one routing host sync; eager only.
        output = hidden_states.new_empty((t * topk, hidden))
        if not sum(counts[:-1]):
            return output.view(t, topk, hidden)
        schedule, rows = _tile_schedule(counts[:-1], self.block_m, ids.device)
        h = hidden_states.new_empty((rows, self.layout13.n))
        self._gemm(
            layer.w13_weight,
            layer.w13_weight_scale,
            self.layout13,
            self.maps[0],
            self.gs13,
            hidden_states,
            pairs,
            schedule,
            h,
            topk,
            True,
        )
        if hidden_states.is_cuda:
            from sglang.kernels.ops.activation.activation import silu_and_mul

            act = silu_and_mul(h)
        else:
            gate, up = h.float().chunk(2, dim=-1)
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            del gate, up
        del h
        self._gemm(
            layer.w2_weight,
            layer.w2_weight_scale,
            self.layout2,
            self.maps[1],
            self.gs2,
            act,
            pairs,
            schedule,
            output,
            topk,
            False,
        )
        # Non-local (-1) slots remain undefined; stock finalize ignores them.
        return output.view(t, topk, hidden)


def _prepare_candidate(layer):
    # Shares repack discovery, storage validation, layout cache and global-scale
    # conversion with dequant. This does not attach or enable the dequant path.
    decoded = _prepare_dequant_candidate(layer)
    return NvFp4TritonMoE(decoded.layout13, decoded.layout2, decoded.gs13, decoded.gs2)


def _check_outputs(actual, expected, valid, label):
    actual, expected = actual[valid].float(), expected[valid].float()
    error = (actual - expected).norm(dim=-1)
    denominator = expected.norm(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    if (
        not torch.isfinite(actual).all()
        or not torch.isfinite(expected).all()
        or not torch.all(error / denominator <= 1e-2)
    ):
        raise ValueError(f"{label} self-test exceeded per-slot relative L2 1e-2")


def _self_test(layer, candidate):
    device = layer.w13_weight.device
    generator = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(
        (512, layer.hidden_size),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    local = torch.randint(
        layer.num_local_experts,
        (512, layer.top_k),
        device=device,
        generator=generator,
        dtype=torch.int32,
    )
    scores = torch.ones(local.shape, device=device, dtype=torch.float32) / layer.top_k
    # Below the eligibility threshold: neither optional hook can recurse.
    expected, mapped = layer._marlin_expert_outputs(
        x, scores, local + layer.local_expert_offset
    )
    actual = candidate.expert_outputs(layer, x, mapped)
    _check_outputs(actual, expected, mapped >= 0, "Marlin")
    decoded = getattr(layer, "_nvfp4_dequant", None)
    if decoded is not None:
        expected = decoded.expert_outputs(layer, x, mapped)
        _check_outputs(actual, expected, mapped >= 0, "Dequant")


@torch.no_grad()
def prepare_triton(layer):
    """Compile and test each layer eagerly, then enable only after a TP MIN vote.

    All ranks participate even after local failure. A process-wide failure bit
    also disables previously prepared layers. This optional path never raises.
    """
    global _DISABLED
    candidate = None
    success = not _DISABLED
    try:
        layer._nvfp4_triton = None
        if success:
            candidate = _prepare_candidate(layer)
            # Executes both specializations with production tiles and strides.
            # No token count or schedule length is a compilation parameter.
            _self_test(layer, candidate)
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        success = False
        logger.warning("Disabling Muse NVFP4 Triton prefill: %s", exc)
    try:
        if torch.distributed.is_initialized():
            from sglang.srt.distributed import get_tp_group

            vote = torch.tensor(int(success), dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(
                vote,
                op=torch.distributed.ReduceOp.MIN,
                group=get_tp_group().cpu_group,
            )
            success = bool(vote.item())
        if success:
            layer._nvfp4_triton = candidate
        else:
            _DISABLED = True
            logger.warning("Muse NVFP4 Triton prefill disabled by TP preparation vote")
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        _DISABLED = True
        logger.warning(
            "Disabling Muse NVFP4 Triton prefill after TP vote failure: %s", exc
        )


def prepare_from_marlin_layer(layer):
    """Load-time hook, after Marlin processing and optional dequant preparation."""
    from sglang.srt.runtime_context import get_exec

    if get_exec().moe.enable_muse_spark_moe_triton_prefill:
        prepare_triton(layer)
