"""Opt-in eager NVFP4 Marlin experts with exact BF16 weights and cuBLAS.

Keep global scales outside the weights: Marlin rounds the GEMM output to BF16
before applying its BF16 global scale. Folding that scale into W changes math.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache

import torch

logger = logging.getLogger(__name__)
# EP8/top-8: T/32 rows per local expert. At 4096, ~0.8 ms GEMMs cannot
# cover ~1.3 ms dequant; at 8192 (~256 rows/expert), overlap becomes useful.
MIN_TOKENS = 8192
# G=4 exposes ~0.16 ms first-group dequant vs ~0.33 ms at G=8. Steady-state
# dequant (~G*40 us) fits under GEMMs (~G*90 us). Two buffers cost G*192 MiB
# at H=I=4096: 768 MiB for G=4, versus 1.5 GiB for G=8.
EXPERT_GROUP_SIZE = 4
MAX_ROWS = 8192
E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_DISABLED = False

# Serving calls that took this path (load-time self-tests are below MIN_TOKENS).
# Read by the opt-in /server_info status (moe_probe.internal_state).
STATS = {"calls": 0, "tokens": 0}
_SELF_TESTED = False
_LAYOUTS = {}
_SIDE_STREAMS = {}


class _CudaPipeline:
    def __init__(self, device):
        self.main = torch.cuda.current_stream(device)
        index = self.main.device.index
        if index not in _SIDE_STREAMS:
            _SIDE_STREAMS[index] = torch.cuda.Stream(device=device)
        self.side = _SIDE_STREAMS[index]
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.free = [torch.cuda.Event() for _ in range(2)]

    def use_side(self):
        return torch.cuda.stream(self.side)

    def record_buffer(self, buffer):
        buffer.record_stream(self.side)


def _stream_factory(device):
    # CPU stays sequential; tests inject fake streams/events through this seam.
    return _CudaPipeline(device) if device.type == "cuda" else None


@dataclass(frozen=True)
class MarlinFp4Layout:
    p: torch.Tensor  # [16, 64], logical (k, n) -> nibble within a tile
    n: int
    k: int


@torch.no_grad()
def discover_marlin_fp4_weight_layout(repack_fn, n, k, device):
    """Recover a nibble permutation, then verify the tile formula everywhere.

    repack_fn accepts one checkpoint expert [1, N, K/2]. Probes and the inverse
    permutation are temporary; only a 1024-entry tile survives. CPU validation
    avoids retaining full-size int64 permutations in device memory at load time.
    """
    try:
        if n % 64 or k % 16 or min(n, k) <= 0:
            raise ValueError(f"unaligned NVFP4 shape N={n}, K={k}")
        count = n * k
        logical = torch.arange(count, dtype=torch.int64, device="cpu")
        dest_to_logical = torch.zeros(count, dtype=torch.int64, device="cpu")
        shifts = torch.arange(8, dtype=torch.int64, device="cpu") * 4
        for digit in range(((count - 1).bit_length() + 3) // 4):
            nibble = ((logical >> (4 * digit)) & 15).to(torch.uint8).view(n, k)
            checkpoint = (nibble[:, 0::2] | (nibble[:, 1::2] << 4)).unsqueeze(0)
            packed = repack_fn(checkpoint.to(device))
            if packed.dtype != torch.int32 or packed.shape != (1, k // 16, n * 2):
                raise ValueError(
                    f"unexpected repack result {packed.shape}/{packed.dtype}"
                )
            words = packed.cpu().reshape(-1).to(torch.int64)
            decoded = ((words[:, None] >> shifts) & 15).reshape(-1)
            dest_to_logical |= decoded << (4 * digit)
            del nibble, checkpoint, packed, words, decoded
        if dest_to_logical.min() < 0 or dest_to_logical.max() >= count:
            raise ValueError("repack produced out-of-range logical indices")
        if not torch.all(torch.bincount(dest_to_logical, minlength=count) == 1):
            raise ValueError("repack is not a nibble bijection")
        inverse = torch.empty_like(logical)
        inverse[dest_to_logical] = logical
        p = inverse.view(n, k)[:64, :16].T.contiguous()
        if not torch.equal(p.flatten().sort().values, torch.arange(1024, device="cpu")):
            raise ValueError("first tile is not a 16x64 nibble permutation")
        # Bound temporary validation memory even for full Muse expert matrices.
        for start in range(0, count, 1 << 20):
            idx = logical[start : start + (1 << 20)]
            ni, ki = idx // k, idx % k
            expected = (ki // 16) * (n * 16) + (ni // 64) * 1024 + p[ki % 16, ni % 64]
            if not torch.equal(inverse[start : start + idx.numel()], expected):
                raise ValueError("repack does not obey the 16x64 tile formula")
        return MarlinFp4Layout(p.to(device=device, dtype=torch.int32), n, k)
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        logger.warning("NVFP4 dequant layout discovery failed: %s", exc)
        return None


def marlin_fp4_scale_map(n, k, device="cpu"):
    """Logical (k_group, n) -> byte offset, mirroring the upstream index ops.

    This is 1/16 as many entries as weights. The kernel uses the equivalent
    closed form for K > 16, so no per-weight index-map loads are needed.
    """
    indices = torch.arange(k // 16 * n, dtype=torch.int64, device="cpu").reshape(-1, n)
    if k > 16:
        perm = [i + 8 * j for i in range(8) for j in range(8)]
    else:
        perm = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    indices = indices.reshape(-1, len(perm))[:, perm].reshape(-1, n)
    indices = indices.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(-1)
    inverse = torch.empty_like(indices)
    inverse[indices] = torch.arange(indices.numel(), device="cpu")
    return inverse.to(device=device, dtype=torch.int32)


def decode_marlin_fp4_scale_bytes(scales):
    """Decode Marlin's transformed bytes (not ordinary E4M3 bit patterns)."""
    b = scales.view(torch.uint8).to(torch.int16)
    half_bits = ((b >> 3) << 10) | ((b & 7) << 7)
    return (half_bits.view(torch.float16).float() / 128).to(torch.bfloat16)


@cache
def _get_dequant_kernel():
    # Lazy imports allow CPU layout/rounding tests without a CUDA runtime.
    import triton
    import triton.language as tl

    @triton.jit
    def _dequant_kernel(
        W,
        S,
        Experts,
        P,
        ScaleMap,
        Lut,
        Out,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        group = tl.program_id(1)
        expert = tl.load(Experts + group).to(tl.int64)
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offset < N * K
        ni, ki = offset // K, offset % K
        tile_pos = tl.load(P + (ki % 16) * 64 + ni % 64, valid, 0)
        pos = (ki // 16) * (N * 16) + (ni // 64) * 1024 + tile_pos
        word = tl.load(W + expert * (N * K // 8) + pos // 8, valid, 0).to(tl.uint32)
        nibble = (word >> (4 * (pos % 8))) & 15
        value = tl.load(Lut + nibble)
        logical_scale = (ki // 16) * N + ni
        if K > 16:
            # Inverse 8x8 transpose, followed by the self-inverse [0,2,1,3].
            q = (
                (logical_scale // 64) * 64
                + (logical_scale % 8) * 8
                + (logical_scale % 64) // 8
            )
            scale_pos = (q // 4) * 4 + (q % 2) * 2 + (q % 4) // 2
        else:
            scale_pos = tl.load(ScaleMap + logical_scale, valid, 0)
        b = tl.load(S + expert * (N * K // 16) + scale_pos, valid, 0).to(tl.uint16)
        bits = ((b >> 3) << 10) | ((b & 7) << 7)
        scale = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * (
            1.0 / 128
        )
        tl.store(Out + group * (N * K) + offset, value * scale, valid)

    return _dequant_kernel


def dequant_marlin_fp4_to_bf16(
    packed, scales_bytes, expert_indices, layout, scale_map, out, lut=None
):
    """Dequantize selected experts directly into contiguous [G, N, K] BF16."""
    if lut is None:
        lut = torch.tensor(E2M1_VALUES, device=packed.device, dtype=torch.float32)
    kernel = _get_dequant_kernel()
    kernel[((layout.n * layout.k + 255) // 256, expert_indices.numel())](
        packed,
        scales_bytes.view(torch.uint8),
        expert_indices,
        layout.p,
        scale_map,
        lut,
        out,
        layout.n,
        layout.k,
        256,
    )
    return out


def eligible(layer, hidden_states, flag):
    # Breakable prefill graphs default to <=2048 tokens. Larger eager prefills
    # can synchronize counts; never use eager_on_graph, whose bridge buffers
    # would pin a [T, topk, H] allocation for every layer.
    return (
        flag
        and not _DISABLED
        and getattr(layer, "_nvfp4_dequant", None) is not None
        and hidden_states.shape[0] >= MIN_TOKENS
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and not torch.cuda.is_current_stream_capturing()
    )


class NvFp4DequantMoE:
    def __init__(
        self,
        layout13,
        layout2,
        gs13,
        gs2,
        *,
        group_size=EXPERT_GROUP_SIZE,
        max_rows=MAX_ROWS,
    ):
        self.layout13, self.layout2 = layout13, layout2
        self.gs13, self.gs2 = gs13.reshape(-1), gs2.reshape(-1)
        self.group_size, self.max_rows = group_size, max_rows
        device = gs13.device
        self.map13 = (
            marlin_fp4_scale_map(layout13.n, layout13.k, device)
            if layout13.k == 16
            else torch.empty(0, device=device, dtype=torch.int32)
        )
        self.map2 = (
            marlin_fp4_scale_map(layout2.n, layout2.k, device)
            if layout2.k == 16
            else torch.empty(0, device=device, dtype=torch.int32)
        )
        self.lut = torch.tensor(E2M1_VALUES, device=device, dtype=torch.float32)

    def _dequant_group(self, layer, selected, w13, w2):
        size = selected.numel()
        dequant_marlin_fp4_to_bf16(
            layer.w13_weight,
            layer.w13_weight_scale,
            selected,
            self.layout13,
            self.map13,
            w13[:size],
            self.lut,
        )
        dequant_marlin_fp4_to_bf16(
            layer.w2_weight,
            layer.w2_weight_scale,
            selected,
            self.layout2,
            self.map2,
            w2[:size],
            self.lut,
        )

    def _gemm_group(
        self,
        group,
        begin,
        counts,
        order,
        hidden_states,
        topk,
        output,
        w13,
        w2,
        silu_and_mul,
    ):
        for slot, expert in enumerate(group):
            end = begin + counts[expert]
            for row in range(begin, end, self.max_rows):
                pairs = order[row : min(row + self.max_rows, end)]
                a = hidden_states.index_select(0, pairs // topk)
                h = torch.mm(a, w13[slot].T).mul_(self.gs13[expert])
                del a
                if hidden_states.is_cuda:
                    act = silu_and_mul(h)
                else:
                    gate, up = h.float().chunk(2, dim=-1)
                    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
                    del gate, up
                del h
                y = torch.mm(act, w2[slot].T).mul_(self.gs2[expert])
                output.index_copy_(0, pairs, y)
                del act, y
            begin = end
        return begin

    @torch.no_grad()
    def expert_outputs(self, layer, hidden_states, topk_ids_local):
        t, hidden = hidden_states.shape
        if t >= MIN_TOKENS:
            STATS["calls"] += 1
            STATS["tokens"] += t
        topk = topk_ids_local.shape[1]
        experts = layer.num_local_experts
        ids = topk_ids_local.reshape(-1).long()
        # Sorting an inactive sentinel avoids nonzero()/boolean indexing's
        # additional CUDA host synchronization for a dynamically sized result.
        ids = torch.where(ids >= 0, ids, experts)
        order = torch.argsort(ids, stable=True)
        counts = torch.zeros(experts + 1, device=ids.device, dtype=torch.int64)
        counts.scatter_add_(0, ids, torch.ones_like(ids))
        counts = counts.tolist()  # The one routing host sync; eager only.
        active = [e for e in range(experts) if counts[e]]
        output = hidden_states.new_empty((t * topk, hidden))
        # Non-local slots deliberately remain undefined, just like Marlin.
        # The unchanged finalize skips them using local_topk_ids == -1.
        if not active:
            return output.view(t, topk, hidden)
        # Upload the whole list once without a stream synchronization per group.
        active_ids = torch.tensor(
            active, dtype=torch.int32, device="cpu", pin_memory=hidden_states.is_cuda
        ).to(device=ids.device, non_blocking=True)
        g = min(self.group_size, len(active))
        # Both sets are allocated on main once per call, never pinned per layer.
        buffers = [
            (
                hidden_states.new_empty((g, self.layout13.n, self.layout13.k)),
                hidden_states.new_empty((g, self.layout2.n, self.layout2.k)),
            )
            for _ in range(2)
        ]
        silu_and_mul = None
        if hidden_states.is_cuda:
            from sglang.kernels.ops.activation.activation import silu_and_mul
        # cuBLAS must accumulate in FP32, including split-K reductions. Restore
        # PyTorch's process-wide preference even if a kernel raises. SGLang's
        # model execution is serialized within each TP worker process.
        old_reduction = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )
        pipeline = None
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            pipeline = _stream_factory(hidden_states.device)
            groups = [active[start : start + g] for start in range(0, len(active), g)]

            def dequant_group(index):
                selected = active_ids[index * g : index * g + len(groups[index])]
                w13, w2 = buffers[index % 2]
                if pipeline is None:
                    self._dequant_group(layer, selected, w13, w2)
                else:
                    with pipeline.use_side():
                        if index >= 2:
                            pipeline.side.wait_event(pipeline.free[index % 2])
                        self._dequant_group(layer, selected, w13, w2)
                        pipeline.ready[index % 2].record(pipeline.side)

            # Protocol: side first waits for main's routing/upload/allocations.
            # Reuse b=i%2 only after free[b] (main, after the last reading GEMM),
            # then dequant and record ready[b] on side. Prefetch i+1 BEFORE main
            # waits ready[b] and runs i; main then records free[b]. Finally join
            # side on main even on exceptions, keeping side uses within this call.
            if pipeline is not None:
                pipeline.side.wait_stream(pipeline.main)
                for pair in buffers:
                    for buffer in pair:
                        pipeline.record_buffer(buffer)
                pipeline.record_buffer(active_ids)
                dequant_group(0)
            begin = 0
            for index, group in enumerate(groups):
                b = index % 2
                if pipeline is None:
                    dequant_group(index)
                else:
                    if index + 1 < len(groups):
                        dequant_group(index + 1)
                    pipeline.main.wait_event(pipeline.ready[b])
                begin = self._gemm_group(
                    group,
                    begin,
                    counts,
                    order,
                    hidden_states,
                    topk,
                    output,
                    *buffers[b],
                    silu_and_mul,
                )
                if pipeline is not None:
                    pipeline.free[b].record(pipeline.main)
        finally:
            try:
                if pipeline is not None:
                    pipeline.main.wait_stream(pipeline.side)
            finally:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                    old_reduction
                )
        return output.view(t, topk, hidden)


def _prepare_candidate(layer):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        _repack_moe_fp4_weight_for_marlin,
    )

    device = layer.w13_weight.device
    if layer.params_dtype != torch.bfloat16 or device.type != "cuda":
        raise ValueError("dequant prefill requires CUDA BF16 experts")
    h, i = layer.hidden_size, layer.intermediate_size_per_partition
    layouts = []
    for prefix, n, k in (("w13", 2 * i, h), ("w2", h, i)):
        weight = getattr(layer, prefix + "_weight")
        scale = getattr(layer, prefix + "_weight_scale")
        if (
            weight.dtype != torch.int32
            or not weight.is_contiguous()
            or weight.shape != (layer.num_local_experts, k // 16, n * 2)
            or scale.element_size() != 1
            or not scale.is_contiguous()
            or scale.numel() != layer.num_local_experts * n * k // 16
        ):
            raise ValueError(f"unexpected processed {prefix} weight/scale storage")
        key = (n, k, device)
        if key not in _LAYOUTS:
            perm = torch.empty(0, dtype=torch.int32, device=device)
            layout = discover_marlin_fp4_weight_layout(
                lambda w, n=n, k=k, perm=perm: _repack_moe_fp4_weight_for_marlin(
                    w,
                    num_experts=1,
                    size_n=n,
                    size_k=k,
                    perm=perm,
                ),
                n,
                k,
                device,
            )
            if layout is None:
                raise ValueError("Marlin repack layout validation failed")
            _LAYOUTS[key] = layout
        layouts.append(_LAYOUTS[key])
    globals_ = []
    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        gs = getattr(layer, name)
        if gs.dtype != torch.bfloat16 or gs.numel() != layer.num_local_experts:
            raise ValueError(f"expected one processed BF16 {name} per expert")
        # Use exactly Marlin's collapsed gate column, not checkpoint scales.
        gs = (gs.float() * (2.0**-119)).to(torch.bfloat16)
        if not torch.isfinite(gs).all():
            raise ValueError(f"non-finite {name}")
        globals_.append(gs)
    return NvFp4DequantMoE(*layouts, *globals_)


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
    global_ids = local + layer.local_expert_offset
    scores = torch.ones(local.shape, device=device, dtype=torch.float32) / layer.top_k
    # 512 < MIN_TOKENS and candidate is not attached yet: stock cannot recurse.
    expected, mapped = layer._marlin_expert_outputs(x, scores, global_ids)
    actual = candidate.expert_outputs(layer, x, mapped)
    valid = mapped >= 0
    expected, actual = expected[valid].float(), actual[valid].float()
    # Check each local slot, not just an aggregate hiding a bad expert.
    error = (actual - expected).norm(dim=-1)
    denominator = expected.norm(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
    # Identical rounding points leave only FP32 accumulation-order flips (~1e-4);
    # layout or scale bugs give O(1) errors. Keep margin so noise never disables.
    if not torch.isfinite(actual).all() or not torch.all(error / denominator <= 1e-2):
        raise ValueError("Marlin self-test exceeded relative L2 tolerance 1e-2")


@torch.no_grad()
def prepare(layer):
    """Best-effort load-time preparation; any failure disables this process.

    Every TP rank participates even after local failure, so a failed probe or
    self-test cannot leave peers waiting at the MIN vote. Previously prepared
    layers also consult the process-wide disable bit at dispatch time.
    """
    global _DISABLED, _SELF_TESTED
    candidate = None
    success = not _DISABLED
    try:
        layer._nvfp4_dequant = None
        if success:
            candidate = _prepare_candidate(layer)
            if not _SELF_TESTED:
                _self_test(layer, candidate)
                # Return the self-test's transient blocks before KV-pool sizing.
                torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        success = False
        logger.warning("Disabling Muse NVFP4 dequant prefill: %s", exc)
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
            layer._nvfp4_dequant = candidate
            _SELF_TESTED = True
        else:
            _DISABLED = True
            logger.warning("Muse NVFP4 dequant prefill disabled by TP preparation vote")
    except Exception as exc:  # noqa: BLE001 - optional path must fail closed
        _DISABLED = True
        logger.warning(
            "Disabling Muse NVFP4 dequant prefill after TP vote failure: %s", exc
        )
