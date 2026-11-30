"""Capture-safe small-M native Marlin NVFP4 expert projections.

Each expert owns a fixed-capacity slot list; inactive experts require no GEMM
work. The kernels stream packed weights through a K64 asynchronous shared ring
and decode directly into BF16 tensor-core registers. No dense weight cache is
retained. Production preparation requires Hopper; the explicit SM89 override
exists solely for the portable validation kit.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

_NATIVE = {}
_BULK = {}
_BULK_ERRORS = {}
_SPLIT = {}
_SPLIT_ERRORS = {}
MAX_SPLIT_TOKENS = 8


def compile_decode_cubin(arch="sm_90a", *, bulk=False, split=False):
    from sglang.srt.layers.muse_spark.prefill_nvrtc import compile_cubin

    if bulk and split:
        raise ValueError("split-K uses ordinary transport")
    defines = (
        ("MUSE_DECODE_SPLIT=1",) if split else (("MUSE_DECODE_BULK=1",) if bulk else ())
    )
    return compile_cubin("decode_mma.cuh", arch, defines)


def prepare_native(device, *, allow_sm89=False):
    from sglang.srt.layers.muse_spark.prefill_nvrtc import Kernel

    device = torch.device(device)
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(index)
        if capability != (9, 0) and not (allow_sm89 and capability == (8, 9)):
            raise ValueError(
                "native Muse decode requires SM90 (SM89 test override only)"
            )
        if index not in _NATIVE:
            arch = "sm_90a" if capability == (9, 0) else "sm_89"
            blocks = 2 * torch.cuda.get_device_properties(index).multi_processor_count
            _NATIVE[index] = tuple(
                Kernel(
                    blocks,
                    source_name="decode_mma.cuh",
                    symbol=symbol,
                    threads=128,
                    arch=arch,
                )
                for symbol in ("muse_decode_w13", "muse_decode_w2")
            )
            if capability == (9, 0):
                try:
                    _BULK[index] = tuple(
                        Kernel(
                            blocks,
                            source_name="decode_mma.cuh",
                            symbol=symbol,
                            threads=128,
                            arch=arch,
                            defines=("MUSE_DECODE_BULK=1",),
                        )
                        for symbol in ("muse_decode_w13_bulk", "muse_decode_w2_bulk")
                    )
                except Exception as exc:  # noqa: BLE001 - optional compiler/driver path
                    # Optional transport: a compiler/driver failure must leave
                    # the independently compiled ordinary pair available.
                    _BULK_ERRORS[index] = str(exc)
            try:
                _SPLIT[index] = tuple(
                    Kernel(
                        blocks,
                        source_name="decode_mma.cuh",
                        symbol=symbol,
                        threads=128 if "_split" in symbol else 256,
                        arch=arch,
                        defines=("MUSE_DECODE_SPLIT=1",),
                    )
                    for symbol in (
                        "muse_decode_w13_split",
                        "muse_decode_w2_split",
                        "muse_decode_merge_w13",
                        "muse_decode_merge_w2",
                    )
                )
            except Exception as exc:  # noqa: BLE001 - optional compiler/driver path
                _SPLIT_ERRORS[index] = str(exc)


def available_split(device):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return index in _SPLIT


def available_transports(device):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return ("ordinary", "bulk") if index in _BULK else ("ordinary",)


def build_error(device, variant):
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    errors = _BULK_ERRORS if variant == "bulk" else _SPLIT_ERRORS
    return errors.get(index, "")[:240]


@triton.jit(do_not_specialize=["SIZE"])
def _muse_decode_route(
    Ids, Pairs, Counts, Calls, SIZE, B: tl.constexpr, INCREMENT: tl.constexpr
):
    expert = tl.program_id(0)
    slot = tl.arange(0, B)
    selected = (slot < SIZE) & (tl.load(Ids + slot, slot < SIZE, -1) == expert)
    rank = tl.cumsum(selected.to(tl.int32)) - 1
    tl.store(Pairs + expert * SIZE + rank, slot, selected)
    tl.store(Counts + expert, tl.sum(selected.to(tl.int32)))
    if INCREMENT:  # noqa: SIM102 - constexpr removes the pointer access when disabled
        if expert == 0:
            tl.atomic_add(Calls, 1, sem="relaxed")


@torch.library.custom_op(
    "sglang::muse_decode_route_out",
    mutates_args=("pairs", "counts", "calls"),
    device_types="cuda",
)
def _route_out(
    ids: Tensor, pairs: Tensor, counts: Tensor, calls: Tensor, increment: bool
) -> None:
    size = ids.numel()
    _muse_decode_route[(counts.numel(),)](
        ids,
        pairs,
        counts,
        calls,
        size,
        triton.next_power_of_2(size),
        increment,
        num_warps=4,
    )


@_route_out.register_fake
def _fake_route(ids, pairs, counts, calls, increment):
    return None


def warm_routes(device, expert_counts, calls):
    """Compile every serving routing bucket before graph capture/publication.

    SIZE is deliberately unspecialized (including divisibility attributes), so
    interior token counts use exactly these power-of-two bucket binaries.
    """
    with torch.cuda.device(device):
        for experts in sorted(set(expert_counts)):
            for size in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
                ids = torch.full((size,), -1, dtype=torch.int32, device=device)
                pairs = torch.empty((experts, size), dtype=torch.int32, device=device)
                counts = torch.empty((experts,), dtype=torch.int32, device=device)
                _route_out(ids, pairs, counts, calls, True)
        calls.zero_()
        torch.cuda.synchronize(device)


def _copy16_input(x):
    # A contiguous BF16 slice can still start two bytes into its allocation.
    # Check the real pointer inside the custom op; metadata alone cannot prove
    # alignment of imported storage. A clone uses the current capture stream.
    if x.data_ptr() % 16:
        return x.clone(memory_format=torch.contiguous_format)
    return x


@torch.library.custom_op(
    "sglang::muse_decode_project_out",
    mutates_args=("out",),
    device_types="cuda",
)
def _project_out(
    x: Tensor,
    w: Tensor,
    s: Tensor,
    gs: Tensor,
    pairs: Tensor,
    counts: Tensor,
    out: Tensor,
    divisor: int,
    fused: bool,
    bulk: bool = False,
) -> None:
    n = out.shape[-1] * (2 if fused else 1)
    kernels = _BULK if bulk else _NATIVE
    kernels[x.device.index][0 if fused else 1].run(
        (_copy16_input(x), w, s, gs, pairs, counts, out),
        (counts.numel(), pairs.shape[1], n, x.shape[-1], divisor),
        torch.cuda.current_stream(x.device).cuda_stream,
    )


@_project_out.register_fake
def _fake_project(x, w, s, gs, pairs, counts, out, divisor, fused, bulk=False):
    return None


@torch.library.custom_op(
    "sglang::muse_decode_split_out",
    mutates_args=("partials", "out"),
    device_types="cuda",
)
def _split_project_out(
    x: Tensor,
    w: Tensor,
    s: Tensor,
    gs: Tensor,
    pairs: Tensor,
    counts: Tensor,
    ids: Tensor,
    partials: Tensor,
    out: Tensor,
    divisor: int,
    fused: bool,
) -> None:
    kernels = _SPLIT[x.device.index]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    projection = 0 if fused else 1
    kernels[projection].run(
        (_copy16_input(x), w, s, gs, pairs, counts, partials),
        (counts.numel(), pairs.shape[1], partials.shape[-1], x.shape[-1], divisor),
        stream,
    )
    kernels[projection + 2].run(
        (partials, ids, gs, out),
        (ids.numel(), out.shape[-1], counts.numel()),
        stream,
    )


@_split_project_out.register_fake
def _fake_split_project(x, w, s, gs, pairs, counts, ids, partials, out, divisor, fused):
    return None


def scratch_bytes(tokens, topk, experts, hidden, intermediate, *, split=False):
    """Peak call-owned tensor bytes, excluding returned slot outputs.

    The output itself adds 2*T*topk*hidden bytes. Allocator rounding and compiler
    workspace are excluded. No tensor here persists across calls or layers.
    """
    slots = tokens * topk
    base = 2 * slots * intermediate + 4 * experts * slots + 4 * experts + 8
    if split:
        # Partial13 dies before partial2 is allocated, on the same CUDA stream.
        base += max(16 * slots * intermediate, 8 * slots * hidden)
    return base


def evaluate(layer, meta, x, local_ids):
    """Return BF16 [T, topk, H] slot outputs; remote slots are unspecified.

    Preparation validates resident weights and shapes before graph capture.
    Routing uses only device values and fixed allocation/launch shapes, including
    the all-remote case and repeated local expert IDs in different route slots.
    """
    slots = local_ids.numel()
    experts = layer.num_local_experts
    pairs = torch.empty((experts, slots), dtype=torch.int32, device=x.device)
    counts = torch.empty((experts,), dtype=torch.int32, device=x.device)
    calls = getattr(meta, "_mdk_calls", None)
    increment = calls is not None
    if calls is None:
        calls = torch.empty((), dtype=torch.int64, device=x.device)
    _route_out(local_ids, pairs, counts, calls, increment)
    act = x.new_empty((slots, layer.intermediate_size_per_partition))
    down = x.new_empty((slots, x.shape[-1]))
    tokens = x.shape[0]
    request_split = bool(
        getattr(meta, "_mdk_split_k", False)
        or any(lo <= tokens <= hi for lo, hi in getattr(meta, "_mdk_split_buckets", ()))
    )
    split = (
        request_split
        and tokens <= MAX_SPLIT_TOKENS
        and x.device.index in _SPLIT
        and x.shape[-1] % 128 == 0
        and layer.intermediate_size_per_partition % 128 == 0
    )
    if split:
        partials = torch.empty(
            (slots, 2, 2 * layer.intermediate_size_per_partition),
            dtype=torch.float32,
            device=x.device,
        )
        _split_project_out(
            x,
            layer.w13_weight,
            layer.w13_weight_scale.view(torch.uint8),
            meta.gs13,
            pairs,
            counts,
            local_ids,
            partials,
            act,
            local_ids.shape[1],
            True,
        )
        del partials
        partials = torch.empty(
            (slots, 2, x.shape[-1]), dtype=torch.float32, device=x.device
        )
        _split_project_out(
            act,
            layer.w2_weight,
            layer.w2_weight_scale.view(torch.uint8),
            meta.gs2,
            pairs,
            counts,
            local_ids,
            partials,
            down,
            1,
            False,
        )
        return down.view(tokens, local_ids.shape[1], x.shape[-1])
    bulk = getattr(meta, "_mdk_transport", "ordinary") == "bulk"
    _project_out(
        x,
        layer.w13_weight,
        layer.w13_weight_scale.view(torch.uint8),
        meta.gs13,
        pairs,
        counts,
        act,
        local_ids.shape[1],
        True,
        bulk,
    )
    _project_out(
        act,
        layer.w2_weight,
        layer.w2_weight_scale.view(torch.uint8),
        meta.gs2,
        pairs,
        counts,
        down,
        1,
        False,
        bulk,
    )
    return down.view(x.shape[0], local_ids.shape[1], x.shape[-1])
