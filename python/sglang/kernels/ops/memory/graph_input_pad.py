# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Copy int32 or int64 graph inputs and pad int64 tails with zero or a sentinel.

One CUDA launch accepts up to 16 slots of at most 8192 elements each, with
independent writes and at least two padded tails. The registry handles other
layouts, ROCm, target mismatches and JIT failures. Only the module is cached.
"""

import torch

from sglang.kernels.jit.utils import cache_once, get_jit_cuda_arch, load_jit


@cache_once
def _jit_copy_pad_module(device, major, minor, suffix):
    if torch.version.hip or (major, minor) != torch.cuda.get_device_capability(device):
        return None
    try:
        return load_jit(
            "graph_input_copy_pad",
            major,
            minor,
            suffix,
            cuda_files=["memory/graph_input_pad.cuh"],
            cuda_wrappers=[("run", "sglang::graph_input_pad::run")],
        )
    except Exception:
        # The registry has separate padding and copy steps if the kernel fails to load.
        return None


def _is_plain_strided(tensor):
    """Raw storage bypasses tensor overrides and lazy negation."""
    return (
        type(tensor) is torch.Tensor
        and not tensor.is_neg()
        and tensor.layout == torch.strided
    )


def try_fill_padded(slots, fb, ctx, skip_slots):
    """Fill from fb at ctx's sizes, except for slots staged in skip_slots.

    Return True when done (only the post-fill hooks remain), or False before
    any write, leaving the slots to the registry's phases.
    """
    from sglang.srt.model_executor.cuda_graph_buffer_registry import PaddingPolicy

    device = None
    resets = 0
    sources, destinations, metadata, cpu = [], [], [], []
    for slot in slots.values():
        dst = slot.buffer
        if not slot.enabled or dst is None or slot.name in skip_slots:
            continue
        # Only the built-in mrope_positions column slice joins the launch; other
        # source_fn or slice_fn callbacks take the registry's phases.
        column_slice = (
            slot.slice_fn is not None
            and slot.name == "mrope_positions"
            and getattr(slot.slice_fn, "__module__", None) == PaddingPolicy.__module__
        )
        if slot.source_fn is not None or (
            slot.slice_fn is not None and not column_slice
        ):
            return False
        src = getattr(fb, slot.name, None) if slot.copy_from_fb else None
        if not isinstance(src, torch.Tensor):
            src = None
        raw = slot._raw_n(ctx.raw_bs, ctx.raw_num_tokens)
        padded = slot._padded_n(ctx.padded_bs, ctx.padded_num_tokens)
        if dst.device.type == "cpu":
            if slot.slice_fn is not None or (
                src is not None and src.device.type != "cpu"
            ):
                return False
            cpu.append((slot, src, raw, padded))
            continue
        reset = raw < padded and slot.padding_policy in (
            PaddingPolicy.ZERO,
            PaddingPolicy.FILL_SENTINEL,
        )
        if src is None and not reset:
            continue
        if device is None:
            if not dst.is_cuda or dst.numel() > 8192:
                return False
            device = dst.get_device()
            if device != torch.cuda.current_device():
                return False
        if (
            dst.dtype is not torch.int64
            or not _is_plain_strided(dst)
            or (src is not None and not _is_plain_strided(src))
        ):
            return False
        value = (
            slot.pad_value
            if reset and slot.padding_policy is PaddingPolicy.FILL_SENTINEL
            else 0
        )
        if not isinstance(value, int) or not -(1 << 63) <= value < (1 << 63):
            return False
        resets += reset
        sources.append(dst if src is None else src)
        destinations.append(dst)
        metadata.extend(
            (
                raw,
                padded if reset else raw,
                int(column_slice) | (2 if src is not None else 0),
                int(value),
            )
        )
    if resets < 2:
        return False
    arch = get_jit_cuda_arch()
    module = _jit_copy_pad_module(device, arch.major, arch.minor, arch.suffix)
    if module is None or not module.run(destinations, sources, metadata):
        return False
    for slot, src, raw, padded in cpu:
        slot.reset_padding(raw, padded)
    for slot, src, raw, padded in cpu:
        if src is not None:
            dst = slot.buffer if slot.axis == "none" else slot.buffer[:raw]
            dst.copy_(src)
    return True
