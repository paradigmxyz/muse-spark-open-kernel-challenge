"""Large-M W4A16 MoE on SM90 over stock's Marlin NVFP4 expert bank (wgmma).

The arithmetic mirrors stock Marlin's, so the output tracks it. SM90 only:
:func:`prepare` refuses other GPUs.

One :class:`Workspace` per device holds every intermediate for up to ``max_tokens``
tokens (:func:`workspace_bytes`); allocate it once, before KV-cache sizing and CUDA
graph capture. :func:`prepare` builds a layer's TMA tensor maps over it, also before
capture. :func:`forward` launches kernels without a host sync, so it can be captured.
Up to ``max_tokens`` tokens its result is a workspace view, valid until the next
forward on the device; a longer batch runs in equal slices of at most ``max_tokens``
tokens and returns a new tensor, so the workspace size trades memory for speed.

A slim workspace (``slim=True``; :func:`prepare` loads the slim build for it)
runs SiLU as stock's fast-math activation computes it and keeps the down
projection BF16, which the finish multiplies by the norm weight in FP32 as the
GEMM otherwise does: y then shares a's arena unit (~139.3 KB per token).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# (local experts, hidden, intermediate, top-k) the kernels are written for: EP8 of 256.
SUPPORTED_SHAPES = frozenset({(32, 4096, 4096, 8)})
_ROUTE_BLOCK = 256  # expert slots per routing block
_UNIT_TOKENS = 128  # tokens per GEMM work unit
_ENTRIES = ("prepare", "route", "build_table", "gather", "gemm", "finish")


@cache_once
def _jit_module(
    num_experts: int, hidden: int, intermediate: int, top_k: int, slim: bool = False
) -> Module:
    args = make_cpp_args(num_experts, hidden, intermediate, top_k)
    # The slim build's one define; never --use_fast_math (its SiLU carries its own FTZ).
    slim_flags = {"extra_cuda_cflags": ["-DMUSE_SPARK_LARGE_M_SLIM=1"]} if slim else {}
    return load_jit(
        "marlin_moe_large_m_slim" if slim else "marlin_moe_large_m",
        *args,
        cuda_files=["muse_spark/marlin_moe_large_m.cuh"],
        cuda_wrappers=[(n, f"MarlinMoeLargeM<{args}>::{n}") for n in _ENTRIES],
        # cuTensorMapEncodeTiled is a driver API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
        **slim_flags,
    )


def supported(num_experts, hidden, intermediate, top_k, device) -> bool:
    """True for an instantiated shape on an SM90 CUDA device."""
    device = torch.device(device)
    return (
        not is_hip_runtime()
        and (num_experts, hidden, intermediate, top_k) in SUPPORTED_SHAPES
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def _require_sm90(device: torch.device) -> None:
    # Elsewhere the wgmma GEMM compiles to an empty body: refuse before loading it.
    if is_hip_runtime() or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("marlin_moe_large_m runs on SM90 GPUs only")


def fast_scales(w13_scale: torch.Tensor, w2_scale: torch.Tensor) -> bool:
    """Whether every block scale has its sign bit set (Marlin's stored form), which
    lets the kernel expand scales with one multiply-add. Reads the bank back: call it
    before capture."""
    return all(bool((s.view(torch.uint8) >= 0x80).all()) for s in (w13_scale, w2_scale))


def workspace_layout(
    max_tokens, num_experts=32, hidden=4096, top_k=8, slim=False
) -> dict:
    """(elements, bytes per element) of each workspace buffer."""
    slots = max_tokens * top_k
    blocks = -(-slots // _ROUTE_BLOCK)
    return {
        # [inter | a | -]: y (FP32) reuses a once the w13 GEMM has read it.
        # Slim: [inter | a], y (BF16) is a itself.
        "arena": ((2 if slim else 3) * slots * hidden, 2),
        "hist": (blocks * num_experts, 4),
        "prefix": (blocks * num_experts, 4),
        "counts": (num_experts, 4),
        "offs": (num_experts, 4),
        "toks": (slots, 4),
        "inv": (slots, 4),
        # 16-byte header + 12 bytes per work unit (expert, first row, rows): WgTab.
        "table": (16 + 12 * (-(-slots // _UNIT_TOKENS) + num_experts), 1),
        "out": (max_tokens * hidden, 2),
    }


def workspace_bytes(
    max_tokens, num_experts=32, hidden=4096, top_k=8, slim=False
) -> int:
    """Device bytes of one workspace: ~204.9 KB per token at the supported shape."""
    layout = workspace_layout(max_tokens, num_experts, hidden, top_k, slim)
    return sum(n * width for n, width in layout.values())


class Workspace:
    """All intermediates of a forward of 1..max_tokens tokens; shared by every layer."""

    def __init__(
        self, max_tokens, device, num_experts=32, hidden=4096, top_k=8, slim=False
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("allocate the MoE workspace before CUDA graph capture")
        self.max_tokens, self.hidden, self.top_k = max_tokens, hidden, top_k
        self.slim = slim
        layout = workspace_layout(max_tokens, num_experts, hidden, top_k, slim)
        dtypes = {1: torch.uint8, 2: torch.bfloat16, 4: torch.int32}
        for name, (n, width) in layout.items():
            setattr(self, name, torch.empty(n, dtype=dtypes[width], device=device))
        slots, cells = max_tokens * top_k, max_tokens * top_k * hidden
        self.inter = self.arena[:cells].view(slots, hidden)
        self.a = self.arena[cells : 2 * cells].view(slots, hidden)
        if slim:  # the w2 GEMM writes y over a, which the w13 GEMM has read
            self.y = self.a
        else:
            self.y = self.arena[cells:].view(torch.float32).view(slots, hidden)
        self.out = self.out.view(max_tokens, hidden)


class Bank(NamedTuple):
    """One layer's experts as the kernels read them (built by :func:`prepare`)."""

    module: Module
    w13: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # weight, scale, global
    w2: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    norm_weight: torch.Tensor
    local_start: torch.Tensor
    fast: bool
    num_ctas: int


def prepare(
    workspace: Workspace,
    w13_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w13_weight_scale_2: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    w2_weight_scale_2: torch.Tensor,
    norm_weight: torch.Tensor,
    local_expert_start: int,
    fast: Optional[bool] = None,
) -> Bank:
    """Bind one layer's Marlin bank (what stock's Marlin MoE runner reads) to
    ``workspace``; before capture. ``*_weight`` / ``*_weight_scale`` are the repacked
    int32 weights and E4M3 block scales, ``*_weight_scale_2`` the [E] global scales,
    ``norm_weight`` the post-expert norm weight [hidden], ``local_expert_start`` the
    global id of local expert 0."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare the MoE bank before CUDA graph capture")
    device = w13_weight.device
    _require_sm90(device)
    num_experts, intermediate = w13_weight.shape[0], w2_weight.shape[1] * 16
    module = _jit_module(
        num_experts, workspace.hidden, intermediate, workspace.top_k, workspace.slim
    )
    w13 = (w13_weight.view(torch.uint8), w13_weight_scale.view(torch.uint8))
    w2 = (w2_weight.view(torch.uint8), w2_weight_scale.view(torch.uint8))
    module.prepare(workspace.a, *w13, 1)
    module.prepare(workspace.inter, *w2, 2)
    if fast is None:
        fast = fast_scales(w13_weight_scale, w2_weight_scale)
    return Bank(
        module=module,
        w13=(*w13, w13_weight_scale_2.float().repeat_interleave(2).contiguous()),
        w2=(*w2, w2_weight_scale_2.float().contiguous()),
        norm_weight=norm_weight.float().contiguous(),
        local_start=torch.tensor(
            [local_expert_start], dtype=torch.int32, device=device
        ),
        fast=fast,
        num_ctas=torch.cuda.get_device_properties(device).multi_processor_count,
    )


def forward(x, topk_weights, topk_ids, bank: Bank, workspace: Workspace):
    """MoE output [T, hidden] (BF16) for x [T, hidden] (BF16), global top-k ids (int32;
    non-local ids are skipped) and weights (FP32), all contiguous, T >= 1. Returns a
    workspace view up to workspace.max_tokens tokens, else a new tensor filled slice
    by slice: each slice routes, gathers, multiplies and finishes its own tokens, and
    every token's row is computed on its own, so slicing does not change it."""
    ws, tokens = workspace, x.shape[0]
    if tokens < 1:
        raise ValueError(f"forward() needs at least one token, got {tokens}")
    if x.data_ptr() % 16:  # the gather reads x in 16-byte vectors
        raise ValueError("x must be 16-byte aligned")
    if tokens <= ws.max_tokens:
        return _forward_slice(x, topk_weights, topk_ids, bank, ws, ws.out[:tokens])
    out = torch.empty_like(x)
    pieces = -(-tokens // ws.max_tokens)
    bounds = [tokens * k // pieces for k in range(pieces + 1)]  # equal slices
    for i, j in zip(bounds, bounds[1:]):
        _forward_slice(x[i:j], topk_weights[i:j], topk_ids[i:j], bank, ws, out[i:j])
    return out


def _forward_slice(x, topk_weights, topk_ids, bank: Bank, ws: Workspace, out):
    m, slots = bank.module, x.shape[0] * ws.top_k
    blocks = -(-slots // _ROUTE_BLOCK)
    hist = ws.hist[: blocks * ws.counts.numel()].view(blocks, -1)
    prefix = ws.prefix[: blocks * ws.counts.numel()].view(blocks, -1)
    toks, inv = ws.toks[:slots], ws.inv[:slots]
    a, inter, y = ws.a[:slots], ws.inter[:slots], ws.y[:slots]
    m.route(topk_ids, bank.local_start, hist, prefix, ws.counts, ws.offs, toks, inv)
    m.build_table(ws.counts, ws.offs, ws.table)
    m.gather(x, toks, ws.offs, a)
    run = (bank.norm_weight, ws.table)
    m.gemm(a, *bank.w13, *run, inter, 1, bank.fast, bank.num_ctas)
    m.gemm(inter, *bank.w2, *run, y, 2, bank.fast, bank.num_ctas)
    if ws.slim:  # the finish forms y * norm weight from the BF16 y
        m.finish(inv, topk_weights, bank.norm_weight, y, out)
    else:
        m.finish(inv, topk_weights, y, out)
    return out
