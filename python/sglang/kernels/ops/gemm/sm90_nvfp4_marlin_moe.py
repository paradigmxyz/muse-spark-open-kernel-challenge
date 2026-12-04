"""SM90 wgmma expert GEMMs for NVFP4 Marlin MoE at large batches.

Marlin decodes a weight tile again for every block of at most 64 routes, so on prefill-sized batches the expert
GEMMs re-read and re-decode each expert's weights many times. The kernels in
csrc/gemm/marlin_moe/sm90_nvfp4_moe_wgmma.cuh take up to 128 routes of one expert per CTA, decode the weights in
registers straight into wgmma fragments, and read the Marlin bank as it is: no second weight copy, the same
BF16 weight values, FP32 accumulation and Marlin's output rounding (only the order of FP32 partial sums differs).

H200, Muse Spark NVFP4 experts (H = I = 4096, 32 experts per rank, top-8), the two expert GEMMs and the
activation against moe_wna16_marlin on the same bank: 0.48x the time at 8K-16K tokens, 0.52x at 3K, 0.60x at 753,
0.80-0.92x at 256, slower below about 200 tokens; error against an FP32 reference equal to Marlin's. Measured on
the previous SGLang base with these kernel binaries (identical SASS); see the PR description.

Smaller batches (the default gate starts at 512 tokens), other GPUs and other shapes keep Marlin. The kernels are
compiled and checked against Marlin on real weights at load (``self_test``), before any graph capture; the
dispatcher only reads shapes and that result.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.environ import envs
from sglang.srt.utils.startup_notes import add_startup_note

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# (hidden size, intermediate size, experts per rank, top-k): only the shape measured faster on H200, on purpose.
# The kernels build for any H, I % 256 == 0, E <= 32, power-of-two top-k, and the self-test guards correctness.
_SUPPORTED_SHAPES = {(4096, 4096, 32, 8)}
# Routes per chunk (kMaxRoutes in the kernel file).
_MAX_ROUTES = 128
# The route tables are built for batches of more than this many routed slots.
_MIN_SLOTS = 256
# Self-test: batch sizes (8192 runs the 128-route tiles and experts with several chunks), and the largest relative
# L2 distance to Marlin (measured 4-5e-4 on H200, where Marlin's own batch-to-batch difference is 1-4e-4).
_SELF_TEST_TOKENS = (512, 2048, 8192)
_SELF_TEST_MAX_REL_L2 = 2e-3

# Name of this path in the startup summary line.
_NOTE = "sm90 nvfp4 moe"
# Self-test result per shape key; a key that was never tested stays on Marlin.
_checked: dict = {}
# Banks the self-test declined, logged once each.
_declined: set = set()

Weights = Tuple[torch.Tensor, ...]  # w13, w13 scales, w13 global scales, w2, w2 scales, w2 global scales


@cache_once
def _module(hidden: int, inter: int, num_experts: int, topk: int) -> Module:
    args = make_cpp_args(hidden, inter, num_experts, topk)
    return load_jit(
        "sm90_nvfp4_moe_wgmma",
        *args,
        cuda_files=["gemm/marlin_moe/sm90_nvfp4_moe_wgmma.cuh"],
        cuda_wrappers=[("run", f"sglang::Sm90Nvfp4MarlinMoeWgmma<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _shape_key(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor, weights: Weights
) -> Optional[tuple]:
    """(H, I, E, topk) when the tensors are a BF16 batch and an NVFP4 Marlin bank of a supported shape."""
    w13, s13, gs13, w2, s2, gs2 = weights
    if hidden_states.dim() != 2 or topk_ids.dim() != 2 or w13.dim() != 3 or w2.dim() != 3:
        return None
    hidden, inter = hidden_states.shape[1], w2.shape[1] * 16
    num_experts, topk = w13.shape[0], topk_ids.shape[1]
    key = (hidden, inter, num_experts, topk)
    if key not in _SUPPORTED_SHAPES:
        return None
    if (
        hidden_states.dtype != torch.bfloat16
        or topk_ids.dtype != torch.int32
        or w13.dtype != torch.int32
        or w2.dtype != torch.int32
        or s13.dtype != torch.float8_e4m3fn
        or s2.dtype != torch.float8_e4m3fn
        or gs13.dtype != torch.bfloat16
        or gs2.dtype != torch.bfloat16
    ):
        return None
    if w13.shape != (num_experts, hidden // 16, 4 * inter) or w2.shape != (
        num_experts,
        inter // 16,
        2 * hidden,
    ):
        return None
    if s13.shape != (num_experts, hidden // 16, 2 * inter) or s2.shape != (
        num_experts,
        inter // 16,
        hidden,
    ):
        return None
    if gs13.shape != (num_experts,) or gs2.shape != (num_experts,):
        return None
    if not all(t.is_contiguous() for t in (hidden_states, topk_ids, *weights)):
        return None
    return key


def _is_sm90(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)


def _run(key: tuple, hidden_states: torch.Tensor, topk_ids: torch.Tensor, weights: Weights) -> torch.Tensor:
    hidden, inter, num_experts, topk = key
    num_tokens = hidden_states.shape[0]
    slots = num_tokens * topk
    max_chunks = min(num_experts, slots) + slots // _MAX_ROUTES
    device = hidden_states.device
    workspace = torch.empty(
        num_experts + num_experts * num_tokens + 2 * max_chunks + 1, dtype=torch.int32, device=device
    )
    inter_out = torch.empty((slots, inter), dtype=torch.bfloat16, device=device)
    out = torch.empty((slots, hidden), dtype=torch.bfloat16, device=device)
    w13, s13, gs13, w2, s2, gs2 = weights
    _module(*key).run(hidden_states, topk_ids, w13, s13, gs13, w2, s2, gs2, 0, workspace, inter_out, out)
    return out


def try_sm90_nvfp4_marlin_moe(
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    weights: Weights,
    *,
    num_global_experts: int,
) -> Optional[torch.Tensor]:
    """Expert outputs [num_tokens * topk, hidden] of a large batch, or None to keep Marlin.

    ``local_topk_ids`` [num_tokens, topk] int32 are this rank's expert ids (-1 for other ranks' experts);
    ``weights`` is the layer's Marlin bank (w13, its scales and global scales, then the same for w2). Rows of
    slots routed to other ranks are left undefined, as in the Marlin path. Reads shapes and the load-time
    self-test only, so a captured graph takes one path.
    """
    if not _checked or not envs.SGLANG_OPT_MARLIN_MOE_SM90_WGMMA.get():
        return None
    num_tokens, topk = local_topk_ids.shape
    slots = num_tokens * topk
    if slots <= _MIN_SLOTS:
        return None
    # Routes per expert, as Marlin's block size is chosen from (the global count, so the gate is the same at
    # every expert-parallel size).
    if slots < envs.SGLANG_OPT_MARLIN_MOE_SM90_WGMMA_MIN_ROUTES.get() * num_global_experts:
        return None
    key = _shape_key(hidden_states, local_topk_ids, weights)
    if key is None or not _checked.get(key, False):
        return None
    return _run(key, hidden_states, local_topk_ids, weights)


def _brief(e: Exception) -> str:
    """Exception type and its first line that names an error (compiler output is long)."""
    text = str(e)
    lines = [line.strip() for line in text.splitlines() if "error" in line.lower()]
    return f"{type(e).__name__}: {(lines[0] if lines else text)[:200]}"


def _describe(weights: Weights, hidden_size: int, top_k: int) -> str:
    tensors = ", ".join(
        f"{tuple(t.shape)} {t.dtype}" + ("" if t.is_contiguous() else " non-contiguous") for t in weights
    )
    return f"hidden {hidden_size}, top-k {top_k}, bank {tensors}"


def _rel_l2_to_reference(
    key: tuple,
    weights: Weights,
    *,
    num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_global_experts: int,
    reference: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Relative L2 distance to Marlin over this rank's routes at one batch size; inf if not finite.
    Its tensors die on return, so the caller's empty_cache() releases them on every path."""
    device = weights[0].device
    gen = torch.Generator(device=device).manual_seed(num_tokens)
    x = torch.randn(num_tokens, hidden_size, generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand(num_tokens, num_global_experts, generator=gen, device=device)
    topk_scores, topk_ids = scores.topk(top_k, dim=1)
    # The key is not in _checked until the test ends, so the reference runs Marlin.
    ref, local_ids = reference(x, topk_scores, topk_ids.to(torch.int32))
    out = _run(key, x, local_ids, weights).view_as(ref)
    local = local_ids >= 0
    a, b = out[local].float(), ref[local].float()
    if not bool(torch.isfinite(a).all()):
        return float("inf")
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


@torch.no_grad()
def self_test(
    weights: Weights,
    *,
    hidden_size: int,
    top_k: int,
    num_global_experts: int,
    reference: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
) -> bool:
    """Compile the kernels for this layer's shapes and compare them with Marlin on its weights; once per shape.

    ``reference(hidden_states, topk_scores, topk_ids)`` is the layer's Marlin path, returning the expert outputs
    [num_tokens, topk, hidden] and the local expert ids. Runs at load, before any graph capture. Any failure
    (compile error, a mismatch such as a bank without the BF16 bit order) leaves every batch on Marlin.
    """
    if not envs.SGLANG_OPT_MARLIN_MOE_SM90_WGMMA.get():
        return False
    device = weights[0].device
    if not _is_sm90(device):
        return False
    probe_x = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
    probe_ids = torch.empty((1, top_k), dtype=torch.int32, device=device)
    key = _shape_key(probe_x, probe_ids, weights)
    if key is None:
        desc = _describe(weights, hidden_size, top_k)
        if desc not in _declined:
            _declined.add(desc)
            logger.info("sm90 nvfp4 moe: unsupported bank (%s); Marlin only", desc)
            add_startup_note(_NOTE, f"off, unsupported bank ({desc})")
        return False
    if key in _checked:
        return _checked[key]

    ok, worst = False, float("nan")
    try:
        worst = 0.0
        for num_tokens in _SELF_TEST_TOKENS:
            rel = _rel_l2_to_reference(
                key,
                weights,
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                top_k=top_k,
                num_global_experts=num_global_experts,
                reference=reference,
            )
            worst = max(worst, rel)
            if not worst <= _SELF_TEST_MAX_REL_L2:
                break
        else:
            ok = True
    except Exception as e:  # never fail the load over an optional kernel
        logger.warning("sm90 nvfp4 moe: self-test failed (%s: %s); Marlin only", type(e).__name__, str(e))
        add_startup_note(_NOTE, f"off, self-test failed ({_brief(e)})")
    else:
        if ok:
            add_startup_note(_NOTE, f"on, rel_l2 {worst:.1e} to Marlin")
        else:
            add_startup_note(_NOTE, f"off, rel_l2 {worst:.1e} to Marlin (limit {_SELF_TEST_MAX_REL_L2:.0e})")
    _checked[key] = ok
    logger.info(
        "sm90 nvfp4 moe: self-test rel_l2=%.2e at T=%s -> %s",
        worst,
        ",".join(map(str, _SELF_TEST_TOKENS)),
        "enabled" if ok else "disabled",
    )
    torch.cuda.empty_cache()
    return ok
