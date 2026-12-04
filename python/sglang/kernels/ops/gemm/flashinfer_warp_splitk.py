"""Small-m BF16 GEMM on SM90 through FlashInfer's warp split-K kernel, for CUDA graphs.

``out[m, n] = x[m, k] @ w[n, k].T`` in BF16 with FP32 accumulation, for 1 to
``MAX_M`` tokens, on FlashInfer's dense warp split-K kernel
(``flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk``; its compute warps each hold
a k-slice's partial sums, reduced in shared memory). FlashInfer's public API declares
the kernel for SM100 / SM103; the module itself uses cp.async, ldmatrix and
``mma.sync`` only, and runs on sm_90a.

The tactic is FlashInfer's own ``default_tactic(m, n, k)``, an analytic rule over the
shape and the SM count. One rule is added: the grid must fit in one wave,
``(n / output_tile) * ceil(m / token_tile) <= SM count``. On H200 every measured shape
inside it beat cuBLAS and every measured loss lay outside it.

FlashInfer compiles one kernel per (m, n, k, tactic) on first use, which must not
happen inside CUDA-graph capture or while serving. So the kernels are built ahead:
:func:`precompile_flashinfer_warp_splitk` builds every token count for a weight before
capture, launches each once and checks it against ``F.linear``;
:func:`flashinfer_warp_splitk_tactic` then only looks a built kernel up (no import, no
compile). A build, launch or check that fails turns the path off for that weight shape
and device (one warning) instead of raising.

The path is on by default only on the devices it was measured on, each listed by a
``configs/flashinfer_warp_splitk/device_name=<name>.json`` that enables it;
``SGLANG_ENABLE_FLASHINFER_WARP_SPLITK=1`` / ``0`` forces it on (any SM90 GPU) / off.
It is off in deterministic inference and batch-invariant mode (the tactic depends on
m) and under an explicit ``--bf16-gemm-backend``. Kernels launch without programmatic
dependent launch (see ``PDL``).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import cache_once, is_hip_runtime
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "configs", "flashinfer_warp_splitk"
)

MAX_M = 32  # FlashInfer's token limit for this kernel: at most MAX_M builds per weight
# No programmatic dependent launch: with it the kernel starts before its predecessor
# ends and fills the SMs, which kept a kernel launched beside it on another stream
# (the Muse Spark MoE router) from being placed, and measured slower on H200. One
# value for the builds and the calls, so a call always finds a kernel that was built.
PDL = False
PROBE_TOL = 1e-2  # relative L2 error of a built kernel against F.linear

_run = None  # FlashInfer's run_warp_splitk_dense, bound by the first build
_ready: Dict[Tuple[int, int, int, int], object] = {}  # (device, m, n, k) -> tactic
_done: Set[Tuple[int, int, int]] = set()  # (n, k, device index): builds ran
# Fall back, never fail: a weight shape whose build, first launch or check failed is
# off on that device, with one warning, and is never built again.
_disabled: Dict[Tuple[int, int, int], str] = {}  # (n, k, device index) -> error
_logged: Set[tuple] = set()


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


@cache_once
def _is_sm90(device_index: int) -> bool:
    if is_hip_runtime():  # ROCm reports gfx90a (MI200) as capability (9, 0)
        return False
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def device_config_path(device_name: str) -> str:
    """The per-device config file for ``torch.cuda.get_device_name()``."""
    name = device_name.replace(" ", "_").replace("/", "_")
    return os.path.join(_CONFIG_DIR, f"device_name={name}.json")


@cache_once
def _device_config(device_index: int) -> Optional[dict]:
    path = device_config_path(torch.cuda.get_device_name(device_index))
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _mode_off_reason() -> Optional[str]:
    """Why the serving mode excludes the path, or None."""
    # Imported here: only these checks need the server's runtime state.
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    if is_batch_invariant_mode_enabled():
        return "batch-invariant mode"
    try:
        exec_cfg = get_exec()
    except ValueError:  # no server context (e.g. a standalone test): the defaults
        return None
    if exec_cfg.deterministic.enable_deterministic_inference:
        return "deterministic inference"
    if exec_cfg.kernel.bf16_gemm_backend != "auto":
        return f"--bf16-gemm-backend {exec_cfg.kernel.bf16_gemm_backend}"
    return None


def _off_reason(device_index: int) -> Optional[str]:
    """Why the path is off on the device, or None if it is on."""
    if not _is_sm90(device_index):
        return "not an SM90 CUDA GPU"
    forced = envs.SGLANG_ENABLE_FLASHINFER_WARP_SPLITK.get()
    if forced is None:
        config = _device_config(device_index)
        if config is None:
            return (
                "no device config (SGLANG_ENABLE_FLASHINFER_WARP_SPLITK=1 turns it on)"
            )
        if not config.get("enabled", False):
            return "disabled by its device config"
    elif not forced:
        return "SGLANG_ENABLE_FLASHINFER_WARP_SPLITK=0"
    return _mode_off_reason()


def flashinfer_warp_splitk_enabled(device: torch.device) -> bool:
    """Whether the path is on for ``device``: an SM90 GPU whose config file enables it,
    unless ``SGLANG_ENABLE_FLASHINFER_WARP_SPLITK`` forces it on or off, and not in
    deterministic inference, batch-invariant mode or an explicit BF16 GEMM backend."""
    return _off_reason(_device_index(device)) is None


def _weight_ok(w: torch.Tensor) -> bool:
    return (
        w.is_cuda
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and w.is_contiguous()
        and not w.requires_grad
        and w.data_ptr() % 32 == 0
    )


def can_use_flashinfer_warp_splitk(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether ``x @ w.T`` meets FlashInfer's operand rules, which raise instead of
    falling back: BF16, 2-D, contiguous and 32-byte aligned on one CUDA device, 1 to
    ``MAX_M`` tokens, no autograd. FlashInfer's tactic covers n and k."""
    if not (_weight_ok(w) and x.is_cuda and x.device == w.device):
        return False
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != w.shape[1]:
        return False
    return (
        1 <= x.shape[0] <= MAX_M
        and not x.requires_grad
        and x.is_contiguous()
        and x.data_ptr() % 32 == 0
    )


def flashinfer_warp_splitk_tactic(x: torch.Tensor, w: torch.Tensor) -> Optional[object]:
    """The tactic of the kernel :func:`precompile_flashinfer_warp_splitk` built and
    checked for ``x @ w.T``, or None: the caller keeps its existing path.

    A lookup only (no import, no compile, no device call), so it is safe inside
    CUDA-graph capture; a token count that was not built gives None."""
    if not _ready or not can_use_flashinfer_warp_splitk(x, w):
        return None
    if _mode_off_reason() is not None:
        return None
    n, k = w.shape
    return _ready.get((_device_index(x.device), x.shape[0], n, k))


def flashinfer_warp_splitk(
    x: torch.Tensor, w: torch.Tensor, tactic: object
) -> torch.Tensor:
    """``x @ w.T`` in BF16, with a tactic from :func:`flashinfer_warp_splitk_tactic`."""
    if _run is None:
        raise ValueError(
            "flashinfer_warp_splitk: call it only with a tactic from "
            "flashinfer_warp_splitk_tactic(x, w)"
        )
    out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
    _run(x, w.T, out, PDL, tactic)
    return out


def _ready_keys(n: int, k: int, device_index: int) -> list:
    return [key for key in _ready if key[0] == device_index and key[2:] == (n, k)]


def _disable(n: int, k: int, device_index: int, error: BaseException) -> None:
    for key in _ready_keys(n, k, device_index):
        del _ready[key]
    if (n, k, device_index) not in _disabled:
        _disabled[(n, k, device_index)] = f"{type(error).__name__}: {error}"
        logger.warning(
            "flashinfer_warp_splitk: off for a BF16 [%d, %d] weight on cuda:%d, which "
            "keeps the caller's existing path: %s: %s",
            n,
            k,
            device_index,
            type(error).__name__,
            error,
        )


def _build(w: torch.Tensor, ms: List[int]) -> List[Tuple[int, object]]:
    """Build, launch once and check the kernel of every token count in ``ms`` that
    FlashInfer's default tactic serves in one wave, and record it as ready. Runs on the
    weight's device; raises on any failure (the caller turns the path off)."""
    global _run
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
        default_tactic,
        run_warp_splitk_dense,
    )

    _run = run_warp_splitk_dense
    n, k = w.shape
    index = _device_index(w.device)
    num_sms = torch.cuda.get_device_properties(index).multi_processor_count
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(MAX_M, k, generator=gen).to(device=w.device, dtype=w.dtype)
    out = torch.empty(MAX_M, n, device=w.device, dtype=w.dtype)
    built = []
    for m in ms:
        try:
            # Reads the current device's SM count, so it runs on the weight's device.
            tactic = default_tactic(m, n, k)
        except ValueError:  # n, k or m outside FlashInfer's tiles
            break
        if (n // tactic.output_tile) * -(-m // tactic.token_tile) > num_sms:
            continue  # more than one wave
        run_warp_splitk_dense(x[:m], w.T, out[:m], PDL, tactic)
        torch.cuda.synchronize(index)
        ref = F.linear(x[:m], w).float()
        # .item() at start-up only, never inside a graph.
        err, scale = (out[:m].float() - ref).norm().item(), ref.norm().item()
        if not err <= PROBE_TOL * scale:  # also catches NaN
            raise RuntimeError(
                f"m {m}: relative L2 error {err / max(scale, 1e-30):.3g} against F.linear"
            )
        _ready[(index, m, n, k)] = tactic
        built.append((m, tactic))
    return built


def _describe(built: List[Tuple[int, object]]) -> str:
    """Token-count ranges that share a tactic, for the log line."""
    runs = []  # [first m, last m, tactic]
    for m, tactic in built:
        if runs and runs[-1][2] == tactic and runs[-1][1] == m - 1:
            runs[-1][1] = m
        else:
            runs.append([m, m, tactic])
    return "; ".join(
        f"m {a}-{b}: {dataclasses.astuple(t) if dataclasses.is_dataclass(t) else t}"
        for a, b, t in runs
    )


def _precompile(w: torch.Tensor, ms: Optional[Iterable[int]]) -> bool:
    index = _device_index(w.device)
    n, k = w.shape
    weight = (n, k, index)
    reason = _off_reason(index)
    if reason is None and not _weight_ok(w):
        reason = "not a contiguous, 32-byte aligned BF16 weight without autograd"
    built, seconds = None, 0.0
    if reason is None and weight not in _done and weight not in _disabled:
        _done.add(weight)
        ms = sorted({m for m in (ms or range(1, MAX_M + 1)) if 1 <= m <= MAX_M})
        start = time.perf_counter()
        try:
            with torch.cuda.device(index):
                built = _build(w, ms)
        except Exception as error:
            _disable(n, k, index, error)
        seconds = time.perf_counter() - start
    if reason is None and weight in _disabled:
        reason = f"a build failed: {_disabled[weight]}"
    if reason is None and not _ready_keys(n, k, index):
        reason = "no token count fits FlashInfer's tiles in one wave"
    if (weight, reason) not in _logged:
        _logged.add((weight, reason))
        if reason is not None:
            detail = f": {reason}"
        elif built:
            detail = (
                f", {len(built)} token counts built in {seconds:.1f} s, PDL {PDL} "
                f"({_describe(built)})"
            )
        else:
            detail = ""
        log = logger.info if _is_sm90(index) else logger.debug
        log(
            "flashinfer_warp_splitk: %s for a BF16 [%d, %d] weight on cuda:%d (%s)%s",
            "on" if reason is None else "off",
            n,
            k,
            index,
            torch.cuda.get_device_name(index),
            detail,
        )
    return reason is None


def precompile_flashinfer_warp_splitk(
    w: torch.Tensor, ms: Optional[Iterable[int]] = None
) -> bool:
    """Build every kernel :func:`flashinfer_warp_splitk_tactic` can return for the
    weight ``w`` on its device (token counts 1 to ``MAX_M``, or ``ms``), launch each
    once and check it against ``F.linear``, before CUDA-graph capture. Runs once per
    (n, k, device). Never raises: a failure turns the path off for this weight shape
    and device (one warning). Logs one line per (n, k, device) saying whether the path
    is on, and returns that."""
    try:
        return w.is_cuda and _precompile(w, ms)
    except Exception as error:  # start-up must not fail on an optional path
        if isinstance(w, torch.Tensor) and w.is_cuda and w.dim() == 2:
            _disable(*w.shape, _device_index(w.device), error)
        else:
            logger.warning(
                "flashinfer_warp_splitk: off: %s: %s", type(error).__name__, error
            )
        return False
