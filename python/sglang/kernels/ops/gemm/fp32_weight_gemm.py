"""Skinny GEMM with an FP32 weight on SM90 (e.g. an MoE router), one kernel per call.

``out[m, n] = x[m, k] @ w[n, k].T`` in FP32, for an FP32 ``w`` read in place
(row-major: no copy and no cached BF16 planes) and ``x`` in FP32 (up to
``F0_FP32X_MAX_M`` tokens) or BF16 (up to ``MAX_M``). Kernels:
``csrc/gemm/fp32_weight_gemm.cuh``. Two families:

- F0: CUDA-core FFMA, exact FP32 products and FP32 sums; FP32 or BF16 ``x``. Used
  for FP32 ``x`` and for m <= ``F0_MAX_M``.
- F1h: ``mma.sync`` on the BF16 hi / lo planes of ``w`` (hi = bf16(w),
  lo = bf16(w - hi)), split in registers; BF16 ``x``; FP32 accumulation. The planes
  are bit-identical to those of a two-GEMM split-BF16 path.

Split-K runs across a thread-block cluster and is reduced through distributed shared
memory in a fixed order (each CTA pushes its slice into the owner's inbox with
st.async), so the result is deterministic for a given (m, n, k). It is not batch
invariant: the configuration depends on m. The configuration (rows per CTA, CTAs per
cluster along k, tokens per pass) is the argmin of one time model over
(m, n, k, x dtype) and the device (SM count, clusters resident at one CTA per SM):
:func:`choose_config`.

With programmatic dependent launch (SM90), each CTA issues its first weight loads
before ``griddepcontrol.wait``, so ``w`` must not be written by the kernel that runs
just before this one on the stream (weights normally are not); ``x`` is read and the
output written only after the wait. The kernel lets its dependents launch before its
stores, so a consumer launched with PDL must execute ``griddepcontrol.wait`` before
it reads the output, as SGLang's PDL kernels do.

The path is on by default only on the devices it was measured on, each listed by a
``configs/fp32_weight_gemm/device_name=<name>.json`` that enables it;
``SGLANG_ENABLE_FP32_WEIGHT_GEMM=1`` / ``0`` forces it on (any SM90 GPU) / off.
:func:`can_use_fp32_weight_gemm` is the predicate; anything outside it stays on the
caller's existing path. Each instantiation is one JIT module whose function
attributes are set per device: call :func:`precompile_fp32_weight_gemm` for the
weight's device before CUDA-graph capture. A module that fails to build turns the path
off for that weight shape and device (one warning) instead of raising.

The op is for eager execution and CUDA-graph capture. It is not registered as a torch
custom op, so ``torch.compile`` breaks the graph around it.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "configs", "fp32_weight_gemm"
)

# Compile-time variants, mirrored from the .cuh.
F0_TOKENS = (1, 2, 4, 8, 16, 32)  # F0: tokens per pass (x rows past m are zero)
F0_TOKENS_R32 = (1, 2, 4, 8)  # F0 with 32 rows per CTA (more would spill)
F1H_TILES = (1, 2, 4, 8)  # F1h: 8-token mma tiles per pass
F1H_GROUP_TILES = 4  # F1h above 8 tiles: passes of 4 tiles, x double-buffered
ROW_TILES = (1, 2)  # 16 or 32 weight rows per CTA
SPLITS = (1, 2, 4, 8, 16)  # CTAs per cluster along k
THREADS = 256
WARPS = THREADS // 32
CHUNK_K = 32
W_LOADS = 16  # 16-B weight loads in flight per lane
X_PAD = 64
SMEM_MAX = 227 * 1024

MAX_M = 64  # above: the caller's existing path (this structure is slower there)
F0_MAX_M = 8  # BF16 x: F0 up to here, F1h above
F0_FP32X_MAX_M = 8  # FP32 x is served (by F0) only up to here

# The time model: FIXED + max(DRAM time of W, one CTA's ingest of W + x, one CTA's
# math) + the cross-CTA reduce. Constants measured on an H200; the SM count and the
# cluster occupancy come from the device.
DRAM_BYTES_PER_S = 4.3e12  # streaming read rate at 8-70 MB
SM_INGEST_BYTES_PER_S = 57e9  # one CTA's ingest with ~64 KB of loads in flight
FFMA_PER_S_PER_SM = 128 * 1.75e9 * 0.27  # sustained FFMA issue of the F0 loop
MMA_PER_S_PER_SM = 0.57 * 1.75e9  # m16n8k16 BF16 mma.sync per SM
FIXED_S = 2.6e-6  # launch, first byte, tail and store
REDUCE_FIXED_S = 0.45e-6  # the cluster reduce at m <= 8
REDUCE_PER_TOKEN_S = 0.04e-6  # its growth per token above 8


@dataclasses.dataclass(frozen=True)
class Fp32GemmConfig:
    family: str  # "f0" (FFMA) or "f1h" (hi / lo mma.sync)
    rows: int  # R: weight rows per CTA (16 or 32)
    split: int  # S: CTAs per cluster, each a 1/S slice of k
    tiles: int  # F0: tokens per pass; F1h: 8-token tiles per pass
    groups: int  # passes over the tokens (F1h; F0 is 1)
    smem: int  # dynamic shared memory, bytes
    est_us: float  # the time model's estimate (a diagnostic)


def _depth(rows: int) -> int:
    return W_LOADS // (4 * (rows // 16))


def smem_bytes(
    family: str,
    x_bytes: int,
    rows: int,
    split: int,
    k: int,
    m: int,
    tiles: int,
    groups: int,
) -> int:
    """Dynamic shared memory of one launch (make_layout in the .cuh)."""
    tok_rows = tiles if family == "f0" else 8 * tiles
    x_row = k // split // WARPS * x_bytes + X_PAD
    x_warp = (2 if groups > 1 else 1) * tok_rows * x_row
    x_total, wp_total = WARPS * x_warp, WARPS * tok_rows * (rows + 4) * 4
    # One token group: the warp partials alias the x region.
    red_off = max(x_total, wp_total) if groups == 1 else x_total + wp_total
    per = -(-(m * rows // 4) // split)
    red = 0 if split == 1 else split * per * 16
    bar_off = -(-(red_off + red) // 16) * 16
    return bar_off + (16 if split > 1 else 0)


def _tokens(family: str, m: int, rows: int) -> List[Tuple[int, int]]:
    """(tiles, groups) candidates for m tokens, one pass first."""
    if family == "f0":
        sizes = F0_TOKENS if rows == 16 else F0_TOKENS_R32
        return [(t, 1) for t in sizes if t >= m][:1]
    nt = -(-m // 8)
    out = [(next(t for t in F1H_TILES if t >= nt), 1)] if nt <= F1H_TILES[-1] else []
    for t in (F1H_GROUP_TILES, F1H_GROUP_TILES // 2):
        if nt > t:
            out.append((t, -(-m // (8 * t))))
    return out


def _weight_reads(k: int, rows: int, split: int, groups: int) -> int:
    """W streams once, or once per token pass when the register ring wraps."""
    return groups if k // split // WARPS // CHUNK_K > _depth(rows) else 1


def ingest_bytes(
    family: str,
    m: int,
    n: int,
    k: int,
    x_bytes: int,
    rows: int,
    split: int,
    tiles: int,
    groups: int,
) -> float:
    """Bytes one CTA pulls into its SM: its W slice (with re-reads) and its x slice."""
    ctas = n // rows * split
    m_pad = tiles if family == "f0" else 8 * tiles * groups
    w_bytes = _weight_reads(k, rows, split, groups) * n * k * 4 / ctas
    return w_bytes + m_pad * (k // split) * x_bytes


def estimate_s(
    family: str,
    m: int,
    n: int,
    k: int,
    x_bytes: int,
    rows: int,
    split: int,
    tiles: int,
    groups: int,
) -> float:
    """The time model, in seconds."""
    m_pad = tiles if family == "f0" else 8 * tiles * groups
    t_dram = n * k * 4 / DRAM_BYTES_PER_S
    t_ingest = (
        ingest_bytes(family, m, n, k, x_bytes, rows, split, tiles, groups)
        / SM_INGEST_BYTES_PER_S
    )
    if family == "f0":
        t_math = rows * (k // split) * m_pad / FFMA_PER_S_PER_SM
    else:
        t_math = 2 * (rows // 16) * (m_pad // 8) * (k // split // 16) / MMA_PER_S_PER_SM
    t_red = 0.0
    if split > 1:
        t_red = REDUCE_FIXED_S + REDUCE_PER_TOKEN_S * max(0, m - 8)
    return FIXED_S + max(t_dram, t_ingest, t_math) + t_red


def choose_config(
    m: int,
    n: int,
    k: int,
    x_dtype: torch.dtype,
    num_sms: int,
    max_clusters: Dict[int, int],
) -> Optional[Fp32GemmConfig]:
    """The fastest feasible configuration by the time model, or None.

    Feasible: n a multiple of R, every warp a whole number of weight passes
    (k % (8 * 32 * depth * S) == 0), at most ``num_sms`` CTAs, shared memory within
    the opt-in limit, and every cluster resident at once at one CTA per SM
    (``max_clusters``: {S: clusters of S CTAs the device holds at once}). Within 1% of
    the best estimate, fewer bytes into each SM wins, then larger R.
    """
    if m < 1 or m > MAX_M:
        return None
    if x_dtype == torch.float32:
        if m > F0_FP32X_MAX_M:
            return None
        family = "f0"
    elif x_dtype == torch.bfloat16:
        family = "f0" if m <= F0_MAX_M else "f1h"
    else:
        return None
    x_bytes = x_dtype.itemsize
    best, best_key = None, None
    for r in (16 * t for t in ROW_TILES):
        if n % r:
            continue
        clusters = n // r
        for s in SPLITS:
            if k % (WARPS * CHUNK_K * _depth(r) * s) or clusters * s > num_sms:
                continue
            if s > 1 and clusters > max_clusters.get(s, 0):
                continue
            for tiles, groups in _tokens(family, m, r):
                smem = smem_bytes(family, x_bytes, r, s, k, m, tiles, groups)
                if smem > SMEM_MAX:
                    continue
                est = estimate_s(family, m, n, k, x_bytes, r, s, tiles, groups)
                key = (
                    est,
                    ingest_bytes(family, m, n, k, x_bytes, r, s, tiles, groups),
                    -r,
                )
                if (
                    best is None
                    or est < best_key[0] * 0.99
                    or (est <= best_key[0] * 1.01 and key[1:] < best_key[1:])
                ):
                    best = Fp32GemmConfig(family, r, s, tiles, groups, smem, est * 1e6)
                    best_key = key
    return best


def module_keys(
    n: int, k: int, num_sms: int, max_clusters: Dict[int, int]
) -> List[Tuple[bool, torch.dtype, int, int]]:
    """The (F1h, x dtype, row tiles, tiles) instantiations :func:`choose_config` picks
    for an [n, k] weight over every token count it serves, in both x dtypes."""
    keys = set()
    for x_dtype, max_m in ((torch.bfloat16, MAX_M), (torch.float32, F0_FP32X_MAX_M)):
        for m in range(1, max_m + 1):
            cfg = choose_config(m, n, k, x_dtype, num_sms, max_clusters)
            if cfg is not None:
                keys.add((cfg.family == "f1h", x_dtype, cfg.rows // 16, cfg.tiles))
    return sorted(keys, key=str)


def load_module(
    f1h: bool, x_dtype: torch.dtype, row_tiles: int, tiles: int, use_pdl: bool
) -> Module:
    """Build (or load from the JIT cache) one instantiation. No device calls."""
    args = make_cpp_args(f1h, x_dtype, row_tiles, tiles, use_pdl)
    cls = f"Fp32WeightGemm<{args}>"
    return load_jit(
        "fp32_weight_gemm",
        *args,
        cuda_files=["gemm/fp32_weight_gemm.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("configure", f"{cls}::configure"),
            ("smem_bytes", f"{cls}::smem_bytes"),
        ],
    )


@cache_once
def _module(
    f1h: bool, x_dtype: torch.dtype, row_tiles: int, tiles: int, use_pdl: bool
) -> Module:
    return load_module(f1h, x_dtype, row_tiles, tiles, use_pdl)


@cache_once
def _device_module(
    f1h: bool,
    x_dtype: torch.dtype,
    row_tiles: int,
    tiles: int,
    use_pdl: bool,
    device_index: int,
) -> Module:
    """The module with its function attributes set on ``device_index``. Its run() sets
    them too; doing it here keeps the device calls out of the first launch and out of
    graph capture, and lets a failure fall back."""
    module = _module(f1h, x_dtype, row_tiles, tiles, use_pdl)
    # Function attributes are per device, and the calling thread may sit on another
    # device (a new thread starts on device 0).
    with torch.cuda.device(device_index):
        module.configure(device_index)
    return module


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


def _off_reason(device_index: int) -> Optional[str]:
    """Why the path is off on the device, or None if it is on."""
    if not _is_sm90(device_index):
        return "not an SM90 CUDA GPU"
    forced = envs.SGLANG_ENABLE_FP32_WEIGHT_GEMM.get()
    if forced is not None:
        return None if forced else "SGLANG_ENABLE_FP32_WEIGHT_GEMM=0"
    config = _device_config(device_index)
    if config is None:
        return "no device config (SGLANG_ENABLE_FP32_WEIGHT_GEMM=1 turns it on)"
    return None if config.get("enabled", False) else "disabled by its device config"


def fp32_weight_gemm_enabled(device: torch.device) -> bool:
    """Whether the path is on for ``device``: an SM90 GPU whose config file enables it,
    unless ``SGLANG_ENABLE_FP32_WEIGHT_GEMM`` forces it on or off."""
    return _off_reason(_device_index(device)) is None


def _probe_clusters(device_index: int) -> Dict[int, int]:
    from sglang.kernels.jit.utils.occupancy import (
        NoSchedulableClustersError,
        get_max_active_clusters,
    )

    clusters = {}
    with torch.cuda.device(device_index):  # the probe asks the current device
        for s in SPLITS[1:]:
            try:
                clusters[s] = int(get_max_active_clusters(s, 1))
            except NoSchedulableClustersError:  # e.g. no 16-wide clusters on this part
                clusters[s] = 0
    return clusters


@cache_once
def device_info(device_index: int) -> Tuple[int, Dict[int, int]]:
    """(SM count, {cluster size: clusters resident at once at one CTA per SM})."""
    num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    # The probe runs in a worker thread, as precompile's builds do: a CUDA error it
    # raises stays that thread's last error, not this thread's, where the next launch
    # check would report it after the caller has fallen back.
    with ThreadPoolExecutor(max_workers=1) as ex:
        clusters = ex.submit(_probe_clusters, device_index).result()
    return num_sms, clusters


@cache_once
def _config(
    m: int, n: int, k: int, x_dtype: torch.dtype, device_index: int
) -> Optional[Fp32GemmConfig]:
    return choose_config(m, n, k, x_dtype, *device_info(device_index))


# Fall back, never fail: a kernel module that fails to build (or to set its function
# attributes) turns the path off, with one warning, for the weight shape and device
# that needed it, and is never tried again, so nothing builds inside graph capture.
_disabled: Set[Tuple[int, int, int]] = set()  # (n, k, device index)
_failed_modules: Set[tuple] = set()  # (F1h, x dtype, row tiles, tiles, PDL)


def _disable(
    n: int, k: int, device_index: int, key: Optional[tuple], error: BaseException
) -> None:
    if key is not None:
        _failed_modules.add(key)
    if (n, k, device_index) not in _disabled:
        _disabled.add((n, k, device_index))
        logger.warning(
            "fp32_weight_gemm: off for an FP32 [%d, %d] weight on cuda:%d, which keeps "
            "the caller's existing path: %s: %s",
            n,
            k,
            device_index,
            type(error).__name__,
            error,
        )


def _ready_module(key: tuple, device_index: int) -> Module:
    if key in _failed_modules:
        raise RuntimeError(f"kernel module {key} failed to build before")
    return _device_module(*key, device_index)


def _plan(
    m: int, n: int, k: int, x_dtype: torch.dtype, device_index: int
) -> Optional[Tuple[Fp32GemmConfig, Module]]:
    """The configuration for ``x[m, k] @ w[n, k].T`` and its module (built and
    configured on first use), or None where the op does not serve it."""
    if (n, k, device_index) in _disabled:
        return None
    key = None
    try:
        cfg = _config(m, n, k, x_dtype, device_index)
        if cfg is None:
            return None
        key = (cfg.family == "f1h", x_dtype, cfg.rows // 16, cfg.tiles)
        key += (is_arch_support_pdl(),)
        return cfg, _ready_module(key, device_index)
    except Exception as error:
        _disable(n, k, device_index, key, error)
        return None


def can_use_fp32_weight_gemm(x: torch.Tensor, w: torch.Tensor) -> bool:
    """Whether :func:`fp32_weight_gemm` serves ``x @ w.T``.

    Otherwise the caller keeps its existing path."""
    if not (x.is_cuda and w.is_cuda and x.device == w.device):
        return False
    if x.dim() != 2 or w.dim() != 2 or x.shape[1] != w.shape[1]:
        return False
    if w.dtype != torch.float32:
        return False
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        return False
    m = x.shape[0]
    if x.dtype == torch.float32:
        if m > F0_FP32X_MAX_M:
            return False
    elif x.dtype != torch.bfloat16:
        return False
    if m > MAX_M or not (x.is_contiguous() and w.is_contiguous()):
        return False
    if x.data_ptr() % 16 or w.data_ptr() % 16:
        return False
    if not fp32_weight_gemm_enabled(x.device):
        return False
    if m == 0:
        return True
    n, k = w.shape
    return _plan(m, n, k, x.dtype, _device_index(x.device)) is not None


def fp32_weight_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w.T`` in FP32 (see the module docstring). Call only where
    :func:`can_use_fp32_weight_gemm` holds."""
    m = x.shape[0]
    n, k = w.shape
    if m == 0:
        return torch.empty((0, n), dtype=torch.float32, device=x.device)
    plan = _plan(m, n, k, x.dtype, _device_index(x.device)) if x.is_cuda else None
    if plan is None:
        raise ValueError(
            f"fp32_weight_gemm does not serve x {tuple(x.shape)} {x.dtype} on "
            f"{x.device} @ w {tuple(w.shape)} {w.dtype}: call it only where "
            "can_use_fp32_weight_gemm(x, w) holds"
        )
    cfg, module = plan
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    module.run(x, w, out, cfg.split, cfg.groups)
    return out


_precompiled: Dict[Tuple[int, int, int], int] = {}  # (n, k, device index) -> modules
_logged: Set[tuple] = set()


def _build_modules(n: int, k: int, device_index: int, threads: int) -> int:
    """Build and configure every module the predicate can pick for an [n, k] weight on
    the device; a failure turns the path off for it (no exception)."""
    try:
        use_pdl = is_arch_support_pdl()
        keys = [
            (*key, use_pdl) for key in module_keys(n, k, *device_info(device_index))
        ]
    except Exception as error:
        _disable(n, k, device_index, None, error)
        return 0

    def build(key):
        # A pool thread starts on device 0: build and configure on the weight's device.
        with torch.cuda.device(device_index):
            _ready_module(key, device_index)

    with ThreadPoolExecutor(max_workers=max(1, min(threads, len(keys)))) as ex:
        futures = [(key, ex.submit(build, key)) for key in keys]
    for key, future in futures:
        if future.exception() is not None:
            _disable(n, k, device_index, key, future.exception())
    return len(keys)


def precompile_fp32_weight_gemm(
    n: int, k: int, device: Optional[torch.device] = None, threads: int = 8
) -> bool:
    """Build every kernel the predicate can pick for an [n, k] weight on ``device`` (BF16
    x up to ``MAX_M`` tokens, FP32 x up to ``F0_FP32X_MAX_M``) and set its function
    attributes there, so that nothing compiles inside CUDA-graph capture. Runs once per
    (n, k, device); processes that share the JIT cache build each module once. Never
    raises: a failed build turns the path off for this weight on this device. Logs one
    line per (n, k, device) saying whether the path is on, and returns that."""
    index = _device_index(device if device is not None else torch.device("cuda"))
    weight = (n, k, index)
    reason = _off_reason(index)
    if reason is None and weight not in _precompiled and weight not in _disabled:
        _precompiled[weight] = _build_modules(n, k, index, threads)
    if reason is None and weight in _disabled:
        reason = "a kernel module failed to build (see the warning)"
    if (weight, reason) not in _logged:
        _logged.add((weight, reason))
        log = logger.info if _is_sm90(index) else logger.debug
        log(
            "fp32_weight_gemm: %s for an FP32 [%d, %d] weight on cuda:%d (%s)%s",
            "on" if reason is None else "off",
            n,
            k,
            index,
            torch.cuda.get_device_name(index),
            f", {_precompiled[weight]} kernel modules ready"
            if reason is None
            else f": {reason}",
        )
    return reason is None
