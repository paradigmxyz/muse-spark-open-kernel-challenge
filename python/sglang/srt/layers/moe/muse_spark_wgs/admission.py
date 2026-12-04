"""Decide at load whether one NVFP4 experts layer runs on the WGS kernel, and build its state.

Fault policy:
- A refused precondition, a lossy repack, a failed check, CUDA out of memory or any other error on
  an intact layer returns None: this layer keeps stock Marlin. Layers admitted earlier keep the fast
  path; they passed their own checks.
- A build or load failure (including a missing source file) or the startup deadline also keeps
  every later layer of the process on stock.
- The loose mixed-route check runs exactly once per build (device and scale format) and process, on
  the first layer of that build that passed its own checks. If it fails, that layer and every later
  layer of the build keep stock; no layer of the build has been admitted before it ran.
- The large-call path (runner.run_regrouped) is checked against the chunk loop once per build and
  process, after the mixed-route check. Its failure or error keeps the layer fast and turns
  regrouping off for the process: large calls then run the chunk loop.
- If the bank or checkpoint bytes changed while the kernel ran, or a CUDA error surfaces as
  torch.AcceleratorError, FastMoeIntegrityError stops model loading, so no layer is served. Other
  CUDA failures raised as plain errors (for example the launcher's TORCH_CHECK) keep stock.
- A startup call still blocked past the deadline is a device hang: the watchdog exits the process.
- Device moves and offload after admission are unsupported (FastMoe.forward refuses replaced banks).
- Online weight updates are decided by the quantization hook before admission, from facts every
  rank shares; no outcome here changes that decision.
"""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from typing import Optional

import torch

from sglang.srt.layers.moe.muse_spark_wgs import build, packing, runner, selftest

logger = logging.getLogger(__name__)

# Arbitrary: build wait + repack + checks per layer.
_LAYER_DEADLINE_S = build.BUILD_TIMEOUT_S + 300
_HANG_GRACE_S = 300
_HANG_EXIT_CODE = 70
_POST_NORM_EPS = 1e-8

_GIVE_UP: list = []  # first build/load failure or deadline miss; later layers keep stock at once
# (device index, defines) -> "attempted", "passed" or "failed" (mixed check).
_MIXED: dict = {}
# (device index, defines) -> "passed" or "failed" (the regroup check).
_REGROUP: dict = {}
_LEDGER = {"fast": 0, "stock": collections.Counter()}


class FastMoeIntegrityError(RuntimeError):
    """Memory damage or a CUDA error during preparation: neither the fast nor the stock path can be trusted."""


def prepare_layer(layer, *, group_size: int) -> Optional[runner.FastMoe]:
    """The fast-path state for one experts layer, or None to keep stock Marlin (see the module fault policy).

    On success the caller frees the checkpoint-layout parameters: the layer then owns the banks only.
    """
    t0 = time.monotonic()
    where = f"[fast-moe] experts@{int(layer.local_expert_offset)}"
    try:
        watchdog = threading.Timer(
            _LAYER_DEADLINE_S + _HANG_GRACE_S, _hang_exit, kwargs={"where": where}
        )
        watchdog.daemon = True
        watchdog.start()
    except Exception as exc:  # noqa: BLE001 - no hang guard: do not start device work
        return _keep_stock(
            layer,
            where=where,
            reason=f"watchdog did not start: {type(exc).__name__}: {exc}",
            kind="watchdog",
        )
    try:
        fast = _prepare(
            layer, group_size=group_size, deadline=t0 + _LAYER_DEADLINE_S, where=where
        )
    except FastMoeIntegrityError:
        raise
    except torch.AcceleratorError as exc:
        raise FastMoeIntegrityError(
            f"{where}: CUDA error during preparation: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - any other failure keeps stock for this layer
        if isinstance(exc, build.StartupDeadline) and not _GIVE_UP:
            _GIVE_UP.append(f"{type(exc).__name__}: {exc}")
        return _keep_stock(
            layer, where=where, reason=f"{type(exc).__name__}: {exc}", kind=_kind(exc)
        )
    finally:
        watchdog.cancel()
    _record(layer, kind=None)
    return fast


def _kind(exc: Exception) -> str:
    if isinstance(exc, selftest.AdmissionRejected):
        return exc.kind
    if isinstance(exc, build.StartupDeadline):
        return "startup deadline"
    return "build or load" if _GIVE_UP else type(exc).__name__


def _prepare(layer, *, group_size: int, deadline: float, where: str) -> runner.FastMoe:
    t0 = time.monotonic()
    if _GIVE_UP:
        raise RuntimeError(f"fast path disabled earlier in this process: {_GIVE_UP[0]}")
    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        raise selftest.AdmissionRejected(reason, kind="precondition")
    norm_w = _kernel_norm_weight(layer._modules["post_expert_norm"])
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    prmt = packing.scales_prmt_exact(s13, s2)
    sc6 = prmt and packing.scales_sc6_exact(s13, s2)
    defines = build.kernel_defines(prmt=prmt, sc6=sc6)
    key = (layer.gate_up_proj.device.index, defines)
    if _MIXED.get(key) == "failed":
        raise selftest.AdmissionRejected(
            "the mixed-route check failed earlier for this build",
            kind="mixed check failed earlier",
        )
    try:
        ext = build.load_kernel(defines, deadline=deadline)
    except Exception as exc:
        _GIVE_UP.append(f"extension build/load: {type(exc).__name__}: {exc}")
        raise
    t_build = time.monotonic() - t0
    check = lambda step: _check_time(deadline, step)  # noqa: E731
    # What this layer keeps on the device (its banks; once per device, the scratch) is allocated first, on an
    # emptied allocator cache. Carved out of a larger cached block (the previous layer's freed gate/up codes fit
    # the down bank), an allocation pins the rest of that block: empty_cache() cannot return it, and SGLang
    # sizes the KV pool from the device's free memory.
    torch.cuda.empty_cache()
    runner.shared_state(layer.gate_up_proj.device)
    banks = packing.build_banks(layer, sc6=sc6, on_expert=lambda: check("repack"))
    mismatch = packing.verify_banks(layer, banks=banks, sc6=sc6)
    if mismatch is not None:
        raise selftest.AdmissionRejected(
            f"repack is not lossless: {mismatch}", kind="repack"
        )
    fast = runner.FastMoe(
        weights=_weight_slots(layer, banks=banks, norm_w=norm_w),
        local_start=int(layer.local_expert_offset),
        defines=defines,
        ext=ext,
        post_expert_norm=layer._modules["post_expert_norm"],
        device=layer.gate_up_proj.device,
    )
    t_repack = time.monotonic() - t0 - t_build
    try:
        summary = selftest.run_selftest(fast, layer, check_time=check)
        if key not in _MIXED:
            _MIXED[key] = "attempted"
            summary += " " + selftest.check_mixed(fast, layer, check_time=check)
            _MIXED[key] = "passed"
        if key not in _REGROUP:
            summary += " " + _check_regroup(
                fast, layer, key=key, where=where, check=check
            )
    except BaseException:
        if _MIXED.get(key) == "attempted":
            _MIXED[key] = "failed"
        raise
    finally:  # also after a rejection: the kernel ran, so check for damage before stock takes over
        torch.cuda.synchronize(fast.device)
        damage = packing.verify_banks(layer, banks=banks, sc6=sc6)
        if damage is not None:
            raise FastMoeIntegrityError(
                f"{where}: bank or checkpoint bytes changed while the kernel ran: {damage}"
            )
    _own_banks(layer, fast=fast)
    logger.info(
        "%s: fast path, prmt=%d sc6=%d, build %.1fs, repack+verify %.2fs, checks %.2fs, %s",
        where,
        prmt,
        sc6,
        t_build,
        t_repack,
        time.monotonic() - t0 - t_build - t_repack,
        summary,
    )
    return fast


def _check_regroup(fast, layer, *, key: tuple, where: str, check) -> str:
    """The large-call path's check, once per build and process. A failure (or any error) does not reject the
    layer: regrouping is off for the process, and large calls run the chunk loop inside their graph node. The
    damage check after the layer's checks (_prepare) still covers its launches."""
    try:
        text = selftest.check_regroup(fast, layer, check_time=check)
    except Exception as exc:  # noqa: BLE001 - see above
        _REGROUP[key] = "failed"
        runner.REGROUP_FAILED.append(f"{type(exc).__name__}: {exc}")
        logger.warning(
            "%s: large calls keep the chunk loop (regroup check: %s: %s)",
            where,
            type(exc).__name__,
            exc,
        )
        return "regroup:off"
    _REGROUP[key] = "passed"
    return text


def _weight_slots(layer, *, banks: tuple, norm_w: torch.Tensor) -> list:
    """The launcher's weight tensors: [gate/up bank, its global scales, down bank, its global scales, norm w']."""
    wa, wb = banks
    gs13 = _stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
    gs2 = layer.down_proj_weight_scale_2.to(torch.bfloat16).float().contiguous()
    return [wa, gs13, wb, gs2, norm_w]


def _own_banks(layer, *, fast: runner.FastMoe) -> None:
    """The layer owns the derived state as non-persistent buffers (no copy). Online updates are
    refused rank-uniformly by the quantization hook, not here."""
    w = fast.weights
    for name, tensor in (
        ("w13_bank", w[0]),
        ("w2_bank", w[2]),
        ("w13_global_scale", w[1]),
        ("w2_global_scale", w[3]),
        ("norm_weight", w[4]),
    ):
        layer.register_buffer(f"_fast_moe_{name}", tensor, persistent=False)
    fast.owner_buffers = layer._buffers


def _stock_gate_global_scale(scale_2: torch.Tensor) -> torch.Tensor:
    """Stock Marlin dequantizes w13 with the gate column of [E, 2], rounded to BF16."""
    col = scale_2[:, 0] if scale_2.dim() == 2 else scale_2
    return col.to(torch.bfloat16).float().contiguous()


# ------------------------------------------------------------------------------------- preconditions
def check_layer(layer, *, group_size: int) -> Optional[str]:
    """None if the WGS kernel can run this layer on its contract, else the reason it cannot."""
    if torch.version.hip is not None:
        return "needs CUDA: ROCm is not supported (gfx90a also reports compute capability 9.0)"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "needs an SM90 device (the WGS build is sm_90a wgmma)"
    if (
        torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        >= runner.WGS_SLOTS
    ):
        return f"more than {runner.WGS_SLOTS - 1} SMs for the per-CTA stream-K slots"
    return (
        _check_shapes(layer, group_size=group_size)
        or _check_ep(layer)
        or _check_norm(layer)
        or _check_serving_mode()
    )


def _check_shapes(layer, *, group_size: int) -> Optional[str]:
    if group_size != 16:
        return f"group_size {group_size} != 16"
    # Expert TP would split inter below the full 4096; the shape check below refuses that.
    if not layer.moe_runner_config.is_gated:
        return "needs gated SwiGLU experts"
    got = (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.top_k,
    )
    want = (runner.LOCAL_EXPERTS, runner.HIDDEN, packing._INTER, runner.TOP_K)
    if got != want:
        return f"(local experts, hidden, inter, top_k) = {got}, the kernel is built for {want}"
    if layer.params_dtype != torch.bfloat16:
        return f"params_dtype {layer.params_dtype} != bf16"
    n, h, i = runner.LOCAL_EXPERTS, runner.HIDDEN, packing._INTER
    shapes = {
        "gate_up_proj": ((n, 2 * i, h // 2), torch.uint8),
        "gate_up_proj_weight_scale": ((n, 2 * i, h // 16), torch.float8_e4m3fn),
        "down_proj": ((n, h, i // 2), torch.uint8),
        "down_proj_weight_scale": ((n, h, i // 16), torch.float8_e4m3fn),
        "down_proj_weight_scale_2": ((n,), torch.float32),
    }
    for name, (shape, dtype) in shapes.items():
        t = layer._parameters.get(name)
        if (
            t is None
            or tuple(t.shape) != shape
            or t.dtype != dtype
            or not t.is_cuda
            or not t.is_contiguous()
        ):
            return f"{name}: want {dtype} {shape} contiguous on CUDA"
    s13 = layer._parameters.get("gate_up_proj_weight_scale_2")
    if (
        s13 is None
        or s13.dtype != torch.float32
        or tuple(s13.shape) not in ((n, 2), (n,))
    ):
        return f"gate_up_proj_weight_scale_2: want float32 [{n}, 2] or [{n}]"
    for t in (s13, layer.down_proj_weight_scale_2):
        if not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
            return "global scales must be finite and positive"
    return None


def _check_ep(layer) -> Optional[str]:
    """The kernel masks global ids to [offset, offset + local experts), so the layer must own exactly the
    contiguous block of its EP rank; the self-test also needs experts outside it."""
    try:
        from sglang.srt.runtime_context import get_parallel

        ep_size, ep_rank = get_parallel().moe_ep_size, get_parallel().moe_ep_rank
    except Exception as exc:  # noqa: BLE001 - no EP view, no admission
        return f"EP group unreadable ({type(exc).__name__}: {exc})"
    n_glob, n_loc, lo = (
        layer.global_num_experts,
        layer.num_local_experts,
        int(layer.local_expert_offset),
    )
    if not 0 <= ep_rank < ep_size or n_loc * ep_size != n_glob or lo != ep_rank * n_loc:
        return f"EP rank {ep_rank} of {ep_size}: {n_loc} local experts at offset {lo} of {n_glob} is not its block"
    if n_glob < 2 * n_loc:
        return f"{n_glob} global experts: the self-test needs experts outside the rank"
    emap = layer._expert_map
    if emap is not None:
        ref = torch.full((n_glob,), -1, dtype=torch.int32)
        ref[lo : lo + n_loc] = torch.arange(n_loc, dtype=torch.int32)
        if not torch.equal(emap.cpu().to(torch.int32), ref):
            return "expert map is not the rank's contiguous block"
    return None


def _check_norm(layer) -> Optional[str]:
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    norm = layer._modules.get("post_expert_norm")
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale):
        return f"post_expert_norm is {type(norm).__name__}, not the weight-first MuseSpark1xRMSNormWithInputScale"
    if float(norm.eps) != _POST_NORM_EPS:
        return f"post_expert_norm eps {norm.eps} != {_POST_NORM_EPS} (compiled into the kernel)"
    eff = norm._get_effective_weight()
    if eff is None or tuple(eff.shape) != (runner.HIDDEN,):
        return f"post_expert_norm has no [{runner.HIDDEN}] weight"
    if _kernel_norm_weight(norm) is None:
        return "post_expert_norm gain is not exactly 1 + bf16(w')"
    return None


def _kernel_norm_weight(norm) -> Optional[torch.Tensor]:
    """The kernel multiplies by bf16(1 + w') in FP32, stock by bf16(effective weight): hand it w' = bf16(eff - 1)
    and require 1 + w' == eff exactly, so both apply the same gain."""
    eff = norm._get_effective_weight().detach().to(torch.bfloat16).float()
    w = (eff - 1.0).to(torch.bfloat16)
    if not torch.equal(1.0 + w.float(), eff):
        return None
    return w.contiguous()


def _check_serving_mode() -> Optional[str]:
    """Every fast layer on a device shares one scratch set, so modes that can run two MoE forwards at once are
    refused; an unreadable server config refuses too."""
    try:
        from sglang.srt.runtime_context import get_disagg, get_exec

        overlap, disagg = get_exec().overlap, get_disagg()
        modes = {
            "--enable-two-batch-overlap": overlap.enable_two_batch_overlap,
            "--enable-single-batch-overlap": overlap.enable_single_batch_overlap,
            "--enable-pdmux": disagg.enable_pdmux,
        }
    except (ImportError, ValueError, AttributeError) as exc:
        return f"server config unreadable ({type(exc).__name__}: {exc}); one forward lane per device not shown"
    on = [flag for flag, value in modes.items() if value]
    return (
        f"{', '.join(on)} can run MoE forwards concurrently on one scratch set"
        if on
        else None
    )


# ---------------------------------------------------------------------------------------- bookkeeping
def _check_time(deadline: float, step: str) -> None:
    if time.monotonic() > deadline:
        raise build.StartupDeadline(
            f"{step}: the {_LAYER_DEADLINE_S}s per-layer startup deadline passed"
        )


def _hang_exit(*, where: str) -> None:
    """Watchdog thread: a startup call is stuck past the deadline (device hang); stock cannot run either."""
    logger.critical(
        "%s: a startup call is still blocked %ds after the %ds layer deadline (device hang?); exiting with code %d. "
        "Relaunch with SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0.",
        where,
        _HANG_GRACE_S,
        _LAYER_DEADLINE_S,
        _HANG_EXIT_CODE,
    )
    logging.shutdown()
    os._exit(_HANG_EXIT_CODE)


def _keep_stock(layer, *, where: str, reason: str, kind: str) -> None:
    logger.warning("%s: stock Marlin (%s)", where, reason)
    _record(layer, kind=kind)
    return None


def _record(layer, *, kind: Optional[str]) -> None:
    """Count this layer's outcome; once every experts layer built in this process has one, log the summary."""
    if kind is None:
        _LEDGER["fast"] += 1
    else:
        _LEDGER["stock"][kind] += 1
    done = _LEDGER["fast"] + sum(_LEDGER["stock"].values())
    if done == type(layer).num_marlin_layers:
        stock = sum(_LEDGER["stock"].values())
        reasons = (
            ", ".join(f"{k}: {v}" for k, v in _LEDGER["stock"].most_common()) or "none"
        )
        logger.info(
            "[fast-moe] %s: %d experts layers prepared: %d fast, %d stock Marlin (reasons: %s)",
            _rank_label(),
            done,
            _LEDGER["fast"],
            stock,
            reasons,
        )


# The line log_summary writes (no rank in the text: the log prefix has it). The last field is "on", "off (no fast
# layer)" or "off (the load-time regroup check failed)".
SUMMARY_FORMAT = (
    "[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); "
    "calls of %d tokens or more regroup routes by expert: %s"
)


def log_summary(*, min_tokens: int) -> None:
    """Log this process's layer outcomes once more, with the large-call path's state. The model calls it after
    graph capture and KV sizing, near the end of startup. Nothing if no experts layer was prepared here."""
    stock = sum(_LEDGER["stock"].values())
    if _LEDGER["fast"] + stock == 0:
        return
    if runner.REGROUP_FAILED:
        regroup = "off (the load-time regroup check failed)"
    elif _LEDGER["fast"] == 0:
        regroup = "off (no fast layer)"
    else:
        regroup = "on"
    logger.info(
        SUMMARY_FORMAT,
        _LEDGER["fast"] + stock,
        _LEDGER["fast"],
        stock,
        ", ".join(f"{k}: {v}" for k, v in _LEDGER["stock"].most_common()) or "none",
        min_tokens,
        regroup,
    )


def _rank_label() -> str:
    try:
        from sglang.srt.runtime_context import get_parallel

        return f"EP rank {get_parallel().moe_ep_rank} of {get_parallel().moe_ep_size}"
    except Exception:  # noqa: BLE001 - only a log label
        return "EP rank unknown"
