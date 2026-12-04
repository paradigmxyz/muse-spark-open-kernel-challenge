"""Opt-in Hopper kernel overrides for Muse Spark.

The model calls ``lookup(site)`` at a fixed set of call sites. With nothing
enabled every lookup returns None and the stock path runs unchanged, so this
module is inert until a kernel is both registered and enabled.

Sites and their contracts (all shapes are per rank; every hook may return None
to decline, and the decision must depend only on shapes and dtypes so it is
stable under CUDA graph capture):

``linear``         fn(site_name, x, weight) -> Tensor | None
                   BF16 dense projections. site_name is one of "qkv", "o",
                   "pooler", "unpooler". Returns x @ weight.T before any
                   all-reduce; the caller keeps the reduction.
``router``         fn(x_bf16, gate_module, stock_split2) -> Tensor | None
                   FP32 router logits [M, num_experts]. stock_split2 says
                   whether stock would use the BF16 hi/lo split here.
``moe_experts``    fn(experts_module, x, topk_scores, topk_ids) -> Tensor | None
                   NVFP4 routed experts after the pre-expert norm, including
                   the per-expert post norm and the weighted sum; this rank's
                   partial output [M, hidden] before the all-reduce.
``moe_weights``    fn(experts_module) -> bool. Runs once per MoE layer before
                   Marlin repacks the NVFP4 experts, with the checkpoint's
                   native parameters still on the module (gate_up_proj,
                   down_proj, their FP8 block scales and FP32 global scales).
                   Returning True means the kernel took the weights into its
                   own single layout and freed the natives: Marlin's copy is
                   never built, so the matching ``moe_experts`` kernel must
                   then serve every token count (it may not decline).
``attention``      fn(attn_module, q, k, v, forward_batch) -> Tensor | None
                   Decode and target-verify attention over the paged FP8 KV
                   cache. The hook stores k and v itself.
``gated_attention`` fn(attn_module, positions, qkv, forward_batch)
                   -> Tensor | None. Decode and target-verify only: everything
                   between the QKV and output projections (QK norm, RoPE, the
                   FP8 KV store, attention, output norm and gate) from the raw
                   fused projection output; returns [M, q_size] in qkv's dtype.
``decoder_layer``  fn(layer, positions, stream, attn_input, forward_batch)
                   -> (stream, next_attn_input) | None. A whole fused layer.
``weights_loaded`` fn(model) -> None. Runs once after weight loading, for
                   kernels that repack weights; never returns a tensor.

Enabling: a kernel module calls ``register(site, name, fn)`` at import time and
is listed in ``_KERNEL_MODULES``. ``DEFAULT_ENABLED`` names the site=name pairs
a submission turns on. The environment variable
``SGLANG_MUSE_SPARK_SM90_KERNELS`` overrides it for A/B runs: a comma list of
``site=name`` (or bare ``site`` for that site's only kernel), or ``none``.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

SITES = (
    "linear",
    "router",
    "moe_experts",
    "moe_weights",
    "attention",
    "gated_attention",
    "decoder_layer",
    "weights_loaded",
)

ENV_NAME = "SGLANG_MUSE_SPARK_SM90_KERNELS"

# Kernel modules under this package, imported only when a site is enabled.
_KERNEL_MODULES: Tuple[str, ...] = ("passthrough", "attention_port", "moe_onecopy")

# site=name pairs that are on without any environment setting.
DEFAULT_ENABLED: Tuple[str, ...] = ("gated_attention=kattn", "moe_weights=kmoe1", "moe_experts=kmoe1")

_registry: Dict[str, Dict[str, Callable]] = {site: {} for site in SITES}
_enabled: Optional[Dict[str, Callable]] = None


def register(site: str, name: str, fn: Callable) -> Callable:
    if site not in _registry:
        raise ValueError(f"unknown Muse Spark kernel site {site!r}")
    _registry[site][name] = fn
    return fn


def _parse(spec: str) -> Tuple[str, ...]:
    spec = spec.strip()
    if spec.lower() in ("", "none", "0", "off"):
        return ()
    return tuple(item.strip() for item in spec.split(",") if item.strip())


def _resolve() -> Dict[str, Callable]:
    env = os.environ.get(ENV_NAME)
    wanted = _parse(env) if env is not None else DEFAULT_ENABLED
    if not wanted:
        return {}
    for module in _KERNEL_MODULES:
        importlib.import_module(f"{__name__}.{module}")
    enabled: Dict[str, Callable] = {}
    for item in wanted:
        site, _, name = item.partition("=")
        impls = _registry.get(site)
        if impls is None:
            raise ValueError(f"{ENV_NAME}: unknown site {site!r}")
        if not name:
            if len(impls) != 1:
                raise ValueError(
                    f"{ENV_NAME}: site {site!r} has kernels {sorted(impls)}, name one"
                )
            name = next(iter(impls))
        if name not in impls:
            raise ValueError(
                f"{ENV_NAME}: no kernel {name!r} for site {site!r} ({sorted(impls)})"
            )
        enabled[site] = _traced(site, name, impls[name])
        logger.info("Muse Spark SM90 kernel enabled: %s=%s", site, name)
    return enabled


# Self-check: the first time each (site, kernel, M, outcome) happens on rank 0, log
# one line, so a server log shows which token counts each kernel served or declined
# (CUDA graph capture walks every decode bucket at startup). Python runs only at
# capture and in eager calls, never in graph replay, so the cost is nil there.
SELFCHECK_ENV = "SGLANG_MUSE_SPARK_SM90_SELFCHECK"
_SELFCHECK_MAX_LINES = 400
_seen: Dict[Tuple[str, str, object, str], int] = {}
_M_ARG = {"linear": 1, "router": 0, "moe_experts": 1, "attention": 1, "gated_attention": 2,
          "decoder_layer": 2}


def _rank0() -> bool:
    try:
        import torch.distributed as dist
        return not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        return True


def _traced(site: str, name: str, fn: Callable) -> Callable:
    if os.environ.get(SELFCHECK_ENV, "1").lower() in ("0", "off", "false") or not _rank0():
        return fn
    idx = _M_ARG.get(site)

    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        if site == "weights_loaded":
            outcome, m = "ran", None
        elif site == "moe_weights":
            outcome, m = ("took" if out else "declined"), None
        else:
            outcome = "declined" if out is None else "served"
            a = args[idx] if idx is not None and idx < len(args) else None
            m = tuple(a.shape)[0] if hasattr(a, "shape") and len(a.shape) else None
        key = (site, name, m, outcome)
        if site == "linear":
            key = (f"linear[{args[0]}]", name, m, outcome)
        n = _seen.get(key, 0)
        _seen[key] = n + 1
        if n == 0 and len(_seen) <= _SELFCHECK_MAX_LINES:
            logger.info("muse_spark_sm90 selfcheck: %s=%s M=%s %s", key[0], name, m, outcome)
            if len(_seen) == _SELFCHECK_MAX_LINES:
                logger.info("muse_spark_sm90 selfcheck: %d lines, further ones suppressed",
                               _SELFCHECK_MAX_LINES)
        return out

    wrapper.__wrapped__ = fn
    return wrapper


def selfcheck_summary() -> Dict[str, Dict[str, int]]:
    """{site: {outcome: distinct M count}} from the calls seen so far (tests, debugging)."""
    out: Dict[str, Dict[str, int]] = {}
    for (site, _name, _m, outcome) in _seen:
        out.setdefault(site, {}).setdefault(outcome, 0)
        out[site][outcome] += 1
    return out


def lookup(site: str) -> Optional[Callable]:
    """The enabled kernel for a site, or None for the stock path."""
    global _enabled
    if _enabled is None:
        _enabled = _resolve()
    return _enabled.get(site)


def reset_for_tests() -> None:
    global _enabled
    _enabled = None
    _seen.clear()
