"""Muse Spark on Hopper: the kernels from our Open Kernel Challenge submissions.

The judge serves this model on 8xH200 (SM90). Almost every fast path in
``srt/models/muse_spark.py`` is gated to SM100/103 or TP4 and is therefore off
there (the megakernels, ``gemm_ag``, the fused finalize+all-reduce) and the
packed experts fall back to Marlin, so the Hopper baseline is stock's
cuBLAS/TF32 dense GEMMs plus its JIT CUDA glue. This package adds our own
replacements for the parts that are pure weight streaming, one component at a
time, each switched on per shape with stock as the fallback.

Everything here is opt-in and reversible:

* ``SGLANG_MUSE_OKC=0`` turns the whole package back to stock in one flag.
* A component is only used for the shapes listed in :mod:`plans`; anything else
  (prefill, odd token counts, other TP/EP layouts) calls stock's module.
* Nothing allocates, synchronises or branches on tensor values after its first
  call, so a decode/verify CUDA graph can capture and replay it (see the
  capture-safety notes in ``_coord/serving-plan.md``).

The layout matches ``muse_decode_layer``'s reference exactly: hidden 8192,
D_expert 4096, 16 query / 2 KV heads of 64 per rank at TP8/EP8, so the plans
tuned there transfer to the same tensors here.

One submodule per component, each import-safe on CPU and each switched on per
shape at its call site:

* ``gemm`` / ``plans`` / ``ops`` (layerds) -- the split-K bf16 GEMM for
  qkv+gate, o_proj, pooler and unpooler, with the load-time sweep that picks
  stock or our plan per projection per token bucket (off in the serving patch,
  ``ops._DENSE_ON``);
* ``experts_mq`` (moek) -- the routed experts, replacing Marlin: the mqg family
  at every token count (``SGLANG_MUSE_OKC_EXPERTS_FAMILY=mq|both`` selects the
  others; one weight bank per run);
* attention (dec) -- ``layers/attention/muse_attn_okc.py``, dispatched from the
  FA3 backend.
"""

from __future__ import annotations

import os

__all__ = ["enabled", "KINDS", "note", "summary"]

# The patch's default when SGLANG_MUSE_OKC is unset.  The judge sets no environment variable, so this constant is
# how the whole patch is switched to stock in code (serving/tools/okc_flip.py force-stock edits it, and the same
# constant in the three other modules that read the switch).
_DEFAULT_ON = True

# Component names accepted by :func:`ops.maybe_wrap`.
KINDS = ("qkv", "o", "pooler", "unpooler", "lm_head")


_SUMMARY: dict = {}


def note(name: str, line) -> None:
    """Record a component's one-line load-time result (the drafting statistics print them again). `line` may be
    a callable, evaluated whenever the summary is built, for facts that appear after load (graph capture)."""
    _SUMMARY[name] = line if callable(line) else " ".join(str(line).split())[:360]


def summary() -> str:
    parts = []
    for name, line in sorted(_SUMMARY.items()):
        try:
            text = " ".join(str(line() if callable(line) else line).split())[:420]
        except Exception:  # noqa: BLE001 - a summary must never break the caller
            text = "unavailable"
        parts.append("%s: %s" % (name, text))
    return " | ".join(parts)


def _switch(name: str, default: bool) -> bool:
    """An on/off environment switch: unset gives `default`; 0 / false / off / no / empty (any case) is off."""
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() not in ("0", "", "false", "off", "no")


def enabled() -> bool:
    """The package's kill switch (SGLANG_MUSE_OKC), read per call site."""
    return _switch("SGLANG_MUSE_OKC", _DEFAULT_ON)
