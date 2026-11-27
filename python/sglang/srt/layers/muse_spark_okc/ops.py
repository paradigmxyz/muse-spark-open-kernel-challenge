"""Where the dense projection kernels attach, and the per-matrix gate that admits each weight.

Muse Spark's dense projections never touch their module's ``forward`` on the GPU path: the
attention projections go through ``UnquantizedLinearMethod.apply``
(``srt/layers/quantization/unquant.py``) and the pooler/unpooler through
``_bf16_gemm_dispatch_impl``. Both end in ``F.linear`` = cuBLAS under the judge's flags. Both are
wrapped here, and the wrapper serves only the matrices :func:`install` registered and admitted:

    qkv_proj         (2304, 8192)  tsk, the NVRTC cluster-pair kernel (tsk.py), m <= 32
    pre_expert_proj  (4096, 8192)  sk_tma, the Triton split-K kernel (gemm.py), m <= 32

with the board's pinned plans (plans.py); o_proj and the unpooler stay on cuBLAS, which the board's
tuner kept at every serving size. Any other weight (the drafter's, the dense MLPs', the router) and
any other input (bias, fp32, more than 32 tokens, an unaligned or strided x) goes to stock.

The weights are not repacked or copied: the kernels read the registered bf16 tensor SGLang loaded.
:func:`install` runs from ``MuseSpark1xForCausalLM.post_load_weights``. It builds each kind's
kernels, then gates every matrix on its own weight at m = 1, 8, 13, 16, 24 and 32 against an fp64
reference: the matrix is admitted only if its largest error is within ``_GATE_RATIO`` of cuBLAS's
own bf16 result on the same input (and so is its relative L2 error). A refused matrix stays on
cuBLAS and is named in the log and in ``MUSE-SUMMARY dense:``. Any exception at call time switches
that kind off for the rest of the run instead of propagating into a CUDA-graph capture.

The serving patch ships with the section off (``_DENSE_ON``): ``install`` then patches nothing and
the summary says ``dense: off``.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.layers.muse_spark_okc import enabled, note
from sglang.srt.layers.muse_spark_okc import gemm, plans

logger = logging.getLogger(__name__)

__all__ = ["install", "try_linear", "report", "uninstall"]

_DENSE_ON = False  # True arms the dense hooks and the per-matrix gate (serving/tools/okc_flip.py dense-on)

# module attribute name -> kind; only these modules' weights are registered
_ROLES = {"qkv_proj": "qkv", "pre_expert_proj": "pooler"}
_GATE_M = (1, 8, 13, 16, 24, 32)
# Arbitrary margin over cuBLAS's own bf16 error (both are dominated by the final bf16 rounding;
# a wrong row or tile lands orders of magnitude above it).
_GATE_RATIO = 2.0

_ARMED = False
_ACTIVE: dict = {}       # kind -> True once its kernels were built
_FAILED: dict = {}       # kind -> the reason it is off
_BANK: dict = {}         # weight.data_ptr() -> kind, for every admitted matrix
_SEEN: dict = {}         # kind -> number of matrices found
_REFUSED: list = []      # (module name, reason)
_RAN: dict = {}          # (kind, m) -> launches (graph captures count once)
_STATE = {"installed": False, "calls": 0, "used": 0, "gate_s": 0.0, "worst": 0.0}
_ORIGINAL: dict = {}
_TSK = None


def _is_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda


def _kind_of(x: torch.Tensor, weight: torch.Tensor) -> Optional[str]:
    if not _ARMED or not enabled():
        return None
    kind = _BANK.get(weight.data_ptr())
    if kind is None or not _ACTIVE.get(kind) or tuple(weight.shape) != plans.SHAPES[kind]:
        return None
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not _is_cuda(x) or not x.is_contiguous():
        return None
    if x.shape[1] != weight.shape[1] or x.data_ptr() % 16:
        return None  # TMA needs a 16-byte aligned base
    return kind


def _run(kind: str, kernel: str, plan, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if kernel == "tsk":
        return _TSK.run(x, weight, plan)
    return gemm.tma_linear(x, weight, plan, kind)


def try_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
    """``x @ weight.T`` with our kernel for an admitted matrix, or ``None`` for stock."""
    if bias is not None:
        return None
    kind = _kind_of(x, weight)
    if kind is None:
        return None
    pick = plans.choose(kind, x.shape[0])
    if pick is None:
        return None
    try:
        out = _run(kind, pick[0], pick[1], x, weight)
    except Exception as exc:  # noqa: BLE001 - never break a capture
        _ACTIVE[kind] = False
        _FAILED[kind] = "%s: %s" % (type(exc).__name__, str(exc)[:160])
        logger.warning("okc: %s projection disabled after %s", kind, _FAILED[kind])
        return None
    _STATE["used"] += 1
    key = (kind, x.shape[0])
    _RAN[key] = _RAN.get(key, 0) + 1
    return out


def _matrices(model) -> dict:
    """kind -> [(module name, weight)] for every module whose attribute name has a role."""
    found = {kind: [] for kind in _ROLES.values()}
    for name, module in model.named_modules():
        kind = _ROLES.get(name.rsplit(".", 1)[-1])
        weight = getattr(module, "weight", None)  # nn.Linear and the SGLang linears both carry .weight
        if kind is None or not isinstance(weight, torch.Tensor):
            continue
        found[kind].append((name, weight))
    return found


def _setup(kind: str, device) -> None:
    """Build the kernels of one kind (raises on failure)."""
    global _TSK
    if kind == "qkv":
        from sglang.srt.layers.muse_spark_okc import tsk

        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _TSK = tsk.Tsk([p for _k, p in plans.kernels("qkv")], sms)
    else:
        if not gemm.available():
            raise RuntimeError("Triton has no host TMA descriptors")
        gemm.buffers_for(kind, device)


def _reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in fp64, 1024 weight rows at a time (bounded transient memory)."""
    xd = x.double()
    return torch.cat([xd @ weight[i:i + 1024].double().T for i in range(0, weight.shape[0], 1024)], dim=1)


def _gate(kind: str, weight: torch.Tensor, x: torch.Tensor) -> Optional[str]:
    """None if the matrix serves within the bounds at every gate size, else the reason."""
    if tuple(weight.shape) != plans.SHAPES[kind] or weight.dtype != torch.bfloat16:
        return "shape %s %s" % (tuple(weight.shape), weight.dtype)
    if not _is_cuda(weight) or not weight.is_contiguous() or weight.data_ptr() % 16:
        return "not a contiguous aligned CUDA tensor"
    if kind == "qkv":
        _TSK.register(weight)
    ref = _reference(x, weight)
    for m in _GATE_M:
        pick = plans.choose(kind, m)
        if pick is None:
            continue
        xm, rm = x[:m], ref[:m]
        ours = _run(kind, pick[0], pick[1], xm, weight).double()
        stock = F.linear(xm, weight).double()
        if not torch.isfinite(ours).all():
            return "non-finite at m=%d" % m
        e_ours, e_stock = (ours - rm).abs().max().item(), (stock - rm).abs().max().item()
        l_ours, l_stock = (ours - rm).norm().item(), (stock - rm).norm().item()
        floor = 1e-6 * rm.abs().max().item()
        if e_ours > _GATE_RATIO * e_stock + floor or l_ours > _GATE_RATIO * l_stock + floor:
            return "max err %.2e (cuBLAS %.2e), L2 %.2e (cuBLAS %.2e) at m=%d" % (e_ours, e_stock, l_ours, l_stock, m)
        _STATE["worst"] = max(_STATE["worst"], e_ours / max(e_stock, 1e-30))
    return None


def _admit(found: dict) -> None:
    """Set up each kind, then gate and register every matrix of the kinds that came up."""
    t0 = time.time()
    for kind, mats in found.items():
        _SEEN[kind] = len(mats)
        if not mats:
            _FAILED[kind] = "no weight found"
            continue
        try:
            _setup(kind, mats[0][1].device)
        except Exception as exc:  # noqa: BLE001 - a kind that cannot build stays on stock
            _FAILED[kind] = "set-up %s: %s" % (type(exc).__name__, str(exc)[:160])
            continue
        _ACTIVE[kind] = True
        k = plans.SHAPES[kind][1]
        gen = torch.Generator(device=mats[0][1].device).manual_seed(0)
        x = torch.randn((plans.MAX_M, k), generator=gen, device=mats[0][1].device, dtype=torch.float32)
        x = x.to(torch.bfloat16)
        for name, weight in mats:
            try:
                why = _gate(kind, weight, x)
            except Exception as exc:  # noqa: BLE001 - one matrix that cannot run is refused, not fatal
                why = "%s: %s" % (type(exc).__name__, str(exc)[:120])
            if why is None:
                _BANK[weight.data_ptr()] = kind
            else:
                _REFUSED.append((name, why))
                logger.warning("okc: dense refused %s (%s), it stays on cuBLAS", name, why)
        torch.cuda.synchronize()
    torch.cuda.empty_cache()  # the gate's fp64 transients must not stay reserved when the KV pool is sized after load
    _STATE["gate_s"] = time.time() - t0


def install(model) -> None:
    """Register, gate and arm the dense projections of the loaded model."""
    global _ARMED
    if _STATE["installed"] or not enabled() or not _DENSE_ON:
        if not enabled() or not _DENSE_ON:
            note("dense", "off")
            logger.info("okc: stock projections everywhere (SGLANG_MUSE_OKC off or the dense section off)")
        return
    if not torch.cuda.is_available():
        return
    _STATE["installed"] = True
    _admit(_matrices(model))
    note("dense", _summary)
    logger.info("okc: %s", report())
    if not _BANK:
        return

    from sglang.srt.layers.quantization import unquant

    UnquantizedLinearMethod = unquant.UnquantizedLinearMethod  # layers/linear.py imports it only inside LinearBase.__init__

    _ORIGINAL["apply"] = UnquantizedLinearMethod.apply
    _ORIGINAL["dispatch"] = unquant._bf16_gemm_dispatch_impl

    def apply(self, layer, x, bias=None, _orig=_ORIGINAL["apply"]):  # replaces a method: self is the quant method
        _STATE["calls"] += 1
        out = try_linear(x, layer.weight, bias)
        if out is not None:
            return out
        return _orig(self, layer, x, bias)

    def dispatch(x, weight, bias, addend=None, *a, **kw):
        _STATE["calls"] += 1
        if addend is None:
            out = try_linear(x, weight, bias)
            if out is not None:
                return out
        return _ORIGINAL["dispatch"](x, weight, bias, addend, *a, **kw)

    UnquantizedLinearMethod.apply = apply
    unquant._bf16_gemm_dispatch_impl = dispatch
    _ARMED = True


def uninstall() -> None:
    """Put stock's methods back (used by the offline tests)."""
    global _ARMED
    if not _ARMED:
        return
    from sglang.srt.layers.quantization import unquant

    UnquantizedLinearMethod = unquant.UnquantizedLinearMethod  # layers/linear.py imports it only inside LinearBase.__init__

    UnquantizedLinearMethod.apply = _ORIGINAL["apply"]
    unquant._bf16_gemm_dispatch_impl = _ORIGINAL["dispatch"]
    _ARMED = False


def _ran_text() -> str:
    parts = []
    for kind in _ROLES.values():
        ms = sorted(m for (k, m) in _RAN if k == kind)
        if ms:
            parts.append("%s@m%d-%d(x%d)" % (kind, ms[0], ms[-1], sum(_RAN[(kind, m)] for m in ms)))
    return " ".join(parts) or "none yet"


def _nvrtc_text(kind: str) -> str:
    """' nvrtc 13.0' for the kind built with NVRTC (qkv's tsk), else ''."""
    version = getattr(getattr(getattr(_TSK, "drv", None), "rtc", None), "version", None) if kind == "qkv" else None
    return " nvrtc %d.%d" % tuple(version[:2]) if version else ""


def _summary() -> str:
    """The MUSE-SUMMARY `dense:` text: admitted matrices per kind, refusals, gate, what ran."""
    kinds = []
    for kind in _ROLES.values():
        n_ok = sum(1 for k in _BANK.values() if k == kind)
        if _ACTIVE.get(kind):
            picks = " ".join("%s@m<=%d" % ("-".join(map(str, p)), hi) for hi, _kern, p in plans.PICKS[kind])
            kinds.append("%s %d/%d %s %s%s" % (kind, n_ok, _SEEN.get(kind, 0), plans.PICKS[kind][0][1], picks, _nvrtc_text(kind)))
        else:
            kinds.append("%s off (%s)" % (kind, _FAILED.get(kind, "?")))
    refused = "none" if not _REFUSED else "%d: %s" % (len(_REFUSED), "; ".join(
        "%s %s" % (n.replace("model.layers.", "L"), w) for n, w in _REFUSED[:2]))
    return "on %s; refused %s; o,unpooler cuBLAS; gate m%s %.1fs worst %.2fx cuBLAS; ran %s" % (
        ", ".join(kinds), refused, "/".join(map(str, _GATE_M)), _STATE["gate_s"], _STATE["worst"], _ran_text())


def report() -> str:
    if not enabled():
        return "okc off (SGLANG_MUSE_OKC=0)"
    if not _STATE["installed"]:
        return "okc not installed"
    on = ",".join(sorted(k for k in _ACTIVE if _ACTIVE[k])) or "-"
    off = ",".join("%s(%s)" % (k, v) for k, v in sorted(_FAILED.items())) or "-"
    return "okc on [%s] off [%s] admitted %d refused %d calls %d used %d | %s" % (
        on, off, len(_BANK), len(_REFUSED), _STATE["calls"], _STATE["used"], _summary())
