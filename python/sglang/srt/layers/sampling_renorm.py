"""Which top-p / top-k renorm variant runs.

flashinfer's fast kernels pool partial sums with float atomics, so TP ranks can
disagree in the last bits on identical logits; a shared sampling coin landing in
that gap commits different tokens per rank and the ranks later wedge in a
collective. The ``is_deterministic=True`` variants close that. Policy:
deterministic whenever tp_size > 1 and under --enable-deterministic-inference,
fast on a single rank. A name is ``None`` where the platform has no kernel.
"""

import inspect

from sglang.kernels.ops.sampling import renorm as _platform
from sglang.srt.runtime_context import get_exec, get_parallel

try:
    import flashinfer.sampling as _fi
except ImportError:  # non-CUDA builds
    _fi = None


def _has_deterministic(name: str) -> bool:
    # An older flashinfer must not fail at the first sampled request.
    fn = getattr(_fi, name, None)
    return fn is not None and "is_deterministic" in inspect.signature(fn).parameters


_FI_TOP_P = _has_deterministic("top_p_renorm_probs")
_FI_TOP_K = _has_deterministic("top_k_renorm_probs")


def renorm_deterministic() -> bool:
    # tp_size, not attn_tp_size: context-parallel ranks sample the same batch.
    if get_exec().deterministic.enable_deterministic_inference:
        return True
    return get_parallel().tp_size > 1


def _top_p_renorm_prob(probs, top_p):
    if _FI_TOP_P and probs.is_cuda and renorm_deterministic():
        return _fi.top_p_renorm_probs(probs, top_p, is_deterministic=True)
    return _platform.top_p_renorm_prob(probs, top_p)


def _top_k_renorm_prob(probs, top_k):
    if _FI_TOP_K and probs.is_cuda and renorm_deterministic():
        return _fi.top_k_renorm_probs(probs, top_k, is_deterministic=True)
    return _platform.top_k_renorm_prob(probs, top_k)


_HAS_P = _platform.top_p_renorm_prob is not None
_HAS_K = _platform.top_k_renorm_prob is not None
top_p_renorm_prob = _top_p_renorm_prob if _HAS_P else None
top_k_renorm_prob = _top_k_renorm_prob if _HAS_K else None
