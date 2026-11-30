"""SM90 native prefill integration.

Apache-2.0. CUDA extraction adapted from vjeux/okc-2026 f35a41e via
gauravjain14/muse-okc-submissions prefill milestone 10. See native_moe.cu,
bindings.cpp and _route.py for attribution.
"""
from contextlib import nullcontext
from ._policy import layer_supported, support_reason


def try_forward(layer, x, scores, ids, norm_weight, *, eps, weight_first,
                finalizer, enabled=False):
    if not enabled or support_reason(layer,x,scores,ids,norm_weight) is not None:
        return None

    from ._runtime import run
    return run(layer,x,scores,ids,norm_weight,eps,weight_first,finalizer)


def graph_lease(model, stream, *, prepare=False, enabled=False):
    if not enabled or not any(layer_supported(module) and getattr(module,"_native_weight_storage_ready",False)
                              for module in model.modules()):
        return nullcontext()
    from ._runtime import graph_session
    return graph_session(stream, prepare=prepare)
