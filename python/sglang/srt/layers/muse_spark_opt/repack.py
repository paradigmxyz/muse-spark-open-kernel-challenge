import gc
import logging
from typing import Callable
import torch
from sglang.srt.layers.muse_spark_opt import (
    decode,
    dense,
    dense_algo,
    experts,
    gather_boundary,
    gather_proj,
    layout,
    pre_norm,
    prefill,
    qk_norm_kv,
    router,
)
from sglang.srt.layers.muse_spark_opt.component import Component
logger = logging.getLogger(__name__)
ENABLED = True
SINGLE_COPY = True
COLLECT_GARBAGE = False
_converting = None
def _run_stock_repack(layer, stock_repack: Callable):
    return stock_repack(layer)
def _build():
    return _run_stock_repack
def _self_test(run, **_) -> None:
    pass
COMPONENT = Component(
    name="repack", enabled=ENABLED, build=_build, self_test=_self_test
)
def repack_experts(layer, *, stock_repack: Callable):
    COMPONENT.load()
    if _converting is None:
        return _repack_probe_layer(layer, stock_repack)
    if _converting:
        torch.cuda.empty_cache()
        weights = layout.convert_weights(layer)
        if weights is not None:
            layout.set_weights(layer, weights)
            layout.free_native(layer)
            _collect_garbage()
            return None
    return COMPONENT.call(_run_stock_repack, layer, stock_repack)
def _repack_probe_layer(layer, stock_repack: Callable):
    global _converting
    weights = layout.convert_weights(layer) if SINGLE_COPY else None
    result = COMPONENT.call(_run_stock_repack, layer, stock_repack)
    load_components(layer=layer, weights=weights)
    _converting = (
        weights is not None and prefill.COMPONENT.active and decode.COMPONENT.active
    )
    if _converting:
        layout.set_weights(layer, weights)
        layout.free_marlin(layer)
        torch.cuda.empty_cache()
    else:
        prefill.release_workspaces()
        decode.release_workspaces()
    _collect_garbage()
    logger.info("muse_spark_opt experts: single block-major copy %s", "on" if _converting else "off")
    return result
def _collect_garbage() -> None:
    if COLLECT_GARBAGE:
        gc.collect()
        torch.cuda.empty_cache()
def load_components(*, layer, weights) -> None:
    experts.COMPONENT.load(layer=layer)
    if SINGLE_COPY:
        prefill.COMPONENT.load(layer=layer, weights=weights)
        decode.COMPONENT.load(layer=layer, weights=weights)
    qk_norm_kv.COMPONENT.load()
    dense.COMPONENT.load()
    dense_algo.COMPONENT.load()
    router.COMPONENT.load()
    router.POOL_ROUTE.load()
    pre_norm.COMPONENT.load()
    gather_proj.COMPONENT.load()
    gather_boundary.load()
    gib = 2**30
    lazy = prefill.COMPONENT.active and prefill.LAZY_WORKSPACES
    if lazy:
        prefill.release_workspaces()
        torch.cuda.empty_cache()
    logger.info(
        "muse_spark_opt memory: prefill workspaces %.2f GiB (%d rows%s), decode workspaces %.2f GiB (%d rows) = %.2f GiB per GPU "
        "that the KV pool does not get (the router holds no second weight copy)",
        prefill.workspace_bytes() / gib, prefill.MAX_TOKENS, ", allocated lazily: not counted" if lazy else "", decode.workspace_bytes() / gib, decode.MCAP,
        (prefill.workspace_bytes() + decode.workspace_bytes()) / gib,
    )
