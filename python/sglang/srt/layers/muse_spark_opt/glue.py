import logging
import torch
from sglang.srt.layers.muse_spark_opt import pre_norm, qk_norm_kv
logger = logging.getLogger(__name__)
_reported = set()
def _report_once(key: str, handled: bool, detail: str) -> None:
    if key in _reported:
        return
    _reported.add(key)
    logger.info(
        "muse_spark_opt %s: first call %s (%s)",
        key,
        "ran the kernel" if handled else "went to the stock op",
        detail,
    )
def pre_expert_norm(norm, x: torch.Tensor) -> torch.Tensor:
    if pre_norm.COMPONENT.active and "pre_expert_norm" not in _reported:
        handled = pre_norm._supported(norm, x, norm._get_effective_weight())
        _report_once("pre_expert_norm", handled, f"{x.dtype} {tuple(x.shape)}")
    return pre_norm.pre_expert_norm(norm, x)
def qk_norm_kv_target(attn, forward_batch, *, backend, pool):
    target = qk_norm_kv.fa3_kv_target(attn, forward_batch)
    mode = forward_batch.forward_mode
    if qk_norm_kv.COMPONENT.active and (mode.is_decode() or mode.is_target_verify()):
        _report_once("qk_norm_kv", target is not None, f"{mode.name}, {type(backend).__name__}, {type(pool).__name__} {pool.dtype}")
    return target
