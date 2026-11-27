"""Torch's fused symmetric-memory collectives for the SP prefill's qkv and o projections (Config.sp_fused / sp_fused_rs,
off by default). Their workspace grows for a larger call, never allowed in or after a CUDA-graph capture: options()
makes the first uses at load, at MAX_TOKENS, on every rank. The o projection sums its partials in FP32, rounding once.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

import torch

from . import jit

logger = logging.getLogger(__name__)

MAX_TOKENS = 16384  # the largest forward the workspace is made for (--chunked-prefill-size)
# Each op's smallest forward (below, the fused op costs more than it hides)
AG_MIN_TOKENS = 2048
RS_MIN_TOKENS = 8192


def options(
    cfg: Any, layers: List[Any], tp_group: Callable[[], Any]
) -> Tuple[Dict[str, Any], str]:
    """layernorm_sp.enable_after_model_init's keyword arguments and the status line's note."""
    if not cfg.sp_fused:
        return {"fused_symm_mem": False}, ""
    from sglang.srt.layers import layernorm_sp

    qkv = [layer.self_attn.qkv_proj for layer in layers]
    o = [layer.self_attn.o_proj for layer in layers] if cfg.sp_fused_rs else []
    # (stock's own conditions)
    eligible = all(layernorm_sp.sp_fused_matmul_eligible(lin) for lin in qkv + o)
    why = "a projection is not eligible"
    ok = jit.agree(bool(qkv) and eligible)
    if ok:
        why = "the warm-up failed on a rank"
        ok = _warmed_up(qkv, o, tp_group())
        # (the warm-up's temporaries, before the KV pool is sized)
        torch.cuda.empty_cache()
    if not ok:
        return {"fused_symm_mem": False}, f", fused off ({why})"
    least = {id(lin): AG_MIN_TOKENS for lin in qkv}
    least.update((id(lin), RS_MIN_TOKENS) for lin in o)
    tokens = layernorm_sp.sp_num_tokens

    def gate(linear: Any) -> bool:
        low = least.get(id(linear))
        return low is not None and low <= tokens() <= MAX_TOKENS

    note = f", fused qkv from {AG_MIN_TOKENS} tokens"
    if o:
        note += f" and o from {RS_MIN_TOKENS}"
    return {"fused_symm_mem": True, "fused_gate": gate}, note


def _one_per_shape(linears: List[Any]) -> List[Any]:
    found: Dict[Any, Any] = {}
    for lin in linears:
        found.setdefault((tuple(lin.weight.shape), lin.weight.dtype), lin)
    return list(found.values())


def _warmed_up(qkv: List[Any], o: List[Any], group: Any) -> bool:
    """One eager call of each fused op per projection shape at MAX_TOKENS tokens (the larger workspace first), each
    agreed by the ranks: False on every rank once one raised."""
    name, n = group.device_group.group_name, group.world_size
    rows = -(-MAX_TOKENS // n)  # (a rank's rows of the largest forward)
    calls = [(True, lin.weight) for lin in _one_per_shape(o)]
    calls += [(False, lin.weight) for lin in _one_per_shape(qkv)]
    device = qkv[0].weight.device
    for reduce_scatter, w in calls:
        try:
            import torch.distributed._symmetric_memory  # noqa: F401 (defines torch.ops.symm_mem's ops)

            ops = torch.ops.symm_mem
            # (torch makes the workspace and its stream on the current device)
            with torch.cuda.device(device.index if device.type == "cuda" else -1):
                if reduce_scatter:
                    x = w.new_zeros((rows * n, w.shape[1]))
                    ops.fused_matmul_reduce_scatter(
                        x, w.t(), "sum", scatter_dim=0, group_name=name
                    )
                else:
                    x = w.new_zeros((rows, w.shape[1]))
                    ops.fused_all_gather_matmul(x, [w.t()], gather_dim=0, group_name=name)
                torch.cuda.synchronize()
            ok = True
        # (whatever torch raised: every rank then keeps NCCL)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Muse Spark Hopper: torch's fused SP collectives failed their warm-up, keeping NCCL: %s: %s",
                type(e).__name__,
                str(e)[:300],
            )
            ok = False
        if not jit.agree(ok):
            return False
    return True
