"""Optional sm_90 kernels for Muse Spark: shared helpers and the load-time entry point.

``MuseSparkTextForCausalLM.precompile_kernels_after_loading`` calls ``after_loading`` after the quantization post-processing and
before KV-cache sizing and CUDA-graph capture. Each kernel module present in the build gets ``prepare_model(model)``; one whose
switch (environ.py, SGLANG_MUSE_SPARK_SM90_*) is off returns at once. The modules run their cross-rank collectives in the same
order on every TP rank, so a decision never depends on a rank-local condition.
"""

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

# Optional modules; a build may carry any subset of them.
COMPONENTS = (
    "sglang.srt.layers.muse_spark.muse_spark_moe_sm90",
    "sglang.srt.layers.muse_spark.muse_spark_attention_sm90",
)


def sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def all_ranks_ok(ok: bool, device) -> bool:
    """MIN-reduce a verdict over the TP group (True only if every rank says True). Every rank must call it the same number
    of times; without torch.distributed the local verdict stands."""
    if not torch.distributed.is_initialized():
        return ok
    from sglang.srt.distributed import get_tp_group

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().device_group)
    return bool(flag.item())


def is_rank0() -> bool:
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def after_loading(model: torch.nn.Module) -> None:
    for name in COMPONENTS:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:  # the module is here but something it imports is not: a real error
                raise
            continue
        module.prepare_model(model)
