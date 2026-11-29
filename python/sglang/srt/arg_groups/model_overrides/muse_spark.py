"""Config-time override declarations for Muse Spark."""

import os
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

# Muse Spark keeps a 2,048-token window on 46 of its 62 layers. At the generic 0.8
# fallback the SWA pool holds most of the KV budget at a few percent use while the
# 16 full layers run out at 32 long requests. Same default stock sets for
# DeepSeek-V4 and Inkling. Memory sizing only: window and attention math unchanged.
MUSE_SPARK_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.1


@_register_for("MuseSparkForConditionalGeneration")
def _muse_spark_overrides(server_args: Any, hf_config: Any) -> dict:
    """swa_full_tokens_ratio 0.1 when --swa-full-tokens-ratio is not given. On Hopper also
    NCCL NVLS (NVLink SHARP) for the NCCL collectives of the 16K-token prefill chunks
    (~20% faster at 128-256 MB on 8x H200) unless NCCL_NVLS_ENABLE is set."""
    cfg = resolving_view(server_args)
    out = {}
    if cfg.swa_full_tokens_ratio is None:
        out["swa_full_tokens_ratio"] = MUSE_SPARK_DEFAULT_SWA_FULL_TOKENS_RATIO
    if get_platform().is_sm90 and "NCCL_NVLS_ENABLE" not in os.environ:
        out["enable_nccl_nvls"] = True
    return out
