"""Config-time override declarations for Muse Spark."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import _register_for, resolving_view

logger = logging.getLogger(__name__)


@_register_for("MuseSparkForConditionalGeneration")
def _muse_spark_overrides(server_args: Any, hf_config: Any) -> dict:
    """KV pool split for the hybrid sliding-window / full-attention stack."""
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    # Sliding-window layers keep only their 2048-token window, so the SWA pool
    # needs a small fraction of the full-attention pool's tokens; the generic
    # 0.8 ratio would leave most of the KV budget idle in the SWA pool.
    if cfg.swa_full_tokens_ratio is None:
        overrides["swa_full_tokens_ratio"] = 0.1
        logger.info("Setting swa_full_tokens_ratio to 0.1 for Muse Spark.")
    return overrides
