"""Config-time override declarations for Muse Spark (Open)."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)

logger = logging.getLogger(__name__)


@_register_for(
    "MuseSpark1xForCausalLM",
    "MuseSparkForConditionalGeneration",
)
def _muse_spark_overrides(server_args: Any, hf_config: Any) -> dict:
    """Profiled serving defaults for the hybrid SWA Muse Spark models.

    Both official serving recipes size the sliding-window KV pool at 0.1 of
    the full-attention pool and bound prefill/decode interference with an
    interval in the swept 6-64 range. Apply them only where the operator
    left the knobs unset. Mixed chunk is not model-overridable in this
    tree's publish gate; it is set through the launch flags instead
    (DFLASH declares supports_mixed_chunk).
    """
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if cfg.swa_full_tokens_ratio is None:
        overrides["swa_full_tokens_ratio"] = 0.1
    if cfg.prefill_decode_interval is None:
        overrides["prefill_decode_interval"] = 16
    if overrides:
        logger.info(f"Applying Muse Spark serving defaults: {overrides}")
    return overrides
