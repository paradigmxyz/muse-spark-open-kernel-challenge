"""Config-time override declarations for muse_spark."""
import logging
import os
from typing import Any, Dict
from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
logger = logging.getLogger(__name__)
_DEFAULT_SWA_FULL_TOKENS_RATIO = 0.05
@_register_for("MuseSpark1xForCausalLM", "MuseSparkForConditionalGeneration")
def _muse_spark_overrides(server_args: Any, hf_config: Any) -> Dict[str, Any]:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if cfg.swa_full_tokens_ratio is None:
        ratio = float(
            os.environ.get(
                "SGLANG_OKC_SWA_FULL_TOKENS_RATIO", _DEFAULT_SWA_FULL_TOKENS_RATIO
            )
        )
        overrides["swa_full_tokens_ratio"] = ratio
        logger.info(
            f"Setting swa_full_tokens_ratio to {ratio} for "
            f"{hf_config.architectures[0]}."
        )
    return overrides
