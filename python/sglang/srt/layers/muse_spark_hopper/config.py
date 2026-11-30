"""Opt-out switches for the Muse Spark Hopper path, read once from the environment the launcher gives every rank:
SGLANG_MUSE_SPARK_HOPPER_<FIELD> (enabled: SGLANG_MUSE_SPARK_HOPPER).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, fields

logger = logging.getLogger(__name__)

ENV_PREFIX = "SGLANG_MUSE_SPARK_HOPPER"
_VALUES = {
    "1": True,
    "true": True,
    "on": True,
    "0": False,
    "false": False,
    "off": False,
}


@dataclass(frozen=True)
class Config:
    # =0: everything stock
    enabled: bool = True
    # =0: every routed-expert call on R3
    moe_v3: bool = True
    # =0: prefill on the TP path instead of stock's LayerNorm SP
    sp_prefill: bool = True
    # =0: the DFLASH drafter's fc replicated, as stock
    draft_fc: bool = True
    # =1: the SP prefill's qkv all-gather and GEMM as torch's fused op (sp_fused.py)
    sp_fused: bool = True
    # =1: with sp_fused, the o projection's GEMM and reduce-scatter too
    sp_fused_rs: bool = False
    # =1: SP layers of 8K+ tokens as two micro-batches (sp_pipe.py; sp_fused keeps the rest)
    sp_pipe: bool = False
    # =1: prompt-lookup drafts in DFLASH's greedy verify steps (prompt_lookup.py); a build without the switch ships
    # neither the module nor its stock edits, nor this field
    ngram: bool = True
    # =1: the NVFP4 layers' experts placed once across the EP ranks by their prefill routes (eplace.py)
    eplace: bool = True
    # =0: a DFLASH verify step's layers on stock's kernels (moe_v3 still runs their experts)
    verify_layer: bool = True
    # =0: the verify layers keep stock's attention (attn_vj is not built)
    verify_attention: bool = True
    # The chat front end's parts (front_end.py); =0: stock's pass
    chat_segments: bool = True
    chat_lazy_text: bool = True
    chat_prompt_ids: bool = True
    chat_schema_memo: bool = True


def env_name(field: str) -> str:
    return ENV_PREFIX if field == "enabled" else f"{ENV_PREFIX}_{field.upper()}"


def from_env(env=None) -> Config:
    """The defaults, each overridden by its environment variable where set: 1 / true / on or 0 / false / off (any
    case). Another value keeps the default, with a warning."""
    env = os.environ if env is None else env
    values = {}
    for f in fields(Config):
        name = env_name(f.name)
        raw = env.get(name)
        if raw is None:
            continue
        value = _VALUES.get(raw.strip().lower())
        if value is None:
            logger.warning(
                "%s=%r is not 1 / true / on or 0 / false / off: ignored", name, raw
            )
        else:
            values[f.name] = value
    return Config(**values)
