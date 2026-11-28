from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.hf_transformers_utils import get_config

logger = logging.getLogger(__name__)

MUSE_SPARK_ARCHITECTURES = ("MuseSparkForConditionalGeneration",)

MUSE_SPARK_CHAT_TEMPLATE_FILE = "chat_template.jinja"

# Graph-pool and KV-sizing switches the reference launcher (sglang_meta) sets.
MUSE_SPARK_ENV_DEFAULTS = (
    (envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_BORROW, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE, True),
    (envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING, True),
    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False),
)
# H200-measured: set first on SM90 so they win over the table above.
MUSE_SPARK_SM90_DEFAULTS = (
    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, True),
    (envs.SGLANG_ENABLE_DFLASH_PROMPT_LOOKUP, True),
    (envs.SGLANG_ENABLE_DFLASH_ROW_LOGPROBS, True),
    (envs.SGLANG_ENABLE_SM90_BF16_SPLITK_GEMM, True),
    (envs.SGLANG_LOGPROB_CHUNK_SIZE, 1024),
    (envs.SGLANG_ENABLE_SERIAL_PROMPT_CONVERSION, True),
)


def _muse_spark_arch_of(hf_config: Any) -> str | None:
    architectures = getattr(hf_config, "architectures", None) or []
    arch = architectures[0] if architectures else ""
    return arch if arch in MUSE_SPARK_ARCHITECTURES else None


def apply_muse_spark_env_defaults(server_args: Any) -> None:
    """Muse Spark environment defaults; an explicit value in the environment wins.

    Runs before handle_gpu_memory_settings, whose mem-fraction heuristic reads
    the post-capture switch.
    """
    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return
    hf_config = get_config(
        cfg.model_path,
        trust_remote_code=cfg.trust_remote_code,
        revision=cfg.revision,
        model_config_parser=cfg.model_config_parser,
    )
    arch = _muse_spark_arch_of(hf_config)
    if arch is None:
        return

    _resolve_chunk_slots(server_args, cfg, hf_config)
    applied = []
    sm90 = MUSE_SPARK_SM90_DEFAULTS if get_platform().is_sm90 else ()
    for field, value in sm90 + MUSE_SPARK_ENV_DEFAULTS:
        if not field.is_set():
            field.set(value)
            applied.append(f"{field.name}={value}")
    # The serialized NVFP4 checkpoint carries per-token activation scales.
    if (
        cfg.quantization == "modelopt_fp4"
        and not envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.is_set()
    ):
        envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.set(True)
        applied.append("SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=True")
    if applied:
        logger.info(f"{arch} environment defaults: {' '.join(applied)}")


def _resolve_chunk_slots(server_args, cfg, hf_config):
    text_config = getattr(hf_config, "text_config", hf_config)
    if (
        cfg.prefill_chunks_per_pass not in (None, 2)
        or not get_platform().is_sm90
        or not cfg.enable_layernorm_sp
        or cfg.pp_size != 1
        or cfg.disaggregation_mode != "null"
        or cfg.disable_radix_cache
        or cfg.disable_hybrid_swa_memory
        or cfg.enable_kv_cache_sharding
        or cfg.model_impl == "transformers"
        or not getattr(text_config, "is_hybrid_swa", False)
    ):
        return
    chunk = cfg.chunked_prefill_size
    slots = {"prefill_chunks_per_pass": 2}
    if chunk and chunk > 0 and chunk % 2 == 0 and chunk == cfg.max_prefill_tokens:
        if (chunk // 2) % (cfg.page_size or 1):
            slots["prefill_chunks_per_pass"] = 1
        else:
            slots.update(
                chunked_prefill_size=chunk // 2, prefill_request_chunk_size=chunk
            )
    declare_resolution(server_args, "apply_muse_spark_env_defaults", **slots)
    logger.info("Muse Spark prefill slots: %s", slots)


def muse_spark_chat_template_default(server_args: Any) -> str | None:
    """The checkpoint's Jinja chat template when --chat-template is not set.

    Reads the memoised model configuration only, like the architecture parser
    defaults it is declared next to.
    """
    cfg = resolving_view(server_args)
    if cfg.chat_template is not None:
        return None
    model_config = getattr(server_args, "_model_config", None)
    if model_config is None:
        return None
    arch = _muse_spark_arch_of(model_config.hf_config)
    if arch is None:
        return None
    template = _checkpoint_file(model_config, MUSE_SPARK_CHAT_TEMPLATE_FILE)
    if template is not None:
        logger.info(f"Defaulting --chat-template to '{template}' for {arch}.")
        return template
    logger.warning(
        f"{arch} checkpoint has no {MUSE_SPARK_CHAT_TEMPLATE_FILE}; "
        "--chat-template stays unset."
    )
    return None


def _checkpoint_file(model_config: Any, filename: str) -> str | None:
    model_path = getattr(model_config, "model_path", None)
    if not model_path:
        return None
    if os.path.isdir(model_path):
        candidate = os.path.join(model_path, filename)
        return candidate if os.path.isfile(candidate) else None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id=model_path,
            filename=filename,
            revision=getattr(model_config, "revision", None),
        )
    except (OSError, ValueError, ImportError):
        return None
