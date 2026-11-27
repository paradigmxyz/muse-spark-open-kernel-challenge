from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    model_config_of,
    resolving_view,
)
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.hf_transformers_utils import get_config

logger = logging.getLogger(__name__)

MUSE_SPARK_ARCHITECTURES = ("MuseSparkForConditionalGeneration",)

# Smallest prefill batch that runs LayerNorm SP under the Hopper default. Per
# layer SP trades two all-reduces for four all-gathers / reduce-scatters plus
# the route gathers, a fixed latency cost, against replicated projection, router
# and norm work that grows with the token count. The crossover is modelled at a
# few hundred tokens; 1024 keeps single short extends on the all-reduce path.
MUSE_SPARK_HOPPER_SP_MIN_TOKENS = 1024

MUSE_SPARK_CHAT_TEMPLATE_FILE = "chat_template.jinja"

# Graph-pool and KV-sizing switches the reference launcher (sglang_meta) sets.
MUSE_SPARK_ENV_DEFAULTS = (
    (envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_BORROW, True),
    (envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE, True),
    (envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING, True),
    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False),
    # Decode graphs at every batch size up to 16, then every other size. Padding
    # a DFlash batch by one request adds 8 verify rows x top-8 = 64 expert routes.
    # A small verify step is bound by expert weight reads, and padded routes cost
    # new weight reads while the batch leaves experts untouched. Under uniform
    # routing, 16 requests (1024 routes) leave e^-4 (2 %) of the 256 experts
    # untouched, against 14 % at stock's 8: 16 = 4 x 256 experts / 64 routes. Past
    # it padding costs rows, not weights; the extra graphs share the graph pool.
    (envs.SGLANG_SPEC_CUDA_GRAPH_DENSE_MAX_BS, 16),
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

    applied = []
    for field, value in MUSE_SPARK_ENV_DEFAULTS:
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


def apply_muse_spark_hopper_layernorm_sp_default(server_args: Any) -> None:
    """LayerNorm SP prefill defaults for Muse Spark on Hopper with Marlin experts.

    Without SP every TP rank runs the expert pooling and unpooling projections,
    the router and the boundary norms over the whole prefill batch. With SP each
    rank runs them on its 1/tp sequence shard for the same communication volume,
    and the Marlin experts run on the gathered sequence.

    A resolution step of its own, after the MoE and speculative resolution (so
    the fields read here are final) and before handle_layernorm_sp validates.
    It turns SP on unless --enable-layernorm-sp is given or
    SGLANG_MUSE_SPARK_HOPPER_LAYERNORM_SP=0, and, whether SP is on by default or
    by flag, resolves layernorm_sp_min_tokens to the small-batch threshold
    unless SGLANG_LAYERNORM_SP_MIN_TOKENS is set. It writes nothing to the
    environment, so a later engine in the same process starts from its own
    arguments.
    """
    cfg = resolving_view(server_args)
    if not (
        get_platform().is_sm90
        and cfg.moe_runner_backend == "marlin"
        and cfg.quantization == "modelopt_fp4"
        and cfg.moe_a2a_backend == "none"
        # TP8/EP8 only: measured on H200; at EP4 the prompt expert kernel stays off.
        and (cfg.tp_size, cfg.ep_size) == (8, 8)
        and cfg.pp_size == 1
        and cfg.attn_cp_size == 1
        and cfg.dcp_size == 1
        and not attn_dp_enabled_of(cfg)
        and cfg.speculative_algorithm in (None, "DFLASH")
    ):
        return
    if _muse_spark_arch_of(model_config_of(server_args).hf_config) is None:
        return
    by_default = not cfg.enable_layernorm_sp
    if by_default and not envs.SGLANG_MUSE_SPARK_HOPPER_LAYERNORM_SP.get():
        return
    fields = {"enable_layernorm_sp": True} if by_default else {}
    if envs.SGLANG_LAYERNORM_SP_MIN_TOKENS.is_set():
        min_tokens = envs.SGLANG_LAYERNORM_SP_MIN_TOKENS.get()
    else:
        min_tokens = MUSE_SPARK_HOPPER_SP_MIN_TOKENS
        fields["layernorm_sp_min_tokens"] = min_tokens
    if fields:
        declare_resolution(
            server_args, "apply_muse_spark_hopper_layernorm_sp_default", **fields
        )
    logger.info(
        "Muse Spark on Hopper with Marlin experts: LayerNorm SP prefill from %d "
        "tokens, %s.",
        min_tokens,
        (
            "on by default (SGLANG_MUSE_SPARK_HOPPER_LAYERNORM_SP=0 turns it off)"
            if by_default
            else "on by --enable-layernorm-sp"
        ),
    )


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
