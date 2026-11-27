from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.connector import ConnectorType, parse_connector_type
from sglang.srt.environ import envs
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
    # Muse-only defaults below.
    (envs.SGLANG_ENABLE_MIXED_VERIFY, True),
    (envs.SGLANG_ENABLE_MIXED_VERIFY_LOGPROBS, True),
    (envs.SGLANG_ENABLE_DFLASH_NGRAM, True),
    (envs.SGLANG_ENABLE_DFLASH_WINDOW_KV, True),
    (envs.SGLANG_ENABLE_DFLASH_EXTEND_WAR_READ_DONE, True),
    (envs.SGLANG_ENABLE_DFLASH_SHARDED_VERIFY_LOGPROBS, True),
    (envs.SGLANG_ENABLE_DFLASH_TREE_VERIFY, True),
    (envs.SGLANG_LOGPROB_CHUNK_SIZE, 1024),
    (envs.SGLANG_OPT_MUSE_SPARK, True),
    (envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS, 8),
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


def start_muse_spark_jit_prebuild(gpu_id):
    import functools
    import threading

    import torch

    from sglang.kernels.jit.utils import parallel_compile
    from sglang.kernels.ops.activation.activation import activation_module
    from sglang.kernels.ops.attention import muse_spark_prefill_attn as attn
    from sglang.kernels.ops.communication import all_reduce
    from sglang.kernels.ops.communication import muse_spark_all_gather as gather
    from sglang.kernels.ops.communication import muse_spark_boundary_comm_fused as comm
    from sglang.kernels.ops.kvcache import hicache, kvcache
    from sglang.kernels.ops.layernorm import muse_spark_norm_gate_jit as gate
    from sglang.kernels.ops.layernorm import muse_spark_norm_residual_jit as norm
    from sglang.kernels.ops.moe import muse_spark_routing_jit as routing
    from sglang.kernels.ops.moe import nvfp4_small_moe as moe
    from sglang.kernels.ops.speculative.sampling import _jit_sampling_module

    p, bf16 = functools.partial, torch.bfloat16
    builds = [
        moe._big_module, moe._module, attn.module, p(norm._jit_module, 8192, 512, False, 1),
        p(norm._jit_module, 8192, 256, True, 1), p(routing._jit_module, 8, 8, 0, 4), p(routing._jit_module, 8, 8, 0, 1),
        p(gate._jit_module, bf16, 64, True), p(gate._jit_module, bf16, 64, False), p(all_reduce.get_all_reduce_module, bf16, 8),
        p(activation_module, bf16), p(gather._jit_module, 8192, 8), p(comm._gather_module, 8192, 8, False),
        p(comm._gather_module, 4096, 8, True), p(comm._gather_module, 2048, 8, False),
        p(comm._finalize_module, 4096, 8, True, 1), p(comm._finalize_module, 4096, 8, True, 8),
        p(kvcache._jit_kvcache_module, 256, 256, 32), p(_jit_sampling_module, 4, True),
    ]
    for size in (128, 256):
        builds += [
            p(hicache._jit_hicache_staged_module, element_size=size, unroll=4, block_quota=2),
            p(hicache._jit_hicache_module, element_size=size, unroll=4, block_quota=2),
        ]

    def run():
        torch.cuda.set_device(gpu_id)
        try:
            parallel_compile(builds)
        except Exception as e:
            logger.warning("Muse Spark JIT prebuild: %r", e)

    threading.Thread(target=run, name="muse-jit-prebuild", daemon=True).start()
