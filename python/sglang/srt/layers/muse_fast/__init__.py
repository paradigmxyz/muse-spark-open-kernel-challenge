
from __future__ import annotations

import functools

import torch

from sglang.srt.environ import envs


_SUPPORTED_CONFIG = dict(
    hidden_size=8192,
    head_dim=64,
    num_attention_heads=128,
    num_key_value_heads=16,
    num_local_experts=256,
    num_experts_per_tok=8,
    moe_hidden_size=4096,
    moe_intermediate_size=4096,
    sliding_window=2048,
    output_multiplier=0.17677669529663687,
    routed_scaling_factor=1.0,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
)
_CONFIG_OK = {"ok": False}


def check_config(config) -> None:
    _CONFIG_OK["ok"] = all(getattr(config, k) == v for k, v in _SUPPORTED_CONFIG.items()) and set(
        config.mlp_layer_types
    ) == {"sparse"}


@functools.lru_cache(maxsize=1)
def _platform_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def enabled() -> bool:
    if not envs.SGLANG_MUSE_FAST.get() or not _CONFIG_OK["ok"] or not _platform_ok():
        return False
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return (
        parallel.tp_size == 8
        and parallel.moe_ep_size == 8
        and parallel.moe_tp_size == 1
        and not parallel.enable_layernorm_sp
    )
