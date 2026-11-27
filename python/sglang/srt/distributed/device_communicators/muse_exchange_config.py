"""Choose exchange policies for supported MuseSpark layouts."""

from functools import lru_cache
from sglang.srt.environ import envs


@lru_cache(maxsize=1)
def exchange_options():

    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_EXCHANGE.get(),
        envs.SGLANG_ENABLE_MUSE_SPARK_LARGE_FP32_SUMS.get(),
    )


def exchange_layout_supported(
    *,
    enabled,
    cuda,
    world_size,
    major,
    attention_tp,
    attention_dp,
    expert_ep,
    deterministic,
    muse_model=False,
):
    return (
        enabled
        and cuda
        and muse_model
        and world_size == 8
        and major == 9
        and attention_tp == world_size
        and attention_dp == 1
        and expert_ep == world_size
        and not deterministic
    )
