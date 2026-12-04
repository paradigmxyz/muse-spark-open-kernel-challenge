"""Fused gated attention for Muse Spark target verify on SM90 (ported from gauravjain14/muse_attention_decode)."""

from sglang.kernels.ops.attention.muse_spark_verify.verify_attention import (
    MuseSparkFusedVerifyAttention,
)

__all__ = ["MuseSparkFusedVerifyAttention"]
