"""Muse Spark's NVFP4 routed experts, sequence-parallel prefill, DFLASH drafter fc and verify layers on Hopper (sm90).

Only for Muse Spark on sm90 with NVFP4 experts of the kernels' shapes (hooks.model_constructed); otherwise every hook
gives the stock answer. Each part has a switch in config.py. Nothing computes below stock's precision: NVFP4 is
decoded exactly, activations are BF16 and sums FP32, rounded where stock rounds or at fewer points.
"""

from . import hooks

__all__ = ["hooks"]
