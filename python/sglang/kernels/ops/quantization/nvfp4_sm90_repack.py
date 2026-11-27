"""Packed Hopper experts, adapted from SGLang PR 50800 for Muse's Marlin semantics."""

import msgspec
import torch


class Nvfp4Sm90Experts(msgspec.Struct, frozen=True):
    """One losslessly packed copy of a layer's local experts and block scales.

    gs13/gs2 are FP32 containers of the original BF16 global gains multiplied
    by 2^119, matching the stock Marlin decoder and epilogue boundaries.
    """

    w13: torch.Tensor  # uint8 [E, 2 I / 256, H / 64, 16, 576]
    w2: torch.Tensor  # uint8 [E, H / 256, I / 64, 16, 576]
    gs13: torch.Tensor  # float32 [E], shared gate/up global gain
    gs2: torch.Tensor  # float32 [E], down-projection global gain
    hidden: int
    intermediate: int
