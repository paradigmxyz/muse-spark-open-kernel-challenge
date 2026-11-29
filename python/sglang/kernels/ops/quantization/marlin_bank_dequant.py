"""The Marlin NVFP4 bank's expansion to BF16: a pure format conversion of the repacked
words and e4m3 scale codes, used by the MoE bank path (kernels/ops/moe/marlin_bank.py).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _dequant_module() -> Module:
    return load_jit(
        "marlin_bank_dequant",
        cuda_files=["moe/marlin_bank_dequant.cuh"],
        cuda_wrappers=[("dequant", "MarlinBankDequant::run")],
    )


def build_marlin_bank_dequant() -> None:
    """Build the JIT module, so a long forward does not."""
    _dequant_module()


def marlin_bank_dequant(
    wq: torch.Tensor, ws: torch.Tensor, out: torch.Tensor, row0: int
) -> None:
    """out [E, R_out, K] bf16 = W_q x 2^-7 for the bank's rows row0 .. row0 + R_out - 1,
    from the repacked words wq and scale codes ws. row0 and R_out are multiples of 64; row0
    has no default, so a short out always says which rows it takes."""
    k_tiles = out.shape[2] // 16
    # The largest chunk that divides the bank, up to 64 tiles per CTA.
    # Tuned on H200 at K = 4096; re-tune when the kernel changes.
    _dequant_module().dequant(
        wq, ws.view(torch.uint8), out, math.gcd(k_tiles, 64), row0
    )
