# Derived in part from muse_bf16_proj.py of https://github.com/vjeux/okc-2026, commit f35a41e (Apache-2.0); modified for
# SGLang. See the notice in muse_spark/router_stream.cuh.
# pack_weights follows pack_router of https://github.com/NathenFernandes/muse-bf16-proj, under the MIT License:
# Copyright (c) 2026 Nathen Fernandes. Permission is hereby granted, free of charge, to any person obtaining a copy of this
# software and associated documentation files (the "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
# copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
# ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""Split-BF16 router logits of Muse Spark for up to 128 tokens: one stream launch, one sum launch.

``logits[T, 256] = x[T, 8192] @ hi.T + x @ lo.T`` in FP32 for BF16 ``x``, where ``hi`` and
``lo`` are the BF16 halves of the FP32 router weight that ``MuseSpark1xRouter`` keeps for
its split-BF16 path (see ``muse_spark/router_stream.cuh``). Every logit is an FP32 sum
of BF16 products on BF16 tensor cores, as in the two cuBLAS GEMMs of that path; the two
differ in FP32 summation order only, and this kernel's order is fixed, so every launch
and every rank computes the same bits.
"""

from __future__ import annotations

import zlib
from typing import TYPE_CHECKING, Iterable

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    cuda_stubs_dir,
    is_hip_runtime,
    load_jit,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN_SIZE = 8192
NUM_EXPERTS = 256
MAX_TOKENS = 128
# K splits per row tile: 32 CTAs. Swept on H200 beside the pooler with real weights: from 10
# splits up the CTAs no longer fit on the SMs the pooler leaves free, and the join gets 1-4 us
# later. FP32 rounding at 8 splits is below cuBLAS's.
_SPLITS = 8
# Largest relative L2 distance from the exact product of the BF16 pair the startup check
# accepts. FP32 rounding is 1.0e-6 at 8 splits on H200; dropping the lo half alone costs 1.6e-3.
_MAX_REL_L2 = 1e-5


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_router_stream",
        cuda_files=["muse_spark/router_stream.cuh"],
        cuda_wrappers=[("run", "muse_spark_router_stream")],
        # cuTensorMapEncodeTiled is a driver API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def router_stream_supported(weight: torch.Tensor) -> bool:
    """The one router shape the kernel is built for, on CUDA SM90 (never ROCm, whose
    gfx90a reports (9, 0) too)."""
    return (
        weight.is_cuda
        and weight.dtype == torch.float32
        and weight.shape == (NUM_EXPERTS, HIDDEN_SIZE)
        and not is_hip_runtime()
        and torch.cuda.get_device_capability(weight.device) == (9, 0)
    )


def pack_weights(hi: torch.Tensor, lo: torch.Tensor) -> torch.Tensor:
    """``hi``, ``lo`` ``[256, 8192]`` as ``[row tile, K block, hi or lo, 64 rows, 64 k]``
    rows of 64 k, so that one TMA box reads a stage. The same BF16 values, moved."""
    tiles = [part.view(4, 64, 128, 64).permute(0, 2, 1, 3) for part in (hi, lo)]
    return torch.stack(tiles, dim=2).contiguous().view(-1, 64)


def router_stream(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``x @ (hi + lo).T`` as FP32 ``[T, 256]`` for BF16 ``x [T, 8192]``, T <= 128, and
    ``weights`` from ``pack_weights``. ``check_router_stream`` must have run in this
    process: it compiles the kernel, which a forward must not do."""
    x = x.contiguous()
    out = torch.empty(x.shape[0], NUM_EXPERTS, dtype=torch.float32, device=x.device)
    # The splits' partials belong to this call, like ``out``: two forwards whose launches
    # overlap on one GPU (PD multiplexing: a prefill beside a decode graph) share no buffer.
    partials = torch.empty(out.numel() * _SPLITS, dtype=torch.float32, device=x.device)
    _jit_module().run(x, weights, out, partials, _SPLITS)
    return out


def router_stream_partials(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``router_stream``'s stream launch alone: its FP32 partials ``[_SPLITS, T, 256]``,
    which the routing kernel then sums in split order (``muse_spark/routing.cuh``)."""
    x = x.contiguous()
    partials = torch.empty(
        _SPLITS, x.shape[0], NUM_EXPERTS, dtype=torch.float32, device=x.device
    )
    _jit_module().run(x, weights, None, partials.view(-1), _SPLITS)
    return partials


@torch.no_grad()
def check_router_stream(weight: torch.Tensor, token_counts: Iterable[int]) -> int:
    """Startup check on a real FP32 router weight, at each of ``token_counts``: the kernel
    must be within FP32 rounding of the exact product of the BF16 pair and repeat its own
    bits. Raises otherwise. Returns a CRC of every output's bits; the inputs are the same
    on every rank, so the ranks of a replicated router must get the same CRC."""
    hi = weight.to(torch.bfloat16)
    lo = (weight - hi.float()).to(torch.bfloat16)
    packed = pack_weights(hi, lo)
    exact_weights = (hi.double() + lo.double()).T
    # A CPU generator: the same rows on every rank, whatever its GPU's generator does.
    generator = torch.Generator().manual_seed(1234)
    crc = 0
    for num_tokens in token_counts:
        x = torch.randn((num_tokens, HIDDEN_SIZE), generator=generator)
        x = x.to(device=weight.device, dtype=torch.bfloat16)
        out = router_stream(x, packed)
        again = router_stream(x, packed)
        exact = x.double() @ exact_weights
        rel_l2 = float((out.double() - exact).norm() / exact.norm())
        if not rel_l2 <= _MAX_REL_L2:
            raise RuntimeError(
                f"router stream kernel is {rel_l2} from exact at T={num_tokens}"
            )
        if not torch.equal(out, again):
            raise RuntimeError(
                f"router stream kernel differs from itself at T={num_tokens}"
            )
        crc = zlib.crc32(out.cpu().numpy().tobytes(), crc)
    return crc
