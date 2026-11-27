# _encode_e4m3 transcribes PyTorch c10/util/Float8_e4m3fn.h semantics.
# Source: https://github.com/pytorch/pytorch/blob/v2.11.0/c10/util/Float8_e4m3fn.h
# SPDX-License-Identifier: BSD-3-Clause (PyTorch-derived conversion)
# From PyTorch:
#
# Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
# Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
# Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
# Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
# Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
# Copyright (c) 2011-2013 NYU                      (Clement Farabet)
# Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
# Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
# Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)
#
# From Caffe2:
#
# Copyright (c) 2016-present, Facebook Inc. All rights reserved.
#
# All contributions by Facebook:
# Copyright (c) 2016 Facebook Inc.
#
# All contributions by Google:
# Copyright (c) 2015 Google Inc.
# All rights reserved.
#
# All contributions by Yangqing Jia:
# Copyright (c) 2015 Yangqing Jia
# All rights reserved.
#
# All contributions by Kakao Brain:
# Copyright 2019-2020 Kakao Brain
#
# All contributions by Cruise LLC:
# Copyright (c) 2022 Cruise LLC.
# All rights reserved.
#
# All contributions by Tri Dao:
# Copyright (c) 2024 Tri Dao.
# All rights reserved.
#
# All contributions by Arm:
# Copyright (c) 2021, 2023-2025 Arm Limited and/or its affiliates
#
# All contributions from Caffe:
# Copyright(c) 2013, 2014, 2015, the respective contributors
# All rights reserved.
#
# All other contributions:
# Copyright(c) 2015, 2016 the respective contributors
# All rights reserved.
#
# Caffe2 uses a copyright model similar to Caffe: each contributor holds
# copyright over their contributions to Caffe2. The project versioning records
# all such contribution and copyright details. If a contributor wants to further
# mark their specific copyright on a particular contribution, they should
# indicate their copyright solely in the commit message of the change when it is
# committed.
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#
# 3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
#    and IDIAP Research Institute nor the names of its contributors may be
#    used to endorse or promote products derived from this software without
#    specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Fused BF16/FP16 -> FP8 e4m3fn cast + NHD KV-cache slot scatter.

On the CUDA NHD path of ``MHATokenToKVPool.set_kv_buffer`` this replaces the
eager ``cache_k.to(torch.float8_e4m3fn)`` temporaries plus the JIT
``store_cache`` byte copy with one Triton kernel that encodes each row and
stores it at its slot.

The encoder transcribes the stock CUDA cast exactly. torch v2.14.1
``aten/src/ATen/native/cuda/Copy.cu`` (``ConvertToFloat8E4M3fnOp``) lowers the
eager cast to ``cvt.rn.satfinite.e4m3x2`` (``__NV_SATFINITE``/``__NV_E4M3``)
when built with CUDA >= 13 for SM >= 89: round-to-nearest-even, subnormals
kept, overflow and +-inf clamped to the max finite +-448 (0x7e/0xfe), NaN
canonicalized to positive 0x7f. The software c10 conversion used on other
builds maps +-inf and finite overflow to NaN instead of clamping and can keep
the sign of NaN payloads, so dispatch below requires that hardware-cast
envelope. Any configuration the replacement could change keeps the
unmodified stock path.

Integer transcription; cast semantics per PyTorch's cuda_fp8 conversion
(BSD-3-Clause).
"""

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op


# The fused store transcribes the eager cast only when this process exposes
# float8_e4m3fn and reports a CUDA 13 build. A missing attribute, or a
# version string that is absent or not numeric, keeps the stock path.
# Device capability is still checked separately. No product name is read.
def _eager_e4m3_cast_available() -> bool:
    """Whether this build can lower an eager e4m3 cast to the satfinite cvt.

    The attribute transcribed by ``_encode_e4m3`` is ``torch.float8_e4m3fn``.
    """
    dtype = getattr(torch, "float8_e4m3fn", None)
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if dtype is None or not isinstance(cuda, str):
        return False
    major = cuda.split(".")[0]
    return major.isdigit() and int(major) >= 13


@triton.jit
def _encode_e4m3(x):
    # Integer equivalent of the CUDA 13 ATen cast: ATen Copy.cu
    # ConvertToFloat8E4M3fnOp -> cvt.rn.satfinite.e4m3x2 (__NV_SATFINITE):
    # RNE, subnormals kept, overflow/inf clamp 0x7e/0xfe, NaN -> 0x7f canonical.
    u = x.to(tl.float32).to(tl.uint32, bitcast=True)
    sign = (u >> 24) & 128
    mag = u & 0x7FFFFFFF
    den = (
        (mag.to(tl.float32, bitcast=True) + 16384.0).to(tl.uint32, bitcast=True)
        - (141 << 23)
    ) & 255
    normal = ((mag + 0xC4000000 + 0x7FFFF + ((mag >> 20) & 1)) >> 20) & 255
    normal = tl.where(normal == 127, 126, normal)
    low = tl.where(mag < (121 << 23), den, normal)
    is_nan = mag > 0x7F800000
    high = tl.where(is_nan, 127, 126)
    out = tl.where(mag >= (1087 << 20), high, low)
    out = tl.where(is_nan, out, out | sign)
    return out.to(tl.uint8)


@triton.jit
def _cast_store_kernel(
    K,
    V,
    KC,
    VC,
    LOC,
    DK: tl.constexpr,
    DV: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SCK: tl.constexpr,
    SCV: tl.constexpr,
    SL: tl.constexpr,
    CAP: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    slot = tl.load(LOC + row * SL)
    # Same slot contract as the stock store_cache writer: the caller hands
    # every launch allocator-unique slots inside [0, CAP). The assert pins
    # that contract only when Triton runs with device asserts enabled
    # (``TRITON_DEBUG`` or an explicit ``debug=True`` launch); production
    # leaves it compiled out.
    tl.device_assert((slot >= 0) & (slot < CAP), "invalid KV write slot")
    k = tl.load(K + row * SK + j, j < DK, other=0).to(tl.float32)
    v = tl.load(V + row * SV + j, j < DV, other=0).to(tl.float32)
    # Same write policy as the stock store_cache writer: the reserved padding
    # slot 0 is skipped; callers must supply in-range slots (see store contract).
    valid = (slot > 0) & (slot < CAP)
    tl.store(KC + slot * SCK + j, _encode_e4m3(k), valid & (j < DK))
    tl.store(VC + slot * SCV + j, _encode_e4m3(v), valid & (j < DV))


@register_custom_op(mutates_args=["k_cache", "v_cache"])
def _cast_store(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    size_limit: int,
) -> None:
    """Encode K/V rows as e4m3fn bytes and store them at their ``loc`` slots.

    Mirrors the stock ``store_cache`` contract: ``loc`` selects one cache row
    per source row, slot 0 (the reserved CUDA-graph padding slot) is skipped,
    and the caller guarantees slots inside ``[0, size_limit)`` and unique
    destinations -- the stock writer's range assert assumes the same, and its
    scatter gives a repeated destination no defined winner either.
    """
    _cast_store_kernel[(k.shape[0],)](
        k,
        v,
        k_cache,
        v_cache,
        loc,
        k.shape[1],
        v.shape[1],
        k.stride(0),
        v.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        loc.stride(0),
        size_limit,
        triton.next_power_of_2(max(k.shape[1], v.shape[1])),
        num_warps=4,
        enable_fp_fusion=False,
    )


# Kernel specializations already compiled in this process, keyed on every
# constexpr and pointer-alignment input below. A cold specialization must not
# build during CUDA graph capture, so it falls back to stock there.
_ready = frozenset()


def _hw_satfinite_cast(t: torch.Tensor) -> bool:
    """Whether the stock eager cast on ``t``'s device lowers to the hardware
    satfinite conversion that ``_encode_e4m3`` transcribes bit-exactly."""
    return (
        t.is_cuda
        and _eager_e4m3_cast_available()
        and torch.cuda.get_device_capability(t.device) >= (8, 9)
    )


def _row_view(t: torch.Tensor, width: int):
    """``t.view(-1, width)`` when the tail dims merge into a row with no copy;
    None otherwise (caller then keeps the stock path)."""
    if t.dim() < 1 or width <= 0 or t.stride(-1) != 1 or t.numel() % width:
        return None
    for d in range(1, t.dim() - 1):
        if t.stride(d) != t.stride(d + 1) * t.shape[d + 1]:
            return None
    if any(s < 0 for s in t.stride()):
        return None
    try:
        return t.view(-1, width)
    except RuntimeError:
        return None


def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two non-negative-stride tensor spans can share one byte."""
    if not a.numel() or not b.numel():
        return False
    if any(s < 0 for t in (a, b) for s in t.stride()):
        return True  # unknown span shape: stay conservative

    def _span(t):
        return (
            t.data_ptr(),
            t.data_ptr()
            + (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride())))
            * t.element_size(),
        )

    x, y = _span(a), _span(b)
    return x[0] < y[1] and y[0] < x[1]


def try_cast_store(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    k_scale,
    v_scale,
    *,
    row_bytes: int,
    v_row_bytes: int,
    size_limit: int,
) -> bool:
    """Perform the fused FP8 cast + scatter, or leave everything to stock.

    Eligibility is computed from tensor and device properties only: a CUDA
    device whose stock cast is the hardware satfinite conversion, BF16/FP16
    sources, uint8 cache rows, matching row widths, an int32/int64 slot per
    row, and no overlap between a write span and a read span (the stock path
    materializes the casts before scattering). Inside ``torch.compile``
    regions and during CUDA graph capture of a cold specialization the
    dispatch stays on stock. Returns False without touching
    any tensor when the stock path must run instead; returns True after
    storing. The optional scales keep their stock order and in-place ``div_``
    rounding.

    ``loc`` is the call's write window: the engine hands every call distinct
    slots inside ``[0, size_limit)`` (the allocator's guarantee; the reserved
    padding slot 0 is the only repeat and both writers skip it). A ``loc``
    repeating a nonzero destination has no defined winner in the stock
    scatter either -- racing row writes -- so this kernel keeps that contract
    instead of imposing an ordering of its own.
    """
    if not (
        _hw_satfinite_cast(k)
        and not torch.compiler.is_compiling()
        and k.dtype == v.dtype
        and k.dtype in (torch.bfloat16, torch.float16)
        and k_cache.dtype == v_cache.dtype == torch.uint8
        and all(t.device == k.device for t in (v, k_cache, v_cache, loc))
        and loc.dim() == 1
        and loc.dtype in (torch.int32, torch.int64)
        and loc.stride(0) >= 0
    ):
        return False
    kk = _row_view(k, row_bytes)
    vv = _row_view(v, v_row_bytes)
    kc = _row_view(k_cache, row_bytes)
    vc = _row_view(v_cache, v_row_bytes)
    if kk is None or vv is None or kc is None or vc is None:
        return False
    if not (kk.shape[0] == vv.shape[0] == loc.numel()):
        return False
    if kc.shape[0] < size_limit or vc.shape[0] < size_limit:
        return False
    if _overlap(kc, vc) or any(
        _overlap(dst, src) for dst in (kc, vc) for src in (kk, vv, loc)
    ):
        return False
    if kk.shape[0] == 0:
        return True
    key = (
        k.device.index,
        k.dtype,
        loc.dtype,
        kk.shape[1],
        vv.shape[1],
        kk.stride(0),
        vv.stride(0),
        kc.stride(0),
        vc.stride(0),
        loc.stride(0),
        size_limit,
        kk.data_ptr() % 16 == 0,
        vv.data_ptr() % 16 == 0,
        kc.data_ptr() % 16 == 0,
        vc.data_ptr() % 16 == 0,
        loc.data_ptr() % 16 == 0,
    )
    global _ready
    with torch.cuda.device(k.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing and key not in _ready:
        return False
    # Same order, same operator, same in-place dtype rounding as the stock
    # scale path; no mutation happens until every fallback check has passed.
    if k_scale is not None:
        k.div_(k_scale)
    if v_scale is not None:
        v.div_(v_scale)
    with torch.cuda.device(k.device):
        _cast_store(kk, vv, kc, vc, loc, size_limit)
    if not capturing:
        _ready = _ready | {key}
    return True
