# okc: problem=muse_moe_w4a16
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele
# Licensed under the Apache License, Version 2.0
# Apache-2.0 NOTICE:
#   - Original Muse NVFP4 scale-packet & persistent TMA streaming MoE implementation.
#   - Stage-column geometry in wide engine adapted from alygg77/okc-muse-spark-kernels (Apache-2.0).
#   - Whole-row finalization in wide engine adapted from muse-open-kernel-challenge / team keell0renz (Apache-2.0).
"""Muse W4A16 MoE — Clean Modular Architecture (`moe_clean_s47`).

Official Rules & Maintainer Clarifications Compliance (`docs/RULINGS_NOV4.md`, 2026-11-04):
  1. Ruling A — Readable Source, Cgroup-Bounded `prepare()` (`<= 300s`), & CUDAGraph Safety:
     - All CUDA/C++ kernels compile from plain, human-readable source files (`cuda/include/*.cuh`,
       `cuda/tu01..tu04.cu`, `cuda/bind_*.cpp`) via `torch.utils.cpp_extension.load`.
     - Zero prebuilt binaries, zero base64/zlib/compression blobs, zero opaque numeric/hex lookup
       tables (the GF(2) `XOR8B` bit-permutation masks are derived analytically at import time from
       the 4-line hardware decode equations), and zero runtime regex surgery on CUDA strings.
     - Parallel compilation across the 4 translation units is bounded by cgroup v2/v1 CPU quota
       (`/sys/fs/cgroup/cpu.max`, `cpu.cfs_quota_us`) and `os.sched_getaffinity(0)`.
     - `kernel_fn()` / `run()` is 100% CUDAGraph-capturable and honours the caller's active CUDA
       stream (`at::cuda::getCurrentCUDAStream()`), with zero host-device syncs.
  2. Ruling B — Batch-Regime Lossless Weight Layouts in `prepare()` (Ben Hinshaw Nov 2; Justin Wang Nov 4):
     - `prepare(weights)` never mutates the caller's `weights` dictionary or tensors.
     - Stores lossless repacked NVFP4 (`E2M1` + `E4M3` + `FP32` global scale) weight layouts selected
       solely by batch size `M`:
         * `1 <= M <= 8`   (`tu01_tiny_m1_8.cu`)       -> `state['tiny_banks']` (strip-major + S9 + XOR8B)
         * `9 <= M <= 32`  (`tu02_small_pair_m9_32.cu`) -> `bank['s31_small']` (paired + S9 + XOR8B)
         * `33 <= M <= 63` (`tu03_gather_m33_63.cu`)    -> `bank['bank']` (8-bit scale + `_PAIR_BITS`)
         * `M >= 64`       (`tu04_wide_m64_1024.cu`)    -> `bank['s31_wide']` (LV32 + S9 + XOR8B; `1024`-sliced for `M > 1024`)
     - Zero pre-dequantization to BF16/FP16/FP8; all weights remain 4-bit `E2M1` + `E4M3` block scales.
     - All streaming weight TMA/global loads use `L2::evict_first`; no cross-replay L2 residency pinning is used.
  3. Ruling C — Direct `y * (1 + w)` BF16 Rounding, SFU Approximations, & Untouched Top-8 Routing:
     - Tensor Core `mma.sync` / `wgmma.mma_async` accumulate in FP32; SwiGLU (`ex2.approx`, `rcp.approx`)
       and W2 `y * (1 + post_norm_w)` round directly to BF16 without synthetic extra round-trips.
     - Split-K MoE partial-tile combine and post-expert RMSNorm `sumsq` accumulate in FP32 across all
       4,096 columns prior to `rsqrtf`.
     - External `topk_ids` and `topk_weights` are consumed verbatim and never modified.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import threading
from typing import TypedDict

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Model & weight-tile geometry constants
# ---------------------------------------------------------------------------
D_HIDDEN = 4096
D_EXPERT = 4096
HIDDEN_FULL = 8192
N_LOCAL = 32
TOP_K = 8
N_EXPERTS = 256
POST_NORM_EPS = 1e-8

# Weight item geometry: 256 rows x 128 K per item; 8 k16 steps per item.
TROWS = 256
KCI = 128
KSTEPS = KCI // 16                      # 8
ITEM_CODE_BYTES = TROWS * KCI // 2      # 16,384 B
ITEM_SCALE_BYTES = TROWS * KSTEPS       # 2,048 B: one byte per (row, k16 block)
ITEM_BYTES = ITEM_CODE_BYTES + ITEM_SCALE_BYTES  # 18,432 B
KCH = D_HIDDEN // KCI                   # 32 k-chunks per tile (both GEMMs have K = 4096)
RT_A = 2 * D_EXPERT // TROWS            # 32 W13 row tiles
RT_B = D_HIDDEN // TROWS                # 16 W2 row tiles
ITEMS_A = RT_A * KCH                    # 1,024
ITEMS_B = RT_B * KCH                    # 512
EXPERT_ITEMS = ITEMS_A + ITEMS_B        # 1,536

# Lossless E4M3 scale encoding:
# Every E4M3 magnitude |s| satisfies bf16(|s| * 2^SCALE_K) == (b << 4) | SCALE_BASE.
# MMA sees e2m1 * s * 2^(SCALE_K - 126); epilogue multiplies by gs * 2^(126 - SCALE_K).
SCALE_K = 75
SCALE_BASE = 0x6000
GS_FIX = 2.0 ** (126 - SCALE_K)
M0_MASK = 0x81C081C0

CHUNK = 32
MAX_TOKENS_PER_LAUNCH = 4096
MAX_STAGES = 8
BROW = 272
PART_TILES = 48 * 48
MAX_SLOTS = 608
MAX_GRID = 2 * 132 + 64
WIDE_MIN_TOKENS = int(os.environ.get("MOE_WIDE_MIN", "128"))
TINY_BS1_GRID_CAP = int(os.environ.get("MOE_BS1_G128", "1"))
STATIC_FIRST_SMALL = int(os.environ.get("MOE_STATIC_M16", "1"))
WIDE_SUBSTAGE_SPLIT = int(os.environ.get("MOE_WIDE_SUBSTAGE_SPLIT", "2"))
WIDE_STATIC_COMPUTE = int(os.environ.get("MOE_WIDE_STATIC_COMPUTE", "1"))
WIDE_BF16_PART = int(os.environ.get("MOE_WIDE_BF16_PART", "0"))


# ---------------------------------------------------------------------------
# Public TypedDict contracts (`problems/muse_moe_w4a16/reference.py`)
# ---------------------------------------------------------------------------
class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], post-expert RMSNorm weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0..255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


# ---------------------------------------------------------------------------
# Cgroup-aware parallel build sizing & 4-TU extension loader
# ---------------------------------------------------------------------------
def _parse_cpuset_count(spec: str) -> int:
    total = 0
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            total += int(hi) - int(lo) + 1
        else:
            total += 1
    return total


def _cgroup_max_jobs(cap: int = 16) -> int:
    """Compute safe parallel compiler worker count from cgroup v2/v1 CPU quota & affinity."""
    try:
        aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff = os.cpu_count() or 8

    for cs_path in (
        "/sys/fs/cgroup/cpuset.cpus.effective",
        "/sys/fs/cgroup/cpuset/cpuset.effective_cpus",
        "/sys/fs/cgroup/cpuset/cpuset.cpus",
    ):
        try:
            with open(cs_path) as fc:
                cnt = _parse_cpuset_count(fc.read())
            if cnt > 0:
                aff = min(aff, cnt)
        except (OSError, ValueError):
            pass

    quota_cpus = aff
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            parts = f.read().strip().split()
        if len(parts) >= 2 and parts[0] != "max":
            q, p = int(parts[0]), int(parts[1])
            if q > 0 and p > 0:
                quota_cpus = min(quota_cpus, max(1, q // p))
    except (OSError, ValueError):
        pass

    for cg_dir in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
        try:
            with open(f"{cg_dir}/cpu.cfs_quota_us") as fq, open(f"{cg_dir}/cpu.cfs_period_us") as fp:
                q, p = int(fq.read().strip()), int(fp.read().strip())
            if q > 0 and p > 0:
                quota_cpus = min(quota_cpus, max(1, q // p))
        except (OSError, ValueError):
            pass

    jobs = max(1, min(aff, quota_cpus, cap))
    env_jobs = os.environ.get("MAX_JOBS", "").strip()
    if env_jobs.isdigit() and int(env_jobs) > 0:
        jobs = max(1, min(jobs, int(env_jobs)))
    return jobs


# ---------------------------------------------------------------------------
# Embedded Human-Readable CUDA/C++ Headers, 4 TUs, & PyBind11 Wrappers
# ---------------------------------------------------------------------------

_EMBEDDED_HEADERS: dict[str, str] = {
    'moe_dequant_primitives.cuh': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// Lossless NVFP4 (E2M1 codes x E4M3 block scales) -> BF16x2 register-level dequantizers.
//
// Scale representation:
//   Every E4M3 magnitude |s| satisfies bf16(|s| * 2^75) == (b << 4) | 0x6000 exactly.
//   In the S9 6-bit packed format (96 <= b <= 159), c = b - 96 fits in 6 bits and
//   bf16(|s| * 2^79) == (c << 4) | 0x6400 (compensated by multiplying global scale gs by 16 = 2^4).
//
// Code representation:
//   M0 = 0x81C081C0u selects {sign[15], exp_lo2[8:7], mant[6]} in both BF16 halves of a 32-bit word.
//   - `dequant8_xor8b` / `mf_dequant_xor8b` decode the GF(2)-transformed XOR8B layout (8 integer ops).
//   - `dequant8_pairbits` decodes the direct `_PAIR_BITS` layout (9 integer ops, used in 33..63 gather).
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

namespace moe_dequant {

constexpr uint32_t M0 = 0x81C081C0u;
constexpr uint32_t SCALE_BASE2 = 0x60006000u;

__device__ __forceinline__ uint32_t s9_pair(uint32_t w) {
  uint32_t v;
  asm("lop3.b32 %0,%1,0x03f003f0,0x64006400,0xea;" : "=r"(v) : "r"(w));
  return v;
}

__device__ __forceinline__ uint32_t s9_pairb(uint32_t word, uint32_t base_mask) {
  uint32_t v;
  asm("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(v) : "r"(word), "r"(base_mask));
  return v;
}

__device__ __forceinline__ void dequant8_xor8b(uint32_t w, uint32_t spair, uint32_t* a) {
  const uint32_t l6 = w << 6;
  const uint32_t a0 = w & M0;
  const uint32_t a1 = (w << 4) & M0;
  const uint32_t a2 = (l6 ^ (w >> 2)) & M0;
  const uint32_t a3 = (l6 ^ __funnelshift_r(w, w, 6)) & M0;
  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&spair);
  const __nv_bfloat162 sg = __low2bfloat162(s2), sg8 = __high2bfloat162(s2);
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sg);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sg8);
  __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a2), sg);
  __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a3), sg8);
  a[0] = *reinterpret_cast<uint32_t*>(&r0);
  a[1] = *reinterpret_cast<uint32_t*>(&r1);
  a[2] = *reinterpret_cast<uint32_t*>(&r2);
  a[3] = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void mf_dequant_xor8b(uint32_t w, uint32_t f0, uint32_t f1, uint32_t* a) {
  const uint32_t l6 = w << 6;
  const uint32_t a0 = w & M0;
  const uint32_t a1 = (w << 4) & M0;
  const uint32_t a2 = (l6 ^ (w >> 2)) & M0;
  const uint32_t a3 = (l6 ^ __funnelshift_r(w, w, 6)) & M0;
  const __nv_bfloat162 sg = *reinterpret_cast<const __nv_bfloat162*>(&f0);
  const __nv_bfloat162 sg8 = *reinterpret_cast<const __nv_bfloat162*>(&f1);
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sg);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sg8);
  __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a2), sg);
  __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a3), sg8);
  a[0] = *reinterpret_cast<uint32_t*>(&r0);
  a[1] = *reinterpret_cast<uint32_t*>(&r1);
  a[2] = *reinterpret_cast<uint32_t*>(&r2);
  a[3] = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void dequant8_pairbits(uint32_t w, uint32_t spair, uint32_t* a) {
  const uint32_t a0 = w & M0;
  const uint32_t a1 = __funnelshift_r(w, w, 4) & M0;
  const uint32_t a2 = (w << 6) & M0;
  uint32_t a3;
  const uint32_t hi = w >> 6, lo = (w << 2) & 0x80C080C0u;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(a3) : "r"(hi), "n"(0x01000100u), "r"(lo));
  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&spair);
  const __nv_bfloat162 sg = __low2bfloat162(s2), sg8 = __high2bfloat162(s2);
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sg);
  a[0] = *reinterpret_cast<uint32_t*>(&r0);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sg8);
  a[1] = *reinterpret_cast<uint32_t*>(&r1);
  __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a2), sg);
  a[2] = *reinterpret_cast<uint32_t*>(&r2);
  __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a3), sg8);
  a[3] = *reinterpret_cast<uint32_t*>(&r3);
}

__device__ __forceinline__ void mf_dequant_pairbits(uint32_t w, uint32_t f0, uint32_t f1, uint32_t* a) {
  const uint32_t a0 = w & M0;
  const uint32_t a1 = __funnelshift_r(w, w, 4) & M0;
  const uint32_t a2 = (w << 6) & M0;
  const uint32_t a3 = ((w >> 6) & 0x01000100u) | ((w << 2) & 0x80C080C0u);
  const __nv_bfloat162 sg = *reinterpret_cast<const __nv_bfloat162*>(&f0);
  const __nv_bfloat162 sg8 = *reinterpret_cast<const __nv_bfloat162*>(&f1);
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sg);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sg8);
  __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a2), sg);
  __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a3), sg8);
  a[0] = *reinterpret_cast<uint32_t*>(&r0);
  a[1] = *reinterpret_cast<uint32_t*>(&r1);
  a[2] = *reinterpret_cast<uint32_t*>(&r2);
  a[3] = *reinterpret_cast<uint32_t*>(&r3);
}

}  // namespace moe_dequant
'''[1:],
    'moe_ptx_primitives.cuh': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// Shared Hopper SM90 PTX mbarrier, TMA, ldmatrix, Tensor Core MMA, SFU, and GPU atomic primitives.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

#ifndef MOE_TMA
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define MOE_TMA 1
#else
#define MOE_TMA 0
#endif
#endif

namespace moe_ptx {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_mbar_init() {
#if MOE_TMA
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
#if MOE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
#if MOE_TMA
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      " selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(done)
      : "r"(bar), "r"(parity)
      : "memory");
  return done != 0;
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
#if MOE_TMA
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
#else
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
#endif
  } while (!done);
}

// Warp-uniform mbarrier poll (exits via VOTE.ALL so ptxas preserves downstream convergence proofs).
__device__ __forceinline__ void mbar_wait_warp(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
#if MOE_TMA
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
#else
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
#endif
  } while (!__all_sync(0xffffffffu, done != 0));
}

#if MOE_TMA
// Streaming weight loads always use L2::evict_first so streamed expert weights never evict hot activations.
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

__device__ __forceinline__ void tma_load_1d_hint(
    uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}

__device__ __forceinline__ void tma_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
      :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar)
      : "memory");
}
#endif

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_smem() {
#if MOE_TMA
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void fence_proxy_async_global() {
#if MOE_TMA
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void griddep_wait() {
#if MOE_TMA
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void griddep_launch_dependents() {
#if MOE_TMA
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <int NW = 16>
__device__ __forceinline__ void consumer_bar() {
  asm volatile("bar.sync 1, %0;\n" :: "n"(NW * 32) : "memory");
}

__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(smem_u32(p)));
  return v;
}

__device__ __forceinline__ uint4 lds128_a(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr));
  return v;
}

__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}

__device__ __forceinline__ void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d)
               : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

// Per-lane non-aggregated relaxed increment (avoids compiler warp-aggregation broadcast stall).
__device__ __forceinline__ int atom_grab(int* p, unsigned limit) {
  unsigned old;
  asm volatile("atom.relaxed.gpu.global.inc.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(limit) : "memory");
  return static_cast<int>(old);
}

__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ void red_add_f32(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Maintainer-approved BF16-accurate fast reciprocal & SwiGLU SFU helpers (docs/RULINGS_NOV4.md Ruling C).
__device__ __forceinline__ float ng97_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ __nv_bfloat16 os6_swiglu_bf16(float gt, float up) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(gt * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return __float2bfloat16_rn((gt * r) * up);
}

}  // namespace moe_ptx
'''[1:],
    'torch_cuda_shim.cuh': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// Minimal ATen/CUDA shim for fast .cu compilation (avoids parsing <torch/extension.h> / pybind11 in nvcc).
#pragma once

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/core/TensorBody.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace torch {
using at::Tensor;
}  // namespace torch
'''[1:],
}

_EMBEDDED_TUS: dict[str, str] = {
    'tu01_tiny_m1_8.cu': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// TU 1 (`tu01_tiny_m1_8.cu`): Tiny-batch NVFP4 W4A16 MoE engine for 1 <= M <= 8.
//   - M = 1   : `tiny_one1<true>` single-kernel TMA persistent ring + fused SwiGLU + W2 + finalize.
//   - M = 2..3: `tiny_phase16<0..1>` + `tiny_finalize` (512 threads, 2 CTAs/SM).
//   - M = 4..6: `tiny_phase8_three<0..1>` + `tiny_finalize` (256 threads, 3 CTAs/SM).
//   - M = 7..8: `tiny_phase8_joined_os8<3>` + `tiny_finalize_scheduled_bf16y` (256 threads, 2 CTAs/SM).
// All weight loads use `L2::evict_first` streaming cache hints; activation stores use standard writes.
#include "torch_cuda_shim.cuh"
#include "moe_ptx_primitives.cuh"
#include "moe_dequant_primitives.cuh"

namespace moe {

using namespace moe_ptx;
using moe_dequant::M0;
using moe_dequant::SCALE_BASE2;
using moe_dequant::s9_pair;
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t spair, uint32_t* a) {
  moe_dequant::dequant8_xor8b(w, spair, a);
}

constexpr int H = 4096, I = 4096, NLOCAL = 32, TOPK = 8;
constexpr int ITEM_CODE_BYTES = 16384, ITEM_BYTES = 18432;
constexpr int KCH = 32, RT_A = 32, RT_B = 16, ITEMS_A = 1024, EXPERT_ITEMS = 1536;
constexpr int KCI = 128;
constexpr int NCONS = 16;                 // 16-row slices of an item (one per consumer warp unless MOE_W8)
constexpr int NWARP = MOE_W8 ? 8 : 16;    // consumer warps
constexpr int SPW = NCONS / NWARP;        // slices per consumer warp
#define MOE_HELPER (!MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_WIDE)   // scale helper warp (warp NWARP + 1)
#define MOE_SLOTROWS (MOE_GATHER && !MOE_WIDE)   // per-slot readiness of the gathered rows
constexpr int SC_ITEM_BYTES = 4096;       // MOE_HELPER: an item's bf16 scale pairs [warp][row group][k step] (1024 words)
constexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER) * 32;
constexpr int NTMAX = MOE_WIDE ? 8 : 4;   // n8 token tiles per warp
constexpr int CHUNK = 8 * NTMAX;          // tokens per (expert, chunk) slot
constexpr int BROW = 272;                 // smem stride of a token row (256 B + 16 B pad)
constexpr int RPITCH = BROW / 2;
constexpr int PAIR = MOE_PAIR ? 2 : 1;
constexpr int RB = MOE_WG ? 256 : BROW;   // shared-memory bytes per token row of a stage
// MOE_WG token rows in global memory: slot sl's region holds 32 k-chunk blocks of 16 KB; block kc is
// [16 k8 groups][npad tokens][8] bf16 (npad = the slot's n rounded up to 8), so one item's rows are one copy of
// npad * 256 bytes that wgmma reads with LBO = npad * 16 B (next k8 group) and SBO = 128 B (next 8 tokens).
__host__ __device__ __forceinline__ size_t wg_row_off(int sl, int kc, int g, int t, int npad) {
  return ((size_t)sl * 32 + kc) * 8192 + ((size_t)g * npad + t) * 8;
}    // items per ring stage          // 136: elements per row in the gathered [k chunk][route][RPITCH] blocks
constexpr int ROW_BYTES = 256;            // one token row of one item: 128 bf16
constexpr int MAX_STAGES = 8;
constexpr int DONE_A = NCONS * RT_A;      // warp-tiles per (expert, chunk) in phase A: 512
constexpr int DONE_B = NCONS * RT_B;      // 256
constexpr int PART_FLOATS = CHUNK * 16;   // one warp's partial tile: CHUNK tokens x 16 rows

constexpr float POST_NORM_EPS = 1e-8f;

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ void frag_step(const uint4& c0, const uint4& c1, const uint4& sc, int j, uint32_t* a) {
  const uint32_t sw = word_of(sc, j >> 1);
  const uint32_t sp = s9_pair((j & 1) ? (sw >> 6) : sw);
  dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);
}
__device__ __forceinline__ void pairs_expand(uint32_t scr, uint32_t w, int lane) {
  const uint32_t pe = s9_pair(w), po = s9_pair(w >> 6);
  __syncwarp();
  asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(scr + (lane >> 2) * 32 + (lane & 3) * 8), "r"(pe), "r"(po) : "memory");
  __syncwarp();
}
__device__ __forceinline__ uint32_t pair_at(uint32_t scr, int lane, int j) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(scr + (lane >> 2) * 32 + j * 4) : "memory");
  return v;
}
__device__ __forceinline__ void frag_step_p(const uint4& c0, const uint4& c1, uint32_t sp, int j, uint32_t* a) {
  dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);
}

__device__ __forceinline__ uint32_t tiny_ldg1(const void* ptr) {
  uint32_t r;
#if MOE_TMA
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;\n" : "=r"(r) : "l"(ptr), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
#endif
  return r;
}

struct LaneOff {
  uint32_t code, scale, rawscale, lb1, lb4, lb2;
};
__device__ __forceinline__ LaneOff lane_offsets(int w, int lane) {
  LaneOff o;
  o.code = (uint32_t)(((w * 2) * 32 + lane) * 16);
  o.scale = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);
  o.rawscale = (uint32_t)(ITEM_CODE_BYTES + w * 128 + lane * 4);
  o.lb1 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + (lane >> 3) * 16);
  o.lb4 = (uint32_t)(ITEM_BYTES + ((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);
  o.lb2 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + ((lane >> 3) & 1) * 16);
  return o;
}

// One item (256 rows x 128 K) for warp w's 16 rows x NT n8 token tiles. st: the stage's shared address
// (weight item at +0, token row n at + ITEM_BYTES + n * BROW, 128 bf16 each).

struct Args {
  const uint8_t* bank;           // [32][1536][ITEM_BYTES]
  const float* gs13;             // [32] global scale * 2^(126 - SCALE_K)
  const float* gs2;              // [32]
  const __nv_bfloat16* x;        // [M][H]
  const int* topk_ids;           // [M][8]
  const float* topk_w;           // [M][8]
  const int* local_start_dev;    // optional 0-d int32
  int local_start;
  int M;
  __nv_bfloat16* inter;          // [M*8][I]   expert-major routes
  float* ybuf;                   // [M*8][H]
  const __nv_bfloat16* norm_w;   // [H] post-norm weight (bf16; applied as 1 + w)
  __nv_bfloat16* out;            // [M][H]
  float* part;                   // [PART_TILES][NCONS][PART_FLOATS] fp32 partial tiles by global tile id (zero when idle)
  int* part_cnt;                 // [PART_TILES][NCONS] items accumulated so far per (tile, warp)
  int* doneA;                    // [MAX_SLOTS * 32] warps done per phase-A tile (slot * 32 + row tile); target NCONS
  int* doneB;                    // [MAX_SLOTS] phase-B warp-tiles done per slot; target DONE_B
  float* sumsq;                  // [M*8] sum of y^2 per route (zero when idle)
  int* ticket;                   // [0]: exit ticket, [1]: work counter (ranges handed out)
  const __nv_bfloat16* pre_w;    // optional pre-expert RMSNorm weight [H] (applied as 1 + w)
  __nv_bfloat16* xn;             // [M][H] normalized tokens (pre-norm only); MOE_GATHER: [KCH][rcap][RPITCH] x per route
  int rcap;                      // MOE_GATHER: route capacity of the gathered blocks (inter and xn)
  float pre_eps;
  int stages, grid, stage_bytes, mode;
};
// mode bits: 0-7 diagnostics (1 no MMA work, 2 no weight TMA), 8-15 range-size override, 16 PDL launch,
// 17 routing inputs ready before griddepcontrol.wait, 18 pre-expert RMSNorm.
constexpr int FLAG_PDL = 1 << 16, FLAG_IDS_EARLY = 1 << 17, FLAG_PRENORM = 1 << 18;
constexpr int FLAG_SPECTEST = 1 << 19;   // test only: the routing read before the wait is altered (id ^ 1), so the re-check must rebuild

constexpr int PART_SLOTS = 48;   // partial tiles exist only when ranges are shorter than a tile
constexpr int PART_TILES = PART_SLOTS * 48;       // (<= PART_SLOTS slots); same buffer size in both builds
constexpr int MAX_SLOTS = 320;          // 32 + 1024 * 8 / 32 slots for a 1024-token launch
constexpr int FIN_MAX = 32;              // finalize items per CTA: ceil(1024 tokens * 4 / 132 CTAs) = 32

__device__ __forceinline__ uint8_t local_of(int id, int start) {
  const int l = (id - start) & 255;
  return (uint8_t)(l < NLOCAL ? l : 255);
}

// tiny-M build constants (see the MOE_TINY kernel)
constexpr int TROW = 4112;                // smem pitch of one token's 2048-element row (4096 B + 16 B)
constexpr int TROW_BYTES = 4096;
constexpr int TINY_MAXM = 8;
constexpr int STRIPS_A = 512, STRIPS_B = 256;   // 16-row strips per expert and phase
// ---------------------------------------------------------------- tiny-M: separate phase grids, register weight loads

__device__ __forceinline__ uint4 tiny_ldg4(const void* ptr) {
  uint4 r;
#if MOE_TMA
  uint64_t pol; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;\n"
  : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];\n"
  : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
#endif
  return r;
}

template <int PH>
__global__ void __launch_bounds__(512, 2) tiny_phase16(const __grid_constant__ Args args) {
  // Every block may release the next grid; it waits before dependent reads.
  griddep_launch_dependents();
  __shared__ int t_cnt[NLOCAL], t_off[NLOCAL + 1], t_slot_e[NLOCAL], t_slot_of[NLOCAL];
  __shared__ int t_nsl;
  __shared__ int16_t t_route_tok[TINY_MAXM * TOPK], t_tok_route[TINY_MAXM * TOPK];
  extern __shared__ __align__(128) uint8_t rows[];
  __shared__ float red[NCONS * 128], sq[128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = args.M, R = M * TOPK;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  if (warp == 0) {   // Only the T<4 dispatch calls this kernel: R<32.
    int l = 255;
    if (lane < R) l = local_of(__ldg(args.topk_ids + lane), start);
    // Each expert leader has a distinct shared count destination.
    const uint32_t census0 = __match_any_sync(0xffffffffu, l);
    t_cnt[lane] = 0;
    __syncwarp();
    if (l != 255 && lane == __ffs(census0) - 1) t_cnt[l] = __popc(census0);
    __syncwarp();
    const int c = t_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int off = incl - c;
    const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
    const int sidx = __popc(touched & ((1u << lane) - 1u));
    t_cnt[lane] = c;
    t_off[lane] = off;
    if (lane == 31) t_off[32] = incl;
    t_slot_of[lane] = c > 0 ? sidx : -1;
    if (c > 0) t_slot_e[sidx] = lane;
    if (lane == 0) t_nsl = __popc(touched);
    const uint32_t same = census0;
    const int rank = __popc(same & ((1u << lane) - 1u));
    const int base = __shfl_sync(0xffffffffu, off, l & 31);
    if (lane < R) {
      if (l != 255) {
        t_route_tok[base + rank] = (int16_t)(lane / TOPK);
        t_tok_route[lane] = (int16_t)(base + rank);
      } else {
        t_tok_route[lane] = -1;
      }
    }

  }

  __syncthreads();
  if (PH == 0 && blockIdx.x == 0 && tid < R) {
    args.doneA[tid] = t_tok_route[tid];
    args.sumsq[tid] = 0.f;
  }
  const int total = t_nsl * (PH ? STRIPS_B : STRIPS_A);
  // Every CTA gets a balanced adjacent interval. Consecutive strips share
  // an expert's activation rows; independent phases do not need co-residency.
  const int begin = (total * blockIdx.x) / gridDim.x;
  const int end = (total * (blockIdx.x + 1)) / gridDim.x;
  const LaneOff o = lane_offsets(warp, lane);
  int last_e = -1;
  float expert_sqsum = 0.f;
  uint4 c00, c01, sc0, c10, c11, sc1;
  if (begin < end) {
    const int sl = begin / (PH ? STRIPS_B : STRIPS_A);
    const int st = begin % (PH ? STRIPS_B : STRIPS_A);
    const int e = t_slot_e[sl];
    const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
    // Issue both halves before their first use: 6 independent 16-byte loads per lane.
    c00 = tiny_ldg4(p + o.code);
    c01 = tiny_ldg4(p + o.code + 512);
    sc0 = tiny_ldg4(p + o.scale);
    c10 = tiny_ldg4(p + ITEM_BYTES + o.code);
    c11 = tiny_ldg4(p + ITEM_BYTES + o.code + 512);
    sc1 = tiny_ldg4(p + ITEM_BYTES + o.scale);
  }
  // Packed weights are immutable. Only activations/norm scratch depend on W13.
  if (PH == 1) griddep_wait();
#pragma unroll 1
  for (int r = begin; r < end; ++r) {
    const int sl = r / (PH ? STRIPS_B : STRIPS_A), st = r % (PH ? STRIPS_B : STRIPS_A);
    const int e = t_slot_e[sl], n = t_cnt[e], route0 = t_off[e];
    if (e != last_e) {
      for (int q = tid; q < n * 512; q += 512) {
        const int t = q / 512, k = q % 512;
        const __nv_bfloat16* src = PH ? args.inter + (size_t)(route0 + t) * I
        : args.x + (size_t)t_route_tok[route0 + t] * H;
        cp_async16(smem_u32(rows + t * 8208 + k * 16), src + k * 8);
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
      last_e = e;
    }
    const uint32_t baddr = smem_u32(rows + min(lane & 7, n - 1) * 8208 + (lane >> 3) * 16 + warp * 256);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t bq[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        uint32_t a[4];
        if (!(k & 1)) ldmatrix_x4(baddr + h * 4096 + k * 32, bq[0], bq[1], bq[2], bq[3]);
        frag_step(h ? c10 : c00, h ? c11 : c01, h ? sc1 : sc0, k, a);
        mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]);
      }

      // This K chunk is dead; issue its next-strip replacement now, while
      // later chunks still have independent decode/MMA work to execute.
      if (r + 1 < end) {
        const int next = r + 1;
        const int ns = next / (PH ? STRIPS_B : STRIPS_A);
        const int nt = next % (PH ? STRIPS_B : STRIPS_A);
        const uint8_t* np = args.bank + ((size_t)t_slot_e[ns] * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + nt * 2) * ITEM_BYTES;

        if (h == 0) {
          c00 = tiny_ldg4(np + o.code);
          c01 = tiny_ldg4(np + o.code + 512);
          sc0 = tiny_ldg4(np + o.scale);
        } else {
          c10 = tiny_ldg4(np + ITEM_BYTES + o.code);
          c11 = tiny_ldg4(np + ITEM_BYTES + o.code + 512);
          sc1 = tiny_ldg4(np + ITEM_BYTES + o.scale);
        }
      }
    }
    float* rw = red + warp * 128 + lane * 4;
    rw[0] = acc[0]; rw[1] = acc[1]; rw[2] = acc[2]; rw[3] = acc[3];
    __syncthreads();
    if (PH == 0) {
      if (tid < 64) {
        const int ls = tid >> 1, parity = tid & 1, g = ls >> 2, tok = 2 * (ls & 3) + parity;
        float gt = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < NCONS; ++w) { gt += red[w * 128 + ls * 4 + parity]; up += red[w * 128 + ls * 4 + parity + 2]; }
        if (tok < n) {
          args.inter[(size_t)(route0 + tok) * I + st * 8 + g] = os6_swiglu_bf16(gt * args.gs13[e], up * args.gs13[e]);
        }
      }
    } else {
      if (tid < 128) {
        const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
        const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NCONS; ++w) v += red[w * 128 + tid];
        if (tok < n) {
          const int col = st * 16 + row;
          const float y = (v * args.gs2[e]) * (1.f + __bfloat162float(args.norm_w[col]));
          reinterpret_cast<__nv_bfloat16*>(args.ybuf)[(size_t)(route0 + tok) * H + col] = __float2bfloat16_rn(y);
          expert_sqsum += y * y;
        }
      }
      // Accumulate per output lane across the adjacent strip interval.
      // Reduce only at its end, avoiding a shared-memory round trip/barrier
      // per strip; the following phase launch orders the global norm reads.
      if (r + 1 == end || st + 1 == STRIPS_B) {
        if (tid < 128) {
          const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
          const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
          if (tok < n) sq[row * 8 + tok] = expert_sqsum;
          expert_sqsum = 0.f;
        }
        __syncthreads();
        if (tid < n) {
          float s = 0.f;
#pragma unroll
          for (int row = 0; row < 16; ++row) s += sq[row * 8 + tid];
          atomicAdd(args.sumsq + route0 + tid, s);
        }
      }
    }
    __syncthreads();
  }
}

template <int PH>
__global__ void __launch_bounds__(256, 3) tiny_phase8_three(const __grid_constant__ Args args) {
  // Every block may release the next grid; it waits before dependent reads.
  griddep_launch_dependents();
  __shared__ int t_cnt[NLOCAL], t_off[NLOCAL + 1], t_slot_e[NLOCAL], t_slot_of[NLOCAL];
  __shared__ int t_nsl;
  __shared__ int16_t t_route_tok[TINY_MAXM * TOPK], t_tok_route[TINY_MAXM * TOPK];
  extern __shared__ __align__(128) uint8_t rows[];
  __shared__ float red[8 * 128], sq[128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = args.M, R = M * TOPK;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  if (warp == 0) {
    // Raw routing is an input of this call, independent of W13 output.
    int l = 255, l1 = 255;
    if (lane < R) l = local_of(__ldg(args.topk_ids + lane), start);
    if (lane + 32 < R) l1 = local_of(__ldg(args.topk_ids + lane + 32), start);
    // Each half's leader writes the count of its expert. Distinct leaders
    // have distinct destinations; warp barriers order the two halves.
    const uint32_t census0 = __match_any_sync(0xffffffffu, l);
    const uint32_t census1 = __match_any_sync(0xffffffffu, l1);
    t_cnt[lane] = 0;
    __syncwarp();
    if (l != 255 && lane == __ffs(census0) - 1) t_cnt[l] = __popc(census0);
    __syncwarp();
    const int c0 = t_cnt[lane];
    __syncwarp();
    if (l1 != 255 && lane == __ffs(census1) - 1) t_cnt[l1] += __popc(census1);
    __syncwarp();
    const int c = t_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int off = incl - c;
    const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
    const int sidx = __popc(touched & ((1u << lane) - 1u));
    t_cnt[lane] = c;
    t_off[lane] = off;
    if (lane == 31) t_off[32] = incl;
    t_slot_of[lane] = c > 0 ? sidx : -1;
    if (c > 0) t_slot_e[sidx] = lane;
    if (lane == 0) t_nsl = __popc(touched);
    const uint32_t same = census0;
    const int rank = __popc(same & ((1u << lane) - 1u));
    const int base = __shfl_sync(0xffffffffu, off, l & 31);
    if (lane < R) {
      if (l != 255) {
        t_route_tok[base + rank] = (int16_t)(lane / TOPK);
        t_tok_route[lane] = (int16_t)(base + rank);
      } else {
        t_tok_route[lane] = -1;
      }
    }
    // second half: after the first half's routes of the same expert
    const uint32_t same1 = census1;
    const int rank1 = __popc(same1 & ((1u << lane) - 1u));
    const int base1 = __shfl_sync(0xffffffffu, off, l1 & 31) + __shfl_sync(0xffffffffu, c0, l1 & 31);
    if (lane + 32 < R) {
      if (l1 != 255) {
        t_route_tok[base1 + rank1] = (int16_t)((lane + 32) / TOPK);
        t_tok_route[lane + 32] = (int16_t)(base1 + rank1);
      } else {
        t_tok_route[lane + 32] = -1;
      }
    }
  }

  __syncthreads();
  if (PH == 0 && blockIdx.x == 0) {
    if (tid < NLOCAL) {
      args.doneA[64 + tid] = t_cnt[tid];
      args.doneA[96 + tid] = t_off[tid];
      args.doneA[128 + tid] = tid < t_nsl ? t_slot_e[tid] : 0;
    }
    if (tid == 0) args.doneA[160] = t_nsl;
  }
  if (PH == 0 && blockIdx.x == 0 && tid < R) {
    args.doneA[tid] = t_tok_route[tid];
    args.sumsq[tid] = 0.f;
  }
  const int total = t_nsl * (PH ? STRIPS_B : STRIPS_A);
  // Every CTA gets a balanced adjacent interval. Consecutive strips share
  // an expert's activation rows; independent phases do not need co-residency.
  const int begin = (total * blockIdx.x) / gridDim.x;
  const int end = (total * (blockIdx.x + 1)) / gridDim.x;
  const LaneOff o = lane_offsets(warp, lane);
  int last_e = -1;
  float expert_sqsum = 0.f;
  uint4 code0[4], code1[4], scales[4];
  if (begin < end) {
    const int sl = begin / (PH ? STRIPS_B : STRIPS_A);
    const int st = begin % (PH ? STRIPS_B : STRIPS_A);
    const int e = t_slot_e[sl];
    const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
    // Four K=128 chunks per warp, all packed operands issued before first use.
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint8_t* ph = p + (h / 2) * ITEM_BYTES;
      code0[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192);
      code1[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192 + 512);
      scales[h] = tiny_ldg4(ph + o.scale + (h % 2) * 1024);
    }
  }
  // Packed weights are immutable. Only activations/norm scratch depend on W13.
  if (PH == 1) griddep_wait();
#pragma unroll 1
  for (int r = begin; r < end; ++r) {
    const int sl = r / (PH ? STRIPS_B : STRIPS_A), st = r % (PH ? STRIPS_B : STRIPS_A);
    const int e = t_slot_e[sl], n = t_cnt[e], route0 = t_off[e];
    if (e != last_e) {
      for (int q = tid; q < n * 512; q += 256) {
        const int t = q / 512, k = q % 512;
        const __nv_bfloat16* src = PH ? args.inter + (size_t)(route0 + t) * I
        : args.x + (size_t)t_route_tok[route0 + t] * H;
        cp_async16(smem_u32(rows + t * 8208 + k * 16), src + k * 8);
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
      last_e = e;
    }
    const uint32_t baddr = smem_u32(rows + min(lane & 7, n - 1) * 8208 + (lane >> 3) * 16 + warp * 256);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t bq[4];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        uint32_t a[4];
        if (!(k & 1)) ldmatrix_x4(baddr + h * 2048 + k * 32, bq[0], bq[1], bq[2], bq[3]);
        frag_step(code0[h], code1[h], scales[h], k, a);
        mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]);
      }
    }
    float* rw = red + warp * 128 + lane * 4;
    rw[0] = acc[0]; rw[1] = acc[1]; rw[2] = acc[2]; rw[3] = acc[3];
    // The packed operands of this strip are dead. Refill the same registers
    // before the shared reduction and output work, keeping one strip in flight.
    if (r + 1 < end) {
      const int next = r + 1;
      const int sl = next / (PH ? STRIPS_B : STRIPS_A);
      const int st = next % (PH ? STRIPS_B : STRIPS_A);
      const int e = t_slot_e[sl];
      const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
      // Four K=128 chunks per warp, all packed operands issued before first use.
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const uint8_t* ph = p + (h / 2) * ITEM_BYTES;
        code0[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192);
        code1[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192 + 512);
        scales[h] = tiny_ldg4(ph + o.scale + (h % 2) * 1024);
      }
    }
    __syncthreads();
    if (PH == 0) {
      if (tid < 64) {
        const int ls = tid >> 1, parity = tid & 1, g = ls >> 2, tok = 2 * (ls & 3) + parity;
        float gt = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { gt += red[w * 128 + ls * 4 + parity]; up += red[w * 128 + ls * 4 + parity + 2]; }
        if (tok < n) {
          args.inter[(size_t)(route0 + tok) * I + st * 8 + g] = os6_swiglu_bf16(gt * args.gs13[e], up * args.gs13[e]);
        }
      }
    } else {
      if (tid < 128) {
        const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
        const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w * 128 + tid];
        if (tok < n) {
          const int col = st * 16 + row;
          const float y = (v * args.gs2[e]) * (1.f + __bfloat162float(args.norm_w[col]));
          reinterpret_cast<__nv_bfloat16*>(args.ybuf)[(size_t)(route0 + tok) * H + col] = __float2bfloat16_rn(y);
          expert_sqsum += y * y;
        }
      }
      // Accumulate per output lane across the adjacent strip interval.
      // Reduce only at its end, avoiding a shared-memory round trip/barrier
      // per strip; the following phase launch orders the global norm reads.
      if (r + 1 == end || st + 1 == STRIPS_B) {
        if (tid < 128) {
          const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
          const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
          if (tok < n) sq[row * 8 + tok] = expert_sqsum;
          expert_sqsum = 0.f;
        }
        __syncthreads();
        if (tid < n) {
          float s = 0.f;
#pragma unroll
          for (int row = 0; row < 16; ++row) s += sq[row * 8 + tid];
          atomicAdd(args.sumsq + route0 + tid, s);
        }
      }
    }
    __syncthreads();
  }
}

struct TinyPhase8Table {
  int cnt[NLOCAL], off[NLOCAL + 1], slot_e[NLOCAL], slot_of[NLOCAL], nsl;
  int16_t route_tok[TINY_MAXM * TOPK], tok_route[TINY_MAXM * TOPK];
};

__global__ void tiny_finalize(const __grid_constant__ Args args) {
  __shared__ int route[TOPK];
  __shared__ float coef[TOPK];
  const int tid = threadIdx.x, tok = blockIdx.x / 4, q = blockIdx.x % 4;
  const float gate = tid < TOPK ? args.topk_w[tok * TOPK + tid] : 0.f;
  griddep_wait();
  if (tid < TOPK) {
    const int r = args.doneA[tok * TOPK + tid];
    route[tid] = r;
    coef[tid] = r >= 0 ? gate * rsqrtf(args.sumsq[r] * (1.f / H) + POST_NORM_EPS) : 0.f;
  }
  __syncthreads();
  const int col = q * 1024 + tid * 2;
  float o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    if (route[k] >= 0) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(args.ybuf + (size_t)route[k] * H + col));
      o0 += coef[k] * v.x; o1 += coef[k] * v.y;
    }
  }
  *reinterpret_cast<__nv_bfloat162*>(args.out + (size_t)tok * H + col) = __floats2bfloat162_rn(o0, o1);
}

constexpr int ONE_THREADS = 608;
constexpr int ONE_NB = 4;
constexpr int ONE_EXTRA = 24576;
__device__ __forceinline__ void one_unit(int u, int nsl, int& ph, int& sl, int& st) {
  const int ta = nsl * STRIPS_A;
  if (u < ta) { ph = 0; sl = u / STRIPS_A; st = u - sl * STRIPS_A; }
  else { ph = 1; const int v = u - ta; sl = v / STRIPS_B; st = v - sl * STRIPS_B; }
}

template <bool BF16_Y, bool USE_CLUSTER>
__device__ __forceinline__ void tiny_one1_body(const Args& args) {
  const int ep = __ldcg(args.ticket) & 1;
  int* const dA = args.doneA + ep * 64;
  int* const dB = args.doneB + ep * 64;
  __shared__ int t_slot_e[TOPK], t_nsl;
  __shared__ float t_slot_w[TOPK];
  __shared__ uint32_t t_valid;
  __shared__ __align__(8) uint64_t full[MAX_STAGES], empty[MAX_STAGES], rfull[ONE_NB], rempty[ONE_NB], irfull[4], irempty[2];
  __shared__ __align__(8) uint64_t sq_bar[TOPK];
  __shared__ float cluster_sq[TOPK * 8];
  __shared__ float red[ONE_NB][NCONS * 16];
  extern __shared__ __align__(128) uint8_t buffer[];
  const int ns = args.stages;
  uint8_t* xrow = buffer + ns * ITEM_BYTES;
  uint8_t* irow = xrow + 8192;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  if (warp == 0) {
    const int id_raw = lane < TOPK ? __ldg(args.topk_ids + lane) : 0;
    const float w_raw = lane < TOPK ? __ldg(args.topk_w + lane) : 0.f;
    const int e = lane < TOPK ? local_of(id_raw, start) : 255;
    const uint32_t valid = __ballot_sync(0xffffffffu, e != 255);
    const int slot = __popc(valid & ((1u << lane) - 1u));
    if (e != 255) {
      t_slot_e[slot] = e;
      t_slot_w[slot] = w_raw;
    }
    if (lane == 0) { t_nsl = __popc(valid); t_valid = valid; }
  }
  if (tid == 32) {
    for (int i = 0; i < ns; ++i) {
      mbar_init(smem_u32(full + i), MOE_TMA ? 1 : 32);
      mbar_init(smem_u32(empty + i), NCONS * 32);
    }
    for (int i = 0; i < ONE_NB; ++i) {
      mbar_init(smem_u32(rfull + i), NCONS * 32);
      mbar_init(smem_u32(rempty + i), 1);
    }
    for (int i = 0; i < 4; ++i) mbar_init(smem_u32(irfull + i), MOE_TMA ? 1 : 32);
    for (int i = 0; i < 2; ++i) mbar_init(smem_u32(irempty + i), NCONS * 32);
    if constexpr (USE_CLUSTER) {
      for (int i = 0; i < TOPK; ++i) mbar_init(smem_u32(sq_bar + i), 1);
    }
    fence_mbar_init();
  }
  __syncthreads();
#if MOE_TMA
  if constexpr (USE_CLUSTER) {
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
  }
#endif
  const int nsl = t_nsl, total = nsl * (STRIPS_A + STRIPS_B), G = gridDim.x;
  if (warp == NCONS) {
#if MOE_TMA
    if (lane == 0) {
      const uint64_t pol = policy_evict_first();
      int s = 0, r = 0;
      for (int u = blockIdx.x; u < total; u += G) {
        int ph, sl, st;
        one_unit(u, nsl, ph, sl, st);
        const uint8_t* src = args.bank + ((size_t)t_slot_e[sl] * EXPERT_ITEMS + (ph ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (r > 0) mbar_wait(smem_u32(empty + s), (r - 1) & 1);
          mbar_arrive_expect_tx(smem_u32(full + s), ITEM_BYTES);
          tma_load_1d_hint(smem_u32(buffer + s * ITEM_BYTES), src + h * ITEM_BYTES, ITEM_BYTES, smem_u32(full + s), pol);
          if (++s == ns) { s = 0; ++r; }
        }
      }
    }
#else
    int s = 0, r = 0;
    for (int u = blockIdx.x; u < total; u += G) {
      int ph, sl, st;
      one_unit(u, nsl, ph, sl, st);
      const uint8_t* src = args.bank + ((size_t)t_slot_e[sl] * EXPERT_ITEMS + (ph ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
      for (int h = 0; h < 2; ++h) {
        if (r > 0) mbar_wait(smem_u32(empty + s), (r - 1) & 1);
        for (int c = lane; c < ITEM_BYTES / 16; c += 32)
        cp_async16(smem_u32(buffer + s * ITEM_BYTES + c * 16), src + h * ITEM_BYTES + c * 16);
        cp_async_mbar_arrive_noinc(smem_u32(full + s));
        if (++s == ns) { s = 0; ++r; }
      }
    }
#endif
    return;
  }
  if (warp == NCONS + 2) {
#if MOE_TMA
    if (lane == 0) {
      for (int sl = 0; sl < nsl; ++sl) {
        const int b = sl & 1;
        if (sl >= 2) mbar_wait(smem_u32(irempty + b), ((sl >> 1) - 1) & 1);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          while (ld_acquire(dA + sl * 2 + hh) < STRIPS_A / 2) { }
          fence_proxy_async_global();
          mbar_arrive_expect_tx(smem_u32(irfull + b * 2 + hh), 4096);
          tma_load_1d(smem_u32(irow + b * 8192 + hh * 4096), args.inter + (size_t)sl * I + hh * 2048, 4096,
          smem_u32(irfull + b * 2 + hh));
        }
      }
    }
#else
    for (int sl = 0; sl < nsl; ++sl) {
      const int b = sl & 1;
      if (sl >= 2) mbar_wait(smem_u32(irempty + b), ((sl >> 1) - 1) & 1);
      for (int hh = 0; hh < 2; ++hh) {
        if (lane == 0) while (ld_acquire(dA + sl * 2 + hh) < STRIPS_A / 2) { }
        __syncwarp();
        for (int c = lane; c < 256; c += 32)
        cp_async16(smem_u32(irow + b * 8192 + hh * 4096 + c * 16), args.inter + (size_t)sl * I + hh * 2048 + c * 8);
        cp_async_mbar_arrive_noinc(smem_u32(irfull + b * 2 + hh));
      }
    }
#endif
    return;
  }
  if (warp == NCONS + 1) {
    const int my_col = blockIdx.x * 16 + (lane >> 4) * 2048 + (lane & 15);
    const float my_nw = 1.f + __bfloat162float(__ldg(args.norm_w + my_col));
    const float g13 = lane < nsl ? args.gs13[t_slot_e[lane]] : 0.f;
    const float g2 = lane < nsl ? args.gs2[t_slot_e[lane]] : 0.f;
    float my_y[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) my_y[k] = 0.f;
    float v_lo = 0.f;
    int it = 0;
    for (int sl = 0; sl < nsl; ++sl) {
      const float gs = __shfl_sync(0xffffffffu, g13, sl);
#pragma unroll
      for (int sub = 0; sub < 4; ++sub, ++it) {
        const int b = it & (ONE_NB - 1);
        const uint32_t rpar = (uint32_t)(it / ONE_NB) & 1u;
        const int st = sub * 128 + blockIdx.x;
        mbar_wait(smem_u32(rfull + b), rpar);
        const float* rb = red[b];
        float v = 0.f, v2 = 0.f;
        if (lane < 8) {
#pragma unroll
          for (int w = 0; w < NCONS; ++w) { v += rb[w * 16 + lane * 2]; v2 += rb[w * 16 + lane * 2 + 1]; }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(rempty + b));
        const __nv_bfloat16 sw = (lane < 8) ? os6_swiglu_bf16(v * gs, v2 * gs) : __float2bfloat16_rn(0.f);
        const uint32_t u16 = (uint32_t)__bfloat16_as_ushort(sw);
        const uint32_t u16_hi = __shfl_down_sync(0xffffffffu, u16, 1);
        const uint32_t p2 = (u16_hi << 16) | (u16 & 0xffffu);
        const uint32_t w0 = __shfl_sync(0xffffffffu, p2, 0);
        const uint32_t w1 = __shfl_sync(0xffffffffu, p2, 2);
        const uint32_t w2 = __shfl_sync(0xffffffffu, p2, 4);
        const uint32_t w3 = __shfl_sync(0xffffffffu, p2, 6);
        if (lane == 0) {
          if (sub == 0 && blockIdx.x == 0) args.sumsq[sl] = 0.f;
          uint4* dst = reinterpret_cast<uint4*>(args.inter + (size_t)sl * I + st * 8);
          asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                       :: "l"(dst), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
          if (sub & 1) {
            red_release_add(dA + sl * 2 + (sub >> 1), 2);
          }
        }
      }
    }
    const int c_rank = blockIdx.x & 7;
    for (int sl = 0; sl < nsl; ++sl) {
      const float gs = __shfl_sync(0xffffffffu, g2, sl);
      {
        const int b = it & (ONE_NB - 1);
        const uint32_t rpar = (uint32_t)(it / ONE_NB) & 1u;
        mbar_wait(smem_u32(rfull + b), rpar);
        const float* rb = red[b];
        float v = 0.f;
        if (lane < 16) {
          const int ri = (lane & 7) * 2 + (lane >> 3);
#pragma unroll
          for (int w = 0; w < NCONS; ++w) v += rb[w * 16 + ri];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(rempty + b));
        v_lo = v;
        ++it;
      }
      {
        const int b = it & (ONE_NB - 1);
        const uint32_t rpar = (uint32_t)(it / ONE_NB) & 1u;
        mbar_wait(smem_u32(rfull + b), rpar);
        const float* rb = red[b];
        float v = 0.f;
        if (lane < 16) {
          const int ri = (lane & 7) * 2 + (lane >> 3);
#pragma unroll
          for (int w = 0; w < NCONS; ++w) v += rb[w * 16 + ri];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(rempty + b));
        const float v_hi = __shfl_up_sync(0xffffffffu, v, 16);
        const float v_both = (lane < 16) ? v_lo : v_hi;
        const float y = (v_both * gs) * my_nw;
        const float y_stored = BF16_Y ? __bfloat162float(__float2bfloat16_rn(y)) : y;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          if (sl == k) my_y[k] = y_stored;
        }
        float q = y * y;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) q += __shfl_xor_sync(0xffffffffu, q, m);
#if MOE_TMA
        if constexpr (USE_CLUSTER) {
          if (c_rank == 0) {
            if (lane == 0) {
              cluster_sq[sl * 8 + 0] = q;
              mbar_arrive_expect_tx(smem_u32(sq_bar + sl), 7 * sizeof(float));
              uint32_t sq_bar_addr = smem_u32(sq_bar + sl);
              asm volatile(
                  "{\n .reg .pred p;\n SQW_%=:\n"
                  " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
                  " @!p bra SQW_%=;\n}\n"
                  :: "r"(sq_bar_addr) : "memory");
            }
            __syncwarp();
            float cq = (lane < 8) ? cluster_sq[sl * 8 + lane] : 0.f;
#pragma unroll
            for (int m = 4; m > 0; m >>= 1) cq += __shfl_xor_sync(0xffffffffu, cq, m);
            if (lane == 0) {
              float old_sq;
              asm volatile("atom.relaxed.gpu.global.add.f32 %0, [%1], %2;\n"
                           : "=f"(old_sq) : "l"(args.sumsq + sl), "f"(cq) : "memory");
              const int one = 1 + (__float_as_int(old_sq) & 0);
              red_release_add(dB + sl, one);
            }
          } else {
            if (lane == 0) {
              uint32_t ra, rb;
              asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(ra) : "r"(smem_u32(&cluster_sq[sl * 8 + c_rank])));
              asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(rb) : "r"(smem_u32(sq_bar + sl)));
              asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];\n"
                           :: "r"(ra), "f"(q), "r"(rb) : "memory");
            }
          }
        } else
#endif
        {
          if (lane == 0) {
            float old_sq;
            asm volatile("atom.relaxed.gpu.global.add.f32 %0, [%1], %2;\n"
                         : "=f"(old_sq) : "l"(args.sumsq + sl), "f"(q) : "memory");
            const int one = 1 + (__float_as_int(old_sq) & 0);
            red_release_add(dB + sl, one);
          }
        }
        ++it;
      }
    }
    const int target_dB = USE_CLUSTER ? (G >> 3) : G;
    if (lane < nsl) {
      while (ld_acquire(dB + lane) < target_dB) __nanosleep(16);
    }
    __syncwarp();
    const float s0 = (lane < nsl) ? __ldcg(args.sumsq + lane) : 0.f;
    const float c0 = (lane < nsl) ? t_slot_w[lane] * rsqrtf(s0 * (1.f / H) + POST_NORM_EPS) : 0.f;
    float a0 = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (k < nsl) a0 += __shfl_sync(0xffffffffu, c0, k) * my_y[k];
    }
    args.out[my_col] = __float2bfloat16(a0);
    __syncwarp();
    if (nsl > 0 && blockIdx.x == 0) {
      for (int i = lane; i < 64; i += 32) { args.doneA[(ep ^ 1) * 64 + i] = 0; args.doneB[(ep ^ 1) * 64 + i] = 0; }
      __syncwarp();
      if (lane == 0) *args.ticket = ep ^ 1;
    }
    return;
  }
  if (total > 0) {
    cp_async16(smem_u32(xrow + tid * 16), args.x + tid * 8);
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  }
  consumer_bar();
  const LaneOff o = lane_offsets(warp, lane);
  uint32_t c_full = smem_u32(full), c_empty = smem_u32(empty), c_irfull = smem_u32(irfull), c_irempty = smem_u32(irempty);
  uint32_t c_rfull = smem_u32(rfull), c_rempty = smem_u32(rempty), c_buf = smem_u32(buffer);
  asm volatile("" : "+r"(c_full), "+r"(c_empty), "+r"(c_irfull), "+r"(c_irempty), "+r"(c_rfull), "+r"(c_rempty), "+r"(c_buf));
  const uint32_t xb = smem_u32(xrow + (lane >> 3) * 16 + warp * 256);
  const uint32_t ib = smem_u32(irow + (lane >> 3) * 16 + warp * 256);
  int s = 0, it = 0;
  uint32_t par = 0;
  int ns_sf = ns; asm volatile("" : "+r"(ns_sf));
  const uint32_t c_red = smem_u32(&red[0][warp * 16 + (lane >> 2) * 2]);
  uint32_t o_code = o.code, o_raw = o.rawscale, xb_p = xb, ib_p = ib;
  asm volatile("" : "+r"(o_code), "+r"(o_raw), "+r"(xb_p), "+r"(ib_p));
#define o_code_sf o_code
#define o_raw_sf o_raw
#define xb_sf xb_p
#define ib_sf ib_p
#define ONE_SF_WAIT(BAR, PAR) mbar_wait((BAR), (PAR))
#define ONE_SF_ITEM(SLOT, PAR, BB) { \
  ONE_SF_WAIT((c_full + 8u * (uint32_t)(SLOT)), (PAR)); \
  const uint32_t packed = (c_buf + (uint32_t)((SLOT) * ITEM_BYTES)); \
  const uint4 c0 = lds128_a(packed + o_code_sf); \
  const uint4 c1 = lds128_a(packed + o_code_sf + 512); \
  uint32_t sw_q; \
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(sw_q) : "r"(packed + o_raw_sf)); \
  const uint32_t sp_lo = s9_pair(sw_q), sp_hi = s9_pair(sw_q >> 6); \
  uint32_t bq[4]; \
  _Pragma("unroll") \
  for (int k = 0; k < 8; ++k) { \
  uint32_t a[4]; \
  if (!(k & 1)) ldmatrix_x4((BB) + k * 32, bq[0], bq[1], bq[2], bq[3]); \
  const uint32_t sp = __shfl_sync(0xffffffffu, (k & 1) ? sp_hi : sp_lo, k >> 1, 4); \
  dequant8(word_of(k < 4 ? c0 : c1, k & 3), sp, a); \
  mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]); \
  } \
  mbar_arrive((c_empty + 8u * (uint32_t)(SLOT))); \
  }
#define ONE_SF_END() { \
  const int b = it & (ONE_NB - 1); \
  if (it >= ONE_NB) ONE_SF_WAIT((c_rempty + 8u * (uint32_t)b), ((it / ONE_NB) - 1) & 1); \
  if ((lane & 3) == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(c_red + (uint32_t)b * (uint32_t)sizeof(red[0])), "f"(acc[0]), "f"(acc[2]) : "memory"); \
  mbar_arrive((c_rfull + 8u * (uint32_t)b)); \
  s += 2; if (s == ns_sf) { s = 0; par ^= 1u; } \
  }
#define ONE_SF_END4(B) { \
  const int b = (B); \
  if (rw4) ONE_SF_WAIT((c_rempty + 8u * (uint32_t)b), rpar4); \
  if ((lane & 3) == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(c_red + (uint32_t)b * (uint32_t)sizeof(red[0])), "f"(acc[0]), "f"(acc[2]) : "memory"); \
  mbar_arrive((c_rfull + 8u * (uint32_t)b)); \
  }
  const int ta_sf = min(nsl * STRIPS_A, total);
  int u = blockIdx.x;
  for (; u < ta_sf && ns_sf == 4 && (s != 0 || (it & 3) != 0); u += G, ++it) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    ONE_SF_ITEM(s, par, xb_sf)
    ONE_SF_ITEM(s + 1, par, xb_sf + 4096u)
    ONE_SF_END()
  }
  if (ns_sf == 4) {
    const uint32_t npar = par ^ 1u;
    for (; u + 3 * G < ta_sf; u += 4 * G, it += 4) {
      const bool rw4 = it >= ONE_NB;
      const uint32_t rpar4 = (uint32_t)(((it >> 2) - 1) & 1);
      { float acc[4] = {0.f, 0.f, 0.f, 0.f}; ONE_SF_ITEM(0, par, xb_sf) ONE_SF_ITEM(1, par, xb_sf + 4096u) ONE_SF_END4(0) }
      { float acc[4] = {0.f, 0.f, 0.f, 0.f}; ONE_SF_ITEM(2, par, xb_sf) ONE_SF_ITEM(3, par, xb_sf + 4096u) ONE_SF_END4(1) }
      { float acc[4] = {0.f, 0.f, 0.f, 0.f}; ONE_SF_ITEM(0, npar, xb_sf) ONE_SF_ITEM(1, npar, xb_sf + 4096u) ONE_SF_END4(2) }
      { float acc[4] = {0.f, 0.f, 0.f, 0.f}; ONE_SF_ITEM(2, npar, xb_sf) ONE_SF_ITEM(3, npar, xb_sf + 4096u) ONE_SF_END4(3) }
    }
  }
  for (; u < ta_sf; u += G, ++it) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    ONE_SF_ITEM(s, par, xb_sf)
    ONE_SF_ITEM(s + 1, par, xb_sf + 4096u)
    ONE_SF_END()
  }
  for (int sl = 0; sl < nsl; ++sl) {
    const uint32_t bb = ib_sf + (uint32_t)(sl & 1) * 8192u;
    const uint32_t ir_par = (uint32_t)((sl >> 1) & 1);
    {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      ONE_SF_WAIT((c_irfull + 8u * (uint32_t)((sl & 1) * 2)), ir_par);
      ONE_SF_ITEM(s, par, bb)
      ONE_SF_WAIT((c_irfull + 8u * (uint32_t)((sl & 1) * 2 + 1)), ir_par);
      ONE_SF_ITEM(s + 1, par, bb + 4096u)
      ONE_SF_END()
      ++it;
    }
    {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      ONE_SF_ITEM(s, par, bb)
      ONE_SF_ITEM(s + 1, par, bb + 4096u)
      mbar_arrive((c_irempty + 8u * (uint32_t)(sl & 1)));
      ONE_SF_END()
      ++it;
    }
  }
#undef ONE_SF_WAIT
#undef ONE_SF_ITEM
#undef ONE_SF_END
#undef ONE_SF_END4
#undef o_code_sf
#undef o_raw_sf
#undef xb_sf
#undef ib_sf
}

template <bool BF16_Y>
__global__ void __launch_bounds__(ONE_THREADS, 1) tiny_one1(const __grid_constant__ Args args) {
  tiny_one1_body<BF16_Y, false>(args);
}

template <bool BF16_Y>
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(ONE_THREADS, 1) tiny_one1_cluster(const __grid_constant__ Args args) {
  tiny_one1_body<BF16_Y, true>(args);
}

template <int PH, int MODE>
__device__ __forceinline__ void tiny_phase8_body_os8(const Args& args, TinyPhase8Table* joined_tables, float* redbuf) {
  if (PH == 0) griddep_launch_dependents();
  TinyPhase8Table& table = *joined_tables;
  int* t_cnt = table.cnt;
  int* t_off = table.off;
  int* t_slot_e = table.slot_e;
  int* t_slot_of = table.slot_of;
  int& t_nsl = table.nsl;
  int16_t* t_route_tok = table.route_tok;
  int16_t* t_tok_route = table.tok_route;
  extern __shared__ __align__(128) uint8_t rows[];
  __shared__ float sq[128];
  __shared__ __nv_bfloat16 nws[256];
  __shared__ __align__(16) uint32_t pscr[(MODE == 1 || MODE == 2) ? 1 : 8 * 64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = args.M, R = M * TOPK;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  if (PH == 0 && warp == 0) {
    int l = 255, l1 = 255;
    if (lane < R) l = local_of(__ldg(args.topk_ids + lane), start);
    if (lane + 32 < R) l1 = local_of(__ldg(args.topk_ids + lane + 32), start);
    const uint32_t census0 = __match_any_sync(0xffffffffu, l);
    const uint32_t census1 = __match_any_sync(0xffffffffu, l1);
    t_cnt[lane] = 0;
    __syncwarp();
    if (l != 255 && lane == __ffs(census0) - 1) t_cnt[l] = __popc(census0);
    __syncwarp();
    const int c0 = t_cnt[lane];
    __syncwarp();
    if (l1 != 255 && lane == __ffs(census1) - 1) t_cnt[l1] += __popc(census1);
    __syncwarp();
    const int c = t_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    const int off = incl - c;
    const uint32_t touched = __ballot_sync(0xffffffffu, c > 0);
    const int sidx = __popc(touched & ((1u << lane) - 1u));
    t_cnt[lane] = c;
    t_off[lane] = off;
    if (lane == 31) t_off[32] = incl;
    t_slot_of[lane] = c > 0 ? sidx : -1;
    if (c > 0) t_slot_e[sidx] = lane;
    if (lane == 0) t_nsl = __popc(touched);
    const uint32_t same = census0;
    const int rank = __popc(same & ((1u << lane) - 1u));
    const int base = __shfl_sync(0xffffffffu, off, l & 31);
    if (lane < R) {
      if (l != 255) {
        t_route_tok[base + rank] = (int16_t)(lane / TOPK);
        t_tok_route[lane] = (int16_t)(base + rank);
      } else {
        t_tok_route[lane] = -1;
      }
    }
    const uint32_t same1 = census1;
    const int rank1 = __popc(same1 & ((1u << lane) - 1u));
    const int base1 = __shfl_sync(0xffffffffu, off, l1 & 31) + __shfl_sync(0xffffffffu, c0, l1 & 31);
    if (lane + 32 < R) {
      if (l1 != 255) {
        t_route_tok[base1 + rank1] = (int16_t)((lane + 32) / TOPK);
        t_tok_route[lane + 32] = (int16_t)(base1 + rank1);
      } else {
        t_tok_route[lane + 32] = -1;
      }
    }
  }
  if (PH == 0) __syncthreads();
  if (PH == 0 && blockIdx.x == 0) {
    if (tid < NLOCAL) {
      args.doneA[64 + tid] = t_cnt[tid];
      args.doneA[96 + tid] = t_off[tid];
      args.doneA[128 + tid] = tid < t_nsl ? t_slot_e[tid] : 0;
    }
    if (tid == 0) args.doneA[160] = t_nsl;
  }
  if (PH == 0 && blockIdx.x == 0 && tid < R) {
    args.doneA[tid] = t_tok_route[tid];
  }
  const int total = t_nsl * (PH ? STRIPS_B : STRIPS_A);
  const int q = total / gridDim.x, rem = total % gridDim.x;
  const int begin = PH == 0 ? q * blockIdx.x + min((int)blockIdx.x, rem)
  : (total * blockIdx.x) / gridDim.x;
  const int end = PH == 0 ? begin + q + ((int)blockIdx.x < rem)
  : (total * (blockIdx.x + 1)) / gridDim.x;
  const LaneOff o = lane_offsets(warp, lane);
  if (PH == 1 && tid < 256 && begin + (tid >> 4) < end)
  nws[tid] = args.norm_w[((begin + (tid >> 4)) % STRIPS_B) * 16 + (tid & 15)];
  int last_e = -1;
  int ng187_e = 0, ng187_n = 0, ng187_route0 = 0;
  const uint8_t* ng187_weights = args.bank;
  float gE = 0.f;
  float expert_sqsum = 0.f;
  uint4 code0[4], code1[4];
  uint32_t scales[4];
  const uint32_t pbase = smem_u32(pscr + warp * 64);
  if (begin < end) {
    const int sl = begin / (PH ? STRIPS_B : STRIPS_A);
    const int st = begin % (PH ? STRIPS_B : STRIPS_A);
    const int e = t_slot_e[sl];
    ng187_e = e; ng187_n = t_cnt[e]; ng187_route0 = t_off[e];
    const uint8_t* p = args.bank + ((size_t)e * EXPERT_ITEMS + (PH ? ITEMS_A : 0) + st * 2) * ITEM_BYTES;
    ng187_weights = p;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint8_t* ph = p + (h / 2) * ITEM_BYTES;
      code0[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192);
      code1[h] = tiny_ldg4(ph + o.code + (h % 2) * 8192 + 512);
      scales[h] = tiny_ldg1(ph + o.scale + (h % 2) * 1024 + (lane & 3) * 4);
    }
  }
#pragma unroll 1
  for (int r = begin; r < end; ++r) {
    float* red = redbuf + ((r - begin) & 1) * (8 * 128);
    const int sl = r / (PH ? STRIPS_B : STRIPS_A), st = r % (PH ? STRIPS_B : STRIPS_A);
    if (r != begin && st == 0) { ng187_e = t_slot_e[sl]; ng187_n = t_cnt[ng187_e]; ng187_route0 = t_off[ng187_e]; }
    const int e = ng187_e, n = ng187_n, route0 = ng187_route0;
    if (PH == 0 && st == 0 && tid < n)
    args.sumsq[route0 + tid] = 0.f;
    if (e != last_e) {
      gE = PH ? args.gs2[e] : args.gs13[e];
      if (PH == 1) {
        if (tid == 0) while (ld_acquire(args.part_cnt + sl) < STRIPS_A) __nanosleep(64);
        __syncthreads();
      }
      for (int q = tid; q < n * 512; q += 256) {
        const int t = q / 512, k = q % 512;
        const __nv_bfloat16* src = PH ? args.inter + (size_t)(route0 + t) * I
        : args.x + (size_t)t_route_tok[route0 + t] * H;
        cp_async16(smem_u32(rows + t * 8208 + k * 16), src + k * 8);
      }
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
      __syncthreads();
      last_e = e;
    }
    const uint8_t* next_weights = ng187_weights + 2 * ITEM_BYTES;
    if (r + 1 < end && st + 1 == (PH ? STRIPS_B : STRIPS_A)) {
      const int next_e = t_slot_e[sl + 1];
      next_weights = args.bank + ((size_t)next_e * EXPERT_ITEMS + (PH ? ITEMS_A : 0)) * ITEM_BYTES;
    }
    ng187_weights = next_weights;
    const uint32_t baddr = smem_u32(rows + min(lane & 7, n - 1) * 8208 + (lane >> 3) * 16 + warp * 256);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      uint32_t bq[4];
      if constexpr (MODE == 1 || MODE == 2) {
        const uint32_t pe = s9_pair(scales[h]), po = s9_pair(scales[h] >> 6);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          uint32_t a[4];
          if (!(k & 1)) ldmatrix_x4(baddr + h * 2048 + k * 32, bq[0], bq[1], bq[2], bq[3]);
          const uint32_t sp = __shfl_sync(0xffffffffu, (k & 1) ? po : pe, k >> 1, 4);
          frag_step_p(code0[h], code1[h], sp, k, a);
          mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]);
        }
      } else {
        pairs_expand(pbase, scales[h], lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          uint32_t a[4];
          if (!(k & 1)) ldmatrix_x4(baddr + h * 2048 + k * 32, bq[0], bq[1], bq[2], bq[3]);
          frag_step_p(code0[h], code1[h], pair_at(pbase, lane, k), k, a);
          mma_bf16(acc, a[0], a[1], a[2], a[3], bq[(k & 1) * 2], bq[(k & 1) * 2 + 1]);
        }
      }
      if ((h & 1) && r + 1 < end) {
#pragma unroll
        for (int j = h - 1; j <= h; ++j) {
          const uint8_t* ph = next_weights + (j / 2) * ITEM_BYTES;
          code0[j] = tiny_ldg4(ph + o.code + (j % 2) * 8192);
          code1[j] = tiny_ldg4(ph + o.code + (j % 2) * 8192 + 512);
          scales[j] = tiny_ldg1(ph + o.scale + (j % 2) * 1024 + (lane & 3) * 4);
        }
      }
    }
    float* rw = red + warp * 128 + lane * 4;
    rw[0] = acc[0]; rw[1] = acc[1]; rw[2] = acc[2]; rw[3] = acc[3];
    __syncthreads();
    if (PH == 0) {
      if (tid < 64) {
        const int ls = tid >> 1, parity = tid & 1, g = ls >> 2, tok = 2 * (ls & 3) + parity;
        float gt = 0.f, up = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { gt += red[w * 128 + ls * 4 + parity]; up += red[w * 128 + ls * 4 + parity + 2]; }
        if (tok < n) {
          args.inter[(size_t)(route0 + tok) * I + st * 8 + g] = os6_swiglu_bf16(gt * gE, up * gE);
        }
      }
    } else {
      if (tid < 128) {
        const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
        const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += red[w * 128 + tid];
        if (tok < n) {
          const int col = st * 16 + row;
          const float y = (v * gE) * (1.f + __bfloat162float(r - begin < 16 ? nws[(r - begin) * 16 + row] : args.norm_w[col]));
          if constexpr (MODE == 2 || MODE == 3) {
            reinterpret_cast<__nv_bfloat16*>(args.ybuf)[(size_t)(route0 + tok) * H + col] = __float2bfloat16_rn(y);
          } else {
            args.ybuf[(size_t)(route0 + tok) * H + col] = y;
          }
          expert_sqsum += y * y;
        }
      }
      if (r + 1 == end || st + 1 == STRIPS_B) {
        if (tid < 128) {
          const int ls = tid >> 2, qd = tid & 3, g = ls >> 2;
          const int tok = 2 * (ls & 3) + (qd & 1), row = g + (qd >= 2 ? 8 : 0);
          if (tok < n) sq[row * 8 + tok] = expert_sqsum;
          expert_sqsum = 0.f;
        }
        __syncthreads();
        if (tid < n) {
          float s = 0.f;
#pragma unroll
          for (int row = 0; row < 16; ++row) s += sq[row * 8 + tid];
          atomicAdd(args.sumsq + route0 + tid, s);
        }
      }
    }
  }
  if (PH == 0) {
    __syncthreads();
    if (tid == 0) {
      for (int r = begin; r < end;) {
        const int stop = min(end, ((r / STRIPS_A) + 1) * STRIPS_A);
        red_release_add(args.part_cnt + r / STRIPS_A, stop - r);
        r = stop;
      }
    }
  }
}

template <int MODE>
__global__ void __launch_bounds__(256, 2) tiny_phase8_joined_os8(const __grid_constant__ Args args) {
  __shared__ TinyPhase8Table routes;
  __shared__ float reduction[2 * 8 * 128];
  tiny_phase8_body_os8<0, MODE>(args, &routes, reduction);
  tiny_phase8_body_os8<1, MODE>(args, &routes, reduction);
}

__global__ void tiny_finalize_scheduled_bf16y(const __grid_constant__ Args args) {
  const int tid = threadIdx.x, lane = tid & 31, tok = blockIdx.x / 4, q = blockIdx.x % 4;
  const float gate = lane < TOPK ? args.topk_w[tok * TOPK + lane] : 0.f;
  griddep_wait();
  if (blockIdx.x == 0 && tid < NLOCAL) args.part_cnt[tid] = 0;
  const int route = lane < TOPK ? __ldcg(args.doneA + tok * TOPK + lane) : -1;
  const float coef = route >= 0 ? gate * rsqrtf(__ldcg(args.sumsq + route) * (1.f / H) + POST_NORM_EPS) : 0.f;
  const int col = q * 1024 + tid * 2;
  float o0 = 0.f, o1 = 0.f;
  const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(args.ybuf);
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const int r = __shfl_sync(0xffffffffu, route, k);
    const float c = __shfl_sync(0xffffffffu, coef, k);
    if (r >= 0) {
      const unsigned packed_y = __ldcg(reinterpret_cast<const unsigned*>(yb + (size_t)r * H + col));
      const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed_y));
      o0 += c * v.x; o1 += c * v.y;
    }
  }
  *reinterpret_cast<__nv_bfloat162*>(args.out + (size_t)tok * H + col) = __floats2bfloat162_rn(o0, o1);
}

#define moe_stream_kernel tiny_phase16<0>

static size_t stream_smem_bytes(int nmax, int stages, int R) {
  (void)stages;
  (void)R;
  return (size_t)nmax * 8208;
}

int64_t moe_init() {
  int dev = 0, limit = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase16<0>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase16<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase16<1>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase16<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_three<0>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_three<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_three<1>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_three<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_one1<true>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_one1<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_one1_cluster<true>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_one1_cluster<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_joined_os8<1>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_joined_os8<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_joined_os8<2>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_joined_os8<2>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_joined_os8<3>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_joined_os8<3>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, tiny_phase8_joined_os8<0>));
  C10_CUDA_CHECK(cudaFuncSetAttribute(tiny_phase8_joined_os8<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  return limit;
}

int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) {
  return (int64_t)stream_smem_bytes((int)nmax, (int)stages, (int)R);
}

int64_t moe_occupancy(int64_t smem) {
  int n = 0;
  if (smem == 8208) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, tiny_phase16<1>, 512, (size_t)smem));
  } else if (smem >= 4 * 8208 && smem <= 6 * 8208) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, tiny_phase8_three<1>, 256, (size_t)smem));
  } else if (smem >= 4 * 8208) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, tiny_phase8_joined_os8<3>, 256, (size_t)smem));
  } else {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, tiny_phase16<1>, 512, (size_t)smem));
  }
  return n;
}

int64_t moe_static_smem() {
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
  return (int64_t)attr.sharedSizeBytes;
}

int64_t moe_sm_count() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  return n;
}

int64_t moe_smem_per_sm() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  return n;
}

void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  TORCH_CHECK(stages >= 1 && stages <= MAX_STAGES, "stages must be in 1..8");
  TORCH_CHECK(nmax >= x.size(0) && nmax <= TINY_MAXM && x.size(0) <= TINY_MAXM, "tiny build: at most 8 tokens, nmax >= M");
  Args a{};
  a.bank = bank.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.gs2 = gs2.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.topk_ids = topk_ids.data_ptr<int>();
  a.topk_w = topk_w.data_ptr<float>();
  a.local_start_dev = local_start_dev.has_value() ? local_start_dev->data_ptr<int>() : nullptr;
  a.local_start = (int)local_start;
  a.M = (int)x.size(0);
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.ybuf = ybuf.data_ptr<float>();
  a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.part = part.data_ptr<float>();
  a.part_cnt = part_cnt.data_ptr<int>();
  a.doneA = doneA.data_ptr<int>();
  a.doneB = doneB.data_ptr<int>();
  a.sumsq = sumsq.data_ptr<float>();
  a.ticket = ticket.data_ptr<int>();
  a.stages = (int)stages;
  a.grid = (int)grid;
  a.stage_bytes = ITEM_BYTES + (int)nmax * TROW;
  a.mode = (int)mode;
  a.pre_w = pre_w.has_value() ? reinterpret_cast<const __nv_bfloat16*>(pre_w->data_ptr()) : nullptr;
  a.xn = xn.has_value() ? reinterpret_cast<__nv_bfloat16*>(xn->data_ptr()) : nullptr;
  a.pre_eps = (float)pre_eps;
  a.rcap = 0;
  TORCH_CHECK(32 + (a.M * TOPK + nmax - 1) / nmax <= MAX_SLOTS, "nmax too small for this many routes (MAX_SLOTS)");
  TORCH_CHECK(doneA.numel() >= MAX_SLOTS * RT_A && doneB.numel() >= MAX_SLOTS && ticket.numel() >= 2, "counter buffers too small");
  TORCH_CHECK(sumsq.numel() >= a.M * TOPK, "sumsq too small");

  const size_t smem = stream_smem_bytes((int)nmax, (int)stages, a.M * TOPK);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.M == 1) {
    a.stages = at::cuda::getCurrentDeviceProperties()->major >= 9 ? (stages >= 3 ? (int)stages : 4) : 3;
    a.grid = (int)(grid >> 1);
    const size_t one_smem = (size_t)a.stages * ITEM_BYTES + ONE_EXTRA;
    if (a.mode & 4) {
      tiny_one1_cluster<true><<<(unsigned)a.grid, ONE_THREADS, one_smem, stream>>>(a);
    } else {
      tiny_one1<true><<<(unsigned)a.grid, ONE_THREADS, one_smem, stream>>>(a);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(a.M < 4 ? 512 : 256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = at::cuda::getCurrentDeviceProperties()->major >= 9 ? 1 : 0;

  if (a.M < 4) {
    tiny_phase16<0><<<(unsigned)grid, 512, smem, stream>>>(a);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, tiny_phase16<1>, a));
  } else if (a.M <= 6) {
    tiny_phase8_three<0><<<(unsigned)grid, 256, smem, stream>>>(a);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, tiny_phase8_three<1>, a));
  } else {
    if (a.mode == 2)
    tiny_phase8_joined_os8<1><<<(unsigned)grid, 256, smem, stream>>>(a);
    else if (a.mode == 3)
    tiny_phase8_joined_os8<2><<<(unsigned)grid, 256, smem, stream>>>(a);
    else if (a.mode == 4)
    tiny_phase8_joined_os8<3><<<(unsigned)grid, 256, smem, stream>>>(a);
    else
    tiny_phase8_joined_os8<0><<<(unsigned)grid, 256, smem, stream>>>(a);
  }
  cfg.gridDim = dim3(a.M * 4);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = 0;
  if (a.M < 7 || a.mode == 3 || a.mode == 4) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, tiny_finalize_scheduled_bf16y, a));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, tiny_finalize, a));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace moe

int64_t moe_init() { return moe::moe_init(); }
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return moe::moe_smem_bytes(nmax, stages, R); }
int64_t moe_occupancy(int64_t smem) { return moe::moe_occupancy(smem); }
int64_t moe_static_smem() { return moe::moe_static_smem(); }
int64_t moe_sm_count() { return moe::moe_sm_count(); }
int64_t moe_smem_per_sm() { return moe::moe_smem_per_sm(); }
void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  moe::moe_stream(bank, gs13, gs2, x, topk_ids, topk_w, local_start_dev, local_start, inter, ybuf, norm_w, out,
  part, part_cnt, doneA, doneB, sumsq, ticket, nmax, stages, grid, mode, pre_w, xn, pre_eps);
}
'''[1:],
    'tu02_small_pair_m9_32.cu': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// TU 2 (`tu02_small_pair_m9_32.cu`): Paired compact-rows persistent TMA ring engine for 9 <= M <= 32.
//   - Uses `bank['s31_small']` (S9 6-bit offset-96 block scales + XOR8B 8-op register decode).
//   - Compiled with `-Xptxas=--register-usage-level=8 -DMOE_PAIR=1` -> 56 regs, 2 CTAs/SM, 0 spills.
#include "torch_cuda_shim.cuh"
#include "moe_ptx_primitives.cuh"
#include "moe_dequant_primitives.cuh"

namespace moe {

using namespace moe_ptx;
using moe_dequant::M0;
using moe_dequant::SCALE_BASE2;
using moe_dequant::s9_pair;
#define MOE_RELAXED_FLUSH 0
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t spair, uint32_t* a) {
  moe_dequant::dequant8_xor8b(w, spair, a);
}
__device__ __forceinline__ void mf_dequant(uint32_t w, uint32_t f0, uint32_t f1, uint32_t* a) {
  moe_dequant::mf_dequant_pairbits(w, f0, f1, a);
}

constexpr int H = 4096, I = 4096, NLOCAL = 32, TOPK = 8;
constexpr int ITEM_CODE_BYTES = 16384, ITEM_BYTES = 18432;
constexpr int KCH = 32, RT_A = 32, RT_B = 16, ITEMS_A = 1024, EXPERT_ITEMS = 1536;
constexpr int KCI = 128;
constexpr int NCONS = 16;                 // 16-row slices of an item (one per consumer warp unless MOE_W8)
constexpr int NWARP = MOE_W8 ? 8 : 16;    // consumer warps
constexpr int SPW = NCONS / NWARP;        // slices per consumer warp

#define MF_SCALE 1
#define MF_HOT_MIN 5   // the wide path uses hot (wgmma) slots of >= 5 n8 tiles
#define MF_BOX 64
#define MF_GK 2
// 0 production helper; 1 consumer warp expands row-scale pairs; 2 warp expands replicated factors;
// 3 helper expands replicated factors. Unchanged tiny and WGMMA builds retain their existing scale path.

#define EARLYG 0   // early first-stage weights in the gathered build
#define WIDE_MFL 1   // wide build: consumer warps expand their row-scale pairs once per item
#define MF_SM ((((MOE_PAIR && !MOE_GATHER && !MOE_WIDE) || (MOE_WIDE && WIDE_MFL && MOE_TMA)) && !MOE_WG && !MOE_W8 && !MOE_TINY) ? MF_SCALE : 0)   // (v154: wide only with wgmma hot slots, i.e. rows of mma.sync items < 33)
#define MF_LOCAL (MF_SM == 1 || MF_SM == 2)
#define MF_DUP (MF_SM == 2 || MF_SM == 3)

#define MOE_HELPER (!MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_WIDE && !MF_LOCAL)   // scale helper warp (warp NWARP + 1)
#define MOE_SLOTROWS (MOE_GATHER && !MOE_WIDE)   // per-slot readiness of the gathered rows
#define HOTSW 1   // hot-slot rows by 128-byte-swizzled 3D tensor copies (2 x 64 rows x 128 B per item)
constexpr int SC_ITEM_BYTES = MF_DUP ? 8192 : 4096;       // MOE_HELPER: an item's bf16 scale pairs [warp][row group][k step] (1024 words)
constexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER) * 32;
constexpr int NTMAX = 2;                  // paired small: nmax <= 16 (at most 2 n8 token tiles per warp)
constexpr int CHUNK = 8 * NTMAX;          // tokens per (expert, chunk) slot
constexpr int BROW = 272;                 // smem stride of a token row (256 B + 16 B pad)
constexpr int RPITCH = BROW / 2;
constexpr int PAIR = MOE_PAIR ? 2 : 1;
constexpr int RB = MOE_WG ? 256 : BROW;   // shared-memory bytes per token row of a stage
// MOE_WG token rows in global memory: slot sl's region holds 32 k-chunk blocks of 16 KB; block kc is
// [16 k8 groups][npad tokens][8] bf16 (npad = the slot's n rounded up to 8), so one item's rows are one copy of
// npad * 256 bytes that wgmma reads with LBO = npad * 16 B (next k8 group) and SBO = 128 B (next 8 tokens).
__host__
__device__ __forceinline__ float ng97_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ __nv_bfloat16 os6_swiglu_bf16(float gt, float up) {
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gt));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
  return __float2bfloat16_rn((gt * inv) * up);
}
__device__ __forceinline__ size_t wg_row_off(int sl, int kc, int g, int t, int npad) {
  return ((size_t)sl * 32 + kc) * 8192 + ((size_t)g * npad + t) * 8;
}    // items per ring stage          // 136: elements per row in the gathered [k chunk][route][RPITCH] blocks
constexpr int ROW_BYTES = 256;            // one token row of one item: 128 bf16
constexpr int MAX_STAGES = 8;
constexpr int DONE_A = NCONS * RT_A;      // warp-tiles per (expert, chunk) in phase A: 512
constexpr int DONE_B = NCONS * RT_B;      // 256
constexpr int PART_FLOATS = 256;          // one warp's partial tile: 16 tokens x 16 rows

constexpr float POST_NORM_EPS = 1e-8f;

#define MOE_WGHOT_HOST (MOE_WIDE && !MOE_WG)          // Args carries the hot-slot tensor maps (host + device)
#define MOE_WGHOT (MOE_WGHOT_HOST && MOE_TMA)          // device: hot slots of the wide build through RS-wgmma

// A paired stage stores both weights first, then each item's token rows.
constexpr bool COMPACT_PAIR = MOE_TMA && MOE_PAIR && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && !MOE_WIDE && !MOE_TINY && !MOE_WG;
constexpr int LBROW = COMPACT_PAIR ? PAIR * ROW_BYTES + 16 : BROW;
__device__ __forceinline__ uint32_t pair_row_off(int sub, uint32_t stage_bytes) {
  return COMPACT_PAIR ? PAIR * ITEM_BYTES + sub * ROW_BYTES
  : sub * (stage_bytes / PAIR) + ITEM_BYTES;
}
constexpr int WGH_BOX = 64;                            // tokens per hot-slot B block (fixed box; rows >= n are ignored)
constexpr uint32_t WGH_BYTES = 16u * WGH_BOX * 16u;    // [16 k8 groups][64 tokens][8 bf16] = 16 KB

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ void frag_step(const uint4& c0, const uint4& c1, const uint4& sc, int j, uint32_t* a) {
  const uint32_t sw = word_of(sc, j >> 1);
  const uint32_t sp = s9_pair((j & 1) ? (sw >> 6) : sw);   // {S_g, S_g8}
  dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);
}

// Per-lane shared-memory offsets inside a stage, fixed for the whole kernel.
struct LaneOff {
  uint32_t code, scale, lb1, lb4, lb2, rawscale, rawsc;
};
__device__ __forceinline__ LaneOff lane_offsets(int w, int lane) {
  LaneOff o;
  o.code = (uint32_t)(((w * 2) * 32 + lane) * 16);
#if MOE_HELPER || MF_LOCAL
  o.scale = (uint32_t)((w * 8 + (lane >> 2)) * (MF_DUP ? 64 : 32));   // into the item's expanded scale pairs
#else
  o.scale = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);
#endif
  o.lb1 = (uint32_t)(ITEM_BYTES + (lane & 7) * LBROW + (lane >> 3) * 16);                            // x4 = 1 n-tile x 2 steps
  o.lb4 = (uint32_t)(ITEM_BYTES + ((lane >> 4) * 8 + (lane & 7)) * LBROW + ((lane >> 3) & 1) * 16);   // x4 = 2 n-tiles x 1 step
  o.lb2 = (uint32_t)(ITEM_BYTES + (lane & 7) * LBROW + ((lane >> 3) & 1) * 16);                      // x2 = 1 n-tile x 1 step
  o.rawscale = ITEM_CODE_BYTES + w * 128 + lane * 4;
  o.rawsc = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);   // raw scale bytes (frag_step paths)
  return o;
}

// One item (256 rows x 128 K) for warp w's 16 rows x NT n8 token tiles. st: the stage's shared address
// (weight item at +0, token row n at + ITEM_BYTES + n * BROW, 128 bf16 each).
template <int NT, bool EARLY = false>
__device__ __forceinline__ void compute_item(uint32_t st, uint32_t sct, const LaneOff& o, float (&acc)[NTMAX][4], uint32_t row_delta = 0, uint32_t release_bar = 0) {
#if MF_LOCAL
  sct -= (sct - st) * 0; // the caller supplies the fixed per-CTA scratch base
  const int lane = threadIdx.x & 31;
  uint32_t raw;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(raw) : "r"(st + o.rawscale));
#if MF_DUP
  uint32_t f[4];
#pragma unroll
  for (int q=0; q<4; ++q) f[q] = prmt(raw, 0u, 0x4040u + q*0x0101u) * 16u + SCALE_BASE2;
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(sct+o.scale+(lane&3)*16), "r"(f[0]),"r"(f[1]),"r"(f[2]),"r"(f[3]) : "memory");
#else
  const uint32_t f0 = s9_pair(raw);
  const uint32_t f1 = s9_pair(raw >> 6);
  asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sct+o.scale+(lane&3)*8), "r"(f0),"r"(f1) : "memory");
#endif
  __syncwarp();
#endif
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
#if MOE_HELPER || MF_LOCAL
  const uint4 s0 = lds128_a(sct + o.scale), s1 = lds128_a(sct + o.scale + 16);
#if MF_DUP
  const uint4 s2 = lds128_a(sct + o.scale + 32), s3 = lds128_a(sct + o.scale + 48);
#endif   // ready bf16 scale pairs, steps 0-3, 4-7
#else
  (void)sct;
  const uint4 sc = lds128_a(st + o.rawsc);
#endif
  const uint32_t lb1 = st + o.lb1 + row_delta, lb4 = st + o.lb4 + row_delta, lb2 = st + o.lb2 + row_delta;
  uint32_t bq[4], tailq[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t b[NTMAX][2];
    if constexpr (EARLY) {
      static_assert(NT == 1, "early release is specialized for NT1");
      if (j == 4) {
        ldmatrix_x4(lb1 + 128, bq[0], bq[1], bq[2], bq[3]);
        ldmatrix_x4(lb1 + 192, tailq[0], tailq[1], tailq[2], tailq[3]);
        // The producer may reuse the stage only after its final shared reads.
        fence_proxy_async_smem();
        __syncwarp();
        if ((threadIdx.x & 31) == 0) mbar_arrive(release_bar);
      } else if (j < 4 && (j & 1) == 0) {
        ldmatrix_x4(lb1 + j * 32, bq[0], bq[1], bq[2], bq[3]);
      }
      if (j < 6) {
        b[0][0] = bq[(j & 1) * 2];
        b[0][1] = bq[(j & 1) * 2 + 1];
      } else {
        b[0][0] = tailq[(j & 1) * 2];
        b[0][1] = tailq[(j & 1) * 2 + 1];
      }
    } else if (NT == 1) {
      if ((j & 1) == 0) ldmatrix_x4(lb1 + j * 32, bq[0], bq[1], bq[2], bq[3]);
      b[0][0] = bq[(j & 1) * 2];
      b[0][1] = bq[(j & 1) * 2 + 1];
    } else {
#pragma unroll
      for (int np = 0; np < NT / 2; ++np)
      ldmatrix_x4(lb4 + np * 16 * LBROW + j * 32, b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);
      if (NT & 1) ldmatrix_x2(lb2 + (NT - 1) * 8 * LBROW + j * 32, b[NT - 1][0], b[NT - 1][1]);
    }
    uint32_t a[4];
#if MF_DUP
    const uint4 fs = j < 2 ? s0 : j < 4 ? s1 : j < 6 ? s2 : s3;
    mf_dequant(word_of(j < 4 ? c0 : c1, j & 3), word_of(fs, 2*(j&1)), word_of(fs, 2*(j&1)+1), a);
#elif MOE_HELPER || MF_LOCAL
    dequant8(word_of(j < 4 ? c0 : c1, j & 3), word_of(j < 4 ? s0 : s1, j & 3), a);
#else
    frag_step(c0, c1, sc, j, a);
#endif
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
  }
}

// Consume `count` ring stages (consecutive items of one tile) into acc; NT = 0: wait/release only (diagnostic).
template <int NT>
__device__ __forceinline__ void run_items(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, uint32_t empty0, const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    mbar_wait(full0 + 8 * s, ph);
    if (NT > 0) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, 0u, o, acc);
    fence_proxy_async_smem();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
    if (++s == stages) { s = 0; ph ^= 1; }
  }
}

// ---------------------------------------------------------------- persistent streaming kernel
struct Args {
  const uint8_t* bank;           // [32][1536][ITEM_BYTES]
  const float* gs13;             // [32] global scale * 2^(126 - SCALE_K)
  const float* gs2;              // [32]
  const __nv_bfloat16* x;        // [M][H]
  const int* topk_ids;           // [M][8]
  const float* topk_w;           // [M][8]
  const int* local_start_dev;    // optional 0-d int32
  int local_start;
  int M;
  __nv_bfloat16* inter;          // [M*8][I]   expert-major routes
  float* ybuf;                   // [M*8][H]
  const __nv_bfloat16* norm_w;   // [H] post-norm weight (bf16; applied as 1 + w)
  __nv_bfloat16* out;            // [M][H]
  float* part;                   // [PART_TILES][NCONS][PART_FLOATS] fp32 partial tiles by global tile id (zero when idle)
  int* part_cnt;                 // [PART_TILES][NCONS] items accumulated so far per (tile, warp)
  int* doneA;                    // [MAX_SLOTS * 32] warps done per phase-A tile (slot * 32 + row tile); target NCONS
  int* doneB;                    // [MAX_SLOTS] phase-B warp-tiles done per slot; target DONE_B
  float* sumsq;                  // [M*8] sum of y^2 per route (zero when idle)
  int* ticket;                   // [0]: exit ticket, [1]: work counter (ranges handed out)
  const __nv_bfloat16* pre_w;    // optional pre-expert RMSNorm weight [H] (applied as 1 + w)
  __nv_bfloat16* xn;             // [M][H] normalized tokens (pre-norm only); MOE_GATHER: [KCH][rcap][RPITCH] x per route
  int rcap;                      // MOE_GATHER: route capacity of the gathered blocks (inter and xn)
  float pre_eps;
  int stages, grid, stage_bytes, mode;
  int plan_chunk, plan_forced_log;
  uint32_t plan_chunk_inv, plan_grid_inv;
  // Shape-only geometry for each power-of-two range width. No routed data.
  int plan_geometry[6][6]; // rg,rgt,ra,rb,rbt,tail-wave slots
  int mode_hi;                   // mode bits 32..63: bit 0 = no per-CTA done release (MOE_CREL=0)
};
// mode bits: 0-7 diagnostics (1 no MMA work, 2 no weight TMA), 8-15 range-size override, 16 PDL launch,
// 17 routing inputs ready before griddepcontrol.wait, 18 pre-expert RMSNorm.
constexpr int FLAG_PDL = 1 << 16, FLAG_IDS_EARLY = 1 << 17, FLAG_PRENORM = 1 << 18;
constexpr int FLAG_SPECTEST = 1 << 19;   // test only: the routing read before the wait is altered (id ^ 1), so the re-check must rebuild

constexpr int PART_SLOTS = 48;   // partial tiles exist only when ranges are shorter than a tile
constexpr int PART_TILES = PART_SLOTS * 48;       // (<= PART_SLOTS slots); same buffer size in both builds
constexpr int MAX_SLOTS = 320;          // 32 + 1024 * 8 / 32 slots for a 1024-token launch
constexpr int FIN_MAX = 32;              // finalize items per CTA: ceil(1024 tokens * 4 / 132 CTAs) = 32

struct Sched {
  int cnt[NLOCAL];        // tokens per local expert
  int off[NLOCAL + 1];    // exclusive prefix (expert-major route index base)
  int pn[NLOCAL + 1];     // prefix of chunks per expert: slot -> (expert, chunk)
  int nsl;                // slots
  int chunk;              // tokens per slot: the ring's nmax (any routing, even an expert hit twice by a token, fits a stage)
  int rg, ra, rb;         // items per range (divides 32), ranges per phase-A slot, per phase-B slot
  int rgt, rbt;           // tail (the phase-B blocks of the last ntail slots): items per range, ranges per slot
  int ntail;              // slots in the tail
  int tail_code;          // first item code of the tail
  int nranges;            // nsl * ra + (nsl - 1) * rb + rbt
  int totF, f_lo, f_hi;   // finalize items (token, 1024 columns): this CTA's static share
  uint32_t se[MAX_SLOTS];  // slot -> local expert
};

__device__ __forceinline__ int range_lo(int j, int total, int grid) { return (int)(((long long)j * total) / grid); }

struct Slot { int e, c, n, route0; };
__device__ __forceinline__ Slot decode_slot(const Sched& S, int slot) {
  const uint32_t packed = S.se[slot];
  Slot r;
  r.e = packed & 31u;
  r.c = 0; // callers use route0, n and e; c is never read
  r.n = (packed >> 5) & 127u;
  r.route0 = packed >> 12;
  return r;
}

// slot of route r (expert-major routes; slots chunk an expert's routes by S.chunk)
__device__ __forceinline__ int slot_of_route(const Sched& S, int r) {
  int lo = 0, hi = NLOCAL - 1;   // expert e: off[e] <= r < off[e + 1]
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.off[mid] <= r) lo = mid; else hi = mid - 1; }
  return S.pn[lo] + (r - S.off[lo]) / S.chunk;
}

// Range r of the work list [A(0) .. A(n-1)] [B(0) .. B(n-1)] -> its first item code. Item codes: phase A item
// x (slot * 1024 + row tile * 32 + k chunk) is x; phase B item x is nsl * 1024 + x. Phase-A ranges run tile by
// tile; phase-B ranges run in k-chunk groups (k chunks [g rg, (g+1) rg) of row tiles 0..15, then group g+1), so
// a phase-B range reads inter columns of phase-A tiles that finished long before (B item kc needs A tile kc).
// The last slot's phase-B block (the tail of the list) uses shorter ranges (rgt), so slow CTAs finish sooner.
__device__ __forceinline__ int range_first_code(const Sched& S, int r) {
  const int n = S.nsl, na = n * S.ra;
  if (r < na) {
    // S.ra is a nonzero power of two for every nonempty schedule.
    const int shift = 31 - __clz(S.ra);
    const int slot = r >> shift, off = r & (S.ra - 1);
    return slot * ITEMS_A + off * S.rg;
  }
  const int q = r - na, nbm = (n - S.ntail) * S.rb;
  if (q < nbm) {
    const int shift = 31 - __clz(S.rb);
    const int slot = q >> shift, off = q & (S.rb - 1);
    const int kg = off / RT_B, rt = off - kg * RT_B;
    return n * ITEMS_A + slot * (RT_B * KCH) + rt * KCH + kg * S.rg;
  }
  const int o0 = q - nbm, shift = 31 - __clz(S.rbt);
  const int ts = o0 >> shift, off = o0 & (S.rbt - 1), kg = off / RT_B, rt = off - kg * RT_B;
  return S.tail_code + ts * (RT_B * KCH) + rt * KCH + kg * S.rgt;
}
__device__ __forceinline__ int range_size(const Sched& S, int code) { return code >= S.tail_code ? S.rgt : S.rg; }

struct ItemId { int phase, slot, rt, kc, gid; };
__device__ __forceinline__ ItemId decode_code(const Sched& S, int code) {
  ItemId d;
  const int TA = S.nsl * ITEMS_A;
  d.phase = code >= TA;
  const int x = d.phase ? code - TA : code;
  const int tile = x >> 5;
  d.kc = x & 31;
  d.slot = d.phase ? (tile >> 4) : (tile >> 5);
  d.rt = d.phase ? (tile & 15) : (tile & 31);
  d.gid = d.phase ? S.nsl * RT_A + tile : tile;
  return d;
}

#if MOE_WG || MOE_WGHOT
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
// K-major B with 128-byte swizzle: rows of 64 bf16 (128 B), 8-row groups 1024 B apart (SBO), LBO unused (1)
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// hot-slot rows: [2 k halves][64 tokens][64 k] swizzled; k16 step j at + (j / 4) * 8 KB + (j % 4) * 32 B
__device__ __forceinline__ uint32_t sw128_off(int j) { return (uint32_t)((j >> 2) * 8192 + (j & 3) * 32); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint64_t db);
template <> __device__ __forceinline__ void wg_mma<8>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<24>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<40>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<48>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<56>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<64>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
// One item for warpgroup (warp w >> 2): 8 k steps of RS-wgmma m64n(8 NT)k16; A double-buffered in registers (the
// k step before must have read its A before it is overwritten), every wgmma done before the stage is released.
// mma.sync on the wgmma row layout ([16 k8 groups][NT*8 tokens][8]): every ldmatrix row is 16 contiguous bytes
// of one token's k8 group, 8 consecutive tokens = 128 contiguous bytes (no bank conflicts).
template <int NT>
__device__ __forceinline__ void compute_item_wgl(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4], int lane) {
  constexpr uint32_t NP = NT * 8, GS = NP * 16;   // tokens per block, bytes per k8 group
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES;
  const uint32_t b1 = rows + ((uint32_t)(lane >> 3) * NP + (lane & 7)) * 16;
  const uint32_t b4 = rows + ((uint32_t)((lane >> 3) & 1) * NP + (lane >> 4) * 8 + (lane & 7)) * 16;
  const uint32_t b2 = rows + ((uint32_t)((lane >> 3) & 1) * NP + (NT - 1) * 8 + (lane & 7)) * 16;
  uint32_t bq[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t b[NTMAX][2];
    if (NT == 1) {
      if ((j & 1) == 0) ldmatrix_x4(b1 + 2 * j * GS, bq[0], bq[1], bq[2], bq[3]);
      b[0][0] = bq[(j & 1) * 2];
      b[0][1] = bq[(j & 1) * 2 + 1];
    } else {
#pragma unroll
      for (int np = 0; np < NT / 2; ++np)
      ldmatrix_x4(b4 + 2 * j * GS + np * 256, b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);
      if (NT & 1) ldmatrix_x2(b2 + 2 * j * GS, b[NT - 1][0], b[NT - 1][1]);
    }
    uint32_t a[4];
    frag_step(c0, c1, sc, j, a);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
  }
}

template <int NT>
__device__ __forceinline__ void compute_item_wg(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES, lbo = NT * 8 * 16;
  uint32_t a[2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    frag_step(c0, c1, sc, j, a[j & 1]);
    wg_fence();
    wg_mma<NT * 8>(&acc[0][0], a[j & 1], wg_desc(rows + 2 * j * lbo, lbo, 128));
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}
// grouped consumer for a hot-slot range of the wide build (fixed 64-token block: LBO = 1024 B)
__device__ __forceinline__ uint64_t wgx_desc_add(uint64_t d, uint32_t off16) {
  return ((d >> 32) << 32) | (uint64_t)((uint32_t)d + off16);
}
template <int NT>
__device__ __forceinline__ void run_range_wgh(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
  constexpr int GK = 2;
  constexpr uint32_t lbo = WGH_BOX * 16;
  uint32_t A[2][GK][4];
#pragma unroll 1
  for (int i = 0; i < count; i += PAIR) {
    mbar_wait(full0 + 8 * s, ph);
#pragma unroll
    for (int h = 0; h < PAIR; ++h) {
      const uint32_t st = smem0 + s * STAGE + h * (STAGE / PAIR);
      const uint32_t rows = st + ITEM_BYTES;
      const uint64_t d0 = HOTSW ? wg_desc_sw128(rows) : wg_desc(rows, lbo, 128);
      const uint4 c0 = lds128_a(st + o.code), c1 = lds128_a(st + o.code + 512), sc = lds128_a(st + o.rawsc);
#pragma unroll
      for (int g = 0; g < 8 / GK; ++g) {
#pragma unroll
        for (int q = 0; q < GK; ++q) frag_step(c0, c1, sc, GK * g + q, A[g & 1][q]);
        wg_fence();
#pragma unroll
        for (int q = 0; q < GK; ++q) wg_mma<NT * 8>(&acc[0][0], A[g & 1][q], wgx_desc_add(d0, (HOTSW ? sw128_off(GK * g + q) : 2 * (GK * g + q) * lbo) >> 4));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(full0 + 8 * s + 8 * MAX_STAGES);   // the wide build has no helper: empty = full + MAX_STAGES
    if (++s == stages) { s = 0; ph ^= 1u; }
  }
}
// a hot-slot item of the wide build: the same, on the fixed 64-token block (LBO = 64 x 16 B)
template <int NT>
__device__ __forceinline__ void compute_item_wgh(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES, lbo = WGH_BOX * 16;
  uint32_t a[2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    frag_step(c0, c1, sc, j, a[j & 1]);
    wg_fence();
    wg_mma<NT * 8>(&acc[0][0], a[j & 1], HOTSW ? wg_desc_sw128(rows + sw128_off(j)) : wg_desc(rows + 2 * j * lbo, lbo, 128));
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}
#endif

// Consume the `count` consecutive stages of one range (NT = 0: wait / release only, diagnostic). No proxy fence on
// release: every shared-memory read of the stage has completed (its registers were consumed) before the arrive.
template <int NT>
__device__ __forceinline__ void run_range(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t sc0, uint32_t full0, uint32_t empty0, const LaneOff& o, int lane,
float (&acc)[NTMAX][4], int wg_nt_min = 1) {
#if MOE_WGHOT
  if constexpr (NT >= MF_HOT_MIN) {
    if (NT >= wg_nt_min) { run_range_wgh<NT>(count, s, ph, stages, STAGE, smem0, full0, o, lane, acc); return; }
  }
#endif
  constexpr bool small_early = MOE_TMA && COMPACT_PAIR && !MOE_HELPER && NT == 1;
#pragma unroll 1
  for (int i = 0; i < count; i += PAIR) {   // count items = count / PAIR stages
    mbar_wait(full0 + 8 * s, ph);
    if (NT > 0) {
#if MOE_WGHOT
      if (NT >= MF_HOT_MIN && NT >= wg_nt_min) {   // hot slot: canonical rows, RS-wgmma
        compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE, o, acc);
        if (PAIR == 2) compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE + STAGE / 2, o, acc);
      } else
#endif
      {
        // wide build: each item's expanded scale pairs in the last 4 KB of its own row space (rows < 49 there)
        compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, (MF_LOCAL ? (MOE_WIDE ? smem0 + s * STAGE + STAGE / PAIR - SC_ITEM_BYTES : sc0) : sc0 + s * (PAIR * SC_ITEM_BYTES)), o, acc, COMPACT_PAIR ? ITEM_BYTES : 0);
        if (PAIR == 2) {
          if constexpr (small_early)
          compute_item<(NT > 0 ? NT : 1), true>(smem0 + s * STAGE + (COMPACT_PAIR ? ITEM_BYTES : STAGE / 2), (MF_LOCAL ? sc0 : sc0 + s * (PAIR * SC_ITEM_BYTES) + SC_ITEM_BYTES), o, acc, COMPACT_PAIR ? ROW_BYTES : 0, full0 + 8 * s + 8 * MAX_STAGES);
          else
          compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE + (COMPACT_PAIR ? ITEM_BYTES : STAGE / 2), (MF_LOCAL ? (MOE_WIDE ? smem0 + s * STAGE + STAGE - SC_ITEM_BYTES : sc0) : sc0 + s * (PAIR * SC_ITEM_BYTES) + SC_ITEM_BYTES), o, acc, COMPACT_PAIR ? ROW_BYTES : 0);
        }
      }
    }
    if constexpr (!small_early) {
      __syncwarp();
      // the empty barrier sits at a fixed offset from the consumers' wait barrier (bars: full, empty, ready)
      if (lane == 0) mbar_arrive(full0 + 8 * s + (MOE_HELPER ? -8 * MAX_STAGES : 8 * MAX_STAGES));
    }
    if (++s == stages) { s = 0; ph ^= 1; }
  }
}

// Consume consecutive stages whose item codes are code0, code0 + 1, ... (at most maxn: the rest of the tile);
// the first stage's full barrier has already been waited on. Returns the number of items consumed.
template <int NT>
__device__ __forceinline__ int run_dyn(int code0, int maxn, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, uint32_t empty0, const volatile int* stage_code,
const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
  int i = 0;
#pragma unroll 1
  while (true) {
    if (NT > 0) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, 0u, o, acc);
    fence_proxy_async_smem();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
    if (++s == stages) { s = 0; ph ^= 1; }
    if (++i == maxn) break;
    mbar_wait(full0 + 8 * s, ph);
    if (stage_code[s] != code0 + i) break;
  }
  return i;
}

// End of this warp's accumulation for tile `id` (items accumulated: `items`, 32 = the whole tile): partial
// tiles go through the global slot of the tile and the warp completing the count runs the epilogue.
__device__ __forceinline__ void tile_end(const Args& args, const ItemId& id, const Slot& sl, int NT, int items,
int w, int lane, float (&acc)[NTMAX][4]) {
  const int g = lane >> 2, t = lane & 3, n = sl.n;
  if (items != KCH) {
    const int pslot = id.gid * NCONS + w;
    float* pp = args.part + (size_t)pslot * PART_FLOATS;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { red_add_f32(pp + tok * 16 + g, acc[nt][0]); red_add_f32(pp + tok * 16 + g + 8, acc[nt][2]); }
        if (tok + 1 < n) { red_add_f32(pp + (tok + 1) * 16 + g, acc[nt][1]); red_add_f32(pp + (tok + 1) * 16 + g + 8, acc[nt][3]); }
      }
    }
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old + items != KCH) return;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { acc[nt][0] = atomicExch(pp + tok * 16 + g, 0.f); acc[nt][2] = atomicExch(pp + tok * 16 + g + 8, 0.f); }
        if (tok + 1 < n) { acc[nt][1] = atomicExch(pp + (tok + 1) * 16 + g, 0.f); acc[nt][3] = atomicExch(pp + (tok + 1) * 16 + g + 8, 0.f); }
      }
    }
    if (lane == 0) args.part_cnt[pslot] = 0;
  }
  if (id.phase == 0) {
    const float gsv = args.gs13[sl.e];
    const int col = id.rt * 128 + w * 8 + g;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          const float gt = acc[nt][0] * gsv, up = acc[nt][2] * gsv;
          args.inter[(size_t)(sl.route0 + tok) * I + col] = os6_swiglu_bf16(gt, up);
        }
        if (tok + 1 < n) {
          const float gt = acc[nt][1] * gsv, up = acc[nt][3] * gsv;
          args.inter[(size_t)(sl.route0 + tok + 1) * I + col] = os6_swiglu_bf16(gt, up);
        }
      }
    }
    fence_proxy_async_global();   // inter is read by TMA (async proxy) in phase B
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {   // one release per CTA, by a rotating warp
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneA + id.slot * RT_A + id.rt, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);
    }
  } else {
    const float gsv = args.gs2[sl.e];
    const int h0 = id.rt * 256 + w * 16 + g, h1 = h0 + 8;
    const float gf0 = gsv * (1.f + __bfloat162float(args.norm_w[h0]));
    const float gf1 = gsv * (1.f + __bfloat162float(args.norm_w[h1]));
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        const float y00 = acc[nt][0] * gf0, y01 = acc[nt][1] * gf0, y10 = acc[nt][2] * gf1, y11 = acc[nt][3] * gf1;
        __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(args.ybuf) + (uint32_t)((sl.route0 + tok) * H + h0);
        if (tok < n) { yr[0] = __float2bfloat16_rn(y00); yr[8] = __float2bfloat16_rn(y10); }
        if (tok + 1 < n) { yr[H] = __float2bfloat16_rn(y01); yr[H + 8] = __float2bfloat16_rn(y11); }
        float s0 = tok < n ? y00 * y00 + y10 * y10 : 0.f;
        float s1 = tok + 1 < n ? y01 * y01 + y11 * y11 : 0.f;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);
          if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);
        }
      }
    }
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {   // one release per CTA, by a rotating warp
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneB + id.slot, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneB + id.slot, 1);
    }
  }
}

// barrier-free tile end: lane 0 counts the warp in on its range's shared counter
// (acq_rel at CTA scope, after __syncwarp); the 16th arrival resets it and releases the tile at gpu scope.
#define TE_STRESS 0
#define TE_STRESS_SLEEP(w, tseq) do {} while (0)
__shared__ __align__(8) float cjq_sq[2][NWARP][CHUNK];
__device__ __forceinline__ bool te_last_arrival(unsigned* cnt) {
  unsigned old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(smem_u32(cnt)) : "memory");
  return old == NCONS - 1;
}
template <int NT>
__device__ __forceinline__ void tile_end_s2(const Args& args, const ItemId& id, const Slot& sl, int items,
int w, int lane, float (&acc)[NTMAX][4], unsigned* tcnt, int tseq) {
  TE_STRESS_SLEEP(w, tseq);
  const int g = lane >> 2, t = lane & 3, n = sl.n;
  if (items != KCH) {
    const int pslot = id.gid * NCONS + w;
    unsigned* pp = reinterpret_cast<unsigned*>(args.part) + (size_t)pslot * PART_FLOATS;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          const __nv_bfloat162 packed = __floats2bfloat162_rn(acc[nt][0], acc[nt][2]);
          const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(pp + tok * 8 + g), "r"(bits) : "memory");
        }
        if (tok + 1 < n) {
          const __nv_bfloat162 packed = __floats2bfloat162_rn(acc[nt][1], acc[nt][3]);
          const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
          asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(pp + (tok + 1) * 8 + g), "r"(bits) : "memory");
        }
      }
    }
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old + items != KCH) return;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          const unsigned bits = atomicExch(pp + tok * 8 + g, 0u);
          const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
          acc[nt][0] = pair.x; acc[nt][2] = pair.y;
        }
        if (tok + 1 < n) {
          const unsigned bits = atomicExch(pp + (tok + 1) * 8 + g, 0u);
          const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
          acc[nt][1] = pair.x; acc[nt][3] = pair.y;
        }
      }
    }
    if (lane == 0) args.part_cnt[pslot] = 0;
  }
  if (id.phase == 0) {
    const float gsv = args.gs13[sl.e];
    const int col = id.rt * 128 + w * 8 + g;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          const float gt = acc[nt][0] * gsv, up = acc[nt][2] * gsv;
          args.inter[(size_t)(sl.route0 + tok) * I + col] = os6_swiglu_bf16(gt, up);
        }
        if (tok + 1 < n) {
          const float gt = acc[nt][1] * gsv, up = acc[nt][3] * gsv;
          args.inter[(size_t)(sl.route0 + tok + 1) * I + col] = os6_swiglu_bf16(gt, up);
        }
      }
    }
    fence_proxy_async_global();   // inter is read by TMA (async proxy) in phase B
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {   // barrier-free: the last of the 16 warps releases
      __syncwarp();
      if (lane == 0 && te_last_arrival(tcnt + (tseq & 15))) {
        tcnt[tseq & 15] = 0;
        red_release_add(args.doneA + id.slot * RT_A + id.rt, NCONS);   // release is cumulative: no separate fence
      }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);
    }
  } else {
    const float gsv = args.gs2[sl.e];
    const int h0 = id.rt * 256 + w * 16 + g, h1 = h0 + 8;
    const float gf0 = gsv * (1.f + __bfloat162float(args.norm_w[h0]));
    const float gf1 = gsv * (1.f + __bfloat162float(args.norm_w[h1]));
    const bool cjq_whole = !MOE_W8 && items == KCH && args.M > 16 && !(args.mode_hi & 1);
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        const float y00 = acc[nt][0] * gf0, y01 = acc[nt][1] * gf0, y10 = acc[nt][2] * gf1, y11 = acc[nt][3] * gf1;
        __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(args.ybuf) + (uint32_t)((sl.route0 + tok) * H + h0);
        if (tok < n) { yr[0] = __float2bfloat16_rn(y00); yr[8] = __float2bfloat16_rn(y10); }
        if (tok + 1 < n) { yr[H] = __float2bfloat16_rn(y01); yr[H + 8] = __float2bfloat16_rn(y11); }
        float s0 = tok < n ? y00 * y00 + y10 * y10 : 0.f;
        float s1 = tok + 1 < n ? y01 * y01 + y11 * y11 : 0.f;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          if (cjq_whole) {
            *reinterpret_cast<float2*>(&cjq_sq[tseq & 1][w][tok]) = make_float2(s0, s1);
          } else {
            if (tok < n) red_add_f32(args.sumsq + sl.route0 + tok, s0);
            if (tok + 1 < n) red_add_f32(args.sumsq + sl.route0 + tok + 1, s1);
          }
        }
      }
    }
    if (cjq_whole) {
      __syncwarp();
      int cjq_last = 0;
      if (lane == 0) cjq_last = te_last_arrival(tcnt + (tseq & 15)) ? 1 : 0;
      cjq_last = __shfl_sync(0xffffffffu, cjq_last, 0);
      if (cjq_last) {
        if (lane < n) {
          float cjq_tot = 0.f;
#pragma unroll
          for (int sw = 0; sw < NWARP; ++sw) cjq_tot += cjq_sq[tseq & 1][sw][lane];
          red_add_f32(args.sumsq + sl.route0 + lane, cjq_tot);
        }
        __syncwarp();
        if (lane == 0) {
          tcnt[tseq & 15] = 0;
          red_release_add(args.doneB + id.slot, NCONS);
        }
      }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneB + id.slot, 1);
    }
  }
}

// Slot prefixes, range sizes and this CTA's finalize share from S.cnt (one full warp).
__device__ __forceinline__ void plan_sched(Sched& S, const Args& args, int M, int warp, int lane) {
  const int chunk = args.plan_chunk;
  // All consumer warps plan disjoint experts from the published counts.
  // Each warp handles two experts at the normal sixteen-warp geometry.
  const int c = S.cnt[lane];
  const uint32_t numer = (uint32_t)(c + chunk - 1);
  const uint32_t quot = __umulhi(numer,args.plan_chunk_inv);
  const int nch = quot + (numer - quot * (uint32_t)chunk >= (uint32_t)chunk);
  const int incl_c = __reduce_add_sync(0xffffffffu, c);
  const int incl_n = __reduce_add_sync(0xffffffffu, nch);
  const bool longest = ((args.mode >> 3) & 1) != 0;
  for (int expert = warp; expert < NLOCAL; expert += NWARP) {
    const int ce = __shfl_sync(0xffffffffu, c, expert);
    const int ne = __shfl_sync(0xffffffffu, nch, expert);
    const int off = __reduce_add_sync(0xffffffffu, lane < expert ? c : 0);
    const bool before = longest ? (c > ce || (c == ce && lane < expert)) : lane < expert;
    const int pre_n = __reduce_add_sync(0xffffffffu, before ? nch : 0);
    if (lane == 0) { S.off[expert] = off; S.pn[expert] = pre_n; }
    for (int q = pre_n + lane; q < pre_n + ne && q < MAX_SLOTS; q += 32)
    S.se[q] = (uint32_t)expert | ((uint32_t)min(chunk, ce - (q - pre_n) * chunk) << 5)
    | ((uint32_t)(off + (q - pre_n) * chunk) << 12);
  }
  if (warp == 0 && lane == 0) {
    S.off[32] = incl_c; S.pn[32] = incl_n;
    const int nsl = incl_n, G = args.grid;
    S.nsl = nsl; S.chunk = chunk;
    int lg = KCH == 16 ? 4 : 5;
    if (nsl <= PART_SLOTS) {
      if (MOE_WIDE) while (lg > 2 && (long long)nsl * EXPERT_ITEMS < (long long)6 * G * (1 << lg)) --lg;
      if (args.plan_forced_log >= 0) lg = args.plan_forced_log;
    }
    const int rg=args.plan_geometry[lg][0];
    const int rgt=nsl <= PART_SLOTS ? args.plan_geometry[lg][1] : rg;
    const int wave_slots=args.plan_geometry[lg][5];
    S.ntail=nsl ? min(nsl,max(1,wave_slots)) : 0;
    S.rg=rg; S.ra=args.plan_geometry[lg][2]; S.rb=args.plan_geometry[lg][3];
    S.rgt=rgt; S.rbt=nsl <= PART_SLOTS ? args.plan_geometry[lg][4] : S.rb;
    S.tail_code = nsl * ITEMS_A + (nsl - S.ntail) * (RT_B * KCH);
    S.nranges = nsl ? nsl * S.ra + (nsl - S.ntail) * S.rb + S.ntail * S.rbt : 0;
  }
}
// local expert of route r (255: not local)
__device__ __forceinline__ uint8_t local_of(int id, int start) {
  const int l = (id - start) & 255;
  return (uint8_t)(l < NLOCAL ? l : 255);
}

// tiny-M build constants (see the MOE_TINY kernel)
constexpr int TROW = 4112;                // smem pitch of one token's 2048-element row (4096 B + 16 B)
constexpr int TROW_BYTES = 4096;
constexpr int TINY_MAXM = 8;
constexpr int STRIPS_A = 512, STRIPS_B = 256;   // 16-row strips per expert and phase
__global__ void __launch_bounds__(THREADS, MOE_WIDE ? 1 : 2) moe_stream_kernel(const __grid_constant__ Args args) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Sched S;
  __shared__ int fin_route[TOPK];
  __shared__ float fin_coef[TOPK];
  __shared__ int sync_flag;
  __shared__ volatile int tables_ready;
  __shared__ volatile int spec_pre, spec_bad, spec_skip;   // pre-phase done with S; ids_ready re-check; stages to skip
  __shared__ volatile int stage_code[MAX_STAGES];   // item code of each ring stage (-1: end of the stream)
  __shared__ unsigned te_cnt[16];   // per-range tile-end arrival counters

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int stages = args.stages, M = args.M, R = M * TOPK;
  const bool ids_early = MOE_OPTS && (args.mode & FLAG_IDS_EARLY) != 0;
  const bool prenorm = MOE_OPTS && (args.mode & FLAG_PRENORM) != 0;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  const uint32_t STAGE = (uint32_t)args.stage_bytes;
  const uint32_t sc0 = smem_u32(smem + stages * STAGE);                   // MOE_HELPER: expanded scale pairs per stage
  uint8_t* tab = smem + stages * STAGE + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : (MOE_HELPER ? stages * PAIR * SC_ITEM_BYTES : 0));   // route tables
  uint8_t* loc8 = tab;                                                    // [R] local expert id or 255
  int16_t* route_tok = reinterpret_cast<int16_t*>(tab + ((R + 15) & ~15));                 // [R] route -> token
  int16_t* tok_route = route_tok + ((R + 7) & ~7);                                          // [R] token*8+slot -> route
  uint64_t* bars = reinterpret_cast<uint64_t*>(tab + ((R + 15) & ~15) + 4 * ((R + 7) & ~7));
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + MAX_STAGES), ready0 = smem_u32(bars + 2 * MAX_STAGES);
  const uint32_t cfull0 = MOE_HELPER ? ready0 : full0;   // the consumers' "stage ready" barriers
  int* work = args.ticket + 1;
  int* xn_ready = args.ticket + 2;
  int* rows_rdy = args.ticket + 3;   // [MAX_SLOTS] gathered routes per slot (MOE_GATHER)

#if MOE_GATHER && MOE_TMA
  if (!ids_early && tid == 0) {   // warm L2 with this CTA's share of the token rows the gather will read
    for (int t = blockIdx.x; t < M; t += args.grid)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(args.x + (size_t)t * H), "r"((uint32_t)(H * 2)) : "memory");
  }
#endif
  // ---------------- prologue: counts, offsets, slot prefixes, range size, this CTA's finalize share
  // Finalize geometry has no dependency on the routing census or slot plan.
  if (tid == 32) {
    S.totF=M*4;
    if (args.plan_grid_inv) {
      const uint32_t lo=(uint32_t)blockIdx.x*(uint32_t)S.totF, hi=lo+S.totF;
      const uint32_t qlo=__umulhi(lo,args.plan_grid_inv), qhi=__umulhi(hi,args.plan_grid_inv);
      S.f_lo=qlo+(lo-qlo*(uint32_t)args.grid >= (uint32_t)args.grid);
      S.f_hi=qhi+(hi-qhi*(uint32_t)args.grid >= (uint32_t)args.grid);
    } else {
      S.f_lo=range_lo(blockIdx.x,S.totF,args.grid);
      S.f_hi=range_lo(blockIdx.x+1,S.totF,args.grid);
    }
  }
  if (tid < NLOCAL) S.cnt[tid] = 0;
  if (tid < 16) te_cnt[tid] = 0;
  if (tid == 0) {
    tables_ready = 0; spec_pre = 0; spec_bad = 0; spec_skip = -1;
    for (int s = 0; s < stages; ++s) {
      mbar_init(full0 + 8 * s, MOE_TMA ? 1u : 32u);
      mbar_init(empty0 + 8 * s, NWARP);
      mbar_init(ready0 + 8 * s, 1u);
    }
    fence_mbar_init();
  }
  __syncthreads();
  const int alter = (ids_early && (args.mode & FLAG_SPECTEST)) ? 1 : 0;
  for (int r = tid; r < R; r += THREADS) {
    const uint8_t l = local_of(__ldg(args.topk_ids + r) ^ alter, start);
    loc8[r] = l;
    if (l != 255) atomicAdd(&S.cnt[l], 1);
  }
  __syncthreads();
  if (warp < NWARP) plan_sched(S, args, M, warp, lane);
  __syncthreads();

  if (warp == NWARP) {  // ================= producer warp
    unsigned smp_issue; asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}" : "=r"(smp_issue));
    // Lean loop: one range at a time (its items are consecutive k chunks of one tile, so the weight source and
    // every token-row source just advance per item); ranges come from one atomic counter with the next grab
    // always in flight; phase-B readiness (the phase-A tiles kc0 .. kc0+rg-1 of the slot) is checked once per
    // range. Every stage carries its item code; the stream ends with a stage of code -1.
#if MOE_TMA
    const uint64_t pol = policy_evict_first();
#endif
    const bool skip_w = (args.mode & 2) != 0;
    int s = 0, rnd = 0;
    int nxt = 0;
    const int grab_k = ((args.mode >> 20) & 15) ? ((args.mode >> 20) & 15) : 2;    // MOE_GRAB_K (MO59: 2)
    const int hot_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;     // hot slots: >= this many n8 tiles (and >= 5)
    (void)hot_min;
    // runtime limit far above any counter value (a limit from S would be the speculative schedule's under ids_ready)
    const unsigned grab_lim = 0x00FFFFFFu | (unsigned)args.grid;
    const bool bitem = !(args.mode_hi & 4);   // phase-B readiness per item
    const int claim0 = ((args.mode >> 2) & 1) ? args.grid : 0;   // static first range: dynamic claims start at grid
    if (lane == 0) nxt = claim0 ? (int)blockIdx.x : atomicAdd(work, 1);
    int w_slot = -1, rdy_slot = -1, rows_slot = -1;
    Slot wsl{};
    uint32_t rdy_mask = 0;
    bool tabs = false;
    const __nv_bfloat16* xsrc = prenorm ? args.xn : args.x;
    int r_res = -1, i_res = 0;   // resume point after the pre-phase: range r_res from its item i_res
    if (ids_early || prenorm || MOE_GATHER) {
      // Pre-phase: token rows may only be read after griddepcontrol.wait (and, with the pre-norm, after every
      // token is normalized); before that, the weights of the first range's first stages go out with their rows
      // pending. Under ids_ready that range comes from a speculative schedule: if the consumers' re-check of the
      // routing after the wait rebuilds it, these stages get dummy rows, are skipped, and the range restarts.
      const int r0 = __shfl_sync(0xffffffffu, nxt, 0);
      if (lane == 0) nxt = claim0 + atomicAdd(work, 1);
      int k = 0, n0 = 0, rt0 = 0, kc0 = 0, route00 = 0, sl0 = 0;
      // plain gathered calls: the first range's rows come straight from x (no wait for the global gather)
      const bool pre_direct = MOE_SLOTROWS && MOE_TMA && !prenorm && !ids_early;
#if MOE_TMA
      if (r0 < S.nranges) {
        const int c0 = range_first_code(S, r0);
        const ItemId d0 = decode_code(S, c0);
        if (!d0.phase) {
          const Slot w0 = decode_slot(S, d0.slot);
          n0 = w0.n; rt0 = d0.rt; kc0 = d0.kc; route00 = w0.route0; sl0 = d0.slot;
          k = min(stages * PAIR, range_size(S, c0));   // items (a whole number of stages: ranges are even when paired)
          const uint8_t* ws0 = args.bank + ((size_t)w0.e * EXPERT_ITEMS + (size_t)d0.rt * KCH + d0.kc) * ITEM_BYTES;
          if (lane == 0) {
            for (int i = 0; i < k; ++i) {
              const int st = i / PAIR, sub = i % PAIR;
              if (sub == 0) {
                stage_code[st] = c0 + i;
                mbar_arrive_expect_tx(full0 + 8 * st, PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)(MOE_WG ? ((n0 + 7) & ~7) * RB
                : (MOE_WGHOT && ((n0 + 7) >> 3) >= 5 && ((n0 + 7) >> 3) >= hot_min) ? (int)WGH_BYTES : n0 * ((MOE_GATHER && !pre_direct) ? BROW : ROW_BYTES))));
              }
              if (!skip_w && (!COMPACT_PAIR || sub == 0))
              tma_load_1d_hint(smem_u32(smem + st * STAGE) + (COMPACT_PAIR ? 0 : sub * (STAGE / PAIR)), ws0 + (size_t)i * ITEM_BYTES,
              COMPACT_PAIR ? PAIR * ITEM_BYTES : ITEM_BYTES, full0 + 8 * st, pol);
            }
          }
          __syncwarp();
        }
      }
#endif
      __syncwarp();
      if (lane == 0) spec_pre = 1;   // done reading the speculative schedule (the consumers may now rebuild it)
      if (ids_early) griddep_wait();
      // the consumers' re-check of the routing (ids_ready) and the final route tables
      while (!tables_ready) __nanosleep(32);
      __threadfence_block();
      tabs = true;
      const bool bad = spec_bad != 0;
      // token rows published by every CTA: normalized tokens (pre-norm) or the gathered routes (MOE_GATHER)
      const int rows_target = MOE_GATHER ? S.off[NLOCAL] : (prenorm ? M : 0);
      if (rows_target > 0) {
        if (lane == 0) while (ld_acquire(xn_ready) < rows_target) __nanosleep(64);
        __syncwarp();
        (void)ld_acquire(xn_ready);
      }
      fence_proxy_async_global();
#if MOE_TMA
      if (k > 0) {
        const __nv_bfloat16* rs0 = bad ? nullptr : xsrc + (size_t)route_tok[route00 + min(lane, n0 - 1)] * H + kc0 * KCI;
        for (int i = 0; i < k; ++i) {
          const int st = i / PAIR, sub = i % PAIR;
          const uint32_t dst = smem_u32(smem + st * STAGE) + pair_row_off(sub, STAGE) + lane * LBROW;
          if (lane < n0 && (!COMPACT_PAIR || sub == 0))
          tma_load_1d(dst, bad ? (const void*)args.bank : (const void*)(rs0 + i * KCI), COMPACT_PAIR ? PAIR * ROW_BYTES : ROW_BYTES, full0 + 8 * st);
        }
      }
      (void)rt0;
#endif
      const int kst = k / PAIR;   // stages used by the pre-phase
      if (lane == 0) spec_skip = bad ? kst : 0;
      s = kst == stages ? 0 : kst;
      rnd = kst == stages ? 1 : 0;
      r_res = r0;
      i_res = bad ? 0 : k;
    }

#pragma unroll 1
    while (true) {
      int r, i0 = 0;
      bool grabbed = false;   // the next range is taken when grab_k items of this one are left to issue
      if (r_res >= 0) {
        r = r_res; i0 = i_res; r_res = -1;
        grabbed = true;       // the pre-phase already took the next range
        if (r >= S.nranges) break;
      } else {
        r = __shfl_sync(0xffffffffu, nxt, 0);
        if (r >= S.nranges) break;
      }
      const int code0 = range_first_code(S, r);
      const ItemId id = decode_code(S, code0);
      if (id.slot != w_slot) { wsl = decode_slot(S, id.slot); w_slot = id.slot; }
      const uint8_t* wsrc = args.bank + ((size_t)wsl.e * EXPERT_ITEMS + (id.phase ? ITEMS_A : 0) + (size_t)id.rt * KCH + id.kc) * ITEM_BYTES;
#if MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8
      // (v147, tune_moe v191) the range's first-stage weights need no token readiness: issue them before the
      // readiness checks; its rows complete the same full barrier after them
      if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
      const uint32_t early_sbase = smem_u32(smem + s * STAGE);
      if (smp_issue) {
        stage_code[s] = code0 + i0;
        mbar_arrive_expect_tx(full0 + 8 * s,
        PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));
        if (!skip_w) {
          if constexpr (COMPACT_PAIR)
          tma_load_1d_hint(early_sbase, wsrc + (size_t)i0 * ITEM_BYTES, PAIR * ITEM_BYTES, full0 + 8 * s, pol);
          else
          for (int sub = 0; sub < PAIR; ++sub)
          tma_load_1d_hint(early_sbase + sub * (STAGE / PAIR),
          wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
        }
      }
      __syncwarp();
#endif
#if MOE_TMA && MOE_GATHER && !MOE_WIDE && !MOE_OPTS && !MOE_W8
      // the gathered build too: the range's first-stage weights before the readiness checks, their bytes
      // expected without an arrive; the rows' arrive (with their bytes) completes the stage later
      const bool early_g = EARLYG && i0 < range_size(S, code0);
      if (early_g) {
        if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
        const uint32_t early_sb = smem_u32(smem + s * STAGE);
        if (lane == 0) {
          stage_code[s] = code0 + i0;
          if (!skip_w) {
            mbar_expect_tx(full0 + 8 * s, PAIR * (uint32_t)ITEM_BYTES);
            for (int sub = 0; sub < PAIR; ++sub)
            tma_load_1d_hint(early_sb + sub * (STAGE / PAIR), wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
          }
        }
        __syncwarp();
      }
#else
      const bool early_g = false;
#endif
      // are the range's token rows available? (phase A: route tables; phase B: the phase-A tiles it reads)
      bool direct = false;   // MOE_SLOTROWS: phase-A rows straight from x (slot not gathered yet)
      if (!id.phase) {
        while (!tabs) { tabs = tables_ready != 0; if (!tabs) __nanosleep(64); }
        __threadfence_block();
      } else {
        if (id.slot != rdy_slot) { rdy_slot = id.slot; rdy_mask = 0; }
        const int rs0 = range_size(S, code0);
        const uint32_t need = (rs0 == 32 ? 0xffffffffu : ((1u << rs0) - 1u)) << id.kc;
        if (!bitem && (rdy_mask & need) != need) {
          while (true) {
            const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
            rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
            if ((rdy_mask & need) == need) break;
            __nanosleep(128);
          }
          fence_proxy_async_global();
        }
      }
      const __nv_bfloat16* rsrc = xsrc;
      if (lane < wsl.n)
      rsrc = id.phase ? args.inter + (size_t)(wsl.route0 + lane) * I + id.kc * KCI
      : xsrc + (size_t)route_tok[wsl.route0 + lane] * H + id.kc * KCI;
      const size_t rstep = KCI;
      const uint32_t rbytes = (uint32_t)wsl.n * ROW_BYTES;
      const uint32_t tx = (skip_w ? 0u : (uint32_t)ITEM_BYTES) + rbytes;
      const int rs = range_size(S, code0);
      wsrc += (size_t)i0 * ITEM_BYTES;
      rsrc += i0 * rstep;
#pragma unroll 1
      for (int i = i0; i < rs; i += PAIR) {
        if (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) { if (lane == 0) nxt = claim0 + atom_grab(work, grab_lim); grabbed = true; }
        const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0);   // (v147, v156)
        if (rnd > 0 && !issued_early) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
        const uint32_t sbase = smem_u32(smem + s * STAGE);
        if (smp_issue && !issued_early) stage_code[s] = code0 + i;
#if MOE_TMA
        if (smp_issue && early_g && i == i0) mbar_arrive_expect_tx(full0 + 8 * s, PAIR * (tx - (skip_w ? 0u : (uint32_t)ITEM_BYTES)));   // the rows only
        if (smp_issue && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0)) {   // the first stage went out early
          mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);
          if (!skip_w) {
            if constexpr (COMPACT_PAIR)
            tma_load_1d_hint(sbase, wsrc, PAIR * ITEM_BYTES, full0 + 8 * s, pol);
            else
            for (int sub = 0; sub < PAIR; ++sub)
            tma_load_1d_hint(sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
          }
        }
        __syncwarp();
        if (bitem && id.phase) {   // this item's phase-A tiles (k chunks kc + i, + PAIR - 1)
          const uint32_t nb = ((1u << PAIR) - 1u) << (id.kc + i);
          if ((rdy_mask & nb) != nb) {
            while (true) {
              const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
              rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
              if ((rdy_mask & nb) == nb) break;
              __nanosleep(32);
            }
            fence_proxy_async_global();
          }
        }
#pragma unroll
        for (int sub = 0; sub < PAIR; ++sub) {
          if (lane < wsl.n && (!COMPACT_PAIR || sub == 0)) tma_load_1d(sbase + pair_row_off(sub, STAGE) + lane * LBROW, rsrc + sub * rstep, COMPACT_PAIR ? PAIR * ROW_BYTES : ROW_BYTES, full0 + 8 * s);
        }
#else
        if (!skip_w)
        for (int c = lane; c < ITEM_BYTES / 16; c += 32) cp_async16(sbase + c * 16, wsrc + c * 16);

        for (int base = 0; base < wsl.n * 16; base += 32) {   // 16-byte pieces; row rr's source lives in lane rr
          const int q = base + lane, rr = min(q >> 4, wsl.n - 1);
          const __nv_bfloat16* rrow = reinterpret_cast<const __nv_bfloat16*>(
          __shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(rsrc), rr));
          if (q < wsl.n * 16) cp_async16(sbase + ITEM_BYTES + rr * BROW + (q & 15) * 16, rrow + (q & 15) * 8);
        }
        __syncwarp();
        __threadfence_block();
        cp_async_mbar_arrive_noinc(full0 + 8 * s);
#endif
        wsrc += (size_t)PAIR * ITEM_BYTES;
        rsrc += PAIR * rstep;
        if (++s == stages) { s = 0; ++rnd; }
      }
    }
    // end of the stream
    if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
    if (lane == 0) stage_code[s] = -1;
    __syncwarp();
#if MOE_TMA
    if (lane == 0) mbar_arrive(full0 + 8 * s);
#else
    __threadfence_block();
    mbar_arrive(full0 + 8 * s);
#endif
#if MOE_HELPER
  } else if (warp == NWARP + 1) {  // ================= scale helper warp
    // Each stage, in ring order: wait for its data, expand every item's 2048 E4M3 scale bytes ([warp][row group]
    // [k step][g, g+8]) into the bf16 pairs {S_g, S_g8} * 2^(SCALE_K - 126) the consumers multiply by, and
    // release the stage to them (ready barrier). The end-of-stream stage (code -1) is passed on unchanged.
    int s = 0;
    uint32_t ph = 0;
    const uint32_t smem0 = smem_u32(smem);
#pragma unroll 1
    while (true) {
      mbar_wait(full0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code >= 0) {
#pragma unroll
        for (int sub = 0; sub < PAIR; ++sub) {
          const uint32_t src = smem0 + s * STAGE + sub * (COMPACT_PAIR ? ITEM_BYTES : STAGE / PAIR) + ITEM_CODE_BYTES;
          const uint32_t dst = sc0 + (s * PAIR + sub) * SC_ITEM_BYTES;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int grp = q * 32 + lane;              // (warp, row group): 16 scale bytes -> 8 pairs
            const uint4 b = lds128_a(src + grp * 16);
#if MF_DUP
            uint32_t f[16];
#pragma unroll
            for (int j=0; j<16; ++j) f[j] = prmt(word_of(b,j>>2),0u,0x4040u+(j&3)*0x0101u)*16u+SCALE_BASE2;
#pragma unroll
            for (int q=0; q<4; ++q)
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst+grp*64+q*16),"r"(f[q*4]),"r"(f[q*4+1]),"r"(f[q*4+2]),"r"(f[q*4+3]) : "memory");
#else
            uint32_t o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = prmt(word_of(b, j >> 1), 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32 + 16), "r"(o[4]), "r"(o[5]), "r"(o[6]), "r"(o[7]) : "memory");
#endif
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(ready0 + 8 * s);
      if (code < 0) break;
      if (++s == stages) { s = 0; ph ^= 1; }
    }
#endif
  } else {              // ================= consumer warps
    // route tables (deterministic: expert-major, token-major inside an expert)
    auto build_tables = [&]() {
      for (int r = tid; r < R; r += NWARP * 32) tok_route[r] = -1;
      consumer_bar();
      for (int e = warp; e < NLOCAL; e += NWARP) {
        if (S.cnt[e] == 0) continue;
        int base = S.off[e];
        for (int r0 = 0; r0 < R; r0 += 32) {
          const int r = r0 + lane;
          const bool hit = r < R && loc8[r] == e;
          const uint32_t bal = __ballot_sync(0xffffffffu, hit);
          if (hit) {
            const int pos = base + __popc(bal & ((1u << lane) - 1u));
            route_tok[pos] = (int16_t)(r / TOPK);
            tok_route[r] = (int16_t)pos;
          }
          base += __popc(bal);
        }
      }
      consumer_bar();
    };
    build_tables();
    if (ids_early) {
      // ids_ready: the routing was read before griddepcontrol.wait. Re-read it now (L2, not the read-only path
      // that may hold the early copy); if any route changed, rebuild counts, schedule and tables. Every CTA ends
      // up with the schedule of the final routing; producers skip and redo stages issued from a stale one.
      griddep_wait();
      const int start2 = args.local_start_dev ? __ldcg(args.local_start_dev) : args.local_start;
      bool diff = false;
      for (int r = tid; r < R; r += NWARP * 32) diff |= local_of(__ldcg(args.topk_ids + r), start2) != loc8[r];
      if (diff) spec_bad = 1;
      consumer_bar();
      if (spec_bad) {
        while (!spec_pre) __nanosleep(32);   // the producer's pre-phase still reads the speculative schedule
        __threadfence_block();
        if (tid < NLOCAL) S.cnt[tid] = 0;
        consumer_bar();
        for (int r = tid; r < R; r += NWARP * 32) {
          const uint8_t l = local_of(__ldcg(args.topk_ids + r), start2);
          loc8[r] = l;
          if (l != 255) atomicAdd(&S.cnt[l], 1);
        }
        consumer_bar();
        if (warp < NWARP) plan_sched(S, args, M, warp, lane);
        consumer_bar();
        build_tables();
      }
    }
    if (tid == 0) { __threadfence_block(); tables_ready = 1; }
    if (prenorm) {   // pre-expert RMSNorm of tokens blockIdx.x, + grid, ...: xn = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w))
      __shared__ float pn_red[NWARP];
      int done = 0;
      for (int tk = blockIdx.x; tk < M; tk += args.grid) {
        uint4 vv[SPW];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          vv[h] = *reinterpret_cast<const uint4*>(args.x + (size_t)tk * H + (tid + h * NWARP * 32) * 8);
          const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
#pragma unroll
          for (int q = 0; q < 4; ++q) { const float2 a = __bfloat1622float2(xv2[q]); ss += a.x * a.x + a.y * a.y; }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) pn_red[warp] = ss;
        consumer_bar();
        float tot = 0.f;
#pragma unroll
        for (int q = 0; q < NWARP; ++q) tot += pn_red[q];
        const float rr = rsqrtf(tot * (1.0f / H) + args.pre_eps);
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          const int vt = tid + h * NWARP * 32;
          const uint4 wv = *reinterpret_cast<const uint4*>(args.pre_w + vt * 8);
          const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
          const __nv_bfloat162* wv2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
          uint4 o;
          __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 a = __bfloat1622float2(xv2[q]), wf = __bfloat1622float2(wv2[q]);
            o2[q] = __floats2bfloat162_rn(a.x * rr * (1.f + wf.x), a.y * rr * (1.f + wf.y));
          }
          *reinterpret_cast<uint4*>(args.xn + (size_t)tk * H + vt * 8) = o;
        }
        consumer_bar();
        ++done;
      }
      if (done) {
        fence_proxy_async_global();   // xn is read by TMA (async proxy) in other CTAs
        consumer_bar();
        if (tid == 0) { red_release_add(xn_ready, done); }
      }
    }

    const int w = warp;
    float acc[NTMAX][4];
#pragma unroll
    for (int a = 0; a < NTMAX; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = 0.f;
    int s = 0;
    uint32_t ph = 0;
    if (ids_early || prenorm || MOE_GATHER) {   // stages the producer issued from a stale schedule: consume without work
      while (spec_skip < 0) __nanosleep(32);
      const int sk = spec_skip;
      for (int i = 0; i < sk; ++i) {
        mbar_wait(cfull0 + 8 * s, ph);
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * s);
        if (++s == stages) { s = 0; ph ^= 1; }
      }
    }
    const LaneOff lo_off = lane_offsets(w, lane);
    const int wg_nt_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;   // MOE_WG_NT: wgmma for slots of >= this many n8 tiles
    const uint32_t smem0 = smem_u32(smem);
    // One range at a time: its items are consecutive stages of one tile, and the warp's partial is flushed at
    // the range end, before waiting on any later stage (a later phase-B stage may depend on this very tile).
    int cur_slot = -1, NT = 1, te_seq = 0;   // this warp's range count (tile-end counter index)
    Slot sl{};
#pragma unroll 1
    while (true) {
      mbar_wait(cfull0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code < 0) break;
      const ItemId id = decode_code(S, code);
      if (id.slot != cur_slot) { sl = decode_slot(S, id.slot); cur_slot = id.slot; NT = (sl.n + 7) >> 3; }
      const int rs = range_size(S, code);
      const int got = rs - (code & (rs - 1));
      if (NT == 1) {
        run_range<1>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
        tile_end_s2<1>(args, id, sl, got, w, lane, acc, te_cnt, te_seq);
      } else {
        run_range<2>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
        tile_end_s2<2>(args, id, sl, got, w, lane, acc, te_cnt, te_seq);
      }
      ++te_seq;
#pragma unroll
      for (int a = 0; a < NTMAX; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) acc[a][b] = 0.f;
    }

    // ---------------- finalize items (token, 1024 columns): all coefficients first, then the y rows
    {
      // the ring's first 2 KB are idle once every consumer warp is out of the stream
      int* fin_r = reinterpret_cast<int*>(smem);
      float* fin_c = reinterpret_cast<float*>(smem + FIN_MAX * TOPK * sizeof(int));
      const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;
      const int nf = row_hi - row_lo;
      if (nf > 0) {
        consumer_bar();
#pragma unroll 1
        for (int p = tid; p < nf * TOPK; p += NWARP * 32) {
          const int tok = row_lo + p / TOPK, k = p % TOPK;
          const int r = tok_route[tok * TOPK + k];
          float coef = 0.f;
          if (r >= 0) {
            const int lo = (int)loc8[tok * TOPK + k];
            const uint32_t rel = (uint32_t)(r - S.off[lo]);
            const uint32_t q = __umulhi(rel, args.plan_chunk_inv);
            const int slot = S.pn[lo] + (int)(q + (rel - q * (uint32_t)S.chunk >= (uint32_t)S.chunk));
            while (ld_acquire(args.doneB + slot) < DONE_B) { __nanosleep(16); }
            coef = __ldg(args.topk_w + tok * TOPK + k) * rsqrtf(__ldcg(args.sumsq + r) * (1.0f / H) + POST_NORM_EPS);
          }
          fin_r[p] = r;
          fin_c[p] = coef;
        }
      }
    }
  }
  __syncthreads();
  if (tid < NWARP * 32) {
    int* fin_r = reinterpret_cast<int*>(smem);
    float* fin_c = reinterpret_cast<float*>(smem + FIN_MAX * TOPK * sizeof(int));
    const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;
    const int nf = row_hi - row_lo;
#pragma unroll 1
    for (int i = 0; i < nf; ++i) {
      const int row = row_lo + i;
      float accum[8] = {};
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint4 values[4];
        int r_idx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r_idx[j] = fin_r[i * TOPK + half * 4 + j];
          values[j] = r_idx[j] >= 0 ? __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(args.ybuf) + (size_t)r_idx[j] * H) + tid) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (r_idx[j] < 0) continue;
          const float coeff = fin_c[i * TOPK + half * 4 + j];
          const unsigned* packed = reinterpret_cast<const unsigned*>(&values[j]);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(packed + p));
            accum[2 * p] += coeff * value.x; accum[2 * p + 1] += coeff * value.y;
          }
        }
      }
      uint4 result;
      unsigned* packed = reinterpret_cast<unsigned*>(&result);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const __nv_bfloat162 value = __floats2bfloat162_rn(accum[2 * p], accum[2 * p + 1]);
        packed[p] = *reinterpret_cast<const unsigned*>(&value);
      }
      *reinterpret_cast<uint4*>(args.out + (size_t)row * H + tid * 8) = result;
    }
  } else {
    constexpr int CLEAN_THREADS = THREADS - NWARP * 32;
    const int ctid = tid - NWARP * 32;
    if (ctid == 0) {
      const int os2_old = atom_add_acq_rel(args.ticket, 1);
      sync_flag = (os2_old == args.grid - 1);
    }
    if constexpr (CLEAN_THREADS == 32) {
      __syncwarp();
    } else {
      asm volatile("bar.sync 13, 64;" ::: "memory");
    }
    if (sync_flag) {
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = ctid; i < S.nsl * (RT_A / 4); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.doneA)[i] = zero4;
      for (int i = ctid; i < S.nsl; i += CLEAN_THREADS) args.doneB[i] = 0;
      for (int i = ctid; i < (R >> 2); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.sumsq)[i] = zero4;
      if (ctid == 0) { *work = 0; *xn_ready = 0; *args.ticket = 0; }
    }
  }
}

// ---------------------------------------------------------------- host
static size_t tables_bytes(int R) {
  return (size_t)((R + 15) & ~15) + 4 * (size_t)((R + 7) & ~7) + 3 * MAX_STAGES * sizeof(uint64_t);
}
static size_t stream_smem_bytes(int nmax, int stages, int R) {
  return (size_t)stages * PAIR * (ITEM_BYTES + (size_t)nmax * RB + (MOE_HELPER ? SC_ITEM_BYTES : 0)) + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : 0) + tables_bytes(R);
}

int64_t moe_init() {
  int dev = 0, limit = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  return limit;
}
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return (int64_t)stream_smem_bytes((int)nmax, (int)stages, (int)R); }
int64_t moe_occupancy(int64_t smem) {
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_stream_kernel, THREADS, (size_t)smem));
  return n;
}
int64_t moe_static_smem() {
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
  return (int64_t)attr.sharedSizeBytes;
}
int64_t moe_sm_count() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  return n;
}
int64_t moe_smem_per_sm() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  return n;
}

void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  TORCH_CHECK(stages >= 1 && stages <= MAX_STAGES, "stages must be in 1..8");
  TORCH_CHECK(nmax >= 8 && nmax <= CHUNK && nmax % 8 == 0, "nmax must be 8..CHUNK, a multiple of 8");
  TORCH_CHECK(!(MOE_WIDE && WIDE_MFL && !MOE_WG) || ((int)nmax * RB - SC_ITEM_BYTES >= 32 * BROW && (((mode >> 4) & 15) == 0 || ((mode >> 4) & 15) <= 5)),
  "v154 wide scale scratch: needs nmax >= 48 and wgmma for every slot of >= 5 n8 tiles (MOE_WG_NT <= 5)");
  TORCH_CHECK(!MOE_WIDE || MOE_GATHER, "the wide build needs the gathered rows");
  Args a;
  a.bank = bank.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.gs2 = gs2.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.topk_ids = topk_ids.data_ptr<int>();
  a.topk_w = topk_w.data_ptr<float>();
  a.local_start_dev = local_start_dev.has_value() ? local_start_dev->data_ptr<int>() : nullptr;
  a.local_start = (int)local_start;
  a.M = (int)x.size(0);
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.ybuf = ybuf.data_ptr<float>();
  a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.part = part.data_ptr<float>();
  a.part_cnt = part_cnt.data_ptr<int>();
  a.doneA = doneA.data_ptr<int>();
  a.doneB = doneB.data_ptr<int>();
  a.sumsq = sumsq.data_ptr<float>();
  a.ticket = ticket.data_ptr<int>();
  a.stages = (int)stages;
  a.grid = (int)grid;
  a.stage_bytes = MOE_TINY ? ITEM_BYTES + (int)nmax * TROW : PAIR * (ITEM_BYTES + (int)nmax * RB);
  a.mode = (int)mode;
  a.mode_hi = (int)(mode >> 32);
  a.plan_chunk = (int)nmax;
  a.plan_chunk_inv = (uint32_t)((1ull << 32) / (uint32_t)nmax);
  a.plan_grid_inv = grid > 1 && grid <= 524287 ? (uint32_t)((1ull << 32) / (uint32_t)grid) : 0;
  const int pf = (a.mode >> 8) & 255;
  a.plan_forced_log = -1;
  for (int lg=0; lg<6; ++lg)
  if (pf == (1 << lg) && pf >= PAIR && pf <= KCH) a.plan_forced_log=lg;
  const int pd = (a.mode >> 24) & 7;
  const int pdiv = pd >= 6 ? 16 : pd == 5 ? 8 : pd == 4 ? 4 : pd >= 2 ? 2 : pd == 1 ? 1 : 4;
  const int pts = (a.mode >> 27) & 7;
  const int ptk = pts ? pts : (MOE_WIDE ? 1 : 2);
  for (int lg=0; lg<6; ++lg) {
    const int rg=1 << lg, rgt=std::min(rg,std::max(2,rg/pdiv));
    a.plan_geometry[lg][0]=rg; a.plan_geometry[lg][1]=rgt;
    a.plan_geometry[lg][2]=ITEMS_A/rg; a.plan_geometry[lg][3]=(RT_B*KCH)/rg;
    a.plan_geometry[lg][4]=(RT_B*KCH)/rgt;
    a.plan_geometry[lg][5]=(int)(((long long)ptk*grid*rg/2+RT_B*KCH-1)/(RT_B*KCH));
  }
  a.pre_w = pre_w.has_value() ? reinterpret_cast<const __nv_bfloat16*>(pre_w->data_ptr()) : nullptr;
  a.xn = xn.has_value() ? reinterpret_cast<__nv_bfloat16*>(xn->data_ptr()) : nullptr;
  a.pre_eps = (float)pre_eps;
  a.rcap = 0;
  TORCH_CHECK(!(a.mode & FLAG_PRENORM) || (a.pre_w && a.xn), "pre-norm needs its weight and output buffer");
  TORCH_CHECK(ticket.numel() >= 3 + (MOE_GATHER ? MAX_SLOTS : 0), "ticket buffer too small");
  TORCH_CHECK(MOE_OPTS || !(a.mode & (FLAG_PDL | FLAG_IDS_EARLY | FLAG_PRENORM)), "layer options need the MOE_OPTS build");
  // the ring holds nmax token rows per stage; an (expert, chunk) slot has up to min(M, CHUNK) tokens
  // (v98: slots chunk an expert's routes by nmax; any nmax works while the slot count fits MAX_SLOTS)
  TORCH_CHECK(32 + (a.M * TOPK + nmax - 1) / nmax <= MAX_SLOTS, "nmax too small for this many routes (MAX_SLOTS)");
  TORCH_CHECK(part.numel() >= (int64_t)PART_TILES * NCONS * PART_FLOATS && part_cnt.numel() >= PART_TILES * NCONS, "part buffers too small");
  TORCH_CHECK(doneA.numel() >= MAX_SLOTS * RT_A && doneB.numel() >= MAX_SLOTS && ticket.numel() >= 2, "counter buffers too small");
  TORCH_CHECK(a.M <= 1024, "at most 1024 tokens per launch");
  TORCH_CHECK((a.M * 4 + grid - 1) / grid <= FIN_MAX, "finalize share per CTA above FIN_MAX");
  TORCH_CHECK(sumsq.numel() >= a.M * TOPK, "sumsq too small");
  const size_t smem = stream_smem_bytes((int)nmax, (int)stages, a.M * TOPK);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.mode & FLAG_PDL) {   // programmatic dependent launch: may start while the preceding kernel finishes
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_stream_kernel, a));
  } else {
    moe_stream_kernel<<<(unsigned)grid, THREADS, smem, stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace moe

int64_t moe_init() { return moe::moe_init(); }
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return moe::moe_smem_bytes(nmax, stages, R); }
int64_t moe_occupancy(int64_t smem) { return moe::moe_occupancy(smem); }
int64_t moe_static_smem() { return moe::moe_static_smem(); }
int64_t moe_sm_count() { return moe::moe_sm_count(); }
int64_t moe_smem_per_sm() { return moe::moe_smem_per_sm(); }
void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  moe::moe_stream(bank, gs13, gs2, x, topk_ids, topk_w, local_start_dev, local_start, inter, ybuf, norm_w, out,
  part, part_cnt, doneA, doneB, sumsq, ticket, nmax, stages, grid, mode, pre_w, xn, pre_eps);
}
'''[1:],
    'tu03_gather_m33_63.cu': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// TU 3 (`tu03_gather_m33_63.cu`): Gathered persistent TMA ring engine for 33 <= M <= 63
// (and universal exact 8-bit scale fallback when `s31_exact` is false).
//   - Uses `bank['bank']` (full 8-bit lossless E4M3 scale bytes + `_PAIR_BITS` layout).
//   - Compiled with `--ftz=false --prec-div=false -DMOE_GATHER=1` -> 72 regs, 0 spills.
#include "torch_cuda_shim.cuh"
#include "moe_ptx_primitives.cuh"
#include "moe_dequant_primitives.cuh"

namespace moe {

using namespace moe_ptx;
using moe_dequant::M0;
using moe_dequant::SCALE_BASE2;
#define MOE_RELAXED_FLUSH 0
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t spair, uint32_t* a) {
  moe_dequant::dequant8_pairbits(w, spair, a);
}

constexpr int H = 4096, I = 4096, NLOCAL = 32, TOPK = 8;
constexpr int ITEM_CODE_BYTES = 16384, ITEM_BYTES = 18432;
constexpr int KCH = 32, RT_A = 32, RT_B = 16, ITEMS_A = 1024, EXPERT_ITEMS = 1536;
constexpr int KCI = 128;
constexpr int NCONS = 16;                 // 16-row slices of an item (one per consumer warp unless MOE_W8)
constexpr int NWARP = MOE_W8 ? 8 : 16;    // consumer warps
constexpr int SPW = NCONS / NWARP;        // slices per consumer warp

#define MF_SCALE 1
#define MF_HOT_MIN 5   // the wide path uses hot (wgmma) slots of >= 5 n8 tiles
#define MF_BOX 64
#define MF_GK 2
// 0 production helper; 1 consumer warp expands row-scale pairs; 2 warp expands replicated factors;
// 3 helper expands replicated factors. Unchanged tiny and WGMMA builds retain their existing scale path.

#define EARLYG 0   // early first-stage weights in the gathered build
#define WIDE_MFL 1   // wide build: consumer warps expand their row-scale pairs once per item
#define MF_SM ((((MOE_PAIR && !MOE_GATHER && !MOE_WIDE) || (MOE_WIDE && WIDE_MFL && MOE_TMA)) && !MOE_WG && !MOE_W8 && !MOE_TINY) ? MF_SCALE : 0)   // (v154: wide only with wgmma hot slots, i.e. rows of mma.sync items < 33)
#define MF_LOCAL (MF_SM == 1 || MF_SM == 2)
#define MF_DUP (MF_SM == 2 || MF_SM == 3)

#define MOE_HELPER (!MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_WIDE && !MF_LOCAL)   // scale helper warp (warp NWARP + 1)
#define MOE_SLOTROWS (MOE_GATHER && !MOE_WIDE)   // per-slot readiness of the gathered rows
#define HOTSW 1   // hot-slot rows by 128-byte-swizzled 3D tensor copies (2 x 64 rows x 128 B per item)
constexpr int SC_ITEM_BYTES = MF_DUP ? 8192 : 4096;       // MOE_HELPER: an item's bf16 scale pairs [warp][row group][k step] (1024 words)
constexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER) * 32;
constexpr int NTMAX = MOE_WIDE ? 8 : 4;   // n8 token tiles per warp
constexpr int CHUNK = 8 * NTMAX;          // tokens per (expert, chunk) slot
constexpr int BROW = 272;                 // smem stride of a token row (256 B + 16 B pad)
constexpr int RPITCH = BROW / 2;
constexpr int PAIR = MOE_PAIR ? 2 : 1;
constexpr int RB = MOE_WG ? 256 : BROW;   // shared-memory bytes per token row of a stage
// MOE_WG token rows in global memory: slot sl's region holds 32 k-chunk blocks of 16 KB; block kc is
// [16 k8 groups][npad tokens][8] bf16 (npad = the slot's n rounded up to 8), so one item's rows are one copy of
// npad * 256 bytes that wgmma reads with LBO = npad * 16 B (next k8 group) and SBO = 128 B (next 8 tokens).
__host__ __device__ __forceinline__ size_t wg_row_off(int sl, int kc, int g, int t, int npad) {
  return ((size_t)sl * 32 + kc) * 8192 + ((size_t)g * npad + t) * 8;
}    // items per ring stage          // 136: elements per row in the gathered [k chunk][route][RPITCH] blocks
constexpr int ROW_BYTES = 256;            // one token row of one item: 128 bf16
constexpr int MAX_STAGES = 8;
constexpr int DONE_A = NCONS * RT_A;      // warp-tiles per (expert, chunk) in phase A: 512
constexpr int DONE_B = NCONS * RT_B;      // 256
constexpr int PART_FLOATS = CHUNK * 16;   // one warp's partial tile: CHUNK tokens x 16 rows

constexpr float POST_NORM_EPS = 1e-8f;

#define MOE_WGHOT_HOST (MOE_WIDE && !MOE_WG)          // Args carries the hot-slot tensor maps (host + device)
#define MOE_WGHOT (MOE_WGHOT_HOST && MOE_TMA)          // device: hot slots of the wide build through RS-wgmma
constexpr int WGH_BOX = 64;                            // tokens per hot-slot B block (fixed box; rows >= n are ignored)
constexpr uint32_t WGH_BYTES = 16u * WGH_BOX * 16u;    // [16 k8 groups][64 tokens][8 bf16] = 16 KB

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ void frag_step(const uint4& c0, const uint4& c1, const uint4& sc, int j, uint32_t* a) {
  const uint32_t sw = word_of(sc, j >> 1);
  const uint32_t sp = prmt(sw, 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;   // {S_g, S_g8}
  dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);
}

// Per-lane shared-memory offsets inside a stage, fixed for the whole kernel.
struct LaneOff {
  uint32_t code, scale, lb1, lb4, lb2, rawscale, rawsc;
};
__device__ __forceinline__ LaneOff lane_offsets(int w, int lane) {
  LaneOff o;
  o.code = (uint32_t)(((w * 2) * 32 + lane) * 16);
#if MOE_HELPER || MF_LOCAL
  o.scale = (uint32_t)((w * 8 + (lane >> 2)) * (MF_DUP ? 64 : 32));   // into the item's expanded scale pairs
#else
  o.scale = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);
#endif
  o.lb1 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + (lane >> 3) * 16);                            // x4 = 1 n-tile x 2 steps
  o.lb4 = (uint32_t)(ITEM_BYTES + ((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);   // x4 = 2 n-tiles x 1 step
  o.lb2 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + ((lane >> 3) & 1) * 16);                      // x2 = 1 n-tile x 1 step
  o.rawscale = ITEM_CODE_BYTES + w * 128 + lane * 4;
  o.rawsc = (uint32_t)(ITEM_CODE_BYTES + w * 128 + (lane >> 2) * 16);   // raw scale bytes (frag_step paths)
  return o;
}

// One item (256 rows x 128 K) for warp w's 16 rows x NT n8 token tiles. st: the stage's shared address
// (weight item at +0, token row n at + ITEM_BYTES + n * BROW, 128 bf16 each).
template <int NT>
__device__ __forceinline__ void compute_item(uint32_t st, uint32_t sct, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint32_t lb1 = st + o.lb1, lb4 = st + o.lb4, lb2 = st + o.lb2;
  uint32_t bq[4];
  {
    const uint4 cw = lds128_a(st + o.code + 0);
    const uint4 sw = lds128_a(sct + o.scale + 0);
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        ldmatrix_x4(lb1 + 0, bq[0], bq[1], bq[2], bq[3]);
        b[0][0] = bq[0]; b[0][1] = bq[1];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 0, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 0, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 0), word_of(sw, 0), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        b[0][0] = bq[2]; b[0][1] = bq[3];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 32, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 32, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 1), word_of(sw, 1), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        ldmatrix_x4(lb1 + 64, bq[0], bq[1], bq[2], bq[3]);
        b[0][0] = bq[0]; b[0][1] = bq[1];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 64, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 64, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 2), word_of(sw, 2), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        b[0][0] = bq[2]; b[0][1] = bq[3];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 96, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 96, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 3), word_of(sw, 3), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
  }
  {
    const uint4 cw = lds128_a(st + o.code + 512);
    const uint4 sw = lds128_a(sct + o.scale + 16);
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        ldmatrix_x4(lb1 + 128, bq[0], bq[1], bq[2], bq[3]);
        b[0][0] = bq[0]; b[0][1] = bq[1];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 128, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 128, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 0), word_of(sw, 0), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        b[0][0] = bq[2]; b[0][1] = bq[3];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 160, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 160, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 1), word_of(sw, 1), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        ldmatrix_x4(lb1 + 192, bq[0], bq[1], bq[2], bq[3]);
        b[0][0] = bq[0]; b[0][1] = bq[1];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 192, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 192, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 2), word_of(sw, 2), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
    {
      uint32_t b[NTMAX][2];
      if constexpr (NT == 1) {
        b[0][0] = bq[2]; b[0][1] = bq[3];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + 224, b[2*np][0], b[2*np][1], b[2*np+1][0], b[2*np+1][1]);
        if constexpr (NT & 1) ldmatrix_x2(lb2 + (NT-1) * 8 * BROW + 224, b[NT-1][0], b[NT-1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, 3), word_of(sw, 3), a);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
  }
}
// Consume `count` ring stages (consecutive items of one tile) into acc; NT = 0: wait/release only (diagnostic).
template <int NT>
__device__ __forceinline__ void run_items(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, uint32_t empty0, const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    mbar_wait(full0 + 8 * s, ph);
    if (NT > 0) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, 0u, o, acc);
    fence_proxy_async_smem();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
    if (++s == stages) { s = 0; ph ^= 1; }
  }
}

// ---------------------------------------------------------------- persistent streaming kernel
struct Args {
  const uint8_t* bank;           // [32][1536][ITEM_BYTES]
  const float* gs13;             // [32] global scale * 2^(126 - SCALE_K)
  const float* gs2;              // [32]
  const __nv_bfloat16* x;        // [M][H]
  const int* topk_ids;           // [M][8]
  const float* topk_w;           // [M][8]
  const int* local_start_dev;    // optional 0-d int32
  int local_start;
  int M;
  __nv_bfloat16* inter;          // [M*8][I]   expert-major routes
  float* ybuf;                   // [M*8][H]
  const __nv_bfloat16* norm_w;   // [H] post-norm weight (bf16; applied as 1 + w)
  __nv_bfloat16* out;            // [M][H]
  float* part;                   // [PART_TILES][NCONS][PART_FLOATS] fp32 partial tiles by global tile id (zero when idle)
  int* part_cnt;                 // [PART_TILES][NCONS] items accumulated so far per (tile, warp)
  int* doneA;                    // [MAX_SLOTS * 32] warps done per phase-A tile (slot * 32 + row tile); target NCONS
  int* doneB;                    // [MAX_SLOTS] phase-B warp-tiles done per slot; target DONE_B
  float* sumsq;                  // [M*8] sum of y^2 per route (zero when idle)
  int* ticket;                   // [0]: exit ticket, [1]: work counter (ranges handed out)
  const __nv_bfloat16* pre_w;    // optional pre-expert RMSNorm weight [H] (applied as 1 + w)
  __nv_bfloat16* xn;             // [M][H] normalized tokens (pre-norm only); MOE_GATHER: [KCH][rcap][RPITCH] x per route
  int rcap;                      // MOE_GATHER: route capacity of the gathered blocks (inter and xn)
  float pre_eps;
  int stages, grid, stage_bytes, mode;
  int plan_chunk, plan_forced_log;
  uint32_t plan_chunk_inv, plan_grid_inv;
  // Shape-only geometry for each power-of-two range width. No routed data.
  int plan_geometry[6][6]; // rg,rgt,ra,rb,rbt,tail-wave slots
  int mode_hi;                   // mode bits 32..63: bit 0 = no per-CTA done release (MOE_CREL=0)
};
// mode bits: 0-7 diagnostics (1 no MMA work, 2 no weight TMA), 8-15 range-size override, 16 PDL launch,
// 17 routing inputs ready before griddepcontrol.wait, 18 pre-expert RMSNorm.
constexpr int FLAG_PDL = 1 << 16, FLAG_IDS_EARLY = 1 << 17, FLAG_PRENORM = 1 << 18;
constexpr int FLAG_SPECTEST = 1 << 19;   // test only: the routing read before the wait is altered (id ^ 1), so the re-check must rebuild

constexpr int PART_SLOTS = 48;   // partial tiles exist only when ranges are shorter than a tile
constexpr int PART_TILES = PART_SLOTS * 48;       // (<= PART_SLOTS slots); same buffer size in both builds
constexpr int MAX_SLOTS = 320;          // 32 + 1024 * 8 / 32 slots for a 1024-token launch
constexpr int FIN_MAX = 32;              // finalize items per CTA: ceil(1024 tokens * 4 / 132 CTAs) = 32

struct Sched {
  int cnt[NLOCAL];        // tokens per local expert
  int off[NLOCAL + 1];    // exclusive prefix (expert-major route index base)
  int pn[NLOCAL + 1];     // prefix of chunks per expert: slot -> (expert, chunk)
  int nsl;                // slots
  int chunk;              // tokens per slot: the ring's nmax (any routing, even an expert hit twice by a token, fits a stage)
  int rg, ra, rb;         // items per range (divides 32), ranges per phase-A slot, per phase-B slot
  int rgt, rbt;           // tail (the phase-B blocks of the last ntail slots): items per range, ranges per slot
  int ntail;              // slots in the tail
  int tail_code;          // first item code of the tail
  int nranges;            // nsl * ra + (nsl - 1) * rb + rbt
  int totF, f_lo, f_hi;   // finalize items (token, 1024 columns): this CTA's static share
  uint8_t se[MAX_SLOTS];  // slot -> local expert
};

__device__ __forceinline__ int range_lo(int j, int total, int grid) { return (int)(((long long)j * total) / grid); }

struct Slot { int e, c, n, route0; };
__device__ __forceinline__ Slot decode_slot(const Sched& S, int slot) {
  Slot r;
  const int e = S.se[slot];
  r.e = e;
  r.c = slot - S.pn[e];
  r.n = min(S.chunk, S.cnt[e] - r.c * S.chunk);
  r.route0 = S.off[e] + r.c * S.chunk;
  return r;
}

// slot of route r (expert-major routes; slots chunk an expert's routes by S.chunk)
__device__ __forceinline__ int slot_of_route(const Sched& S, int r) {
  int lo = 0, hi = NLOCAL - 1;   // expert e: off[e] <= r < off[e + 1]
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.off[mid] <= r) lo = mid; else hi = mid - 1; }
  return S.pn[lo] + (r - S.off[lo]) / S.chunk;
}

// Range r of the work list [A(0) .. A(n-1)] [B(0) .. B(n-1)] -> its first item code. Item codes: phase A item
// x (slot * 1024 + row tile * 32 + k chunk) is x; phase B item x is nsl * 1024 + x. Phase-A ranges run tile by
// tile; phase-B ranges run in k-chunk groups (k chunks [g rg, (g+1) rg) of row tiles 0..15, then group g+1), so
// a phase-B range reads inter columns of phase-A tiles that finished long before (B item kc needs A tile kc).
// The last slot's phase-B block (the tail of the list) uses shorter ranges (rgt), so slow CTAs finish sooner.
__device__ __forceinline__ int range_first_code(const Sched& S, int r) {
  const int n = S.nsl, na = n * S.ra;
  if (r < na) {
    const int slot = r / S.ra, off = r - slot * S.ra;
    return slot * ITEMS_A + off * S.rg;
  }
  const int q = r - na, nbm = (n - S.ntail) * S.rb;
  if (q < nbm) {
    const int slot = q / S.rb, off = q - slot * S.rb;
    const int kg = off / RT_B, rt = off - kg * RT_B;
    return n * ITEMS_A + slot * (RT_B * KCH) + rt * KCH + kg * S.rg;
  }
  const int o0 = q - nbm, ts = o0 / S.rbt, off = o0 - ts * S.rbt, kg = off / RT_B, rt = off - kg * RT_B;
  return S.tail_code + ts * (RT_B * KCH) + rt * KCH + kg * S.rgt;
}
__device__ __forceinline__ int range_size(const Sched& S, int code) { return code >= S.tail_code ? S.rgt : S.rg; }

struct ItemId { int phase, slot, rt, kc, gid; };
__device__ __forceinline__ ItemId decode_code(const Sched& S, int code) {
  ItemId d;
  const int TA = S.nsl * ITEMS_A;
  d.phase = code >= TA;
  const int x = d.phase ? code - TA : code;
  const int tile = x >> 5;
  d.kc = x & 31;
  d.slot = d.phase ? (tile >> 4) : (tile >> 5);
  d.rt = d.phase ? (tile & 15) : (tile & 31);
  d.gid = d.phase ? S.nsl * RT_A + tile : tile;
  return d;
}

#if MOE_WG || MOE_WGHOT
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
// K-major B with 128-byte swizzle: rows of 64 bf16 (128 B), 8-row groups 1024 B apart (SBO), LBO unused (1)
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// hot-slot rows: [2 k halves][64 tokens][64 k] swizzled; k16 step j at + (j / 4) * 8 KB + (j % 4) * 32 B
__device__ __forceinline__ uint32_t sw128_off(int j) { return (uint32_t)((j >> 2) * 8192 + (j & 3) * 32); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint64_t db);
template <> __device__ __forceinline__ void wg_mma<8>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<24>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<40>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<48>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<56>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<64>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
// One item for warpgroup (warp w >> 2): 8 k steps of RS-wgmma m64n(8 NT)k16; A double-buffered in registers (the
// k step before must have read its A before it is overwritten), every wgmma done before the stage is released.
// mma.sync on the wgmma row layout ([16 k8 groups][NT*8 tokens][8]): every ldmatrix row is 16 contiguous bytes
// of one token's k8 group, 8 consecutive tokens = 128 contiguous bytes (no bank conflicts).
template <int NT>
__device__ __forceinline__ void compute_item_wgl(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4], int lane) {
  constexpr uint32_t NP = NT * 8, GS = NP * 16;   // tokens per block, bytes per k8 group
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES;
  const uint32_t b1 = rows + ((uint32_t)(lane >> 3) * NP + (lane & 7)) * 16;
  const uint32_t b4 = rows + ((uint32_t)((lane >> 3) & 1) * NP + (lane >> 4) * 8 + (lane & 7)) * 16;
  const uint32_t b2 = rows + ((uint32_t)((lane >> 3) & 1) * NP + (NT - 1) * 8 + (lane & 7)) * 16;
  uint32_t bq[4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t b[NTMAX][2];
    if (NT == 1) {
      if ((j & 1) == 0) ldmatrix_x4(b1 + 2 * j * GS, bq[0], bq[1], bq[2], bq[3]);
      b[0][0] = bq[(j & 1) * 2];
      b[0][1] = bq[(j & 1) * 2 + 1];
    } else {
#pragma unroll
      for (int np = 0; np < NT / 2; ++np)
      ldmatrix_x4(b4 + 2 * j * GS + np * 256, b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);
      if (NT & 1) ldmatrix_x2(b2 + 2 * j * GS, b[NT - 1][0], b[NT - 1][1]);
    }
    uint32_t a[4];
    frag_step(c0, c1, sc, j, a);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
  }
}

template <int NT>
__device__ __forceinline__ void compute_item_wg(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES, lbo = NT * 8 * 16;
  uint32_t a[2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    frag_step(c0, c1, sc, j, a[j & 1]);
    wg_fence();
    wg_mma<NT * 8>(&acc[0][0], a[j & 1], wg_desc(rows + 2 * j * lbo, lbo, 128));
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}
// grouped consumer for a hot-slot range of the wide build (fixed 64-token block: LBO = 1024 B)
__device__ __forceinline__ uint64_t wgx_desc_add(uint64_t d, uint32_t off16) {
  return ((d >> 32) << 32) | (uint64_t)((uint32_t)d + off16);
}
template <int NT>
__device__ __forceinline__ void run_range_wgh(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
  constexpr int GK = 2;
  constexpr uint32_t lbo = WGH_BOX * 16;
  uint32_t A[2][GK][4];
#pragma unroll 1
  for (int i = 0; i < count; i += PAIR) {
    mbar_wait(full0 + 8 * s, ph);
#pragma unroll
    for (int h = 0; h < PAIR; ++h) {
      const uint32_t st = smem0 + s * STAGE + h * (STAGE / PAIR);
      const uint32_t rows = st + ITEM_BYTES;
      const uint64_t d0 = HOTSW ? wg_desc_sw128(rows) : wg_desc(rows, lbo, 128);
      const uint4 c0 = lds128_a(st + o.code), c1 = lds128_a(st + o.code + 512), sc = lds128_a(st + o.rawsc);
#pragma unroll
      for (int g = 0; g < 8 / GK; ++g) {
#pragma unroll
        for (int q = 0; q < GK; ++q) frag_step(c0, c1, sc, GK * g + q, A[g & 1][q]);
        wg_fence();
#pragma unroll
        for (int q = 0; q < GK; ++q) wg_mma<NT * 8>(&acc[0][0], A[g & 1][q], wgx_desc_add(d0, (HOTSW ? sw128_off(GK * g + q) : 2 * (GK * g + q) * lbo) >> 4));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(full0 + 8 * s + 8 * MAX_STAGES);   // the wide build has no helper: empty = full + MAX_STAGES
    if (++s == stages) { s = 0; ph ^= 1u; }
  }
}
// a hot-slot item of the wide build: the same, on the fixed 64-token block (LBO = 64 x 16 B)
template <int NT>
__device__ __forceinline__ void compute_item_wgh(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.rawsc);
  const uint32_t rows = st + ITEM_BYTES, lbo = WGH_BOX * 16;
  uint32_t a[2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    frag_step(c0, c1, sc, j, a[j & 1]);
    wg_fence();
    wg_mma<NT * 8>(&acc[0][0], a[j & 1], HOTSW ? wg_desc_sw128(rows + sw128_off(j)) : wg_desc(rows + 2 * j * lbo, lbo, 128));
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}
#endif

// Consume the `count` consecutive stages of one range (NT = 0: wait / release only, diagnostic). No proxy fence on
// release: every shared-memory read of the stage has completed (its registers were consumed) before the arrive.
template <int NT>
__device__ __forceinline__ void run_range(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t sc0, uint32_t full0, uint32_t empty0, const LaneOff& o, int lane,
float (&acc)[NTMAX][4], int wg_nt_min = 1) {
#if MOE_WGHOT
  if constexpr (NT >= MF_HOT_MIN) {
    if (NT >= wg_nt_min) { run_range_wgh<NT>(count, s, ph, stages, STAGE, smem0, full0, o, lane, acc); return; }
  }
#endif
#pragma unroll 1
  for (int i = 0; i < count; i += PAIR) {   // count items = count / PAIR stages
    mbar_wait(full0 + 8 * s, ph);
    if (NT > 0) {
#if MOE_WGHOT
      if (NT >= MF_HOT_MIN && NT >= wg_nt_min) {   // hot slot: canonical rows, RS-wgmma
        compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE, o, acc);
        if (PAIR == 2) compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE + STAGE / 2, o, acc);
      } else
#endif
      {
        // wide build: each item's expanded scale pairs in the last 4 KB of its own row space (rows < 49 there)
        compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, (MF_LOCAL ? (MOE_WIDE ? smem0 + s * STAGE + STAGE / PAIR - SC_ITEM_BYTES : sc0) : sc0 + s * (PAIR * SC_ITEM_BYTES)), o, acc);
        if (PAIR == 2) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE + STAGE / 2, (MF_LOCAL ? (MOE_WIDE ? smem0 + s * STAGE + STAGE - SC_ITEM_BYTES : sc0) : sc0 + s * (PAIR * SC_ITEM_BYTES) + SC_ITEM_BYTES), o, acc);
      }
    }
    __syncwarp();
    // the empty barrier sits at a fixed offset from the consumers' wait barrier (bars: full, empty, ready)
    if (lane == 0) mbar_arrive(full0 + 8 * s + (MOE_HELPER ? -8 * MAX_STAGES : 8 * MAX_STAGES));
    if (++s == stages) { s = 0; ph ^= 1; }
  }
}

// Consume consecutive stages whose item codes are code0, code0 + 1, ... (at most maxn: the rest of the tile);
// the first stage's full barrier has already been waited on. Returns the number of items consumed.
template <int NT>
__device__ __forceinline__ int run_dyn(int code0, int maxn, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, uint32_t empty0, const volatile int* stage_code,
const LaneOff& o, int lane, float (&acc)[NTMAX][4]) {
  int i = 0;
#pragma unroll 1
  while (true) {
    if (NT > 0) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE, 0u, o, acc);
    fence_proxy_async_smem();
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * s);
    if (++s == stages) { s = 0; ph ^= 1; }
    if (++i == maxn) break;
    mbar_wait(full0 + 8 * s, ph);
    if (stage_code[s] != code0 + i) break;
  }
  return i;
}

__device__ __forceinline__ __nv_bfloat16 os6_swiglu_bf16(float gt, float up) {
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gt));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
  return __float2bfloat16_rn((gt * inv) * up);
}

// End of this warp's accumulation for tile `id` (items accumulated: `items`, 32 = the whole tile): partial
// tiles go through the global slot of the tile and the warp completing the count runs the epilogue.
__device__ __forceinline__ void tile_end(const Args& args, const ItemId& id, const Slot& sl, int NT, int items,
int w, int lane, float (&acc)[NTMAX][4]) {
  const int g = lane >> 2, t = lane & 3, n = sl.n;
  if (items != KCH) {
    const int pslot = id.gid * NCONS + w;
    float* pp = args.part + (size_t)pslot * PART_FLOATS;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { red_add_f32(pp + tok * 16 + g, acc[nt][0]); red_add_f32(pp + tok * 16 + g + 8, acc[nt][2]); }
        if (tok + 1 < n) { red_add_f32(pp + (tok + 1) * 16 + g, acc[nt][1]); red_add_f32(pp + (tok + 1) * 16 + g + 8, acc[nt][3]); }
      }
    }
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old + items != KCH) return;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { acc[nt][0] = atomicExch(pp + tok * 16 + g, 0.f); acc[nt][2] = atomicExch(pp + tok * 16 + g + 8, 0.f); }
        if (tok + 1 < n) { acc[nt][1] = atomicExch(pp + (tok + 1) * 16 + g, 0.f); acc[nt][3] = atomicExch(pp + (tok + 1) * 16 + g + 8, 0.f); }
      }
    }
    if (lane == 0) args.part_cnt[pslot] = 0;
  }
  if (id.phase == 0) {
    const float gsv = args.gs13[sl.e];
    const int col = id.rt * 128 + w * 8 + g;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          args.inter[((size_t)id.rt * args.rcap + sl.route0 + tok) * RPITCH + (col & 127)] = os6_swiglu_bf16(acc[nt][0] * gsv, acc[nt][2] * gsv);
        }
        if (tok + 1 < n) {
          args.inter[((size_t)id.rt * args.rcap + sl.route0 + tok + 1) * RPITCH + (col & 127)] = os6_swiglu_bf16(acc[nt][1] * gsv, acc[nt][3] * gsv);
        }
      }
    }
    fence_proxy_async_global();   // inter is read by TMA (async proxy) in phase B
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {   // one release per CTA, by a rotating warp
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneA + id.slot * RT_A + id.rt, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);
    }
  } else {
    const float gsv = args.gs2[sl.e];
    const int h0 = id.rt * 256 + w * 16 + g, h1 = h0 + 8;
    const float gf0 = gsv * (1.f + __bfloat162float(args.norm_w[h0]));
    const float gf1 = gsv * (1.f + __bfloat162float(args.norm_w[h1]));
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        const float y00 = acc[nt][0] * gf0, y01 = acc[nt][1] * gf0, y10 = acc[nt][2] * gf1, y11 = acc[nt][3] * gf1;
        __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(args.ybuf) + (size_t)(sl.route0 + tok) * H + h0;
        if (tok < n) { yr[0] = __float2bfloat16_rn(y00); yr[8] = __float2bfloat16_rn(y10); }
        if (tok + 1 < n) { yr[H] = __float2bfloat16_rn(y01); yr[H + 8] = __float2bfloat16_rn(y11); }
        float s0 = tok < n ? y00 * y00 + y10 * y10 : 0.f;
        float s1 = tok + 1 < n ? y01 * y01 + y11 * y11 : 0.f;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);
          if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);
        }
      }
    }
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {   // one release per CTA, by a rotating warp
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneB + id.slot, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneB + id.slot, 1);
    }
  }
}

// Slot prefixes, range sizes and this CTA's finalize share from S.cnt (one full warp).
__device__ __forceinline__ void plan_sched(Sched& S, const Args& args, int M, int warp, int lane) {
  const int chunk = args.plan_chunk;
  // All consumer warps plan disjoint experts from the published counts.
  // Each warp handles two experts at the normal sixteen-warp geometry.
  const int c = S.cnt[lane];
  const uint32_t numer = (uint32_t)(c + chunk - 1);
  const uint32_t quot = __umulhi(numer,args.plan_chunk_inv);
  const int nch = quot + (numer - quot * (uint32_t)chunk >= (uint32_t)chunk);
  const int incl_c = __reduce_add_sync(0xffffffffu, c);
  const int incl_n = __reduce_add_sync(0xffffffffu, nch);
  const bool longest = ((args.mode >> 3) & 1) != 0;
  for (int expert = warp; expert < NLOCAL; expert += NWARP) {
    const int ce = __shfl_sync(0xffffffffu, c, expert);
    const int ne = __shfl_sync(0xffffffffu, nch, expert);
    const int off = __reduce_add_sync(0xffffffffu, lane < expert ? c : 0);
    const bool before = longest ? (c > ce || (c == ce && lane < expert)) : lane < expert;
    const int pre_n = __reduce_add_sync(0xffffffffu, before ? nch : 0);
    if (lane == 0) { S.off[expert] = off; S.pn[expert] = pre_n; }
    for (int q = pre_n + lane; q < pre_n + ne && q < MAX_SLOTS; q += 32)
    S.se[q] = (uint8_t)expert;
  }
  if (warp == 0 && lane == 0) {
    S.off[32] = incl_c; S.pn[32] = incl_n;
    const int nsl = incl_n, G = args.grid;
    S.nsl = nsl; S.chunk = chunk;
    int lg = KCH == 16 ? 4 : 5;
    if (nsl <= PART_SLOTS) {
      if (MOE_WIDE) while (lg > 2 && (long long)nsl * EXPERT_ITEMS < (long long)6 * G * (1 << lg)) --lg;
      if (args.plan_forced_log >= 0) lg = args.plan_forced_log;
    }
    const int rg=args.plan_geometry[lg][0];
    const int rgt=nsl <= PART_SLOTS ? args.plan_geometry[lg][1] : rg;
    const int wave_slots=args.plan_geometry[lg][5];
    S.ntail=nsl ? min(nsl,max(1,wave_slots)) : 0;
    S.rg=rg; S.ra=args.plan_geometry[lg][2]; S.rb=args.plan_geometry[lg][3];
    S.rgt=rgt; S.rbt=nsl <= PART_SLOTS ? args.plan_geometry[lg][4] : S.rb;
    S.tail_code = nsl * ITEMS_A + (nsl - S.ntail) * (RT_B * KCH);
    S.nranges = nsl ? nsl * S.ra + (nsl - S.ntail) * S.rb + S.ntail * S.rbt : 0;
  }
}
// local expert of route r (255: not local)
__device__ __forceinline__ uint8_t local_of(int id, int start) {
  const int l = (id - start) & 255;
  return (uint8_t)(l < NLOCAL ? l : 255);
}

// tiny-M build constants (see the MOE_TINY kernel)
constexpr int TROW = 4112;                // smem pitch of one token's 2048-element row (4096 B + 16 B)
constexpr int TROW_BYTES = 4096;
constexpr int TINY_MAXM = 8;
constexpr int STRIPS_A = 512, STRIPS_B = 256;   // 16-row strips per expert and phase
__global__ void __launch_bounds__(THREADS, 1) moe_stream_kernel(const __grid_constant__ Args args) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Sched S;
  __shared__ int fin_route[TOPK];
  __shared__ float fin_coef[TOPK];
  __shared__ int sync_flag;
  __shared__ volatile int tables_ready;
  __shared__ volatile int spec_pre, spec_bad, spec_skip;   // pre-phase done with S; ids_ready re-check; stages to skip
  __shared__ volatile int stage_code[MAX_STAGES];   // item code of each ring stage (-1: end of the stream)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int stages = args.stages, M = args.M, R = M * TOPK;
  const bool ids_early = MOE_OPTS && (args.mode & FLAG_IDS_EARLY) != 0;
  const bool prenorm = MOE_OPTS && (args.mode & FLAG_PRENORM) != 0;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  const uint32_t STAGE = (uint32_t)args.stage_bytes;
  const uint32_t sc0 = smem_u32(smem + stages * STAGE);                   // MOE_HELPER: expanded scale pairs per stage
  uint8_t* tab = smem + stages * STAGE + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : (MOE_HELPER ? stages * PAIR * SC_ITEM_BYTES : 0));   // route tables
  uint8_t* loc8 = tab;                                                    // [R] local expert id or 255
  int16_t* route_tok = reinterpret_cast<int16_t*>(tab + ((R + 15) & ~15));                 // [R] route -> token
  int16_t* tok_route = route_tok + ((R + 7) & ~7);                                          // [R] token*8+slot -> route
  uint64_t* bars = reinterpret_cast<uint64_t*>(tab + ((R + 15) & ~15) + 4 * ((R + 7) & ~7));
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + MAX_STAGES), ready0 = smem_u32(bars + 2 * MAX_STAGES);
  const uint32_t cfull0 = MOE_HELPER ? ready0 : full0;   // the consumers' "stage ready" barriers
  int* work = args.ticket + 1;
  int* xn_ready = args.ticket + 2;
  int* rows_rdy = args.ticket + 3;   // [MAX_SLOTS] gathered routes per slot (MOE_GATHER)

#if MOE_GATHER && MOE_TMA
  if (!ids_early && tid == 0) {   // warm L2 with this CTA's share of the token rows the gather will read
    for (int t = blockIdx.x; t < M; t += args.grid)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(args.x + (size_t)t * H), "r"((uint32_t)(H * 2)) : "memory");
  }
#endif
  // ---------------- prologue: counts, offsets, slot prefixes, range size, this CTA's finalize share
  // Finalize geometry has no dependency on the routing census or slot plan.
  if (tid == 32) {
    S.totF=M*4;
    if (args.plan_grid_inv) {
      const uint32_t lo=(uint32_t)blockIdx.x*(uint32_t)S.totF, hi=lo+S.totF;
      const uint32_t qlo=__umulhi(lo,args.plan_grid_inv), qhi=__umulhi(hi,args.plan_grid_inv);
      S.f_lo=qlo+(lo-qlo*(uint32_t)args.grid >= (uint32_t)args.grid);
      S.f_hi=qhi+(hi-qhi*(uint32_t)args.grid >= (uint32_t)args.grid);
    } else {
      S.f_lo=range_lo(blockIdx.x,S.totF,args.grid);
      S.f_hi=range_lo(blockIdx.x+1,S.totF,args.grid);
    }
  }
  if (tid < NLOCAL) S.cnt[tid] = 0;
  if (tid == 0) {
    tables_ready = 0; spec_pre = 0; spec_bad = 0; spec_skip = -1;
    for (int s = 0; s < stages; ++s) {
      mbar_init(full0 + 8 * s, MOE_TMA ? 1u : 32u);
      mbar_init(empty0 + 8 * s, NWARP);
      mbar_init(ready0 + 8 * s, 1u);
    }
    fence_mbar_init();
  }
  __syncthreads();
  const int alter = (ids_early && (args.mode & FLAG_SPECTEST)) ? 1 : 0;
  for (int r = tid; r < R; r += THREADS) {
    const uint8_t l = local_of(__ldg(args.topk_ids + r) ^ alter, start);
    loc8[r] = l;
    if (l != 255) atomicAdd(&S.cnt[l], 1);
  }
  __syncthreads();
  if (warp < NWARP) plan_sched(S, args, M, warp, lane);
  __syncthreads();

  if (warp == NWARP) {  // ================= producer warp
    // Lean loop: one range at a time (its items are consecutive k chunks of one tile, so the weight source and
    // every token-row source just advance per item); ranges come from one atomic counter with the next grab
    // always in flight; phase-B readiness (the phase-A tiles kc0 .. kc0+rg-1 of the slot) is checked once per
    // range. Every stage carries its item code; the stream ends with a stage of code -1.
#if MOE_TMA
    const uint64_t pol = policy_evict_first();
#endif
    const bool skip_w = (args.mode & 2) != 0;
    int s = 0, rnd = 0;
    int nxt = 0;
    const int grab_k = ((args.mode >> 20) & 15) ? ((args.mode >> 20) & 15) : 2;    // MOE_GRAB_K (MO59: 2)
    const int hot_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;     // hot slots: >= this many n8 tiles (and >= 5)
    (void)hot_min;
    // runtime limit far above any counter value (a limit from S would be the speculative schedule's under ids_ready)
    const unsigned grab_lim = 0x00FFFFFFu | (unsigned)args.grid;
    const bool bitem = !(args.mode_hi & 4);   // phase-B readiness per item
    const int claim0 = ((args.mode >> 2) & 1) ? args.grid : 0;   // static first range: dynamic claims start at grid
    if (lane == 0) nxt = claim0 ? (int)blockIdx.x : atomicAdd(work, 1);
    int w_slot = -1, rdy_slot = -1, rows_slot = -1;
    Slot wsl{};
    uint32_t rdy_mask = 0;
    bool tabs = false;
    const __nv_bfloat16* xsrc = prenorm ? args.xn : args.x;
    int r_res = -1, i_res = 0;   // resume point after the pre-phase: range r_res from its item i_res
    if (ids_early || prenorm || MOE_GATHER) {
      // Pre-phase: token rows may only be read after griddepcontrol.wait (and, with the pre-norm, after every
      // token is normalized); before that, the weights of the first range's first stages go out with their rows
      // pending. Under ids_ready that range comes from a speculative schedule: if the consumers' re-check of the
      // routing after the wait rebuilds it, these stages get dummy rows, are skipped, and the range restarts.
      const int r0 = __shfl_sync(0xffffffffu, nxt, 0);
      if (lane == 0) nxt = claim0 + atomicAdd(work, 1);
      int k = 0, n0 = 0, rt0 = 0, kc0 = 0, route00 = 0, sl0 = 0;
      // plain gathered calls: the first range's rows come straight from x (no wait for the global gather)
      const bool pre_direct = MOE_SLOTROWS && MOE_TMA && !prenorm && !ids_early;
#if MOE_TMA
      if (r0 < S.nranges) {
        const int c0 = range_first_code(S, r0);
        const ItemId d0 = decode_code(S, c0);
        if (!d0.phase) {
          const Slot w0 = decode_slot(S, d0.slot);
          n0 = w0.n; rt0 = d0.rt; kc0 = d0.kc; route00 = w0.route0; sl0 = d0.slot;
          k = min(stages * PAIR, range_size(S, c0));   // items (a whole number of stages: ranges are even when paired)
          const uint8_t* ws0 = args.bank + ((size_t)w0.e * EXPERT_ITEMS + (size_t)d0.rt * KCH + d0.kc) * ITEM_BYTES;
          if (lane == 0) {
            for (int i = 0; i < k; ++i) {
              const int st = i / PAIR, sub = i % PAIR;
              if (sub == 0) {
                stage_code[st] = c0 + i;
                mbar_arrive_expect_tx(full0 + 8 * st, PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)(MOE_WG ? ((n0 + 7) & ~7) * RB
                : (MOE_WGHOT && ((n0 + 7) >> 3) >= 5 && ((n0 + 7) >> 3) >= hot_min) ? (int)WGH_BYTES : n0 * ((MOE_GATHER && !pre_direct) ? BROW : ROW_BYTES))));
              }
              if (!skip_w) tma_load_1d_hint(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR), ws0 + (size_t)i * ITEM_BYTES,
              ITEM_BYTES, full0 + 8 * st, pol);
            }
          }
          __syncwarp();
        }
      }
#endif
      __syncwarp();
      if (lane == 0) spec_pre = 1;   // done reading the speculative schedule (the consumers may now rebuild it)
      if (ids_early) griddep_wait();
      // the consumers' re-check of the routing (ids_ready) and the final route tables
      while (!tables_ready) __nanosleep(32);
      __threadfence_block();
      tabs = true;
      const bool bad = spec_bad != 0;
      // token rows published by every CTA: normalized tokens (pre-norm) or the gathered routes (MOE_GATHER)
      if (k > 0 && !bad && !pre_direct) {   // the first range's slot (phase A): its gathered rows (a stale speculative
        // schedule (bad) gets dummy rows: its sl0 / n0 need not exist in the final one)
        if (lane == 0) while (ld_acquire(rows_rdy + sl0) < n0) __nanosleep(64);
        __syncwarp();
      }
      fence_proxy_async_global();
#if MOE_TMA
      if (k > 0) {
        for (int i = 0; i < k; ++i) {
          const int st = i / PAIR, sub = i % PAIR;
          if (pre_direct) {   // token rows straight from x
            if (lane < n0)
            tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES + lane * BROW,
            args.x + (size_t)route_tok[route00 + lane] * H + (kc0 + i) * KCI, ROW_BYTES, full0 + 8 * st);
          } else {
            const __nv_bfloat16* g0 = args.xn + ((size_t)(kc0 + i) * args.rcap + route00) * RPITCH;
#if MOE_WGHOT
            if (((n0 + 7) >> 3) >= 5 && ((n0 + 7) >> 3) >= hot_min) {   // hot slot: canonical rows
              if (lane == 0) {
                if (bad) tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES, args.bank, WGH_BYTES, full0 + 8 * st);
                else if (HOTSW) {   // two 8 KB halves, 128-byte rows, swizzled
                  tma_load_3d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES, &args.tm_x, 0, route00, kc0 + i, full0 + 8 * st);
                  tma_load_3d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES + 8192, &args.tm_x, 64, route00, kc0 + i, full0 + 8 * st);
                }
                else tma_load_4d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES, &args.tm_x, 0, route00, 0, kc0 + i, full0 + 8 * st);
              }
            } else
#endif
            if (lane == 0) tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES,
            bad ? (const void*)args.bank : (const void*)g0, (uint32_t)n0 * BROW, full0 + 8 * st);
          }
        }
      }
      (void)rt0;
#endif
      const int kst = k / PAIR;   // stages used by the pre-phase
      if (lane == 0) spec_skip = bad ? kst : 0;
      s = kst == stages ? 0 : kst;
      rnd = kst == stages ? 1 : 0;
      r_res = r0;
      i_res = bad ? 0 : k;
    }

#pragma unroll 1
    while (true) {
      int r, i0 = 0;
      bool grabbed = false;   // the next range is taken when grab_k items of this one are left to issue
      if (r_res >= 0) {
        r = r_res; i0 = i_res; r_res = -1;
        grabbed = true;       // the pre-phase already took the next range
        if (r >= S.nranges) break;
      } else {
        r = __shfl_sync(0xffffffffu, nxt, 0);
        if (r >= S.nranges) break;
      }
      const int code0 = range_first_code(S, r);
      const ItemId id = decode_code(S, code0);
      if (id.slot != w_slot) { wsl = decode_slot(S, id.slot); w_slot = id.slot; }
      const uint8_t* wsrc = args.bank + ((size_t)wsl.e * EXPERT_ITEMS + (id.phase ? ITEMS_A : 0) + (size_t)id.rt * KCH + id.kc) * ITEM_BYTES;
#if MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8
      // (v147, tune_moe v191) the range's first-stage weights need no token readiness: issue them before the
      // readiness checks; its rows complete the same full barrier after them
      if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
      const uint32_t early_sbase = smem_u32(smem + s * STAGE);
      if (lane == 0) {
        stage_code[s] = code0 + i0;
        mbar_arrive_expect_tx(full0 + 8 * s,
        PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)wsl.n * ROW_BYTES));
        if (!skip_w)
        for (int sub = 0; sub < PAIR; ++sub)
        tma_load_1d_hint(early_sbase + sub * (STAGE / PAIR),
        wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
      }
      __syncwarp();
#endif
#if MOE_TMA && MOE_GATHER && !MOE_WIDE && !MOE_OPTS && !MOE_W8
      // the gathered build too: the range's first-stage weights before the readiness checks, their bytes
      // expected without an arrive; the rows' arrive (with their bytes) completes the stage later
      const bool early_g = EARLYG && i0 < range_size(S, code0);
      if (early_g) {
        if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
        const uint32_t early_sb = smem_u32(smem + s * STAGE);
        if (lane == 0) {
          stage_code[s] = code0 + i0;
          if (!skip_w) {
            mbar_expect_tx(full0 + 8 * s, PAIR * (uint32_t)ITEM_BYTES);
            for (int sub = 0; sub < PAIR; ++sub)
            tma_load_1d_hint(early_sb + sub * (STAGE / PAIR), wsrc + (size_t)(i0 + sub) * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
          }
        }
        __syncwarp();
      }
#else
      const bool early_g = false;
#endif
      // are the range's token rows available? (phase A: route tables; phase B: the phase-A tiles it reads)
      bool direct = false;   // MOE_SLOTROWS: phase-A rows straight from x (slot not gathered yet)
      if (!id.phase) {
        while (!tabs) { tabs = tables_ready != 0; if (!tabs) __nanosleep(64); }
        __threadfence_block();
        if (id.slot != rows_slot) {   // this slot's gathered rows (TMA, no pre-norm: else straight from x for now)
          if (MOE_TMA && !prenorm) {
            int v = 0;
            if (lane == 0) v = ld_acquire(rows_rdy + id.slot);
            if (__shfl_sync(0xffffffffu, v, 0) >= wsl.n) { fence_proxy_async_global(); rows_slot = id.slot; }
            else direct = true;
          } else {
            if (lane == 0) while (ld_acquire(rows_rdy + id.slot) < wsl.n) __nanosleep(64);
            __syncwarp();
            fence_proxy_async_global();
            rows_slot = id.slot;
          }
        }
      } else {
        if (id.slot != rdy_slot) { rdy_slot = id.slot; rdy_mask = 0; }
        const int rs0 = range_size(S, code0);
        const uint32_t need = (rs0 == 32 ? 0xffffffffu : ((1u << rs0) - 1u)) << id.kc;
        if (!bitem && (rdy_mask & need) != need) {
          while (true) {
            const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
            rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
            if ((rdy_mask & need) == need) break;
            __nanosleep(128);
          }
          fence_proxy_async_global();
        }
      }
      // the range's token rows: n consecutive padded rows of block kc (one bulk copy per item)
      const __nv_bfloat16* rsrc = (id.phase ? args.inter : args.xn) + ((size_t)id.kc * args.rcap + wsl.route0) * RPITCH;
      size_t rstep = (size_t)args.rcap * RPITCH;
      uint32_t rbytes = (uint32_t)wsl.n * BROW;
      if (direct) {   // one 256-byte row per lane < n (n <= 32 in this build)
        rsrc = args.x + (size_t)route_tok[wsl.route0 + min(lane, wsl.n - 1)] * H + id.kc * KCI;
        rstep = KCI;
        rbytes = (uint32_t)wsl.n * ROW_BYTES;
      }
#if MOE_WGHOT
      const bool hot = ((wsl.n + 7) >> 3) >= 5 && ((wsl.n + 7) >> 3) >= hot_min;   // canonical rows via the tensor map
      if (hot) rbytes = WGH_BYTES;
#endif
      const uint32_t tx = (skip_w ? 0u : (uint32_t)ITEM_BYTES) + rbytes;
      const int rs = range_size(S, code0);
      wsrc += (size_t)i0 * ITEM_BYTES;
      rsrc += i0 * rstep;
#pragma unroll 1
      for (int i = i0; i < rs; i += PAIR) {
        if (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) { if (lane == 0) nxt = claim0 + atom_grab(work, grab_lim); grabbed = true; }
        if (bitem && id.phase) {   // this item's phase-A tiles (k chunks kc + i, + PAIR - 1)
          const uint32_t nb = ((1u << PAIR) - 1u) << (id.kc + i);
          if ((rdy_mask & nb) != nb) {
            while (true) {
              const int v = ld_acquire(args.doneA + id.slot * RT_A + lane);
              rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
              if ((rdy_mask & nb) == nb) break;
              __nanosleep(128);
            }
            fence_proxy_async_global();
          }
        }
        const bool issued_early = (MOE_TMA && !MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) || (early_g && i == i0);   // (v147, v156)
        if (rnd > 0 && !issued_early) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
        const uint32_t sbase = smem_u32(smem + s * STAGE);
        if (lane == 0 && !issued_early) stage_code[s] = code0 + i;
#if MOE_TMA
        if (lane == 0 && early_g && i == i0) mbar_arrive_expect_tx(full0 + 8 * s, PAIR * (tx - (skip_w ? 0u : (uint32_t)ITEM_BYTES)));   // the rows only
        if (lane == 0 && !(!MOE_GATHER && !MOE_OPTS && !MOE_W8 && i == i0) && !(early_g && i == i0)) {   // the first stage went out early
          mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);
          if (!skip_w)
          for (int sub = 0; sub < PAIR; ++sub)
          tma_load_1d_hint(sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
        }
        __syncwarp();
#pragma unroll
        for (int sub = 0; sub < PAIR; ++sub) {
          if (direct) {
            if (lane < wsl.n) tma_load_1d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES + lane * BROW, rsrc + sub * rstep, ROW_BYTES, full0 + 8 * s);
          }
#if MOE_WGHOT
          else if (hot) {
            if (lane == 0) {
              if (HOTSW) {
                tma_load_3d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, id.phase ? &args.tm_in : &args.tm_x, 0, wsl.route0, id.kc + i + sub, full0 + 8 * s);
                tma_load_3d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES + 8192, id.phase ? &args.tm_in : &args.tm_x, 64, wsl.route0, id.kc + i + sub, full0 + 8 * s);
              } else {
                tma_load_4d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, id.phase ? &args.tm_in : &args.tm_x,
                0, wsl.route0, 0, id.kc + i + sub, full0 + 8 * s);
              }
            }
          }
#endif
          else {
            if (lane == 0) tma_load_1d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, rsrc + sub * rstep, rbytes, full0 + 8 * s);
          }
        }
#else
        if (!skip_w)
        for (int c = lane; c < ITEM_BYTES / 16; c += 32) cp_async16(sbase + c * 16, wsrc + c * 16);

        for (int c = lane; c < (int)(rbytes / 16); c += 32)
        cp_async16(sbase + ITEM_BYTES + c * 16, reinterpret_cast<const uint8_t*>(rsrc) + c * 16);
        __syncwarp();
        __threadfence_block();
        cp_async_mbar_arrive_noinc(full0 + 8 * s);
#endif
        wsrc += (size_t)PAIR * ITEM_BYTES;
        rsrc += PAIR * rstep;
        if (++s == stages) { s = 0; ++rnd; }
      }
    }
    // end of the stream
    if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
    if (lane == 0) stage_code[s] = -1;
    __syncwarp();
#if MOE_TMA
    if (lane == 0) mbar_arrive(full0 + 8 * s);
#else
    __threadfence_block();
    mbar_arrive(full0 + 8 * s);
#endif
#if MOE_HELPER
  } else if (warp == NWARP + 1) {  // ================= scale helper warp
    // Each stage, in ring order: wait for its data, expand every item's 2048 E4M3 scale bytes ([warp][row group]
    // [k step][g, g+8]) into the bf16 pairs {S_g, S_g8} * 2^(SCALE_K - 126) the consumers multiply by, and
    // release the stage to them (ready barrier). The end-of-stream stage (code -1) is passed on unchanged.
    int s = 0;
    uint32_t ph = 0;
    const uint32_t smem0 = smem_u32(smem);
#pragma unroll 1
    while (true) {
      mbar_wait(full0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code >= 0) {
#pragma unroll
        for (int sub = 0; sub < PAIR; ++sub) {
          const uint32_t src = smem0 + s * STAGE + sub * (STAGE / PAIR) + ITEM_CODE_BYTES;
          const uint32_t dst = sc0 + (s * PAIR + sub) * SC_ITEM_BYTES;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int grp = q * 32 + lane;              // (warp, row group): 16 scale bytes -> 8 pairs
            const uint4 b = lds128_a(src + grp * 16);
#if MF_DUP
            uint32_t f[16];
#pragma unroll
            for (int j=0; j<16; ++j) f[j] = prmt(word_of(b,j>>2),0u,0x4040u+(j&3)*0x0101u)*16u+SCALE_BASE2;
#pragma unroll
            for (int q=0; q<4; ++q)
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst+grp*64+q*16),"r"(f[q*4]),"r"(f[q*4+1]),"r"(f[q*4+2]),"r"(f[q*4+3]) : "memory");
#else
            uint32_t o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = prmt(word_of(b, j >> 1), 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32 + 16), "r"(o[4]), "r"(o[5]), "r"(o[6]), "r"(o[7]) : "memory");
#endif
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(ready0 + 8 * s);
      if (code < 0) break;
      if (++s == stages) { s = 0; ph ^= 1; }
    }
#endif
  } else {              // ================= consumer warps
    // route tables (deterministic: expert-major, token-major inside an expert)
    auto build_tables = [&]() {
      // one pass per 32-route chunk (warp w: chunks [w per, (w+1) per)): per-warp expert counts with match_any,
      // an exclusive prefix over warps on top of the expert offsets, then the placement pass (route order kept)
      __shared__ int tb_cnt[NWARP][NLOCAL];
      for (int r = tid; r < R; r += NWARP * 32) tok_route[r] = -1;
      for (int i = tid; i < NWARP * NLOCAL; i += NWARP * 32) (&tb_cnt[0][0])[i] = 0;
      consumer_bar();
      const int nch = (R + 31) / 32, per = (nch + NWARP - 1) / NWARP;
      const int c0 = min(warp * per, nch), c1 = min(c0 + per, nch);
      const uint32_t lt = (1u << lane) - 1u;
      for (int c = c0; c < c1; ++c) {
        const int r = c * 32 + lane;
        const int l = r < R ? (int)loc8[r] : 255;
        const uint32_t m = __match_any_sync(0xffffffffu, l);
        if (l != 255 && (m & lt) == 0) tb_cnt[warp][l] += __popc(m);
        __syncwarp();
      }
      consumer_bar();
      if (tid < NLOCAL) {
        int acc = S.off[tid];
        for (int w2 = 0; w2 < NWARP; ++w2) { const int v = tb_cnt[w2][tid]; tb_cnt[w2][tid] = acc; acc += v; }
      }
      consumer_bar();
      for (int c = c0; c < c1; ++c) {
        const int r = c * 32 + lane;
        const int l = r < R ? (int)loc8[r] : 255;
        const uint32_t m = __match_any_sync(0xffffffffu, l);
        if (l != 255) {
          const int pos = tb_cnt[warp][l] + __popc(m & lt);
          route_tok[pos] = (int16_t)(r / TOPK);
          tok_route[r] = (int16_t)pos;
        }
        __syncwarp();
        if (l != 255 && (m & lt) == 0) tb_cnt[warp][l] += __popc(m);
        __syncwarp();
      }
      consumer_bar();
    };
    build_tables();
    if (ids_early) {
      // ids_ready: the routing was read before griddepcontrol.wait. Re-read it now (L2, not the read-only path
      // that may hold the early copy); if any route changed, rebuild counts, schedule and tables. Every CTA ends
      // up with the schedule of the final routing; producers skip and redo stages issued from a stale one.
      griddep_wait();
      const int start2 = args.local_start_dev ? __ldcg(args.local_start_dev) : args.local_start;
      bool diff = false;
      for (int r = tid; r < R; r += NWARP * 32) diff |= local_of(__ldcg(args.topk_ids + r), start2) != loc8[r];
      if (diff) spec_bad = 1;
      consumer_bar();
      if (spec_bad) {
        while (!spec_pre) __nanosleep(32);   // the producer's pre-phase still reads the speculative schedule
        __threadfence_block();
        if (tid < NLOCAL) S.cnt[tid] = 0;
        consumer_bar();
        for (int r = tid; r < R; r += NWARP * 32) {
          const uint8_t l = local_of(__ldcg(args.topk_ids + r), start2);
          loc8[r] = l;
          if (l != 255) atomicAdd(&S.cnt[l], 1);
        }
        consumer_bar();
        if (warp < NWARP) plan_sched(S, args, M, warp, lane);
        consumer_bar();
        build_tables();
      }
    }
    if (tid == 0) { __threadfence_block(); tables_ready = 1; }
    {   // gather x per route into [k chunk][route][RPITCH] blocks (routes blockIdx.x, + grid, ...), with the
      // optional pre-expert RMSNorm: bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)); published by a release counter
      __shared__ float pn_red[NWARP];
      const int nr = S.off[NLOCAL];
      int done = 0;
      int rbeg = blockIdx.x;
      if (!prenorm) {   // four routes in flight per thread
        const int G = args.grid;
#pragma unroll 1
        for (; rbeg + 3 * G < nr; rbeg += 4 * G) {
          uint4 v[4];
#pragma unroll
          for (int b = 0; b < 4; ++b) v[b] = *reinterpret_cast<const uint4*>(args.x + (size_t)route_tok[rbeg + b * G] * H + tid * 8);
#pragma unroll
          for (int b = 0; b < 4; ++b)
          *reinterpret_cast<uint4*>(args.xn + ((size_t)(tid >> 4) * args.rcap + rbeg + b * G) * RPITCH + (tid & 15) * 8) = v[b];
          done += 4;
          // publish these four routes to their slots (every thread's row writes are ordered by the barrier)
          fence_proxy_async_global();
          consumer_bar();
          if (tid < 4) { red_release_add(rows_rdy + slot_of_route(S, rbeg + tid * G), 1); }
        }
      }
      for (int r = rbeg; r < nr; r += args.grid) {
        const int tk = route_tok[r];
        uint4 vv[SPW];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          vv[h] = *reinterpret_cast<const uint4*>(args.x + (size_t)tk * H + (tid + h * NWARP * 32) * 8);
          const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
#pragma unroll
          for (int q = 0; q < 4; ++q) { const float2 a2 = __bfloat1622float2(xv2[q]); ss += a2.x * a2.x + a2.y * a2.y; }
        }
        if (prenorm) {
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          if (lane == 0) pn_red[warp] = ss;
          consumer_bar();
          float tot = 0.f;
#pragma unroll
          for (int q = 0; q < NWARP; ++q) tot += pn_red[q];
          consumer_bar();   // pn_red is reused by the next route
          const float rr = rsqrtf(tot * (1.0f / H) + args.pre_eps);
#pragma unroll
          for (int h = 0; h < SPW; ++h) {
            const uint4 wv = *reinterpret_cast<const uint4*>(args.pre_w + (tid + h * NWARP * 32) * 8);
            const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
            const __nv_bfloat162* wv2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 o;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 a2 = __bfloat1622float2(xv2[q]), wf = __bfloat1622float2(wv2[q]);
              o2[q] = __floats2bfloat162_rn(a2.x * rr * (1.f + wf.x), a2.y * rr * (1.f + wf.y));
            }
            vv[h] = o;
          }
        }
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          const int vt = tid + h * NWARP * 32;
          *reinterpret_cast<uint4*>(args.xn + ((size_t)(vt >> 4) * args.rcap + r) * RPITCH + (vt & 15) * 8) = vv[h];
        }
        ++done;
        fence_proxy_async_global();
        consumer_bar();
        if (tid == 0) { red_release_add(rows_rdy + slot_of_route(S, r), 1); }
      }
      if (done) {
        fence_proxy_async_global();   // the gathered rows are read by TMA (async proxy) in other CTAs
        consumer_bar();
        if (tid == 0) { red_release_add(xn_ready, done); }
      }
    }
    const int w = warp;
    float acc[NTMAX][4];
#pragma unroll
    for (int a = 0; a < NTMAX; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = 0.f;
    int s = 0;
    uint32_t ph = 0;
    if (ids_early || prenorm || MOE_GATHER) {   // stages the producer issued from a stale schedule: consume without work
      while (spec_skip < 0) __nanosleep(32);
      const int sk = spec_skip;
      for (int i = 0; i < sk; ++i) {
        mbar_wait(cfull0 + 8 * s, ph);
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * s);
        if (++s == stages) { s = 0; ph ^= 1; }
      }
    }
    const LaneOff lo_off = lane_offsets(w, lane);
    const int wg_nt_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;   // MOE_WG_NT: wgmma for slots of >= this many n8 tiles
    const uint32_t smem0 = smem_u32(smem);
    // One range at a time: its items are consecutive stages of one tile, and the warp's partial is flushed at
    // the range end, before waiting on any later stage (a later phase-B stage may depend on this very tile).
    int cur_slot = -1, NT = 1;
    Slot sl{};
#pragma unroll 1
    while (true) {
      mbar_wait(cfull0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code < 0) break;
      const ItemId id = decode_code(S, code);
      if (id.slot != cur_slot) { sl = decode_slot(S, id.slot); cur_slot = id.slot; NT = (sl.n + 7) >> 3; }
      const int rs = range_size(S, code);
      const int got = rs - (code & (rs - 1));
      if (args.mode & 1) run_range<0>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      else if (NT == 1) run_range<1>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      else if (NT == 2) run_range<2>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      else if (NT == 3) run_range<3>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      else run_range<4>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      tile_end(args, id, sl, NT, got, w, lane, acc);
#pragma unroll
      for (int a = 0; a < NTMAX; ++a)
#pragma unroll
      for (int b = 0; b < 4; ++b) acc[a][b] = 0.f;
    }

    // ---------------- finalize items (token, 1024 columns): all coefficients first, then the y rows
    {
      // the ring's first 2 KB are idle once every consumer warp is out of the stream
      int* fin_r = reinterpret_cast<int*>(smem);
      float* fin_c = reinterpret_cast<float*>(smem + FIN_MAX * TOPK * sizeof(int));
      consumer_bar();
      const int nf = S.f_hi - S.f_lo;   // <= FIN_MAX
#pragma unroll 1
      for (int p = tid; p < nf * TOPK; p += NWARP * 32) {
        const int f = S.f_lo + p / TOPK, k = p % TOPK, tok = f >> 2;
        const int r = tok_route[tok * TOPK + k];
        float coef = 0.f;
        if (r >= 0) {
          int lo = 0, hi = NLOCAL - 1;   // expert of route r: off[e] <= r < off[e + 1]
          while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.off[mid] <= r) lo = mid; else hi = mid - 1; }
          const int slot = S.pn[lo] + (r - S.off[lo]) / S.chunk;
          while (ld_acquire(args.doneB + slot) < DONE_B) { __nanosleep(64); }
          coef = __ldg(args.topk_w + tok * TOPK + k) * rsqrtf(__ldcg(args.sumsq + r) * (1.0f / H) + POST_NORM_EPS);
        }
        fin_r[p] = r;
        fin_c[p] = coef;
      }
      consumer_bar();
#pragma unroll 1
      for (int i = 0; i < nf; i += 2) {
        const bool two = i + 1 < nf;
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          float2 v0[TOPK], v1[TOPK];
          const int f0 = S.f_lo + i, f1 = f0 + 1;
          const int col0 = (f0 & 3) * 1024 + (tid + h * NWARP * 32) * 2, col1 = (f1 & 3) * 1024 + (tid + h * NWARP * 32) * 2;
          const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(args.ybuf);
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            const int r0 = fin_r[i * TOPK + k];
            v0[k] = r0 >= 0 ? __bfloat1622float2(__ldcg(reinterpret_cast<const __nv_bfloat162*>(yb + (size_t)r0 * H + col0))) : make_float2(0.f, 0.f);
            const int r1 = two ? fin_r[(i + 1) * TOPK + k] : -1;
            v1[k] = r1 >= 0 ? __bfloat1622float2(__ldcg(reinterpret_cast<const __nv_bfloat162*>(yb + (size_t)r1 * H + col1))) : make_float2(0.f, 0.f);
          }
          float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
          for (int k = 0; k < TOPK; ++k) {
            const float c0 = fin_c[i * TOPK + k];
            a0 += c0 * v0[k].x; a1 += c0 * v0[k].y;
            if (two) { const float c1 = fin_c[(i + 1) * TOPK + k]; b0 += c1 * v1[k].x; b1 += c1 * v1[k].y; }
          }
          *reinterpret_cast<__nv_bfloat162*>(args.out + (size_t)(f0 >> 2) * H + col0) = __floats2bfloat162_rn(a0, a1);
          if (two) *reinterpret_cast<__nv_bfloat162*>(args.out + (size_t)(f1 >> 2) * H + col1) = __floats2bfloat162_rn(b0, b1);
        }
      }
    }
  }

  // ================= exit: the last CTA resets every counter for the next call
  __syncthreads();
  if (tid == 0) {
    const int old = atom_add_acq_rel(args.ticket, 1);   // release this CTA's work, acquire every earlier CTA's
    sync_flag = (old == args.grid - 1);
  }
  __syncthreads();
  if (sync_flag) {   // ordered after every CTA's work by tid 0's acquire + __syncthreads
    for (int i = tid; i < S.nsl * RT_A; i += THREADS) args.doneA[i] = 0;
    for (int i = tid; i < S.nsl; i += THREADS) args.doneB[i] = 0;
    for (int i = tid; i < S.nsl; i += THREADS) rows_rdy[i] = 0;
    for (int i = tid; i < R; i += THREADS) args.sumsq[i] = 0.f;
    if (tid == 0) { *work = 0; *xn_ready = 0; *args.ticket = 0; }
  }
}

// ---------------------------------------------------------------- host
static size_t tables_bytes(int R) {
  return (size_t)((R + 15) & ~15) + 4 * (size_t)((R + 7) & ~7) + 3 * MAX_STAGES * sizeof(uint64_t);
}
static size_t stream_smem_bytes(int nmax, int stages, int R) {
  return (size_t)stages * PAIR * (ITEM_BYTES + (size_t)nmax * RB + (MOE_HELPER ? SC_ITEM_BYTES : 0)) + ((MF_LOCAL && !MOE_WIDE) ? SC_ITEM_BYTES : 0) + tables_bytes(R);
}

int64_t moe_init() {
  int dev = 0, limit = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_stream_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
  (int)(limit - attr.sharedSizeBytes)));
  return limit;
}
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return (int64_t)stream_smem_bytes((int)nmax, (int)stages, (int)R); }
int64_t moe_occupancy(int64_t smem) {
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_stream_kernel, THREADS, (size_t)smem));
  return n;
}
int64_t moe_static_smem() {
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel));
  return (int64_t)attr.sharedSizeBytes;
}
int64_t moe_sm_count() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  return n;
}
int64_t moe_smem_per_sm() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  return n;
}

void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  TORCH_CHECK(stages >= 1 && stages <= MAX_STAGES, "stages must be in 1..8");
  TORCH_CHECK(nmax >= 8 && nmax <= CHUNK && nmax % 8 == 0, "nmax must be 8..CHUNK, a multiple of 8");
  TORCH_CHECK(!(MOE_WIDE && WIDE_MFL && !MOE_WG) || ((int)nmax * RB - SC_ITEM_BYTES >= 32 * BROW && (((mode >> 4) & 15) == 0 || ((mode >> 4) & 15) <= 5)),
  "v154 wide scale scratch: needs nmax >= 48 and wgmma for every slot of >= 5 n8 tiles (MOE_WG_NT <= 5)");
  TORCH_CHECK(!MOE_WIDE || MOE_GATHER, "the wide build needs the gathered rows");
  Args a;
  a.bank = bank.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.gs2 = gs2.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.topk_ids = topk_ids.data_ptr<int>();
  a.topk_w = topk_w.data_ptr<float>();
  a.local_start_dev = local_start_dev.has_value() ? local_start_dev->data_ptr<int>() : nullptr;
  a.local_start = (int)local_start;
  a.M = (int)x.size(0);
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.ybuf = ybuf.data_ptr<float>();
  a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.part = part.data_ptr<float>();
  a.part_cnt = part_cnt.data_ptr<int>();
  a.doneA = doneA.data_ptr<int>();
  a.doneB = doneB.data_ptr<int>();
  a.sumsq = sumsq.data_ptr<float>();
  a.ticket = ticket.data_ptr<int>();
  a.stages = (int)stages;
  a.grid = (int)grid;
  a.stage_bytes = MOE_TINY ? ITEM_BYTES + (int)nmax * TROW : PAIR * (ITEM_BYTES + (int)nmax * RB);
  a.mode = (int)mode;
  a.mode_hi = (int)(mode >> 32);
  a.plan_chunk = (int)nmax;
  a.plan_chunk_inv = (uint32_t)((1ull << 32) / (uint32_t)nmax);
  a.plan_grid_inv = grid > 1 && grid <= 524287 ? (uint32_t)((1ull << 32) / (uint32_t)grid) : 0;
  const int pf = (a.mode >> 8) & 255;
  a.plan_forced_log = -1;
  for (int lg=0; lg<6; ++lg)
  if (pf == (1 << lg) && pf >= PAIR && pf <= KCH) a.plan_forced_log=lg;
  const int pd = (a.mode >> 24) & 7;
  const int pdiv = pd >= 6 ? 16 : pd == 5 ? 8 : pd == 4 ? 4 : pd >= 2 ? 2 : pd == 1 ? 1 : 4;
  const int pts = (a.mode >> 27) & 7;
  const int ptk = pts ? pts : (MOE_WIDE ? 1 : 2);
  for (int lg=0; lg<6; ++lg) {
    const int rg=1 << lg, rgt=std::min(rg,std::max(2,rg/pdiv));
    a.plan_geometry[lg][0]=rg; a.plan_geometry[lg][1]=rgt;
    a.plan_geometry[lg][2]=ITEMS_A/rg; a.plan_geometry[lg][3]=(RT_B*KCH)/rg;
    a.plan_geometry[lg][4]=(RT_B*KCH)/rgt;
    a.plan_geometry[lg][5]=(int)(((long long)ptk*grid*rg/2+RT_B*KCH-1)/(RT_B*KCH));
  }
  a.pre_w = pre_w.has_value() ? reinterpret_cast<const __nv_bfloat16*>(pre_w->data_ptr()) : nullptr;
  a.xn = xn.has_value() ? reinterpret_cast<__nv_bfloat16*>(xn->data_ptr()) : nullptr;
  a.pre_eps = (float)pre_eps;
  a.rcap = (int)inter.size(1);
  TORCH_CHECK(a.xn && inter.dim() == 3 && inter.size(0) == KCH && inter.size(2) == RPITCH && xn->sizes() == inter.sizes()
  && a.rcap >= (int)x.size(0) * TOPK, "inter / xn must be [32][>= M*8][136] bf16 (gathered rows)");
  TORCH_CHECK(!(a.mode & FLAG_PRENORM) || a.pre_w, "pre-norm needs its weight");
  TORCH_CHECK(ticket.numel() >= 3 + (MOE_GATHER ? MAX_SLOTS : 0), "ticket buffer too small");
  TORCH_CHECK(MOE_OPTS || !(a.mode & (FLAG_PDL | FLAG_IDS_EARLY | FLAG_PRENORM)), "layer options need the MOE_OPTS build");
  // the ring holds nmax token rows per stage; an (expert, chunk) slot has up to min(M, CHUNK) tokens
  // (v98: slots chunk an expert's routes by nmax; any nmax works while the slot count fits MAX_SLOTS)
  TORCH_CHECK(32 + (a.M * TOPK + nmax - 1) / nmax <= MAX_SLOTS, "nmax too small for this many routes (MAX_SLOTS)");
  TORCH_CHECK(part.numel() >= (int64_t)PART_TILES * NCONS * PART_FLOATS && part_cnt.numel() >= PART_TILES * NCONS, "part buffers too small");
  TORCH_CHECK(doneA.numel() >= MAX_SLOTS * RT_A && doneB.numel() >= MAX_SLOTS && ticket.numel() >= 2, "counter buffers too small");
  TORCH_CHECK(a.M <= 1024, "at most 1024 tokens per launch");
  TORCH_CHECK((a.M * 4 + grid - 1) / grid <= FIN_MAX, "finalize share per CTA above FIN_MAX");
  TORCH_CHECK(sumsq.numel() >= a.M * TOPK, "sumsq too small");
  const size_t smem = stream_smem_bytes((int)nmax, (int)stages, a.M * TOPK);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.mode & FLAG_PDL) {   // programmatic dependent launch: may start while the preceding kernel finishes
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(THREADS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_stream_kernel, a));
  } else {
    moe_stream_kernel<<<(unsigned)grid, THREADS, smem, stream>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace moe

int64_t moe_init() { return moe::moe_init(); }
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return moe::moe_smem_bytes(nmax, stages, R); }
int64_t moe_occupancy(int64_t smem) { return moe::moe_occupancy(smem); }
int64_t moe_static_smem() { return moe::moe_static_smem(); }
int64_t moe_sm_count() { return moe::moe_sm_count(); }
int64_t moe_smem_per_sm() { return moe::moe_smem_per_sm(); }
void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  moe::moe_stream(bank, gs13, gs2, x, topk_ids, topk_w, local_start_dev, local_start, inter, ybuf, norm_w, out,
  part, part_cnt, doneA, doneB, sumsq, ticket, nmax, stages, grid, mode, pre_w, xn, pre_eps);
}
'''[1:],
    'tu04_wide_m64_1024.cu': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// TU 4 (`tu04_wide_m64_1024.cu`): Wide RS-WGMMA + 3D swizzled TMA hot-slot persistent engine
// for 64 <= M <= 1024 (and 1024-token chunks when M > 1024, e.g., B = 4096).
//   - Uses `bank['s31_wide']` (LV32 stage-column pack + S9 6-bit scales + XOR8B register decode).
//   - Supports decoupled sub-stage weight mbarrier refill (`SUBSPLIT = 1`) with zero extra SMEM.
//   - Compiled with `-O3 -std=c++20 --ftz=false --prec-div=false -Xcompiler=-fno-gnu-unique` -> 94 regs, 0 spills.
#define MF_HOT_MIN 2
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DL_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define DL_PDL_ENTRY() do { } while (0)
#endif
#define MOE_GATHER 1
#define MOE_WIDE 1
#define MOE_TINY 0
#define MOE_PAIR 0
#define MOE_OPTS 0
#define MOE_WG 0
#define MOE_W8 0
#include "torch_cuda_shim.cuh"
#include "moe_ptx_primitives.cuh"
#include "moe_dequant_primitives.cuh"

namespace wds1 {

using namespace moe_ptx;
using moe_dequant::M0;
using moe_dequant::SCALE_BASE2;
using moe_dequant::s9_pair;
using moe_dequant::s9_pairb;
#define MOE_RELAXED_FLUSH 0
__device__ __forceinline__ void dequant8(uint32_t w, uint32_t spair, uint32_t* a) {
  moe_dequant::dequant8_xor8b(w, spair, a);
}
__device__ __forceinline__ void mf_dequant(uint32_t w, uint32_t f0, uint32_t f1, uint32_t* a) {
  moe_dequant::mf_dequant_xor8b(w, f0, f1, a);
}
__device__ int ssq_mode = 1;

constexpr int H = 4096, I = 4096, NLOCAL = 32, TOPK = 8;
constexpr int ITEM_CODE_BYTES = MOE_TINY ? 16384 : 32768, ITEM_BYTES = MOE_TINY ? 18432 : 35840;
constexpr int KCH = MOE_TINY ? 32 : 16, RT_A = 32, RT_B = 16, ITEMS_A = MOE_TINY ? 1024 : 512, EXPERT_ITEMS = MOE_TINY ? 1536 : 768;
constexpr int KCI = MOE_TINY ? 128 : 256;
constexpr int NCONS = 16;
constexpr int NWARP = 16;
constexpr int SPW = 16 / NWARP;
#define MF_ALIAS_TABLES 1
#define MF_CTA_MIN 1
#define MF_CANONICAL_CAP 1
#define MF_SCALE 0
#define MF_BOX 64
#define MF_GK 2
#define MF_SM (!MOE_TINY ? 1 : 0)
#define MF_LOCAL (MF_SM == 1 || MF_SM == 2)
#define MF_DUP (MF_SM == 2 || MF_SM == 3)
#define MOE_HELPER (!MOE_TINY && !MOE_WG && !MOE_W8 && !MOE_WIDE && !MF_LOCAL)
#define MOE_SLOTROWS (MOE_GATHER && !MOE_WIDE)
constexpr int SC_ITEM_BYTES = MOE_TINY ? 4096 : 8192;
#define DW_FG (MOE_GATHER && MOE_WIDE && !MOE_OPTS && !MOE_PAIR && !MOE_WG && !MOE_TINY && !MOE_W8)   // wide dedicated tail/gather warp
constexpr int THREADS = MOE_TINY ? 512 : (NWARP + 1 + MOE_HELPER + DW_FG) * 32;
static_assert(MF_LOCAL && !MOE_HELPER && MOE_WIDE && !MOE_TINY && !MOE_PAIR, "S9 active wide reader");

constexpr int NTMAX = MOE_WIDE ? 8 : 4;
constexpr int CHUNK = 8 * NTMAX;
constexpr int BROW = MOE_TINY ? 272 : 528;
constexpr int RPITCH = BROW / 2;
constexpr int PAIR = MOE_PAIR ? 2 : 1;
constexpr int RB = MOE_WG ? 256 : BROW;
constexpr int ROW_BYTES = 2 * KCI;
constexpr int MAX_STAGES = 8;
constexpr int DONE_A = NCONS * RT_A;
constexpr int DONE_B = NCONS * RT_B;
constexpr int PART_FLOATS = CHUNK * 16;

constexpr float POST_NORM_EPS = 1e-8f;

#define MOE_WGHOT_HOST (MOE_WIDE && !MOE_WG)
#define MOE_WGHOT (MOE_WGHOT_HOST && MOE_TMA)
constexpr int WGH_BOX = MF_BOX;
constexpr uint32_t WGH_BYTES = (KCI/8) * WGH_BOX * 16u;

__device__ __forceinline__ void frag_step(const uint4& c0, const uint4& c1, const uint4& sc, int j, uint32_t* a) {
  const uint32_t sw = word_of(sc, j >> 1);
  const uint32_t sp = prmt(sw, 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;
  dequant8(word_of(j < 4 ? c0 : c1, j & 3), sp, a);
}

struct LaneOff {
  uint32_t scale;
  uint32_t code;
  uint32_t sraw;
  uint32_t pwr;
  uint32_t prd;
  uint32_t lb1;
  uint32_t lb4;
  uint32_t lb2;
  uint32_t msk, sbase;
};
__device__ __forceinline__ void pin(uint32_t& v) { asm volatile("" : "+r"(v)); }
__device__ __forceinline__ LaneOff lane_offsets(int w, int lane, uint32_t kmsk=0x0ff00ff0u, uint32_t ksb=0x60006000u) {
  const uint32_t pairs_w=w*512;
  LaneOff L;
  L.code = (uint32_t)(w * 1024 + lane * 16);
  L.sraw = 32768u + (uint32_t)((w * 32 + lane) * 4);
  L.scale = 34816u + (uint32_t)((w * 32 + lane) * 2);
  L.pwr = pairs_w + (uint32_t)((lane & 3) * 128 + (lane >> 2) * 16);
  L.prd = pairs_w + (uint32_t)((lane >> 2) * 16);
  L.lb1 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + (lane >> 3) * 16);
  L.lb4 = (uint32_t)(ITEM_BYTES + ((lane >> 4) * 8 + (lane & 7)) * BROW + ((lane >> 3) & 1) * 16);
  L.lb2 = (uint32_t)(ITEM_BYTES + (lane & 7) * BROW + ((lane >> 3) & 1) * 16);
  L.msk = kmsk; L.sbase = ksb;
  pin(L.code); pin(L.sraw); pin(L.scale); pin(L.pwr); pin(L.prd); pin(L.lb1); pin(L.lb4); pin(L.lb2); pin(L.msk); pin(L.sbase);
  return L;
}
__host__ __device__ __forceinline__ int mf_rows_bytes(int nmax) {
  const int cold=nmax<(MF_HOT_MIN-1)*8?nmax:(MF_HOT_MIN-1)*8;
  return MOE_WIDE && MF_CANONICAL_CAP ? max(nmax*ROW_BYTES,cold*BROW) : nmax*RB;
}
__host__ __device__ __forceinline__ int mf_scratch_bytes(int R) {
  const int prologue=((R+15)&~15)+NWARP*NLOCAL*4;
  return MOE_WIDE && MF_ALIAS_TABLES ? max(SC_ITEM_BYTES,prologue) : (MF_LOCAL?SC_ITEM_BYTES:0);
}

template <int NT, int SUBSPLIT = 0>
__device__ __forceinline__ void compute_item(
    uint32_t st, uint32_t pairsbase, const LaneOff& L, float (&acc)[NTMAX][4],
    int lane = 0, uint32_t wempty_s = 0) {
  uint32_t scale_low, scale_high;
  asm("ld.shared.b32 %0,[%1];" : "=r"(scale_low) : "r"(st + L.sraw));
  asm("ld.shared.u16 %0,[%1];" : "=r"(scale_high) : "r"(st + L.scale));
  const uint32_t hi_top = prmt(scale_high, 0u, 0x1404u);
  const uint32_t fs0 = s9_pairb(scale_low, L.msk), fs1 = s9_pairb(scale_low >> 6, L.msk);
  const uint32_t fs2 = s9_pairb(hi_top >> 6, L.msk);
  uint32_t w3;
  asm("lop3.b32 %0,%1,0x00f000f0,%2,0xea;" : "=r"(w3) : "r"(scale_low << 4), "r"(hi_top));
  const uint32_t fs3 = s9_pairb(w3, L.msk);
  const uint32_t cb = st + L.code;
  const uint32_t lb1 = st + L.lb1, lb4 = st + L.lb4, lb2 = st + L.lb2;
  uint32_t bq[4];
#pragma unroll
  for (int ig = 0; ig < 4; ++ig) {
    const uint4 cw = lds128_a(cb + (ig/2)*16384 + (ig%2)*512);
    const uint4 pp=make_uint4(fs0,fs1,fs2,fs3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = ig * 4 + q;
      uint32_t b[NTMAX][2];
      if (NT == 1) {
        if ((j & 1) == 0) ldmatrix_x4(lb1 + j * 32, bq[0], bq[1], bq[2], bq[3]);
        b[0][0] = bq[(j & 1) * 2];
        b[0][1] = bq[(j & 1) * 2 + 1];
      } else {
#pragma unroll
        for (int np = 0; np < NT / 2; ++np)
        ldmatrix_x4(lb4 + np * 16 * BROW + j * 32, b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);
        if (NT & 1) ldmatrix_x2(lb2 + (NT - 1) * 8 * BROW + j * 32, b[NT - 1][0], b[NT - 1][1]);
      }
      uint32_t a[4];
      dequant8(word_of(cw, q), word_of(pp, q), a);
      if constexpr (SUBSPLIT & 1) {
        if (ig == 1 && q == 3) {
          asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
          __syncwarp();
          if (lane == 0) mbar_arrive(wempty_s);
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma_bf16(acc[nt], a[0], a[1], a[2], a[3], b[nt][0], b[nt][1]);
    }
  }
}
struct Args {
  const uint8_t* bank;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  const int* local_start_dev;
  int local_start;
  int M;
  __nv_bfloat16* inter;
  float* ybuf;
  const __nv_bfloat16* norm_w;
  __nv_bfloat16* out;
  float* part;
  int* part_cnt;
  int* doneA;
  int* doneB;
  float* sumsq;
  int* ticket;
  const __nv_bfloat16* pre_w;
  __nv_bfloat16* xn;
  int rcap;
  float pre_eps;
  int stages, grid, stage_bytes, mode;
  uint32_t kmsk, ksb;
  int slot_cap;
  int plan_chunk, plan_forced_log;
  uint32_t plan_chunk_inv, plan_grid_inv;
  int plan_geometry[6][6];
  const uint8_t* l2pf;
  long long l2pf_bytes;
  int mode_hi;
  CUtensorMap tm_x[8], tm_in[8];
};
constexpr int FLAG_PDL = 1 << 16, FLAG_IDS_EARLY = 1 << 17, FLAG_PRENORM = 1 << 18;
constexpr int FLAG_SPECTEST = 1 << 19;
constexpr int PART_SLOTS = 48;
constexpr int PART_TILES = PART_SLOTS * (RT_A + RT_B);
constexpr int MAX_SLOTS = 320;
constexpr int MAX_SLOTS_WIDE = 608;
constexpr int FIN_MAX = 128;
struct Sched {
  int cnt[NLOCAL];
  int off[NLOCAL + 1];
  int pn[NLOCAL + 1];
  int nsl;
  int chunk;
  int rg, ra, rb;
  int rgt, rbt;
  int ntail;
  int tail_code;
  int nranges;
  int totF, f_lo, f_hi;
  int mix;
  uint32_t se[MAX_SLOTS];
};
__device__ __forceinline__ int range_lo(int j, int total, int grid) { return (int)(((long long)j * total) / grid); }
struct Slot { int e, c, n, route0; };
__device__ __forceinline__ Slot decode_slot(const uint32_t* se_ptr, int slot) {
  const uint32_t packed = se_ptr[slot];
  Slot r;
  r.e = packed & 31u;
  r.c = 0; // callers use route0, n and e; c is never read
  r.n = (packed >> 5) & 127u;
  r.route0 = packed >> 12;
  return r;
}
__device__ __forceinline__ int slot_of_route(const Sched& S, int r) {
  int lo = 0, hi = NLOCAL - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (S.off[mid] <= r) lo = mid; else hi = mid - 1; }
  return S.pn[lo] + (r - S.off[lo]) / S.chunk;
}
template <bool STATIC_MIX = false>
__device__ __forceinline__ int range_first_code(const Sched& S, int r) {
  const int n = S.nsl, na = n * S.ra;
  if (r < na) {
    int slot, off;
    if constexpr (STATIC_MIX) { slot = r % n; off = r / n; }
    else { slot = S.mix ? r % n : r / S.ra; off = S.mix ? r / n : r - slot * S.ra; }
    return slot * ITEMS_A + off * S.rg;
  }
  const int nm = n - S.ntail, q = r - na, nbm = nm * S.rb;
  if (q < nbm) {
    int slot, off;
    if constexpr (STATIC_MIX) { slot = q % nm; off = q / nm; }
    else { slot = S.mix ? q % nm : q / S.rb; off = S.mix ? q / nm : q - slot * S.rb; }
    const int kg = off / RT_B, rt = off - kg * RT_B;
    return n * ITEMS_A + slot * (RT_B * KCH) + rt * KCH + kg * S.rg;
  }
  const int o0 = q - nbm;
  int ts, off;
  if constexpr (STATIC_MIX) { ts = o0 % S.ntail; off = o0 / S.ntail; }
  else { ts = S.mix ? o0 % S.ntail : o0 / S.rbt; off = S.mix ? o0 / S.ntail : o0 - ts * S.rbt; }
  const int kg = off / RT_B, rt = off - kg * RT_B;
  return S.tail_code + ts * (RT_B * KCH) + rt * KCH + kg * S.rgt;
}
__device__ __forceinline__ int range_size(const Sched& S, int code) { return code >= S.tail_code ? S.rgt : S.rg; }
struct ItemId { int phase, slot, rt, kc, gid; };
__device__ __forceinline__ ItemId decode_code(const Sched& S, int code) {
  ItemId d; const int TA=S.nsl*ITEMS_A; d.phase=code>=TA;
  const int x=d.phase?code-TA:code, tile=x>>(KCH==32?5:4);
  d.kc=x&(KCH-1);
  d.slot=tile>>(d.phase?4:5); d.rt=tile&((d.phase?RT_B:RT_A)-1); d.gid=d.phase?S.nsl*RT_A+tile:tile; return d;
}
#if MOE_WG || MOE_WGHOT
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
// SW128 is anchored at the 1024-byte boundary: WGMMA base field is zero.
__device__ __forceinline__ uint64_t wg_desc_sw128_k256(uint32_t rows) {
  return (uint64_t)(rows >> 4) | ((uint64_t)1 << 16)
  | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(K) : "memory"); }
template <int N> __device__ __forceinline__ void wg_mma(float* d, const uint32_t* a, uint64_t db);
template <> __device__ __forceinline__ void wg_mma<8>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<16>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<24>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<32>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<40>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<48>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<56>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
template <> __device__ __forceinline__ void wg_mma<64>(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
  : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db) : "memory");
}
__device__ __forceinline__ uint64_t wgx_mk(uint32_t lo, uint32_t hi) { uint64_t d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(hi)); return d; }
__device__ __forceinline__ uint64_t wgx_desc_add(uint64_t d, uint32_t off16) {
  return ((d >> 32) << 32) | (uint64_t)((uint32_t)d + off16);
}
template <int NT, int SUBSPLIT = 0>
__device__ __forceinline__ void run_range_wgh(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t full0, const LaneOff& L, int lane, float (&acc)[NTMAX][4]) {
  const uint32_t um_hi=L.sbase;
  constexpr int GK=NT<=4?4:2;
  static_assert(GK==1 || GK==2 || GK==4, "K256 decode groups");
  constexpr uint32_t lbo=NT*8*16;
  uint32_t A[2][GK][4];
#pragma unroll 1
  for(int i=0;i<count;i+=PAIR) {
    mbar_wait(full0+8*s,ph);
#pragma unroll
    for(int h=0;h<PAIR;++h) {
      const uint32_t st=smem0+s*STAGE+h*(STAGE/PAIR);
      uint32_t scale_low, scale_high;
      asm("ld.shared.b32 %0,[%1];" : "=r"(scale_low) : "r"(st + L.sraw));
      asm("ld.shared.u16 %0,[%1];" : "=r"(scale_high) : "r"(st + L.scale));
      const uint32_t hi_top = prmt(scale_high, 0u, 0x1404u);
      const uint32_t fs0 = s9_pairb(scale_low, L.msk), fs1 = s9_pairb(scale_low >> 6, L.msk);
      const uint32_t fs2 = s9_pairb(hi_top >> 6, L.msk);
      uint32_t w3;
      asm("lop3.b32 %0,%1,0x00f000f0,%2,0xea;" : "=r"(w3) : "r"(scale_low << 4), "r"(hi_top));
      const uint32_t fs3 = s9_pairb(w3, L.msk);
      const uint64_t d0=wg_desc_sw128_k256(st+ITEM_BYTES);
#pragma unroll
      for(int ig=0;ig<4;++ig) {
        const uint4 cw=lds128_a(st+L.code+(ig/2)*16384+(ig%2)*512);
        const uint4 pp=make_uint4(fs0,fs1,fs2,fs3);
#pragma unroll
        for(int g=0;g<4/GK;++g) {
          if constexpr (true) { if (ig*(4/GK)+g >= 2) wg_wait<1>(); }
#pragma unroll
          for(int q=0;q<GK;++q) dequant8(word_of(cw,GK*g+q),word_of(pp,GK*g+q),A[(ig*(4/GK)+g)&1][q]);
          if constexpr (SUBSPLIT & 1) {
            if (h == 0 && ig == 1 && g == 4 / GK - 1) {
#pragma unroll
              for (int q = 0; q < GK; ++q) {
                asm volatile(
                    ""
                    : "+r"(A[(ig * (4 / GK) + g) & 1][q][0]),
                      "+r"(A[(ig * (4 / GK) + g) & 1][q][1]),
                      "+r"(A[(ig * (4 / GK) + g) & 1][q][2]),
                      "+r"(A[(ig * (4 / GK) + g) & 1][q][3])
                    :: "memory");
              }
              __syncwarp();
              if (lane == 0) mbar_arrive(full0 + 32 + 8 * s);
            }
          }
          wg_fence();
#pragma unroll
          for(int q=0;q<GK;++q) wg_mma<NT*8>(&acc[0][0],A[(ig*(4/GK)+g)&1][q],
          wgx_mk((uint32_t)d0+((((ig*4+GK*g+q)/4)*(NT*8*128)+((ig*4+GK*g+q)%4)*32)>>4),um_hi));
          wg_commit();
        }
      }
    }
    wg_wait<0>();
    __syncwarp();
    if(lane==0)mbar_arrive(full0+8*s+8*MAX_STAGES);
    if(++s==stages){s=0;ph^=1u;}
  }
}
template <int NT>
__device__ __forceinline__ void compute_item_wgh(uint32_t st, const LaneOff& o, float (&acc)[NTMAX][4]) {
  const uint4 c0 = lds128_a(st + o.code);
  const uint4 c1 = lds128_a(st + o.code + 512);
  const uint4 sc = lds128_a(st + o.scale);
  const uint32_t rows = st + ITEM_BYTES, lbo = WGH_BOX * 16;
  uint32_t a[2][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    frag_step(c0, c1, sc, j, a[j & 1]);
    wg_fence();
    wg_mma<NT * 8>(&acc[0][0], a[j & 1], wg_desc(rows + 2 * j * lbo, lbo, 128));
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}
#endif
template <int NT, int SUBSPLIT = 0>
__device__ __forceinline__ void run_range(int count, int& s, uint32_t& ph, int stages, uint32_t STAGE, uint32_t smem0,
uint32_t sc0, uint32_t full0, uint32_t empty0, const LaneOff& o, int lane,
float (&acc)[NTMAX][4], int wg_nt_min = 1) {
#if MOE_WGHOT
  if constexpr (NT >= MF_HOT_MIN) {
    run_range_wgh<NT, SUBSPLIT>(count, s, ph, stages, STAGE, smem0, full0, o, lane, acc); return;
  }
#endif
#pragma unroll 1
  for (int i = 0; i < count; i += PAIR) {
    mbar_wait(full0 + 8 * s, ph);
    if (NT > 0) {
#if MOE_WGHOT
      if (NT >= MF_HOT_MIN) {
        compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE, o, acc);
        if (PAIR == 2) compute_item_wgh<(NT >= MF_HOT_MIN ? NT : MF_HOT_MIN)>(smem0 + s * STAGE + STAGE / 2, o, acc);
      } else
#endif
      {
        compute_item<(NT > 0 ? NT : 1), SUBSPLIT>(smem0 + s * STAGE, (MF_LOCAL ? sc0 : sc0 + s * (PAIR * SC_ITEM_BYTES)), o, acc, lane, full0 + 32 + 8 * s);
        if (PAIR == 2) compute_item<(NT > 0 ? NT : 1)>(smem0 + s * STAGE + STAGE / 2, (MF_LOCAL ? sc0 : sc0 + s * (PAIR * SC_ITEM_BYTES) + SC_ITEM_BYTES), o, acc);
      }
    }
    __syncwarp();
    if (lane == 0) {
      if constexpr ((SUBSPLIT & 1) && NT == 0) mbar_arrive(full0 + 32 + 8 * s);
      mbar_arrive(full0 + 8 * s + (MOE_HELPER ? -8 * MAX_STAGES : 8 * MAX_STAGES));
    }
    if (++s == stages) { s = 0; ph ^= 1; }
  }
}
__device__ __forceinline__ void tile_end(const Args& args, const ItemId& id, const Slot& sl, int NT, int items,
int w, int lane, float (&acc)[NTMAX][4]) {
  const int g = lane >> 2, t = lane & 3, n = sl.n;
  if (items != KCH) {
    const int pslot = id.gid * NCONS + w;
    float* pp = args.part + (size_t)pslot * PART_FLOATS;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { red_add_f32(pp + tok * 16 + g, acc[nt][0]); red_add_f32(pp + tok * 16 + g + 8, acc[nt][2]); }
        if (tok + 1 < n) { red_add_f32(pp + (tok + 1) * 16 + g, acc[nt][1]); red_add_f32(pp + (tok + 1) * 16 + g + 8, acc[nt][3]); }
      }
    }
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atom_add_acq_rel(args.part_cnt + pslot, items);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old + items != KCH) return;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) { acc[nt][0] = atomicExch(pp + tok * 16 + g, 0.f); acc[nt][2] = atomicExch(pp + tok * 16 + g + 8, 0.f); }
        if (tok + 1 < n) { acc[nt][1] = atomicExch(pp + (tok + 1) * 16 + g, 0.f); acc[nt][3] = atomicExch(pp + (tok + 1) * 16 + g + 8, 0.f); }
      }
    }
    if (lane == 0) args.part_cnt[pslot] = 0;
  }
  if (id.phase == 0) {
    const float gsv = args.gs13[sl.e];
    const int col = id.rt * (NCONS*8) + w * 8 + g;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[nt][0] * gsv)), up = __bfloat162float(__float2bfloat16_rn(acc[nt][2] * gsv));
          args.inter[((size_t)(col / KCI) * args.rcap + sl.route0 + tok) * RPITCH + (col & (KCI-1))] = __float2bfloat16(gt * ng97_rcp(1.f + __expf(-gt)) * up);
        }
        if (tok + 1 < n) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[nt][1] * gsv)), up = __bfloat162float(__float2bfloat16_rn(acc[nt][3] * gsv));
          args.inter[((size_t)(col / KCI) * args.rcap + sl.route0 + tok + 1) * RPITCH + (col & (KCI-1))] = __float2bfloat16(gt * ng97_rcp(1.f + __expf(-gt)) * up);
        }
      }
    }
    fence_proxy_async_global();
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneA + id.slot * RT_A + id.rt, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneA + id.slot * RT_A + id.rt, 1);
    }
  } else {
    const float gsv = args.gs2[sl.e];
    const int h0 = id.rt * (NCONS*16) + w * 16 + g, h1 = h0 + 8;
    const float gf0 = gsv * (1.f + __bfloat162float(args.norm_w[h0]));
    const float gf1 = gsv * (1.f + __bfloat162float(args.norm_w[h1]));
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt < NT) {
        const int tok = nt * 8 + 2 * t;
        const float y00 = acc[nt][0] * gf0, y01 = acc[nt][1] * gf0, y10 = acc[nt][2] * gf1, y11 = acc[nt][3] * gf1;
        float s0 = 0.f, s1 = 0.f;
        if (tok < n) {
          float* yr = args.ybuf + (size_t)(sl.route0 + tok) * H;
          yr[h0] = y00; yr[h1] = y10;
          s0 = y00 * y00 + y10 * y10;
        }
        if (tok + 1 < n) {
          float* yr = args.ybuf + (size_t)(sl.route0 + tok + 1) * H;
          yr[h0] = y01; yr[h1] = y11;
          s1 = y01 * y01 + y11 * y11;
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);
          if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);
        }
      }
    }
    if (!MOE_W8 && items == KCH && !(args.mode_hi & 1)) {
      consumer_bar();
      if (w == (id.gid & (NWARP - 1)) && lane == 0) { __threadfence(); red_release_add(args.doneB + id.slot, NCONS); }
    } else {
      __syncwarp();
      if (lane == 0) red_release_add(args.doneB + id.slot, 1);
    }
  }
}
__device__ __forceinline__ bool te_last_arrival(unsigned* ready, int w, int lane, int seq) {
  const unsigned epoch = (unsigned)seq + 1u;
  unsigned leader;
  // Full-warp entry; the owner predicate and the vote result are warp-uniform.
  asm volatile("{ .reg .u32 seen; .reg .pred lane0, owner, ready, all_ready;\n"
  " setp.eq.u32 lane0, %3, 0;\n"
  " @lane0 st.release.cta.shared::cta.u32 [%1], %4;\n"
  " bar.warp.sync 0xffffffff;\n"
  " setp.eq.u32 owner, %2, %5;\n"
  " @!owner bra.uni te_flags_done;\n"
  "te_flags_retry:\n"
  " ld.acquire.cta.shared::cta.u32 seen, [%6];\n"
  " setp.ge.u32 ready, seen, %4;\n"
  " vote.sync.all.pred all_ready, ready, 0xffffffff;\n"
  " @!all_ready bra.uni te_flags_retry;\n"
  " bar.warp.sync 0xffffffff;\n"
  "te_flags_done: selp.u32 %0, 1, 0, owner; }\n"
  : "=r"(leader) : "r"(smem_u32(ready + w)), "r"(w), "r"(lane), "r"(epoch),
  "r"(seq & (NCONS - 1)), "r"(smem_u32(ready + (lane & (NCONS - 1)))) : "memory");
  return leader != 0;
}
struct TailQ { uint64_t full, empty; int job; unsigned go; int seq[NCONS]; float sq[NCONS * CHUNK]; };
constexpr int TJ_PART = 0, TJ_DONEA = 1, TJ_DONEB = 2;
__device__ __forceinline__ int tail_job(int kind, int idx, int v) { return (idx << 10) | (kind << 8) | v; }
// Warp-uniform waits (as te_last_arrival): a divergent spin inside the range loop would cost it its uniform registers.
__device__ __forceinline__ void tail_post(TailQ* q, int w, int lane, int job) {   // this CTA's gather warp does the gpu-scope release
  const int j = q->seq[w];
  asm volatile("{ .reg .pred first, done, all_done;\n"
  " setp.eq.s32 first, %0, 0;\n"
  " @first bra.uni tp_ready;\n"
  "tp_retry:\n"
  " mbarrier.try_wait.parity.shared::cta.b64 done, [%1], %2;\n"
  " vote.sync.all.pred all_done, done, 0xffffffff;\n"
  " @!all_done bra.uni tp_retry;\n"
  "tp_ready: setp.eq.s32 first, %0, 0; }\n"
  :: "r"(j), "r"(smem_u32(&q->empty)), "r"((j - 1) & 1) : "memory");
  if (lane == 0) {
    if (w == 0) q->job = job;
    q->seq[w] = j + 1;
    mbar_arrive(smem_u32(&q->full));
  }
}
__device__ __forceinline__ void tail_sq_wait(TailQ* q, int w) {
  const int j = q->seq[w];
  asm volatile("{ .reg .pred first, done, all_done;\n"
  " setp.eq.s32 first, %0, 0;\n"
  " @first bra.uni tp_ready;\n"
  "tp_retry:\n"
  " mbarrier.try_wait.parity.shared::cta.b64 done, [%1], %2;\n"
  " vote.sync.all.pred all_done, done, 0xffffffff;\n"
  " @!all_done bra.uni tp_retry;\n"
  "tp_ready: setp.eq.s32 first, %0, 0; }\n"
  :: "r"(j), "r"(smem_u32(&q->empty)), "r"((j - 1) & 1) : "memory");
}
// The tile's last K group: the owner warp waits for the other groups' count, clears it and releases the other warps of the CTA.
__device__ __forceinline__ void tail_gate(int* cnt, int target, unsigned* go, int w, int lane, int seq) {
  asm volatile("{ .reg .u32 seen, zero; .reg .pred lane0, owner, ready, all_ready;\n"
  " setp.eq.u32 lane0, %1, 0;\n"
  " setp.eq.u32 owner, %0, %2;\n"
  " @!owner bra.uni tg_wait_go;\n"
  "tg_wait_cnt:\n"
  " ld.acquire.gpu.global.b32 seen, [%3];\n"
  " setp.ge.s32 ready, seen, %4;\n"
  " vote.sync.all.pred all_ready, ready, 0xffffffff;\n"
  " @!all_ready bra.uni tg_wait_cnt;\n"
  " mov.u32 zero, 0;\n"
  " @lane0 st.global.b32 [%3], zero;\n"
  " @lane0 st.release.cta.shared::cta.u32 [%5], %6;\n"
  " bra.uni tg_done;\n"
  "tg_wait_go:\n"
  " ld.acquire.cta.shared::cta.u32 seen, [%5];\n"
  " setp.ge.u32 ready, seen, %6;\n"
  " vote.sync.all.pred all_ready, ready, 0xffffffff;\n"
  " @!all_ready bra.uni tg_wait_go;\n"
  "tg_done: bar.warp.sync 0xffffffff; }\n"
  :: "r"(w), "r"(lane), "r"(seq & (NCONS - 1)), "l"(cnt), "r"(target), "r"(smem_u32(go)), "r"((unsigned)seq + 1u) : "memory");
}
__device__ __forceinline__ __nv_bfloat16 os6_swiglu_bf16(float gt, float up) {
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * gt));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
  return __float2bfloat16_rn((gt * inv) * up);
}
template<int FIXED_NT, bool WHOLE_TILE, int SUBSPLIT = 0>
__device__ __forceinline__ void smr23_end(const Args& args, const ItemId& id, const Slot& sl, int runtime_nt, int runtime_items,
int w, int lane, float (&acc)[NTMAX][4], int tseq, TailQ* tq) {
  const int NT=FIXED_NT ? FIXED_NT : runtime_nt;
  const int items=WHOLE_TILE ? KCH : runtime_items;
  const int g = lane >> 2, t = lane & 3, n = sl.n;
  if (items != KCH) {
    const int gid = id.gid;
    const int pslot = gid * NCONS + w;
    if constexpr ((SUBSPLIT & 4) != 0) {
      unsigned* pp = reinterpret_cast<unsigned*>(args.part) + (size_t)pslot * (PART_FLOATS / 2);
      if (id.kc + items != KCH) {
#pragma unroll
        for (int nt = 0; nt < NTMAX; ++nt) {
          if (nt >= NT) break;
          const int tok = nt * 8 + 2 * t;
          if (tok < n) {
            const __nv_bfloat162 packed = __floats2bfloat162_rn(acc[nt][0], acc[nt][2]);
            const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(pp + tok * 8 + g), "r"(bits) : "memory");
          }
          if (tok + 1 < n) {
            const __nv_bfloat162 packed = __floats2bfloat162_rn(acc[nt][1], acc[nt][3]);
            const unsigned bits = *reinterpret_cast<const unsigned*>(&packed);
            asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(pp + (tok + 1) * 8 + g), "r"(bits) : "memory");
          }
        }
        __syncwarp();
        return;
      }
      tail_gate(args.part_cnt + gid * NCONS, KCH - items, &tq->go, w, lane, tseq);
#pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt >= NT) break;
        const int tok = nt * 8 + 2 * t;
        if (tok < n) {
          unsigned bits;
          asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(bits) : "l"(pp + tok * 8 + g), "r"(0u) : "memory");
          const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
          acc[nt][0] += pair.x; acc[nt][2] += pair.y;
        }
        if (tok + 1 < n) {
          unsigned bits;
          asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;" : "=r"(bits) : "l"(pp + (tok + 1) * 8 + g), "r"(0u) : "memory");
          const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
          acc[nt][1] += pair.x; acc[nt][3] += pair.y;
        }
      }
    } else {
      float* pp = args.part + (size_t)pslot * PART_FLOATS;
#pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt >= NT) break;
        {
          const int tok = nt * 8 + 2 * t;
          if (tok < n) { red_add_f32(pp + tok * 16 + g, acc[nt][0]); red_add_f32(pp + tok * 16 + g + 8, acc[nt][2]); }
          if (tok + 1 < n) { red_add_f32(pp + (tok + 1) * 16 + g, acc[nt][1]); red_add_f32(pp + (tok + 1) * 16 + g + 8, acc[nt][3]); }
        }
      }
      __syncwarp();
      if (id.kc + items != KCH) { return; }
      tail_gate(args.part_cnt + gid * NCONS, KCH - items, &tq->go, w, lane, tseq);
#pragma unroll
      for (int nt = 0; nt < NTMAX; ++nt) {
        if (nt >= NT) break;
        {
          const int tok = nt * 8 + 2 * t;
          if (tok < n) { acc[nt][0] = atomicExch(pp + tok * 16 + g, 0.f); acc[nt][2] = atomicExch(pp + tok * 16 + g + 8, 0.f); }
          if (tok + 1 < n) { acc[nt][1] = atomicExch(pp + (tok + 1) * 16 + g, 0.f); acc[nt][3] = atomicExch(pp + (tok + 1) * 16 + g + 8, 0.f); }
        }
      }
    }
  }
  if (id.phase == 0) {
    const float gsv = args.gs13[sl.e];
    const int col = id.rt * (NCONS*8) + w * 8 + g;
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt >= NT) break;
      {
        const int tok = nt * 8 + 2 * t;
        const __nv_bfloat16 v0 = os6_swiglu_bf16(acc[nt][0] * gsv, acc[nt][2] * gsv);
        const __nv_bfloat16 v1 = os6_swiglu_bf16(acc[nt][1] * gsv, acc[nt][3] * gsv);
        __nv_bfloat16* row0 = args.inter + (((uint32_t)col / KCI) * args.rcap + sl.route0 + tok) * (uint32_t)RPITCH + (col & (KCI-1));
        if (tok < n) *row0 = v0;
        if (tok + 1 < n) row0[RPITCH] = v1;
      }
    }
    fence_proxy_async_global();
  } else {
    const float gsv = args.gs2[sl.e];
    const int h0 = id.rt * (NCONS*16) + w * 16 + g, h1 = h0 + 8;
    const float gf0 = gsv * (1.f + __bfloat162float(args.norm_w[h0]));
    const float gf1 = gsv * (1.f + __bfloat162float(args.norm_w[h1]));
    if (ssq_mode) tail_sq_wait(tq, w);
#pragma unroll
    for (int nt = 0; nt < NTMAX; ++nt) {
      if (nt >= NT) break;
      {
        const int tok = nt * 8 + 2 * t;
        const float y00 = acc[nt][0] * gf0, y01 = acc[nt][1] * gf0, y10 = acc[nt][2] * gf1, y11 = acc[nt][3] * gf1;
        __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(args.ybuf) + (uint32_t)((sl.route0 + tok) * H + h0);
        if (tok < n) { yr[0] = __float2bfloat16_rn(y00); yr[8] = __float2bfloat16_rn(y10); }
        if (tok + 1 < n) { yr[H] = __float2bfloat16_rn(y01); yr[H + 8] = __float2bfloat16_rn(y11); }
        float s0 = y00 * y00 + y10 * y10, s1 = y01 * y01 + y11 * y11;
        s0 = tok < n ? s0 : 0.f; s1 = tok + 1 < n ? s1 : 0.f;
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
          s0 += __shfl_xor_sync(0xffffffffu, s0, o);
          s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (g == 0) {
          if (ssq_mode) {
            if (tok < n) tq->sq[w * CHUNK + tok] = s0;
            if (tok + 1 < n) tq->sq[w * CHUNK + tok + 1] = s1;
          } else {
            if (tok < n) atomicAdd(args.sumsq + sl.route0 + tok, s0);
            if (tok + 1 < n) atomicAdd(args.sumsq + sl.route0 + tok + 1, s1);
          }
        }
      }
    }
  }
}
template <bool LARGE_M = false>
__device__ __forceinline__ void plan_sched(Sched& S, uint32_t* se_ptr, const Args& args, int M, int warp, int lane) {
  const int chunk = args.plan_chunk;
  const int c = S.cnt[lane];
  const uint32_t numer = (uint32_t)(c + chunk - 1);
  const uint32_t quot = __umulhi(numer,args.plan_chunk_inv);
  const int nch = quot + (numer - quot * (uint32_t)chunk >= (uint32_t)chunk);
  const int incl_c = __reduce_add_sync(0xffffffffu, c);
  const int incl_n = __reduce_add_sync(0xffffffffu, nch);
  const bool longest = ((args.mode >> 3) & 1) != 0;
  constexpr int kMaxSlots = LARGE_M ? MAX_SLOTS_WIDE : MAX_SLOTS;
  for (int expert = warp; expert < NLOCAL; expert += NWARP) {
    const int ce = __shfl_sync(0xffffffffu, c, expert);
    const int ne = __shfl_sync(0xffffffffu, nch, expert);
    const int off = __reduce_add_sync(0xffffffffu, lane < expert ? c : 0);
    const bool before = longest ? (c > ce || (c == ce && lane < expert)) : lane < expert;
    const int pre_n = __reduce_add_sync(0xffffffffu, before ? nch : 0);
    if (lane == 0) { S.off[expert] = off; S.pn[expert] = pre_n; }
    for (int q = pre_n + lane; q < pre_n + ne && q < kMaxSlots; q += 32)
    se_ptr[q] = (uint32_t)expert | ((uint32_t)min(chunk, ce - (q - pre_n) * chunk) << 5)
    | ((uint32_t)(off + (q - pre_n) * chunk) << 12);
  }
  if (warp == 0 && lane == 0) {
    S.off[32] = incl_c; S.pn[32] = incl_n;
    const int nsl = incl_n, G = args.grid;
    S.nsl = nsl; S.chunk = chunk;
    int lg = KCH == 16 ? 4 : 5;
    if constexpr (!LARGE_M) {
      if (nsl <= PART_SLOTS) {
        if (MOE_WIDE) while (lg > 2 && (long long)nsl * EXPERT_ITEMS < (long long)6 * G * (1 << lg)) --lg;
        if (args.plan_forced_log >= 0) lg = args.plan_forced_log;
      }
    }
    const int rg=args.plan_geometry[lg][0];
    const int rgt=(!LARGE_M && nsl <= PART_SLOTS) ? args.plan_geometry[lg][1] : rg;
    const int wave_slots=args.plan_geometry[lg][5];
    S.ntail=nsl ? min(nsl,max(1,wave_slots)) : 0;
    S.rg=rg; S.ra=args.plan_geometry[lg][2]; S.rb=args.plan_geometry[lg][3];
    S.rgt=rgt; S.rbt=(!LARGE_M && nsl <= PART_SLOTS) ? args.plan_geometry[lg][4] : S.rb;
    S.mix = (args.mode_hi >> 4) & 1;
    S.tail_code = nsl * ITEMS_A + (nsl - S.ntail) * (RT_B * KCH);
    S.nranges = nsl ? nsl * S.ra + (nsl - S.ntail) * S.rb + S.ntail * S.rbt : 0;
  }
}
__device__ __forceinline__ uint8_t local_of(int id, int start) {
  const int l = (id - start) & 255;
  return (uint8_t)(l < NLOCAL ? l : 255);
}
constexpr int TROW = 4112;
constexpr int TROW_BYTES = 4096;
constexpr int TINY_MAXM = 8;
constexpr int STRIPS_A = 512, STRIPS_B = 256;
// First range direct copy: eight route rows per warp iteration, four lanes per row.
__device__ __forceinline__ void stage_store(uint4* dst,uint4 v,int lane,uint32_t scratch) {
  const uint32_t s=scratch+(threadIdx.x>>5)*512;
  const uint32_t at=4*(((lane>>3)&3)|((lane&6)<<2)|((lane&1)<<6));
  __syncwarp();
  asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(s+at),"r"(v.x):"memory");
  asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(s+at+16),"r"(v.y):"memory");
  asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(s+at+128),"r"(v.z):"memory");
  asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(s+at+144),"r"(v.w):"memory");
  __syncwarp();
  *dst=lds128_a(s+lane*16);
}
__device__ __forceinline__ void first_rows(uint32_t dst, const __nv_bfloat16* x, const int16_t* routes, int route0, int n, int kc,
bool hot, uint32_t bar, int lane, bool bind = true) {
  const int rows = hot ? ((n + 7) & ~7) : n;
  const uint32_t col = (lane & 3) * 16, plane = rows * 128;
#pragma unroll 1
  for (int first = 0; first < rows; first += 8) {
    const int row = first + (lane >> 2);
    if (row < rows) {
      const bool valid = row < n;
      const uint32_t input_row = valid ? (uint16_t)routes[route0 + row] : 0;
      const char* srow = reinterpret_cast<const char*>(x) + (size_t)input_row * (H * 2) + (size_t)kc * (KCI * 2) + col;
      // SWIZZLE_128B permutes 16 B chunks by smem ADDRESS bits [7:9] (TMA and the wgmma descriptors both use the absolute address);
      // Stage row buffers are 128 B aligned, so the swizzle phase is ((dst >> 7) + row) & 7.
      const uint32_t base = hot ? row * 128 + (col ^ ((((dst >> 7) + row) & 7) * 16)) : row * BROW + col;
#pragma unroll 1
      for (int sector = 0; sector < 8; ++sector) {
        const uint32_t offset = hot ? (base ^ ((sector & 1) * 64)) + (sector >> 1) * plane : base + sector * 64;
        const uint32_t u=(col+sector*64)/4;
        const uint32_t z=8*((u>>3)&3)+2*((u>>5)&3)+((u>>2)&1);
#pragma unroll
        for(int q=0;q<4;++q) {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst+offset+4*q), "l"(srow-col+4*z+128*q), "r"(valid?4:0) : "memory");
        }
      }
    }
  }
  // raise the pending count before the deferred copy-completion arrival
  if (bind) asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void first_expect_weight(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
template <int SUBSPLIT = 0, bool LARGE_M = false>
__global__ void __launch_bounds__(THREADS, MOE_TINY ? 2 : MF_CTA_MIN) moe_stream_kernel(const __grid_constant__ Args args) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Sched S;
  __shared__ int fin_route[TOPK];
  __shared__ float fin_coef[TOPK];
  __shared__ int sync_flag;
  __shared__ volatile int tables_ready;
  __shared__ volatile int spec_pre, spec_bad, spec_skip;
  __shared__ volatile int stage_code[MAX_STAGES];
  __shared__ __align__(8) TailQ tq;
  constexpr int FIN_MAX_K = LARGE_M ? 128 : 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int stages = args.stages, M = args.M, R = M * TOPK;
  const int R_smem = LARGE_M ? 0 : R;
  const bool ids_early = MOE_OPTS && (args.mode & FLAG_IDS_EARLY) != 0;
  const bool prenorm = MOE_OPTS && (args.mode & FLAG_PRENORM) != 0;
  const int start = args.local_start_dev ? *args.local_start_dev : args.local_start;
  const uint32_t STAGE = (uint32_t)args.stage_bytes;
  const uint32_t sc0 = smem_u32(smem + stages * STAGE);
  uint8_t* tab = smem + stages * STAGE + (MOE_HELPER ? stages*PAIR*SC_ITEM_BYTES : mf_scratch_bytes(R_smem));
  uint8_t* loc8;
  int16_t* route_tok;
  int16_t* tok_route;
  uint32_t* se_ptr;
  if constexpr (!LARGE_M) {
    loc8 = MOE_WIDE && MF_ALIAS_TABLES ? smem + stages*STAGE : tab;
    route_tok = reinterpret_cast<int16_t*>(tab + (MOE_WIDE && MF_ALIAS_TABLES ? 0 : ((R+15)&~15)));
    tok_route = route_tok + ((R + 7) & ~7);
    se_ptr = S.se;
  } else {
    uint8_t* g_base = reinterpret_cast<uint8_t*>(args.part + (size_t)PART_TILES * NCONS * PART_FLOATS) + (size_t)blockIdx.x * 180224;
    loc8 = g_base;
    route_tok = reinterpret_cast<int16_t*>(g_base + 32768);
    tok_route = reinterpret_cast<int16_t*>(g_base + 98304);
    se_ptr = reinterpret_cast<uint32_t*>(g_base + 163840);
  }
  uint64_t* bars = reinterpret_cast<uint64_t*>(tab + (MOE_WIDE && MF_ALIAS_TABLES ? 0 : ((R_smem+15)&~15)) + 4 * ((R_smem + 7) & ~7));
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + MAX_STAGES), ready0 = smem_u32(bars + 2 * MAX_STAGES);
  const uint32_t cfull0 = MOE_HELPER ? ready0 : full0;
  int* work = args.ticket + 1;
  int* xn_ready = args.ticket + 2;
  int* rows_rdy = args.ticket + 3;
#if MOE_GATHER && MOE_TMA
  if (!ids_early && tid == 0) {
    for (int t = blockIdx.x; t < M; t += args.grid)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(args.x + (size_t)t * H), "r"((uint32_t)(H * 2)) : "memory");
  }
#endif
  if (tid == 32) {
    S.totF=M*4;
    if (args.plan_grid_inv) {
      const uint32_t lo=(uint32_t)blockIdx.x*(uint32_t)S.totF, hi=lo+S.totF;
      const uint32_t qlo=__umulhi(lo,args.plan_grid_inv), qhi=__umulhi(hi,args.plan_grid_inv);
      S.f_lo=qlo+(lo-qlo*(uint32_t)args.grid >= (uint32_t)args.grid);
      S.f_hi=qhi+(hi-qhi*(uint32_t)args.grid >= (uint32_t)args.grid);
    } else {
      S.f_lo=range_lo(blockIdx.x,S.totF,args.grid);
      S.f_hi=range_lo(blockIdx.x+1,S.totF,args.grid);
    }
  }
  if (tid < NLOCAL) S.cnt[tid] = 0;
  if (tid < NCONS) tq.seq[tid] = 0;
  if (tid == 0) {
    tables_ready = 0; spec_pre = 0; spec_bad = 0; spec_skip = -1;
    tq.go = 0;
    mbar_init(smem_u32(&tq.full), NCONS);
    mbar_init(smem_u32(&tq.empty), 1u);
    for (int s = 0; s < stages; ++s) {
      mbar_init(full0 + 8 * s, MOE_TMA ? 1u : 32u);
      mbar_init(empty0 + 8 * s, NWARP);
      if constexpr (SUBSPLIT & 1) mbar_init(full0 + 32 + 8 * s, NWARP);
      if (MOE_HELPER) mbar_init(ready0 + 8 * s, 1u);
    }
    fence_mbar_init();
  }
  __syncthreads();
  if ((args.mode & (1 << 30)) && !(args.mode_hi & 4096)) DL_PDL_ENTRY();
  const int alter = (ids_early && (args.mode & FLAG_SPECTEST)) ? 1 : 0;
  for (int base = warp * 32; base < R; base += 4 * THREADS) {
    int idv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = base + j * THREADS + lane;
      idv[j] = r < R ? __ldcg(args.topk_ids + r) : 0;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = base + j * THREADS + lane;
      const uint8_t l = r < R ? local_of(idv[j] ^ alter, start) : (uint8_t)255;
      if (r < R) loc8[r] = l;
      const uint32_t m = __match_any_sync(0xffffffffu, (unsigned)l);
      if (l != 255 && lane == __ffs(m) - 1) atomicAdd(&S.cnt[l], __popc(m));
    }
  }
  __syncthreads();
  if (warp < NWARP) plan_sched<LARGE_M>(S, se_ptr, args, M, warp, lane);
  __syncthreads();
  if ((args.mode & (1 << 30)) && (args.mode_hi & 4096)) DL_PDL_ENTRY();
  if (warp == NWARP) {
    unsigned diet_issue; asm volatile("{.reg .pred p;elect.sync _|p,0xffffffff;selp.u32 %0,1,0,p;}" : "=r"(diet_issue));
#if MOE_TMA
    const uint64_t pol = policy_evict_first();
#endif
    constexpr bool kStaticProd = (SUBSPLIT & 2) != 0;
    const bool skip_w = kStaticProd ? false : ((args.mode & 2) != 0);
    int s = 0, rnd = 0;
    int nxt = 0;
    const int grab_k = kStaticProd ? 1 : (((args.mode >> 20) & 15) ? ((args.mode >> 20) & 15) : 2);
    const int hot_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;
    (void)hot_min;
    const unsigned grab_lim = 0x00FFFFFFu | (unsigned)args.grid;
    const bool bitem = kStaticProd ? true : !(args.mode_hi & 4);
    const int claim0 = kStaticProd ? args.grid : (((args.mode >> 2) & 1) ? args.grid : 0);
    if (lane == 0) nxt = claim0 ? (int)blockIdx.x : atomicAdd(work, 1);
    int w_slot = -1, rdy_slot = -1, rows_slot = -1;
    Slot wsl{};
    uint32_t rdy_mask = 0;
    bool tabs = false;
    const __nv_bfloat16* xsrc = prenorm ? args.xn : args.x;
    int r_res = -1, i_res = 0;
    if (ids_early || prenorm || MOE_GATHER) {
      const int w9f = 9, w9early = 1 + ((w9f >> 4) & 3);
      const uint8_t* ws_late = nullptr;
      const int r0 = __shfl_sync(0xffffffffu, nxt, 0);
      if (!(w9f & 128) && lane == 0) nxt = claim0 + atomicAdd(work, 1);
      int k = 0, n0 = 0, rt0 = 0, kc0 = 0, route00 = 0, sl0 = 0;
      const bool pre_direct = MOE_SLOTROWS && MOE_TMA && !prenorm && !ids_early;
      const bool first_direct = DW_FG && MOE_TMA && !prenorm && !ids_early;   // first range rows straight from x
#if MOE_TMA
      if (r0 < S.nranges) {
        const int c0 = range_first_code<kStaticProd>(S, r0);
        const ItemId d0 = decode_code(S, c0);
        if (!d0.phase) {
          const Slot w0 = decode_slot(se_ptr, d0.slot);
          n0 = w0.n; rt0 = d0.rt; kc0 = d0.kc; route00 = w0.route0; sl0 = d0.slot;
          k = min(stages * PAIR, range_size(S, c0));
          const uint8_t* ws0 = args.bank + ((size_t)w0.e * EXPERT_ITEMS + (size_t)d0.rt * KCH + d0.kc) * ITEM_BYTES;
          ws_late = ws0;
          if (lane == 0) {
            for (int i = 0; i < k; ++i) {
              const int st = i / PAIR, sub = i % PAIR;
              if (sub == 0) {
                stage_code[st] = c0 + i;
                if (first_direct) first_expect_weight(full0 + 8 * st, PAIR * (skip_w ? 0u : (uint32_t)ITEM_BYTES));
                else mbar_arrive_expect_tx(full0 + 8 * st, PAIR * ((skip_w ? 0u : (uint32_t)ITEM_BYTES) + (uint32_t)(MOE_WG ? ((n0 + 7) & ~7) * RB
                : (MOE_WGHOT && ((n0 + 7) >> 3) >= MF_HOT_MIN) ? ((n0 + 7) & ~7) * ROW_BYTES : n0 * ((MOE_GATHER && !pre_direct) ? BROW : ROW_BYTES))));
              }
              if (!skip_w && !(first_direct && (w9f & 8) && i >= w9early)) tma_load_1d_hint(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR), ws0 + (size_t)i * ITEM_BYTES,
              ITEM_BYTES, full0 + 8 * st, pol);
            }
          }
          __syncwarp();
        }
      }
#endif
      __syncwarp();
      if ((w9f & 128) && lane == 0) nxt = claim0 + atomicAdd(work, 1);
      if (lane == 0) spec_pre = 1;
      if (ids_early) griddep_wait();
      while (!tables_ready) __nanosleep(32);
      __threadfence_block();
      tabs = true;
      const bool bad = spec_bad != 0;
      const int rows_target = first_direct ? 0 : MOE_GATHER ? S.off[NLOCAL] : (prenorm ? M : 0);
      if (rows_target > 0) {
        if (lane == 0) while (ld_acquire(xn_ready) < rows_target) __nanosleep(16);
        __syncwarp();
        (void)ld_acquire(xn_ready);
      }
      if (!(first_direct && (w9f & 4))) fence_proxy_async_global();
      if (first_direct && (w9f & 1) && lane == 0) spec_skip = 0;
#if MOE_TMA
      if (k > 0) {
        for (int i = 0; i < k; ++i) {
          const int st = i / PAIR, sub = i % PAIR;
          if (first_direct) {   // per-row cp.async into the stage, registered on its mbarrier; lane 0 is sole producer arrival
            first_rows(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES, args.x, route_tok, route00, bad ? 0 : n0, kc0 + i,
            !bad && MOE_WGHOT && ((n0 + 7) >> 3) >= MF_HOT_MIN, full0 + 8 * st, lane, !(w9f & 2));
            if (!(w9f & 2)) {
              __syncwarp();
              if (lane == 0) mbar_arrive(full0 + 8 * st);
            }
          } else if (pre_direct) {
            if (lane < n0)
            tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES + lane * BROW,
            args.x + (size_t)route_tok[route00 + lane] * H + (kc0 + i) * KCI, ROW_BYTES, full0 + 8 * st);
          } else {
            const __nv_bfloat16* g0 = args.xn + ((size_t)(kc0 + i) * args.rcap + route00) * RPITCH;
#if MOE_WGHOT
            if (((n0 + 7) >> 3) >= MF_HOT_MIN) {
              if (lane == 0) {
                if (bad) tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES, args.bank, ((n0+7)&~7)*ROW_BYTES, full0 + 8 * st);
                else {
                  const uint32_t dst = smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES;
#pragma unroll
                  for (int q = 0; q < 4; ++q)
                  tma_load_3d(dst + q * ((n0+7)&~7) * 128, &args.tm_x[(n0-1)/8], q*64, route00, kc0+i, full0+8*st);
                }
              }
            } else
#endif
            if (lane == 0) tma_load_1d(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR) + ITEM_BYTES,
            bad ? (const void*)args.bank : (const void*)g0, (uint32_t)n0 * BROW, full0 + 8 * st);
          }
        }
        if (first_direct && (w9f & 2)) {
          for (int i = 0; i < k; i += PAIR) {
            const int st = i / PAIR;
            asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" :: "r"(full0 + 8 * st) : "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(full0 + 8 * st);
          }
        }
        if (first_direct && (w9f & 8) && lane == 0 && !skip_w) {
          for (int i = w9early; i < k; ++i) {
            const int st = i / PAIR, sub = i % PAIR;
            tma_load_1d_hint(smem_u32(smem + st * STAGE) + sub * (STAGE / PAIR), ws_late + (size_t)i * ITEM_BYTES, ITEM_BYTES, full0 + 8 * st, pol);
          }
        }
      }
      (void)rt0;
#endif
      const int kst = k / PAIR;
      if (lane == 0) spec_skip = bad ? kst : 0;
      s = kst == stages ? 0 : kst;
      rnd = kst == stages ? 1 : 0;
      r_res = r0;
      i_res = bad ? 0 : k;
    }
#pragma unroll 1
    while (true) {
      int r, i0 = 0;
      bool grabbed = false;
      if (r_res >= 0) {
        r = r_res; i0 = i_res; r_res = -1;
        grabbed = true;
        if (r >= S.nranges) break;
      } else {
        r = __shfl_sync(0xffffffffu, nxt, 0);
        if (r >= S.nranges) break;
      }
      const int code0 = range_first_code<kStaticProd>(S, r);
      const ItemId id = decode_code(S, code0);
      if (id.slot != w_slot) { wsl = decode_slot(se_ptr, id.slot); w_slot = id.slot; }
      const uint8_t* wsrc = args.bank + ((size_t)wsl.e * EXPERT_ITEMS + (id.phase ? ITEMS_A : 0) + (size_t)id.rt * KCH + id.kc) * ITEM_BYTES;
      bool direct = false;
      if (!id.phase) {
        if (!tabs) {
          while (!tabs) { tabs = tables_ready != 0; if (!tabs) __nanosleep(64); }
          __threadfence_block();
        }
      } else {
        if (id.slot != rdy_slot) { rdy_slot = id.slot; rdy_mask = 0; }
      }
      if (!id.phase && rows_slot < 0 && i0 > 0 && ((9) & 64)) direct = true;
      else if (!id.phase && rows_slot < 0) {   // use gathered rows once published; otherwise copy rows directly from x
        int v = 0;
        if (lane == 0) v = ld_acquire(xn_ready);
        v = __shfl_sync(0xffffffffu, v, 0);
        if (v >= S.off[NLOCAL]) { fence_proxy_async_global(); rows_slot = 0; }
        else direct = true;
      }
      const __nv_bfloat16* rsrc = (id.phase ? args.inter : args.xn) + ((size_t)id.kc * args.rcap + wsl.route0) * RPITCH;
      size_t rstep = (size_t)args.rcap * RPITCH;
      uint32_t rbytes = (uint32_t)wsl.n * BROW;
      if (direct) {
        rsrc = args.x + (size_t)route_tok[wsl.route0 + min(lane, wsl.n - 1)] * H + id.kc * KCI;
        rstep = KCI;
        rbytes = (uint32_t)wsl.n * ROW_BYTES;
      }
#if MOE_WGHOT
      const bool hot = ((wsl.n + 7) >> 3) >= MF_HOT_MIN;
      if (hot) rbytes = ((wsl.n+7)&~7)*ROW_BYTES;
#endif
      const uint32_t tx = (skip_w ? 0u : (uint32_t)ITEM_BYTES) + rbytes;
      const int rs = range_size(S, code0);
      wsrc += (size_t)i0 * ITEM_BYTES;
      rsrc += i0 * rstep;
#pragma unroll 1
      for (int i = i0; i < rs; i += PAIR) {
        if (!grabbed && (rs - i <= grab_k || i + PAIR >= rs)) { if (lane == 0) nxt = claim0 + atom_grab(work, grab_lim); grabbed = true; }
#if MOE_TMA
        if constexpr (SUBSPLIT & 1) {
          if (rnd > 0) mbar_wait(full0 + 32 + 8 * s, (rnd - 1) & 1);
          const uint32_t sbase = smem_u32(smem + s * STAGE);
          if (diet_issue) {
            if (DW_FG && direct) first_expect_weight(full0 + 8 * s, skip_w ? 0u : (uint32_t)ITEM_BYTES);
            else mbar_arrive_expect_tx(full0 + 8 * s, tx);
            if (!skip_w) tma_load_1d_hint(sbase, wsrc, 16384, full0 + 8 * s, pol);
          }
          __syncwarp();
          if (id.phase && (bitem || i == i0)) {
            const uint32_t nb = bitem ? (((1u << PAIR) - 1u) << (id.kc + i))
            : ((rs == 32 ? 0xffffffffu : ((1u << rs) - 1u)) << id.kc);
            if ((rdy_mask & nb) != nb) {
              while (true) {
                int v=NCONS;
                if(lane < KCH) {
#pragma unroll
                  for(int q=0;q<2;++q) v=min(v,ld_acquire(args.doneA+id.slot*RT_A+lane*2+q));
                }
                rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
                if ((rdy_mask & nb) == nb) break;
                __nanosleep(32);
              }
              fence_proxy_async_global();
            }
          }
          if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
          if (lane == 0) stage_code[s] = code0 + i;
          __syncwarp();
          if (diet_issue && !skip_w) {
            tma_load_1d_hint(sbase + 16384, wsrc + 16384, ITEM_BYTES - 16384, full0 + 8 * s, pol);
          }
          if (direct) {
            first_rows(sbase + ITEM_BYTES, args.x, route_tok, wsl.route0, wsl.n, id.kc + i,
            MOE_WGHOT && ((wsl.n + 7) >> 3) >= MF_HOT_MIN, full0 + 8 * s, lane);
            __syncwarp();
            if (lane == 0) mbar_arrive(full0 + 8 * s);
          }
#if MOE_WGHOT
          else if (hot) {
            if (diet_issue) {
              const uint32_t dst = sbase + ITEM_BYTES;
              const CUtensorMap* map = id.phase ? &args.tm_in[(wsl.n-1)/8] : &args.tm_x[(wsl.n-1)/8];
#pragma unroll
              for (int q = 0; q < 4; ++q)
              tma_load_3d(dst + q * ((wsl.n+7)&~7) * 128, map, q*64, wsl.route0, id.kc+i, full0+8*s);
            }
          }
#endif
          else {
            if (diet_issue) tma_load_1d(sbase + ITEM_BYTES, rsrc, rbytes, full0 + 8 * s);
          }
        } else
#endif
        {
          if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
          const uint32_t sbase = smem_u32(smem + s * STAGE);
          if (lane == 0) stage_code[s] = code0 + i;
          __syncwarp(); // publish lane-0 metadata before the elected lane releases FULL
#if MOE_TMA
          if (diet_issue) {
            if (DW_FG && direct) first_expect_weight(full0 + 8 * s, PAIR * (skip_w ? 0u : (uint32_t)ITEM_BYTES));   // rows loaded via cp.async
            else mbar_arrive_expect_tx(full0 + 8 * s, PAIR * tx);
            if (!skip_w)
            for (int sub = 0; sub < PAIR; ++sub)
            tma_load_1d_hint(sbase + sub * (STAGE / PAIR), wsrc + (size_t)sub * ITEM_BYTES, ITEM_BYTES, full0 + 8 * s, pol);
          }
          __syncwarp();
          // Weight bytes are already in flight; inter reads still require doneA.
          if (id.phase && (bitem || i == i0)) {
            const uint32_t nb = bitem ? (((1u << PAIR) - 1u) << (id.kc + i))
            : ((rs == 32 ? 0xffffffffu : ((1u << rs) - 1u)) << id.kc);
            if ((rdy_mask & nb) != nb) {
              while (true) {
                int v=NCONS;
                if(lane < KCH) {
#pragma unroll
                  for(int q=0;q<2;++q) v=min(v,ld_acquire(args.doneA+id.slot*RT_A+lane*2+q));
                }
                rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
                if ((rdy_mask & nb) == nb) break;
                __nanosleep(32);
              }
              fence_proxy_async_global();
            }
          }
#pragma unroll
          for (int sub = 0; sub < PAIR; ++sub) {
            if (direct) {
              first_rows(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, args.x, route_tok, wsl.route0, wsl.n, id.kc + i + sub,
              MOE_WGHOT && ((wsl.n + 7) >> 3) >= MF_HOT_MIN, full0 + 8 * s, lane);
            }
#if MOE_WGHOT
            else if (hot) {
              if (diet_issue) {
                const uint32_t dst = sbase + sub * (STAGE / PAIR) + ITEM_BYTES;
                const CUtensorMap* map = id.phase ? &args.tm_in[(wsl.n-1)/8] : &args.tm_x[(wsl.n-1)/8];
#pragma unroll
                for (int q = 0; q < 4; ++q)
                tma_load_3d(dst + q * ((wsl.n+7)&~7) * 128, map, q*64, wsl.route0, id.kc+i+sub, full0+8*s);
              }
            }
#endif
            else {
              if (diet_issue) tma_load_1d(sbase + sub * (STAGE / PAIR) + ITEM_BYTES, rsrc + sub * rstep, rbytes, full0 + 8 * s);
            }
          }
          if (direct) { __syncwarp(); if (lane == 0) mbar_arrive(full0 + 8 * s); }   // after every lane's cp.async registration
#else
          // Weight bytes are already in flight; inter reads still require doneA.
          if (id.phase && (bitem || i == i0)) {
            const uint32_t nb = bitem ? (((1u << PAIR) - 1u) << (id.kc + i))
            : ((rs == 32 ? 0xffffffffu : ((1u << rs) - 1u)) << id.kc);
            if ((rdy_mask & nb) != nb) {
              while (true) {
                int v=NCONS;
                if(lane < KCH) {
#pragma unroll
                  for(int q=0;q<2;++q) v=min(v,ld_acquire(args.doneA+id.slot*RT_A+lane*2+q));
                }
                rdy_mask = __ballot_sync(0xffffffffu, v >= NCONS);
                if ((rdy_mask & nb) == nb) break;
                __nanosleep(32);
              }
              fence_proxy_async_global();
            }
          }
          if (!skip_w)
          for (int c = lane; c < ITEM_BYTES / 16; c += 32) cp_async16(sbase + c * 16, wsrc + c * 16);
          for (int c = lane; c < (int)(rbytes / 16); c += 32)
          cp_async16(sbase + ITEM_BYTES + c * 16, reinterpret_cast<const uint8_t*>(rsrc) + c * 16);
          __syncwarp();
          __threadfence_block();
          cp_async_mbar_arrive_noinc(full0 + 8 * s);
#endif
        }
        wsrc += (size_t)PAIR * ITEM_BYTES;
        rsrc += PAIR * rstep;
        if (++s == stages) { s = 0; ++rnd; }
      }
    }
    if constexpr (SUBSPLIT & 1) {
      if (rnd > 0) mbar_wait(full0 + 32 + 8 * s, (rnd - 1) & 1);
    }
    if (rnd > 0) mbar_wait(empty0 + 8 * s, (rnd - 1) & 1);
    if (lane == 0) stage_code[s] = -1;
    __syncwarp();
#if MOE_TMA
    if (lane == 0) mbar_arrive(full0 + 8 * s);
#else
    __threadfence_block();
    mbar_arrive(full0 + 8 * s);
#endif
  } else if (DW_FG && warp == NWARP + 1) {
    // Dedicated auxiliary warp handles CTA-wide TailQ releases and sum-of-squares accumulation.
    while (!tables_ready) __nanosleep(32);
    __threadfence_block();
    if (MOE_GATHER && !prenorm) {
      const int nrg = 0;
      int gdone = 0;
#pragma unroll 1
      for (int r = blockIdx.x; r < nrg; r += args.grid) {
        const uint4* xr = reinterpret_cast<const uint4*>(args.x + (size_t)route_tok[r] * H);
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
          uint4 v[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] = xr[lane + 32 * (8 * h + j)];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int vt = lane + 32 * (8 * h + j);
            stage_store(reinterpret_cast<uint4*>(args.xn + ((size_t)(vt / (KCI/8)) * args.rcap + r) * RPITCH + (vt % (KCI/8)) * 8),v[j],lane,sc0);
          }
        }
        ++gdone;
      }
      if (gdone) {
        fence_proxy_async_global();
        __syncwarp();
        if (lane == 0) { __threadfence(); red_release_add(xn_ready, gdone); }
      }
    }
#pragma unroll 1
    for (int j = 0; ; ++j) {
      mbar_wait(smem_u32(&tq.full), j & 1);
      const int job = tq.job;
      if (job < 0) break;
      const int kind = (job >> 8) & 3, idx = job >> 10;
      if (ssq_mode && kind == TJ_DONEB) {
        const Slot ss = decode_slot(se_ptr, idx);
        for (int r = lane; r < ss.n; r += 32) {
          float total = 0.f;
#pragma unroll
          for (int sw = 0; sw < NCONS; ++sw) total += tq.sq[sw * CHUNK + r];
          if constexpr ((SUBSPLIT & 4) != 0) {
            asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(args.sumsq + ss.route0 + r), "f"(total) : "memory");
          } else {
            atomicAdd(args.sumsq + ss.route0 + r, total);
          }
        }
      }
      __syncwarp();
      if (lane == 0) {
        // All scratch reads and warp atomics precede reuse and DONEB publication.
        mbar_arrive(smem_u32(&tq.empty));
        red_release_add((kind == TJ_PART ? args.part_cnt : kind == TJ_DONEA ? args.doneA : args.doneB) + idx, job & 255);
      }
    }
#if MOE_HELPER
  } else if (warp == NWARP + 1) {
    int s = 0;
    uint32_t ph = 0;
    const uint32_t smem0 = smem_u32(smem);
#pragma unroll 1
    while (true) {
      mbar_wait(full0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code >= 0) {
#pragma unroll
        for (int sub = 0; sub < PAIR; ++sub) {
          const uint32_t src = smem0 + s * STAGE + sub * (STAGE / PAIR) + ITEM_CODE_BYTES;
          const uint32_t dst = sc0 + (s * PAIR + sub) * SC_ITEM_BYTES;
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int grp = q * 32 + lane;
            const uint4 b = lds128_a(src + grp * 16);
#if MF_DUP
            uint32_t f[16];
#pragma unroll
            for (int j=0; j<16; ++j) f[j] = prmt(word_of(b,j>>2),0u,0x4040u+(j&3)*0x0101u)*16u+SCALE_BASE2;
#pragma unroll
            for (int q=0; q<4; ++q)
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst+grp*64+q*16),"r"(f[q*4]),"r"(f[q*4+1]),"r"(f[q*4+2]),"r"(f[q*4+3]) : "memory");
#else
            uint32_t o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = prmt(word_of(b, j >> 1), 0u, (j & 1) ? 0x4342u : 0x4140u) * 16u + SCALE_BASE2;
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst + grp * 32 + 16), "r"(o[4]), "r"(o[5]), "r"(o[6]), "r"(o[7]) : "memory");
#endif
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(ready0 + 8 * s);
      if (code < 0) break;
      if (++s == stages) { s = 0; ph ^= 1; }
    }
#endif
  } else {
    auto build_tables = [&]() {
      int (*tb_cnt)[NLOCAL]=reinterpret_cast<int(*)[NLOCAL]>(smem+stages*STAGE+((R_smem+15)&~15));
      for (int r = tid; r < R; r += NWARP * 32) tok_route[r] = -1;
      for (int i = tid; i < NWARP * NLOCAL; i += NWARP * 32) (&tb_cnt[0][0])[i] = 0;
      consumer_bar();
      const int nch = (R + 31) / 32, per = (nch + NWARP - 1) / NWARP;
      const int c0 = min(warp * per, nch), c1 = min(c0 + per, nch);
      const uint32_t lt = (1u << lane) - 1u;
      for (int c = c0; c < c1; ++c) {
        const int r = c * 32 + lane;
        const int l = r < R ? (int)loc8[r] : 255;
        const uint32_t m = __match_any_sync(0xffffffffu, l);
        if (l != 255 && (m & lt) == 0) tb_cnt[warp][l] += __popc(m);
        __syncwarp();
      }
      consumer_bar();
      if (tid < NLOCAL) {
        int acc = S.off[tid];
        for (int w2 = 0; w2 < NWARP; ++w2) { const int v = tb_cnt[w2][tid]; tb_cnt[w2][tid] = acc; acc += v; }
      }
      consumer_bar();
      // Pack 5-bit local expert in bits [11:15] when total local routes fit in 11 bits (always true for M <= 256);
      // store the unshifted 13-bit route index (0..8191) when M > 256 exceeds 2048 local routes.
      const bool pack_lo = !LARGE_M || S.off[NLOCAL] <= 2048;
      for (int c = c0; c < c1; ++c) {
        const int r = c * 32 + lane;
        const int l = r < R ? (int)loc8[r] : 255;
        const uint32_t m = __match_any_sync(0xffffffffu, l);
        if (l != 255) {
          const int pos = tb_cnt[warp][l] + __popc(m & lt);
          route_tok[pos] = (int16_t)(r / TOPK);
          if constexpr (!LARGE_M) {
            tok_route[r] = (int16_t)(pos | (l << 11));
          } else {
            tok_route[r] = (int16_t)(pack_lo ? ((uint16_t)pos | ((uint16_t)l << 11)) : (uint16_t)pos);
          }
        }
        __syncwarp();
        if (l != 255 && (m & lt) == 0) tb_cnt[warp][l] += __popc(m);
        __syncwarp();
      }
      consumer_bar();
    };
    build_tables();
    if (ids_early) {
      griddep_wait();
      const int start2 = args.local_start_dev ? __ldcg(args.local_start_dev) : args.local_start;
      bool diff = false;
      for (int r = tid; r < R; r += NWARP * 32) diff |= local_of(__ldcg(args.topk_ids + r), start2) != loc8[r];
      if (diff) spec_bad = 1;
      consumer_bar();
      if (spec_bad) {
        while (!spec_pre) __nanosleep(32);
        __threadfence_block();
        if (tid < NLOCAL) S.cnt[tid] = 0;
        consumer_bar();
        for (int r = tid; r < R; r += NWARP * 32) {
          const uint8_t l = local_of(__ldcg(args.topk_ids + r), start2);
          loc8[r] = l;
          if (l != 255) atomicAdd(&S.cnt[l], 1);
        }
        consumer_bar();
        if (warp < NWARP) plan_sched<LARGE_M>(S, se_ptr, args, M, warp, lane);
        consumer_bar();
        build_tables();
      }
    }
    if (tid == 0) { __threadfence_block(); tables_ready = 1; }
    {
      __shared__ float pn_red[NWARP];
      const int nr = S.off[NLOCAL];
      int done = 0;
      int rbeg = DW_FG ? nr : (int)blockIdx.x;   // vector gather handles route rows when DW_FG is active
#pragma unroll 1
      for (int r0 = blockIdx.x; r0 < nr; r0 += 4 * args.grid) {
        uint4 v[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) if (r0 + b * args.grid < nr) v[b] = *reinterpret_cast<const uint4*>(args.x + (size_t)route_tok[r0 + b * args.grid] * H + tid * 8);
#pragma unroll
        for (int b = 0; b < 4; ++b) if (r0 + b * args.grid < nr) { stage_store(reinterpret_cast<uint4*>(args.xn + ((size_t)warp * args.rcap + r0 + b * args.grid) * RPITCH + lane * 8),v[b],lane,sc0); ++done; }
      }
      for (int r = rbeg; r < nr; r += args.grid) {
        const int tk = route_tok[r];
        uint4 vv[SPW];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          vv[h] = *reinterpret_cast<const uint4*>(args.x + (size_t)tk * H + (tid + h * NWARP * 32) * 8);
          const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
#pragma unroll
          for (int q = 0; q < 4; ++q) { const float2 a2 = __bfloat1622float2(xv2[q]); ss += a2.x * a2.x + a2.y * a2.y; }
        }
        if (prenorm) {
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          if (lane == 0) pn_red[warp] = ss;
          consumer_bar();
          float tot = 0.f;
#pragma unroll
          for (int q = 0; q < NWARP; ++q) tot += pn_red[q];
          consumer_bar();
          const float rr = rsqrtf(tot * (1.0f / H) + args.pre_eps);
#pragma unroll
          for (int h = 0; h < SPW; ++h) {
            const uint4 wv = *reinterpret_cast<const uint4*>(args.pre_w + (tid + h * NWARP * 32) * 8);
            const __nv_bfloat162* xv2 = reinterpret_cast<const __nv_bfloat162*>(&vv[h]);
            const __nv_bfloat162* wv2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            uint4 o;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float2 a2 = __bfloat1622float2(xv2[q]), wf = __bfloat1622float2(wv2[q]);
              o2[q] = __floats2bfloat162_rn(a2.x * rr * (1.f + wf.x), a2.y * rr * (1.f + wf.y));
            }
            vv[h] = o;
          }
        }
#pragma unroll
        for (int h = 0; h < SPW; ++h) {
          const int vt = tid + h * NWARP * 32;
          stage_store(reinterpret_cast<uint4*>(args.xn + ((size_t)(vt / (KCI/8)) * args.rcap + r) * RPITCH + (vt % (KCI/8)) * 8),vv[h],lane,sc0);
        }
        ++done;
      }
      if (done) {
        fence_proxy_async_global();
        consumer_bar();
        if (tid == 0) { __threadfence(); red_release_add(xn_ready, done); }
      }
    }
    const int w = warp;
    int s = 0;
    uint32_t ph = 0;
    if (ids_early || prenorm || MOE_GATHER) {
      while (spec_skip < 0) __nanosleep(32);
      const int sk = spec_skip;
      for (int i = 0; i < sk; ++i) {
        mbar_wait(cfull0 + 8 * s, ph);
        __syncwarp();
        if (lane == 0) {
          if constexpr (SUBSPLIT & 1) mbar_arrive(full0 + 32 + 8 * s);
          mbar_arrive(empty0 + 8 * s);
        }
        if (++s == stages) { s = 0; ph ^= 1; }
      }
    }
    const LaneOff lo_off = lane_offsets(w, lane,args.kmsk,args.ksb);
    const int wg_nt_min = ((args.mode >> 4) & 15) ? ((args.mode >> 4) & 15) : 5;
    const uint32_t smem0 = smem_u32(smem);
    int cur_slot = -1, NT = 1, te_seq = 0;
    Slot sl{};
#pragma unroll 1
    while (true) {
      mbar_wait(cfull0 + 8 * s, ph);
      const int code = stage_code[s];
      if (code < 0) break;
      const ItemId id = decode_code(S, code);
      if (id.slot != cur_slot) { sl = decode_slot(se_ptr, id.slot); cur_slot = id.slot; NT = (sl.n + 7) >> 3; }
      const int rs = range_size(S, code);
      const int got = rs - (code & (rs - 1));
      float acc[NTMAX][4];
      if (((SUBSPLIT & 2) == 0) && (args.mode & 1)) { // Standalone wide dispatch always computes when static compute bit is set.
#pragma unroll
        for(int a=0;a<8;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<0, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==1) {
#pragma unroll
        for(int a=0;a<1;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<1, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==2) {
#pragma unroll
        for(int a=0;a<2;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<2, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==3) {
#pragma unroll
        for(int a=0;a<3;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<3, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==4) {
#pragma unroll
        for(int a=0;a<4;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<4, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==5) {
#pragma unroll
        for(int a=0;a<5;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<5, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==6) {
#pragma unroll
        for(int a=0;a<6;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<6, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else if (NT==7) {
#pragma unroll
        for(int a=0;a<7;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<7, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      else {
#pragma unroll
        for(int a=0;a<8;++a) {
#pragma unroll
          for(int b=0;b<4;++b) acc[a][b]=0.f;
        }
        run_range<8, SUBSPLIT>(got, s, ph, stages, STAGE, smem0, sc0, cfull0, empty0, lo_off, lane, acc, wg_nt_min);
      }
      smr23_end<0, false, SUBSPLIT>(args, id, sl, NT, got, w, lane, acc, te_seq, &tq);
      __syncwarp();
      tail_post(&tq, w, lane, id.kc + got != KCH ? tail_job(TJ_PART, id.gid * NCONS, got)
      : id.phase ? tail_job(TJ_DONEB, id.slot, NCONS) : tail_job(TJ_DONEA, id.slot * RT_A + id.rt, NCONS));
      ++te_seq;
    }
    tail_post(&tq, warp, lane, -1);
    {
      int* fin_r = reinterpret_cast<int*>(smem);
      float* fin_c = reinterpret_cast<float*>(smem + FIN_MAX_K * TOPK * sizeof(int));
      consumer_bar();
      const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;
      const int nf = row_hi - row_lo;
      const bool pack_lo = !LARGE_M || S.off[NLOCAL] <= 2048;
#pragma unroll 1
      for (int p = tid; p < nf * TOPK; p += NWARP * 32) {
        const int tok = row_lo + p / TOPK, k = p % TOPK;
        const uint16_t tr = (uint16_t)tok_route[tok * TOPK + k];
        int r;
        if constexpr (!LARGE_M) {
          r = tr != 0xFFFFu ? (int)(tr & 2047u) : -1;
        } else {
          r = tr != 0xFFFFu ? (pack_lo ? (int)(tr & 2047u) : (int)tr) : -1;
        }
        float coef = 0.f;
        if (r >= 0) {
          int lo;
          if constexpr (!LARGE_M) {
            lo = (int)(tr >> 11);
          } else if (pack_lo) {
            lo = (int)(tr >> 11);
          } else {
            int blo = 0, bhi = NLOCAL - 1;
            while (blo < bhi) {
              const int mid = (blo + bhi + 1) >> 1;
              if (S.off[mid] <= r) blo = mid;
              else bhi = mid - 1;
            }
            lo = blo;
          }
          const uint32_t rel = (uint32_t)(r - S.off[lo]);
          const uint32_t q = __umulhi(rel, args.plan_chunk_inv);
          const int slot = S.pn[lo] + (int)(q + (rel - q * (uint32_t)S.chunk >= (uint32_t)S.chunk));
          while (ld_acquire(args.doneB + slot) < DONE_B) { __nanosleep(16); }
          coef = __ldg(args.topk_w + tok * TOPK + k) * rsqrtf(__ldcg(args.sumsq + r) * (1.0f / H) + POST_NORM_EPS);
        }
        fin_r[p] = r;
        fin_c[p] = coef;
      }
    }
  }
  __syncthreads();
  if (tid < NWARP * 32) {
    int* fin_r = reinterpret_cast<int*>(smem);
    float* fin_c = reinterpret_cast<float*>(smem + FIN_MAX_K * TOPK * sizeof(int));
    const int row_lo = S.f_lo >> 2, row_hi = S.f_hi >> 2;
    const int nf = row_hi - row_lo;
#pragma unroll 1
    for (int i = 0; i < nf; ++i) {
      const int row = row_lo + i;
      uint4 values[TOPK];
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        const int r = fin_r[i * TOPK + k];
        values[k] = r >= 0 ? __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(args.ybuf) + (size_t)r * H) + tid) : make_uint4(0u, 0u, 0u, 0u);
      }
      float accum[8] = {};
#pragma unroll
      for (int k = 0; k < TOPK; ++k) {
        if (fin_r[i * TOPK + k] < 0) continue;
        const float coeff = fin_c[i * TOPK + k];
        const unsigned* packed = reinterpret_cast<const unsigned*>(&values[k]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 value = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(packed + p));
          accum[2 * p] += coeff * value.x; accum[2 * p + 1] += coeff * value.y;
        }
      }
      uint4 result;
      unsigned* packed = reinterpret_cast<unsigned*>(&result);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const __nv_bfloat162 value = __floats2bfloat162_rn(accum[2 * p], accum[2 * p + 1]);
        packed[p] = *reinterpret_cast<const unsigned*>(&value);
      }
      *reinterpret_cast<uint4*>(args.out + (size_t)row * H + tid * 8) = result;
    }
    griddep_launch_dependents();
  } else {
    constexpr int CLEAN_THREADS = THREADS - NWARP * 32;
    static_assert(CLEAN_THREADS == 64, "OS2 expects 64 cleanup threads");
    const int ctid = tid - NWARP * 32;
    int os2_old = 0;
    if (ctid == 0) {
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
      : "=r"(os2_old) : "l"(args.ticket) : "memory");
      sync_flag = (os2_old == args.grid - 1);
    }
    asm volatile("bar.sync 13, 64;" ::: "memory");
    if (sync_flag) {
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = ctid; i < S.nsl * (RT_A / 4); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.doneA)[i] = zero4;
      for (int i = ctid; i < S.nsl; i += CLEAN_THREADS) args.doneB[i] = 0;
      for (int i = ctid; i < (R >> 2); i += CLEAN_THREADS) reinterpret_cast<uint4*>(args.sumsq)[i] = zero4;
      if (ctid == 0) { *work = 0; *xn_ready = 0; *args.ticket = 0; }
    }
#if MOE_TMA
    else if (ctid == 0 && args.l2pf && os2_old < (args.grid >> 1)) {
      const long long nsl = args.grid >> 1;
      const long long per = ((args.l2pf_bytes + nsl - 1) / nsl + 15) & ~15LL;
      const long long o0 = per * os2_old, o1 = (o0 + per < args.l2pf_bytes) ? o0 + per : args.l2pf_bytes;
      for (long long o = o0; o < o1; o += 32768) {
        const uint32_t n = (uint32_t)((o1 - o < 32768 ? o1 - o : 32768)) & ~15u;
        if (n) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(args.l2pf + o), "r"(n) : "memory");
      }
    }
#endif
  }
}
static size_t tables_bytes(int R) {
  return (MOE_WIDE && MF_ALIAS_TABLES ? 0 : (size_t)((R+15)&~15)) + 4*(size_t)((R+7)&~7) + (MOE_HELPER?3:2)*MAX_STAGES*sizeof(uint64_t);
}
static size_t stream_smem_bytes(int nmax, int stages, int R) {
  const int R_smem = R <= 2048 ? R : 0;
  return (size_t)stages * PAIR * (ITEM_BYTES + (size_t)mf_rows_bytes(nmax) + (MOE_HELPER ? SC_ITEM_BYTES : 0)) + mf_scratch_bytes(R_smem) + tables_bytes(R_smem);
}
#ifndef MOE_WIDE_BF16_AB
#define MOE_WIDE_BF16_AB 0
#endif
int64_t moe_init() {
  int dev = 0, limit = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  auto reg_k = [&](auto kfn) {
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kfn));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize,
    (int)(limit - attr.sharedSizeBytes)));
  };
  reg_k(moe_stream_kernel<0, false>);
  reg_k(moe_stream_kernel<2, false>);
  reg_k(moe_stream_kernel<3, false>);
  reg_k(moe_stream_kernel<0, true>);
  reg_k(moe_stream_kernel<2, true>);
  reg_k(moe_stream_kernel<3, true>);
#if MOE_WIDE_BF16_AB
  reg_k(moe_stream_kernel<6, false>);
  reg_k(moe_stream_kernel<7, false>);
#endif
  return limit;
}
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return (int64_t)stream_smem_bytes((int)nmax, (int)stages, (int)R); }
int64_t moe_occupancy(int64_t smem) {
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_stream_kernel<0, false>, THREADS, (size_t)smem));
  return n;
}
int64_t moe_static_smem() {
  cudaFuncAttributes attr;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, moe_stream_kernel<0, false>));
  return (int64_t)attr.sharedSizeBytes;
}
int64_t moe_sm_count() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  return n;
}
int64_t moe_smem_per_sm() {
  int dev = 0, n = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  return n;
}
void moe_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  TORCH_CHECK(stages >= 1 && stages <= MAX_STAGES, "stages must be in 1..8");
  TORCH_CHECK(nmax >= 8 && nmax <= CHUNK && nmax % 8 == 0, "nmax must be 8..CHUNK, a multiple of 8");
  TORCH_CHECK(!MOE_WIDE || MOE_GATHER, "the wide build needs the gathered rows");
  Args a;
  a.bank = bank.data_ptr<uint8_t>();
  a.gs13 = gs13.data_ptr<float>();
  a.gs2 = gs2.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.topk_ids = topk_ids.data_ptr<int>();
  a.topk_w = topk_w.data_ptr<float>();
  a.local_start_dev = local_start_dev.has_value() ? local_start_dev->data_ptr<int>() : nullptr;
  a.local_start = (int)local_start;
  a.M = (int)x.size(0);
  a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  a.ybuf = ybuf.data_ptr<float>();
  a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.part = part.data_ptr<float>();
  a.part_cnt = part_cnt.data_ptr<int>();
  a.doneA = doneA.data_ptr<int>();
  a.doneB = doneB.data_ptr<int>();
  a.sumsq = sumsq.data_ptr<float>();
  a.ticket = ticket.data_ptr<int>();
  a.l2pf = nullptr; a.l2pf_bytes = 0;
  a.stages = (int)stages;
  a.grid = (int)grid;
  a.slot_cap=(int)nmax; a.stage_bytes = MOE_TINY ? ITEM_BYTES + (int)nmax * TROW : PAIR * (ITEM_BYTES + mf_rows_bytes((int)nmax));
  a.mode = (int)mode;
  a.mode_hi = (int)(mode >> 32); a.kmsk=0x64006400u;a.ksb=0x40000040u;
  a.plan_chunk = (int)nmax;
  a.plan_chunk_inv = (uint32_t)((1ull << 32) / (uint32_t)nmax);
  a.plan_grid_inv = grid > 1 && grid <= 524287 ? (uint32_t)((1ull << 32) / (uint32_t)grid) : 0;
  const int pf = (a.mode >> 8) & 255;
  a.plan_forced_log = -1;
  for (int lg=0; lg<6; ++lg)
  if (pf == (1 << lg) && pf >= PAIR && pf <= KCH) a.plan_forced_log=lg;
  const int pd = (a.mode >> 24) & 7;
  const int pdiv = pd >= 6 ? 16 : pd == 5 ? 8 : pd == 4 ? 4 : pd >= 2 ? 2 : pd == 1 ? 1 : 4;
  const int pts = (a.mode >> 27) & 7;
  const int ptk = pts ? pts : (MOE_WIDE ? 1 : 2);
  for (int lg=0; lg<6; ++lg) {
    const int rg=1 << lg, rgt=std::min(rg,std::max(2,rg/pdiv));
    a.plan_geometry[lg][0]=rg; a.plan_geometry[lg][1]=rgt;
    a.plan_geometry[lg][2]=ITEMS_A/rg; a.plan_geometry[lg][3]=(RT_B*KCH)/rg;
    a.plan_geometry[lg][4]=(RT_B*KCH)/rgt;
    a.plan_geometry[lg][5]=(int)(((long long)ptk*grid*rg/2+RT_B*KCH-1)/(RT_B*KCH));
  }
  a.pre_w = pre_w.has_value() ? reinterpret_cast<const __nv_bfloat16*>(pre_w->data_ptr()) : nullptr;
  a.xn = xn.has_value() ? reinterpret_cast<__nv_bfloat16*>(xn->data_ptr()) : nullptr;
  a.pre_eps = (float)pre_eps;
  a.rcap = (int)inter.size(1);
  TORCH_CHECK(a.xn && inter.dim() == 3 && inter.size(0) == KCH && inter.size(2) == RPITCH && xn->sizes() == inter.sizes()
  && a.rcap >= (int)x.size(0) * TOPK, "inter / xn must be [32][>= M*8][136] bf16 (gathered rows)");
  if (at::cuda::getCurrentDeviceProperties()->major >= 9) {
    typedef CUresult (*EncFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static EncFn enc = nullptr;
    if (!enc) {
      void* fn = nullptr;
      cudaDriverEntryPointQueryResult q;
      C10_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q));
      enc = reinterpret_cast<EncFn>(fn);
    }
    TORCH_CHECK(a.rcap >= WGH_BOX, "hot-slot tensor maps need >= 64 gathered routes");
    const cuuint64_t dims[3] = {(cuuint64_t)KCI, (cuuint64_t)a.rcap, (cuuint64_t)KCH};
    const cuuint64_t strides[2] = {(cuuint64_t)RPITCH * 2, (cuuint64_t)a.rcap * RPITCH * 2};
    const cuuint32_t es[3]={1,1,1};
    for(int nt=1;nt<=8;++nt){
      const cuuint32_t box[3]={64,(cuuint32_t)(nt*8),1};
      for (int b = 0; b < 2; ++b) {
        void* base = b ? (void*)inter.data_ptr() : (void*)xn->data_ptr();
        const CUresult r = enc(b ? &a.tm_in[nt-1] : &a.tm_x[nt-1], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, base, dims, strides, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
      }
    }
  }
  TORCH_CHECK(!(a.mode & FLAG_PRENORM) || a.pre_w, "pre-norm needs its weight");
  TORCH_CHECK(ticket.numel() >= 3 + (MOE_GATHER ? MAX_SLOTS_WIDE : 0), "ticket buffer too small");
  TORCH_CHECK(MOE_OPTS || !(a.mode & (FLAG_PDL | FLAG_IDS_EARLY | FLAG_PRENORM)), "layer options need the MOE_OPTS build");
  TORCH_CHECK(32 + (a.M * TOPK + nmax - 1) / nmax <= MAX_SLOTS_WIDE, "nmax too small for this many routes (MAX_SLOTS_WIDE)");
  TORCH_CHECK(part.numel() >= (int64_t)PART_TILES * NCONS * PART_FLOATS && part_cnt.numel() >= PART_TILES * NCONS, "part buffers too small");
  TORCH_CHECK(doneA.numel() >= MAX_SLOTS_WIDE * RT_A && doneB.numel() >= MAX_SLOTS_WIDE && ticket.numel() >= 2, "counter buffers too small");
  TORCH_CHECK(a.M <= 4096, "at most 4096 tokens per launch");
  TORCH_CHECK((a.M * 4 + grid - 1) / grid <= FIN_MAX, "finalize share per CTA above FIN_MAX");
  TORCH_CHECK(sumsq.numel() >= a.M * TOPK, "sumsq too small");
  const int subsplit = (a.mode_hi >> 16) & 7;
  if (subsplit & 1) TORCH_CHECK(stages <= 4 && PAIR == 1 && !MOE_HELPER, "sub-stage split requires stages <= 4, PAIR == 1, !MOE_HELPER");
  const size_t smem = stream_smem_bytes((int)nmax, (int)stages, a.M * TOPK);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto launch_k = [&](auto kfn) {
    if (a.mode & (FLAG_PDL | (1 << 30))) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3((unsigned)grid);
      cfg.blockDim = dim3(THREADS);
      cfg.dynamicSmemBytes = smem;
      cfg.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kfn, a));
    } else {
      kfn<<<(unsigned)grid, THREADS, smem, stream>>>(a);
    }
  };
  if (a.M <= 256) {
    switch (subsplit) {
      case 0: launch_k(moe_stream_kernel<0, false>); break;
      case 2: launch_k(moe_stream_kernel<2, false>); break;
      case 3: launch_k(moe_stream_kernel<3, false>); break;
#if MOE_WIDE_BF16_AB
      case 6: launch_k(moe_stream_kernel<6, false>); break;
      case 7: launch_k(moe_stream_kernel<7, false>); break;
#endif
      default: TORCH_CHECK(false, "unsupported wide kernel variant mask: ", subsplit);
    }
  } else {
    switch (subsplit) {
      case 0: launch_k(moe_stream_kernel<0, true>); break;
      case 2: launch_k(moe_stream_kernel<2, true>); break;
      case 3: launch_k(moe_stream_kernel<3, true>); break;
      default: TORCH_CHECK(false, "unsupported wide kernel variant mask: ", subsplit);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace wds1
void wds1_set_ssq(int64_t mode) { TORCH_CHECK(mode == 0 || mode == 1, "ssq mode"); int value=(int)mode; C10_CUDA_CHECK(cudaMemcpyToSymbol(wds1::ssq_mode,&value,sizeof(value))); }
int64_t wds1_init() { return wds1::moe_init(); }
int64_t wds1_smem_bytes(int64_t nmax, int64_t stages, int64_t R) { return wds1::moe_smem_bytes(nmax, stages, R); }
int64_t wds1_occupancy(int64_t smem) { return wds1::moe_occupancy(smem); }
int64_t wds1_static_smem() { return wds1::moe_static_smem(); }
int64_t wds1_sm_count() { return wds1::moe_sm_count(); }
int64_t wds1_smem_per_sm() { return wds1::moe_smem_per_sm(); }
void wds1_stream(torch::Tensor bank, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor x, torch::Tensor topk_ids,
torch::Tensor topk_w, c10::optional<torch::Tensor> local_start_dev, int64_t local_start,
torch::Tensor inter, torch::Tensor ybuf, torch::Tensor norm_w, torch::Tensor out,
torch::Tensor part, torch::Tensor part_cnt, torch::Tensor doneA, torch::Tensor doneB,
torch::Tensor sumsq, torch::Tensor ticket, int64_t nmax, int64_t stages, int64_t grid, int64_t mode,
c10::optional<torch::Tensor> pre_w, c10::optional<torch::Tensor> xn, double pre_eps) {
  wds1::moe_stream(bank, gs13, gs2, x, topk_ids, topk_w, local_start_dev, local_start, inter, ybuf, norm_w, out,
  part, part_cnt, doneA, doneB, sumsq, ticket, nmax, stages, grid, mode, pre_w, xn, pre_eps);
}
'''[1:],
}

_EMBEDDED_BINDS: dict[str, str] = {
    'bind_moe.cpp': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// PyBind11 module entrypoint for TUs 1..3 (`moe_*` host ABI; `<torch/extension.h>` isolated to .cpp).
#include <torch/extension.h>

int64_t moe_init();
int64_t moe_smem_bytes(int64_t nmax, int64_t stages, int64_t R);
int64_t moe_occupancy(int64_t smem);
int64_t moe_static_smem();
int64_t moe_sm_count();
int64_t moe_smem_per_sm();
void moe_stream(
    torch::Tensor bank,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_w,
    c10::optional<torch::Tensor> local_start_dev,
    int64_t local_start,
    torch::Tensor inter,
    torch::Tensor ybuf,
    torch::Tensor norm_w,
    torch::Tensor out,
    torch::Tensor part,
    torch::Tensor part_cnt,
    torch::Tensor doneA,
    torch::Tensor doneB,
    torch::Tensor sumsq,
    torch::Tensor ticket,
    int64_t nmax,
    int64_t stages,
    int64_t grid,
    int64_t mode,
    c10::optional<torch::Tensor> pre_w,
    c10::optional<torch::Tensor> xn,
    double pre_eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_init", &moe_init);
  m.def("moe_smem_bytes", &moe_smem_bytes);
  m.def("moe_occupancy", &moe_occupancy);
  m.def("moe_static_smem", &moe_static_smem);
  m.def("moe_sm_count", &moe_sm_count);
  m.def("moe_smem_per_sm", &moe_smem_per_sm);
  m.def("moe_stream", &moe_stream);
}
'''[1:],
    'bind_wds1.cpp': r'''
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele
// Licensed under the Apache License, Version 2.0
// PyBind11 module entrypoint for TU 4 (`wds1_*` wide RS-WGMMA host ABI; `<torch/extension.h>` isolated to .cpp).
#include <torch/extension.h>

void wds1_set_ssq(int64_t mode);
int64_t wds1_init();
int64_t wds1_smem_bytes(int64_t nmax, int64_t stages, int64_t R);
int64_t wds1_occupancy(int64_t smem);
int64_t wds1_static_smem();
int64_t wds1_sm_count();
int64_t wds1_smem_per_sm();
void wds1_stream(
    torch::Tensor bank,
    torch::Tensor gs13,
    torch::Tensor gs2,
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_w,
    c10::optional<torch::Tensor> local_start_dev,
    int64_t local_start,
    torch::Tensor inter,
    torch::Tensor ybuf,
    torch::Tensor norm_w,
    torch::Tensor out,
    torch::Tensor part,
    torch::Tensor part_cnt,
    torch::Tensor doneA,
    torch::Tensor doneB,
    torch::Tensor sumsq,
    torch::Tensor ticket,
    int64_t nmax,
    int64_t stages,
    int64_t grid,
    int64_t mode,
    c10::optional<torch::Tensor> pre_w,
    c10::optional<torch::Tensor> xn,
    double pre_eps);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wds1_set_ssq", &wds1_set_ssq);
  m.def("wds1_init", &wds1_init);
  m.def("wds1_smem_bytes", &wds1_smem_bytes);
  m.def("wds1_occupancy", &wds1_occupancy);
  m.def("wds1_static_smem", &wds1_static_smem);
  m.def("wds1_sm_count", &wds1_sm_count);
  m.def("wds1_smem_per_sm", &wds1_smem_per_sm);
  m.def("wds1_stream", &wds1_stream);
}
'''[1:],
}


TU_SPECS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "tiny",
        "tu01_tiny_m1_8.cu",
        "bind_moe.cpp",
        ("-O3", "-fvisibility=hidden"),
        (
            "-O3",
            "-DMOE_GATHER=0",
            "-DMOE_OPTS=0",
            "-DMOE_WIDE=0",
            "-DMOE_TINY=1",
            "-DMOE_PAIR=0",
            "-DMOE_WG=0",
            "-DMOE_W8=0",
            "-gencode=arch=compute_90a,code=sm_90a",
        ),
    ),
    (
        "pair",
        "tu02_small_pair_m9_32.cu",
        "bind_moe.cpp",
        ("-O3", "-fvisibility=hidden"),
        (
            "-Xptxas=--register-usage-level=8",
            "-O3",
            "-DMOE_GATHER=0",
            "-DMOE_OPTS=0",
            "-DMOE_WIDE=0",
            "-DMOE_TINY=0",
            "-DMOE_PAIR=1",
            "-DMOE_WG=0",
            "-DMOE_W8=0",
            "-gencode=arch=compute_90a,code=sm_90a",
        ),
    ),
    (
        "gather",
        "tu03_gather_m33_63.cu",
        "bind_moe.cpp",
        ("-O3", "-fvisibility=hidden"),
        (
            "--ftz=false",
            "--prec-div=false",
            "-O3",
            "-DMOE_GATHER=1",
            "-DMOE_OPTS=0",
            "-DMOE_WIDE=0",
            "-DMOE_TINY=0",
            "-DMOE_PAIR=0",
            "-DMOE_WG=0",
            "-DMOE_W8=0",
            "-gencode=arch=compute_90a,code=sm_90a",
        ),
    ),
    (
        "wide",
        "tu04_wide_m64_1024.cu",
        "bind_wds1.cpp",
        ("-O3", "-fno-gnu-unique", "-fvisibility=hidden"),
        (
            "-O3",
            "-std=c++20",
            "--ftz=false",
            "--prec-div=false",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-Xcompiler=-fno-gnu-unique",
        ),
    ),
)

_BUILD_LOCK = threading.Lock()
_EXTS: dict[str, object] = {}
_DEV_INFO: dict[str, int | bool] = {}
_TINY_PLANS: dict[int, tuple[int, int, int]] = {}
_STREAM_PLANS: dict[tuple, tuple[int, int, int]] = {}
_WIDE_PLANS: dict[int, tuple[int, int, int]] = {}
_LV32_MAPS: dict[tuple, list] = {}


def _load_sources_from_disk() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    cuda_dir = Path(__file__).resolve().parent / "cuda"
    inc_dir = cuda_dir / "include"
    headers = {p.name: p.read_text(encoding="utf-8") for p in sorted(inc_dir.glob("*.cuh"))}
    tus = {cu_name: (cuda_dir / cu_name).read_text(encoding="utf-8") for _, cu_name, _, _, _ in TU_SPECS}
    binds = {
        "bind_moe.cpp": (cuda_dir / "bind_moe.cpp").read_text(encoding="utf-8"),
        "bind_wds1.cpp": (cuda_dir / "bind_wds1.cpp").read_text(encoding="utf-8"),
    }
    return headers, tus, binds


def _get_extension_sources() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    if "_EMBEDDED_HEADERS" in globals():
        return globals()["_EMBEDDED_HEADERS"], globals()["_EMBEDDED_TUS"], globals()["_EMBEDDED_BINDS"]
    return _load_sources_from_disk()


def _write_if_changed(path: str, text: str) -> None:
    try:
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return
    except OSError:
        pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _compile_single_tu(
    key: str,
    cu_name: str,
    bind_name: str,
    cflags: tuple[str, ...],
    cuda_cflags: tuple[str, ...],
    headers: dict[str, str],
    cu_src: str,
    bind_src: str,
) -> object:
    from torch.utils.cpp_extension import _get_build_directory, load

    digest_input = (
        "".join(f"{hk}:{hv}" for hk, hv in sorted(headers.items()))
        + cu_src
        + bind_src
        + " ".join(cflags)
        + " ".join(cuda_cflags)
    )
    tag = hashlib.sha1(digest_input.encode("utf-8")).hexdigest()[:10]
    ext_name = f"moe_clean_s47_{key}_{tag}"
    verbose = bool(os.environ.get("MOE_VERBOSE_BUILD"))
    bdir = _get_build_directory(ext_name, verbose)

    for hname, htext in headers.items():
        _write_if_changed(os.path.join(bdir, hname), htext)
    cu_path = os.path.join(bdir, cu_name)
    cpp_path = os.path.join(bdir, bind_name)
    _write_if_changed(cu_path, cu_src)
    _write_if_changed(cpp_path, bind_src)

    return load(
        name=ext_name,
        sources=[cu_path, cpp_path],
        extra_cflags=list(cflags),
        extra_cuda_cflags=list(cuda_cflags),
        extra_include_paths=[bdir],
        build_directory=bdir,
        verbose=verbose,
        with_cuda=True,
    )


def _compile_extensions(device: torch.device | int | None = None) -> dict[str, object]:
    with _BUILD_LOCK:
        if len(_EXTS) == 4:
            return _EXTS

        cap = torch.cuda.get_device_capability(device)
        if tuple(cap) != (9, 0):
            raise RuntimeError(f"moe_clean_s47 targets Hopper H200 (sm_90a); got capability {cap}")

        total_jobs = _cgroup_max_jobs(cap=16)
        workers = min(4, total_jobs)
        per_ninja = max(1, min(2, total_jobs // max(1, workers)))
        prev_max_jobs = os.environ.get("MAX_JOBS")
        os.environ["MAX_JOBS"] = str(per_ninja)
        try:
            headers, tus, binds = _get_extension_sources()

            def _job(spec):
                key, cu_name, bind_name, cflags, cuda_cflags = spec
                if device is not None:
                    with torch.cuda.device(device):
                        return key, _compile_single_tu(
                            key, cu_name, bind_name, cflags, cuda_cflags, headers, tus[cu_name], binds[bind_name]
                        )
                return key, _compile_single_tu(
                    key, cu_name, bind_name, cflags, cuda_cflags, headers, tus[cu_name], binds[bind_name]
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                built = dict(pool.map(_job, TU_SPECS))
        finally:
            if prev_max_jobs is None:
                os.environ.pop("MAX_JOBS", None)
            else:
                os.environ["MAX_JOBS"] = prev_max_jobs

        _EXTS.update(built)
        return _EXTS


def _ensure_extensions_built(device: torch.device | int | None = None) -> dict[str, object]:
    _compile_extensions(device)
    with _BUILD_LOCK:
        if "limit" in _DEV_INFO:
            return _EXTS

        if device is not None:
            ctx = torch.cuda.device(device)
        else:
            from contextlib import nullcontext
            ctx = nullcontext()

        with ctx:
            # Initialize dynamic SMEM opt-in attributes and query device geometry once.
            tiny_ext = _EXTS["tiny"]
            tiny_ext.moe_init()
            tiny_sms = int(tiny_ext.moe_sm_count())
            for m in range(1, 9):
                occ = int(tiny_ext.moe_occupancy(tiny_ext.moe_smem_bytes(m, 2, m * TOP_K)))
                if not occ:
                    raise RuntimeError(f"tiny engine has no resident CTA at M={m}")
                _TINY_PLANS[m] = (m, 2, min(3 if 4 <= m <= 6 else 2, occ) * tiny_sms)

            pair_ext = _EXTS["pair"]
            gather_ext = _EXTS["gather"]
            limit = int(gather_ext.moe_init())
            pair_ext.moe_init()
            _DEV_INFO["limit"] = limit
            _DEV_INFO["sms"] = int(gather_ext.moe_sm_count())
            _DEV_INFO["per_sm"] = int(gather_ext.moe_smem_per_sm())
            _DEV_INFO["static_pair"] = int(pair_ext.moe_static_smem())
            _DEV_INFO["static_gather"] = int(gather_ext.moe_static_smem())
            _DEV_INFO["tma"] = True

            wide_ext = _EXTS["wide"]
            wide_ext.wds1_init()
            wide_ext.wds1_set_ssq(1)

        return _EXTS


def _build() -> dict[str, object]:
    """Compile all 4 CUDA translation units ahead of execution (CPU-only safe)."""
    return _compile_extensions()


# ---------------------------------------------------------------------------
# Lossless NVFP4 weight packing & analytical GF(2) `XOR8B` derivation
# ---------------------------------------------------------------------------
# Bit positions `(sign, e1, e0, m)` inside a 32-bit word for pair `p` (`0..3`), half `e` (`0..1`):
# Direct hardware decode (`M0 = 0x81C081C0`):
#   a0 = w & M0;  a1 = rotr32(w, 4) & M0;  a2 = (w << 6) & M0;
#   a3 = ((w >> 6) & 0x01000100) | ((w << 2) & 0x80C080C0)
_PAIR_BITS: list[list[tuple[int, int, int, int]]] = [
    [(15, 8, 7, 6), (31, 24, 23, 22)],
    [(19, 12, 11, 10), (3, 28, 27, 26)],
    [(9, 2, 1, 0), (25, 18, 17, 16)],
    [(13, 14, 5, 4), (29, 30, 21, 20)],
]


def _derive_xor8b_shift_masks() -> tuple[tuple[int, int], ...]:
    """Derive the exact GF(2) shift-and-XOR bit-permutation from `_PAIR_BITS` to `dequant8_xor8b`.

    `dequant8_xor8b` replaces the 9-op `_PAIR_BITS` decode with an 8-op XOR decode:
        l6 = w_new << 6
        a0 = w_new & M0
        a1 = (w_new << 4) & M0
        a2 = (l6 ^ (w_new >> 2)) & M0
        a3 = (l6 ^ rotr32(w_new, 6)) & M0
    Since both decoders are invertible 32x32 GF(2) linear maps `L_old` and `L_new` onto the 32 active
    bits of `(a0, a1, a2, a3)`, `T = L_new^{-1} @ L_old` gives the exact lossless bit transform.
    """
    active_bits = [(p, b) for p in range(4) for b in range(32) if (M0_MASK >> b) & 1]

    def _old_decode(w: int) -> tuple[int, int, int, int]:
        a0 = w & M0_MASK
        a1 = ((w >> 4) | ((w << 28) & 0xFFFFFFFF)) & M0_MASK
        a2 = ((w << 6) & 0xFFFFFFFF) & M0_MASK
        a3 = ((w >> 6) & 0x01000100) | (((w << 2) & 0xFFFFFFFF) & 0x80C080C0)
        return (a0, a1, a2, a3)

    def _new_decode(w: int) -> tuple[int, int, int, int]:
        l6 = (w << 6) & 0xFFFFFFFF
        rotr6 = (w >> 6) | ((w << 26) & 0xFFFFFFFF)
        a0 = w & M0_MASK
        a1 = ((w << 4) & 0xFFFFFFFF) & M0_MASK
        a2 = (l6 ^ (w >> 2)) & M0_MASK
        a3 = (l6 ^ rotr6) & M0_MASK
        return (a0, a1, a2, a3)

    def _gf2_matrix(fn) -> list[list[int]]:
        cols = []
        for j in range(32):
            out = fn(1 << j)
            cols.append([(out[p] >> b) & 1 for p, b in active_bits])
        return [[cols[j][i] for j in range(32)] for i in range(32)]

    l_old = _gf2_matrix(_old_decode)
    l_new = _gf2_matrix(_new_decode)

    # Gauss-Jordan elimination over GF(2) to invert `l_new`
    aug = [l_new[i][:] + [1 if i == j else 0 for j in range(32)] for i in range(32)]
    for col in range(32):
        piv = next(r for r in range(col, 32) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(32):
            if r != col and aug[r][col]:
                aug[r] = [x ^ y for x, y in zip(aug[r], aug[col])]
    l_new_inv = [row[32:] for row in aug]

    # T = l_new_inv @ l_old over GF(2), grouped by bit-shift diagonal `shift = dst_bit - src_bit`
    transform = [
        [sum(l_new_inv[i][k] & l_old[k][j] for k in range(32)) & 1 for j in range(32)]
        for i in range(32)
    ]
    terms: list[tuple[int, int]] = []
    for shift in range(-31, 32):
        mask = 0
        for dst_bit in range(32):
            src_bit = dst_bit - shift
            if 0 <= src_bit < 32 and transform[dst_bit][src_bit]:
                mask |= 1 << dst_bit
        if mask:
            terms.append((shift, mask))
    return tuple(terms)


_XOR8B_SHIFT_MASKS: tuple[tuple[int, int], ...] = _derive_xor8b_shift_masks()


def _unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> uint8 [..., K] E2M1 codes, low nibble first (`nvfp4.unpack_e2m1` order)."""
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def encode_scales(sf: torch.Tensor, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonicalize `(codes, E4M3 scales)` losslessly into `(scale_bytes uint8, codes uint8)`."""
    s = sf.float()
    neg = (s < 0).unsqueeze(-1).expand(*s.shape, 16).reshape(codes.shape)
    codes = torch.where(neg, codes ^ 0x8, codes)
    zero = (s == 0).unsqueeze(-1).expand(*s.shape, 16).reshape(codes.shape)
    codes = torch.where(zero, torch.zeros_like(codes), codes)
    scaled = (s.abs() * (2.0 ** SCALE_K)).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    b = (scaled - SCALE_BASE) >> 4
    b = torch.where(s == 0, torch.zeros_like(b), b)
    if bool(((b < 0) | (b > 255) | (((scaled & 0xF) != 0) & (s != 0))).any()) or not bool(torch.isfinite(s).all()):
        raise ValueError("block scale outside the lossless E4M3 range")
    return b.to(torch.uint8), codes


def repack_matrix(packed: torch.Tensor, sf: torch.Tensor, row_perm: torch.Tensor | None) -> torch.Tensor:
    """Losslessly repack one expert matrix `[R, K/2] uint8` + `[R, K/16] e4m3` into `[nrt*nkc, 18432]` items."""
    rows, kdim = packed.shape[0], packed.shape[1] * 2
    assert rows % TROWS == 0 and kdim % KCI == 0
    if row_perm is not None:
        packed = packed[row_perm]
        sf = sf[row_perm]
    codes = _unpack_codes(packed)
    sbytes, codes = encode_scales(sf, codes)
    nrt, nkc = rows // TROWS, kdim // KCI
    c = codes.view(nrt, 16, 2, 8, nkc, KSTEPS, 2, 4, 2).to(torch.int32)
    sgn, e1, e0, m = c >> 3, (c >> 2) & 1, (c >> 1) & 1, c & 1
    words = torch.zeros((nrt, 16, 8, nkc, KSTEPS, 4), dtype=torch.int32, device=packed.device)
    for half in range(2):
        for khalf in range(2):
            p = half + 2 * khalf
            for e in range(2):
                bs_, be1, be0, bm = _PAIR_BITS[p][e]
                sel = (slice(None), slice(None), half, slice(None), slice(None), slice(None), khalf, slice(None), e)
                words += (sgn[sel] << bs_) + (e1[sel] << be1) + (e0[sel] << be0) + (m[sel] << bm)
    del c, sgn, e1, e0, m
    w = words.view(nrt, 16, 8, nkc, 2, 4, 4).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    code_bytes = w.view(nrt, nkc, ITEM_CODE_BYTES // 4).view(torch.uint8)
    s = sbytes.view(nrt, 16, 2, 8, nkc, KSTEPS).permute(0, 4, 1, 3, 5, 2).contiguous()
    scale_bytes = s.view(nrt, nkc, ITEM_SCALE_BYTES)
    items = torch.cat((code_bytes, scale_bytes), dim=-1)
    return items.view(nrt * nkc, ITEM_BYTES)


def w13_row_perm(device: torch.device) -> torch.Tensor:
    """Interleave gate `[8t, 8t+8)` and up `[8t, 8t+8)` rows per m16 Tensor Core tile."""
    idx = torch.arange(2 * D_EXPERT, device=device)
    t, r = idx // 16, idx % 16
    return torch.where(r < 8, 8 * t + r, D_EXPERT + 8 * t + (r - 8))


def repack_bank(weights: Weights, first: int, count: int) -> dict:
    """Repack `count` local experts starting at `first` without mutating any caller tensor."""
    device = weights["w13"].device
    bank = torch.empty((count, EXPERT_ITEMS, ITEM_BYTES), dtype=torch.uint8, device=device)
    perm = w13_row_perm(device)
    for i in range(count):
        e = first + i
        bank[i, :ITEMS_A] = repack_matrix(weights["w13"][e], weights["w13_sf"][e], perm)
        bank[i, ITEMS_A:] = repack_matrix(weights["w2"][e], weights["w2_sf"][e], None)
    gs13 = (weights["w13_gs"][first : first + count].float() * GS_FIX).contiguous()
    gs2 = (weights["w2_gs"][first : first + count].float() * GS_FIX).contiguous()
    return {"bank": bank, "gs13": gs13, "gs2": gs2, "count": count}


def tiny_bank(bank: torch.Tensor) -> torch.Tensor:
    """Lossless strip-major relayout `[E, 1536, 18432]` for the `1 <= M <= 8` tiny engine."""
    num_experts = bank.shape[0]
    out = torch.empty_like(bank)
    for e in range(num_experts):
        for lo, nrt in ((0, RT_A), (ITEMS_A, RT_B)):
            part = bank[e, lo : lo + nrt * KCH]
            codes = part[:, :ITEM_CODE_BYTES].reshape(nrt, 2, 16, 16, 1024).permute(0, 3, 1, 2, 4)
            scales = part[:, ITEM_CODE_BYTES:].reshape(nrt, 2, 16, 16, 128).permute(0, 3, 1, 2, 4)
            out[e, lo : lo + nrt * KCH, :ITEM_CODE_BYTES] = codes.reshape(nrt * 32, ITEM_CODE_BYTES)
            out[e, lo : lo + nrt * KCH, ITEM_CODE_BYTES:] = scales.reshape(nrt * 32, ITEM_SCALE_BYTES)
    return out


def _pack_xor8b_codes_inplace(bank: torch.Tensor) -> torch.Tensor:
    """Apply the invertible GF(2) `XOR8B` linear transform to each 32-bit code word in `bank`."""
    for e in range(bank.shape[0]):
        dst = bank[e, :, :ITEM_CODE_BYTES].view(torch.int32)
        src = dst.clone()
        dst.zero_()
        for shift, mask in _XOR8B_SHIFT_MASKS:
            signed_mask = mask if mask < 0x80000000 else mask - 0x100000000
            term = src << shift if shift >= 0 else src >> -shift
            dst.bitwise_xor_(term.bitwise_and_(signed_mask))
    return bank


def _s9_pack_bank(bank: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Losslessly pack 8-bit scale bytes in `[96, 159]` into 6-bit offset-96 scale words (`S9`)."""
    sf = bank[:, :, ITEM_CODE_BYTES:]
    if not bool(((sf >= 96) & (sf <= 159)).all()):
        return bank, False
    out = bank.clone()
    c = (out[:, :, ITEM_CODE_BYTES:].to(torch.int32) - 96).reshape(bank.shape[0], -1, 512, 4)
    words = (c[..., 0] << 4) | (c[..., 1] << 20) | (c[..., 2] << 10) | (c[..., 3] << 26)
    out[:, :, ITEM_CODE_BYTES:] = words.view(torch.uint8).reshape(bank.shape[0], -1, ITEM_SCALE_BYTES)
    return out, True


def _lv32_pack_maps(nk: int, paired: bool, old_fields, new_fields, device: torch.device) -> list:
    key = (nk, bool(paired), str(device))
    if key not in _LV32_MAPS:
        x = np.arange(nk * 4096, dtype=np.int64)
        j = x % 4
        t = (x // 4) % 4
        g = (x // 16) % 8
        group = (x // 128) % 2
        warp = (x // 256) % 16
        kc = x // 4096
        half = (kc % 2).astype(bool)
        maps = []
        for parity in range(2 if paired else 1):
            entries = []
            for side in range(2):
                row = parity * 256 + warp * 16 + side * 8 + g
                if paired:
                    f = (row // 16) * 8 + row % 8
                    s, c = np.divmod(f, 16)
                    lg, js = np.divmod(s, 4)
                    q = (c // 2) % 4
                    i = c % 2 + 2 * (c // 8)
                    f = q * 64 + js * 16 + lg * 4 + i
                    row = (f // 8) * 16 + side * 8 + f % 8
                for kh in range(2):
                    idx = (row // 256) * nk + (kc // 2) * 2 + (t // 2)
                    idx = (idx * 16 + (row % 256) // 16) * 2 + (t % 2)
                    idx = (idx * 8 + (row % 8)) * 4 + 2 * group + kh
                    idx = idx * 4 + j
                    for e in range(2):
                        ops = [
                            (torch.from_numpy(np.where(half, b1, b0).astype(np.int64)).to(device), int(dst))
                            for b0, b1, dst in zip(old_fields[side][e], old_fields[side + 2][e], new_fields[side + 2 * kh][e])
                        ]
                        entries.append((torch.from_numpy(idx).to(device), ops))
            maps.append(entries)
        _LV32_MAPS[key] = maps
    return _LV32_MAPS[key]


def _lv32_stage_pack_t(
    items: torch.Tensor, rows: int, kdim: int, paired: bool, old_fields, new_fields
) -> torch.Tensor:
    assert rows % 256 == 0 and kdim % 256 == 0
    nrt, nk = rows // 256, kdim // 128
    num_experts = items.shape[0]
    assert items.shape[1:] == (nrt * nk, ITEM_BYTES) and items.dtype == torch.uint8
    n_words = nk * 4096
    device = items.device
    maps = _lv32_pack_maps(nk, paired, old_fields, new_fields, device)
    codes = items[:, :, :ITEM_CODE_BYTES].contiguous().view(torch.int32).reshape(num_experts, nrt * n_words).to(torch.int64) & 0xFFFFFFFF
    rt = torch.arange(nrt, device=device, dtype=torch.int64)
    base = (((rt // 2) * 2) if paired else rt) * n_words
    word = torch.zeros((num_experts, nrt, n_words), dtype=torch.int64, device=device)
    for k in range(len(maps[0])):
        if paired:
            idx = torch.where((rt % 2 == 0)[:, None], base[:, None] + maps[0][k][0][None, :], base[:, None] + maps[1][k][0][None, :])
        else:
            idx = base[:, None] + maps[0][k][0][None, :]
        src = codes[:, idx.reshape(-1)].reshape(num_experts, nrt, n_words)
        for shift, dst in maps[0][k][1]:
            word |= ((src >> shift[None, None, :]) & 1) << dst
    out = items.clone()
    out[:, :, :ITEM_CODE_BYTES] = (word & 0xFFFFFFFF).to(torch.int32).reshape(num_experts, nrt * nk, 4096).view(torch.uint8)
    if paired:
        scales = items[:, :, ITEM_CODE_BYTES:].contiguous().view(torch.int32).reshape(num_experts, nrt, nk, 16, 8, 4)
        matrix = scales.permute(0, 1, 3, 4, 2, 5).reshape(num_experts, rows // 2, nk, 4)
        f = torch.arange(rows // 2, device=device, dtype=torch.int64)
        b, inside = f // 256, f % 256
        step, c = inside // 16, inside % 16
        lg, jj = step // 4, step % 4
        order = b * 256 + 64 * ((c // 2) % 4) + 16 * jj + 4 * lg + c % 2 + 2 * (c // 8)
        packed = matrix[:, order].reshape(num_experts, nrt, 16, 8, nk, 4).permute(0, 1, 4, 2, 3, 5).contiguous()
        out[:, :, ITEM_CODE_BYTES:] = packed.reshape(num_experts, nrt * nk, 512).view(torch.uint8)
    return out


def _lv32_stage_bank_pack_t(bank: torch.Tensor) -> torch.Tensor:
    """Lossless stage-column relayout (`LV32`) for the `64 <= M <= 4096` RS-WGMMA wide engine."""
    out = torch.empty_like(bank)
    start = 0
    for rows, paired in ((2 * D_EXPERT, True), (HIDDEN_FULL // 2, False)):
        count = (rows // 256) * (D_EXPERT // 128)
        out[:, start : start + count] = _lv32_stage_pack_t(
            bank[:, start : start + count], rows, D_EXPERT, paired, _PAIR_BITS, _PAIR_BITS
        )
        start += count
    assert start == bank.shape[1]
    return out


def _pack_wide_planar_s9(bank: torch.Tensor) -> torch.Tensor:
    """Compact pairs of 18,432 B LV32+XOR8B+S9 items into 35,840 B planar 6-bit scale K256 stages."""
    num_experts = bank.shape[0]
    pairs = bank.reshape(num_experts, EXPERT_ITEMS // 2, 2, ITEM_BYTES)
    out = torch.empty((num_experts, EXPERT_ITEMS // 2, 35840), dtype=torch.uint8, device=bank.device)
    out[:, :, :16384] = pairs[:, :, 0, :ITEM_CODE_BYTES]
    out[:, :, 16384:32768] = pairs[:, :, 1, :ITEM_CODE_BYTES]

    tid = torch.arange(512, device=bank.device, dtype=torch.int64)
    w, lane = tid // 32, tid % 32
    order = ((lane >> 1) & 1) * 256 + w * 16 + (lane >> 2) * 2 + (lane & 1)
    scales = pairs[:, :, :, ITEM_CODE_BYTES:].contiguous().view(torch.int32).reshape(num_experts, EXPERT_ITEMS // 2, 512, 2)
    ordered = scales[:, :, order]
    w0 = ordered[..., 0]
    w1 = ordered[..., 1]
    scale_low = (w0 | ((w1 >> 10) & 0x000F000F)).to(torch.int32)
    u32_h = ((w1 >> 2) & 0x00FC00FC) | ((w1 >> 14) & 0x00030003)
    scale_high = ((u32_h & 0xFF) | ((u32_h >> 8) & 0xFF00)).to(torch.int16)
    out[:, :, 32768:34816] = scale_low.view(torch.uint8).reshape(num_experts, EXPERT_ITEMS // 2, 2048)
    out[:, :, 34816:35840] = scale_high.view(torch.uint8).reshape(num_experts, EXPERT_ITEMS // 2, 1024)
    return out


# ---------------------------------------------------------------------------
# Workspace allocation, launch planning, `prepare()`, and `kernel_fn()` / `run()`
# ---------------------------------------------------------------------------
_TUNING: dict[int, dict[str, str]] = {
    32: {"MOE_NMAX": "16", "MOE_TAPER": "1", "MOE_GRAB_K": "1", "MOE_PAIR_MIN": "9"},
    256: {"MOE_TAPER_DIV": "2"},
}


def _shape_tuning(num_tokens: int) -> dict[str, str]:
    if 8 < num_tokens <= 16:
        # Static initial CTA range claim removes atomic work-queue contention for 9..16 token batches.
        if int(os.environ.get("MOE_STATIC_M16", str(STATIC_FIRST_SMALL))):
            return {"MOE_PAIR_MIN": "9", "MOE_TAPER": "1", "MOE_STATIC": "1"}
        return {"MOE_PAIR_MIN": "9", "MOE_TAPER": "1"}
    if 16 < num_tokens <= 32:
        return _TUNING[32]
    if 128 <= num_tokens < 192:
        return {"MOE_GRAB_K": "1"}
    if 192 <= num_tokens < 512:
        return {"MOE_GRAB_K": "1", **_TUNING[256]}
    return {}


def _allocate_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "part": torch.zeros(PART_TILES * 16 * 64 * 16 + MAX_GRID * 45056, dtype=torch.float32, device=device),
        "part_cnt": torch.zeros(PART_TILES * 16, dtype=torch.int32, device=device),
        "doneA": torch.zeros(MAX_SLOTS * RT_A, dtype=torch.int32, device=device),
        "doneB": torch.zeros(MAX_SLOTS, dtype=torch.int32, device=device),
        "sumsq": torch.zeros(MAX_TOKENS_PER_LAUNCH * TOP_K + 1024, dtype=torch.float32, device=device),
        "ticket": torch.zeros(3 + MAX_SLOTS, dtype=torch.int32, device=device),
        "one_doneA": torch.zeros(MAX_SLOTS * RT_A, dtype=torch.int32, device=device),
        "one_doneB": torch.zeros(MAX_SLOTS, dtype=torch.int32, device=device),
        "one_ticket": torch.zeros(4, dtype=torch.int32, device=device),
    }


def _aligned_sumsq_view(ws: dict[str, torch.Tensor]) -> torch.Tensor:
    buf = ws["sumsq"]
    start = ((3584 - buf.data_ptr()) % 4096) // buf.element_size()
    return buf[start : start + MAX_TOKENS_PER_LAUNCH * TOP_K]


def _plan_stream(num_tokens: int, use_pair: bool) -> tuple[int, int, int]:
    """Compute `(nmax, stages, grid)` for TU 2 (`pair`) or TU 3 (`gather`)."""
    key = (num_tokens, use_pair, os.environ.get("MOE_PLAN", ""), os.environ.get("MOE_NMAX", ""))
    if key in _STREAM_PLANS:
        return _STREAM_PLANS[key]

    exts = _ensure_extensions_built()
    ext = exts["pair" if use_pair else "gather"]
    cap = 16 if use_pair else 32
    nmax = min(cap, ((min(num_tokens, cap) + 7) // 8) * 8)
    ncap = int(os.environ.get("MOE_NMAX", _shape_tuning(num_tokens).get("MOE_NMAX", "0")) or 0)
    if ncap >= 8:
        nmax = min(nmax, (ncap // 8) * 8)

    routes = num_tokens * TOP_K
    limit = int(_DEV_INFO["limit"])
    per_sm = int(_DEV_INFO["per_sm"])
    static = int(_DEV_INFO["static_pair" if use_pair else "static_gather"])
    sms = int(_DEV_INFO["sms"])
    override = os.environ.get("MOE_PLAN", _shape_tuning(num_tokens).get("MOE_PLAN"))

    best: tuple[int, int, int] | None = None
    for ctas in (2, 1):
        per_cta = min(limit, per_sm // ctas - 1024) - static
        stages = 0
        for st in range(1, MAX_STAGES + 1):
            if int(ext.moe_smem_bytes(nmax, st, routes)) <= per_cta:
                stages = st
        if override:
            oc, ost = (int(v) for v in override.split(","))
            if oc != ctas:
                continue
            stages = min(stages, ost)
        if stages < ((2 if use_pair else 3) if ctas == 2 else 1):
            continue
        occ = int(ext.moe_occupancy(int(ext.moe_smem_bytes(nmax, stages, routes))))
        if occ >= ctas:
            best = (nmax, stages, ctas * sms)
            break

    if best is None:
        raise RuntimeError(f"streaming kernel does not fit (M={num_tokens}, pair={use_pair})")
    assert best[2] <= MAX_GRID
    _STREAM_PLANS[key] = best
    return best


def _plan_wide(num_tokens: int) -> tuple[int, int, int]:
    """Compute `(nmax, stages, grid)` for TU 4 (`wds1` wide RS-WGMMA engine)."""
    if num_tokens in _WIDE_PLANS:
        return _WIDE_PLANS[num_tokens]

    wide_ext = _ensure_extensions_built()["wide"]
    nmax = min(64, ((num_tokens + 7) // 8) * 8)
    limit = int(wide_ext.wds1_init())
    per_sm = int(wide_ext.wds1_smem_per_sm())
    static = int(wide_ext.wds1_static_smem())
    sms = int(wide_ext.wds1_sm_count())

    room = min(limit, per_sm - 1024) - static
    stages = max([st for st in range(1, 9) if int(wide_ext.wds1_smem_bytes(nmax, st, num_tokens * TOP_K)) <= room] or [0])
    if stages >= 1 and int(wide_ext.wds1_occupancy(int(wide_ext.wds1_smem_bytes(nmax, stages, num_tokens * TOP_K)))) >= 1:
        _WIDE_PLANS[num_tokens] = (nmax, stages, sms)
        return _WIDE_PLANS[num_tokens]
    raise RuntimeError(f"wide RS-WGMMA engine has no resident launch plan at M={num_tokens}")


def prepare(weights: Weights) -> dict:
    """Compile all 4 TUs in parallel, losslessly repack local expert banks, and allocate state workspace."""
    device = weights["w13"].device
    assert weights["w13"].shape[1] == 2 * D_EXPERT and weights["w13"].shape[2] == D_HIDDEN // 2
    assert weights["w2"].shape[1] == D_HIDDEN and weights["w2"].shape[2] == D_EXPERT // 2

    _ensure_extensions_built(device)

    bank_entry = repack_bank(weights, 0, N_LOCAL)
    bank_entry["key"] = (0, N_LOCAL)
    raw_bank = bank_entry["bank"]

    s9_bank, s9_ok = _s9_pack_bank(raw_bank)
    gs_exact = all(
        bool(torch.isfinite(bank_entry[k] * 16.0).all())
        and torch.equal((bank_entry[k] * 16.0) / 16.0, bank_entry[k])
        for k in ("gs13", "gs2")
    )
    s31_exact = bool(s9_ok and gs_exact)
    bank_entry["s31_exact"] = s31_exact

    if s31_exact:
        # Wide (`64 <= M <= 4096`): LV32 stage-column layout on S9 bank, followed by GF(2) XOR8B code transform and planar 6-bit scale pack.
        bank_entry["s31_wide"] = _pack_wide_planar_s9(_pack_xor8b_codes_inplace(_lv32_stage_bank_pack_t(s9_bank)))
        # Small paired (`9 <= M <= 32`): S9 6-bit scale bank with GF(2) XOR8B code transform.
        small_xor_bank = _pack_xor8b_codes_inplace(s9_bank)
        bank_entry["s31_small"] = small_xor_bank
        bank_entry["s31_gs13"] = (bank_entry["gs13"] * 16.0).contiguous()
        bank_entry["s31_gs2"] = (bank_entry["gs2"] * 16.0).contiguous()
        tiny_packed = tiny_bank(small_xor_bank)
    else:
        tiny_packed = None

    # Pre-warm launch plans across all standard & boundary batch regimes so cold CUDAGraph capture never queries attributes.
    for m_pair in (9, 16, 32):
        _plan_stream(m_pair, use_pair=True)
    for m_gather in (33, 48, 63):
        _plan_stream(m_gather, use_pair=False)
    for m_wide in (64, 128, 256, 512, 1024, 4096):
        _plan_wide(m_wide)

    torch.cuda.synchronize(device)
    return {
        "banks": {(0, N_LOCAL): bank_entry},
        "norm_w": weights["post_norm_w"].to(torch.bfloat16).contiguous(),
        "ws": _allocate_workspace(device),
        "tiny_banks": {(0, N_LOCAL): tiny_packed} if tiny_packed is not None else {},
        "s31_wide_enabled": True,
    }


def _compute_stream_mode(num_tokens: int) -> int:
    defaults = _shape_tuning(num_tokens)
    is_wide = num_tokens >= WIDE_MIN_TOKENS
    env = lambda k, bits: int(os.environ.get(k, defaults.get(k, "0")) or 0) & ((1 << bits) - 1)
    return (
        env("MOE_MODE", 2)
        | (env("MOE_RG", 8) << 8)
        | (env("MOE_SPECTEST", 1) << 19)
        | (env("MOE_TAPER_DIV", 3) << 24)
        | (env("MOE_TAPER", 3) << 27)
        | (env("MOE_GRAB_K", 4) << 20)
        | (int(os.environ.get("MOE_WG_NT", "3")) << 4)
        | ((int(os.environ.get("MOE_LPT", defaults.get("MOE_LPT", "1" if is_wide else "0")) or 0) & 1) << 3)
        | ((int(os.environ.get("MOE_STATIC", defaults.get("MOE_STATIC", "1" if (is_wide or num_tokens > 16) else "0")) or 0) & 1) << 2)
        | (0 if int(os.environ.get("MOE_CREL", "1") or 0) else 1 << 32)
        | (0 if int(os.environ.get("MOE_BITEM", "1") or 0) else 1 << 34)
        | ((int(os.environ.get("MOE_MIX", "1") or 0) & 1) << 36)
    )


def _launch_slice(
    x: torch.Tensor,
    ids: torch.Tensor,
    w: torch.Tensor,
    state: dict,
    ls_dev: torch.Tensor | None,
    ls_int: int,
    bank: dict,
    stream_mode: int,
    pre_eps: float = 1e-5,
) -> torch.Tensor:
    num_tokens = x.shape[0]
    routes = num_tokens * TOP_K
    ws = state["ws"]
    s31_exact = bank.get("s31_exact", False)

    # Regime 1 (`1 <= M <= 8`): TU 1 tiny engine
    if num_tokens in _TINY_PLANS and s31_exact:
        tiny_ext = _EXTS["tiny"]
        inter = torch.empty((routes, D_EXPERT), dtype=torch.bfloat16, device=x.device)
        out = torch.empty((num_tokens, D_HIDDEN), dtype=torch.bfloat16, device=x.device)
        tiny_sumsq = torch.empty(routes, dtype=torch.float32, device=x.device)
        nmax, stages, grid = _TINY_PLANS[num_tokens]
        gs13_t = bank["s31_gs13"]
        gs2_t = bank["s31_gs2"]
        tbank = state["tiny_banks"][bank["key"]]
        if num_tokens == 1:
            bs1_stages = int(os.environ.get("MOE_BS1_STAGES", "4"))
            bs1_mode = 3 | (4 if int(os.environ.get("MOE_BS1_CLUSTER", "0")) else 0)
            if int(os.environ.get("MOE_BS1_G128", str(TINY_BS1_GRID_CAP))):
                # Launch 128 CTAs (256 before C++ halving) so all 768 * nsl units divide evenly across resident CTAs.
                grid = min(grid, 256)
            tiny_ext.moe_stream(
                tbank, gs13_t, gs2_t, x, ids, w, ls_dev, ls_int, inter, ws["part"], state["norm_w"], out,
                ws["part"], ws["part_cnt"], ws["one_doneA"], ws["one_doneB"], tiny_sumsq, ws["one_ticket"],
                nmax, bs1_stages, grid, bs1_mode, None, None, float(pre_eps),
            )
        else:
            os8_mode = int(os.environ.get("MOE_OS8_MODE", "4"))
            use_bf16_ybuf = (num_tokens < 7) or (os8_mode in (3, 4))
            ybuf = torch.empty((routes // 2 if use_bf16_ybuf else routes, D_HIDDEN), dtype=torch.float32, device=x.device)
            route_map = torch.empty(MAX_SLOTS * RT_A, dtype=torch.int32, device=x.device)
            tiny_ext.moe_stream(
                tbank, gs13_t, gs2_t, x, ids, w, ls_dev, ls_int, inter, ybuf, state["norm_w"], out,
                ws["part"], ws["part_cnt"], route_map, ws["doneB"], tiny_sumsq, ws["ticket"],
                nmax, stages, grid, os8_mode, None, None, float(pre_eps),
            )
        return out

    # Regime 4 (`64 <= M <= 1024`): TU 4 wide RS-WGMMA + LV32 + XOR8B + S9 engine
    if s31_exact and state.get("s31_wide_enabled", True) and 64 <= num_tokens <= MAX_TOKENS_PER_LAUNCH:
        wide_ext = _EXTS["wide"]
        nmax, stages, grid = _plan_wide(num_tokens)
        out = torch.empty((num_tokens, D_HIDDEN), dtype=torch.bfloat16, device=x.device)
        ybuf = torch.empty((routes // 2, D_HIDDEN), dtype=torch.float32, device=x.device)
        inter = torch.empty((16, routes, 264), dtype=torch.bfloat16, device=x.device)
        xn = torch.empty_like(inter)
        wide_mode = (3 << 4) | (1 << 3) | (1 << 2) | (1 << 20) | (1 << 36)
        if num_tokens < 192:
            wide_mode |= (16 << 8) | (4 << 24) | (1 << 27)
        else:
            wide_mode |= 2 << 24
        subsplit_cfg = int(os.environ.get("MOE_WIDE_SUBSTAGE_SPLIT", str(WIDE_SUBSTAGE_SPLIT)))
        static_comp_cfg = int(os.environ.get("MOE_WIDE_STATIC_COMPUTE", str(WIDE_STATIC_COMPUTE)))
        bf16_part_cfg = int(os.environ.get("MOE_WIDE_BF16_PART", str(WIDE_BF16_PART)))
        if (
            (num_tokens < 192 and (subsplit_cfg & 1))
            or (192 <= num_tokens < 512 and (subsplit_cfg & 2))
            or (num_tokens >= 512 and (subsplit_cfg & 4) and stages >= 3)
        ):
            wide_mode |= 1 << 48
        if static_comp_cfg & 1:
            wide_mode |= 1 << 49
        if (num_tokens < 192 and (bf16_part_cfg & 1)) or (num_tokens >= 192 and (bf16_part_cfg & 2)):
            wide_mode |= 1 << 50
        wide_ext.wds1_stream(
            bank["s31_wide"], bank["s31_gs13"], bank["s31_gs2"],
            x, ids, w, ls_dev, ls_int, inter, ybuf, state["norm_w"], out,
            ws["part"], ws["part_cnt"], ws["doneA"], ws["doneB"], _aligned_sumsq_view(ws), ws["ticket"],
            nmax, stages, grid, wide_mode, None, xn, float(pre_eps),
        )
        return out

    # Regime 2 (`9 <= M <= 32`, `use_pair=True`) & Regime 3 (`33 <= M <= 63` or exact fallback, `use_pair=False`)
    use_pair = (9 <= num_tokens <= 32) and s31_exact
    ext = _EXTS["pair" if use_pair else "gather"]
    ybuf = torch.empty((routes // 2, D_HIDDEN), dtype=torch.float32, device=x.device)
    out = torch.empty((num_tokens, D_HIDDEN), dtype=torch.bfloat16, device=x.device)
    if use_pair:
        inter = torch.empty((routes, D_EXPERT), dtype=torch.bfloat16, device=x.device)
        xn = None
        nmax, stages, grid = _plan_stream(num_tokens, use_pair=True)
    else:
        inter = torch.empty((KCH, routes, 136), dtype=torch.bfloat16, device=x.device)
        xn = torch.empty((KCH, routes, 136), dtype=torch.bfloat16, device=x.device)
        nmax, stages, grid = _plan_stream(max(num_tokens, 33), use_pair=False)

    ext.moe_stream(
        bank["s31_small"] if use_pair else bank["bank"],
        bank["s31_gs13"] if use_pair else bank["gs13"],
        bank["s31_gs2"] if use_pair else bank["gs2"],
        x, ids, w, ls_dev, ls_int, inter, ybuf, state["norm_w"], out,
        ws["part"], ws["part_cnt"], ws["doneA"], ws["doneB"], _aligned_sumsq_view(ws), ws["ticket"],
        nmax, stages, grid, stream_mode, None, xn, float(pre_eps),
    )
    return out


def moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    state: dict,
    local_start: int | torch.Tensor = 0,
    bank_key: tuple[int, int] = (0, N_LOCAL),
) -> torch.Tensor:
    """Execute this EP rank's W4A16 MoE forward pass on the active CUDA stream."""
    bank = state["banks"][bank_key]
    num_tokens = x.shape[0]
    assert x.dtype == torch.bfloat16 and x.shape[1] == D_HIDDEN
    x_contig = x.contiguous()
    ids_contig = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)).contiguous()
    w_contig = (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()).contiguous()

    if isinstance(local_start, torch.Tensor):
        ls_dev, ls_int = local_start, 0
    else:
        ls_dev, ls_int = None, int(local_start)

    if num_tokens <= MAX_TOKENS_PER_LAUNCH:
        mode = _compute_stream_mode(num_tokens)
        return _launch_slice(x_contig, ids_contig, w_contig, state, ls_dev, ls_int, bank, mode)

    outs = []
    for start in range(0, num_tokens, MAX_TOKENS_PER_LAUNCH):
        end = min(start + MAX_TOKENS_PER_LAUNCH, num_tokens)
        slice_mode = _compute_stream_mode(end - start)
        outs.append(
            _launch_slice(
                x_contig[start:end],
                ids_contig[start:end],
                w_contig[start:end],
                state,
                ls_dev,
                ls_int,
                bank,
                slice_mode,
            )
        )
    return torch.cat(outs, dim=0)


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Official judge entrypoint (`harness/judge.py`)."""
    cfg = data["config"]
    assert cfg["d_hidden"] == D_HIDDEN and cfg["d_expert"] == D_EXPERT and cfg["top_k"] == TOP_K
    key = (cfg["local_start"], cfg["local_count"])
    assert key in state["banks"], f"no repacked bank for experts {key}"
    return moe_forward(
        data["hidden_states"],
        data["topk_ids"],
        data["topk_weights"],
        state,
        local_start=cfg["local_start"],
        bank_key=key,
    )


def run(data: Inputs, state: dict) -> torch.Tensor:
    """Alias for `kernel_fn(data, state)`."""
    return kernel_fn(data, state)
