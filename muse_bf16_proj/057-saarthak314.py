# okc: problem=muse_bf16_proj
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# ---- Third-party notice: Nathen Fernandes routes are derived from
# https://github.com/NathenFernandes/muse-bf16-proj, used under the MIT License below:
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- end of third-party notice
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""Dense projections for Muse Spark Open: skinny swap-AB tensor-core GEMV/GEMM with
losslessly compressed BF16 weights.

Math
----
``out[m, n] = x[m, k] @ W[n, k]^T`` for the five projection matrices of one
model (``qkv_gate``, ``o``, ``pooler``, ``unpooler``, ``router``). The router's
FP32 weights run as a BF16 hi + lo pair concatenated along K with FP32
accumulation, as SGLang does above 8 tokens.

Lossless 12-bit weights (BF16 projections)
-------------------------------------------
Each BF16 weight is stored as its low byte (exponent bit 0 + 7 mantissa bits,
raw) and a 4-bit code for its high byte (sign + exponent bits 7..1, as an
offset into an 8-value window chosen per matrix, the window covering the most
weights). The kernel rebuilds the exact BF16 bits in registers (a few integer
ops per weight). The rare weights whose exponent falls outside the window
(tiny magnitudes) are exact-corrected: the kernel adds ``x[:, k] * (w -
w_decoded)`` for each of them (both factors exact in FP32), so every output
equals the product with the original weights up to FP32 accumulation order.
``prepare()`` rejects a packing whose escape share exceeds
``1 / MAX_ESCAPE_DENOMINATOR`` or whose correction is not exact in FP32, and
falls back to uncompressed fragments.

Why the kernels look the way they do
------------------------------------
Weights dominate: for m <= 64 every weight byte is streamed once from HBM
straight into registers, in mma.m16n8k16 fragment order (prepared once), and
multiplied against x (staged in shared memory) on BF16 tensor cores with FP32
accumulation. Split-K across warps (shared-memory reduction) and across CTAs
(FP32 partials + a self-resetting semaphore; the last CTA of a row block
reduces) keeps ~128 CTAs streaming on every shape.

Routes (chosen per layer and token count m by ``_static_choice`` / ``_autotune``)
---------------------------------------------------------------------------------
* ``sk2`` -- m <= 32, swapped operands, no cross-CTA reduction (the production
  skinny path on sm_90). ``skinny`` (TMA-streamed tensor-core GEMV) is the
  fallback / pre-sk2 path, kept for non-sm_90 and as the autotuner's
  alternative.
* ``cgemv`` / ``sgemv`` / ``rgemv`` -- m == 1 scalar GEMV specialists.
* ``wide`` / ``gemm`` / ``gq`` / ``gqx`` -- m 33..256 TMA + wgmma GEMMs
  (``wide`` is the BF16 route; the router uses ``wide``/``gemm``/``rk``).
* ``rk`` -- router-only split-K GEMM (order-dependent FP32 adds, inside the
  router tolerance).
* ``cutlass`` -- CUTLASS pingpong GEMM, pooler m == 256 only, built in the
  background during ``prepare()``; a failed build just drops the route.
* ``torch`` / ``torchT`` -- cuBLAS fallbacks (``F.linear`` / ``mm`` on a
  K-major copy). Any custom path that fails ``_selftest`` is disabled in
  favour of cuBLAS.

Design of this file
--------------------
* One Python file; native CUDA only, compiled once by
  ``torch.utils.cpp_extension.load_inline`` (``_get_ext`` / ``_build_cutlass``).
* The CUDA sources are string constants, kept verbatim: the kernels, tile
  sizes, and launch configs in them are the tuned behaviour and are not
  touched by this refactor. Python only assembles dispatch tables into them
  (``@@PLACEHOLDER@@``) and prepares their inputs.
* ``prepare(weights)`` builds every weight layout once (compressed streams,
  escape tables, workspaces) into ``state``; ``kernel_fn(data, state)`` runs
  one projection. Fresh outputs are allocated on every call; nothing is
  cached across calls except the compiled extensions and the per-shape
  autotune choice in ``state``.
* CUDA-graph capturable: the timed paths perform no host synchronisation
  (``_selftest`` / ``_autotune`` synchronise only during ``prepare()``).
* Config tables live next to the kernel they configure. Constants that more
  than one helper needs live in the "Shared constants" section below.
"""

import importlib.util
import os
import sys
import threading
from typing import TypedDict

import torch
import torch.nn.functional as F

from torch.utils.cpp_extension import load_inline

_SK2_DELAY = int(os.environ.get("SK2_DELAY_ESC", "0"))


EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128
MAX_ESCAPE_DENOMINATOR = 200
BASE4_REPLICATE = 0x01010101
TMA_MIN_STAGES = 2
TMA_MAX_STAGES = 8
SM90_SMEM_BUDGET_BYTES = 112 * 1024
SM80_SMEM_BUDGET_BYTES = 40 * 1024
SK2_MIN_STAGES = 2
SK2_MAX_STAGES = 16
SELFTEST_SEED = 1234
AUTOTUNE_SEED = 4321
AUTOTUNE_REPS = 24
L2_FLUSH_ROWS = 65_536
SK2_DEFAULT_RING_CAP_KB = 200
SK2_RING_SMEM_BUDGET_BYTES = 232_448



class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
@@BODY@@
"""

MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,
// x evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""

WG_HELPERS = r"""
// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }


// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}


"""


def wgmma_rs_defs(bns):
    """Generate wgmma_bn (register-sourced A) overloads for m64nBNk16 bf16."""
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        a0 = nacc
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        pi = a0 + 5
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{pi}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n"
      "}}\\n"
      : {cons}
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}}""")
    return "\n".join(out)


TMA_SRC = r"""
// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].
// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.
// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;                       // consumer threads
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)
  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);       // k-steps per consumer warp
  const int nst = NS / KS;              // stages
  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;

  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // first stages go out right away (no wait for the CTA barrier)
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row
  __syncthreads();

  if (warp == NW) {
    // ---------------- producer: this CTA's weight stream is contiguous
    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
    }
    return;
  }

  // ---------------- consumers
  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    // this CTA's exact-correction entries -> smem (tracked by x part 0's mbarrier below)
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;  // k per part

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];

  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B
  }

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage's last k
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    // pull this warp's stage data into registers, then hand the slot back to the producer at once
    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit's first k-step (multiple of 64)
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }

  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  // per-warp partials -> shared memory: red[w][row16][TOK]
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter
  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.
  // Counters only ever increase (both modes), so the modes can share them.
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      while (*((volatile int*)(counters + rb)) - target < 0) __nanosleep(20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }  // dist || s_last
}

template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
static void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,
                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {
  constexpr int NW = RG * WS;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  int Kc = Kp / splits;
  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);
  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;
  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  dim3 grid(N / (RG * 16), splits);
  int dev = 0, nsm = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);
  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,
      M, N, Kp, Kx, splits, nrg, dist, dg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
                at::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@TMA_DISPATCH@@
  TORCH_CHECK(false, "skinny_tma: no config");
}
"""

MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

"""

GEMM_SRC = r"""

@@WGMMA_SS_DEFS@@

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16
  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;           // consumer threads
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();

  if (warp >= NWG * 4) {
    // ---------------- producer warp (one lane)
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }

  // ---------------- consumers
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    // release the previous stage once its wgmmas are done (keep one group in flight)
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    while (true) {
      int v = *((volatile int*)(counters + rb));
      if (v - target >= 0) break;
      __nanosleep(32);
    }
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
static void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;
  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);
  dim3 grid(N / BM, splits);
  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      M, N, Kp, Kx, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@GEMM_DISPATCH@@
  TORCH_CHECK(false, "gemm90: no config");
}
"""


SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    if (COMP) {   // this CTA's escape table
      if constexpr (CL == 1) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      mbar_expect_tx(pbar, pmax * 8);
      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    }
    if constexpr (CL == 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    return;
  }
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    if constexpr (CL > 1) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[1];
      at_[0].id = cudaLaunchAttributeClusterDimension;
      at_[0].val.clusterDim.x = CL;
      at_[0].val.clusterDim.y = 1;
      at_[0].val.clusterDim.z = 1;
      lc.attrs = at_;
      lc.numAttrs = 1;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""


WIDE_SRC = r"""
// ============================================================================ wide kernel (m 33..128)
// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),
// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the
// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check
// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapA, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):
  // thread 0 issues the stage copies.
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }

  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    if constexpr (HLW) {   // router: BF16 hi and lo tiles [64 rows x 64 k] by TMA (128B swizzle) from [hi | lo]
      tma_load_2d_ef(st + B_BYTES, &mapA, full0 + 8 * slot, (u0 + i) * 64, rb * 64);
      tma_load_2d_ef(st + B_BYTES + 8192, &mapA, full0 + 8 * slot, K + (u0 + i) * 64, rb * 64);
    } else {
      bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
    }
  };
  const bool producer = tid == 0;
  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    if constexpr (HLW) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
  // escape table + the x values it needs -> shared memory (used after the main loop)
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }

  // ---------------- consumers
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
      // router: SS-wgmma on the TMA'd hi and lo tiles (no register-sourced operands: the wgmma pipeline stays full)
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + j * 32), make_desc_sw128(st + j * 32));
#pragma unroll
      for (int j = 0; j < 4; ++j)
        wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + 8192 + j * 32), make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
    }
    }  // !HLW
    // stage i-1's wgmmas are complete (one group in flight) -> its slot can be refilled
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  // ---------------- exact corrections for escapes (table + x values staged at kernel start)
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }

  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  named_bar(1, NT);
  if (tid == 0) {
    // release: every thread's partial (ordered before the CTA barrier) is visible before the count; acquire on the
    // spin makes the other CTAs' partials visible to this CTA after the barrier below
    int old;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(counters + zh * nrb + rb) : "memory");
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      int v;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counters + zh * nrb + rb) : "memory");
      } while (v - target < 0);
    } else if (s_last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}

template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
static void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,
                        int M, int N, int K, int splits) {
  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;
  const int nz = (M + TOK - 1) / TOK;   // token blocks (same weight stream: concurrent CTAs share it in L2)
  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;
  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;
  int dev = 0;
  cudaGetDevice(&dev);
  static bool attr_done = false;
  if (!attr_done) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  CUtensorMap mB, mA;
  memset(&mB, 0, sizeof(mB));
  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);
  mA = mB;
  if (HLW && major >= 9) mA = make_map_2d(Wst.data_ptr(), (uint64_t)Wst.size(0), (uint64_t)Wst.size(1), 64);   // [hi | lo]
  dim3 grid(N / (NWG * 64), splits, nz);
  int nsm = 0, per_sm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);
  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mB, mA, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {
  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;
  @@WIDE_DISPATCH@@
  TORCH_CHECK(false, "wide: no config");
}
"""


def wgmma_ss_defs(bns):
    out = []
    for bn in bns:
        nacc = bn // 2
        regs = ", ".join(f"%{i}" for i in range(nacc))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
        a, b, p = nacc, nacc + 1, nacc + 2
        out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{p}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"
      "}}\\n"
      : {cons}
      : "l"(da), "l"(db), "r"(1));
}}""")
    return "\n".join(out)


CPP_SRC = """
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);
void sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);
void gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
         int64_t cl, int64_t nstage);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
"""

WEIGHT_ROWS = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
COMPRESSED_LAYERS = {"qkv_gate", "o", "pooler", "unpooler"}
UNPOOLER_SLICE_ROWS = 1024

_ext = None


TMA_CONFIGS = {
    ("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
    ("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
    ("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
    ("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
    ("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
}
USE_WGM = True
WGM_SM80_TEST = False


def _tma_nstage(nw, comp, sm90, ks, hl=False):
    """Pipeline stages for a skinny config: as many as fit the smem budget."""
    chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
    budget = SM90_SMEM_BUDGET_BYTES if sm90 else SM80_SMEM_BUDGET_BYTES
    return max(TMA_MIN_STAGES, min(TMA_MAX_STAGES, budget // (nw * chunk)))


TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
           ("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
           ("o", 32): (4, 16, 1, 4)}


def _tma_cfg_items():
    items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(TMA_CONFIGS.items())]
    items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(TMA_ALT.items())]
    return items


def _tma_srcs(sm90):
    lines = {}
    for key, (splits, rg, wsn, ks) in _tma_cfg_items():
        if key[0] == "alt":
            layer, mtk = key[1], _mt_key(key[2])
        else:
            layer, mtk = key
        mt = max(mtk, 1)
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        comp = 0 if f32 else 1
        hl = f32
        ns = _tma_nstage(rg * wsn, comp, sm90, ks, hl)
        if f32 and mt >= 4:
            ns = min(ns, 3)
        n_cfg = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and mtk <= 1) else WEIGHT_ROWS[layer]
        wgm = bool((sm90 or WGM_SM80_TEST) and comp and USE_WGM and rg % 4 == 0 and mtk >= 2)
        line = (f"if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) "
                f"{{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, "
                f"counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}")
        lines.setdefault(line, []).append(key)
    return TMA_SRC.replace("@@TMA_DISPATCH@@", "\n  ".join(lines)).replace("@@TMA_NAME@@", "skinny_tma_a")


GEMM_CONFIGS = {
    ("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
    ("router", 64): (2, 32, 8),
    ("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
    ("router", 128): (2, 32, 6),
    ("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
    ("router", 256): (2, 32, 4),
}


GEMM_DIAG = False




def _gemm_src(sm90):
    lines = []
    for (layer, bn), (nwg, splits, stages) in sorted(GEMM_CONFIGS.items()):
        f32 = layer == "router"
        ot = "float" if f32 else "__nv_bfloat16"
        for a_s in ((0, 1) if (not f32 and GEMM_DIAG) else (0,)):
            lines.append(f"if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) "
                         f"{{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}")
    bns = sorted({bn for (_, bn) in GEMM_CONFIGS})
    return (GEMM_SRC.replace("@@WGMMA_SS_DEFS@@", wgmma_ss_defs(bns))
            .replace("@@GEMM_DISPATCH@@", "\n  ".join(dict.fromkeys(lines))))


GQ_SRC = r"""
// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma
// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B
// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share
// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their
// accumulators to rank 0 by st.async (completing rank 0's barrier transaction count); rank 0 adds and stores BF16.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
          __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int U = K >> 6;
  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer's half of our rows
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release
    // issued after a copy is in flight waits for it, and the stages only need this CTA's barriers)
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        if (i >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();   // the previous stage's group is done: hand its slot back
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  if constexpr (CL <= 2) {
    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums
    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory
    // staging tile [wg][token][rows] so that each token's rows are written as contiguous 16-byte chunks.
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's qbar is initialized
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
#pragma unroll
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
      }
    }
    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup's ring reads are over: wg_wait<0> above;
    // the TMA writes all landed before the last full-barrier wait)
    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    {
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;   // this warp's first kept row
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;               // 16-byte chunks per token row
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
      }
    }
    return;
  }
}

template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +
                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);
  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if constexpr (CL > 1) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / BM * CL);
    lc.blockDim = dim3(NWG * 128 + 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = CL;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
  } else {
  }
}

void gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage) {
  @@GQ_DISPATCH@@
  TORCH_CHECK(false, "gq: no config");
}
"""

GQ_CONFIGS = {
    ("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 8),
}
USE_GQ = True

GQX_SRC = r"""
// ============================================================================ gqx (m 33..256): BF16 weights, big tiles
// CTA = BM = 64 NWG weight rows x BN tokens over 1/CL of K; a cluster of CL CTAs covers all of K for one row block.
// Ring of TMA'd W [BM x 64] and x [BN x 64] tiles (128B swizzle) fed by a producer warp; warpgroup w runs SS-wgmma
// m64nBN on rows [64w, 64w + 64). Reduction: after every rank's main loop (cluster barrier: every ring is free), each
// rank owns BN/CL tokens; every thread st.async's the other ranks' token blocks of its accumulator fragment into the
// owner's ring space ([src rank][thread][4 JR floats]) and sums the CL-1 incoming copies of its own block.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
           __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NTH = NWG * 128;
  constexpr int NB = BN / 8;                 // 8-token blocks of the tile; rank r owns blocks [r NB / CL, (r+1) NB / CL)
  constexpr int JM = (NB + CL - 1) / CL;     // most blocks a rank owns
  static_assert(CL <= NB, "gqx: every rank owns at least one token block");
  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;
  // CL > 1: this rank's accumulator fragments [NB][NTH] float4, outside the ring (written right after the main loop)
  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
  float* recv = reinterpret_cast<float*>(gbase);   // [CL][NTH][4 JM] (the ring, once every rank is done with it)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t crank = 0;
  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int rb = blockIdx.x / CL;
  const int U = K >> 6;
  const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(rbar, 1);

    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();

  if (warp == NWG * 4) {   // producer: refills; then joins the cluster barrier
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait: a sleeping producer refills late
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) {   // the consumers' two cluster barriers (fragments written, reads done)
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  if constexpr (CL > 1) {
    // 1) fragments out right away (own area: no need to wait for the other ranks' main loops), 2) one cluster
    // barrier, 3) the owner of each token block sums the other ranks' copies over DSMEM, stages BF16 [token][64 rows]
    // in its own (free) ring and 4) writes each token's 64 rows as 128 contiguous bytes; 5) exit barrier
#pragma unroll
    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);   // [owned tokens][BM rows]
    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;
    const int rl = wg * 64 + (warp & 3) * 16 + g;   // this thread's first row within the tile
#pragma unroll
    for (int r = 0; r < CL; ++r) {
      if (r != (int)crank) continue;
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;
        float4 pv[CL];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");
        }
        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
#pragma unroll
        for (int r2 = 0; r2 < CL; ++r2) {
          if (r2 == r) continue;
          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;
        }
        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;   // token within the owned slice
        stg[tl * BM + rl] = __float2bfloat16_rn(v0);
        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);
        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);
        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);
      }
    }
    named_bar(1, NTH);
    {
      constexpr int CH = BM / 8;                 // 16-byte chunks per token row
      const int nt = 8 * (jhi - jlo);
      for (int idx = tid; idx < nt * CH; idx += NTH) {
        const int tt = idx / CH, c = idx - tt * CH;
        const int tok = 8 * jlo + tt;
        if (tok < M)
          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =
              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);
      }
    }
    // nobody leaves while another rank may still read its fragments
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else {
  }
}

template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gqx(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 + (CL > 1 ? (size_t)(BN / 8) * NWG * 128 * 16 : 0);
  auto kern = gqx_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / BM * CL);
  lc.blockDim = dim3(NWG * 128 + 32);
  lc.dynamicSmemBytes = smem;
  lc.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = CL;
  at_[0].val.clusterDim.y = 1;
  at_[0].val.clusterDim.z = 1;
  lc.attrs = at_;
  lc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
}

void gqx(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
         int64_t cl, int64_t nstage) {
  @@GQX_DISPATCH@@
  TORCH_CHECK(false, "gqx: no config");
}
"""

GQX_CONFIGS = {
    ("qkv_gate", 128): (1, 3, 8),
}
USE_GQX = True
TORCHT_LAYERS = ("unpooler", "o")


def _gqx_src(sm90):
    lines = []
    for (layer, bn), (nwg, cl, ns) in sorted(GQX_CONFIGS.items()):
        lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
                     f"{{ launch_gqx<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
    return GQX_SRC.replace("@@GQX_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def _gqx_bn(m):
    return 128 if m <= 128 else 256


def _run_gq_family(x, layer, m, n, k, state, configs, bn_of_m, method):
    """Run a gq/gqx cluster GEMM: same call shape, different config table and
    entry point (gq = plain BF16 weights, gqx = big tiles)."""
    bn = bn_of_m(m)
    nwg, cl, ns = configs[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    getattr(_get_ext(), method)(state["raw"][layer], x, out, m, n, k, bn, nwg, cl, ns)
    return out


def _run_gqx(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQX_CONFIGS, _gqx_bn, "gqx")



RGEMV_SRC = r"""
// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every
// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}


// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns
// k = 8i (one 16 B load per row and one of x), fixed-order reductions.
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / NTH / 8;
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint4 w[ROWS][PER], xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);
      float v = acc[r];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][NWARP];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {
  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");
  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {
  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");
  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,
      (int)W.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _gq_src(sm90):
    lines = []
    for (layer, bn), (nwg, cl, ns) in sorted(GQ_CONFIGS.items()):
        lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
                     f"{{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
    return GQ_SRC.replace("@@GQ_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def _gq_bn(m):
    return 64 if m <= 64 else 128 if m <= 128 else 256


def _run_gq(x, layer, m, n, k, state):
    return _run_gq_family(x, layer, m, n, k, state, GQ_CONFIGS, _gq_bn, "gq")



WIDE_CONFIGS = {
    ("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
    ("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
    ("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
    ("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
}


def _wide_key(m):
    return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)


def _wide_src(sm90):
    lines = []
    for (layer, tok, nz), (nwg, splits, stages) in sorted(WIDE_CONFIGS.items()):
        hl = layer == "router"
        ot = "float" if hl else "__nv_bfloat16"
        lines.append(f"if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) "
                     f"{{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, "
                     f"M, N, K, splits); return; }}")
    return WIDE_SRC.replace("@@WIDE_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


RK_SRC = r"""
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}
"""


def _rk_src(sm90):
    if sm90:
        return RK_SRC


def _get_ext():
    """Compile everything as one CUDA translation unit with load_inline.

    no_implicit_headers: the CUDA file includes only the ATen headers it needs
    (torch/types.h alone costs ~45 s of nvcc time).
    """
    global _ext
    if _ext is None:
        major, minor = torch.cuda.get_device_capability()
        sm90 = major >= 9
        arch = f"{major}{minor}a" if sm90 else f"{major}{minor}"
        skinny = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", WG_HELPERS if sm90 else "")
        rs_defs = wgmma_rs_defs([8, 16, 32, 64, 128]) if sm90 else ""
        cuda_src = (skinny + rs_defs + _tma_srcs(sm90) + MAP_SRC + _gemm_src(sm90)
                    + _wide_src(sm90) + _sk2_src(sm90) + _gq_src(sm90) + _gqx_src(sm90)
                    + RGEMV_SRC + _rk_src(sm90))
        _ext = load_inline(
            name=f"okc_bf16proj_v141_{arch}" + (f"_dly{_SK2_DELAY}" if _SK2_DELAY else ""),
            cpp_sources="#include <torch/extension.h>\n" + CPP_SRC,
            cuda_sources=cuda_src,
            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "gqx", "rgemv", "sgemv", "cgemv", "rk"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={_SK2_DELAY}"] if _SK2_DELAY else []),
            no_implicit_headers=True,
            verbose=False,
        )
    return _ext


CUTLASS_LAYERS = {"pooler"}
CUTLASS_BUILD_TIMEOUT = 170
CUTLASS_SRC = r"""
/***************************************************************************************************
 * The GEMM below instantiates NVIDIA CUTLASS 3.x/4.x templates (header-only, compiled from the CUTLASS headers that
 * ship in this image's FlashInfer package; nothing prebuilt is linked). Its type composition follows CUTLASS's Hopper
 * GEMM examples (examples/48_hopper_warp_specialized_gemm, 49_hopper_gemm_with_collective_builder), so it carries
 * CUTLASS's license notice:
 *
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************************************/
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
using namespace cute;
using EA = cutlass::bfloat16_t; using LA = cutlass::layout::RowMajor;
using EB = cutlass::bfloat16_t; using LB = cutlass::layout::ColumnMajor;
using EC = cutlass::bfloat16_t; using LC = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _64, _64>;
using ClusterShape = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, EC, LC, 8, EC, LC, 8,
    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
int64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  return (int64_t)Gemm::get_workspace_size(args);
}
void cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws) {
  const int M = W.size(0), K = W.size(1), N = x.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},
      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},
      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};
  Gemm gemm;
  TORCH_CHECK((size_t)ws.numel() >= Gemm::get_workspace_size(args), "cut_gemm: workspace");
  auto st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cut_gemm: cannot implement");
  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "cut_gemm: init");
  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "cut_gemm: run");
}
"""
_cut_ext = None
_cut_err = None


def _build_cutlass():
    """Build the CUTLASS extension (sm_90 only); on any failure record it and leave the route out."""
    global _cut_ext, _cut_err
    try:
        major, minor = torch.cuda.get_device_capability()
        spec = importlib.util.find_spec("flashinfer")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("flashinfer (CUTLASS headers) not installed")
        root = os.path.join(list(spec.submodule_search_locations)[0], "data", "cutlass")
        inc = [os.path.join(root, "include"), os.path.join(root, "tools", "util", "include")]
        if not all(os.path.isdir(d) for d in inc):
            raise RuntimeError("CUTLASS headers missing under " + root)
        _cut_ext = load_inline(
            name=f"okc_bf16proj_v141_cutlass_{major}{minor}a",
            cpp_sources="#include <torch/extension.h>\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out);\n"
                        "void cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws);",
            cuda_sources=CUTLASS_SRC, functions=["cut_ws", "cut_gemm"], extra_include_paths=inc,
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a", "-DNDEBUG"],
            verbose=False)
    except Exception as e:
        _cut_ext, _cut_err = None, f"{type(e).__name__}: {str(e)[:200]}"


def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 for a matrix.

    Returns (base, offset): ``base`` is the window's lowest exponent, and
    ``offset`` is each weight's exponent clamped into [0, EXPONENT_WINDOW).
    The window is chosen to cover the most weights, so the fewest weights
    need exact correction as escapes.
    """
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack(
        [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
    )
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    """Weights whose exponent falls outside [base, base + EXPONENT_WINDOW)."""
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def pack_fragments(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
    n, k = w.shape
    t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
    t = t.permute(0, 3, 2, 5, 4, 1, 6)
    return t.contiguous().view(n // 16, k // 16, 32, 8)


def pack_compressed(w: torch.Tensor):
    """Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    e71 = hi & 0x7F
    base, o = _exponent_window(e71)
    code = ((hi >> 7) << 3) | o
    dec_hi = ((hi >> 7) << 7) | (base + o)
    dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
    esc = _escapes(e71, base)
    n_esc = int(esc.sum())
    if n_esc > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    rows, cols = esc.nonzero(as_tuple=True)
    wtrue = w[rows, cols].float()
    wdec = dec[rows, cols].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lo_f = pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
    cd_f = pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
    nrg, S = n // 16, k // 16
    lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
    lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
    cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))
    cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
    packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
    order = torch.argsort(rows * k + cols)
    rows, cols, delta = rows[order], cols[order], delta[order]
    rg_idx = rows // 16
    poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
    poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
    return {
        "packed": packed,
        "base4": base * BASE4_REPLICATE,
        "poff": poff,
        "pk": cols.to(torch.int32).contiguous(),
        "pr": (rows % 16).to(torch.int32).contiguous(),
        "pd": delta.to(torch.float32).contiguous(),
        "n_esc": n_esc,
    }


def build_patch_table(c, n_cfg, k, splits, rg):
    """Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:
    int2 [num_ctas][pmax]; entry 0 = (count, 0); entries = ((row_local << 16) | k_local, delta bits)."""
    dev = c["pk"].device
    rows_cta = rg * 16
    nrb = n_cfg // rows_cta
    nunits = k // 64
    poff = c["poff"].long()
    nrg_all = poff.numel() - 1
    rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
    rows = rgi * 16 + c["pr"].long()
    cols = c["pk"].long()
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
    unit = cols // 64
    spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
    k_start = (spl * nunits // splits) * 64
    cta = spl * nrb + rows // rows_cta
    ncta = nrb * splits
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta, stable=True)
    cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
    tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
    return tab.contiguous(), pmax


def build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
    """Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows.
    WS > 1: [cta = sp * nrb + rb][stage][warp][chunk].  WS == 1: [rb][stage over all K][warp][chunk] (independent of
    splits; a CTA reads its contiguous stage range).  src: compressed [nrg, K/64, 3, 32, 16] uint8 or uncompressed
    fragments [nrg, K/16, 32, 8] bf16."""
    dev = src.device
    nw = rg * wsn
    nrb = (n_cfg // 16) // rg
    ar = lambda n: torch.arange(n, device=dev)
    if wsn == 1:
        s_all = (k // 16) // ks
        rb = ar(nrb).view(-1, 1, 1, 1)
        st = ar(s_all).view(1, -1, 1, 1)
        w = ar(nw).view(1, 1, -1, 1)
        rg_idx = rb * rg + w
        if comp:
            u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
            return src[rg_idx, u_idx].contiguous()
        s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
        return src[rg_idx, s_idx].contiguous()
    kc = k // splits
    ns = kc // (16 * wsn)
    nst = ns // ks
    sp = ar(splits).view(-1, 1, 1, 1, 1)
    rb = ar(nrb).view(1, -1, 1, 1, 1)
    st = ar(nst).view(1, 1, -1, 1, 1)
    w = ar(nw).view(1, 1, 1, -1, 1)
    rg_idx = rb * rg + w % rg
    if comp:
        ku = ar(ks // 4).view(1, 1, 1, 1, -1)
        u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
        out = src[rg_idx, u_idx]
    else:
        j = ar(ks).view(1, 1, 1, 1, -1)
        s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
        out = src[rg_idx, s_idx]
    return out.contiguous()


SK2_CONFIGS = [
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
    ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
    ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1),
    ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1),
    ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1),
]
SK2_PICK = {
    ('o', 8): 'o8h_r88',
    ('o', 16): 'o16t_r68',
    ('o', 32): 'o32h_r100',
    ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler16t_r192',
    ('pooler', 32): 'pooler32_r144',
    ('qkv_gate', 8): 'qkv8t_r144',
    ('qkv_gate', 16): 'qkv16t_r200',
    ('qkv_gate', 32): 'qkv32_r208',
    ('router', 8): 'router',
    ('router', 16): 'router',
    ('router', 32): 'router',
    ('unpooler', 8): 'slice8_r192',
    ('unpooler', 16): 'unpooler16t_r72',
    ('unpooler', 32): 'unpooler32_r144',
}
SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
USE_SK2 = True
WIDE_BF16 = False


def _sk2_name(layer, m):
    return SK2_PICK[(layer, _sk2_tokr(m))]


def _sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _sk2_geom(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl = layer == "router"
    tu = 2048 if hl else 768
    ups = WSK * UPW
    wby = NWR * WSK * UPW * NT * tu
    xby = ups * tokr * 128
    sst = (xby + wby + 1023) // 1024 * 1024
    nst = -(-(SK2_K[layer] // (ups * 64)) // CL)
    mt = 2 if tokr == 32 else 1
    toks = 16 * mt
    cp = R + 1
    nesc = 4 if not hl else 1
    rp = R + ((40 - (R % 32)) % 32)
    extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
             + 64 * 8 + 128)
    cap_kb = SK2_DEFAULT_RING_CAP_KB
    tail = name.rsplit("_r", 1)
    if len(tail) == 2 and tail[1].isdigit():
        cap_kb = int(tail[1])
    ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
    nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
    return hl, nstage


def _sk2_src(sm90):
    lines = []
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        for tokr in (8, 16, 32):
            if SK2_PICK.get((layer, tokr)) != name:
                continue
            hl, nstage = _sk2_geom(cfg, tokr)
            mt = 2 if tokr == 32 else 1
            ot = "float" if hl else "__nv_bfloat16"
            lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
                         f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
    return SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not bool(((wdec + delta) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


CG_CONFIGS = {"qkv_gate": (2, 256), "o": (2, 64), "unpooler": (2, 128), "pooler": (2, 512)}


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()


SK2_BALANCE = True
SK2_BALANCE_LAYERS = {"qkv_gate"}


def sk2_balance_perm(w, n_rows, R):
    """Row order for R-row sk2 blocks over the first n_rows rows of w: rows sorted by escape count and snake-dealt, so
    every block holds ~the same number of escapes (the escape warps' work sets the CTA tail). perm[p] = original row."""
    wl = w[:n_rows]
    bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    cnt = _escapes(e71, base).sum(1)
    G4 = 4
    tcnt = cnt.view(n_rows // G4, G4).sum(1)
    order = torch.argsort(tcnt, descending=True, stable=True)
    TB = R // G4
    nb = n_rows // R
    i = torch.arange(n_rows // G4, device=w.device)
    rnd, pos = i // nb, i % nb
    blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
    tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
    tperm[blk * TB + rnd] = order
    return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)


def sk2_table_add_perm(tab, pmax, perm, R):
    """Append each CTA's row map (R int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    ncta = tab.shape[0]
    pm2 = pmax + R // 2
    pm2 += pm2 % 2
    out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
    out[:, :pmax] = tab
    out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
    out[:, 0, 1] = pmax
    return out.contiguous(), pm2


def sk2_table(comp, n_cfg, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits); the kernel forms the exact correction (w - decode(w)) itself."""
    dev = comp["rows"].device
    rows, cols, delta = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_cfg
    rows, cols, delta = rows[keep], cols[keep], delta[keep]
    ncta = n_cfg // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = delta.to(torch.int32)
    return tab.contiguous(), pmax


def sk2_prepare(weights, state):
    state["sk2"] = {}
    dev = weights["o"].device
    shared = {}
    for ci, cfg in enumerate(SK2_CONFIGS):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        w = weights[layer]
        if layer == "router":
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            T, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
                             sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
            stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
            tab, pmax, b4 = state["dummy"], 0, 0
        else:
            perm = None
            if SK2_BALANCE and CL == 1 and layer in SK2_BALANCE_LAYERS:
                pkey = (layer, n_rows, R)
                bal = state.setdefault("sk2_bal", {})
                if pkey not in bal:
                    pr = sk2_balance_perm(w, n_rows, R)
                    bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                perm, comp = bal[pkey]
                if comp is None:
                    perm = None
            if perm is None:
                comp = state.setdefault("sk2_comp", {}).get(layer)
                if comp is None:
                    comp = sk2_compress(w.contiguous())
                    state["sk2_comp"][layer] = comp
            if comp is None:
                continue
            lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)
            if lkey not in shared:
                tab, pmax = sk2_table(comp, n_rows, R)
                if perm is not None:
                    tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                shared[lkey] = (sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
            stream, tab, pmax = shared[lkey]
            b4 = comp["base4"]
        state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
    state.pop("sk2_comp", None)
    state.pop("sk2_bal", None)


def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    name = _sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
    return out


def _mt_key(m):
    return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8


def _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg):
    """Ensure one skinny decomposition's prepared inputs exist in ``state``:
    the per-CTA weight stream, its split-K counter, and (compressed only) its
    per-CTA escape table. Idempotent: shared decompositions are built once."""
    key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
    if key not in state["streams"]:
        state["streams"][key] = build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
    ckey = (name, splits, rgc, wsn, ks, n_cfg)
    if ckey not in state["cnt"]:
        state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
        state["tabs"][(name, splits, rgc, n_cfg)] = build_patch_table(c, n_cfg, kk, splits, rgc)


def prepare(weights):
    _get_ext()
    cut_thread = None
    if CUTLASS_LAYERS and torch.cuda.get_device_capability()[0] >= 9 and _cut_ext is None and _cut_err is None:
        cut_thread = threading.Thread(target=_build_cutlass, daemon=True)
        cut_thread.start()
    dev = weights["qkv_gate"].device
    sm90_ = torch.cuda.get_device_capability()[0] >= 9
    old_paths = not (sm90_ and USE_SK2)
    state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
    state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
    ws_floats = 0
    for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
        mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
        ws_floats = max(ws_floats, splits * mmax * WEIGHT_ROWS[lname])
    for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
        ws_floats = max(ws_floats, splits * mm * WEIGHT_ROWS[lname])
    state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
    gemm_floats = 0
    for (lname, bn), (nwg, splits, stages) in GEMM_CONFIGS.items():
        gemm_floats = max(gemm_floats, (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
    for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
        gemm_floats = max(gemm_floats, nz * (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
    state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
    for name, w in weights.items():
        if name == "router":
            _get_small_router_ext()
            state["router_small"] = pack_small_router(w)
            assert state["router_small"].is_contiguous() and state["router_small"].data_ptr() % 128 == 0
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_f32"] = w.float().contiguous()
            state["router_lo_t"] = lo.t().contiguous()
            state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()
            state["rk_zc"] = torch.zeros(8, dtype=torch.int32, device=w.device)
            src = torch.stack([pack_fragments(hi), pack_fragments(lo)], dim=2).contiguous()
            comp, kk = False, w.shape[1]
            c = None
            nrg_r = w.shape[0] // 16
            u_all = w.shape[1] // 64
            t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
            nwg_r = WIDE_CONFIGS[("router", 128, 1)][0]
            t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
            del t
            for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                if lname == "router":
                    state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
        else:
            w = w.contiguous()
            state["raw"][name] = w
            if name in CG_CONFIGS:
                wc = w[:UNPOOLER_SLICE_ROWS] if name == "unpooler" else w
                cg = cg_compress(wc.contiguous(), CG_CONFIGS[name][0])
                if cg is not None:
                    state.setdefault("cg", {})[name] = cg
            if name in TORCHT_LAYERS and sm90_:
                state.setdefault("rawT", {})[name] = w.t().contiguous()
            c = pack_compressed(w) if name in COMPRESSED_LAYERS else None
            if c is not None:
                src, comp = c["packed"].transpose(0, 1).contiguous(), True
                state["base4"][name] = c["base4"]
                del c["packed"]
            else:
                src, comp = pack_fragments(w), False
            kk = w.shape[1]
        n = w.shape[0]
        state["comp"][name] = comp
        for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
            if lname != name or not old_paths:
                continue
            n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mtk <= 1) else n
            _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        if comp and old_paths:
            for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
                if lname != name:
                    continue
                n_cfg = UNPOOLER_SLICE_ROWS if (name == "unpooler" and mm <= 8) else n
                _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
        for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
            if lname != name or not comp or not (old_paths or WIDE_BF16):
                continue
            rgc = 4 * nwg
            key = (name, 0, rgc, 1, 4, n)
            if key not in state["streams"]:
                state["streams"][key] = build_stream(src, comp, n, kk, splits, rgc, 1, 4)
            if (name, splits, rgc, n) not in state["tabs"]:
                state["tabs"][(name, splits, rgc, n)] = build_patch_table(c, n, kk, splits, rgc)
            state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        del src
        state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
    state["sm90"] = sm90_
    state["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    state["old_paths"] = old_paths
    sk2_prepare(weights, state)
    if cut_thread is not None:
        cut_thread.join(timeout=CUTLASS_BUILD_TIMEOUT)
        if cut_thread.is_alive():
            print(f"[okc] CUTLASS route off: build still running after {CUTLASS_BUILD_TIMEOUT} s", file=sys.stderr)
    if _cut_ext is not None and (cut_thread is None or not cut_thread.is_alive()):
        state["cut_ws"] = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
        state["cut_layers"] = set(CUTLASS_LAYERS) & set(state["raw"])
    elif _cut_err is not None:
        print(f"[okc] CUTLASS route off: {_cut_err}", file=sys.stderr)
    _selftest(weights, state)
    _autotune(weights, state)
    torch.cuda.empty_cache()
    return state


ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
WIDE_SM80_TEST = False
ROUTE_ROUTER = [(32, "skinny"), (256, "wide")]


def _route(layer, m, sm90):
    for mmax, r in (ROUTE_ROUTER if layer == "router" else ROUTE_BF16):
        if m <= mmax:
            return r
    return "torch"


USE_RK = True


def _route_key(layer, m, route):
    if route == "sk2":
        return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
    if route == "skinny":
        return (layer, route, _mt_key(m))
    if route == "wide":
        return (layer, route) + _wide_key(m)
    if route == "rk":
        return (layer, route, (m + 63) // 64)
    return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)


SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)


def _selftest(weights, state):
    """Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that
    does not match.  Guards against a kernel that misbehaves on a GPU this file was not tested on."""
    state["disabled"] = set()
    g = torch.Generator(device=weights["o"].device)
    g.manual_seed(SELFTEST_SEED)
    for layer, w in weights.items():
        n, k = w.shape
        for m in SELFTEST_M:
            nn = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else n
            x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
            ref = x.double() @ w[:nn].double().T
            if layer != "router":
                ref = ref.to(torch.bfloat16).double()
            tol = 2e-5 if layer == "router" else 5e-3
            for ch in _candidates(layer, m, state):
                if ch[0] == "torch":
                    continue
                key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
                       else _route_key(layer, m, ch[0]))
                try:
                    out = _run(ch, x, layer, m, nn, k, state).double()
                    torch.cuda.synchronize()
                    err = ((out - ref).norm() / ref.norm()).item()
                except RuntimeError as e:
                    err = float("inf")
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: {e}", file=sys.stderr)
                if not err < tol:
                    state["disabled"].add(key)
                    print(f"[okc] selftest {layer} m={m} {ch[0]}: rel err {err:.3e} -> disabled", file=sys.stderr)


def _run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
    splits, rg, wsn, ks = cfg
    mtk = _mt_key(m)
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
    cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
    fn = _get_ext().skinny_tma_a
    if state["comp"][layer]:
        tab, pmax = state["tabs"][(layer, splits, rg, n)]
        fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 1, WEIGHT_ROWS[layer] // 16, ks, dg)
    else:
        fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
           max(mtk, 1), rg, wsn, 0, WEIGHT_ROWS[layer] // 16, ks, dg)
    return out


def _run_wide(x, layer, m, n, k, state):
    tok, nz = _wide_key(m)
    nwg, splits, _ = WIDE_CONFIGS[(layer, tok, nz)]
    rgc = 4 * nwg
    if layer == "router":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        tab, pmax, b4 = state["dummy"], 0, 0
    else:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        (tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
    wst = state["router_cat"] if layer == "router" else state["streams"][(layer, 0, rgc, 1, 4, n)]
    _get_ext().wide(wst, x, out, state["mid_ws_shared"],
                    state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
    return out


def _run_gemm(x, layer, m, n, k, state):
    bn = 64 if m <= 64 else 128 if m <= 128 else 256
    nwg, splits, _ = GEMM_CONFIGS[(layer, bn)]
    out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    w = state["router_cat"] if layer == "router" else state["raw"][layer]
    _get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
                      splits, nwg, bn, 0)
    return out


def _run_torch(x, layer, m, n, k, state):
    if layer == "router":
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    return F.linear(x, state["raw"][layer][:n])


def _run(choice, x, layer, m, n, k, state):
    kind = choice[0]
    if kind == "skinny":
        return _run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
    if kind == "wide":
        return _run_wide(x, layer, m, n, k, state)
    if kind == "sk2":
        return _run_sk2(x, layer, m, n, k, state)
    if kind == "gemm":
        return _run_gemm(x, layer, m, n, k, state)
    if kind == "gq":
        return _run_gq(x, layer, m, n, k, state)
    if kind == "gqx":
        return _run_gqx(x, layer, m, n, k, state)
    if kind == "cgemv":
        cg = state["cg"][layer]
        rows, nth = CG_CONFIGS[layer]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], rows, nth)
        return out
    if kind == "sgemv":
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _get_ext().sgemv(state["raw"][layer], x, out, n)
        return out
    if kind == "rgemv":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rgemv(state["router_f32"], x, out, m)
        return out
    if kind == "cutlass":
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cut_ext.cut_gemm(state["raw"][layer], x, out, state["cut_ws"])
        return out
    if kind == "rk":
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _get_ext().rk(state["router_cat"], x, out, _rk_splits(m, state["nsm"]), state["rk_zc"])
        return out
    if kind == "torchT":
        return torch.mm(x, state["rawT"][layer])
    return _run_torch(x, layer, m, n, k, state)


RK_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}


def _rk_splits(m, nsm=132):
    """K splits for m tokens: the measured table, capped so the grid (4 x ntt x S, one CTA per SM, all resident: the
    in-kernel clear waits for every CTA) fits the GPU's SMs."""
    ntt = (m + 63) // 64
    return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))


def _static_choice(layer, m, state):
    route = _route(layer, m, state["sm90"])
    if not state.get("old_paths", True):
        if route == "skinny":
            route = "sk2" if (_sk2_name(layer, m) in state.get("sk2", {})
                              and _route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
        elif route == "wide" and layer != "router" and not WIDE_BF16:
            route = "torch"
    if route != "torch" and _route_key(layer, m, route) in state.get("disabled", ()):
        route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
                           and _route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
    if route == "skinny":
        mtk = _mt_key(m)
        return ("skinny", TMA_CONFIGS[(layer, mtk)], (layer, mtk))
    return (route,)


def _candidates(layer, m, state):
    """Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
    c = [_static_choice(layer, m, state)]
    if c[0][0] == "skinny" and (layer, m) in TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
        c.append(("skinny", TMA_ALT[(layer, m)], ("alt", layer, m)))
    if (c[0][0] == "wide" and layer == "router" and state["sm90"]
            and _route_key(layer, m, "gemm") not in state["disabled"]):
        c.append(("gemm",))
    if (m <= 32 and c[0][0] != "sk2" and _sk2_name(layer, m) in state.get("sk2", {})
            and _route_key(layer, m, "sk2") not in state["disabled"]):
        c.insert(0, ("sk2",))
    if (USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gq_bn(m)) in GQ_CONFIGS
            and _route_key(layer, m, "gq") not in state["disabled"]):
        c.insert(0, ("gq",))
    if (USE_GQX and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, _gqx_bn(m)) in GQX_CONFIGS
            and _route_key(layer, m, "gqx") not in state["disabled"]):
        c.insert(0, ("gqx",))
    if layer == "router" and m == 1 and "router_f32" in state:
        c.insert(0, ("rgemv",))
    if (USE_RK and layer == "router" and 32 < m <= 256 and state["sm90"] and "rk_zc" in state and state.get("nsm", 0) >= 16
            and _route_key(layer, m, "rk") not in state["disabled"]):
        c.insert(0, ("rk",))
    if layer == "unpooler" and m == 1:
        c.insert(0, ("sgemv",))
    if m == 1 and layer in state.get("cg", {}) and _route_key(layer, m, "cgemv") not in state["disabled"]:
        c.insert(0, ("cgemv",))
    if layer in TORCHT_LAYERS and 32 < m <= 256 and layer in state.get("rawT", {}):
        c.append(("torchT",))
    if (128 < m <= 256 and layer in state.get("cut_layers", ()) and _cut_ext is not None
            and _route_key(layer, m, "cutlass") not in state["disabled"]):
        c.append(("cutlass",))
    if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
        c.append(("torch",))
    return c


AUTOTUNE = True
TUNE_M = (1, 16, 32, 8, 128, 256)


def _autotune(weights, state):
    """Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,
    per-replay events, candidates interleaved), on synthetic activations (reads only the weights), and keep the
    fastest per (layer, m)."""
    state["choice"] = {}
    if not AUTOTUNE:
        return
    dev = weights["o"].device
    flush = torch.ones(L2_FLUSH_ROWS, 1024, dtype=torch.float32, device=dev)
    sink = torch.empty(flush.shape[1], dtype=torch.float32, device=dev)
    g = torch.Generator(device=dev)
    g.manual_seed(AUTOTUNE_SEED)
    reps = AUTOTUNE_REPS
    for m in TUNE_M:
        for layer, w in weights.items():
            n = UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else w.shape[0]
            k = w.shape[1]
            cands = _candidates(layer, m, state)
            if len(cands) < 2:
                continue
            x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
            graphs = []
            for ch in cands:
                _run(ch, x, layer, m, n, k, state)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    _run(ch, x, layer, m, n, k, state)
                graphs.append(gr)
            evs = []
            for r in range(reps):
                order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                for i in order:
                    torch.sum(flush, dim=0, out=sink)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    graphs[i].replay()
                    e1.record()
                    evs.append((i, e0, e1))
            torch.cuda.synchronize()
            per = [[] for _ in cands]
            for i, e0, e1 in evs:
                per[i].append(e0.elapsed_time(e1))
            med = [sorted(v)[len(v) // 2] for v in per]
            best = min(range(len(cands)), key=lambda i: med[i])
            state["choice"][(layer, m)] = cands[best]
            alt = [i for i in range(len(cands)) if cands[i][0] != "cutlass"]
            if alt:
                state.setdefault("choice_alt", {})[(layer, m)] = cands[min(alt, key=lambda i: med[i])]
            state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
            del graphs
    del flush
    torch.cuda.synchronize()
    for layer, m, tl in state.get("tune_log", []):
        ch = state["choice"][(layer, m)]
        desc = " ".join(f"{name}{'/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else ''}={t}"
                        for (name, t), c in zip(tl, _candidates(layer, m, state)))
        pick = ch[0] + ("/" + "x".join(map(str, ch[1])) if ch[0] == "skinny" else "")
        print(f"[okc] tune {layer} m={m}: {desc} -> {pick}", file=sys.stderr)
    print(f"[okc] disabled: {sorted(state['disabled'])}", file=sys.stderr)


def _nearby_choice(layer, m, state):
    """An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |
    129-256): every implementation handles any m of its bucket."""
    tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
    if not tm:
        return None
    if tm == 256 and m != 256 and layer != "router":
        return ("torch",)
    ch = state.get("choice", {}).get((layer, tm))
    if ch is None:
        return None
    if ch[0] == "cutlass" and m != tm:
        ch = state.get("choice_alt", {}).get((layer, tm))
        if ch is None:
            return None
    if ch[0] == "gq" and (layer, _gq_bn(m)) not in GQ_CONFIGS:
        return None
    return ch


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
    choice = state.get("choice", {}).get((layer, m)) or _nearby_choice(layer, m, state) or _static_choice(layer, m, state)
    out = _run(choice, x, layer, m, n, k, state)
    return out


import ctypes as C

class _KPointer(C.c_void_p):
    def __deepcopy__(self, memo):
        return self


_KP, _KI, _KSZ = _KPointer, C.c_int, C.c_size_t


import threading as _KThreading

_KTLS = _KThreading.local()
_KCUDA = None


def _k_ctx_bind(x):
    if getattr(_KTLS, "device", None) == x.device.index:
        return
    global _KCUDA
    if _KCUDA is None:
        cu = C.CDLL("libcuda.so.1")
        for name, args in (("cuCtxGetCurrent", [C.POINTER(C.c_void_p)]),
                           ("cuDeviceGet", [C.POINTER(C.c_int), C.c_int]),
                           ("cuDevicePrimaryCtxRetain", [C.POINTER(C.c_void_p), C.c_int]),
                           ("cuCtxSetCurrent", [C.c_void_p])):
            fn = getattr(cu, name)
            fn.argtypes, fn.restype = args, C.c_int
        _KCUDA = cu
    ctx = C.c_void_p()
    _KCUDA.cuCtxGetCurrent(C.byref(ctx))
    if not ctx.value:
        dev, primary = C.c_int(), C.c_void_p()
        index = x.device.index or 0
        if _KCUDA.cuDeviceGet(C.byref(dev), index) == 0 and _KCUDA.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
            _KCUDA.cuCtxSetCurrent(primary)
    _KTLS.device = x.device.index


class _KAlgo(C.Structure):
    _fields_ = [("data", C.c_uint64 * 8)]


class _KHeuristic(C.Structure):
    _fields_ = [("algo", _KAlgo), ("workspaceSize", C.c_size_t), ("state", C.c_int),
                ("wavesCount", C.c_float), ("reserved", C.c_int * 4)]


class _KLargeLt:
    def __init__(self):
        self.lib = C.CDLL("libcublasLt.so.13")
        signatures = {
            "cublasLtCreate": [C.POINTER(_KP)],
            "cublasLtMatmulDescCreate": [C.POINTER(_KP), _KI, _KI],
            "cublasLtMatmulDescSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatrixLayoutCreate": [C.POINTER(_KP), _KI, C.c_uint64, C.c_uint64, C.c_int64],
            "cublasLtMatrixLayoutSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatmul": [_KP] * 12 + [C.POINTER(_KAlgo), _KP, _KSZ, _KP],
            "cublasLtMatmulAlgoInit": [_KP, _KI, _KI, _KI, _KI, _KI, _KI, _KI, C.POINTER(_KAlgo)],
            "cublasLtMatmulAlgoConfigSetAttribute": [C.POINTER(_KAlgo), _KI, _KP, _KSZ],
            "cublasLtMatmulAlgoCheck": [_KP, _KP, _KP, _KP, _KP, _KP, C.POINTER(_KAlgo), C.POINTER(_KHeuristic)],
        }
        for name, argtypes in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = argtypes, _KI
        self.handle = _KP()
        self.call("cublasLtCreate", C.byref(self.handle))
        self.desc = {}
        for mode, transpose in (("tn", 1), ("nn", 0)):
            desc = _KP()
            self.call("cublasLtMatmulDescCreate", C.byref(desc), 68, 0)
            op = _KI(transpose)
            self.call("cublasLtMatmulDescSetAttribute", desc, 3, C.byref(op), C.sizeof(op))
            self.desc["nn" if mode == "rownn" else mode] = desc
        self.workspace = torch.empty(0, device="cuda", dtype=torch.uint8)
        self.required_workspace = 0
        self.alpha, self.beta = C.c_float(1), C.c_float(0)

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.lib = self.lib
        clone.handle = self.handle
        clone.desc = dict(self.desc)
        clone.workspace = self.workspace.clone()
        clone.required_workspace = self.required_workspace
        clone.alpha, clone.beta = self.alpha, self.beta
        return clone

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} status {status}")

    def layouts(self, mode, m, n, k, batch):
        specs = ((k, n // batch, k, k * n // batch), (k, m, k, 0), (n // batch, m, n, n // batch))
        if mode == "nn":
            specs = ((n // batch, k, n, n // batch),) + specs[1:]
        elif mode == "rownn":
            specs = ((m, k, k, 0), (k, n, n, 0), (m, n, n, 0))
        layouts = []
        for rows, cols, ld, stride in specs:
            desc = _KP()
            self.call("cublasLtMatrixLayoutCreate", C.byref(desc), 14, rows, cols, ld)
            if mode == "rownn":
                order = _KI(1)
                self.call("cublasLtMatrixLayoutSetAttribute", desc, 1, C.byref(order), C.sizeof(order))
            count, offset = _KI(batch), C.c_int64(stride)
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 5, C.byref(count), C.sizeof(count))
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 6, C.byref(offset), C.sizeof(offset))
            layouts.append(desc)
        return layouts

    def plan(self, mode, m, n, k, cfg):
        batch = cfg["batch"]
        layouts = self.layouts(mode, m, n, k, batch)
        if "values" in cfg:
            algo = _KAlgo((C.c_uint64 * 8)(*cfg["values"]))
        else:
            algo = _KAlgo()
            self.call("cublasLtMatmulAlgoInit", self.handle, 68, 0, 14, 14, 14, 14, 66, C.byref(algo))
            attrs = (("tile", 1, C.c_uint32), ("splitk", 2, C.c_int32), ("red", 3, C.c_uint32),
                     ("swz", 4, C.c_uint32), ("custom", 5, C.c_uint32), ("stages", 6, C.c_uint32),
                     ("cluster", 8, C.c_uint16))
            for name, attr, ctype in attrs:
                value = ctype(cfg[name])
                status = self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(value), C.sizeof(value))
                if status:
                    raise RuntimeError(f"large-proj config {name} status {status}")
        result = _KHeuristic()
        status = self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc["nn" if mode == "rownn" else mode], *layouts, layouts[2],
                                                  C.byref(algo), C.byref(result))
        if status:
            raise RuntimeError(f"large-proj AlgoCheck status {status}")
        self.required_workspace = max(self.required_workspace, int(result.workspaceSize))
        return mode, layouts, algo

    def run(self, x, weight, n, plan):
        _k_ctx_bind(x)
        mode, layouts, algo = plan
        out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
        a, b, c = layouts
        ap = _KP(x.data_ptr() if mode == "rownn" else weight.data_ptr())
        bp = _KP(weight.data_ptr() if mode == "rownn" else x.data_ptr())
        self.call("cublasLtMatmul", self.handle, self.desc["nn" if mode == "rownn" else mode], C.byref(self.alpha), ap, a,
                  bp, b, C.byref(self.beta), _KP(out.data_ptr()), c, _KP(out.data_ptr()), c,
                  C.byref(algo), _KP(self.workspace.data_ptr()), self.workspace.numel(),
                  _KP(torch.cuda.current_stream().cuda_stream))
        return out


def _kserial(batch, values):
    return {"batch": batch, "values": values}


def _kplan(tile, custom, cluster):
    return {"batch": 1, "tile": tile, "stages": 35, "splitk": 1, "red": 0, "swz": 0,
            "custom": custom, "cluster": cluster}


_KLARGE_CONFIGS = {
    ("qkv_gate", 256): ("tn", _kplan(124, 0, 2)),
    ("pooler", 256): ("rownn", _kplan(18, 0, 2)),
    ("pooler", 128): ("nn", _kplan(15, 4, 2)),
    ("o", 256): ("tn", _kplan(20, 6, 2)),
    ("unpooler", 256): ("rownn", _kplan(20, 4, 2)),
}
_KLARGE_TRANSPOSED = {("unpooler", 256), ("pooler", 256), ("pooler", 128)}
_klarge_base_prepare = prepare
_klarge_base_kernel = kernel_fn


def prepare(weights):
    state = _klarge_base_prepare(weights)
    state["klarge_rawT"] = {
        "unpooler": state["rawT"]["unpooler"],
        "pooler": state["raw"]["pooler"].T.contiguous(),
    }
    state["klarge_lt"] = _KLargeLt()
    state["klarge_plans"] = {}
    for key, (mode, cfg) in _KLARGE_CONFIGS.items():
        layer, m = key
        n, k = state["raw"][layer].shape
        state["klarge_plans"][key] = state["klarge_lt"].plan(mode, m, n, k, cfg)
    state["klarge_lt"].workspace = torch.empty(state["klarge_lt"].required_workspace, device="cuda", dtype=torch.uint8)
    return state


def kernel_fn(data, state):
    x = data["x"]
    key = (data["config"]["layer"], x.shape[0])
    plan = state["klarge_plans"].get(key)
    if plan is not None:
        weight = state["klarge_rawT"][key[0]] if key in _KLARGE_TRANSPOSED else state["raw"][key[0]]
        return state["klarge_lt"].run(x, weight, data["config"]["n"], plan)
    return _klarge_base_kernel(data, state)




ESC_WARPS = 4
_ESC_EXT = None
_ORIGINAL_RUN_SK2 = _run_sk2
_ORIGINAL_PREPARE = prepare

def _escape_source():
    source = _sk2_src(True)
    source = source.replace('(NSTAGE >= 4 ? 4 : NSTAGE)', str(ESC_WARPS))
    source = source.replace('NW + (COMP ? NESC : 0)', 'NW')
    source = source.replace('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', '')
    start = source.index('      int pe = 1;')
    end = source.index('\n    }\n    mbar_arrive(cbar);', start)
    source = source[:start] + r"""
      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (lane < M && kk >= gs0 * KST && kk < (gs0 + nst) * KST) {
          const float v = __bfloat162float(x[(size_t)lane * K + kk]);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * v;
        }
      }
""" + source[end:]
    shared = CUDA_SRC.replace('@@MBAR@@', MBAR_HELPERS).replace('@@BODY@@', '')
    return shared + MAP_SRC + source

def _escape_ext():
    global _ESC_EXT
    if _ESC_EXT is None:
        import hashlib
        src = _escape_source()
        _ESC_EXT = load_inline(
            name='proj_escape_' + hashlib.md5(src.encode()).hexdigest()[:12],
            cpp_sources='#include <torch/extension.h>\n' + next(line for line in CPP_SRC.splitlines() if line.startswith('void sk2(')) + '\n' + next(line for line in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in line),
            cuda_sources=src, functions=['sk2'],
            extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90', '-Xptxas=-v'],
            no_implicit_headers=True, verbose=False)
    return _ESC_EXT

def prepare(weights):
    _escape_ext()
    state = _ORIGINAL_PREPARE(weights)
    for ci, stream, tab, pmax, b4, n_rows in state['sk2'].values():
        assert stream.data_ptr() % 128 == 0
        assert tab.data_ptr() % 16 == 0
        assert pmax == 0 or pmax * 8 % 16 == 0
    return state

def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
    if layer not in ('qkv_gate', 'unpooler') or not 2 <= m <= 8:
        return _ORIGINAL_RUN_SK2(x, layer, m, n, k, state, dg, dbg)
    assert x.is_contiguous() and x.data_ptr() % 128 == 0 and k * 2 % 128 == 0
    name = _sk2_name(layer, m)
    ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
    out = torch.empty((m,n), dtype=torch.bfloat16, device=x.device)
    _escape_ext().sk2(stream,x,out,tab,pmax,b4,m,n,k,ci,_sk2_tokr(m),dg,state['dummy'] if dbg is None else dbg)
    return out


_PINNED_LARGE = {
    ('qkv_gate',128): 'gqx', ('pooler',128): 'gq',
    ('o',128): 'torchT', ('unpooler',128): 'torchT', ('router',128): 'rk',
    ('qkv_gate',256): 'torch', ('pooler',256): 'cutlass',
    ('o',256): 'torchT', ('unpooler',256): 'torchT', ('router',256): 'rk',
}
def _autotune(weights,state):
    state['choice']={};state['choice_alt']={}
    for m in TUNE_M:
        for layer in weights:
            want=('rgemv' if layer=='router' else 'cgemv') if m==1 else ('rsmall' if layer=='router' and m<=16 else 'sk2') if m<=32 else _PINNED_LARGE[(layer,m)]
            cands=_candidates(layer,m,state)
            choice=next((c for c in cands if c[0]==want),cands[0])
            state['choice'][(layer,m)]=choice
            state['choice_alt'][(layer,m)]=next((c for c in cands if c[0]=='torch'),('torch',))
    print('[proj] pinned choices:',state['choice'],file=sys.stderr)

# Small-router kernel adapted from NathenFernandes/muse-bf16-proj (MIT), S=16, WK=8.
SMALL_ROUTER_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }

template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {
  if(m<=8)return rr_small_t<1,16,8>(w,x,out,m,stream);
  if(m<=16)return rr_small_t<2,16,8>(w,x,out,m,stream);
  return -99;
}
"""
SMALL_ROUTER_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rr_small(int64_t,int64_t,int64_t,int,int64_t);"
_small_router_ext = None


def _get_small_router_ext():
    global _small_router_ext
    if _small_router_ext is None:
        _small_router_ext = load_inline(
            "research_kimi_small_router_s16w8_v1", SMALL_ROUTER_CPP, cuda_sources=SMALL_ROUTER_SRC,
            functions=["rr_small"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    return _small_router_ext


def pack_small_router(w, s=16, wk=8):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()




_RS_RUN = _run
_RS_CANDIDATES = _candidates
_RS_KERNEL = kernel_fn

def _run(choice,x,layer,m,n,k,state):
    if choice[0] != 'rsmall':
        return _RS_RUN(choice,x,layer,m,n,k,state)
    assert x.is_contiguous() and x.data_ptr()%16 == 0 and k==8192
    out=torch.empty((m,256),dtype=torch.float32,device=x.device)
    rc=_get_small_router_ext().rr_small(state['router_small'].data_ptr(),x.data_ptr(),out.data_ptr(),m,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(f'small router launch failed: {rc}')
    return out

def _candidates(layer,m,state):
    choices=_RS_CANDIDATES(layer,m,state)
    if layer=='router' and 1<m<=16 and 'router_small' in state and _route_key(layer,m,'rsmall') not in state.get('disabled',()):
        choices.insert(0,('rsmall',))
    return choices

def kernel_fn(data,state):
    c=data['config'];layer,m=c['layer'],c['m']
    if layer=='router' and 1<m<=16 and 'router_small' in state and _route_key(layer,m,'rsmall') not in state.get('disabled',()):
        return _run(('rsmall',),data['x'],layer,m,c['n'],c['k'],state)
    return _RS_KERNEL(data,state)







_QBIG_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync() {asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time() {uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  constexpr int KT=(PIPE&32)?2:1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int RB=ST*SB+ST*16, RECV=RED==3?0:RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G, rows=(group+1)*2304/G-row;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t begin=0, stream_end=0;
  if constexpr(PROFILE) begin=q_time();
  if constexpr(LR<NR) {
    for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x) {
      int stage=i/((NR-LR)*32), j=i%((NR-LR)*32);
      ((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
  }
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
    if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
  };
  if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
    else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
    if constexpr(S>1) q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    if constexpr(S>1 && RED<4) {q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if constexpr(S>1 && RED>=4) {
    if(tid==((PIPE&2)?128:0)) {
      q_expect(rb,(S-1)*own*16);
      asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    }
    __syncthreads();
  }
  if constexpr(S>1 && RED!=3) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
      if constexpr(S>1) {
        if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
        if constexpr(RED==1 || RED==3) q_sync();
      }
      return;
    }
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    if constexpr(!(PIPE&64)) asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      if constexpr(PIPE&8) {
        uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
        @@SWAP@@
      } else {
#pragma unroll
        for(int h=0;h<TM/64;h++) {
          uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
          @@CALL@@
        }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) if constexpr(!(PIPE&128)) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
    if(done>=0 && done+ST<nkb) {
      if constexpr(PIPE&2) {if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
      else if(tid==0)load(done+ST);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  if constexpr(PROFILE) stream_end=q_time();
  auto emit=[&](int v,float4 z) {
    int t=v%128, j=(v/128)%(NR/8), h=(v/128)/(NR/8);
    int rr=h*64+(t/32)*16+(t%32)/4, cc=j*8+(t%4)*2;
    float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      int tr,wc;
      if constexpr(PIPE&8) {tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
      else {tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
      if(tr<m && wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
  } else if constexpr(RED>=4) {
    static_assert(NR==64 && (PIPE&8));
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int j=0;j<TM/8;j++) {
      int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
      if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
    }
    q_wait(rb,0);
#pragma unroll
    for(int j=0;j<TM/8;j++) if(j%S==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
          *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      if constexpr(RED==4) emit(j*128+tid,sum);
      else {
        a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
      }
    }
    if constexpr(RED==5) {
      asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
      for(int j=0;j<TM/8;j++) if(j%S==rank) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
          "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
      }
      asm volatile("bar.sync 1,128;":::"memory");
      for(int q=tid;q<(own/128)*64;q+=128) {
        int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
        if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
      }
    }
  } else {
    if constexpr(RED==3) asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/8;j++) {
        int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
        float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
        uint32_t p=base+RECV+(rank*OWN+local)*16;
        if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
        else q_push(q_map(p,dst),z,q_map(rb,dst));
      }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
    q_wait(rb,0);
    for(int t=tid;t<own;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) {
        float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
        sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
      }
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED==1 || RED==3) q_sync();
  }
  if constexpr(PROFILE) if(lane==0) {
    unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
    int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
    stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){@@CASES@@ default:return -99;}
}
'''
_QBIG_CONFIG = (64, 36, 128, 3, 8, 539, 5)
_QBIG_EXT = None
_qbig_parent_prepare = prepare
_qbig_parent_kernel = kernel_fn


def _qbig_mma(n):
    regs = ','.join(f'%{i}' for i in range(n // 2))
    outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
    return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'


def _qbig_ext():
    global _QBIG_EXT
    if _QBIG_EXT is None:
        import hashlib
        configs = [_QBIG_CONFIG]
        ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
        source = _QBIG_CUDA.replace('@@MMA@@', '\n'.join(_qbig_mma(n) for n in ns))
        source = source.replace('@@CALL@@', ' '.join(f'if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);' for n in ns))
        source = source.replace('@@SWAP@@', ' '.join(f'if constexpr(TM=={n})q_mma_{n}(a,dw,dx);' for n in ns))
        source = source.replace('@@CASES@@', '\n'.join(
            f"case {i}: return qb_launch_t<{','.join(map(str, c))},false>(w,x,out,m,stream,query,stats);" for i, c in enumerate(configs)))
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        namespace = 'qb_' + digest
        begin = source.index('#define QD')
        args = 'int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats'
        source = source[:begin] + f'namespace {namespace} {{\n' + source[begin:] + f'\n}}\nint qb_launch({args}) {{return {namespace}::qb_launch(id,w,x,out,m,stream,query,stats);}}'
        cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);'
        _QBIG_EXT = load_inline('qbig_' + hashlib.sha256(source.encode()).hexdigest()[:16], cpp,
            cuda_sources=source, functions=['qb_launch'], no_implicit_headers=True,
            with_pytorch_error_handling=False, verbose=False,
            extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'])
    return _QBIG_EXT


def prepare(weights):
    state = _qbig_parent_prepare(weights)
    state["qbig"] = {"ext": _qbig_ext(), "weight": state["raw"]["qkv_gate"]}
    return state


def kernel_fn(data, state):
    x = data["x"]
    if data["config"]["layer"] == "qkv_gate" and x.shape[0] == 128 and x.is_contiguous():
        out = torch.empty((128, 2304), dtype=torch.bfloat16, device=x.device)
        rc = state["qbig"]["ext"].qb_launch(0, state["qbig"]["weight"].data_ptr(), x.data_ptr(), out.data_ptr(),
                                           128, torch.cuda.current_stream().cuda_stream, 0, 0)
        if rc:
            raise RuntimeError(f"qbig launch failed: {rc}")
        return out
    return _qbig_parent_kernel(data, state)




# Portions Copyright vjeux, Apache License 2.0; independent accumulator experiments by OKC proj inventor.
import torch
from torch.utils.cpp_extension import load_inline
_IV_CG_SRC='#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K, int NACC>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    __nv_bfloat16* __restrict__ out, uint32_t base4) {\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH");\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  __shared__ float red[ROWS][NWARP + 1];\n  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row\n    const int2* tb = etab + (size_t)blockIdx.x * pmax;\n    int2 mine = make_int2(0, 0);\n    if (lane < pmax) mine = __ldg(&tb[lane]);\n    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);\n    float ec[ROWS];\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;\n    for (int i0 = 0; i0 <= cnt; i0 += 32) {\n      const int i = i0 + lane;\n      int2 en = mine;\n      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);\n      if (i >= 1 && i <= cnt) {\n        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);\n        const int rl = en.x >> 16;\n#pragma unroll\n        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      float v = ec[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][NWARP] = v;\n    }\n    __syncthreads();\n    return;\n  }\n  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;\n      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));\n      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));\n    }\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;\n    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));\n    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));\n  }\n  float acc[ROWS][NACC];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) for(int a=0;a<NACC;++a) acc[r][a] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    float xf[16];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};\n      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};\n      float v[NACC]; for(int a=0;a<NACC;++a) v[a]=acc[r][a];\n#pragma unroll\n      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]\n        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3\n        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7\n        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];\n        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);\n        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);\n        const float* xg = xf + 8 * g;\n        v[0%NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0%NACC]); v[1%NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1%NACC]);\n        v[2%NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2%NACC]); v[3%NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3%NACC]);\n        v[4%NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4%NACC]); v[5%NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5%NACC]);\n        v[6%NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6%NACC]); v[7%NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7%NACC]);\n      }\n      for(int a=0;a<NACC;++a) acc[r][a]=v[a];\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v=0.f; for(int a=0;a<NACC;++a) v+=acc[r][a];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid invoke(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,at::Tensor out,int64_t pmax,int64_t b4,int64_t cfg){\n auto st=at::cuda::getCurrentCUDAStream();int N=out.size(1);\n auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();auto xp=(const __nv_bfloat16*)x.data_ptr();auto tp=(const int2*)tab.data_ptr<int>();auto op=(__nv_bfloat16*)out.data_ptr();\n @DISPATCH@\n C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'

_IV_CG_CONFIGS=[(8192,2,512,1),(8192,2,512,2),(4096,2,256,1),(4096,2,128,4)]
_iv_cg_ext=None

def _iv_cg_build():
 global _iv_cg_ext
 if _iv_cg_ext is None:
  lines=[]
  for i,(k,r,t,a) in enumerate(_IV_CG_CONFIGS):
   lines.append(f'if(cfg=={i}) cgemv_kernel<{r},{t},{k},{a}><<<N/{r},{t}+32,0,st>>>(lp,cp,xp,tp,pmax,op,b4);')
  _iv_cg_ext=load_inline(name='inv_proj_cg_candidate_v005',cpp_sources='#include <torch/extension.h>\nvoid invoke(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);',cuda_sources=_IV_CG_SRC.replace('@DISPATCH@','\n'.join(lines)),functions=['invoke'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],no_implicit_headers=True)
 return _iv_cg_ext

def _iv_cg_run(c,x,n,i):
 y=torch.empty((1,n),device=x.device,dtype=torch.bfloat16)
 _iv_cg_build().invoke(c['L'],c['C'],x,c['tab'],y,c['pmax'],c['base4'],i)
 return y

# Portions Copyright vjeux, Apache License 2.0; normalized router codec scale tuning.
import torch
from torch.utils.cpp_extension import load_inline
_IV_R24_SRC='#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K, int NACC, int SHIFT>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    float* __restrict__ out, uint32_t base4) {\n  constexpr float INV_SCALE = 1.f / float(1<<SHIFT);\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH");\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  __shared__ float red[ROWS][NWARP + 1];\n  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row\n    const int2* tb = etab + (size_t)blockIdx.x * pmax;\n    int2 mine = make_int2(0, 0);\n    if (lane < pmax) mine = __ldg(&tb[lane]);\n    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);\n    float ec[ROWS];\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;\n    for (int i0 = 0; i0 <= cnt; i0 += 32) {\n      const int i = i0 + lane;\n      int2 en = mine;\n      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);\n      if (i >= 1 && i <= cnt) {\n        const float c = __bfloat162float(x[en.x & 8191]) * esc_delta((uint32_t)en.y, base4 & 0xFFu) * ((en.x & 16383) >= 8192 ? INV_SCALE : 1.f);\n        const int rl = en.x >> 16;\n#pragma unroll\n        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      float v = ec[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][NWARP] = v;\n    }\n    __syncthreads();\n    return;\n  }\n  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;\n      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));\n      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));\n    }\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat16* xp = x + ((j * 16 * NTH + 16 * tid) % 8192);\n    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));\n    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));\n  }\n  float acc[ROWS][NACC];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) for(int a=0;a<NACC;++a) acc[r][a] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    float xf[16];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const float xs=((j*16*NTH+16*tid)>=8192)?INV_SCALE:1.f;\n      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};\n      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};\n      float v[NACC]; for(int a=0;a<NACC;++a) v[a]=acc[r][a];\n#pragma unroll\n      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]\n        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3\n        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7\n        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];\n        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);\n        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);\n        const float* xg = xf + 8 * g;\n        v[0%NACC] = fmaf(__uint_as_float(p01 << 16), (xg[0]*xs), v[0%NACC]); v[1%NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), (xg[1]*xs), v[1%NACC]);\n        v[2%NACC] = fmaf(__uint_as_float(p23 << 16), (xg[2]*xs), v[2%NACC]); v[3%NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), (xg[3]*xs), v[3%NACC]);\n        v[4%NACC] = fmaf(__uint_as_float(p45 << 16), (xg[4]*xs), v[4%NACC]); v[5%NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), (xg[5]*xs), v[5%NACC]);\n        v[6%NACC] = fmaf(__uint_as_float(p67 << 16), (xg[6]*xs), v[6%NACC]); v[7%NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), (xg[7]*xs), v[7%NACC]);\n      }\n      for(int a=0;a<NACC;++a) acc[r][a]=v[a];\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v=0.f; for(int a=0;a<NACC;++a) v+=acc[r][a];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = v;\n  }\n}\n\nvoid invoke(at::Tensor L,at::Tensor C,at::Tensor x,at::Tensor tab,at::Tensor out,int64_t pmax,int64_t b4,int64_t cfg){\n auto st=at::cuda::getCurrentCUDAStream();int N=out.size(1);\n auto lp=L.data_ptr<uint8_t>();auto cp=C.data_ptr<uint8_t>();auto xp=(const __nv_bfloat16*)x.data_ptr();auto tp=(const int2*)tab.data_ptr<int>();auto op=(float*)out.data_ptr();\n @DISPATCH@\n C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'
_IV_R24_CONFIGS=[(16384,2,512,4,8),(16384,2,512,8,9),(16384,2,512,8,10),(16384,1,512,2,7)]
_iv_r24_ext=None

def _iv_r24_build():
 global _iv_r24_ext
 if _iv_r24_ext is None:
  lines=[]
  for i,(k,r,t,a,s) in enumerate(_IV_R24_CONFIGS):
   lines.append(f'if(cfg=={i}) cgemv_kernel<{r},{t},{k},{a},{s}><<<N/{r},{t}+32,0,st>>>(lp,cp,xp,tp,pmax,op,b4);')
  _iv_r24_ext=load_inline(name='inv_proj_router24_candidate_v004',cpp_sources='#include <torch/extension.h>\nvoid invoke(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t,int64_t);',cuda_sources=_IV_R24_SRC.replace('@DISPATCH@','\n'.join(lines)),functions=['invoke'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],no_implicit_headers=True)
 return _iv_r24_ext

def _iv_r24_run(c,x,n,i):
 y=torch.empty((1,n),device=x.device,dtype=torch.float32)
 _iv_r24_build().invoke(c['L'],c['C'],x,c['tab'],y,c['pmax'],c['base4'],i)
 return y



_iv_base_prepare=prepare
_iv_base_kernel=kernel_fn

def _iv_choose(funcs,x,w,dev,tol):
    truth=x.double()@w.double().T
    usable=[]
    for j,fn in enumerate(funcs):
        out=fn()
        err=((out.double()-truth).norm()/truth.norm()).item()
        if err<tol:usable.append(j)
    if not usable:return 0
    graphs={}
    for j in usable:
        gr=torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):funcs[j]()
        graphs[j]=gr
    flush=torch.ones((65536,1024),device=dev,dtype=torch.float32)
    sink=torch.empty(1024,device=dev,dtype=torch.float32)
    events=[]
    for rep in range(96):
        order=usable if rep%2==0 else list(reversed(usable))
        for j in order:
            torch.sum(flush,dim=0,out=sink)
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record();graphs[j].replay();b.record();events.append((j,a,b))
    torch.cuda.synchronize()
    times={j:[] for j in usable}
    for j,a,b in events:times[j].append(a.elapsed_time(b))
    medians={j:sorted(ts)[len(ts)//2] for j,ts in times.items()}
    return min(medians,key=medians.get)

def prepare(weights):
    state=_iv_base_prepare(weights)
    _iv_cg_build()
    router=weights['router'];dev=router.device
    hi=router.to(torch.bfloat16);lo=(router-hi.float()).to(torch.bfloat16)
    variants=[]
    for i,(_,rows,_,_,shift) in enumerate(_IV_R24_CONFIGS):
        scale=2**shift
        scaled=(lo.float()*scale).to(torch.bfloat16)
        if not bool((scaled.float()/scale==lo.float()).all()):continue
        c=cg_compress(torch.cat([hi,scaled],dim=1).contiguous(),rows)
        if c is not None:variants.append((i,c))
    gen=torch.Generator(device=dev).manual_seed(31919)
    if variants:
        _iv_r24_build()
        x=torch.randn((1,8192),generator=gen,device=dev,dtype=torch.bfloat16)
        data={'x':x,'config':{'m':1,'n':256,'k':8192,'layer':'router'}}
        funcs=[lambda:_iv_base_kernel(data,state)]
        funcs.extend(lambda i=i,c=c:_iv_r24_run(c,x,256,i) for i,c in variants)
        best=_iv_choose(funcs,x,router,dev,1e-4)
        if best:state['iv_router24']=variants[best-1]
    state['iv_cg_choice']={}
    for layer,indices in [('qkv_gate',(0,1)),('unpooler',(2,3))]:
        c=state.get('cg',{}).get(layer)
        if c is None:continue
        w=weights[layer][:1024] if layer=='unpooler' else weights[layer]
        n,k=w.shape
        x=torch.randn((1,k),generator=gen,device=dev,dtype=torch.bfloat16)
        data={'x':x,'config':{'m':1,'n':n,'k':k,'layer':layer}}
        funcs=[lambda:_iv_base_kernel(data,state)]
        funcs.extend(lambda i=i:_iv_cg_run(c,x,n,i) for i in indices)
        best=_iv_choose(funcs,x,w,dev,1e-2)
        if best:state['iv_cg_choice'][layer]=indices[best-1]
    return state

def kernel_fn(data,state):
    layer=data['config']['layer'];m=data['x'].shape[0]
    if m==1:
        if layer=='router' and 'iv_router24' in state:
            i,c=state['iv_router24']
            return _iv_r24_run(c,data['x'],data['config']['n'],i)
        if layer in state.get('iv_cg_choice',{}):
            return _iv_cg_run(state['cg'][layer],data['x'],data['config']['n'],state['iv_cg_choice'][layer])
    return _iv_base_kernel(data,state)


import hashlib as _oc_hashlib




_OC_OLAYER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''
_OC_RL_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        @@CALL@@
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {@@CASES@@ default:return -99;}
}
'''
_OC_OLAYER_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_OC_RL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'

def _oc_olayer_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        functions.append(f'''OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}''')
    cases = '\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);' for i,c in enumerate(configs))
    calls = '\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns)
    return _OC_OLAYER_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)


def _oc_build_olayer(configs):
    for cfg in configs:
        bn,bk,st,pipe,pack,hint,*groups = cfg
        tw = groups[0] if groups else 1
        if (bn<16 or bn>256 or bn%8 or bk not in (64,128,256) or st<1
                or st*((64+bn*tw)*bk*2+16)>227000 or pipe not in (0,1,2,3)
                or (pipe&1 and st<2) or pack not in (0,1,2) or hint not in (0,1)
                or tw not in (1,2) or bn*tw>256 or (tw>1 and not pipe&2)):
            raise ValueError(f'unsupported olayer configuration: {cfg}')
    source = _oc_olayer_source(configs)
    name = 'olayer_' + _oc_hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name,_OC_OLAYER_CPP,cuda_sources=source,functions=['ol_launch'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True,with_pytorch_error_handling=False)


def _oc_pack_olayer(weight) -> torch.Tensor:
    columns = torch.arange(64,device=weight.device)[None,:] ^ ((torch.arange(64,device=weight.device)[:,None]&7)*8)
    tiled = weight.reshape(128,64,16,64).permute(0,2,1,3)
    return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()




def _oc_rl_source(configs) -> str:
    ns = sorted({c[0] for c in configs})
    functions = []
    for n in ns:
        regs = ','.join((f'%{i}' for i in range(n // 2)))
        outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
        functions.append(f'OD void rl_mma{n}(float* a,uint64_t w,uint64_t x) {{\n          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n        }}')
    cases = '\n'.join((f"case {i}: return rl_launch_t<{','.join(map(str, tuple(c) + (1,) if len(c) == 6 else c))}>(x,w,out,m,stream,query);" for i, c in enumerate(configs)))
    calls = '\n'.join((f'if constexpr(BN=={n}) rl_mma{n}(a,aw,ax);' for n in ns))
    return _OC_RL_CUDA.replace('@@MMA@@', '\n'.join(functions)).replace('@@CASES@@', cases).replace('@@CALL@@', calls)

def _oc_build_rl(configs):
    for cfg in configs:
        bn, bk, st, pipe, pack, hint, *groups = cfg
        tw = groups[0] if groups else 1
        if bn < 16 or bn > 256 or bn % 8 or (bk not in (64, 128, 256)) or (st < 1) or (st * ((64 + bn * tw) * bk * 2 + 16) > 227000) or (pipe not in (2, 3, 6, 7, 14, 15)) or (pipe & 1 and st < 2) or (pack not in (0, 1, 2)) or (hint not in (0, 1)) or (tw not in (1, 2)) or (bn * tw > 256) or (tw > 1 and (not pipe & 2)):
            raise ValueError(f'unsupported rl configuration: {cfg}')
    tt_v10_tune_source = _oc_rl_source(configs)
    name = 'rl_' + _oc_hashlib.sha256(tt_v10_tune_source.encode()).hexdigest()[:12]
    return load_inline(name, _OC_RL_CPP, cuda_sources=tt_v10_tune_source, functions=['rl_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '--ptxas-options=-v'], no_implicit_headers=True, with_pytorch_error_handling=False)



def _oc_rl_pack(w: torch.Tensor, rows: int) -> torch.Tensor:
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()



_OC_OL_CONFIG = (128, 128, 4, 3, 1, 1)
_OC_RL_CONFIG = (256, 64, 5, 3, 1, 1, 1)
_oc_parent_prepare = prepare
_oc_parent_kernel = kernel_fn


def prepare(weights):
    state = _oc_parent_prepare(weights)
    state["oc_ol"] = {"ext": _oc_build_olayer([_OC_OL_CONFIG]), "weight": _oc_pack_olayer(state["raw"]["o"])}
    state["oc_rl"] = {"ext": _oc_build_rl([_OC_RL_CONFIG]), "weight": _oc_rl_pack(state["raw"]["o"], 64)}
    return state


def kernel_fn(data, state):
    x = data["x"]
    if data["config"]["layer"] == "o" and x.is_contiguous():
        m = x.shape[0]
        if m == 128:
            out = torch.empty((128, 8192), device=x.device, dtype=torch.bfloat16)
            rc = state["oc_ol"]["ext"].ol_launch(0, x.data_ptr(), state["oc_ol"]["weight"].data_ptr(),
                                                out.data_ptr(), 128, torch.cuda.current_stream().cuda_stream, 0)
            if rc:
                raise RuntimeError(f"custom olayer launch failed: {rc}")
            return out
        if m == 256:
            out = torch.empty((256, 8192), device=x.device, dtype=torch.bfloat16)
            rc = state["oc_rl"]["ext"].rl_launch(0, x.data_ptr(), state["oc_rl"]["weight"].data_ptr(),
                                                out.data_ptr(), 256, torch.cuda.current_stream().cuda_stream, 0)
            if rc:
                raise RuntimeError(f"custom rl launch failed: {rc}")
            return out
    return _oc_parent_kernel(data, state)


import types as _KTypes


class _KSharedModule:
    def __init__(self, module):
        self.module = module

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __deepcopy__(self, memo):
        return self


def _kshare_modules(value):
    if isinstance(value, _KTypes.ModuleType):
        return _KSharedModule(value)
    if isinstance(value, dict):
        return {key: _kshare_modules(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_kshare_modules(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_kshare_modules(item) for item in value)
    return value


_oc_shared_prepare = prepare


def prepare(weights):
    return _kshare_modules(_oc_shared_prepare(weights))


_U_CFG=('u32_r96', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1)
_U_NATIVE=None
_U_RUN=_run_sk2
_U_PREPARE=prepare

def _u_ext():
 global _U_NATIVE
 if _U_NATIVE is None:
  cfg=_U_CFG;name,layer,n,R,NT,NWR,WSK,UPW,NACC,CL=cfg
  _,ns=_sk2_geom(cfg,32)
  call=f'launch_sk2<2,32,{NT},{NWR},{WSK},{UPW},{ns},true,false,{NACC},{CL},__nv_bfloat16>(Ws,x,out,ptab,pmax,base4,M,N,K,dg,dbg);return;'
  src=CUDA_SRC.replace('@@MBAR@@',MBAR_HELPERS).replace('@@BODY@@','')+MAP_SRC+SK2_SRC.replace('@@SK2_DISPATCH@@',call)
  import hashlib
  cpp='#include <torch/extension.h>\n'+next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2('))+'\n'+next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l)
  _U_NATIVE=load_inline('proj_u32geom_'+hashlib.md5(src.encode()).hexdigest()[:12],cpp,cuda_sources=src,functions=['sk2'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90','-Xptxas=-v'],verbose=False)
 return _U_NATIVE

def prepare(weights):
 _u_ext()
 state=_U_PREPARE(weights)
 state['u32']=_u_pack(weights['unpooler'])
 return state

def _u_pack(w):
 name,layer,n,R,NT,NWR,WSK,UPW,NACC,CL=_U_CFG
 c=sk2_compress(w)
 if c is None:return None
 tab,pmax=sk2_table(c,n,R)
 return dict(w=sk2_stream(c['packed'],n,R,NT,NWR,WSK,UPW),tab=tab,pmax=pmax,b4=c['base4'])

def _run_sk2(x,layer,m,n,k,state,dg=0,dbg=None):
 if layer!='unpooler' or m!=32 or state.get('u32') is None:return _U_RUN(x,layer,m,n,k,state,dg,dbg)
 c=state['u32'];out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 _u_ext().sk2(c['w'],x,out,c['tab'],c['pmax'],c['b4'],m,n,k,0,32,dg,state['dummy'] if dbg is None else dbg)
 return out


_ship_parent_kernel = kernel_fn


def kernel_fn(data, state):
    if data["config"]["layer"] == "router" and data["x"].shape[0] == 1:
        return _run(("rgemv",), data["x"], "router", 1, data["config"]["n"], data["config"]["k"], state)
    return _ship_parent_kernel(data, state)


_ship_context_parent_kernel = kernel_fn
def kernel_fn(data, state):
    _k_ctx_bind(data['x'])
    return _ship_context_parent_kernel(data, state)


# Nathen Fernandes (MIT): literal pinned router routes at m <= 32.
import hashlib




def _mma(n):
    regs = ', '.join(f'%{i}' for i in range(n // 2))
    outs = ', '.join(f'"+f"(d[{i}])' for i in range(n // 2))
    return f'''__device__ __forceinline__ void rr_mma_{n}(float* d, uint64_t a, uint64_t b) {{
    asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(a), "l"(b));
}}'''


ROUTER_CUDA = r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void rr_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 rr_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t rr_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void rr_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}
@@MMA@@

template<int BN,int S,int ST,int SW,int RED,int PIPE>
__global__ __launch_bounds__((PIPE&2)?256:128) void rr_kernel(const __grid_constant__ CUtensorMap tw,
                                               const __grid_constant__ CUtensorMap tx, float* out, int m) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int WB=NR*128, XB=TM*128, SB=WB*2+XB;
  constexpr int NF=64*BN, NV=NF/4, OWN=NV/S;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, rank=blockIdx.x%S;
  const int row=blockIdx.x/S*NR, tok=blockIdx.y*TM;
  const uint32_t base=rr_smem(sm), bars=base+ST*SB, empty=bars+ST*8, rb=(empty+((PIPE&2)?ST*8:0)+15)&~15u;
  const uint32_t recv=rb+16;
  const int kb=rank*(128/S);
  auto load=[&](int i) {
    const int st=i%ST;
    const uint32_t b=bars+st*8, d=base+st*SB;
    rr_expect(b,SB);
    rr_tma(d,&tw,0,((row/NR)*128+kb+i)*NR*2,b);
    rr_tma(d+2*WB,&tx,(kb+i)*64,tok,b);
  };
  if(tid==((PIPE&2)?128:0)) {
#pragma unroll
    for(int i=0;i<ST;i++) { rr_init(bars+i*8,1); if constexpr(PIPE&2) rr_init(empty+i*8,4); }
    asm volatile("fence.proxy.async.shared::cta;" :::"memory");
    if constexpr(PIPE&4) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
#pragma unroll
    for(int i=0;i<ST && i<128/S;i++) load(i);
    if constexpr(!(PIPE&4)) {
    if constexpr(RED>=1) {
      rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");rr_expect(rb,(S-1)*OWN*16);
      asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    }
  }
  __syncthreads();
  if constexpr(RED>=1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr(PIPE&2) {
    if(tid>=128) {
      if(tid==128) {
        for(int i=ST;i<128/S;i++) {
          rr_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          load(i);
        }
      }
      if constexpr(RED>=1) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
      if constexpr(RED!=2) rr_sync();
      return;
    }
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(acc[j]));
  int prev=0;
#pragma unroll 1
  for(int i=0;i<128/S;i++) {
    const int st=i%ST;
    rr_wait(bars+st*8,(i/ST)&1);
    const uint32_t w=base+st*SB, x=w+2*WB;
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;" :::"memory");
#pragma unroll
    for(int q=0;q<4;q++) {
      const uint64_t dx=rr_desc(x+q*32),dh=rr_desc(w+q*32),dl=rr_desc(w+WB+q*32);
      if constexpr(SW) { @@CALL_H@@; @@CALL_L@@; }
      else { @@CALL_NH@@; @@CALL_NL@@; }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" :::"memory");
    if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" :::"memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("":"+f"(acc[j])::"memory");
    if constexpr(PIPE&2) {
      if constexpr(PIPE&1) {
        if(i>0 && prev+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+(prev%ST)*8):"memory");
      } else {
        if(i+ST<128/S && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty+st*8):"memory");
      }
    } else if constexpr(PIPE&1) {
      if(i>0 && prev+ST<128/S && tid==0) load(prev+ST);
    } else {
      if(i+ST<128/S && tid==0) load(i+ST);
    }
    prev=i;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" :::"memory");
  auto emit=[&](int v,float4 z) {
    const int t=v%128, j=v/128, ln=t&31, wr=t>>5;
    const int ar=wr*16+(ln>>2),bc=j*8+(ln&3)*2;
    const float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
    for(int c=0;c<4;c++) {
      const int a=ar+(c/2)*8, b=bc+(c&1);
      const int tr=tok+(SW?b:a), wc=row+(SW?a:b);
      if(tr<m) out[tr*256+wc]=vv[c];
    }
  };
  if constexpr(S==1) {
#pragma unroll
    for(int j=0;j<BN/8;j++) emit(j*128+tid,make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]));
  } else if constexpr(RED==0) {
    float4* part=(float4*)sm;
#pragma unroll
    for(int j=0;j<BN/8;j++) part[j*128+tid]=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
    rr_sync();
    for(int t=tid;t<OWN;t+=128) {
      const int v=rank*OWN+t;
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,rr_pull(rr_map(base+v*16,r)));
      emit(v,sum);
    }
    rr_sync();
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
#pragma unroll
    for(int j=0;j<BN/8;j++) {
      const int v=j*128+tid, dst=v/OWN, local=v%OWN;
      const float4 val=make_float4(acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]);
      const uint32_t addr=recv+(rank*OWN+local)*16;
      if(dst==rank) *(float4*)(sm+(addr-base))=val;
      else rr_push(rr_map(addr,dst),val,rr_map(rb,dst));
    }
    if constexpr(PIPE&2) asm volatile("bar.sync 1, 128;" :::"memory"); else __syncthreads();
    rr_wait(rb,0);
    for(int t=tid;t<OWN;t+=128) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int r=0;r<S;r++) rr_add(sum,*(float4*)(sm+recv-base+(r*OWN+t)*16));
      emit(rank*OWN+t,sum);
    }
    if constexpr(RED!=2) rr_sync();
  }
}

typedef CUresult (*RR_Encode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int rr_map_host(CUtensorMap* tm,int64_t p,int inner,int outer,int box) {
  static RR_Encode enc=nullptr;
  if(!enc) { cudaDriverEntryPointQueryResult q; if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&enc,12000,cudaEnableDefault,&q)!=cudaSuccess||!enc) return -100; }
  cuuint64_t dims[2]={(uint64_t)inner,(uint64_t)outer},stride[1]={(uint64_t)inner*2};
  cuuint32_t sz[2]={64,(uint32_t)box},es[2]={1,1};
  return (int)enc(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,sz,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
                 CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<int BN,int S,int ST,int SW,int RED,int PIPE>
int rr_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  constexpr int NR=SW?64:BN, TM=SW?BN:64;
  constexpr int bytes=ST*(2*NR+TM)*128+ST*8*((PIPE&2)?2:1)+48+(RED>=1?64*BN*4:0);
  auto fn=rr_kernel<BN,S,ST,SW,RED,PIPE>;
  static bool configured=false;
  if(!configured) {
    cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(e!=cudaSuccess) return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
    if(e!=cudaSuccess)return -(int)e;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};
  cfg.gridDim=dim3(256/NR*S,(m+TM-1)/TM,1);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;attr[0].val.clusterDim={S,1,1};
  if(S>1){cfg.attrs=attr;cfg.numAttrs=1;}
  if(query==1){int n=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&n,fn,&cfg);return e==cudaSuccess?n:-(int)e;}
  CUtensorMap tw,tx;
  int e=rr_map_host(&tw,w,64,256*128*2,NR*2);if(e)return e;
  e=rr_map_host(&tx,x,8192,m,TM);if(e)return e;
  cudaError_t err=cudaLaunchKernelEx(&cfg,fn,tw,tx,(float*)out,m);
  return err==cudaSuccess?0:(int)err;
}
int rr_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
 switch(id){@@CASES@@ default:return -99;}
}
@@SCALAR@@
'''

ROUTER_CPP = '''#include <pybind11/pybind11.h>
#include <stdint.h>
int rr_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
int rr_scalar(int64_t,int64_t,int64_t,int,int64_t,int);
int rr_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);
'''


def build_router(configs):
    src = ROUTER_CUDA.replace('@@MMA@@', '\n'.join(_mma(n) for n in sorted({c[0] for c in configs})))
    for tag, a, b in [('H', 'dh', 'dx'), ('L', 'dl', 'dx'), ('NH', 'dx', 'dh'), ('NL', 'dx', 'dl')]:
        src = src.replace('@@CALL_' + tag + '@@', ' '.join(f'if constexpr(BN=={n}) rr_mma_{n}(acc,{a},{b});' for n in sorted({c[0] for c in configs})))
    cases = '\n'.join(f'case {i}: return rr_launch_t<{",".join(map(str,c))}>(w,x,out,m,stream,query);' for i,c in enumerate(configs))
    src = src.replace('@@CASES@@',cases).replace('@@SCALAR@@', ROUTER_SCALAR + ROUTER_SMALL)
    name = 'router_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, ROUTER_CPP, cuda_sources=src, functions=['rr_launch','rr_scalar','rr_small'],
                       extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','--ptxas-options=-v'],
                       no_implicit_headers=True, with_pytorch_error_handling=False,verbose=False)


def pack_router(w, nr):
    hi = w.to(torch.bfloat16)
    lo = (w-hi.float()).to(torch.bfloat16)
    return torch.stack([p.view(256//nr,nr,128,64).permute(0,2,1,3) for p in (hi,lo)],dim=2).contiguous().view(-1,64)


def prepare_candidates(weights, configs):
    w = weights['router'].contiguous()
    return {'ext':build_router(configs), 'configs':configs,'weight':w,
            'packed':{nr:pack_router(w,nr) for nr in {64 if c[3] else c[0] for c in configs}}}


def run_candidate(x, st, index):
    out = torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if index == -1:
        rc = st['ext'].rr_scalar(st['weight'].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    else:
        cfg = st['configs'][index]
        w = st['packed'][64 if cfg[3] else cfg[0]]
        rc = st['ext'].rr_launch(index,w.data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],stream,0)
    if rc:
        raise RuntimeError(f'router launch failed: config={index}, rc={rc}')
    return out


ROUTER_CONFIGS = [(32,16,4,1,2,1), (32,8,4,0,2,1), (64,4,8,1,2,3)]


def prepare_router(weights) -> dict:
    w = weights.get('router')
    if w is None or w.shape != (256,8192) or w.dtype != torch.float32 or not w.is_cuda:
        return {'enabled':False}
    if torch.cuda.get_device_capability(w.device) != (9,0):
        return {'enabled':False}
    st = prepare_candidates(weights, ROUTER_CONFIGS)
    st['small'] = {(16,8):pack_small_router(w,16,8)}
    st['enabled'] = True
    for m in (1,8,16,32,128,256):
        x = torch.zeros((m,8192),dtype=torch.bfloat16,device=w.device)
        run_router(x,'router',256,st)
    torch.cuda.synchronize(w.device)
    return st


def run_router(x, layer, n, st) -> torch.Tensor | None:
    if not st.get('enabled') or layer != 'router' or n != 256:
        return None
    if x.ndim != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        return None
    if x.device != st['weight'].device or x.data_ptr() % 16:
        return None
    m = x.shape[0]
    if not 1 <= m <= 256:
        return None
    if m == 1:
        return run_candidate(x,st,-1)
    if m <= 16:
        return run_small_candidate(x,st)
    return run_candidate(x,st,0 if m <= 32 else 1 if m <= 128 else 2)


ROUTER_SCALAR = r'''
template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

ROUTER_SMALL = r'''
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return rr_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return rr_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return rr_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

'''


def pack_small_router(w, s=16, wk=8):
    hi=w.to(torch.bfloat16);lo=(w-hi.float()).to(torch.bfloat16)
    def units(v):
        v=v.view(16,2,8,128,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(16,128,32,4,8)
        return v.permute(0,1,3,2,4)
    data=torch.cat([units(hi),units(lo)],dim=2).contiguous()
    ku=128//s//wk
    return data.view(16,s,wk,ku,8,32,8).permute(3,1,0,2,4,5,6).contiguous()


def run_small_candidate(x,st,s=16,wk=8):
    out=torch.empty((x.shape[0],256),dtype=torch.float32,device=x.device)
    rc=st['ext'].rr_small(st['small'][s,wk].data_ptr(),x.data_ptr(),out.data_ptr(),x.shape[0],s,wk,torch.cuda.current_stream().cuda_stream,0)
    if rc:raise RuntimeError(f'router small launch failed: {rc}')
    return out


class _NRShared(dict):
    def __deepcopy__(self, memo):
        import copy as _nr_copy
        out = _NRShared()
        memo[id(self)] = out
        for key, value in self.items():
            out[key] = value if key == 'ext' else _nr_copy.deepcopy(value, memo)
        return out


_nr_parent_prepare = prepare
_nr_parent_kernel = kernel_fn


def prepare(weights):
    return _nr_parent_prepare(weights)


def kernel_fn(data, state):
    return _nr_parent_kernel(data, state)


V18S_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

SM3D int4 v18s_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint4 v18s_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint32_t v18s_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = v18s_prmt(T0, T1, cm);
  const uint32_t hhi = v18s_prmt(T0, T1, cm >> 16);
  a[0] = v18s_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = v18s_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = v18s_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = v18s_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SM3D void v18s_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) v18s_never(p);
}

SM3D uint32_t v18s_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SM3D uint32_t v18s_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SM3D uint32_t v18s_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SM3D void v18s_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SM3D void v18s_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SM3D void v18s_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SM3D void v18s_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SM3D void v18s_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SM3D void v18s_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SM3D bool v18s_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SM3D uint64_t v18s_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a wrong result instead of a hang.
SM3D void v18s_wait_bar(uint32_t bar) {
  if (v18s_mbar_try(bar)) return;
  const uint64_t t0 = v18s_gtime();
  while (!v18s_mbar_try(bar))
    if (v18s_gtime() - t0 > 20000000ull) __trap();
}

SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SM3D float4 v18s_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = v18s_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = v18s_ldx(xp);
          xv[slot][n][1] = v18s_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) v18s_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          v18s_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) v18s_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                v18s_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) v18s_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            v18s_cl_wait();
            if (t < TV) {
              const uint32_t rbar = v18s_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            v18s_cl_wait();
            const uint32_t rbar = v18s_mapa(bar, 0);
            v18s_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else v18s_st_async4(v18s_mapa(v18s_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            v18s_wait_bar(bar);
            v18s_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int v18s_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = v18s_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template<int M, int NT, int ST>
__global__ void v18s_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int v18s_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=v18s_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''

V18S_CPP = r"""
int v18s_router_launch(long,long,long,int,long,int);
#include <pybind11/pybind11.h>
#include <stdint.h>
int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""

V18S_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
V18S_ESC_CAP = 32


def v18s_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ", ".join(str(v) for v in (inst + (0,) * (15 - len(inst))))
        cases.append(f"    case {i}: return v18s_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
                     " stream, query);")
    return V18S_CUDA_TEMPLATE.replace("@@CASES@@", "\n".join(cases))


def v18s_build(instances, name="v18s_gemv", extra_cuda="", extra_cpp="", extra_funcs=()):
    return load_inline(name, V18S_CPP + extra_cpp, cuda_sources=v18s_cuda_source(instances) + extra_cuda,
                       functions=["v18s_launch", "v18s_router_launch", *extra_funcs], extra_cuda_cflags=["-O3", "-lineinfo"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def v18s_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def v18s_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def v18s_to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def v18s_bf16_bytes(v):
    r, c = v.shape[:2]
    words = v18s_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)


def v18s_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = v18s_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)


def v18s_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def v18s_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v


def v18s_pack_format(w, fmt):
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [v18s_units(hi), v18s_units(lo)]
    else:
        mats = [v18s_units(w)]
    if fmt in (0, 2):
        data = torch.cat([v18s_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
    parts, tabs, escs = [], [], []
    for h, v in enumerate(mats):
        data, base, esc = v18s_c12_bytes(v)
        if not torch.equal(v18s_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(v18s_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
    return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
            "esc": esc, "fmt": fmt, "n_esc": int(esc[0].numel())}


def v18s_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return gx, wr * wk, gx * s * wr * wk


def v18s_stream(pk, rt, wr, wk, ku, s):
    data = pk["data"]
    R, C, B = data.shape
    geo = v18s_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, V18S_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > V18S_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        esc[g_s, rank] = v18s_to_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}


def v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    if sp["fmt"] == 4:
        return ext.v18s_router_launch(sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                                     torch.cuda.current_stream().cuda_stream, query)
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.v18s_launch(inst_id, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                         wr, wk, ku, s, sp["t01"], sp["u01"], torch.cuda.current_stream().cuda_stream, query)


def v18s_rows(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def v18s_bf16_twin(inst):
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None


def v18s_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if v18s_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))


def v18s_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 1e-4 if is_router else 1e-2
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if v18s_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \
                float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
            return False
    return True


def v18s_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows


def v18s_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    m_hi = key[2] if key[1] == "m" else 8 * inst[1]
    rows = v18s_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = v18s_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = v18s_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ("verified", inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = v18s_verify_onehot(ext, inst_id[inst], sp, v18s_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and \
            v18s_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)


_VO_CONFIG = ((1, 1, 1, 2, 0, 0, 256, 0, 8192, 1024, 1, 8, 2, 1, 6), (1, 8, 2, 1))
_vo_parent_prepare = prepare
_vo_parent_kernel = kernel_fn


def _vo_prepare_o(weights):
    instances = [_VO_CONFIG[0], v18s_bf16_twin(_VO_CONFIG[0])]
    ext = v18s_build(instances, 'v18_small_selected')
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = {}, {}
    plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), _VO_CONFIG[0], _VO_CONFIG[1])
    if plan is None:
        plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), instances[1][0], _VO_CONFIG[1])
    return _NRShared(ext=ext, plan=plan)


def prepare(weights):
    state = _vo_parent_prepare(weights)
    state['v18o'] = _vo_prepare_o(weights)
    return state


def kernel_fn(data, state):
    _k_ctx_bind(data['x'])
    if data['config']['layer'] == 'o' and data['x'].shape[0] == 8:
        plan = state['v18o']['plan']
        x = data['x']
        out = torch.empty((8, 8192), device=x.device, dtype=torch.bfloat16)
        rc = v18s_launch_raw(state['v18o']['ext'], plan['inst_id'], plan, x, out, 8192, plan['cfg'])
        if rc:
            raise RuntimeError(f'v18 selected launch failed: {rc}')
        return out
    return _vo_parent_kernel(data, state)


"""H200 small-m table refinements. Unclaimed shapes return None."""
import torch
from torch.utils.cpp_extension import load_inline
_NP_SMALLM2_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMALLM2D __device__ __forceinline__

SMALLM2D int4 smallm2_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint4 smallm2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMALLM2D uint32_t smallm2_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smallm2_prmt(T0, T1, cm);
  const uint32_t hhi = smallm2_prmt(T0, T1, cm >> 16);
  a[0] = smallm2_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smallm2_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smallm2_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smallm2_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void smallm2_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMALLM2D void smallm2_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smallm2_never(p);
}

SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMALLM2D uint32_t smallm2_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMALLM2D uint32_t smallm2_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMALLM2D void smallm2_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMALLM2D void smallm2_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMALLM2D void smallm2_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMALLM2D void smallm2_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMALLM2D void smallm2_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMALLM2D void smallm2_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMALLM2D bool smallm2_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMALLM2D uint64_t smallm2_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMALLM2D void smallm2_wait_bar(uint32_t bar) {
  if (smallm2_mbar_try(bar)) return;
  const uint64_t t0 = smallm2_gtime();
  while (!smallm2_mbar_try(bar))
    if (smallm2_gtime() - t0 > 20000000ull) __trap();
}

SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMALLM2D float4 smallm2_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMALLM2D void smallm2_store(float* p, float v) { *p = v; }

template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Smallm2Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Smallm2Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMALLM2D void smallm2_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Smallm2Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Smallm2Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smallm2_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smallm2_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smallm2_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smallm2_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMALLM2D void smallm2_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Smallm2Fmt<FMT>::NL, NA = Smallm2Fmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smallm2_smem_u32(&s_bar);
    uint32_t rank = 0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);

    }

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smallm2_ldx(xp);
          xv[slot][n][1] = smallm2_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = smallm2_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smallm2_mbar_init(bar, 1);
        smallm2_mbar_expect(bar, parts * RT * TV * 128u);
        smallm2_fence_init();
      }
      smallm2_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);

    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smallm2_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) smallm2_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  smallm2_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smallm2_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          smallm2_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smallm2_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                smallm2_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smallm2_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smallm2_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            smallm2_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smallm2_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + tn) * 8 + g);
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : ((wr * RT + j) * TV + n * 4 + t) * 8 + g)] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            smallm2_cl_wait();
            const uint32_t rbar = smallm2_mapa(bar, 0);
            smallm2_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smallm2_st_async4(smallm2_mapa(smallm2_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smallm2_wait_bar(bar);
            smallm2_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int smallm2_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int smallm2_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smallm2_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = (OPT & 8) ? 4 * MT : std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smallm2_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

template<int M, int NT, int ST>
__global__ void smallm2_router_scalar(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int smallm2_router_launch(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=smallm2_router_scalar<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}
'''
_NP_SMALLM2_CPP = '\nint smallm2_router_launch(long,long,long,int,long,int);\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smallm2_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
_NP_SMALLM2_FIELDS = ('fmt', 'mt', 'rt', 'st', 'red', 'diag', 'ntmax')
_NP_SMALLM2_NL = {0: 4, 1: 3, 2: 8, 3: 6}
_NP_SMALLM2_FMT_NAME = {0: 'bf', 1: 'c12', 2: 'hl', 3: 'hlc'}
_NP_SMALLM2_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
_NP_SMALLM2_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_NP_SMALLM2_ESC_CAP = 32

def _NP_smallm2_inst(fmt, rt, st, red, mt=1, diag=0, ntmax=512):
    return (fmt, mt, rt, st, red, diag, ntmax)

def _NP_smallm2_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in inst + (0,) * (15 - len(inst))))
        cases.append(f'    case {i}: return smallm2_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return _NP_SMALLM2_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def _NP_smallm2_build(instances, name='smallm2_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, _NP_SMALLM2_CPP + extra_cpp, cuda_sources=_NP_smallm2_cuda_source(instances) + extra_cuda, functions=['smallm2_launch', 'smallm2_router_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _NP_smallm2_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _NP_smallm2_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _NP_smallm2_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _NP_smallm2_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _NP_smallm2_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _NP_smallm2_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_NP_SMALLM2_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _NP_smallm2_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _NP_smallm2_c12_unpack(data, base, esc):
    """Inverse of smallm2_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_NP_SMALLM2_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _NP_smallm2_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def _NP_smallm2_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_NP_smallm2_units(hi), _NP_smallm2_units(lo)]
    else:
        mats = [_NP_smallm2_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_NP_smallm2_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _NP_smallm2_c12_bytes(v)
        if not torch.equal(_NP_smallm2_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_NP_smallm2_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _NP_smallm2_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _NP_smallm2_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = _NP_smallm2_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _NP_SMALLM2_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _NP_SMALLM2_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _NP_smallm2_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _NP_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    if sp['fmt'] == 4:
        return ext.smallm2_router_launch(sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, query)
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.smallm2_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)

def _NP_smallm2_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0

def _NP_smallm2_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _NP_smallm2_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _NP_smallm2_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _NP_smallm2_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def _NP_smallm2_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if _NP_smallm2_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def _NP_smallm2_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def _NP_smallm2_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _NP_smallm2_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _NP_smallm2_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _NP_smallm2_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _NP_smallm2_verify_onehot(ext, inst_id[inst], sp, _NP_smallm2_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _NP_smallm2_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)
_NP_SMALLM2_ROUTES = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1)), ('pooler', 8): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1))}

def _NP_prepare_smallm2(weights) -> dict:
    st = {'plans': {}}
    entries = []
    for (layer, m), (inst, cfg) in _NP_SMALLM2_ROUTES.items():
        w = weights.get(layer)
        if w is None or w.dtype != torch.bfloat16 or (not w.is_cuda):
            continue
        if tuple(w.shape) != (inst[8], inst[9]) or torch.cuda.get_device_capability(w.device) != (9, 0):
            continue
        entries.append(((layer, 'm', m), inst, cfg))
    if not entries:
        return st
    instances = list(dict.fromkeys((v for _, inst, _ in entries for v in (inst, _NP_smallm2_bf16_twin(inst)))))
    ext = _NP_smallm2_build(instances, 'smallm2_final_v3')
    st['ext'] = ext
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, inst, cfg in entries:
        layer = key[0]
        w = weights[layer]
        plan = _NP_smallm2_plan(ext, ids, packs, streams, w, layer, key, inst, cfg)
        if plan is None:
            plan = _NP_smallm2_plan(ext, ids, packs, streams, w, layer, key, _NP_smallm2_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][layer, key[2]] = plan
    return st

def _NP_run_smallm2(x, layer, n, st) -> torch.Tensor | None:
    if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or (not x.is_contiguous()):
        return None
    plan = st['plans'].get((layer, x.shape[0]))
    if plan is None or n != plan['rows'] or x.shape[1] != _NP_SMALLM2_LAYER_K[layer]:
        return None
    if x.device != plan['wp'].device or x.data_ptr() % 16:
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    rc = _NP_smallm2_launch_raw(st['ext'], plan['inst_id'], plan, x, out, n, plan['cfg'])
    return out if rc == 0 else None
_NP_SMALLM2_ROUTES = {key: value for key, value in _NP_SMALLM2_ROUTES.items() if key == ('pooler', 8)}


"""Lossless BF16 small-token projection routes validated on H200."""
import torch
from torch.utils.cpp_extension import load_inline
_NU_SMTRACE_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SMD __device__ __forceinline__

SMD int4 smtrace_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint4 smtrace_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SMD uint32_t smtrace_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SMD uint32_t smtrace_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SMD void smtrace_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SMD void smtrace_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smtrace_prmt(T0, T1, cm);
  const uint32_t hhi = smtrace_prmt(T0, T1, cm >> 16);
  a[0] = smtrace_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smtrace_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smtrace_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smtrace_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void smtrace_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
SMD void smtrace_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) smtrace_never(p);
}

SMD uint32_t smtrace_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

SMD uint32_t smtrace_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SMD uint32_t smtrace_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

SMD void smtrace_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SMD void smtrace_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

SMD void smtrace_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SMD void smtrace_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
SMD void smtrace_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

SMD void smtrace_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

SMD bool smtrace_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

SMD uint64_t smtrace_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
SMD void smtrace_wait_bar(uint32_t bar) {
  if (smtrace_mbar_try(bar)) return;
  const uint64_t t0 = smtrace_gtime();
  while (!smtrace_mbar_try(bar))
    if (smtrace_gtime() - t0 > 20000000ull) __trap();
}

SMD void smtrace_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SMD float4 smtrace_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

SMD void smtrace_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SMD void smtrace_store(float* p, float v) { *p = v; }

template <int FMT> struct SmFmt;
template <> struct SmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct SmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct SmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct SmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SMD void smtrace_decode(const int4 (&w)[SmFmt<FMT>::NL], uint32_t (&A)[SmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < SmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      smtrace_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      smtrace_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      smtrace_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      smtrace_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SMD void smtrace_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SMD void smtrace_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smtrace_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
__global__ void __launch_bounds__(NTMAX) smtrace_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = SmFmt<FMT>::NL, NA = SmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = smtrace_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = smtrace_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init();
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      smtrace_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = smtrace_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) w[slot][j][l] = smtrace_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = smtrace_ldx(xp);
          xv[slot][n][1] = smtrace_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    smtrace_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smtrace_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) smtrace_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  smtrace_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) smtrace_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          smtrace_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) smtrace_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                smtrace_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) smtrace_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            smtrace_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            smtrace_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) smtrace_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            smtrace_cl_wait();
            if (t < TV) {
              const uint32_t rbar = smtrace_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            smtrace_cl_wait();
            const uint32_t rbar = smtrace_mapa(bar, 0);
            smtrace_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else smtrace_st_async4(smtrace_mapa(smtrace_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            smtrace_wait_bar(bar);
            smtrace_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int smtrace_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS>
static int smtrace_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = smtrace_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smtrace_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''
_NU_SMTRACE_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
_NU_SMTRACE_FIELDS = ('fmt', 'mt', 'rt', 'st', 'red', 'diag', 'ntmax')
_NU_SMTRACE_NL = {0: 4, 1: 3, 2: 8, 3: 6}
_NU_SMTRACE_FMT_NAME = {0: 'bf', 1: 'c12', 2: 'hl', 3: 'hlc'}
_NU_SMTRACE_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
_NU_SMTRACE_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_NU_SMTRACE_ESC_CAP = 32

def _NU_smtrace_inst(fmt, rt, st, red, mt=1, diag=0, ntmax=512):
    return (fmt, mt, rt, st, red, diag, ntmax)

def _NU_smtrace_cuda_source(instances):
    cases = []
    for i, inst in enumerate(instances):
        args = ', '.join((str(v) for v in (inst if len(inst) > 7 else inst + (0,) * 7)))
        cases.append(f'    case {i}: return smtrace_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);')
    return _NU_SMTRACE_CUDA_TEMPLATE.replace('@@CASES@@', '\n'.join(cases))

def _NU_smtrace_build(instances, name='small_m_gemv', extra_cuda='', extra_cpp='', extra_funcs=()):
    return load_inline(name, _NU_SMTRACE_CPP + extra_cpp, cuda_sources=_NU_smtrace_cuda_source(instances) + extra_cuda, functions=['smtrace_launch', *extra_funcs], extra_cuda_cflags=['-O3', '-lineinfo'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _NU_smtrace_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _NU__smtrace_to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _NU__smtrace_to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _NU_smtrace_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _NU__smtrace_to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _NU_smtrace_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_NU_SMTRACE_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _NU__smtrace_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _NU_smtrace_c12_unpack(data, base, esc):
    """Inverse of smtrace_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(_NU_SMTRACE_SIGN_POS, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _NU_smtrace_table(base):
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def _NU_smtrace_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_NU_smtrace_units(hi), _NU_smtrace_units(lo)]
    else:
        mats = [_NU_smtrace_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_NU_smtrace_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _NU_smtrace_c12_bytes(v)
        if not torch.equal(_NU_smtrace_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_NU_smtrace_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _NU_smtrace_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _NU_smtrace_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = _NU_smtrace_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _NU_SMTRACE_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _NU_SMTRACE_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _NU__smtrace_to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _NU_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.smtrace_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
_NU_SMTRACE_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
_NU_SMTRACE_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
_NU_SMTRACE_MAX_M = 32
_NU_SMTRACE_TABLE_M.update({('router', 8): _NU_SMTRACE_TABLE_MT['router', 1], ('qkv_gate', 8): _NU_SMTRACE_TABLE_MT['qkv_gate', 1], ('pooler', 8): _NU_SMTRACE_TABLE_MT['pooler', 1], ('o', 8): _NU_SMTRACE_TABLE_MT['o', 1], ('unpooler', 1): _NU_SMTRACE_TABLE_MT['unpooler', 1], ('unpooler', 8): _NU_SMTRACE_TABLE_MT['unpooler', 1]})
_NU_SMTRACE_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
_NU_SMTRACE_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
_NU_SMTRACE_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
_NU_SMTRACE_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def _NU_smtrace_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0

def _NU_smtrace_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _NU_smtrace_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _NU_smtrace_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _NU_smtrace_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def _NU_smtrace_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if _NU_smtrace_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def _NU_smtrace_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def _NU_smtrace_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _NU_smtrace_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _NU_smtrace_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _NU_smtrace_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _NU_smtrace_verify_onehot(ext, inst_id[inst], sp, _NU_smtrace_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _NU_smtrace_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def _NU_smtrace_prepare_core(weights, table_m=None, table_mt=None, name='small_m_gemv'):
    table_m = dict(_NU_SMTRACE_TABLE_M if table_m is None else table_m)
    table_mt = dict(_NU_SMTRACE_TABLE_MT if table_mt is None else table_mt)
    entries = [((layer, 'm', m), v) for (layer, m), v in table_m.items()] + [((layer, 'mt', mt), v) for (layer, mt), v in table_mt.items()]
    specialized = []
    for key, (inst, cfg) in entries:
        if len(inst) == 7:
            layer, kind, m = key
            fixed_m = m if kind == 'm' else 0
            rows = _NU_smtrace_rows(layer, m if fixed_m else inst[1] * 8, weights[layer].shape[0])
            inst = inst + (fixed_m, rows, _NU_SMTRACE_LAYER_K[layer], *cfg)
        specialized.append((key, (inst, cfg)))
    entries = specialized
    instances = []
    for _, (inst, _) in entries:
        instances.append(inst)
        if _NU_smtrace_bf16_twin(inst):
            instances.append(_NU_smtrace_bf16_twin(inst))
    instances = list(dict.fromkeys(instances))
    st = {'plans': {}}
    if not instances:
        return st
    ext = _NU_smtrace_build(instances, name)
    st['ext'] = ext
    inst_id = {inst: i for i, inst in enumerate(instances)}
    packs, streams = ({}, {})
    for key, (inst, cfg) in sorted(entries):
        layer = key[0]
        plan = _NU_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, inst, cfg)
        if plan is None and _NU_smtrace_bf16_twin(inst):
            plan = _NU_smtrace_plan(ext, inst_id, packs, streams, weights[layer], layer, key, _NU_smtrace_bf16_twin(inst), cfg)
        if plan is not None:
            st['plans'][key] = plan
    del packs
    return st

def _NU_smtrace_run_core(x, layer, n, st):
    m = x.shape[0]
    if not 1 <= m <= _NU_SMTRACE_MAX_M:
        return None
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _NU_smtrace_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != _NU_SMTRACE_LAYER_K[layer]) or (not x.is_cuda):
        return None
    x = x.contiguous()
    if x.data_ptr() % 16:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    if _NU_smtrace_launch_raw(st['ext'], sp['inst_id'], sp, x, out, n, sp['cfg']) != 0:
        return None
    return out
_NU_SMTRACE_ROUTES = {('unpooler', 8): ((1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2), (1, 16, 2, 2))}

def _NU_prepare_smtrace(weights):
    usable = {}
    for (layer, m), (inst, cfg) in _NU_SMTRACE_ROUTES.items():
        w = weights.get(layer)
        if w is not None and w.is_cuda and (w.dtype == torch.bfloat16) and (w.ndim == 2) and (w.shape[1] == inst[9]) and (w.shape[0] >= inst[8]) and (torch.cuda.get_device_capability(w.device) == (9, 0)):
            usable[layer] = w
    routes = {key: value for key, value in _NU_SMTRACE_ROUTES.items() if key[0] in usable}
    return _NU_smtrace_prepare_core(usable, table_m=routes, table_mt={}, name='smtrace_final_d46e5decdceb')

def _NU_run_smtrace(x, layer, n, st):
    if (layer, x.shape[0]) not in _NU_SMTRACE_ROUTES:
        return None
    return _NU_smtrace_run_core(x, layer, n, st)


# Nathen Fernandes (MIT): measured selective O/pooler routes.
_nathen_m8_parent_prepare = prepare
_nathen_m8_parent_kernel = kernel_fn


def prepare(weights):
    state = _nathen_m8_parent_prepare(weights)
    state['nathen_pooler8'] = _kshare_modules(_NP_prepare_smallm2({'pooler': weights['pooler']}))
    return state


def kernel_fn(data, state):
    _k_ctx_bind(data['x'])
    x = data['x']
    layer = data['config']['layer']
    if x.shape[0] == 8 and layer == 'pooler':
        out = _NP_run_smallm2(x, layer, data['config']['n'], state['nathen_pooler8'])
        if out is not None:
            return out
    return _nathen_m8_parent_kernel(data, state)


'Experimental lossless nine-instruction BF16 decode. No route is promoted. See FINDINGS.txt.'
import hashlib
import torch
from torch.utils.cpp_extension import load_inline












































_NDD_CPS32_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}











_NDD_CPS32_TABLE_MT = {('qkv_gate', 4): ((1, 4, 1, 1, 4, 0, 256, 0, 2304, 8192, 1, 4, 8, 4, 7, 1), (1, 4, 8, 4)), ('o', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 1024, 1, 4, 4, 1, 8, 1), (1, 4, 4, 1)), ('pooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 7, 1), (1, 8, 16, 1)), ('unpooler', 4): ((1, 4, 1, 1, 0, 0, 256, 0, 8192, 4096, 1, 4, 16, 1, 8, 1), (1, 4, 16, 1)), ('o', 2): ((1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), (2, 4, 4, 1))}

def _NDD_dd_cap2_b_cps32_mt(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 0






_NDD_CPSSM_CUDA_TEMPLATE = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPSSD __device__ __forceinline__

CPSSD int4 dd_cap2_b_cpssm_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint4 dd_cap2_b_cpssm_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

CPSSD uint32_t dd_cap2_b_cpssm_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
CPSSD void dd_cap2_b_cpssm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x5140u);
  a[1] = dd_cap2_b_cpssm_prmt(L0, low_high, 0x7362u);
  a[2] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x5140u);
  a[3] = dd_cap2_b_cpssm_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }

// Never taken, but ptxas cannot prove it: ends the basic block so loads issue where written.
CPSSD void dd_cap2_b_cpssm_order_point(int m, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) dd_cap2_b_cpssm_never(p);
}

CPSSD uint32_t dd_cap2_b_cpssm_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPSSD uint32_t dd_cap2_b_cpssm_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

CPSSD uint32_t dd_cap2_b_cpssm_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

CPSSD void dd_cap2_b_cpssm_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPSSD void dd_cap2_b_cpssm_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPSSD void dd_cap2_b_cpssm_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPSSD void dd_cap2_b_cpssm_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPSSD void dd_cap2_b_cpssm_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPSSD bool dd_cap2_b_cpssm_mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
               " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

CPSSD uint64_t dd_cap2_b_cpssm_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Bounded: a broken transaction count shows up as a device fault instead of consuming unfinished data.
CPSSD void dd_cap2_b_cpssm_wait_bar(uint32_t bar) {
  if (dd_cap2_b_cpssm_mbar_try(bar)) return;
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!dd_cap2_b_cpssm_mbar_try(bar))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
}

CPSSD void dd_cap2_b_cpssm_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPSSD float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o) {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// MT n8 token tiles, RT 16-row tiles per warp, ST units in flight per row tile. DIAG (timing only): 1 no MMA,
// 2 no x loads, 4 no reduction, 8 loads only, 16 empty kernel, 32 (with 8) plain output stores, 64 (with 8) a 4 KB
// straight-line code block at the end, 128 (with 4) no output stores.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0) {
        if (si < KU) {
#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          if constexpr (CP > 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\n mad.lo.u32 %1, %1, %4, %5;\n mad.lo.u32 %2, %2, %4, %5;\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        // Full slots: idx = (tile * MT + n) * 32 + lane. Compact slots (MT 1): idx = (tile * TV + t) * 8 + g.
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          // The leader's own partials use plain shared stores; only remote CTAs push with st.async.
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

// query 0 launches; 1 returns max active clusters (cluster launch) or blocks per SM; 2 returns regs*1000+local bytes.
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP>
static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
'''
_NDD_CPSSM_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query);\n'
_NDD_CPSSM_LAYER_K = {'qkv_gate': 8192, 'o': 1024, 'pooler': 8192, 'unpooler': 4096, 'router': 8192}
_NDD_CPSSM_ESC_CAP = 32

def _NDD_dd_cap2_b_cpssm_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _NDD_dd_cap2_b_cpssm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _NDD_cpstage___to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _NDD_dd_cap2_b_cpssm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _NDD_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_cpssm_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _NDD_dd_cap2_b_cpssm_table(base):
    return base * 16843009

def _NDD_dd_cap2_b_cpssm_pack_format(w, fmt):
    """Units of one format for a whole matrix, or None if the 12-bit packing is not exact.

    Returns dict: data uint8 [R, C, NL*512], t01/u01 decode tables, escapes (r, c, lane, value, xor7, half) where
    half 1 marks the lo matrix of a HILO pair."""
    if fmt in (2, 3):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        mats = [_NDD_dd_cap2_b_cpssm_units(hi), _NDD_dd_cap2_b_cpssm_units(lo)]
    else:
        mats = [_NDD_dd_cap2_b_cpssm_units(w)]
    if fmt in (0, 2):
        data = torch.cat([_NDD_dd_cap2_b_cpssm_bf16_bytes(v) for v in mats], dim=-1).contiguous()
        return {'data': data, 't01': 0, 'u01': 0, 'esc': None, 'fmt': fmt}
    parts, tabs, escs = ([], [], [])
    for h, v in enumerate(mats):
        data, base, esc = _NDD_dd_cap2_b_cpssm_c12_bytes(v)
        if not torch.equal(_NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            return None
        parts.append(data)
        tabs.append(_NDD_dd_cap2_b_cpssm_table(base))
        escs.append(esc + (torch.full_like(esc[0], h),))
    esc = tuple((torch.cat([e[i] for e in escs]) for i in range(6)))
    return {'data': torch.cat(parts, dim=-1).contiguous(), 't01': tabs[0], 'u01': tabs[-1] if fmt == 3 else 0, 'esc': esc, 'fmt': fmt, 'n_esc': int(esc[0].numel())}

def _NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s):
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    return (gx, wr * wk, gx * s * wr * wk)

def _NDD_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights and per-warp escape lists for one launch geometry, or None if a list overflows."""
    data = pk['data']
    R, C, B = data.shape
    geo = _NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s)
    if geo is None:
        return None
    gx, nw, G = geo
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = (gw // nw, gw % nw)
    by, bx = (cta // gx, cta % gx)
    wri, wki = (warp % wr, warp // wr)
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, _NDD_CPSSM_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk['esc'] is not None and pk['esc'][0].numel():
        er, ec, el, ev, x7, half = pk['esc']
        bx_e, rem = (er // (wr * rt), er % (wr * rt))
        wr_e, j_e = (rem // rt, rem % rt)
        by_e, rem2 = (ec // (wk * ku), ec % (wk * ku))
        wk_e, s_e = (rem2 // ku, rem2 % ku)
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > _NDD_CPSSM_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = (g_e[order], seq[order])
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
        esc[g_s, rank] = _NDD_cpstage___to_i32(entry)
    return {'wp': wp, 'esc': esc, 't01': pk['t01'], 'u01': pk['u01'], 'fmt': pk['fmt'], 'max_esc': int((esc != -1).sum(1).max())}

def _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg, query=0):
    """cfg = (WR, WK, KU, S)."""
    wr, wk, ku, s = cfg
    m, k = x.shape
    return ext.dd_cap2_b_cpssm_launch(inst_id, sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, n, k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream().cuda_stream, query)
_NDD_CPSSM_TABLE_M = {('router', 1): ((2, 1, 1, 1, 2, 0, 256), (1, 4, 4, 8))}
_NDD_CPSSM_TABLE_MT = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1)), ('qkv_gate', 1): ((1, 1, 1, 2, 2, 0, 256), (1, 4, 8, 4)), ('o', 1): ((1, 1, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('o', 2): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 4, 1)), ('unpooler', 1): ((0, 1, 1, 2, 2, 0, 256), (1, 8, 4, 2)), ('router', 1): ((2, 1, 1, 1, 3, 0, 256), (1, 4, 4, 8))}
_NDD_CPSSM_TABLE_MT['pooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1))
_NDD_CPSSM_TABLE_MT['pooler', 4] = ((1, 4, 1, 1, 0, 0, 256), (1, 8, 16, 1))
_NDD_CPSSM_TABLE_MT['qkv_gate', 2] = ((1, 2, 1, 1, 2, 0, 256), (1, 4, 8, 4))
_NDD_CPSSM_TABLE_MT['unpooler', 2] = ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1))

def _NDD_dd_cap2_b_cpssm_rows(layer, m, n_full):
    return 1024 if layer == 'unpooler' and m <= 8 else n_full

def _NDD_dd_cap2_b_cpssm_bf16_twin(inst):
    """The same launch shape on uncompressed weights: the fallback when a 12-bit pack does not fit."""
    return (inst[0] - 1,) + inst[1:] if inst[0] in (1, 3) else None

def _NDD_dd_cap2_b_cpssm_verify_onehot(ext, inst_id, sp, exact, cfg, rows_per_launch=8):
    """Runs every column as a one-hot input: each output must equal its weight column exactly.

    exact: [n, k] values the kernel must reproduce (BF16 weights, or hi + lo in FP32 for the router)."""
    n, k = exact.shape
    mm = rows_per_launch
    dev = exact.device
    out_dtype = torch.float32 if exact.dtype == torch.float32 else torch.bfloat16
    got = torch.empty(k // mm, mm, n, dtype=out_dtype, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        if _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, eye[i], got[i], n, cfg) != 0:
            return False
    return bool(torch.equal(got.view(k, n), exact.t().to(out_dtype)))

def _NDD_dd_cap2_b_cpssm_verify_random(ext, inst_id, sp, w_rows, cfg, ms, seed=11):
    """Random inputs with a spike row against an FP64 reference, at a quarter of the judge's tolerances."""
    n, k = w_rows.shape
    is_router = w_rows.dtype == torch.float32
    tol = 0.0001 if is_router else 0.01
    gen = torch.Generator(device=w_rows.device).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=w_rows.device)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.float32 if is_router else torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.float32 if is_router else torch.bfloat16, device=w_rows.device)
        if _NDD_dd_cap2_b_cpssm_launch_raw(ext, inst_id, sp, x, out, n, cfg) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or float(rows.max()) > tol or (float(rows[m - 1]) > 0.00025):
            return False
    return True

def _NDD_dd_cap2_b_cpssm_exact(w_rows, fmt):
    if fmt in (2, 3):
        hi = w_rows.to(torch.bfloat16)
        return hi.float() + (w_rows - hi.float()).to(torch.bfloat16).float()
    return w_rows

def _NDD_dd_cap2_b_cpssm_plan(ext, inst_id, packs, streams, w, layer, key, inst, cfg):
    """Packs, stream-orders and verifies one table entry; None if any step fails."""
    m_hi = key[2] if key[1] == 'm' else 8 * inst[1]
    rows = _NDD_dd_cap2_b_cpssm_rows(layer, m_hi, w.shape[0])
    fmt = inst[0]
    pkey = (layer, rows, fmt)
    if pkey not in packs:
        packs[pkey] = _NDD_dd_cap2_b_cpssm_pack_format(w[:rows].contiguous(), fmt)
    if packs[pkey] is None:
        return None
    skey = pkey + (inst[2],) + tuple(cfg)
    if skey not in streams:
        streams[skey] = _NDD_dd_cap2_b_cpssm_stream(packs[pkey], inst[2], *cfg)
    sp = streams[skey]
    if sp is None:
        return None
    vkey = ('verified', inst) + skey
    if vkey not in streams:
        w_rows = w[:rows].contiguous()
        lo = 1 if inst[1] == 1 else 4 * inst[1] + 1
        fixed_m = inst[7] if len(inst) > 7 else 0
        ms = [fixed_m] if fixed_m else sorted({lo, (lo + 8 * inst[1]) // 2, 8 * inst[1]})
        streams[vkey] = _NDD_dd_cap2_b_cpssm_verify_onehot(ext, inst_id[inst], sp, _NDD_dd_cap2_b_cpssm_exact(w_rows, fmt), cfg, fixed_m or 8 * inst[1]) and _NDD_dd_cap2_b_cpssm_verify_random(ext, inst_id[inst], sp, w_rows, cfg, ms)
    if not streams[vkey]:
        return None
    return dict(sp, inst_id=inst_id[inst], cfg=cfg, rows=rows)

def _NDD_cpstage___to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _NDD_cpstage___to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
_NDD_CPS_LAYERS = ('qkv_gate', 'pooler', 'unpooler')

def _NDD_cps_build(family, instances, depth):
    is32 = False
    prefix = 'dd_cap2_b_cpssm_'
    template = _NDD_CPSSM_CUDA_TEMPLATE
    cpp = _NDD_CPSSM_CPP
    cases = []
    for i, inst in enumerate(instances):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return {prefix}launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    source = template.replace('@@CASES@@', '\n'.join(cases))
    name = 'cps_' + family + '_' + hashlib.sha256(source.encode()).hexdigest()[:12]
    return load_inline(name, cpp, cuda_sources=source, functions=[prefix + 'launch'], extra_cuda_cflags=['-O3', '-lineinfo', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)

def _NDD_prepare_cps(weights, depth=None, layers=_NDD_CPS_LAYERS, buckets=(2, 4), include_policy=False):
    if depth is None:
        st = {'plans': {}, 'depth': 'selected', 'policy': 0}
        selected_layers = tuple((layer for layer in layers if layer in ('pooler', 'unpooler')))
        for bucket, selected_depth in ((2, 2), (4, 1)):
            if bucket in buckets and selected_layers:
                part = _NDD_prepare_cps(weights, selected_depth, selected_layers, (bucket,))
                st['plans'].update(part['plans'])
        return st
    if depth not in (0, 1, 2, 3):
        raise ValueError('ring depth must be 0, 1, 2 or 3')
    st = {'plans': {}, 'depth': depth, 'policy': 0}
    for family in ('sm',):
        table = _NDD_CPSSM_TABLE_MT
        entries = []
        for (layer, bucket), (inst, cfg) in table.items():
            is_policy = include_policy and family == 'sm' and (layer in _NDD_CPS_LAYERS) and (bucket == 1) and (inst[4] in (2, 3))
            if layer not in weights or (not is_policy and (layer not in layers or bucket not in buckets)):
                continue
            if not is_policy and family == 'sm' and ((layer, bucket) in _NDD_CPS32_TABLE_MT):
                continue
            if len(inst) == 7:
                rows = 1024 if layer == 'unpooler' and bucket == 1 else weights[layer].shape[0]
                inst = inst + (0, rows, _NDD_CPSSM_LAYER_K[layer], *cfg)
            entries.append(((layer, 'mt', bucket), (inst, cfg)))
        if include_policy and family == 'sm':
            for (layer, m), (inst, cfg) in _NDD_CPSSM_TABLE_M.items():
                if layer not in _NDD_CPS_LAYERS or layer not in weights or inst[4] not in (2, 3):
                    continue
                rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
                if len(inst) == 7:
                    inst = inst + (m, rows, _NDD_CPSSM_LAYER_K[layer], *cfg)
                entries.append(((layer, 'm', m), (inst, cfg)))
        if not entries:
            continue
        twin = _NDD_dd_cap2_b_cpssm_bf16_twin
        instances = list(dict.fromkeys((inst for _, (inst, _) in entries for inst in (inst, twin(inst)) if inst is not None)))
        ext = _NDD_cps_build(family, instances, depth)
        ids = {inst: i for i, inst in enumerate(instances)}
        plan_fn = _NDD_dd_cap2_b_cpssm_plan
        packs, streams = ({}, {})
        for key, (inst, cfg) in entries:
            sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, inst, cfg)
            chosen = inst
            if sp is None and twin(inst) is not None:
                chosen = twin(inst)
                sp = plan_fn(ext, ids, packs, streams, weights[key[0]], key[0], key, chosen, cfg)
            if sp is not None:
                st['plans'][key] = dict(sp, ext=ext, family=family, inst=chosen, depth=depth)
    return st

def _NDD_cps_launch(sp, x, out, n, policy=0, query=0):
    fn = _NDD_dd_cap2_b_cpssm_launch_raw
    return fn(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg'], query + policy * 100)

def _NDD_run_cps(x, layer, n, st):
    if x.ndim != 2 or not 1 <= x.shape[0] <= 32:
        return None
    m = x.shape[0]
    sp = st['plans'].get((layer, 'm', m)) or st['plans'].get((layer, 'mt', _NDD_dd_cap2_b_cps32_mt(m)))
    if sp is None or n != sp['rows'] or x.dtype != torch.bfloat16 or (x.shape[1] != _NDD_CPS32_LAYER_K[layer]) or (not x.is_cuda):
        return None
    if not x.is_contiguous() or x.data_ptr() % 16 or x.device != sp['wp'].device:
        return None
    out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
    rc = _NDD_cps_launch(sp, x, out, n, st.get('policy', 0))
    if rc:
        raise RuntimeError(f'cpstage launch failed: {rc}')
    return out
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline

def _NDD_tt_mw_mma(n):
    nr = n // 2
    regs = ','.join((f'%{i}' for i in range(nr)))
    outs = ','.join((f'"+f"(d[{i}])' for i in range(nr)))
    inputs = ','.join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b+{2 * i})' for i in range(4)])
    ops = ['wgmma.fence.sync.aligned;']
    for kk in range(4):
        ar = ','.join((f'%{nr + 4 * kk + i}' for i in range(4)))
        ops.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{ar}}}, %{nr + 16 + kk}, 1, 1, 1, 0;')
    ops.append('wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;')
    return f'D void mma{n}(float* d,uint32_t* a,uint64_t b) {{asm volatile("' + ' '.join(ops) + f'" : {outs} : {inputs} : "memory");}}'
_NDD_tt_mw_CUDA_PREFIX = '// dd_cap2_b_\n' + '\n\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define D __device__ __forceinline__\nD uint32_t addr(void* p) { return uint32_t(__cvta_generic_to_shared(p)); }\nD void waitbar(uint32_t b,int p) {\n  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(p) : "memory");\n}\nD void arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }\nD void cluster_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }\nD uint64_t desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }\nD void tma(uint32_t d,const void* map,int k,int row,uint32_t b,uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(k),"r"(row),"r"(b),"l"(pol) : "memory");\n}\nD uint4 ldw(const uint4* p,uint64_t policy) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p),"l"(policy));\n  return v;\n}\nD uint32_t prmt(uint32_t a,uint32_t b,uint32_t s) {\n  uint32_t d;asm("prmt.b32 %0,%1,%2,%3;":"=r"(d):"r"(a),"r"(b),"r"(s));return d;\n}\nD void dec(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,uint32_t T1,uint32_t* a) {\n  uint32_t rotated;\n  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));\n  const uint32_t low_high = (C & 0x87878787u) + T0;\n  const uint32_t high_high = (rotated & 0x87878787u) + T0;\n  a[0] = prmt(L0, low_high, 0x5140u);\n  a[1] = prmt(L0, low_high, 0x7362u);\n  a[2] = prmt(L1, high_high, 0x5140u);\n  a[3] = prmt(L1, high_high, 0x7362u);\n}\nD void patch(uint32_t* a,uint32_t e) {\n  uint32_t reg=(e>>8)&31u,xr=(e&127u)<<(8+((e>>7)&1u)*16);\n  #pragma unroll\n  for(int r=0;r<16;r++) if(reg==r)a[r]^=xr;\n}\n\n'
_NDD_tt_mw_CUDA_CORE = r'''

template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>
__global__ __launch_bounds__(128*WK,CAP) void m32w_gemm(
    const __grid_constant__ CUtensorMap tx,const uint4* __restrict__ w,
    const uint32_t* __restrict__ esc,__nv_bfloat16* out,int m,int n,int k,int split,uint32_t t0,uint32_t t1) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int RW=R/16,NT=128*WK,RP=R+4,SB=BN*128,WS=(Q*(SB+8)+1023)/1024*1024,NL=C12?3:4;
  int tid=threadIdx.x,wg=tid/128,warp=tid%128/32,lane=tid%32;
  uint32_t base0=addr(sm),base=base0+wg*WS,full=base+Q*SB;
  int rank=blockIdx.x%split,nt=blockIdx.x/split,mt=blockIdx.y;
  int kb0=(k/64)*(rank*WK+wg)/(split*WK),nkb=(k/64)*(rank*WK+wg+1)/(split*WK)-kb0;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(px));
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  auto loadx=[&](int i) {
    if(tid%128==0 && i<nkb) {
      int s=i%Q;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
      tma(base+s*SB,&tx,(kb0+i)*64,mt*BN,full+s*8,px);
    }
  };
  #pragma unroll
  for(int s=0;s<Q;s++)loadx(s);
  uint32_t e0=0xffffffffu,e1=0xffffffffu,nxt=0xffffffffu;int ep=0;
  if(C12 && warp<RW) {
    const uint32_t* el=esc+((nt*split*WK+rank*WK+wg)*RW+warp)*64;
    e0=el[lane];e1=el[lane+32];nxt=__shfl_sync(0xffffffffu,e0,0);
  }
  uint4 raw[PF][NL]={};
  auto load=[&](int slot,int i) {
    if(i<nkb && warp<RW) {
      const uint4* src=w+((long)(nt*(k/64)+kb0+i)*RW+warp)*NL*32+lane;
      #pragma unroll
      for(int l=0;l<NL;l++)raw[slot][l]=ldw(src+l*32,pw);
    }
  };
  #pragma unroll
  for(int p=0;p<PF;p++)load(p,p);
  float acc[BN/2];
  #pragma unroll
  for(int j=0;j<BN/2;j++)asm volatile("mov.b32 %0,0;":"=f"(acc[j]));
  #pragma unroll 1
  for(int ib=0;ib<nkb;ib+=PF) {
    #pragma unroll
    for(int p=0;p<PF;p++) {
      int i=ib+p;if(i>=nkb)break;
      uint32_t a[16];
      if constexpr(C12) {
        dec(raw[p][0].x,raw[p][0].y,raw[p][2].x,t0,t1,a);
        dec(raw[p][0].z,raw[p][0].w,raw[p][2].y,t0,t1,a+4);
        dec(raw[p][1].x,raw[p][1].y,raw[p][2].z,t0,t1,a+8);
        dec(raw[p][1].z,raw[p][1].w,raw[p][2].w,t0,t1,a+12);
      } else {
        #pragma unroll
        for(int l=0;l<4;l++) {
          a[4*l]=raw[p][l].x;a[4*l+1]=raw[p][l].y;a[4*l+2]=raw[p][l].z;a[4*l+3]=raw[p][l].w;
        }
      }
      load(p,i+PF);
      if constexpr(C12) {
        while((nxt>>18)==uint32_t(i)) {
          if(lane==int((nxt>>13)&31u))patch(a,nxt);
          ++ep;
          uint32_t ev=ep<32?e0:e1;
          nxt=__shfl_sync(0xffffffffu,ev,ep&31);
          if(ep>=64)nxt=0xffffffffu;
        }
      }
      int s=i%Q;
      waitbar(full+s*8,(i/Q)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      if constexpr(BN==16)mma16(acc,a,desc(base+s*SB));
      if constexpr(BN==32)mma32(acc,a,desc(base+s*SB));
      if constexpr(BN==64)mma64(acc,a,desc(base+s*SB));
      #pragma unroll
      for(int j=0;j<BN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      loadx(i+Q);
    }
  }
  __syncthreads();
  if(tid%128==0) {
    for(int s=0;s<Q;s++)asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  }
  __syncthreads();
  int row=warp*16+lane/4,col=2*(lane%4);
  #pragma unroll
  for(int j=0;j<BN/8;j++) {
    #pragma unroll
    for(int h=0;h<2;h++) {
      if(warp>=RW)continue;
      ((float*)sm)[(wg*BN+col+8*j)*RP+row+8*h]=acc[4*j+2*h];
      ((float*)sm)[(wg*BN+col+8*j+1)*RP+row+8*h]=acc[4*j+2*h+1];
    }
  }
  __syncthreads();
  if(split>1)cluster_sync();
  for(int q=tid+rank*NT;q<BN*(R/4);q+=NT*split) {
    int token=q/(R/4),row=(q%(R/4))*4;
    if(mt*BN+token>=m)continue;
    float4 sum=make_float4(0,0,0,0);
    for(int pp=0;pp<split*WK;pp++) {
      int s=pp/WK;
      uint32_t remote=base0+((pp%WK*BN+token)*RP+row)*4;
      if(split>1)asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(remote):"r"(remote),"r"(s));
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(remote):"memory");
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
    }
    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
    *(uint2*)(out+(long)(mt*BN+token)*n+nt*R+row)=make_uint2(*(uint32_t*)&lo,*(uint32_t*)&hi);
  }
  __syncthreads();
  if(split>1)cluster_sync();
}

'''
_NDD_tt_mw_CUDA_MAP = '\nusing EncodeFn=decltype(&cuTensorMapEncodeTiled);\nint map(CUtensorMap* tm,const void* ptr,int rows,int k,int box) {\n  static EncodeFn encode=nullptr;\n  if(!encode) {cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);}\n  uint64_t dims[]={uint64_t(k),uint64_t(rows)},stride[]={uint64_t(k)*2};uint32_t b[]={64,uint32_t(box)},es[]={1,1};\n  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n}\n\n'
_NDD_tt_mw_CUDA_HOST = '\ntemplate<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>\nint launch_t(const void* x,const void* w,const void* e,void* out,int m,int n,int k,int split,uint64_t tab,cudaStream_t st) {\n  CUtensorMap tx;int rc=map(&tx,x,m,k,BN);if(rc)return rc;\n  constexpr int a=WK*((Q*(BN*128+8)+1023)/1024*1024),b=WK*BN*(R+4)*4,smem=a>b?a:b;\n  auto kern=m32w_gemm<BN,R,WK,PF,Q,C12,CAP>;\n  static bool ready=false;\n  if(!ready) {\n    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));if(rc)return rc;\n    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;\n    ready=true;\n  }\n  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((n/R)*split,(m+BN-1)/BN);cfg.blockDim=dim3(128*WK);cfg.dynamicSmemBytes=smem;cfg.stream=st;\n  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};\n  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}\n  return int(cudaLaunchKernelEx(&cfg,kern,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,m,n,k,split,uint32_t(tab),uint32_t(tab>>32)));\n}\nint launch(int id,uint64_t x,uint64_t w,uint64_t e,uint64_t out,int m,int n,int k,int split,uint64_t tab,uint64_t st) {\n  switch(id) {DISPATCH}\n  return -1;\n}\nint info(int id){cudaFuncAttributes fa={};switch(id){INFO}return fa.numRegs*10000+fa.localSizeBytes;}\n'
_NDD_tt_mw_CPP = '\n#include <pybind11/pybind11.h>\n#include <stdint.h>\nint launch(int,uint64_t,uint64_t,uint64_t,uint64_t,int,int,int,int,uint64_t,uint64_t);\nint info(int);\n'

def _NDD_tt_mw_cuda_source(instances):
    cases = []
    attrs = []
    for i, inst in enumerate(instances):
        bn, r, wk, pf, q, c, cap = inst
        params = f'{bn},{r},{wk},{pf},{q},{str(c).lower()},{cap}'
        cases.append(f'case {i}: return launch_t<{params}>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,split,tab,(cudaStream_t)st);')
        attrs.append(f'case {i}:cudaFuncGetAttributes(&fa,m32w_gemm<{params}>);break;')
    return _NDD_tt_mw_CUDA_PREFIX + '\n'.join((_NDD_tt_mw_mma(n) for n in (16, 32, 64))) + _NDD_tt_mw_CUDA_CORE + _NDD_tt_mw_CUDA_MAP + _NDD_tt_mw_CUDA_HOST.replace('DISPATCH', '\n'.join(cases)).replace('INFO', '\n'.join(attrs))

def _NDD_tt_mw_build(instances):
    src = _NDD_tt_mw_cuda_source(instances)
    name = 'dd_cap2_b_m32w_' + hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(name, _NDD_tt_mw_CPP, cuda_sources=src, functions=['launch', 'info'], no_implicit_headers=True, with_pytorch_error_handling=False, extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'])

def _NDD_tt_mw__to_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _NDD_tt_mw__to_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _NDD_tt_mw_sm_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _NDD_tt_mw__to_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _NDD_tt_mw_sm_c12_bytes(v):
    """Packs units into the 12-bit format. Returns (bytes [r, c, 1536], base, escapes (r, c, lane, value, xor7))."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _NDD_tt_mw__to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return (data, base, (er, ec, el, ev, xor7))

def _NDD_tt_mw_sm_c12_unpack(data, base, esc):
    """Inverse of dd_cap2_b_sm_c12_bytes, used to prove the packing is exact."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _NDD_tt_mw_sm_table(base):
    return base * 16843009

def _NDD_tt_mw_pack_weight(w, r, wk, split, compressed=True):
    n, k = w.shape
    total = wk * split
    rw = r // 16
    if w.dtype != torch.bfloat16 or r not in (32, 64) or n % r or k % 64 or (k // 64 < total):
        return None
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)
    esc = torch.full((n // r * total * rw, 64), -1, dtype=torch.int32, device=w.device)
    table, max_esc, escapes = (0, 0, 0)
    if compressed:
        data, b, entries = _NDD_tt_mw_sm_c12_bytes(v)
        if not torch.equal(_NDD_tt_mw_sm_c12_unpack(data, b, entries), v):
            return None
        table = _NDD_tt_mw_sm_table(b) & 18446744073709551615
        er, ec, el, ev, xor7 = entries
        escapes = er.numel()
        if escapes:
            boundaries = torch.tensor([k // 64 * s // total for s in range(1, total)], device=w.device)
            rank = torch.bucketize(ec, boundaries, right=True)
            seq = ec - k // 64 * rank // total
            group = (er // rw * total + rank) * rw + er % rw
            max_esc = int(torch.bincount(group, minlength=esc.shape[0]).max())
            if max_esc > 64 or int(seq.max()) >= (1 << 14) - 1:
                return None
            order = torch.argsort(group * (1 << 14) + seq)
            gs = group[order]
            ss = seq[order]
            pos = torch.arange(len(gs), device=w.device) - torch.searchsorted(gs, gs)
            entry = ss.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | xor7[order].long()
            esc[gs, pos] = _NDD_tt_mw__to_i32(entry)
    else:
        data = _NDD_tt_mw_sm_bf16_bytes(v)
    payload = data.view(n // r, rw, k // 64, -1).permute(0, 2, 1, 3).contiguous().view(-1)
    return dict(w=payload, esc=esc, table=table, r=r, wk=wk, split=split, compressed=compressed, n=n, k=k, escapes=escapes, max_esc=max_esc, pack_exact=True)

def _NDD_tt_mw_launch_raw(ext, idx, pk, x, out):
    return ext.launch(idx, x.data_ptr(), pk['w'].data_ptr(), pk['esc'].data_ptr(), out.data_ptr(), x.shape[0], pk['n'], pk['k'], pk['split'], pk['table'], torch.cuda.current_stream().cuda_stream)

def _NDD_tt_mw_verify_onehot(ext, idx, pk, w, m=32):
    n, k = w.shape
    eye = torch.eye(k, device=w.device, dtype=torch.bfloat16)
    out = torch.empty((k, n), device=w.device, dtype=torch.bfloat16)
    for start in range(0, k, m):
        if _NDD_tt_mw_launch_raw(ext, idx, pk, eye[start:start + m], out[start:start + m]):
            return False
    return bool(torch.equal(out.view(torch.int16), w.T.contiguous().view(torch.int16)))
_NDD_tt_mw_CONFIGS = {(16, 'pooler'): ((16, 64, 1, 2, 2, True, 1), 8), (16, 'unpooler'): ((16, 64, 4, 2, 2, True, 1), 1), (16, 'qkv_gate'): ((16, 64, 1, 2, 2, True, 1), 8), (32, 'pooler'): ((32, 64, 1, 2, 2, True, 1), 8), (32, 'unpooler'): ((32, 64, 4, 2, 2, True, 1), 1), (32, 'qkv_gate'): ((32, 64, 1, 2, 2, True, 1), 8)}

def _NDD_tt_mw_prepare_m32w(weights, configs=None) -> dict:
    configs = _NDD_tt_mw_CONFIGS if configs is None else configs
    device = next(iter(weights.values())).device
    state = {'plans': {}, 'device': device}
    if device.type != 'cuda' or torch.cuda.get_device_capability(device) != (9, 0):
        return state
    instances = []
    for inst, split in configs.values():
        for c in (inst[5], False):
            twin = inst[:5] + (c,) + inst[6:]
            if twin not in instances:
                instances.append(twin)
    ext = _NDD_tt_mw_build(instances)
    state['ext'] = ext
    packs = {}
    for (m, layer), (inst, split) in configs.items():
        if layer not in weights:
            continue
        w = weights[layer]
        for compressed in (inst[5], False):
            actual = inst[:5] + (compressed,) + inst[6:]
            idx = instances.index(actual)
            if ext.info(idx) % 10000:
                continue
            key = (layer, inst[1], inst[2], split, compressed)
            if key not in packs:
                packs[key] = _NDD_tt_mw_pack_weight(w, inst[1], inst[2], split, compressed)
            pk = packs[key]
            if pk is None or not _NDD_tt_mw_verify_onehot(ext, idx, pk, w, m):
                continue
            if m == 32 and (not _NDD_tt_mw_verify_onehot(ext, idx, pk, w, 33)):
                continue
            state['plans'][m, layer] = (idx, pk)
            break
    return state

def _NDD_tt_mw_run_m32w(x: torch.Tensor, layer: str, n: int, st: dict) -> torch.Tensor | None:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or (not x.is_cuda) or (x.device != st['device']):
        return None
    m = x.shape[0]
    if not 16 <= m <= 33 or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    key = (16 if m <= 16 else 32, layer)
    plan = st['plans'].get(key)
    if plan is None:
        return None
    idx, pk = plan
    if n != pk['n'] or x.shape[1] != pk['k']:
        return None
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    rc = _NDD_tt_mw_launch_raw(st['ext'], idx, pk, x, out)
    if rc:
        raise RuntimeError(f'm32w launch failed: {rc}')
    return out
import torch
from torch.utils.cpp_extension import load_inline





















import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline














import hashlib
import torch
from torch.utils.cpp_extension import load_inline


































dd_DECODEDIET_ROUTES = (('pooler',16),('unpooler',16))

def dd_prepare_decodediet(weights) -> dict:
    routes = dd_DECODEDIET_ROUTES
    state = {'routes': frozenset(routes)}
    if not routes:
        return state
    if any((m == 16 and layer in ('pooler', 'unpooler') for layer, m in routes)):
        layers = tuple((layer for layer, m in routes if m == 16 and layer in ('pooler', 'unpooler')))
        state['cps'] = _NDD_prepare_cps(weights, layers=layers, buckets=(2,))
    return state

def dd_run_decodediet(x, layer, n, state) -> torch.Tensor | None:
    m = x.shape[0] if x.ndim == 2 else 0
    if (layer, m) not in state.get('routes', ()):
        return None
    return _NDD_run_cps(x, layer, n, state['cps'])


# Nathen Fernandes (MIT): literal pooler-m16 decodediet route.
dd_DECODEDIET_ROUTES = (('pooler', 16),)
_nathen_pool16_parent_prepare = prepare
_nathen_pool16_parent_kernel = kernel_fn


def prepare(weights):
    state = _nathen_pool16_parent_prepare(weights)
    state['nathen_pool16'] = _kshare_modules(dd_prepare_decodediet({'pooler': weights['pooler']}))
    return state


def kernel_fn(data, state):
    _k_ctx_bind(data['x'])
    x = data['x']
    if data['config']['layer'] == 'pooler' and x.shape[0] == 16:
        out = dd_run_decodediet(x, 'pooler', data['config']['n'], state['nathen_pool16'])
        if out is not None:
            return out
    return _nathen_pool16_parent_kernel(data, state)


import time as _q0_time
import threading as _q0_threading


def _q0_vo_prepare_o(weights):
    instances = [_VO_CONFIG[0], v18s_bf16_twin(_VO_CONFIG[0])]
    ext = v18s_build(instances, 'v18_small_selected')
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = {}, {}
    plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), instances[0], _VO_CONFIG[1])
    if plan is None and instances[1] is not None:
        plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), instances[1], _VO_CONFIG[1])
    return _NRShared(ext=ext, plan=plan)


_vo_prepare_o = _q0_vo_prepare_o

import triton as _q0_triton
import triton.language as _q0_tl
from triton.tools.tensor_descriptor import TensorDescriptor as _Q0TensorDesc


@_q0_triton.jit(do_not_specialize=["M"])
def _q0_tma_kernel(x_desc, w_desc, out_ptr, M, K, stride_om,
                   BM: _q0_tl.constexpr, BN: _q0_tl.constexpr, BK: _q0_tl.constexpr, STAGES: _q0_tl.constexpr):
    """out[M, N] = x[M, K] @ WT[K, N] (WT = W^T, [K, N] contiguous); grid (m tiles, n tiles)."""
    pid_m = _q0_tl.program_id(0)
    pid_n = _q0_tl.program_id(1)
    off_m = pid_m * BM
    off_n = pid_n * BN
    acc = _q0_tl.zeros((BM, BN), dtype=_q0_tl.float32)
    for ki in _q0_tl.range(0, K // BK, num_stages=STAGES):
        a = x_desc.load([off_m, ki * BK])
        b = w_desc.load([ki * BK, off_n])
        acc = _q0_tl.dot(a, b, acc)
    offs_m = off_m + _q0_tl.arange(0, BM)
    offs_n = off_n + _q0_tl.arange(0, BN)
    _q0_tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], acc.to(out_ptr.dtype.element_ty),
                 mask=offs_m[:, None] < M)


_Q0_ROUTES = {
    ("pooler", 128): ("tma", 64, 64, 128, 6, 4),
    ("unpooler", 128): ("tma", 64, 128, 64, 7, 4),
}
_Q0_PREPARE_BUDGET_S = 270.0

_q0_parent_prepare = prepare
_q0_parent_kernel = kernel_fn


def _q0_launch(plan, x, layer, n, q):
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _, bm, bn, bk, stages, warps = plan
    wt = q["wt"][layer]
    xd = _Q0TensorDesc(x, [m, k], [x.stride(0), 1], [bm, bk])
    wd = _Q0TensorDesc(wt, list(wt.shape), [wt.stride(0), 1], [bk, bn])
    _q0_tma_kernel[((m + bm - 1) // bm, n // bn)](xd, wd, out, m, k, out.stride(0), BM=bm, BN=bn, BK=bk,
                                                 STAGES=stages, num_warps=warps, num_stages=stages)
    return out


def _q0_wait_background_builds(t_start):
    """The stack's prepare() waits a bounded time for its background CUTLASS build and leaves the route off if the
    build is still running. Give such a thread the rest of a fixed budget, so its late module import cannot land
    while the harness captures graphs (the route stays off either way: the stack decided inside its prepare)."""
    for th in _q0_threading.enumerate():
        if th is _q0_threading.current_thread() or not th.is_alive():
            continue
        if "_build_cutlass" in th.name or getattr(th, "_target", None) is globals().get("_build_cutlass"):
            left = _Q0_PREPARE_BUDGET_S - (_q0_time.perf_counter() - t_start)
            if left > 0:
                th.join(timeout=left)
            if th.is_alive():
                print("[okc] q0: background build still running at the end of prepare()", file=sys.stderr)


def _q0_selfcheck(plan, layer, w, n, q, dev):
    """Run the route once on random activations (this also compiles it) and compare with an FP32 product."""
    m = 128
    k = w.shape[1]
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
    out = _q0_launch(plan, x, layer, n, q)
    ref = x.float() @ w[:n].float().t()
    torch.cuda.synchronize()
    if out.shape != ref.shape or not bool(torch.isfinite(out.float()).all()):
        return False
    err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-30))
    rows = ((out.float() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)).max().item()
    return err <= 4e-3 and rows <= 2e-2


def prepare(weights):
    t_start = _q0_time.perf_counter()
    state = _q0_parent_prepare(weights)
    _q0_wait_background_builds(t_start)
    q = {"routes": {}, "wt": {}}
    try:
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError("not sm_90")
        for (layer, m), plan in _Q0_ROUTES.items():
            w = weights[layer].contiguous()
            n, k = w.shape
            dev = w.device
            if layer not in q["wt"]:
                q["wt"][layer] = w.t().contiguous()
            ok = False
            try:
                ok = _q0_selfcheck(plan, layer, w, n, q, dev)
            except Exception as e:
                print(f"[okc] q0: route {layer} m={m} failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            if ok:
                q["routes"][(layer, m)] = (plan, n, k)
            else:
                print(f"[okc] q0: route {layer} m={m} off", file=sys.stderr)
        for key in list(q["wt"]):
            if all(layer != key for (layer, _) in q["routes"]):
                del q["wt"][key]
    except Exception as e:
        print(f"[okc] q0: off: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        q = {"routes": {}, "wt": {}}
    state["q0"] = q
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    q = state.get("q0") if isinstance(state, dict) else None
    if q is not None and x.dim() == 2:
        layer = cfg["layer"]
        route = q["routes"].get((layer, x.shape[0]))
        if (route is not None and cfg["n"] == route[1] and x.shape[1] == route[2] and x.dtype == torch.bfloat16
                and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0):
            _k_ctx_bind(x)
            return _q0_launch(route[0], x, layer, route[1], q)
        if layer == "o" and x.shape[0] == 8 and (state.get("v18o") or {}).get("plan") is None:
            return _vo_parent_kernel(data, state)
    return _q0_parent_kernel(data, state)


# ---- T4 (OKC round 4, small m): exact-m routes on the cps stream GEMV above (Nathen Fernandes MIT / vjeux Apache-2.0
# code, reused unchanged: lossless 12-bit weights, stage-major stream, per-warp XOR escape patches, verified one-hot +
# random in prepare with the BF16 twin / parent route as fallbacks). Geometries picked by paired cold-L2 graph timing
# on H200 (tracks/T4/LOG.md). Every other shape (and any route that fails to build or verify) goes to the parent.
_T4_ROUTES = {
    ('unpooler', 16): ((1, 2, 1, 2, 0, 0, 256), (2, 4, 16, 1), 2),
    ('pooler', 8): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1), 2),
    ('o', 8): ((1, 1, 1, 1, 0, 0, 512), (1, 16, 1, 1), 0),
    ('o', 16): ((1, 2, 1, 1, 0, 0, 256), (1, 4, 4, 1), 1),
    ('pooler', 16): ((1, 2, 1, 2, 0, 0, 256), (1, 8, 16, 1), 2),
    ('pooler', 1): ((1, 1, 1, 2, 0, 0, 256), (1, 8, 16, 1), 2),
}
_t4_parent_prepare = prepare
_t4_parent_kernel = kernel_fn


def _vo_prepare_o(weights):
    """Same as the v18 section's helper (looked up by name from its prepare), with its BF16-twin fallback fixed: it passed
    instances[1][0] (an int) instead of the twin instance, so a weight set whose 12-bit o pack is rejected (e.g. hostile
    exponent spreads) crashed prepare() with a TypeError."""
    instances = [_VO_CONFIG[0], v18s_bf16_twin(_VO_CONFIG[0])]
    ext = v18s_build(instances, 'v18_small_selected')
    ids = {inst: i for i, inst in enumerate(instances)}
    packs, streams = {}, {}
    plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), _VO_CONFIG[0], _VO_CONFIG[1])
    if plan is None:
        plan = v18s_plan(ext, ids, packs, streams, weights['o'], 'o', ('m', 8), instances[1], _VO_CONFIG[1])
    return _NRShared(ext=ext, plan=plan)


def _t4_full_inst(weights, layer, m, inst, cfg):
    rows = 1024 if layer == 'unpooler' and m <= 8 else weights[layer].shape[0]
    return tuple(inst) + (m, rows, _NDD_CPSSM_LAYER_K[layer]) + tuple(cfg)


import time as _q5_time


def _t4_usable(weights):
    out = {}
    for (layer, m), (inst, cfg, depth) in _T4_ROUTES.items():
        w = weights.get(layer)
        want = torch.float32 if layer == 'router' else torch.bfloat16
        if (w is None or not w.is_cuda or w.dtype != want or w.ndim != 2
                or w.shape[1] != _NDD_CPSSM_LAYER_K[layer] or torch.cuda.get_device_capability(w.device) != (9, 0)):
            continue
        out[(layer, m)] = (_t4_full_inst(weights, layer, m, inst, cfg), cfg, depth)
    return out


def _t4_build(usable):
    """One extension per ring depth (instances + their BF16 twins), built in parallel threads (nvcc subprocesses)."""
    by_depth = {}
    for fi, cfg, depth in usable.values():
        lst = by_depth.setdefault(depth, [])
        for i in (fi, _NDD_dd_cap2_b_cpssm_bf16_twin(fi)):
            if i is not None and i not in lst:
                lst.append(i)
    exts, errs = {}, []

    def one(depth, insts):
        try:
            exts[depth] = (_NDD_cps_build('sm', insts, depth), {i: j for j, i in enumerate(insts)})
        except Exception as e:
            errs.append(f'{depth}: {e}')
    ths = [threading.Thread(target=one, args=(d, l), daemon=True) for d, l in by_depth.items()]
    for t in ths:
        t.start()
    return ths, exts, errs


def prepare(weights):
    _t4_t0 = _q5_time.perf_counter()
    usable = _t4_usable(weights)
    ths, exts, errs = _t4_build(usable)
    state = _t4_parent_prepare(weights)
    for t in ths:
        t.join(timeout=max(1.0, 250.0 - (_q5_time.perf_counter() - _t4_t0)))
    exts = dict(exts)
    for e in errs:
        print(f'[t4] build failed, routes dropped: {e[:300]}', file=sys.stderr)
    st = {'plans': {}}
    packs, streams = {}, {}
    for (layer, m), (fi, cfg, depth) in usable.items():
        if depth not in exts:
            continue
        ext, ids = exts[depth]
        sp, chosen = None, fi
        for inst in (fi, _NDD_dd_cap2_b_cpssm_bf16_twin(fi)):
            if inst is None or inst not in ids:
                continue
            sp = _NDD_dd_cap2_b_cpssm_plan(ext, ids, packs, streams, weights[layer], layer, (layer, 'm', m), inst, cfg)
            if sp is not None:
                chosen = inst
                break
        if sp is not None:
            st['plans'][(layer, m)] = dict(sp, ext=ext)
        else:
            print(f'[t4] {layer} m={m}: pack/verify failed -> parent route', file=sys.stderr)
    del packs, streams
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    state['t4'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    sp = state['t4']['plans'].get((cfg['layer'], x.shape[0])) if x.ndim == 2 else None
    if (sp is not None and cfg['n'] == sp['rows'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.shape[1] == _NDD_CPSSM_LAYER_K[cfg['layer']] and x.device == sp['wp'].device):
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], cfg['n']), dtype=torch.float32 if cfg['layer'] == 'router' else torch.bfloat16,
                          device=x.device)
        rc = _NDD_dd_cap2_b_cpssm_launch_raw(sp['ext'], sp['inst_id'], sp, x, out, cfg['n'], sp['cfg'])
        if rc:
            raise RuntimeError(f't4 cps launch failed: {rc}')
        return out
    if cfg['layer'] == 'o' and x.shape[0] == 8 and state.get('v18o', {}).get('plan') is None:
        return _vo_parent_kernel(data, state)
    return _t4_parent_kernel(data, state)


_u1_parent_prepare = prepare
_u1_parent_kernel = kernel_fn
import hashlib as _u1_hashlib
import threading as _u1_threading
import time as _u1_time

_U1_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define UD __device__ __forceinline__
UD uint64_t u1r_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
UD void u1r_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
UD void u1r_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
UD void u1r_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
UD void u1r_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nU1RW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra U1RW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
UD void u1r_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
@@MMA@@

// grid = 4 (64-row tiles) x ntt (BN-token tiles) x S (k splits); block = 4 consumer warps + producer warp + helper warp.
template<int BN, int QS, int ABL>
__global__ void __launch_bounds__(192, 1) u1r_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt, const uint8_t* __restrict__ wp) {
  constexpr int abl = ABL;
  constexpr bool PACKW = (abl & 512) != 0;   // W pre-packed [rt][kb][hi|lo][64][64] swizzled: one 16 KB bulk copy per stage
  constexpr bool ORI = (abl & 256) != 0;   // A = x (64 tokens), B = [hi; lo] (N = 128), one wgmma per k16
  static_assert(!ORI || BN == 64, "ORI needs BN == 64");
  constexpr int BM = 64, NA = ORI ? 64 : BN / 2;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char u1r_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(u1r_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u1r_mbar_init(fullb + 8 * i, 1); u1r_mbar_init(emptyb + 8 * i, 1); }
    u1r_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr ((abl & 8) != 0) if (warp == 5) { if (lane == 0) u1r_mbar_arrive(zbar); return; }
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(64);
      }
      u1r_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) u1r_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = (abl & 128) ? sp + i * S : kb0 + i;
        if constexpr ((abl & 16) != 0) { u1r_mbar_arrive(fb); continue; }
        u1r_mbar_expect(fb, ((abl & 32) ? 0 : W_BYTES) + ((abl & 64) ? 0 : BN * 128));
        if constexpr (PACKW) {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(st), "l"(wp + ((size_t)rt * 128 + kb) * W_BYTES), "r"(W_BYTES), "r"(fb) : "memory");
        } else if constexpr (!(abl & 32)) {
          u1r_tma2d(st, &mapW, fb, kb * 64, rt * BM);
          u1r_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        }
        if constexpr (!(abl & 64)) u1r_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  float a[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) a[j] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    u1r_mbar_wait(fullb + 8 * s, (i / QS) & 1);
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t wa = sbase + s * ST, xb = wa + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      if constexpr (ORI) {
        if constexpr (!(abl & 4)) u1r_mma128(a, u1r_desc(xb + 32 * k16), u1r_desc(wa + 32 * k16));
      } else {
      uint64_t aw = u1r_desc(wa + 32 * k16), ax = u1r_desc(xb + 32 * k16);
      if constexpr (!(abl & 4)) { @@CALL@@ }
      aw = u1r_desc(wa + BM * 128 + 32 * k16);
      if constexpr (!(abl & 4)) { @@CALL@@ }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
    if (i > 0 && tid == 0) u1r_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(u1r_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
  if constexpr (ORI) {   // rows of the accumulator = tokens, columns = W rows (0..63 hi, 64..127 lo)
#pragma unroll
    for (int jb = 0; jb < 8; ++jb) {
      const int cl = jb * 8 + (tid & 3) * 2;
      *reinterpret_cast<float2*>(T + rl * TP + cl) = make_float2(a[4 * jb] + a[4 * jb + 32], a[4 * jb + 1] + a[4 * jb + 33]);
      *reinterpret_cast<float2*>(T + (rl + 8) * TP + cl) = make_float2(a[4 * jb + 2] + a[4 * jb + 34], a[4 * jb + 3] + a[4 * jb + 35]);
    }
  } else
#pragma unroll
  for (int jb = 0; jb < BN / 8; ++jb) {
    const int cl = jb * 8 + (tid & 3) * 2;
    T[cl * TP + rl] = a[4 * jb]; T[cl * TP + rl + 8] = a[4 * jb + 2];
    T[(cl + 1) * TP + rl] = a[4 * jb + 1]; T[(cl + 1) * TP + rl + 8] = a[4 * jb + 3];
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if constexpr (!(abl & 2)) u1r_mbar_wait(zbar, 0);
  if constexpr (!(abl & 1)) for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
using U1REncode = decltype(&cuTensorMapEncodeTiled);
static int u1r_map(CUtensorMap* m, const void* ptr, uint64_t rows, uint64_t cols, uint32_t boxrows) {
  static U1REncode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (rc != cudaSuccess || !encode) return -100;
  }
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, boxrows}; cuuint32_t estr[2] = {1, 1};
  return int(encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN, int QS, int ABL>
int u1r_launch_t(int64_t w, int64_t x, int64_t out, int M, int S, int64_t zc, int64_t stream, int query) {
  constexpr int ST = 2 * 64 * 128 + BN * 128;
  constexpr int MAIN = QS * ST, EPI = BN * 68 * 4;
  constexpr int SMEM = 1024 + (MAIN > EPI ? MAIN : EPI) + 8 * (2 * QS + 1) + 64;
  static_assert(MAIN >= EPI, "epilogue tile must fit in the ring");
  auto fn = u1r_kernel<BN, QS, ABL>;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) return rc;
    configured = true;
  }
  if (query) { cudaFuncAttributes a; int rc = cudaFuncGetAttributes(&a, fn); return rc ? -rc : a.numRegs * 10000 + a.localSizeBytes; }
  if (M < 1 || M > 256) return -2;
  const int ntt = (M + BN - 1) / BN;
  const int grid = 4 * ntt * S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
  if (grid > nsm || S < 1 || S > 128) return -3;
  if ((ABL & 128) && (128 % S)) return -4;   // interleaved k steps (sp, sp + S, ...) need S | 128
  CUtensorMap mw, mx;
  int rc = u1r_map(&mw, (const void*)w, 256, 16384, 64); if (rc) return rc;
  rc = u1r_map(&mx, (const void*)x, M, 8192, BN); if (rc) return rc;
  fn<<<grid, 192, SMEM, (cudaStream_t)stream>>>(mw, mx, (float*)out, M, S, ntt, (int*)zc, (const uint8_t*)w);
  return int(cudaGetLastError());
}
int u1r_launch(int id, int64_t w, int64_t x, int64_t out, int M, int S, int64_t zc, int64_t stream, int query) {
  switch (id) { @@CASES@@ default: return -99; }
}
"""
_U1_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
           "int u1r_launch(int,int64_t,int64_t,int64_t,int,int,int64_t,int64_t,int);\n")
_U1_CONFIG = (64, 8, 640)
_U1_SPLITS = {256: 8}


def _u1_source():
    bn = _U1_CONFIG[0]
    regs = ",".join(f"%{i}" for i in range(bn // 2))
    outs = ",".join(f'"+f"(a[{i}])' for i in range(bn // 2))
    mma = (f'UD void u1r_mma{bn}(float* a,uint64_t w,uint64_t x) {{\n  asm volatile("wgmma.mma_async.sync.aligned.'
           f'm64n{bn}k16.f32.bf16.bf16 {{{regs}}}, %{bn // 2}, %{bn // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n}}')
    case = f"case 0: return u1r_launch_t<{','.join(map(str, _U1_CONFIG))}>(w,x,out,M,S,zc,stream,query);"
    return (_U1_CUDA.replace("@@MMA@@", mma).replace("@@CASES@@", case)
            .replace("@@CALL@@", f"if constexpr(BN=={bn}) u1r_mma{bn}(a,aw,ax);"))


def _u1_build():
    src = _u1_source()
    name = "u1r_" + _u1_hashlib.sha256(src.encode()).hexdigest()[:16]
    return load_inline(name, _U1_CPP, cuda_sources=src, functions=["u1r_launch"],
                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _u1_pack(w):
    """FP32 router [256, 8192] -> P's split (hi = bf16(w), lo = bf16(w - hi)) permuted to [4 row tiles][128 k steps]
    [hi|lo][64 rows][64 k] with the TMA 128B swizzle applied (16 B chunk c of row r stored at chunk c ^ (r & 7))."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    col = torch.arange(64, device=w.device)[None, :] ^ ((torch.arange(64, device=w.device)[:, None] & 7) * 8)

    def tiles(v):
        return v.reshape(4, 64, 128, 64).permute(0, 2, 1, 3).gather(-1, col.expand(4, 128, 64, 64))
    return torch.stack([tiles(hi), tiles(lo)], dim=2).contiguous()


def _u1_launch(u, x, out):
    return u["ext"].u1r_launch(0, u["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], _U1_SPLITS[x.shape[0]],
                               u["zc"].data_ptr(), torch.cuda.current_stream().cuda_stream, 0)


def _u1_bg_build(box):
    try:
        box["ext"] = _u1_build()
    except Exception as e:
        box["err"] = repr(e)


def prepare(weights):
    t0 = _u1_time.perf_counter()
    box = {}
    th = _u1_threading.Thread(target=_u1_bg_build, args=(box,), daemon=True)
    th.start()
    try:
        state = _u1_parent_prepare(weights)
    finally:
        th.join(timeout=max(1.0, 260.0 - (_u1_time.perf_counter() - t0)))
        if th.is_alive():
            box.pop("ext", None)
            box["err"] = "build timed out"
    u = {"ok": False}
    try:
        w = weights.get("router")
        if "ext" not in box:
            raise RuntimeError(f"build failed: {box.get('err', '?')[:300]}")
        if (w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda
                or torch.cuda.get_device_capability(w.device) != (9, 0)
                or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
            raise RuntimeError("unsupported router weights / device")
        u = {"ok": False, "ext": box["ext"], "wp": _u1_pack(w.contiguous()),
             "zc": torch.zeros(4, dtype=torch.int32, device=w.device)}
        g = torch.Generator(device=w.device)
        g.manual_seed(4321)
        ref_ok = True
        for m in (256, 256):
            x = torch.randn(m, 8192, device=w.device, generator=g).to(torch.bfloat16)
            out = torch.empty((m, 256), dtype=torch.float32, device=w.device)
            rc = _u1_launch(u, x, out)
            if rc:
                raise RuntimeError(f"launch rc {rc}")
            ref = x.double() @ w.double().T
            err = ((out.double() - ref).norm() / ref.norm()).item()
            ref_ok = ref_ok and bool(torch.isfinite(out).all().item()) and err < 2e-5
        torch.cuda.synchronize(w.device)
        u["ok"] = ref_ok
        if not ref_ok:
            print(f"[u1] router self-check failed (rel err {err:.3e}) -> parent route", file=sys.stderr)
    except Exception as e:
        u = {"ok": False}
        print(f"[u1] router m=256 route dropped: {e}", file=sys.stderr)
    state["u1"] = _kshare_modules(u)
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    u = state.get("u1")
    if (u is not None and u.get("ok") and cfg["layer"] == "router" and cfg["n"] == 256 and x.ndim == 2
            and x.shape[0] in _U1_SPLITS and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
        if _u1_launch(u, x, out) == 0:
            return out
    return _u1_parent_kernel(data, state)


import hashlib as _u2_hashlib
import threading as _u2_threading
import time as _u2_time

_U2_WG_ASM_CACHE = {}


def _u2_wgmma_fn(n):
    """C++ helper issuing one wgmma.m64n{n}k16 (FP32 accumulate, both operands from smem descriptors)."""
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return (f"__device__ __forceinline__ void u2_wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{\n"
            f"  asm volatile(\"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n\"\n"
            f"               : {outs}\n"
            f"               : \"l\"(da), \"l\"(db));\n}}\n")


_U2_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t u2_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void u2_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void u2_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void u2_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void u2_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nU2W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra U2W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void u2_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void u2_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
@@WGMMA@@
template <int BN> __device__ __forceinline__ void u2_mma(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void u2_mma<32>(float* d, uint64_t da, uint64_t db) { u2_wgmma_n32(d, da, db); }
template <> __device__ __forceinline__ void u2_mma<64>(float* d, uint64_t da, uint64_t db) { u2_wgmma_n64(d, da, db); }
template <> __device__ __forceinline__ void u2_mma<128>(float* d, uint64_t da, uint64_t db) { u2_wgmma_n128(d, da, db); }

// out[M, 256] (FP32) += partial of x[M, 8192] @ (hi + lo)^T. CTA = NWG consumer warpgroups (64 W rows each, BN tokens)
// + producer warp + helper warp (clears this CTA's slice of out, grid counter, releases the adds).
template <int NWG, int BN, int QS, int RED, int PK>
__global__ void __launch_bounds__(NWG * 128 + 64, 1) u2_kernel(const __grid_constant__ CUtensorMap mapW,
    const __grid_constant__ CUtensorMap mapX, const char* __restrict__ wp, float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
  constexpr int BM = 64 * NWG, NRT = 256 / BM, NA = BN / 2;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char u2_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(u2_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x % NRT, tt = (blockIdx.x / NRT) % ntt, sp = (blockIdx.x / NRT) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u2_mbar_init(fullb + 8 * i, 1); u2_mbar_init(emptyb + 8 * i, NWG); }
    u2_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4 * NWG + 1) {   // helper
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(64);
      }
      u2_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4 * NWG) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) u2_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        u2_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        if (PK) {   // tile-contiguous pre-swizzled [rt][kb][hi | lo] (NWG == 1): one 16 KB bulk copy
          u2_bulk(st, wp + ((size_t)rt * 128 + kb) * (size_t)W_BYTES, W_BYTES, fb);
        } else {
          u2_tma2d(st, &mapW, fb, kb * 64, rt * BM);
          u2_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        }
        u2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroups
  const int wg = warp >> 2, ctid = tid & 127;
  float d[NA];
#pragma unroll
  for (int e = 0; e < NA; ++e) d[e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    u2_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST + wg * 8192, b = sbase + s * ST + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      u2_mma<BN>(d, u2_desc(a + 32 * k16), u2_desc(b + 32 * k16));
      u2_mma<BN>(d, u2_desc(a + BM * 128 + 32 * k16), u2_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && ctid == 0) u2_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int e = 0; e < NA; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
  if (NWG > 1) asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");   // every WG's wgmmas are done
  // partial tile -> shared memory [token][row], then 16 B adds
  constexpr int TP = BM + 4;
  float* T = reinterpret_cast<float*>(u2_smem + (sbase - sraw));
  const int rl = wg * 64 + ((ctid >> 5) * 16) + ((ctid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < BN / 16; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (ctid & 3) * 2;
      T[cl * TP + rl] = d[8 * j + 4 * h]; T[cl * TP + rl + 8] = d[8 * j + 4 * h + 2];
      T[(cl + 1) * TP + rl] = d[8 * j + 4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[8 * j + 4 * h + 3];
    }
  if (RED == 1) {   // bulk reduce-add (async proxy) of 256 B token-row chunks straight from shared memory
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");
    u2_mbar_wait(zbar, 0);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    for (int idx = tid; idx < BN * NWG; idx += NWG * 128) {
      const int tk = idx / NWG, part = idx % NWG;
      const int c = tt * BN + tk;
      if (c < M) {
        const uint32_t src = sbase + (uint32_t)((tk * TP + part * 64) * 4);
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                     :: "l"(out + (size_t)c * 256 + rt * BM + part * 64), "r"(src) : "memory");
      }
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    return;
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");
  u2_mbar_wait(zbar, 0);
  constexpr int Q = BM / 4;
  for (int idx = tid; idx < BN * Q; idx += NWG * 128) {
    const int tk = idx / Q, qd = idx % Q;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 u2_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "u2: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap u2_map(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows}; cuuint32_t estr[2] = {1, 1};
  CUresult r = u2_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "u2: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int NWG, int BN, int QS, int RED, int PK>
static void u2_launch(at::Tensor& Wc, at::Tensor& Wp, at::Tensor& x, at::Tensor& out, int S, int* zc) {
  static_assert(!PK || NWG == 1, "packed W: one warpgroup");
  TORCH_CHECK(!PK || (Wp.numel() == 256 * 16384 && Wp.is_contiguous()), "u2: packed W missing");
  const int M = x.size(0);
  const int ntt = (M + BN - 1) / BN;
  const int grid = (256 / (64 * NWG)) * ntt * S;
  static int nsm = 0;
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm && S >= 1 && S <= 128, "u2: grid ", grid, " exceeds the SM count ", nsm);
  const CUtensorMap mw = u2_map(Wc.data_ptr(), 256, 16384, 64 * NWG), mx = u2_map(x.data_ptr(), M, 8192, BN);
  constexpr int ST = 2 * 64 * NWG * 128 + BN * 128;
  const int smem = 1024 + QS * ST + 8 * (2 * QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(u2_kernel<NWG, BN, QS, RED, PK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  u2_kernel<NWG, BN, QS, RED, PK><<<grid, NWG * 128 + 64, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, (const char*)Wp.data_ptr(), out.data_ptr<float>(), M, S, ntt, zc);
  C10_CUDA_CHECK(cudaGetLastError());
}
void u2rk(at::Tensor Wc, at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor zc, int64_t cfg, int64_t S, int64_t slot) {
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && x.size(0) >= 1 && x.size(0) <= 256, "u2: shape");
  TORCH_CHECK(slot >= 0 && slot < zc.numel(), "u2: slot");
  int* z = zc.data_ptr<int>() + (int)slot;
  switch (cfg) {
@@DISPATCH@@
    default: TORCH_CHECK(false, "u2: bad cfg ", cfg);
  }
}
"""

_U2_CFGS = {
    0: (1, 64, 6, 0, 1),
}


def _u2_pack(wc):
    """router_cat [256, 16384] -> tile-contiguous [rt 4][kb 128][hi, lo][64 rows][64 cols] with the 128B swizzle the TMA
    would apply (16 B chunk c of row r stored at chunk c ^ (r % 8)): a pure permutation of the same BF16 values."""
    t = wc.view(4, 64, 2, 128, 8, 8).permute(0, 3, 2, 1, 4, 5)
    r = torch.arange(64, device=wc.device).view(64, 1)
    p = torch.arange(8, device=wc.device).view(1, 8)
    src = (p ^ (r % 8)).view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
    return torch.gather(t, 4, src).contiguous().view(256, 16384)


def _u2_source():
    disp = "\n".join(f"    case {i}: u2_launch<{a}, {b}, {c}, {r}, {p}>(Wc, Wp, x, out, (int)S, z); break;"
                     for i, (a, b, c, r, p) in _U2_CFGS.items())
    return (_U2_SRC.replace("@@WGMMA@@", _u2_wgmma_fn(32) + _u2_wgmma_fn(64) + _u2_wgmma_fn(128))
            .replace("@@DISPATCH@@", disp))


_U2_EXT = None


def _u2_ext(cap=None):
    global _U2_EXT
    if _U2_EXT is None:
        src = _u2_source()
        name = "u2rk_" + _u2_hashlib.sha256(src.encode()).hexdigest()[:16]
        major, minor = cap if cap is not None else torch.cuda.get_device_capability()
        _U2_EXT = load_inline(name, "#include <torch/extension.h>\nvoid u2rk(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t);\n",
                              cuda_sources=src, functions=["u2rk"], no_implicit_headers=True, verbose=False,
                              extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a"])
    return _U2_EXT


_U2_ROUTES = {("router", 128): (0, 16)}

_u2_parent_prepare = prepare
_u2_parent_kernel = kernel_fn
_U2_PREPARE_BUDGET_S = 285.0


def _u2_build(cap, box):
    try:
        _u2_ext(cap)
    except Exception as e:
        box["err"] = e


def _u2_launch(state, x, cfg, s, slot):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    _u2_ext().u2rk(state["router_cat"], state["u2"]["wp"], x, out, state["u2"]["zc"], cfg, s, slot)
    return out


def _u2_selfcheck(state, w, m, cfg, s, slot):
    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(4321)
    w64 = w.double()
    for trial in range(3):
        x = torch.randn((m, w.shape[1]), device=dev, generator=g).to(torch.bfloat16)
        if trial == 2:
            x = torch.zeros((m, w.shape[1]), device=dev, dtype=torch.bfloat16)
            idx = torch.randint(0, w.shape[1], (m,), device=dev, generator=g)
            x[torch.arange(m, device=dev), idx] = 2.0
        out = _u2_launch(state, x, cfg, s, slot)
        ref = x.double() @ w64.t()
        torch.cuda.synchronize()
        if out.shape != ref.shape or out.dtype != torch.float32 or not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        if not err <= 5e-5:
            return False
    return True


def prepare(weights):
    t_start = _u2_time.perf_counter()
    box, th = {}, None
    try:
        cap = torch.cuda.get_device_capability()
        if cap[0] == 9 and _U2_EXT is None:
            th = _u2_threading.Thread(target=_u2_build, args=(cap, box), name="u2_build", daemon=True)
            th.start()
    except Exception as e:
        box["err"] = e
    state = _u2_parent_prepare(weights)
    if th is not None:
        th.join(timeout=max(1.0, _U2_PREPARE_BUDGET_S - (_u2_time.perf_counter() - t_start)))
    u = {"routes": {}}
    try:
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError("not sm_90")
        if th is not None and th.is_alive():
            raise RuntimeError("u2 build still running")
        if "err" in box:
            raise RuntimeError(f"u2 build failed: {type(box['err']).__name__}: {str(box['err'])[:160]}")
        wc = state.get("router_cat") if isinstance(state, dict) else None
        w = weights.get("router")
        if wc is None or w is None or tuple(wc.shape) != (256, 16384) or wc.dtype != torch.bfloat16 or tuple(w.shape) != (256, 8192):
            raise RuntimeError("no router_cat")
        nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
        _u2_ext()
        u["wp"] = _u2_pack(wc)
        u["zc"] = torch.zeros(max(8, len(_U2_ROUTES)), dtype=torch.int32, device=w.device)
        state["u2"] = u
        for slot, ((layer, m), (cfg, s)) in enumerate(_U2_ROUTES.items()):
            nwg, bn = _U2_CFGS[cfg][:2]
            if (256 // (64 * nwg)) * ((m + bn - 1) // bn) * s > nsm:
                continue
            ok = False
            try:
                ok = _u2_selfcheck(state, w.float(), m, cfg, s, slot)
            except Exception as e:
                print(f"[okc] u2: route {layer} m={m} failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            if ok:
                u["routes"][(layer, m)] = (cfg, s, slot)
            else:
                print(f"[okc] u2: route {layer} m={m} off", file=sys.stderr)
    except Exception as e:
        print(f"[okc] u2: off: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        u = {"routes": {}}
    state["u2"] = u
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    u = state.get("u2") if isinstance(state, dict) else None
    if u is not None and u["routes"] and x.dim() == 2:
        route = u["routes"].get((cfg["layer"], x.shape[0]))
        if (route is not None and cfg["n"] == 256 and x.shape[1] == 8192 and x.dtype == torch.bfloat16
                and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0):
            _k_ctx_bind(x)
            return _u2_launch(state, x, route[0], route[1], route[2])
    return _u2_parent_kernel(data, state)


# ==== U4 section (OKC round 5, public-code mining): router m=16 -> Nathen Fernandes's routertail_small kernel ====
# The CUDA kernel (_U4_RT_CUDA), its host launcher and the weight packing (_u4_pack) are copied unchanged from
# https://github.com/NathenFernandes/muse-bf16-proj (v18 submission.py: rt__CUDA, rt__CPP, rt__pack,
# rt_run_routertail_candidate), MIT License, Copyright (c) 2026 Nathen Fernandes; the license text is in the third-party
# notice at the top of this file. Route: FP32 router weights as a BF16 hi + lo pair (exact split, FP32 accumulation, as
# SGLang does above 8 tokens), mma.m16n8k16, 16-CTA clusters split K, partials reduced over DSMEM (no global atomics,
# no workspace). Paired A/B vs Q1's rr_small route, judge image (H200 NVL), router m=16: see tracks/U4/LOG.md.
# Only (router, m=16) is intercepted; every other shape, and any failure here, goes to the parent stack.
import hashlib as _u4_hashlib
import threading as _u4_threading

_u4_parent_prepare = prepare
_u4_parent_kernel = kernel_fn

_U4_ROUTES = {("router", 16)}
_U4_RT_CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\n'
_U4_RT_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define RD __device__ __forceinline__
RD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void routertail_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }
RD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void routertail_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD float4 routertail_pull(uint32_t d) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;
}
RD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }
RD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }
RD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");
}

template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    routertail_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }

}

template<int MT,int S,int WK>
int routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto fn=routertail_small_kernel<MT,S,WK>;
  constexpr int bytes=(S*1/4+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {
#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}
RSM(8,8) RSM(16,8) RSM(16,4)
return -99;
}

"""


def _u4_pack(w, s=16, wk=8):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


def _u4_build(box):
    try:
        digest = _u4_hashlib.sha256((_U4_RT_CPP + _U4_RT_CUDA).encode()).hexdigest()[:16]
        box["ext"] = load_inline("u4_routertail_" + digest, _U4_RT_CPP, cuda_sources=_U4_RT_CUDA,
                                 functions=["routertail_small"],
                                 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box["err"] = repr(e)[:300]


def _u4_launch(ext, packed, x, out):
    return ext.routertail_small(packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], 16, 8,
                                torch.cuda.current_stream(x.device).cuda_stream, 0)


def _u4_selfcheck(ext, packed, w):
    """Random x plus power-of-two probe rows vs an FP64 product; any doubt -> route dropped."""
    g = torch.Generator(device=w.device)
    g.manual_seed(1234)
    for m in (16,):
        x = torch.randn((m, 8192), device=w.device, dtype=torch.float32, generator=g).to(torch.bfloat16)
        x[3].zero_()
        x[3, 4321] = 2.0 ** -3
        x[11].zero_()
        x[11, 77] = 2.0 ** 5
        out = torch.full((m, 256), float("nan"), device=w.device, dtype=torch.float32)
        if _u4_launch(ext, packed, x, out):
            return False
        torch.cuda.synchronize(w.device)
        ref = x.double() @ w.double().t()
        err = ((out.double() - ref).norm() / ref.norm().clamp_min(1e-300)).item()
        rows = ((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-300))
        if not (err <= 2e-5 and bool(torch.isfinite(out).all()) and rows.max().item() <= 1e-4):
            return False
        for r in (3, 11):
            if ((out[r].double() - ref[r]).norm() / ref[r].norm().clamp_min(1e-300)).item() > 1e-5:
                return False
    return True


def prepare(weights):
    box = {}
    w = weights.get("router")
    usable = (w is not None and w.is_cuda and w.dtype == torch.float32 and tuple(w.shape) == (256, 8192)
              and torch.cuda.get_device_capability(w.device) == (9, 0))
    th = _u4_threading.Thread(target=_u4_build, args=(box,), daemon=True) if usable else None
    if th is not None:
        th.start()
    state = _u4_parent_prepare(weights)
    st = {"ok": False}
    if th is not None:
        th.join(timeout=60.0)
        if not th.is_alive() and "ext" in box:
            try:
                packed = _u4_pack(w.contiguous())
                if _u4_selfcheck(box["ext"], packed, w):
                    st = {"ok": True, "ext": box["ext"], "packed": packed}
                else:
                    print("[u4] router m=16 self-check failed -> parent route", file=sys.stderr)
            except Exception as e:
                print(f"[u4] router m=16 setup failed -> parent route: {repr(e)[:300]}", file=sys.stderr)
        else:
            print(f"[u4] build failed -> parent route: {box.get('err')}", file=sys.stderr)
    torch.cuda.synchronize()
    state["u4"] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get("u4")
    if (st is not None and st.get("ok") and x.ndim == 2 and (cfg["layer"], x.shape[0]) in _U4_ROUTES
            and cfg["n"] == 256 and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == st["packed"].device):
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
        if _u4_launch(st["ext"], st["packed"], x, out) == 0:
            return out
    return _u4_parent_kernel(data, state)


import hashlib as _x4_hashlib
import time as _x4_time

_X4_WSPLIT = 4
_X4_BUILD_BUDGET_S = 240.0
_X4_ROUTES = {('pooler', 32): 0}
_x4_parent_prepare = prepare
_x4_parent_kernel = kernel_fn


def _x4_cfgs():
    by_name = {c[0]: c for c in SK2_CONFIGS}
    return [by_name.get(SK2_PICK.get(('pooler', 32)))]


def _x4_source():
    lines = []
    for ci, cfg in enumerate(_x4_cfgs()):
        if cfg is None:
            return None
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        if CL != 1 or layer == 'router':
            return None
        _, nstage = _sk2_geom(cfg, 32)
        nacc = 1 if (nstage >= 4 and NT == 4) else NACC
        lines.append(f"if (cfg == {ci} && tokr == 32) {{ launch_sk2<2, 32, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, "
                     f"{nacc}, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
    src = SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))
    n = _X4_WSPLIT
    a0 = "    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n"
    b0 = (f"    for (int q = 0; q < {n}; ++q) bulk_g2s(sbase + XBY + q * (WBY / {n}), wsrc + (size_t)gs0 * wstride + q * (WBY / {n}), "
          f"WBY / {n}, full0);\n")
    a1 = "        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n"
    b1 = (f"        for (int q = 0; q < {n}; ++q) bulk_g2s(s0 + XBY + q * (WBY / {n}), wsrc + (size_t)(gs0 + st) * wstride + "
          f"q * (WBY / {n}), WBY / {n}, full0 + 8 * slot);\n")
    if src.count(a0) != 1 or src.count(a1) != 1:
        return None
    src = src.replace(a0, b0).replace(a1, b1)
    src = src.replace("  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n",
                      f"  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  static_assert(WBY % (16 * {n}) == 0, \"x4 wsplit\");\n", 1)
    return CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", "") + MAP_SRC + src


def _x4_build():
    src = _x4_source()
    if src is None:
        raise RuntimeError('x4: sk2 source or configs changed')
    cpp = ('#include <torch/extension.h>\n' + next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2(')) + '\n'
           + next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l))
    return load_inline('x4sk2_' + _x4_hashlib.sha256(src.encode()).hexdigest()[:16], cpp, cuda_sources=src, functions=['sk2'],
                       no_implicit_headers=True, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       verbose=False)


def _x4_plan(state, layer):
    if layer == 'pooler':
        ent = state.get('sk2', {}).get(SK2_PICK.get(('pooler', 32)))
        if ent is None:
            return None
        ci, stream, tab, pmax, b4, n_rows = ent
        return dict(w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows)
    c = state.get('u32')
    if c is None:
        return None
    return dict(w=c['w'], tab=c['tab'], pmax=c['pmax'], b4=c['b4'], n=_U_CFG[2])


def _x4_launch(ext, ci, p, x, n, k, dummy):
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    ext.sk2(p['w'], x, out, p['tab'], p['pmax'], p['b4'], x.shape[0], n, k, ci, 32, 0, dummy)
    return out


def prepare(weights):
    t0 = _x4_time.perf_counter()
    box = {}

    def _bg():
        try:
            box['ext'] = _x4_build()
        except Exception as e:
            box['err'] = str(e)[:300]
    th = None
    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
        th = threading.Thread(target=_bg, daemon=True)
        th.start()
    state = _x4_parent_prepare(weights)
    st = {'plans': {}}
    if th is not None:
        th.join(max(1.0, _X4_BUILD_BUDGET_S - (_x4_time.perf_counter() - t0)))
    ext = box.get('ext') if (th is not None and not th.is_alive()) else None
    if 'err' in box:
        print(f"[x4] build failed, routes dropped: {box['err']}", file=sys.stderr)
    if ext is not None:
        for (layer, m), ci in _X4_ROUTES.items():
            try:
                p = _x4_plan(state, layer)
                w = weights.get(layer)
                if p is None or w is None or p['n'] != w.shape[0]:
                    continue
                k = w.shape[1]
                ok = True
                for seed in (1, 2):
                    g = torch.Generator(device=w.device).manual_seed(4100 + seed)
                    x = (torch.randn((m, k), device=w.device, generator=g) * (0.5 * seed)).to(torch.bfloat16)
                    data = {'x': x, 'config': {'m': m, 'n': w.shape[0], 'k': k, 'layer': layer}}
                    ref = _x4_parent_kernel(data, state)
                    got = _x4_launch(ext, ci, p, x, w.shape[0], k, state['dummy'])
                    torch.cuda.synchronize()
                    ok = ok and ref.shape == got.shape and torch.equal(ref, got)
                if ok:
                    st['plans'][(layer, m)] = dict(p, ci=ci, ext=ext)
                else:
                    print(f'[x4] {layer} m={m}: output differs from the parent route -> parent route', file=sys.stderr)
            except Exception as e:
                print(f'[x4] {layer} m={m}: check error {str(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    state['x4'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    p = state.get('x4', {}).get('plans', {}).get((cfg['layer'], x.shape[0])) if x.ndim == 2 else None
    if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and x.data_ptr() % 128 == 0 and x.shape[1] == cfg['k'] and x.device == p['w'].device):
        _k_ctx_bind(x)
        return _x4_launch(p['ext'], p['ci'], p, x, cfg['n'], cfg['k'], state['dummy'])
    return _x4_parent_kernel(data, state)


# ==== X5 section (OKC round 7, track X5): cps stream-GEMV routes with the outer K-unit loop unrolled x2 ====
# No new kernel and no new weight layout: the T4 section's cps template (Nathen Fernandes MIT / vjeux Apache-2.0 code,
# unchanged otherwise) with its outer K-unit loop `#pragma unroll 1` -> `#pragma unroll 2`, built as a separate extension
# (name hashed by source), launched on the SAME prepared stream / escape tables as the T4 plans (reused, not repacked),
# and checked in prepare() to be BITWISE identical to the T4 route on random + power-of-two probe inputs (any mismatch,
# failed or late build, or a T4 plan running its BF16 twin -> the shape stays with the parent).
# Shapes: pooler m=8, pooler m=16, unpooler m=16, o m=16. bench.py paired A/B vs Q2, 100 reps, 2 passes x both directions
# (judge image, H200 NVL; tracks/X5/LOG.md): pooler8 -0.18..-0.20, pooler16 -0.14..-0.15, unpooler16 -0.13..-0.18,
# o16 -0.07..-0.13 us; controls (o8, pooler1, qkv8) within +-0.03. Every other shape goes to the parent.
import hashlib as _x5_hashlib
import threading as _x5_threading
import time as _x5_time

_x5_parent_prepare = prepare
_x5_parent_kernel = kernel_fn

_X5_CPS_ROUTES = (('pooler', 8), ('pooler', 16), ('unpooler', 16), ('o', 16))
_X5_CPS_UL = "#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {"
_X5_BUILD_BUDGET_S = 250.0
_X5_FLAGS = ['-O3', '-gencode=arch=compute_90a,code=sm_90a']


def _x5_cps_source(insts, depth):
    t = _NDD_CPSSM_CUDA_TEMPLATE
    if t.count(_X5_CPS_UL) != 1:
        raise RuntimeError('cps template: unroll anchor not found')
    t = t.replace(_X5_CPS_UL, _X5_CPS_UL.replace('unroll 1', 'unroll 2'))
    cases = []
    for i, inst in enumerate(insts):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return dd_cap2_b_cpssm_launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    return t.replace('@@CASES@@', '\n'.join(cases))


def _x5_build_one(box, key, source):
    try:
        name = 'x5cps_' + _x5_hashlib.sha256(source.encode()).hexdigest()[:16]
        box[key] = load_inline(name, _NDD_CPSSM_CPP, cuda_sources=source, functions=['dd_cap2_b_cpssm_launch'],
                               extra_cuda_cflags=_X5_FLAGS, no_implicit_headers=True,
                               with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box['err'] = box.get('err', '') + f' {key}: {repr(e)[:200]}'


def _x5_probe_inputs(m, k, dev, seed):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
    x[1].zero_()
    x[1, 4321 % k] = 2.0 ** -3
    x[m - 2].zero_()
    x[m - 2, 77] = 2.0 ** 5
    return x


def prepare(weights):
    t0 = _x5_time.perf_counter()
    box, ths, plan_cps = {}, [], {}
    try:
        if torch.cuda.get_device_capability()[0] != 9:
            raise RuntimeError('not sm_90')
        usable = {k: v for k, v in _t4_usable(weights).items() if k in _X5_CPS_ROUTES}
        for key, (fi, cfg, depth) in usable.items():
            plan_cps.setdefault(depth, []).append(fi)
        for depth, insts in plan_cps.items():
            ths.append(_x5_threading.Thread(target=_x5_build_one, daemon=True,
                                            args=(box, depth, _x5_cps_source(insts, depth))))
        for th in ths:
            th.start()
    except Exception as e:
        print(f'[x5] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        ths, plan_cps = [], {}
    state = _x5_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _X5_BUILD_BUDGET_S - (_x5_time.perf_counter() - t0)))
    if any(th.is_alive() for th in ths):
        print('[x5] builds still running at the budget -> section off', file=sys.stderr)
        box = {}
    if box.get('err'):
        print(f'[x5] build errors (routes dropped):{box["err"][:400]}', file=sys.stderr)
    st = {'cps': {}}
    try:
        st = _x5_setup(weights, state, box, plan_cps)
    except Exception as e:
        print(f'[x5] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        st = {'cps': {}}
    torch.cuda.synchronize()
    state['x5'] = _kshare_modules(st)
    return state


def _x5_setup(weights, state, box, plan_cps):
    st = {'cps': {}}
    t4 = (state.get('t4') or {}).get('plans', {})
    usable = _t4_usable(weights)
    t4_lists = {}
    for fi, cfg, depth in usable.values():
        lst = t4_lists.setdefault(depth, [])
        for i in (fi, _NDD_dd_cap2_b_cpssm_bf16_twin(fi)):
            if i is not None and i not in lst:
                lst.append(i)
    for key in _X5_CPS_ROUTES:
        sp = t4.get(key)
        if sp is None or key not in usable:
            continue
        fi, cfg, depth = usable[key]
        ext = box.get(depth)
        lst = t4_lists.get(depth, [])
        if (ext is None or not (0 <= sp['inst_id'] < len(lst)) or lst[sp['inst_id']] != fi
                or fi not in plan_cps.get(depth, [])):
            continue
        mine = dict(sp, ext=ext, inst_id=plan_cps[depth].index(fi))
        layer, m = key
        n, k = sp['rows'], _NDD_CPSSM_LAYER_K[layer]
        ok = True
        for seed in (101, 202, 303):
            x = _x5_probe_inputs(m, k, weights[layer].device, seed)
            a = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device=x.device)
            b = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device=x.device)
            if (_NDD_dd_cap2_b_cpssm_launch_raw(sp['ext'], sp['inst_id'], sp, x, a, n, sp['cfg'])
                    or _NDD_dd_cap2_b_cpssm_launch_raw(ext, mine['inst_id'], mine, x, b, n, mine['cfg'])):
                ok = False
                break
            torch.cuda.synchronize()
            if not (torch.equal(a, b) and bool(torch.isfinite(b.float()).all())):
                ok = False
                break
        if ok:
            st['cps'][key] = mine
        else:
            print(f'[x5] cps {key}: not bitwise equal to the T4 route -> parent', file=sys.stderr)
    return st


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('x5') if isinstance(state, dict) else None
    if st is not None and x.ndim == 2:
        sp = st['cps'].get((cfg['layer'], x.shape[0]))
        if (sp is not None and cfg['n'] == sp['rows'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.shape[1] == _NDD_CPSSM_LAYER_K[cfg['layer']]
                and x.device == sp['wp'].device):
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], cfg['n']), dtype=torch.bfloat16, device=x.device)
            if _NDD_dd_cap2_b_cpssm_launch_raw(sp['ext'], sp['inst_id'], sp, x, out, cfg['n'], sp['cfg']) == 0:
                return out
    return _x5_parent_kernel(data, state)


_y8_q3_exponent_window = _exponent_window
_y8_q3_cps_stream = _NDD_dd_cap2_b_cpssm_stream
Y8_ON = True
Y8_GROUP_MAX = 64
Y8_BASE_SPAN = 3
Y8_RELAX_INEXACT = False


def _y8_groups(e71):
    """[G, -1] view of the exponent field: 8-row groups ([n, k] matrices) or 8-row tiles (sk2 tile-units [T, U, 32, 16])."""
    if e71.dim() == 2:
        n = e71.shape[0]
        return e71.reshape(n // 8, -1) if n % 8 == 0 else None
    return e71.reshape(e71.shape[0], -1)


def _exponent_window(e71):
    base, off = _y8_q3_exponent_window(e71)
    if not Y8_ON:
        return base, off
    try:
        g = _y8_groups(e71)
        if g is None:
            return base, off

        def score(b):
            esc = (g < b) | (g > b + EXPONENT_WINDOW - 1)
            return int(esc.sum(1).max()), int(esc.sum())

        def far(b):
            return int((((g > 0) & (g < b - 8)) | (g > b + EXPONENT_WINDOW - 1 + 8)).sum())
        g0, t0 = score(base)
        if g0 <= Y8_GROUP_MAX:
            return base, off
        cap = g.numel() // MAX_ESCAPE_DENOMINATOR
        f0 = far(base)
        best = (g0, t0, base)
        for b in range(max(0, base - 2), min(EXPONENT_VALUES - EXPONENT_WINDOW, base + 2) + 1):
            if b == base:
                continue
            gb, tb = score(b)
            if tb <= cap and (gb, tb) < best[:2] and far(b) <= f0:
                best = (gb, tb, b)
        if best[2] != base and 2 * best[0] <= g0:
            print(f"[y8] window base {base} -> {best[2]} (worst 8-row group {g0} -> {best[0]} escapes, total {t0} -> "
                  f"{best[1]})", file=sys.stderr)
            return best[2], (e71 - best[2]).clamp(0, EXPONENT_WINDOW - 1)
    except Exception as e:
        print(f"[y8] window search failed ({repr(e)[:120]}): keeping base {base}", file=sys.stderr)
    return base, off


def _y8_delta_ok(wdec, delta, wtrue):
    """Q3's exactness test (wdec + delta == wtrue in FP32 for every escape), kept by default. With Y8_RELAX_INEXACT the
    pack is also kept when some correction only rounds (the kernels form it from the stored original weight; error
    <= 2^-24 |wdec|, but that column's one-hot outputs are then not bitwise exact); non-finite values are always refused."""
    exact = (wdec + delta) == wtrue
    if bool(exact.all()):
        return True
    ok = Y8_ON and Y8_RELAX_INEXACT and bool(torch.isfinite(wtrue).all()) and bool(torch.isfinite(delta).all())
    if ok:
        print(f"[y8] pack kept with {int((~exact).sum())} FP32-rounded escape correction(s) (weights > 2^16 below or "
              f"above the window)", file=sys.stderr)
    return ok


def sk2_compress(w):
    """= the sk2_compress above (lossless 12-bit B-fragment tile-units + escapes) with the Y8 window; if that pack fails
    (exactness), Q3's own window."""
    r = _y8_sk2_compress(w, _exponent_window)
    if r is None and Y8_ON:
        r = _y8_sk2_compress(w, _y8_q3_exponent_window)
    return r


def _y8_sk2_compress(w, window):
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = bits >> 8
    low = bits & 0xFF
    e71 = hi & 0x7F
    sign = hi >> 7
    base, o = window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    delta = wtrue - wdec
    if not _y8_delta_ok(wdec, delta, wtrue):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


def cg_compress(w, rows_per_cta):
    """= the cg_compress above (row-major 12-bit planes for cgemv) with the Y8 window; if that pack fails (exactness),
    Q3's own window."""
    r = _y8_cg_compress(w, rows_per_cta, _exponent_window)
    if r is None and Y8_ON:
        r = _y8_cg_compress(w, rows_per_cta, _y8_q3_exponent_window)
    return r


def _y8_cg_compress(w, rows_per_cta, window):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not _y8_delta_ok(dec, delta, wtrue):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
    return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


def _y8_cps_bytes(v, base):
    """= _NDD_dd_cap2_b_cpssm_c12_bytes with the window base given instead of picked from the histogram."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor((0, 8, 16, 24, 4, 12, 20, 28), device=dev).long()
    pos = torch.tensor((7, 15, 23, 31, 11, 19, 27, 3), device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _NDD_cpstage___to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)


def _y8_cps_retry(pk, rt, wr, wk, ku, s):
    if pk is None or pk.get('fmt') != 1 or pk.get('esc') is None:
        return None
    R, C, B = pk['data'].shape
    if B != 1536 or _NDD_dd_cap2_b_cpssm_geometry(R, C, rt, wr, wk, ku, s) is None or R % rt or C % ku:
        return None
    base0 = int(pk['t01']) & 0xFF
    v = _NDD_dd_cap2_b_cpssm_c12_unpack(pk['data'], base0, tuple(pk['esc'][:5]))
    eh = (v >> 8) & 127
    cands = []
    for b in range(max(0, base0 - Y8_BASE_SPAN), min(120, base0 + Y8_BASE_SPAN) + 1):
        if b == base0:
            continue
        cnt = ((eh < b) | (eh > b + 7)).view(R // rt, rt, C // ku, ku, 1024).sum(dim=(1, 3, 4))
        if int(cnt.max()) <= _NDD_CPSSM_ESC_CAP:
            cands.append((int(cnt.sum()), b))
    for tot, b in sorted(cands):
        data, base, esc = _y8_cps_bytes(v, b)
        if not torch.equal(_NDD_dd_cap2_b_cpssm_c12_unpack(data, base, esc), v):
            continue
        pk2 = {'data': data, 't01': _NDD_dd_cap2_b_cpssm_table(base), 'u01': 0,
               'esc': tuple(esc) + (torch.zeros_like(esc[0]),), 'fmt': 1, 'n_esc': int(esc[0].numel())}
        sp = _y8_q3_cps_stream(pk2, rt, wr, wk, ku, s)
        if sp is not None:
            sp = dict(sp, y8_retry=b)
            print(f"[y8] cps rows {16 * R} geometry {(rt, wr, wk, ku, s)}: escape lists overflow at base {base0}; "
                  f"base {b} fits ({tot} escapes, max {sp['max_esc']}/{_NDD_CPSSM_ESC_CAP} per warp)", file=sys.stderr)
            return sp
    return None


def _NDD_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s):
    sp = _y8_q3_cps_stream(pk, rt, wr, wk, ku, s)
    if sp is not None or not Y8_ON:
        return sp
    try:
        return _y8_cps_retry(pk, rt, wr, wk, ku, s)
    except Exception as e:
        print(f"[y8] cps retry failed: {repr(e)[:200]}", file=sys.stderr)
        return None


_y8w_parent_prepare = prepare
_y8w_parent_kernel = kernel_fn
Y8_PMAX_SK2 = 64
Y8_PMAX_CG = 32
Y8_CPS_WARN = 16
Y8_WATCH_REPS = 30
Y8_WATCH_MARGIN = 0.97
_Y8_WATCH_M = (1, 8, 16, 32)
_Y8_WATCH_LAYERS = ('qkv_gate', 'o', 'pooler', 'unpooler')


def _y8_bucket(m):
    return 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 0


def _y8_armed(state):
    why = []
    for name, ent in (state.get('sk2') or {}).items():
        if isinstance(ent, tuple) and len(ent) == 6 and ent[3] > Y8_PMAX_SK2:
            why.append(f'sk2 {name} pmax {ent[3]}')
    u = state.get('u32')
    if isinstance(u, dict) and u.get('pmax', 0) > Y8_PMAX_SK2:
        why.append(f"u32 pmax {u['pmax']}")
    for layer, c in (state.get('cg') or {}).items():
        if isinstance(c, dict) and c.get('pmax', 0) > Y8_PMAX_CG:
            why.append(f"cg {layer} pmax {c['pmax']}")
    for key, sp in ((state.get('t4') or {}).get('plans') or {}).items():
        if _y8_cps_heavy(sp):
            why.append(f"cps {key} base {sp.get('y8_retry', 'argmax')} max {sp.get('max_esc')}/warp")
    return why


def _y8_cps_heavy(sp):
    """A T4 12-bit cps plan whose window was re-chosen by part 1 or whose busiest warp patches > Y8_CPS_WARN escapes
    (each costs ~0.06 us on that warp's critical path; reference weights stay <= 10)."""
    return (isinstance(sp, dict) and sp.get('fmt') == 1
            and ('y8_retry' in sp or int(sp.get('max_esc', 0)) > Y8_CPS_WARN))


def _y8_twin_plan(weights, state, key):
    """The BF16-twin cps plan T4 would have used for `key` (same extension, 16-bit stream), verified like T4's; None if
    unavailable. Only built for escape-heavy T4 plans (_y8_cps_heavy)."""
    sp = ((state.get('t4') or {}).get('plans') or {}).get(key)
    usable = _t4_usable(weights)
    if not _y8_cps_heavy(sp) or key not in usable:
        return None
    fi, cfg, depth = usable[key]
    tw = _NDD_dd_cap2_b_cpssm_bf16_twin(fi)
    lst = []
    for f2, c2, d2 in usable.values():
        if d2 != depth:
            continue
        for i in (f2, _NDD_dd_cap2_b_cpssm_bf16_twin(f2)):
            if i is not None and i not in lst:
                lst.append(i)
    if tw is None or tw not in lst or fi not in lst or lst.index(fi) != sp.get('inst_id'):
        return None
    layer, m = key
    ids = {i: j for j, i in enumerate(lst)}
    plan = _NDD_dd_cap2_b_cpssm_plan(sp['ext'], ids, {}, {}, weights[layer], layer, (layer, 'm', m), tw, cfg)
    return None if plan is None else dict(plan, ext=sp['ext'])


def _y8_time_pair(fa, fb, dev):
    ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    fa(); fb()
    torch.cuda.synchronize()
    with torch.cuda.graph(ga):
        fa()
    with torch.cuda.graph(gb):
        fb()
    flush = torch.ones((65536, 1024), device=dev, dtype=torch.float32)
    sink = torch.empty(1024, device=dev, dtype=torch.float32)
    ev = []
    for r in range(Y8_WATCH_REPS):
        for i, g in ((0, ga), (1, gb)) if r % 2 == 0 else ((1, gb), (0, ga)):
            torch.sum(flush, dim=0, out=sink)
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            ev.append((i, a, b))
    torch.cuda.synchronize()
    t = ([], [])
    for i, a, b in ev:
        t[i].append(a.elapsed_time(b))
    del ga, gb, flush
    return sorted(t[0])[len(t[0]) // 2], sorted(t[1])[len(t[1]) // 2]


def _y8_run_cps(sp, x, n):
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    if _NDD_dd_cap2_b_cpssm_launch_raw(sp['ext'], sp['inst_id'], sp, x, out, n, sp['cfg']) != 0:
        raise RuntimeError('y8 twin cps launch failed')
    return out


def prepare(weights):
    state = _y8w_parent_prepare(weights)
    lin, twin = {}, {}
    try:
        why = _y8_armed(state) if Y8_ON else []
        if why:
            print(f"[y8] watchdog armed ({'; '.join(why[:6])})", file=sys.stderr)
            dev = weights['o'].device
            g = torch.Generator(device=dev)
            g.manual_seed(8808)
            for m in _Y8_WATCH_M:
                for layer in _Y8_WATCH_LAYERS:
                    w = weights[layer]
                    n = 1024 if layer == 'unpooler' and m <= 8 else w.shape[0]
                    k = w.shape[1]
                    x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
                    data = {'x': x, 'config': {'m': m, 'n': n, 'k': k, 'layer': layer}}
                    wl = state['raw'][layer][:n]
                    try:
                        t_route, t_lin = _y8_time_pair(lambda: _y8w_parent_kernel(data, state),
                                                       lambda: F.linear(x, wl), dev)
                    except Exception as e:
                        print(f"[y8] watchdog {layer} m={m}: timing failed ({repr(e)[:120]})", file=sys.stderr)
                        continue
                    tw, t_tw = None, float('inf')
                    try:
                        tw = _y8_twin_plan(weights, state, (layer, m))
                        if tw is not None:
                            t_route2, t_tw = _y8_time_pair(lambda: _y8w_parent_kernel(data, state),
                                                           lambda: _y8_run_cps(tw, x, n), dev)
                            t_route = min(t_route, t_route2)
                    except Exception as e:
                        print(f"[y8] watchdog {layer} m={m}: twin unavailable ({repr(e)[:120]})", file=sys.stderr)
                        tw, t_tw = None, float('inf')
                    if t_tw < Y8_WATCH_MARGIN * t_route and t_tw <= t_lin:
                        twin[(layer, m)] = tw
                        print(f"[y8] watchdog {layer} m={m}: route {1000 * t_route:.1f} us vs 16-bit cps twin "
                              f"{1000 * t_tw:.1f} us -> twin", file=sys.stderr)
                    elif t_lin < Y8_WATCH_MARGIN * t_route:
                        lin[(layer, _y8_bucket(m))] = True
                        print(f"[y8] watchdog {layer} m={m}: route {1000 * t_route:.1f} us vs F.linear "
                              f"{1000 * t_lin:.1f} us -> F.linear for m bucket {_y8_bucket(m)}", file=sys.stderr)
    except Exception as e:
        print(f"[y8] watchdog failed ({repr(e)[:200]}): routes unchanged", file=sys.stderr)
        lin, twin = {}, {}
    torch.cuda.synchronize()
    state['y8w'] = _kshare_modules({'linear': lin, 'twin': twin})
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    w8 = state.get('y8w') if isinstance(state, dict) else None
    if w8 and x.ndim == 2:
        tw = w8['twin'].get((cfg['layer'], x.shape[0]))
        if (tw is not None and cfg['n'] == tw['rows'] and x.dtype == torch.bfloat16 and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.device == tw['wp'].device):
            _k_ctx_bind(x)
            return _y8_run_cps(tw, x, cfg['n'])
        if (cfg['layer'], _y8_bucket(x.shape[0])) in w8['linear']:
            return F.linear(x, state['raw'][cfg['layer']][:cfg['n']])
    return _y8w_parent_kernel(data, state)

import hashlib as _y2_hashlib
import threading as _y2_threading
import time as _y2_time

_Y2_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define XD __device__ __forceinline__
XD uint64_t yu_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
XD void yu_init(uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
XD void yu_expect(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
XD void yu_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
XD void yu_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nYUW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra YUW_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
XD void yu_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
XD void yu_tma(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
@@WGMMA@@
constexpr int YU_QS = @@QS@@;            // ring stages
constexpr int YU_CB = 12352;            // one (row tile, k step) block: 12288 B of fragments + 64 B escape list
constexpr int YU_XBY = 128 * 128;       // x tile: 128 tokens x 64 k, 128B swizzle (1024-aligned)
constexpr int YU_WSL = 13312;           // W slot at the 1024-aligned stage base; the x tile follows at +YU_WSL
constexpr int YU_STB = YU_WSL + YU_XBY; // stage stride
constexpr int YU_NSLOT = @@NSLOT@@;           // escaped rows per CTA (corr tile rows)
constexpr int YU_OFF_C = YU_QS * YU_STB;
constexpr int YU_OFF_R = YU_OFF_C + YU_NSLOT * 512;
constexpr int YU_OFF_B = YU_OFF_R + 32768;
constexpr int YU_OFF_S = YU_OFF_B + 128;   // the CTA's row -> corr slot map (128 B)
constexpr int YU_SMEM = 1024 + YU_OFF_S + 128;
static_assert(YU_OFF_R % 128 == 0 && YU_OFF_B % 8 == 0 && YU_SMEM <= 232448, "smem layout");

constexpr int YU_NCWE = 2;                       // corrector warps (warps 9, 10; each owns 64 of the 128 tokens)
constexpr int YU_NT = 288 + 32 * YU_NCWE;         // 8 consumer warps + producer warp + correctors
constexpr int YU_B2 = 256 + 32 * YU_NCWE;         // named barrier 2: consumers + correctors
template <int YU_NN, int YU_KK>
__global__ void __launch_bounds__(YU_NT, 1) yu_kernel(const __grid_constant__ CUtensorMap mapX,
    const unsigned char* __restrict__ wp, const unsigned char* __restrict__ rsl, __nv_bfloat16* __restrict__ out,
    int M, uint32_t b4, uint32_t wdec_bits) {
  extern __shared__ __align__(1024) unsigned char yu_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(yu_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* const gb = yu_smem + (sbase - sraw);
  const uint32_t fullb = sbase + YU_OFF_B, emptyb = fullb + 8 * YU_QS;
  const uint32_t rbase = sbase + YU_OFF_R;
  constexpr int YU_KB = YU_KK / 64;
  const int sp = blockIdx.x & 1, rt = blockIdx.x >> 1;
  constexpr int nk = YU_KB / 2;
  static_assert(YU_NN % 128 == 0 && YU_KK % 256 == 0, "tile");
  const int kb0 = sp * nk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < YU_QS; ++i) { yu_init(fullb + 8 * i, 1); yu_init(emptyb + 8 * i, 2 + YU_NCWE); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int wg = (warp >> 2) & 1, w4 = warp & 3;
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
  if (warp == 8) {   // producer
    if (lane == 0) {
      uint64_t pw, px;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
      for (int i = 0; i < nk; ++i) {
        const int s = i % YU_QS;
        if (i >= YU_QS) yu_wait(emptyb + 8 * s, ((i / YU_QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s;
        yu_expect(fb, YU_CB + YU_XBY);
        const int kb = kb0 + i;
        yu_bulk(sbase + s * YU_STB, wp + ((size_t)rt * YU_KB + kb) * (size_t)YU_CB, YU_CB, fb, pw);
        yu_tma(sbase + s * YU_STB + YU_WSL, &mapX, fb, kb * 64, 0, px);
      }
    }
  } else if (warp >= 9) {   // corrector(s): corr[slot][token] += x[token][k] * (w - wdec) for the listed escapes
    const int cw = warp - 9;
    float* const corr = reinterpret_cast<float*>(gb + YU_OFF_C);
    // zero exactly the corr words this warp later read-modify-writes (write layout below): corrector cw's tokens
    // t = cw*64 + [0,64) land at floats q*32 + cw*16 + [0,16) of each slot row (q = 0..3), i.e. float4 chunks
    // q*8 + cw*4 + [0,4). The two correctors never synchronize with each other, so zero ownership MUST equal write
    // ownership (a contiguous per-warp half of the row would let a lagging warp wipe the other's accumulations).
    static_assert(YU_NCWE == 2, "corr-tile zero ownership below is derived for exactly 2 corrector warps");
    constexpr int YU_CPW = 32 / YU_NCWE;   // float4 chunks per slot row per corrector warp
#pragma unroll 4
    for (int i = lane; i < YU_NSLOT * YU_CPW; i += 32)
      reinterpret_cast<float4*>(corr)[(i / YU_CPW) * 32 + ((i % YU_CPW) >> 2) * 8 + cw * 4 + (i & 3)] =
          make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    const float nwd = -__uint_as_float(wdec_bits);
    // ring corrector: wait for each stage, accumulate its listed escapes from the staged x tile, release the stage
#pragma unroll 1
    for (int i = 0; i < nk; ++i) {
      const int s = i % YU_QS;
      yu_wait(fullb + 8 * s, (i / YU_QS) & 1);
      const uint32_t* el = reinterpret_cast<const uint32_t*>(gb + s * YU_STB + 12288);
      const unsigned char* xt = gb + s * YU_STB + YU_WSL;
      const uint32_t cnt = el[0];
#pragma unroll 1
      for (uint32_t e = 0; e < cnt; ++e) {
        const uint32_t en = el[1 + e];
        const float wv = __uint_as_float(en << 16);
        const int kk = (en >> 16) & 63, slot = (en >> 22) & 63;
        float* const cr = corr + slot * 128;
#pragma unroll
        for (int j = 0; j < 4 / YU_NCWE; ++j) {
          const int t = cw * (128 / YU_NCWE) + lane + 32 * j;
          const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              xt + t * 128 + (((kk >> 3) ^ (t & 7)) << 4) + (kk & 7) * 2));
          // corr row layout: token t = 8j + 2q + e lives at q*32 + (((j >> 1) ^ q) << 2) + 2*(j & 1) + e, so each
          // consumer thread (q = lane & 3) reads its 32 tokens of a row as 8 conflict-spread float4
          const int q_ = (t >> 1) & 3, j_ = t >> 3;
          const int ti = q_ * 32 + (((j_ >> 1) ^ q_) << 2) + ((j_ & 1) << 1) + (t & 1);
          float c = cr[ti];
          c = fmaf(xv, wv, c);
          c = fmaf(xv, nwd, c);
          cr[ti] = c;
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) yu_arrive(emptyb + 8 * s);
    }
    __threadfence_block();
    asm volatile("bar.arrive 2, %0;" :: "n"(YU_B2) : "memory");
  } else {   // consumers (2 warpgroups x 64 W rows)
    const int row = wg * 64 + w4 * 16 + (lane >> 2);
    uint32_t sl0, sl1;   // this thread's two rows' corr slots (0xFF: none), loaded before the mainloop
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl0) : "l"(rsl + (size_t)blockIdx.x * 128 + row));
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl1) : "l"(rsl + (size_t)blockIdx.x * 128 + row + 8));
    uint32_t A0[4][4], A1[4][4];
#define YU_STAGE(AR, ii) { const int s_ = (ii) % YU_QS; yu_wait(fullb + 8 * s_, ((ii) / YU_QS) & 1); \
    const uint32_t xb_ = sbase + s_ * YU_STB + YU_WSL; \
    const unsigned char* fb_ = gb + s_ * YU_STB + (wg * 4 + w4) * 1536 + lane * 16; \
    const uint4 q0_ = *reinterpret_cast<const uint4*>(fb_), q1_ = *reinterpret_cast<const uint4*>(fb_ + 512), q2_ = *reinterpret_cast<const uint4*>(fb_ + 1024); \
    const uint32_t lw_[8] = {q0_.x, q0_.y, q0_.z, q0_.w, q1_.x, q1_.y, q1_.z, q1_.w}; const uint32_t cw_[4] = {q2_.x, q2_.y, q2_.z, q2_.w}; \
    _Pragma("unroll") for (int k = 0; k < 4; ++k) { const uint32_t C = cw_[k], C2 = C >> 4; \
      const uint32_t H03 = ((C & 0x07070707u) + b4) | ((C & 0x08080808u) << 4); \
      const uint32_t H47 = ((C2 & 0x07070707u) + b4) | ((C2 & 0x08080808u) << 4); \
      AR[k][0] = __byte_perm(lw_[2 * k], H03, 0x5140); AR[k][1] = __byte_perm(lw_[2 * k], H03, 0x7362); \
      AR[k][2] = __byte_perm(lw_[2 * k + 1], H47, 0x5140); AR[k][3] = __byte_perm(lw_[2 * k + 1], H47, 0x7362); } \
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
    _Pragma("unroll") for (int k = 0; k < 4; ++k) yu_mma_rs(d, AR[k], yu_desc(xb_ + 32 * k)); \
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
    if ((ii) > 0 && (tid & 127) == 0) yu_arrive(emptyb + 8 * (((ii) - 1) % YU_QS)); }
#pragma unroll 1
    for (int i = 0; i < nk; i += 2) {
      YU_STAGE(A0, i);
      YU_STAGE(A1, i + 1);
    }
#undef YU_STAGE
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
    for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
    asm volatile("bar.sync 2, %0;" :: "n"(YU_B2) : "memory");   // the correctors' corr tile is complete
    const float* const corr = reinterpret_cast<const float*>(gb + YU_OFF_C);
    const int q = lane & 3;
    if (sl0 != 0xFFu) {
      const float* cr = corr + sl0 * 128 + q * 32;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2));
        d[8 * c] += v.x; d[8 * c + 1] += v.y; d[8 * c + 4] += v.z; d[8 * c + 5] += v.w;
      }
    }
    if (sl1 != 0xFFu) {
      const float* cr = corr + sl1 * 128 + q * 32;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2));
        d[8 * c + 2] += v.x; d[8 * c + 3] += v.y; d[8 * c + 6] += v.z; d[8 * c + 7] += v.w;
      }
    }
    // accumulator (W row wg*64 + w4*16 + lane/4 (+8), token 8j + (lane%4)*2 (+1)); rank sp keeps tokens [64sp, 64sp+64)
    uint32_t rem;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(rbase), "r"(sp ^ 1));
#define YU_SEND(J0) _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) { const int j = (J0) + jl; \
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(rem + (uint32_t)((jl * 256 + tid) * 16)), \
                   "f"(d[4 * j]), "f"(d[4 * j + 1]), "f"(d[4 * j + 2]), "f"(d[4 * j + 3]) : "memory"); }
    if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) }
#undef YU_SEND
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (warp >= 8) return;
  constexpr int PT = 272;
  unsigned char* T = gb;
  const int row = wg * 64 + w4 * 16 + (lane >> 2);
#pragma unroll
  for (int jl = 0; jl < 8; ++jl) {
    const float4 v = *reinterpret_cast<const float4*>(gb + YU_OFF_R + (jl * 256 + tid) * 16);
    float a0, a1, a2, a3;
    if (sp == 0) { a0 = d[4 * jl] + v.x; a1 = d[4 * jl + 1] + v.y; a2 = d[4 * jl + 2] + v.z; a3 = d[4 * jl + 3] + v.w; }
    else { a0 = v.x + d[4 * (8 + jl)]; a1 = v.y + d[4 * (8 + jl) + 1]; a2 = v.z + d[4 * (8 + jl) + 2]; a3 = v.w + d[4 * (8 + jl) + 3]; }
    const int tl = 8 * jl + (lane & 3) * 2;
    *reinterpret_cast<__nv_bfloat16*>(T + tl * PT + row * 2) = __float2bfloat16_rn(a0);
    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * PT + row * 2) = __float2bfloat16_rn(a1);
    *reinterpret_cast<__nv_bfloat16*>(T + tl * PT + (row + 8) * 2) = __float2bfloat16_rn(a2);
    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * PT + (row + 8) * 2) = __float2bfloat16_rn(a3);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int idx = tid + 256 * q, tl = idx >> 4, c = idx & 15, tok = 64 * sp + tl;
    if (tok < M) *reinterpret_cast<uint4*>(out + (size_t)tok * YU_NN + rt * 128 + c * 8) = *reinterpret_cast<const uint4*>(T + tl * PT + c * 16);
  }
}

using YUEncode = decltype(&cuTensorMapEncodeTiled);
template <int YU_NN, int YU_KK>
static int y2u_launch_t(int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  static YUEncode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  if (m < 1 || m > 128) return -98;
  static bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(yu_kernel<YU_NN, YU_KK>, cudaFuncAttributeMaxDynamicSharedMemorySize, YU_SMEM);
    if (e != cudaSuccess) return -(int)e;
    ready = true;
  }
  CUtensorMap tx;
  uint64_t dims[2] = {(uint64_t)YU_KK, (uint64_t)m}, stride[1] = {(uint64_t)YU_KK * 2};
  uint32_t box[2] = {64, 128}, es[2] = {1, 1};
  CUresult r = encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)x, dims, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return -101;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((YU_NN / 128) * 2); cfg.blockDim = dim3(YU_NT); cfg.dynamicSmemBytes = YU_SMEM; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, yu_kernel<YU_NN, YU_KK>, tx, (const unsigned char*)wp, (const unsigned char*)rsl,
                                 (__nv_bfloat16*)out, m,
                                 (uint32_t)b4, (uint32_t)wdec_bits);
}
int y2u_launch(int id, int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  switch (id) {
    case 0: return y2u_launch_t<8192, 4096>(wp, rsl, x, out, m, stream, b4, wdec_bits);   // unpooler
    default: return -99;
  }
}
"""

_Y2_QS = 6
_Y2_NSLOT = 39
_Y2_MAXESC = 15
_Y2_ROUTES = {("unpooler", 128): (0, 8192, 4096)}


def _y2_wgmma_src():
    regs = ", ".join(f"%{i}" for i in range(64))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return ("XD void yu_mma_rs(float* d, const uint32_t (&a)[4], uint64_t b) {\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, {{%64, %65, %66, %67}}, %68, 1, 1, 1, 0;"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')


_Y2_EXTS = {}


def _y2_source(src=None):
    return ((_Y2_SRC if src is None else src).replace("@@WGMMA@@", _y2_wgmma_src())
            .replace("@@QS@@", str(_Y2_QS)).replace("@@NSLOT@@", str(_Y2_NSLOT)))


def _y2_ext(src=None):
    if src is None and "default" in _Y2_EXTS:
        return _Y2_EXTS["default"]
    full = _y2_source(src)
    name = "y2u_" + _y2_hashlib.sha256(full.encode()).hexdigest()[:16]
    if name not in _Y2_EXTS:
        cpp = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
               "int y2u_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
        _Y2_EXTS[name] = load_inline(name, cpp, cuda_sources=full, functions=["y2u_launch"], no_implicit_headers=True,
                                     with_pytorch_error_handling=False, verbose=False,
                                     extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"])
    if src is None:
        _Y2_EXTS["default"] = _Y2_EXTS[name]
    return _Y2_EXTS[name]


def _y2_pack(w):
    """W [N, K] BF16 (N % 128 == 0, K % 256 == 0) -> dict(wp uint8 [N/128 * K/64 * 12352], rsl uint8 [N/128 * 2 * 128],
    b4, wdec_bits, nesc) or None (escape caps exceeded). Lossless: in-window weights (exp[7:1] in [base, base+7]) = raw
    low byte + 4-bit code (sign | exp[7:1] - base); escapes are packed as wdec = bf16 bits (base << 8) and listed exactly
    in their block as (row slot, column, BF16 bits); rsl maps each CTA's (row tile, K half) rows to corr-tile slots."""
    n, k = w.shape
    nrt, kbn = n // 128, k // 64
    dev = w.device
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = (u >> 8) & 0xFF, u & 0xFF
    e7 = hi & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    base = int(torch.argmax(hist.unfold(0, 8, 1).sum(1)).item())
    inwin = (e7 >= base) & (e7 <= base + 7)
    code = torch.where(inwin, ((hi >> 7) << 3) | (e7 - base), torch.zeros_like(e7))
    lo = torch.where(inwin, lo, torch.zeros_like(lo))
    perm = (0, 5, 1, 2, 4, 8, 6, 7, 3, 9)

    def frag(t):
        return t.view(nrt, 2, 4, 2, 8, kbn, 4, 2, 4, 2).permute(*perm).reshape(nrt, kbn, 256, 32)
    lo_f, co_f = frag(lo), frag(code)
    co4 = co_f.view(nrt, kbn, 256, 4, 8)
    cby = co4[..., 0:4] | (co4[..., 4:8] << 4)
    lows = lo_f.view(nrt, kbn, 2, 4, 32, 2, 16).permute(0, 1, 2, 3, 5, 4, 6)
    cods = cby.reshape(nrt, kbn, 2, 4, 32, 1, 16).permute(0, 1, 2, 3, 5, 4, 6)
    frag_b = torch.cat([lows, cods], dim=4).to(torch.uint8).reshape(nrt * kbn, 12288)
    del lo_f, co_f, co4, cby, lows, cods
    nz = (~inwin).nonzero()
    esc = torch.zeros((nrt * kbn, 16), dtype=torch.int64, device=dev)
    rsl = torch.full((nrt * 2 * 128,), 255, dtype=torch.int64, device=dev)
    if nz.shape[0]:
        rr, cc = nz[:, 0], nz[:, 1]
        rt, r, kb, kk = rr // 128, rr % 128, cc // 64, cc % 64
        cta = rt * 2 + kb // (kbn // 2)
        blk = rt * kbn + kb
        counts = torch.bincount(blk, minlength=nrt * kbn)
        if int(counts.max().item()) > _Y2_MAXESC:
            return None
        key = cta * 128 + r
        uk, inv = torch.unique(key, sorted=True, return_inverse=True)
        first = torch.searchsorted(uk, (uk // 128) * 128)
        uslot = torch.arange(uk.numel(), device=dev) - first
        if int(uslot.max().item()) >= _Y2_NSLOT:
            return None
        rsl[uk] = uslot
        slot = uslot[inv]
        order = torch.argsort(blk * 8192 + r * 64 + kk)
        blk_s = blk[order]
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(nz.shape[0], device=dev) - start[blk_s]
        ent = u[rr, cc].to(torch.int64) | (kk << 16) | (slot << 22)
        esc[:, 0] = counts
        esc[blk_s, 1 + rank] = ent[order]
    esc_b = esc.to(torch.int32).view(torch.uint8).reshape(nrt * kbn, 64)
    wp = torch.cat([frag_b, esc_b], dim=1).contiguous().view(-1)
    return {"wp": wp, "rsl": rsl.to(torch.uint8).contiguous(), "b4": base * 0x01010101, "wdec_bits": base << 24,
            "nesc": int(nz.shape[0])}


def _y2_launch(u, x, out, ext=None):
    e = _y2_ext() if ext is None else ext
    return e.y2u_launch(u["id"], u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                        torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])


def _y2_selfcheck(u, w, ext=None):
    """Random rows vs FP64, then one-hot rows (x = 2^p at one column; columns holding escapes first) vs W's columns:
    bitwise except where |w| is below 2^-16 of wdec (there the FP32 correction may round; error < 2^-20 * |x| * wdec)."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(2468)
    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        x = torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16)
        if _y2_launch(u, x, out, ext) != 0:
            return False
        ref = x.double() @ w.double().t()
        torch.cuda.synchronize(dev)
        if not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        rows = float(((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())
        if not (err <= 4e-3 and rows <= 2e-2):
            return False
    u16 = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = u["b4"] & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()
    cols_all = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:256]])
    wdec = float(torch.tensor([u["wdec_bits"]], dtype=torch.int64).to(torch.int32).view(torch.float32)[0])
    for c0 in range(0, min(int(cols_all.numel()), 1024), 128):
        cols = cols_all[c0:c0 + 128]
        nr = int(cols.numel())
        p = torch.randint(-3, 4, (nr,), device=dev, generator=g).double()
        x = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
        x[torch.arange(nr, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
        if _y2_launch(u, x, out, ext) != 0:
            return False
        torch.cuda.synchronize(dev)
        ref = w.t()[cols].double() * (2.0 ** p)[:, None]
        got = out[:nr].double()
        bad = got != ref.to(torch.bfloat16).double()
        if bool(bad.any()):
            tiny = w.t()[cols].double().abs() < wdec * 2.0 ** -16
            if bool((bad & ~tiny).any()):
                return False
            if float((got - ref).abs().max()) > 2.0 ** -20 * 8 * wdec:
                return False
    return True


_y2_parent_prepare = prepare
_y2_parent_kernel = kernel_fn
_Y2_PREPARE_BUDGET_S = 270.0


def _y2_build(box):
    try:
        box["ext"] = _y2_ext()
    except Exception as e:
        box["err"] = f"{type(e).__name__}: {str(e)[:300]}"


def prepare(weights):
    t0 = _y2_time.perf_counter()
    box, th = {}, None
    try:
        if torch.cuda.get_device_capability() == (9, 0):
            th = _y2_threading.Thread(target=_y2_build, args=(box,), name="y2_build", daemon=True)
            th.start()
    except Exception as e:
        box["err"] = str(e)
    state = _y2_parent_prepare(weights)
    if th is not None:
        th.join(timeout=max(1.0, _Y2_PREPARE_BUDGET_S - (_y2_time.perf_counter() - t0)))
    routes = {}
    try:
        if th is None or th.is_alive() or "ext" not in box:
            raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
        for (layer, m), (kid, n, k) in _Y2_ROUTES.items():
            try:
                w = weights.get(layer)
                if (w is None or tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or not w.is_cuda
                        or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
                    raise RuntimeError("unsupported weights / device")
                w = w.contiguous()
                packed = _y2_pack(w)
                if packed is None:
                    raise RuntimeError("escapes exceed the per-block / per-CTA caps: not compressed")
                u = {"id": kid, "n": n, "k": k, "wp": packed["wp"], "rsl": packed["rsl"], "b4": int(packed["b4"]),
                     "wdec_bits": int(packed["wdec_bits"])}
                if not _y2_selfcheck(u, w, box["ext"]):
                    raise RuntimeError("self-check failed")
                routes[(layer, m)] = u
            except Exception as e:
                print(f"[okc] y2: {layer} m={m} route off: {str(e)[:200]}", file=sys.stderr)
    except Exception as e:
        print(f"[okc] y2: routes off: {str(e)[:200]}", file=sys.stderr)
        routes = {}
    state["y2"] = {"routes": routes}
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get("y2") if isinstance(state, dict) else None
    if st is not None and x.dim() == 2:
        u = st["routes"].get((cfg["layer"], x.shape[0]))
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _y2_launch(u, x, out) == 0:
                return out
    return _y2_parent_kernel(data, state)

# ==== Y6 section (OKC round 8, track Y6): o m=1 / m=8 escape-row clustering ====
# o m=1 -> y6o: the 12-bit cgemv (same planes, same arithmetic) with o's rows permuted in prepare so every row holding
# an escape sits in the first CTAs [0, dhi); the other CTAs skip all escape-warp work (no table read, no x gather),
# and each CTA scatters its 2 outputs back through a prepare-time row map (loaded with the weights). Measured on H200
# SXM: o:1 -0.20 us (mean of 8 paired passes, both directions, 100-400 reps; every pass negative). o m=8 -> y6c: the
# T4 cps stream GEMV (Nathen Fernandes MIT / vjeux Apache-2.0 template, transformed by anchored text edits) packed
# from the same row-permuted o: its body is compiled twice, with and without the per-warp escape list / patch loop,
# and the kernel picks the variant per CTA by blockIdx (CTAs [0, esc_hi) hold every escaped row); the RED 0 epilogue
# stores through a row map prefetched at kernel start. Bitwise equal to the parent route (checked in prepare, plus a
# full one-hot sweep). Measured on H200 SXM: o:8 -0.29 us (mean of 6 paired passes, every pass negative). The router
# m=8/16 code below is inert (_Y6_RTR_ROUTES is empty: measured negative).
# Paired A/Bs: tracks/Y6/LOG.md. Built in a background thread during the parent's prepare (bounded join); every route is
# checked against an FP64 product (random x + power-of-two probe rows) and for run-to-run bitwise equality, else dropped.
# Only the listed (layer, m) are intercepted; everything else (and any failure) goes to the parent stack. Names: _y6_* / _Y6_*.
import hashlib as _y6_hashlib
import time as _y6_time
import threading as _y6_threading
_Y6_BUILD_BUDGET_S = 240.0
_Y6_RTR_ROUTES = {}
_Y6_RTR_LAY = {}
_Y6_O1 = True
_Y6_RCPP = ''
_Y6_RSRC = r""""""
_Y6_OCPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint y6o(int64_t,int64_t,int64_t,int64_t,int,int64_t,int64_t,int64_t,int,int,int,int64_t,int);'
_Y6_OSRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float y6o_esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t y6o_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
// Q3's cgemv_kernel (12-bit planes + escape warp) with: PERM 1 = packed row r0+i is original row rowmap[r0+i] (output
// scattered back); RANGE 1 = only CTAs in [dlo, dhi) do escape work (rows were permuted so all escaped rows live there).
template <int ROWS, int NTH, int K, int PERM, int RANGE>
__global__ void __launch_bounds__(NTH + 32) y6o_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4, const int* __restrict__ rowmap, int dlo, int dhi) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    if (RANGE && !((int)blockIdx.x >= dlo && (int)blockIdx.x < dhi)) {
      if (lane < ROWS) red[lane][NWARP] = 0.f;
      __syncthreads();
      return;
    }
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * y6o_esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  int orow = r0 + tid;
  if (PERM && tid < ROWS) orow = __ldg(rowmap + r0 + tid);
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = y6o_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = y6o_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[orow] = __float2bfloat16_rn(v);
  }
}
int y6o(int64_t L, int64_t C, int64_t x, int64_t tab, int pmax, int64_t out, int64_t b4, int64_t rowmap, int dlo, int dhi,
        int n, int64_t stream, int sel) {
  cudaStream_t st = (cudaStream_t)stream;
  auto a0 = (const uint8_t*)L; auto a1 = (const uint8_t*)C; auto xp = (const __nv_bfloat16*)x; auto tp = (const int2*)tab;
  auto op = (__nv_bfloat16*)out; auto rm = (const int*)rowmap; const uint32_t bq = (uint32_t)b4;
  if(sel==0) y6o_kernel<2,64,1024,1,1><<<n/2,64+32,0,st>>>(a0,a1,xp,tp,pmax,op,bq,rm,dlo,dhi);
  return (int)cudaGetLastError();
}
"""
_y6_parent_prepare = prepare
_y6_parent_kernel = kernel_fn


def _y6_build(box, key, name, cpp, src, fn):
    try:
        h = _y6_hashlib.sha256((cpp + src).encode()).hexdigest()[:16]
        box[key] = load_inline(name + h, cpp, cuda_sources=src, functions=[fn],
                               extra_cuda_cflags=['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a'],
                               no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box[key + '_err'] = repr(e)[:300]


def _y6_pack_lay1(w):
    v = w.contiguous().view(16, 4, 4, 16, 2, 32, 2, 4)
    return v.permute(0, 3, 1, 4, 2, 6, 5, 7).contiguous()


def _y6_rlaunch(ext, sel, wq, x, out):
    return ext.y6f(wq.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream(x.device).cuda_stream,
                   sel, 0)


def _y6_rcheck(ext, sel, wq, w, m):
    g = torch.Generator(device=w.device).manual_seed(6600 + m)
    for trial in range(2):
        x = (torch.randn((m, 8192), device=w.device, generator=g) * (1.0 + 3.0 * trial)).to(torch.bfloat16)
        x[m // 2].zero_()
        x[m // 2, 4321] = 2.0 ** -3
        x[m - 1].zero_()
        x[m - 1, 77] = 2.0 ** 5
        outs = []
        for rep in range(2):
            out = torch.full((m, 256), float('nan'), device=w.device, dtype=torch.float32)
            if _y6_rlaunch(ext, sel, wq, x, out) != 0:
                return False
            outs.append(out)
        torch.cuda.synchronize(w.device)
        if not torch.equal(outs[0], outs[1]):
            return False
        ref = x.double() @ w.double().t()
        d = outs[0].double() - ref
        if not bool(torch.isfinite(outs[0]).all()):
            return False
        if (d.norm() / ref.norm().clamp_min(1e-300)).item() > 2e-5:
            return False
        if (d.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-300)).max().item() > 1e-4:
            return False
        for r in (m // 2, m - 1):
            if (d[r].norm() / ref[r].norm().clamp_min(1e-300)).item() > 1e-5:
                return False
    return True


def _y6_opack(w, rows=2):
    """o rows with an escape go first (CTAs [0, dhi)); the rest run without escape work. Returns None if refused."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    base, _ = _exponent_window(e71)
    dirty = _escapes(e71, base).any(1)
    ar = torch.arange(n, device=w.device)
    order = torch.cat([ar[dirty], ar[~dirty]])
    cg = cg_compress(w[order].contiguous(), rows)
    if cg is None:
        return None
    dhi = (int(dirty.sum()) + rows - 1) // rows
    if bool((cg['tab'][dhi:, 0, 0] != 0).any()):
        return None
    return dict(L=cg['L'], C=cg['C'], tab=cg['tab'], pmax=cg['pmax'], base4=cg['base4'], rowmap=order.to(torch.int32).contiguous(),
                dlo=0, dhi=dhi, n=n)


def _y6_olaunch(ext, p, x, out):
    return ext.y6o(p['L'].data_ptr(), p['C'].data_ptr(), x.data_ptr(), p['tab'].data_ptr(), p['pmax'], out.data_ptr(), p['base4'],
                   p['rowmap'].data_ptr(), p['dlo'], p['dhi'], p['n'], torch.cuda.current_stream(x.device).cuda_stream, 0)

_Y6_CPS_ROUTES = (('o', 8),)
_Y6C_ANCH = {
    'sig': ("template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, "
            "int CKU, int CS, int CP>\n__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(\n"
            "    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n"
            "    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, "
            "uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1) {"),
    'lde': "    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);",
    'nxt': "    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);",
    'patch': "          if constexpr (C12) {\n#pragma unroll\n            for (int j = 0; j < RT; ++j) {\n              const uint32_t useq",
    'emit': ("            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);\n"
             "            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);"),
    'end': "static int dd_cap2_b_cpssm_smem_optin() {",
    'lt': ("static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, "
           "int WK, int KU,\n                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {"),
    'chk': "  if (m < 1 || m > MT * 8) return -5;",
    'call': "                     (uint32_t)((uint64_t)u01 >> 32));",
    'entry': ("int dd_cap2_b_cpssm_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, "
              "int WR, int WK, int KU,\n              int S, int64_t t01, int64_t u01, int64_t stream, int query) {"),
    'ul': "#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {",
}
_Y6C_TPL = "int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP"
_Y6C_TARGS = "FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP"
_Y6C_PARAMS = ("const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,\n"
          "    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, "
          "uint32_t T0, uint32_t T1,\n    uint32_t U0, uint32_t U1")
_Y6C_PARGS = "wp, x, outp, esc, m_arg, N_arg, K_arg, WR_arg, WK_arg, KU_arg, T0, T1, U0, U1"
_Y6C_CPP = ("\n#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
       "int y6c_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,\n"
       "              int S, int64_t t01, int64_t u01, int64_t stream, int query, int64_t rmap, int esc_hi);\n")


_Y6C_LOADS = '    for (int s = 0; s < ST; ++s) load(s, s);\n    dd_cap2_b_cpssm_order_point(m, outp);\n'


def _y6c_source(template, insts, depth, unroll2=False, late=True):
    """insts: full 14-tuples; returns CUDA source or raises if an anchor is missing."""
    t = template
    for k, v in _Y6C_ANCH.items():
        if k == 'ul' and not unroll2:
            continue
        if t.count(v) != 1:
            raise RuntimeError(f'y6c: anchor {k} not found')
    if unroll2:
        t = t.replace(_Y6C_ANCH['ul'], _Y6C_ANCH['ul'].replace('unroll 1', 'unroll 2'))
    t = t.replace(_Y6C_ANCH['sig'], f"template <{_Y6C_TPL}, bool NOE>\n__device__ __forceinline__ void y6c_body(\n    {_Y6C_PARAMS},\n"
                               "    const int* __restrict__ rmap) {")
    pref = ("    int y6_ra = 0, y6_rb = 0;\n"
            "    if (tid < WR * RT * MT * 32) {   // RED 0 epilogue: thread tid emits slot idx = tid (launcher checks NI <= nt)\n"
            "      const int y6_rr = blockIdx.x * (WR * RT * 16) + ((tid >> 5) / MT) * 16 + ((tid & 31) >> 2);\n"
            "      y6_ra = __ldg(rmap + y6_rr); y6_rb = __ldg(rmap + y6_rr + 8);\n    }\n")
    if t.count(_Y6C_LOADS) != 1:
        raise RuntimeError('y6c: anchor loads not found')
    t = t.replace(_Y6C_ANCH['lde'], _Y6C_ANCH['lde'].replace('C12 && !RO)', 'C12 && !RO && !NOE)') + ('' if late else '\n' + pref.rstrip('\n')))
    if late:
        t = t.replace(_Y6C_LOADS, _Y6C_LOADS + pref)
    t = t.replace(_Y6C_ANCH['nxt'], _Y6C_ANCH['nxt'].replace('C12 && !RO)', 'C12 && !RO && !NOE)'))
    t = t.replace(_Y6C_ANCH['patch'], _Y6C_ANCH['patch'].replace('if constexpr (C12)', 'if constexpr (C12 && !NOE)'))
    t = t.replace(_Y6C_ANCH['emit'], "            const int row = (c >> 1) ? y6_rb : y6_ra; (void)tile;\n"
                                "            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);")
    t = t.replace(_Y6C_ANCH['end'], (
        f"template <{_Y6C_TPL}>\n__global__ void __launch_bounds__(NTMAX) dd_cap2_b_cpssm_gemv(\n    {_Y6C_PARAMS},\n"
        "    const int* __restrict__ rmap, int esc_hi) {\n"
        f"  if ((int)blockIdx.x < esc_hi) y6c_body<{_Y6C_TARGS}, false>({_Y6C_PARGS}, rmap);\n"
        f"  else y6c_body<{_Y6C_TARGS}, true>({_Y6C_PARGS}, rmap);\n}}\n\n") + _Y6C_ANCH['end'])
    t = t.replace(_Y6C_ANCH['lt'], _Y6C_ANCH['lt'].replace('int query) {', 'int query, int64_t rmap, int esc_hi) {'))
    t = t.replace(_Y6C_ANCH['chk'], _Y6C_ANCH['chk'] + "\n  if (RED != 0 || WK < 2 || WR * RT * MT * 32 > (WR * WK) * 32 || DIAG != 0) return -77;")
    t = t.replace(_Y6C_ANCH['call'], "                     (uint32_t)((uint64_t)u01 >> 32), reinterpret_cast<const int*>(rmap), esc_hi);")
    t = t.replace(_Y6C_ANCH['entry'], _Y6C_ANCH['entry'].replace('int dd_cap2_b_cpssm_launch(', 'int y6c_launch(')
                  .replace('int query) {', 'int query, int64_t rmap, int esc_hi) {'))
    cases = []
    for i, inst in enumerate(insts):
        args = ', '.join(map(str, (*inst, depth)))
        cases.append(f'case {i}: return dd_cap2_b_cpssm_launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query,rmap,esc_hi);')
    return t.replace('@@CASES@@', '\n'.join(cases))




def _y6c_launch(ext, sp, x, out, query=0):
    wr, wk, ku, s = sp['cfg']
    m, k = x.shape
    return ext.y6c_launch(sp['inst_id'], sp['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), sp['esc'].data_ptr(), m, sp['rows'],
                          k, wr, wk, ku, s, sp['t01'], sp['u01'], torch.cuda.current_stream(x.device).cuda_stream, query,
                          sp['rmap'].data_ptr(), sp['esc_hi'])


def _y6c_plan(w, inst, cfg, inst_id):
    """o rows with an escape first (row tiles [0, esc_hi)), 12-bit cps pack + stream of the permuted matrix; None if refused."""
    n, k = w.shape
    rt, (wr, wk, ku, s) = inst[2], cfg
    RB = wr * rt * 16
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e71 = (bits >> 8) & 0x7F
    hist = torch.bincount(e71.flatten(), minlength=128).cpu()
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    dirty = ((e71 < base) | (e71 > base + 7)).any(1)
    ar = torch.arange(n, device=w.device)
    order = torch.cat([ar[dirty], ar[~dirty]])
    pk = _NDD_dd_cap2_b_cpssm_pack_format(w[order].contiguous(), inst[0])
    if pk is None or pk.get('esc') is None or pk.get('fmt') != 1:
        return None
    sp = _NDD_dd_cap2_b_cpssm_stream(pk, rt, wr, wk, ku, s)
    if sp is None:
        return None
    esc_hi = (int(dirty.sum()) + RB - 1) // RB
    nw = wr * wk
    G = sp['esc'].shape[0]
    if bool((sp['esc'].view(G // nw, nw, -1)[esc_hi:] != -1).any()):
        return None
    return dict(wp=sp['wp'], esc=sp['esc'], t01=sp['t01'], u01=sp['u01'], cfg=tuple(cfg), rows=n, inst_id=inst_id,
                rmap=order.to(torch.int32).contiguous(), esc_hi=esc_hi)


def _y6c_verify(ext, sp, w, m, state):
    """One-hot over every column (exact: output == the weight column), random + probe rows vs FP64, bitwise equality with the
    parent route and run-to-run determinism."""
    n, k = w.shape
    eye = torch.eye(k, dtype=torch.bfloat16, device=w.device).view(k // m, m, k)
    got = torch.full((k // m, m, n), float('nan'), dtype=torch.bfloat16, device=w.device)
    for i in range(k // m):
        if _y6c_launch(ext, sp, eye[i], got[i]) != 0:
            return False
    torch.cuda.synchronize()
    if not torch.equal(got.view(k, n), w.t().contiguous()):
        return False
    g = torch.Generator(device=w.device).manual_seed(6620 + m)
    for trial in range(3):
        x = (torch.randn((m, k), device=w.device, generator=g) * (1.0 + trial)).to(torch.bfloat16)
        x[m - 1].zero_()
        x[m - 1, 77 + trial] = 2.0 ** (3 - 2 * trial)
        outs = []
        for rep in range(2):
            out = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device=w.device)
            if _y6c_launch(ext, sp, x, out) != 0:
                return False
            outs.append(out)
        data = {'x': x, 'config': {'m': m, 'n': n, 'k': k, 'layer': 'o'}}
        par = _y6_parent_kernel(data, state)
        torch.cuda.synchronize()
        ref = x.double() @ w.double().t()
        d = outs[0].double() - ref
        if not (torch.equal(outs[0], outs[1]) and torch.equal(outs[0], par) and bool(torch.isfinite(outs[0].float()).all())):
            return False
        if (d.norm() / ref.norm().clamp_min(1e-300)).item() > 4e-3:
            return False
    return True


def prepare(weights):
    t0 = _y6_time.perf_counter()
    box = {}
    ths = []
    usable = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
    if usable and _Y6_RTR_ROUTES:
        ths.append(_y6_threading.Thread(target=_y6_build, args=(box, 'r', 'y6r_', _Y6_RCPP, _Y6_RSRC, 'y6f'), daemon=True))
    if usable and _Y6_O1:
        ths.append(_y6_threading.Thread(target=_y6_build, args=(box, 'o', 'y6o_', _Y6_OCPP, _Y6_OSRC, 'y6o'), daemon=True))
    cps_use = {}
    if usable and _Y6_CPS_ROUTES:
        try:
            cps_use = {k: v for k, v in _t4_usable(weights).items() if k in _Y6_CPS_ROUTES}
            by_depth = {}
            for key, (fi, cfg, depth) in cps_use.items():
                by_depth.setdefault(depth, []).append(fi)
            for depth, insts in by_depth.items():
                src = _y6c_source(_NDD_CPSSM_CUDA_TEMPLATE, insts, depth, False, True)
                ths.append(_y6_threading.Thread(target=_y6_build, args=(box, f'c{depth}', 'y6c_', _Y6C_CPP, src, 'y6c_launch'),
                                                daemon=True))
        except Exception as e:
            print(f'[y6] cps setup failed, routes dropped: {repr(e)[:200]}', file=sys.stderr)
            cps_use = {}
    for th in ths:
        th.start()
    state = _y6_parent_prepare(weights)
    st = {'rtr': {}, 'o1': None, 'cps': {}}
    for th in ths:
        th.join(max(1.0, _Y6_BUILD_BUDGET_S - (_y6_time.perf_counter() - t0)))
    alive = any(th.is_alive() for th in ths)
    box = dict(box)
    for key in ['r', 'o'] + [k_[:-4] for k_ in box if k_.startswith('c') and k_.endswith('_err')]:
        if key + '_err' in box:
            print(f"[y6] build {key} failed, routes dropped: {box[key + '_err']}", file=sys.stderr)
    w = weights.get('router')
    ext = box.get('r') if not alive else None
    if ext is not None and w is not None and w.is_cuda and w.dtype == torch.float32 and tuple(w.shape) == (256, 8192):
        wf = w.contiguous()
        w1 = None
        for m, sel in _Y6_RTR_ROUTES.items():
            try:
                if _Y6_RTR_LAY[m] == 1 and w1 is None:
                    w1 = _y6_pack_lay1(wf)
                wq = w1 if _Y6_RTR_LAY[m] == 1 else wf
                if _y6_rcheck(ext, sel, wq, wf, m):
                    st['rtr'][m] = dict(ext=ext, sel=sel, w=wq)
                else:
                    print(f'[y6] router m={m}: self-check failed -> parent route', file=sys.stderr)
            except Exception as e:
                print(f'[y6] router m={m}: setup error {repr(e)[:200]} -> parent route', file=sys.stderr)
    wo = weights.get('o')
    oext = box.get('o') if not alive else None
    if oext is not None and wo is not None and wo.is_cuda and wo.dtype == torch.bfloat16 and tuple(wo.shape) == (8192, 1024):
        try:
            p = _y6_opack(wo.contiguous())
            ok = p is not None
            g = torch.Generator(device=wo.device).manual_seed(6611)
            for trial in range(3 if ok else 0):
                x = (torch.randn((1, 1024), device=wo.device, generator=g) * (1.0 + trial)).to(torch.bfloat16)
                if trial == 2:
                    x.zero_()
                    x[0, 517] = 2.0 ** -2
                outs = []
                for rep in range(2):
                    out = torch.full((1, 8192), float('nan'), device=wo.device, dtype=torch.bfloat16)
                    if _y6_olaunch(oext, p, x, out) != 0:
                        ok = False
                    outs.append(out)
                torch.cuda.synchronize()
                ref = (x.double() @ wo.double().t())
                d = outs[0].double() - ref
                ok = ok and torch.equal(outs[0], outs[1]) and bool(torch.isfinite(outs[0]).all())
                ok = ok and (d.norm() / ref.norm().clamp_min(1e-300)).item() <= 4e-3
                if trial == 2:
                    ok = ok and torch.equal(outs[0].float(), (wo[:, 517].float() * 0.25).to(torch.bfloat16).float().view(1, -1))
            if ok:
                st['o1'] = dict(p, ext=oext)
            else:
                print('[y6] o m=1: pack refused or self-check failed -> parent route', file=sys.stderr)
        except Exception as e:
            print(f'[y6] o m=1: setup error {repr(e)[:200]} -> parent route', file=sys.stderr)
    for key, (fi, cfg, depth) in cps_use.items():
        cext = box.get(f'c{depth}') if not alive else None
        if cext is None:
            continue
        try:
            layer, m = key
            w_ = weights[layer].contiguous()
            insts = [v[0] for k_, v in cps_use.items() if v[2] == depth]
            sp = _y6c_plan(w_, fi, cfg, insts.index(fi))
            if sp is not None and _y6c_verify(cext, sp, w_, m, state):
                st['cps'][key] = dict(sp, ext=cext)
            else:
                print(f'[y6] cps {key}: pack refused or check failed -> parent route', file=sys.stderr)
        except Exception as e:
            print(f'[y6] cps {key}: setup error {repr(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    state['y6'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('y6')
    if st is not None and x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous():
        m = x.shape[0]
        if cfg['layer'] == 'router':
            p = st['rtr'].get(m)
            if p is not None and cfg['n'] == 256 and x.shape[1] == 8192 and x.data_ptr() % 16 == 0 and x.device == p['w'].device:
                _k_ctx_bind(x)
                out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
                if _y6_rlaunch(p['ext'], p['sel'], p['w'], x, out) == 0:
                    return out
        sp = st.get('cps', {}).get((cfg['layer'], m))
        if (sp is not None and cfg['n'] == sp['rows'] and x.shape[1] == _NDD_CPSSM_LAYER_K[cfg['layer']]
                and x.data_ptr() % 16 == 0 and x.device == sp['wp'].device):
            _k_ctx_bind(x)
            out = torch.empty((m, cfg['n']), device=x.device, dtype=torch.bfloat16)
            if _y6c_launch(sp['ext'], sp, x, out) == 0:
                return out
        if cfg['layer'] == 'o' and m == 1:
            p = st.get('o1')
            if p is not None and cfg['n'] == 8192 and x.shape[1] == 1024 and x.data_ptr() % 16 == 0 and x.device == p['L'].device:
                _k_ctx_bind(x)
                out = torch.empty((1, 8192), device=x.device, dtype=torch.bfloat16)
                if _y6_olaunch(p['ext'], p, x, out) == 0:
                    return out
    return _y6_parent_kernel(data, state)


import hashlib as _y4_hashlib
import threading as _y4_threading
import time as _y4_time

_y4_parent_prepare = prepare
_y4_parent_kernel = kernel_fn

_Y4_BUILD_BUDGET_S = 250.0
_Y4_FLAGS = ['-O3', '-gencode=arch=compute_90a,code=sm_90a']
_Y4_UCFG = ('y4u64_r144', 'unpooler', 8192, 64, 2, 4, 2, 2, 1, 1)
_Y4_DUAL_G = 4
_Y4_DUAL_WS = 2
_Y4_Q8_WSPLIT = 4
_Y4_U_SPIN = False


def _y4_rep(src, a, b, n=1):
    if src.count(a) != n:
        raise RuntimeError('y4: sk2 source anchor changed')
    return src.replace(a, b)


def _y4_dual(src, G, WS):
    """x ring + G independent weight rings (see the section header). CL = 1 only."""
    src = _y4_rep(src, '#define SK2_DIAG 0', f'#define SK2_DIAG 0\n#define Y4_DRG {G}\n#define Y4_WS {WS}')
    src = _y4_rep(src, '__launch_bounds__((NWR * WSK + 1 + (COMP ?', '__launch_bounds__((NWR * WSK + 1 + Y4_DRG + (COMP ?')
    src = _y4_rep(src, '(NW + 1 + NESC) * 32', '(NW + 1 + Y4_DRG + NESC) * 32', 2)
    src = _y4_rep(src, 'float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);',
                  'float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE * (1 + Y4_DRG) + 32);')
    src = _y4_rep(src, 'const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 +',
                  'const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE * (1 + Y4_DRG) + 32 +')
    src = _y4_rep(src, 'pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;\n',
                  'pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;\n'
                  '  const uint32_t wfull0 = bars + 16 * NSTAGE + 32, wempty0 = wfull0 + 8 * Y4_DRG * NSTAGE;\n'
                  '  constexpr int WGB = WBY / Y4_DRG;\n'
                  '  static_assert(CL == 1 && NWR % Y4_DRG == 0 && WBY % (16 * Y4_DRG * Y4_WS) == 0, "y4 dual ring");\n')
    src = _y4_rep(src, '    mbar_init(full0, 1);\n    if constexpr (CL > 1) {',
                  '    mbar_init(full0, 1);\n    for (int g = 0; g < Y4_DRG; ++g) mbar_init(wfull0 + 8 * g * NSTAGE, 1);\n'
                  '    if constexpr (CL > 1) {')
    src = _y4_rep(src, '    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);\n'
                       '    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n',
                  '    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr));\n'
                  '    for (int g = 0; g < Y4_DRG; ++g) {\n'
                  '      mbar_expect_tx(wfull0 + 8 * g * NSTAGE, WGB);\n'
                  '      for (int q = 0; q < Y4_WS; ++q)\n'
                  '        bulk_g2s(sbase + XBY + g * WGB + q * (WGB / Y4_WS), wsrc + (size_t)gs0 * wstride + g * WGB + q * (WGB / Y4_WS),\n'
                  '                 WGB / Y4_WS, wfull0 + 8 * g * NSTAGE);\n'
                  '    }\n')
    src = _y4_rep(src, '    if constexpr (CL == 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n'
                       '      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n',
                  '    if constexpr (CL == 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n'
                  '      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n'
                  '      for (int g = 0; g < Y4_DRG; ++g)\n'
                  '        for (int i = 0; i < NSTAGE; ++i) {\n'
                  '          if (i > 0) mbar_init(wfull0 + 8 * (g * NSTAGE + i), 1);\n'
                  '          mbar_init(wempty0 + 8 * (g * NSTAGE + i), NW / Y4_DRG);\n'
                  '        }\n')
    old = """  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
"""
    new = """  if (warp == NW) {
    // Y4: x producer (the x ring's slots are released by every consumer + escape warp)
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr));
        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    return;
  }
  if (warp > NW && warp < NW + 1 + Y4_DRG) {
    // Y4: weight producer of group g (its slots are released by the group's own consumer warps only)
    const int g = warp - (NW + 1);
    const uint32_t wf = wfull0 + 8 * g * NSTAGE, we = wempty0 + 8 * g * NSTAGE;
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(we + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST + XBY + g * WGB;
        const uint8_t* src0 = wsrc + (size_t)(gs0 + st) * wstride + g * WGB;
        mbar_expect_tx(wf + 8 * slot, WGB);
        for (int q = 0; q < Y4_WS; ++q) bulk_g2s(s0 + q * (WGB / Y4_WS), src0 + q * (WGB / Y4_WS), WGB / Y4_WS, wf + 8 * slot);
      }
    }
    __syncwarp();
    return;
  }
  if (warp >= NW + 1 + Y4_DRG) {
"""
    src = _y4_rep(src, old, new)
    src = _y4_rep(src, '    const int ew = warp - (NW + 1);\n', '    const int ew = warp - (NW + 1 + Y4_DRG);\n')
    src = _y4_rep(src, '  const int wr = warp / WSK, wk = warp % WSK;\n',
                  '  const int wr = warp / WSK, wk = warp % WSK;\n  const int grp = wr / (NWR / Y4_DRG);\n'
                  '  const uint32_t gwf = wfull0 + 8 * grp * NSTAGE, gwe = wempty0 + 8 * grp * NSTAGE;\n')
    src = _y4_rep(src, '    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    const uint32_t s0 = sbase + slot * SST;\n',
                  '    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    mbar_wait(gwf + 8 * slot, (st / NSTAGE) & 1);\n'
                  '    const uint32_t s0 = sbase + slot * SST;\n')
    src = _y4_rep(src, '      if (UPW == 1 && uu == 0) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n',
                  '      if (UPW == 1 && uu == 0) {\n        __syncwarp();\n'
                  '        if (lane == 0) { mbar_arrive(empty0 + 8 * slot); mbar_arrive(gwe + 8 * slot); }\n')
    src = _y4_rep(src, '    if (UPW > 1) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n',
                  '    if (UPW > 1) {\n      __syncwarp();\n'
                  '      if (lane == 0) { mbar_arrive(empty0 + 8 * slot); mbar_arrive(gwe + 8 * slot); }\n')
    return src


def _y4_esc(source):
    """The parent's escape-ext transform (_escape_source): escape warps read x from global memory and leave the ring."""
    source = _y4_rep(source, '(NSTAGE >= 4 ? 4 : NSTAGE)', str(ESC_WARPS), source.count('(NSTAGE >= 4 ? 4 : NSTAGE)'))
    source = _y4_rep(source, 'NW + (COMP ? NESC : 0)', 'NW', source.count('NW + (COMP ? NESC : 0)'))
    source = _y4_rep(source, '  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', '')
    start = source.index('      int pe = 1;')
    end = source.index('\n    }\n    mbar_arrive(cbar);', start)
    return source[:start] + r"""
      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (lane < M && kk >= gs0 * KST && kk < (gs0 + nst) * KST) {
          const float v = __bfloat162float(x[(size_t)lane * K + kk]);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * v;
        }
      }
""" + source[end:]


def _y4_wsplit(src, n):
    a0 = "    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n"
    b0 = (f"    for (int q = 0; q < {n}; ++q) bulk_g2s(sbase + XBY + q * (WBY / {n}), wsrc + (size_t)gs0 * wstride + q * (WBY / {n}), "
          f"WBY / {n}, full0);\n")
    a1 = "        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n"
    b1 = (f"        for (int q = 0; q < {n}; ++q) bulk_g2s(s0 + XBY + q * (WBY / {n}), wsrc + (size_t)(gs0 + st) * wstride + "
          f"q * (WBY / {n}), WBY / {n}, full0 + 8 * slot);\n")
    src = _y4_rep(_y4_rep(src, a0, b0), a1, b1)
    a2 = "  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n"
    if src.count(a2) != 2:
        raise RuntimeError('y4: sk2 source anchor changed')
    return src.replace(a2, a2 + f"  static_assert(WBY % (16 * {n}) == 0, \"y4 wsplit\");\n", 1)


def _y4_line(cfg, tokr):
    name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    _, ns = _sk2_geom(cfg, tokr)
    mt = 2 if tokr == 32 else 1
    nacc = 1 if (mt == 2 and ns >= 4 and NT == 4) else NACC
    return (f"if (cfg == 0 && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {ns}, true, false, "
            f"{nacc}, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")


def _y4_sources():
    head = CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", "") + MAP_SRC
    out = {}
    out['u'] = head + _y4_dual(SK2_SRC.replace("@@SK2_DISPATCH@@", _y4_line(_Y4_UCFG, 32)), _Y4_DUAL_G, _Y4_DUAL_WS)
    if _Y4_U_SPIN:
        out['u'] = _y4_rep(out['u'], '#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))',
                           '#define SK2_WAIT(bar, par) mbar_wait((bar), (par))')
    q8 = {c[0]: c for c in SK2_CONFIGS}.get(SK2_PICK.get(('qkv_gate', 8)))
    if q8 is None or q8[9] != 1:
        raise RuntimeError('y4: qkv8 sk2 config changed')
    out['q8'] = head + _y4_wsplit(_y4_esc(SK2_SRC.replace("@@SK2_DISPATCH@@", _y4_line(q8, 8))), _Y4_Q8_WSPLIT)
    return out


def _y4_build(box, key, src):
    try:
        cpp = ('#include <torch/extension.h>\n' + next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2(')) + '\n'
               + next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l))
        box[key] = load_inline(f'y4{key}sk2_' + _y4_hashlib.sha256(src.encode()).hexdigest()[:16], cpp, cuda_sources=src,
                               functions=['sk2'], no_implicit_headers=True, extra_cuda_cflags=_Y4_FLAGS, verbose=False)
    except Exception as e:
        box['err'] = box.get('err', '') + f' {key}: {repr(e)[:300]}'


def _y4_plans(weights, state):
    """route -> launch arguments, from the parent's prepared streams; None where the parent has no compressed route."""
    plans = {}
    choice = state.get('choice') or {}

    def _sk2_live(layer, m):
        ch = choice.get((layer, m))
        return isinstance(ch, tuple) and len(ch) > 0 and ch[0] == 'sk2'
    c = state.get('u32') if _sk2_live('unpooler', 32) else None
    w = weights.get('unpooler')
    if c is not None and w is not None and tuple(w.shape) == (8192, 4096):
        comp = sk2_compress(w.contiguous())
        if comp is not None:
            tab, pmax = sk2_table(comp, 8192, _Y4_UCFG[3])
            if pmax == 0 or pmax * 8 % 16 == 0:
                plans[('unpooler', 32)] = dict(key='u', w=c['w'], tab=tab, pmax=pmax, b4=c['b4'], n=8192, k=4096, tokr=32)
        del comp
    ent = state.get('sk2', {}).get(SK2_PICK.get(('qkv_gate', 8))) if _sk2_live('qkv_gate', 8) else None
    wq = weights.get('qkv_gate')
    if ent is not None and wq is not None:
        ci, stream, tab, pmax, b4, n_rows = ent
        if n_rows == wq.shape[0] == 2304 and wq.shape[1] == 8192:
            plans[('qkv_gate', 8)] = dict(key='q8', w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows, k=8192, tokr=8)
    return plans


def _y4_launch(p, x, dummy):
    out = torch.empty((x.shape[0], p['n']), dtype=torch.bfloat16, device=x.device)
    p['ext'].sk2(p['w'], x, out, p['tab'], p['pmax'], p['b4'], x.shape[0], p['n'], p['k'], 0, p['tokr'], 0, dummy)
    return out


def _y4_probe(m, k, dev, seed):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    x = (torch.randn((m, k), device=dev, generator=g) * (0.5 + 0.25 * (seed % 3))).to(torch.bfloat16)
    x[1].zero_()
    x[1, (seed * 4321) % k] = 2.0 ** -3
    x[m - 2].zero_()
    x[m - 2, (seed * 77) % k] = 2.0 ** 5
    return x


def prepare(weights):
    t0 = _y4_time.perf_counter()
    box, ths = {}, []
    try:
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)):
            raise RuntimeError('not sm_90')
        for key, src in _y4_sources().items():
            ths.append(_y4_threading.Thread(target=_y4_build, args=(box, key, src), daemon=True))
        for th in ths:
            th.start()
    except Exception as e:
        print(f'[y4] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        ths = []
    state = _y4_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _Y4_BUILD_BUDGET_S - (_y4_time.perf_counter() - t0)))
    if any(th.is_alive() for th in ths):
        print('[y4] builds still running at the budget -> section off', file=sys.stderr)
        box = {}
    if box.get('err'):
        print(f'[y4] build errors (routes dropped):{box["err"][:600]}', file=sys.stderr)
    st = {'plans': {}}
    if box:
        try:
            plans = _y4_plans(weights, state)
        except Exception as e:
            print(f'[y4] plan setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
            plans = {}
        for (layer, m), p in plans.items():
            ext = box.get(p['key'])
            if ext is None:
                continue
            p = dict(p, ext=ext)
            try:
                ok = True
                for seed in (1, 2, 3):
                    x = _y4_probe(m, p['k'], weights[layer].device, 4400 + seed)
                    data = {'x': x, 'config': {'m': m, 'n': p['n'], 'k': p['k'], 'layer': layer}}
                    ref = _y4_parent_kernel(data, state)
                    got = _y4_launch(p, x, state['dummy'])
                    torch.cuda.synchronize()
                    ok = (ok and ref.shape == got.shape and ref.dtype == got.dtype and torch.equal(ref, got)
                          and bool(torch.isfinite(got.float()).all()))
                if ok:
                    st['plans'][(layer, m)] = p
                else:
                    print(f'[y4] {layer} m={m}: output differs from the parent route -> parent route', file=sys.stderr)
            except Exception as e:
                print(f'[y4] {layer} m={m}: check error {repr(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    state['y4'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('y4') if isinstance(state, dict) else None
    p = st['plans'].get((cfg['layer'], x.shape[0])) if (st is not None and x.ndim == 2) else None
    if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and x.data_ptr() % 128 == 0 and x.shape[1] == p['k'] and x.device == p['w'].device):
        _k_ctx_bind(x)
        return _y4_launch(p, x, state['dummy'])
    return _y4_parent_kernel(data, state)


import hashlib as _y7_hashlib
import re as _y7_re
import threading as _y7_threading
import time as _y7_time

_Y7_VAR = 'q8w6+q32x4'
_Y7_BUILD_BUDGET_S = 250.0
_Y7_FLAGS = ['-O3', '-gencode=arch=compute_90a,code=sm_90a']
_Y7_SK2_SHAPES = {'q8': ('qkv_gate', 8), 'q16': ('qkv_gate', 16), 'q32': ('qkv_gate', 32), 'u8': ('unpooler', 8),
                  'r32': ('router', 32), 'p32': ('pooler', 32), 'o32': ('o', 32),
                  'p8': ('pooler', 8), 'o8': ('o', 8), 'p16': ('pooler', 16), 'o16': ('o', 16), 'u16': ('unpooler', 16)}
_Y7_NOT_SK2_PARENT = ('p8', 'o8', 'p16', 'o16', 'u16')
_Y7_OC_SHAPES = {'o128': ('o', 128), 'o256': ('o', 256)}
_Y7_RT_SHAPES = {'r128': ('router', 128), 'r256': ('router', 256)}
_y7_parent_prepare = prepare
_y7_parent_kernel = kernel_fn

_Y7_SK2_CL = "  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);"
_Y7_SK2_W0 = "    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n"
_Y7_SK2_W1 = "        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n"
_Y7_SK2_SST = "  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n"
_Y7_ESC_BLOCK = r"""
      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (lane < M && kk >= gs0 * KST && kk < (gs0 + nst) * KST) {
          const float v = __bfloat162float(x[(size_t)lane * K + kk]);
          cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * v;
        }
      }
"""


def _y7_parse(tok):
    m = _y7_re.fullmatch(r'(q8|q16|q32|u8|r32|p32|o32|p8|o8|p16|o16|u16|r128|r256|o128|o256)((?:[uwegspx]\d*)*)', tok)
    if m is None:
        return None
    mods = dict((a, int(b) if b else 1) for a, b in _y7_re.findall(r'([uwegspx])(\d*)', m.group(2)))
    return m.group(1), mods


def _y7_sk2_source(shape, mods):
    layer, m = _Y7_SK2_SHAPES[shape]
    tokr = _sk2_tokr(m)
    by_name = {c[0]: c for c in SK2_CONFIGS}
    cfg = by_name.get(SK2_PICK.get((layer, tokr)))
    if cfg is None:
        return None
    name, clayer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
    hl, nstage = _sk2_geom(cfg, tokr)
    mt = 2 if tokr == 32 else 1
    nacc = 1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC
    if 's' in mods:
        nstage = mods['s']
        if not 2 <= nstage <= 16:
            return None
    ot = "float" if hl else "__nv_bfloat16"
    line = (f"if (cfg == 0 && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
            f"{str(not hl).lower()}, {str(hl).lower()}, {nacc}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); "
            f"return; }}")
    src = SK2_SRC.replace("@@SK2_DISPATCH@@", line)
    esc = 2 <= m <= 8 or 'g' in mods
    if esc and (hl or CL != 1):
        return None
    if esc:
        nesc = mods.get('e', ESC_WARPS)
        for a, b in (('(NSTAGE >= 4 ? 4 : NSTAGE)', str(nesc)), ('NW + (COMP ? NESC : 0)', 'NW'),
                     ('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', '')):
            if a not in src:
                return None
            src = src.replace(a, b)
        start = src.index('      int pe = 1;')
        end = src.index('\n    }\n    mbar_arrive(cbar);', start)
        src = src[:start] + _Y7_ESC_BLOCK + src[end:]
    elif 'e' in mods:
        return None
    if 'u' in mods:
        if src.count(_Y7_SK2_CL) != 1:
            return None
        src = src.replace(_Y7_SK2_CL, f"#pragma unroll {mods['u']}\n" + _Y7_SK2_CL)
    if 'w' in mods:
        n = mods['w']
        if src.count(_Y7_SK2_W0) != 1 or src.count(_Y7_SK2_W1) != 1 or src.count(_Y7_SK2_SST) < 1:
            return None
        src = src.replace(_Y7_SK2_W0, f"    for (int q = 0; q < {n}; ++q) bulk_g2s(sbase + XBY + q * (WBY / {n}), "
                                      f"wsrc + (size_t)gs0 * wstride + q * (WBY / {n}), WBY / {n}, full0);\n")
        src = src.replace(_Y7_SK2_W1, f"        for (int q = 0; q < {n}; ++q) bulk_g2s(s0 + XBY + q * (WBY / {n}), "
                                      f"wsrc + (size_t)(gs0 + st) * wstride + q * (WBY / {n}), WBY / {n}, full0 + 8 * slot);\n")
        src = src.replace(_Y7_SK2_SST, _Y7_SK2_SST + f"  static_assert(WBY % (16 * {n}) == 0, \"y7 wsplit\");\n", 1)
    if 'x' in mods:
        n = mods['x']
        a0 = '    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);\n'
        a1 = '        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);\n'
        a2 = 'PK ? (uint32_t)M : (uint32_t)TOKR, UPS);'
        if CL != 1 or (WSK * UPW) % n or src.count(a0) != 1 or src.count(a1) != 1 or src.count(a2) != 1:
            return None
        src = src.replace(a0, f'    if (!(dgv & 4)) for (int q = 0; q < {n}; ++q) tma_load_3d(sbase + q * (UPS / {n}) * XU, &xmap, full0, 0, 0, '
                              f'gs0 * UPS + q * (UPS / {n}));\n')
        src = src.replace(a1, f'        if (!(dgv & 4)) for (int q = 0; q < {n}; ++q) tma_load_3d(s0 + q * (UPS / {n}) * XU, &xmap, '
                              f'full0 + 8 * slot, 0, 0, (gs0 + st) * UPS + q * (UPS / {n}));\n')
        src = src.replace(a2, f'PK ? (uint32_t)M : (uint32_t)TOKR, UPS / {n});')
    if 'p' in mods:
        pa = '    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");\n    mbar_init(full0, 1);\n'
        xa = '    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);\n'
        if CL != 1 or src.count(pa) != 1 or src.count(xa) != 1:
            return None
        src = src.replace(pa, '    mbar_init(full0, 1);\n')
        if mods['p'] == 1:
            src = src.replace(xa, '    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");\n' + xa)
    return dict(kind='sk2', layer=layer, m=m, tokr=tokr, name=name, esc=esc, hl=hl,
                src=CUDA_SRC.replace("@@MBAR@@", MBAR_HELPERS).replace("@@BODY@@", "") + MAP_SRC + src)


_Y7_U2_PRO = """  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u2_mbar_init(fullb + 8 * i, 1); u2_mbar_init(emptyb + 8 * i, NWG); }
    u2_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
"""
_Y7_U2_PRO_NEW = """  if (tid == 0) {   // y7: full barriers first, then the first ring stages, then everything else
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) u2_mbar_init(fullb + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < QS && i < nk; ++i) {
@@BODY@@
    }
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    for (int i = 0; i < QS; ++i) u2_mbar_init(emptyb + 8 * i, NWG);
    u2_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
"""
_Y7_U2_LOOP_HEAD = """  if (warp == 4 * NWG) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
"""
_Y7_U2_BODY = """        const int s = i % QS;
        if (i >= QS) u2_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        u2_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        if (PK) {   // tile-contiguous pre-swizzled [rt][kb][hi | lo] (NWG == 1): one 16 KB bulk copy
          u2_bulk(st, wp + ((size_t)rt * 128 + kb) * (size_t)W_BYTES, W_BYTES, fb);
        } else {
          u2_tma2d(st, &mapW, fb, kb * 64, rt * BM);
          u2_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        }
        u2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
"""
_Y7_U2_BULK = "          u2_bulk(st, wp + ((size_t)rt * 128 + kb) * (size_t)W_BYTES, W_BYTES, fb);\n"

_Y7_U1_PRO = """  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u1r_mbar_init(fullb + 8 * i, 1); u1r_mbar_init(emptyb + 8 * i, 1); }
    u1r_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
"""
_Y7_U1_PRO_NEW = """  if (tid == 0) {   // y7: full barriers first, then the first ring stages, then everything else
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) u1r_mbar_init(fullb + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < QS && i < nk; ++i) {
@@BODY@@
    }
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    for (int i = 0; i < QS; ++i) u1r_mbar_init(emptyb + 8 * i, 1);
    u1r_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
"""
_Y7_U1_LOOP_HEAD = """  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
"""
_Y7_U1_BODY = """        const int s = i % QS;
        if (i >= QS) u1r_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = (abl & 128) ? sp + i * S : kb0 + i;
        if constexpr ((abl & 16) != 0) { u1r_mbar_arrive(fb); continue; }
        u1r_mbar_expect(fb, ((abl & 32) ? 0 : W_BYTES) + ((abl & 64) ? 0 : BN * 128));
        if constexpr (PACKW) {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(st), "l"(wp + ((size_t)rt * 128 + kb) * W_BYTES), "r"(W_BYTES), "r"(fb) : "memory");
        } else if constexpr (!(abl & 32)) {
          u1r_tma2d(st, &mapW, fb, kb * 64, rt * BM);
          u1r_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        }
        if constexpr (!(abl & 64)) u1r_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
"""
_Y7_U1_BULK = """          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(st), "l"(wp + ((size_t)rt * 128 + kb) * W_BYTES), "r"(W_BYTES), "r"(fb) : "memory");
"""


def _y7_rt_transform(src, mods, pro, pro_new, head, body, bulk, bulk_new):
    for a in (pro, head + body, bulk):
        if src.count(a) != 1:
            return None
    if 'w' in mods:
        nb = bulk_new(mods['w'])
        body2 = body.replace(bulk, nb)
        src = src.replace(head + body, head + body2)
        body = body2
    if 'e' in mods:
        src = src.replace(head + body, head.replace("for (int i = 0; i < nk; ++i) {", "for (int i = QS; i < nk; ++i) {") + body)
        src = src.replace(pro, pro_new.replace("@@BODY@@", body.rstrip("\n")))
    return src


def _y7_rt_source(shape, mods):
    if shape == 'r128':
        def nb(n):
            return (f"          for (int q = 0; q < {n}; ++q) u2_bulk(st + q * (W_BYTES / {n}), wp + ((size_t)rt * 128 + kb) * "
                    f"(size_t)W_BYTES + q * (W_BYTES / {n}), W_BYTES / {n}, fb);\n")
        src = _y7_rt_transform(_u2_source(), mods, _Y7_U2_PRO, _Y7_U2_PRO_NEW, _Y7_U2_LOOP_HEAD, _Y7_U2_BODY, _Y7_U2_BULK, nb)
        return None if src is None else dict(kind='u2', layer='router', m=128, src=src)

    def nb1(n):
        return (f"          for (int q = 0; q < {n}; ++q) asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                f"[%0], [%1], %2, [%3];\" :: \"r\"(st + q * (W_BYTES / {n})), \"l\"(wp + ((size_t)rt * 128 + kb) * W_BYTES + "
                f"q * (W_BYTES / {n})), \"r\"(W_BYTES / {n}), \"r\"(fb) : \"memory\");\n")
    src = _y7_rt_transform(_u1_source(), mods, _Y7_U1_PRO, _Y7_U1_PRO_NEW, _Y7_U1_LOOP_HEAD, _Y7_U1_BODY, _Y7_U1_BULK, nb1)
    a = "template<int BN, int QS, int ABL>\nint u1r_launch_t("
    if src is None or src.count(a) != 1:
        return None
    src = src.replace(a, "template<int BN, int QS, int ABL>\nstatic int u1r_launch_t(")
    return dict(kind='u1', layer='router', m=256, src=src)


_Y7_OC_BULK = ('      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" '
               ':: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n')


def _y7_oc_source(shape, mods):
    if set(mods) - {'w'}:
        return None
    if shape == 'o128':
        src, fn, kind = _oc_olayer_source([_OC_OL_CONFIG]), 'ol_launch_t', 'ol'
    else:
        src, fn, kind = _oc_rl_source([_OC_RL_CONFIG]), 'rl_launch_t', 'rl'
    a = "template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nint " + fn + "("
    if src.count(a) != 1 or src.count(_Y7_OC_BULK) != 1:
        return None
    src = src.replace(a, a.replace("\nint ", "\nstatic int "))
    n = mods.get('w', 1)
    if n > 1:
        src = src.replace(_Y7_OC_BULK, f'      static_assert(AB % (16 * {n}) == 0, "y7 wsplit");\n      for (int q = 0; q < {n}; ++q) '
                          'asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" '
                          f':: "r"(base+s*SB+q*(AB/{n})),"l"(src+q*(AB/{n})),"r"(AB/{n}),"r"(full+s*8),"l"(pw) : "memory");\n')
    layer, m = _Y7_OC_SHAPES[shape]
    return dict(kind=kind, layer=layer, m=m, src=src)


def _y7_build(spec):
    src = spec['src']
    h = _y7_hashlib.sha256(src.encode()).hexdigest()[:16]
    if spec['kind'] == 'sk2':
        cpp = ('#include <torch/extension.h>\n' + next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2(')) + '\n'
               + next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l))
        return load_inline('y7sk2_' + h, cpp, cuda_sources=src, functions=['sk2'], no_implicit_headers=True,
                           extra_cuda_cflags=_Y7_FLAGS, verbose=False)
    if spec['kind'] == 'u2':
        major, minor = torch.cuda.get_device_capability()
        return load_inline('y7u2_' + h, "#include <torch/extension.h>\nvoid u2rk(at::Tensor, at::Tensor, at::Tensor, at::Tensor, "
                           "at::Tensor, int64_t, int64_t, int64_t);\n", cuda_sources=src, functions=['u2rk'],
                           no_implicit_headers=True, verbose=False,
                           extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a'])
    if spec['kind'] == 'ol':
        return load_inline('y7ol_' + h, _OC_OLAYER_CPP, cuda_sources=src, functions=['ol_launch'],
                           extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
                           no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    if spec['kind'] == 'rl':
        return load_inline('y7rl_' + h, _OC_RL_CPP, cuda_sources=src, functions=['rl_launch'],
                           extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
                           no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    return load_inline('y7u1_' + h, _U1_CPP, cuda_sources=src, functions=['u1r_launch'],
                       extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _y7_bg(box, key, spec):
    try:
        box[key] = _y7_build(spec)
    except Exception as e:
        box['err'] = box.get('err', '') + f' {key}: {repr(e)[:300]}'


def _y7_specs():
    specs = {}
    for tok in [t for t in str(_Y7_VAR).split('+') if t]:
        p = _y7_parse(tok)
        if p is None:
            print(f'[y7] bad variant token {tok!r} ignored', file=sys.stderr)
            continue
        shape, mods = p
        try:
            spec = (_y7_sk2_source(shape, mods) if shape in _Y7_SK2_SHAPES else
                    _y7_oc_source(shape, mods) if shape in _Y7_OC_SHAPES else _y7_rt_source(shape, mods))
        except Exception as e:
            print(f'[y7] {tok}: source error {repr(e)[:200]}', file=sys.stderr)
            spec = None
        if spec is None:
            print(f'[y7] {tok}: source anchors not found -> parent route', file=sys.stderr)
            continue
        key = (spec['layer'], spec['m'])
        if key in specs:
            print(f'[y7] {tok}: shape {key} already taken by {specs[key][0]} -> ignored', file=sys.stderr)
            continue
        specs[key] = (tok, spec)
    return specs


def _y7_probe_x(m, k, dev, seed):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
    if m >= 2:
        x[1].zero_()
        x[1, (4321 + seed) % k] = 2.0 ** -3
        x[m - 1].zero_()
        x[m - 1, (77 * seed) % k] = 2.0 ** 5
    return x


def _y7_run(p, x, n, k, state):
    if p['kind'] in ('ol', 'rl'):
        out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        fn = p['ext'].ol_launch if p['kind'] == 'ol' else p['ext'].rl_launch
        rc = fn(0, x.data_ptr(), state['oc_' + p['kind']]['weight'].data_ptr(), out.data_ptr(), x.shape[0],
                torch.cuda.current_stream().cuda_stream, 0)
        return out if rc == 0 else None
    if p['kind'] == 'sk2':
        out = torch.empty((x.shape[0], n), dtype=torch.float32 if p.get('hl') else torch.bfloat16, device=x.device)
        p['ext'].sk2(p['w'], x, out, p['tab'], p['pmax'], p['b4'], x.shape[0], n, k, 0, p['tokr'], 0, state['dummy'])
        return out
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    if p['kind'] == 'u2':
        p['ext'].u2rk(state['router_cat'], state['u2']['wp'], x, out, p['zc'], p['cfg'], p['s'], 0)
        return out
    rc = p['ext'].u1r_launch(0, state['u1']['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], _U1_SPLITS[x.shape[0]],
                             p['zc'].data_ptr(), torch.cuda.current_stream().cuda_stream, 0)
    return out if rc == 0 else None


def _y7_plan(tok, spec, ext, state, weights):
    layer, m = spec['layer'], spec['m']
    w = weights.get(layer)
    if w is None:
        return None
    k = w.shape[1]
    if spec['kind'] == 'sk2':
        ent = state.get('sk2', {}).get(spec['name'])
        if ent is None:
            print(f'[y7] {tok}: no parent sk2 stream -> parent', file=sys.stderr)
            return None
        ci, stream, tab, pmax, b4, n_rows = ent
        n = n_rows
        p = dict(kind='sk2', ext=ext, w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows, tokr=spec['tokr'], esc=spec['esc'],
                 hl=spec['hl'])
    elif spec['kind'] in ('ol', 'rl'):
        if 'weight' not in (state.get('oc_' + spec['kind']) or {}):
            print(f'[y7] {tok}: no parent {spec["kind"]} weights -> parent', file=sys.stderr)
            return None
        n = w.shape[0]
        p = dict(kind=spec['kind'], ext=ext, n=n)
    elif spec['kind'] == 'u2':
        u = state.get('u2') or {}
        r = (u.get('routes') or {}).get((layer, m))
        if r is None or 'wp' not in u:
            print(f'[y7] {tok}: parent u2 route is off -> parent', file=sys.stderr)
            return None
        n = 256
        p = dict(kind='u2', ext=ext, cfg=r[0], s=r[1], n=256, zc=torch.zeros(8, dtype=torch.int32, device=w.device))
    else:
        u = state.get('u1') or {}
        if not u.get('ok') or m not in _U1_SPLITS:
            print(f'[y7] {tok}: parent u1 route is off -> parent', file=sys.stderr)
            return None
        n = 256
        p = dict(kind='u1', ext=ext, n=256, zc=torch.zeros(4, dtype=torch.int32, device=w.device))
    wd = w[:n].double()
    _shape, _mods = _y7_parse(tok) or ('', {})
    bitwise = (spec['kind'] in ('sk2', 'ol', 'rl') and not ('e' in _mods or 'g' in _mods)
               and _shape not in _Y7_NOT_SK2_PARENT)
    for seed in (11, 22, 33):
        x = _y7_probe_x(m, k, w.device, seed)
        data = {'x': x, 'config': {'m': m, 'n': n, 'k': k, 'layer': layer}}
        ref = _y7_parent_kernel(data, state)
        got = _y7_run(p, x, n, k, state)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype or not bool(torch.isfinite(got.float()).all()):
            print(f'[y7] {tok}: launch failed or bad output -> parent', file=sys.stderr)
            return None
        if bitwise:
            if not torch.equal(ref, got):
                print(f'[y7] {tok}: not bitwise equal to the parent route -> parent', file=sys.stderr)
                return None
        else:
            r64 = x.double() @ wd.T
            e_ref = float((ref.double() - r64).norm() / r64.norm())
            e_got = float((got.double() - r64).norm() / r64.norm())
            probe_ok = m < 2 or (torch.equal(ref[1], got[1]) and torch.equal(ref[m - 1], got[m - 1]))
            if not (e_got <= 1.25 * e_ref + 1e-6 and probe_ok):
                print(f'[y7] {tok}: error {e_got:.3e} vs parent {e_ref:.3e} (probe {probe_ok}) -> parent', file=sys.stderr)
                return None
    return p


def prepare(weights):
    t0 = _y7_time.perf_counter()
    box, ths, specs = {}, [], {}
    try:
        if torch.cuda.get_device_capability() == (9, 0):
            specs = _y7_specs()
            for key, (tok, spec) in specs.items():
                ths.append(_y7_threading.Thread(target=_y7_bg, args=(box, key, spec), daemon=True))
            for th in ths:
                th.start()
    except Exception as e:
        print(f'[y7] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        ths, specs = [], {}
    state = _y7_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _Y7_BUILD_BUDGET_S - (_y7_time.perf_counter() - t0)))
    if any(th.is_alive() for th in ths):
        print('[y7] builds still running at the budget -> section off', file=sys.stderr)
        box = {}
    if box.get('err'):
        print(f'[y7] build errors (variants dropped):{box["err"][:600]}', file=sys.stderr)
    st = {'plans': {}}
    for key, (tok, spec) in specs.items():
        ext = box.get(key)
        if ext is None:
            continue
        try:
            p = _y7_plan(tok, spec, ext, state, weights)
            if p is not None:
                p['tok'] = tok
                st['plans'][key] = p
        except Exception as e:
            print(f'[y7] {tok}: check error {repr(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    state['y7'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('y7') if isinstance(state, dict) else None
    if st is not None and st['plans'] and x.ndim == 2:
        p = st['plans'].get((cfg['layer'], x.shape[0]))
        if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 128 == 0 and x.shape[1] == cfg['k']):
            _k_ctx_bind(x)
            out = _y7_run(p, x, cfg['n'], cfg['k'], state)
            if out is not None:
                return out
    return _y7_parent_kernel(data, state)


CUTLASS_LAYERS = set()
_IV_R24_CONFIGS = []
_q5_y4_sources_orig = _y4_sources


def _y4_sources():
    out = _q5_y4_sources_orig()
    out.pop('q8', None)
    return out


_q5_parent_prepare = prepare
_q5_parent_kernel = kernel_fn


def prepare(weights):
    return _q5_parent_prepare(weights)


def kernel_fn(data, state):
    cfg = data['config']
    if cfg['layer'] == 'o':
        m = data['x'].shape[0]
        w8 = state.get('y8w') if isinstance(state, dict) else None
        if w8 and m in (1, 8) and (w8['twin'].get(('o', m)) is not None or ('o', _y8_bucket(m)) in w8['linear']):
            return _y6_parent_kernel(data, state)
    return _q5_parent_kernel(data, state)


# ==== Z3 section (OKC round 9, track Z3): router m=17..32 -> U4's routertail_small (Nathen Fernandes, MIT) at MT=4 ====
# The U4 extension above already instantiates routertail_small_kernel<MT=4, S, WK> for (S, WK) = (16, 8), (8, 8), (16, 4);
# this section only routes router m=17..32 to the (S=16, WK=4) instance (256 CTAs = 16 row blocks x 16-CTA clusters, 128
# threads, whole K slice in registers, DSMEM st.async reduce) instead of the parent's sk2-hl CL3 route. No new extension, no
# new compile. Same hi+lo BF16 split as U4 (exact for any FP32 weights up to the hi/lo representation, FP32 accumulation).
# Self-checked in prepare (FP64 product, probe rows, m = 17 / 24 / 32); any failure leaves the parent route.
# Measured (tracks/Z3/LOG.md): in-process interleaved graph replays vs the parent kernel, m=32 -0.24 us (vs the mean of two
# base slots), m=17/24/31 -0.35..-0.45 us; abjudge numbers in the log. All module-level names are _z3_* / _Z3_*.
_z3_parent_prepare = prepare
_z3_parent_kernel = kernel_fn

_Z3_S, _Z3_WK = 16, 4
_Z3_MS = range(17, 33)


def _z3_launch(ext, packed, x, out):
    return ext.routertail_small(packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], _Z3_S, _Z3_WK,
                                torch.cuda.current_stream(x.device).cuda_stream, 0)


def _z3_selfcheck(ext, packed, w):
    g = torch.Generator(device=w.device)
    g.manual_seed(4321)
    for m in (32, 17, 24):
        x = torch.randn((m, 8192), device=w.device, dtype=torch.float32, generator=g).to(torch.bfloat16)
        x[3].zero_()
        x[3, 4321] = 2.0 ** -3
        x[m - 1].zero_()
        x[m - 1, 77] = 2.0 ** 5
        out = torch.full((m, 256), float("nan"), device=w.device, dtype=torch.float32)
        if _z3_launch(ext, packed, x, out):
            return False
        torch.cuda.synchronize(w.device)
        ref = x.double() @ w.double().t()
        err = ((out.double() - ref).norm() / ref.norm().clamp_min(1e-300)).item()
        rows = ((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-300))
        if not (err <= 2e-5 and bool(torch.isfinite(out).all()) and rows.max().item() <= 1e-4):
            return False
        for r in (3, m - 1):
            if ((out[r].double() - ref[r]).norm() / ref[r].norm().clamp_min(1e-300)).item() > 1e-5:
                return False
    return True


def prepare(weights):
    state = _z3_parent_prepare(weights)
    st = {"ok": False}
    try:
        u4 = state.get("u4")
        w = weights.get("router")
        if (u4 is not None and u4.get("ok") and w is not None and w.is_cuda and w.dtype == torch.float32
                and tuple(w.shape) == (256, 8192)):
            packed = u4["packed"] if (_Z3_S, _Z3_WK) == (16, 8) else _u4_pack(w.contiguous(), _Z3_S, _Z3_WK)
            if _z3_selfcheck(u4["ext"], packed, w):
                st = {"ok": True, "ext": u4["ext"], "packed": packed}
            else:
                print("[z3] router m=17..32 self-check failed -> parent route", file=sys.stderr)
    except Exception as e:
        print(f"[z3] router m=17..32 setup failed -> parent route: {repr(e)[:300]}", file=sys.stderr)
    torch.cuda.synchronize()
    state["z3"] = st
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get("z3")
    if (st is not None and st.get("ok") and x.ndim == 2 and cfg["layer"] == "router" and x.shape[0] in _Z3_MS
            and cfg["n"] == 256 and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == st["packed"].device):
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
        if _z3_launch(st["ext"], st["packed"], x, out) == 0:
            return out
    return _z3_parent_kernel(data, state)

_Y7_VAR = 'q8w6s6+q32x4+q16w6s6'


import threading as _z6_threading
import time as _z6_time

_Z6_ON = True
_Z6_MS = (2, 3, 4, 5, 6, 7, 8)
_Z6_BUILD_BUDGET_S = 250.0
_Z6_ESC_SM = r"""
      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
        const int2 e = ptab_s[pe];
        const int kk = e.x & 0xFFFF;
        if (kk >= gs0 * KST && kk < (gs0 + nst) * KST) {
          float v = 0.f;
          if (nst <= NSTAGE) {   // z6: every stage owns its own ring slot (never refilled): read x from the landed tile
            const int st = kk / KST - gs0;
            SK2_WAIT(full0 + 8 * st, 0);
            if (lane < M) {
              const int kl = kk - (gs0 + st) * KST, u = kl >> 6, kc = kl & 63;
              v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                  gbase + st * SST + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2));
            }
          } else if (lane < M) {
            v = __bfloat162float(x[(size_t)lane * K + kk]);
          }
          if (lane < M) cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * v;
        }
      }
"""
_z6_parent_prepare = prepare
_z6_parent_kernel = kernel_fn


def _z6_spec():
    spec = _y7_sk2_source('u8', {})
    if spec is None or not spec.get('esc') or spec['src'].count(_Y7_ESC_BLOCK) != 1:
        return None
    spec = dict(spec)
    spec['src'] = spec['src'].replace(_Y7_ESC_BLOCK, _Z6_ESC_SM)
    return spec


def _z6_bg(box, spec):
    try:
        box['ext'] = _y7_build(spec)
    except Exception as e:
        box['err'] = repr(e)[:400]


def _z6_check(p, w, state, m):
    """Bitwise against the parent route: 3 random+probe inputs, then one-hot rows at escaped columns (<= 64)."""
    n, k = p['n'], w.shape[1]
    xs = [_y7_probe_x(m, k, w.device, s) for s in (101, 202, 303)]
    try:
        cols = (p['tab'].reshape(-1).view(torch.int32).view(-1, 2)[:, 0] & 0xFFFF).unique()
        cols = cols[cols < k][:64].tolist()
    except Exception:
        cols = []
    for i in range(0, len(cols), m):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
        for r, c in enumerate(cols[i:i + m]):
            x[r, c] = 2.0 ** (r - 3)
        xs.append(x)
    for x in xs:
        data = {'x': x, 'config': {'m': m, 'n': n, 'k': k, 'layer': 'unpooler'}}
        ref = _z6_parent_kernel(data, state)
        got = _y7_run(p, x, n, k, state)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype or not torch.equal(ref, got):
            return False
    return True


def prepare(weights):
    t0 = _z6_time.perf_counter()
    box, th, spec = {}, None, None
    try:
        if _Z6_ON and torch.cuda.get_device_capability() == (9, 0):
            spec = _z6_spec()
            if spec is not None:
                th = _z6_threading.Thread(target=_z6_bg, args=(box, spec), daemon=True)
                th.start()
    except Exception as e:
        print(f'[z6] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        th, spec = None, None
    state = _z6_parent_prepare(weights)
    st = {'plans': {}}
    if th is not None:
        th.join(timeout=max(1.0, _Z6_BUILD_BUDGET_S - (_z6_time.perf_counter() - t0)))
        if th.is_alive():
            print('[z6] build still running at the budget -> parent route', file=sys.stderr)
            box = {}
        elif box.get('err'):
            print(f'[z6] build error -> parent route: {box["err"]}', file=sys.stderr)
    ext = box.get('ext')
    if ext is not None and spec is not None:
        try:
            ent = (state.get('sk2') or {}).get(spec['name'])
            w = weights.get('unpooler')
            if ent is not None and w is not None:
                ci, stream, tab, pmax, b4, n_rows = ent
                dis = state.get('disabled') or ()
                for m in _Z6_MS:
                    if _route_key('unpooler', m, 'sk2') in dis:
                        print(f'[z6] unpooler m={m}: parent sk2 route disabled -> parent', file=sys.stderr)
                        continue
                    p = dict(kind='sk2', ext=ext, w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows, tokr=spec['tokr'],
                             esc=True, hl=False)
                    if _z6_check(p, w, state, m):
                        st['plans'][('unpooler', m)] = p
                    else:
                        print(f'[z6] unpooler m={m}: not bitwise equal to the parent route -> parent', file=sys.stderr)
            else:
                print('[z6] no parent slice8 sk2 stream -> parent route', file=sys.stderr)
        except Exception as e:
            print(f'[z6] check error {repr(e)[:200]} -> parent route', file=sys.stderr)
            st = {'plans': {}}
    torch.cuda.synchronize()
    if st['plans']:
        print(f"[z6] routes: unpooler m={sorted(m for (_l, m) in st['plans'])} (pmax {next(iter(st['plans'].values()))['pmax']})",
              file=sys.stderr)
    state['z6'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('z6') if isinstance(state, dict) else None
    if st is not None and st['plans'] and x.ndim == 2:
        p = st['plans'].get((cfg['layer'], x.shape[0]))
        if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 128 == 0 and x.shape[1] == cfg['k']):
            _k_ctx_bind(x)
            out = _y7_run(p, x, cfg['n'], cfg['k'], state)
            if out is not None:
                return out
    return _z6_parent_kernel(data, state)

import hashlib as _l1_hashlib
import threading as _l1_threading
import time as _l1_time

_L1_VAR = 'q32x4g:G8'
_L1_BUILD_BUDGET_S = 250.0
_l1_parent_prepare = prepare
_l1_parent_kernel = kernel_fn

_L1_INIT = "NW + (COMP ? NESC : 0)"
_L1_ZERO = "      float* cr = corr + ew * CSZ;\n      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;\n"
_L1_TURN = "        if ((st % NESC) != ew) {"
_L1_EWAIT = "        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);\n        if ((st % NESC) != ew) {"

_L1_SKIP_OLD = ("          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;\n          __syncwarp();\n"
            "          if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n          continue;\n")
_L1_SKIP_NEW = ("          __syncwarp();\n          if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n"
            "          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;\n          continue;\n")
_L1_OWN_OLD = """        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
"""
_L1_OWN_NEW = """        for (;;) {   // l1: batches of L1B entries, table and x loads issued together (same additions, same order)
          int2 eb[L1B];
          float xv[L1B];
          bool ok[L1B];
#pragma unroll
          for (int j = 0; j < L1B; ++j) eb[j] = ptab_s[min(pe + j, cnt)];
#pragma unroll
          for (int j = 0; j < L1B; ++j) {
            const int kk = eb[j].x & 0xFFFF;
            ok[j] = (pe + j <= cnt) && kk < kend;
            xv[j] = 0.f;
            if (ok[j] && lane < M && kk >= kbeg) {
              const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
              xv[j] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                  xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2));
            }
          }
          int nv = 0;
#pragma unroll
          for (int j = 0; j < L1B; ++j) {
            if (!ok[j]) break;
            const int kk = eb[j].x & 0xFFFF;
            if (lane < M && kk >= kbeg) cr[lane * CP + (eb[j].x >> 16)] += esc_delta((uint32_t)eb[j].y, bq) * xv[j];
            ++nv;
          }
          pe += nv;
          if (nv < L1B) break;
        }
"""


def _l1_transform(src, v):
    """'S' suffix: escape warps spin-wait (mbar_wait) on the full barriers; 'W<n>': n escape warps gate the ring (the
    NESC correction copies stay; stage st -> copy st % NESC, so each copy gets the parent's additions in order)."""
    if v and v[0] == 'G':
        D = int(v[1:])
        if not 1 <= D <= 64:
            return None
        a = "      for (int st = 1; st < nst; ++st) {\n        const int slot = st % NSTAGE;\n"
        b = ("      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile(\"barrier.cluster.wait.acquire.aligned;\" ::: "
             "\"memory\");\n    return;\n  }\n  if (warp >= NW + 1) {")
        c = "      for (int pe = 1 + ew; pe <= cnt; pe += NESC) {"
        if any(src.count(t) != 1 for t in (a, b, c)):
            return None
        src = src.replace(a, a + f"        if (st == (nst - {D} > 1 ? nst - {D} : 1)) mbar_arrive(qbar);\n")
        src = src.replace(b, "      if (nst <= 1) mbar_arrive(qbar);\n" + b)
        return src.replace(c, "      mbar_wait_sleep(qbar, 0);\n" + c)
    if v and v[0] in 'HN':
        ns = int(v[1:])
        a = "#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))\n"
        if src.count(_L1_EWAIT) != 1 or src.count(a) != 1 or not 0 < ns <= 100000:
            return None
        fn = ("__device__ __forceinline__ void l1_wait(uint32_t bar, uint32_t parity) {\n"
              + ("  uint32_t ok = 0;\n  do {\n    asm volatile(\"{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;"
                 "\\n selp.u32 %0, 1, 0, p;\\n}\\n\"\n"
                 f"                 : \"=r\"(ok) : \"r\"(bar), \"r\"(parity), \"r\"({ns}u) : \"memory\");\n  }} while (!ok);\n}}\n"
                 if v[0] == 'H' else f"  while (!mbar_test(bar, parity)) __nanosleep({ns});\n}}\n"))
        return src.replace(a, a + fn).replace(_L1_EWAIT, _L1_EWAIT.replace('SK2_WAIT(', 'l1_wait('))
    if v and v[0] in 'AB':
        if 'A' in v:
            if src.count(_L1_SKIP_OLD) != 1:
                return None
            src = src.replace(_L1_SKIP_OLD, _L1_SKIP_NEW)
        if 'B' in v:
            nb = int(v.split('B')[1] or 8)
            if src.count(_L1_OWN_OLD) != 1 or nb not in (2, 4, 8, 16):
                return None
            src = f"#define L1B {nb}\n" + src.replace(_L1_OWN_OLD, _L1_OWN_NEW)
        return src
    if v.endswith('S'):
        if src.count(_L1_EWAIT) != 1:
            return None
        src = src.replace(_L1_EWAIT, _L1_EWAIT.replace('SK2_WAIT(', 'mbar_wait('))
        v = v[:-1]
    if v.startswith('W'):
        nw = int(v[1:])
        if nw not in (1, 2, 4):
            return None
        for a, b, c in ((_L1_INIT, 'NW + (COMP ? L1NW : 0)', 4),
                        ('mbar_init(cbar, 32 * NESC);', 'mbar_init(cbar, 32 * L1NW);', 2),
                        ('(NW + 1 + NESC) * 32', '(NW + 1 + L1NW) * 32', 2),
                        (_L1_ZERO, "      for (int c = ew; c < NESC; c += L1NW) "
                                   "for (int i = lane; i < TOKS * CP; i += 32) corr[c * CSZ + i] = 0.f;\n", 1),
                        (_L1_TURN, "        float* cr = corr + (st % NESC) * CSZ;\n        if ((st % L1NW) != ew) {", 1)):
            if src.count(a) != c:
                return None
            src = src.replace(a, b)
        src = f"#define L1NW {nw}\n" + src
    elif v:
        return None
    return src


def _l1_specs():
    """_L1_VAR = '+'-joined '<y7 sk2 token>:<transform>' (e.g. 'q32x4:AB8'): Y7's source for that token + our transform."""
    specs = {}
    for item in [t for t in str(_L1_VAR).split('+') if t]:
        tok, _, v = item.partition(':')
        p = _y7_parse(tok)
        if p is None or p[0] not in ('q16', 'q32') or (v.startswith('G') != ('g' in p[1])):
            continue
        base = _y7_sk2_source(*p)
        if base is None or base.get('esc') != ('g' in p[1]) or base.get('hl'):
            continue
        src = _l1_transform(base['src'], v)
        if src is None:
            continue
        spec = dict(base)
        spec['src'] = src
        specs[(spec['layer'], spec['m'])] = spec
    return specs


def _l1_build(spec):
    src = spec['src']
    h = _l1_hashlib.sha256(src.encode()).hexdigest()[:16]
    cpp = ('#include <torch/extension.h>\n' + next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2(')) + '\n'
           + next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l))
    return load_inline('l1sk2_' + h, cpp, cuda_sources=src, functions=['sk2'], no_implicit_headers=True,
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)


def _l1_bg(box, key, spec):
    try:
        box[key] = _l1_build(spec)
    except Exception as e:
        box['err'] = box.get('err', '') + f' {key}: {repr(e)[:300]}'


def _l1_y8_vetoed(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


_L1_PMAX_CAP = 44


def _l1_plan(spec, ext, state, weights):
    layer, m = spec['layer'], spec['m']
    w = weights.get(layer)
    ent = (state.get('sk2') or {}).get(spec['name'])
    if w is None or ent is None or _l1_y8_vetoed(state, (layer, m)):
        return None
    ci, stream, tab, pmax, b4, n_rows = ent
    if pmax > _L1_PMAX_CAP:
        return None
    k = w.shape[1]
    p = dict(kind='sk2', ext=ext, w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows, tokr=spec['tokr'], esc=False, hl=False)
    bitwise = not spec.get('esc')
    wd = w[:n_rows].double()
    for seed in (11, 22, 33, 44):
        x = _y7_probe_x(m, k, w.device, seed)
        data = {'x': x, 'config': {'m': m, 'n': n_rows, 'k': k, 'layer': layer}}
        ref = _l1_parent_kernel(data, state)
        got = _y7_run(p, x, n_rows, k, state)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype or not bool(torch.isfinite(got.float()).all()):
            print(f'[l1] {layer}:{m} launch failed or bad output -> parent', file=sys.stderr)
            return None
        if bitwise:
            if not torch.equal(ref, got):
                print(f'[l1] {layer}:{m} not bitwise equal to the parent route -> parent', file=sys.stderr)
                return None
        else:
            r64 = x.double() @ wd.T
            e_ref = float((ref.double() - r64).norm() / r64.norm())
            e_got = float((got.double() - r64).norm() / r64.norm())
            probe_ok = torch.equal(ref[1], got[1]) and torch.equal(ref[m - 1], got[m - 1])
            rows_ok = bool(((got.double() - r64).norm(dim=1) <= 2.0 * (ref.double() - r64).norm(dim=1) + 1e-6).all())
            if not (e_got <= 1.25 * e_ref + 1e-6 and probe_ok and rows_ok):
                print(f'[l1] {layer}:{m} error {e_got:.3e} vs parent {e_ref:.3e} (probe {probe_ok}, rows {rows_ok}) -> parent',
                      file=sys.stderr)
                return None
    return p


def prepare(weights):
    t0 = _l1_time.perf_counter()
    box, ths, specs = {}, [], {}
    try:
        if torch.cuda.get_device_capability() == (9, 0):
            specs = _l1_specs()
            for key, spec in specs.items():
                ths.append(_l1_threading.Thread(target=_l1_bg, args=(box, key, spec), daemon=True))
            for th in ths:
                th.start()
    except Exception as e:
        print(f'[l1] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        ths, specs = [], {}
    state = _l1_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _L1_BUILD_BUDGET_S - (_l1_time.perf_counter() - t0)))
    st = {'plans': {}}
    if any(th.is_alive() for th in ths):
        print('[l1] builds still running at the budget -> section off', file=sys.stderr)
        specs = {}
    if box.get('err'):
        print(f'[l1] build errors (shapes left with the parent):{box["err"][:600]}', file=sys.stderr)
    for key, spec in specs.items():
        if box.get(key) is None:
            continue
        try:
            p = _l1_plan(spec, box[key], state, weights)
            if p is not None:
                st['plans'][key] = p
        except Exception as e:
            print(f'[l1] {key} check error {repr(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    state['l1'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('l1') if isinstance(state, dict) else None
    if st is not None and st['plans'] and x.ndim == 2:
        key = (cfg['layer'], x.shape[0])
        p = st['plans'].get(key)
        if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 128 == 0 and x.shape[1] == cfg['k'] and not _l1_y8_vetoed(state, key)):
            _k_ctx_bind(x)
            out = _y7_run(p, x, cfg['n'], cfg['k'], state)
            if out is not None:
                return out
    return _l1_parent_kernel(data, state)

import hashlib as _e3_hashlib
import threading as _e3_threading
import time as _e3_time
_E3_ON = True
_E3_BUILD_BUDGET_S = 240.0
_E3_B_RANGE = (16, 100)
_E3_CFG = (8192, 2, 512, 1, 0, 0, 1)
_E3_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint e3cg(int64_t,int64_t,int64_t,int64_t,int,int64_t,int64_t,int64_t,int,int,int,int64_t,int,int64_t,int64_t,double);'
_E3_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float e3cg_esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t e3cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K, int NACC, int PERM, int RANGE, int MODE>
__global__ void __launch_bounds__(NTH + 32) e3cg_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4, const int* __restrict__ rowmap, int dlo, int dhi,
    uint32_t k02, uint32_t k13, float sc) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "e3cg: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    if (RANGE && !((int)blockIdx.x >= dlo && (int)blockIdx.x < dhi)) {
      if (lane < ROWS) red[lane][NWARP] = 0.f;
      __syncthreads();
      return;
    }
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * e3cg_esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  int orow = r0 + tid;
  if (PERM && tid < ROWS) orow = __ldg(rowmap + r0 + tid);
  float acc[ROWS][NACC];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int a = 0; a < NACC; ++a) acc[r][a] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v[NACC];
#pragma unroll
      for (int a = 0; a < NACC; ++a) v[a] = acc[r][a];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const float* xg = xf + 8 * g;
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        if (MODE == 0) {
          const uint32_t ha = e3cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
          const uint32_t hb = e3cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
          const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
          const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
          v[0 % NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0 % NACC]); v[1 % NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1 % NACC]);
          v[2 % NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2 % NACC]); v[3 % NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3 % NACC]);
          v[4 % NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4 % NACC]); v[5 % NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5 % NACC]);
          v[6 % NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6 % NACC]); v[7 % NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7 % NACC]);
        } else {
          const uint32_t c_ = cws[g];
          uint32_t r_;
          asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r_) : "r"(c_));
          const uint32_t h02 = (c_ & 0x00870087u) | k02, h13 = (c_ & 0x87008700u) | k13;
          const uint32_t g02 = (r_ & 0x00870087u) | k02, g13 = (r_ & 0x87008700u) | k13;
          v[0 % NACC] = fmaf(__uint_as_float(__byte_perm(la, h02, 0x4055)), xg[0], v[0 % NACC]);
          v[1 % NACC] = fmaf(__uint_as_float(__byte_perm(la, h13, 0x5144)), xg[1], v[1 % NACC]);
          v[2 % NACC] = fmaf(__uint_as_float(__byte_perm(la, h02, 0x6255)), xg[2], v[2 % NACC]);
          v[3 % NACC] = fmaf(__uint_as_float(__byte_perm(la, h13, 0x7344)), xg[3], v[3 % NACC]);
          v[4 % NACC] = fmaf(__uint_as_float(__byte_perm(lb, g02, 0x4055)), xg[4], v[4 % NACC]);
          v[5 % NACC] = fmaf(__uint_as_float(__byte_perm(lb, g13, 0x5144)), xg[5], v[5 % NACC]);
          v[6 % NACC] = fmaf(__uint_as_float(__byte_perm(lb, g02, 0x6255)), xg[6], v[6 % NACC]);
          v[7 % NACC] = fmaf(__uint_as_float(__byte_perm(lb, g13, 0x7344)), xg[7], v[7 % NACC]);
        }
      }
#pragma unroll
      for (int a = 0; a < NACC; ++a) acc[r][a] = v[a];
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = 0.f;
#pragma unroll
    for (int a = 0; a < NACC; ++a) v += acc[r][a];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    if (MODE == 0) v += red[tid][NWARP];
    else v = __fadd_rn(__fmul_rn(v, sc), red[tid][NWARP]);
    out[orow] = __float2bfloat16_rn(v);
  }
}
int e3cg(int64_t L, int64_t C, int64_t x, int64_t tab, int pmax, int64_t out, int64_t b4, int64_t rowmap, int dlo, int dhi,
         int n, int64_t stream, int sel, int64_t k02, int64_t k13, double sc) {
  cudaStream_t st = (cudaStream_t)stream;
  auto a0 = (const uint8_t*)L; auto a1 = (const uint8_t*)C; auto xp = (const __nv_bfloat16*)x; auto tp = (const int2*)tab;
  auto op = (__nv_bfloat16*)out; auto rm = (const int*)rowmap; const uint32_t bq = (uint32_t)b4;
  const uint32_t q02 = (uint32_t)k02, q13 = (uint32_t)k13; const float fs = (float)sc;
@CASES@
  return (int)cudaGetLastError();
}
"""
_e3_parent_prepare = prepare
_e3_parent_kernel = kernel_fn


def _e3_source():
    k, r, t, a, p, g, md = _E3_CFG
    case = (f'  if(sel==0) e3cg_kernel<{r},{t},{k},{a},{p},{g},{md}><<<n/{r},{t}+32,0,st>>>'
            f'(a0,a1,xp,tp,pmax,op,bq,rm,dlo,dhi,q02,q13,fs);')
    return _E3_SRC.replace('@CASES@', case)


def _e3_build(box, src):
    try:
        h = _e3_hashlib.sha256((_E3_CPP + src).encode()).hexdigest()[:16]
        box['ext'] = load_inline('e3cg_' + h, _E3_CPP, cuda_sources=src, functions=['e3cg'],
                                 extra_cuda_cflags=['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a'],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box['err'] = repr(e)[:300]


def _e3_parent_serves(state):
    """True if the parent serves qkv_gate m=1 with the 12-bit cgemv family (any of its configs)."""
    if not isinstance(state, dict) or 'qkv_gate' not in (state.get('cg') or {}):
        return False
    if _route_key('qkv_gate', 1, 'cgemv') in state.get('disabled', set()):
        return False
    w8 = state.get('y8w')
    if w8 and (w8['twin'].get(('qkv_gate', 1)) is not None or ('qkv_gate', _y8_bucket(1)) in w8['linear']):
        return False
    return True


def _e3_repack_codes(C):
    """cgemv code plane (byte i: s_i<<3|o_i | (s_{4+i}<<3|o_{4+i})<<4) -> cps nibble layout (lossless bit permutation)."""
    b = C.reshape(-1, 4).to(torch.int32)
    prev = b.roll(1, dims=1)
    new = (b & 0x07) | (((prev >> 7) & 1) << 3) | (b & 0x70) | (((b >> 3) & 1) << 7)
    return new.to(torch.uint8).reshape(C.shape).contiguous()


def _e3_launch(r, x, out):
    return r['ext'].e3cg(r['L'].data_ptr(), r['C'].data_ptr(), x.data_ptr(), r['tab'].data_ptr(), r['pmax'], out.data_ptr(),
                         r['base4'], r['tab'].data_ptr(), 0, 0, r['n'], torch.cuda.current_stream(x.device).cuda_stream, 0,
                         r['k02'], r['k13'], r['sc'])


def _e3_setup(ext, state, weights):
    if not _e3_parent_serves(state):
        return None, 'parent does not serve qkv_gate m=1 with cgemv'
    w = weights['qkv_gate']
    n, K = 2304, 8192
    cg = state['cg']['qkv_gate']
    if not (w.is_cuda and w.dtype == torch.bfloat16 and tuple(w.shape) == (n, K)):
        return None, 'unexpected weight'
    L, C, tab = cg['L'], cg['C'], cg['tab']
    if not (tuple(L.shape) == (n, K) and tuple(C.shape) == (n, K // 2) and L.dtype == torch.uint8 and C.dtype == torch.uint8
            and L.is_contiguous() and C.is_contiguous() and tab.dtype == torch.int32 and tab.is_contiguous()
            and tuple(tab.shape) == (n // 2, int(cg['pmax']), 2)):
        return None, 'unexpected pack layout'
    b4 = int(cg['base4'])
    B = b4 & 0xFF
    if b4 != B * BASE4_REPLICATE or not (_E3_B_RANGE[0] <= B <= _E3_B_RANGE[1]):
        return None, f'window base {B} outside {_E3_B_RANGE}'
    t = 56 - B
    r = dict(ext=ext, L=L, C=_e3_repack_codes(C), tab=tab, pmax=int(cg['pmax']), base4=b4, n=n,
             k02=0x00380038, k13=0x38003800, sc=float(2.0 ** (-2 * t)))
    wc = w.contiguous()
    ch = 1024
    for c0 in range(0, K, ch):
        xs = torch.zeros((ch, K), dtype=torch.bfloat16, device=w.device)
        xs[torch.arange(ch, device=w.device), torch.arange(c0, c0 + ch, device=w.device)] = 1.0
        got = torch.full((ch, n), float('nan'), dtype=torch.bfloat16, device=w.device)
        for i in range(ch):
            if _e3_launch(r, xs[i:i + 1], got[i:i + 1]) != 0:
                return None, 'launch failed'
        torch.cuda.synchronize()
        if not torch.equal(got, wc[:, c0:c0 + ch].t()):
            return None, f'one-hot sweep mismatch in columns {c0}..{c0 + ch - 1}'
    same_cfg = (state.get('iv_cg_choice') or {}).get('qkv_gate') == 0
    g = torch.Generator(device=w.device).manual_seed(3303)
    for trial in range(4):
        x = (torch.randn((1, K), device=w.device, generator=g) * (1.0 + 7.0 * (trial == 1))).to(torch.bfloat16)
        if trial >= 2:
            x.zero_()
            col = (517 * trial + 3) % K
            x[0, col] = 2.0 ** (-2 if trial == 2 else 3)
        outs = []
        for rep in range(2):
            out = torch.full((1, n), float('nan'), device=w.device, dtype=torch.bfloat16)
            if _e3_launch(r, x, out) != 0:
                return None, 'launch failed'
            outs.append(out)
        data = {'x': x, 'config': {'m': 1, 'n': n, 'k': K, 'layer': 'qkv_gate'}}
        par = _e3_parent_kernel(data, state)
        torch.cuda.synchronize()
        if not (torch.equal(outs[0], outs[1]) and bool(torch.isfinite(outs[0].float()).all())):
            return None, 'non-deterministic or non-finite output'
        if same_cfg and not torch.equal(outs[0], par):
            return None, 'differs from the parent route'
        ref = x.double() @ wc.double().t()
        d = outs[0].double() - ref
        if (d.norm() / ref.norm().clamp_min(1e-300)).item() > 4e-3:
            return None, 'accuracy check failed'
        if trial >= 2 and not torch.equal(outs[0].float(), (wc[:, col].float() * x[0, col].float()).to(torch.bfloat16).float().view(1, -1)):
            return None, 'probe row mismatch'
    return r, None


def prepare(weights):
    t0 = _e3_time.perf_counter()
    box = {}
    th = None
    if _E3_ON and torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
        th = _e3_threading.Thread(target=_e3_build, args=(box, _e3_source()), daemon=True)
        th.start()
    state = _e3_parent_prepare(weights)
    r = None
    if th is not None:
        th.join(max(1.0, _E3_BUILD_BUDGET_S - (_e3_time.perf_counter() - t0)))
        box = dict(box)
        ext = box.get('ext') if not th.is_alive() else None
        if 'err' in box:
            print(f"[e3] build failed, route dropped: {box['err']}", file=sys.stderr)
        elif ext is None:
            print('[e3] build not finished within the budget, route dropped', file=sys.stderr)
        if ext is not None:
            try:
                r, why = _e3_setup(ext, state, weights)
                if r is None:
                    print(f'[e3] qkv_gate m=1: {why} -> parent route', file=sys.stderr)
            except Exception as e:
                r = None
                print(f'[e3] qkv_gate m=1: setup error {repr(e)[:200]} -> parent route', file=sys.stderr)
        torch.cuda.synchronize()
    if isinstance(state, dict):
        state['e3'] = _kshare_modules({'qkv1': r})
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('e3') if isinstance(state, dict) else None
    if st and cfg['layer'] == 'qkv_gate' and x.ndim == 2 and x.shape[0] == 1:
        r = st.get('qkv1')
        if (r is not None and cfg['n'] == r['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.shape[1] == 8192 and x.data_ptr() % 16 == 0 and x.device == r['L'].device and _e3_parent_serves(state)):
            _k_ctx_bind(x)
            out = torch.empty((1, r['n']), device=x.device, dtype=torch.bfloat16)
            if _e3_launch(r, x, out) == 0:
                return out
    return _e3_parent_kernel(data, state)

# ==== E4 section (OKC round 11, track E4): cps stream-GEMV hot loop without per-stage bookkeeping (exact) ====
# Same kernel, same weight stream / escape tables, same arithmetic: the T4/X5 cps template (Nathen Fernandes MIT /
# vjeux Apache-2.0 code) with two loop-structure edits found by the Step-0 SASS census (research/CENSUS.md):
#  1. x addresses: `x0 + min(n*8 + lane/4, m-1)*K + s*64` was recomputed in 64 bits for every x load of every stage
#     (~20 IADD3/IMAD.X/LEA/LEA.HI.X per stage, S2R re-reads on o:16). Now one row pointer per token tile is formed once
#     and a running pointer is bumped by ST*64 per outer iteration (immediate offsets inside the unrolled body).
#  2. the last ST K units are peeled: the main loop's next-stage x loads and cp.async weight copies are unconditional
#     (no predicated loads -> no merge copies of the x registers), and the tail stage(s) issue no x loads. The tail keeps
#     the original guarded stage_weights(), so the cp.async commit-group count and every wait_group are unchanged.
# Only the template instances with a compile-time KU divisible by ST take the new path (all production cps routes);
# anything else compiles the original loop. Launched on the SAME prepared stream / escape tables as the production
# route (the X5 plans) and checked BITWISE against that route in prepare() (random + power-of-two probe inputs); any
# mismatch, failed or late build, or a Y8 watchdog veto (twin / F.linear) leaves the shape with the parent.
# Shapes and main-loop unroll from the gate (tracks/E4/LOG.md; abjudge vs the rebuilt unchanged template, 3 arms x 300
# reps, shuffle seeds 1234 / 777, H200 SXM judge image): pooler:8 u1 +0.09/+0.11 us, pooler:16 u1 +0.12/+0.12,
# unpooler:16 u1 +0.09/+0.11, o:16 u2 +0.14/+0.14 (all CI > 0 in both seeds; null group tied). pooler:1 (T4 route) gained
# +0.06 in both seeds but with CI > 0 in only one -> left with the parent. Unroll 2 LOSES on pooler:16 / unpooler:16.
# All module-level names are _e4_* / _E4_*. _E4_VAR: 'T' (shipped: per-shape unroll _E4_UL, default 1), 'T1' / 'T2'
# (test: main-loop unroll 1 / 2 everywhere), 'N' (test: template rebuilt unchanged), '' (section off).
import hashlib as _e4_hashlib
import threading as _e4_threading
import time as _e4_time

_E4_VAR = 'T'
_E4_UL = {('o', 16): 2}
_E4_BUILD_BUDGET_S = 250.0
_E4_FLAGS = ['-O3', '-gencode=arch=compute_90a,code=sm_90a']
_E4_SHAPES = (('pooler', 8), ('pooler', 16), ('unpooler', 16), ('o', 16))
_E4_ARMS = ('N', 'T', 'T1', 'T2')
_E4_VERBOSE = False
_e4_parent_prepare = prepare
_e4_parent_kernel = kernel_fn

_E4_A_XADDR = '          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;\n'
_E4_A_WDECL = '    int4 w[ST][RT][NL];\n    uint4 xv[ST][MT][2];\n'
_E4_A_PRO = '#pragma unroll\n    for (int s = 0; s < ST; ++s) load(s, s);\n'
_E4_A_HEAD = ('#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {\n#pragma unroll\n      for (int s = 0; s < ST; ++s) {\n'
              '        const int si = i + s;\n        if (ST == 3 && si >= KU) break;\n')
_E4_A_TAIL = '      }\n    }'
_E4_A_END = '\n\n    if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");'
_E4_A_LN = 'if (si + ST < KU) load(s, si + ST);'
_E4_A_SW = 'if constexpr (CP > 0) stage_weights(si%CP,si+CP);'

_E4_DECL = r'''    const __nv_bfloat16* e4_xr[MT];
    const __nv_bfloat16* e4_xn[MT];
#pragma unroll
    for (int n = 0; n < MT; ++n) e4_xr[n] = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K;
'''

_E4_LAMBDAS = r'''    auto e4_load_next = [&](int slot, int sn) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)sn * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = e4_xn[n] + slot * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
    auto e4_sw_u = [&](int slot, int si) {
      if constexpr (CP > 0) {
#pragma unroll
        for (int j=0; j<RT; ++j)
#pragma unroll
          for (int l=0; l<NL; ++l) {
            const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
            const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
'''

_E4_MAIN_SW = ('if constexpr (CP > 0) { if constexpr (CP <= ST) e4_sw_u(si % CP, si + CP); '
               'else stage_weights(si % CP, si + CP); }')


def _e4_tight(t, ul):
    """The cps template with the E4 loop structure (main-loop unroll ul). None if an anchor is missing."""
    for a, c in ((_E4_A_XADDR, 1), (_E4_A_WDECL, 1), (_E4_A_PRO, 1), (_E4_A_HEAD, 1), (_E4_A_END, 1), (_E4_A_LN, 2),
                 (_E4_A_SW, 1)):
        if t.count(a) != c:
            return None
    a, b = t.index(_E4_A_HEAD), t.index(_E4_A_END)
    blk = t[a:b]
    if not blk.endswith(_E4_A_TAIL) or blk.count(_E4_A_LN) != 2 or blk.count(_E4_A_SW) != 1:
        return None
    body = blk[len(_E4_A_HEAD):-len(_E4_A_TAIL)]
    main = body.replace(_E4_A_LN, 'e4_load_next(s, si + ST);').replace(_E4_A_SW, _E4_MAIN_SW)
    tail = body.replace(_E4_A_LN, '')
    loop = ('    if constexpr (CKU > 0 && CKU % ST == 0) {\n'
            '#pragma unroll\n'
            '      for (int n = 0; n < MT; ++n) e4_xn[n] = e4_xr[n] + ST * 64;\n'
            f'#pragma unroll {int(ul)}\n'
            '      for (int i = 0; i < KU - ST; i += ST) {\n'
            '#pragma unroll\n'
            '      for (int s = 0; s < ST; ++s) {\n'
            '        const int si = i + s;\n'
            + main +
            '      }\n'
            '#pragma unroll\n'
            '        for (int n = 0; n < MT; ++n) e4_xn[n] += ST * 64;\n'
            '      }\n'
            '#pragma unroll\n'
            '      for (int s = 0; s < ST; ++s) {\n'
            '        const int si = KU - ST + s;\n'
            + tail +
            '      }\n'
            '    } else {\n'
            + blk +
            '\n    }')
    t = t[:a] + loop + t[b:]
    t = t.replace(_E4_A_XADDR, '          const __nv_bfloat16* xp = e4_xr[n] + s * 64;\n')
    t = t.replace(_E4_A_WDECL, _E4_DECL + _E4_A_WDECL)
    t = t.replace(_E4_A_PRO, _E4_LAMBDAS + _E4_A_PRO)
    return t


def _e4_source(template, arm, insts_depths, ul):
    """cps template for one arm; one launch case per (instance, ring depth). None if an anchor is missing."""
    t = template
    if arm == 'N':
        anchor = "#pragma unroll 1\n    for (int i = 0; i < KU; i += ST) {"
        if t.count(anchor) != 1:
            return None
        if ul != 1:
            t = t.replace(anchor, anchor.replace('unroll 1', f'unroll {int(ul)}'))
    else:
        t = _e4_tight(t, ul)
        if t is None:
            return None
    cases = []
    for i, (inst, depth) in enumerate(insts_depths):
        full = inst if len(inst) == 14 else inst + (0,) * 7
        args = ', '.join(map(str, (*full, depth)))
        cases.append(f'case {i}: return dd_cap2_b_cpssm_launch_t<{args}>(wp,x,out,esc,m,N,K,WR,WK,KU,S,t01,u01,stream,query);')
    if t.count('@@CASES@@') != 1:
        return None
    return t.replace('@@CASES@@', '\n'.join(cases))


def _e4_unroll(arm, key):
    """Main-loop unroll per arm and shape ('N' keeps production: T4 pooler:1 unroll 1, the X5 routes unroll 2)."""
    if arm == 'T1':
        return 1
    if arm == 'T2':
        return 2
    if arm == 'T':
        return int(_E4_UL.get(key, 1))
    return 1 if key == ('pooler', 1) else 2


def _e4_specs(weights, arm):
    """{unroll: [(shape, full instance, ring depth)]} for the arm's shapes (production instances from _t4_usable)."""
    if arm not in _E4_ARMS:
        return {}
    usable = _t4_usable(weights)
    groups = {}
    for key in _E4_SHAPES:
        if key in usable:
            fi, cfg, depth = usable[key]
            groups.setdefault(_e4_unroll(arm, key), []).append((key, fi, depth))
    return groups


def _e4_bg(box, ul, src):
    try:
        name = 'e4cps_' + _e4_hashlib.sha256(src.encode()).hexdigest()[:16]
        box[ul] = load_inline(name, _NDD_CPSSM_CPP, cuda_sources=src, functions=['dd_cap2_b_cpssm_launch'],
                              extra_cuda_cflags=_E4_FLAGS, no_implicit_headers=True,
                              with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box[f'{ul}:err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _e4_vetoed(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


def _e4_prod(state, key, inst=None, depth=None):
    """The production cps plan a shape runs (T4 for pooler:1, X5 for the rest), or None (Y8 veto / BF16 twin / no plan).
    With inst/depth given, pooler:1's T4 plan must run exactly that 12-bit instance (not its BF16 twin)."""
    if not isinstance(state, dict) or _e4_vetoed(state, key):
        return None
    if key == ('pooler', 1):
        sp = ((state.get('t4') or {}).get('plans') or {}).get(key)
        if sp is not None and inst is not None:
            lst = []
            for f2, _c2, d2 in _e4_t4_usable_cache.values():
                if d2 == depth:
                    for i in (f2, _NDD_dd_cap2_b_cpssm_bf16_twin(f2)):
                        if i is not None and i not in lst:
                            lst.append(i)
            if not (0 <= sp['inst_id'] < len(lst)) or lst[sp['inst_id']] != inst:
                return None
        return sp
    return (((state.get('x5') or {}).get('cps')) or {}).get(key)


_e4_t4_usable_cache = {}


def _e4_check(sp, ext, iid, key):
    layer, m = key
    n, k = sp['rows'], _NDD_CPSSM_LAYER_K[layer]
    dev = sp['wp'].device
    for seed in (101, 202, 303, 404, 505):
        if m >= 3:
            x = _x5_probe_inputs(m, k, dev, seed)
        else:
            x = torch.randn((m, k), device=dev, generator=torch.Generator(device=dev).manual_seed(seed)).to(torch.bfloat16)
            if seed == 505:
                x.zero_()
                x[0, 4321 % k] = 2.0 ** -3
        a = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device=dev)
        b = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device=dev)
        if (_NDD_dd_cap2_b_cpssm_launch_raw(sp['ext'], sp['inst_id'], sp, x, a, n, sp['cfg'])
                or _NDD_dd_cap2_b_cpssm_launch_raw(ext, iid, sp, x, b, n, sp['cfg'])):
            return False
        torch.cuda.synchronize()
        if not (torch.equal(a.view(torch.int16), b.view(torch.int16)) and bool(torch.isfinite(b.float()).all())):
            return False
    return True


def prepare(weights):
    t0 = _e4_time.perf_counter()
    arm = str(_E4_VAR)
    groups, box, ths, srcs = {}, {}, [], {}
    try:
        if arm in _E4_ARMS and torch.cuda.get_device_capability() == (9, 0):
            groups = _e4_specs(weights, arm)
        for ul, lst in groups.items():
            src = _e4_source(_NDD_CPSSM_CUDA_TEMPLATE, arm, [(fi, d) for _, fi, d in lst], ul)
            if src is None:
                raise RuntimeError('cps template anchor not found')
            srcs[ul] = src
            th = _e4_threading.Thread(target=_e4_bg, args=(box, ul, src), name=f"e4_{arm}_{ul}", daemon=True)
            th.start()
            ths.append(th)
    except Exception as e:
        print(f"[e4] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        groups = {}
    state = _e4_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _E4_BUILD_BUDGET_S - (_e4_time.perf_counter() - t0)))
    late = any(th.is_alive() for th in ths)
    box = dict(box)
    plans = {}
    try:
        _e4_t4_usable_cache.clear()
        _e4_t4_usable_cache.update(_t4_usable(weights) if groups else {})
    except Exception:
        groups = {}
    for ul, lst in groups.items():
        try:
            if late or ul not in box:
                raise RuntimeError(f"build: {box.get(f'{ul}:err', 'not built / timed out')}")
            ext = box[ul]
            for iid, (key, fi, depth) in enumerate(lst):
                sp = _e4_prod(state, key, fi, depth)
                if sp is None:
                    continue
                if _e4_check(sp, ext, iid, key):
                    plans[key] = {'ext': ext, 'iid': iid, 'arm': arm, 'ul': ul}
                    if _E4_VERBOSE:
                        xq = torch.empty((key[1], _NDD_CPSSM_LAYER_K[key[0]]), dtype=torch.bfloat16, device=sp['wp'].device)
                        r = _NDD_dd_cap2_b_cpssm_launch_raw(ext, iid, sp, xq, sp['wp'], sp['rows'], sp['cfg'], query=2)
                        print(f"[e4] arm {arm} {key[0]}:{key[1]} unroll {ul}: regs {r // 1000} local {r % 1000}, bitwise "
                              f"equal to the production route", file=sys.stderr)
                else:
                    print(f"[e4] {key[0]}:{key[1]} arm {arm} not bitwise equal to the production route -> parent",
                          file=sys.stderr)
        except Exception as e:
            print(f"[e4] unroll {ul} off: {str(e)[:200]}", file=sys.stderr)
    torch.cuda.synchronize()
    state['e4'] = _kshare_modules({'plans': plans})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get("e4") if isinstance(state, dict) else None
    if st and st['plans'] and x.dim() == 2:
        key = (cfg["layer"], x.shape[0])
        pl = st['plans'].get(key)
        if pl is not None:
            sp = _e4_prod(state, key)
            if (sp is not None and cfg['n'] == sp['rows'] and x.dtype == torch.bfloat16 and x.is_cuda
                    and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.shape[1] == _NDD_CPSSM_LAYER_K[cfg['layer']]
                    and x.device == sp['wp'].device):
                _k_ctx_bind(x)
                out = torch.empty((x.shape[0], cfg['n']), dtype=torch.bfloat16, device=x.device)
                if _NDD_dd_cap2_b_cpssm_launch_raw(pl['ext'], pl['iid'], sp, x, out, cfg['n'], sp['cfg']) == 0:
                    return out
    return _e4_parent_kernel(data, state)

# ==== F1 section (OKC round 12, track F1): router m=32 -> routertail<4,16,4> with the cluster handshake moved ====
# The kernel is Nathen Fernandes's routertail_small (MIT, see the third-party notice at the top of this file;
# https://github.com/NathenFernandes/muse-bf16-proj), the Z3 route for router m=17..32, copied with these edits: renamed
# (f1r_*), the number of sink CTAs P made a template parameter (shipped P=4 = production), and MODE hooks. Shipped MODE 8:
# the mbarrier init and the early barrier.cluster.arrive run BEFORE the weight / x loads instead of after them (the
# barrier.cluster.wait stays after the K-loop, before the DSMEM push). With no barrier left between the loads and the MMAs,
# ptxas keeps 14 of the 32 per-thread loads ahead of the first MMA and interleaves the rest (104 regs instead of 158):
# fewer loads queued per thread at m=32 (SASSMCA: entry -> loads issued up to 1.4 us). Same packed hi+lo BF16 weights as
# the parent (state['z3']['packed']), same MMAs, same fixed summation order -> BITWISE equal to the parent route; prepare()
# checks that on random / scaled / power-of-two probe inputs and leaves the shape with the parent otherwise.
# Gate (tracks/F1/LOG.md, abjudge vs the production kernel rebuilt in this extension, 4-5 arms x 300 reps, null tied):
# router:32 +0.327 [+0.219,+0.437] (seed 777), +0.368 [+0.242,+0.476] and +0.333 [+0.231,+0.434] (seed 1234) us.
# Measured and NOT shipped (other _F1R_VAR arms, test only): P=16 all-to-all / P=8 sinks (tie), FP32 red.add into an
# in-kernel-cleared output (NONDET; slower), handshake before the loads at m=8 (+0.05..+0.11, fails the both-seeds rule)
# and m=16 (-1.0 us: ptxas's interleave costs a second round trip there), WK=4 / split-handshake variants and a
# full-sector x fragment mapping (own weight order, _f1r_pack_fs; with or without L1::no_allocate x loads) (slower).
# All module-level names are _f1r_* / _F1R_*. Only router m=32 is intercepted; everything else goes to the parent.
import hashlib as _f1r_hashlib
import threading as _f1r_threading
import time as _f1r_time

_F1R_VAR = 'F'
_F1R_BUILD_BUDGET_S = 200.0
_F1R_VERBOSE = False
_f1r_parent_prepare = prepare
_f1r_parent_kernel = kernel_fn

_F1R_CPP = ('#include <stdint.h>\n#include <pybind11/pybind11.h>\n'
            'int f1r_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n')
_F1R_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RD __device__ __forceinline__
RD uint32_t f1r_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void f1r_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void f1r_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void f1r_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t f1r_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void f1r_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void f1r_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }

// ---- rr_small_kernel (production router m<=8 route), renamed only ----
template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void f1r_rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=f1r_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {f1r_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {f1r_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) f1r_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else f1r_push(f1r_map(f1r_smem(recv+rank*NI+v),0),sum,f1r_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();f1r_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) f1r_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

// ---- routertail_small_kernel (production router m=16 / m=17..32 routes) with P owners as a parameter ----
// MODE 0: exact (P=4 == production). MODE 1 (timing only, WRONG output): no cross-CTA reduction - each CTA stores its own
// CTA partial to the outputs it would own. MODE 2 (timing only, WRONG output): x loads skipped (B fragments = 0).
// MODE 3 (timing only, WRONG output): like MODE 1 but the mbarrier init and the cluster arrive / wait are kept.
// MODE 6: exact; the whole cluster handshake (mbarrier init, arrive, wait) runs before the first load. MODE 7: timing
// only, MODE 6's handshake + MODE 1's store (no DSMEM push).
// MODE 4: exact; the cluster wait (mbarrier-init visibility before the first remote push) moves from after the K-loop to
// right after the early arrive, i.e. before the MMAs, so it overlaps the loads instead of sitting in the tail.
template<int MT,int S,int WK,int P,int MODE>
__global__ __launch_bounds__(WK*32) void f1r_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, OWN=NI/P, PARTS=S*1;
  static_assert(NI%P==0 && NI<=WK*32, "geometry");
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+PARTS*OWN;
  const uint32_t rb=f1r_smem(sm+(PARTS*OWN+WK*NI)*16);
  // XM: x fragment mapping. 0 = production (lane c loads k c*16..c*16+15 of each 64-k unit: every x instruction uses half
  // of each 32 B sector it touches); 1 = full-sector mapping (lane c loads k c*8..c*8+7 and 32+c*8..; needs the
  // _f1r_pack_fs weight order); 2 = mapping 1 with L1::no_allocate x loads.
  constexpr int XM=(MODE==10||MODE==11)?2:(MODE==12||MODE==13)?1:0;
  constexpr bool EARLY=(MODE==6||MODE==7), EARLYARV=(EARLY||MODE==8||MODE==10||MODE==12);
  if constexpr (EARLYARV) {   // cluster handshake before any load (MODE 8: init + arrive only; the wait stays late)
    if(rank<P && tid==0) {f1r_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
    __syncthreads();
    if(rank<P && tid==0) {f1r_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
    if constexpr (EARLY) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  }
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      if constexpr (MODE==2) { xx[k][n][0]=make_uint4(0,0,0,0); xx[k][n][1]=make_uint4(0,0,0,0); }
      else if constexpr (XM==0) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
      } else {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*8;
#pragma unroll
      for(int h=0;h<2;h++) {
        if constexpr (XM==2) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*32));
        else asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*32));
      }
      }
    }
    if constexpr (MODE==9 && KU>1) {   // init + arrive after the first K unit's loads (pins only those up front)
      if(k==0) {
        if(rank<P && tid==0) {f1r_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
        __syncthreads();
        if(rank<P && tid==0) {f1r_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
      }
    }
  }
  if constexpr (MODE!=1 && !EARLYARV && !(MODE==9 && KU>1)) {
  if(rank<P && tid==0) {f1r_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  __syncthreads();
  if(rank<P && tid==0) {f1r_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  if constexpr (MODE==4) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");   // off the critical path
  }
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  if constexpr (MODE==3) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if constexpr (MODE==1 || MODE==3 || MODE==7) {
    if(tid<NI && tid/OWN==rank) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int k=0;k<WK;k++) f1r_add(sum,part[k*NI+tid]);
      const int v=tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
    return;
  } else {
  if constexpr (MODE!=4 && !EARLY) asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  if(tid<NI) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) f1r_add(sum,part[k*NI+tid]);
    const int dst=tid/OWN,local=tid%OWN;
    f1r_push(f1r_map(f1r_smem(recv+rank*OWN+local),dst),sum,f1r_map(rb,dst));
  }

  if(rank<P && tid<OWN) {
    f1r_wait(rb,0);
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<PARTS;k++) f1r_add(sum,recv[k*OWN+tid]);
    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
  }
  }
}

// ---- red variant (NONDETERMINISTIC summation order): no cross-CTA DSMEM hop. Each CTA reduces its WK warp partials in
// shared memory, transposes them to [token][16 rows], and adds its 16-row x m tile into the FP32 output with 16 B
// red.add.v4.f32 (V4) or scalar red.add (else). The output is cleared inside the kernel: rank r of each cluster zeroes
// 1/16 of its row block's tile right after warp 0 issued its loads, then warp 0 arrives on the cluster barrier with
// RELEASE semantics; every thread waits (acquire) on that barrier only after its K-loop, before its first add, so the
// clear is ordered before every add of the cluster (the row block's whole tile belongs to one cluster).
template<int MT,int S,int WK,int V4>
__global__ __launch_bounds__(WK*32) void f1r_red_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32, NQ=MT*8*4, ZQ=NQ/S, TP=20;
  static_assert(NQ%S==0 && ZQ<=32 && NI<=WK*32 && NQ<=WK*32, "geometry");
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* part=(float4*)sm;
  float* T=(float*)(part+WK*NI);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(warp==0) {
    if(lane<ZQ) {
      const int q=rank*ZQ+lane,tk=q>>2,qd=q&3;
      if(tk<m) asm volatile("st.global.v4.f32 [%0], {%1,%1,%1,%1};" ::"l"(out+tk*256+row+qd*4),"f"(0.f):"memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" :::"memory");
  } else {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  }
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  if constexpr (V4) {
    if(tid<NI) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int k=0;k<WK;k++) f1r_add(sum,part[k*NI+tid]);
      const int ln=tid%32,tok=(tid/32)*8+(ln&3)*2,r=ln>>2;
      T[tok*TP+r]=sum.x;T[(tok+1)*TP+r]=sum.y;T[tok*TP+r+8]=sum.z;T[(tok+1)*TP+r+8]=sum.w;
    }
    __syncthreads();
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
    if(tid<NQ) {
      const int tk=tid>>2,qd=tid&3;
      if(tk<m) {
        const float4 v=*reinterpret_cast<const float4*>(T+tk*TP+qd*4);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     ::"l"(out+tk*256+row+qd*4),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w):"memory");
      }
    }
  } else {
    asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
    if(tid<NI) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int k=0;k<WK;k++) f1r_add(sum,part[k*NI+tid]);
      const int ln=tid%32,tok=(tid/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){atomicAdd(out+tok*256+wr,sum.x);atomicAdd(out+tok*256+wr+8,sum.z);}
      if(tok+1<m){atomicAdd(out+(tok+1)*256+wr,sum.y);atomicAdd(out+(tok+1)*256+wr+8,sum.w);}
    }
  }
}

template<typename F>
static int f1r_go(F fn,int S,int WK,int bytes,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,bool& configured) {
  if(!configured){
    if(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)) return -3;
    if(cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1)) return -4;
    configured=true;
  }
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+(int)fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={(unsigned)S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}

template<int MT,int S,int WK>
int f1r_rr_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  static bool configured=false;
  return f1r_go(f1r_rr_small_kernel<MT,S,WK>,S,WK,(S+WK)*MT*512+16,w,x,out,m,stream,query,configured);
}
template<int MT,int S,int WK,int V4>
int f1r_red_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  static bool configured=false;
  return f1r_go(f1r_red_kernel<MT,S,WK,V4>,S,WK,WK*MT*512+MT*8*20*4,w,x,out,m,stream,query,configured);
}
template<int MT,int S,int WK,int P,int MODE>
int f1r_rt_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  static bool configured=false;
  return f1r_go(f1r_kernel<MT,S,WK,P,MODE>,S,WK,(S/P+WK)*MT*512+16,w,x,out,m,stream,query,configured);
}

int f1r_launch(int inst,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  switch(inst) {
@CASES@
  }
  return -99;
}
"""

_F1R_INST = [
    ('rr', 1, 16, 8, 1, 0),
    ('rt', 1, 16, 8, 16, 0),
    ('rt', 2, 16, 8, 4, 0),
    ('rt', 2, 16, 8, 16, 0),
    ('rt', 4, 16, 4, 4, 0),
    ('rt', 4, 16, 4, 16, 0),
    ('rt', 1, 16, 8, 4, 1),
    ('rt', 2, 16, 8, 4, 1),
    ('rt', 4, 16, 4, 4, 1),
    ('rt', 1, 16, 8, 4, 2),
    ('rt', 2, 16, 8, 4, 2),
    ('rt', 4, 16, 4, 4, 2),
    ('rt', 1, 16, 8, 8, 0),
    ('rt', 2, 16, 8, 8, 0),
    ('rt', 4, 16, 4, 8, 0),
    ('rt', 1, 16, 8, 16, 4),
    ('rt', 2, 16, 8, 16, 4),
    ('rt', 4, 16, 4, 16, 4),
    ('rt', 1, 16, 8, 4, 4),
    ('rt', 2, 16, 8, 4, 4),
    ('rt', 4, 16, 4, 4, 4),
    ('rt', 1, 16, 8, 4, 3),
    ('rt', 2, 16, 8, 4, 3),
    ('rt', 4, 16, 4, 4, 3),
    ('red', 1, 16, 8, 0, 1),
    ('red', 2, 16, 8, 0, 1),
    ('red', 4, 16, 4, 0, 1),
    ('red', 1, 16, 8, 0, 0),
    ('red', 2, 16, 8, 0, 0),
    ('red', 4, 16, 4, 0, 0),
    ('rt', 1, 16, 8, 4, 6),
    ('rt', 2, 16, 8, 4, 6),
    ('rt', 4, 16, 4, 4, 6),
    ('rt', 1, 16, 8, 4, 7),
    ('rt', 2, 16, 8, 4, 7),
    ('rt', 4, 16, 4, 4, 7),
    ('rt', 1, 16, 8, 16, 6),
    ('rt', 2, 16, 8, 16, 6),
    ('rt', 4, 16, 4, 16, 6),
    ('rt', 1, 16, 8, 4, 8),
    ('rt', 2, 16, 8, 4, 8),
    ('rt', 4, 16, 4, 4, 8),
    ('rt', 1, 16, 8, 16, 8),
    ('rt', 2, 16, 8, 16, 8),
    ('rt', 4, 16, 4, 16, 8),
    ('rt', 4, 16, 8, 4, 8),
    ('rt', 4, 16, 4, 4, 9),
    ('rt', 2, 16, 4, 4, 0),
    ('rt', 2, 16, 4, 4, 8),
    ('rt', 2, 16, 4, 4, 9),
    ('rt', 1, 16, 4, 4, 8),
    ('rt', 1, 16, 4, 4, 9),
    ('rt', 4, 16, 4, 4, 10),
    ('rt', 4, 16, 4, 4, 11),
    ('rt', 4, 16, 4, 4, 12),
    ('rt', 2, 16, 8, 4, 11),
    ('rt', 2, 16, 8, 4, 13),
    ('rt', 1, 16, 8, 4, 11),
    ('rt', 2, 16, 8, 4, 10),
    ('rt', 1, 16, 8, 4, 10),
]
_F1R_ARMS = {
    'N': {8: 0, 16: 2, 32: 4},
    'A': {8: 1, 16: 3, 32: 5},
    'H': {8: 12, 16: 13, 32: 14},
    'X': {8: 6, 16: 7, 32: 8},
    'Y': {8: 9, 16: 10, 32: 11},
    'W': {8: 15, 16: 16, 32: 17},
    'V': {8: 18, 16: 19, 32: 20},
    'X2': {8: 21, 16: 22, 32: 23},
    'R': {8: 24, 16: 25, 32: 26},
    'RS': {8: 27, 16: 28, 32: 29},
    'E': {8: 30, 16: 31, 32: 32},
    'EX2': {8: 33, 16: 34, 32: 35},
    'EA': {8: 36, 16: 37, 32: 38},
    'L': {8: 39, 16: 40, 32: 41},
    'LA': {8: 42, 16: 43, 32: 44},
    'G1': {8: 50, 16: 47, 32: 45},
    'G2': {8: 51, 16: 48, 32: 46},
    'G3': {16: 49},
    'H1': {8: 57, 16: 55, 32: 52},
    'H2': {8: 59, 16: 56, 32: 53},
    'H3': {16: 58, 32: 54},
    'F': {32: 41},
}
_F1R_TOL = ('G1', 'G2', 'G3', 'H1', 'H2', 'H3')
_F1R_NONDET = ('R', 'RS')
_F1R_TIMING_ONLY = ('X', 'Y', 'X2', 'EX2')


def _f1r_source():
    cases = []
    used = set(_F1R_ARMS.get(_F1R_VAR, {}).values())
    for i, (kind, mt, s, wk, p, mode) in enumerate(_F1R_INST):
        if i not in used:
            continue
        if kind == 'rr':
            cases.append(f'  case {i}: return f1r_rr_t<{mt},{s},{wk}>(w,x,out,m,stream,query);')
        elif kind == 'red':
            cases.append(f'  case {i}: return f1r_red_t<{mt},{s},{wk},{mode}>(w,x,out,m,stream,query);')
        else:
            cases.append(f'  case {i}: return f1r_rt_t<{mt},{s},{wk},{p},{mode}>(w,x,out,m,stream,query);')
    return _F1R_CUDA.replace('@CASES@', '\n'.join(cases))


def _f1r_build(box):
    try:
        src = _f1r_source()
        digest = _f1r_hashlib.sha256((_F1R_CPP + src).encode()).hexdigest()[:16]
        box['ext'] = load_inline('f1r_router_' + digest, _F1R_CPP, cuda_sources=src, functions=['f1r_launch'],
                                 extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box['err'] = repr(e)[:300]


def _f1r_pack_fs(w, s, wk):
    """Same hi + lo planes as _u4_pack, with the k order inside each 64-k unit matched to the full-sector x mapping
    (XM 1/2): k_local = qh*32 + c*8 + ql*4 + c2*2 + d for MMA step q = 2*qh + ql, lane c, A-fragment pair c2, element d."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 2, 4, 2, 2, 2)
        return v.permute(0, 3, 4, 6, 2, 5, 7, 1, 8).reshape(16, 128, 4, 32, 8)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


def _f1r_xm(inst):
    return _F1R_INST[inst][0] == 'rt' and _F1R_INST[inst][5] in (10, 11, 12, 13)


def _f1r_packed(state, inst):
    """The parent routes' own packed hi+lo weights for this instance's (S, WK) (None -> the parent keeps the shape)."""
    key = 'z3' if _F1R_INST[inst][3] == 4 else 'u4'
    st = state.get(key) if isinstance(state, dict) else None
    if not st or not st.get('ok') or st.get('packed') is None:
        return None
    return st['packed']


def _f1r_launch(ext, inst, packed, x, out):
    return ext.f1r_launch(inst, packed.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                          torch.cuda.current_stream(x.device).cuda_stream, 0)


def _f1r_check(ext, inst, packed, state, w, m):
    """Bitwise equal to the parent route on random + probe inputs, and within the router tolerance of FP64."""
    g = torch.Generator(device=w.device)
    g.manual_seed(9100 + m)
    for trial in range(3):
        x = torch.randn((m, 8192), device=w.device, dtype=torch.float32, generator=g)
        if trial == 1:
            x = x * torch.exp2(torch.randint(-20, 20, (m, 1), device=w.device, generator=g).float())
        x = x.to(torch.bfloat16)
        x[1].zero_()
        x[1, 4321] = 2.0 ** -3
        x[m - 1].zero_()
        x[m - 1, 77 + trial] = 2.0 ** 5
        out = torch.full((m, 256), float('nan'), device=w.device, dtype=torch.float32)
        if _f1r_launch(ext, inst, packed, x, out):
            return False
        cfg = {'m': m, 'n': 256, 'k': 8192, 'layer': 'router'}
        ref_par = _f1r_parent_kernel({'x': x, 'config': cfg}, state)
        torch.cuda.synchronize(w.device)
        if _F1R_VAR in _F1R_NONDET or _F1R_VAR in _F1R_TOL:
            dp = ((out.double() - ref_par.double()).norm() / ref_par.double().norm().clamp_min(1e-300)).item()
            if not dp <= 1e-6:
                return False
        elif not torch.equal(out, ref_par):
            return False
        ref = x.double() @ w.double().t()
        err = ((out.double() - ref).norm() / ref.norm().clamp_min(1e-300)).item()
        if not (err <= 2e-5 and bool(torch.isfinite(out).all())):
            return False
        for r in (1, m - 1):
            if ((out[r].double() - ref[r]).norm() / ref[r].norm().clamp_min(1e-300)).item() > 1e-5:
                return False
    return True


def prepare(weights):
    t0 = _f1r_time.perf_counter()
    box = {}
    w = weights.get('router') if isinstance(weights, dict) else None
    arm = _F1R_VAR
    usable = (arm in _F1R_ARMS and w is not None and w.is_cuda and w.dtype == torch.float32
              and tuple(w.shape) == (256, 8192) and torch.cuda.get_device_capability(w.device) == (9, 0))
    th = _f1r_threading.Thread(target=_f1r_build, args=(box,), name='f1r_build', daemon=True) if usable else None
    if th is not None:
        th.start()
    state = _f1r_parent_prepare(weights)
    plans, packs = {}, {}
    if th is not None:
        th.join(timeout=max(1.0, _F1R_BUILD_BUDGET_S - (_f1r_time.perf_counter() - t0)))
        if th.is_alive() or 'ext' not in box:
            print(f"[f1r] build failed / late -> parent routes: {box.get('err')}", file=sys.stderr)
        else:
            ext = box['ext']
            for m, inst in _F1R_ARMS[arm].items():
                try:
                    packed = _f1r_packed(state, inst)
                    if packed is None:
                        continue
                    if _f1r_xm(inst):
                        packed = _f1r_pack_fs(w.contiguous(), _F1R_INST[inst][2], _F1R_INST[inst][3])
                    if arm in _F1R_TIMING_ONLY or _f1r_check(ext, inst, packed, state, w, m):
                        plans[m] = inst
                        packs[inst] = packed
                        if _F1R_VERBOSE:
                            print(f"[f1r] router:{m} arm {arm} inst {inst} regs/local "
                                  f"{ext.f1r_launch(inst, 0, 0, 0, m, 0, 2)}", file=sys.stderr)
                    else:
                        print(f"[f1r] router:{m} arm {arm} not bitwise equal to the parent route -> parent",
                              file=sys.stderr)
                except Exception as e:
                    print(f"[f1r] router:{m} setup failed -> parent: {repr(e)[:200]}", file=sys.stderr)
            if plans:
                state['f1r'] = _kshare_modules({'ext': ext, 'plans': plans, 'packs': packs})
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('f1r') if isinstance(state, dict) else None
    if st is not None and cfg['layer'] == 'router' and x.ndim == 2:
        inst = st['plans'].get(x.shape[0])
        if inst is not None:
            packed = st['packs'].get(inst)
            if (packed is not None and cfg['n'] == 256 and x.shape[1] == 8192 and x.dtype == torch.bfloat16
                    and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == packed.device):
                _k_ctx_bind(x)
                out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
                if _f1r_launch(st['ext'], inst, packed, x, out) == 0:
                    return out
    return _f1r_parent_kernel(data, state)

import hashlib as _f3p_hashlib
import threading as _f3p_threading
import time as _f3p_time

_f3p_VAR = 'u1:B,u2:B'
_f3p_FAMILIES = ('u1', 'u2')
_f3p_ARMS = ('N', 'A', 'B', 'C')
_f3p_SHAPE = {'u1': ('router', 256), 'u2': ('router', 128)}
_f3p_BUILD_BUDGET_S = 250.0
_f3p_FLAGS = ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a']
_f3p_VERBOSE = False
_f3p_parent_prepare = prepare
_f3p_parent_kernel = kernel_fn


def _f3p_sub(src, old, new):
    if src is None or src.count(old) != 1:
        return None
    return src.replace(old, new)


_f3p_U1_PRO = '''  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u1r_mbar_init(fullb + 8 * i, 1); u1r_mbar_init(emptyb + 8 * i, 1); }
    u1r_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
'''
_f3p_U1_HEAD = '''  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
'''
_f3p_U1_END = '''      }
    }
    return;
  }
'''
_f3p_U1_A = '''  if (tid == 128) {   // f3p A: the producer thread initialises stage 0's barrier and issues stage 0 first
    u1r_mbar_init(fullb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < 1; ++i) {
@@BODY@@
    }
    for (int i = 1; i < QS; ++i) u1r_mbar_init(fullb + 8 * i, 1);
    for (int i = 0; i < QS; ++i) u1r_mbar_init(emptyb + 8 * i, 1);
    u1r_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
'''
_f3p_U1_SIG = ("float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt, const uint8_t* __restrict__ wp) {\n"
               "  constexpr int abl = ABL;\n")
_f3p_U1_LCHK = "  CUtensorMap mw, mx;\n"


def _f3p_u1_source(arm):
    src = _u1_source()
    lt = "template<int BN, int QS, int ABL>\nint u1r_launch_t("
    src = _f3p_sub(src, lt, lt.replace("\nint ", "\nstatic int "))
    src = _f3p_sub(src, "int u1r_launch(int id,", "int f3p_u1r_launch(int id,")
    if src is None or src.count("u1r_kernel(") != 1 or src.count("u1r_kernel<") != 1:
        return None
    src = src.replace("u1r_kernel(", "f3p_u1r_kernel(").replace("u1r_kernel<", "f3p_u1r_kernel<")
    for a in (_f3p_U1_PRO, _f3p_U1_HEAD, _f3p_U1_SIG, _f3p_U1_LCHK):
        if src.count(a) != 1:
            return None
    if arm in ('A', 'B'):
        h = src.index(_f3p_U1_HEAD) + len(_f3p_U1_HEAD)
        e = src.find(_f3p_U1_END, h)
        if e < 0:
            return None
        body = src[h:e].rstrip('\n')
        src = src.replace(_f3p_U1_HEAD, _f3p_U1_HEAD.replace('int i = 0; i < nk;', 'int i = 1; i < nk;'))
        src = src.replace(_f3p_U1_PRO, _f3p_U1_A.replace('@@BODY@@', body))
    if arm in ('B', 'C'):
        s, ntt = int(_U1_SPLITS[256]), 256 // int(_U1_CONFIG[0])
        src = src.replace(_f3p_U1_SIG, _f3p_U1_SIG.replace('int M, int S, int ntt,', 'int M, int f3p_S, int f3p_ntt,')
                          + f"  constexpr int S = {s}, ntt = {ntt};   // f3p: router m=256 geometry baked in (launcher checks)\n")
        src = src.replace(_f3p_U1_LCHK, f"  if (S != {s} || ntt != {ntt}) return -7;   // f3p: geometry baked into the kernel\n"
                          + _f3p_U1_LCHK)
    return src



_f3p_U2_PRO = '''  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { u2_mbar_init(fullb + 8 * i, 1); u2_mbar_init(emptyb + 8 * i, NWG); }
    u2_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
'''
_f3p_U2_HEAD = '''  if (warp == 4 * NWG) {   // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
'''
_f3p_U2_A = '''  if (tid == 4 * NWG * 32) {   // f3p A: the producer thread initialises stage 0's barrier and issues stage 0 first
    u2_mbar_init(fullb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < 1; ++i) {
@@BODY@@
    }
    for (int i = 1; i < QS; ++i) u2_mbar_init(fullb + 8 * i, 1);
    for (int i = 0; i < QS; ++i) u2_mbar_init(emptyb + 8 * i, NWG);
    u2_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
'''
_f3p_U2_SIG = ("const char* __restrict__ wp, float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {\n"
               "  constexpr int BM = 64 * NWG,")
_f3p_U2_LCHK = "  const int grid = (256 / (64 * NWG)) * ntt * S;\n"
_f3p_U2_S, _f3p_U2_NTT = 16, 2


def _f3p_u2_source(arm):
    src = _u2_source()
    for a, b in (("void u2rk(at::Tensor Wc,", "void f3p_u2rk(at::Tensor Wc,"),):
        src = _f3p_sub(src, a, b)
    if src is None or src.count("u2_kernel(") != 1 or src.count("u2_kernel<") != 2:
        return None
    if src.count("template <int NWG, int BN, int QS, int RED, int PK>\nstatic void u2_launch(") != 1:
        return None
    src = src.replace("u2_kernel(", "f3p_u2_kernel(").replace("u2_kernel<", "f3p_u2_kernel<")
    for a in (_f3p_U2_PRO, _f3p_U2_HEAD, _f3p_U2_SIG, _f3p_U2_LCHK):
        if src.count(a) != 1:
            return None
    if arm in ('A', 'B'):
        h = src.index(_f3p_U2_HEAD) + len(_f3p_U2_HEAD)
        e = src.find(_f3p_U1_END, h)
        if e < 0:
            return None
        body = src[h:e].rstrip('\n')
        src = src.replace(_f3p_U2_HEAD, _f3p_U2_HEAD.replace('int i = 0; i < nk;', 'int i = 1; i < nk;'))
        src = src.replace(_f3p_U2_PRO, _f3p_U2_A.replace('@@BODY@@', body))
    if arm in ('B', 'C'):
        src = src.replace(_f3p_U2_SIG, _f3p_U2_SIG.replace('int M, int S, int ntt,', 'int M, int f3p_S, int f3p_ntt,')
                          .replace('  constexpr int BM', f'  constexpr int S = {_f3p_U2_S}, ntt = {_f3p_U2_NTT};   '
                                   '// f3p: router m=128 geometry baked in (launcher checks)\n  constexpr int BM'))
        src = src.replace(_f3p_U2_LCHK, _f3p_U2_LCHK + f'  TORCH_CHECK(S == {_f3p_U2_S} && ntt == {_f3p_U2_NTT}, '
                          '"f3p u2: geometry baked into the kernel");\n')
    return src


def _f3p_source(fam, arm):
    try:
        if arm not in _f3p_ARMS:
            return None
        if fam == 'u1':
            return _f3p_u1_source(arm)
        if fam == 'u2':
            return _f3p_u2_source(arm)
    except Exception as e:
        print(f"[f3p] {fam} {arm}: source error {repr(e)[:200]}", file=sys.stderr)
    return None


def _f3p_famarm(fam, arm):
    return arm if arm in _f3p_ARMS and fam in _f3p_FAMILIES else ''


_f3p_CPP = {
    'u1': ('#include <pybind11/pybind11.h>\n#include <stdint.h>\n'
           'int f3p_u1r_launch(int,int64_t,int64_t,int64_t,int,int,int64_t,int64_t,int);\n'),
    'u2': ('#include <torch/extension.h>\n'
           'void f3p_u2rk(at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t);\n'),
}
_f3p_FN = {'u1': 'f3p_u1r_launch', 'u2': 'f3p_u2rk'}


def _f3p_ext_name(fam, src):
    return f"f3p{fam}_" + _f3p_hashlib.sha256((_f3p_CPP[fam] + src).encode()).hexdigest()[:16]


def _f3p_build(fam, src):
    if fam == 'u2':
        return load_inline(_f3p_ext_name(fam, src), _f3p_CPP[fam], cuda_sources=src, functions=[_f3p_FN[fam]],
                           extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True,
                           verbose=False)
    return load_inline(_f3p_ext_name(fam, src), _f3p_CPP[fam], cuda_sources=src, functions=[_f3p_FN[fam]],
                       extra_cuda_cflags=_f3p_FLAGS, no_implicit_headers=True, with_pytorch_error_handling=False,
                       verbose=False)


def _f3p_bg(box, fam, src):
    try:
        box[fam] = _f3p_build(fam, src)
    except Exception as e:
        box[fam + ':err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _f3p_arm(fam):
    """'u1:B,u2:B' -> the arm of one family ('' = off: the shape stays with the parent)."""
    var = str(_f3p_VAR)
    arm = dict(t.split(':', 1) for t in var.split(',') if ':' in t).get(fam, '') if ':' in var else var
    return arm if arm in _f3p_ARMS and fam in _f3p_FAMILIES else ''


def _f3p_vetoed(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


def _f3p_run(p, x, state):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    if p['fam'] == 'u2':
        p['ext'].f3p_u2rk(state['router_cat'], state['u2']['wp'], x, out, p['zc'], p['cfg'], p['s'], 0)
        return out
    rc = p['ext'].f3p_u1r_launch(0, state['u1']['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                                 _U1_SPLITS[x.shape[0]], p['zc'].data_ptr(), torch.cuda.current_stream().cuda_stream, 0)
    return out if rc == 0 else None


def _f3p_probe_x(m, k, dev, seed):
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
    x[1].zero_()
    x[1, (4321 + seed) % k] = 2.0 ** -3
    x[m - 1].zero_()
    x[m - 1, (77 * seed) % k] = 2.0 ** 5
    return x


def _f3p_plan(fam, arm, ext, state, weights):
    layer, m = _f3p_SHAPE[fam]
    w = weights.get(layer)
    if w is None or _f3p_vetoed(state, (layer, m)):
        return None
    if fam == 'u2':
        u = state.get('u2') or {}
        r = (u.get('routes') or {}).get((layer, m))
        if r is None or 'wp' not in u or 'router_cat' not in state or r[0] != 0 or r[1] != _f3p_U2_S:
            return None
        p = dict(fam=fam, ext=ext, n=256, cfg=r[0], s=r[1], zc=torch.zeros(8, dtype=torch.int32, device=w.device))
    else:
        u = state.get('u1') or {}
        if not u.get('ok') or 'wp' not in u or _U1_SPLITS.get(m) != 8:
            return None
        p = dict(fam=fam, ext=ext, n=256, zc=torch.zeros(4, dtype=torch.int32, device=w.device))
    k = w.shape[1]
    wd = w[:p['n']].double()
    for seed in (11, 22, 33, 44):
        x = _f3p_probe_x(m, k, w.device, seed)
        data = {'x': x, 'config': {'m': m, 'n': p['n'], 'k': k, 'layer': layer}}
        ref = _f3p_parent_kernel(data, state)
        got = _f3p_run(p, x, state)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype or not bool(torch.isfinite(got.float()).all()):
            print(f'[f3p] {fam} {arm}: launch failed or bad output -> parent', file=sys.stderr)
            return None
        r64 = x.double() @ wd.T
        e_ref = float((ref.double() - r64).norm() / r64.norm())
        e_got = float((got.double() - r64).norm() / r64.norm())
        if not (e_got <= 1.25 * e_ref + 1e-7 and e_got < 2e-5 and torch.equal(ref[1], got[1])
                and torch.equal(ref[m - 1], got[m - 1])):
            print(f'[f3p] {fam} {arm}: error {e_got:.3e} vs parent {e_ref:.3e} -> parent', file=sys.stderr)
            return None
    return p


def prepare(weights):
    t0 = _f3p_time.perf_counter()
    box, ths, srcs = {}, [], {}
    try:
        if torch.cuda.get_device_capability() == (9, 0):
            for fam in _f3p_FAMILIES:
                arm = _f3p_arm(fam)
                if not arm:
                    continue
                src = _f3p_source(fam, arm)
                if src is None:
                    print(f'[f3p] {fam} {arm}: source anchors not found -> parent', file=sys.stderr)
                    continue
                srcs[fam] = (arm, src)
                th = _f3p_threading.Thread(target=_f3p_bg, args=(box, fam, src), name=f'f3p_{fam}', daemon=True)
                th.start()
                ths.append(th)
    except Exception as e:
        print(f'[f3p] setup failed, section off: {repr(e)[:200]}', file=sys.stderr)
        srcs = {}
    state = _f3p_parent_prepare(weights)
    for th in ths:
        th.join(timeout=max(1.0, _f3p_BUILD_BUDGET_S - (_f3p_time.perf_counter() - t0)))
    late = {th.name[4:] for th in ths if th.is_alive()}
    box = dict(box)
    plans = {}
    for fam, (arm, src) in srcs.items():
        if fam in late or fam not in box:
            print(f"[f3p] {fam} {arm}: build {box.get(fam + ':err', 'timed out')} -> parent", file=sys.stderr)
            continue
        try:
            p = _f3p_plan(fam, arm, box[fam], state, weights)
            if p is not None:
                p['arm'] = arm
                plans[_f3p_SHAPE[fam]] = p
                if _f3p_VERBOSE:
                    print(f'[f3p] {fam} arm {arm}: active (checked against the parent route)', file=sys.stderr)
        except Exception as e:
            print(f'[f3p] {fam} {arm}: check error {repr(e)[:200]} -> parent', file=sys.stderr)
    torch.cuda.synchronize()
    state['f3p'] = _kshare_modules({'plans': plans})
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('f3p') if isinstance(state, dict) else None
    if st and st['plans'] and x.dim() == 2:
        p = st['plans'].get((cfg['layer'], x.shape[0]))
        if (p is not None and cfg['n'] == 256 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.shape[1] == 8192 and cfg['k'] == 8192):
            _k_ctx_bind(x)
            out = _f3p_run(p, x, state)
            if out is not None:
                return out
    return _f3p_parent_kernel(data, state)

import hashlib as _f5y_hashlib
import threading as _f5y_threading
import time as _f5y_time

_F5Y_VAR = 'XPE'
_F5Y_KEY = ('unpooler', 128)
_F5Y_BUILD_BUDGET_S = 250.0
_F5Y_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_F5Y_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int f5yu_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
_F5Y_VERBOSE = False
_f5y_parent_prepare = prepare
_f5y_parent_kernel = kernel_fn

_F5Y_A_BARS = '  const uint32_t fullb = sbase + YU_OFF_B, emptyb = fullb + 8 * YU_QS;\n'
_F5Y_A_INIT = ('  if (tid == 0) {\n'
               '    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n'
               '    for (int i = 0; i < YU_QS; ++i) { yu_init(fullb + 8 * i, 1); yu_init(emptyb + 8 * i, 2 + YU_NCWE); }\n'
               '    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n'
               '  }\n'
               '  __syncthreads();\n')
_F5Y_A_PLOOP = ('      for (int i = 0; i < nk; ++i) {\n'
                '        const int s = i % YU_QS;\n'
                '        if (i >= YU_QS) yu_wait(emptyb + 8 * s, ((i / YU_QS) - 1) & 1);\n')
_F5Y_A_SEND = ('    uint32_t rem;\n'
               '    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(rbase), "r"(sp ^ 1));\n'
               '#define YU_SEND(J0) _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) { const int j = (J0) + jl; \\\n'
               '      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(rem + (uint32_t)((jl * 256 + tid) * 16)), \\\n'
               '                   "f"(d[4 * j]), "f"(d[4 * j + 1]), "f"(d[4 * j + 2]), "f"(d[4 * j + 3]) : "memory"); }\n'
               '    if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) }\n'
               '#undef YU_SEND\n'
               '  }\n'
               '  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n'
               '  if (warp >= 8) return;\n')
_F5Y_A_HELP = '@@WGMMA@@\n'
_F5Y_X_HELP = r"""XD void yu_wait_cl(uint32_t b, uint32_t ph) {   // f5 X: a local barrier completed by the partner CTA
  asm volatile("{\n.reg .pred P1;\nYUWC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@!P1 bra YUWC_%=;\n}\n"
               :: "r"(b), "r"(ph) : "memory");
}
"""
_F5Y_RENAMES = (('yu_kernel', 'f5yu_kernel', 3), ('y2u_launch_t', 'f5yu_launch_t', 2), ('int y2u_launch(', 'int f5yu_launch(', 1))

_F5Y_X_INIT = ('  if (tid == 0) {\n'
               '    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n'
               '    for (int i = 0; i < YU_QS; ++i) { yu_init(fullb + 8 * i, 1); yu_init(emptyb + 8 * i, 2 + YU_NCWE); }\n'
               '    yu_init(recvb, 1);\n'
               '    yu_expect(recvb, 32768);   // f5 X: the partner pushes 8 x 256 x 16 B into this CTA\'s receive buffer\n'
               '    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n'
               '  }\n'
               '  __syncthreads();\n'
               '  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");   // inits fenced above; waited on before any remote op\n')
_F5Y_X_SEND = ('    uint32_t rem, rbar;\n'
               '    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(rbase), "r"(sp ^ 1));\n'
               '    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(recvb), "r"(sp ^ 1));\n'
               '    asm volatile("barrier.cluster.wait;" ::: "memory");   // the partner has started: its receive barrier is initialised\n'
               '#define YU_SEND(J0) _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) { const int j = (J0) + jl; \\\n'
               '      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" \\\n'
               '                   :: "r"(rem + (uint32_t)((jl * 256 + tid) * 16)), "r"(__float_as_uint(d[4 * j])), \\\n'
               '                   "r"(__float_as_uint(d[4 * j + 1])), "r"(__float_as_uint(d[4 * j + 2])), \\\n'
               '                   "r"(__float_as_uint(d[4 * j + 3])), "r"(rbar) : "memory"); }\n'
               '    if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) }\n'
               '#undef YU_SEND\n'
               '    yu_wait_cl(recvb, 0);   // the partner\'s 32 KB half has landed in this CTA\'s receive buffer\n'
               '  }\n'
               '  if (warp >= 8) { asm volatile("barrier.cluster.wait;" ::: "memory"); return; }\n')


def _f5y_rename(t):
    for a, b, c in _F5Y_RENAMES:
        if t.count(a) != c:
            return None
        t = t.replace(a, b)
    return t


def _f5y_raw(var):
    """_Y2_SRC with this variant's edits (before Y2's @@ substitutions), or None if an anchor is missing / unknown var."""
    t = _f5y_rename(_Y2_SRC)
    if t is None:
        return None
    var = str(var)
    if var == 'B':
        return t
    toks = []
    i = 0
    while i < len(var):
        if var[i] in 'XPE':
            toks.append(var[i])
            i += 1
        else:
            return None
    if not toks or len(set(toks)) != len(toks):
        return None
    for a in (_F5Y_A_BARS, _F5Y_A_INIT, _F5Y_A_PLOOP, _F5Y_A_SEND):
        if t.count(a) != 1:
            return None
    if 'E' in toks and 'X' not in toks:
        return None
    if 'X' in toks:
        if t.count(_F5Y_A_HELP) != 1:
            return None
        t = t.replace(_F5Y_A_HELP, _F5Y_X_HELP + _F5Y_A_HELP)
        t = t.replace(_F5Y_A_BARS, _F5Y_A_BARS + '  const uint32_t recvb = fullb + 16 * YU_QS;   // f5 X: receive barrier\n'
                                                 '  static_assert(16 * YU_QS + 8 <= 128, "barrier region");\n')
        t = t.replace(_F5Y_A_INIT, _F5Y_X_INIT)
        t = t.replace(_F5Y_A_SEND, _F5Y_X_SEND)
    if 'E' in toks:
        c0 = '    asm volatile("bar.sync 2, %0;" :: "n"(YU_B2) : "memory");   // the correctors\' corr tile is complete\n'
        c1 = '    // accumulator (W row wg*64'
        snd = '    if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) }\n'
        if t.count(c0) != 1 or t.count(c1) != 1 or t.count(snd) != 1 or not (t.index(c0) < t.index(c1) < t.index(snd)):
            return None
        blk = t[t.index(c0):t.index(c1)]
        t = t.replace(blk, '')
        t = t.replace(snd, '    const bool f5e = (sl0 == 0xFFu) && (sl1 == 0xFFu);   // f5 E: no escaped row: push before bar 2\n'
                           '    if (f5e) { if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) } }\n' + blk +
                           '    if (!f5e) { if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) } }\n')
    if 'P' in toks:
        fence = '    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n'
        if t.count(fence) != 1:
            return None
        pf = '    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n'
        s0 = ('    {   // f5 P: ring stage 0 issued by thread 0 before __syncthreads\n'
              '      uint64_t pw0, px0;\n'
              '      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));\n'
              '      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));\n'
              '      yu_expect(fullb, YU_CB + YU_XBY);\n'
              '      yu_bulk(sbase, wp + ((size_t)rt * YU_KB + kb0) * (size_t)YU_CB, YU_CB, fullb, pw0);\n'
              '      yu_tma(sbase + YU_WSL, &mapX, fullb, kb0 * 64, 0, px0);\n'
              '    }\n')
        if t.count(pf) != 1 or t.index(pf) > t.index(fence):
            return None
        t = t.replace(fence, fence + s0)
        t = t.replace(_F5Y_A_PLOOP, _F5Y_A_PLOOP.replace('for (int i = 0; i < nk; ++i)', 'for (int i = 1; i < nk; ++i)'))
    return t


def _f5y_source(var):
    t = _f5y_raw(var)
    return None if t is None else _y2_source(t)


def _f5y_bg(box, src):
    try:
        name = 'f5yu_' + _f5y_hashlib.sha256((src + ' '.join(_F5Y_FLAGS)).encode()).hexdigest()[:16]
        box['ext'] = load_inline(name, _F5Y_CPP, cuda_sources=src, functions=['f5yu_launch'], no_implicit_headers=True,
                                 with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_F5Y_FLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _f5y_launch(ext, u, x, out):
    return ext.f5yu_launch(u["id"], u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                           torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])


def _f5y_route(state):
    """The Y2 route this section re-launches (None: no Y2 route, or a Y8 watchdog decision for the shape)."""
    if not isinstance(state, dict):
        return None
    w8 = state.get('y8w')
    if w8 and (w8['twin'].get(_F5Y_KEY) is not None or (_F5Y_KEY[0], _y8_bucket(_F5Y_KEY[1])) in w8['linear']):
        return None
    return ((state.get('y2') or {}).get('routes') or {}).get(_F5Y_KEY)


def _f5y_check(u, w, ext):
    """Bitwise equality with the production yu kernel (which passed Y2's FP64 / one-hot self-check) on random rows,
    one-hot power-of-two rows on escaped and random columns, and x = 0."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(5150)
    u16 = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = u["b4"] & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()[:96]
    del u16, e7
    cols = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:128 - int(esc_cols.numel())]])
    xs = [torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    oh = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
    p = torch.randint(-3, 4, (128,), device=dev, generator=g).double()
    oh[torch.arange(128, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
    xs += [oh, torch.zeros((128, k), dtype=torch.bfloat16, device=dev)]
    for x in xs:
        a = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        c = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        if _y2_launch(u, x, a) != 0 or _f5y_launch(ext, u, x, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if not (torch.equal(a.view(torch.int16), c.view(torch.int16)) and bool(torch.isfinite(c.float()).all())):
            return False
    return True


def prepare(weights):
    t0 = _f5y_time.perf_counter()
    var = str(_F5Y_VAR)
    box, th = {}, None
    try:
        if var not in ('', 'N') and torch.cuda.get_device_capability() == (9, 0):
            src = _f5y_source(var)
            if src is None:
                raise RuntimeError(f'variant {var!r}: anchor not found')
            th = _f5y_threading.Thread(target=_f5y_bg, args=(box, src), name='f5y_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[f5y] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _f5y_parent_prepare(weights)
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _F5Y_BUILD_BUDGET_S - (_f5y_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            u = _f5y_route(state)
            w = weights.get(_F5Y_KEY[0])
            if u is not None and w is not None:
                if _f5y_check(u, w.contiguous(), box['ext']):
                    plan = {'ext': box['ext'], 'var': var}
                else:
                    print(f"[f5y] variant {var} not bitwise equal to the production yu route -> parent", file=sys.stderr)
        except Exception as e:
            print(f"[f5y] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _F5Y_VERBOSE:
        print(f"[f5y] var {var}: {'ON' if plan else 'off'} ({_f5y_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['f5y'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('f5y') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if pl is not None and x.dim() == 2 and (cfg["layer"], x.shape[0]) == _F5Y_KEY:
        u = _f5y_route(state)
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _f5y_launch(pl['ext'], u, x, out) == 0:
                return out
    return _f5y_parent_kernel(data, state)

import hashlib as _p64_hashlib
import threading as _p64_threading
import time as _p64_time

_P64_ON = True
_P64_ROUTES = {('pooler', 128): (0, 4096, 8192, 2)}
_P64_QS = 8
_P64_NSLOT = 48
_P64_MAXESC = 15
_P64_CG = 2
_P64_BUILD_BUDGET_S = 250.0
_P64_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_P64_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int p64x_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
_P64_VERBOSE = False
_p64_parent_prepare = prepare
_p64_parent_kernel = kernel_fn

_P64_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define XD __device__ __forceinline__
@@DEFS@@
XD uint64_t p6_desc(uint32_t a) {
  return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
XD void p6_init(uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
XD void p6_expect(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
XD void p6_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
XD void p6_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nP6W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra P6W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
XD void p6_wait_cl(uint32_t b, uint32_t ph) {   // a local barrier completed by the partner CTA
  asm volatile("{\n.reg .pred P1;\nP6WC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@!P1 bra P6WC_%=;\n}\n"
               :: "r"(b), "r"(ph) : "memory");
}
XD void p6_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
XD void p6_tma(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
@@WGMMA@@
constexpr int P6_QS = @@QS@@;           // ring stages (a power of two: slot / phase math stays shifts)
constexpr int P6_NSLOT = @@NSLOT@@;     // escaped rows per CTA (corr tile rows)
constexpr int P6_MAXE = @@MAXESC@@;     // escapes per block list
constexpr int P6_CB = 6208;             // one (64-row tile, k64) block: 6144 B of fragments + 64 B escape list
constexpr int P6_GS = P6_CB;            // its stride in global memory (6208: the 64 / 128 concurrent row-tile streams
                                        // must not sit a multiple of 2^17 B apart; 6144 B blocks lose ~0.8 us)
constexpr int P6_XBY = 128 * 128;       // x tile: 128 tokens x 64 k, 128B swizzle (1024-aligned)
constexpr int P6_WSL = 7168;            // W slot at the 1024-aligned stage base; the x tile follows at +P6_WSL
constexpr int P6_STB = P6_WSL + P6_XBY; // stage stride 22528
constexpr int P6_OFF_X = P6_QS * P6_STB;          // 16 KB DSMEM receive buffer (pooler)
constexpr int P6_OFF_C = P6_OFF_X + 16384;        // corr tile [NSLOT][128 tokens] FP32
constexpr int P6_OFF_B = P6_OFF_C + P6_NSLOT * 512;
constexpr int P6_SMEM = 1024 + P6_OFF_B + 256;
constexpr int P6_NCWE = 4;                        // corrector warps 9..12, each owns 32 of the 128 tokens (1 per lane)
constexpr int P6_NT = 288 + 32 * P6_NCWE;         // 8 consumer warps + producer warp + correctors
constexpr int P6_B2 = 256 + 32 * P6_NCWE;         // named barrier 2: consumers + correctors
constexpr int P6_PT = 144;                        // BF16 staging pitch (64 rows x 2 B + 16)
static_assert(P6_SMEM <= 232448 && P6_QS >= 6 && 8 * P6_PT <= 2048 && (P6_QS & (P6_QS - 1)) == 0 && P6_WSL % 1024 == 0
              && P6_WSL >= P6_CB && P6_MAXE <= 15, "smem layout");

// MODE 0: pooler (2-CTA cluster K split + WG reduction + 16 KB DSMEM push); MODE 2: unpooler (whole K, WG reduction)
template <int NN, int KK, int MODE>
__global__ void __launch_bounds__(P6_NT, 1) p64x_kernel(const __grid_constant__ CUtensorMap mapX,
    const unsigned char* __restrict__ wp, const unsigned char* __restrict__ rsl, __nv_bfloat16* __restrict__ out,
    int M, uint32_t b4, uint32_t wdec_bits) {
  extern __shared__ __align__(1024) unsigned char p6_sm[];
  constexpr bool CL = (MODE == 0);
  constexpr int KB = KK / 64;
  constexpr int nk = CL ? KB / 2 : KB;
  constexpr int QS = P6_QS;
  static_assert(nk % 4 == 0 && nk >= QS && NN % 64 == 0, "tile");
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(p6_sm);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* const gb = p6_sm + (sbase - sraw);
  const uint32_t fullb = sbase + P6_OFF_B, emptyb = fullb + 8 * QS, recvb = fullb + 16 * QS;
  const int sp = CL ? (blockIdx.x & 1) : 0, rt = CL ? (blockIdx.x >> 1) : blockIdx.x;
  const int kb0 = sp * nk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { p6_init(fullb + 8 * i, 1); p6_init(emptyb + 8 * i, 1 + (P6_CORR_ON ? P6_NCWE : 0)); }
    if (CL) { p6_init(recvb, 1); p6_expect(recvb, 16384); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    {   // ring stage 0 issued by thread 0 before __syncthreads
      uint64_t pw0, px0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
      p6_expect(fullb, P6_CB + P6_XBY);
      p6_bulk(sbase, wp + ((size_t)rt * KB + kb0) * (size_t)P6_GS, P6_CB, fullb, pw0);
      p6_tma(sbase + P6_WSL, &mapX, fullb, kb0 * 64, 0, px0);
    }
  }
  __syncthreads();
  if (CL) asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");   // inits fenced above; waited on before any remote op
  const int wg = (warp >> 2) & 1, w4 = warp & 3, t = tid & 127;
  if (warp == 8) {   // producer
    if (lane == 0) {
      uint64_t pw, px;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
      for (int i = 1; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) p6_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s;
        p6_expect(fb, P6_CB + P6_XBY);
        const int kb = kb0 + i;
        p6_bulk(sbase + s * P6_STB, wp + ((size_t)rt * KB + kb) * (size_t)P6_GS, P6_CB, fb, pw);
        p6_tma(sbase + s * P6_STB + P6_WSL, &mapX, fb, kb * 64, 0, px);
      }
    }
    if (CL) asm volatile("barrier.cluster.wait;" ::: "memory");
    return;
  }
  if (warp >= 9) {   // corrector(s): corr[slot][token] += x[token][k] * (w - wdec) for the listed escapes (Y2's code)
    const int cw = warp - 9;
    float* const corr = reinterpret_cast<float*>(gb + P6_OFF_C);
    // zero ownership == write ownership (the correctors never synchronize with each other): each lane zeros and later
    // updates only its own token's word of every slot row
    const int ta = cw * 32 + lane;
    const int ia = (((ta >> 1) & 3) * 32) + (((((ta >> 3) >> 1) ^ ((ta >> 1) & 3))) << 2) + (((ta >> 3) & 1) << 1) + (ta & 1);
#pragma unroll 4
    for (int r = 0; r < P6_NSLOT; ++r) corr[r * 128 + ia] = 0.f;
    const float nwd = -__uint_as_float(wdec_bits);
    // ring corrector, P6_CG stages per round (P64 streams a stage every ~0.22 us, half of yu's, so the correctors' fixed
    // per-round cost (barrier waits, wake-ups, fence, arrive) is paid once for P6_CG stages): wait for the round's stages,
    // accumulate their listed escapes from the staged x tiles, release them together
#pragma unroll 1
    for (int i0 = 0; i0 < (P6_CORR_ON ? nk : 0); i0 += P6_CG) {
      uint32_t any = 0u;
#pragma unroll
      for (int g = 0; g < P6_CG; ++g) {
        const int i = i0 + g, s = i % QS;
        p6_wait(fullb + 8 * s, (i / QS) & 1);
        const uint32_t* el = reinterpret_cast<const uint32_t*>(gb + s * P6_STB + 6144);
        const unsigned char* xt = gb + s * P6_STB + P6_WSL;
        const uint32_t cnt = el[0];
        any |= cnt;
        const unsigned char* const x0 = xt + ta * 128;
#pragma unroll 1
        for (uint32_t e = 0; e < cnt; ++e) {
          const uint32_t en = el[1 + e];
          const float wv = __uint_as_float(en << 16);
          const int kk = (en >> 16) & 63;
          float* const cr = corr + ((en >> 22) & 63) * 128;
          const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x0 + (((kk >> 3) ^ (ta & 7)) << 4) + ((kk & 7) << 1)));
          float c = cr[ia]; c = fmaf(xv, wv, c); c = fmaf(xv, nwd, c); cr[ia] = c;
        }
      }
      // lists without entries were only read for their counts (consumed by the loop bounds): no proxy fence for them
      if (any) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int g = 0; g < P6_CG; ++g) p6_arrive(emptyb + 8 * ((i0 + g) % QS));
      }
    }
    __threadfence_block();
    asm volatile("bar.arrive 2, %0;" :: "n"(P6_B2) : "memory");
    if (CL) asm volatile("barrier.cluster.wait;" ::: "memory");
    return;
  }
  // consumers: warpgroup wg takes stages i = wg, wg + 2, ... (64 W rows x 128 tokens each)
  const int row = w4 * 16 + (lane >> 2);   // accumulator rows row, row + 8 of the 64-row tile
  uint32_t sl0, sl1;   // this thread's two rows' corr slots (0xFF: none), loaded before the mainloop
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl0) : "l"(rsl + (size_t)blockIdx.x * 64 + row));
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(sl1) : "l"(rsl + (size_t)blockIdx.x * 64 + row + 8));
  float d[64];
#pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
  uint32_t A0[4][4], A1[4][4];
#define P6_STAGE(AR, ii) { const int s_ = (ii) % QS; p6_wait(fullb + 8 * s_, ((ii) / QS) & 1); \
    const uint32_t xb_ = sbase + s_ * P6_STB + P6_WSL; \
    const unsigned char* fb_ = gb + s_ * P6_STB + w4 * 1536 + lane * 16; \
    const uint4 q0_ = *reinterpret_cast<const uint4*>(fb_), q1_ = *reinterpret_cast<const uint4*>(fb_ + 512), q2_ = *reinterpret_cast<const uint4*>(fb_ + 1024); \
    const uint32_t lw_[8] = {q0_.x, q0_.y, q0_.z, q0_.w, q1_.x, q1_.y, q1_.z, q1_.w}; const uint32_t cw_[4] = {q2_.x, q2_.y, q2_.z, q2_.w}; \
    _Pragma("unroll") for (int k = 0; k < 4; ++k) { const uint32_t C = cw_[k], C2 = C >> 4; \
      const uint32_t H03 = ((C & 0x07070707u) + b4) | ((C & 0x08080808u) << 4); \
      const uint32_t H47 = ((C2 & 0x07070707u) + b4) | ((C2 & 0x08080808u) << 4); \
      AR[k][0] = __byte_perm(lw_[2 * k], H03, 0x5140); AR[k][1] = __byte_perm(lw_[2 * k], H03, 0x7362); \
      AR[k][2] = __byte_perm(lw_[2 * k + 1], H47, 0x5140); AR[k][3] = __byte_perm(lw_[2 * k + 1], H47, 0x7362); } \
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
    _Pragma("unroll") for (int k = 0; k < 4; ++k) p6_mma_rs(d, AR[k], p6_desc(xb_ + 32 * k)); \
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
    if (P6_WG0) { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); if (t == 0) p6_arrive(emptyb + 8 * s_); } \
    else { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
      if ((ii) >= 2 && t == 0) p6_arrive(emptyb + 8 * (((ii) - 2) % QS)); } }
#pragma unroll 1
  for (int i = wg; i < nk; i += 4) {
    P6_STAGE(A0, i);
    P6_STAGE(A1, i + 2);
  }
#undef P6_STAGE
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");
  // accumulator: row, row + 8; token 8j + (lane%4)*2 (+1), j = 0..15. Token half finished by this warpgroup:
  // pooler -> wg 0 the CTA's kept half [64sp, +64), wg 1 the half pushed to the partner; unpooler -> wg w half w.
  const int hk = CL ? (wg == 0 ? sp : (sp ^ 1)) : wg;
  // every d[] index below must be a compile-time constant (else d[] goes to local memory): branch on the half
#define P6_HSEL(hv, BODY) if (hv) { constexpr int H_ = 8; BODY } else { constexpr int H_ = 0; BODY }
  // R: two 16 KB halves in the W-fragment regions [0, 6144) of ring slots 0..5. The correctors never read those (they
  // may still be reading the x tiles / escape lists of the last stages); TMA has landed every stage. Half h, 2 KB
  // sub-chunk jl at slot 3h + jl/3, offset (jl%3) * 2048. Each warpgroup later stages its BF16 tile in the half it read.
#define P6_RSUB(h, jl) (gb + (3 * (h) + (jl) / 3) * P6_STB + ((jl) % 3) * 2048)
  asm volatile("bar.sync 1, 256;" ::: "memory");     // both warpgroups are done with the ring's W regions
  P6_HSEL(hk ^ 1, _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) {   /* hand the other warpgroup its half */
    const int j = H_ + jl;
    reinterpret_cast<float4*>(P6_RSUB(wg ^ 1, jl))[t] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]); })
  asm volatile("bar.sync 1, 256;" ::: "memory");
  P6_HSEL(hk, _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) {   /* wg 0's partial + wg 1's partial */
    const int j = H_ + jl;
    const float4 v = reinterpret_cast<const float4*>(P6_RSUB(wg, jl))[t];
    d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w; })
  const float* const corr = reinterpret_cast<const float*>(gb + P6_OFF_C);
  const int q = lane & 3;
  // corr row layout (Y2): token t = 8j + 2q + e at q*32 + (((j >> 1) ^ q) << 2) + 2*(j & 1) + e
#define P6_CORR P6_HSEL(hk, { \
    if (P6_CORR_ON && sl0 != 0xFFu) { const float* cr = corr + sl0 * 128 + q * 32; \
      _Pragma("unroll") for (int cl = 0; cl < 4; ++cl) { const int c = H_ / 2 + cl; \
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2)); \
        d[8 * c] += v.x; d[8 * c + 1] += v.y; d[8 * c + 4] += v.z; d[8 * c + 5] += v.w; } } \
    if (P6_CORR_ON && sl1 != 0xFFu) { const float* cr = corr + sl1 * 128 + q * 32; \
      _Pragma("unroll") for (int cl = 0; cl < 4; ++cl) { const int c = H_ / 2 + cl; \
        const float4 v = *reinterpret_cast<const float4*>(cr + ((c ^ q) << 2)); \
        d[8 * c + 2] += v.x; d[8 * c + 3] += v.y; d[8 * c + 6] += v.z; d[8 * c + 7] += v.w; } } })
  if (CL) {
    if (wg == 1) {   // push the partner's token half (16 KB) into its receive buffer
      uint32_t rem, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(sbase + P6_OFF_X), "r"(sp ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(recvb), "r"(sp ^ 1));
      asm volatile("barrier.cluster.wait;" ::: "memory");   // the partner has started: its receive barrier is initialised
#define P6_PUSH P6_HSEL(hk, _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) { const int j = H_ + jl; \
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" \
                     :: "r"(rem + (uint32_t)((jl * 128 + t) * 16)), "r"(__float_as_uint(d[4 * j])), \
                     "r"(__float_as_uint(d[4 * j + 1])), "r"(__float_as_uint(d[4 * j + 2])), \
                     "r"(__float_as_uint(d[4 * j + 3])), "r"(rbar) : "memory"); })
      const bool ne = (sl0 == 0xFFu) && (sl1 == 0xFFu);   // no escaped row: nothing to correct, push before bar 2
      if (ne) { P6_PUSH }
      asm volatile("bar.sync 2, %0;" :: "n"(P6_B2) : "memory");   // the correctors' corr tile is complete
      if (!ne) { P6_CORR P6_PUSH }
#undef P6_PUSH
      return;
    }
    asm volatile("bar.sync 2, %0;" :: "n"(P6_B2) : "memory");
    P6_CORR
    p6_wait_cl(recvb, 0);   // the partner's 16 KB half has landed
    asm volatile("barrier.cluster.wait;" ::: "memory");
    const float4* const X = reinterpret_cast<const float4*>(gb + P6_OFF_X);
    P6_HSEL(hk, _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) {   /* rank 0's partial + rank 1's partial */
      const int j = H_ + jl;
      const float4 v = X[jl * 128 + t];
      d[4 * j] += v.x; d[4 * j + 1] += v.y; d[4 * j + 2] += v.z; d[4 * j + 3] += v.w; })
  } else {
    asm volatile("bar.sync 2, %0;" :: "n"(P6_B2) : "memory");
    P6_CORR
  }
#undef P6_CORR
  // BF16 staging of this warpgroup's 64 tokens x 64 rows in the R half it read (8 tokens per 2 KB sub-chunk, pitch
  // 144 B), then coalesced 128 B stores per token
  asm volatile("bar.sync %0, 128;" :: "r"(3 + wg) : "memory");   // this warpgroup's reads of its R half are done
  P6_HSEL(hk, _Pragma("unroll") for (int jl = 0; jl < 8; ++jl) {
    const int j = H_ + jl;
    unsigned char* const T = P6_RSUB(wg, jl);
    const int tl = (lane & 3) * 2;
    *reinterpret_cast<__nv_bfloat16*>(T + tl * P6_PT + row * 2) = __float2bfloat16_rn(d[4 * j]);
    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * P6_PT + row * 2) = __float2bfloat16_rn(d[4 * j + 1]);
    *reinterpret_cast<__nv_bfloat16*>(T + tl * P6_PT + (row + 8) * 2) = __float2bfloat16_rn(d[4 * j + 2]);
    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * P6_PT + (row + 8) * 2) = __float2bfloat16_rn(d[4 * j + 3]); })
#undef P6_HSEL
  asm volatile("bar.sync %0, 128;" :: "r"(3 + wg) : "memory");
#pragma unroll
  for (int qq = 0; qq < 4; ++qq) {
    const int idx = t + 128 * qq, tl = idx >> 3, c = idx & 7, tok = 64 * hk + tl;
    const unsigned char* const T = P6_RSUB(wg, tl >> 3) + (tl & 7) * P6_PT + c * 16;
    if (tok < M) *reinterpret_cast<uint4*>(out + (size_t)tok * NN + rt * 64 + c * 8) = *reinterpret_cast<const uint4*>(T);
  }
#undef P6_RSUB
}

using P6Encode = decltype(&cuTensorMapEncodeTiled);
template <int NN, int KK, int MODE>
static int p64x_launch_t(int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  static P6Encode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  if (m < 1 || m > 128) return -98;
  static bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(p64x_kernel<NN, KK, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, P6_SMEM);
    if (e != cudaSuccess) return -(int)e;
    ready = true;
  }
  CUtensorMap tx;
  uint64_t dims[2] = {(uint64_t)KK, (uint64_t)m}, stride[1] = {(uint64_t)KK * 2};
  uint32_t box[2] = {64, 128}, es[2] = {1, 1};
  CUresult r = encode(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)x, dims, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return -101;
  constexpr bool CL = (MODE == 0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CL ? (NN / 64) * 2 : NN / 64); cfg.blockDim = dim3(P6_NT); cfg.dynamicSmemBytes = P6_SMEM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = CL ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, p64x_kernel<NN, KK, MODE>, tx, (const unsigned char*)wp, (const unsigned char*)rsl,
                                 (__nv_bfloat16*)out, m, (uint32_t)b4, (uint32_t)wdec_bits);
}
int p64x_launch(int id, int64_t wp, int64_t rsl, int64_t x, int64_t out, int m, int64_t stream, int64_t b4, int64_t wdec_bits) {
  switch (id) {
    case 0: return p64x_launch_t<4096, 8192, 0>(wp, rsl, x, out, m, stream, b4, wdec_bits);   // pooler (P64)
    case 1: return p64x_launch_t<8192, 4096, 2>(wp, rsl, x, out, m, stream, b4, wdec_bits);   // unpooler (U64)
    default: return -99;
  }
}
"""


def _p64_wgmma_src():
    regs = ", ".join(f"%{i}" for i in range(64))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(64))
    return ("XD void p6_mma_rs(float* d, const uint32_t (&a)[4], uint64_t b) {\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, {{%64, %65, %66, %67}}, %68, 1, 1, 1, 0;"\n'
            f'               : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')


_P64_CVAR = ''


def _p64_source():
    cv = str(_P64_CVAR or '')
    cg = 4 if '4' in cv else 1 if '1' in cv else int(_P64_CG)
    defs = f"#define P6_CORR_ON {0 if 'N' in cv else 1}\n#define P6_CG {cg}\n#define P6_WG0 {1 if 'Z' in cv else 0}\n"
    return (_P64_SRC.replace("@@WGMMA@@", _p64_wgmma_src()).replace("@@QS@@", str(int(_P64_QS)))
            .replace("@@NSLOT@@", str(int(_P64_NSLOT))).replace("@@MAXESC@@", str(int(_P64_MAXESC))).replace("@@DEFS@@", defs))


def _p64_bg(box, src):
    try:
        name = 'p64x_' + _p64_hashlib.sha256((src + ' '.join(_P64_FLAGS)).encode()).hexdigest()[:16]
        box['ext'] = load_inline(name, _P64_CPP, cuda_sources=src, functions=['p64x_launch'], no_implicit_headers=True,
                                 with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_P64_FLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _p64_pack(w, ksplit):
    """W [N, K] BF16 (N % 64 == 0, K % (64 * 4 * ksplit) == 0) -> dict(wp uint8 [N/64 * K/64 * 6208], rsl uint8
    [N/64 * ksplit * 64], b4, wdec_bits, nesc, base) or None (no window base keeps the escapes within the caps).
    Lossless (Y2's format on 64-row tiles): in-window weights (exp[7:1] in [base, base+7]) = raw low byte + 4-bit code
    (sign | exp[7:1] - base) in one warpgroup's per-thread wgmma A-fragment order; escapes are packed as wdec = bf16 bits
    (base << 8) and listed exactly (row slot, column, BF16 bits) in their block's 64 B list (count + up to 15); rsl maps
    each CTA's 64 rows to corr-tile slots (255: none). CTA = (row tile, K part) for ksplit parts."""
    n, k = w.shape
    nrt, kbn = n // 64, k // 64
    kpp = kbn // ksplit
    dev = w.device
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi = (u >> 8) & 0xFF
    e7 = hi & 0x7F
    hist = torch.bincount(e7.flatten(), minlength=128)
    b0 = int(torch.argmax(hist.unfold(0, 8, 1).sum(1)).item())
    best = None
    for base in [b0] + [b0 + dd for dd in (1, -1, 2, -2) if 0 <= b0 + dd <= 120]:
        esc = (e7 < base) | (e7 > base + 7)
        nz = esc.nonzero()
        ne = int(nz.shape[0])
        if best is not None and ne >= best[1]:
            continue
        if ne:
            rr, cc = nz[:, 0], nz[:, 1]
            blk = (rr // 64) * kbn + cc // 64
            if int(torch.bincount(blk, minlength=nrt * kbn).max().item()) > _P64_MAXESC:
                continue
            key = ((rr // 64) * ksplit + (cc // 64) // kpp) * 64 + rr % 64
            uk = torch.unique(key)
            if int(torch.bincount(uk // 64, minlength=nrt * ksplit).max().item()) > _P64_NSLOT:
                continue
        best = (base, ne)
        if ne == 0:
            break
    if best is None:
        return None
    base = best[0]
    inwin = (e7 >= base) & (e7 <= base + 7)
    code = torch.where(inwin, ((hi >> 7) << 3) | (e7 - base), torch.zeros_like(e7))
    lo = torch.where(inwin, u & 0xFF, torch.zeros_like(e7))
    del hi, e7
    perm = (0, 4, 1, 3, 7, 5, 6, 2, 8)

    def frag(tt):
        return tt.view(nrt, 4, 2, 8, kbn, 4, 2, 4, 2).permute(*perm).reshape(nrt, kbn, 128, 32)
    lo_f, co_f = frag(lo), frag(code)
    del lo, code
    co4 = co_f.view(nrt, kbn, 128, 4, 8)
    cby = co4[..., 0:4] | (co4[..., 4:8] << 4)
    lows = lo_f.view(nrt, kbn, 4, 32, 2, 16).permute(0, 1, 2, 4, 3, 5)
    cods = cby.reshape(nrt, kbn, 4, 32, 1, 16).permute(0, 1, 2, 4, 3, 5)
    frag_b = torch.cat([lows, cods], dim=3).to(torch.uint8).reshape(nrt * kbn, 6144)
    del lo_f, co_f, co4, cby, lows, cods
    nz = (~inwin).nonzero()
    del inwin
    escl = torch.zeros((nrt * kbn, 16), dtype=torch.int64, device=dev)
    rsl = torch.full((nrt * ksplit * 64,), 255, dtype=torch.int64, device=dev)
    if nz.shape[0]:
        rr, cc = nz[:, 0], nz[:, 1]
        rt, r, kb, kk = rr // 64, rr % 64, cc // 64, cc % 64
        cta = rt * ksplit + kb // kpp
        blk = rt * kbn + kb
        counts = torch.bincount(blk, minlength=nrt * kbn)
        key = cta * 64 + r
        uk, inv = torch.unique(key, sorted=True, return_inverse=True)
        first = torch.searchsorted(uk, (uk // 64) * 64)
        uslot = torch.arange(uk.numel(), device=dev) - first
        if int(counts.max().item()) > _P64_MAXESC or int(uslot.max().item()) >= _P64_NSLOT:
            return None
        rsl[uk] = uslot
        slot = uslot[inv]
        order = torch.argsort(blk * 4096 + r * 64 + kk)
        blk_s = blk[order]
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(nz.shape[0], device=dev) - start[blk_s]
        ent = u[rr, cc].to(torch.int64) | (kk << 16) | (slot << 22)
        escl[:, 0] = counts
        escl[blk_s, 1 + rank] = ent[order]
    del u
    esc_b = escl.to(torch.int32).view(torch.uint8).reshape(nrt * kbn, 64)
    wp = torch.cat([frag_b, esc_b], dim=1).contiguous().view(-1)
    return {"wp": wp, "rsl": rsl.to(torch.uint8).contiguous(), "b4": base * 0x01010101, "wdec_bits": base << 24,
            "nesc": int(nz.shape[0]), "base": base}


def _p64_launch(ext, u, x, out):
    return ext.p64x_launch(u["id"], u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                           torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])


def _p64_selfcheck(u, w, ext):
    """Random rows vs FP64 (Y2's bounds), x = 0, then one-hot rows (x = 2^p at one column; columns holding escapes
    first, then random columns) vs W's columns: bitwise except where |w| is below 2^-16 of wdec (there the FP32
    correction may round; error < 2^-20 * |x| * wdec)."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(6464)
    out = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        x = torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16)
        out.fill_(float('nan'))
        if _p64_launch(ext, u, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        torch.cuda.synchronize(dev)
        if not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        rows = float(((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())
        if not (err <= 4e-3 and rows <= 2e-2):
            return False
    x = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
    out.fill_(float('nan'))
    if _p64_launch(ext, u, x, out) != 0:
        return False
    torch.cuda.synchronize(dev)
    if not bool((out == 0).all()):
        return False
    u16 = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = u["b4"] & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()
    del u16, e7
    cols_all = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:256]])
    wdec = float(torch.tensor([u["wdec_bits"]], dtype=torch.int64).to(torch.int32).view(torch.float32)[0])
    for c0 in range(0, min(int(cols_all.numel()), 1024), 128):
        cols = cols_all[c0:c0 + 128]
        nr = int(cols.numel())
        p = torch.randint(-3, 4, (nr,), device=dev, generator=g).double()
        x = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
        x[torch.arange(nr, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
        if _p64_launch(ext, u, x, out) != 0:
            return False
        torch.cuda.synchronize(dev)
        ref = w.t()[cols].double() * (2.0 ** p)[:, None]
        got = out[:nr].double()
        bad = got != ref.to(torch.bfloat16).double()
        if bool(bad.any()):
            tiny = w.t()[cols].double().abs() < wdec * 2.0 ** -16
            if bool((bad & ~tiny).any()):
                return False
            if float((got - ref).abs().max()) > 2.0 ** -20 * 8 * wdec:
                return False
        if nr == 128 and not bool(torch.isfinite(out).all()):
            return False
    return True


def _p64_watchdog_off(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


def prepare(weights):
    t0 = _p64_time.perf_counter()
    box, th = {}, None
    try:
        if _P64_ON and torch.cuda.get_device_capability() == (9, 0):
            th = _p64_threading.Thread(target=_p64_bg, args=(box, _p64_source()), name='p64_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[p64] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _p64_parent_prepare(weights)
    routes = {}
    if th is not None:
        th.join(timeout=max(1.0, _P64_BUILD_BUDGET_S - (_p64_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            ext = box['ext']
            for key, (kid, n, k, ks) in _P64_ROUTES.items():
                try:
                    w = weights.get(key[0])
                    if _p64_watchdog_off(state, key):
                        raise RuntimeError("Y8 watchdog decision for the shape")
                    if (w is None or tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or not w.is_cuda
                            or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
                        raise RuntimeError("unsupported weights / device")
                    w = w.contiguous()
                    pk = _p64_pack(w, ks)
                    if pk is None:
                        raise RuntimeError("escapes exceed the per-block / per-CTA caps: not compressed")
                    u = {"id": kid, "n": n, "k": k, "wp": pk["wp"], "rsl": pk["rsl"], "b4": int(pk["b4"]),
                         "wdec_bits": int(pk["wdec_bits"])}
                    if not _p64_selfcheck(u, w, ext):
                        raise RuntimeError("self-check failed")
                    routes[key] = u
                except Exception as e:
                    print(f"[p64] {key[0]} m={key[1]} route off: {str(e)[:200]}", file=sys.stderr)
            plan = {'ext': ext, 'routes': routes} if routes else None
        except Exception as e:
            print(f"[p64] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    else:
        plan = None
    if _P64_VERBOSE:
        print(f"[p64] routes {sorted(routes) if plan else []} ({_p64_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['p64'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('p64') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if pl is not None and x.dim() == 2:
        u = pl['routes'].get((cfg["layer"], x.shape[0]))
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _p64_launch(pl['ext'], u, x, out) == 0:
                return out
    return _p64_parent_kernel(data, state)

_Q9_VERBOSE = False
_q9_parent_prepare = prepare
_q9_parent_kernel = kernel_fn


def _q9_p64_exact(w, u):
    """True iff every weight outside the route's exponent window [base, base + 7] is finite and rebuilt exactly as
    wdec + fl32(w - wdec) in FP32 (in-window weights are stored raw: always exact)."""
    if w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (int(u["n"]), int(u["k"])):
        return False
    base = int(u["b4"]) & 0xFF
    wdec_bits = int(u["wdec_bits"])
    if wdec_bits != base << 24 or not 0 <= base <= 120:
        return False
    e7 = (w.contiguous().view(torch.int16).to(torch.int32) >> 8) & 0x7F
    esc = (e7 < base) | (e7 > base + 7)
    del e7
    wt = w[esc].float()
    del esc
    if wt.numel() == 0:
        return True
    wdec = torch.tensor([wdec_bits], dtype=torch.int32).view(torch.float32).to(wt.device)
    delta = wt - wdec
    ok = torch.isfinite(wt) & ((wdec + delta) == wt)
    return bool(ok.all())


def prepare(weights):
    state = _q9_parent_prepare(weights)
    st = state.get("p64") if isinstance(state, dict) else None
    pl = st.get("plan") if isinstance(st, dict) else None
    if pl is not None:
        try:
            for key in list(pl["routes"]):
                if not _q9_p64_exact(weights.get(key[0]), pl["routes"][key]):
                    del pl["routes"][key]
                    print(f"[q9] p64 {key[0]} m={key[1]} route off: an escape is not rebuilt exactly in FP32",
                          file=sys.stderr)
            if not pl["routes"]:
                st["plan"] = None
        except Exception as e:
            print(f"[q9] p64 guard failed, P64 off: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            st["plan"] = None
        torch.cuda.synchronize()
    if _Q9_VERBOSE:
        pl = st.get("plan") if isinstance(st, dict) else None
        print(f"[q9] p64 routes {sorted(pl['routes']) if pl else []}", file=sys.stderr)
    return state

_Q9B_VERBOSE = False
_q9b_parent_prepare = prepare
_q9b_parent_kernel = kernel_fn


def _q9b_y2_exact(w, u):
    """True iff W is finite and every weight outside the route's exponent window [base, base + 7] is rebuilt exactly as
    wdec + fl32(w - wdec) in FP32 (in-window weights are stored raw: always exact)."""
    if w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (int(u["n"]), int(u["k"])):
        return False
    base = int(u["b4"]) & 0xFF
    wdec_bits = int(u["wdec_bits"])
    if int(u["b4"]) != base * 0x01010101 or wdec_bits != base << 24 or not 0 <= base <= 120:
        return False
    w = w.contiguous()
    if not bool(torch.isfinite(w).all()):
        return False
    e7 = (w.view(torch.int16).to(torch.int32) >> 8) & 0x7F
    esc = (e7 < base) | (e7 > base + 7)
    del e7
    wt = w[esc].float()
    del esc
    if wt.numel() == 0:
        return True
    wdec = torch.tensor([wdec_bits], dtype=torch.int32).view(torch.float32).to(wt.device)
    delta = wt - wdec
    return bool(((wdec + delta) == wt).all())


def prepare(weights):
    state = _q9b_parent_prepare(weights)
    st = state.get("y2") if isinstance(state, dict) else None
    routes = st.get("routes") if isinstance(st, dict) else None
    if routes:
        try:
            for key in list(routes):
                if not _q9b_y2_exact(weights.get(key[0]), routes[key]):
                    del routes[key]
                    print(f"[q9b] y2 {key[0]} m={key[1]} route off: W is non-finite or an escape is not rebuilt exactly "
                          f"in FP32", file=sys.stderr)
            torch.cuda.synchronize()
        except Exception as e:
            print(f"[q9b] y2 guard failed, Y2 off: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            st["routes"] = {}
    if _Q9B_VERBOSE:
        st = state.get("y2") if isinstance(state, dict) else None
        print(f"[q9b] y2 routes {sorted((st or {}).get('routes') or {})}", file=sys.stderr)
    return state

import hashlib as _rtr2_hashlib
import threading as _rtr2_threading
import time as _rtr2_time

_rtr2_VAR = 'w128:c'
_rtr2_BUILD_BUDGET_S = 250.0
_rtr2_BUILD_ALL = False
_rtr2_VERBOSE = False
_rtr2_parent_prepare = prepare
_rtr2_parent_kernel = kernel_fn

_RTR2_WK_SRC = r"""#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define UD __device__ __forceinline__
UD uint64_t rtr2_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
UD void rtr2_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
UD void rtr2_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
UD void rtr2_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
UD void rtr2_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRTR2W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RTR2W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
UD void rtr2_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
UD uint32_t rtr2_mapa(uint32_t a, uint32_t r) { uint32_t b; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r)); return b; }
UD void rtr2_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
               :: "r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
UD void rtr2_mbar_wait_cl(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRTR2C_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RTR2C_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
@@MMA@@

// Router m=128 / m=256 split-K kernel: U1's u1r (P's rk generalised; W = hi|lo pre-packed, one 16 KB bulk copy per stage,
// interleaved k splits) in F3's 'B' form (S / ntt compile-time, the producer thread issues stage 0 before the CTA barrier),
// with S and NTT as template parameters and these extra compile-time switches (ABL bits):
//   1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 / 512: as in u1r (1 no red.add, 4 no MMA: TIMING ONLY; 128 interleaved k;
//   256 ORI = x is the wgmma A operand and [hi; lo] one N = 128 B operand; 512 packed W),
//   1024 D2: hi and lo accumulate into two separate register tiles (two independent wgmma chains), summed in the epilogue.
//   2048 B32 (needs ORI): 32 W rows per CTA (W pack [8 row tiles][128 k steps][hi|lo][32][64]); the wgmma is m64n64k16 with
//        A = 64 tokens of x and B = [hi 32 rows; lo 32 rows]: half the output tile per CTA, so half the K splits (and half
//        the red.add bytes) at the same CTA count.
//   4096 PR: 2-CTA clusters pair the k splits (2j, 2j+1) of a tile; each CTA owns half of the tile's tokens, pushes the
//        other half of its FP32 partial to the partner with st.async (+ mbarrier complete_tx), adds the partner's half to
//        its own and red.adds only that half: half the red.add bytes and half the same-address depth.
//   8192 / 16384: the stage's W bulk copy is issued as 2 / 4 equal bulk copies (same bytes, same barrier).
//   32768: the stage's x tile is issued as two TMA boxes of BN/2 token rows (same bytes, same smem layout).
// grid = 4 (64-row tiles) x NTT (BN-token tiles) x S (k splits); block = 4 consumer warps + producer warp + helper warp.
template<int BN, int QS, int ABL, int S_, int NTT_>
__global__ void __launch_bounds__(192, 1) rtr2_wk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int rtr2_S, int rtr2_ntt, int* __restrict__ zcnt, const uint8_t* __restrict__ wp) {
  constexpr int abl = ABL;
  constexpr int S = S_, ntt = NTT_;
  constexpr bool PACKW = (abl & 512) != 0;
  constexpr bool ORI = (abl & 256) != 0;
  constexpr bool D2 = (abl & 1024) != 0;
  constexpr bool B32 = (abl & 2048) != 0;
  constexpr bool PR = (abl & 4096) != 0;
  static_assert(!PR || (S % 2) == 0, "PR pairs the k splits");
  static_assert(!B32 || ORI, "B32 needs ORI");
  static_assert(!ORI || BN == 64, "ORI needs BN == 64");
  static_assert(!(ORI && D2), "ORI already keeps hi / lo apart");
  static_assert(PACKW, "packed W only");
  constexpr int BM = B32 ? 32 : 64, NA = ORI ? 2 * BM / 2 : BN / 2;
  constexpr int NRTL = B32 ? 3 : 2, NRT = 1 << NRTL;   // 64-row (32-row) tiles: 4 (8)
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char u1r_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(u1r_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const uint32_t rbar = zbar + 8, rbuf = (rbar + 8 + 15u) & ~15u;   // PR: receive barrier + buffer (outside the ring)
  constexpr int NH = BN / 2, RQ = BM / 4, RECV = NH * BM * 4;     // PR: tokens per half, float4 per token row, bytes
  const int pr = PR ? (int)(blockIdx.x & 1u) : 0;
  const unsigned bx = PR ? (blockIdx.x >> 1) : blockIdx.x;
  const int rt = bx & (NRT - 1), tt = (bx >> NRTL) % ntt;
  const int sp = PR ? (int)(((bx >> NRTL) / ntt) * 2 + pr) : (int)((bx >> NRTL) / ntt);
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 128) {   // the producer thread initialises stage 0's barrier and issues stage 0 first (F3 'B')
    rtr2_mbar_init(fullb, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < 1; ++i) {
        const int s = i % QS;
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = (abl & 128) ? sp + i * S : kb0 + i;
        if constexpr ((abl & 16) != 0) { rtr2_mbar_arrive(fb); continue; }
        rtr2_mbar_expect(fb, ((abl & 32) ? 0 : W_BYTES) + ((abl & 64) ? 0 : BN * 128));
        if constexpr (!(abl & 32)) {
          constexpr int WP = (abl & 16384) ? 4 : (abl & 8192) ? 2 : 1, WPB = W_BYTES / WP;
#pragma unroll
          for (int q = 0; q < WP; ++q)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(st + q * WPB), "l"(wp + ((size_t)rt * 128 + kb) * W_BYTES + q * WPB), "r"(WPB), "r"(fb) : "memory");
        }
        if constexpr (!(abl & 64)) {
          if constexpr ((abl & 32768) != 0) {
            rtr2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
            rtr2_tma2d(st + W_BYTES + (BN / 2) * 128, &mapX, fb, kb * 64, tt * BN + BN / 2);
          } else {
            rtr2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
          }
        }
    }
    for (int i = 1; i < QS; ++i) rtr2_mbar_init(fullb + 8 * i, 1);
    for (int i = 0; i < QS; ++i) rtr2_mbar_init(emptyb + 8 * i, 1);
    rtr2_mbar_init(zbar, 1);
    if constexpr (PR) { rtr2_mbar_init(rbar, 1); rtr2_mbar_expect(rbar, RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (PR) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr ((abl & 8) != 0) if (warp == 5) { if (lane == 0) rtr2_mbar_arrive(zbar); return; }
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
        __nanosleep(64);
      }
      rtr2_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
    if (lane == 0) {
      for (int i = 1; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rtr2_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        const int kb = (abl & 128) ? sp + i * S : kb0 + i;
        if constexpr ((abl & 16) != 0) { rtr2_mbar_arrive(fb); continue; }
        rtr2_mbar_expect(fb, ((abl & 32) ? 0 : W_BYTES) + ((abl & 64) ? 0 : BN * 128));
        if constexpr (!(abl & 32)) {
          constexpr int WP = (abl & 16384) ? 4 : (abl & 8192) ? 2 : 1, WPB = W_BYTES / WP;
#pragma unroll
          for (int q = 0; q < WP; ++q)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(st + q * WPB), "l"(wp + ((size_t)rt * 128 + kb) * W_BYTES + q * WPB), "r"(WPB), "r"(fb) : "memory");
        }
        if constexpr (!(abl & 64)) {
          if constexpr ((abl & 32768) != 0) {
            rtr2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
            rtr2_tma2d(st + W_BYTES + (BN / 2) * 128, &mapX, fb, kb * 64, tt * BN + BN / 2);
          } else {
            rtr2_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
          }
        }
      }
    }
    return;
  }
  float a[NA];
  float b[D2 ? NA : 1];
#pragma unroll
  for (int j = 0; j < NA; ++j) a[j] = 0.f;
#pragma unroll
  for (int j = 0; j < (D2 ? NA : 1); ++j) b[j] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rtr2_mbar_wait(fullb + 8 * s, (i / QS) & 1);
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
    if constexpr (D2) {
#pragma unroll
      for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(b[j]) :: "memory");
    }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t wa = sbase + s * ST, xb = wa + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      if constexpr (ORI) {
        if constexpr (!(abl & 4)) {
          if constexpr (B32) rtr2_mma64(a, rtr2_desc(xb + 32 * k16), rtr2_desc(wa + 32 * k16));
          else rtr2_mma128(a, rtr2_desc(xb + 32 * k16), rtr2_desc(wa + 32 * k16));
        }
      } else {
        uint64_t aw = rtr2_desc(wa + 32 * k16), ax = rtr2_desc(xb + 32 * k16);
        if constexpr (!(abl & 4)) rtr2_mma64(a, aw, ax);
        aw = rtr2_desc(wa + BM * 128 + 32 * k16);
        if constexpr (!(abl & 4)) { if constexpr (D2) rtr2_mma64(b, aw, ax); else rtr2_mma64(a, aw, ax); }
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#pragma unroll
    for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
    if constexpr (D2) {
#pragma unroll
      for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(b[j]) :: "memory");
    }
    if (i > 0 && tid == 0) rtr2_mbar_arrive(emptyb + 8 * ((i - 1) % QS));
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NA; ++j) asm volatile("" : "+f"(a[j]) :: "memory");
  if constexpr (D2) {
#pragma unroll
    for (int j = 0; j < NA; ++j) { asm volatile("" : "+f"(b[j]) :: "memory"); a[j] += b[j]; }
  }
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(u1r_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
  constexpr int TPB = 40;   // B32 epilogue row pitch (floats): conflict-free float2 stores per half-warp
  if constexpr (B32) {   // rows = tokens, columns = W rows (0..31 hi, 32..63 lo)
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
      const int cl = jb * 8 + (tid & 3) * 2;
      *reinterpret_cast<float2*>(T + rl * TPB + cl) = make_float2(a[4 * jb] + a[4 * jb + 16], a[4 * jb + 1] + a[4 * jb + 17]);
      *reinterpret_cast<float2*>(T + (rl + 8) * TPB + cl) = make_float2(a[4 * jb + 2] + a[4 * jb + 18], a[4 * jb + 3] + a[4 * jb + 19]);
    }
  } else if constexpr (ORI) {   // rows of the accumulator = tokens, columns = W rows (0..63 hi, 64..127 lo)
#pragma unroll
    for (int jb = 0; jb < 8; ++jb) {
      const int cl = jb * 8 + (tid & 3) * 2;
      *reinterpret_cast<float2*>(T + rl * TP + cl) = make_float2(a[4 * jb] + a[4 * jb + 32], a[4 * jb + 1] + a[4 * jb + 33]);
      *reinterpret_cast<float2*>(T + (rl + 8) * TP + cl) = make_float2(a[4 * jb + 2] + a[4 * jb + 34], a[4 * jb + 3] + a[4 * jb + 35]);
    }
  } else
#pragma unroll
  for (int jb = 0; jb < BN / 8; ++jb) {
    const int cl = jb * 8 + (tid & 3) * 2;
    T[cl * TP + rl] = a[4 * jb]; T[cl * TP + rl + 8] = a[4 * jb + 2];
    T[(cl + 1) * TP + rl] = a[4 * jb + 1]; T[(cl + 1) * TP + rl + 8] = a[4 * jb + 3];
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if constexpr (PR) {
    constexpr int TPX = B32 ? TPB : TP;
    const uint32_t prt = (uint32_t)(pr ^ 1);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the partner's receive barrier is initialised
    const uint32_t rrb = rtr2_mapa(rbuf, prt), rrbar = rtr2_mapa(rbar, prt);
#pragma unroll
    for (int idx = tid; idx < NH * RQ; idx += 128) {   // the partner's half of my partial -> its receive buffer
      const int tk = idx / RQ, qd = idx % RQ;
      const float4 v = *reinterpret_cast<const float4*>(T + (prt * NH + tk) * TPX + qd * 4);
      rtr2_push(rrb + (uint32_t)((tk * BM + qd * 4) * 4), v, rrbar);
    }
    rtr2_mbar_wait_cl(rbar, 0);
    if constexpr (!(abl & 2)) rtr2_mbar_wait(zbar, 0);
    const float* R = reinterpret_cast<const float*>(u1r_smem + (rbuf - sraw));
    if constexpr (!(abl & 1))
#pragma unroll
    for (int idx = tid; idx < NH * RQ; idx += 128) {   // my half: own partial + partner's partial, then red.add
      const int tk = idx / RQ, qd = idx % RQ;
      const int c = tt * BN + pr * NH + tk;
      float4 v = *reinterpret_cast<const float4*>(T + (pr * NH + tk) * TPX + qd * 4);
      const float4 r = *reinterpret_cast<const float4*>(R + tk * BM + qd * 4);
      v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      if (c < M)
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    return;
  }
  if constexpr (!(abl & 2)) rtr2_mbar_wait(zbar, 0);
  if constexpr (B32 && !(abl & 1)) {
    for (int idx = tid; idx < BN * 8; idx += 128) {
      const int tk = idx >> 3, qd = idx & 7;
      const int c = tt * BN + tk;
      if (c < M) {
        const float4 v = *reinterpret_cast<const float4*>(T + tk * TPB + qd * 4);
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
    }
  } else if constexpr (!(abl & 1)) for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
using RTR2Encode = decltype(&cuTensorMapEncodeTiled);
static int rtr2_map(CUtensorMap* m, const void* ptr, uint64_t rows, uint64_t cols, uint32_t boxrows) {
  static RTR2Encode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (rc != cudaSuccess || !encode) { cudaGetLastError(); return -100; }
  }
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, boxrows}; cuuint32_t estr[2] = {1, 1};
  return int(encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN, int QS, int ABL, int S, int NTT>
static int rtr2_wk_launch_t(int64_t w, int64_t x, int64_t out, int M, int64_t zc, int64_t stream, int query) {
  constexpr int ST = 2 * ((ABL & 2048) ? 32 : 64) * 128 + BN * 128;
  constexpr int MAIN = QS * ST, EPI = BN * 68 * 4;
  constexpr int RECVB = (ABL & 4096) ? (BN / 2) * ((ABL & 2048) ? 32 : 64) * 4 + 32 : 0;
  constexpr int SMEM = 1024 + (MAIN > EPI ? MAIN : EPI) + 8 * (2 * QS + 1) + 64 + RECVB;
  static_assert(MAIN >= EPI, "epilogue tile must fit in the ring");
  static_assert(!(ABL & 128) || (128 % S) == 0, "interleaved k steps need S | 128");
  auto fn = rtr2_wk_kernel<BN, QS, ABL, S, NTT>;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) { cudaGetLastError(); return rc; }
    configured = true;
  }
  const int grid = ((ABL & 2048) ? 8 : 4) * NTT * S;
  if (query == 3) {   // co-residency: max active clusters (PR) / CTAs per SM x SMs, vs the grid (the grid counter spins)
    int n = 0;
    if constexpr ((ABL & 4096) != 0) {
      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(192); cfg.dynamicSmemBytes = SMEM;
      cudaLaunchAttribute at; at.id = cudaLaunchAttributeClusterDimension; at.val.clusterDim = {2, 1, 1};
      cfg.attrs = &at; cfg.numAttrs = 1;
      int rc = cudaOccupancyMaxActiveClusters(&n, fn, &cfg); if (rc) { cudaGetLastError(); return -rc; }
      return n * 2 - grid;
    } else {
      int rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fn, 192, SMEM); if (rc) { cudaGetLastError(); return -rc; }
      int dev = 0, nsm = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
      return n * nsm - grid;
    }
  }
  if (query) { cudaFuncAttributes a; int rc = cudaFuncGetAttributes(&a, fn); if (rc) cudaGetLastError(); return rc ? -rc : a.numRegs * 10000 + a.localSizeBytes; }
  if (M < 1 || M > 256) return -2;
  const int ntt = (M + BN - 1) / BN;
  static int nsm = 0;
  if (!nsm) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
  if (grid > nsm) return -3;
  if (ntt != NTT) return -7;   // geometry baked into the kernel
  CUtensorMap mw, mx;
  int rc = rtr2_map(&mw, (const void*)w, 256, 16384, 64); if (rc) return rc;
  rc = rtr2_map(&mx, (const void*)x, M, 8192, (ABL & 32768) ? BN / 2 : BN); if (rc) return rc;
  if constexpr ((ABL & 4096) != 0) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(192); cfg.dynamicSmemBytes = SMEM;
    cfg.stream = (cudaStream_t)stream;
    cudaLaunchAttribute at; at.id = cudaLaunchAttributeClusterDimension; at.val.clusterDim = {2, 1, 1};
    cfg.attrs = &at; cfg.numAttrs = 1;
    rc = int(cudaLaunchKernelEx(&cfg, fn, mw, mx, (float*)out, M, S, NTT, (int*)zc, (const uint8_t*)w));
    if (rc) { cudaGetLastError(); return rc; }
  } else {
    fn<<<grid, 192, SMEM, (cudaStream_t)stream>>>(mw, mx, (float*)out, M, S, NTT, (int*)zc, (const uint8_t*)w);
  }
  rc = int(cudaGetLastError());
  return rc;
}
int rtr2_wk_launch(int id, int64_t w, int64_t x, int64_t out, int M, int64_t zc, int64_t stream, int query) {
  switch (id) { @@CASES@@ default: return -99; }
}
"""
_RTR2_WK_CPP = ('#include <pybind11/pybind11.h>\n#include <stdint.h>\n'
                'int rtr2_wk_launch(int,int64_t,int64_t,int64_t,int,int64_t,int64_t,int);\n')

_RTR2_WK_ARMS = {
    'w128': {
        'c': (64, 8, 2944, 8, 2, True),
    },
}
_RTR2_SHAPE = {'w128': ('router', 128)}


def _rtr2_pack32(w):
    """FP32 router [256, 8192] -> the same hi = bf16(w), lo = bf16(w - hi) split permuted to [8 row tiles][128 k steps]
    [hi|lo][32 rows][64 k] with the TMA 128B swizzle applied (16 B chunk c of row r at chunk c ^ (r & 7)): a pure
    permutation of the parent's hi / lo values."""
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    col = torch.arange(64, device=w.device)[None, :] ^ ((torch.arange(32, device=w.device)[:, None] & 7) * 8)

    def tiles(v):
        return v.reshape(8, 32, 128, 64).permute(0, 2, 1, 3).gather(-1, col.expand(8, 128, 32, 64))
    return torch.stack([tiles(hi), tiles(lo)], dim=2).contiguous()


def _rtr2_mma_fn(n):
    nr = n // 2
    regs = ",".join(f"%{i}" for i in range(nr))
    outs = ",".join(f'"+f"(a[{i}])' for i in range(nr))
    return (f'UD void rtr2_mma{n}(float* a,uint64_t w,uint64_t x) {{\n  asm volatile("wgmma.mma_async.sync.aligned.'
            f'm64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n}}\n')


def _rtr2_arms():
    var = str(_rtr2_VAR or '')
    sel = dict(t.split(':', 1) for t in var.split(',') if ':' in t)
    return {fam: arm for fam, arm in sel.items() if fam in _RTR2_WK_ARMS and arm in _RTR2_WK_ARMS[fam]}


def _rtr2_wk_source(cfgs):
    cases = " ".join(f"case {i}: return rtr2_wk_launch_t<{b},{q},{a},{s},{t}>(w,x,out,M,zc,stream,query);"
                     for i, (b, q, a, s, t) in enumerate(cfgs))
    return (_RTR2_WK_SRC.replace("@@MMA@@", _rtr2_mma_fn(64) + _rtr2_mma_fn(128)).replace("@@CASES@@", cases))


def _rtr2_build(box, src):
    try:
        name = "rtr2_wk_" + _rtr2_hashlib.sha256((_RTR2_WK_CPP + src).encode()).hexdigest()[:16]
        box["ext"] = load_inline(name, _RTR2_WK_CPP, cuda_sources=src, functions=["rtr2_wk_launch"],
                                 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box["err"] = f"{type(e).__name__}: {str(e)[:300]}"


def _rtr2_run(p, x):
    out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
    rc = p["ext"].rtr2_wk_launch(p["id"], p["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                                 p["zc"].data_ptr(), torch.cuda.current_stream(x.device).cuda_stream, 0)
    return out if rc == 0 else None


def _rtr2_vetoed(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


def _rtr2_plan(fam, arm, cid, ext, state, weights):
    layer, m = _RTR2_SHAPE[fam]
    w = weights.get(layer)
    exact = _RTR2_WK_ARMS[fam][arm][5]
    if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
        return None
    if _rtr2_vetoed(state, (layer, m)):
        return None
    if _RTR2_WK_ARMS[fam][arm][2] & 2048:
        wp = _rtr2_pack32(w.contiguous())
    else:
        u1 = state.get('u1') if isinstance(state, dict) else None
        wp = u1.get('wp') if isinstance(u1, dict) and u1.get('ok') else None
        if wp is None or tuple(wp.shape) != (4, 128, 2, 64, 64):
            wp = _u1_pack(w.contiguous())
    slack = ext.rtr2_wk_launch(cid, 0, 0, 0, m, 0, 0, 3)
    if slack < 0:
        print(f'[rtr2] {fam} {arm}: grid not co-resident (slack {slack}) -> parent', file=sys.stderr)
        return None
    p = dict(fam=fam, arm=arm, id=cid, ext=ext, wp=wp, zc=torch.zeros(4, dtype=torch.int32, device=w.device))
    k = w.shape[1]
    wd = w.double()
    for seed in (11, 22, 33, 44):
        x = _f3p_probe_x(m, k, w.device, seed)
        data = {'x': x, 'config': {'m': m, 'n': 256, 'k': k, 'layer': layer}}
        ref = _rtr2_parent_kernel(data, state)
        got = _rtr2_run(p, x)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype:
            print(f'[rtr2] {fam} {arm}: launch failed -> parent', file=sys.stderr)
            return None
        if not exact:
            continue
        if not bool(torch.isfinite(got).all()):
            print(f'[rtr2] {fam} {arm}: non-finite output -> parent', file=sys.stderr)
            return None
        r64 = x.double() @ wd.T
        e_ref = float((ref.double() - r64).norm() / r64.norm())
        e_got = float((got.double() - r64).norm() / r64.norm())
        rows = ((got.double() - r64).norm(dim=1) / r64.norm(dim=1).clamp_min(1e-300)).max().item()
        if not (e_got <= 1.25 * e_ref + 1e-7 and e_got < 2e-5 and rows < 1e-4 and torch.equal(ref[1], got[1])
                and torch.equal(ref[m - 1], got[m - 1])):
            print(f'[rtr2] {fam} {arm}: error {e_got:.3e} vs parent {e_ref:.3e} -> parent', file=sys.stderr)
            return None
    return p


def prepare(weights):
    t0 = _rtr2_time.perf_counter()
    box, th, cfgs, ids = {}, None, [], {}
    try:
        sel = _rtr2_arms()
        if sel and torch.cuda.get_device_capability() == (9, 0):
            allarms = [(f, a) for f in sorted(_RTR2_WK_ARMS) for a in _RTR2_WK_ARMS[f]] if _rtr2_BUILD_ALL \
                else sorted(sel.items())
            for fam, arm in allarms:
                if fam in sel and sel[fam] == arm:
                    ids[fam] = len(cfgs)
                cfgs.append(_RTR2_WK_ARMS[fam][arm][:5])
            th = _rtr2_threading.Thread(target=_rtr2_build, args=(box, _rtr2_wk_source(cfgs)), name='rtr2_wk',
                                        daemon=True)
            th.start()
    except Exception as e:
        print(f'[rtr2] setup failed, section off: {repr(e)[:200]}', file=sys.stderr)
        th, ids = None, {}
    state = _rtr2_parent_prepare(weights)
    plans = {}
    if th is not None:
        th.join(timeout=max(1.0, _rtr2_BUILD_BUDGET_S - (_rtr2_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        if late or "ext" not in box:
            print(f"[rtr2] build {'timed out' if late else box.get('err')} -> parent", file=sys.stderr)
        else:
            sel = _rtr2_arms()
            for fam, cid in ids.items():
                try:
                    p = _rtr2_plan(fam, sel[fam], cid, box["ext"], state, weights)
                    if p is not None:
                        plans[_RTR2_SHAPE[fam]] = p
                        if _rtr2_VERBOSE:
                            print(f'[rtr2] {fam} arm {sel[fam]}: active', file=sys.stderr)
                except Exception as e:
                    print(f'[rtr2] {fam}: check error {repr(e)[:200]} -> parent', file=sys.stderr)
        torch.cuda.synchronize()
    state['rtr2'] = _kshare_modules({'plans': plans})
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('rtr2') if isinstance(state, dict) else None
    if st and st['plans'] and x.dim() == 2:
        p = st['plans'].get((cfg['layer'], x.shape[0]))
        if (p is not None and cfg['n'] == 256 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 16 == 0 and x.shape[1] == 8192 and cfg['k'] == 8192 and x.device == p['wp'].device):
            _k_ctx_bind(x)
            out = _rtr2_run(p, x)
            if out is not None:
                return out
    return _rtr2_parent_kernel(data, state)

# ==== Q128 section (OKC round 14, track Q128): qkv_gate m=128 -> qb's kernel on a lossless repack of W ====
# Same math as the qb route above (64-row swap-AB SS-wgmma tile x 128 tokens, K split over a 3-CTA cluster, exact FP32
# DSMEM reduction, RED=5 epilogue; identical wgmma / summation order, output BITWISE equal to qb, checked in prepare),
# with these changes, each measured on the H200 SXM judge image (tracks/Q128/LOG.md):
#  W: the BF16 weight is repacked once in prepare() (a pure permutation of 16-byte chunks: lossless by construction,
#     verified by inverting it) into per-(k64 block, 64-row group) 8 KB images that are byte-for-byte what the 2-D TMA
#     writes to shared memory (128B swizzle), stored k-block-major; each ring stage fetches its W tile with FOUR 2 KB
#     cp.async.bulk copies (no tensor map; 1 copy +0.16 us, 4 copies +0.6, 8 copies -3.8: too many in flight), L2
#     policy evict_normal.
#  P: the producer thread initialises stage 0's barrier, issues stage 0 (W copies, then the x TMA) and only then
#     initialises the other barriers and issues stages 1..7.
#  R: consumers release a ring stage after wgmma.wait_group 1 (qb: 2).
# x still comes through one 2-D TMA per stage with the L2 evict_last policy (evict_normal loses 3.7 us).
# Route: (qkv_gate, m=128) only. The extension builds in a background thread under the parent's prepare (bounded join);
# a failed / late build, a failed self-check, a Y8 watchdog decision for the shape, or any error leaves the shape with
# the parent route (qb). Nothing pointer-bearing in state (the x tensor map is encoded per launch); the packed W is a
# plain tensor in state['q1n'] (deepcopy-safe). Names: _q1n_* / _Q1N_*; CUDA symbols q1nw_* (-fno-gnu-unique, hashed
# namespace + extension name). Kernel source derived from the qb kernel above (vjeux/alygg77 lineage, Apache-2.0).
import hashlib as _q1n_hashlib
import threading as _q1n_threading
import time as _q1n_time

_Q1N_ON = True
_Q1N_KEY = ('qkv_gate', 128)
_Q1N_G, _Q1N_S = 36, 3
_Q1N_BUILD_BUDGET_S = 250.0
_Q1N_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_Q1N_VERBOSE = False
_q1n_parent_prepare = prepare
_q1n_parent_kernel = kernel_fn

_Q1N_SRC = r"""
// q1w: qkv_gate m=128, BF16 W, qb's math (64-row swap-AB tile x 128 tokens, K split over a 3-CTA cluster, exact FP32
// DSMEM reduction, RED=5-style epilogue) with W streamed from a lossless prepare-time repack: every (k64 block, row
// group) tile is stored as the exact 8 KB 128B-swizzled shared-memory image the 2-D TMA would have produced, in window
// order (step i of every CTA of every rank is one contiguous region), and fetched with ONE cp.async.bulk per stage.
// Derived from the qb kernel in this file (vjeux/alygg77 lineage, Apache-2.0).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define ND __device__ __forceinline__
ND uint32_t n_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
ND void n_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
ND void n_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
ND void n_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
ND void n_waitc(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
ND uint32_t n_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
ND void n_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
ND uint64_t n_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
ND void n_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
ND void n_bulk(uint32_t dst,const void* src,uint32_t bytes,uint32_t bar,uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
}
__device__ __forceinline__ void n_mma128(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
}
// block offset (in 8 KB units) of (k64 block kb, row group g) in the packed stream; ORD 0: window order
// (step i, rank, group); ORD 1: k-major (kb, group); ORD 2: group-major with a padded stride (g * 129 + kb)
template<int G,int S,int ORD> ND int n_boff(int i,int rank,int kb,int g) {
  if constexpr(ORD==0) return (i*S+rank)*G+g;
  else if constexpr(ORD==1||ORD==3) return kb*G+g;
  else return g*129+kb;
}
template<int G,int S,int ORD> constexpr int n_nblk() {return ORD==0?((128+S-1)/S)*S*G:(ORD==1||ORD==3)?128*G:G*129;}
template<int G,int S,int ST,int WG,int ORD,int FLG>
__global__ __launch_bounds__(160,1) void q1nw_kernel(const unsigned char* __restrict__ wp,
    const __grid_constant__ CUtensorMap tx,const __grid_constant__ CUtensorMap tx2,__nv_bfloat16* __restrict__ out) {
  constexpr int WB=8192, XB=16384, SB=WB+XB, OWN=(16+S-1)/S;
  constexpr int RECV=ST*SB+ST*16+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int row=G==36?group*64:2*((group*1152)/G), rows=G==36?64:2*(((group+1)*1152)/G)-row;
  const int kb=128*rank/S, nkb=128*(rank+1)/S-kb, myown=(16-rank+S-1)/S;
  const uint32_t base=n_addr(sm), full=base+ST*SB, empty=full+ST*8, rb=empty+ST*8;
  uint64_t pw,px;
  if constexpr(FLG&2048) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
  else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  if constexpr(FLG&4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(px));
  else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto load=[&](int i){
    const int s=i%ST;
    constexpr int WCP=(FLG&8)?6144:((FLG&16)?4096:0);   // timing-only: emulate 12-bit / 8-bit W bytes per stage
    constexpr int NWS=(FLG&1024)?16:(FLG&512)?8:(FLG&256)?6:(FLG&64)?4:((FLG&32)?2:1);   // W bulk copy split into NWS pieces
    const int wb=WCP?WCP:rows*128;
    n_expect(full+s*8,wb+XB);
    if constexpr(FLG&4096) n_tma(base+s*SB+WB,&tx,(kb+i)*64,0,full+s*8,px);   // x first
    const unsigned char* src_=wp+(size_t)n_boff<G,S,ORD>(i,rank,kb+i,group)*WB;
    if constexpr(ORD==3) {   // piece-major: piece q (2 KB = 16 rows) of block (kb, g) at ((kb*4 + q)*G + g)*2048
#pragma unroll
      for(int q=0;q<4;q++) n_bulk(base+s*SB+q*2048,wp+(size_t)(((kb+i)*4+q)*G+group)*2048,2048,full+s*8,pw);
    } else if constexpr(NWS==1) n_bulk(base+s*SB,src_,wb,full+s*8,pw);
    else {
#pragma unroll
      for(int q=0;q<NWS;q++) n_bulk(base+s*SB+q*(wb/NWS),src_+q*(wb/NWS),wb/NWS,full+s*8,pw);
    }
    if constexpr(FLG&4096) {}
    else if constexpr(FLG&128) {
      n_tma(base+s*SB+WB,&tx2,(kb+i)*64,0,full+s*8,px);
      n_tma(base+s*SB+WB+8192,&tx2,(kb+i)*64,64,full+s*8,px);
    } else n_tma(base+s*SB+WB,&tx,(kb+i)*64,0,full+s*8,px);
  };
  if(tid==128) {
    if constexpr(FLG&1) {asm volatile("prefetch.tensormap [%0];"::"l"(&tx):"memory");
      if constexpr(FLG&128) asm volatile("prefetch.tensormap [%0];"::"l"(&tx2):"memory");}
    if constexpr(FLG&2) {   // stage 0 first: its barrier only, then the rest
      n_init(full,1);
      asm volatile("fence.proxy.async.shared::cta;":::"memory");
      load(0);
      n_init(empty,4);
#pragma unroll
      for(int i=1;i<ST;i++) {n_init(full+i*8,1);n_init(empty+i*8,4);}
      n_init(rb,1);
      asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
      for(int i=1;i<ST;i++) if(i<nkb) load(i);
    } else {
#pragma unroll
    for(int i=0;i<ST;i++) {n_init(full+i*8,1);n_init(empty+i*8,4);}
    n_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb) load(i);
    }
    n_expect(rb,(S-1)*myown*2048);
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if(tid>=128) {
    if(tid==128) for(int i=ST;i<nkb;i++) {n_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    __syncwarp();
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    return;
  }
  const int t=tid, lane=tid&31;
  float a[64];
#pragma unroll
  for(int j=0;j<64;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[j]));
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int s=i%ST;
    const uint32_t st=base+s*SB;
    n_wait(full+s*8,(i/ST)&1);
#pragma unroll
    for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4;k++) n_mma128(a,n_desc(st+k*32),n_desc(st+WB+k*32));
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(WG):"memory");
#pragma unroll
    for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
    const int done=i-WG;
    if(done>=0 && done+ST<nkb && lane==0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
  for(int j=0;j<64;j++) asm volatile("":"+f"(a[j])::"memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
  for(int j=0;j<16;j++) {
    const int d=j%S;
    if(d!=rank) n_push(n_map(base+RECV+(((rank-(rank>d))*OWN+j/S)*128+t)*16,d),
        make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),n_map(rb,d));
  }
  n_waitc(rb,0);
#pragma unroll
  for(int j=0;j<16;j++) if(j%S==rank) {
    float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int r=0;r<S;r++) {
      const float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
        *(const float4*)(sm+RECV+(((r-(r>rank))*OWN+j/S)*128+t)*16);
      sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
    }
    __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
    const int rr=(t/32)*16+((t%16)/8)*8, cc=8*j+t%8;
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
      "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
  }
  asm volatile("bar.sync 1,128;":::"memory");
  if constexpr(G==36) {
    for(int q=t;q<myown*64;q+=128) {
      const int token=(rank+(q/64)*S)*8+(q/8)%8, rr=(q%8)*8;
      *(uint4*)(out+token*2304+row+rr)=*(const uint4*)(sm+2*(token*72+rr));
    }
  } else {
    for(int q=t;q<myown*256;q+=128) {
      const int token=(rank+(q/256)*S)*8+(q/32)%8, rr=(q%32)*2;
      if(rr<rows) *(uint32_t*)(out+token*2304+row+rr)=*(const uint32_t*)(sm+2*(token*72+rr));
    }
  }
}
using NEncode=decltype(&cuTensorMapEncodeTiled);
static int n_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box) {
  static NEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
// query 3: packed-stream size in 8 KB blocks
template<int G,int S,int ST,int WG,int ORD,int FLG>
int q1nw_launch_t(int64_t w,int64_t x,int64_t out,int64_t stream,int query) {
  static_assert(2*((1152+G-1)/G)<=64, "q1w: rows per group");
  constexpr int OWN=(16+S-1)/S, bytes=ST*24576+ST*16+16+(S-1)*OWN*2048;
  static_assert(bytes<=232448, "q1w: smem");
  if(query==3) return n_nblk<G,S,ORD>();
  auto fn=q1nw_kernel<G,S,ST,WG,ORD,FLG>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,1);cfg.blockDim=dim3(160);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};cfg.attrs=&attr;cfg.numAttrs=1;
  if(query==1){int v=0;cudaError_t e=cudaOccupancyMaxActiveClusters(&v,fn,&cfg);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tx,tx2;int e=n_tensor_map(&tx,x,8192,128,128);if(e)return e;
  if constexpr(FLG&128) {e=n_tensor_map(&tx2,x,8192,128,64);if(e)return e;} else tx2=tx;
  return int(cudaLaunchKernelEx(&cfg,fn,(const unsigned char*)w,tx,tx2,(__nv_bfloat16*)out));
}
int q1nw_launch_impl(int id,int64_t w,int64_t x,int64_t out,int64_t stream,int query) {
  switch(id){case 0: return q1nw_launch_t<36,3,8,1,1,2114>(w,x,out,stream,query); default:return -99;}
}

"""


def _q1n_source():
    src = _Q1N_SRC
    digest = _q1n_hashlib.sha256((src + ' '.join(_Q1N_FLAGS)).encode()).hexdigest()[:16]
    begin = src.index('#define ND')
    src = (src[:begin] + f'namespace q1nw_{digest} {{\n' + src[begin:] + '\n}\n'
           f'int q1nw_launch(int id,int64_t w,int64_t x,int64_t out,int64_t stream,int query) '
           f'{{return q1nw_{digest}::q1nw_launch_impl(id,w,x,out,stream,query);}}\n')
    return src, digest


def _q1n_bg(box):
    try:
        src, digest = _q1n_source()
        cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint q1nw_launch(int,int64_t,int64_t,int64_t,int64_t,int);\n'
        box['ext'] = load_inline('q1nw_' + digest, cpp, cuda_sources=src, functions=['q1nw_launch'],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
                                 extra_cuda_cflags=_Q1N_FLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _q1n_perm(dev):
    """Source index (into W viewed as [2304*8192/8] 16-byte chunks) of every 16-byte chunk of the packed stream:
    block (kb, g) at kb*36 + g holds W[64g:64g+64, 64kb:64kb+64] row-major with the 128B swizzle (chunk c of row r at
    position c ^ (r & 7))."""
    G = _Q1N_G
    kb = torch.arange(128, device=dev).view(128, 1, 1, 1)
    g = torch.arange(G, device=dev).view(1, G, 1, 1)
    r = torch.arange(64, device=dev).view(1, 1, 64, 1)
    p = torch.arange(8, device=dev).view(1, 1, 1, 8)
    c = p ^ (r & 7)
    return (((g * 64 + r) * 8192 + kb * 64) // 8 + c).reshape(-1)


def _q1n_pack(w):
    """Lossless repack (a permutation of 16-byte chunks); verified by inverting it. None on any mismatch."""
    w = w.contiguous()
    chunks = w.view(torch.int32).view(-1, 4)
    idx = _q1n_perm(w.device)
    packed = chunks[idx].contiguous()
    back = torch.empty_like(chunks)
    back[idx] = packed
    ok = idx.numel() == chunks.shape[0] and torch.equal(back, chunks)
    del back, idx
    return packed.view(-1) if ok else None


def _q1n_launch(ext, wp, x, out):
    return ext.q1nw_launch(0, wp.data_ptr(), x.data_ptr(), out.data_ptr(), torch.cuda.current_stream(x.device).cuda_stream, 0)


def _q1n_y8_blocked(state):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(_Q1N_KEY) is not None or (_Q1N_KEY[0], _y8_bucket(_Q1N_KEY[1])) in w8['linear'])


def _q1n_check(ext, wp, w, state):
    """Bitwise equality with the qb route (same arithmetic) when it is available, else FP64 / one-hot checks; random
    rows, one-hot power-of-two rows on random columns, x = 0; output finite."""
    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(1281)
    k = w.shape[1]
    xs = [torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    cols = torch.randperm(k, device=dev, generator=g)[:128]
    pw = torch.randint(-3, 4, (128,), device=dev, generator=g).double()
    oh = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
    oh[torch.arange(128, device=dev), cols] = (2.0 ** pw).to(torch.bfloat16)
    xs += [oh, torch.zeros((128, k), dtype=torch.bfloat16, device=dev)]
    qb = (state.get('qbig') or {}) if isinstance(state, dict) else {}
    qb_ext, qb_w = qb.get('ext'), qb.get('weight')
    for i, x in enumerate(xs):
        c = torch.full((128, w.shape[0]), float('nan'), dtype=torch.bfloat16, device=dev)
        if _q1n_launch(ext, wp, x, c) != 0:
            return False, 'launch failed'
        torch.cuda.synchronize(dev)
        if not bool(torch.isfinite(c.float()).all()):
            return False, f'non-finite output (input {i})'
        if i == 2:
            ref = (w[:, cols].T.double() * (2.0 ** pw)[:, None]).to(torch.bfloat16)
            if not torch.equal(c.view(torch.int16), ref.view(torch.int16)):
                return False, 'one-hot rows not exact'
        ref64 = x.double() @ w.double().T
        nrm = float(ref64.norm())
        if nrm > 0 and float((c.double() - ref64).norm()) / nrm > 4e-3:
            return False, f'rel L2 vs FP64 too large (input {i})'
        if nrm == 0 and bool((c != 0).any()):
            return False, 'x = 0 gave nonzero output'
        if qb_ext is not None and qb_w is not None:
            a = torch.full_like(c, float('nan'))
            if qb_ext.qb_launch(0, qb_w.data_ptr(), x.data_ptr(), a.data_ptr(), 128,
                                torch.cuda.current_stream(dev).cuda_stream, 0, 0) != 0:
                return False, 'qb launch failed'
            torch.cuda.synchronize(dev)
            if not torch.equal(a.view(torch.int16), c.view(torch.int16)):
                return False, f'not bitwise equal to qb (input {i})'
    return True, ''


def prepare(weights):
    t0 = _q1n_time.perf_counter()
    box, th = {}, None
    try:
        if _Q1N_ON and torch.cuda.get_device_capability() == (9, 0):
            th = _q1n_threading.Thread(target=_q1n_bg, args=(box,), name='q1n_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[q1n] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _q1n_parent_prepare(weights)
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _Q1N_BUILD_BUDGET_S - (_q1n_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            w = weights.get(_Q1N_KEY[0])
            if w is None or w.dtype != torch.bfloat16 or tuple(w.shape) != (_Q1N_G * 64, 8192) or not w.is_cuda:
                raise RuntimeError('unexpected qkv_gate weight')
            if _q1n_y8_blocked(state):
                raise RuntimeError('Y8 watchdog decision for the shape')
            wp = _q1n_pack(w)
            if wp is None:
                raise RuntimeError('repack did not invert')
            ok, why = _q1n_check(box['ext'], wp, w.contiguous(), state)
            if ok:
                plan = {'ext': box['ext'], 'wp': wp}
            else:
                print(f"[q1n] self-check failed ({why}) -> parent route", file=sys.stderr)
        except Exception as e:
            print(f"[q1n] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _Q1N_VERBOSE:
        print(f"[q1n] {'ON' if plan else 'off'} ({_q1n_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['q1n'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('q1n') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if (pl is not None and cfg["layer"] == _Q1N_KEY[0] and x.dim() == 2 and x.shape[0] == _Q1N_KEY[1]
            and x.shape[1] == 8192 and cfg["n"] == _Q1N_G * 64 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == pl['wp'].device):
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], _Q1N_G * 64), dtype=torch.bfloat16, device=x.device)
        if _q1n_launch(pl['ext'], pl['wp'], x, out) == 0:
            return out
    return _q1n_parent_kernel(data, state)

import hashlib as _m3y_hashlib
import threading as _m3y_threading
import time as _m3y_time

_M3Y_ON = True
_M3Y_BUILD_BUDGET_S = 250.0
_M3Y_NESC = 6
_M3Y_ROUTES = (('qkv_gate', 16),)
_M3Y_OWN_OLD = """        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
"""
_M3Y_OWN_NEW = """        if ((st % NESC) != ew) {   // m3y: another warp's stage: only skip its table entries (no wait, no arrive)
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          continue;
        }
        // NSTAGE % NESC == 0: this warp also owned (and released) stage st - NSTAGE, so the slot is at stage st's phase
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
"""
_m3y_parent_prepare = prepare
_m3y_parent_kernel = kernel_fn


def _m3y_rep(src, a, b, n=1):
    if src.count(a) != n:
        raise RuntimeError('m3y: sk2 source anchor changed')
    return src.replace(a, b)


def _m3y_spec():
    """Y7's q16w6s6 source (the parent route's kernel) with NESC = 6 own-stage escape warps."""
    spec = _y7_sk2_source('q16', {'w': 6, 's': 6})
    if spec is None or spec.get('esc') or spec.get('hl'):
        return None
    src = spec['src']
    if 'launch_sk2<1, 16, 3, 1, 4, 2, 6, true, false,' not in src:
        return None
    n = src.count('(NSTAGE >= 4 ? 4 : NSTAGE)')
    src = _m3y_rep(src, '(NSTAGE >= 4 ? 4 : NSTAGE)', f'(NSTAGE >= {_M3Y_NESC} ? {_M3Y_NESC} : NSTAGE)', n)
    n = src.count('NW + (COMP ? NESC : 0)')
    src = _m3y_rep(src, 'NW + (COMP ? NESC : 0)', 'NW + (COMP ? 1 : 0)', n)
    src = _m3y_rep(src, _M3Y_OWN_OLD, _M3Y_OWN_NEW)
    src = _m3y_rep(src, '  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");',
                   '  static_assert(NESC <= NSTAGE && NSTAGE % NESC == 0, "m3y: own-stage escape warps need NSTAGE % NESC == 0");')
    spec = dict(spec)
    spec['src'] = src
    return spec


def _m3y_build(spec):
    src = spec['src']
    h = _m3y_hashlib.sha256(src.encode()).hexdigest()[:16]
    cpp = ('#include <torch/extension.h>\n' + next(l for l in CPP_SRC.splitlines() if l.startswith('void sk2(')) + '\n'
           + next(l for l in CPP_SRC.splitlines() if 'int64_t M, int64_t N, int64_t K, int64_t cfg' in l))
    return load_inline('m3ysk2_' + h, cpp, cuda_sources=src, functions=['sk2'], no_implicit_headers=True,
                       extra_cuda_cflags=_Y7_FLAGS, verbose=False)


def _m3y_bg(box, spec):
    try:
        box['ext'] = _m3y_build(spec)
    except Exception as e:
        box['err'] = repr(e)[:400]


def _m3y_plan(spec, ext, state, weights, layer, m):
    w = weights.get(layer)
    ent = (state.get('sk2') or {}).get(spec['name'])
    if w is None or ent is None or _l1_y8_vetoed(state, (layer, m)):
        return None
    dis = state.get('disabled') or ()
    if _route_key(layer, m, 'sk2') in dis:
        return None
    ci, stream, tab, pmax, b4, n_rows = ent
    k = w.shape[1]
    p = dict(kind='sk2', ext=ext, w=stream, tab=tab, pmax=pmax, b4=b4, n=n_rows, tokr=spec['tokr'], esc=False, hl=False)
    wd = w[:n_rows].double()
    for seed in (11, 22, 33, 44):
        x = _y7_probe_x(m, k, w.device, seed)
        data = {'x': x, 'config': {'m': m, 'n': n_rows, 'k': k, 'layer': layer}}
        ref = _m3y_parent_kernel(data, state)
        got = _y7_run(p, x, n_rows, k, state)
        torch.cuda.synchronize()
        if got is None or ref.shape != got.shape or ref.dtype != got.dtype or not bool(torch.isfinite(got.float()).all()):
            print(f'[m3y] {layer}:{m} launch failed or bad output -> parent', file=sys.stderr)
            return None
        if torch.equal(ref, got):
            continue
        r64 = x.double() @ wd.T
        e_ref = float((ref.double() - r64).norm() / r64.norm())
        e_got = float((got.double() - r64).norm() / r64.norm())
        probe_ok = torch.equal(ref[1], got[1]) and torch.equal(ref[m - 1], got[m - 1])
        rows_ok = bool(((got.double() - r64).norm(dim=1) <= 2.0 * (ref.double() - r64).norm(dim=1) + 1e-6).all())
        if not (e_got <= 1.25 * e_ref + 1e-6 and probe_ok and rows_ok):
            print(f'[m3y] {layer}:{m} error {e_got:.3e} vs parent {e_ref:.3e} (probe {probe_ok}, rows {rows_ok}) -> parent',
                  file=sys.stderr)
            return None
    return p


def prepare(weights):
    t0 = _m3y_time.perf_counter()
    box, th, spec = {}, None, None
    try:
        if _M3Y_ON and torch.cuda.get_device_capability() == (9, 0):
            spec = _m3y_spec()
            if spec is not None:
                th = _m3y_threading.Thread(target=_m3y_bg, args=(box, spec), daemon=True)
                th.start()
    except Exception as e:
        print(f'[m3y] setup failed, section off: {repr(e)[:300]}', file=sys.stderr)
        th, spec = None, None
    state = _m3y_parent_prepare(weights)
    st = {'plans': {}}
    if th is not None:
        th.join(timeout=max(1.0, _M3Y_BUILD_BUDGET_S - (_m3y_time.perf_counter() - t0)))
        if th.is_alive():
            print('[m3y] build still running at the budget -> parent route', file=sys.stderr)
            box = {}
        elif box.get('err'):
            print(f'[m3y] build error -> parent route: {box["err"]}', file=sys.stderr)
    ext = box.get('ext')
    if ext is not None and spec is not None:
        for layer, m in _M3Y_ROUTES:
            try:
                p = _m3y_plan(spec, ext, state, weights, layer, m)
                if p is not None:
                    st['plans'][(layer, m)] = p
            except Exception as e:
                print(f'[m3y] {layer}:{m} check error {repr(e)[:200]} -> parent route', file=sys.stderr)
    torch.cuda.synchronize()
    if st['plans']:
        print(f"[m3y] routes: {sorted(st['plans'])}", file=sys.stderr)
    state['m3y'] = _kshare_modules(st)
    return state


def kernel_fn(data, state):
    x = data['x']
    cfg = data['config']
    st = state.get('m3y') if isinstance(state, dict) else None
    if st is not None and st['plans'] and x.ndim == 2:
        key = (cfg['layer'], x.shape[0])
        p = st['plans'].get(key)
        if (p is not None and cfg['n'] == p['n'] and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
                and x.data_ptr() % 128 == 0 and x.shape[1] == cfg['k'] and not _l1_y8_vetoed(state, key)):
            _k_ctx_bind(x)
            out = _y7_run(p, x, cfg['n'], cfg['k'], state)
            if out is not None:
                return out
    return _m3y_parent_kernel(data, state)

import hashlib as _bgo_hashlib
import threading as _bgo_threading
import time as _bgo_time

_BGO_VAR = 'SMWCUK'
_BGO_KEY = ('unpooler', 128)
_BGO_BUILD_BUDGET_S = 250.0
_BGO_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_BGO_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int bgoyu_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
_BGO_VERBOSE = False
_bgo_parent_prepare = prepare
_bgo_parent_kernel = kernel_fn

_BGO_RENAMES = (('f5yu_kernel', 'bgoyu_kernel', 3), ('f5yu_launch_t', 'bgoyu_launch_t', 2),
                ('int f5yu_launch(', 'int bgoyu_launch(', 1))
_BGO_A_LOOP0 = '    uint32_t A0[4][4], A1[4][4];\n#define YU_STAGE(AR, ii) {'
_BGO_A_LOOP1 = '#undef YU_STAGE\n'
_BGO_A_HELP = '@@WGMMA@@\n'
_BGO_HELP = r"""@@WGMMA@@
XD void bgo_dec(uint32_t (&A)[4][4], const uint4 q0, const uint4 q1, const uint4 q2, uint32_t b4) {   // yu's decode
  const uint32_t lw_[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const uint32_t cw_[4] = {q2.x, q2.y, q2.z, q2.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t C = cw_[k], C2 = C >> 4;
    const uint32_t H03 = ((C & 0x07070707u) + b4) | ((C & 0x08080808u) << 4);
    const uint32_t H47 = ((C2 & 0x07070707u) + b4) | ((C2 & 0x08080808u) << 4);
    A[k][0] = __byte_perm(lw_[2 * k], H03, 0x5140); A[k][1] = __byte_perm(lw_[2 * k], H03, 0x7362);
    A[k][2] = __byte_perm(lw_[2 * k + 1], H47, 0x5140); A[k][3] = __byte_perm(lw_[2 * k + 1], H47, 0x7362);
  }
}
"""
_BGO_M0 = ("    const int tl = 8 * jl + (lane & 3) * 2;\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + tl * PT + row * 2) = __float2bfloat16_rn(a0);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * PT + row * 2) = __float2bfloat16_rn(a1);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + tl * PT + (row + 8) * 2) = __float2bfloat16_rn(a2);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * PT + (row + 8) * 2) = __float2bfloat16_rn(a3);\n")
_BGO_M1 = ("    {   // BIGO M: lanes 0-7 / 8-15 address token 8jl + (lane & 7) of rows +0 / +8 (stmatrix .trans)\n"
           "      const __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1), hi = __floats2bfloat162_rn(a2, a3);\n"
           "      const uint32_t sa = (uint32_t)__cvta_generic_to_shared(T + (8 * jl + (lane & 7)) * PT\n"
           "                                                             + (wg * 64 + w4 * 16 + ((lane >> 3) & 1) * 8) * 2);\n"
           "      asm volatile(\"stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\"\n"
           "                   :: \"r\"(sa), \"r\"(*reinterpret_cast<const uint32_t*>(&lo)), \"r\"(*reinterpret_cast<const uint32_t*>(&hi)) : \"memory\");\n"
           "    }\n")
_BGO_W_S0 = '      yu_bulk(sbase, wp + ((size_t)rt * YU_KB + kb0) * (size_t)YU_CB, YU_CB, fullb, pw0);\n'
_BGO_W_S0N = '      yu_bulk(sbase, wp + (size_t)blockIdx.x * (size_t)YU_CB, YU_CB, fullb, pw0);   // BIGO W: window order\n'
_BGO_W_P = '        yu_bulk(sbase + s * YU_STB, wp + ((size_t)rt * YU_KB + kb) * (size_t)YU_CB, YU_CB, fb, pw);\n'
_BGO_W_PN = ('        yu_bulk(sbase + s * YU_STB, wp + ((size_t)i * ((YU_NN / 128) * 2) + blockIdx.x) * (size_t)YU_CB, YU_CB, fb, pw);'
             '   // BIGO W\n')

_BGO_C_N0 = 'constexpr int YU_NCWE = 2;                       // corrector warps (warps 9, 10; each owns 64 of the 128 tokens)\n'
_BGO_C_N1 = 'constexpr int YU_NCWE = 4;                       // BIGO C: corrector warps 9..12, one token per lane\n'
_BGO_C_Z0 = '    // zero exactly the corr words this warp later read-modify-writes'
_BGO_C_Z1 = '    const float nwd = -__uint_as_float(wdec_bits);\n'
_BGO_C_ZN = r"""    const int ta = cw * 32 + lane, qa = (ta >> 1) & 3, ja = ta >> 3;   // BIGO C: this lane's token
    const int ia = qa * 32 + (((ja >> 1) ^ qa) << 2) + ((ja & 1) << 1) + (ta & 1);
    {   // BIGO C: each lane zeros (and later updates) only its own token's word of every slot row
#pragma unroll 4
      for (int r = 0; r < YU_NSLOT; ++r) corr[r * 128 + ia] = 0.f;
    }
    __syncwarp();
"""
_BGO_C_L0 = ('#pragma unroll 1\n'
             '    for (int i = 0; i < nk; ++i) {\n'
             '      const int s = i % YU_QS;\n'
             '      yu_wait(fullb + 8 * s, (i / YU_QS) & 1);\n'
             '      const uint32_t* el = reinterpret_cast<const uint32_t*>(gb + s * YU_STB + 12288);\n')
_BGO_C_L1 = ('#pragma unroll 1\n'
             '    for (int bgo_c0 = 0, bgo_cr = 0; bgo_c0 < nk; bgo_c0 += YU_QS, ++bgo_cr) {   // BIGO C: rounds, static slots\n'
             '#pragma unroll\n'
             '    for (int s = 0; s < YU_QS; ++s) {\n'
             '      if (bgo_c0 + s >= nk) break;\n'
             '      yu_wait(fullb + 8 * s, (uint32_t)bgo_cr & 1u);\n'
             '      const uint32_t* el = reinterpret_cast<const uint32_t*>(gb + s * YU_STB + 12288);\n')
_BGO_C_E0 = ('      if (lane == 0) yu_arrive(emptyb + 8 * s);\n'
             '    }\n'
             '    __threadfence_block();\n')
_BGO_C_E1 = ('      if (lane == 0) yu_arrive(emptyb + 8 * s);\n'
             '    }\n'
             '    }\n'
             '    __threadfence_block();\n')
_BGO_U_B0 = '      const uint32_t cnt = el[0];\n'
_BGO_U_B1 = '      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      __syncwarp();\n      if (lane == 0) yu_arrive(emptyb + 8 * s);\n'
_BGO_U_BODY = r"""      const uint32_t cnt = el[0];
      {   // BIGO U: this lane's token ta, corr word ia (C: one token per lane)
        const unsigned char* const xr = xt + ta * 128;
        uint32_t e = 0;
#pragma unroll 1
        for (; e + 2 <= cnt; e += 2) {
          const uint32_t en0 = el[1 + e], en1 = el[2 + e];
          const int kk0 = (en0 >> 16) & 63, kk1 = (en1 >> 16) & 63;
          const float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk0 >> 3) ^ (ta & 7)) << 4) + (kk0 & 7) * 2));
          const float x1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk1 >> 3) ^ (ta & 7)) << 4) + (kk1 & 7) * 2));
          float* const c0 = corr + ((en0 >> 22) & 63) * 128 + ia;
          float* const c1 = corr + ((en1 >> 22) & 63) * 128 + ia;
          float c = *c0; c = fmaf(x0, __uint_as_float(en0 << 16), c); c = fmaf(x0, nwd, c); *c0 = c;
          c = *c1; c = fmaf(x1, __uint_as_float(en1 << 16), c); c = fmaf(x1, nwd, c); *c1 = c;
        }
        if (e < cnt) {
          const uint32_t en0 = el[1 + e];
          const int kk0 = (en0 >> 16) & 63;
          const float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xr + (((kk0 >> 3) ^ (ta & 7)) << 4) + (kk0 & 7) * 2));
          float* const c0 = corr + ((en0 >> 22) & 63) * 128 + ia;
          float c = *c0; c = fmaf(x0, __uint_as_float(en0 << 16), c); c = fmaf(x0, nwd, c); *c0 = c;
        }
      }
"""
_BGO_K_F0 = '      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      __syncwarp();\n      if (lane == 0) yu_arrive(emptyb + 8 * s);\n'
_BGO_K_F1 = '      if (cnt) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // BIGO K\n      __syncwarp();\n      if (lane == 0) yu_arrive(emptyb + 8 * s);\n'


def _bgo_wperm(wp, nn=8192, kk=4096):
    """Y2's pack [rt][kb][12352 B] -> window order [i][rt][sp] (CTA 2 rt + sp reads block i * 128 + CTA at its stage i;
    its stage i is Y2's k block sp * 32 + i). A lossless permutation of whole blocks into a new buffer."""
    nrt, kbn = nn // 128, kk // 64
    return wp.view(nrt, 2, kbn // 2, 12352).permute(2, 0, 1, 3).contiguous().view(-1)


def _bgo_parse(var):
    """'S', 'SMW', 'SMWCUK', 'SL', ... -> (lds_prefetch, stmatrix staging, window order, correctors C, U, K) or None."""
    var = str(var)
    if not var.startswith('S'):
        return None
    f = dict.fromkeys('LMWCUK', False)
    for c in var[1:]:
        if c not in f or f[c]:
            return None
        f[c] = True
    if (f['U'] or f['K']) and not f['C']:
        return None
    return f['L'], f['M'], f['W'], f['C'], f['U'], f['K']


def _bgo_loop(lp, nk, qs):
    """C text of the consumer mainloop (replaces F5's YU_STAGE loop): rounds of qs stages, slot = stage % qs a
    compile-time constant inside a round; A0 / A1 alternate with the stage parity (qs even); release of stage i - 1 after
    wgmma.wait_group 1 exactly as in yu."""
    assert qs % 2 == 0 and nk >= qs
    nr, nt = nk // qs, nk % qs
    A = ['A0', 'A1']
    o = ['    uint32_t A0[4][4], A1[4][4];\n',
         f'    static_assert(nk == {nk} && YU_QS == {qs} && YU_QS * YU_STB + 1024 < (1 << 18), "BIGO loop geometry");\n',
         '    const uint64_t bgo_dx = yu_desc(sbase + YU_WSL);   // x tile descriptor of slot 0; slot s adds (s * YU_STB) >> 4\n',
         '    const unsigned char* const bgo_fb = gb + (wg * 4 + w4) * 1536 + lane * 16;   // fragments in slot 0\n']

    def lds(dst, s):
        return ''.join(f' {dst}{c} = *reinterpret_cast<const uint4*>(bgo_fb + {s} * YU_STB + {512 * c});' for c in range(3))
    if lp:
        o.append('    uint4 P0, P1, P2;\n')
        o.append('    yu_wait(fullb, 0u);' + lds('P', 0) + '\n')

    def stage(j, ivar, ph, nph, ind):
        s = j
        a = A[j % 2]
        iexpr = f'({ivar} + {j})'
        t = [f'{ind}{{   // stage {iexpr}, slot {s}\n']
        if lp:
            t.append(f'{ind}  bgo_dec({a}, P0, P1, P2, b4);\n')
        else:
            t.append(f'{ind}  yu_wait(fullb + 8 * {s}, {ph});\n')
            t.append(f'{ind}  {{ uint4 Q0, Q1, Q2;' + lds('Q', s) + f' bgo_dec({a}, Q0, Q1, Q2, b4); }}\n')
        t.append(f'{ind}  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n')
        t.append(''.join(f'{ind}  yu_mma_rs(d, {a}[{k}], bgo_dx + (uint64_t)(({s} * YU_STB + {32 * k}) >> 4));\n' for k in range(4)))
        t.append(f'{ind}  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n')
        if lp:
            s1 = (s + 1) % qs
            t.append(f'{ind}  if ({iexpr} + 1 < nk) {{ yu_wait(fullb + 8 * {s1}, {nph});' + lds('P', s1) + ' }\n')
        t.append(f'{ind}  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n')
        t.append(f'{ind}  if ({iexpr} >= 1 && (tid & 127) == 0) yu_arrive(emptyb + 8 * {(s - 1) % qs});\n')
        t.append(f'{ind}}}\n')
        return ''.join(t)
    if nr:
        o.append('#pragma unroll 1\n')
        o.append(f'    for (int bgo_r = 0; bgo_r < {nr}; ++bgo_r) {{\n')
        o.append(f'      const int bgo_i0 = bgo_r * {qs};\n      const uint32_t bgo_ph = (uint32_t)bgo_r & 1u;\n')
        for j in range(qs):
            o.append(stage(j, 'bgo_i0', 'bgo_ph', 'bgo_ph' if j + 1 < qs else '(bgo_ph ^ 1u)', '      '))
        o.append('    }\n')
    for j in range(nt):
        o.append(stage(j, str(nr * qs), f'{nr & 1}u', f'{nr & 1}u', '    '))
    return ''.join(o)


def _bgo_raw(var):
    """F5's XPE source with this variant's edits (before Y2's @@ substitutions), or None (anchor missing / unknown var)."""
    try:
        t = _f5y_raw('XPE')
    except Exception:
        return None
    if t is None:
        return None
    for a, b, c in _BGO_RENAMES:
        if t.count(a) != c:
            return None
        t = t.replace(a, b)
    var = str(var)
    if var == 'B':
        return t
    p = _bgo_parse(var)
    if p is None:
        return None
    lp, st, wo, cc, uu, kf = p
    if (t.count(_BGO_A_LOOP0) != 1 or t.count(_BGO_A_LOOP1) != 1 or t.count(_BGO_A_HELP) != 1
            or int(_Y2_QS) != 6 or 'constexpr int nk = YU_KB / 2;' not in t):
        return None
    i0 = t.index(_BGO_A_LOOP0)
    i1 = t.index(_BGO_A_LOOP1) + len(_BGO_A_LOOP1)
    if i1 <= i0:
        return None
    t = t[:i0] + _bgo_loop(lp, 32, int(_Y2_QS)) + t[i1:]
    t = t.replace(_BGO_A_HELP, _BGO_HELP)
    if st:
        if t.count(_BGO_M0) != 1:
            return None
        t = t.replace(_BGO_M0, _BGO_M1)
    if wo:
        if t.count(_BGO_W_S0) != 1 or t.count(_BGO_W_P) != 1:
            return None
        t = t.replace(_BGO_W_S0, _BGO_W_S0N).replace(_BGO_W_P, _BGO_W_PN)
    if cc:
        for a in (_BGO_C_N0, _BGO_C_Z0, _BGO_C_L0, _BGO_C_E0):
            if t.count(a) != 1:
                return None
        z0 = t.index(_BGO_C_Z0)
        z1 = t.index(_BGO_C_Z1, z0)
        t = t[:z0] + _BGO_C_ZN + t[z1:]
        t = t.replace(_BGO_C_N0, _BGO_C_N1).replace(_BGO_C_L0, _BGO_C_L1).replace(_BGO_C_E0, _BGO_C_E1)
    if uu:
        if t.count(_BGO_U_B0) != 1:
            return None
        u0 = t.index(_BGO_U_B0)
        u1 = t.find(_BGO_U_B1, u0)
        if u1 < 0:
            return None
        t = t[:u0] + _BGO_U_BODY + t[u1:]
    if kf:
        if t.count(_BGO_K_F0) != 1:
            return None
        t = t.replace(_BGO_K_F0, _BGO_K_F1)
    return t


def _bgo_is_w(var):
    p = _bgo_parse(var) if str(var) != 'B' else None
    return bool(p and p[2])


def _bgo_source(var):
    t = _bgo_raw(var)
    return None if t is None else _y2_source(t)


def _bgo_name(src):
    return 'bgoyu_' + _bgo_hashlib.sha256((src + ' '.join(_BGO_FLAGS)).encode()).hexdigest()[:16]


def _bgo_bg(box, src):
    try:
        box['ext'] = load_inline(_bgo_name(src), _BGO_CPP, cuda_sources=src, functions=['bgoyu_launch'],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
                                 extra_cuda_cflags=_BGO_FLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _bgo_launch(ext, u, x, out):
    return ext.bgoyu_launch(u["id"], u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                            torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])


def _bgo_check(u, w, ext, um=None):
    """Bitwise equality with the production yu kernel (which passed Y2's FP64 / one-hot self-check and the Q9b guard)
    on random rows, one-hot power-of-two rows on escaped and random columns, and x = 0. um: this route's launch dict
    (window-order weights) when it differs from the production route's u."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(6262)
    u16 = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = u["b4"] & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()[:96]
    del u16, e7
    cols = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:128 - int(esc_cols.numel())]])
    xs = [torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    oh = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
    p = torch.randint(-3, 4, (128,), device=dev, generator=g).double()
    oh[torch.arange(128, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
    xs += [oh, torch.zeros((128, k), dtype=torch.bfloat16, device=dev)]
    for x in xs:
        a = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        c = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        if _y2_launch(u, x, a) != 0 or _bgo_launch(ext, u if um is None else um, x, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if not (torch.equal(a.view(torch.int16), c.view(torch.int16)) and bool(torch.isfinite(c.float()).all())):
            return False
    return True



_BGO_OON = True
_BGO_O_SRC0 = '      const uint8_t* src=w+((long)nt*IT+i)*AB;\n'
_BGO_O_SRC1 = '      const uint8_t* src=w+((long)i*gridDim.x+nt)*AB;   /* BIGO W: window order */\n'
_BGO_O_L0 = '    #pragma unroll 1\n    for(int i=0;i<IT;i++) {\n      int s=i%ST;\n'
_BGO_O_L1 = ('    const uint64_t bg_d0=ol_desc(base);   /* BIGO S: slot s = descriptor of base + constant */\n'
             '    #pragma unroll\n    for(int i=0;i<IT;i++) {\n      const int s=i%ST;\n')
_BGO_O_A0 = '        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n'
_BGO_O_A1 = '        uint64_t aw=bg_d0+(uint64_t)((s*SB+(kk/4)*8192+(kk%4)*32)>>4);\n'
_BGO_O_X0 = '        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n'
_BGO_O_X1 = '        uint64_t ax=bg_d0+(uint64_t)((s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32)>>4);\n'
_BGO_OFLAGS = ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_BGO_OCPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint bgol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'


def _bgo_osource():
    """Source of the window-order, static-slot ol build (production config), or None if an anchor is missing."""
    import re as _bgo_re
    try:
        if tuple(_OC_OL_CONFIG) != (128, 128, 4, 3, 1, 1):
            return None
        src = _oc_olayer_source([_OC_OL_CONFIG])
    except Exception:
        return None
    for a in (_BGO_O_SRC0, _BGO_O_L0, _BGO_O_A0, _BGO_O_X0):
        if src.count(a) != 1:
            return None
    src = (src.replace(_BGO_O_SRC0, _BGO_O_SRC1).replace(_BGO_O_L0, _BGO_O_L1).replace(_BGO_O_A0, _BGO_O_A1)
           .replace(_BGO_O_X0, _BGO_O_X1))
    src = _bgo_re.sub(r'\bol_', 'bgol_', src)
    lt = 'template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nint bgol_launch_t('
    if src.count(lt) != 1 or src.count('int bgol_launch(int id,') != 1 or src.count('int bgol_map(') != 1:
        return None
    src = src.replace(lt, lt.replace('\nint ', '\nstatic int ')).replace('int bgol_map(', 'static int bgol_map(')
    return src


def _bgo_obg(box, src):
    try:
        name = 'bgol_' + _bgo_hashlib.sha256((src + ' '.join(_BGO_OFLAGS)).encode()).hexdigest()[:16]
        box['oext'] = load_inline(name, _BGO_OCPP, cuda_sources=src, functions=['bgol_launch'], no_implicit_headers=True,
                                  with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_BGO_OFLAGS)
    except Exception as e:
        box['oerr'] = f"{type(e).__name__}: {str(e)[:300]}"


def _bgo_owperm(wt):
    """Production ol pack ([128 n tiles][16 k64][64][64] BF16) -> window order [8 stages][128 n tiles][16 KB block]."""
    return wt.contiguous().view(128, 8, -1).permute(1, 0, 2).contiguous()


def _bgo_olaunch(ext, x, wt, out):
    return ext.bgol_launch(0, x.data_ptr(), wt.data_ptr(), out.data_ptr(), x.shape[0],
                           torch.cuda.current_stream(x.device).cuda_stream, 0)


def _bgo_ocheck(state, ext, wt, w):
    """Bitwise equality with the production ol launch (random rows, one-hot power-of-two rows, x = 0), then FP64."""
    p = state["oc_ol"]
    dev = wt.device
    g = torch.Generator(device=dev)
    g.manual_seed(7198)
    xs = [torch.randn((128, 1024), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    oh = torch.zeros((128, 1024), dtype=torch.bfloat16, device=dev)
    cols = torch.randperm(1024, device=dev, generator=g)[:128]
    pw = torch.randint(-3, 4, (128,), device=dev, generator=g).double()
    oh[torch.arange(128, device=dev), cols] = (2.0 ** pw).to(torch.bfloat16)
    xs += [oh, torch.zeros((128, 1024), dtype=torch.bfloat16, device=dev)]
    stream = torch.cuda.current_stream(dev).cuda_stream
    for x in xs:
        a = torch.full((128, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        c = torch.full((128, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        if (p["ext"].ol_launch(0, x.data_ptr(), p["weight"].data_ptr(), a.data_ptr(), 128, stream, 0) != 0
                or _bgo_olaunch(ext, x, wt, c) != 0):
            return False
        torch.cuda.synchronize(dev)
        if not (torch.equal(a.view(torch.int16), c.view(torch.int16)) and bool(torch.isfinite(c.float()).all())):
            return False
    ref = xs[0].double() @ w.double().t()
    got = torch.empty((128, 8192), dtype=torch.bfloat16, device=dev)
    if _bgo_olaunch(ext, xs[0], wt, got) != 0:
        return False
    torch.cuda.synchronize(dev)
    return float((got.double() - ref).norm() / ref.norm().clamp(min=1e-300)) <= 4e-3

def prepare(weights):
    t0 = _bgo_time.perf_counter()
    var = str(_BGO_VAR)
    box, th = {}, None
    try:
        if var not in ('', 'N') and torch.cuda.get_device_capability() == (9, 0):
            src = _bgo_source(var)
            if src is None:
                raise RuntimeError(f'variant {var!r}: anchor not found')
            th = _bgo_threading.Thread(target=_bgo_bg, args=(box, src), name='bgo_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[bgo] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    obox, oth = {}, None
    try:
        if _BGO_OON and torch.cuda.get_device_capability() == (9, 0):
            osrc = _bgo_osource()
            if osrc is None:
                raise RuntimeError('o m=128: anchor not found')
            oth = _bgo_threading.Thread(target=_bgo_obg, args=(obox, osrc), name='bgo_obuild', daemon=True)
            oth.start()
    except Exception as e:
        print(f"[bgo] o m=128 setup failed, off: {str(e)[:200]}", file=sys.stderr)
        oth = None
    state = _bgo_parent_prepare(weights)
    plan = None
    oplan = None
    if oth is not None:
        oth.join(timeout=max(1.0, _BGO_BUILD_BUDGET_S - (_bgo_time.perf_counter() - t0)))
        olate = oth.is_alive()
        obox = dict(obox)
        try:
            if olate or 'oext' not in obox:
                raise RuntimeError(f"build: {obox.get('oerr', 'not built / timed out')}")
            p = state.get("oc_ol") if isinstance(state, dict) else None
            w = weights.get("o")
            if p is None or w is None or tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
                raise RuntimeError("no production ol route / unsupported weights")
            wt = _bgo_owperm(p["weight"])
            if not _bgo_ocheck(state, obox['oext'], wt, w.contiguous()):
                raise RuntimeError("not bitwise equal to the production ol route")
            oplan = {'ext': obox['oext'], 'w': wt}
        except Exception as e:
            print(f"[bgo] o m=128 route off: {str(e)[:200]}", file=sys.stderr)
            oplan = None
    if th is not None:
        th.join(timeout=max(1.0, _BGO_BUILD_BUDGET_S - (_bgo_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            u = _f5y_route(state)
            w = weights.get(_BGO_KEY[0])
            if u is not None and w is not None:
                wpw = _bgo_wperm(u['wp']) if _bgo_is_w(var) else None
                if _bgo_check(u, w.contiguous(), box['ext'], None if wpw is None else dict(u, wp=wpw)):
                    plan = {'ext': box['ext'], 'var': var, 'wpw': wpw}
                else:
                    print(f"[bgo] variant {var} not bitwise equal to the production yu route -> parent", file=sys.stderr)
        except Exception as e:
            print(f"[bgo] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _BGO_VERBOSE:
        print(f"[bgo] var {var}: {'ON' if plan else 'off'}, o m=128 {'ON' if oplan else 'off'} "
              f"({_bgo_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['bgo'] = _kshare_modules({'plan': plan, 'oplan': oplan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('bgo') if isinstance(state, dict) else None
    op = st.get('oplan') if st else None
    if (op is not None and x.dim() == 2 and cfg["layer"] == "o" and x.shape[0] == 128 and cfg["n"] == 8192
            and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and x.device == op['w'].device):
        out = torch.empty((128, 8192), dtype=torch.bfloat16, device=x.device)
        if _bgo_olaunch(op['ext'], x, op['w'], out) == 0:
            return out
    pl = st.get('plan') if st else None
    if pl is not None and x.dim() == 2 and (cfg["layer"], x.shape[0]) == _BGO_KEY:
        u = _f5y_route(state)
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            if pl.get('wpw') is not None:
                u = dict(u, wp=pl['wpw'])
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _bgo_launch(pl['ext'], u, x, out) == 0:
                return out
    return _bgo_parent_kernel(data, state)

import hashlib as _s2p_hashlib
import threading as _s2p_threading
import time as _s2p_time

_S2P_ON = True
_S2P_UNP_KIND = -1
_S2P_POOL_KIND = 2
_S2P_BUILD_BUDGET_S = 240.0
_S2P_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_S2P_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int s2p_launch(int, int64_t, int64_t, int64_t, int64_t);\n")
_S2P_VERBOSE = False
_s2p_parent_prepare = prepare
_s2p_parent_kernel = kernel_fn

_S2P_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define S2D __device__ __forceinline__
S2D uint32_t s2_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
S2D void s2_wait(uint32_t b, uint32_t ph) {
  asm volatile("{.reg .pred p; S2W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra S2W;}" :: "r"(b),"r"(ph) : "memory");
}
S2D void s2_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
// K-major operand, 128B swizzle: SBO 1024 B per 8 rows
S2D uint64_t s2_desc(uint32_t a) { return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
S2D void s2_mma(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, 1, 1, 1, 0, 0;"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
    : "l"(a), "l"(b));
}
S2D void s2_mma256(float* d, uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "l"(a), "l"(b));
}
#define S2_FENCE_ACC128(acc) _Pragma("unroll") for (int j_ = 0; j_ < 128; j_++) asm volatile("" : "+f"(acc[j_]) :: "memory");
#define S2_FENCE_ACC(acc) _Pragma("unroll") for (int j_ = 0; j_ < 64; j_++) asm volatile("" : "+f"(acc[j_]) :: "memory");

// stmatrix one warpgroup's 64 x 128 accumulator tile (rows = tokens) into smem [64][136] bf16 (272 B rows), then
// 16 B coalesced stores to out[row0 + r][col0 + 0..127] (row stride N).
template<int N>
S2D void s2_store_tile(const float* acc, uint8_t* S, __nv_bfloat16* out, int row0, int col0, int t, int barid) {
  const int w = t / 32, l = t % 32;
  const uint32_t sa = s2_addr(S);
  #pragma unroll
  for (int j = 0; j < 16; j += 2) {
    __nv_bfloat162 r0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(acc[4 * j + 4], acc[4 * j + 5]);
    __nv_bfloat162 r3 = __floats2bfloat162_rn(acc[4 * j + 6], acc[4 * j + 7]);
    const int row = 16 * w + (l % 8) + 8 * ((l / 8) % 2), col = 8 * j + 8 * (l / 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(sa + row * 272 + col * 2), "r"(*(uint32_t*)&r0), "r"(*(uint32_t*)&r1), "r"(*(uint32_t*)&r2),
                    "r"(*(uint32_t*)&r3) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(barid) : "memory");
  __nv_bfloat16* o = out + (size_t)row0 * N + col0;
  #pragma unroll
  for (int q = 0; q < 8; q++) {
    const int c = q * 128 + t, row = c / 16, cc = c % 16;
    *(uint4*)(o + (size_t)row * N + cc * 8) = *(const uint4*)(S + row * 272 + cc * 16);
  }
}

// ---------------------------------------------------------------- unpooler:256 (128 x 128 tiles, 2 consumer WGs)
template<int N, int K, int ST, int CL, int DED, int E0, int POL = 1>
__global__ __launch_bounds__(384, 1) void s2pu_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out) {
  constexpr int SB = 32768, XOFF = 16384, IT = K / 64, NWT = N / 128;
  constexpr int STG = ST * SB, BAR = STG + (DED ? 2 * 17408 : 0);
  static_assert(IT > ST && ST * SB >= 2 * 17408, "ring");
  extern __shared__ __align__(1024) uint8_t s2_sm[];
  const uint32_t raw = s2_addr(s2_sm), base = (raw + 1023u) & ~1023u;
  uint8_t* smp = s2_sm + (base - raw);
  const uint32_t full = base + BAR, empty = full + ST * 8;
  const int tid = threadIdx.x, bid = blockIdx.x, tt = bid % 2, wt = bid / 2;
  uint64_t pw = 0, px = 0;
  const int lead = E0 ? 0 : 256;     // the thread that initialises the barriers and issues the first ring
  if (tid == lead || tid == 256) {
    if (POL == 2) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  }
  if (tid == lead) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    #pragma unroll
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full + s * 8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],2;" :: "r"(empty + s * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const uint8_t* src = wp + (size_t)wt * 16384;
  auto issue = [&](int i, uint32_t fb, uint32_t dst) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(fb), "r"(SB) : "memory");
    if constexpr (POL == 0) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                   :: "r"(dst), "l"(src), "r"(16384), "r"(fb) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"
                   :: "r"(dst + XOFF), "l"(&tx), "r"(tt * 128), "r"(i), "r"(fb) : "memory");
    } else {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
                   :: "r"(dst), "l"(src), "r"(16384), "r"(fb), "l"(pw) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"
                   :: "r"(dst + XOFF), "l"(&tx), "r"(tt * 128), "r"(i), "r"(fb), "l"(px) : "memory");
    }
    src += (size_t)NWT * 16384;
  };
  if (tid == lead) {
    #pragma unroll 1
    for (int i = 0; i < ST; i++) issue(i, full + i * 8, base + i * SB);
  }
  __syncthreads();
  const int g = tid / 128, t = tid % 128;
  if (tid >= 256) {
    if (tid == 256) {
      src = wp + (size_t)wt * 16384 + (size_t)ST * NWT * 16384;
      uint32_t eb = empty, fb = full, dst = base, eph = 0;
      int s = 0;
      #pragma unroll 1
      for (int i = ST; i < IT; i++) {
        s2_wait(eb, eph);
        issue(i, fb, dst);
        s = (s + 1 == ST) ? 0 : s + 1; eph ^= (s == 0);
        eb = s ? eb + 8 : empty; fb = s ? fb + 8 : full; dst = s ? dst + SB : base;
      }
    }
  } else {
    float acc[64];
    #pragma unroll
    for (int j = 0; j < 64; j++) acc[j] = 0.f;
    const uint64_t dx0 = s2_desc(base + XOFF + g * 8192), dw0 = s2_desc(base);
    int si = 0, ps = 0;
    uint32_t fph = 0, so = 0;
    #pragma unroll 1
    for (int i = 0; i < IT; i++) {
      s2_wait(full + si * 8, fph);
      S2_FENCE_ACC(acc)
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) s2_mma(acc, dx0 + so + kk * 2, dw0 + so + kk * 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      S2_FENCE_ACC(acc)
      if (i > 0 && t == 0) s2_arrive(empty + ps * 8);
      ps = si; si = (si + 1 == ST) ? 0 : si + 1; fph ^= (si == 0);
      so = si ? so + (SB >> 4) : 0u;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    S2_FENCE_ACC(acc)
    if (!DED) asm volatile("bar.sync 1, 256;" ::: "memory");    // both warpgroups are past the ring
    s2_store_tile<N>(acc, smp + (DED ? STG : 0) + g * 17408, out, tt * 128 + g * 64, wt * 128, t, 2 + g);
  }
}

// ---------------------------------------------------------------- pooler:256 (128 W x 64 token tiles, 1 consumer WG)
template<int N, int K, int ST, int E0>
__global__ __launch_bounds__(384, 1) void s2pp_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out) {
  constexpr int SB = 24576, XOFF = 16384, IT = K / 64, NWT = N / 128;
  static_assert(IT > ST && ST * SB >= 17408, "ring");
  extern __shared__ __align__(1024) uint8_t s2_sm[];
  const uint32_t raw = s2_addr(s2_sm), base = (raw + 1023u) & ~1023u;
  uint8_t* smp = s2_sm + (base - raw);
  const uint32_t full = base + ST * SB, empty = full + ST * 8;
  const int tid = threadIdx.x, bid = blockIdx.x, tt = bid % 4, wt = bid / 4;
  const int lead = E0 ? 0 : 256;
  if (tid == lead) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    #pragma unroll
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full + s * 8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(empty + s * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const uint8_t* src = wp + (size_t)wt * 16384;
  auto issue = [&](int i, uint32_t fb, uint32_t dst) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(fb), "r"(SB) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                 :: "r"(dst), "l"(src), "r"(16384), "r"(fb) : "memory");
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"
                 :: "r"(dst + XOFF), "l"(&tx), "r"(tt * 64), "r"(i), "r"(fb) : "memory");
    src += (size_t)NWT * 16384;
  };
  if (tid == lead) {
    #pragma unroll 1
    for (int i = 0; i < ST; i++) issue(i, full + i * 8, base + i * SB);
  }
  __syncthreads();
  const int g = tid / 128, t = tid % 128;
  if (tid >= 256) {
    if (tid == 256) {
      src = wp + (size_t)wt * 16384 + (size_t)ST * NWT * 16384;
      uint32_t eb = empty, fb = full, dst = base, eph = 0;
      int s = 0;
      #pragma unroll 1
      for (int i = ST; i < IT; i++) {
        s2_wait(eb, eph);
        issue(i, fb, dst);
        s = (s + 1 == ST) ? 0 : s + 1; eph ^= (s == 0);
        eb = s ? eb + 8 : empty; fb = s ? fb + 8 : full; dst = s ? dst + SB : base;
      }
    }
  } else if (g == 0) {
    float acc[64];
    #pragma unroll
    for (int j = 0; j < 64; j++) acc[j] = 0.f;
    const uint64_t dx0 = s2_desc(base + XOFF), dw0 = s2_desc(base);
    int si = 0, ps = 0;
    uint32_t fph = 0, so = 0;
    #pragma unroll 1
    for (int i = 0; i < IT; i++) {
      s2_wait(full + si * 8, fph);
      S2_FENCE_ACC(acc)
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) s2_mma(acc, dx0 + so + kk * 2, dw0 + so + kk * 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      S2_FENCE_ACC(acc)
      if (i > 0 && t == 0) s2_arrive(empty + ps * 8);
      ps = si; si = (si + 1 == ST) ? 0 : si + 1; fph ^= (si == 0);
      so = si ? so + (SB >> 4) : 0u;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    S2_FENCE_ACC(acc)
    // this warpgroup is the only reader of the ring and every issued copy has landed: stage 0 is free for staging
    s2_store_tile<N>(acc, smp, out, tt * 64, wt * 128, t, 2);
  }
}

using S2Encode = decltype(&cuTensorMapEncodeTiled);
static int s2_xmap(CUtensorMap* tm, const void* ptr, int rows, int K, int box) {
  static S2Encode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (rc != cudaSuccess || !encode) { encode = nullptr; return -100; }
  }
  uint64_t dims[] = {64, uint64_t(rows), uint64_t(K / 64)}, stride[] = {uint64_t(K) * 2, 128};
  uint32_t b[] = {64, uint32_t(box), 1}, es[] = {1, 1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int N, int K, int ST, int CL, int DED, int E0, int POL = 1>
static int s2pu_launch_t(int64_t x, int64_t w, int64_t out, int64_t stream) {
  constexpr int SMEM = ST * 32768 + (DED ? 2 * 17408 : 0) + ST * 16 + 1024;
  static_assert(SMEM <= 232448, "smem");
  auto fn = s2pu_kernel<N, K, ST, CL, DED, E0, POL>;
  static int configured = 0;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) return rc;
    configured = 1;
  }
  CUtensorMap tm;
  int rc = s2_xmap(&tm, (void*)x, 256, K, 128); if (rc) return rc;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * (N / 128)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = CL ? 1 : 0;
  rc = (int)cudaLaunchKernelEx(&cfg, fn, tm, (const uint8_t*)w, (__nv_bfloat16*)out);
  if (rc) return rc;
  return int(cudaGetLastError());
}
template<int N, int K, int ST, int E0>
static int s2pp_launch_t(int64_t x, int64_t w, int64_t out, int64_t stream) {
  constexpr int SMEM = ST * 24576 + ST * 16 + 1024;
  static_assert(SMEM <= 232448, "smem");
  auto fn = s2pp_kernel<N, K, ST, E0>;
  static int configured = 0;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) return rc;
    configured = 1;
  }
  CUtensorMap tm;
  int rc = s2_xmap(&tm, (void*)x, 256, K, 64); if (rc) return rc;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * (N / 128)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = (cudaStream_t)stream;
  rc = (int)cudaLaunchKernelEx(&cfg, fn, tm, (const uint8_t*)w, (__nv_bfloat16*)out);
  if (rc) return rc;
  return int(cudaGetLastError());
}

// ---------------------------------------------------------------- unpooler:256 alt (64 tokens x 256 W rows, 1 consumer WG)
// stage = x 8 KB (64 tokens) + W 32 KB (two adjacent 128-row tiles of the same pack = one 32 KB bulk copy); m64n256k16.
template<int N, int K, int ST, int POL>
__global__ __launch_bounds__(384, 1) void s2pv_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out) {
  constexpr int SB = 40960, XOFF = 32768, IT = K / 64, NWT = N / 128;
  static_assert(IT > ST && ST * SB >= 64 * 528, "ring");
  extern __shared__ __align__(1024) uint8_t s2_sm[];
  const uint32_t raw = s2_addr(s2_sm), base = (raw + 1023u) & ~1023u;
  uint8_t* smp = s2_sm + (base - raw);
  const uint32_t full = base + ST * SB, empty = full + ST * 8;
  const int tid = threadIdx.x, bid = blockIdx.x, tt = bid % 4, wt2 = bid / 4;   // wt2: 256-row W tile
  uint64_t pw = 0, px = 0;
  if (tid == 0 || tid == 256) {
    if (POL) {
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pw));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
    }
  }
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    #pragma unroll
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full + s * 8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(empty + s * 8) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const uint8_t* src = wp + (size_t)wt2 * 32768;
  auto issue = [&](int i, uint32_t fb, uint32_t dst) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(fb), "r"(SB) : "memory");
    if (POL) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
                   :: "r"(dst), "l"(src), "r"(32768), "r"(fb), "l"(pw) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"
                   :: "r"(dst + XOFF), "l"(&tx), "r"(tt * 64), "r"(i), "r"(fb), "l"(px) : "memory");
    } else {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                   :: "r"(dst), "l"(src), "r"(32768), "r"(fb) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"
                   :: "r"(dst + XOFF), "l"(&tx), "r"(tt * 64), "r"(i), "r"(fb) : "memory");
    }
    src += (size_t)NWT * 16384;
  };
  if (tid == 0) {
    #pragma unroll 1
    for (int i = 0; i < ST; i++) issue(i, full + i * 8, base + i * SB);
  }
  __syncthreads();
  const int g = tid / 128, t = tid % 128;
  if (tid >= 256) {
    if (tid == 256) {
      src = wp + (size_t)wt2 * 32768 + (size_t)ST * NWT * 16384;
      uint32_t eb = empty, fb = full, dst = base, eph = 0;
      int s = 0;
      #pragma unroll 1
      for (int i = ST; i < IT; i++) {
        s2_wait(eb, eph);
        issue(i, fb, dst);
        s = (s + 1 == ST) ? 0 : s + 1; eph ^= (s == 0);
        eb = s ? eb + 8 : empty; fb = s ? fb + 8 : full; dst = s ? dst + SB : base;
      }
    }
  } else if (g == 0) {
    float acc[128];
    #pragma unroll
    for (int j = 0; j < 128; j++) acc[j] = 0.f;
    const uint64_t dx0 = s2_desc(base + XOFF), dw0 = s2_desc(base);
    int si = 0, ps = 0;
    uint32_t fph = 0, so = 0;
    #pragma unroll 1
    for (int i = 0; i < IT; i++) {
      s2_wait(full + si * 8, fph);
      S2_FENCE_ACC128(acc)
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int kk = 0; kk < 4; kk++) s2_mma256(acc, dx0 + so + kk * 2, dw0 + so + kk * 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      S2_FENCE_ACC128(acc)
      if (i > 0 && t == 0) s2_arrive(empty + ps * 8);
      ps = si; si = (si + 1 == ST) ? 0 : si + 1; fph ^= (si == 0);
      so = si ? so + (SB >> 4) : 0u;
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    S2_FENCE_ACC128(acc)
    // 64 tokens x 256 W rows -> smem [64][264] bf16 (528 B rows) -> 16 B coalesced stores
    const int w = t / 32, l = t % 32;
    const uint32_t sa = s2_addr(smp);
    #pragma unroll
    for (int j = 0; j < 32; j += 2) {
      __nv_bfloat162 r0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
      __nv_bfloat162 r1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(acc[4 * j + 4], acc[4 * j + 5]);
      __nv_bfloat162 r3 = __floats2bfloat162_rn(acc[4 * j + 6], acc[4 * j + 7]);
      const int row = 16 * w + (l % 8) + 8 * ((l / 8) % 2), col = 8 * j + 8 * (l / 16);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                   :: "r"(sa + row * 528 + col * 2), "r"(*(uint32_t*)&r0), "r"(*(uint32_t*)&r1), "r"(*(uint32_t*)&r2),
                      "r"(*(uint32_t*)&r3) : "memory");
    }
    asm volatile("bar.sync 2, 128;" ::: "memory");
    __nv_bfloat16* o = out + (size_t)(tt * 64) * N + wt2 * 256;
    #pragma unroll
    for (int q = 0; q < 16; q++) {
      const int c = q * 128 + t, row = c / 32, cc = c % 32;
      *(uint4*)(o + (size_t)row * N + cc * 8) = *(const uint4*)(smp + row * 528 + cc * 16);
    }
  }
}
template<int N, int K, int ST, int POL>
static int s2pv_launch_t(int64_t x, int64_t w, int64_t out, int64_t stream) {
  constexpr int SMEM = ST * 40960 + ST * 16 + 1024;
  static_assert(SMEM <= 232448, "smem");
  auto fn = s2pv_kernel<N, K, ST, POL>;
  static int configured = 0;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if (rc) return rc;
    configured = 1;
  }
  CUtensorMap tm;
  int rc = s2_xmap(&tm, (void*)x, 256, K, 64); if (rc) return rc;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(4 * (N / 256)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = (cudaStream_t)stream;
  rc = (int)cudaLaunchKernelEx(&cfg, fn, tm, (const uint8_t*)w, (__nv_bfloat16*)out);
  if (rc) return rc;
  return int(cudaGetLastError());
}
// kind 0: unpooler ST6 no cluster; 1: unpooler ST5 cluster + dedicated staging; 2: pooler ST8
int s2p_launch(int kind, int64_t x, int64_t w, int64_t out, int64_t stream) {
  switch (kind) {
    case 0: return s2pu_launch_t<8192, 4096, 6, 0, 0, 0>(x, w, out, stream);
    case 1: return s2pu_launch_t<8192, 4096, 5, 1, 1, 0>(x, w, out, stream);
    case 2: return s2pp_launch_t<4096, 8192, 8, 0>(x, w, out, stream);
    case 3: return s2pp_launch_t<4096, 8192, 9, 0>(x, w, out, stream);
    case 4: return s2pp_launch_t<4096, 8192, 8, 1>(x, w, out, stream);
    case 5: return s2pu_launch_t<8192, 4096, 5, 1, 1, 1>(x, w, out, stream);
    case 6: return s2pu_launch_t<8192, 4096, 6, 0, 0, 1>(x, w, out, stream);
    case 7: return s2pp_launch_t<4096, 8192, 7, 0>(x, w, out, stream);
    case 8: return s2pv_launch_t<8192, 4096, 5, 0>(x, w, out, stream);
    case 9: return s2pv_launch_t<8192, 4096, 5, 1>(x, w, out, stream);
    case 10: return s2pv_launch_t<8192, 4096, 4, 0>(x, w, out, stream);
    case 11: return s2pu_launch_t<8192, 4096, 5, 1, 1, 1, 0>(x, w, out, stream);
    case 12: return s2pu_launch_t<8192, 4096, 6, 0, 0, 1, 0>(x, w, out, stream);
    case 13: return s2pu_launch_t<8192, 4096, 5, 1, 1, 1, 2>(x, w, out, stream);
    case 14: return s2pu_launch_t<8192, 4096, 5, 0, 1, 1, 0>(x, w, out, stream);
    default: return -99;
  }
}
"""

def _s2p_bg(box):
    try:
        name = 's2p_' + _s2p_hashlib.sha256((_S2P_SRC + ' '.join(_S2P_FLAGS)).encode()).hexdigest()[:16]
        box['ext'] = load_inline(name, _S2P_CPP, cuda_sources=_S2P_SRC, functions=['s2p_launch'], no_implicit_headers=True,
                                 with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_S2P_FLAGS,
                                 extra_ldflags=['-lcuda'])
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _s2p_swz_index(n, k, dev):
    r = torch.arange(128, device=dev).view(128, 1)
    p = torch.arange(8, device=dev).view(1, 8)
    return (p ^ (r % 8)).view(1, 1, 128, 8, 1).expand(k // 64, n // 128, 128, 8, 8)


def _s2p_pack(w):
    """W [N, K] bf16 -> [K/64][N/128][128][64] with the 128B swizzle; None unless the inverse reproduces W bitwise."""
    n, k = w.shape
    idx = _s2p_swz_index(n, k, w.device)
    pk = torch.gather(w.view(n // 128, 128, k // 64, 8, 8).permute(2, 0, 1, 3, 4), 3, idx).contiguous()
    back = torch.gather(pk.view(k // 64, n // 128, 128, 8, 8), 3, idx).permute(1, 2, 0, 3, 4).reshape(n, k)
    ok = torch.equal(back.view(torch.int16), w.view(torch.int16))
    del back
    return pk if ok else None


def _s2p_launch(ext, u, x, out):
    return ext.s2p_launch(u["kind"], x.data_ptr(), u["wp"].data_ptr(), out.data_ptr(),
                          torch.cuda.current_stream(x.device).cuda_stream)


def _s2p_selfcheck(u, w, ext):
    """random rows vs FP64, x = 0 -> 0, one-hot rows x = 2^p at one column -> exactly 2^p * W[:, col] (BF16 value)."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(2560)
    out = torch.empty((256, n), dtype=torch.bfloat16, device=dev)
    for _ in range(2):
        x = torch.randn((256, k), device=dev, generator=g).to(torch.bfloat16)
        out.fill_(float('nan'))
        if _s2p_launch(ext, u, x, out) != 0:
            return False
        ref = x.double() @ w.double().t()
        torch.cuda.synchronize(dev)
        if not bool(torch.isfinite(out).all()):
            return False
        err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-300))
        rows = float(((out.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-300)).max())
        if not (err <= 4e-3 and rows <= 2e-2):
            return False
    x = torch.zeros((256, k), dtype=torch.bfloat16, device=dev)
    out.fill_(float('nan'))
    if _s2p_launch(ext, u, x, out) != 0:
        return False
    torch.cuda.synchronize(dev)
    if not bool((out == 0).all()):
        return False
    cols = torch.randperm(k, device=dev, generator=g)[:256]
    p = torch.randint(-3, 4, (256,), device=dev, generator=g).double()
    x = torch.zeros((256, k), dtype=torch.bfloat16, device=dev)
    x[torch.arange(256, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
    out.fill_(float('nan'))
    if _s2p_launch(ext, u, x, out) != 0:
        return False
    torch.cuda.synchronize(dev)
    ref = (w.t()[cols].double() * (2.0 ** p)[:, None]).to(torch.bfloat16)
    return bool((out.float() == ref.float()).all())


def _s2p_watchdog_off(state, key):
    w8 = state.get('y8w') if isinstance(state, dict) else None
    return bool(w8) and (w8['twin'].get(key) is not None or (key[0], _y8_bucket(key[1])) in w8['linear'])


def prepare(weights):
    t0 = _s2p_time.perf_counter()
    box, th = {}, None
    want = {}
    if int(_S2P_UNP_KIND) in (0, 1, 5, 6, 8, 9, 11, 12, 13, 14):
        want[('unpooler', 256)] = (int(_S2P_UNP_KIND), 8192, 4096)
    if int(_S2P_POOL_KIND) in (2, 3, 4, 7):
        want[('pooler', 256)] = (int(_S2P_POOL_KIND), 4096, 8192)
    try:
        if _S2P_ON and want and torch.cuda.get_device_capability() == (9, 0):
            th = _s2p_threading.Thread(target=_s2p_bg, args=(box,), name='s2p_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[s2p] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _s2p_parent_prepare(weights)
    routes = {}
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _S2P_BUILD_BUDGET_S - (_s2p_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            ext = box['ext']
            for key, (kind, n, k) in want.items():
                try:
                    w = weights.get(key[0])
                    if _s2p_watchdog_off(state, key):
                        raise RuntimeError("Y8 watchdog decision for the shape")
                    if (w is None or tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or not w.is_cuda
                            or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
                        raise RuntimeError("unsupported weights / device")
                    w = w.contiguous()
                    pk = _s2p_pack(w)
                    if pk is None:
                        raise RuntimeError("pack round trip mismatch")
                    u = {"kind": kind, "n": n, "k": k, "wp": pk}
                    if not _s2p_selfcheck(u, w, ext):
                        raise RuntimeError("self-check failed")
                    routes[key] = u
                except Exception as e:
                    print(f"[s2p] {key[0]} m={key[1]} route off: {str(e)[:200]}", file=sys.stderr)
            plan = {'ext': ext, 'routes': routes} if routes else None
        except Exception as e:
            print(f"[s2p] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _S2P_VERBOSE:
        print(f"[s2p] routes {sorted(routes) if plan else []} ({_s2p_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['s2p'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('s2p') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if pl is not None and x.dim() == 2:
        u = pl['routes'].get((cfg["layer"], x.shape[0]))
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _s2p_launch(pl['ext'], u, x, out) == 0:
                return out
    return _s2p_parent_kernel(data, state)

import hashlib as _p6t_hashlib
import threading as _p6t_threading
import time as _p6t_time

_P6T_VAR = 'SMWER'
_P6T_KEY = ('pooler', 128)
_P6T_BUILD_BUDGET_S = 240.0
_P6T_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_P6T_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
            "int p6tx_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
_P6T_VERBOSE = False
_p6t_parent_prepare = prepare
_p6t_parent_kernel = kernel_fn

_P6T_U64_0 = '    case 1: return p64x_launch_t<8192, 4096, 2>(wp, rsl, x, out, m, stream, b4, wdec_bits);   // unpooler (U64)\n'
_P6T_A_LOOP0 = '  uint32_t A0[4][4], A1[4][4];\n#define P6_STAGE(AR, ii) {'
_P6T_A_LOOP1 = '#undef P6_STAGE\n'
_P6T_A_HELPAT = 'constexpr int P6_QS = '
_P6T_HELP = r"""XD void p6t_dec(uint32_t (&A)[4][4], const uint4 q0, const uint4 q1, const uint4 q2, uint32_t b4) {   // P64's decode
  const uint32_t lw_[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const uint32_t cw_[4] = {q2.x, q2.y, q2.z, q2.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t C = cw_[k], C2 = C >> 4;
    const uint32_t H03 = ((C & 0x07070707u) + b4) | ((C & 0x08080808u) << 4);
    const uint32_t H47 = ((C2 & 0x07070707u) + b4) | ((C2 & 0x08080808u) << 4);
    A[k][0] = __byte_perm(lw_[2 * k], H03, 0x5140); A[k][1] = __byte_perm(lw_[2 * k], H03, 0x7362);
    A[k][2] = __byte_perm(lw_[2 * k + 1], H47, 0x5140); A[k][3] = __byte_perm(lw_[2 * k + 1], H47, 0x7362);
  }
}
"""
_P6T_M0 = ("    const int tl = (lane & 3) * 2;\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + tl * P6_PT + row * 2) = __float2bfloat16_rn(d[4 * j]);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * P6_PT + row * 2) = __float2bfloat16_rn(d[4 * j + 1]);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + tl * P6_PT + (row + 8) * 2) = __float2bfloat16_rn(d[4 * j + 2]);\n"
           "    *reinterpret_cast<__nv_bfloat16*>(T + (tl + 1) * P6_PT + (row + 8) * 2) = __float2bfloat16_rn(d[4 * j + 3]); })\n")
_P6T_M1 = ("    {   /* P64T M: stmatrix .trans: lanes 0-7 / 8-15 address token (lane & 7) of W rows +0 / +8 */\n"
           "      const __nv_bfloat162 lo_ = __floats2bfloat162_rn(d[4 * j], d[4 * j + 1]);   /* no top-level commas: macro argument */\n"
           "      const __nv_bfloat162 hi_ = __floats2bfloat162_rn(d[4 * j + 2], d[4 * j + 3]);\n"
           "      const uint32_t sa_ = (uint32_t)__cvta_generic_to_shared(T + (lane & 7) * P6_PT + (w4 * 16 + ((lane >> 3) & 1) * 8) * 2);\n"
           "      asm volatile(\"stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\"\n"
           "                   :: \"r\"(sa_), \"r\"(*reinterpret_cast<const uint32_t*>(&lo_)), \"r\"(*reinterpret_cast<const uint32_t*>(&hi_)) : \"memory\"); } })\n")
_P6T_W_S0 = '      p6_bulk(sbase, wp + ((size_t)rt * KB + kb0) * (size_t)P6_GS, P6_CB, fullb, pw0);\n'
_P6T_W_S0N = '      p6_bulk(sbase, wp + (size_t)blockIdx.x * (size_t)P6_GS, P6_CB, fullb, pw0);   // P64T W: window order\n'
_P6T_W_P = '        p6_bulk(sbase + s * P6_STB, wp + ((size_t)rt * KB + kb) * (size_t)P6_GS, P6_CB, fb, pw);\n'
_P6T_W_PN = ('        p6_bulk(sbase + s * P6_STB, wp + ((size_t)i * (size_t)(CL ? (NN / 64) * 2 : NN / 64) + blockIdx.x) * (size_t)P6_GS,'
             ' P6_CB, fb, pw);   // P64T W\n')
_P6T_E0 = 'createpolicy.fractional.L2::evict_first.b64'
_P6T_E1 = 'createpolicy.fractional.L2::evict_normal.b64'
_P6T_U0 = r"""#pragma unroll 1
        for (uint32_t e = 0; e < cnt; ++e) {
          const uint32_t en = el[1 + e];
          const float wv = __uint_as_float(en << 16);
          const int kk = (en >> 16) & 63;
          float* const cr = corr + ((en >> 22) & 63) * 128;
          const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x0 + (((kk >> 3) ^ (ta & 7)) << 4) + ((kk & 7) << 1)));
          float c = cr[ia]; c = fmaf(xv, wv, c); c = fmaf(xv, nwd, c); cr[ia] = c;
        }
"""
_P6T_U1 = r"""        uint32_t e = 0;   // P64T U: two list entries per step, read-modify-writes in list order
#pragma unroll 1
        for (; e + 2 <= cnt; e += 2) {
          const uint32_t en0 = el[1 + e], en1 = el[2 + e];
          const int kk0 = (en0 >> 16) & 63, kk1 = (en1 >> 16) & 63;
          const float xv0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x0 + (((kk0 >> 3) ^ (ta & 7)) << 4) + ((kk0 & 7) << 1)));
          const float xv1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x0 + (((kk1 >> 3) ^ (ta & 7)) << 4) + ((kk1 & 7) << 1)));
          float* const c0 = corr + ((en0 >> 22) & 63) * 128 + ia;
          float* const c1 = corr + ((en1 >> 22) & 63) * 128 + ia;
          float c = *c0; c = fmaf(xv0, __uint_as_float(en0 << 16), c); c = fmaf(xv0, nwd, c); *c0 = c;
          c = *c1; c = fmaf(xv1, __uint_as_float(en1 << 16), c); c = fmaf(xv1, nwd, c); *c1 = c;
        }
        if (e < cnt) {
          const uint32_t en = el[1 + e];
          const int kk = (en >> 16) & 63;
          const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x0 + (((kk >> 3) ^ (ta & 7)) << 4) + ((kk & 7) << 1)));
          float* const cr = corr + ((en >> 22) & 63) * 128 + ia;
          float c = *cr; c = fmaf(xv, __uint_as_float(en << 16), c); c = fmaf(xv, nwd, c); *cr = c;
        }
"""


def _p6t_parse(var):
    """'S', 'SMWU', 'W', ... -> dict of the edit flags, or None."""
    f = dict.fromkeys('SMWUER', False)
    for c in str(var):
        if c not in f or f[c]:
            return None
        f[c] = True
    return f


def _p6t_loop():
    """C text of the consumer mainloop (replaces P64's P6_STAGE loop). Warpgroup wg takes stages i = 8 r + wg + 2 j
    (j = 0..3) of round r: ring slot wg + 2 j, full-barrier phase r & 1; the release of the warpgroup's previous stage
    (slot wg + 2 ((j + 3) % 4)) after wgmma.wait_group 1, exactly as P6_STAGE does with i - 2."""
    o = ['  uint32_t A0[4][4], A1[4][4];\n',
         '  static_assert(QS == 8 && nk % 8 == 0 && P6_QS * P6_STB + 1024 < (1 << 18), "P64T loop geometry");\n',
         '  const uint64_t p6t_dx = p6_desc(sbase + wg * P6_STB + P6_WSL);   // x tile of slot wg; slot wg + 2j adds (2j * P6_STB) >> 4\n',
         '  const uint32_t p6t_fb = fullb + 8 * wg, p6t_eb = emptyb + 8 * wg;\n',
         '  const unsigned char* const p6t_fr = gb + wg * P6_STB + w4 * 1536 + lane * 16;   // fragments in slot wg\n',
         '#pragma unroll 1\n',
         '  for (int p6t_r = 0; p6t_r < nk / 8; ++p6t_r) {\n',
         '    const uint32_t p6t_ph = (uint32_t)p6t_r & 1u;\n']
    for j in range(4):
        a = ('A0', 'A1')[j % 2]
        so = f'{2 * j} * P6_STB'
        o.append(f'    {{   // stage 8r + wg + {2 * j}, slot wg + {2 * j}\n')
        o.append(f'      p6_wait(p6t_fb + {16 * j}, p6t_ph);\n')
        o.append(f'      {{ const uint4 q0_ = *reinterpret_cast<const uint4*>(p6t_fr + {so}), '
                 f'q1_ = *reinterpret_cast<const uint4*>(p6t_fr + {so} + 512), '
                 f'q2_ = *reinterpret_cast<const uint4*>(p6t_fr + {so} + 1024); p6t_dec({a}, q0_, q1_, q2_, b4); }}\n')
        o.append('      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n')
        for k in range(4):
            o.append(f'      p6_mma_rs(d, {a}[{k}], p6t_dx + (uint64_t)(({so} + {32 * k}) >> 4));\n')
        o.append('      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n')
        o.append('      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n')
        prev = 16 * ((j + 3) % 4)
        cond = '(p6t_r > 0 && t == 0)' if j == 0 else '(t == 0)'
        o.append(f'      if {cond} p6_arrive(p6t_eb + {prev});\n')
        o.append('    }\n')
    o.append('  }\n')
    return ''.join(o)


def _p6t_source(var):
    """P64's production source (P6_CORR_ON 1, P6_CG 2, P6_WG0 0) with this variant's edits and p6tx_* symbols, or
    None (an anchor is missing / unknown variant)."""
    var = str(var)
    try:
        if str(_P64_CVAR or '') != '' or int(_P64_QS) != 8:
            return None
        t = _p64_source()
    except Exception:
        return None
    if t.count(_P6T_U64_0) != 1 or 'P6_WG0 0' not in t:
        return None
    t = t.replace(_P6T_U64_0, '')
    t = _p6t_rename(t)
    if t is None:
        return None
    if var == 'B':
        return t
    f = _p6t_parse(var)
    if f is None:
        return None
    if f['S']:
        if t.count(_P6T_A_LOOP0) != 1 or t.count(_P6T_A_LOOP1) != 1 or t.count(_P6T_A_HELPAT) != 1:
            return None
        i0 = t.index(_P6T_A_LOOP0)
        i1 = t.index(_P6T_A_LOOP1) + len(_P6T_A_LOOP1)
        if i1 <= i0:
            return None
        t = t[:i0] + _p6t_loop() + t[i1:]
        t = t.replace(_P6T_A_HELPAT, _P6T_HELP + _P6T_A_HELPAT)
    if f['M']:
        if t.count(_P6T_M0) != 1:
            return None
        t = t.replace(_P6T_M0, _P6T_M1)
    if f['W']:
        if t.count(_P6T_W_S0) != 1 or t.count(_P6T_W_P) != 1:
            return None
        t = t.replace(_P6T_W_S0, _P6T_W_S0N).replace(_P6T_W_P, _P6T_W_PN)
    if f['E']:
        if t.count(_P6T_E0) != 2:
            return None
        t = t.replace(_P6T_E0, _P6T_E1)
    if f['R']:
        if t.count('#define P6_CG 2\n') != 1:
            return None
        t = t.replace('#define P6_CG 2\n', '#define P6_CG 1\n')
    if f['U']:
        if t.count(_P6T_U0) != 1:
            return None
        t = t.replace(_P6T_U0, _P6T_U1)
    return t


def _p6t_rename(t):
    """p64x_* CUDA symbols -> p6tx_* (kernel 3 uses, launch template 2, entry point 1)."""
    for a, b, c in (('p64x_kernel', 'p6tx_kernel', 3), ('p64x_launch_t', 'p6tx_launch_t', 2),
                    ('int p64x_launch(', 'int p6tx_launch(', 1)):
        if t.count(a) != c:
            return None
        t = t.replace(a, b)
    return None if 'p64x_' in t else t


def _p6t_is_w(var):
    f = _p6t_parse(var) if str(var) != 'B' else None
    return bool(f and f['W'])


def _p6t_name(src):
    return 'p6tx_' + _p6t_hashlib.sha256((src + ' '.join(_P6T_FLAGS)).encode()).hexdigest()[:16]


def _p6t_bg(box, src):
    try:
        box['ext'] = load_inline(_p6t_name(src), _P6T_CPP, cuda_sources=src, functions=['p6tx_launch'],
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
                                 extra_cuda_cflags=_P6T_FLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _p6t_wperm(wp, nn=4096, kk=8192):
    """P64's pooler pack [rt][kb][6208 B] -> window order [i][rt][sp] (CTA 2 rt + sp reads block i * 128 + CTA at its
    stage i, which is P64's k block sp * 64 + i). A lossless permutation of whole blocks into a new buffer."""
    nrt, kbn = nn // 64, kk // 64
    return wp.view(nrt, 2, kbn // 2, 6208).permute(2, 0, 1, 3).contiguous().view(-1)


def _p6t_launch(ext, u, x, out):
    return ext.p6tx_launch(0, u["wp"].data_ptr(), u["rsl"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                           torch.cuda.current_stream(x.device).cuda_stream, u["b4"], u["wdec_bits"])


def _p6t_route(state):
    """P64's live pooler:128 launch dict (after P64's own pack / self-check and the Q9 guard), or None."""
    st = state.get('p64') if isinstance(state, dict) else None
    pl = st.get('plan') if isinstance(st, dict) else None
    if not isinstance(pl, dict) or not isinstance(pl.get('routes'), dict):
        return None, None
    u = pl['routes'].get(_P6T_KEY)
    if u is None or int(u.get('id', -1)) != 0 or int(u.get('n', 0)) != 4096 or int(u.get('k', 0)) != 8192:
        return None, None
    return pl, u


def _p6t_check(pl, u, w, ext, um):
    """Bitwise equality with the production p64x launch (which passed P64's FP64 / one-hot self-check and the Q9 guard)
    on random rows, outlier rows, one-hot power-of-two rows on escaped and random columns, and x = 0."""
    dev = w.device
    n, k = w.shape
    g = torch.Generator(device=dev)
    g.manual_seed(6464 + 1)
    u16 = w.view(torch.int16).to(torch.int32) & 0xFFFF
    e7 = (u16 >> 8) & 0x7F
    b = int(u["b4"]) & 0xFF
    esc_cols = ((e7 < b) | (e7 > b + 7)).any(dim=0).nonzero().flatten()
    del u16, e7
    xs = [torch.randn((128, k), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    xo = torch.randn((128, k), device=dev, generator=g)
    xo[:, torch.randperm(k, device=dev, generator=g)[:64]] *= 64.0
    xs.append(xo.to(torch.bfloat16))
    cols_all = torch.cat([esc_cols, torch.randperm(k, device=dev, generator=g)[:128]])
    for c0 in range(0, min(int(cols_all.numel()), 512), 128):
        cols = cols_all[c0:c0 + 128]
        nr = int(cols.numel())
        oh = torch.zeros((128, k), dtype=torch.bfloat16, device=dev)
        p = torch.randint(-3, 4, (nr,), device=dev, generator=g).double()
        oh[torch.arange(nr, device=dev), cols] = (2.0 ** p).to(torch.bfloat16)
        xs.append(oh)
    xs.append(torch.zeros((128, k), dtype=torch.bfloat16, device=dev))
    for x in xs:
        a = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        c = torch.full((128, n), float('nan'), dtype=torch.bfloat16, device=dev)
        if _p64_launch(pl['ext'], u, x, a) != 0 or _p6t_launch(ext, um, x, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if not (torch.equal(a.view(torch.int16), c.view(torch.int16)) and bool(torch.isfinite(c.float()).all())):
            return False
    return True


def prepare(weights):
    t0 = _p6t_time.perf_counter()
    var = str(_P6T_VAR)
    box, th = {}, None
    try:
        if var not in ('', 'N') and torch.cuda.get_device_capability() == (9, 0):
            src = _p6t_source(var)
            if src is None:
                raise RuntimeError(f'variant {var!r}: anchor not found')
            th = _p6t_threading.Thread(target=_p6t_bg, args=(box, src), name='p6t_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[p6t] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _p6t_parent_prepare(weights)
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _P6T_BUILD_BUDGET_S - (_p6t_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            pl, u = _p6t_route(state)
            w = weights.get(_P6T_KEY[0])
            if pl is not None and w is not None and tuple(w.shape) == (4096, 8192) and w.dtype == torch.bfloat16:
                wpw = _p6t_wperm(u['wp']) if _p6t_is_w(var) else None
                um = dict(u) if wpw is None else dict(u, wp=wpw)
                if _p6t_check(pl, u, w.contiguous(), box['ext'], um):
                    plan = {'ext': box['ext'], 'var': var, 'wpw': wpw}
                else:
                    print(f"[p6t] variant {var} not bitwise equal to the production p64x route -> parent", file=sys.stderr)
        except Exception as e:
            print(f"[p6t] off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _P6T_VERBOSE:
        print(f"[p6t] var {var}: {'ON' if plan else 'off'} ({_p6t_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['p6t'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('p6t') if isinstance(state, dict) else None
    pt = st.get('plan') if isinstance(st, dict) else None
    if pt is not None and x.dim() == 2 and (cfg["layer"], x.shape[0]) == _P6T_KEY:
        _, u = _p6t_route(state)
        if (u is not None and cfg["n"] == u["n"] and x.shape[1] == u["k"] and x.dtype == torch.bfloat16 and x.is_cuda
                and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == u["wp"].device):
            if pt.get('wpw') is not None:
                u = dict(u, wp=pt['wpw'])
            _k_ctx_bind(x)
            out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
            if _p6t_launch(pt['ext'], u, x, out) == 0:
                return out
    return _p6t_parent_kernel(data, state)

import hashlib as _spw_hashlib
import re as _spw_re
import threading as _spw_threading
import time as _spw_time
import types as _spw_types

_SPW_VAR = 'yun2x2+olwsn4k64q8'
_SPW_BUILD_BUDGET_S = 250.0
_SPW_VERBOSE = False
_SPW_KEYS = {'yu': ('unpooler', 128), 'ol': ('o', 128), 'rl': ('o', 256)}
_SPW_YFLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_SPW_OFLAGS = ['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_SPW_YCPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\n"
             "int spwyu_launch(int, int64_t, int64_t, int64_t, int64_t, int, int64_t, int64_t, int64_t);\n")
_spw_parent_prepare = prepare
_spw_parent_kernel = kernel_fn


def _spw_parse(var):
    """'yun4+olwsn4+rln2q4' -> {kind: dict(w, s, n, k, q)} or None (bad token / duplicate kind)."""
    out = {}
    for tok in [t for t in str(var).split('+') if t]:
        m = _spw_re.fullmatch(r'(yu|ol|rl)(w?)(s?)n(\d+)(?:k(\d+))?(?:q(\d+))?(?:x(\d+))?([fi]?)', tok)
        if m is None or m.group(1) in out:
            return None
        kind = m.group(1)
        d = dict(w=bool(m.group(2)), s=bool(m.group(3)), n=int(m.group(4)),
                 k=int(m.group(5)) if m.group(5) else None, q=int(m.group(6)) if m.group(6) else None,
                 x=int(m.group(7)) if m.group(7) else 1, f=m.group(8) or '')
        if not 1 <= d['n'] <= 16:
            return None
        if kind == 'yu' and (d['w'] or d['s'] or d['k'] or d['q'] or d['x'] not in (1, 2, 4)
                             or (d['f'] == 'i' and d['x'] != d['n'])):
            return None
        if kind in ('ol', 'rl') and (d['x'] not in (1, 2, 4) or d['f']):
            return None
        out[kind] = d
    return out


_SPW_Y_RENAMES = (('bgoyu_kernel', 'spwyu_kernel', 3), ('bgoyu_launch_t', 'spwyu_launch_t', 2),
                  ('int bgoyu_launch(', 'int spwyu_launch(', 1))


_SPW_Y_X0 = '      yu_tma(sbase + YU_WSL, &mapX, fullb, kb0 * 64, 0, px0);\n'
_SPW_Y_X1 = '        yu_tma(sbase + s * YU_STB + YU_WSL, &mapX, fb, kb * 64, 0, px);\n'
_SPW_Y_BOX = '  uint32_t box[2] = {64, 128}, es[2] = {1, 1};\n'


def _spw_yu_source(n, nx=1, order=''):
    """BIGO's SMWCUK yu source with each stage's 12352 B window-order W block fetched as n bulk copies and its 16 KB x tile
    as nx TMA boxes of 128 / nx tokens; order '' = W pieces then x, 'f' = x first, 'i' = W_j, x_j interleaved (n == nx).
    Same destination bytes, same mbarrier and tx count as the parent."""
    try:
        if str(_BGO_VAR) != 'SMWCUK':
            return None
        t = _bgo_raw('SMWCUK')
    except Exception:
        return None
    if t is None:
        return None
    for a, b, c in _SPW_Y_RENAMES:
        if t.count(a) != c:
            return None
        t = t.replace(a, b)
    for a in (_BGO_W_S0N + _SPW_Y_X0, _BGO_W_PN + _SPW_Y_X1, _SPW_Y_BOX):
        if t.count(a) != 1:
            return None
    if n < 1 or nx not in (1, 2, 4) or (order == 'i' and n != nx):
        return None
    pp = (12352 // n) & ~15
    sizes = [pp] * (n - 1) + [12352 - (n - 1) * pp]
    if min(sizes) < 16 or any(s % 16 for s in sizes):
        return None

    def stage(ind, dst, wsrc, xdst, kbx, bar, pw, px):
        w = [f'{ind}yu_bulk({dst} + {j * pp}u, {wsrc} + {j * pp}, {sizes[j]}u, {bar}, {pw});   // SPLW W {j}/{n}\n'
             for j in range(n)]
        if nx == 1:
            x = [f'{ind}yu_tma({xdst}, &mapX, {bar}, {kbx}, 0, {px});\n']
        else:
            x = [f'{ind}yu_tma({xdst} + {r * (16384 // nx)}u, &mapX, {bar}, {kbx}, {r * (128 // nx)}, {px});   // SPLW x {r}/{nx}\n'
                 for r in range(nx)]
        if order == 'f':
            return ''.join(x + w)
        if order == 'i':
            return ''.join(a + b for a, b in zip(w, x))
        return ''.join(w + x)
    s0 = (f'      static_assert(YU_CB == 12352 && YU_XBY == 16384, "spw geometry");\n'
          + stage('      ', 'sbase', 'wp + (size_t)blockIdx.x * (size_t)YU_CB', 'sbase + YU_WSL', 'kb0 * 64', 'fullb', 'pw0', 'px0'))
    s1 = stage('        ', 'sbase + s * YU_STB', 'wp + ((size_t)i * ((YU_NN / 128) * 2) + blockIdx.x) * (size_t)YU_CB',
               'sbase + s * YU_STB + YU_WSL', 'kb * 64', 'fb', 'pw', 'px')
    t = t.replace(_BGO_W_S0N + _SPW_Y_X0, s0).replace(_BGO_W_PN + _SPW_Y_X1, s1)
    if nx > 1:
        t = t.replace(_SPW_Y_BOX, f'  uint32_t box[2] = {{64, {128 // nx}}}, es[2] = {{1, 1}};   // SPLW x\n')
    return _y2_source(t)


def _spw_oc_cfg(kind, d):
    base = tuple(_OC_OL_CONFIG) if kind == 'ol' else tuple(_OC_RL_CONFIG)
    if kind == 'ol' and base != (128, 128, 4, 3, 1, 1):
        return None
    if kind == 'rl' and base != (256, 64, 5, 3, 1, 1, 1):
        return None
    c = list(base)
    if d['k']:
        c[1] = d['k']
    if d['q']:
        c[2] = d['q']
    bn, bk, st = c[0], c[1], c[2]
    if bk not in (64, 128) or st < 2 or st * ((64 + bn) * bk * 2 + 16) > 227000:
        return None
    return tuple(c)


def _spw_oc_source(kind, d):
    cfg = _spw_oc_cfg(kind, d)
    if cfg is None:
        return None
    try:
        src = _oc_olayer_source([cfg]) if kind == 'ol' else _oc_rl_source([cfg])
    except Exception:
        return None
    p = kind + '_'
    bulk = ('      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" '
            ':: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n')
    src0 = '      const uint8_t* src=w+((long)nt*IT+i)*AB;\n'
    l0 = '    #pragma unroll 1\n    for(int i=0;i<IT;i++) {\n      int s=i%ST;\n'
    a0 = f'        uint64_t aw={p}desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n'
    x0 = f'        uint64_t ax={p}desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n'
    for a in (bulk, src0, l0, a0, x0):
        if src.count(a) != 1:
            return None
    if d['w']:
        src = src.replace(src0, '      const uint8_t* src=w+((long)i*gridDim.x+nt)*AB;   /* window order */\n')
    if d['s']:
        src = src.replace(l0, (f'    const uint64_t spw_d0={p}desc(base);   /* static slots: descriptor of base + constant */\n'
                               '    #pragma unroll\n    for(int i=0;i<IT;i++) {\n      const int s=i%ST;\n'))
        src = src.replace(a0, '        uint64_t aw=spw_d0+(uint64_t)((s*SB+(kk/4)*8192+(kk%4)*32)>>4);\n')
        src = src.replace(x0, '        uint64_t ax=spw_d0+(uint64_t)((s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32)>>4);\n')
    nx = d['x']
    if nx > 1:
        xt = f'    {p}tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);\n'
        xm = f'  rc={p}map(&tx,(void*)x,m,T,BK);if(rc)return rc;\n'
        if cfg[1] != 64 or src.count(xt) != 1 or src.count(xm) != 1:
            return None
        src = src.replace(xt, (f'    static_assert(BK == 64 && T % ({nx} * 8) == 0, "spw x split");\n    #pragma unroll\n'
                               f'    for (int spw_r = 0; spw_r < {nx}; ++spw_r) '
                               f'{p}tma(base+s*SB+AB+spw_r*(T/{nx})*128,&tx,mt*T+spw_r*(T/{nx}),i*(BK/64),full+s*8,px);\n'))
        src = src.replace(xm, f'  rc={p}map(&tx,(void*)x,m,T/{nx},BK);if(rc)return rc;\n')
    n = d['n']
    if n > 1:
        src = src.replace(bulk, (f'      static_assert(AB % (16 * {n}) == 0, "spw split");\n      #pragma unroll\n'
                                 f'      for (int spw_q = 0; spw_q < {n}; ++spw_q) '
                                 'asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" '
                                 f':: "r"(base+s*SB+spw_q*(AB/{n})),"l"(src+spw_q*(AB/{n})),"r"(AB/{n}),"r"(full+s*8),"l"(pw) : "memory");\n'))
    src = _spw_re.sub(r'\b' + p, 'spw' + p, src)
    lt = f'template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>\nint spw{p}launch_t('
    if src.count(lt) != 1 or src.count(f'int spw{p}launch(int id,') != 1 or src.count(f'int spw{p}map(') != 1:
        return None
    src = src.replace(lt, lt.replace('\nint ', '\nstatic int ')).replace(f'int spw{p}map(', f'static int spw{p}map(')
    return src


def _spw_source(kind, d):
    return _spw_yu_source(d['n'], d['x'], d['f']) if kind == 'yu' else _spw_oc_source(kind, d)


def _spw_name(kind, src):
    fl = _SPW_YFLAGS if kind == 'yu' else _SPW_OFLAGS
    return f'spw{kind}_' + _spw_hashlib.sha256((src + ' '.join(fl)).encode()).hexdigest()[:16]


def _spw_build(kind, src):
    if kind == 'yu':
        return load_inline(_spw_name(kind, src), _SPW_YCPP, cuda_sources=src, functions=['spwyu_launch'],
                           no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
                           extra_cuda_cflags=_SPW_YFLAGS)
    cpp = f'#include <pybind11/pybind11.h>\n#include <stdint.h>\nint spw{kind}_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
    return load_inline(_spw_name(kind, src), cpp, cuda_sources=src, functions=[f'spw{kind}_launch'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
                       extra_cuda_cflags=_SPW_OFLAGS)


def _spw_bg(box, kind, src):
    try:
        box['ext'] = _spw_build(kind, src)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def _spw_owin(wt, it):
    """oc pack ([128 n tiles][16 k64][64][64] BF16) -> window order [it stages][128 n tiles][stage block]."""
    return wt.contiguous().view(128, it, -1).permute(1, 0, 2).contiguous()


def _spw_bgo_plan(state):
    st = state.get('bgo') if isinstance(state, dict) else None
    return st.get('plan') if st else None


def _spw_bgo_oplan(state):
    st = state.get('bgo') if isinstance(state, dict) else None
    return st.get('oplan') if st else None


def _spw_olaunch(kind, ext, x, w, out):
    return getattr(ext, f'spw{kind}_launch')(0, x.data_ptr(), w.data_ptr(), out.data_ptr(), x.shape[0],
                                             torch.cuda.current_stream(x.device).cuda_stream, 0)


def _spw_ocheck(state, kind, ext, wt, w):
    """Bitwise equality with the production oc launch (random rows, one-hot power-of-two rows, x = 0), then FP64."""
    m = 128 if kind == 'ol' else 256
    p = state['oc_' + kind]
    dev = wt.device
    g = torch.Generator(device=dev)
    g.manual_seed(7311 + m)
    xs = [torch.randn((m, 1024), device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    oh = torch.zeros((m, 1024), dtype=torch.bfloat16, device=dev)
    cols = torch.randint(0, 1024, (m,), device=dev, generator=g)
    pw = torch.randint(-3, 4, (m,), device=dev, generator=g).double()
    oh[torch.arange(m, device=dev), cols] = (2.0 ** pw).to(torch.bfloat16)
    xs += [oh, torch.zeros((m, 1024), dtype=torch.bfloat16, device=dev)]
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = p['ext'].ol_launch if kind == 'ol' else p['ext'].rl_launch
    for x in xs:
        a = torch.full((m, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        c = torch.full((m, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        if fn(0, x.data_ptr(), p['weight'].data_ptr(), a.data_ptr(), m, stream, 0) != 0 or _spw_olaunch(kind, ext, x, wt, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if not (torch.equal(a.view(torch.int16), c.view(torch.int16)) and bool(torch.isfinite(c.float()).all())):
            return False
    ref = xs[0].double() @ w.double().t()
    got = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev)
    if _spw_olaunch(kind, ext, xs[0], wt, got) != 0:
        return False
    torch.cuda.synchronize(dev)
    return float((got.double() - ref).norm() / ref.norm().clamp(min=1e-300)) <= 4e-3


def _spw_plan_yu(state, weights, ext, d):
    bp = _spw_bgo_plan(state)
    u = _f5y_route(state)
    w = weights.get('unpooler')
    if bp is None or bp.get('wpw') is None or str(bp.get('var')) != 'SMWCUK' or u is None or w is None:
        raise RuntimeError('no BIGO SMWCUK window-order route for unpooler:128')
    shim = _spw_types.SimpleNamespace(bgoyu_launch=ext.spwyu_launch)
    if not _bgo_check(u, w.contiguous(), shim, dict(u, wp=bp['wpw'])):
        raise RuntimeError('not bitwise equal to the production yu route')
    return {'kind': 'yu', 'ext': ext}


def _spw_plan_oc(state, weights, kind, ext, d):
    w = weights.get('o')
    p = state.get('oc_' + kind) if isinstance(state, dict) else None
    if p is None or w is None or tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda:
        raise RuntimeError('no production oc route / unsupported weights')
    cfg = _spw_oc_cfg(kind, d)
    it = 1024 // cfg[1]
    plan = {'kind': kind, 'ext': ext, 'wsrc': 'own'}
    if not d['w']:
        wt = p['weight']
        plan['wsrc'] = 'oc'
    else:
        op = _spw_bgo_oplan(state) if kind == 'ol' else None
        if (op is not None and cfg[1] == 128 and op.get('w') is not None and op['w'].dim() == 3
                and tuple(op['w'].shape) == (it, 128, 8192 * 1024 // (it * 128))):
            wt = op['w']
            plan['wsrc'] = 'bgo'
        else:
            wt = _spw_owin(p['weight'], it)
            plan['w'] = wt
    if not _spw_ocheck(state, kind, ext, wt, w.contiguous()):
        raise RuntimeError('not bitwise equal to the production oc route')
    return plan


def _spw_oc_weight(state, plan):
    if plan['wsrc'] == 'own':
        return plan['w']
    if plan['wsrc'] == 'bgo':
        op = _spw_bgo_oplan(state)
        return None if op is None else op.get('w')
    p = state.get('oc_' + plan['kind'])
    return None if p is None else p.get('weight')


def prepare(weights):
    t0 = _spw_time.perf_counter()
    spec = _spw_parse(_SPW_VAR)
    jobs = {}
    try:
        if spec and torch.cuda.get_device_capability() == (9, 0):
            for kind, d in spec.items():
                src = _spw_source(kind, d)
                if src is None:
                    print(f"[spw] {kind}: anchor / config not supported, off", file=sys.stderr)
                    continue
                box = {}
                th = _spw_threading.Thread(target=_spw_bg, args=(box, kind, src), name=f'spw_{kind}', daemon=True)
                th.start()
                jobs[kind] = (th, box, d)
    except Exception as e:
        print(f"[spw] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
    state = _spw_parent_prepare(weights)
    plans = {}
    for kind, (th, box, d) in jobs.items():
        th.join(timeout=max(1.0, _SPW_BUILD_BUDGET_S - (_spw_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            if kind == 'yu':
                plans[_SPW_KEYS[kind]] = _spw_plan_yu(state, weights, box['ext'], d)
            else:
                plans[_SPW_KEYS[kind]] = _spw_plan_oc(state, weights, kind, box['ext'], d)
        except Exception as e:
            print(f"[spw] {kind} route off: {str(e)[:200]}", file=sys.stderr)
    if _SPW_VERBOSE:
        print(f"[spw] var {_SPW_VAR!r}: routes {sorted(plans)} ({_spw_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    if isinstance(state, dict):
        state['spw'] = _kshare_modules({'plans': plans})
    return state


def _spw_run(pl, x, cfg, state):
    kind = pl['kind']
    if kind == 'yu':
        bp = _spw_bgo_plan(state)
        u = _f5y_route(state)
        if (bp is None or bp.get('wpw') is None or u is None or cfg["n"] != u["n"] or x.shape[1] != u["k"]
                or x.device != u["wp"].device):
            return None
        _k_ctx_bind(x)
        out = torch.empty((x.shape[0], u["n"]), dtype=torch.bfloat16, device=x.device)
        if _bgo_launch(_spw_types.SimpleNamespace(bgoyu_launch=pl['ext'].spwyu_launch), dict(u, wp=bp['wpw']), x, out) == 0:
            return out
        return None
    wt = _spw_oc_weight(state, pl)
    m = x.shape[0]
    if wt is None or cfg["n"] != 8192 or x.shape[1] != 1024 or x.device != wt.device:
        return None
    _k_ctx_bind(x)
    out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
    if _spw_olaunch(kind, pl['ext'], x, wt, out) == 0:
        return out
    return None


def kernel_fn(data, state):
    st = state.get('spw') if isinstance(state, dict) else None
    plans = st.get('plans') if st else None
    if plans:
        x = data["x"]
        cfg = data["config"]
        if (x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0):
            pl = plans.get((cfg["layer"], x.shape[0]))
            if pl is not None:
                out = _spw_run(pl, x, cfg, state)
                if out is not None:
                    return out
    return _spw_parent_kernel(data, state)

import hashlib as _o2x_hashlib
import threading as _o2x_threading
import time as _o2x_time

_O2X_VAR = 'NH4'
_O2X_VARS = {'NH4': {'O2X_EPI': 1, 'O2X_N128': 1, 'O2X_L': 4}}
_O2X_KEY = ('o', 256)
_O2X_BUILD_BUDGET_S = 245.0
_O2X_VERBOSE = False
_O2X_FLAGS = ['-O3', '-std=c++17', '-gencode=arch=compute_90a,code=sm_90a', '-Xcompiler=-fno-gnu-unique']
_O2X_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint o2x_launch(int64_t,int64_t,int64_t,int,int64_t,int);\n'
_O2X_CUDA = r'''// O256 track: o:256 (m = 256, N = 8192, K = 1024) on the production rl_early_projection<256,64,5,3,1,1,1> structure
// (1 producer warpgroup + 1 consumer warpgroup, m64n256k16 wgmma, W = 64 rows per CTA from a pre-swizzled bulk pack,
// x = all 256 tokens through a 3D TMA map, 128 CTAs), specialised and with these compile-time options:
//   O2X_EPI 0: production epilogue (stmatrix into a 72-pitch staging tile, __syncthreads, 256-thread uint4 stores)
//           1: TMA tensor store of two 128-token half tiles from a 128B-swizzled staging tile (producer exits early)
//   O2X_L   0: every stage m64n256;  L in 1..4: the last L stages are issued as all token-0..127 halves (m64n128) first,
//           then all token-128..255 halves, so the first half's epilogue + store overlaps the second half's MMAs
//           (same per-output summation order over k as production: k blocks in order, k16 steps in order).
//   O2X_PROBE 1: timing probe only (wrong output): no epilogue at all.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
#ifndef O2X_EPI
#define O2X_EPI 1
#endif
#ifndef O2X_L
#define O2X_L 0
#endif
#ifndef O2X_PROBE
#define O2X_PROBE 0
#endif
#ifndef O2X_ST
#define O2X_ST 5
#endif
#ifndef O2X_N128
#define O2X_N128 0
#endif
#if O2X_N128 && !defined(O2X_NA)
#define O2X_NA 128
#define O2X_NB 128
#endif
#ifndef O2X_NA
#define O2X_NA 128
#define O2X_NB 128
#endif
#ifndef O2X_NC
#define O2X_NC 0
#endif
#ifndef O2X_Q
#define O2X_Q 0
#endif
#ifndef O2X_BST
#define O2X_BST 0
#endif
#if O2X_Q
static_assert(O2X_N128 && O2X_NA==128 && O2X_NB==128 && O2X_NC==0, "Q: two 128-token x halves");
#endif
#define O2X_TWOMAP (O2X_NA!=O2X_NB)
#define O2X_CAT_(a,b) a##b
#define O2X_CAT(a,b) O2X_CAT_(a,b)
#define O2X_MMAA O2X_CAT(o2x_mma,O2X_NA)
#define O2X_MMAB O2X_CAT(o2x_mma,O2X_NB)
static_assert(O2X_NA+O2X_NB+O2X_NC==256 && O2X_NA%32==0 && O2X_NB%32==0 && (O2X_NC==0 || O2X_NC==O2X_NB), "token split");
#ifndef O2X_NOOV
#define O2X_NOOV 0
#endif
OD uint32_t o2x_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void o2x_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void o2x_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t o2x_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void o2x_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
@@MMA@@

template<int J0,int J1> OD void o2x_stpart(const float* a,uint32_t stg,int lane,uint32_t chunk) {
  #pragma unroll
  for(int jj=J0;jj<J1;jj++) {
    __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*jj],a[4*jj+1]);
    __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*jj+2],a[4*jj+3]);
    const uint32_t t=(uint32_t)(8*jj+(lane&7));
    const uint32_t d=stg+t*128u+((chunk^(uint32_t)(lane&7))<<4);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
  }
}
// all 128 consumer threads: make the staged part visible to the async proxy, then thread 0 stores it (32 x J0 = token)
OD void o2x_store(int tid,const CUtensorMap* mp,int nt,int j0,uint32_t stg,bool doit) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 1,128;" ::: "memory");
  if(tid==0 && doit) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];"
                 :: "l"(mp),"r"(nt*64),"r"(j0*8),"r"(stg+(uint32_t)j0*1024u) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  }
}

#define O2X_BN 256
#define O2X_BK 64
template<int ST>
__global__ __launch_bounds__(256) void o2x_rl_kernel(
    const __grid_constant__ CUtensorMap tx,const __grid_constant__ CUtensorMap to,
#if O2X_TWOMAP
    const __grid_constant__ CUtensorMap tob,
#endif

    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int BN=O2X_BN,BK=O2X_BK,T=BN,CT=128;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK;
  constexpr int L=O2X_L;
  static_assert(L>=0 && L<=4 && IT-L-1>=IT-ST-1, "split depth");
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=o2x_addr(sm),full=base+ST*SB,empty=full+ST*8,fullb=empty+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i) {
    int s=i%ST;
#if O2X_Q
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(AB+128*BK*2) : "memory");
#else
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
#endif
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    o2x_tma(base+s*SB+AB,&tx,0,i*(BK/64),full+s*8,px);
#if O2X_Q
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(fullb+s*8),"r"(128*BK*2) : "memory");
    o2x_tma(base+s*SB+AB+128*128,&tx,128,i*(BK/64),fullb+s*8,px);
#endif
  };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(empty+s*8) : "memory");
#if O2X_Q
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(fullb+s*8) : "memory");
#endif
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {o2x_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
#if O2X_EPI==0
  } else {
#else
    return;
  }
  {
#endif
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT-L;i++) {
      int s=i%ST;
      o2x_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
#if O2X_Q
        O2X_MMAA(a,aw,ax);
      }
      o2x_wait(fullb+s*8,(i/ST)&1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
        O2X_MMAB(a+O2X_NA/2,aw,ax+((O2X_NA*128)>>4));
#elif O2X_N128
        O2X_MMAA(a,aw,ax);
        O2X_MMAB(a+O2X_NA/2,aw,ax+((O2X_NA*128)>>4));
#if O2X_NC
        O2X_MMAB(a+(O2X_NA+O2X_NB)/2,aw,ax+(((O2X_NA+O2X_NB)*128)>>4));
#endif
#else
        o2x_mma256(a,aw,ax);
#endif
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-1;
      if(done>=0 && done+ST<IT && tid%128==0) o2x_arrive(empty+(done%ST)*8);
    }
#if O2X_L>0
    // last L stages: token half 0 (a[0..63], x rows 0..127) for every remaining stage, then token half 1
    #pragma unroll
    for(int i=IT-L;i<IT;i++) {
      const int s=i%ST;
      o2x_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(kk%4)*32);
        O2X_MMAA(a,aw,ax);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int i=IT-L;i<IT;i++) {
      const int s=i%ST;
#if O2X_Q
      o2x_wait(fullb+s*8,(i/ST)&1);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+O2X_NA*128+(kk%4)*32);
        O2X_MMAB(a+O2X_NA/2,aw,ax);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#if O2X_NC
    #pragma unroll
    for(int i=IT-L;i<IT;i++) {
      const int s=i%ST;
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=o2x_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=o2x_desc(base+s*SB+AB+(kk/4)*T*128+(O2X_NA+O2X_NB)*128+(kk%4)*32);
        O2X_MMAB(a+(O2X_NA+O2X_NB)/2,aw,ax);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
#elif O2X_NOOV
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#else
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
    #pragma unroll
    for(int j=0;j<O2X_NA/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
#else
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
#endif
#if O2X_PROBE==1
    if(a[0]==1234.5f && a[127]==-1.f) out[tid]=__float2bfloat16_rn(a[5]);
    return;
#endif
#if O2X_EPI==0
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  constexpr int R=64;
  for(int q=tid;q<T*(R/8);q+=256) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(token<m) *(uint4*)(out+(long)token*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
#else
    // staging: part h (tokens [0,NA) / [NA,256)) at the ring slot of stage IT-L-1 (consumed, waited, never refilled),
    // 128B-swizzled [token][64 rows]; stored as 32-token TMA boxes.
    const int lane=tid%32,wp=tid/32;
    const uint32_t chunk=(uint32_t)(wp*2+((lane>>3)&1));
    const uint32_t stg=base+(uint32_t)(((IT-L-1)%ST)*SB);
#if O2X_TWOMAP
    const CUtensorMap* mpb=&tob;
#else
    const CUtensorMap* mpb=&to;
#endif
    constexpr int JA=O2X_NA/8,JB=(O2X_NA+O2X_NB)/8;
    // part A: tokens [0, NA)
    o2x_stpart<0,JA>(a,stg,lane,chunk);
    o2x_store(tid,&to,nt,0,stg,O2X_PROBE!=3);
    // part B: tokens [NA, NA+NB)
#if O2X_L>0
#if O2X_NC
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#else
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
    #pragma unroll
    for(int j=4*JA;j<4*JB;j++) asm volatile("" : "+f"(a[j]) :: "memory");
#endif
    o2x_stpart<JA,JB>(a,stg,lane,chunk);
#if O2X_BST
    // part B by the 128 consumer threads: swizzled staging -> uint4 global stores
    asm volatile("bar.sync 1,128;" ::: "memory");
    #pragma unroll
    for(int q=tid;q<(JB-JA)*64;q+=128) {
      const int tk=q>>3,c=q&7;
      const uint4 v=*(const uint4*)(sm+((((IT-L-1)%ST)*SB)+JA*1024+tk*128+((c^(tk&7))<<4)));
      *(uint4*)(out+(long)(JA*8+tk)*8192+nt*64+c*8)=v;
    }
#else
    o2x_store(tid,mpb,nt,JA,stg,O2X_PROBE==0);
#endif
#if O2X_NC
#if O2X_L>0
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=4*JB;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
#endif
    o2x_stpart<JB,BN/8>(a,stg,lane,chunk);
    o2x_store(tid,mpb,nt,JB,stg,O2X_PROBE==0);
#endif
    if(tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
#endif
}

using O2XEncode=decltype(&cuTensorMapEncodeTiled);
static O2XEncode o2x_encoder() {
  static O2XEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess) encode=nullptr;
  }
  return encode;
}
static int o2x_xmap(CUtensorMap* tm,const void* ptr,int rows) {
  O2XEncode encode=o2x_encoder(); if(!encode) return -100;
  uint64_t dims[]={64,uint64_t(rows),16},stride[]={2048,128};
  uint32_t b[]={64,O2X_Q?128u:256u,1},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
static int o2x_omap(CUtensorMap* tm,const void* ptr,int rows,int box) {
  O2XEncode encode=o2x_encoder(); if(!encode) return -100;
  uint64_t dims[]={8192,uint64_t(rows)},stride[]={8192*2};
  uint32_t b[]={64,uint32_t(box)},es[]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
int o2x_launch(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int ST=O2X_ST,T=256;
  constexpr int MAIN=ST*((64+T)*64*2+32),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=o2x_rl_kernel<ST>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  if(m!=256) return -98;
  CUtensorMap tx,to;
  int rc=o2x_xmap(&tx,(void*)x,m);if(rc)return rc;
  rc=o2x_omap(&to,(void*)out,m,O2X_NA);if(rc)return rc;
#if O2X_TWOMAP
  CUtensorMap tob;
  rc=o2x_omap(&tob,(void*)out,m,O2X_NB);if(rc)return rc;
  fn<<<dim3(128,1),256,SMEM,(cudaStream_t)stream>>>(tx,to,tob,(const uint8_t*)w,(__nv_bfloat16*)out,m);
#else
  fn<<<dim3(128,1),256,SMEM,(cudaStream_t)stream>>>(tx,to,(const uint8_t*)w,(__nv_bfloat16*)out,m);
#endif
  return int(cudaGetLastError());
}
'''
_o2x_parent_prepare = prepare
_o2x_parent_kernel = kernel_fn


def _o2x_source(var):
    defs = _O2X_VARS.get(var)
    if defs is None:
        return None
    fns = []
    for n in (32, 64, 96, 128, 160, 192, 224, 256):
        regs = ','.join(f'%{i}' for i in range(n // 2))
        outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
        fns.append(f'OD void o2x_mma{n}(float* a,uint64_t w,uint64_t x) {{\n  asm volatile("wgmma.mma_async.sync.aligned.'
                   f'm64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));\n}}')
    head = ''.join(f'#define {k} {v}\n' for k, v in sorted(defs.items()))
    return head + _O2X_CUDA.replace('@@MMA@@', '\n'.join(fns))


def _o2x_bg(box, src):
    try:
        name = 'o2x_' + _o2x_hashlib.sha256((src + ' '.join(_O2X_FLAGS)).encode()).hexdigest()[:16]
        box['ext'] = load_inline(name, _O2X_CPP, cuda_sources=src, functions=['o2x_launch'], extra_cuda_cflags=_O2X_FLAGS,
                                 no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[-300:]}"


def _o2x_launch(ext, x, wp, out):
    return ext.o2x_launch(x.data_ptr(), wp.data_ptr(), out.data_ptr(), 256, torch.cuda.current_stream(x.device).cuda_stream, 0)


def _o2x_check(state, ext, wp, w):
    """Bitwise equality with the parent's o:256 route on random / outlier / probe / one-hot / zero / large inputs, plus
    an FP64 sanity bound."""
    dev = wp.device
    g = torch.Generator(device=dev)
    g.manual_seed(25600)
    xs = [torch.randn((256, 1024), device=dev, generator=g).to(torch.bfloat16)]
    xo = torch.randn((256, 1024), device=dev, generator=g)
    xo[:, torch.randperm(1024, device=dev, generator=g)[:10]] *= 30
    xs.append(xo.to(torch.bfloat16))
    oh = torch.zeros((256, 1024), dtype=torch.bfloat16, device=dev)
    oh[torch.arange(256, device=dev), torch.randint(0, 1024, (256,), device=dev, generator=g)] = \
        (2.0 ** torch.randint(-3, 8, (256,), device=dev, generator=g).double()).to(torch.bfloat16)
    xs += [oh, torch.zeros((256, 1024), dtype=torch.bfloat16, device=dev),
           (torch.randn((256, 1024), device=dev, generator=g) * 300).to(torch.bfloat16)]
    for x in xs:
        a = _o2x_parent_kernel({"x": x, "config": {"m": 256, "n": 8192, "k": 1024, "layer": "o"}}, state)
        c = torch.full((256, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        if _o2x_launch(ext, x, wp, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if a.shape != c.shape or a.dtype != c.dtype or not torch.equal(a.view(torch.int16), c.view(torch.int16)):
            return False
    ref = xs[0].double() @ w.double().t()
    got = torch.empty((256, 8192), dtype=torch.bfloat16, device=dev)
    if _o2x_launch(ext, xs[0], wp, got) != 0:
        return False
    torch.cuda.synchronize(dev)
    err = float((got.double() - ref).norm() / ref.norm().clamp(min=1e-300))
    return err <= 4e-3


def prepare(weights):
    t0 = _o2x_time.perf_counter()
    var = str(_O2X_VAR)
    box, th = {}, None
    try:
        if var and torch.cuda.get_device_capability() == (9, 0):
            src = _o2x_source(var)
            if src is None:
                raise RuntimeError(f'unknown variant {var!r}')
            th = _o2x_threading.Thread(target=_o2x_bg, args=(box, src), name='o2x_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[o2x] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _o2x_parent_prepare(weights)
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _O2X_BUILD_BUDGET_S - (_o2x_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            p = state.get("oc_rl") if isinstance(state, dict) else None
            w = weights.get("o")
            wp = p.get("weight") if isinstance(p, dict) else None
            if (wp is None or w is None or tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16
                    or not isinstance(wp, torch.Tensor) or tuple(wp.shape) != (8192, 1024) or wp.dtype != torch.bfloat16
                    or not wp.is_cuda or not wp.is_contiguous() or wp.data_ptr() % 16 != 0):
                raise RuntimeError("no production rl pack / unsupported weights")
            if not _o2x_check(state, box['ext'], wp, w.contiguous()):
                raise RuntimeError("not bitwise equal to the parent o:256 route")
            plan = {'ext': box['ext'], 'w': wp}
        except Exception as e:
            print(f"[o2x] o:256 route off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    if _O2X_VERBOSE:
        print(f"[o2x] var {var}: {'ON' if plan else 'off'} ({_o2x_time.perf_counter() - t0:.1f} s)", file=sys.stderr)
    torch.cuda.synchronize()
    state['o2x'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    st = state.get('o2x') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if (pl is not None and cfg["layer"] == _O2X_KEY[0] and x.dim() == 2 and x.shape[0] == _O2X_KEY[1]
            and cfg["n"] == 8192 and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == pl['w'].device):
        out = torch.empty((256, 8192), dtype=torch.bfloat16, device=x.device)
        if _o2x_launch(pl['ext'], x, pl['w'], out) == 0:
            return out
    return _o2x_parent_kernel(data, state)

import hashlib as _epy_hashlib
import threading as _epy_threading
import time as _epy_time
import types as _epy_types

_EPY_VAR = 'RW'
_EPY_BUDGET_S = 250.0
_EPY_CPP = _SPW_YCPP.replace('spwyu_launch', 'epyu_launch')
_epy_parent_prepare = prepare
_epy_parent_kernel = kernel_fn
_EPY_MMA = ('XD void yu_mma64(float* d, const uint32_t (&a)[4], uint64_t b) {\n  asm volatile("wgmma.mma_async.sync.aligned.'
            'm64n64k16.f32.bf16.bf16 {' + ', '.join(f'%{i}' for i in range(32)) + '}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;"\n'
            '               : ' + ', '.join(f'"+f"(d[{i}])' for i in range(32))
            + ' : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}\n')


def _epy_loop():
    """Consumer mainloop (BIGO S: rounds of 6 static slots, stages 30 / 31 after the loop), then the drain."""
    def stage(s, ph, a, rel, cb):
        return (f'    {{\n      yu_wait(fullb + 8 * {s}, {ph});\n      {{ uint4 Q0, Q1, Q2;'
                + ''.join(f' Q{c} = *reinterpret_cast<const uint4*>(bgo_fb + {s} * YU_STB + {512 * c});' for c in range(3))
                + f' bgo_dec({a}, Q0, Q1, Q2, b4); }}\n      {{ uint64_t ds = bgo_dx + (uint64_t)(({s} * YU_STB) >> 4);'
                + (' asm volatile("" : "+l"(ds));   // no CSE with the loop\'s descriptors\n' if cb else '\n')
                + '      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n'
                + ''.join(f'      yu_mma_rs(d, {a}[{j}], ds + {2 * j});\n' for j in range(4))
                + '      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\n'
                + '      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n'
                + f'      if ({rel} && (tid & 127) == 0) yu_arrive(emptyb + 8 * {(s + 5) % 6});\n    }}\n')
    return ('    uint32_t A0[4][4], A1[4][4];\n    static_assert(nk == 32 && YU_QS == 6, "EPYU loop geometry");\n'
            '    const uint64_t bgo_dx = yu_desc(sbase + YU_WSL);\n'
            '    const unsigned char* const bgo_fb = gb + (wg * 4 + w4) * 1536 + lane * 16;\n'
            '#pragma unroll 1\n    for (int bgo_r = 0; bgo_r < 5; ++bgo_r) {\n    const uint32_t bgo_ph = (uint32_t)bgo_r & 1u;\n'
            + ''.join(stage(j, 'bgo_ph', f'A{j % 2}', f'(bgo_r | {j})', False) for j in range(6)) + '    }\n'
            + stage(0, '1u', 'A0', '1', True) + stage(1, '1u', 'A1', '1', True)
            + '    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n'
            + '#pragma unroll\n    for (int e = 0; e < 64; ++e) asm volatile("" : "+f"(d[e]) :: "memory");\n')


def _epy_cut(t, a, b):
    i = t.index(a)
    return t[i:t.index(b, i)]


def _epy_source(var):
    t = _spw_yu_source(2, 2, '') if var == 'RW' else None
    if t is None:
        return None
    reps = [('spwyu_', 'epyu_', 6), ('XD void bgo_dec(', _EPY_MMA + 'XD void bgo_dec(', 1)]
    reps += [(f'&mapX, {b}, {k} * 64, {c}, {q})', f'&mapX, {b}, {k} * 64, {e}, {q})', 1)
             for b, k, q in (('fullb', 'kb0', 'px0'), ('fb', 'kb', 'px')) for c, e in (('0', '(sp << 6)'), ('64', '(64 - (sp << 6))'))]
    reps += [('{ if (sp == 0) { YU_SEND(8) } else { YU_SEND(0) } }', '{ YU_SEND(8) }', 2),
             ('if (sp == 0) { a0 = d[4 * jl]', '{ a0 = d[4 * jl]', 1),
             ('    else { a0 = v.x + d[4 * (8 + jl)]; a1 = v.y + d[4 * (8 + jl) + 1]; a2 = v.z + d[4 * (8 + jl) + 2]; '
              'a3 = v.w + d[4 * (8 + jl) + 3]; }\n', '', 1),
             ('  unsigned char* T = gb;\n', '  unsigned char* T = gb + 1 * YU_STB;\n', 1),
             ('asm volatile("bar.sync 1, 256;" ::: "memory");', 'asm volatile("bar.sync %0, 128;" :: "r"(3 + wg) : "memory");', 1),
             ('const int idx = tid + 256 * q, tl = idx >> 4, c = idx & 15,',
              'const int idx = (tid & 127) + 128 * q, tl = idx >> 3, c = wg * 8 + (idx & 7),', 1)]
    try:
        for a, b, c in reps:
            if t.count(a) != c:
                return None
            t = t.replace(a, b)
        loop = _epy_cut(t, '    uint32_t A0[4][4], A1[4][4];\n', '    // accumulator (W row')
        xch = _epy_cut(t, '    // accumulator (W row', '    const bool f5e')
        fe = _epy_cut(t, '    const bool f5e', '    if (sl0 != 0xFFu) {')
        ca = _epy_cut(t, '    if (sl0 != 0xFFu) {', '    if (!f5e)')
        end = _epy_cut(t, '    if (!f5e)', '  if (warp >= 8)')
        e0 = '    if (!f5e) { YU_SEND(8) }\n'
        if ca.count('int c = 0; c < 8;') != 2 or not end.startswith(e0 + '#undef YU_SEND\n'):
            return None
        cr = lambda c0, c1: ca.replace('int c = 0; c < 8;', f'int c = {c0}; c < {c1};')
        t = t.replace(loop + xch + fe + ca + end, _epy_loop() + xch + fe + cr(4, 8) + e0 + cr(0, 4) + end[len(e0):], 1)
    except ValueError:
        return None
    return t if 'epyu_kernel' in t and 'spwyu' not in t and 'YU_SEND(0)' not in t else None


def _epy_name(src):
    return 'epyu_' + _epy_hashlib.sha256((src + ' '.join(_SPW_YFLAGS)).encode()).hexdigest()[:16]


def _epy_bg(box, src):
    try:
        box['ext'] = load_inline(_epy_name(src), _EPY_CPP, cuda_sources=src, functions=['epyu_launch'], no_implicit_headers=True,
                                 with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_SPW_YFLAGS)
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[:300]}"


def prepare(weights):
    t0, box, th, plan = _epy_time.perf_counter(), {}, None, None
    try:
        src = _epy_source(_EPY_VAR) if torch.cuda.get_device_capability() == (9, 0) else None
        if src is not None:
            th = _epy_threading.Thread(target=_epy_bg, args=(box, src), name='epy_yu', daemon=True)
            th.start()
    except Exception as e:
        print(f"[epy] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
    state = _epy_parent_prepare(weights)
    if th is not None:
        th.join(timeout=max(1.0, _EPY_BUDGET_S - (_epy_time.perf_counter() - t0)))
        box = {} if th.is_alive() else dict(box)
        try:
            if 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            plan = _spw_plan_yu(state, weights, _epy_types.SimpleNamespace(spwyu_launch=box['ext'].epyu_launch), None)
        except Exception as e:
            print(f"[epy] unpooler:128 route off: {str(e)[:200]}", file=sys.stderr)
    torch.cuda.synchronize()
    if isinstance(state, dict):
        state['epy'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    st = state.get('epy') if isinstance(state, dict) else None
    pl, x = (st.get('plan') if st else None), data["x"]
    if (pl is not None and data["config"]["layer"] == 'unpooler' and x.dim() == 2 and x.shape[0] == 128
            and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous() and x.data_ptr() % 16 == 0):
        out = _spw_run(pl, x, data["config"], state)
        if out is not None:
            return out
    return _epy_parent_kernel(data, state)

import hashlib as _s2w_hashlib
import threading as _s2w_threading

_S2W_ON = True
_S2W_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint s2w_launch(int64_t, int64_t, int64_t, int64_t);\n"
_s2w_parent_prepare = prepare
_s2w_parent_kernel = kernel_fn

_S2W_DEV = r'''
// 64 rows (tokens) x 64 columns (a[0..31] of an m64nN accumulator) -> one 128B-swizzled 8 KB box at sb
S2D void s2w_spart(const float* a, uint32_t sb, int t) {
  const int l = t % 32, row = 16 * (t / 32) + (l % 8) + 8 * ((l / 8) % 2);
  #pragma unroll
  for (int j = 0; j < 8; j += 2) {
    __nv_bfloat162 r0 = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]), r1 = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(a[4 * j + 4], a[4 * j + 5]), r3 = __floats2bfloat162_rn(a[4 * j + 6], a[4 * j + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(sb + row * 128 + (((j + l / 16) ^ (l % 8)) << 4)), "r"(*(uint32_t*)&r0), "r"(*(uint32_t*)&r1),
                    "r"(*(uint32_t*)&r2), "r"(*(uint32_t*)&r3) : "memory");
  }
}
'''
_S2W_COPY = r'''for (int p = 0; p < 2; p++) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     :: "r"(dst + p * 8192), "l"(src + p * 8192), "r"(8192), "r"(fb) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"
                     :: "r"(dst + XOFF + p * 8192), "l"(&tx), "r"(tt * 128 + p * 64), "r"(i), "r"(fb) : "memory");
      }'''
_S2W_EPI = r'''{
      const uint32_t sb = base + STG + g * 16384;
      s2w_spart(acc, sb, t); s2w_spart(acc + 32, sb + 8192, t);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 128;" :: "r"(2 + g) : "memory");
      if (t == 0) {
        for (int b = 0; b < 2; b++)
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0,{0,%1,%2}],[%3];"
                       :: "l"(&to), "r"(tt * 128 + g * 64), "r"(wt * 2 + b), "r"(sb + 8192 * b) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
    }'''


def _s2w_sub(t, pairs):
    for o, n in pairs:
        if o not in t:
            raise RuntimeError('anchor missing: ' + o[:70])
        t = t.replace(o, n)
    return t


def _s2w_source():
    s = _S2P_SRC
    a = s.index('template<int N, int K, int ST, int CL, int DED, int E0, int POL = 1>\n__global__')
    b = s.index('// ---------------------------------------------------------------- pooler:256')
    c = s.index('using S2Encode')
    d = s.index('template<int N, int K, int ST, int E0>\nstatic int s2pp_launch_t')
    tm = 'void s2pu_kernel(const __grid_constant__ CUtensorMap tx,'
    cp = ('asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"\n' + ' ' * 19 +
          ':: "r"(dst), "l"(src), "r"(16384), "r"(fb) : "memory");\n      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.'
          'global.mbarrier::complete_tx::bytes [%0],[%1,{0,%2,%3}],[%4];"\n' + ' ' * 19 + ':: "r"(dst + XOFF), "l"(&tx), "r"(tt * 128)'
          ', "r"(i), "r"(fb) : "memory");')
    ku = _s2w_sub(s[a:b], [
        (tm, tm + ' const __grid_constant__ CUtensorMap to,'),
        ('"ring");', '"ring");\n  static_assert(DED == 1 && POL == 0, "s2w");\n  constexpr int L = 4;'), (cp, _S2W_COPY),
        ('      s2_wait(full + si * 8, fph);', '      if (g == 1 && i == IT - L) asm volatile("bar.sync 5, 256;" ::: "memory");\n'
         '      s2_wait(full + si * 8, fph);'),
        ('      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n', '      asm volatile("wgmma.commit_group.sync.aligned;"'
         ' ::: "memory");\n      if (g == 0 && i == IT - 1) asm volatile("bar.arrive 5, 256;" ::: "memory");\n'),
        ('s2_store_tile<N>(acc, smp + (DED ? STG : 0) + g * 17408, out, tt * 128 + g * 64, wt * 128, t, 2 + g);', _S2W_EPI)])
    rs = _s2w_sub(s[c:d], [
        ('K, 128); if (rc) return rc;', 'K, 64); if (rc) return rc;\n  CUtensorMap to;\n  if ((rc = s2_xmap(&to, (void*)out, 256, N, 64))) return rc;'),
        ('(&cfg, fn, tm, (const', '(&cfg, fn, tm, to, (const')])
    return (s[:a] + _S2W_DEV + ku + rs + 'int s2w_launch(int64_t x, int64_t w, int64_t out, int64_t stream) {\n'
            '  return s2pu_launch_t<8192, 4096, 5, 1, 1, 1, 0>(x, w, out, stream);\n}\n').replace('s2pu_', 's2wu_')


def _s2w_bg(box):
    try:
        src = _s2w_source()
        name = 's2w_' + _s2w_hashlib.sha256((src + ' '.join(_S2P_FLAGS)).encode()).hexdigest()[:16]
        box['ext'] = load_inline(name, _S2W_CPP, cuda_sources=src, functions=['s2w_launch'], no_implicit_headers=True,
                                 with_pytorch_error_handling=False, verbose=False, extra_cuda_cflags=_S2P_FLAGS,
                                 extra_ldflags=['-lcuda'])
    except Exception as e:
        box['err'] = f"{type(e).__name__}: {str(e)[-300:]}"


class _S2WAd:
    def __init__(self, e):
        self.s2p_launch = lambda kind, *a: e.s2w_launch(*a)


def _s2w_same(state, u, ad):
    """bitwise equality with the parent's unpooler:256 route on random and outlier-column inputs"""
    dev = u['wp'].device
    g = torch.Generator(device=dev)
    g.manual_seed(2562)
    for sc in (1.0, 40.0):
        x = torch.randn((256, 4096), device=dev, generator=g)
        x[:, torch.randperm(4096, device=dev, generator=g)[:16]] *= sc
        x = x.to(torch.bfloat16)
        a = _s2w_parent_kernel({"x": x, "config": {"m": 256, "n": 8192, "k": 4096, "layer": "unpooler"}}, state)
        c = torch.full((256, 8192), float('nan'), dtype=torch.bfloat16, device=dev)
        if _s2p_launch(ad, u, x, c) != 0:
            return False
        torch.cuda.synchronize(dev)
        if a.shape != c.shape or not torch.equal(a.view(torch.int16), c.view(torch.int16)):
            return False
    return True


def prepare(weights):
    t0 = _s2p_time.perf_counter()
    box, th = {}, None
    try:
        if _S2W_ON and torch.cuda.get_device_capability() == (9, 0):
            th = _s2w_threading.Thread(target=_s2w_bg, args=(box,), name='s2w_build', daemon=True)
            th.start()
    except Exception as e:
        print(f"[s2w] setup failed, section off: {str(e)[:200]}", file=sys.stderr)
        th = None
    state = _s2w_parent_prepare(weights)
    plan = None
    if th is not None:
        th.join(timeout=max(1.0, _S2P_BUILD_BUDGET_S - (_s2p_time.perf_counter() - t0)))
        late = th.is_alive()
        box = dict(box)
        try:
            if late or 'ext' not in box:
                raise RuntimeError(f"build: {box.get('err', 'not built / timed out')}")
            if _s2p_watchdog_off(state, ('unpooler', 256)):
                raise RuntimeError("Y8 watchdog decision for the shape")
            w = weights.get('unpooler')
            if (w is None or tuple(w.shape) != (8192, 4096) or w.dtype != torch.bfloat16 or not w.is_cuda
                    or torch.cuda.get_device_properties(w.device).multi_processor_count < 128):
                raise RuntimeError("unsupported weights / device")
            w = w.contiguous()
            pk = _s2p_pack(w)
            if pk is None:
                raise RuntimeError("pack round trip mismatch")
            u = {"kind": 0, "n": 8192, "k": 4096, "wp": pk}
            ad = _S2WAd(box['ext'])
            if not _s2p_selfcheck(u, w, ad):
                raise RuntimeError("self-check failed")
            if not _s2w_same(state, u, ad):
                raise RuntimeError("not bitwise equal to the parent route")
            plan = {'ext': box['ext'], 'u': u}
        except Exception as e:
            print(f"[s2w] unpooler m=256 route off: {str(e)[:200]}", file=sys.stderr)
            plan = None
    torch.cuda.synchronize()
    state['s2w'] = _kshare_modules({'plan': plan})
    return state


def kernel_fn(data, state):
    x = data["x"]
    st = state.get('s2w') if isinstance(state, dict) else None
    pl = st.get('plan') if st else None
    if (pl is not None and data["config"]["layer"] == "unpooler" and x.dim() == 2 and x.shape[0] == 256
            and data["config"]["n"] == 8192 and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.is_cuda
            and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == pl['u']["wp"].device):
        _k_ctx_bind(x)
        out = torch.empty((256, 8192), dtype=torch.bfloat16, device=x.device)
        if pl['ext'].s2w_launch(x.data_ptr(), pl['u']["wp"].data_ptr(), out.data_ptr(),
                                torch.cuda.current_stream(x.device).cuda_stream) == 0:
            return out
    return _s2w_parent_kernel(data, state)
