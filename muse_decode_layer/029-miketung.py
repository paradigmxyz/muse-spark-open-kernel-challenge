# okc: problem=muse_decode_layer
# Copyright (c) 2026 team miketung. All rights reserved.
import sys
# ---------------------------------------------------------------------------------------------------------
# Third-party code in this file (one notice per work; modified by team miketung):
# [1] muse-bf16-proj v18, Copyright (c) 2026 Nathen Fernandes, https://github.com/NathenFernandes/muse-bf16-proj, MIT License:
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
#   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
#   persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
#   Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
#   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
#   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# [2] okc-2026, Copyright vjeux, https://github.com/vjeux/okc-2026, Apache License 2.0
#     (http://www.apache.org/licenses/LICENSE-2.0).
# [3] okc-muse-spark-kernels, Copyright 2026 alygg77, https://github.com/alygg77/okc-muse-spark-kernels, Apache License 2.0.
# [4] okc, Copyright (c) 2026 the chenwainuo/okc authors, https://github.com/chenwainuo/okc, Apache License 2.0.
# ---------------------------------------------------------------------------------------------------------
import torch
import math
import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
 MuseSpark1xNormPreservingResidualConnection,
 MuseSpark1xRMSNorm,
 MuseSpark1xRMSNormWithInputScale,
 )
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
import types
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
D_EXPERT = 4096
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
HQ, HKV, HD = 16, 2, 64
from torch.utils.cpp_extension import load_inline


# Source templates: a CUDA/C++ block that is a variant of another one is written as _derive(base, [(old, new), ...]),
# the base text with the listed literal substitutions applied in order (identifier renames and the few lines that differ).
def _derive(base, subs):
 """Variant of a CUDA/C++ source block: apply the literal text substitutions (old, new) in order."""
 for old, new in subs:
  assert old in base, ("derive: text not found", old[:80])
  base = base.replace(old, new)
 return base


H = 4096
I = 4096
TOP_K = 8
NLOCAL = 32
POST_NORM_EPS = 1e-8
_K_main_loop = r'''template <int NB, int U, int MR, int NBM, bool COH = false>
__device__ __forceinline__ void main_loop(float (&accout)[MR][NBM][4], const __nv_bfloat16* const (&xr)[NBM],
																					const uint4* wp, const uint2* sp, size_t wstride, size_t sstride,
																					int n, int g_begin, bool early_wait, const unsigned* wflag = nullptr, unsigned need = 0) {
	constexpr int NA = (NB == 1 && MR == 1) ? 2 : 1;
	float acc[MR][NA][NB][4];
#pragma unroll
	for (int r = 0; r < MR; ++r)
#pragma unroll
	for (int a = 0; a < NA; ++a)
#pragma unroll
		for (int j = 0; j < NB; ++j) acc[r][a][j][0] = acc[r][a][j][1] = acc[r][a][j][2] = acc[r][a][j][3] = 0.f;
	constexpr int SU = U >= 4 ? U / 4 : 1;
	uint4 wa[MR][U], wb[MR][U];
	uint2 sa[MR][SU], sb[MR][SU];
	int gcur = 0;
	auto load = [&](uint4 (*w)[U], uint2 (*s)[SU], int g) {
#pragma unroll
		for (int r = 0; r < MR; ++r) {
#pragma unroll
			for (int u = 0; u < U; ++u) w[r][u] = ldg_stream(wp + r * wstride + (size_t)(g + u) * 32);
#pragma unroll
			for (int u = 0; u < SU; ++u) s[r][u] = ldg_stream2(sp + r * sstride + (size_t)((g >> 2) + u) * 32);
		}
  };
	const uint4* xp[NB];
#pragma unroll
	for (int j = 0; j < NB; ++j) xp[j] = reinterpret_cast<const uint4*>(xr[j] + g_begin * 64);
	auto compute = [&](uint4 (*w)[U], uint2 (*s)[SU], int goff) {
#pragma unroll
		for (int u = 0; u < U; ++u) {
			uint32_t a[MR][4][4];
#pragma unroll
			for (int r = 0; r < MR; ++r) {
				const int ka = gcur + goff + u;
				uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
				sw >>= 16 * (ka & 1);
				uint32_t sg, sg8;
				scales2(sw, sg, sg8);
				dequant(w[r][u].x, sg, sg8, a[r][0]);
				dequant(w[r][u].y, sg, sg8, a[r][1]);
				dequant(w[r][u].z, sg, sg8, a[r][2]);
				dequant(w[r][u].w, sg, sg8, a[r][3]);
			}
#pragma unroll
			for (int j = 0; j < NB; ++j) {
				const uint4* px = xp[j] + (goff + u) * 8;
				uint4 xa, xb;
				if constexpr (COH) {
					asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px) : "memory");
					asm volatile("ld.global.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1) : "memory");
				} else {
				asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xa.x), "=r"(xa.y), "=r"(xa.z), "=r"(xa.w) : "l"(px));
				asm("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xb.x), "=r"(xb.y), "=r"(xb.z), "=r"(xb.w) : "l"(px + 1));
				}
#pragma unroll
				for (int r = 0; r < MR; ++r) {
					mma16816(acc[r][0][j], a[r][0][0], a[r][0][1], a[r][0][2], a[r][0][3], xa.x, xa.y);
					mma16816(acc[r][NA - 1][j], a[r][1][0], a[r][1][1], a[r][1][2], a[r][1][3], xa.z, xa.w);
					mma16816(acc[r][0][j], a[r][2][0], a[r][2][1], a[r][2][2], a[r][2][3], xb.x, xb.y);
					mma16816(acc[r][NA - 1][j], a[r][3][0], a[r][3][1], a[r][3][2], a[r][3][3], xb.z, xb.w);
				}
			}
		}
  };
	load(wa, sa, 0);
	if (wflag != nullptr) {
		unsigned v;
		do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(wflag) : "memory"); } while (v < need);
	}
#ifdef PDL
	else if (early_wait) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
	for (int g = 0; g < n; g += 2 * U) {
		gcur = g;
		load(wb, sb, g + U);
		compute(wa, sa, 0);
		if (g + 2 * U < n) load(wa, sa, g + 2 * U);
		compute(wb, sb, U);
#pragma unroll
		for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
	}
#pragma unroll
	for (int r = 0; r < MR; ++r)
#pragma unroll
	for (int j = 0; j < NB; ++j)
#pragma unroll
		for (int c = 0; c < 4; ++c) accout[r][j][c] = acc[r][0][j][c] + (NA == 2 ? acc[r][NA - 1][j][c] : 0.f);
}'''
_K_main_loop_r8 = _derive(_K_main_loop, [
 (r'''		for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
''', r'''		for (int j = 0; j < NB; ++j) xp[j] += 2 * U * 8;
		if constexpr (R8) { wp += 2 * U * 32; sp += (2 * U / 4) * 32; }
'''),
 (r'''		compute(wb, sb, U);
''', r'''		compute(wb, sb, U);
		if constexpr (!COH && NB == 2) __syncthreads();
'''),
 (r'''sa, g ''', r'''sa, R8 ? 2 * U : g '''),
 (r''', g''', r''', R8 ? U : g'''),
 (r'''				scales2(sw, sg, sg8);
''', r'''#ifdef NSCALE
				if constexpr (R8) {
					sg = __byte_perm(sw, 0, (u & 1) ? 0x4342 : 0x4140) * 16u + 0x76007600u;
					sg8 = sg;
				} else
#endif
				{
					sw >>= 16 * (ka & 1);
					scales2(sw, sg, sg8);
				}
'''),
 (r'''				uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
				sw >>= 16 * (ka & 1);
''', r'''				uint32_t sw = ((ka & 3) < 2) ? s[r][u >> 2].x : s[r][u >> 2].y;
'''),
 (r'''																					int n, int g_begin, bool early_wait, const unsigned* wflag = nullptr, unsigned need = 0) {
''', r'''																					int n, int g_begin, bool early_wait, const unsigned* wflag = nullptr, unsigned need = 0) {
	static_assert(R8 && U == 4 && MR == 1 && NBM == 2);
'''),
 (r'''main_loop''', r'''main_loop_r8'''),
 (r'''false''', r'''false, bool R8 = true'''),
 ])
_CUDA_SRC = (r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define PDL 1
#define DLN 2
static bool g_n2ia = false;
#ifndef LB8
#define LB8 2
#endif
static bool g_pdl = false;
static int g_pdlm = 0;
struct FArgs { float* ss; const __nv_bfloat16* pnw; int nss; unsigned* flags; unsigned need1; unsigned need2; };
void set_pdl(bool v) { g_pdl = v; g_pdlm = v ? 7 : 0; }
void set_pdlm(int64_t v) { g_pdlm = (int)v; g_pdl = v != 0; }
static bool g_g1plain = false;
void set_g1plain(bool v) { g_g1plain = v; }
#define MAXNL 256
#define META_CNT 0
#define META_OFF 256
#define META_NI 520
#define META_ITEMS 528

__global__ void __launch_bounds__(1024) align_kernel(const int* __restrict__ ids, int n_routes, int local_start, int NL,
														 int T, int* __restrict__ meta, int* __restrict__ sorted_route,
														 int* __restrict__ route_pos, FArgs fa, int nflags) {
	__shared__ int cnt[MAXNL];
	__shared__ int off[MAXNL];
	__shared__ int order[MAXNL];
	int tid = threadIdx.x;
#ifdef PDL
  asm volatile("griddepcontrol.launch_dependents;");
#endif
	if (tid < MAXNL) cnt[tid] = 0;
	if (fa.flags != nullptr) {
		for (int i = tid; i < nflags; i += blockDim.x) fa.flags[i] = 0u;
		for (int i = tid; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
	}
	__syncthreads();
	for (int r = tid; r < n_routes; r += blockDim.x) {
		int e = ids[r] - local_start;
		int p = -1;
		if (e >= 0 && e < NL) p = atomicAdd(&cnt[e], 1);
		route_pos[r] = p;
	}
	__syncthreads();
	if (T >= 32) {
		if (tid < MAXNL) {
			int ce = tid < NL ? cnt[tid] : -1, rk = 0;
			for (int k = 0; k < NL; ++k) { int ck = cnt[k]; rk += (ck > ce) || (ck == ce && k < tid); }
			if (tid < NL) order[rk] = tid;
		}
		__syncthreads();
	}
	if (tid < 32) {
		constexpr int EPL = MAXNL / 32;
		int c[EPL], s = 0, ni = 0;
#pragma unroll
		for (int i = 0; i < EPL; ++i) {
			int e = tid * EPL + i < NL ? (T >= 32 ? order[tid * EPL + i] : tid * EPL + i) : NL;
			c[i] = e < NL ? cnt[e] : 0;
			s += c[i];
			ni += (c[i] + T - 1) / T;
		}
		int ss = s, nn = ni;
#pragma unroll
		for (int o = 1; o < 32; o <<= 1) {
			int t = __shfl_up_sync(0xffffffffu, ss, o), u = __shfl_up_sync(0xffffffffu, nn, o);
			if (tid >= o) { ss += t; nn += u; }
		}
		int base = ss - s, ib = nn - ni;
#pragma unroll
		for (int i = 0; i < EPL; ++i) {
			int e = tid * EPL + i < NL ? (T >= 32 ? order[tid * EPL + i] : tid * EPL + i) : NL;
			if (e < NL) {
				off[e] = base;
				meta[META_OFF + e] = base;
				meta[META_CNT + e] = c[i];
				for (int t = 0; t < c[i]; t += T) { *reinterpret_cast<int4*>(meta + META_ITEMS + 4 * ib) = make_int4((e << 16) | t, min(T, c[i] - t), base + t, 0); ++ib; }
			}
			base += c[i];
		}
		if (tid == 31) { meta[META_NI] = nn; meta[META_OFF + NL] = ss; }
	}
	__syncthreads();
	for (int r = tid; r < n_routes; r += blockDim.x) {
		int p = route_pos[r];
		if (p >= 0) {
			int e = ids[r] - local_start;
			int c = off[e] + p;
			sorted_route[c] = r;
			route_pos[r] = c;
		}
	}
}

__device__ __forceinline__ uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
	uint32_t d;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
	return d;
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																				 uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#ifdef NSCALE
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
	sg = __byte_perm(two, 0, 0x4140) * 16u + 0x76007600u;
	sg8 = sg;
}
#define SPLAT_SEL 1
#elif defined(FASTSCALE)
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
	uint32_t h2;
	unsigned short t = (unsigned short)(two & 0xFFFF);
	asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(t));
	uint32_t b2 = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
	sg = __byte_perm(b2, 0, 0x1010);
	sg8 = __byte_perm(b2, 0, 0x3232);
}
#else
__device__ __forceinline__ void scales2(uint32_t two, uint32_t& sg, uint32_t& sg8) {
	uint32_t h2;
	unsigned short t = (unsigned short)(two & 0xFFFF);
	asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(t));
	__half2 hh = *reinterpret_cast<__half2*>(&h2);
	float2 f = __half22float2(hh);
	const float k = 6.646139978924579e35f;
	__nv_bfloat16 b0 = __float2bfloat16_rn(f.x * k);
	__nv_bfloat16 b1 = __float2bfloat16_rn(f.y * k);
	unsigned short u0 = *reinterpret_cast<unsigned short*>(&b0);
	unsigned short u1 = *reinterpret_cast<unsigned short*>(&b1);
	sg = (uint32_t)u0 | ((uint32_t)u0 << 16);
	sg8 = (uint32_t)u1 | ((uint32_t)u1 << 16);
}
#endif

__device__ __forceinline__ void dequant(uint32_t w, uint32_t sg, uint32_t sg8, uint32_t* a) {
	const uint32_t P = 0x81C081C0u;
	uint32_t m0 = w & P;
	uint32_t m1 = __funnelshift_l(w, w, 10) & P;
	uint32_t m2 = __funnelshift_l(w, w, 13) & P;
	uint32_t m3 = ((w & 0x001B001Bu) * 0x1084u) & P;
#ifdef SPLAT_SEL
	uint32_t lo, hi;
	asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; mov.b32 %0, {l, l}; mov.b32 %1, {h, h}; }" : "=r"(lo), "=r"(hi) : "r"(sg));
	a[0] = hmul2_bf16(m0, lo); a[1] = hmul2_bf16(m1, hi); a[2] = hmul2_bf16(m2, lo); a[3] = hmul2_bf16(m3, hi);
#else
	a[0] = hmul2_bf16(m0, sg);
	a[1] = hmul2_bf16(m1, sg8);
	a[2] = hmul2_bf16(m2, sg);
	a[3] = hmul2_bf16(m3, sg8);
#endif
}

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
	uint4 r;
	asm volatile("ld.global.lu.v4.u32 {%0,%1,%2,%3}, [%4];"
							 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
	return r;
}
__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
	uint2 r;
	asm volatile("ld.global.lu.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
	return r;
}

'''
 + _K_main_loop
 + r'''

struct IAArgs { const int* ids; int* route_pos; int* meta; int* sorted; int nr, ls, NL; };

template <int NBM, int U, int KSC, int MR, bool GATED, bool IA = false>
__global__ void __launch_bounds__(128, (NBM >= 8 && MR == 2) ? LB8 : (NBM >= 2 && MR == 2) ? (U == 2 ? 4 : 3) : 6) gemm_kernel(
		const __nv_bfloat16* X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
		const float* __restrict__ gs, const int* meta, const int* sorted_route,
		void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa) {
	constexpr int KG = 64;
	constexpr int T = NBM * 8;
	constexpr int RTC = 4 / KSC;
	__shared__ float red[(KSC > 1) ? 4 * MR * NBM * 4 * 32 : 1];
	int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	int el, t0, ntok, base;
	int cur_item = blockIdx.y;
	const bool FL = !IA && fa.flags != nullptr;
	__shared__ int s_info[4];
	__shared__ int s_rows[128];
	auto body = [&]() {
	if (GATED && !FL && fa.ss != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
		for (int i = threadIdx.x; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
	int e = e_base + el;
	int nb = (ntok + 7) >> 3;
	int rtl = warp / KSC, kp = warp % KSC;
	int rt0 = (blockIdx.x * RTC + rtl) * MR;
	int ks = blockIdx.z;
	int gid = lane >> 2, q = lane & 3;

	const __nv_bfloat16* xr[NBM];
#pragma unroll
	for (int j = 0; j < NBM; ++j) {
		int slot = 8 * j + gid;
		if (slot >= ntok) slot = 0;
		int row = (IA && GATED) ? s_rows[slot] : GATED ? (sorted_route[base + slot] >> 3) : (base + slot);
#ifdef XSAME
		row = 0;
#endif
		xr[j] = X + (size_t)row * 4096 + 16 * q;
	}
	int kgw = kg_per_split / KSC;
	int g_begin = ks * kg_per_split + kp * kgw;
	const uint4* wp = Wp + ((size_t)(e * RT + rt0) * KG + g_begin) * 32 + lane;
	const uint2* sp = Sp + ((size_t)(e * RT + rt0) * (KG / 4) + g_begin / 4) * 32 + lane;

	float pw0[MR], pw8[MR];
#pragma unroll
	for (int r = 0; r < MR; ++r) {
		pw0[r] = pw8[r] = 1.f;
		if (!GATED && fa.ss != nullptr) {
			int col = (rt0 + r) * 16 + gid;
			pw0[r] = 1.f + __bfloat162float(fa.pnw[col]); pw8[r] = 1.f + __bfloat162float(fa.pnw[col + 8]);
		}
	}
	float acc[MR][NBM][4];
#pragma unroll
	for (int r = 0; r < MR; ++r)
#pragma unroll
	for (int j = 0; j < NBM; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
	int kgw_ = kgw;
	switch (nb) {
#define RUNCASE(NBX) case NBX: if (NBX <= NBM) main_loop<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1); break;
		RUNCASE(1) RUNCASE(2) RUNCASE(3) RUNCASE(4) RUNCASE(5) RUNCASE(6) RUNCASE(7) RUNCASE(8)
#undef RUNCASE
		default: break;
	}
#ifdef PDL
	if (!IA && MR == 1 && !(GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
#endif
	if (KSC > 1) {
		if (kp > 0) {
#pragma unroll
			for (int j = 0; j < NBM; ++j)
				if (j < nb)
#pragma unroll
					for (int r = 0; r < MR; ++r)
#pragma unroll
					for (int c = 0; c < 4; ++c) red[(((warp * MR + r) * NBM + j) * 4 + c) * 32 + lane] = acc[r][j][c];
		}
		__syncthreads();
		if (kp > 0) return;
#pragma unroll
		for (int k2 = 1; k2 < KSC; ++k2)
#pragma unroll
			for (int j = 0; j < NBM; ++j)
				if (j < nb)
#pragma unroll
					for (int r = 0; r < MR; ++r)
#pragma unroll
					for (int c = 0; c < 4; ++c) acc[r][j][c] += red[((((warp + k2) * MR + r) * NBM + j) * 4 + c) * 32 + lane];
	}

	float gsc = gs[e] * 128.0f;
	if (GATED) {
		__nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
		for (int r = 0; r < MR; ++r) {
		int col = (rt0 + r) * 8 + gid;
#pragma unroll
		for (int j = 0; j < NBM; ++j) {
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				int slot = 8 * j + 2 * q + h;
				if (slot < ntok) {
					float gt = acc[r][j][h] * gsc, up = acc[r][j][2 + h] * gsc;
					float v = gt / (1.f + __expf(-gt)) * up;
					o[(size_t)(base + slot) * 4096 + col] = __float2bfloat16_rn(v);
				}
			}
		}
		}
		if (FL) {
			asm volatile("bar.sync 1, %0;" :: "r"(RTC * 32) : "memory");
			if (threadIdx.x == 0) { __threadfence(); atomicAdd(fa.flags + cur_item, 1u); }
		}
	} else if (fa.ss != nullptr) {
		float* o = reinterpret_cast<float*>(out);
		float ssp[NBM][2];
#pragma unroll
		for (int j = 0; j < NBM; ++j) ssp[j][0] = ssp[j][1] = 0.f;
#pragma unroll
		for (int r = 0; r < MR; ++r) {
			int col = (rt0 + r) * 16 + gid;
			float w0 = 1.f + __bfloat162float(fa.pnw[col]), w8 = 1.f + __bfloat162float(fa.pnw[col + 8]);
#pragma unroll
			for (int j = 0; j < NBM; ++j) {
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					int slot = 8 * j + 2 * q + h;
					float y0 = acc[r][j][h] * gsc * w0, y8 = acc[r][j][2 + h] * gsc * w8;
					ssp[j][h] += y0 * y0 + y8 * y8;
					if (slot < ntok) {
						o[(size_t)(base + slot) * 4096 + col] = y0;
						o[(size_t)(base + slot) * 4096 + col + 8] = y8;
					}
				}
			}
		}
#pragma unroll
		for (int j = 0; j < NBM; ++j)
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				float v = ssp[j][h];
				v += __shfl_xor_sync(0xffffffffu, v, 4);
				v += __shfl_xor_sync(0xffffffffu, v, 8);
				v += __shfl_xor_sync(0xffffffffu, v, 16);
				int slot = 8 * j + 2 * q + h;
				if (gid == 0 && j < nb && slot < ntok) atomicAdd(fa.ss + base + slot, v);
			}
	} else {
		float* o = reinterpret_cast<float*>(out) + (size_t)ks * out_rows * 4096;
#pragma unroll
		for (int r = 0; r < MR; ++r) {
		int col = (rt0 + r) * 16 + gid;
#pragma unroll
		for (int j = 0; j < NBM; ++j) {
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				int slot = 8 * j + 2 * q + h;
				if (slot < ntok) {
					o[(size_t)(base + slot) * 4096 + col] = acc[r][j][h] * gsc;
					o[(size_t)(base + slot) * 4096 + col + 8] = acc[r][j][2 + h] * gsc;
				}
			}
		}
		}
	}
  };
	if constexpr (IA) {
#ifdef PDL
    asm volatile("griddepcontrol.launch_dependents;");
#endif
		__shared__ int s_e[128];
		int r = threadIdx.x;
		int ev = -1;
		if (r < ia.nr) {
			ev = ia.ids[r] - ia.ls;
			if (ev < 0 || ev >= ia.NL) ev = -1;
		}
		s_e[r] = ev;
		if (r == 0) s_info[3] = 0;
		__syncthreads();
		bool valid = ev >= 0;
		int rank = 0, cnt = 0, off = 0, idx = 0;
		for (int k = 0; k < ia.nr; ++k) {
			int ek = s_e[k];
			bool same = ek == ev;
			rank += same && k < r;
			cnt += same;
			off += ek >= 0 && ek < ev;
		}
		__shared__ int s_first[128];
		s_first[r] = (valid && rank == 0) ? ev : -1;
		__syncthreads();
		for (int k = 0; k < ia.nr; ++k) {
			int fk = s_first[k];
			idx += fk >= 0 && fk < ev;
		}
		bool leader = valid && rank == 0;
		if (leader) atomicAdd(&s_info[3], 1);
		__syncthreads();
		if (GATED && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
			if (r < ia.nr) ia.route_pos[r] = valid ? off + rank : -1;
			if (valid) ia.sorted[off + rank] = r;
			if (leader) { ia.meta[META_CNT + ev] = cnt; ia.meta[META_OFF + ev] = off; *reinterpret_cast<int4*>(ia.meta + META_ITEMS + 4 * idx) = make_int4(ev << 16, min(T, cnt), off, 0); }
			if (r == 0) ia.meta[META_NI] = s_info[3];
		}
		__syncthreads();
		if ((int)blockIdx.y >= s_info[3]) {
#ifdef PDL
			if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
			return;
		}
		const int nI = s_info[3];
		for (int it = blockIdx.y; it < nI; it += gridDim.y) {
			if (leader && idx == it) { s_info[0] = ev; s_info[1] = cnt; s_info[2] = off; }
			__syncthreads();
			if (valid && ev == s_info[0]) s_rows[rank] = r >> 3;
			__syncthreads();
			el = s_info[0]; t0 = 0; ntok = min(T, s_info[1]); base = s_info[2];
			body();
			__syncthreads();
		}
		return;
	} else {
#ifdef PDL
		if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
		if (MR == 2 || (GATED && FL) || (!GATED && MR == 1)) asm volatile("griddepcontrol.launch_dependents;");
#endif
		if constexpr (MR == 1) {
			const int ni = meta[META_NI];
			for (int item = blockIdx.y; item < ni; item += gridDim.y) {
				cur_item = item;
				const int4 rec = *reinterpret_cast<const int4*>(meta + META_ITEMS + 4 * item);
				el = rec.x >> 16; t0 = rec.x & 0xFFFF;
				ntok = rec.y;
				base = rec.z;
				body();
				__syncthreads();
			}
		} else {
			const int item = blockIdx.y;
			const int nI2 = meta[META_NI];
			if (item >= nI2) return;
			int it = meta[META_ITEMS + 4 * item];
			el = it >> 16; t0 = it & 0xFFFF;
			ntok = min(T, meta[META_CNT + el] - t0);
			base = meta[META_OFF + el] + t0;
			body();
#pragma unroll 1
			for (int item2 = item + gridDim.y; item2 < nI2; item2 += gridDim.y) {
				__syncthreads();
				cur_item = item2;
				int it2 = meta[META_ITEMS + 4 * item2];
				el = it2 >> 16; t0 = it2 & 0xFFFF;
				ntok = min(T, meta[META_CNT + el] - t0);
				base = meta[META_OFF + el] + t0;
				body();
			}
		}
	}
}
static int g_r8 = 0;
void set_r8(int64_t m) { g_r8 = (int)m; }
#ifdef NSCALE
'''
 + _K_main_loop_r8
 + r'''

template <int NBM, int U, int KSC, int MR, bool GATED>
__device__ __forceinline__ void gemm_r8_body(
		const __nv_bfloat16* X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp,
		const float* __restrict__ gs, const int* meta, const int* sorted_route,
		void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa) {
	static_assert(NBM == 2 && U == 4 && MR == 1 && ((GATED && KSC == 1) || (!GATED && (KSC == 2 || KSC == 4))), "R8: d16/d32 configs");
	constexpr bool IA = false;
	constexpr int KG = 64;
	constexpr int T = NBM * 8;
	constexpr int RTC = 4 / KSC;
	__shared__ float red[(KSC > 1) ? 4 * MR * NBM * 4 * 32 : 1];
	int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	int el, t0, ntok, base;
	int cur_item = blockIdx.y;
	const bool FL = !IA && fa.flags != nullptr;
	auto body = [&]() {
	{
		unsigned tid_now; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_now));
		warp = tid_now >> 5;
	}
	if (GATED && !FL && fa.ss != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
		for (int i = threadIdx.x; i < fa.nss; i += blockDim.x) fa.ss[i] = 0.f;
	int e = e_base + el;
	int nb = (ntok + 7) >> 3;
	int rtl = warp / KSC, kp = warp % KSC;
	int rt0 = (blockIdx.x * RTC + rtl) * MR;
	int ks = blockIdx.z;
	int gid = lane >> 2, q = lane & 3;

	const __nv_bfloat16* xr[NBM];
#pragma unroll
	for (int j = 0; j < NBM; ++j) {
		int slot = 8 * j + gid;
		if (slot >= ntok) slot = 0;
		int row = GATED ? (sorted_route[base + slot] >> 3) : (base + slot);
#ifdef XSAME
		row = 0;
#endif
		xr[j] = X + (size_t)row * 4096 + 16 * q;
	}
	int kgw = kg_per_split / KSC;
	int g_begin = ks * kg_per_split + kp * kgw;
	const uint4* wp = Wp + ((size_t)(e * RT + rt0) * KG + g_begin) * 32 + lane;
	const uint2* sp = Sp + ((size_t)(e * RT + rt0) * (KG / 4) + g_begin / 4) * 32 + lane;

	float pw0[MR], pw8[MR];
#pragma unroll
	for (int r = 0; r < MR; ++r) {
		pw0[r] = pw8[r] = 1.f;
		if (!GATED && fa.ss != nullptr) {
			int col = (rt0 + r) * 16 + gid;
			pw0[r] = 1.f + __bfloat162float(fa.pnw[col]); pw8[r] = 1.f + __bfloat162float(fa.pnw[col + 8]);
		}
	}
	float acc[MR][NBM][4];
#pragma unroll
	for (int r = 0; r < MR; ++r)
#pragma unroll
	for (int j = 0; j < NBM; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
	int kgw_ = kgw;
	switch (nb) {
#define RUNCASE(NBX) case NBX: if (NBX <= NBM) main_loop_r8<(NBX <= NBM ? NBX : 1), U, MR, NBM, !GATED>(acc, xr, wp, sp, (size_t)KG * 32, (size_t)(KG / 4) * 32, kgw_, g_begin, !GATED, (!GATED && FL) ? fa.flags + cur_item : nullptr, fa.need1); break;
		RUNCASE(1) RUNCASE(2) RUNCASE(3) RUNCASE(4) RUNCASE(5) RUNCASE(6) RUNCASE(7) RUNCASE(8)
#undef RUNCASE
		default: break;
	}
#ifdef PDL
	if (!IA && MR == 1 && !(GATED && FL)) asm volatile("griddepcontrol.launch_dependents;");
#endif
	if (KSC > 1) {
		if (kp > 0) {
#pragma unroll
			for (int j = 0; j < NBM; ++j)
				if (j < nb)
#pragma unroll
					for (int r = 0; r < MR; ++r)
#pragma unroll
					for (int c = 0; c < 4; ++c) red[(((warp * MR + r) * NBM + j) * 4 + c) * 32 + lane] = acc[r][j][c];
		}
		__syncthreads();
		if (kp > 0) return;
#pragma unroll
		for (int k2 = 1; k2 < KSC; ++k2)
#pragma unroll
			for (int j = 0; j < NBM; ++j)
				if (j < nb)
#pragma unroll
					for (int r = 0; r < MR; ++r)
#pragma unroll
					for (int c = 0; c < 4; ++c) acc[r][j][c] += red[((((warp + k2) * MR + r) * NBM + j) * 4 + c) * 32 + lane];
	}

	if constexpr (GATED) base = ((const volatile int*)meta)[META_ITEMS + 4 * cur_item + 2];
	float gsc = gs[e] * 128.0f;
	if (GATED) {
		__nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
		for (int r = 0; r < MR; ++r) {
		int col = (rt0 + r) * 8 + gid;
#pragma unroll
		for (int j = 0; j < NBM; ++j) {
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				int slot = 8 * j + 2 * q + h;
				if (slot < ntok) {
					float gt = acc[r][j][h] * gsc, up = acc[r][j][2 + h] * gsc;
					float v = gt / (1.f + __expf(-gt)) * up;
					o[(size_t)(base + slot) * 4096 + col] = __float2bfloat16_rn(v);
				}
			}
		}
		}
		if (FL) {
			asm volatile("bar.sync 1, %0;" :: "r"(RTC * 32) : "memory");
			if (threadIdx.x == 0) { __threadfence(); atomicAdd(fa.flags + cur_item, 1u); }
		}
	} else if (fa.ss != nullptr) {
		float* o = reinterpret_cast<float*>(out);
		float ssp[NBM][2];
#pragma unroll
		for (int j = 0; j < NBM; ++j) ssp[j][0] = ssp[j][1] = 0.f;
#pragma unroll
		for (int r = 0; r < MR; ++r) {
			int col = (rt0 + r) * 16 + gid;
			float w0 = 1.f + __bfloat162float(fa.pnw[col]), w8 = 1.f + __bfloat162float(fa.pnw[col + 8]);
#pragma unroll
			for (int j = 0; j < NBM; ++j) {
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					int slot = 8 * j + 2 * q + h;
					float y0 = acc[r][j][h] * gsc * w0, y8 = acc[r][j][2 + h] * gsc * w8;
					ssp[j][h] += y0 * y0 + y8 * y8;
					if (slot < ntok) {
						o[(size_t)(base + slot) * 4096 + col] = y0;
						o[(size_t)(base + slot) * 4096 + col + 8] = y8;
					}
				}
			}
		}
#pragma unroll
		for (int j = 0; j < NBM; ++j)
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				float v = ssp[j][h];
				v += __shfl_xor_sync(0xffffffffu, v, 4);
				v += __shfl_xor_sync(0xffffffffu, v, 8);
				v += __shfl_xor_sync(0xffffffffu, v, 16);
				int slot = 8 * j + 2 * q + h;
				if (gid == 0 && j < nb && slot < ntok) atomicAdd(fa.ss + base + slot, v);
			}
	} else {
		float* o = reinterpret_cast<float*>(out) + (size_t)ks * out_rows * 4096;
#pragma unroll
		for (int r = 0; r < MR; ++r) {
		int col = (rt0 + r) * 16 + gid;
#pragma unroll
		for (int j = 0; j < NBM; ++j) {
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				int slot = 8 * j + 2 * q + h;
				if (slot < ntok) {
					o[(size_t)(base + slot) * 4096 + col] = acc[r][j][h] * gsc;
					o[(size_t)(base + slot) * 4096 + col + 8] = acc[r][j][2 + h] * gsc;
				}
			}
		}
		}
	}
  };
#ifdef PDL
	if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
	if (MR == 2 || (GATED && FL) || (!GATED && MR == 1)) asm volatile("griddepcontrol.launch_dependents;");
#endif
	for (int item = blockIdx.y; item < ((const volatile int*)meta)[META_NI]; item += gridDim.y) {
		cur_item = item;
		const int4 rec = *reinterpret_cast<const int4*>(meta + META_ITEMS + 4 * item);
		el = rec.x >> 16; t0 = rec.x & 0xFFFF;
		ntok = rec.y;
		base = rec.z;
		body();
		__syncthreads();
	}
	(void)T; (void)t0; (void)ia;
}
#define R8KERN(NAME, KK, GG) \
__global__ void __launch_bounds__(128, 6) NAME( \
		const __nv_bfloat16* X, const uint4* __restrict__ Wp, const uint2* __restrict__ Sp, \
		const float* __restrict__ gs, const int* meta, const int* sorted_route, \
		void* __restrict__ out, int RT, int kg_per_split, int out_rows, int e_base, IAArgs ia, FArgs fa) { \
	gemm_r8_body<2, 4, KK, 1, GG>(X, Wp, Sp, gs, meta, sorted_route, out, RT, kg_per_split, out_rows, e_base, ia, fa); \
}
R8KERN(gemm_r8_g1, 1, true)
R8KERN(gemm_r8_g2, 2, false)
R8KERN(gemm_r8_g2k4, 4, false)
#undef R8KERN
#endif

template <int NBM, int U, int KSC, int MR, bool GATED, bool IA>
__device__ __forceinline__ void dummy_epi() {}


__global__ void __launch_bounds__(64) norm2_kernel(const float* y, const float* ss,
																									const int* route_pos, const float* topk_w,
																									__nv_bfloat16* __restrict__ out, float eps, int g_n2early_dev) {
	const int lane = threadIdx.x & 31;
	const int t = blockIdx.x, c0 = blockIdx.y * 512 + threadIdx.x * 8;
	int pl = -1;
	float twl = 0.f;
#ifdef PDL
	if (g_n2early_dev & 1) asm volatile("griddepcontrol.launch_dependents;");
#endif
#if DLN >= 2
	if ((g_n2early_dev & 2) && lane < 8) { pl = route_pos[t * 8 + lane]; twl = topk_w[t * 8 + lane]; }
#endif
#ifdef PDL
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!(g_n2early_dev & 1)) asm volatile("griddepcontrol.launch_dependents;");
#endif
#if DLN >= 2
	if (!(g_n2early_dev & 2) && lane < 8) { pl = route_pos[t * 8 + lane]; twl = topk_w[t * 8 + lane]; }
#else
	if (lane < 8) { pl = route_pos[t * 8 + lane]; twl = topk_w[t * 8 + lane]; }
#endif
	const unsigned m = __ballot_sync(0xffffffffu, pl >= 0);
	int p[8];
	float tw[8];
#pragma unroll
	for (int s = 0; s < 8; ++s) { p[s] = __shfl_sync(0xffffffffu, pl, s); tw[s] = __shfl_sync(0xffffffffu, twl, s); }
	float4 v0[8], v1[8];
	float sv[8];
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		if (m & (1u << s)) {
			const float4* py = reinterpret_cast<const float4*>(y + (size_t)p[s] * 4096 + c0);
			v0[s] = py[0]; v1[s] = py[1];
			sv[s] = ss[p[s]];
		}
	}
	float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		if (m & (1u << s)) {
			const float sc = tw[s] * rsqrtf(sv[s] * (1.f / 4096.f) + eps);
			o[0] += sc * v0[s].x; o[1] += sc * v0[s].y; o[2] += sc * v0[s].z; o[3] += sc * v0[s].w;
			o[4] += sc * v1[s].x; o[5] += sc * v1[s].y; o[6] += sc * v1[s].z; o[7] += sc * v1[s].w;
		}
	}
	uint4 res;
	__nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
	for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
	*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}

static FArgs g_fa = {nullptr, nullptr, 0, nullptr, 0, 0};
void set_fa(torch::Tensor ss, torch::Tensor pnw, torch::Tensor flags, int64_t need1, int64_t need2) {
	g_fa = FArgs{ss.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()), (int)ss.numel(),
							 flags.numel() ? reinterpret_cast<unsigned*>(flags.data_ptr<int>()) : nullptr, (unsigned)need1, (unsigned)need2};
}
void clear_fa() { g_fa.ss = nullptr; }
void norm2(torch::Tensor y, torch::Tensor ss, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor out, double eps) {
	auto st = at::cuda::getCurrentCUDAStream();
	int M = out.size(0);
	cudaLaunchConfig_t lc = {};
	lc.gridDim = dim3(M, 8); lc.blockDim = dim3(64); lc.dynamicSmemBytes = 0; lc.stream = st;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	lc.attrs = at; lc.numAttrs = (g_pdlm & 4) ? 1 : 0;
	cudaLaunchKernelEx(&lc, norm2_kernel, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
										 (const int*)route_pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
										 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (int)((g_pdlm & 8) ? 1 : (g_pdlm & 16) ? 0 : (M <= 8)) | ((DLN >= 2 && !g_n2ia) ? 2 : 0));
}

__global__ void __launch_bounds__(512) norm_kernel(const float* ypart, int KS, int rows,
																									 const int* route_pos,
																									 const float* topk_w,
																									 const __nv_bfloat16* __restrict__ pnw,
																									 __nv_bfloat16* __restrict__ out, float eps) {
	__shared__ float red[16];
	int t = blockIdx.x, tid = threadIdx.x;
	int c0 = tid * 8;
#ifdef PDL
	asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
	float wn[8];
	{
		uint4 raw = *reinterpret_cast<const uint4*>(pnw + c0);
		const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
		for (int i = 0; i < 8; ++i) wn[i] = 1.f + __bfloat162float(b[i]);
	}
	float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (int s = 0; s < 8; ++s) {
		int p = route_pos[t * 8 + s];
		if (p < 0) continue;
		float y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
		for (int k = 0; k < KS; ++k) {
			const float4* py = reinterpret_cast<const float4*>(ypart + ((size_t)k * rows + p) * 4096 + c0);
			float4 v0 = py[0], v1 = py[1];
			y[0] += v0.x; y[1] += v0.y; y[2] += v0.z; y[3] += v0.w;
			y[4] += v1.x; y[5] += v1.y; y[6] += v1.z; y[7] += v1.w;
		}
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; ++i) { y[i] *= wn[i]; ss += y[i] * y[i]; }
#pragma unroll
		for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
		if ((tid & 31) == 0) red[tid >> 5] = ss;
		__syncthreads();
		float tot = 0.f;
#pragma unroll
		for (int i = 0; i < 16; ++i) tot += red[i];
		__syncthreads();
		float sc = topk_w[t * 8 + s] * rsqrtf(tot * (1.f / 4096.f) + eps);
#pragma unroll
		for (int i = 0; i < 8; ++i) o[i] += sc * y[i];
	}
	uint4 res;
	__nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
	for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o[i]);
	*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = res;
}

void align(torch::Tensor ids, int64_t local_start, int64_t NL, int64_t T, torch::Tensor meta, torch::Tensor sorted_route,
					 torch::Tensor route_pos, int64_t nflags) {
	auto st = at::cuda::getCurrentCUDAStream();
	align_kernel<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)NL, (int)T,
																	 meta.data_ptr<int>(), sorted_route.data_ptr<int>(), route_pos.data_ptr<int>(), g_fa, (int)nflags);
}

static IAArgs g_ia = {nullptr, nullptr, nullptr, nullptr, 0, 0, 0};
void set_ia(torch::Tensor ids, torch::Tensor route_pos, torch::Tensor meta, torch::Tensor sorted_route, int64_t ls, int64_t NL) {
	g_ia = IAArgs{ids.data_ptr<int>(), route_pos.data_ptr<int>(), meta.data_ptr<int>(), sorted_route.data_ptr<int>(),
								(int)ids.numel(), (int)ls, (int)NL};
}
void clear_ia() { g_ia.ids = nullptr; }

template <int NBM, int U, int KSC, int MR, bool G>
static void launch_gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
												torch::Tensor sorted_route, torch::Tensor out, int RT, int KS, int max_items, int out_rows, int64_t e_base) {
	auto st = at::cuda::getCurrentCUDAStream();
	g_n2ia = g_ia.ids != nullptr;
	if (g_ia.ids != nullptr) {
		TORCH_CHECK(g_ia.nr <= 128 && NBM * 8 >= g_ia.nr / 8, "inline align needs <= 16 tokens, T >= M");
		dim3 grid(RT / (4 * MR / KSC), max_items, KS);
		if (!G) {
			cudaLaunchConfig_t lc = {};
			lc.gridDim = grid; lc.blockDim = dim3(128); lc.dynamicSmemBytes = 0; lc.stream = st;
			cudaLaunchAttribute at[1];
			at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
			lc.attrs = at; lc.numAttrs = (g_pdlm & 2) ? 1 : 0;
			cudaLaunchKernelEx(&lc, gemm_kernel<NBM, U, KSC, MR, false, true>,
					reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
					reinterpret_cast<const uint2*>(Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
					(const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, g_ia, g_fa);
			return;
		}
		gemm_kernel<NBM, U, KSC, MR, G, true><<<grid, 128, 0, st>>>(
				reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
				reinterpret_cast<const uint2*>(Sp.data_ptr()), gs.data_ptr<float>(), meta.data_ptr<int>(),
				sorted_route.data_ptr<int>(), out.data_ptr(), RT, 64 / KS, out_rows, (int)e_base, g_ia, g_fa);
		return;
	}
	dim3 grid(RT / (4 * MR / KSC), max_items, KS);
#ifdef PDL
	cudaLaunchConfig_t lc = {};
	lc.gridDim = grid; lc.blockDim = dim3(128); lc.dynamicSmemBytes = 0; lc.stream = st;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	lc.attrs = at; lc.numAttrs = (G ? ((g_pdlm & 1) && !g_g1plain) : ((g_pdlm & 2) != 0)) ? 1 : 0;
	auto kfn = gemm_kernel<NBM, U, KSC, MR, G, false>;
#ifdef NSCALE
	if constexpr (NBM == 2 && U == 4 && MR == 1) {
		if constexpr (G && KSC == 1) { if (g_r8 & 1) kfn = gemm_r8_g1; }
		else if constexpr (!G && KSC == 2) { if (g_r8 & 2) kfn = gemm_r8_g2; }
		else if constexpr (!G && KSC == 4) { if (g_r8 & 4) kfn = gemm_r8_g2k4; }
	}
#endif
	cudaLaunchKernelEx(&lc, kfn,
			reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
			reinterpret_cast<const uint2*>(Sp.data_ptr()), (const float*)gs.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
			(const int*)sorted_route.data_ptr<int>(), out.data_ptr(), (int)RT, (int)(64 / KS), (int)out_rows, (int)e_base, IAArgs{}, g_fa);
#else
	gemm_kernel<NBM, U, KSC, MR, G><<<grid, 128, 0, st>>>(
			reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<const uint4*>(Wp.data_ptr()),
			reinterpret_cast<const uint2*>(Sp.data_ptr()), gs.data_ptr<float>(), meta.data_ptr<int>(),
			sorted_route.data_ptr<int>(), out.data_ptr(), RT, 64 / KS, out_rows, (int)e_base, IAArgs{}, g_fa);
#endif
}

void gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
					torch::Tensor sorted_route, torch::Tensor out, int64_t RT, int64_t KS, int64_t max_items,
					int64_t out_rows, int64_t T, int64_t U, int64_t KSC, int64_t MR, bool gated, int64_t e_base) {
#define GL(TT, UU, KK, MM)                                                                               \
	if (T == TT && U == UU && KSC == KK && MR == MM) {                                                     \
		if (gated) launch_gemm<TT / 8, UU, KK, MM, true>(X, Wp, Sp, gs, meta, sorted_route, out, RT, KS, max_items, out_rows, e_base); \
		else launch_gemm<TT / 8, UU, KK, MM, false>(X, Wp, Sp, gs, meta, sorted_route, out, RT, KS, max_items, out_rows, e_base);      \
		return;                                                                                              \
	}
	GL(16, 4, 2, 1) GL(16, 4, 4, 1) GL(16, 4, 1, 1) GL(16, 4, 2, 2) GL(16, 4, 4, 2) GL(16, 4, 1, 2)
	GL(32, 4, 2, 1) GL(32, 4, 1, 1) GL(32, 4, 2, 2) GL(32, 4, 1, 2) GL(32, 4, 4, 2) GL(32, 2, 1, 2) GL(32, 2, 2, 2) GL(16, 2, 1, 2) GL(16, 2, 2, 2)
	GL(64, 4, 1, 1) GL(64, 4, 2, 1) GL(64, 4, 1, 2) GL(64, 4, 2, 2)
	TORCH_CHECK(false, "unsupported T/U/KSC");
}

template <int NBM, int U, int KSC, int MR>
static void carve1() {
	cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
	cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
	cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
	cudaFuncSetAttribute(gemm_kernel<NBM, U, KSC, MR, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
}
void carve_all() {
#define CV(TT, UU, KK, MM) carve1<TT / 8, UU, KK, MM>();
	CV(16, 4, 2, 1) CV(16, 4, 4, 1) CV(16, 4, 1, 1) CV(16, 4, 2, 2) CV(16, 4, 4, 2) CV(16, 4, 1, 2)
	CV(32, 4, 2, 1) CV(32, 4, 1, 1) CV(32, 4, 2, 2) CV(32, 4, 1, 2) CV(32, 4, 4, 2) CV(32, 2, 1, 2) CV(32, 2, 2, 2) CV(16, 2, 1, 2) CV(16, 2, 2, 2)
	CV(64, 4, 1, 1) CV(64, 4, 2, 1) CV(64, 4, 1, 2) CV(64, 4, 2, 2)
#undef CV
#ifdef NSCALE
	cudaFuncSetAttribute(gemm_r8_g1, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
	cudaFuncSetAttribute(gemm_r8_g2, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
	cudaFuncSetAttribute(gemm_r8_g2k4, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
#endif
}

void norm(torch::Tensor ypart, int64_t KS, int64_t rows, torch::Tensor route_pos, torch::Tensor topk_w,
					torch::Tensor pnw, torch::Tensor out, double eps) {
	auto st = at::cuda::getCurrentCUDAStream();
	int M = out.size(0);
#ifdef PDL
	cudaLaunchConfig_t lc = {};
	lc.gridDim = dim3(M); lc.blockDim = dim3(512); lc.dynamicSmemBytes = 0; lc.stream = st;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	lc.attrs = at; lc.numAttrs = (g_pdlm & 4) ? 1 : 0;
	cudaLaunchKernelEx(&lc, norm_kernel, (const float*)ypart.data_ptr<float>(), (int)KS, (int)rows, (const int*)route_pos.data_ptr<int>(),
										 (const float*)topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()),
										 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
#else
	norm_kernel<<<M, 512, 0, st>>>(ypart.data_ptr<float>(), (int)KS, (int)rows, route_pos.data_ptr<int>(),
																 topk_w.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr()),
																 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
#endif
}
''')
_CPP_SRC = r"""
void align(torch::Tensor ids, int64_t local_start, int64_t NL, int64_t T, torch::Tensor meta, torch::Tensor sorted_route, torch::Tensor route_pos, int64_t nflags);
void gemm(torch::Tensor X, torch::Tensor Wp, torch::Tensor Sp, torch::Tensor gs, torch::Tensor meta,
          torch::Tensor sorted_route, torch::Tensor out, int64_t RT, int64_t KS, int64_t max_items,
          int64_t out_rows, int64_t T, int64_t U, int64_t KSC, int64_t MR, bool gated, int64_t e_base);
void norm(torch::Tensor ypart, int64_t KS, int64_t rows, torch::Tensor route_pos, torch::Tensor topk_w,
          torch::Tensor pnw, torch::Tensor out, double eps);
void set_ia(torch::Tensor ids, torch::Tensor route_pos, torch::Tensor meta, torch::Tensor sorted_route, int64_t ls, int64_t NL);
void clear_ia();
void set_pdl(bool v);
void set_pdlm(int64_t v);
void set_g1plain(bool v);
void set_r8(int64_t m);
void carve_all();
void set_fa(torch::Tensor ss, torch::Tensor pnw, torch::Tensor flags, int64_t need1, int64_t need2);
void clear_fa();
void norm2(torch::Tensor y, torch::Tensor ss, torch::Tensor route_pos, torch::Tensor topk_w, torch::Tensor out, double eps);
"""
_sib_ext = None
_FAST_SCALES = False
_NSCALE = True
def _sib_get_ext():
 global _sib_ext
 if _sib_ext is None:
  fast = _FAST_SCALES
  _sib_ext = load_inline(
   name="okc_dl_moe_h1_r8dR1030_pg2_l4c2cgk_d8_dln2_ls2" + ("_ns" if _NSCALE else "_fs" if fast else "_ex"), cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
   functions=["align", "gemm", "norm", "set_ia", "clear_ia", "set_fa", "clear_fa", "norm2", "set_pdl", "set_pdlm", "set_g1plain", "set_r8", "carve_all"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]
   + (["-DNSCALE"] if _NSCALE else ["-DFASTSCALE"] if fast else []),
   verbose=False)
 return _sib_ext
def _scales_fast_ok(sf):
 b = sf.view(torch.uint8)
 return bool(torch.all((b & 0x80) == 0) and torch.all(b != 0) and torch.all(b != 0x7F))
def _repack_codes(w, gated):
 R, KB = w.shape
 K = KB * 2
 codes = torch.stack((w & 0xF, w >> 4), -1).reshape(R, K).to(torch.int64)
 if gated:
  codes = codes.view(2, R // 16, 8, K).permute(1, 0, 2, 3)
 else:
  codes = codes.view(R // 16, 2, 8, K)
 RT = R // 16
 c = codes.reshape(RT, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6, 7).contiguous()
 word = torch.zeros(c.shape[:-3], dtype=torch.int64, device=w.device)
 def src(k, t):
  if k == 0:
   return t
  if k == 1:
   return (t - 10) % 32
  if k == 2:
   return (t - 13) % 32
  cs = [t - a for a in (2, 7, 12) if (t - a) in (0, 1, 3, 4, 16, 17, 19, 20)]
  assert len(cs) == 1
  return cs[0]
 for h in range(2):
  for jhi in range(2):
   P = h + 2 * jhi
   for jlo in range(2):
    cc = c[..., h, jhi, jlo]
    hb = 16 * jlo
    for i in range(3):
     word |= ((cc >> i) & 1) << src(P, 6 + i + hb)
    word |= ((cc >> 3) & 1) << src(P, 15 + hb)
 word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
 return word.view(RT, K // 64, 32, 4).contiguous()
def _norm_scales(sf):
 b = sf.view(torch.uint8).to(torch.int32)
 sign = (b >> 7) & 1
 E = (b >> 3) & 0xF
 M = b & 7
 p = torch.where(M >= 4, 2, torch.where(M >= 2, 1, 0))
 Ms = torch.where(M >= 4, (M - 4) * 2, torch.where(M >= 2, (M - 2) * 4, 0))
 Ep = torch.where(E > 0, E - 7, p - 9) + 10
 Mp = torch.where(E > 0, M, Ms)
 c = (Ep << 3) | Mp
 return c.to(torch.uint8), sign.bool()
def _scales_norm_ok(sf):
 b = sf.view(torch.uint8)
 zero = ((b & 0x7F) == 0).any().item()
 nan = ((b & 0x7F) == 0x7F).any().item()
 return not (zero or nan)
def _check_norm_table():
 b = torch.arange(256, dtype=torch.uint8)
 keep = ((b & 0x7F) != 0) & ((b & 0x7F) != 0x7F)
 sf = b.view(torch.float8_e4m3fn)
 c, sign = _norm_scales(sf.view(1, -1))
 got = ((c.to(torch.int32) << 4) + 0x7600).to(torch.int16).view(torch.bfloat16).float().view(-1)
 want = (sf.float().abs() * 2.0 ** 119).to(torch.bfloat16).float()
 assert torch.equal(got[keep], want[keep]), "normalized scale table mismatch"
 assert torch.equal(sign.view(-1), (b >> 7).bool()), "sign mismatch"
def _repack_scales(sf, gated):
 R, KG16 = sf.shape
 K = KG16 * 16
 s = sf.view(torch.uint8)
 if _NSCALE:
  s, _ = _norm_scales(sf)
 if gated:
  s = s.view(2, R // 16, 8, KG16).permute(1, 0, 2, 3)
 else:
  s = s.view(R // 16, 2, 8, KG16)
 RT = R // 16
 s = s.reshape(RT, 2, 8, K // 256, 4, 4).permute(0, 3, 2, 5, 4, 1).contiguous()
 return s.view(RT, K // 256, 32, 8)
def _fold_sign(w, sf):
 _, sign = _norm_scales(sf)
 m = sign.to(torch.uint8).repeat_interleave(8, dim=1) * 0x88
 return w ^ m
def _sib_prepare(weights):
 dev = weights["w13"].device
 global _NSCALE, _sib_ext
 ns = _scales_norm_ok(weights["w13_sf"]) and _scales_norm_ok(weights["w2_sf"])
 if ns:
  _check_norm_table()
 if ns != _NSCALE:
  _NSCALE, _sib_ext = ns, None
 w13p, s13p, w2p, s2p = [], [], [], []
 for e in range(weights["w13"].shape[0]):
  w13 = _fold_sign(weights["w13"][e], weights["w13_sf"][e]) if _NSCALE else weights["w13"][e]
  w2 = _fold_sign(weights["w2"][e], weights["w2_sf"][e]) if _NSCALE else weights["w2"][e]
  w13p.append(_repack_codes(w13, True))
  s13p.append(_repack_scales(weights["w13_sf"][e], True))
  w2p.append(_repack_codes(w2, False))
  s2p.append(_repack_scales(weights["w2_sf"][e], False))
 st = {
  "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
  "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
  "gs13": weights["w13_gs"].float().contiguous(),
  "gs2": weights["w2_gs"].float().contiguous(),
  "pnw": weights["post_norm_w"].contiguous(),
  }
 del w13p, s13p, w2p, s2p
 global _FAST_SCALES
 fast = (not _NSCALE) and _scales_fast_ok(weights["w13_sf"]) and _scales_fast_ok(weights["w2_sf"])
 if fast != _FAST_SCALES:
  _FAST_SCALES, _sib_ext = fast, None
 _sib_get_ext().carve_all()
 if _DM_VB and _VB_ON and _NSCALE:
  _vb_get_ext5()
  st["vbA"] = _vb_stages(*_px16_pack(weights), 32) if _VL.get("VL_PX16", 0) else _vb_stages(st["w13"], st["s13"], 32)
  st["vbB"] = _vb_stages(st["w2"], st["s2"], 16)
  a5, badA = _zd5_pack(st["vbA"]); b5, badB = _zd5_pack(st["vbB"])
  st["vb5"] = not bool((badA | badB).any())
  st["vbA8"], st["vbB8"] = st["vbA"], st["vbB"]
  if st["vb5"]:
   st["vbA"], st["vbB"] = a5, b5
  _vb_get_ext()
  del a5, b5
  torch.cuda.empty_cache()
  print("[D5] vb scale-packed records: %s (bad experts %d)" % (st["vb5"], int((badA | badB).sum())), flush=True)
  st["vb_flags"] = torch.zeros(40960, dtype=torch.int32, device=dev)
  st["vb_dbg"] = torch.zeros(132 * 16 if _VB_DBG else 0, dtype=torch.int64, device=dev)
  st["vb_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
  if _VL.get("VL_XPRE"):
   st["vb_xa"] = torch.zeros((32 * 6 * 64 * 16 * 256,), dtype=torch.bfloat16, device=dev)
   st["vb_xslot"] = torch.full((384 * 8,), -1, dtype=torch.int32, device=dev)
   st["vb_xmap"] = torch.empty(0, dtype=torch.uint8, device=dev)
 if _DVM and _VM_ON and _NSCALE:
  global _vm_s6_on
  if _VM_S6:
   _s6_selftest(dev)
  a6 = _s6_pack(st["s13"]) if _VM_S6 else None
  b6 = _s6_pack(st["s2"]) if a6 is not None else None
  _vm_s6_on = a6 is not None and b6 is not None
  _vm_get_ext()
  if _vm_s6_on and _VM_S6M:
   st["vmA"] = _vm_units6(st["w13"], a6)
   st["vmB"] = _vm_units6(st["w2"], b6)
  else:
   st["vmA"] = _vm_units(st["w13"], st["s13"])
   st["vmB"] = _vm_units(st["w2"], st["s2"])
   if _vm_s6_on:
    st["vmA6"] = _vm_units6(st["w13"], a6)
    st["vmB6"] = _vm_units6(st["w2"], b6)
  st["vm_s6"] = _vm_s6_on
  del a6, b6
  st["vm_flags"] = torch.zeros(512, dtype=torch.int32, device=dev)
  st["vm_inter"] = torch.full((256, I), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
  st["vm_dbg"] = torch.zeros((132 * 8 + (132 * 64 * 3 if _VM_DBG == 2 else 0)) if _VM_DBG else 0, dtype=torch.int64, device=dev)
  st["vm_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
  st["vm_ctr"] = torch.zeros(4 + 2 * 256 + 8, dtype=torch.int32, device=dev)
 torch.cuda.synchronize()
 return st
def _vb_wgmma_src():
 out = []
 for n in range(1, 9):
  regs = ", ".join("%%%d" % i for i in range(4 * n))
  a = ", ".join("%%%d" % i for i in range(4 * n + 1, 4 * n + 5))
  cons = ", ".join('"+f"(d[%d][%d])' % (i // 4, i % 4) for i in range(4 * n))
  body = ""
  for nm, sd in (("mma0", 0), ("mma", 1)):
   asm = "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, %d, 1, 1, 0;" % (8 * n, regs, a, 4 * n, sd)
   body += ('  static __device__ __forceinline__ void %s(float (&d)[8][4], const uint32_t* a, uint64_t desc) {\n'
    '    asm volatile("%s" : %s : "l"(desc), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]));\n  }\n'
    % (nm, asm, cons))
  out.append("template <> struct WG<%d> {\n%s};\n" % (n, body))
 return "template <int NTT> struct WG;\n" + "".join(out)
_VB_SRC = r'''
#include <torch/extension.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef VB_NX
#define VB_NX 3
#endif
#ifndef VB_DBG
#define VB_DBG 0
#endif
#ifndef VL_XPRE
#define VL_XPRE 0
#endif
#ifndef VL_ZD5
#define VL_ZD5 0
#endif
#ifndef VL_W1
#define VL_W1 0
#endif
#ifndef VB_PDL
#define VB_PDL 0
#endif
#ifndef VB_SK
#define VB_SK 1
#endif
#ifndef VB_WDLY
#define VB_WDLY 0
#endif
#ifndef VB_DREL
#define VB_DREL 2
#endif
#ifndef VB_REORD
#define VB_REORD 1
#endif
#ifndef VB_WREL6
#define VB_WREL6 0
#endif
#ifndef VB_BORD
#define VB_BORD 0
#endif
#ifndef VB_ARR1
#define VB_ARR1 1
#endif
#ifndef VB_XW
#define VB_XW 1
#endif
#ifndef VB_EBAR
#define VB_EBAR 0
#endif
#ifndef VB_L2H
#define VB_L2H 0
#endif
#ifndef VB_WREL3
#define VB_WREL3 0
#endif
#ifndef VB_HLW
#define VB_HLW 0
#endif
#ifndef VB_PXF
#define VB_PXF 1
#endif
#ifndef VL_XG
#define VL_XG 0
#endif
#ifndef VL_NK
#define VL_NK 0
#endif
#ifndef VL_NOPOLL
#define VL_NOPOLL 0
#endif
#ifndef VL_RT
#define VL_RT 0
#endif
#ifndef VL_PD
#define VL_PD 2
#endif
#ifndef VL_PDMAX
#define VL_PDMAX 2
#endif
#ifndef VL_GS1
#define VL_GS1 0
#endif
#ifndef VL_NCP
#define VL_NCP 0
#endif
#ifndef VL_ES
#define VL_ES 0
#endif
#ifndef VL_DBGB
#define VL_DBGB 1
#endif
#ifndef VL_EPF
#define VL_EPF 0
#endif
#ifndef VL_BXA
#define VL_BXA 0
#endif
#ifndef VL_EPD
#define VL_EPD 0
#endif
#ifndef VL_EFX
#define VL_EFX 1
#endif
#ifndef VL_PSTUB
#define VL_PSTUB 0
#endif
#ifndef VL_PX16
#define VL_PX16 0
#endif
#ifndef VL_AADR
#define VL_AADR 0
#endif
#ifndef VL_BADR
#define VL_BADR 0
#endif
#ifndef VL_W0D
#define VL_W0D 0
#endif
#ifndef VL_SILT
#define VL_SILT 0
#endif
#ifndef VL_FZR
#define VL_FZR 0
#endif
#ifndef VL_EPX
#define VL_EPX 0
#endif
#ifndef VL_YB
#define VL_YB 0
#endif
#ifndef VL_FN
#define VL_FN 0
#endif
#ifndef VL_NFS
#define VL_NFS 0
#endif
#ifndef VL_LRI
#define VL_LRI 0
#endif
#ifndef VL_RTS
#define VL_RTS 0
#endif
#ifndef VL_STG
#define VL_STG 0
#endif
#ifndef VL_DQ4
#define VL_DQ4 0
#endif
#ifndef VL_DQ2
#define VL_DQ2 0
#endif
#ifndef VL_NC
#define VL_NC 0
#endif
#if VL_NK && !VL_XG
#error "VL_NK needs VL_XG (the consumer gather writes the permuted layout)"
#endif
#if VL_XG && !VB_XW
#error "VL_XG needs VB_XW"
#endif
#if VL_GS1 && (!VB_ARR1 || VB_WREL6 || VB_WREL3 || VB_DREL == 1 || VL_NC)
#error "VL_GS1: default slot-release knobs only"
#endif
#if VL_ES && (!VL_RT || VL_XG || VL_NK || !VB_XW || VB_HLW || VB_RG)
#error "VL_ES needs VL_RT, VB_XW, no XG / NK / HLW / RG"
#endif
#if VL_XPRE && (!VB_XW || VL_XG || VL_ES || VL_NK || VB_BORD)
#error "VL_XPRE: XW x producer, no XG / ES / NK / BORD"
#endif
#if VL_PD != 2 || VL_GS1
#error "Round 6 eight-MMA commit schedule requires VL_PD=2 and VL_GS1=0"
#endif
#if !(VL_YB && VL_FDN == 3)
#error "XZ: the last-claimer flag zeroing is written for the YB + FDN 3 finalize"
#endif
#define VL_SCN 1
#if VL_SCN && !VL_XPRE
#error "VL_SCN needs the XPRE router counts"
#endif
#ifndef VL_FXU
#define VL_FXU 0
#endif
namespace vb {
#ifndef VB_RG
#define VB_RG 1
#endif
constexpr int NWG = 4, NCW = 16, NT = NCW * 32, NTL = NT + (VB_RG ? 128 : 64) + (VB_HLW ? 32 : 0) + (VL_ES ? 64 : 0);
constexpr int NS = 3, NX = VB_NX, NTM = 8;
constexpr int SB = 36864, XS = 32768, FT = 64;
constexpr int SBR = VL_ZD5 ? 35584 : SB;
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 128;
constexpr int SPA = 512, SPB = 256;
constexpr int F_XR = 0, F_DA = JMAX, F_DB = F_DA + JMAX * 16, F_FX = F_DB + JMAX, F_EX = F_FX + 2 * JMAX * 32 * 4;
constexpr int F_SC = F_EX + 32;
constexpr int F_ZERO = F_FX;
constexpr int FIXW = NTM * 512;

struct P {
	const unsigned char* wA; const unsigned char* wB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
	const __nv_bfloat16* x; const int* ids; const float* tw;
	__nv_bfloat16* xA; __nv_bfloat16* xB; float* y; float* fix; float* ssp;
	__nv_bfloat16* out; int* flags; unsigned long long* dbg;
	int M, ls, nl; float eps;
	const int* xslot;
	const unsigned char* xmap;
};
struct Sm {
	uint64_t wf[NS], we[NS], xf[NX], xe[NX], gd, hf[NWG], he[NWG];
	int hq[NWG], hn[NWG];
	int rq[NWG][64], rc[NWG];
	int ab[136], abB[136], bpj[8], bkey[8][16];
	signed char bperm[8][16];
	uint64_t bpr;
	int wc[NCW][32];
	int jE[JMAX], jS[JMAX], jC[JMAX], jrow[JMAX + 1], ex0[33], jf0[33];
	uint32_t cp[2][JMAX + 1];
	int nJ, last, rg[4], sb0, dseg, lsg[4];
	short ent[EMAX], pos[EMAX];
	float fr[NWG][4][8];
#if VL_FDN
	int fi[NWG];
#endif
};
extern __shared__ __align__(1024) unsigned char vbsm[];

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 ldcg4(const void* p) {
	uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ float4 ldcgf4(const float* p) {
	float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void mb_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(n)); }
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t par) {
	asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}


__device__ __forceinline__ bool vb_elect_l0() {
	uint32_t p;
	asm volatile("{ .reg .pred P; elect.sync _|P, 1; selp.u32 %0, 1, 0, P; }" : "=r"(p));
	return p != 0u;
}
__device__ __forceinline__ void bulk(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void tma3x(unsigned char* dst, const unsigned char* map, int rh, int st, uint32_t bytes, uint64_t* bar) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
	asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
							 :: "r"(su32(dst)), "l"(map), "r"(0), "r"(0), "r"(0), "r"(rh), "r"(st), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_w(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {
#if VB_L2H
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
	bulk(dst, src, bytes, bar);
#endif
}
__device__ __forceinline__ uint32_t xoff_fast(int npad, int ub, int q, int g, int t4) {
	const int G = (ub & 1) * 2 + (q >> 3), t = (q & 7) >> 1, i = (q & 1) * 2 + ((g >> 2) & 1), half = (g >> 1) & 1;
	const int kk = 2 * (4 * G + i) + half;
	return (uint32_t)(ub >> 1) * (uint32_t)npad * 512u + (uint32_t)((kk * 8 + 2 * t4 + (g & 1)) * 16 + 4 * t);
}
__device__ __forceinline__ void stk_v4(void* a, const uint32_t (&w)[4]) {
#if VB_L2H
	asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(a), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "l"(0x14F0000000000000ull) : "memory");
#else
	*reinterpret_cast<uint4*>(a) = make_uint4(w[0], w[1], w[2], w[3]);
#endif
}
__device__ __forceinline__ float tanh_ap(float x) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x)); return t; }
__device__ __forceinline__ void ldpz2(float2& v, const float* a, unsigned on) {
	asm volatile("{ .reg .pred q; setp.ne.b32 q, %3, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; @q ld.global.cg.v2.f32 {%0, %1}, [%2]; }"
							 : "=f"(v.x), "=f"(v.y) : "l"(a), "r"(on) : "memory");
}
__device__ __forceinline__ void ldpz4u(uint4& v, const void* a, unsigned on) {
	asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0; @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4]; }"
							 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a), "r"(on) : "memory");
}
__device__ __forceinline__ void stk_bf16x2(void* a, float lo, float hi) {
	const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
#if VB_L2H
	asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(*reinterpret_cast<const uint32_t*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
	*reinterpret_cast<__nv_bfloat162*>(a) = v;
#endif
}
__device__ __forceinline__ void stk_bf16(void* a, __nv_bfloat16 v) {
#if VB_L2H
	asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
	*reinterpret_cast<__nv_bfloat16*>(a) = v;
#endif
}
__device__ __forceinline__ void stk_f32(float* a, float v) {
#if VB_L2H
	asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
#else
	*a = v;
#endif
}
__device__ __forceinline__ void stp_f32(float* a, float v, bool pr) {
#if VB_L2H
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q st.global.L2::cache_hint.b32 [%0], %1, %3;\n}\n" :: "l"(a), "f"(v), "r"((int)pr), "l"(0x14F0000000000000ull) : "memory");
#else
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q st.global.b32 [%0], %1;\n}\n" :: "l"(a), "f"(v), "r"((int)pr) : "memory");
#endif
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#if VL_W0D
__device__ __noinline__ void w0d_spin() { const unsigned long long t0 = gtime(); while (gtime() - t0 < (unsigned long long)VL_W0D) { } }
#endif
#define BDBG(k) do { if (VB_DBG && p.dbg) p.dbg[blockIdx.x * 16 + (k)] = gtime(); } while (0)
#define XDBG(k) do { if (VB_DBG == 1 && p.dbg) p.dbg[gridDim.x * 16 + blockIdx.x * 8 + (k)] = gtime(); } while (0)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint64_t xdesc_sw(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(4096 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t xdesc(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ uint32_t hm2(uint32_t x, __nv_bfloat162 b) {
	__nv_bfloat162 r = __hmul2_rn(*reinterpret_cast<__nv_bfloat162*>(&x), b); return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dq(uint32_t w, uint32_t sw, uint32_t* a, int HI) {
	const uint32_t sg = __byte_perm(sw, 0, HI ? 0x4342 : 0x4140) * 16u + 0x76007600u;
	const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
	const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
	const uint32_t Pm = 0x81C081C0u;
	a[0] = hm2(w & Pm, lo);
	a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
	a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
	a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
template <int HI>
__device__ __forceinline__ void dqs(uint32_t w, uint32_t sw, uint32_t* a) {
	const uint32_t sg = __byte_perm(sw, 0, HI ? 0x4342 : 0x4140) * 16u + 0x76007600u;
	const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
	const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
	const uint32_t Pm = 0x81C081C0u;
	a[0] = hm2(w & Pm, lo);
	a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
	a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
	a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
#if VL_DQ2 && VL_ZD5
__device__ __forceinline__ uint32_t dq2_zd5_sg(int kg, uint32_t scA, uint32_t scC, const unsigned char* slot, uint32_t oB, uint32_t sh3) {
	uint32_t sg;
	if (kg == 0) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
	else if (kg == 1) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x03E003E0;\n mad.hi.u32 %0, t, 0x80000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
	else if (kg == 2) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x7C007C00;\n mad.hi.u32 %0, t, 0x04000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
	else {
		const uint32_t scB = *reinterpret_cast<const uint32_t*>(slot + oB);
		asm("{\n .reg .b32 t;\n shr.b32 t, %1, %3;\n and.b32 t, t, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scB), "r"(scC), "r"(sh3));
	}
	return sg;
}
#endif
__device__ __forceinline__ void dqg(uint32_t w, uint32_t sg, uint32_t* a) {
	const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
	const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
	const uint32_t Pm = 0x81C081C0u;
	a[0] = hm2(w & Pm, lo);
	a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
	a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
	a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__WGMMA_STRUCTS__
__device__ __forceinline__ uint32_t scost(int pb, int cnt) {
	const int nt = (cnt + 7) >> 3;
	constexpr unsigned long long TA = 0xABA09A8F7F736E64ull, TB = 0xCEBFB0A192837364ull;
	return (uint32_t)(((pb ? TB : TA) >> (8 * (nt - 1))) & 255ull);
}
__device__ __forceinline__ uint32_t xoff(int npad, int n, int k) {
#if VL_NK
	return (uint32_t)(k >> 8) * npad * 512u + (uint32_t)((((n >> 3) * 32 + ((k & 255) >> 3)) * 8 + (n & 7)) * 16 + (k & 7) * 2);
#endif
	const int st = k >> 8, cc = k & 255, G = cc >> 6, r = cc & 63, t = r >> 4, rem = r & 15;
	const int i = rem >> 2, half = (rem >> 1) & 1, e = rem & 1;
	const int kk = 2 * (4 * G + i) + half, v = 2 * t + e;
	return (uint32_t)st * npad * 512u + (uint32_t)((((n >> 3) * 32 + kk) * 8 + (n & 7)) * 16 + v * 2);
}
__device__ __forceinline__ int stage_at(const Sm& S, int pb, uint32_t x) {
	if (S.nJ == 0) return 0;
	const uint32_t* cp = S.cp[pb];
	int lo = 0, hi = S.nJ;
	while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (cp[mid] <= x) lo = mid; else hi = mid; }
	return lo * (pb ? SPB : SPA) + (int)((x - cp[lo]) / scost(pb, S.jC[lo]));
}
__device__ __forceinline__ void range_of(const Sm& S, int pb, int c, int G, int& g0, int& g1) {
	const int spj = pb ? SPB : SPA, n = S.nJ * spj;
#if VB_SK
	const uint32_t tot = S.cp[pb][S.nJ];
	g0 = c == 0 ? 0 : stage_at(S, pb, (uint32_t)(((unsigned long long)tot * c) / G));
	g1 = c == G - 1 ? n : stage_at(S, pb, (uint32_t)(((unsigned long long)tot * (c + 1)) / G));
#else
	const int nu = n >> 4;
	auto ub = [&](int cc) {
		const uint32_t tot = S.cp[pb][S.nJ];
		const uint32_t xm = (uint32_t)(((unsigned long long)tot * cc) / G);
		int lo = 0, hi = nu;
		while (lo < hi) {
			const int mid = (lo + hi) >> 1, j = mid / (spj >> 4);
			const uint32_t m = S.cp[pb][j] + (uint32_t)((mid - j * (spj >> 4)) * 16 + 8) * scost(pb, S.jC[j]);
			if (m < xm) lo = mid + 1; else hi = mid;
		}
		return lo;
  };
	g0 = (c == 0 ? 0 : ub(c)) * 16;
	g1 = (c == G - 1 ? nu : ub(c + 1)) * 16;
#endif
	if (g1 < g0) g1 = g0;
}

__device__ __forceinline__ void range32(const Sm& S, int pb, int k, int G, int& a0, int& a1) {
	const uint32_t tot = S.cp[pb][S.nJ];
	const int n = S.nJ * (pb ? SPB : SPA);
	a0 = k == 0 ? 0 : stage_at(S, pb, (tot * (uint32_t)k) / (uint32_t)G);
	a1 = k == G - 1 ? n : stage_at(S, pb, (tot * (uint32_t)(k + 1)) / (uint32_t)G);
	if (a1 < a0) a1 = a0;
}
__device__ __forceinline__ void flush_pend(const P& p, int& pend, int wg, int wt) {
	if (pend < 0) return;
	const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
	asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
	if (wt == 0) red_rel(p.flags + pend, 1);
	if (VB_DBG && p.dbg && threadIdx.x == 0) {
		__syncwarp(1u);
		p.dbg[blockIdx.x * 16 + 8] += gtime() - t0;
		p.dbg[blockIdx.x * 16 + 9] += 1;
	}
	pend = -1;
}
__device__ __forceinline__ int split_pt(int pb, int g0, int g1) {
	const int ue = ((g1 - 1) >> 4) << 4;
	return (VB_REORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ int ord_at(int g0, int g1, int sp, int i) { return (i < g1 - sp) ? sp + i : g0 + (i - (g1 - sp)); }
__device__ __forceinline__ void mb_wait_s(uint64_t* b, uint32_t par) {
	asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void hrel(Sm& S, int idx, int wg, int wt) {
	if (VB_EBAR) asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
	if (wt == 0) {
		const int n = S.hn[wg];
		if (n > 0) mb_wait(&S.he[wg], (uint32_t)((n - 1) & 1));
		S.hq[wg] = idx; S.hn[wg] = n + 1;
	}
	mb_arrive(&S.hf[wg]);
}
__device__ __forceinline__ void hput(Sm& S, int idx, int wg) {
	const int n = S.hn[wg];
	if (n > 0) mb_wait(&S.he[wg], (uint32_t)((n - 1) & 1));
	S.hq[wg] = idx; S.hn[wg] = n + 1;
	mb_arrive(&S.hf[wg]);
}
__device__ __forceinline__ void st_rel_cta(int* a, int v) { asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(a)), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acq_cta(const int* a) { int v; asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(su32(a)) : "memory"); return v; }
__device__ __forceinline__ void relx(const P& p, Sm& S, int idx, int wg) {
	if (VB_DREL == 3) { hput(S, idx, wg); return; }
	if (VL_LRI && S.lsg[wg]) { red_rel(p.flags + idx, 1); return; }
	if (VB_DREL == 4) {
		const int n = S.rc[wg];
		if (n < 64) { S.rq[wg][n] = idx; st_rel_cta(&S.rc[wg], n + 1); return; }
	}
	red_rel(p.flags + idx, 1);
}
__device__ __forceinline__ uint32_t acost(const Sm& S, int gs) {
	if (gs >= S.nJ * SPA) return S.cp[0][S.nJ];
	const int j = gs >> 9;
	return S.cp[0][j] + (uint32_t)(gs & 511) * scost(0, S.jC[j]);
}
__device__ __forceinline__ uint32_t adone(const Sm& S, int j, int a, int G) {
	const int us = j * SPA + a * 16;
	int lo = 0, hi = G;
	while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.ab[mid] <= us) lo = mid; else hi = mid; }
	const int end = min(us + 16, S.ab[lo + 1]);
	return acost(S, end) - acost(S, S.ab[lo]);
}
__device__ __forceinline__ int bcut(const Sm& S, int gu, int G) {
	const int lo0 = gu * 16;
	int lo = 0, hi = G;
	while (lo < hi) { const int mid = (lo + hi) >> 1; if (S.abB[mid] <= lo0) lo = mid + 1; else hi = mid; }
	return (lo < G && S.abB[lo] < lo0 + 16) ? (S.abB[lo] & 15) : 0;
}
__device__ __forceinline__ int bp_st(const Sm& S, int j, int pos, int gu = -1) {
	if (VB_BORD == 2 && gu >= 0) pos = (pos - bcut(S, gu, gridDim.x)) & 15;
#pragma unroll
	for (int k = 0; k < 8; ++k) if (S.bpj[k] == j) return S.bperm[k][pos];
	return pos;
}
__device__ __forceinline__ void slot_free(uint64_t* b) {
	if (!VB_ARR1 || (threadIdx.x & 31) == 0) mb_arrive(b);
}
#if VL_DQ4 == 3
#if !VL_DQ2
#error "VL_DQ4 address carry requires the VL_DQ2 consumer schedule"
#endif

__device__ __forceinline__ void dq4_slot_free(uint32_t addr) {
	if (!VB_ARR1 || (threadIdx.x & 31) == 0)
		asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
}
#endif
template <int NTT, bool PB>
__device__ __forceinline__ void seg(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int j, int ub, int s0,
																		int s1, int& seq, int& pend) {
	const int c = blockIdx.x, G = gridDim.x;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3, wt = tid & 127;
	const int g = lane >> 2, t4 = lane & 3;
	float d[NTM][4];
	constexpr int NCX = (VL_NCP == 0 || (VL_NCP == 1 && !PB) || (VL_NCP == 2 && PB)) ? VL_NC : 0;
	constexpr int PD = (NTT <= VL_PDMAX) ? VL_PD : 2;
	constexpr int GP = 4;
	uint32_t af[GP * PD][2][4];
#if VL_GS1
	uint32_t a1[4][4];
#endif
#if VL_DQ4 == 3
	uint32_t xprev_addr = 0;
#else
	int xprev = -1;
#endif
	const uint32_t xr0 = su32(xring);
	constexpr bool XSW = VL_XPRE == 3 && !PB;
	const uint64_t xd0 = XSW ? xdesc_sw(xr0) : xdesc(xr0);
	const unsigned char* wb0 = wring + (wg * 4 + wp) * 2048 + lane * 16;
#if VL_ZD5
#if VB_WREL3
#error "VL_ZD5 reads the kgroup-3 scale word at kgroup 3: needs the weight slot held past it"
#endif

	const uint32_t oA = 32768u + (uint32_t)(wg * 4 + wp) * 172u + (uint32_t)lane * 4u, oB = 32768u + (uint32_t)(wg * 4 + wp) * 172u + 128u + (uint32_t)(lane / 3) * 4u,
								 oQ = 32768u + 16u * 172u + (uint32_t)(wg * 4 + wp) * 4u;
	const uint32_t sh3 = 5u * (uint32_t)(lane % 3);
#else
	const unsigned char* sc0 = wring + 32768 + (wg * 4 + wp) * 256 + (VL_NK ? g * 32 : lane * 8);
#endif
	auto stage = [&](auto first) {
		constexpr bool FIRST = decltype(first)::value;
		const int ws = (unsigned)seq % NS, xs = (unsigned)seq % NX;
#if VB_DBG == 2
		const unsigned long long tq0 = gtime();
		mb_wait(S.wf + ws, ((unsigned)seq / NS) & 1u);
		const unsigned long long tq1 = gtime();
		mb_wait(S.xf + xs, ((unsigned)seq / NX) & 1u);
		if (tid == 0 && p.dbg) {
			p.dbg[gridDim.x * 16 + blockIdx.x * 8 + (PB ? 2 : 0)] += tq1 - tq0;
			p.dbg[gridDim.x * 16 + blockIdx.x * 8 + (PB ? 3 : 1)] += gtime() - tq1;
		}
#else
		mb_wait(S.wf + ws, ((unsigned)seq / NS) & 1u);
#if !VL_DQ2
		mb_wait(S.xf + xs, ((unsigned)seq / NX) & 1u);
#endif
#endif
		if (VB_DBG && seq == 0 && tid == 0 && p.dbg) p.dbg[blockIdx.x * 16 + 7] = gtime();
		if (VB_DBG == 1 && VL_DBGB && PB && tid == 0 && p.dbg && seq == S.sb0) XDBG(3);
		const unsigned char* wb = wb0 + ws * SB;
#if VL_NK
		uint2 scn = *reinterpret_cast<const uint2*>(sc0 + ws * SB);
#elif VL_ZD5
#if VL_DQ4 == 3

		const uint32_t wlane = (wg * 4 + wp) * 2048 + lane * 16;
		const uint32_t scA = *reinterpret_cast<const uint32_t*>(wb + (oA - wlane));
		const uint32_t scC = *reinterpret_cast<const uint32_t*>(wb + (oQ - wlane));
#else
		const uint32_t scA = *reinterpret_cast<const uint32_t*>(wring + ws * SB + oA);
		const uint32_t scC = *reinterpret_cast<const uint32_t*>(wring + ws * SB + oQ);
#endif
#else
		const uint2 sc = *reinterpret_cast<const uint2*>(sc0 + ws * SB);
#endif
		uint64_t xd = xd0 + (uint32_t)(xs * (XS >> 4));
#if VL_DQ2

		static_assert(!VL_GS1 && !VL_NK && VB_ARR1 && !VB_WREL6 && !VB_WREL3, "VL_DQ2: default stage path only");
		static_assert(NCX == 0 && PD == 2 && VB_DBG == 0, "VL_DQ2: PD=2, no NC variants or debug timing");
		uint4 cw = *reinterpret_cast<const uint4*>(wb), cwn = *reinterpret_cast<const uint4*>(wb + 512);
#if VL_ZD5
		uint32_t sx = dq2_zd5_sg(0, scA, scC, wring + ws * SB, oB, sh3);
#else
		uint32_t sx = sc.x;
#endif
		auto dequant = [&](int gi) {
			const int kg = gi >> 1, h = gi & 1;
			if (h == 0 && kg != 0) {
				cw = cwn;
				if (kg < 3) cwn = *reinterpret_cast<const uint4*>(wb + (kg + 1) * 512);
#if VL_ZD5
#if VL_DQ4 == 3
				sx = dq2_zd5_sg(kg, scA, scC, wb, oB - wlane, sh3);
#else
				sx = dq2_zd5_sg(kg, scA, scC, wring + ws * SB, oB, sh3);
#endif
#else
				sx = (kg < 2) ? sc.x : sc.y;
#endif
			}
#if VL_ZD5
			dqg(h ? cw.z : cw.x, sx, af[gi][0]);
			dqg(h ? cw.w : cw.y, sx, af[gi][1]);
#else
			dq(h ? cw.z : cw.x, sx, af[gi][0], kg & 1);
			dq(h ? cw.w : cw.y, sx, af[gi][1], kg & 1);
#endif
			if (gi == 6) slot_free(S.we + ws);
		};
		dequant(0);
		dequant(1);
		mb_wait(S.xf + xs, ((unsigned)seq / NX) & 1u);
#pragma unroll
		for (int gi = 0; gi < 8; ++gi) {
			wg_fence();
#pragma unroll
			for (int jj = 0; jj < 2; ++jj) {
				const int s = 2 * gi + jj;
				if (FIRST && s == 0) WG<NTT>::mma0(d, af[0][0], xd);
				else WG<NTT>::mma(d, af[gi][jj], xd + (uint32_t)(XSW ? (s >> 2) * 64 + (s & 3) * 2 : 16 * s));
			}
			if ((gi + 1) % GP == 0) { wg_commit(); wg_wait<PD - 1>(); }
			if (gi == GP - 1 && !FIRST) {
#if VL_DQ4 == 3
				dq4_slot_free(xprev_addr);
#else
				slot_free(S.xe + xprev);
				xprev = -1;
#endif
			}
			if (VB_DREL == 1 && FIRST && gi == 3) flush_pend(p, pend, wg, wt);
			if (gi == 3) {

				dequant(4);
				dequant(5);
			} else if (gi % GP < 2) {
				dequant(gi + 2);
			}
		}
#else
		uint4 cwn = *reinterpret_cast<const uint4*>(wb);
#pragma unroll
		for (int kg = 0; kg < 4; ++kg) {
			const uint4 cw = cwn;
			if (kg < 3) cwn = *reinterpret_cast<const uint4*>(wb + (kg + 1) * 512);
			else if (VB_WREL3) slot_free(S.we + ws);
#if VL_NK
			const uint2 scv = scn;
			if (kg < 3) scn = *reinterpret_cast<const uint2*>(sc0 + ws * SB + (kg + 1) * 8);
#elif VL_ZD5
			uint32_t sg;
			if (kg == 0) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
			else if (kg == 1) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x03E003E0;\n mad.hi.u32 %0, t, 0x80000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
			else if (kg == 2) asm("{\n .reg .b32 t;\n and.b32 t, %1, 0x7C007C00;\n mad.hi.u32 %0, t, 0x04000000, %2;\n}" : "=r"(sg) : "r"(scA), "r"(scC));
			else {
				const uint32_t scB = *reinterpret_cast<const uint32_t*>(wring + ws * SB + oB);
				asm("{\n .reg .b32 t;\n shr.b32 t, %1, %3;\n and.b32 t, t, 0x001F001F;\n mad.lo.u32 %0, t, 16, %2;\n}" : "=r"(sg) : "r"(scB), "r"(scC), "r"(sh3));
			}
#else
			const uint32_t sw = (kg < 2) ? sc.x : sc.y;
#endif
#if VL_GS1
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int s = 4 * kg + i;
				const uint32_t w = i == 0 ? cw.x : i == 1 ? cw.y : i == 2 ? cw.z : cw.w;
#if VL_NK
				if (i & 1) dqs<1>(w, (i >> 1) ? scv.y : scv.x, a1[s & 3]); else dqs<0>(w, (i >> 1) ? scv.y : scv.x, a1[s & 3]);
#elif VL_ZD5
				dqg(w, sg, a1[s & 3]);
#else
				dq(w, sw, a1[s & 3], kg & 1);
#endif
				wg_fence();
				if (FIRST && s == 0) WG<NTT>::mma0(d, a1[0], xd);
				else WG<NTT>::mma(d, a1[s & 3], xd + (uint32_t)(XSW ? (s >> 2) * 64 + (s & 3) * 2 : 16 * s));
				if (s == 15) slot_free(S.we + ws);
				wg_commit();
				wg_wait<3>();
				if (s == 2 && xprev >= 0) {
					slot_free(S.xe + xprev);
					xprev = -1;
				}
			}
#else
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int gi = 2 * kg + h;
				if (NCX == 2) {
					const uint32_t w0 = h ? cw.z : cw.x, w1 = h ? cw.w : cw.y;
					af[gi % (GP * PD)][0][0] = w0; af[gi % (GP * PD)][0][1] = w0; af[gi % (GP * PD)][0][2] = w0; af[gi % (GP * PD)][0][3] = w0;
					af[gi % (GP * PD)][1][0] = w1; af[gi % (GP * PD)][1][1] = w1; af[gi % (GP * PD)][1][2] = w1; af[gi % (GP * PD)][1][3] = w1;
				} else if (NCX != 1) {
#if VL_NK
					dqs<0>(h ? cw.z : cw.x, h ? scv.y : scv.x, af[gi % (GP * PD)][0]);
					dqs<1>(h ? cw.w : cw.y, h ? scv.y : scv.x, af[gi % (GP * PD)][1]);
#elif VL_ZD5
					dqg(h ? cw.z : cw.x, sg, af[gi % (GP * PD)][0]);
					dqg(h ? cw.w : cw.y, sg, af[gi % (GP * PD)][1]);
#else
					dq(h ? cw.z : cw.x, sw, af[gi % (GP * PD)][0], kg & 1);
					dq(h ? cw.w : cw.y, sw, af[gi % (GP * PD)][1], kg & 1);
#endif
				}
				if (!VB_WREL6 && !VB_ARR1 && gi == 7) slot_free(S.we + ws);
				wg_fence();
#pragma unroll
				for (int jj = 0; jj < 2; ++jj) {
					const int s = 2 * gi + jj;
					if (NCX == 3) { asm volatile("" :: "r"(af[gi % (GP * PD)][jj][0]), "r"(af[gi % (GP * PD)][jj][1]), "r"(af[gi % (GP * PD)][jj][2]), "r"(af[gi % (GP * PD)][jj][3])); }
					if (NCX == 1 || NCX == 3) { if (FIRST && s == 0) { _Pragma("unroll") for (int q = 0; q < NTM * 4; ++q) d[q >> 2][q & 3] = 0.f; } }
					else if (FIRST && s == 0) WG<NTT>::mma0(d, af[0][0], xd);
					else WG<NTT>::mma(d, af[gi % (GP * PD)][jj], xd + (uint32_t)(XSW ? (s >> 2) * 64 + (s & 3) * 2 : 16 * s));
				}
				if ((VB_WREL6 && gi == 6) || (VB_ARR1 && !VB_WREL6 && !VB_WREL3 && gi == 7)) slot_free(S.we + ws);
				if ((gi + 1) % GP == 0) { wg_commit(); wg_wait<PD - 1>(); }
				if (gi == GP - 1 && !FIRST) {
					slot_free(S.xe + xprev);
					xprev = -1;
				}
				if (VB_DREL == 1 && FIRST && gi == 3) flush_pend(p, pend, wg, wt);
			}
#endif
		}
#endif
#if VL_DQ4 == 3
		xprev_addr = su32(S.xe + xs);
#else
		xprev = xs;
#endif
		++seq;
  };
#if VL_EPF == 1
	float ew0, ew8;
	{
		const int e_ = p.ls + S.jE[j], n0_ = (ub * 16 + wg * 4 + wp) * 16 + g;
		if (PB) {
			const float gs_ = __ldg(p.gsB + e_) * 128.0f;
			ew0 = (1.f + __bfloat162float(p.pnw[n0_])) * gs_; ew8 = (1.f + __bfloat162float(p.pnw[n0_ + 8])) * gs_;
		} else {
			ew0 = __ldg(p.gsA + e_) * 128.0f; ew8 = 0.f;
		}
	}
#endif
	const int seqe = seq + (s1 - s0);
#if VB_DBG == 3
	const int dk = S.dseg;
	if (tid == 0 && p.dbg && dk < 15) p.dbg[gridDim.x * 16 + blockIdx.x * 64 + 4 * dk] = gtime();
#endif
	stage(std::true_type{});
#pragma unroll 1
	while (seq < seqe) stage(std::false_type{});
	wg_wait<0>();
#if VB_DBG == 3
	if (tid == 0 && p.dbg && dk < 15) { p.dbg[gridDim.x * 16 + blockIdx.x * 64 + 4 * dk + 1] = gtime(); p.dbg[gridDim.x * 16 + blockIdx.x * 64 + 4 * dk + 3] = (PB << 16) | (NTT << 8) | (s1 - s0); }
#endif
#if VL_DQ4 == 3
	dq4_slot_free(xprev_addr);
#else
	slot_free(S.xe + xprev);
#endif
	const int u = j * (PB ? 16 : 32) + ub;
	const int bar = 2 + wg;
	if (s0 > 0 || s1 < 16) {
		constexpr bool UP = PB || !VB_REORD;
		if (UP ? (s0 > 0) : (s1 < 16)) {
			float* fb = p.fix + ((size_t)((PB ? G : 0) + c) * 4 + wg) * FIXW + wt * 4;
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
#if VB_DREL == 1 || VB_DREL == 2
			if (VB_DREL == 2) hrel(S, F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg, wg, wt);
			else pend = F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg;
#else
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			if (wt == 0) relx(p, S, F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg, wg);
#endif
			return;
		}
		int nsh;
		if (UP) {
			const uint32_t edge = S.cp[PB][j] + (uint32_t)((ub + 1) * 16) * scost(PB, S.jC[j]);
			const uint32_t tot = S.cp[PB][S.nJ];
			nsh = (int)((edge * (uint32_t)G - 1u) / tot) - c;
		} else {
			const uint32_t edge = S.cp[PB][j] + (uint32_t)(ub * 16 + 1) * scost(PB, S.jC[j]);
			const uint32_t tot = S.cp[PB][S.nJ];
			nsh = c - (int)((edge * (uint32_t)G - 1u) / tot);
		}
		if (wt == 0) { while (ld_acq(p.flags + F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg) < nsh) { } }
		asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
		const int k0 = UP ? c + 1 : c - nsh;
#if VL_FXU
#pragma unroll 1
#endif
		for (int k = k0; k < k0 + nsh; ++k) {
			const float* fb = p.fix + ((size_t)((PB ? G : 0) + k) * 4 + wg) * FIXW + wt * 4;
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) {
				const float4 v = ldcgf4(fb + nt * 512);
				d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
			}
		}
		if (wt == 0) p.flags[F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg] = 0;
	}
	const int cnt = S.jC[j], e = p.ls + S.jE[j], rt = ub * 16 + wg * 4 + wp;
	if (!PB) {
		const int npad = ((cnt + 7) >> 3) << 3, col = rt * 8 + g;
#if VL_EPF == 1
		const float gsc = ew0;
#elif VL_EPF == 2
		const float gsc = 1.0f;
#else
		const float gsc = __ldg(p.gsA + e) * 128.0f;
#endif
		unsigned char* xb = reinterpret_cast<unsigned char*>(p.xB) + (size_t)S.jrow[j] * 8192;
#if VL_AADR && !VL_NK && !VL_PX16
		xb += xoff_fast(npad, ub, wg * 4 + wp, g, t4);
#endif
#if VL_PX16 && !VL_NK
		{
			const int q = wg * 4 + wp, tq = (g >> 1) & 3;
			const bool od = (g & 1) != 0;
			const int kk = 2 * (4 * ((ub & 1) * 2 + (q >> 3)) + ((q >> 1) & 3)) + (q & 1);
			unsigned char* xq = xb + (size_t)(ub >> 1) * (size_t)npad * 512u + (uint32_t)((kk * 8 + 2 * t4 + (od ? 1 : 0)) * 16);
#pragma unroll
			for (int n4 = 0; n4 < NTT; n4 += 4) {
				uint32_t w[4];
#pragma unroll
				for (int jj = 0; jj < 4; ++jj) {
					const int nt = n4 + jj;
					if (nt < NTT) {
						float vv[2];
#pragma unroll
						for (int h = 0; h < 2; ++h) {
							const float gt = d[nt][h] * gsc, up = d[nt][2 + h] * gsc;
							const float sl = VL_SILT ? 0.5f * gt * (1.f + tanh_ap(0.5f * gt)) : (VL_EPX ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt)));
							vv[h] = sl * up;
						}
						const float rcv = __shfl_xor_sync(0xffffffffu, od ? vv[0] : vv[1], 4);
						const float lo = od ? rcv : vv[0], hi = od ? vv[1] : rcv;
						const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
						w[jj] = *reinterpret_cast<const uint32_t*>(&b2);
					} else {
						w[jj] = 0u;
					}
				}
#pragma unroll
				for (int r = 1; r <= 2; r <<= 1) {
#pragma unroll
					for (int a = 0; a < 4; ++a) {
						if (a & r) continue;
						const bool hl = (tq & r) != 0;
						const uint32_t snd = hl ? w[a] : w[a ^ r];
						const uint32_t got = __shfl_xor_sync(0xffffffffu, snd, r * 8);
						if (hl) w[a] = got; else w[a ^ r] = got;
					}
				}
				if (n4 + tq < NTT && VL_EPD != 1) stk_v4(xq + (size_t)(n4 + tq) * 4096, w);
			}
		}
		if (false)
#endif
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt) {
			float vv[2];
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const float gt = d[nt][h] * gsc, up = d[nt][2 + h] * gsc;
				const float sl = VL_SILT ? 0.5f * gt * (1.f + tanh_ap(0.5f * gt)) : (VL_EPX ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt)));
				vv[h] = sl * up;
			}
			const bool od = (g & 1) != 0;
			const float rcv = __shfl_xor_sync(0xffffffffu, od ? vv[0] : vv[1], 4);
			const float lo = od ? rcv : vv[0], hi = od ? vv[1] : rcv;
#if VL_AADR && !VL_NK
			if (VL_EPD != 1) stk_bf16x2(xb + nt * 4096, lo, hi);
#else
			if (VL_EPD != 1) stk_bf16x2(xb + xoff(npad, nt * 8 + 2 * t4 + (od ? 1 : 0), col & ~1), lo, hi);
#endif
		}
#if VB_DREL == 1 || VB_DREL == 2
#if VB_PXF
		asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
		if (VB_DREL == 2) hrel(S, F_DA + j * 16 + (ub >> 1), wg, wt);
		else pend = F_DA + j * 16 + (ub >> 1);
		if (false) {
#else
#if VB_PXF
		if (VL_EFX) asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
		asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
		if (wt == 0) {
#endif
			const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
			relx(p, S, F_DA + j * 16 + (ub >> 1), wg);
			if (VB_DBG && p.dbg && wg == 0) p.dbg[blockIdx.x * 16 + 8] += gtime() - t0;
		}
	} else {
		const int js = S.jS[j], n0 = rt * 16 + g;
#if VL_EPF == 1
		const float w0 = ew0, w8 = ew8;
#elif VL_EPF == 2
		const float w0 = 1.0f, w8 = 1.0f;
#else
		const float gsc = __ldg(p.gsB + e) * 128.0f;
		const float w0 = (1.f + __bfloat162float(p.pnw[n0])) * gsc, w8 = (1.f + __bfloat162float(p.pnw[n0 + 8])) * gsc;
#endif
#if VL_EPX
		{
			float yv[NTT][2][2], sv[NTT][2];
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					yv[nt][h][0] = d[nt][h] * w0; yv[nt][h][1] = d[nt][2 + h] * w8;
					sv[nt][h] = yv[nt][h][0] * yv[nt][h][0] + yv[nt][h][1] * yv[nt][h][1];
				}
#pragma unroll
			for (int o = 4; o <= 16; o <<= 1)
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
					for (int h = 0; h < 2; ++h) sv[nt][h] += __shfl_xor_sync(0xffffffffu, sv[nt][h], o);
#if VL_BADR
			float* yb = p.y + (size_t)(js + 2 * t4) * 4096 + n0;
			float* sb = p.ssp + (size_t)(js + 2 * t4) * 256 + rt;
			const int cl = cnt - 2 * t4;
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					const int m = nt * 8 + h;
					const bool ok = m < cl && VL_EPD != 1;
					stp_f32(yb + m * 4096, yv[nt][h][0], ok);
					stp_f32(yb + m * 4096 + 8, yv[nt][h][1], ok);
					stp_f32(sb + m * 256, sv[nt][h], ok && g == 0);
				}
#else
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					const int n = nt * 8 + 2 * t4 + h;
					const bool ok = n < cnt && VL_EPD != 1;
					float* yr = p.y + (size_t)(js + n) * 4096 + n0;
					stp_f32(yr, yv[nt][h][0], ok);
					stp_f32(yr + 8, yv[nt][h][1], ok);
					stp_f32(p.ssp + (size_t)(js + n) * 256 + rt, sv[nt][h], ok && g == 0);
				}
#endif
		}
		if (false)
#endif
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int n = nt * 8 + 2 * t4 + h;
				const float y0 = d[nt][h] * w0, y8 = d[nt][2 + h] * w8;
				float sq = y0 * y0 + y8 * y8;
				if (VL_EPD != 3) {
					sq += __shfl_xor_sync(0xffffffffu, sq, 4);
					sq += __shfl_xor_sync(0xffffffffu, sq, 8);
					sq += __shfl_xor_sync(0xffffffffu, sq, 16);
				}
				if (n < cnt && VL_EPD != 1) {
#if VL_YB
					stk_bf16(reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)(js + n) * 4096 + n0, __float2bfloat16_rn(y0));
					stk_bf16(reinterpret_cast<__nv_bfloat16*>(p.y) + (size_t)(js + n) * 4096 + n0 + 8, __float2bfloat16_rn(y8));
#else
					stk_f32(p.y + (size_t)(js + n) * 4096 + n0, y0);
					stk_f32(p.y + (size_t)(js + n) * 4096 + n0 + 8, y8);
#endif
					if (g == 0) stk_f32(p.ssp + (size_t)(js + n) * 256 + rt, sq);
				}
			}
#if VB_DREL == 1 || VB_DREL == 2
		if (VB_DREL == 2) hrel(S, F_DB + j, wg, wt);
		else pend = F_DB + j;
		if (false) {
#else
		asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
		if (wt == 0) {
#endif
			const unsigned long long t0 = VB_DBG ? gtime() : 0ull;
			relx(p, S, F_DB + j, wg);
			if (VB_DBG && p.dbg && wg == 0) p.dbg[blockIdx.x * 16 + 9] += gtime() - t0;
		}
	}
}

template <int GT, int U2 = 2>
__device__ __forceinline__ void gather_rows(const P& p, const Sm& S, int gt, int q0, int q1, int nJ) {
	const int n_it = (q1 - q0) * 256;
	for (int b0 = gt; b0 < n_it; b0 += U2 * GT) {
		uint2 v[U2][4];
		unsigned char* dst[U2];
		int kk0[U2], np[U2], rr[U2];
#pragma unroll
		for (int u2 = 0; u2 < U2; ++u2) {
			const int it = b0 + u2 * GT;
			dst[u2] = nullptr;
			if (it < n_it) {
				const int q = q0 + (it >> 8), G6 = (it >> 2) & 63, i = it & 3;
				int j = 0, hi = nJ;
				while (hi - j > 1) { const int mid = (j + hi) >> 1; if (S.jrow[mid] <= q) j = mid; else hi = mid; }
				const int r = q - S.jrow[j], cnt = S.jC[j];
				np[u2] = ((cnt + 7) >> 3) << 3; rr[u2] = r; kk0[u2] = G6 * 64 + 4 * i;
				dst[u2] = reinterpret_cast<unsigned char*>(p.xA) + (size_t)S.jrow[j] * 8192;
				if (r < cnt) {
					const uint2* src = reinterpret_cast<const uint2*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * 4096 + G6 * 64) + i;
#pragma unroll
					for (int tt = 0; tt < 4; ++tt) {
						uint2 w2; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(w2.x), "=r"(w2.y) : "l"(src + 4 * tt) : "memory");
						v[u2][tt] = w2;
					}
				} else {
#pragma unroll
					for (int tt = 0; tt < 4; ++tt) v[u2][tt] = make_uint2(0u, 0u);
				}
			}
		}
#pragma unroll
		for (int u2 = 0; u2 < U2; ++u2)
			if (dst[u2] != nullptr) {
				*reinterpret_cast<uint4*>(dst[u2] + xoff(np[u2], rr[u2], kk0[u2])) = make_uint4(v[u2][0].x, v[u2][1].x, v[u2][2].x, v[u2][3].x);
				*reinterpret_cast<uint4*>(dst[u2] + xoff(np[u2], rr[u2], kk0[u2] + 2)) = make_uint4(v[u2][0].y, v[u2][1].y, v[u2][2].y, v[u2][3].y);
			}
	}
}
template <bool PB>
__device__ __forceinline__ void phase(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int& seq, int& qn) {
	const int G = gridDim.x, c = blockIdx.x;
	const int g0 = S.rg[2 * PB], g1 = S.rg[2 * PB + 1];
	const int ul = PB ? 4 : 5;
	int pend = -1;
	const int sp = split_pt(PB, g0, g1);
#pragma unroll 1
	for (int i = 0; i < g1 - g0;) {
		const int gs = ord_at(g0, g1, sp, i), ge = (i < g1 - sp) ? g1 : sp;
		const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
		const int j = u >> ul, ub = u & ((1 << ul) - 1);
		if (VL_LRI && (threadIdx.x & 127) == 0) S.lsg[threadIdx.x >> 7] = (i + (s1 - s0) >= g1 - g0);
		switch ((S.jC[j] + 7) >> 3) {
      case 1: seg<1, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 2: seg<2, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 3: seg<3, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 4: seg<4, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 5: seg<5, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 6: seg<6, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
      case 7: seg<7, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
			default: seg<8, PB>(p, S, wring, xring, j, ub, s0, s1, seq, pend); break;
		}
#if VB_DBG == 3
		if (threadIdx.x == 0 && p.dbg) { if (S.dseg < 15) p.dbg[gridDim.x * 16 + blockIdx.x * 64 + 4 * S.dseg + 2] = gtime(); S.dseg++; }
#endif
		i += s1 - s0;
	}
	if (VB_DREL == 1) flush_pend(p, pend, (threadIdx.x >> 7), threadIdx.x & 127);
}

struct VXM { CUtensorMap m[8]; };
__global__ void __launch_bounds__(NTL, 1) vb_kernel(P p, const __grid_constant__ VXM xm) {
	Sm& S = *reinterpret_cast<Sm*>(vbsm);
	unsigned char* wring = vbsm + ((sizeof(Sm) + 1023) / 1024) * 1024;
	unsigned char* xring = wring + NS * SB;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int G = gridDim.x, c = blockIdx.x;
	if (tid == 0) BDBG(0);
#if VB_PDL
	asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
	if (tid == 0) {
		for (int k = 0; k < NS; ++k) { mb_init(S.wf + k, 1); mb_init(S.we + k, VB_ARR1 ? NCW : NT); }
		for (int k = 0; k < NX; ++k) { mb_init(S.xf + k, 1); mb_init(S.xe + k, VB_ARR1 ? NCW : NT); }
		mb_init(&S.gd, 1);
		S.dseg = 0;
		mb_init(&S.bpr, 1);
		for (int k = 0; k < NWG; ++k) { mb_init(&S.hf[k], VB_DREL == 3 ? 1 : 128); mb_init(&S.he[k], 1); S.hn[k] = 0; S.rc[k] = 0; }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	for (int li = c * NTL + tid; li < p.M * 64; li += G * NTL) {
#if VL_XPRE && BM_V6
		asm volatile("discard.global.L2 [%0], 128;" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128) : "memory");
#else
		asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
	}
	const int E = p.M * 8;
	const int CH = ((E + NCW - 1) / NCW + 31) / 32 * 32;
	int er[6];
#pragma unroll
	for (int k = 0; k < 6; ++k) er[k] = -1;
#if VL_SCN
	if (warp < NCW) {
#pragma unroll
		for (int k = 0; k < 6; ++k) {
			const int r = warp * CH + 32 * k + lane;
			if (32 * k < CH && r < E && r < (warp + 1) * CH) er[k] = __ldcg(p.xslot + r);
		}
		if (warp == 0) {
			const int cn = __ldcg(p.flags + F_SC + lane);
			const int nj = (cn + FT - 1) / FT;
			int ic = cn, ij = nj;
#pragma unroll
			for (int dd = 1; dd < 32; dd <<= 1) {
				const int a = __shfl_up_sync(0xffffffffu, ic, dd), b = __shfl_up_sync(0xffffffffu, ij, dd);
				if (lane >= dd) { ic += a; ij += b; }
			}
			const int o = ic - cn, jb = ij - nj;
			S.ex0[lane] = o; S.jf0[lane] = jb;
			for (int q = 0; q < nj; ++q) {
				const int a0 = VL_XPRE ? FT * q : cn * q / nj, a1 = VL_XPRE ? min(cn, FT * (q + 1)) : cn * (q + 1) / nj;
				S.jE[jb + q] = lane; S.jS[jb + q] = o + a0; S.jC[jb + q] = a1 - a0;
			}
			if (lane == 31) { S.nJ = ij; S.ex0[32] = ic; S.jf0[32] = ij; }
			__syncwarp();
			const int nJ = __shfl_sync(0xffffffffu, ij, 31);
			int carry = 0;
			uint32_t ca = 0, cb = 0;
			for (int j0 = 0; j0 < nJ; j0 += 32) {
				const int jj = j0 + lane;
				const int cntj = jj < nJ ? S.jC[jj] : 0;
				int v = jj < nJ ? ((cntj + 7) >> 3) << 3 : 0;
				uint32_t va = jj < nJ ? scost(0, cntj) * SPA : 0u, vbb = jj < nJ ? scost(1, cntj) * SPB : 0u;
				int iv = v; uint32_t ia = va, ib = vbb;
#pragma unroll
				for (int dd = 1; dd < 32; dd <<= 1) {
					const int a = __shfl_up_sync(0xffffffffu, iv, dd);
					const uint32_t b = __shfl_up_sync(0xffffffffu, ia, dd), b2 = __shfl_up_sync(0xffffffffu, ib, dd);
					if (lane >= dd) { iv += a; ia += b; ib += b2; }
				}
				if (jj < nJ) { S.jrow[jj] = carry + iv - v; S.cp[0][jj] = ca + ia - va; S.cp[1][jj] = cb + ib - vbb; }
				carry += __shfl_sync(0xffffffffu, iv, 31); ca += __shfl_sync(0xffffffffu, ia, 31); cb += __shfl_sync(0xffffffffu, ib, 31);
			}
			if (lane == 0) { S.jrow[nJ] = carry; S.cp[0][nJ] = ca; S.cp[1][nJ] = cb; }
		}
		if (tid == 0) XDBG(0);
	}
	__syncthreads();
	if (tid == 0) XDBG(1);
	if (tid == 0) XDBG(2);
#else
	if (warp < NCW) {
		S.wc[warp][lane] = 0;
		__syncwarp();
#pragma unroll
		for (int k = 0; k < 6; ++k) {
			const int r = warp * CH + 32 * k + lane;
			if (32 * k < CH && r < E && r < (warp + 1) * CH) er[k] = __ldcg((VL_XPRE ? p.xslot : p.ids) + r);
		}
#pragma unroll
		for (int k = 0; k < 6; ++k) {
			const int r = warp * CH + 32 * k + lane;
			if (32 * k < CH) {
				if (VL_XPRE) { if (!(r < E && r < (warp + 1) * CH)) er[k] = -1; }
				else if (r < E && r < (warp + 1) * CH) { const int e = er[k] - p.ls; er[k] = (e >= 0 && e < p.nl) ? e : -1; } else er[k] = -1;
				const unsigned pe = __match_any_sync(0xffffffffu, VL_XPRE ? (er[k] >> 10) : er[k]);
				if (er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][VL_XPRE ? (er[k] >> 10) : er[k]] += __popc(pe);
				__syncwarp();
			}
		}
		if (tid == 0) XDBG(0);
	}
	__syncthreads();
	if (tid == 0) XDBG(1);
	if (warp == 0) {
		int wv[NCW], cn = 0;
#pragma unroll
		for (int w = 0; w < NCW; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
		const int nj = (cn + FT - 1) / FT;
		int ic = cn, ij = nj;
#pragma unroll
		for (int dd = 1; dd < 32; dd <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, ic, dd), b = __shfl_up_sync(0xffffffffu, ij, dd);
			if (lane >= dd) { ic += a; ij += b; }
		}
		const int o = ic - cn, jb = ij - nj;
		S.ex0[lane] = o; S.jf0[lane] = jb;
		int ob = o;
#pragma unroll
		for (int w = 0; w < NCW; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }
		for (int q = 0; q < nj; ++q) {
			const int a0 = VL_XPRE ? FT * q : cn * q / nj, a1 = VL_XPRE ? min(cn, FT * (q + 1)) : cn * (q + 1) / nj;
			S.jE[jb + q] = lane; S.jS[jb + q] = o + a0; S.jC[jb + q] = a1 - a0;
		}
		if (lane == 31) { S.nJ = ij; S.ex0[32] = ic; S.jf0[32] = ij; }
		__syncwarp();
		const int nJ = __shfl_sync(0xffffffffu, ij, 31);
		int carry = 0;
		uint32_t ca = 0, cb = 0;
		for (int j0 = 0; j0 < nJ; j0 += 32) {
			const int jj = j0 + lane;
			const int cntj = jj < nJ ? S.jC[jj] : 0;
			int v = jj < nJ ? ((cntj + 7) >> 3) << 3 : 0;
			uint32_t va = jj < nJ ? scost(0, cntj) * SPA : 0u, vbb = jj < nJ ? scost(1, cntj) * SPB : 0u;
			int iv = v; uint32_t ia = va, ib = vbb;
#pragma unroll
			for (int dd = 1; dd < 32; dd <<= 1) {
				const int a = __shfl_up_sync(0xffffffffu, iv, dd);
				const uint32_t b = __shfl_up_sync(0xffffffffu, ia, dd), b2 = __shfl_up_sync(0xffffffffu, ib, dd);
				if (lane >= dd) { iv += a; ia += b; ib += b2; }
			}
			if (jj < nJ) { S.jrow[jj] = carry + iv - v; S.cp[0][jj] = ca + ia - va; S.cp[1][jj] = cb + ib - vbb; }
			carry += __shfl_sync(0xffffffffu, iv, 31); ca += __shfl_sync(0xffffffffu, ia, 31); cb += __shfl_sync(0xffffffffu, ib, 31);
		}
		if (lane == 0) { S.jrow[nJ] = carry; S.cp[0][nJ] = ca; S.cp[1][nJ] = cb; }
	}
	__syncthreads();
	if (tid == 0) XDBG(2);
#endif
	if (warp < NCW) {
#pragma unroll
		for (int k = 0; k < 6; ++k) {
			const int r = warp * CH + 32 * k + lane;
			if (32 * k < CH) {
				const unsigned pe = __match_any_sync(0xffffffffu, VL_XPRE ? (er[k] >> 10) : er[k]);
				if (er[k] >= 0) {
					const int row = VL_XPRE ? S.ex0[er[k] >> 10] + (er[k] & 1023) : S.wc[warp][er[k]] + __popc(pe & ((1u << lane) - 1u));
					S.pos[r] = (short)row; S.ent[row] = (short)r;
				} else if (r < E && r < (warp + 1) * CH) {
					S.pos[r] = -1;
				}
				__syncwarp();
				if (!VL_XPRE && er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][er[k]] += __popc(pe);
				__syncwarp();
			}
		}
	}
#if VL_RT
	if (warp == NCW) {
		if (lane < 4) {
			const int pb = lane >> 1, cc = c + (lane & 1), n = S.nJ * (pb ? SPB : SPA);
			const uint32_t tot = S.cp[pb][S.nJ];
			S.rg[lane] = cc == 0 ? 0 : (cc == G ? n : stage_at(S, pb, (tot * (uint32_t)cc) / (uint32_t)G));
		}
		__syncwarp();
		if (lane < 2 && S.rg[2 * lane + 1] < S.rg[2 * lane]) S.rg[2 * lane + 1] = S.rg[2 * lane];
		__syncwarp();
		if (VB_DBG && p.dbg && lane < 4) p.dbg[blockIdx.x * 16 + 10 + lane] = (unsigned long long)S.rg[lane];
		if (lane == 0) XDBG(7);
		if (!VL_ES) asm volatile("bar.arrive 6, 64;" ::: "memory");
		asm volatile("bar.arrive 7, %0;" :: "n"(NT + (VL_ES ? 128 : 32)) : "memory");
	} else if (warp == NCW + 1 && !VL_ES) {
		asm volatile("bar.sync 6, 64;" ::: "memory");
	} else if (warp < NCW || (VL_ES && warp >= NCW + 1)) {
		asm volatile("bar.sync 7, %0;" :: "n"(NT + (VL_ES ? 128 : 32)) : "memory");
	}
	if (VL_RTS) __syncthreads();
#else
	if (tid == 0) {
		range_of(S, 0, c, G, S.rg[0], S.rg[1]); range_of(S, 1, c, G, S.rg[2], S.rg[3]);
		if (VB_DBG && p.dbg) for (int k = 0; k < 4; ++k) p.dbg[blockIdx.x * 16 + 10 + k] = (unsigned long long)S.rg[k];
	}
	__syncthreads();
#endif
	if (tid == 0) BDBG(1);
	const int nJ = S.nJ;
#if VB_RG
	if (warp >= NCW) {
	asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
	if (warp == NCW) {
#else
	if (warp == NCW) {
#endif
#if !(VL_PSTUB & 1)
		if ((VB_DREL == 2 || VB_DREL == 3) && lane >= 1 && lane <= NWG) {
			const int wg = lane - 1;
			for (int n = 0;; ++n) {
				mb_wait_s(&S.hf[wg], (uint32_t)(n & 1));
				const int idx = S.hq[wg];
				mb_arrive(&S.he[wg]);
				if (idx < 0) break;
				red_rel(p.flags + idx, 1);
			}
		}
		if (lane == 0 && vb_elect_l0()) {
			if (VB_WDLY) mb_wait(&S.gd, 0u);
#if VL_W0D
			w0d_spin();
#endif
			int n = 0;
			for (int pb = 0; pb < 2; ++pb) {
				const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
				const unsigned char* base = pb ? p.wB : p.wA;
				const int sp = split_pt(pb, g0, g1);
				if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
				for (int i = 0; i < g1 - g0; ++i, ++n) {
					const int gs = ord_at(g0, g1, sp, i), ws = n % NS, j = gs / spj;
					if (n >= NS) mb_wait(S.we + ws, (uint32_t)(((n / NS) & 1) ^ 1));
					const int sst = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
					const size_t blk = (size_t)(p.ls + S.jE[j]) * spj + ((gs - j * spj) & ~15) + sst;
					bulk_w(wring + ws * SB, base + blk * SBR, SBR, S.wf + ws);
					if (VL_W1 && n == 0) mb_wait(S.wf, 0u);
				}
			}
		}
#endif
	} else if (warp == NCW + 1 && VB_XW) {
#if !(VL_PSTUB & 2)
		int n = 0;
		for (int pb = 0; pb < 2; ++pb) {
			const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
			const unsigned char* base = reinterpret_cast<const unsigned char*>((pb && !VL_BXA) ? p.xB : p.xA);
			int curj = -1, rdy = 0;
#if VL_ES
			int jrdy = 0, dpend = -1;
#endif
			const int sp = split_pt(pb, g0, g1);
			if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
#if VL_XG
			if (!pb) {
				int pend = -1;
				const int a = lane >> 2, t = lane & 3;
#if VL_NK
				for (int i = 0; i < g1 - g0; ++i, ++n) {
					const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj, st = gs & 15;
					const int cnt = S.jC[j], nb = (cnt + 7) >> 3;
					if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
					const uint32_t sl = su32(xring + xs * XS) + (uint32_t)(a * 16 + t * 128);
					for (int b = 0; b < nb; ++b) {
						const int r = b * 8 + a;
						const bool ok = r < cnt;
						const unsigned char* src = reinterpret_cast<const unsigned char*>(p.x) + (ok ? (size_t)(S.ent[S.jS[j] + r] >> 3) * 8192 : (size_t)0)
																			 + st * 512 + t * 16;
						const uint32_t sz = ok ? 16u : 0u, db = sl + (uint32_t)(b * 4096);
#pragma unroll
						for (int k4 = 0; k4 < 8; ++k4)
							asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(db + (uint32_t)(k4 * 512)), "l"(src + 64 * k4), "r"(sz) : "memory");
					}
					asm volatile("cp.async.commit_group;" ::: "memory");
					if (pend >= 0) {
						asm volatile("cp.async.wait_group 1;" ::: "memory");
						asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
						__syncwarp();
						if (lane == 0) { mb_arrive(S.xf + pend); if (i == 1) XDBG(6); }
					}
					pend = xs;
				}
				if (false)
#endif
				for (int i = 0; i < g1 - g0; ++i, ++n) {
					const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj, st = gs & 15;
					const int cnt = S.jC[j], nb = (cnt + 7) >> 3;
					if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
					const uint32_t sl = su32(xring + xs * XS) + (uint32_t)(a * 16 + 4 * t);
					for (int b = 0; b < nb; ++b) {
						const int r = b * 8 + a;
						const bool ok = r < cnt;
						const unsigned char* src = reinterpret_cast<const unsigned char*>(p.x) + (ok ? (size_t)(S.ent[S.jS[j] + r] >> 3) * 8192 : (size_t)0)
																			 + st * 512 + t * 32;
						const uint32_t sz = ok ? 4u : 0u, db = sl + (uint32_t)(b * 32 * 128);
#pragma unroll
						for (int G4 = 0; G4 < 4; ++G4)
#pragma unroll
							for (int q = 0; q < 8; ++q)
								asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(db + (uint32_t)((8 * G4 + q) * 128)), "l"(src + 128 * G4 + 4 * q), "r"(sz) : "memory");
					}
					asm volatile("cp.async.commit_group;" ::: "memory");
					if (pend >= 0) {
						asm volatile("cp.async.wait_group 1;" ::: "memory");
						asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
						__syncwarp();
						if (lane == 0) { mb_arrive(S.xf + pend); if (i == 1) XDBG(6); }
					}
					pend = xs;
				}
				if (pend >= 0) {
					asm volatile("cp.async.wait_group 0;" ::: "memory");
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					__syncwarp();
					if (lane == 0) mb_arrive(S.xf + pend);
				}
				continue;
			}
#endif
			for (int i = 0; i < g1 - g0; ++i, ++n) {
				const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj;
				const int st = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
				const int npad = ((S.jC[j] + 7) >> 3) << 3;
#if VL_ES
				if (!pb) {
					if (j != curj) { curj = j; jrdy = 0; }
					if (!jrdy && n >= 2) {
						int v = 0;
						if (lane == 0) v = ld_acq(p.flags + F_XR + j);
						v = __shfl_sync(0xffffffffu, v, 0);
						if (v >= npad) {
							jrdy = 1;
							if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
						}
					}
					if (!jrdy) {
						if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
						const int cnt = S.jC[j], nb = npad >> 3, a = lane >> 2, t = lane & 3;
						const uint32_t sl = su32(xring + xs * XS) + (uint32_t)(a * 16 + 4 * t);
						for (int b = 0; b < nb; ++b) {
							const int r = b * 8 + a;
							const bool ok = r < cnt;
							const unsigned char* src = reinterpret_cast<const unsigned char*>(p.x) + (ok ? (size_t)(S.ent[S.jS[j] + r] >> 3) * 8192 : (size_t)0)
																				 + st * 512 + t * 32;
							const uint32_t sz = ok ? 4u : 0u, db = sl + (uint32_t)(b * 32 * 128);
#pragma unroll
							for (int G4 = 0; G4 < 4; ++G4)
#pragma unroll
								for (int q = 0; q < 8; ++q)
									asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(db + (uint32_t)((8 * G4 + q) * 128)), "l"(src + 128 * G4 + 4 * q), "r"(sz) : "memory");
						}
						asm volatile("cp.async.commit_group;" ::: "memory");
						if (n == 0) {
							asm volatile("cp.async.wait_group 0;" ::: "memory");
							asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
							__syncwarp();
							if (lane == 0) { mb_arrive(S.xf + xs); XDBG(6); }
							continue;
						}
						if (dpend >= 0) {
							asm volatile("cp.async.wait_group 1;" ::: "memory");
							asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
							__syncwarp();
							if (lane == 0) mb_arrive(S.xf + dpend);
						}
						dpend = xs;
						continue;
					}
					if (dpend >= 0) {
						asm volatile("cp.async.wait_group 0;" ::: "memory");
						asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
						__syncwarp();
						if (lane == 0) mb_arrive(S.xf + dpend);
						dpend = -1;
					}
				}
#else
				if (!VL_XPRE && !pb && j != curj) {
					curj = j;
					if (lane == 0) {
						while (ld_acq(p.flags + F_XR + j) < npad) { }
#if VB_PXF
						asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
					}
				}
#endif
				if (pb && i >= rdy && !VL_NOPOLL) {
					for (;;) {
						const int ii = i + lane;
						bool ok = false;
						if (lane < 16 && ii < g1 - g0) {
							const int gs2 = ord_at(g0, g1, sp, ii), j2 = gs2 / spj;
							const int st2 = VB_BORD ? bp_st(S, j2, gs2 & 15, gs2 >> 4) : (gs2 & 15);
							ok = ld_acq(p.flags + F_DA + j2 * 16 + st2) >= 8;
						}
						const unsigned m = __ballot_sync(0xffffffffu, ok) & 0xFFFFu;
						const int r = __ffs(~m) - 1;
						if (r > 0) { rdy = i + r; break; }
						__nanosleep(64);
					}
					__syncwarp();
					if (VB_DBG && p.dbg && lane == 0 && i == 0) p.dbg[blockIdx.x * 16 + 14] = gtime();
#if VB_PXF
					if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
				}
				if (lane == 0 && vb_elect_l0()) {
					if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
					if (VL_XPRE && !pb)
						tma3x(xring + xs * XS, reinterpret_cast<const unsigned char*>(&xm.m[(npad >> 3) - 1]), (S.jE[j] * 6 + (S.jS[j] - S.ex0[S.jE[j]]) / FT) * 8, st,
									(uint32_t)npad * 512u, S.xf + xs);
					else
						bulk(xring + xs * XS, base + (size_t)S.jrow[j] * 8192 + (size_t)st * npad * 512, (uint32_t)npad * 512u, S.xf + xs);
				}
				__syncwarp();
			}
#if VL_ES
			if (!pb && dpend >= 0) {
				asm volatile("cp.async.wait_group 0;" ::: "memory");
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				__syncwarp();
				if (lane == 0) mb_arrive(S.xf + dpend);
				dpend = -1;
			}
#endif
		}
#endif
	} else if (warp == NCW + 1) {
		if (lane == 0 && vb_elect_l0()) {
			int n = 0;
			for (int pb = 0; pb < 2; ++pb) {
				const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
				const unsigned char* base = reinterpret_cast<const unsigned char*>(pb ? p.xB : p.xA);
				int curj = -1;
				const int sp = split_pt(pb, g0, g1);
				if (VB_BORD && pb) mb_wait(&S.bpr, 0u);
				for (int i = 0; i < g1 - g0; ++i, ++n) {
					const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj;
					const int st = (VB_BORD && pb) ? bp_st(S, j, gs & 15, gs >> 4) : (gs & 15);
					const int npad = ((S.jC[j] + 7) >> 3) << 3;
					if (!pb && j != curj) {
						curj = j;
						while (ld_acq(p.flags + F_XR + j) < npad) { if (VB_HLW) __nanosleep(32); }
#if VB_PXF
						asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
					}
					if (pb) {
						if (VB_DBG == 2 && p.dbg) {
							unsigned long long* xd = p.dbg + gridDim.x * 16 + blockIdx.x * 8 + 4;
							const unsigned long long tw0 = gtime();
							if (ld_acq(p.flags + F_DA + j * 16 + st) >= 8) xd[0] += 1;
							else { xd[1] += 1; while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { } xd[2] += gtime() - tw0; }
							const unsigned long long tf0 = gtime();
							asm volatile("fence.proxy.async.global;" ::: "memory");
							xd[3] += gtime() - tf0;
							p.dbg[blockIdx.x * 16 + 15] += gtime() - tw0;
						} else if (VB_DBG && p.dbg) {
							const unsigned long long tw0 = gtime();
							while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { }
							p.dbg[blockIdx.x * 16 + 15] += gtime() - tw0;
						} else {
							while (ld_acq(p.flags + F_DA + j * 16 + st) < 8) { if (VB_HLW) __nanosleep(32); }
						}
						if (VB_DBG && p.dbg && i == 0) p.dbg[blockIdx.x * 16 + 14] = gtime();
					}
#if VB_PXF
					if (pb) asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
					if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
					if (VL_XPRE && !pb)
						tma3x(xring + xs * XS, reinterpret_cast<const unsigned char*>(&xm.m[(npad >> 3) - 1]), (S.jE[j] * 6 + (S.jS[j] - S.ex0[S.jE[j]]) / FT) * 8, st,
									(uint32_t)npad * 512u, S.xf + xs);
					else
						bulk(xring + xs * XS, base + (size_t)S.jrow[j] * 8192 + (size_t)st * npad * 512, (uint32_t)npad * 512u, S.xf + xs);
				}
			}
		}
	} else if (VB_DREL == 4 && !VB_HLW && warp == NCW + 2) {
		if (VB_DREL == 4 && !VB_HLW && lane >= 1 && lane <= NWG) {
			const int wg = lane - 1;
			for (int n = 0;;) {
				const int v = ld_acq_cta(&S.rc[wg]), cnt = v & 0xFFFF;
				for (; n < cnt; ++n) red_rel(p.flags + S.rq[wg][n], 1);
				if (v & 0x10000) break;
				__nanosleep(64);
			}
		}
	} else if (VB_HLW && warp == NCW + 2) {
		if (lane == 0) {
			int n[NWG] = {0, 0, 0, 0}, done = 0;
			while (done != (1 << NWG) - 1) {
				bool any = false;
#pragma unroll
				for (int wg = 0; wg < NWG; ++wg) {
					const int v = ld_acq_cta(&S.rc[wg]), cnt = v & 0xFFFF;
					for (; n[wg] < cnt; ++n[wg]) { red_rel(p.flags + S.rq[wg][n[wg]], 1); any = true; }
					if (v & 0x10000) done |= 1 << wg;
				}
				if (!any) __nanosleep(32);
			}
		}
	} else if (VL_ES && warp >= NCW + 2) {
		const int R = S.jrow[nJ], gt = tid - (NT + 64);
		const int q0 = (int)((long long)R * c / G), q1 = (int)((long long)R * (c + 1) / G);
		gather_rows<64, 4>(p, S, gt, q0, q1, nJ);
		if (gt == 0) BDBG(6);
		asm volatile("fence.proxy.async.global;" ::: "memory");
		asm volatile("bar.sync 8, 64;" ::: "memory");
		if (gt == 0) {
			int jj = 0;
			for (int q = q0; q < q1;) {
				while (S.jrow[jj + 1] <= q) ++jj;
				const int e2 = min(q1, S.jrow[jj + 1]);
				red_rel(p.flags + F_XR + jj, e2 - q);
				q = e2;
			}
			BDBG(2);
		}
	}
#if VB_RG


	asm volatile("exit;" ::: "memory");
	} else {
	asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
	{
#else
	else {
#endif
#if 1
		{
			const int gt = tid;
			constexpr int GT = NT;
			const int R = (VL_XG || VL_ES || VL_XPRE) ? (p.M >> 30) : S.jrow[nJ];
#if VL_RT32 == 2 && VL_XPRE
			const int q0 = R, q1 = R;
#elif VL_RT32
			const int q0 = (int)((uint32_t)R * (uint32_t)c / (uint32_t)G), q1 = (int)((uint32_t)R * (uint32_t)(c + 1) / (uint32_t)G);
#else
			const int q0 = (int)((long long)R * c / G), q1 = (int)((long long)R * (c + 1) / G);
#endif
			gather_rows<GT>(p, S, gt, q0, q1, nJ);
			if (tid == 0) BDBG(6);
#if VB_PXF
			if (!VL_XG && !VL_ES) asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
			asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
			if (tid == 0) {
				int jj = 0;
				for (int q = q0; q < q1;) {
					while (S.jrow[jj + 1] <= q) ++jj;
					const int e2 = min(q1, S.jrow[jj + 1]);
					red_rel(p.flags + F_XR + jj, e2 - q);
					q = e2;
				}
				mb_arrive(&S.gd);
				BDBG(2);
			}
		}
#endif
#if VB_BORD
		{
			if (tid <= G) { int a0, a1; if (tid < G) range_of(S, 0, tid, G, a0, a1); else a0 = S.nJ * SPA; S.ab[tid] = a0; }
			if (VB_BORD == 2 && tid >= 256 && tid - 256 <= G) {
				const int k = tid - 256; int a0, a1;
				if (k < G) range_of(S, 1, k, G, a0, a1); else a0 = S.nJ * SPB;
				S.abB[k] = a0;
			}
			asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
			const int b0 = S.rg[2], b1 = S.rg[3];
			const int jb0 = b0 / SPB, njb = b1 > b0 ? min(8, (b1 - 1) / SPB - jb0 + 1) : 0;
			if (tid < njb * 16) {
				const int jj = jb0 + (tid >> 4), st = tid & 15;
				S.bkey[tid >> 4][st] = (int)max(adone(S, jj, 2 * st, G), adone(S, jj, 2 * st + 1, G));
			}
			asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
			if (tid < 8) {
				S.bpj[tid] = tid < njb ? jb0 + tid : -1;
				if (tid < njb) {
					int ord[16];
#pragma unroll
					for (int q = 0; q < 16; ++q) ord[q] = q;
					for (int q = 1; q < 16; ++q) {
						const int v = ord[q], kv = S.bkey[tid][v];
						int r = q - 1;
						while (r >= 0 && S.bkey[tid][ord[r]] > kv) { ord[r + 1] = ord[r]; --r; }
						ord[r + 1] = v;
					}
#pragma unroll
					for (int q = 0; q < 16; ++q) S.bperm[tid][q] = (signed char)ord[q];
				}
			}
			asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
			if (tid == 0) mb_arrive(&S.bpr);
		}
#endif
		int seq = 0, qn = 0;
#if VL_STG
		if (warp >= NCW / 2) __nanosleep(VL_STG);
#endif
		phase<false>(p, S, wring, xring, seq, qn);
		if (tid == 0) { BDBG(3); S.sb0 = seq; }
		if (tid == 384) XDBG(4);
		phase<true>(p, S, wring, xring, seq, qn);
		if (tid == 384) XDBG(5);
		if (VB_DREL == 2) hrel(S, -1, warp >> 2, tid & 127);
		if (VB_DREL == 3 && (tid & 127) == 0) hput(S, -1, warp >> 2);
		if (VB_DREL == 4 && (tid & 127) == 0) st_rel_cta(&S.rc[warp >> 2], S.rc[warp >> 2] | 0x10000);
		if (tid == 0) BDBG(4);
	}
#if VB_RG
	__syncwarp();
	asm volatile("setmaxnreg.dec.sync.aligned.u32 96;" ::: "memory");
	}
#endif
	if (!VL_NFS) __syncthreads();
#if VB_PDL
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
	if (warp < NCW) {
		const int wg = warp >> 2, wt = tid & 127, wl = warp & 3, bar = 2 + wg;
		const int qsh = (p.M * 4 > NWG * G) ? 1 : 2;
		const int nit = p.M << qsh;
#if VL_YB
#if VL_FDN == 3
		for (;;) {
			if (wt == 0) S.fi[wg] = atomicAdd(p.flags + F_EX + 1, 1);
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			const int item = S.fi[wg];
			if (item >= nit) {
				if (item == nit + NWG * G - 1) {
					if (wt == 0) asm volatile("fence.acq_rel.gpu;" ::: "memory");
					asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
					for (int i = wt; i < F_ZERO; i += 128) p.flags[i] = 0;
					if (VL_XPRE && wt < 32) p.flags[F_SC + wt] = 0;
					if (wt == 0) { p.flags[F_EX] = 0; p.flags[F_EX + 1] = 0; }
				}
				break;
			}
#elif VL_FDN == 2
		for (int item = c * NWG + wg; item < p.M * 4;) {
#else
		for (int item = c * NWG + wg; item < p.M * 4; item += G * NWG) {
#endif
			const int t = item >> qsh, qq = (item & ((1 << qsh) - 1)) << (2 - qsh);
#if VL_FZR
			const int myr = lane < 8 ? (int)S.pos[t * 8 + lane] : -1;
			const float mytw = myr >= 0 ? __ldcg(p.tw + t * 8 + lane) : 0.f;
			const unsigned vmk = __ballot_sync(0xffffffffu, myr >= 0);
			const int nv = __popc(vmk);
			int rs[8];
			float twv[8];
			{
				unsigned mm = vmk;
#pragma unroll
				for (int k = 0; k < 8; ++k) {
					const int sk = mm ? __ffs(mm) - 1 : 0;
					mm &= mm - 1u;
					rs[k] = __shfl_sync(0xffffffffu, myr, sk);
					twv[k] = __shfl_sync(0xffffffffu, mytw, sk);
				}
			}
#else
			int rs[8], sl[8], nv = 0;
#pragma unroll
			for (int s = 0; s < 8; ++s) { rs[s] = -1; sl[s] = 0; }
#pragma unroll
			for (int s = 0; s < 8; ++s) { const int r = S.pos[t * 8 + s]; if (r >= 0) { rs[nv] = r; sl[nv] = s; ++nv; } }
			float twv[8];
#pragma unroll
			for (int k = 0; k < 8; ++k) twv[k] = k < nv ? __ldcg(p.tw + t * 8 + sl[k]) : 0.f;
#endif
			if (wt < 8) {
				const int r = S.pos[t * 8 + wt];
				if (r >= 0) {
					int e = 0;
					while (S.ex0[e + 1] <= r) ++e;
					int jj = S.jf0[e];
					while (jj + 1 < S.jf0[e + 1] && S.jS[jj + 1] <= r) ++jj;
					while (ld_acq(p.flags + F_DB + jj) < 64) { }
				}
			}
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			const int c0 = qq * 1024 + wt * 8;
			float2 pv[8];
			uint4 yv[8];
			const __nv_bfloat16* y16 = reinterpret_cast<const __nv_bfloat16*>(p.y);
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				pv[k] = make_float2(0.f, 0.f); yv[k] = make_uint4(0u, 0u, 0u, 0u);
#if VL_FZR
				{
					const unsigned on = k < nv ? 1u : 0u;
					const int r = k < nv ? rs[k] : 0;
					ldpz2(pv[k], p.ssp + (size_t)r * 256 + 2 * wt, on);
					ldpz4u(yv[k], y16 + (size_t)r * 4096 + c0, on);
				}
#else
				if (k < nv) {
					asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(pv[k].x), "=f"(pv[k].y) : "l"(p.ssp + (size_t)rs[k] * 256 + 2 * wt) : "memory");
					asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(yv[k].x), "=r"(yv[k].y), "=r"(yv[k].z), "=r"(yv[k].w) : "l"(y16 + (size_t)rs[k] * 4096 + c0) : "memory");
				}
#endif
			}
			float ps[8];
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				ps[k] = pv[k].x + pv[k].y;
#pragma unroll
				for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
			}
			if (lane == 0) {
#pragma unroll
				for (int k = 0; k < 8; ++k) S.fr[wg][wl][k] = ps[k];
			}
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
#pragma unroll 1
			for (int cq = c0; cq < c0 + (1024 << (2 - qsh)); cq += 1024) {
			if (cq != c0) {
#pragma unroll
				for (int k = 0; k < 8; ++k) { const unsigned on = k < nv ? 1u : 0u; ldpz4u(yv[k], y16 + (size_t)(k < nv ? rs[k] : 0) * 4096 + cq, on); }
			}
			float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				if (k < nv) {
					const float ss = ((S.fr[wg][0][k] + S.fr[wg][1][k]) + S.fr[wg][2][k]) + S.fr[wg][3][k];
					const float sc = twv[k] * rsqrtf(ss * (1.f / 4096.f) + p.eps);
					const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[k]);
#pragma unroll
					for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(h2[q]); o8[2 * q] += sc * f.x; o8[2 * q + 1] += sc * f.y; }
				}
			}
			uint4 res;
			__nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
			for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o8[i]);
			*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + cq) = res;
			}
#if VL_FDN == 2
			if (G * NWG >= p.M * 4) break;
			if (wt == 0) S.fi[wg] = G * NWG + atomicAdd(p.flags + F_EX + 1, 1);
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			item = S.fi[wg];
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
#else
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
#endif
		}
#else
		for (int item = c * NWG + wg; item < p.M * 4; item += G * NWG) {
			const int t = item >> 2, qq = item & 3;
			if (wt < 8) {
				const int r = S.pos[t * 8 + wt];
				if (r >= 0) {
					int e = 0;
					while (S.ex0[e + 1] <= r) ++e;
					int jj = S.jf0[e];
					while (jj + 1 < S.jf0[e + 1] && S.jS[jj + 1] <= r) ++jj;
					while (ld_acq(p.flags + F_DB + jj) < 64) { }
				}
			}
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			int rs[8], sl[8], nv = 0;
#pragma unroll
			for (int s = 0; s < 8; ++s) { rs[s] = -1; sl[s] = 0; }
#pragma unroll
			for (int s = 0; s < 8; ++s) { const int r = S.pos[t * 8 + s]; if (r >= 0) { rs[nv] = r; sl[nv] = s; ++nv; } }
			const int c0 = qq * 1024 + wt * 8;
			float2 pv[8];
			float4 ya[4], yb[4];
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				pv[k] = make_float2(0.f, 0.f);
				if (k < nv) asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(pv[k].x), "=f"(pv[k].y) : "l"(p.ssp + (size_t)rs[k] * 256 + 2 * wt) : "memory");
				if (k < 4 && k < nv) { const float* yr = p.y + (size_t)rs[k] * 4096 + c0; ya[k] = ldcgf4(yr); yb[k] = ldcgf4(yr + 4); }
			}
			float ps[8];
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				ps[k] = pv[k].x + pv[k].y;
#pragma unroll
				for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
			}
			if (lane == 0) {
#pragma unroll
				for (int k = 0; k < 8; ++k) S.fr[wg][wl][k] = ps[k];
			}
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
			float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				if (k < nv) {
					const float ss = ((S.fr[wg][0][k] + S.fr[wg][1][k]) + S.fr[wg][2][k]) + S.fr[wg][3][k];
					const float sc = __ldcg(p.tw + t * 8 + sl[k]) * rsqrtf(ss * (1.f / 4096.f) + p.eps);
					float4 a, b;
					if (k < 4) { a = ya[k]; b = yb[k]; } else { const float* yr = p.y + (size_t)rs[k] * 4096 + c0; a = ldcgf4(yr); b = ldcgf4(yr + 4); }
					o8[0] += sc * a.x; o8[1] += sc * a.y; o8[2] += sc * a.z; o8[3] += sc * a.w;
					o8[4] += sc * b.x; o8[5] += sc * b.y; o8[6] += sc * b.z; o8[7] += sc * b.w;
				}
			}
			uint4 res;
			__nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
			for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o8[i]);
			*reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0) = res;
			asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
		}
#endif
	}

}
}

static void vb_mkmaps(void* base, int64_t bytes, vb::VXM& out) {
	static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
	if (!enc) {
		void* fn = nullptr; cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
		TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled"); enc = (PFN_cuTensorMapEncodeTiled_v12000)fn;
	}
	const cuuint64_t rows = (cuuint64_t)(bytes / 8192);
	TORCH_CHECK(rows % 8 == 0 && rows > 0, "vb maps: rows");
	for (int b = 0; b < 8; ++b) {
		cuuint64_t dims[5] = {64, 8, 4, rows / 8, 16};
		cuuint64_t strides[4] = {8192, 128, 65536, 512};
		cuuint32_t box[5] = {64, 8, 4, (cuuint32_t)(b + 1), 1};
		cuuint32_t es[5] = {1, 1, 1, 1, 1};
		CUresult r = enc(&out.m[b], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
										 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		TORCH_CHECK(r == CUDA_SUCCESS, "vb maps: encode ", (int)r);
	}
}
torch::Tensor vb_xmaps(torch::Tensor xa) {
	static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
	if (!enc) {
		void* fn = nullptr; cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
		TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled"); enc = (PFN_cuTensorMapEncodeTiled_v12000)fn;
	}
	const cuuint64_t rows = (cuuint64_t)(xa.numel() * xa.element_size() / 8192);
	TORCH_CHECK(rows % 8 == 0, "vb_xmaps: rows");
	auto out = torch::empty({8 * 128}, torch::dtype(torch::kUInt8));
	for (int b = 0; b < 8; ++b) {
		CUtensorMap m;
		cuuint64_t dims[5] = {64, 8, 4, rows / 8, 16};
		cuuint64_t strides[4] = {8192, 128, 65536, 512};
		cuuint32_t box[5] = {64, 8, 4, (cuuint32_t)(b + 1), 1};
		cuuint32_t es[5] = {1, 1, 1, 1, 1};
		CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, xa.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
										 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		TORCH_CHECK(r == CUDA_SUCCESS, "vb_xmaps: encode ", (int)r);
		memcpy(out.data_ptr<uint8_t>() + b * 128, &m, 128);
	}
	return out;
}
static size_t vb_smem() { return ((sizeof(vb::Sm) + 1023) / 1024) * 1024 + (size_t)vb::NS * vb::SB + (size_t)vb::NX * vb::XS; }
int64_t vb_smem_bytes() { return (int64_t)vb_smem(); }

void vb_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
						torch::Tensor ids, torch::Tensor tw, torch::Tensor xA, torch::Tensor xB, torch::Tensor y, torch::Tensor fix,
						torch::Tensor ssp, torch::Tensor out, torch::Tensor flags, torch::Tensor dbg, torch::Tensor xslot, torch::Tensor xmap, int64_t ls, int64_t nl, double eps, int64_t grid) {
	TORCH_CHECK(grid >= 1 && grid <= 256, "Build B stream-K requires 1 <= grid <= 256");
	vb::P p;
	p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
	p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
	p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
	p.xA = (__nv_bfloat16*)xA.data_ptr(); p.xB = (__nv_bfloat16*)xB.data_ptr(); p.y = y.data_ptr<float>(); p.fix = fix.data_ptr<float>(); p.ssp = ssp.data_ptr<float>();
	p.out = (__nv_bfloat16*)out.data_ptr(); p.flags = flags.data_ptr<int>();
	p.xslot = xslot.numel() > 0 ? xslot.data_ptr<int>() : nullptr;
	p.xmap = nullptr;
	static void* xm_base = nullptr; static int64_t xm_bytes = 0; static vb::VXM xm_cache;
	vb::VXM xm;
	memset(&xm, 0, sizeof(xm));
	if (VL_XPRE && xslot.numel() > 0) {
		const int64_t bytes = xA.numel() * xA.element_size();
		if (xA.data_ptr() != xm_base || bytes != xm_bytes) { vb_mkmaps(xA.data_ptr(), bytes, xm_cache); xm_base = xA.data_ptr(); xm_bytes = bytes; }
		xm = xm_cache;
	}
	p.dbg = dbg.numel() > 0 ? (unsigned long long*)dbg.data_ptr() : nullptr;
	p.M = (int)x.size(0); p.ls = (int)ls; p.nl = (int)nl; p.eps = (float)eps;
	static bool attr = false;
	const size_t sm = vb_smem();
	if (!attr) { cudaFuncSetAttribute(vb::vb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr = true; }
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
#if VB_PDL
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(vb::NTL); cfg.dynamicSmemBytes = sm; cfg.stream = st;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = 1;
	cudaLaunchKernelEx(&cfg, vb::vb_kernel, p, xm);
#else
	vb::vb_kernel<<<(int)grid, vb::NTL, sm, st>>>(p, xm);
#endif
}
'''.replace("__WGMMA_STRUCTS__", _vb_wgmma_src())
_VB_CPP = r"""
void vb_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor xA, torch::Tensor xB, torch::Tensor y, torch::Tensor fix,
            torch::Tensor ssp, torch::Tensor out, torch::Tensor flags, torch::Tensor dbg, torch::Tensor xslot, torch::Tensor xmap, int64_t ls, int64_t nl, double eps, int64_t grid);
int64_t vb_smem_bytes();
torch::Tensor vb_xmaps(torch::Tensor xa);
"""
_VB_ON = 1
_VB_NX = 3
_VB_SK = 1
_VB_PXF = 1
_VB_WDLY = 0
_VB_DREL = 4
_VB_REORD = 0
_VB_RG = 1
_VB_WREL6 = 0
_VB_BORD = 0
_VB_ARR1 = 1
_VB_XW = 1
_VB_EBAR = 0
_VB_L2H = 1
_VB_WREL3 = 0
_VB_HLW = 0
_VB_DBG = 0
_VL = {"VL_DQ4": 3, "VL_DQ2": 1, "VL_FXU": 1, "VL_XG": 0, "VL_NC": 0, "VL_NK": 0, "VL_NOPOLL": 0, "VL_RT": 1, "VL_PD": 2, "VL_PDMAX": 2, "VL_GS1": 0, "VL_NCP": 0, "VL_ES": 0, "VL_DBGB": 1, "VL_EPF": 0, "VL_BXA": 0, "VL_EPD": 0, "VL_EFX": 1, "VL_EPX": 0, "VL_FN": 0, "VL_NFS": 1, "VL_LRI": 1, "VL_RTS": 1, "VL_STG": 0, "VL_SILT": 1, "VL_PX16": 1, "VL_AADR": 0, "VL_BADR": 0, "VL_XPRE": 3, "VB_PDL": 1, "VL_XMP": 1, "VL_W1": 1, "VL_TWC": 1, "VL_YB": 1, "VL_RT32": 0, "VL_FDN": 3, "VL_FZR": 1, "VL_W0D": 300}
_vb_ext = None
def _vb_build(_VL):
 if True:
  return load_inline(
   name="okc_dl_dm_vb_c6epx_" + __import__("hashlib").sha1(("okc_dl_dm_vb_c6_nx%d_sk%d_pf%d_d%d_wd%d_dr%d_ro%d_eb%d_rg%d_w6%d_bo%d_a1%d_xw%d_hl%d_w3%d_lh%d_f29hspk2_bmv6_ctA1_loonocta" % (_VB_NX, _VB_SK, _VB_PXF, _VB_DBG, _VB_WDLY, _VB_DREL, _VB_REORD, _VB_EBAR, _VB_RG, _VB_WREL6, _VB_BORD, _VB_ARR1, _VB_XW, _VB_HLW, _VB_WREL3, _VB_L2H) + "".join("_%s%d" % (k[3:].lower(), v) for k, v in sorted(_VL.items())) + "_scn" + "_xzq4").encode()).hexdigest()[:16],
   cpp_sources=_VB_CPP, cuda_sources=_VB_SRC, functions=["vb_run", "vb_smem_bytes", "vb_xmaps"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
   "-DBM_V6=1", "-DVB_NX=%d" % _VB_NX, "-DVB_SK=%d" % _VB_SK, "-DVB_PXF=%d" % _VB_PXF, "-DVB_DBG=%d" % _VB_DBG, "-DVB_WDLY=%d" % _VB_WDLY, "-DVB_DREL=%d" % _VB_DREL, "-DVB_REORD=%d" % _VB_REORD, "-DVB_EBAR=%d" % _VB_EBAR, "-DVB_RG=%d" % _VB_RG, "-DVB_WREL6=%d" % _VB_WREL6, "-DVB_BORD=%d" % _VB_BORD, "-DVB_ARR1=%d" % _VB_ARR1, "-DVB_XW=%d" % _VB_XW, "-DVB_HLW=%d" % _VB_HLW, "-DVB_WREL3=%d" % _VB_WREL3, "-DVB_L2H=%d" % _VB_L2H] + ["-D%s=%d" % kv for kv in sorted(_VL.items())],
   verbose=False)
def _vb_get_ext():
 global _vb_ext
 if _vb_ext is None:
  _vb_ext = _vb_build(_VL)
 return _vb_ext
_vb_ext5 = None
_D5M_MAXM = 256
def _vb_get_ext5():
 global _vb_ext5
 if _vb_ext5 is None:
  _vb_ext5 = _vb_build({**_VL, "VL_ZD5": 1})
 return _vb_ext5
def _px16_perm(dev, I=4096):
 f = torch.arange(I, device=dev)
 ub, q, g = f // 128, (f % 128) // 8, f % 8
 P = ub * 128 + 64 * (q >> 3) + 16 * (g >> 1) + 4 * ((q >> 1) & 3) + 2 * (q & 1) + (g & 1)
 assert torch.equal(torch.sort(P).values, f)
 return torch.cat([P, P + I])
def _px16_pack(weights):
 idx = _px16_perm(weights["w13"].device)
 cp, sp = [], []
 for e in range(weights["w13"].shape[0]):
  w13 = _fold_sign(weights["w13"][e], weights["w13_sf"][e]) if _NSCALE else weights["w13"][e]
  cp.append(_repack_codes(w13[idx].contiguous(), True))
  sp.append(_repack_scales(weights["w13_sf"][e].view(torch.uint8)[idx].contiguous().view(weights["w13_sf"].dtype), True))
 return torch.stack(cp).contiguous(), torch.stack(sp).contiguous()
def _vb_stages(wp, sp, units):
 E = wp.shape[0]
 c = wp.view(E, units, 16, 16, 4, 32, 4).permute(0, 1, 3, 2, 4, 5, 6).contiguous().view(torch.uint8).reshape(E, units, 16, 32768)
 s = sp.view(E, units, 16, 16, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous().reshape(E, units, 16, 4096)
 return torch.cat((c, s), dim=3).contiguous()
def _zd5_pack(st):
 E, U = st.shape[0], st.shape[1]
 dev = st.device
 lane = torch.arange(32, device=dev, dtype=torch.int64)
 r, q = (lane % 3) * 5, lane // 3
 out = torch.empty((E, U, 16, 35584), dtype=torch.uint8, device=dev)
 bad = torch.zeros(E, dtype=torch.bool, device=dev)
 for e in range(E):
  c = st[e, :, :, 32768:].reshape(U, 16, 16, 32, 8).to(torch.int64)
  ch = c.view(U, 16, 16, 32, 4, 2)
  b = ch.amin(dim=(3, 4))
  bad[e] = bool(((ch.amax(dim=(3, 4)) - b) > 31).any()) or bool((b < 1).any())
  v = (ch - b[:, :, :, None, None, :]).clamp(0, 31).view(U, 16, 16, 32, 8)
  A = v[..., 0] | (v[..., 1] << 16) | (v[..., 2] << 5) | (v[..., 3] << 21) | (v[..., 4] << 10) | (v[..., 5] << 26)
  b3 = (v[..., 6] << r) | (v[..., 7] << (16 + r))
  B = torch.zeros((U, 16, 16, 11), dtype=torch.int64, device=dev)
  B.index_add_(3, q, b3)
  C = ((b[..., 0] << 4) + 0x7600) | (((b[..., 1] << 4) + 0x7600) << 16)
  def dec(word, sh):
   t = (word >> sh) & 0x001F001F
   return (t * 16 + C[..., None]) & 0xFFFFFFFF
  want = ((c << 4) + 0x7600)
  got = torch.stack([dec(A, 0), dec(A, 5), dec(A, 10), dec(B[..., q], r)], dim=-1)
  ok = torch.equal(got & 0xFFFF, want[..., 0::2]) and torch.equal(got >> 16, want[..., 1::2])
  if not ok and not bool(bad[e]):
   raise RuntimeError("zd5 pack verification failed for expert %d" % e)
  sc = torch.cat((A, B), dim=3).to(torch.int32).contiguous().view(torch.uint8).reshape(U, 16, 16 * 172)
  out[e, :, :, :32768] = st[e, :, :, :32768]
  out[e, :, :, 32768:32768 + 2752] = sc
  out[e, :, :, 32768 + 2752:] = C.to(torch.int64).to(torch.int32).contiguous().view(torch.uint8).reshape(U, 16, 64)
 return out, bad
def _vb_kernel_fn(data, state, x, ids, tw, M, ls, nl):
 global _VB_NOX, _VB_NOX8
 if _VB_NOX is None:
  _VB_NOX = torch.empty(0, dtype=torch.int32, device=x.device)
  _VB_NOX8 = torch.empty(0, dtype=torch.uint8, device=x.device)
 d5 = bool(state.get("vb5", False)) and M <= _D5M_MAXM
 ext = _vb_get_ext5() if d5 else _vb_get_ext()
 dev = x.device
 nr = M * TOP_K
 rows = nr + 8 * min(128, 32 + nr // 32 + 1)
 xA = state["vb_xa"] if _VL.get("VL_XPRE") else torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
 xB = torch.empty((rows, I), dtype=torch.bfloat16, device=dev)
 y = torch.empty((nr, H), dtype=torch.float32, device=dev)
 fix = torch.empty((2 * state["vb_grid"] * 4 * 8 * 512,), dtype=torch.float32, device=dev)
 ssp = torch.empty((nr, 256), dtype=torch.float32, device=dev)
 out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
 ext.vb_run(state["vbA"] if d5 else state.get("vbA8", state["vbA"]), state["vbB"] if d5 else state.get("vbB8", state["vbB"]), state["gs13"], state["gs2"], state["pnw"], x, ids, tw, xA, xB, y, fix, ssp, out,
  state["vb_flags"], state["vb_dbg"], state["vb_xslot"] if _VL.get("VL_XPRE") else _VB_NOX,
  state["vb_xmap"] if _VL.get("VL_XPRE") else _VB_NOX8, ls, nl, POST_NORM_EPS, state["vb_grid"])
 return out
_VM_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#ifndef VM_NOPF
#define VM_NOPF 0
#endif
#ifndef VM_FAR
#define VM_FAR 0
#endif
#ifndef VM_SPL
#define VM_SPL 0
#endif
#ifndef VM_NS
#define VM_NS 4
#endif
#ifndef VM_SLP
#define VM_SLP 0
#endif
#ifndef VM_L2H
#define VM_L2H 0
#endif
#ifndef VM_DBG
#define VM_DBG 0
#endif
#ifndef VM_XPF
#define VM_XPF 1
#endif
#ifndef VM_PDL
#define VM_PDL 0
#endif
#ifndef VM_T16
#define VM_T16 0
#endif
#ifndef VM_NW
#define VM_NW 8
#endif
#ifndef VM_NOCOMP
#define VM_NOCOMP 0
#endif
#ifndef VM_HW
#define VM_HW 0
#endif
#ifndef VM_XZ
#define VM_XZ 0
#endif
#ifndef VM_F1
#define VM_F1 0
#endif
#ifndef VM_FIN
#define VM_FIN 0
#endif
#ifndef VM_FPF
#define VM_FPF 0
#endif
#ifndef VM_WSBL
#define VM_WSBL 0
#endif
#ifndef VM_WSBLK
#define VM_WSBLK 1
#endif
#ifndef VM_S6
#define VM_S6 0
#endif
#ifndef VM_SCV
#define VM_SCV 0
#endif
#ifndef VM_XN
#define VM_XN 0
#endif
#ifndef VM_WPRE
#define VM_WPRE 0
#endif
#ifndef VM_SWP
#define VM_SWP 0
#endif
#ifndef VM_X0
#define VM_X0 0
#endif
#ifndef VM_VJC
#define VM_VJC 0
#endif
#ifndef VM_DQ7
#define VM_DQ7 0
#endif
#ifndef VM_NRBW
#define VM_NRBW 0
#endif
#ifndef VM_FSLP
#define VM_FSLP 1
#endif
#ifndef VM_XS1
#define VM_XS1 0
#endif
#ifndef VM_FM1
#define VM_FM1 0
#endif
#if VM_FM1 && !(VM_F1 && VM_X0 && VM_IL)
#error "VM_FM1 needs F1, X0 and IL"
#endif
#ifndef VM_RR
#define VM_RR 0
#endif
#ifndef VM_QB
#define VM_QB 0
#endif
#ifndef VM_EPX
#define VM_EPX 0
#endif
#ifndef VM_RN
#define VM_RN 0
#endif
#ifndef VM_UP
#define VM_UP 0
#endif
#ifndef VM_UPFC
#define VM_UPFC 0
#endif
#ifndef VM_UPAB
#define VM_UPAB 0
#endif
#ifndef VM_UPGA
#define VM_UPGA 1
#endif
#ifndef VM_UPSM
#define VM_UPSM 2
#endif
#ifndef VM_TG
#define VM_TG 0
#endif
#ifndef VM_TGS
#define VM_TGS 32
#endif
#ifndef VM_SHP
#define VM_SHP 0
#endif
#ifndef VM_HIW
#define VM_HIW 0
#endif
#ifndef VM_IL
#define VM_IL 0
#endif
#ifndef VM_TRG
#define VM_TRG 0
#endif
#ifndef VM_ARV
#define VM_ARV 0
#endif
#ifndef VM_EWI
#define VM_EWI 0
#endif
#ifndef VM_EW
#define VM_EW 0
#endif
#ifndef VM_GB
#define VM_GB 0
#endif
#if VM_ARV && (!VM_HW || VM_WSER || NS > 15)
#error "VM_ARV needs HW, !WSER, NS <= 15"
#endif
#if VM_GB && !(VM_HW && VM_FIN)
#error "VM_GB needs HW and FIN"
#endif
#ifndef VM_WSER
#define VM_WSER 0
#endif
#if VM_WSER && !(VM_VJC && VM_HW)
#error "VM_WSER needs VJC and HW"
#endif
#if VM_VJC && (VM_NW != 8 || VM_T16)
#error "VM_VJC needs NW 8 and !T16"
#endif
#if (VM_F1 || VM_WSBL) && !VM_HW
#error "VM_F1 / VM_WSBL need the helper warp"
#endif
namespace vm {
constexpr int NW = VM_NW, NT = NW * 32, KPW = 64 / NW, CPT = 4096 / NT, NTL = NT + (VM_HW ? 32 : 0), NRB = VM_HW ? 4 : 2;
constexpr int JT = VM_T16 ? 16 : 8, RW = VM_T16 ? 8 : 4, X1P = 64 * KPW + 8;
constexpr int NS = VM_NS;
constexpr int UC = 32768, USC = VM_S6 ? 3072 : 4096, UB = UC + USC;
constexpr int RBA = 512, RBB = 256;
constexpr int MAXR = 256, MAXJ = 64;
constexpr int FL_A = 0, FL_B = 64, FL_X = 128, FL_SS = 160;
constexpr int NFL = FL_SS + MAXR;
static_assert(!VM_WSBL || VM_WSBLK <= NRB, "WSBLK <= NRB");

struct P {
	const unsigned char* wA; const unsigned char* wB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
	const __nv_bfloat16* x; const int* ids; const float* tw;
	__nv_bfloat16* inter; float* y; __nv_bfloat16* out; int* flags; unsigned long long* dbg; int* ctr;
	int M, ls, nl; float eps; int zero; int ew;
#if VM_UP
	const unsigned char* wu; __nv_bfloat16* uo;
#endif
#if VM_RN
	const float* rn; float reps;
#endif
};
struct Sm {
	uint64_t full[NS], rf[4], re[4];
	alignas(16) float red[NRB][NW][32][RW];
#if VM_T16
	__nv_bfloat16 x1[NW][8][X1P];
#endif
	int wc[NW][32];
	int off[33], jf[33];
	int jE[MAXJ], jS[MAXJ], jC[MAXJ];
	short ent[MAXR], pos[MAXR];
	float fr[NW][8];
#if VM_SHP
	int rdy[MAXJ];
#endif
	int nJ, last, pre;
	unsigned ec[NS];
	int gen;
};
extern __shared__ __align__(128) unsigned char vsm[];

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ uint4 ldcg4(const void* p) {
	uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ float4 ldcgf4(const float* p) {
	float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t par) {
	asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" :: "r"(su32(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void issue(unsigned char* dst, const unsigned char* src, uint64_t* bar) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(UB) : "memory");
#if VM_L2H
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(su32(dst)), "l"(src), "r"(UB), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
#else
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(su32(dst)), "l"(src), "r"(UB), "r"(su32(bar)) : "memory");
#endif
}
#if VM_UP
__device__ __forceinline__ void issue_up(unsigned char* dst, const unsigned char* src, uint64_t* bar) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(32768) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(su32(dst)), "l"(src), "r"(32768), "r"(su32(bar)) : "memory");
}
#endif
__device__ __forceinline__ void stk_bf16(void* a, __nv_bfloat16 v) {
#if VM_L2H
	asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
	*reinterpret_cast<__nv_bfloat16*>(a) = v;
#endif
}
__device__ __forceinline__ uint32_t tgbad(uint32_t w) { return (~w - 0x00010001u) & w & 0x80008000u; }
__device__ __forceinline__ uint32_t tgbad4(uint4 v) { return tgbad(v.x) | tgbad(v.y) | tgbad(v.z) | tgbad(v.w); }
__device__ __forceinline__ void stk_inter(void* a, __nv_bfloat16 v) {
#if VM_TG
	asm volatile("st.relaxed.gpu.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
	stk_bf16(a, v);
#endif
}
__device__ __forceinline__ void stk_f32(float* a, float v) {
#if VM_L2H
	asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
#else
	*a = v;
#endif
}
__device__ __forceinline__ void relfence() {
#if VM_FAR
	asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
	__threadfence();
#endif
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define VDBG(k) do { if (VM_DBG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtime(); } while (0)

__device__ __forceinline__ uint32_t hm2(uint32_t x, __nv_bfloat162 b) {
	__nv_bfloat162 r = __hmul2_rn(*reinterpret_cast<__nv_bfloat162*>(&x), b); return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dq(uint32_t w, __nv_bfloat162 lo, __nv_bfloat162 hi, uint32_t* a) {
	const uint32_t Pm = 0x81C081C0u;
	a[0] = hm2(w & Pm, lo);
	a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
	a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
	a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool TWO>
__device__ __forceinline__ void unit_mma(const unsigned char* wsl, int warp, int lane, const uint4 (&xr)[2 * KPW],
																				 const __nv_bfloat16* x1r, float* o) {
#if VM_NOCOMP
	{
		const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wsl + ((warp * KPW) * 32 + lane) * 16);
#pragma unroll
		for (int i = 0; i < 8; ++i) o[i] = (float)(w0 & 1u) * 1e-30f;
		return;
	}
#endif
#if VM_S6
	static_assert(KPW == 8, "S6 vm units: one warp = one 2-stage S6 chunk");
	uint2 s6w; uint32_t s6z;
	asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s6w.x), "=r"(s6w.y) : "r"(su32(wsl + UC + warp * 384 + lane * 8)) : "memory");
	asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s6z) : "r"(su32(wsl + UC + warp * 384 + 256 + lane * 4)) : "memory");
	const uint32_t s6n = ((s6w.x << 4) & 0x00F000F0u) | ((s6w.y << 8) & 0xFF0FFF0Fu);
	const uint32_t s6t = (s6n & 0x0C000C00u) | ((s6z << 12) & 0xF3FFF3FFu);
#elif VM_SCV
	uint2 scv[(KPW + 3) / 4];
#pragma unroll
	for (int i = 0; i < (KPW + 3) / 4; ++i)
		asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(scv[i].x), "=r"(scv[i].y)
								 : "r"(su32(wsl + UC + ((((warp * KPW) >> 2) + i) * 32 + lane) * 8)) : "memory");
#endif
#if VM_WPRE
	uint4 wpre[KPW];
#pragma unroll
	for (int k = 0; k < KPW; ++k)
		if (k < VM_WPRE)
			asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wpre[k].x), "=r"(wpre[k].y), "=r"(wpre[k].z), "=r"(wpre[k].w)
									 : "r"(su32(wsl + ((warp * KPW + k) * 32 + lane) * 16)) : "memory");
#endif
	float acc[4][4], ac1[2][4];
#pragma unroll
	for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
	for (int i = 0; i < 2; ++i) ac1[i][0] = ac1[i][1] = ac1[i][2] = ac1[i][3] = 0.f;
#if VM_SWP
	if constexpr (!TWO) {
#if VM_S6
#define VM_S6SG(k) ((((k) >> 2) == 0) ? ((((k) & 1) ? (((((k) & 3) < 2 ? s6w.x : s6w.y) & 0xFC00FC00u) >> 6) + 0x7C007C00u\
																								 : ((((k) & 3) < 2 ? s6w.x : s6w.y) & 0x03F003F0u) | 0x7C007C00u)) \
										 : ((((k) & 3) < 2) ? (((k) & 1) ? ((s6z & 0xFC00FC00u) >> 6) + 0x7C007C00u : (s6z & 0x03F003F0u) | 0x7C007C00u) \
																				 : (((k) & 1) ? ((s6t & 0xFC00FC00u) >> 6) + 0x7C007C00u : (s6n & 0x03F003F0u) | 0x7C007C00u)))
#elif VM_SCV
#define VM_SCK(k) scv[(k) >> 2]
#else
#define VM_SCK(k) (*reinterpret_cast<const uint2*>(wsl + UC + ((((warp * KPW) + (k)) >> 2) * 32 + lane) * 8))
#endif
#if VM_S6
#define VM_SGK(k) const uint32_t sg_ = VM_S6SG(k)
#else
#define VM_SGK(k) const uint2 sc_ = VM_SCK(k); \
			const uint32_t sw_ = ((((k) & 3) < 2) ? sc_.x : sc_.y) >> (16 * ((k) & 1)); \
			const uint32_t sg_ = __byte_perm(sw_, 0, 0x4140) * 16u + 0x76007600u
#endif
#define VM_DQK(k, A) do { \
			const uint4 w_ = *reinterpret_cast<const uint4*>(wsl + ((warp * KPW + (k)) * 32 + lane) * 16); \
			VM_SGK(k); \
			const __nv_bfloat162 S2_ = *reinterpret_cast<const __nv_bfloat162*>(&sg_); \
			const __nv_bfloat162 lo_ = __low2bfloat162(S2_), hi_ = __high2bfloat162(S2_); \
			dq(w_.x, lo_, hi_, A[0]); dq(w_.y, lo_, hi_, A[1]); dq(w_.z, lo_, hi_, A[2]); dq(w_.w, lo_, hi_, A[3]); } while (0)
#define VM_MMK(k, A) do { \
			mma(acc[0], A[0], xr[2 * (k)].x, xr[2 * (k)].y); mma(acc[1], A[1], xr[2 * (k)].z, xr[2 * (k)].w); \
			mma(acc[2], A[2], xr[2 * (k) + 1].x, xr[2 * (k) + 1].y); mma(acc[3], A[3], xr[2 * (k) + 1].z, xr[2 * (k) + 1].w); } while (0)
		uint32_t pa[4][4], pb[4][4];
		VM_DQK(0, pa);
#pragma unroll
		for (int k = 0; k < KPW; k += 2) {
			VM_DQK(k + 1, pb);
			VM_MMK(k, pa);
			if (k + 2 < KPW) VM_DQK(k + 2, pa);
			VM_MMK(k + 1, pb);
		}
#undef VM_DQK
#undef VM_MMK
#undef VM_SGK
#if VM_S6
#undef VM_S6SG
#else
#undef VM_SCK
#endif
	} else {
#endif
#pragma unroll
	for (int k = 0; k < KPW; ++k) {
		const int G = warp * KPW + k;
#if VM_WPRE
		uint4 w;
		if (k < VM_WPRE) w = wpre[k];
		else asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(su32(wsl + (G * 32 + lane) * 16)) : "memory");
#else
		const uint4 w = *reinterpret_cast<const uint4*>(wsl + (G * 32 + lane) * 16);
#endif
#if VM_S6

		uint32_t sg;
		if ((k >> 2) == 0) {
			const uint32_t ww = (k & 3) < 2 ? s6w.x : s6w.y;
			sg = (k & 1) ? (((ww & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((ww & 0x03F003F0u) | 0x7C007C00u);
		} else if ((k & 3) < 2) {
			sg = (k & 1) ? (((s6z & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((s6z & 0x03F003F0u) | 0x7C007C00u);
		} else {
			sg = (k & 1) ? (((s6t & 0xFC00FC00u) >> 6) + 0x7C007C00u) : ((s6n & 0x03F003F0u) | 0x7C007C00u);
		}
#else
#if VM_SCV
		const uint2 sc = scv[k >> 2];
#else
		const uint2 sc = *reinterpret_cast<const uint2*>(wsl + UC + ((G >> 2) * 32 + lane) * 8);
#endif
		uint32_t sw = ((k & 3) < 2) ? sc.x : sc.y;
		sw >>= 16 * (k & 1);
		const uint32_t sg = __byte_perm(sw, 0, 0x4140) * 16u + 0x76007600u;
#endif
		const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
		const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
		uint32_t a[4][4];
		dq(w.x, lo, hi, a[0]); dq(w.y, lo, hi, a[1]); dq(w.z, lo, hi, a[2]); dq(w.w, lo, hi, a[3]);
		mma(acc[0], a[0], xr[2 * k].x, xr[2 * k].y);
		mma(acc[1], a[1], xr[2 * k].z, xr[2 * k].w);
		mma(acc[2], a[2], xr[2 * k + 1].x, xr[2 * k + 1].y);
		mma(acc[3], a[3], xr[2 * k + 1].z, xr[2 * k + 1].w);
		if constexpr (TWO) {
			const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + k * 64), c1 = *reinterpret_cast<const uint4*>(x1r + k * 64 + 8);
			mma(ac1[0], a[0], c0.x, c0.y);
			mma(ac1[1], a[1], c0.z, c0.w);
			mma(ac1[0], a[2], c1.x, c1.y);
			mma(ac1[1], a[3], c1.z, c1.w);
		}
	}
#if VM_SWP
	}
#endif
#pragma unroll
	for (int i = 0; i < 4; ++i) o[i] = acc[0][i] + acc[1][i] + acc[2][i] + acc[3][i];
#pragma unroll
	for (int i = 0; i < 4; ++i) o[4 + i] = ac1[0][i] + ac1[1][i];
}
#if VM_VJC
__device__ __forceinline__ void dqv(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t Pm = 0x81C081C0u;
#if VM_DQ7
	r0 = q & Pm;
	r1 = (q * 16u) & Pm;
	r2 = __funnelshift_l(q, q, 10) & Pm;
	r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
#else
	r0 = q & Pm;
	r1 = __funnelshift_l(q, q, 10) & Pm;
	r2 = __funnelshift_l(q, q, 13) & Pm;
	r3 = ((q & 0x001B001Bu) * 0x1084u) & Pm;
#endif
}
__device__ __forceinline__ uint32_t bm2(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#define VM_SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x76007600u)
__device__ __forceinline__ void unit_vjc(const unsigned char* slot, int warp, int lane, const uint4 (&x0)[2 * KPW], uint32_t k16,
																				 float* o, const uint4* wpre = nullptr, uint4 scp = uint4{}) {
	const uint4 sc = wpre ? scp : *reinterpret_cast<const uint4*>(slot + UC + warp * 512 + lane * 16);
	float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
	float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int c = 0; c < KPW; ++c) {
		const uint4 w = wpre ? wpre[c] : *reinterpret_cast<const uint4*>(slot + (warp * KPW + c) * 512 + lane * 16);
		const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
		const uint32_t sg = VM_SCDK(swd, (c & 1) * 2, k16), sg8 = VM_SCDK(swd, (c & 1) * 2 + 1, k16);
		const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
		const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
													 x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
		for (int st = 0; st < 4; ++st) {
			uint32_t r0, r1, r2, r3;
			dqv(ww[st], r0, r1, r2, r3);
			mma4(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bm2(r0, sg), bm2(r1, sg8), bm2(r2, sg), bm2(r3, sg8),
					 b[2 * st], b[2 * st + 1]);
		}
	}
#pragma unroll
	for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#pragma unroll
	for (int k = 0; k < 4; ++k) { o[k] = acc[k]; o[4 + k] = 0.f; }
}
#endif
__device__ __forceinline__ void epi_unit(const P& p, const Sm& S, int bb, bool PB, int j, int rb, int lane, uint64_t* rel,
																				 bool pre = false, float pgs = 0.f, float pw0 = 0.f, float pw8 = 0.f, float rsc = 1.f) {
	const int g = lane >> 2, qd = lane & 3;
	const int cnt = VM_FM1 ? 1 : S.jC[j], js = S.jS[j], e = p.ls + S.jE[j];
	const int ntl = cnt > 8 ? 2 : 1;
	float4 sm[RW / 4];
#pragma unroll
	for (int t = 0; t < RW / 4; ++t) {
		sm[t] = make_float4(0.f, 0.f, 0.f, 0.f);
		if (t < ntl) {
#pragma unroll
			for (int w = 0; w < NW; ++w) {
				const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4 * t]);
				sm[t].x += v.x; sm[t].y += v.y; sm[t].z += v.z; sm[t].w += v.w;
			}
		}
	}
	if (rel != nullptr) {
		__syncwarp();
		if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(rel)) : "memory");
	}
	if (!PB) {
#if VM_RN
		const float gsc = __ldg(p.gsA + e) * 128.0f * rsc;
#else
		const float gsc = __ldg(p.gsA + e) * 128.0f;
#endif
#pragma unroll
		for (int t = 0; t < RW / 4; ++t)
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int tk = 8 * t + 2 * qd + h;
				if (tk < cnt) {
					const float gt = (h ? sm[t].y : sm[t].x) * gsc, up = (h ? sm[t].w : sm[t].z) * gsc;
					stk_inter(p.inter + (size_t)(js + tk) * 4096 + rb * 8 + g, __float2bfloat16_rn((VM_EPX ? __fdividef(gt, 1.f + __expf(-gt)) : gt / (1.f + __expf(-gt))) * up));
				}
			}
	} else {
		const int n0 = rb * 16 + g;
		const float gsc = (pre ? pgs : __ldg(p.gsB + e)) * 128.0f;
		const float w0 = pre ? pw0 : 1.f + __bfloat162float(p.pnw[n0]), w8 = pre ? pw8 : 1.f + __bfloat162float(p.pnw[n0 + 8]);
#pragma unroll
		for (int t = 0; t < RW / 4; ++t)
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int tk = 8 * t + 2 * qd + h;
				if (tk < cnt) {
					stk_f32(p.y + (size_t)(js + tk) * 4096 + n0, (h ? sm[t].y : sm[t].x) * gsc * w0);
					stk_f32(p.y + (size_t)(js + tk) * 4096 + n0 + 8, (h ? sm[t].w : sm[t].z) * gsc * w8);
				}
#if VM_FIN
				{
					const float a0 = (h ? sm[t].y : sm[t].x) * gsc * w0, a1 = (h ? sm[t].w : sm[t].z) * gsc * w8;
					float sq = a0 * a0 + a1 * a1;
					sq += __shfl_xor_sync(0xffffffffu, sq, 4);
					sq += __shfl_xor_sync(0xffffffffu, sq, 8);
					sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if VM_GB
					if (g == 0 && tk < cnt) atomicAdd(reinterpret_cast<float*>(p.ctr + 4 + (S.gen & 1) * MAXR) + js + tk, sq);
#else
					if (g == 0 && tk < cnt) atomicAdd(reinterpret_cast<float*>(p.flags + FL_SS) + js + tk, sq);
#endif
				}
#endif
			}
	}
}

__global__ void __launch_bounds__(NTL, 1) vm_kernel(P p) {
	Sm& S = *reinterpret_cast<Sm*>(vsm);
	unsigned char* ring = vsm + ((sizeof(Sm) + 127) / 128) * 128;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	if (VM_FM1) p.M = 1;
	const int G = VM_FM1 ? 132 : (int)gridDim.x, c = blockIdx.x;
#if !VM_FM1
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
	VDBG(0);
	if (VM_EW && p.ew == 2) {
		if (lane == 0) { while (ld_acq(p.ctr + 516) == 0) { __nanosleep(32); } }
		__syncwarp();
	}
#if VM_PDL
	asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#if VM_F1
	if (warp == NW) {
		const int E8 = p.M * 8;
		const int ev0 = lane < E8 ? (VM_EW ? __ldcg(p.ids + lane) : __ldg(p.ids + lane)) : -1, ev1 = lane + 32 < E8 ? (VM_EW ? __ldcg(p.ids + lane + 32) : __ldg(p.ids + lane + 32)) : -1;
		if (lane == 0) {
			for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.full + k)));
			for (int k = 0; k < 4; ++k) {
				asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.rf + k)));
				asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.re + k)));
			}
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		}
		uint32_t m = 0;
		{ const int e = ev0 - p.ls; if (lane < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
		{ const int e = ev1 - p.ls; if (lane + 32 < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
		m = __reduce_or_sync(0xffffffffu, m);
		if (lane == 0) {
			const int NA1 = __popc(m) * RBA;
			const int v0 = ((VM_QB & 1) && !VM_IL) ? c * (NA1 / G) + min(c, NA1 % G) : (int)((long long)NA1 * c / G),
								v1 = ((VM_QB & 1) && !VM_IL) ? v0 + NA1 / G + (c < NA1 % G ? 1 : 0) : (int)((long long)NA1 * (c + 1) / G);
			const int n = p.M <= JT ? min(VM_F1, min(NS, VM_IL ? (c < NA1 ? (NA1 - 1 - c) / G + 1 : 0) : v1 - v0)) : 0;
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			for (int i = 0; i < n; ++i) {
				const int v = VM_IL ? c + i * G : v0 + i, e = (int)__fns(m, 0, (v >> 9) + 1);
				issue(ring + i * UB, p.wA + ((size_t)(p.ls + e) * RBA + (v & 511)) * (size_t)UB, S.full + i);
			}
			S.pre = n > 0 ? n : 0;
		}
		if (VM_FM1) {
			const int row = __popc(m & ((1u << lane) - 1u));
			S.off[lane] = row; S.jf[lane] = row;
			if (m & (1u << lane)) { S.jE[row] = lane; S.jS[row] = row; S.jC[row] = 1; S.ent[row] = 0; }
			if (lane == 0) { const int n1 = __popc(m); S.nJ = n1; S.off[32] = n1; S.jf[32] = n1; }
			if (lane < 8) { const int e = ev0 - p.ls; S.pos[lane] = (e >= 0 && e < p.nl) ? (short)__popc(m & ((1u << e) - 1u)) : (short)-1; }
		}
	}
	if (false) {
#else
	if (tid == 0) {
#endif
		for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.full + k)));
		for (int k = 0; k < 4; ++k) {
			asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.rf + k)));
			asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.re + k)));
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	uint4 xr[2 * KPW];
	int x0j = -1;
#if VM_X0
	int x0e0 = -1, x0e1 = -1;
	if (VM_FM1) {
		if (warp < NW) {
			if (lane < 4) {
				const uint4* xs = reinterpret_cast<const uint4*>(p.x + warp * (64 * KPW) + 16 * lane);
				if (VM_EW) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
				for (int k = 0; k < KPW; ++k) { xr[2 * k] = VM_EW ? __ldcg(xs + k * 8) : __ldg(xs + k * 8); xr[2 * k + 1] = VM_EW ? __ldcg(xs + k * 8 + 1) : __ldg(xs + k * 8 + 1); }
			} else {
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
			}
			x0j = 0;
		}
	} else if (warp < NW && p.M <= JT) {
		const int E8 = p.M * 8, gq = lane >> 2, tq = lane & 3;
		const int e0v = lane < E8 ? __ldcg(p.ids + lane) - p.ls : -1, e1v = lane + 32 < E8 ? __ldcg(p.ids + lane + 32) - p.ls : -1;
		x0e0 = e0v; x0e1 = e1v;
		const bool l0 = e0v >= 0 && e0v < p.nl, l1 = e1v >= 0 && e1v < p.nl;
		const uint32_t m = __reduce_or_sync(0xffffffffu, (l0 ? 1u << e0v : 0u) | (l1 ? 1u << e1v : 0u));
		const int NA1 = __popc(m) * RBA;
		const int v0 = ((VM_QB & 1) && !VM_IL) ? c * (NA1 / G) + min(c, NA1 % G) : (int)((long long)NA1 * c / G),
								v1 = ((VM_QB & 1) && !VM_IL) ? v0 + NA1 / G + (c < NA1 % G ? 1 : 0) : (int)((long long)NA1 * (c + 1) / G);
		if (VM_IL ? c < NA1 : v1 > v0) {
			const int jx = VM_IL ? 0 : v0 >> 9, ex = (int)__fns(m, 0, jx + 1);
			const uint32_t bm0 = __ballot_sync(0xffffffffu, l0 && e0v == ex), bm1 = __ballot_sync(0xffffffffu, l1 && e1v == ex);
			const int c0 = __popc(bm0), cnt = c0 + __popc(bm1);
			if (gq < cnt) {
				const int r = gq < c0 ? (int)__fns(bm0, 0, gq + 1) : 32 + (int)__fns(bm1, 0, gq - c0 + 1);
				const uint4* xs = reinterpret_cast<const uint4*>(p.x + (size_t)(r >> 3) * 4096 + warp * (64 * KPW) + 16 * tq);
#pragma unroll
				if (VM_EW) asm volatile("griddepcontrol.wait;" ::: "memory");
				for (int k = 0; k < KPW; ++k) { xr[2 * k] = VM_EW ? __ldcg(xs + k * 8) : __ldg(xs + k * 8); xr[2 * k + 1] = VM_EW ? __ldcg(xs + k * 8 + 1) : __ldg(xs + k * 8 + 1); }
			} else {
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
			}
			x0j = jx;
		}
	}
#endif
	const int E = p.M * 8;
	int er = -1, rkw = 0;
	unsigned peers = 0;
	if (!VM_FM1 && warp < NW) {
		const int r = tid;
#if VM_X0
		if (r < E) {
			const int e = (p.M <= JT && warp < 2) ? (warp == 0 ? x0e0 : x0e1) : __ldcg(p.ids + r) - p.ls;
			er = (e >= 0 && e < p.nl) ? e : -1;
		}
#else
		if (r < E) { const int e = __ldcg(p.ids + r) - p.ls; er = (e >= 0 && e < p.nl) ? e : -1; }
#endif
		peers = __match_any_sync(0xffffffffu, er);
		rkw = __popc(peers & ((1u << lane) - 1u));
		S.wc[warp][lane] = 0;
		__syncwarp();
		if (er >= 0 && rkw == 0) S.wc[warp][er] = __popc(peers);
	}
#if VM_XPF
	for (int li = c * NT + tid; li < p.M * 64; li += G * NT)
		asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
	if (!VM_FM1) __syncthreads();
	if (!VM_FM1 && warp == 0) {
		int wv[NW], cn = 0;
#pragma unroll
		for (int w = 0; w < NW; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
		const int nj = (cn + JT - 1) / JT;
		int ic = cn, ij = nj;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, ic, d), b = __shfl_up_sync(0xffffffffu, ij, d);
			if (lane >= d) { ic += a; ij += b; }
		}
		const int o = ic - cn, jb = ij - nj;
		S.off[lane] = o; S.jf[lane] = jb;
		int ob = o;
#pragma unroll
		for (int w = 0; w < NW; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }
		for (int q = 0; q < nj; ++q) { S.jE[jb + q] = lane; S.jS[jb + q] = o + JT * q; S.jC[jb + q] = min(JT, cn - JT * q); }
		if (lane == 31) { S.nJ = ij; S.off[32] = ic; S.jf[32] = ij; }
	}
	__syncthreads();
	const int nJ = S.nJ;
	const int NA = nJ * RBA, NB = nJ * RBB;
#if (VM_QB & 1) && !VM_IL
	const int a0 = c * (NA / G) + min(c, NA % G), a1 = a0 + NA / G + (c < NA % G ? 1 : 0);
#else
	const int a0 = (int)((long long)NA * c / G), a1 = (int)((long long)NA * (c + 1) / G);
#endif
#if (VM_QB & 2) && !VM_IL
	const int b0 = c * (NB / G) + max(0, c - (G - NB % G)), b1 = b0 + NB / G + (c >= G - NB % G ? 1 : 0);
#else
	const int b0 = (int)((long long)NB * c / G), b1 = (int)((long long)NB * (c + 1) / G);
#endif
#if VM_IL
	const int nA = c < NA ? (NA - 1 - c) / G + 1 : 0, NBC = c < NB ? (NB - 1 - c) / G + 1 : 0, nTot = nA + NBC;
	auto cle = [&](int x) -> int { return x > c ? (x - c - 1) / G + 1 : 0; };
#define VA(q) (c + (q) * G)
#define VB(q) (c + ((q) - nA) * G)
#else
	const int nA = a1 - a0, NBC = b1 - b0, nTot = nA + NBC;
#define VA(q) (a0 + (q))
#define VB(q) (b0 + (q) - nA)
#endif
	auto src_of = [&](int q) -> const unsigned char* {
		if (q < nA) { const int v = VA(q), j = v >> 9; return p.wA + ((size_t)(p.ls + S.jE[j]) * RBA + (v & 511)) * (size_t)UB; }
		const int v = VB(q), j = v >> 8; return p.wB + ((size_t)(p.ls + S.jE[j]) * RBB + (v & 255)) * (size_t)UB;
  };
	if (tid == 0) {
		for (int k = 0; k < NS; ++k) S.ec[k] = 0u;
#if VM_SHP
		for (int k = 0; k < MAXJ; ++k) S.rdy[k] = 0;
#endif
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		for (int q = VM_F1 ? S.pre : 0; q < NS && q < nTot; ++q) issue(ring + q * UB, src_of(q), S.full + q);
#if VM_UP
		if (p.wu != nullptr && c < 128)
			for (int i = 0; i < 2; ++i)
				if (nTot + i < NS) issue_up(ring + (nTot + i) * UB, p.wu + (size_t)(8 * c + 4 * i) * 8192, S.full + nTot + i);
#endif
	}
	if (VM_FM1) {
	} else if (warp < NW && er >= 0) {
		const int row = S.wc[warp][er] + rkw;
		S.pos[tid] = (short)row; S.ent[row] = (short)tid;
	} else if (warp < NW && tid < E) {
		S.pos[tid] = -1;
	}
	__syncthreads();
	VDBG(1);
	if (VM_EW && warp < NW) asm volatile("griddepcontrol.wait;" ::: "memory");
	const int g = lane >> 2, qd = lane & 3;
#if VM_HW
	if (warp == NW) {
#if VM_RN
		float rnr = 1.f;
		if (p.rn != nullptr) { asm volatile("griddepcontrol.wait;" ::: "memory"); rnr = rsqrtf(__ldcg(p.rn) * (1.f / 4096.f) + p.reps); }
#endif
#if VM_GB
		{
			int gq = 0;
			if (lane == 0) gq = __ldcg(p.ctr);
			gq = __shfl_sync(0xffffffffu, gq, 0);
			if (lane == 0) S.gen = gq;
			__syncwarp();
		}
#endif
		const int Nh = nTot - (VM_WSBL ? min(VM_WSBLK, NBC) : 0);
#pragma unroll 1
		for (int q = 0; q < Nh; ++q) {
			const bool PB = q >= nA;
			const int v = PB ? VB(q) : VA(q);
			const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
			const int bb = q % NRB;
			mbar_wait(S.rf + bb, (uint32_t)((q / NRB) & 1));
#if VM_RN
			epi_unit(p, S, bb, PB, j, rb, lane, S.re + bb, false, 0.f, 0.f, 0.f, rnr);
#else
			epi_unit(p, S, bb, PB, j, rb, lane, S.re + bb);
#endif
			if (!PB) {
#if VM_IL
				if (!VM_TG && (q == nA - 1 || (VA(q + 1) >> 9) != j)) {
					__syncwarp();
					if (lane == 0) { relfence(); atomicAdd(p.flags + FL_A + j, cle(min(NA, (j + 1) * RBA)) - cle(j * RBA)); }
				}
				if (false) {
#else
				if (!VM_TG && q == nA - 1) {
#endif
					if (VM_DBG && lane == 0 && p.dbg) p.dbg[blockIdx.x * 8 + 6] = gtime();
					__syncwarp();
					if (lane == 0) {
						const int jl = (a1 - 1) >> 9;
#if VM_RR
						for (int jj = a0 >> 9; jj <= jl; ++jj)
							asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p.flags + FL_A + jj), "r"(min(a1, (jj + 1) * RBA) - max(a0, jj * RBA)) : "memory");
#else
						relfence();
						for (int jj = a0 >> 9; jj <= jl; ++jj) atomicAdd(p.flags + FL_A + jj, min(a1, (jj + 1) * RBA) - max(a0, jj * RBA));
#endif
						if (VM_DBG && p.dbg) p.dbg[blockIdx.x * 8 + 2] = gtime();
					}
				}
			}
		}
#if VM_WSBL || VM_GB
		if (!VM_GB) __threadfence();
		if (false) {
#else
		__syncwarp();
		if (lane == 0 && NBC > 0) {
			if (!VM_RR || VM_IL) relfence();
#endif
#if VM_IL
			for (int jj = 0; jj < nJ; ++jj) { const int n = cle(min(NB, (jj + 1) * RBB)) - cle(jj * RBB); if (n > 0) atomicAdd(p.flags + FL_B + jj, n); }
#else
			const int jl = (b1 - 1) >> 8;
#if VM_RR && !VM_WSBL && !VM_GB
			for (int jj = b0 >> 8; jj <= jl; ++jj)
				asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p.flags + FL_B + jj), "r"(min(b1, (jj + 1) * RBB) - max(b0, jj * RBB)) : "memory");
#else
			for (int jj = b0 >> 8; jj <= jl; ++jj) atomicAdd(p.flags + FL_B + jj, min(b1, (jj + 1) * RBB) - max(b0, jj * RBB));
#endif
#endif
		}
	} else {
#endif
	int curj = x0j, curph = x0j >= 0 ? 0 : -1;
	auto loadx = [&](bool pb, int jx, uint4 (&dst)[2 * KPW]) {
		const int cnt = VM_FM1 ? 1 : S.jC[jx];
		if (g < cnt) {
			const int rr = S.jS[jx] + g;
			const __nv_bfloat16* row = pb ? p.inter + (size_t)rr * 4096 : p.x + (size_t)(S.ent[rr] >> 3) * 4096;
			const uint4* xs = reinterpret_cast<const uint4*>(row + warp * (64 * KPW) + 16 * qd);
			if (pb) {
#pragma unroll
				for (int k = 0; k < KPW; ++k) { dst[2 * k] = ldcg4(xs + k * 8); dst[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
			} else {
#pragma unroll
				for (int k = 0; k < KPW; ++k) { dst[2 * k] = VM_EW ? __ldcg(xs + k * 8) : __ldg(xs + k * 8); dst[2 * k + 1] = VM_EW ? __ldcg(xs + k * 8 + 1) : __ldg(xs + k * 8 + 1); }
			}
		} else {
#pragma unroll
			for (int k = 0; k < 2 * KPW; ++k) dst[k] = make_uint4(0u, 0u, 0u, 0u);
		}
  };
	(void)loadx;
#if VM_XN
	uint4 xn[2 * KPW];
	int nj = -1, nph = -1;
#endif
#if VM_WSBL
	float lgs = 0.f, lw0 = 0.f, lw8 = 0.f;
	const int qwl = nTot - min(VM_WSBLK, NBC);
#endif
	const unsigned char* wsl = nullptr;
#if VM_SPL
	auto body = [&](auto pbc, const int q) {
		constexpr bool PB = decltype(pbc)::value;
#else
#pragma unroll 1
	for (int q = 0; q < nTot; ++q) {
		const bool PB = q >= nA;
#endif
		const int v = PB ? VB(q) : VA(q);
		const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
		if (j != curj || (int)PB != curph) {
			if (!VM_HW && PB && curph == 0) {
				__syncthreads();
				if (tid == 0) {
					__threadfence();
					const int jl = (a1 - 1) >> 9;
					for (int jj = a0 >> 9; jj <= jl && nA > 0; ++jj)
						atomicAdd(p.flags + FL_A + jj, min(a1, (jj + 1) * RBA) - max(a0, jj * RBA));
				}
				VDBG(2);
			}
			const int prevph = curph, prevj = curj;
			curj = j; curph = PB;
#if VM_XN
			if (nj == j && nph == (int)PB) {
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) xr[k] = xn[k];
			} else
#endif
			if (VM_XS1 && !PB && p.M == 1 && prevph == 0 && (VM_FM1 || S.jC[j] == S.jC[prevj])) {
			} else
			{
			if (PB && !VM_TG) {
#if VM_SHP
				if (lane == 0) {
					int r_;
					asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(r_) : "r"(su32(&S.rdy[j])) : "memory");
					if (!r_) {
						while (ld_acq(p.flags + FL_A + j) < RBA) { if (VM_SLP) __nanosleep(64); }
						asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(&S.rdy[j])), "r"(1) : "memory");
					}
				}
				if (false)
#endif
				if (lane == 0) { while (ld_acq(p.flags + FL_A + j) < RBA) { if (VM_SLP) __nanosleep(64); } }
				__syncwarp();
			}
#if VM_XZ
#if VM_TG
			if (PB) {
				loadx(true, j, xr);
				if (g < S.jC[j]) {
					const uint4* xs0 = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + g) * 4096 + warp * (64 * KPW) + 16 * qd);
					for (;;) {
						uint32_t bm = 0u;
#pragma unroll
						for (int k = 0; k < 2 * KPW; ++k) bm |= (tgbad4(xr[k]) != 0u) ? (1u << k) : 0u;
						if (!bm) break;
						if (VM_TGS) __nanosleep(VM_TGS);
#pragma unroll
						for (int k = 0; k < 2 * KPW; ++k) if ((bm >> k) & 1u) xr[k] = ldcg4(xs0 + (k >> 1) * 8 + (k & 1));
					}
				}
				__syncwarp();
			} else
#endif
			loadx(PB, j, xr);
			}
			if (false) {
#endif
			const int cnt = S.jC[j], rr = S.jS[j] + (g < cnt ? g : 0);
			const __nv_bfloat16* row = PB ? p.inter + (size_t)rr * 4096 : p.x + (size_t)(S.ent[rr] >> 3) * 4096;
			const uint4* xs = reinterpret_cast<const uint4*>(row + warp * (64 * KPW) + 16 * qd);
#if VM_XZ
			if (g < cnt) {
				if (PB) {
#pragma unroll
					for (int k = 0; k < KPW; ++k) { xr[2 * k] = ldcg4(xs + k * 8); xr[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
				} else {
#pragma unroll
					for (int k = 0; k < KPW; ++k) { xr[2 * k] = VM_EW ? __ldcg(xs + k * 8) : __ldg(xs + k * 8); xr[2 * k + 1] = VM_EW ? __ldcg(xs + k * 8 + 1) : __ldg(xs + k * 8 + 1); }
				}
			} else {
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
			}
#else
#pragma unroll
			for (int k = 0; k < KPW; ++k) { xr[2 * k] = ldcg4(xs + k * 8); xr[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
#endif
			}
#if VM_T16
			if (cnt > 8) {
				uint4 tv[2 * KPW];
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) {
					const int i = lane + 32 * k, r = i / (8 * KPW), cc = i % (8 * KPW), r2 = S.jS[j] + (8 + r < cnt ? 8 + r : 0);
					const __nv_bfloat16* row2 = PB ? p.inter + (size_t)r2 * 4096 : p.x + (size_t)(S.ent[r2] >> 3) * 4096;
					tv[k] = ldcg4(reinterpret_cast<const uint4*>(row2 + warp * (64 * KPW)) + cc);
				}
				__syncwarp();
#pragma unroll
				for (int k = 0; k < 2 * KPW; ++k) {
					const int i = lane + 32 * k, r = i / (8 * KPW), cc = i % (8 * KPW);
					*reinterpret_cast<uint4*>(&S.x1[warp][r][cc * 8]) = tv[k];
				}
				__syncwarp();
			}
#endif
		}
#if VM_XN
		if (q + 1 < nTot) {
			const bool PBn = q + 1 >= nA;
			const int vn = PBn ? VB(q + 1) : VA(q + 1), jn = PBn ? (vn >> 8) : (vn >> 9);
			if ((jn != j || PBn != PB) && !(nj == jn && nph == (int)PBn)) {
				bool rdy = !PBn;
				if (PBn) {
					int f = 0;
					if (lane == 0) f = ld_acq(p.flags + FL_A + jn);
					rdy = __shfl_sync(0xffffffffu, f, 0) >= RBA;
				}
				if (rdy) { loadx(PBn, jn, xn); nj = jn; nph = PBn; }
			}
		}
#endif
#if VM_WSBL
		if (warp < VM_WSBLK && PB && q == nTot - 1 - warp) {
			const int n0l = rb * 16 + g;
			lgs = __ldg(p.gsB + p.ls + S.jE[j]);
			lw0 = 1.f + __bfloat162float(p.pnw[n0l]); lw8 = 1.f + __bfloat162float(p.pnw[n0l + 8]);
		}
#endif
		const int sl = q % NS;
#if VM_DBG == 2
		if (tid == 0 && p.dbg && q < 64) p.dbg[132 * 8 + (blockIdx.x * 64 + q) * 3] = gtime();
#endif
		mbar_wait(S.full + sl, (uint32_t)((q / NS) & 1));
#if VM_DBG == 2
		if (tid == 0 && p.dbg && q < 64) p.dbg[132 * 8 + (blockIdx.x * 64 + q) * 3 + 1] = gtime();
#endif
		wsl = ring + sl * UB;
		float o8[8];
#if VM_T16
		const __nv_bfloat16* x1r = &S.x1[warp][g][16 * qd];
		if (S.jC[j] > 8) unit_mma<true>(wsl, warp, lane, xr, x1r, o8); else unit_mma<false>(wsl, warp, lane, xr, x1r, o8);
#else
#if VM_WSER
		{
			uint4 wv[KPW];
#pragma unroll
			for (int c2 = 0; c2 < KPW; ++c2) wv[c2] = *reinterpret_cast<const uint4*>(wsl + (warp * KPW + c2) * 512 + lane * 16);
			const uint4 scv = *reinterpret_cast<const uint4*>(wsl + UC + warp * 512 + lane * 16);
			__syncwarp();
			if (lane == 0) {
				unsigned old;
				asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(su32(&S.ec[sl])) : "memory");
				if (old % NW == NW - 1 && q + NS < nTot) {
					asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					issue(ring + sl * UB, src_of(q + NS), S.full + sl);
				}
			}
			unit_vjc(wsl, warp, lane, xr, 16u + (uint32_t)p.zero, o8, wv, scv);
		}
#elif VM_VJC
		unit_vjc(wsl, warp, lane, xr, 16u + (uint32_t)p.zero, o8);
#else
		unit_mma<false>(wsl, warp, lane, xr, nullptr, o8);
#endif
#endif
#if VM_HW
		const int bq = q % NRB;
		if (VM_NRBW || q >= NRB) mbar_wait(S.re + bq, (uint32_t)(((q / NRB) & 1) ^ 1));
#else
		const int bq = q & 1;
#endif
		*reinterpret_cast<float4*>(&S.red[bq][warp][lane][0]) = make_float4(o8[0], o8[1], o8[2], o8[3]);
#if VM_DBG == 2
		if (tid == 0 && p.dbg && q < 64) { __threadfence_block(); p.dbg[132 * 8 + (blockIdx.x * 64 + q) * 3 + 2] = gtime(); }
#endif
#if VM_T16
		*reinterpret_cast<float4*>(&S.red[bq][warp][lane][4]) = make_float4(o8[4], o8[5], o8[6], o8[7]);
#endif
#if VM_HW && VM_ARV
		{
			const int iw = VM_ARV == 2 ? q % NW : VM_ARV >= 3 ? VM_ARV - 2 : 0;
			bool sy = warp == iw;
#if VM_WSBL
			sy = sy || (q >= qwl && warp < VM_WSBLK);
#endif
			if (sy) asm volatile("barrier.sync %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
			else asm volatile("barrier.arrive %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
			if (warp == iw && lane == 0) {
				if (q + NS < nTot) {
					if (!VM_NOPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					issue(ring + sl * UB, src_of(q + NS), S.full + sl);
				}
#if VM_UP
				else if (p.wu != nullptr && c < 128 && q + NS - nTot < 2) {
					if (!VM_NOPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
					issue_up(ring + sl * UB, p.wu + (size_t)(8 * c + 4 * (q + NS - nTot)) * 8192, S.full + sl);
				}
#endif
#if VM_WSBL
				if (q < qwl)
#endif
				asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
			}
		}
		if (false) {
#elif VM_HW
		asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
		if (tid == 32 * VM_HIW) {
			if (!VM_WSER && q + NS < nTot) {
				if (!VM_NOPF) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				issue(ring + sl * UB, src_of(q + NS), S.full + sl);
			}
#if VM_WSBL
			if (q < qwl)
#endif
			asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
		}
		if (false) {
#else
		__syncthreads();
		if (tid == 0 && q + NS < nTot) {
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			issue(ring + sl * UB, src_of(q + NS), S.full + sl);
		}
		if (warp == (q & 1)) {
#endif
			epi_unit(p, S, q & 1, PB, j, rb, lane, nullptr);
		}
#if VM_SPL
  };
#pragma unroll 1
	for (int q = 0; q < nA; ++q) body(std::false_type{}, q);
	VDBG(7);
#pragma unroll 1
	for (int q = nA; q < nTot; ++q) body(std::true_type{}, q);
#else
	}
#endif
#if VM_WSBL
	if (warp < VM_WSBLK && warp < NBC) {
		const int q = nTot - 1 - warp, v = VB(q);
		epi_unit(p, S, q % NRB, true, v >> 8, v & 255, lane, nullptr, true, lgs, lw0, lw8);
	}
#endif
#if VM_HW
	}
#endif
#if VM_FIN
	constexpr int FSEG = 4096 / (NT * 4);
#endif
#if VM_FIN && VM_FPF
	const bool hasp = c < p.M * FSEG;
	const int tkp = hasp ? c / FSEG : 0;
	int qvp[8];
	float wvp[8];
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
		wvp[s] = qvp[s] >= 0 ? (VM_EW ? __ldcg(p.tw + tkp * 8 + s) : __ldg(p.tw + tkp * 8 + s)) : 0.f;
	}
#endif
	__syncthreads();
#if VM_HW && VM_WSBL && !VM_GB
	if (tid == 0 && NBC > 0) {
		relfence();
#if VM_IL
		for (int jj = 0; jj < nJ; ++jj) { const int n = cle(min(NB, (jj + 1) * RBB)) - cle(jj * RBB); if (n > 0) atomicAdd(p.flags + FL_B + jj, n); }
#else
		const int jl = (b1 - 1) >> 8;
		for (int jj = b0 >> 8; jj <= jl; ++jj) atomicAdd(p.flags + FL_B + jj, min(b1, (jj + 1) * RBB) - max(b0, jj * RBB));
#endif
	}
#endif
#if !VM_HW
	if (tid == 0) {
		__threadfence();
		if (nA > 0 && curph != 1) {
			const int jl = (a1 - 1) >> 9;
			for (int jj = a0 >> 9; jj <= jl; ++jj) atomicAdd(p.flags + FL_A + jj, min(a1, (jj + 1) * RBA) - max(a0, jj * RBA));
		}
		if (b1 > b0) {
			const int jl = (b1 - 1) >> 8;
			for (int jj = b0 >> 8; jj <= jl; ++jj) atomicAdd(p.flags + FL_B + jj, min(b1, (jj + 1) * RBB) - max(b0, jj * RBB));
		}
	}
#endif
	VDBG(3);
#if VM_PDL || VM_TRG
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
#if VM_FIN
#if VM_GB
	if (tid == 0) {
		int* bc = p.ctr + 1 + (S.gen & 1);
		__threadfence();
		const int old = atomicAdd(bc, 1);
		if (old == G - 1) atomicAdd(p.ctr, 1);
		while (ld_acq(bc) < G) { if (VM_FSLP) __nanosleep(32); }
	}
	__syncthreads();
	VDBG(4);
	if (c == 0) {
#if VM_RN
		if (tid == 0 && p.rn != nullptr) *const_cast<float*>(p.rn) = 0.f;
		if (tid == 32 && VM_EW && p.ew == 2) p.ctr[516] = 0;
#endif
		for (int i = tid; i < 64; i += NTL) p.flags[FL_A + i] = 0;
		const int gn = (S.gen + 1) & 1;
		if (tid == 0) p.ctr[1 + gn] = 0;
		for (int i = tid; i < MAXR; i += NTL) p.ctr[4 + gn * MAXR + i] = 0;
	}
	const float* ssv = reinterpret_cast<const float*>(p.ctr + 4 + (S.gen & 1) * MAXR);
#else
	const float* ssv = reinterpret_cast<const float*>(p.flags + FL_SS);
#endif
#if VM_UP
	if (p.wu != nullptr) {
		__nv_bfloat16* xu = reinterpret_cast<__nv_bfloat16*>(&S.red[0][0][0][0]);
#if !VM_UPSM
		int qv[8];
		float rs[8];
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			qv[s] = S.pos[s];
			const float wv = qv[s] >= 0 ? (VM_EW ? __ldcg(p.tw + s) : __ldg(p.tw + s)) : 0.f;
			const float sv = qv[s] >= 0 ? __ldcg(ssv + qv[s]) : 0.f;
			rs[s] = qv[s] >= 0 ? wv * rsqrtf(sv * (1.f / 4096.f) + p.eps) : 0.f;
		}
#endif
#if VM_UPSM
		float4 acc[FSEG];
#pragma unroll
		for (int i = 0; i < FSEG; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#if VM_UPSM == 2
		unsigned lm = 0u;
#pragma unroll
		for (int s = 0; s < 8; ++s) lm |= (S.pos[s] >= 0 ? 1u : 0u) << s;
#pragma unroll 1
		while (lm != 0u && VM_UPAB != 1) {
			const int s0 = __ffs(lm) - 1; lm &= lm - 1u;
			const int s1 = lm ? __ffs(lm) - 1 : -1; if (lm) lm &= lm - 1u;
			const int q0 = S.pos[s0], q1 = s1 >= 0 ? S.pos[s1] : q0;
			const float t0 = VM_EW ? __ldcg(p.tw + s0) : __ldg(p.tw + s0), t1 = VM_EW ? __ldcg(p.tw + (s1 >= 0 ? s1 : s0)) : __ldg(p.tw + (s1 >= 0 ? s1 : s0));
			const float u0 = __ldcg(ssv + q0), u1 = __ldcg(ssv + q1);
			float4 y0[FSEG], y1[FSEG];
#pragma unroll
			for (int i = 0; i < FSEG; ++i) {
				y0[i] = ldcgf4(p.y + (size_t)q0 * 4096 + i * (NT * 4) + (tid & (NT - 1)) * 4);
				y1[i] = ldcgf4(p.y + (size_t)q1 * 4096 + i * (NT * 4) + (tid & (NT - 1)) * 4);
			}
			const float r0 = t0 * rsqrtf(u0 * (1.f / 4096.f) + p.eps), r1 = t1 * rsqrtf(u1 * (1.f / 4096.f) + p.eps);
#pragma unroll
			for (int i = 0; i < FSEG; ++i) { acc[i].x += r0 * y0[i].x; acc[i].y += r0 * y0[i].y; acc[i].z += r0 * y0[i].z; acc[i].w += r0 * y0[i].w; }
			if (s1 >= 0) {
#pragma unroll
				for (int i = 0; i < FSEG; ++i) { acc[i].x += r1 * y1[i].x; acc[i].y += r1 * y1[i].y; acc[i].z += r1 * y1[i].z; acc[i].w += r1 * y1[i].w; }
			}
		}
#else
#pragma unroll 1
		for (int s = 0; s < 8; ++s) {
			const int q = S.pos[s];
			if (q < 0 || VM_UPAB == 1) continue;
			const float r = (VM_EW ? __ldcg(p.tw + s) : __ldg(p.tw + s)) * rsqrtf(__ldcg(ssv + q) * (1.f / 4096.f) + p.eps);
			float4 yv[FSEG];
#pragma unroll
			for (int i = 0; i < FSEG; ++i) yv[i] = ldcgf4(p.y + (size_t)q * 4096 + i * (NT * 4) + (tid & (NT - 1)) * 4);
#pragma unroll
			for (int i = 0; i < FSEG; ++i) { acc[i].x += r * yv[i].x; acc[i].y += r * yv[i].y; acc[i].z += r * yv[i].z; acc[i].w += r * yv[i].w; }
		}
#endif
#pragma unroll
		for (int itm = 0; itm < FSEG; ++itm) {
			const int col = itm * (NT * 4) + (tid & (NT - 1)) * 4;
			if (tid < NT) {
				__nv_bfloat162 o0 = __floats2bfloat162_rn(acc[itm].x, acc[itm].y), o1 = __floats2bfloat162_rn(acc[itm].z, acc[itm].w);
				uint2 ov;
				ov.x = *reinterpret_cast<uint32_t*>(&o0);
				ov.y = *reinterpret_cast<uint32_t*>(&o1);
				*reinterpret_cast<uint2*>(xu + col) = ov;
				if (itm == c) *reinterpret_cast<uint2*>(p.out + col) = ov;
			}
		}
#elif VM_UPFC
		int lr[8], nloc = 0;
		float lrs[8];
#pragma unroll
		for (int s = 0; s < 8; ++s) { lr[s] = 0; lrs[s] = 0.f; }
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			if (qv[s] >= 0) {
#pragma unroll
				for (int j = 0; j < 8; ++j) if (nloc == j) { lr[j] = qv[s]; lrs[j] = rs[s]; }
				++nloc;
			}
		}
		float4 acc[FSEG];
#pragma unroll
		for (int i = 0; i < FSEG; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int b0 = 0; b0 < 8; b0 += 4) {
			if (b0 >= nloc) break;
			float4 yv[4][FSEG];
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int i = 0; i < FSEG; ++i)
					yv[j][i] = b0 + j < nloc ? ldcgf4(p.y + (size_t)lr[b0 + j] * 4096 + i * (NT * 4) + (tid & (NT - 1)) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
			for (int j = 0; j < 4; ++j)
				if (b0 + j < nloc) {
					const float r = lrs[b0 + j];
#pragma unroll
					for (int i = 0; i < FSEG; ++i) { acc[i].x += r * yv[j][i].x; acc[i].y += r * yv[j][i].y; acc[i].z += r * yv[j][i].z; acc[i].w += r * yv[j][i].w; }
				}
		}
#pragma unroll
		for (int itm = 0; itm < FSEG; ++itm) {
			const int col = itm * (NT * 4) + (tid & (NT - 1)) * 4;
			if (tid < NT) {
				__nv_bfloat162 o0 = __floats2bfloat162_rn(acc[itm].x, acc[itm].y), o1 = __floats2bfloat162_rn(acc[itm].z, acc[itm].w);
				uint2 ov;
				ov.x = *reinterpret_cast<uint32_t*>(&o0);
				ov.y = *reinterpret_cast<uint32_t*>(&o1);
				*reinterpret_cast<uint2*>(xu + col) = ov;
				if (itm == c) *reinterpret_cast<uint2*>(p.out + col) = ov;
			}
		}
#else
#pragma unroll 1
		for (int itm = 0; itm < FSEG; ++itm) {
			const int col = itm * (NT * 4) + (tid & (NT - 1)) * 4;
			float4 yv[8];
#pragma unroll
			for (int s = 0; s < 8; ++s) yv[s] = qv[s] >= 0 ? ldcgf4(p.y + (size_t)qv[s] * 4096 + col) : make_float4(0.f, 0.f, 0.f, 0.f);
			float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
			for (int s = 0; s < 8; ++s) {
				if (qv[s] >= 0) { const float r = rs[s]; acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w; }
			}
			if (tid < NT) {
				__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
				uint2 ov;
				ov.x = *reinterpret_cast<uint32_t*>(&o0);
				ov.y = *reinterpret_cast<uint32_t*>(&o1);
				*reinterpret_cast<uint2*>(xu + col) = ov;
				if (itm == c) *reinterpret_cast<uint2*>(p.out + col) = ov;
			}
		}
#endif
		__syncthreads();
		if (c < 128 && warp < 8) {
			const int u = nTot + (warp >> 2);
			if (VM_UPAB != 3) mbar_wait(S.full + u % NS, (uint32_t)((u / NS) & 1));
			const unsigned char* wr = ring + (u % NS) * UB + (warp & 3) * 8192;
#if VM_UPGA
			float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
			for (int j = 0; j < (VM_UPAB == 2 ? 0 : 16); j += 2) {
				const int k = j * 256 + lane * 8;
				const uint4 w4 = *reinterpret_cast<const uint4*>(wr + k * 2), w5 = *reinterpret_cast<const uint4*>(wr + (k + 256) * 2);
				const uint4 x4 = *reinterpret_cast<const uint4*>(xu + k), x5 = *reinterpret_cast<const uint4*>(xu + k + 256);
				const uint32_t wv[8] = {w4.x, w4.y, w4.z, w4.w, w5.x, w5.y, w5.z, w5.w}, xv[8] = {x4.x, x4.y, x4.z, x4.w, x5.x, x5.y, x5.z, x5.w};
#pragma unroll
				for (int h = 0; h < 8; h += 2) {
					a0 = fmaf(__uint_as_float(wv[h] << 16), __uint_as_float(xv[h] << 16), a0);
					a1 = fmaf(__uint_as_float(wv[h] & 0xFFFF0000u), __uint_as_float(xv[h] & 0xFFFF0000u), a1);
					a2 = fmaf(__uint_as_float(wv[h + 1] << 16), __uint_as_float(xv[h + 1] << 16), a2);
					a3 = fmaf(__uint_as_float(wv[h + 1] & 0xFFFF0000u), __uint_as_float(xv[h + 1] & 0xFFFF0000u), a3);
				}
			}
			float a = (a0 + a1) + (a2 + a3);
#else
			float a = 0.f;
#if VM_UPSM
#pragma unroll 1
#else
#pragma unroll 4
#endif
			for (int j = 0; j < (VM_UPAB == 2 ? 0 : 16); ++j) {
				const int k = j * 256 + lane * 8;
				const uint4 w4 = *reinterpret_cast<const uint4*>(wr + k * 2);
				const uint4 x4 = *reinterpret_cast<const uint4*>(xu + k);
				const uint32_t wv4[4] = {w4.x, w4.y, w4.z, w4.w}, xv4[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
				for (int h = 0; h < 4; ++h) {
					a += __uint_as_float(wv4[h] << 16) * __uint_as_float(xv4[h] << 16);
					a += __uint_as_float(wv4[h] & 0xFFFF0000u) * __uint_as_float(xv4[h] & 0xFFFF0000u);
				}
			}
#endif
#pragma unroll
			for (int o2 = 16; o2 > 0; o2 >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o2);
			if (lane == 0) p.uo[8 * c + warp] = __float2bfloat16_rn(a);
		}
	} else
#endif
	for (int it = c; it < p.M * FSEG; it += G) {
		const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + (tid & (NT - 1)) * 4;
		if (!VM_GB && tid < 8) {
			const int r = S.pos[tk * 8 + tid];
			if (r >= 0) {
				int e = 0;
				while (S.off[e + 1] <= r) ++e;
				const int jj = S.jf[e] + (r - S.off[e]) / JT;
				while (ld_acq(p.flags + FL_B + jj) < RBB) { if (VM_SLP && VM_FSLP) __nanosleep(32); }
			}
		}
		if (!VM_GB) { __syncthreads(); VDBG(4); }
		int qv[8];
		float wv[8];
#if VM_FPF
		if (it == c) {
#pragma unroll
			for (int s = 0; s < 8; ++s) { qv[s] = qvp[s]; wv[s] = wvp[s]; }
		} else
#endif
		{
#pragma unroll
			for (int s = 0; s < 8; ++s) { qv[s] = S.pos[tk * 8 + s]; wv[s] = qv[s] >= 0 ? (VM_EW ? __ldcg(p.tw + tk * 8 + s) : __ldg(p.tw + tk * 8 + s)) : 0.f; }
		}
		float sv[8];
		float4 yv[8];
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			sv[s] = qv[s] >= 0 ? __ldcg(ssv + qv[s]) : 0.f;
			yv[s] = qv[s] >= 0 ? ldcgf4(p.y + (size_t)qv[s] * 4096 + col) : make_float4(0.f, 0.f, 0.f, 0.f);
		}
#if VM_TG
		if (tid < NT) {
#pragma unroll
			for (int s = 0; s < 8; ++s)
				if (qv[s] >= 0) *reinterpret_cast<uint2*>(p.inter + (size_t)qv[s] * 4096 + col) = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
		}
#endif
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			if (qv[s] >= 0) {
				const float r = wv[s] * rsqrtf(sv[s] * (1.f / 4096.f) + p.eps);
				acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
			}
		}
		if (tid < NT) {
			__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
			uint2 o;
			o.x = *reinterpret_cast<uint32_t*>(&o0);
			o.y = *reinterpret_cast<uint32_t*>(&o1);
			*reinterpret_cast<uint2*>(p.out + (size_t)tk * 4096 + col) = o;
		}
	}
#else
	for (int t = c; t < p.M; t += G) {
		if (tid < 8) {
			const int r = S.pos[t * 8 + tid];
			if (r >= 0) {
				int e = 0;
				while (S.off[e + 1] <= r) ++e;
				const int jj = S.jf[e] + (r - S.off[e]) / JT;
				while (ld_acq(p.flags + FL_B + jj) < RBB) { }
			}
		}
		__syncthreads();
		VDBG(4);
		const int c0 = (tid & (NT - 1)) * CPT;
		float ps[8];
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			const int r = S.pos[t * 8 + s];
			ps[s] = 0.f;
			if (r >= 0) {
				const float* yr = p.y + (size_t)r * 4096 + c0;
#pragma unroll
				for (int k = 0; k < CPT / 4; ++k) { const float4 a = ldcgf4(yr + 4 * k); ps[s] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
			}
		}
#pragma unroll
		for (int s = 0; s < 8; ++s) {
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) ps[s] += __shfl_xor_sync(0xffffffffu, ps[s], o);
		}
		if (lane == 0 && warp < NW) {
#pragma unroll
			for (int s = 0; s < 8; ++s) S.fr[warp][s] = ps[s];
		}
		__syncthreads();
		float o[CPT];
#pragma unroll
		for (int i = 0; i < CPT; ++i) o[i] = 0.f;
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			const int r = S.pos[t * 8 + s];
			if (r >= 0) {
				float ss = 0.f;
#pragma unroll
				for (int w = 0; w < NW; ++w) ss += S.fr[w][s];
				const float sc = (VM_EW ? __ldcg(p.tw + t * 8 + s) : __ldg(p.tw + t * 8 + s)) * rsqrtf(ss * (1.f / 4096.f) + p.eps);
				const float* yr = p.y + (size_t)r * 4096 + c0;
#pragma unroll
				for (int k = 0; k < CPT / 4; ++k) {
					const float4 a = ldcgf4(yr + 4 * k);
					o[4 * k] += sc * a.x; o[4 * k + 1] += sc * a.y; o[4 * k + 2] += sc * a.z; o[4 * k + 3] += sc * a.w;
				}
			}
		}
		uint4 res[CPT / 8];
		__nv_bfloat16* rbf = reinterpret_cast<__nv_bfloat16*>(res);
#pragma unroll
		for (int i = 0; i < CPT; ++i) rbf[i] = __float2bfloat16_rn(o[i]);
		if (tid < NT) {
			uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)t * 4096 + c0);
#pragma unroll
			for (int i = 0; i < CPT / 8; ++i) dst[i] = res[i];
		}
		__syncthreads();
	}
#endif
	VDBG(5);
#if VM_GB
	return;
#endif
	__syncthreads();
	if (tid == 0) {
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(p.flags + FL_X) : "memory");
		S.last = (old == G - 1);
	}
	__syncthreads();
	if (S.last) {
		for (int i = tid; i < NFL; i += NTL) p.flags[i] = 0;
		if (VM_EW && p.ew == 2 && tid == 0) p.ctr[516] = 0;
#if VM_RN
		if (tid == 0 && p.rn != nullptr) *const_cast<float*>(p.rn) = 0.f;
#endif
	}
}
}

#ifndef VM_XSMB
#define VM_XSMB 0
#endif
static size_t vm_fill(size_t s) {
#if VM_XSMB < 0
	static size_t lim = 0;
	if (lim == 0) {
		int dev = 0, mx = 0;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
		cudaFuncAttributes fa;
		cudaFuncGetAttributes(&fa, vm::vm_kernel);
		lim = (size_t)mx - fa.sharedSizeBytes;
	}
	return lim > s ? lim : s;
#else
	return s + (size_t)VM_XSMB;
#endif
}
static size_t vm_smem() { return ((sizeof(vm::Sm) + 127) / 128) * 128 + (size_t)vm::NS * vm::UB; }

void vm_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
						torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor flags,
						torch::Tensor dbg, torch::Tensor ctr, int64_t ls, int64_t nl, double eps, int64_t ew, int64_t grid, torch::Tensor rn, double reps,
						torch::Tensor wu, torch::Tensor uo) {
	vm::P p;
	p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
	p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
	p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
	p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
	p.flags = flags.data_ptr<int>(); p.dbg = dbg.numel() > 0 ? (unsigned long long*)dbg.data_ptr() : nullptr;
	p.ctr = ctr.data_ptr<int>();
	p.M = (int)x.size(0); p.zero = 0; p.ls = (int)ls; p.nl = (int)nl; p.eps = (float)eps; p.ew = VM_EW ? (int)ew : 0;
	TORCH_CHECK(!VM_FM1 || (p.M == 1 && grid == 132), "FM1 vm build: M == 1 on 132 CTAs only");
#if VM_UP
	p.wu = (wu.numel() && grid >= 128 && x.size(0) == 1) ? (const unsigned char*)wu.data_ptr() : nullptr;
	p.uo = uo.numel() ? (__nv_bfloat16*)uo.data_ptr() : nullptr;
	if (p.uo == nullptr) p.wu = nullptr;
#endif
#if VM_RN
	p.rn = rn.numel() ? rn.data_ptr<float>() : nullptr; p.reps = (float)reps;
#endif
	static bool attr = false;
	const size_t sm = vm_smem();
	const size_t smx = vm_fill(sm);
	if (!attr) { cudaFuncSetAttribute(vm::vm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smx); attr = true; }
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
	if (VM_PDL || p.ew) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(vm::NTL); cfg.dynamicSmemBytes = smx; cfg.stream = st;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = 1;
	cudaLaunchKernelEx(&cfg, vm::vm_kernel, p);
	} else {
	vm::vm_kernel<<<(int)grid, vm::NTL, smx, st>>>(p);
	}
}
'''
_VM_CPP = r"""
void vm_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor flags,
            torch::Tensor dbg, torch::Tensor ctr, int64_t ls, int64_t nl, double eps, int64_t ew, int64_t grid, torch::Tensor rn, double reps,
            torch::Tensor wu, torch::Tensor uo);
"""
_VM_ON = 1
_VM_MAXM = 8
_VM_NS = 3
_VM_XPF = 1
_VM_DBG = 0
_VM_HW = 1
_VM_NW = 8
_VM_NOCOMP = 0
_VM_SLP = 1
_VM_L2H = 1
_VM_T16 = 0
_VM_XZ = 1
_VM_F1 = 2
_VM_FIN = 1
_VM_FPF = 1
_VM_WSBL = 0
_VM_WSBLK = 1
_VM_SCV = 1
_VM_XN = 0
_VM_X0 = 0
_VM_WPRE = 0
_VM_SWP = 1
_VM_SPL = 1
_VM_NOPF = 1
_VM_FAR = 0
_VM_VJC = 0
_VM_DQ7 = 0
_VM_NRBW = 1
_VM_FSLP = 0
_VM_IL = 0
_VM_XS1 = 0
_VM_FM1 = 0
_VM_TRG = 0
_VM_ARV = 0
_VM_EWI = 1
_VM_SHP = 1
_VM_RR = 1
_VM_QB = 1
_VM_EPX = 1
_VM_RN = 0
_VM_UP = 0
_VM_TG = 1
_VM_TGS = 32
_VM_HIW = 7
_VM_EW = 1
_VM_GB = 0
_VM_XSMB = 0
_VM_WSER = 0
_VM_PTXAS = ()
_VM_TMAXM = 4
_VM_T = {"NRBW": 0, "TG": 0, "UP": 1, "RN": 1, "EW": 1, "ARV": 5, "TRG": 1, "XS1": 1, "IL": 1, "NS": 3, "L2H": 1, "X0": 1, "GB": 1, "WSBL": 1, "WSBLK": 1, "FM1": 1, "SCV": 0, "XZ": 0, "FPF": 0, "RR": 0, "XSMB": 65536, "SWP": 0}
_vm_exts = {}
_VM_S6 = 1
_VM_S6M = 1
_vm_s6_on = False
_VM_KNOBS = ("FM1", "TG", "TGS", "UP", "RN", "EPX", "QB", "HIW", "SHP", "RR", "EWI", "EW", "ARV", "TRG", "IL", "NS", "XPF", "DBG", "HW", "T16", "NW", "NOCOMP", "L2H", "SLP", "XZ", "F1", "FIN", "FPF", "WSBL", "WSBLK", "SCV", "XN", "X0", "WPRE", "SWP", "SPL", "NOPF", "FAR", "VJC", "DQ7", "NRBW", "WSER", "FSLP", "GB", "XS1", "XSMB", "S6")
def _vm_s6_jobs():
 if not _VM_S6:
  return []
 return [("vm6t", lambda: _vm_get_ext(True, True))] + ([("vm6m", lambda: _vm_get_ext(False, True))] if _VM_S6M else [])
def _vm_get_ext(tiny=None, s6=None):
 if s6 is None:
  s6 = _vm_s6_on
 if tiny is None:
  import threading
  th = threading.Thread(target=_vm_get_ext, args=(True, s6)) if _VM_TMAXM > 0 else None
  if th is not None:
   th.start()
  r = _vm_get_ext(False, s6)
  if th is not None:
   th.join()
  assert _VM_TMAXM <= 0 or (True, s6) in _vm_exts
  return r
 s6 = bool(s6) and bool(tiny or _VM_S6M)
 if (tiny, s6) not in _vm_exts:
  kv = {k: globals()["_VM_" + k] for k in _VM_KNOBS}
  if tiny:
   kv.update(_VM_T)
  kv["S6"] = 1 if s6 else 0
  _vm_exts[(tiny, s6)] = load_inline(
   name="okc_dl_dvm_h_" + __import__("hashlib").sha1("_".join("%s%d" % (k.lower(), kv[k]) for k in _VM_KNOBS).encode()).hexdigest()[:16] + ("_px%d" % (sum(map(ord, "".join(_VM_PTXAS))) % 10007) if _VM_PTXAS else ""),
   cpp_sources=_VM_CPP, cuda_sources=_VM_SRC, functions=["vm_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"] + ["-DVM_%s=%d" % (k, kv[k]) for k in _VM_KNOBS] + list(_VM_PTXAS),
   verbose=False)
 return _vm_exts[(tiny, s6)]
_S6_B = 96
def _s6_i32(w):
 return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
def _s6_words(v):
 v = v.to(torch.int64)
 lo = (v[..., 0::2, 0] << 4) | (v[..., 1::2, 0] << 10)
 hi = (v[..., 0::2, 1] << 4) | (v[..., 1::2, 1] << 10)
 return lo | (hi << 16)
def _s6_dec(w, u):
 return (((w & 0xFC00FC00) >> 6) + 0x7C007C00) if (u & 1) else ((w & 0x03F003F0) | 0x7C007C00)
def _s6_pack(sp):
 E, RT = sp.shape[0], sp.shape[1]
 flat = sp.reshape(E * RT, 16, 32, 8)
 if int(flat.min()) < _S6_B or int(flat.max()) > _S6_B + 63:
  return None
 outp = torch.empty((E * RT, 3072), dtype=torch.uint8, device=sp.device)
 M32 = 0xFFFFFFFF
 for i in range(0, E * RT, 4096):
  c = flat[i:i + 4096]
  n = c.shape[0]
  v = (c.to(torch.int32) - _S6_B).view(n, 16, 32, 4, 2)
  cc = v.to(torch.int64) + _S6_B
  ref = (((cc[..., 1] << 4) + 0x7600) << 16) | ((cc[..., 0] << 4) + 0x7600)
  ve, vo = v[:, 0::2], v[:, 1::2]
  We, W2 = _s6_words(ve), _s6_words(vo)[..., 0]
  v2, v3 = vo[..., 2, :].to(torch.int64), vo[..., 3, :].to(torch.int64)
  na, nb, nc = v2 & 15, (v2 >> 4) | ((v3 & 3) << 2), v3 >> 2
  W0 = We[..., 0] | na[..., 0] | (na[..., 1] << 16)
  W1 = We[..., 1] | nb[..., 0] | (nb[..., 1] << 16)
  W2 = W2 | nc[..., 0] | (nc[..., 1] << 16)
  decE = torch.stack([_s6_dec(W0 if u < 2 else W1, u) for u in range(4)], -1)
  n6 = (((W0 << 4) & M32) & 0x00F000F0) | (((W1 << 8) & M32) & 0xFF0FFF0F)
  t3 = (n6 & 0x0C000C00) | (((W2 << 12) & M32) & 0xF3FFF3FF)
  decO = torch.stack([_s6_dec(W2, 0), _s6_dec(W2, 1), (n6 & 0x03F003F0) | 0x7C007C00, ((t3 & 0xFC00FC00) >> 6) + 0x7C007C00], -1)
  assert torch.equal(decE, ref[:, 0::2]) and torch.equal(decO, ref[:, 1::2]), "S6 decode not exact"
  pl = _s6_i32(torch.cat([torch.stack([W0, W1], -1).reshape(n, 8, 64), W2], 2))
  outp[i:i + n] = pl.view(torch.uint8).reshape(n, 3072)
 return outp.view(E, RT, 3072)
def _s6_selftest(dev):
 vals = torch.arange(64, dtype=torch.int32, device=dev)
 for slot in range(16):
  v = torch.full((64, 16, 32, 4, 2), 37, dtype=torch.int32, device=dev)
  v[:, slot >> 3, :, (slot >> 1) & 3, slot & 1] = vals[:, None]
  assert _s6_pack((v + _S6_B).to(torch.uint8).view(1, 64, 16, 32, 8)) is not None
def _vm_units6(wp, pl):
 E, RT = wp.shape[0], wp.shape[1]
 return torch.cat((wp.view(torch.uint8).reshape(E, RT, 32768), pl.reshape(E, RT, 3072)), dim=2).contiguous()
def _vm_units(wp, sp):
 E, RT = wp.shape[0], wp.shape[1]
 assert not (_VM_T.get("VJC", _VM_VJC) != _VM_VJC or _VM_T.get("DQ7", _VM_DQ7) != _VM_DQ7), "VJC / DQ7 must be global"
 if not _VM_VJC:
  return torch.cat((wp.view(torch.uint8).reshape(E, RT, 32768), sp.reshape(E, RT, 4096)), dim=2).contiguous()
 assert _VM_NW == 8 and not _VM_T16
 sv = sp.reshape(E, RT, 8, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(E, RT, 4096)
 wv = wp.reshape(E, RT, 8192)
 if _VM_DQ7:
  out = torch.empty_like(wv)
  for e in range(E):
   w = wv[e].to(torch.int64) & 0xFFFFFFFF
   n = torch.zeros_like(w)
   for s, d in enumerate(_VM_DQ7_PERM):
    n |= ((w >> s) & 1) << d
   out[e] = torch.where(n >= 2 ** 31, n - 2 ** 32, n).to(torch.int32)
  wv = out
 return torch.cat((wv.contiguous().view(torch.uint8).reshape(E, RT, 32768), sv), dim=2).contiguous()
_VM_DQ7_PERM = (1, 26, 5, 9, 0, 11, 6, 7, 8, 12, 13, 14, 18, 19, 20, 15, 17, 10, 21, 25, 16, 27, 22, 23, 24, 28, 29, 30, 2, 3, 4, 31)
_VM_NORN = []
def _vm_kernel_fn(data, state, x, ids, tw, M, ls, nl, ew=0, rn=None, wu=None, uo=None):
 if not _VM_NORN:
  _VM_NORN.append(torch.empty(0, dtype=torch.float32, device=x.device))
  _VM_NORN.append(torch.empty(0, dtype=torch.bfloat16, device=x.device))
 tiny = M <= _VM_TMAXM and (not _VM_T.get("FM1", _VM_FM1) or (M == 1 and int(state["vm_grid"]) == 132))
 s6 = bool(state.get("vm_s6", False))
 ext = _vm_get_ext(tiny, s6)
 uA, uB = (state["vmA6"], state["vmB6"]) if (s6 and tiny and not _VM_S6M) else (state["vmA"], state["vmB"])
 dev = x.device
 nr = M * TOP_K
 inter = state["vm_inter"][:nr] if (_VM_TG and not tiny and "vm_inter" in state) else torch.empty((nr, I), dtype=torch.bfloat16, device=dev)
 y = torch.empty((nr, H), dtype=torch.float32, device=dev)
 out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
 ext.vm_run(uA, uB, state["gs13"], state["gs2"], state["pnw"], x, ids, tw, inter, y, out,
  state["vm_flags"], state["vm_dbg"], state["vm_ctr"], ls, nl, POST_NORM_EPS, 2 if (rn is not None and _DM_RNF) else (int(ew) if (ew == 2 and not tiny and _VM_EW) else int(ew and tiny and _VM_T.get("EW", _VM_EW))), state["vm_grid"],
  rn if rn is not None else _VM_NORN[0], RMS_EPS, wu if wu is not None else _VM_NORN[1], uo if uo is not None else _VM_NORN[1])
 return out
_DM_EW2 = 1
_DM_EW = 1
_DM_RN = 1
_DM_UP = 1
_DM_RNF = 0
_DVM = 1
_DVM_MAXM = 8
_DVM_MINM = 1
def _dvm_on(tokens, st):
 return bool(_DVM and _VM_ON and _DVM_MINM <= tokens <= min(_DVM_MAXM, _VM_MAXM) and NLOCAL <= 32 and "vmA" in st)
_VB_FSC = 35072 + 32
_VB_NOX8 = None
_VB_NOX = None
_DM_VB = 1
_DM_VB_MINM = 128
_DM_VB_MAXM = 384
_DM_PROUTE = 1
def _dm_vb_on(tokens, st):
 return bool(_DM_VB and _VB_ON and _DM_VB_MINM <= tokens <= min(_DM_VB_MAXM, 384) and NLOCAL <= 32 and "vbA" in st)
_CFG_OVERRIDE = None
_PDL_OFF = ()
def _pdl_for(M):
 return M not in _PDL_OFF
_FNORM = True
_GY_OFF = False
_GY_F = 0.8
_R8 = 7
_R8_PK = 8
_R8_D16K = 4
_IA_P = 3
_IA_MAXR = 16
def _sib_config(M):
 if M <= 2:
  return 16, 4, 2, 4, 1, 1, 1
 if M <= 8:
  return 16, 4, 1, 4, 1, 1, 1
 if M <= 16:
  return 16, 4, 1, _R8_D16K, 1, 1, 1
 if M <= 64:
  return 16, 4, 1, 2, 1, 1, 1
 if M <= 128:
  return 32, 2, 1, 2, 1, 2, 2
 return 32, 2, 1, 1, 1, 2, 2
def _sib_gy(M, T, MR1, max_items):
 est = NLOCAL * (1 - (1 - 1 / NLOCAL) ** M) + M / T
 gy = min(max_items, int(math.ceil(1.0 * est)) + 2) if MR1 != 1 else max_items if _GY_OFF else min(max_items, int(math.ceil((_GY_F if M >= 8 else 2.0) * est)) + (1 if M >= 8 else 2))
 return gy
from triton.language.extra.cuda import libdevice
_ALOG2E = 1.4426950408889634
_A_INV_FREQ = {}
_A_NUM_SMS = {}
_A_MOD = []
_A_OCC = {}
_A_CNT = {}
_AOVERRIDE = {}
_A_SWFW = {}
_A_SWD4P, _A_W5, _A_SWHP = 17, 1, 1
_K_swf_body = r'''template <int NS, bool PG1, int MERGE, bool PAIR>
__device__ __forceinline__ bool swf_body(const P& p, const SP& sp, const int kvl, const int kvl_r) {
	constexpr int TPC = SWF_TPC(NS), LNS = NS == 128 ? 7 : NS == 64 ? 6 : NS == 32 ? 5 : NS == 16 ? 4 : NS == 8 ? 3 : NS == 4 ? 2 : NS == 2 ? 1 : 0, SLOTS = 16 / NS;
	constexpr int S_V = SWF_S_V(NS), S_TAB = SWF_S_TAB(NS), S_RECV = SWF_S_RECV(NS), S_RLSE = SWF_S_RLSE(NS), S_FLAG = SWF_S_FLAG(NS);
	extern __shared__ __align__(128) uint8_t smem[];
	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	if (MERGE == 0 && sid == 0 && tid < 48) {
		const int grp = b * (p.HKV >> 1) + hp;
		for (int q = tid; q < 48 * SCR_NC; q += 48)
			asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.op + (long)grp * SCR_NC * 16 * SCR_RS) + q * 128));
	}
	SWDST(0);
	const int h = warp & 1, kw = (warp >> 1) * 16;
	const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
	const __nv_bfloat16* qb = p.qkv + (long)b * QS;
	const int row16 = tid >> 4, part4 = tid & 15;
	const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
	const int seq = kvl - 1;
	const int lo = 0;
	const int n = kvl - lo;
	const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
	const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
	const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
	const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
	const int tile0 = end - ntiles * 64, ldend = min(end, seq);
	SWDST(1);
	const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	int rows[TPC][2];
#pragma unroll
	for (int i = 0; i < TPC; i++)
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int pos = tile0 + i * 64 + lkey + 8 * j;
			const bool ok = i < ntiles && pos >= start && pos < ldend;
			int pid_ = -1;
			if (ok) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(pid_) : "l"(ptb + (PG1 ? pos : (pos >> pshift))));
			rows[i][j] = pid_;
		}
	SWDST(13);
	asm volatile("" ::: "memory");
	S3P_ENTRY(sp.trig);
	uint4 qraw[2];
	{
		const uint4* src = reinterpret_cast<const uint4*>(qb + ((hp * 2 + h) * 8 + r) * 64 + 16 * c);
		qraw[0] = src[0]; qraw[1] = src[1];
	}
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = __ldg(p.invf + lane);
	const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
	uint2 graw = make_uint2(0, 0);
	uint32_t graw2 = 0;
	if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(gb + ((hp * 2 + (row16 >> 3)) * 8 + (row16 & 7)) * 64 + part4 * 4);
	if (MERGE == 1 && warp < SLOTS) { const int row = sid + NS * warp; graw2 = *reinterpret_cast<const uint32_t*>(gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + 2 * lane); }
	uint32_t scr_g2a = 0, scr_g2b = 0;
	if (MERGE == 0 && sid < 16) {
		const int rA = sid + NS * warp, rB = sid + NS * (warp + 8);
		if (rA < 16) scr_g2a = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rA) * 64 + 2 * lane);
		if (NS == 1 && rB < 16) scr_g2b = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rB) * 64 + 2 * lane);
	}
	const bool last = sid == NS - 1;
	const int nrow = lane >> 3, npart = lane & 7;
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (last && warp == 6 && lane < 16) {
		kraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
		vraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
		nloc = p.cloc[b];
	}
	const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
	const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
	for (int i = 0; i < TPC; i++) {
		const int tp = tile0 + i * 64;
		const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 8 * j;
			const int pid = rows[i][j];
			const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
			const int pidc = max(pid, 0);
			const unsigned rowi = PG1 ? (unsigned)pidc : (unsigned)(pidc * p.page + ((tp + key) & pmask));
			if (whole) {
				const size_t ro = (size_t)rowi * (unsigned)ROWB;
				cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
			} else if (!(last && i == ntiles - 1 && tp + key >= seq)) {
				const bool ok = pid >= 0;
				const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
				cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	SWDST(9);
	float* tab = reinterpret_cast<float*>(smem + S_TAB);
	(void)tab; (void)invf_t;
	SWDST(2);
	__syncthreads();
	SWDST(3);
	uint32_t qa[4][4];
	{
		float x[16];
		bf8(qraw[0], x); bf8(qraw[1], x + 8);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
		for (int kq = 0; kq < 16; kq++) x[kq] *= rinv;
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
			qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
			qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
			qa[ks][1] = 0u; qa[ks][3] = 0u;
		}
	}
	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last && warp == 6 && lane < 16) {
		float x[8], y[8];
		bf8(kraw, x); bf8(vraw, y);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int kq = 0; kq < 8; kq++) x[kq] *= rinv;
		const float ik = 1.f / ksc, iv = 1.f / vsc;
		nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
		nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
		const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
		*reinterpret_cast<uint2*>(p.kc + off) = nk;
		*reinterpret_cast<uint2*>(p.vc + off) = nv;
	}
	SWDST(4);
	if (kvl != kvl_r) {
		asm volatile("cp.async.wait_all;" ::: "memory");
		__syncthreads();
		return false;
	}
	const float scale = p.sl2 * ksc;
	float acc[8][4], accl[4], mrow = -1e30f;
#pragma unroll
	for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
	accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
	constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;
	static_assert(TPC % STEP == 0, "the ring holds whole steps");
	auto refill = [&](int t, const int (&rr)[2]) {
		const int sl = t % TPC, tp = tile0 + t * 64;
		const bool whole = t < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 8 * j;
			const int pid = rr[j];
			const uint32_t dk = sb + sl * 8192 + koff(key, lch), dv = sb + S_V + sl * 8192 + voff(key, lch);
			const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
			if (whole) {
				const size_t ro = (size_t)rowi * (unsigned)ROWB;
				cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
			} else if (!(last && t == ntiles - 1 && tp + key >= seq)) {
				const bool ok = pid >= 0;
				const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
				cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	};
	if (ntiles <= TPC) {
#pragma unroll
	for (int i = 0; i < TPC; i += STEP) {
		cp_wait_n(TPC - STEP - i);
		if (last && warp == 6 && lane < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {
			const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
		}
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
		if (i == 0) SWDST(5);
		if (i >= ntiles) break;
		const int tstart = tile0 + i * 64;
		float s[NTL][4];
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) {
			const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
			const int key = kw + (nt & 1) * 8 + r;
			const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
			const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
		}
		if (i == 0) SWDST(6);
		const bool interior = tstart >= start && i + STEP - 1 < ntiles;
		float mx;
		if (interior) {
			mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
			if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
		} else {
			mx = -1e30f;
#pragma unroll
			for (int nt = 0; nt < NTL; nt++)
#pragma unroll
				for (int e = 0; e < 2; e++) {
					const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
					const bool vis = pos >= start && pos < end;
					const float v = vis ? s[nt][e] : -INFINITY;
					s[nt][e] = v; mx = fmaxf(mx, v);
				}
		}
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
		const float mn = fmaxf(mrow, mx * scale);
		const float al = ex2(mrow - mn);
		mrow = mn;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
		accl[0] *= al; accl[1] *= al;
#pragma unroll
		for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
		if (i == 0) SWDST(7);
#pragma unroll
		for (int kst = 0; kst < STEP; kst++) {
			const uint8_t* V = smem + S_V + (i + kst) * 8192;
			const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
			const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
			const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
			const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
			const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
			const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
			const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
			const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
			const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
			const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
			uint32_t bA[8], bB[8];
			cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
			cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
			uint32_t a[4];
			a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
			a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
			for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
			mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
		}
		if (i == 0) SWDST(8);
		if (i == STEP) SWDST(11);
	}
	} else {
	for (int i = 0; i < ntiles; i += STEP) {
		int nr[STEP][2];
#pragma unroll
		for (int kq = 0; kq < STEP; kq++)
#pragma unroll
			for (int j = 0; j < 2; j++) {
				const int t = i + TPC + kq, pos = tile0 + t * 64 + lkey + 8 * j;
				const bool ok = t < ntiles && pos >= start && pos < ldend;
				nr[kq][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
			}
		cp_wait_n(TPC - STEP);
		if (last && warp == 6 && lane < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {
			const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = (ntiles - 1) % TPC;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
		}
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
		if (i == 0) SWDST(5);
		if (i >= ntiles) break;
		const int tstart = tile0 + i * 64;
		float s[NTL][4];
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) {
			const uint8_t* K = smem + ((i + (nt >> 1)) % TPC) * 8192;
			const int key = kw + (nt & 1) * 8 + r;
			const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
			const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
		}
		if (i == 0) SWDST(6);
		const bool interior = tstart >= start && i + STEP - 1 < ntiles;
		float mx;
		if (interior) {
			mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
			if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
		} else {
			mx = -1e30f;
#pragma unroll
			for (int nt = 0; nt < NTL; nt++)
#pragma unroll
				for (int e = 0; e < 2; e++) {
					const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
					const bool vis = pos >= start && pos < end;
					const float v = vis ? s[nt][e] : -INFINITY;
					s[nt][e] = v; mx = fmaxf(mx, v);
				}
		}
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
		const float mn = fmaxf(mrow, mx * scale);
		const float al = ex2(mrow - mn);
		mrow = mn;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
		accl[0] *= al; accl[1] *= al;
#pragma unroll
		for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
		if (i == 0) SWDST(7);
#pragma unroll
		for (int kst = 0; kst < STEP; kst++) {
			const uint8_t* V = smem + S_V + ((i + kst) % TPC) * 8192;
			const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
			const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
			const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
			const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
			const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
			const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
			const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
			const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
			const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
			const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
			uint32_t bA[8], bB[8];
			cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
			cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
			uint32_t a[4];
			a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
			a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
			for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
			mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
		}
		if (i == 0) SWDST(8);
		if (i == STEP) SWDST(11);
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
#pragma unroll
		for (int kq = 0; kq < STEP; kq++) refill(i + TPC + kq, nr[kq]);
	}
	}
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;");
	__syncthreads();
	float* sm_o = reinterpret_cast<float*>(smem);
	float* sm_m = sm_o + 2 * 4 * 8 * 72;
	float* sm_l = sm_m + 2 * 4 * 8;
	{
		const int slot = h * 4 + (warp >> 1);
		float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
		for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
		if (c == 0) { sm_m[slot * 8 + r] = mrow; sm_l[slot * 8 + r] = accl[0]; }
	}
	__syncthreads();
	const int hh = row16 >> 3, g = row16 & 7;
	float mm = -1e30f;
#pragma unroll
	for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
	float wt[4], lsum = 0.f;
#pragma unroll
	for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
	float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
	{
		const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
		for (int w = 0; w < 4; w++) {
			const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
			o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
		}
	}
	const float inv = lsum > 0.f ? vsc / lsum : 0.f;
	o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
	const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
	const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
	SWDST(14);
	if (MERGE == 0) {
		(void)kvh; (void)hq; (void)sid;
		{ const float Mref_ = 64.f * p.qsf * p.sl2; const int grp_ = b * (p.HKV >> 1) + hp;
			float* acc0 = p.op + (long)grp_ * SCR_NC * 16 * SCR_RS;
			float* accs = acc0 + (sid % SCR_NC) * 16 * SCR_RS;
			const float w_ = lse > -INFINITY ? ex2(lse - Mref_) : 0.f;
			float* stg = reinterpret_cast<float*>(smem + 20480);
			*reinterpret_cast<float4*>(stg + row16 * 68 + 4 * part4) = make_float4(o4.x * w_, o4.y * w_, o4.z * w_, o4.w * w_);
			if (part4 == 0) { stg[row16 * 68 + 64] = w_; stg[row16 * 68 + 65] = 0.f; }
			__syncthreads();
#pragma unroll 1
			for (int i = tid; i < 16 * 22; i += 256) {
				const int rr = i / 22, k = i - rr * 22;
				const float* s = stg + rr * 68 + 3 * k;
				asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(accs + rr * SCR_RS + 4 * k),
										 "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(1.f) : "memory");
			}
			float* xw = reinterpret_cast<float*>(smem + 20480 + 16 * 68 * 4) + warp * (SCR_NC * 22 * 4);
			if (!SCR_RONLY && sid < 16) {
				const int rA = sid + NS * warp;
				if (rA < 16) scr_row(p, sp, acc0 + rA * SCR_RS, b, hp, rA, NS, scr_g2a, xw);
				const int rB = sid + NS * (warp + 8);
				__syncwarp();
				if (NS == 1 && rB < 16) scr_row(p, sp, acc0 + rB * SCR_RS, b, hp, rB, NS, scr_g2b, xw);
			}
		}
		return true;
	}
	return true;
}'''
_K_swg_kernel = _derive(_K_swf_body, [
 (r'''SWF''', r'''SWG'''),
 (r'''pidc''', r'''pid'''),
 (r'''	}
	return true;
''', r'''	}
'''),
 (r'''		(void)kvh; (void)hq; (void)sid;
		{ const float Mref_ = 64.f * p.qsf * p.sl2; const int grp_ = b * (p.HKV >> 1) + hp;
			float* acc0 = p.op + (long)grp_ * SCR_NC * 16 * SCR_RS;
			float* accs = acc0 + (sid % SCR_NC) * 16 * SCR_RS;
			const float w_ = lse > -INFINITY ? ex2(lse - Mref_) : 0.f;
			float* stg = reinterpret_cast<float*>(smem + 20480);
			*reinterpret_cast<float4*>(stg + row16 * 68 + 4 * part4) = make_float4(o4.x * w_, o4.y * w_, o4.z * w_, o4.w * w_);
			if (part4 == 0) { stg[row16 * 68 + 64] = w_; stg[row16 * 68 + 65] = 0.f; }
			__syncthreads();
#pragma unroll 1
			for (int i = tid; i < 16 * 22; i += 256) {
				const int rr = i / 22, k = i - rr * 22;
				const float* s = stg + rr * 68 + 3 * k;
				asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(accs + rr * SCR_RS + 4 * k),
										 "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(1.f) : "memory");
			}
			float* xw = reinterpret_cast<float*>(smem + 20480 + 16 * 68 * 4) + warp * (SCR_NC * 22 * 4);
			if (!SCR_RONLY && sid < 16) {
				const int rA = sid + NS * warp;
				if (rA < 16) scr_row(p, sp, acc0 + rA * SCR_RS, b, hp, rA, NS, scr_g2a, xw);
				const int rB = sid + NS * (warp + 8);
				__syncwarp();
				if (NS == 1 && rB < 16) scr_row(p, sp, acc0 + rB * SCR_RS, b, hp, rB, NS, scr_g2b, xw);
			}
		}
		return true;
''', r'''		const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
		*reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
		if (part4 == 0) p.lp[base] = lse;
		return;
'''),
 (r'''		if (i == STEP) SWDST(11);
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
''', r'''		if (i == STEP) SWDST(11);
		__syncthreads();
'''),
 (r'''			const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = (ntiles - 1) % TPC;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
		}
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
''', r'''			const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = (ntiles - 1) % TPC;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
		}
		__syncthreads();
'''),
 (r'''		cp_wait_n(TPC - STEP);
		if (last && warp == 6 && lane < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {
''', r'''		cp_wait_n(TPC - STEP);
		if (last && tid < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {
'''),
 (r'''t * 64 + lkey + 8 * j;
''', r'''t * 64 + lkey + 32 * j;
'''),
 (r'''		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
''', r'''		__syncthreads();
'''),
 (r'''&& warp == 6 && lane < 16 ''', r'''&& tid < 16 '''),
 (r'''		const bool whole = t < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 8 * j;
''', r'''		const bool whole = t < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 32 * j;
'''),
 (r'''	if (kvl != kvl_r) {
		asm volatile("cp.async.wait_all;" ::: "memory");
		__syncthreads();
		return false;
	}
''', r''''''),
 (r'''	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last && warp == 6 && lane < 16) {
''', r'''	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last && tid < 16) {
'''),
 (r'''			const int pid = max(pid, 0);
''', r''''''),
 (r'''= lkey + 8 * j;''', r'''= lkey + 32 * j;'''),
 (r'''warp == 6 && lane''', r'''tid'''),
 (r'''npart = lane & ''', r'''npart = tid & '''),
 (r'''nrow = lane >>''', r'''nrow = tid >>'''),
 (r'''	uint32_t scr_g2a = 0, scr_g2b = 0;
	if (MERGE == 0 && sid < 16) {
		const int rA = sid + NS * warp, rB = sid + NS * (warp + 8);
		if (rA < 16) scr_g2a = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rA) * 64 + 2 * lane);
		if (NS == 1 && rB < 16) scr_g2b = *reinterpret_cast<const uint32_t*>(gb + (hp * 16 + rB) * 64 + 2 * lane);
	}
''', r''''''),
 (r''' + 8 * j''', r''' + 32 * j'''),
 (r'''lch = lane & ''', r'''lch = tid & '''),
 (r'''3),''', r'''3,'''),
 (r'''kw + (((warp & 1) * 32 + lane)''', r'''tid'''),
 (r'''	if (MERGE == 0 && sid == 0 && tid < 48) {
		const int grp = b * (p.HKV >> 1) + hp;
		for (int q = tid; q < 48 * SCR_NC; q += 48)
			asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.op + (long)grp * SCR_NC * 16 * SCR_RS) + q * 128));
	}
''', r''''''),
 (r'''	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
''', r'''	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int kvl = p.kvlen[b];
'''),
 (r'''__device__ __forceinline__ bool swf_body(const P& p, const SP& sp, const int kvl, const int kvl_r) {
''', r'''__global__ void __launch_bounds__(256, 2) swg_kernel(P p, SP sp) {
'''),
 ])
_K_vr_pv = r'''__device__ __forceinline__ void vr_pv(float* d, float* e, const uint32_t* a, uint64_t desc) {
	asm volatile(
			"{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
			"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
				"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}'''
_K_vr_kernel = r'''template <bool SPEC, bool COOP, bool STM>
__global__ void __launch_bounds__(VR_NT, 2) vr_kernel(const __grid_constant__ VRP p) {
	extern __shared__ __align__(1024) uint8_t vr_raw[];
	uint8_t* sm = vr_raw + ((1024u - (vr_sa(vr_raw) & 1023u)) & 1023u);
	const int split = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
	constexpr int L = 8;
	const int seq_ld = __ldg(p.seq + b);
	int seq = SPEC ? p.max_pages - L : seq_ld;
	for (;;) {
		const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
		const int nkeys = seq + L - lo;
		const int ntl = ((nkeys + 63) >> 6) + p.ns - 1;
		const int chunk = (p.magic ? (int)__umulhi((unsigned)ntl, p.magic) : ntl) << 6;
		int start = lo + split * chunk, end = min(seq + L, start + chunk);
		int nact = (nkeys + chunk - 1) / chunk;
		if (start >= end) {
			if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
			return;
		}
		if (vr_split<false, SPEC, COOP, STM>(p, sm, b, pair, split, start, end, seq, nkeys, nact, SPEC ? seq_ld : seq)) return;
		seq = seq_ld;
	}
}'''
_K_vr2_kernel = _derive(_K_vr_kernel, [
 (r'''false''', r'''true'''),
 (r'''__global__ void __launch_bounds__(VR_NT, 2) vr_kernel(const __grid_constant__ VRP p) {
''', r'''__global__ void __launch_bounds__(512, 1) vr2_kernel(const __grid_constant__ VRP p) {
	S3P_ENTRY(p.trig);
'''),
 ])
_A_CUDA_SRC = (r'''
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#define VFEX(x) (VF_NOEX2 ? fmaf((x), 0.0625f, 0.5f) : ex2(x))
#define VF_DBG 0
#define VF_LONLY 0
#define VF_CONLY 0
#define VF_NOEX2 0
#define VF_NOMMA 0
#define VF_NOCONV 0
#define VF_IDR 1
#define VF_PLAIN 1
#define VF_QKPF 0
#define VF_PPX 0
#define VF_VT2 1
#define VF_EARLYVF 0
#define VF_VT3 1
#define VF_DECV 0
#define VF_ALSKIP 0
__device__ __forceinline__ unsigned long long vf_gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long vf_clk() { long long t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return t; }
#define VF_CTA (((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x))
#define VF_T0() do {} while (0)
#define VF_ACC(a) do {} while (0)
#define VF_WEND() do {} while (0)
#include <type_traits>

static int g_apdl = 3;
#define S3P_ENTRY(trig_) do { asm volatile("griddepcontrol.wait;" ::: "memory"); if (trig_) asm volatile("griddepcontrol.launch_dependents;"); } while (0)
void attn_pdl(int v) { g_apdl = v; }
template <typename... E, typename... A>
static cudaError_t apdl_launch(const cudaLaunchConfig_t* c, void (*k)(E...), A&&... a) {
	cudaLaunchConfig_t l = *c;
	cudaLaunchAttribute at[4];
	for (unsigned i = 0; i < c->numAttrs; i++) at[i] = c->attrs[i];
	at[c->numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[c->numAttrs].val.programmaticStreamSerializationAllowed = 1;
	l.attrs = at; l.numAttrs = c->numAttrs + ((g_apdl & 1) ? 1 : 0);
	return cudaLaunchKernelEx(&l, k, std::forward<A>(a)...);
}

#define BN 64
#define SMALLC 1
#define USE_WG 1
#define NST 4
#define NTHR 128
#define RING (2 * NST * BN * 128)
#define CL_RECV (RING + 2048)
#define CL_RLSE (CL_RECV + 4096)
#define ASMEM (CL_RLSE + 256)

struct P {
	const __nv_bfloat16* qkv; const long long* cloc; const float* invf;
	uint8_t* kc; uint8_t* vc; const int* pt; const int* kvlen;
	const float* ks; const float* vs; float* op; float* lp;
	int pt_stride, HQ, HKV, page, window, nsplit, L; float sl2, qsf;
	int ws;
};
struct SP { __nv_bfloat16* out; unsigned* cnt; int trig; };


__device__ __forceinline__ float ex2c(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cl_sync() {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cl_map(uint32_t a, int rank) {
	uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ float4 cl_ld4(uint32_t a) {
	float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float cl_ld1(uint32_t a) {
	float v; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ void cl_st4(uint32_t a, float4 v) {
	asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void cl_st1(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ void st_async4(uint32_t ra, float4 v, uint32_t rmb) {
	asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rmb) : "memory");
}
__device__ __forceinline__ void st_async1(uint32_t ra, float v, uint32_t rmb) {
	asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "f"(v), "r"(rmb) : "memory");
}
__device__ __forceinline__ void mbar_init1(uint32_t a) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait0(uint32_t a) {
	asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0, 1000000;\n @!p bra LAB_WAIT;\n}" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint2 cl_gate(const P& p, int b, int hp, int sid, int t) {
	const int CS = p.ws, rank = sid % CS, M = 8 * p.L, R = 2 * M;
	const int nmy = (R - rank + CS - 1) / CS, s = t >> 4, d4 = t & 15;
	uint2 g = make_uint2(0, 0);
	if (p.nsplit == CS && s < nmy && s < 8) {
		const int row = rank + s * CS, h = row / M, m = row - h * M, j = m >> 3, hq = (hp * 2 + h) * 8 + (m & 7);
		const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
		g = *reinterpret_cast<const uint2*>(p.qkv + (long)(b * p.L + j) * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4);
	}
	return g;
}
__device__ __forceinline__ void cluster_finish(const P& p, int b, int hp, int sid, int t, const float* recv, const float* rlse, float4 sig) {
	const int CS = p.ws, rank = sid % CS, clu = sid / CS, ncl = p.nsplit / CS;
	const int M = 8 * p.L, R = 2 * M, HKV = p.HKV, RPR = (R + CS - 1) / CS;
	const int s = t >> 4, d4 = t & 15;
	const int nmy = (R - rank + CS - 1) / CS;
	if (s >= nmy) return;
	float l[16];
	float4 o[16];
#pragma unroll
	for (int src = 0; src < 16; src++) {
		if (src < CS) {
			l[src] = rlse[src * RPR + s];
			o[src] = *reinterpret_cast<const float4*>(recv + (src * RPR + s) * 64 + 4 * d4);
		} else { l[src] = -INFINITY; o[src] = make_float4(0.f, 0.f, 0.f, 0.f); }
	}
	float mm = l[0];
#pragma unroll
	for (int src = 1; src < 16; src++) mm = fmaxf(mm, l[src]);
	float wt = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
	for (int src = 0; src < 16; src++) {
		const float w = l[src] > -INFINITY ? ex2c(l[src] - mm) : 0.f;
		wt += w; a0 = fmaf(w, o[src].x, a0); a1 = fmaf(w, o[src].y, a1); a2 = fmaf(w, o[src].z, a2); a3 = fmaf(w, o[src].w, a3);
	}
	const float iw = wt > 0.f ? __fdividef(1.f, wt) : 0.f;
	a0 *= iw; a1 *= iw; a2 *= iw; a3 *= iw;
	const int row = rank + s * CS, h = row / M, m = row - h * M;
	if (ncl == 1) {
		const int j = m >> 3, hq = (hp * 2 + h) * 8 + (m & 7), tok = b * p.L + j;
		float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
		const unsigned msk = (t & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
		for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(msk, ss, k);
		const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		__nv_bfloat162 o0 = __floats2bfloat162_rn(a0 * rr * sig.x, a1 * rr * sig.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(a2 * rr * sig.z, a3 * rr * sig.w);
		uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.op) + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
	} else {
		const long base = ((long)(b * HKV + hp * 2 + h) * ncl + clu) * M + m;
		*reinterpret_cast<float4*>(p.op + base * 64 + 4 * d4) = make_float4(a0, a1, a2, a3);
		if (d4 == 0) p.lp[base] = wt > 0.f ? mm + __log2f(wt) : -INFINITY;
	}
}
__device__ __forceinline__ float4 gate_sig(uint2 g) {
	const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g);
	const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
	return make_float4(__fdividef(1.f, 1.f + __expf(-g0.x)), __fdividef(1.f, 1.f + __expf(-g0.y)),
										 __fdividef(1.f, 1.f + __expf(-g1.x)), __fdividef(1.f, 1.f + __expf(-g1.y)));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
	asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
	uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
	__half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void cp16f(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
	__nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
	__nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void bf8(uint4 u, float* x) {
	const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
	for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
__device__ __forceinline__ float rnd16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ int koff(int key, int chunk) { return key * 128 + ((chunk ^ ((key & 1) << 2)) << 4); }
__device__ __forceinline__ int voff(int key, int chunk) { return key * 128 + ((chunk ^ (((key >> 1) & 3) << 1)) << 4); }

template <bool DEC, bool ROPE, bool PG1>
__global__ void __launch_bounds__(NTHR, DEC ? 3 : 2) attn_kernel(P p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	extern __shared__ __align__(128) uint8_t smem[];
	uint8_t* sk = smem;
	uint8_t* sv = smem + NST * BN * 128;
	float* tab = reinterpret_cast<float*>(smem + RING);
	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	const uint2 cgate = (DEC && p.ws > 1) ? cl_gate(p, b, hp, sid, tid) : make_uint2(0, 0);
	const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
	const int QS = (2 * p.HQ + 2 * HKV) * 64;
	const int M = L * 8;
	const int kvl = p.kvlen[b];
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
	const bool last = blockIdx.x == p.nsplit - 1;
	constexpr int NMT = 2;
	int mt_head[NMT], mt_idx[NMT];
	if (DEC) { mt_head[0] = 0; mt_head[1] = 1; mt_idx[0] = 0; mt_idx[1] = 0; }
	else { mt_head[0] = mt_head[1] = warp >> 1; mt_idx[0] = 2 * (warp & 1); mt_idx[1] = 2 * (warp & 1) + 1; }
	uint4 qraw[NMT][2][2];
#pragma unroll
	for (int t = 0; t < NMT; t++)
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const int m = mt_idx[t] * 16 + r + 8 * hh;
			const int j = m >> 3, g = m & 7;
			if (m < M && !(DEC && hh == 1)) {
				const uint4* src = reinterpret_cast<const uint4*>(p.qkv + (long)(b * L + j) * QS + ((hp * 2 + mt_head[t]) * 8 + g) * 64 + 16 * c);
				qraw[t][hh][0] = src[0]; qraw[t][hh][1] = src[1];
			} else {
				qraw[t][hh][0] = qraw[t][hh][1] = make_uint4(0, 0, 0, 0);
			}
		}
	const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
	const bool hasnew = last && nrow < 2 * L;
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (hasnew) {
		const long tb = (long)(b * L + nj) * QS;
		const int kvh = hp * 2 + nh;
		kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
		vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
		nloc = p.cloc[b * L + nj];
	}
	const int seq = kvl - L;
	const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
	const int n = kvl - lo;
	int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
	const int Tt_ = (n + BN - 1) / BN, q_ = p.nsplit - 1 - sid;
	const int k0_ = (int)(((long long)q_ * Tt_ + p.nsplit - 1) / p.nsplit), k1_ = (int)(((long long)(q_ + 1) * Tt_ + p.nsplit - 1) / p.nsplit);
	const int end = ROPE ? kvl - k0_ * BN : kvl - q_ * chunk;
	const int start = ROPE ? max(lo, kvl - k1_ * BN) : max(lo, end - chunk);
	const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
	const int tile0 = end - ntiles * BN;
	const int ldend = min(end, seq);
	const float scale = p.sl2 * ksc;
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const uint8_t* kbase = p.kc + hp * 128;
	const uint8_t* vbase = p.vc + hp * 128;
	const int lkey = tid >> 3, lch = tid & 7;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	const uint32_t sk_s = (uint32_t)__cvta_generic_to_shared(sk), sv_s = (uint32_t)__cvta_generic_to_shared(sv);

	constexpr int PD = 3;
	int rowr[PD][4];
	auto load_rows = [&](int tile, int* rows) {
#pragma unroll
		for (int i = 0; i < 4; i++) {
			int pos = tile0 + tile * BN + lkey + 16 * i;
			int rw = -1;
			if (tile < ntiles && pos >= start && pos < ldend) {
				if (PG1) rw = __ldg(ptb + pos);
				else rw = __ldg(ptb + (pos >> pshift)) * p.page + (pos & pmask);
			}
			rows[i] = rw;
		}
	};
	auto issue = [&](int tile, const int* rows) {
		if (ROPE ? tile >= ntiles : false) return;
		int st = tile % NST;
		const int tp = tile0 + tile * BN;
		if (ROPE ? (p.window > 0 && tp >= start && tp + BN <= ldend) : false) {
#pragma unroll
			for (int i = 0; i < 4; i++) {
				int key = lkey + 16 * i;
				long ro = (long)rows[i] * ROWB + lch * 16;
				cp16f(sk_s + st * BN * 128 + koff(key, lch), kbase + ro);
				cp16f(sv_s + st * BN * 128 + voff(key, lch), vbase + ro);
			}
		} else {
#pragma unroll
			for (int i = 0; i < 4; i++) {
				int key = lkey + 16 * i;
				int rw = rows[i];
				int bytes = rw >= 0 ? 16 : 0;
				long ro = (long)(rw >= 0 ? rw : 0) * ROWB + lch * 16;
				cp16(sk_s + st * BN * 128 + koff(key, lch), kbase + ro, bytes);
				cp16(sv_s + st * BN * 128 + voff(key, lch), vbase + ro, bytes);
			}
		}
	};

#pragma unroll
	for (int s = 0; s < PD; s++) load_rows(s, rowr[s]);
#pragma unroll
	for (int s = 0; s < NST - 1; s++) {
		issue(s, rowr[0]); asm volatile("cp.async.commit_group;");
#pragma unroll
		for (int k = 0; k < PD - 1; k++)
#pragma unroll
			for (int i = 0; i < 4; i++) rowr[k][i] = rowr[k + 1][i];
		load_rows(s + PD, rowr[PD - 1]);
	}

	if (ROPE) {
		for (int e = tid; e < L * 32; e += NTHR) {
			int j = e >> 5;
			float ang = (float)(seq + j) * invf_t;
			float sn, cs; sincosf(ang, &sn, &cs);
			tab[2 * e] = cs; tab[2 * e + 1] = sn;
		}
		__syncthreads();
	}

	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last) {
		float x[8], y[8];
		bf8(kraw, x); bf8(vraw, y);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		ss += __shfl_xor_sync(0xffffffff, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int i = 0; i < 8; i++) x[i] *= rinv;
		if (ROPE && hasnew) {
#pragma unroll
			for (int k = 0; k < 4; k++) {
				const int e = nj * 32 + npart * 4 + k;
				const float cs = tab[2 * e], sn = tab[2 * e + 1];
				const float a = x[2 * k], bb = x[2 * k + 1];
				x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
			}
		}
		if (hasnew) {
			const float ik = 1.f / ksc, iv = 1.f / vsc;
			nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
			nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
			const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
			*reinterpret_cast<uint2*>(p.kc + off) = nk;
			*reinterpret_cast<uint2*>(p.vc + off) = nv;
		}
	}

	uint32_t qa[NMT][4][4];
	int jrow[NMT][2];
	bool mt_on[NMT];
#pragma unroll
	for (int t = 0; t < NMT; t++) {
		mt_on[t] = mt_idx[t] * 16 < M;
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const int m = mt_idx[t] * 16 + r + 8 * hh;
			const int j = m >> 3;
			jrow[t][hh] = j;
			float x[16];
			const bool on = m < M && !(DEC && hh == 1);
			bf8(qraw[t][hh][0], x); bf8(qraw[t][hh][1], x + 8);
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 16; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffff, ss, 1);
			ss += __shfl_xor_sync(0xffffffff, ss, 2);
			const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int i = 0; i < 16; i++) x[i] = x[i] * rinv * p.qsf;
			if (ROPE && on) {
#pragma unroll
				for (int k = 0; k < 8; k++) {
					const int e = j * 32 + c * 8 + k;
					const float cs = tab[2 * e], sn = tab[2 * e + 1];
					const float a = x[2 * k], bb = x[2 * k + 1];
					x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
				}
			}
			uint32_t w[8];
#pragma unroll
			for (int i = 0; i < 8; i++) w[i] = pack2(rnd16(x[2 * i]), rnd16(x[2 * i + 1]));
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { qa[t][ks][hh] = w[2 * ks]; qa[t][ks][2 + hh] = w[2 * ks + 1]; }
		}
	}

	float acc[NMT][8][4];
	float accl[NMT][4];
	float mrow[NMT][2];
#pragma unroll
	for (int t = 0; t < NMT; t++) {
#pragma unroll
		for (int i = 0; i < 8; i++) { acc[t][i][0] = acc[t][i][1] = acc[t][i][2] = acc[t][i][3] = 0.f; }
		mrow[t][0] = mrow[t][1] = -1e30f; accl[t][0] = accl[t][1] = accl[t][2] = accl[t][3] = 0.f;
	}

	constexpr int NNT = DEC ? 2 : 8;
	const int kw = DEC ? warp * 16 : 0;

	for (int it = 0; it < ntiles; it++) {
		asm volatile("cp.async.wait_group %0;" :: "n"(NST - 2));
		__syncthreads();
		issue(it + NST - 1, rowr[0]);
		asm volatile("cp.async.commit_group;");
#pragma unroll
		for (int k = 0; k < PD - 1; k++)
#pragma unroll
			for (int i = 0; i < 4; i++) rowr[k][i] = rowr[k + 1][i];
		load_rows(it + NST - 1 + PD, rowr[PD - 1]);
		const int st = it % NST;
		uint8_t* K = sk + st * BN * 128;
		uint8_t* V = sv + st * BN * 128;
		if (last && it == ntiles - 1) {
			if (hasnew) {
				const int key = BN - L + nj, ch = nh * 4 + (npart >> 1), sub = (npart & 1) * 8;
				*reinterpret_cast<uint2*>(K + koff(key, ch) + sub) = nk;
				*reinterpret_cast<uint2*>(V + voff(key, ch) + sub) = nv;
			}
			__syncthreads();
		}
		const int tstart = tile0 + it * BN;
		const int tbase = tstart + kw;

		float s[NMT][NNT][4];
#pragma unroll
		for (int t = 0; t < NMT; t++)
#pragma unroll
			for (int nt = 0; nt < NNT; nt++) s[t][nt][0] = s[t][nt][1] = s[t][nt][2] = s[t][nt][3] = 0.f;

		if (DEC) {
#pragma unroll
			for (int nt = 0; nt < NNT; nt++) {
				int key = kw + nt * 8 + r;
#pragma unroll
				for (int t = 0; t < NMT; t++) {
					uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, mt_head[t] * 4 + c));
					uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
					for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[t][nt], qa[t][ks], b0, b1); }
				}
			}
		} else {
			const int h = mt_head[0];
#pragma unroll
			for (int nt = 0; nt < NNT; nt++) {
				int key = nt * 8 + r;
				uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
				uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
				for (int ks = 0; ks < 4; ks++) {
					uint32_t b0, b1; cvt4(kw4[ks], b0, b1);
					mma16816(s[0][nt], qa[0][ks], b0, b1);
					mma16816(s[1][nt], qa[1][ks], b0, b1);
				}
			}
		}

		const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
													(p.window <= 0 || tstart > seq + L - 1 - p.window);
#pragma unroll
		for (int t = 0; t < NMT; t++) {
#pragma unroll
			for (int hh = 0; hh < 2; hh++) {
				float mx = -1e30f;
				if (interior) {
#pragma unroll
					for (int nt = 0; nt < NNT; nt++) mx = fmaxf(mx, fmaxf(s[t][nt][2 * hh], s[t][nt][2 * hh + 1]));
				} else {
					const int qpos = seq + jrow[t][hh];
#pragma unroll
					for (int nt = 0; nt < NNT; nt++)
#pragma unroll
						for (int e = 0; e < 2; e++) {
							int pos = tbase + nt * 8 + 2 * c + e;
							bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
							float v = vis ? s[t][nt][2 * hh + e] : -INFINITY;
							s[t][nt][2 * hh + e] = v;
							mx = fmaxf(mx, v);
						}
				}
				mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
				mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
				float mn = fmaxf(mrow[t][hh], mx * scale);
				float al = ex2(mrow[t][hh] - mn);
				mrow[t][hh] = mn;
#pragma unroll
				for (int nt = 0; nt < NNT; nt++)
#pragma unroll
					for (int e = 0; e < 2; e++) s[t][nt][2 * hh + e] = ex2(fmaf(s[t][nt][2 * hh + e], scale, -mn));
				accl[t][2 * hh] *= al; accl[t][2 * hh + 1] *= al;
#pragma unroll
				for (int i = 0; i < 8; i++) { acc[t][i][2 * hh] *= al; acc[t][i][2 * hh + 1] *= al; }
			}
		}

#pragma unroll
		for (int kst = 0; kst < NNT / 2; kst++) {
			const int kb = kw + kst * 16;
			const int k0 = kb + 2 * c, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
#pragma unroll
			for (int t = 0; t < NMT; t++) {
				if (!DEC && t == 1) break;
				const int h = mt_head[t];
				const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
				uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(k0, ch) + sub);
				uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(k1, ch) + sub);
				uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(k2, ch) + sub);
				uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(k3, ch) + sub);
				uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
				uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
				uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
				uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
				uint32_t bA[8], bB[8];
				cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
				cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
				const int t_end = DEC ? t + 1 : NMT;
#pragma unroll
				for (int tt = t; tt < t_end; tt++) {
					uint32_t a[4];
					a[0] = pack2(s[tt][2 * kst][0], s[tt][2 * kst][1]);
					a[1] = pack2(s[tt][2 * kst][2], s[tt][2 * kst][3]);
					a[2] = pack2(s[tt][2 * kst + 1][0], s[tt][2 * kst + 1][1]);
					a[3] = pack2(s[tt][2 * kst + 1][2], s[tt][2 * kst + 1][3]);
#pragma unroll
					for (int nd = 0; nd < 8; nd++) mma16816(acc[tt][nd], a, bA[nd], bB[nd]);
					mma16816(accl[tt], a, 0x3C003C00u, 0x3C003C00u);
				}
			}
		}
	}
	asm volatile("cp.async.wait_group 0;");
	asm volatile("griddepcontrol.launch_dependents;");
	__syncthreads();

	float lrow[NMT][2];
#pragma unroll
	for (int t = 0; t < NMT; t++) { lrow[t][0] = accl[t][0]; lrow[t][1] = accl[t][2]; }

	if (DEC) {
		float* sm_o = reinterpret_cast<float*>(smem);
		float* sm_m = sm_o + 4 * 2 * 8 * 72;
		float* sm_l = sm_m + 4 * 2 * 8;
#pragma unroll
		for (int t = 0; t < NMT; t++) {
			float* o = sm_o + ((warp * 2 + t) * 8 + r) * 72 + 2 * c;
#pragma unroll
			for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[t][nd][0], acc[t][nd][1]);
			if (c == 0) { sm_m[(warp * 2 + t) * 8 + r] = mrow[t][0]; sm_l[(warp * 2 + t) * 8 + r] = lrow[t][0]; }
		}
		__syncthreads();
		const int row = tid >> 3, part = tid & 7;
		const int h = row >> 3, g = row & 7;
		float mm = -1e30f;
#pragma unroll
		for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(w * 2 + h) * 8 + g]);
		float wt[4], lsum = 0.f;
#pragma unroll
		for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(w * 2 + h) * 8 + g] - mm); lsum += wt[w] * sm_l[(w * 2 + h) * 8 + g]; }
		const int kvh = hp * 2 + h;
		const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + g;
		float inv = lsum > 0.f ? vsc / lsum : 0.f;
		float4 o0 = make_float4(0, 0, 0, 0), o1 = o0;
#pragma unroll
		for (int w = 0; w < 4; w++) {
			const float* src = sm_o + ((w * 2 + h) * 8 + g) * 72 + part;
			const float4 a0 = make_float4(src[0], src[8], src[16], src[24]), a1 = make_float4(src[32], src[40], src[48], src[56]);
			o0.x += wt[w] * a0.x; o0.y += wt[w] * a0.y; o0.z += wt[w] * a0.z; o0.w += wt[w] * a0.w;
			o1.x += wt[w] * a1.x; o1.y += wt[w] * a1.y; o1.z += wt[w] * a1.z; o1.w += wt[w] * a1.w;
		}
		o0.x *= inv; o0.y *= inv; o0.z *= inv; o0.w *= inv; o1.x *= inv; o1.y *= inv; o1.z *= inv; o1.w *= inv;
		if (p.ws > 1) {
			const int CS = p.ws, myr = sid % CS, RPR = (2 * M + CS - 1) / CS, dr = row % CS, slot = row / CS;
			const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
			const uint32_t ra = cl_map(sb + CL_RECV + ((myr * RPR + slot) * 64 + part * 8) * 4, dr);
			cl_st4(ra, o0); cl_st4(ra + 16, o1);
			if (part == 0) cl_st1(cl_map(sb + CL_RLSE + (myr * RPR + slot) * 4, dr), lsum > 0.f ? mm + __log2f(lsum) : -INFINITY);
		} else {
			float4* dst = reinterpret_cast<float4*>(p.op + base * 64 + part * 8);
			dst[0] = o0; dst[1] = o1;
			if (part == 0) p.lp[base] = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
		}
	} else {
#pragma unroll
		for (int t = 0; t < NMT; t++) {
			if (!mt_on[t]) continue;
			const int kvh = hp * 2 + mt_head[t];
#pragma unroll
			for (int hh = 0; hh < 2; hh++) {
				int m = mt_idx[t] * 16 + r + 8 * hh;
				if (m >= M) continue;
				const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
				float l = lrow[t][hh];
				float inv = l > 0.f ? vsc / l : 0.f;
				float* o = p.op + base * 64;
#pragma unroll
				for (int nd = 0; nd < 8; nd++) { o[8 * (2 * c) + nd] = acc[t][nd][2 * hh] * inv; o[8 * (2 * c + 1) + nd] = acc[t][nd][2 * hh + 1] * inv; }
				if (c == 0) p.lp[base] = l > 0.f ? mrow[t][hh] + __log2f(l) : -INFINITY;
			}
		}
	}
	if (DEC && p.ws > 1) {
		const float4 sig = gate_sig(cgate);
		cl_sync();
		cluster_finish(p, b, hp, sid, tid, reinterpret_cast<const float*>(smem + CL_RECV), reinterpret_cast<const float*>(smem + CL_RLSE), sig);
	}
}


__device__ __forceinline__ void mma16832(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void wg_qk(float* d, const uint32_t* a, uint64_t desc, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void wg_pv(float* d, const uint32_t* a, uint64_t desc, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void wg_qks(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint64_t mkdesc64(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wg_pv72(float* d, const uint32_t* a, uint64_t desc, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ void wg_pv72f8(float* d, const uint32_t* a, uint64_t desc, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
	uint32_t r; __half2 h = __floats2half2_rn(lo, hi);
	asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(*reinterpret_cast<uint32_t*>(&h))); return r;
}
__device__ __forceinline__ void fence36(float* d) {
#pragma unroll
	for (int i = 0; i < 36; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint64_t mkdesc_mn2(uint32_t saddr, uint32_t lbo) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, int bytes) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence32(float* d) {
#pragma unroll
	for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint64_t mkdesc_mn(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(1024 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint2 ld8(const __nv_bfloat16* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void bf4(uint2 u, float* x) {
	const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
	float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]); x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
}
__device__ __forceinline__ int swz(int key, int chunk) { return key * 128 + ((chunk ^ (key & 7)) << 4); }

#define WST 4
#define WT 256
#define VONES 16384
#define WSMEM (2 * WST * 8192 + 16384 + 8192 + 8192 + 2048 + 2048)
#define PTR 8
#define SNS 8
#define SWT 384
#define SLAG 2
#define SPD 3
#define SOFF_V (SNS * 8192)
#define SOFF_VH (2 * SNS * 8192)
#define SOFF_ONES (SOFF_VH + 32768)
#define SOFF_Q (SOFF_ONES + 8192)
#define SOFF_TAB (SOFF_Q + 8192)
#define SOFF_MB (SOFF_TAB + 2048)
#define SSMEM (SOFF_MB + 2 * SNS * 8)
__device__ __forceinline__ void mb_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t a, int ph) {
	uint32_t ok;
	do {
		asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(a), "r"(ph) : "memory");
	} while (!ok);
}
__device__ __forceinline__ void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }

#define NVH 3
#define WS2S 1
#define CWIDE 1
#define PP 1
#define QREG 1
#define W2_SOFF_VH (2 * SNS * 8192)
#define W2_SOFF_ONES (W2_SOFF_VH + NVH * 16384)
#define W2_SOFF_Q (W2_SOFF_ONES + 8192)
#define W2_SOFF_TAB (W2_SOFF_Q + 8192)
#define W2_SOFF_STASH (W2_SOFF_TAB + 2048)
#define W2_SOFF_MB (W2_SOFF_STASH + 2048)
#define W2_SOFF_IDR (W2_SOFF_MB + 256)
#define IDR_SI 520
#define W2_SOFF_MBI (W2_SOFF_IDR + 4 * IDR_SI * 4)
#define W2_SSMEM (W2_SOFF_MBI + 64)
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(SWT, 1) ws2_kernel(P p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	long long vf_wa = 0, vf_wb = 0, vf_wc = 0, vf_first = 0; (void)vf_first;
	extern __shared__ __align__(1024) uint8_t smem[];
	if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
	const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
	float* tab = reinterpret_cast<float*>(smem + W2_SOFF_TAB);
	const uint32_t mbf = sbase + W2_SOFF_MB, mbe = mbf + SNS * 8, mbvf = mbe + SNS * 8, mbve = mbvf + NVH * 8;
	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, c = lane & 3;
	const int wgi = __shfl_sync(0xffffffff, tid >> 7, 0);
	const int wi = __shfl_sync(0xffffffff, tid >> 5, 0);
	const bool prod = wgi == 0;
	const int h = prod ? 0 : wgi - 1, mt = prod ? 0 : (wi & 3);
	const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
	const int QS = (2 * p.HQ + 2 * HKV) * 64;
	const int M = L * 8;
	const int kvl = p.kvlen[b];
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
	const bool last = sid == p.nsplit - 1;
	uint2 qraw[2][4];
	if (!prod) {
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const int j = 2 * mt + hh;
			const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + ((hp * 2 + h) * 8 + r) * 64 + 4 * c;
#pragma unroll
			for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
		}
	}
	const int nrow = tid >> 3, npart = tid & 7, nj = nrow >> 1, nh = nrow & 1;
	const bool hasnew = prod && last && nrow < 2 * L;
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (hasnew) {
		const long tb = (long)(b * L + nj) * QS;
		const int kvh = hp * 2 + nh;
		kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
		vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
		nloc = p.cloc[b * L + nj];
	}
	for (int i = tid; i < NVH * 2 * 128; i += SWT) {
		const int slot = i >> 8, hh2 = (i >> 7) & 1, w = i & 127;
		reinterpret_cast<uint32_t*>(smem + W2_SOFF_VH + slot * 16384 + hh2 * 4608 + 4096)[w] = 0x38383838u;
	}
	if (tid == 0) {
		for (int i = 0; i < SNS; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 256 + 64); }
		for (int i = 0; i < NVH; i++) { mb_init(mbvf + 8 * i, 64); mb_init(mbve + 8 * i, 256); }
		if (VF_IDR) for (int i = 0; i < 4; i++) mb_init(sbase + W2_SOFF_MBI + 8 * i, 64);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	const int seq = kvl - L;
	const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
	const int n = kvl - lo;
	int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
	const int end = kvl - (p.nsplit - 1 - sid) * chunk;
	const int start = max(lo, end - chunk);
	const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
	const int tile0 = end - ntiles * BN;
	const int ldend = min(end, seq);
	constexpr bool IDR = VF_IDR && PG1;
	const int idr_rb = b * p.pt_stride, idr_a = (idr_rb + tile0) & ~3, idr_nch = (ntiles + 7) >> 3;
	const uint32_t mbi = sbase + W2_SOFF_MBI; (void)mbi; (void)idr_a; (void)idr_nch;
	if (ROPE) {
		for (int e = tid; e < L * 32; e += SWT) {
			const int j = e >> 5;
			const float ang = (float)(seq + j) * invf_t;
			float sn, cs; sincosf(ang, &sn, &cs);
			tab[2 * e] = cs; tab[2 * e + 1] = sn;
		}
	}
	fence_async();
	__syncthreads();

	if (prod) {
		if (last) {
			float x[8], y[8];
			bf8(kraw, x); bf8(vraw, y);
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffff, ss, 1);
			ss += __shfl_xor_sync(0xffffffff, ss, 2);
			ss += __shfl_xor_sync(0xffffffff, ss, 4);
			const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int i = 0; i < 8; i++) x[i] *= rinv;
			if (ROPE && hasnew) {
#pragma unroll
				for (int k = 0; k < 4; k++) {
					const int e = nj * 32 + npart * 4 + k;
					const float cs = tab[2 * e], sn = tab[2 * e + 1];
					const float a = x[2 * k], bb = x[2 * k + 1];
					x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
				}
			}
			if (hasnew) {
				const float ik = 1.f / ksc, iv = 1.f / vsc;
				uint2 nk, nv;
				nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
				nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
				const long off = (long)nloc * ROWB + (hp * 2 + nh) * 64 + 8 * npart;
				*reinterpret_cast<uint2*>(p.kc + off) = nk;
				*reinterpret_cast<uint2*>(p.vc + off) = nv;
				reinterpret_cast<uint2*>(smem + W2_SOFF_STASH)[tid] = nk;
				reinterpret_cast<uint2*>(smem + W2_SOFF_STASH + 1024)[tid] = nv;
			}
			asm volatile("bar.sync 1, 128;" ::: "memory");
		}
		if (wi < 2) {
			const int* ptb = p.pt + (long)b * p.pt_stride;
			const int lkey = tid >> 3, lch = tid & 7;
			const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
			const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
			const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
			int swzl[8];
#pragma unroll
			for (int i = 0; i < 8; i++) swzl[i] = swz(lkey + 8 * i, lch);
			int rr[4][8];
			auto ld_pt = [&](int t, int (&q)[8]) {
#pragma unroll
				for (int i = 0; i < 8; i++) {
					const int pos = tile0 + t * BN + lkey + 8 * i;
					const bool ok = t < ntiles && pos >= start && pos < ldend;
					q[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
				}
			};
			if (!IDR) {
#pragma unroll
			for (int j = 0; j < 4; j++) ld_pt(j, rr[j]);
			}
			const int* idr = reinterpret_cast<const int*>(smem + W2_SOFF_IDR);
			for (int tb = 0; tb < ntiles; tb += 4) {
#pragma unroll
				for (int j = 0; j < 4; j++) {
					const int t = tb + j;
					if (t < ntiles) {
						if (t >= SNS) { VF_T0(); mb_wait(mbe + 8 * (t % SNS), ((t / SNS) - 1) & 1); VF_ACC(vf_wa); }
						const int st = t % SNS;
						const int tp = tile0 + t * BN;
						int qd[8];
						if (IDR) {
							const int c = t >> 3;
							if ((t & 7) == 0) { VF_T0(); mb_wait(mbi + 8 * (c & 3), (c >> 2) & 1); VF_ACC(vf_wb); }
							const int* ib = idr + (c & 3) * IDR_SI + (idr_rb + tp - idr_a - 512 * c);
#pragma unroll
							for (int i = 0; i < 8; i++) { const int pos = tp + lkey + 8 * i; qd[i] = (pos >= start && pos < ldend) ? ib[lkey + 8 * i] : -1; }
						} else {
#pragma unroll
							for (int i = 0; i < 8; i++) qd[i] = rr[j][i];
						}
						if (VF_PLAIN && tp >= start && tp + BN <= ldend) {
#pragma unroll
							for (int i = 0; i < 8; i++) {
								const int pos = tp + lkey + 8 * i;
								const unsigned rowi = PG1 ? (unsigned)qd[i] : (unsigned)(qd[i] * p.page + (pos & pmask));
								const size_t ro = (size_t)rowi * (unsigned)ROWB;
								const uint32_t dsm = st * 8192 + swzl[i];
								cp16f(sbase + dsm, kbase + ro);
								cp16f(sbase + SOFF_V + dsm, vbase + ro);
							}
						} else {
#pragma unroll
						for (int i = 0; i < 8; i++) {
							const int pid = qd[i];
							const int pos = tile0 + t * BN + lkey + 8 * i;
							const bool ok = pid >= 0;
							const unsigned rowi = ok ? (PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask))) : 0u;
							const size_t ro = (size_t)rowi * (unsigned)ROWB;
							const uint32_t dsm = st * 8192 + swzl[i];
							cp16(sbase + dsm, kbase + ro, ok ? 16 : 0);
							cp16(sbase + SOFF_V + dsm, vbase + ro, ok ? 16 : 0);
						}
						}
						if (!IDR) ld_pt(t + 4, rr[j]);
						asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
					}
				}
			}
			asm volatile("cp.async.wait_all;" ::: "memory");
		} else {
			const int key = tid - 64;
			const int need_lo = idr_rb + start, need_hi = idr_rb + ldend, ptot = gridDim.y * p.pt_stride;
			const bool ptal = (reinterpret_cast<size_t>(p.pt) & 15) == 0;
			auto idfill = [&](int c) {
				for (int g = key; g < 129; g += 64) {
					const int G = idr_a + 512 * c + 4 * g;
					const uint32_t dst = sbase + W2_SOFF_IDR + (c & 3) * (IDR_SI * 4) + 16 * g;
					if (G + 4 <= need_lo || G >= need_hi) continue;
					if (ptal && G >= 0 && G + 4 <= ptot) cp16f(dst, p.pt + G);
					else {
#pragma unroll
						for (int e = 0; e < 4; e++) { const int a2 = G + e; if (a2 >= need_lo && a2 < need_hi) cp4(dst + 4 * e, p.pt + a2, 4); }
					}
				}
				asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbi + 8 * (c & 3)) : "memory");
			};
			if (IDR) { for (int c = 0; c < min(idr_nch, 4); c++) idfill(c); }
			for (int u = 0; u < ntiles; u++) {
				const int st = u % SNS, vs = u % NVH;
				{ VF_T0(); mb_wait(mbf + 8 * st, (u / SNS) & 1); VF_ACC(vf_wa); }
				if (IDR && (u & 7) == 7 && (u >> 3) + 4 < idr_nch) idfill((u >> 3) + 4);
				if (VF_EARLYVF) mb_arrive(mbvf + 8 * vs);
				if (u >= NVH) { VF_T0(); mb_wait(mbve + 8 * vs, ((u / NVH) - 1) & 1); VF_ACC(vf_wb); }
				if (last && u == ntiles - 1) {
					for (int e = key; e < 16 * L; e += 64) {
						const int rj = (e >> 3) >> 1, rh = (e >> 3) & 1, rp = e & 7;
						const int k2 = BN - L + rj, ch = rh * 4 + (rp >> 1), sub = (rp & 1) * 8;
						*reinterpret_cast<uint2*>(smem + st * 8192 + swz(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W2_SOFF_STASH)[e];
						*reinterpret_cast<uint2*>(smem + SOFF_V + st * 8192 + swz(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W2_SOFF_STASH + 1024)[e];
					}
					asm volatile("bar.sync 5, 64;" ::: "memory");
				}
				const uint8_t* V = smem + SOFF_V + st * 8192;
				uint8_t* vb = smem + W2_SOFF_VH + vs * 16384;
				if (!VF_LONLY && !VF_NOCONV) {
					const int hv = (tid >> 5) - 2, T = tid & 31, ri = T & 7, mi = T >> 3;
					const uint32_t src = sbase + SOFF_V + st * 8192, dst = sbase + W2_SOFF_VH + vs * 16384 + hv * 4608;
#pragma unroll
					for (int n = 0; n < 8; n++) {
						const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, ch = 4 * hv + 2 * (n & 1) + (mi >> 1);
						uint32_t r0, r1, r2, r3;
						asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((ch ^ ri) << 4)) : "memory");
						const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
						const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
						const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), q = n >> 1;
						asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((q ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
					}
				}
				fence_async();
				if (!VF_EARLYVF) mb_arrive(mbvf + 8 * vs);
				mb_arrive(mbe + 8 * st);
			}
		}
		VF_WEND();
		asm volatile("griddepcontrol.launch_dependents;");
		return;
	}


	uint8_t* qs = smem + W2_SOFF_Q;
	uint32_t qa[2][4];
#pragma unroll
	for (int hh = 0; hh < 2; hh++) {
		const int j = 2 * mt + hh;
		float x[16];
#pragma unroll
		for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int i = 0; i < 16; i++) x[i] *= rinv;
		if (ROPE && j < L) {
#pragma unroll
			for (int q = 0; q < 4; q++)
#pragma unroll
				for (int k = 0; k < 2; k++) {
					const int e = j * 32 + 8 * q + 2 * c + k;
					const float cs = tab[2 * e], sn = tab[2 * e + 1];
					const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
					x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
				}
		}
		const int row = 16 * mt + r + 8 * hh;
		uint8_t* qrow = qs + h * 4096 + row * 64 + 4 * c;
#pragma unroll
		for (int q = 0; q < 4; q++) {
			const uint32_t w8 = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
			if (!QREG) *reinterpret_cast<uint32_t*>(qrow + ((q ^ ((row >> 1) & 3)) << 4)) = w8;
			qa[q >> 1][((q & 1) << 1) | hh] = w8;
		}
	}
	fence_async();
	asm volatile("bar.sync 2, 256;" ::: "memory");
	const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
	const float scale = p.sl2 * p.qsf * ksc;
	const uint32_t qs_s = sbase + W2_SOFF_Q + h * 4096;
	const uint64_t dq0 = mkdesc64(qs_s), dq1 = mkdesc64(qs_s + 32);
	const uint64_t dk0 = mkdesc(sbase + h * 64), dk1 = mkdesc(sbase + h * 64 + 32);
	const uint32_t ones_s = sbase + W2_SOFF_ONES;

	float o[36], s[32];
#pragma unroll
	for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
	for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
	float mrow[2] = {-1e30f, -1e30f};
	uint32_t pa0[2][4], pa1[2][4];
	auto pv = [&](uint32_t (&pa)[2][4], int tt) {
		const uint32_t vs = sbase + W2_SOFF_VH + (tt % NVH) * 16384 + h * 4608;
		const uint64_t dv = mkdesc64(vs);
#pragma unroll
		for (int kb = 0; kb < 2; kb++) if (!VF_NOMMA) wg_pv72f8(o, pa[kb], dv + (uint64_t)(kb * 2), 1);
	};
	auto step = [&](int t, uint32_t (&cur)[2][4], uint32_t (&prev)[2][4], auto first) {
		constexpr bool F = decltype(first)::value;
		const int st = t % SNS;
		{ VF_T0(); mb_wait(mbvf + 8 * (t % NVH), (t / NVH) & 1); VF_ACC(vf_wa); }
		if (PP) { VF_T0(); asm volatile("bar.sync %0, 256;" :: "r"(8 + h) : "memory"); VF_ACC(vf_wb); }
		wg_fence();
		if (VF_NOMMA) {} else if (QREG) {
			wg_qk(s, qa[0], dk0 + (uint64_t)(st * 512), 0);
			wg_qk(s, qa[1], dk1 + (uint64_t)(st * 512), 1);
		} else {
			wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
			wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
		}
		wg_commit();
		if constexpr (!F) {
			wg_fence(); pv(prev, t - 1); wg_commit(); }
		if (PP) asm volatile("bar.arrive %0, 256;" :: "r"(9 - h) : "memory");
		{ VF_T0();
		if constexpr (!F) wg_wait1();
		else wg_wait0();
		VF_ACC(vf_wc); }
		mb_arrive(mbe + 8 * st);
		const int tstart = tile0 + t * BN;
		const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
													(p.window <= 0 || tstart > seq + L - 1 - p.window);
		if (!interior) {
#pragma unroll
			for (int i = 0; i < 32; i++) {
				const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
				const int qpos = hh ? qpos1 : qpos0;
				const int pos = tstart + nt * 8 + 2 * c + e;
				const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
				s[i] = vis ? s[i] : -INFINITY;
			}
		}
		float al0, al1;
		{
			float m0[8], m1[8];
#pragma unroll
			for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
			for (int k = 4; k > 0; k >>= 1)
#pragma unroll
				for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
			float mx0 = m0[0], mx1 = m1[0];
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
			const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
			al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
			mrow[0] = mn0; mrow[1] = mn1;
			float o0 = 8.f - mn0, o1 = 8.f - mn1;
			float pf[32];
#pragma unroll
			for (int nt = 0; nt < 8; nt++) {
				pf[4 * nt] = VFEX(fmaf(s[4 * nt], scale, o0)); pf[4 * nt + 1] = VFEX(fmaf(s[4 * nt + 1], scale, o0));
				pf[4 * nt + 2] = VFEX(fmaf(s[4 * nt + 2], scale, o1)); pf[4 * nt + 3] = VFEX(fmaf(s[4 * nt + 3], scale, o1));
			}
#pragma unroll
			for (int kb = 0; kb < 2; kb++)
#pragma unroll
				for (int hi = 0; hi < 2; hi++)
#pragma unroll
					for (int hr = 0; hr < 2; hr++) {
						const int n0 = 4 * kb + 2 * hi;
						cur[kb][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
					}
		}
		if constexpr (!F) { { VF_T0(); wg_wait0(); VF_ACC(vf_wc); } mb_arrive(mbve + 8 * ((t - 1) % NVH)); }
		if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
			for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
		}
	};
	using TF = std::integral_constant<bool, true>;
	using FF = std::integral_constant<bool, false>;
	if (PP && h == 1) asm volatile("bar.arrive 8, 256;" ::: "memory");
	if (ntiles > 0) step(0, pa0, pa1, TF{});
	int t = 1;
	for (; t + 1 < ntiles; t += 2) { step(t, pa1, pa0, FF{}); step(t + 1, pa0, pa1, FF{}); }
	if (t < ntiles) step(t, pa1, pa0, FF{});
	if (PP && h == 0) asm volatile("bar.sync 8, 256;" ::: "memory");
	if (ntiles > 0) {
		wg_fence();
		if ((ntiles - 1) & 1) pv(pa1, ntiles - 1); else pv(pa0, ntiles - 1);
		wg_commit();
	}
	wg_wait0();
	asm volatile("griddepcontrol.launch_dependents;");

	const int kvh = hp * 2 + h;
#pragma unroll
	for (int hh = 0; hh < 2; hh++) {
		const float l = o[32 + 2 * hh];
		const int m = 16 * mt + r + 8 * hh;
		if (m >= M) continue;
		const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
		const float inv = l > 0.f ? vsc / l : 0.f;
		float* op = p.op + base * 64;
#pragma unroll
		for (int nd = 0; nd < 8; nd++)
			*reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
		if (c == 0) p.lp[base] = l > 0.f ? mrow[hh] - 8.f + __log2f(l) : -INFINITY;
	}
	VF_WEND();
}

template <bool ROPE, bool PG1> static void setup_ws2() {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(ws2_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, W2_SSMEM + 1024); set = true; }
}


#define W5_SNS 8
#define W5_NVH 3
#define W5_L2 1
#define WS5ON 1
#define W5_VSL 4608
#define W5_SOFF_V (W5_SNS * 4096)
#define W5_SOFF_VH (2 * W5_SNS * 4096)
#define W5_SOFF_TAB (W5_SOFF_VH + W5_NVH * W5_VSL)
#define W5_SOFF_STASH (W5_SOFF_TAB + 2048)
#define W5_SOFF_MB (W5_SOFF_STASH + 2048)
#define W5_SSMEM (W5_SOFF_MB + 2 * W5_SNS * 8 + 2 * W5_NVH * 8)
__device__ __forceinline__ int swz64(int key, int chunk) { return key * 64 + ((chunk ^ ((key >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
}
template <bool ROPE, bool PG1>
__global__ void __launch_bounds__(256, 2) ws5_kernel(P p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	extern __shared__ __align__(1024) uint8_t smem[];
	if ((__cvta_generic_to_shared(smem) & 1023) != 0) __trap();
	const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
	float* tab = reinterpret_cast<float*>(smem + W5_SOFF_TAB);
	const uint32_t mbf = sbase + W5_SOFF_MB, mbe = mbf + W5_SNS * 8, mbvf = mbe + W5_SNS * 8, mbve = mbvf + W5_NVH * 8;
	const int sid = blockIdx.x, b = blockIdx.y, kvh = blockIdx.z;
	const int hp = kvh >> 1, h = kvh & 1;
	const int tid = threadIdx.x, lane = tid & 31, r = lane >> 2, c = lane & 3;
	const int wgi = __shfl_sync(0xffffffff, tid >> 7, 0);
	const int wi = __shfl_sync(0xffffffff, tid >> 5, 0);
	const bool prod = wgi == 0;
	const int mt = prod ? 0 : (wi & 3);
	const int L = p.L, HKV = p.HKV, ROWB = HKV * 64;
	const int QS = (2 * p.HQ + 2 * HKV) * 64;
	const int M = L * 8;
	const int kvl = p.kvlen[b];
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = ROPE ? __ldg(p.invf + (tid & 31)) : 0.f;
	const bool last = sid == p.nsplit - 1;
	uint2 qraw[2][4];
	if (!prod) {
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const int j = 2 * mt + hh;
			const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
#pragma unroll
			for (int q = 0; q < 4; q++) qraw[hh][q] = j < L ? ld8(src + 16 * q) : make_uint2(0, 0);
		}
	}
	const int nj = tid >> 3, npart = tid & 7;
	const bool hasnew = prod && last && nj < L;
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (hasnew) {
		const long tb = (long)(b * L + nj) * QS;
		kraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * npart);
		vraw = *reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * npart);
		nloc = p.cloc[b * L + nj];
	}
	for (int i = tid; i < W5_NVH * 128; i += 256) {
		const int slot = i >> 7, w = i & 127;
		reinterpret_cast<uint32_t*>(smem + W5_SOFF_VH + slot * W5_VSL + 4096)[w] = 0x38383838u;
	}
	if (tid == 0) {
		for (int i = 0; i < W5_SNS; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 128 + 64); }
		for (int i = 0; i < W5_NVH; i++) { mb_init(mbvf + 8 * i, 64); mb_init(mbve + 8 * i, 128); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	const int seq = kvl - L;
	const int lo = p.window > 0 ? max(seq - p.window + 1, 0) : 0;
	const int n = kvl - lo;
	int chunk = (n + p.nsplit - 1) / p.nsplit; chunk = (chunk + BN - 1) / BN * BN;
	const int end = kvl - (p.nsplit - 1 - sid) * chunk;
	const int start = max(lo, end - chunk);
	const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
	const int tile0 = end - ntiles * BN;
	const int ldend = min(end, seq);
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const int lkey = tid >> 2, lch = tid & 3;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	auto ld_pt = [&](int t, int (&q)[4]) {
#pragma unroll
		for (int i = 0; i < 4; i++) {
			const int pos = tile0 + t * BN + lkey + 16 * i;
			const bool ok = t < ntiles && pos >= start && pos < ldend;
			q[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
		}
	};
	int rr[4][4];
	if (prod && wi < 2) {
#pragma unroll
		for (int j = 0; j < 4; j++) ld_pt(j, rr[j]);
	}
	if (ROPE) {
		for (int e = tid; e < L * 32; e += 256) {
			const int j = e >> 5;
			const float ang = (float)(seq + j) * invf_t;
			float sn, cs; sincosf(ang, &sn, &cs);
			tab[2 * e] = cs; tab[2 * e + 1] = sn;
		}
	}
	fence_async();
	__syncthreads();

	if (prod) {
		if (last) {
			float x[8], y[8];
			bf8(kraw, x); bf8(vraw, y);
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffff, ss, 1);
			ss += __shfl_xor_sync(0xffffffff, ss, 2);
			ss += __shfl_xor_sync(0xffffffff, ss, 4);
			const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int i = 0; i < 8; i++) x[i] *= rinv;
			if (ROPE && hasnew) {
#pragma unroll
				for (int k = 0; k < 4; k++) {
					const int e = nj * 32 + npart * 4 + k;
					const float cs = tab[2 * e], sn = tab[2 * e + 1];
					const float a = x[2 * k], bb = x[2 * k + 1];
					x[2 * k] = a * cs - bb * sn; x[2 * k + 1] = a * sn + bb * cs;
				}
			}
			if (hasnew) {
				const float ik = 1.f / ksc, iv = 1.f / vsc;
				uint2 nk, nv;
				nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
				nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
				const long off = (long)nloc * ROWB + kvh * 64 + 8 * npart;
				*reinterpret_cast<uint2*>(p.kc + off) = nk;
				*reinterpret_cast<uint2*>(p.vc + off) = nv;
				reinterpret_cast<uint2*>(smem + W5_SOFF_STASH)[tid] = nk;
				reinterpret_cast<uint2*>(smem + W5_SOFF_STASH + 1024)[tid] = nv;
			}
			asm volatile("bar.sync 1, 128;" ::: "memory");
		}
		if (wi < 2) {
			const uint8_t* kbase = p.kc + kvh * 64 + lch * 16;
			const uint8_t* vbase = p.vc + kvh * 64 + lch * 16;
			int swzl[4];
#pragma unroll
			for (int i = 0; i < 4; i++) swzl[i] = swz64(lkey + 16 * i, lch);
			for (int tb = 0; tb < ntiles; tb += 4) {
#pragma unroll
				for (int j = 0; j < 4; j++) {
					const int t = tb + j;
					if (t < ntiles) {
						if (t >= W5_SNS) mb_wait(mbe + 8 * (t % W5_SNS), ((t / W5_SNS) - 1) & 1);
						const int st = t % W5_SNS;
#pragma unroll
						for (int i = 0; i < 4; i++) {
							const int pid = rr[j][i];
							const int pos = tile0 + t * BN + lkey + 16 * i;
							const bool ok = pid >= 0;
							const unsigned rowi = ok ? (PG1 ? (unsigned)pid : (unsigned)(pid * p.page + (pos & pmask))) : 0u;
							const size_t ro = (size_t)rowi * (unsigned)ROWB;
							const uint32_t dsm = st * 4096 + swzl[i];
							cp16h(sbase + dsm, kbase + ro, ok ? 16 : 0);
							cp16h(sbase + W5_SOFF_V + dsm, vbase + ro, ok ? 16 : 0);
						}
						ld_pt(t + 4, rr[j]);
						asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
					}
				}
			}
			asm volatile("cp.async.wait_all;" ::: "memory");
		} else {
			const int key = tid - 64;
			for (int u = 0; u < ntiles; u++) {
				const int st = u % W5_SNS, vs = u % W5_NVH;
				mb_wait(mbf + 8 * st, (u / W5_SNS) & 1);
				if (u >= W5_NVH) mb_wait(mbve + 8 * vs, ((u / W5_NVH) - 1) & 1);
				if (last && u == ntiles - 1) {
					for (int e = key; e < 8 * L; e += 64) {
						const int rj = e >> 3, rp = e & 7;
						const int k2 = BN - L + rj, ch = rp >> 1, sub = (rp & 1) * 8;
						*reinterpret_cast<uint2*>(smem + st * 4096 + swz64(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W5_SOFF_STASH)[e];
						*reinterpret_cast<uint2*>(smem + W5_SOFF_V + st * 4096 + swz64(k2, ch) + sub) = reinterpret_cast<const uint2*>(smem + W5_SOFF_STASH + 1024)[e];
					}
					asm volatile("bar.sync 5, 64;" ::: "memory");
				}
				const uint8_t* V = smem + W5_SOFF_V + st * 4096;
				uint8_t* vt = smem + W5_SOFF_VH + vs * W5_VSL;
				{
					const int m = key & 15, dg = (key >> 4) & 1, uu = key >> 5;
					const int kb = m >> 3, hi = (m >> 2) & 1, cc = m & 3;
					const int k0 = 32 * kb + 16 * hi + 2 * cc;
					uint4 rq[4];
#pragma unroll
					for (int q = 0; q < 4; q++) {
						const int kq = k0 + (q & 1) + 8 * (q >> 1);
						rq[q] = *reinterpret_cast<const uint4*>(V + swz64(kq, 2 * dg + uu));
					}
					const int jb = 4 * m;
#pragma unroll
					for (int dl = 0; dl < 16; dl++) {
						const int wsel = (dl >> 2) & 3, by = dl & 3;
						auto W = [&](const uint4& x) { return wsel == 0 ? x.x : wsel == 1 ? x.y : wsel == 2 ? x.z : x.w; };
						const uint32_t sel = (uint32_t)by | ((uint32_t)(by + 4) << 4);
						const uint32_t lo = prmt(W(rq[0]), W(rq[1]), sel), hi2 = prmt(W(rq[2]), W(rq[3]), sel);
						const uint32_t word = prmt(lo, hi2, 0x5410);
						const int dd = dg * 32 + uu * 16 + dl;
						*reinterpret_cast<uint32_t*>(vt + (dd >> 3) * 512 + (dd & 7) * 64 + ((((jb >> 4) ^ ((dd >> 1) & 3))) << 4) + (jb & 15)) = word;
					}
				}
				fence_async();
				mb_arrive(mbvf + 8 * vs);
				mb_arrive(mbe + 8 * st);
			}
		}
		asm volatile("griddepcontrol.launch_dependents;");
		return;
	}

	uint32_t qa[2][4];
#pragma unroll
	for (int hh = 0; hh < 2; hh++) {
		const int j = 2 * mt + hh;
		float x[16];
#pragma unroll
		for (int q = 0; q < 4; q++) bf4(qraw[hh][q], x + 4 * q);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int i = 0; i < 16; i++) x[i] *= rinv;
		if (ROPE && j < L) {
#pragma unroll
			for (int q = 0; q < 4; q++)
#pragma unroll
				for (int k = 0; k < 2; k++) {
					const int e = j * 32 + 8 * q + 2 * c + k;
					const float cs = tab[2 * e], sn = tab[2 * e + 1];
					const float a = x[4 * q + 2 * k], bb = x[4 * q + 2 * k + 1];
					x[4 * q + 2 * k] = a * cs - bb * sn; x[4 * q + 2 * k + 1] = a * sn + bb * cs;
				}
		}
#pragma unroll
		for (int q = 0; q < 4; q++) qa[q >> 1][((q & 1) << 1) | hh] = fp8x4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
	}
	const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
	const float scale = p.sl2 * p.qsf * ksc;
	const uint64_t dk0 = mkdesc64(sbase), dk1 = mkdesc64(sbase + 32);

	float o[36], s[32];
#pragma unroll
	for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
#pragma unroll
	for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
	float mrow[2] = {-1e30f, -1e30f};
	uint32_t pa0[2][4], pa1[2][4];
	auto pv = [&](uint32_t (&pa)[2][4], int tt) {
		const uint32_t vs = sbase + W5_SOFF_VH + (tt % W5_NVH) * W5_VSL;
		const uint64_t dv = mkdesc64(vs);
#pragma unroll
		for (int kb = 0; kb < 2; kb++) wg_pv72f8(o, pa[kb], dv + (uint64_t)(kb * 2), 1);
	};
	auto step = [&](int t, uint32_t (&cur)[2][4], uint32_t (&prev)[2][4], auto first) {
		constexpr bool F = decltype(first)::value;
		const int st = t % W5_SNS;
		mb_wait(mbvf + 8 * (t % W5_NVH), (t / W5_NVH) & 1);
		wg_fence();
		wg_qk(s, qa[0], dk0 + (uint64_t)(st * 256), 0);
		wg_qk(s, qa[1], dk1 + (uint64_t)(st * 256), 1);
		wg_commit();
		if constexpr (!F) { wg_fence(); pv(prev, t - 1); wg_commit(); }
		if constexpr (!F) wg_wait1();
		else wg_wait0();
		mb_arrive(mbe + 8 * st);
		const int tstart = tile0 + t * BN;
		const bool interior = (tstart >= start) && (tstart + BN <= end) && (tstart + BN - 1 <= seq) &&
													(p.window <= 0 || tstart > seq + L - 1 - p.window);
		if (!interior) {
#pragma unroll
			for (int i = 0; i < 32; i++) {
				const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
				const int qpos = hh ? qpos1 : qpos0;
				const int pos = tstart + nt * 8 + 2 * c + e;
				const bool vis = pos >= start && pos < end && pos <= qpos && (p.window <= 0 || pos > qpos - p.window);
				s[i] = vis ? s[i] : -INFINITY;
			}
		}
		float al0, al1;
		{
			float m0[8], m1[8];
#pragma unroll
			for (int nt = 0; nt < 8; nt++) { m0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]); m1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]); }
#pragma unroll
			for (int k = 4; k > 0; k >>= 1)
#pragma unroll
				for (int i = 0; i < k; i++) { m0[i] = fmaxf(m0[i], m0[i + k]); m1[i] = fmaxf(m1[i], m1[i + k]); }
			float mx0 = m0[0], mx1 = m1[0];
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
			const float mn0 = fmaxf(mrow[0], mx0 * scale), mn1 = fmaxf(mrow[1], mx1 * scale);
			al0 = ex2(mrow[0] - mn0); al1 = ex2(mrow[1] - mn1);
			mrow[0] = mn0; mrow[1] = mn1;
			const float o0 = 8.f - mn0, o1 = 8.f - mn1;
			float pf[32];
#pragma unroll
			for (int nt = 0; nt < 8; nt++) {
				pf[4 * nt] = ex2(fmaf(s[4 * nt], scale, o0)); pf[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], scale, o0));
				pf[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], scale, o1)); pf[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], scale, o1));
			}
#pragma unroll
			for (int kb = 0; kb < 2; kb++)
#pragma unroll
				for (int hi = 0; hi < 2; hi++)
#pragma unroll
					for (int hr = 0; hr < 2; hr++) {
						const int n0 = 4 * kb + 2 * hi;
						cur[kb][2 * hi + hr] = fp8x4(pf[4 * n0 + 2 * hr], pf[4 * n0 + 2 * hr + 1], pf[4 * (n0 + 1) + 2 * hr], pf[4 * (n0 + 1) + 2 * hr + 1]);
					}
		}
		if constexpr (!F) { wg_wait0(); mb_arrive(mbve + 8 * ((t - 1) % W5_NVH)); }
		if (__any_sync(0xffffffff, (al0 != 1.f) | (al1 != 1.f))) {
#pragma unroll
			for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
		}
	};
	using TF = std::integral_constant<bool, true>;
	using FF = std::integral_constant<bool, false>;
	if (ntiles > 0) step(0, pa0, pa1, TF{});
	int t = 1;
	for (; t + 1 < ntiles; t += 2) { step(t, pa1, pa0, FF{}); step(t + 1, pa0, pa1, FF{}); }
	if (t < ntiles) step(t, pa1, pa0, FF{});
	if (ntiles > 0) {
		wg_fence();
		if ((ntiles - 1) & 1) pv(pa1, ntiles - 1); else pv(pa0, ntiles - 1);
		wg_commit();
	}
	wg_wait0();
	asm volatile("griddepcontrol.launch_dependents;");

#pragma unroll
	for (int hh = 0; hh < 2; hh++) {
		const float l = o[32 + 2 * hh];
		const int m = 16 * mt + r + 8 * hh;
		if (m >= M) continue;
		const long base = ((long)(b * HKV + kvh) * p.nsplit + sid) * M + m;
		const float inv = l > 0.f ? vsc / l : 0.f;
		float* op = p.op + base * 64;
#pragma unroll
		for (int nd = 0; nd < 8; nd++)
			*reinterpret_cast<float2*>(op + nd * 8 + 2 * c) = make_float2(o[4 * nd + 2 * hh] * inv, o[4 * nd + 2 * hh + 1] * inv);
		if (c == 0) p.lp[base] = l > 0.f ? mrow[hh] - 8.f + __log2f(l) : -INFINITY;
	}
}
template <bool ROPE, bool PG1> static void setup_ws5() {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(ws5_kernel<ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, W5_SSMEM + 1024); set = true; }
}

#define SWDST(k)
__device__ __forceinline__ void cp_wait_n(int n) {
	if (n <= 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
	else if (n == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
	else if (n == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
	else if (n == 3) asm volatile("cp.async.wait_group 3;" ::: "memory");
	else if (n == 4) asm volatile("cp.async.wait_group 4;" ::: "memory");
	else if (n == 5) asm volatile("cp.async.wait_group 5;" ::: "memory");
	else if (n == 6) asm volatile("cp.async.wait_group 6;" ::: "memory");
	else asm volatile("cp.async.wait_group 7;" ::: "memory");
}
__device__ __forceinline__ uint32_t bf16x2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

#define SWD_TPC(NS) (32 / (NS))
#define SWD_S_V(NS) (SWD_TPC(NS) * 8192)
#define SWD_S_TAB(NS) (2 * SWD_TPC(NS) * 8192)
#define SWD_S_RECV(NS) (SWD_S_TAB(NS) + 256)
#define SWD_S_RLSE(NS) (SWD_S_RECV(NS) + 16 * 256)
#define SWD_S_FLAG(NS) (SWD_S_RLSE(NS) + 16 * 4)
#define SWD_SMEM(NS) (SWD_S_FLAG(NS) + 16)
#define SWD_S_MB(NS) (SWD_S_FLAG(NS) + 8)
#define STG_Q 0
#define STG_G 2048
#define STG_K 4096
#define STG_V 6144
#define STG_F 8192
#define STG_S 8320
#define STG_QA 8448
#define STG_BYTES (8448 + 4096)
#define SWD_S_STG(NS) ((SWD_S_FLAG(NS) + 16 + 127) / 128 * 128)
#define CI_S_MRG(NS) (SWD_S_STG(NS) + STG_BYTES)
#define CI_SMEM(NS) (CI_S_MRG(NS) + 18944)
#define CI6_S_MRG CI_S_MRG(16)
#define CI6_SMEM CI_SMEM(16)

template <int NS, bool PG1, int MERGE, bool PAIR>
__global__ void __launch_bounds__(256, 2) swd_kernel(P p, SP sp) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (sp.trig) asm volatile("griddepcontrol.launch_dependents;");
	constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;
	constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_RECV(NS), S_RLSE = SWD_S_RLSE(NS), S_FLAG = SWD_S_FLAG(NS);
	extern __shared__ __align__(128) uint8_t smem[];
	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	if (MERGE == 1) { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWD_S_MB(NS)); cl_arrive_rel(); }
	const int kvl = p.kvlen[b];
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	SWDST(0);
	const int h = warp & 1, kw = (warp >> 1) * 16;
	const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
	const __nv_bfloat16* qb = p.qkv + (long)b * QS;
	const int row16 = tid >> 4, part4 = tid & 15;
	const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
	const int seq = kvl - 1;
	const int lo = max(seq - p.window + 1, 0);
	const int n = kvl - lo;
	const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
	const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
	const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
	const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
	const int tile0 = end - ntiles * 64, ldend = min(end, seq);
	SWDST(1);
	const int lkey = tid >> 3, lch = tid & 7;
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	int rows[TPC][2];
#pragma unroll
	for (int i = 0; i < TPC; i++)
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int pos = tile0 + i * 64 + lkey + 32 * j;
			const bool ok = i < ntiles && pos >= start && pos < ldend;
			rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
		}
	SWDST(13);
	asm volatile("" ::: "memory");
	uint4 qraw[2];
	{
		const uint4* src = reinterpret_cast<const uint4*>(qb + ((hp * 2 + h) * 8 + r) * 64 + 16 * c);
		qraw[0] = src[0]; qraw[1] = src[1];
	}
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = __ldg(p.invf + lane);
	const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
	uint2 graw = make_uint2(0, 0);
	uint32_t graw2 = 0;
	if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(gb + ((hp * 2 + (row16 >> 3)) * 8 + (row16 & 7)) * 64 + part4 * 4);
	if (MERGE == 1 && warp < SLOTS) { const int row = sid + NS * warp; graw2 = *reinterpret_cast<const uint32_t*>(gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + 2 * lane); }
	const bool last = sid == NS - 1;
	const int nrow = tid >> 3, npart = tid & 7;
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (last && tid < 16) {
		kraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
		vraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
		nloc = p.cloc[b];
	}
	const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
	const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
	for (int i = 0; i < TPC; i++) {
		const int tp = tile0 + i * 64;
		const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 32 * j;
			const int pid = rows[i][j];
			const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
			const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
			if (whole) {
				const size_t ro = (size_t)rowi * (unsigned)ROWB;
				cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
			} else if (!(last && i == ntiles - 1 && tp + key >= seq)) {
				const bool ok = pid >= 0;
				const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
				cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	SWDST(9);
	float* tab = reinterpret_cast<float*>(smem + S_TAB);
	if (tid < 32) { float sn, cs; sincosf((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
	SWDST(2);
	__syncthreads();
	SWDST(3);
	uint32_t qa[4][4];
	{
		float x[16];
		bf8(qraw[0], x); bf8(qraw[1], x + 8);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
		for (int kq = 0; kq < 8; kq++) {
			const int e = 8 * c + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
			qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
			qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
			qa[ks][1] = 0u; qa[ks][3] = 0u;
		}
	}
	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last && tid < 16) {
		float x[8], y[8];
		bf8(kraw, x); bf8(vraw, y);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int kq = 0; kq < 4; kq++) {
			const int e = npart * 4 + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
		const float ik = 1.f / ksc, iv = 1.f / vsc;
		nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
		nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
		const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
		*reinterpret_cast<uint2*>(p.kc + off) = nk;
		*reinterpret_cast<uint2*>(p.vc + off) = nv;
	}
	SWDST(4);
	const float scale = p.sl2 * ksc;
	float acc[8][4], accl[4], mrow = -1e30f;
#pragma unroll
	for (int i = 0; i < 8; i++) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
	accl[0] = accl[1] = accl[2] = accl[3] = 0.f;
	constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;
#pragma unroll
	for (int i = 0; i < TPC; i += STEP) {
		cp_wait_n(TPC - STEP - i);
		if (last && tid < 16 && (ntiles - 1) >= i && (ntiles - 1) <= i + STEP - 1) {
			const int ch = nrow * 4 + (npart >> 1), sub = (npart & 1) * 8, it = ntiles - 1;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sub) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sub) = nv;
		}
		__syncthreads();
		if (i == 0) SWDST(5);
		if (i >= ntiles) break;
		const int tstart = tile0 + i * 64;
		float s[NTL][4];
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) {
			const uint8_t* K = smem + (i + (nt >> 1)) * 8192;
			const int key = kw + (nt & 1) * 8 + r;
			const uint4 kk = *reinterpret_cast<const uint4*>(K + koff(key, h * 4 + c));
			const uint32_t kw4[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { uint32_t b0, b1; cvt4(kw4[ks], b0, b1); mma16816(s[nt], qa[ks], b0, b1); }
		}
		if (i == 0) SWDST(6);
		const bool interior = tstart >= start && i + STEP - 1 < ntiles;
		float mx;
		if (interior) {
			mx = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
			if (PAIR) mx = fmaxf(mx, fmaxf(fmaxf(s[NTL - 2][0], s[NTL - 2][1]), fmaxf(s[NTL - 1][0], s[NTL - 1][1])));
		} else {
			mx = -1e30f;
#pragma unroll
			for (int nt = 0; nt < NTL; nt++)
#pragma unroll
				for (int e = 0; e < 2; e++) {
					const int pos = tstart + (nt >> 1) * 64 + kw + (nt & 1) * 8 + 2 * c + e;
					const bool vis = pos >= start && pos < end;
					const float v = vis ? s[nt][e] : -INFINITY;
					s[nt][e] = v; mx = fmaxf(mx, v);
				}
		}
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
		mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
		const float mn = fmaxf(mrow, mx * scale);
		const float al = ex2(mrow - mn);
		mrow = mn;
#pragma unroll
		for (int nt = 0; nt < NTL; nt++) { s[nt][0] = ex2(fmaf(s[nt][0], scale, -mn)); s[nt][1] = ex2(fmaf(s[nt][1], scale, -mn)); }
		accl[0] *= al; accl[1] *= al;
#pragma unroll
		for (int nd = 0; nd < 8; nd++) { acc[nd][0] *= al; acc[nd][1] *= al; }
		if (i == 0) SWDST(7);
#pragma unroll
		for (int kst = 0; kst < STEP; kst++) {
			const uint8_t* V = smem + S_V + (i + kst) * 8192;
			const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
			const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
			const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
			const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
			const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
			const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
			const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
			const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
			const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
			const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
			uint32_t bA[8], bB[8];
			cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
			cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
			uint32_t a[4];
			a[0] = pack2(s[2 * kst][0], s[2 * kst][1]); a[1] = 0u;
			a[2] = pack2(s[2 * kst + 1][0], s[2 * kst + 1][1]); a[3] = 0u;
#pragma unroll
			for (int nd = 0; nd < 8; nd++) mma16816(acc[nd], a, bA[nd], bB[nd]);
			mma16816(accl, a, 0x3C003C00u, 0x3C003C00u);
		}
		if (i == 0) SWDST(8);
		if (i == STEP) SWDST(11);
	}
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;");
	__syncthreads();
	float* sm_o = reinterpret_cast<float*>(smem);
	float* sm_m = sm_o + 2 * 4 * 8 * 72;
	float* sm_l = sm_m + 2 * 4 * 8;
	{
		const int slot = h * 4 + (warp >> 1);
		float* o = sm_o + (slot * 8 + r) * 72 + 2 * c;
#pragma unroll
		for (int nd = 0; nd < 8; nd++) *reinterpret_cast<float2*>(o + nd * 8) = make_float2(acc[nd][0], acc[nd][1]);
		if (c == 0) { sm_m[slot * 8 + r] = mrow; sm_l[slot * 8 + r] = accl[0]; }
	}
	__syncthreads();
	const int hh = row16 >> 3, g = row16 & 7;
	float mm = -1e30f;
#pragma unroll
	for (int w = 0; w < 4; w++) mm = fmaxf(mm, sm_m[(hh * 4 + w) * 8 + g]);
	float wt[4], lsum = 0.f;
#pragma unroll
	for (int w = 0; w < 4; w++) { wt[w] = ex2(sm_m[(hh * 4 + w) * 8 + g] - mm); lsum += wt[w] * sm_l[(hh * 4 + w) * 8 + g]; }
	float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
	{
		const int pbase = (part4 & 1) * 32 + (part4 >> 1);
#pragma unroll
		for (int w = 0; w < 4; w++) {
			const float* src = sm_o + ((hh * 4 + w) * 8 + g) * 72 + pbase;
			o4.x += wt[w] * src[0]; o4.y += wt[w] * src[8]; o4.z += wt[w] * src[16]; o4.w += wt[w] * src[24];
		}
	}
	const float inv = lsum > 0.f ? vsc / lsum : 0.f;
	o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
	const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
	const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
	SWDST(14);
	if (MERGE == 0) {
		const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
		*reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
		if (part4 == 0) p.lp[base] = lse;
		return;
	}
	if (MERGE == 1) {
		cl_wait_acq();
		{
			const int rank = row16 & (NS - 1), slot = row16 >> LNS;
			const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
			st_async4(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 4, rank), o4, rmb);
			if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lse, rmb);
		}
		if (warp >= SLOTS) return;
		if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (16 * 16 + 4));
		mbar_wait0(sb + S_FLAG + 8);
		SWDST(10);
		if (warp < SLOTS) {
			const float* recv = reinterpret_cast<const float*>(smem + S_RECV);
			const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
			float l[NS]; float2 o[NS];
#pragma unroll
			for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = *reinterpret_cast<const float2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane); }
			float m = l[0];
#pragma unroll
			for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
			float ws = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
			for (int s2 = 0; s2 < NS; s2++) {
				const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
				ws += w; ax = fmaf(w, o[s2].x, ax); ay = fmaf(w, o[s2].y, ay);
			}
			const float iw = __fdividef(1.f, ws);
			ax *= iw; ay *= iw;
			float ss = ax * ax + ay * ay;
#pragma unroll
			for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
			const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
			const float2 gf = __bfloat1622float2(gg);
			const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
			*reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hqr) * 64 + 2 * lane) =
					bf16x2(ax * rr * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rr * __fdividef(1.f, 1.f + __expf(-gf.y)));
			SWDST(15);
		}
		return;
	}
	const int grp = b * (HKV >> 1) + hp;
	float* pp = p.op + ((long)grp * NS + sid) * 1024;
	*reinterpret_cast<float4*>(pp + row16 * 64 + part4 * 4) = o4;
	if (part4 == 0) p.lp[((long)grp * NS + sid) * 16 + row16] = lse;
	__syncthreads();
	int* flag = reinterpret_cast<int*>(smem + S_FLAG);
	if (tid == 0) {
		__threadfence();
		const unsigned old = atomicAdd(sp.cnt + grp, 64u / NS);
		*flag = ((old + 64u / NS) & 63u) == 0u;
	}
	__syncthreads();
	if (!*flag) return;
	__threadfence();
	const float* op0 = p.op + (long)grp * NS * 1024 + row16 * 64 + part4 * 4;
	const float* lp0 = p.lp + (long)grp * NS * 16 + row16;
	float l[NS]; float4 oa[NS];
#pragma unroll
	for (int s2 = 0; s2 < NS; s2++) { l[s2] = __ldcg(lp0 + s2 * 16); oa[s2] = __ldcg(reinterpret_cast<const float4*>(op0 + s2 * 1024)); }
	float m = l[0];
#pragma unroll
	for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
	float ws = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int s2 = 0; s2 < NS; s2++) {
		const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
		ws += w;
		a[0] = fmaf(w, oa[s2].x, a[0]); a[1] = fmaf(w, oa[s2].y, a[1]); a[2] = fmaf(w, oa[s2].z, a[2]); a[3] = fmaf(w, oa[s2].w, a[3]);
	}
	const float iw = __fdividef(1.f, ws);
	float ss = 0.f;
#pragma unroll
	for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
	for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
	const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const float4 sg = gate_sig(graw);
	uint2 ov;
	ov.x = bf16x2(a[0] * rr * sg.x, a[1] * rr * sg.y); ov.y = bf16x2(a[2] * rr * sg.z, a[3] * rr * sg.w);
	*reinterpret_cast<uint2*>(sp.out + ((long)b * p.HQ + hq) * 64 + part4 * 4) = ov;
	SWDST(13);
}

template <int NS, bool PG1, int MERGE, bool PAIR> static void setup_swd() {
	static bool set = false;
	if (!set) {
		cudaFuncSetAttribute(swd_kernel<NS, PG1, MERGE, PAIR>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWD_SMEM(NS));
		if (MERGE == 1) cudaFuncSetAttribute(swd_kernel<NS, PG1, MERGE, PAIR>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		set = true;
	}
}
template <int NS, bool PG1, bool PAIR>
static void launch_swd(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp, int merge) {
	cudaLaunchConfig_t lc = lc0;
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWD_SMEM(NS);
	cudaLaunchAttribute la[1];
	if (merge == 1) { la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = NS; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; lc.attrs = la; lc.numAttrs = 1; }
	if (merge == 1) { setup_swd<NS, PG1, 1, PAIR>(); apdl_launch(&lc, swd_kernel<NS, PG1, 1, PAIR>, p, sp); }
	else if (merge == 2) { setup_swd<NS, PG1, 2, PAIR>(); apdl_launch(&lc, swd_kernel<NS, PG1, 2, PAIR>, p, sp); }
	else { setup_swd<NS, PG1, 0, PAIR>(); apdl_launch(&lc, swd_kernel<NS, PG1, 0, PAIR>, p, sp); }
}


template <int NT>
__device__ __forceinline__ void vA_amerge(const P& p, const SP& sp, const int b, const int hp, const int row, const int part4,
																					const float4 o4, const float lse, const int target, int* flag) {
	const int M = 8 * p.L, HKV = p.HKV, tid = threadIdx.x;
	const float Mref = 64.f * p.qsf * p.sl2;
	const int grp = b * (HKV >> 1) + hp;
	float* acc = p.op + (long)grp * (2 * M) * 64;
	float* lac = p.lp + (long)grp * (2 * M);
	if (lse > -INFINITY) {
		const float w = ex2(lse - Mref);
		asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 4 * part4),
								 "f"(o4.x * w), "f"(o4.y * w), "f"(o4.z * w), "f"(o4.w * w) : "memory");
		if (part4 == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
	}
	__syncthreads();
	if (tid == 0) {
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(reinterpret_cast<int*>(sp.cnt) + grp) : "memory");
		*flag = old + 1 == target;
	}
	__syncthreads();
	if (!*flag) return;
	if (tid == 0) reinterpret_cast<int*>(sp.cnt)[grp] = 0;
	const int QS = (2 * p.HQ + 2 * HKV) * 64, d4 = tid & 15;
	for (int rr = tid >> 4; rr < 2 * M; rr += NT / 16) {
		float4 a = __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4));
		const float lv = __ldcg(lac + rr);
		const int h2 = rr / M, mm = rr - h2 * M, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * p.L + j;
		const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
		const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
		a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
		float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
		for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float4 sg = gate_sig(graw);
		__nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg.x, a.y * rs * sg.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg.z, a.w * rs * sg.w);
		uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
		*reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
		__stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
		if (d4 == 0) __stcg(lac + rr, 0.f);
	}
}

#define SCR_RS 96
#define SCR_SLACK 0
#define SCR_NC 2
#define SCR_SLEEP 0
#define SCR_RONLY 0
__device__ __forceinline__ float4 scr_ld(const float* a) {
	float4 v;
	asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ void scr_row(const P& p, const SP& sp, float* ra, const int b, const int hp, const int rr,
																				const int NSg, const uint32_t g2, float* xw) {
	const int lane = threadIdx.x & 31;
	constexpr int NE = (SCR_NC * 22 + 31) / 32;
	const int ncv = NSg < SCR_NC ? NSg : SCR_NC;
	float4 v[NE];
	bool ok[NE];
#pragma unroll
	for (int q = 0; q < NE; ++q) { v[q] = make_float4(0.f, 0.f, 0.f, 0.f); const int e = lane + 32 * q; ok[q] = e >= ncv * 22; }
#pragma unroll 1
	for (int it = 0; it < (1 << 22); ++it) {
		bool all = true;
#pragma unroll
		for (int q = 0; q < NE; ++q) {
			const int e = lane + 32 * q, c = e / 22, k = e - 22 * c;
			if (!ok[q]) {
				v[q] = scr_ld(ra + c * 16 * SCR_RS + 4 * k);
				const float tg = (float)((NSg - 1 - c) / SCR_NC + 1);
				ok[q] = v[q].w >= tg - (float)SCR_SLACK;
			}
			all = all && ok[q];
		}
		if (__all_sync(0xffffffffu, all)) break;
		if (SCR_SLEEP) __nanosleep(SCR_SLEEP);
	}
	float4 s4;
	if (SCR_NC == 1) s4 = v[0];
	else {
#pragma unroll
		for (int q = 0; q < NE; ++q) { const int e = lane + 32 * q; if (e < ncv * 22) reinterpret_cast<float4*>(xw)[e] = v[q]; }
		__syncwarp();
		s4 = make_float4(0.f, 0.f, 0.f, 0.f);
		if (lane < 22)
			for (int c = 0; c < ncv; ++c) { const float4 t = reinterpret_cast<const float4*>(xw)[c * 22 + lane]; s4.x += t.x; s4.y += t.y; s4.z += t.z; }
	}
	const float l = __shfl_sync(0xffffffffu, s4.y, 21);
	const float iv = l > 0.f ? __fdividef(1.f, l) : 0.f;
	float a0 = s4.x * iv, a1 = s4.y * iv, a2 = s4.z * iv;
	if (lane == 21) { a1 = 0.f; a2 = 0.f; }
	if (lane > 21) { a0 = 0.f; a1 = 0.f; a2 = 0.f; }
	float ss = a0 * a0 + a1 * a1 + a2 * a2;
#pragma unroll
	for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
	const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const int d0 = 2 * lane, d1 = d0 + 1, s0 = d0 / 3, s1 = d1 / 3, c0 = d0 - 3 * s0, c1 = d1 - 3 * s1;
	const float x0 = __shfl_sync(0xffffffffu, a0, s0), y0 = __shfl_sync(0xffffffffu, a1, s0), z0 = __shfl_sync(0xffffffffu, a2, s0);
	const float x1 = __shfl_sync(0xffffffffu, a0, s1), y1 = __shfl_sync(0xffffffffu, a1, s1), z1 = __shfl_sync(0xffffffffu, a2, s1);
	const float ax = c0 == 0 ? x0 : c0 == 1 ? y0 : z0, ay = c1 == 0 ? x1 : c1 == 1 ? y1 : z1;
	const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2));
	const int hq = hp * 16 + rr;
	*reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hq) * 64 + 2 * lane) =
			bf16x2(ax * rq * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rq * __fdividef(1.f, 1.f + __expf(-gf.y)));
#pragma unroll
	for (int q = 0; q < NE; ++q) {
		const int e = lane + 32 * q, c = e / 22, k = e - 22 * c;
		if (e < ncv * 22) __stcg(reinterpret_cast<float4*>(ra + c * 16 * SCR_RS + 4 * k), make_float4(0.f, 0.f, 0.f, 0.f));
	}
}
#define SWF_TPC(NS) 10
#define SWF_S_V(NS) (SWF_TPC(NS) * 8192)
#define SWF_S_TAB(NS) (2 * SWF_TPC(NS) * 8192)
#define SWF_S_RECV(NS) (SWF_S_TAB(NS) + 256)
#define SWF_S_RLSE(NS) (SWF_S_RECV(NS) + 16 * 256)
#define SWF_S_FLAG(NS) (SWF_S_RLSE(NS) + 16 * 4)
#define SWF_SMEM(NS) (SWF_S_FLAG(NS) + 16)
'''
 + _K_swf_body
 + r'''
template <int NS, bool PG1, int MERGE, bool PAIR, bool SPEC>
__global__ void __launch_bounds__(256, 1) swf_kernel(P p, SP sp) {
	const int kvl_r = p.kvlen[blockIdx.y];
	int kvl = SPEC ? p.pt_stride * p.page : kvl_r;
#pragma unroll 1
	for (int it = 0; it < 2; ++it) {
		if (swf_body<NS, PG1, MERGE, PAIR>(p, sp, kvl, kvl_r)) return;
		kvl = kvl_r;
	}
}
template <int NS, bool PG1> static void launch_swf1(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	cudaLaunchConfig_t lc = lc0;
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWF_SMEM(NS);
	static bool set = false;
	if (!set) {
		cudaFuncSetAttribute(swf_kernel<NS, PG1, 0, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWF_SMEM(NS));
		cudaFuncSetAttribute(swf_kernel<NS, PG1, 0, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWF_SMEM(NS));
		set = true;
	}
	if (lc.gridDim.y == 1) apdl_launch(&lc, swf_kernel<NS, PG1, 0, true, true>, p, sp);
	else apdl_launch(&lc, swf_kernel<NS, PG1, 0, true, false>, p, sp);
}
template <bool PG1> static void launch_swf(const cudaLaunchConfig_t& lc, const P& p, const SP& sp) {
	switch (p.nsplit) {
		case 128: launch_swf1<128, PG1>(lc, p, sp); break;
		case 64: launch_swf1<64, PG1>(lc, p, sp); break;
		case 32: launch_swf1<32, PG1>(lc, p, sp); break;
		case 16: launch_swf1<16, PG1>(lc, p, sp); break;
		case 8: launch_swf1<8, PG1>(lc, p, sp); break;
		case 4: launch_swf1<4, PG1>(lc, p, sp); break;
		case 2: launch_swf1<2, PG1>(lc, p, sp); break;
		default: launch_swf1<1, PG1>(lc, p, sp); break;
	}
}

#define SWG_T 6
#define SWG_TPC(NS) ((NS) >= 64 ? SWG_T : 4)   
#define SWG_S_V(NS) (SWG_TPC(NS) * 8192)
#define SWG_S_TAB(NS) (2 * SWG_TPC(NS) * 8192)
#define SWG_S_RECV(NS) (SWG_S_TAB(NS) + 256)
#define SWG_S_RLSE(NS) (SWG_S_RECV(NS) + 16 * 256)
#define SWG_S_FLAG(NS) (SWG_S_RLSE(NS) + 16 * 4)
#define SWG_SMEM(NS) (SWG_S_FLAG(NS) + 16)

'''
 + _K_swg_kernel
 + r'''


template <int NS, bool PG1> static void launch_swg1(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	cudaLaunchConfig_t lc = lc0;
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWG_SMEM(NS);
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(swg_kernel<NS, PG1, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWG_SMEM(NS)); set = true; }
	apdl_launch(&lc, swg_kernel<NS, PG1, 0, true>, p, sp);
}
template <bool PG1> static void launch_swg(const cudaLaunchConfig_t& lc, const P& p, const SP& sp) {
	switch (p.nsplit) {
		case 128: launch_swg1<128, PG1>(lc, p, sp); break;
		case 64: launch_swg1<64, PG1>(lc, p, sp); break;
		case 32: launch_swg1<32, PG1>(lc, p, sp); break;
		case 16: launch_swg1<16, PG1>(lc, p, sp); break;
		case 8: launch_swg1<8, PG1>(lc, p, sp); break;
		case 4: launch_swg1<4, PG1>(lc, p, sp); break;
		case 2: launch_swg1<2, PG1>(lc, p, sp); break;
		default: launch_swg1<1, PG1>(lc, p, sp); break;
	}
}

struct CP { const float* op; const float* lp; const __nv_bfloat16* qkv; __nv_bfloat16* out; int HQ, HKV, L, nsplit, B; };

template <int KPG>
__global__ void __launch_bounds__(512) combine_wide(CP p) {
	__shared__ float sacc[16][64];
	__shared__ float sm[16], sw[16];
	const int hq = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, g4 = tid >> 4, d4 = tid & 15, wid = tid >> 5;
	const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
	const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
	const int L = p.L, M = 8 * L, NS = p.nsplit;
	const int b = tok / L, j = tok - b * L, h = hq >> 3;
	const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
	asm volatile("griddepcontrol.launch_dependents;");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float l[KPG]; float4 o[KPG];
#pragma unroll
	for (int k = 0; k < KPG; k++) {
		const int s = min(g4 + 32 * k, NS - 1);
		l[k] = __ldcg(p.lp + row0 + (long)s * M);
		o[k] = __ldcg(reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4));
	}
#pragma unroll
	for (int k = 0; k < KPG; k++) if (g4 + 32 * k >= NS) l[k] = -INFINITY;
	float m = l[0];
#pragma unroll
	for (int k = 1; k < KPG; k++) m = fmaxf(m, l[k]);
	float ws = 0.f;
	float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int k = 0; k < KPG; k++) {
		const float w = l[k] > -INFINITY ? ex2(l[k] - m) : 0.f;
		acc.x = fmaf(w, o[k].x, acc.x); acc.y = fmaf(w, o[k].y, acc.y); acc.z = fmaf(w, o[k].z, acc.z); acc.w = fmaf(w, o[k].w, acc.w);
		ws += w;
	}
	{
		const float m2 = __shfl_xor_sync(0xffffffff, m, 16), ws2 = __shfl_xor_sync(0xffffffff, ws, 16);
		const float ax = __shfl_xor_sync(0xffffffff, acc.x, 16), ay = __shfl_xor_sync(0xffffffff, acc.y, 16);
		const float az = __shfl_xor_sync(0xffffffff, acc.z, 16), aw = __shfl_xor_sync(0xffffffff, acc.w, 16);
		const float mn = fmaxf(m, m2);
		const float f1 = m > -INFINITY ? ex2(m - mn) : 0.f, f2 = m2 > -INFINITY ? ex2(m2 - mn) : 0.f;
		acc.x = acc.x * f1 + ax * f2; acc.y = acc.y * f1 + ay * f2; acc.z = acc.z * f1 + az * f2; acc.w = acc.w * f1 + aw * f2;
		ws = ws * f1 + ws2 * f2; m = mn;
	}
	if ((tid & 31) < 16) {
		*reinterpret_cast<float4*>(&sacc[wid][4 * d4]) = acc;
		if (d4 == 0) { sm[wid] = m; sw[wid] = ws; }
	}
	__syncthreads();
	if (tid >= 16) return;
	float mm = sm[0];
#pragma unroll
	for (int g = 1; g < 16; g++) mm = fmaxf(mm, sm[g]);
	float a[4] = {0.f, 0.f, 0.f, 0.f}, wt = 0.f;
#pragma unroll
	for (int g = 0; g < 16; g++) {
		const float f = sm[g] > -INFINITY ? ex2(sm[g] - mm) : 0.f;
		wt += f * sw[g];
		const float4 v = *reinterpret_cast<const float4*>(&sacc[g][4 * d4]);
		a[0] += f * v.x; a[1] += f * v.y; a[2] += f * v.z; a[3] += f * v.w;
	}
	const float iw = __fdividef(1.f, wt);
	float ss = 0.f;
#pragma unroll
	for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
	for (int k2 = 8; k2 > 0; k2 >>= 1) ss += __shfl_xor_sync(0x0000ffff, ss, k2);
	const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	__nv_bfloat162 r0 = __floats2bfloat162_rn(a[0] * rr * sig.x, a[1] * rr * sig.y);
	__nv_bfloat162 r1 = __floats2bfloat162_rn(a[2] * rr * sig.z, a[3] * rr * sig.w);
	uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
	*reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

#define CTRIG 1
template <int NG>
__global__ void __launch_bounds__(NG * 16) combine_kernel(CP p) {
	__shared__ float sacc[NG][64];
	__shared__ float sm[NG], sw[NG];
	if (CTRIG) asm volatile("griddepcontrol.launch_dependents;");
	const int hq = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, g4 = tid >> 4, d4 = tid & 15;
	const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
	const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
	const int L = p.L, M = 8 * L, NS = p.nsplit;
	const int b = tok / L, j = tok - b * L, h = hq >> 3;
	const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float m = -INFINITY, ws = 0.f;
	float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
	for (int s0 = g4; s0 < NS; s0 += 4 * NG) {
		float l[4]; float4 o[4];
#pragma unroll
		for (int k = 0; k < 4; k++) {
			const int s = s0 + k * NG;
			if (s < NS) { l[k] = __ldcg(p.lp + row0 + (long)s * M); o[k] = __ldcg(reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4)); }
			else { l[k] = -INFINITY; o[k] = make_float4(0.f, 0.f, 0.f, 0.f); }
		}
		const float mn = fmaxf(fmaxf(m, fmaxf(l[0], l[1])), fmaxf(l[2], l[3]));
		if (mn > -INFINITY) {
			const float sc = ex2(m - mn);
			acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc; ws *= sc; m = mn;
#pragma unroll
			for (int k = 0; k < 4; k++) {
				const float w = ex2(l[k] - mn);
				acc.x = fmaf(w, o[k].x, acc.x); acc.y = fmaf(w, o[k].y, acc.y); acc.z = fmaf(w, o[k].z, acc.z); acc.w = fmaf(w, o[k].w, acc.w);
				ws += w;
			}
		}
	}
	*reinterpret_cast<float4*>(&sacc[g4][4 * d4]) = acc;
	if (d4 == 0) { sm[g4] = m; sw[g4] = ws; }
	__syncthreads();
	if (tid >= 16) return;
	float mm = -INFINITY;
#pragma unroll
	for (int g = 0; g < NG; g++) mm = fmaxf(mm, sm[g]);
	float a[4] = {0.f, 0.f, 0.f, 0.f}, wt = 0.f;
#pragma unroll
	for (int g = 0; g < NG; g++) {
		const float f = sm[g] > -INFINITY ? ex2(sm[g] - mm) : 0.f;
		wt += f * sw[g];
#pragma unroll
		for (int k = 0; k < 4; k++) a[k] += f * sacc[g][4 * d4 + k];
	}
	const float iw = __fdividef(1.f, wt);
	float ss = 0.f;
#pragma unroll
	for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
	for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0x0000ffff, ss, o);
	const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	__nv_bfloat162 r0 = __floats2bfloat162_rn(a[0] * rr * sig.x, a[1] * rr * sig.y);
	__nv_bfloat162 r1 = __floats2bfloat162_rn(a[2] * rr * sig.z, a[3] * rr * sig.w);
	uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
	*reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

__global__ void __launch_bounds__(128) combine_small(CP p) {
	if (CTRIG) asm volatile("griddepcontrol.launch_dependents;");
	const int tid = threadIdx.x, d4 = tid & 15;
	const int row = blockIdx.x * 8 + (tid >> 4);
	const int L = p.L, M = 8 * L, NS = p.nsplit;
	const bool on = row < p.B * L * p.HQ;
	const int tok = on ? row / p.HQ : 0, hq = on ? row - tok * p.HQ : 0;
	const long QS = (2 * p.HQ + 2 * p.HKV) * 64;
	const float4 sig = gate_sig(*reinterpret_cast<const uint2*>(p.qkv + tok * QS + (p.HQ + 2 * p.HKV) * 64 + hq * 64 + 4 * d4));
	const int b = tok / L, j = tok - b * L, h = hq >> 3;
	const long row0 = ((long)(b * p.HKV + h) * NS) * M + j * 8 + (hq & 7);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float l[8];
	float4 o[8];
#pragma unroll
	for (int s = 0; s < 8; s++) {
		if (s < NS) { l[s] = p.lp[row0 + (long)s * M]; o[s] = *reinterpret_cast<const float4*>(p.op + (row0 + (long)s * M) * 64 + 4 * d4); }
		else { l[s] = -INFINITY; o[s] = make_float4(0.f, 0.f, 0.f, 0.f); }
	}
	float mx = l[0];
#pragma unroll
	for (int s = 1; s < 8; s++) mx = fmaxf(mx, l[s]);
	float ws = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
	for (int s = 0; s < 8; s++) {
		const float w = l[s] > -INFINITY ? ex2(l[s] - mx) : 0.f;
		ws += w; a0 = fmaf(w, o[s].x, a0); a1 = fmaf(w, o[s].y, a1); a2 = fmaf(w, o[s].z, a2); a3 = fmaf(w, o[s].w, a3);
	}
	const float iw = __fdividef(1.f, ws);
	a0 *= iw; a1 *= iw; a2 *= iw; a3 *= iw;
	float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
	for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
	const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	__nv_bfloat162 r0 = __floats2bfloat162_rn(a0 * rr * sig.x, a1 * rr * sig.y);
	__nv_bfloat162 r1 = __floats2bfloat162_rn(a2 * rr * sig.z, a3 * rr * sig.w);
	uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&r0); ov.y = *reinterpret_cast<uint32_t*>(&r1);
	if (on) *reinterpret_cast<uint2*>(p.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
}

template <bool DEC, bool ROPE, bool PG1 = false> static void setup_attr() {
	static bool set = false;
	if (!set) {
		cudaFuncSetAttribute(attn_kernel<DEC, ROPE, PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, ASMEM);
		cudaFuncSetAttribute(attn_kernel<DEC, ROPE, PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		set = true;
	}
}

__device__ __forceinline__ void xfa_qks16(uint32_t* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
		: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint32_t xfa_h2(float x) { uint32_t v; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(v) : "f"(x)); return v; }
__device__ __forceinline__ uint32_t xfa_hmax2(uint32_t a, uint32_t b) { uint32_t v; asm("max.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ float xfa_hmaxlh(uint32_t v) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v)); return fmaxf(f.x, f.y); }
__device__ __forceinline__ uint32_t xfa_sx16nc(uint32_t s, uint32_t A8, uint32_t C8) {
	uint32_t v; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(s), "r"(A8), "r"(C8));
	asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
	return v;
}
__device__ __forceinline__ void xfa_fence16(uint32_t* d) {
#pragma unroll
	for (int i = 0; i < 16; i++) asm volatile("" : "+r"(d[i]) :: "memory");
}
__device__ __forceinline__ uint32_t xfa_sx16m(uint32_t s, uint32_t A8, uint32_t C8, uint32_t& mx) {
	uint32_t v; asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(s), "r"(A8), "r"(C8));
	asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
	asm("max.f16x2 %0, %0, %1;" : "+r"(mx) : "r"(v));
	return v;
}
#define FV_UNR 2
#define FV_BF 1
#define FV_SX 1
#define FV_FPA 1
#define FV_NIF 0
#define FV_SEGK 600
#define FV_COOP 1
#define FV_LONLY 0
#define FV_LAZY 1
#define FV_LZOFF 0.f
#define FV_LATESYNC 1
#define FV_NOMERGE 0
#define FV_NOPV 0
#define FV_NOTR 0
#define FV_NOQK 0
#define FV_RED4 1
#define FV_NORED 0
#define FV_NOFIN 0
#define FV_PVASYNC 1
#define FV_PREG 56
#define FV_CREG 104
#define FV_NT 640
#define FV_HNT 320
#define FV_ST 4
#define FV_MAXSEG 64
#define FV_OK 0
#define FV_OV (FV_ST * 8192)
#define FV_OVT (2 * FV_ST * 8192)
#define FV_OQ (FV_OVT + 4 * 4608)
#define FV_OSTK (FV_OQ + 8192)
#define FV_OSTV (FV_OSTK + 1024)
#define FV_OMB (FV_OSTV + 1024)
#define FV_OSEG (FV_OMB + 64)
#define FV_OCUM (FV_OSEG + FV_MAXSEG * 16)
#define FV_OMISC (FV_OCUM + (FV_MAXSEG + 2) * 4)
#define FV_SMEM (FV_OMISC + 64)
#define FV_HS ((FV_SMEM + 1023) & ~1023)
#define FV_SMEM2 (2 * FV_HS)

__device__ __forceinline__ float fv_ex2b(float sv, float ssc, float md) {
	const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
	return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ uint32_t vr_sx2nc(float a, float b, float A8, float C8) {
	uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
	asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
	return v;
}
__device__ __forceinline__ uint32_t fv_sx2m(float a, float b, float A8, float C8, uint32_t& mx) {
	uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
	asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
	asm("max.f16x2 %0, %0, %1;" : "+r"(mx) : "r"(v));
	return v;
}
__device__ __forceinline__ uint32_t fv_sx2(float a, float b, float A8, float C8) {
	uint32_t v; asm("cvt.rn.relu.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(fmaf(b, A8, C8)), "f"(fmaf(a, A8, C8)));
	asm("min.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x57E057E0u));
	asm("add.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64006400u));
	return v;
}
__device__ __forceinline__ uint32_t fv_e2x2(float a, float b) {
	return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void fv_wait(uint32_t a, uint32_t ph) {
	asm volatile("{\n .reg .pred p;\n FV_W:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 1000000;\n @!p bra FV_W;\n}"
							 :: "r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void fv_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }


#define FV_W0 1024
__device__ __forceinline__ int fv_bnd(int c, long long T, int Ge) {
	const bool unev = FV_W0 != 1024 && T >= 4LL * Ge;
	const int w0 = unev ? FV_W0 : 1024, w1 = unev ? 2048 - FV_W0 : 1024, H = Ge >> 1;
	const long long Wc = (long long)w0 * min(c, H) + (long long)w1 * max(0, c - H);
	const long long Wt = (long long)w0 * H + (long long)w1 * (Ge - H);
	return (int)((T * Wc) / Wt);
}
__device__ __forceinline__ int fv_owner(int X, long long T, int Ge) {
	int lo = 0, hi = Ge - 1;
	while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (fv_bnd(mid, T, Ge) <= X) lo = mid; else hi = mid - 1; }
	return lo;
}
#define FV_NIQ 0
#define FV_NIQA __attribute__((noinline)) __noinline__
#undef FV_NIQA
#define FV_NIQA __forceinline__
#define FV_NIFA __forceinline__
#define FV_YIELD 0
#define FV_PATCHNI 1
__device__ __noinline__ void fv_patch(uint8_t* smem, int t0, int seq, int e0, int wt, int h, int st) {
	const int nlo = max(t0, seq), nhi = min(t0 + 64, e0);
	if (wt < (nhi - nlo) * 8) {
		const int pos = nlo + (wt >> 3), cc = (wt >> 1) & 3, kv = wt & 1, rr = pos - t0, chh = 4 * h + cc;
		const uint4 v = *reinterpret_cast<const uint4*>(smem + (kv ? FV_OSTV : FV_OSTK) + (pos - seq) * 128 + chh * 16);
		*reinterpret_cast<uint4*>(smem + (kv ? FV_OV : FV_OK) + st * 8192 + swz(rr, chh)) = v;
	}
}
template <bool CF>
__device__ FV_NIQA void fv_qbuild(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int mt, const int r, const int c) {
	constexpr int L = 8;
	const int QS = (2 * p.HQ + 2 * p.HKV) * 64;
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const int j = 2 * mt + hh;
			const __nv_bfloat16* src = p.qkv + (long)(b * L + j) * QS + (kvh * 8 + r) * 64 + 4 * c;
			float x[16];
#pragma unroll
			for (int qq = 0; qq < 4; qq++) bf4(ld8(src + 16 * qq), x + 4 * qq);
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 16; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rinv = CF ? rsqrtf(ss * (1.f / 64.f) + 1e-5f) * 0.125f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const int row = 16 * mt + r + 8 * hh;
			uint8_t* qrow = smem + FV_OQ + h * 4096 + row * 64 + 4 * c;
#pragma unroll
			for (int qq = 0; qq < 4; qq++)
				*reinterpret_cast<uint32_t*>(qrow + ((qq ^ ((row >> 1) & 3)) << 4)) =
						fp8x4(x[4 * qq] * rinv, x[4 * qq + 1] * rinv, x[4 * qq + 2] * rinv, x[4 * qq + 3] * rinv);
		}
}
__device__ FV_NIQA void fv_stash(const P& p, uint8_t* smem, const int b, const int kvh, const int h, const int wt, const bool wcache,
																			const float ksc, const float vsc) {
	constexpr int L = 8;
	const int QS = (2 * p.HQ + 2 * p.HKV) * 64, HKV = p.HKV, ROWB = HKV * 64;
		if (wt < 64) {
			const int tok = wt >> 3, part = wt & 7;
			const long tb = (long)(b * L + tok) * QS;
			float x[8], y[8];
			bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + kvh) * 64 + 8 * part), x);
			bf8(*reinterpret_cast<const uint4*>(p.qkv + tb + (p.HQ + HKV + kvh) * 64 + 8 * part), y);
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const float ik = rinv / ksc, iv = 1.f / vsc;
			uint2 nk, nv;
			nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
			nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
			*reinterpret_cast<uint2*>(smem + FV_OSTK + tok * 128 + h * 64 + 8 * part) = nk;
			*reinterpret_cast<uint2*>(smem + FV_OSTV + tok * 128 + h * 64 + 8 * part) = nv;
			if (wcache) {
				const long off = (long)p.cloc[b * L + tok] * ROWB + kvh * 64 + 8 * part;
				*reinterpret_cast<uint2*>(p.kc + off) = nk;
				*reinterpret_cast<uint2*>(p.vc + off) = nv;
			}
		}
}
__device__ FV_NIFA void fv_fin(const P& p, const SP& sp, const int b, const int hp, const int grp, const int tid) {
	constexpr int L = 8, M = 64;
	const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64;
	float* acc = p.op + (long)grp * (2 * M) * 64;
	float* lac = p.lp + (long)grp * (2 * M);
			if (tid == 0) reinterpret_cast<int*>(sp.cnt)[grp] = 0;
			__threadfence();
			const int d4 = tid & 15;
#pragma unroll
			for (int rr = tid >> 4; rr < 2 * M; rr += 16) {
				float4 a = __ldcg(reinterpret_cast<const float4*>(acc + (long)rr * 64 + 4 * d4));
				const float lv = __ldcg(lac + rr);
				const int h2 = rr / M, mm = rr - h2 * M, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
				const uint2 graw = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
				const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
				a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
				float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
				for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
				const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
				const float4 sg2 = gate_sig(graw);
				__nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
				__nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
				uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
				*reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
				__stcg(reinterpret_cast<float4*>(acc + (long)rr * 64 + 4 * d4), make_float4(0.f, 0.f, 0.f, 0.f));
				if (d4 == 0) __stcg(lac + rr, 0.f);
			}
		}
#define FV_GCNT 4000
__device__ __forceinline__ void fv_fin_coop(const P& p, const SP& sp, const int B, const int hp, const int tid, const int ep, const int fvh) {
	constexpr int L = 8, M = 64;
	const int HKV = p.HKV, QS = (2 * p.HQ + 2 * HKV) * 64, pairs = HKV >> 1;
	const int G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
	int* gc = reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp;
	const int rows_ = B * 2 * M, R_ = (rows_ + G - 1) / G, rlo_ = cta * R_, rhi_ = min(rows_, rlo_ + R_);
	uint2 gpre = make_uint2(0u, 0u);
	{
		const int rg = rlo_ + (tid >> 4), d4 = tid & 15;
		if (rg < rhi_) {
			const int b = rg >> 7, rr = rg & 127, mm = rr & 63, hq = (hp * 2 + (rr >> 6)) * 8 + (mm & 7), tok = b * L + (mm >> 3);
			gpre = *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4);
		}
	}
	fv_bar(3 + 3 * fvh, 256);
	if (tid == 0) {
		int* cc = gc + (ep & 1);
		asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cc) : "memory");
		int v;
		for (;;) {
			asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cc) : "memory");
			if (v >= G) break;
			__nanosleep(32);
		}
		gc[2] = ep + 1;
		gc[(ep + 1) & 1] = 0;
	}
	fv_bar(3 + 3 * fvh, 256);
	const int rows = B * 2 * M, R = (rows + G - 1) / G;
	const int r_lo = cta * R, r_hi = min(rows, r_lo + R);
	const int d4 = tid & 15;
	for (int rb = r_lo; rb < r_hi; rb += 16) {
		const int rg = rb + (tid >> 4);
		const bool act = rg < r_hi;
		const int b = act ? rg >> 7 : 0, rr = rg & 127, grp = b * pairs + hp;
		float* acc = p.op + (long)grp * (2 * M) * 64;
		float* lac = p.lp + (long)grp * (2 * M);
		const int h2 = rr >> 6, mm = rr & 63, j = mm >> 3, hq = (hp * 2 + h2) * 8 + (mm & 7), tok = b * L + j;
		__nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)rr * 64 + 4 * d4;
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		if (act) { const uint2 u_ = __ldcg(reinterpret_cast<const uint2*>(accb)); const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.x)), f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_.y)); a = make_float4(f0.x, f0.y, f1.x, f1.y); }
		const float lv = act ? __ldcg(lac + rr) : 0.f;
		const uint2 graw = (rb == r_lo) ? gpre : (act ? *reinterpret_cast<const uint2*>(p.qkv + (long)tok * QS + (p.HQ + 2 * HKV) * 64 + hq * 64 + 4 * d4) : make_uint2(0u, 0u));
		const float iv = lv > 0.f ? __fdividef(1.f, lv) : 0.f;
		a.x *= iv; a.y *= iv; a.z *= iv; a.w *= iv;
		float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
		for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float4 sg2 = gate_sig(graw);
		__nv_bfloat162 o0 = __floats2bfloat162_rn(a.x * rs * sg2.x, a.y * rs * sg2.y);
		__nv_bfloat162 o1 = __floats2bfloat162_rn(a.z * rs * sg2.z, a.w * rs * sg2.w);
		uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&o0); ov.y = *reinterpret_cast<uint32_t*>(&o1);
		if (act) {
			*reinterpret_cast<uint2*>(sp.out + ((long)tok * p.HQ + hq) * 64 + 4 * d4) = ov;
			__stcg(reinterpret_cast<uint2*>(accb), make_uint2(0u, 0u));
			if (d4 == 0) __stcg(lac + rr, 0.f);
		}
	}
}
template <bool PG1, bool CF = false>
__global__ void __launch_bounds__(FV_NT, 1) fv_kernel(P p, SP sp) {
	S3P_ENTRY(sp.trig);
	extern __shared__ __align__(1024) uint8_t fv_smem_raw[];
	const int tid0 = threadIdx.x;
	const int fvh = __shfl_sync(0xffffffffu, tid0 < 512 ? (tid0 >> 8) : ((tid0 - 512) >> 6), 0);
	uint8_t* smem = fv_smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(fv_smem_raw) & 1023u)) & 1023u) + fvh * FV_HS;
	const uint32_t sbase = __shfl_sync(0xffffffffu, (uint32_t)__cvta_generic_to_shared(smem), 0);
	const uint32_t mbf = sbase + FV_OMB, mbe = mbf + 8 * FV_ST;
	int* seg = reinterpret_cast<int*>(smem + FV_OSEG);
	int* cum = reinterpret_cast<int*>(smem + FV_OCUM);
	int* misc = reinterpret_cast<int*>(smem + FV_OMISC);
	const int tid = tid0 < 512 ? tid0 - 256 * fvh : 256 + (tid0 - 512 - 64 * fvh), lane = tid & 31;
	const int wi = __shfl_sync(0xffffffffu, tid >> 5, 0);
	const int wgi = wi >> 2;
	const int hp = blockIdx.z, G = 2 * gridDim.x, cta = 2 * blockIdx.x + fvh;
	const int B = p.ws;
	constexpr int L = 8;
	const int HKV = p.HKV, ROWB = HKV * 64;

	const int kvl0_ = (FV_FPA && wi == 0 && lane < B) ? __ldg(p.kvlen + lane) : 0;
	const int ep_ = (FV_FPA && FV_COOP && wi == 0 && lane == 0) ? *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp + 2) : 0;
	if (tid == 0) {
		for (int i = 0; i < FV_ST; i++) { mb_init(mbf + 8 * i, 64); mb_init(mbe + 8 * i, 256); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	for (int i = tid; i < 4 * 128; i += FV_HNT)
		reinterpret_cast<uint32_t*>(smem + FV_OVT + (i >> 7) * 4608 + 4096)[i & 127] = 0x38383838u;
	if (wi == 0) {
		int run = 0;
		for (int b0 = 0; b0 < B; b0 += 32) {
			const int b = b0 + lane;
			int n = (FV_FPA && b0 == 0) ? kvl0_ : (b < B ? __ldg(p.kvlen + b) : 0);
			int incl = n;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += t; }
			if (b < B) cum[b + 1] = run + incl;
			run += __shfl_sync(0xffffffffu, incl, 31);
		}
		if (lane == 0) cum[0] = 0;
		__syncwarp();
		const long long T = run + (long long)(B - 1) * FV_SEGK;
		const int Ge = (int)min((long long)G, T);
		const double rG = (double)T / (double)Ge;
		int cs = cta < Ge ? (int)floor((double)cta * rG) : 0, ce = cta < Ge ? (int)floor((double)(cta + 1) * rG) : 0;
		if (FV_SEGK > 0) {
			int ns_ = 0, ne_ = 0;
			for (int b0 = 0; b0 < B; b0 += 32) {
				const int b = b0 + lane;
				const int vst = b < B ? cum[b] + b * FV_SEGK : 0x7fffffff;
				ns_ += __popc(__ballot_sync(0xffffffffu, vst <= cs));
				ne_ += __popc(__ballot_sync(0xffffffffu, vst <= ce));
			}
			cs = min(cs - (ns_ - 1) * FV_SEGK, cum[ns_]);
			ce = min(ce - (ne_ - 1) * FV_SEGK, cum[ne_]);
		}
		int ns = 0;
		for (int b0 = 0; b0 < B; b0 += 32) {
			const int b = b0 + lane;
			const bool in = b < B && cum[b + 1] > cs && cum[b] < ce;
			const unsigned m = __ballot_sync(0xffffffffu, in);
			if (in) {
				const int k = ns + __popc(m & ((1u << lane) - 1u));
				if (k < FV_MAXSEG) {
					seg[4 * k] = b; seg[4 * k + 1] = max(cs, cum[b]) - cum[b]; seg[4 * k + 2] = min(ce, cum[b + 1]) - cum[b];
				}
			}
			ns += __popc(m);
		}
		ns = min(ns, FV_MAXSEG);
		__syncwarp();
		__syncwarp();
		if (!(FV_COOP && FV_FPA)) for (int k = lane; k < ns; k += 32) {
			const int b = seg[4 * k];
			const double gT = (double)Ge / (double)T;
			seg[4 * k + 3] = (int)ceil((double)(cum[b + 1] + b * FV_SEGK) * gT) - (int)ceil((double)(cum[b] + b * FV_SEGK + 1) * gT) + 1;
		}
		if (lane == 0) misc[0] = ns;
		if (FV_COOP && lane == 0) misc[2] = FV_FPA ? ep_ : *reinterpret_cast<volatile int*>(reinterpret_cast<int*>(sp.cnt) + FV_GCNT + 4 * hp + 2);
	}
	fence_async();
	__syncthreads();
	const int nseg = misc[0];
	const int Ge = min(G, cum[B]);

	if (wgi == 2) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(FV_PREG));
		const int q = tid - 256, ch = q & 7, r0 = q >> 3;
		const int pshift = __ffs(p.page) - 1, pmask = p.page - 1;
		const uint8_t* kb = p.kc + hp * 128 + ch * 16;
		const uint8_t* vb = p.vc + hp * 128 + ch * 16;
		uint32_t so[8];
#pragma unroll
		for (int k = 0; k < 8; k++) { const int r = r0 + 8 * k; so[k] = r * 128 + ((ch ^ (r & 7)) << 4); }
		int gt = 0;
		for (int sg = 0; sg < nseg; sg++) {
			const int b = seg[4 * sg], s0 = seg[4 * sg + 1], e0 = seg[4 * sg + 2];
			const int kvl = cum[b + 1] - cum[b], seq = kvl - L, cend = min(e0, seq);
			const int* ptb = p.pt + (long)b * p.pt_stride;
			const int ntl = (e0 - s0 + 63) >> 6;
			if constexpr (CF) {
				const int idrow=(q>>5)*4+(lane&3)+8*(lane>>2);
				auto rowid=[&](int x) {
					const int pos=s0+64*x+idrow;
					return (x<ntl && pos<cend)?__ldg(ptb+(PG1?pos:(pos>>pshift))):0;
				};
				int id0=rowid(0),id1=rowid(1),id2=rowid(2);
				auto produce=[&](int x,int& id) {
					if(x>=ntl) return;
					int pg[8];
#pragma unroll
					for(int k=0;k<8;++k) pg[k]=__shfl_sync(0xffffffffu,id,(lane>>3)+4*k);
					id=rowid(x+3);
					const int st = gt & (FV_ST - 1);
					if (gt >= FV_ST) fv_wait(mbe + 8 * st, ((gt / FV_ST) - 1) & 1);
					const uint32_t kd = sbase + FV_OK + st * 8192, vd = sbase + FV_OV + st * 8192;
					const int t0 = s0 + 64 * x;
					if (t0 + 64 <= cend) {
#pragma unroll
						for (int k = 0; k < 8; k++) {
							const int pos = t0 + r0 + 8 * k;
							const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
							const size_t ro = (size_t)row * (unsigned)ROWB;
							cp16f(kd + so[k], kb + ro);
							cp16f(vd + so[k], vb + ro);
						}
					} else {
#pragma unroll
						for (int k = 0; k < 8; k++) {
							const int pos = t0 + r0 + 8 * k;
							if (pos < cend) {
								const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
								const size_t ro = (size_t)row * (unsigned)ROWB;
								cp16f(kd + so[k], kb + ro);
								cp16f(vd + so[k], vb + ro);
							} else if (pos >= e0) {
								cp16(kd + so[k], p.kc, 0);
								cp16(vd + so[k], p.vc, 0);
							}
						}
					}
					asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
					++gt;
				};
#pragma unroll 1
				for(int x=0;x<ntl;x+=3) {
					produce(x,id0);produce(x+1,id1);produce(x+2,id2);
				}
			} else {
				int pg[8];
				auto ldpg = [&](int x, int (&d)[8]) {
#pragma unroll
					for (int k = 0; k < 8; k++) {
						const int pos = s0 + 64 * x + r0 + 8 * k;
						d[k] = (x < ntl && pos < cend) ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : 0;
					}
				};
				ldpg(0, pg);
				for (int x = 0; x < ntl; x++, gt++) {
					int pn[8];
					ldpg(x + 1, pn);
					const int st = gt & (FV_ST - 1);
					if (gt >= FV_ST) fv_wait(mbe + 8 * st, ((gt / FV_ST) - 1) & 1);
					const uint32_t kd = sbase + FV_OK + st * 8192, vd = sbase + FV_OV + st * 8192;
					const int t0 = s0 + 64 * x;
					if (t0 + 64 <= cend) {
#pragma unroll
						for (int k = 0; k < 8; k++) {
							const int pos = t0 + r0 + 8 * k;
							const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
							const size_t ro = (size_t)row * (unsigned)ROWB;
							cp16f(kd + so[k], kb + ro);
							cp16f(vd + so[k], vb + ro);
						}
					} else {
#pragma unroll
						for (int k = 0; k < 8; k++) {
							const int pos = t0 + r0 + 8 * k;
							if (pos < cend) {
								const unsigned row = PG1 ? (unsigned)pg[k] : (unsigned)(pg[k] * p.page + (pos & pmask));
								const size_t ro = (size_t)row * (unsigned)ROWB;
								cp16f(kd + so[k], kb + ro);
								cp16f(vd + so[k], vb + ro);
							} else if (pos >= e0) {
								cp16(kd + so[k], p.kc, 0);
								cp16(vd + so[k], p.vc, 0);
							}
						}
					}
					asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbf + 8 * st) : "memory");
#pragma unroll
					for (int k = 0; k < 8; k++) pg[k] = pn[k];
				}
			}
		}
		asm volatile("cp.async.wait_all;" ::: "memory");
		return;
	}

	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(FV_CREG));
	const int h = wgi, mt = wi & 3, r = lane >> 2, c = lane & 3, wt = tid & 127;
	const int QS = (2 * p.HQ + 2 * HKV) * 64, kvh = hp * 2 + h;
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float scale = CF ? p.sl2 * p.qsf * ksc * 8.f : p.sl2 * p.qsf * ksc;
	const float Mref = 64.f * p.qsf * p.sl2;
	const int M = 64;
	const uint32_t qlo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OQ + h * 4096) & 0x3FFFF) >> 4) | 0x10000u, 0);
	const uint32_t klo = __shfl_sync(0xffffffffu, (uint32_t)(((sbase + FV_OK + h * 64) & 0x3FFFF) >> 4) | 0x10000u, 0);
	const uint64_t dq0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo, dq1 = dq0 + 2;
	const uint64_t dk0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo, dk1 = dk0 + 2;
	int gt = 0;
	for (int sg = 0; sg < nseg; sg++) {
		const int b = __shfl_sync(0xffffffffu, seg[4 * sg], 0), s0 = __shfl_sync(0xffffffffu, seg[4 * sg + 1], 0), e0 = __shfl_sync(0xffffffffu, seg[4 * sg + 2], 0);
		const int kvl = __shfl_sync(0xffffffffu, cum[b + 1] - cum[b], 0), seq = kvl - L;
		const int ntl = (e0 - s0 + 63) >> 6;
		fv_bar(1 + h + 3 * fvh, 128);
		fv_qbuild<CF>(p, smem, b, kvh, h, mt, r, c);
		if (e0 > seq) fv_stash(p, smem, b, kvh, h, wt, e0 == kvl, ksc, vsc);
		fence_async();
		fv_bar(1 + h + 3 * fvh, 128);
		float o[36];
#pragma unroll
		for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
		float mrow[2] = {-1e30f, -1e30f}; (void)mrow;
		float off0 = 0.f, off1 = 0.f;
		const int qpos0 = seq + 2 * mt, qpos1 = qpos0 + 1;
		uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	constexpr int FVU = CF ? 1 : FV_UNR;
#pragma unroll (FVU)
		for (int x = 0; x < ntl; x++, gt++) {
			const int st = gt & (FV_ST - 1);
			fv_wait(mbf + 8 * st, (gt / FV_ST) & 1);
			if (FV_YIELD > 0 && cta * 2 < Ge) __nanosleep(FV_YIELD);
			const int t0 = s0 + 64 * x;
			if (t0 + 64 > seq && t0 < e0) {
				fv_patch(smem, t0, seq, e0, wt, h, st);
				fence_async();
				fv_bar(1 + h + 3 * fvh, 128);
			}
			typename std::conditional<CF, uint32_t, float>::type s[CF ? 16 : 32];
			wg_fence();
			if constexpr (CF) {
				xfa_qks16(s, dq0, dk0 + (uint64_t)(st * 512), 0);
				xfa_qks16(s, dq1, dk1 + (uint64_t)(st * 512), 1);
			} else {
				if (!FV_NOQK) {
				wg_qks(s, dq0, dk0 + (uint64_t)(st * 512), 0);
				wg_qks(s, dq1, dk1 + (uint64_t)(st * 512), 1);
				} else {
#pragma unroll
					for (int i = 0; i < 32; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
				}
			}
			wg_commit();
			const int vbuf = gt & 1;
			{
				const int T = lane, ri = T & 7, mi = T >> 3;
				const uint32_t src = sbase + FV_OV + st * 8192, dst = sbase + FV_OVT + (vbuf * 2 + h) * 4608;
#pragma unroll
				for (int n2 = 0; n2 < (FV_NOTR ? 0 : 2); n2++) {
					const int n = 2 * mt + n2;
					const int kk = 16 * (n >> 1) + 8 * (mi & 1) + ri, chv = 4 * h + 2 * (n & 1) + (mi >> 1);
					uint32_t r0, r1, r2, r3;
					asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src + kk * 128 + ((chv ^ ri) << 4)) : "memory");
					const uint32_t sA = T < 16 ? 0x6420u : 0x7531u, sB = T < 16 ? 0x7531u : 0x6420u;
					const uint32_t w0 = prmt(r0, r1, sA), w1 = prmt(r0, r1, sB), w2 = prmt(r2, r3, sA), w3 = prmt(r2, r3, sB);
					const int d = 16 * (2 * (n & 1) + (mi >> 1)) + 2 * ri + ((mi & 1) ? (ri < 4) : (ri >= 4)), qd = n >> 1;
					asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(dst + (d >> 3) * 512 + (d & 7) * 64 + ((qd ^ ((d >> 1) & 3)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
				}
			}
			wg_wait0();
			if constexpr (CF) xfa_fence16(s); else fence32(s);
			fence36(o);
#pragma unroll
			for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
			mb_arrive(mbe + 8 * st);
			const bool interior = (t0 + 64 <= e0) && (t0 + 63 <= seq);
			if (!interior) {
				if constexpr (CF) {
#pragma unroll
					for (int j = 0; j < 16; j++) {
						const int hh = j & 1, nt = j >> 1;
						const int qpos = hh ? qpos1 : qpos0;
						const int pos = t0 + nt * 8 + 2 * c;
						const bool k0 = (pos < e0 && pos <= qpos), k1 = (pos + 1 < e0 && pos + 1 <= qpos);
						s[j] = (s[j] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
					}
				} else {
#pragma unroll
					for (int i = 0; i < 32; i++) {
						const int hh = (i >> 1) & 1, nt = i >> 2, e = i & 1;
						const int qpos = hh ? qpos1 : qpos0;
						const int pos = t0 + nt * 8 + 2 * c + e;
						s[i] = (pos < e0 && pos <= qpos) ? s[i] : -INFINITY;
					}
				}
			}
			uint32_t tA_mx[2] = {0u, 0u};
			auto packp = [&]() {
				if constexpr (CF) {
					tA_mx[0] = 0u; tA_mx[1] = 0u;
					const uint32_t sc8h = xfa_h2(8.f * scale), c8o0h = xfa_h2(55.625f - 8.f * off0), c8o1h = xfa_h2(55.625f - 8.f * off1);
#pragma unroll
					for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
						for (int hi = 0; hi < 2; hi++)
#pragma unroll
							for (int hr = 0; hr < 2; hr++) {
								const int n0 = 4 * kb2 + 2 * hi; const uint32_t c8oh = hr ? c8o1h : c8o0h;
								pa[kb2][2 * hi + hr] = prmt(xfa_sx16m(s[2 * n0 + hr], sc8h, c8oh, tA_mx[hr]),
																						 xfa_sx16m(s[2 * (n0 + 1) + hr], sc8h, c8oh, tA_mx[hr]), 0x6420u);
							}
				} else {
					tA_mx[0] = 0u; tA_mx[1] = 0u;
#pragma unroll
					for (int kb2 = 0; kb2 < 2; kb2++)
#pragma unroll
						for (int hi = 0; hi < 2; hi++)
#pragma unroll
							for (int hr = 0; hr < 2; hr++) {
								const int n0 = 4 * kb2 + 2 * hi; const float of = hr ? off1 : off0, mdo = 196608.f - of, sc8 = 8.f * scale, c8o = 55.625f - 8.f * of; (void)mdo; (void)sc8; (void)c8o;

								pa[kb2][2 * hi + hr] = prmt(fv_sx2m(s[4 * n0 + 2 * hr], s[4 * n0 + 2 * hr + 1], sc8, c8o, tA_mx[hr]),
																						 fv_sx2m(s[4 * (n0 + 1) + 2 * hr], s[4 * (n0 + 1) + 2 * hr + 1], sc8, c8o, tA_mx[hr]), 0x6420u);

							}
				}
			};
			auto rowmax = [&](float& m0, float& m1) {
				if constexpr (CF) {
					uint32_t h0 = s[0], h1 = s[1];
#pragma unroll
					for (int nt = 1; nt < 8; nt++) { h0 = xfa_hmax2(h0, s[2 * nt]); h1 = xfa_hmax2(h1, s[2 * nt + 1]); }
					m0 = xfa_hmaxlh(h0); m1 = xfa_hmaxlh(h1);
				} else {
					m0 = -INFINITY; m1 = -INFINITY;
#pragma unroll
					for (int nt = 0; nt < 8; nt++) { m0 = fmaxf(m0, fmaxf(s[4 * nt], s[4 * nt + 1])); m1 = fmaxf(m1, fmaxf(s[4 * nt + 2], s[4 * nt + 3])); }
				}
				m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
				m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
				m0 *= scale; m1 *= scale;
			};
			if (x == 0) {
				float m0, m1; rowmax(m0, m1);
				off0 = m0 == -INFINITY ? 0.f : m0 - FV_LZOFF; off1 = m1 == -INFINITY ? 0.f : m1 - FV_LZOFF;
				packp();
			} else {
				packp();
				uint32_t tA_m; asm("max.f16x2 %0, %1, %2;" : "=r"(tA_m) : "r"(tA_mx[0]), "r"(tA_mx[1]));
				int ov; asm("{ .reg .pred a, b; setp.gt.f16x2 a|b, %1, %2; or.pred a, a, b; selp.s32 %0, 1, 0, a; }" : "=r"(ov) : "r"(tA_m), "r"(0x64796479u));
				if (__any_sync(0xffffffffu, ov != 0)) {
					float m0, m1; rowmax(m0, m1);
					const float n0 = fmaxf(m0, off0), n1 = fmaxf(m1, off1);
					const float al0 = ex2(off0 - n0), al1 = ex2(off1 - n1);
#pragma unroll
					for (int i = 0; i < 36; i++) o[i] *= ((i >> 1) & 1) ? al1 : al0;
					off0 = n0; off1 = n1;
					packp();
				}
			}
			fence_async();
			fv_bar(1 + h + 3 * fvh, 128);
			fence36(o);
			const uint64_t dv = mkdesc64(sbase + FV_OVT + (vbuf * 2 + h) * 4608);
			wg_fence();
			if (!FV_NOPV) {
			wg_pv72f8(o, pa[0], dv, 1);
			wg_pv72f8(o, pa[1], dv + 2, 1);
			}
			wg_commit();
		}
		wg_wait0();
		fence36(o);
#pragma unroll
		for (int e = 0; e < 8; e++) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
		const int grp = b * (HKV >> 1) + hp;
		float* acc = p.op + (long)grp * (2 * M) * 64;
		float* lac = p.lp + (long)grp * (2 * M);
#pragma unroll
		for (int hh = 0; hh < 2; hh++) {
			const float l = o[32 + 2 * hh];
			const int row = h * M + 16 * mt + r + 8 * hh;
			{
				const bool lv_ = l > 0.f;
				const float w = lv_ ? ex2((hh ? off1 : off0) + __log2f(l) - Mref) : 0.f, f = lv_ ? w * vsc / l : 0.f;
				uint32_t Wd[8];
#pragma unroll
				for (int t = 0; t < 8; ++t) { __nv_bfloat162 h_ = __floats2bfloat162_rn(o[4 * t + 2 * hh] * f, o[4 * t + 2 * hh + 1] * f); Wd[t] = *reinterpret_cast<uint32_t*>(&h_); }
				const bool hi2 = (c & 2) != 0, hi1 = (c & 1) != 0;
				__nv_bfloat16* arb = reinterpret_cast<__nv_bfloat16*>(p.op) + (long)grp * (2 * M) * 64 + (long)row * 64;
#pragma unroll
				for (int blk = 0; blk < 2; ++blk) {
					const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
					const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
					const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);
					const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
					const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);
					const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
					const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
					if (lv_ && !FV_NORED) asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(arb + 8 * (4 * blk + c)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
				}
				if (lv_ && c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
			}
			if (false) {
				const float lse = 0.f, w = 0.f, f = 0.f; float* ar = acc; (void)lse; (void)ar;
				const bool odd = c & 1;
#pragma unroll
				for (int nd = 0; nd < 8; nd += 2) {
					const float a0 = o[4 * nd + 2 * hh] * f, a1 = o[4 * nd + 2 * hh + 1] * f;
					const float b0 = o[4 * nd + 4 + 2 * hh] * f, b1 = o[4 * nd + 4 + 2 * hh + 1] * f;
					const float x0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : b0, 1), x1 = __shfl_xor_sync(0xffffffffu, odd ? a1 : b1, 1);
					if (!FV_NORED)
					asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc + (long)row * 64 + 8 * (nd + (odd ? 1 : 0)) + 4 * (c >> 1)),
											 "f"(odd ? x0 : a0), "f"(odd ? x1 : a1), "f"(odd ? b0 : x0), "f"(odd ? b1 : x1) : "memory");
				}
				if (c == 0) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(lac + row), "f"(w) : "memory");
			}
		}
	}
	fv_fin_coop(p, sp, B, hp, tid, misc[2], fvh);
}
template <bool PG1, bool CF = false> static void setup_fv() {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(fv_kernel<PG1, CF>, cudaFuncAttributeMaxDynamicSharedMemorySize, FV_SMEM2 + 1024); set = true; }
}
int fv_occupancy() {
	int n = 0; setup_fv<true>();
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fv_kernel<true>, FV_NT, FV_SMEM2 + 1024);
	return 2 * n;
}


int attn_occupancy(int L, int ws) {
	if (ws == 3) return fv_occupancy();
	int n = 0;
	if (L > 1 && ws) return 1;
	if (L == 1) { setup_attr<true, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<true, true, false>, NTHR, ASMEM); }
	else { setup_attr<false, true>(); cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, attn_kernel<false, true, false>, NTHR, ASMEM); }
	return n;
}

#define VR_R16 1
#define VR_UNEV 0
#define VR_NT 256
#define VR_ST 3
#define VR_IS 6
#define VR_OK 0
#define VR_OV (VR_ST * 8192)
#define VR_OIDX (2 * VR_ST * 8192)
#define VR_OKVQ (VR_OIDX + 2048)
#define VR_OQ8 (VR_OKVQ + 18432)
#define VR_OKVST (VR_OQ8 + 8192)
#define VR_OKN (VR_OKVST + 4096)
#define VR_OVN (VR_OKN + 1024)
#define VR_OCS (VR_OVN + 1024)
#define VR_OSN (VR_OCS + 1024)
#define VR_OIF (VR_OSN + 1024)
#define VR_OSCL (VR_OIF + 128)
#define VR_OCLOC (VR_OSCL + 16)
#define VR_OSENSE (VR_OCLOC + 64)
#define VR_SMEM (VR_OSENSE + 16)
#define VR_CB 4096
#define VR_EP 8192
#define VR_TK 12288
struct VRP {
	const __nv_bfloat16* qkv; const int* seq; const long long* cloc;
	uint8_t* kc; uint8_t* vc; const int* pt; const float* ks; const float* vs; const float* invf;
	__nv_bfloat16* out; float* wacc; float* wl; int* cnt;
	int B, Hq, Hkv, lp, P, max_pages, ldq, lrb, window, rope, ns, nc;
	unsigned magic; float ssc, mref; int unev, w0;
	int trig;
};
__device__ __forceinline__ uint32_t vr_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void vr_cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_cp16p(uint32_t d, const void* s, int n, bool pr) {
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}" :: "r"(d), "l"(s), "r"(n), "r"((int)pr));
}
__device__ __forceinline__ void vr_cp4(uint32_t d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void vr_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int N> __device__ __forceinline__ void vr_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
__device__ __forceinline__ void vr_wgbar(int h) { asm volatile("bar.sync %0, 128;" :: "r"(3 + h) : "memory"); }
__device__ __forceinline__ float vr_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t vr_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ uint32_t vr_e4x4(float a, float b, float c, float d) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t vr_e4(float x) { return (uint32_t)(uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float vr_ex2b(float sv, float ssc, float md) {
	const float v = fmaxf(fmaf(sv, ssc, md), 196584.f);
	return __uint_as_float(__float_as_uint(v) * 131072u + (0x3F800000u - 361140u));
}
__device__ __forceinline__ void vr_pfence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void vr_rf(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void vr_ru(uint32_t& r) { asm volatile("" : "+r"(r)); }
__device__ __forceinline__ float vr_qmax(float v) {
	v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float vr_qsum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); return v + __shfl_xor_sync(0xffffffffu, v, 2); }
__device__ __forceinline__ float vr_osum(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float vr_sig(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
__device__ __forceinline__ void vr_red4(float* a, float x, float y, float z, float w) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ uint32_t vr_bf2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void vr_red4h(__nv_bfloat16* a, float x, float y, float z, float w) {
	asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" :: "l"(a), "r"(vr_bf2(x, y)), "r"(vr_bf2(z, w)) : "memory");
}
__device__ __forceinline__ void vr_unbf8(const uint4 u, float* y) {
	const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
	for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); y[2 * e] += f.x; y[2 * e + 1] += f.y; }
}
__device__ __forceinline__ void vr_red1(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(x) : "memory"); }
__device__ __forceinline__ void vr_qk(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
			: "l"(da), "l"(db), "r"(acc));
}
'''
 + _K_vr_pv
 + r'''
__device__ __forceinline__ void vr_wgf() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void vr_wgc() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void vr_wgw() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ uint64_t vr_d64(uint32_t a) {
	return (uint64_t)((a & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __noinline__ void vr_trap() { __trap(); }
#define VR_HOIST 1
#define VR_RING 1
#define V2_OK 0
#define V2_OV (2 * VR_ST * 8192)
#define V2_OIDX (4 * VR_ST * 8192)
#define V2_OKVQ (V2_OIDX + 4096)
#define V2_OQ8 (V2_OKVQ + 36864)
#define V2_OKVST (V2_OQ8 + 8192)
#define V2_OKN (V2_OKVST + 4096)
#define V2_OVN (V2_OKN + 1024)
#define V2_OCS (V2_OVN + 1024)
#define V2_OSN (V2_OCS + 1024)
#define V2_OIF (V2_OSN + 1024)
#define V2_OSCL (V2_OIF + 128)
#define V2_OCLOC (V2_OSCL + 16)
#define V2_OSENSE (V2_OCLOC + 64)
#define V2_SMEM (V2_OSENSE + 16)
template <bool V2, bool SPEC, bool COOP, bool STM>
__device__ __forceinline__ bool vr_split(const VRP& p, uint8_t* sm, const int b_, const int pair_, const int split_, const int start_,
																				 const int end_, const int seq_, const int nkeys_, const int nact_, const int seq_real) {
	constexpr int L = 8, NT = V2 ? 512 : VR_NT, RPP = V2 ? 32 : NT / 8;
	constexpr int o_K = V2 ? V2_OK : VR_OK, o_V = V2 ? V2_OV : VR_OV, o_IDX = V2 ? V2_OIDX : VR_OIDX, o_KVQ = V2 ? V2_OKVQ : VR_OKVQ, o_Q8 = V2 ? V2_OQ8 : VR_OQ8, o_KVST = V2 ? V2_OKVST : VR_OKVST, o_KN = V2 ? V2_OKN : VR_OKN, o_VN = V2 ? V2_OVN : VR_OVN, o_CS = V2 ? V2_OCS : VR_OCS, o_SN = V2 ? V2_OSN : VR_OSN, o_IF = V2 ? V2_OIF : VR_OIF, o_SCL = V2 ? V2_OSCL : VR_OSCL, o_CLOC = V2 ? V2_OCLOC : VR_OCLOC, o_SENSE = V2 ? V2_OSENSE : VR_OSENSE;
	const int b = __shfl_sync(0xffffffffu, b_, 0), pair = __shfl_sync(0xffffffffu, pair_, 0), split = __shfl_sync(0xffffffffu, split_, 0);
	const int start = __shfl_sync(0xffffffffu, start_, 0), end = __shfl_sync(0xffffffffu, end_, 0), seq = __shfl_sync(0xffffffffu, seq_, 0);
	const int nkeys = __shfl_sync(0xffffffffu, nkeys_, 0), nact0 = __shfl_sync(0xffffffffu, nact_, 0);
	const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
	const int tig = lane & 3, g = lane >> 2;
	const int chain = V2 ? __shfl_sync(0xffffffffu, tid >> 8, 0) : 0, ctid = V2 ? (tid & 255) : tid;
	const int bp = b * (p.Hkv >> 1) + pair;
	const int copy = split % p.nc;
	const int ntiles = (end - start + 63) >> 6;
	const int ntc = V2 ? (ntiles - chain + 1) >> 1 : ntiles;
	const uint32_t sb = vr_sa(sm);
	int* idx = reinterpret_cast<int*>(sm + o_IDX);
	const __nv_bfloat16* qst = reinterpret_cast<const __nv_bfloat16*>(sm + o_KVQ);
	const __nv_bfloat16* kvst = reinterpret_cast<const __nv_bfloat16*>(sm + o_KVST);
	float* cs = reinterpret_cast<float*>(sm + o_CS);
	float* sn = reinterpret_cast<float*>(sm + o_SN);
	const float* ifq = reinterpret_cast<const float*>(sm + o_IF);
	const float* scl = reinterpret_cast<const float*>(sm + o_SCL);
	const long long* clo = reinterpret_cast<const long long*>(sm + o_CLOC);
	const int* ptr = p.pt + b * p.max_pages;
	const int prow = ctid >> 1, phalf = ctid & 1, cch = ctid & 7, crow = ctid >> 3;
	auto issue_idx = [&](int y, int is_in) {
		if (phalf == 0 && prow < 64 && y < ntc) {
			const int pos = start + (V2 ? 2 * y + chain : y) * 64 + prow;
			if (pos < end && pos < seq) vr_cp4(V2 ? sb + V2_OIDX + chain * 2048 + ((y % VR_IS) * 64 + prow) * 4 : sb + VR_OIDX + (((VR_RING ? is_in : y % VR_IS)) * 64 + prow) * 4, ptr + (pos >> p.lp));
		}
	};
	auto issue_kv = [&](int x, bool with_new, int st_in, int is_in) {
		const int st = V2 ? chain * VR_ST + x % VR_ST : (VR_RING ? st_in : x % VR_ST);
		const int* ix = V2 ? idx + chain * 512 + (x % VR_IS) * 64 : idx + (VR_RING ? is_in : x % VR_IS) * 64;
		const int xg = V2 ? 2 * x + chain : x;
		const uint32_t kst = sb + o_K + st * 8192, vst = sb + o_V + st * 8192;
		const uint32_t col = (uint32_t)(pair * 128 + cch * 16);
		if (with_new && p.lp == 0 && start + xg * 64 + 64 <= min(end, seq)) {
#pragma unroll
			for (int k = 0; k < 64 / RPP; ++k) {
				const int r = crow + RPP * k;
				const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
				const uint32_t off = ((uint32_t)ix[r] << p.lrb) + col;
				vr_cp16(kst + so, p.kc + off);
				vr_cp16(vst + so, p.vc + off);
			}
			return;
		}
		bool gen = false;
#pragma unroll
		for (int k = 0; k < 64 / RPP; ++k) {
			const int r = crow + RPP * k;
			const int pos = start + xg * 64 + r;
			const uint32_t so = r * 128 + ((cch ^ (r & 7)) << 4);
			if (pos < end && pos < seq) {
				const uint32_t off = ((((uint32_t)ix[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + col;
				vr_cp16(kst + so, p.kc + off);
				vr_cp16(vst + so, p.vc + off);
			} else if (pos < end) {
				if (with_new) {
					*reinterpret_cast<uint4*>(sm + o_K + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + o_KN + (pos - seq) * 128 + cch * 16);
					*reinterpret_cast<uint4*>(sm + o_V + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + o_VN + (pos - seq) * 128 + cch * 16);
					gen = true;
				}
			} else {
				*reinterpret_cast<uint4*>(sm + o_K + st * 8192 + so) = make_uint4(0, 0, 0, 0);
				*reinterpret_cast<uint4*>(sm + o_V + st * 8192 + so) = make_uint4(0, 0, 0, 0);
			}
		}
		if (gen) vr_pfence();
	};
	int tidL = tid;
	const bool has_new = end > seq;
#pragma unroll
	for (int y = 0; y < VR_ST - 1; ++y) issue_idx(y, y);
	vr_commit();
	if (!V2) S3P_ENTRY(p.trig);
	if (SPEC) { asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL)); }
#pragma unroll
	for (int e0 = 0; e0 < L * 16 * 8; e0 += NT) {
		const int e = e0 + tidL, rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
		vr_cp16(sb + o_KVQ + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + j) * p.ldq + (16 * pair + hh) * 64 + ch * 8);
	}
	if (has_new && (!V2 || tidL < 256)) {
		const int e = tidL, rr = e >> 3, ch = e & 7;
		const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
		const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
		vr_cp16(sb + o_KVST + (rr * 64 + ch * 8) * 2, p.qkv + (b * L + jj) * p.ldq + col);
	}
	if (tidL < 8) vr_cp16(sb + o_IF + tidL * 16, p.invf + tidL * 4);
	else if (tidL == 8) vr_cp4(sb + o_SCL, p.ks);
	else if (tidL == 9) vr_cp4(sb + o_SCL + 4, p.vs);
	else if (COOP && tidL == 10) vr_cp4(sb + o_SENSE, p.cnt + VR_EP + bp);
	else if (tidL >= 16 && tidL < 16 + L) {
		const int jj = tidL - 16;
		asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(sb + o_CLOC + jj * 8), "l"(p.cloc + b * L + jj));
	}
	vr_commit();
	if (split == 0 && tidL < L * 16) {
		const __nv_bfloat16* gp = p.qkv + (b * L + (tidL >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (tidL & 15)) * 64;
		asm volatile("prefetch.global.L2 [%0];" :: "l"(gp));
	}
	vr_wait<1>();
	__syncthreads();
	if (SPEC && seq_real != seq) {
		vr_wait<0>();
		__syncthreads();
		return false;
	}
	if (!V2 || 0 < ntc) issue_kv(0, false, 0, 0);
	issue_idx(2, 2);
	vr_commit();
	if (1 < ntc) issue_kv(1, false, 1, 1);
	issue_idx(3, 3);
	vr_commit();
	vr_wait<2>();
	__syncthreads();
	if (p.rope && (!V2 || tidL < 256)) {
		const int j = tidL >> 5, i = tidL & 31;
		const float ang = (float)(seq + j) * ifq[i];
		const float kq = rintf(ang * 0.15915493667125702f);
		float rr = fmaf(-kq, 6.25f, ang);
		rr = fmaf(-kq, 0.03318530693650246f, rr);
		rr = fmaf(-kq, 2.430837753308879e-10f, rr);
		float sv, cv;
		__sincosf(rr, &sv, &cv);
		cs[tidL] = cv; sn[tidL] = sv;
	}
	__syncthreads();
	const float kscale = scl[0], vscale = scl[1];
	const float ssc = p.ssc * kscale * 8.f;
	if (!V2 || tidL < 256) {
		const int q4 = tidL & 3;
#pragma unroll
		for (int ps = 0; ps < 2; ++ps) {
			const int rr = ps * 64 + (tidL >> 2), j = rr >> 4, hh = rr & 15;
			const uint4 qa = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16);
			const uint4 qb = *reinterpret_cast<const uint4*>(qst + rr * 64 + q4 * 16 + 8);
			const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
			const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
			float x[16];
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 fa = __bfloat1622float2(ha[e]), fb = __bfloat1622float2(hb[e]);
				x[2 * e] = fa.x; x[2 * e + 1] = fa.y; x[8 + 2 * e] = fb.x; x[9 + 2 * e] = fb.y;
			}
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int e = 0; e < 16; ++e) x[e] *= r * 0.125f;
			if (p.rope) {
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					const int i = q4 * 8 + e;
					const float c = cs[j * 32 + i], s = sn[j * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
					x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
				}
			}
			const int hk = hh >> 3, r4 = j * 8 + (hh & 7);
			*reinterpret_cast<uint4*>(sm + o_Q8 + hk * 4096 + r4 * 64 + ((q4 ^ ((r4 >> 1) & 3)) << 4)) =
					make_uint4(vr_e4x4(x[0], x[1], x[2], x[3]), vr_e4x4(x[4], x[5], x[6], x[7]), vr_e4x4(x[8], x[9], x[10], x[11]),
										 vr_e4x4(x[12], x[13], x[14], x[15]));
		}
	}
	vr_pfence();
	if (has_new && (!V2 || tidL < 256)) {
		const int rr = tidL >> 3, part = tidL & 7;
		const int kind = rr >> 4, jj = (rr & 15) >> 1, hh = rr & 1;
		const uint4 kv = *reinterpret_cast<const uint4*>(kvst + rr * 64 + part * 8);
		const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
		float x[8];
#pragma unroll
		for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h2[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
		ss = vr_osum(ss);
		float sc;
		if (kind == 0) {
			const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int e = 0; e < 8; ++e) x[e] *= r;
			if (p.rope) {
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					const int i = part * 4 + e;
					const float c = cs[jj * 32 + i], s = sn[jj * 32 + i], a0 = x[2 * e], a1 = x[2 * e + 1];
					x[2 * e] = a0 * c - a1 * s; x[2 * e + 1] = a0 * s + a1 * c;
				}
			}
			sc = __fdividef(1.f, kscale);
		} else {
			sc = __fdividef(1.f, vscale);
		}
		uint32_t w0 = 0, w1 = 0;
#pragma unroll
		for (int e = 0; e < 4; ++e) { w0 |= vr_e4(x[e] * sc) << (8 * e); w1 |= vr_e4(x[4 + e] * sc) << (8 * e); }
		*reinterpret_cast<uint2*>(sm + (kind == 0 ? o_KN : o_VN) + jj * 128 + hh * 64 + part * 8) = make_uint2(w0, w1);
		const int pos = seq + jj;
		if (pos >= start && pos < end) {
			const uint32_t off = ((uint32_t)clo[jj] << p.lrb) + (uint32_t)((2 * pair + hh) * 64 + part * 8);
			*reinterpret_cast<uint2*>((kind == 0 ? p.kc : p.vc) + off) = make_uint2(w0, w1);
		}
	}
	__syncthreads();
	if (has_new) {
		for (int x = 0; x < VR_ST - 1 && x < ntc; ++x) {
			const int st = V2 ? chain * VR_ST + x % VR_ST : x % VR_ST;
#pragma unroll
			for (int k = 0; k < 64 / RPP; ++k) {
				const int r = crow + RPP * k, pos = start + (V2 ? 2 * x + chain : x) * 64 + r;
				if (pos >= seq && pos < end) {
					const int so = r * 128 + ((cch ^ (r & 7)) << 4);
					*reinterpret_cast<uint4*>(sm + o_K + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + o_KN + (pos - seq) * 128 + cch * 16);
					*reinterpret_cast<uint4*>(sm + o_V + st * 8192 + so) = *reinterpret_cast<const uint4*>(sm + o_VN + (pos - seq) * 128 + cch * 16);
				}
			}
		}
		vr_pfence();
	}
	const int hk = __shfl_sync(0xffffffffu, (warp & 7) >> 2, 0), wsub = __shfl_sync(0xffffffffu, warp & 3, 0);
	float o[32], lacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int e = 0; e < 32; ++e) o[e] = 0.f;
	float cr0 = 0.f, cr1 = 0.f, th0 = 0.f, th1 = 0.f; const float tA_is = __fdividef(1.f, ssc);
	bool first = true;
#pragma unroll
	for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
	for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
	const int lo_all = p.window ? max(start, seq + (L - 1) - p.window + 1) : start;
	const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
	const int vwq = warp & 3, vw = lane >> 2;
	const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
	const int vkey = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
	const uint32_t vld0 = vkey * 128 + (((4 * hk + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
	const int stj = lane & 7, stm = lane >> 3;
	const uint32_t vsto = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	int st_c = 0;
	int rg_s2 = (VR_ST - 1) % VR_ST, rg_i2 = (VR_ST - 1) % VR_IS, rg_i4 = (2 * VR_ST - 2) % VR_IS;
	const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((sb + o_Q8 + hk * 4096) >> 4) | 0x10000u, 0);
	const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((V2 ? sb + V2_OK + chain * VR_ST * 8192 + hk * 64 : sb + VR_OK + hk * 64) >> 4) | 0x10000u, 0);
	const uint64_t QHI = (uint64_t)((512 >> 4) | (2u << 30)) << 32, KHI = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
	const uint64_t qd0 = QHI | qlo0, qd1 = QHI | (qlo0 + 2u);
	const uint32_t vsrc0 = V2 ? sb + V2_OV + chain * VR_ST * 8192 : sb + VR_OV;
	const int vtq = V2 ? chain * 4 : 0;
	uint32_t vtb_c = sb + o_KVQ + (vtq + hk) * 4608;
	const uint32_t vtb_x = (sb + o_KVQ + (vtq + hk) * 4608) ^ (sb + o_KVQ + (vtq + 2 + hk) * 4608);
	uint64_t vd_c = vr_d64(sb + o_KVQ + (vtq + hk) * 4608);
	const uint64_t vd_x = vd_c ^ vr_d64(sb + o_KVQ + (vtq + 2 + hk) * 4608);
	uint32_t hv_s0 = vsel0, hv_s1 = vsel1, hv_l0 = vsrc0 + vld0, hv_l1 = vsrc0 + (vld0 ^ 32u), hv_st = vsto;
	int hv_lo = lo_all, hv_hi = hi_all;
#pragma unroll 1
	for (int i = 0; i < ntc; ++i) {
		if constexpr (!V2) asm volatile("" : "+r"(hv_s0), "+r"(hv_s1), "+r"(hv_l0), "+r"(hv_l1), "+r"(hv_st), "+r"(hv_lo), "+r"(hv_hi));
		vr_wait<VR_ST - 2>();
		if constexpr (V2) asm volatile("bar.sync %0, 256;" :: "r"(1 + chain) : "memory");
		else __syncthreads();
		const int st = st_c;
		uint32_t s[16];
		vr_wgf();
		{
			const uint32_t kl = klo0 + (uint32_t)(st * (8192 >> 4));
			xfa_qks16(s, qd0, KHI | kl, 0);
			xfa_qks16(s, qd1, KHI | (kl + 2u), 1);
		}
		vr_wgc();
		if (i + VR_ST - 1 < ntc) issue_kv(i + VR_ST - 1, true, rg_s2, rg_i2);
		issue_idx(i + 2 * VR_ST - 2, rg_i4);
		vr_commit();
		if (i == 0) {
			const int wt = tid & 127;
			*reinterpret_cast<uint2*>(sm + o_KVQ + (vtq + (wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
		}
		{
			const uint32_t so = (uint32_t)st * 8192u, vsrc = vsrc0 + st * 8192;
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				uint32_t r0, r1, r2, r3;
				if constexpr (V2) {
					asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vsrc + (u ? (vld0 ^ 32u) : vld0)));
					asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + vsto + 2048 * u),
											 "r"(vr_prmt(r0, r1, vsel0)), "r"(vr_prmt(r0, r1, vsel1)), "r"(vr_prmt(r2, r3, vsel0)), "r"(vr_prmt(r2, r3, vsel1)) : "memory");
				} else {
					asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((u ? hv_l1 : hv_l0) + so));
					asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vtb_c + hv_st + 2048u * u),
											 "r"(vr_prmt(r0, r1, hv_s0)), "r"(vr_prmt(r0, r1, hv_s1)), "r"(vr_prmt(r2, r3, hv_s0)), "r"(vr_prmt(r2, r3, hv_s1)) : "memory");
				}
			}
		}
		vr_wgw();
#pragma unroll
		for (int e = 0; e < 16; ++e) vr_ru(s[e]);
#pragma unroll
		for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
		const int t0 = start + (V2 ? 2 * i + chain : i) * 64;
		if (!(V2 ? ((t0 >= lo_all) && (t0 + 63 <= hi_all)) : ((t0 >= hv_lo) && (t0 + 63 <= hv_hi)))) {
#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				const int pj = seq + 2 * wsub + hf;
				const int vlo = p.window ? max(start, pj - p.window + 1) : start, vhi = min(end - 1, pj);
#pragma unroll
				for (int nt = 0; nt < 8; ++nt) {
					const int pos = t0 + 8 * nt + 2 * tig;
					const bool k0 = !(pos < vlo || pos > vhi), k1 = !(pos + 1 < vlo || pos + 1 > vhi);
					s[2 * nt + hf] = (s[2 * nt + hf] & ((k0 ? 0xFFFFu : 0u) | (k1 ? 0xFFFF0000u : 0u))) | ((k0 ? 0u : 0xFC00u) | (k1 ? 0u : 0xFC000000u));
				}
			}
		}
		float rlo, rhi;
		{
			const uint32_t a01 = xfa_hmax2(s[0], s[2]), a23 = xfa_hmax2(s[4], s[6]), a45 = xfa_hmax2(s[8], s[10]), a67 = xfa_hmax2(s[12], s[14]);
			const uint32_t b01 = xfa_hmax2(s[1], s[3]), b23 = xfa_hmax2(s[5], s[7]), b45 = xfa_hmax2(s[9], s[11]), b67 = xfa_hmax2(s[13], s[15]);
			rlo = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(a01, a23), xfa_hmax2(a45, a67)));
			rhi = xfa_hmaxlh(xfa_hmax2(xfa_hmax2(b01, b23), xfa_hmax2(b45, b67)));
		}
		float mlo, mhi;
		float dlo, dhi;
		if (first) {
			mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
			dlo = (mlo == -INFINITY) ? 0.f : mlo; dhi = (mhi == -INFINITY) ? 0.f : mhi;
			cr0 = dlo; cr1 = dhi;
			th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
			first = false;
		} else {
			dlo = cr0; dhi = cr1;
			if (__any_sync(0xffffffffu, rlo > th0 || rhi > th1)) {
				mlo = vr_qmax(rlo * ssc); mhi = vr_qmax(rhi * ssc);
				const float nlo = fmaxf(mlo, cr0), nhi = fmaxf(mhi, cr1);
				const float alo = vr_ex2(cr0 - nlo), ahi = vr_ex2(cr1 - nhi);
#pragma unroll
				for (int t = 0; t < 8; ++t) { o[4 * t] *= alo; o[4 * t + 1] *= alo; o[4 * t + 2] *= ahi; o[4 * t + 3] *= ahi; }
				lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
				cr0 = nlo; cr1 = nhi; dlo = nlo; dhi = nhi;
				th0 = (cr0 + 7.99f) * tA_is; th1 = (cr1 + 7.99f) * tA_is;
			}
		}
		const float mdlo = 196608.f - dlo, mdhi = 196608.f - dhi;
		const float vs8 = 8.f * ssc, vc8lo = 55.625f - 8.f * dlo, vc8hi = 55.625f - 8.f * dhi; (void)vs8; (void)vc8lo; (void)vc8hi;
		const uint32_t vs8h = xfa_h2(vs8), vc8loh = xfa_h2(vc8lo), vc8hih = xfa_h2(vc8hi);
#pragma unroll
		for (int kk = 0; kk < 2; ++kk) {
			const uint32_t* sv = s + 8 * kk;
			pa[kk][0] = prmt(xfa_sx16nc(sv[0], vs8h, vc8loh), xfa_sx16nc(sv[2], vs8h, vc8loh), 0x6420u);
			pa[kk][1] = prmt(xfa_sx16nc(sv[1], vs8h, vc8hih), xfa_sx16nc(sv[3], vs8h, vc8hih), 0x6420u);
			pa[kk][2] = prmt(xfa_sx16nc(sv[4], vs8h, vc8loh), xfa_sx16nc(sv[6], vs8h, vc8loh), 0x6420u);
			pa[kk][3] = prmt(xfa_sx16nc(sv[5], vs8h, vc8hih), xfa_sx16nc(sv[7], vs8h, vc8hih), 0x6420u);
			if (kk == 0) {
				vr_pfence();
				if constexpr (V2) asm volatile("bar.sync %0, 128;" :: "r"(3 + hk + 2 * chain) : "memory");
				else vr_wgbar(hk);
#pragma unroll
				for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
				for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
			}
#pragma unroll
			for (int e = 0; e < 4; ++e) vr_ru(pa[kk][e]);
			vr_wgf();
			vr_pv(o, lacc, pa[kk], vd_c + 2 * kk);
			vr_wgc();
		}
		vr_wgw();
#pragma unroll
		for (int e = 0; e < 32; ++e) vr_rf(o[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) vr_rf(lacc[e]);
#pragma unroll
		for (int e = 0; e < 8; ++e) vr_ru(pa[e >> 2][e & 3]);
		if (++st_c == VR_ST) st_c = 0;
		rg_s2 = (rg_s2 == VR_ST - 1) ? 0 : rg_s2 + 1; rg_i2 = (rg_i2 == VR_IS - 1) ? 0 : rg_i2 + 1; rg_i4 = (rg_i4 == VR_IS - 1) ? 0 : rg_i4 + 1;
		vtb_c ^= vtb_x;
		vd_c ^= vd_x;
	}
	{
		const float mr0 = first ? -INFINITY : cr0, mr1 = first ? -INFINITY : cr1;
#pragma unroll
		for (int hf = 0; hf < 2; ++hf) {
			const int j = 2 * wsub + hf, hh = hk * 8 + g;
			const float lsum = vr_qsum(0.25f * lacc[2 * hf]);
			const float m = hf ? mr1 : mr0;
			const float f = (m == -INFINITY) ? 0.f : vr_ex2(m - p.mref);
			__nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
			{
				uint32_t Wd[8];
#pragma unroll
				for (int t = 0; t < 8; ++t) Wd[t] = vr_bf2(o[4 * t + 2 * hf] * f, o[4 * t + 2 * hf + 1] * f);
				const bool hi2 = (tig & 2) != 0, hi1 = (tig & 1) != 0;
#pragma unroll
				for (int blk = 0; blk < 2; ++blk) {
					const uint32_t m0 = Wd[4 * blk], m1 = Wd[4 * blk + 1], m2 = Wd[4 * blk + 2], m3 = Wd[4 * blk + 3];
					const uint32_t k0 = hi2 ? m2 : m0, k1 = hi2 ? m3 : m1, x0 = hi2 ? m0 : m2, x1 = hi2 ? m1 : m3;
					const uint32_t b0 = __shfl_xor_sync(0xffffffffu, x0, 2), b1 = __shfl_xor_sync(0xffffffffu, x1, 2);
					const uint32_t own = hi1 ? k1 : k0, oth = hi1 ? b1 : b0, s0 = hi1 ? k0 : k1, s1 = hi1 ? b0 : b1;
					const uint32_t q0 = __shfl_xor_sync(0xffffffffu, s0, 1), q1 = __shfl_xor_sync(0xffffffffu, s1, 1);
					const uint32_t P0 = hi1 ? q0 : own, P1 = hi1 ? own : q0, Q0 = hi1 ? q1 : oth, Q1 = hi1 ? oth : q1;
					const uint32_t w0 = hi2 ? Q0 : P0, w1 = hi2 ? Q1 : P1, w2 = hi2 ? P0 : Q0, w3 = hi2 ? P1 : Q1;
					__nv_bfloat16* ad = acc + 8 * (4 * blk + tig);
					asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(ad), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
				}
			}
			if (tig == 0) {
				vr_red1(p.wl + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
			}
		}
	}
	int nact = nact0;
	int R = (L * 16 + nact - 1) / nact;
	asm volatile("" : "+r"(nact), "+r"(R));
	uint4 g0 = make_uint4(0, 0, 0, 0);
	if (COOP) {
		const int rr0 = split * R + (tid >> 3);
		if (rr0 < min(L * 16, split * R + R) && (tid >> 3) < NT / 8)
			g0 = *reinterpret_cast<const uint4*>(p.qkv + (b * L + (rr0 >> 4)) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr0 & 15)) * 64 + (tid & 7) * 8);
	}
	__syncthreads();
	int* flag = reinterpret_cast<int*>(sm + o_SENSE + 4);
	if (COOP) {
		if (tid == 0) {
			const int ep = *reinterpret_cast<const int*>(sm + o_SENSE);
			int* c = p.cnt + ((ep & 1) ? VR_CB : 0) + bp;
			const int mine = end - start;
			int old;
			asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(mine) : "memory");
			if (old + mine == nkeys) {
				p.cnt[((ep & 1) ? 0 : VR_CB) + bp] = 0;
				p.cnt[VR_EP + bp] = ep + 1;
			} else {
				int v;
				unsigned n = 0;
				for (;;) {
					asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
					if (v >= nkeys) break;
					if (++n > (1u << 24)) vr_trap();
					__nanosleep(64);
				}
			}
		}
		__syncthreads();
	} else {
		if (tid == 0) {
			const int mine = end - start;
			int old;
			asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p.cnt + VR_TK + bp), "r"(mine) : "memory");
			*flag = old + mine == nkeys;
			if (old + mine == nkeys) p.cnt[VR_TK + bp] = 0;
		}
		__syncthreads();
		if (!*flag) return true;
		nact = 1; R = L * 16;
	}
	const int r_lo = (COOP ? split : 0) * R, r_hi = min(L * 16, r_lo + R);
	const int part = tid & 7;
	{
	for (int rb = r_lo; rb < r_hi; rb += NT / 8) {
		const int rr = rb + (tid >> 3);
		const bool act = rr < r_hi;
		const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
		const uint4 graw = (COOP && rb == r_lo) ? g0 : act ? *reinterpret_cast<const uint4*>(p.qkv + (b * L + j) * p.ldq + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
													 : make_uint4(0, 0, 0, 0);
		float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		float lsum = 0.f;
		if (act) {
			if (p.nc == 8) {
				uint4 xa[8]; float lc[8];
#pragma unroll
				for (int c = 0; c < 8; ++c) {
					const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
					xa[c] = __ldcg(reinterpret_cast<const uint4*>(a));
					lc[c] = __ldcg(p.wl + ((bp * 8 + c) * L + j) * 16 + hh);
				}
#pragma unroll
				for (int c = 0; c < 8; ++c) {
					vr_unbf8(xa[c], y);
					lsum += lc[c];
					__nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
					*reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
					if (part == 0) p.wl[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
				}
			} else if (p.nc <= 4) {
				uint4 xa[4]; float lc4[4];
#pragma unroll
				for (int c = 0; c < 4; ++c) {
					xa[c] = make_uint4(0u, 0u, 0u, 0u); lc4[c] = 0.f;
					if (c < p.nc) {
						xa[c] = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8));
						lc4[c] = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
					}
				}
#pragma unroll
				for (int c = 0; c < 4; ++c) {
					if (c < p.nc) {
						vr_unbf8(xa[c], y); lsum += lc4[c];
						*reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0u, 0u, 0u, 0u);
						if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
					}
				}
			} else {
#pragma unroll 1
				for (int c = 0; c < p.nc; ++c) {
					__nv_bfloat16* a = reinterpret_cast<__nv_bfloat16*>(p.wacc) + (((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
					vr_unbf8(__ldcg(reinterpret_cast<const uint4*>(a)), y);
					const float lc = __ldcg(p.wl + ((bp * p.nc + c) * L + j) * 16 + hh);
					lsum += lc;
					*reinterpret_cast<uint4*>(a) = make_uint4(0u, 0u, 0u, 0u);
					if (part == 0) p.wl[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
				}
			}
		}
		const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 8; ++e) { y[e] *= inv; ss += y[e] * y[e]; }
		ss = vr_osum(ss);
		const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
		uint4 ov;
		uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			const float2 gt = __bfloat1622float2(g2[e]);
			__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * vr_sig(gt.x), y[2 * e + 1] * rn * vr_sig(gt.y));
			ow[e] = *reinterpret_cast<uint32_t*>(&r2);
		}
		if (act) *reinterpret_cast<uint4*>(p.out + (b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
	}
	}
	__syncthreads();
	return true;
}
'''
 + _K_vr_kernel
 + r'''
'''
 + _K_vr2_kernel
 + r'''
template <bool SPEC, bool COOP, bool STM> static void vr2_setup() {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(vr2_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, V2_SMEM + 1024); set = true; }
}
template <bool SPEC, bool COOP, bool STM> static void vr_setup() {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(vr_kernel<SPEC, COOP, STM>, cudaFuncAttributeMaxDynamicSharedMemorySize, VR_SMEM + 1024); set = true; }
}
int vr_occupancy() {
	int n = 0; vr_setup<false, true, false>();
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, vr_kernel<false, true, false>, VR_NT, VR_SMEM + 1024);
	return n;
}
void vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl,
							 long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc,
							 double ssc, double mref, int spec, int coop, long stream, int unev, int w0, int stm) {
	VRP p;
	p.qkv = (const __nv_bfloat16*)qkv; p.seq = (const int*)seq; p.cloc = (const long long*)cloc;
	p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt; p.ks = (const float*)ks; p.vs = (const float*)vs;
	p.invf = (const float*)invf; p.out = (__nv_bfloat16*)out; p.wacc = (float*)wacc; p.wl = (float*)wl; p.cnt = (int*)cnt;
	p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.P = P; p.lp = 0; while ((1 << p.lp) < P) ++p.lp;
	p.lrb = 0; while ((1 << p.lrb) < Hkv * 64) ++p.lrb;
	p.max_pages = max_pages; p.ldq = ldq; p.window = window; p.rope = rope; p.ns = ns; p.nc = nc;
	p.magic = (ns >= 2 && ns <= 1024) ? (unsigned)(((1ull << 32) + (unsigned long long)ns - 1) / (unsigned long long)ns) : 0u;
	p.ssc = (float)ssc; p.mref = (float)mref; p.unev = unev; p.w0 = w0; p.trig = (g_apdl >> 2) & 1;
	cudaLaunchConfig_t lc = {};
	lc.gridDim = dim3(ns, B, Hkv / 2); lc.blockDim = dim3(VR_NT); lc.dynamicSmemBytes = VR_SMEM + 1024;
	lc.stream = (cudaStream_t)stream;
#define VR_L(S, C, M) do { vr_setup<S, C, M>(); apdl_launch(&lc, vr_kernel<S, C, M>, p); } while (0)
	if (stm == 2 && coop) { lc.blockDim = dim3(512); lc.dynamicSmemBytes = V2_SMEM + 1024; vr2_setup<false, true, false>(); apdl_launch(&lc, vr2_kernel<false, true, false>, p); }
	else if (stm == 0 && coop) { if (spec) VR_L(true, true, false); else VR_L(false, true, false); }
	else if (stm == 0) { if (spec) VR_L(true, false, false); else VR_L(false, false, false); }
	else throw std::runtime_error("_A vr: variant not built");
#undef VR_L
}

__device__ __forceinline__ int ldv32(const int* p) { int v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void cpa4(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src)); }
__device__ __forceinline__ void cpa8(uint32_t dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst), "l"(src)); }
__device__ __forceinline__ void mbar_wait0h(uint32_t a) {
	asm volatile("{\n .reg .pred p;\n LAB_WAITH:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra LAB_WAITH;\n}" :: "r"(a) : "memory");
}
#define K6_K8 0
#define K6_V8 9216
#define K6_V16 18432
#define K6_ONE 36864
#define K6_Q8 55296
#define K6_TAB 59392
#define K6_SQ 61440
#define K6_SNK 69632
#define K6_SNV 70656
#define K6_SG 71680
#define K6_SF 72192
#define K6_SS 72320
#define K6_SL 72336
#define K6_RECV 72448
#define K6_RL 80640
#define K6_MB 80896
#define K6_SMEM 80960
__device__ __forceinline__ void k6_qk128(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void k6_qk16(float* d, uint64_t da, uint64_t db, int acc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void k6_sta4u(uint32_t ra, uint4 v, uint32_t rmb) {
	asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(ra), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rmb) : "memory");
}
__device__ __forceinline__ uint32_t k6_sx2(float a, float b, float s1k, float cc) {
	const float va = fmaxf(fmaf(a, s1k, cc), 12582912.f), vb = fmaxf(fmaf(b, s1k, cc), 12582912.f);
	return prmt(__float_as_uint(va), __float_as_uint(vb), 0x5410);
}
template <int N> __device__ __forceinline__ void k6_fence(float* d) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
template <bool DBG, int VAR>
__global__ void __launch_bounds__(256, 1) k6c6_kernel(P p, SP sp) {
	S3P_ENTRY(sp.trig);
	constexpr bool SX = (VAR & 1) != 0;
	extern __shared__ __align__(1024) uint8_t k6raw[];
	const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(k6raw);
	const uint32_t sb = (raw_s + 1023u) & ~1023u;
	uint8_t* const sm = k6raw + (sb - raw_s);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	const int sid = blockIdx.x, f = blockIdx.y, kvh = blockIdx.z;
	const bool last = sid == 15;
	if (tid == 0) mbar_init1(sb + K6_MB);
	int kvl = ldv32(p.kvlen);
	if (tid < 5) {
		const int pg = p.pt_stride - 8 - 2048 + 128 * sid + 32 * tid;
		if (pg >= 0 && pg < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + pg));
	}
	unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));
	const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
	{
		const int rr = tid >> 3, part = tid & 7;
		cp16f(sb + K6_SQ + rr * 128 + part * 16, p.qkv + (long)(4 * f + (rr >> 3)) * QS + (kvh * 8 + (rr & 7)) * 64 + part * 8);
	}
	if (tid >= 128 && tid < 144) {
		const int j = (tid - 128) >> 3, part = tid & 7, rr = sid + 16 * j;
		cp16f(sb + K6_SG + j * 128 + part * 16, p.qkv + (long)(4 * f + (rr >> 3)) * QS + (p.HQ + 2 * HKV) * 64 + (kvh * 8 + (rr & 7)) * 64 + part * 8);
	}
	if (tid >= 160 && tid < 168) cp16f(sb + K6_SF + (tid - 160) * 16, p.invf + (tid - 160) * 4);
	if (tid == 168) cpa4(sb + K6_SS, p.ks);
	if (tid == 169) cpa4(sb + K6_SS + 4, p.vs);
	if (last && tid >= 176 && tid < 240) {
		const int idx = tid - 176, tk = idx >> 3, part = idx & 7;
		const __nv_bfloat16* nb = p.qkv + (long)tk * QS;
		cp16f(sb + K6_SNK + tk * 128 + part * 16, nb + (p.HQ + kvh) * 64 + part * 8);
		cp16f(sb + K6_SNV + tk * 128 + part * 16, nb + (p.HQ + HKV + kvh) * 64 + part * 8);
	}
	if (last && f == 0 && tid >= 240 && tid < 248) cpa8(sb + K6_SL + (tid - 240) * 8, p.cloc + (tid - 240));
	asm volatile("cp.async.commit_group;" ::: "memory");
	cl_arrive_rel();
	{ unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
	const int Wn = p.window, P0 = kvl - 8;
	const int base = P0 - 2048 + 128 * sid;
	const int lo = max(0, P0 + 4 * f - Wn + 1);
	{
		const int q = tid & 3, n0 = tid >> 2, pos0 = base + n0, pos1 = pos0 + 64;
		const bool ok0 = pos0 >= lo, ok1 = pos1 >= lo;
		const int pid0 = ok0 ? __ldg(p.pt + pos0) : 0, pid1 = ok1 ? __ldg(p.pt + pos1) : 0;
		const uint8_t* kb = p.kc + kvh * 64 + q * 16;
		const uint8_t* vb = p.vc + kvh * 64 + q * 16;
		const uint32_t d0 = n0 * 64 + ((q ^ ((n0 >> 1) & 3)) << 4), d1 = d0 + 64 * 64;
		const size_t r0 = (size_t)(unsigned)pid0 * (unsigned)ROWB, r1 = (size_t)(unsigned)pid1 * (unsigned)ROWB;
		if (base >= lo) {
			cp16f(sb + K6_K8 + d0, kb + r0); cp16f(sb + K6_V8 + d0, vb + r0);
			cp16f(sb + K6_K8 + d1, kb + r1); cp16f(sb + K6_V8 + d1, vb + r1);
		} else {
			cp16(sb + K6_K8 + d0, kb + r0, ok0 ? 16 : 0); cp16(sb + K6_V8 + d0, vb + r0, ok0 ? 16 : 0);
			cp16(sb + K6_K8 + d1, kb + r1, ok1 ? 16 : 0); cp16(sb + K6_V8 + d1, vb + r1, ok1 ? 16 : 0);
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	for (int i = tid; i < 144 * 8; i += 256) *reinterpret_cast<uint4*>(sm + K6_ONE + i * 16) = make_uint4(0x3C003C00u, 0x3C003C00u, 0x3C003C00u, 0x3C003C00u);
	if (tid < 128) *reinterpret_cast<uint4*>(sm + K6_Q8 + (16 * (tid >> 5) + 8 + ((tid >> 2) & 7)) * 64 + (tid & 3) * 16) = make_uint4(0, 0, 0, 0);
	else if (last && tid < 224) {
		const int t = tid - 128;
		if (t < 32) *reinterpret_cast<uint4*>(sm + K6_K8 + 136 * 64 + t * 16) = make_uint4(0, 0, 0, 0);
		else *reinterpret_cast<uint4*>(sm + K6_V16 + 136 * 128 + (t - 32) * 16) = make_uint4(0, 0, 0, 0);
	}
	asm volatile("cp.async.wait_group 1;" ::: "memory");
	__syncthreads();
	{
		const float fr = reinterpret_cast<const float*>(sm + K6_SF)[lane];
		float sn, cs; sincosf((float)(P0 + warp) * fr, &sn, &cs);
		reinterpret_cast<float2*>(sm + K6_TAB)[tid] = make_float2(cs, sn);
	}
	__syncthreads();
	const float ksc = reinterpret_cast<const float*>(sm + K6_SS)[0], vsc = reinterpret_cast<const float*>(sm + K6_SS)[1];
	{
		const int rr = tid >> 3, part = tid & 7, tk = 4 * f + (rr >> 3), M = 16 * (rr >> 3) + (rr & 7);
		float x[8];
		bf8(*reinterpret_cast<const uint4*>(sm + K6_SQ + rr * 128 + part * 16), x);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		ss += __shfl_xor_sync(0xffffffff, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float2* tb2 = reinterpret_cast<const float2*>(sm + K6_TAB) + tk * 32 + part * 4;
#pragma unroll
		for (int u = 0; u < 4; u++) {
			const float2 t = tb2[u];
			const float a = x[2 * u] * rinv, bb = x[2 * u + 1] * rinv;
			x[2 * u] = a * t.x - bb * t.y; x[2 * u + 1] = a * t.y + bb * t.x;
		}
		*reinterpret_cast<uint2*>(sm + K6_Q8 + M * 64 + (((part >> 1) ^ ((M >> 1) & 3)) << 4) + (part & 1) * 8) =
				make_uint2(fp8x4(x[0], x[1], x[2], x[3]), fp8x4(x[4], x[5], x[6], x[7]));
	}
	if (last && tid >= 128) {
		const int t2 = tid & 63, tk = t2 >> 3, part = t2 & 7, row = 128 + tk;
		const bool isv = tid >= 192;
		float x[8];
		bf8(*reinterpret_cast<const uint4*>(sm + (isv ? K6_SNV : K6_SNK) + tk * 128 + part * 16), x);
		if (!isv) {
			float ss = 0.f;
#pragma unroll
			for (int i = 0; i < 8; i++) ss += x[i] * x[i];
			ss += __shfl_xor_sync(0xffffffff, ss, 1);
			ss += __shfl_xor_sync(0xffffffff, ss, 2);
			ss += __shfl_xor_sync(0xffffffff, ss, 4);
			const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const float2* tb2 = reinterpret_cast<const float2*>(sm + K6_TAB) + tk * 32 + part * 4;
#pragma unroll
			for (int u = 0; u < 4; u++) {
				const float2 t = tb2[u];
				const float a = x[2 * u] * rinv, bb = x[2 * u + 1] * rinv;
				x[2 * u] = a * t.x - bb * t.y; x[2 * u + 1] = a * t.y + bb * t.x;
			}
			const float ik = 1.f / ksc;
			uint2 nk;
			nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
			if (f == 0) {
				const long long loc = reinterpret_cast<const long long*>(sm + K6_SL)[tk];
				*reinterpret_cast<uint2*>(p.kc + (long)loc * ROWB + kvh * 64 + 8 * part) = nk;
			}
			*reinterpret_cast<uint2*>(sm + K6_K8 + row * 64 + (((part >> 1) ^ ((row >> 1) & 3)) << 4) + (part & 1) * 8) = nk;
		} else {
			const float iv = 1.f / vsc;
			uint2 nv;
			nv.x = fp8x4(x[0] * iv, x[1] * iv, x[2] * iv, x[3] * iv); nv.y = fp8x4(x[4] * iv, x[5] * iv, x[6] * iv, x[7] * iv);
			if (f == 0) {
				const long long loc = reinterpret_cast<const long long*>(sm + K6_SL)[tk];
				*reinterpret_cast<uint2*>(p.vc + (long)loc * ROWB + kvh * 64 + 8 * part) = nv;
			}
			uint32_t h[4];
			cvt4(nv.x, h[0], h[1]); cvt4(nv.y, h[2], h[3]);
#pragma unroll
			for (int u = 0; u < 4; u++)
				*reinterpret_cast<uint32_t*>(sm + K6_V16 + row * 128 + (((4 * (part & 1) + u) ^ (row & 7)) << 4) + 4 * (part >> 1)) = h[u];
		}
	}
	fence_async();
	__syncthreads();
	const uint32_t q8s = sb + K6_Q8;
	const uint64_t dq0 = mkdesc64(q8s), dq1 = mkdesc64(q8s + 32);
	const float scale = p.sl2 * p.qsf * ksc;
	float o[36];
#pragma unroll
	for (int i = 0; i < 36; i++) asm volatile("mov.b32 %0, 0;" : "=f"(o[i]));
	float m0 = -1e30f;
	const int tkr = 4 * f + warp;
	if (warp < 4 && last) {
		float s8[8];
#pragma unroll
		for (int i = 0; i < 8; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s8[i]));
		wg_fence();
		k6_qk16(s8, dq0, mkdesc64(sb + K6_K8 + 128 * 64), 0);
		k6_qk16(s8, dq1, mkdesc64(sb + K6_K8 + 128 * 64 + 32), 1);
		wg_commit();
		wg_wait0();
		k6_fence<8>(s8);
#pragma unroll
		for (int nb = 0; nb < 2; nb++)
#pragma unroll
			for (int e = 0; e < 2; e++) {
				const int j = 8 * nb + 2 * c + e;
				s8[4 * nb + e] = j <= tkr ? s8[4 * nb + e] : -INFINITY;
			}
		float x0 = fmaxf(fmaxf(s8[0], s8[1]), fmaxf(s8[4], s8[5]));
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
		m0 = x0 * scale;
		uint32_t pa[4];
		pa[0] = ex2h2(fmaf(s8[0], scale, -m0), fmaf(s8[1], scale, -m0));
		asm volatile("mov.b32 %0, 0;" : "=r"(pa[1]));
		pa[2] = ex2h2(fmaf(s8[4], scale, -m0), fmaf(s8[5], scale, -m0));
		asm volatile("mov.b32 %0, 0;" : "=r"(pa[3]));
		wg_fence();
		wg_pv72(o, pa, mkdesc_mn2(sb + K6_V16 + 128 * 128, K6_ONE - K6_V16), 1);
		wg_commit();
	}
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	fence_async();
	__syncthreads();
	if (warp < 4) {
		float s[64];
#pragma unroll
		for (int i = 0; i < 64; i++) asm volatile("mov.b32 %0, 0;" : "=f"(s[i]));
		wg_fence();
		k6_qk128(s, dq0, mkdesc64(sb + K6_K8), 0);
		k6_qk128(s, dq1, mkdesc64(sb + K6_K8 + 32), 1);
		wg_commit();
		wg_wait0();
		k6_fence<64>(s);
		k6_fence<36>(o);
		if (!(base >= max(0, P0 + 4 * f + 4 - Wn))) {
			const int lo0 = max(0, P0 + tkr - Wn + 1);
#pragma unroll
			for (int nb = 0; nb < 16; nb++)
#pragma unroll
				for (int e = 0; e < 2; e++) {
					const int pos = base + 8 * nb + 2 * c + e;
					s[4 * nb + e] = pos >= lo0 ? s[4 * nb + e] : -INFINITY;
				}
		}
		float x0;
		{
			float a0[8];
#pragma unroll
			for (int i = 0; i < 8; i++) a0[i] = fmaxf(fmaxf(s[8 * i], s[8 * i + 1]), fmaxf(s[8 * i + 4], s[8 * i + 5]));
#pragma unroll
			for (int k = 4; k > 0; k >>= 1)
#pragma unroll
				for (int i = 0; i < k; i++) a0[i] = fmaxf(a0[i], a0[i + k]);
			x0 = a0[0];
		}
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
		x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
		const float n0 = fmaxf(m0, x0 * scale);
		const float al0 = ex2(m0 - n0);
		m0 = n0;
#pragma unroll
		for (int i = 0; i < 36; i++) o[i] *= al0;
		uint32_t pa[8][4];
		const float s1k = scale * 1024.f, cc = fmaf(-n0, 1024.f, 12598228.f);
#pragma unroll
		for (int kst = 0; kst < 8; kst++) {
			if (SX && (kst & 1)) {
				pa[kst][0] = k6_sx2(s[8 * kst], s[8 * kst + 1], s1k, cc);
				pa[kst][2] = k6_sx2(s[8 * kst + 4], s[8 * kst + 5], s1k, cc);
			} else {
				pa[kst][0] = ex2h2(fmaf(s[8 * kst], scale, -n0), fmaf(s[8 * kst + 1], scale, -n0));
				pa[kst][2] = ex2h2(fmaf(s[8 * kst + 4], scale, -n0), fmaf(s[8 * kst + 5], scale, -n0));
			}
			asm volatile("mov.b32 %0, 0;" : "=r"(pa[kst][1]));
			asm volatile("mov.b32 %0, 0;" : "=r"(pa[kst][3]));
		}
		asm volatile("bar.sync 1, 256;" ::: "memory");
		wg_fence();
		const uint64_t dv = mkdesc_mn2(sb + K6_V16, K6_ONE - K6_V16);
#pragma unroll
		for (int kst = 0; kst < 8; kst++) wg_pv72(o, pa[kst], dv + (uint64_t)(kst * 128), 1);
		wg_commit();
		wg_wait0();
		k6_fence<36>(o);
		const float l0 = o[32];
		const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f;
		const float W0 = l0 * ex2(m0);
		const uint4 a0 = make_uint4(pack2(o[0] * i0, o[1] * i0), pack2(o[4] * i0, o[5] * i0), pack2(o[8] * i0, o[9] * i0), pack2(o[12] * i0, o[13] * i0));
		const uint4 a1 = make_uint4(pack2(o[16] * i0, o[17] * i0), pack2(o[20] * i0, o[21] * i0), pack2(o[24] * i0, o[25] * i0), pack2(o[28] * i0, o[29] * i0));
		cl_wait_acq();
		const int rr = 8 * warp + r, own = rr & 15, slot = rr >> 4;
		const uint32_t mb = cl_map(sb + K6_MB, own);
			const uint32_t off = sb + K6_RECV + ((sid * 2 + slot) * 64 + 16 * c) * 2;
			k6_sta4u(cl_map(off, own), a0, mb); k6_sta4u(cl_map(off + 16, own), a1, mb);
		if (c == 0) st_async1(cl_map(sb + K6_RL + (sid * 2 + slot) * 4, own), W0, mb);
		return;
	}
	{
		const int n = tid - 128;
		const uint8_t* vr = sm + K6_V8 + n * 64;
		uint32_t H[4][8];
#pragma unroll
		for (int qq = 0; qq < 4; qq++) {
			const uint4 w = *reinterpret_cast<const uint4*>(vr + ((qq ^ ((n >> 1) & 3)) << 4));
			cvt4(w.x, H[qq][0], H[qq][1]); cvt4(w.y, H[qq][2], H[qq][3]); cvt4(w.z, H[qq][4], H[qq][5]); cvt4(w.w, H[qq][6], H[qq][7]);
		}
#pragma unroll
		for (int jj = 0; jj < 8; jj++)
			*reinterpret_cast<uint4*>(sm + K6_V16 + n * 128 + ((jj ^ (n & 7)) << 4)) = make_uint4(H[0][jj], H[1][jj], H[2][jj], H[3][jj]);
		fence_async();
		asm volatile("bar.arrive 1, 256;" ::: "memory");
	}
	const int j = warp - 4, rr = sid + 16 * (j & 1);
	const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm + K6_SG + (j & 1) * 128 + lane * 4));
	const float sgx = __fdividef(1.f, 1.f + __expf(-gf.x)), sgy = __fdividef(1.f, 1.f + __expf(-gf.y));
	cl_wait_acq();
	if (j >= 2) return;
	if (tid == 128) mbar_expect(sb + K6_MB, 16 * 2 * (128 + 4));
	mbar_wait0h(sb + K6_MB);
	{
		const __half* recv = reinterpret_cast<const __half*>(sm + K6_RECV);
		const float* rl = reinterpret_cast<const float*>(sm + K6_RL);
		float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int s2 = 0; s2 < 16; s2++) {
			const float l = rl[s2 * 2 + j];
			const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * 2 + j) * 64 + 2 * lane));
			wq[s2 & 3] += l; xq[s2 & 3] = fmaf(l, ov.x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l, ov.y, yq[s2 & 3]);
		}
		const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
		const float iw = __fdividef(vsc, ws);
		const float ax = ((xq[0] + xq[1]) + (xq[2] + xq[3])) * iw, ay = ((yq[0] + yq[1]) + (yq[2] + yq[3])) * iw;
		float ss = ax * ax + ay * ay;
#pragma unroll
		for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
		const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		*reinterpret_cast<uint32_t*>(sp.out + ((long)(4 * f + (rr >> 3)) * p.HQ + kvh * 8 + (rr & 7)) * 64 + 2 * lane) = bf16x2(ax * rq * sgx, ay * rq * sgy);
	}
}
template <bool DBG, int VAR> static void k6c6_launch_t(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	static bool set = false;
	if (!set) {
		cudaFuncSetAttribute(k6c6_kernel<DBG, VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, K6_SMEM + 1024);
		cudaFuncSetAttribute(k6c6_kernel<DBG, VAR>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		set = true;
	}
	cudaLaunchConfig_t lc = lc0;
	lc.gridDim = dim3(16, 2, p.HKV);
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = K6_SMEM + 1024;
	cudaLaunchAttribute la[1];
	la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
	lc.attrs = la; lc.numAttrs = 1;
	apdl_launch(&lc, k6c6_kernel<DBG, VAR>, p, sp);
}
static void k6c6_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) { k6c6_launch_t<false, 1>(lc0, p, sp); }

__device__ __forceinline__ void mma16816h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
		: "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t swh_fma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t v; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c)); return v; }
__device__ __forceinline__ uint32_t swh_mul2(uint32_t a, uint32_t b) { uint32_t v; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_add2(uint32_t a, uint32_t b) { uint32_t v; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_max2(uint32_t a, uint32_t b) { uint32_t v; asm("max.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b)); return v; }
__device__ __forceinline__ uint32_t swh_ex2(uint32_t x) { uint32_t v; asm("ex2.approx.f16x2 %0, %1;" : "=r"(v) : "r"(x)); return v; }
__device__ __forceinline__ uint32_t swh_pk(float lo, float hi) { uint32_t v; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(hi), "f"(lo)); return v; }
__device__ __forceinline__ float swh_lo(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v & 0xFFFFu))); }
__device__ __forceinline__ float swh_hi(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)(v >> 16))); }
__device__ __forceinline__ void st_async2u(uint32_t ra, uint32_t x, uint32_t y, uint32_t rmb) {
	asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(ra), "r"(x), "r"(y), "r"(rmb) : "memory");
}
#define SWH_S_V 8192
#define SWH_S_TAB 16384
#define SWH_S_RECV (SWH_S_TAB + 256)
#define SWH_S_RLSE (SWH_S_RECV + 16 * 256)
#define SWH_S_MRG (SWH_S_RLSE + 16 * 4)
#define SWH_SMEM (SWH_S_MRG + 8 * 8 * 72 * 4 + 2 * 8 * 8 * 4)
#define SWHH_S_MB (SWH_S_MRG + 8 * 8 * 36 * 4 + 2 * 8 * 8 * 4)
__device__ __forceinline__ int hvoff(int key, int ch) { return key * 64 + ((ch ^ ((key >> 1) & 3)) << 4); }
__device__ __forceinline__ void cl_st2(uint32_t a, float2 v) { asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(v.x), "f"(v.y) : "memory"); }
template <bool PG1>
__global__ void __launch_bounds__(256, 2) swh_kernel(P p, SP sp) {
	constexpr int NS = 16, LNS = 4, TPC = 2;
	extern __shared__ __align__(128) uint8_t smem[];
	const int sid = blockIdx.x, b = blockIdx.y, kvh = blockIdx.z;
	const int kvl = p.kvlen[b];
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	if (tid == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWHH_S_MB);
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	const int wt = warp >> 2, kw = (warp & 3) * 16;
	const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
	const __nv_bfloat16* qb = p.qkv + (long)b * QS;
	const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
	const int seq = kvl - 1;
	const int lo = max(seq - p.window + 1, 0);
	const int n = kvl - lo;
	const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
	const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
	const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
	const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
	const int tile0 = end - ntiles * 64, ldend = min(end, seq);
	const int lkey = tid >> 2, lch = tid & 3;
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	int rows[TPC];
#pragma unroll
	for (int i = 0; i < TPC; i++) {
		const int pos = tile0 + i * 64 + lkey;
		const bool ok = i < ntiles && pos >= start && pos < ldend;
		rows[i] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
	}
	asm volatile("" ::: "memory");
	const bool last = sid == NS - 1;
	const uint8_t* kbase = p.kc + kvh * 64 + lch * 16;
	const uint8_t* vbase = p.vc + kvh * 64 + lch * 16;
#pragma unroll
	for (int i = 0; i < TPC; i++) {
		const int tp = tile0 + i * 64;
		const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
		const int pid = rows[i];
		const uint32_t dk = sb + i * 4096 + lkey * 64 + lch * 16, dv = sb + SWH_S_V + i * 4096 + hvoff(lkey, lch);
		const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + lkey) & pmask));
		if (whole) {
			const size_t ro = (size_t)rowi * (unsigned)ROWB;
			cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
		} else if (!(last && i == ntiles - 1 && tp + lkey >= seq)) {
			const bool ok = pid >= 0;
			const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
			cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
		}
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (sp.trig) asm volatile("griddepcontrol.launch_dependents;");
	uint4 qraw[2];
	{
		const uint4* src = reinterpret_cast<const uint4*>(qb + (kvh * 8 + r) * 64 + 16 * c);
		qraw[0] = src[0]; qraw[1] = src[1];
	}
	const float ksc = __ldg(p.ks), vsc = __ldg(p.vs);
	const float invf_t = __ldg(p.invf + lane);
	uint32_t graw2 = 0;
	if (warp == 0 && sid < 8) graw2 = *reinterpret_cast<const uint32_t*>(qb + (p.HQ + 2 * HKV) * 64 + (kvh * 8 + sid) * 64 + 2 * lane);
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (last && tid < 8) {
		kraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + kvh) * 64 + tid * 8);
		vraw = *reinterpret_cast<const uint4*>(qb + (p.HQ + HKV + kvh) * 64 + tid * 8);
		nloc = p.cloc[b];
	}
	float* tab = reinterpret_cast<float*>(smem + SWH_S_TAB);
	if (tid < 32) { float sn, cs; sincosf((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
	__syncthreads();
	uint32_t qa[4][4];
	{
		float x[16];
		bf8(qraw[0], x); bf8(qraw[1], x + 8);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
		for (int kq = 0; kq < 8; kq++) {
			const int e = 8 * c + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
			qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
			qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
			qa[ks][1] = 0u; qa[ks][3] = 0u;
		}
	}
	if (last && tid < 8) {
		float x[8], y[8];
		bf8(kraw, x); bf8(vraw, y);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0x000000ffu, ss, 1);
		ss += __shfl_xor_sync(0x000000ffu, ss, 2);
		ss += __shfl_xor_sync(0x000000ffu, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int kq = 0; kq < 4; kq++) {
			const int e = tid * 4 + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
		const float ik = 1.f / ksc, iv = 1.f / vsc;
		uint2 nk, nv;
		nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
		nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
		const long off = (long)nloc * ROWB + kvh * 64 + 8 * tid;
		*reinterpret_cast<uint2*>(p.kc + off) = nk;
		*reinterpret_cast<uint2*>(p.vc + off) = nv;
		const int it = ntiles - 1, ch = tid >> 1, sub = (tid & 1) * 8;
		*reinterpret_cast<uint2*>(smem + it * 4096 + 63 * 64 + ch * 16 + sub) = nk;
		*reinterpret_cast<uint2*>(smem + SWH_S_V + it * 4096 + hvoff(63, ch) + sub) = nv;
	}
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	__syncthreads();
	const float scale = p.sl2 * ksc;
	uint32_t oth[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
	uint32_t lt2 = 0u;
	float mh0 = -1e30f, mh1 = -1e30f;
	if (wt < ntiles) {
		const int tstart = tile0 + wt * 64;
		uint32_t st[2] = {0u, 0u};
		const uint8_t* Kt = smem + wt * 4096;
		const uint4 ka = *reinterpret_cast<const uint4*>(Kt + (kw + r) * 64 + c * 16);
		const uint4 kb = *reinterpret_cast<const uint4*>(Kt + (kw + r + 8) * 64 + c * 16);
		const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
		for (int ks = 0; ks < 4; ks++) { uint32_t aq[4]; cvt4(wa[ks], aq[0], aq[2]); cvt4(wb[ks], aq[1], aq[3]); mma16816h(st, aq, qa[ks][0], qa[ks][2]); }
		if (!(tstart >= start && tstart + 64 <= end)) {
#pragma unroll
			for (int e = 0; e < 2; e++) {
				const int pos = tstart + kw + r + (e << 3);
				if (!(pos >= start && pos < end)) st[e] = 0xFC00FC00u;
			}
		}
		uint32_t mx2 = swh_max2(st[0], st[1]);
#pragma unroll
		for (int x = 4; x < 32; x <<= 1) mx2 = swh_max2(mx2, __shfl_xor_sync(0xffffffff, mx2, x));
		const uint32_t nn2 = swh_pk(-fmaxf(fmaxf(mh0, swh_lo(mx2) * scale), -30000.f), -fmaxf(fmaxf(mh1, swh_hi(mx2) * scale), -30000.f));
		mh0 = -swh_lo(nn2); mh1 = -swh_hi(nn2);
		const uint32_t sc2 = swh_pk(scale, scale);
		const uint32_t q01 = swh_ex2(swh_fma2(st[0], sc2, nn2)), q23 = swh_ex2(swh_fma2(st[1], sc2, nn2));
		lt2 = swh_add2(q01, q23);
		uint32_t pb0, pb1;
		asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb0) : "r"(q01));
		asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb1) : "r"(q23));
		const uint8_t* V = smem + SWH_S_V + wt * 4096;
		const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
		const int ch = r >> 1, sub = (r & 1) * 8;
		const uint2 v0 = *reinterpret_cast<const uint2*>(V + hvoff(kk0, ch) + sub);
		const uint2 v1 = *reinterpret_cast<const uint2*>(V + hvoff(kk1, ch) + sub);
		const uint2 v2 = *reinterpret_cast<const uint2*>(V + hvoff(kk2, ch) + sub);
		const uint2 v3 = *reinterpret_cast<const uint2*>(V + hvoff(kk3, ch) + sub);
		const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
		const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
		const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
		const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
		uint32_t bA[8], bB[8];
		cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
		cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
#pragma unroll
		for (int mt = 0; mt < 4; mt++) { const uint32_t aq[4] = {bA[2 * mt], bA[2 * mt + 1], bB[2 * mt], bB[2 * mt + 1]}; mma16816h(oth[mt], aq, pb0, pb1); }
	}
	asm volatile("griddepcontrol.launch_dependents;");
	float l0 = swh_lo(lt2), l1 = swh_hi(lt2);
#pragma unroll
	for (int x = 4; x < 32; x <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, x); l1 += __shfl_xor_sync(0xffffffff, l1, x); }
	uint32_t* sm_o = reinterpret_cast<uint32_t*>(smem + SWH_S_MRG);
	float* sm_m = reinterpret_cast<float*>(sm_o + 8 * 8 * 36);
	float* sm_l = sm_m + 64;
	{
		const float e0 = ex2(mh0), e1 = ex2(mh1);
		uint32_t* o0 = sm_o + (warp * 8 + 2 * c) * 36 + r;
#pragma unroll
		for (int mt = 0; mt < 4; mt++) { o0[8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x5410); o0[36 + 8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x7632); }
		if (r == 0) { sm_m[warp * 8 + 2 * c] = e0; sm_m[warp * 8 + 2 * c + 1] = e1; sm_l[warp * 8 + 2 * c] = l0 * e0; sm_l[warp * 8 + 2 * c + 1] = l1 * e1; }
	}
	__syncthreads();
	const int row = warp, d2 = lane, wd = (lane >> 2) + 8 * (lane & 3);
	float lsum = 0.f, ox = 0.f, oy = 0.f;
#pragma unroll
	for (int w = 0; w < 8; w++) {
		const int rr = w * 8 + row;
		const float wgt = sm_m[rr];
		lsum += sm_l[rr];
		const uint32_t x = sm_o[rr * 36 + wd];
		ox = fmaf(wgt, swh_lo(x), ox); oy = fmaf(wgt, swh_hi(x), oy);
	}
	const float inv = lsum > 0.f ? vsc / lsum : 0.f;
	ox *= inv; oy *= inv;
	const float lse = lsum > 0.f ? __log2f(lsum) : -INFINITY;
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	{
		const uint32_t rmb = cl_map(sb + SWHH_S_MB, row);
		st_async2u(cl_map(sb + SWH_S_RECV + (sid * 64 + 2 * d2) * 4, row), __float_as_uint(ox), __float_as_uint(oy), rmb);
		if (lane == 0) st_async1(cl_map(sb + SWH_S_RLSE + sid * 4, row), lse, rmb);
	}
	if (warp != 0 || sid >= 8) return;
	if (lane == 0) mbar_expect(sb + SWHH_S_MB, NS * (64 * 4 + 4));
	mbar_wait0h(sb + SWHH_S_MB);
	{
		const float* recv = reinterpret_cast<const float*>(smem + SWH_S_RECV);
		const float* rl = reinterpret_cast<const float*>(smem + SWH_S_RLSE);
		float l[NS]; float2 o[NS];
#pragma unroll
		for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2]; o[s2] = *reinterpret_cast<const float2*>(recv + s2 * 64 + 2 * lane); }
		float m = l[0];
#pragma unroll
		for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
		float ws = 0.f, ax = 0.f, ay = 0.f;
#pragma unroll
		for (int s2 = 0; s2 < NS; s2++) {
			const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
			ws += w; ax = fmaf(w, o[s2].x, ax); ay = fmaf(w, o[s2].y, ay);
		}
		const float iw = __fdividef(1.f, ws);
		ax *= iw; ay *= iw;
		float ss = ax * ax + ay * ay;
#pragma unroll
		for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
		const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
		*reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + kvh * 8 + sid) * 64 + 2 * lane) =
				bf16x2(ax * rq * __fdividef(1.f, 1.f + __expf(-gf.x)), ay * rq * __fdividef(1.f, 1.f + __expf(-gf.y)));
	}
}
template <bool PG1> static void launch_swh(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	static bool set = false;
	if (!set) {
		cudaFuncSetAttribute(swh_kernel<PG1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SWH_SMEM);
		cudaFuncSetAttribute(swh_kernel<PG1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		set = true;
	}
	cudaLaunchConfig_t lc = lc0;
	lc.gridDim = dim3(16, lc0.gridDim.y, p.HKV);
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = SWH_SMEM;
	cudaLaunchAttribute la[1];
	la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = 16; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
	lc.attrs = la; lc.numAttrs = 1;
	apdl_launch(&lc, swh_kernel<PG1>, p, sp);
}




template <int NS, int MERGE>
__global__ void __launch_bounds__(256, 2) ci06d_kernel(P p, SP sp) {
	S3P_ENTRY(sp.trig);
	constexpr bool PG1 = true, PAIR = true;
	constexpr int TPC = SWD_TPC(NS), LNS = NS == 16 ? 4 : (NS == 8 ? 3 : 2), SLOTS = 16 / NS;
	constexpr int S_V = SWD_S_V(NS), S_TAB = SWD_S_TAB(NS), S_RECV = SWD_S_RECV(NS), S_RLSE = SWD_S_RLSE(NS), S_FLAG = SWD_S_FLAG(NS);
	extern __shared__ __align__(128) uint8_t smem[];
	const int sid = blockIdx.x, b = blockIdx.y, hp = blockIdx.z;
	int kvl = ldv32(p.kvlen + b);
	unsigned ck0_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck0_));
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
	const int h = warp & 1, kw = (warp >> 1) * 16;
	const int HKV = p.HKV, ROWB = HKV * 64, QS = (2 * p.HQ + 2 * HKV) * 64;
	const __nv_bfloat16* qb = p.qkv + (long)b * QS;
	const int row16 = (warp & 1) * 8 + (warp >> 1) * 2 + (lane >> 4), part4 = lane & 15;
	const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);
	const bool last = sid == NS - 1;
	const int nrow = lane >> 3, npart = lane & 7;
	const uint32_t stg = sb + SWD_S_STG(NS);
	const __nv_bfloat16* gb = qb + (p.HQ + 2 * HKV) * 64;
	if (tid < 128) cp16f(stg + STG_Q + tid * 16, qb + (hp * 16 + (tid >> 3)) * 64 + (tid & 7) * 8);
	if (MERGE == 2 && tid >= 128) { const int t = tid - 128; cp16f(stg + STG_G + t * 16, gb + (hp * 16 + (t >> 3)) * 64 + (t & 7) * 8); }
	if (MERGE == 1 && tid >= 128 && tid < 128 + 8 * SLOTS) {
		const int t = tid - 128, row = sid + NS * (t >> 3);
		cp16f(stg + STG_G + t * 16, gb + ((hp * 2 + (row >> 3)) * 8 + (row & 7)) * 64 + (t & 7) * 8);
	}
	if (tid < 8) cp16f(stg + STG_F + tid * 16, p.invf + tid * 4);
	if (tid == 8) cpa4(stg + STG_S, p.ks);
	if (tid == 9) cpa4(stg + STG_S + 4, p.vs);
	if (last && tid == 10) cpa8(stg + STG_S + 8, p.cloc + b);
	if (last && warp == 6 && lane < 16) {
		cp16f(stg + STG_K + lane * 16, qb + (p.HQ + hp * 2 + nrow) * 64 + npart * 8);
		cp16f(stg + STG_V + lane * 16, qb + (p.HQ + HKV + hp * 2 + nrow) * 64 + npart * 8);
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
	if (MERGE == 1 && gridDim.y <= 2 && p.pt_stride <= NS * 256 * 32) {
		const int ln = sid * 256 + tid;
		if (ln * 32 < p.pt_stride) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.pt + (long)b * p.pt_stride + ln * 32));
	}
	{ unsigned ck_; asm volatile("mov.u32 %0, %%clock;" : "=r"(ck_)); kvl = min(kvl, (int)(((ck_ | ck0_) | 0x40000000u) & 0x7fffffffu)); }
	const int seq = kvl - 1;
	const int lo = max(seq - p.window + 1, 0);
	const int n = kvl - lo;
	const int T = (n + 63) >> 6, q_ = NS - 1 - sid;
	const int k0 = (q_ * T + NS - 1) >> LNS, k1 = ((q_ + 1) * T + NS - 1) >> LNS;
	const int end = kvl - k0 * 64, start = max(lo, kvl - k1 * 64);
	const int ntiles = end > start ? (end - start + 63) >> 6 : 0;
	const int tile0 = end - ntiles * 64, ldend = min(end, seq);
	const int lkey = kw + (((warp & 1) * 32 + lane) >> 3), lch = lane & 7;
	const int* ptb = p.pt + (long)b * p.pt_stride;
	const int pmask = p.page - 1, pshift = __ffs(p.page) - 1;
	int rows[TPC][2];
#pragma unroll
	for (int i = 0; i < TPC; i++)
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int pos = tile0 + i * 64 + lkey + 8 * j;
			const bool ok = i < ntiles && pos >= start && pos < ldend;
			rows[i][j] = ok ? __ldg(ptb + (PG1 ? pos : (pos >> pshift))) : -1;
		}
	asm volatile("" ::: "memory");
	const uint8_t* kbase = p.kc + hp * 128 + lch * 16;
	const uint8_t* vbase = p.vc + hp * 128 + lch * 16;
#pragma unroll
	for (int i = 0; i < TPC; i++) {
		const int tp = tile0 + i * 64;
		const bool whole = i < ntiles && tp >= start && tp + 64 <= ldend;
#pragma unroll
		for (int j = 0; j < 2; j++) {
			const int key = lkey + 8 * j;
			const int pid = rows[i][j];
			const uint32_t dk = sb + i * 8192 + koff(key, lch), dv = sb + S_V + i * 8192 + voff(key, lch);
			const unsigned rowi = PG1 ? (unsigned)pid : (unsigned)(pid * p.page + ((tp + key) & pmask));
			if (whole) {
				const size_t ro = (size_t)rowi * (unsigned)ROWB;
				cp16f(dk, kbase + ro); cp16f(dv, vbase + ro);
			} else if (!(last && i == ntiles - 1 && tp + key >= seq)) {
				const bool ok = pid >= 0;
				const size_t ro = ok ? (size_t)rowi * (unsigned)ROWB : 0;
				cp16(dk, kbase + ro, ok ? 16 : 0); cp16(dv, vbase + ro, ok ? 16 : 0);
			}
		}
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	if (MERGE == 1) { if (threadIdx.x == 0) mbar_init1((uint32_t)__cvta_generic_to_shared(smem) + SWD_S_MB(NS)); cl_arrive_rel(); }
	if (TPC >= 8) asm volatile("cp.async.wait_group 8;" ::: "memory"); else cp_wait_n(TPC);
	__syncwarp();
	const uint8_t* stgp = smem + SWD_S_STG(NS);
	float* tab = reinterpret_cast<float*>(smem + S_TAB);
	if (tid < 32) { const float invf_t = reinterpret_cast<const float*>(stgp + STG_F)[lane]; float sn, cs; sincosf((float)seq * invf_t, &sn, &cs); tab[2 * tid] = cs; tab[2 * tid + 1] = sn; }
	__syncthreads();
	if (MERGE == 1) cl_wait_acq();
	const float ksc = reinterpret_cast<const float*>(stgp + STG_S)[0], vsc = reinterpret_cast<const float*>(stgp + STG_S)[1];
	uint4 qraw[2];
	{
		const uint4* src = reinterpret_cast<const uint4*>(stgp + STG_Q + ((h * 8 + r) * 8 + 2 * c) * 16);
		qraw[0] = src[0]; qraw[1] = src[1];
	}
	uint2 graw = make_uint2(0, 0);
	uint32_t graw2 = 0;
	if (MERGE == 2) graw = *reinterpret_cast<const uint2*>(stgp + STG_G + (row16 * 64 + part4 * 4) * 2);
	if (MERGE == 1 && warp < SLOTS) graw2 = *reinterpret_cast<const uint32_t*>(stgp + STG_G + warp * 128 + lane * 4);
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = kraw;
	long long nloc = 0;
	if (last && warp == 6 && lane < 16) {
		kraw = *reinterpret_cast<const uint4*>(stgp + STG_K + lane * 16);
		vraw = *reinterpret_cast<const uint4*>(stgp + STG_V + lane * 16);
		nloc = *reinterpret_cast<const long long*>(stgp + STG_S + 8);
	}
	constexpr int QSKIP = 0, QSRC = 2;
	const bool qsh = last && warp < QSKIP;
	uint32_t qa[4][4];
	if (!qsh) {
	{
		float x[16];
		bf8(qraw[0], x); bf8(qraw[1], x + 8);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 16; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0xffffffff, ss, 1);
		ss += __shfl_xor_sync(0xffffffff, ss, 2);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qsf;
#pragma unroll
		for (int kq = 0; kq < 8; kq++) {
			const int e = 8 * c + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
#pragma unroll
		for (int ks = 0; ks < 4; ks++) {
			qa[ks][0] = pack2(rnd16(x[4 * ks]), rnd16(x[4 * ks + 1]));
			qa[ks][2] = pack2(rnd16(x[4 * ks + 2]), rnd16(x[4 * ks + 3]));
			qa[ks][1] = 0u; qa[ks][3] = 0u;
		}
	}
		if (last && warp >= QSRC && warp < QSRC + QSKIP) {
			uint4* qd = reinterpret_cast<uint4*>(smem + SWD_S_STG(NS) + STG_QA + ((warp - QSRC) * 32 + lane) * 32);
			qd[0] = make_uint4(qa[0][0], qa[0][2], qa[1][0], qa[1][2]); qd[1] = make_uint4(qa[2][0], qa[2][2], qa[3][0], qa[3][2]);
		}
	}
	uint2 nk = make_uint2(0, 0), nv = make_uint2(0, 0);
	if (last && warp == 6 && lane < 16) {
		float x[8], y[8];
		bf8(kraw, x); bf8(vraw, y);
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += x[i] * x[i];
		ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
		ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
		const float rinv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int kq = 0; kq < 4; kq++) {
			const int e = npart * 4 + kq;
			const float cs = tab[2 * e], sn = tab[2 * e + 1];
			const float a = x[2 * kq] * rinv, bb = x[2 * kq + 1] * rinv;
			x[2 * kq] = a * cs - bb * sn; x[2 * kq + 1] = a * sn + bb * cs;
		}
		const float ik = 1.f / ksc, iv = 1.f / vsc;
		nk.x = fp8x4(x[0] * ik, x[1] * ik, x[2] * ik, x[3] * ik); nk.y = fp8x4(x[4] * ik, x[5] * ik, x[6] * ik, x[7] * ik);
		nv.x = fp8x4(y[0] * iv, y[1] * iv, y[2] * iv, y[3] * iv); nv.y = fp8x4(y[4] * iv, y[5] * iv, y[6] * iv, y[7] * iv);
		const long off = (long)nloc * ROWB + (hp * 2 + nrow) * 64 + 8 * npart;
		*reinterpret_cast<uint2*>(p.kc + off) = nk;
		*reinterpret_cast<uint2*>(p.vc + off) = nv;
		if (ntiles > 0) {
			const int ch = nrow * 4 + (npart >> 1), sb8 = (npart & 1) * 8, it = ntiles - 1;
			*reinterpret_cast<uint2*>(smem + it * 8192 + koff(63, ch) + sb8) = nk;
			*reinterpret_cast<uint2*>(smem + S_V + it * 8192 + voff(63, ch) + sb8) = nv;
		}
	}
	const float scale = p.sl2 * ksc;
	float ot[4][4], lt[2] = {0.f, 0.f}, mh[2] = {-1e30f, -1e30f};
	uint32_t lt2 = 0u;
	uint32_t oth[4][2] = {{0u, 0u}, {0u, 0u}, {0u, 0u}, {0u, 0u}};
#pragma unroll
	for (int i = 0; i < 4; i++) { ot[i][0] = ot[i][1] = ot[i][2] = ot[i][3] = 0.f; }
	constexpr int STEP = PAIR ? 2 : 1, NTL = PAIR ? 4 : 2;
#pragma unroll
	for (int i = 0; i < TPC; i += STEP) {
		cp_wait_n(TPC - STEP - i);
		asm volatile("bar.sync %0, 64;" :: "r"(1 + (warp >> 1)) : "memory");
		if (i == 0 && qsh) {
			const uint4* qd = reinterpret_cast<const uint4*>(smem + SWD_S_STG(NS) + STG_QA + (warp * 32 + lane) * 32);
			const uint4 q0 = qd[0], q1 = qd[1];
			qa[0][0] = q0.x; qa[0][2] = q0.y; qa[1][0] = q0.z; qa[1][2] = q0.w; qa[2][0] = q1.x; qa[2][2] = q1.y; qa[3][0] = q1.z; qa[3][2] = q1.w;
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { qa[ks][1] = 0u; qa[ks][3] = 0u; }
		}
		if (i >= ntiles) break;
		const int tstart = tile0 + i * 64;
		uint32_t st[STEP][2];
#pragma unroll
		for (int kt = 0; kt < STEP; kt++) {
			st[kt][0] = st[kt][1] = 0u;
			const uint8_t* K = smem + (i + kt) * 8192;
			const uint4 ka = *reinterpret_cast<const uint4*>(K + koff(kw + r, h * 4 + c));
			const uint4 kb = *reinterpret_cast<const uint4*>(K + koff(kw + r + 8, h * 4 + c));
			const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
			for (int ks = 0; ks < 4; ks++) { uint32_t aq[4]; cvt4(wa[ks], aq[0], aq[2]); cvt4(wb[ks], aq[1], aq[3]); mma16816h(st[kt], aq, qa[ks][0], qa[ks][2]); }
		}
		const bool interior = tstart >= start && i + STEP - 1 < ntiles;
		uint32_t mx2 = 0xFC00FC00u;
#pragma unroll
		for (int kt = 0; kt < STEP; kt++) {
			if (!interior) {
#pragma unroll
				for (int e = 0; e < 2; e++) {
					const int pos = tstart + kt * 64 + kw + r + (e << 3);
					if (!(pos >= start && pos < end)) st[kt][e] = 0xFC00FC00u;
				}
			}
			mx2 = swh_max2(mx2, swh_max2(st[kt][0], st[kt][1]));
		}
#pragma unroll
		for (int x = 4; x < 32; x <<= 1) mx2 = swh_max2(mx2, __shfl_xor_sync(0xffffffff, mx2, x));
		const uint32_t nn2 = swh_pk(-fmaxf(fmaxf(mh[0], swh_lo(mx2) * scale), -30000.f), -fmaxf(fmaxf(mh[1], swh_hi(mx2) * scale), -30000.f));
		const float n0 = -swh_lo(nn2), n1 = -swh_hi(nn2);
		const float al0 = ex2(mh[0] - n0), al1 = ex2(mh[1] - n1);
		mh[0] = n0; mh[1] = n1;
		const uint32_t al2 = swh_pk(al0, al1), sc2 = swh_pk(scale, scale);
		lt2 = swh_mul2(lt2, al2);
		uint32_t pb[STEP][2];
#pragma unroll
		for (int kt = 0; kt < STEP; kt++) {
			const uint32_t q01 = swh_ex2(swh_fma2(st[kt][0], sc2, nn2)), q23 = swh_ex2(swh_fma2(st[kt][1], sc2, nn2));
			lt2 = swh_add2(lt2, swh_add2(q01, q23));
			asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][0]) : "r"(q01));
			asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(pb[kt][1]) : "r"(q23));
		}
#pragma unroll
		for (int mt = 0; mt < 4; mt++) { oth[mt][0] = swh_mul2(oth[mt][0], al2); oth[mt][1] = swh_mul2(oth[mt][1], al2); }
#pragma unroll
		for (int kst = 0; kst < STEP; kst++) {
			const uint8_t* V = smem + S_V + (i + kst) * 8192;
			const int kk0 = kw + 2 * c, kk1 = kk0 + 1, kk2 = kk0 + 8, kk3 = kk0 + 9;
			const int ch = h * 4 + (r >> 1), sub = (r & 1) * 8;
			const uint2 v0 = *reinterpret_cast<const uint2*>(V + voff(kk0, ch) + sub);
			const uint2 v1 = *reinterpret_cast<const uint2*>(V + voff(kk1, ch) + sub);
			const uint2 v2 = *reinterpret_cast<const uint2*>(V + voff(kk2, ch) + sub);
			const uint2 v3 = *reinterpret_cast<const uint2*>(V + voff(kk3, ch) + sub);
			const uint32_t lo01 = prmt(v0.x, v1.x, 0x5140), hi01 = prmt(v0.x, v1.x, 0x7362);
			const uint32_t lo01b = prmt(v0.y, v1.y, 0x5140), hi01b = prmt(v0.y, v1.y, 0x7362);
			const uint32_t lo23 = prmt(v2.x, v3.x, 0x5140), hi23 = prmt(v2.x, v3.x, 0x7362);
			const uint32_t lo23b = prmt(v2.y, v3.y, 0x5140), hi23b = prmt(v2.y, v3.y, 0x7362);
			uint32_t bA[8], bB[8];
			cvt4(lo01, bA[0], bA[1]); cvt4(hi01, bA[2], bA[3]); cvt4(lo01b, bA[4], bA[5]); cvt4(hi01b, bA[6], bA[7]);
			cvt4(lo23, bB[0], bB[1]); cvt4(hi23, bB[2], bB[3]); cvt4(lo23b, bB[4], bB[5]); cvt4(hi23b, bB[6], bB[7]);
#pragma unroll
			for (int mt = 0; mt < 4; mt++) { const uint32_t aq[4] = {bA[2 * mt], bA[2 * mt + 1], bB[2 * mt], bB[2 * mt + 1]}; mma16816h(oth[mt], aq, pb[kst][0], pb[kst][1]); }
		}
	}
#pragma unroll
	for (int mt = 0; mt < 4; mt++) { ot[mt][0] = swh_lo(oth[mt][0]); ot[mt][1] = swh_hi(oth[mt][0]); ot[mt][2] = swh_lo(oth[mt][1]); ot[mt][3] = swh_hi(oth[mt][1]); }
	lt[0] = swh_lo(lt2); lt[1] = swh_hi(lt2);
	asm volatile("cp.async.wait_group 0;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;");
	uint32_t* sm_o = reinterpret_cast<uint32_t*>(smem + CI_S_MRG(NS));
	float* sm_m = reinterpret_cast<float*>(sm_o + 8 * 8 * 36);
	float* sm_l = sm_m + 64;
	{
		const int slot = h * 4 + (warp >> 1);
		float l0 = lt[0], l1 = lt[1];
#pragma unroll
		for (int x = 4; x < 32; x <<= 1) { l0 += __shfl_xor_sync(0xffffffff, l0, x); l1 += __shfl_xor_sync(0xffffffff, l1, x); }
		const float e0 = ex2(mh[0]), e1 = ex2(mh[1]);
		uint32_t* o0 = sm_o + (slot * 8 + 2 * c) * 36 + r;
#pragma unroll
		for (int mt = 0; mt < 4; ++mt) {
			o0[8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x5410);
			o0[36 + 8 * mt] = prmt(oth[mt][0], oth[mt][1], 0x7632);
		}
		if (r == 0) {
			sm_m[slot * 8 + 2 * c] = e0; sm_m[slot * 8 + 2 * c + 1] = e1;
			sm_l[slot * 8 + 2 * c] = l0 * e0; sm_l[slot * 8 + 2 * c + 1] = l1 * e1;
		}
	}
	if (h == 0) asm volatile("barrier.cta.sync 5, 128;" ::: "memory");
	else asm volatile("barrier.cta.sync 6, 128;" ::: "memory");
	const int hh = row16 >> 3, g = row16 & 7;
	const float mm = 0.f;
	float lsum = 0.f;
	float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
	const int pb = (part4 & 1) * 16 + (part4 >> 1);
#pragma unroll
	for (int w = 0; w < 4; ++w) {
		const int row = (hh * 4 + w) * 8 + g;
		const float weight = sm_m[row];
		lsum += sm_l[row];
		const uint32_t x = sm_o[row * 36 + pb], y = sm_o[row * 36 + pb + 8];
		o4.x = fmaf(weight, swh_lo(x), o4.x); o4.y = fmaf(weight, swh_hi(x), o4.y);
		o4.z = fmaf(weight, swh_lo(y), o4.z); o4.w = fmaf(weight, swh_hi(y), o4.w);
	}
	const float inv = lsum > 0.f ? (MERGE == 1 ? __fdividef(vsc, lsum) : vsc / lsum) : 0.f;
	o4.x *= inv; o4.y *= inv; o4.z *= inv; o4.w *= inv;
	const float lse = lsum > 0.f ? mm + __log2f(lsum) : -INFINITY;
	const int kvh = hp * 2 + hh, hq = kvh * 8 + g;
	if (MERGE == 0) {
		const long base = ((long)(b * HKV + kvh) * NS + sid) * 8 + g;
		*reinterpret_cast<float4*>(p.op + base * 64 + part4 * 4) = o4;
		if (part4 == 0) p.lp[base] = lse;
		return;
	}
	if (MERGE == 1) {
		{
			const int rank = row16 & (NS - 1), slot = row16 >> LNS;
			const uint32_t rmb = cl_map(sb + S_FLAG + 8, rank);
			st_async2u(cl_map(sb + S_RECV + ((sid * SLOTS + slot) * 64 + part4 * 4) * 2, rank), pack2(o4.x, o4.y), pack2(o4.z, o4.w), rmb);
			if (part4 == 0) st_async1(cl_map(sb + S_RLSE + (sid * SLOTS + slot) * 4, rank), lsum, rmb);
		}
		if (warp >= SLOTS) return;
		const float2 gfp_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw2));
		const float sgx_ = __fdividef(1.f, 1.f + __expf(-gfp_.x)), sgy_ = __fdividef(1.f, 1.f + __expf(-gfp_.y));
		if (tid == 0) mbar_expect(sb + S_FLAG + 8, NS * SLOTS * (64 * 2 + 4));
		mbar_wait0h(sb + S_FLAG + 8);
		if (warp < SLOTS) {
			const __half* recv = reinterpret_cast<const __half*>(smem + S_RECV);
			const float* rl = reinterpret_cast<const float*>(smem + S_RLSE);
			float l[NS]; float2 o[NS];
#pragma unroll
			for (int s2 = 0; s2 < NS; s2++) { l[s2] = rl[s2 * SLOTS + warp]; o[s2] = __half22float2(*reinterpret_cast<const __half2*>(recv + (s2 * SLOTS + warp) * 64 + 2 * lane)); }
			float wq[4] = {0.f, 0.f, 0.f, 0.f}, xq[4] = {0.f, 0.f, 0.f, 0.f}, yq[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int s2 = 0; s2 < NS; s2++) { wq[s2 & 3] += l[s2]; xq[s2 & 3] = fmaf(l[s2], o[s2].x, xq[s2 & 3]); yq[s2 & 3] = fmaf(l[s2], o[s2].y, yq[s2 & 3]); }
			const float ws = (wq[0] + wq[1]) + (wq[2] + wq[3]);
			float ax = (xq[0] + xq[1]) + (xq[2] + xq[3]), ay = (yq[0] + yq[1]) + (yq[2] + yq[3]);
			const float iw = __fdividef(1.f, ws);
			ax *= iw; ay *= iw;
			float ss = ax * ax + ay * ay;
#pragma unroll
			for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
			const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&graw2);
			const float2 gf = __bfloat1622float2(gg);
			const int rowf = sid + NS * warp, hqr = (hp * 2 + (rowf >> 3)) * 8 + (rowf & 7);
			*reinterpret_cast<uint32_t*>(sp.out + ((long)b * p.HQ + hqr) * 64 + 2 * lane) =
					bf16x2(ax * rr * sgx_, ay * rr * sgy_); (void)gf;
		}
		return;
	}
	if (MERGE == 2) {
		const int grp = b * (HKV >> 1) + hp;
		float* pp = p.op + ((long)grp * NS + sid) * 1024;
		*reinterpret_cast<float4*>(pp + row16 * 64 + part4 * 4) = o4;
		if (part4 == 0) p.lp[((long)grp * NS + sid) * 16 + row16] = lse;
		__syncthreads();
		int* flag = reinterpret_cast<int*>(smem + S_FLAG);
		if (tid == 0) {
			__threadfence();
			const unsigned old = atomicAdd(sp.cnt + grp, 64u / NS);
			*flag = ((old + 64u / NS) & 63u) == 0u;
		}
		__syncthreads();
		if (!*flag) return;
		__threadfence();
		const float* op0 = p.op + (long)grp * NS * 1024 + row16 * 64 + part4 * 4;
		const float* lp0 = p.lp + (long)grp * NS * 16 + row16;
		float l[NS]; float4 oa[NS];
#pragma unroll
		for (int s2 = 0; s2 < NS; s2++) { l[s2] = __ldcg(lp0 + s2 * 16); oa[s2] = __ldcg(reinterpret_cast<const float4*>(op0 + s2 * 1024)); }
		float m = l[0];
#pragma unroll
		for (int s2 = 1; s2 < NS; s2++) m = fmaxf(m, l[s2]);
		float ws = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int s2 = 0; s2 < NS; s2++) {
			const float w = l[s2] > -INFINITY ? ex2(l[s2] - m) : 0.f;
			ws += w;
			a[0] = fmaf(w, oa[s2].x, a[0]); a[1] = fmaf(w, oa[s2].y, a[1]); a[2] = fmaf(w, oa[s2].z, a[2]); a[3] = fmaf(w, oa[s2].w, a[3]);
		}
		const float iw = __fdividef(1.f, ws);
		float ss = 0.f;
#pragma unroll
		for (int k = 0; k < 4; k++) { a[k] *= iw; ss += a[k] * a[k]; }
#pragma unroll
		for (int k = 8; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, k);
		const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float4 sg = gate_sig(graw);
		uint2 ov;
		ov.x = bf16x2(a[0] * rr * sg.x, a[1] * rr * sg.y); ov.y = bf16x2(a[2] * rr * sg.z, a[3] * rr * sg.w);
		*reinterpret_cast<uint2*>(sp.out + ((long)b * p.HQ + hq) * 64 + part4 * 4) = ov;
	}
}
static void ci06d_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	static bool set=false;
	if (!set) {
		cudaFuncSetAttribute(ci06d_kernel<16, 1>,cudaFuncAttributeMaxDynamicSharedMemorySize,CI6_SMEM);
		cudaFuncSetAttribute(ci06d_kernel<16, 1>,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
		set=true;
	}
	cudaLaunchConfig_t lc=lc0;
	lc.blockDim=dim3(256); lc.dynamicSmemBytes=CI6_SMEM;
	cudaLaunchAttribute la[1]; la[0].id=cudaLaunchAttributeClusterDimension;
	la[0].val.clusterDim.x=16;la[0].val.clusterDim.y=1;la[0].val.clusterDim.z=1;
	lc.attrs=la;lc.numAttrs=1;apdl_launch(&lc, ci06d_kernel<16, 1>, p, sp);
}
static void ci4_launch(const cudaLaunchConfig_t& lc0, const P& p, const SP& sp) {
	static bool set = false;
	if (!set) { cudaFuncSetAttribute(ci06d_kernel<4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, CI_SMEM(4)); set = true; }
	cudaLaunchConfig_t lc = lc0;
	lc.blockDim = dim3(256); lc.dynamicSmemBytes = CI_SMEM(4); lc.numAttrs = 0;
	apdl_launch(&lc, ci06d_kernel<4, 2>, p, sp);
}

void attn_launch(long qkv, long cloc, long invf, long kc, long vc, long pt, long kvlen, long ks, long vs, long op, long lp, long out,
								 int pt_stride, int HQ, int HKV, int page, int window, int nsplit, int L, double sl2, double qsf, int rope, int B, int ws, long stream, int csz, int swd, long cnt, int swf) {
	P p;
	p.ws = L == 1 ? csz : ws;
	SP sp; sp.out = (__nv_bfloat16*)out; sp.cnt = (unsigned*)cnt; sp.trig = (g_apdl >> 2) & 1;
	p.qkv = (const __nv_bfloat16*)qkv; p.cloc = (const long long*)cloc; p.invf = (const float*)invf;
	p.kc = (uint8_t*)kc; p.vc = (uint8_t*)vc; p.pt = (const int*)pt;
	p.kvlen = (const int*)kvlen; p.ks = (const float*)ks; p.vs = (const float*)vs; p.op = (float*)op; p.lp = (float*)lp;
	if (L == 1 && csz > 1 && nsplit == csz) p.op = (float*)out;
	p.pt_stride = pt_stride; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.nsplit = nsplit; p.L = L;
	p.sl2 = (float)sl2; p.qsf = (float)qsf;
	dim3 grid(nsplit, B, HKV / 2);
	cudaStream_t s = (cudaStream_t)stream;
	cudaLaunchConfig_t lc = {};
	lc.gridDim = grid; lc.stream = s; lc.numAttrs = 0;
	cudaLaunchAttribute la[1];
	if (csz > 1) { la[0].id = cudaLaunchAttributeClusterDimension; la[0].val.clusterDim.x = csz; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; lc.attrs = la; lc.numAttrs = 1; }
	if (ws == 3 && (B == 16 || B == 32) && HQ == 16 && HKV == 2 && L == 8 && !window && !rope) {
		p.ws = B; lc.gridDim = dim3(max(1, nsplit / 2), 1, HKV / 2); lc.blockDim = dim3(FV_NT); lc.dynamicSmemBytes = FV_SMEM2 + 1024;
		if (page == 1) { setup_fv<true, true>(); apdl_launch(&lc, fv_kernel<true, true>, p, sp); }
		else { setup_fv<false, true>(); apdl_launch(&lc, fv_kernel<false, true>, p, sp); }
		return;
	}
	if (swf == 0 && swd == 18 && B == 1 && L == 8 && page == 1 && HQ == 16 && HKV == 2 && window >= 8 && window <= 2048) { k6c6_launch(lc, p, sp); return; }
	if (swf == 0 && swd == 18 && L == 1) { if (page == 1) launch_swh<true>(lc, p, sp); else launch_swh<false>(lc, p, sp); return; }
	if (ws == 3) {
		p.ws = B; lc.gridDim = dim3(max(1, nsplit / 2), 1, HKV / 2); lc.blockDim = dim3(FV_NT); lc.dynamicSmemBytes = FV_SMEM2 + 1024;
		cudaLaunchAttribute fa[2]; int fn = 0; for (unsigned i = 0; i < lc.numAttrs; i++) fa[fn++] = lc.attrs[i];
		fa[fn].id = cudaLaunchAttributeProgrammaticStreamSerialization; fa[fn].val.programmaticStreamSerializationAllowed = 1; fn++;
		lc.attrs = fa; lc.numAttrs = fn;
		if (page == 1) { setup_fv<true>(); cudaLaunchKernelEx(&lc, fv_kernel<true>, p, sp); }
		else { setup_fv<false>(); cudaLaunchKernelEx(&lc, fv_kernel<false>, p, sp); }
		return;
	}
	if (swf == 2) {
		if (page == 1) launch_swg<true>(lc, p, sp); else launch_swg<false>(lc, p, sp);
	} else if (swf) {
		if (page == 1) launch_swf<true>(lc, p, sp); else launch_swf<false>(lc, p, sp);
		return;
	} else if (swd == 2 && nsplit == 4 && page == 1) {
		ci4_launch(lc, p, sp);
		return;
	} else if (swd == 5 && nsplit == 16 && page == 1) {
		ci06d_launch(lc, p, sp);
		return;
	} else if (swd) {
		const int merge = (swd & 3) == 3 ? 0 : (swd & 3);
		const bool pr = (swd & 4) != 0;
		if (nsplit == 4) { if (page == 1) launch_swd<4, true, true>(lc, p, sp, merge); else launch_swd<4, false, true>(lc, p, sp, merge); }
		else if (nsplit == 16) { if (page == 1) { if (pr) launch_swd<16, true, true>(lc, p, sp, merge); else launch_swd<16, true, false>(lc, p, sp, merge); } else { if (pr) launch_swd<16, false, true>(lc, p, sp, merge); else launch_swd<16, false, false>(lc, p, sp, merge); } }
		else { if (page == 1) { if (pr) launch_swd<8, true, true>(lc, p, sp, merge); else launch_swd<8, true, false>(lc, p, sp, merge); } else { if (pr) launch_swd<8, false, true>(lc, p, sp, merge); else launch_swd<8, false, false>(lc, p, sp, merge); } }
		if (merge != 0) return;
	} else if (L == 1) {
		lc.blockDim = dim3(NTHR); lc.dynamicSmemBytes = ASMEM;
		if (page == 1) {
			if (rope) { setup_attr<true, true, true>(); apdl_launch(&lc, attn_kernel<true, true, true>, p); }
			else { setup_attr<true, false, true>(); apdl_launch(&lc, attn_kernel<true, false, true>, p); }
		} else {
			if (rope) { setup_attr<true, true, false>(); apdl_launch(&lc, attn_kernel<true, true, false>, p); }
			else { setup_attr<true, false, false>(); apdl_launch(&lc, attn_kernel<true, false, false>, p); }
		}
	} else if (ws == 2 && WS5ON) {
		lc.gridDim = dim3(nsplit, B, HKV); lc.blockDim = dim3(256); lc.dynamicSmemBytes = W5_SSMEM + 1024;
		if (page == 1) { if (rope) { setup_ws5<true, true>(); apdl_launch(&lc, ws5_kernel<true, true>, p); } else { setup_ws5<false, true>(); apdl_launch(&lc, ws5_kernel<false, true>, p); } }
		else { if (rope) { setup_ws5<true, false>(); apdl_launch(&lc, ws5_kernel<true, false>, p); } else { setup_ws5<false, false>(); apdl_launch(&lc, ws5_kernel<false, false>, p); } }
	} else if (ws) {
		lc.blockDim = dim3(SWT); lc.dynamicSmemBytes = W2_SSMEM + 1024;
		if (page == 1) {
			if (rope) { setup_ws2<true, true>(); apdl_launch(&lc, ws2_kernel<true, true>, p); }
			else { setup_ws2<false, true>(); apdl_launch(&lc, ws2_kernel<false, true>, p); }
		} else {
			if (rope) { setup_ws2<true, false>(); apdl_launch(&lc, ws2_kernel<true, false>, p); }
			else { setup_ws2<false, false>(); apdl_launch(&lc, ws2_kernel<false, false>, p); }
		}
	} else {
		TORCH_CHECK(false, "attn: q_len > 1 needs ws");
	}
	if (csz > 1 && nsplit == csz) return;
	if (csz > 1) nsplit /= csz;
	CP c; c.op = (const float*)op; c.lp = (const float*)lp; c.qkv = (const __nv_bfloat16*)qkv; c.out = (__nv_bfloat16*)out;
	c.HQ = HQ; c.HKV = HKV; c.L = L; c.nsplit = nsplit; c.B = B;
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(HQ, B * L); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = s;
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = (g_apdl & 2) ? 1 : 0;
	if (c.nsplit <= 8 && SMALLC) { cfg.gridDim = dim3((B * L * HQ + 7) / 8); cfg.blockDim = dim3(128); cudaLaunchKernelEx(&cfg, combine_small, c); }
	else if (c.nsplit > 32 && c.nsplit <= 160 && CWIDE && L == 1) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_wide<5>, c); }
	else if (c.nsplit > 32 && c.nsplit <= 256 && CWIDE && L == 1) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_wide<8>, c); }
	else if (c.nsplit > 32) { cfg.blockDim = dim3(512); cudaLaunchKernelEx(&cfg, combine_kernel<32>, c); }
	else cudaLaunchKernelEx(&cfg, combine_kernel<8>, c);
}
''')
def _A_mod():
 if not _A_MOD:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  cpp = ("void attn_launch(long qkv, long cloc, long invf, long kc, long vc, long pt, long kvlen, long ks, long vs, long op, long lp, long out,"
   " int pt_stride, int HQ, int HKV, int page, int window, int nsplit, int L, double sl2, double qsf, int rope, int B, int ws, long stream, int csz, int swd, long cnt, int swf);"
   "void vr_launch(long qkv, long seq, long cloc, long kc, long vc, long pt, long ks, long vs, long invf, long out, long wacc, long wl,"
   " long cnt, int B, int Hq, int Hkv, int P, int max_pages, int ldq, int window, int rope, int ns, int nc,"
   " double ssc, double mref, int spec, int coop, long stream, int unev, int w0, int stm);" "int vr_occupancy();"
   "int attn_occupancy(int L, int ws);" "void attn_pdl(int v);"
   )
  _A_MOD.append(load_inline("okc_dl_attn_c03e4101_pg1_s5_w1a_g5arf_dlv1111_cwt_dxfv7p_zvp12_zabf5f8fb_r4bbabc_zv2kha_ci_c4_whf_sw_pwi_pwv", cpp_sources=cpp, cuda_sources=_A_CUDA_SRC, functions=["attn_launch", "attn_occupancy", "attn_pdl", "vr_launch", "vr_occupancy"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   verbose=False))
 return _A_MOD[0]
def _A_inv_freq(theta, d, device):
 key = (theta, d, str(device))
 t = _A_INV_FREQ.get(key)
 if t is None:
  t = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
  _A_INV_FREQ[key] = t
 return t
def _A_num_sms(device):
 i = device.index if device.index is not None else torch.cuda.current_device()
 if i not in _A_NUM_SMS:
  _A_NUM_SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
 return _A_NUM_SMS[i]
def _A_plan(batch, pairs_per_req, max_keys, sms, waves, min_tiles, length, ws=0):
 if (length, ws) not in _A_OCC:
  _A_OCC[(length, ws)] = max(1, _A_mod().attn_occupancy(length, ws))
 slots = _A_OCC[(length, ws)] * sms
 pairs = batch * pairs_per_req
 cap = max(1, -(-max_keys // (min_tiles * 64)))
 best = None
 for w in range(1, 65):
  ns = (w * slots) // pairs
  if ns < 1:
   continue
  if ns > cap:
   break
  best = ns
  if w >= waves:
   break
 if best is None:
  best = min(cap, max(1, -(-slots // pairs)))
 return best
def _Akernel_fn(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 assert d == 64 and hq == 8 * hkv and hkv % 2 == 0 and 1 <= length <= 8
 page = cfg["page_size"]
 window = cfg["window"]
 qkv = data["qkv"]
 device = qkv.device
 page_table = data["page_table"]
 rope = bool(cfg["rope_theta"])
 inv_freq = _A_inv_freq(cfg["rope_theta"] if rope else 1.0, d, device)
 m = length * 8
 o = _AOVERRIDE
 max_ctx = page_table.shape[1] * page
 max_keys = min(max_ctx, window + length) if window else max_ctx
 pairs = batch * (hkv // 2)
 ws = int(o.get("ws", length > 1))
 if "ns" in o:
  nsplit = o["ns"]
 elif window and pairs > 2:
  if length > 1:
   nsplit = 8 if pairs <= 16 else 4
  else:
   nsplit = 16 if pairs <= 16 else (8 if pairs <= 48 else 4)
   if pairs >= _A_SWD4P: nsplit = 4
 elif not window and length == 1 and pairs <= 2:
  nsplit = max(1, _A_num_sms(device) // pairs)
 else:
  nsplit = _A_plan(batch, hkv // 2, max_keys, _A_num_sms(device), o.get("waves", 1), o.get("mt", 2), length, ws)
 if not window and length > 1 and ws and "ns" not in o and pairs <= 2:
  ch = -(-max_keys // nsplit); ch = -(-ch // 64) * 64; nsplit = -(-max_keys // ch)
 if window and length > 1 and ws and "ns" not in o and pairs == 1:
  nsplit = -(-max_keys // 64)
 if window and length > 1 and ws and "ns" not in o:
  tt = -(-max_keys // 64); per = -(-tt // nsplit); nsplit = -(-tt // per)
 cdef = 16 if (window and length == 1 and pairs <= 4 and "ns" not in o) else 0
 if cdef:
  nsplit = 16
 csz = int(o.get("cs", cdef)) if length == 1 else 0
 swd = 0
 swf = int(o.get("swf", 1 if pairs == 1 else 2)) if (not window and length == 1 and pairs <= _A_num_sms(device)) else 0
 if swf:
  ns_old = nsplit
  cap = _A_num_sms(device) * (2 if swf == 2 else 1)
  nsplit = 1
  while nsplit * 2 * pairs <= cap and nsplit < 128:
   nsplit *= 2
  nsplit = int(o.get("swfns", nsplit))
  if swf == 2 and nsplit * pairs < 0.9 * cap and "swf" not in o:
   swf = 0
   nsplit = ns_old
  else:
   csz = 0
 if window and length == 1 and window <= 2048 and nsplit in (4, 8, 16) and pairs <= 4096:
  swd = int(o.get("swd", 5 if nsplit == 16 else 2))
  csz = 0
 if window and length == 1 and window <= 2048 and pairs <= _A_SWHP and o.get("swh", 1):
  swd = 18; nsplit = 16; csz = 0
 if csz not in (2, 4, 8, 16):
  csz = 0
 if csz > 1:
  nsplit = max(1, -(-nsplit // csz)) * csz
 if ws and length > 1 and o.get("w5", _A_W5) and ((window and pairs <= 32) or (not window and pairs <= 2)):
  ws = 2
 nparts = nsplit
 cnt = _A_CNT.get(device)
 if cnt is None:
  cnt = _A_CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
 o_part = torch.empty((batch, hkv, nparts, m, 64), dtype=torch.float32, device=device)
 lse_part = torch.empty((batch, hkv, nparts, m), dtype=torch.float32, device=device)
 if swf == 1:
  w_ = _A_SWFW.get(device)
  if w_ is None or w_[1].numel() < batch * hkv * m:
   n_ = max(batch * hkv * m, 1 << 13)
   w_ = _A_SWFW[device] = (torch.zeros(n_ * 64, dtype=torch.float32, device=device), torch.zeros(n_, dtype=torch.float32, device=device), torch.zeros(4096, dtype=torch.int32, device=device))
  o_part, lse_part, cnt = w_
 out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
 _A_mod().attn_launch(qkv.data_ptr(), data["cache_loc"].data_ptr(), inv_freq.data_ptr(), data["k_cache"].data_ptr(),
  data["v_cache"].data_ptr(), page_table.data_ptr(), data["cache_seqlens"].data_ptr(),
  data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), o_part.data_ptr(), lse_part.data_ptr(),
  out.data_ptr(), page_table.stride(0), hq, hkv, page, window, nsplit, length,
  float(cfg["sm_scale"]) * _ALOG2E, float(cfg["qk_scale_factor"]), int(rope), batch, ws,
  torch.cuda.current_stream().cuda_stream, csz, swd, cnt.data_ptr(), swf)
 return out
_K_proute = r'''void proute(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
						torch::Tensor tw, torch::Tensor lid, double eps, double mult, double reps) {
	const int T = y.size(0);
	TORCH_CHECK(y.size(1) == 4608 && bias.numel() == 256, "proute: shape");
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(T); cfg.blockDim = dim3(1024); cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = (g_rkp & 1) ? 1 : 0;
	cudaError_t e = cudaLaunchKernelEx(&cfg, proute_kernel, (const float*)y.data_ptr<float>(), (const float*)w.data_ptr<float>(),
			(__nv_bfloat16*)p.data_ptr(), (const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), ids.data_ptr<int>(),
			tw.data_ptr<float>(), lid.data_ptr<int>(), (float)eps, (float)mult, (float)reps, (g_rkp >> 2) & 1,
			(unsigned char*)nullptr, (int*)nullptr, (int*)nullptr);
	TORCH_CHECK(e == cudaSuccess, "proute launch: ", cudaGetErrorString(e));
}'''
_K_proute_x = _derive(_K_proute, [
 (r'''proute''', r'''proute_x'''),
 (r'''			(unsigned char*)nullptr, (int*)nullptr, (int*)nullptr);
''', r'''			(unsigned char*)xa.data_ptr(), xslot.data_ptr<int>(), xcnt.data_ptr<int>());
'''),
 (r'''proute_x_kernel''', r'''proute_kernel'''),
 (r'''256''', r'''256 && T <= 384 && xslot.numel() >= T * 8 && xcnt.numel() >= 32'''),
 (r'''lid,''', r'''lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt,'''),
 (r'''						''', r'''							'''),
 ])
RK_SRC = (r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
template <int T>
__global__ void __launch_bounds__(256) router_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
																												 float* __restrict__ out, uint4* __restrict__ zp) {
	if (blockIdx.y == 8) {
		for (int i = blockIdx.x * 256 + threadIdx.x; i < T * 896; i += 32 * 256) {
			const int r = i / 896, c = i - r * 896;
			zp[(size_t)r * 1024 + 128 + c] = make_uint4(0u, 0u, 0u, 0u);
		}
		return;
	}
	__shared__ float4 xs[T * 256];
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int row = blockIdx.x * 8 + warp;
	const int k0 = blockIdx.y * 1024;
	const float4* wp = reinterpret_cast<const float4*>(w + (size_t)row * 8192 + k0) + lane;
	float4 wv[8];
#pragma unroll
	for (int i = 0; i < 8; i++)
		asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
								 : "=f"(wv[i].x), "=f"(wv[i].y), "=f"(wv[i].z), "=f"(wv[i].w) : "l"(wp + i * 32));
#pragma unroll
	for (int t = 0; t < T; t++) xs[t * 256 + tid] = reinterpret_cast<const float4*>(x + (size_t)t * 8192 + k0)[tid];
	__syncthreads();
	float acc[T];
#pragma unroll
	for (int t = 0; t < T; t++) {
		float a = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) {
			float4 xv = xs[t * 256 + i * 32 + lane];
			a = fmaf(wv[i].x, xv.x, a); a = fmaf(wv[i].y, xv.y, a); a = fmaf(wv[i].z, xv.z, a); a = fmaf(wv[i].w, xv.w, a);
		}
		acc[t] = a;
	}
#pragma unroll
	for (int t = 0; t < T; t++) {
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffff, acc[t], o);
	}
	if (lane < T) {
		float v = acc[0];
#pragma unroll
		for (int t = 1; t < T; t++) if (lane == t) v = acc[t];
		out[((size_t)blockIdx.y * T + lane) * 256 + row] = v;
	}
}

__device__ __forceinline__ void topk8_rank4(float s, float key, int e, int q, float* keys, unsigned char (*cnt)[256], float* sels, int* seli,
																						const int* __restrict__ ls_ptr, int* __restrict__ ids, float* __restrict__ tw,
																						int* __restrict__ lid, int t, float reps) {
	if (q == 0) keys[e] = key;
	__syncthreads();
	int c = 0;
	const float4* k4 = reinterpret_cast<const float4*>(keys) + q * 16;
#pragma unroll
	for (int i = 0; i < 16; i++) {
		const float4 kk = k4[i];
		const int j = 64 * q + 4 * i;
		c += (kk.x > key || (kk.x == key && j < e));
		c += (kk.y > key || (kk.y == key && j + 1 < e));
		c += (kk.z > key || (kk.z == key && j + 2 < e));
		c += (kk.w > key || (kk.w == key && j + 3 < e));
	}
	cnt[q][e] = (unsigned char)c;
	__syncthreads();
	if (q == 0) {
		const int rank = cnt[0][e] + cnt[1][e] + cnt[2][e] + cnt[3][e];
		if (rank < 8) { sels[rank] = s; seli[rank] = e; }
	}
	__syncthreads();
	if (e < 8 && q == 0) {
		float sum = 0.f;
#pragma unroll
		for (int k = 0; k < 8; k++) sum += sels[k];
		const int ls = *ls_ptr;
		const int si = seli[e];
		ids[t * 8 + e] = si;
		tw[t * 8 + e] = sels[e] / (sum + reps);
		lid[t * 8 + e] = (si - ls + 256) % 256;
	}
}

__global__ void __launch_bounds__(1024) route_kernel(const float* __restrict__ lgp, const float* __restrict__ bias,
		const int* __restrict__ ls_ptr, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ lid, float mult, float reps) {
	__shared__ __align__(16) float keys[256];
	__shared__ unsigned char cnt[4][256];
	__shared__ float sels[8];
	__shared__ int seli[8];
	const int t = blockIdx.x, tid = threadIdx.x, e = tid & 255, q = tid >> 8;
	const float lg = lgp[(size_t)t * 256 + e];
	const float s = 1.f / (1.f + expf(-(lg * mult)));
	topk8_rank4(s, s + bias[e], e, q, keys, cnt, sels, seli, ls_ptr, ids, tw, lid, t, reps);
}
void route(torch::Tensor lg, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, double mult, double reps) {
	const int T = lg.size(0);
	TORCH_CHECK(lg.size(1) == 256 && lg.is_contiguous() && bias.numel() == 256, "route: shape");
	route_kernel<<<T, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const float*)lg.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
			(const int*)ls.data_ptr<int>(), ids.data_ptr<int>(), tw.data_ptr<float>(), lid.data_ptr<int>(), (float)mult, (float)reps);
}

__device__ __forceinline__ uint32_t xoff64(int n, int k) {
	const int st = k >> 8, cc = k & 255, G = cc >> 6, r = cc & 63, t = r >> 4, rem = r & 15;
	const int i = rem >> 2, half = (rem >> 1) & 1, e = rem & 1;
	const int kk = 2 * (4 * G + i) + half, v = 2 * t + e;
	return (uint32_t)st * 32768u + (uint32_t)((((n >> 3) * 32 + kk) * 8 + (n & 7)) * 16 + v * 2);
}
__device__ __forceinline__ uint32_t xperm(int k) {
	const int st = k >> 8, cc = k & 255, G = cc >> 6, r = cc & 63, t = r >> 4, rem = r & 15;
	const int i = rem >> 2, half = (rem >> 1) & 1, e = rem & 1;
	return (uint32_t)st * 512u + (uint32_t)((2 * (4 * G + i) + half) * 16 + (2 * t + e) * 2);
}
__device__ __forceinline__ void xa_write(int t, int tid, uint2 pk, const int* lv, unsigned char* xa, int* xslot, int* xcnt, int* xs) {
	__shared__ __align__(16) unsigned char xrow[8192];
	*reinterpret_cast<uint32_t*>(xrow + xperm(tid * 4)) = pk.x;
	*reinterpret_cast<uint32_t*>(xrow + xperm(tid * 4 + 2)) = pk.y;
	if (tid < 8) {
		const int l = lv[tid];
		int v = -1;
		if (l >= 0 && l < 32) v = (l << 10) | atomicAdd(xcnt + l, 1);
		xs[tid] = v; xslot[t * 8 + tid] = v;
	}
	__syncthreads();
	if (tid < 512) {
		const uint4 w = *reinterpret_cast<const uint4*>(xrow + tid * 16);
#pragma unroll
		for (int r = 0; r < 8; ++r) {
			const int v = xs[r];
			if (v < 0) continue;
			const size_t row = (size_t)((v >> 10) * 6 + ((v & 1023) >> 6)) * 64 + (v & 63);
			*reinterpret_cast<uint4*>(xa + row * 8192 + tid * 16) = w;
		}
	}
}
__global__ void __launch_bounds__(1024) xfill_kernel(const __nv_bfloat16* x, const int* lid, unsigned char* xa, int* xslot, int* xcnt) {
	__shared__ int lv[8], xs[8];
	const int t = blockIdx.x, tid = threadIdx.x;
	if (tid < 8) lv[tid] = lid[t * 8 + tid];
	const uint2 pk = *reinterpret_cast<const uint2*>(x + (size_t)t * 4096 + tid * 4);
	__syncthreads();
	xa_write(t, tid, pk, lv, xa, xslot, xcnt, xs);
}
void xfill(torch::Tensor x, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt) {
	xfill_kernel<<<x.size(0), 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(), lid.data_ptr<int>(),
			(unsigned char*)xa.data_ptr(), xslot.data_ptr<int>(), xcnt.data_ptr<int>());
}
__device__ void prw_select(const float* yr, const float* bias, int t, int lane, int ls, float mult, float reps, int* ids, float* tw, int* lid, int* lv);
__global__ void __launch_bounds__(1024) proute_kernel(const float* __restrict__ y, const float* __restrict__ w, __nv_bfloat16* __restrict__ p,
		const float* __restrict__ bias, const int* __restrict__ ls_ptr, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ lid,
		float eps, float mult, float reps, int lt, unsigned char* xa = nullptr, int* xslot = nullptr, int* xcnt = nullptr) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!lt) asm volatile("griddepcontrol.launch_dependents;");
	__shared__ float red[32];
	__shared__ __align__(16) float keys[256];
	__shared__ unsigned char cnt[4][256];
	__shared__ float sels[8];
	__shared__ int seli[8];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, e = tid & 255, q = tid >> 8;
	const float* yr = y + (size_t)t * 4608;
	const float4 v = __ldcg(reinterpret_cast<const float4*>(yr + tid * 4));
	float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	const float lg = __ldcg(yr + 4096 + e) + __ldcg(yr + 4352 + e);
	const float bb = bias[e];
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
	if (lane == 0) red[wp] = ss;
	__syncthreads();
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 32; i++) tot += red[i];
	const float r = rsqrtf(tot / 4096.f + eps);
	uint2 xpk;
	{
		const int c = tid * 4;
		const float4 ww = *reinterpret_cast<const float4*>(w + c);
		__nv_bfloat162 a = __floats2bfloat162_rn(v.x * r * ww.x, v.y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v.z * r * ww.z, v.w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		*reinterpret_cast<uint2*>(p + (size_t)t * 4096 + c) = pk;
		xpk = pk;
	}
	if (xa) {
		__shared__ int lv[8], xs[8];
		if (wp == 0) prw_select(yr, bias, t, lane, *ls_ptr, mult, reps, ids, tw, lid, lv);
		__syncthreads();
		xa_write(t, tid, xpk, lv, xa, xslot, xcnt, xs);
	} else {
	const float s = 1.f / (1.f + expf(-(lg * mult)));
	topk8_rank4(s, s + bb, e, q, keys, cnt, sels, seli, ls_ptr, ids, tw, lid, t, reps);
	}
	if (lt) asm volatile("griddepcontrol.launch_dependents;");
}
static int g_rkp = 3;
void rk_pdl(int64_t v) { g_rkp = (int)v; }
'''
 + _K_proute
 + r'''
'''
 + _K_proute_x
 + r'''

__global__ void __launch_bounds__(256) rmsg_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
																									 __nv_bfloat16* __restrict__ out, float eps, int lt) {
	__shared__ float red[8];
	const int t = blockIdx.x, tid = threadIdx.x;
	float wv[16];
#pragma unroll
	for (int c = 0; c < 2; c++) {
		const float4 a = *reinterpret_cast<const float4*>(w + c * 2048 + tid * 8);
		const float4 b = *reinterpret_cast<const float4*>(w + c * 2048 + tid * 8 + 4);
		wv[c*8+0] = a.x; wv[c*8+1] = a.y; wv[c*8+2] = a.z; wv[c*8+3] = a.w; wv[c*8+4] = b.x; wv[c*8+5] = b.y; wv[c*8+6] = b.z; wv[c*8+7] = b.w;
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!lt) asm volatile("griddepcontrol.launch_dependents;");
	float v[16];
	float ss = 0.f;
#pragma unroll
	for (int c = 0; c < 2; c++) {
		const uint4 r = __ldcg(reinterpret_cast<const uint4*>(x + (size_t)t * 4096 + c * 2048 + tid * 8));
		const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
		for (int i = 0; i < 8; i++) { v[c*8+i] = __bfloat162float(h[i]); ss += v[c*8+i] * v[c*8+i]; }
	}
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
	if ((tid & 31) == 0) red[tid >> 5] = ss;
	__syncthreads();
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 8; i++) tot += red[i];
	const float rr = rsqrtf(tot / 4096.f + eps);
#pragma unroll
	for (int c = 0; c < 2; c++) {
		uint4 o;
		__nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
		for (int i = 0; i < 8; i++) oh[i] = __float2bfloat16_rn(v[c*8+i] * rr * wv[c*8+i]);
		*reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c * 2048 + tid * 8) = o;
	}
	if (lt) asm volatile("griddepcontrol.launch_dependents;");
}
void rmsg(torch::Tensor x, torch::Tensor w, torch::Tensor out, double eps) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(x.size(0)); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = (g_rkp & 2) ? 1 : 0;
	TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous(), "rmsg: shape");
	cudaError_t e = cudaLaunchKernelEx(&cfg, rmsg_kernel, (const __nv_bfloat16*)x.data_ptr(), (const float*)w.data_ptr<float>(),
																		 (__nv_bfloat16*)out.data_ptr(), (float)eps, (g_rkp >> 3) & 1);
	TORCH_CHECK(e == cudaSuccess, "rmsg launch: ", cudaGetErrorString(e));
}
#ifndef RA_META_DEFS
#define RA_META_DEFS
#define RA_META_CNT 0
#define RA_META_OFF 256
#define RA_META_NI 520
#define RA_META_ITEMS 528
#endif
#define RA_NL 32
#ifndef RA_NO_ROUNDS
#define RA_ROUNDS 1
#endif
#ifndef RA8_TRI
#define RA8_TRI false
#endif
#include <cooperative_groups.h>
namespace ra_cg = cooperative_groups;
#define RA_MAXW 8

#ifdef RA_STAMP
__device__ unsigned long long ra_st[64 * 8];
#define RA_ST(i) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); ra_st[blockIdx.x * 8 + (i)] = t_; } } while (0)
#else
#define RA_ST(i) do {} while (0)
#endif
struct RAOut {
	int* ids; float* tw; int* lid;
	int* meta; int* sorted_route; int* route_pos;
	unsigned* flags; int nflags; float* ss; int nss;
};

__device__ __forceinline__ void ra_cas(unsigned long long& a, unsigned long long& b) {
	const unsigned long long hi = a > b ? a : b, lo = a > b ? b : a;
	a = hi; b = lo;
}
__device__ __forceinline__ void ra_sort8(unsigned long long (&k)[8]) {
	ra_cas(k[0], k[1]); ra_cas(k[2], k[3]); ra_cas(k[4], k[5]); ra_cas(k[6], k[7]);
	ra_cas(k[0], k[2]); ra_cas(k[1], k[3]); ra_cas(k[4], k[6]); ra_cas(k[5], k[7]);
	ra_cas(k[1], k[2]); ra_cas(k[5], k[6]); ra_cas(k[0], k[4]); ra_cas(k[1], k[5]);
	ra_cas(k[2], k[6]); ra_cas(k[3], k[7]); ra_cas(k[2], k[4]); ra_cas(k[3], k[5]);
	ra_cas(k[1], k[2]); ra_cas(k[3], k[4]); ra_cas(k[5], k[6]);
}
#ifndef RA_K32
#define RA_K32 0
#endif
__device__ __forceinline__ void ra_cas32(unsigned& a, unsigned& b) {
	const unsigned hi = max(a, b), lo = min(a, b);
	a = hi; b = lo;
}
__device__ __forceinline__ void ra_sort8_32(unsigned (&k)[8]) {
	ra_cas32(k[0], k[1]); ra_cas32(k[2], k[3]); ra_cas32(k[4], k[5]); ra_cas32(k[6], k[7]);
	ra_cas32(k[0], k[2]); ra_cas32(k[1], k[3]); ra_cas32(k[4], k[6]); ra_cas32(k[5], k[7]);
	ra_cas32(k[1], k[2]); ra_cas32(k[5], k[6]); ra_cas32(k[0], k[4]); ra_cas32(k[1], k[5]);
	ra_cas32(k[2], k[6]); ra_cas32(k[3], k[7]); ra_cas32(k[2], k[4]); ra_cas32(k[3], k[5]);
	ra_cas32(k[1], k[2]); ra_cas32(k[3], k[4]); ra_cas32(k[5], k[6]);
}
__device__ __forceinline__ int ra_top8_32(unsigned (&k)[8], int lane) {
	ra_sort8_32(k);
	int myid = 0;
#pragma unroll
	for (int r = 0; r < 8; r++) {
		const unsigned m = __reduce_max_sync(0xffffffffu, k[0]);
		if (lane == r) myid = 255 - (int)(m & 0xFFu);
		if (k[0] == m) {
#pragma unroll
			for (int i = 0; i < 7; i++) k[i] = k[i + 1];
			k[7] = 0u;
		}
	}
	return myid;
}
__device__ __forceinline__ unsigned ra_ord(float f) {
	const unsigned u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ra_ex2a(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float ra_divf(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
template <bool TRI = false>
__device__ __forceinline__ void ra_token(const float (&lg)[8], const float (&bb)[8], float* ssc, int t, int lane, int ls,
																				 float mult, float reps, const RAOut& o, unsigned (*bits)[RA_MAXW], unsigned char* slid) {
#if RA_K32
	unsigned k32[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int e = lane * 8 + i;
		const float s = TRI ? ra_divf(1.f, __fadd_rn(1.f, ra_ex2a(__fmul_rn(__fmul_rn(lg[i], -mult), 1.4426950408889634f))))
												: 1.f / (1.f + expf(-(lg[i] * mult)));
		ssc[e] = s;
		k32[i] = (ra_ord(s + bb[i]) & 0xFFFFFF00u) | (unsigned)(255 - e);
	}
	const int myid = ra_top8_32(k32, lane);
#else
	unsigned long long key[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int e = lane * 8 + i;
		const float s = TRI ? ra_divf(1.f, __fadd_rn(1.f, ra_ex2a(__fmul_rn(__fmul_rn(lg[i], -mult), 1.4426950408889634f))))
												: 1.f / (1.f + expf(-(lg[i] * mult)));
		ssc[e] = s;
		key[i] = ((unsigned long long)ra_ord(s + bb[i]) << 32) | (unsigned)(255 - e);
	}
	ra_sort8(key);
#ifdef RA_ROUNDS
	int myid = 0;
#pragma unroll
	for (int k = 0; k < 8; k++) {
		const unsigned hk = (unsigned)(key[0] >> 32);
		const unsigned m = __reduce_max_sync(0xffffffffu, hk);
		const unsigned b = __ballot_sync(0xffffffffu, hk == m);
		const int w = __ffs(b) - 1;
		const int e = __shfl_sync(0xffffffffu, 255 - (int)(unsigned)(key[0] & 0xffffffffu), w);
		if (lane == k) myid = e;
		if (lane == w) {
#pragma unroll
			for (int i = 0; i < 7; i++) key[i] = key[i + 1];
			key[7] = 0ull;
		}
	}
#else
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		unsigned long long pb[8];
#pragma unroll
		for (int i = 0; i < 8; i++) pb[i] = __shfl_xor_sync(0xffffffffu, key[i], d);
#pragma unroll
		for (int i = 0; i < 8; i++) key[i] = key[i] > pb[7 - i] ? key[i] : pb[7 - i];
		ra_cas(key[0], key[4]); ra_cas(key[1], key[5]); ra_cas(key[2], key[6]); ra_cas(key[3], key[7]);
		ra_cas(key[0], key[2]); ra_cas(key[1], key[3]); ra_cas(key[4], key[6]); ra_cas(key[5], key[7]);
		ra_cas(key[0], key[1]); ra_cas(key[2], key[3]); ra_cas(key[4], key[5]); ra_cas(key[6], key[7]);
	}
	unsigned long long mk = key[0];
#pragma unroll
	for (int i = 1; i < 8; i++) mk = lane == i ? key[i] : mk;
	const int myid = 255 - (int)(unsigned)(mk & 0xffffffffu);
#endif
#endif
	__syncwarp();
	const float sk = ssc[myid & 255];
	float sum = 0.f;
	if (TRI) {
		float v = lane < 8 ? sk : 0.f;
		v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
		v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
		v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
		sum = __shfl_sync(0xffffffffu, v, 0);
	} else {
#pragma unroll
		for (int k = 0; k < 8; k++) sum += __shfl_sync(0xffffffffu, sk, k);
	}
	if (lane < 8) {
		o.ids[t * 8 + lane] = myid;
		o.tw[t * 8 + lane] = TRI ? ra_divf(sk, __fadd_rn(sum, reps)) : sk / (sum + reps);
		const int l = (myid - ls + 256) % 256;
		o.lid[t * 8 + lane] = l;
		slid[t * 8 + lane] = (unsigned char)min(l, 255);
		if (l < RA_NL) atomicOr(&bits[l][t >> 5], 1u << (t & 31));
	}
	__syncwarp();
}
__device__ __forceinline__ void ra_token_c(const float (&lg)[8], const float (&bb)[8], float* ssc, int t, int tl, int lane, int ls,
																					 float mult, float reps, const RAOut& o, unsigned* cbits, unsigned char* slid) {
#if RA_K32
	unsigned k32[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int e = lane * 8 + i;
		const float s = 1.f / (1.f + expf(-(lg[i] * mult)));
		ssc[e] = s;
		k32[i] = (ra_ord(s + bb[i]) & 0xFFFFFF00u) | (unsigned)(255 - e);
	}
	const int myid = ra_top8_32(k32, lane);
#else
	unsigned long long key[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int e = lane * 8 + i;
		const float s = 1.f / (1.f + expf(-(lg[i] * mult)));
		ssc[e] = s;
		key[i] = ((unsigned long long)ra_ord(s + bb[i]) << 32) | (unsigned)(255 - e);
	}
	ra_sort8(key);
#ifdef RA_ROUNDS
	int myid = 0;
#pragma unroll
	for (int k = 0; k < 8; k++) {
		const unsigned hk = (unsigned)(key[0] >> 32);
		const unsigned m = __reduce_max_sync(0xffffffffu, hk);
		const unsigned b = __ballot_sync(0xffffffffu, hk == m);
		const int w = __ffs(b) - 1;
		const int e = __shfl_sync(0xffffffffu, 255 - (int)(unsigned)(key[0] & 0xffffffffu), w);
		if (lane == k) myid = e;
		if (lane == w) {
#pragma unroll
			for (int i = 0; i < 7; i++) key[i] = key[i + 1];
			key[7] = 0ull;
		}
	}
#else
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		unsigned long long pb[8];
#pragma unroll
		for (int i = 0; i < 8; i++) pb[i] = __shfl_xor_sync(0xffffffffu, key[i], d);
#pragma unroll
		for (int i = 0; i < 8; i++) key[i] = key[i] > pb[7 - i] ? key[i] : pb[7 - i];
		ra_cas(key[0], key[4]); ra_cas(key[1], key[5]); ra_cas(key[2], key[6]); ra_cas(key[3], key[7]);
		ra_cas(key[0], key[2]); ra_cas(key[1], key[3]); ra_cas(key[4], key[6]); ra_cas(key[5], key[7]);
		ra_cas(key[0], key[1]); ra_cas(key[2], key[3]); ra_cas(key[4], key[5]); ra_cas(key[6], key[7]);
	}
	unsigned long long mk = key[0];
#pragma unroll
	for (int i = 1; i < 8; i++) mk = lane == i ? key[i] : mk;
	const int myid = 255 - (int)(unsigned)(mk & 0xffffffffu);
#endif
#endif
	__syncwarp();
	const float sk = ssc[myid & 255];
	float sum = 0.f;
#pragma unroll
	for (int k = 0; k < 8; k++) sum += __shfl_sync(0xffffffffu, sk, k);
	if (lane < 8) {
		o.ids[t * 8 + lane] = myid;
		o.tw[t * 8 + lane] = sk / (sum + reps);
		const int l = (myid - ls + 256) % 256;
		o.lid[t * 8 + lane] = l;
		slid[tl * 8 + lane] = (unsigned char)min(l, 255);
		if (l < RA_NL) atomicOr(&cbits[l], 1u << tl);
	}
	__syncwarp();
}

__device__ void prw_select(const float* yr, const float* bias, int t, int lane, int ls, float mult, float reps, int* ids, float* tw, int* lid, int* lv) {
	__shared__ float ssc1[256];
	__shared__ unsigned cb1[RA_NL];
	__shared__ unsigned char sl1[8];
	float lg8[8], bb8[8];
	const float4 h0 = __ldcg(reinterpret_cast<const float4*>(yr + 4096 + lane * 8)), h1 = __ldcg(reinterpret_cast<const float4*>(yr + 4096 + lane * 8) + 1);
	const float4 l0 = __ldcg(reinterpret_cast<const float4*>(yr + 4352 + lane * 8)), l1 = __ldcg(reinterpret_cast<const float4*>(yr + 4352 + lane * 8) + 1);
	lg8[0] = h0.x + l0.x; lg8[1] = h0.y + l0.y; lg8[2] = h0.z + l0.z; lg8[3] = h0.w + l0.w;
	lg8[4] = h1.x + l1.x; lg8[5] = h1.y + l1.y; lg8[6] = h1.z + l1.z; lg8[7] = h1.w + l1.w;
	const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
	bb8[0] = b0.x; bb8[1] = b0.y; bb8[2] = b0.z; bb8[3] = b0.w; bb8[4] = b1.x; bb8[5] = b1.y; bb8[6] = b1.z; bb8[7] = b1.w;
	cb1[lane] = 0u;
	__syncwarp();
	RAOut ro{ids, tw, lid, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0};
	ra_token_c(lg8, bb8, ssc1, t, 0, lane, ls, mult, reps, ro, cb1, sl1);
	if (lane < 8) lv[lane] = lid[t * 8 + lane];
}
__device__ __forceinline__ void ra_align(int M, int TT, const RAOut& o, unsigned (*bits)[RA_MAXW], int* offs, int* ord, const unsigned char* slid) {
	const int tid = threadIdx.x;
	const int W = (M + 31) >> 5;
	if (tid < 32) {
		const int e = tid;
		int c = 0;
		for (int w = 0; w < W; w++) c += __popc(bits[e][w]);
		int src = e, cr = c;
		if (TT >= 32) {
			int rk = 0;
#pragma unroll
			for (int j = 0; j < 32; j++) {
				const int cj = __shfl_sync(0xffffffffu, c, j);
				rk += (cj > c) || (cj == c && j < e);
			}
			ord[rk] = e;
			__syncwarp();
			src = ord[e];
      cr = __shfl_sync(0xffffffffu, c, src);
    }
    const int ni = (cr + TT - 1) / TT;
		int ss = cr, nn = ni;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, ss, d), b = __shfl_up_sync(0xffffffffu, nn, d);
			if (tid >= d) { ss += a; nn += b; }
		}
		const int base = ss - cr;
		int ib = nn - ni;
		offs[src] = base;
		o.meta[RA_META_OFF + src] = base;
		o.meta[RA_META_CNT + src] = cr;
		for (int t0 = 0; t0 < cr; t0 += TT) {
			*reinterpret_cast<int4*>(o.meta + RA_META_ITEMS + 4 * ib) = make_int4((src << 16) | t0, min(TT, cr - t0), base + t0, 0);
			++ib;
		}
		if (tid == 31) { o.meta[RA_META_NI] = nn; o.meta[RA_META_OFF + RA_NL] = ss; }
	}
	__syncthreads();
	const int nr = M * 8;
	for (int r = tid; r < nr; r += blockDim.x) {
		const int l = slid[r];
		int p = -1;
		if (l < RA_NL) {
			const int t = r >> 3, w0 = t >> 5;
			int c = 0;
			for (int w = 0; w < w0; w++) c += __popc(bits[l][w]);
			c += __popc(bits[l][w0] & ((1u << (t & 31)) - 1u));
			p = offs[l] + c;
			o.sorted_route[p] = r;
		}
		o.route_pos[r] = p;
	}
}

__device__ __forceinline__ void ra_zero(const RAOut& o, int i0, int step) {
	if (o.flags != nullptr) {
		for (int i = i0; i < o.nflags; i += step) o.flags[i] = 0u;
		for (int i = i0; i < o.nss; i += step) o.ss[i] = 0.f;
	}
}

__global__ void __launch_bounds__(1024) ra8_kernel(const float* lgp, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
																									 int M, int TT, float mult, float reps, RAOut o) {
	__shared__ unsigned char slid[32 * 8];
	__shared__ float ssc[32][256];
	__shared__ unsigned bits[RA_NL][RA_MAXW];
	__shared__ int offs[RA_NL], ord[RA_NL];
	const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
	float bb[8];
	{
		const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
		bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
	}
	const int ls = *ls_ptr;
	if (tid < RA_NL * RA_MAXW) (&bits[0][0])[tid] = 0u;
	ra_zero(o, tid, blockDim.x);
	__syncthreads();
	for (int t = wp; t < M; t += (blockDim.x >> 5)) {
		float lg[8];
		const float4* p0 = reinterpret_cast<const float4*>(lgp + (size_t)t * 256 + lane * 8);
		float4 a = __ldcg(p0), b = __ldcg(p0 + 1);
		lg[0] = a.x; lg[1] = a.y; lg[2] = a.z; lg[3] = a.w; lg[4] = b.x; lg[5] = b.y; lg[6] = b.z; lg[7] = b.w;
#pragma unroll
		for (int k = 1; k < 8; k++) {
			const float4* pk = reinterpret_cast<const float4*>(lgp + ((size_t)k * M + t) * 256 + lane * 8);
			a = __ldcg(pk); b = __ldcg(pk + 1);
			lg[0] = lg[0] + a.x; lg[1] = lg[1] + a.y; lg[2] = lg[2] + a.z; lg[3] = lg[3] + a.w;
			lg[4] = lg[4] + b.x; lg[5] = lg[5] + b.y; lg[6] = lg[6] + b.z; lg[7] = lg[7] + b.w;
		}
		ra_token<RA8_TRI>(lg, bb, ssc[wp], t, lane, ls, mult, reps, o, bits, slid);
	}
	__syncthreads();
	ra_align(M, TT, o, bits, offs, ord, slid);
}

__global__ void __launch_bounds__(1024) proute2_kernel(const float* y, const float* __restrict__ w, __nv_bfloat16* p,
		const float* __restrict__ bias, const int* __restrict__ ls_ptr, int M, int TT, float eps, float mult, float reps, int lt, RAOut o,
		int* idf = nullptr) {
	const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
	if (blockIdx.x == 0) {
		__shared__ unsigned char slid[32 * 8 * RA_MAXW];
		__shared__ float ssc[32][256];
		__shared__ unsigned bits[RA_NL][RA_MAXW];
		__shared__ int offs[RA_NL], ord[RA_NL];
		float bb[8];
		{
			const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
			bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
		}
		const int ls = *ls_ptr;
		if (tid < RA_NL * RA_MAXW) (&bits[0][0])[tid] = 0u;
		asm volatile("griddepcontrol.wait;" ::: "memory"); RA_ST(0);
		if (!lt) asm volatile("griddepcontrol.launch_dependents;");
		ra_zero(o, tid, blockDim.x);
		__syncthreads();
		for (int t = wp; t < M; t += 32) {
			const float* yr = y + (size_t)t * 4608 + 4096 + lane * 8;
			const float4 h0 = __ldcg(reinterpret_cast<const float4*>(yr)), h1 = __ldcg(reinterpret_cast<const float4*>(yr) + 1);
      const float4 l0 = __ldcg(reinterpret_cast<const float4*>(yr + 256)), l1 = __ldcg(reinterpret_cast<const float4*>(yr + 256) + 1);
      float lg[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};
			ra_token(lg, bb, ssc[wp], t, lane, ls, mult, reps, o, bits, slid);
		}
		__syncthreads(); RA_ST(1);
		if (idf != nullptr && tid == 0) {
			__threadfence();
			asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(idf), "r"(1) : "memory");
		}
		if (idf == nullptr) { ra_align(M, TT, o, bits, offs, ord, slid); __syncthreads(); }
		RA_ST(2);
	} else {
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if (!lt) asm volatile("griddepcontrol.launch_dependents;");
		__shared__ float red[32];
		const int t = blockIdx.x - 1;
		const float* yr = y + (size_t)t * 4608;
		const float4 v = __ldcg(reinterpret_cast<const float4*>(yr + tid * 4));
		float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
		for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
		if (lane == 0) red[wp] = ss;
		__syncthreads();
		float tot = 0.f;
#pragma unroll
		for (int i = 0; i < 32; i++) tot += red[i];
		const float r = rsqrtf(tot / 4096.f + eps);
		const int c = tid * 4;
		const float4 ww = *reinterpret_cast<const float4*>(w + c);
		__nv_bfloat162 a = __floats2bfloat162_rn(v.x * r * ww.x, v.y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v.z * r * ww.z, v.w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		*reinterpret_cast<uint2*>(p + (size_t)t * 4096 + c) = pk; __syncthreads(); RA_ST(3);
	}
	if (lt) asm volatile("griddepcontrol.launch_dependents;");
}

__global__ void __launch_bounds__(1024) proute3_kernel(const float* y, const float* __restrict__ w, __nv_bfloat16* p,
		const float* __restrict__ bias, const int* __restrict__ ls_ptr, int M, int TT, float eps, float mult, float reps, int lt, RAOut o) {
	const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
	auto cl = ra_cg::this_cluster();
	const int C = (int)cl.num_blocks();
	if ((int)blockIdx.x < C) {
		__shared__ unsigned char slid[32 * 8];
		__shared__ float ssc[32][256];
		__shared__ unsigned cbits[RA_NL];
		__shared__ int offs[RA_NL], ord[RA_NL];
		__shared__ unsigned rbits[16][RA_NL];
		__shared__ __align__(8) unsigned long long rbar;
		const int q = (int)cl.block_rank();
		const int tpc = (M + C - 1) / C, t0 = q * tpc, nt = max(0, min(tpc, M - t0));
		float bb[8];
		{
			const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
			bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
		}
		const int ls = *ls_ptr;
		if (tid < RA_NL) cbits[tid] = 0u;
		if (tid == 0) {
			const uint32_t b = (uint32_t)__cvta_generic_to_shared(&rbar);
			asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b));
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((C - 1) * RA_NL * 4));
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		}
		asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
		asm volatile("griddepcontrol.wait;" ::: "memory"); RA_ST(0);
		if (!lt) asm volatile("griddepcontrol.launch_dependents;");
		if (q == 0) ra_zero(o, tid, blockDim.x);
		__syncthreads();
		for (int tl = wp; tl < nt; tl += 32) {
			const int t = t0 + tl;
			const float* yr = y + (size_t)t * 4608 + 4096 + lane * 8;
			const float4 h0 = __ldcg(reinterpret_cast<const float4*>(yr)), h1 = __ldcg(reinterpret_cast<const float4*>(yr) + 1);
      const float4 l0 = __ldcg(reinterpret_cast<const float4*>(yr + 256)), l1 = __ldcg(reinterpret_cast<const float4*>(yr + 256) + 1);
      float lg[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};
			ra_token_c(lg, bb, ssc[wp], t, tl, lane, ls, mult, reps, o, cbits, slid);
		}
		__syncthreads(); RA_ST(1);
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		if (tid < 32) {
			const unsigned mine = cbits[tid];
			rbits[q][tid] = mine;
			const uint32_t d = (uint32_t)__cvta_generic_to_shared(&rbits[q][tid]), b = (uint32_t)__cvta_generic_to_shared(&rbar);
#pragma unroll
			for (int r = 0; r < 16; r++) {
				if (r < C && r != q) {
					uint32_t rd, rb;
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(d), "r"(r));
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(b), "r"(r));
					asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(rd), "r"(mine), "r"(rb) : "memory");
				}
			}
			uint32_t ok = 0;
			while (!ok) asm volatile("{\n\t.reg .pred q;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n\tselp.b32 %0, 1, 0, q;\n\t}" : "=r"(ok) : "r"(b) : "memory");
		}
		RA_ST(2);
		if (tid < 32) {
			const int e = tid;
			int c = 0, before = 0;
			unsigned rv[16];
#pragma unroll
			for (int r = 0; r < 16; r++) rv[r] = r < C ? rbits[r][e] : 0u;
#pragma unroll
			for (int r = 0; r < 16; r++) {
				const int k = __popc(rv[r]);
				before += r < q ? k : 0;
				c += k;
			}
			int src = e, cr = c;
			if (TT >= 32) {
				int rk = 0;
#pragma unroll
				for (int j = 0; j < 32; j++) {
					const int cj = __shfl_sync(0xffffffffu, c, j);
					rk += (cj > c) || (cj == c && j < e);
				}
				ord[rk] = e;
				__syncwarp();
				src = ord[e];
				cr = __shfl_sync(0xffffffffu, c, src);
			}
			const int ni = (cr + TT - 1) / TT;
			int ss = cr, nn = ni;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int a = __shfl_up_sync(0xffffffffu, ss, d), b = __shfl_up_sync(0xffffffffu, nn, d);
				if (tid >= d) { ss += a; nn += b; }
			}
			const int base = ss - cr;
			const int bsrc = __shfl_sync(0xffffffffu, before, src);
			offs[src] = base + bsrc;
			if (q == 0) {
				int ib = nn - ni;
				o.meta[RA_META_OFF + src] = base;
				o.meta[RA_META_CNT + src] = cr;
				for (int u = 0; u < cr; u += TT) {
					*reinterpret_cast<int4*>(o.meta + RA_META_ITEMS + 4 * ib) = make_int4((src << 16) | u, min(TT, cr - u), base + u, 0);
					++ib;
				}
				if (tid == 31) { o.meta[RA_META_NI] = nn; o.meta[RA_META_OFF + RA_NL] = ss; }
			}
		}
		__syncthreads(); RA_ST(3);
		for (int lr = tid; lr < nt * 8; lr += blockDim.x) {
			const int r = t0 * 8 + lr, tl = lr >> 3;
			const int l = slid[lr];
			int pp = -1;
			if (l < RA_NL) {
				pp = offs[l] + __popc(cbits[l] & ((1u << tl) - 1u));
				o.sorted_route[pp] = r;
			}
			o.route_pos[r] = pp;
		}
		__syncthreads(); RA_ST(4);
		if (lt) asm volatile("griddepcontrol.launch_dependents;");
		return;
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!lt) asm volatile("griddepcontrol.launch_dependents;");
	const int t = (int)blockIdx.x - C;
	if (t < M) {
		__shared__ float red[32];
		const float* yr = y + (size_t)t * 4608;
		const float4 v = __ldcg(reinterpret_cast<const float4*>(yr + tid * 4));
		float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
		for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
		if (lane == 0) red[wp] = ss;
		__syncthreads();
		float tot = 0.f;
#pragma unroll
		for (int i = 0; i < 32; i++) tot += red[i];
		const float r = rsqrtf(tot / 4096.f + eps);
		const int c = tid * 4;
		const float4 ww = *reinterpret_cast<const float4*>(w + c);
		__nv_bfloat162 a = __floats2bfloat162_rn(v.x * r * ww.x, v.y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v.z * r * ww.z, v.w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		*reinterpret_cast<uint2*>(p + (size_t)t * 4096 + c) = pk;
	}
	if (lt) asm volatile("griddepcontrol.launch_dependents;");
}

static RAOut ra_mko(torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp,
										torch::Tensor flags, torch::Tensor ss) {
	const bool fl = flags.numel() > 0;
	return RAOut{ids.data_ptr<int>(), tw.data_ptr<float>(), lid.data_ptr<int>(), meta.data_ptr<int>(), sr.data_ptr<int>(), rp.data_ptr<int>(),
							 fl ? reinterpret_cast<unsigned*>(flags.data_ptr<int>()) : nullptr, (int)flags.numel(), fl ? ss.data_ptr<float>() : nullptr,
							 fl ? (int)ss.numel() : 0};
}
static int* g_idf = nullptr;
void ra_proute(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
							 torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss,
							 int64_t TT, double eps, double mult, double reps, int64_t C) {
	const int M = y.size(0);
	TORCH_CHECK(y.size(1) == 4608 && bias.numel() == 256 && M <= 32 * (C > 1 ? C : 1), "ra_proute: shape");
	cudaLaunchConfig_t cfg = {};
	cfg.blockDim = dim3(1024); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[2];
	int na = 0;
	if (g_rkp & 1) { at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
	const int lt = (g_rkp >> 2) & 1;
	RAOut o = ra_mko(ids, tw, lid, meta, sr, rp, flags, ss);
	cudaError_t e;
	if (C <= 1) {
		cfg.gridDim = dim3(M + 1); cfg.attrs = at; cfg.numAttrs = na;
		e = cudaLaunchKernelEx(&cfg, proute2_kernel, (const float*)y.data_ptr<float>(), (const float*)w.data_ptr<float>(), (__nv_bfloat16*)p.data_ptr(),
				(const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), M, (int)TT, (float)eps, (float)mult, (float)reps, lt, o,
				g_idf);
	} else {
		cfg.gridDim = dim3((unsigned)((C + M + C - 1) / C * C));
		at[na].id = cudaLaunchAttributeClusterDimension; at[na].val.clusterDim.x = (unsigned)C; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; ++na;
		cfg.attrs = at; cfg.numAttrs = na;
		if (C > 8) { static bool nps = false; if (!nps) { cudaFuncSetAttribute(proute3_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); nps = true; } }
		e = cudaLaunchKernelEx(&cfg, proute3_kernel, (const float*)y.data_ptr<float>(), (const float*)w.data_ptr<float>(), (__nv_bfloat16*)p.data_ptr(),
				(const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), M, (int)TT, (float)eps, (float)mult, (float)reps, lt, o);
	}
	TORCH_CHECK(e == cudaSuccess, "ra_proute launch: ", cudaGetErrorString(e));
}
void ra_proute_f(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
								 torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss,
								 int64_t TT, double eps, double mult, double reps, int64_t C, torch::Tensor idf) {
	TORCH_CHECK(C <= 1, "ra_proute_f: proute2 path only");
	g_idf = idf.data_ptr<int>();
	ra_proute(y, w, p, bias, ls, ids, tw, lid, meta, sr, rp, flags, ss, TT, eps, mult, reps, C);
	g_idf = nullptr;
}
void ra8(torch::Tensor lg, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid,
				 torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double mult, double reps) {
	const int M = lg.size(1);
	TORCH_CHECK(lg.size(0) == 8 && lg.size(2) == 256 && M <= 32, "ra8: shape");
	ra8_kernel<<<1, M * 32 < 256 ? 256 : M * 32, 0, at::cuda::getCurrentCUDAStream()>>>((const float*)lg.data_ptr<float>(),
			(const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), M, (int)TT, (float)mult, (float)reps, ra_mko(ids, tw, lid, meta, sr, rp, flags, ss));
}
void router_f32(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor zpad) {
	int T = x.size(0);
	TORCH_CHECK(zpad.size(0) == T && zpad.size(1) == 8192 && zpad.is_contiguous(), "router_f32: pad");
	uint4* zp = reinterpret_cast<uint4*>(zpad.data_ptr());
	dim3 grid(32, 9);
	auto s = at::cuda::getCurrentCUDAStream();
	const float* xp = x.data_ptr<float>(); const float* wp = w.data_ptr<float>(); float* op = out.data_ptr<float>();
	switch (T) {
    case 1: router_f32_kernel<1><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 2: router_f32_kernel<2><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 3: router_f32_kernel<3><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 4: router_f32_kernel<4><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 5: router_f32_kernel<5><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 6: router_f32_kernel<6><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 7: router_f32_kernel<7><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
    case 8: router_f32_kernel<8><<<grid, 256, 0, s>>>(xp, wp, op, zp); break;
		default: TORCH_CHECK(false, "router_f32: T>8");
	}
}
''')
_RK = []
def rk():
 if not _RK:
  _RK.append(load_inline("okc_dl_router_ra7442_p2p3s8_97e51f_k321_push2c16_dmx6_sal", cpp_sources="void router_f32(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor zpad);" "void rk_pdl(int64_t v);""void ra_proute(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, int64_t C);""void ra8(torch::Tensor lg, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double mult, double reps);"
   "void ra_proute_f(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, int64_t C, torch::Tensor idf);"
   "void rmsg(torch::Tensor x, torch::Tensor w, torch::Tensor out, double eps);"
   "void proute(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,"
   " torch::Tensor tw, torch::Tensor lid, double eps, double mult, double reps);"
   "void proute_x(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,"
   " torch::Tensor tw, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt, double eps, double mult, double reps);"
   "void xfill(torch::Tensor x, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt);",
   cuda_sources=RK_SRC, functions=["router_f32", "proute", "rmsg", "rk_pdl", "ra_proute", "ra8", "proute_x", "xfill", "ra_proute_f"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1"], verbose=False))
 return _RK[0]
@triton.jit
def _topk8_store(lg, bias, e, t, ls, ids_ptr, tw_ptr, lid_ptr, MULT: tl.constexpr, EPS: tl.constexpr, NR: tl.constexpr):
 s = tl.sigmoid(lg * MULT)
 bsc = s + bias
 kv = tl.arange(0, 8)
 vals = tl.zeros((8,), dtype=tl.float32)
 idxs = tl.zeros((8,), dtype=tl.int32)
 for k in tl.static_range(8):
  mx = tl.max(bsc, axis=0)
  idx = tl.min(tl.where(bsc == mx, e, NR), axis=0)
  sk = tl.sum(tl.where(e == idx, s, 0.0), axis=0)
  vals = tl.where(kv == k, sk, vals)
  idxs = tl.where(kv == k, idx, idxs)
  bsc = tl.where(e == idx, float("-inf"), bsc)
 tot = tl.sum(vals, axis=0)
 tl.store(ids_ptr + t * 8 + kv, idxs)
 tl.store(tw_ptr + t * 8 + kv, vals / (tot + EPS))
 tl.store(lid_ptr + t * 8 + kv, (idxs - ls + NR) % NR)
@triton.jit
def _route8_kernel(lg_ptr, bias_ptr, ls_ptr, ids_ptr, tw_ptr, lid_ptr, NT, MULT: tl.constexpr, EPS: tl.constexpr,
 NR: tl.constexpr):
 t = tl.program_id(0).to(tl.int64)
 e = tl.arange(0, NR)
 lg = tl.load(lg_ptr + t * NR + e)
 for k in tl.static_range(1, 8):
  lg = lg + tl.load(lg_ptr + (k * NT + t) * NR + e)
 _topk8_store(lg, tl.load(bias_ptr + e), e, t, tl.load(ls_ptr), ids_ptr, tw_ptr, lid_ptr,
  MULT, EPS, NR)
@triton.jit
def _route8f_kernel(lg_ptr, bias_ptr, ls_ptr, ids_ptr, tw_ptr, lid_ptr, flag_ptr, NT, MULT: tl.constexpr, EPS: tl.constexpr,
 NR: tl.constexpr):
 t = tl.program_id(0).to(tl.int64)
 e = tl.arange(0, NR)
 lg = tl.load(lg_ptr + t * NR + e)
 for k in tl.static_range(1, 8):
  lg = lg + tl.load(lg_ptr + (k * NT + t) * NR + e)
 _topk8_store(lg, tl.load(bias_ptr + e), e, t, tl.load(ls_ptr), ids_ptr, tw_ptr, lid_ptr,
  MULT, EPS, NR)
 tl.debug_barrier()
 tl.atomic_xchg(flag_ptr, 1, sem="release", scope="gpu")
def _sib_align(mod_ids, M, st, ra=None):
 ext = _sib_get_ext()
 T, U, KSC1, KSC2, KS, MR1, MR2 = _CFG_OVERRIDE if _CFG_OVERRIDE else _sib_config(M)
 nr = M * TOP_K
 n_ne = min(NLOCAL, nr)
 max_items = min(NLOCAL * ((M + T - 1) // T), (nr + n_ne * (T - 1)) // T)
 dev = mod_ids.device
 meta = torch.empty(528 + 5 * max_items, dtype=torch.int32, device=dev)
 sorted_route = torch.empty(nr, dtype=torch.int32, device=dev)
 route_pos = torch.empty(nr, dtype=torch.int32, device=dev)
 ia = nr <= _IA_MAXR and T >= M and ra is None
 gy = _sib_gy(M, T, MR1, max_items)
 ext.set_pdlm(_PG_MOE if _pdl_for(M) else 0)
 fn = _FNORM and KS == 1
 use_fl = fn and not ia
 flags = meta[528 + 4 * max_items:] if use_fl else meta[:0]
 ss = None
 if fn:
  ss = torch.empty(nr, dtype=torch.float32, device=dev)
  ext.set_fa(ss, st["pnw"], flags, (2 * I // 16) // (4 * MR1 // KSC1), 0)
 if ia:
  gy = min(max_items, _IA_P * M)
 elif ra is not None:
  ra(T, meta, sorted_route, route_pos, flags if use_fl else meta[:0], ss if use_fl else _RA_E)
 else:
  ext.align(mod_ids, 0, NLOCAL, T, meta, sorted_route, route_pos, max_items if use_fl else 0)
 return meta, sorted_route, route_pos, max_items, ia, mod_ids, gy, ss, fn
_RA_MODES = ['p2', 'p3', 's8']
_RA_E = None
def _ra_mode(M):
 if NLOCAL != 32:
  return None
 if 1 <= M <= 8 and "s1" in _RA_MODES:
  return "s8"
 if 3 <= M <= 8 and "s8" in _RA_MODES:
  return "s8"
 if 9 <= M <= 16 and "p2" in _RA_MODES:
  return "p2"
 if 17 <= M <= 256 and "p3" in _RA_MODES:
  return "p3"
 return None
def _sib_compute(x, tw, al, st):
 ext = _sib_get_ext()
 meta, sorted_route, route_pos, max_items, ia, mod_ids, gy, ss, fn = al
 M = x.shape[0]
 assert M < 65536
 T, U, KSC1, KSC2, KS, MR1, MR2 = _CFG_OVERRIDE if _CFG_OVERRIDE else _sib_config(M)
 nr = M * TOP_K
 dev = x.device
 inter = torch.empty((nr, I), dtype=torch.bfloat16, device=dev)
 if ia:
  ext.set_ia(mod_ids, route_pos, meta, sorted_route, 0, NLOCAL)
 ext.set_r8(_R8)
 gy1 = min(gy, _R8_PK) if (_R8_PK and 17 <= M <= 64 and (_R8 & 1) and not ia) else gy
 ext.gemm(x, st["w13"], st["s13"], st["gs13"], meta, sorted_route, inter,
  2 * I // 16, 1, gy1, nr, T, U, KSC1, MR1, True, 0)
 ypart = torch.empty((KS, nr, H), dtype=torch.float32, device=dev)
 ext.gemm(inter, st["w2"], st["s2"], st["gs2"], meta, sorted_route, ypart,
  H // 16, KS, gy, nr, T, U, KSC2, MR2, False, 0)
 if ia:
  ext.clear_ia()
 out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
 if fn:
  ext.clear_fa()
  ext.norm2(ypart, ss, route_pos, tw, out, POST_NORM_EPS)
 else:
  ext.norm(ypart, KS, nr, route_pos, tw, st["pnw"], out, POST_NORM_EPS)
 return out
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
from typing import TypedDict
import os
import json
class _BWeights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 pooler: torch.Tensor
 unpooler: torch.Tensor
 router: torch.Tensor
class _BConfig(TypedDict):
 m: int
 n: int
 k: int
 layer: str
class _BInputs(TypedDict):
 x: torch.Tensor
 config: _BConfig
_BTNS = (8, 16, 32, 64, 128, 256)
def _B_wgmma_fn(tn):
 nr = tn // 2
 regs = ",".join("%%%d" % i for i in range(nr))
 cons = ", ".join('"+f"(d[%d])' % i for i in range(nr))
 return (
  "__device__ __forceinline__ void wgmma%d(float* d, uint64_t da, uint64_t db) {\n"
  '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n'
  'wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n'
  '    : %s : "l"(da), "l"(db), "r"(1));\n}\n'
  ) % (tn, nr + 2, tn, regs, nr, nr + 1, cons)
_BCUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
	uint32_t ok;
	asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void bulk_g2s_nh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(g) : "memory");
}
__device__ __forceinline__ void tma3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t addr) {
	uint64_t d = (uint64_t)((addr & 0x3FFFF) >> 4);
	d |= (uint64_t)1 << 16;
	d |= (uint64_t)(1024 >> 4) << 32;
	d |= (uint64_t)1 << 62;
	return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N_> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N_) : "memory"); }
__device__ __forceinline__ void red2(float* p, float a, float b) {
	asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

@@WGMMA@@

template <int TN> struct WG;
#define WGS(T) template <> struct WG<T> { static __device__ __forceinline__ void mma(float* d, uint64_t a, uint64_t b) { wgmma##T(d, a, b); } };
WGS(8) WGS(16) WGS(32) WGS(64) WGS(128) WGS(256)

__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
	uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async4(uint32_t a, float4 v, uint32_t bar) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
							 :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}

template <int TN, int KS, bool F32, bool RS, int NWG>
__global__ void __launch_bounds__(NWG * 128 + 32) ck2_kernel(const __grid_constant__ CUtensorMap xmap,
		const uint8_t* __restrict__ wp, void* __restrict__ out, int M, int N, int K, int KT, int S, int NS, int al) {
	extern __shared__ uint8_t smem_raw[];
	if (!(al & 48)) asm volatile("griddepcontrol.launch_dependents;");
	const int LDO = (al >> 8) ? (al >> 8) : N;
	constexpr int SB = (8192 * NWG + 128 * TN) * KS;
	constexpr int RB = 256 * TN * NWG;
	constexpr int NT = NWG * 128;
	__shared__ __align__(8) uint64_t bars[33];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
	const uint32_t sbase = (sraw + 1023) & ~1023u;
	uint8_t* sgen = smem_raw + (sbase - sraw);
	const uint32_t fullb = (uint32_t)__cvta_generic_to_shared(&bars[0]);
	const uint32_t emptyb = fullb + 8 * 16;
	const uint32_t redb = fullb + 8 * 32;
	const int tid = threadIdx.x, warp = tid >> 5;
	const int rb = blockIdx.x / S, sp = blockIdx.x - rb * S;
	const int k0 = (sp * KT) / S, k1 = ((sp + 1) * KT) / S;
	const int nk = k1 - k0;
	const int KX = K / 64;
	uint64_t pol = 0;
	auto issue_w = [&](int i, int s) {
		const uint32_t st = sbase + s * SB;
		mbar_expect_tx(fullb + 8 * s, SB);
#pragma unroll
		for (int h = 0; h < NWG; h++)
			bulk_g2s(st + h * 8192 * KS, wp + ((size_t)(rb * NWG + h) * KT + k0 + i) * (8192 * KS), 8192 * KS, fullb + 8 * s, pol);
  };
	auto issue_x = [&](int i, int s) {
		tma3d(sbase + s * SB + 8192 * KS * NWG, &xmap, 0, 0, ((k0 + i) * KS) % KX, fullb + 8 * s);
  };
	auto issue = [&](int i, int s) { issue_w(i, s); issue_x(i, s); };
	const int npre = nk < NS ? nk : NS;
	if (tid == NT) {
		asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
		for (int s = 0; s < NS; s++) { mbar_init(fullb + 8 * s, 1); mbar_init(emptyb + 8 * s, 4 * NWG); }
		mbar_init(redb, 1);
		if (S > 1 && !RS && sp == 0) mbar_expect_tx(redb, (S - 1) * RB);
		if (S > 1 && RS) {
			const int U = 16 * TN * NWG, CU = (U + S - 1) / S;
			const int cnt = min(U, (sp + 1) * CU) - sp * CU;
			mbar_expect_tx(redb, S * cnt * 16);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		if (al & 8) {
			for (int i = 0; i < npre; i++) issue(i, i);
		} else {
		for (int i = 0; i < npre; i++) issue_w(i, i);
		asm volatile("griddepcontrol.wait;" ::: "memory");
		for (int i = 0; i < npre; i++) issue_x(i, i);
		}
	}
	__syncthreads();
	if (S > 1 && !(al & 1)) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (warp == 4 * NWG) {
		if (tid == NT) {
			int s = 0, use = 1;
			for (int i = npre; i < nk; i++) {
				mbar_wait(emptyb + 8 * s, (use - 1) & 1);
				issue(i, s);
				if (++s == NS) { s = 0; use++; }
			}
		}
		return;
	}
	const int lane = tid & 31, g = lane >> 2, q = lane & 3, hh = tid >> 7, wq = warp & 3;
	constexpr int NA = TN <= 32 ? 4 : (TN == 64 ? 2 : 1);
	float ax[NA][TN / 2];
#pragma unroll
	for (int a = 0; a < NA; a++)
#pragma unroll
		for (int i = 0; i < TN / 2; i++) ax[a][i] = 0.f;
	{
		int s = 0, use = 0, ps = 0;
		for (int i = 0; i < nk; i++) {
			mbar_wait(fullb + 8 * s, use & 1);
			const uint32_t st = sbase + s * SB;
			wg_fence();
#pragma unroll
			for (int ks = 0; ks < KS; ks++) {
				const uint64_t da = make_desc(st + hh * 8192 * KS + ks * 8192);
				const uint64_t db = make_desc(st + 8192 * KS * NWG + ks * TN * 128);
#pragma unroll
				for (int j = 0; j < 4; j++) WG<TN>::mma(ax[(ks * 4 + j) % NA], da + 2 * j, db + 2 * j);
			}
			wg_commit();
			if (i > 0) { wg_wait<1>(); if (lane == 0) mbar_arrive(emptyb + 8 * ps); }
			ps = s;
			if (++s == NS) { s = 0; use++; }
		}
		wg_wait<0>();
	}
	if (!(al & 8)) asm volatile("griddepcontrol.wait;" ::: "memory");
	if (al & 16) asm volatile("griddepcontrol.launch_dependents;");
	if (al & 2) return;
	float acc[TN / 2];
#pragma unroll
	for (int i = 0; i < TN / 2; i++) {
		float v = ax[0][i];
#pragma unroll
		for (int a = 1; a < NA; a++) v += ax[a][i];
		acc[i] = v;
	}
	if (S > 1 && RS) {
		constexpr int U = 16 * TN * NWG;
		const int CU = (U + S - 1) / S;
		if (al & 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		else asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		const uint32_t recv = (al & 1) ? sbase : sbase + NS * SB;
#pragma unroll
		for (int j = 0; j < TN / 8; j++) {
			const int u = j * NT + tid;
			const int pp = u / CU, off = u - pp * CU;
			st_async4(mapa(recv + (sp * CU + off) * 16, pp), make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]), mapa(redb, pp));
		}
		mbar_wait(redb, 0);
		const float4* rv = (const float4*)(sgen + ((al & 1) ? 0 : NS * SB));
		const int u0 = sp * CU, u1 = min(U, u0 + CU);
		for (int u = u0 + tid; u < u1; u += NT) {
			float4 v = rv[u - u0];
			for (int r = 1; r < S; r++) {
				const float4 w = rv[r * CU + u - u0];
				v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
			}
			const int j = u / NT, t2 = u - j * NT, l2 = t2 & 127;
			const int row = (rb * NWG + (t2 >> 7)) * 64 + (l2 >> 5) * 16 + ((l2 & 31) >> 2);
			const int tok = 8 * j + 2 * (l2 & 3);
			const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
			for (int e = 0; e < 4; e++) {
				const int tk = tok + (e & 1), rw = row + (e >> 1) * 8;
				if (tk < M) {
					if (F32) ((float*)out)[(size_t)tk * LDO + rw] = vv[e];
					else ((__nv_bfloat16*)out)[(size_t)tk * LDO + rw] = __float2bfloat16_rn(vv[e]);
				}
			}
		}
		return;
	}
	if (S > 1) {
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		const uint32_t slots = sbase + NS * SB;
		if (sp != 0) {
			const uint32_t rem = mapa(slots + (sp - 1) * RB, 0);
			const uint32_t rbar = mapa(redb, 0);
#pragma unroll
			for (int j = 0; j < TN / 8; j++)
				st_async4(rem + (j * NT + tid) * 16, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]), rbar);
			return;
		}
		mbar_wait(redb, 0);
		const float* sl = (const float*)(sgen + NS * SB);
		for (int r = 0; r < S - 1; r++) {
#pragma unroll
			for (int j = 0; j < TN / 8; j++) {
				const float4 v = *(const float4*)(sl + r * (RB / 4) + (j * NT + tid) * 4);
				acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
			}
		}
	}
	const int r0 = (rb * NWG + hh) * 64 + wq * 16 + g;
#pragma unroll
	for (int j = 0; j < TN / 8; j++) {
		const int tk = 8 * j + 2 * q;
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int tok = tk + (e & 1), row = r0 + (e >> 1) * 8;
			if (tok < M) {
				if (F32) ((float*)out)[(size_t)tok * LDO + row] = acc[4 * j + e];
				else ((__nv_bfloat16*)out)[(size_t)tok * LDO + row] = __float2bfloat16_rn(acc[4 * j + e]);
			}
		}
	}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

template <int TN, int KS, bool F32, bool RS, int NWG>
static void launch_t(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, int N, int Kp, int S, int NS, int al) {
	const int M = x.size(0), K = x.size(1);
	CUtensorMap map;
	cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
	cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
	cuuint32_t box[3] = {64, (cuuint32_t)TN, (cuuint32_t)KS};
	cuuint32_t es[3] = {1, 1, 1};
	CUresult r = g_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
												CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
												CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
	const int KT = Kp / (64 * KS);
	const int red = S > 1 ? (RS ? 16 * S * ((16 * TN * NWG + S - 1) / S) : 256 * TN * NWG * (S - 1)) : 0;
	const int smem = ((al & 1) ? std::max(NS * (8192 * NWG + 128 * TN) * KS, red) : NS * (8192 * NWG + 128 * TN) * KS + red) + 1024;
	TORCH_CHECK(!(al & 1) || RS, "alias needs RS");
	TORCH_CHECK(smem <= 226 * 1024 && NS <= 16 && NS >= 2 && S <= 16, "ck2: bad config");
	auto kern = ck2_kernel<TN, KS, F32, RS, NWG>;
	static bool attr = false;
	if (!attr) {
		cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 226 * 1024);
		cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		attr = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((N / (64 * NWG)) * S);
	cfg.blockDim = dim3(NWG * 128 + 32);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[2];
	at[0].id = cudaLaunchAttributeClusterDimension;
	at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
	at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = (al & 4) ? 2 : 1;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, map, (const uint8_t*)wp.data_ptr(), out.data_ptr(), M, N, K, KT, S, NS, (al & 3) | (al & 48) | (al & ~0xFF) | ((al & 4) ? 0 : 8));
	TORCH_CHECK(e == cudaSuccess, "ck2 launch: ", cudaGetErrorString(e));
}

void ck_init() {
	if (!g_encode) {
		void* fn = nullptr;
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
		TORCH_CHECK(fn != nullptr, "no cuTensorMapEncodeTiled");
		g_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
	}
}

void ck(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t N, int64_t Kp, int64_t TN, int64_t KS, int64_t S, int64_t NS, int64_t rs, int64_t nwg, int64_t al) {
	const bool f32 = out.scalar_type() == torch::kFloat32;
#define L2(tn, ks, f, r, w) if (TN == tn && KS == ks && f32 == f && (rs != 0) == r && nwg == w) { launch_t<tn, ks, f, r, w>(x, wp, out, N, Kp, S, NS, (int)al); return; }
#define L(tn, ks) L2(tn, ks, true, true, 1) L2(tn, ks, true, false, 1) L2(tn, ks, false, true, 1) L2(tn, ks, false, false, 1)
#define LW(tn, ks) L2(tn, ks, true, true, 2) L2(tn, ks, false, true, 2)
	L(8, 1) L(8, 2) L(8, 4) L(16, 1) L(16, 2) L(16, 4) L(32, 1) L(32, 2) L(32, 4) L(64, 1) L(64, 2) L(128, 1) L(128, 2) L(256, 1)
	LW(32, 1) LW(32, 2) LW(64, 1) LW(64, 2) LW(128, 1) LW(128, 2) LW(256, 1)
#undef L
#undef LW
#undef L2
	TORCH_CHECK(false, "ck: unsupported TN/KS");
}
'''
_BCPP_SRC = ("void ck_init();\nvoid ck(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t N, int64_t Kp, int64_t TN,"
 " int64_t KS, int64_t S, int64_t NS, int64_t rs, int64_t nwg, int64_t al);")
_B_ext = None
def _B_build():
 global _B_ext
 if _B_ext is None:
  src = _BCUDA_SRC.replace("@@WGMMA@@", "".join(_B_wgmma_fn(t) for t in _BTNS))
  d = os.path.join(os.path.expanduser("~"), ".cache", "okc_bf16_ck3_pg1_ld")
  os.makedirs(d, exist_ok=True)
  _B_ext = load_inline("okc_dl_bf_pg1_ld", _BCPP_SRC, cuda_sources=src, functions=["ck_init", "ck"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   build_directory=d, verbose=False)
  _B_ext.ck_init()
 return _B_ext
def _Bpack(w):
 n, k = w.shape
 v = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(64, device=w.device)[:, None]
 cc = torch.arange(8, device=w.device)[None, :] ^ (r & 7)
 return v[:, :, r, cc, :].contiguous()
def _B_smem_ns(tn, ks, s, ctas_per_sm, rs=1, nwg=1, al=0):
 red = 0 if (s == 1 or al) else (16 * s * ((16 * tn * nwg + s - 1) // s) if rs else 256 * tn * nwg * (s - 1))
 budget = (228 * 1024) // ctas_per_sm - 1024 - 1024 - red
 return min(16, budget // ((8192 * nwg + 128 * tn) * ks))
_BCFG = {
 ("qkv_gate", 8): (2, 3, 2, 0, 1, 0), ("qkv_gate", 16): (2, 3, 2, 0, 1, 0), ("qkv_gate", 32): (2, 3, 2, 0, 1, 0),
 ("qkv_gate", 128): (2, 3, 1, 1, 1, 0),
 ("o", 8): (2, 1, 2, 1, 1, 0), ("o", 16): (2, 1, 2, 1, 1, 0), ("o", 32): (2, 1, 2, 1, 1, 0),
 ("pooler", 8): (2, 2, 2, 0, 1, 0), ("pooler", 16): (2, 2, 2, 0, 1, 0), ("pooler", 32): (2, 2, 1, 0, 1, 0),
 ("pooler", 64): (2, 2, 1, 0, 1, 0), ("pooler", 128): (2, 2, 1, 0, 1, 0),
 ("unpooler_s", 8): (2, 4, 2, 1, 1, 0), ("unpooler", 16): (2, 1, 1, 1, 1, 0), ("unpooler", 32): (2, 1, 1, 1, 1, 0),
 ("router", 8): (2, 16, 1, 1, 1, 0), ("router", 16): (2, 16, 2, 1, 1, 0), ("router", 32): (4, 16, 1, 1, 1, 0),
 ("router", 64): (2, 16, 1, 1, 1, 0), ("router", 128): (2, 16, 1, 1, 1, 0),
 ("pool_router", 16): (2, 3, 2, 0, 1, 0), ("pool_router", 32): (2, 2, 2, 0, 1, 0),
 }
def _B_cfg(layer, m, n, k):
 if m > 256:
  return None
 tn = next(t for t in _BTNS if t >= m)
 key = (layer if (layer != "unpooler" or n > 1024) else "unpooler_s", tn)
 if key not in _BCFG or (tn == 128 and m <= 112 and layer != "router"):
  return None
 ks, S, cps, rs, nw, al = _BCFG[key]
 return tn, ks, S, _B_smem_ns(tn, ks, S, cps, rs, nw, al), rs, nw, al
def _Bprepare(weights: _BWeights):
 _B_build()
 r = weights["router"].float()
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 st = {name: w.contiguous() for name, w in weights.items() if name != "router"}
 for name in ("qkv_gate", "o", "pooler", "unpooler"):
  st["p_" + name] = _Bpack(st[name])
 st["p_router"] = _Bpack(torch.cat([hi, lo], 1).contiguous())
 st["p_pool_router"] = _Bpack(torch.cat([st["pooler"], hi, lo], 0).contiguous())
 st["router_hilo_t"] = torch.cat([hi, lo], 0).t().contiguous()
 for name in ("pooler", "unpooler"):
  st["t_" + name] = st[name].t().contiguous()
 return st
def _Bkernel_fn(data: _BInputs, st) -> torch.Tensor:
 x = data["x"]
 c = data["config"]
 layer, n = c["layer"], c["n"]
 m, k = x.shape
 cfg = _B_cfg(layer, m, n, k)
 if cfg is not None and x.is_contiguous() and n % (64 * cfg[5]) == 0 and k % 256 == 0:
  tn, ks, S, ns, rs, nw, al = cfg
  kp = 2 * k if layer == "router" else k
  out = torch.empty((m, n), dtype=torch.float32 if layer in ("router", "pool_router") else torch.bfloat16, device=x.device)
  _B_ext.ck(x, st["p_" + layer], out, n, kp, tn, ks, S, ns, rs, nw, al | (4 if (_PDL_MASK & _PDL_BIT.get(layer, 0)) else 0) | _PG_TRIG.get(_PDL_BIT.get(layer, 0), 0))
  return out
 if layer == "router":
  o = torch.mm(x, st["router_hilo_t"], out_dtype=torch.float32)
  return o[:, :256] + o[:, 256:]
 if ("t_" + layer) in st and n == st[layer].shape[0] and (112 < m <= 128 or m > 224):
  return torch.mm(x, st["t_" + layer])
 return F.linear(x, st[layer][:n])
BF_MAX_T = int(os.environ.get("DL_BF_MAX_T", "32"))
_PDL_MASK = 30
_PDL_BIT = {"qkv_gate": 1, "o": 2, "pooler": 4, "router": 8, "unpooler": 16, "pool_router": 4}
_PG_TRIG = {}
_PG_MOE = 7
_PG_UNPS = 1
def _bf(x, layer, n, st):
 m, k = x.shape
 return _Bkernel_fn({"x": x.contiguous(), "config": {"m": m, "n": n, "k": k, "layer": layer}}, st)
_UNP = 1
_UNPC = (2, 8, 2, 1)
def _param(w):
 return torch.nn.Parameter(w.contiguous(), requires_grad=False)
def _norm(cls, w, size, eps, **kw):
 norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
 if w is not None:
  norm.weight = _param(w)
  norm.precompute_effective_weight()
 return norm
def _residual(w):
 gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
 gate.gate = _param(w)
 gate.precompute_coefficients()
 return gate
_DLLT_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

using Config = std::array<int64_t, 9>;

Config config_of(const cublasLtMatmulAlgo_t& a) {
	Config c{};
	for (int i = 0; i < 9; ++i) {
		size_t written = 0;
		if (i >= 7) {
			uint16_t value = 0;
			cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
																					&value, sizeof(value), &written);
			c[i] = value;
		} else {
			uint32_t value = 0;
			cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i,
																					&value, sizeof(value), &written);
			c[i] = value;
		}
	}
	return c;
}

bool set_config(cublasLtMatmulAlgo_t& a, int attr, int value) {
	if (attr >= 7) {
		uint16_t v = value;
		return cublasLtMatmulAlgoConfigSetAttribute(&a,
			(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
	}
	uint32_t v = value;
	return cublasLtMatmulAlgoConfigSetAttribute(&a,
		(cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) == CUBLAS_STATUS_SUCCESS;
}

std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
	size_t bytes = 0;
	cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
	if (!bytes) return {0};
	std::vector<uint32_t> values(bytes / sizeof(uint32_t));
	if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, values.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS)
		return {0};
	return values;
}

uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
	uint32_t v = 0;
	size_t written = 0;
	cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &written);
	return v;
}

struct DlLtContext {
	cublasLtHandle_t handle = nullptr;
	torch::Tensor workspace;
	explicit DlLtContext(torch::Tensor ws) : workspace(ws) {
		c10::cuda::CUDAGuard guard(ws.device());
		LT_OK(cublasLtCreate(&handle));
	}
	~DlLtContext() { if (handle) cublasLtDestroy(handle); }
	void release() { workspace = torch::Tensor(); }
};

struct DlLtPlan {
	std::shared_ptr<DlLtContext> context;
	cublasLtMatmulDesc_t operation = nullptr;
	cublasLtMatrixLayout_t a_layout = nullptr, b_layout = nullptr, d_layout = nullptr;
	torch::Tensor weight, bias;
	int m, n, k, layout, epilogue, f32out;
	cudaDataType_t dt;
	std::vector<cublasLtMatmulAlgo_t> algorithms;
	std::vector<size_t> workspaces;
	std::set<Config> seen;
	std::vector<std::vector<int64_t>> diagnostics;
	int checked = 0, heuristic_count = 0, id_count = 0;

	DlLtPlan(std::shared_ptr<DlLtContext> ctx, torch::Tensor w, int rows, int cols,
				 int inner, int variant, int epi, int f32, int ldd)
			: context(ctx), weight(w), m(rows), n(cols), k(inner), layout(variant), epilogue(epi), f32out(f32) {
		dt = f32 ? CUDA_R_32F : CUDA_R_16BF;
		c10::cuda::CUDAGuard guard(w.device());
		LT_OK(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
		int8_t fast = 0;
		LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
		bool is_row = layout % 2;
		bool is_packed = layout >= 2;
		cublasOperation_t trans_a = !is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
		cublasOperation_t trans_b = is_row && !is_packed ? CUBLAS_OP_T : CUBLAS_OP_N;
		LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
		LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
		if (is_row) {
			LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, m, k, k));
			LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, is_packed ? k : n,
																			is_packed ? n : k, is_packed ? n : k));
			LT_OK(cublasLtMatrixLayoutCreate(&d_layout, dt, m, n, ldd > 0 ? ldd : n));
			cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
			for (auto d : {a_layout, b_layout, d_layout})
				LT_OK(cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
		} else {
			LT_OK(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, is_packed ? n : k,
																			is_packed ? k : n, is_packed ? n : k));
			LT_OK(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k));
			LT_OK(cublasLtMatrixLayoutCreate(&d_layout, dt, n, m, ldd > 0 ? ldd : n));
		}
		cublasLtEpilogue_t e = epi ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
		LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
		if (epi) {
			bias = torch::zeros({std::max(m, n)}, w.options());
			void* ptr = bias.data_ptr();
			LT_OK(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &ptr, sizeof(ptr)));
		}
	}

	~DlLtPlan() {
		if (operation) cublasLtMatmulDescDestroy(operation);
		if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
		if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
		if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
	}

	bool add(const cublasLtMatmulAlgo_t& algo) {
		Config c = config_of(algo);
		if (seen.count(c)) return false;
		seen.insert(c);
		++checked;
		if (diagnostics.size() < 32) {
			uint64_t flags = 0;
			size_t written = 0;
			int status = cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
				&flags, sizeof(flags), &written);
			std::vector<int64_t> row(c.begin(), c.end());
			row.push_back(flags);
			row.push_back(status);
			diagnostics.push_back(row);
		}
		if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
			return false;
		if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
		uint64_t flags = 0;
		size_t written = 0;
		if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
																				 &flags, sizeof(flags), &written) != CUBLAS_STATUS_SUCCESS) return false;
		if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
			return false;
		if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
			return false;
		cublasLtMatmulHeuristicResult_t result{};
		if (cublasLtMatmulAlgoCheck(context->handle, operation, a_layout, b_layout,
															 d_layout, d_layout, &algo, &result) != CUBLAS_STATUS_SUCCESS) return false;
		if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > size_t(context->workspace.numel())) return false;
		algorithms.push_back(algo);
		workspaces.push_back(result.workspaceSize);
		return true;
	}

	int restore(std::vector<int64_t> values) {
		TORCH_CHECK(values.size() == 9, "expected nine cuBLASLt configuration fields");
		cublasLtMatmulAlgo_t algo{};
		if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
				CUDA_R_16BF, CUDA_R_16BF, dt, dt, values[0], &algo) != CUBLAS_STATUS_SUCCESS) return -1;
		for (int i = 1; i < 9; ++i) {
			if (!set_config(algo, i, values[i]) && values[i] != 0) return -1;
		}
		if (!add(algo)) return -1;
		return algorithms.size() - 1;
	}

	void enumerate(bool exhaustive) {
		c10::cuda::CUDAGuard guard(weight.device());
		cublasLtMatmulPreference_t pref;
		LT_OK(cublasLtMatmulPreferenceCreate(&pref));
		uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
		LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
																						 &reduction, sizeof(reduction)));
		for (size_t ws : {size_t(0), size_t(4 << 20), size_t(32 << 20), size_t(128 << 20)}) {
			ws = std::min(ws, size_t(context->workspace.numel()));
			LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
			std::vector<cublasLtMatmulHeuristicResult_t> result(256);
			int count = 0;
			auto rc = cublasLtMatmulAlgoGetHeuristic(context->handle, operation, a_layout, b_layout,
																							 d_layout, d_layout, pref, 256, result.data(), &count);
			if (rc != CUBLAS_STATUS_SUCCESS) continue;
			heuristic_count += count;
			for (int i = 0; i < count; ++i) if (result[i].state == CUBLAS_STATUS_SUCCESS) add(result[i].algo);
		}
		cublasLtMatmulPreferenceDestroy(pref);
		if (!exhaustive) return;
		std::array<int, 256> ids{};
		LT_OK(cublasLtMatmulAlgoGetIds(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
			CUDA_R_16BF, CUDA_R_16BF, dt, dt, ids.size(), ids.data(), &id_count));
		for (int i = 0; i < id_count; ++i) {
			cublasLtMatmulAlgo_t a{};
			if (cublasLtMatmulAlgoInit(context->handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
					CUDA_R_16BF, CUDA_R_16BF, dt, dt, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
			auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
			auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
			for (auto tile : tiles) for (auto stage : stages) {
				auto b = a;
				if (!set_config(b, 1, tile) || !set_config(b, 6, stage)) continue;
				add(b);
				if (tiles.size() > 100) {
					for (int cluster : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
						auto s = b;
						if (set_config(s, 8, cluster)) add(s);
					}
				}
			}
		}
	}

	void expand(std::vector<int> indices) {
		for (int index : indices) {
			auto a = algorithms.at(index);
			if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
					(cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
				for (int split : {2, 3, 4, 6, 8, 12, 16}) {
					auto b = a;
					if (set_config(b, 2, split) && set_config(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
				}
			}
			auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
			for (auto stage : stages) {
				auto b = a;
				if (set_config(b, 6, stage)) add(b);
			}
			for (int swizzle = 0; swizzle <= int(cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT)); ++swizzle) {
				for (int custom = 0; custom <= int(cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX)); ++custom) {
					for (int cluster : {0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
						auto b = a;
						if (set_config(b, 4, swizzle) && set_config(b, 5, custom) && set_config(b, 8, cluster)) add(b);
					}
				}
			}
		}
	}

	std::vector<std::vector<int64_t>> metadata() const {
		std::vector<std::vector<int64_t>> result;
		for (size_t i = 0; i < algorithms.size(); ++i) {
			Config c = config_of(algorithms[i]);
			std::vector<int64_t> row(c.begin(), c.end());
			row.push_back(workspaces[i]);
			result.push_back(row);
		}
		return result;
	}

	int run_with(torch::Tensor x, torch::Tensor out, int index, torch::Tensor w, torch::Tensor ws) {
		TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.numel() == (int64_t)n * k, "run_with: weight");
		TORCH_CHECK(ws.is_cuda() && (size_t)ws.numel() >= workspaces.at(index), "run_with: workspace");
		TORCH_CHECK(x.size(0) == m && x.size(1) == k && out.size(0) == m && out.size(1) >= n, "run_with: shape");
		const float alpha = 1.0f, beta = 0.0f;
		const void* a = layout % 2 ? x.data_ptr() : w.data_ptr();
		const void* b = layout % 2 ? w.data_ptr() : x.data_ptr();
		return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
			&beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
			ws.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
	}
	void release() { weight = torch::Tensor(); }
	int run(torch::Tensor x, torch::Tensor out, int index) {
		const float alpha = 1.0f, beta = 0.0f;
		const void* a = layout % 2 ? x.data_ptr() : weight.data_ptr();
		const void* b = layout % 2 ? weight.data_ptr() : x.data_ptr();
		return int(cublasLtMatmul(context->handle, operation, &alpha, a, a_layout, b, b_layout,
			&beta, out.data_ptr(), d_layout, out.data_ptr(), d_layout, &algorithms.at(index),
			context->workspace.data_ptr(), workspaces.at(index), at::cuda::getCurrentCUDAStream(x.get_device())));
	}
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
	m.def("version", []() { return cublasLtGetVersion(); });
	pybind11::class_<DlLtContext, std::shared_ptr<DlLtContext>>(m, "Context")
		.def(pybind11::init<torch::Tensor>()).def("release", &DlLtContext::release);
	pybind11::class_<DlLtPlan, std::shared_ptr<DlLtPlan>>(m, "Plan")
		.def(pybind11::init<std::shared_ptr<DlLtContext>, torch::Tensor, int, int, int, int, int, int, int>())
		.def("enumerate", &DlLtPlan::enumerate).def("expand", &DlLtPlan::expand)
		.def("metadata", &DlLtPlan::metadata).def("restore", &DlLtPlan::restore).def("run", &DlLtPlan::run).def("run_with", &DlLtPlan::run_with).def("release", &DlLtPlan::release)
		.def_readonly("checked", &DlLtPlan::checked).def_readonly("heuristic_count", &DlLtPlan::heuristic_count)
		.def_readonly("diagnostics", &DlLtPlan::diagnostics)
		.def_readonly("id_count", &DlLtPlan::id_count);
}
'''
_DLLT = []
def _dllt():
 if not _DLLT:
  _DLLT.append(load_inline(name="okc_dl_lt_dlbfa3", cpp_sources=_DLLT_SRC, with_cuda=True, extra_cflags=["-O3", "-std=c++20"],
   extra_ldflags=["-l:libcublasLt.so.13"], verbose=False))
 return _DLLT[0]
_DLLT_TAB = {(128, 'qkv_gate'): (1, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (192, 'qkv_gate'): (3, [66, 15, 1, 0, 0, 0, 35, 0, 2]), (256, 'qkv_gate'): (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (192, 'o'): (3, [66, 33, 1, 0, 0, 5, 35, 0, 5]), (256, 'o'): (1, [66, 20, 1, 0, 0, 6, 35, 0, 2]), (128, 'pool_router'): (0, [66, 134, 1, 0, 0, 0, 35, 0, 4]), (192, 'pool_router'): (1, [66, 183, 1, 0, 0, 0, 35, 0, 2]), (256, 'pool_router'): (1, [66, 125, 1, 0, 0, 0, 35, 0, 2]), (128, 'unpooler'): (2, [66, 18, 1, 0, 0, 4, 35, 0, 2]), (256, 'unpooler'): (3, [66, 20, 1, 0, 0, 4, 35, 0, 2])}
_DLLT_VERSION = 130101
def _dllt_prepare(ws_src):
 st = {"w": {}, "plans": {}}
 dev = ws_src["qkv_gate"].device
 if tuple(torch.cuda.get_device_capability(dev)) != (9, 0):
  return st
 ext = _dllt()
 if ext.version() != _DLLT_VERSION:
  return st
 st["ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
 ctx = ext.Context(st["ws"])
 st["_ctx"] = ctx
 g = torch.Generator(device=dev); g.manual_seed(1234)
 for (m, layer), (lay, cfg) in _DLLT_TAB.items():
  w = ws_src[layer]
  n, k = w.shape
  wkey = layer + ("_t" if lay >= 2 else "")
  if wkey not in st["w"]:
   st["w"][wkey] = w.t().contiguous() if lay >= 2 else w.contiguous()
  f32 = 1 if layer == "pool_router" else 0
  p = ext.Plan(ctx, st["w"][wkey], m, n, k, lay, 0, f32, 0)
  i = p.restore(list(cfg))
  if i < 0 or list(p.metadata()[i][:9]) != list(cfg) or p.metadata()[i][9] > (32 << 20):
   continue
  x = torch.randn((m, k), device=dev, generator=g).to(torch.bfloat16)
  out = torch.empty((m, n), device=dev, dtype=torch.float32 if f32 else torch.bfloat16)
  if p.run_with(x, out, i, st["w"][wkey], st["ws"]) != 0:
   continue
  ref = x.float() @ w.float().t()
  if not bool(torch.isfinite(out).all()) or ((out.float() - ref).norm() / ref.norm()).item() > 1e-2:
   continue
  p.release()
  st["plans"][(m, layer)] = (p, i, wkey)
 torch.cuda.synchronize(dev)
 ctx.release()
 return st
def _lt(x, layer, n, st, f32=False):
 e = st["plans"].get((x.shape[0], layer))
 if e is None or not x.is_contiguous() or x.data_ptr() % 16:
  return None
 p, i, wkey = e
 out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.float32 if f32 else torch.bfloat16)
 rc = p.run_with(x, out, i, st["w"][wkey], st["ws"])
 if rc:
  raise RuntimeError(f"cuBLASLt launch failed: {rc}")
 return out
def prepare(weights):
 device = weights["qkv_gate"].device
 router = weights["router"]
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)
 inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
 freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
 pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
 next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
 post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
  post_norm_gain_center_type="one", residual_id=1)
 post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
  is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
 state = {
  "qkv_gate": weights["qkv_gate"].contiguous(),
  "o": weights["o"].contiguous(),
  "pooler": weights["pooler"].contiguous(),
  "unpooler": weights["unpooler"].contiguous(),
  "unpooler_slice": weights["unpooler"][:UNPOOL_SLICE].contiguous(),
  "router": router.contiguous(),
  "router_hi_t": hi.t().contiguous(),
  "router_lo_t": lo.t().contiguous(),
  "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
  router_output_multiplier=0.1767766952966369,
  router_score_division_eps=1e-15),
  "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous(),
  "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
  "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
  "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
  "pre_expert_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
  "post_expert_w": (1.0 + weights["post_expert_norm"].float()).contiguous(),
  "sib": _sib_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"], "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"], "post_norm_w": weights["post_expert_norm"]}),
  "side_stream": torch.cuda.Stream(device),
  "bf2": _Bprepare({k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}),
  "router_bias": weights["router_bias"].float().contiguous(),
  "pool_router": torch.cat([weights["pooler"], hi, lo], 0).contiguous(),
  "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn),
  }
 state["lt"] = _dllt_prepare({"qkv_gate": state["qkv_gate"], "o": state["o"], "unpooler": state["unpooler"], "pool_router": state["pool_router"]})
 del freqs
 rk()
 torch.cuda.synchronize()
 return state
_BND_CS_TAB = ((32, 4), (10**9, None))
_BND_MODS = {}
def _bnd_mod(h, nt, pf, cs, pdl):
 key = (h, nt, pf, cs, pdl)
 m = _BND_MODS.get(key)
 if m is None:
  from sglang.kernels.jit.utils import load_jit, make_cpp_args
  args = make_cpp_args(h, nt, bool(pdl), pf, cs)
  m = load_jit("muse_spark_v12_norm_residual", *args, cuda_files=["muse_spark_v12/norm_residual.cuh"],
   cuda_wrappers=[("run_std", f"MuseSparkNormResidual<{args}, false, false>::run"),
   ("run_std_router", f"MuseSparkNormResidual<{args}, false, true>::run"),
   ("run_scale", f"MuseSparkNormResidual<{args}, true, false>::run"),
   ("run_scale_router", f"MuseSparkNormResidual<{args}, true, true>::run")])
  _BND_MODS[key] = m
 return m
def _bnd(mod, stream, branch, router, pdl=True):
 if not pdl:
  return _bnd_np(mod, stream, branch, router)
 return _bnd_pdl(mod, stream, branch, router)
def _bnd_np(mod, stream, branch, router):
 from sglang.kernels.ops.muse_spark_v12 import norm_residual as _nr
 mod._ensure_cached_weights(torch.bfloat16)
 m, h = branch.shape
 cs = next((c for lim, c in _BND_CS_TAB if m <= lim), None)
 cs = 1 if cs is None else cs
 nt, pf = _nr._cluster_launch_config(h, m, cs)
 branch = branch.contiguous()
 output = torch.empty_like(branch)
 new_stream = torch.empty_like(stream)
 router_out = torch.empty_like(stream) if router else None
 post_is_scale = mod._post_norm_is_input_scale
 fn = getattr(_bnd_mod(h, nt, pf, cs, False), ("run_scale" if post_is_scale else "run_std") + ("_router" if router else ""))
 fn(branch, stream, output, new_stream, router_out,
  mod._cc_post_weight if mod._post_norm.has_weight else None,
  mod._cc_pre_weight if mod._pre_norm.has_weight else None,
  mod._cc_alpha if mod._use_residual_gate else None,
  mod._cc_beta if mod._use_residual_gate else None,
  float(mod._post_norm.eps), float(mod._pre_norm.eps), False)
 return output, new_stream, router_out
def _bnd_pdl(mod, stream, branch, router):
 from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual as _fnr
 mod._ensure_cached_weights(torch.bfloat16)
 m = branch.shape[0]
 cs = next((c for lim, c in _BND_CS_TAB if m <= lim), None)
 return _fnr(branch.contiguous(), stream, mod._post_norm.eps, mod._pre_norm.eps,
  post_norm_is_input_scale=mod._post_norm_is_input_scale,
  post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,
  pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,
  alpha=mod._cc_alpha if mod._use_residual_gate else None,
  beta=mod._cc_beta if mod._use_residual_gate else None,
  want_router=router, pre_norm_bf16=False, launch_config=None, cluster_size=cs)
_PG_DEF = {"attn_s": [[1 << 30, 3]], "attn_f": [[1, 3], [8, 7], [1 << 30, 3]], "mask": [[1 << 30, 30]], "unps": [[1 << 30, 1]],
 "trig_qkv": [[1 << 30, 0]], "trig_o": [[1 << 30, 0]], "trig_pool": [[1 << 30, 0]], "trig_unp": [[1 << 30, 0]],
 "bnd1": [[1 << 30, 1]], "bnd2": [[1 << 30, 1]], "rk": [[1 << 30, 3]], "moe": [[1 << 30, 7]]}
_PG = dict(_PG_DEF)
_PG.update({"attn_s": [[16, 7], [1073741824, 3]], "trig_pool": [[8, 0], [32, 16], [1073741824, 0]], "trig_o": [[16, 0], [32, 16], [1073741824, 0]], "trig_qkv": [[112, 0], [128, 16], [1073741824, 0]]})
_PG["moe"] = [[8, 7], [64, 15], [1 << 30, 7]]
def _pgv(key, t):
 tab = _PG[key]
 for lim, v in tab:
  if t <= lim:
   return v
 return tab[-1][1]
_FXB_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct BP { const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* nstream; float* router;
						const __nv_bfloat16* postw; const __nv_bfloat16* prew; const float* alpha; const float* beta;
						float post_eps, pre_eps; int gate_cw; };
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ uint4 ldcg_u4(const void* p) { return __ldcg(reinterpret_cast<const uint4*>(p)); }
template <int CS> __device__ __forceinline__ float xsum(float v) {
#pragma unroll
	for (int o = CS / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}
template <int CS, int NT, bool IS, bool RT, bool PW, bool GT, bool PRW, bool SPRE>
__global__ void __launch_bounds__(NT) fxb_kernel(const __grid_constant__ BP p) {
	constexpr int H = 8192, TOT = NT * CS, PK = H / (TOT * 8), NW = NT / 32;
	static_assert(H % (TOT * 8) == 0, "shape");
	unsigned rank = 0;
	if (CS > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
	const int row = blockIdx.x / CS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const size_t base = (size_t)row * H;
	__shared__ float ws[4][NW];
	__shared__ __align__(16) float part[CS > 1 ? CS : 1][4];
	__shared__ __align__(8) uint64_t bar;
	if (CS > 1) {
		if (tid == 0) {
			const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
			asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b));
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((CS - 1) * 16));
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		}
		asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	}
	float pw[PK][8], qw[PK][8], ga[PK][8], gb[PK][8], sv[PK][8];
	float ga1 = 1.f, gb1 = 1.f;
	if (GT && !p.gate_cw) { ga1 = p.alpha[0]; gb1 = p.beta[0]; }
#pragma unroll
	for (int k = 0; k < PK; ++k) {
		const int idx = rank * NT + tid + k * TOT;
		if (PW) { uint4 r = *reinterpret_cast<const uint4*>(p.postw + idx * 8); const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
			for (int i = 0; i < 8; ++i) pw[k][i] = __bfloat162float(h[i]); }
		if (PRW) { uint4 r = *reinterpret_cast<const uint4*>(p.prew + idx * 8); const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&r);
#pragma unroll
			for (int i = 0; i < 8; ++i) qw[k][i] = __bfloat162float(h[i]); }
#pragma unroll
		for (int i = 0; i < 8; ++i) { ga[k][i] = ga1; gb[k][i] = gb1; }
		if (GT && p.gate_cw) {
			const float4 a0 = *reinterpret_cast<const float4*>(p.alpha + idx * 8), a1 = *reinterpret_cast<const float4*>(p.alpha + idx * 8 + 4);
			const float4 b0 = *reinterpret_cast<const float4*>(p.beta + idx * 8), b1 = *reinterpret_cast<const float4*>(p.beta + idx * 8 + 4);
			ga[k][0] = a0.x; ga[k][1] = a0.y; ga[k][2] = a0.z; ga[k][3] = a0.w; ga[k][4] = a1.x; ga[k][5] = a1.y; ga[k][6] = a1.z; ga[k][7] = a1.w;
			gb[k][0] = b0.x; gb[k][1] = b0.y; gb[k][2] = b0.z; gb[k][3] = b0.w; gb[k][4] = b1.x; gb[k][5] = b1.y; gb[k][6] = b1.z; gb[k][7] = b1.w;
		}
		if (SPRE) {
			const float4 s0 = ldcg4(p.stream + base + idx * 8), s1 = ldcg4(p.stream + base + idx * 8 + 4);
			sv[k][0] = s0.x; sv[k][1] = s0.y; sv[k][2] = s0.z; sv[k][3] = s0.w; sv[k][4] = s1.x; sv[k][5] = s1.y; sv[k][6] = s1.z; sv[k][7] = s1.w;
		}
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float val[PK][8], res[PK][8];
	float bs = 0.f, rs = 0.f, cr = 0.f, sb = 0.f;
#pragma unroll
	for (int k = 0; k < PK; ++k) {
		const int idx = rank * NT + tid + k * TOT;
		if (!SPRE) {
			const float4 s0 = ldcg4(p.stream + base + idx * 8), s1 = ldcg4(p.stream + base + idx * 8 + 4);
			sv[k][0] = s0.x; sv[k][1] = s0.y; sv[k][2] = s0.z; sv[k][3] = s0.w; sv[k][4] = s1.x; sv[k][5] = s1.y; sv[k][6] = s1.z; sv[k][7] = s1.w;
		}
		const uint4 br = ldcg_u4(p.branch + base + idx * 8);
		const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&br);
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			float v = __bfloat162float(bh[i]);
			if (IS && PW) v = rbf(v * pw[k][i]);
			float mv = v;
			if (!IS && PW) mv *= pw[k][i];
			const float r = ga[k][i] * sv[k][i];
			const float s = gb[k][i] * mv;
			val[k][i] = v; res[k][i] = r;
			bs = fmaf(v, v, bs); rs = fmaf(r, r, rs); cr = fmaf(r, s, cr); sb = fmaf(s, s, sb);
		}
	}
  asm volatile("griddepcontrol.launch_dependents;");
	bs = wsum(bs); rs = wsum(rs); cr = wsum(cr); sb = wsum(sb);
	if (lane == 0) { ws[0][warp] = bs; ws[1][warp] = rs; ws[2][warp] = cr; ws[3][warp] = sb; }
	__syncthreads();
	bs = wsum(lane < NW ? ws[0][lane] : 0.f); rs = wsum(lane < NW ? ws[1][lane] : 0.f);
	cr = wsum(lane < NW ? ws[2][lane] : 0.f); sb = wsum(lane < NW ? ws[3][lane] : 0.f);
	if (CS > 1) {
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		if (tid < CS && tid != (int)rank) {
			uint32_t rd, rb;
			const uint32_t d = (uint32_t)__cvta_generic_to_shared(&part[rank][0]), b = (uint32_t)__cvta_generic_to_shared(&bar);
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(d), "r"(tid));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(b), "r"(tid));
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
									 :: "r"(rd), "f"(bs), "f"(rs), "f"(cr), "f"(sb), "r"(rb) : "memory");
		}
		{
			const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
			uint32_t ok = 0;
			while (!ok) asm volatile("{\n\t.reg .pred q;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n\tselp.b32 %0, 1, 0, q;\n\t}" : "=r"(ok) : "r"(b) : "memory");
		}
		const int slot = tid & (CS - 1);
		float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
		if (slot != (int)rank) { const float4 r = reinterpret_cast<const float4*>(part)[slot]; t0 = r.x; t1 = r.y; t2 = r.z; t3 = r.w; }
		bs += xsum<CS>(t0); rs += xsum<CS>(t1); cr += xsum<CS>(t2); sb += xsum<CS>(t3);
	}
	const float post_r = rsqrtf(bs * (1.f / H) + p.post_eps);
	const float pre_sum = fmaf(post_r, fmaf(post_r, sb, 2.0f * cr), rs);
	const float pre_r = rsqrtf(fmaxf(pre_sum, 0.f) * (1.f / H) + p.pre_eps);
#pragma unroll
	for (int k = 0; k < PK; ++k) {
		const int idx = rank * NT + tid + k * TOT;
		float ns[8], nz[8];
		uint4 ob; __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ob);
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			float nb = val[k][i] * post_r;
			if (!IS && PW) nb *= pw[k][i];
			nb = rbf(nb);
			ns[i] = fmaf(gb[k][i], nb, res[k][i]);
			float z = ns[i] * pre_r;
			if (PRW) z *= qw[k][i];
			nz[i] = z; oh[i] = __float2bfloat16_rn(z);
		}
		*reinterpret_cast<uint4*>(p.out + base + idx * 8) = ob;
		*reinterpret_cast<float4*>(p.nstream + base + idx * 8) = make_float4(ns[0], ns[1], ns[2], ns[3]);
		*reinterpret_cast<float4*>(p.nstream + base + idx * 8 + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
		if (RT) {
			*reinterpret_cast<float4*>(p.router + base + idx * 8) = make_float4(nz[0], nz[1], nz[2], nz[3]);
			*reinterpret_cast<float4*>(p.router + base + idx * 8 + 4) = make_float4(nz[4], nz[5], nz[6], nz[7]);
		}
	}
}
template <int CS, int NT, bool IS, bool RT, bool PW, bool GT, bool PRW, bool SPRE>
static void launch1(const BP& p, int M, bool pdl) {
	auto kern = fxb_kernel<CS, NT, IS, RT, PW, GT, PRW, SPRE>;
	static bool init = false;
	if (!init) { if (CS > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
	cudaLaunchConfig_t c = {};
	c.gridDim = dim3(M * CS); c.blockDim = dim3(NT); c.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute a[2]; int n = 0;
	if (CS > 1) { a[n].id = cudaLaunchAttributeClusterDimension; a[n].val.clusterDim.x = CS; a[n].val.clusterDim.y = 1; a[n].val.clusterDim.z = 1; ++n; }
	if (pdl) { a[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
	c.attrs = a; c.numAttrs = n;
	cudaError_t e = cudaLaunchKernelEx(&c, kern, p);
	TORCH_CHECK(e == cudaSuccess, "fxb launch: ", cudaGetErrorString(e));
}
template <int CS, int NT>
static void disp(const BP& p, int M, bool pdl, bool is, bool rt, bool pw, bool gt, bool prw, bool spre) {
#define D(IS_, RT_, PW_, GT_, PRW_, SP_) if (is == IS_ && rt == RT_ && pw == PW_ && gt == GT_ && prw == PRW_ && spre == SP_) { launch1<CS, NT, IS_, RT_, PW_, GT_, PRW_, SP_>(p, M, pdl); return; }
	D(false, true, false, true, true, true) D(false, false, false, true, true, true) D(false, true, false, true, true, false) D(false, false, false, true, true, false)
	D(true, false, true, true, true, false) D(true, false, true, true, true, true)
#undef D
	TORCH_CHECK(false, "fxb: unsupported flag combination");
}
void fxb(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor nstream, torch::Tensor router,
				 torch::Tensor postw, torch::Tensor prew, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps,
				 bool is, bool spre, int64_t cs, bool pdl) {
	const int M = branch.size(0);
	TORCH_CHECK(branch.size(1) == 8192 && branch.is_contiguous() && stream.is_contiguous(), "fxb: shape");
	BP p{(const __nv_bfloat16*)branch.data_ptr(), stream.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), nstream.data_ptr<float>(),
			 router.numel() ? router.data_ptr<float>() : nullptr,
			 postw.numel() ? (const __nv_bfloat16*)postw.data_ptr() : nullptr, prew.numel() ? (const __nv_bfloat16*)prew.data_ptr() : nullptr,
			 alpha.numel() ? alpha.data_ptr<float>() : nullptr, beta.numel() ? beta.data_ptr<float>() : nullptr,
			 (float)post_eps, (float)pre_eps, (int)(alpha.numel() == 8192)};
	const bool rt = router.numel() > 0, pw = postw.numel() > 0, gt = alpha.numel() > 0, prw = prew.numel() > 0;
	if (cs == 1) disp<1, 1024>(p, M, pdl, is, rt, pw, gt, prw, spre);
	else if (cs == 4) disp<4, 256>(p, M, pdl, is, rt, pw, gt, prw, spre);
	else if (cs == 8) disp<8, 128>(p, M, pdl, is, rt, pw, gt, prw, spre);
	else if (cs == 2) disp<2, 512>(p, M, pdl, is, rt, pw, gt, prw, spre);
	else if (cs == 16) disp<16, 64>(p, M, pdl, is, rt, pw, gt, prw, spre);
	else TORCH_CHECK(false, "fxb: cs");
}
'''
_FXB = []
def _fxb():
 if not _FXB:
  _FXB.append(load_inline("okc_dl_fxb_" + 'bn1', cpp_sources="void fxb(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor nstream, torch::Tensor router, torch::Tensor postw, torch::Tensor prew, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, bool is, bool spre, int64_t cs, bool pdl);",
   cuda_sources=_FXB_SRC, functions=["fxb"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
 return _FXB[0]
_FXB_CS = ((32, 4),)
_FXB_ON = {1: True, 2: True}
def _bnd_fx(mod, stream, branch, router, which, spre):
 mod._ensure_cached_weights(torch.bfloat16)
 m = branch.shape[0]
 cs = next((c for lim, c in _FXB_CS if m <= lim), None)
 if cs is None or not _FXB_ON.get(which):
  return None
 branch = branch.contiguous()
 e = torch.empty(0, device=branch.device)
 out = torch.empty_like(branch); ns = torch.empty_like(stream); rt = torch.empty_like(stream) if router else None
 gate = mod._use_residual_gate
 _fxb().fxb(branch, stream, out, ns, rt if router else e,
  mod._cc_post_weight if mod._post_norm.has_weight else e.to(torch.bfloat16),
  mod._cc_pre_weight if mod._pre_norm.has_weight else e.to(torch.bfloat16),
  mod._cc_alpha.float().contiguous() if gate else e, mod._cc_beta.float().contiguous() if gate else e,
  float(mod._post_norm.eps), float(mod._pre_norm.eps), bool(mod._post_norm_is_input_scale), bool(spre), cs, True)
 return out, ns, rt
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 global _RA_E
 if _RA_E is None:
  _RA_E = torch.empty(0, dtype=torch.float32, device=y.device)
 md = _ra_mode(tokens)
 if _DM_PROUTE and _dm_vb_on(tokens, state["sib"]):
  sb = state["sib"]
  if "vb_xa" in sb:
   rk().proute_x(y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
    sb["vb_xa"], sb["vb_xslot"], sb["vb_flags"][_VB_FSC:_VB_FSC + 32], RMS_EPS, ROUTER_MULT, ROUTE_EPS)
  else:
   rk().proute(y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
    RMS_EPS, ROUTER_MULT, ROUTE_EPS)
  return None
 if md in ("p2", "p3"):
  C = 1 if md == "p2" else (16 if tokens >= 65 else 8)
  return _sib_align(local_ids, tokens, state["sib"], ra=lambda TT, meta, sr, rp, fl, ss: rk().ra_proute(
   y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids, meta, sr, rp, fl, ss,
   TT, RMS_EPS, ROUTER_MULT, ROUTE_EPS, C))
 rk().proute(y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
  RMS_EPS, ROUTER_MULT, ROUTE_EPS)
 return _sib_align(local_ids, tokens, state["sib"])
_DXA_ROUTES = ('fv',)
_DXA_WSA = {}
_DXA_CNT = {}
def _dxa_fn(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 if length != 8 or d != 64 or hq != 8 * hkv or hkv % 2:
  return None
 page = cfg["page_size"]
 window = cfg["window"]
 qkv = data["qkv"]
 device = qkv.device
 page_table = data["page_table"]
 rope = bool(cfg["rope_theta"])
 sms = _A_num_sms(device)
 if not ("fv" in _DXA_ROUTES and not window and 8 <= batch <= 64):
  return None
 mod = _A_mod()
 if (8, 3) not in _A_OCC:
  _A_OCC[(8, 3)] = max(1, mod.attn_occupancy(8, 3))
 nsplit = max(1, (_A_OCC[(8, 3)] * sms) // (hkv // 2))
 m = length * 8
 cnt = _DXA_CNT.get(device)
 if cnt is None:
  cnt = _DXA_CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
 wsa = _DXA_WSA.get(device)
 if wsa is None or wsa[1].numel() < batch * hkv * m:
  n = max(batch * hkv * m, 1 << 13)
  wsa = _DXA_WSA[device] = (torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device))
 inv_freq = _A_inv_freq(cfg["rope_theta"] if rope else 1.0, d, device)
 out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
 mod.attn_launch(qkv.data_ptr(), data["cache_loc"].data_ptr(), inv_freq.data_ptr(), data["k_cache"].data_ptr(),
  data["v_cache"].data_ptr(), page_table.data_ptr(), data["cache_seqlens"].data_ptr(),
  data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), wsa[0].data_ptr(), wsa[1].data_ptr(),
  out.data_ptr(), page_table.stride(0), hq, hkv, page, window, nsplit, length,
  float(cfg["sm_scale"]) * _ALOG2E, float(cfg["qk_scale_factor"]), int(rope), batch, 3,
  torch.cuda.current_stream().cuda_stream, 0, 0, cnt.data_ptr(), 0)
 return out
_dxa_prev_A = _Akernel_fn
def _Akernel_fn(data):
 o = _dxa_fn(data) if _DXA_ROUTES else None
 return o if o is not None else _dxa_prev_A(data)
_Akernel_fn_le8 = _Akernel_fn
_A_VRW = {}
def _A_vr(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 page = cfg["page_size"]
 window = cfg["window"]
 qkv = data["qkv"]
 device = qkv.device
 page_table = data["page_table"]
 if not (length == 8 and (page & (page - 1)) == 0 and batch * (hkv // 2) <= 4096
  and data["k_cache"].numel() < (1 << 32) and data["v_cache"].numel() < (1 << 32)):
  return None
 rope = bool(cfg["rope_theta"])
 inv_freq = _A_inv_freq(cfg["rope_theta"] if rope else 1.0, 64, device)
 sms = _A_num_sms(device)
 reqs = batch * (hkv // 2)
 width = page_table.shape[1]
 vrn = 0
 if not window and batch == 1 and hkv == 2:
  tiles = max(1, -(-(width * page) // 64))
  vrn = max(1, min(tiles, ((2 * sms * 21) // 22) // reqs)); vrc = max(1, min(vrn, 8)); vco = int(vrn >= 64)
 elif window and reqs >= 16:
  tiles = max(1, -(-min(window + length - 1, width * page) // 64))
  vrn = max(1, min(tiles, sms // reqs)); vrc = 2; vco = 1
 if not vrn:
  return None
 mod = _A_mod()
 if (8, 7) not in _A_OCC:
  _A_OCC[(8, 7)] = max(1, mod.vr_occupancy())
 if vrn * reqs > _A_OCC[(8, 7)] * sms:
  vco = 0
 vstm = 1 if (window and reqs >= 24 and _A_VR2) else 0
 if window and vrn * reqs <= sms and reqs >= 24 and _A_VR2:
  vstm = 2; vco = 1
 spec = int(batch == 1 and page == 1 and width >= length)
 if vstm: spec = 0
 if not ((vstm == 2 and vco) or vstm == 0):
  return None
 rows = max(reqs * (vrn if vstm == 1 else vrc) * 128, 1 << 13)
 w = _A_VRW.get((device, vstm))
 if w is None or w[1].numel() < rows:
  w = _A_VRW[(device, vstm)] = (torch.zeros(rows * 64, dtype=torch.float32, device=device), torch.zeros(rows, dtype=torch.float32, device=device))
 vcnt = _A_VRW.get((device, "cnt"))
 if vcnt is None:
  vcnt = _A_VRW[(device, "cnt")] = torch.zeros(16384, dtype=torch.int32, device=device)
 out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
 ssc = float(cfg["sm_scale"]) * _ALOG2E * float(cfg["qk_scale_factor"])
 mod.vr_launch(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), data["k_cache"].data_ptr(),
  data["v_cache"].data_ptr(), page_table.data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
  inv_freq.data_ptr(), out.data_ptr(), w[0].data_ptr(), w[1].data_ptr(), vcnt.data_ptr(), batch, hq, hkv,
  page, width, qkv.shape[-1], window, int(rope), vrn, vrc, ssc, 64.0 * ssc, spec, vco,
  torch.cuda.current_stream().cuda_stream, 0, 1024, vstm)
 return out
def _A_cg05(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 page = cfg["page_size"]
 window = cfg["window"]
 if not (window and batch == 1 and length == 8 and 8 <= window <= 2048 and hkv == 2 and hq == 16 and page == 1):
  return None
 qkv = data["qkv"]
 device = qkv.device
 page_table = data["page_table"]
 rope = bool(cfg["rope_theta"])
 inv_freq = _A_inv_freq(cfg["rope_theta"] if rope else 1.0, 64, device)
 m = length * 8
 cnt = _A_CNT.get(device)
 if cnt is None:
  cnt = _A_CNT[device] = torch.zeros(4096, dtype=torch.int32, device=device)
 o_part = torch.empty((batch, hkv, 16, m, 64), dtype=torch.float32, device=device)
 lse_part = torch.empty((batch, hkv, 16, m), dtype=torch.float32, device=device)
 out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
 _A_mod().attn_launch(qkv.data_ptr(), data["cache_loc"].data_ptr(), inv_freq.data_ptr(), data["k_cache"].data_ptr(),
  data["v_cache"].data_ptr(), page_table.data_ptr(), data["cache_seqlens"].data_ptr(),
  data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), o_part.data_ptr(), lse_part.data_ptr(),
  out.data_ptr(), page_table.stride(0), hq, hkv, page, window, 16, length,
  float(cfg["sm_scale"]) * _ALOG2E, float(cfg["qk_scale_factor"]), int(rope), batch, 2,
  torch.cuda.current_stream().cuda_stream, 0, 18, cnt.data_ptr(), 0)
 return out
_A_VR2 = True
_A_PORT = {(1, 'sliding', 8): (-1, 'cg'), (1, 'full', 8): (-1, 'vr'), (16, 'sliding', 8): (4, 'vr'), (32, 'sliding', 8): (4, 'vr')}
_port_prev_le8 = _Akernel_fn_le8
def _port_le8(data):
 cfg = data["config"]
 k = (cfg["batch"], "sliding" if cfg.get("window") else "full", cfg["q_len"])
 v = _A_PORT.get(k)
 if v is not None:
  if v[0] >= 0:
   _A_mod().attn_pdl(v[0])
  r = _A_cg05(data) if v[1] == "cg" else (_A_vr(data) if v[1] == "vr" else None)
  if r is not None:
   return r
 return _port_prev_le8(data)
_Akernel_fn_le8 = _port_le8
from typing import TypedDict
# (Comments inside the section keep the original names; its own '# okc: problem=' header line and imports are dropped.)
ALT_HEAD_DIM = 64
ALT_Q_HEADS_PER_PAIR = 16
ALT_SUPPORTED_Q_LENS = (1, 8)
ALT_MAX_BATCH = 512
ALT_MAX_REQUEST_PAIRS = 4096
ALT_TILE_KEYS = 64
ALT_INDEX_LIMIT = 1 << 31
ALT_WORKSPACE_MIN_ROWS = 1 << 15
ALT_LOG2E = 1.4426950408889634
ALT_COOP_BIT = 1
ALT_PDL_BIT = 16
ALT_PLAN_HEADROOM_NUM = 21
ALT_PLAN_HEADROOM_DEN = 22
_K_wgmma_m64n72k32_e4m3 = _derive(_K_vr_pv, [
 (r'''			"{\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
''', r'''			"{\n"
			"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
'''),
 (r'''vr_pv''', r'''wgmma_m64n72k32_e4m3'''),
 ])
ALT_CUDA_SRC = (r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0   
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   
template <int L, bool F>
struct Cfg {
	static constexpr int NT = (L == 1) ? 128 : 256;


	static constexpr bool WS = F;
	static constexpr int NP = WS ? 128 : 0;
	static constexpr int NTX = NT + NP;
	static constexpr int MINB = 2;

	static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
	static constexpr int PREGS = (L == 1) ? 56 : 32;
	static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
																	 ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;


	static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;


	static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
								"producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;

struct Params {
	const __nv_bfloat16* qkv;
	const int* seq_lens;
	const int64_t* cache_loc;
	uint8_t* k_cache;
	uint8_t* v_cache;
	const int* page_table;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	__nv_bfloat16* out;
	float* ws_acc;
	float* ws_l;
	int* ws_cnt;
	int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
	long long* dbg;
	int cs, ncl;
	int ld_qkv, row_bytes;
	float scale_log2;
	int coop;
	int lp;
	int lrb;
	int off32;
	unsigned ns_magic;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
	return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {

	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
							 ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }


__device__ __forceinline__ void mbar_fence_init() {
	asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
	asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
							 ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}


__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
	if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
	else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
	float y;
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
	return d;
}

__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
	uint32_t d;
	asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
	return d;
}

__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
	uint32_t d;
	asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
	return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
	__half2 h = __floats2half2_rn(lo, hi);
	return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
	return pack_h2(ex2(lo), ex2(hi));
}


__device__ __forceinline__ float pr8(float x) {
	return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
	return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																				uint32_t b0, uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
			"{%0,%1,%2,%3};\n"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }


__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
																						 uint32_t* b1) {
	const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
	const int k0 = kb + 2 * tig;
	const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
	const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
	const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
	const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
	uint32_t x;
	x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
	x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
	x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
	x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
	x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
	x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
	x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
	x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}



__device__ __forceinline__ void gpu_fence() {
	__threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
	asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}


__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
							 : "memory");
}



#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP


__device__ __forceinline__ void fence_proxy_async() {
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
	asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
	asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
	asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }

__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																										 uint64_t desc, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
			"{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
			"%32, %33, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
			: "l"(da), "l"(db), "r"(scale_d));
}




__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}

'''
 + _K_wgmma_m64n72k32_e4m3
 + r'''


__device__ __forceinline__ int fdiv_i(int x, int d) {

	const float rd = __fdividef(1.f, __int2float_rn(d));
	int q = __float2int_rz(__int2float_rn(x) * rd);
	const int r = x - q * d;
	q += (r >= d) - (r < 0);
	return q;
}


__device__ __forceinline__ float sigm(float x) {
	return __fdividef(1.f, 1.f + __expf(-x));
}


__device__ __forceinline__ void pdl_wait() {
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {


	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
	if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
	return base + row * p.row_bytes + col_bytes;
}


template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
	for (int e0 = 0; e0 < N; e0 += NTH) {
		const int e = e0 + tid;
		if ((N % NTH) == 0 || e < N) f(e);
	}
}

__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
	__half2_raw a, b;
	a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
	b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
	const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
	const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
	return (lo & 0xffffu) | (hi << 16);
}


__device__ __forceinline__ float quad_max(float v) {
	v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
	v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
	return v;
}
__device__ __forceinline__ float quad_sum(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 1);
	v += __shfl_xor_sync(0xffffffffu, v, 2);
	return v;
}
__device__ __forceinline__ float oct_sum(float v) {
	v += __shfl_xor_sync(0xffffffffu, v, 1);
	v += __shfl_xor_sync(0xffffffffu, v, 2);
	v += __shfl_xor_sync(0xffffffffu, v, 4);
	return v;
}


__device__ __forceinline__ int cl_rank(const Params& p) {
	uint32_t r;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
	return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
	return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
	return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float v;
	asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
	return v;
}

template <int L, bool F>
struct Smem {
	uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
	uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
	uint64_t mbar[8];
	uint64_t pbar[4];
	int pgc;
	int dbgn;
	int vidx;
	alignas(128) int pidx[4][80];
	uint64_t full[8];
	uint64_t empty[8];
	uint64_t vtf[2];
	uint64_t vte[2];
	uint64_t qdone;
	int claim[2];
	int nxt[4][2];
	int idx[2 * Cfg<L, F>::STAGES * TILE];




	alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];

	alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
	__device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
	__nv_bfloat16 kvst[L * 4 * 64];
	__nv_bfloat16 gst[L * 4 * 64];
	uint8_t kn[L * ROWB];
	uint8_t vn[L * ROWB];
	float cs[L * 32];
	float sn[L * 32];
	float ifreq[32];
	float scl[4];
	long long cloc[L];
	int flag;
	int sense;
	int cum[F ? MAXB + 1 : 1];
	int seg[F ? MAXSEG : 1][3];
	int nseg;
	int fcs, fce;


	int pseg[F ? MAXSEG : 1][3];
	int pnseg, pchunk;
	int dq[F ? 16 : 1][4];
	uint64_t dqf[F ? 16 : 1];
	uint64_t dqe[F ? 16 : 1];
};




template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
																					 const int row0, const int bp, float* RB, float* RL) {
	constexpr int NT = Cfg<L, false>::NT;
	const int tid = threadIdx.x;
	bool fin = true;
		const int clu = fdiv_i(blockIdx.x, CS);
		const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
		for (int e = tid; e < RPC * 16; e += NT) {
			const int row = row0 + (e >> 4);
			float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
			const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
			red_v4(acc, a.x, a.y, a.z, a.w);
		}
		for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
		__threadfence();
		__syncthreads();
		if (tid == 0) {

			const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
			S.flag = (old == p.ncl - 1);
		}
		__syncthreads();
		fin = S.flag;
		if (fin) {
			__threadfence();
			for (int e = tid; e < RPC * 16; e += NT) {
				const int row = row0 + (e >> 4);
				constexpr int NCM = 4;
				float4 v[NCM];
#pragma unroll
				for (int c = 0; c < NCM; ++c)
					if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
				float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (int c = 0; c < NCM; ++c) {
					if (c < p.nc) {
						a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
						*reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
					}
				}
				*reinterpret_cast<float4*>(&RB[e * 4]) = a;
			}
			for (int e = tid; e < RPC; e += NT) {
				float a = 0.f;
				for (int c = 0; c < p.nc; ++c) {
					float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
					a += __ldcg(lw);
					*lw = 0.f;
				}
				RL[e] = a;
			}
			if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
			__syncthreads();
		}
	return fin;
}





template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
																							 const int n_keys, const int chunk) {
	constexpr int NT = Cfg<L, false>::NT;
	constexpr int STAGES = Cfg<L, false>::STAGES;
	constexpr int IDX_SLOTS = 2 * STAGES;
	const int tid = threadIdx.x;
	const int CS = p.cs, rank = cl_rank(p);
	const int RPC = fdiv_i(L * 16, CS);
	const int pairs = p.Hkv >> 1;
	const int bp = b * pairs + pair;

	float* PB = reinterpret_cast<float*>(S.k);
	float* PL = PB + L * 16 * 64;
	float* RB = PL + 1024;
	float* RL = RB + RPC * 64;
	constexpr int REGION = L * 16 * 64 + 1024;
	cl_sync(p, 1);

	const int row0 = rank * RPC;
	if constexpr (L == 1) {


		const int TOT0 = RPC * 17 * CS;
		const int lcs = 31 - __clz(CS);
#pragma unroll 1
		int TOT = TOT0;


		for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {
			float4 v[2];
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				const int k = k0 + u * NT + tid;
				const int item = k >> lcs, q = k & (CS - 1);
				const int rl = item / 17, slot = item - rl * 17;
				v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (k < TOT) {
					if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
					else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
				}
			}
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				for (int off = 1; off < CS; off <<= 1) {
					v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
					v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
					v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
					v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
				}
				const int k = k0 + u * NT + tid;
				const int item = k >> lcs, q = k & (CS - 1);
				const int rl = item / 17, slot = item - rl * 17;
				if (k < TOT && q == 0) {
					if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
					else RL[rl] = v[u].x;
				}
			}
		}
			} else
	{

	for (int e = tid; e < RPC * 16; e += NT) {
		const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
		const bool lrow = (e & 15) == 0;
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		float la = 0.f;
#pragma unroll 1
		for (int q0 = 0; q0 < CS; q0 += 4) {
			float4 v[4];
			float lv[4];
#pragma unroll
			for (int u = 0; u < 4; ++u) {
				v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
				lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
			}
#pragma unroll
			for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
		}
		*reinterpret_cast<float4*>(&RB[e * 4]) = a;
		if (lrow) RL[e >> 4] = la;
	}

	}

	cl_sync(p, 2);

	bool fin = true;
	if (p.ncl > 1) {
		fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
	}
	if (fin) {


		const float vscale = S.scl[1];
		for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
			const int e = eb + (tid & 31);
			const bool act = e < RPC * 16;
			const int rl = act ? (e >> 4) : 0, c4 = e & 15;
			const int row = row0 + rl;
			const int j = row >> 4, hh = row & 15;
			const float lsum = act ? RL[rl] : 0.f;
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
			float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
			float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			ss += __shfl_xor_sync(0xffffffffu, ss, 8);
			const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
			const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
			uint2 ov;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
			for (int k = 0; k < 2; ++k) {
				const float2 gt = __bfloat1622float2(g2[k]);
				const float s0 = sigm(gt.x), s1 = sigm(gt.y);
				__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
				ow[k] = *reinterpret_cast<uint32_t*>(&r2);
			}
			if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
		}

	}
}


template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
	constexpr int NT = Cfg<L, false>::NT;
	constexpr int STAGES = Cfg<L, false>::STAGES;
	constexpr int IDX_SLOTS = 2 * STAGES;
	const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
	for (int e = threadIdx.x; e < RPC * 8; e += NT) {
		const int rl = e >> 3, ch = e & 7;
		const int row = row0 + rl, j = row >> 4, hh = row & 15;
		cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
							 p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
	}
}





template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
																					 const bool act, float (&y)[8], float& lsum) {
	if (p.nc == 1) {
		if (act) {
			float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
			const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
			const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
			y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
			y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
			lsum += lc;
			*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
			*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
			if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
		}
		return;
	}
	if (p.nc == 8) {
		if (act) {
			float4 xa[8], xb[8];
			float lc[8];
#pragma unroll
			for (int c = 0; c < 8; ++c) {
				const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
				xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
				xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
				lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
			}
#pragma unroll
			for (int c = 0; c < 8; ++c) {
				y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
				y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
				lsum += lc[c];
				float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
				*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
			}
		}
		return;
	}
#pragma unroll 1
	for (int c0 = 0; c0 < p.nc; c0 += 4) {
		float4 xa[4], xb[4];
		float lc[4];
#pragma unroll
		for (int u = 0; u < 4; ++u) {
			const int c = c0 + u;
			xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
			xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
			lc[u] = 0.f;
			if (act && c < p.nc) {
				const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
				xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
				xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
				lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
			}
		}
#pragma unroll
		for (int u = 0; u < 4; ++u) {
			const int c = c0 + u;
			if (act && c < p.nc) {
				y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
				y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
				lsum += lc[u];
				float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
				*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
			}
		}
	}
}



template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
																		 const int dry) {
	const int tid = threadIdx.x;


	constexpr int PASSES = L * 16 / (NT / 8);
	constexpr int GP = PASSES >= 2 ? 2 : 1;
	const int part = tid & 7;
#pragma unroll 1
	for (int p0 = 0; p0 < PASSES; p0 += GP) {
		float4 xa[GP], xb[GP];
		float lc[GP];
		uint4 graw[GP];
#pragma unroll
		for (int u = 0; u < GP; ++u) {
			const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
			const int j = rr >> 4, hh = rr & 15;
			const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
			xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
			lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
			graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
		}
#pragma unroll
		for (int u = 0; u < GP; ++u) {
			const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
			const int j = rr >> 4, hh = rr & 15;
			float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
			if (!dry) {
				*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
			}
			const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
			float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
										pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
			ss = oct_sum(ss);
			const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
			uint4 ov;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 gt = __bfloat1622float2(g2[e]);
				const float s0 = sigm(gt.x), s1 = sigm(gt.y);
				__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
				ow[e] = *reinterpret_cast<uint32_t*>(&r2);
			}
			if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
		}
	}
}



template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
	SM& S = *Sp;
	const int t0 = start + i * TILE;
	const int lo = max(t0, seq), hi = min(t0 + TILE, end);
	if (lo < hi) {
		for (int e = tid; e < (hi - lo) * 8; e += NT) {
			const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
			const int sw = ((c ^ (r & 7)) << 4);
			*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
			*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
		}
		if (L == 8) fence_proxy_async();
	}
	return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
																				const int start_, const int end_, const int seq_, const int n_keys_,
																				const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
																				const bool skip_init_ = false) {




#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
	const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
	const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI







	constexpr bool ONE = !FLAT && (MODE & 4) != 0;
	const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
	const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
	constexpr int NT = Cfg<L, FLAT>::NT;
	constexpr int STAGES = Cfg<L, FLAT>::STAGES;

	constexpr int IDX_SLOTS = 2 * STAGES;
	constexpr bool WS = Cfg<L, FLAT>::WS;


	const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
	const int g = lane >> 2, tig = lane & 3;
	const int split = first ? 0 : 1;
	const int pairs = p.Hkv >> 1;
	const int bp = b * pairs + pair;
	const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;

	if constexpr (WS) {
		constexpr int NP = Cfg<L, FLAT>::NP;
		constexpr int PR = NP / 8;
		constexpr int PK = TILE / PR;
		if (!skip_init_) {
			if (ROLE == 2 && tid == 0) {
				for (int st = 0; st < STAGES; ++st) {
					mbar_init_n(&S.full[st], NP);
					mbar_init_n(&S.empty[st], NT);
				}

				mbar_fence_init();
			}
			__syncthreads();
		}
		if constexpr (ROLE == 1) {


			const int q = tid - NT;
			const int ch = q & 7, r0 = q >> 3;
			const int* ptr = p.page_table + (ix_t)b * p.max_pages;
			const int cache_end = min(end, seq);
			int pg[PK];
			static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
			const bool pfast = p.off32 && p.lp == 0;
			const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
			const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);

			constexpr bool TMAPG_ON = (L == 1);

			constexpr int PS = 4, PD = 3;
			int pgb = 0;
			if constexpr (TMAPG_ON) {

					if (q == 0) {
						for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
						mbar_fence_init();
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");

			}


			const long long pt_total = (long long)p.B * p.max_pages;
			const long long pt_lim = (pt_total + 3) & -4;
			auto fetch_pages = [&](int x) {
				if (q == 0 && x < ntiles) {
					const int slot = (pgb + x) % PS;
					const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
					const long long w0 = e0 & -4;
					const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
					const int bytes = (int)(w1 - w0) * 4;
					mbar_expect_tx(&S.pbar[slot], bytes);
					bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
				}
			};
			if constexpr (TMAPG_ON) {
				for (int x = 0; x < PD; ++x) fetch_pages(x);
			}
			auto load_pages_t = [&](int x, int* dst) {
				const int slot = (pgb + x) % PS;
				mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
				const int fp = (start + x * TILE) >> p.lp;
				const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
				for (int k = 0; k < PK; ++k) {
					const int pos = start + x * TILE + r0 + PR * k;
					dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
				}
			};
			auto load_pages = [&](int x, int* dst) {
#pragma unroll
				for (int k = 0; k < PK; ++k) {
					const int pos = start + x * TILE + r0 + PR * k;
					dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
				}
			};
			if constexpr (!TMAPG_ON) load_pages(0, pg);



			for (int x = 0; x < ntiles; ++x) {
				const int st = (tb + x) % STAGES;
				int pgn[PK];
				if constexpr (TMAPG_ON) {
					fetch_pages(x + PD);
					load_pages_t(x, pg);
				} else {
					load_pages(x + 1, pgn);
				}
				if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
				const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);


				if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
					for (int k = 0; k < PK; ++k) {
						const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
						cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
						cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
					}
				} else
#pragma unroll
				for (int k = 0; k < PK; ++k) {
					const int r = r0 + PR * k;
					const int pos = start + x * TILE + r;
					const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
					if (pos < cache_end) {
						if (p.off32) {
							const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
							cp_async16(kb + so, p.k_cache + off, 16);
							cp_async16(vb + so, p.v_cache + off, 16);
						} else
						{
							const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
							cp_async16(kb + so, p.k_cache + off, 16);
							cp_async16(vb + so, p.v_cache + off, 16);
						}
					} else if (pos >= end) {
						cp_async16_zero(kb + so, p.k_cache);
						cp_async16_zero(vb + so, p.v_cache);
					}
				}
				cp_async_mbar_arrive(&S.full[st]);

				PROF_TILE;
				if constexpr (TMAPG_ON) {
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
				} else {
#pragma unroll
					for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
				}
			}


			PROF_DUMP;

				cp_wait<0>();
				__syncthreads();

			return true;
		}
	}
	if constexpr (ROLE != 1) {

	const int prow = tid >> 1, phalf = tid & 1;
	const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
	const int part = tid & 7;




	const int cchunk = tid & 7, crow0 = tid >> 3;
	constexpr int RPP = NT / 8;
	auto issue_kv = [&](int x, bool with_new) {
		const int st = x % STAGES;
		const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
		bool generic = false;


		if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {

			const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
			const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
				const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
				cp_async16(kst + so, p.k_cache + off, 16);
				cp_async16(vst + so, p.v_cache + off, 16);
			}
			return;
		}
#pragma unroll
		for (int k = 0; k < TILE / RPP; ++k) {
			const int r = crow0 + RPP * k;
			const int pos = start + x * TILE + r;
			const int sw = ((cchunk ^ (r & 7)) << 4);
			uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
			uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
			if (pos < end && pos < seq) {
				if (p.off32) {
					const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
					cp_async16(smem_u32(dk), p.k_cache + off, 16);
					cp_async16(smem_u32(dv), p.v_cache + off, 16);
				} else
				{
					const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
					const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
					cp_async16(smem_u32(dk), p.k_cache + off, 16);
					cp_async16(smem_u32(dv), p.v_cache + off, 16);
				}
			} else if (pos < end) {
				if (with_new) {
					*reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
					*reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
					generic = true;
				}
			} else {
				*reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
				*reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
			}
		}
		if (L == 8 && generic) fence_proxy_async();
  };
	auto issue_idx = [&](int y) {
		if (phalf == 0 && prow < TILE && y < ntiles) {
			const int pos = start + y * TILE + prow;
			if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
		}
  };

	auto ws_patch = [&](int i, int st) {
		const int t0 = start + i * TILE;
		const int lo = max(t0, seq), hi = min(t0 + TILE, end);
		if (lo < hi) {
			for (int e = tid; e < (hi - lo) * 8; e += NT) {
				const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
				const int sw = ((c ^ (r & 7)) << 4);
				*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
				*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
			}
			if (L == 8) fence_proxy_async();
		}
		return lo < hi;
  };
	auto ws_acquire = [&](int i, int st) {
		mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
		const int t0 = start + i * TILE;
		const int lo = max(t0, seq), hi = min(t0 + TILE, end);
		if (lo < hi) {
			for (int e = tid; e < (hi - lo) * 8; e += NT) {
				const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
				const int sw = ((c ^ (r & 7)) << 4);
				*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
				*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
			}
			if (L == 8) fence_proxy_async();
		}
		return lo < hi;
  };


	int tidL = tid, partL = part;
	constexpr int QPASS = L * 16 / RPP;
	const bool has_new = end > seq;
	constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
	constexpr bool QDIR = L == 8 && !WS;
	constexpr bool IDXF = !WS;
	{
	if constexpr (!WS) {
#pragma unroll
		for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
	}
	cp_commit();
	if (!WS && (MODE & 8)) {

		asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
		partL = tidL & 7;
	}

	pdl_wait();

	tfor<L * 16 * 8, NT>(tidL, [&](int e) {
		const int rr = e >> 3, ch = e & 7;
		const int j = rr >> 4, hh = rr & 15;
		cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
	});
	if (has_new) {
		tfor<L * 4 * 8, NT>(tidL, [&](int e) {
			const int rr = e >> 3, ch = e & 7;
			const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
			const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
			cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
		});
	}
	if (M_CL) cluster_stage_gate<L>(p, S, b, pair);

	if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
	else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
	else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
	else if (!FLAT && M_COOP && tidL == 10)
		cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
	else if (tidL >= 16 && tidL < 16 + L) {
		const int jj = tidL - 16;
		asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
	}
	cp_commit();
	if (split == 0 && (FLAT || !M_CL)) {
		tfor<L * 16, NT>(tidL, [&](int e) {
			const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
			asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
		});
	}




	cp_wait<IDXF ? 1 : 0>();
	csync<WS, NT>();
	if constexpr (!FLAT && (MODE & 8) != 0) {



		if (seq_real_ != seq) {
			cp_wait<0>();
			__syncthreads();
			return false;
		}
	}
	if constexpr (!WS) {
		constexpr int PRE = STAGES - 1;
		bool one = false;



		if (ONE && p.off32 && p.lp == 0) {
			one = true;
			const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
			const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
			const int cend = min(end, seq);
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);




					const int pr = start + r;
					const bool cached = pr < cend;
					const bool doit = cached || pr >= end;
					const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
					cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
					cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);

			}
#pragma unroll
			for (int k = 0; k < STAGES - 1; ++k) cp_commit();
		}
		if (!one) {
#pragma unroll
		for (int k = 0; k < STAGES - 1; ++k) {
			if (k < PRE && k < ntiles) issue_kv(k, false);
			issue_idx(k + STAGES - 1);
			if (k < PRE - 1 || k == STAGES - 2) cp_commit();
		}
		}
	}
	}

	if constexpr (IDXF) {
		cp_wait<STAGES - 1>();
		csync<WS, NT>();
	}

	if (p.rope) {
		tfor<L * 32, NT>(tidL, [&](int e) {
			const int j = e >> 5, i = e & 31;
			const float ang = (float)(seq + j) * S.ifreq[i];
			float sv, cv;



			const float kq = rintf(ang * 0.15915493667125702f);
			float rr = fmaf(-kq, 6.25f, ang);
			rr = fmaf(-kq, 0.03318530693650246f, rr);
			rr = fmaf(-kq, 2.430837753308879e-10f, rr);
			__sincosf(rr, &sv, &cv);
			S.cs[e] = cv;
			S.sn[e] = sv;
		});
	}
	csync<WS, NT>();

	const float kscale = S.scl[0], vscale = S.scl[1];
	const float sl2 = p.scale_log2 * kscale;

	if constexpr (QDIR) {


		constexpr int RP4 = NT / 4;
		constexpr int QP4 = L * 16 / RP4;
		const int q4 = tidL & 3;
#pragma unroll
		for (int ps = 0; ps < QP4; ++ps) {
			const int rr = ps * RP4 + (tidL >> 2);
			const int j = rr >> 4, hh = rr & 15;
			const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
			const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
			const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
			const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
			float x[16];
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 fa = __bfloat1622float2(ha[e]);
				const float2 fb = __bfloat1622float2(hb[e]);
				x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
				x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
			}
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
			for (int e = 0; e < 16; ++e) x[e] *= r;
			if (p.rope) {
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					const int i = q4 * 8 + e;
					const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
					const float a0 = x[2 * e], a1 = x[2 * e + 1];
					x[2 * e] = a0 * c - a1 * sn;
					x[2 * e + 1] = a0 * sn + a1 * c;
				}
			}
			const int hk4 = hh >> 3, gg4 = hh & 7;
			const int r4 = j * 8 + gg4, kb = q4 * 16;
			*reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
					make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
										 e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
		}
	} else
#pragma unroll
	for (int ps = 0; ps < QPASS; ++ps) {
		const int rr = ps * RPP + (tidL >> 3);
		const int j = rr >> 4, hh = rr & 15;
		const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
		const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
		float x[8];
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			const float2 f = __bfloat1622float2(h2[e]);
			x[2 * e] = f.x;
			x[2 * e + 1] = f.y;
		}
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
		ss = oct_sum(ss);
		const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
		for (int e = 0; e < 8; ++e) x[e] *= r;
		if (p.rope) {
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const int i = partL * 4 + e;
				const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
				const float a0 = x[2 * e], a1 = x[2 * e + 1];
				x[2 * e] = a0 * c - a1 * sn;
				x[2 * e + 1] = a0 * sn + a1 * c;
			}
		}

		uint4 qw;
		uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);


		const float qsc = (L == 8) ? 1.f : sl2;
		const int hk = hh >> 3, gg = hh & 7;
		if constexpr (QDIR) {


			const int r = j * 8 + gg, kb = partL * 8;
			*reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
					make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
			continue;
		}
#pragma unroll
		for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
		if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
		if constexpr (WS) {
			*reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
		} else {
			uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
			*reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
		}
	}
	if constexpr (QDIR) fence_proxy_async();

	if (has_new) {
#pragma unroll
		for (int ps = 0; ps < KPASS; ++ps) {
			const int rr = ps * RPP + (tidL >> 3);
			const bool live = rr < L * 4;
			const int kind = rr / (2 * L);
			const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
			float x[8];
			const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
			const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 f = __bfloat1622float2(h2[e]);
				x[2 * e] = f.x;
				x[2 * e + 1] = f.y;
			}
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
			ss = oct_sum(ss);
			float sc;
			if (kind == 0) {
				const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
				for (int e = 0; e < 8; ++e) x[e] *= r;
				if (p.rope && live) {
#pragma unroll
					for (int e = 0; e < 4; ++e) {
						const int i = partL * 4 + e;
						const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
						const float a0 = x[2 * e], a1 = x[2 * e + 1];
						x[2 * e] = a0 * c - a1 * sn;
						x[2 * e + 1] = a0 * sn + a1 * c;
					}
				}
				sc = __fdividef(1.f, kscale);
			} else {
				sc = __fdividef(1.f, vscale);
			}
			if (live) {
				uint32_t w0 = 0, w1 = 0;
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
					w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
				}
				uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
				*reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
				const int pos = seq + jj;
				if (pos >= start && pos < end) {
					const int64_t row = S.cloc[jj];
					uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
					*reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
				}
			}
		}
	}
	csync<WS, NT>();
	if (!WS && has_new) {

		for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
			const int st = x % STAGES;
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const int pos = start + x * TILE + r;
				if (pos >= seq && pos < end) {
					const int sw = ((cchunk ^ (r & 7)) << 4);
					*reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
					*reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
				}
			}
		}
		if (L == 8) fence_proxy_async();
	}



	constexpr int MT = 1;
	constexpr int NROW = (L == 1) ? 1 : 2;

	const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
	const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
	const int wgi = hk;
	float o[MT][8][4];
#pragma unroll
	for (int mt = 0; mt < MT; ++mt)
#pragma unroll
		for (int t = 0; t < 8; ++t)
#pragma unroll
			for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
	float m_r[NROW], l_r[NROW];
#pragma unroll
	for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }

	const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
	const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

	if constexpr (L == 1) {


	uint32_t qa[4][2];
	{
		const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
		const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
		const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);

		qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
		qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
	}

	for (int i = 0; i < ntiles; ++i) {
		if constexpr (WS) {
			if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
		}

		const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
		const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
		const int t0 = start + i * TILE;
		const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);

		float s[4][4];
		uint32_t kw[4][4];
#pragma unroll
		for (int nt = 0; nt < 4; ++nt) {
			const int key = 32 * wsub + 8 * nt + g;
			const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
			kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
		}
#pragma unroll
		for (int nt = 0; nt < 4; ++nt) {
			float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
				mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
			}
			s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
		}
		if (!interior) {
#pragma unroll
			for (int nt = 0; nt < 4; ++nt)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
					if (pos >= end) s[nt][e] = -INFINITY;
				}
		}
		float mx = -INFINITY;
#pragma unroll
		for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
		mx = quad_max(mx);
		const float m_new = fmaxf(m_r[0], mx);
		if (m_new != -INFINITY) {
			const float alpha = ex2(m_r[0] - m_new);
			m_r[0] = m_new;
			float ls = 0.f;
#pragma unroll
			for (int nt = 0; nt < 4; ++nt)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const float pv = ex2(s[nt][e] - m_new);
					s[nt][e] = pv;
					ls += pv;
				}
			if constexpr (ONE) {
				l_r[0] = ls;
			} else {
				l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
				for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
			}
#pragma unroll
			for (int ks = 0; ks < 2; ++ks) {
				uint32_t b0[8], b1[8];
				load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
				const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
				const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
				for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
			}
		}
		if constexpr (WS) {
			__syncwarp();
			mbar_arrive(&S.empty[(tb + i) % STAGES]);
		}
		PROF_TILE;
	}
	PROF_DUMP;
	pdl_launch_dependents();
	} else {



	uint8_t* V16 = S.kvq;
	uint32_t qa8[2][4];
	if constexpr (!QDIR) {
		const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
		const int r0 = 16 * wsub + g, r1 = r0 + 8;

		const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
		const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
		for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
				const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
				const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
				qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
				qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
			}
		}

#pragma unroll
			for (int ks = 0; ks < 2; ++ks)
#pragma unroll
				for (int hf = 0; hf < 2; ++hf) {
					const int kb = 32 * ks + 16 * hf + 4 * tig;
					*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
							qa8[ks][2 * hf];
					*reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
							qa8[ks][2 * hf + 1];
				}
			fence_proxy_async();


	}
	float cr[2] = {0.f, 0.f};
	const float ssc = sl2;

	float thr[2] = {0.f, 0.f};
	float lacc[4] = {0.f, 0.f, 0.f, 0.f};
	bool first = true;

		float* oz = &o[0][0][0];
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);

	const int ckey = tid >> 2, cq = tid & 3;


	const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
	const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
	const int vr0 = (vw >= 4) ? 1 : 0;



	const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
	const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
	const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
	const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);



	const int stj = lane & 7, stm = lane >> 3;
	const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);

	constexpr bool STSM_ON = !FLAT;


	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};




	constexpr bool LSYNCN = !WS && !FLAT;
	constexpr bool LSYNC = WS;
	int st_c = tb % STAGES;
	uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;


	const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
	const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
	const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
	const uint32_t vsrc0 = smem_u32(S.v);
	uint8_t* vtb_c = S.kvq + hk * 4608;
	const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
	uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
	const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
	const int i_new = seq > start ? (seq - start) / TILE : 0;

	uint32_t i_lo = 0, i_span = 0;





	uint32_t r_lo = 0x7fffffffu, r_span = 0u;
	if constexpr (WS) {
		const int hi2 = min(end - 1, seq - 1);
		const int a = (lo_all - start + TILE - 1) / TILE;
		const int z = hi2 - (TILE - 1) - start;
		const int bz = z >= 0 ? z / TILE : -1;
		r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
		r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
	}




	int i_cur = 0, cnt2 = 0;

	const int nit = ntiles;
	constexpr int UNR8 = WS ? 2 : 1;

#pragma unroll (UNR8)
	for (int jj = 0; jj < nit; ++jj) {
		const int i = jj;

			if constexpr (WS) {


			bool patched;

				mbar_wait_full(&S.full[st_c], ph_c);
				patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);


			if (patched || i == 0) csync<WS, NT>();


		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
		}



		const int st = st_c;

		float s[32];
		wgmma_fence();

			const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
			const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
			const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
			const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);

			 wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
			wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);

		wgmma_commit();
		if constexpr (!WS) {
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
		}
		if constexpr (FLAT) {


			wgmma_wait<1>();
#pragma unroll
			for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
			float* od0 = &o[0][0][0];
#pragma unroll
			for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
			for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
		}
		uint8_t* V16t = V16 + 0;

		uint8_t* vtb = vtb_c;

			if (jj == 0) {

				const int wt = tid & 127;
				*reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
						make_uint2(0x38383838u, 0x38383838u);
			}



			const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				uint32_t r0, r1, r2, r3;
				ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);

				if constexpr (STSM_ON) {
					stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
									prmt(r2, r3, vsel1));
				} else {
#pragma unroll
				for (int g2 = 0; g2 < 2; ++g2) {
					const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
					const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
					*reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
					*reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
				}
				}
			}
			if (!LSYNC && !LSYNCN) fence_proxy_async();

			if (LSYNC || LSYNCN) {
		} else wgsync(wgi);

		wgmma_wait<0>();
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(s[e]);

#pragma unroll
			for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

		if constexpr (WS) {
			mbar_arrive(&S.empty[st]);
		}


		const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
		const int t0 = start + i * TILE;
		const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
		if (!interior) {
#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				const int pj = seq + 2 * wsub + hf;
				const int vlo = p.window ? max(start, pj - p.window + 1) : start;
				const int vhi = min(end - 1, pj);
#pragma unroll
				for (int nt = 0; nt < 8; ++nt)
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int pos = t0 + 8 * nt + 2 * tig + e;
						if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
					}
			}
		}



		constexpr bool PCHK = WS;
		const bool chk = PCHK && !first;
		float mlo = -INFINITY, mhi = -INFINITY;
		if (!chk) {
#pragma unroll
		for (int nt = 0; nt < 8; ++nt) {
			mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
			mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
		}
		}


		if (!chk) {
			mlo *= ssc;
			mhi *= ssc;
		}
		float dlo, dhi;
		if (first) {
			 mlo = quad_max(mlo); mhi = quad_max(mhi); 

			dlo = (mlo == -INFINITY) ? 0.f : mlo;
			dhi = (mhi == -INFINITY) ? 0.f : mhi;
			cr[0] = dlo; cr[1] = dhi;

			first = false;
		} else {
			dlo = cr[0]; dhi = cr[1];
			if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {

				 mlo = quad_max(mlo); mhi = quad_max(mhi);

				const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
				const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);

#pragma unroll
				for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
				lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
				cr[0] = nlo; cr[1] = nhi;
				dlo = nlo; dhi = nhi;

			}
		}




			constexpr bool PK2 = PCHK;
			if constexpr (PK2) {
				auto pack2 = [&]() {
#pragma unroll
					for (int kk = 0; kk < 2; ++kk) {
						const float* sv = s + 16 * kk;
						pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
						pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
						pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
						pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
					}
				};
				pack2();
				if (chk) {

					constexpr uint32_t PB = 0x07070707u;
					const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
															 (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
					if (__any_sync(0xffffffffu, ov != 0u)) {


						float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
						for (int nt = 0; nt < 8; ++nt) {
							hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
							hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
						}
						hlo = quad_max(hlo) * ssc;
						hhi = quad_max(hhi) * ssc;
						const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
						const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
						for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
						lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
						cr[0] = nlo; cr[1] = nhi;
						dlo = nlo; dhi = nhi;
						pack2();
					}
				}
				float* odk = &o[0][0][0];
#pragma unroll
				for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
				for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
				for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
				if constexpr (LSYNC) {
					fence_proxy_async();
					wgsync(wgi);
				}
				wgmma_fence();

					wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
					wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);

				wgmma_commit();
			}
#pragma unroll
			for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
				const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
				bool rchk = chk;

#pragma unroll 1
				for (;;) {
				pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
				pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
				pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
				pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
				if constexpr (!PCHK) break;
				else {
					if (!rchk) break;
					{

						constexpr uint32_t PB = 0x07070707u;
						const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
						if (!__any_sync(0xffffffffu, ov != 0u)) break;
						{


							float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
							float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
							hlo = quad_max(hlo) * ssc;
							hhi = quad_max(hhi) * ssc;
							const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
							const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
							if ((kk == 1)) {
								wgmma_wait<0>();
								float* odw = &o[0][0][0];
#pragma unroll
								for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
								for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
							}
#pragma unroll
							for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
							lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
							cr[0] = nlo; cr[1] = nhi;
							dlo = nlo; dhi = nhi;
							rchk = false;
						}
					}
				}
				}
#undef EXQ

					float* od = &o[0][0][0];
					if constexpr (LSYNCN) {
						if (kk == 0) {
							fence_proxy_async();
							wgsync(wgi);
						}
					}
					if (kk == 0) {
#pragma unroll
						for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
						for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
					}
#pragma unroll
					for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
					wgmma_fence();
					wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);

					wgmma_commit();

			}


			float* od = &o[0][0][0];


					wgmma_wait<0>();
#pragma unroll
					for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
					for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
					for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));



		PROF_TILE;


			if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
			vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
			vdesc_c ^= vdesc_x;

	}
	PROF_DUMP;
	pdl_launch_dependents();

	wgmma_wait<0>();

#pragma unroll
		for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));

	{
		float* od = &o[0][0][0];
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
	}

	m_r[0] = first ? -INFINITY : cr[0];
	m_r[1] = first ? -INFINITY : cr[1];
	l_r[0] = 0.25f * lacc[0];
	l_r[1] = 0.25f * lacc[2];

	}


	bool do_red = true;

	if (L == 1) {


		cp_wait<0>();
		csync<WS, NT>();
		float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
		if (wsub == 1) {
			xs[0] = m_r[0];
			xs[1] = l_r[0];
#pragma unroll
			for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
		}
		csync<WS, NT>();
		if (wsub == 0) {
			const float m1 = xs[0], l1 = xs[1];
			const float mm = fmaxf(m_r[0], m1);
			const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
			const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
			m_r[0] = mm;
			l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
			for (int t = 0; t < 8; ++t) {
				o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
				o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
			}
		} else {
			do_red = false;
		}
	}
	if (M_CL) {
		cp_wait<0>();
		csync<WS, NT>();
		float* PB = reinterpret_cast<float*>(S.k);
		float* PL = PB + L * 16 * 64;

#pragma unroll 1
		for (int ph = 0; ph < 1; ++ph) {
		if (ph == 1) csync<WS, NT>();
		const bool mine = true;
#pragma unroll
		for (int r = 0; r < NROW; ++r) {
			const int mt = r >> 1, hf = r & 1;
			const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
			const int row = j * 16 + hk * 8 + g;
			const float lsum = quad_sum(l_r[r]);
			if (do_red && mine) {
				const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
				if constexpr (L == 1) {
#pragma unroll
					for (int c = 0; c < 2; ++c)
#pragma unroll
						for (int t4 = 0; t4 < 8; t4 += 4)
							*reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
									make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
															o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
				} else {
#pragma unroll
					for (int t = 0; t < 8; ++t) {
						float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
						const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
						*d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
					}
				}
				if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
			}
		}
		}
		csync<WS, NT>();
		cluster_finish<L>(p, S, b, pair, n_keys, chunk);
		return true;
	}
	if (do_red) {
#pragma unroll
	for (int r = 0; r < NROW; ++r) {
		const int mt = r >> 1, hf = r & 1;
		const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
		const int hh = hk * 8 + g;
		const float lsum = quad_sum(l_r[r]);
		const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
		float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
		if constexpr (L == 1) {
#pragma unroll
			for (int c = 0; c < 2; ++c)
#pragma unroll
				for (int t4 = 0; t4 < 8; t4 += 4)
					red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
								 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
		} else {


			const bool odd = tig & 1;
#pragma unroll
			for (int t = 0; t < 8; t += 2) {

				const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
				const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;

				const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
				const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);


				red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
			}
		}
		if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
	}
	}



	const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);

	if (!(mode1 || !mode1)) gpu_fence();
	csync<WS, NT>();
	if ((FLAT && (L == 8)) && M_COOP) {

	} else if (!FLAT && M_COOP) {



		const int split_idx = (int)blockIdx.x;
		int nact = fdiv_i(n_keys + chunk - 1, chunk);
		int R = fdiv_i(L * 16 + nact - 1, nact);


		asm volatile("" : "+r"(nact), "+r"(R));
			if (tid == 0) {



			const int ep = S.sense;
			int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
			const int mine = end - start;
			int old;
			asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");

			if (old + mine == n_keys) {
				p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
				p.ws_cnt[24576 + bp] = ep + 1;
			} else {
				int v;
				SPIN_T0;
				for (;;) {
					asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
					if (v >= n_keys) break;
					SPIN_CHECK;
					__nanosleep(64);
				}
			}
		} else if (tid == 0) {
			atomicAdd(p.ws_cnt + bp, end - start);
			int v;
			SPIN_T0;
			for (int spin = 0;; ++spin) {
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
				if (v >= n_keys) break;
				SPIN_CHECK;

				__nanosleep(64);
			}
		}
		csync<WS, NT>();
		const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
		const int part = tid & 7;
		for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
			const int rr = rbase + (tid >> 3);
			const bool act = rr < r_hi;
			const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
			const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
														 : make_uint4(0, 0, 0, 0);
			float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			float lsum = 0.f;
			sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
			uint4 ov;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 gt = __bfloat1622float2(g2[e]);
				const float s0 = sigm(gt.x), s1 = sigm(gt.y);
				__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
				ow[e] = *reinterpret_cast<uint32_t*>(&r2);
			}
			if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
		}

	} else {
	if (tid == 0) {
		const int mine = end - start;
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");

		S.flag = (old + mine == n_keys);
	}
	csync<WS, NT>();
	if (S.flag) {



	if (p.nc == 1) {
		fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
	} else
	{
		const int part = tid & 7;
		for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
			const int j = rr >> 4, hh = rr & 15;
			float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			float lsum = 0.f;

			const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
			sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
			ss = oct_sum(ss);
			const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
			uint4 ov;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float2 gt = __bfloat1622float2(g2[e]);
				const float s0 = sigm(gt.x), s1 = sigm(gt.y);
				__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
				ow[e] = *reinterpret_cast<uint32_t*>(&r2);
			}
			*reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
		}
	}
	if (tid == 0) p.ws_cnt[bp] = 0;
	if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
	}
	}

	 __syncthreads();
	}
	return true;
}




template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
	const int tid = threadIdx.x;
	pdl_wait();
	const int G = gridDim.x * gridDim.y * gridDim.z;
	const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
	int* cnt = p.ws_cnt + 30000;

	csync<WS, NT>();
	if (tid == 0) {


		cp_wait<0>();
		const int ep = *reinterpret_cast<const volatile int*>(sense_s);
		int* ac = p.ws_cnt + 30020 + (ep & 1);
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");

		if (old + 1 == G) {
			p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
			p.ws_cnt[30022] = ep + 1;

		} else {
			int v;
			SPIN_T0;
			for (;;) {
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
				if (v >= G) break;
				SPIN_CHECK;
				__nanosleep(64);
			}
		}
	} else   if (tid == 0) {
		atomicAdd(cnt, 1);
		int v;
		SPIN_T0;
		for (;;) {
			asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
			if (v >= G) break;
			SPIN_CHECK;
			__nanosleep(64);
		}
	}
	csync<WS, NT>();
	const int pairs = p.Hkv >> 1;
	const int rows = p.B * pairs * L * 16;
	const int R = fdiv_i(rows + G - 1, G);
	const int r_lo = c * R, r_hi = min(rows, r_lo + R);
	const float vscale = __ldg(p.v_scale);
	const int part = tid & 7;
	for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
		const int r = rbase + (tid >> 3);
		const bool act = r < r_hi;
		const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
		const int j = rr >> 4, hh = rr & 15;
		const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
		const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
													 : make_uint4(0, 0, 0, 0);
		float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		float lsum = 0.f;
		sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
		const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		ss += __shfl_xor_sync(0xffffffffu, ss, 4);
		const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
		uint4 ov;
		uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			const float2 gt = __bfloat1622float2(g2[e]);
			const float s0 = sigm(gt.x), s1 = sigm(gt.y);
			__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
			ow[e] = *reinterpret_cast<uint32_t*>(&r2);
		}
		if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
	}

}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
	constexpr int NT = Cfg<L, FLAT>::NT;
	constexpr int STAGES = Cfg<L, FLAT>::STAGES;
	constexpr int IDX_SLOTS = 2 * STAGES;
	extern __shared__ __align__(1024) uint8_t smem_raw[];

	Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
	const int pair = blockIdx.z;
	if (!FLAT) {

		const int split = blockIdx.x, b = blockIdx.y;






		const int seq_ld = __ldg(p.seq_lens + b);
		constexpr bool SPEC = (MODE & 8) != 0;
		int seq = SPEC ? p.max_pages - L : seq_ld;
		for (;;) {
		const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
		const int n_keys = seq + L - lo;
		int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
		chunk = (chunk + 15) & -16;



		if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
			const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;


			chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;

		}
		int start = lo + split * chunk;
		int end = min(seq + L, start + chunk);




		if (start >= end) {
			if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
			if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
				pdl_wait();
				cluster_stage_gate<L>(p, S, b, pair);
				if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
				cp_commit();
				float* PB = reinterpret_cast<float*>(S.k);
				float* PL = PB + L * 16 * 64;
				for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
				for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
				cp_wait<0>();
				__syncthreads();
				cluster_finish<L>(p, S, b, pair, n_keys, chunk);
			}
			return;
		}
		if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
																	chunk, 0, SPEC ? seq_ld : seq))
			return;
		seq = seq_ld;
		}
	}
	if constexpr (FLAT && (L == 8)) {
		if (p.coop && threadIdx.x == 0) {
			cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
			cp_commit();
		}
	}




	int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
	unsigned w0_smid = 0;
	int w0_rank = 0;




	constexpr bool fpart = L == 1;
	if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
		if (threadIdx.x == 32) {
			for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
				mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
				mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
			}
			mbar_fence_init();
		}
	}
	if (threadIdx.x < 32) {
		int run = 0;
		int incl_l = 0, n_l = 0, seq_l = 0;
		for (int b0 = 0; b0 < p.B; b0 += 32) {
			const int b = b0 + (int)threadIdx.x;
			int n = 0;
			if (b < p.B) {
				const int seq = __ldg(p.seq_lens + b);
				const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
				n = seq + L - lo;
				seq_l = seq;
			}
			int incl = n;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) {
				const int t = __shfl_up_sync(0xffffffffu, incl, o);
				if ((int)threadIdx.x >= o) incl += t;
			}
			if (b < p.B) S.cum[b + 1] = run + incl;
			run += __shfl_sync(0xffffffffu, incl, 31);
			incl_l = incl;
			n_l = n;
		}
		if (threadIdx.x == 0) S.cum[0] = 0;
		if (fpart && p.B > 32) {
			__syncwarp();
			if (threadIdx.x == 0) {
				constexpr int SEGKF = (L == 8) ? 600 : 400;
				const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
				int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
				if (SEGKF > 0) {
					auto vmapg = [&](int v) -> int {
						int lo_b = 0, hi_b = p.B - 1;
						while (lo_b < hi_b) {
							const int mid = (lo_b + hi_b + 1) >> 1;
							if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
						}
						return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
					};
					csg = vmapg(csg);
					ceg = vmapg(ceg);
				}
				int b = 0, n = 0;
				while (S.cum[b + 1] <= csg) ++b;
				for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
					S.seg[n][0] = b;
					S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
					S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
					++n;
				}
				S.nseg = n;
				S.fcs = csg;
				S.fce = ceg;
			}
		} else if (fpart) {
			const unsigned FULL = 0xffffffffu;
			const int lane_f = (int)threadIdx.x;
			constexpr int SEGKF = (L == 8) ? 600 : 400;
			const int excl = incl_l - n_l;
			const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
			const int cf = blockIdx.x, Gf = gridDim.x;
			int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
			if (SEGKF > 0) {
				const int vstart = excl + lane_f * SEGKF;
				const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
				const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
				const int bs = 31 - __clz(ms), be = 31 - __clz(me);
				const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
				csf = min(csf - bs * SEGKF, is);
				cef = min(cef - be * SEGKF, ie);
			}

			const bool in = lane_f < p.B && incl_l > csf && excl < cef;
			const unsigned mi = __ballot_sync(FULL, in);
			const int rank = __popc(mi & ((1u << lane_f) - 1u));
			if (in && rank < MAXSEG) {
				S.seg[rank][0] = lane_f;
				S.seg[rank][1] = max(csf, excl) - excl;
				S.seg[rank][2] = min(cef, incl_l) - excl;
			}
			if (lane_f == 0) {
				S.nseg = min(__popc(mi), MAXSEG);
				S.fcs = csf;
				S.fce = cef;
			}
			if (mi != 0u && csf < cef) {
				const int b0 = __ffs(mi) - 1;
				const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
				const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
				const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
				const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
				if (cend > s0) {
					const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
					const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
					const long long l0 = e0 >> 5, l1 = e1 >> 5;
					if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
				}
			}
		}
	}
	__syncthreads();
	const int64_t T0 = S.cum[p.B];



	constexpr int SEGK = (L == 8) ? 600 : 400;
	const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
	const int c = blockIdx.x, G = gridDim.x;

	const int cpart = c;
	int cs, ce;
	if constexpr (fpart) {
		cs = S.fcs;
		ce = S.fce;
	} else {
		cs = (int)((int64_t)cpart * T / G);
		ce = (int)((int64_t)(cpart + 1) * T / G);
	}


	int vc = c;


	if (!fpart) {
		auto vmap = [&](int v) -> int {
			int lo_b = 0, hi_b = p.B - 1;
			while (lo_b < hi_b) {
				const int mid = (lo_b + hi_b + 1) >> 1;
				if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
			}
			return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
		};
		cs = vmap(cs);
		ce = vmap(ce);
	}
	if (cs >= ce) {
		if constexpr (L == 8) {
			if (p.coop) {
				if constexpr (Cfg<L, FLAT>::WS) {
					if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
				} else {
					flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
				}
			}
		}
		return;
	}



	if (threadIdx.x == 0 && !fpart) {
		int b = 0, n = 0;
		while (S.cum[b + 1] <= cs) ++b;
		for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
			S.seg[n][0] = b;
			S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
			S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
			++n;
		}
		S.nseg = n;
	}
	if (!fpart) __syncthreads();
	const int nseg = S.nseg;
	auto run_segments = [&](auto role) {
		constexpr int R = decltype(role)::value;
		int tb = 0;
#pragma unroll 1
		for (int k = 0; k < nseg; ++k) {
			const int b = S.seg[k][0];
			const int seq = __ldg(p.seq_lens + b);
			const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
			const int n_keys = seq + L - lo;
			const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;

			if (s0 < s1) {
				segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
														0, 0,
														L == 1 && Cfg<L, FLAT>::WS && k == 0);
				tb += (s1 - s0 + TILE - 1) / TILE;
			}

		}

  };
	if constexpr (Cfg<L, FLAT>::WS) {

		if (threadIdx.x >= Cfg<L, FLAT>::NT) {
			asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
			run_segments(std::integral_constant<int, 1>());
		} else {
			asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
			run_segments(std::integral_constant<int, 2>());
			if constexpr (L == 8) {
				if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
			}
		}
	} else {
		run_segments(std::integral_constant<int, 0>());
		if constexpr (FLAT && (L == 8)) {
			if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
		}
	}
}

}

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
	Params p = p0;
	static bool init = false;
	const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
	const int sm = p.flat ? sm_f : sm_n;
	static int occ_c = 0, occ_f = 0, nsm = 0;
	static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
	typedef void (*KernFn)(const Params);

	static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
															 attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
	static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
	static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
	static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
	if (!init) {
		for (int m = 1; m < 4; ++m)
			cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		for (int m = 1; m < 4; m += 2) {
			cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
			cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		}
		cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
		cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
		cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
		init = true;
	}

	Params q = p;
	if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
	const bool cl = cs > 1;
	KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
	if (!p.flat && !cl) {


		const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
																		: (long long)p.max_pages * p.P;
		if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
	}

	if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
		const bool one = kern != kn[q.coop ? 3 : 1];
		kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
	}
	if (q.coop && !p.flat && !cl) {

		int occ_k = occ_c;
		KernFn plain = kn[1];
		if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
		if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
		if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
		if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
			q.coop = 0;
			kern = plain;
		}
	}
	if (cl || pdl) {


		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = grid;
		cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
		cfg.dynamicSmemBytes = sm;
		cfg.stream = stream;
		cudaLaunchAttribute attr[2];
		int na = 0;
		if (cl) {
			attr[na].id = cudaLaunchAttributeClusterDimension;
			attr[na].val.clusterDim.x = cs;
			attr[na].val.clusterDim.y = 1;
			attr[na].val.clusterDim.z = 1;
			++na;
		}
		if (pdl) {
			attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			attr[na].val.programmaticStreamSerializationAllowed = 1;
			++na;
		}
		cfg.attrs = attr;
		cfg.numAttrs = na;
		cudaLaunchKernelEx(&cfg, kern, q);
	} else {
		kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
	}
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
																	 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
																	 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);


void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
				 torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
				 torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
				 torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
				 int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
				 std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
				 int64_t tma) {
	Params p;
	p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
	p.seq_lens = seq_lens.data_ptr<int>();
	p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
	p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
	p.page_table = page_table.data_ptr<int>();
	p.k_scale = k_scale.data_ptr<float>();
	p.v_scale = v_scale.data_ptr<float>();
	p.inv_freq = inv_freq.data_ptr<float>();
	p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	p.ws_acc = ws_acc.data_ptr<float>();
	p.ws_l = ws_l.data_ptr<float>();
	p.ws_cnt = ws_cnt.data_ptr<int>();
	p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
	TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
	TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
	p.lp = 0;
	while ((1 << p.lp) < P) ++p.lp;
	p.max_pages = (int)page_table.size(1);
	p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
	p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
	TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
	p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
	p.cs = (int)cs; p.ncl = (int)ncl;
	p.ld_qkv = (int)qkv.size(-1);
	p.row_bytes = (int)(Hkv * 64);
	TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
	p.lrb = 0;
	while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
	p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
	TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
	TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
	TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
	TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
	p.scale_log2 = (float)scale_log2;
	dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	p.coop = (int)((tma >> 1) & 1);
	const bool pdl = ((tma >> 16) & 1);
	if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
	else launch<8>(p, grid, stream, (int)cs, pdl);
}
''')
ALT_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""
_alt_MOD = None
_alt_INV_FREQ = {}
_alt_WS = {}
_alt_NUM_SMS = {}
def _alt_cached(cache, key, make):
 value = cache.get(key)
 if value is None:
  value = make()
  cache[key] = value
 return value
_alt_TUNED = {
 (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
 (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
 }
def _alt_build(tag="", flags=()):
 from torch.utils.cpp_extension import load_inline
 return load_inline(
  name=f"okc_attn_v298{tag}_90a",
  cpp_sources=ALT_CPP_SRC,
  cuda_sources=ALT_CUDA_SRC,
  functions=["run"],
  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
  "--expt-relaxed-constexpr", "-Xcompiler", "-fvisibility=hidden", *flags], extra_cflags=["-fvisibility=hidden"],
  verbose=False,
  )
def _alt_module():
 global _alt_MOD
 if _alt_MOD is None:
  _alt_MOD = _alt_build()
 return _alt_MOD
def _alt_inv_freq(theta, device, n_pairs=ALT_HEAD_DIM // 2):
 def make():
  if theta:
   t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
  else:
   t = torch.zeros(n_pairs, device=device)
  return t.float().contiguous()
 return _alt_cached(_alt_INV_FREQ, (float(theta), str(device), n_pairs), make)
def _alt_workspace(n_rows, device):
 key = str(device)
 ws = _alt_WS.get(key)
 if ws is None or ws[0].numel() < n_rows * ALT_HEAD_DIM:
  n = max(n_rows, ALT_WORKSPACE_MIN_ROWS)
  ws = (torch.zeros(n * ALT_HEAD_DIM, dtype=torch.float32, device=device),
   torch.zeros(n, dtype=torch.float32, device=device),
   torch.zeros(n, dtype=torch.int32, device=device))
  _alt_WS[key] = ws
 return ws
def _alt_num_sms(device):
 return _alt_cached(_alt_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)
def _alt_splits(tiles, quota):
 return max(1, min(tiles, quota))
def _alt_copies(n, cap):
 return max(1, min(n, cap))
def _alt_headroom(target):
 return (target * ALT_PLAN_HEADROOM_NUM) // ALT_PLAN_HEADROOM_DEN
def _alt_plan(B, pairs, L, window, max_pages, P, device):
 sms = _alt_num_sms(device)
 target = 2 * sms
 if not window and 1 < B <= ALT_MAX_BATCH:
  return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
 keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
 tiles = max(1, (keys_max + ALT_TILE_KEYS - 1) // ALT_TILE_KEYS)
 reqs = B * pairs
 if not window:
  if L == 8:
   n = _alt_splits(tiles, _alt_headroom(target) // reqs)
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 8))
  n = _alt_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 4), coop=0)
 if L == 1 and reqs < 24:
  n = _alt_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 if L == 8 and reqs < 16:
  n = _alt_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if L == 8 and reqs >= 16:
  n = _alt_splits(tiles, (target if reqs >= 24 else sms) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if reqs >= 24:
  n = _alt_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 cs = 16
 limit = 2 * sms if L == 1 else sms
 if L == 8 and target == sms:
  limit = (sms * 15) // 16
 while cs > 4 and reqs * cs > limit:
  cs //= 2
 ncl = 1
 while cs * ncl > tiles and cs > 4:
  cs //= 2
 if cs * ncl > tiles or cs < 4:
  n = _alt_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_alt_copies(n, 4))
 return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_alt_copies(ncl, 4))
def _alt_launch(data, dbg=None, _mod=None, pdl=None, **override):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 qkv = data["qkv"]
 device = qkv.device
 pairs = hkv // 2
 window = cfg["window"]
 page_table = data["page_table"]
 out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
 plan = _alt_plan(B, pairs, L, window, page_table.shape[1], P, device)
 tuned = _alt_TUNED.get((B, L, bool(window), pairs))
 if tuned and not override:
  override = tuned
 if override:
  plan = dict(plan, **override)
  if "cs" in override and override["cs"] > 1:
   plan["flat"] = 0
   if "ncl" not in override:
    plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
   plan["n_splits"] = plan["cs"] * plan["ncl"]
   if "nc" not in override:
    plan["nc"] = _alt_copies(plan["ncl"], 4)
  elif "n_splits" in override and "nc" not in override:
   plan["nc"] = 1 if plan["flat"] else _alt_copies(plan["n_splits"], 4)
 n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
 if flat:
  coop = int(plan.get("coop", int(L == 8 and
   n_splits * pairs <= 2 * _alt_num_sms(device))))
 else:
  coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
   int(n_splits * B * pairs <= 2 * _alt_num_sms(device))))
 use_pdl = bool(pdl)
 tma = int(plan.get("tma", 0)) | (coop << ALT_COOP_BIT) | (int(use_pdl) << ALT_PDL_BIT)
 if flat or cs <= 1:
  cs, ncl = 0, 1
 ws_acc, ws_l, ws_cnt = _alt_workspace(B * pairs * nc * L * ALT_Q_HEADS_PER_PAIR, device)
 scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * ALT_LOG2E
 (_mod or _alt_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
  data["k_scale"], data["v_scale"], _alt_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
  dbg, cs, ncl, tma)
 return out
def _alt_supported(cfg):
 P = cfg["page_size"]
 return (cfg["head_dim"] == ALT_HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
  and cfg["q_len"] in ALT_SUPPORTED_Q_LENS and cfg["batch"] <= ALT_MAX_BATCH and P > 0 and (P & (P - 1)) == 0
  and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= ALT_MAX_REQUEST_PAIRS)
def _alt_fits(data):
 cfg = data["config"]
 out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
 return (data["qkv"].numel() < ALT_INDEX_LIMIT and data["page_table"].numel() < ALT_INDEX_LIMIT
  and out_elems < ALT_INDEX_LIMIT)
_ALT_ROUTES = {(16, 'full', 1), (32, 'full', 1)}
_alt_prev_le8 = _Akernel_fn_le8
def _alt_le8(data):
 cfg = data["config"]
 if ((cfg["batch"], "sliding" if cfg.get("window") else "full", cfg["q_len"]) in _ALT_ROUTES
  and _alt_supported(cfg) and _alt_fits(data)):
  return _alt_launch(data)
 return _alt_prev_le8(data)
_Akernel_fn_le8 = _alt_le8
_alt_prev_A_mod = _A_mod
_ALT_BUILT = []
def _A_mod():
 if not _ALT_BUILT:
  _alt_module(); _ALT_BUILT.append(1)
 return _alt_prev_A_mod()
def _Akernel_fn(data):
 cfg = data["config"]
 L = cfg["q_len"]
 if L <= 8:
  return _Akernel_fn_le8(data)
 B = cfg["batch"]
 qkv = data["qkv"].view(B, L, -1)
 loc = data["cache_loc"].view(B, L)
 pos = data["positions"].view(B, L) if "positions" in data else None
 outs = []
 for j in range(0, L, 8):
  lc = min(8, L - j)
  sub = dict(data)
  sub["config"] = {**cfg, "q_len": lc}
  sub["qkv"] = qkv[:, j:j + lc].contiguous().view(B * lc, -1)
  sub["cache_loc"] = loc[:, j:j + lc].contiguous().reshape(-1)
  if pos is not None:
   sub["positions"] = pos[:, j:j + lc].contiguous().reshape(-1)
  sub["cache_seqlens"] = data["cache_seqlens"] - (L - j - lc)
  if "seq_lens" in data:
   sub["seq_lens"] = data["seq_lens"] + j
  if "cu_seqlens_q" in data:
   sub["cu_seqlens_q"] = torch.arange(0, B * lc + 1, lc, dtype=torch.int32, device=qkv.device)
  if "scheduler_metadata" in data:
   sub["scheduler_metadata"] = None
  outs.append(_Akernel_fn_le8(sub))
 return torch.cat(outs, dim=1)
_DK_PR = True
def kernel_fn(data, state):
 global _PDL_MASK, _PG_TRIG, _PG_MOE, _PG_UNPS
 cfg = data["config"]
 tokens = cfg["tokens"]
 _PDL_MASK = _pgv("mask", tokens)
 _PG_TRIG = {1: _pgv("trig_qkv", tokens), 2: _pgv("trig_o", tokens), 4: _pgv("trig_pool", tokens), 16: _pgv("trig_unp", tokens)}
 _PG_MOE = _pgv("moe", tokens)
 _PG_UNPS = _pgv("unps", tokens)
 _OM8_WIN[0] = bool(cfg.get("window"))
 _A_mod().attn_pdl(int(_pgv("attn_s" if cfg.get("window") else "attn_f", tokens)))
 rk().rk_pdl(int(_pgv("rk", tokens)))
 _b1, _b2 = bool(_pgv("bnd1", tokens)), bool(_pgv("bnd2", tokens))
 dev = data["attn_input"].device
 small = tokens <= 8
 lt = state["lt"]
 qkv = _lt(data["attn_input"], "qkv_gate", 2304, lt) if tokens > BF_MAX_T else None
 if qkv is None:
  qkv = _bf(data["attn_input"], "qkv_gate", 2304, state["bf2"]) if (tokens <= BF_MAX_T or 112 < tokens <= 128) else torch.mm(data["attn_input"], state["qkv_gate"].t())
 if tokens == 1:
  _cpkpf(state, 0, cfg)
 elif 2 <= tokens <= 8:
  _cpkpf8(state, cfg)
 elif 9 <= tokens <= 32:
  _dpf(state, 0, cfg, tokens)
 o = _Akernel_fn({**data, "qkv": qkv}).view(tokens, HQ * HD)
 attn_output = _lt(o, "o", HIDDEN, lt) if tokens > BF_MAX_T else None
 if attn_output is None:
  attn_output = _bf(o, "o", HIDDEN, state["bf2"]) if tokens <= BF_MAX_T else torch.mm(o, state["o"].t())
 if tokens == 1:
  _cpkpf(state, 1, cfg)
 elif 9 <= tokens <= 32:
  _dpf(state, 1, cfg, tokens)
 _r = _bnd_fx(state["attn_boundary"], data["stream"], attn_output, small, 1, True) if _b1 else None
 ffn_input, stream, router_input = _r if _r is not None else _bnd(state["attn_boundary"], data["stream"], attn_output, small, _b1)
 topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
 local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 p = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 _ew_now = False
 _rn = False
 _upf = False
 if small and tokens >= 2 and _DK_PR:
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):
   ffn_pre = torch.zeros((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
  y = _bf(ffn_input, "pool_router", D_EXPERT + 2 * N_EXPERTS, state["bf2"])
  if _DM_EW2 and tokens >= 5 and _dvm_on(tokens, state["sib"]):
   _ew_now = 2
   _idf = state["sib"]["vm_ctr"][516:517]
   al = _sib_align(local_ids, tokens, state["sib"], ra=lambda TT, meta, sr, rp, fl, ss: rk().ra_proute_f(
    y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids, meta, sr, rp, fl, ss,
    TT, RMS_EPS, ROUTER_MULT, ROUTE_EPS, 1, _idf))
  else:
   al = _sib_align(local_ids, tokens, state["sib"], ra=lambda TT, meta, sr, rp, fl, ss: rk().ra_proute(
    y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids, meta, sr, rp, fl, ss,
    TT, RMS_EPS, ROUTER_MULT, ROUTE_EPS, 1))
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   ffn_pre.record_stream(main_stream)
 elif small:
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  _rn = bool(_DM_RN and tokens == 1 and _DM_EW and _dvm_on(tokens, state["sib"]) and _VM_T.get("RN", 0) and _VM_TMAXM >= 1)
  expert_input = _cpk_run(ffn_input.contiguous(), "pooler", D_EXPERT, state["bf2"],
   nrm=(state["pre_expert_w"], state["sib"]["vm_ctr"][520:521].view(torch.float32))) if _rn else None
  if expert_input is None:
   _rn = False
   expert_input = _bf(ffn_input, "pooler", D_EXPERT, state["bf2"])
  ffn_pre = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
  with torch.cuda.stream(side_stream):
   logits = torch.empty((8, tokens, N_EXPERTS), dtype=torch.float32, device=dev)
   rk().router_f32(router_input.contiguous(), state["router"], logits, ffn_pre)
   global _RA_E
   if _RA_E is None:
    _RA_E = torch.empty(0, dtype=torch.float32, device=dev)
   if _ra_mode(tokens) == "s8":
    al = _sib_align(local_ids, tokens, state["sib"], ra=lambda TT, meta, sr, rp, fl, ss: rk().ra8(
     logits, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids, meta, sr, rp, fl, ss, TT,
     ROUTER_MULT, ROUTE_EPS))
   else:
    if _rn and _DM_RNF and tokens == 1:
     _route8f_kernel[(tokens,)](logits, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
      state["sib"]["vm_ctr"][516:517], tokens, MULT=ROUTER_MULT, EPS=ROUTE_EPS, NR=N_EXPERTS, num_warps=4)
    else:
     _route8_kernel[(tokens,)](logits, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
      tokens, MULT=ROUTER_MULT, EPS=ROUTE_EPS, NR=N_EXPERTS, num_warps=4)
    al = _sib_align(local_ids, tokens, state["sib"])
  if _UNP:
   if not torch.cuda.is_current_stream_capturing():
    ffn_pre.record_stream(side_stream)
  _ew_now = bool(_DM_EW and _dvm_on(tokens, state["sib"]))
  if _ew_now:
   main_stream.wait_stream(side_stream)
  if _rn:
   p = expert_input
  else:
   rk().rmsg(expert_input, state["pre_expert_w"], p, RMS_EPS)
  if not _ew_now:
   main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for t_ in (logits, topk_weights, topk_ids, local_ids) + tuple(al[:3]):
    t_.record_stream(main_stream)
 else:
  if tokens <= BF_MAX_T:
   y = _bf(ffn_input, "pool_router", D_EXPERT + 2 * N_EXPERTS, state["bf2"])
   al = _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
  else:
   y = _lt(ffn_input, "pool_router", D_EXPERT + 2 * N_EXPERTS, lt, f32=True)
   if y is None:
    y = torch.mm(ffn_input, state["pool_router"].t(), out_dtype=torch.float32)
   al = _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
 _sib_get_ext().set_g1plain(True)
 if _dvm_on(tokens, state["sib"]):
  _upf = bool(_rn and _DM_UP and tokens == 1 and _UNP and state["sib"]["vm_grid"] >= 128 and "unpooler_slice" in state)
  expert_output = _vm_kernel_fn(None, state["sib"], p, local_ids, topk_weights, tokens, 0, NLOCAL, ew=_ew_now,
   rn=state["sib"]["vm_ctr"][520:521].view(torch.float32) if _rn else None,
   wu=state["unpooler_slice"] if _upf else None, uo=ffn_pre if _upf else None)
  if al is not None and al[8]:
   _sib_get_ext().clear_fa()
 elif _dm_vb_on(tokens, state["sib"]):
  expert_output = _vb_kernel_fn(None, state["sib"], p, local_ids, topk_weights, tokens, 0, NLOCAL)
  if al is not None and al[8]:
   _sib_get_ext().clear_fa()
 else:
  expert_output = _sib_compute(p, topk_weights, al, state["sib"])
 _sib_get_ext().set_g1plain(False)
 if small and _UNP and _upf:
  ffn_output = ffn_pre
 elif small and _UNP:
  ffn_output = ffn_pre
  tn = 8
  ks, S, cps, rs = _UNPC
  if _vk_unps(expert_output, ffn_output, state["bf2"]) is None and _cpk_run(expert_output.contiguous(), "unpooler", UNPOOL_SLICE, state["bf2"], out=ffn_output, ldo=HIDDEN) is None:
   _B_ext.ck(expert_output.contiguous(), state["bf2"]["p_unpooler"][:UNPOOL_SLICE // 64], ffn_output, UNPOOL_SLICE, D_EXPERT, tn, ks, S,
    _B_smem_ns(tn, ks, S, cps, rs, 1, 0), rs, 1, (HIDDEN << 8) | (4 if _PG_UNPS else 0) | _PG_TRIG.get(16, 0))
 else:
  ffn_output = _lt(expert_output, "unpooler", HIDDEN, lt) if tokens > BF_MAX_T else None
  if ffn_output is None:
   ffn_output = _bf(expert_output, "unpooler", HIDDEN, state["bf2"]) if tokens <= BF_MAX_T else torch.mm(expert_output, state["unpooler"].t())
 if 9 <= tokens <= 32:
  _dpf_join(state)
 _r = _bnd_fx(state["ffn_boundary"], stream, ffn_output, False, 2, False) if _b2 else None
 next_attn_input, stream, _ = _r if _r is not None else _bnd(state["ffn_boundary"], stream, ffn_output, False, _b2)
 return next_attn_input, stream, topk_ids
 # Third-party code: notice [1] at the top of the file.
_K_cpk_gemv = r'''template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX, ((OPT >> 17) & 7)) cpk_gemv(
		const int4* __restrict__ wp, const __nv_bfloat16* x, void* outp,
		const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
		uint32_t U0, uint32_t U1, int ldo, const float* nw, float* nss) {
	cpk_body<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>(wp, x, outp, esc, m_arg, N_arg, K_arg, WR_arg,
			WK_arg, KU_arg, T0, T1, U0, U1, ldo, nw, nss);
}'''
_K_cpk_gemv_r56 = _derive(_K_cpk_gemv, [
 (r'''& 7)) cpk_gemv''', r'''cpk_gemv_r56'''),
 (r'''NTMAX, ((OPT >> 17''', r'''56'''),
 (r'''__launch_bounds__''', r'''__maxnreg__'''),
 ])
_CPK_TPL = (r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define CPK_D __device__ __forceinline__

CPK_D int4 cpk_ldw(const int4* p) {
	int4 v;
	asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
							 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

CPK_D uint4 cpk_ldx(const void* p) {
	uint4 v;
	asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

CPK_D uint4 cpk_ldx_nc(const void* p) {
	uint4 v;
	asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

CPK_D uint32_t cpk_lde(const uint32_t* p) {
	uint32_t v;
	asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
	return v;
}

CPK_D void cpk_cp16(void* sdst, const void* gsrc) {
	const uint32_t d = (uint32_t)__cvta_generic_to_shared(sdst);
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(gsrc) : "memory");
}
CPK_D void cpk_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
CPK_D void cpk_cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
CPK_D void cpk_cp_wait_n(int n) {
	switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
		default: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
	}
}
CPK_D int4 cpk_lds4(const int4* p) {
	int4 v;
	const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
	asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}
CPK_D uint4 cpk_ldsu4(const void* p) {
	uint4 v;
	const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
	return v;
}

CPK_D uint32_t cpk_prmt(uint32_t a, uint32_t b, uint32_t s) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
	return d;
}

CPK_D void cpk_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

CPK_D void cpk_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
	const uint32_t cm = C & 0x77777777u;
	const uint32_t hlo = cpk_prmt(T0, T1, cm);
	const uint32_t hhi = cpk_prmt(T0, T1, cm >> 16);
	a[0] = cpk_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
	a[1] = cpk_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
	a[2] = cpk_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
	a[3] = cpk_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

__device__ __noinline__ void cpk_never(void* p) { asm volatile("trap;"); }

CPK_D void cpk_order_point(int m, void* p) {
	uint32_t t;
	asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
	if ((t & (uint32_t)m) == 0x7fffffffu) cpk_never(p);
}

CPK_D uint32_t cpk_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

CPK_D uint32_t cpk_rank() {
	uint32_t r;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
	return r;
}

CPK_D uint32_t cpk_mapa(uint32_t a, uint32_t rank) {
	uint32_t d;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
	return d;
}

CPK_D void cpk_mbar_init(uint32_t bar, uint32_t count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

CPK_D void cpk_mbar_expect(uint32_t bar, uint32_t tx) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

CPK_D void cpk_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
CPK_D void cpk_cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
CPK_D void cpk_cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

CPK_D void cpk_st_async4(uint32_t ra, float4 v, uint32_t rbar) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
							 ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

CPK_D bool cpk_mbar_try(uint32_t bar) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
							 " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
	return ok != 0;
}

CPK_D uint64_t cpk_gtime() {
	uint64_t t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

CPK_D void cpk_wait_bar(uint32_t bar) {
	if (cpk_mbar_try(bar)) return;
	const uint64_t t0 = cpk_gtime();
	while (!cpk_mbar_try(bar))
		if (cpk_gtime() - t0 > 20000000ull) __trap();
}

CPK_D void cpk_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

CPK_D float4 cpk_shfl_xor4(const float4& v, int o) {
	return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
										 __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

CPK_D void cpk_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
CPK_D void cpk_store(float* p, float v) { *p = v; }

template <int FMT> struct CpkFmt;
template <> struct CpkFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpkFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpkFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpkFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
CPK_D void cpk_decode(const int4 (&w)[CpkFmt<FMT>::NL], uint32_t (&A)[CpkFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
									 uint32_t U0, uint32_t U1) {
	if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
		for (int l = 0; l < CpkFmt<FMT>::NL; ++l) {
			A[4 * l + 0] = (uint32_t)w[l].x;
			A[4 * l + 1] = (uint32_t)w[l].y;
			A[4 * l + 2] = (uint32_t)w[l].z;
			A[4 * l + 3] = (uint32_t)w[l].w;
		}
	} else {
#pragma unroll
		for (int h = 0; h < CpkFmt<FMT>::NA; ++h) {
			const int4* u = w + 3 * h;
			const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
			cpk_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
			cpk_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
			cpk_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
			cpk_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
		}
	}
}

template <int NR>
CPK_D void cpk_patch(uint32_t (&A)[NR], uint32_t e) {
	const uint32_t reg = (e >> 8) & 31u;
	const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
	for (int r = 0; r < NR; ++r)
		if (reg == (uint32_t)r) A[r] ^= xr;
}

template <class Emit>
CPK_D void cpk_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
	for (int idx = tid; idx < NI; idx += nt) {
		float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
		for (int p = 0; p < P; ++p) cpk_add4(v, src[(size_t)p * PSTR + idx]);
		emit(idx, v);
	}
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__device__ __forceinline__ void cpk_body(
		const int4* __restrict__ wp, const __nv_bfloat16* x, void* outp,
		const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
		uint32_t U0, uint32_t U1, int ldo, const float* nw = nullptr, float* nss = nullptr) {
	constexpr bool NRM = (OPT & (1 << 21)) != 0;
	const int m = CM ? CM : m_arg;
	const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
	const int LDO = ldo ? ldo : N;
	const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
	constexpr int NL = CpkFmt<FMT>::NL, NA = CpkFmt<FMT>::NA;
	constexpr bool C12 = FMT == 1 || FMT == 3;
	constexpr bool HILO = FMT >= 2;
	constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
	constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
	constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
	constexpr int PRE = (OPT >> 13) & 7;
	constexpr bool XS = (OPT & 65536) != 0;
	static_assert(PRE == 0 || (DIAG == 0 && (OPT & 2) && (OPT & 32) && (OPT & 1) == 0), "prologue needs the plain PDL path");
	static_assert(!XS || (DIAG == 0 && (OPT & 2) && (OPT & 32)), "x staging needs in-loop x after the wait");
	using OutT = typename std::conditional<HILO || ((OPT & 256) != 0), float, __nv_bfloat16>::type;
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
		const uint32_t bar = cpk_smem_u32(&s_bar);
		if constexpr ((OPT & 64) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		uint32_t rank = 0, my_e = 0xFFFFFFFFu;
		if constexpr (!(OPT & 1)) {
		if constexpr (PUSH) {
			rank = cpk_rank();
			if (rank == 0 && tid == 0) {
				const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
				cpk_mbar_init(bar, 1);
				cpk_mbar_expect(bar, parts * RT * TV * 128u);
				cpk_fence_init();
			}
			cpk_cl_arrive();
		}

		if constexpr (C12 && !RO) my_e = cpk_lde(esc + (size_t)gw * 32 + lane);

		}

		const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
		const size_t sstride = (size_t)G * (RT * NL * 32);
		const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

		int4 w[ST][RT][NL];
		uint4 xv[ST][MT][2];
		constexpr int UNIT = RT * NL * 32;
		const size_t prolog_bytes = (size_t)NW * PRE * UNIT * 16;
		const size_t xs_bytes = XS ? (size_t)m * K * 2 : 0;
		int4* psm = reinterpret_cast<int4*>(smem) + (size_t)warp * (PRE * UNIT) + lane;
		const unsigned char* xsm = smem + prolog_bytes;
		unsigned char* red_smem = smem + prolog_bytes + xs_bytes;
		auto loadx = [&](int slot, int s) {
			if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
				for (int n = 0; n < MT; ++n) {
					const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
					xv[slot][n][0] = (OPT & 512) ? cpk_ldx_nc(xp) : cpk_ldx(xp);
					xv[slot][n][1] = (OPT & 512) ? cpk_ldx_nc(xp + 8) : cpk_ldx(xp + 8);
				}
			}
		};
		auto load = [&](int slot, int s, bool wx) {
#pragma unroll
			for (int j = 0; j < RT; ++j)
#pragma unroll
				for (int l = 0; l < NL; ++l) w[slot][j][l] = cpk_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
			if (wx) loadx(slot, s);
		};
		if constexpr (PRE > 0) {
#pragma unroll
			for (int u = 0; u < PRE; ++u) {
#pragma unroll
				for (int j = 0; j < RT; ++j)
#pragma unroll
					for (int l = 0; l < NL; ++l)
						cpk_cp16(psm + u * UNIT + (j * NL + l) * 32, wq + (size_t)u * sstride + (j * NL + l) * 32);
			cpk_cp_commit();
			}
#pragma unroll
			for (int s = 0; s < ST; ++s) if (PRE + s < KU) load(s, PRE + s, false);
			asm volatile("griddepcontrol.wait;" ::: "memory");
		} else {
#pragma unroll
			for (int s = 0; s < ST; ++s) load(s, s, (OPT & 32) == 0);
			if constexpr ((OPT & 32) != 0) asm volatile("griddepcontrol.wait;" ::: "memory");
		}
		if constexpr (XS) {
			const size_t xn = (size_t)m * K * 2 / 16;
			const int4* xg = reinterpret_cast<const int4*>(x);
			int4* xd = reinterpret_cast<int4*>(smem + prolog_bytes);
			for (size_t i = tid; i < xn; i += nt) cpk_cp16(xd + i, xg + i);
			cpk_cp_commit();
		}
		if constexpr (XS) { cpk_cp_wait_all(); __syncthreads(); }
		if constexpr (PRE == 0 && (OPT & 32) != 0) {
#pragma unroll
			for (int s = 0; s < ST; ++s) loadx(s, s);
		}
		if constexpr (!(OPT & 4)) cpk_order_point(m, outp);
		if constexpr (OPT & 1) {
		if constexpr (PUSH) {
			rank = cpk_rank();
			if (rank == 0 && tid == 0) {
				const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
				cpk_mbar_init(bar, 1);
				cpk_mbar_expect(bar, parts * RT * TV * 128u);
				cpk_fence_init();
			}
			cpk_cl_arrive();
		}

		if constexpr (C12 && !RO) my_e = cpk_lde(esc + (size_t)gw * 32 + lane);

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

		if constexpr (PRE > 0) {
#pragma unroll
			for (int u = 0; u < PRE; ++u) {
				uint32_t b[MT][8];
#pragma unroll
				for (int n = 0; n < MT; ++n) {
					uint4 xu, xv2;
					if constexpr (XS) {
						const unsigned char* xp = xsm + ((size_t)min(n * 8 + (lane >> 2), m - 1) * K + (size_t)(c0 + u) * 64 + (lane & 3) * 16) * 2;
						xu = cpk_ldsu4(xp); xv2 = cpk_ldsu4(xp + 16);
					} else {
						const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + u * 64;
						xu = cpk_ldx(xp); xv2 = cpk_ldx(xp + 8);
					}
					b[n][0]=xu.x; b[n][1]=xu.y; b[n][2]=xu.z; b[n][3]=xu.w;
					b[n][4]=xv2.x; b[n][5]=xv2.y; b[n][6]=xv2.z; b[n][7]=xv2.w;
				}
				if constexpr (!XS) cpk_cp_wait_n(PRE - 1 - u);
				int4 ws[RT][NL];
#pragma unroll
				for (int j = 0; j < RT; ++j)
#pragma unroll
					for (int l = 0; l < NL; ++l) ws[j][l] = cpk_lds4(psm + u * UNIT + (j * NL + l) * 32);
				uint32_t A[RT][NA * 16];
#pragma unroll
				for (int j = 0; j < RT; ++j) cpk_decode<FMT>(ws[j], A[j], T0, T1, U0, U1);
				if constexpr (C12) {
#pragma unroll
					for (int j = 0; j < RT; ++j) {
						const uint32_t useq = (uint32_t)(u * RT + j);
						if ((nxt >> 18) == useq) {
							do {
								if (lane == (int)((nxt >> 13) & 31u)) cpk_patch<NA * 16>(A[j], nxt);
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
							cpk_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
							if constexpr (HILO) cpk_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
						}
			}
		}

#pragma unroll 1
		for (int i = PRE; i < KU; i += ST) {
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
					if (si + ST < KU) load(s, si + ST, true);
					if constexpr (!(OPT & 4)) cpk_order_point(m, outp);
				} else {
					uint32_t b[MT][8];
#pragma unroll
					for (int n = 0; n < MT; ++n) {
						if constexpr (NOX) {
#pragma unroll
							for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
						} else if constexpr (OPT & 2) {
							uint4 u, v;
							if constexpr (XS) {
								const unsigned char* xp = xsm + ((size_t)min(n * 8 + (lane >> 2), m - 1) * K + (size_t)(c0 + si) * 64 + (lane & 3) * 16) * 2;
								u = cpk_ldsu4(xp); v = cpk_ldsu4(xp + 16);
							} else {
								const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
								u = (OPT & 512) ? cpk_ldx_nc(xp) : cpk_ldx(xp); v = (OPT & 512) ? cpk_ldx_nc(xp + 8) : cpk_ldx(xp + 8);
							}
							b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
							b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
						} else {
							b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
							b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
						}
					}
					uint32_t A[RT][NA * 16];
#pragma unroll
					for (int j = 0; j < RT; ++j) cpk_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
					if (si + ST < KU) load(s, si + ST, true);
					if constexpr (!(OPT & 4)) cpk_order_point(m, outp);
					if constexpr (C12) {
#pragma unroll
						for (int j = 0; j < RT; ++j) {
							const uint32_t useq = (uint32_t)(si * RT + j);
							if ((nxt >> 18) == useq) {
								do {
									if (lane == (int)((nxt >> 13) & 31u)) cpk_patch<NA * 16>(A[j], nxt);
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
									cpk_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
									if constexpr (HILO) cpk_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
								}
							}
				}
			}
		}

		if constexpr ((OPT & 128) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
					cpk_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
			} else {
				if (fold == 0x9e3779b9u) cpk_store(out, 1.f);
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
								cpk_store(out + (size_t)tok * LDO + row, r[j][n][c]);
						}
				return;
			}
			if constexpr (!NORED) {
				float nsq = 0.f;
				auto emit_full = [&](int idx, float4 v) {
					const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
					const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
					for (int c = 0; c < 4; ++c) {
						const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
						const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
						if constexpr (NRM) {
							if (tok < m) {
								if (nw != nullptr) {
									const float hf = __bfloat162float(__float2bfloat16_rn(vv[c]));
									nsq += hf * hf;
									cpk_store(out + (size_t)tok * LDO + row, hf * __ldg(nw + row));
								} else {
									cpk_store(out + (size_t)tok * LDO + row, vv[c]);
								}
							}
						} else {
							if (tok < m) cpk_store(out + (size_t)tok * LDO + row, vv[c]);
						}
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
						if (tok < m) cpk_store(out + (size_t)tok * LDO + row, vv[c]);
					}
				};
				if constexpr (RED == 0 || RED == 1) {
					float4* part = reinterpret_cast<float4*>(red_smem);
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
						cpk_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); });
						if constexpr (NRM) {
							static_assert(!(OPT & 16), "RN needs emit_full");
							if (nw != nullptr && warp * 32 < NI) {
#pragma unroll
								for (int o = 16; o > 0; o >>= 1) nsq += __shfl_xor_sync(0xffffffffu, nsq, o);
								if (lane == 0) atomicAdd(nss, nsq);
							}
						}
					} else {
						float4* csum = part + (size_t)NW * RT * MT * 32;
						cpk_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
						cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
						cl.sync();
						const int rk = (int)cl.block_rank();
						const int per = (NI + S - 1) / S;
						const int e1 = min(NI, (rk + 1) * per);
						for (int idx = rk * per + tid; idx < e1; idx += nt) {
							float4 v = *cl.map_shared_rank(csum + idx, 0);
							for (int q = 1; q < S; ++q) cpk_add4(v, *cl.map_shared_rank(csum + idx, q));
							emit_full(idx, v);
						}
						cl.sync();
					}
				} else {
					const int NIc = WR * RT * TV * 8;
					const int t = lane & 3, g = lane >> 2;
					float4* recv = reinterpret_cast<float4*>(red_smem);
					if constexpr (RED == 2) {
						cpk_cl_wait();
						if (t < TV) {
							const uint32_t rbar = cpk_mapa(bar, 0);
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
										else cpk_st_async4(cpk_mapa(cpk_smem_u32(dst), 0), v, rbar);
									}
								}
						}
						if (rank != 0) return;
						__syncthreads();
						cpk_wait_bar(bar);
						cpk_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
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
						cpk_cl_wait();
						const uint32_t rbar = cpk_mapa(bar, 0);
						cpk_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
							float4* dst = recv + (size_t)rank * NIc + idx;
							if (rank == 0) *dst = v;
							else cpk_st_async4(cpk_mapa(cpk_smem_u32(dst), 0), v, rbar);
						});
						if (rank != 0) return;
						__syncthreads();
						cpk_wait_bar(bar);
						cpk_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
					}
				}
			}
		}
	}
}


'''
 + _K_cpk_gemv
 + r'''

'''
 + _K_cpk_gemv_r56
 + r'''

static int cpk_smem_optin() {
	static int v = -1;
	if (v < 0) {
		int dev = 0;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
	}
	return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int cpk_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
												int S, int64_t t01, int64_t u01, int64_t stream, int query, int ldo, int64_t nw, int64_t nss) {
	auto kern = (OPT & 2048) ? cpk_gemv_r56<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>
														: cpk_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
	constexpr int PRE = (OPT >> 13) & 7;
	constexpr bool XS = (OPT & 65536) != 0;
	constexpr int NL = CpkFmt<FMT>::NL;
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
	if (KU < PRE) return -4;
	if ((ST != 3 && (KU - PRE) % ST) || (PRE == 0 && KU < ST)) return -4;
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
	sm += (size_t)NW * PRE * RT * NL * 512 + (XS ? (size_t)m * K * 2 : 0);
	if (query == 3) return (int)sm;
	static int max_dyn = -1;
	if (max_dyn < 0) {
		cudaFuncAttributes fa;
		cudaFuncGetAttributes(&fa, kern);
		max_dyn = cpk_smem_optin() - (int)fa.sharedSizeBytes;
		cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
		if (OPT & 4096) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
		if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	}
	if ((int64_t)sm > max_dyn) return -6;
	cudaLaunchConfig_t lc = {};
	cudaLaunchAttribute at[2];
	int na = 0;
	lc.gridDim = dim3(N / RB, S, 1);
	lc.blockDim = dim3(nt, 1, 1);
	lc.dynamicSmemBytes = sm;
	lc.stream = (cudaStream_t)stream;
	if (cl) {
		at[0].id = cudaLaunchAttributeClusterDimension;
		at[0].val.clusterDim.x = 1;
		at[0].val.clusterDim.y = S;
		at[0].val.clusterDim.z = 1;
		na = 1;
	}
	if ((OPT & 32) && query == 0) {
		at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		at[na].val.programmaticStreamSerializationAllowed = 1;
		na++;
	}
	lc.attrs = at;
	lc.numAttrs = na;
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
										 (uint32_t)((uint64_t)u01 >> 32), ldo, reinterpret_cast<const float*>(nw), reinterpret_cast<float*>(nss));
	return cudaGetLastError() == cudaSuccess ? 0 : -8;
}


__global__ void cpk_pf_kernel(const char* base, long long nbytes, int chunk) {
	const long long per = (((nbytes + gridDim.x - 1) / gridDim.x) + 15) & ~15LL;
	const long long lo = (long long)blockIdx.x * per;
	const long long hi = min(nbytes, lo + per);
	for (long long off = lo + (long long)threadIdx.x * chunk; off < hi; off += (long long)blockDim.x * chunk) {
		const unsigned sz = (unsigned)min((long long)chunk, hi - off);
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + off), "r"(sz) : "memory");
	}
}

int cpk_pf(int64_t base, int64_t nbytes, int ncta, int64_t stream) {
	if (nbytes <= 0) return 0;
	if ((base & 15) || (nbytes & 15)) return -1;
	cpk_pf_kernel<<<ncta, 32, 0, (cudaStream_t)stream>>>(reinterpret_cast<const char*>(base), (long long)nbytes, 32768);
	return (int)cudaGetLastError();
}

int cpk_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
							 int S, int64_t t01, int64_t u01, int64_t stream, int query, int ldo, int64_t nw, int64_t nss) {
	switch (inst) {
@@CASES@@
		default: return -99;
	}
}

''')
_CPK_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int cpk_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
               int S, int64_t t01, int64_t u01, int64_t stream, int query, int ldo, int64_t nw, int64_t nss);
int cpk_pf(int64_t base, int64_t nbytes, int ncta, int64_t stream);
"""
_CPK_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
_CPK_ESC_CAP = 32
_CPKPF = (4, 0, 32, 1, 0)
_DPF = (0, 2, 32)
def _dpf(state, which, cfg, m):
 nq, no, ncta = _DPF
 nb = (nq if which == 0 else no) << 20
 if nb <= 0 or not cfg.get("window") or not _CPK_EXT or not _BP_RF:
  return
 b2 = state["bf2"]
 if "bp_rc" not in b2:
  return
 tk = 16 if m <= 16 else 32
 key = (("pool_router_il%d" % _BP_IL[tk]) if _BP_IL.get(tk) else ("pool_router_rf%d" % _BP_RO[tk]), tk)
 plan = (b2.get("dz_hq") or {}).get(key) if _DZ_HQ else None
 if plan is None:
  plan = (b2.get("vk2") or {}).get(key) if _VK_ON else None
 if plan is None:
  return
 w = plan["w"]
 off = 0 if which == 0 else (nq << 20)
 nb = min(nb, w.numel() * w.element_size() - off) & ~15
 if nb <= 0 or w.data_ptr() & 15:
  return
 ms, ss = torch.cuda.current_stream(), state["side_stream"]
 ss.wait_stream(ms)
 with torch.cuda.stream(ss):
  _CPK_EXT[0].cpk_pf(w.data_ptr() + off, nb, ncta, ss.cuda_stream)
 _DPF_ON[0] = True
_DPF_ON = [False]
def _dpf_join(state):
 if _DPF_ON[0]:
  _DPF_ON[0] = False
  torch.cuda.current_stream().wait_stream(state["side_stream"])
_CPKPF8 = (2, 32)
def _cpkpf8(state, cfg):
 n8, ncta = _CPKPF8
 if n8 <= 0 or not cfg.get("window") or not _CPK_EXT:
  return
 plan = (state["bf2"].get("dz_hq") or {}).get(("pool_router_rf0", 16))
 if plan is None:
  return
 w = plan["w"]
 nb = min(n8 << 20, w.numel() * w.element_size()) & ~15
 if nb <= 0 or w.data_ptr() & 15:
  return
 ms, ss = torch.cuda.current_stream(), state["side_stream"]
 ss.wait_stream(ms)
 with torch.cuda.stream(ss):
  _CPK_EXT[0].cpk_pf(w.data_ptr(), nb, ncta, ss.cuda_stream)
def _cpkpf(state, which, cfg):
 n1, n2, ncta, s1, s2 = _CPKPF
 if (s1 if which == 0 else s2) and not cfg.get("window"):
  return
 nb = (n1 if which == 0 else n2) << 20
 if nb <= 0 or not _CPK_EXT:
  return
 plan = (state["bf2"].get("c12p") or {}).get(("pooler", 1))
 if plan is None:
  return
 wp = plan["wp"]
 tot = wp.numel() * wp.element_size()
 off = 0 if which == 0 else (n1 << 20)
 nb = min(nb, tot - off) & ~15
 if nb <= 0:
  return
 ms, ss = torch.cuda.current_stream(), state["side_stream"]
 ss.wait_stream(ms)
 with torch.cuda.stream(ss):
  _CPK_EXT[0].cpk_pf(wp.data_ptr() + off, nb, ncta, ss.cuda_stream)
_CPK_NAME = "okc_dl_c12p_cmb1_rn_pf"
_CPK_ROUTES = {('pooler', 1): ((1, 1, 1, 2, 0, 0, 256, 0, 4096, 8192, 1, 8, 16, 1, 3244038), (1, 8, 16, 1))}
_CPK_VERBOSE = int(os.environ.get("CPK_VERBOSE", "0"))
def _cpk_inst(inst):
 inst = tuple(inst) + (0,) * (15 - len(inst))
 opt = inst[14] | 32 | (128 if inst[14] & (1 << 20) else 64)
 return inst[:14] + (opt & ~(1 << 20),)
def _cpk_source(instances):
 cases = []
 for i, inst in enumerate(instances):
  args = ", ".join(str(v) for v in inst)
  cases.append(f"    case {i}: return cpk_launch_t<{args}>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01,"
   " stream, query, ldo, nw, nss);")
 return _CPK_TPL.replace("@@CASES@@", "\n".join(cases))
_CPK_EXT = []
def _cpk_build(instances):
 if not _CPK_EXT:
  _CPK_EXT.append(load_inline(_CPK_NAME, _CPK_CPP, cuda_sources=_cpk_source(instances), functions=["cpk_launch", "cpk_pf"],
   extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
   verbose=False))
 return _CPK_EXT[0]
def _cpk_units(w):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
 return v.reshape(n // 16, k // 64, 32, 32)
def _cpk_i16(v):
 return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _cpk_i32(v):
 return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)
def _cpk_bf16_bytes(v):
 r, c = v.shape[:2]
 words = _cpk_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
 return words.view(torch.uint8).view(r, c, 2048)
def _cpk_c12_bytes(v):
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
 pos = torch.tensor(_CPK_SIGN_POS, device=dev).long()
 code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
 code = _cpk_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
 lo8 = lo.to(torch.uint8)
 data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
 er, ec, el, ev = (~inwin).nonzero().unbind(1)
 xor7 = eh[er, ec, el, ev] ^ base
 return data, base, (er, ec, el, ev, xor7)
def _cpk_c12_unpack(data, base, esc):
 r, c = data.shape[:2]
 dev = data.device
 p = data.view(r, c, 3, 32, 16)
 lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
 code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
 nib = (torch.arange(8, device=dev) * 4).long()
 pos = torch.tensor(_CPK_SIGN_POS, device=dev).long()
 d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
 sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
 val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
 er, ec, el, ev, xor7 = esc
 val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
 return val
def _cpk_table(base):
 t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
 t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
 v = t0 | t1 << 32
 return v - 2**64 if v >= 2**63 else v
def _cpk_pack_format(w, fmt):
 if fmt in (2, 3):
  hi = w.to(torch.bfloat16)
  lo = (w - hi.float()).to(torch.bfloat16)
  mats = [_cpk_units(hi), _cpk_units(lo)]
 else:
  mats = [_cpk_units(w)]
 if fmt in (0, 2):
  data = torch.cat([_cpk_bf16_bytes(v) for v in mats], dim=-1).contiguous()
  return {"data": data, "t01": 0, "u01": 0, "esc": None, "fmt": fmt}
 parts, tabs, escs = [], [], []
 for h, v in enumerate(mats):
  data, base, esc = _cpk_c12_bytes(v)
  if not torch.equal(_cpk_c12_unpack(data, base, esc), v):
   return None
  parts.append(data)
  tabs.append(_cpk_table(base))
  escs.append(esc + (torch.full_like(esc[0], h),))
 esc = tuple(torch.cat([e[i] for e in escs]) for i in range(6))
 return {"data": torch.cat(parts, dim=-1).contiguous(), "t01": tabs[0], "u01": tabs[-1] if fmt == 3 else 0,
  "esc": esc, "fmt": fmt}
def _cpk_stream(pk, rt, wr, wk, ku, s):
 data = pk["data"]
 R, C, B = data.shape
 if R % (wr * rt) or C != s * wk * ku:
  return None
 gx = R // (wr * rt)
 nw = wr * wk
 G = gx * s * nw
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
 esc = torch.full((G, _CPK_ESC_CAP), -1, dtype=torch.int32, device=dev)
 nesc = 0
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
  if int(counts.max()) > _CPK_ESC_CAP:
   return None
  order = torch.argsort(g_e * (1 << 14) + seq)
  g_s, seq_s = g_e[order], seq[order]
  rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
  reg = ev[order] // 2 + 16 * half[order]
  entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
   (ev[order] % 2).long() << 7) | x7[order].long()
  esc[g_s, rank] = _cpk_i32(entry)
  nesc = int(g_e.numel())
 return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"], "nesc": nesc}
def _cpk_launch(ext, plan, x, out, n, ldo=0, query=0, nrm=None):
 wr, wk, ku, s = plan["cfg"]
 m, k = x.shape
 return ext.cpk_launch(plan["inst_id"], plan["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), plan["esc"].data_ptr(),
  m, n, k, wr, wk, ku, s, plan["t01"], plan["u01"], torch.cuda.current_stream().cuda_stream,
  query, ldo, nrm[0].data_ptr() if nrm is not None else 0, nrm[1].data_ptr() if nrm is not None else 0)
def _cpk_verify_onehot(ext, plan, exact, rows_per_launch=8):
 n, k = exact.shape
 mm = rows_per_launch
 dev = exact.device
 out_dtype = torch.float32 if (exact.dtype == torch.float32 or plan["f32"]) else torch.bfloat16
 nch = (k + mm - 1) // mm
 got = torch.empty(nch, mm, n, dtype=out_dtype, device=dev)
 eye = torch.zeros(nch * mm, k, dtype=torch.bfloat16, device=dev)
 eye[:k] = torch.eye(k, dtype=torch.bfloat16, device=dev)
 eye = eye.view(nch, mm, k)
 for i in range(nch):
  if _cpk_launch(ext, plan, eye[i], got[i], n) != 0:
   return False
 return bool(torch.equal(got.view(nch * mm, n)[:k], exact.t().to(out_dtype)))
def _cpk_verify_random(ext, plan, w_rows, ms, seed=11):
 n, k = w_rows.shape
 is_router = w_rows.dtype == torch.float32
 tol = 1e-4 if is_router else 1e-2
 gen = torch.Generator(device=w_rows.device).manual_seed(seed)
 for m in ms:
  x = torch.randn((m, k), generator=gen, device=w_rows.device)
  x[m - 1].zero_()
  x[m - 1, (seed * 131 + m) % k] = 16.0
  x = x.to(torch.bfloat16)
  f32 = is_router or plan["f32"]
  ref = (x.double() @ w_rows.double().T).to(torch.float32 if f32 else torch.bfloat16).double()
  out = torch.empty((m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=w_rows.device)
  rc = _cpk_launch(ext, plan, x, out, n)
  if rc == -6 and m != plan["m"]:
   continue
  if rc != 0:
   return False
  diff = out.double() - ref
  rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
  if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > tol / 4 or \
   float(rows.max()) > tol or float(rows[m - 1]) > 2.5e-4:
   return False
 return True
def _cpk_rows(layer, m):
 return UNPOOL_SLICE if layer == "unpooler" and m <= 8 else None
def _cpk_prepare(weights):
 instances = list(dict.fromkeys(_cpk_inst(inst) for inst, _ in _CPK_ROUTES.values()))
 ext = _cpk_build(instances)
 ids = {inst: i for i, inst in enumerate(instances)}
 packs, plans = {}, {}
 for key, (inst, cfg) in _CPK_ROUTES.items():
  layer, m = key[0], key[1]
  inst = _cpk_inst(inst)
  w = weights[layer]
  rows = _cpk_rows(layer, m) or w.shape[0]
  w_rows = w[:rows].contiguous()
  pkey = (layer, rows, inst[0])
  if pkey not in packs:
   packs[pkey] = _cpk_pack_format(w_rows, inst[0])
  pk = packs[pkey]
  why = ""
  if pk is None:
   why = "pack not exact"
  else:
   sp = _cpk_stream(pk, inst[2], *cfg)
   if sp is None:
    why = "escape list overflow"
  if not why:
   plan = dict(sp, inst_id=ids[inst], cfg=tuple(cfg), rows=rows, m=m, f32=bool(inst[14] & 256), nrm=bool(inst[14] & (1 << 21)))
   probe_x = torch.zeros((m, w.shape[1]), dtype=torch.bfloat16, device=w.device)
   probe_o = torch.empty((m, rows), dtype=torch.bfloat16, device=w.device)
   rc = _cpk_launch(ext, plan, probe_x, probe_o, rows, 0, 1)
   if rc < 1:
    why = f"launch config rc={rc}"
   else:
    mt8 = 8 * inst[1]
    ms = sorted({m, min(m + 1, mt8), max(1, m - 1)})
    if not _cpk_verify_onehot(ext, plan, w_rows, m):
     why = "one-hot check failed"
    elif not _cpk_verify_random(ext, plan, w_rows, ms):
     why = "random check failed"
  if why:
   if _CPK_VERBOSE:
    print(f"[c12p] route {layer} m={m}: DROPPED ({why})", file=sys.stderr)
   continue
  if _CPK_VERBOSE:
   regs = _cpk_launch(ext, plan, probe_x, probe_o, rows, 0, 2)
   smem = _cpk_launch(ext, plan, probe_x, probe_o, rows, 0, 3)
   print(f"[c12p] route {layer} m={m}: active inst={inst} cfg={cfg} occ={rc} regs={regs // 1000} local={regs % 1000} "
    f"smem={smem} escapes={plan['nesc']}", file=sys.stderr)
  plans[key] = plan
 del packs
 torch.cuda.synchronize()
 return plans
def _cpk_run(x, layer, n, st, out=None, ldo=0, nrm=None):
 plans = st.get("c12p")
 if not plans:
  return None
 m, k = x.shape
 plan = plans.get((layer, m))
 if plan is None or n != plan["rows"] or not x.is_contiguous() or x.dtype != torch.bfloat16 or x.data_ptr() % 16:
  return None
 if out is None:
  out = torch.empty((m, n), dtype=torch.float32 if plan["f32"] else torch.bfloat16, device=x.device)
 if nrm is not None and not (plan.get("nrm") and m == 1 and n == nrm[0].numel()):
  return None
 rc = _cpk_launch(_CPK_EXT[0], plan, x, out, n, ldo, nrm=nrm)
 if rc:
  raise RuntimeError(f"c12p launch failed: {rc}")
 return out
_bf_ck2 = _bf
def _bf(x, layer, n, st):
 out = _cpk_run(x.contiguous(), layer, n, st)
 return _bf_ck2(x, layer, n, st) if out is None else out
_prepare_ck2 = prepare
def prepare(weights):
 state = _prepare_ck2(weights)
 state["bf2"]["c12p"] = _cpk_prepare({k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler")})
 torch.cuda.synchronize()
 return state
_VK_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef VK_DIAG
#define VK_DIAG 1
#endif
namespace vk {
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
	uint32_t ok = 0;
	do {
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 1000000;\nselp.u32 %0, 1, 0, p;\n}\n"
								 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	} while (!ok);
}
__device__ __forceinline__ void g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
							 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t* r) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
							 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void lds4(uint32_t a, uint4& v) {
	asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
}
__device__ __forceinline__ void lds2(uint32_t a, uint2& v) {
	asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
	uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ uint32_t lop3_d8(uint32_t a, uint32_t b, uint32_t c) {
	uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void dep(uint32_t v) { uint32_t d; asm volatile("mov.b32 %0, %1;" : "=r"(d) : "r"(v)); }
__device__ __forceinline__ void dec8(uint32_t lw0, uint32_t lw1, uint32_t cw, uint32_t base4, uint32_t* r) {
	const uint32_t ha = lop3_d8(cw & 0x07070707u, cw << 4, 0x80808080u) + base4;
	const uint32_t hb = lop3_d8((cw >> 4) & 0x07070707u, cw, 0x80808080u) + base4;
	r[0] = prmt(lw0, ha, 0x5140u); r[1] = prmt(lw0, ha, 0x7362u);
	r[2] = prmt(lw1, hb, 0x5140u); r[3] = prmt(lw1, hb, 0x7362u);
}

struct VP {
	const uint8_t* w;
	const int2* esc;
	void* out;
	int M, LDO, K, pmax, base4, P, trig;
	unsigned* rc;
	const __nv_bfloat16* xg;
};

template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int NACC, int RTR, bool F32, int MINB>
struct Cfg {
	static constexpr int TOKR = 16 * MT, NW = NWR * WSK, UPS = WSK * UPW, R = NWR * NT * 8;
	static constexpr int NESC = NS >= 4 ? 4 : NS;
	static constexpr int NTH = (NW + 1 + NESC + (RTR >= 2 ? 1 : 0)) * 32;
	static constexpr int WBY = NW * UPW * NT * 768;
	static constexpr int XBY = UPS * TOKR * 128;
	static constexpr int WBR = 8 * 1024;
	static constexpr int SST = (XBY + (WBY > WBR || !RTR ? WBY : WBR) + 1023) & ~1023;
	static constexpr int RP = R + ((40 - (R % 32)) % 32);
	static constexpr int CP = R + 1;
	static constexpr int CSZ = (TOKR * CP + 3) & ~3;
	static constexpr int NRST = RTR ? 8 : 0;
	static constexpr int smem(int pmax) { return 1024 + NS * SST + NESC * CSZ * 4 + pmax * 8 + 128 + 64 + (RTR >= 2 ? WSK * TOKR * 32 : 0); }
};

template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int NACC, int RTR, bool F32, int MINB, bool PK>
__global__ void __launch_bounds__(Cfg<MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB>::NTH, MINB)
vk2_kernel(const __grid_constant__ CUtensorMap xmap, const VP p) {
	using C = Cfg<MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB>;
	constexpr int TOKR = C::TOKR, NW = C::NW, UPS = C::UPS, R = C::R, NESC = C::NESC, WBY = C::WBY, XBY = C::XBY;
	constexpr int SST = C::SST, RP = C::RP, CP = C::CP, CSZ = C::CSZ, NRST = C::NRST, WBR = C::WBR;
	static_assert(!RTR || (NWR == 1 && WSK == 8 && UPW == 1), "vk2: router stages need 8 k-warps of one unit");
	constexpr bool VK_DEC = (MT == 1 && NT == 3 && NWR == 1 && !RTR && !F32);
	static_assert((WSK * TOKR * RP + (RTR ? WSK * TOKR * 8 : 0)) * 4 <= NS * SST, "vk2: reduction smem");
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	__shared__ __align__(8) uint64_t bars[2 * NS + 2];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
	const uint32_t sb = (sraw + 1023u) & ~1023u;
	uint8_t* gb = smem_raw + (sb - sraw);
	float* corr = reinterpret_cast<float*>(gb + NS * SST);
	int2* etab = reinterpret_cast<int2*>(corr + NESC * CSZ);
	const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(etab + p.pmax);
	const int Mb = PK ? p.M : TOKR;
	const uint32_t XU = (uint32_t)Mb * 128u, XBr = (uint32_t)(UPS * Mb * 128);
	const uint32_t full = (uint32_t)__cvta_generic_to_shared(&bars[0]), empty = full + 8 * NS;
	const uint32_t pbar = full + 16 * NS;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int c = blockIdx.x, ncta = gridDim.x;
	const int nst = p.K / (UPS * 64), nstt = nst + NRST;
	const int h = c & 1, rg = c >> 1;
	const int hst = nst;
	auto wsrc = [&](int s) -> const uint8_t* {
		if constexpr (RTR >= 10) {
			if (s >= 2 * NRST || (s & 1) != (RTR == 10 ? 1 : 0)) return p.w + ((size_t)(s < 2 * NRST ? (s >> 1) : s - NRST) * ncta + c) * WBY;
			return p.w + (size_t)nst * ncta * WBY + ((size_t)(s >> 1) * ncta + c) * WBR;
		} else if constexpr (RTR >= 2) {
			constexpr int RO = RTR - 2;
			if (s < RO || s >= RO + NRST) return p.w + ((size_t)(s < RO ? s : s - NRST) * ncta + c) * WBY;
			return p.w + (size_t)nst * ncta * WBY + ((size_t)(s - RO) * ncta + c) * WBR;
		}
		if (!RTR || s < nst) return p.w + ((size_t)s * ncta + c) * WBY;
		return p.w + (size_t)nst * ncta * WBY + ((size_t)(s - nst) * ncta + c) * WBR;
  };
	auto wbytes = [&](int s) -> uint32_t { if constexpr (RTR >= 10) return (s >= 2 * NRST || (s & 1) != (RTR == 10 ? 1 : 0)) ? WBY : WBR; else if constexpr (RTR >= 2) return (s < RTR - 2 || s >= RTR - 2 + NRST) ? WBY : WBR; else return (!RTR || s < nst) ? WBY : WBR; };
	auto xunit = [&](int s) -> int { if constexpr (RTR >= 10) return (s >= 2 * NRST || (s & 1) != (RTR == 10 ? 1 : 0)) ? (s < 2 * NRST ? (s >> 1) : s - NRST) * UPS : h * (NRST * 8) + (s >> 1) * 8; else if constexpr (RTR >= 2) return s < RTR - 2 ? s * UPS : (s >= RTR - 2 + NRST ? (s - NRST) * UPS : h * (NRST * 8) + (s - (RTR - 2)) * 8); else return (!RTR || s < nst) ? s * UPS : h * (NRST * 8) + (s - nst) * 8; };
	const bool DX = VK_DIAG && (p.trig & 8), DC = VK_DIAG && (p.trig & 4);
	if ((p.trig & 3) == 0) asm volatile("griddepcontrol.launch_dependents;");
	const int P = min(min(p.P, NS), nstt);
	if (tid == 0) {
		asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
		const bool de0 = VK_DEC && (p.trig & 16);
		for (int s = 0; s < NS; s++) { mb_init(full + 8 * s, 1); mb_init(empty + 8 * s, de0 ? NW : NW + NESC); }
		if (de0) mb_init(pbar + 8, NESC);
		mb_init(pbar, 1);
		if (RTR >= 2) mb_init(pbar + 8, NW);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		for (int s = 0; s < P; s++) {
			mb_expect(full + 8 * s, (DX ? 0 : XBr) + wbytes(s));
			g2s(sb + s * SST + XBY, wsrc(s), wbytes(s), full + 8 * s);
		}
		mb_expect(pbar, p.pmax * 8);
		g2s((uint32_t)__cvta_generic_to_shared(etab), p.esc + (size_t)c * p.pmax, p.pmax * 8, pbar);
	}
	if (PK && tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(etab + p.pmax)[tid - 32] = 0u;
	__syncthreads();
	if (warp == NW) {
		if (lane == 0) {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (!DX) for (int s = 0; s < P; s++) tma3(sb + s * SST, &xmap, 0, 0, xunit(s), full + 8 * s);
			for (int s = P; s < nstt; s++) {
				const int sl = s % NS;
				if (s >= NS) mb_wait(empty + 8 * sl, ((s / NS) - 1) & 1);
				mb_expect(full + 8 * sl, (DX ? 0 : XBr) + wbytes(s));
				g2s(sb + sl * SST + XBY, wsrc(s), wbytes(s), full + 8 * sl);
				if (!DX) tma3(sb + sl * SST, &xmap, 0, 0, xunit(s), full + 8 * sl);
			}
		}
		return;
	}
	if constexpr (RTR >= 2) {
		if (warp == NW + 1 + NESC) {
			mb_wait(pbar + 8, 0);
			asm volatile("griddepcontrol.wait;" ::: "memory");
			const float* rbf = reinterpret_cast<const float*>(gb + NS * SST + NESC * CSZ * 4 + p.pmax * 8 + 128);
      for (int idx = lane; idx < p.M * 4; idx += 32) {
        const int tt = idx >> 2, ex = idx & 3;
        float vh = 0.f, vl = 0.f;
#pragma unroll
        for (int w = 0; w < WSK; w++) { vh += rbf[(w * TOKR + tt) * 8 + ex]; vl += rbf[(w * TOKR + tt) * 8 + 4 + ex]; }
        reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 4 * rg + ex] = vh + vl;
      }
			__syncwarp();
			if (lane == 0 && p.rc != nullptr) { __threadfence(); asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.rc) : "memory"); }
			return;
		}
	}
	if (warp > NW) {
		const int ew = warp - NW - 1;
		float* cr = corr + ew * CSZ;
		for (int i = lane; i < CSZ; i += 32) cr[i] = 0.f;
		mb_wait(pbar, 0);
		const int cnt = etab[0].x;
		if (VK_DEC && (p.trig & 16)) {
			asm volatile("griddepcontrol.wait;" ::: "memory");
			if (!DC)
				for (int pe = 1 + ew; pe <= cnt; pe += NESC) {
					const int2 e = etab[pe];
					if (lane < p.M) cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(__ldcg(p.xg + (size_t)lane * p.K + (e.x & 0xFFFF)));
				}
			__syncwarp();
			if (lane == 0) mb_arrive(pbar + 8);
			return;
		}
		int pe = 1;
		for (int s = 0; s < nstt; s++) {
			const int sl = s % NS;
			mb_wait(full + 8 * sl, (s / NS) & 1);
			const int ms = RTR >= 10 ? ((s >= 2 * NRST || (s & 1) != (RTR == 10 ? 1 : 0)) ? (s < 2 * NRST ? (s >> 1) : s - NRST) : -1) : RTR >= 2 ? (s < RTR - 2 ? s : (s >= RTR - 2 + NRST ? s - NRST : -1)) : s;
			if ((RTR >= 2 ? ms >= 0 : true) && ms < nst) {
				const int kb = ms * UPS * 64, ke = kb + UPS * 64;
				if ((ms % NESC) == ew && !DC) {
					const uint8_t* xs = gb + sl * SST;
					for (; pe <= cnt; pe++) {
						const int2 e = etab[pe];
						const int kk = e.x & 0xFFFF;
						if (kk >= ke) break;
						if (lane < p.M) {
							const int kl = kk - kb, u = kl >> 6, kc = kl & 63;
							const int xr = u * Mb + lane;
							const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
									xs + xr * 128 + (((kc >> 3) ^ (xr & 7)) << 4) + (kc & 7) * 2));
							cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * xv;
						}
					}
				} else {
					while (pe <= cnt && (etab[pe].x & 0xFFFF) < ke) pe++;
				}
			}
			__syncwarp();
			if (lane == 0) mb_arrive(empty + 8 * sl);
		}
		return;
	}
	const int wr = warp / WSK, wk = warp % WSK;
	const uint32_t base4 = (uint32_t)p.base4;
	const int lrow = lane & 15, lch = lane >> 4;
	float acc[NACC][MT][NT][4];
#pragma unroll
	for (int a = 0; a < NACC; a++)
#pragma unroll
		for (int m = 0; m < MT; m++)
#pragma unroll
			for (int j = 0; j < NT; j++) acc[a][m][j][0] = acc[a][m][j][1] = acc[a][m][j][2] = acc[a][m][j][3] = 0.f;
	if constexpr (RTR >= 10) {
		float accr2[MT][4];
#pragma unroll
		for (int m = 0; m < MT; m++) accr2[m][0] = accr2[m][1] = accr2[m][2] = accr2[m][3] = 0.f;
		auto mstage = [&](const int s) {
		const int sl = s % NS;
		mb_wait(full + 8 * sl, (s / NS) & 1);
		const uint32_t s0 = sb + sl * SST;
		if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); return; }
#pragma unroll
		for (int uu = 0; uu < UPW; uu++) {
			const int ui = wk * UPW + uu;
			const uint32_t xt = s0 + ui * XU;
			const uint32_t wb = s0 + XBY + (warp * UPW + uu) * (NT * 768);
			uint4 lw[NT];
			uint2 cw[NT];
#pragma unroll
			for (int j = 0; j < NT; j++) { lds4(wb + j * 768 + lane * 16, lw[j]); lds2(wb + j * 768 + 512 + lane * 8, cw[j]); }
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			uint32_t b[NT][8];
#pragma unroll
			for (int j = 0; j < NT; j++) {
				dec8(lw[j].x, lw[j].y, cw[j].x, base4, &b[j][0]);
				dec8(lw[j].z, lw[j].w, cw[j].y, base4, &b[j][4]);
			}
			if (uu == UPW - 1) {
				uint32_t t = 0;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
#pragma unroll
				for (int j = 0; j < NT; j++) t ^= b[j][7];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++)
#pragma unroll
					for (int j = 0; j < NT; j++) mma(acc[(uu * 4 + st) % NACC][m][j], a[st][m], b[j][2 * st], b[j][2 * st + 1]);
		}
		};
		auto rstage = [&](const int s) {
			const int sl = s % NS;
			mb_wait(full + 8 * sl, (s / NS) & 1);
			if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); return; }
			const uint32_t s0 = sb + sl * SST;
			const uint32_t xt = s0 + wk * XU;
			const int ui = wk;
			uint4 r0, r1;
			lds4(s0 + XBY + wk * 1024 + lane * 32, r0); lds4(s0 + XBY + wk * 1024 + lane * 32 + 16, r1);
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			{
				uint32_t t = r0.x ^ r1.w;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
			const uint32_t rb[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) mma(accr2[m], a[st][m], rb[2 * st], rb[2 * st + 1]);
		};
		for (int s = 0; s < 2 * NRST; s++) {
			if ((s & 1) == (RTR == 10 ? 1 : 0)) rstage(s); else mstage(s);
		}
		{
		float* rbf = reinterpret_cast<float*>(gb + NS * SST + NESC * CSZ * 4 + p.pmax * 8 + 128);
		{
			const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
			for (int m = 0; m < MT; m++) {
				const int tok = m * 16 + g;
				rbf[(wk * TOKR + tok) * 8 + 2 * t4] = accr2[m][0];
				rbf[(wk * TOKR + tok) * 8 + 2 * t4 + 1] = accr2[m][1];
				rbf[(wk * TOKR + tok + 8) * 8 + 2 * t4] = accr2[m][2];
				rbf[(wk * TOKR + tok + 8) * 8 + 2 * t4 + 1] = accr2[m][3];
			}
		}
		__syncwarp();
		if (lane == 0) mb_arrive(pbar + 8);
		}
		for (int s = 2 * NRST; s < nstt; s++) mstage(s);
	} else if constexpr (RTR >= 2) {
		constexpr int RO = RTR - 2;
		auto mstage = [&](const int s) {
		const int sl = s % NS;
		mb_wait(full + 8 * sl, (s / NS) & 1);
		const uint32_t s0 = sb + sl * SST;
		if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); return; }
#pragma unroll
		for (int uu = 0; uu < UPW; uu++) {
			const int ui = wk * UPW + uu;
			const uint32_t xt = s0 + ui * XU;
			const uint32_t wb = s0 + XBY + (warp * UPW + uu) * (NT * 768);
			uint4 lw[NT];
			uint2 cw[NT];
#pragma unroll
			for (int j = 0; j < NT; j++) { lds4(wb + j * 768 + lane * 16, lw[j]); lds2(wb + j * 768 + 512 + lane * 8, cw[j]); }
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			uint32_t b[NT][8];
#pragma unroll
			for (int j = 0; j < NT; j++) {
				dec8(lw[j].x, lw[j].y, cw[j].x, base4, &b[j][0]);
				dec8(lw[j].z, lw[j].w, cw[j].y, base4, &b[j][4]);
			}
			if (uu == UPW - 1) {
				uint32_t t = 0;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
#pragma unroll
				for (int j = 0; j < NT; j++) t ^= b[j][7];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++)
#pragma unroll
					for (int j = 0; j < NT; j++) mma(acc[(uu * 4 + st) % NACC][m][j], a[st][m], b[j][2 * st], b[j][2 * st + 1]);
		}
		};
		for (int s = 0; s < RO; s++) mstage(s);
		float accr2[MT][4];
#pragma unroll
		for (int m = 0; m < MT; m++) accr2[m][0] = accr2[m][1] = accr2[m][2] = accr2[m][3] = 0.f;
		for (int s = RO; s < RO + NRST; s++) {
			const int sl = s % NS;
			mb_wait(full + 8 * sl, (s / NS) & 1);
			if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); continue; }
			const uint32_t s0 = sb + sl * SST;
			const uint32_t xt = s0 + wk * XU;
			const int ui = wk;
			uint4 r0, r1;
			lds4(s0 + XBY + wk * 1024 + lane * 32, r0); lds4(s0 + XBY + wk * 1024 + lane * 32 + 16, r1);
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			{
				uint32_t t = r0.x ^ r1.w;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
			const uint32_t rb[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) mma(accr2[m], a[st][m], rb[2 * st], rb[2 * st + 1]);
		}
		float* rbf = reinterpret_cast<float*>(gb + NS * SST + NESC * CSZ * 4 + p.pmax * 8 + 128);
		{
			const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
			for (int m = 0; m < MT; m++) {
				const int tok = m * 16 + g;
				rbf[(wk * TOKR + tok) * 8 + 2 * t4] = accr2[m][0];
				rbf[(wk * TOKR + tok) * 8 + 2 * t4 + 1] = accr2[m][1];
				rbf[(wk * TOKR + tok + 8) * 8 + 2 * t4] = accr2[m][2];
				rbf[(wk * TOKR + tok + 8) * 8 + 2 * t4 + 1] = accr2[m][3];
			}
		}
		__syncwarp();
		if (lane == 0) mb_arrive(pbar + 8);
		for (int s = RO + NRST; s < nstt; s++) mstage(s);
	} else {
	for (int s = 0; s < nst; s++) {
		const int sl = s % NS;
		mb_wait(full + 8 * sl, (s / NS) & 1);
		const uint32_t s0 = sb + sl * SST;
		if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); continue; }
#pragma unroll
		for (int uu = 0; uu < UPW; uu++) {
			const int ui = wk * UPW + uu;
			const uint32_t xt = s0 + ui * XU;
			const uint32_t wb = s0 + XBY + (warp * UPW + uu) * (NT * 768);
			uint4 lw[NT];
			uint2 cw[NT];
#pragma unroll
			for (int j = 0; j < NT; j++) { lds4(wb + j * 768 + lane * 16, lw[j]); lds2(wb + j * 768 + 512 + lane * 8, cw[j]); }
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			uint32_t b[NT][8];
#pragma unroll
			for (int j = 0; j < NT; j++) {
				dec8(lw[j].x, lw[j].y, cw[j].x, base4, &b[j][0]);
				dec8(lw[j].z, lw[j].w, cw[j].y, base4, &b[j][4]);
			}
			if (uu == UPW - 1) {
				uint32_t t = 0;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
#pragma unroll
				for (int j = 0; j < NT; j++) t ^= b[j][7];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++)
#pragma unroll
					for (int j = 0; j < NT; j++) mma(acc[(uu * 4 + st) % NACC][m][j], a[st][m], b[j][2 * st], b[j][2 * st + 1]);
		}
	}
	}
	float accr[MT][4];
#pragma unroll
	for (int m = 0; m < MT; m++) accr[m][0] = accr[m][1] = accr[m][2] = accr[m][3] = 0.f;
	if constexpr (RTR == 1) {
		for (int s = nst; s < nstt; s++) {
			const int sl = s % NS;
			mb_wait(full + 8 * sl, (s / NS) & 1);
			if (DC) { __syncwarp(); if (lane == 0) mb_arrive(empty + 8 * sl); continue; }
			const uint32_t s0 = sb + sl * SST;
			const uint32_t xt = s0 + wk * XU;
			const int ui = wk;
			uint4 r0, r1;
			lds4(s0 + XBY + wk * 1024 + lane * 32, r0); lds4(s0 + XBY + wk * 1024 + lane * 32 + 16, r1);
			uint32_t a[4][MT][4];
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) {
					const int row = m * 16 + lrow, xr = ui * Mb + row;
					ldsm4((PK && row >= p.M) ? zrow : xt + row * 128 + (((2 * st + lch) ^ (xr & 7)) << 4), a[st][m]);
				}
			{
				uint32_t t = r0.x ^ r1.w;
#pragma unroll
				for (int st = 0; st < 4; st++)
#pragma unroll
					for (int m = 0; m < MT; m++) t ^= a[st][m][0];
				dep(t);
				__syncwarp();
				if (lane == 0) mb_arrive(empty + 8 * sl);
			}
			const uint32_t rb[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
			for (int st = 0; st < 4; st++)
#pragma unroll
				for (int m = 0; m < MT; m++) mma(accr[m], a[st][m], rb[2 * st], rb[2 * st + 1]);
		}
	}
	if ((p.trig & 3) == 1) asm volatile("griddepcontrol.launch_dependents;");
	for (int s = max(nstt - NS, 0); s < nstt; s++) mb_wait(empty + 8 * (s % NS), (s / NS) & 1);
	if (VK_DEC && (p.trig & 16)) mb_wait(pbar + 8, 0);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
	float* red = reinterpret_cast<float*>(gb);
	const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
	for (int m = 0; m < MT; m++)
#pragma unroll
		for (int j = 0; j < NT; j++) {
			float v[4];
#pragma unroll
			for (int e = 0; e < 4; e++) {
				v[e] = acc[0][m][j][e];
#pragma unroll
				for (int a = 1; a < NACC; a++) v[e] += acc[a][m][j][e];
			}
			const int row = (wr * NT + j) * 8 + 2 * t4, tok = m * 16 + g;
			float* r0 = red + (wk * TOKR + tok) * RP + row;
			*reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
			*reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
		}
	float* redr = red + WSK * TOKR * RP;
	if constexpr (RTR == 1) {
#pragma unroll
		for (int m = 0; m < MT; m++) {
			const int tok = m * 16 + g;
			redr[(wk * TOKR + tok) * 8 + 2 * t4] = accr[m][0];
			redr[(wk * TOKR + tok) * 8 + 2 * t4 + 1] = accr[m][1];
			redr[(wk * TOKR + tok + 8) * 8 + 2 * t4] = accr[m][2];
			redr[(wk * TOKR + tok + 8) * 8 + 2 * t4 + 1] = accr[m][3];
		}
	}
	asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
	constexpr int R4 = R / 4;
	for (int idx = tid; idx < R4 * p.M; idx += NW * 32) {
		const int tt = idx / R4, row = (idx - tt * R4) * 4;
		float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int w = 0; w < WSK; w++) {
			const float4 q = *reinterpret_cast<const float4*>(red + (w * TOKR + tt) * RP + row);
			v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
		}
#pragma unroll
		for (int e = 0; e < NESC; e++) {
			const float* cc = corr + e * CSZ + tt * CP + row;
			v.x += cc[0]; v.y += cc[1]; v.z += cc[2]; v.w += cc[3];
		}
		if (F32) {
			*reinterpret_cast<float4*>(reinterpret_cast<float*>(p.out) + (size_t)tt * p.LDO + c * R + row) = v;
		} else {
			__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
			uint2 pk;
			pk.x = *reinterpret_cast<uint32_t*>(&lo); pk.y = *reinterpret_cast<uint32_t*>(&hi);
			*reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tt * p.LDO + c * R + row) = pk;
		}
	}
	if constexpr (RTR == 1) {
    for (int idx = tid; idx < p.M * 4; idx += NW * 32) {
      const int tt = idx >> 2, ex = idx & 3;
      float vh = 0.f, vl = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; w++) { vh += redr[(w * TOKR + tt) * 8 + ex]; vl += redr[(w * TOKR + tt) * 8 + 4 + ex]; }
      reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 4 * rg + ex] = vh + vl;
    }
	}
}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_vk_encode = nullptr;
static int g_vk_pdl = 1;
static unsigned* g_vk_rc = nullptr;
void vk_rf(torch::Tensor c) { g_vk_rc = c.numel() ? reinterpret_cast<unsigned*>(c.data_ptr<int>()) : nullptr; }
void vk_pdl(int64_t v) { g_vk_pdl = (int)v; }

template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int NACC, int RTR, bool F32, int MINB>
static int vk_launch_t(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& esc, torch::Tensor& out,
											 int ldo, int pmax, int base4, int ncta, int P, int trig, int query) {
	using C = vk::Cfg<MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB>;
	const int M = x.size(0), K = x.size(1);
	const bool pk = M < C::TOKR;
	auto kern = pk ? vk::vk2_kernel<MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB, true>
								 : vk::vk2_kernel<MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB, false>;
	const int smem = C::smem(pmax);
	static int attr[2] = {-1, -1};
	if (attr[pk] < smem) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr[pk] = smem; }
	if (query == 1) {
		int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, C::NTH, smem); return nb;
	}
	if (query == 2) { cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern); return fa.numRegs * 1000 + (int)fa.localSizeBytes; }
	if (query == 3) return smem;
	if (!g_vk_encode) {
		void* fn = nullptr;
		cudaDriverEntryPointQueryResult q;
		cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
		g_vk_encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
	}
	TORCH_CHECK(x.is_contiguous() && K % (C::UPS * 64) == 0 && M >= 1 && M <= C::TOKR, "vk2: x shape");
	CUtensorMap map;
	cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
	cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
	cuuint32_t box[3] = {64, (cuuint32_t)(pk ? M : C::TOKR), (cuuint32_t)(RTR ? 8 : C::UPS)};
	static_assert(!RTR || C::UPS == 8, "vk2: router x box");
	cuuint32_t es[3] = {1, 1, 1};
	CUresult r = g_vk_encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es,
													 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
													 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	TORCH_CHECK(r == CUDA_SUCCESS, "vk2: tensor map encode failed");
	vk::VP p;
	p.w = (const uint8_t*)w.data_ptr(); p.esc = (const int2*)esc.data_ptr(); p.out = out.data_ptr();
	p.M = M; p.LDO = ldo; p.K = K; p.pmax = pmax; p.base4 = base4; p.P = P; p.trig = trig;
	p.rc = RTR >= 2 ? g_vk_rc : nullptr;
	p.xg = (const __nv_bfloat16*)x.data_ptr();
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(ncta); cfg.blockDim = dim3(C::NTH); cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = g_vk_pdl ? 1 : 0;
	cudaError_t e = cudaLaunchKernelEx(&cfg, kern, map, p);
	TORCH_CHECK(e == cudaSuccess, "vk2 launch: ", cudaGetErrorString(e));
	return 0;
}

int64_t vk2(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor out, int64_t cfg, int64_t ldo, int64_t pmax,
						int64_t base4, int64_t ncta, int64_t P, int64_t trig, int64_t query) {
	switch (cfg) {
@@VK_DISPATCH@@
	}
	TORCH_CHECK(false, "vk2: unknown cfg");
	return -1;
}
'''
_VK_CPP = ("int64_t vk2(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor out, int64_t cfg, int64_t ldo, "
 "int64_t pmax, int64_t base4, int64_t ncta, int64_t P, int64_t trig, int64_t query);\nvoid vk_pdl(int64_t v);\nvoid vk_rf(torch::Tensor c);")
_VK_CFGS = {
 ("pool_router", 16): (1, 4, 1, 8, 1, 5, 2, True, True, 1),
 ("pool_router", 32): (2, 4, 1, 8, 1, 3, 2, True, True, 1),
 ("unpooler", 16): (1, 4, 1, 4, 1, 5, 2, False, False, 2),
 ("unpooler", 32): (2, 4, 2, 2, 2, 3, 1, False, False, 1),
 ("qkv_gate", 16): (1, 3, 1, 4, 2, 5, 1, False, False, 1),
 ("qkv_gate", 32): (2, 3, 1, 4, 2, 4, 1, False, False, 1),
 ("o", 16): (1, 4, 1, 4, 1, 4, 2, False, False, 2),
 ("o", 32): (2, 2, 2, 2, 2, 3, 1, False, False, 2),
 ("unpooler_s", 16): (1, 1, 1, 8, 1, 4, 2, False, False, 1),
 ("pooler", 16): (1, 4, 1, 8, 1, 5, 2, False, False, 1),
 ("pool_router_il10", 16): (1, 4, 1, 8, 1, 5, 2, 10, True, 1),
 ("pool_router_il10", 32): (2, 4, 1, 8, 1, 3, 2, 10, True, 1),
 ("pool_router_rf0", 16): (1, 4, 1, 8, 1, 5, 2, 2, True, 1),
 ("pool_router_rf0", 32): (2, 4, 1, 8, 1, 3, 2, 2, True, 1),
 }
_VK_LAYER = {"pool_router": "pooler", "unpooler": "unpooler", "qkv_gate": "qkv_gate", "o": "o", "unpooler_s": "unpooler_s", "pooler": "pooler"}
_VK_ON = 1
_VK_ROUTES = {'pool_router': 1, 'unpooler': 1, 'qkv_gate': 1, 'o': 1, 'unpooler_s': 1, 'pooler': 1}
_VK_LO = {'pool_router': 2, 'unpooler': 9, 'qkv_gate': 1, 'o': 1, 'pooler': 2}
_VK_NAME = "okc_dl_vd_vk2_v2_p2_sqouw7f4f33_pl8_bprw1_de2"
_VK_FLAGS = []
_VK = []
def _vk_src():
 keys = list(_VK_CFGS)
 lines = []
 for i, k in enumerate(keys):
  t = _VK_CFGS[k]
  targs = ", ".join(str(v).lower() if isinstance(v, bool) else str(v) for v in t)
  lines.append(f"    case {i}: return vk_launch_t<{targs}>(x, w, esc, out, (int)ldo, (int)pmax, (int)base4, (int)ncta, "
   f"(int)P, (int)trig, (int)query);")
 return _VK_SRC.replace("@@VK_DISPATCH@@", "\n".join(lines))
def _vk_ext():
 if not _VK:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  _VK.append(load_inline(_VK_NAME, _VK_CPP, cuda_sources=_vk_src(), functions=["vk2", "vk_pdl", "vk_rf"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "-lineinfo"]
   + list(_VK_FLAGS), extra_ldflags=["-lcuda"], verbose=False))
 return _VK[0]
def _vk_tileunits(w):
 n, k = w.shape
 b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 b = b.view(n // 8, 8, k // 64, 4, 2, 4, 2)
 return b.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16).contiguous()
def _vk_pack(w):
 n, k = w.shape
 u = _vk_tileunits(w)
 hi = u >> 8
 e7 = hi & 0x7F
 sign = hi >> 7
 hist = torch.bincount(e7.flatten(), minlength=128).cpu()
 win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
 base = int(win.argmax())
 off = (e7 - base).clamp(0, 7)
 code = ((sign << 3) | off).to(torch.uint8)
 esc = (e7 < base) | (e7 > base + 7)
 T_, U_ = n // 8, k // 64
 c4 = code.view(T_, U_, 32, 4, 4)
 w0 = c4[:, :, :, 0, :] | (c4[:, :, :, 1, :] << 4)
 w1 = c4[:, :, :, 2, :] | (c4[:, :, :, 3, :] << 4)
 codes = torch.cat([w0, w1], dim=-1)
 packed = torch.cat([(u & 0xFF).to(torch.uint8).reshape(T_, U_, 512), codes.reshape(T_, U_, 256)], -1).contiguous()
 low = packed[..., :512].reshape(T_, U_, 32, 16).to(torch.int32)
 cd = packed[..., 512:].reshape(T_, U_, 32, 2, 4).to(torch.int32)
 dcode = torch.stack([cd[..., 0, :] & 15, cd[..., 0, :] >> 4, cd[..., 1, :] & 15, cd[..., 1, :] >> 4], 3).reshape(T_, U_, 32, 16)
 dec = ((((dcode & 7) + base) | ((dcode & 8) << 4)) << 8) | low
 if not bool((dec[~esc] == u[~esc]).all()):
  return None
 idx = esc.nonzero()
 wdec = dec[esc].to(torch.int16).view(torch.bfloat16).float()
 wtrue = u[esc].to(torch.int16).view(torch.bfloat16).float()
 delta = wtrue - wdec
 if not bool(((wdec + delta) == wtrue).all()) or not bool(torch.isfinite(delta).all()):
  return None
 lane, v = idx[:, 2], idx[:, 3]
 rows = idx[:, 0] * 8 + (lane >> 2)
 cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
 return {"packed": packed, "base": base, "rows": rows, "cols": cols, "delta": delta.contiguous()}
def _vk_stream(packed, R, NT, NWR, WSK, UPW):
 dev = packed.device
 T_, U_ = packed.shape[0], packed.shape[1]
 ups = WSK * UPW
 ar = lambda v: torch.arange(v, device=dev)
 s = ar(U_ // ups).view(-1, 1, 1, 1, 1)
 c = ar(T_ * 8 // R).view(1, -1, 1, 1, 1)
 w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
 uu = ar(UPW).view(1, 1, 1, -1, 1)
 j = ar(NT).view(1, 1, 1, 1, -1)
 tile = c * (R // 8) + (w // WSK) * NT + j
 unit = s * ups + (w % WSK) * UPW + uu
 return packed[tile, unit].reshape(-1)
def _vk_router_stream(hi, lo, ncta):
 k = hi.shape[1]
 assert ncta == 128 and k == 8192
 rows = torch.stack([hi.view(64, 4, k), lo.view(64, 4, k)], 1).reshape(512, k)
 u = _vk_tileunits(rows)
 u = u.view(64, 2, 8, 8, 32, 16)
 u = u.permute(2, 0, 1, 3, 4, 5).reshape(8, 128, 8 * 32 * 16)
 b = ((u + 32768) & 0xFFFF) - 32768
 return b.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
def _vk_table(pk, R, ncta):
 rows, cols, delta = pk["rows"], pk["cols"], pk["delta"]
 dev = rows.device
 cta = rows // R
 counts = torch.bincount(cta, minlength=ncta)
 pmax = (int(counts.max()) + 1) if rows.numel() else 1
 pmax += pmax % 2
 order = torch.argsort(cta.long() * 65536 + cols.long())
 cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
 start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
 start[1:] = torch.cumsum(counts, 0)
 slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
 tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
 tab[:, 0, 0] = counts.to(torch.int32)
 tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
 tab[cta, slot, 1] = delta.view(torch.int32)
 return tab.contiguous(), pmax
def _vk_prepare(weights, routes=None):
 st = {}
 packs = {}
 for (route, tokr), cfg in _VK_CFGS.items():
  if routes is not None and route not in routes:
   continue
  if not _VK_ROUTES.get(route, 0):
   continue
  MT, NT, NWR, WSK, UPW, NS, NACC, RTR, F32, MINB = cfg
  w = weights[_VK_LAYER[route]]
  if w.shape[1] >= 65536:
   continue
  if route not in packs:
   packs[route] = _vk_pack(w)
  pk = packs[route]
  if pk is None:
   continue
  R = NWR * NT * 8
  ncta = w.shape[0] // R
  stream = _vk_stream(pk["packed"], R, NT, NWR, WSK, UPW)
  if RTR:
   r = weights["router"].float()
   hi = r.to(torch.bfloat16)
   lo = (r - hi.float()).to(torch.bfloat16)
   stream = torch.cat([stream, _vk_router_stream(hi, lo, ncta)])
  tab, pmax = _vk_table(pk, R, ncta)
  st[(route, tokr)] = {"cfg": list(_VK_CFGS).index((route, tokr)), "w": stream.contiguous(), "esc": tab, "pmax": pmax,
   "base4": pk["base"] * 0x01010101, "ncta": ncta, "nesc": int(pk["rows"].numel()),
   "n": (4096 + 512) if RTR else w.shape[0], "f32": F32, "NS": NS}
 return st
_VK_P = 2
_vk_prev_bf = _bf
_VK_TG = {'qkv_gate': [[8, 0]], 'o': [[32, 0]], 'unpooler_s': [[8, 0]], 'pooler': [[8, 0]]}
_DM_DE = 1
def _vk_tg(layer, m):
 for lim, v in _VK_TG.get(layer, ()):
  if m <= lim:
   return v
 return 1
def _bf(x, layer, n, st):
 m = x.shape[0]
 plans = st.get("vk2") if _VK_ON else None
 if plans and _VK_LO.get(layer, 9) <= m <= 32 and layer in _VK_ROUTES:
  pl = plans.get((layer, 16 if m <= 16 else 32))
  if pl is not None and pl["n"] == n and x.dtype == torch.bfloat16:
   xc = x.contiguous()
   if xc.data_ptr() % 16 == 0:
    out = torch.empty((m, n), dtype=torch.float32 if pl["f32"] else torch.bfloat16, device=x.device)
    _vk_ext().vk2(xc, pl["w"], pl["esc"], out, pl["cfg"], n, pl["pmax"], pl["base4"], pl["ncta"],
     _VK_P if _VK_P else pl["NS"], _vk_tg(layer, m) | (16 if (_DM_DE and layer == "qkv_gate" and m <= 8) else 0), 0)
    return out
 return _vk_prev_bf(x, layer, n, st)
def _vk_unps(x, out, st):
 plans = st.get("vk2") if _VK_ON else None
 pl = plans.get(("unpooler_s", 16)) if plans else None
 if pl is None or pl["n"] != UNPOOL_SLICE or x.dtype != torch.bfloat16 or x.shape[0] > 16:
  return None
 xc = x.contiguous()
 if xc.data_ptr() % 16:
  return None
 _vk_ext().vk2(xc, pl["w"], pl["esc"], out, pl["cfg"], HIDDEN, pl["pmax"], pl["base4"], pl["ncta"],
  _VK_P if _VK_P else pl["NS"], _vk_tg("unpooler_s", xc.shape[0]), 0)
 return out
_vk_prev_prepare = prepare
def prepare(weights):
 state = _vk_prev_prepare(weights)
 if _VK_ON and torch.cuda.get_device_capability(weights["qkv_gate"].device) == (9, 0):
  _vk_ext()
  _vw = {k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
  if "unpooler_s" in _VK_ROUTES:
   _vw["unpooler_s"] = weights["unpooler"][:UNPOOL_SLICE].contiguous()
  state["bf2"]["vk2"] = _vk_prepare(_vw, list(_VK_ROUTES))
  del _vw
  torch.cuda.synchronize()
 return state
_par_prev_prepare = prepare
def _par_prebuild():
 import threading, time as _t
 t0 = _t.time()
 jobs = ([("vm", _vm_get_ext)] + _vm_s6_jobs() if _DVM and _VM_ON else []) + ([("vb", _vb_get_ext5)] if _DM_VB and _VB_ON else []) + [("moe", _sib_get_ext), ("bf", _B_build), ("lt", _dllt), ("rk", rk), ("attn", _A_mod), ("fxb", _fxb),
  ("vk2", lambda: _vk_ext()), ("cpk", lambda: _cpk_build(list(dict.fromkeys(_cpk_inst(inst) for inst, _ in _CPK_ROUTES.values()))))]
 errs = []
 def run(name, fn):
  try:
   fn()
  except Exception as error:
   errs.append((name, str(error).splitlines()[-1][:120] if str(error) else type(error).__name__))
 ths = [threading.Thread(target=run, args=j, daemon=True) for j in jobs]
 for th in ths:
  th.start()
 for th in ths:
  th.join()
 print("PREBUILD %.0fs %s" % (_t.time() - t0, errs), flush=True)
def prepare(weights):
 _par_prebuild()
 return _par_prev_prepare(weights)
_BR2_Z = r'''# okc: problem=muse_bf16_proj
# Third-party code: notice [1] at the top of the file.
import hashlib
from typing import TypedDict
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
class Config(TypedDict):
 m: int
 n: int
 k: int
 layer: str
OLAYER_PRIMARY_CONFIGS = [(16,256,3,3,1,1),(32,128,8,1,1,1),(64,128,4,3,1,1),
 (128,128,4,3,1,1),(128,64,5,3,1,1,2)]
OLAYER_NEARBY_CONFIGS = {
 bn: (bn,128,4,3,1,1) if bn<=128 else (bn,64,min(8,227000//((64+bn)*128+16)),3,1,1)
 for bn in range(72,249,8)
 }
OLAYER_CONFIGS = list(dict.fromkeys(OLAYER_PRIMARY_CONFIGS+list(OLAYER_NEARBY_CONFIGS.values())))
import statistics
import time
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
tt_v10_sm2_SMALLM2_ROUTES = {('o', 1): ((1, 1, 1, 2, 0, 0, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7), (4, 8, 2, 1)), ('pooler', 8): ((1, 1, 1, 1, 0, 0, 1024, 0, 4096, 8192, 2, 16, 8, 1, 6), (2, 16, 8, 1))}
tt_v10_sm2_SMALLM2_ROUTES = {key: value for key, value in tt_v10_sm2_SMALLM2_ROUTES.items() if key == ('pooler', 8)}
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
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
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
from concurrent.futures import ThreadPoolExecutor as _PreparePool
# Third-party code: notice [4] at the top of the file.
import time as _rq_time_mod
_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))
def _c12(fr, dv=1):
 T, KC = fr.shape[:2]
 dev = fr.device
 b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
 h7, sg = (b >> 8) & 127, b >> 15
 win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
 B = int(win.argmax())
 d = h7 - B
 inw = (d >= 0) & (d < 8)
 d = torch.where(inw, d, 0).long()
 C = ((d << torch.tensor(_OS[dv], device=dev)) | (sg.long() << torch.tensor(_SS[dv], device=dev))).sum(-1)
 C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
 lo = (b & 255).to(torch.uint8)
 p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
 p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
 p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
 data = torch.stack((p0, p1, p2), 2).contiguous()
 ei = (~inw).nonzero()
 esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
 tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
 if not torch.equal(_unc12(data, tab, esc, dv), b):
  return None
 return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc
def _unc12(data, tab, esc, dv):
 T, KC = data.shape[:2]
 dev = data.device
 w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
 L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
 C = w[:, :, 2].permute(0, 1, 3, 2)
 off = (C[..., None] >> torch.tensor(_OS[dv], device=dev)) & 7
 sgn = (C[..., None] >> torch.tensor(_SS[dv], device=dev)) & 1
 tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
 hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
 lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
 val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
 if len(esc):
  t, c, j, l, vv, x = esc.t()
  val[t, c, j, l, vv] ^= x << 8
 return val.int()
RQV = [
 ("f12", 128, 8, 1, 5, 0, 0, 0),
 ("f12x", 128, 8, 1, 6, 0, 0, 0),
 ("s0", 128, 8, 1, 1, 0, 0, 0),
 ("s1", 128, 8, 1, 2, 0, 0, 0),
 ("s2", 128, 8, 1, 3, 0, 0, 0),
 ("s3", 128, 8, 1, 4, 0, 0, 0),
 ("s3g2", 128, 8, 2, 4, 0, 0, 0),
 ("s3m1", 128, 8, 1, 4, 1, 0, 0),
 ("s3m2", 128, 8, 1, 4, 2, 0, 0),
 ("s3m2s7", 128, 7, 1, 4, 2, 0, 0),
 ("s3s6", 128, 6, 1, 4, 0, 0, 0),
 ("s3s5", 128, 5, 1, 4, 0, 0, 0),
 ("s3s4", 128, 4, 1, 4, 0, 0, 0),
 ("s3s6h", 128, 6, 1, 4, 0, 0, 1),
 ("s3s5h", 128, 5, 1, 4, 0, 0, 1),
 ("s3s6g2", 128, 6, 2, 4, 0, 0, 0),
 ("s1s6", 128, 6, 1, 2, 0, 0, 0),
 ("s1s5", 128, 5, 1, 2, 0, 0, 0),
 ("s4s6z", 128, 6, 1, 0, 0, 0, 2),
 ("s4s5z", 128, 5, 1, 0, 0, 0, 2),
 ("s4s6hz", 128, 6, 1, 0, 0, 0, 3),
 ("s4s5hz", 128, 5, 1, 0, 0, 0, 3),
 ("s4s5hzi", 128, 5, 1, 0, 0, 1, 3),
 ("s4hz", 128, 8, 1, 0, 0, 0, 3),
 ("n256s5hz", 256, 5, 1, 0, 0, 0, 3),
 ("n256s4hz", 256, 4, 1, 0, 0, 0, 3),
 ("n256s5z", 256, 5, 1, 0, 0, 0, 2),
 ("s3s7", 128, 7, 1, 4, 0, 0, 0),
 ("s3h", 128, 8, 1, 4, 0, 0, 1),
 ("s3m2h", 128, 8, 1, 4, 2, 0, 1),
 ("s4m2z", 128, 8, 1, 0, 2, 0, 3),
 ("r8m2", 128, 8, 1, 8, 2, 0, 0),
 ("s3m2i", 128, 8, 1, 4, 2, 1, 0),
 ("s3g2m1", 128, 8, 2, 4, 1, 0, 0),
 ("s4", 128, 8, 1, 0, 0, 0, 1),
 ("s4m1", 128, 8, 1, 0, 1, 0, 1),
 ("s4z", 128, 8, 1, 0, 0, 0, 3),
 ("s4m1z", 128, 8, 1, 0, 1, 0, 3),
 ("s4g2m1z", 128, 8, 2, 0, 1, 0, 3),
 ("ep", 128, 8, 1, 7, 0, 0, 0),
 ("epst", 128, 8, 1, 7, 0, 0, 4),
 ("ep0", 128, 8, 1, 7, 0, 0, 8),
 ("s4st", 128, 8, 1, 0, 0, 0, 5),
 ("s4zi", 128, 8, 1, 0, 0, 1, 3),
 ("r8", 128, 8, 1, 8, 0, 0, 0),
 ("r8m1", 128, 8, 1, 8, 1, 0, 0),
 ("s3i", 128, 8, 1, 4, 0, 1, 0),
 ("s3m1i", 128, 8, 1, 4, 1, 1, 0),
 ("s4m1zi", 128, 8, 1, 0, 1, 1, 3),
 ("t32s5z", 32, 5, 1, 0, 0, 0, 2),
 ("t32s5hz", 32, 5, 1, 0, 0, 0, 3),
 ("t32s8z", 32, 8, 1, 0, 0, 0, 2),
 ("t32s8hz", 32, 8, 1, 0, 0, 0, 3),
 ("t32s12z", 32, 12, 1, 0, 0, 0, 2),
 ("t32s12hz", 32, 12, 1, 0, 0, 0, 3),
 ("t32g2s8z", 32, 8, 2, 0, 0, 0, 2),
 ("t32m2s8z", 32, 8, 1, 0, 2, 0, 2),
 ("t32s8zi", 32, 8, 1, 0, 0, 1, 2),
 ("h32s8", 32, 8, 1, 0, 0, 0, 20),
 ("h32s8z", 32, 8, 1, 0, 0, 0, 18),
 ("h32s12", 32, 12, 1, 0, 0, 0, 20),
 ("h32s12z", 32, 12, 1, 0, 0, 0, 18),
 ("t16s5z", 16, 5, 1, 0, 0, 0, 2),
 ("t16s5hz", 16, 5, 1, 0, 0, 0, 3),
 ("t16s8z", 16, 8, 1, 0, 0, 0, 2),
 ("t16s8hz", 16, 8, 1, 0, 0, 0, 3),
 ("t16s12z", 16, 12, 1, 0, 0, 0, 2),
 ("t16s12hz", 16, 12, 1, 0, 0, 0, 3),
 ("t16g2s8z", 16, 8, 2, 0, 0, 0, 2),
 ("t16m2s8z", 16, 8, 1, 0, 2, 0, 2),
 ("t16s8zi", 16, 8, 1, 0, 0, 1, 2),
 ("h16s8", 16, 8, 1, 0, 0, 0, 20),
 ("h16s8z", 16, 8, 1, 0, 0, 0, 18),
 ("h16s12", 16, 12, 1, 0, 0, 0, 20),
 ("h16s12z", 16, 12, 1, 0, 0, 0, 18),
 ("t32s3z", 32, 3, 1, 0, 0, 0, 2),
 ("t32s3hz", 32, 3, 1, 0, 0, 0, 3),
 ("t32s4z", 32, 4, 1, 0, 0, 0, 2),
 ("t32s4hz", 32, 4, 1, 0, 0, 0, 3),
 ("t32s5hzi", 32, 5, 1, 0, 0, 1, 3),
 ("t16s3z", 16, 3, 1, 0, 0, 0, 2),
 ("t16s3hz", 16, 3, 1, 0, 0, 0, 3),
 ("t16s4z", 16, 4, 1, 0, 0, 0, 2),
 ("t16s4hz", 16, 4, 1, 0, 0, 0, 3),
 ("t16s5hzi", 16, 5, 1, 0, 0, 1, 3),
 ("t32s5hze", 32, 5, 1, 0, 0, 0, 35),
 ("t32s5ze", 32, 5, 1, 0, 0, 0, 34),
 ("t32s6hze", 32, 6, 1, 0, 0, 0, 35),
 ("t32s6hz", 32, 6, 1, 0, 0, 0, 3),
 ("t32s5hzei", 32, 5, 1, 0, 0, 1, 35),
 ("t16s5hze", 16, 5, 1, 0, 0, 0, 35),
 ("t16s5ze", 16, 5, 1, 0, 0, 0, 34),
 ("t16s6hze", 16, 6, 1, 0, 0, 0, 35),
 ("t16s6hz", 16, 6, 1, 0, 0, 0, 3),
 ("t16s5hzei", 16, 5, 1, 0, 0, 1, 35),
 ("h128s8e", 128, 8, 1, 0, 0, 0, 52),
 ("s4s5hze", 128, 5, 1, 0, 0, 0, 35),
 ("h128s5", 128, 5, 1, 0, 0, 0, 20),
 ("h128s5z", 128, 5, 1, 0, 0, 0, 18),
 ("h128s8", 128, 8, 1, 0, 0, 0, 20),
 ("h128s8z", 128, 8, 1, 0, 0, 0, 18),
 ("s4s5ze", 128, 5, 1, 0, 0, 0, 34),
 ("s4s6ze", 128, 6, 1, 0, 0, 0, 34),
 ]
RQI = {v[0]: i for i, v in enumerate(RQV)}
RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
	const uint8_t* W;
	const uint32_t* esc;
	int ecap;
	__nv_bfloat16* out;
	int* cnt;
	unsigned long long* prof;
	uint32_t* sink;
	int m, N, K, KC, NB, walias, ncnt;
	uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
	asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ bool rq_elect() {
	uint32_t e;
	asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}\n" : "=r"(e));
	return e != 0;
}
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
							 :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
							 :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
	uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
	const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
	a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_decm(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a, uint32_t ml, uint32_t mh) {
	const uint32_t hl = ((C & 0x87878787u) + Tb) ^ ml, hh = ((__funnelshift_r(C, C, 4) & 0x87878787u) + Tb) ^ mh;
	a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unitm(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A, uint32_t ws, uint32_t m) {
	rq_decm(q0.x, q0.y, q2.x, Tb, A, ws == 0 ? m : 0u, ws == 1 ? m : 0u); rq_decm(q0.z, q0.w, q2.y, Tb, A + 4, ws == 2 ? m : 0u, ws == 3 ? m : 0u);
	rq_decm(q1.x, q1.y, q2.z, Tb, A + 8, ws == 4 ? m : 0u, ws == 5 ? m : 0u); rq_decm(q1.z, q1.w, q2.w, Tb, A + 12, ws == 6 ? m : 0u, ws == 7 ? m : 0u);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
	rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
	rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
	while (nxs == (uint32_t)seq) {
		if (lane == (int)((nx >> 12) & 31)) {
			const int r = (int)((nx >> 8) & 15);
			const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
			for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
		}
		++ei;
		if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
		nx = __shfl_sync(0xffffffffu, ec, ei & 31);
		nxs = nx >> 17;
	}
}
__device__ __forceinline__ void rq_fixpl(uint32_t (&A)[16], int seq, uint4& f) {
	while ((f.x >> 17) == (uint32_t)seq) {
		const int r = (int)((f.x >> 8) & 15);
		const uint32_t xr = (f.x & 0x7fu) << (8 + ((f.x >> 7) & 1) * 16);
#pragma unroll
		for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
		f.x = f.y; f.y = f.z; f.z = f.w; f.w = 0xffffffffu;
	}
}
__device__ __forceinline__ void rq_fixpls(uint32_t (&A)[16], int seq, uint4& f) {
	while ((f.x >> 17) == (uint32_t)seq) {
		const uint32_t xr = (f.x & 0x7fu) << (8 + ((f.x >> 7) & 1) * 16);
		switch ((f.x >> 8) & 15) {
      case 0: A[0] ^= xr; break;
      case 1: A[1] ^= xr; break;
      case 2: A[2] ^= xr; break;
      case 3: A[3] ^= xr; break;
      case 4: A[4] ^= xr; break;
      case 5: A[5] ^= xr; break;
      case 6: A[6] ^= xr; break;
      case 7: A[7] ^= xr; break;
      case 8: A[8] ^= xr; break;
      case 9: A[9] ^= xr; break;
      case 10: A[10] ^= xr; break;
      case 11: A[11] ^= xr; break;
      case 12: A[12] ^= xr; break;
      case 13: A[13] ^= xr; break;
      case 14: A[14] ^= xr; break;
      case 15: A[15] ^= xr; break;
		}
		f.x = f.y; f.y = f.z; f.z = f.w; f.w = 0xffffffffu;
	}
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
	for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
	for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
	uint32_t d;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
	return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
struct RqC {
	static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
	static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 16;
};

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
	asm volatile("griddepcontrol.wait;" ::: "memory");
	using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
	constexpr int XB = C::XB, WB = C::WB, ND = C::ND;
	constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
	constexpr bool HW = HINT || (FL & 2097152);
	constexpr int LZN = ZI ? ((FL >> 16) & 7) : 0;
	constexpr bool RES = PRB == 8 || PRB == 10;
	constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
	constexpr bool WON = PRB != 7 && !RES;
	constexpr bool SELF = PRB == 5 || PRB == 6;
	constexpr bool HALF = (FL & 16) != 0;
	constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
	constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
	extern __shared__ __align__(1024) uint8_t smem[];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
	const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
	const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
	const int cb = nb * 128 + 64 * hh;
	const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
	const unsigned long long gt0 = INS ? rq_gt() : 0;
	const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
	constexpr bool PL = (FL & 4096) != 0, PM = PL && (FL & 8192) != 0;
	uint32_t ec = (!PL && warp < NW) ? __ldg(el + lane) : 0u;
  uint4 fpl = (PL && warp < NW) ? __ldg((const uint4*)(el + 4 * lane)) : make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
	if (warp == (EARLY ? 8 : 0) && rq_elect()) {
		for (int i = 0; i < ST; i++) {
			asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
			asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
			asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
		}
		asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
		if (LZN) asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag + 4) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		if (EARLY) {
			const int nbw = p.walias ? nb % p.walias : nb;
			const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
			uint64_t pw = 0, px = 0;
			if (HW) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
			if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
			for (int s = 0; s < ST && s < KCS; s++) {
				rq_expect(full + 8 * s, WB);
				rq_expect(full + 8 * s, XB);
				if (HW) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
				else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
				if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
				else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
			}
		}
	}
	if (tid == 320 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
	__syncthreads();
	const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
	if (warp >= 8) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
		if (warp == 8 && WON && rq_elect()) {
			const int nbw = p.walias ? nb % p.walias : nb;
			const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
			uint64_t pol = 0;
			if (HW) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
			unsigned long long tw = 0;
			const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;
			int slot = 0, r = EARLY ? 1 : 0;
			for (int s = se; s < KCS; s++) {
				if (s >= ST) {
					const unsigned long long t0 = INS ? clock64() : 0;
					rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
					if (INS) tw += clock64() - t0;
				}
				rq_expect(full + 8 * slot, WB);
				if (HW) rq_bulkh(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot, pol);
				else rq_bulk(wring + slot * WB, src + (size_t)s * 12288, WB, full + 8 * slot);
				if (++slot == ST) { slot = 0; r++; }
			}
			if (SELF && !XON) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
			if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
		} else if (warp == 9 && XON && rq_elect()) {
			uint64_t pol = 0;
			if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
			unsigned long long tw = 0;
			const int se = EARLY ? (KCS < ST ? KCS : ST) : 0;
			int slot = 0, r = EARLY ? 1 : 0;
			for (int s = se; s < KCS; s++) {
				if (s >= ST) {
					const unsigned long long t0 = INS ? clock64() : 0;
					rq_wait((SELF ? full : xempty) + 8 * slot, (r & 1) ^ 1);
					if (INS) tw += clock64() - t0;
				}
				rq_expect(full + 8 * slot, XB);
				if (HINT) rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
				else rq_tile(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot);
				if (++slot == ST) { slot = 0; r++; }
			}
			if (SELF) for (int s = (KCS > ST ? KCS - ST : 0); s < KCS; s++) rq_wait(full + 8 * (s % ST), (s / ST) & 1);
			if (INS) p.prof[cta * 32 + 10] = tw;
		} else if (ZI && warp >= 10) {
			const int t = tid - 320, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
			if (LZN) {
				if (lane == 0) {
					uint32_t f = 0;
					for (;;) {
						asm volatile("ld.volatile.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag + 4) : "memory");
						if (f) break;
						__nanosleep(256);
					}
				}
				__syncwarp();
			}
			uint64_t zpol = 0;
			if (FL & 524288) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(zpol));
			for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
				__nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
				if (FL & 524288) asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %1, %1, %1}, %2;\n" :: "l"(d), "r"(0), "l"(zpol) : "memory");
				else asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
			}
			asm volatile("fence.proxy.async.global;\n" ::: "memory");
			asm volatile("bar.sync 4, 64;\n" ::: "memory");
			if (t == 0) {
				asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
				uint32_t c = 0;
				for (int it = 0; it < (1 << 22); it++) {
					asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
					if ((int)c >= KS) break;
					__nanosleep(128);
				}
				if ((int)c < KS) asm volatile("trap;");
				asm volatile("fence.proxy.async.global;\n" ::: "memory");
				asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
				if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
			}
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
	if (SELF || (HALF && warp >= 4)) return;
	const int g = warp >> 2, w = warp & 3;
	int ei = 0;
	uint32_t nx = PL ? 0xffffffffu : __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
	uint32_t Tb = p.Tb;
	asm volatile("" : "+r"(Tb));
	const uint32_t wl = wring + warp * 1536 + lane * 16;
	const uint64_t xd0 = rq_desc(xring);
	float D[ND];
	uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
	for (int j = 0; j < GS; j++)
#pragma unroll
		for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
	uint4 Q[GS][3];
#pragma unroll
	for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
	uint32_t sink = 0;
	unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
	if (INS) { tq0 = clock64(); tq = tq0; }
	const unsigned long long gtl0 = INS ? rq_gt() : 0;
	unsigned long long gtw0 = 0;
	const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
	auto ldr = [&](int G, bool rel) {
#pragma unroll
		for (int j = 0; j < GS; j++) {
			const int s = GS * G + j;
			if (s < KCS) {
				const int slot = RES ? 0 : s % ST;
				if (!RES) rq_wait(full + 8 * slot, (s / ST) & 1);
				if (LZN && tid == 0 && s == ((KCS * LZN) >> 3)) asm volatile("st.volatile.shared.u32 [%0], 1;\n" :: "r"(zflag + 4) : "memory");
				if (PRB != 1 && PRB != 2) {
					const uint32_t a = wl + slot * WB;
					Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
				}
			}
		}
		RQ_T1(1);
		if (!RES && rel) {
			__syncwarp();
			if (lane == 0) {
#pragma unroll
				for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(wempty + 8 * ((GS * G + j) % ST));
			}
		}
		RQ_T1(2);
  };
	auto wrel = [&](int G) {
		if (!RES) {
			__syncwarp();
			if (lane == 0) {
#pragma unroll
				for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(wempty + 8 * ((GS * G + j) % ST));
			}
		}
  };
	auto xrel = [&](int G) {
		if (!RES) {
			__syncwarp();
			if (lane == 0) {
#pragma unroll
				for (int j = 0; j < GS; j++) if (GS * G + j < KCS) rq_arrive(xempty + 8 * ((GS * G + j) % ST));
			}
		}
		RQ_T1(7);
  };
	auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
		if (INS) {
			uint32_t t = 0;
#pragma unroll
			for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
			asm volatile("" : "+r"(t));
			sink += t & 1;
			RQ_T1(4);
		}
#pragma unroll
		for (int j = 0; j < GS; j++) {
			if (j < ns) {
				if (PRB == 10) {
#pragma unroll
					for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
				} else {
					if (PM) {
						const bool hit = (fpl.x >> 17) == (uint32_t)(GS * G + j);
						const uint32_t wsel = hit ? ((fpl.x >> 9) & 7u) : 8u;
						const uint32_t msk = (fpl.x & 0x7fu) << (8 * (((fpl.x >> 7) & 1u) | (((fpl.x >> 8) & 1u) << 1)));
						rq_unitm(Q[j][0], Q[j][1], Q[j][2], Tb, A[j], wsel, msk);
						if (hit) { fpl.x = fpl.y; fpl.y = fpl.z; fpl.z = fpl.w; fpl.w = 0xffffffffu; rq_fixpl(A[j], GS * G + j, fpl); }
          } else {
          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
					if (PL) { if (FL & 16384) rq_fixpls(A[j], GS * G + j, fpl); else rq_fixpl(A[j], GS * G + j, fpl); }
					else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
					}
				}
			}
		}
		RQ_T1(3);
  };
	auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {
		constexpr int NS = decltype(NSC)::value;
		rq_facc<ND>(D);
		asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
		for (int j = 0; j < NS; j++) {
			const int s = GS * G + j;
			const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : s % ST) * XB) >> 4);
#pragma unroll
			for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
		}
		asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
		rq_facc<ND>(D);
		if (INS && G == 0) gtw0 = rq_gt();
		RQ_T1(5);
  };
	auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
		for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
	if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
		for (int G = 0; G < NGT; G++) {
			ldr(G, true);
			if (PRB == 3) {
				dec(G, KCS - GS * G, A0);
#pragma unroll
				for (int j = 0; j < GS; j++)
#pragma unroll
					for (int i = 0; i < 16; i++) sink ^= A0[j][i];
			}
			if (PRB != 1) xrel(G);
		}
	} else if (PRB == 0 || PRB == 4 || RES) {
		uint32_t A2[GS][16];
#pragma unroll
		for (int j = 0; j < GS; j++)
#pragma unroll
			for (int i = 0; i < 16; i++) A2[j][i] = 0u;
		auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
			if (WM == 0) {
				dec(G, decltype(NSC)::value, A);
				mma(G, NSC, A);
				wrel(G);
				if (G + 1 < NGT) ldr(G + 1, false);
				asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
				fa(Ap);
				RQ_T1(6);
				if (G > 0) xrel(G - 1);
			} else if (WM == 1) {
				mma(G, NSC, A);
				if (G + 1 < NGT) { ldr(G + 1, !(FL & 1048576)); dec(G + 1, KCS - GS * (G + 1), An); if (FL & 1048576) wrel(G + 1); }
				asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
				fa(A);
				RQ_T1(6);
				xrel(G);
			} else {
				mma(G, NSC, A);
				if (G + 1 < NGT) { ldr(G + 1, !(FL & 1048576)); dec(G + 1, KCS - GS * (G + 1), An); if (FL & 1048576) wrel(G + 1); }
				asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
				fa(Ap);
				RQ_T1(6);
				if (G > 0) xrel(G - 1);
			}
		};
		using FULLR = std::integral_constant<int, GS>;
		using ONER = std::integral_constant<int, 1>;
		ldr(0, WM != 0 && !(FL & 1048576));
		if (WM != 0) dec(0, GS, A0);
		if (WM != 0 && (FL & 1048576)) wrel(0);
		int G = 0;
		if (WM == 2) {
			round(0, FULLR{}, A0, A1, A2);
			G = 1;
#pragma unroll 1
			for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
			if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
			if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
			if (GS > 1 && NGT > NGF) {
				const int b = G % 3;
				if (b == 0) round(G, ONER{}, A0, A1, A2);
				else if (b == 1) round(G, ONER{}, A1, A2, A0);
				else round(G, ONER{}, A2, A0, A1);
				G++;
			}
		} else {
			round(0, FULLR{}, A0, A1, A1);
			G = 1;
#pragma unroll 1
			for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
			if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
			if (GS > 1 && NGT > NGF) {
				if (G & 1) round(G, ONER{}, A1, A0, A0);
				else round(G, ONER{}, A0, A1, A1);
				G++;
			}
		}
		asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
		rq_facc<ND>(D);
		fa(A0); fa(A1); fa(A2);
		if (WM != 1) xrel(NGT - 1);
	}
	if (INS) pc[0] = clock64() - tq0;
  asm volatile("griddepcontrol.launch_dependents;");
	const unsigned long long gtl1 = INS ? rq_gt() : 0;
	RQ_T0();
	if (PRB == 0 || PRB == 7) {
		if (PRB == 7) {
#pragma unroll
			for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
		}
		const unsigned long long ce0 = INS ? clock64() : 0;
		unsigned long long ce[5] = {0, 0, 0, 0, 0};
		asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
		if (INS) ce[0] = clock64() - ce0;
		const uint32_t slab = xring + g * XB;
		const int j = lane >> 3, rr = lane & 7;
#pragma unroll
		for (int pp = 0; pp < NT / 16; pp++) {
			const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
			const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
			const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
			const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
			asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
		}
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
		if (INS) ce[1] = clock64() - ce0;
		if (w == 0 && rq_elect()) {
			if (ZI) {
				uint32_t f = 0;
				for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
				if (!f) asm volatile("trap;");
				asm volatile("fence.proxy.async.global;\n" ::: "memory");
			}
			if (INS) ce[2] = clock64() - ce0;
			if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
															 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
			else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
																			 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
			asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
			if (INS) ce[3] = clock64() - ce0;
			asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
			if (INS) ce[4] = clock64() - ce0;
		}
		RQ_T1(8);
		if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
			for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
		}
	} else {
		if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
	}
	if (INS && w == 0 && lane == 0) {
#pragma unroll
		for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
		if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
	}
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
													const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
													CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
	static RqEnc enc = nullptr;
	if (!enc) {
		void* fn = nullptr;
		cudaDriverEntryPointQueryResult q;
		if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
		enc = (RqEnc)fn;
	}
	if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
	cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
	cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
	cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
	cuuint32_t estr[2] = {1, 1};
	return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
						 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
	using C = RqC<NT, ST, GS, PRB, WM, INS, FL>;
	auto k = rq<NT, ST, GS, PRB, WM, INS, FL>;
	if (info) {
		cudaFuncAttributes a;
		if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
		return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
	}
	if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
	if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
	RqTmap tx, to;
	int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
	if (r) return r;
	r = rq_map(&to, out.data_ptr(), p.N, p.m, NT);
	if (r) return r;
	static bool once = false;
	if (!once) {
		if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
		once = true;
	}
	{ cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(p.NB * ((FL & 16) ? 2 : 1), KS); lc.blockDim = dim3(384); lc.dynamicSmemBytes = C::SMEM;
		lc.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute at1[1]; at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
		at1[0].val.programmaticStreamSerializationAllowed = 1; lc.attrs = at1; lc.numAttrs = 1; cudaLaunchKernelEx(&lc, k, p, tx, to); }
	const cudaError_t e = cudaGetLastError();
	return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor cnt, int64_t KS,
							int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
	RqP p = {};
	if (!info) {
		if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
		if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
		const int64_t nl = KS * W.size(0) * 8;
		if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
		if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
		p.ncnt = (int)cnt.numel();
		p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
		p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
		p.prof = prof.numel() >= KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
		p.sink = (uint32_t*)sink.data_ptr();
		p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
		p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);
	}
	switch (v) {
@@CASES@@
	}
	return -2;
}
"""
def _rqwg(n):
 nd = n // 2
 d = ", ".join("%%%d" % i for i in range(nd))
 a = ", ".join("%%%d" % (nd + i) for i in range(4))
 outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
 return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
  "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
  "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
  "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
  % (n, nd, nd + 5, n, d, a, nd + 4, outs))
def _rqss(n):
 nd = n // 2
 d = ", ".join("%%%d" % i for i in range(nd))
 outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
 return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
  "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
  "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
  "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
  % (n, nd, nd + 2, n, d, nd, nd + 1, outs))
def _rqsrc(vs):
 cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8]))
  for i, v in enumerate(vs))
 return RQCU.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace("@@CASES@@", cases)
def _pack_nat(w):
 N, K = w.shape
 W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
 return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()
def _rqpack(w):
 N, K = w.shape
 c = _c12(_pack_nat(w), 1)
 if c is None or N % 128:
  return None
 data, tab, esc = c
 T, KC = data.shape[:2]
 lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
 return lay, tab, esc
def _rqunpack(lay, tab, esc, N, K):
 NB, KC = lay.shape[:2]
 data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
 v = _unc12(data, tab, esc, 1)
 W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
 return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)
def _rqesc(esc6, NB, KC, KS, dev):
 G = KS * NB * 8
 if len(esc6):
  tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
  nb, wt = tile // 8, tile % 8
  s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
  ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
  u = ch - s0[ks]
  ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
  gw = (ks * NB + nb) * 8 + wt
  o = torch.argsort(gw * 65536 + u)
  gw, ent = gw[o], ent[o]
  rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
  cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
 else:
  cap = 32
 arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
 if len(esc6):
  arr[gw * cap + rank] = ent
 arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
 return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)
RQ_ROUTES = [('qkv_gate', 32, 't32s5hze', 7), ('qkv_gate', 128, 's4s5ze', 7), ('qkv_gate', 16, 't16s5hze', 7), ('pooler', 128, 's4s5z', 4), ('pooler', 32, 't32s5hze', 4), ('unpooler', 32, 't32s6hze', 2), ('unpooler', 128, 's4s6ze', 2)]
RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
_rq_ext = [None]
RQ_CHUNK = 2
_rq_chunks = []
_rq_threads = []
def _rq_variants():
 return [RQV[RQI[nm]] for nm in dict.fromkeys(r[2] for r in RQ_ROUTES)]
def _rq_build_chunk(i, vs):
 src = _rqsrc(vs)
 tag = "okc_bf16_rq_%s" % hashlib.sha256(src.encode()).hexdigest()[:12]
 try:
  ext = load_inline(tag, cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);",
   cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=RQFLAGS, verbose=False)
  _rq_chunks[i] = ([v[0] for v in vs], ext, None)
 except Exception as error:
  _rq_chunks[i] = ([v[0] for v in vs], None, str(error).splitlines()[-1][:200] if str(error) else "error")
def _rq_start_build():
 import threading
 if _rq_threads:
  return
 vs = _rq_variants()
 groups = [vs[i:i + RQ_CHUNK] for i in range(0, len(vs), RQ_CHUNK)]
 _rq_chunks[:] = [([v[0] for v in g], None, "pending") for g in groups]
 for i, g in enumerate(groups):
  t = threading.Thread(target=_rq_build_chunk, args=(i, g), daemon=True)
  t.start()
  _rq_threads.append(t)
def _rq_build():
 if _rq_ext[0] is None:
  _rq_start_build()
  for t in _rq_threads:
   t.join()
  where = {}
  for ci, (names, ext, err) in enumerate(_rq_chunks):
   if ext is None:
    print("RQ build failed for %s: %s" % (names, err), flush=True)
    continue
   for j, nm in enumerate(names):
    where[nm] = (ci, j)
  _rq_ext[0] = where
 return _rq_ext[0]
def _rq_call(st, p, x, out):
 return _rq_chunks[p["x"]][1].rqrun(p["i"], st[p["lay"]], x, out, st[p["esc"]], st[p["cnt"]], p["KS"], p["tab"], 0, st["rq_e"], st["rq_sink"], 0)
def _rq_val(fn, w, m, n, gen, tol):
 K = w.shape[1]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
 exact = w[:n].t()
 eye = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
 for start in range(0, K, m):
  x = eye[start:start + m]
  if x.shape[0] < m:
   x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
  if fn(x.contiguous(), out) != 0:
   return False, "launch error"
  got = out[: min(m, K - start)]
  want = exact[start:start + got.shape[0]] * 8.0
  if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
   return False, "one-hot mismatch at column %d" % start
 for dist in (1.0, 30.0):
  x = torch.randn((m, K), generator=gen, device=w.device)
  if dist != 1.0:
   x[:, torch.randperm(K, generator=gen, device=w.device)[: K // 100]] *= dist
  x = x.to(torch.bfloat16)
  o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
  fn(x, o)
  ref = x.double() @ w[:n].double().t()
  err = float((o.double() - ref).norm() / ref.norm())
  row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
  if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
   return False, "random rel L2 %.2e row %.2e > %.0e" % (err, row, tol)
 return True, "ok %.1e" % err
def _rq_time_robust(fn, inc, x, out, flush, rounds=7, it=12):
 sink = torch.empty((), dtype=flush.dtype, device=flush.device)
 def graph(body):
  s_ = torch.cuda.Stream()
  s_.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s_):
   body(); body()
  torch.cuda.current_stream().wait_stream(s_)
  torch.cuda.synchronize()
  g = torch.cuda.CUDAGraph()
  with torch.cuda.stream(s_):
   with torch.cuda.graph(g, stream=s_):
    body()
  torch.cuda.current_stream().wait_stream(s_)
  torch.cuda.synchronize()
  return g
 gf = graph(lambda: (torch.amax(flush, out=sink), torch.cuda._sleep(2000), fn(x, out)))
 gi = graph(lambda: (torch.amax(flush, out=sink), torch.cuda._sleep(2000), inc()))
 g0 = graph(lambda: (torch.amax(flush, out=sink), torch.cuda._sleep(2000)))
 def wall(g):
  torch.cuda.synchronize()
  t = _rq_time_mod.time()
  for _ in range(it):
   g.replay()
  torch.cuda.synchronize()
  return (_rq_time_mod.time() - t) * 1e6 / it
 samples = {0: [], 1: [], 2: []}
 gs = (gi, gf, g0)
 for r in range(rounds):
  for k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))[r % 3]:
   samples[k].append(wall(gs[k]))
 mi, mf, m0 = min(samples[0]), min(samples[1]), min(samples[2])
 ia, us = mi - m0, mf - m0
 sane = all(0.0 < t < 5000.0 for v in samples.values() for t in v) and ia > 0.0 and us > 0.0
 return ia, us, ia, sane
RQ_DEFAULT_ON = {(r[0], r[1]) for r in RQ_ROUTES}
RQ_GUARD = 1.15
_rq_prev_kernel_fn = None
SB_PL_ROUTES = {('pooler', 32), ('qkv_gate', 32), ('qkv_gate', 16), ('unpooler', 32), ('unpooler', 128), ('qkv_gate', 128)}
_sb_pl_base = list(RQ_ROUTES)
for _nm in dict.fromkeys(r[2] for r in _sb_pl_base):
 _v = RQV[RQI[_nm]]
 RQV.append((_nm + "L",) + tuple(_v[1:7]) + (_v[7] | 4096 | 0,))
RQI = {v[0]: i for i, v in enumerate(RQV)}
RQ_ROUTES = [(l, m, (nm + "L") if (SB_PL_ROUTES == "all" or (l, m) in SB_PL_ROUTES) else nm, KS) for l, m, nm, KS in _sb_pl_base]
RQ_DEFAULT_ON = {(r[0], r[1]) for r in RQ_ROUTES}
def _rq_variants():
 names = [r[2] for r in RQ_ROUTES] + [r[2][:-1] for r in RQ_ROUTES if RQV[RQI[r[2]]][7] & 4096]
 return [RQV[RQI[nm]] for nm in dict.fromkeys(names)]
def _sb_pl_esc(esc6, NB, KC, KS, dev):
 G = KS * NB * 8
 arr = torch.full((G * 128 + 32,), 0xffffffff, dtype=torch.long, device=dev)
 if len(esc6):
  tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
  nb, wt = tile // 8, tile % 8
  s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
  ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
  u = ch - s0[ks]
  ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
  gl = ((ks * NB + nb) * 8 + wt) * 32 + ln
  o = torch.argsort(gl * 65536 + u)
  gl, ent = gl[o], ent[o]
  rank = torch.arange(len(gl), device=dev) - torch.searchsorted(gl, gl)
  if int(rank.max()) >= 4:
   return None
  arr[gl * 4 + rank] = ent
 arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
 return arr.contiguous()
def _rq_prepare(st, weights):
 t0 = _rq_time_mod.time()
 st["rq"] = {}
 dev = weights["qkv_gate"].device
 st["rq_e"] = torch.empty(0, dtype=torch.int64, device=dev)
 st["rq_sink"] = torch.zeros(4, dtype=torch.int32, device=dev)
 where = _rq_build()
 flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
 gen = torch.Generator(device=dev).manual_seed(12828)
 packs = {}
 for layer, m, nm, KS in RQ_ROUTES:
  if _rq_time_mod.time() - t0 > 150:
   print("RQ %s m=%d skipped (budget)" % (layer, m), flush=True)
   continue
  w = weights[layer].contiguous()
  n, K = w.shape
  if layer not in packs:
   pk = _rqpack(w)
   if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
    print("RQ %s pack not exact" % layer, flush=True)
    packs[layer] = None
   else:
    packs[layer] = pk
    st["rq_lay_" + layer] = pk[0]
    st["rq_cnt_" + layer] = torch.zeros(4 * pk[0].shape[0], dtype=torch.int32, device=dev)
  pk = packs[layer]
  if pk is None:
   continue
  lay, tab, esc6 = pk
  PLr = bool(RQV[RQI[nm]][7] & 4096)
  if PLr:
   ekl = "rq_escL_%s_%d" % (layer, KS)
   if ekl not in st:
    arr = _sb_pl_esc(esc6, lay.shape[0], lay.shape[1], KS, dev)
    if arr is not None:
     st[ekl] = arr
   if ekl not in st:
    print("RQ %s m=%d PL lists over 4 per lane -> warp-list variant %s" % (layer, m, nm[:-1]), flush=True)
    nm, PLr = nm[:-1], False
  ek = "rq_esc%s_%s_%d" % ("L" if PLr else "", layer, KS)
  if ek not in st:
   st[ek] = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
  if nm not in where:
   continue
  p = {"x": where[nm][0], "i": where[nm][1], "lay": "rq_lay_" + layer, "esc": ek, "cnt": "rq_cnt_" + layer, "KS": KS, "tab": int(tab), "n": n}
  fn = lambda xx, oo, p=p: _rq_call(st, p, xx, oo)
  x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
  out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
  try:
   r = fn(x, out)
   torch.cuda.synchronize()
   if r != 0:
    print("RQ %s m=%d %s launch error %d" % (layer, m, nm, r), flush=True)
    continue
   tol = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3}.get(KS, 8e-3)
   ok, msg = _rq_val(fn, w, m, n, gen, tol)
   torch.cuda.synchronize()
   cnt = st["rq_cnt_" + layer]
   if int(cnt.abs().sum()):
    cnt.zero_()
    ok, msg = False, "counters not reset"
   if not ok:
    print("RQ %s m=%d %s INVALID %s" % (layer, m, nm, msg), flush=True)
    continue
   inc = lambda xx=x: _rq_prev_kernel_fn({"x": xx, "config": {"m": m, "n": n, "k": K, "layer": layer}}, st)
   ia, us, ib, sane = _rq_time_robust(fn, inc, x, out, flush)
   base = min(ia, ib)
  except Exception as error:
   print("RQ %s m=%d %s ERROR %s" % (layer, m, nm, str(error).splitlines()[-1][:160]), flush=True)
   continue
  if sane:
   pick, why = us < base * RQ_GUARD, "timed, guard x%.2f" % RQ_GUARD
  else:
   pick, why = (layer, m) in RQ_DEFAULT_ON, "TIMING UNRELIABLE -> default"
  print("RQ %s m=%d %s KS%d %.2f us vs incumbent %.2f/%.2f (%s) [%s] -> %s" % (layer, m, nm, KS, us, ia, ib, msg, why, "rq" if pick else "incumbent"), flush=True)
  if pick:
   st["rq"][(layer, m)] = p
 torch.cuda.synchronize()
 print("RQ prepare %.0fs, routes %s" % (_rq_time_mod.time() - t0, sorted(st["rq"])), flush=True)
RQV.append(('b10s5_540706L', 128, 5, 1, 0, 0, 0, 544802))
RQV.append(('b10s5_540706', 128, 5, 1, 0, 0, 0, 524322))
RQV.append(('b10s6_278562L', 128, 6, 1, 0, 0, 0, 282658))
RQV.append(('b10s6_278562', 128, 6, 1, 0, 0, 0, 262178))
RQV.append(('t32s5hzeW', 32, 5, 1, 0, 0, 0, 2097186))
RQV.append(('t32s5hzeWL', 32, 5, 1, 0, 0, 0, 2101282))
RQV.append(('t16s5hzeW', 16, 5, 1, 0, 0, 0, 2097186))
RQV.append(('t16s5hzeWL', 16, 5, 1, 0, 0, 0, 2101282))
RQI = {v[0]: i for i, v in enumerate(RQV)}
RQ_ROUTES = [('qkv_gate', 32, 't32s5hzeWL', 7), ('qkv_gate', 128, 'b10s5_540706L', 7), ('qkv_gate', 16, 't16s5hzeWL', 7), ('pooler', 128, 'b10s5_540706L', 4), ('pooler', 32, 't32s5hzeL', 4), ('unpooler', 32, 't32s6hzeL', 2), ('unpooler', 128, 'b10s6_278562L', 2)]
RQ_DEFAULT_ON = {(r[0], r[1]) for r in RQ_ROUTES}
'''
_BR2_ROUTES = {'qkv_gate': {32: 'a', 128: 'a'}, 'unpooler': {32: 'a', 128: 'a'}}
_BR2_MOD = []
_BR2_WIN = [False]
def _br2_mod():
 if not _BR2_MOD:
  import types
  m = types.ModuleType("okc_dl_br2")
  exec(compile(_dzli_src(_BR2_Z), "okc_dl_br2", "exec"), _dzli_ns(m.__dict__))
  _BR2_MOD.append(m)
 return _BR2_MOD[0]
_br2_prev_prepare = prepare
def _br2_rq_prepare(weights):
 m = _br2_mod()
 want = {(l, mm) for l, d in _BR2_ROUTES.items() for mm in d}
 m.RQ_ROUTES = [r for r in m.RQ_ROUTES if (r[0], r[1]) in want]
 m.RQ_DEFAULT_ON = {(r[0], r[1]) for r in m.RQ_ROUTES}
 m._rq_time_robust = lambda fn, inc, x, out, flush, **k: (1.0, 1.0, 1.0, False)
 st = {}
 m._rq_prepare(st, {k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
 missing = want - set(st["rq"])
 if missing:
  print("rq: routes not prepared (fall back to the default path): %s" % sorted(missing), flush=True)
 return st
def prepare(weights):
 st = _br2_prev_prepare(weights)
 st["lt"]["br2"] = _br2_rq_prepare(weights)
 st["bf2"]["_br2_lt"] = st["lt"]
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 return st
def _br2_run(x, layer, n, st):
 m = x.shape[0]
 p = st.get("br2")
 w = _BR2_ROUTES.get(layer, {}).get(m)
 if p is None or w is None or not x.is_contiguous() or (w == "s" and not _BR2_WIN[0]) or (w == "f" and _BR2_WIN[0]):
  return None
 q = p["rq"].get((layer, m))
 if q is None or q["n"] != n:
  return None
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 return out if _br2_mod()._rq_call(p, q, x, out) == 0 else None
_br2_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 if not f32:
  y = _br2_run(x, layer, n, st)
  if y is not None:
   return y
 return _br2_prev_lt(x, layer, n, st, f32)
_br2_prev_bf = _bf
def _bf(x, layer, n, st):
 y = _br2_run(x, layer, n, st.get("_br2_lt", {})) if layer in _BR2_ROUTES else None
 return y if y is not None else _br2_prev_bf(x, layer, n, st)
_br2_prev_kfn = kernel_fn
def kernel_fn(data, state):
 _BR2_WIN[0] = bool(data["config"].get("window"))
 return _br2_prev_kfn(data, state)
_OLP_TRIG_G = {(16, "sliding", 8): 4, (32, "sliding", 8): 4}
_OLP_ON = [False]
_olp_prev_le8 = _Akernel_fn_le8
def _olp_le8(data):
 cfg = data["config"]
 _OLP_ON[0] = (cfg["batch"], "sliding" if cfg.get("window") else "full", cfg["q_len"]) in _OLP_TRIG_G
 return _olp_prev_le8(data)
_Akernel_fn_le8 = _olp_le8
_PRG_SRC_Z = r'''import torch, os
from torch.utils.cpp_extension import load_inline
PRG_HDR = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
struct alignas(64) PrgTmap { unsigned long long v[16]; };
"""
def _wg(n):
 regs = ",".join("%%%d" % i for i in range(n // 2))
 outs = ",".join('"+f"(d[%d])' % i for i in range(n // 2))
 return ('__device__ __forceinline__ void prg_mma%d(float* d, uint64_t a, uint64_t b) {\n'
  '  asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;\\n" : %s : "l"(a), "l"(b));\n}\n'
  % (n, n, regs, n // 2, n // 2 + 1, outs))
PRG_KERN = r"""
struct PrgF {
	const float* w; __nv_bfloat16* p; const float* bias; const int* ls; int* ids; float* tw; int* lid;
	unsigned char* xa; int* xslot; int* xcnt; unsigned* bar; float* ss; float eps, mult, reps; unsigned long long* dbg;
	const char* dx; long long dxb; int dy;
};
#if PRG_FUSE_SRC
PRG_FUSE_DEV
#endif
#if PRG_FUSE_SRC
__global__ void __launch_bounds__(160) prg_pr_kernel(const float* y, int T, const PrgF f) {
	__shared__ __align__(1024) uint8_t sm[12288 + 1024];
	asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
	prg_phase2<1, 1, 1, false>(y, T, f, sm);
	if (f.dy || f.dx) {
		__syncthreads();
		const int t = blockIdx.x;
		if (t < T) {
			if (f.dy) { const char* yr = (const char*)(y + (size_t)t * 4608);
				for (int i = threadIdx.x; i < 4608 * 4 / 128; i += blockDim.x) asm volatile("discard.global.L2 [%0], 128;" :: "l"(yr + 128 * i) : "memory"); }
			if (f.dx) { const char* xr = f.dx + (size_t)t * f.dxb;
				for (int i = threadIdx.x; i < (int)(f.dxb / 128); i += blockDim.x) asm volatile("discard.global.L2 [%0], 128;" :: "l"(xr + 128 * i) : "memory"); }
		}
	}
}
#endif
"""
PRG_HOST = r"""
typedef CUresult (*PrgEncode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
															const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
															CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PrgEncode prg_enc() {
	static PrgEncode f = nullptr;
	if (!f) {
		cudaDriverEntryPointQueryResult q;
		void* p = nullptr;
		cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
		f = (PrgEncode)p;
	}
	return f;
}
int prg_run(int id, torch::Tensor x, torch::Tensor w, torch::Tensor y, bool pdl) {
	PrgF f = {};
	switch (id) {
@@DISPATCH@@
	}
	return -1;
}
#if PRG_FUSE_SRC
static unsigned long long* g_prg_dbg = nullptr;
int prg_dbg(int64_t p) { g_prg_dbg = (unsigned long long*)p; return 0; }
static const char* g_prg_dx = nullptr; static long long g_prg_dxb = 0; static int g_prg_dy = 0;
int prg_dsc(int64_t dx, int64_t dxb, int64_t dy) { if ((dx & 127) || (dxb & 127)) return -5; g_prg_dx = (const char*)dx; g_prg_dxb = dxb; g_prg_dy = (int)dy; return 0; }
int prg_proute(torch::Tensor y, torch::Tensor pw, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw,
							 torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt, double eps, double mult, double reps, bool pdl) {
	const int T = y.size(0);
	if (y.size(1) != 4608 || T > 384) return 3001;
	PrgF f = {(const float*)pw.data_ptr<float>(), (__nv_bfloat16*)p.data_ptr(), (const float*)bias.data_ptr<float>(),
						(const int*)ls.data_ptr<int>(), ids.data_ptr<int>(), tw.data_ptr<float>(), lid.data_ptr<int>(),
						xa.numel() > 0 ? (unsigned char*)xa.data_ptr() : (unsigned char*)nullptr, xslot.data_ptr<int>(), xcnt.data_ptr<int>(), nullptr, nullptr,
						(float)eps, (float)mult, (float)reps, g_prg_dbg, g_prg_dx, g_prg_dxb, g_prg_dy};
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(T); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
	return (int)cudaLaunchKernelEx(&cfg, prg_pr_kernel, (const float*)y.data_ptr<float>(), T, f);
}
int prg_fused(int id, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor pw, torch::Tensor p, torch::Tensor bias,
							torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot,
							torch::Tensor xcnt, torch::Tensor bar, torch::Tensor ss, double eps, double mult, double reps, bool pdl) {
	PrgF f = {(const float*)pw.data_ptr<float>(), (__nv_bfloat16*)p.data_ptr(), (const float*)bias.data_ptr<float>(),
						(const int*)ls.data_ptr<int>(), ids.data_ptr<int>(), tw.data_ptr<float>(), lid.data_ptr<int>(),
						xa.numel() > 0 ? (unsigned char*)xa.data_ptr() : (unsigned char*)nullptr, xslot.data_ptr<int>(), xcnt.data_ptr<int>(), (unsigned*)bar.data_ptr<int>(),
						ss.data_ptr<float>(), (float)eps, (float)mult, (float)reps, g_prg_dbg};
	switch (id) {
@@FDISPATCH@@
	}
	return -1;
}
#endif
"""
PRG_PHASE2 = r"""
__device__ __forceinline__ void prg_stamp(unsigned long long* dbg, int i, int who = 0) {
	if (dbg && threadIdx.x == who) {
		unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
		dbg[((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 + i] = t;
	}
}
__device__ __forceinline__ void prg_bar(unsigned* bar, int G) {
	__syncthreads();
	if (threadIdx.x == 0) {
		asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(bar) : "memory");
		unsigned c = 0;
		for (long long it = 0;; it++) {
			asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(bar) : "memory");
			if ((int)c >= G) break;
			if (it > (1ll << 26)) __trap();
		}
		const unsigned o = atomicAdd(bar + 1, 1u);
		if (o == (unsigned)G - 1) { bar[0] = 0u; bar[1] = 0u; bar[2] = 0u; }
	}
	__syncthreads();
}
__device__ __forceinline__ void prg_route_tok(const float* yr, int t, int lane, const PrgF& f, float* ssc, int* xs, int ls, const float (&bb8)[8]) {
	float lg8[8];
#pragma unroll
	for (int i = 0; i < 8; i++) lg8[i] = __ldcg(yr + 4096 + lane + 32 * i) + __ldcg(yr + 4352 + lane + 32 * i);
	unsigned k32[8];
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int e = lane + 32 * i;
		const float sg = 1.f / (1.f + expf(-(lg8[i] * f.mult)));
		ssc[e] = sg;
		k32[i] = (ra_ord(sg + bb8[i]) & 0xFFFFFF00u) | (unsigned)(255 - e);
	}
	const int myid = ra_top8_32(k32, lane);
	__syncwarp();
	const float sk = ssc[myid & 255];
	float sum = 0.f;
#pragma unroll
	for (int k = 0; k < 8; k++) sum += __shfl_sync(0xffffffffu, sk, k);
	if (lane < 8) {
		const int l = (myid - ls + 256) % 256;
		f.ids[t * 8 + lane] = myid; f.tw[t * 8 + lane] = sk / (sum + f.reps); f.lid[t * 8 + lane] = l;
		int sv = -1;
		if (l >= 0 && l < 32) sv = (l << 10) | atomicAdd(f.xcnt + l, 1);
		xs[lane] = sv; f.xslot[t * 8 + lane] = sv;
	}
	__syncwarp();
}
template <int NWG, int FUSE, int KS, bool BAR = true, int RF = 0>
__device__ __forceinline__ void prg_phase2(const float* y, int T, const PrgF& f, uint8_t* smem, uint8_t* rfs = nullptr) {
	const int G = gridDim.x * gridDim.y * gridDim.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const bool rt = warp >= 4 * NWG;
	const int j = rt ? warp - 4 * NWG : (warp >> 2);
	const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
	const int t = cta + G * j;
	const bool act = j < NWG && t < T;
	float4 wv[8];
	float bb8[8];
	int ls = 0;
	if (act && !rt) {
#pragma unroll
		for (int i = 0; i < 8; i++) wv[i] = __ldg(reinterpret_cast<const float4*>(f.w) + (tid & 127) + 128 * i);
	}
	if (act && rt && !RF) {
#pragma unroll
		for (int i = 0; i < 8; i++) bb8[i] = __ldg(f.bias + lane + 32 * i);
		ls = __ldg(f.ls);
	}
	prg_stamp(f.dbg, 1);
	if (BAR) prg_bar(f.bar, G);
	prg_stamp(f.dbg, 2);
	if (!act) return;
	uint8_t* sm = smem + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem) & 1023u)) & 1023u) + j * 12288;
	unsigned char* xrow = sm;
	float* red = reinterpret_cast<float*>(sm + 8192);
	float* ssc = reinterpret_cast<float*>(sm + 8192 + 64);
	unsigned* cbits = reinterpret_cast<unsigned*>(sm + 8192 + 64 + 1024);
	int* xs = RF ? reinterpret_cast<int*>(rfs + j * 1152 + 1024) : reinterpret_cast<int*>(sm + 8192 + 64 + 1024 + 128);
	unsigned char* slid = sm + 8192 + 64 + 1024 + 128 + 32;
	const float* yr = y + (size_t)t * 4608;
	if (rt) {
		if (RF) return;
		prg_route_tok(yr, t, lane, f, ssc, xs, ls, bb8);
		asm volatile("bar.sync %0, 160;\n" :: "r"(1 + j) : "memory");
		return;
	}
	const int lt = tid & 127, wq = (tid >> 5) & 3;
	float4 v[8];
	float sst = 0.f;
	if (FUSE == 2) sst = __ldcg(f.ss + t);
#pragma unroll
	for (int i = 0; i < 8; i++) v[i] = __ldcg(reinterpret_cast<const float4*>(yr) + lt + 128 * i);
	if (FUSE != 2) {
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; i++) ss += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
		if (lane == 0) red[wq] = ss;
		asm volatile("bar.sync %0, 128;\n" :: "r"(4 + j) : "memory");
		sst = red[0] + red[1] + red[2] + red[3];
	}
	const float r = rsqrtf(sst / 4096.f + f.eps);
	prg_stamp(f.dbg, 4);
#pragma unroll
	for (int i = 0; i < 8; i++) {
		const int c = 4 * (lt + 128 * i);
		const float4 ww = wv[i];
		__nv_bfloat162 a = __floats2bfloat162_rn(v[i].x * r * ww.x, v[i].y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v[i].z * r * ww.z, v[i].w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		if (!f.xa) *reinterpret_cast<uint2*>(f.p + (size_t)t * 4096 + c) = pk;
		*reinterpret_cast<uint32_t*>(xrow + xperm(c)) = pk.x;
		*reinterpret_cast<uint32_t*>(xrow + xperm(c + 2)) = pk.y;
	}
	prg_stamp(f.dbg, 5);
	asm volatile("bar.sync %0, 160;\n" :: "r"(1 + j) : "memory");
	prg_stamp(f.dbg, 6);
	if (KS != 1) {
		float4* yw = reinterpret_cast<float4*>(const_cast<float*>(yr));
		for (int q = lt; q < 4608 / 4; q += 128) yw[q] = make_float4(0.f, 0.f, 0.f, 0.f);
	}
	if (FUSE == 2 && lt == 0) f.ss[t] = 0.f;
#pragma unroll
	for (int q = lt; q < 512; q += 128) {
		const uint4 w16 = *reinterpret_cast<const uint4*>(xrow + q * 16);
#pragma unroll
		for (int rr = 0; rr < 8; ++rr) {
			const int sv = xs[rr];
			if (sv < 0) continue;
			const size_t row = (size_t)((sv >> 10) * 6 + ((sv & 1023) >> 6)) * 64 + (sv & 63);
			*reinterpret_cast<uint4*>(f.xa + row * 8192 + q * 16) = w16;
		}
	}
	prg_stamp(f.dbg, 3);
}
"""
def build(cfgs, name="okc_dl_prg", rk_src=None, pr2=False):
 cfgs = [(tuple(c) + (0, 1, 1, 1, 0, 0, 0)[len(c) - 5:]) for c in cfgs]
 fuse = any(c[5] for c in cfgs) or pr2
 bns = sorted({c[1] for c in cfgs})
 src = (rk_src + "\n#define PRG_FUSE_SRC 1\n") if fuse else "#define PRG_FUSE_SRC 0\n"
 src += PRG_HDR + "".join(_wg(n) for n in bns)
 src += "template <int BN> __device__ __forceinline__ void prg_mma(float* d, uint64_t a, uint64_t b);\n"
 for n in bns:
  src += "template <> __device__ __forceinline__ void prg_mma<%d>(float* d, uint64_t a, uint64_t b) { prg_mma%d(d, a, b); }\n" % (n, n)
 src += PRG_KERN.replace("PRG_MMA(", "prg_mma<BN>(").replace("PRG_FUSE_DEV", PRG_PHASE2 if fuse else "")
 disp = "\n".join("    case %d: return prg_launch_t<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d>(x, w, y, pdl, f);" % ((i,) + c) for i, c in enumerate(cfgs) if not c[5])
 fdisp = "\n".join("    case %d: return prg_launch_t<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d>(x, w, y, pdl, f);" % ((i,) + c) for i, c in enumerate(cfgs) if c[5])
 src += PRG_HOST.replace("@@DISPATCH@@", disp).replace("@@FDISPATCH@@", fdisp)
 import hashlib
 h = hashlib.md5(src.encode()).hexdigest()[:10]
 cpp = "int prg_run(int id, torch::Tensor x, torch::Tensor w, torch::Tensor y, bool pdl);"
 fns = ["prg_run"]
 if fuse:
  cpp += ("int prg_fused(int id, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor pw, torch::Tensor p, torch::Tensor bias,"
   " torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot,"
   " torch::Tensor xcnt, torch::Tensor bar, torch::Tensor ss, double eps, double mult, double reps, bool pdl);")
  cpp += "int prg_dbg(int64_t p);int prg_dsc(int64_t dx, int64_t dxb, int64_t dy);"
  cpp += ("int prg_proute(torch::Tensor y, torch::Tensor pw, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw,"
   " torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt, double eps, double mult, double reps, bool pdl);")
  fns += ["prg_fused", "prg_dbg", "prg_proute", "prg_dsc"]
 return load_inline(name + "_" + h, cpp_sources=cpp, cuda_sources=src, functions=fns,
  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DRA_K32=1"],
  extra_ldflags=["-lcuda"], verbose=False)
'''
_PRG_CFGS = [(tuple(c) + (0, 1, 1, 1, 0, 0, 0)[len(c) - 5:]) for c in []]
_PRG_ROUTE = []
_PRG_MOD = []
_PRG_STASH = [None]
_PRG_NOFUSE = False
_PRG_PR2 = range(128, 385)
def _prg_mod():
 if not _PRG_MOD:
  import types
  m = types.ModuleType("okc_dl_prg_mod")
  exec(compile(_dzli_src(_PRG_SRC_Z), "okc_dl_prg_mod", "exec"), _dzli_ns(m.__dict__))
  m.EXT = m.build(_PRG_CFGS, name="okc_dl_prg", rk_src=RK_SRC, pr2=bool(_PRG_PR2))
  _PRG_MOD.append(m)
 return _PRG_MOD[0]
def _prg_cfg(t):
 return next((c for lo, hi, c in _PRG_ROUTE if lo <= t <= hi), None)
_prg_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 if layer == "pool_router" and f32 and n == 4608 and _prg_cfg(x.shape[0]) is not None and x.is_contiguous() and _PRG_MOD:
  _PRG_STASH[0] = x
  return torch.empty((x.shape[0], n), device=x.device, dtype=torch.float32)
 return _prg_prev_lt(x, layer, n, st, f32)
_prg_prev_ra_big = _ra_big
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 x = _PRG_STASH[0]
 if x is None:
  sb = state["sib"]
  if tokens in _PRG_PR2 and _PRG_MOD and _DM_PROUTE and _dm_vb_on(tokens, sb) and "vb_xa" in sb and y.dtype == torch.float32:
   if _PRG_MOD[0].EXT.prg_proute(y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights,
    local_ids, sb["vb_xa"], sb["vb_xslot"], sb["vb_flags"][_VB_FSC:_VB_FSC + 32],
    RMS_EPS, ROUTER_MULT, ROUTE_EPS, True) == 0:
    return None
  return _prg_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
 _PRG_STASH[0] = None
 ext = _prg_mod().EXT
 c = _prg_cfg(tokens)
 if _PRG_CFGS[c][3] != 1:
  y = state["prg_y"][:tokens] if "prg_y" in state else y
 sb = state["sib"]
 if not _PRG_NOFUSE and _DM_PROUTE and _dm_vb_on(tokens, sb) and "vb_xa" in sb and "prg_bar" in state and tokens <= 256 and (_PRG_CFGS[c][3] == 1 or "prg_y" in state):
  rc = ext.prg_fused(c, x, state["pool_router"], y, state["pre_expert_w"], p, state["router_bias"], data["local_start"],
   topk_ids, topk_weights, local_ids, sb["vb_xa"], sb["vb_xslot"], sb["vb_flags"][_VB_FSC:_VB_FSC + 32],
   state["prg_bar"], state["prg_ss"], RMS_EPS, ROUTER_MULT, ROUTE_EPS, True)
  if rc == 0:
   return None
 if _PRG_CFGS[c][3] != 1:
  y = torch.zeros((tokens, 4608), device=x.device, dtype=torch.float32)
 rc = ext.prg_run(_PRG_PLAIN[c], x, state["pool_router"], y, True) if _PRG_PLAIN.get(c) is not None else -1
 if rc != 0:
  y.copy_(torch.mm(x, state["pool_router"].t(), out_dtype=torch.float32))
 return _prg_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
_PRG_PLAIN = {i: next((j for j, d in enumerate(_PRG_CFGS) if d[:5] + d[6:10] + d[11:] == c[:5] + c[6:10] + c[11:] and not d[5] and not d[10]), None) for i, c in enumerate(_PRG_CFGS) if c[5]}
_prg_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   _prg_mod()
  except Exception as e:
   print("prg prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _prg_prev_pb()
 th.join()
_prg_prev_prepare = prepare
def prepare(weights):
 try:
  _prg_mod()
 except Exception as e:
  print("prg build failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 st = _prg_prev_prepare(weights)
 st["prg_bar"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
 if any(c[3] != 1 for c in _PRG_CFGS):
  st["prg_y"] = torch.zeros((256, 4608), dtype=torch.float32, device=weights["pooler"].device)
 st["prg_ss"] = torch.zeros(512, dtype=torch.float32, device=weights["pooler"].device)
 torch.cuda.synchronize()
 return st
_BP_RF = 1
_BP_RF_P = {16: 2, 32: 2}
_BP_RO = {16: 0, 32: 0}
_BP_IL = {16: 0, 32: 0}
_BP_RF_SRC = r'''
__global__ void __launch_bounds__(1024) proute2r_kernel(const float* y, const float* __restrict__ w, __nv_bfloat16* p,
		const float* __restrict__ bias, const int* __restrict__ ls_ptr, int M, int TT, float eps, float mult, float reps, RAOut o,
    unsigned* rc, unsigned ncta) {
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  if (blockIdx.x == 0) {
		__shared__ unsigned char slid[32 * 8 * RA_MAXW];
		__shared__ float ssc[32][256];
		__shared__ unsigned bits[RA_NL][RA_MAXW];
		__shared__ int offs[RA_NL], ord[RA_NL];
		float bb[8];
		{
			const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
			bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
		}
		const int ls = *ls_ptr;
		if (tid < RA_NL * RA_MAXW) (&bits[0][0])[tid] = 0u;
		if (tid == 0) {
			unsigned v;
			do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(rc) : "memory"); } while (v < ncta);
			*rc = 0u;
		}
    __syncthreads();
    ra_zero(o, tid, blockDim.x);
    __syncthreads();
		for (int t = wp; t < M; t += 32) {
			const float* yr = y + (size_t)t * 4608 + 4096 + lane * 8;
			const float4 h0 = __ldcg(reinterpret_cast<const float4*>(yr)), h1 = __ldcg(reinterpret_cast<const float4*>(yr) + 1);
      const float4 l0 = __ldcg(reinterpret_cast<const float4*>(yr + 256)), l1 = __ldcg(reinterpret_cast<const float4*>(yr + 256) + 1);
      float lg[8] = {h0.x + l0.x, h0.y + l0.y, h0.z + l0.z, h0.w + l0.w, h1.x + l1.x, h1.y + l1.y, h1.z + l1.z, h1.w + l1.w};
			ra_token(lg, bb, ssc[wp], t, lane, ls, mult, reps, o, bits, slid);
		}
    __syncthreads();
    ra_align(M, TT, o, bits, offs, ord, slid);
    __syncthreads();
  } else {
		const int c = tid * 4;
		const float4 ww = *reinterpret_cast<const float4*>(w + c);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __shared__ float red[32];
    const int t = blockIdx.x - 1;
		const float* yr = y + (size_t)t * 4608;
		const float4 v = __ldcg(reinterpret_cast<const float4*>(yr + tid * 4));
		float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
		for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
		if (lane == 0) red[wp] = ss;
		__syncthreads();
		float tot = 0.f;
#pragma unroll
		for (int i = 0; i < 32; i++) tot += red[i];
		const float r = rsqrtf(tot / 4096.f + eps);
		__nv_bfloat162 a = __floats2bfloat162_rn(v.x * r * ww.x, v.y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v.z * r * ww.z, v.w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		*reinterpret_cast<uint2*>(p + (size_t)t * 4096 + c) = pk;
	}
}
void ra_proute_rf(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
									torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss,
									int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta) {
	const int M = y.size(0);
	TORCH_CHECK(y.size(1) == 4608 && bias.numel() == 256 && M >= 1 && M <= 32, "ra_proute_rf: shape");
	cudaLaunchConfig_t cfg = {};
	cfg.blockDim = dim3(1024); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.gridDim = dim3(M + 1); cfg.attrs = at; cfg.numAttrs = 1;
	RAOut o = ra_mko(ids, tw, lid, meta, sr, rp, flags, ss);
	cudaError_t e = cudaLaunchKernelEx(&cfg, proute2r_kernel, (const float*)y.data_ptr<float>(), (const float*)w.data_ptr<float>(),
			(__nv_bfloat16*)p.data_ptr(), (const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), M, (int)TT, (float)eps,
			(float)mult, (float)reps, o, reinterpret_cast<unsigned*>(rc.data_ptr<int>()), (unsigned)ncta);
	TORCH_CHECK(e == cudaSuccess, "ra_proute_rf launch: ", cudaGetErrorString(e));
}
'''
_BP_RFX = []
def _bp_rfx():
 if not _BP_RFX:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  _BP_RFX.append(load_inline("okc_dl_bprf_rf4_" + __import__("hashlib").md5((RK_SRC + _BP_RF_SRC).encode()).hexdigest()[:10],
   cpp_sources="void ra_proute_rf(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta);",
   cuda_sources=RK_SRC + _BP_RF_SRC, functions=["ra_proute_rf"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1"], verbose=False))
 return _BP_RFX[0]
_BP_Y = [None]
_bp_prev_bf = _bf
def _bf(x, layer, n, st):
 if _BP_RF and layer == "pool_router" and 9 <= x.shape[0] <= 32 and _VK_ON and x.dtype == torch.bfloat16 and "bp_rc" in st:
  m = x.shape[0]
  tk = 16 if m <= 16 else 32
  pl = (st.get("vk2") or {}).get((("pool_router_il%d" % _BP_IL[tk]) if _BP_IL.get(tk) else ("pool_router_rf%d" % _BP_RO[tk]), tk))
  xc = x.contiguous()
  if pl is not None and pl["n"] == n and xc.data_ptr() % 16 == 0:
   out = torch.empty((m, n), dtype=torch.float32, device=x.device)
   e = _vk_ext()
   e.vk_rf(st["bp_rc"])
   e.vk2(xc, pl["w"], pl["esc"], out, pl["cfg"], n, pl["pmax"], pl["base4"], pl["ncta"],
    _BP_RF_P[tk], 0, 0)
   e.vk_rf(st["bp_rc"][:0])
   _BP_Y[0] = (out, pl["ncta"])
   return out
 return _bp_prev_bf(x, layer, n, st)
_bp_prev_ra_big = _ra_big
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 yy = _BP_Y[0]
 _BP_Y[0] = None
 if yy is not None and yy[0] is y:
  global _RA_E
  if _RA_E is None:
   _RA_E = torch.empty(0, dtype=torch.float32, device=y.device)
  rc = state["bf2"]["bp_rc"]
  return _sib_align(local_ids, tokens, state["sib"], ra=lambda TT, meta, sr, rp, fl, ss: _bp_rfx().ra_proute_rf(
   y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids, meta, sr, rp, fl, ss,
   TT, RMS_EPS, ROUTER_MULT, ROUTE_EPS, rc, yy[1]))
 return _bp_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
_bp_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   if _BP_RF:
    _bp_rfx()
  except Exception as e:
   print("rf prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _bp_prev_pb()
 th.join()
_bp_prev_prepare = prepare
def prepare(weights):
 st = _bp_prev_prepare(weights)
 b2 = st.get("bf2")
 if _BP_RF and isinstance(b2, dict) and b2.get("vk2"):
  try:
   _bp_rfx()
   for k in [k for k in _VK_CFGS if k[0].startswith("pool_router_rf") or k[0].startswith("pool_router_il")]:
    pl = b2["vk2"].get(("pool_router", k[1]))
    if pl is not None:
     q = dict(pl)
     q["cfg"] = list(_VK_CFGS).index(k)
     b2["vk2"][k] = q
   b2["bp_rc"] = torch.zeros(4, dtype=torch.int32, device=weights["pooler"].device)
  except Exception as e:
   print("rf build failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 return st
_BP_PB16 = 1
_BP_PB16_KS = 3
_BP_PB16_T = (128,)
_BP_PB16_MOD = []
_BP_PB16_SRC = r'''
__device__ void prw_select16(const __nv_bfloat16* yr, const float* bias, int t, int lane, int ls, float mult, float reps, int* ids, float* tw, int* lid, int* lv) {
	__shared__ float ssc1[256];
	__shared__ unsigned cb1[RA_NL];
	__shared__ unsigned char sl1[8];
	float lg8[8], bb8[8];
	const uint4 hv = __ldcg(reinterpret_cast<const uint4*>(yr + 4096 + lane * 8));
	const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
#pragma unroll
	for (int j = 0; j < 4; j++) { const float2 f = __bfloat1622float2(h2[j]); lg8[2 * j] = 4.f * f.x; lg8[2 * j + 1] = 4.f * f.y; }
	const float4 b0 = reinterpret_cast<const float4*>(bias + lane * 8)[0], b1 = reinterpret_cast<const float4*>(bias + lane * 8)[1];
	bb8[0] = b0.x; bb8[1] = b0.y; bb8[2] = b0.z; bb8[3] = b0.w; bb8[4] = b1.x; bb8[5] = b1.y; bb8[6] = b1.z; bb8[7] = b1.w;
	cb1[lane] = 0u;
	__syncwarp();
	RAOut ro{ids, tw, lid, nullptr, nullptr, nullptr, nullptr, 0, nullptr, 0};
	ra_token_c(lg8, bb8, ssc1, t, 0, lane, ls, mult, reps, ro, cb1, sl1);
	if (lane < 8) lv[lane] = lid[t * 8 + lane];
}
__device__ __forceinline__ void xa_write_ns(int tid, uint2 pk, unsigned char* xa, const int* xs) {
	__shared__ __align__(16) unsigned char xrow[8192];
	*reinterpret_cast<uint32_t*>(xrow + xperm(tid * 4)) = pk.x;
	*reinterpret_cast<uint32_t*>(xrow + xperm(tid * 4 + 2)) = pk.y;
	__syncthreads();
	if (tid < 512) {
		const uint4 w = *reinterpret_cast<const uint4*>(xrow + tid * 16);
#pragma unroll
		for (int r = 0; r < 8; ++r) {
			const int v = xs[r];
			if (v < 0) continue;
			const size_t row = (size_t)((v >> 10) * 6 + ((v & 1023) >> 6)) * 64 + (v & 63);
			*reinterpret_cast<uint4*>(xa + row * 8192 + tid * 16) = w;
		}
	}
}
__global__ void __launch_bounds__(1024) proute16_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ w, __nv_bfloat16* __restrict__ p,
		const float* __restrict__ bias, const int* __restrict__ ls_ptr, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ lid,
		float eps, float mult, float reps, int lt, unsigned char* xa, int* xslot, int* xcnt, int dsy, const char* dsx, int dsxb) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!lt) asm volatile("griddepcontrol.launch_dependents;");
	__shared__ float red[32];
	__shared__ __align__(16) float keys[256];
	__shared__ unsigned char cnt[4][256];
	__shared__ float sels[8];
	__shared__ int seli[8];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, e = tid & 255, q = tid >> 8;
	const __nv_bfloat16* yr = y + (size_t)t * 4352;
	const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(yr + tid * 4));
	const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
	const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
	const float4 v = make_float4(v01.x, v01.y, v23.x, v23.y);
	float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	const float lg = 4.f * __bfloat162float(yr[4096 + e]);
	const float bb = bias[e];
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
	if (lane == 0) red[wp] = ss;
	__shared__ int lv[8], xs[8];
	if (xa) {
		if (wp == 31) {
			asm volatile("bar.arrive 1, 1024;" ::: "memory");
			prw_select16(yr, bias, t, lane, *ls_ptr, mult, reps, ids, tw, lid, lv);
			if (lane < 8) {
				const int l = lv[lane];
				int v = -1;
				if (l >= 0 && l < 32) v = (l << 10) | atomicAdd(xcnt + l, 1);
				xs[lane] = v; xslot[t * 8 + lane] = v;
			}
			asm volatile("bar.sync 2, 1024;" ::: "memory");
		} else {
			asm volatile("bar.sync 1, 1024;" ::: "memory");
			asm volatile("bar.arrive 2, 1024;" ::: "memory");
		}
	} else __syncthreads();
	float tot = 0.f;
#pragma unroll
	for (int i = 0; i < 32; i++) tot += red[i];
	const float r = rsqrtf(tot / 4096.f + eps);
	uint2 xpk;
	{
		const int c = tid * 4;
		const float4 ww = *reinterpret_cast<const float4*>(w + c);
		__nv_bfloat162 a = __floats2bfloat162_rn(v.x * r * ww.x, v.y * r * ww.y);
		__nv_bfloat162 b = __floats2bfloat162_rn(v.z * r * ww.z, v.w * r * ww.w);
		uint2 pk; pk.x = *reinterpret_cast<uint32_t*>(&a); pk.y = *reinterpret_cast<uint32_t*>(&b);
		if (!xa) *reinterpret_cast<uint2*>(p + (size_t)t * 4096 + c) = pk;
		xpk = pk;
	}
	if (xa) {
		__syncthreads();
		xa_write_ns(tid, xpk, xa, xs);
	} else {
		const float s = 1.f / (1.f + expf(-(lg * mult)));
		topk8_rank4(s, s + bb, e, q, keys, cnt, sels, seli, ls_ptr, ids, tw, lid, t, reps);
	}
	if (dsy || dsx) {
		__syncthreads();
		if (dsy && tid < 4352 * 2 / 128) asm volatile("discard.global.L2 [%0], 128;" :: "l"(reinterpret_cast<const char*>(yr) + 128 * tid) : "memory");
		if (dsx) for (int i = tid; i < dsxb / 128; i += blockDim.x) asm volatile("discard.global.L2 [%0], 128;" :: "l"(dsx + (size_t)t * dsxb + 128 * i) : "memory");
	}
	if (lt) asm volatile("griddepcontrol.launch_dependents;");
}
static int g_pr16_dsy = 0; static const char* g_pr16_dsx = nullptr; static int g_pr16_dsxb = 0;
int64_t pr16_dsc(int64_t dsy, int64_t dsx, int64_t dsxb) {
	if ((dsx & 127) || (dsxb & 127)) return -5;
	g_pr16_dsy = (int)dsy; g_pr16_dsx = (const char*)dsx; g_pr16_dsxb = (int)dsxb; return 0;
}
void proute16(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
							torch::Tensor tw, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt, double eps, double mult, double reps,
							int64_t rkp) {
	const int T = y.size(0);
	const bool hx = xa.numel() > 0;
	TORCH_CHECK(y.size(1) == 4352 && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && bias.numel() == 256, "proute16: shape");
	TORCH_CHECK(!hx || (T <= 384 && xslot.numel() >= T * 8 && xcnt.numel() >= 32), "proute16: x shape");
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(T); cfg.blockDim = dim3(1024); cfg.dynamicSmemBytes = 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = (rkp & 1) ? 1 : 0;
	cudaError_t e = cudaLaunchKernelEx(&cfg, proute16_kernel, (const __nv_bfloat16*)y.data_ptr(), (const float*)w.data_ptr<float>(),
			(__nv_bfloat16*)p.data_ptr(), (const float*)bias.data_ptr<float>(), (const int*)ls.data_ptr<int>(), ids.data_ptr<int>(),
			tw.data_ptr<float>(), lid.data_ptr<int>(), (float)eps, (float)mult, (float)reps, (int)((rkp >> 2) & 1),
			hx ? (unsigned char*)xa.data_ptr() : (unsigned char*)nullptr, hx ? xslot.data_ptr<int>() : (int*)nullptr, hx ? xcnt.data_ptr<int>() : (int*)nullptr,
			(g_pr16_dsy && (reinterpret_cast<uintptr_t>(y.data_ptr()) & 127) == 0) ? 1 : 0, g_pr16_dsx, g_pr16_dsxb);
	TORCH_CHECK(e == cudaSuccess, "proute16 launch: ", cudaGetErrorString(e));
}
'''
def _bp_pb16_mod():
 if not _BP_PB16_MOD:
  _BP_PB16_MOD.append(load_inline("okc_dl_bp_pb16_r1_bmv5_np_zcxrw2", cpp_sources="int64_t pr16_dsc(int64_t dsy, int64_t dsx, int64_t dsxb); void proute16(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, torch::Tensor xa, torch::Tensor xslot, torch::Tensor xcnt, double eps, double mult, double reps, int64_t rkp);",
   cuda_sources=RK_SRC + _BP_PB16_SRC, functions=["proute16", "pr16_dsc"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1"], verbose=False))
 return _BP_PB16_MOD[0]
_bp_pb16_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   if _BP_PB16:
    _bp_pb16_mod()
  except Exception as e:
   print("pb16 prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _bp_pb16_prev_pb()
 th.join()
_bp_pb16_prev_prepare = prepare
def prepare(weights):
 st = _bp_pb16_prev_prepare(weights)
 if not _BP_PB16:
  return st
 try:
  m = _br2_mod()
  keep = m.RQ_ROUTES, m.RQ_DEFAULT_ON
  m.RQ_ROUTES = [("pooler", 128, "b10s5_540706L", _BP_PB16_KS)]
  m.RQ_DEFAULT_ON = {("pooler", 128)}
  s2 = {}
  pr = st["pool_router"]
  try:
   m._rq_prepare(s2, {"qkv_gate": weights["qkv_gate"], "pooler": torch.cat([pr[:4096], pr[4096:4352] * 0.25], 0).contiguous()})
  finally:
   m.RQ_ROUTES, m.RQ_DEFAULT_ON = keep
  if ("pooler", 128) in s2.get("rq", {}):
   _bp_pb16_mod()
   st["lt"]["bp_pb16"] = s2
  else:
   print("PB16: rq route not prepared -> default path", flush=True)
 except Exception as error:
  print("PB16 prepare failed -> default path: %s" % str(error).splitlines()[-1][:160], flush=True)
  st["lt"].pop("bp_pb16", None)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 return st
_bp_pb16_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 if (_BP_PB16 and layer == "pool_router" and f32 and n == 4608 and x.shape[0] in _BP_PB16_T and "bp_pb16" in st
  and x.dtype == torch.bfloat16 and x.is_contiguous()):
  s2 = st["bp_pb16"]
  y16 = torch.empty((x.shape[0], 4352), dtype=torch.bfloat16, device=x.device)
  if _br2_mod()._rq_call(s2, s2["rq"][("pooler", 128)], x, y16) == 0:
   return y16
 return _bp_pb16_prev_lt(x, layer, n, st, f32)
_bp_pb16_prev_ra_big = _ra_big
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 if y.dtype == torch.bfloat16 and y.dim() == 2 and y.shape[1] == 4352:
  sb = state["sib"]
  if _DM_PROUTE and _dm_vb_on(tokens, sb):
   e = topk_ids.new_empty(0, dtype=torch.int32)
   hx = "vb_xa" in sb
   _bp_pb16_mod().proute16(y, state["pre_expert_w"], p, state["router_bias"], data["local_start"], topk_ids, topk_weights, local_ids,
    sb["vb_xa"] if hx else e, sb["vb_xslot"] if hx else e, sb["vb_flags"][_VB_FSC:_VB_FSC + 32] if hx else e,
    RMS_EPS, ROUTER_MULT, ROUTE_EPS, int(_pgv("rk", tokens)))
   return None
  yf = torch.zeros((y.shape[0], 4608), dtype=torch.float32, device=y.device)
  yf[:, :4096] = y[:, :4096].float()
  yf[:, 4096:4352] = y[:, 4096:].float() * 4.0
  y = yf
 return _bp_pb16_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
_BP_B2CS = 16
_bp_b2cs_prev_bnd_fx = _bnd_fx
def _bnd_fx(mod, stream, branch, router, which, spre):
 m = branch.shape[0]
 if which == 2 and m <= 8 and _BP_B2CS != 4 and _FXB_ON.get(2):
  mod._ensure_cached_weights(torch.bfloat16)
  branch = branch.contiguous()
  e = torch.empty(0, device=branch.device)
  out = torch.empty_like(branch); ns = torch.empty_like(stream); rt = torch.empty_like(stream) if router else None
  gate = mod._use_residual_gate
  _fxb().fxb(branch, stream, out, ns, rt if router else e,
   mod._cc_post_weight if mod._post_norm.has_weight else e.to(torch.bfloat16),
   mod._cc_pre_weight if mod._pre_norm.has_weight else e.to(torch.bfloat16),
   mod._cc_alpha.float().contiguous() if gate else e, mod._cc_beta.float().contiguous() if gate else e,
   float(mod._post_norm.eps), float(mod._pre_norm.eps), bool(mod._post_norm_is_input_scale), bool(spre), _BP_B2CS, True)
  return out, ns, rt
 return _bp_b2cs_prev_bnd_fx(mod, stream, branch, router, which, spre)
_DZ_HQ = 1
_DZHQ_VIS = ["-Xcompiler", "-fvisibility=hidden", "-Xcompiler", "-fno-gnu-unique"]
_DZHQ_KEYS = [k for k in _VK_CFGS if k[0] in ("pool_router", "pool_router_rf0", "pool_router_il10")]
_DZHQ_RW_OLD = """      for (int idx = lane; idx < p.M * 4; idx += 32) {
        const int tt = idx >> 2, ex = idx & 3;
        float vh = 0.f, vl = 0.f;
#pragma unroll
        for (int w = 0; w < WSK; w++) { vh += rbf[(w * TOKR + tt) * 8 + ex]; vl += rbf[(w * TOKR + tt) * 8 + 4 + ex]; }
        reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 4 * rg + ex] = vh + vl;
      }"""
_DZHQ_RW_NEW = """      for (int idx = lane; idx < p.M * 8; idx += 32) {   // HQ: 8 experts' hi rows, K quarter h
        const int tt = idx >> 3, ex = idx & 7;
        float vh = 0.f;
#pragma unroll
        for (int w = 0; w < WSK; w++) vh += rbf[(w * TOKR + tt) * 8 + ex];
        reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 8 * rg + ex] = vh;
      }"""
_DZHQ_EP_OLD = """    for (int idx = tid; idx < p.M * 4; idx += NW * 32) {
      const int tt = idx >> 2, ex = idx & 3;
      float vh = 0.f, vl = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; w++) { vh += redr[(w * TOKR + tt) * 8 + ex]; vl += redr[(w * TOKR + tt) * 8 + 4 + ex]; }
      reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 4 * rg + ex] = vh + vl;
    }"""
_DZHQ_EP_NEW = """    for (int idx = tid; idx < p.M * 8; idx += NW * 32) {   // HQ: 8 experts' hi rows, K quarter h
      const int tt = idx >> 3, ex = idx & 7;
      float vh = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; w++) vh += redr[(w * TOKR + tt) * 8 + ex];
      reinterpret_cast<float*>(p.out)[(size_t)tt * p.LDO + 4096 + 256 * h + 8 * rg + ex] = vh;
    }"""
def _dzhq_vk_src():
 keys = list(_VK_CFGS)
 lines = []
 for i, k in enumerate(keys):
  if k not in _DZHQ_KEYS:
   continue
  targs = ", ".join(str(v).lower() if isinstance(v, bool) else str(v) for v in _VK_CFGS[k])
  lines.append(f"    case {i}: return vk_launch_t<{targs}>(x, w, esc, out, (int)ldo, (int)pmax, (int)base4, (int)ncta, "
   f"(int)P, (int)trig, (int)query);")
 t = _VK_SRC.replace("@@VK_DISPATCH@@", "\n".join(lines))
 for a, b in (("static constexpr int NRST = RTR ? 8 : 0;", "static constexpr int NRST = RTR ? 4 : 0;   // HQ"),
  ("const int h = c & 1, rg = c >> 1;", "const int h = c & 3, rg = c >> 2;   // HQ: router K quarter / 8-expert group"),
  (_DZHQ_RW_OLD, _DZHQ_RW_NEW), (_DZHQ_EP_OLD, _DZHQ_EP_NEW)):
  assert t.count(a) == 1, ("HQ vk patch", a[:60], t.count(a))
  t = t.replace(a, b)
 return t
_DZHQ_LG = __import__("re").compile(r"(?P<i>[ ]*)const float4 l0 = __ldcg\(reinterpret_cast<const float4\*>\(yr \+ 256\)\), l1 = __ldcg\(reinterpret_cast<const float4\*>\(yr \+ 256\) \+ 1\);\n"
 r"[ ]*float lg\[8\] = \{h0\.x \+ l0\.x, h0\.y \+ l0\.y, h0\.z \+ l0\.z, h0\.w \+ l0\.w, h1\.x \+ l1\.x, h1\.y \+ l1\.y, h1\.z \+ l1\.z, h1\.w \+ l1\.w\};")
def _dzhq_lg_new(mt):
 i = mt.group("i")
 ld = lambda n, o: "__ldcg(reinterpret_cast<const float4*>(yr + %d)%s)" % (o, " + 1" if n else "")
 return (i + "const float4 l0 = %s, l1 = %s;\n" % (ld(0, 256), ld(1, 256)) +
  i + "const float4 zq0 = %s, zq1 = %s;   // HQ: K quarters 2, 3\n" % (ld(0, 512), ld(1, 512)) +
  i + "const float4 zr0 = %s, zr1 = %s;\n" % (ld(0, 768), ld(1, 768)) +
  i + "float lg[8] = {(h0.x + l0.x) + (zq0.x + zr0.x), (h0.y + l0.y) + (zq0.y + zr0.y), (h0.z + l0.z) + (zq0.z + zr0.z), "
  "(h0.w + l0.w) + (zq0.w + zr0.w), (h1.x + l1.x) + (zq1.x + zr1.x), (h1.y + l1.y) + (zq1.y + zr1.y), "
  "(h1.z + l1.z) + (zq1.z + zr1.z), (h1.w + l1.w) + (zq1.w + zr1.w)};")
def _dzr_bp_src():
 t, k = _DZHQ_LG.subn(_dzhq_lg_new, RK_SRC + _BP_RF_SRC)
 assert k == 3, ("HQ lg patch", k)
 t = t.replace("4608", "5120")
 reps = [("    unsigned* rc, unsigned ncta) {\n  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;\n  if (blockIdx.x == 0) {",
  "    unsigned* rc, unsigned ncta, int* idf) {\n  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;\n  if (blockIdx.x == 0) {", 1),
  ("    __syncthreads();\n    ra_align(M, TT, o, bits, offs, ord, slid);\n    __syncthreads();\n  } else {",
  "    __syncthreads();\n    if (idf != nullptr) { if (tid == 0) { __threadfence(); asm volatile(\"st.release.gpu.global.b32 [%0], %1;\" :: \"l\"(idf), \"r\"(1) : \"memory\"); } }\n"
  "    else { ra_align(M, TT, o, bits, offs, ord, slid); __syncthreads(); }\n  } else {", 1),
  ("    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n    __shared__ float red[32];\n    const int t = blockIdx.x - 1;",
  "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n    asm volatile(\"griddepcontrol.launch_dependents;\");   // RFV: proute2 contract (trigger after the wait)\n"
  "    __shared__ float red[32];\n    const int t = blockIdx.x - 1;", 1),
  ("(float)mult, (float)reps, o, reinterpret_cast<unsigned*>(rc.data_ptr<int>()), (unsigned)ncta);",
  "(float)mult, (float)reps, o, reinterpret_cast<unsigned*>(rc.data_ptr<int>()), (unsigned)ncta, g_dz_idf);", 1),
  ("void ra_proute_rf(torch::Tensor y,", "static int* g_dz_idf = nullptr;\nvoid ra_proute_rf(torch::Tensor y,", 1)]
 for a, b, n in reps:
  assert t.count(a) == n, ("RFV patch", a[:70], t.count(a), n)
  t = t.replace(a, b)
 t += """
void ra_proute_rf2(torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids,
                   torch::Tensor tw, torch::Tensor lid, torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss,
                   int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta, torch::Tensor idf) {
  g_dz_idf = idf.numel() ? idf.data_ptr<int>() : nullptr;
  ra_proute_rf(y, w, p, bias, ls, ids, tw, lid, meta, sr, rp, flags, ss, TT, eps, mult, reps, rc, ncta);
  g_dz_idf = nullptr;
}
"""
 return t
_DZHQ_VK, _DZR_BP = [], []
def _dzhq_vk():
 if not _DZHQ_VK:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  _DZHQ_VK.append(load_inline('v202hq', _VK_CPP, cuda_sources=_dzhq_vk_src(), functions=["vk2", "vk_pdl", "vk_rf"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"] + list(_VK_FLAGS) + _DZHQ_VIS,
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], extra_ldflags=["-lcuda"], verbose=False))
 return _DZHQ_VK[0]
def _dzr_bp():
 if not _DZR_BP:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  decl = ("torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, "
   "torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta")
  _DZR_BP.append(load_inline('k104pr', "void ra_proute_rf(" + decl + ");\nvoid ra_proute_rf2(" + decl + ", torch::Tensor idf);",
   cuda_sources=_dzr_bp_src(), functions=["ra_proute_rf", "ra_proute_rf2"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1"] + _DZHQ_VIS,
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], verbose=False))
 return _DZR_BP[0]
_dzhq_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b(f):
  try:
   f()
  except Exception as e:
   print("hq prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 ths = [threading.Thread(target=_b, args=(f,), daemon=True) for f in (_dzhq_vk, _dzr_bp)]
 for th in ths:
  th.start()
 _dzhq_prev_pb()
 for th in ths:
  th.join()
def _dzhq_router_stream(r):
 hi = r.float().to(torch.bfloat16)
 u = _vk_tileunits(hi)
 u = u.view(32, 4, 4, 8, 32, 16).permute(2, 0, 1, 3, 4, 5).reshape(4, 128, 8 * 32 * 16)
 b = ((u + 32768) & 0xFFFF) - 32768
 return b.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
_dzhq_prev_prepare = prepare
def prepare(weights):
 st = _dzhq_prev_prepare(weights)
 b2 = st.get("bf2")
 try:
  plans = (b2 or {}).get("vk2") or {}
  if plans.get(("pool_router", 16)) is not None and "bp_rc" in b2:
   _dzhq_vk(); _dzr_bp()
   rs = _dzhq_router_stream(weights["router"])
   hq = {}
   for tk in (16, 32):
    pl = plans.get(("pool_router", tk))
    if pl is None:
     continue
    w = pl["w"]
    assert w.numel() > (8 << 20)
    q = dict(pl)
    q["w"] = torch.cat([w[:w.numel() - (8 << 20)], rs]).contiguous()
    q["n"] = 5120
    for k in _VK_CFGS:
     if k[1] == tk and (k[0].startswith("pool_router_rf") or k[0].startswith("pool_router_il")):
      qq = dict(q)
      qq["cfg"] = list(_VK_CFGS).index(k)
      hq[k] = qq
   b2["dz_hq"] = hq
 except Exception as e:
  print("hq prepare failed -> default path: %s" % str(e).splitlines()[-1][:200], flush=True)
  if isinstance(b2, dict):
   b2.pop("dz_hq", None)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 return st
_DZRFV_Y = [None]
_dzhq_prev_bf = _bf
def _bf(x, layer, n, st):
 m = x.shape[0]
 _DZRFV_Y[0] = None
 hq = st.get("dz_hq") if (_DZ_HQ and layer == "pool_router" and n == 4608 and 2 <= m <= 32 and "bp_rc" in st) else None
 if hq and x.dtype == torch.bfloat16:
  xc = x.contiguous()
  if xc.data_ptr() % 16 == 0:
   if m <= 8:
    tk, key, P = 16, ("pool_router_rf0", 16), _BP_RF_P[16]
   elif _BP_RF:
    tk = 16 if m <= 16 else 32
    key, P = (("pool_router_il%d" % _BP_IL[tk]) if _BP_IL.get(tk) else ("pool_router_rf%d" % _BP_RO[tk]), tk), _BP_RF_P[tk]
   else:
    key = None
   pl = hq.get(key) if key else None
   if pl is not None:
    e = _dzhq_vk()
    out = torch.empty((m, 5120), dtype=torch.float32, device=x.device)
    e.vk_rf(st["bp_rc"])
    e.vk2(xc, pl["w"], pl["esc"], out, pl["cfg"], 5120, pl["pmax"], pl["base4"], pl["ncta"], P, 0, 0)
    e.vk_rf(st["bp_rc"][:0])
    if m <= 8:
     _DZRFV_Y[0] = (out, pl["ncta"], st["bp_rc"])
    else:
     _BP_Y[0] = (out, pl["ncta"])
    return out
 return _dzhq_prev_bf(x, layer, n, st)
_dzhq_prev_rk = rk
class _DzHqRk:
 def __init__(self, m):
  self._m = m
 def __getattr__(self, n):
  a = getattr(self._m, n)
  if n in ("ra_proute", "ra_proute_f"):
   def f(y, w, p, bias, ls, ids, tw, lid, meta, sr, rp, fl, ss, TT, eps, mult, reps, C, *rest):
    yy = _DZRFV_Y[0]
    if yy is not None and yy[0] is y and C <= 1:
     _DZRFV_Y[0] = None
     idf = rest[0] if (n == "ra_proute_f" and rest) else ids.new_empty(0)
     return _dzr_bp().ra_proute_rf2(y, w, p, bias, ls, ids, tw, lid, meta, sr, rp, fl, ss, TT, eps, mult, reps, yy[2], yy[1], idf)
    return a(y, w, p, bias, ls, ids, tw, lid, meta, sr, rp, fl, ss, TT, eps, mult, reps, C, *rest)
   return f
  return a
def rk():
 return _DzHqRk(_dzhq_prev_rk())
_dzhq_prev_bp_rfx = _bp_rfx
class _DzHqBp:
 def __getattr__(self, n):
  if n == "ra_proute_rf" and _DZ_HQ and _DZR_BP:
   h = _DZR_BP[0].ra_proute_rf
   def f(y, *args):
    return (h if y.dim() == 2 and y.shape[1] == 5120 else getattr(_dzhq_prev_bp_rfx(), n))(y, *args)
   return f
  return getattr(_dzhq_prev_bp_rfx(), n)
_DZHQ_BPX = _DzHqBp()
def _bp_rfx():
 if not _DZ_HQ:
  return _dzhq_prev_bp_rfx()
 return _DZHQ_BPX
_DZVK_GROUPS = (("qkv_gate", "o"), ("unpooler", "unpooler_s", "pooler"), ("pool_router", "pool_router_il10", "pool_router_rf0"))
_DZVK_EXT = {}
_DZVK_LOCK = __import__("threading").Lock()
def _dzvk_gidx(cfg):
 k = list(_VK_CFGS)[cfg]
 return next(i for i, g in enumerate(_DZVK_GROUPS) if k[0] in g)
def _dzvk_src(gi):
 lines = []
 for i, k in enumerate(_VK_CFGS):
  if k[0] not in _DZVK_GROUPS[gi]:
   continue
  targs = ", ".join(str(v).lower() if isinstance(v, bool) else str(v) for v in _VK_CFGS[k])
  lines.append(f"    case {i}: return vk_launch_t<{targs}>(x, w, esc, out, (int)ldo, (int)pmax, (int)base4, (int)ncta, "
   f"(int)P, (int)trig, (int)query);")
 return _VK_SRC.replace("@@VK_DISPATCH@@", "\n".join(lines))
def _dzvk_build(gi):
 e = _DZVK_EXT.get(gi)
 if e is None:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  e = load_inline(_VK_NAME + "_g%dvs1" % gi, _VK_CPP, cuda_sources=_dzvk_src(gi), functions=["vk2", "vk_pdl", "vk_rf"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"] + list(_VK_FLAGS)
   + ["-Xcompiler", "-fvisibility=hidden", "-Xcompiler", "-fno-gnu-unique"],
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], extra_ldflags=["-lcuda"], verbose=False)
  with _DZVK_LOCK:
   _DZVK_EXT.setdefault(gi, e)
 return _DZVK_EXT[gi]
class _DzVkDisp:
 def __init__(self):
  self.rc = None
  self.pdl = None
 def vk2(self, x, w, esc, out, cfg, *a):
  gi = _dzvk_gidx(int(cfg))
  if gi not in _DZVK_EXT:
   e = _dzvk_build(gi)
   if self.rc is not None:
    e.vk_rf(self.rc)
   if self.pdl is not None:
    e.vk_pdl(self.pdl)
  return _DZVK_EXT[gi].vk2(x, w, esc, out, cfg, *a)
 def vk_rf(self, t):
  self.rc = t
  for e in list(_DZVK_EXT.values()):
   e.vk_rf(t)
 def vk_pdl(self, v):
  self.pdl = v
  for e in list(_DZVK_EXT.values()):
   e.vk_pdl(v)
_DZVK_DISP = [None]
def _vk_ext():
 if _DZVK_DISP[0] is None:
  import threading
  need = [0, 1] + ([] if _DZ_HQ else [2])
  errs = []
  def _b(gi):
   try:
    _dzvk_build(gi)
   except Exception as er:
    errs.append(er)
  ths = [threading.Thread(target=_b, args=(gi,), daemon=True) for gi in need]
  for th in ths:
   th.start()
  for th in ths:
   th.join()
  if errs:
   raise errs[0]
  _DZVK_DISP[0] = _DzVkDisp()
 return _DZVK_DISP[0]
 # Third-party code: notice [2]/[3] at the top of the file.
_DZ_CG1 = 1
_DZCG_SRC = r'''#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
	const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
	const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
	return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
	return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K, int NACC>
__global__ void __launch_bounds__(NTH + 32) dzcg_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
		const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
		__nv_bfloat16* __restrict__ out, uint32_t base4) {
  asm volatile("griddepcontrol.launch_dependents;");
	constexpr int PER = K / (16 * NTH);
	constexpr int NWARP = NTH / 32;
	static_assert(PER >= 1, "cgemv: K >= 16 NTH");
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int r0 = blockIdx.x * ROWS;
	__shared__ float red[ROWS][NWARP + 1];
	if (warp == NWARP) {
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
	} else {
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
	float acc[ROWS][NACC];
#pragma unroll
	for (int r = 0; r < ROWS; ++r) for (int a = 0; a < NACC; ++a) acc[r][a] = 0.f;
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
			float v[NACC]; for (int a = 0; a < NACC; ++a) v[a] = acc[r][a];
#pragma unroll
			for (int g = 0; g < 2; ++g) {
				const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
				const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
				const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
				const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
				const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
				const float* xg = xf + 8 * g;
				v[0 % NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0 % NACC]); v[1 % NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1 % NACC]);
				v[2 % NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2 % NACC]); v[3 % NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3 % NACC]);
				v[4 % NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4 % NACC]); v[5 % NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5 % NACC]);
				v[6 % NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6 % NACC]); v[7 % NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7 % NACC]);
			}
			for (int a = 0; a < NACC; ++a) acc[r][a] = v[a];
		}
	}
#pragma unroll
	for (int r = 0; r < ROWS; ++r) {
		float v = 0.f; for (int a = 0; a < NACC; ++a) v += acc[r][a];
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
		if (lane == 0) red[r][warp] = v;
	}
	}
	__syncthreads();
	if (tid < ROWS) {
		float v = 0.f;
#pragma unroll
		for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
		out[r0 + tid] = __float2bfloat16_rn(v);
	}
}
void dzcg(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor tab, at::Tensor out, int64_t pmax, int64_t b4) {
	auto st = at::cuda::getCurrentCUDAStream(); const int N = out.size(1);
	dzcg_kernel<2, 512, 8192, 2><<<N / 2, 512 + 32, 0, st>>>(L.data_ptr<uint8_t>(), C.data_ptr<uint8_t>(), (const __nv_bfloat16*)x.data_ptr(),
			(const int2*)tab.data_ptr<int>(), (int)pmax, (__nv_bfloat16*)out.data_ptr(), (uint32_t)b4);
	C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_DZCG_EXT = []
def _dzcg_ext():
 if not _DZCG_EXT:
  from torch.utils.cpp_extension import load_inline; load_inline = _dzli
  _DZCG_EXT.append(load_inline("okc_dl_dzcg_cg1", "#include <torch/extension.h>\nvoid dzcg(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,int64_t);",
   cuda_sources=_DZCG_SRC, functions=["dzcg"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True, verbose=False))
 return _DZCG_EXT[0]
def _dzcg_compress(w, rows_per_cta):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 hi, low = bits >> 8, bits & 0xFF
 e71, sign = hi & 0x7F, hi >> 7
 hist = torch.bincount(e71.flatten(), minlength=128)
 base = int(torch.stack([hist[b:b + 8].sum() for b in range(128 - 8 + 1)]).argmax())
 o = (e71 - base).clamp(0, 7)
 code = ((sign << 3) | o).to(torch.uint8)
 esc = (e71 < base) | (e71 > base + 7)
 if int(esc.sum()) > n * k // 200:
  return None
 g = code.view(n, k // 8, 8)
 C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
 L = low.to(torch.uint8).contiguous()
 rows, cols = esc.nonzero(as_tuple=True)
 dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
 if not bool(((dec + (w[rows, cols].float() - dec)) == w[rows, cols].float()).all()):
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
 return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * 0x01010101}
_dzcg_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   _dzcg_ext()
  except Exception as e:
   print("cg1 prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _dzcg_prev_pb()
 th.join()
_dzcg_prev_prepare = prepare
def prepare(weights):
 st = _dzcg_prev_prepare(weights)
 try:
  _dzcg_ext()
  c = _dzcg_compress(weights["qkv_gate"], 2)
  if c is not None:
   w = weights["qkv_gate"]
   for seed in (3, 4):
    g = torch.Generator(device=w.device); g.manual_seed(seed)
    x = torch.randn((1, w.shape[1]), generator=g, device=w.device).to(torch.bfloat16)
    o = torch.empty((1, w.shape[0]), dtype=torch.bfloat16, device=w.device)
    _dzcg_ext().dzcg(c["L"], c["C"], x, c["tab"], o, c["pmax"], c["base4"])
    ref = (x.float() @ w.float().t())
    if not (bool(torch.isfinite(o).all()) and float((o.float() - ref).norm() / ref.norm()) < 4e-3):
     raise RuntimeError("cgemv check failed")
   st["bf2"]["dz_cg"] = c
 except Exception as e:
  print("cg1 prepare failed -> vk2 path: %s" % str(e).splitlines()[-1][:200], flush=True)
 torch.cuda.synchronize()
 torch.cuda.empty_cache()
 return st
_dzcg_prev_bf = _bf
def _bf(x, layer, n, st):
 if _DZ_CG1 and layer == "qkv_gate" and x.shape[0] == 1 and n == 2304 and "dz_cg" in st and x.dtype == torch.bfloat16 and x.is_contiguous():
  c = st["dz_cg"]
  out = torch.empty((1, 2304), dtype=torch.bfloat16, device=x.device)
  _dzcg_ext().dzcg(c["L"], c["C"], x, c["tab"], out, c["pmax"], c["base4"])
  return out
 return _dzcg_prev_bf(x, layer, n, st)
_DZLI_ON = 1
_DZLI_SKIP = set()
_DZLI_TORCH = ("namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }\n"
 "namespace torch { using namespace at;\n"
 "constexpr auto kUInt8 = at::kByte; constexpr auto kInt8 = at::kChar; constexpr auto kInt16 = at::kShort;\n"
 "constexpr auto kInt32 = at::kInt; constexpr auto kInt64 = at::kLong; constexpr auto kFloat16 = at::kHalf;\n"
 "constexpr auto kFloat32 = at::kFloat; constexpr auto kFloat64 = at::kDouble; }\n")
_DZLI_CU = "#include <ATen/core/Tensor.h>\n#include <c10/cuda/CUDAStream.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n"
_DZLI_CPP = "#include <ATen/core/Tensor.h>\n#include <c10/cuda/CUDAStream.h>\n#include <torch/csrc/utils/pybind.h>\n#include <torch/csrc/Exceptions.h>\n"
_DZLI_OPS = (("empty", "#include <ATen/ops/empty.h>\n"), ("zeros", "#include <ATen/ops/zeros.h>\n"), ("CUDAGuard", "#include <c10/cuda/CUDAGuard.h>\n"))
_DZLI_HEAVY = __import__("re").compile(r"^[ \t]*#[ \t]*include[ \t]*<(?:torch/extension\.h|torch/types\.h|torch/all\.h|torch/torch\.h|ATen/ATen\.h)>[ \t]*$",
 __import__("re").M)
_DZLI_LOG = []
def _dzli_hdr(srcs, base, implicit):
 out = [_DZLI_HEAVY.sub("", x) for x in srcs]
 if not implicit and out == srcs:
  return srcs
 txt = "".join(out)
 return [base + "".join(h for k, h in _DZLI_OPS if k in txt) + _DZLI_TORCH] + out
def _dzli(name=None, cpp_sources=None, cuda_sources=None, *args, **kw):
 import time as _t
 import torch.utils.cpp_extension as _ce
 if not _DZLI_ON or args or kw.get("use_pch") or kw.get("sycl_sources") or name in _DZLI_SKIP or cpp_sources is None:
  return _ce.load_inline(name, cpp_sources, cuda_sources, *args, **kw)
 if any(("py::class_" in x or "pybind11::class_" in x) for x in ([cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources))):
  return _ce.load_inline(name, cpp_sources, cuda_sources, **kw)
 implicit = not kw.get("no_implicit_headers")
 cpp = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
 cu = None if cuda_sources is None else ([cuda_sources] if isinstance(cuda_sources, str) else list(cuda_sources))
 cpp2 = _dzli_hdr(cpp, _DZLI_CPP, implicit)
 cu2 = _dzli_hdr(cu, _DZLI_CU, implicit) if cu else cu
 if not implicit and cpp2 is cpp and (cu2 is cu):
  return _ce.load_inline(name, cpp_sources, cuda_sources, **kw)
 k2 = dict(kw)
 k2["no_implicit_headers"] = True
 t0 = _t.time()
 try:
  r = _ce.load_inline(name, cpp2, cu2, **k2)
  _DZLI_LOG.append((name, "light", round(_t.time() - t0, 1)))
  return r
 except Exception as e:
  msg = str(e).splitlines()[-1][:160] if str(e) else type(e).__name__
  errs = [l.strip()[:200] for l in str(e).splitlines() if "error" in l][:3]
  print("LH: light build of %s failed (%s) -> full headers %s" % (name, msg, errs), flush=True)
  _DZLI_LOG.append((name, "FALLBACK", round(_t.time() - t0, 1)))
  return _ce.load_inline(name, cpp_sources, cuda_sources, **kw)
load_inline = _dzli
_DZLI_PAT1 = __import__("re").compile(r"^([ \t]*)from torch\.utils\.cpp_extension import load_inline[ \t]*$", __import__("re").M)
def _dzli_src(src):
 if not _DZLI_ON:
  return src
 src = _DZLI_PAT1.sub(r"\1from torch.utils.cpp_extension import load_inline; load_inline = __dzli__", src)
 return src
def _dzli_ns(d):
 d["__dzli__"] = _dzli
 d["__dzli_src__"] = _dzli_src
 d["__dzli_ns__"] = _dzli_ns
 return d
_DZPB_DONE = [False]
_dzpb_prev_pb = _par_prebuild
def _dzpb_rq():
 try:
  m = _br2_mod()
  want = {(l, mm) for l, d in _BR2_ROUTES.items() for mm in d}
  m.RQ_ROUTES = [r for r in m.RQ_ROUTES if (r[0], r[1]) in want]
  m.RQ_DEFAULT_ON = {(r[0], r[1]) for r in m.RQ_ROUTES}
  m._rq_build()
 except Exception as e:
  print("PBO rq prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
def _par_prebuild():
 if _DZPB_DONE[0]:
  return
 import threading
 th = threading.Thread(target=_dzpb_rq, daemon=True)
 th.start()
 _dzpb_prev_pb()
 th.join()
 _DZPB_DONE[0] = True
 fb = [r[0] for r in _DZLI_LOG if r[1] != "light"]
 print("LH: %d light builds, %d fallbacks %s" % (len(_DZLI_LOG) - len(fb), len(fb), fb), flush=True)
_dzpb_prev_prepare = prepare
def prepare(weights):
 _par_prebuild()
 return _dzpb_prev_prepare(weights)
_DP_SK2 = 1
_DP_SK2_M = (16, 8)
_SK2_Z = r'''# Third-party code: notice [2]/[3] at the top of the file.
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
load_inline = _dp_host_load_inline
_vjk_EXPONENT_WINDOW = 8
_vjk_EXPONENT_VALUES = 128
_vjk_MAX_ESCAPE_DENOMINATOR = 200
_vjk_BASE4_REPLICATE = 0x01010101
_vjk_SK2_MIN_STAGES = 2
_vjk_SK2_MAX_STAGES = 16
_vjk_SK2_DEFAULT_RING_CAP_KB = 200
_vjk_SK2_RING_SMEM_BUDGET_BYTES = 232_448
_vjk_CUDA_SRC = r"""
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
	uint32_t d;
	asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}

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

@@MBAR@@
@@BODY@@
"""
_vjk_MBAR_HELPERS = r"""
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
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
	const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
	const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
	return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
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
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
	uint32_t ok = 0;
	do {
		asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
								 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	} while (!ok);
}

"""
_vjk_MAP_SRC = r"""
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
_vjk_SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
					bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
					 const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
					 const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
					 unsigned long long* __restrict__ dbg) {
	const int dgv = SK2_DIAG ? dg : 0;
	if (M <= 16) asm volatile("griddepcontrol.launch_dependents;");
	constexpr int NW = NWR * WSK;
	constexpr int NC = NW * 32;
	constexpr int R = NWR * NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
	constexpr int WBY = NW * UPW * NT * TU;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = R + ((40 - (R % 32)) % 32);
	constexpr int CP = R + 1;
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
	const uint32_t sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const uint32_t bars = sbase + NSTAGE * SST;
	const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
	constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
	float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
	constexpr int CSZ = (TOKS * CP + 3) & ~3;
	float* peer = corr + NESC * CSZ;
	int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
	const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
	const int Mb = PK ? M : TOKR;
	const uint32_t XU = (uint32_t)Mb * 128u;
	const uint32_t XBYr = UPS * XU;
	float* red = reinterpret_cast<float*>(gbase);

	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
	const int tst = K / (UPS * 64);
	const int gs0 = (crank * tst) / CL;
	const int nst = ((crank + 1) * tst) / CL - gs0;
	const uint8_t* wsrc = Ws + (size_t)cta * WBY;
	const size_t wstride = (size_t)(gridDim.x / CL) * WBY;

	if (tid == 0) {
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
		if (COMP) {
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
  __syncthreads();
	if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

	if (warp == NW) {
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
				SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
				if ((st % NESC) != ew) {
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
			if (UPW == 1 && uu == 0) {
				__syncwarp();
				if (lane == 0) mbar_arrive(empty0 + 8 * slot);
			}
			if constexpr (COMP) {
#pragma unroll
				for (int nt = 0; nt < NT; ++nt) {
					decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
					decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
				}
			}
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

	if constexpr (COMP) mbar_wait(cbar, 0);
	if (CL > 1 && crank > 0) {
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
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
		if (COMP && ptab_s[0].y != 0)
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
_vjk_CPP_SRC = r"""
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
_vjk_UNPOOLER_SLICE_ROWS = 1024
def _vjk__exponent_window(e71):
 hist = torch.bincount(e71.flatten(), minlength=_vjk_EXPONENT_VALUES)
 win = torch.stack(
  [hist[b:b + _vjk_EXPONENT_WINDOW].sum() for b in range(_vjk_EXPONENT_VALUES - _vjk_EXPONENT_WINDOW + 1)]
  )
 base = int(win.argmax())
 return base, (e71 - base).clamp(0, _vjk_EXPONENT_WINDOW - 1)
def _vjk__escapes(e71, base):
 return (e71 < base) | (e71 > base + _vjk_EXPONENT_WINDOW - 1)
_vjk_SK2_CONFIGS = [
 ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
 ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
 ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
 ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
 ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
 ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
 ('slice8_r192', 'unpooler', _vjk_UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1),
 ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
 ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1),
 ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),
 ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
 ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
 ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1),
 ]
_vjk_SK2_PICK = {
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
_vjk_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
def _vjk__sk2_name(layer, m):
 return _vjk_SK2_PICK[(layer, _vjk__sk2_tokr(m))]
def _vjk__sk2_tokr(m):
 return 8 if m <= 8 else 16 if m <= 16 else 32
def _vjk__sk2_geom(cfg, tokr):
 name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
 hl = layer == "router"
 tu = 2048 if hl else 768
 ups = WSK * UPW
 wby = NWR * WSK * UPW * NT * tu
 xby = ups * tokr * 128
 sst = (xby + wby + 1023) // 1024 * 1024
 nst = -(-(_vjk_SK2_K[layer] // (ups * 64)) // CL)
 mt = 2 if tokr == 32 else 1
 toks = 16 * mt
 cp = R + 1
 nesc = 4 if not hl else 1
 rp = R + ((40 - (R % 32)) % 32)
 extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
  + 64 * 8 + 128)
 cap_kb = _vjk_SK2_DEFAULT_RING_CAP_KB
 tail = name.rsplit("_r", 1)
 if len(tail) == 2 and tail[1].isdigit():
  cap_kb = int(tail[1])
 ring = min(cap_kb * 1024, _vjk_SK2_RING_SMEM_BUDGET_BYTES - extra)
 nstage = max(_vjk_SK2_MIN_STAGES, min(_vjk_SK2_MAX_STAGES, nst, ring // sst))
 return hl, nstage
def _vjk_sk2_tileunits(w):
 n, k = w.shape
 t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
 return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)
def _vjk_sk2_compress(w):
 n, k = w.shape
 tu = _vjk_sk2_tileunits(w)
 bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 hi = bits >> 8
 low = bits & 0xFF
 e71 = hi & 0x7F
 sign = hi >> 7
 base, o = _vjk__exponent_window(e71)
 code = (sign << 3) | o
 esc = _vjk__escapes(e71, base)
 if int(esc.sum()) > n * k // _vjk_MAX_ESCAPE_DENOMINATOR:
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
 return {"packed": packed, "base4": base * _vjk_BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}
def _vjk_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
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
_vjk_SK2_BALANCE = True
_vjk_SK2_BALANCE_LAYERS = {"qkv_gate"}
def _vjk_sk2_balance_perm(w, n_rows, R):
 wl = w[:n_rows]
 bits = wl.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 e71 = (bits >> 8) & 0x7F
 base, _ = _vjk__exponent_window(e71)
 cnt = _vjk__escapes(e71, base).sum(1)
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
def _vjk_sk2_table_add_perm(tab, pmax, perm, R):
 ncta = tab.shape[0]
 pm2 = pmax + R // 2
 pm2 += pm2 % 2
 out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
 out[:, :pmax] = tab
 out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
 out[:, 0, 1] = pmax
 return out.contiguous(), pm2
def _vjk_sk2_table(comp, n_cfg, R):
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
def _vjk_sk2_prepare(weights, state):
 state["sk2"] = {}
 dev = weights["o"].device
 shared = {}
 for ci, cfg in enumerate(_vjk_SK2_CONFIGS):
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  w = weights[layer]
  if layer == "router":
   hi = w.to(torch.bfloat16)
   lo = (w - hi.float()).to(torch.bfloat16)
   T, U = w.shape[0] // 8, w.shape[1] // 64
   tub = torch.cat([_vjk_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
    _vjk_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
   stream = _vjk_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
   tab, pmax, b4 = state["dummy"], 0, 0
  else:
   perm = None
   if _vjk_SK2_BALANCE and CL == 1 and layer in _vjk_SK2_BALANCE_LAYERS:
    pkey = (layer, n_rows, R)
    bal = state.setdefault("sk2_bal", {})
    if pkey not in bal:
     pr = _vjk_sk2_balance_perm(w, n_rows, R)
     bal[pkey] = (pr, _vjk_sk2_compress(w[:n_rows][pr].contiguous()))
    perm, comp = bal[pkey]
    if comp is None:
     perm = None
   if perm is None:
    comp = state.setdefault("sk2_comp", {}).get(layer)
    if comp is None:
     comp = _vjk_sk2_compress(w.contiguous())
     state["sk2_comp"][layer] = comp
   if comp is None:
    continue
   lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)
   if lkey not in shared:
    tab, pmax = _vjk_sk2_table(comp, n_rows, R)
    if perm is not None:
     tab, pmax = _vjk_sk2_table_add_perm(tab, pmax, perm, R)
    shared[lkey] = (_vjk_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
   stream, tab, pmax = shared[lkey]
   b4 = comp["base4"]
  state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
 state.pop("sk2_comp", None)
 state.pop("sk2_bal", None)
_vjk_SK2_CONFIGS.append(('qkv16e_r140', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1))
_vjk_SK2_PICK[('qkv_gate', 16)] = 'qkv16e_r140'
_BW_ESK_ROUTES = frozenset([('qkv_gate', 16), ('qkv_gate', 8)])
_BWE_EXT = []
_BW_SK2_ALL = list(_vjk_SK2_CONFIGS)
_BW_ESC_WARPS = 4
def _bwe_src():
 names = {_vjk__sk2_name(l, m) for l, m in _BW_ESK_ROUTES}
 full = _BW_SK2_ALL
 lines = []
 for cfg in [c for c in full if c[0] in names]:
  ci = full.index(cfg)
  name, layer, n_rows, R_, NT, NWR, WSK, UPW, NACC, CL = cfg
  for tokr in (8, 16, 32):
   if _vjk_SK2_PICK.get((layer, tokr)) != name or (layer, tokr) not in {(l, _vjk__sk2_tokr(m)) for l, m in _BW_ESK_ROUTES}:
    continue
   hl, nstage = _vjk__sk2_geom(cfg, tokr)
   mt = 2 if tokr == 32 else 1
   ot = "float" if hl else "__nv_bfloat16"
   lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
    f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
 source = _vjk_SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))
 for a, b in (("(NSTAGE >= 4 ? 4 : NSTAGE)", str(_BW_ESC_WARPS)), ("NW + (COMP ? NESC : 0)", "NW"),
  ('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");', "")):
  assert a in source, "ESK anchor"
  source = source.replace(a, b)
 start = source.index("      int pe = 1;")
 end = source.index("\n    }\n    mbar_arrive(cbar);", start)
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
 return _vjk_CUDA_SRC.replace("@@MBAR@@", _vjk_MBAR_HELPERS).replace("@@BODY@@", "") + _vjk_MAP_SRC + source
def _bwe_ext():
 if not _BWE_EXT:
  cu = _bwe_src()
  cpp = "#include <torch/extension.h>\n" + next(l for l in _vjk_CPP_SRC.splitlines() if l.startswith("void sk2("))
  if not cpp.rstrip().endswith(";"):
   cpp = "#include <torch/extension.h>\n" + _vjk_CPP_SRC[_vjk_CPP_SRC.index("void sk2("):].split(";")[0] + ";"
  _BWE_EXT.append(load_inline("bw_esk_" + hashlib.sha256((cu + cpp).encode()).hexdigest()[:12], cpp, cuda_sources=cu,
   functions=["sk2"], no_implicit_headers=True, verbose=False,
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"]))
 return _BWE_EXT[0]
def sk2_prepare(weights):
 names = {_vjk__sk2_name(l, m) for l, m in _BW_ESK_ROUTES}
 full = _BW_SK2_ALL
 cur = list(_vjk_SK2_CONFIGS)
 _vjk_SK2_CONFIGS[:] = [c for c in full if c[0] in names]
 st = {"dummy": torch.zeros(16, dtype=torch.int32, device=weights["qkv_gate"].device)}
 try:
  _vjk_sk2_prepare(weights, st)
 finally:
  _vjk_SK2_CONFIGS[:] = cur
 for nm, v in list(st["sk2"].items()):
  ci = next(i for i, c in enumerate(full) if c[0] == nm)
  st["sk2"][nm] = (ci,) + tuple(v[1:])
  _, stream, tab, pmax, b4, n_rows = st["sk2"][nm]
  if stream.data_ptr() % 128 or tab.data_ptr() % 16 or (pmax * 8) % 16:
   st["sk2"].pop(nm)
 if not st["sk2"]:
  return None
 _bwe_ext()
 return st
def sk2_run(x, layer, st, out=None):
 m, k = x.shape
 if st is None or (layer, m) not in _BW_ESK_ROUTES or not x.is_contiguous() or x.data_ptr() % 128 or (k * 2) % 128:
  return None
 nm = _vjk__sk2_name(layer, m)
 if nm not in st["sk2"]:
  return None
 ci, stream, tab, pmax, b4, n_rows = st["sk2"][nm]
 if out is None:
  out = torch.empty((m, n_rows), dtype=torch.bfloat16, device=x.device)
 _BWE_EXT[0].sk2(stream, x, out, tab, pmax, b4, m, n_rows, k, ci, _vjk__sk2_tokr(m), 0, st["dummy"])
 return out
'''
_SK2_MOD = []
def _sk2_mod():
 if not _SK2_MOD:
  import types
  m = types.ModuleType("okc_dl_sk2")
  m.__dict__["_dp_host_load_inline"] = load_inline
  exec(compile(_SK2_Z, "okc_dl_sk2", "exec"), m.__dict__)
  _SK2_MOD.append(m)
 return _SK2_MOD[0]
_dpsk2_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   if _DP_SK2:
    _sk2_mod()._bwe_ext()
  except Exception as e:
   print("sk2 prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _dpsk2_prev_pb()
 th.join()
_dpsk2_prev_prepare = prepare
def prepare(weights):
 st = _dpsk2_prev_prepare(weights)
 if _DP_SK2:
  try:
   st["bf2"]["_dp_sk2"] = _sk2_mod().sk2_prepare(weights)
  except Exception as e:
   print("sk2 prepare failed (fallback to the existing qkv16 path): %s" % str(e).splitlines()[-1][:200], flush=True)
   st["bf2"]["_dp_sk2"] = None
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
 return st
_dpsk2_prev_bf = _bf
def _bf(x, layer, n, st):
 if _DP_SK2 and layer == "qkv_gate" and n == 2304 and x.shape[0] in _DP_SK2_M:
  s = st.get("_dp_sk2")
  if s is not None:
   y = _sk2_mod().sk2_run(x, layer, s)
   if y is not None:
    return y
 return _dpsk2_prev_bf(x, layer, n, st)
_FXB_CS = ((8, 4), (32, 8))
_BM_V4 = 1
_BM_V4_FI = []
_bm4_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 if _BM_V4 and layer == "pool_router" and f32 and n == 4608 and x.is_contiguous() and x.shape[0] in _PRG_PR2:
  _BM_V4_FI[:] = [x]
 return _bm4_prev_lt(x, layer, n, st, f32)
_bm4_prev_ra_big = _ra_big
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 fi = _BM_V4_FI.pop() if _BM_V4_FI else None
 armed = False
 if (fi is not None and _PRG_MOD and y.dtype == torch.float32 and y.is_contiguous() and tuple(y.shape) == (tokens, 4608)
  and fi.shape[0] == tokens and fi.data_ptr() % 128 == 0 and (fi.shape[1] * fi.element_size()) % 128 == 0 and y.data_ptr() % 128 == 0):
  armed = _PRG_MOD[0].EXT.prg_dsc(fi.data_ptr(), fi.shape[1] * fi.element_size(), 1) == 0
 try:
  return _bm4_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
 finally:
  if armed:
   _PRG_MOD[0].EXT.prg_dsc(0, 0, 0)
_BM_V5 = 1
_BM_V5_FI = []
_bm5_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 if _BM_V5 and layer == "pool_router" and f32 and n == 4608 and x.is_contiguous() and 65 <= x.shape[0] <= 128:
  _BM_V5_FI[:] = [x]
 return _bm5_prev_lt(x, layer, n, st, f32)
_bm5_prev_ra_big = _ra_big
def _ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens):
 fi = _BM_V5_FI.pop() if _BM_V5_FI else None
 armed = False
 if (fi is not None and _BP_PB16_MOD and y.dtype == torch.bfloat16 and y.dim() == 2 and y.shape[1] == 4352 and y.is_contiguous()
  and y.data_ptr() % 128 == 0 and fi.shape[0] == tokens and fi.data_ptr() % 128 == 0 and (fi.shape[1] * fi.element_size()) % 128 == 0):
  armed = _BP_PB16_MOD[0].pr16_dsc(1, fi.data_ptr(), fi.shape[1] * fi.element_size()) == 0
 try:
  return _bm5_prev_ra_big(y, p, topk_ids, topk_weights, local_ids, data, state, tokens)
 finally:
  if armed:
   _BP_PB16_MOD[0].pr16_dsc(0, 0, 0)
_V2_HQ_SOURCE = _dzhq_vk_src
def _dzhq_vk_src():
 src = _V2_HQ_SOURCE()
 old = 'if (lane == 0 && p.rc != nullptr) { __threadfence(); asm volatile("red.release.gpu.global.add.u32'
 new = 'if (lane == 0 && p.rc != nullptr) { if (p.M != 8) __threadfence(); asm volatile("red.release.gpu.global.add.u32'
 assert src.count(old) == 1
 return src.replace(old, new, 1)
_V2_KERNEL = kernel_fn
def kernel_fn(data,state):
 cfg=data['config']
 if cfg['batch']==1 and cfg.get('q_len',1)==8:
  assert state['bf2'].get('dz_hq') and 'bp_rc' in state['bf2'], 'V2 expected HQ router route missing'
 return _V2_KERNEL(data,state)
def _k1o(s, a, b):
 assert s.count(a) == 1, (a[:90], s.count(a))
 return s.replace(a, b, 1)
def _k1_route_pr(s):
 a = s.index('__global__ void __launch_bounds__(1024) proute2r_kernel(')
 b = s.index('\nstatic int* g_dz_idf', a)
 k = s[a:b]
 m = '    unsigned* rc, unsigned ncta, int* idf) {\n  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;\n'
 k = _k1o(k, m, m + '  const bool k1e = (M == 8 && idf != nullptr);   // K1E: T=8 vm (EW2) path\n'
  '  if (k1e) asm volatile("griddepcontrol.launch_dependents;");   // K1E (1): early vm scheduling only\n')
 k = _k1o(k, '    __syncthreads();\n    ra_zero(o, tid, blockDim.x);\n    __syncthreads();\n',
  '    __syncthreads();\n    if (!k1e) { ra_zero(o, tid, blockDim.x); __syncthreads(); }   // K1E (2): k1e -> norm CTAs zero it\n')
 k = _k1o(k, '    if (idf != nullptr) { if (tid == 0) { __threadfence(); asm volatile("st.release',
  '    if (idf != nullptr) { if (tid == 0) { if (!k1e) __threadfence(); asm volatile("st.release')
 k = _k1o(k, '    asm volatile("griddepcontrol.launch_dependents;");   // RFV: proute2 contract (trigger after the wait)\n',
  '    asm volatile("griddepcontrol.launch_dependents;");   // RFV: proute2 contract (trigger after the wait)\n'
  '    if (k1e) ra_zero(o, (blockIdx.x - 1) * blockDim.x + tid, M * blockDim.x);   // K1E (2): align scratch, after the HQ wait\n')
 return s[:a] + k + s[b:]
try:
 _K1_PR_SRC = _dzr_bp_src
 def _dzr_bp_src(): return _k1_route_pr(_K1_PR_SRC())
except NameError:
 pass
_LV = [False]
def _lvg_case(cfg):
 q, b = int(cfg.get("q_len", 1)), int(cfg.get("batch", 0))
 sliding = int(cfg.get("window", 0) or 0) > 0
 return (q == 1 and b in (16, 32)) or (q == 8 and sliding and b == 1)
_LVG_DZHQ, _LVG_DZR = [], []
def _lvg_dzhq_u3():
 if not _LVG_DZHQ:
  load_inline = _dzli
  _LVG_DZHQ.append(load_inline(_VK_NAME + "_dzhqhr1", _VK_CPP, cuda_sources=_V2_HQ_SOURCE(), functions=["vk2", "vk_pdl", "vk_rf"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"] + list(_VK_FLAGS) + _DZHQ_VIS,
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], extra_ldflags=["-lcuda"], verbose=False))
 return _LVG_DZHQ[0]
def _lvg_dzr_u3():
 if not _LVG_DZR:
  load_inline = _dzli
  decl = ("torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, "
   "torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta")
  _LVG_DZR.append(load_inline("okc_dl_bprf_dzrhr1", "void ra_proute_rf(" + decl + ");\nvoid ra_proute_rf2(" + decl + ", torch::Tensor idf);",
   cuda_sources=_K1_PR_SRC(), functions=["ra_proute_rf", "ra_proute_rf2"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1"] + _DZHQ_VIS,
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], verbose=False))
 return _LVG_DZR[0]
_lvg_prev_dzhq, _lvg_prev_dzr = _dzhq_vk, _dzr_bp
def _dzhq_vk():
 return _lvg_dzhq_u3() if _LV[0] else _lvg_prev_dzhq()
def _dzr_bp():
 return _lvg_dzr_u3() if _LV[0] else _lvg_prev_dzr()
def _lvg_bp_getattr(self, n):
 if n == "ra_proute_rf" and _DZ_HQ and _DZR_BP:
  h = (_lvg_dzr_u3() if _LV[0] else _DZR_BP[0]).ra_proute_rf
  def f(y, *args):
   return (h if y.dim() == 2 and y.shape[1] == 5120 else getattr(_dzhq_prev_bp_rfx(), n))(y, *args)
  return f
 return getattr(_dzhq_prev_bp_rfx(), n)
_DzHqBp.__getattr__ = _lvg_bp_getattr
_lvg_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 errs = []
 def _b(f):
  try:
   f()
  except Exception as e:
   errs.append(str(e).splitlines()[-1][:200] if str(e) else type(e).__name__)
 ths = [threading.Thread(target=_b, args=(f,), daemon=True) for f in (_lvg_dzhq_u3, _lvg_dzr_u3)]
 for th in ths:
  th.start()
 _lvg_prev_pb()
 for th in ths:
  th.join()
 if errs:
  print("LVG prebuild failed (built serially on first use): %s" % errs, flush=True)
_lvg_prev_kfn = kernel_fn
def kernel_fn(data, state):
 _LV[0] = _lvg_case(data["config"])
 try:
  return _lvg_prev_kfn(data, state)
 finally:
  _LV[0] = False
_K_OLR_OL_CUDA = r'''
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
_OLR_OL_CUDA = _K_OLR_OL_CUDA
_OLR_OL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_OLR_RL_CUDA = _derive(_K_OLR_OL_CUDA, [
 (r'''ol_tma''', r'''rl_tma'''),
 (r'''ol_desc''', r'''rl_desc'''),
 (r'''ol_wait''', r'''rl_wait'''),
 (r'''ol_map''', r'''rl_map'''),
 (r'''ol_projection''', r'''rl_early_projection'''),
 (r'''ol_arrive''', r'''rl_arrive'''),
 (r'''ol_launch''', r'''rl_launch'''),
 (r'''ol_addr''', r'''rl_addr'''),
 (r'''	__syncthreads''', r'''	if constexpr(!(PIPE&4)) __syncthreads'''),
 (r'''		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
''', r'''		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	if constexpr(PIPE&4) __syncthreads();
	if(tid==((PIPE&2)?CT:0)) {
'''),
 ])
_OLR_RL_CPP = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
_OLR_OL_CFG = (128, 128, 4, 3, 1, 1)
_OLR_RL_CFG = (256, 64, 5, 7, 1, 1, 1)
_OLR_EXT = {}
def _olr_src(tmpl, pre, cfg):
 n = cfg[0]
 regs = ",".join("%%%d" % i for i in range(n // 2))
 outs = ",".join('"+f"(a[%d])' % i for i in range(n // 2))
 fn = ('OD void %s_mma%d(float* a,uint64_t w,uint64_t x) {\n          asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;" : %s : "l"(w),"l"(x));\n        }'
  % (pre, n, n, regs, n // 2, n // 2 + 1, outs))
 c = tuple(cfg) + (1,) if len(cfg) == 6 else tuple(cfg)
 case = "case 0: return %s_launch_t<%s>(x,w,out,m,stream,query);" % (pre, ",".join(map(str, c)))
 call = "if constexpr(BN==%d) %s_mma%d(a,aw,ax);" % (n, pre, n)
 return tmpl.replace("@@MMA@@", fn).replace("@@CASES@@", case).replace("@@CALL@@", call)
def _olr_build(which):
 if which not in _OLR_EXT:
  tmpl, cpp, pre, cfg = (_OLR_OL_CUDA, _OLR_OL_CPP, "ol", _OLR_OL_CFG) if which == "ol" else (_OLR_RL_CUDA, _OLR_RL_CPP, "rl", _OLR_RL_CFG)
  src = _olr_src(tmpl, pre, cfg)
  from torch.utils.cpp_extension import load_inline as _li
  _OLR_EXT[which] = _li("tA_olrh_%s_" % pre + __import__("hashlib").sha256(src.encode()).hexdigest()[:12], cpp, cuda_sources=src,
   functions=["%s_launch" % pre], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fvisibility=hidden"], extra_cflags=["-fvisibility=hidden"],
   no_implicit_headers=True, with_pytorch_error_handling=False)
 return _OLR_EXT[which]
def _olr_pack_ol(w):
 columns = torch.arange(64, device=w.device)[None, :] ^ ((torch.arange(64, device=w.device)[:, None] & 7) * 8)
 tiled = w.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
 return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
def _olr_pack_rl(w, rows=64):
 n, k = w.shape
 col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
 return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(-1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()
def _olr_launch(which, x, st):
 m = x.shape[0]
 out = torch.empty((m, 8192), device=x.device, dtype=torch.bfloat16)
 ext = _olr_build(which)
 f = ext.ol_launch if which == "ol" else ext.rl_launch
 rc = f(0, x.data_ptr(), st["w_" + which].data_ptr(), out.data_ptr(), m, torch.cuda.current_stream(x.device).cuda_stream, 0)
 if rc:
  raise RuntimeError("OLR %s launch failed: %d" % (which, rc))
 return out
_olr_prev_lt = _lt
def _lt(x, layer, n, st, f32=False):
 o = st.get("olr") if isinstance(st, dict) else None
 if (o is not None and not f32 and layer == "o" and n == 8192 and x.ndim == 2 and x.shape[1] == 1024 and x.shape[0] in (128, 256)
  and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
  return _olr_launch("ol" if x.shape[0] == 128 else "rl", x, o)
 return _olr_prev_lt(x, layer, n, st, f32)
_olr_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 errs = []
 def _b(w):
  try:
   _olr_build(w)
  except Exception as e:
   errs.append(str(e).splitlines()[-1][:200] if str(e) else type(e).__name__)
 ths = [threading.Thread(target=_b, args=(w,), daemon=True) for w in ("ol", "rl")]
 for th in ths:
  th.start()
 _olr_prev_pb()
 for th in ths:
  th.join()
 if errs:
  print("OLR prebuild failed (built serially on first use): %s" % errs, flush=True)
_olr_prev_prepare = prepare
def prepare(weights):
 st = _olr_prev_prepare(weights)
 w = weights["o"]
 if (isinstance(st, dict) and isinstance(st.get("lt"), dict) and w.is_cuda and w.dtype == torch.bfloat16 and tuple(w.shape) == (8192, 1024)
  and torch.cuda.get_device_capability(w.device) == (9, 0)):
  w = w.contiguous()
  o = {"w_ol": _olr_pack_ol(w), "w_rl": _olr_pack_rl(w)}
  for m, which in ((128, "ol"), (256, "rl")):
   _olr_launch(which, torch.zeros((m, 1024), dtype=torch.bfloat16, device=w.device), o)
  torch.cuda.synchronize(w.device)
  st["lt"]["olr"] = o
 return st
KC_DCRP = True
KC_DCRP_BIT = 536870912
_KC_DCRP_HELP = r'''__device__ __forceinline__ void kc_xor16(uint32_t (&A)[16], uint32_t nx) {
	const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
	asm volatile(
			"{\n\t.reg .pred p;\n\t"
			"setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
			"setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
			"setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
			"setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
			"setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
			"setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
			"setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
			"setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
			"setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
			"setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
			"setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
			"setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
			"setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
			"setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
			"setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
			"setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
			: "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
				"+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
			: "r"(r), "r"(xr));
}
__device__ __forceinline__ void kc_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = 0xffffffffu; hs = E.x >> 17; }
__device__ __forceinline__ void kc_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
	while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
		if (hs == (uint32_t)seq) { kc_xor16(A, E.x); kc_adv(E, hs); }
	}
}
__device__ __forceinline__ void kc_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
	H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
	H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
	H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
	H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void kc_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
	A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
	A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
	A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
	A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
	A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
	A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
	A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
	A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void kc_xor8(uint32_t* H, uint32_t nx) {
	const uint32_t r = (nx >> 8) & 15u;
	const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
	const uint32_t ri = r >> 1;
	asm volatile(
			"{\n\t.reg .pred p;\n\t"
			"setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
			"setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
			"setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
			"setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
			"setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
			"setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
			"setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
			"setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
			: "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
			: "r"(ri), "r"(xr));
}
__device__ __forceinline__ void kc_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
	while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
		if (hs == (uint32_t)seq) { kc_xor8(H, E.x); kc_adv(E, hs); }
	}
}
'''
_KC_DCRP_DONE = []
_kc_dcrp_prev_br2_mod = _br2_mod
def _kc_dcrp_patch(m):
 cu = m.RQCU
 edits = [
  ("__device__ __forceinline__ unsigned long long rq_gt() {",
  _KC_DCRP_HELP + "__device__ __forceinline__ unsigned long long rq_gt() {"),
  ("  uint4 fpl = (PL && warp < NW) ? __ldg((const uint4*)(el + 4 * lane)) : make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);\n",
  "  uint4 fpl = (PL && warp < NW) ? __ldg((const uint4*)(el + 4 * lane)) : make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);\n"
  "  uint32_t fhs = fpl.x >> 17;  // CRP: cursor head stage (only read by the FL bit 29 variants)\n"),
  ("          } else {\n"
  "          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n",
  "          } else if constexpr (PL && (FL & 536870912) != 0) {  // CRP P: hi-byte apply between the hi8 and the PRMTs\n"
  "            uint32_t H[8];\n"
  "            kc_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);\n"
  "            kc_fixp8(H, GS * G + j, fpl, fhs);\n"
  "            kc_prmtA(Q[j][0], Q[j][1], H, A[j]);\n"
  "          } else {\n"
  "          rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n"),
  ]
 for a, b in edits:
  if cu.count(a) != 1:
   raise RuntimeError("anchor count %d: %r" % (cu.count(a), a[:60]))
  cu = cu.replace(a, b)
 m.RQCU = cu
 base = m._rq_variants
 def _rq_variants():
  vs = base()
  have = {v[0] for v in vs}
  for v in list(vs):
   if v[7] & 4096 and not v[7] & KC_DCRP_BIT and v[0] + "P" not in have:
    if v[0] + "P" not in m.RQI:
     m.RQV.append((v[0] + "P",) + tuple(v[1:7]) + (v[7] | KC_DCRP_BIT,))
     m.RQI = {u[0]: i for i, u in enumerate(m.RQV)}
    vs.append(m.RQV[m.RQI[v[0] + "P"]])
    have.add(v[0] + "P")
  return vs
 m._rq_variants = _rq_variants
def _br2_mod():
 m = _kc_dcrp_prev_br2_mod()
 if KC_DCRP and not _KC_DCRP_DONE:
  _KC_DCRP_DONE.append(1)
  try:
   _kc_dcrp_patch(m)
   m._kc_dcrp_ok = True
  except Exception as err:
   m._kc_dcrp_ok = False
   print("[DCRP] patch failed -> stock rq:", str(err)[:200], flush=True)
 return m
KC_DCRP_SUB = True
def _yas_dcrp_sub(m, n, K, NB, KC, dev, cnt_like):
 for s in range(24):
  g = torch.Generator(device=dev).manual_seed(70001 + s)
  w2 = (torch.randn((n, K), generator=g, device=dev) / math.sqrt(K)).to(torch.bfloat16).contiguous()
  pk2 = m._rqpack(w2)
  if pk2 is None or tuple(pk2[0].shape[:2]) != (NB, KC):
   continue
  if not torch.equal(m._rqunpack(*pk2, n, K), w2.view(torch.int16).int() & 0xffff):
   continue
  e2 = m._sb_pl_esc(pk2[2], NB, KC, 2, dev)
  if e2 is not None:
   return pk2[0], int(pk2[1]), e2, torch.zeros_like(cnt_like), 70001 + s
 return None
def _kc_dcrp_swap(m, sub, layer, mm, w, gen, tag):
 p = sub.get("rq", {}).get((layer, mm))
 where = m._rq_build()
 names = {v: k for k, v in where.items()}
 nm_s = names.get((p["x"], p["i"])) if p is not None else None
 if nm_s is None or not m.RQV[m.RQI[nm_s]][7] & 4096 or nm_s + "P" not in where:
  print("[DCRP] %s %s T%d: stock route %s not PL or variant not built -> stock" % (tag, layer, mm, nm_s), flush=True)
  return
 n, K = w.shape
 pk = m._rqpack(w)
 if pk is None or not torch.equal(pk[0], sub[p["lay"]]) or int(pk[1]) != int(p["tab"]):
  print("[DCRP] %s %s T%d: pack mismatch -> stock" % (tag, layer, mm), flush=True)
  return
 KS = p["KS"]
 pt = dict(p)
 pt["x"], pt["i"] = where[nm_s + "P"]
 ft = lambda xx, oo, p=pt: m._rq_call(sub, p, xx, oo)
 ok, msg = m._rq_val(ft, w, mm, n, gen, {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3}.get(KS, 8e-3))
 torch.cuda.synchronize()
 cnt = sub[p["cnt"]]
 if int(cnt.abs().sum()):
  cnt.zero_()
  ok, msg = False, "counters not reset"
 nd = -1
 if ok:
  e2 = m._sb_pl_esc(pk[2], pk[0].shape[0], pk[0].shape[1], 2, w.device)
  sbs = None
  if e2 is None and KC_DCRP_SUB:
   sbs = _yas_dcrp_sub(m, n, K, pk[0].shape[0], pk[0].shape[1], w.device, cnt)
   if sbs is not None:
    e2 = sbs[2]
  if e2 is not None:
   sub["_kc_e2"] = e2
   ps, pq = dict(p, KS=2, esc="_kc_e2"), dict(pt, KS=2, esc="_kc_e2")
   if sbs is not None:
    sub["_yas_lay2"], sub["_yas_cnt2"] = sbs[0], sbs[3]
    ps.update(lay="_yas_lay2", cnt="_yas_cnt2", tab=sbs[1])
    pq.update(lay="_yas_lay2", cnt="_yas_cnt2", tab=sbs[1])
    cnt = sub["_yas_cnt2"]
   nd = 0
   for i in range(4):
    x = torch.randn((mm, K), generator=gen, device=w.device)
    if i >= 2:
     x[:, torch.randperm(K, generator=gen, device=w.device)[:K // 100]] *= 30
    x = x.to(torch.bfloat16)
    oa = torch.empty((mm, n), dtype=torch.bfloat16, device=w.device)
    ob = torch.empty((mm, n), dtype=torch.bfloat16, device=w.device)
    ra, rb = m._rq_call(sub, ps, x, oa), m._rq_call(sub, pq, x, ob)
    torch.cuda.synchronize()
    if ra or rb:
     nd = -2
     break
    nd += int((oa.view(torch.int16) != ob.view(torch.int16)).sum())
   del sub["_kc_e2"]
   if int(cnt.abs().sum()):
    cnt.zero_()
    nd = -3
   if sbs is not None:
    del sub["_yas_lay2"], sub["_yas_cnt2"]
    print("[DCRP SUB] %s %s T%d: real KS2 lists > 4 per lane; KS2 bit-compare run on substitute weights (seed %d): %d diffs" % (
     tag, layer, mm, sbs[4], nd), flush=True)
  if nd != 0:
   ok, msg = False, msg + "; KS2 bit-compare vs stock: %d" % nd
 print("[DCRP] %s %s T%d %s -> %sP KS%d (%s; KS2 bit diffs vs stock %d) -> %s" % (
  tag, layer, mm, nm_s, nm_s, KS, msg, nd, "CRP" if ok else "stock"), flush=True)
 if ok:
  sub["rq"][(layer, mm)] = pt
_kc_dcrp_prev_prepare = prepare
def prepare(weights):
 st = _kc_dcrp_prev_prepare(weights)
 if not KC_DCRP:
  print("[DCRP] KC_DCRP off: stock rq routes", flush=True)
  return st
 try:
  m = _br2_mod()
  if getattr(m, "_kc_dcrp_ok", False):
   gen = torch.Generator(device=weights["qkv_gate"].device).manual_seed(16018)
   br2 = st.get("lt", {}).get("br2")
   if br2 is not None:
    for layer, mm in sorted(br2.get("rq", {})):
     _kc_dcrp_swap(m, br2, layer, mm, weights[layer].contiguous(), gen, "br2")
   pb = st.get("lt", {}).get("bp_pb16")
   if pb is not None and ("pooler", 128) in pb.get("rq", {}):
    pr = st["pool_router"]
    w = torch.cat([pr[:4096], pr[4096:4352] * 0.25], 0).contiguous()
    _kc_dcrp_swap(m, pb, "pooler", 128, w, gen, "pb16")
 except Exception as err:
  print("[DCRP] ERROR -> stock:", str(err).splitlines()[-1][:200] if str(err) else "error", flush=True)
 torch.cuda.synchronize(); torch.cuda.empty_cache()
 return st
_XCD1_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace xcd1 {
using bf16 = __nv_bfloat16;
constexpr int H = 8192;
constexpr int A1 = 0, B1 = 32768, A2 = 65536, B2 = 98304;
constexpr int Q1 = 131072, W2 = 147456, Q2 = 163840, R1 = 196608;
struct P {
	const bf16* branch;
	const float* s0;
	const bf16* attention;
	bf16* output;
	float* stream_out;
	unsigned char* slab;
	float post_eps, pre_eps;
};

__device__ __forceinline__ uint4 ldb(const bf16* p) {
	return __ldcg(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ float4 ldf(const float* p) {
	return __ldcg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ uint4 ldw(const bf16* p) {
	return __ldg(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ float4 ldw(const float* p) {
	return __ldg(reinterpret_cast<const float4*>(p));
}
__device__ __forceinline__ float2 pair(float4 v, int q) {
	return q ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
}
__device__ __forceinline__ void put(float4& v, float2 s, int q) {
	if (q) { v.z = s.x; v.w = s.y; }
	else { v.x = s.x; v.y = s.y; }
}
__device__ __forceinline__ float2 unpack(uint4 v, int q) {
	const unsigned b = q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w;
	return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
}
__device__ __forceinline__ void pack(uint4& v, float2 f, int q) {
	const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
	const unsigned u = *reinterpret_cast<const unsigned*>(&b);
	if (q == 0) v.x = u;
	else if (q == 1) v.y = u;
	else if (q == 2) v.z = u;
	else v.w = u;
}
__device__ __forceinline__ float2 round_bf16(float2 v) {
	return __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
}
__device__ __forceinline__ float2 normalized(float2 v, float r) {
	return round_bf16(make_float2(__fmul_rn(v.x, r), __fmul_rn(v.y, r)));
}
template<bool BFMA>
__device__ __forceinline__ float2 gated(float2 s, float2 n, float2 a, float2 b) {
	if constexpr (BFMA)
		return make_float2(__fmaf_rn(b.x,n.x,__fmul_rn(a.x,s.x)),
											__fmaf_rn(b.y,n.y,__fmul_rn(a.y,s.y)));
	else
		return make_float2(__fmaf_rn(a.x,s.x,__fmul_rn(b.x,n.x)),
											__fmaf_rn(a.y,s.y,__fmul_rn(b.y,n.y)));
}
template<bool BFMA>
__device__ __forceinline__ void replay(P p, size_t base, int col, float rr, float4* s) {
	const uint4 v=ldb(p.attention+base+col);
	const float4 a[2]={ldw(reinterpret_cast<const float*>(p.slab+A1)+col),
										 ldw(reinterpret_cast<const float*>(p.slab+A1)+col+4)};
	const float4 b[2]={ldw(reinterpret_cast<const float*>(p.slab+B1)+col),
										 ldw(reinterpret_cast<const float*>(p.slab+B1)+col+4)};
#pragma unroll
	for (int q=0;q<4;++q)
		put(s[q/2],gated<BFMA>(pair(s[q/2],q%2),normalized(unpack(v,q),rr),
														pair(a[q/2],q%2),pair(b[q/2],q%2)),q%2);
}
template<int NT>
__device__ __forceinline__ float reduce(float v, float* sm) {
#pragma unroll
	for (int d=16; d; d>>=1) v += __shfl_xor_sync(0xffffffffu,v,d);
	const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
	if (lane==0) sm[warp]=v;
	__syncthreads();
	v = lane < NT/32 ? sm[lane] : 0.f;
#pragma unroll
	for (int d=16; d; d>>=1) v += __shfl_xor_sync(0xffffffffu,v,d);
	return v;
}
__device__ __forceinline__ float rstd(float sum, float eps) {
	float r;
	const float v = __fmaf_rn(sum, 1.f/H, eps);
	asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
	return r;
}

template<int NT, bool PF, bool FIRST, bool BFMA>
__device__ __forceinline__ void boundary_body(const P& p) {
	constexpr int K = H/(NT*8), NW=NT/32, PS=PF?K:1;
	const int tid=threadIdx.x;
	const size_t base=size_t(blockIdx.x)*H;
	const float* alpha=reinterpret_cast<const float*>(p.slab+(FIRST?A1:A2));
	const float* beta=reinterpret_cast<const float*>(p.slab+(FIRST?B1:B2));
	const bf16* pre=reinterpret_cast<const bf16*>(p.slab+(FIRST?Q1:Q2));
	const bf16* post=reinterpret_cast<const bf16*>(p.slab+W2);
	float* r1=reinterpret_cast<float*>(p.slab+R1);
	__shared__ float sm[2*NW];
	float2 vals[K][4];
	float4 sv[K][2], apf[PS][2], bpf[PS][2];
	uint4 qpf[PS];

	asm volatile("griddepcontrol.wait;" ::: "memory");
	float rr1=0.f;
	if constexpr (!FIRST) rr1=__ldcg(r1+blockIdx.x);
	float ss=0.f;
#pragma unroll
	for (int k=0;k<K;++k) {
		const int col=(tid+k*NT)*8;
		uint4 bv=ldb(p.branch+base+col), pw;
		if constexpr (!FIRST) pw=ldw(post+col);
		if constexpr (FIRST || PF) {
			sv[k][0]=ldf(p.s0+base+col);
			sv[k][1]=ldf(p.s0+base+col+4);
			if constexpr (!FIRST) replay<BFMA>(p,base,col,rr1,sv[k]);
		}
		if constexpr (PF) {
			qpf[k]=ldw(pre+col);
			apf[k][0]=ldw(alpha+col); apf[k][1]=ldw(alpha+col+4);
			bpf[k][0]=ldw(beta+col); bpf[k][1]=ldw(beta+col+4);
		}
#pragma unroll
		for (int q=0;q<4;++q) {
			float2 v=unpack(bv,q);
			if constexpr (!FIRST) {
				const float2 w=unpack(pw,q);
				v=round_bf16(make_float2(__fmul_rn(v.x,w.x),__fmul_rn(v.y,w.y)));
			}
			vals[k][q]=v;
			ss=__fmaf_rn(v.x,v.x,ss); ss=__fmaf_rn(v.y,v.y,ss);
		}
	}
	const float post_r=rstd(reduce<NT>(ss,sm),p.post_eps);
	if constexpr (FIRST) { if (tid==0) r1[blockIdx.x]=post_r; }
	float ps=0.f;
#pragma unroll
	for (int k=0;k<K;++k) {
		const int col=(tid+k*NT)*8;
		float4 av[2],bv[2],ns[2];
		if constexpr (!FIRST && !PF) {
			sv[k][0]=ldf(p.s0+base+col);
			sv[k][1]=ldf(p.s0+base+col+4);
			replay<BFMA>(p,base,col,rr1,sv[k]);
		}
		if constexpr (PF) {
			av[0]=apf[k][0]; av[1]=apf[k][1]; bv[0]=bpf[k][0]; bv[1]=bpf[k][1];
		} else {
			av[0]=ldw(alpha+col); av[1]=ldw(alpha+col+4);
			bv[0]=ldw(beta+col); bv[1]=ldw(beta+col+4);
		}
#pragma unroll
		for (int q=0;q<4;++q) {
			const float2 n=normalized(vals[k][q],post_r);
			const float2 s=gated<BFMA>(pair(sv[k][q/2],q%2),n,
																	pair(av[q/2],q%2),pair(bv[q/2],q%2));
			vals[k][q]=s;
			if constexpr (!FIRST) put(ns[q/2],s,q%2);
			ps=__fmaf_rn(s.x,s.x,ps); ps=__fmaf_rn(s.y,s.y,ps);
		}
		if constexpr (!FIRST) {
			*reinterpret_cast<float4*>(p.stream_out+base+col)=ns[0];
			*reinterpret_cast<float4*>(p.stream_out+base+col+4)=ns[1];
		}
	}
	const float pre_r=rstd(reduce<NT>(ps,sm+NW),p.pre_eps);
#pragma unroll
	for (int k=0;k<K;++k) {
		const int col=(tid+k*NT)*8;
		uint4 qv,ov;
		if constexpr (PF) qv=qpf[k]; else qv=ldw(pre+col);
#pragma unroll
		for (int q=0;q<4;++q) {
			const float2 w=unpack(qv,q),s=vals[k][q];
			pack(ov,make_float2(__fmul_rn(__fmul_rn(s.x,pre_r),w.x),
													__fmul_rn(__fmul_rn(s.y,pre_r),w.y)),q);
		}
		*reinterpret_cast<uint4*>(p.output+base+col)=ov;
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template<int NT,bool PF,bool FIRST,bool BFMA>
__global__ __launch_bounds__(NT) void boundary(const __grid_constant__ P p) {
	boundary_body<NT,PF,FIRST,BFMA>(p);
}
template<bool FIRST,bool BFMA>
__global__ __launch_bounds__(256,1) void boundary128(const __grid_constant__ P p) {
	boundary_body<256,true,FIRST,BFMA>(p);
}

template<bool BFMA>
__global__ void materialize(const __grid_constant__ P p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int col=threadIdx.x*8;
	const size_t base=size_t(blockIdx.x)*H;
	const float rr=__ldcg(reinterpret_cast<const float*>(p.slab+R1)+blockIdx.x);
	for (int c=col;c<H;c+=blockDim.x*8) {
		const uint4 a=ldb(p.attention+base+c);
		float4 s[2]={ldf(p.s0+base+c),ldf(p.s0+base+c+4)};
		const float4 ga[2]={ldw(reinterpret_cast<const float*>(p.slab+A1)+c),
												ldw(reinterpret_cast<const float*>(p.slab+A1)+c+4)};
		const float4 gb[2]={ldw(reinterpret_cast<const float*>(p.slab+B1)+c),
												ldw(reinterpret_cast<const float*>(p.slab+B1)+c+4)};
#pragma unroll
		for(int q=0;q<4;++q)
			put(s[q/2],gated<BFMA>(pair(s[q/2],q%2),normalized(unpack(a,q),rr),
														 pair(ga[q/2],q%2),pair(gb[q/2],q%2)),q%2);
		*reinterpret_cast<float4*>(p.stream_out+base+c)=s[0];
		*reinterpret_cast<float4*>(p.stream_out+base+c+4)=s[1];
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template<int NT,bool PF,bool FIRST,bool BFMA>
int run(int m,P p,cudaStream_t st) {
	cudaLaunchConfig_t c={}; c.gridDim=dim3(m); c.blockDim=dim3(NT); c.stream=st;
	cudaLaunchAttribute a={}; a.id=cudaLaunchAttributeProgrammaticStreamSerialization;
	a.val.programmaticStreamSerializationAllowed=1; c.attrs=&a; c.numAttrs=1;
	if constexpr (NT==256)
		return int(cudaLaunchKernelEx(&c,boundary128<FIRST,BFMA>,p));
	else
		return int(cudaLaunchKernelEx(&c,boundary<NT,PF,FIRST,BFMA>,p));
}
template<bool BFMA>
int dispatch(int stage,int m,P p,cudaStream_t st) {
	if (stage==0) {
		materialize<BFMA><<<m,256,0,st>>>(p);
		return int(cudaGetLastError());
	}
	if (m==128) return stage==1 ? run<256,true,true,BFMA>(m,p,st)
														 : run<256,true,false,BFMA>(m,p,st);
	return stage==1 ? run<512,false,true,BFMA>(m,p,st)
									: run<512,false,false,BFMA>(m,p,st);
}
}

int xcd1_run(int stage,int m,int mode,int64_t branch,int64_t s0,int64_t attention,
						 int64_t output,int64_t stream_out,int64_t slab,double pe,double qe,int64_t stream) {
	if ((m!=128 && m!=256) || stage<0 || stage>2 || (mode!=0 && mode!=1)) return -1;
	if (!s0 || !slab || ((branch|s0|attention|output|stream_out|slab)&15)) return -2;
	if (stage==1 && (!branch || !output)) return -3;
	if (stage==2 && (!branch || !output || !attention || !stream_out)) return -3;
	if (stage==0 && (!attention || !stream_out)) return -3;
	xcd1::P p={(const xcd1::bf16*)branch,(const float*)s0,(const xcd1::bf16*)attention,
						 (xcd1::bf16*)output,(float*)stream_out,(unsigned char*)slab,float(pe),float(qe)};
	return mode ? xcd1::dispatch<true>(stage,m,p,(cudaStream_t)stream)
							: xcd1::dispatch<false>(stage,m,p,(cudaStream_t)stream);
}
'''
_XCD1_ON = 1
_XCD1_CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int xcd1_run(int,int,int,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,double,double,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &xcd1_run); }
'''
import threading as _xcd1_threading
_XCD1_TLS = _xcd1_threading.local()
_XCD1_LOCK = _xcd1_threading.Lock()
_XCD1_EXT = []
_XCD1_BUILD_FAILURE = []
def _xcd1_ext():
 with _XCD1_LOCK:
  if _XCD1_BUILD_FAILURE:
   raise RuntimeError(_XCD1_BUILD_FAILURE[0])
  if not _XCD1_EXT:
   try:
    from torch.utils.cpp_extension import load_inline as _li
    import hashlib
    _XCD1_EXT.append(_li(
     "xcd1_" + hashlib.sha256(_XCD1_SRC.encode()).hexdigest()[:12],
     cpp_sources=_XCD1_CPP, cuda_sources=_XCD1_SRC, functions=None,
     no_implicit_headers=True, with_pytorch_error_handling=False,
     extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a"],
     extra_cflags=["-O3", "-std=c++17"], verbose=False))
   except Exception as e:
    _XCD1_BUILD_FAILURE.append((str(e) or type(e).__name__).splitlines()[-1][:160])
    raise
  return _XCD1_EXT[0]
_xcd1_prev_pb = _par_prebuild
def _par_prebuild():
 def build():
  if _XCD1_ON:
   try:
    _xcd1_ext()
   except Exception:
    pass
 th = _xcd1_threading.Thread(target=build, daemon=True)
 th.start()
 try:
  _xcd1_prev_pb()
 finally:
  th.join()
def _xcd1_tensor(t, shape, dtype, dev):
 return (isinstance(t, torch.Tensor) and t.is_cuda and t.device == dev
  and tuple(t.shape) == tuple(shape) and t.dtype == dtype
  and t.is_contiguous() and t.data_ptr() % 16 == 0)
def _xcd1_weights(st, d):
 dev = d["slab"].device
 mods = (st["attn_boundary"], st["ffn_boundary"])
 for mod in mods:
  mod._ensure_cached_weights(torch.bfloat16)
  if not mod._use_residual_gate or not mod._pre_norm.has_weight:
   raise ValueError("unsupported residual/pre norm")
  for t in (mod._cc_alpha, mod._cc_beta):
   if not _xcd1_tensor(t, (8192,), torch.float32, dev):
    raise ValueError("expected channel-wise fp32 gates")
  if not _xcd1_tensor(mod._cc_pre_weight, (8192,), torch.bfloat16, dev):
   raise ValueError("expected bf16 pre weight")
 m1, m2 = mods
 if m1._post_norm.has_weight or m1._post_norm_is_input_scale:
  raise ValueError("expected plain post-attention RMS")
 if not m2._post_norm.has_weight or not m2._post_norm_is_input_scale:
  raise ValueError("expected FFN input-scale post norm")
 if not _xcd1_tensor(m2._cc_post_weight, (8192,), torch.bfloat16, dev):
  raise ValueError("expected bf16 post weight")
 entries = ((0, m1._cc_alpha), (32768, m1._cc_beta),
  (65536, m2._cc_alpha), (98304, m2._cc_beta),
  (131072, m1._cc_pre_weight), (147456, m2._cc_post_weight),
  (163840, m2._cc_pre_weight))
 for offset, value in entries:
  b = value.detach().view(torch.uint8).reshape(-1)
  d["slab"][offset:offset+b.numel()].copy_(b)
 d["eps"] = (float(m1._post_norm.eps), float(m1._pre_norm.eps),
  float(m2._post_norm.eps), float(m2._pre_norm.eps))
def _xcd1_launch(d, stage, mode, branch, s0, attention=None, out=None, ns=None):
 m = s0.shape[0]
 if stage:
  if out is None:
   out = torch.empty((m, 8192), device=s0.device, dtype=torch.bfloat16)
 if stage != 1 and ns is None:
  ns = torch.empty_like(s0)
 pe, qe = d["eps"][2:4] if stage == 2 else d["eps"][:2]
 ptr = lambda t: 0 if t is None else t.data_ptr()
 rc = _XCD1_EXT[0].run(stage, m, mode, ptr(branch), ptr(s0), ptr(attention),
  ptr(out), ptr(ns), d["slab"].data_ptr(), pe, qe,
  torch.cuda.current_stream(s0.device).cuda_stream)
 if rc:
  raise RuntimeError("xcd1 launch stage %d: %d" % (stage, rc))
 return out, ns
def _xcd1_bits(a, b):
 return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
def _xcd1_sample(m, dev, gen, variant):
 s = torch.randn((m, 8192), device=dev, generator=gen) * 0.7
 a = (torch.randn((m, 8192), device=dev, generator=gen) * 0.05).to(torch.bfloat16)
 f = (torch.randn((m, 8192), device=dev, generator=gen) * 0.08).to(torch.bfloat16)
 if variant:
  scales = torch.pow(2.0, (torch.arange(m, device=dev) % 17 - 8).float())[:, None]
  s = (s * scales).contiguous()
  a = (a.float() * scales).to(torch.bfloat16)
  f = (f.float() / scales).to(torch.bfloat16)
  a[0].zero_()
  f[1].zero_()
 return s, a, f
def _xcd1_check(st, d, m, mode, sample):
 s, a, f = sample
 h1, s1, _ = _xcd1_prev_bnd(st["attn_boundary"], s, a, False, True)
 h2, s2, _ = _xcd1_prev_bnd(st["ffn_boundary"], s1, f, False, True)
 h, _ = _xcd1_launch(d, 1, mode, a, s)
 _, sr = _xcd1_launch(d, 0, mode, None, s, a)
 y, so = _xcd1_launch(d, 2, mode, f, s, a)
 pairs = (("h1", h, h1), ("s1", sr, s1), ("h2", y, h2), ("s2", so, s2))
 for name, actual, expected in pairs:
  if not _xcd1_bits(actual, expected):
   dif = actual.float() - expected.float()
   rel = float(dif.norm() / expected.float().norm().clamp_min(1e-20))
   neq = int((actual != expected).sum())
   return "%s mismatch n=%d rel=%.3g" % (name, neq, rel)
 return None
def _xcd1_graph_check(st, d, m, mode, sample):
 dc = dict(d, slab=d["slab"].clone())
 s, a, f = sample
 h1, s1, _ = _xcd1_prev_bnd(st["attn_boundary"], s, a, False, True)
 h2, s2, _ = _xcd1_prev_bnd(st["ffn_boundary"], s1, f, False, True)
 graph = torch.cuda.CUDAGraph()
 torch.cuda.synchronize(s.device)
 with torch.cuda.graph(graph):
  h, _ = _xcd1_launch(dc, 1, mode, a, s)
  y, so = _xcd1_launch(dc, 2, mode, f, s, a)
 for replay in range(2):
  if replay:
   s.mul_(-0.9)
   a.mul_(1.0625)
   f.mul_(-1.125)
   h1, s1, _ = _xcd1_prev_bnd(st["attn_boundary"], s, a, False, True)
   h2, s2, _ = _xcd1_prev_bnd(st["ffn_boundary"], s1, f, False, True)
  dc["slab"][196608:197632].fill_(255)
  graph.replay()
  if not (_xcd1_bits(h, h1) and _xcd1_bits(y, h2) and _xcd1_bits(so, s2)):
   return "cloned-state graph mismatch"
 return None
_xcd1_prev_prepare = prepare
def prepare(weights):
 st = _xcd1_prev_prepare(weights)
 d = {"modes": {}}
 st["_xcd1"] = d
 details = []
 try:
  dev = st["o"].device
  if torch.cuda.get_device_capability(dev) != (9, 0):
   return st
  d["slab"] = torch.empty(2 * 1024 * 1024, dtype=torch.uint8, device=dev)
  if not _XCD1_ON:
   return st
  _xcd1_ext()
  _xcd1_weights(st, d)
  gen = torch.Generator(device=dev).manual_seed(530211)
  for m in (256,):
   samples = [_xcd1_sample(m, dev, gen, i) for i in (0, 1)]
   errors = []
   for mode in (0, 1):
    error = None
    for sample in samples:
     error = _xcd1_check(st, d, m, mode, sample)
     if error:
      break
    if error is None:
     error = _xcd1_graph_check(st, d, m, mode, samples[-1])
    if error is None:
     d["modes"][m] = mode
     break
    errors.append("mode%d %s" % (mode, error))
   if m not in d["modes"]:
    details.append("M%d stock (%s)" % (m, "; ".join(errors)))
  torch.cuda.synchronize(dev)
 except Exception as e:
  d["modes"] = {}
  details.append("stock: " + (str(e) or type(e).__name__).splitlines()[-1][:160])
 finally:
  if _XCD1_ON:
   print("xCd1 exact routes %s%s" % (d["modes"], " | " + " | ".join(details) if details else ""), flush=True)
 return st
_xcd1_prev_kfn = kernel_fn
def kernel_fn(data, state):
 d = state.get("_xcd1") if _XCD1_ON else None
 m = data["config"]["tokens"]
 dev = data["attn_input"].device
 active = (d is not None and m in (128, 256) and m in d["modes"]
  and _xcd1_tensor(data["stream"], (m, 8192), torch.float32, dev)
  and _xcd1_tensor(data["attn_input"], (m, 8192), torch.bfloat16, dev)
  and _xcd1_tensor(d["slab"], (2*1024*1024,), torch.uint8, dev)
  and bool(_pgv("bnd1", m)) and bool(_pgv("bnd2", m))
  and not any(m <= lim for lim, _ in _FXB_CS))
 if not active:
  return _xcd1_prev_kfn(data, state)
 old = getattr(_XCD1_TLS, "context", None)
 c = {"state": state, "d": d, "mode": d["modes"][m], "m": m, "pending": False}
 _XCD1_TLS.context = c
 try:
  result = _xcd1_prev_kfn(data, state)
  if c["pending"]:
   raise RuntimeError("xcd1: deferred stream did not reach second boundary")
  return result
 finally:
  _XCD1_TLS.context = old
_xcd1_prev_bnd = _bnd
def _bnd(mod, stream, branch, router=False, pdl=True):
 c = getattr(_XCD1_TLS, "context", None)
 if c is None:
  return _xcd1_prev_bnd(mod, stream, branch, router, pdl)
 first = mod is c["state"]["attn_boundary"]
 second = mod is c["state"]["ffn_boundary"]
 dev = stream.device
 eligible = (not router and pdl
  and _xcd1_tensor(branch, (c["m"], 8192), torch.bfloat16, dev)
  and _xcd1_tensor(stream, (c["m"], 8192), torch.float32, dev))
 if first and eligible and not c["pending"]:
  h, _ = _xcd1_launch(c["d"], 1, c["mode"], branch, stream)
  c.update(pending=True, s0=stream, attention=branch)
  return h, stream, None
 if second and c["pending"]:
  if eligible and stream is c["s0"]:
   y, ns = _xcd1_launch(c["d"], 2, c["mode"], branch, c["s0"], c["attention"])
   c["pending"] = False
   return y, ns, None
  _, s1 = _xcd1_launch(c["d"], 0, c["mode"], None, c["s0"], c["attention"])
  c["pending"] = False
  return _xcd1_prev_bnd(mod, s1, branch, router, pdl)
 return _xcd1_prev_bnd(mod, stream, branch, router, pdl)
def _olp_tx(src, pre):
 old_pro = "    for(int i=0;i<ST && i<IT;i++) load(i);\n"
 assert src.count(old_pro) == 1, ("OLP prologue", pre)
 new_pro = ("    for(int i=0;i<ST && i<IT;i++) loadw(i);   // OLP: weight stages before the PDL wait\n"
  "    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
  "    for(int i=0;i<ST && i<IT;i++) loadx(i);   // OLP: x (the attention output) after it\n")
 src = src.replace(old_pro, new_pro)
 old_lam = "  auto load=[&](int i) {\n"
 assert src.count(old_lam) == 1, ("OLP lambda", pre)
 i0 = src.index(old_lam); i1 = src.index("\n  };\n", i0) + len("\n  };\n")
 lam = src[i0:i1]
 xl = [l for l in lam.split("\n") if ("_tma(base+s*SB+AB,&tx" in l)]
 assert len(xl) == 1, ("OLP x line", pre)
 wl = lam.replace("auto load=", "auto loadw=").replace(xl[0] + "\n", "")
 xb = "  auto loadx=[&](int i) {\n    int s=i%ST;\n" + xl[0] + "\n  };\n"
 src = src[:i1] + wl + xb + src[i1:]
 old_l = "  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);"
 assert src.count(old_l) == 1, ("OLP launch", pre)
 new_l = ("  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(8192/R,(m+T-1)/T); lc.blockDim = dim3(128*TW+((PIPE&2)?128:0)); lc.dynamicSmemBytes = SMEM;\n"
  "  lc.stream = (cudaStream_t)stream; cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
  "  at[0].val.programmaticStreamSerializationAllowed = 1; lc.attrs = at; lc.numAttrs = 1;   // OLP\n"
  "  cudaLaunchKernelEx(&lc, fn, tw, tx, (const uint8_t*)w, (__nv_bfloat16*)out, m);")
 return src.replace(old_l, new_l)
_OLR_OL_CUDA0, _OLR_RL_CUDA0 = _OLR_OL_CUDA, _OLR_RL_CUDA
_OLR_OL_CUDA = _olp_tx(_OLR_OL_CUDA, "ol")
_OLR_RL_CUDA = _olp_tx(_OLR_RL_CUDA, "rl")
_OLR_EXT0 = {}
def _olr_build0(which):
 if which not in _OLR_EXT0:
  tmpl, cpp, pre, cfg = (_OLR_OL_CUDA0, _OLR_OL_CPP, "ol", _OLR_OL_CFG) if which == "ol" else (_OLR_RL_CUDA0, _OLR_RL_CPP, "rl", _OLR_RL_CFG)
  src = _olr_src(tmpl, pre, cfg)
  from torch.utils.cpp_extension import load_inline as _li
  _OLR_EXT0[which] = _li("tA_olr_%s_" % pre + __import__("hashlib").sha256(src.encode()).hexdigest()[:12], cpp, cuda_sources=src,
   functions=["%s_launch" % pre], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
   no_implicit_headers=True, with_pytorch_error_handling=False)
 return _OLR_EXT0[which]
def _olr_launch(which, x, st):
 m = x.shape[0]
 out = torch.empty((m, 8192), device=x.device, dtype=torch.bfloat16)
 ext = _olr_build(which) if _OLP_ON[0] else _olr_build0(which)
 f = ext.ol_launch if which == "ol" else ext.rl_launch
 rc = f(0, x.data_ptr(), st["w_" + which].data_ptr(), out.data_ptr(), m, torch.cuda.current_stream(x.device).cuda_stream, 0)
 if rc:
  raise RuntimeError("OLR %s launch failed: %d" % (which, rc))
 return out
_olps2_prev_pb = _par_prebuild
def _par_prebuild():
 _olps2_prev_pb()
 for w in ("ol", "rl"):
  _olr_build0(w)
_olps2_prev_prepare = prepare
def prepare(weights):
 st = _olps2_prev_prepare(weights)
 o = st.get("lt", {}).get("olr") if isinstance(st, dict) else None
 if o is not None:
  _OLP_ON[0] = True
  for m, which in ((128, "ol"), (256, "rl")):
   _olr_launch(which, torch.zeros((m, 1024), dtype=torch.bfloat16, device=o["w_ol"].device), o)
  _OLP_ON[0] = False
  torch.cuda.synchronize()
 return st
def _zcx_otr(s):
 o = "  __syncthreads();\n  for(int q=tid;q<T*(R/8);q+=TH) {"
 assert s.count(o) == 1, s.count(o)
 return s.replace(o, '  asm volatile("griddepcontrol.launch_dependents;");' + "\n" + o)
_OLR_OL_CUDA = _zcx_otr(_OLR_OL_CUDA)
_OLR_RL_CUDA = _zcx_otr(_OLR_RL_CUDA)
_ZWT_HW1 = 6
def _zwt_hw_src():
 s = _K1_PR_SRC()
 a = "      cr = __shfl_sync(0xffffffffu, c, src);\n    }\n    const int ni = (cr + TT - 1) / TT;\n"
 assert s.count(a) == 1, ("HW", s.count(a))
 b = ("      cr = __shfl_sync(0xffffffffu, c, src);\n    }\n"
  "    else if (TT == 16 && M > 8) {   // HW: light experts, then heavy (> 8 routes = NB2 item) ending at gemm1 wave 1, then the rest\n"
  "      const bool hv = c > 8, lt = c > 0 && c <= 8;\n"
  "      const unsigned below = (1u << e) - 1u;\n"
  "      const unsigned mh = __ballot_sync(0xffffffffu, hv), ml = __ballot_sync(0xffffffffu, lt), mz = __ballot_sync(0xffffffffu, c == 0);\n"
  "      const int hn = __reduce_add_sync(0xffffffffu, hv ? (c + TT - 1) / TT : 0);\n"
  "      const int nh = __popc(mh), nl = __popc(ml);\n"
  "      const int A = min(nl, max(0, ZWT_HW1 - hn));\n"
  "      int pos;\n"
  "      if (hv) pos = A + __popc(mh & below);\n"
  "      else if (lt) { const int lr = __popc(ml & below); pos = lr < A ? lr : nh + lr; }\n"
  "      else pos = nl + nh + __popc(mz & below);\n"
  "      ord[pos] = e;\n"
  "      __syncwarp();\n"
  "      src = ord[e];\n"
  "      cr = __shfl_sync(0xffffffffu, c, src);\n"
  "    }\n"
  "    const int ni = (cr + TT - 1) / TT;\n")
 return s.replace(a, b, 1)
_ZWT_LVG_DZR = []
def _lvg_dzr_u3():
 if not _ZWT_LVG_DZR:
  load_inline = _dzli
  decl = ("torch::Tensor y, torch::Tensor w, torch::Tensor p, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, "
   "torch::Tensor meta, torch::Tensor sr, torch::Tensor rp, torch::Tensor flags, torch::Tensor ss, int64_t TT, double eps, double mult, double reps, torch::Tensor rc, int64_t ncta")
  _ZWT_LVG_DZR.append(load_inline("okc_dl_bprf_dzrhr1_zwthw%d" % _ZWT_HW1, "void ra_proute_rf(" + decl + ");\nvoid ra_proute_rf2(" + decl + ", torch::Tensor idf);",
   cuda_sources=_zwt_hw_src(), functions=["ra_proute_rf", "ra_proute_rf2"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRA_K32=1", "-DZWT_HW1=%d" % _ZWT_HW1] + _DZHQ_VIS,
   extra_cflags=["-fvisibility=hidden", "-fno-gnu-unique"], verbose=False))
 return _ZWT_LVG_DZR[0]
_OX_ON = 1
_OX_RUN = 1
_OX_PRE = 2
_OX_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
_OX_DD_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
_OX_DD_POS = (7, 15, 23, 31, 11, 19, 27, 3)
_OX_DD_SPOS = (3, 19, 7, 23, 11, 27, 15, 31)
_OX_CFG = (4, 8, 2, 1)
_OX_CU = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
__device__ __forceinline__ void ox_cp16(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

#define OXD __device__ __forceinline__

OXD int4 ox_ldw(const int4* p) {
	int4 v;
	asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
							 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

OXD uint4 ox_ldxc(const void* p) {
	uint4 v;
	asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}

OXD uint32_t ox_prmt(uint32_t a, uint32_t b, uint32_t s) {
	uint32_t d;
	asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
	return d;
}

OXD void ox_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

OXD void ox_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
	uint32_t rotated;
	asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
	const uint32_t low_high = (C & 0x87878787u) + T0, high_high = (rotated & 0x87878787u) + T0;
	a[0] = ox_prmt(L0, low_high, 0x5140u); a[1] = ox_prmt(L0, low_high, 0x7362u);
	a[2] = ox_prmt(L1, high_high, 0x5140u); a[3] = ox_prmt(L1, high_high, 0x7362u);
}

__device__ __noinline__ void ox_never(void* p) { asm volatile("trap;"); }

OXD void ox_order_point(int m, void* p) {
	uint32_t t;
	asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
	if ((t & (uint32_t)m) == 0x7fffffffu) ox_never(p);
}

OXD uint32_t ox_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

OXD void ox_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

OXD void ox_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
OXD void ox_store(float* p, float v) { *p = v; }

template <int FMT> struct Smallm2Fmt;
template <> struct Smallm2Fmt<1> { static constexpr int NL = 3, NA = 1; };

template <int FMT>
OXD void ox_decode(const int4 (&w)[Smallm2Fmt<FMT>::NL], uint32_t (&A)[Smallm2Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
									 uint32_t U0, uint32_t U1) {
	{
#pragma unroll
		for (int h = 0; h < Smallm2Fmt<FMT>::NA; ++h) {
			const int4* u = w + 3 * h;
			const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
			ox_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
			ox_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
			ox_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
			ox_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
		}
	}
}

template <class Emit>
OXD void ox_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
	for (int idx = tid; idx < NI; idx += nt) {
		float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
		for (int p = 0; p < P; ++p) ox_add4(v, src[(size_t)p * PSTR + idx]);
		emit(idx, v);
	}
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT, int PRE>
__global__ void __launch_bounds__(NTMAX) ox_gemv(
		const int4* __restrict__ wp, const __nv_bfloat16* x, void* __restrict__ outp,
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
	constexpr bool KB_EC = (DIAG >> 28) & 1;
	constexpr int KB_SR = 1 << ((DIAG >> 29) & 3);
	constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
	using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
	OutT* out = reinterpret_cast<OutT*>(outp);
	extern __shared__ __align__(16) unsigned char smem[];
	__shared__ __align__(8) uint64_t s_bar;
	{
    asm volatile("griddepcontrol.launch_dependents;");
		const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
		const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
		const int S = CS ? CS : gridDim.y;
		const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
		const int G = GX * S * NW;
		const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
		const int rt0 = (blockIdx.x * WR + wr) * RT;
		const int c0 = (blockIdx.y * WK + wk) * KU;
		const int TV = (OPT & 8) ? 4 * MT : min(4 * MT, (m + 1) >> 1);
		const uint32_t bar = ox_smem_u32(&s_bar);
		uint32_t rank = 0, my_e = 0xFFFFFFFFu;

		const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
		const size_t sstride = (size_t)G * (RT * NL * 32);
		const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

		int4 w[ST][RT][NL];
		uint4 xv[ST][MT][2];
		auto load = [&](int slot, int s) {
#pragma unroll
			for (int j = 0; j < RT; ++j)
#pragma unroll
				for (int l = 0; l < NL; ++l) w[slot][j][l] = ox_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);

		};
		{
			static_assert(MT == 1 && RT == 1 && RED == 0 && NA == 1, "ox: one token, 12-bit codes, one reduction pass only");
			const uint32_t kb_s = ox_smem_u32(smem) + (uint32_t)(NW * RT * MT * 512);
			const int nxc = K / 8, ncc = WR * 16 * KB_SR / 2;
			if (tid >= nxc && tid < nxc + ncc) ox_cp16(kb_s + 2u * K + 16u * (tid - nxc), esc + ((size_t)blockIdx.x * ncc + (tid - nxc)) * 4);
			asm volatile("cp.async.commit_group;" ::: "memory");
		}
#pragma unroll
		for (int s = 0; s < PRE; ++s) load(s, s);
		ox_order_point(m, outp);
		asm volatile("griddepcontrol.wait;" ::: "memory");
		ox_order_point(m, outp);
		{
			const uint32_t kb_s = ox_smem_u32(smem) + (uint32_t)(NW * RT * MT * 512);
			if (tid < K / 8) ox_cp16(kb_s + 16u * tid, x + (size_t)tid * 8);
			asm volatile("cp.async.commit_group;" ::: "memory");
		}
#pragma unroll
		for (int s = PRE; s < ST; ++s) load(s, s);

		{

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

#pragma unroll
		for (int i = 0; i < KU; i += ST) {
#pragma unroll
			for (int s = 0; s < ST; ++s) {
				const int si = i + s;
				if (ST == 3 && si >= KU) break;
				{
					uint32_t b[MT][8];
#pragma unroll
					for (int n = 0; n < MT; ++n) {
						{ {
							const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
							uint4 u = ox_ldxc(xp), v = ox_ldxc(xp + 8);
							b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
							b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
						} }
					}
					uint32_t A[RT][NA * 16];
#pragma unroll
					for (int j = 0; j < RT; ++j) ox_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
					if (si + ST < KU) load(s, si + ST);

#pragma unroll
					for (int j = 0; j < RT; ++j)
#pragma unroll
						for (int n = 0; n < MT; ++n)
#pragma unroll
							for (int q = 0; q < 4; ++q) {
								{
									ox_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);

								}
							}
				}
			}
		}

		{
			float r[RT][MT][4];
#pragma unroll
			for (int j = 0; j < RT; ++j)
#pragma unroll
				for (int n = 0; n < MT; ++n)
#pragma unroll
					for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];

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
								ox_store(out + (size_t)tok * N + row, r[j][n][c]);
						}
				return;
			}
			{

				auto emit_full = [&](int idx, float4 v) {
					const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
					const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
					for (int c = 0; c < 4; ++c) {
						const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
						const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
						if (tok < m) ox_store(out + (size_t)tok * N + row, vv[c]);
					}
				};
				auto emit_compact = [&](int idx, float4 v) {

					const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
					const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
					for (int c = 0; c < 4; ++c) {
						const int tok = 2 * t + (c & 1);
						const int row = row0 + tile * 16 + g + 8 * (c >> 1);
						if (tok < m) ox_store(out + (size_t)tok * N + row, vv[c]);
					}
				};
				{
					float4* part = reinterpret_cast<float4*>(smem);
					const int NI = (OPT & 16) ? WR * RT * TV * 8 : WR * RT * MT * 32;
#pragma unroll
					for (int j = 0; j < RT; ++j)
#pragma unroll
						for (int n = 0; n < MT; ++n)
							if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
							part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : ((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
									make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
					asm volatile("cp.async.wait_all;" ::: "memory");
					__syncthreads();
					{
						ox_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {
							{
								const unsigned char* kb_b = smem + (size_t)NW * RT * MT * 512;
								const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(kb_b);
								const uint2* ct = reinterpret_cast<const uint2*>(kb_b + 2 * K);
								const int ln = idx & 31, tile = idx >> 5;
								if ((ln & 3) == 0) {
#pragma unroll
									for (int h = 0; h < 2; ++h) {
										const int rowc = tile * 16 + (ln >> 2) + 8 * h;
										float acc_c = h ? v.z : v.x;
#pragma unroll
										for (int q = 0; q < KB_SR; ++q) {
											const uint2 e = ct[rowc * KB_SR + q];
											const float xk = __bfloat162float(xs[e.x & 0x3FFu]);
											const float pt = xk * __uint_as_float(e.y & 0xFFFF0000u), pd = xk * __uint_as_float(e.y << 16);
											acc_c = (e.x & 0x8000u) ? (acc_c - pd) + pt : acc_c;
										}
										if (h) v.z = acc_c; else v.x = acc_c;
									}
								}
							}
							emit_full(idx, v); });
					}
				}
			}
		}
	}
}

static int ox_smem_optin() {
	static int v = -1;
	if (v < 0) {
		int dev = 0;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
	}
	return v;
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT, int PRE>
static int ox_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
											 int S, int64_t t01, int64_t u01, int64_t stream, int query) {
	auto kern = ox_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT, PRE>;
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
		if constexpr ((DIAG >> 28) & 1) sm += (size_t)2 * K + (size_t)WR * 16 * (1 << ((DIAG >> 29) & 3)) * 8;
		else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
		else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
		else sm = (size_t)(S + WK) * WR * RT * TV * 128;
	}
	static int max_dyn = -1;
	if (max_dyn < 0) {
		cudaFuncAttributes fa;
		cudaFuncGetAttributes(&fa, kern);
		max_dyn = ox_smem_optin() - (int)fa.sharedSizeBytes;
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
		lc.numAttrs = 1;
	}
	at[lc.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[lc.numAttrs].val.programmaticStreamSerializationAllowed = 1;
	lc.attrs = at;
	lc.numAttrs += 1;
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

int ox_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
							int S, int64_t t01, int64_t u01, int64_t stream, int query) {
	switch (inst) {
    case 0: return ox_launch_t<1, 1, 1, 2, 0, 268435456, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7, 2>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 1: return ox_launch_t<1, 1, 1, 2, 0, 805306368, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7, 2>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 2: return ox_launch_t<1, 1, 1, 2, 0, 1342177280, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7, 2>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    case 3: return ox_launch_t<1, 1, 1, 2, 0, 1879048192, 1024, 0, 8192, 1024, 4, 8, 2, 1, 7, 2>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
		default: return -99;
	}
}
'''
_OX_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ox_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU, int S, int64_t t01, int64_t u01, int64_t stream, int query);\n"
_OX = []
def _ox_ext():
 if not _OX:
  from torch.utils.cpp_extension import load_inline as _li
  name = "okc_dl_ox_o1_p%d_" % _OX_PRE + __import__("hashlib").sha256((_OX_CU + _OX_CPP).encode()).hexdigest()[:10]
  _OX.append(_li(name, _OX_CPP, cuda_sources=_OX_CU, functions=["ox_launch"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True,
   with_pytorch_error_handling=False, verbose=False))
 return _OX[0]
def _ox_units(w):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
 v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
 return v.reshape(n // 16, k // 64, 32, 32)
def _ox_to_i32(v):
 return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _ox_c12_bytes0(v):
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
 pos = torch.tensor(_OX_SIGN_POS, device=dev).long()
 code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
 code = _ox_to_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
 lo8 = lo.to(torch.uint8)
 data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
 er, ec, el, ev = (~inwin).nonzero().unbind(1)
 xor7 = eh[er, ec, el, ev] ^ base
 return data, base, (er, ec, el, ev, xor7)
def _ox_c12_unpack0(data, base, esc):
 r, c = data.shape[:2]
 dev = data.device
 p = data.view(r, c, 3, 32, 16)
 lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
 code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
 nib = (torch.arange(8, device=dev) * 4).long()
 pos = torch.tensor(_OX_SIGN_POS, device=dev).long()
 d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
 sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
 val = (sg << 15 | base + d << 8).to(torch.int32) | lo
 er, ec, el, ev, xor7 = esc
 val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
 return val
def _ox_dd_perm(wd, src_d, src_s, dst_d, dst_s):
 out = torch.zeros_like(wd)
 for q in range(8):
  out |= ((wd >> src_d[q]) & 7) << dst_d[q]
  out |= ((wd >> src_s[q]) & 1) << dst_s[q]
 return out
def _ox_dd_words(data):
 r, c = data.shape[:2]
 return data.view(r, c, 3, 512)[:, :, 2].contiguous().view(torch.int32).view(r, c, 128).long() & 4294967295
def _ox_dd_put(data, wd):
 r, c = data.shape[:2]
 p = data.view(r, c, 3, 512).clone()
 p[:, :, 2] = _ox_to_i32(wd).contiguous().view(torch.uint8).view(r, c, 512)
 return p.view(r, c, 1536).contiguous()
def _ox_c12_bytes(v):
 stock_d = tuple(4 * q for q in range(8))
 data, base, esc = _ox_c12_bytes0(v)
 wo = _ox_dd_words(data)
 wn = _ox_dd_perm(wo, stock_d, _OX_DD_SPOS, _OX_DD_NIB, _OX_DD_POS)
 rot = ((wn >> 4) | (wn << 28)) & 4294967295
 for q in range(8):
  want = (base + ((wo >> stock_d[q]) & 7)) | (((wo >> _OX_DD_SPOS[q]) & 1) << 7)
  src, j = (wn, q) if q < 4 else (rot, q - 4)
  got = (((src >> (8 * j)) & 0x87) + base) & 255
  if not torch.equal(want, got):
   return data, base, esc
 return _ox_dd_put(data, wn), base, esc
def _ox_c12_unpack(data, base, esc):
 stock_d = tuple(4 * q for q in range(8))
 wn = _ox_dd_words(data)
 wo = _ox_dd_perm(wn, _OX_DD_NIB, _OX_DD_POS, stock_d, _OX_DD_SPOS)
 return _ox_c12_unpack0(_ox_dd_put(data, wo), base, esc)
def _ox_pack(w):
 v = _ox_units(w)
 data, base, esc = _ox_c12_bytes(v)
 if not torch.equal(_ox_c12_unpack(data, base, esc), v):
  return None
 esc = esc + (torch.full_like(esc[0], 0),)
 return {"data": data.contiguous(), "t01": base * 16843009, "u01": 0, "esc": esc, "n_esc": int(esc[0].numel())}
def _ox_stream(pk, rt, wr, wk, ku, s):
 data = pk["data"]
 R, C, B = data.shape
 if R % (wr * rt) or C != s * wk * ku:
  return None
 gx = R // (wr * rt)
 nw, G = wr * wk, gx * s * wr * wk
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
 return {"wp": data.view(R * C, B)[idx].contiguous().view(-1), "t01": pk["t01"], "u01": pk["u01"]}
def _ox_launch(st, x, out, tab):
 wr, wk, ku, s = _OX_CFG
 m, k = x.shape
 return _ox_ext().ox_launch(st["iid"], st["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), tab.data_ptr(), m, 8192, k, wr, wk, ku, s,
  st["t01"], st["u01"], torch.cuda.current_stream().cuda_stream, 0)
def _ox_prepare(w):
 n, k = w.shape
 if (n, k) != (8192, 1024):
  return None, "geometry"
 pk = _ox_pack(w)
 if pk is None:
  return None, "pack"
 sp = _ox_stream(pk, 1, *_OX_CFG)
 if sp is None:
  return None, "stream"
 st = {"wp": sp["wp"], "t01": sp["t01"], "u01": sp["u01"], "iid": 3}
 dev = w.device
 zt = torch.zeros(n * 8 * 2, dtype=torch.int32, device=dev)
 eye = torch.arange(8, device=dev)
 wdec = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
 xo = torch.zeros((8, k), dtype=torch.bfloat16, device=dev)
 oo = torch.empty((8, n), dtype=torch.bfloat16, device=dev)
 for i in range(k // 8):
  xo.zero_(); xo[eye, 8 * i + eye] = 1.0
  if _ox_launch(st, xo, oo, zt) != 0:
   return None, "probe launch"
  wdec[:, 8 * i:8 * i + 8] = oo.t()
 torch.cuda.synchronize()
 wb, db = w.view(torch.int16), wdec.view(torch.int16)
 nz = (wb != db).nonzero()
 ne = int(nz.shape[0])
 if ne != pk["n_esc"]:
  return None, "escape count %d vs pack %d" % (ne, pk["n_esc"])
 rr, kk = nz[:, 0], nz[:, 1]
 wt = wb[rr, kk].to(torch.int64) & 0xFFFF
 wd = db[rr, kk].to(torch.int64) & 0xFFFF
 counts = torch.bincount(rr, minlength=n) if ne else torch.zeros(n, dtype=torch.int64, device=dev)
 cmax = int(counts.max()) if ne else 0
 lg = next((l for l in range(4) if (1 << l) >= max(cmax, 1)), None)
 if lg is None:
  return None, "max escapes per row %d > 8" % cmax
 SR = 1 << lg
 tab = torch.zeros((n, SR, 2), dtype=torch.int64, device=dev)
 if ne:
  order = torch.argsort(rr * k + kk)
  r_s = rr[order]
  rank = torch.arange(ne, device=dev) - torch.searchsorted(r_s, r_s)
  tab[r_s, rank, 0] = kk[order] | 0x8000
  tab[r_s, rank, 1] = (wt[order] << 16) | wd[order]
 tab = torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous().view(-1)
 st["tab"], st["iid"], st["SR"] = tab, lg, SR
 x1 = torch.zeros((1, k), dtype=torch.bfloat16, device=dev)
 o1 = torch.empty((1, n), dtype=torch.bfloat16, device=dev)
 bad = torch.zeros((), dtype=torch.int64, device=dev)
 for c in sorted(set(kk.tolist())):
  x1.zero_(); x1[0, c] = 1.0
  if _ox_launch(st, x1, o1, tab) != 0:
   return None, "verify launch"
  bad += ((o1[0].view(torch.int16) != wb[:, c]) & ~((o1[0] == 0) & (w[:, c] == 0))).sum()
 bad = int(bad)
 gen = torch.Generator(device=dev).manual_seed(911)
 errs = []
 for t in range(6):
  xr = torch.randn((1, k), generator=gen, device=dev)
  if t >= 3:
   xr[:, torch.randperm(k, generator=gen, device=dev)[: k // 100]] *= 30
  if t == 5 and ne:
   xr[:, kk.unique()] *= 50
  xr = xr.to(torch.bfloat16)
  if _ox_launch(st, xr, o1, tab) != 0:
   return None, "verify launch"
  ref = xr.double() @ w.double().T
  errs.append(float((o1.double() - ref).norm() / ref.norm()))
 torch.cuda.synchronize()
 ok = bad == 0 and max(errs) < 4e-3
 msg = "escapes %d, slots/row %d, escape-column bit diffs %d, rel err max %.2e" % (ne, SR, bad, max(errs))
 del wdec, xo, oo, zt
 return (st if ok else None), msg
_ox_prev_bf = _bf
def _bf(x, layer, n, st):
 ox = st.get("ox") if (_OX_RUN and isinstance(st, dict)) else None
 if (ox is not None and layer == "o" and n == 8192 and x.dim() == 2 and x.shape[0] == 1 and x.shape[1] == 1024
  and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0):
  out = torch.empty((1, 8192), dtype=torch.bfloat16, device=x.device)
  rc = _ox_launch(ox, x, out, ox["tab"])
  if rc != 0:
   raise RuntimeError("ox launch failed: %d" % rc)
  return out
 return _ox_prev_bf(x, layer, n, st)
_ox_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 errs = []
 def _b():
  try:
   _ox_ext()
  except Exception as e:
   errs.append(str(e).splitlines()[-1][:200] if str(e) else type(e).__name__)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _ox_prev_pb()
 th.join()
 if errs:
  print("ox prebuild failed (built on first use): %s" % errs, flush=True)
_ox_prev_prepare = prepare
def prepare(weights):
 state = _ox_prev_prepare(weights)
 w = weights["o"]
 if (_OX_ON and isinstance(state, dict) and isinstance(state.get("bf2"), dict) and w.is_cuda and w.dtype == torch.bfloat16
  and tuple(w.shape) == (8192, 1024) and torch.cuda.get_device_capability(w.device) == (9, 0)):
  try:
   ox, msg = _ox_prepare(w.contiguous())
  except Exception as err:
   ox, msg = None, "prepare failed: " + ((str(err).splitlines() or ["error"])[-1][:200])
  if ox is not None:
   state["bf2"]["ox"] = ox
  print("o m1 ox route:", "ON" if ox is not None else "OFF", msg, flush=True)
  torch.cuda.synchronize(w.device)
  torch.cuda.empty_cache()
 return state
_OM8_ON = 1
_OM8_RUN = 1
_OM8_WAIT = 1
_OM8_NAME = "o8h_r88"
_OM8_EXT = []
_OM8_WIN = [False]
def _om8_src():
 m = _sk2_mod()
 f = __import__("types").FunctionType(m._bwe_src.__code__, dict(m.__dict__, _BW_ESK_ROUTES=frozenset([("o", 8)])))
 s = f()
 pre = ("  if (tid == 0) {\n"
  "    for (int st = 1; st < (nst < NSTAGE ? nst : NSTAGE); ++st) {\n"
  "      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);\n"
  "      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);\n"
  "    }\n"
  "  }\n")
 post = (('  asm volatile("griddepcontrol.wait;" : : : "memory");\n' if _OM8_WAIT else "") +
  "  if (tid == 0 && !(dgv & 4))\n"
  "    for (int st = 0; st < (nst < NSTAGE ? nst : NSTAGE); ++st)\n"
  "      tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);\n")
 zero = "  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;\n  __syncthreads();\n"
 edits = (
  ('if (M <= 16) asm volatile("griddepcontrol.' + 'launch_dependents;");', 'asm volatile("griddepcontrol.' + 'launch_dependents;");'),
  ("if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);", ""),
  (zero, pre + zero + post),
  ("for (int st = 1; st < nst; ++st) {", "for (int st = (nst < NSTAGE ? nst : NSTAGE); st < nst; ++st) {"),
  )
 for a, b in edits:
  assert s.count(a) == 1, "o8 anchor " + a[:48]
  s = s.replace(a, b)
 i = s.index("kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(")
 j = s.index(";", s.index("dbg)", i)) + 1
 s = s[:i] + ("{ cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(N / R); lc.blockDim = dim3((NW + 1 + NESC) * 32); "
  "lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream(); cudaLaunchAttribute a_[1]; "
  "a_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a_[0].val.programmaticStreamSerializationAllowed = 1; "
  "lc.attrs = a_; lc.numAttrs = 1; C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, "
  "(uint32_t)base4, M, N, K, (int)dg, dbg)); }") + s[j:]
 assert s.count("griddepcontrol.wait") == (1 if _OM8_WAIT else 0) and s.count("griddepcontrol.launch_dependents") >= 1
 return s
def _om8_ext():
 if not _OM8_EXT:
  m = _sk2_mod()
  cu = _om8_src()
  c = m._vjk_CPP_SRC
  cpp = "#include <torch/extension.h>\n" + c[c.index("void sk2("):].split(";")[0] + ";"
  _OM8_EXT.append(load_inline("okc_dl_om8_" + __import__("hashlib").sha256((cu + cpp).encode()).hexdigest()[:12], cpp,
   cuda_sources=cu, functions=["sk2"], no_implicit_headers=True, verbose=False,
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"]))
 return _OM8_EXT[0]
def _om8_launch(s, x, out):
 _om8_ext().sk2(s["stream"], x, out, s["tab"], s["pmax"], s["b4"], 8, 8192, 1024, s["ci"], 8, 0, s["dummy"])
def _om8_prepare(w):
 if tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_contiguous():
  return None, "geometry"
 m = _sk2_mod()
 full = m._BW_SK2_ALL
 cfg = next(c for c in full if c[0] == _OM8_NAME)
 keep = list(m._vjk_SK2_CONFIGS)
 m._vjk_SK2_CONFIGS[:] = [cfg]
 ps = {"dummy": torch.zeros(16, dtype=torch.int32, device=w.device)}
 try:
  m._vjk_sk2_prepare({"o": w}, ps)
 finally:
  m._vjk_SK2_CONFIGS[:] = keep
 v = ps["sk2"].get(_OM8_NAME)
 if v is None:
  return None, "pack"
 _, stream, tab, pmax, b4, n_rows = v
 if n_rows != 8192 or stream.data_ptr() % 128 or tab.data_ptr() % 16 or (pmax * 8) % 16:
  return None, "layout"
 s = {"ci": full.index(cfg), "stream": stream, "tab": tab, "pmax": pmax, "b4": b4, "dummy": ps["dummy"]}
 dev = w.device
 eye = torch.arange(8, device=dev)
 xo = torch.zeros((8, 1024), dtype=torch.bfloat16, device=dev)
 oo = torch.empty((8, 8192), dtype=torch.bfloat16, device=dev)
 wdec = torch.empty((8192, 1024), dtype=torch.bfloat16, device=dev)
 for i in range(1024 // 8):
  xo.zero_()
  xo[eye, 8 * i + eye] = 1.0
  _om8_launch(s, xo, oo)
  wdec[:, 8 * i:8 * i + 8] = oo.t()
 torch.cuda.synchronize()
 bad = int((wdec.float() != w.float()).sum())
 if bad:
  return None, "decode mismatches %d" % bad
 g = torch.Generator(device=dev).manual_seed(8)
 xr = torch.randn((8, 1024), generator=g, device=dev).to(torch.bfloat16)
 _om8_launch(s, xr, oo)
 ref = xr.float() @ w.float().t()
 rel = float((oo.float() - ref).norm() / ref.norm())
 torch.cuda.synchronize()
 if not rel < 4e-3:
  return None, "rel err %.2e" % rel
 return s, "escape slots %d, decoded weights exact, rel err %.2e" % (pmax, rel)
_om8_prev_bf = _bf
def _bf(x, layer, n, st):
 s = st.get("o8") if _OM8_RUN else None
 if (s is not None and layer == "o" and n == 8192 and x.dim() == 2 and x.shape[0] == 8 and _OM8_WIN[0] and x.shape[1] == 1024
  and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 128 == 0):
  out = torch.empty((8, 8192), dtype=torch.bfloat16, device=x.device)
  _om8_launch(s, x, out)
  return out
 return _om8_prev_bf(x, layer, n, st)
_om8_prev_pb = _par_prebuild
def _par_prebuild():
 import threading
 def _b():
  try:
   if _OM8_ON:
    _om8_ext()
  except Exception as e:
   print("o m8 sk2 prebuild failed: %s" % str(e).splitlines()[-1][:200], flush=True)
 th = threading.Thread(target=_b, daemon=True)
 th.start()
 _om8_prev_pb()
 th.join()
_om8_prev_prepare = prepare
def prepare(weights):
 st = _om8_prev_prepare(weights)
 st["bf2"]["o8"] = None
 if _OM8_ON:
  try:
   s, msg = _om8_prepare(weights["o"])
  except Exception as e:
   s, msg = None, "error: " + (str(e).splitlines() or ["?"])[-1][:160]
  st["bf2"]["o8"] = s
  print("o m8 sk2 route: %s %s" % ("ON" if s is not None else "OFF", msg), flush=True)
  torch.cuda.synchronize()
 return st
