# okc: problem=muse_decode_layer
"""Whole Muse decode layer: BF16 projections, FP8 attention, NVFP4 experts.

Provenance: vjeux's Apache-2.0 whole-layer pipeline; alygg77's Apache-2.0
lossless expert K permutation (its expert kernel is replaced); our bo21L dense
kernels, k80 attention and muse_moe_w4a16 v4111 expert kernels (section MOEX).
The development tuner is disabled and removed. Dispatch uses tensor shapes.
All C++/CUDA source remains plain text. Weights are packed losslessly in
prepare, activations are recomputed on every call, and scratch is refreshed
by its producer kernels. Small-token routing keeps the FP32 activation.
"""

import ctypes
import math
import struct
import threading

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline


HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
N_EXPERTS = 256
TOP_K = 8
QKV_ROWS = 2304
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
Q_DIM = NUM_Q_HEADS * HEAD_DIM
ROPE_THETA = 500000.0
ROUTER_MULT = 0.1767766952966369
LOG2E = 1.4426950408889634


PDL = True
PDL_MAX_T = 32


def _pdl(T):
	return PDL and T <= PDL_MAX_T


ATT7_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#define OKC_NP 128
#define OKC_WS 1
#define OKC_WS8 1
#define OKC_NP8 128
#define OKC_WSMINB 2
#define OKC_PREGS 0
#define OKC_TMAPG 1
#define OKC_XHALFPV 0
#define OKC_MERGE2 1
#define OKC_MERGE3 1
#define OKC_IDXFIRST 1
#define OKC_MAGICDIV 1
#define OKC_SC1 1
#define OKC_ONENEW 1
#define OKC_SC8 1
#define OKC_LATETID 1
#define OKC_TMAPG8 0
#define OKC_ST8F 4
#define OKC_PVW 0
#define OKC_WGDEC 1
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1
#define OKC_PROF 0
#define OKC_PROFPV8 0
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1
#define OKC_QSS 1
#define OKC_Q8RAW 1
#define OKC_FLATCOOP1C 0
#define OKC_RAWTHR 0
#define OKC_PCHK 1
#define OKC_TURN 0

#define OKC_CLSM 0
#define OKC_PDLKV 0

#define OKC_RARE 1
#define OKC_PCHKTEST 0
#define OKC_UNEV 0

#define OKC_W0L1 0

#define OKC_SEGK8 600
#define OKC_SEGK1 400
#define OKC_W0SPREAD 0
#define OKC_W0EARLY 1
#define OKC_W0FORCEBAD 0
#define OKC_W0BID 1

#define OKC_BALPART 0
#define OKC_CONT 0
#define OKC_DYN 0
#define OKC_PVW1 1
#define OKC_NOXCH1 0
#define OKC_PVSPLIT 1

#define OKC_INV2 1
#define OKC_XP_ARRALL 1

#define OKC_XP_NOMASK 0
#define OKC_IRANGE 0
#define OKC_PARITY 1
#define OKC_SENSE2 0
#define OKC_UNRN 1
#define OKC_ADDRN 1
#define OKC_OFF32 1
#define OKC_UNR8 2
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1

#define OKC_LATESYNCN 1

#define OKC_QKFIRST 1

#define OKC_FPART 1

#define OKC_EARLYBAR 1

#define OKC_COOPGUARD 1

__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)
#define OKC_ST1F 3
#define OKC_STN 3
#define OKC_STN1 5
#define OKC_UWARP 1
#define OKC_ADDR 1

#define OKC_STSM 0
#define OKC_STSMPR 1
#define OKC_TCHUNK 1
#define OKC_EXPPOLY 0
#define OKC_EXH8 0
#define OKC_LAZYMAX 1
#define OKC_WSPLIT 500
#define OKC_F2 0
#define OKC_S2 0
#define OKC_PTR 0
#define OKC_XP_NOTR 0
#define OKC_XP_NOFENCE 0
#define OKC_XP_NOEXP 0
#define OKC_CLDBG 0
template <int L, bool F>
struct Cfg {

	static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;

	static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
	static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);

	static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
	static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
	static constexpr int NTX = NT + NP;
	static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);

	static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
	static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
	static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
																	 ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;

	static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : (L == 1 ? OKC_STN1 : OKC_STN));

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
	float* scratch;
	int* bar;
	int ld_qkv, row_bytes;
	float scale_log2;
	int tma;
	int coop;
	int lp;
	int lrb;
	int off32;
	int w0;
	int resident;
	unsigned ns_magic;
	int unev;
	int pdlf;
	long long kvb;
	CUtensorMap tk, tv;
	CUtensorMap tpt;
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

#define OKC_TMA 0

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

__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
	asm volatile(
			"{\n"
			"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
			"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
				"+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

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
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_done(const Params& p) {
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

	alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];

	alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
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
	long long dbgc0 = 0;

	const int row0 = rank * RPC;
	if constexpr (L == 1) {

		const int TOT0 = RPC * 17 * CS;
		const int lcs = 31 - __clz(CS);
#pragma unroll 1
		for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
		int TOT = TOT0;
		if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));

		for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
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
		}
	} else
	{
	constexpr int CSMAX = 16;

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
	cl_done(p);

	bool fin = true;

	if (p.ncl > 1) {
		fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
	}
	if (fin) {

		long long dbgc2 = 0;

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
	if (OKC_SC1 && p.nc == 1) {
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
	if (OKC_SC8 && p.nc == 8) {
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
			if constexpr (!PTR)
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
	constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;

	constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
	constexpr int IDX_SLOTS = 2 * STAGES;
	constexpr bool WS = Cfg<L, FLAT>::WS;

	const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
	const int g = lane >> 2, tig = lane & 3;
	const int split = first ? 0 : 1;
	const int pairs = p.Hkv >> 1;
	const int bp = b * pairs + pair;
	const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;

	if constexpr (WS) {
		constexpr int NP = Cfg<L, FLAT>::NP;
		constexpr int PR = NP / 8;
		constexpr int PK = TILE / PR;
		if (!CONT && !skip_init_) {
			if (ROLE == 2 && tid == 0) {
				for (int st = 0; st < STAGES; ++st) {
					mbar_init_n(&S.full[st], NP);
					mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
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
			const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
			const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
			const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);

			constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);

			constexpr int PS = 4, PD = 3;
			int pgb = 0;
			if constexpr (TMAPG_ON) {
				{
					if (q == 0) {
						for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
						mbar_fence_init();
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
				}
			}

			const long long pt_total = (long long)p.B * p.max_pages;
			const long long pt_lim = (pt_total + 3) & ~3LL;
			auto fetch_pages = [&](int x) {
				if (q == 0 && x < ntiles) {
					const int slot = (pgb + x) % PS;
					const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
					const long long w0 = e0 & ~3LL;
					const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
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

			auto ptr_transpose = [&](int y) {

			};
			PROF_INIT
			for (int x = 0; x < ntiles; ++x) {
				const int st = (tb + x) % STAGES;
				int pgn[PK];
				if constexpr (TMAPG_ON) {
					fetch_pages(x + PD);
					load_pages_t(x, pg);
				} else {
					load_pages(x + 1, pgn);
				}
				PROF_MARK(2);
				if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
				PROF_MARK(0);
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

				PROF_MARK(1);
				PROF_TILE;
				if constexpr (TMAPG_ON) {
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
				} else {
#pragma unroll
					for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
				}
			}

			PROF_DUMP;
			if constexpr (!CONT) {
				cp_wait<0>();
				__syncthreads();
			}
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
				if constexpr (!PTR)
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
				if constexpr (!PTR)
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
	constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
												(!FLAT || OKC_PV8FLAT);
	constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
	{
	if constexpr (!WS) {
#pragma unroll
		for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
	}
	cp_commit();
	if (OKC_LATETID && !WS && (MODE & 8)) {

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
	else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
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
		constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
		bool one = false;

		if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
			one = true;
			const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
			const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
			const int cend = min(end, seq);
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
				{

					const int pr = start + r;
					const bool cached = !OKC_ONENEW || pr < cend;
					const bool doit = cached || pr >= end;
					const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
					cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
					cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
				}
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

		const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
		const int hk = hh >> 3, gg = hh & 7;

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

		for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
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
	constexpr bool S2 = Cfg<L, FLAT>::S2;
	constexpr bool F2 = Cfg<L, FLAT>::F2;
	const int sid = (S2 || F2) ? (warp >> 3) : 0;

	const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
													: ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
	const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
														: ((L == 1) ? (warp >> 1) : (warp & 3));
	const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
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
	const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

	if constexpr (L == 1) {

	uint32_t qa[4][2];
	{
		const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
		const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
		const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);

		qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
		qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
	}

	PROF_INIT
	for (int i = 0; i < ntiles; ++i) {
		if constexpr (WS) {
			if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
			PROF_MARK(0);
		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
			PROF_MARK(0);
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
			PROF_MARK(1);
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
		PROF_MARK(2);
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
			for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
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
		PROF_MARK(3);
		PROF_TILE;
	}
	PROF_DUMP;
	pdl_launch_dependents();
	} else {

	uint8_t* V16 = S.kvq;
	const uint32_t v16_base = smem_u32(V16) + hk * 8192;
	uint32_t qa8[2][4];
	{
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
		{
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

	}
	float cr[2] = {0.f, 0.f};
	const float ssc = OKC_Q8RAW ? sl2 : 1.f;

	const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
	float thr[2] = {0.f, 0.f};
	float lacc[4] = {0.f, 0.f, 0.f, 0.f};
	bool first = true;
	{
		float* oz = &o[0][0][0];
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
	}
	const uint32_t ONES = 0x3C003C00u;
	const int ckey = tid >> 2, cq = tid & 3;

	constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);

	const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
	const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
	const int vr0 = (vw >= 4) ? 1 : 0;

	const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
	const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
	const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
	const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
	const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);

	const int stj = lane & 7, stm = lane >> 3;
	const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);

	constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);

	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};

	constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
	constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;

	constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
	constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
												 !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
												 !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
	int st_c = tb % STAGES;
	uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;

	const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
	const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
	const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
	const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
	const uint32_t vsrc0 = smem_u32(S.v);
	uint8_t* vtb_c = S.kvq + hk * 4608;
	const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
	uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
	const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
	const int i_new = seq > start ? (seq - start) / TILE : 0;

	uint32_t i_lo = 0, i_span = 0;

	uint32_t r_lo = 0x7fffffffu, r_span = 0u;
	if constexpr (OKC_RARE && WS && ADDR) {
		const int hi2 = min(end - 1, seq - 1);
		const int a = (lo_all - start + TILE - 1) / TILE;
		const int z = hi2 - (TILE - 1) - start;
		const int bz = z >= 0 ? z / TILE : -1;
		r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
		r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
	}
	PROF_INIT

	constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;

	int i_cur = 0, cnt2 = 0;

	const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
	constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);

#pragma unroll (UNR8)
	for (int jj = 0; jj < nit; ++jj) {
		const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);

		if constexpr (WS) {

			bool patched;
			{
				mbar_wait_full(&S.full[st_c], ph_c);
				patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
			}
			if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
			else {}

			PROF_MARK(0);
		} else if constexpr (S2) {
			cp_wait<2>();
			__syncthreads();
			PROF_MARK(0);

			issue_idx(2 * jj + 2 * STAGES - 2);
			cp_commit();

			issue_idx(2 * jj + 2 * STAGES - 1);
			cp_commit();
			PROF_MARK(1);

		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
			PROF_MARK(0);

			PROF_MARK(1);
		}

		const int st = ADDR ? st_c : (tb + i) % STAGES;
		const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;

		float s[32];
		wgmma_fence();
		{
			const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
			const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
			const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
			const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
			wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
			wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
		}
		wgmma_commit();
		if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
		}
		if constexpr (PV8 && FLAT && OKC_PVW1) {

			wgmma_wait<1>();
#pragma unroll
			for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
			float* od0 = &o[0][0][0];
#pragma unroll
			for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
			for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
		}
		uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
		const uint32_t v16b = smem_u32(V16t) + hk * 8192;

		uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
		if constexpr (PV8 && !PTR) {
			if (F2 ? cnt2 == 0 : jj == 0) {

				const int wt = tid & 127;
				*reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
						make_uint2(0x38383838u, 0x38383838u);
			}
		}
		{

			const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
			for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
				uint32_t r0, r1, r2, r3;
				ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);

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
			if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();
		}
		if (LSYNC || LSYNCN) {
		} else wgsync(wgi);
		PROF_MARK(2);
		wgmma_wait<0>();
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(s[e]);
		{
#pragma unroll
			for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
		}
		if constexpr (WS) {
			mbar_arrive(&S.empty[st]);
		}

		PROF_MARK(3);

		const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
		const int t0 = start + i * TILE;
		const bool interior = OKC_XP_NOMASK || common_t ||
													(OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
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

		constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
		const bool chk = PCHK && !first;
		float mlo = -INFINITY, mhi = -INFINITY;
		if (!chk) {
#pragma unroll
		for (int nt = 0; nt < 8; ++nt) {
			mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
			mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
		}
		}

		if (!OKC_RAWTHR && !chk) {
			mlo *= ssc;
			mhi *= ssc;
		}
		float dlo, dhi;
		if (first) {
			{ mlo = quad_max(mlo); mhi = quad_max(mhi); }

			dlo = (mlo == -INFINITY) ? 0.f : mlo;
			dhi = (mhi == -INFINITY) ? 0.f : mhi;
			cr[0] = dlo; cr[1] = dhi;

			first = false;
		} else {
			dlo = cr[0]; dhi = cr[1];
			if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
																																			 : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {

				{ mlo = quad_max(mlo); mhi = quad_max(mhi); }

				const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
				const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);

#pragma unroll
				for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
				lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
				cr[0] = nlo; cr[1] = nhi;
				dlo = nlo; dhi = nhi;

			}
		}
		PROF_MARK(4);

		{

			constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
													 !TURN && !PTR;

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

						constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
						const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
						if (!__any_sync(0xffffffffu, ov != 0u)) break;
						{

							float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
							float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
							hlo = quad_max(hlo) * ssc;
							hhi = quad_max(hhi) * ssc;
							const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
							const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
							if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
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
				if constexpr (PVSPLIT) {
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
			}

			float* od = &o[0][0][0];
			{
				{
					wgmma_wait<0>();
#pragma unroll
					for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
					for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
					for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
				}
			}
		}
		PROF_MARK(5);
		PROF_TILE;

		if constexpr (ADDR) {
			if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
			vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
			vdesc_c ^= vdesc_x;
		}
	}
	PROF_DUMP;
	pdl_launch_dependents();
	{
	wgmma_wait<0>();
	{
#pragma unroll
		for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
	}
	{
		float* od = &o[0][0][0];
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
	}
	}
	m_r[0] = first ? -INFINITY : cr[0];
	m_r[1] = first ? -INFINITY : cr[1];
	l_r[0] = 0.25f * lacc[0];
	l_r[1] = 0.25f * lacc[2];

	}

	bool do_red = true;

	if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {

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
		for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
		if (ph == 1) csync<WS, NT>();
		const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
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

	constexpr bool MRG2 = OKC_MERGE2;
	const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);

	if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
	csync<WS, NT>();

	if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {

	} else if (!FLAT && M_COOP) {

		const int split_idx = (int)blockIdx.x;
		int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
									 ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);
		int R = fdiv_i(L * 16 + nact - 1, nact);

		asm volatile("" : "+r"(nact), "+r"(R));
		if (tid == 0 && OKC_PARITY) {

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
	if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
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
	constexpr bool PAR = OKC_PARITY;
	if (tid == 0 && PAR) {

		cp_wait<0>();
		const int ep = *reinterpret_cast<const volatile int*>(sense_s);
		int* ac = p.ws_cnt + 30020 + (ep & 1);
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
		if (old + 1 == G) {
			p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
			p.ws_cnt[30022] = ep + 1;
			{
				cnt[2] = 0;
				cnt[3] = 0;
				for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
				for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
			}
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
	} else if (tid == 0) {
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
		if constexpr (L == 1 && MODE == 1) {
			// TLB warm-up (as XE / run8w): one prefetch per 2 MB page of both caches, spread over the grid
			const unsigned long long kb_ = (unsigned long long)p.k_cache, vb_ = (unsigned long long)p.v_cache;
			const unsigned long long ka_ = kb_ & ~0x1fffffull, va_ = vb_ & ~0x1fffffull;
			const int nk_ = (int)((kb_ + (unsigned long long)p.kvb - ka_ + 0x1fffffull) >> 21);
			const int nv_ = (int)((vb_ + (unsigned long long)p.kvb - va_ + 0x1fffffull) >> 21);
			const int nb_ = (int)(gridDim.x * gridDim.y * gridDim.z), cb_ = (int)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
			for (int i_ = cb_ + nb_ * (int)threadIdx.x; i_ < nk_ + nv_; i_ += nb_ * (int)blockDim.x) {
				const bool iv_ = i_ >= nk_;
				const unsigned long long b_ = iv_ ? vb_ : kb_;
				unsigned long long a_ = (iv_ ? va_ : ka_) + ((unsigned long long)(iv_ ? i_ - nk_ : i_) << 21);
				a_ = a_ < b_ ? b_ : a_;
				asm volatile("prefetch.global.L2 [%0];" ::"l"(a_));
			}
		}

		const int split = blockIdx.x, b = blockIdx.y;

		const int seq_ld = __ldg(p.seq_lens + b);
		constexpr bool SPEC = (MODE & 8) != 0;
		int seq = SPEC ? p.max_pages - L : seq_ld;
		for (;;) {
		const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
		const int n_keys = seq + L - lo;
		int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
		chunk = (chunk + 15) & ~15;

		if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
			const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;

			chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
		}
		int start = lo + split * chunk;
		int end = min(seq + L, start + chunk);

		const int unev_tiles = (n_keys + 63) >> 6;
		const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;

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
	if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
		if (p.coop && threadIdx.x == 0) {
			cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
			cp_commit();
		}
	}

	const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;

	const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
	int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
	unsigned w0_smid = 0;
	int w0_rank = 0;
	if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
		asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
		const int Gx = gridDim.x;
		w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
		if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
		if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
		gpu_fence();
		atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);
	}

	constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
												 !OKC_SWAPHALF && !OKC_DYN;
	if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
		if (threadIdx.x == 32) {
			for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
				mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
				mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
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

	}
	__syncthreads();
	const int64_t T0 = S.cum[p.B];

	constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
	const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
	const int c = blockIdx.x, G = gridDim.x;

	const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
	int cs, ce;
	{
		cs = (int)((int64_t)cpart * T / G);
		ce = (int)((int64_t)(cpart + 1) * T / G);
	}

	int vc = c;
	if (w0on) {

		if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
			unsigned smid = w0_smid;
			int* reg = p.ws_cnt + 31000;
			int* arrive = p.ws_cnt + 30002;
			int* bad = p.ws_cnt + 30003;
			int rank = w0_rank;

			int v;
			SPIN_T0;
			{
				for (;;) {
					asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
					if (v >= G) break;
					SPIN_CHECK;
				}
			}
			asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
			if (OKC_W0BID && !v) {
				int other;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
				rank = (other > 0 && other - 1 < c) ? 1 : 0;
			}
			S.vidx = v ? -1 : (int)(smid * 2 + rank);
		}
		__syncthreads();
		if (S.vidx >= 0) {
			vc = S.vidx;
			const int64_t sp = vc >> 1, r = vc & 1;
			cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
			ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
		}
	}

	{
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
	if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
		if constexpr (L == 8 || OKC_FLATCOOP1C) {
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
	__syncthreads();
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
			const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
			const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;

			if (s0 < s1) {
				segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
														OKC_CONT ? tb : 0, 0,
														OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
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
			if constexpr (L == 8 || OKC_FLATCOOP1C) {
				if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
			}
		}
	} else {
		run_segments(std::integral_constant<int, 0>());

	}
}

}

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
	Params p = p0;
	p.pdlf = pdl ? 1 : 0;
	static bool init = false;
	const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
	const int sm = p.flat ? sm_f : sm_n;
	static int occ_c = 0, occ_f = 0, nsm = 0;
	static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
	typedef void (*KernFn)(const Params);

	static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
															 attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
	static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
	static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
	static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
	if (!init) {
		for (int m = 1; m < 4; ++m)
			cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
		cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		for (int m = 1; m < 4; m += 2) {
			cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
			cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
		}
		cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
		if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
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
	q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
	q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
						(int)grid.x <= 2 * nsm) ? nsm : 0;
	const bool cl = cs > 1 && clusters;
	KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
	if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {

		const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
																		: (long long)p.max_pages * p.P;
		if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
	}

	if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
		const bool one = kern != kn[q.coop ? 3 : 1];
		kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
	}
	if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {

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
	if (!p.flat && cs > 1 && !clusters) kern = kn[0];
	if (cl || pdl) {

		cudaLaunchConfig_t cfg = {};
		cfg.gridDim = grid;
		cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
		cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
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
				 std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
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
	TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
	p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
	p.cs = (int)cs; p.ncl = (int)ncl;
	p.scratch = scratch.data_ptr<float>();
	p.bar = bar.data_ptr<int>();
	p.ld_qkv = (int)qkv.size(-1);
	p.row_bytes = (int)(Hkv * 64);
	TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
	p.lrb = 0;
	while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
	p.kvb = (long long)k_cache.numel();
	p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
	TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
	TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
	TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
	TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
	p.scale_log2 = (float)scale_log2;
	dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	static int major = -1;
	if (major < 0) {
		int dev;
		cudaGetDevice(&dev);
		cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
	}
	p.tma = 0;   // the TMA K/V path is compiled out (OKC_TMA 0)
	p.coop = (int)((tma >> 1) & 1);
	p.w0 = (int)((tma >> 2) & 4095);
	if (p.w0 == 0) p.w0 = 1024;
	memset(&p.tk, 0, sizeof(p.tk));
	memset(&p.tv, 0, sizeof(p.tv));
	memset(&p.tpt, 0, sizeof(p.tpt));
	const bool pdl = ((tma >> 16) & 1) && major >= 9;
	if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
	else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""
ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""
_ATT7 = None


def _att7():
	global _ATT7
	if _ATT7 is None:
		import os
		from torch.utils.cpp_extension import load_inline
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major >= 9 else "")
		os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
		_ATT7 = load_inline(name=f"muse_att_v298w1s5_{arch}", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
							functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-O3", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
							verbose=False)
	return _ATT7


_WS7 = {}
_NUM_SMS7 = {}


def _workspace7(n_rows, device):
	key = str(device)
	ws = _WS7.get(key)
	if ws is None or ws[0].numel() < n_rows * 64:
		n = max(n_rows, 1 << 15)
		ws = tuple(_guarded(t) for t in (
			torch.zeros(n * 64, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.int32, device=device)))
		_WS7[key] = ws
	return ws


def _num_sms7(device):
	key = str(device)
	if key not in _NUM_SMS7:
		_NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
	return _NUM_SMS7[key]


_TUNED7 = {
	(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
	(1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}


def _plan7(B, pairs, L, window, max_pages, P, device):
	sms = _num_sms7(device)
	target = 2 * sms
	if not window and 1 < B <= 512:
		return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
	keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
	tiles = max(1, (keys_max + 63) // 64)
	reqs = B * pairs
	if not window:
		if L == 8:
			n = max(1, min(tiles, ((target * 21) // 22) // reqs))
			return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)))
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, nc=max(1, min(n, 4)), coop=0)
	if L == 1:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, nc=1)
	n = max(1, min(tiles, (sms if 16 <= reqs < 24 else target) // reqs))
	return dict(n_splits=n, flat=0, nc=1, coop=1)


_CL7 = {}


def _cluster_bufs7(n_ctas, L, device):
	key = str(device)
	need = n_ctas * (L * 16 * 64 + 1024)
	cur = _CL7.get(key)
	if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
		cur = tuple(_guarded(t) for t in (
			torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
			torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)))
		_CL7[key] = cur
	return cur




#  * alygg77's OKC submission (Apache License 2.0, https://github.com/alygg77/okc-muse-spark-kernels), which itself
#    builds on vjeux/okc-2026 (Apache License 2.0), Nathen Fernandes' muse-bf16-proj routes (MIT License, notice
#    reproduced below) and code posted by Matsvei (Apache License 2.0). All original notices are retained below.
class _Nvrtc:

	def __init__(self, src, name, opts=()):
		from cuda.bindings import driver, nvrtc
		self.d = self.driver = driver
		torch.cuda.init()
		torch.zeros(1, device="cuda")
		major, minor = torch.cuda.get_device_capability()
		o = [f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode(), b"-std=c++17"]
		o += [x.encode() for x in opts]
		err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], [])
		(err,) = nvrtc.nvrtcCompileProgram(prog, len(o), o)
		_, n = nvrtc.nvrtcGetProgramLogSize(prog)
		log = b" " * n
		nvrtc.nvrtcGetProgramLog(prog, log)
		self.log = log.decode(errors="replace").strip("\x00 \n")
		if int(err) != 0:
			raise RuntimeError(f"NVRTC ({name}) failed:\n" + self.log)
		_, n = nvrtc.nvrtcGetCUBINSize(prog)
		cubin = b" " * n
		nvrtc.nvrtcGetCUBIN(prog, cubin)
		self.cubin = cubin
		err, self.module = driver.cuModuleLoadData(cubin)
		if int(err) != 0:
			raise RuntimeError(f"cuModuleLoadData ({name}): {err}")
		self.funcs = {}

	def func(self, name, smem=0, cluster=False):
		f = self.funcs.get((name, smem))
		if f is None:
			d = self.d
			err, f = d.cuModuleGetFunction(self.module, name.encode())
			if int(err):
				raise RuntimeError(f"cuModuleGetFunction({name}): {err}")
			if cluster:
				d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
			if smem:
				(err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
											  smem)
				if int(err):
					raise RuntimeError(f"smem attribute {name} {smem}: {err}")
			self.funcs[(name, smem)] = f
		return f

	def config(self, grid, block, smem, cluster=1, pdl=False, stream=None):
		d = self.d
		cfg = d.CUlaunchConfig()
		gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
		cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = gx, gy, 1
		cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
		cfg.sharedMemBytes = smem
		if stream is not None:
			cfg.hStream = stream
		attrs = []
		if cluster > 1:
			at = d.CUlaunchAttribute()
			at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
			at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = cluster, 1, 1
			attrs.append(at)
		if pdl:
			at = d.CUlaunchAttribute()
			at.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
			at.value.programmaticStreamSerializationAllowed = 1
			attrs.append(at)
		cfg.attrs = attrs
		cfg.numAttrs = len(attrs)
		return cfg

	def max_clusters(self, f, grid, block, smem, cluster):
		err, n = self.d.cuOccupancyMaxActiveClusters(f, self.config(grid, block, smem, cluster))
		return int(n) if int(err) == 0 else -int(err)

	def run(self, f, grid, block, smem, args, ex=False, cluster=1, pdl=False):
		if isinstance(f, str):
			f = self.func(f, smem, cluster > 1)
		raw = ctypes.create_string_buffer(len(args) + 128)
		addr = (ctypes.addressof(raw) + 63) // 64 * 64
		ctypes.memmove(addr, args, len(args))
		argv = (ctypes.c_void_p * 1)(addr)
		stream = self.d.CUstream(torch.cuda.current_stream().cuda_stream)
		if ex or cluster > 1 or pdl:
			cfg = self.config(grid, block, smem, cluster, pdl, stream)
			(err,) = self.d.cuLaunchKernelEx(cfg, f, ctypes.addressof(argv), 0)
		else:
			gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
			(err,) = self.d.cuLaunchKernel(f, gx, gy, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
		if int(err):
			raise RuntimeError(f"launch: {err}")


_CU_F12_RING = r"""__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
	u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ u32 rotr(u32 x, int s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ void decode12(u32 L0, u32 L1, u32 nw, u32* r) {
	u32 hA, hB;
	asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(hA) : "r"(nw), "r"(0x87878787u), "n"(0x38383838));
	asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(hB) : "r"(rotr(nw, 4)), "r"(0x87878787u), "n"(0x38383838));
	r[0] = prmt(L0, hA, 0x5140); r[1] = prmt(L0, hA, 0x7362);
	r[2] = prmt(L1, hB, 0x5140); r[3] = prmt(L1, hB, 0x7362);
}
__device__ __forceinline__ u32 pack_bf2(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a)); return r; }
__device__ __forceinline__ void mbar_init(u32 bar, int count) {
	asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(u32 bar, u32 parity) {
	u32 ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) { while (!mbar_test(bar, parity)) {} }
__device__ __forceinline__ void mbar_wait_sleep(u32 bar, u32 parity) {
	u32 ok = 0;
	do {
		asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
								 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
	} while (!ok);
}
__device__ __forceinline__ void mbar_arrive(u32 bar) {
	asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) {
	asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_load_3d(u32 dst, const TMap* map, u32 bar, int c0, int c1, int c2) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
							 :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
"""
_CU_F12_LDG = r"""__device__ __forceinline__ uint4 ldg128(const void* p) {
	uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ u32 ldg32(const void* p) {
	u32 v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ldx128(const void* p) {
	uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ u16 ldx16(const void* p) {
	u16 v; asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p)); return v;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ u32 rotr(u32 x, int s) { return __funnelshift_r(x, x, s); }
"""
_CU_WGMMA = r"""__device__ __forceinline__ u64 mkdesc(u32 saddr) {
	return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_acc(float* a) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ u32 pack_bf2(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r; }
"""
_CU_MBAR_ARRIVE_WAIT = r"""__device__ __forceinline__ void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 b, int ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
               :: "r"(b), "r"(ph) : "memory");
}
"""
_CU_SMEM_MBAR = r"""__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_expect_arrive(u32 b, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
"""
_CU_STORE_OUT = r"""
template <int WN, int N>
__device__ __forceinline__ void store_out(const float* acc, const P& p, int tok, int col, int lane, int wq) {
	if constexpr (N == 4608 && WN == 72) {
		const int unit = col / 72;
		store_direct<64, 4096>(acc, p.out, tok, unit * 64, p.M, lane, wq);
		const int q = lane & 3, r0 = 16 * wq + (lane >> 2);
		float* lg = reinterpret_cast<float*>(p.trace);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const float v0 = acc[32 + 2 * h], v1 = acc[33 + 2 * h];
			const float o0 = __shfl_xor_sync(0xffffffffu, v0, 2), o1 = __shfl_xor_sync(0xffffffffu, v1, 2);
			const int row = tok + r0 + 8 * h;
			if (q < 2 && row < p.M)
				*reinterpret_cast<float2*>(lg + (size_t)row * 256 + unit * 4 + 2 * q) = make_float2(v0 + o0, v1 + o1);
		}
	} else {
		store_direct<WN, N>(acc, p.out, tok, col, p.M, lane, wq);
	}
}
"""
_CU_TMA2D = r"""__device__ __forceinline__ void tma2d(u32 dst, const void* tm, int c0, int c1, u32 bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
"""
_CU_DECODE12F = r"""__device__ __forceinline__ uint4 decode12f(u32 L0, u32 L1, u32 nw, u32 M87) {
  const u32 hiA = hi12(nw, M87), hiB = hi12(rotr(nw, 4), M87);
  uint4 o;
  o.x = prmt(L0, hiA, 0x5140); o.y = prmt(L0, hiA, 0x7362);
  o.z = prmt(L1, hiB, 0x5140); o.w = prmt(L1, hiB, 0x7362);
  return o;
}
"""






def dlbf__b7_prepare(weights):
	return {"w": dict(weights)}


def dlbf__b7_kernel_fn(data, state):
	x, cfg = data["x"], data["config"]
	w = state["w"][cfg["layer"]][: cfg["n"]]
	if w.dtype == torch.float32:
		return F.linear(x.float(), w)
	return F.linear(x, w)


# S5: unpooler slice m = 1 (alygg77's 12-bit cgemv, Apache-2.0, via agent N's NVRTC port) and 2 <= m <= 8 (agent
# G's F12 tcm); escapes are exact.


dlbf__s5_SRC = r"""
typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8;
struct PM { const u16* x; u16* out; int M; int pad; };
""" + _CU_F12_LDG + r"""__device__ __forceinline__ u16 f2bf(float v) { u16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
__device__ __forceinline__ void mma16816(float* d, const uint4 a, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hi12(u32 x, u32 M87) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(M87), "n"(0x38383838)); return r;
}
""" + _CU_DECODE12F + r"""
template <int RT, int NW, int K, int MC, int E, unsigned long long WA, unsigned RB, unsigned SC, unsigned FILL>
__device__ __forceinline__ void unps_body(const PM& q) {
	constexpr int S = K / 16, SW = S / NW;
	static_assert(SW % 4 == 0, "steps per warp: multiple of 4");
	constexpr int NPAIR = SW / 2, NQUAD = SW / 4, NT = NW * 32, NS = RT * 16 * E;
	extern __shared__ __align__(16) unsigned char smraw[];
	float* red = (float*)smraw;
	float* escc = red + NW * RT * 16 * MC;
	const u8* wp; asm("mov.u64 %0, %1;" : "=l"(wp) : "n"(WA));
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
	const int g = lane >> 2, t = lane & 3;
	const u32 M87 = 0x87878787u;
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const u8* tb0 = wp + (size_t)blockIdx.x * RT * RB;
	uint4 lo[RT][NPAIR], cd[RT][NQUAD];
#pragma unroll
	for (int rt = 0; rt < RT; ++rt) {
		const u8* tb = tb0 + (size_t)rt * RB;
#pragma unroll
		for (int i = 0; i < NPAIR; ++i) lo[rt][i] = ldg128(tb + (size_t)(wid * NPAIR + i) * 512 + lane * 16);
#pragma unroll
		for (int i = 0; i < NQUAD; ++i) cd[rt][i] = ldg128(tb + (size_t)(S / 2) * 512 + (size_t)(wid * NQUAD + i) * 512 + lane * 16);
	}
	u32 es = 0;
	if (tid < NS) {
		const int r = tid / E;
		es = ldg32(tb0 + (size_t)(r >> 4) * RB + (size_t)(S / 2 + S / 4) * 512 + ((r & 15) * E + tid - r * E) * 4);
	}
	if (q.M) asm volatile("griddepcontrol.wait;" ::: "memory");
	const int kw = wid * SW * 16;
	uint4 xall[NPAIR];
#pragma unroll
	for (int i = 0; i < NPAIR; ++i)
		xall[i] = g < MC ? ldx128(q.x + (size_t)g * K + kw + i * 32 + t * 8) : make_uint4(0, 0, 0, 0);
	float acc[RT][4];
#pragma unroll
	for (int rt = 0; rt < RT; ++rt) acc[rt][0] = acc[rt][1] = acc[rt][2] = acc[rt][3] = 0.f;
#pragma unroll
	for (int i = 0; i < NPAIR; ++i) {
#pragma unroll
		for (int rt = 0; rt < RT; ++rt) {
			const uint4 cq = cd[rt][i >> 1];
			const u32 c0 = (i & 1) ? cq.z : cq.x, c1 = (i & 1) ? cq.w : cq.y;
			const uint4 a0 = decode12f(lo[rt][i].x, lo[rt][i].y, c0, M87);
			const uint4 a1 = decode12f(lo[rt][i].z, lo[rt][i].w, c1, M87);
			mma16816(acc[rt], a0, xall[i].x, xall[i].y);
			mma16816(acc[rt], a1, xall[i].z, xall[i].w);
		}
	}
	if (tid < NS) {
		const bool real = (es & 0xFFFFu) != FILL;
		const int k = es >> 16;
		const float tv = __uint_as_float(es << 16);
#pragma unroll
		for (int tok = 0; tok < MC; ++tok) {
			float xv = 0.f;
			if (real) xv = __uint_as_float(((u32)ldx16(q.x + (size_t)tok * K + k)) << 16);
			const int o = (((tid % E) * MC + tok) * (RT * 16) + tid / E) * 2;
			escc[o] = -xv * 0x1p-15f;
			escc[o + 1] = xv * tv;
		}
	}
#pragma unroll
	for (int rt = 0; rt < RT; ++rt) {
		if (2 * t < MC) {
			float* rr = red + ((size_t)wid * MC + 2 * t) * (RT * 16) + rt * 16;
			rr[g] = acc[rt][0]; rr[g + 8] = acc[rt][2];
			if (2 * t + 1 < MC) { rr[RT * 16 + g] = acc[rt][1]; rr[RT * 16 + g + 8] = acc[rt][3]; }
		}
	}
	__syncthreads();
	for (int o = tid; o < RT * 16 * MC; o += NT) {
		const int tok = o / (RT * 16), r = o - tok * (RT * 16);
		float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
		for (int w = 0; w < NW; w += 4) {
			s0 += red[((size_t)w * MC + tok) * (RT * 16) + r]; s1 += red[((size_t)(w + 1) * MC + tok) * (RT * 16) + r];
			s2 += red[((size_t)(w + 2) * MC + tok) * (RT * 16) + r]; s3 += red[((size_t)(w + 3) * MC + tok) * (RT * 16) + r];
		}
		float s = (s0 + s1) + (s2 + s3), tt = 0.f;
#pragma unroll
		for (int e = 0; e < E; ++e) {
			const int oe = (((size_t)e * MC + tok) * (RT * 16) + r) * 2;
			s += escc[oe]; tt += escc[oe + 1];
		}
		q.out[(size_t)tok * 1024 + (size_t)blockIdx.x * RT * 16 + r] = f2bf(fmaf(s, __uint_as_float(SC), tt));
	}
}
// from alygg77/okc-muse-spark-kernels (Apache-2.0; built on vjeux/okc-2026, Apache-2.0), ported to
__device__ __forceinline__ u32 cg_hib(u32 c, u32 base4) { return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u); }
__device__ __forceinline__ float cg_dec(u32 t, u32 bq) {
	const u32 hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
	const u32 dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
	return __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
struct CGP { const u8* L; const u8* C; const u16* x; const int2* etab; u16* out; int pmax; u32 base4; };
template <int ROWS, int NTH, int K>
__device__ __forceinline__ void cgemv_body(const CGP& p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	constexpr int PER = K / (16 * NTH), NWARP = NTH / 32;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int r0 = blockIdx.x * ROWS;
	__shared__ float red[ROWS][NWARP + 2];
	if (warp == NWARP) {
		const int2* tb = p.etab + (size_t)blockIdx.x * p.pmax;
		int2 mine = make_int2(0, 0);
		if (lane < p.pmax) mine = __ldg(&tb[lane]);
		const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
		if (p.x) asm volatile("griddepcontrol.wait;" ::: "memory");
		float e1[ROWS], e2[ROWS];
#pragma unroll
		for (int r = 0; r < ROWS; ++r) e1[r] = e2[r] = 0.f;
		for (int i0 = 0; i0 <= cnt; i0 += 32) {
			const int i = i0 + lane;
			int2 en = mine;
			if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
			if (i >= 1 && i <= cnt) {
				const float xv = __uint_as_float(((u32)p.x[en.x & 0xFFFF]) << 16);
				const float c1 = -xv * cg_dec((u32)en.y, p.base4 & 0xFFu), c2 = xv * __uint_as_float((u32)en.y << 16);
				const int rl = en.x >> 16;
#pragma unroll
				for (int r = 0; r < ROWS; ++r) { e1[r] += (rl == r) ? c1 : 0.f; e2[r] += (rl == r) ? c2 : 0.f; }
			}
		}
#pragma unroll
		for (int r = 0; r < ROWS; ++r) {
			float v1 = e1[r], v2 = e2[r];
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) { v1 += __shfl_xor_sync(0xffffffffu, v1, o); v2 += __shfl_xor_sync(0xffffffffu, v2, o); }
			if (lane == 0) { red[r][NWARP] = v1; red[r][NWARP + 1] = v2; }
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
			lw[r][j] = __ldg(reinterpret_cast<const uint4*>(p.L + e0));
			cw[r][j] = __ldg(reinterpret_cast<const uint2*>(p.C + e0 / 2));
		}
#pragma unroll
	for (int j = 0; j < PER; ++j) {
		if (p.x) asm volatile("griddepcontrol.wait;" ::: "memory");
		const u16* xp = p.x + j * 16 * NTH + 16 * tid;
		xv[j][0] = ldx128(xp);
		xv[j][1] = ldx128(xp + 8);
	}
	float acc[ROWS];
#pragma unroll
	for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
	for (int j = 0; j < PER; ++j) {
		float xf[16];
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const u32* xw = reinterpret_cast<const u32*>(&xv[j][h]);
#pragma unroll
			for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
		}
#pragma unroll
		for (int r = 0; r < ROWS; ++r) {
			const u32 lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
			const u32 cws[2] = {cw[r][j].x, cw[r][j].y};
			float v = acc[r];
#pragma unroll
			for (int g = 0; g < 2; ++g) {
				const u32 ha = cg_hib(cws[g] & 0x0F0F0F0Fu, p.base4), hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, p.base4);
				const u32 la = lws[2 * g], lb = lws[2 * g + 1];
				const u32 p01 = prmt(la, ha, 0x5140), p23 = prmt(la, ha, 0x7362), p45 = prmt(lb, hb, 0x5140), p67 = prmt(lb, hb, 0x7362);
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
		for (int q = 0; q < NWARP; ++q) v += red[tid][q];
		v += red[tid][NWARP];
		v += red[tid][NWARP + 1];
		p.out[r0 + tid] = f2bf(v);
	}
}
extern "C" __global__ void __launch_bounds__(160, 12) sm5_cgemv(const __grid_constant__ CGP p) { cgemv_body<1, 128, 4096>(p); }
"""

dlbf__s5_FAKE12 = 112


def _f12_window(e, width):
	hist = torch.bincount(e.flatten(), minlength=256).cpu()
	cs = torch.cat([torch.zeros(1, dtype=torch.long), hist.cumsum(0)])
	return max(range(1, 256 - width), key=lambda q: int(cs[q + width] - cs[q]))


def _f12_compress(w):
	u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	s, e, m = u >> 15, (u >> 7) & 0xFF, u & 0x7F
	elo = _f12_window(e, 16)
	c = e - elo
	esc = (c < 0) | (c > 15)
	c = torch.where(esc, torch.zeros_like(c), c)
	return {"lo": torch.where(esc, torch.zeros_like(u), ((c & 1) << 7) | m),
			"nib": torch.where(esc, torch.zeros_like(u), (s << 3) | (c >> 1)), "esc": esc, "u": u, "elo": elo}


def _f12_pack_nib8(nib):
	nib = nib.to(torch.int64)
	s, h = nib >> 3, nib & 7
	word = torch.zeros(nib.shape[:-1], dtype=torch.int64, device=nib.device)
	for b in range(4):
		word |= (h[..., b] | (s[..., b] << 7) | (h[..., 4 + b] << 4) | (s[..., 4 + (b + 3) % 4] << 3)) << (8 * b)
	return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)


def dlbf__s5_cg_compress(w, rows_per_cta):
	"""alygg77's cg_compress (Apache-2.0): row-major 12-bit planes L (low bytes), C (4-bit codes), per-CTA escape table"""
	n, k = w.shape
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	hi, low = bits >> 8, bits & 0xFF
	e71, sign = hi & 0x7F, hi >> 7
	hist = torch.bincount(e71.flatten(), minlength=128)
	win = torch.stack([hist[b:b + 8].sum() for b in range(128 - 8 + 1)])
	base = int(win.argmax())
	o = (e71 - base).clamp(0, 7)
	code = ((sign << 3) | o).to(torch.uint8)
	esc = (e71 < base) | (e71 > base + 7)
	g = code.view(n, k // 8, 8)
	C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
	L = low.to(torch.uint8).contiguous()
	rows, cols = esc.nonzero(as_tuple=True)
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


def _f32bits(v):
	return struct.unpack("<I", struct.pack("<f", v))[0]


class dlbf__s5__Mod(_Nvrtc):
	def __init__(self, src):
		super().__init__(src, "unps.cu", ["--use_fast_math"])

	def launch(self, name, grid, block, args, smem):
		self.run(name, grid, block, smem, args, pdl=name == "sm5_cgemv" or name.startswith("unps_"))


dlbf__s5_TCM = (1, 32, 1)


def dlbf__s5_kname(m, cfg):
	return "unps_%d_%d_%d_%d" % ((m,) + tuple(cfg))


def dlbf__s5_prepare_sm5(weights):
	st = {"ok": True, "kern": {}}
	src = dlbf__s5_SRC
	w = weights.get("unpooler")
	if w is not None and tuple(w.shape) == (8192, 4096) and w.dtype == torch.bfloat16 and w.is_cuda:
		ws = w[:1024].contiguous()
		ent = dlbf__e8_pack_tc(ws)
		if ent["E"] <= 16:
			sc = 2.0 ** (ent["elo"] - dlbf__s5_FAKE12)
			st["ent"] = ent
			rt, nw, mb = dlbf__s5_TCM
			for m in range(2, 9):
				name = dlbf__s5_kname(m, (rt, nw, mb))
				lb = f"{nw * 32}, {mb}" if mb else f"{nw * 32}"
				src += (f'extern "C" __global__ void __launch_bounds__({lb}) {name}(const __grid_constant__ PM q) '
						f'{{ unps_body<{rt}, {nw}, 4096, {m}, {ent["E"]}, {ent["w"].data_ptr()}ull, {ent["RB"]}u, '
						f'{_f32bits(sc)}u, {ent["fill"]}u>(q); }}\n')
				st["kern"][("unpooler", m)] = (name, 1024 // (16 * rt), nw * 32, (nw + 2 * ent["E"]) * rt * 16 * m * 4)
		st["cg"] = dlbf__s5_cg_compress(ws, 1)
		st["kern"][("unpooler", 1)] = ("sm5_cgemv", 1024, 160, 0)
	st["mod"] = dlbf__s5__Mod(src)
	return st


def dlbf__s5_run_sm5(x, config, state):
	if not state.get("ok"):
		return None
	layer, m = config.get("layer"), x.shape[0]
	e = state["kern"].get((layer, m))
	if e is None or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	name, grid, nt, smem = e
	if config.get("n") != 1024 or x.shape[1] != 4096:
		return None
	out = torch.empty((m, 1024), dtype=torch.bfloat16, device=x.device)
	if name == "sm5_cgemv":
		c = state["cg"]
		args = struct.pack("<QQQQQiI", c["L"].data_ptr(), c["C"].data_ptr(), x.data_ptr(), c["tab"].data_ptr(),
						   out.data_ptr(), c["pmax"], c["base4"])
	else:
		args = struct.pack("<QQii", x.data_ptr(), out.data_ptr(), m, 0)
	state["mod"].launch(name, grid, nt, args, smem)
	return out




dlbf__o3_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; u16* out; };
__device__ __forceinline__ void mbar_init(u32 b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void expect_tx(u32 b, u32 n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ bool mbar_try(u32 b, u32 ph) {
	u32 ok;
	asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) { while (!mbar_try(b, ph)) {} }
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 n, u32 bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3(u32 dst, const TMap* map, u32 bar, int c0, int c1, int c2) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
							 :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 a) {
	uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ u32 hi12(u32 x) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(0x87878787u), "n"(0x38383838)); return r;
}
__device__ __forceinline__ uint4 dec12(u32 L0, u32 L1, u32 nw) {
	const u32 hA = hi12(nw), hB = hi12(__funnelshift_r(nw, nw, 4));
	uint4 o;
	o.x = prmt(L0, hA, 0x5140); o.y = prmt(L0, hA, 0x7362);
	o.z = prmt(L1, hB, 0x5140); o.w = prmt(L1, hB, 0x7362);
	return o;
}
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ u32 pack_bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void keep(uint4& a) { asm volatile("" : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w) :: "memory"); }
__device__ __forceinline__ void keep(float& a) { asm volatile("" : "+f"(a) :: "memory"); }
__device__ __forceinline__ void wgmma16(float* d, const uint4 a, u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
			: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
__device__ __forceinline__ void wgmma32(float* d, const uint4 a, u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
			: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <int MT, int CI, int NB, int NG, int NF>
__device__ __forceinline__ void o3_item(float (&acc)[MT / 8][4], uint4 (&aw)[4 * CI], u32 wbase, u32 lo0, u64 dhi) {
	constexpr int BF = NF / NB;
	uint4 wv[NG];
#pragma unroll
	for (int q = 0; q < NG; ++q) wv[q] = lds128(wbase + q * 512);
	wg_wait0();
#pragma unroll
	for (int f = 0; f < 4 * CI; ++f) keep(aw[f]);
	const u32* wq = reinterpret_cast<const u32*>(&wv[0]);
#pragma unroll
	for (int bb = 0; bb < NB; ++bb) {
#pragma unroll
		for (int f = bb * BF; f < bb * BF + BF; ++f) aw[f] = dec12(wq[3 * f], wq[3 * f + 1], wq[3 * f + 2]);
		wg_fence();
#pragma unroll
		for (int f = bb * BF; f < bb * BF + BF; ++f) {
			const u64 desc = dhi | (u64)(lo0 + (u32)((f >> 2) * (MT * 8) + (f & 3) * 2));
			if constexpr (MT == 32) wgmma32(&acc[0][0], aw[f], desc); else wgmma16(&acc[0][0], aw[f], desc);
		}
	}
	wg_commit();
}
template <int MT, int NI, int NXP, u64 XQ, u64 XA, int NSH, int NB, u64 WA, u64 SA, int NEW, u32 SC>
__device__ __forceinline__ void o3_body(const P& p) {
	constexpr int CI = 16 / NI, KBP = 16 / NXP, NT8 = MT / 8, NO = NT8 / 2;
	constexpr int XB = MT * 2048, XPB = XB / NXP, IBW = CI * 1536, IB = 4 * IBW, PS = MT + 8, PB = 64 * PS * 4;
	constexpr int OW = XB, OPA = XB + NI * IB, OPB = OPA + PB, OX = OPB + PB, OE = OX + 8 * NO * 512;
	constexpr int OBAR = (OE + NEW * 4 + 15) & ~15;
	static_assert(NI * CI == 16 && (NSH == 0 || CI % 2 == 0) && (4 * CI) % NB == 0, "item geometry");
	extern __shared__ __align__(1024) unsigned char smraw[];
	const u32 s0 = (u32)__cvta_generic_to_shared(smraw);
	const u32 sb = (s0 + 1023u) & ~1023u;
	unsigned char* gb = smraw + (sb - s0);
	const u32 bars = sb + OBAR, ebar = bars + 8 * NI, pbar = ebar + 8;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
	float* pa = reinterpret_cast<float*>(gb + OPA);
	float* pbp = reinterpret_cast<float*>(gb + OPB);
	if (warp == 8) {
		if (lane == 0) {
			for (int i = 0; i < NI + 1; ++i) mbar_init(bars + 8 * i, 1);
			mbar_init(pbar, 32);
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
			asm volatile("griddepcontrol.wait;" ::: "memory");
			asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
			const u8* wb; asm("mov.u64 %0, %1;" : "=l"(wb) : "n"(WA));
			const u8* eb; asm("mov.u64 %0, %1;" : "=l"(eb) : "n"(SA));
			expect_tx(ebar, NEW * 4);
			bulk_g2s(sb + OE, eb + (size_t)cta * (NEW * 4), NEW * 4, ebar);
#pragma unroll
			for (int i = 0; i <= NI; ++i) {
#pragma unroll
				for (int q = 0; q < NXP; ++q)
					if ((int)((XQ >> (5 * q)) & 31ull) == i) tma3(sb + q * XPB, &p.xmap, bars + 8 * (int)((XA >> (5 * q)) & 31ull), 0, 0, q * KBP);
				if (i < NI) {
					int xb = 0;
#pragma unroll
					for (int q = 0; q < NXP; ++q) xb += (int)((XA >> (5 * q)) & 31ull) == i ? XPB : 0;
					expect_tx(bars + 8 * i, IB + xb);
					bulk_g2s(sb + OW + i * IB, wb + ((size_t)i * 128 + cta) * IB, IB, bars + 8 * i);
				}
			}
		}
		__syncthreads();
#pragma unroll 1
		for (int o = lane * 4; o < 2 * 64 * PS; o += 128) *reinterpret_cast<float4*>(pa + o) = make_float4(0.f, 0.f, 0.f, 0.f);
		__syncwarp();
		mbar_wait(ebar, 0);
		const u32* esl = reinterpret_cast<const u32*>(gb + OE);
		const int n = (int)esl[0];
		int e = 0;
#pragma unroll 1
		for (int q = 0; q < NXP; ++q) {
			mbar_wait(bars + 8 * (int)((XA >> (5 * q)) & 31ull), 0);
#pragma unroll 1
			for (; e < n; ++e) {
				const u32 en = esl[1 + e];
				const int k = (int)(en >> 22), row = (int)((en >> 16) & 63);
				if (k >= (q + 1) * KBP * 64) break;
				if (lane < MT) {
					const u16 xv = *reinterpret_cast<const u16*>(gb + (k >> 6) * (MT * 128) + lane * 128 + ((((k >> 3) & 7) ^ (lane & 7)) << 4) + (k & 7) * 2);
					const float xf = __uint_as_float(((u32)xv) << 16);
					pa[row * PS + lane] += xf * -3.0517578125e-05f;
					pbp[row * PS + lane] += xf * __uint_as_float(en << 16);
				}
			}
		}
		__syncwarp();
		mbar_arrive(pbar);
		return;
	}
	__syncthreads();
	u16* outp = p.out;
	asm volatile("" : "+l"(outp));
	if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
	if (tid == 0) asm volatile("st.global.b32 [%0], %1;" :: "l"(outp + cta * 64), "r"(0u) : "memory");
	const int rg = warp & 3, ks = warp >> 2, g = lane >> 2, t = lane & 3;
	float acc[NT8][4];
#pragma unroll
	for (int j = 0; j < NT8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
	uint4 aw[4 * CI];
#pragma unroll
	for (int f = 0; f < 4 * CI; ++f) aw[f] = make_uint4(0, 0, 0, 0);
	const u64 dhi = ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
	int xdone = 0;
	auto wait_item = [&](int i) {
		mbar_wait(bars + 8 * i, 0);
		const int q1 = (i * CI + CI - 1) / KBP;
		for (int q = xdone > (i * CI) / KBP ? xdone : (i * CI) / KBP; q <= q1; ++q) {
			const int b = (int)((XA >> (5 * q)) & 31ull);
			if (b != i) mbar_wait(bars + 8 * b, 0);
		}
		xdone = q1 + 1;
	};
	const u32 wrow = sb + OW + rg * IBW + lane * 16;
	const u32 lox = (1u << 16) | ((sb >> 4) & 0x3FFFu);
#pragma unroll 1
	for (int i = ks; i < NI - NSH; i += 2) {
		wait_item(i);
		o3_item<MT, CI, NB, 3 * CI, 4 * CI>(acc, aw, wrow + (u32)i * IB, lox + (u32)i * (CI * MT * 8), dhi);
	}
#pragma unroll 1
	for (int i = NI - NSH; i < NI; ++i) {
		wait_item(i);
		o3_item<MT, CI, NB, 3 * CI / 2, 2 * CI>(acc, aw, wrow + (u32)i * IB + (u32)(ks * (3 * CI / 2)) * 512,
																						lox + (u32)i * (CI * MT * 8) + (u32)(ks * (CI / 2)) * (MT * 8), dhi);
	}
	wg_wait0();
#pragma unroll
	for (int f = 0; f < 4 * CI; ++f) keep(aw[f]);
#pragma unroll
	for (int j = 0; j < NT8; ++j)
#pragma unroll
		for (int e = 0; e < 4; ++e) keep(acc[j][e]);
	mbar_wait(pbar, 0);
	float2 pl[NO][4];
#pragma unroll
	for (int o = 0; o < NO; ++o) {
		const int row = rg * 16 + g, tok = 8 * (ks * NO + o) + 2 * t;
		pl[o][0] = *reinterpret_cast<const float2*>(pa + row * PS + tok); pl[o][1] = *reinterpret_cast<const float2*>(pa + (row + 8) * PS + tok);
		pl[o][2] = *reinterpret_cast<const float2*>(pbp + row * PS + tok); pl[o][3] = *reinterpret_cast<const float2*>(pbp + (row + 8) * PS + tok);
	}
	float fin[NO][4];
	{
		const u32 own = sb + OX + (rg * 2 + ks) * (NO * 512), oth = sb + OX + (rg * 2 + (ks ^ 1)) * (NO * 512);
#pragma unroll
		for (int o = 0; o < NO; ++o) {
			float v[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) { v[e] = ks ? acc[o][e] : acc[NO + o][e]; fin[o][e] = ks ? acc[NO + o][e] : acc[o][e]; }
			asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(own + (o * 32 + lane) * 16), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
		}
		bar_named(2 + rg, 64);
#pragma unroll
		for (int o = 0; o < NO; ++o) {
			float4 v;
			asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(oth + (o * 32 + lane) * 16) : "memory");
			fin[o][0] += v.x; fin[o][1] += v.y; fin[o][2] += v.z; fin[o][3] += v.w;
		}
	}
	const float sc = __uint_as_float(SC);
	const bool odd = (g & 1) != 0;
#pragma unroll
	for (int o = 0; o < NO; ++o) {
		const int row = rg * 16 + g, tok = 8 * (ks * NO + o) + 2 * t;
		const float o00 = fmaf(fin[o][0] + pl[o][0].x, sc, pl[o][2].x), o01 = fmaf(fin[o][1] + pl[o][0].y, sc, pl[o][2].y);
		const float o10 = fmaf(fin[o][2] + pl[o][1].x, sc, pl[o][3].x), o11 = fmaf(fin[o][3] + pl[o][1].y, sc, pl[o][3].y);
		const float r0 = __shfl_xor_sync(0xffffffffu, odd ? o00 : o01, 4);
		const float r1 = __shfl_xor_sync(0xffffffffu, odd ? o10 : o11, 4);
		const u32 w0 = odd ? pack_bf2(r0, o01) : pack_bf2(o00, r0);
		const u32 w1 = odd ? pack_bf2(r1, o11) : pack_bf2(o10, r1);
		u16* dst = outp + (size_t)(tok + (odd ? 1 : 0)) * 8192 + cta * 64 + row - (odd ? 1 : 0);
		asm volatile("st.global.b32 [%0], %1;" :: "l"(dst), "r"(w0) : "memory");
		asm volatile("st.global.b32 [%0], %1;" :: "l"(dst + 8), "r"(w1) : "memory");
	}
}
"""


dlbf__o3_CFG = {32: (8, 4, 1, 0, 1)}
dlbf__o3_FAKE12 = 112
dlbf__o3_ESC_CAP = 252


def dlbf__o3__pack_nib8(nib):
	nib = nib.to(torch.int64)
	s, h = nib >> 3, nib & 7
	word = torch.zeros(nib.shape[:-1], dtype=torch.int64, device=nib.device)
	for b in range(4):
		word |= (h[..., b] | (s[..., b] << 7) | (h[..., 4 + b] << 4) | (s[..., 4 + (b + 3) % 4] << 3)) << (8 * b)
	return word


def dlbf__o3__pack_w(f, ni):
	ci = 16 // ni
	dev = f["lo"].device
	ar = lambda v: torch.arange(v, device=dev)
	g, t = ar(32) // 4, ar(32) % 4
	rr = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
	ko = torch.stack([2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9], 1)
	J = 4 * ci
	row = ar(128).view(1, 128, 1, 1, 1, 1) * 64 + ar(4).view(1, 1, 4, 1, 1, 1) * 16 + rr.view(1, 1, 1, 32, 1, 8)
	kk = ar(ni).view(ni, 1, 1, 1, 1, 1) * (64 * ci) + ar(J).view(1, 1, 1, 1, J, 1) * 16 + ko.view(1, 1, 1, 32, 1, 8)
	row, kk = torch.broadcast_tensors(row, kk)
	lo = f["lo"][row, kk].to(torch.int64)
	L0 = lo[..., 0] | (lo[..., 1] << 8) | (lo[..., 2] << 16) | (lo[..., 3] << 24)
	L1 = lo[..., 4] | (lo[..., 5] << 8) | (lo[..., 6] << 16) | (lo[..., 7] << 24)
	words = torch.stack([L0, L1, dlbf__o3__pack_nib8(f["nib"][row, kk])], -1).reshape(ni, 128, 4, 32, 3 * ci, 4)
	words = words.permute(0, 1, 2, 4, 3, 5).reshape(-1)
	return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous().view(torch.uint8)


def dlbf__o3__pack_esc(f):
	esc = f["esc"]
	rows, ks = esc.nonzero(as_tuple=True)
	ctas = rows // 64
	cnt = torch.bincount(ctas, minlength=128)
	nmax = int(cnt.max()) if len(rows) else 0
	if nmax > dlbf__o3_ESC_CAP:
		raise ValueError(f"{nmax} escapes in one CTA (cap {dlbf__o3_ESC_CAP})")
	new = max(4, (1 + nmax + 3) // 4 * 4)
	tab = torch.zeros((128, new), dtype=torch.int64, device=esc.device)
	tab[:, 0] = cnt
	if len(rows):
		first = torch.zeros(129, dtype=torch.int64, device=esc.device)
		first[1:] = torch.cumsum(cnt, 0)
		o = torch.argsort(ctas * 2048 + ks, stable=True)
		rank = torch.arange(len(o), device=esc.device) - first[ctas[o]]
		tab[ctas[o], 1 + rank] = (ks[o].to(torch.int64) << 22) | ((rows[o] % 64) << 16) | f["u"][rows[o], ks[o]].to(torch.int64)
	return torch.where(tab >= 2 ** 31, tab - 2 ** 32, tab).to(torch.int32).contiguous(), new


def dlbf__o3__xq(ni, xpos, nxp):
	ci, kbp, xq, xa = 16 // ni, 16 // nxp, 0, 0
	for q in range(nxp):
		i = (q * kbp) // ci
		xq |= min(ni, i + xpos) << (5 * q)
		xa |= i << (5 * q)
	return xq, xa


def dlbf__o3__smem(mt, ni, new):
	xb, pb = mt * 2048, 64 * (mt + 8) * 4
	oe = xb + 16 * 6144 + 2 * pb + 8 * (mt // 16) * 512
	return 1024 + ((oe + new * 4 + 15) & ~15) + 8 * (ni + 2)


class dlbf__o3__Module(_Nvrtc):
	def __init__(self, src):
		super().__init__(src, "o3.cu")

	def launch(self, f, smem, args):
		self.run(f, 128, 288, smem, args, pdl=True)


def dlbf__o3_prepare_o3(weights):
	st = {"ent": {}, "tm": {}}
	try:
		w = weights["o"]
		if tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16:
			return st
		f = _f12_compress(w)
		esc, new = dlbf__o3__pack_esc(f)
		sc = struct.unpack("<I", struct.pack("<f", 2.0 ** (f["elo"] - dlbf__o3_FAKE12)))[0]
		st["esc"] = esc
		src, blobs = dlbf__o3_SRC, {}
		for m, (ni, nxp, xpos, nsh, nb) in dlbf__o3_CFG.items():
			if ni not in blobs:
				blobs[ni] = dlbf__o3__pack_w(f, ni)
			xq, xa = dlbf__o3__xq(ni, xpos, nxp)
			kn = f"o3_o_{m}"
			src += (f'extern "C" __global__ void __launch_bounds__(288, 1) {kn}(const __grid_constant__ P p) '
					f'{{ o3_body<{m}, {ni}, {nxp}, {xq}ull, {xa}ull, {nsh}, {nb}, {blobs[ni].data_ptr()}ull, '
					f'{esc.data_ptr()}ull, {new}, {sc}u>(p); }}\n')
			st["ent"][m] = dict(kn=kn, smem=dlbf__o3__smem(m, ni, new), kbp=16 // nxp)
		st["blobs"] = blobs
		st["mod"] = dlbf__o3__Module(src)
		for e in st["ent"].values():
			e["f"] = st["mod"].func(e["kn"], e["smem"])
		for m, e in list(st["ent"].items()):
			gen = torch.Generator(device="cuda").manual_seed(1234 + m)
			x = torch.randn((m, 1024), generator=gen, device="cuda").to(torch.bfloat16)
			out = dlbf__o3_run_o3(x, {"m": m, "n": 8192, "k": 1024, "layer": "o"}, st)
			ref = x.float() @ w.float().T
			err = float((out.float() - ref).norm() / ref.norm())
			if not err < 5e-3:
				print(f"[o3] self-test failed for m={m}: rel err {err:.3e}", flush=True)
				del st["ent"][m]
		torch.cuda.synchronize()
	except Exception as ex:
		print(f"[o3] prepare failed, base keeps every shape: {type(ex).__name__}: {ex}", flush=True)
		st["ent"] = {}
	return st


def dlbf__o3_run_o3(x, config, state):
	m = config["m"]
	e = state["ent"].get(m)
	if (e is None or config["layer"] != "o" or config["n"] != 8192 or x.dtype != torch.bfloat16 or x.shape != (m, 1024)
			or not x.is_contiguous() or x.data_ptr() % 16):
		return None
	key = (x.data_ptr(), m)
	tm = state["tm"].get(key)
	if tm is None:
		if len(state["tm"]) > 256:
			state["tm"].clear()
		tm = state["tm"][key] = _tmap_x3d(x.data_ptr(), m, 1024, m, e["kbp"])
	out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
	state["mod"].launch(e["f"], e["smem"], tm + struct.pack("<Q", out.data_ptr()))
	return out




dlbf__e8_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned long long u64;
struct PM { const u16* x; u16* out; int M; int pad; };
""" + _CU_F12_LDG + r"""__device__ __forceinline__ u16 f2bf(float v) { u16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ void mma4(float* d, const uint4 a, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hi12(u32 x, u32 M87) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(M87), "n"(0x38383838)); return r;
}
""" + _CU_DECODE12F + r"""
template <unsigned long long WA, int K, int N, int NW, int BW, int BX, int E, unsigned RB, unsigned SC, unsigned ISC, bool UNION = false>
__device__ __forceinline__ void m8_body(const PM& q) {
	const int tile_index = UNION ? (int)(blockIdx.x / 2) : (int)blockIdx.x;
	constexpr int S = K / 16, SW = S / NW, NU = SW / 4, NS = 16 * E;
	static_assert(SW % 4 == 0, "steps per warp: multiple of 4");
	__shared__ float red[NW][8][17];
	__shared__ float escA[8][NS], escB[8][NS];
	const u8* wb; asm("mov.u64 %0, %1;" : "=l"(wb) : "n"(WA));
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3;
	const u8* tb = wb + (size_t)tile_index * RB;
	if (UNION) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (wid == NW) {
		const int M = q.M;
		if (UNION) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
		for (int i = lane; i < NS; i += 32) {
			const u32 es = ldg32(tb + (size_t)(S / 2 + S / 4) * 512 + i * 4);
			const float tv = __uint_as_float(es << 16);
			const float dl = fmaf(tv, __uint_as_float(ISC), -__uint_as_float(0x38000000u));
			const int k = es >> 16;
#pragma unroll
			for (int tok = 0; tok < 8; ++tok) {
				const float xv = (dl != 0.f && tok < M) ? bf2f(ldx16(q.x + (size_t)tok * K + k)) : 0.f;
				escA[tok][i] = xv * -3.0517578125e-05f;
				escB[tok][i] = xv * tv;
			}
		}
	} else {
		const u32 M87 = 0x87878787u;
		const u8* lob = tb + (size_t)(wid * (SW / 2)) * 512 + lane * 16;
		const u8* nbb = tb + (size_t)(S / 2 + wid * NU) * 512 + lane * 16;
		const int M = q.M;
		const u16* xr = q.x + (size_t)(g < M ? g : 0) * K + wid * SW * 16 + t * 8;
		uint4 wl[BW][2], wn[BW], xv[BX][2];
#define M8_LDW(u) { const int s_ = (u) % BW;                         \
			wl[s_][0] = ldg128(lob + (size_t)(2 * (u)) * 512);              \
			wl[s_][1] = ldg128(lob + (size_t)(2 * (u) + 1) * 512);          \
			wn[s_] = ldg128(nbb + (size_t)(u) * 512); }
#define M8_LDX(u) { const int s_ = (u) % BX;                         \
			xv[s_][0] = ldx128(xr + 64 * (u)); xv[s_][1] = ldx128(xr + 64 * (u) + 32); }
#pragma unroll
		for (int u = 0; u < BW - 1; ++u) M8_LDW(u);
		if (UNION && q.M) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
		for (int u = 0; u < BX - 1; ++u) M8_LDX(u);
		float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int u = 0; u < NU; ++u) {
			if (u + BW - 1 < NU) M8_LDW(u + BW - 1);
			if (u + BX - 1 < NU) M8_LDX(u + BX - 1);
			const int s = u % BW, sx = u % BX;
			mma4(a0, decode12f(wl[s][0].x, wl[s][0].y, wn[s].x, M87), xv[sx][0].x, xv[sx][0].y);
			mma4(a1, decode12f(wl[s][0].z, wl[s][0].w, wn[s].y, M87), xv[sx][0].z, xv[sx][0].w);
			mma4(a0, decode12f(wl[s][1].x, wl[s][1].y, wn[s].z, M87), xv[sx][1].x, xv[sx][1].y);
			mma4(a1, decode12f(wl[s][1].z, wl[s][1].w, wn[s].w, M87), xv[sx][1].z, xv[sx][1].w);
		}
#undef M8_LDW
#undef M8_LDX
		red[wid][2 * t][g] = a0[0] + a1[0];
		red[wid][2 * t + 1][g] = a0[1] + a1[1];
		red[wid][2 * t][g + 8] = a0[2] + a1[2];
		red[wid][2 * t + 1][g + 8] = a0[3] + a1[3];
	}
	__syncthreads();
	if (tid < 128) {
		const int tok = tid >> 4, row = tid & 15;
		float s = 0.f;
#pragma unroll
		for (int w = 0; w < NW; ++w) s += red[w][tok][row];
#pragma unroll
		for (int e = 0; e < E; ++e) s += escA[tok][row * E + e];
		s *= __uint_as_float(SC);
#pragma unroll
		for (int e = 0; e < E; ++e) s += escB[tok][row * E + e];
		if (tok < q.M) q.out[(size_t)tok * N + (size_t)tile_index * 16 + row] = f2bf(s);
	}
}
struct PMR { PM p; const float *xr, *wr; float *yr; };
__device__ __forceinline__ void m8_router(
		const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (threadIdx.x >= 512) return;
	const int expert = blockIdx.x / 2;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const float* row = w + (size_t)expert * 8192;
#pragma unroll
	for (int k = tid * 4; k < 8192; k += 2048) asm volatile("prefetch.global.L2 [%0];" :: "l"(row + k));
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
	for (int k = tid * 4; k < 8192; k += 2048) {
		const float4 b = *(const float4*)(row + k);
#pragma unroll
		for (int t = 0; t < 8; ++t) if (t < m) {
			const uint4 au = ldx128(x + (size_t)t * 8192 + k);
			const float4 a = make_float4(__uint_as_float(au.x), __uint_as_float(au.y), __uint_as_float(au.z), __uint_as_float(au.w));
			acc[t] = fmaf(a.x, b.x, acc[t]);
			acc[t] = fmaf(a.y, b.y, acc[t]);
			acc[t] = fmaf(a.z, b.z, acc[t]);
			acc[t] = fmaf(a.w, b.w, acc[t]);
		}
	}
#pragma unroll
	for (int t = 0; t < 8; ++t) {
#pragma unroll
		for (int d = 16; d; d >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], d);
	}
	__shared__ float partial[16][8];
	if (lane == 0) {
#pragma unroll
		for (int t = 0; t < 8; ++t) partial[warp][t] = acc[t];
	}
	asm volatile("bar.sync 2, 512;" ::: "memory");
	if (warp < m) {
		float v = lane < 16 ? partial[lane][warp] : 0.f;
#pragma unroll
		for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
		if (lane == 0) out[(size_t)warp * 256 + expert] = v;
	}
}
struct PMD { PM p; const float* xr; float* part; };
__device__ __forceinline__ void dp_split2(u32 a, u32 b, u32& h, u32& m, u32& l) {
	const float x0 = __uint_as_float(a), x1 = __uint_as_float(b);
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));
	const float r0 = x0 - __uint_as_float(h << 16), r1 = x1 - __uint_as_float(h & 0xffff0000u);
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(m) : "f"(r1), "f"(r0));
	const float q0 = r0 - __uint_as_float(m << 16), q1 = r1 - __uint_as_float(m & 0xffff0000u);
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(l) : "f"(q1), "f"(q0));
}
template <unsigned long long WA, int K, int N, int NW, int BW, int BX, int E, unsigned RB, unsigned SC, unsigned ISC,
					unsigned long long RWA, int NR>
__device__ __forceinline__ void dp_body(const PMD& Q) {
	const PM& q = Q.p;
	const int tile_index = (int)blockIdx.x;
	constexpr int S = K / 16, SW = S / NW, NU = SW / 4, NS = 16 * E, NT = NU + NR;
	static_assert(SW % 4 == 0, "steps per warp: multiple of 4");
	static_assert(NW * 32 * NR == K / 8, "router: 8 k slices of NW warps x NR units x 32 k");
	__shared__ float red[NW][8][17];
	__shared__ float rred[NW][8][9];
	__shared__ float escA[8][NS], escB[8][NS];
	const u8* wb; asm("mov.u64 %0, %1;" : "=l"(wb) : "n"(WA));
	const u8* rb0; asm("mov.u64 %0, %1;" : "=l"(rb0) : "n"(RWA));
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3;
	const int grp = tile_index >> 3, kc = tile_index & 7;
	const u8* tb = wb + (size_t)tile_index * RB;
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (wid == NW) {
		const int M = q.M;
		asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
		for (int i = lane; i < NS; i += 32) {
			const u32 es = ldg32(tb + (size_t)(S / 2 + S / 4) * 512 + i * 4);
			const float tv = __uint_as_float(es << 16);
			const float dl = fmaf(tv, __uint_as_float(ISC), -__uint_as_float(0x38000000u));
			const int k = es >> 16;
#pragma unroll
			for (int tok = 0; tok < 8; ++tok) {
				const float xv = (dl != 0.f && tok < M) ? bf2f(ldx16(q.x + (size_t)tok * K + k)) : 0.f;
				escA[tok][i] = xv * -3.0517578125e-05f;
				escB[tok][i] = xv * tv;
			}
		}
	} else {
		const u32 M87 = 0x87878787u;
		const u8* lob = tb + (size_t)(wid * (SW / 2)) * 512 + lane * 16;
		const u8* nbb = tb + (size_t)(S / 2 + wid * NU) * 512 + lane * 16;
		const u8* rwb = rb0 + (size_t)((tile_index * NW + wid) * (2 * NR)) * 512 + lane * 16;
		const int M = q.M;
		const u16* xr = q.x + (size_t)(g < M ? g : 0) * K + wid * SW * 16 + t * 8;
		const float* xf = Q.xr + (size_t)(g < M ? g : 0) * K + kc * (K / 8) + wid * (32 * NR) + 4 * t;
		uint4 wl[BW][2], wn[BW], xv[BX][2];
#define DP_LDW(u) { const int s_ = (u) % BW;                                  \
			if ((u) >= NU) { const int r_ = (u) - NU;                               \
				wl[s_][0] = ldg128(rwb + (size_t)(2 * r_) * 512);                     \
				wl[s_][1] = ldg128(rwb + (size_t)(2 * r_ + 1) * 512); }               \
			else { const int p_ = (u);                                         \
				wl[s_][0] = ldg128(lob + (size_t)(2 * p_) * 512);                     \
				wl[s_][1] = ldg128(lob + (size_t)(2 * p_ + 1) * 512);                 \
				wn[s_] = ldg128(nbb + (size_t)p_ * 512); } }
#define DP_LDX(u) { const int s_ = (u) % BX;                                  \
			if ((u) >= NU) { const int r_ = (u) - NU;                               \
				xv[s_][0] = ldx128(xf + 32 * r_); xv[s_][1] = ldx128(xf + 32 * r_ + 16); } \
			else { const int p_ = (u);                                         \
				xv[s_][0] = ldx128(xr + 64 * p_); xv[s_][1] = ldx128(xr + 64 * p_ + 32); } }
#pragma unroll
		for (int u = 0; u < BW - 1; ++u) DP_LDW(u);
		if (q.M) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
		for (int u = 0; u < BX - 1; ++u) DP_LDX(u);
		float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f}, ra[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int u = 0; u < NT; ++u) {
			if (u + BW - 1 < NT) DP_LDW(u + BW - 1);
			if (u + BX - 1 < NT) DP_LDX(u + BX - 1);
			const int s = u % BW, sx = u % BX;
			if ((u) >= NU) {
#pragma unroll
				for (int j = 0; j < 2; ++j) {
					u32 h0, m0, l0, h1, m1, l1;
					dp_split2(xv[sx][j].x, xv[sx][j].y, h0, m0, l0);
					dp_split2(xv[sx][j].z, xv[sx][j].w, h1, m1, l1);
					mma4(ra, wl[s][j], l0, l1);
					mma4(ra, wl[s][j], m0, m1);
					mma4(ra, wl[s][j], h0, h1);
				}
			} else {
				mma4(a0, decode12f(wl[s][0].x, wl[s][0].y, wn[s].x, M87), xv[sx][0].x, xv[sx][0].y);
				mma4(a1, decode12f(wl[s][0].z, wl[s][0].w, wn[s].y, M87), xv[sx][0].z, xv[sx][0].w);
				mma4(a0, decode12f(wl[s][1].x, wl[s][1].y, wn[s].z, M87), xv[sx][1].x, xv[sx][1].y);
				mma4(a1, decode12f(wl[s][1].z, wl[s][1].w, wn[s].w, M87), xv[sx][1].z, xv[sx][1].w);
			}
		}
#undef DP_LDW
#undef DP_LDX
		red[wid][2 * t][g] = a0[0] + a1[0];
		red[wid][2 * t + 1][g] = a0[1] + a1[1];
		red[wid][2 * t][g + 8] = a0[2] + a1[2];
		red[wid][2 * t + 1][g + 8] = a0[3] + a1[3];
		rred[wid][2 * t][g] = ra[0] + ra[2];
		rred[wid][2 * t + 1][g] = ra[1] + ra[3];
	}
	__syncthreads();
	if (tid < 128) {
		const int tok = tid >> 4, row = tid & 15;
		float s = 0.f;
#pragma unroll
		for (int w = 0; w < NW; ++w) s += red[w][tok][row];
#pragma unroll
		for (int e = 0; e < E; ++e) s += escA[tok][row * E + e];
		s *= __uint_as_float(SC);
#pragma unroll
		for (int e = 0; e < E; ++e) s += escB[tok][row * E + e];
		if (tok < q.M) q.out[(size_t)tok * N + (size_t)tile_index * 16 + row] = f2bf(s);
	} else if (tid < 192) {
		const int i = tid - 128, tok = i >> 3, e = i & 7;
		float s = 0.f;
#pragma unroll
		for (int w = 0; w < NW; ++w) s += rred[w][tok][e];
		if (tok < q.M) Q.part[((size_t)kc * 8 + tok) * 256 + grp * 8 + e] = s;
	}
}
"""

dlbf__e8_FAKE12 = 112
dlbf__e8_DP = 2
dlbf__e8_LAYER_NK = {"pooler": (4096, 8192)}

dlbf__e8_CFG = {"pooler": (16, 3, 2, 2)}
dlbf__e8_EMAX = 32


class dlbf__e8__Mod(_Nvrtc):
	def __init__(self, src, name="m8.cu"):
		super().__init__(src, name, ["--use_fast_math"])

	def launch(self, name, grid, block, args):
		self.run(name, grid, block, 0, args, pdl=name in ("m8_pool_router", "m8_dp_pool_router"))


def _f12_row_slots(f, E):
	esc, u = f["esc"], f["u"]
	n = esc.shape[0]
	cnt = esc.sum(1)
	slots = torch.full((n, E), f["elo"] << 7, dtype=torch.int64, device=esc.device)
	nn, kk = esc.nonzero(as_tuple=True)
	if len(nn):
		first = torch.zeros(n + 1, dtype=torch.int64, device=esc.device)
		first[1:] = torch.cumsum(cnt, 0)
		rank = torch.arange(len(nn), device=esc.device) - first[nn]
		slots[nn, rank] = (kk.to(torch.int64) << 16) | u[nn, kk].to(torch.int64)
	return torch.where(slots >= 2 ** 31, slots - 2 ** 32, slots).to(torch.int32)


def dlbf__e8_pack_tc(w, align=128):
	n, k = w.shape
	assert n % 16 == 0 and k % 64 == 0
	f = _f12_compress(w)
	E = max(1, int(f["esc"].sum(1).max()))
	S, T = k // 16, n // 16
	dev = w.device
	st = torch.arange(S, device=dev)
	ln = torch.arange(32, device=dev)
	g, t = ln // 4, ln % 4
	k0 = (32 * (st // 2))[:, None] + (8 * t)[None, :] + (4 * (st % 2))[:, None]
	rr = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
	kk = k0[:, :, None] + torch.tensor([0, 1, 0, 1, 2, 3, 2, 3], device=dev)[None, None, :]
	rows = (torch.arange(T, device=dev)[:, None, None, None] * 16 + rr[None, None, :, :]).expand(T, S, 32, 8)
	kidx = kk[None].expand(T, S, 32, 8)
	lo_g = f["lo"][rows, kidx].to(torch.uint8)
	cw = _f12_pack_nib8(f["nib"][rows, kidx])
	lo_p = lo_g.view(T, S // 2, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(T, S // 2 * 512)
	cd_q = cw.contiguous().view(torch.uint8).view(T, S // 4, 4, 32, 4).permute(0, 1, 3, 2, 4).reshape(T, S // 4 * 512)
	sl = _f12_row_slots(f, E).view(T, 16 * E).contiguous().view(torch.uint8).view(T, 64 * E)
	blob = torch.cat([lo_p, cd_q, sl], 1)
	pad = (-blob.shape[1]) % align
	if pad:
		blob = torch.cat([blob, torch.zeros((T, pad), dtype=torch.uint8, device=dev)], 1)
	blob = blob.contiguous()
	return {"w": blob.view(-1), "E": E, "RB": blob.shape[1], "n": n, "k": k, "elo": f["elo"], "fake": dlbf__e8_FAKE12,
			"n_esc": int(f["esc"].sum()), "fill": f["elo"] << 7}


def dlbf__e8__kernel_src(name, ent, cfg):
	NW, BW, BX, MB = cfg
	sc = 2.0 ** (ent["elo"] - ent["fake"])
	nt = 32 * (NW + 1)
	plain = (f'extern "C" __global__ void __launch_bounds__({nt}, {MB}) {name}(const __grid_constant__ PM q) '
			f'{{ m8_body<{ent["w"].data_ptr()}ull,{ent["k"]},{ent["n"]},{NW},{BW},{BX},{ent["E"]},{ent["RB"]}u,'
			f'{_f32bits(sc)}u,{_f32bits(1.0 / sc)}u>(q); }}\n')
	fused = (f'extern "C" __global__ void __launch_bounds__({nt}, {MB}) m8_pool_router(const __grid_constant__ PMR q) '
			 f'{{ if(blockIdx.x & 1) m8_router(q.xr,q.wr,q.yr,q.p.M); '
			 f'else m8_body<{ent["w"].data_ptr()}ull,{ent["k"]},{ent["n"]},{NW},{BW},{BX},{ent["E"]},{ent["RB"]}u,'
			 f'{_f32bits(sc)}u,{_f32bits(1.0 / sc)}u,true>(q.p); }}\n')
	return plain + fused


def dlbf__e8_prepare_m8(weights, cfg=None):
	try:
		return dlbf__e8__prepare(weights, dict(dlbf__e8_CFG if cfg is None else cfg))
	except Exception as ex:
		print(f"[m8] prepare failed, base keeps every shape: {type(ex).__name__}: {ex}", flush=True)
		return {"ents": {}}


def dlbf__e8__prepare(weights, cfgs):
	st = {"ents": {}}
	src = dlbf__e8_SRC
	for layer, cfg in cfgs.items():
		w = weights.get(layer)
		if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != dlbf__e8_LAYER_NK[layer]:
			continue
		ent = dlbf__e8_pack_tc(w.contiguous())
		if ent["E"] > dlbf__e8_EMAX:
			continue
		ent["name"] = f"m8_{layer}"
		ent["nt"] = 32 * (cfg[0] + 1)
		src += dlbf__e8__kernel_src(ent["name"], ent, cfg)
		if layer == "pooler" and dlbf__e8_DP and weights.get("router") is not None:
			ent["rpk"] = dlbf__e8_pack_router(weights["router"])
			src += dlbf__e8__dp_src(ent, cfg)
		st["ents"][layer] = ent
	if st["ents"]:
		st["mod"] = dlbf__e8__Mod(src)

		for layer, ent in list(st["ents"].items()):
			g = torch.Generator(device="cuda").manual_seed(4321)
			x = torch.randn((8, ent["k"]), generator=g, device="cuda").to(torch.bfloat16)
			out = dlbf__e8__launch(x, 8, ent, st)
			ref = x.float() @ weights[layer].float().T
			err = float((out.float() - ref).norm() / ref.norm())
			if not err < 5e-3:
				print(f"[m8] self-test failed for {layer}: rel err {err:.3e}", flush=True)
				del st["ents"][layer]
		ent = st["ents"].get("pooler")
		if ent is not None and "rpk" in ent:
			try:
				st["dp"] = dlbf__e8__dp_selftest(ent, st, weights)
			except Exception as ex:
				print(f"[m8 dp] disabled: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
		torch.cuda.synchronize()
	return st


def dlbf__e8_pack_router(w):
	w = w.float().contiguous()
	hi = w.to(torch.bfloat16)
	lo = (w - hi.float()).to(torch.bfloat16)
	H, L = (x.view(torch.int16).view(32, 8, 8, 16, 4, 4, 4).permute(0, 2, 3, 4, 1, 5, 6) for x in (hi, lo))
	return torch.stack([H[..., 0:2], L[..., 0:2], H[..., 2:4], L[..., 2:4]], dim=-2).reshape(-1).contiguous()


def dlbf__e8__dp_src(ent, cfg):
	NW, BW, BX, MB = cfg
	sc = 2.0 ** (ent["elo"] - ent["fake"])
	return (f'extern "C" __global__ void __launch_bounds__({32 * (NW + 1)}, {MB}) m8_dp_pool_router(const __grid_constant__ PMD q) '
			f'{{ dp_body<{ent["w"].data_ptr()}ull,{ent["k"]},{ent["n"]},{NW},{BW},{BX},{ent["E"]},{ent["RB"]}u,'
			f'{_f32bits(sc)}u,{_f32bits(1.0 / sc)}u,{ent["rpk"].data_ptr()}ull,{dlbf__e8_DP}>(q); }}\n')


def dlbf__e8__dp_launch(h, hr, pooled, part, st):
	st["mod"].launch("m8_dp_pool_router", 256, st["ents"]["pooler"]["nt"],
					 struct.pack("<QQiiQQ", h.data_ptr(), pooled.data_ptr(), 8, 0, hr.data_ptr(), part.data_ptr()))


def dlbf__e8__dp_selftest(ent, st, weights):
	g = torch.Generator(device="cuda").manual_seed(4322)
	hr = torch.randn((8, ent["k"]), generator=g, device="cuda")
	hr[3] = 0
	hr[3, 5] = 8.0
	h = hr.to(torch.bfloat16)
	pooled = torch.empty((8, ent["n"]), dtype=torch.bfloat16, device="cuda")
	part = torch.empty((8, 8, 256), dtype=torch.float32, device="cuda")
	dlbf__e8__dp_launch(h, hr, pooled, part, st)
	ref_p = dlbf__e8__launch(h, 8, ent, st)
	w = weights["router"].float()
	hi = w.to(torch.bfloat16)
	pair = hi.double() + (w - hi.float()).to(torch.bfloat16).double()
	rl = hr.double() @ pair.T
	lg = part[0].clone()
	for p in range(1, 8):
		lg += part[p]
	e2 = float((lg.double() - rl).norm() / rl.norm())
	ok = bool(torch.equal(pooled, ref_p)) and e2 < 1e-5 and bool(torch.equal(lg[3], (8.0 * pair[:, 5]).float()))
	if not ok:
		print(f"[m8 dp] self-test failed: pooled equal {bool(torch.equal(pooled, ref_p))}, router rel {e2:.2e}", flush=True)
	return ok


def dlbf__e8__launch(x, m, ent, st):
	out = torch.empty((m, ent["n"]), dtype=torch.bfloat16, device=x.device)
	st["mod"].launch(ent["name"], ent["n"] // 16, ent["nt"], struct.pack("<QQii", x.data_ptr(), out.data_ptr(), m, 0))
	return out




dlbf__ns_HEAD = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned long long u64;
struct PM { const u16* x; u16* out; u64 unused; int M; int pad; };
""" + _CU_F12_LDG + r"""__device__ __forceinline__ u16 f2bf(float v) { u16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
__device__ __forceinline__ void mma4(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hi12(u32 x, u32 M87) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(M87), "n"(0x38383838)); return r;
}
""" + _CU_DECODE12F + r"""__device__ __forceinline__ float esc_delta12(u32 es, float invscale) {
	return fmaf(__uint_as_float(es << 16), invscale, -__uint_as_float(0x38000000u));
}
__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((u32)v) << 16); }
template <unsigned long long WA, int TPC, int KC, int K, int E, unsigned RB, unsigned SC, unsigned ISC, int NT8, int XF, int NACC, int MC>
__device__ __forceinline__ void ta_body(const PM& q) {
	if constexpr(MC == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	constexpr int NW = TPC * KC, NT = NW * 32, KW = K / KC, SW = KW / 16, NP = SW / 2, NQ4 = SW / 4;
	constexpr int CB = (NP + NQ4) * 512;
	constexpr int MT = NT8 * 8;
	static_assert(SW % 4 == 0, "ta: steps per chunk multiple of 4");
	__shared__ float red[KC][TPC][MT][16];
	__shared__ float escs[2 * MT * TPC * 16 * E];
#define EIX(slot, tok) escs[((tok) * E + (slot) % E) * (TPC * 16) + (slot) / E]
#define EIXB(slot, tok) escs[MT * TPC * 16 * E + ((tok) * E + (slot) % E) * (TPC * 16) + (slot) / E]
	const u8* wb; asm("mov.u64 %0, %1;" : "=l"(wb) : "n"(WA));
	const float scale = __uint_as_float(SC), invscale = __uint_as_float(ISC);
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3;
	const int tile = wid % TPC, kc = wid / TPC;
	const u8* tb = wb + (size_t)(blockIdx.x * TPC + tile) * RB + kc * CB;
	const u32 M87 = 0x87878787u;
	uint4 lo[NP], cd[NQ4], xb[NP][NT8];
	constexpr int ns = TPC * 16 * E;
	u32 es = 0;
	const u8* sb = wb + (size_t)(blockIdx.x * TPC + tid / (16 * E)) * RB + KC * CB + (tid % (16 * E)) * 4;
	int M = 0;
	auto load_x = [&]() {
		M = MC ? MC : q.M;
#pragma unroll
		for (int i = 0; i < NP; ++i)
#pragma unroll
			for (int n = 0; n < NT8; ++n) {
				const int tok = n * 8 + g;
				xb[i][n] = tok < M ? ldx128(q.x + (size_t)tok * K + kc * KW + 32 * i + 8 * t) : make_uint4(0, 0, 0, 0);
			}
	};
#pragma unroll
	for (int i = 0; i < NP; ++i) lo[i] = ldg128(tb + i * 512 + lane * 16);
#pragma unroll
	for (int i = 0; i < NQ4; ++i) cd[i] = ldg128(tb + NP * 512 + i * 512 + lane * 16);
	if (tid < ns) es = ldg32(sb);
	if constexpr(MC == 1) { if (q.x) asm volatile("griddepcontrol.wait;" ::: "memory"); }
	if constexpr(MC == 1 || XF != 1) load_x();
	float acc[NACC][NT8][4];
#pragma unroll
	for (int a = 0; a < NACC; ++a)
#pragma unroll
		for (int n = 0; n < NT8; ++n) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
#pragma unroll
	for (int i = 0; i < NP; ++i) {
		const uint4 cq = cd[i >> 1];
		const u32 c0 = (i & 1) ? cq.z : cq.x, c1 = (i & 1) ? cq.w : cq.y;
		const uint4 a0 = decode12f(lo[i].x, lo[i].y, c0, M87), a1 = decode12f(lo[i].z, lo[i].w, c1, M87);
#pragma unroll
		for (int n = 0; n < NT8; ++n) {
			mma4(acc[(2 * i) % NACC][n], a0.x, a0.y, a0.z, a0.w, xb[i][n].x, xb[i][n].y);
			mma4(acc[(2 * i + 1) % NACC][n], a1.x, a1.y, a1.z, a1.w, xb[i][n].z, xb[i][n].w);
		}
	}
#pragma unroll
	for (int a = 1; a < NACC; ++a)
#pragma unroll
		for (int n = 0; n < NT8; ++n) { acc[0][n][0] += acc[a][n][0]; acc[0][n][1] += acc[a][n][1]; acc[0][n][2] += acc[a][n][2]; acc[0][n][3] += acc[a][n][3]; }
	if (tid < ns) {
		const float dl = esc_delta12(es, invscale);
		const int k = es >> 16;
		const float tv = __uint_as_float(es << 16);
		for (int tok = 0; tok < M; ++tok) {
			const float xv = dl != 0.f ? bf2f(ldx16(q.x + (size_t)tok * K + k)) : 0.f;
			EIX(tid, tok) = xv * -3.0517578125e-05f; EIXB(tid, tok) = xv * tv;
		}
	}
#pragma unroll
	for (int n = 0; n < NT8; ++n) {
		const int tk = n * 8 + 2 * t;
		if (tk < M) { red[kc][tile][tk][g] = acc[0][n][0]; red[kc][tile][tk][g + 8] = acc[0][n][2]; }
		if (tk + 1 < M) { red[kc][tile][tk + 1][g] = acc[0][n][1]; red[kc][tile][tk + 1][g + 8] = acc[0][n][3]; }
	}
	__syncthreads();
	for (int o = tid; o < TPC * M * 16; o += NT) {
		const int tl = o / (M * 16), rem = o - tl * M * 16, tok = rem >> 4, r = rem & 15;
		float s = 0.f;
#pragma unroll
		for (int c = 0; c < KC; ++c) s += red[c][tl][tok][r];
		float sb = 0.f;
#pragma unroll
		for (int e = 0; e < E; ++e) { s += EIX((tl * 16 + r) * E + e, tok); sb += EIXB((tl * 16 + r) * E + e, tok); }
		q.out[(size_t)tok * (gridDim.x * TPC * 16) + (size_t)(blockIdx.x * TPC + tl) * 16 + r] = f2bf(fmaf(s, scale, sb));
	}
}
#undef EIX
#undef EIXB
"""

dlbf__ns_FAKE12 = 112


def dlbf__ns_pack_ta(w, KC):
	n, k = w.shape
	T, KW = n // 16, k // KC
	SW = KW // 16
	NP, NQ4 = SW // 2, SW // 4
	assert n % 16 == 0 and SW % 4 == 0
	f = _f12_compress(w)
	dev = w.device
	E = max(1, int(f["esc"].sum(1).max()))
	ln = torch.arange(32, device=dev)
	g, t = ln // 4, ln % 4
	rr = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
	ko = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3], device=dev)
	st = torch.arange(SW, device=dev)
	k0 = (torch.arange(KC, device=dev)[:, None, None] * KW + (32 * (st // 2) + 4 * (st % 2))[None, :, None]
		  + 8 * t[None, None, :])
	kk = (k0[..., None] + ko)[None]
	rows = torch.arange(T, device=dev)[:, None, None, None, None] * 16 + rr[None, None, None]
	lo = f["lo"][rows, kk].to(torch.uint8)
	lo = lo.view(T, KC, NP, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KC, NP * 512)
	nw = _f12_pack_nib8(f["nib"][rows, kk])
	nw = nw.view(T, KC, NQ4, 4, 32).permute(0, 1, 2, 4, 3).reshape(T, KC, NQ4, 32, 4)
	chunks = torch.cat([lo, nw.contiguous().view(torch.uint8).reshape(T, KC, NQ4 * 512)], 2)
	sl = _f12_row_slots(f, E).view(T, 16 * E).contiguous().view(torch.uint8)
	blob = torch.cat([chunks.reshape(T, -1), sl.reshape(T, -1)], 1)
	pad = (-blob.shape[1]) % 128
	if pad:
		blob = torch.cat([blob, torch.zeros((T, pad), dtype=torch.uint8, device=blob.device)], 1)
	blob = blob.contiguous()
	return {"w": blob.view(-1), "E": E, "RB": blob.shape[1], "n": n, "k": k, "elo": f["elo"]}


class dlbf__ns_Mod(_Nvrtc):
	def __init__(self, src, name="nk.cu"):
		super().__init__(src, name, ["--use_fast_math"])

	def launch(self, name, grid, block, args, smem=0):
		self.run(self.func(name), grid, block, smem, args, pdl=name.startswith("nk_o1_"))


dlbf__ns_SMALL_CFG = {"o1": ("ta", 16, 1, 1, 1, 2, 4, 0, 1), "o8": ("ta", 16, 1, 1, 0, 2, 2, 0, 8)}


def dlbf__ns_kname(tag, cfg):
	return f"nk_{tag}_" + "_".join(str(v) for v in cfg[1:])


def dlbf__ns_kernel_src(tag, ent, cfg):
	_, KC, TPC, NT8, XF, NACC, MB, _, MC = cfg
	sc = 2.0 ** (ent["elo"] - dlbf__ns_FAKE12)
	tpl = (f"{ent['w'].data_ptr()}ull,{TPC},{KC},{ent['k']},{ent['E']},{ent['RB']}u,{_f32bits(sc)}u,{_f32bits(1.0 / sc)}u,"
		   f"{NT8},{XF},{NACC},{MC}")
	return (f'extern "C" __global__ void __launch_bounds__({TPC * KC * 32}, {MB}) {dlbf__ns_kname(tag, cfg)}(const __grid_constant__ PM q) '
			f'{{ ta_body<{tpl}>(q); }}\n')


def dlbf__ns_prepare_small(weights):
	st = {"mod": None, "keys": set()}
	try:
		ent = dlbf__ns_pack_ta(weights["o"].contiguous(), 16)
		st["mod"] = dlbf__ns_Mod(dlbf__ns_HEAD + "".join(dlbf__ns_kernel_src(k, ent, cfg) for k, cfg in dlbf__ns_SMALL_CFG.items()))
		st["ent"] = ent
		st["keys"] = set(dlbf__ns_SMALL_CFG) if ent["E"] <= 16 else set()
	except Exception as e:
		print(f"[small] prepare failed: {e}")
	return st


def dlbf__ns_run_small(x, config, state):
	if state.get("mod") is None:
		return None
	key = {1: "o1", 8: "o8"}.get(config["m"]) if config["layer"] == "o" and config["n"] == 8192 else None
	if key is None or key not in state["keys"]:
		return None
	if not x.is_contiguous() or x.data_ptr() % 16 or x.dtype != torch.bfloat16:
		return None
	ent, cfg = state["ent"], dlbf__ns_SMALL_CFG[key]
	m = x.shape[0]
	out = torch.empty((m, ent["n"]), dtype=torch.bfloat16, device=x.device)
	state["mod"].launch(dlbf__ns_kname(key, cfg), ent["n"] // (16 * cfg[2]), cfg[1] * cfg[2] * 32,
						struct.pack("<QQQii", x.data_ptr(), out.data_ptr(), 0, m, 0))
	return out




dlbf__n2_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct P { const u8* w; const u16* x; u16* out; u32 E, RB; float scale, invscale; };
""" + _CU_F12_LDG + r"""__device__ __forceinline__ float blo(u32 v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bhi(u32 v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ u16 f2bf(float v) { u16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
__device__ __forceinline__ u32 hi11(u32 x, u32 M83) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(M83), "n"(0x3C3C3C3C)); return r;
}
__device__ __forceinline__ u32 sel80(u32 a, u32 b, u32 M80) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(M80)); return r;
}
__device__ __forceinline__ void dec11_hi(u32 W0, u32 W1, u32 W2, u32* h, u32 M83, u32 M80) {
	h[0] = hi11(W0, M83);          h[1] = hi11(rotr(W0, 3), M83);
	h[2] = hi11(W1, M83);          h[3] = hi11(rotr(W1, 3), M83);
	h[4] = hi11(W2, M83);          h[5] = hi11(rotr(W2, 3), M83);
	h[6] = hi11(sel80(rotr(W0, 6), rotr(W1, 5), M80), M83);
	h[7] = hi11(sel80(rotr(W0, 7), rotr(W2, 5), M80), M83);
}
__device__ __forceinline__ float esc_delta11(u32 es, float invscale) {
	return fmaf(__uint_as_float(es << 16), invscale, -__uint_as_float(0x3C000000u));
}
template <int K, int SPT, int FAR, int T0, int UNION = 0>
__device__ __forceinline__ void g311x_body(const P& p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int row_index = UNION == 2 ? (int)blockIdx.x - 256 : UNION ? (int)(blockIdx.x / 17 * 16 + blockIdx.x % 17 - 1) : (int)blockIdx.x;
	constexpr int R = 1;
	constexpr int NT = K / 32, NW = NT / 32;
	constexpr int RB = K + K / 32 * 12;
	constexpr u32 FBIT = 1u << (16 + (K == 8192 ? 13 : 12));
	__shared__ float red[NW][R];
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
	const u32 M83 = 0x83838383u, M80 = 0x80808080u;
	const long long row0 = (long long)row_index * R;
	const u8* cb = p.w + (size_t)row_index * p.RB;
	uint4 lo[R][2];
	u32 W[R][3];
#pragma unroll
	for (int r = 0; r < R; ++r) {
		const u8* rb = cb + r * RB;
		lo[r][0] = ldg128(rb + tid * 16);
		lo[r][1] = ldg128(rb + K / 2 + tid * 16);
#pragma unroll
		for (int c = 0; c < 3; ++c) W[r][c] = ldg32(rb + K + c * (K / 8) + tid * 4);
	}
	const int E = (int)p.E;
	u32 es[SPT];
#pragma unroll
	for (int j = 0; j < SPT; ++j) {
		const int i = tid + j * NT;
		es[j] = (i < E) ? ldg32(cb + R * RB + i * 4) : 0u;
	}
	if (p.x) asm volatile("griddepcontrol.wait;" ::: "memory");
	uint4 xq[4];
#pragma unroll
	for (int i = 0; i < 4; ++i) xq[i] = ldx128(p.x + i * (K / 4) + tid * 8);
	float acc[R];
#pragma unroll
	for (int r = 0; r < R; ++r) acc[r] = 0.f;
#pragma unroll
	for (int r = 0; r < R; ++r) {
		u32 h[8];
		dec11_hi(W[r][0], W[r][1], W[r][2], h, M83, M80);
		const u32 lw[8] = {lo[r][0].x, lo[r][0].y, lo[r][0].z, lo[r][0].w, lo[r][1].x, lo[r][1].y, lo[r][1].z, lo[r][1].w};
		float a = acc[r];
#pragma unroll
		for (int gq = 0; gq < 8; ++gq) {
			const u32 w01 = prmt(lw[gq], h[gq], 0x5140), w23 = prmt(lw[gq], h[gq], 0x7362);
			const uint4 xv = xq[gq >> 1];
			const u32 x01 = (gq & 1) ? xv.z : xv.x, x23 = (gq & 1) ? xv.w : xv.y;
			a = fmaf(blo(w01), blo(x01), a); a = fmaf(bhi(w01), bhi(x01), a);
			a = fmaf(blo(w23), blo(x23), a); a = fmaf(bhi(w23), bhi(x23), a);
		}
		acc[r] = a;
	}
	float at = 0.f;
#pragma unroll
	for (int j = 0; j < SPT; ++j) {
		const int i = tid + j * NT;
		if (i < E) {
			const u32 pos = es[j] >> 16;
			const float xk = __uint_as_float(((u32)ldx16(p.x + (pos & (K - 1)))) << 16);
			float dl = esc_delta11(es[j], p.invscale);
			if (FAR) {
				const bool far = (es[j] & FBIT) != 0;
				at = fmaf(xk, far ? __uint_as_float(es[j] << 16) : 0.f, at);
				dl = far ? -0x1p-7f : dl;
			}
			const float c = xk * dl;
			const int er = (pos & ~(FBIT >> 16)) >> 13;
#pragma unroll
			for (int r = 0; r < R; ++r) if (r == er) acc[r] += c;
		}
	}
#pragma unroll
	for (int r = 0; r < R; ++r) {
		float v = acc[r];
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
		if (lane == 0) red[wid][r] = v;
	}
	if (FAR && !T0 && __any_sync(0xffffffffu, at != 0.f)) {
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) at += __shfl_xor_sync(0xffffffffu, at, o);
	}
	__syncthreads();
	if (tid < R) {
		float s = 0.f;
#pragma unroll
		for (int w = 0; w < NW; ++w) s += red[w][tid];
		p.out[row0 + tid] = f2bf(FAR ? fmaf(s, p.scale, at) : s * p.scale);
	}
}
struct PRP { P p; const float *xr, *wr; float *yr; };
__device__ __forceinline__ void fp32_router_row(const PRP& q) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, expert=blockIdx.x/17;
	const float* w=q.wr+(size_t)expert*8192;
	float4 ww=*(const float4*)(w+tid*4);
	if (q.xr) asm volatile("griddepcontrol.wait;" ::: "memory");
	float acc=0.f;
	#pragma unroll
	for(int j=0;j<8;j++) {
		if(j) ww=*(const float4*)(w+tid*4+j*1024);
		const float4 xx=*(const float4*)(q.xr+tid*4+j*1024);
		acc=fmaf(xx.x,ww.x,acc);acc=fmaf(xx.y,ww.y,acc);
		acc=fmaf(xx.z,ww.z,acc);acc=fmaf(xx.w,ww.w,acc);
	}
	#pragma unroll
	for(int d=16;d;d>>=1) acc+=__shfl_xor_sync(0xffffffffu,acc,d);
	__shared__ float rs[8];
	if(lane==0) rs[warp]=acc;
	__syncthreads();
	if(warp==0) {
		float z=lane<8?rs[lane]:0.f;
		#pragma unroll
		for(int d=4;d;d>>=1) z+=__shfl_xor_sync(0xffffffffu,z,d);
		if(lane==0) q.yr[expert]=z;
	}
}
struct PRPE { PRP r; const float* bias; const int* ls; int* ids; int* lids; float* wts; int* sync; float* fz; int fzn; };
__device__ __forceinline__ void fp32_router_row_e(const PRPE& Q) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const PRP& q = Q.r;
	const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, expert=blockIdx.x;
	const float* w=q.wr+(size_t)expert*8192;
	float4 ww=*(const float4*)(w+tid*4);
	if (q.xr) asm volatile("griddepcontrol.wait;" ::: "memory");
	float acc=0.f;
	#pragma unroll
	for(int j=0;j<8;j++) {
		if(j) ww=*(const float4*)(w+tid*4+j*1024);
		const float4 xx=*(const float4*)(q.xr+tid*4+j*1024);
		acc=fmaf(xx.x,ww.x,acc);acc=fmaf(xx.y,ww.y,acc);
		acc=fmaf(xx.z,ww.z,acc);acc=fmaf(xx.w,ww.w,acc);
	}
	#pragma unroll
	for(int d=16;d;d>>=1) acc+=__shfl_xor_sync(0xffffffffu,acc,d);
	__shared__ float rs[8];
	__shared__ int last;
	if(lane==0) rs[warp]=acc;
	__syncthreads();
	if(warp==0) {
		float z=lane<8?rs[lane]:0.f;
		#pragma unroll
		for(int d=4;d;d>>=1) z+=__shfl_xor_sync(0xffffffffu,z,d);
		if(lane==0) { q.yr[expert]=z; __threadfence(); last = atomicAdd(Q.sync, 1) == 255; }
	}
	__syncthreads();
	if (!last || warp != 0) return;
	__threadfence();
	unsigned long long key[8];
	float scv[8];
	#pragma unroll
	for (int j = 0; j < 8; ++j) {
		const int e = lane * 8 + j;
		float lg;
		asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(lg) : "l"(q.yr + e) : "memory");
		const float sc = 1.f / (1.f + expf(-lg * 0.1767766952966369f));
		const float sel = sc + Q.bias[e];
		const unsigned b = __float_as_uint(sel);
		const unsigned o = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
		key[j] = ((unsigned long long)o << 32) | (unsigned long long)(255 - e);
		scv[j] = sc;
	}
	int myid = 0; float mysc = 0.f;
	#pragma unroll 1
	for (int r = 0; r < 8; ++r) {
		unsigned long long m = key[0];
		#pragma unroll
		for (int j = 1; j < 8; ++j) m = key[j] > m ? key[j] : m;
		#pragma unroll
		for (int d = 16; d; d >>= 1) {
			const unsigned long long o = __shfl_xor_sync(0xffffffffu, m, d);
			m = o > m ? o : m;
		}
		const int e = 255 - (int)(m & 255ull);
		float sc = 0.f;
		#pragma unroll
		for (int j = 0; j < 8; ++j) if (lane * 8 + j == e) { sc = scv[j]; key[j] = 0ull; }
		sc = __shfl_sync(0xffffffffu, sc, e >> 3);
		if (lane == r) { myid = e; mysc = sc; }
	}
	float tot = lane < 8 ? mysc : 0.f;
	#pragma unroll
	for (int d = 4; d; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
	tot = __shfl_sync(0xffffffffu, tot, 0);
	const float wv = mysc / (tot + 1e-15f);
	const int ls = *Q.ls;
	const int lid = (myid - ls + 256) % 256;
	int ids8[8], lid8[8]; float wt8[8];
	#pragma unroll
	for (int k = 0; k < 8; ++k) {
		ids8[k] = __shfl_sync(0xffffffffu, myid, k);
		lid8[k] = __shfl_sync(0xffffffffu, lid < 32 ? lid : -1, k);
		wt8[k] = __shfl_sync(0xffffffffu, wv, k);
	}
	if (lane == 0) {
		#pragma unroll
		for (int k = 0; k < 8; ++k) { Q.ids[k] = ids8[k]; Q.lids[k] = lid8[k]; Q.wts[k] = wt8[k]; }
		atomicExch(Q.sync, 0);
		int ep;
		asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(ep) : "l"(Q.sync + 1) : "memory");
		__threadfence();
		asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(Q.sync + 1), "r"(ep + 1) : "memory");
	}
	if (Q.fz != nullptr) {
		for (int i = 4 * lane; i < Q.fzn; i += 128) *reinterpret_cast<float4*>(Q.fz + i) = make_float4(0.f, 0.f, 0.f, 0.f);
	}
}
"""

dlbf__n2_FAKE11 = 120
dlbf__n2_LAYERS = ("qkv_gate", "pooler")
dlbf__n2_MIN_BLOCKS = 6


class dlbf__n2__Mod(_Nvrtc):
	def __init__(self, src, name="n2.cu"):
		super().__init__(src, name, ["--use_fast_math"])

	def launch(self, name, grid, block, args):
		self.run(name, grid, block, 0, args, pdl=True)


def dlbf__n2_compress11(w):
	u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	s, e, m = u >> 15, (u >> 7) & 0xFF, u & 0x7F
	elo = _f12_window(e, 8)
	c = e - elo
	esc = (c < 0) | (c > 7)
	c = torch.where(esc, torch.zeros_like(c), c)
	return {"lo": torch.where(esc, torch.zeros_like(u), ((c & 1) << 7) | m), "s": torch.where(esc, torch.zeros_like(s), s),
			"h": c >> 1, "esc": esc, "u": u, "elo": elo}


def dlbf__n2_pack_code32(s, h):
	sh = s.to(torch.int64).view(*s.shape[:-1], 8, 4)
	hh = h.to(torch.int64).view(*h.shape[:-1], 8, 4)
	W = [torch.zeros(s.shape[:-1], dtype=torch.int64, device=s.device) for _ in range(3)]
	for b in range(4):
		nb = (b + 1) % 4
		W[0] |= (sh[..., 0, b] << 7 | hh[..., 0, b] | hh[..., 1, b] << 3) << (8 * b)
		W[0] |= (sh[..., 1, b] << 2 | sh[..., 6, b] << 5 | sh[..., 7, b] << 6) << (8 * nb)
		W[1] |= (sh[..., 2, b] << 7 | hh[..., 2, b] | hh[..., 3, b] << 3 | hh[..., 6, b] << 5) << (8 * b)
		W[1] |= (sh[..., 3, b] << 2) << (8 * nb)
		W[2] |= (sh[..., 4, b] << 7 | hh[..., 4, b] | hh[..., 5, b] << 3 | hh[..., 7, b] << 5) << (8 * b)
		W[2] |= (sh[..., 5, b] << 2) << (8 * nb)
	out = torch.stack(W, -1)
	return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)


def dlbf__n2_far_mask(u, elo):
	tv = (u.to(torch.int32) << 16).view(torch.float32).double() * 2.0 ** (dlbf__n2_FAKE11 - elo)
	d = (tv - 2.0 ** -7).float()
	return ~((d.double() + 2.0 ** -7) == tv) | ~torch.isfinite(d)


def dlbf__n2_pack_g311x(w):
	n, k = w.shape
	assert k in (4096, 8192)
	f = dlbf__n2_compress11(w)
	G = k // 32
	perm = lambda a: a.view(n, 4, G, 8).permute(0, 2, 1, 3).reshape(n, G, 32)
	words = dlbf__n2_pack_code32(perm(f["s"]), perm(f["h"]))
	planes = words.permute(0, 2, 1).contiguous().view(torch.uint8).view(n, 12 * G)
	lo = perm(f["lo"]).view(n, G, 2, 16).permute(0, 2, 1, 3).reshape(n, k).to(torch.uint8)
	nn, kk = f["esc"].nonzero(as_tuple=True)
	uu = f["u"][nn, kk].to(torch.int64)
	far = dlbf__n2_far_mask(uu, f["elo"])
	nfar = torch.zeros(n, dtype=torch.int64, device=w.device).index_add_(0, nn, far.to(torch.int64))
	fmax = int(nfar.max()) if n else 0
	if fmax > 32:
		raise RuntimeError("more far escapes in a row than warp-0 slots")
	cnt = f["esc"].sum(1)
	E = max(4, (int(cnt.max()) + 3) // 4 * 4)
	order = torch.argsort((nn * 2 + (~far).to(torch.int64)) * (k + 1) + kk)
	nn, kk, uu, far = nn[order], kk[order], uu[order], far[order]
	first = torch.zeros(n + 1, dtype=torch.int64, device=w.device)
	first[1:] = torch.cumsum(cnt, 0)
	rank = torch.arange(len(nn), device=w.device) - first[nn]
	slots = torch.full((n, E), f["elo"] << 7, dtype=torch.int64, device=w.device)
	slots[nn, rank] = (kk << 16) | uu | (far.to(torch.int64) << (16 + (k - 1).bit_length()))
	slots = torch.where(slots >= 2 ** 31, slots - 2 ** 32, slots).to(torch.int32)
	blob = torch.cat([lo, planes, slots.contiguous().view(torch.uint8).view(n, 4 * E)], 1)
	pad = (-blob.shape[1]) % 16
	if pad:
		blob = torch.cat([blob, torch.zeros((n, pad), dtype=torch.uint8, device=w.device)], 1)
	blob = blob.contiguous()
	return {"w": blob.view(-1), "E": E, "RB": blob.shape[1], "n": n, "k": k, "elo": f["elo"],
			"spt": (E + G - 1) // G, "far": int(far.sum()) > 0, "t0": fmax <= 1}


def dlbf__n2_prepare_n2(weights):
	st = {"layers": {}, "mod": None}
	src = dlbf__n2_SRC
	for name in dlbf__n2_LAYERS:
		try:
			ent = dlbf__n2_pack_g311x(weights[name].contiguous())
		except Exception as e:
			print(f"[n2] {name} not packed: {e}")
			continue
		if ent["spt"] > 4:
			continue
		kn = f"n2_{name}"
		src += (f'extern "C" __global__ void __launch_bounds__({ent["k"] // 32}, {dlbf__n2_MIN_BLOCKS}) {kn}(const __grid_constant__ P p) '
				f'{{ g311x_body<{ent["k"]},{ent["spt"]},{int(ent["far"])},{int(ent["t0"])}>(p); }}\n')
		if name == "pooler":
			src += (f'extern "C" __global__ void __launch_bounds__(256, {dlbf__n2_MIN_BLOCKS}) n2_pool_router(const __grid_constant__ PRP q) '
					f'{{ if(blockIdx.x % 17 == 0) fp32_router_row(q); else g311x_body<8192,{ent["spt"]},{int(ent["far"])},{int(ent["t0"])},true>(q.p); }}\n')
			src += (f'extern "C" __global__ void __launch_bounds__(256, {dlbf__n2_MIN_BLOCKS}) n2_pool_router_e(const __grid_constant__ PRPE q) '
					f'{{ if(blockIdx.x < 256) fp32_router_row_e(q); else g311x_body<8192,{ent["spt"]},{int(ent["far"])},{int(ent["t0"])},2>(q.r.p); }}\n')
		ent.update(kname=kn, scale=2.0 ** (ent["elo"] - dlbf__n2_FAKE11))
		st["layers"][name] = ent
	try:
		if st["layers"]:
			st["mod"] = dlbf__n2__Mod(src)
	except Exception as e:
		print(f"[n2] compile failed: {e}")
		st = {"layers": {}, "mod": None}
	return st


def dlbf__n2_run_n2(x, config, state):
	if state.get("mod") is None or config["m"] != 1:
		return None
	ent = state["layers"].get(config["layer"])
	if (ent is None or config["n"] != ent["n"] or x.dim() != 2 or x.shape != (1, ent["k"]) or not x.is_contiguous()
			or x.data_ptr() % 16 or x.dtype != torch.bfloat16):
		return None
	out = torch.empty((1, ent["n"]), dtype=torch.bfloat16, device=x.device)
	args = struct.pack("<QQQIIff", ent["w"].data_ptr(), x.data_ptr(), out.data_ptr(), ent["E"], ent["RB"],
					   ent["scale"], 1.0 / ent["scale"])
	state["mod"].launch(ent["kname"], ent["n"], ent["k"] // 32, args)
	return out




dlbf__q5_N_O, dlbf__q5_K_O = 8192, 1024

dlbf__q5_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) P { u64 tmx[16]; u16* out; int M; };
__device__ __forceinline__ void mbar_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
""" + _CU_MBAR_ARRIVE_WAIT + r"""__device__ __forceinline__ u64 mkdesc(u32 saddr) {
	return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_n64(float* d, u64 da, u64 db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, "
		"%14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]),
			"+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
			"+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
			"+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(da), "l"(db));
}
template <int N> __device__ __forceinline__ void fence_acc(float* a) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
__device__ __forceinline__ u32 pack_bf2(float a, float b) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ u64 wbase() {
	u64 r;
	asm volatile("{ .reg .u32 z; .reg .u64 zz; mov.u32 z, %%dynamic_smem_size; shr.u32 z, z, 31; cvt.u64.u32 zz, z; "
							 "mov.u64 %0, WPACK; add.u64 %0, %0, zz; }" : "=l"(r));
	return r;
}
extern "C" __global__ void __launch_bounds__(384, 1) q5_o(const __grid_constant__ P p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	constexpr int N = 8192, NKB = 16, NS = 9, NACC = 32;
	constexpr u32 XB = 8192, WB = 16384, SB = XB + WB;
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 bars = ((u32)__cvta_generic_to_shared(sm_raw) + 1023) & ~1023u;
	const u32 full = bars, empty = bars + 8 * NS, ring = bars + 1024;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int tok0 = (blockIdx.x & 1) * 64, nt = blockIdx.x >> 1;
	auto issue = [&](int slot, int kb) {
		const u32 fb = full + 8 * slot, dst = ring + slot * SB;
		mbar_expect(fb, SB);
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
								 :: "r"(dst + XB), "l"(wbase() + ((u64)nt * NKB + kb) * WB), "r"(WB), "r"(fb) : "memory");
		asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
								 :: "r"(dst), "l"(&p.tmx), "r"(kb * 64), "r"(tok0), "r"(fb) : "memory");
	};
	if (tid == 0) {
		mbar_init(full, 1);
		mbar_init(full + 8, 1);
		fence_init();
		issue(0, 0);
		issue(1, 1);
#pragma unroll
		for (int s = 2; s < NS; ++s) mbar_init(full + 8 * s, 1);
#pragma unroll
		for (int s = 0; s < NS; ++s) mbar_init(empty + 8 * s, 8);
		fence_init();
#pragma unroll 1
		for (int s = 2; s < NS; ++s) issue(s, s);
	}
	__syncthreads();
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
		if (tid == 0) {
			int slot = 0, ph = 0;
#pragma unroll 1
			for (int kb = NS; kb < NKB; ++kb) {
				mbar_wait(empty + 8 * slot, ph);
				issue(slot, kb);
				if (++slot == NS) { slot = 0; ph ^= 1; }
			}
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
	const int g = __shfl_sync(0xffffffffu, wg, 0) - 1, wq = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
	float acc[NACC];
#pragma unroll
	for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
	const u64 da = mkdesc(ring), db = mkdesc(ring + XB + g * 8192);
	const int row0 = tok0 + 16 * wq + (lane >> 2), col = nt * 128 + 64 * g;
	if (row0 < p.M)
		asm volatile("st.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(p.out + (size_t)row0 * N + col + 8 * (lane & 3)), "r"(0u) : "memory");
	int slot = 0, ph = 0, pslot = -1;
#pragma unroll 1
	for (int kb = 0; kb < NKB; ++kb) {
		mbar_wait(full + 8 * slot, ph);
		const u64 so = (u64)(slot * (SB >> 4));
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
		for (int k = 0; k < 4; ++k) wg_n64(acc, da + so + 2 * k, db + so + 2 * k);
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
		asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
		fence_acc<NACC>(acc);
		if (pslot >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty + 8 * pslot); }
		pslot = slot;
		if (++slot == NS) { slot = 0; ph ^= 1; }
	}
	asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
	fence_acc<NACC>(acc);
	const int q = lane & 3, r0 = 16 * wq + (lane >> 2);
#pragma unroll
	for (int m4 = 0; m4 < 2; ++m4) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			u32 w[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) w[i] = pack_bf2(acc[4 * (4 * m4 + i) + 2 * h], acc[4 * (4 * m4 + i) + 2 * h + 1]);
			{
				const bool hi = q & 2;
				const u32 s0 = hi ? w[0] : w[2], s1 = hi ? w[1] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 2), x1 = __shfl_xor_sync(0xffffffffu, s1, 2);
				if (hi) { w[0] = x0; w[1] = x1; } else { w[2] = x0; w[3] = x1; }
			}
			{
				const bool od = q & 1;
				const u32 s0 = od ? w[0] : w[1], s1 = od ? w[2] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 1), x1 = __shfl_xor_sync(0xffffffffu, s1, 1);
				if (od) { w[0] = x0; w[2] = x1; } else { w[1] = x0; w[3] = x1; }
			}
			const int row = tok0 + r0 + 8 * h;
			if (row < p.M)
				asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p.out + (size_t)row * N + col + 8 * (4 * m4 + q)),
										 "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
		}
	}
}
"""

dlbf__q5_SMEM = 2048 + 9 * (8192 + 16384)
dlbf__q5_Q5_M = (97, 128)


class dlbf__q5__Mod(_Nvrtc):
	def __init__(self, src):
		super().__init__(src, "q5.cu")
		self.f = self.func("q5_o", dlbf__q5_SMEM)

	def launch(self, params):
		self.run(self.f, 128, 384, dlbf__q5_SMEM, params, pdl=True)


def dlbf__q5__run(st, x):
	m = x.shape[0]
	key = (x.data_ptr(), m)
	tm = st["xm"].get(key)
	if tm is None:
		if len(st["xm"]) > 64:
			st["xm"].clear()
		tm = st["xm"][key] = _tmap2d(x.data_ptr(), m, dlbf__q5_K_O, 64)
	out = torch.empty((m, dlbf__q5_N_O), dtype=torch.bfloat16, device=x.device)
	st["mod"].launch(tm + struct.pack("<Qi", out.data_ptr(), m))
	return out


def dlbf__q5_prepare_q5(weights):
	st = {"ok": False}
	try:
		if not _sm90_128():
			return st
		W = weights.get("o") if hasattr(weights, "get") else None
		if W is None or tuple(W.shape) != (dlbf__q5_N_O, dlbf__q5_K_O) or W.dtype != torch.bfloat16 or not W.is_cuda:
			return st
		wp = _pack_w_sw128(W.contiguous(), 128)
		s = {"wp": wp, "xm": {}, "mod": dlbf__q5__Mod(dlbf__q5_SRC.replace("WPACK", str(wp.data_ptr())))}
		_row_selftest(lambda x: dlbf__q5__run(s, x), W, (128, 100, 97, 128), torch.Generator(device="cuda").manual_seed(17),
					  ((3, 5, 8.0), (-1, -7, -16.0)))
		s["xm"].clear()
		st = s
		st["ok"] = True
	except Exception as e:
		import sys
		print(f"[q5] disabled: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
		st = {"ok": False}
	return st


def dlbf__q5_run_q5(x, config, st):
	if not st.get("ok") or config["layer"] != "o":
		return None
	m = config["m"]
	if (not (dlbf__q5_Q5_M[0] <= m <= dlbf__q5_Q5_M[1]) or config["n"] != dlbf__q5_N_O or x.dim() != 2 or x.shape[0] != m or x.shape[1] != dlbf__q5_K_O
			or not x.is_contiguous() or x.data_ptr() % 16 or x.dtype != torch.bfloat16 or not x.is_cuda):
		return None
	return dlbf__q5__run(st, x)



import numpy as np

dlbf__u3_N_U, dlbf__u3_K_U = 8192, 4096
dlbf__u3_U128_M = (97, 128)
dlbf__u3_QS = 4
dlbf__u3_SMEM_MAX = 227 * 1024


def dlbf__u3__wg_asm(n):
	nr = n // 2
	regs = ", ".join(f"%{i}" for i in range(nr))
	outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
	body = (f'"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, '
			f'%{nr + 4}, p, 1, 1, 0;\\n}}\\n"')
	ins = '"r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db)'
	return (f'__device__ __forceinline__ void wg_rs_n{n}(float* d, const u32* a, u64 db) {{\n'
			f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n    {body}\n'
			f'    : {outs} : {ins});\n}}\n')


dlbf__u3_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; TMap tmx64; u16* out; int M; };
""" + _CU_SMEM_MBAR + _CU_MBAR_ARRIVE_WAIT + r"""__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
""" + _CU_TMA2D + r"""__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ void sts128(u32 a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
__device__ __forceinline__ u32 lds_u16(u32 a) { unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return v; }
__device__ __forceinline__ u32 lds32(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
""" + _CU_WGMMA + r"""template <u64 A> __device__ __forceinline__ u64 caddr() { u64 v; asm("mov.u64 %0, %1;" : "=l"(v) : "n"(A)); return v; }
"""

dlbf__u3_BODY = r"""
template <int CT, int NOUT, u64 WCA, u64 TBA, int TBS, int RST1, int RST2, int RENB, u32 B2, u32 WDECB, int QSN>
__device__ __forceinline__ void u128_body(const P& p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	constexpr int NA = CT / 2 - QSN / 2, n = NA + QSN;
	constexpr int NS = 6, XB = 128 * 128, XH = 64 * 128, CB = 12288, RBB = 32768, GST = 272;
	static_assert(QSN >= 4 && QSN <= 6 && n >= NS, "solo slots stage the push");
	extern __shared__ __align__(1024) unsigned char sm[];
	const u32 bars = smem_u32(sm);
	const u32 xf = bars, xe = bars + 8 * NS, wf = bars + 16 * NS, we = wf + 8 * NS, tbar = we + 8 * NS, rbar = tbar + 8,
						gbar1 = rbar + 8, gbar2 = gbar1 + 8;
	const u32 xring = bars + 1024, wring = xring + NS * XB;
	const u32 rbuf = wring + NS * CB;
	const u32 tbl = rbuf + RBB, gbuf = tbl + TBS;
	const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7;
	const int cta = blockIdx.x, r = cta % 2, rb = cta / 2;
	const u64 wrow = caddr<WCA>() + (u64)rb * CT * CB;
	auto kbof = [&](int s) { return (r == 0 || s >= NA) ? s : CT - NA + s; };
	auto issue_x = [&](int slot, int s) {
		if (s < NA) {
			mbar_expect_arrive(xf + 8 * slot, XB);
			tma2d(xring + slot * XB, &p.tmx, kbof(s) * 64, 0, xf + 8 * slot);
		} else {
			mbar_expect_arrive(xf + 8 * slot, XH);
			tma2d(xring + slot * XB + r * XH, &p.tmx64, s * 64, 64 * r, xf + 8 * slot);
		}
	};
	auto issue_w = [&](int slot, int s) {
		mbar_expect_arrive(wf + 8 * slot, CB);
		bulk_g2s(wring + slot * CB, (const void*)(wrow + (u64)kbof(s) * CB), CB, wf + 8 * slot);
	};
	if (tid == 0) {
		for (int s = 0; s < NS; ++s) {
			mbar_init(xf + 8 * s, 1); mbar_init(xe + 8 * s, 9); mbar_init(wf + 8 * s, 1); mbar_init(we + 8 * s, 8);
		}
		mbar_init(tbar, 1); mbar_init(rbar, 1); mbar_init(gbar1, 2); mbar_init(gbar2, 2);
		mbar_expect_arrive(rbar, RBB);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int s = 0; s < NS; ++s) {
			issue_x(s, s);
			issue_w(s, s);
			if (s == 0) {
				mbar_expect_arrive(tbar, TBS);
				bulk_g2s(tbl, (const void*)(caddr<TBA>() + (u64)blockIdx.x * TBS), TBS, tbar);
			}
		}
	}
	__syncthreads();
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
		if (tid == 0) {
#pragma unroll 1
			for (int s = NS; s < n; ++s) {
				mbar_wait(xe + 8 * (s % NS), ((s / NS) - 1) & 1);
				issue_x(s % NS, s);
			}
		} else if (tid == 32) {
#pragma unroll 1
			for (int s = NS; s < n; ++s) {
				mbar_wait(we + 8 * (s % NS), ((s / NS) - 1) & 1);
				issue_w(s % NS, s);
			}
		} else if (tid >= 64) {
			const int par = (tid >> 5) - 2;
			mbar_wait(tbar, 0);
			const u32 qb = tbl + 64 * par;
			int e = (int)lds32(qb);
			u32 cq0 = lds32(qb + 4), cq1 = lds32(qb + 8), cq2 = lds32(qb + 12), cq3 = lds32(qb + 16), cq4 = lds32(qb + 20);
			u32 k0 = lds32(qb + 24), k1 = lds32(qb + 28), k2 = lds32(qb + 32), k3 = lds32(qb + 36), k4 = lds32(qb + 40),
					k5 = lds32(qb + 44), k6 = lds32(qb + 48), k7 = lds32(qb + 52);
			auto popk = [&]() {
				const u32 k = k0 & 63u;
				k0 = __funnelshift_r(k0, k1, 6); k1 = __funnelshift_r(k1, k2, 6); k2 = __funnelshift_r(k2, k3, 6);
				k3 = __funnelshift_r(k3, k4, 6); k4 = __funnelshift_r(k4, k5, 6); k5 = __funnelshift_r(k5, k6, 6);
				k6 = __funnelshift_r(k6, k7, 6); k7 >>= 6;
				return k;
			};
			bool a1 = false;
			const u32 w0 = ((lane & 3) * 16 + (lane >> 2)) * 4, w1 = w0 + 32;
#pragma unroll 1
			for (int s = par; s < n; s += 2) {
				if (s >= NA && !a1) { __syncwarp(); if (lane == 0) mbar_arrive(gbar1); a1 = true; }
				const int slot = s % NS;
				mbar_wait(xf + 8 * slot, (s / NS) & 1);
				int cnt = (int)(cq0 & 255u);
				cq0 = __funnelshift_r(cq0, cq1, 8); cq1 = __funnelshift_r(cq1, cq2, 8); cq2 = __funnelshift_r(cq2, cq3, 8);
				cq3 = __funnelshift_r(cq3, cq4, 8); cq4 >>= 8;
				const u32 xs = xring + slot * XB;
#pragma unroll 1
				for (; cnt > 0; cnt -= 2) {
					const bool two = cnt > 1;
					const u32 kA = popk(), kB = two ? popk() : 0u;
					u32 v[8];
#pragma unroll
					for (int i = 0; i < 8; ++i) {
						const u32 kc = i < 4 ? kA : kB;
						const int t = 2 * lane + (i & 1) + 64 * ((i >> 1) & 1);
						v[i] = lds_u16(xs + t * 128 + (((kc >> 3) ^ (t & 7)) << 4) + (kc & 7) * 2);
					}
					asm volatile("st.shared.u32 [%0], %1;" :: "r"(gbuf + e * GST + w0), "r"(v[0] | (v[1] << 16)) : "memory");
					asm volatile("st.shared.u32 [%0], %1;" :: "r"(gbuf + e * GST + w1), "r"(v[2] | (v[3] << 16)) : "memory");
					if (two) {
						asm volatile("st.shared.u32 [%0], %1;" :: "r"(gbuf + (e + 1) * GST + w0), "r"(v[4] | (v[5] << 16)) : "memory");
						asm volatile("st.shared.u32 [%0], %1;" :: "r"(gbuf + (e + 1) * GST + w1), "r"(v[6] | (v[7] << 16)) : "memory");
					}
					e += two ? 2 : 1;
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(xe + 8 * slot);
			}
			__syncwarp();
			if (lane == 0) { if (!a1) mbar_arrive(gbar1); mbar_arrive(gbar2); }
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
	const int g = __shfl_sync(0xffffffffu, wg, 0) - 1, ct = tid & 127, wq = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
	const int q4 = lane & 3, row0 = 64 * g + 16 * wq + (lane >> 2);
	float acc[64], accT[32], f[32];
#pragma unroll
	for (int i = 0; i < 64; ++i) acc[i] = 0.f;
#pragma unroll
	for (int i = 0; i < 32; ++i) accT[i] = 0.f;
	u32 aA[4][4], aB[4][4];
	struct Raw { uint4 l01, l23, cd; };
	Raw R0, R1;
	const u32 wbase = wring + g * 6144 + ct * 16;
	const u64 xd0 = mkdesc(xring);
	auto ldsraw = [&](Raw& R, int slot, int ph) {
		mbar_wait(wf + 8 * slot, ph);
		const u32 q = wbase + slot * CB;
		R.l01 = lds128(q); R.l23 = lds128(q + 2048); R.cd = lds128(q + 4096);
	};
	auto hiw = [&](const Raw& R, int j, u32& hA, u32& hB) {
		const u32 nw = j == 0 ? R.cd.x : j == 1 ? R.cd.y : j == 2 ? R.cd.z : R.cd.w;
		hA = ((nw << 4) & 0x80808080u) | ((nw & 0x07070707u) + B2);
		hB = (nw & 0x80808080u) | (((nw >> 4) & 0x07070707u) + B2);
	};
	auto prm = [&](const Raw& R, int j, u32 hA, u32 hB, u32 (&a)[4]) {
		const u32 l0 = j == 0 ? R.l01.x : j == 1 ? R.l01.z : j == 2 ? R.l23.x : R.l23.z;
		const u32 l1 = j == 0 ? R.l01.y : j == 1 ? R.l01.w : j == 2 ? R.l23.y : R.l23.w;
		a[0] = prmt(l0, hA, 0x5140); a[1] = prmt(l0, hA, 0x7362);
		a[2] = prmt(l1, hB, 0x5140); a[3] = prmt(l1, hB, 0x7362);
	};
	auto fin = [&](const Raw& Rn, const u32 (&hA)[4], const u32 (&hB)[4], u32 (&an)[4][4]) {
#pragma unroll
		for (int j = 0; j < 4; ++j) prm(Rn, j, hA[j], hB[j], an[j]);
	};
	auto dec = [&](const Raw& R, u32 (&a)[4][4]) {
#pragma unroll
		for (int j = 0; j < 4; ++j) { u32 h0, h1; hiw(R, j, h0, h1); prm(R, j, h0, h1, a[j]); }
	};
	auto issue = [&](u32 (&a)[4][4], const Raw& Rn, u32 (&hA)[4], u32 (&hB)[4], int slot) {
		const u64 db0 = xd0 + (u64)(slot * (XB >> 4));
		wg_fence();
#pragma unroll
		for (int j = 0; j < 4; ++j) { wg_rs_n128(acc, a[j], db0 + (u64)(2 * j)); hiw(Rn, j, hA[j], hB[j]); }
		wg_commit();
	};
	auto issue_solo = [&](u32 (&a)[4][4], int slot) {
		const u64 db0 = xd0 + (u64)(slot * (XB >> 4)) + (u64)(r * (XH >> 4));
		wg_fence();
#pragma unroll
		for (int j = 0; j < 4; ++j) wg_rs_n64(accT, a[j], db0 + (u64)(2 * j));
		wg_commit();
	};
	auto wrel = [&](int slot) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncwarp(); if (lane == 0) mbar_arrive(we + 8 * slot); };
	auto xrel = [&](int slot) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncwarp(); if (lane == 0) mbar_arrive(xe + 8 * slot); };
	u32 rg1[2], rg2[2], en1[2], en2[2];
	const float wdec = __uint_as_float(WDECB);
	auto xload = [&](u32 ent, int i0, int ni, uint4 (&xw)[4]) {
		const u32 xa = gbuf + ((ent >> 16) & 0x7FFFu) * GST + q4 * 64 + i0 * 4;
#pragma unroll
		for (int c = 0; c < 4; ++c) if (c < ni / 4) xw[c] = lds128(xa + c * 16);
	};
	auto apply = [&](float* v, int h, bool has, u32 ent, const uint4 (&xw)[4], int ni) {
		const float wt = __uint_as_float(ent << 16);
		const bool two = has && (ent >> 31);
		if (!__any_sync(0xffffffffu, two)) {
			const float d = has ? wt - wdec : 0.f;
#pragma unroll
			for (int i = 0; i < 16; ++i) {
				if (i < ni) {
					const u32 w = i % 4 == 0 ? xw[i / 4].x : i % 4 == 1 ? xw[i / 4].y : i % 4 == 2 ? xw[i / 4].z : xw[i / 4].w;
					v[4 * i + 2 * h] = fmaf(__uint_as_float(w << 16), d, v[4 * i + 2 * h]);
					v[4 * i + 2 * h + 1] = fmaf(__uint_as_float(w & 0xFFFF0000u), d, v[4 * i + 2 * h + 1]);
				}
			}
		} else {
			const float d = two ? wt : (has ? wt - wdec : 0.f), wd = two ? wdec : 0.f;
#pragma unroll
			for (int i = 0; i < 16; ++i) {
				if (i < ni) {
					const u32 w = i % 4 == 0 ? xw[i / 4].x : i % 4 == 1 ? xw[i / 4].y : i % 4 == 2 ? xw[i / 4].z : xw[i / 4].w;
					const float x0 = __uint_as_float(w << 16), x1 = __uint_as_float(w & 0xFFFF0000u);
					v[4 * i + 2 * h] = fmaf(x0, d, fmaf(-x0, wd, v[4 * i + 2 * h]));
					v[4 * i + 2 * h + 1] = fmaf(x1, d, fmaf(-x1, wd, v[4 * i + 2 * h + 1]));
				}
			}
		}
	};
	auto corr = [&](float* v, const u32 (&rg)[2], const u32 (&en)[2], int i0, int ni) {
		uint4 xa_[4], xb_[4];
		const bool h0 = (rg[0] & 0xFFFFu) < (rg[0] >> 16), h1 = (rg[1] & 0xFFFFu) < (rg[1] >> 16);
#pragma unroll
		for (int c = 0; c < 4; ++c) { xa_[c] = make_uint4(0u, 0u, 0u, 0u); xb_[c] = xa_[c]; }
		if (h0) xload(en[0], i0, ni, xa_);
		if (h1) xload(en[1], i0, ni, xb_);
		if (__any_sync(0xffffffffu, h0)) apply(v, 0, h0, en[0], xa_, ni);
		if (__any_sync(0xffffffffu, h1)) apply(v, 1, h1, en[1], xb_, ni);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int j1 = (int)(rg[h] >> 16);
			for (int jj = (int)(rg[h] & 0xFFFFu) + 1; __any_sync(0xffffffffu, jj < j1); ++jj) {
				const bool hv = jj < j1;
				const u32 ent = hv ? lds32(tbl + RENB + 4 * jj) : 0u;
#pragma unroll
				for (int c = 0; c < 4; ++c) xa_[c] = make_uint4(0u, 0u, 0u, 0u);
				if (hv) xload(ent, i0, ni, xa_);
				apply(v, h, hv, ent, xa_, ni);
			}
		}
	};
	ldsraw(R0, 0, 0);
	mbar_wait(tbar, 0);
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		const int row = row0 + 8 * h;
		rg1[h] = lds_u16(tbl + RST1 + 2 * row) | (lds_u16(tbl + RST1 + 2 * row + 2) << 16);
		rg2[h] = lds_u16(tbl + RST2 + 2 * row) | (lds_u16(tbl + RST2 + 2 * row + 2) << 16);
	}
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		en1[h] = lds32(tbl + RENB + 4 * (rg1[h] & 0xFFFFu));
		en2[h] = lds32(tbl + RENB + 4 * (rg2[h] & 0xFFFFu));
	}
	ldsraw(R1, 1, 0);
	dec(R0, aA);
	wrel(0);
	mbar_wait(xf, 0);
	u32 hA[4], hB[4];
#define M7C(AC, RN, AN, RL, I, KK) do { \
		const int u_ = 6 * (KK) + (I); \
		if (u_ < NA) { \
			issue(AC, RN, hA, hB, (I)); \
			wrel(((I) + 1) % 6); \
			ldsraw(RL, ((I) + 2) % 6, ((I) + 2 >= 6 ? (KK) + 1 : (KK)) & 1); \
			mbar_wait(xf + 8 * (((I) + 1) % 6), ((I) + 1 >= 6 ? (KK) + 1 : (KK)) & 1); \
			wg_wait<1>(); fence_acc<64>(acc); \
			fin(RN, hA, hB, AN); \
			if (u_ > 0) xrel(((I) + 5) % 6); \
		} \
	} while (0)
#pragma unroll 1
	for (int kk = 0; 6 * kk < NA; ++kk) {
		M7C(aA, R1, aB, R0, 0, kk); M7C(aB, R0, aA, R1, 1, kk); M7C(aA, R1, aB, R0, 2, kk);
		M7C(aB, R0, aA, R1, 3, kk); M7C(aA, R1, aB, R0, 4, kk); M7C(aB, R0, aA, R1, 5, kk);
	}
#undef M7C
	Raw RS[QSN - 1];
	if constexpr ((NA + 1) % 2 == 0) RS[0] = R0; else RS[0] = R1;
	if constexpr (NA % 2 == 0) issue_solo(aA, NA % 6); else issue_solo(aB, NA % 6);
	wg_wait<1>();
	fence_acc<64>(acc);
	xrel((NA - 1) % 6);
	mbar_wait(gbar1, 0);
	corr(acc, rg1, en1, 0, 16);
	float pp[32];
#pragma unroll
	for (int i = 0; i < 32; ++i) { pp[i] = r ? acc[i] : acc[32 + i]; f[i] = r ? acc[32 + i] : acc[i]; }
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	{
		const int wi = g * 4 + wq, sc = NA + wi / 2 - 6;
		mbar_wait(xe + 8 * ((sc + 6) % 6), (sc / 6) & 1);
		const u32 stg = xring + (u32)(((NA + wi / 2) % 6) * XB) + (u32)((1 - r) * XH) + (u32)((wi & 1) * 4096);
#pragma unroll
		for (int ii = 0; ii < 8; ++ii)
			sts128(stg + (ii * 32 + lane) * 16, make_uint4(__float_as_uint(pp[4 * ii]), __float_as_uint(pp[4 * ii + 1]),
																										__float_as_uint(pp[4 * ii + 2]), __float_as_uint(pp[4 * ii + 3])));
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		__syncwarp();
		if (lane == 0) {
			u32 bd, rmb;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bd) : "r"(rbuf + wi * 4096), "r"(r ^ 1));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(rbar), "r"(r ^ 1));
			asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
									 :: "r"(bd), "r"(stg), "r"(4096), "r"(rmb) : "memory");
			asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		}
	}
	u32 AS[QSN - 1][4][4];
#pragma unroll
	for (int t = 1; t < QSN; ++t) {
		if (t >= 2) ldsraw(RS[t - 1], (NA + t) % 6, ((NA + t) / 6) & 1);
		dec(RS[t - 1], AS[t - 1]);
		mbar_wait(xf + 8 * ((NA + t) % 6), ((NA + t) / 6) & 1);
		issue_solo(AS[t - 1], (NA + t) % 6);
	}
	wg_wait<0>();
	fence_acc<32>(accT);
#pragma unroll
	for (int i = 0; i < 32; ++i) f[i] += accT[i];
	mbar_wait(gbar2, 0);
	corr(f, rg2, en2, 8 * r, 8);
	mbar_wait(rbar, 0);
	const u32 wbuf = rbuf + (g * 4 + wq) * 4096;
#pragma unroll
	for (int ii = 0; ii < 8; ++ii) {
		const uint4 v = lds128(wbuf + (ii * 32 + lane) * 16);
		f[4 * ii] += __uint_as_float(v.x); f[4 * ii + 1] += __uint_as_float(v.y);
		f[4 * ii + 2] += __uint_as_float(v.z); f[4 * ii + 3] += __uint_as_float(v.w);
	}
	__syncwarp();
	const int mat = lane >> 3, bq = lane & 7;
#pragma unroll
	for (int ii = 0; ii < 8; ii += 2) {
		const int tk = 8 * (ii + (mat >> 1)) + bq;
		const u32 r0 = pack_bf2(f[4 * ii], f[4 * ii + 1]), r1 = pack_bf2(f[4 * ii + 2], f[4 * ii + 3]);
		const u32 r2 = pack_bf2(f[4 * ii + 4], f[4 * ii + 5]), r3 = pack_bf2(f[4 * ii + 6], f[4 * ii + 7]);
		asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
								 :: "r"(wbuf + (tk >> 4) * 512 + (tk & 15) * 32 + (mat & 1) * 16), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
	}
	__syncwarp();
	u16* outp = p.out + rb * 128 + 64 * g + 16 * wq + 8 * (lane & 1);
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int tk = 64 * r + 16 * j + (lane >> 1);
		const uint4 v = lds128(wbuf + j * 512 + lane * 16);
		if (tk < p.M)
			asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(outp + (size_t)tk * NOUT), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
	}
	if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
"""


def dlbf__u3__compress(w):
	u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	s, e = u >> 15, (u >> 7) & 0xFF
	hist = torch.bincount(e.flatten(), minlength=256).cpu()
	cs = torch.cat([torch.zeros(1, dtype=torch.long), hist.cumsum(0)])
	best, H = -1, 0
	for h in range(0, 121):
		inside = int(cs[2 * h + 16] - cs[2 * h])
		if inside > best:
			best, H = inside, h
	idx = (e >> 1) - H
	esc = (idx < 0) | (idx > 7)
	code = torch.where(esc, torch.zeros_like(e), (s << 3) | idx)
	lo = torch.where(esc, torch.zeros_like(u), u & 0xFF)
	return code, lo, H, esc, u


def dlbf__u3__afrag64(t, G, ct):
	v = t.contiguous().view(G, 4, 2, 8, ct, 4, 2, 4, 2)
	return v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).reshape(G, ct, 4, 128, 8)


def dlbf__u3__inexact(wbits, H):
	a = (wbits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
	b = -float(np.uint32(H << 24).view(np.float32))
	s = a + b
	bb = s - a
	err = (a - (s - bb)) + (b - bb)
	return ((err != 0) | (s.astype(np.float32).astype(np.float64) != s)).astype(np.uint32)


def dlbf__u3__pack(w, qs):
	n, k = w.shape
	G, ct = n // 64, k // 64
	code, lo, H, esc, u16 = dlbf__u3__compress(w)
	L = dlbf__u3__afrag64(lo, G, ct).to(torch.uint8)
	Cc = dlbf__u3__afrag64(code, G, ct).to(torch.int32)
	Cb = (Cc[..., 0:4] | (Cc[..., 4:8] << 4)).to(torch.uint8)
	Lp = L.view(G, ct, 2, 2, 128, 8).permute(0, 1, 2, 4, 3, 5).reshape(G, ct, 4096)
	Cp = Cb.permute(0, 1, 3, 2, 4).reshape(G, ct, 2048)
	blk = torch.cat([Lp, Cp], -1).view(G // 2, 2, ct, 6144).permute(0, 2, 1, 3).contiguous().view(-1)
	NA = ct // 2 - qs // 2
	nst = NA + qs
	escn = esc.cpu().numpy()
	wb = u16.cpu().numpy().astype(np.uint32)
	per, ok = [], True
	for cta in range(n // 128 * 2):
		rb, r = cta // 2, cta % 2
		kb = [s if (r == 0 or s >= NA) else ct - NA + s for s in range(nst)]
		stage_of = {c: s for s, c in enumerate(kb)}
		sub = escn[rb * 128:(rb + 1) * 128]
		slot_of, qw, base = {}, [], 0
		for par in (0, 1):
			cnts, kks = [], []
			for s in range(par, nst, 2):
				cols = np.nonzero(sub[:, kb[s] * 64:(kb[s] + 1) * 64].any(0))[0]
				cnts.append(len(cols))
				for kk in cols:
					slot_of[(s, int(kk))] = base + len(kks)
					kks.append(int(kk))
			ok &= max(cnts, default=0) <= 255 and len(kks) <= 42 and len(cnts) <= 20
			cw = [0] * 5
			for i, c_ in enumerate(cnts[:20]):
				cw[i // 4] |= (int(c_) & 255) << (8 * (i % 4))
			bits = sum(kk << (6 * i) for i, kk in enumerate(kks[:42]))
			qw += [base] + cw + [(bits >> (32 * i)) & 0xFFFFFFFF for i in range(8)] + [0, 0]
			base += len(kks)
		ents = []
		for rr, cc in zip(*np.nonzero(sub)):
			s = stage_of.get(int(cc) // 64)
			if s is not None:
				ents.append((int(s >= NA), int(rr), s, int(cc) % 64, slot_of[(s, int(cc) % 64)], int(wb[rb * 128 + rr, cc])))
		ents.sort()
		ph = np.array([e_[0] for e_ in ents], dtype=np.int64)
		er = np.array([e_[1] for e_ in ents], dtype=np.int64)
		n1 = int((ph == 0).sum())
		rst1 = np.searchsorted(er[:n1], np.arange(129)).astype(np.uint16)
		rst2 = (n1 + np.searchsorted(er[n1:], np.arange(129))).astype(np.uint16)
		slots = np.array([e_[4] for e_ in ents], dtype=np.uint32)
		wts = np.array([e_[5] for e_ in ents], dtype=np.uint32)
		ok &= base < 32768 and len(ents) < 65535
		rent = ((dlbf__u3__inexact(wts, H) << 31) | (slots << 16) | wts).astype(np.uint32)
		per.append((np.array(qw, dtype=np.uint32), rst1, rst2, rent, base))
	eg = max(1, max(p_[4] for p_ in per))
	re = max(1, max(len(p_[3]) for p_ in per))
	rst1b, rst2b = 128, 128 + 260
	renb = (rst2b + 258 + 3) // 4 * 4
	tbs = (renb + 4 * re + 15) // 16 * 16
	tb = np.zeros((len(per), tbs), dtype=np.uint8)
	for cta, (qw, rst1, rst2, rent, _) in enumerate(per):
		tb[cta, 0:128] = qw.view(np.uint8)
		tb[cta, rst1b:rst1b + 258] = rst1.view(np.uint8)
		tb[cta, rst2b:rst2b + 258] = rst2.view(np.uint8)
		tb[cta, renb:renb + 4 * len(rent)] = rent.view(np.uint8)
	return {"wc": blk, "tb": torch.from_numpy(tb).to(w.device).view(-1), "tbs": tbs, "rst1": rst1b, "rst2": rst2b,
			"renb": renb, "eg": eg, "H": H, "ok": ok}


class dlbf__u3__Module(_Nvrtc):
	def __init__(self, src):
		super().__init__(src, "u128.cu")
		self.f = self.func("u128_unpooler")

	def setup(self, smem):
		d = self.d
		(err,) = d.cuFuncSetAttribute(self.f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
		assert int(err) == 0, err
		return self.max_clusters(self.f, 128, 384, smem, 2) >= 64

	def launch(self, smem, params):
		self.run(self.f, 128, 384, smem, params, pdl=True)


def dlbf__u3__run(st, x, m, out=None):
	key = (x.data_ptr(), m)
	tm = st["tm"].get(key)
	if tm is None:
		if len(st["tm"]) > 64:
			st["tm"].clear()
		tm = st["tm"][key] = _tmap2d(x.data_ptr(), m, dlbf__u3_K_U, 128) + _tmap2d(x.data_ptr(), m, dlbf__u3_K_U, 64)
	if out is None:
		out = torch.empty((m, dlbf__u3_N_U), dtype=torch.bfloat16, device=x.device)
	st["mod"].launch(st["smem"], tm + struct.pack("<Qi", out.data_ptr(), m))
	return out


def dlbf__u3_prepare_u128(weights):
	import sys
	import torch.nn.functional as F
	st = {"ok": False}
	try:
		if not _sm90_128():
			return st
		W = weights.get("unpooler") if hasattr(weights, "get") else None
		if W is None or tuple(W.shape) != (dlbf__u3_N_U, dlbf__u3_K_U) or W.dtype != torch.bfloat16 or not W.is_cuda:
			return st
		cp = dlbf__u3__pack(W.contiguous(), dlbf__u3_QS)
		smem = 1024 + 6 * 16384 + 6 * 12288 + 32768 + cp["tbs"] + cp["eg"] * 272
		if not cp["ok"] or smem > dlbf__u3_SMEM_MAX:
			return st
		src = dlbf__u3_HEAD + dlbf__u3__wg_asm(128) + dlbf__u3__wg_asm(64) + dlbf__u3_BODY + (
			f'extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) u128_unpooler(const __grid_constant__ P p) '
			f'{{ u128_body<{dlbf__u3_K_U // 64}, {dlbf__u3_N_U}, {cp["wc"].data_ptr()}ull, {cp["tb"].data_ptr()}ull, {cp["tbs"]}, {cp["rst1"]}, '
			f'{cp["rst2"]}, {cp["renb"]}, {cp["H"] * 0x01010101}u, {cp["H"] << 24}u, {dlbf__u3_QS}>(p); }}\n')
		mod = dlbf__u3__Module(src)
		if not mod.setup(smem):
			return st
		cand = {"ok": True, "mod": mod, "smem": smem, "cp": cp, "tm": {}}
		g = torch.Generator(device="cuda").manual_seed(17)
		for m in (128, 100, 97, 128):
			x = torch.randn(m, dlbf__u3_K_U, device="cuda", generator=g).to(torch.bfloat16)
			probes = ((3, 5, 8.0), (m - 1, dlbf__u3_K_U - 7, -16.0), (64, dlbf__u3_K_U // 2 + 3, 0.25), (1, dlbf__u3_K_U // 2 - 70, 2.0),
					  (90, dlbf__u3_K_U // 2 + 40, -0.5))
			for t, kk, s in probes:
				x[t] = 0
				x[t, kk] = s
			out = dlbf__u3__run(cand, x, m, torch.full((m, dlbf__u3_N_U), float("nan"), dtype=torch.bfloat16, device="cuda"))
			ref = F.linear(x, W)
			torch.cuda.synchronize()
			err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
			if not err < 5e-3 or not all(torch.equal(out[t], (s * W[:, kk].float()).to(torch.bfloat16)) for t, kk, s in probes):
				raise RuntimeError(f"selftest m={m}: rel err {err}")
		cand["tm"].clear()
		st = cand
	except Exception as ex:
		print(f"[u128] disabled: {type(ex).__name__}: {str(ex)[:200]}", file=sys.stderr)
		st = {"ok": False}
	return st


def dlbf__u3_run_u128(x, config, st):
	if not st.get("ok") or config.get("layer") != "unpooler":
		return None
	m = config["m"]
	if (not (dlbf__u3_U128_M[0] <= m <= dlbf__u3_U128_M[1]) or config.get("n") != dlbf__u3_N_U or x.dim() != 2 or x.shape[0] != m
			or x.shape[1] != dlbf__u3_K_U or not x.is_contiguous() or x.dtype != torch.bfloat16 or not x.is_cuda or x.data_ptr() % 16):
		return None
	return dlbf__u3__run(st, x, m)




dlbf__q2_SMEM_MAX = 227 * 1024
dlbf__q2_MMAX = 128


def _wg_ss_asm(n):
	nr = n // 2
	regs = ", ".join(f"%{i}" for i in range(nr))
	outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
	return (f'__device__ __forceinline__ void wg_ss_n{n}(float* d, u64 da, u64 db) {{\n'
			f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
			f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
			f'    : {outs} : "l"(da), "l"(db));\n}}\n')


dlbf__q2_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; TMap tmw; TMap tmo; u16* out; unsigned long long* trace; uint4* ws; unsigned* flags; const unsigned char* wp; const unsigned char* xp; int M; int MT; int NH; int PERM;
												 unsigned short perm[136]; };
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
""" + _CU_SMEM_MBAR + _CU_MBAR_ARRIVE_WAIT + _CU_TMA2D + r"""__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
__device__ __forceinline__ void sts128(u32 a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
""" + _CU_WGMMA + r""""""

dlbf__q2_BODY = r"""
template <int WN> __device__ __forceinline__ void WGSS(float* d, u64 da, u64 db);
@WGSS_SPECS@
template <int WN, int N>
__device__ __forceinline__ void store_direct(const float* acc, u16* out, int tok, int col, int M, int lane, int wq) {
	const int q = lane & 3, r0 = 16 * wq + (lane >> 2);
#pragma unroll
	for (int m4 = 0; m4 < WN / 32; ++m4) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			u32 w[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) w[i] = pack_bf2(acc[4 * (4 * m4 + i) + 2 * h], acc[4 * (4 * m4 + i) + 2 * h + 1]);
			{
				const bool hi = q & 2;
				const u32 s0 = hi ? w[0] : w[2], s1 = hi ? w[1] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 2), x1 = __shfl_xor_sync(0xffffffffu, s1, 2);
				if (hi) { w[0] = x0; w[1] = x1; } else { w[2] = x0; w[3] = x1; }
			}
			{
				const bool od = q & 1;
				const u32 s0 = od ? w[0] : w[1], s1 = od ? w[2] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 1), x1 = __shfl_xor_sync(0xffffffffu, s1, 1);
				if (od) { w[0] = x0; w[2] = x1; } else { w[1] = x0; w[3] = x1; }
			}
			const int row = tok + r0 + 8 * h;
			if (row < M)
				asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)row * N + col + 8 * (4 * m4 + q)),
										 "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
		}
	}
#pragma unroll
	for (int j = (WN / 32) * 4; j < WN / 8; ++j) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int row = tok + r0 + 8 * h;
			if (row < M)
				asm volatile("st.global.u32 [%0], %1;" :: "l"(out + (size_t)row * N + col + 8 * j + 2 * q),
										 "r"(pack_bf2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1])) : "memory");
		}
	}
}
""" + _CU_STORE_OUT + r"""template <int TM, int BN, int LAY, int S, int NS, int NKB, int N, int RED, int PERMC, int MTC, int NKBT, class WPBT, int WF>
__device__ __forceinline__ void vg_body(const P& p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	static_assert(TM == 64 && (LAY == 1 || LAY == 2), "LAY 1 / 2: 64 tokens");
	if (N == 2304) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	static_assert((S == 1 && RED == 0) || (S == 2 && RED == 9 && LAY == 2), "S 1, or the RED 9 cluster pair");
	constexpr int WN = LAY == 1 ? BN / 2 : BN;
	constexpr int NACC = WN / 2;
	constexpr int XB = TM * 128, WB = BN * 128, SB = XB + WB;
	constexpr int NCW = LAY == 2 ? 4 : 8;
	constexpr int PB = 128 * NACC * 4;
	static_assert(XB % 1024 == 0 && WB % 1024 == 0, "1024-B stage alignment");
	static_assert(WN % 8 == 0 && WN <= 256, "wgmma N");
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 bars = (smem_u32(sm_raw) + 1023) & ~1023u;
	const u32 full = bars, empty = bars + 8 * NS, rbar = bars + 16 * NS;
	const u32 ring = bars + 1024;
	const u32 rbuf = ring + NS * SB;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	constexpr int CLN = RED == 9 ? 2 : 1;
	const int bid = !PERMC ? (int)blockIdx.x
								: CLN == 1 ? (int)p.perm[blockIdx.x] : CLN * (int)p.perm[blockIdx.x / CLN] + (int)(blockIdx.x % CLN);
	const int r = S > 1 ? (bid & 1) : 0;
	const int rest = RED == 9 ? (bid >> 1) : bid / S;
	constexpr int NH5 = RED == 9 ? NKBT / S : 1;
	constexpr int NA5 = RED == 9 ? NKBT - (S - 1) * NH5 : 1;
	const bool fin5 = RED == 9 && r == S - 1;
	const int nkb = RED == 9 ? (fin5 ? NA5 : NH5) : NKB;
	const int mt = rest % MTC, nt = rest / MTC;
	const int tok0 = mt * TM, col0 = nt * BN;
	const int kb0 = RED == 9 ? (fin5 ? 0 : NA5 + r * NH5) : r * NKB;
	auto issue_own = [&](int slot, int kb) {
		if (!WF) tma2d(ring + slot * SB, &p.tmx, (kb0 + kb) * 64, tok0, full + 8 * slot);
		const u64 wb = WPBT::get();
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
								 :: "r"(ring + slot * SB + XB), "l"(wb + ((u64)nt * NKBT + (u64)(kb0 + kb)) * WB), "r"(WB), "r"(full + 8 * slot) : "memory");
		if (WF) tma2d(ring + slot * SB, &p.tmx, (kb0 + kb) * 64, tok0, full + 8 * slot);
	};
	constexpr u32 EXP = SB;
	const int NPRO = NS < nkb ? NS : nkb;
	if (tid == 0) {
		mbar_init(full, 1);
		mbar_init(full + 8, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		mbar_expect_arrive(full, EXP);
		issue_own(0, 0);
		mbar_expect_arrive(full + 8, EXP);
		issue_own(1, 1);
#pragma unroll
		for (int s = 2; s < NS; ++s) mbar_init(full + 8 * s, 1);
#pragma unroll
		for (int s = 0; s < NS; ++s) mbar_init(empty + 8 * s, NCW);
		mbar_init(rbar, 1);
		mbar_init(rbar + 8, 1);
		if (RED == 9) mbar_expect_arrive(rbar, PB / 4);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int s = 2; s < NPRO && s < NS; ++s) {
			mbar_expect_arrive(full + 8 * s, EXP);
			issue_own(s, s);
		}
	}
	__syncthreads();
	if (RED == 9) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
		if (tid == 0) {
			int slot = 0, ph = 0;
#pragma unroll 1
			for (int kb = NS; kb < nkb; ++kb) {
				mbar_wait(empty + 8 * slot, ph);
				mbar_expect_arrive(full + 8 * slot, EXP);
				issue_own(slot, kb);
				if (++slot == NS) { slot = 0; ph ^= 1; }
			}
		}
		if (RED == 9) { __syncwarp(); asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
	const int g = __shfl_sync(0xffffffffu, wg, 0) - 1, ct = tid & 127;
	const int wq = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
	float acc[NACC];
#pragma unroll
	for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
	const u32 woff = LAY == 1 ? g * (WN * 128) : 0;
	const u64 da0 = mkdesc(ring), db0 = mkdesc(ring + XB + woff);
	if constexpr (LAY == 1) {
		int slot = 0, ph = 0, pslot = 0;
#pragma unroll 1
		for (int kb = 0; kb < nkb; ++kb) {
			mbar_wait(full + 8 * slot, ph);
			const u64 so = (u64)(slot * (SB >> 4));
			wg_fence();
#pragma unroll
			for (int j = 0; j < 4; ++j) WGSS<WN>(acc, da0 + so + 2 * j, db0 + so + 2 * j);
			wg_commit();
			wg_wait<1>(); fence_acc<NACC>(acc);
			if (kb > 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty + 8 * pslot); }
			pslot = slot;
			if (++slot == NS) { slot = 0; ph ^= 1; }
		}
		wg_wait<0>(); fence_acc<NACC>(acc);
	} else {
		int slot = g, ph = 0, pslot = -1;
		if (slot >= NS) { slot -= NS; ph ^= 1; }
#pragma unroll 1
		for (int kb = g; kb < nkb; kb += 2) {
			mbar_wait(full + 8 * slot, ph);
			const u64 so = (u64)(slot * (SB >> 4));
			wg_fence();
#pragma unroll
			for (int j = 0; j < 4; ++j) WGSS<WN>(acc, da0 + so + 2 * j, db0 + so + 2 * j);
			wg_commit();
			wg_wait<1>(); fence_acc<NACC>(acc);
			if (pslot >= 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty + 8 * pslot); }
			pslot = slot;
			slot += 2; if (slot >= NS) { slot -= NS; ph ^= 1; }
		}
		wg_wait<0>(); fence_acc<NACC>(acc);
	}
	if (LAY == 2 && RED == 0) asm volatile("bar.sync 1, 256;" ::: "memory");
	const int tokw = tok0;
	const int colw = col0 + (LAY == 1 ? WN * g : 0);
	if constexpr (LAY == 2 && RED == 9) {
		constexpr int NQ = NACC / 4;
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		asm volatile("bar.sync 1, 256;" ::: "memory");
		if (g == 1) {
#pragma unroll
			for (int i = 0; i < NQ; ++i)
				sts128(ring + (i * 128 + ct) * 16, make_uint4(__float_as_uint(acc[4 * i]), __float_as_uint(acc[4 * i + 1]),
																											__float_as_uint(acc[4 * i + 2]), __float_as_uint(acc[4 * i + 3])));
		}
		asm volatile("bar.sync 1, 256;" ::: "memory");
		if (g == 0) {
#pragma unroll
			for (int i = 0; i < NQ; ++i) {
				const uint4 v = lds128(ring + (i * 128 + ct) * 16);
				acc[4 * i] += __uint_as_float(v.x); acc[4 * i + 1] += __uint_as_float(v.y);
				acc[4 * i + 2] += __uint_as_float(v.z); acc[4 * i + 3] += __uint_as_float(v.w);
			}
			const int slot64 = (wq & 1) * 32 + lane;
			if ((wq >> 1) != r) {
				u32 rdst, rmb;
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(rbuf + slot64 * 16), "r"(r ^ 1));
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(rbar), "r"(r ^ 1));
				static_assert(NACC % 8 == 4, "4 x v4 + 1 x v2 words per thread");
				constexpr int NW2 = NACC / 2, NV4 = NW2 / 4;
#pragma unroll
				for (int i = 0; i < NV4; ++i)
					asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
											 :: "r"(rdst + i * 64 * 16), "r"(pack_bf2(acc[8 * i], acc[8 * i + 1])), "r"(pack_bf2(acc[8 * i + 2], acc[8 * i + 3])),
													"r"(pack_bf2(acc[8 * i + 4], acc[8 * i + 5])), "r"(pack_bf2(acc[8 * i + 6], acc[8 * i + 7])), "r"(rmb) : "memory");
				asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
										 :: "r"(rdst - slot64 * 8 + NV4 * 64 * 16), "r"(pack_bf2(acc[8 * NV4], acc[8 * NV4 + 1])),
												"r"(pack_bf2(acc[8 * NV4 + 2], acc[8 * NV4 + 3])), "r"(rmb) : "memory");
			} else {
				mbar_wait(rbar, 0);
				constexpr int NW2 = NACC / 2, NV4 = NW2 / 4;
#pragma unroll
				for (int i = 0; i < NV4; ++i) {
					const uint4 v = lds128(rbuf + (i * 64 + slot64) * 16);
					acc[8 * i] += __uint_as_float(v.x << 16); acc[8 * i + 1] += __uint_as_float(v.x & 0xFFFF0000u);
					acc[8 * i + 2] += __uint_as_float(v.y << 16); acc[8 * i + 3] += __uint_as_float(v.y & 0xFFFF0000u);
					acc[8 * i + 4] += __uint_as_float(v.z << 16); acc[8 * i + 5] += __uint_as_float(v.z & 0xFFFF0000u);
					acc[8 * i + 6] += __uint_as_float(v.w << 16); acc[8 * i + 7] += __uint_as_float(v.w & 0xFFFF0000u);
				}
				{
					u32 v0, v1;
					asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v0), "=r"(v1) : "r"(rbuf + NV4 * 64 * 16 + slot64 * 8) : "memory");
					acc[8 * NV4] += __uint_as_float(v0 << 16); acc[8 * NV4 + 1] += __uint_as_float(v0 & 0xFFFF0000u);
					acc[8 * NV4 + 2] += __uint_as_float(v1 << 16); acc[8 * NV4 + 3] += __uint_as_float(v1 & 0xFFFF0000u);
				}
				store_out<WN, N>(acc, p, tokw, colw, lane, wq);
			}
		}
	} else if constexpr (LAY == 2) {
		if (g == 1) {
#pragma unroll
			for (int i = 0; i < NACC / 4; ++i)
				sts128(ring + (i * 128 + ct) * 16, make_uint4(__float_as_uint(acc[4 * i]), __float_as_uint(acc[4 * i + 1]),
																											__float_as_uint(acc[4 * i + 2]), __float_as_uint(acc[4 * i + 3])));
		}
		asm volatile("bar.sync 1, 256;" ::: "memory");
		if (g == 0) {
#pragma unroll
			for (int i = 0; i < NACC / 4; ++i) {
				const uint4 v = lds128(ring + (i * 128 + ct) * 16);
				acc[4 * i] += __uint_as_float(v.x); acc[4 * i + 1] += __uint_as_float(v.y);
				acc[4 * i + 2] += __uint_as_float(v.z); acc[4 * i + 3] += __uint_as_float(v.w);
			}
			store_out<WN, N>(acc, p, tokw, colw, lane, wq);
		}
	} else {
		store_out<WN, N>(acc, p, tokw, colw, lane, wq);
	}
}
"""


dlbf__q2_PROBE_SRC = r"""
__device__ __forceinline__ void vg_probe_body(int* out) {
	unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
	if (threadIdx.x == 0) out[blockIdx.x] = (int)sid;
	const unsigned long long t0 = gtime();
	while (gtime() - t0 < 30000ull) { }
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) vg_probe2(int* out) { vg_probe_body(out); }
extern "C" __global__ void __launch_bounds__(128, 1) vg_probex(int* out) { vg_probe_body(out); }
"""


class _SwizzledGemmModule(_Nvrtc):
	def __init__(self, src, name="vg.cu"):
		super().__init__(src, name)

	def launch(self, name, grid, block, smem, params):
		self.run(name, grid, block, smem, params)


def _gpc_probe(mod, name, grid, smem, cluster=0):
	out = torch.full((grid,), -1, dtype=torch.int32, device="cuda")
	f = mod.func(name, smem)
	if cluster > 8:
		mod.d.cuFuncSetAttribute(f, mod.d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
	try:
		mod.run(f, grid, 128 if name == "vg_probex" else 384, smem, struct.pack("<Q", out.data_ptr()), cluster=cluster)
	except RuntimeError:
		if not cluster:
			raise
		return None
	torch.cuda.synchronize()
	return out.tolist()


def _gpc_groups(mod):
	nsm = torch.cuda.get_device_properties(0).multi_processor_count
	grp = {}
	for cs in (16, 8):
		n = (nsm // cs) * cs
		o = _gpc_probe(mod, "vg_probex", n, 120 * 1024, cs)
		if o is None or min(o) < 0:
			continue
		for i in range(0, n, cs):
			key = min(o[i:i + cs])
			for sm in o[i:i + cs]:
				grp.setdefault(sm, ("c%d" % cs, key))
	for sm in range(nsm):
		grp.setdefault(sm, ("s", sm))
	return grp


def _gpc_perm(mod, ncta, smem, cluster=0, cl=2):
	units = ncta // cl
	o = _gpc_probe(mod, f"vg_probe{cl}", ncta, smem, cluster)
	if o is None or min(o) < 0:
		return None
	grp = _gpc_groups(mod)
	first = {}
	for u in range(units):
		first.setdefault(grp[o[u * cl]], u)
	order = sorted(range(units), key=lambda u: (first[grp[o[u * cl]]], u))
	perm = [0] * units
	for i, u in enumerate(order):
		perm[u] = i
	return perm


def _sm90_128():
	return (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
			and torch.cuda.get_device_properties(0).multi_processor_count >= 128)


def _row_selftest(run, W, ms, g, spec):
	for m in ms:
		x = torch.randn(m, W.shape[1], device="cuda", generator=g).to(torch.bfloat16)
		rows = [(r % m, c % W.shape[1], v) for r, c, v in spec]
		for r, c, v in rows:
			x[r] = 0
			x[r, c] = v
		out = run(x)
		ref = F.linear(x, W)
		torch.cuda.synchronize()
		err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
		if not err < 5e-3 or not all(torch.equal(out[r], (v * W[:, c].float()).to(torch.bfloat16)) for r, c, v in rows):
			raise RuntimeError(f"selftest m={m}: rel err {err}")


def _tmap(ptr, dims, strides, box):
	from cuda.bindings import driver as d
	err, tm = d.cuTensorMapEncodeTiled(
		d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, d.cuuint32_t(len(dims)), ptr,
		[d.cuuint64_t(v) for v in dims], [d.cuuint64_t(v) for v in strides], [d.cuuint32_t(v) for v in box],
		[d.cuuint32_t(1)] * len(dims), d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
		d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
		d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
	assert int(err) == 0, err
	return struct.pack("16Q", *[int(v) for v in tm.opaque])


def _tmap2d(ptr, rows, cols, box_rows, box_cols=64):
	return _tmap(ptr, (cols, rows), (cols * 2,), (box_cols, box_rows))


def _tmap_x3d(ptr, m, k, box_rows, units):
	return _tmap(ptr, (64, m, k // 64), (k * 2, 128), (64, box_rows, units))


def _xmap3(cache, x, m, k, box_rows, units):
	key = (x.data_ptr(), m, k, box_rows, units)
	b = cache.get(key)
	if b is None:
		if len(cache) > 512:
			cache.clear()
		b = cache[key] = _tmap_x3d(x.data_ptr(), m, k, box_rows, units)
	return b


def dlbf__q2_kname(layer, cfg):
	return f"kg_{layer}_" + "_".join(map(str, cfg))


def dlbf__q2_smem_bytes(cfg):
	TM, BN, LAY, S, NS, RED = cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[6]
	WN = BN // 2 if LAY == 1 else BN
	return 2048 + NS * (TM * 128 + BN * 128) + ((S - 1) * 128 * (WN // 2) * 4 if RED == 9 else 0)


def dlbf__q2_build(specs, wpb):
	wns = set()
	src_k = ""
	ents = {}
	for layer, n, k, cfg in specs:
		TM, BN, LAY, S, NS, RED, PERM = cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[6], cfg[8]
		WN = BN // 2 if LAY == 1 else BN
		wns.add(WN)
		nkb = k // 64 // S
		assert k % 64 == 0 and n % BN == 0
		kn = dlbf__q2_kname(layer, cfg)
		cl = "__cluster_dims__(2, 1, 1) " if RED == 9 else ""


		src_k += (f'struct WPB_{kn} {{ static __device__ __forceinline__ u64 get() {{ u64 r; '
				  f'asm volatile("{{ .reg .u32 z; .reg .u64 zz; mov.u32 z, %%dynamic_smem_size; shr.u32 z, z, 31; cvt.u64.u32 zz, z; '
				  f'mov.u64 %0, {wpb[(layer, cfg)]}; add.u64 %0, %0, zz; }}" : "=l"(r)); return r; }} }};\n')
		src_k += (f'extern "C" __global__ void {cl}__launch_bounds__(384, 1) {kn}(const __grid_constant__ P p) '
				  f'{{ vg_body<{TM}, {BN}, {LAY}, {S}, {NS}, {nkb}, {n}, {RED}, {PERM}, {dlbf__q2_MMAX // TM}, {k // 64}, WPB_{kn}, {cfg[9]}>(p); asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\"); }}\n')
		ents[(layer, cfg)] = {"kn": kn, "n": n, "k": k, "cfg": cfg, "smem": dlbf__q2_smem_bytes(cfg), "perm": None}
	specs_src = "".join(f"template <> __device__ __forceinline__ void WGSS<{n}>(float* d, u64 da, u64 db) {{ wg_ss_n{n}(d, da, db); }}\n"
						for n in sorted(wns))
	src = dlbf__q2_HEAD + "".join(_wg_ss_asm(n) for n in sorted(wns)) + dlbf__q2_BODY.replace("@WGSS_SPECS@", specs_src) + src_k + dlbf__q2_PROBE_SRC
	return _SwizzledGemmModule(src), ents


def _pack_w_sw128(w, bn):
	n, k = w.shape
	t = w.reshape(n // bn, bn, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(bn, device=w.device)
	c = torch.arange(8, device=w.device)
	idx = (c[None, :] ^ (r[:, None] & 7))[None, None, :, :, None].expand(*t.shape)
	return t.gather(3, idx).contiguous()


class dlbf__q2_VG:

	def __init__(self, weights, lcfgs):
		specs, packed, wpb = [], {}, {}
		for layer, cfg in lcfgs:
			w = weights[layer]
			specs.append((layer, w.shape[0], w.shape[1], cfg))
			key = (layer, cfg[1])
			if key not in packed:
				packed[key] = _pack_w_sw128(w.contiguous(), cfg[1])
			wpb[(layer, cfg)] = packed[key].data_ptr()
		self.packed = packed
		self.mod, self.ents = dlbf__q2_build(specs, wpb)
		for (layer, cfg), e in self.ents.items():
			e["wp"] = packed[(layer, cfg[1])]
			assert e["smem"] <= dlbf__q2_SMEM_MAX, (layer, cfg, e["smem"])
			ncta = (e["n"] // cfg[1]) * (dlbf__q2_MMAX // cfg[0]) * cfg[3]
			if cfg[8] and cfg[6] == 9 and ncta // 2 <= 136:
				e["perm"] = _gpc_perm(self.mod, ncta, e["smem"])
		self.xm = {}

	def run(self, x, layer, cfg):
		e = self.ents[(layer, cfg)]
		TM, BN, S = cfg[0], cfg[1], cfg[3]
		m, k = x.shape
		key = (x.data_ptr(), m, k, TM)
		tmx = self.xm.get(key)
		if tmx is None:
			tmx = self.xm[key] = _tmap2d(x.data_ptr(), m, k, TM)
		out = torch.empty((m, e["n"]), dtype=torch.bfloat16, device=x.device)
		mt = dlbf__q2_MMAX // TM
		ncta = (e["n"] // BN) * mt * S
		perm = e["perm"]
		args = tmx + bytes(256) + struct.pack("<QQQQQQiiii", out.data_ptr(), 0, 0, 0, e["wp"].data_ptr(), x.data_ptr(),
											  m, mt, (e["n"] // BN) * mt, 1 if perm else 0)
		args += struct.pack("<136H", *((perm or []) + [0] * (136 - len(perm or []))))
		self.mod.launch(e["kn"], ncta, 384, e["smem"], args)
		return out


dlbf__q2_G128Q_CFG = {
	"o": (64, 128, 1, 1, 9, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 2, 0, 0, 0),
	"qkv_gate": (64, 72, 2, 2, 12, 0, 9, 0, 1, 1, 0, 2, 1, 0, 0, 2, 0, 0, 0),
	"pooler": (64, 64, 2, 1, 14, 0, 0, 0, 0, 1, 0, 2, 1, 0, 0, 2, 0, 0, 0),
	"unpooler": (64, 128, 1, 1, 9, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 2, 0, 0, 0),
}
dlbf__q2_G128Q_M = (97, 128)


def _vg_prepare(tag, cfgs, vg, weights, ms, spec):
	st = {"ok": False, "cfg": {}}
	try:
		if not _sm90_128():
			return st
		lc = [(l, c) for l, c in cfgs.items() if l in weights]
		if not lc:
			return st
		V = vg(weights, lc)
		g = torch.Generator(device="cuda").manual_seed(11)
		for layer, cfg in lc:
			_row_selftest(lambda x: V.run(x, layer, cfg), weights[layer], ms, g, spec)
			st["cfg"][layer] = cfg
		st["V"] = V
		st["nk"] = {l: tuple(weights[l].shape) for l in st["cfg"]}
		st["ok"] = True
	except Exception as e:
		import sys
		print(f"[{tag}] disabled: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
		st = {"ok": False, "cfg": {}}
	return st


def _vg_run(x, config, st, mr):
	if not st.get("ok"):
		return None
	layer, m = config["layer"], config["m"]
	cfg = st["cfg"].get(layer)
	if cfg is None or not (mr[0] <= m <= mr[1]):
		return None
	n, k = st["nk"][layer]
	if (config["n"] != n or x.dim() != 2 or x.shape[0] != m or x.shape[1] != k or not x.is_contiguous()
			or x.data_ptr() % 16 or x.dtype != torch.bfloat16 or not x.is_cuda):
		return None
	return st["V"].run(x, layer, cfg)




dlbf__q3_SMEM_MAX = 227 * 1024
dlbf__q3_N_Q, dlbf__q3_K_Q = 2304, 8192
dlbf__q3_BN = 72
dlbf__q3_MT = 2


dlbf__q3_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; TMap tmx64; TMap tmx32; u16* out; unsigned long long* trace; const unsigned char* xp; int M; };
""" + _CU_SMEM_MBAR + r"""__device__ __forceinline__ void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_arrive_cl(u32 remote) {
	asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 b, int ph) {
	asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n"
							 :: "r"(b), "r"(ph) : "memory");
}
""" + _CU_TMA2D + r"""__device__ __forceinline__ uint4 lds128(u32 a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
""" + _CU_WGMMA + r""""""

dlbf__q3_BODY = r"""
template <int J0, int J1, int N>
__device__ __forceinline__ void store_cols(const float* acc, u16* out, int tok, int col, int M, int lane, int wq) {
	const int q = lane & 3, r0 = 16 * wq + (lane >> 2);
	constexpr int NG = (J1 - J0) / 4;
#pragma unroll
	for (int m4 = 0; m4 < NG; ++m4) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			u32 w[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) w[i] = pack_bf2(acc[4 * (J0 + 4 * m4 + i) + 2 * h], acc[4 * (J0 + 4 * m4 + i) + 2 * h + 1]);
			{
				const bool hi = q & 2;
				const u32 s0 = hi ? w[0] : w[2], s1 = hi ? w[1] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 2), x1 = __shfl_xor_sync(0xffffffffu, s1, 2);
				if (hi) { w[0] = x0; w[1] = x1; } else { w[2] = x0; w[3] = x1; }
			}
			{
				const bool od = q & 1;
				const u32 s0 = od ? w[0] : w[1], s1 = od ? w[2] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 1), x1 = __shfl_xor_sync(0xffffffffu, s1, 1);
				if (od) { w[0] = x0; w[2] = x1; } else { w[1] = x0; w[3] = x1; }
			}
			const int row = tok + r0 + 8 * h;
			if (row < M)
				asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)row * N + col + 8 * (J0 + 4 * m4 + q)),
										 "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
		}
	}
#pragma unroll
	for (int j = J0 + NG * 4; j < J1; ++j) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int row = tok + r0 + 8 * h;
			if (row < M)
				asm volatile("st.global.u32 [%0], %1;" :: "l"(out + (size_t)row * N + col + 8 * j + 2 * q),
										 "r"(pack_bf2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1])) : "memory");
		}
	}
}
template <int NS, int N, int NKBT, int MTC, int PERMC, int Q2, class WPBT, class PRMT>
__device__ __forceinline__ void mc_body(const P& p) {
	constexpr int WN = 72, NACC = 36, NQ = 9, CL = 2;
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	constexpr int XB = 128 * 128, XH = 64 * 128, WB = 72 * 128, SB = XB + WB;
	constexpr int NA = NKBT / 2 - Q2 / 2;
	constexpr int NST = NA + Q2;
	static_assert(Q2 >= 4 && Q2 % 2 == 0 && Q2 < NS, "solo phase 2; partner partial in the x halves of its slots");
	constexpr int RS = (NST - NS) % NS;
	static_assert(NS >= 3 && NS <= NST && XB % 1024 == 0, "cfg");
	constexpr u32 C1 = (u32)NQ * 1024;
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 bars = (smem_u32(sm_raw) + 1023) & ~1023u;
	const u32 full = bars, empty = bars + 8 * NS, rbar = bars + 16 * NS, rdy = bars + 16 * NS + 8;
	const u32 ring = bars + 1024;
	const u32 rbuf = ring + RS * SB;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int q = (int)(blockIdx.x % CL), r = q & 1;
	auto rbq = [&](int i, int s) -> u32 {
		return ring + (u32)(((NA + i / 4) % NS) * SB) + (u32)((1 - s) * XH) + (u32)((i % 4) * 2048);
	};
	const int cid = PERMC ? PRMT::get((int)(blockIdx.x / CL)) : (int)(blockIdx.x / CL);
	const int mt = cid % MTC, nt = cid / MTC;
	const int tok0 = mt * 128, col0 = nt * WN;
	auto kbof = [&](int j) { return (r == 0 || j >= NA) ? j : NKBT - NA + j; };
	auto issue_w = [&](int slot, int j) {
		const int kb = kbof(j);
		const u32 fb = full + 8 * slot;
		mbar_expect_arrive(fb, j >= NA ? XH + WB : XB + WB);
		const u64 wb = WPBT::get();
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
								 :: "r"(ring + slot * SB + XB), "l"(wb + ((u64)nt * NKBT + (u64)kb) * WB), "r"(WB), "r"(fb) : "memory");
	};
	auto issue_x = [&](int slot, int j) {
		const int kb = kbof(j);
		const u32 fb = full + 8 * slot;
		if (j >= NA) tma2d(ring + slot * SB + r * XH, &p.tmx64, kb * 64, tok0 + 64 * r, fb);
		else tma2d(ring + slot * SB, &p.tmx, kb * 64, tok0, fb);
	};
	if (tid == 0) {
#pragma unroll
		for (int s = 0; s < NS; ++s) { mbar_init(full + 8 * s, 1); mbar_init(empty + 8 * s, 8); }
		mbar_init(rbar, 1);
		mbar_expect_arrive(rbar, C1);
		mbar_init(rdy, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		issue_w(0, 0); issue_x(0, 0);
#pragma unroll 1
		for (int s = 1; s < NS; ++s) { issue_w(s, s); issue_x(s, s); }
	}
	__syncthreads();
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
		if (tid == 0) {
			int slot = 0, ph = 0;
#pragma unroll 1
			for (int j = NS; j < NST; ++j) {
				mbar_wait(empty + 8 * slot, ph);
				issue_w(slot, j);
				issue_x(slot, j);
				if (j == NA + 1) {
					u32 rr;
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rdy), "r"(q ^ 1));
					mbar_arrive_cl(rr);
				}
				if (++slot == NS) { slot = 0; ph ^= 1; }
			}
		}
		__syncwarp();
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
	const int g = __shfl_sync(0xffffffffu, wg, 0) - 1, ct = tid & 127;
	const int wq = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
	const bool fin = g == r;
	float acc[NACC];
#pragma unroll
	for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
	const u64 db0 = mkdesc(ring + XB), da1 = mkdesc(ring + g * 8192);
	int slot = 0, ph = 0, pslot = -1;
	auto release = [&](int s) {
		__syncwarp();
		if (lane == 0) mbar_arrive(empty + 8 * s);
	};
#pragma unroll 1
	for (int j = 0; j < NA; ++j) {
		mbar_wait(full + 8 * slot, ph);
		const u64 so = (u64)(slot * (SB >> 4));
		wg_fence();
#pragma unroll
		for (int jj = 0; jj < 4; ++jj) wg_ss_n72(acc, da1 + so + 2 * jj, db0 + so + 2 * jj);
		wg_commit();
		wg_wait<1>(); fence_acc<NACC>(acc);
		if (pslot >= 0) release(pslot);
		pslot = slot;
		if (++slot == NS) { slot = 0; ph ^= 1; }
	}
	wg_wait<0>(); fence_acc<NACC>(acc);
	release(pslot);
	{
		const int jend = fin ? NST : NA;
#pragma unroll 1
		for (int j = NA; j < jend; ++j) {
			mbar_wait(full + 8 * slot, ph);
			const u64 so = (u64)(slot * (SB >> 4));
			wg_fence();
#pragma unroll
			for (int jj = 0; jj < 4; ++jj) wg_ss_n72(acc, da1 + so + 2 * jj, db0 + so + 2 * jj);
			wg_commit();
			wg_wait<1>(); fence_acc<NACC>(acc);
			if (++slot == NS) { slot = 0; ph ^= 1; }
		}
		wg_wait<0>(); fence_acc<NACC>(acc);
	}
	if (!fin) {
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		mbar_wait(rdy, 0);
		u32 rdst, rmb;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(rbuf + ct * 16), "r"(q ^ 1));
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(rbar), "r"(q ^ 1));
		u32 rdA, rdB;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdA) : "r"(rbq(0, q ^ 1) + ct * 16), "r"(q ^ 1));
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdB) : "r"(rbq(4, q ^ 1) + ct * 8), "r"(q ^ 1));
#pragma unroll
		for (int i = 0; i < 4; ++i)
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
									 :: "r"(rdA + i * 2048), "r"(pack_bf2(acc[8 * i], acc[8 * i + 1])), "r"(pack_bf2(acc[8 * i + 2], acc[8 * i + 3])),
											"r"(pack_bf2(acc[8 * i + 4], acc[8 * i + 5])), "r"(pack_bf2(acc[8 * i + 6], acc[8 * i + 7])), "r"(rmb) : "memory");
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
								 :: "r"(rdB), "r"(pack_bf2(acc[32], acc[33])), "r"(pack_bf2(acc[34], acc[35])), "r"(rmb) : "memory");
		return;
	}
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	mbar_wait(rbar, 0);
#pragma unroll
	for (int i = 0; i < 4; ++i) {
		const uint4 v = lds128(rbq(i, r) + ct * 16);
		acc[8 * i] += __uint_as_float(v.x << 16); acc[8 * i + 1] += __uint_as_float(v.x & 0xFFFF0000u);
		acc[8 * i + 2] += __uint_as_float(v.y << 16); acc[8 * i + 3] += __uint_as_float(v.y & 0xFFFF0000u);
		acc[8 * i + 4] += __uint_as_float(v.z << 16); acc[8 * i + 5] += __uint_as_float(v.z & 0xFFFF0000u);
		acc[8 * i + 6] += __uint_as_float(v.w << 16); acc[8 * i + 7] += __uint_as_float(v.w & 0xFFFF0000u);
	}
	{
		u32 v0, v1;
		asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v0), "=r"(v1) : "r"(rbq(4, r) + ct * 8) : "memory");
		acc[32] += __uint_as_float(v0 << 16); acc[33] += __uint_as_float(v0 & 0xFFFF0000u);
		acc[34] += __uint_as_float(v1 << 16); acc[35] += __uint_as_float(v1 & 0xFFFF0000u);
	}
	store_cols<0, NQ, N>(acc, p.out, tok0 + 64 * r, col0, p.M, lane, wq);
}
"""


dlbf__q3_PROBE_SRC = r"""
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void vg_probe_body(int* out) {
	unsigned sid; asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
	if (threadIdx.x == 0) out[blockIdx.x] = (int)sid;
	const unsigned long long t0 = gtime();
	while (gtime() - t0 < 30000ull) { }
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) vg_probe2(int* out) { vg_probe_body(out); }
extern "C" __global__ void __launch_bounds__(128, 1) vg_probex(int* out) { vg_probe_body(out); }
"""


class dlbf__q3_Module(_Nvrtc):
	def __init__(self, src, name="p3.cu"):
		super().__init__(src, name)

	def launch(self, name, grid, block, smem, params):
		self.run(name, grid, block, smem, params)


def dlbf__q3_kname(cfg):
	return "ph_qkv_" + "_".join(map(str, cfg))


def dlbf__q3_smem_bytes(cfg):
	return 2048 + cfg[0] * (128 * 128 + dlbf__q3_BN * 128)


def dlbf__q3__u64_const(name, val):

	return (f'struct {name} {{ static __device__ __forceinline__ u64 get() {{ u64 r; '
			f'asm volatile("{{ .reg .u32 z; .reg .u64 zz; mov.u32 z, %%dynamic_smem_size; shr.u32 z, z, 31; cvt.u64.u32 zz, z; '
			f'mov.u64 %0, {val}; add.u64 %0, %0, zz; }}" : "=l"(r)); return r; }} }};\n')


def dlbf__q3__perm_struct(name, perm):
	if perm is None:
		return f"struct {name} {{ static __device__ __forceinline__ int get(int c) {{ return c; }} }};\n"
	words = []
	for i in range(0, len(perm), 8):
		v = 0
		for j, e in enumerate(perm[i:i + 8]):
			v |= (e & 0xFF) << (8 * j)
		words.append(v)
	s = f"struct {name} {{ static __device__ __forceinline__ int get(int c) {{ const int q = c >> 3; u64 w = {words[0]}ull;\n"
	for i in range(1, len(words)):
		s += f"  w = q == {i} ? {words[i]}ull : w;\n"
	s += "  return (int)((w >> (8 * (c & 7))) & 0xFF); } };\n"
	return s


class dlbf__q3_PH:

	def __init__(self, weights, cfg):
		w = weights["qkv_gate"].contiguous()
		assert tuple(w.shape) == (dlbf__q3_N_Q, dlbf__q3_K_Q)
		self.w = w
		self.wp = _pack_w_sw128(w, dlbf__q3_BN)
		self.ncta = (dlbf__q3_N_Q // dlbf__q3_BN) * dlbf__q3_MT * 2
		NS, PERM, Q2 = cfg[0], cfg[2], cfg[16]
		assert cfg[10] == 1 and Q2 >= 4, cfg
		self.smem = dlbf__q3_smem_bytes(cfg)
		assert self.smem <= dlbf__q3_SMEM_MAX, (cfg, self.smem)
		self.pmod = dlbf__q3_Module(dlbf__q3_PROBE_SRC, "p3probe.cu")
		prm = _gpc_perm(self.pmod, self.ncta, self.smem, 2) if PERM else None
		self.kn = kn = dlbf__q3_kname(cfg)
		src = dlbf__q3_HEAD + _wg_ss_asm(72) + dlbf__q3_BODY + dlbf__q3__u64_const("WPB", self.wp.data_ptr()) + dlbf__q3__perm_struct(f"PRM_{kn}", prm)
		src += (f'extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) {kn}(const __grid_constant__ P p) '
				f'{{ mc_body<{NS}, {dlbf__q3_N_Q}, {dlbf__q3_K_Q // 64}, {dlbf__q3_MT}, {1 if prm else 0}, {Q2}, WPB, PRM_{kn}>(p); asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\"); }}\n')
		self.mod = dlbf__q3_Module(src)
		self.xm = {}

	def run(self, x, out=None):
		m, k = x.shape
		key = (x.data_ptr(), m, k)
		tm = self.xm.get(key)
		if tm is None:
			tm = self.xm[key] = _tmap2d(x.data_ptr(), m, k, 128) + _tmap2d(x.data_ptr(), m, k, 64) + bytes(128)
		if out is None:
			out = torch.empty((m, dlbf__q3_N_Q), dtype=torch.bfloat16, device=x.device)
		args = tm + struct.pack("<QQQi", out.data_ptr(), 0, x.data_ptr(), m)
		self.mod.launch(self.kn, self.ncta, 384, self.smem, args)
		return out


dlbf__q3_G256Q_CFG = (9, 64, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 6)
dlbf__q3_G256Q_M = (240, 256)
dlbf__q3__G256Q_XMAX = 64


def dlbf__q3_prepare_g256q(weights):
	st = {"ok": False}
	try:
		if not _sm90_128():
			return st
		W = weights.get("qkv_gate") if hasattr(weights, "get") else None
		if W is None or tuple(W.shape) != (dlbf__q3_N_Q, dlbf__q3_K_Q) or W.dtype != torch.bfloat16 or not W.is_cuda:
			return st
		V = dlbf__q3_PH(weights, dlbf__q3_G256Q_CFG)
		_row_selftest(lambda x: V.run(x, out=torch.full((x.shape[0], dlbf__q3_N_Q), float("nan"), dtype=torch.bfloat16,
													 device="cuda")),
					  W, (256, 255, dlbf__q3_G256Q_M[0], 256), torch.Generator(device="cuda").manual_seed(13),
					  ((3, 5, 8.0), (-1, -7, -16.0), (130, 4100, 2.0 ** -3)))
		V.xm.clear()
		st = {"ok": True, "V": V}
	except Exception as e:
		import sys
		print(f"[g256q] disabled: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
		st = {"ok": False}
	return st


def dlbf__q3_run_g256q(x, config, st):
	if not st.get("ok"):
		return None
	m = config["m"]
	if config["layer"] != "qkv_gate" or not (dlbf__q3_G256Q_M[0] <= m <= dlbf__q3_G256Q_M[1]) or config["n"] != dlbf__q3_N_Q:
		return None
	if (x.dim() != 2 or x.shape[0] != m or x.shape[1] != dlbf__q3_K_Q or not x.is_contiguous() or x.dtype != torch.bfloat16
			or not x.is_cuda or x.data_ptr() % 16):
		return None
	V = st["V"]
	if len(V.xm) > dlbf__q3__G256Q_XMAX:
		V.xm.clear()
	return V.run(x)


# P5: pooler / unpooler at m = 16 / 32 on F12 weights. Kernel derived from vjeux/okc-2026 `sk2` (via alygg77's
# public OKC submission, Apache-2.0) and agent X's NVRTC port sk3.


dlbf__p5_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; const u8* W; const u16* x; u16* out; const u8* etab; u64* trc;
												 float scale; int M; int N; int K; int pad0; int pad1; };
template <u64 A> __device__ __forceinline__ const u8* cptr() { const u8* p; asm("mov.u64 %0, %1;" : "=l"(p) : "n"(A)); return p; }
""" + _CU_F12_RING + r"""__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ u32 lds32(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 lds64(u32 a) {
	uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ u32 lds16(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (u32)v; }
template <int MT, int TOKR, int XT>
__device__ __forceinline__ void rt_unit(float (&ra)[MT][4], u32 s0, u32 rb, int ui, int lane) {
	u32 b[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
	if (lane < 16)
		asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%8];\n\tld.shared.v4.u32 {%4,%5,%6,%7}, [%9];"
								 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]), "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
								 : "r"(rb + ui * 512), "r"(rb + ui * 512 + 16));
	const int rq = lane >> 3;
#pragma unroll
	for (int j = 0; j < 4; ++j)
#pragma unroll
		for (int mt = 0; mt < MT; ++mt) {
			const int rr = mt * 16 + (lane & 7) + 8 * (rq & 1);
			u32 a0, a1, a2, a3;
			ldsm_x4(s0 + ui * XT + rr * 128 + (((2 * j + (rq >> 1)) ^ ((ui * TOKR + rr) & 7)) << 4), a0, a1, a2, a3);
			mma_bf16(ra[mt], a0, a1, a2, a3, b[2 * j], b[2 * j + 1]);
		}
}
template <int MT>
__device__ __forceinline__ void rt_store(const float (&ra)[MT][4], float* lg0, int cta, int lane, int M) {
	float* lg = lg0 + 2 * cta + (lane & 3);
	if ((lane & 3) < 2) {
#pragma unroll
		for (int mt = 0; mt < MT; ++mt) {
			const int tok = mt * 16 + (lane >> 2);
			if (tok < M) lg[tok * 256] = ra[mt][0] + ra[mt][1];
			if (tok + 8 < M) lg[(tok + 8) * 256] = ra[mt][2] + ra[mt][3];
		}
	}
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, int NST, u64 WB, u64 EB, int LC,
					int XLAG, int MM, int NN, u32 SCB, int FL, int PDLM>
__device__ __forceinline__ void pk_body(const P& p) {
	constexpr int NW = NWR * WSK;
	constexpr bool ESC1 = (FL & 131072) != 0;
	constexpr int NE = (FL & 128) ? 0 : ESC1 ? 1 : NWR * NT;
	constexpr bool EARLYW = (FL & 67108864) != 0;
	constexpr bool RTR = (FL & 16777216) != 0;
	constexpr bool RTE = RTR && (FL & 8388608) != 0;
	constexpr int NC = NW * 32;
	constexpr int R = NWR * NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int T = UPW * NT;
	static_assert(ESC1 || NE == 0 || NWR * NT <= 4, "at most 4 escape tiles");
	constexpr int WBY = NW * T * 768;
	constexpr int ELB = ESC1 ? 16 + LC * 8 : 16 + NWR * NT * LC * 4;
	constexpr int LSK = UPS == 1 ? 6 : UPS == 2 ? 7 : UPS == 4 ? 8 : UPS == 8 ? 9 : 10;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int XB = (FL & 1073741824) ? 0 : XBY;
	constexpr int WBB = (FL & 536870912) ? 0 : WBY;
	constexpr int RBY = RTR ? UPS * 512 : 0;
	constexpr int WSB = WBY + RBY;
	constexpr int SST = (XBY + WSB + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = R + ((40 - (R % 32)) % 32);
	static_assert(XLAG >= 0 && XLAG < NSTAGE, "XLAG");
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const u32 sraw = (u32)__cvta_generic_to_shared(smem_raw);
	const u32 sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const u32 bars = sbase + NSTAGE * SST;
	const u32 full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
	const u32 etab_s = pbar + 16;
	float* corr = reinterpret_cast<float*>(gbase + (etab_s - sbase) + ELB);
	float* red = reinterpret_cast<float*>(gbase);
	const u8* Wp = WB ? cptr<WB>() : p.W;
	const u8* Ep = EB ? cptr<EB>() : p.etab;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = (int)blockIdx.x, ncta = (int)gridDim.x;
	const u8* wsrc = Wp + (size_t)cta * WSB;
	const size_t wstride = (size_t)ncta * WSB;
	if (tid == 0) {
		u64 ta = 0, tb = 0;
		{
			asm volatile("prefetch.tensormap [%0];" :: "l"(&p.xmap) : "memory");
			for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + NE + (RTR && !RTE ? 1 : 0)); }
			mbar_init(pbar, 1);
			mbar_init(cbar, NE > 0 ? NE + (RTR && !RTE ? 1 : 0) : 1);
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
			for (int s0i = 0; s0i < (PDLM == 2 ? NSTAGE : 1) && s0i < NST; ++s0i) {
				mbar_expect_tx(full0 + 8 * s0i, XB + WBB + RBY);
				if constexpr (WBB > 0) bulk_g2s(sbase + s0i * SST + XBY, wsrc + (size_t)s0i * wstride, WSB, full0 + 8 * s0i);
			}
		}
		if constexpr (NE > 0) {
			mbar_expect_tx(pbar, ELB);
			bulk_g2s(etab_s, Ep + (size_t)cta * ELB, ELB, pbar);
		}
		asm volatile("griddepcontrol.wait;" ::: "memory");
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}
	__syncthreads();
	if (warp == NW) {
		if (lane == 0) {
			for (int st = 1; st < NST + XLAG; ++st) {
				if (st < NST) {
					const int slot = st % NSTAGE;
					if (st >= NSTAGE) {
						mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
					}
					const u32 s0 = sbase + slot * SST;
					if (EARLYW || PDLM != 2 || st >= NSTAGE) {
						mbar_expect_tx(full0 + 8 * slot, XB + WBB + RBY);
						if constexpr (WBB > 0) bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WSB, full0 + 8 * slot);
					}
				}
				if constexpr (XLAG > 0 && XB > 0) {
					const int sx = st - XLAG;
					if (sx >= 0 && sx < NST) tma_load_3d(sbase + (sx % NSTAGE) * SST, &p.xmap, full0 + 8 * (sx % NSTAGE), 0, 0, sx * UPS);
				}
			}
		}
		__syncwarp();
		return;
	}
	if (RTR && !RTE && warp == NW + 1 + NE) {
		float ra[MT][4] = {};
		for (int st = 0; st < NST; ++st) {
			const int slot = st % NSTAGE;
			mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
			const u32 s0 = sbase + slot * SST;
#pragma unroll
			for (int ui = 0; ui < UPS; ++ui) rt_unit<MT, TOKR, XT>(ra, s0, s0 + XBY + WBY + (u32)lane * 32, ui, lane);
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(cbar);
		rt_store<MT>(ra, reinterpret_cast<float*>(p.trc), cta, lane, MM ? MM : p.M);
		return;
	}
	if (!ESC1 && NE > 0 && warp > NW) {
		const int et = warp - NW - 1;
		const u32* el = reinterpret_cast<const u32*>(gbase + (etab_s - sbase));
		mbar_wait(pbar, 0);
		const int cnt = (int)el[et];
		const u32 ea = lane < cnt ? el[4 + et * LC + lane] : 0u;
		const u32 eb2 = (LC > 32 && lane + 32 < cnt) ? el[4 + et * LC + 32 + lane] : 0u;
		const int sa = lane < cnt ? (int)((ea & 0x1FFFu) >> LSK) : -1;
		const int sb = (LC > 32 && lane + 32 < cnt) ? (int)((eb2 & 0x1FFFu) >> LSK) : -1;
		float E1r[8], E2r[8];
#pragma unroll
		for (int r = 0; r < 8; ++r) { E1r[r] = 0.f; E2r[r] = 0.f; }
		const float nd = -__uint_as_float(0x38000000u);
		const int tok = lane;
		float ra[MT][4] = {};
		for (int st = 0; st < NST; ++st) {
			const int slot = st % NSTAGE;
			mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
			u32 m0 = __ballot_sync(0xffffffffu, sa == st);
			u32 m1 = LC > 32 ? __ballot_sync(0xffffffffu, sb == st) : 0u;
			if (m0 | m1) {
				const u32 s0 = sbase + slot * SST;
				while (m0 | m1) {
					u32 e;
					if (m0) { const int i = __ffs(m0) - 1; m0 &= m0 - 1; e = __shfl_sync(0xffffffffu, ea, i); }
					else { const int i = __ffs(m1) - 1; m1 &= m1 - 1; e = __shfl_sync(0xffffffffu, eb2, i); }
					const u32 kl = e & (u32)(UPS * 64 - 1), kc = kl & 63u, u = kl >> 6;
					const int row = (int)((e >> 13) & 7u);
					const float val = __uint_as_float(e & 0xFFFF0000u);
					float x = 0.f;
					if (tok < TOKR)
						x = __uint_as_float(lds16(s0 + u * XT + (u32)tok * 128 + ((((kc >> 3) ^ (u32)(tok & 7))) << 4) + (kc & 7u) * 2) << 16);
#pragma unroll
					for (int r = 0; r < 8; ++r)
						if (row == r) { E1r[r] = fmaf(nd, x, E1r[r]); E2r[r] = fmaf(val, x, E2r[r]); }
				}
			}
			if constexpr (RTE) {
				const u32 s0r = sbase + slot * SST;
#pragma unroll
				for (int ui = et; ui < UPS; ui += NE) rt_unit<MT, TOKR, XT>(ra, s0r, s0r + XBY + WBY + (u32)lane * 32, ui, lane);
			}
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		if constexpr (RTE) {
			float* rp = corr + 2 * TOKS * RP;
#pragma unroll
			for (int mt = 0; mt < MT; ++mt)
#pragma unroll
				for (int q = 0; q < 4; ++q) rp[((et * MT + mt) * 4 + q) * 32 + lane] = ra[mt][q];
			named_bar(3, NE * 32);
			if (et == 0) {
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
#pragma unroll
					for (int q = 0; q < 4; ++q) {
						float v = rp[(mt * 4 + q) * 32 + lane];
#pragma unroll
						for (int w = 1; w < NE; ++w) v += rp[((w * MT + mt) * 4 + q) * 32 + lane];
						ra[mt][q] = v;
					}
				rt_store<MT>(ra, reinterpret_cast<float*>(p.trc), cta, lane, MM ? MM : p.M);
			}
		}
		if (tok < TOKS) {
#pragma unroll
			for (int r = 0; r < 8; r += 4) {
				*reinterpret_cast<float4*>(corr + tok * RP + 8 * et + r) = make_float4(E1r[r], E1r[r + 1], E1r[r + 2], E1r[r + 3]);
				*reinterpret_cast<float4*>(corr + (TOKS + tok) * RP + 8 * et + r) = make_float4(E2r[r], E2r[r + 1], E2r[r + 2], E2r[r + 3]);
			}
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(cbar);
		return;
	}
	const int wl = warp;
	const int wr = wl / WSK, wk = wl % WSK;
	const int g = lane >> 2, t4 = lane & 3;
	const int q8 = lane >> 3;
	const int chi = q8 >> 1;
	int trow[MT];
#pragma unroll
	for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q8 & 1) : (lane & 7);
	float acc[NACC][MT][NT][4];
#pragma unroll
	for (int c = 0; c < NACC; ++c)
#pragma unroll
		for (int mt = 0; mt < MT; ++mt)
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
	for (int st = 0; st < NST; ++st) {
		const int slot = st % NSTAGE;
		mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
		const u32 s0 = sbase + slot * SST;
		const u32 wb = s0 + XBY + (u32)wl * (T * 768);
		u32 b[T][8];
#pragma unroll
		for (int uu = 0; uu < UPW; ++uu) {
			const int ui = wk * UPW + uu;
			const u32 xt = s0 + ui * XT;
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) {
				uint4 L;
				uint2 N;
				const u32 tb = wb + (u32)(uu * NT + nt) * 768u;
				asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(L.x), "=r"(L.y), "=r"(L.z), "=r"(L.w) : "r"(tb + lane * 16));
				asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(N.x), "=r"(N.y) : "r"(tb + 512 + lane * 8));
				decode12(L.x, L.y, N.x, &b[uu * NT + nt][0]);
				decode12(L.z, L.w, N.y, &b[uu * NT + nt][4]);
			}
			u32 a[4][MT][4];
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
					ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
									a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
			if (UPW == 1 && uu == 0) {
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				__syncwarp();
				if (lane == 0) mbar_arrive(empty0 + 8 * slot);
			}
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
#pragma unroll
					for (int nt = 0; nt < NT; ++nt)
						mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3],
										 b[uu * NT + nt][2 * j], b[uu * NT + nt][2 * j + 1]);
		}
		if (UPW > 1) {
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
	}
	if constexpr (NE > 0) mbar_wait(cbar, 0);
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
	constexpr int R4 = R / 4;
	const float sc = SCB ? __uint_as_float(SCB) : p.scale;
	const int M = MM ? MM : p.M;
	const int N = NN ? NN : p.N;
	for (int idx = tid; idx < R4 * M; idx += NC) {
		const int tt = idx / R4, row = (idx - tt * R4) * 4;
		float4 v = *reinterpret_cast<const float4*>(red + tt * RP + row);
#pragma unroll
		for (int w = 1; w < WSK; ++w) {
			const float4 pp = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
			v.x += pp.x; v.y += pp.y; v.z += pp.z; v.w += pp.w;
		}
		if constexpr (NE > 0) {
			const float4 e1 = *reinterpret_cast<const float4*>(corr + tt * RP + row);
			v.x += e1.x; v.y += e1.y; v.z += e1.z; v.w += e1.w;
			const float4 e2 = *reinterpret_cast<const float4*>(corr + (TOKS + tt) * RP + row);
			v.x += e2.x; v.y += e2.y; v.z += e2.z; v.w += e2.w;
		}
		u16* o = p.out + (size_t)tt * N + cta * R + row;
		uint2 pk;
		pk.x = pack_bf2(v.x * sc, v.y * sc);
		pk.y = pack_bf2(v.z * sc, v.w * sc);
		*reinterpret_cast<uint2*>(o) = pk;
	}
}
"""


dlbf__p5_F12 = 1 << 20
dlbf__p5_FLAG_ESC1 = 1 << 17
dlbf__p5_FLAG_STR = 4096
dlbf__p5_CFG = {('pooler', 16): (32, 2, 2, 2, 2, 1, 120, 0, 1, 7), ('pooler', 32): (32, 2, 2, 2, 2, 1, 176, 0, 1, 7), ('unpooler', 16): (32, 2, 2, 2, 1, 1, 50, 0, 1, 7)}
dlbf__p5_OWN = set(dlbf__p5_CFG)
dlbf__p5_K_OF = {"pooler": 8192, "unpooler": 4096}
dlbf__p5_N_OF = {"pooler": 4096, "unpooler": 8192}
dlbf__p5_SMEM_LIMIT = 232_448
dlbf__p5_FAKE12 = 112


def dlbf__p5__xlag(cfg):
	return cfg[8] if len(cfg) > 8 else 0


def dlbf__p5__bake(cfg):
	return cfg[9] if len(cfg) > 9 else 0


def dlbf__p5__geom(cfg, layer, m, lc):
	R, NT, NWR, WSK, UPW, NACC, cap, fl = cfg[:8]
	tokr = 16 if m <= 16 else 32
	mt = 2 if tokr == 32 else 1
	ups = WSK * UPW
	nw = NWR * WSK
	t = UPW * NT
	wby = nw * t * 768
	xby = ups * tokr * 128
	nst = dlbf__p5_K_OF[layer] // (ups * 64)
	toks = 16 * mt
	rp = R + ((40 - (R % 32)) % 32)
	esc1 = bool(fl & dlbf__p5_FLAG_ESC1)
	elb = 16 + lc * 8 if esc1 else 16 + (R // 8) * lc * 4
	ne = 0 if fl & 128 else 1 if esc1 else R // 8
	nthr = (nw + 1 + ne + (1 if fl & dlbf__p5_FLAG_STR else 0)) * 32
	return dict(tokr=tokr, mt=mt, ups=ups, nw=nw, t=t, wby=wby, xby=xby, nst=nst, toks=toks, rp=rp, ne=ne, elb=elb,
				lc=lc, esc1=esc1, nthr=nthr)


def dlbf__p5__nstage(cfg, g):
	sst = (g["xby"] + g["wby"] + 1023) // 1024 * 1024
	extra = 1024 + 16 * 16 + 16 + g["elb"] + 2 * g["toks"] * g["rp"] * 4 + 64
	ring = min(cfg[6] * 1024, dlbf__p5_SMEM_LIMIT - extra)
	return max(2, min(16, g["nst"], ring // sst)), sst


def dlbf__p5__smem(g, nstage, sst):
	return 1024 + nstage * sst + 16 * nstage + 16 + g["elb"] + 2 * g["toks"] * g["rp"] * 4


def _bfp_selftested(tag, impl, run, weights):
	try:
		st = impl(weights)
	except Exception as ex:
		print(f"[{tag}] prepare failed, base keeps every shape: {type(ex).__name__}: {ex}", flush=True)
		return {"ent": {}}
	for key, e in st["ent"].items():
		layer, m = key[:2]
		try:
			gen = torch.Generator(device="cuda").manual_seed(1234 + m)
			x = torch.randn((m, e["k"]), generator=gen, device="cuda").to(torch.bfloat16)
			out = run(x, {"m": m, "n": e["n"], "k": e["k"], "layer": layer}, st)
			ref = x.float() @ weights[layer][: e["n"]].float().T
			err = float((out.float() - ref).norm() / ref.norm())
			e["ok"] = err < 5e-3
			if not e["ok"]:
				print(f"[{tag}] self-test failed for {(layer, m)}: rel err {err:.3e}", flush=True)
		except Exception as ex:
			e["ok"] = False
			print(f"[{tag}] self-test error for {(layer, m)}: {ex}", flush=True)
	torch.cuda.synchronize()
	return st


def _f12_tileunits(w):
	n, k = w.shape
	t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
	return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def _f12_compress_tu(w):
	tu = _f12_tileunits(w.contiguous())
	u = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	s, e, m = u >> 15, (u >> 7) & 0xFF, u & 0x7F
	elo = _f12_window(e, 16)
	c = e - elo
	esc = (c < 0) | (c > 15)
	c = torch.where(esc, torch.zeros_like(c), c)
	return {"lo": torch.where(esc, torch.zeros_like(u), ((c & 1) << 7) | m),
			"nib": torch.where(esc, torch.zeros_like(u), (s << 3) | (c >> 1)), "esc": esc, "u": u, "elo": elo}


def _f12_wstream(f, n_rows, R, NT, NWR, WSK, UPW):
	dev = f["lo"].device
	U = f["lo"].shape[1]
	ups, nw, T = WSK * UPW, NWR * WSK, UPW * NT
	S, C = U // ups, n_rows // R
	ar = lambda v: torch.arange(v, device=dev)
	s = ar(S).view(-1, 1, 1, 1, 1)
	c = ar(C).view(1, -1, 1, 1, 1)
	w = ar(nw).view(1, 1, -1, 1, 1)
	uu = ar(UPW).view(1, 1, 1, -1, 1)
	nt = ar(NT).view(1, 1, 1, 1, -1)
	tile = (c * (R // 8) + (w // WSK) * NT + nt).expand(S, C, nw, UPW, NT)
	unit = (s * ups + (w % WSK) * UPW + uu).expand(S, C, nw, UPW, NT)
	lo = f["lo"][tile, unit].reshape(S, C, nw, T, 512).to(torch.uint8)
	nw8 = _f12_pack_nib8(f["nib"][tile, unit].reshape(S, C, nw, T, 32, 2, 8))
	nb = nw8.contiguous().view(torch.uint8).reshape(S, C, nw, T, 256)
	return torch.cat([lo, nb], -1).contiguous().view(-1)


def _f12_escapes(f):
	idx = f["esc"].nonzero()
	tile, unit, lane, i = idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]
	row = tile * 8 + (lane >> 2)
	k = unit * 64 + 16 * (i >> 2) + 8 * ((i >> 1) & 1) + 2 * (lane & 3) + (i & 1)
	t = (f["u"][idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]].to(torch.int32) << 16).view(torch.float32)
	fv = t * (2.0 ** (dlbf__p5_FAKE12 - f["elo"]))
	fb16 = fv.to(torch.bfloat16)
	if not bool((torch.isfinite(fv) & (fb16.float() == fv) & (fb16.float() * (2.0 ** (f["elo"] - dlbf__p5_FAKE12)) == t)).all()):
		return None
	return row, k, fb16.view(torch.int16).to(torch.int64) & 0xFFFF


def _f12_elist12(f, n_rows, R, UPS=None):
	r = _f12_escapes(f)
	if r is None:
		return None
	row, k, fb = r
	dev = row.device
	C, NE = n_rows // R, R // 8
	cta, et, rit = row // R, (row % R) // 8, row % 8
	key = (cta * NE + et).long()
	cnt = torch.bincount(key, minlength=C * NE)
	cmax = int(cnt.max()) if cnt.numel() else 0
	if cmax > 64 or (k.numel() and int(k.max()) >= 8192) or NE > 4:
		return None
	lc = 32 if cmax <= 32 else 64
	o = torch.argsort(key * 8192 + k)
	key, ent = key[o], (k | (rit << 13)).long()[o] | (fb[o] << 16)
	st0 = torch.cumsum(cnt, 0) - cnt
	j = torch.arange(key.numel(), device=dev) - st0[key]
	buf = torch.zeros(C, 4 + NE * lc, dtype=torch.int64, device=dev)
	buf[:, :NE] = cnt.view(C, NE)
	buf.view(-1)[(key // NE) * (4 + NE * lc) + 4 + (key % NE) * lc + j] = ent
	buf = torch.where(buf >= 2 ** 31, buf - 2 ** 32, buf).to(torch.int32)
	return {"buf": buf.contiguous(), "lc": lc, "n": int(cnt.sum()), "cmax": cmax}


class dlbf__p5__Module(_Nvrtc):
	def __init__(self, src, name="pu5.cu"):
		super().__init__(src, name)

	def launch(self, f, grid, block, smem, params):
		self.run(f, grid, block, smem, params, pdl=True)


dlbf__p5__TM = {}


def dlbf__p5__prepare_impl(weights):
	inst = [(layer, m, "", cfg) for (layer, m), cfg in dlbf__p5_CFG.items()]
	st = {"ent": {}, "keep": []}
	comps, wss, ess = {}, {}, {}
	for layer, m, tag, cfg in inst:
		R, NT, NWR, WSK, UPW, NACC, cap, fl = cfg[:8]
		assert R == NWR * NT * 8 and m in (16, 32), cfg
		n_rows = dlbf__p5_N_OF[layer]
		if layer not in comps:
			comps[layer] = _f12_compress_tu(weights[layer][:n_rows])
		f = comps[layer]
		esc1 = bool(fl & dlbf__p5_FLAG_ESC1)
		if ((R // 8 > 4 and not esc1) or WSK * UPW * 64 > 1024 or n_rows % R or (dlbf__p5_K_OF[layer] // (WSK * UPW * 64)) > 64
				or (esc1 and WSK * UPW * 64 > 512)):
			print(f"[pu5] {(layer, m, tag)} cfg {cfg} unsupported", flush=True)
			continue
		wkey = (layer, R, NT, NWR, WSK, UPW)
		if wkey not in wss:
			wss[wkey] = _f12_wstream(f, n_rows, R, NT, NWR, WSK, UPW)
		ws = wss[wkey]
		ekey = (layer, R, WSK * UPW, esc1)
		if ekey not in ess:
			assert not esc1, "the ESC1 escape list is not built in"
			ess[ekey] = _f12_elist12(f, n_rows, R)
		es = ess[ekey]
		if es is None:
			print(f"[pu5] {(layer, m, tag)}: escapes do not fit: left to the base", flush=True)
			continue
		g = dlbf__p5__geom(cfg, layer, m, es["lc"])
		nstage, sst = dlbf__p5__nstage(cfg, g)
		smem = dlbf__p5__smem(g, nstage, sst)
		if smem > dlbf__p5_SMEM_LIMIT or dlbf__p5__xlag(cfg) >= nstage:
			print(f"[pu5] {(layer, m, tag)} needs {smem} B smem / xlag {dlbf__p5__xlag(cfg)} vs nstage {nstage}: skipped", flush=True)
			continue
		ncta = n_rows // R
		scale = 2.0 ** (f["elo"] - dlbf__p5_FAKE12)
		st["ent"][(layer, m, tag)] = dict(cfg=cfg, ws=ws, es=es, n=n_rows, k=dlbf__p5_K_OF[layer], g=g, nthr=g["nthr"],
										  ncta=ncta, smem=smem, kn=f"pu5_{layer}_{m}{tag}", nstage=nstage, sst=sst,
										  ok=True, scale=scale)
	src = dlbf__p5_SRC
	for (layer, m, tag), e in st["ent"].items():
		R, NT, NWR, WSK, UPW, NACC, cap, fl = e["cfg"][:8]
		g = e["g"]
		bk = dlbf__p5__bake(e["cfg"])
		wb = f"{e['ws'].data_ptr()}ull" if bk & 1 else "0ull"
		eb = f"{e['es']['buf'].data_ptr()}ull" if bk & 2 else "0ull"
		mm, nn = (m, e["n"]) if bk & 4 else (0, 0)
		scb = struct.unpack("<I", struct.pack("<f", e["scale"]))[0] if bk & 4 else 0
		kfl = fl & ~dlbf__p5_F12
		src += (f'extern "C" __global__ void __launch_bounds__({e["nthr"]}, 1) {e["kn"]}(const __grid_constant__ P p) '
				f'{{ pk_body<{g["mt"]}, {g["tokr"]}, {NT}, {NWR}, {WSK}, {UPW}, {e["nstage"]}, {NACC}, {g["nst"]}, '
				f'{wb}, {eb}, {g["lc"]}, {dlbf__p5__xlag(e["cfg"])}, {mm}, {nn}, {scb}u, {kfl}, '
				f'{2 if layer == "pooler" else 1}>(p); }}\n')
	st["src"] = src
	st["mod"] = dlbf__p5__Module(src)
	for key, e in st["ent"].items():
		e["f"] = st["mod"].func(e["kn"], e["smem"])
		if key[0] == "pooler":
			d_ = st["mod"].d
			d_.cuFuncSetAttribute(e["f"], d_.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
	torch.cuda.synchronize()
	return st


def dlbf__p5_run_pu5(x, config, state):
	m, layer = config["m"], config["layer"]
	if (layer, m) not in dlbf__p5_OWN:
		return None
	e = state["ent"].get((layer, m, ""))
	if e is None or not e["ok"] or config["n"] != e["n"] or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	n, k = e["n"], e["k"]
	g = e["g"]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	tm = _xmap3(dlbf__p5__TM, x, m, k, g["tokr"], g["ups"])
	params = tm + struct.pack("<QQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(), out.data_ptr(), e["es"]["buf"].data_ptr(),
							  0, e["scale"], m, n, k, 0, 0)
	state["mod"].launch(e["f"], e["ncta"], e["nthr"], e["smem"], params)
	return out


# H: unpooler m = 32 on the F12 weight stream. Kernel structure derived from vjeux/okc-2026 `sk2` (via alygg77's
# public OKC submission, Apache-2.0), agent X's NVRTC port sk3 and agent F's sk11.


dlbf__hh_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; const u8* W; const u16* x; u16* out; const u8* E; const uint2* etab; u64* trc;
												 float scale; int M; int N; int K; int pad0; int pad1; TMap wmap; };
template <u64 A> __device__ __forceinline__ const u8* cptr() {
	const u8* p; asm("mov.u64 %0, %1;" : "=l"(p) : "n"(A));
	return p;
}
""" + _CU_F12_RING + r"""__device__ __forceinline__ void sts32(u32 a, u32 v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ u32 lds32(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 lds64(u32 a) {
	uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ u32 lds16(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (u32)v; }
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, int NST, u64 WB, int LC, int PDLM>
__device__ __forceinline__ void skh_body(const P& p) {
	static_assert(UPW >= 2, "slot release after the last unit of the stage");
	constexpr int NW = NWR * WSK;
	constexpr int NARR = NW + 1;
	constexpr int NC = NW * 32;
	constexpr int R = NWR * NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int T = UPW * NT;
	constexpr int TB = 768;
	constexpr int WBY = NW * T * TB;
	constexpr int ELB = 16 + LC * 8;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int SST = (XBY + WBY + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = R + ((40 - (R % 32)) % 32);
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const u32 sraw = (u32)__cvta_generic_to_shared(smem_raw);
	const u32 sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const u32 bars = sbase + NSTAGE * SST;
	const u32 full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
	const u32 etab_s = pbar + 32;
	float* corr = reinterpret_cast<float*>(gbase + (etab_s - sbase) + ELB);
	float* red = reinterpret_cast<float*>(gbase);
	const u8* Wp = cptr<WB>();
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = (int)blockIdx.x, ncta = (int)gridDim.x;
	const u8* wsrc = Wp + (size_t)cta * WBY;
	const size_t wstride = (size_t)ncta * WBY;
	if (tid == 0) {
		asm volatile("prefetch.tensormap [%0];" :: "l"(&p.xmap) : "memory");
		for (int i = 0; i < NSTAGE; ++i) {
			mbar_init(full0 + 8 * i, 1);
			mbar_init(empty0 + 8 * i, NARR);
		}
		mbar_init(pbar, 1);
		mbar_init(cbar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		{
			mbar_expect_tx(full0, XBY + WBY);
			bulk_g2s(sbase + XBY, wsrc, WBY, full0);
		}
		mbar_expect_tx(pbar, ELB);
		bulk_g2s(etab_s, reinterpret_cast<const u8*>(p.etab) + (size_t)cta * ELB, ELB, pbar);
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if constexpr (PDLM != 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		tma_load_3d(sbase, &p.xmap, full0, 0, 0, 0);
	}
	__syncthreads();
	if (warp == NW) {
		if (lane == 0) {
			for (int st = 1; st < NST; ++st) {
				const int slot = st % NSTAGE;
				if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
				const u32 s0 = sbase + slot * SST;
				if (PDLM != 2 || st >= NSTAGE) {
					mbar_expect_tx(full0 + 8 * slot, XBY + WBY);
					bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
				}
				tma_load_3d(s0, &p.xmap, full0 + 8 * slot, 0, 0, st * UPS);
			}
		}
		__syncwarp();
		return;
	}
	if (warp == NW + 1) {
		for (int i = lane; i < 2 * TOKS * RP; i += 32) corr[i] = 0.f;
		mbar_wait(pbar, 0);
		const u32 corr_s = etab_s + ELB;
		const int cnt = (int)lds32(etab_s);
		int ptr = 0;
		uint2 nx = cnt > 0 ? lds64(etab_s + 16) : make_uint2(0xFFFFFFFFu, 0u);
		const float nd = -__uint_as_float(0x38000000u);
		const int tok = lane;
		for (int st = 0; st < NST; ++st) {
			const int slot = st % NSTAGE;
			mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
			const u32 s0 = sbase + slot * SST;
			while ((nx.x >> 16) == (u32)st) {
				const u32 kl = nx.x & (u32)(UPS * 64 - 1), kc = kl & 63u, u = kl >> 6;
				const int row = (int)((nx.x >> 9) & 127u);
				const float val = __uint_as_float(nx.y);
				float x = 0.f;
				if (tok < TOKR)
					x = __uint_as_float(lds16(s0 + u * XT + (u32)tok * 128 + ((((kc >> 3) ^ (u32)(tok & 7))) << 4) + (kc & 7u) * 2) << 16);
				if (tok < TOKS) {
					const u32 c1 = corr_s + (u32)(tok * RP + row) * 4u, c2 = corr_s + (u32)((TOKS + tok) * RP + row) * 4u;
					const float v1 = __uint_as_float(lds32(c1)), v2 = __uint_as_float(lds32(c2));
					sts32(c1, __float_as_uint(fmaf(nd, x, v1)));
					sts32(c2, __float_as_uint(fmaf(val, x, v2)));
				}
				++ptr;
				nx = ptr < cnt ? lds64(etab_s + 16 + (u32)ptr * 8u) : make_uint2(0xFFFFFFFFu, 0u);
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(cbar);
		return;
	}
	const int wl = warp;
	const int wr = wl / WSK, wk = wl % WSK;
	const int g = lane >> 2, t4 = lane & 3;
	const int q8 = lane >> 3;
	const int chi = q8 >> 1;
	int trow[MT];
#pragma unroll
	for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q8 & 1) : (lane & 7);
	float acc[NACC][MT][NT][4];
#pragma unroll
	for (int c = 0; c < NACC; ++c)
#pragma unroll
		for (int mt = 0; mt < MT; ++mt)
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
	for (int st = 0; st < NST; ++st) {
		const int slot = st % NSTAGE;
		mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
		const u32 s0 = sbase + slot * SST;
		constexpr int TU = UPW * NT;
		const u32 wb = s0 + XBY + (u32)wl * (TU * TB);
		u32 b[TU][8];
#pragma unroll
		for (int uu = 0; uu < UPW; ++uu) {
			const int ui = wk * UPW + uu;
			const u32 xt = s0 + ui * XT;
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) {
				uint4 L;
				uint2 N;
				const u32 tb = wb + (u32)(uu * NT + nt) * 768u;
				asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(L.x), "=r"(L.y), "=r"(L.z), "=r"(L.w) : "r"(tb + lane * 16));
				asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(N.x), "=r"(N.y) : "r"(tb + 512 + lane * 8));
				decode12(L.x, L.y, N.x, &b[uu * NT + nt][0]);
				decode12(L.z, L.w, N.y, &b[uu * NT + nt][4]);
			}
			u32 a[4][MT][4];
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
					ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
									a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
#pragma unroll
					for (int nt = 0; nt < NT; ++nt)
						mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3],
										 b[uu * NT + nt][2 * j], b[uu * NT + nt][2 * j + 1]);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(empty0 + 8 * slot);
	}
	mbar_wait(cbar, 0);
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
	constexpr int R4 = R / 4;
	const float sc = p.scale;
	const int M = p.M;
	for (int idx = tid; idx < R4 * M; idx += NC) {
		const int tt = idx / R4, row = (idx - tt * R4) * 4;
		float4 v = *reinterpret_cast<const float4*>(red + tt * RP + row);
#pragma unroll
		for (int w = 1; w < WSK; ++w) {
			const float4 pp = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
			v.x += pp.x; v.y += pp.y; v.z += pp.z; v.w += pp.w;
		}
		const float4 e1 = *reinterpret_cast<const float4*>(corr + tt * RP + row);
		v.x += e1.x; v.y += e1.y; v.z += e1.z; v.w += e1.w;
		const float4 e2 = *reinterpret_cast<const float4*>(corr + (TOKS + tt) * RP + row);
		v.x += e2.x; v.y += e2.y; v.z += e2.z; v.w += e2.w;
		u16* o = p.out + (size_t)tt * p.N + cta * R + row;
		uint2 pk;
		pk.x = pack_bf2(v.x * sc, v.y * sc);
		pk.y = pack_bf2(v.z * sc, v.w * sc);
		*reinterpret_cast<uint2*>(o) = pk;
	}
}
"""


dlbf__hh_CFG = {("unpooler", 32): (64, 4, 2, 2, 2, 1, 160)}
dlbf__hh_NK = {"unpooler": (8192, 4096)}
dlbf__hh_SMEM_LIMIT = 232_448
dlbf__hh_FAKE12 = 112
dlbf__hh_ESC1_CAP = 2048


def dlbf__hh__geom(cfg, layer, m, lc):
	R, NT, NWR, WSK, UPW, NACC, cap = cfg
	n, k = dlbf__hh_NK[layer]
	tokr = 8 if m <= 8 else 16 if m <= 16 else 32
	mt = 2 if tokr == 32 else 1
	ups, nw, t = WSK * UPW, NWR * WSK, UPW * NT
	g = dict(tokr=tokr, mt=mt, ups=ups, nw=nw, wby=nw * t * 768, xby=ups * tokr * 128, nst=k // (ups * 64),
			 toks=16 * mt, rp=R + ((40 - (R % 32)) % 32), elb=16 + lc * 8, lc=lc, nthr=(nw + 2) * 32)

	sst = (g["xby"] + g["wby"] + 1023) // 1024 * 1024
	fixed = g["elb"] + 2 * g["toks"] * g["rp"] * 4
	ring = min(cap * 1024, dlbf__hh_SMEM_LIMIT - (1024 + 16 * 16 + 16 + 64 + 16 + fixed))
	g["nstage"] = nstage = max(2, min(16, g["nst"], ring // sst))
	g["sst"] = sst
	g["smem"] = 1024 + nstage * sst + 16 * nstage + 16 + fixed + 16
	return g


def dlbf__hh__elist1(f, n_rows, R, UPS):
	r = _f12_escapes(f)
	if r is None:
		return None
	row, k, fb = r
	dev = row.device
	C = n_rows // R
	s_, kl = (k // (UPS * 64)).long(), (k % (UPS * 64)).long()
	cta, rl = (row // R).long(), (row % R).long()
	cnt = torch.bincount(cta, minlength=C)
	cmax = int(cnt.max()) if cnt.numel() else 0
	if cmax > dlbf__hh_ESC1_CAP:
		return None
	cap = max(2, (cmax + 1) // 2 * 2)
	o = torch.argsort(((cta * 65536 + s_) * 128 + rl) * 512 + kl)
	cta, ex, ey = cta[o], (kl | (rl << 9) | (s_ << 16))[o], (fb << 16)[o]
	st0 = torch.cumsum(cnt, 0) - cnt
	j = torch.arange(cta.numel(), device=dev) - st0[cta]
	buf = torch.zeros(C, 2 + cap, 2, dtype=torch.int64, device=dev)
	buf[:, 0, 0] = cnt
	buf[cta, 2 + j, 0] = ex
	buf[cta, 2 + j, 1] = ey
	buf = torch.where(buf >= 2 ** 31, buf - 2 ** 32, buf).to(torch.int32)
	return {"buf": buf.contiguous(), "lc": cap}


class dlbf__hh__Module(_Nvrtc):
	def __init__(self, src, name="skh.cu"):
		super().__init__(src, name)

	def launch(self, f, grid, block, smem, params):
		self.run(f, grid, block, smem, params, pdl=True)


dlbf__hh__TM = {}


def dlbf__hh__prepare_impl(weights):
	st = {"ent": {}}
	src = dlbf__hh_SRC
	for (layer, m), cfg in dlbf__hh_CFG.items():
		R, NT, NWR, WSK, UPW, NACC, cap = cfg
		n_rows, k = dlbf__hh_NK[layer]
		f = _f12_compress_tu(weights[layer][:n_rows])
		ws = _f12_wstream(f, n_rows, R, NT, NWR, WSK, UPW)
		es = dlbf__hh__elist1(f, n_rows, R, WSK * UPW)
		if es is None:
			print(f"[skh] {(layer, m)}: F12 escapes do not fit (count / fake domain): left to the base", flush=True)
			continue
		g = dlbf__hh__geom(cfg, layer, m, es["lc"])
		if g["smem"] > dlbf__hh_SMEM_LIMIT:
			print(f"[skh] {(layer, m)} needs {g['smem']} B smem: left to the base", flush=True)
			continue
		kn = f"skh_{layer}_{m}"
		st["ent"][(layer, m)] = dict(ws=ws, es=es, n=n_rows, k=k, g=g, grid=n_rows // R, kn=kn, ok=True,
									 scale=2.0 ** (f["elo"] - dlbf__hh_FAKE12))
		src += (f'extern "C" __global__ void __launch_bounds__({g["nthr"]}, 1) {kn}(const __grid_constant__ P p) '
				f'{{ skh_body<{g["mt"]}, {g["tokr"]}, {NT}, {NWR}, {WSK}, {UPW}, {g["nstage"]}, {NACC}, {g["nst"]}, '
				f'{ws.data_ptr()}ull, {g["lc"]}, 1>(p); }}\n')
	st["mod"] = dlbf__hh__Module(src)
	for e in st["ent"].values():
		e["f"] = st["mod"].func(e["kn"], e["g"]["smem"])
	torch.cuda.synchronize()
	return st


def dlbf__hh_run_skh(x, config, state):
	e = state["ent"].get((config["layer"], config["m"]))
	if e is None or not e["ok"] or config["n"] != e["n"] or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	m, n, k, g = config["m"], e["n"], e["k"], e["g"]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	eb = e["es"]["buf"].data_ptr()

	params = _xmap3(dlbf__hh__TM, x, m, k, g["tokr"], g["ups"]) + struct.pack("<QQQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(),
															   out.data_ptr(), eb, eb, 0, e["scale"], m, n, k, 0, 0) +\
		bytes(56) + bytes(128)
	state["mod"].launch(e["f"], e["grid"], g["nthr"], g["smem"], params)
	return out


# V2: qkv_gate at m = 8 and 16: agent F's sk11 ring kernel (derived from vjeux/okc-2026 `sk2` via alygg77's public
# OKC submission, Apache-2.0) with V2's x-lag producer.


dlbf__q8_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; const u8* W; const u16* x; u16* out; const u32* el; u64* trc; float* part; u32* cnt;
												 float scale; int M; int N; int K; int pad0; int pad1; };
template <u64 A> __device__ __forceinline__ const u8* cptr() { const u8* p; asm("mov.u64 %0, %1;" : "=l"(p) : "n"(A)); return p; }
""" + _CU_F12_RING + r"""__device__ __forceinline__ u32 lds16(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (u32)v; }
template <int MT, int TOKR, int NT, int WSK, int UPW, int NSTAGE, int NACC, int NST, u64 WB, int LC, int R,
					u64 EB, int MM, int NN, u32 SCB>
__device__ __forceinline__ void skv_body(const P& p) {
	constexpr int NW = WSK;
	constexpr int NE = NT;
	constexpr int NC = NW * 32;
	constexpr int RV = NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int T = UPW * NT;
	constexpr int TUW = 768 * NT;
	constexpr int WBY = NW * UPW * TUW;
	constexpr int HDR = NT <= 4 ? 4 : 8;
	constexpr int ELB = 4 * HDR + NT * LC * 4;
	constexpr int LSK = UPS == 1 ? 6 : UPS == 2 ? 7 : UPS == 4 ? 8 : UPS == 8 ? 9 : 10;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int SST = (XBY + WBY + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = RV + ((40 - (RV % 32)) % 32);
	constexpr int XLAG = 1;
	static_assert(R == 8 * NT && R % 4 == 0, "R");
	static_assert(XLAG < NSTAGE, "XLAG < NSTAGE");
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const u32 sraw = (u32)__cvta_generic_to_shared(smem_raw);
	const u32 sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const u32 bars = sbase + NSTAGE * SST;
	const u32 full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
	const u32 etab_s = pbar + 32;
	float* corr = reinterpret_cast<float*>(gbase + (etab_s - sbase) + ELB);
	float* red = reinterpret_cast<float*>(gbase);
	const u8* Wp = cptr<WB>();
	const u8* Ep = cptr<EB>();
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = (int)blockIdx.x, ncta = (int)gridDim.x;
	const u8* wsrc = Wp + (size_t)cta * WBY;
	const size_t wstride = (size_t)ncta * WBY;
	if (tid == 0) {
		if (p.pad0 == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"(&p.xmap) : "memory");
		for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + NE); }
		mbar_init(pbar, 1);
		mbar_init(cbar, NE);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		mbar_expect_tx(full0, XBY + WBY);
		bulk_g2s(sbase + XBY, wsrc, WBY, full0);
		mbar_expect_tx(pbar, ELB);
		bulk_g2s(etab_s, Ep + (size_t)cta * ELB, ELB, pbar);
	}
	__syncthreads();
	if (warp == NW) {
		if (lane == 0) {
			for (int st = 1; st < NST + XLAG; ++st) {
				if (p.pad0 == 2 && st == p.pad1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
				if (st < NST) {
					const int slot = st % NSTAGE;
					if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
					const u32 s0 = sbase + slot * SST;
					mbar_expect_tx(full0 + 8 * slot, XBY + WBY);
					bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
				}
				const int sx = st - XLAG;
				if (sx >= 0 && sx < NST) {
					const int xs = sx % NSTAGE;
					tma_load_3d(sbase + xs * SST, &p.xmap, full0 + 8 * xs, 0, 0, sx * UPS);
				}
			}
		}
		__syncwarp();
		return;
	}
	if (warp > NW) {
		const int et = warp - NW - 1;
		const u32* el = reinterpret_cast<const u32*>(gbase + (etab_s - sbase));
		mbar_wait_sleep(pbar, 0);
		const int cnt = (int)el[et];
		const u32 ea = lane < cnt ? el[HDR + et * LC + lane] : 0u;
		const u32 eb2 = (LC > 32 && lane + 32 < cnt) ? el[HDR + et * LC + 32 + lane] : 0u;
		const int sa = lane < cnt ? (int)((ea & 0x1FFFu) >> LSK) : -1;
		const int sb = (LC > 32 && lane + 32 < cnt) ? (int)((eb2 & 0x1FFFu) >> LSK) : -1;
		float E1r[8], E2r[8];
#pragma unroll
		for (int r = 0; r < 8; ++r) { E1r[r] = 0.f; E2r[r] = 0.f; }
		const float nd = -__uint_as_float(0x38000000u);
		const int tok = lane;
		for (int st = 0; st < NST; ++st) {
			const int slot = st % NSTAGE;
			mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
			u32 m0 = __ballot_sync(0xffffffffu, sa == st);
			u32 m1 = LC > 32 ? __ballot_sync(0xffffffffu, sb == st) : 0u;
			if (m0 | m1) {
				const u32 s0 = sbase + slot * SST;
				while (m0 | m1) {
					u32 e;
					if (m0) { const int i = __ffs(m0) - 1; m0 &= m0 - 1; e = __shfl_sync(0xffffffffu, ea, i); }
					else { const int i = __ffs(m1) - 1; m1 &= m1 - 1; e = __shfl_sync(0xffffffffu, eb2, i); }
					const u32 kl = e & (u32)(UPS * 64 - 1), kc = kl & 63u, u = kl >> 6;
					const int row = (int)((e >> 13) & 7u);
					const float val = __uint_as_float(e & 0xFFFF0000u);
					float x = 0.f;
					if (tok < TOKR)
						x = __uint_as_float(lds16(s0 + u * XT + (u32)tok * 128 + ((((kc >> 3) ^ (u32)(tok & 7))) << 4) + (kc & 7u) * 2) << 16);
#pragma unroll
					for (int r = 0; r < 8; ++r)
						if (row == r) { E1r[r] = fmaf(nd, x, E1r[r]); E2r[r] = fmaf(val, x, E2r[r]); }
				}
			}
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		if (tok < TOKS) {
#pragma unroll
			for (int r = 0; r < 8; r += 4) {
				*reinterpret_cast<float4*>(corr + tok * RP + 8 * et + r) = make_float4(E1r[r], E1r[r + 1], E1r[r + 2], E1r[r + 3]);
				*reinterpret_cast<float4*>(corr + (TOKS + tok) * RP + 8 * et + r) = make_float4(E2r[r], E2r[r + 1], E2r[r + 2], E2r[r + 3]);
			}
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(cbar);
		return;
	}
	const int wk = warp;
	u16* outp = nullptr;
	asm volatile("mov.b64 %0, %1;" : "=l"(outp) : "l"(p.out));
	if (lane == 0) { u32 t_; asm volatile("ld.volatile.global.b32 %0, [%1];" : "=r"(t_) : "l"(outp + (size_t)cta * R)); }
	const int g = lane >> 2, t4 = lane & 3;
	const int q8 = lane >> 3;
	const int chi = q8 >> 1;
	int trow[MT];
#pragma unroll
	for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q8 & 1) : (lane & 7);
	float acc[NACC][MT][NT][4];
#pragma unroll
	for (int c = 0; c < NACC; ++c)
#pragma unroll
		for (int mt = 0; mt < MT; ++mt)
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
	for (int st = 0; st < NST; ++st) {
		const int slot = st % NSTAGE;
		mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
		const u32 s0 = sbase + slot * SST;
		const u32 wb = s0 + XBY + (u32)wk * (UPW * TUW);
		u32 b[T][8];
#pragma unroll
		for (int uu = 0; uu < UPW; ++uu) {
			const int ui = wk * UPW + uu;
			const u32 xt = s0 + ui * XT;
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) {
				uint4 L;
				uint2 N;
				const u32 tb = wb + (u32)uu * TUW + (u32)nt * 768u;
				asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(L.x), "=r"(L.y), "=r"(L.z), "=r"(L.w) : "r"(tb + (u32)lane * 16));
				asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(N.x), "=r"(N.y) : "r"(tb + 512 + (u32)lane * 8));
				decode12(L.x, L.y, N.x, &b[uu * NT + nt][0]);
				decode12(L.z, L.w, N.y, &b[uu * NT + nt][4]);
			}
			u32 a[4][MT][4];
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
					ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
									a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
#pragma unroll
					for (int nt = 0; nt < NT; ++nt)
						mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3],
										 b[uu * NT + nt][2 * j], b[uu * NT + nt][2 * j + 1]);
		}
		if (UPW > 1) {
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
	}
	mbar_wait(cbar, 0);
	named_bar(1, NC);
#pragma unroll
	for (int mt = 0; mt < MT; ++mt)
#pragma unroll
		for (int nt = 0; nt < NT; ++nt) {
			const int row = nt * 8 + 2 * t4;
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
	const float sc = __uint_as_float(SCB);
	const int M = MM, N = NN;
	constexpr int R4 = R / 4;
	for (int idx = tid; idx < R4 * M; idx += NC) {
		const int tt = idx / R4, row = (idx - tt * R4) * 4;
		float4 v = *reinterpret_cast<const float4*>(red + tt * RP + row);
#pragma unroll
		for (int w = 1; w < WSK; ++w) {
			const float4 pp = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
			v.x += pp.x; v.y += pp.y; v.z += pp.z; v.w += pp.w;
		}
		const float4 e1 = *reinterpret_cast<const float4*>(corr + tt * RP + row);
		v.x += e1.x; v.y += e1.y; v.z += e1.z; v.w += e1.w;
		const float4 e2 = *reinterpret_cast<const float4*>(corr + (TOKS + tt) * RP + row);
		v.x += e2.x; v.y += e2.y; v.z += e2.z; v.w += e2.w;
		uint2 pk;
		pk.x = pack_bf2(v.x * sc, v.y * sc);
		pk.y = pack_bf2(v.z * sc, v.w * sc);
		*reinterpret_cast<uint2*>(outp + (size_t)tt * N + cta * R + row) = pk;
	}
}
"""


dlbf__q8_CFG = {
	("qkv_gate", 8): (24, 3, 4, 2, 2, 144),
	("qkv_gate", 16): (24, 3, 4, 2, 2, 200),
}
DLC_QTRG = {8: 12, 16: 12}
dlbf__q8_K_OF = {"qkv_gate": 8192}
dlbf__q8_N_OF = {"qkv_gate": 2304}
dlbf__q8_SMEM_LIMIT = 232_448
dlbf__q8_FAKE12 = 112


def dlbf__q8__geom(cfg, layer, m, lc):
	R, NT, WSK, UPW, NACC, cap = cfg
	tokr = 8 if m <= 8 else 16 if m <= 16 else 32
	mt = 2 if tokr == 32 else 1
	ups = WSK * UPW
	wby = WSK * UPW * 768 * NT
	xby = ups * tokr * 128
	nst = dlbf__q8_K_OF[layer] // (ups * 64)
	toks = 16 * mt
	rp = R + ((40 - (R % 32)) % 32)
	elb = 4 * (4 if NT <= 4 else 8) + NT * lc * 4
	return dict(tokr=tokr, mt=mt, ups=ups, wby=wby, xby=xby, nst=nst, toks=toks, rp=rp, elb=elb, lc=lc)


def dlbf__q8__nstage(cfg, g):
	sst = (g["xby"] + g["wby"] + 1023) // 1024 * 1024
	extra = 1024 + 16 * 16 + 16 + g["elb"] + 2 * g["toks"] * g["rp"] * 4 + 64
	ring = min(cfg[5] * 1024, dlbf__q8_SMEM_LIMIT - extra)
	return max(2, min(16, g["nst"], ring // sst)), sst


def dlbf__q8__smem(g, nstage, sst):
	return 1024 + nstage * sst + 16 * nstage + 32 + g["elb"] + 2 * g["toks"] * g["rp"] * 4


def dlbf__q8__elist(f, nrb, NT):
	r = _f12_escapes(f)
	if r is None:
		return None
	row, k, fb = r
	dev = row.device
	g, key = row % 8, row // 8
	cnt = torch.bincount(key, minlength=nrb * NT)
	cmax = int(cnt.max()) if cnt.numel() else 0
	HDR = 4 if NT <= 4 else 8
	if cmax > 64:
		return None
	lc = 32 if cmax <= 32 else 64
	o = torch.argsort(key * 8192 + k)
	key, ent = key[o], (k | (g << 13)).long()[o] | (fb[o] << 16)
	st0 = torch.cumsum(cnt, 0) - cnt
	j = torch.arange(key.numel(), device=dev) - st0[key]
	row = HDR + NT * lc
	buf = torch.zeros(nrb, row, dtype=torch.int64, device=dev)
	buf[:, :NT] = cnt.view(nrb, NT)
	buf.view(-1)[(key // NT) * row + HDR + (key % NT) * lc + j] = ent
	buf = torch.where(buf >= 2 ** 31, buf - 2 ** 32, buf).to(torch.int32)
	return {"buf": buf.contiguous(), "lc": lc}


class dlbf__q8__Module(_Nvrtc):
	def __init__(self, src, name="qkvb.cu"):
		super().__init__(src, name)

	def launch(self, f, grid, block, smem, params):
		self.run(f, grid, block, smem, params)


dlbf__q8__TM = {}


def dlbf__q8__prepare_impl(weights):
	st = {"ent": {}}
	layer = "qkv_gate"
	n_rows, K = dlbf__q8_N_OF[layer], dlbf__q8_K_OF[layer]
	f = _f12_compress_tu(weights[layer][:n_rows])
	src = dlbf__q8_SRC
	packs = {}
	for (layer, m), cfg in dlbf__q8_CFG.items():
		R, NT, WSK, UPW, NACC, cap = cfg
		nrb = n_rows // R
		if (R, NT, WSK, UPW) not in packs:
			packs[(R, NT, WSK, UPW)] = (_f12_wstream(f, n_rows, R, NT, 1, WSK, UPW), dlbf__q8__elist(f, nrb, NT))
		ws, el = packs[(R, NT, WSK, UPW)]
		if el is None:
			print(f"[qkvb] {(layer, m)}: escapes do not fit: left to the base", flush=True)
			continue
		g = dlbf__q8__geom(cfg, layer, m, el["lc"])
		nstage, sst = dlbf__q8__nstage(cfg, g)
		smem = dlbf__q8__smem(g, nstage, sst)
		if smem > dlbf__q8_SMEM_LIMIT:
			print(f"[qkvb] {(layer, m)} needs {smem} B smem: left to the base", flush=True)
			continue
		nthr = (WSK + 1 + NT) * 32
		kn = f"qkvb_{layer}_{m}"
		scale = 2.0 ** (f["elo"] - dlbf__q8_FAKE12)
		scb = struct.unpack("<I", struct.pack("<f", scale))[0]
		src += (f'extern "C" __global__ void __launch_bounds__({nthr}, 1) {kn}(const __grid_constant__ P p) '
				f'{{ skv_body<{g["mt"]}, {g["tokr"]}, {NT}, {WSK}, {UPW}, {nstage}, {NACC}, {g["nst"]}, '
				f'{ws.data_ptr()}ull, {g["lc"]}, {R}, {el["buf"].data_ptr()}ull, {m}, {n_rows}, {scb}u>(p); }}\n')
		st["ent"][(layer, m)] = dict(ws=ws, el=el["buf"], n=n_rows, k=K, g=g, nthr=nthr, ncta=nrb, smem=smem, kn=kn,
									 ok=True, scale=scale)
	st["mod"] = dlbf__q8__Module(src)
	for e in st["ent"].values():
		e["f"] = st["mod"].func(e["kn"], e["smem"])
	torch.cuda.synchronize()
	return st


def dlbf__q8_run_qkvb(x, config, state):
	m, layer = config["m"], config["layer"]
	e = state["ent"].get((layer, m))
	if e is None or not e["ok"] or config["n"] != e["n"] or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	n, k = e["n"], e["k"]
	g = e["g"]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	tm = _xmap3(dlbf__q8__TM, x, m, k, g["tokr"], g["ups"])
	params = tm + struct.pack("<QQQQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(), out.data_ptr(), e["el"].data_ptr(),
							  0, 0, 0, e["scale"], m, n, k, *((2, DLC_QTRG[m]) if config.get("trig", 0) and m in DLC_QTRG
																		 else (int(config.get("trig", 0)), 0)))
	state["mod"].launch(e["f"], e["ncta"], e["nthr"], e["smem"], params)
	return out


# F: skinny GEMM on F12 weights for qkv_gate m = 32 and o m = 16. Kernel structure derived from vjeux/okc-2026
# `sk2` (via alygg77's public OKC submission, Apache-2.0) and agent X's NVRTC port.


dlbf__f1_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; const u8* W; const u16* x; u16* out; const u8* E; const uint2* etab; u64* trc;
												 float scale; int M; int N; int K; int pad0; int pad1;
												 const float* fst; const float* fa1; const float* fb1; const float* fg; u16* fu; float* fz; };
template <u64 A> __device__ __forceinline__ const u8* cptr() { const u8* p; asm("mov.u64 %0, %1;" : "=l"(p) : "n"(A)); return p; }
""" + _CU_F12_RING + r"""__device__ __forceinline__ u32 lds16(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (u32)v; }
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, int NACC, int NST, u64 WB, int LC, int PDLM, int FOLD = 0>
__device__ __forceinline__ void sk11_body(const P& p) {
	constexpr int NW = NWR * WSK;
	constexpr int NE = NWR * NT;
	constexpr int NC = NW * 32;
	constexpr int R = NWR * NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int T = UPW * NT;
	static_assert(NWR * NT <= 4, "at most 4 escape tiles (header holds 4 counts)");
	constexpr int WBY = NW * T * 768;
	constexpr int ELB = 16 + NWR * NT * LC * 4;
	constexpr int LSK = UPS == 1 ? 6 : UPS == 2 ? 7 : UPS == 4 ? 8 : 9;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int SST = (XBY + WBY + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = R + ((40 - (R % 32)) % 32);
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const u32 sraw = (u32)__cvta_generic_to_shared(smem_raw);
	const u32 sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const u32 bars = sbase + NSTAGE * SST;
	const u32 full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8;
	const u32 etab_s = pbar + 16;
	float* corr = reinterpret_cast<float*>(gbase + (etab_s - sbase) + ELB);
	float* red = reinterpret_cast<float*>(gbase);
	const u8* Wp = WB ? cptr<WB>() : p.W;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = (int)blockIdx.x, ncta = (int)gridDim.x;
	const u8* wsrc = Wp + (size_t)cta * WBY;
	const size_t wstride = (size_t)ncta * WBY;
	if (tid == 0) {
		asm volatile("prefetch.tensormap [%0];" :: "l"(&p.xmap) : "memory");
		for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + NE); }
		mbar_init(pbar, 1);
		mbar_init(cbar, NE);
		if constexpr (FOLD != 0) mbar_init(etab_s + ELB + (2 * TOKS * RP + 20 * R) * 4, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		{
			mbar_expect_tx(full0, XBY + WBY);
			bulk_g2s(sbase + XBY, wsrc, WBY, full0);
		}
		mbar_expect_tx(pbar, ELB);
		bulk_g2s(etab_s, reinterpret_cast<const u8*>(p.etab) + (size_t)cta * ELB, ELB, pbar);
		if constexpr (FOLD != 0) {
			const u32 fs = etab_s + ELB + 2 * TOKS * RP * 4, fb = fs + 20 * R * 4;
			mbar_expect_tx(fb, (p.M + 3) * R * 4);
			bulk_g2s(fs + R * 4, p.fb1 + cta * R, R * 4, fb);
			bulk_g2s(fs + 18 * R * 4, p.fa1 + cta * R, R * 4, fb);
			bulk_g2s(fs + 19 * R * 4, p.fg + cta * R, R * 4, fb);
			for (int tt = 0; tt < p.M; ++tt) bulk_g2s(fs + (2 + tt) * R * 4, p.fst + (size_t)tt * p.N + cta * R, R * 4, fb);
		}
		asm volatile("griddepcontrol.wait;" ::: "memory");
		if constexpr (PDLM != 3) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		tma_load_3d(sbase, &p.xmap, full0, 0, 0, 0);
	}
	__syncthreads();
	if (FOLD != 0 && warp > NW) {
		float* scl = corr + 2 * TOKS * RP;
		constexpr int RF4 = R / 4;
		mbar_wait(etab_s + ELB + (2 * TOKS * RP + 20 * R) * 4, 0);
		for (int i = tid - (NW + 1) * 32; i < p.M * RF4 + RF4; i += NE * 32) {
			if (i < p.M * RF4) {
				const int tt = i / RF4, c4 = (i - tt * RF4) * 4, col = cta * R + c4;
				float4 s = *reinterpret_cast<const float4*>(scl + 2 * R + tt * R + c4);
				const float4 al = *reinterpret_cast<const float4*>(scl + 18 * R + c4), gg = *reinterpret_cast<const float4*>(scl + 19 * R + c4);
				s = make_float4(al.x * s.x, al.y * s.y, al.z * s.z, al.w * s.w);
				uint2 pu;
				pu.x = pack_bf2(s.x * gg.x, s.y * gg.y);
				pu.y = pack_bf2(s.z * gg.z, s.w * gg.w);
				*reinterpret_cast<uint2*>(p.fu + (size_t)tt * p.N + col) = pu;
				*reinterpret_cast<float4*>(scl + 2 * R + tt * R + c4) = s;
			} else {
				const int c4 = (i - p.M * RF4) * 4;
				const float4 be = *reinterpret_cast<const float4*>(scl + R + c4), gg = *reinterpret_cast<const float4*>(scl + 19 * R + c4);
				*reinterpret_cast<float4*>(scl + c4) = make_float4(be.x * gg.x, be.y * gg.y, be.z * gg.z, be.w * gg.w);
			}
		}
	}
	if (warp == NW) {
		if (lane == 0) {
			for (int st = 1; st < NST; ++st) {
				const int slot = st % NSTAGE;
				if (st >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
				const u32 s0 = sbase + slot * SST;
				if (PDLM != 2 || st >= NSTAGE) {
					mbar_expect_tx(full0 + 8 * slot, XBY + WBY);
					bulk_g2s(s0 + XBY, wsrc + (size_t)st * wstride, WBY, full0 + 8 * slot);
				}
				tma_load_3d(s0, &p.xmap, full0 + 8 * slot, 0, 0, st * UPS);
			}
		}
		__syncwarp();
		return;
	}
	if (warp > NW) {
		const int et = warp - NW - 1;
		const u32* el = reinterpret_cast<const u32*>(gbase + (etab_s - sbase));
		mbar_wait(pbar, 0);
		const int cnt = (int)el[et];
		const u32 ea = lane < cnt ? el[4 + et * LC + lane] : 0u;
		const u32 eb2 = (LC > 32 && lane + 32 < cnt) ? el[4 + et * LC + 32 + lane] : 0u;
		const int sa = lane < cnt ? (int)((ea & 0x1FFFu) >> LSK) : -1;
		const int sb = (LC > 32 && lane + 32 < cnt) ? (int)((eb2 & 0x1FFFu) >> LSK) : -1;
		float E1r[8], E2r[8];
#pragma unroll
		for (int r = 0; r < 8; ++r) { E1r[r] = 0.f; E2r[r] = 0.f; }
		const float nd = -__uint_as_float(0x38000000u);
		const int tok = lane;
		for (int st = 0; st < NST; ++st) {
			const int slot = st % NSTAGE;
			mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
			u32 m0 = __ballot_sync(0xffffffffu, sa == st);
			u32 m1 = LC > 32 ? __ballot_sync(0xffffffffu, sb == st) : 0u;
			if (m0 | m1) {
				const u32 s0 = sbase + slot * SST;
				while (m0 | m1) {
					u32 e;
					if (m0) { const int i = __ffs(m0) - 1; m0 &= m0 - 1; e = __shfl_sync(0xffffffffu, ea, i); }
					else { const int i = __ffs(m1) - 1; m1 &= m1 - 1; e = __shfl_sync(0xffffffffu, eb2, i); }
					const u32 kl = e & (u32)(UPS * 64 - 1), kc = kl & 63u, u = kl >> 6;
					const int row = (int)((e >> 13) & 7u);
					const float val = __uint_as_float(e & 0xFFFF0000u);
					float x = 0.f;
					if (tok < TOKR)
						x = __uint_as_float(lds16(s0 + u * XT + (u32)tok * 128 + ((((kc >> 3) ^ (u32)(tok & 7))) << 4) + (kc & 7u) * 2) << 16);
#pragma unroll
					for (int r = 0; r < 8; ++r)
						if (row == r) { E1r[r] = fmaf(nd, x, E1r[r]); E2r[r] = fmaf(val, x, E2r[r]); }
				}
			}
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		if (tok < TOKS) {
#pragma unroll
			for (int r = 0; r < 8; r += 4) {
				*reinterpret_cast<float4*>(corr + tok * RP + 8 * et + r) = make_float4(E1r[r], E1r[r + 1], E1r[r + 2], E1r[r + 3]);
				*reinterpret_cast<float4*>(corr + (TOKS + tok) * RP + 8 * et + r) = make_float4(E2r[r], E2r[r + 1], E2r[r + 2], E2r[r + 3]);
			}
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(cbar);
		return;
	}
	const int wl = warp;
	const int wr = wl / WSK, wk = wl % WSK;
	const int g = lane >> 2, t4 = lane & 3;
	const int q8 = lane >> 3;
	const int chi = q8 >> 1;
	int trow[MT];
#pragma unroll
	for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q8 & 1) : (lane & 7);
	float acc[NACC][MT][NT][4];
#pragma unroll
	for (int c = 0; c < NACC; ++c)
#pragma unroll
		for (int mt = 0; mt < MT; ++mt)
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
	for (int st = 0; st < NST; ++st) {
		const int slot = st % NSTAGE;
		mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
		const u32 s0 = sbase + slot * SST;
		const u32 wb = s0 + XBY + (u32)wl * (T * 768);
		u32 b[T][8];
#pragma unroll
		for (int uu = 0; uu < UPW; ++uu) {
			const int ui = wk * UPW + uu;
			const u32 xt = s0 + ui * XT;
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) {
				uint4 L;
				uint2 N;
				const u32 tb = wb + (u32)(uu * NT + nt) * 768u;
				asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(L.x), "=r"(L.y), "=r"(L.z), "=r"(L.w) : "r"(tb + lane * 16));
				asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(N.x), "=r"(N.y) : "r"(tb + 512 + lane * 8));
				decode12(L.x, L.y, N.x, &b[uu * NT + nt][0]);
				decode12(L.z, L.w, N.y, &b[uu * NT + nt][4]);
			}
			u32 a[4][MT][4];
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
					ldsm_x4(xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * TOKR + trow[mt]) & 7)) << 4),
									a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int mt = 0; mt < MT; ++mt)
#pragma unroll
					for (int nt = 0; nt < NT; ++nt)
						mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3],
										 b[uu * NT + nt][2 * j], b[uu * NT + nt][2 * j + 1]);
		}
		if (UPW > 1) {
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
	}
	mbar_wait(cbar, 0);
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
	constexpr int R4 = R / 4;
	const float sc = p.scale;
	const int M = p.M;
	for (int idx = tid; idx < R4 * M; idx += NC) {
		const int tt = idx / R4, row = (idx - tt * R4) * 4;
		float4 v = *reinterpret_cast<const float4*>(red + tt * RP + row);
#pragma unroll
		for (int w = 1; w < WSK; ++w) {
			const float4 pp = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
			v.x += pp.x; v.y += pp.y; v.z += pp.z; v.w += pp.w;
		}
		const float4 e1 = *reinterpret_cast<const float4*>(corr + tt * RP + row);
		v.x += e1.x; v.y += e1.y; v.z += e1.z; v.w += e1.w;
		const float4 e2 = *reinterpret_cast<const float4*>(corr + (TOKS + tt) * RP + row);
		v.x += e2.x; v.y += e2.y; v.z += e2.z; v.w += e2.w;
		u16* o = p.out + (size_t)tt * p.N + cta * R + row;
		uint2 pk;
		if constexpr (FOLD != 0) {
			const float* scl = corr + 2 * TOKS * RP;
			const float4 c2 = *reinterpret_cast<const float4*>(scl + row), be = *reinterpret_cast<const float4*>(scl + R + row);
			const float4 pp = *reinterpret_cast<const float4*>(scl + 2 * R + tt * R + row);
			const float4 aa = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
			const float4 bb = make_float4(be.x * aa.x, be.y * aa.y, be.z * aa.z, be.w * aa.w);
			pk.x = pack_bf2(aa.x * c2.x, aa.y * c2.y);
			pk.y = pack_bf2(aa.z * c2.z, aa.w * c2.w);
			float z[4] = {pp.x * pp.x + pp.y * pp.y + pp.z * pp.z + pp.w * pp.w, pp.x * bb.x + pp.y * bb.y + pp.z * bb.z + pp.w * bb.w,
										bb.x * bb.x + bb.y * bb.y + bb.z * bb.z + bb.w * bb.w, aa.x * aa.x + aa.y * aa.y + aa.z * aa.z + aa.w * aa.w};
#pragma unroll
			for (int o = 1; o < R4; o <<= 1)
#pragma unroll
				for (int k = 0; k < 4; ++k) z[k] += __shfl_xor_sync(0xffffffffu, z[k], o);
			if ((idx & (R4 - 1)) == 0) *reinterpret_cast<float4*>(p.fz + ((size_t)tt * gridDim.x + cta) * 4) = make_float4(z[0], z[1], z[2], z[3]);
		} else {
			pk.x = pack_bf2(v.x * sc, v.y * sc);
			pk.y = pack_bf2(v.z * sc, v.w * sc);
		}
		*reinterpret_cast<uint2*>(o) = pk;
	}
}
"""


dlbf__f1_CFG = {
	("qkv_gate", 32): (24, 3, 1, 4, 2, 1, 208, True),
	("o", 16): (32, 2, 2, 2, 2, 1, 72, True),
	("o", 32): (32, 2, 2, 2, 2, 1, 100, True),
}
dlbf__f1_K_OF = {"o": 1024, "qkv_gate": 8192}
dlbf__f1_N_OF = {"o": 8192, "qkv_gate": 2304}
dlbf__f1_SMEM_LIMIT = 232_448
dlbf__f1_FAKE12 = 112


def dlbf__f1__geom(cfg, layer, m, lc):
	R, NT, NWR, WSK, UPW, NACC, cap, bake = cfg
	tokr = 8 if m <= 8 else 16 if m <= 16 else 32
	mt = 2 if tokr == 32 else 1
	ups = WSK * UPW
	nw = NWR * WSK
	wby = nw * UPW * NT * 768
	xby = ups * tokr * 128
	nst = dlbf__f1_K_OF[layer] // (ups * 64)
	toks = 16 * mt
	rp = R + ((40 - (R % 32)) % 32)
	elb = 16 + (R // 8) * lc * 4
	return dict(tokr=tokr, mt=mt, ups=ups, nw=nw, wby=wby, xby=xby, nst=nst, toks=toks, rp=rp, ne=R // 8, elb=elb, lc=lc)


def dlbf__f1__nstage(cfg, g):
	sst = (g["xby"] + g["wby"] + 1023) // 1024 * 1024
	extra = 1024 + 16 * 16 + 16 + g["elb"] + 2 * g["toks"] * g["rp"] * 4 + 64
	ring = min(cfg[6] * 1024, dlbf__f1_SMEM_LIMIT - extra)
	return max(2, min(16, g["nst"], ring // sst)), sst


def dlbf__f1__smem(g, nstage, sst):
	return 1024 + nstage * sst + 16 * nstage + 16 + g["elb"] + 2 * g["toks"] * g["rp"] * 4


class dlbf__f1__Module(_Nvrtc):
	def __init__(self, src, name="sk11.cu"):
		super().__init__(src, name)

	def launch(self, f, grid, block, smem, params):
		self.run(f, grid, block, smem, params, pdl=True)


dlbf__f1__TM = {}


def dlbf__f1__prepare_impl(weights):
	st = {"ent": {}}
	src = dlbf__f1_SRC
	for (layer, m), cfg in dlbf__f1_CFG.items():
		R, NT, NWR, WSK, UPW, NACC, cap, bake = cfg
		n_rows = dlbf__f1_N_OF[layer]
		f = _f12_compress_tu(weights[layer][:n_rows])
		ws = _f12_wstream(f, n_rows, R, NT, NWR, WSK, UPW)
		el = _f12_elist12(f, n_rows, R)
		if el is None:
			print(f"[sk11] {(layer, m)}: F12 escapes do not fit (count / fake domain): left to the base", flush=True)
			continue
		g = dlbf__f1__geom(cfg, layer, m, el["lc"])
		nstage, sst = dlbf__f1__nstage(cfg, g)
		smem = dlbf__f1__smem(g, nstage, sst)
		if smem > dlbf__f1_SMEM_LIMIT:
			print(f"[sk11] {(layer, m)} needs {smem} B smem: left to the base", flush=True)
			continue
		nthr = (g["nw"] + 1 + g["ne"]) * 32
		kn = f"sk11_{layer}_{m}"
		wb = f"{ws.data_ptr()}ull" if bake else "0ull"
		src += (f'extern "C" __global__ void __launch_bounds__({nthr}, 1) {kn}(const __grid_constant__ P p) '
				f'{{ sk11_body<{g["mt"]}, {g["tokr"]}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {NACC}, {g["nst"]}, '
				f'{wb}, {g["lc"]}, {1}>(p); }}\n')
		if (layer, m) == ("o", 16) and DLG_F16:
			src += (f'extern "C" __global__ void __launch_bounds__({nthr}, 1) {kn}f(const __grid_constant__ P p) '
					f'{{ sk11_body<{g["mt"]}, {g["tokr"]}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {NACC}, {g["nst"]}, '
					f'{wb}, {g["lc"]}, {1}, 1>(p); }}\n')
		st["ent"][(layer, m)] = dict(ws=ws, el=el["buf"], n=n_rows, k=dlbf__f1_K_OF[layer], g=g, nthr=nthr, ncta=n_rows // R,
									 smem=smem, kn=kn, ok=True, scale=2.0 ** (f["elo"] - dlbf__f1_FAKE12))
	st["mod"] = dlbf__f1__Module(src)
	for e in st["ent"].values():
		e["f"] = st["mod"].func(e["kn"], e["smem"])
	e = st["ent"].get(("o", 16))
	if e is not None and DLG_F16 and e["smem"] + 4 * 32 * 20 + 16 <= dlbf__f1_SMEM_LIMIT:
		e["smemf"] = e["smem"] + 4 * 32 * 20 + 16
		e["ff"] = st["mod"].func(e["kn"] + "f", e["smemf"])
	torch.cuda.synchronize()
	return st


def dlbf__f1_run_sk11(x, config, state):
	m, layer = config["m"], config["layer"]
	e = state["ent"].get((layer, m))
	if e is None or not e["ok"] or config["n"] != e["n"] or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	n, k = e["n"], e["k"]
	g = e["g"]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	tm = _xmap3(dlbf__f1__TM, x, m, k, g["tokr"], g["ups"])
	params = tm + struct.pack("<QQQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(), out.data_ptr(), e["el"].data_ptr(),
							  e["el"].data_ptr(), 0, e["scale"], m, n, k, 0, 0)
	state["mod"].launch(e["f"], e["ncta"], e["nthr"], e["smem"], params)
	return out




dlbf__r5_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; float* out; int* zcnt; int M; int ntt; };
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
""" + _CU_MBAR_ARRIVE_WAIT + r"""__device__ __forceinline__ void tma3d(u32 dst, const void* tm, int c0, int c1, int c2, u32 bar) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
							 :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ u64 mkdesc(u32 saddr) {
	return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_mma(float* d, u64 da, u64 db) {
	asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
		"%32, %33, 1, 1, 1, 0, 0;\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
			"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
			"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
			"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
		: "l"(da), "l"(db));
}
__device__ __forceinline__ void red4(float* a, float4 v) {
	asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
template <int S, int KS, int NS, class W>
__device__ __forceinline__ void r5_body(const P& p) {
	constexpr int R = 32, ZC = 4, NRT = 256 / R, NKB = 128 / S, NST = NKB / KS;
	constexpr u32 WB = 2 * R * 128, XB = 64 * 128, SB = KS * (WB + XB);
	constexpr int NPRO = NS < NST ? NS : NST, TP = R + 4;
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 base = (smem_u32(sm_raw) + 1023u) & ~1023u;
	const u32 full = base, empty = base + 8 * NS, zbar = base + 16 * NS, ring = base + 1024;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cb = (int)blockIdx.x - ZC;
	if (cb < 0) {
		const int n4 = p.M * 64, per = (n4 + ZC - 1) / ZC;
		const int z0 = (int)blockIdx.x * per, z1 = min(n4, z0 + per);
		for (int i = z0 + tid; i < z1; i += blockDim.x) reinterpret_cast<float4*>(p.out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		__syncthreads();
		if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.zcnt) : "memory");
		return;
	}
	const int rt = cb % NRT, tt = (cb / NRT) % p.ntt, sp = cb / (NRT * p.ntt), kb0 = sp * NKB;
	const unsigned char* wsrc = W::get() + ((size_t)rt * 128 + kb0) * WB;
	auto issue = [&](int i, int s) {
		const u32 dst = ring + s * SB, bar = full + 8 * s;
		mbar_expect(bar, SB);
		tma3d(dst + KS * WB, &p.tmx, 0, tt * 64, kb0 + KS * i, bar);
		bulk_g2s(dst, wsrc + (size_t)i * KS * WB, KS * WB, bar);
	};
	if (tid == 0) {
		mbar_init(full, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		issue(0, 0);
#pragma unroll 1
		for (int s = 1; s < NS; ++s) mbar_init(full + 8 * s, 1);
#pragma unroll 1
		for (int s = 0; s < NS; ++s) mbar_init(empty + 8 * s, 1);
		mbar_init(zbar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int s = 1; s < NPRO; ++s) issue(s, s);
	}
	__syncthreads();
	if (warp == 4) {
		if (lane == 0) {
#pragma unroll 1
			for (int i = NS; i < NST; ++i) {
				mbar_wait(empty + 8 * (i % NS), ((i / NS) - 1) & 1);
				issue(i, i % NS);
			}
		}
		return;
	}
	if (warp == 5) {
		if (lane == 0) {
			int v;
			asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(p.zcnt + 256) : "memory");
			const int target = (v / ((int)gridDim.x - ZC) + 1) * ZC;
			const u64 tz = gtime();
			for (;;) {
				int a;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(a) : "l"(p.zcnt) : "memory");
				if (a - target >= 0) break;
				if (gtime() - tz > 200000000ull) __trap();
				__nanosleep(32);
			}
			mbar_arrive(zbar);
		}
		return;
	}
	float d[R];
#pragma unroll
	for (int i = 0; i < R; ++i) d[i] = 0.f;
#pragma unroll 1
	for (int i = 0; i < NST; ++i) {
		const int s = i % NS;
		mbar_wait(full + 8 * s, (i / NS) & 1);
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
		for (int kb = 0; kb < KS; ++kb) {
			const u32 w = ring + s * SB + kb * WB, x = ring + s * SB + KS * WB + kb * XB;
#pragma unroll
			for (int k16 = 0; k16 < 4; ++k16) wg_mma(d, mkdesc(x + 32 * k16), mkdesc(w + 32 * k16));
		}
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
		asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
		if (i > 0 && tid == 0) mbar_arrive(empty + 8 * ((i - 1) % NS));
	}
	asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
	for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
	float* Tb = reinterpret_cast<float*>(sm_raw + (ring - smem_u32(sm_raw)));
	const int r0 = 16 * warp + (lane >> 2), c0 = 2 * (lane & 3);
#pragma unroll
	for (int j = 0; j < R / 8; ++j) {
		*reinterpret_cast<float2*>(Tb + r0 * TP + 8 * j + c0) =
				make_float2(d[4 * j] + d[4 * (j + R / 8)], d[4 * j + 1] + d[4 * (j + R / 8) + 1]);
		*reinterpret_cast<float2*>(Tb + (r0 + 8) * TP + 8 * j + c0) =
				make_float2(d[4 * j + 2] + d[4 * (j + R / 8) + 2], d[4 * j + 3] + d[4 * (j + R / 8) + 3]);
	}
	asm volatile("bar.sync 1, 128;" ::: "memory");
	mbar_wait(zbar, 0);
	constexpr int C4 = R / 4;
#pragma unroll 4
	for (int idx = tid; idx < 64 * C4; idx += 128) {
		const int tok = tt * 64 + idx / C4;
		const float4 v = *reinterpret_cast<const float4*>(Tb + (idx / C4) * TP + 4 * (idx % C4));
		if (tok < p.M) red4(p.out + (size_t)tok * 256 + rt * R + 4 * (idx % C4), v);
	}
}
"""

dlbf__r5_ROUTE = ((97, 128), (8, 2, 5))
dlbf__r5_NTHREADS = 192


def dlbf__r5_kname(S, KS, NS):
	return f"r5_32_{S}_{KS}_{NS}"


def dlbf__r5_smem_bytes(S, KS, NS):
	return 1024 + NS * KS * (2 * 32 * 128 + 64 * 128) + 1024


class dlbf__r5_Mod(_Nvrtc):
	def __init__(self, src, name="r5.cu"):
		super().__init__(src, name)

	def launch(self, name, grid, block, smem, params):
		self.run(name, grid, block, smem, params, ex=True)


def dlbf__r5_source(waddr):
	S, KS, NS = dlbf__r5_ROUTE[1]
	return dlbf__r5_SRC + (
		'struct WA { static __device__ __forceinline__ const unsigned char* get() { u64 v; u32 z;\n'
		f'  asm("mov.u64 %0, {waddr};" : "=l"(v)); asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(z));\n'
		'  return (const unsigned char*)(v + (z >> 31)); } };\n'
		f'extern "C" __global__ void __launch_bounds__({dlbf__r5_NTHREADS}, 1) {dlbf__r5_kname(S, KS, NS)}(const __grid_constant__ P p) '
		f'{{ r5_body<{S}, {KS}, {NS}, WA>(p); }}\n')


def dlbf__r5__run(x, st, out=None):
	S, KS, NS = dlbf__r5_ROUTE[1]
	m = x.shape[0]
	ntt = (m + 63) // 64
	grid = 8 * ntt * S + 4
	if out is None:
		out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	key = (x.data_ptr(), m)
	mx = st["xm"].get(key)
	if mx is None:
		if len(st["xm"]) > 64:
			st["xm"].clear()
		mx = st["xm"][key] = _tmap_x3d(x.data_ptr(), m, 8192, 64, dlbf__r5_ROUTE[1][1])
	zc = st["zc"][grid:]
	st["mod"].launch(dlbf__r5_kname(S, KS, NS), grid, dlbf__r5_NTHREADS, dlbf__r5_smem_bytes(S, KS, NS),
					 mx + struct.pack("<QQii", out.data_ptr(), zc.data_ptr(), m, ntt))
	return out


def dlbf__r5__selftest(st, w):
	g = torch.Generator(device=w.device)
	g.manual_seed(1234)
	hi = w.to(torch.bfloat16)
	pair = hi.double() + (w - hi.float()).to(torch.bfloat16).double()
	for m in dlbf__r5_ROUTE[0]:
		x = torch.randn((m, 8192), generator=g, device=w.device).to(torch.bfloat16)
		x[0].zero_()
		x[0, 4097] = 1.0
		x[m - 1].zero_()
		x[m - 1, 8191] = 0.5
		out = torch.full((m, 256), float("nan"), device=w.device)
		dlbf__r5__run(x, st, out=out)
		torch.cuda.synchronize()
		ref = x.double() @ pair.t()
		err = float((out.double() - ref).norm() / ref.norm())
		if not (err < 1e-5) or not torch.equal(out[0], pair[:, 4097].float()) or not torch.equal(out[m - 1], (0.5 * pair[:, 8191]).float()):
			return False
	return True


def dlbf__r5_prepare_r5(weights):
	w = weights.get("router")
	if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
		return {"ok": False}
	if torch.cuda.get_device_capability(w.device) != (9, 0) or torch.cuda.get_device_properties(w.device).multi_processor_count < 132:
		return {"ok": False}
	try:
		w = w.contiguous()
		hi = w.to(torch.bfloat16)
		lo = (w - hi.float()).to(torch.bfloat16)
		st = {"xm": {}, "wp": dlbf__r4_pack_w(hi, lo, 32)}
		st["mod"] = dlbf__r5_Mod(dlbf__r5_source(st["wp"].data_ptr()))
		st["zc"] = torch.zeros(1024, dtype=torch.int32, device=w.device)
		st["ok"] = dlbf__r5__selftest(st, w)
	except Exception:
		return {"ok": False}
	torch.cuda.synchronize()
	return st


def dlbf__r5_run_r5(x, config, state):
	if not state.get("ok") or config.get("layer") != "router" or config.get("n") != 256:
		return None
	if x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	m = x.shape[0]
	if dlbf__r5_ROUTE[0][0] <= m <= dlbf__r5_ROUTE[0][1]:
		return dlbf__r5__run(x, state)
	return None


# R4: router (hi + lo split, FP32 accumulation) for 193 <= M <= 256; epilogue after alygg77's rk pattern
# (Apache-2.0).


dlbf__r4_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; const unsigned char* wp; float* out; int* zcnt; u64* trc; int M; int ntt; int pad0; int pad1;
												 unsigned char perm[136]; };
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
""" + _CU_MBAR_ARRIVE_WAIT + _CU_TMA2D + r"""__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ u64 mkdesc(u32 saddr) {
	return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void red4(float* a, float x, float y, float z, float w) {
	asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
"""


def dlbf__r4__wg_ss(n):
	nr = n // 2
	regs = ", ".join(f"%{i}" for i in range(nr))
	outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
	return (f'__device__ __forceinline__ void wg_ss_n{n}(float* d, u64 da, u64 db) {{\n'
			f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"\n'
			f'    : {outs} : "l"(da), "l"(db));\n}}\n')


dlbf__r4_BODY = r"""
template <int S, int NS, class WA>
__device__ __forceinline__ void r4_body(const P& p) {
	constexpr int R = 64, ZC = 4;
	constexpr int NRT = 256 / R, NKB = 128 / S, TOK = 64;
	constexpr u32 XB = TOK * 128, WB = 2 * R * 128, SB = XB + WB;
	constexpr int NPRO = NS < NKB ? NS : NKB;
	constexpr int NJ = R / 8;
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 base = (smem_u32(sm_raw) + 1023u) & ~1023u;
	const u32 full = base, empty = base + 8 * NS, zbar = base + 16 * NS, rbar = zbar + 8;
	const u32 ring = base + 1024;
	const u32 ebuf = ring;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int ncomp = (int)gridDim.x - ZC;
	const int cb = (int)blockIdx.x - ZC;
	if (cb < 0) {
		const int n4 = p.M * 64, per = (n4 + ZC - 1) / ZC;
		const int z0 = (int)blockIdx.x * per, z1 = min(n4, z0 + per);
		for (int i = z0 + tid; i < z1; i += blockDim.x) reinterpret_cast<float4*>(p.out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		__syncthreads();
		if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.zcnt) : "memory");
		return;
	}
	const int ntt = p.ntt;
	const int rt = cb % NRT, tt = (cb / NRT) % ntt, sp = cb / (NRT * ntt);
	const int kb0 = sp * NKB;
	const unsigned char* wsrc = WA::get(p) + ((size_t)rt * 128 + kb0) * WB;
	if (tid == 0) {
		mbar_init(full, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		mbar_expect(full, SB);
		bulk_g2s(ring + XB, wsrc, WB, full);
		tma2d(ring, &p.tmx, kb0 * 64, tt * TOK, full);
#pragma unroll 1
		for (int s = 1; s < NS; ++s) mbar_init(full + 8 * s, 1);
#pragma unroll 1
		for (int s = 0; s < NS; ++s) mbar_init(empty + 8 * s, 1);
		mbar_init(zbar, 1);
		mbar_init(rbar, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int s = 1; s < NPRO; ++s) {
			mbar_expect(full + 8 * s, SB);
			bulk_g2s(ring + s * SB + XB, wsrc + (size_t)s * WB, WB, full + 8 * s);
			tma2d(ring + s * SB, &p.tmx, (kb0 + s) * 64, tt * TOK, full + 8 * s);
		}
	}
	__syncthreads();
	if (warp == 4) {
		if (lane == 0 && NKB > NS) {
#pragma unroll 1
			for (int i = NS; i < NKB; ++i) {
				const int s = i % NS;
				mbar_wait(empty + 8 * s, ((i / NS) - 1) & 1);
				mbar_expect(full + 8 * s, SB);
				bulk_g2s(ring + s * SB + XB, wsrc + (size_t)i * WB, WB, full + 8 * s);
				tma2d(ring + s * SB, &p.tmx, (kb0 + i) * 64, tt * TOK, full + 8 * s);
			}
		}
		return;
	}
	if (warp == 5) {
		if (lane == 0) {
			int v;
			asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(p.zcnt + 256) : "memory");
			const int target = (v / ncomp + 1) * ZC;
			const u64 tz = gtime();
			for (;;) {
				int a;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(a) : "l"(p.zcnt) : "memory");
				if (a - target >= 0) break;
				if (gtime() - tz > 200000000ull) __trap();
				__nanosleep(32);
			}
			mbar_arrive(zbar);
		}
		return;
	}
	const int g = warp >> 2, ct = tid & 127, wq = warp & 3;
	float d[R];
#pragma unroll
	for (int i = 0; i < R; ++i) d[i] = 0.f;
#pragma unroll 1
	for (int i = 0; i < NKB; ++i) {
		const int s = i % NS;
		mbar_wait(full + 8 * s, (i / NS) & 1);
		wg_fence();
		const u32 a = ring + s * SB + g * 8192, b = ring + s * SB + XB;
#pragma unroll
		for (int k16 = 0; k16 < 4; ++k16) wg_ss_n128(d, mkdesc(a + 32 * k16), mkdesc(b + 32 * k16));
		wg_commit();
		wg_wait<1>();
		if (i > 0 && ct == 0) mbar_arrive(empty + 8 * ((i - 1) % NS));
	}
	wg_wait<0>();
#pragma unroll
	for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
#pragma unroll
	for (int j = 0; j < NJ; ++j)
#pragma unroll
		for (int e = 0; e < 4; ++e) d[4 * j + e] += d[4 * (j + NJ) + e];
	constexpr int TP = R + 4;
	const u32 T = ebuf + (u32)g * (64 * TP * 4);
	const int rl = 16 * wq + (lane >> 2), q = lane & 3;
#pragma unroll
	for (int j = 0; j < NJ; ++j) {
		const int cl = 8 * j + 2 * q;
		asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(T + (rl * TP + cl) * 4), "f"(d[4 * j]), "f"(d[4 * j + 1]) : "memory");
		asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(T + ((rl + 8) * TP + cl) * 4), "f"(d[4 * j + 2]), "f"(d[4 * j + 3]) : "memory");
	}
	asm volatile("bar.sync %0, 128;" :: "r"(1 + g) : "memory");
	mbar_wait(zbar, 0);
	constexpr int C4 = R / 4;
#pragma unroll 4
	for (int idx = ct; idx < 64 * C4; idx += 128) {
		const int tk = (idx / C4) & 63, c4 = idx % C4;
		const int tok = tt * TOK + 64 * g + tk;
		float4 v;
		asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(T + (tk * TP + 4 * c4) * 4));
		if (tok < p.M) red4(p.out + (size_t)tok * 256 + rt * R + 4 * c4, v.x, v.y, v.z, v.w);
	}
}
"""


dlbf__r4_RT4_ROUTES = [((97, 128), 16), ((193, 256), 8)]
dlbf__r4_NS = 8
dlbf__r4_NTHREADS = 192
dlbf__r4_SMEM = 1024 + dlbf__r4_NS * (64 * 128 + 2 * 64 * 128) + 1024


def dlbf__r4_kname(S):

	return f"r4_64_1_{S}_{dlbf__r4_NS}_1_4_1_0_0_1_0_0_3"


def dlbf__r4_source(waddr):
	s = dlbf__r4_HEAD + dlbf__r4__wg_ss(128) + dlbf__r4_BODY
	for S in sorted(S for _, S in dlbf__r4_RT4_ROUTES):
		wa = f"WA_{dlbf__r4_kname(S)}"
		s += (f'struct {wa} {{ static __device__ __forceinline__ const unsigned char* get(const P& p) {{ u64 v; u32 z;\n'
			  f'  asm("mov.u64 %0, {waddr};" : "=l"(v)); asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(z));\n'
			  f'  return (const unsigned char*)(v + (z >> 31)); }} }};\n')
		s += (f'extern "C" __global__ void __launch_bounds__({dlbf__r4_NTHREADS}, 1) {dlbf__r4_kname(S)}(const __grid_constant__ P p) '
			  f'{{ r4_body<{S}, {dlbf__r4_NS}, {wa}>(p); }}\n')
	return s


class dlbf__r4_Mod(_Nvrtc):
	def __init__(self, src, name="r4.cu"):
		super().__init__(src, name)

	def func(self, name, smem):
		return super().func(name, smem, cluster=True)

	def launch(self, name, grid, block, smem, params):
		self.run(self.func(name, smem), grid, block, smem, params, ex=True)


def dlbf__r4_pack_w(hi, lo, R):
	nrt = 256 // R
	h = hi.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
	l = lo.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
	img = torch.cat([h, l], dim=2).contiguous().view(nrt, 128, 2 * R, 8, 8)
	r = torch.arange(2 * R, device=hi.device).view(2 * R, 1)
	c = torch.arange(8, device=hi.device).view(1, 8)
	idx = (c ^ (r & 7)).view(1, 1, 2 * R, 8, 1).expand(nrt, 128, 2 * R, 8, 8)
	return torch.gather(img, 3, idx).contiguous()


def dlbf__r4_run_r4(x, st, S, out=None):
	m = x.shape[0]
	ntt = (m + 63) // 64
	grid = 4 * ntt * S + 4
	assert grid <= st["nsm"], grid
	if out is None:
		out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	key = (x.data_ptr(), m)
	mx = st["xm"].get(key)
	if mx is None:
		if len(st["xm"]) > 64:
			st["xm"].clear()
		mx = st["xm"][key] = _tmap2d(x.data_ptr(), m, 8192, 64)
	zc = st["zc"][grid:]
	params = mx + struct.pack("<QQQQiiii", st["wp"].data_ptr(), out.data_ptr(), zc.data_ptr(), st["trc"].data_ptr(),
							  m, ntt, 0, 0) + b"\0" * 136
	st["mod"].launch(dlbf__r4_kname(S), grid, dlbf__r4_NTHREADS, dlbf__r4_SMEM, params)
	return out


def dlbf__r4__selftest(st, w):
	g = torch.Generator(device=w.device)
	g.manual_seed(1234)
	hi = w.to(torch.bfloat16)
	pair = hi.double() + (w - hi.float()).to(torch.bfloat16).double()
	for (lo_m, hi_m), S in dlbf__r4_RT4_ROUTES:
		for m in (lo_m, hi_m):
			x = torch.randn((m, 8192), generator=g, device=w.device).to(torch.bfloat16)
			x[0].zero_()
			x[0, 4097] = 1.0
			out = torch.full((m, 256), float("nan"), device=w.device)
			dlbf__r4_run_r4(x, st, S, out=out)
			torch.cuda.synchronize()
			ref = x.double() @ pair.t()
			err = float((out.double() - ref).norm() / ref.norm())
			if not (err < 1e-5) or not torch.equal(out[0], pair[:, 4097].float()):
				return False
	return True


def dlbf__r4_prepare_rt4(weights):
	w = weights.get("router")
	if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
		return {"ok": False}
	if torch.cuda.get_device_capability(w.device) != (9, 0):
		return {"ok": False}
	try:
		w = w.contiguous()
		hi = w.to(torch.bfloat16)
		lo = (w - hi.float()).to(torch.bfloat16)
		st = {"xm": {}, "wp": dlbf__r4_pack_w(hi, lo, 64)}
		st["mod"] = dlbf__r4_Mod(dlbf__r4_source(st["wp"].data_ptr()), "r4.cu")
		st["zc"] = torch.zeros(1024, dtype=torch.int32, device=w.device)
		st["trc"] = torch.zeros(16, dtype=torch.int64, device=w.device)
		st["nsm"] = torch.cuda.get_device_properties(w.device).multi_processor_count
		if st["nsm"] < 132:
			return {"ok": False}
		st["ok"] = dlbf__r4__selftest(st, w)
	except Exception:
		return {"ok": False}
	torch.cuda.synchronize()
	return st


def dlbf__r4_run_rt4(x, config, state):
	if not state.get("ok") or config.get("layer") != "router" or config.get("n") != 256:
		return None
	if x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	m = x.shape[0]
	for (lo_m, hi_m), S in dlbf__r4_RT4_ROUTES:
		if lo_m <= m <= hi_m:
			return dlbf__r4_run_r4(x, state, S)
	return None


# Y: router (hi + lo split, FP32 accumulation) for the remaining m; the 2 <= m <= 8 `ys` kernel is derived from
# Nathen Fernandes' small router (muse-bf16-proj, MIT, via alygg77).


dlbf__yr_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
struct __align__(16) P { const uint4* x; float* out; long long m; u64* trc; };
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(u32 b, u32 n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_wait_cl(u32 b, int ph) {
	asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, int r) { u32 b; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r)); return b; }
__device__ __forceinline__ void st_async(u32 d, float4 v, u32 b) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
							 :: "r"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
__device__ __forceinline__ uint4 ldg_nc(const uint4* p) {
	uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
	uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
	return v;
}
__device__ __forceinline__ uint4 ldg_xcg(const uint4* p) {
	uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ void mma16816(float* c, uint4 a, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void f4add(float4& a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
"""


dlbf__yr_YS_BODY = r"""
template <int RT, int S, int WK, int MT, int XF>
__device__ __forceinline__ void ys_body(const P& p, const uint4* __restrict__ wp) {
	constexpr int KU = 128 / (S * WK);
	constexpr int NJ = 8 * RT;
	constexpr int NI = RT * MT * 32;
	constexpr int OWN = NI / S;
	static_assert(NI % S == 0, "owner split");
	extern __shared__ __align__(16) unsigned char sm[];
	float4* part = (float4*)sm;
	float4* recv = part + WK * NI;
	const u32 rb = smem_u32(recv + S * OWN);
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int rank = blockIdx.x % S, rtile = blockIdx.x / S;
	const int m = (int)p.m;
	uint4 w[KU][NJ];
	uint4 xx[KU][MT][2];
	auto ldx = [&]() {
#pragma unroll
		for (int k = 0; k < KU; ++k)
#pragma unroll
			for (int n = 0; n < MT; ++n) {
				const int tok = min(n * 8 + (lane >> 2), m - 1);
				const uint4* q = p.x + (size_t)tok * 1024 + ((rank * WK + warp) * KU + k) * 8 + (lane & 3) * 2;
				xx[k][n][0] = ldg_x(q); xx[k][n][1] = ldg_x(q + 1);
			}
	};
	auto ldw = [&]() {
#pragma unroll
		for (int k = 0; k < KU; ++k)
#pragma unroll
			for (int j = 0; j < NJ; ++j)
				w[k][j] = ldg_nc(wp + ((size_t)(rtile * 128 + (rank * WK + warp) * KU + k) * NJ + j) * 32 + lane);
	};
	if (XF & 1) { ldx(); ldw(); } else { ldw(); ldx(); }
	if (tid == 0) {
		mbar_init(rb, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	__syncthreads();
	if (tid == 0) mbar_expect(rb, (S - 1) * OWN * 16);
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	{
	float c[RT][2][MT][4];
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int n = 0; n < MT; ++n)
#pragma unroll
				for (int e = 0; e < 4; ++e) c[r][h][n][e] = 0.f;
#pragma unroll
	for (int k = 0; k < KU; ++k) {
#pragma unroll
		for (int n = 0; n < MT; ++n) {
			const u32 b[8] = {xx[k][n][0].x, xx[k][n][0].y, xx[k][n][0].z, xx[k][n][0].w,
												xx[k][n][1].x, xx[k][n][1].y, xx[k][n][1].z, xx[k][n][1].w};
#pragma unroll
			for (int q = 0; q < 4; ++q)
#pragma unroll
				for (int h = 0; h < 2; ++h)
#pragma unroll
					for (int r = 0; r < RT; ++r) mma16816(c[r][h][n], w[k][(q * 2 + h) * RT + r], b[2 * q], b[2 * q + 1]);
		}
	}
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int n = 0; n < MT; ++n)
			part[warp * NI + (r * MT + n) * 32 + lane] =
					make_float4(c[r][0][n][0] + c[r][1][n][0], c[r][0][n][1] + c[r][1][n][1],
											c[r][0][n][2] + c[r][1][n][2], c[r][0][n][3] + c[r][1][n][3]);
	}
	__syncthreads();
	asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	for (int v = tid; v < NI && warp < WK; v += WK * 32) {
		float4 s = part[v];
#pragma unroll
		for (int q = 1; q < WK; ++q) f4add(s, part[q * NI + v]);
		const int dst = v / OWN, loc = v % OWN;
		if (dst == rank) recv[rank * OWN + loc] = s;
		else st_async(mapa(smem_u32(recv + rank * OWN + loc), dst), s, mapa(rb, dst));
	}
	__syncthreads();
	mbar_wait_cl(rb, 0);
	for (int t = tid; t < OWN && warp < WK; t += WK * 32) {
		float4 s = recv[t];
#pragma unroll
		for (int q = 1; q < S; ++q) f4add(s, recv[q * OWN + t]);
		const int v = rank * OWN + t;
		const int r = v / (MT * 32), n = (v / 32) % MT, ln = v % 32;
		const int row = rtile * 16 * RT + r * 16 + (ln >> 2), tok = n * 8 + (ln & 3) * 2;
		if (tok < m) { p.out[tok * 256 + row] = s.x; p.out[tok * 256 + row + 8] = s.z; }
		if (tok + 1 < m) { p.out[(tok + 1) * 256 + row] = s.y; p.out[(tok + 1) * 256 + row + 8] = s.w; }
	}
}
"""


dlbf__yr_YA_BODY = r"""
struct __align__(16) PA { const uint4* x; float* out; long long m; u64* trc; int* zcnt; };
__device__ __forceinline__ void mbar_wait_cta(u32 b, int ph) {
	asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(b), "r"(ph) : "memory");
}
template <int RT, int S, int WK, int MT, int XF>
__device__ __forceinline__ void ya_body(const PA& p, const uint4* __restrict__ wp) {
	static_assert((XF & 16) != 0, "zeroing-CTA variant");
	constexpr bool LATE = (XF & 32) != 0;
	constexpr int MP = (XF & 64) ? MT / 2 : MT;
	constexpr bool NP = (XF & 512) != 0;
	static_assert(MT % MP == 0, "passes");
	constexpr int KU = 128 / (S * WK);
	constexpr int NJ = 8 * RT;
	constexpr int NI = RT * MT * 32;
	constexpr int RR = 16 * RT;
	constexpr int TP = RR + 4;
	extern __shared__ __align__(16) unsigned char sm[];
	float4* part = (float4*)sm;
	float* T = (float*)(part + WK * NI);
	const u32 zb = smem_u32(T + MT * 8 * TP);
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int ZC = 4;
	const int cb = (int)blockIdx.x - ZC;
	const int rank = cb % S, rtile = cb / S;
	const int m = (int)p.m;
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == 0) { mbar_init(zb, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
	__syncthreads();
	const int ncomp = (int)gridDim.x - ZC;
	if (cb < 0) {
		const int zi = blockIdx.x;
		const int n4 = m * 64, per = (n4 + ZC - 1) / ZC;
		const int z0 = zi * per, z1 = min(n4, z0 + per);
		if constexpr (!LATE) asm volatile("griddepcontrol.wait;" ::: "memory");
		for (int i = z0 + tid; i < z1; i += blockDim.x) reinterpret_cast<float4*>(p.out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
		__syncthreads();
		if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.zcnt) : "memory");
		if constexpr (LATE) { if (tid == 0) asm volatile("griddepcontrol.wait;" ::: "memory"); }
		return;
	}
	if (warp == WK) {
		if constexpr (!LATE) asm volatile("griddepcontrol.wait;" ::: "memory");
		if (lane == 0) {
			int v;
			asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(p.zcnt + 256) : "memory");
			const int target = (v / ncomp + 1) * ZC;
			const u64 tz = gtime();
			for (;;) {
				int a;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(a) : "l"(p.zcnt) : "memory");
				if (a - target >= 0) break;
				if (gtime() - tz > 200000000ull) __trap();
				__nanosleep(32);
			}
		}
		__syncwarp();
		if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(zb) : "memory");
		return;
	}
	uint4 w[KU][NJ];
	uint4 xx[KU][MP][2];
	auto ldx = [&](int hv) {
#pragma unroll
		for (int k = 0; k < KU; ++k)
#pragma unroll
			for (int n = 0; n < MP; ++n) {
				const int tok = min((hv * MP + n) * 8 + (lane >> 2), m - 1);
				const uint4* q = p.x + (size_t)tok * 1024 + ((rank * WK + warp) * KU + k) * 8 + (lane & 3) * 2;
				if constexpr (LATE) { xx[k][n][0] = ldg_xcg(q); xx[k][n][1] = ldg_xcg(q + 1); }
				else { xx[k][n][0] = ldg_x(q); xx[k][n][1] = ldg_x(q + 1); }
			}
	};
	auto ldw = [&]() {
#pragma unroll
		for (int k = 0; k < KU; ++k)
#pragma unroll
			for (int j = 0; j < NJ; ++j)
				w[k][j] = ldg_nc(wp + ((size_t)(rtile * 128 + (rank * WK + warp) * KU + k) * NJ + j) * 32 + lane);
	};
	ldw();
	if constexpr (!LATE) { if (m) asm volatile("griddepcontrol.wait;" ::: "memory"); }
#pragma unroll 1
	for (int hv = 0; hv < MT / MP; ++hv) {
	ldx(hv);
	float c[RT][2][MP][4];
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int n = 0; n < MP; ++n)
#pragma unroll
				for (int e = 0; e < 4; ++e) c[r][h][n][e] = 0.f;
#pragma unroll
	for (int k = 0; k < KU; ++k) {
#pragma unroll
		for (int n = 0; n < MP; ++n) {
			const u32 b[8] = {xx[k][n][0].x, xx[k][n][0].y, xx[k][n][0].z, xx[k][n][0].w,
												xx[k][n][1].x, xx[k][n][1].y, xx[k][n][1].z, xx[k][n][1].w};
#pragma unroll
			for (int q = 0; q < 4; ++q)
#pragma unroll
				for (int h = 0; h < 2; ++h)
#pragma unroll
					for (int r = 0; r < RT; ++r) mma16816(c[r][h][n], w[k][(q * 2 + h) * RT + r], b[2 * q], b[2 * q + 1]);
		}
	}
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int n = 0; n < MP; ++n)
			part[warp * NI + (r * MT + hv * MP + n) * 32 + lane] =
					make_float4(c[r][0][n][0] + c[r][1][n][0], c[r][0][n][1] + c[r][1][n][1],
											c[r][0][n][2] + c[r][1][n][2], c[r][0][n][3] + c[r][1][n][3]);
	}
	asm volatile("bar.sync 1, %0;" :: "r"(WK * 32) : "memory");
	for (int v = tid; v < NI; v += WK * 32) {
		float4 s4 = part[v];
#pragma unroll
		for (int q = 1; q < WK; ++q) f4add(s4, part[q * NI + v]);
		const int r = v / (MT * 32), n = (v / 32) % MT, ln = v % 32;
		const int row = r * 16 + (ln >> 2), tok = n * 8 + (ln & 3) * 2;
		T[tok * TP + row] = s4.x; T[(tok + 1) * TP + row] = s4.y; T[tok * TP + row + 8] = s4.z; T[(tok + 1) * TP + row + 8] = s4.w;
	}
	asm volatile("bar.sync 1, %0;" :: "r"(WK * 32) : "memory");
	if constexpr (NP) {
		if (tid == 0) {
			int v;
			asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;" : "=r"(v) : "l"(p.zcnt + 256) : "memory");
			const int target = (v / ncomp + 1) * ZC;
			const u64 tz = gtime();
			for (;;) {
				int a;
				asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(a) : "l"(p.zcnt) : "memory");
				if (a - target >= 0) break;
				if (gtime() - tz > 200000000ull) __trap();
				__nanosleep(32);
			}
		}
		asm volatile("bar.sync 1, %0;" :: "r"(WK * 32) : "memory");
	} else mbar_wait_cta(zb, 0);
	for (int i = tid; i < MT * 8 * (RR / 4); i += WK * 32) {
		const int tok = i / (RR / 4), q4 = i % (RR / 4);
		if (tok < m) {
			const float4 v = *reinterpret_cast<const float4*>(T + tok * TP + q4 * 4);
			asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
									 :: "l"(p.out + (size_t)tok * 256 + rtile * RR + q4 * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
		}
	}
}
"""


dlbf__yr_RT3_YS = ((2, 8), (2, 8, 1))
dlbf__yr_RT3_YA = ((9, 32), (1, 8, 17))
dlbf__yr_WK = 8


def dlbf__yr_ys_name(rt, s, mt, xf):
	return f"ys_{rt}_{s}_{mt}_{xf}_0_0"


def dlbf__yr_ya_name(rt, s, mt, xf):
	return f"ya_{rt}_{s}_{mt}_{xf}_0"


def dlbf__yr_ys_smem(rt, s, mt):
	ni = rt * mt * 32
	return dlbf__yr_WK * ni * 16 + s * (ni // s) * 16 + 16


def dlbf__yr_ya_smem(rt, s, mt):
	ni = rt * mt * 32
	return dlbf__yr_WK * ni * 16 + mt * 8 * (16 * rt + 4) * 4 + 16


def dlbf__yr_ys_source(cfgs, waddr):
	src = dlbf__yr_HEAD + dlbf__yr_YS_BODY
	for rt, s, mt, xf in cfgs:
		src += (f'extern "C" __global__ void __launch_bounds__(256, 1) {dlbf__yr_ys_name(rt, s, mt, xf)}(const __grid_constant__ P p) {{\n'
				f'  const uint4* wp; asm("mov.u64 %0, %1;" : "=l"(wp) : "n"({waddr[rt]}ull));\n'
				f'  ys_body<{rt}, {s}, {dlbf__yr_WK}, {mt}, {xf}>(p, wp);\n}}\n')
	return src


def dlbf__yr_ya_source(cfgs, waddr):
	src = dlbf__yr_HEAD + dlbf__yr_YA_BODY
	for rt, s, mt, xf in cfgs:
		src += (f'extern "C" __global__ void __launch_bounds__({(dlbf__yr_WK + (0 if xf & 512 else 1)) * 32}, {2 if xf & 128 else 1}) {dlbf__yr_ya_name(rt, s, mt, xf)}(const __grid_constant__ PA p) {{\n'
				f'  const uint4* wp; asm("mov.u64 %0, %1;" : "=l"(wp) : "n"({waddr[rt]}ull));\n'
				f'  ya_body<{rt}, {s}, {dlbf__yr_WK}, {mt}, {xf}>(p, wp);\n}}\n')
	return src


def dlbf__yr_ys_pack(hi, lo, rt):
	nrt = 256 // (16 * rt)
	parts = []
	for w in (hi, lo):
		v = w.contiguous().view(torch.int16).view(nrt, rt, 2, 8, 128, 4, 4, 2, 2)
		parts.append(v.permute(0, 4, 6, 1, 3, 5, 7, 2, 8))
	return torch.stack(parts, dim=3).contiguous()


class dlbf__yr_Mod(_Nvrtc):
	def __init__(self, src, name):
		super().__init__(src, name)

	def func(self, name, smem):
		return super().func(name, smem, cluster=True)

	def max_clusters(self, name, grid, block, smem, cluster):
		return super().max_clusters(self.func(name, smem), grid, block, smem, cluster)

	def launch(self, name, grid, block, smem, cluster, params):
		self.run(self.func(name, smem), grid, block, smem, params, ex=True, cluster=cluster,
				 pdl=name.startswith("ya_"))


def dlbf__yr_prepare_rt3(weights):
	w = weights.get("router")
	if w is None or tuple(w.shape) != (256, 8192) or w.dtype != torch.float32 or not w.is_cuda:
		return {"ok": False}
	if torch.cuda.get_device_capability(w.device) != (9, 0):
		return {"ok": False}
	w = w.contiguous()
	hi = w.to(torch.bfloat16)
	lo = (w - hi.float()).to(torch.bfloat16)
	st = {"ok": True, "ys": {}, "ya": {}}

	rt, s, xf = dlbf__yr_RT3_YS[1]
	st["ys_pack"] = {rt: dlbf__yr_ys_pack(hi, lo, rt)}
	st["ys_mod"] = dlbf__yr_Mod(dlbf__yr_ys_source([(rt, s, 1, xf)], {r: t.data_ptr() for r, t in st["ys_pack"].items()}), "rt3_ys.cu")
	name, grid, smem = dlbf__yr_ys_name(rt, s, 1, xf), (256 // (16 * rt)) * s, dlbf__yr_ys_smem(rt, s, 1)
	if st["ys_mod"].max_clusters(name, grid, 256, smem, s) >= grid // s:
		st["ys"][(rt, s, 1, xf)] = (name, grid, smem)
	st["trc"] = torch.zeros(16, dtype=torch.int64, device=w.device)
	st["zc"] = torch.zeros(1024, dtype=torch.int32, device=w.device)

	nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
	rt, s, xf = dlbf__yr_RT3_YA[1]
	acfg = [(rt, s, mt, xf) for mt in (2, 4)] + [(rt, s, 2, xf | 32), (rt, s, 4, xf | 224)]
	st["ya_pack"] = {rt: st["ys_pack"][rt] if rt in st["ys_pack"] else dlbf__yr_ys_pack(hi, lo, rt)}
	st["ya_mod"] = dlbf__yr_Mod(dlbf__yr_ya_source(acfg, {r: t.data_ptr() for r, t in st["ya_pack"].items()}), "rt3_ya.cu")
	for (rt, s, mt, xf) in acfg:
		name, smem = dlbf__yr_ya_name(rt, s, mt, xf), dlbf__yr_ya_smem(rt, s, mt)
		grid = (256 // (16 * rt)) * s + 4
		f = st["ya_mod"].func(name, smem)
		err, nb = st["ya_mod"].d.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, (dlbf__yr_WK + 1) * 32, smem)
		if int(err) == 0 and int(nb) * nsm >= grid:
			st["ya"][(rt, s, mt, xf)] = (name, grid, smem)
	torch.cuda.synchronize()
	return st


def dlbf__yr__launch(x, m, st, kind):
	(lo_m, hi_m), (rt, s, xf) = dlbf__yr_RT3_YS if kind == "ys" else dlbf__yr_RT3_YA
	if not lo_m <= m <= hi_m:
		return None
	mt = 1 if m <= 8 else 2 if m <= 16 else 4
	e = st[kind].get((rt, s, mt, xf))
	if e is None:
		return None
	name, grid, smem = e
	out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	if kind == "ys":
		params = struct.pack("<QQqQ", x.data_ptr(), out.data_ptr(), m, st["trc"].data_ptr())
		st["ys_mod"].launch(name, grid, 256, smem, s, params)
	else:
		params = struct.pack("<QQqQQ", x.data_ptr(), out.data_ptr(), m, st["trc"].data_ptr(), st["zc"][grid:].data_ptr())
		st["ya_mod"].launch(name, grid, (dlbf__yr_WK + 1) * 32, smem, 1, params)
	return out


def dlbf__yr_run_late(x, state):
	if not state.get("ok") or x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 \
			or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	m = x.shape[0]
	rt, s, xf = dlbf__yr_RT3_YA[1]
	key = (rt, s, 2, xf | 32) if m == 16 else (rt, s, 4, xf | 224) if m == 32 else None
	e = state["ya"].get(key) if key else None
	if e is None:
		return None
	name, grid, smem = e
	out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	params = struct.pack("<QQqQQ", x.data_ptr(), out.data_ptr(), m, state["trc"].data_ptr(), state["zc"][grid:].data_ptr())
	state["ya_mod"].launch(name, grid, (dlbf__yr_WK + (0 if key[3] & 512 else 1)) * 32, smem, 1, params)
	return out


def dlbf__yr_run_rt3(x, config, state):
	if not state.get("ok") or config.get("layer") != "router" or config.get("n") != 256:
		return None
	if x.dim() != 2 or x.shape[1] != 8192 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	m = x.shape[0]
	if m <= 8:
		return dlbf__yr__launch(x, m, state, "ys")
	if m <= 32:
		return dlbf__yr__launch(x, m, state, "ya")
	return None




dlbf__kk_SMEM_MAX = 227 * 1024
dlbf__kk_MMAX = 256


dlbf__kk_HEAD = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap tmx; TMap tmw; TMap tmo; u16* out; unsigned long long* trace; uint4* ws; unsigned* flags; const unsigned char* wp; const unsigned char* xp; int M; int MT; int NH; int PERM;
                         unsigned short perm[136]; };
""" + _CU_SMEM_MBAR + _CU_MBAR_ARRIVE_WAIT + _CU_TMA2D + _CU_WGMMA + r""""""

dlbf__kk_BODY = r"""
template <int WN> __device__ __forceinline__ void WGSS(float* d, u64 da, u64 db);
@WGSS_SPECS@
template <int WN, int N>
__device__ __forceinline__ void store_direct(const float* acc, u16* out, int tok, int col, int M, int lane, int wq) {
	const int q = lane & 3, r0 = 16 * wq + (lane >> 2);
#pragma unroll
	for (int m4 = 0; m4 < WN / 32; ++m4) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			u32 w[4];
#pragma unroll
			for (int i = 0; i < 4; ++i) w[i] = pack_bf2(acc[4 * (4 * m4 + i) + 2 * h], acc[4 * (4 * m4 + i) + 2 * h + 1]);
			{
				const bool hi = q & 2;
				const u32 s0 = hi ? w[0] : w[2], s1 = hi ? w[1] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 2), x1 = __shfl_xor_sync(0xffffffffu, s1, 2);
				if (hi) { w[0] = x0; w[1] = x1; } else { w[2] = x0; w[3] = x1; }
			}
			{
				const bool od = q & 1;
				const u32 s0 = od ? w[0] : w[1], s1 = od ? w[2] : w[3];
				const u32 x0 = __shfl_xor_sync(0xffffffffu, s0, 1), x1 = __shfl_xor_sync(0xffffffffu, s1, 1);
				if (od) { w[0] = x0; w[2] = x1; } else { w[1] = x0; w[3] = x1; }
			}
			const int row = tok + r0 + 8 * h;
			if (row < M)
				asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)row * N + col + 8 * (4 * m4 + q)),
										 "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
		}
	}
}
""" + _CU_STORE_OUT + r"""template <int TM, int BN, int LAY, int NS, int NKB, int N, int MTC, int LASTD, int NKBT, class WPBT>
__device__ __forceinline__ void vg_body(const P& p) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	static_assert((LAY == 0 && TM == 128) || (LAY == 1 && TM == 64), "LAY 0: 2 x 64 tokens; LAY 1: 64 tokens");
	static_assert(LASTD == 0 || LASTD <= NS - 2, "LASTD <= NS - 2");
	constexpr int WN = LAY == 1 ? BN / 2 : BN;
	constexpr int NACC = WN / 2;
	constexpr int XB = TM * 128, WB = BN * 128, SB = XB + WB;
	constexpr int NCW = 8;
	static_assert(XB % 1024 == 0 && WB % 1024 == 0, "1024-B stage alignment");
	static_assert(WN % 8 == 0 && WN <= 256, "wgmma N");
	extern __shared__ __align__(1024) unsigned char sm_raw[];
	const u32 bars = (smem_u32(sm_raw) + 1023) & ~1023u;
	const u32 full = bars, empty = bars + 8 * NS, rbar = bars + 16 * NS;
	const u32 ring = bars + 1024;
	const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
	const int bid = (int)blockIdx.x;
	const int nkb = NKB;
	const int mt = bid % MTC, nt = bid / MTC;
	const int tok0 = mt * TM, col0 = nt * BN;
	auto issue_own = [&](int slot, int kb) {
		tma2d(ring + slot * SB, &p.tmx, kb * 64, tok0, full + 8 * slot);
		const u64 wb = WPBT::get();
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
								 :: "r"(ring + slot * SB + XB), "l"(wb + ((u64)nt * NKBT + (u64)kb) * WB), "r"(WB), "r"(full + 8 * slot) : "memory");
	};
	constexpr u32 EXP = SB;
	const int NPRO = NS < nkb ? NS : nkb;
	if (tid == 0) {
		mbar_init(full, 1);
		mbar_init(full + 8, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		mbar_expect_arrive(full, EXP);
		issue_own(0, 0);
		mbar_expect_arrive(full + 8, EXP);
		issue_own(1, 1);
#pragma unroll
		for (int s = 2; s < NS; ++s) mbar_init(full + 8 * s, 1);
#pragma unroll
		for (int s = 0; s < NS; ++s) mbar_init(empty + 8 * s, NCW);
		mbar_init(rbar, 1);
		mbar_init(rbar + 8, 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
		for (int s = 2; s < NPRO && s < NS; ++s) {
			mbar_expect_arrive(full + 8 * s, EXP);
			issue_own(s, s);
		}
	}
	__syncthreads();
	if (wg == 0) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
		if (tid == 0) {
			int slot = 0, ph = 0;
#pragma unroll 1
			for (int kb = NS; kb < nkb; ++kb) {
				mbar_wait(empty + 8 * slot, ph);
				mbar_expect_arrive(full + 8 * slot, EXP);
				issue_own(slot, kb);
				if (++slot == NS) { slot = 0; ph ^= 1; }
			}
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
	const int g = __shfl_sync(0xffffffffu, wg, 0) - 1;
	const int wq = __shfl_sync(0xffffffffu, (tid >> 5) & 3, 0);
	float acc[NACC];
#pragma unroll
	for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
	const u32 xoff = LAY == 0 ? g * 8192 : 0;
	const u32 woff = LAY == 1 ? g * (WN * 128) : 0;
	const u64 da0 = mkdesc(ring + xoff), db0 = mkdesc(ring + XB + woff);
	int slot = 0, ph = 0, pslot = 0;
#pragma unroll 1
	for (int kb = 0; kb < nkb; ++kb) {
		if (LASTD > 0 && g == 1 && kb == nkb - LASTD) asm volatile("bar.sync 5, 256;" ::: "memory");
		mbar_wait(full + 8 * slot, ph);
		const u64 so = (u64)(slot * (SB >> 4));
		wg_fence();
#pragma unroll
		for (int j = 0; j < 4; ++j) WGSS<WN>(acc, da0 + so + 2 * j, db0 + so + 2 * j);
		wg_commit();
		const bool solo = LASTD > 0 && kb >= nkb - LASTD;
		if (!solo) {
			wg_wait<1>(); fence_acc<NACC>(acc);
			if (kb > 0) { __syncwarp(); if (lane == 0) mbar_arrive(empty + 8 * pslot); }
		}
		pslot = slot;
		if (++slot == NS) { slot = 0; ph ^= 1; }
	}
	wg_wait<0>(); fence_acc<NACC>(acc);
	if (LASTD > 0 && g == 0) asm volatile("bar.arrive 5, 256;" ::: "memory");
	const int tokw = tok0 + (LAY == 0 ? 64 * g : 0);
	const int colw = col0 + (LAY == 1 ? WN * g : 0);
	store_out<WN, N>(acc, p, tokw, colw, lane, wq);
}
"""


def dlbf__kk_kname(layer, cfg):
	return f"kg_{layer}_" + "_".join(map(str, cfg))


def dlbf__kk_smem_bytes(cfg):
	TM, BN, NS = cfg[0], cfg[1], cfg[4]
	return 2048 + NS * (TM * 128 + BN * 128)


def dlbf__kk_build(specs, wpb):
	wns = set()
	src_k = ""
	ents = {}
	for layer, n, k, cfg in specs:
		TM, BN, LAY, NS, LASTD = cfg[0], cfg[1], cfg[2], cfg[4], cfg[14]
		WN = BN // 2 if LAY == 1 else BN
		wns.add(WN)
		assert k % 64 == 0 and n % BN == 0
		kn = dlbf__kk_kname(layer, cfg)


		src_k += (f'struct WPB_{kn} {{ static __device__ __forceinline__ u64 get() {{ u64 r; '
				  f'asm volatile("{{ .reg .u32 z; .reg .u64 zz; mov.u32 z, %%dynamic_smem_size; shr.u32 z, z, 31; cvt.u64.u32 zz, z; '
				  f'mov.u64 %0, {wpb[(layer, cfg)]}; add.u64 %0, %0, zz; }}" : "=l"(r)); return r; }} }};\n')
		src_k += (f'extern "C" __global__ void __launch_bounds__(384, 1) {kn}(const __grid_constant__ P p) '
				  f'{{ vg_body<{TM}, {BN}, {LAY}, {NS}, {k // 64}, {n}, {dlbf__kk_MMAX // TM}, {LASTD}, {k // 64}, WPB_{kn}>(p); }}\n')
		ents[(layer, cfg)] = {"kn": kn, "n": n, "k": k, "cfg": cfg, "smem": dlbf__kk_smem_bytes(cfg)}
	specs_src = "".join(f"template <> __device__ __forceinline__ void WGSS<{n}>(float* d, u64 da, u64 db) {{ wg_ss_n{n}(d, da, db); }}\n"
						for n in sorted(wns))
	src = dlbf__kk_HEAD + "".join(_wg_ss_asm(n) for n in sorted(wns)) + dlbf__kk_BODY.replace("@WGSS_SPECS@", specs_src) + src_k
	return _SwizzledGemmModule(src), ents


class dlbf__kk_VG:

	def __init__(self, weights, lcfgs):
		specs, packed, wpb = [], {}, {}
		for layer, cfg in lcfgs:
			w = weights[layer]
			specs.append((layer, w.shape[0], w.shape[1], cfg))
			key = (layer, cfg[1])
			if key not in packed:
				packed[key] = _pack_w_sw128(w.contiguous(), cfg[1])
			wpb[(layer, cfg)] = packed[key].data_ptr()
		self.packed = packed
		self.mod, self.ents = dlbf__kk_build(specs, wpb)
		for (layer, cfg), e in self.ents.items():
			e["wp"] = packed[(layer, cfg[1])]
			assert e["smem"] <= dlbf__kk_SMEM_MAX, (layer, cfg, e["smem"])
		self.xm = {}

	def run(self, x, layer, cfg):
		e = self.ents[(layer, cfg)]
		TM, BN = cfg[0], cfg[1]
		m, k = x.shape
		key = (x.data_ptr(), m, k, TM)
		tmx = self.xm.get(key)
		if tmx is None:
			tmx = self.xm[key] = _tmap2d(x.data_ptr(), m, k, TM)
		out = torch.empty((m, e["n"]), dtype=torch.bfloat16, device=x.device)
		mt = dlbf__kk_MMAX // TM
		ncta = (e["n"] // BN) * mt
		args = tmx + bytes(256) + struct.pack("<QQQQQQiiii", out.data_ptr(), 0, 0, 0, e["wp"].data_ptr(), x.data_ptr(),
											  m, mt, (e["n"] // BN) * mt, 0)
		args += bytes(272)
		self.mod.run(e["kn"], ncta, 384, e["smem"], args, pdl=layer in ('o',))
		return out


dlbf__kk_G256K_CFG = {
	"o": (128, 128, 0, 1, 6, 0, 0, 0, 0, 0, 0, 2, 1, 0, 3, 2, 0, 0, 0),
	"unpooler": (128, 128, 0, 1, 6, 0, 0, 0, 0, 0, 0, 2, 1, 0, 3, 2, 0, 0, 0),
	"pooler": (64, 128, 1, 1, 9, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 2, 0, 0, 0),
}
dlbf__kk_G256K_M = (193, 256)


"""O8 / o8: verify-1 (m = 8) projection for o W[8192, 1024] (agent O8, claude/t3/O8, 2026-11-03).

    state = prepare_o8(weights)          # never raises; F12 pack of o + one NVRTC compile (~1-3 s)
    out   = run_o8(x, config, state)     # -> [8, 8192] bf16 for (o, m == 8), else None (the base keeps the shape)

Format: agent G's lossless 12-bit F12 tiles in agent N's ta16 fragment order (16-row tile = 16 chunks of 64 k, each
lo 2 x 512 B | nibble 512 B; decoded fake bf16 = true * 2^(112 - E_lo) exactly; out-of-window weights ("escapes",
~1e-4) decode as 2^-15), followed by a compact per-tile escape list (u32: 1 << 31 | row << 26 | k << 16 | true bits).
Kernel (mma.sync m16n8k16 bf16, FP32 accumulation; W = A operand, the 8 tokens = B):
  512 CTAs x 16 warps, CTA = one 16-row tile, warp = one 64-k chunk (3 W + 2 x LDG.128 + 1 list word per lane);
  32 registers -> 4 CTAs per SM = one wave (agent N's ta16 runs 3 per SM: 23 % of the CTAs in a second wave).
  Escapes are fixed inside the warp that owns their k (no x gathers, no escape slots in the tail): lane (tok, t_k)
  holds x[tok][k] in its B fragment and corrects the warp's partial in smem exactly,
  p = (p - x * 2^-15) + x * true * 2^(112 - E_lo); then the 16 partials are summed and scaled by 2^(E_lo - 112).
  Weight pointer baked into the kernel as a compile-time constant.
"""

dlbf__o8_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct PM { const u16* x; u16* out; int M; int pad; };
__device__ __forceinline__ uint4 ldg128(const void* p) {
	uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ u32 ldg32(const void* p) {
	u32 v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ldx128(const void* p) {
	uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ u32 rotr(u32 x, int s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ u16 f2bf(float v) { u16 o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v)); return o; }
__device__ __forceinline__ void mma4(float* d, const uint4 a, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hi12(u32 x, u32 M87) {
	u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(M87), "n"(0x38383838)); return r;
}
""" + _CU_DECODE12F + r"""template <unsigned long long WA, int K, int N, unsigned RB, unsigned SC, unsigned ISC, int MC, int NR>
__device__ __forceinline__ void o8_body(const PM& q) {
	constexpr int CB = 1536, RP = 20, NW = 16;
	__shared__ float red[NW][MC][RP];
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const u8* wb; asm("mov.u64 %0, %1;" : "=l"(wb) : "n"(WA));
	const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, g = lane >> 2, t = lane & 3;
	const u8* cb = wb + (size_t)blockIdx.x * RB;
	uint4 lo[2], nb, xb[2];
	const u8* tb = cb + (size_t)wid * CB + lane * 16;
	const u16* xr = q.x + (size_t)(g < MC ? g : 0) * K + wid * 64 + 8 * t;
	lo[0] = ldg128(tb);
	lo[1] = ldg128(tb + 512);
	nb = ldg128(tb + 1024);
	u32 ev[NR];
#pragma unroll
	for (int rr = 0; rr < NR; ++rr) ev[rr] = ldg32(cb + 16 * CB + (rr * 32 + lane) * 4);
	if (q.M) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
	for (int i = 0; i < 2; ++i) xb[i] = g < MC ? ldx128(xr + 32 * i) : make_uint4(0, 0, 0, 0);
	const u32 M87 = 0x87878787u | ((ev[0] >> 24) & 0x40u);
	float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int i = 0; i < 2; ++i) {
		const u32 c0 = i ? nb.z : nb.x, c1 = i ? nb.w : nb.y;
		mma4(acc, decode12f(lo[i].x, lo[i].y, c0, M87), xb[i].x, xb[i].y);
		mma4(acc, decode12f(lo[i].z, lo[i].w, c1, M87), xb[i].z, xb[i].w);
	}
	const int tk = 2 * t;
	if (tk < MC) { red[wid][tk][g] = acc[0]; red[wid][tk][g + 8] = acc[2]; }
	if (tk + 1 < MC) { red[wid][tk + 1][g] = acc[1]; red[wid][tk + 1][g + 8] = acc[3]; }
#pragma unroll
	for (int rr = 0; rr < NR; ++rr) {
		const u32 e0 = ev[rr];
		u32 bal = __ballot_sync(~0u, (e0 >> 31) && ((e0 >> 16) & 1023) / 64 == (u32)wid);
		while (bal) {
			__syncwarp();
			const u32 j = __ffs(bal) - 1;
			bal &= bal - 1;
			const u32 e = __shfl_sync(~0u, e0, j);
			const u32 kl = (e >> 16) & 63;
			const uint4 v = (kl & 32) ? xb[1] : xb[0];
			const u32 wv = (kl & 4) ? ((kl & 2) ? v.w : v.z) : ((kl & 2) ? v.y : v.x);
			const float xf = __uint_as_float((kl & 1) ? (wv & 0xffff0000u) : (wv << 16));
			if (t == ((kl >> 3) & 3) && g < MC) {
				float* p = &red[wid][g][(e >> 26) & 15];
				*p = fmaf(xf, __uint_as_float(e << 16) * __uint_as_float(ISC), fmaf(xf, -3.0517578125e-05f, *p));
			}
		}
	}
	__syncthreads();
#pragma unroll 1
	for (int o = tid; o < MC * 16 && o == tid; o += NW * 32) {
		const int tok = (u32)o / 16, row = (u32)o % 16;
		float s = 0.f;
#pragma unroll
		for (int w = 0; w < NW; ++w) s += red[w][tok][row];
		q.out[(size_t)tok * N + (size_t)blockIdx.x * 16 + row] = f2bf(fmaf(s, __uint_as_float(SC), 0.f));
	}
}
"""

dlbf__o8_FAKE12 = 112
dlbf__o8_OWN_M = (8,)
dlbf__o8_NR_MAX = 4


def dlbf__o8_pack_o8(w):
	n, k = w.shape
	assert n % 16 == 0 and k == 1024
	T, KC, SW = n // 16, 16, 4
	f = _f12_compress(w)
	dev = w.device
	ln = torch.arange(32, device=dev)
	g, t = ln // 4, ln % 4
	rr = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
	ko = torch.tensor([0, 1, 0, 1, 2, 3, 2, 3], device=dev)
	st = torch.arange(SW, device=dev)
	k0 = (torch.arange(KC, device=dev)[:, None, None] * 64 + (32 * (st // 2) + 4 * (st % 2))[None, :, None]
		  + 8 * t[None, None, :])
	kk = (k0[..., None] + ko)[None]
	rows = torch.arange(T, device=dev)[:, None, None, None, None] * 16 + rr[None, None, None]
	lo = f["lo"][rows, kk].to(torch.uint8)
	lo = lo.view(T, KC, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KC, 1024)
	nw = _f12_pack_nib8(f["nib"][rows, kk]).view(T, KC, 4, 32).permute(0, 1, 3, 2).contiguous()
	chunks = torch.cat([lo, nw.view(torch.uint8).reshape(T, KC, 512)], 2).reshape(T, KC * 1536)
	er, ek = f["esc"].nonzero(as_tuple=True)
	tile = er // 16
	cnt = torch.bincount(tile, minlength=T)
	NR = max(1, -(-int(cnt.max()) // 32)) if len(er) else 1
	words = torch.zeros((T, NR * 32), dtype=torch.int64, device=dev)
	safe = True
	if len(er):
		first = torch.zeros(T + 1, dtype=torch.int64, device=dev)
		first[1:] = torch.cumsum(cnt, 0)
		pos = torch.arange(len(er), device=dev) - first[tile]
		ub = f["u"][er, ek].to(torch.int64)
		words[tile, pos] = (1 << 31) | ((er % 16) << 26) | (ek.to(torch.int64) << 16) | ub
		a = ((ub.to(torch.int32) << 16).view(torch.float32).double() * 2.0 ** (dlbf__o8_FAKE12 - f["elo"])).abs()
		safe = bool(((a == 0) | ((a >= 2.0 ** -126) & (a < 2.0 ** 127))).all())
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
	blob = torch.cat([chunks, words.contiguous().view(torch.uint8).view(T, NR * 128)], 1).contiguous()
	return {"w": blob.view(-1), "RB": blob.shape[1], "n": n, "k": k, "elo": f["elo"], "NR": NR, "safe": safe}


def dlbf__o8__launch(x, m, ent, st):
	out = torch.empty((m, ent["n"]), dtype=torch.bfloat16, device=x.device)
	st["mod"].run(f"o8_m{m}", ent["n"] // 16, 512, 0, struct.pack("<QQii", x.data_ptr(), out.data_ptr(), m, 0), pdl=True)
	return out


def dlbf__o8_prepare_o8(weights):
	st = {"ent": None}
	try:
		w = weights.get("o")
		if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (8192, 1024):
			return st
		ent = dlbf__o8_pack_o8(w.contiguous())
		if not ent["safe"] or ent["NR"] > dlbf__o8_NR_MAX:
			return st
		sc = 2.0 ** (ent["elo"] - dlbf__o8_FAKE12)
		src = dlbf__o8_SRC + "".join(
			f'extern "C" __global__ void __launch_bounds__(512, 4) o8_m{m}(const __grid_constant__ PM q) '
			f'{{ o8_body<{ent["w"].data_ptr()}ull,{ent["k"]},{ent["n"]},{ent["RB"]}u,{_f32bits(sc)}u,{_f32bits(1.0 / sc)}u,'
			f'{m},{ent["NR"]}>(q); }}\n' for m in dlbf__o8_OWN_M)
		st["mod"] = _Nvrtc(src, "o8.cu", ["--use_fast_math"])
		g = torch.Generator(device="cuda").manual_seed(4321)
		for m in dlbf__o8_OWN_M:
			x = torch.randn((m, 1024), generator=g, device="cuda").to(torch.bfloat16)
			ref = x.float() @ w.float().T
			err = float((dlbf__o8__launch(x, m, ent, st).float() - ref).norm() / ref.norm())
			if not err < 5e-3:
				print(f"[o8] self-test failed at m={m}: rel err {err:.3e}", flush=True)
				return {"ent": None}
		torch.cuda.synchronize()
		st["ent"] = ent
	except Exception as ex:
		print(f"[o8] prepare failed, base keeps o: {type(ex).__name__}: {ex}", flush=True)
		st = {"ent": None}
	return st


def dlbf__o8_run_o8(x, config, state):
	ent = state.get("ent")
	m = config["m"]
	if ent is None or config["layer"] != "o" or m not in dlbf__o8_OWN_M or config["n"] != ent["n"]:
		return None
	if (x.dim() != 2 or x.shape != (m, ent["k"]) or not x.is_contiguous() or x.dtype != torch.bfloat16 or not x.is_cuda
			or x.data_ptr() % 16):
		return None
	return dlbf__o8__launch(x, m, ent, state)


# W11: unpooler m = 16 / 32 (agents BF7 + BFT: cdl/BF7/w7.py, cdl/BFT/w11_a.py): W7's RS-wgmma m64n32 / n16 kernel
# with 11-bit weights (F11: low byte + 3-bit code per weight, fake BF16 = true * 2^(120 - E_lo) exactly) and a per-warp
# smem patch plane for out-of-window weights (16-bit records per warp-item, <= 32); PDL edge added for the layer.
dlbf__w11_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
struct __align__(64) TMap { u64 d[16]; };
struct __align__(64) P { TMap xmap; u16* out; u64* trc; float* lg; };
__device__ __forceinline__ void mbar_init(u32 b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void expect_tx(u32 b, u32 n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ bool mbar_try(u32 b, u32 ph) {
	u32 ok;
	asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(b), "r"(ph) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_wait(u32 b, u32 ph) { while (!mbar_try(b, ph)) {} }
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 n, u32 bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3(u32 dst, const TMap* map, u32 bar, int c0, int c1, int c2) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
							 :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 a) {
	uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ float4 lds128f(u32 a) {
	float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v;
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ u32 pack_bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void keep(uint4& a) { asm volatile("" : "+r"(a.x), "+r"(a.y), "+r"(a.z), "+r"(a.w) :: "memory"); }
__device__ __forceinline__ void keep(float& a) { asm volatile("" : "+f"(a) :: "memory"); }
__device__ __forceinline__ void wgmma32(float* d, const uint4 a, u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
			: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
__device__ __forceinline__ void wgmma16(float* d, const uint4 a, u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
			: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1) : "memory");
}
template <int MT> __device__ __forceinline__ void wgmmaN(float* d, const uint4 a, u64 desc) {
	if constexpr (MT == 32) wgmma32(d, a, desc); else wgmma16(d, a, desc);
}
__device__ __forceinline__ void wgmma8ss(float* d, u64 da, u64 db) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(1) : "memory");
}
template <u64 A> __device__ __forceinline__ const u8* cptr() { const u8* q; asm("mov.u64 %0, %1;" : "=l"(q) : "n"(A)); return q; }
__device__ __forceinline__ uint2 lds64(u32 a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ void sts_u8(u32 a, u32 v) { asm volatile("st.shared.u8 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void sts128(u32 a, uint4 v) { asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
__device__ __forceinline__ u32 rotr(u32 x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ u32 sel80(u32 a, u32 b) { u32 r; asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(0x80808080u)); return r; }
__device__ __forceinline__ u32 hi11(u32 x, u32 p) { u32 r; asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(x), "r"(0x83838383u), "r"(p)); return r; }
__device__ __forceinline__ void dec11(uint4 (&o)[4], const u32 (&L)[8], u32 W0, u32 W1, u32 W2, const u32 (&P)[8]) {
	u32 X[8];
	X[0] = W0; X[1] = rotr(W0, 3); X[2] = W1; X[3] = rotr(W1, 3); X[4] = W2; X[5] = rotr(W2, 3);
	X[6] = sel80(rotr(W0, 6), rotr(W1, 5)); X[7] = sel80(rotr(W0, 7), rotr(W2, 5));
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const u32 hA = hi11(X[2 * j], P[2 * j]), hB = hi11(X[2 * j + 1], P[2 * j + 1]);
		o[j].x = prmt(L[2 * j], hA, 0x5140); o[j].y = prmt(L[2 * j], hA, 0x7362);
		o[j].z = prmt(L[2 * j + 1], hB, 0x5140); o[j].w = prmt(L[2 * j + 1], hB, 0x7362);
	}
}
__device__ __forceinline__ u32 lds_u16(u32 a) { u16 v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a)); return (u32)v; }
__device__ __forceinline__ u32 lds32(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
template <int MT, int IFL = 0, bool RT = false, bool C64 = false>
__device__ __forceinline__ void w11_item(float (&acc)[MT / 2], float (&racc)[4], u32 rlo, uint4 (&aw)[4], u32 wl, u32 lane8, u32 xlo, u64 dhi, u32 relw, bool rel,
																				 u32 pa, u32 pb, u32 lane16, u32& rec, u32& rec2, u32& cnt, u32 nh, u32 trl, int lane) {
	const uint4 v0 = lds128(wl), v1 = lds128(wl + 512);
	const uint2 c01 = lds64(wl - lane8 + 1024);
	const u32 c2 = lds32(wl - lane8 - (lane8 >> 1) + 1280);
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // W11V: W-slot LDS (generic) before the bulk refill (async)
	__syncwarp();
	if (rel) mbar_arrive(relw);
	const uint4 p0 = (IFL & 1) ? make_uint4(0x3C3C3C3Cu, 0x3C3C3C3Cu, 0x3C3C3C3Cu, 0x3C3C3C3Cu) : lds128(pa + lane16);
	const uint4 p1 = (IFL & 1) ? p0 : lds128(pa + lane16 + 512);
	wg_wait0();
#pragma unroll
	for (int f = 0; f < 4; ++f) keep(aw[f]);
	{
		const u32 L[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
		const u32 P[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
		dec11(aw, L, c01.x, c01.y, c2, P);
	}
	if (IFL & 2) {
		u32 x = 0;
#pragma unroll
		for (int f = 0; f < 4; ++f) x ^= aw[f].x ^ aw[f].y ^ aw[f].z ^ aw[f].w;
		acc[0] += __uint_as_float(x & 0x007FFFFFu);
	} else {
		wg_fence();
#pragma unroll
		for (int f = 0; f < 4; ++f) wgmmaN<MT>(acc, aw[f], dhi | (u64)(xlo + (u32)((f & 3) * 2)));
		if constexpr (RT) {
#pragma unroll
			for (int f = 0; f < 4; ++f) wgmma8ss(racc, dhi | (u64)(xlo + (u32)(f * 2)), dhi | (u64)(rlo + (u32)(f * 2)));
		}
		wg_commit();
	}
	if (!(IFL & 1)) {
		u32 ncnt = 0, nrec = 0, nrec2 = 0;
		if (nh) {
			const u32 h = lds32(nh);
			ncnt = h >> 16;
			if ((u32)lane < ncnt) nrec = lds_u16(trl + (h & 0xFFFFu) * 2);
			if (C64 && ncnt > 32u && (u32)lane + 32u < ncnt) nrec2 = lds_u16(trl + ((h & 0xFFFFu) + 32u) * 2);
		}
		__syncwarp();
		if ((u32)lane < cnt) sts_u8(pa + (rec & 1023u), 0x3Cu);
		if (C64 && cnt > 32u && (u32)lane + 32u < cnt) sts_u8(pa + (rec2 & 1023u), 0x3Cu);
		if ((u32)lane < ncnt) sts_u8(pb + (nrec & 1023u), (nrec >> 8) & 0x7Cu);
		if (C64 && ncnt > 32u && (u32)lane + 32u < ncnt) sts_u8(pb + (nrec2 & 1023u), (nrec2 >> 8) & 0x7Cu);
		__syncwarp();
		rec = nrec; rec2 = nrec2; cnt = ncnt;
	}
}
template <int NWG, int SC, int NS, int NST0, int NST1, int XLAG, int S, int WMAJ, int NCTA, u64 WA, u64 EA, int EW, int HB,
					u32 SCB, int NOUT, int M, int TRC, int FL = 0, int MT = 32, int XT = 0, int XTP = 0, u64 RA = 0, int NPW = NS, bool C64 = false>
__device__ __forceinline__ void w11_body(const P& p) {
	constexpr int XB = MT * 128, NA = MT / 2, HJ = MT / 16;
	constexpr int WCP = SC * 5632, WSB = (WCP + 1023) & ~1023;
	constexpr bool RT = RA != 0;
	constexpr int RCB = RT ? SC * 1024 : 0, RRB = RT ? (S - 1) * 512 : 0;
	constexpr int NCH = NST0 * SC, SLB = WSB + SC * XB + RCB, RS = 68, PLB = 32 * RS * 4;
	constexpr int CPW = SC >= NWG ? SC / NWG : 1, SSTEP = SC >= NWG ? 1 : NWG / SC, NUSE = SC < NWG ? SC : NWG;
	constexpr bool EPT = (FL & 8192) != 0 || S > 1;
	constexpr int HPB = 128 * HJ * 8;
	constexpr int RBB = (S - 1) * 2 * HPB;
	constexpr int OE = NS * SLB, ORB = OE + EW, OEP = ORB + RBB + RRB, OPL = (OEP + (EPT ? 28672 : 0) + 1023) & ~1023,
								OXT = OPL + NWG * 4 * 2048, OBAR = OXT + XT * SC * XB;
	static_assert(CPW == 1, "w11: one chunk per warpgroup item (SC <= NWG)");
	static_assert(SC % NWG == 0 || NWG % SC == 0, "chunk -> warpgroup map");
	static_assert(NS % SSTEP == 0, "a warpgroup must see every phase of the slots it waits on (parity aliasing)");
	static_assert(NWG * PLB <= NS * SLB, "partials alias the ring");
	static_assert(NWG == 2 || NWG == 4, "epilogue maps");
	static_assert(NST1 <= NST0, "rank 0 holds the most stages");
	static_assert((MT == 32 || MT == 16) && M <= MT, "token tile");
	static_assert(MT == 32 || EPT, "MT 16: tree epilogue only");
	static_assert(!(EPT && NWG == 4 && SSTEP > 2), "tree epilogue: warpgroup pairs (SC >= NWG / 2)");
	static_assert(!RT || (EPT && NWG == 4 && SSTEP == 2 && S <= 2 && !(FL & 65536)), "fused router: tree epilogue");
	static_assert((SLB & 1023) == 0, "slot alignment (128B-swizzle atoms)");
	extern __shared__ __align__(1024) unsigned char smraw[];
	const u32 s0 = (u32)__cvta_generic_to_shared(smraw);
	const u32 sb = (s0 + 1023u) & ~1023u;
	unsigned char* gb = smraw + (sb - s0);
	const u32 full = sb + OBAR, empty = full + 8 * NS, emptyx = empty + 8 * NS, ebar = emptyx + 8 * NS, rbar = ebar + 8,
						xtb = rbar + 8;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x;
	const int rank = S > 1 ? (cta % S) : 0, rb = S > 1 ? (cta / S) : cta;
	const int nst = rank ? NST1 : NST0;
	const int kb0 = rank ? NST0 * SC + (rank - 1) * NST1 * SC : 0;
	constexpr bool XP = (FL & 4096) != 0;
	volatile int* wcnt = reinterpret_cast<volatile int*>(gb + OBAR + 8 * (3 * NS + 3));
	const int t0s = nst - XT;
	if (XP && warp == NWG * 4 + 1) {
		__syncthreads();
		if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
		if (lane == 0 && !(FL & 32)) {
#pragma unroll 1
			for (int sx = 0; sx < nst; ++sx) {
				const int need = sx + XLAG + 1 < nst ? sx + XLAG + 1 : nst;
				while (*wcnt < need) {}
				const int sl = sx % NS;
				if (sx >= NS) mbar_wait(emptyx + 8 * sl, ((sx / NS) - 1) & 1);
				tma3(sb + sl * SLB + WSB, &p.xmap, full + 8 * sl, 0, 0, kb0 + sx * SC);
			}
		}
		return;
	}
	if (warp == NWG * 4) {
		auto issue_w = [&](int s, int slot) {
			const u8* wb = cptr<WA>();
			const u64 off = WMAJ == 0 ? ((u64)s * NCTA + (u64)cta) * WCP : ((u64)cta * NST0 + (u64)s) * WCP;
			expect_tx(full + 8 * slot, ((FL & 64) ? 0 : WCP) + (((FL & 32) || (XT && s >= t0s)) ? 0 : SC * XB) + RCB);
			if (!(FL & 64)) bulk_g2s(sb + slot * SLB, wb + off, WCP, full + 8 * slot);
		};
		auto issue_x = [&](int s, int slot) { if (!(FL & 32) && !(XT && s >= t0s)) tma3(sb + slot * SLB + WSB, &p.xmap, full + 8 * slot, 0, 0, kb0 + s * SC); };
		auto issue_r = [&](int s, int slot) {
			if constexpr (RT) bulk_g2s(sb + slot * SLB + WSB + SC * XB, cptr<RA>() + ((u64)s * NCTA + (u64)cta) * RCB, RCB, full + 8 * slot);
		};
		auto issue_xt = [&]() {
			if (XT) {
				expect_tx(xtb, XT * SC * XB);
#pragma unroll 1
				for (int i = 0; i < XT; ++i) tma3(sb + OXT + i * SC * XB, &p.xmap, xtb, 0, 0, kb0 + (t0s + i) * SC);
			}
		};
		int nxs = 0;
		if (XP && lane == 0) *wcnt = 0;
		if (lane == 0) {
#pragma unroll
			for (int s = 0; s < NS; ++s) { mbar_init(full + 8 * s, 1); mbar_init(empty + 8 * s, 4 * NUSE); mbar_init(emptyx + 8 * s, 4 * NUSE); }
			mbar_init(ebar, 1);
			mbar_init(xtb, 1);
			if (S > 1) { mbar_init(rbar, 1); if (rank == 0) expect_tx(rbar, RBB + RRB); }
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
			if (!(FL & (1024 | 128))) { expect_tx(ebar, EW); bulk_g2s(sb + OE, cptr<EA>() + (u64)cta * EW, EW, ebar); }
#pragma unroll 1
			for (int s = 0; s < NPW && s < nst; ++s) {
				issue_w(s, s);
				issue_r(s, s);
				if (XP) *wcnt = s + 1;
				if ((FL & 128) && !(FL & 1024) && s == 0) { expect_tx(ebar, EW); bulk_g2s(sb + OE, cptr<EA>() + (u64)cta * EW, EW, ebar); }
			}
			asm volatile("griddepcontrol.wait;" ::: "memory");
			asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll 1
			for (int s = 0; s < NS && s < nst; ++s) {
				if (s >= NPW) {
					issue_w(s, s);
					issue_r(s, s);
					if (XP) *wcnt = s + 1;
					if ((FL & 128) && !(FL & 1024) && s == 0) { expect_tx(ebar, EW); bulk_g2s(sb + OE, cptr<EA>() + (u64)cta * EW, EW, ebar); }
				}
				if (!XP && s - XLAG >= 0) { issue_x(s - XLAG, s - XLAG); ++nxs; }
				if (XT && s == XTP) issue_xt();
			}
		}
		__syncthreads();
		if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
		if (lane == 0) {
			auto xstep = [&](int sx) {
				const int sl = sx % NS;
				if (!(XT && sx >= t0s)) {
					if (sx >= NS) mbar_wait(emptyx + 8 * sl, ((sx / NS) - 1) & 1);
					issue_x(sx, sl);
					if (sx >= NS) issue_r(sx, sl);
				}
				++nxs;
			};
#pragma unroll 1
			for (int s = NS; s < nst; ++s) {
				const int slot = s % NS;
				mbar_wait(empty + 8 * slot, ((s / NS) - 1) & 1);
				issue_w(s, slot);
				if (XP) *wcnt = s + 1;
				if (!XP && s - XLAG >= 0) xstep(s - XLAG);
				if (XT && s == XTP) issue_xt();
			}
#pragma unroll 1
			while (!XP && nxs < nst) xstep(nxs);
		}
		return;
	}
	__syncthreads();
	if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	u16* outp = p.out;
	const int g = warp >> 2, wq = warp & 3, gq = lane >> 2, t = lane & 3;
	if (FL & 32768) {
		const int late0 = SC >= NWG ? 1 : ((nst - 1) % SSTEP);
		const int owner = EPT ? (NWG == 4 ? 128 * 2 * late0 : 0) : 0;
		if (tid == owner && rank == 0) { asm volatile("" : "+l"(outp)); asm volatile("st.global.b32 [%0], %1;" :: "l"(outp + rb * 64), "r"(0u) : "memory"); }
	}
	float acc[NA], racc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int i = 0; i < NA; ++i) acc[i] = 0.f;
	uint4 aw[4 * CPW];
#pragma unroll
	for (int f = 0; f < 4 * CPW; ++f) aw[f] = make_uint4(0, 0, 0, 0);
	const u64 dhi = ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
	const u32 lo0 = (1u << 16) | (((sb + WSB) >> 4) & 0x3FFFu);
	const u32 wwarp0 = sb + wq * 1408;
	u32 pa = sb + OPL + warp * 2048, pb = pa + 1024;
	{
		const uint4 c = make_uint4(0x3C3C3C3Cu, 0x3C3C3C3Cu, 0x3C3C3C3Cu, 0x3C3C3C3Cu);
		sts128(pa + lane * 16, c); sts128(pa + 512 + lane * 16, c); sts128(pb + lane * 16, c); sts128(pb + 512 + lane * 16, c);
	}
	__syncwarp();
	if (!(FL & 1024)) mbar_wait(ebar, 0);
	const u32 tab = sb + OE, trec = tab + NCH * 16, trl = trec + lane * 2;
	const u32 lane8 = lane * 8, lane16 = lane * 16;
	const int cfirst = SC >= NWG ? g * CPW : g % SC;
	int s = SC >= NWG ? 0 : g / SC;
	int slot = s % NS, ph = (s / NS) & 1;
	const u32 wl0 = wwarp0 + cfirst * 5632 + lane16;
	u32 cnt = 0, rec = 0, rec2 = 0;
	if (s < nst) {
		const u32 h = lds32(tab + ((s * SC + cfirst) * 4 + wq) * 4);
		cnt = h >> 16;
		if ((u32)lane < cnt) { rec = lds_u16(trec + ((h & 0xFFFFu) + lane) * 2); sts_u8(pa + (rec & 1023u), (rec >> 8) & 0x7Cu); }
		if (C64 && cnt > 32u && (u32)lane + 32u < cnt) { rec2 = lds_u16(trec + ((h & 0xFFFFu) + lane + 32u) * 2); sts_u8(pa + (rec2 & 1023u), (rec2 >> 8) & 0x7Cu); }
	}
	__syncwarp();
#pragma unroll 1
	for (; s < nst; s += SSTEP) {
		mbar_wait(full + 8 * slot, ph);
		const u32 sbase = slot * SLB;
		u32 xlo = lo0 + (sbase >> 4) + cfirst * (XB >> 4);
		const u32 rlo = lo0 + ((sbase + SC * XB + cfirst * 1024) >> 4);
		if (XT && s >= t0s) {
			if (s < t0s + SSTEP) mbar_wait(xtb, 0);
			xlo = (1u << 16) | (((sb + OXT + (s - t0s) * SC * XB + cfirst * XB) >> 4) & 0x3FFFu);
		}
		if ((FL & 131072) && EPT && s + SSTEP >= nst && lane == 0 && rank == 0) {
			const int late1 = SC >= NWG ? 1 : ((nst - 1) % SSTEP);
			if (NWG == 2 || (g >> 1) == late1) {
				const int hh1 = NWG == 4 ? (g & 1) : g;
				asm volatile("st.global.b32 [%0], %1;" :: "l"(outp + (size_t)(16 * hh1) * NOUT + rb * 64 + 16 * wq), "r"(0u) : "memory");
			}
		}
		const u32 nh = (s + SSTEP < nst && !(FL & (1 << 20))) ? tab + (((s + SSTEP) * SC + cfirst) * 4 + wq) * 4 : 0u;
		if (!(FL & 1)) w11_item<MT, ((FL >> 20) & 3), RT, C64>(acc, racc, rlo, aw, wl0 + sbase, lane8, xlo, dhi, empty + 8 * slot, lane == 0,
																									pa, pb, lane16, rec, rec2, cnt, nh, trl, lane);
		else if (lane == 0) mbar_arrive(empty + 8 * slot);
		{ const u32 t2 = pa; pa = pb; pb = t2; }
		wg_wait0();
#pragma unroll
		for (int f = 0; f < 4 * CPW; ++f) keep(aw[f]);
#pragma unroll
		for (int i = 0; i < NA; ++i) keep(acc[i]);
		if constexpr (RT) {
#pragma unroll
			for (int i = 0; i < 4; ++i) keep(racc[i]);
		}
		if (lane == 0) mbar_arrive(emptyx + 8 * slot);
		slot += SSTEP; ph ^= (slot >= NS) ? 1 : 0; if (slot >= NS) slot -= NS;
	}
	const float sc = __uint_as_float(SCB);
	if (EPT) {
		const int late = SC >= NWG ? 1 : ((nst - 1) % SSTEP);
		const int pr = NWG == 4 ? (g >> 1) : 1, hh = NWG == 4 ? (g & 1) : g;
		if ((FL & 262144) && NWG == 4 && pr != late) return;
		if (NWG == 4 && pr != late) {
#pragma unroll
			for (int i = 0; i < NA / 4; ++i)
				asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sb + OEP + hh * 8192 + wq * 2048 + (i * 32 + lane) * 16),
										 "f"(acc[4 * i]), "f"(acc[4 * i + 1]), "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
			if constexpr (RT) {
				if (wq < 2) asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sb + OEP + 24576 + g * 1024 + (wq * 32 + lane) * 16),
																 "f"(racc[0]), "f"(racc[1]), "f"(racc[2]), "f"(racc[3]) : "memory");
			}
			asm volatile("bar.arrive %0, 256;" :: "r"(2 + hh) : "memory");
			return;
		}
		if (NWG == 4 && !(FL & 262144)) {
			bar_named(2 + hh, 256);
#pragma unroll
			for (int i = 0; i < NA / 4; ++i) {
				const float4 v = lds128f(sb + OEP + hh * 8192 + wq * 2048 + (i * 32 + lane) * 16);
				acc[4 * i] += v.x; acc[4 * i + 1] += v.y; acc[4 * i + 2] += v.z; acc[4 * i + 3] += v.w;
			}
		}
		if (!(FL & 524288)) {
#pragma unroll
		for (int jj = 0; jj < HJ; ++jj) {
			const float a0 = hh ? acc[4 * jj] : acc[4 * (HJ + jj)], a1 = hh ? acc[4 * jj + 1] : acc[4 * (HJ + jj) + 1];
			const float a2 = hh ? acc[4 * jj + 2] : acc[4 * (HJ + jj) + 2], a3 = hh ? acc[4 * jj + 3] : acc[4 * (HJ + jj) + 3];
			asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sb + OEP + 16384 + hh * 4096 + wq * 1024 + (jj * 32 + lane) * 16),
									 "f"(a0), "f"(a1), "f"(a2), "f"(a3) : "memory");
		}
		if constexpr (RT) {
			if (wq < 2) asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(sb + OEP + 24576 + g * 1024 + (wq * 32 + lane) * 16),
															 "f"(racc[0]), "f"(racc[1]), "f"(racc[2]), "f"(racc[3]) : "memory");
		}
		bar_named(4, 256);
		}
		float v[HJ][4];
#pragma unroll
		for (int jj = 0; jj < HJ; ++jj) {
			const float4 q = (FL & 524288) ? make_float4(0.f, 0.f, 0.f, 0.f) : lds128f(sb + OEP + 16384 + (1 - hh) * 4096 + wq * 1024 + (jj * 32 + lane) * 16);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const float mine = hh ? acc[4 * (HJ + jj) + e] : acc[4 * jj + e];
				v[jj][e] = (mine + (e == 0 ? q.x : e == 1 ? q.y : e == 2 ? q.z : q.w)) * sc;
			}
		}
		bool store = true;
		if (S > 1) {
			if (rank != 0) {
				asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
				u32 rdst, rmb;
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(sb + ORB + ((rank - 1) * 2 + hh) * HPB + (wq * 32 + lane) * (HJ * 8)), "r"(0));
				asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(rbar), "r"(0));
				if constexpr (HJ == 2)
					asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
											 :: "r"(rdst), "r"(pack_bf2(v[0][0], v[0][1])), "r"(pack_bf2(v[0][2], v[0][3])), "r"(pack_bf2(v[HJ - 1][0], v[HJ - 1][1])),
													"r"(pack_bf2(v[HJ - 1][2], v[HJ - 1][3])), "r"(rmb) : "memory");
				else
					asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
											 :: "r"(rdst), "r"(pack_bf2(v[0][0], v[0][1])), "r"(pack_bf2(v[0][2], v[0][3])), "r"(rmb) : "memory");
				store = false;
			} else {
				mbar_wait(rbar, 0);
#pragma unroll
				for (int r = 1; r < S; ++r) {
					const u32 ra = sb + ORB + ((r - 1) * 2 + hh) * HPB + (wq * 32 + lane) * (HJ * 8);
					u32 qx, qy, qz = 0, qw = 0;
					if constexpr (HJ == 2) { const uint4 q = lds128(ra); qx = q.x; qy = q.y; qz = q.z; qw = q.w; }
					else asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(qx), "=r"(qy) : "r"(ra) : "memory");
					v[0][0] += __uint_as_float(qx << 16); v[0][1] += __uint_as_float(qx & 0xFFFF0000u);
					v[0][2] += __uint_as_float(qy << 16); v[0][3] += __uint_as_float(qy & 0xFFFF0000u);
					if constexpr (HJ == 2) {
						v[HJ - 1][0] += __uint_as_float(qz << 16); v[HJ - 1][1] += __uint_as_float(qz & 0xFFFF0000u);
						v[HJ - 1][2] += __uint_as_float(qw << 16); v[HJ - 1][3] += __uint_as_float(qw & 0xFFFF0000u);
					}
				}
			}
		}
		if constexpr (RT) {
			if (hh == 0 && wq < 2) {
				const u32 rp = sb + OEP + 24576 + (wq * 32 + lane) * 16, ra = sb + ORB + RBB + (wq * 32 + lane) * 8;
				float4 r = lds128f(rp);
#pragma unroll
				for (int q = 1; q < 4; ++q) { const float4 u = lds128f(rp + q * 1024); r.x += u.x; r.y += u.y; r.z += u.z; r.w += u.w; }
				float l0 = r.x + r.y, l1 = r.z + r.w;
				if (S > 1 && rank != 0) {
					u32 rdst, rmb;
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(ra), "r"(0));
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rmb) : "r"(rbar), "r"(0));
					asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
											 :: "r"(rdst), "r"(__float_as_uint(l0)), "r"(__float_as_uint(l1)), "r"(rmb) : "memory");
				} else {
					if (S > 1) { const uint2 q = lds64(ra); l0 += __uint_as_float(q.x); l1 += __uint_as_float(q.y); }
					const int tok = 16 * wq + gq, j = rb * 4 + t;
					if (tok < M) p.lg[tok * (NCTA / S) * 4 + j] = l0;
					if (tok + 8 < M) p.lg[(tok + 8) * (NCTA / S) * 4 + j] = l1;
				}
			}
		}
		if constexpr ((FL & 65536) != 0 && MT == 32) {
		 if (store) {
			const u32 tb = sb + OEP + 16384 + 8192 + hh * 2048;
#pragma unroll
			for (int jj = 0; jj < 2; ++jj)
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					const int tok = 8 * jj + 2 * t + (e & 1), row = 16 * wq + gq + 8 * (e >> 1);
					const u32 bv = pack_bf2(v[jj][e], 0.f) & 0xFFFFu;
					asm volatile("st.shared.u16 [%0], %1;" :: "r"(tb + (tok * 64 + row) * 2), "h"((u16)bv) : "memory");
				}
			bar_named(5 + hh, 128);
			const int ct = tid & 127, tk = ct >> 3, r8 = (ct & 7) * 8;
			const uint4 o = lds128(tb + (tk * 64 + r8) * 2);
			if (16 * hh + tk < M && !(FL & 16384))
				asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(outp + (size_t)(16 * hh + tk) * NOUT + rb * 64 + r8),
										 "r"(o.x), "r"(o.y), "r"(o.z), "r"(o.w) : "memory");
		 }
		} else if (store) {
			const bool odd = (gq & 1) != 0;
#pragma unroll
			for (int jj = 0; jj < HJ; ++jj) {
				const int tok = 8 * (HJ * hh + jj) + 2 * t + (odd ? 1 : 0), row = 16 * wq + gq - (odd ? 1 : 0);
				const float r0 = __shfl_xor_sync(0xffffffffu, odd ? v[jj][0] : v[jj][1], 4);
				const float r1 = __shfl_xor_sync(0xffffffffu, odd ? v[jj][2] : v[jj][3], 4);
				const u32 w0 = odd ? pack_bf2(r0, v[jj][1]) : pack_bf2(v[jj][0], r0);
				const u32 w1 = odd ? pack_bf2(r1, v[jj][3]) : pack_bf2(v[jj][2], r1);
				if (tok < M && !(FL & 16384)) {
					u16* dst = outp + (size_t)tok * NOUT + rb * 64 + row;
					asm volatile("st.global.b32 [%0], %1;" :: "l"(dst), "r"(w0) : "memory");
					asm volatile("st.global.b32 [%0], %1;" :: "l"(dst + 8), "r"(w1) : "memory");
				}
			}
		}
		return;
	}
	if constexpr (MT == 32) {
	bar_named(1, NWG * 128);
	{
		float* pp = reinterpret_cast<float*>(gb + g * PLB);
#pragma unroll
		for (int j = 0; j < 4; ++j)
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const int row = 16 * wq + gq + 8 * (e >> 1), tok = 8 * j + 2 * t + (e & 1);
				pp[tok * RS + row] = acc[4 * j + e];
			}
	}
	bar_named(1, NWG * 128);
	if (tid < 256) {
		const int tok = tid >> 3, r8 = (tid & 7) * 8;
		float v[8];
		{
			const float4 a0 = lds128f(sb + (tok * RS + r8) * 4), a1 = lds128f(sb + (tok * RS + r8 + 4) * 4);
			v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w; v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
		}
#pragma unroll
		for (int q = 1; q < NWG; ++q) {
			const float4 a0 = lds128f(sb + q * PLB + (tok * RS + r8) * 4), a1 = lds128f(sb + q * PLB + (tok * RS + r8 + 4) * 4);
			v[0] += a0.x; v[1] += a0.y; v[2] += a0.z; v[3] += a0.w; v[4] += a1.x; v[5] += a1.y; v[6] += a1.z; v[7] += a1.w;
		}
		if (tok < M && !(FL & 16384))
			asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(outp + (size_t)tok * NOUT + rb * 64 + r8),
									 "r"(pack_bf2(v[0] * sc, v[1] * sc)), "r"(pack_bf2(v[2] * sc, v[3] * sc)), "r"(pack_bf2(v[4] * sc, v[5] * sc)),
									 "r"(pack_bf2(v[6] * sc, v[7] * sc)) : "memory");
	}
	}
}
"""
dlbf__w11_FAKE = 120
dlbf__w11_NK = {"pooler": (4096, 8192), "unpooler": (8192, 4096)}
dlbf__w11_CFG = {("unpooler", 32): (4, 2, 6, 1, 1, 0, 8320), ("unpooler", 16): (4, 2, 6, 1, 1, 0, 8320), ("pooler", 32): (4, 2, 6, 1, 2, 0, 8320, 1), ("pooler", 16): (4, 2, 6, 1, 2, 0, 8320, 1)}
dlbf__w11__TM = {}
dlbf__w11_C64 = {}
dlbf__w11_NPW = {'unpooler': 1, 'pooler': 2}


def dlbf__w11_compress(w):
	u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	sg, e, mt = u >> 15, (u >> 7) & 0xFF, u & 0x7F
	elo = _f12_window(e, 8)
	zero = (u & 0x7FFF) == 0
	ef = e - elo + dlbf__w11_FAKE
	if bool((~zero & ((ef < 1) | (ef > 254))).any()):
		raise ValueError("a weight outside the exact fake-BF16 range")
	fake = torch.where(zero, sg << 15, (sg << 15) | (ef.clamp(0, 255) << 7) | mt)
	c = e - elo
	return {"fake": fake, "esc": (c < 0) | (c > 7) | zero, "elo": elo}


def dlbf__w11_code32(s, h):
	sh = s.to(torch.int64).view(*s.shape[:-1], 8, 4)
	hh = h.to(torch.int64).view(*h.shape[:-1], 8, 4)
	W = [torch.zeros(s.shape[:-1], dtype=torch.int64, device=s.device) for _ in range(3)]
	for b in range(4):
		nb = (b + 1) % 4
		W[0] |= (sh[..., 0, b] << 7 | hh[..., 0, b] | hh[..., 1, b] << 3) << (8 * b)
		W[0] |= (sh[..., 1, b] << 2 | sh[..., 6, b] << 5 | sh[..., 7, b] << 6) << (8 * nb)
		W[1] |= (sh[..., 2, b] << 7 | hh[..., 2, b] | hh[..., 3, b] << 3 | hh[..., 6, b] << 5) << (8 * b)
		W[1] |= (sh[..., 3, b] << 2) << (8 * nb)
		W[2] |= (sh[..., 4, b] << 7 | hh[..., 4, b] | hh[..., 5, b] << 3 | hh[..., 7, b] << 5) << (8 * b)
		W[2] |= (sh[..., 5, b] << 2) << (8 * nb)
	return torch.stack(W, -1)


def dlbf__w11_split(t, S, NC0, NC1):
	parts = [t[:, :NC0]] + [t[:, NC0 + (r - 1) * NC1: NC0 + r * NC1] for r in range(1, S)]
	out = torch.zeros((t.shape[0], S, NC0) + tuple(t.shape[2:]), dtype=t.dtype, device=t.device)
	for r, q in enumerate(parts):
		out[:, r, : q.shape[1]] = q
	return out.reshape((t.shape[0] * S, NC0) + tuple(t.shape[2:]))


def dlbf__w11_rpack(router, S, SC, NST0, NST1):
	# router hi / lo BF16 rows of each 64-row block (n = 2 j + h: router row 4 rb + j), per (stage, CTA) SC 1 KB chunk
	# tiles [8 n][64 k] with the 128B swizzle (16-B granule g of row n at g ^ n)
	w = router.float()
	hi = w.to(torch.bfloat16)
	lo = (w - hi.float()).to(torch.bfloat16)
	RB = w.shape[0] // 4
	t = torch.stack([hi, lo], 1).reshape(RB, 8, w.shape[1] // 64, 8, 8).permute(0, 2, 1, 3, 4)
	i = torch.arange(8, device=w.device)
	t = t[:, :, i[:, None], i[:, None] ^ i[None, :]].reshape(RB, w.shape[1] // 64, 512)
	t = dlbf__w11_split(t.contiguous(), S, NST0 * SC, NST1 * SC).reshape(RB * S, NST0, SC * 512)
	return t.permute(1, 0, 2).contiguous().view(torch.uint8), (hi.double() + lo.double())


def dlbf__w11_pack(f, S, SC, NST0, NST1, wmaj):
	# W blob: per (CTA, chunk, warp) 1408 B (lo words 0-3, lo words 4-7, code words 0-1, code word 2), A-fragment order;
	# per-CTA table: u32 header per (chunk, warp) = first record | count << 16, then the u16 patch records
	fake = f["fake"]
	N, K = fake.shape
	RB, KS = N // 64, K // 16
	NCHT = KS // 4
	NCH, NC1 = NST0 * SC, NST1 * SC

	def frag(t):
		v = t.view(RB, 4, 2, 8, KS, 2, 4, 2)
		v = v.permute(0, 4, 1, 3, 6, 5, 2, 7).reshape(RB, NCHT, 4, 4, 32, 8)
		return v.permute(0, 1, 3, 4, 2, 5).reshape(RB, NCHT, 4, 32, 32)
	fz = frag(fake).to(torch.int64)
	lo = (fz & 0xFF).view(RB, NCHT, 4, 32, 8, 4)
	L = (lo[..., 0] | (lo[..., 1] << 8) | (lo[..., 2] << 16) | (lo[..., 3] << 24))
	del lo
	code = dlbf__w11_code32(fz >> 15, (fz >> 8) & 3)
	p5 = (fz >> 10) & 0x1F
	needs = p5 != 0x0F
	del fz
	img = torch.cat([L[..., 0:4].reshape(RB, NCHT, 4, 128), L[..., 4:8].reshape(RB, NCHT, 4, 128),
					 code[..., 0:2].reshape(RB, NCHT, 4, 64), code[..., 2:3].reshape(RB, NCHT, 4, 32)], -1)
	del L, code
	img = dlbf__w11_split(img.contiguous(), S, NCH, NC1).reshape(RB * S, NST0, SC, 4, 352)
	if wmaj == 0:
		img = img.permute(1, 0, 2, 3, 4)
	words = img.contiguous().reshape(-1)
	del img
	blob = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous().view(torch.uint8)
	del words
	g_ = torch.arange(32, device=fake.device) // 4
	b_ = torch.arange(32, device=fake.device) % 4
	lane_ = torch.arange(32, device=fake.device)
	addr = (g_[None, :] // 4) * 512 + lane_[:, None] * 16 + (g_[None, :] % 4) * 4 + b_[None, :]
	recw = addr[None, None, None] | (p5 << 10)
	needs = dlbf__w11_split(needs.contiguous(), S, NCH, NC1)
	recw = dlbf__w11_split(recw.contiguous(), S, NCH, NC1)
	ncta = RB * S
	cnt = needs.view(ncta, NCH * 4, 1024).sum(-1)
	if int(cnt.max()) > 64:
		raise ValueError(f"{int(cnt.max())} records in one warp-item (cap 64)")
	dlbf__w11_C64[(N, K, S)] = int(cnt.max()) > 32
	nmax = int(cnt.sum(1).max())
	first = torch.zeros_like(cnt)
	first[:, 1:] = torch.cumsum(cnt, 1)[:, :-1]
	hdr = first | (cnt << 16)
	EW = (NCH * 16 + 2 * nmax + 15) // 16 * 16
	tab = torch.zeros((ncta, EW // 2), dtype=torch.int64, device=fake.device)
	tab[:, : NCH * 8] = torch.stack([hdr & 0xFFFF, hdr >> 16], -1).view(ncta, NCH * 8)
	nz = needs.view(ncta, -1)
	rv = recw.view(ncta, -1)
	for c in range(ncta):
		r = rv[c][nz[c]]
		tab[c, NCH * 8: NCH * 8 + len(r)] = r
	tab = torch.where(tab >= 2 ** 15, tab - 2 ** 16, tab).to(torch.int16).contiguous().view(torch.uint8)
	return blob, tab.contiguous(), EW, 0, nmax


class dlbf__w11_Module(_Nvrtc):
	def __init__(self, src):
		super().__init__(src, "w11.cu")

	def launch(self, f, grid, block, smem, args):
		self.run(f, grid, block, smem, args, pdl=True)


def dlbf__w11_smem(cfg, NST, EW, mt=32, rt=False):
	NWG, SC, NS, XLAG, S, WMAJ = cfg[:6]
	ept = S > 1 or (len(cfg) > 6 and cfg[6] & 8192) or mt == 16
	xt = cfg[8] if len(cfg) > 8 else 0
	wsb = (SC * 5632 + 1023) // 1024 * 1024
	obar = NS * (wsb + SC * mt * 128 + rt * SC * 1024) + EW + (S - 1) * 2 * 128 * (mt // 16) * 8 + (28672 if ept else 0) + rt * (S - 1) * 512
	obar = (obar + 1023) // 1024 * 1024 + NWG * 4 * 2048 + xt * SC * mt * 128
	return 1024 + obar + 8 * (3 * NS + 3) + 16


def dlbf__w11_stages(cfg, k):
	NWG, SC, NS, XLAG, S, WMAJ = cfg[:6]
	nstt = k // 64 // SC
	if S == 1:
		return nstt, nstt
	sk = cfg[7] if len(cfg) > 7 else 1
	nst1 = (nstt - sk) // S
	return nstt - (S - 1) * nst1, nst1


def dlbf__w11_kernel_src(kn, cfg, layer, m, blob, eblob, EW, HB, scb, ra=0):
	NWG, SC, NS, XLAG, S, WMAJ = cfg[:6]
	fl = cfg[6] if len(cfg) > 6 else 0
	mt = 16 if m <= 16 else 32
	if mt == 16:
		fl |= 8192
	xt = cfg[8] if len(cfg) > 8 else 0
	xtp = cfg[9] if len(cfg) > 9 else 0
	n, k = dlbf__w11_NK[layer]
	NST0, NST1 = dlbf__w11_stages(cfg, k)
	cl = f"__cluster_dims__({S}, 1, 1) " if S > 1 else ""
	nthr = NWG * 128 + (64 if fl & 4096 else 32)
	return (f'extern "C" __global__ void {cl}__launch_bounds__({nthr}, 1) {kn}(const __grid_constant__ P p) '
			f'{{ w11_body<{NWG}, {SC}, {NS}, {NST0}, {NST1}, {XLAG}, {S}, {WMAJ}, {(n // 64) * S}, {blob}ull, {eblob}ull, {EW}, {HB}, '
			f'{scb}u, {n}, {m}, 0, {fl}, {mt}, {xt}, {xtp}' + f', {ra}ull, {dlbf__w11_NPW[layer]}' + ('', ', true')[bool(dlbf__w11_C64.get((n, k, S)))]  + '>(p); }\n')


def dlbf__w11_prepare(weights):
	st = {"ent": {}, "trc": torch.zeros(16, dtype=torch.int64, device="cuda")}
	try:
		src, packs = dlbf__w11_SRC, {}
		for (layer, m), cfg in dlbf__w11_CFG.items():
			try:
				NWG, SC, NS, XLAG, S, WMAJ = cfg[:6]
				n, k = dlbf__w11_NK[layer]
				w = weights[layer]
				if tuple(w.shape) != (n, k) or w.dtype != torch.bfloat16 or (k // 64) % SC:
					continue
				NST0, NST1 = dlbf__w11_stages(cfg, k)
				key = (layer, S, SC, WMAJ, NST0, NST1)
				if key not in packs:
					f = dlbf__w11_compress(w)
					blob, eb, EW, HB, nmax = dlbf__w11_pack(f, S, SC, NST0, NST1, WMAJ)
					packs[key] = (blob, eb, EW, HB, struct.unpack("<I", struct.pack("<f", 2.0 ** (f["elo"] - dlbf__w11_FAKE)))[0])
					del f
				blob, eb, EW, HB, scb = packs[key]
				rt = layer == "pooler"
				if rt and ("r",) + key not in packs:
					packs[("r",) + key] = dlbf__w11_rpack(weights["router"], S, SC, NST0, NST1)
				rb_, pair = packs[("r",) + key] if rt else (None, None)
				mt = 16 if m <= 16 else 32
				smem = dlbf__w11_smem(cfg, NST0, EW, mt, rt)
				if smem > 232448:
					raise ValueError(f"smem {smem} B")
			except Exception as ex:
				print(f"[w11] {(layer, m)} not claimed: {type(ex).__name__}: {ex}", flush=True)
				continue
			kn = f"w11_{layer}_{m}"
			src += dlbf__w11_kernel_src(kn, cfg, layer, m, blob.data_ptr(), eb.data_ptr(), EW, HB, scb, rb_.data_ptr() if rt else 0)
			st["ent"][(layer, m)] = dict(kn=kn, smem=smem, n=n, k=k, SC=SC, MT=mt, grid=(n // 64) * S, rt=rt, pair=pair,
										 block=NWG * 128 + (64 if len(cfg) > 6 and cfg[6] & 4096 else 32), keep=(blob, eb, rb_))
		if not st["ent"]:
			return st
		st["mod"] = dlbf__w11_Module(src)
		for (layer, m), e in list(st["ent"].items()):
			e["f"] = st["mod"].func(e["kn"], e["smem"])
			g = torch.Generator(device="cuda").manual_seed(1234 + m)
			x = torch.randn((m, e["k"]), generator=g, device="cuda").to(torch.bfloat16)
			cf = {"m": m, "n": e["n"], "k": e["k"], "layer": layer}
			if e["rt"]:
				x[3] = 0
				x[3, 5] = 8.0
				run = lambda xx, cf_, st_: dlbf__w11_run_pr(xx, st_, m)[0]
				pooled, lg = dlbf__w11_run_pr(x, st, m)
				rl = x.double() @ e.pop("pair").t()
				e2 = float((lg.double() - rl).norm() / rl.norm())
				e3 = float((lg[3].double() - rl[3]).abs().max() / rl[3].abs().max())
				if not (e2 < 5e-5 and e3 < 1e-6):
					print(f"[w11] router self-test failed for {(layer, m)}: {e2:.2e} / {e3:.2e}", flush=True)
					del st["ent"][(layer, m)]
					continue
			else:
				run = dlbf__w11_run
			ref = x.float() @ weights[layer].float().T
			err = float((run(x, cf, st).float() - ref).norm() / ref.norm())
			cols = dlbf__w11_compress(weights[layer])["esc"].any(0).nonzero().flatten()[:m]
			bad = 0
			if len(cols):
				xo = torch.zeros((m, e["k"]), device="cuda", dtype=torch.bfloat16)
				xo[torch.arange(len(cols), device="cuda"), cols] = 1.0
				bad = int((run(xo, cf, st)[: len(cols)].float() != weights[layer][:, cols].T.float()).sum())
			if not (err < 5e-3 and bad == 0):
				print(f"[w11] self-test failed for {(layer, m)}: rel err {err:.3e}, one-hot mismatches {bad}", flush=True)
				del st["ent"][(layer, m)]
		torch.cuda.synchronize()
	except Exception as ex:
		print(f"[w11] prepare failed, base keeps every shape: {type(ex).__name__}: {ex}", flush=True)
		st["ent"] = {}
	return st


def dlbf__w11_run_pr(x, state, m):
	e = state["ent"].get(("pooler", m)) if state else None
	if e is None or x.dtype != torch.bfloat16 or x.shape != (m, e["k"]) or not x.is_contiguous() or x.data_ptr() % 16:
		return None
	out = torch.empty((m, e["n"]), dtype=torch.bfloat16, device=x.device)
	lg = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	state["mod"].launch(e["f"], e["grid"], e["block"], e["smem"], _xmap3(dlbf__w11__TM, x, m, e["k"], e["MT"], e["SC"]) +
						struct.pack("<QQQ", out.data_ptr(), state["trc"].data_ptr(), lg.data_ptr()))
	return out, lg


def dlbf__w11_run(x, config, state):
	m, layer = config["m"], config["layer"]
	e = state["ent"].get((layer, m))
	if (e is None or config["n"] != e["n"] or x.dtype != torch.bfloat16 or x.shape != (m, e["k"])
			or not x.is_contiguous() or x.data_ptr() % 16):
		return None
	out = torch.empty((m, e["n"]), dtype=torch.bfloat16, device=x.device)
	state["mod"].launch(e["f"], e["grid"], e["block"], e["smem"],
						_xmap3(dlbf__w11__TM, x, m, e["k"], e["MT"], e["SC"]) + struct.pack("<QQ", out.data_ptr(), state["trc"].data_ptr()))
	return out


def bfp_prepare(weights):
	st = {'b7': dlbf__b7_prepare(weights)}
	st['S5'] = dlbf__s5_prepare_sm5(weights)
	st['O3'] = dlbf__o3_prepare_o3(weights)
	st['E8'] = dlbf__e8_prepare_m8(weights)
	st['N'] = dlbf__ns_prepare_small(weights)
	st['N2'] = dlbf__n2_prepare_n2(weights)
	st['Q5'] = dlbf__q5_prepare_q5(weights)
	st['U3'] = dlbf__u3_prepare_u128(weights)
	st['Q2'] = _vg_prepare("g128q", dlbf__q2_G128Q_CFG, dlbf__q2_VG, weights, (128, 100, 128), ((3, 5, 8.0), (-1, -7, -16.0)))
	st['Q3'] = dlbf__q3_prepare_g256q(weights)
	st['P5'] = _bfp_selftested("pu5", dlbf__p5__prepare_impl, dlbf__p5_run_pu5, weights)
	st['H'] = _bfp_selftested("skh", dlbf__hh__prepare_impl, dlbf__hh_run_skh, weights)
	st['V2'] = _bfp_selftested("qkvb", dlbf__q8__prepare_impl, dlbf__q8_run_qkvb, weights)
	st['F'] = _bfp_selftested("sk11", dlbf__f1__prepare_impl, dlbf__f1_run_sk11, weights)
	st['R5'] = dlbf__r5_prepare_r5(weights)
	st['R4'] = dlbf__r4_prepare_rt4(weights)
	st['Y'] = dlbf__yr_prepare_rt3(weights)
	st['K'] = _vg_prepare("g256k", dlbf__kk_G256K_CFG, dlbf__kk_VG, weights, (256, 200), ((3, 5, 8.0),))
	st['O8'] = dlbf__o8_prepare_o8(weights)
	torch.cuda.synchronize()
	return st


def bfp_kernel_fn(data, state):
	x, cfg = data['x'], data['config']
	layer, m = cfg['layer'], cfg['m']
	if layer == 'unpooler' and m <= 8:
		_o = dlbf__s5_run_sm5(x, cfg, state['S5'])
		if _o is not None:
			return _o
	if layer == 'o' and m == 32:
		_o = dlbf__o3_run_o3(x, cfg, state['O3'])
		if _o is not None:
			return _o
	if layer == 'o' and m == 8:
		_o = dlbf__o8_run_o8(x, cfg, state['O8'])
		if _o is not None:
			return _o
	if layer == 'o' and m in (1, 8):
		_o = dlbf__ns_run_small(x, cfg, state['N'])
		if _o is not None:
			return _o
	if layer in ('qkv_gate', 'pooler') and m == 1:
		_o = dlbf__n2_run_n2(x, cfg, state['N2'])
		if _o is not None:
			return _o
	if layer == 'o' and 97 <= m <= 128:
		_o = dlbf__q5_run_q5(x, cfg, state['Q5'])
		if _o is not None:
			return _o
	if layer == 'unpooler' and 97 <= m <= 128:
		_o = dlbf__u3_run_u128(x, cfg, state['U3'])
		if _o is not None:
			return _o
	if layer in ('qkv_gate', 'o', 'pooler', 'unpooler') and 97 <= m <= 128:
		_o = _vg_run(x, cfg, state['Q2'], dlbf__q2_G128Q_M)
		if _o is not None:
			return _o
	if layer == 'qkv_gate' and 240 <= m <= 256:
		_o = dlbf__q3_run_g256q(x, cfg, state['Q3'])
		if _o is not None:
			return _o
	if layer == 'unpooler' and m in (32, 16) and 'W11' in state:
		_o = dlbf__w11_run(x, cfg, state['W11'])
		if _o is not None:
			return _o
	if layer in ('pooler', 'unpooler') and 9 <= m <= 32:
		_o = dlbf__p5_run_pu5(x, cfg, state['P5'])
		if _o is not None:
			return _o
	if layer == 'unpooler' and m == 32:
		_o = dlbf__hh_run_skh(x, cfg, state['H'])
		if _o is not None:
			return _o
	if layer == 'qkv_gate' and m in (8, 16):
		_o = dlbf__q8_run_qkvb(x, cfg, state['V2'])
		if _o is not None:
			return _o
	if (layer == 'qkv_gate' and m == 32) or (layer == 'o' and m in (16, 32)):
		_o = dlbf__f1_run_sk11(x, cfg, state['F'])
		if _o is not None:
			return _o
	if layer == 'router' and 97 <= m <= 128:
		_o = dlbf__r5_run_r5(x, cfg, state['R5'])
		if _o is not None:
			return _o
	if layer == 'router' and (97 <= m <= 128 or 193 <= m <= 256):
		_o = dlbf__r4_run_rt4(x, cfg, state['R4'])
		if _o is not None:
			return _o
	if layer == 'router':
		_o = dlbf__yr_run_rt3(x, cfg, state['Y'])
		if _o is not None:
			return _o
	if layer in ('o', 'pooler', 'unpooler') and (193 <= m <= 256 or (AUD_MID and 129 <= m <= 192)):
		_o = _vg_run(x, cfg, state['K'], dlbf__kk_G256K_M if m >= 193 else (129, 192))
		if _o is not None:
			return _o
	return dlbf__b7_kernel_fn(data, state['b7'])


def _bfp_prepare(weights, st):
	w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
	st["bfp"] = bfp_prepare(w5)
	st["dlc_prt"] = _dlc_prt_prepare(w5, st["bfp"]["P5"])


DLC_PRT_CAP = {16: 120}
DLC_PRT_ESC = {32: 184}


def _dlc_prt_prepare(weights, p5):
	out = {}
	try:
		w = weights["router"].float()
		hi = w.to(torch.bfloat16)
		lo = (w - hi.float()).to(torch.bfloat16)
		r4 = torch.stack([hi.view(128, 2, 8192), lo.view(128, 2, 8192)], 2).reshape(128, 4, 8192)
		pair = hi.double() + lo.double()
		src, ents = dlbf__p5_SRC, {}
		for m, cap, rte in [(m, c, 0) for m, c in DLC_PRT_CAP.items()] + [(m, c, 1) for m, c in DLC_PRT_ESC.items()]:
			e0 = p5.get("ent", {}).get(("pooler", m, ""))
			if e0 is None or not e0.get("ok"):
				continue
			cfg = list(e0["cfg"])
			R, NT, NWR, WSK, UPW, NACC = cfg[:6]
			cfg[6], cfg[7] = cap, cfg[7] | (1 << 24) | (rte << 23)
			g = dict(e0["g"])
			S, C, ups = g["nst"], e0["ncta"], g["ups"]
			if C != 128 or ups * 64 * S != 8192 or cfg[7] & (dlbf__p5_FLAG_ESC1 | 128) or g["ne"] < 1:
				continue
			rch = r4.view(C, 4, S, ups, 4, 2, 4, 2).permute(2, 0, 3, 1, 6, 4, 5, 7).contiguous().view(S, C, ups * 256)
			ws = torch.cat([e0["ws"].view(S, C, -1), rch.view(torch.uint8)], -1).contiguous().view(-1)
			g["wby"] += ups * 512
			nstage, sst = dlbf__p5__nstage(cfg, g)
			smem = dlbf__p5__smem(g, nstage, sst) + rte * g["ne"] * g["mt"] * 512
			nthr = g["nthr"] + 32 * (1 - rte)
			if smem > dlbf__p5_SMEM_LIMIT or dlbf__p5__xlag(cfg) >= nstage:
				continue
			kn = f"pu5rt_{m}"
			scb = struct.unpack("<I", struct.pack("<f", e0["scale"]))[0]
			src += (f'extern "C" __global__ void __launch_bounds__({nthr}, 1) {kn}(const __grid_constant__ P p) '
					f'{{ pk_body<{g["mt"]}, {g["tokr"]}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {NACC}, {S}, {ws.data_ptr()}ull, '
					f'{e0["es"]["buf"].data_ptr()}ull, {g["lc"]}, {dlbf__p5__xlag(cfg)}, {m}, 4096, {scb}u, {cfg[7] & ~dlbf__p5_F12}, 2>(p); }}\n')
			ents[m] = dict(ws=ws, es=e0["es"]["buf"], g=g, nthr=nthr, smem=smem, kn=kn, scale=e0["scale"])
		if not ents:
			return out
		mod = dlbf__p5__Module(src, "pu5rt.cu")
		gen = torch.Generator(device="cuda").manual_seed(11)
		for m, e in ents.items():
			e["mod"], e["f"] = mod, mod.func(e["kn"], e["smem"])
			mod.d.cuFuncSetAttribute(e["f"], mod.d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
			x = torch.randn((m, 8192), generator=gen, device="cuda").to(torch.bfloat16)
			x[3] = 0
			x[3, 5] = 8.0
			pooled, lg = _dlc_prt_run(x, e)
			torch.cuda.synchronize()
			ref = torch.nn.functional.linear(x, weights["pooler"]).float()
			e1 = float((pooled.float() - ref).norm() / ref.norm())
			rl = x.double() @ pair.t()
			e2 = float((lg.double() - rl).norm() / rl.norm())
			e3 = float((lg[3].double() - rl[3]).abs().max() / rl[3].abs().max())
			if e1 < 5e-3 and e2 < 5e-5 and e3 < 1e-6:
				out[m] = e
			else:
				print(f"[dlc prt] m={m} self-test failed: pooler {e1:.2e} router {e2:.2e} / {e3:.2e}", flush=True)
	except Exception as ex:
		print(f"[dlc prt] disabled: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
	torch.cuda.synchronize()
	return out


def _dlc_prt_run(x, e):
	m = x.shape[0]
	pooled = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
	logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	g = e["g"]
	tm = _xmap3(dlbf__p5__TM, x, m, 8192, g["tokr"], g["ups"])
	params = tm + struct.pack("<QQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(), pooled.data_ptr(), e["es"].data_ptr(),
							  logits.data_ptr(), e["scale"], m, 4096, 8192, 0, 0)
	e["mod"].launch(e["f"], 128, e["nthr"], e["smem"], params)
	return pooled, logits


_BFP_LAYER = {"qkv": "qkv_gate", "o": "o", "un": "unpooler", "pool": "pooler", "router": "router"}


def _bfp_gemm(st, name, x, m, n, k, trig=0):
	return bfp_kernel_fn({"x": x, "config": {"layer": _BFP_LAYER[name], "m": m, "n": n, "k": k, "trig": trig}}, st["bfp"])


SCRATCH_GUARD = 1 << 16
SCRATCH_SENTINEL = 0x5EADBEEF


@triton.jit
def _gemm_splitk(X, W, P, T, N, K, KSPLIT: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr,
				 BK: tl.constexpr, USE_PDL: tl.constexpr = False):
	pn = tl.program_id(0)
	ps = tl.program_id(1)
	pt = tl.program_id(2)
	rn = pn * BN + tl.arange(0, BN)
	rt = pt * BT + tl.arange(0, BT)
	rk = tl.arange(0, BK)
	kbase = ps * KSPLIT
	w_ptr = W + rn[:, None].to(tl.int64) * K + (kbase + rk)[None, :]
	x_ptr = X + rt[None, :] * K + (kbase + rk)[:, None]
	tmask = rt[None, :] < T
	acc = tl.zeros([BN, BT], dtype=tl.float32)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	for _k in range(0, KSPLIT, BK):
		w = tl.load(w_ptr)
		x = tl.load(x_ptr, mask=tmask, other=0.0)
		acc = tl.dot(w, x, acc)
		w_ptr += BK
		x_ptr += BK
	tl.store(P + ps * T * N + rt[None, :] * N + rn[:, None], acc, mask=tmask)


TUNED_T = (1, 2, 4, 8, 16, 32, 64, 128, 256)


AUD_MID = True


def _aud_mid(T):
	return AUD_MID and 129 <= T <= 192


def dense(x, w, T, state, name):
	N, K = w.shape
	if T in TUNED_T or _aud_mid(T):
		return _bfp_gemm(state, name, x, T, N, K).view(1, T, N), 1
	if T > 32:
		out = torch.mm(x, w.t(), out_dtype=torch.float32)
		return out.view(1, T, N), 1
	BN, BK = 64, 128
	BT = 16 if T <= 16 else 32
	tiles = (N // BN) * triton.cdiv(T, BT)
	S = 1
	while tiles * S * 2 <= 600 and K // (S * 2) >= 2 * BK:
		S *= 2
	P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
	grid = (N // BN, S, triton.cdiv(T, BT))
	_gemm_splitk[grid](x, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T),
					   launch_pdl=_pdl(T))
	return P, S


def prepare(weights):
	global _XE_MODULE
	if _XE_MODULE is None:
		_XE_MODULE = _XeMod()
	_dl_router_ext()
	_gl_mod()
	dev = weights["qkv_gate"].device
	st = {}
	st["qkv"] = weights["qkv_gate"].contiguous()
	st["o"] = weights["o"].contiguous()
	st["unpool"] = weights["unpooler"].contiguous()
	st["unpool_slice"] = weights["unpooler"][:1024].contiguous()
	for suffix, key in (("1", "attn_residual_gate"), ("2", "ffn_residual_gate")):
		gate = weights[key].float() / 0.3
		beta = torch.sigmoid(gate)
		st["beta" + suffix] = beta.contiguous()
		st["alpha" + suffix] = torch.sqrt(torch.clamp(torch.sigmoid(-gate) * (1.0 + beta), min=1e-3)).contiguous()
	st["g_preffn"] = weights["pre_ffn_norm"].contiguous()
	st["g_preexp"] = weights["pre_expert_norm"].contiguous()
	st["g_postffn"] = weights["post_ffn_norm"].contiguous()
	st["g_next"] = weights["next_pre_attn_norm"].contiguous()
	st["dlb_av"] = torch.zeros(4, dtype=torch.float32, device=dev)
	st["router_fp32"] = weights["router"].contiguous()
	st["bias"] = weights["router_bias"].float().contiguous()
	errs = []

	def _build(fn):
		try:
			fn()
		except Exception as ex:
			errs.append(ex)

	_moe_select_builds(weights)
	ths = [threading.Thread(target=_build, args=(f,))
		   for f in (_att7, *_MOE_BUILDS, _dl_build_xd, _dl_build_xb1, _dl_build_xg5, _dl_build_k80, _dl_build_bf, _dl_build_bf2)]
	for th in ths:
		th.start()
	for th in ths:
		th.join()
	if errs:
		raise errs[0]
	_moe_prepare(weights, st)
	_bfp_prepare(weights, st)
	_pr_fuse_prepare(weights, st)
	st["bfp"]["W11"] = dlbf__w11_prepare(weights)
	_dlg_f16_prepare(st)
	st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
	torch.cuda.synchronize()
	_attn_selftest(st)
	_check_guards()
	return st


_INV_FREQ_CACHE = {}


def _inv_freq(theta, device):
	key = (float(theta), str(device))
	t = _INV_FREQ_CACHE.get(key)
	if t is None:
		if theta:
			t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
		else:
			t = torch.zeros(32, device=device)
		_INV_FREQ_CACHE[key] = t.float().contiguous()
	return t


def _launch7(data, pdl):
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
	qkv = data["qkv"]
	device = qkv.device
	pairs = hkv // 2
	window = cfg["window"]
	page_table = data["page_table"]
	out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
	plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
	plan.update(_TUNED7.get((B, L, bool(window), pairs), {}))
	n_splits, flat, nc = plan["n_splits"], plan["flat"], plan["nc"]
	if flat:
		coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * _num_sms7(device))))
	else:
		coop = int(plan.get("coop", 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * _num_sms7(device))))
	w0 = (1024 if L == 1 else 1135) if (flat and (coop or L == 1)) else 1024
	tma = (coop << 1) | (w0 << 2) | (int(pdl) << 16)
	ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
	scratch, bar = _cluster_bufs7(1, L, device)
	scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	_att7().run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
				data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
				ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
				None, 0, 1, scratch, bar, tma)
	return out


def _supported7(cfg):
	P = cfg["page_size"]
	return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
			and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
			and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)


def _att_fits7(data, cfg):
	kc, vc = data["k_cache"], data["v_cache"]
	rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
	return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
			and data["page_table"].numel() < (1 << 31)
			and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
			and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)




class _K80Mod(_Nvrtc):
	def __init__(self):
		from cuda.bindings import nvrtc
		restrict = tuple(nvrtc.nvrtcVersion()[1:]) >= (12, 8)
		super().__init__(K80_SRC, "k80.cu", ["-default-device"] + (["-DXDV_RESTRICT=1"] if restrict else []))
		dev = torch.device("cuda")
		self.ws = torch.zeros(132 * 8 * 2 * 128 * 66, dtype=torch.float32, device=dev)
		self.cnt = torch.zeros(8 * 2048 + 8 * 1536 + 4 * 4 * 64 * 8704 + 4 * 64 * 1280 + 8 * 8 * 1088 + 64,
							   dtype=torch.int32, device=dev)
		self.xs = torch.full((132 * 128 * 72 + 1024,), -1, dtype=torch.int32, device=dev)
		self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
		self.occ = {}

	def clusters(self, name, smem, cl, nt=512):
		key = (name, smem, cl)
		if key not in self.occ:
			f = self.func(name, smem, True)
			n = max(0, self.max_clusters(f, (cl, 1), nt, smem, cl))
			if nt == 640:
				err, nr = self.d.cuFuncGetAttribute(self.d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
				if int(err) or int(nr) * 640 < 512 * 112 + 128 * 32:
					n = 0
			self.occ[key] = n
		return self.occ[key]


_K80 = None
_K80_8W, _K80_1F, _K80_PDL = True, True, True
_K80_SM_V6 = 1024 + 7 * 16384 + 2 * 2 * 2 * 4608 + 2 * 2 * 5 * 128 * 16 + 256 * 8 + 8 * 6 + 64
_K80_SM_R = {ns: 1024 + 9 * 16384 + 2 * 2 * 2 * 4608 + 2 * 2 * 5 * 128 * 16 + 256 * 8 + 16 * 8 + 4 * 64 * ((32 + ns - 1) // ns) + 64
			 for ns in (3, 4)}
_K80_SM_1F = 1024 + 4 * 3 * 16384 + 12288 + 2 * 16 * 64 * 2 + 4096 + 4096 + 1024 + 4 * 16 * 4 + 257 * 8 + 256 * 4 + 64 + 32 * 8


def _dl_build_k80():
	global _K80
	if _K80 is None:
		_K80 = _K80Mod()


def _k80_plan(cfg, pt_w, data):
	B = cfg["batch"]
	if (_K80 is None or _K80.nsm > 132 or cfg["page_size"] != 1
			or (cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]) != (16, 2, 64)):
		return None
	nsm = _K80.nsm
	if _K80_8W and cfg["q_len"] == 8 and 0 < cfg["window"] <= 2048 and cfg["rope_theta"] and 2 <= B <= 33:
		if _k80_at8ok(data):
			if B <= 16:
				if B * 6 <= 2 * nsm and _K80.clusters("attn_at8v_6_2", _K80_SM_V6, 6) >= B:
					return "attn_at8v_6_2", (B * 6, 1), _K80_SM_V6, 6, 6, 512
			else:
				for ns in ((4, 3) if B <= 30 else (3,)):
					nm, sm = "attn_at8r_%d" % ns, _K80_SM_R[ns]
					if _K80.clusters(nm, sm, ns, 640) >= B:
						return nm, (B * ns, 1), sm, ns, ns, 640
		return None
	if _K80_1F and cfg["q_len"] == 1 and not cfg["window"] and not cfg["rope_theta"] and 2 <= B <= 256:
		return ("attn_1_0_1_0g" if B <= 16 else "attn_1_0_1_0"), (min(nsm, (B * (pt_w + 1) + 255) // 256), 1), \
			_K80_SM_1F, 1, 1, 512
	return None


def _k80_at8ok(data):
	qkv, kc, pt = data["qkv"], data["k_cache"], data["page_table"]
	return (qkv.shape[-1] == 2304 and qkv.is_contiguous() and kc.stride(0) == 128 and kc.numel() < (1 << 31)
			and pt.dim() == 2 and pt.stride(1) == 1 and data["seq_lens"].is_contiguous()
			and data["cache_loc"].numel() == 8 * data["config"]["batch"])


def _k80_run(data, plan):
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	qkv, pt, kc = data["qkv"], data["page_table"], data["k_cache"]
	out = torch.empty((B, L, 1024), dtype=torch.bfloat16, device=qkv.device)
	name, grid, smem, cl, cpr, nt = plan
	ifc = (float(cfg["rope_theta"]), str(qkv.device)) in _INV_FREQ_CACHE
	args = struct.pack("13Q", qkv.data_ptr(), 0, data["cache_loc"].data_ptr(), data["seq_lens"].data_ptr(),
					   kc.data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
					   data["v_scale"].data_ptr(), pt.data_ptr(), out.data_ptr(), _K80.ws.data_ptr(),
					   _K80.cnt.data_ptr(), _inv_freq(cfg["rope_theta"], qkv.device).data_ptr())
	args += struct.pack("8q", B, pt.shape[1], 1, cfg["window"], 2, qkv.shape[-1], grid[0] if L == 1 else B * cpr, cpr)
	at8 = nt == 640 or name.startswith("attn_at8")
	args += struct.pack("fiii", cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, 131072 if L == 1 else 0 if at8 else 32768,
						1536 if L == 1 else 0, 0)
	args += struct.pack("qqiiqq", 0, kc.numel() // 128, 16, 0, 0, 0) + bytes(128) + struct.pack("Q", _K80.xs.data_ptr())
	_K80.run(name, grid, nt, smem, args, ex=True, cluster=cl, pdl=(at8) and ifc or (L == 1 and _K80_PDL and _pdl(B)))
	return out


K80_SRC = r"""
#define WS_PTP 10
#define WS_PTL 4
#define WS_PTF 5
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define HD 64
#define NEG_INF __int_as_float(0xff800000)
struct Params {
	const u16* qkv; const long long* positions; const long long* cache_loc; const int* seq_lens;
	unsigned char* k_cache; unsigned char* v_cache; const float* k_scale; const float* v_scale;
	const int* page_table; u16* out; float* ws; int* counters; const float* inv_freq;
	long long B, max_pages, page_size, window, hkv, qkv_stride, G, cpr;
	float sm_scale_log2; int comb_bytes; int ovh; int pad_;
	long long chunk;
	long long cache_rows;
	int hq; int spec;
	long long glo, gn1;
	int gpos[16], gnp[16];
	float* xs;
};
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
	u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ int atom_add_acqrel(int* p, int v) {
	int old; asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_cp_arrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {
	asm volatile("{\n.reg .pred P1;\nW8_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra W8_DONE;\n"
							 "bra W8_WAIT;\nW8_DONE:\n}\n" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
template <int ACC> __device__ __forceinline__ void wg_n32(float (&d)[16], const u32 (&a)[4], u64 desc) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int ACC> __device__ __forceinline__ void wg_n72(float (&d)[36], const u32 (&a)[4], u64 desc) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
#define WG_VTB 2304
template <int NB> struct WGT {
	static constexpr int TT = 32 * NB, VOFF = TT * 128, STAGE = 2 * TT * 128, VTBUF = NB * WG_VTB;
};
struct WGS {
	float o[36]; float m[2];
	float ng[2];
};
struct WGC { u64 kd; u64 vd; u32 ldsm; u32 stsm; };
template <int NB>
__device__ __forceinline__ void wg_setup(WGS& w, WGC& c, u32 rb, u32 vb, int h, int wgw, int lane) {
#pragma unroll
	for (int i = 0; i < 36; ++i) w.o[i] = 0.f;
	w.m[0] = w.m[1] = NEG_INF;
	w.ng[0] = w.ng[1] = 8.f;
	const int k = lane >> 3, r = lane & 7;
	c.kd = gdesc(rb + h * 64, 16, 1024, 1);
	c.vd = gdesc(vb, 128, 256, 0);
	c.ldsm = rb + WGT<NB>::VOFF + (8 * k + r) * 128 + (((h * 4 + wgw) ^ r) << 4);
	c.stsm = vb + (2 * wgw + (k & 1)) * 256 + (k >> 1) * 128 + r * 16;
}
template <int NB>
__device__ __forceinline__ void wg_ones(unsigned char* vt, int tw) {
	for (int i = tw; i < 2 * NB * 16; i += 128) {
		const int blk = i >> 4, part = i & 15;
		*(uint4*)(vt + blk * WG_VTB + 2048 + part * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	}
}
typedef u32 QAT[2][4];
#define W9H_REF 1144.f
__device__ __forceinline__ u32 wh_cvt(float hi, float lo) { u32 d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ u32 wh_max(u32 a, u32 b) { u32 d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 wh_fma(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ float wh_lo(u32 h) {
	float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t0;\n}" : "=f"(f) : "r"(h)); return f;
}
__device__ __forceinline__ float wh_hi(u32 h) {
	float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t1;\n}" : "=f"(f) : "r"(h)); return f;
}
template <int ACC> __device__ __forceinline__ void wgh_n64(u32 (&d)[16], const u32 (&a)[4], u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
							 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
								 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(ACC));
}
__device__ __forceinline__ void wg_finish(WGS& w) {
}
#define WD_TAU 0.75f
struct NoOp { __device__ __forceinline__ void operator()() const {} };
__device__ __forceinline__ void reg_fence4(float (&r)[4]) {
#pragma unroll
	for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int ACC> __device__ __forceinline__ void wg_ss8(float (&d)[4], u64 a, u64 b) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(a), "l"(b));
}
template <int ACC> __device__ __forceinline__ void wg_rs8(float (&d)[4], const u32 (&a)[4], u64 b) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void sts16(u32 addr, u32 v) { asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(addr), "h"((u16)v) : "memory"); }
__device__ __forceinline__ void sts64(u32 addr, u32 a, u32 b) { asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(addr), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ bool bar_or(int id, int n, bool v) {
	u32 r;
	asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, %2, %3, p;\nselp.u32 %0, 1, 0, q;\n}\n"
							 : "=r"(r) : "r"((u32)v), "r"(id), "r"(n) : "memory");
	return r != 0;
}
struct DS { float o[2][4]; float l[2][2]; float m[2][2]; };
__device__ __forceinline__ void dec_init(DS& s) {
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int i = 0; i < 4; ++i) s.o[h][i] = 0.f;
		s.l[h][0] = s.l[h][1] = 0.f;
		s.m[h][0] = s.m[h][1] = NEG_INF;
	}
}
struct DTim { long long t[6]; long long last; };
#define DTS(k) do { if (TIM) { const long long c_ = clock64(); tm->t[k] += c_ - tm->last; tm->last = c_; } } while (0)
template <bool DBG, bool TIM = false, class F = NoOp>
__device__ __forceinline__ void dec_tile(DS& s, u32 st, u32 vofs, u64 qd, u32 pt, float* xl, int wl, int g, int q, int lane,
																				 int barid, bool need_mask, int nvalid, float sc,
																				 float* dbgS = nullptr, unsigned char* dbgP = nullptr, float* dbgM = nullptr,
																				 DTim* tm = nullptr, F after_vote = F()) {
	DTS(0);
	float sa[2][4];
	const u64 kd = gdesc(st, 16, 1024, 1);
	wg_fence();
	wg_ss8<0>(sa[0], kd, qd);
	wg_ss8<1>(sa[0], kd + 2, qd + 16);
	wg_ss8<0>(sa[1], kd + 4, qd + 32);
	wg_ss8<1>(sa[1], kd + 6, qd + 48);
	wg_commit();
	u32 va[2][2][4];
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int ks = 0; ks < 2; ++ks) {
			u32 x0, x1, x2, x3;
			ldsm4t(st + vofs + (32 * ks + lane) * 128 + (((4 * h + wl) ^ (lane & 7)) << 4), x0, x1, x2, x3);
			va[h][ks][0] = prmt(x0, x1, 0x6240); va[h][ks][1] = prmt(x0, x1, 0x7351);
			va[h][ks][2] = prmt(x2, x3, 0x6240); va[h][ks][3] = prmt(x2, x3, 0x7351);
		}
	DTS(1);
	wg_wait<0>();
	reg_fence4(sa[0]); reg_fence4(sa[1]);
	DTS(2);
	const int t1 = 16 * wl + g, t2 = t1 + 8;
	if (DBG) {
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int i = 0; i < 4; ++i) dbgS[(h * 64 + (i < 2 ? t1 : t2)) * 8 + 2 * q + (i & 1)] = sa[h][i];
	}
	if (need_mask) {
		if (t1 >= nvalid) { sa[0][0] = sa[0][1] = sa[1][0] = sa[1][1] = NEG_INF; }
		if (t2 >= nvalid) { sa[0][2] = sa[0][3] = sa[1][2] = sa[1][3] = NEG_INF; }
	}
	float mx[2][2], neg[2][2];
	bool ex = false;
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			mx[h][e] = fmaxf(sa[h][e], sa[h][e + 2]);
			ex |= fmaf(mx[h][e], sc, -s.m[h][e]) > WD_TAU;
			neg[h][e] = 8.f - (s.m[h][e] == NEG_INF ? 0.f : s.m[h][e]);
		}
	float ps[2][2];
	auto make_p = [&]() {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const float p0 = ex2(fmaf(sa[h][0], sc, neg[h][0])), p1 = ex2(fmaf(sa[h][1], sc, neg[h][1]));
			const float p2 = ex2(fmaf(sa[h][2], sc, neg[h][0])), p3 = ex2(fmaf(sa[h][3], sc, neg[h][1]));
			ps[h][0] = p0 + p2; ps[h][1] = p1 + p3;
			const u32 base = pt + h * 512 + wl * 128 + 2 * q * 16 + 2 * g;
			sts16(base, e4m3x2(p0, p2));
			sts16(base + 16, e4m3x2(p1, p3));
		}
	};
	make_p();
	fence_async();
	DTS(3);
	const bool any = bar_or(barid, 128, ex);
	after_vote();
	if (any) {
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				float v = mx[h][e];
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
				mx[h][e] = v;
			}
		if (g == 0) {
			*(float4*)(xl + wl * 16 + 4 * q) = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
		}
		bar_sync(barid, 128);
		float4 tm = *(const float4*)(xl + 4 * q);
#pragma unroll
		for (int w2 = 1; w2 < 4; ++w2) {
			const float4 x = *(const float4*)(xl + w2 * 16 + 4 * q);
			tm.x = fmaxf(tm.x, x.x); tm.y = fmaxf(tm.y, x.y); tm.z = fmaxf(tm.z, x.z); tm.w = fmaxf(tm.w, x.w);
		}
		const float tmv[2][2] = {{tm.x, tm.y}, {tm.z, tm.w}};
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const float mnew = fmaxf(s.m[h][e], tmv[h][e] * sc);
				const float ms = mnew == NEG_INF ? 0.f : mnew;
				const float alpha = ex2(s.m[h][e] - ms);
				s.m[h][e] = mnew;
				neg[h][e] = 8.f - ms;
				s.o[h][e] *= alpha; s.o[h][e + 2] *= alpha; s.l[h][e] *= alpha;
			}
		make_p();
		fence_async();
		bar_sync(barid, 128);
	}
#pragma unroll
	for (int h = 0; h < 2; ++h) { s.l[h][0] += ps[h][0]; s.l[h][1] += ps[h][1]; }
	DTS(4);
	if (DBG) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			if (wl == 0 && g == 0) { dbgM[h * 8 + 2 * q] = s.m[h][0]; dbgM[h * 8 + 2 * q + 1] = s.m[h][1]; }
		}
	}
	float t[2][4];
	const u64 pd = gdesc(pt, 128, 256, 0);
	wg_fence();
	wg_rs8<0>(t[0], va[0][0], pd);
	wg_rs8<1>(t[0], va[0][1], pd + 16);
	wg_rs8<0>(t[1], va[1][0], pd + 32);
	wg_rs8<1>(t[1], va[1][1], pd + 48);
	wg_commit();
	wg_wait<0>();
	reg_fence4(t[0]); reg_fence4(t[1]);
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int i = 0; i < 4; ++i) s.o[h][i] += t[h][i];
	DTS(5);
}
#define W9A_REF 64.f
#define W9A_OFF (8 * 2048 + 8 * 1536)
#define W9A_ACS 8704
#define W9A_BMAX 64
#define W9A_HMAX 4
#define W9D 1
#define W9D_OFF (W9A_OFF + 4 * W9A_HMAX * W9A_BMAX * W9A_ACS)
#define W9E_NC 4
#define W9E_PB 1
static_assert(!W9E_PB || W9E_NC <= 4, "W9E_PB: <= 4 shards (2 parities x 4 x 1088 per head pair)");
#define W9D_ACS 1280
__device__ __forceinline__ void w9_red4(float* a, float4 v) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void w9_red1(float* a, float v) {
	asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(v) : "memory");
}
#define WS_PTPK 1
template <int M>
__device__ __forceinline__ void ws_ptp(const Params& p, u32 a = 0, u32 b = 1, u32 den = 1) {
	const int tid = threadIdx.x;
	if (M == 0 || tid < 32) return;
	const unsigned long long a0 = (unsigned long long)p.page_table;
	const unsigned long long base = a0 & ~127ull;
	const unsigned long long end = a0 + (unsigned long long)p.B * (unsigned long long)p.max_pages * 4ull;
	const u32 nline = (u32)((end - base + 127ull) >> 7);
	const u32 N = gridDim.x * gridDim.y, k = blockIdx.x * gridDim.y + blockIdx.y;
	const u32 per = (nline + N - 1) / N;
	const u32 k0 = min(k * per, nline), k1 = min(k0 + per, nline);
	const u32 l0 = k0 + (k1 - k0) * a / den, l1 = k0 + (k1 - k0) * b / den;
	if (M == 1) {
#pragma unroll 1
		for (u32 l = l0 + (u32)(tid - 32); l < l1; l += blockDim.x - 32)
			asm volatile("prefetch.global.L2 [%0];" :: "l"(base + ((unsigned long long)l << 7)));
	} else if (M == 2 && tid < 32 + WS_PTL) {
		const u32 ln = (u32)(tid - 32), n = l1 - l0;
		const u32 s0 = l0 + n * ln / WS_PTL, s1 = l0 + n * (ln + 1) / WS_PTL;
		const unsigned long long sa = base + ((unsigned long long)s0 << 7);
		unsigned long long se = base + ((unsigned long long)s1 << 7);
		const unsigned long long endr = (end + 15ull) & ~15ull;
		if (se > endr) se = endr;
		if (se > sa) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(sa), "r"((u32)(se - sa)) : "memory");
	}
}
__device__ __forceinline__ u32 wb_h2(float lo, float hi) {
	u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float2 wb_f2(u32 x) {
	float2 v;
	asm("{\n .reg .f16 a, b;\n mov.b32 {a, b}, %2;\n cvt.f32.f16 %0, a;\n cvt.f32.f16 %1, b;\n}\n" : "=f"(v.x), "=f"(v.y) : "r"(x));
	return v;
}
__device__ __forceinline__ float4 wb_f4(uint2 x) { const float2 a = wb_f2(x.x), b = wb_f2(x.y); return make_float4(a.x, a.y, b.x, b.y); }
#define DT 64
#define DSTG 16384
#define DNEWT 12288
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ u32 bf16x2(float lo, float hi) {
	u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ int ldg_pred_s32(const int* a, bool pr, int dflt) {
	int v = dflt;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ float ldg_pred_f32(const float* a, bool pr) {
	float v = 0.f;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.f32 %0, [%1];\n}\n" : "+f"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldg_pred_u2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldc_pred_u2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ long long ldg_pred_s64(const long long* a, bool pr) {
	long long v = 0;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s64 %0, [%1];\n}\n" : "+l"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
template <bool ROPE>
__device__ __forceinline__ void ws8_qfrag(u32 (&qa)[2][4], const uint2 (&qx)[2][4], const float2* rtab, int wgw, int q) {
#pragma unroll
	for (int rh = 0; rh < 2; ++rh) {
		float f[16];
#pragma unroll
		for (int cg = 0; cg < 4; ++cg) {
			const uint2 x = qx[rh][cg];
			f[4 * cg] = bf2f(x.x & 0xffff); f[4 * cg + 1] = bf2f(x.x >> 16);
			f[4 * cg + 2] = bf2f(x.y & 0xffff); f[4 * cg + 3] = bf2f(x.y >> 16);
		}
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
		for (int e = 0; e < 16; ++e) f[e] *= rs;
		if (ROPE) {
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				const float2 t = rtab[(2 * wgw + rh) * 32 + 8 * (e >> 1) + 2 * q + (e & 1)];
				const float ev = f[2 * e], od = f[2 * e + 1];
				f[2 * e] = ev * t.x - od * t.y;
				f[2 * e + 1] = ev * t.y + od * t.x;
			}
		}
		u32 w[4];
#pragma unroll
		for (int e = 0; e < 4; ++e) w[e] = e4m3x4(f[4 * e], f[4 * e + 1], f[4 * e + 2], f[4 * e + 3]);
		qa[0][rh] = w[0]; qa[0][2 + rh] = w[1];
		qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
	}
}
__device__ __forceinline__ u64 w8_dadd(u64 d, u32 off) {
	u64 r;
	asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}" : "=l"(r) : "l"(d), "r"(off));
	return r;
}
__device__ __forceinline__ void w8h_n64_0(u32 (&d)[16], const u32 (&a)[4], u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
							 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
								 "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#define W8_HM 1
__device__ __forceinline__ u32 w8_hlt(u32 a, u32 b) { u32 d; asm("set.lt.u32.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 w8_hge(u32 a, u32 b) { u32 d; asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 w8_hadd(u32 a, u32 b) { u32 d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
#define XFE_PUB 1
#define XFE_RCK 1
#define XFE_PK 1
__device__ __forceinline__ long long wf_fdiv(long long a, long long d) {
	return (long long)((double)a / (double)d);
}
__device__ __forceinline__ void epilogue_store_f(const Params& p, int hq, int hp, int b, int r, int c4,
																								 float4 acc, float ls, float vsc, const u16* gsm, bool store) {
	const float inv = __fdividef(vsc, ls);
	const float a0 = acc.x * inv, a1 = acc.y * inv, a2 = acc.z * inv, a3 = acc.w * inv;
	float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
	for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
	if (!store) return;
	const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
	const uint2 gr = *(const uint2*)(gsm + r * HD + c4 * 4);
	const float y0 = __fdividef(a0 * rs, 1.f + __expf(-bf2f(gr.x & 0xffff))), y1 = __fdividef(a1 * rs, 1.f + __expf(-bf2f(gr.x >> 16)));
	const float y2 = __fdividef(a2 * rs, 1.f + __expf(-bf2f(gr.y & 0xffff))), y3 = __fdividef(a3 * rs, 1.f + __expf(-bf2f(gr.y >> 16)));
	uint2 ov;
	ov.x = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
	ov.y = (u32)f2bf(y2) | ((u32)f2bf(y3) << 16);
	*(uint2*)(p.out + (long long)b * (hq * HD) + (long long)(hp * 16 + r) * HD + c4 * 4) = ov;
}
#define XEL 1
#define XEL_WS 4000000LL
#define XEL_LSLOT (16 * (HD + 5))
__device__ __forceinline__ void xel_red2(float* a, float x, float y) {
	asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(a), "f"(x), "f"(y) : "memory");
}
#define W10_OFF 17000000LL
__device__ __forceinline__ uint4 ldq4(const void* a) {
	uint4 v;
	asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
	return v;
}
__device__ __forceinline__ uint2 ldq2(const void* a) {
	uint2 v;
	asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a));
	return v;
}
template <bool PAGE1, int DST, bool W10G = false>
__device__ __forceinline__ void run1f(const Params& p) {
	constexpr int L = 1, NWL = 4, NL = 4, R = 16, NW = 16;
	constexpr int TPW = DT / NWL;
	constexpr int SLOT = R * (HD + 2);
	constexpr int NPRO = DST;
	static_assert(NPRO == 3, "prologue row rotation written for 3 stages");
	extern __shared__ __align__(1024) unsigned char smem1[];
	const u32 sb0 = smem_u32(smem1);
	const u32 rb = (sb0 + 1023u) & ~1023u;
	unsigned char* ring = smem1 + (rb - sb0);
	unsigned char* newt = ring + NL * DST * DSTG;
	u16* gsm = (u16*)(newt + DNEWT);
	unsigned char* qtb = (unsigned char*)(gsm + 2 * R * HD);
	unsigned char* ptb = qtb + NL * 1024;
	float* xb = (float*)(ptb + NL * 1024);
	float* mM = xb + NL * 64;
	long long* pre = (long long*)(mM + NL * R);
	int* sq = (int*)(pre + 257);
	int* misc = sq + 256;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
	const int hp = blockIdx.y, c = blockIdx.x;
	const int B = (int)p.B, G = (int)p.G;
	const int rowbytes = (int)p.hkv * HD;
	const int hq = (int)((p.qkv_stride / HD - 2 * p.hkv) / 2);
	const int li = warp >> 2, wl = warp & 3, tl = tid & 127;
	const int qr = tl >> 3, qk = tl & 7;
	const int barid = 1 + li;
	const u32 qt = smem_u32(qtb) + li * 1024, pt = smem_u32(ptb) + li * 1024;
	float* xl = xb + li * 64;
	ws_ptp<(WS_PTP == 1 || WS_PTP == 2) ? WS_PTP : 0>(p);
	if (W10G && warp == 1) {
		long long t_ = p.G + p.ovh + p.max_pages + p.qkv_stride + p.hkv + p.comb_bytes + p.page_size + p.chunk + p.cache_rows
									 + (long long)__float_as_int(p.sm_scale_log2) + p.hq + (long long)p.counters + (long long)p.ws;
		if (lane == 0) t_ += __float_as_int(__ldg(p.k_scale)) + __float_as_int(__ldg(p.v_scale));
		if (t_ == -1234567890123LL) p.ws[W10_OFF - 1] = 0.f;
	}
	if (warp == 0) {
		long long run_ = 0;
#pragma unroll 1
		for (int b0 = 0; b0 < B; b0 += 32) {
			const int b = b0 + lane;
			long long u = 0;
			if (b < B) {
				const int s = __ldg(p.seq_lens + b);
				sq[b] = s;
				u = (long long)s + 1 + p.ovh;
			}
			long long x = u;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { long long y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
			if (b < B) pre[b] = run_ + x - u;
			run_ += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) pre[B] = run_;
	}
	__syncthreads();
	if ((WS_PTPK & 1) && (WS_PTP == 8 || WS_PTP == 9 || WS_PTP == 10) && warp == 1)
		ws_ptp<2>(p, WS_PTP == 9 ? 1 : 0, WS_PTP == 9 ? 2 : WS_PTP == 10 ? WS_PTF : 1, WS_PTP == 9 ? 3 : WS_PTP == 10 ? 8 : 1);
	const long long NU = pre[B];
	const long long c0 = wf_fdiv((long long)c * NU, G), c1 = wf_fdiv((long long)(c + 1) * NU, G);
	int b_begin = 0, b_end = B;
	if (c0 < c1) {
		int cnt_ = 0;
#pragma unroll 1
		for (int b0 = 1; b0 < B; b0 += 32) {
			const int bb = b0 + lane;
			cnt_ += __popc(__ballot_sync(0xffffffffu, bb < B && pre[bb] <= c0));
		}
		b_begin = cnt_;
	} else b_end = 0;
	const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
	const bool w9d = W9D && B <= W9A_BMAX && hp < W9A_HMAX;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	int partial_cnt = 0, first_seg = 1, nsegp = 0;
	int pb0 = -1, pb1 = -1, pg0 = 0, pg1 = 0;
	for (int b = b_begin; b < b_end; ++b) {
		if (pre[b] >= c1) break;
		const long long P0 = pre[b] + p.ovh;
		const int seq = sq[b];
		const long long NUb = (long long)seq + 1;
		const long long u0 = max(c0, P0) - P0, u1 = min(c1, P0 + NUb) - P0;
		if (u1 <= u0) { cp_wait_all(); continue; }
		const int pos0 = (int)u0;
		const int npast = (int)max(0LL, min(u1, (long long)seq) - u0);
		const int has_new = u1 == NUb;
		const int complete = (u0 == 0) && has_new;
		const int npast_s = npast;
		const int ntp = (npast_s + DT - 1) / DT;
		const int my_n = ntp > li ? (ntp - li + NL - 1) / NL : 0;
		const u32 lring = rb + li * DST * DSTG;
		const long long ptbase = (long long)b * p.max_pages;
		auto tdesc = [&](int j, int& pos) -> int {
			const int k = li + j * NL;
			pos = pos0 + k * DT;
			return j < my_n ? min(DT, npast_s - k * DT) : 0;
		};
		auto load_row = [&](int j) {
			int row = 0, pos = 0;
			const int nv = tdesc(j, pos);
			const int ub = wl * TPW + (lane % TPW);
			if (ub < nv) {
				const long long tpos = pos + ub;
				row = __ldg(p.page_table + ptbase + tpos);
			}
			return row;
		};
		const int part_ = lane & 15, isv_ = part_ >> 3, ch_ = part_ & 7, tl0 = lane >> 4;
		const unsigned char* gsrc = (isv_ ? p.v_cache : p.k_cache) + hp * 128 + ch_ * 16;
		u32 doff[4];
		u64 cpol = 0;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(cpol));
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			const int tk = wl * TPW + tl0 + 2 * j;
			doff[j] = isv_ * (DSTG / 2) + tk * 128 + ((ch_ ^ (tk & 7)) << 4);
		}
		auto issue_rows = [&](int j, int row) {
			int pos;
			const int nv = tdesc(j, pos);
			if (nv > 0) {
				const u32 sbase = lring + (j % DST) * DSTG;
				const int rem = nv - (wl * TPW + tl0);
				if (nv == DT) {
#pragma unroll
					for (int jj = 0; jj < TPW / 2; ++jj) {
						const int r = __shfl_sync(0xffffffffu, row, tl0 + 2 * jj);
						const u32 d_ = sbase + doff[jj & 3] + (jj >> 2) * 1024;
						const unsigned char* s_ = gsrc + (unsigned long long)(u32)r * (u32)rowbytes;
						asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(d_), "l"(s_), "l"(cpol) : "memory");
					}
				} else {
#pragma unroll
					for (int jj = 0; jj < TPW / 2; ++jj) {
						const int r = __shfl_sync(0xffffffffu, row, tl0 + 2 * jj);
						cp16(sbase + doff[jj & 3] + (jj >> 2) * 1024, gsrc + (long long)r * rowbytes, 2 * jj < rem ? 16 : 0);
					}
				}
			}
			cp_commit();
			if (nv > 0) {   }
		};
		int r0 = load_row(0), r1 = load_row(1), r2 = load_row(2);
		if ((WS_PTPK & 1) && (WS_PTP == 9 || WS_PTP == 10) && first_seg && warp == 1)
			ws_ptp<2>(p, WS_PTP == 9 ? 2 : WS_PTF, WS_PTP == 9 ? 3 : 8, WS_PTP == 9 ? 3 : 8);
		const uint4 qx = ldq4((p.qkv + (long long)b * p.qkv_stride + (long long)(hp * 16 + qr) * HD + qk * 8));
		uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
		long long crow = 0;
		const int ni = tid >> 5, nhh = (tid >> 4) & 1, nq4 = tid & 15;
		if (has_new && tid < L * 32) {
			const long long t = (long long)b * L + ni;
			const u16* row = p.qkv + t * p.qkv_stride;
			const int kvg = hp * 2 + nhh;
			kraw = ldq2((row + (long long)(hq + kvg) * HD + nq4 * 4));
			vraw = ldq2((row + (long long)(hq + p.hkv + kvg) * HD + nq4 * 4));
			crow = __ldg(p.cache_loc + t);
		}
		u16* gseg = gsm + (first_seg ? 0 : 1) * R * HD;
		if (tid < R * 8) {
			const int r = tid >> 3, q8 = tid & 7;
			cp16(smem_u32(gseg + r * HD + q8 * 8),
					 p.qkv + (long long)b * p.qkv_stride + (long long)(hq + 2 * p.hkv) * HD + (long long)(hp * 16 + r) * HD + q8 * 8, 16);
		}
#pragma unroll 1
		for (int s = 0; s < NPRO; ++s) { issue_rows(s, r0); r0 = r1; r1 = r2; }
		if (WS_PTP >= 5 && (WS_PTPK & 1) && first_seg) ws_ptp<WS_PTP >= 5 ? WS_PTP - 4 : 0>(p);
		if (has_new) {
			for (int i = tid; i < DNEWT / 16; i += blockDim.x) ((uint4*)newt)[i] = make_uint4(0, 0, 0, 0);
			__syncthreads();
			if (tid < L * 32) {
				const int kvg = hp * 2 + nhh;
				float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
				float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
				for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
				const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
				k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
				const float ik = 1.0f / ksc, iv = 1.0f / vsc;
				const u32 kq = e4m3x4(k0 * ik, k1 * ik, k2 * ik, k3 * ik);
				const u32 vq = e4m3x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
				*(u32*)(p.k_cache + crow * rowbytes + kvg * HD + nq4 * 4) = kq;
				*(u32*)(p.v_cache + crow * rowbytes + kvg * HD + nq4 * 4) = vq;
				const int ch = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
				*(u32*)(newt + ni * 128 + ((ch ^ (ni & 7)) << 4) + wi) = kq;
				*(u32*)(newt + 4096 + ni * 128 + ((ch ^ (ni & 7)) << 4) + wi) = vq;
			}
		}
		{
			float f[8] = {bf2f(qx.x & 0xffff), bf2f(qx.x >> 16), bf2f(qx.y & 0xffff), bf2f(qx.y >> 16),
										bf2f(qx.z & 0xffff), bf2f(qx.z >> 16), bf2f(qx.w & 0xffff), bf2f(qx.w >> 16)};
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) ss += f[e] * f[e];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
			for (int e = 0; e < 8; ++e) f[e] *= rs;
			sts64(qt + (qr >> 3) * 512 + (qk >> 1) * 128 + (qr & 7) * 16 + (qk & 1) * 8,
						e4m3x4(f[0], f[1], f[2], f[3]), e4m3x4(f[4], f[5], f[6], f[7]));
		}
		fence_async();
		DS ds;
		dec_init(ds);
		if (has_new) __syncthreads();
		const float sc = p.sm_scale_log2 * ksc;
		const u64 qd = gdesc(qt, 128, 256, 0);
		if (XFE_PK && tid == 0 && !complete && partial_cnt < 2) {
			const long long first_ = pre[b] + p.ovh;
			const int P_ = (int)(wf_fdiv(pre[b + 1] * G - 1, NU) - wf_fdiv((first_ + 1) * G - 1, NU)) + 1;
			const int rpc_ = w9d ? R : max(max(1, min(R, p.comb_bytes / (P_ * HD * 4))), (R + P_ - 1) / P_);
			misc[10 + partial_cnt] = P_;
			misc[12 + partial_cnt] = (R + rpc_ - 1) / rpc_;
		}
		if (XEL && w9d && !complete && tl == 0) {
			const long long fst = pre[b] + p.ovh;
			misc[li < 2 ? 8 + li : 12 + li] = (int)(wf_fdiv(pre[b + 1] * G - 1, NU) - wf_fdiv((fst + 1) * G - 1, NU)) + 1;
		}
		if (has_new && li == ntp % NL)
			dec_tile<false>(ds, smem_u32(newt), 4096u, qd, pt, xl, wl, g, tig, lane, barid, true, L, sc);
#pragma unroll 1
		for (int it = 0; ; ++it) {
			int tpos;
			const int nv = tdesc(it, tpos);
			if (nv <= 0) break;
			const int nrow = load_row(it + NPRO);
			cp_wait<NPRO - 1>();
			bar_sync(barid, 128);
			const u32 st = lring + (it % DST) * DSTG;
			dec_tile<false>(ds, st, (u32)(DSTG / 2), qd, pt, xl, wl, g, tig, lane, barid, nv < DT, nv, sc, nullptr, nullptr,
											nullptr, nullptr, [&]() {
												issue_rows(it + NPRO, nrow); });
		}
		if (XEL && w9d && !complete) {
			float* xac = (float*)(p.counters + W9D_OFF) + ((long long)hp * W9A_BMAX + b) * W9D_ACS;
			int* xcnt = p.counters + hp * 2048;
			bool o_ = false;
#pragma unroll
			for (int h = 0; h < 2; ++h)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const float m = ds.m[h][e];
					o_ |= m != NEG_INF && (m > W9A_REF + 40.f || m < W9A_REF - 90.f);
				}
			const bool oor = bar_or(barid, 128, o_);
			float* xls = p.ws + XEL_WS + ((((long long)hp * G + c) * 2 + (first_seg ? 0 : 1)) * 4 + li) * XEL_LSLOT;
#pragma unroll
			for (int h = 0; h < 2; ++h)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int r = h * 8 + 2 * tig + e;
					const float m = ds.m[h][e];
					float ls = ds.l[h][e];
					ls += __shfl_xor_sync(0xffffffffu, ls, 4);
					ls += __shfl_xor_sync(0xffffffffu, ls, 8);
					ls += __shfl_xor_sync(0xffffffffu, ls, 16);
					if (!oor) {
						if (m != NEG_INF) {
							const float fr = ex2(m - W9A_REF);
							xel_red2(xac + r * HD + 16 * wl + 2 * g, ds.o[h][e] * fr, ds.o[h][e + 2] * fr);
							if (g == 0) w9_red1(xac + R * HD + r, ls * fr);
						}
					} else {
						*(float2*)(xls + r * HD + 16 * wl + 2 * g) = make_float2(ds.o[h][e], ds.o[h][e + 2]);
						if (g == 0) { xls[R * HD + R + wl * R + r] = ls; if (wl == 0) xls[R * HD + r] = m; }
					}
				}
			if (oor && tl == 0) {
				const long long fst = pre[b] + p.ovh;
				const int cf = (int)wf_fdiv((fst + 1) * G - 1, NU), bit = (c - cf) * 4 + li;
				atomicOr((int*)(xac + R * HD + R + 4) + (bit >> 5), 1 << (bit & 31));
				atomicOr((int*)(xac + R * HD + R), 1);
			}
			bar_sync(barid, 128);
			int last = 0;
			if (tl == 0) {
				const int P_ = misc[li < 2 ? 8 + li : 12 + li];
				last = atom_add_acqrel(xcnt + b, 1) == 4 * P_ - 1;
			}
			if (bar_or(barid, 128, last)) {
				const int flag = __ldcg((const int*)(xac + R * HD + R));
				float4 av[2];
				float lv[2];
				uint2 gv[2];
#pragma unroll
				for (int k2 = 0; k2 < 2; ++k2) {
					const int item = tl + 128 * k2, r = item >> 4, c4 = item & 15;
					av[k2] = __ldcg((const float4*)(xac + r * HD + c4 * 4));
					lv[k2] = __ldcg(xac + R * HD + r);
					gv[k2] = __ldcg((const uint2*)(p.qkv + (long long)b * p.qkv_stride + (long long)(hq + 2 * p.hkv) * HD +
																				 (long long)(hp * 16 + r) * HD + c4 * 4));
				}
				if (flag) {
					const long long fst = pre[b] + p.ovh;
					const int cf = (int)wf_fdiv((fst + 1) * G - 1, NU);
					const int sl0 = wf_fdiv((long long)cf * NU, G) < fst - p.ovh ? 1 : 0;
					const int P_ = misc[li < 2 ? 8 + li : 12 + li];
					float mf[2] = {lv[0] > 0.f ? W9A_REF : NEG_INF, lv[1] > 0.f ? W9A_REF : NEG_INF};
#pragma unroll 1
					for (int wd = 0; wd < (4 * P_ + 31) / 32; ++wd) {
						u32 bits = (u32)__ldcg((const int*)(xac + R * HD + R + 4) + wd);
#pragma unroll 1
						while (bits) {
							const int bt = __ffs(bits) - 1;
							bits &= bits - 1;
							const int k = wd * 32 + bt, cc = cf + (k >> 2), lk = k & 3;
							const float* wq = p.ws + XEL_WS + ((((long long)hp * G + cc) * 2 + (cc == cf ? sl0 : 0)) * 4 + lk) * XEL_LSLOT;
#pragma unroll
							for (int k2 = 0; k2 < 2; ++k2) {
								const int item = tl + 128 * k2, r = item >> 4, c4 = item & 15;
								const float m2 = __ldcg(wq + R * HD + r);
								const float l2 = (__ldcg(wq + R * HD + R + r) + __ldcg(wq + R * HD + 2 * R + r)) +
																 (__ldcg(wq + R * HD + 3 * R + r) + __ldcg(wq + R * HD + 4 * R + r));
								const float4 x = __ldcg((const float4*)(wq + r * HD + c4 * 4));
								const float mn = fmaxf(mf[k2], m2), ms = mn == NEG_INF ? 0.f : mn;
								const float a0 = ex2(mf[k2] - ms), a1 = ex2(m2 - ms);
								av[k2].x = av[k2].x * a0 + x.x * a1; av[k2].y = av[k2].y * a0 + x.y * a1;
								av[k2].z = av[k2].z * a0 + x.z * a1; av[k2].w = av[k2].w * a0 + x.w * a1;
								lv[k2] = lv[k2] * a0 + l2 * a1;
								mf[k2] = mn;
							}
						}
					}
				}
#pragma unroll
				for (int k2 = 0; k2 < 2; ++k2) {
					const int item = tl + 128 * k2, r = item >> 4, c4 = item & 15;
					*(float4*)(xac + r * HD + c4 * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
					const float inv = __fdividef(vsc, lv[k2]);
					const float a0 = av[k2].x * inv, a1 = av[k2].y * inv, a2 = av[k2].z * inv, a3 = av[k2].w * inv;
					float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
					for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
					const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
					const uint2 gr = gv[k2];
					const float y0 = __fdividef(a0 * rs, 1.f + __expf(-bf2f(gr.x & 0xffff))), y1 = __fdividef(a1 * rs, 1.f + __expf(-bf2f(gr.x >> 16)));
					const float y2 = __fdividef(a2 * rs, 1.f + __expf(-bf2f(gr.y & 0xffff))), y3 = __fdividef(a3 * rs, 1.f + __expf(-bf2f(gr.y >> 16)));
					uint2 ov;
					ov.x = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
					ov.y = (u32)f2bf(y2) | ((u32)f2bf(y3) << 16);
					*(uint2*)(p.out + (long long)b * (hq * HD) + (long long)(hp * 16 + r) * HD + c4 * 4) = ov;
				}
				bar_sync(barid, 128);
				if (tl < R) xac[R * HD + tl] = 0.f;
				if (tl == 0) {
					if (flag) {
						const int P_ = misc[li < 2 ? 8 + li : 12 + li];
						for (int wd = 0; wd < (4 * P_ + 31) / 32; ++wd) ((int*)(xac + R * HD + R + 4))[wd] = 0;
						((int*)xac)[R * HD + R] = 0;
					}
					xcnt[b] = 0;
				}
			}
		}
		cp_wait_all();
		__syncthreads();
		if (XEL && w9d && !complete) { first_seg = 0; ++nsegp; __syncthreads();  continue; }
		float* mO = (float*)ring;
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const int r = h * 8 + 2 * tig + e;
				*(float2*)(mO + ((long long)li * R + r) * HD + 16 * wl + 2 * g) = make_float2(ds.o[h][e], ds.o[h][e + 2]);
				float ls = ds.l[h][e];
				ls += __shfl_xor_sync(0xffffffffu, ls, 4);
				ls += __shfl_xor_sync(0xffffffffu, ls, 8);
				ls += __shfl_xor_sync(0xffffffffu, ls, 16);
				if (g == 0) {
					xb[li * 64 + wl * 16 + r] = ls;
					if (wl == 0) mM[li * R + r] = ds.m[h][e];
				}
			}
		__syncthreads();
		const int slot = first_seg ? 0 : 1;
		float* wsO = p.ws + (((long long)hp * G + c) * 2 + slot) * SLOT;
		float* w9ac = (float*)(p.counters + W9D_OFF) + ((long long)hp * W9A_BMAX + b) * W9D_ACS;
		bool xfe_oor = true;
		if (XFE_RCK && w9d && !complete) {
			bool ro = false;
			if (tid < R) {
				float mr = NEG_INF;
#pragma unroll
				for (int k2 = 0; k2 < NL; ++k2) mr = fmaxf(mr, mM[k2 * R + tid]);
				ro = mr != NEG_INF && (mr > W9A_REF + 40.f || mr < W9A_REF - 90.f);
			}
			xfe_oor = __syncthreads_or(ro) != 0;
		}
		for (int item = tid; item < R * 16; item += blockDim.x) {
			const int r = item >> 4, c4 = item & 15;
			float mx = NEG_INF;
#pragma unroll
			for (int k2 = 0; k2 < NL; ++k2) mx = fmaxf(mx, mM[k2 * R + r]);
			const float ms = mx == NEG_INF ? 0.f : mx;
			float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
			float ls = 0.f;
#pragma unroll
			for (int k2 = 0; k2 < NL; ++k2) {
				const float w = ex2(mM[k2 * R + r] - ms);
				const float4 x = *(const float4*)(mO + ((long long)k2 * R + r) * HD + c4 * 4);
				acc.x += w * x.x; acc.y += w * x.y; acc.z += w * x.z; acc.w += w * x.w;
				const float* lp = xb + k2 * 64 + r;
				ls += w * ((lp[0] + lp[16]) + (lp[32] + lp[48]));
			}
			bool w9oor = true;
			w9oor = xfe_oor;
			if (complete) {
				epilogue_store_f(p, hq, hp, b, r, c4, acc, ls, vsc, gseg, true);
			} else if (!w9oor) {
				const float f = mx == NEG_INF ? 0.f : ex2(mx - W9A_REF);
				w9_red4(w9ac + r * HD + c4 * 4, make_float4(acc.x * f, acc.y * f, acc.z * f, acc.w * f));
				if (c4 == 0) w9_red1(w9ac + R * HD + r, ls * f);
			} else {
				*(float4*)(wsO + r * HD + c4 * 4) = acc;
				if (c4 == 0) { wsO[R * HD + r] = mx; wsO[R * HD + R + r] = ls; }
				if (w9d && item == 0) {
					atomicOr((int*)(w9ac + R * HD + R), 1);
					const int k = atomicAdd((int*)(w9ac + R * HD + R + 1), 1);
					((int*)w9ac)[R * HD + R + 4 + k] = c * 2 + slot;
				}
			}
		}
		if (!complete) {
			if (partial_cnt == 0) { pb0 = b; pg0 = first_seg ? 0 : 1; } else { pb1 = b; pg1 = first_seg ? 0 : 1; }
			++partial_cnt;
		}
		first_seg = 0;
		++nsegp;
		__syncthreads();
	}
	if (partial_cnt == 0) {  return; }
	int* cnt = p.counters + hp * 2048;
	if (XFE_PUB ? ((tid & 31) == 0 && (tid >> 5) < partial_cnt) : tid == 0) {
#pragma unroll 1
		for (int q = XFE_PUB ? (tid >> 5) : 0; q < (XFE_PUB ? (tid >> 5) + 1 : partial_cnt); ++q) {
			const int bb = q ? pb1 : pb0;
			const long long first = pre[bb] + p.ovh;
			const int P = XFE_PK ? misc[10 + q] : (int)(wf_fdiv(pre[bb + 1] * G - 1, NU) - wf_fdiv((first + 1) * G - 1, NU)) + 1;
			const int rpc = XFE_PK ? 1 : (w9d ? R : max(max(1, min(R, p.comb_bytes / (P * HD * 4))), (R + P - 1) / P));
			const int K = XFE_PK ? misc[12 + q] : (R + rpc - 1) / rpc;
			const int old = atom_add_acqrel(cnt + bb, 1);
			misc[3 * q] = old >= P - K ? old - (P - K) : -1;
			misc[3 * q + 1] = P;
			misc[3 * q + 2] = old == P - 1;
			misc[6 + q] = K;
		}
	}
	__syncthreads();
	{
		bool fast = true;
		int nq = 0, qs0 = 0, qs1 = 0;
		for (int q = 0; q < partial_cnt; ++q)
			if (misc[3 * q] >= 0) { if (nq == 0) qs0 = q; else qs1 = q; ++nq; fast = fast && misc[6 + q] == 1; }
		if (fast && w9d) {
			if (nq == 0) return;
			const int grp = tid >> 8, item = tid & 255;
			const int r = item >> 4, c4 = item & 15;
			if (grp < nq) {
				const int q = grp ? qs1 : qs0, bb = q ? pb1 : pb0;
				float* ac = (float*)(p.counters + W9D_OFF) + ((long long)hp * W9A_BMAX + bb) * W9D_ACS;
				const int flag = __ldcg((const int*)(ac + R * HD + R));
				float4 av = __ldcg((const float4*)(ac + r * HD + c4 * 4));
				float ls = __ldcg(ac + R * HD + r);
				*(float4*)(ac + r * HD + c4 * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (flag) {
					const int nl = __ldcg((const int*)(ac + R * HD + R + 1));
					float Mf = ls > 0.f ? W9A_REF : NEG_INF;
#pragma unroll 1
					for (int k = 0; k < nl; ++k) {
						const int e = __ldcg((const int*)(ac + R * HD + R + 4 + k));
						const float* wq = p.ws + (((long long)hp * G + (e >> 1)) * 2 + (e & 1)) * SLOT;
						const float m2 = __ldcg(wq + R * HD + r), l2 = __ldcg(wq + R * HD + R + r);
						const float4 x = __ldcg((const float4*)(wq + r * HD + c4 * 4));
						const float mn = fmaxf(Mf, m2);
						const float ms = mn == NEG_INF ? 0.f : mn;
						const float a0 = ex2(Mf - ms), a1 = ex2(m2 - ms);
						av.x = av.x * a0 + x.x * a1; av.y = av.y * a0 + x.y * a1;
						av.z = av.z * a0 + x.z * a1; av.w = av.w * a0 + x.w * a1;
						ls = ls * a0 + l2 * a1;
						Mf = mn;
					}
				}
				epilogue_store_f(p, hq, hp, bb, r, c4, av, ls, vsc, gsm + (q ? pg1 : pg0) * R * HD, true);
				bar_sync(13 + grp, 256);
				if (c4 == 0) ac[R * HD + r] = 0.f;
				if (item == 0) { ((int*)ac)[R * HD + R] = 0; ((int*)ac)[R * HD + R + 1] = 0; cnt[bb] = 0; }
			}
			return;
		}
		if (fast) {
			if (nq == 0) return;
			const int grp = tid >> 8, item = tid & 255;
			const int r = item >> 4, c4 = item & 15;
			const bool split = nq == 1;
			const int qi = split ? 0 : grp;
			if (qi < nq) {
				const int q = qi ? qs1 : qs0, bb = q ? pb1 : pb0, P = misc[3 * q + 1];
				const long long first = pre[bb] + p.ovh;
				const int cf = (int)wf_fdiv((first + 1) * G - 1, NU);
				const int sl0 = wf_fdiv((long long)cf * NU, G) < first - p.ovh ? 1 : 0;
				const int st = split ? 2 : 1;
				float mx = NEG_INF, ls = 0.f;
				float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
				for (int pp0 = split ? grp : 0; pp0 < P; pp0 += 8 * st) {
					float mm[8], ll[8];
					float4 xx[8];
#pragma unroll
					for (int u = 0; u < 8; ++u) {
						const int pp = pp0 + u * st;
						mm[u] = NEG_INF; ll[u] = 0.f; xx[u] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (pp < P) {
							const float* w = p.ws + (((long long)hp * G + cf + pp) * 2 + (pp == 0 ? sl0 : 0)) * SLOT;
							mm[u] = __ldcg(w + R * HD + r);
							ll[u] = __ldcg(w + R * HD + R + r);
							xx[u] = __ldcg((const float4*)(w + r * HD + c4 * 4));
						}
					}
#pragma unroll
					for (int u = 0; u < 8; ++u) {
						const float m = mm[u];
						const float mn = fmaxf(mx, m);
						const float ms = mn == NEG_INF ? 0.f : mn;
						const float a = ex2(mx - ms), wt = ex2(m - ms);
						acc.x = acc.x * a + xx[u].x * wt; acc.y = acc.y * a + xx[u].y * wt;
						acc.z = acc.z * a + xx[u].z * wt; acc.w = acc.w * a + xx[u].w * wt;
						ls = ls * a + ll[u] * wt;
						mx = mn;
					}
				}
				if (split) {
					float* xr = (float*)ring + item * 8;
					if (grp == 1) { xr[0] = mx; xr[1] = ls; *(float4*)(xr + 4) = acc; }
					__syncthreads();
					if (grp == 0) {
						const float m = xr[0], l = xr[1];
						const float4 x = *(const float4*)(xr + 4);
						const float mn = fmaxf(mx, m);
						const float ms = mn == NEG_INF ? 0.f : mn;
						const float a = ex2(mx - ms), wt = ex2(m - ms);
						acc.x = acc.x * a + x.x * wt; acc.y = acc.y * a + x.y * wt;
						acc.z = acc.z * a + x.z * wt; acc.w = acc.w * a + x.w * wt;
						ls = ls * a + l * wt;
					}
				}
				if (!split || grp == 0) {
					epilogue_store_f(p, hq, hp, bb, r, c4, acc, ls, vsc, gsm + (q ? pg1 : pg0) * R * HD, true);
					if (item == 0) { cnt[bb] = 0; }
				}
			}
			return;
		}
	}
	float* red = (float*)ring;
	for (int q = 0; q < partial_cnt; ++q) {
		const int ci = misc[3 * q];
		if (ci < 0) continue;
		const int bb = q ? pb1 : pb0, P = misc[3 * q + 1];
		const int rpc = max(max(1, min(R, p.comb_bytes / (P * HD * 4))), (R + P - 1) / P);
		const int K = (R + rpc - 1) / rpc;
		if (tid == 0 && !misc[3 * q + 2]) { while (ld_acquire(cnt + bb) < P) __nanosleep(20); }
		__syncthreads();
		const long long first = pre[bb] + p.ovh;
		const int cf = (int)wf_fdiv((first + 1) * G - 1, NU);
		const u16* gq = gsm + (q ? pg1 : pg0) * R * HD;
		const int r0 = ci * rpc, r1 = min(R, r0 + rpc);
		const int items = (r1 - r0) * 16;
		for (int i0 = 0; i0 < items; i0 += blockDim.x) {
			const int nitem = min((int)blockDim.x, items - i0);
			const int pg_n = max(1, (int)blockDim.x / nitem);
			const int it_ = tid % nitem, pg = tid / nitem;
			const int r = r0 + ((i0 + it_) >> 4), c4 = (i0 + it_) & 15;
			float mx = NEG_INF, ls = 0.f;
			float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
			if (pg < pg_n) {
				for (int pp0 = pg; pp0 < P; pp0 += 4 * pg_n) {
					float mm[4], ll[4];
					float4 xx[4];
#pragma unroll
					for (int u = 0; u < 4; ++u) {
						const int pp = pp0 + u * pg_n;
						mm[u] = NEG_INF; ll[u] = 0.f; xx[u] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (pp < P) {
							const int cc = cf + pp;
							int sl = 0;
							if (pp == 0) sl = wf_fdiv((long long)cc * NU, G) < first - p.ovh ? 1 : 0;
							const float* w = p.ws + (((long long)hp * G + cc) * 2 + sl) * SLOT;
							mm[u] = __ldcg(w + R * HD + r);
							ll[u] = __ldcg(w + R * HD + R + r);
							xx[u] = __ldcg((const float4*)(w + r * HD + c4 * 4));
						}
					}
#pragma unroll
					for (int u = 0; u < 4; ++u) {
						const float m = mm[u], l = ll[u];
						const float4 x = xx[u];
						const float mn = fmaxf(mx, m);
						const float ms = mn == NEG_INF ? 0.f : mn;
						const float a = ex2(mx - ms), wt = ex2(m - ms);
						acc.x = acc.x * a + x.x * wt; acc.y = acc.y * a + x.y * wt;
						acc.z = acc.z * a + x.z * wt; acc.w = acc.w * a + x.w * wt;
						ls = ls * a + l * wt;
						mx = mn;
					}
				}
				float* rr = red + (long long)(pg * nitem + it_) * 6;
				rr[0] = mx; rr[1] = ls; rr[2] = acc.x; rr[3] = acc.y; rr[4] = acc.z; rr[5] = acc.w;
			}
			__syncthreads();
			if (tid < ((nitem + 31) & ~31)) {
				float M = NEG_INF, LS = 1.f;
				float4 A = make_float4(0.f, 0.f, 0.f, 0.f);
				if (tid < nitem) {
					LS = 0.f;
					for (int q2 = 0; q2 < pg_n; ++q2) M = fmaxf(M, red[(q2 * nitem + tid) * 6]);
					const float ms = M == NEG_INF ? 0.f : M;
					for (int q2 = 0; q2 < pg_n; ++q2) {
						const float* rr = red + (q2 * nitem + tid) * 6;
						const float wt = ex2(rr[0] - ms);
						LS += wt * rr[1]; A.x += wt * rr[2]; A.y += wt * rr[3]; A.z += wt * rr[4]; A.w += wt * rr[5];
					}
				}
				epilogue_store_f(p, hq, hp, bb, r0 + ((i0 + tid) >> 4), (i0 + tid) & 15, A, LS, vsc, gq, tid < nitem);
			}
			__syncthreads();
		}
		if (tid == 0) {
			if (K == 1) { cnt[bb] = 0; }
			else {
				const int d = atomicAdd(cnt + 1024 + bb, 1);
				if (d == K - 1) { cnt[bb] = 0; cnt[1024 + bb] = 0; }
			}
		}
	}
}
extern "C" __global__ void __launch_bounds__(512, 1) attn_1_0_1_0g(const Params p) { run1f<true, 3, true>(p); }
extern "C" __global__ void __launch_bounds__(512, 1) attn_1_0_1_0(const Params p) { run1f<true, 3>(p); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__host__ __device__ constexpr int a8_nbp(int ns, int sph) {
	for (int p = 0; p < ns; ++p)
		if (sph == 2 && ((((p + 1) * 32) / ns - (p * 32) / ns) & 1)) return p;
	return ns - 1;
}
__device__ __forceinline__ uint2 a8_ldg2(const void* a) {
	uint2 v; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 a8_ldgf2(const void* a, bool pr) {
	float2 v = make_float2(NEG_INF, 0.f);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q ld.global.cg.v2.f32 {%0,%1}, [%2];\n}\n"
							 : "+f"(v.x), "+f"(v.y) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ uint2 a8_lds2(u32 a) {
	uint2 v; asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 a8_ldsf2(u32 a, bool pr) {
	float2 v = make_float2(NEG_INF, 0.f);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q ld.shared.v2.f32 {%0,%1}, [%2];\n}\n"
							 : "+f"(v.x), "+f"(v.y) : "r"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ uint2 a8_lddsm2(u32 a) {
	uint2 v; asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float2 a8_lddsmf2(u32 a, bool pr) {
	float2 v = make_float2(NEG_INF, 0.f);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %3, 0;\n @q ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n}\n"
							 : "+f"(v.x), "+f"(v.y) : "r"(a), "r"((u32)pr) : "memory");
	return v;
}
template <int NB, bool A16>
__device__ __forceinline__ void a8_tile(WGS& w, const WGC& c, const QAT& qa, u32 st, u32 vt, int q, int barid,
																				bool need_mask, const int (&lo)[2], const int (&hi)[2], float sc) {
	static_assert(NB == 2 || (NB == 1 && !A16), "W8: NB 1 / 2 (f16 QK accumulation: NB 2)");
	constexpr int NW = 8 * NB;
	u32 sh[NW];
	float s[16 * NB];
	const u64 dk = w8_dadd(c.kd, st >> 4);
	wg_fence();
	if constexpr (A16) {
		w8h_n64_0(*(u32(*)[16])sh, qa[0], dk);
		wgh_n64<1>(*(u32(*)[16])sh, qa[1], w8_dadd(dk, 2));
	} else if constexpr (NB == 1) {
		wg_n32<0>(*(float(*)[16])s, qa[0], dk);
		wg_n32<1>(*(float(*)[16])s, qa[1], w8_dadd(dk, 2));
	} else {
		wg_n64<0>(*(float(*)[32])s, qa[0], dk);
		wg_n64<1>(*(float(*)[32])s, qa[1], w8_dadd(dk, 2));
	}
	wg_commit();
#pragma unroll
	for (int nb = 0; nb < NB; ++nb) {
		u32 x0, x1, x2, x3;
		ldsm4t(c.ldsm + st + nb * 4096, x0, x1, x2, x3);
		stsm4(c.stsm + vt + nb * WG_VTB, prmt(x0, x1, 0x6420), prmt(x0, x1, 0x7531), prmt(x2, x3, 0x6420), prmt(x2, x3, 0x7531));
	}
	wg_wait<0>();
	if constexpr (A16) {
#pragma unroll
		for (int j = 0; j < NW; ++j) asm volatile("" : "+r"(sh[j]) :: "memory");
		if (W8_HM && need_mask) {
			const u32 tq = wh_cvt((float)(2 * q + 1), (float)(2 * q));
			u32 lh[2], hh[2];
#pragma unroll
			for (int rh = 0; rh < 2; ++rh) {
				const float l = (float)min(lo[rh], 1024), u = (float)min(hi[rh], 1024);
				lh[rh] = wh_cvt(l, l);
				hh[rh] = wh_cvt(u, u);
			}
#pragma unroll
			for (int i = 0; i < 4 * NB; ++i) {
				const u32 tk = i ? w8_hadd(tq, wh_cvt(8.f * i, 8.f * i)) : tq;
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) sh[2 * i + rh] |= w8_hlt(tk, lh[rh]) | w8_hge(tk, hh[rh]);
			}
		} else if (need_mask) {
#pragma unroll
			for (int i = 0; i < 4 * NB; ++i)
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) {
					const int tt = 8 * i + 2 * q;
					const bool m0 = tt < lo[rh] || tt >= hi[rh], m1 = tt + 1 < lo[rh] || tt + 1 >= hi[rh];
					u32 v = sh[2 * i + rh];
					if (m0) v = (v & 0xffff0000u) | 0xfc00u;
					if (m1) v = (v & 0x0000ffffu) | 0xfc000000u;
					sh[2 * i + rh] = v;
				}
		}
	} else {
		reg_fence(s);
		if (need_mask) {
#pragma unroll
			for (int i = 0; i < 4 * NB; ++i)
#pragma unroll
				for (int rh = 0; rh < 2; ++rh)
#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int tt = 8 * i + 2 * q + e;
						if (tt < lo[rh] || tt >= hi[rh]) s[4 * i + 2 * rh + e] = NEG_INF;
					}
		}
#pragma unroll
		for (int j = 0; j < NW; ++j) sh[j] = wh_cvt(s[2 * j + 1], s[2 * j]);
	}
	float alpha[2];
	u32 bias[2];
	{
		u32 m0[2 * NB], m1[2 * NB];
#pragma unroll
		for (int j = 0; j < 2 * NB; ++j) { m0[j] = wh_max(sh[4 * j], sh[4 * j + 2]); m1[j] = wh_max(sh[4 * j + 1], sh[4 * j + 3]); }
		if constexpr (NB == 2) {
			m0[0] = wh_max(wh_max(m0[0], m0[1]), wh_max(m0[2], m0[3]));
			m1[0] = wh_max(wh_max(m1[0], m1[1]), wh_max(m1[2], m1[3]));
		} else {
			m0[0] = wh_max(m0[0], m0[1]);
			m1[0] = wh_max(m1[0], m1[1]);
		}
		u32 mm = wh_max(prmt(m0[0], m1[0], 0x5410), prmt(m0[0], m1[0], 0x7632));
		mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
		mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
		const float mt[2] = {wh_lo(mm), wh_hi(mm)};
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			const float mnew = fmaxf(w.m[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
			const float ms = mnew == NEG_INF ? 0.f : mnew;
			alpha[rh] = ex2(w.m[rh] - ms);
			w.m[rh] = mnew;
			bias[rh] = wh_cvt(W9H_REF - 8.f * ms, W9H_REF - 8.f * ms);
		}
	}
	const u32 sc8 = wh_cvt(8.f * sc, 8.f * sc);
	u32 yb[NW];
#pragma unroll
	for (int j = 0; j < NW; ++j) {
		yb[j] = wh_fma(sh[j], sc8, bias[j & 1]);
		yb[j] = wh_max(yb[j], 0x64006400u);
	}
	u32 pa[NB][4];
#pragma unroll
	for (int nb = 0; nb < NB; ++nb) {
		pa[nb][0] = prmt(yb[8 * nb + 0], yb[8 * nb + 2], 0x6420);
		pa[nb][1] = prmt(yb[8 * nb + 1], yb[8 * nb + 3], 0x6420);
		pa[nb][2] = prmt(yb[8 * nb + 4], yb[8 * nb + 6], 0x6420);
		pa[nb][3] = prmt(yb[8 * nb + 5], yb[8 * nb + 7], 0x6420);
	}
	fence_async();
	bar_sync(barid, 128);
	wg_fence();
	{
		float t[36];
		wg_n72<0>(t, pa[0], w8_dadd(c.vd, vt >> 4));
		if constexpr (NB == 2) wg_n72<1>(t, pa[1], w8_dadd(c.vd, (vt + WG_VTB) >> 4));
		wg_commit();
		wg_wait<0>();
		reg_fence(t);
#pragma unroll
		for (int i = 0; i < 36; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
	}
}
template <int NS, int SPH>
__device__ __forceinline__ void at8v(const Params& p) {
	constexpr int L = 8, NT = 256 * SPH, T = (32 + NS - 1) / NS, STG = 16384, VTBUF = 2 * WG_VTB;
	constexpr int TPT = 512 / NT;
	constexpr int ORM = (128 + NS - 1) / NS;
	static_assert(ORM * 16 <= NT && NS <= 16, "one owner item (row, 4 d) per thread");
	extern __shared__ __align__(1024) unsigned char smem8[];
	const u32 sb0 = smem_u32(smem8);
	const u32 rb = (sb0 + 1023u) & ~1023u;
	unsigned char* stg = smem8 + (rb - sb0);
	unsigned char* vtb = stg + (T + 1) * STG;
	float4* xch = (float4*)(vtb + 2 * SPH * 2 * VTBUF);
	float2* rtab = (float2*)(xch + (SPH == 2 ? 2 * 2 * 5 * 128 : 0));
	const u32 mb0 = smem_u32(rtab + 256);
	unsigned char* stage = stg;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
	const int wgi = warp >> 2, h = wgi & 1, s = wgi >> 1, mt = warp & 3, tl = tid & 127;
	const int b = blockIdx.x / NS, part = blockIdx.x % NS;
	const long long tokb = (long long)b * L;
	const int* ptb = p.page_table + (long long)b * p.max_pages;
	const int window = (int)p.window, hq = p.hq;
	const long long qs = p.qkv_stride;
	if (tid == 0) {
#pragma unroll
		for (int k = 0; k < T; ++k) mbar_init(mb0 + 8 * k, NT);
	}
	const int seq = ldg_pred_s32(p.seq_lens + b, true, 0);
	uint2 gq_e2;
	uint2 qx[2][4];
	const float ifq = ldg_pred_f32(p.inv_freq + lane, tid < 256);
	const float ksc = ldg_pred_f32(p.k_scale, true), vsc = ldg_pred_f32(p.v_scale, true);
	constexpr int NBP = a8_nbp(NS, SPH);
	const bool newb = part == NBP, lastp = part == NS - 1;
	const int nt_ = tid & 255, ni = nt_ >> 5, nhh = (nt_ >> 4) & 1, nq4 = nt_ & 15;
	const bool nth = newb && tid >= NT - 256;
	const long long crow = ldg_pred_s64(p.cache_loc + tokb + ni, nth);
	const int lo = max(0, seq - window + 1), npa = seq - lo;
	const int ta = (part * 32) / NS, tb = ((part + 1) * 32) / NS;
	const int u0 = min(ta * 64, npa), u1 = lastp ? npa : min(tb * 64, npa);
	const int npast = u1 - u0, pos0 = lo + u0;
	const int tk = tid >> 3, ch = tid & 7;
	static_assert(T * TPT * 4 <= 32, "<= 32 page-table entries per warp");
	int pv;
	{
		const int k = lane / (4 * TPT), i = (lane / 4) % TPT, j = lane & 3;
		const int u = 64 * k + 4 * warp + j + (NT / 8) * i;
		pv = ldg_pred_s32(ptb + pos0 + u, u < npast && lane < T * TPT * 4, 0);
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	{
		const int o0e = (part * 128) / NS, nre = ((part + 1) * 128) / NS - o0e, orre = tid >> 4;
		const int orw = o0e + (orre < nre ? orre : 0);
		gq_e2 = ldc_pred_u2(p.qkv + (tokb + ((orw >> 3) & 7)) * p.qkv_stride + (long long)(p.hq + 4) * HD
												+ ((orw >> 6) * 8 + (orw & 7)) * HD + 4 * (tid & 15), orre < nre);
	}
#pragma unroll
	for (int rh = 0; rh < 2; ++rh)
#pragma unroll
		for (int cg = 0; cg < 4; ++cg)
			qx[rh][cg] = ldc_pred_u2(p.qkv + (tokb + 2 * mt + rh) * qs + (h * 8 + g) * HD + 16 * cg + 4 * tig, true);
	const uint2 kraw = ldc_pred_u2(p.qkv + (tokb + ni) * qs + (hq + nhh) * HD + nq4 * 4, nth);
	const uint2 vraw = ldc_pred_u2(p.qkv + (tokb + ni) * qs + (hq + 2 + nhh) * HD + nq4 * 4, nth);
	__syncthreads();
	u32 qa[2][4];
	WGS ws;
	WGC wc;
	const u32 vt0 = smem_u32(vtb) + wgi * 2 * VTBUF;
	int ent[T][TPT];
#pragma unroll
	for (int k = 0; k < T; ++k)
#pragma unroll
		for (int i = 0; i < TPT; ++i) ent[k][i] = __shfl_sync(0xffffffffu, pv, k * 4 * TPT + i * 4 + (lane >> 3));
	{
		const unsigned long long kb = (unsigned long long)p.k_cache + ch * 16, vb = (unsigned long long)p.v_cache + ch * 16;
#pragma unroll
		for (int k = 0; k < T; ++k) {
			if (k == (3 < T ? 3 : T - 1)) {
	if (tid < 256) {
		float sn, cs;
		sincosf((float)(seq + (tid >> 5)) * ifq, &sn, &cs);
		rtab[tid] = make_float2(cs, sn);
	}
	__syncthreads();
	ws8_qfrag<true>(qa, qx, rtab, mt, tig);
	wg_setup<2>(ws, wc, rb, vt0, h, mt, lane);
	wg_ones<2>(vtb + wgi * 2 * VTBUF, tl);
	fence_async();
	{
		const float s0 = __fdividef(1.f, 1.f + __expf(-bf2f(gq_e2.x & 0xffff))), s1_ = __fdividef(1.f, 1.f + __expf(-bf2f(gq_e2.x >> 16)));
		const float s2 = __fdividef(1.f, 1.f + __expf(-bf2f(gq_e2.y & 0xffff))), s3 = __fdividef(1.f, 1.f + __expf(-bf2f(gq_e2.y >> 16)));
		gq_e2 = make_uint2(wh_cvt(s1_, s0), wh_cvt(s3, s2));
	}
			}
			if (64 * k < npast) {
#pragma unroll
				for (int i = 0; i < TPT; ++i) {
					const int t = tk + (NT / 8) * i, u = 64 * k + t;
					const bool ok = u < npast;
					const u32 off = ok ? (u32)ent[k][i] * 128u : 0u;
					const u32 d = rb + k * STG + t * 128 + ((ch ^ (t & 7)) << 4);
					cp16(d, (const void*)(kb + off), ok ? 16 : 0);
					cp16(d + 8192, (const void*)(vb + off), ok ? 16 : 0);
				}
			}
			mbar_cp_arrive(mb0 + 8 * k);
		}
	}
	const float sc = p.sm_scale_log2 * ksc;
	u32 vpar = 0;
	if (newb && s == SPH - 1) {
		unsigned char* ntl = stg + T * STG;
		for (int i = nt_; i < 2 * 192; i += 256) {
			const int hv = i >= 192 ? 1 : 0;
			((uint4*)(ntl + hv * 8192 + 1024))[i - hv * 192] = make_uint4(0, 0, 0, 0);
		}
		float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
		float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
		for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
		const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
		k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
		{
			const float2 t0 = rtab[ni * 32 + nq4 * 2], t1 = rtab[ni * 32 + nq4 * 2 + 1];
			const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
			const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
			k0 = e0; k1 = o0; k2 = e1; k3 = o1;
		}
		const float ik = 1.0f / ksc, iv = 1.0f / vsc;
		const u32 kq = e4m3x4(k0 * ik, k1 * ik, k2 * ik, k3 * ik);
		const u32 vq = e4m3x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
		*(u32*)(p.k_cache + crow * 128 + nhh * HD + nq4 * 4) = kq;
		*(u32*)(p.v_cache + crow * 128 + nhh * HD + nq4 * 4) = vq;
		const int nc = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
		*(u32*)(ntl + ni * 128 + ((nc ^ ni) << 4) + wi) = kq;
		*(u32*)(ntl + 8192 + ni * 128 + ((nc ^ ni) << 4) + wi) = vq;
		fence_async();
		bar_sync(5, 256);
		int lo2[2], hi2[2];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) { lo2[rh] = 0; hi2[rh] = 2 * mt + rh + 1; }
		a8_tile<1, false>(ws, wc, qa, (u32)(T * STG), 0u, tig, 1 + wgi, true, lo2, hi2, sc);
		vpar = 1;
	}
#pragma unroll 1
	for (int k = s; k < T; k += SPH) {
		const int tok0 = 64 * k;
		if (tok0 >= npast) break;
		mbar_wait(mb0 + 8 * k, 0u);
		int lo2[2], hi2[2];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			hi2[rh] = npast - tok0;
			lo2[rh] = max(-1, seq + 2 * mt + rh - window + 1 - (pos0 + tok0));
		}
		const bool need_mask = (tok0 + 64 > npast) || (pos0 + tok0 < seq + (L - 1) - window + 1);
		a8_tile<2, true>(ws, wc, qa, (u32)(k * STG), vpar * VTBUF, tig, 1 + wgi, need_mask, lo2, hi2, sc);
		vpar ^= 1u;
	}
	wg_finish(ws);
	constexpr int NR = SPH == 1 ? 2 : 1;
	float4 A[NR][4];
	float M[NR], Ls[NR];
	if constexpr (SPH == 2) {
		const bool s1 = s != 0;
		{
			float4* xo = xch + (h * 2 + s) * 5 * 128 + tl;
#pragma unroll
			for (int k = 0; k < 4; ++k)
				xo[k * 128] = s1 ? make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5])
												 : make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7]);
			xo[4 * 128] = s1 ? make_float4(ws.m[0], ws.o[32], 0.f, 0.f) : make_float4(ws.m[1], ws.o[34], 0.f, 0.f);
		}
		bar_sync(6 + h, 256);
		const float4* xi = xch + (h * 2 + (1 - s)) * 5 * 128 + tl;
		const float4 ml = xi[4 * 128];
		const float m0 = s1 ? ws.m[1] : ws.m[0], l0 = s1 ? ws.o[34] : ws.o[32];
		const float mn = fmaxf(m0, ml.x);
		const float ms = mn == NEG_INF ? 0.f : mn;
		const float a = ex2(m0 - ms), bb = ex2(ml.x - ms);
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			const float4 x = xi[k * 128];
			const float4 y = s1 ? make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7])
													: make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5]);
			A[0][k] = make_float4(y.x * a + x.x * bb, y.y * a + x.y * bb, y.z * a + x.z * bb, y.w * a + x.w * bb);
		}
		Ls[0] = l0 * a + ml.y * bb;
		M[0] = mn;
	} else {
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
			for (int k = 0; k < 4; ++k)
				A[rh][k] = rh ? make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7])
											: make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5]);
			Ls[rh] = ws.o[32 + 2 * rh];
			M[rh] = ws.m[rh];
		}
	}
	if (!0) __syncthreads();
#pragma unroll
	for (int r = 0; r < NR; ++r) {
		const int rh = SPH == 1 ? r : s;
		const int R = h * 64 + (2 * mt + rh) * 8 + g;
		const float inv = Ls[r] > 0.f ? __fdividef(1.f, Ls[r]) : 0.f;
		u32 hv[8];
#pragma unroll
		for (int k = 0; k < 4; ++k) { hv[2 * k] = wb_h2(A[r][k].x * inv, A[r][k].y * inv); hv[2 * k + 1] = wb_h2(A[r][k].z * inv, A[r][k].w * inv); }
		unsigned char* sbase = 0 ? (unsigned char*)p.ws + (size_t)blockIdx.x * 18432 : stage;
		unsigned char* my = sbase + R * 144 + 32 * tig;
		*(uint4*)my = make_uint4(hv[0], hv[1], hv[2], hv[3]);
		*(uint4*)(my + 16) = make_uint4(hv[4], hv[5], hv[6], hv[7]);
		if (tig == 0) *(float2*)(sbase + R * 144 + 128) = make_float2(M[r], Ls[r]);
	}
#if XDV_RESTRICT
	asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n" ::: "memory");
	asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#else
	asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
	const int o0 = (part * 128) / NS, nrow = ((part + 1) * 128) / NS - o0;
	const int orr = tid >> 4, oc4 = tid & 15;
	const bool vit = orr < nrow;
	const int orow = o0 + (vit ? orr : 0);
	const int ohq = (orow >> 6) * 8 + (orow & 7), oj = (orow >> 3) & 7;
	const uint2 gq = gq_e2;
	cl_wait();
	const u32 pbase = smem_u32(stage) + (u32)(orow * 144);
	const u32 dof = 2 * (16 * (oc4 & 3) + 4 * (oc4 >> 2));
	uint2 xo[NS];
#pragma unroll
	const unsigned char* gbase = (const unsigned char*)p.ws + (size_t)(b * NS) * 18432 + orow * 144;
	for (int q2 = 0; q2 < NS; ++q2) {
		xo[q2] = make_uint2(0u, 0u);
		if (!1 || vit) {
			if (0 && !0 && q2 == part) xo[q2] = a8_lds2(pbase + dof);
			else xo[q2] = 0 ? a8_ldg2(gbase + q2 * 18432 + dof) : a8_lddsm2(mapa(pbase, (u32)q2) + dof);
		}
	}
	float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
	float ls = 0.f;
	const float2 ml = 0 ? a8_ldgf2(gbase + (oc4 < NS ? oc4 : 0) * 18432 + 128, oc4 < NS && vit)
								 : (0 && oc4 == part) ? a8_ldsf2(pbase + 128, vit)
								 : a8_lddsmf2(mapa(pbase, (u32)(oc4 < NS ? oc4 : 0)) + 128, oc4 < NS && vit);
	float Mx = ml.x;
#pragma unroll
	for (int o = 1; o < ((1 && NS <= 8) ? 8 : 16); o <<= 1) Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, o));
	const float ms = Mx == NEG_INF ? 0.f : Mx;
	const float wv = oc4 < NS ? ex2(ml.x - ms) * ml.y : 0.f;
#pragma unroll
	for (int q2 = 0; q2 < NS; ++q2) {
		const float w = __shfl_sync(0xffffffffu, wv, (lane & 16) + q2);
		const float4 x = wb_f4(xo[q2]);
		acc.x += w * x.x; acc.y += w * x.y; acc.z += w * x.z; acc.w += w * x.w;
		if (1) ls += w;
	}
	if (!1) {
		ls = wv;
#pragma unroll
		for (int o = 1; o < 16; o <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
	}
	cl_arrive_relaxed();
	float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
#pragma unroll
	for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
	const float cl_ = __fdividef(ls, vsc);
	const float rsn = rsqrtf(ss * (1.0f / HD) + 1e-5f * cl_ * cl_);
	if (vit) {
		const float s0 = wh_lo(gq.x), s1_ = wh_hi(gq.x), s2 = wh_lo(gq.y), s3 = wh_hi(gq.y);
		*(uint2*)(p.out + (tokb + oj) * (long long)(hq * HD) + ohq * HD + 4 * oc4) =
				make_uint2(bf16x2(acc.x * rsn * s0, acc.y * rsn * s1_), bf16x2(acc.z * rsn * s2, acc.w * rsn * s3));
	}
	cl_wait();
}
#define AT8V(NS, SPH) \
	extern "C" __global__ void __launch_bounds__(256 * SPH, 1) attn_at8v_##NS##_##SPH(const Params p) { at8v<NS, SPH>(p); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
AT8V(6, 2)
#undef AT8V
#ifndef AT8G_PFS
#define AT8G_PFS 1
#endif
#ifndef R8_NST
#define R8_NST 8
#endif
#ifndef AT8P_RC
#define AT8P_RC 112
#endif
#ifndef AT8P_RP
#define AT8P_RP 32
#endif
template <int NS>
__device__ __forceinline__ void at8r(const Params& p) {
	constexpr int SPH = 2, L = 8, NT = 512, T = (32 + NS - 1) / NS, SSTG = 16384, VTBUF = 2 * WG_VTB, NST = R8_NST;
	constexpr int ORM = (128 + NS - 1) / NS, NI = (ORM * 16 + NT - 1) / NT;
	static_assert(NI <= 2 && NS <= 8 && NST % 2 == 0, "<= 2 owner items per thread; even ring");
	extern __shared__ __align__(1024) unsigned char smem8[];
	const u32 sb0 = smem_u32(smem8);
	const u32 rb = (sb0 + 1023u) & ~1023u;
	unsigned char* stg = smem8 + (rb - sb0);
	unsigned char* vtb = stg + (NST + 1) * SSTG;
	float4* xch = (float4*)(vtb + 2 * SPH * 2 * VTBUF);
	float2* rtab = (float2*)(xch + 2 * 2 * 5 * 128);
	const u32 mb0 = smem_u32(rtab + 256);
	const u32 mbe = mb0 + 8 * NST;
	int* pts = (int*)(rtab + 256 + 2 * NST);
	unsigned char* stage = stg;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
	const int b = blockIdx.x / NS, part = blockIdx.x % NS;
	const long long tokb = (long long)b * L;
	const int* ptb = p.page_table + (long long)b * p.max_pages;
	const int window = (int)p.window, hq = p.hq;
	const long long qs = p.qkv_stride;
	const int seq = ldg_pred_s32(p.seq_lens + b, true, 0);
	const bool lastp = part == NS - 1;
	const int lo = max(0, seq - window + 1), npa = seq - lo;
	const int ta = 0 ? min(part * T, 32) : (part * 32) / NS, tb = 0 ? min((part + 1) * T, 32) : ((part + 1) * 32) / NS;
	const int u0 = min(ta * 64, npa), u1 = lastp ? npa : min(tb * 64, npa);
	const int npast = u1 - u0, pos0 = lo + u0;
	if (warp >= 16) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(AT8P_RP) : "memory");
		const int tp = tid - 512;
		{
			int e[(T + 1) / 2];
#pragma unroll
			for (int i = 0; i < (T + 1) / 2; ++i) e[i] = ldg_pred_s32(ptb + pos0 + tp + 128 * i, tp + 128 * i < npast, 0);
			if (tp == 0) {
#pragma unroll 1
				for (int k = 0; k < NST; ++k) { mbar_init(mb0 + 8 * k, 128); mbar_init(mbe + 8 * k, 2); }
			}
			bar_sync(8, 128);
			bar_arrive(9, 640);
#pragma unroll
			for (int i = 0; i < (T + 1) / 2; ++i) pts[tp + 128 * i] = e[i];
		}
		bar_sync(8, 128);
		{
			const int ch = tp & 7, tq = tp >> 3;
			const unsigned long long kb = (unsigned long long)p.k_cache + ch * 16, vb = (unsigned long long)p.v_cache + ch * 16;
#pragma unroll 1
			for (int k = 0; k < T; ++k) {
				if (64 * k >= npast) break;
				const int sl = k % NST;
				if (k >= NST) mbar_wait(mbe + 8 * sl, (u32)((k / NST) - 1) & 1u);
#pragma unroll
				for (int j = 0; j < 4; ++j) {
					const int t = tq + 16 * j, u = 64 * k + t;
					const bool ok = u < npast;
					const u32 off = ok ? (u32)pts[u] * 128u : 0u;
					const u32 d = rb + sl * SSTG + t * 128 + ((ch ^ (t & 7)) << 4);
					cp16(d, (const void*)(kb + off), ok ? 16 : 0);
					cp16(d + 8192, (const void*)(vb + off), ok ? 16 : 0);
				}
				mbar_cp_arrive(mb0 + 8 * sl);
				if (0 && k == 0) __nanosleep(0);
			}
		}
		cp_wait_all();
		asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
		cl_wait();
		cl_arrive_relaxed();
		cl_wait();
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(AT8P_RC) : "memory");
	const int wgi = warp >> 2, h = wgi & 1, s = wgi >> 1, mt = warp & 3, tl = tid & 127;
	const float ifq = ldg_pred_f32(p.inv_freq + lane, tid < 256);
	const float ksc = ldg_pred_f32(p.k_scale, true), vsc = ldg_pred_f32(p.v_scale, true);
	constexpr int NBP = 0 ? NS - 1 : a8_nbp(NS, SPH);
	const bool newb = part == NBP;
	const int nt_ = tid & 255, ni = nt_ >> 5, nhh = (nt_ >> 4) & 1, nq4 = nt_ & 15;
	const bool nth = newb && tid >= NT - 256;
	const long long crow = ldg_pred_s64(p.cache_loc + tokb + ni, nth);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	uint2 gq_e2[NI];
#pragma unroll
	for (int it = 0; it < NI; ++it) {
		const int o0e = (part * 128) / NS, nre = ((part + 1) * 128) / NS - o0e, orre = (tid >> 4) + 32 * it;
		const int orw = o0e + (orre < nre ? orre : 0);
		gq_e2[it] = ldc_pred_u2(p.qkv + (tokb + ((orw >> 3) & 7)) * p.qkv_stride + (long long)(p.hq + 4) * HD
														+ ((orw >> 6) * 8 + (orw & 7)) * HD + 4 * (tid & 15), orre < nre);
	}
	uint2 qx[2][4];
#pragma unroll
	for (int rh = 0; rh < 2; ++rh)
#pragma unroll
		for (int cg = 0; cg < 4; ++cg)
			qx[rh][cg] = ldc_pred_u2(p.qkv + (tokb + 2 * mt + rh) * qs + (h * 8 + g) * HD + 16 * cg + 4 * tig, true);
	const uint2 kraw = ldc_pred_u2(p.qkv + (tokb + ni) * qs + (hq + nhh) * HD + nq4 * 4, nth);
	const uint2 vraw = ldc_pred_u2(p.qkv + (tokb + ni) * qs + (hq + 2 + nhh) * HD + nq4 * 4, nth);
	if (tid < 256) {
		float sn, cs;
		sincosf((float)(seq + (tid >> 5)) * ifq, &sn, &cs);
		rtab[tid] = make_float2(cs, sn);
	}
	bar_sync(10, 512);
	u32 qa[2][4];
	ws8_qfrag<true>(qa, qx, rtab, mt, tig);
	WGS ws;
	WGC wc;
	const u32 vt0 = smem_u32(vtb) + wgi * 2 * VTBUF;
	wg_setup<2>(ws, wc, rb, vt0, h, mt, lane);
	const bool nbw = newb && s == SPH - 1;
	wg_ones<2>(vtb + wgi * 2 * VTBUF, tl);
	fence_async();
#pragma unroll
	for (int it = 0; it < NI; ++it) {
		const uint2 x = gq_e2[it];
		const float s0 = __fdividef(1.f, 1.f + __expf(-bf2f(x.x & 0xffff))), s1_ = __fdividef(1.f, 1.f + __expf(-bf2f(x.x >> 16)));
		const float s2 = __fdividef(1.f, 1.f + __expf(-bf2f(x.y & 0xffff))), s3 = __fdividef(1.f, 1.f + __expf(-bf2f(x.y >> 16)));
		gq_e2[it] = make_uint2(wh_cvt(s1_, s0), wh_cvt(s3, s2));
	}
	const float sc = p.sm_scale_log2 * ksc;
	u32 vpar = 0;
	bar_sync(9, 640);
	if (nbw) {
		unsigned char* ntl = stg + NST * SSTG;
		for (int i = nt_; i < 2 * 192; i += 256) {
			const int hv = i >= 192 ? 1 : 0;
			((uint4*)(ntl + hv * 8192 + 1024))[i - hv * 192] = make_uint4(0, 0, 0, 0);
		}
		float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
		float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
		for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
		const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
		k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
		{
			const float2 t0 = rtab[ni * 32 + nq4 * 2], t1 = rtab[ni * 32 + nq4 * 2 + 1];
			const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
			const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
			k0 = e0; k1 = o0; k2 = e1; k3 = o1;
		}
		const float ik = 1.0f / ksc, iv = 1.0f / vsc;
		const u32 kq = e4m3x4(k0 * ik, k1 * ik, k2 * ik, k3 * ik);
		const u32 vq = e4m3x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
		*(u32*)(p.k_cache + crow * 128 + nhh * HD + nq4 * 4) = kq;
		*(u32*)(p.v_cache + crow * 128 + nhh * HD + nq4 * 4) = vq;
		const int nc = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
		*(u32*)(ntl + ni * 128 + ((nc ^ ni) << 4) + wi) = kq;
		*(u32*)(ntl + 8192 + ni * 128 + ((nc ^ ni) << 4) + wi) = vq;
		fence_async();
		bar_sync(5, 256);
		int lo2[2], hi2[2];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) { lo2[rh] = 0; hi2[rh] = 2 * mt + rh + 1; }
		a8_tile<1, false>(ws, wc, qa, (u32)(NST * SSTG), 0u, tig, 1 + wgi, true, lo2, hi2, sc);
		vpar = 1;
	}
	const int ntp = (npast + 63) >> 6;
	const bool split = 0 && !newb && (ntp & 1);
	const int kend = split ? ntp - 1 : ntp;
#pragma unroll 1
	for (int k = s; k < kend; k += SPH) {
		const int tok0 = 64 * k;
		const int sl = k % NST;
		mbar_wait(mb0 + 8 * sl, (u32)(k / NST) & 1u);
		int lo2[2], hi2[2];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			hi2[rh] = npast - tok0;
			lo2[rh] = max(-1, seq + 2 * mt + rh - window + 1 - (pos0 + tok0));
		}
		const bool need_mask = (tok0 + 64 > npast) || (pos0 + tok0 < seq + (L - 1) - window + 1);
		a8_tile<2, true>(ws, wc, qa, (u32)(sl * SSTG), vpar * VTBUF, tig, 1 + wgi, need_mask, lo2, hi2, sc);
		if (tl == 0) mbar_arrive(mbe + 8 * sl);
		vpar ^= 1u;
	}
	if (split) {
		const int kl = ntp - 1, tok0 = 64 * kl + 32 * s, sl = kl % NST;
		mbar_wait(mb0 + 8 * sl, (u32)(kl / NST) & 1u);
		int lo2[2], hi2[2];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			hi2[rh] = npast - tok0;
			lo2[rh] = max(-1, seq + 2 * mt + rh - window + 1 - (pos0 + tok0));
		}
		a8_tile<1, false>(ws, wc, qa, (u32)(sl * SSTG + 4096 * s), vpar * VTBUF, tig, 1 + wgi, true, lo2, hi2, sc);
		vpar ^= 1u;
	}
	wg_finish(ws);
	float4 A[4];
	float M, Ls;
	{
		const bool s1 = s != 0;
		{
			float4* xo = xch + (h * 2 + s) * 5 * 128 + tl;
#pragma unroll
			for (int k = 0; k < 4; ++k)
				xo[k * 128] = s1 ? make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5])
												 : make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7]);
			xo[4 * 128] = s1 ? make_float4(ws.m[0], ws.o[32], 0.f, 0.f) : make_float4(ws.m[1], ws.o[34], 0.f, 0.f);
		}
		bar_sync(6 + h, 256);
		const float4* xi = xch + (h * 2 + (1 - s)) * 5 * 128 + tl;
		const float4 ml = xi[4 * 128];
		const float m0 = s1 ? ws.m[1] : ws.m[0], l0 = s1 ? ws.o[34] : ws.o[32];
		const float mn = fmaxf(m0, ml.x);
		const float ms = mn == NEG_INF ? 0.f : mn;
		const float a = ex2(m0 - ms), bb = ex2(ml.x - ms);
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			const float4 x = xi[k * 128];
			const float4 y = s1 ? make_float4(ws.o[8 * k + 2], ws.o[8 * k + 6], ws.o[8 * k + 3], ws.o[8 * k + 7])
													: make_float4(ws.o[8 * k], ws.o[8 * k + 4], ws.o[8 * k + 1], ws.o[8 * k + 5]);
			A[k] = make_float4(y.x * a + x.x * bb, y.y * a + x.y * bb, y.z * a + x.z * bb, y.w * a + x.w * bb);
		}
		Ls = l0 * a + ml.y * bb;
		M = mn;
	}
	bar_sync(11, 512);
	{
		const int R = h * 64 + (2 * mt + s) * 8 + g;
		const float inv = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
		u32 hv[8];
#pragma unroll
		for (int k = 0; k < 4; ++k) { hv[2 * k] = wb_h2(A[k].x * inv, A[k].y * inv); hv[2 * k + 1] = wb_h2(A[k].z * inv, A[k].w * inv); }
		unsigned char* my = stage + R * 144 + 32 * tig;
		*(uint4*)my = make_uint4(hv[0], hv[1], hv[2], hv[3]);
		*(uint4*)(my + 16) = make_uint4(hv[4], hv[5], hv[6], hv[7]);
		if (tig == 0) *(float2*)(stage + R * 144 + 128) = make_float2(M, Ls);
	}
#if XDV_RESTRICT
	asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n" ::: "memory");
	asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#else
	asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
	const int o0 = (part * 128) / NS, nrow = ((part + 1) * 128) / NS - o0;
	const int oc4 = tid & 15;
	cl_wait();
	const u32 dof = 2 * (16 * (oc4 & 3) + 4 * (oc4 >> 2));
	uint2 xo[NI][NS];
	float2 mlv[NI];
#pragma unroll
	for (int it = 0; it < NI; ++it) {
		const int orr = (tid >> 4) + 32 * it;
		const bool vit = orr < nrow;
		const u32 pbase = smem_u32(stage) + (u32)((o0 + (vit ? orr : 0)) * 144);
#pragma unroll
		for (int q2 = 0; q2 < NS; ++q2) {
			xo[it][q2] = make_uint2(0u, 0u);
			if (vit) xo[it][q2] = (0 && q2 == part) ? a8_lds2(pbase + dof) : a8_lddsm2(mapa(pbase, (u32)q2) + dof);
		}
		mlv[it] = (0 && oc4 == part) ? a8_ldsf2(pbase + 128, vit)
																			: a8_lddsmf2(mapa(pbase, (u32)(oc4 < NS ? oc4 : 0)) + 128, oc4 < NS && vit);
	}
	float4 acc[NI];
	float ls[NI];
#pragma unroll
	for (int it = 0; it < NI; ++it) {
		float Mx = mlv[it].x;
#pragma unroll
		for (int o = 1; o < 8; o <<= 1) Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, o));
		const float ms = Mx == NEG_INF ? 0.f : Mx;
		const float wv = oc4 < NS ? ex2(mlv[it].x - ms) * mlv[it].y : 0.f;
		acc[it] = make_float4(0.f, 0.f, 0.f, 0.f);
		ls[it] = 0.f;
#pragma unroll
		for (int q2 = 0; q2 < NS; ++q2) {
			const float w = __shfl_sync(0xffffffffu, wv, (lane & 16) + q2);
			const float4 x = wb_f4(xo[it][q2]);
			acc[it].x += w * x.x; acc[it].y += w * x.y; acc[it].z += w * x.z; acc[it].w += w * x.w;
			ls[it] += w;
		}
	}
	cl_arrive_relaxed();
#pragma unroll
	for (int it = 0; it < NI; ++it) {
		const int orr = (tid >> 4) + 32 * it;
		const bool vit = orr < nrow;
		const int orow = o0 + (vit ? orr : 0);
		const int ohq = (orow >> 6) * 8 + (orow & 7), oj = (orow >> 3) & 7;
		float ss = acc[it].x * acc[it].x + acc[it].y * acc[it].y + acc[it].z * acc[it].z + acc[it].w * acc[it].w;
#pragma unroll
		for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
		const float cl_ = __fdividef(ls[it], vsc);
		const float rsn = rsqrtf(ss * (1.0f / HD) + 1e-5f * cl_ * cl_);
		if (vit) {
			const uint2 gq = gq_e2[it];
			const float s0 = wh_lo(gq.x), s1_ = wh_hi(gq.x), s2 = wh_lo(gq.y), s3 = wh_hi(gq.y);
			const float4 a = acc[it];
			*(uint2*)(p.out + (tokb + oj) * (long long)(hq * HD) + ohq * HD + 4 * oc4) =
					make_uint2(bf16x2(a.x * rsn * s0, a.y * rsn * s1_), bf16x2(a.z * rsn * s2, a.w * rsn * s3));
		}
	}
	cl_wait();
}
#define AT8R(NS) \
	extern "C" __global__ void __launch_bounds__(640, 1) attn_at8r_##NS(const Params p) { at8r<NS>(p); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
AT8R(3) AT8R(4)
#undef AT8R
"""



_BF_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
#define HD 64
#define NEG_INF __int_as_float(0xff800000)
#define BF_DST 2
#define BF_SCAP 20480
#define BF_NBK 64
#define BF_SH 16
#define BF_BMAX 256
#define BF_REF 32.f
#define BF_ACS 1040
#ifndef BF_S
#define BF_S 10
#endif
#define BF_E 0
#define BF_TBP 0
#define BF_NK (2 * BF_NBK)
#define BF_TT ((BF_SCAP / 64 + 2 + 15) & ~15)
#define BF_STG 16384
#define BF_TAU 0.75f
__device__ __forceinline__ uint4 ldc4(const void* a) {
	uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ uint2 ldc2(const void* a) {
	uint2 v; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v;
}
struct BFP {
	const u16* qkv; const long long* cache_loc; const int* seq_lens;
	unsigned char* k_cache; unsigned char* v_cache; const float* k_scale; const float* v_scale;
	const int* page_table; u16* out; float* ws; int* cnt; unsigned long long* tr;
	int B, max_pages, qkv_stride, G, hq, nbk, ovh, pad0;
	float sc_log2; int pad1;
};
#define BTR(k) do {} while (0)
#define BTRV(k, v) do {} while (0)
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp4(u32 dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void mbar_init(u32 a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_cp_arrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {
	asm volatile("{\n.reg .pred P1;\nBF_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra BF_DONE;\n"
							 "bra BF_WAIT;\nBF_DONE:\n}\n" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
	u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void reg_fence4(float (&r)[4]) {
#pragma unroll
	for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int ACC> __device__ __forceinline__ void wg_ss8(float (&d)[4], u64 a, u64 b) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(a), "l"(b));
}
template <int ACC> __device__ __forceinline__ void wg_rs8(float (&d)[4], const u32 (&a)[4], u64 b) {
	if (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void sts16(u32 addr, u32 v) { asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(addr), "h"((u16)v) : "memory"); }
__device__ __forceinline__ void sts64(u32 addr, u32 a, u32 b) { asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(addr), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ bool bar_or(int id, int n, bool v) {
	u32 r;
	asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, %2, %3, p;\nselp.u32 %0, 1, 0, q;\n}\n"
							 : "=r"(r) : "r"((u32)v), "r"(id), "r"(n) : "memory");
	return r != 0;
}
struct DS { float o[2][4]; float l[2][2]; float m[2][2]; };
__device__ __forceinline__ void dec_init(DS& s) {
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int i = 0; i < 4; ++i) s.o[h][i] = 0.f;
		s.l[h][0] = s.l[h][1] = 0.f;
		s.m[h][0] = s.m[h][1] = NEG_INF;
	}
}
__device__ __forceinline__ void ds_swap(DS& a, DS& b) {
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int i = 0; i < 4; ++i) { const float t = a.o[h][i]; a.o[h][i] = b.o[h][i]; b.o[h][i] = t; }
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			float t = a.l[h][e]; a.l[h][e] = b.l[h][e]; b.l[h][e] = t;
			t = a.m[h][e]; a.m[h][e] = b.m[h][e]; b.m[h][e] = t;
		}
	}
}
struct BFNop { __device__ __forceinline__ void operator()() const {} };
template <class F, class F2 = BFNop>
__device__ __forceinline__ void dec_tile(DS& s, u32 st, u32 vofs, u64 qd, u32 pt, float* xl, int wl, int g, int q, int lane,
																				 int barid, bool need_mask, bool v1, bool v2, float sc, F after_vote, F2 in_qk = F2()) {
	float sa[2][4];
	const u64 kd = gdesc(st, 16, 1024, 1);
	wg_fence();
	wg_ss8<0>(sa[0], kd, qd);
	wg_ss8<1>(sa[0], kd + 2, qd + 16);
	wg_ss8<0>(sa[1], kd + 4, qd + 32);
	wg_ss8<1>(sa[1], kd + 6, qd + 48);
	wg_commit();
	u32 va[2][2][4];
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int ks = 0; ks < 2; ++ks) {
			u32 x0, x1, x2, x3;
			ldsm4t(st + vofs + (32 * ks + lane) * 128 + (((4 * h + wl) ^ (lane & 7)) << 4), x0, x1, x2, x3);
			va[h][ks][0] = prmt(x0, x1, 0x6240); va[h][ks][1] = prmt(x0, x1, 0x7351);
			va[h][ks][2] = prmt(x2, x3, 0x6240); va[h][ks][3] = prmt(x2, x3, 0x7351);
		}
	in_qk();
	wg_wait<0>();
	reg_fence4(sa[0]); reg_fence4(sa[1]);
	if (need_mask) {
		if (!v1) { sa[0][0] = sa[0][1] = sa[1][0] = sa[1][1] = NEG_INF; }
		if (!v2) { sa[0][2] = sa[0][3] = sa[1][2] = sa[1][3] = NEG_INF; }
	}
	float mx[2][2], neg[2][2];
	bool ex = false;
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			mx[h][e] = fmaxf(sa[h][e], sa[h][e + 2]);
			ex |= fmaf(mx[h][e], sc, -s.m[h][e]) > BF_TAU;
			neg[h][e] = 8.f - (s.m[h][e] == NEG_INF ? 0.f : s.m[h][e]);
		}
	float ps[2][2];
	auto make_p = [&]() {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const float p0 = ex2(fmaf(sa[h][0], sc, neg[h][0])), p1 = ex2(fmaf(sa[h][1], sc, neg[h][1]));
			const float p2 = ex2(fmaf(sa[h][2], sc, neg[h][0])), p3 = ex2(fmaf(sa[h][3], sc, neg[h][1]));
			ps[h][0] = p0 + p2; ps[h][1] = p1 + p3;
			const u32 base = pt + h * 512 + wl * 128 + 2 * q * 16 + 2 * g;
			sts16(base, e4m3x2(p0, p2));
			sts16(base + 16, e4m3x2(p1, p3));
		}
	};
	make_p();
	fence_async();
	const bool any = bar_or(barid, 128, ex);
	after_vote();
	if (any) {
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				float v = mx[h][e];
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
				v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
				mx[h][e] = v;
			}
		if (g == 0) *(float4*)(xl + wl * 16 + 4 * q) = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
		bar_sync(barid, 128);
		float4 tm = *(const float4*)(xl + 4 * q);
#pragma unroll
		for (int w2 = 1; w2 < 4; ++w2) {
			const float4 x = *(const float4*)(xl + w2 * 16 + 4 * q);
			tm.x = fmaxf(tm.x, x.x); tm.y = fmaxf(tm.y, x.y); tm.z = fmaxf(tm.z, x.z); tm.w = fmaxf(tm.w, x.w);
		}
		const float tmv[2][2] = {{tm.x, tm.y}, {tm.z, tm.w}};
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const float mnew = fmaxf(s.m[h][e], tmv[h][e] * sc);
				const float ms = mnew == NEG_INF ? 0.f : mnew;
				const float alpha = ex2(s.m[h][e] - ms);
				s.m[h][e] = mnew;
				neg[h][e] = 8.f - ms;
				s.o[h][e] *= alpha; s.o[h][e + 2] *= alpha; s.l[h][e] *= alpha;
			}
		make_p();
		fence_async();
		bar_sync(barid, 128);
	}
#pragma unroll
	for (int h = 0; h < 2; ++h) { s.l[h][0] += ps[h][0]; s.l[h][1] += ps[h][1]; }
	float t[2][4];
	const u64 pd = gdesc(pt, 128, 256, 0);
	wg_fence();
	wg_rs8<0>(t[0], va[0][0], pd);
	wg_rs8<1>(t[0], va[0][1], pd + 16);
	wg_rs8<0>(t[1], va[1][0], pd + 32);
	wg_rs8<1>(t[1], va[1][1], pd + 48);
	wg_commit();
	wg_wait<0>();
	reg_fence4(t[0]); reg_fence4(t[1]);
#pragma unroll
	for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int i = 0; i < 4; ++i) s.o[h][i] += t[h][i];
}
__device__ __forceinline__ long long bf_fdiv(long long a, long long d) { return (long long)((double)a / (double)d); }
__device__ __forceinline__ int bf_cof(long long u, long long NU, int G) { return (int)bf_fdiv((u + 1) * G - 1, NU); }
__device__ __forceinline__ long long bf_c0(int c, long long NU, int G) { return bf_fdiv((long long)c * NU, G); }
extern "C" __global__ void __launch_bounds__(512, 1) bf3(const BFP p) {
	constexpr int NL = 3, R = 16, DST = BF_DST, NT = 512, S = BF_S;
	extern __shared__ __align__(1024) unsigned char smem[];
	const u32 sb0 = smem_u32(smem);
	const u32 rb = (sb0 + 1023u) & ~1023u;
	unsigned char* ring = smem + (rb - sb0);
	unsigned char* qtb = ring + S * BF_STG;
	unsigned char* ptb = qtb + 2048;
	u16* S16 = (u16*)(ptb + NL * 1024);
	int* hist = (int*)(S16 + BF_SCAP + 64);
	int* curs = hist + BF_NK;
	int* bst = curs + BF_NK;
	int* bs2 = bst + BF_NBK + 4;
	unsigned char* tfb = (unsigned char*)(bs2 + BF_NBK);
	unsigned char* tb = tfb + BF_TT;
	float* xb = (float*)(tb + BF_TT);
	float* xlx = (float*)(ring + 2 * NL * R * HD * 4);
	float* mM = xlx + 2 * NL * 64;
	u16* gsm = (u16*)(xb + NL * 64);
	long long* pre = (long long*)(gsm + 2 * R * HD);
	int* sq = (int*)(pre + BF_BMAX + 1);
	int* misc = sq + BF_BMAX;
	unsigned long long* mbf = (unsigned long long*)(misc + 32);
	u32* Elist = (u32*)(mbf + 2 * S);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
	const int li = warp >> 2, wl = warp & 3, barid = 1 + li;
	const int c = blockIdx.x, G = p.G, B = p.B;
	BTR(0);
	if (warp == 0) {
		long long run_ = 0;
#pragma unroll 1
		for (int b0 = 0; b0 < B; b0 += 32) {
			const int b = b0 + lane;
			long long u = 0;
			if (b < B) {
				const int s = __ldg(p.seq_lens + b);
				sq[b] = s;
				u = (long long)s + 1 + p.ovh;
			}
			long long x = u;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { const long long y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
			if (b < B) pre[b] = run_ + x - u;
			run_ += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) pre[B] = run_;
	}
	const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
	__syncthreads();
	BTR(1);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const long long NU = pre[B];
	const long long c0 = bf_c0(c, NU, G), c1 = bf_c0(c + 1, NU, G);
	if (c0 >= c1) return;
	int bb = 0;
	{
		int cnt_ = 0;
#pragma unroll 1
		for (int b0 = 1; b0 < B; b0 += 32) {
			const int q = b0 + lane;
			cnt_ += __popc(__ballot_sync(0xffffffffu, q < B && pre[q] <= c0));
		}
		bb = cnt_;
	}
	const int b_first = bb;
	const float sc = p.sc_log2 * ksc;
	const u32 ptl = smem_u32(ptb) + li * 1024;
	float* xl = xb + li * 64;
	const int part_ = lane & 15, isv_ = part_ >> 3, ch_ = part_ & 7, tl0 = lane >> 4;
	const unsigned char* gsrc = (isv_ ? p.v_cache : p.k_cache) + ch_ * 16;
	u32 doff[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) {
		const int tk = wl * 16 + tl0 + 2 * j;
		doff[j] = isv_ * (BF_STG / 2) + tk * 128 + ((ch_ ^ (tk & 7)) << 4);
	}
	const int nbk = p.nbk, nk = 2 * nbk;
	DS dsA, dsB;
	dec_init(dsA); dec_init(dsB);
	int cur = 0;
	int sidx = 0;
	long long ua = -1;
#pragma unroll 1
	for (int pass = 0; ; ++pass) {
		if (pass) __syncthreads();
		int pb[2] = {0, 0}, pslot[2] = {0, 0}, pfirst[2] = {0, 0}, plast[2] = {0, 0};
		long long pu0[2] = {0, 0}, pu1[2] = {0, 0};
		int np = 0, nrows = 0;
#pragma unroll 1
		while (np < 2 && bb < B && pre[bb] < c1) {
			const long long P0 = pre[bb] + p.ovh;
			const long long s0 = max(c0, P0) - P0, s1 = min(c1, pre[bb + 1]) - P0;
			if (s1 <= s0) { ++bb; continue; }
			const long long a = ua < 0 ? s0 : ua;
			const int room = BF_SCAP - nrows;
			if (room <= 0) break;
			const long long e = min(s1, a + room);
			if (np == 0) { pb[0] = bb; pslot[0] = sidx & 1; pfirst[0] = (a == s0); plast[0] = (e == s1); pu0[0] = a; pu1[0] = e; }
			else { pb[1] = bb; pslot[1] = sidx & 1; pfirst[1] = (a == s0); plast[1] = (e == s1); pu0[1] = a; pu1[1] = e; }
			nrows += (int)(e - a);
			++np;
			if (e == s1) { ++bb; ++sidx; ua = -1; } else { ua = e; break; }
		}
		if (np == 0) break;
		const int n0 = (int)(pu1[0] - pu0[0]);
		BTRV(9, nrows);
		uint4 qx = make_uint4(0, 0, 0, 0), gx = make_uint4(0, 0, 0, 0);
		uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
		long long crow = 0;
		const bool qown = li < np && (li == 0 ? pfirst[0] : pfirst[1]);
		const int wk = warp - 10;
		const bool nown = wk >= 0 && wk < np && (wk == 0 ? (plast[0] && pu1[0] == (long long)sq[pb[0]] + 1)
																										: (plast[1] && pu1[1] == (long long)sq[pb[1]] + 1));
		if (qown) {
			const int b = li == 0 ? pb[0] : pb[1], tl = tid & 127;
			qx = ldc4((const uint4*)(p.qkv + (long long)b * p.qkv_stride + (long long)(tl >> 3) * HD + (tl & 7) * 8));
			gx = ldc4((const uint4*)(p.qkv + (long long)b * p.qkv_stride + (long long)(p.hq + 4) * HD + tl * 8));
		}
		if (nown) {
			const int b = wk == 0 ? pb[0] : pb[1], nhh = lane >> 4, nq4 = lane & 15;
			const u16* row = p.qkv + (long long)b * p.qkv_stride;
			kraw = ldc2((const uint2*)(row + (long long)(p.hq + nhh) * HD + nq4 * 4));
			vraw = ldc2((const uint2*)(row + (long long)(p.hq + 2 + nhh) * HD + nq4 * 4));
			crow = __ldg(p.cache_loc + b);
		}
		asm volatile("" ::: "memory");
		for (int i = tid; i < BF_NK; i += NT) hist[i] = 0;
		const u32 mfull = smem_u32(mbf), mempty = mfull + 8 * S;
		if (tid == 0) {
			misc[15] = 0;
			misc[14] = 0;
			for (int q = 0; q < S; ++q) { mbar_init(mfull + 8 * q, 128); mbar_init(mempty + 8 * q, 1); }
			asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		}
		__syncthreads();
		int* rawS = (int*)ring;
		const long long sk0 = (long long)pb[0] * p.max_pages + pu0[0], sk1 = (long long)pb[1] * p.max_pages + pu0[1];
		const int d0 = (int)(sk0 & 3), d1 = ((d0 + n0 + 3) & ~3) + (int)(sk1 & 3);
		const int CAPE = 0, kfirst = 0;
#pragma unroll 1
		for (int k = 0; k < np; ++k) {
			const long long sk = k ? sk1 : sk0;
			const int dk = k ? d1 : d0, nkk = k ? nrows - n0 : n0;
			const int hd = min(nkk, (int)((4 - (sk & 3)) & 3));
			const int nb16 = (nkk - hd) >> 2;
			const int tl_ = nkk - hd - 4 * nb16;
			const u32 dbase = smem_u32(rawS + dk);
			for (int q = tid; q < nb16; q += NT) cp16(dbase + 4 * (hd + 4 * q), p.page_table + sk + hd + 4 * q, 16);
			if (tid < hd) cp4(dbase + 4 * tid, p.page_table + sk + tid);
			if (tid >= 64 && tid < 64 + tl_) cp4(dbase + 4 * (hd + 4 * nb16 + tid - 64), p.page_table + sk + hd + 4 * nb16 + tid - 64);
		}
		cp_commit();
		auto own = [&](int tx, int nx, auto&& fn4, auto&& fn1) {
#pragma unroll 1
			for (int k = 0; k < np; ++k) {
				const long long sk = k ? sk1 : sk0;
				const int dk = k ? d1 : d0, nkk = k ? nrows - n0 : n0, sl = k ? pslot[1] : pslot[0];
				const int hd = min(nkk, (int)((4 - (sk & 3)) & 3));
				const int nb16 = (nkk - hd) >> 2;
				const int tl_ = nkk - hd - 4 * nb16;
#pragma unroll 1
				for (int q = tx; q < nb16; q += nx) {
					const int ri = dk + hd + 4 * q;
					fn4(*(const int4*)(rawS + ri), ri, sl);
				}
				if (tx < hd) fn1(rawS[dk + tx], dk + tx, sl);
				if (tx >= 64 && tx < 64 + tl_) fn1(rawS[dk + hd + 4 * nb16 + tx - 64], dk + hd + 4 * nb16 + tx - 64, sl);
			}
		};
		auto keyof = [&](int r, int sl) -> int { const int bk = r >> BF_SH; return 2 * bk + (sl ^ (bk & 1)); };
		if (pfirst[0]) { if (pslot[0] == cur) dec_init(dsA); else dec_init(dsB); }
		if (np > 1 && pfirst[1]) { if (pslot[1] == cur) dec_init(dsA); else dec_init(dsB); }
		if (qown) {
			const int s = li == 0 ? pslot[0] : pslot[1], tl = tid & 127, qr = tl >> 3, qk = tl & 7;
			float f[8] = {bf2f(qx.x & 0xffff), bf2f(qx.x >> 16), bf2f(qx.y & 0xffff), bf2f(qx.y >> 16),
										bf2f(qx.z & 0xffff), bf2f(qx.z >> 16), bf2f(qx.w & 0xffff), bf2f(qx.w >> 16)};
			float ss = 0.f;
#pragma unroll
			for (int e2 = 0; e2 < 8; ++e2) ss += f[e2] * f[e2];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
			for (int e2 = 0; e2 < 8; ++e2) f[e2] *= rs;
			sts64(smem_u32(qtb) + s * 1024 + (qr >> 3) * 512 + (qk >> 1) * 128 + (qr & 7) * 16 + (qk & 1) * 8,
						e4m3x4(f[0], f[1], f[2], f[3]), e4m3x4(f[4], f[5], f[6], f[7]));
			*(uint4*)(gsm + s * R * HD + tl * 8) = gx;
		}
		if (nown) {
			const int nhh = lane >> 4, nq4 = lane & 15;
			float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
			float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
			for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
			const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
			const float ik = 1.0f / ksc, iv = 1.0f / vsc;
			const u32 kq = e4m3x4(k0 * rs * ik, k1 * rs * ik, k2 * rs * ik, k3 * rs * ik);
			const u32 vq = e4m3x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
			*(u32*)(p.k_cache + crow * 128 + nhh * HD + nq4 * 4) = kq;
			*(u32*)(p.v_cache + crow * 128 + nhh * HD + nq4 * 4) = vq;
			__threadfence();
		}
		BTR(12);
		cp_wait_all();
		BTR(2);
		auto rawof = [&](int i) -> int { return rawS[i < n0 ? d0 + i : d1 + i - n0]; };
		int ecnt = 0;
		own(tid, NT, [&](int4 v, int, int sl) {
			const int k0 = keyof(v.x, sl), k1 = keyof(v.y, sl), k2 = keyof(v.z, sl), k3 = keyof(v.w, sl);
			atomicAdd(hist + k0, 1); atomicAdd(hist + k1, 1); atomicAdd(hist + k2, 1); atomicAdd(hist + k3, 1);
			if (BF_E && sl == kfirst) ecnt += ((u32)v.x < (1u << BF_SH)) + ((u32)v.y < (1u << BF_SH)) + ((u32)v.z < (1u << BF_SH)) + ((u32)v.w < (1u << BF_SH));
		}, [&](int r, int, int sl) {
			const int k0 = keyof(r, sl);
			atomicAdd(hist + k0, 1);
			if (BF_E && sl == kfirst) ecnt += (u32)r < (1u << BF_SH);
		});
		__syncthreads();
		BTR(3);
		const int nE = BF_E ? min(CAPE >> 6, hist[kfirst] >> 6) : 0;
		const int nsr = nrows, ns = (nsr + 63) >> 6;
		const int ntot = ns;
		const int eoff = nE ? S - nE : 0;
		auto stg = [&](int t, int& k) -> int { const int s_ = (t + eoff) % S; k = (t + eoff) / S - (s_ < eoff ? 1 : 0); return s_; };
		auto issue = [&](int s, int xb, int lim, auto&& rowf) {
			const int x0 = xb + wl * 16, x = x0 + (lane & 15);
			const u32 myr = x < lim ? rowf(x) : 0u;
			const int rem = lim - (x0 + tl0);
			const u32 sbase = rb + s * BF_STG;
#pragma unroll
			for (int jj = 0; jj < 8; ++jj) {
				const u32 r = __shfl_sync(0xffffffffu, myr, tl0 + 2 * jj);
				cp16(sbase + doff[jj & 3] + (jj >> 2) * 1024, gsrc + (unsigned long long)r * 128u, 2 * jj < rem ? 16 : 0);
			}
			mbar_cp_arrive(mfull + 8 * s);
		};
		if (warp == 0) {
			const int q0 = 4 * lane;
			const int4 c4 = q0 < nk ? *(const int4*)(hist + q0) : make_int4(0, 0, 0, 0);
			const int t4 = c4.x + c4.y + c4.z + c4.w;
			int xr = t4;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { const int yr = __shfl_up_sync(0xffffffffu, xr, o); if (lane >= o) xr += yr; }
			const int b0 = xr - t4, b1 = b0 + c4.x, b2 = b1 + c4.y, b3 = b2 + c4.z;
			if (q0 < nk) { curs[q0] = b0; curs[q0 + 1] = b1; bst[q0 >> 1] = b0; bs2[q0 >> 1] = b1; }
			if (q0 + 2 < nk) { curs[q0 + 2] = b2; curs[q0 + 3] = b3; bst[(q0 >> 1) + 1] = b2; bs2[(q0 >> 1) + 1] = b3; }
			if (lane == 31) bst[nbk] = xr;
		}
		__syncthreads();
		BTR(14);
		if (li == NL && nE) {
#pragma unroll 1
			for (int t = 0; t < nE; ++t) { int k_; const int s = stg(t, k_); issue(s, 64 * t, 64 * nE, [&](int x) { return (u32)S16[x]; }); }
		}
		for (int t = BF_TBP ? tid - NL * 128 : tid; t < ns; t += BF_TBP ? 128 : NT) {
			const int x0 = 64 * t, x1 = min(64 * t + 64, nsr) - 1;
			int lo = 0, hi = nbk - 1;
			while (lo < hi) { const int md = (lo + hi + 1) >> 1; if (bst[md] <= x0) lo = md; else hi = md - 1; }
			tb[t] = (unsigned char)lo;
			u32 f = 0;
			for (int k = lo; k < nbk && bst[k] <= x1; ++k) {
				const int s0 = k & 1;
				if (bs2[k] > max(bst[k], x0)) f |= 1u << s0;
				if (bst[k + 1] > max(bs2[k], x0) && bs2[k] <= x1) f |= 1u << (s0 ^ 1);
			}
			tfb[t] = (unsigned char)f;
		}
		BTR(15);
		if (!BF_TBP || li < NL) own(BF_TBP ? tid : tid, BF_TBP ? NL * 128 : NT, [&](int4 v, int, int sl) {
			const bool a0 = !BF_E || keyof(v.x, sl) != kfirst, a1 = !BF_E || keyof(v.y, sl) != kfirst;
			const bool a2 = !BF_E || keyof(v.z, sl) != kfirst, a3 = !BF_E || keyof(v.w, sl) != kfirst;
			int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
			if (a0) p0 = atomicAdd(curs + keyof(v.x, sl), 1);
			if (a1) p1 = atomicAdd(curs + keyof(v.y, sl), 1);
			if (a2) p2 = atomicAdd(curs + keyof(v.z, sl), 1);
			if (a3) p3 = atomicAdd(curs + keyof(v.w, sl), 1);
			if (a0) S16[p0] = (u16)(v.x & 0xffff);
			if (a1) S16[p1] = (u16)(v.y & 0xffff);
			if (a2) S16[p2] = (u16)(v.z & 0xffff);
			if (a3) S16[p3] = (u16)(v.w & 0xffff);
		}, [&](int r, int, int sl) {
			if (BF_E && keyof(r, sl) == kfirst) return;
			const int pos = atomicAdd(curs + keyof(r, sl), 1);
			S16[pos] = (u16)(r & 0xffff);
		});
		__syncthreads();
		BTR(4);
		auto rowof = [&](int t, int x) -> u32 {
			int k = tb[t];
			while (bst[k + 1] <= x) ++k;
			return ((u32)k << BF_SH) | (u32)S16[x];
		};
		auto slotof = [&](int t, int x) -> int {
			int k = tb[t];
			while (bst[k + 1] <= x) ++k;
			return (x >= bs2[k] ? 1 : 0) ^ (k & 1);
		};
		if (li == NL) {
#pragma unroll 1
			for (int t = nE; t < ntot; ++t) {
				int k_;
				const int s = stg(t, k_), j = t;
				if (t >= S) mbar_wait(mempty + 8 * s, (k_ - 1) & 1);
				issue(s, 64 * j, nsr, [&](int x) { return rowof(j, x); });
			}
			cp_wait_all();
		} else {
#pragma unroll 1
			for (;;) {
				if ((tid & 127) == 0) misc[16 + li] = atomicAdd(misc + 15, 1);
				bar_sync(barid, 128);
				const int t = misc[16 + li];
				if (t >= ntot) break;
				int k_;
				const int s = stg(t, k_);
				const int j = t, lim = nsr;
				const int nv = min(64, lim - 64 * j);
				const u32 f = tfb[j];
				mbar_wait(mfull + 8 * s, k_ & 1);
				fence_async();
				const u32 st = rb + s * BF_STG;
				const bool two = f == 3u;
				const int i1 = 64 * j + 16 * wl + g, i2 = i1 + 8;
				int s1 = 2, s2 = 2;
				if (two) { s1 = i1 < lim ? slotof(j, i1) : 2; s2 = i2 < lim ? slotof(j, i2) : 2; }
				const int sf = (f & 1u) ? 0 : 1;
				if (sf != cur) { ds_swap(dsA, dsB); cur = sf; }
				dec_tile(dsA, st, (u32)(BF_STG / 2), gdesc(smem_u32(qtb) + cur * 1024, 128, 256, 0), ptl, xl, wl, g, tig, lane, barid,
								 two || nv < 64, two ? s1 == cur : i1 < lim, two ? s2 == cur : i2 < lim, sc,
								 [&]() { if (!two && (tid & 127) == 0) mbar_arrive(mempty + 8 * s); });
				if (two) {
					ds_swap(dsA, dsB); cur ^= 1;
					dec_tile(dsA, st, (u32)(BF_STG / 2), gdesc(smem_u32(qtb) + cur * 1024, 128, 256, 0), ptl, xl, wl, g, tig, lane, barid,
									 true, s1 == cur, s2 == cur, sc, [&]() { if ((tid & 127) == 0) mbar_arrive(mempty + 8 * s); });
				}
			}
		}
		BTR(5);
		int fmask = 0;
#pragma unroll
		for (int k = 0; k < 2; ++k) {
			if (li >= NL || k >= np || !plast[k]) continue;
			fmask |= 1 << k;
			const int b = k ? pb[1] : pb[0], s = k ? pslot[1] : pslot[0];
			const DS d = s == cur ? dsA : dsB;
			float* ac = p.ws + (long long)b * BF_ACS;
#pragma unroll
			for (int h = 0; h < 2; ++h)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int r = h * 8 + 2 * tig + e;
					const float m = d.m[h][e], f = m == NEG_INF ? 0.f : ex2(m - 8.f - BF_REF);
					asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(ac + r * HD + 16 * wl + 2 * g), "f"(d.o[h][e] * f), "f"(d.o[h][e + 2] * f) : "memory");
					float ls = d.l[h][e];
					ls += __shfl_xor_sync(0xffffffffu, ls, 4);
					ls += __shfl_xor_sync(0xffffffffu, ls, 8);
					ls += __shfl_xor_sync(0xffffffffu, ls, 16);
					if (g == 0) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(ac + R * HD + r), "f"(ls * f) : "memory");
				}
		}
		if (fmask) {
			bar_sync(barid, 128);
			if ((tid & 127) == 0) {
				__threadfence();
				int lm = 0, old0 = 0, old1 = 0;
				if (fmask & 1) old0 = atomicAdd(p.cnt + pb[0], 1);
				if (fmask & 2) old1 = atomicAdd(p.cnt + pb[1], 1);
#pragma unroll
				for (int k = 0; k < 2; ++k)
					if (fmask & (1 << k)) {
						const int b = k ? pb[1] : pb[0];
						const int cf = bf_cof(pre[b] + p.ovh, NU, G), cl = bf_cof(pre[b + 1] - 1, NU, G);
						if ((k ? old1 : old0) == NL * (cl - cf + 1) - 1) lm |= 1 << k;
					}
				if (lm) __threadfence();
				misc[20 + li] = lm;
			}
			bar_sync(barid, 128);
			const int lm = misc[20 + li];
#pragma unroll
			for (int k = 0; k < 2; ++k) {
				if (!(lm & (1 << k))) continue;
				const int b = k ? pb[1] : pb[0], s = k ? pslot[1] : pslot[0];
				float* ac = p.ws + (long long)b * BF_ACS;
				const int tl = tid & 127, r = tl >> 3, d8 = (tl & 7) * 8;
				float* ap = ac + r * HD + d8;
				const float4 x0 = __ldcg((const float4*)ap), x1 = __ldcg((const float4*)(ap + 4));
				const float L = __ldcg(ac + R * HD + r);
				*(float4*)ap = make_float4(0.f, 0.f, 0.f, 0.f);
				*(float4*)(ap + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
				const float inv = __fdividef(vsc, L);
				float v[8] = {x0.x * inv, x0.y * inv, x0.z * inv, x0.w * inv, x1.x * inv, x1.y * inv, x1.z * inv, x1.w * inv};
				float ss = 0.f;
#pragma unroll
				for (int q = 0; q < 8; ++q) ss += v[q] * v[q];
				ss += __shfl_xor_sync(0xffffffffu, ss, 1);
				ss += __shfl_xor_sync(0xffffffffu, ss, 2);
				ss += __shfl_xor_sync(0xffffffffu, ss, 4);
				const float rs = rsqrtf(ss * (1.0f / HD) + 1e-5f);
				const uint4 gr = *(const uint4*)(gsm + s * R * HD + r * HD + d8);
				const u32 gw[4] = {gr.x, gr.y, gr.z, gr.w};
				u32 ow[4];
#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const float y0 = __fdividef(v[2 * q] * rs, 1.f + __expf(-bf2f(gw[q] & 0xffff)));
					const float y1 = __fdividef(v[2 * q + 1] * rs, 1.f + __expf(-bf2f(gw[q] >> 16)));
					ow[q] = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
				}
				*(uint4*)(p.out + (long long)b * (p.hq * HD) + r * HD + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
				bar_sync(barid, 128);
				if ((tl & 7) == 0) ac[R * HD + r] = 0.f;
				if (tl == 0) p.cnt[b] = 0;
			}
		}
		BTR(6);
	}
}
"""
_BF_DEFS = [d for d in "".split(",") if d]
_BF_DD = dict((d.split("=") + ["1"])[:2] for d in _BF_DEFS)
_BF_OFF = "BF_OFF" in _BF_DD
_BF_DST = int(_BF_DD.get("BF_DST", "2"))
_BF_SCAP = int(_BF_DD.get("BF_SCAP", "20480"))
_BF_NBK = int(_BF_DD.get("BF_NBK", "64"))
_BF_NK = 2 * _BF_NBK
_BF_NT = _BF_SCAP // 64 + 2
_BF_TT = (_BF_SCAP // 64 + 2 + 15) & ~15
_BF_BMAX = int(_BF_DD.get("BF_BMAX", "256"))
_BF_NL = int(_BF_DD.get("BF_NL", "4"))
_BF_SMEM = 1024 + _BF_NL * _BF_DST * 16384 + 2048 + _BF_NL * 1024 + 2 * (_BF_SCAP + 64) + 2 * _BF_NK * 4 \
	+ (2 * _BF_NBK + 4) * 4 + 2 * _BF_TT + 4 * 64 * 4 + 2 * 16 * 64 * 2 + (_BF_BMAX + 1) * 8 + _BF_BMAX * 4 + 32 * 4
_BF_KERN = _BF_DD.get("BF_KERN", "bf3")
_BF_S = int(_BF_DD.get("BF_S", "10"))
_BF_S2 = 7    # (AT7) ring stages for batches <= _BF_SB (d16f measured best at 7; d32f wants 10)
_BF_SB = 20


def _bf3_smem(S):
	return 1024 + max(S * 16384, (_BF_SCAP + 8) * 4) + 2048 + 4 * 1024 + 2 * (_BF_SCAP + 64) + 2 * _BF_NK * 4 \
		+ (2 * _BF_NBK + 4) * 4 + 2 * _BF_TT + 4 * 64 * 4 + 2 * 16 * 64 * 2 + (_BF_BMAX + 1) * 8 + _BF_BMAX * 4 + 32 * 4 + 16 * S \
		+ 8 * 64 * 4


if _BF_KERN == "bf3":
	_BF_NL = 4
	_BF_SMEM = _bf3_smem(_BF_S)
_BF_OVH = int(_BF_DD.get("BF_OVH", "1536"))
_BF_BMIN = int(_BF_DD.get("BF_BMIN", "8"))
_BF_MOD = None
_BF_MOD2 = None
_BF_NSM = None
_BF_WS = {}


def _dl_build_bf(s2=False):
	global _BF_MOD, _BF_MOD2, _BF_NSM
	_BF_NSM = torch.cuda.get_device_properties(0).multi_processor_count
	if s2:
		if _BF_MOD2 is None:
			_BF_MOD2 = _Nvrtc(_BF_SRC, "bf.cu", ["-default-device", f"-DBF_S={_BF_S2}"])
	elif _BF_MOD is None:
		_BF_MOD = _Nvrtc(_BF_SRC, "bf.cu", ["-default-device"])


def _dl_build_bf2():
	_dl_build_bf(True)


def _bf_ws(device):
	key = str(device)
	w = _BF_WS.get(key)
	if w is None:
		w = (torch.zeros(max(_BF_NSM * 2 * 1056, 256 * 1040), dtype=torch.float32, device=device),
			 torch.zeros(1024, dtype=torch.int32, device=device),
			 torch.zeros(_BF_NSM * 64, dtype=torch.int64, device=device))
		_BF_WS[key] = w
	return w



def _bf_ok(data):
	cfg = data["config"]
	if _BF_MOD is None or cfg["q_len"] != 1 or cfg["window"] or cfg["rope_theta"] or cfg["page_size"] != 1:
		return False
	if cfg["head_dim"] != 64 or cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16:
		return False
	B = cfg["batch"]
	if B < _BF_BMIN or B > _BF_BMAX:
		return False
	rows = data["k_cache"].numel() // 128
	return (rows + 65535) >> 16 <= _BF_NBK and _BF_SMEM <= 232448



def _bf_kernel_fn(data):
	cfg = data["config"]
	B = cfg["batch"]
	qkv = data["qkv"]
	dev = qkv.device
	pt = data["page_table"]
	out = torch.empty((B, 1, 16 * 64), dtype=torch.bfloat16, device=dev)
	ws, cnt, tr = _bf_ws(dev)
	rows = data["k_cache"].numel() // 128
	args = b"".join(struct.pack("Q", t.data_ptr()) for t in (
		qkv, data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
		pt, out, ws, cnt, tr))
	args += struct.pack("iiiiiiii", B, pt.shape[1], qkv.shape[-1], _BF_NSM, 16, (rows + 65535) >> 16, _BF_OVH, 0)
	args += struct.pack("fi", cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), 0)
	if _BF_MOD2 is not None and B <= _BF_SB:
		_BF_MOD2.run(_BF_KERN, (_BF_NSM, 1), _BF_NL * 128, _bf3_smem(_BF_S2), args, pdl=_pdl(B))
	else:
		_BF_MOD.run(_BF_KERN, (_BF_NSM, 1), _BF_NL * 128, _BF_SMEM, args, pdl=_pdl(B))
	return out



def _decode_attention7(data, state, qkv):
	cfg = data["config"]
	xe_data = dict(data, qkv=qkv)
	if _xg5_ok(xe_data):
		return _xg5_kernel_fn(xe_data).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	if _xb1_ok(xe_data):
		return _xb1_kernel_fn(xe_data).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	if _dl_xd_ok(cfg):
		return _xd_kernel_fn(xe_data).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	if _xe_ok(xe_data):
		return _xe_kernel_fn(xe_data).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	if _bf_ok(xe_data):
		return _bf_kernel_fn(xe_data).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	k80 = _k80_plan(cfg, data["page_table"].shape[1], xe_data)
	if k80 is not None:
		return _k80_run(xe_data, k80).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
					"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
					"k_scale": data["k_scale"], "v_scale": data["v_scale"]}, _pdl(cfg["batch"] * cfg["q_len"]))
	return out.view(cfg["batch"] * cfg["q_len"], Q_DIM)


_GUARDS = []


def _guarded(t):
	nbytes = t.numel() * t.element_size()
	words = (nbytes + 3) // 4
	full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
	full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
	v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
	_GUARDS.append((full, words))
	return v


def _check_guards():
	torch.cuda.synchronize()
	for full, words in _GUARDS:
		bad = int((full[words:] != SCRATCH_SENTINEL).sum())
		if bad:
			raise RuntimeError(f"a component kernel wrote {bad} words past a {words * 4}-byte buffer")


def _attn_selftest(st):
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4242)
	nq = st["qkv"].shape[0]
	for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1),
								 (0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1),
								 (0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1),
								 (2048, 1, 4, 3000, 64), (0, 8, 4, 3000, 64)):
		cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P,
				   window=window, rope_theta=ROPE_THETA if window else 0.0, qk_scale_factor=5.4730064863875,
				   sm_scale=0.125)
		seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
		per = (ctx + L + P - 1) // P
		pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
		pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
		loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
		kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
		vc = torch.zeros_like(kc)
		qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		_decode_attention7({"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc, "v_cache": vc,
							"page_table": pt, "k_scale": one, "v_scale": one}, st, qkv)


AUD_QL = True
AUD_XG5_MIN = 256


def _aud_ql_ok(data, cfg):
	L = cfg["q_len"]
	return AUD_QL and 2 <= L <= 64 and L != 8 and _supported7(dict(cfg, q_len=1)) and _att_fits7(data, cfg)


def _aud_attn_split(data, state, qkv):
	"""q_len not 1 / 8: the block as q_len-8 sub-blocks, then single tokens, each through the verify / decode attention
	kernels with seq_lens advanced by the tokens before it (stream-ordered, a plain copy kernel between launches, so each
	sees the cache rows the earlier ones wrote). Shapes only: CUDA-graph safe."""
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	q3 = qkv.view(B, L, -1)
	loc = data["cache_loc"].view(B, L)
	outs, t0 = [], 0
	full = not cfg["window"] and not cfg["rope_theta"]
	while t0 < L:
		r = L - t0
		n = 8 if (r >= 8 or (full and r >= 2)) else 1
		k = min(n, r)
		sub = dict(data)
		sub["config"] = dict(cfg, q_len=n, tokens=B * n)
		sub["seq_lens"] = data["seq_lens"] + t0
		if k < n:  # full layer: pad with copies of the last real token (same K/V bytes to the same row)
			lc = torch.cat([loc[:, t0:L], loc[:, L - 1:L].expand(B, n - k)], 1)
			qs = torch.cat([q3[:, t0:L], q3[:, L - 1:L].expand(B, n - k, q3.shape[2])], 1)
		else:
			lc, qs = loc[:, t0:t0 + n], q3[:, t0:t0 + n]
		sub["cache_loc"] = lc.reshape(-1).contiguous()
		o = _decode_attention7(sub, state, qs.reshape(B * n, -1).contiguous()).view(B, n, -1)
		outs.append(o[:, :k] if k < n else o)
		t0 += k
	return torch.cat(outs, 1).view(B * L, -1)


def kernel_fn(data, state):
	cfg = data["config"]
	T = cfg["tokens"]
	if T in TUNED_T:
		qkv = _bfp_gemm(state, "qkv", data["attn_input"], T, QKV_ROWS, HIDDEN, int(cfg["window"] > 0 or T in (8, 16)))
	else:
		qkv = torch.mm(data["attn_input"], state["qkv"].t())
	o_in = (_decode_attention7(data, state, qkv) if _supported7(cfg) and _att_fits7(data, cfg)
			else _aud_attn_split(data, state, qkv) if _aud_ql_ok(data, cfg) else _attn_torch(data, qkv))
	return _after_attention(data, state, o_in, T, qkv)


def _attn_torch(data, qkv):
	"""Plain-torch attention for shapes the kernels decline (q_len not 1/8, batch > 512, caches past the 32-bit
    index limits): QK-norm, RoPE, FP8 cache write, attention over the page table (online softmax over key chunks
    of a shape-derived size), output RMSNorm times sigmoid(gate). Shapes only: CUDA-graph safe."""
	cfg = data["config"]
	B, L, hq, hkv, D, P = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
	G, win, dev = hq // hkv, cfg["window"], qkv.device
	x = qkv.float()
	q, k, v, gate = x.split([hq * D, hkv * D, hkv * D, hq * D], -1)
	rms = lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5)
	q, k, v = rms(q.view(B, L, hq, D)), rms(k.view(B, L, hkv, D)), v.view(B, L, hkv, D)
	seq = data["seq_lens"].long()
	pos = seq[:, None] + torch.arange(L, device=dev)
	if cfg["rope_theta"]:
		ang = (pos.float()[..., None] * _inv_freq(cfg["rope_theta"], dev))[:, :, None]
		cs, sn = ang.cos(), ang.sin()

		def rope(t):
			e, o = t[..., 0::2], t[..., 1::2]
			return torch.stack([e * cs - o * sn, e * sn + o * cs], -1).flatten(-2)
		q, k = rope(q), rope(k)
	ks, vs = data["k_scale"], data["v_scale"]
	kf = data["k_cache"].view(torch.uint8).view(-1, hkv, D)
	vf = data["v_cache"].view(torch.uint8).view(-1, hkv, D)
	loc = data["cache_loc"].long()
	kf[loc] = (k / ks).to(torch.float8_e4m3fn).view(torch.uint8).view(-1, hkv, D)
	vf[loc] = (v / vs).to(torch.float8_e4m3fn).view(torch.uint8).view(-1, hkv, D)
	pt = data["page_table"].long()
	width = pt.shape[1] * P
	span = min(width, win + L - 1) if win else width
	lo = (seq - win + 1).clamp(min=0) if win else torch.zeros_like(seq)
	q = q.view(B, L, hkv, G, D).permute(0, 2, 3, 1, 4) * (cfg["sm_scale"] * cfg["qk_scale_factor"])
	m = torch.full((B, hkv, G, L), -1e30, device=dev)
	lsum = torch.zeros_like(m)
	acc = torch.zeros((B, hkv, G, L, D), device=dev)
	ch = max(64, min(span, (1 << 25) // (B * max(hq * L, hkv * D))))
	for c0 in range(0, span, ch):
		j = lo[:, None] + torch.arange(c0, min(span, c0 + ch), device=dev)
		jc = j.clamp(max=width - 1)
		rows = (torch.gather(pt, 1, jc // P).clamp(min=0) * P + jc % P).view(-1)
		kk = kf[rows].view(torch.float8_e4m3fn).float().view(B, -1, hkv, D) * ks
		vv = vf[rows].view(torch.float8_e4m3fn).float().view(B, -1, hkv, D) * vs
		ok = (j[:, None, :] <= pos[:, :, None]) & (j[:, None, :] < width)
		if win:
			ok &= j[:, None, :] > pos[:, :, None] - win
		ok = ok[:, None, None]
		s = torch.einsum("bhgld,bchd->bhglc", q, kk).masked_fill(~ok, -1e30)
		mn = torch.maximum(m, s.amax(-1))
		p = torch.exp(s - mn[..., None]) * ok
		a = torch.exp(m - mn)
		lsum = lsum * a + p.sum(-1)
		acc = acc * a[..., None] + torch.einsum("bhglc,bchd->bhgld", p, vv)
		m = mn
	o = (acc / lsum[..., None]).permute(0, 3, 1, 2, 4).reshape(B * L, hq, D)
	return (rms(o).reshape(B * L, hq * D) * torch.sigmoid(gate)).to(torch.bfloat16)


GL_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
struct GLP { const void* y; const float* x; const float* al; const float* be; const u16* gy; const u16* g;
						 float* s; u16* h; float* hr; int T; int S; int NU; int pw; const float* a2; float* av;
						 const float* fa1; const u16* fv; const float* fig; const float* fra; };
__device__ __forceinline__ float4 ld4(const float* p) {
	float4 v; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ float4 ldb4(const u16* p) {
	uint2 v; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
	return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
										 __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ u32 pk2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float4 mul4(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
template <int C, int NT, int ROLE, int PF32, int KR, int TRIG, int EXT = 0, int FOLD = 0>
__device__ __forceinline__ void gl_body(const GLP& p) {
	__shared__ __align__(16) float red[NT / 32][4];
	__shared__ __align__(16) float recv[C][4];
	__shared__ __align__(16) float red2[EXT ? NT / 32 : 1][4], recv2[EXT ? C : 1][4];
	__shared__ __align__(8) unsigned long long rbar;
	const u32 rb = (u32)__cvta_generic_to_shared(&rbar);
	if (TRIG == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (threadIdx.x == 0) {
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.mbarrier_init.release.cluster;" :: "r"(rb) : "memory");
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rb), "r"(C * (EXT ? 32 : 16)) : "memory");
	}
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	const int tid = threadIdx.x, lane = tid & 31, t = blockIdx.y, T = p.T;
	u32 rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
	const int col = rank * (8192 / C) + tid * 4;
	const size_t row = (size_t)t * 8192 + col;
	const float4 al = ld4(p.al + col), be = ld4(p.be + col), g = ldb4(p.g + col);
	const float4 gy = ROLE == 2 ? ldb4(p.gy + col) : make_float4(0.f, 0.f, 0.f, 0.f);
	float4 xs = ld4(p.x + row);
	if (FOLD) {
		float ra;
		asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ra) : "l"(p.fra + t) : "memory");
		const float4 a1 = ld4(p.fa1 + col), ig = ld4(p.fig + col), vv = ldb4(p.fv + row);
		xs = make_float4(fmaf(ra, vv.x * ig.x, a1.x * xs.x), fmaf(ra, vv.y * ig.y, a1.y * xs.y),
										 fmaf(ra, vv.z * ig.z, a1.z * xs.z), fmaf(ra, vv.w * ig.w, a1.w * xs.w));
	}
	const float4 u = mul4(al, xs);
	const float4 a2 = EXT ? ld4(p.a2 + col) : u;
	if (p.pw) asm volatile("griddepcontrol.wait;" ::: "memory");
	if (TRIG == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int NU = ROLE == 2 ? p.NU : 8192;
	float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
	if (col < NU) {
		if (PF32) {
			for (int k = 0; k < p.S; ++k) {
				const float4 q = ld4((const float*)p.y + ((size_t)k * T + t) * NU + col);
				y.x += q.x; y.y += q.y; y.z += q.z; y.w += q.w;
			}
		} else {
			y = ldb4((const u16*)p.y + (size_t)t * NU + col);
		}
	}
	if (ROLE == 2) y = make_float4(y.x * (1.f + gy.x), y.y * (1.f + gy.y), y.z * (1.f + gy.z), y.w * (1.f + gy.w));
	const float4 b = mul4(be, y);
	float v[4] = {dot4(u, u), dot4(u, b), dot4(b, b), dot4(y, y)};
#pragma unroll
	for (int s = 0; s < 2; ++s) {
		const int n = 4 >> s, m = 16 >> s;
		const bool up = lane & m;
#pragma unroll
		for (int j = 0; j < n / 2; ++j) {
			const float send = up ? v[j] : v[j + n / 2], keep = up ? v[j + n / 2] : v[j];
			v[j] = keep + __shfl_xor_sync(0xffffffffu, send, m);
		}
	}
	float r = v[0];
	r += __shfl_xor_sync(0xffffffffu, r, 4);
	r += __shfl_xor_sync(0xffffffffu, r, 2);
	r += __shfl_xor_sync(0xffffffffu, r, 1);
	if ((lane & 7) == 0) red[tid >> 5][lane >> 3] = r;
	if (EXT) {
		const float4 w = mul4(a2, a2), wu = mul4(w, u), wb = mul4(w, b);
		float e[3] = {dot4(wu, u), dot4(wu, b), dot4(wb, b)};
#pragma unroll
		for (int o = 16; o > 0; o >>= 1)
#pragma unroll
			for (int k = 0; k < 3; ++k) e[k] += __shfl_xor_sync(0xffffffffu, e[k], o);
		if (lane == 0) *(float4*)red2[tid >> 5] = make_float4(e[0], e[1], e[2], 0.f);
	}
	__syncthreads();
	asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	if (tid < C) {
		float4 s = *(const float4*)red[0];
#pragma unroll
		for (int w = 1; w < NT / 32; ++w) {
			const float4 q = *(const float4*)red[w];
			s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
		}
		u32 a = (u32)__cvta_generic_to_shared(recv[rank]), ra, rr;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(tid));
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rb), "r"(tid));
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
								 :: "r"(ra), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rr) : "memory");
		if (EXT) {
			s = *(const float4*)red2[0];
#pragma unroll
			for (int w = 1; w < NT / 32; ++w) { const float4 q = *(const float4*)red2[w]; s.x += q.x; s.y += q.y; s.z += q.z; }
			a = (u32)__cvta_generic_to_shared(recv2[rank]);
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(tid));
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
									 :: "r"(ra), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rr) : "memory");
		}
	}
	for (u32 ok = 0; !ok;)
		asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
								 : "=r"(ok) : "r"(rb) : "memory");
	float4 tot = *(const float4*)recv[0];
#pragma unroll
	for (int c = 1; c < C; ++c) {
		const float4 q = *(const float4*)recv[c];
		tot.x += q.x; tot.y += q.y; tot.z += q.z; tot.w += q.w;
	}
	const float ry = rsqrtf(tot.w * (1.f / 8192.f) + 1e-8f);
	const float rs = rsqrtf((tot.x + 2.f * ry * tot.y + ry * ry * tot.z) * (1.f / 8192.f) + 1e-5f);
	if (EXT && rank == 0 && tid == 0) {
		float4 e = *(const float4*)recv2[0];
#pragma unroll
		for (int c = 1; c < C; ++c) { const float4 q = *(const float4*)recv2[c]; e.x += q.x; e.y += q.y; e.z += q.z; }
		*p.av = e.x + 2.f * ry * e.y + ry * ry * e.z;
	}
	const float4 s = make_float4(fmaf(b.x, ry, u.x), fmaf(b.y, ry, u.y), fmaf(b.z, ry, u.z), fmaf(b.w, ry, u.w));
	const float4 h = make_float4(s.x * rs * (1.f + g.x), s.y * rs * (1.f + g.y), s.z * rs * (1.f + g.z), s.w * rs * (1.f + g.w));
	*(float4*)(p.s + row) = s;
	*(uint2*)(p.h + row) = make_uint2(pk2(h.x, h.y), pk2(h.z, h.w));
	if (KR) *(float4*)(p.hr + row) = h;
}
extern "C" __global__ void __launch_bounds__(256) gl_r2(const __grid_constant__ GLP p) {
	__shared__ __align__(16) float red[8][4];
	const int tid = threadIdx.x, lane = tid & 31, c = blockIdx.x * 256 + tid;
	float A;
	asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(A) : "l"(p.av) : "memory");
	const float4 fu = mul4(ld4(p.al + 4 * tid), ld4(p.x + 4 * tid)), fb = ld4(p.be + 4 * tid), fg = ldb4(p.gy + 4 * tid);
	const float4 u = mul4(ld4(p.al + 4 * c), ld4(p.x + 4 * c)), g = ldb4(p.g + 4 * c);
	if (p.pw) asm volatile("griddepcontrol.wait;" ::: "memory");
	const float4 f = ld4((const float*)p.y + 4 * tid);
	const float4 y = make_float4(f.x * (1.f + fg.x), f.y * (1.f + fg.y), f.z * (1.f + fg.z), f.w * (1.f + fg.w)), bb = mul4(fb, y);
	float v[3] = {dot4(fu, bb), dot4(bb, bb), dot4(y, y)};
#pragma unroll
	for (int o = 16; o > 0; o >>= 1)
#pragma unroll
		for (int k = 0; k < 3; ++k) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
	if (lane == 0) *(float4*)red[tid >> 5] = make_float4(v[0], v[1], v[2], 0.f);
	__syncthreads();
	float4 t = *(const float4*)red[0];
#pragma unroll
	for (int w = 1; w < 8; ++w) { const float4 q = *(const float4*)red[w]; t.x += q.x; t.y += q.y; t.z += q.z; }
	const float ry = rsqrtf(t.z * (1.f / 8192.f) + 1e-8f), rs = rsqrtf((A + 2.f * ry * t.x + ry * ry * t.y) * (1.f / 8192.f) + 1e-5f);
	const float4 b = blockIdx.x ? make_float4(0.f, 0.f, 0.f, 0.f) : bb;
	const float4 s = make_float4(fmaf(b.x, ry, u.x), fmaf(b.y, ry, u.y), fmaf(b.z, ry, u.z), fmaf(b.w, ry, u.w));
	*(float4*)(p.s + 4 * c) = s;
	*(uint2*)(p.h + 4 * c) = make_uint2(pk2(s.x * rs * (1.f + g.x), s.y * rs * (1.f + g.y)), pk2(s.z * rs * (1.f + g.z), s.w * rs * (1.f + g.w)));
}
extern "C" __global__ void __launch_bounds__(128) gl_1x(const __grid_constant__ GLP p) { gl_body<16, 128, 1, 0, 1, 0, 1>(p); }
extern "C" __global__ void __launch_bounds__(128) gl_2f_16_128_0_0_0(const __grid_constant__ GLP p) { gl_body<16, 128, 2, 0, 0, 0, 0, 1>(p); }
extern "C" __global__ void __launch_bounds__(128) gl_2f_16_128_0_1_0(const __grid_constant__ GLP p) { gl_body<16, 128, 2, 1, 0, 0, 0, 1>(p); }
"""

GL_CFG1 = {1: (16, 128, 0), 2: (16, 128, 0), 4: (8, 256, 0), 8: (8, 256, 0), 16: (8, 256, 0), 32: (16, 128, 0)}
GL_CFG2 = {1: (16, 128, 0), 2: (16, 128, 0), 4: (16, 128, 0), 8: (16, 128, 0), 16: (16, 128, 0), 32: (16, 128, 0)}


def _gl_cfg(cfg, T):
	return cfg.get(T, cfg.get(8) if T < 8 else None)


_GL_MOD = None


def _gl_mod():
	global _GL_MOD
	if _GL_MOD is None:
		src = GL_CUDA_SRC
		for role, cfg in ((1, GL_CFG1), (2, GL_CFG2)):
			for C, NT, tr in sorted(set(cfg.values())):
				for pf in (0, 1):
					for kr in ((0, 1) if role == 1 else (0,)):
						src += (f'extern "C" __global__ void __launch_bounds__({NT}) gl_{role}_{C}_{NT}_{tr}_{pf}_{kr}'
								f'(const __grid_constant__ GLP p) {{ gl_body<{C},{NT},{role},{pf},{kr},{tr}>(p); }}\n')
		_GL_MOD = _Nvrtc(src, "gl_bnd.cu", ["--use_fast_math"])
	return _GL_MOD


def _gl_boundary(role, P, S, T, x, al, be, gy, g, s, h, hr, nu, av=None, a2=None, fold=None):
	C, NT, tr = _gl_cfg(GL_CFG1 if role == 1 else GL_CFG2, T)
	pf = int(P.dtype == torch.float32)
	pdl = _pdl(T)
	args = struct.pack("<QQQQQQQQQiiiiQQ", P.data_ptr(), x.data_ptr(), al.data_ptr(), be.data_ptr(), gy.data_ptr(), g.data_ptr(),
					   s.data_ptr(), h.data_ptr(), hr.data_ptr(), T, S, nu, int(pdl), 0 if a2 is None else a2.data_ptr(), 0 if av is None else av.data_ptr())
	kn = f"gl_{role}_{C}_{NT}_{tr}_{pf}_{int(hr is not h)}"
	x1 = av is not None and kn in ("gl_1_16_128_0_0_1", "gl_2_16_128_0_1_0") and S == 1 and nu == (8192 if role == 1 else 1024)
	kn, C, NT = ("gl_1x", C, NT) if x1 and role == 1 else ("gl_r2", 1, 256) if x1 else (kn, C, NT)
	if fold is not None:
		assert kn in ("gl_2_16_128_0_0_0", "gl_2_16_128_0_1_0") and not x1
		kn = kn.replace("gl_2_", "gl_2f_")
		args += struct.pack("<QQQQ", *(t_.data_ptr() for t_ in fold))
	_gl_mod().run(kn, (8 if kn == "gl_r2" else C, T), NT, 0, args, cluster=C, pdl=pdl)
	return x1




def _pr_fused_run(x, ent):
	V, cfg = ent["V"], ent["cfg"]
	e = V.ents[("poolrt", cfg)]
	m = x.shape[0]
	TM, BN = cfg[0], cfg[1]
	key = (x.data_ptr(), m, 8192, TM)
	tmx = V.xm.get(key)
	if tmx is None:
		if len(V.xm) > 64:
			V.xm.clear()
		tmx = V.xm[key] = _tmap2d(x.data_ptr(), m, 8192, TM)
	pooled = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
	logits = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	mt = ent["mmax"] // TM
	nh = (4608 // BN) * mt
	args = tmx + bytes(256) + struct.pack("<QQQQQQiiii", pooled.data_ptr(), logits.data_ptr(), 0, 0, e["wp"].data_ptr(),
										  x.data_ptr(), m, mt, nh, 0)
	args += bytes(272)
	V.mod.run(e["kn"], nh, 384, e["smem"], args, pdl=m >= 97)
	return pooled, logits


def _pr_fuse_prepare(weights, st):
	st["prf"] = {}
	try:
		pw = weights["pooler"].contiguous()
		w = weights["router"].float()
		hi = w.to(torch.bfloat16)
		lo = (w - hi.float()).to(torch.bfloat16)
		wf = torch.cat([pw.view(64, 64, 8192), hi.view(64, 4, 8192), lo.view(64, 4, 8192)], 1).reshape(4608, 8192).contiguous()
		pair = hi.double() + lo.double()
	except Exception as ex:
		print(f"[pr fuse] disabled: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
		return
	for kind, VG, cfg0, ms, mmax, bn, ns in (("q2", dlbf__q2_VG, dlbf__q2_G128Q_CFG["pooler"], (128, 100), dlbf__q2_MMAX, 72, 13),
											("kk", dlbf__kk_VG, dlbf__kk_G256K_CFG["pooler"], (256, 200), dlbf__kk_MMAX, 144, 8)):
		try:
			cfg = list(cfg0)
			cfg[1], cfg[4] = bn, ns
			cfg = tuple(cfg)
			ent = {"V": VG({"poolrt": wf}, [("poolrt", cfg)]), "cfg": cfg, "mmax": mmax}
			g = torch.Generator(device="cuda").manual_seed(7)
			for m in ms:
				x = torch.randn(m, 8192, generator=g, device="cuda").to(torch.bfloat16)
				x[3] = 0
				x[3, 5] = 8.0
				pooled, lg = _pr_fused_run(x, ent)
				torch.cuda.synchronize()
				ref = torch.nn.functional.linear(x, pw).float()
				e1 = float((pooled.float() - ref).norm() / ref.norm())
				rl = x.double() @ pair.t()
				e2 = float((lg.double() - rl).norm() / rl.norm())
				if not (e1 < 5e-3 and e2 < 1e-5 and torch.equal(pooled[3], (8.0 * pw[:, 5].float()).to(torch.bfloat16))
						and torch.equal(lg[3], (8.0 * pair[:, 5]).float())):
					raise RuntimeError(f"selftest m={m}: pooler {e1:.2e} router {e2:.2e}")
			st["prf"][kind] = ent
		except Exception as ex:
			print(f"[pr fuse {kind}] disabled: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
	del wf
	torch.cuda.synchronize()


MX2_T1E = True
DLG_F16 = True


def _dlg_sk11f(x, state, X2, stream, f16):
	F = state["bfp"]["F"]
	e = F["ent"][("o", 16)]
	g = e["g"]
	tm = _xmap3(dlbf__f1__TM, x, 16, 1024, g["tokr"], g["ups"])
	params = tm + struct.pack("<QQQQQQfiiiii", e["ws"].data_ptr(), x.data_ptr(), X2[16:].data_ptr(), e["el"].data_ptr(),
							  e["el"].data_ptr(), 0, e["scale"], 16, 8192, 1024, 0, 0)
	params += struct.pack("<QQQQQQ", stream.data_ptr(), state["alpha1"].data_ptr(), state["beta1"].data_ptr(), f16["g"].data_ptr(),
						  X2.data_ptr(), f16["z"].data_ptr())
	F["mod"].launch(e["ff"], e["ncta"], e["nthr"], e["smemf"], params)


def _dlg_f16_prepare(st):
	try:
		e = st["bfp"]["F"]["ent"].get(("o", 16))
		w11 = st["bfp"].get("W11") or {}
		if not DLG_F16 or e is None or "ff" not in e or e["ncta"] != 256 or ("pooler", 32) not in w11.get("ent", {}):
			return
		if not (_gl_cfg(GL_CFG2, 16) == (16, 128, 0)):
			return
		g = 1.0 + st["g_preffn"].float()
		c2 = (st["beta1"] * g).contiguous()
		if not bool(torch.isfinite(c2).all()) or float(c2.abs().min()) < 1e-6:
			print("[dlg f16] disabled: pre_ffn_norm scale too close to 0", flush=True)
			return
		st["dlg_f16"] = {"g": g.contiguous(), "ig": (1.0 / g).contiguous(), "z": torch.zeros(256 * 16 * 4, device=c2.device, dtype=torch.float32),
						 "X2": torch.zeros((32, HIDDEN), device=c2.device, dtype=torch.bfloat16)}
	except Exception as ex:
		print(f"[dlg f16] disabled: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
		st.pop("dlg_f16", None)


DLB_B2C = True
DLB_RF = True


def _g128_dqa(qkv, o_in, T, dummy):
	ok = (T >= 97 and qkv is not None and qkv.shape == (T, 2304) and o_in.shape == (T, 1024) and qkv.is_contiguous()
		  and o_in.is_contiguous() and qkv.dtype == o_in.dtype == torch.bfloat16)
	return dict(QKVB=qkv if ok else dummy, OB=o_in if ok else dummy, DQA=int(ok))


def _after_attention(data, state, o_in, T, qkv=None):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	hr = torch.empty((T, HIDDEN), **f32) if T <= 8 else h
	f16 = state.get("dlg_f16") if T == 16 else None
	if f16 is not None and not (o_in.is_contiguous() and o_in.data_ptr() % 16 == 0 and o_in.dtype == torch.bfloat16
								and tuple(o_in.shape) == (16, 1024) and h.is_contiguous()):
		f16 = None
	if f16 is not None:
		X2 = f16["X2"]
		_dlg_sk11f(o_in, state, X2, data["stream"], f16)
	else:
		P, S = dense(o_in, state["o"], T, state, "o")
	a_ok = False
	if f16 is not None:
		pass
	elif _gl_cfg(GL_CFG1, T):
		a_ok = _gl_boundary(1, P, S, T, data["stream"], state["alpha1"], state["beta1"], h, state["g_preffn"], s1, h, hr, 8192,
							av=state["dlb_av"] if T == 1 and DLB_B2C else None, a2=state["alpha2"])
	else:
		bp = _pdl(T) or T >= 97
		_boundary1_vector[(T,)](P, S, T, data["stream"], state["alpha1"], state["beta1"], state["g_preffn"], s1, h, hr,
								T <= 8, V=4, NW=16, num_warps=16, USE_PDL=bp, launch_pdl=bp,
								DISC=128 // P.element_size() if (T >= 97 and S == 1) else 0, LATE=int(T >= 97),
								**_g128_dqa(qkv, o_in, T, h))
	bfp = state["bfp"]
	t1e = T == 1 and "pooler" in bfp["N2"].get("layers", {}) and MX2_T1E and state.get("moex") is not None
	rfo = False
	if t1e:
		ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
		lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
		wts = torch.empty((T, 8), **f32)
		rfo = DLB_RF and _mx3_fz(state, T) is not None
		pooled, logits = _dl_pool_router_one_e(h, hr, state, ids, lids, wts, data["local_start"],
											   fz=_mx3_fz(state, T) if rfo else None)
	elif T == 1 and "pooler" in bfp["N2"].get("layers", {}):
		pooled, logits = _dl_pool_router_one(h, hr, state)
	elif T == 8 and "pooler" in bfp["E8"].get("ents", {}):
		pooled, logits = _dl_pool_router_eight(h, hr, state)
	elif T <= 8:
		pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
		if T == 1:
			logits = torch.empty((T, N_EXPERTS), **f32)
			_router_fp32_exact[(T, N_EXPERTS)](hr, state["router_fp32"], logits, num_warps=8)
		else:
			logits = _dl_router_float(hr, state["router_fp32"])
	else:
		prf = state.get("prf", {})
		fz = (prf.get("q2") if (97 <= T <= 128 or (AUD_MID and 33 <= T <= 96)) else
			  prf.get("kk") if (193 <= T <= 256 or (AUD_MID and 129 <= T <= 192)) else None)
		prt = state.get("dlc_prt", {}).get(T) if h.is_contiguous() and h.data_ptr() % 16 == 0 else None
		wpr = dlbf__w11_run_pr(h, bfp.get("W11"), T) if T in (16, 32) and f16 is None else None
		if f16 is not None:
			wpr = dlbf__w11_run_pr(X2, bfp.get("W11"), 32)
			assert wpr is not None
		if wpr is not None:
			pooled, logits = wpr
		elif prt is not None:
			pooled, logits = _dlc_prt_run(h, prt)
		elif fz is not None and h.is_contiguous():
			pooled, logits = _pr_fused_run(h, fz)
		else:
			pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
			logits = None
		pe = bfp["P5"].get("ent", {}).get(("pooler", T, "")) if T in (16, 32) and prt is None and wpr is None else None
		if pe is not None and pe.get("ok"):
			logits = dlbf__yr_run_late(h, bfp["Y"])
		if logits is None:
			logits = _bfp_gemm(state, "router", h, T, N_EXPERTS, HIDDEN)
	if not t1e:
		ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
		lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
		wts = torch.empty((T, 8), **f32)
	rfo = t1e and rfo
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16) if not rfo else pooled
	if rfo:
		xm._dlb_gx = state["g_preexp"]
	if f16 is not None:
		fra = torch.empty((T,), **f32)
		_dl_tile_route[(T, 2)](pooled, logits, pooled, state["bias"], state["g_preexp"], ids, wts, xm,
							   data["local_start"], lids, SPLIT=True, EARLY=False, MODE=0, PARTS=1, PRELOAD=True, ETRIG=True,
							   FZ=_mx3_fz(state, T), HB=h, DISCH=False, LP=1, FOLD=16, FSUM=f16["z"], FRA=fra, num_warps=8, launch_pdl=True)
	elif not rfo:
	  _dl_tile_route[(T, 1 if t1e else 2)](pooled, logits, pooled, state["bias"], state["g_preexp"], ids, wts, xm,
						   data["local_start"], lids, SPLIT=True, EARLY=False, MODE=0, PARTS=1, PRELOAD=True, ETRIG=t1e or 9 <= T <= 16, FZ=_mx3_fz(state, T),
						   HB=h, DISCH=T >= 97, LP=logits.shape[0] if logits.dim() == 3 else 1, num_warps=4, launch_pdl=True)
	m = _moe_run(state, xm, lids, wts, T, early=False)
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	if isinstance(m, tuple):
		P, S = m[1], m[1].shape[0]
	else:
		P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if _gl_cfg(GL_CFG2, T):
		_gl_boundary(2, P, S, T, s1 if f16 is None else data["stream"], state["alpha2"], state["beta2"], state["g_postffn"],
					 state["g_next"], s2, out, out, nu, av=state["dlb_av"] if a_ok else None,
					 fold=None if f16 is None else (state["alpha1"], X2[16:], f16["ig"], fra))
	else:
		_boundary2_vector[(T,)](P, S, T, nu, s1, state["alpha2"], state["beta2"], state["g_postffn"], state["g_next"],
								s2, out, V=4, NW=16, num_warps=16, USE_PDL=True, launch_pdl=True)
	return out, s2, ids

@triton.jit
def _router_fp32_exact(X, W, Y):
	t, e = tl.program_id(0), tl.program_id(1)
	k = tl.arange(0, 8192)
	x = tl.load(X + t * 8192 + k)
	w = tl.load(W + e * 8192 + k)
	tl.store(Y + t * 256 + e, tl.sum(x * w, 0))


_DL_ROUTER_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>

__global__ __launch_bounds__(256) void router_fp32_kernel(
		const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m) {
	const int expert = blockIdx.x;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const float* row = w + (size_t)expert * 8192;
	float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
	for (int k = tid * 4; k < 8192; k += 1024) {
		const float4 b = *(const float4*)(row + k);
#pragma unroll
		for (int t = 0; t < 8; ++t) if (t < m) {
			const float4 a = *(const float4*)(x + (size_t)t * 8192 + k);
			acc[t] = fmaf(a.x, b.x, acc[t]);
			acc[t] = fmaf(a.y, b.y, acc[t]);
			acc[t] = fmaf(a.z, b.z, acc[t]);
			acc[t] = fmaf(a.w, b.w, acc[t]);
		}
	}
#pragma unroll
	for (int t = 0; t < 8; ++t) {
#pragma unroll
		for (int d = 16; d; d >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], d);
	}
	__shared__ float partial[8][8];
	if (lane == 0) {
#pragma unroll
		for (int t = 0; t < 8; ++t) partial[warp][t] = acc[t];
	}
	__syncthreads();
	if (warp < m) {
		float v = lane < 8 ? partial[lane][warp] : 0.f;
#pragma unroll
		for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
		if (lane == 0) out[(size_t)warp * 256 + expert] = v;
	}
}

int router_fp32_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
	if (m < 1 || m > 8) return -1;
	router_fp32_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
			(const float*)x, (const float*)w, (float*)out, m);
	return (int)cudaGetLastError();
}
"""

def _dl_router_ext():
	global _DL_ROUTER_EXT
	if _DL_ROUTER_EXT is None:
		import hashlib
		digest = hashlib.md5(_DL_ROUTER_CUDA.encode()).hexdigest()[:12]
		cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);'
		_DL_ROUTER_EXT = load_inline(
			name='router_fp32_' + digest,
			cpp_sources=cpp,
			cuda_sources=_DL_ROUTER_CUDA,
			functions=['router_fp32_launch'],
			no_implicit_headers=True,
			with_pytorch_error_handling=False,
			verbose=False,
			extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'])
	return _DL_ROUTER_EXT
_DL_ROUTER_EXT = None

def _dl_router_float(x, weights):
	out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
	rc = _dl_router_ext().router_fp32_launch(
		x.data_ptr(), weights.data_ptr(), out.data_ptr(), x.shape[0],
		torch.cuda.current_stream().cuda_stream)
	if rc:
		raise RuntimeError(f'FP32 router launch failed: {rc}')
	return out


from triton.experimental import gluon as _dlgl
from triton.experimental.gluon import language as _dgl
from triton.language.extra.cuda import gdc_wait as _dlwait, gdc_launch_dependents as _dllaunch


@_dlgl.jit
def _boundary1_vector(P, S: _dgl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, ROUTER_OUT, KEEP_ROUTER: _dgl.constexpr, V: _dgl.constexpr, NW: _dgl.constexpr, USE_PDL: _dgl.constexpr = False, DISC: _dgl.constexpr = 0, LATE: _dgl.constexpr = 0, QKVB=None, OB=None, DQA: _dgl.constexpr = 0):
	t = _dgl.program_id(0)
	offs = _dgl.arange(0, 8192, layout=_dgl.BlockedLayout([V], [32], [NW], [0]))
	a1v, b1v = _dgl.load(A1 + offs), _dgl.load(B1 + offs)
	stv = _dgl.load(STREAM + t * 8192 + offs)
	gw = 1.0 + _dgl.load(G + offs).to(_dgl.float32)
	if USE_PDL:
		if not LATE:
			_dllaunch()
		_dlwait()
	a = _dgl.zeros([8192], dtype=_dgl.float32, layout=_dgl.BlockedLayout([V], [32], [NW], [0]))
	for s in range(S):
		a += _dgl.load(P + (s * T + t) * 8192 + offs)
	if DQA:
		z = _dgl.inline_asm_elementwise("{ .reg .pred p, q; setp.ne.s32 p, $3, 0; setp.ne.s32 q, $4, 0; @p discard.global.L2 [$1], 128; "
										"@q discard.global.L2 [$2], 128; mov.b32 $0, 0; }", "=r,l,l,r,r,f",
										[(QKVB + t * 2304 + offs).to(_dgl.int64), (OB + t * 1024 + offs).to(_dgl.int64),
										 (((offs % 64) == 0) & (offs < 2304)).to(_dgl.int32), (((offs % 64) == 0) & (offs < 1024)).to(_dgl.int32), a],
										dtype=_dgl.int32, is_pure=False, pack=1)
		a = a + z.to(_dgl.float32)
	n = a * _dgl.rsqrt(_dgl.sum(a * a, 0) / 8192.0 + 1e-8)
	if DISC:
		z = _dgl.inline_asm_elementwise("{ .reg .pred p; setp.ne.s32 p, $2, 0; @p discard.global.L2 [$1], 128; mov.b32 $0, 0; }",
										"=r,l,r,f", [(P + t * 8192 + offs).to(_dgl.int64), ((offs % DISC) == 0).to(_dgl.int32), n],
										dtype=_dgl.int32, is_pure=False, pack=1)
		n = n + z.to(_dgl.float32)
	s1 = a1v * stv + b1v * n
	_dgl.store(S1OUT + t * 8192 + offs, s1)
	hh = s1 * _dgl.rsqrt(_dgl.sum(s1 * s1, 0) / 8192.0 + 1e-5) * gw
	if LATE:
		_dgl.store(HOUT + t * 8192 + offs, hh.to(_dgl.bfloat16), eviction_policy="evict_last")
	else:
		_dgl.store(HOUT + t * 8192 + offs, hh.to(_dgl.bfloat16))
	if KEEP_ROUTER:
		_dgl.store(ROUTER_OUT + t * 8192 + offs, hh)
	if USE_PDL:
		if LATE:
			_dllaunch()


@_dlgl.jit
def _boundary2_vector(P, S: _dgl.constexpr, T, NU: _dgl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,
			   V: _dgl.constexpr, NW: _dgl.constexpr, USE_PDL: _dgl.constexpr = False):
	t = _dgl.program_id(0)
	offs = _dgl.arange(0, 8192, layout=_dgl.BlockedLayout([V], [32], [NW], [0]))
	m = offs < NU
	gp = 1.0 + _dgl.load(GPOST + offs).to(_dgl.float32)
	gn = 1.0 + _dgl.load(GNEXT + offs).to(_dgl.float32)
	a2v, b2v = _dgl.load(A2 + offs), _dgl.load(B2 + offs)
	s1v = _dgl.load(S1 + t * 8192 + offs)
	if USE_PDL:
		_dllaunch()
		_dlwait()
	f = _dgl.zeros([8192], dtype=_dgl.float32, layout=_dgl.BlockedLayout([V], [32], [NW], [0]))
	for s in range(S):
		f += _dgl.load(P + (s * T + t) * NU + offs, mask=m, other=0.0)
	f = f * gp
	n = f * _dgl.rsqrt(_dgl.sum(f * f, 0) / 8192.0 + 1e-8)
	s2 = a2v * s1v + b2v * n
	_dgl.store(SOUT + t * 8192 + offs, s2)
	hh = s2 * _dgl.rsqrt(_dgl.sum(s2 * s2, 0) / 8192.0 + 1e-5) * gn
	_dgl.store(HOUT + t * 8192 + offs, hh.to(_dgl.bfloat16))


@triton.jit
def _dlg_scal(FSUM, t):
	k4 = tl.arange(0, 4)
	r = tl.arange(0, 256)
	z = tl.sum(tl.load(FSUM + (t * 256 + r[:, None]) * 4 + k4[None, :], cache_modifier=".cg"), 0)
	spp = tl.sum(tl.where(k4 == 0, z, 0.0), 0)
	spq = tl.sum(tl.where(k4 == 1, z, 0.0), 0)
	sqq = tl.sum(tl.where(k4 == 2, z, 0.0), 0)
	saa = tl.sum(tl.where(k4 == 3, z, 0.0), 0)
	fra = tl.rsqrt(saa / 8192.0 + 1e-8)
	frs = tl.rsqrt((spp + 2.0 * fra * spq + fra * fra * sqq) / 8192.0 + 1e-5)
	return fra, frs


@triton.jit
def _dl_tile_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, MODE: tl.constexpr, PARTS: tl.constexpr, PRELOAD: tl.constexpr, ETRIG: tl.constexpr = False, HB=None,
				   DISCH: tl.constexpr = False, FZ=None, LP: tl.constexpr = 1, FOLD: tl.constexpr = 0, FSUM=None, FRA=None):
	t = tl.program_id(0)
	kind = tl.program_id(1)
	if FOLD:
		fra, frs = _dlg_scal(FSUM, t)
	if kind<PARTS:
		c=tl.arange(0,4096)
		oc=kind*(4096//PARTS)+tl.arange(0,4096//PARTS)
		gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
		if ETRIG:
			_dllaunch()
			_dlwait()
		else:
			_dlwait()
			_dllaunch()
		if FZ is not None:
			tl.store(FZ + tl.arange(0, 1024), tl.zeros([1024], dtype=tl.float32))
		pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
		if FOLD:
			pooled = frs * (pooled + fra * tl.load(POOLED + (t + FOLD) * 4096 + c).to(tl.float32))
		inv=tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-5)
		if DISCH:
			ln = tl.arange(0, 128)
			zh = tl.inline_asm_elementwise("discard.global.L2 [$1], 128; mov.b32 $0, 0;", "=r,l",
										   [(HB + t * 8192 + ln * 64).to(tl.int64)], dtype=tl.int32, is_pure=False, pack=1)
			zp = tl.inline_asm_elementwise("discard.global.L2 [$1], 128; mov.b32 $0, 0;", "=r,l,f",
										   [(POOLED + t * 4096 + (ln % 64) * 64).to(tl.int64), inv + tl.zeros([128], tl.float32)],
										   dtype=tl.int32, is_pure=False, pack=1)
			inv = inv + tl.sum(zh + zp, 0).to(tl.float32)
		vals=pooled
		tl.store(XOUT+t*4096+oc,(vals*inv*gpre).to(tl.bfloat16))
	else:
		e = tl.arange(0, 256)
		bias=tl.load(BIAS+e)
		ls=tl.load(LS)
		if ETRIG:
			_dllaunch()
			_dlwait()
		else:
			_dlwait()
			_dllaunch()
		logit = tl.load(LOGITS + t * 256 + e)
		for p in tl.static_range(1, LP):
			logit += tl.load(LOGITS + p * 2048 + t * 256 + e)
		if FOLD:
			logit = frs * (logit + fra * tl.load(LOGITS + (t + FOLD) * 256 + e))
			tl.store(FRA + t, fra)
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + bias
		k8 = tl.arange(0, 8)
		bits = sel.to(tl.uint32, bitcast=True)
		ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
		packed = (ordered.to(tl.uint64) << 32) | (255 - e).to(tl.uint64)
		picked = tl.topk(packed, 8)
		ids = (255 - (picked & 255)).to(tl.int32)
		wv = tl.gather(sc, ids, 0)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - ls + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)


def _dl_pdl_launch(d, f, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
	cfg=d.CUlaunchConfig()
	cfg.gridDimX,cfg.gridDimY,cfg.gridDimZ=gx,gy,gz
	cfg.blockDimX,cfg.blockDimY,cfg.blockDimZ=bx,by,bz
	cfg.sharedMemBytes=smem
	cfg.hStream=stream
	attr=d.CUlaunchAttribute()
	attr.id=d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
	attr.value.programmaticStreamSerializationAllowed=1
	cfg.attrs=[attr]
	cfg.numAttrs=1
	return d.cuLaunchKernelEx(cfg,f,params,extra)


XE_SRC = r"""#define XE_TP 1
__device__ __forceinline__ void xe_tp_pf(unsigned long long a, bool on) {
	asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p prefetch.global.L2 [%0];\n}\n" :: "l"(a), "r"((unsigned)on));
}
#define XE_TLB_TOUCH(P, WI) do { if (XE_TP) { \
	const int c_ = blockIdx.y * gridDim.x + blockIdx.x, nc_ = gridDim.x * gridDim.y; \
	const int i_ = c_ + nc_ * (32 * (WI) + (int)(threadIdx.x & 31)); \
	const unsigned long long by_ = (unsigned long long)(P).rows * 128ull; \
	const unsigned long long kb_ = (unsigned long long)(P).kc, vb_ = (unsigned long long)(P).vc; \
	const unsigned long long ka_ = kb_ & ~0x1fffffull, va_ = vb_ & ~0x1fffffull; \
	const int nk_ = (int)((kb_ + by_ - ka_ + 0x1fffffull) >> 21), nv_ = (int)((vb_ + by_ - va_ + 0x1fffffull) >> 21); \
	const bool iv_ = i_ >= nk_; \
	const unsigned long long b_ = iv_ ? vb_ : kb_; \
	unsigned long long a_ = (iv_ ? va_ : ka_) + ((unsigned long long)(iv_ ? i_ - nk_ : i_) << 21); \
	a_ = a_ < b_ ? b_ : a_; \
	const bool o_ = i_ == nk_ + nv_; \
	xe_tp_pf(o_ ? (unsigned long long)(P).out : a_, i_ <= nk_ + nv_); \
} } while (0)
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
__device__ __forceinline__ u64 xq_desc(u32 addr) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(128 >> 4) << 16) | ((u64)(256 >> 4) << 32);
}
__device__ __forceinline__ void xq_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void xq_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void xq_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void xq_rs16(float (&d)[8], uint4 a, u64 b) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1;\n}\n"
							 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
							 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b));
}
__device__ __forceinline__ void xq_regfence(float (&r)[8]) {
#pragma unroll
	for (int i = 0; i < 8; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
namespace xer1 {
struct XP {
	const int* pt; const int* seq; const unsigned char* kc; const unsigned char* vc;
	long long glo; int gn; int gseq;
	const u16* qkv; const float* ifr;
	u16* out; const float* ksc; const float* vsc; const long long* cloc; unsigned char* kcw; unsigned char* vcw;
	long long rows; int window; int qs;
	float c; float qk;
	u64* tr;
};
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_init(u32 mb, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_mbinit() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mb_expect_tx(u32 mb, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait0(u32 mb) {
	asm volatile("{\n.reg .pred P1;\nXE_W0:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n@!P1 bra XE_W0;\n}\n"
							 :: "r"(mb) : "memory");
}
__device__ __forceinline__ void st_async4(u32 dst, float4 v, u32 mb) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
							 :: "r"(dst), "r"(mb), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ int ldp_s32(const int* a, bool pr) {
	int v = 0;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s32 %0, [%1];\n}\n" : "+r"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ float ldp_f32(const float* a, bool pr) {
	float v = 0.f;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.f32 %0, [%1];\n}\n" : "+f"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ long long ldp_s64(const long long* a, bool pr) {
	long long v = 0;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.s64 %0, [%1];\n}\n" : "+l"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
__device__ __forceinline__ uint4 ldp_v4(const void* a, bool pr) {
	uint4 v = make_uint4(0, 0, 0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
							 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldp_v2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint4 ldq_v4(const void* a, bool pr) {
	uint4 v = make_uint4(0, 0, 0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n @q ld.global.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
							 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldq_v2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float w9_rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void e2h(u32 w, u32& lo, u32& hi) {
	asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float2 e2f(u32 w16) {
	u32 h; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h) : "r"(w16));
	float2 f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f.x), "=f"(f.y) : "r"(h));
	return f;
}
__device__ __forceinline__ u32 h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 e4x2(float lo, float hi) {
	u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4x4(float a, float b, float c, float d) { return e4x2(a, b) | (e4x2(c, d) << 16); }
__device__ __forceinline__ u32 bf2x(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 movt(u32 x) { u32 r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void hmma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void xe_gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void xe_gdc_trig() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ u32 ldq_u32(const void* a, bool pr) {
	u32 v = 0;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.u32 %0, [%1];\n}\n" : "+r"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
#define XE_H16 0
#define XE_RS (XE_H16 ? 9 : 17)
#define XE_PREW 1
#define XE_DIAG 0
#define XT(k, c) do {} while (0)
#define XC(k, c) do {} while (0)
template <int L> struct XC {
	static constexpr int NT = 1;
	static constexpr int NROW = 8 * NT;
	static constexpr int NOW = 1;
	static constexpr int NP = 1;
	static constexpr int NB3 = 128 + 32 * NP;
	static constexpr int NB4 = 32 * NP;
};
template <int L> struct XS {
	float2 rt[L][32];
	uint4 qf[XC<L>::NT][2][32];
	u32 kn[L][16], vn[L][16];
	float xm[4][XC<L>::NROW], xl[4][XC<L>::NROW];
	float4 xo[4][XC<L>::NT][4][32];
	float4 recv[16][XC<L>::NOW][XE_RS];
	float4 stg[(8)][XC<L>::NOW][XE_RS];
	uint4 stash[XC<L>::NOW][32];
	float cks;
	__align__(16) float nrm[2][32];
	unsigned long long mbar;
};
template <int N> struct XT2 {
	static __device__ __forceinline__ float sum(const float (&a)[N]) {
		float b[N / 2];
#pragma unroll
		for (int i = 0; i < N / 2; ++i) b[i] = a[i] + a[i + N / 2];
		return XT2<N / 2>::sum(b);
	}
	static __device__ __forceinline__ float max(const float (&a)[N]) {
		float b[N / 2];
#pragma unroll
		for (int i = 0; i < N / 2; ++i) b[i] = fmaxf(a[i], a[i + N / 2]);
		return XT2<N / 2>::max(b);
	}
};
template <> struct XT2<1> {
	static __device__ __forceinline__ float sum(const float (&a)[1]) { return a[0]; }
	static __device__ __forceinline__ float max(const float (&a)[1]) { return a[0]; }
};
template <int L>
__device__ __forceinline__ void xe_b1s(const XP& p) {
	constexpr int NT = XC<L>::NT, NOW = XC<L>::NOW, NB3 = XC<L>::NB3, NB4 = XC<L>::NB4;
	extern __shared__ __align__(16) unsigned char xe_smem[];
	XS<L>& sm = *reinterpret_cast<XS<L>*>(xe_smem);
	const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
	const int rank = blockIdx.x;
	const int h = blockIdx.y & 1, rg = blockIdx.y >> 1;
	const u32 mb = smem_u32(&sm.mbar);
	XT(0, tid == 0);
	xe_gdc_trig();
	if (w >= 4) {
		const int pw = w - 4;
		const bool own = pw < NOW && (L == 8 || rank < 8);
		const int rho = rank;
		const int jl = rho >> 3, hd = rho & 7, jo = 0, hq_ = 8 * h + hd;
		if (own && pw == 0) {
			if (lane == 0) { mb_init(mb, 1); fence_mbinit(); mb_expect_tx(mb, (u32)(NOW * 16 * XE_RS * 16)); }
			__syncwarp();
		}
		cl_arrive();
		const int s = ldp_s32(p.seq, true);
		const float ifq = ldp_f32(p.ifr + lane, true);
		const int jq = 0;
		const bool nk = L == 8 || rank < 8;
		const int ki = 0, nq = lane & 15;
		const bool cw = nk && rank == 0 && rg == 0 && (L == 8 || lane < 16);
		const long long crow = ldp_s64(p.cloc + ki, cw);
		const float ksc = ldp_f32(p.ksc, true), vsc = ldp_f32(p.vsc, true);
		xe_gdc_wait();
		const u16* qp = p.qkv + (long long)jq * p.qs + (8 * h + g) * 64 + 16 * q;
		const uint4 qa = ldq_v4(qp, true), qc = ldq_v4(qp + 8, true);
		const u16* nrow = p.qkv + (long long)ki * p.qs;
		const uint2 kraw = ldq_v2(nrow + 1024 + h * 64 + 4 * nq, nk);
		const uint2 vraw = ldq_v2(nrow + 1024 + 128 + h * 64 + 4 * nq, nk);
		const u32 gt2 = ldq_u32(p.qkv + (long long)jo * p.qs + 1280 + hq_ * 64 + 2 * lane, own);
#pragma unroll
		for (int e = 0; e < (L == 1 ? 1 : 2); ++e) {
			const int rr = pw + 4 * e;
			float sn, cs;
			sincosf(__fmul_rn((float)(s + rr), ifq), &sn, &cs);
			sm.rt[rr][lane] = make_float2(cs, sn);
		}
		__syncwarp();
		XT(13, lane == 0 && pw == 0);
		{
			float f[16];
			const u32 wq[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
#pragma unroll
			for (int e = 0; e < 8; ++e) { f[2 * e] = bf2f(wq[e] & 0xffff); f[2 * e + 1] = bf2f(wq[e] >> 16); }
			float a4[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) a4[e] = f[4 * e] * f[4 * e] + f[4 * e + 1] * f[4 * e + 1] + f[4 * e + 2] * f[4 * e + 2] + f[4 * e + 3] * f[4 * e + 3];
			float ss = XT2<4>::sum(a4);
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			const float2* rt = sm.rt[jq];
			u32 u[8];
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				const float2 t = rt[8 * q + e];
				const float x = f[2 * e] * rs, y = f[2 * e + 1] * rs;
				float e0 = x * t.x - y * t.y, e1 = x * t.y + y * t.x;
				u[e] = h2(e0, e1);
			}
			sm.qf[pw][0][lane] = make_uint4(u[0], u[1], u[2], u[3]);
			sm.qf[pw][1][lane] = make_uint4(u[4], u[5], u[6], u[7]);
		}
		if (pw == 0 && lane == 0) sm.cks = p.c * ksc;
		bar_arrive(3, NB3);
		XT(3, lane == 0 && pw == 0);
		if (nk) {
			float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
			float ss = (k0 * k0 + k1 * k1) + (k2 * k2 + k3 * k3);
#pragma unroll
			for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
			const float2 t0 = sm.rt[ki][2 * nq], t1 = sm.rt[ki][2 * nq + 1];
			const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
			const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
			const float ik = __frcp_rn(ksc), iv = __frcp_rn(vsc);
			const u32 kq = e4x4(e0 * ik, o0 * ik, e1 * ik, o1 * ik);
			const u32 vq = e4x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
			if (L == 8 || lane < 16) { sm.kn[ki][nq] = kq; sm.vn[ki][nq] = vq; }
			if (cw) {
				*(u32*)(p.kcw + crow * 128 + h * 64 + 4 * nq) = kq;
				*(u32*)(p.vcw + crow * 128 + h * 64 + 4 * nq) = vq;
			}
		}
		XT(14, lane == 0 && pw == 0);
		if (!own) {
			return;
		}
		sm.stash[pw][lane] = make_uint4(gt2, __float_as_uint(ksc), __float_as_uint(vsc), 0u);
		bar_sync(4, NB4);
		const uint4 st4 = sm.stash[pw][lane];
		const float ks2 = __uint_as_float(st4.y), vs2 = __uint_as_float(st4.z);
		const uint4 qv = sm.qf[jl][(lane & 7) >> 2][4 * hd + (lane >> 3)];
		const u32 qh = (lane & 3) == 0 ? qv.x : (lane & 3) == 1 ? qv.y : (lane & 3) == 2 ? qv.z : qv.w;
		float f0, f1;
		asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f0), "=f"(f1) : "r"(qh));
		const float c = p.c * ks2;
		float sc[L];
#pragma unroll
		for (int i = 0; i < L; ++i) {
			const float2 k = e2f(((const u16*)sm.kn[i])[lane]);
			sc[i] = f0 * k.x + f1 * k.y;
		}
#pragma unroll
		for (int o = 16; o > 0; o >>= 1)
#pragma unroll
			for (int i = 0; i < L; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], o);
		float mn = sc[0] * c;
#pragma unroll
		for (int i = 1; i < L; ++i) if (i <= jo) mn = fmaxf(mn, sc[i] * c);
		float ln = 0.f, on0 = 0.f, on1 = 0.f;
#pragma unroll
		for (int i = 0; i < L; ++i) {
			if (i <= jo) {
				const float pi = ex2(fmaf(sc[i], c, -mn));
				const float2 v = e2f(((const u16*)sm.vn[i])[lane]);
				ln += pi; on0 = fmaf(pi, v.x, on0); on1 = fmaf(pi, v.y, on1);
			}
		}
		const float sg0 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x & 0xffff)));
		const float sg1 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x >> 16)));
		const float ev = 1e-5f * __fdividef(1.f, vs2 * vs2);
		XT(10, lane == 0 && pw == 0);
#pragma unroll 1
		for (int dp = 0; dp < 2; ++dp) {
		if (dp || XE_DIAG) {
			XC(40, lane == 0 && pw == 0 && ev != 1.2345f);
			mb_wait0(mb);
			XC(41, lane == 0 && pw == 0);
			XT(11, lane == 0 && pw == 0);
		}
		float Ms[16], ls[16], o0[16], o1[16];
#pragma unroll
		for (int src = 0; src < 16; ++src) {
			const float2 ml = *(const float2*)&sm.recv[src][pw][XE_RS - 1];
			Ms[src] = ml.x; ls[src] = ml.y;
			{
				const float2 o = ((const float2*)&sm.recv[src][pw][0])[lane];
				o0[src] = o.x; o1[src] = o.y;
			}
		}
		XT(dp ? 17 : 23, lane == 0 && pw == 0 && o0[15] != 1.2345f);
		XC(dp ? 46 : 42, lane == 0 && pw == 0 && o0[15] != 1.2345f && o1[0] != 1.2345f && Ms[15] != 1.2345f);
		const float Mx = fmaxf(XT2<16>::max(Ms), mn);
		const float wn = ex2(mn - Mx);
		float Ls, y0, y1;
		{
			const float wme = ex2(sm.recv[lane & 15][0][XE_RS - 1].x - Mx);
			float a0 = wn * on0, a1 = wn * on1, al = wn * ln, b0 = 0.f, b1 = 0.f, bl = 0.f;
#pragma unroll
			for (int src = 0; src < 16; src += 2) {
				const float wa = __shfl_sync(0xffffffffu, wme, src), wb = __shfl_sync(0xffffffffu, wme, src + 1);
				a0 = fmaf(wa, o0[src], a0); a1 = fmaf(wa, o1[src], a1); al = fmaf(wa, ls[src], al);
				b0 = fmaf(wb, o0[src + 1], b0); b1 = fmaf(wb, o1[src + 1], b1); bl = fmaf(wb, ls[src + 1], bl);
			}
			Ls = al + bl; y0 = a0 + b0; y1 = a1 + b1;
		}
		XT(dp ? 18 : 24, lane == 0 && pw == 0 && y0 != 1.2345f);
		XC(dp ? 47 : 43, lane == 0 && pw == 0 && y0 != 1.2345f && y1 != 1.2345f && Ls != 1.2345f);
		float s2 = y0 * y0 + y1 * y1;
		{
			float* nb = &sm.nrm[pw][0];
			nb[lane] = s2;
			__syncwarp();
			const float4* n4 = (const float4*)nb;
			float t8[8];
#pragma unroll
			for (int i = 0; i < 8; ++i) { const float4 v = n4[i]; t8[i] = (v.x + v.y) + (v.z + v.w); }
			s2 = XT2<8>::sum(t8);
			__syncwarp();
		}
		XC(dp ? 48 : 44, lane == 0 && pw == 0 && s2 != 1.2345f);
		const float rs = w9_rsq(fmaf(s2, 1.0f / 64, ev * Ls * Ls));
		if (dp) *(u32*)(p.out + (long long)jo * 1024 + hq_ * 64 + 2 * lane) = bf2x(y0 * rs * sg0, y1 * rs * sg1);
		else XT(25, lane == 0 && pw == 0 && rs != 1.2345f);
		}
		XT(1, lane == 0 && pw == 0);
		XC(45, lane == 0 && pw == 0);
		return;
	}
	cl_arrive();
	const int s = ldp_s32(p.seq, true);
	int lo = (int)p.glo, n = p.gn;
	int C = (n + 15) >> 4, base = rank * C, cnt = min(C, max(0, n - base));
	const int my = 32 * w + lane;
	int r = ldp_s32(p.pt + lo + base + my, my < cnt);
	XE_TLB_TOUCH(p, w);
	uint4 K[2][2];
	uint2 V[2][4];
	const unsigned char* kb = p.kc + 64 * h + 16 * q;
	const unsigned char* vb = p.vc + 64 * h + 8 * g;
	const unsigned rows32 = (unsigned)min(p.rows, 0x7fffffffLL);
#pragma unroll 1
	for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
		for (int b = 0; b < 2; ++b) {
#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const int t = 16 * b + g + 8 * i;
				const unsigned rr = (unsigned)__shfl_sync(0xffffffffu, r, t);
				K[b][i] = ldp_v4(kb + (unsigned long long)rr * 128, 32 * w + t < cnt && rr < rows32);
			}
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int t = 16 * b + 2 * q + (i & 1) + 8 * (i >> 1);
				const unsigned rr = (unsigned)__shfl_sync(0xffffffffu, r, t);
				V[b][i] = ldp_v2(vb + (unsigned long long)rr * 128, 32 * w + t < cnt && rr < rows32);
			}
		}
		XT(2, tid == 0);
		if (s == p.gseq) break;
		lo = max(0, s - p.window + 1);
		n = s - lo;
		C = (n + 15) >> 4; base = rank * C; cnt = min(C, max(0, n - base));
		r = ldp_s32(p.pt + lo + base + my, my < cnt);
		if (pass == 1) break;
	}
	cl_wait();
	bar_sync(3, NB3);
	XT(4, tid == 0);
	const float c = sm.cks;
	u32 qb[NT][8];
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
		const uint4 x = sm.qf[nt][0][lane], y = sm.qf[nt][1][lane];
		qb[nt][0] = x.x; qb[nt][1] = x.y; qb[nt][2] = x.z; qb[nt][3] = x.w;
		qb[nt][4] = y.x; qb[nt][5] = y.y; qb[nt][6] = y.z; qb[nt][7] = y.w;
	}
	float S[2][NT][4];
#pragma unroll
	for (int b = 0; b < 2; ++b) {
#pragma unroll
		for (int nt = 0; nt < NT; ++nt)
#pragma unroll
			for (int e = 0; e < 4; ++e) S[b][nt][e] = 0.f;
		const u32 kw0[4] = {K[b][0].x, K[b][0].y, K[b][0].z, K[b][0].w}, kw1[4] = {K[b][1].x, K[b][1].y, K[b][1].z, K[b][1].w};
#pragma unroll
		for (int ks = 0; ks < 4; ++ks) {
			u32 a0, a1, a2, a3;
			e2h(kw0[ks], a0, a2);
			e2h(kw1[ks], a1, a3);
#pragma unroll
			for (int nt = 0; nt < NT; ++nt) hmma(S[b][nt], a0, a1, a2, a3, qb[nt][2 * ks], qb[nt][2 * ks + 1]);
		}
		if (b == 0) XT(5, tid == 0);
	}
	const int kw_first = 32 * w;
	const bool edge = kw_first + 32 > cnt || (L == 8 && lo + base + kw_first < s + 7 - p.window + 1);
	if (edge) {
#pragma unroll
		for (int b = 0; b < 2; ++b)
#pragma unroll
			for (int nt = 0; nt < NT; ++nt)
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					const int t = kw_first + 16 * b + g + 8 * (e >> 1);
					const int thr = s + (0) - p.window + 1;
					if (t >= cnt || (L == 8 && lo + base + t < thr)) S[b][nt][e] = -__int_as_float(0x7f800000);
				}
	}
	float m[NT][2];
	u32 pb[2][NT][2];
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			float mx = fmaxf(fmaxf(S[0][nt][e], S[0][nt][e + 2]), fmaxf(S[1][nt][e], S[1][nt][e + 2]));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
			m[nt][e] = mx * c;
		}
		const float n0 = m[nt][0] == -__int_as_float(0x7f800000) ? 0.f : -m[nt][0];
		const float n1 = m[nt][1] == -__int_as_float(0x7f800000) ? 0.f : -m[nt][1];
#pragma unroll
		for (int b = 0; b < 2; ++b) {
			const float p0 = ex2(fmaf(S[b][nt][0], c, n0)), p1 = ex2(fmaf(S[b][nt][1], c, n1));
			const float p2 = ex2(fmaf(S[b][nt][2], c, n0)), p3 = ex2(fmaf(S[b][nt][3], c, n1));
			pb[b][nt][0] = movt(h2(p0, p1));
			pb[b][nt][1] = movt(h2(p2, p3));
		}
	}
	XT(6, tid == 0);
	float O[4][NT][4], Lt[NT][4];
#pragma unroll
	for (int mt = 0; mt < 4; ++mt)
#pragma unroll
		for (int nt = 0; nt < NT; ++nt)
#pragma unroll
			for (int e = 0; e < 4; ++e) O[mt][nt][e] = 0.f;
#pragma unroll
	for (int nt = 0; nt < NT; ++nt)
#pragma unroll
		for (int e = 0; e < 4; ++e) Lt[nt][e] = 0.f;
	const u32 one = 0x3c003c00u;
#pragma unroll
	for (int b = 0; b < 2; ++b) {
		u32 va[4][4];
#pragma unroll
		for (int kp = 0; kp < 2; ++kp) {
			const uint2 x = V[b][2 * kp], y = V[b][2 * kp + 1];
			u32 l0, h0, l1, h1;
			e2h(prmt(x.x, y.x, 0x5140), l0, h0);
			e2h(prmt(x.x, y.x, 0x7362), l1, h1);
			va[0][2 * kp] = l0; va[1][2 * kp] = h0; va[2][2 * kp] = l1; va[3][2 * kp] = h1;
			e2h(prmt(x.y, y.y, 0x5140), l0, h0);
			e2h(prmt(x.y, y.y, 0x7362), l1, h1);
			va[0][2 * kp + 1] = l0; va[1][2 * kp + 1] = h0; va[2][2 * kp + 1] = l1; va[3][2 * kp + 1] = h1;
		}
#pragma unroll
		for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
			for (int mt = 0; mt < 4; ++mt) hmma(O[mt][nt], va[mt][0], va[mt][1], va[mt][2], va[mt][3], pb[b][nt][0], pb[b][nt][1]);
			hmma(Lt[nt], one, one, one, one, pb[b][nt][0], pb[b][nt][1]);
		}
	}
	XT(7, tid == 0);
	XT(12, tid == 96);
	XC(32, tid == 0 && O[3][0][3] != 1.2345f && Lt[0][1] != 1.2345f);
	if (g == 0) {
#pragma unroll
		for (int nt = 0; nt < NT; ++nt) {
			*(float2*)&sm.xm[w][8 * nt + 2 * q] = make_float2(m[nt][0], m[nt][1]);
			*(float2*)&sm.xl[w][8 * nt + 2 * q] = make_float2(Lt[nt][0], Lt[nt][1]);
		}
	}
#pragma unroll
	for (int nt = 0; nt < NT; ++nt) {
		sm.xo[w][nt][0][lane] = make_float4(O[0][nt][0], O[1][nt][0], O[2][nt][0], O[3][nt][0]);
		sm.xo[w][nt][1][lane] = make_float4(O[0][nt][2], O[1][nt][2], O[2][nt][2], O[3][nt][2]);
		sm.xo[w][nt][2][lane] = make_float4(O[0][nt][1], O[1][nt][1], O[2][nt][1], O[3][nt][1]);
		sm.xo[w][nt][3][lane] = make_float4(O[0][nt][3], O[1][nt][3], O[2][nt][3], O[3][nt][3]);
	}
	XC(33, tid == 0);
	bar_sync(1, 128);
	XC(34, tid == 0);
	XT(8, tid == 0);
	{
		const int jx = tid >> 5, lx = lane, hd = 2 * q + (jx >> 1), ch = 2 * g + (jx & 1);
#pragma unroll 1
		for (int dp = 1; dp < 2; ++dp)
#pragma unroll
		for (int k = 0; k < NT; ++k) {
			const int rho = 8 * k + hd;
			float mw[4];
#pragma unroll
			for (int ww = 0; ww < 4; ++ww) mw[ww] = sm.xm[ww][rho];
			const float M = fmaxf(fmaxf(mw[0], mw[1]), fmaxf(mw[2], mw[3]));
			const float Mz = M == -__int_as_float(0x7f800000) ? 0.f : M;
			if (k == 0) XC(dp ? 38 : 35, tid == 0 && Mz != 1.2345f);
			float4 x4[4];
			float a[4], lw[4];
#pragma unroll
			for (int ww = 0; ww < 4; ++ww) { x4[ww] = sm.xo[ww][k][jx][lx]; lw[ww] = sm.xl[ww][rho]; a[ww] = ex2(mw[ww] - Mz); }
			float4 y;
			y.x = fmaf(a[0], x4[0].x, a[1] * x4[1].x) + fmaf(a[2], x4[2].x, a[3] * x4[3].x);
			y.y = fmaf(a[0], x4[0].y, a[1] * x4[1].y) + fmaf(a[2], x4[2].y, a[3] * x4[3].y);
			y.z = fmaf(a[0], x4[0].z, a[1] * x4[1].z) + fmaf(a[2], x4[2].z, a[3] * x4[3].z);
			y.w = fmaf(a[0], x4[0].w, a[1] * x4[1].w) + fmaf(a[2], x4[2].w, a[3] * x4[3].w);
			const float lsum = fmaf(a[0], lw[0], a[1] * lw[1]) + fmaf(a[2], lw[2], a[3] * lw[3]);
			if (k == 0) XT(dp ? 15 : 21, tid == 0 && y.x != 1.2345f);
			if (k == 0) XC(dp ? 39 : 36, tid == 0 && y.x != 1.2345f && y.w != 1.2345f && lsum != 1.2345f);
			const int ow = rho, sl = 0;
			const float4 ml = make_float4(M, lsum, 0.f, 0.f);
			{
				const u32 mbo = mapa(mb, (u32)ow);
				{
					st_async4(mapa(smem_u32(&sm.recv[rank][sl][ch]), (u32)ow), y, mbo);
				}
				if (ch == 0) st_async4(mapa(smem_u32(&sm.recv[rank][sl][XE_RS - 1]), (u32)ow), ml, mbo);
			}
		}
	}
	XT(9, tid == 0);
	XC(37, tid == 0);
}
extern "C" __global__ void __cluster_dims__(16, 1, 1) __launch_bounds__(160, 1) xe_r1_1(const XP p) { xe_b1s<1>(p); }
}
#undef XE_H16
#undef XE_RS
#undef XE_PREW
#undef XE_DIAG
#undef XT
#undef XC
namespace xer2 {
struct XP {
	const int* pt; const int* seq; const unsigned char* kc; const unsigned char* vc;
	long long glo; int gn; int gseq;
	const u16* qkv; const float* ifr;
	u16* out; const float* ksc; const float* vsc; const long long* cloc; unsigned char* kcw; unsigned char* vcw;
	long long rows; int window; int qs;
	float c; float qk;
	u64* tr;
};
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank)); return d; }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_init(u32 mb, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mb), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_mbinit() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mb_expect_tx(u32 mb, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait0(u32 mb) {
	asm volatile("{\n.reg .pred P1;\nXE_W0:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n@!P1 bra XE_W0;\n}\n"
							 :: "r"(mb) : "memory");
}
__device__ __forceinline__ void st_async4(u32 dst, float4 v, u32 mb) {
	asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2,%3,%4,%5}, [%1];"
							 :: "r"(dst), "r"(mb), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
#define XE_LDP(T, C, PT, INIT) do { v = INIT; asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc." PT " %0, [%1];\n}\n" : "+" C(v) : "l"(a), "r"((u32)pr) : "memory"); } while (0)
__device__ __forceinline__ int ldp_s32(const int* a, bool pr) { int v; XE_LDP(s32, "r", "s32", 0); return v; }
__device__ __forceinline__ float ldp_f32(const float* a, bool pr) { float v; XE_LDP(f32, "f", "f32", 0.f); return v; }
__device__ __forceinline__ long long ldp_s64(const long long* a, bool pr) { long long v; XE_LDP(s64, "l", "s64", 0LL); return v; }
__device__ __forceinline__ uint4 ldp_v4(const void* a, bool pr) {
	uint4 v = make_uint4(0, 0, 0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
							 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldp_v2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.nc.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint4 ldq_v4(const void* a, bool pr) {
	uint4 v = make_uint4(0, 0, 0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n @q ld.global.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n"
							 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 ldq_v2(const void* a, bool pr) {
	uint2 v = make_uint2(0, 0);
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.v2.u32 {%0, %1}, [%3];\n}\n"
							 : "+r"(v.x), "+r"(v.y) : "r"((u32)pr), "l"(a) : "memory");
	return v;
}
__device__ __noinline__ float2 s5_sincos_slow(float x) { float sn, cs; sincosf(x, &sn, &cs); return make_float2(sn, cs); }
__device__ __forceinline__ void s5_sincos(float x, float& sn, float& cs) {
	const float jf = fmaf(x, 6.3661977236758134e-1f, 12582912.f);
	const int ji = __float_as_int(jf);
	const float j = jf - 12582912.f;
	float r = fmaf(j, -1.5703125f, x);
	r = fmaf(j, -4.8375129699707031e-4f, r);
	r = fmaf(j, -7.5497899487686481e-8f, r);
	const float z = r * r;
	const float sp = __sinf(r), cp = __cosf(r);
	const bool sw = ji & 1;
	const u32 a = __float_as_uint(sw ? cp : sp), b = __float_as_uint(sw ? sp : cp);
	sn = __uint_as_float(a ^ ((u32)(ji & 2) << 30));
	cs = __uint_as_float(b ^ ((u32)((ji + 1) & 2) << 30));
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float w9_rsq(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void e2h(u32 w, u32& lo, u32& hi) {
	asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float2 e2f(u32 w16) {
	u32 h; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(h) : "r"(w16));
	float2 f; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f.x), "=f"(f.y) : "r"(h));
	return f;
}
__device__ __forceinline__ u32 h2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 e4x2(float lo, float hi) {
	u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return (u32)r;
}
__device__ __forceinline__ u32 e4x4(float a, float b, float c, float d) { return e4x2(a, b) | (e4x2(c, d) << 16); }
__device__ __forceinline__ u32 bf2x(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 movt(u32 x) { u32 r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void hmma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void xe_gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void xe_gdc_trig() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ u32 ldq_u32(const void* a, bool pr) {
	u32 v = 0;
	asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n @q ld.global.u32 %0, [%1];\n}\n" : "+r"(v) : "l"(a), "r"((u32)pr) : "memory");
	return v;
}
#define XE_PREW 1
#define XE_REF 0
#define XE_W8 0
#define XE_D8 0
#define XE_DPT 0
#define XE_XH 0
#define XE_NKALL 0
#define XE_ONORM 0
#define XE_CPA 1
__device__ __forceinline__ void cpx16(u32 dst, const void* src, bool v) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(v ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpx_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpx_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#define XT(k, c) do {} while (0)
template <int L, int CL = 16> struct XC {
	static constexpr int NT = L == 1 ? 1 : (CL == 16 ? 4 : (CL == 6 ? 1 : 2));
	static constexpr int NROW = 8 * NT;
	static constexpr int NOW = L == 1 ? 1 : 2;
	static constexpr int NP = L == 1 ? 1 : 4;
	static constexpr int NKS = ((CL == 16 ? 4 : 8));
	static constexpr int NBW = ((2048 + CL - 1) / CL + 16 * NKS - 1) / (16 * NKS);
	static constexpr int NRH = 1;
	static constexpr int NCW = NKS * NRH;
	static constexpr int NTW = NT / NRH;
	static constexpr int NCT = 32 * NCW;
	static constexpr int NTH = NCT + 32 * NP;
	static constexpr int NB3 = NTH;
	static constexpr int NB4 = 32 * NP;
};
template <int L, int CL = 16> struct XS {
	float2 rt[L][32];
	float2 rtq[XC<L, CL>::NP][32];
	uint4 qf[XC<L, CL>::NT][2][32];
	__align__(128) u32 q8[XC<L, CL>::NT][4][8][4];
	u32 kn[L][16], vn[L][16];
	float ref[XC<L, CL>::NROW];
	float xm[XC<L, CL>::NKS][XC<L, CL>::NROW], xl[XC<L, CL>::NKS][XC<L, CL>::NROW];
	float4 xo[XE_XH ? 1 : XC<L, CL>::NKS][XC<L, CL>::NT][4][32];
	uint4 xh[XE_XH ? XC<L, CL>::NKS : 1][XC<L, CL>::NT][2][32];
	float4 recv[CL][XC<L, CL>::NOW][17];
	uint4 stash[XC<L, CL>::NOW][32];
	float cks;
	__align__(16) float nrm[2][32];
	unsigned long long mbar;
	__align__(16) unsigned char sk[XE_CPA ? XC<L, CL>::NCW : 1][XE_CPA ? 16 * XC<L, CL>::NBW : 1][64];
	__align__(16) unsigned char sv[XE_CPA ? XC<L, CL>::NCW : 1][XE_CPA ? 16 * XC<L, CL>::NBW : 1][80];
};
template <int N> struct XT2 {
	static constexpr int H = (N + 1) / 2;
	static __device__ __forceinline__ float sum(const float (&a)[N]) {
		float b[H];
#pragma unroll
		for (int i = 0; i < H; ++i) b[i] = i + H < N ? a[i] + a[i + H] : a[i];
		return XT2<H>::sum(b);
	}
	static __device__ __forceinline__ float max(const float (&a)[N]) {
		float b[H];
#pragma unroll
		for (int i = 0; i < H; ++i) b[i] = i + H < N ? fmaxf(a[i], a[i + H]) : a[i];
		return XT2<H>::max(b);
	}
};
template <> struct XT2<1> {
	static __device__ __forceinline__ float sum(const float (&a)[1]) { return a[0]; }
	static __device__ __forceinline__ float max(const float (&a)[1]) { return a[0]; }
};
#define XE_NINF (-__int_as_float(0x7f800000))
template <int L, int CL>
__device__ __forceinline__ void xe_b1s(const XP& p) {
	constexpr int NT = XC<L, CL>::NT, NOW = XC<L, CL>::NOW, NB3 = XC<L, CL>::NB3, NB4 = XC<L, CL>::NB4;
	constexpr bool QGX_ = (L == 8 && CL == 6);
	constexpr int NCW = XC<L, CL>::NCW, NTW = XC<L, CL>::NTW, NCT = XC<L, CL>::NCT, NKS = XC<L, CL>::NKS, NBW = XC<L, CL>::NBW, KPW = 16 * NBW;
	extern __shared__ __align__(16) unsigned char xe_smem[];
	XS<L, CL>& sm = *reinterpret_cast<XS<L, CL>*>(xe_smem);
	const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
	const int rank = blockIdx.x;
	const int h = blockIdx.y & 1, rg = blockIdx.y >> 1;
	const u32 mb = smem_u32(&sm.mbar);
	XT(0, tid == 0);
	xe_gdc_trig();
	if (w >= NCW) {
		const int pw = w - NCW;
		const bool own = pw < NOW && ((((2 * rank + pw < 8 * NT))));
		const int rho = (2 * rank + pw);
		const int jl = rho >> 3, hd = rho & 7, jo = (NT * rg + jl), hq_ = 8 * h + hd;
		if (own && pw == 0) {
			if (lane == 0) { mb_init(mb, 1); fence_mbinit(); mb_expect_tx(mb, (u32)(NOW * CL * 17 * 16)); }
			__syncwarp();
		}
		cl_arrive();
		const int s = ldp_s32(p.seq, true);
		const float ifq = ldp_f32(p.ifr + lane, true);
		const int jq = L == 1 ? 0 : NT * rg + (pw < NT ? pw : 0);
		const int ki = (pw + 4 * (lane >> 4)), nq = lane & 15;
		const bool nkp = XE_REF || XE_NKALL || L == 8 || rank < 8;
		const bool cw = rank == 0 && rg == 0 && (L == 8 || lane < 16);
		const long long crow = ldp_s64(p.cloc + ki, cw);
		const float ksc = ldp_f32(p.ksc, true), vsc = ldp_f32(p.vsc, true);
		xe_gdc_wait();
		const u16* qp = p.qkv + (long long)jq * p.qs + (8 * h + g) * 64 + 16 * q;
		const uint4 qa = ldq_v4(qp, pw < NT), qc = ldq_v4(qp + 8, pw < NT);
		const u16* nrow = p.qkv + (long long)ki * p.qs;
		const uint2 kraw = ldq_v2(nrow + 1024 + h * 64 + 4 * nq, nkp);
		const uint2 vraw = ldq_v2(nrow + 1024 + 128 + h * 64 + 4 * nq, nkp);
		const u32 gt2 = ldq_u32(p.qkv + (long long)jo * p.qs + 1280 + hq_ * 64 + 2 * lane, own);
#pragma unroll
		for (int e = 0; e < (L == 1 ? 1 : 2); ++e) {
			const int rr = pw + 4 * e;
			float sn, cs;
			const float xr = __fmul_rn((float)(s + rr), ifq);
			if (__builtin_expect(fabsf(xr) < 100000.f, 1)) s5_sincos(xr, sn, cs); else { const float2 sc = s5_sincos_slow(xr); sn = sc.x; cs = sc.y; }
			sm.rt[rr][lane] = make_float2(cs, sn);
		}
		if (L == 8 && CL != 16 && pw < NT) {
			float sn, cs;
			const float xq = __fmul_rn((float)(s + jq), ifq);
			if (__builtin_expect(fabsf(xq) < 100000.f, 1)) s5_sincos(xq, sn, cs); else { const float2 sc = s5_sincos_slow(xq); sn = sc.x; cs = sc.y; }
			sm.rtq[pw][lane] = make_float2(cs, sn);
		}
		__syncwarp();
		XT(13, lane == 0 && pw == 0);
		u32 u[8];
		if (pw < NT) {
			float f[16];
			const u32 wq[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
#pragma unroll
			for (int e = 0; e < 8; ++e) { f[2 * e] = bf2f(wq[e] & 0xffff); f[2 * e + 1] = bf2f(wq[e] >> 16); }
			float a4[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) a4[e] = f[4 * e] * f[4 * e] + f[4 * e + 1] * f[4 * e + 1] + f[4 * e + 2] * f[4 * e + 2] + f[4 * e + 3] * f[4 * e + 3];
			float ss = XT2<4>::sum(a4);
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			const float2* rt = (sm.rtq[pw]);
			float qe[16];
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				const float2 t = rt[8 * q + e];
				const float x = f[2 * e] * rs, y = f[2 * e + 1] * rs;
				float e0 = x * t.x - y * t.y, e1 = x * t.y + y * t.x;
				qe[2 * e] = e0; qe[2 * e + 1] = e1;
			}
			{
				u32 w8[4];
#pragma unroll
				for (int j = 0; j < 4; ++j) w8[j] = e4x4(qe[4 * j], qe[4 * j + 1], qe[4 * j + 2], qe[4 * j + 3]);
#pragma unroll
				for (int j = 0; j < 4; ++j) { sm.q8[pw][(j & 1) * 2 + (j >> 1)][g][q] = w8[j]; e2h(w8[j], u[2 * j], u[2 * j + 1]); }
			}
			sm.qf[pw][0][lane] = make_uint4(u[0], u[1], u[2], u[3]);
			sm.qf[pw][1][lane] = make_uint4(u[4], u[5], u[6], u[7]);
		}
		const float c = p.c * ksc;
		if (pw == 0 && lane == 0) sm.cks = c;
		if (QGX_ && pw < NT) fence_async();
		bar_arrive(3, NB3);
		XT(3, lane == 0 && pw == 0);
		{
			float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
			float ss = (k0 * k0 + k1 * k1) + (k2 * k2 + k3 * k3);
#pragma unroll
			for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
			const float2 t0 = sm.rt[ki][2 * nq], t1 = sm.rt[ki][2 * nq + 1];
			const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
			const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
			const float ik = __frcp_rn(ksc), iv = __frcp_rn(vsc);
			const u32 kq = e4x4(e0 * ik, o0 * ik, e1 * ik, o1 * ik);
			const u32 vq = e4x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
			{ sm.kn[ki][nq] = kq; sm.vn[ki][nq] = vq; }
			if (cw) {
				*(u32*)(p.kcw + crow * 128 + h * 64 + 4 * nq) = kq;
				*(u32*)(p.vcw + crow * 128 + h * 64 + 4 * nq) = vq;
			}
		}
		__syncwarp();
		XT(14, lane == 0 && pw == 0);
		if (!own) {
			bar_arrive(4, NB4);
			return;
		}
		sm.stash[pw][lane] = make_uint4(gt2, __float_as_uint(ksc), __float_as_uint(vsc), 0u);
		bar_sync(4, NB4);
		const uint4 st4 = sm.stash[pw][lane];
		const float vs2 = __uint_as_float(st4.z);
		const float co = p.c * __uint_as_float(st4.y);
		const uint4 qv = sm.qf[jl][(lane & 7) >> 2][4 * hd + (lane >> 3)];
		const u32 qh = (lane & 3) == 0 ? qv.x : (lane & 3) == 1 ? qv.y : (lane & 3) == 2 ? qv.z : qv.w;
		float f0, f1;
		asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f0), "=f"(f1) : "r"(qh));
		float sc[L];
#pragma unroll
		for (int i = 0; i < L; ++i) {
			const float2 k = e2f(((const u16*)sm.kn[i])[lane]);
			sc[i] = f0 * k.x + f1 * k.y;
		}
#pragma unroll
		for (int o = 16; o > 0; o >>= 1)
#pragma unroll
			for (int i = 0; i < L; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], o);
		float mn = sc[0] * co;
#pragma unroll
		for (int i = 1; i < L; ++i) if (i <= jo) mn = fmaxf(mn, sc[i] * co);
		const float REF = 0.f;
		const bool fastn = XE_REF && mn <= REF + 64.f;
		const float Rn = mn;
		float ln = 0.f, on0 = 0.f, on1 = 0.f;
#pragma unroll
		for (int i = 0; i < L; ++i) {
			if (i <= jo) {
				const float pi = ex2(fmaf(sc[i], co, -Rn));
				const float2 v = e2f(((const u16*)sm.vn[i])[lane]);
				ln += pi; on0 = fmaf(pi, v.x, on0); on1 = fmaf(pi, v.y, on1);
			}
		}
		const float sg0 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x & 0xffff)));
		const float sg1 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x >> 16)));
		const float ev = 1e-5f * __fdividef(1.f, vs2 * vs2);
		XT(10, lane == 0 && pw == 0);
#pragma unroll 1
		for (int dp = 1; dp < 2; ++dp) {
			if (dp) {
				mb_wait0(mb);
				XT(11, lane == 0 && pw == 0);
			}
			float Rs[CL], ls[CL], o0[CL], o1[CL];
#pragma unroll
			for (int src = 0; src < CL; ++src) {
				const float2 ml = *(const float2*)&sm.recv[src][pw][16];
				Rs[src] = ml.x; ls[src] = ml.y;
				const float2 o = ((const float2*)&sm.recv[src][pw][0])[lane];
				o0[src] = o.x; o1[src] = o.y;
			}
			bool allref = fastn;
#pragma unroll
			for (int src = 0; src < CL; ++src) allref = allref && Rs[src] == REF;
			float Ls, y0, y1;
			{
				const float Mx = fmaxf(XT2<CL>::max(Rs), Rn);
				const float wn = ex2(Rn - Mx);
#pragma unroll
				for (int src = 0; src < CL; ++src) {
					const float ww = ex2(Rs[src] - Mx);
					ls[src] *= ww; o0[src] *= ww; o1[src] *= ww;
				}
				Ls = fmaf(wn, ln, XT2<CL>::sum(ls)); y0 = fmaf(wn, on0, XT2<CL>::sum(o0)); y1 = fmaf(wn, on1, XT2<CL>::sum(o1));
			}
			XT(dp ? 18 : 24, lane == 0 && pw == 0 && y0 != 1.2345f);
			const float il = 1.f;
			const float a0 = y0 * il, a1 = y1 * il;
			float s2 = a0 * a0 + a1 * a1;
			{
			float* nb = &sm.nrm[pw][0];
			nb[lane] = s2;
			__syncwarp();
			const float4* n4 = (const float4*)nb;
			float t8[8];
#pragma unroll
			for (int i = 0; i < 8; ++i) { const float4 v = n4[i]; t8[i] = (v.x + v.y) + (v.z + v.w); }
			s2 = XT2<8>::sum(t8);
			__syncwarp();
			}
			const float rs = (w9_rsq(fmaf(s2, 1.0f / 64, ev * Ls * Ls)));
			if (dp) *(u32*)(p.out + (long long)jo * 1024 + hq_ * 64 + 2 * lane) = bf2x(a0 * rs * sg0, a1 * rs * sg1);
		}
		XT(1, lane == 0 && pw == 0);
		return;
	}
	const int ks4 = (int)((unsigned)w % NKS), rh = (int)((unsigned)w / NKS);
	cl_arrive();
	const int s = ldp_s32(p.seq, true);
	int lo = (int)p.glo, n = p.gn;
	int C = (int)(((unsigned)n + CL - 1) / CL), base = rank * C, cnt = min(C, max(0, n - base));
	const int kw0 = KPW * ks4;
	int rK[NBW][2], rV[NBW][4], r = 0, rx = 0;
	auto ptld = [&]() {
		if (XE_DPT) {
			const int* pk = p.pt + (lo + base + kw0 + g);
			const int* pv = p.pt + (lo + base + kw0 + 2 * q);
			const int ck = cnt - kw0 - g, cv = cnt - kw0 - 2 * q;
#pragma unroll
			for (int b = 0; b < NBW; ++b) {
#pragma unroll
				for (int i = 0; i < 2; ++i) rK[b][i] = ldp_s32(pk + 16 * b + 8 * i, 16 * b + 8 * i < ck);
#pragma unroll
				for (int i = 0; i < 4; ++i) {
					const int o = 16 * b + (i & 1) + 8 * (i >> 1);
					rV[b][i] = ldp_s32(pv + o, o < cv);
				}
			}
		} else {
			r = ldp_s32(p.pt + lo + base + kw0 + lane, lane < KPW && kw0 + lane < cnt);
			if (KPW > 32) rx = ldp_s32(p.pt + lo + base + kw0 + 32 + lane, 32 + lane < KPW && kw0 + 32 + lane < cnt);
		}
	};
	ptld();
	XT(19, tid == 0);
	uint4 K[NBW][2];
	uint2 V[NBW][4];
	const unsigned char* kb = p.kc + 64 * h + 16 * q;
	const unsigned char* vb = p.vc + 64 * h + 8 * g;
	const unsigned rows32 = (unsigned)min(p.rows, 0x7fffffffLL);
	auto issueK = [&](int b) {
#pragma unroll
		for (int i = 0; i < 2; ++i) {
			const int t = 16 * b + g + 8 * i;
			const unsigned rr = XE_DPT ? (unsigned)rK[b][i] : (unsigned)((KPW > 32 && 16 * b >= 32) ? __shfl_sync(0xffffffffu, rx, t - 32) : __shfl_sync(0xffffffffu, r, t));
			if (b == 0 && i == 0) XT(20, tid == 0 && rr != 0xfffffffeu);
			K[b][i] = ldp_v4(kb + (unsigned long long)rr * 128, kw0 + t < cnt && rr < rows32);
		}
	};
	auto issueV = [&](int b) {
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			const int t = 16 * b + 2 * q + (i & 1) + 8 * (i >> 1);
			const unsigned rr = XE_DPT ? (unsigned)rV[b][i] : (unsigned)((KPW > 32 && 16 * b >= 32) ? __shfl_sync(0xffffffffu, rx, t - 32) : __shfl_sync(0xffffffffu, r, t));
			V[b][i] = ldp_v2(vb + (unsigned long long)rr * 128, kw0 + t < cnt && rr < rows32);
		}
	};
	auto issue = [&]() {
		{
#pragma unroll
			for (int b = 0; b < NBW; ++b) issueK(b);
			__syncwarp();
#pragma unroll
			for (int b = 0; b < NBW; ++b) issueV(b);
		}
	};
	auto issue_cpa = [&]() {
		const int kq = lane >> 2, c4 = lane & 3;
		const unsigned char* kbase = p.kc + 64 * h + 16 * c4;
		const unsigned char* vbase = p.vc + 64 * h + 16 * c4;
		const u32 skb = smem_u32(&sm.sk[w][kq][16 * c4]);
		const u32 svb = smem_u32(&sm.sv[w][kq][16 * c4]);
		unsigned rrs[KPW / 8];
		bool vs[KPW / 8];
#pragma unroll
		for (int j = 0; j < KPW / 8; ++j) {
			const int t = 8 * j + kq;
			const unsigned rr = (unsigned)((KPW > 32 && 8 * j >= 32) ? __shfl_sync(0xffffffffu, rx, t - 32) : __shfl_sync(0xffffffffu, r, t));
			vs[j] = kw0 + t < cnt && rr < rows32;
			rrs[j] = vs[j] ? rr : 0u;
			cpx16(skb + j * 8 * 64, kbase + (unsigned long long)rrs[j] * 128, vs[j]);
		}
		cpx_commit();
#pragma unroll
		for (int j = 0; j < KPW / 8; ++j) cpx16(svb + j * 8 * 80, vbase + (unsigned long long)rrs[j] * 128, vs[j]);
		cpx_commit();
	};
	auto retarget = [&]() {
		lo = max(0, s - p.window + 1);
		n = s - lo;
		C = (int)(((unsigned)n + CL - 1) / CL); base = rank * C; cnt = min(C, max(0, n - base));
		ptld();
	};
	{
#pragma unroll 1
		for (int pass = 0; pass < 2; ++pass) {
			issue_cpa();
			XT(2, tid == 0);
			if (s == p.gseq) break;
			cpx_wait<0>();
			retarget();
			if (pass == 1) break;
		}
	}
	cl_wait();
	bar_sync(3, NB3);
	XT(4, tid == 0);
	{
		cpx_wait<1>();
		__syncwarp();
#pragma unroll
		for (int b = 0; b < NBW; ++b)
#pragma unroll
			for (int i = 0; i < 2; ++i) K[b][i] = *(const uint4*)&sm.sk[w][16 * b + g + 8 * i][16 * q];
	}
	const float c = sm.cks;
	float S[NBW][NTW][4];
	{
		const u64 qd = xq_desc(smem_u32(&sm.q8[0][0][0][0]));
		float D[NBW][2][8];
		xq_fence();
#pragma unroll
		for (int b = 0; b < NBW; ++b) {
			xq_rs16(D[b][0], K[b][0], qd);
			xq_rs16(D[b][1], K[b][1], qd);
		}
		xq_commit();
		xq_wait0();
#pragma unroll
		for (int b = 0; b < NBW; ++b) {
			xq_regfence(D[b][0]); xq_regfence(D[b][1]);
			S[b][0][0] = D[b][0][0] + D[b][0][6]; S[b][0][1] = D[b][0][1] + D[b][0][7];
			S[b][0][2] = D[b][1][0] + D[b][1][6]; S[b][0][3] = D[b][1][1] + D[b][1][7];
		}
		XT(5, tid == 0);
	}
	const int kw_first = kw0;
	const bool edge = kw_first + KPW > cnt || (L == 8 && lo + base + kw_first < s + 7 - p.window + 1);
	if (edge) {
#pragma unroll
		for (int b = 0; b < NBW; ++b)
#pragma unroll
			for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					const int t = kw_first + 16 * b + g + 8 * (e >> 1);
					const int thr = s + ((NT * rg + rh * NTW + nt)) - p.window + 1;
					if (t >= cnt || (L == 8 && lo + base + t < thr)) S[b][nt][e] = XE_NINF;
				}
	}
	float m[NTW][2];
	u32 pb[NBW][NTW][2];
#pragma unroll
	for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			float mx = fmaxf(S[0][nt][e], S[0][nt][e + 2]);
#pragma unroll
			for (int b = 1; b < NBW; ++b) mx = fmaxf(mx, fmaxf(S[b][nt][e], S[b][nt][e + 2]));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
			m[nt][e] = mx * c;
		}
		const float n0 = m[nt][0] == XE_NINF ? 0.f : -m[nt][0];
		const float n1 = m[nt][1] == XE_NINF ? 0.f : -m[nt][1];
#pragma unroll
		for (int b = 0; b < NBW; ++b) {
			{
				const float p0 = ex2(fmaf(S[b][nt][0], c, n0)), p1 = ex2(fmaf(S[b][nt][1], c, n1));
				const float p2 = ex2(fmaf(S[b][nt][2], c, n0)), p3 = ex2(fmaf(S[b][nt][3], c, n1));
				pb[b][nt][0] = movt(h2(p0, p1));
				pb[b][nt][1] = movt(h2(p2, p3));
			}
		}
	}
	XT(6, tid == 0);
	float O[4][NTW][4], Lt[NTW][4];
#pragma unroll
	for (int mt = 0; mt < 4; ++mt)
#pragma unroll
		for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
			for (int e = 0; e < 4; ++e) O[mt][nt][e] = 0.f;
#pragma unroll
	for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
		for (int e = 0; e < 4; ++e) Lt[nt][e] = 0.f;
	const u32 one = 0x3c003c00u;
	{
		cpx_wait<0>();
		__syncwarp();
#pragma unroll
		for (int b = 0; b < NBW; ++b)
#pragma unroll
			for (int i = 0; i < 4; ++i) V[b][i] = *(const uint2*)&sm.sv[w][16 * b + 2 * q + (i & 1) + 8 * (i >> 1)][8 * g];
	}
#pragma unroll
	for (int b = 0; b < NBW; ++b) {
		u32 va[4][4];
#pragma unroll
		for (int kp = 0; kp < 2; ++kp) {
			const uint2 x = V[b][2 * kp], y = V[b][2 * kp + 1];
			u32 l0, h0, l1, h1;
			e2h(prmt(x.x, y.x, 0x5140), l0, h0);
			e2h(prmt(x.x, y.x, 0x7362), l1, h1);
			va[0][2 * kp] = l0; va[1][2 * kp] = h0; va[2][2 * kp] = l1; va[3][2 * kp] = h1;
			e2h(prmt(x.y, y.y, 0x5140), l0, h0);
			e2h(prmt(x.y, y.y, 0x7362), l1, h1);
			va[0][2 * kp + 1] = l0; va[1][2 * kp + 1] = h0; va[2][2 * kp + 1] = l1; va[3][2 * kp + 1] = h1;
		}
#pragma unroll
		for (int nt = 0; nt < NTW; ++nt) {
#pragma unroll
			for (int mt = 0; mt < 4; ++mt) hmma(O[mt][nt], va[mt][0], va[mt][1], va[mt][2], va[mt][3], pb[b][nt][0], pb[b][nt][1]);
			hmma(Lt[nt], one, one, one, one, pb[b][nt][0], pb[b][nt][1]);
		}
	}
	XT(7, tid == 0);
	XT(12, tid == NCT - 32);
	float Rw[NTW][2];
#pragma unroll
	for (int nt = 0; nt < NTW; ++nt) { Rw[nt][0] = m[nt][0]; Rw[nt][1] = m[nt][1]; }
	if (g == 0) {
#pragma unroll
		for (int nt = 0; nt < NTW; ++nt) {
			*(float2*)&sm.xm[ks4][8 * (rh * NTW + nt) + 2 * q] = make_float2(Rw[nt][0], Rw[nt][1]);
			*(float2*)&sm.xl[ks4][8 * (rh * NTW + nt) + 2 * q] = make_float2(Lt[nt][0], Lt[nt][1]);
		}
	}
#pragma unroll
	for (int nt = 0; nt < NTW && XE_XH; ++nt) {
		const int ng = rh * NTW + nt;
		sm.xh[ks4][ng][0][lane] = make_uint4(h2(O[0][nt][0], O[1][nt][0]), h2(O[2][nt][0], O[3][nt][0]),
																				 h2(O[0][nt][2], O[1][nt][2]), h2(O[2][nt][2], O[3][nt][2]));
		sm.xh[ks4][ng][1][lane] = make_uint4(h2(O[0][nt][1], O[1][nt][1]), h2(O[2][nt][1], O[3][nt][1]),
																				 h2(O[0][nt][3], O[1][nt][3]), h2(O[2][nt][3], O[3][nt][3]));
	}
#pragma unroll
	for (int nt = 0; nt < NTW && !XE_XH; ++nt) {
		const int ng = rh * NTW + nt;
		sm.xo[ks4][ng][0][lane] = make_float4(O[0][nt][0], O[1][nt][0], O[2][nt][0], O[3][nt][0]);
		sm.xo[ks4][ng][1][lane] = make_float4(O[0][nt][2], O[1][nt][2], O[2][nt][2], O[3][nt][2]);
		sm.xo[ks4][ng][2][lane] = make_float4(O[0][nt][1], O[1][nt][1], O[2][nt][1], O[3][nt][1]);
		sm.xo[ks4][ng][3][lane] = make_float4(O[0][nt][3], O[1][nt][3], O[2][nt][3], O[3][nt][3]);
	}
	bar_sync(1, NCT);
	XT(8, tid == 0);
	{
		{
#pragma unroll
		for (int kk = 0; kk < (128 * NT + NCT - 1) / NCT; ++kk) {
			const int sl = tid + kk * NCT;
			if (NCT > 128 * NT && sl >= 128 * NT) break;
			const int k = sl >> 7, jx = (sl >> 5) & 3, hd = 2 * q + (jx >> 1), ch = 2 * g + (jx & 1), rho = 8 * k + hd;
			float Rv[NKS], lw[NKS];
			float4 x4[NKS];
#pragma unroll
			for (int ww = 0; ww < NKS; ++ww) { Rv[ww] = sm.xm[ww][rho]; lw[ww] = sm.xl[ww][rho]; x4[ww] = sm.xo[ww][k][jx][lane]; }
			const float M = XT2<NKS>::max(Rv);
			float4 y;
			float lsum;
			bool same = true;
#pragma unroll
			for (int ww = 0; ww < NKS; ++ww) same = same && Rv[ww] == M;
			{
				const float Mz = M == XE_NINF ? 0.f : M;
				float tx[NKS], ty[NKS], tz[NKS], tw[NKS];
#pragma unroll
				for (int ww = 0; ww < NKS; ++ww) {
					const float a = ex2(Rv[ww] - Mz);
					tx[ww] = a * x4[ww].x; ty[ww] = a * x4[ww].y; tz[ww] = a * x4[ww].z; tw[ww] = a * x4[ww].w; lw[ww] *= a;
				}
				y = make_float4(XT2<NKS>::sum(tx), XT2<NKS>::sum(ty), XT2<NKS>::sum(tz), XT2<NKS>::sum(tw));
				lsum = XT2<NKS>::sum(lw);
			}
			if (kk == 0) XT(15, tid == 0 && y.x != 1.2345f);
			const int ow = (rho >> 1), rsl = (rho & 1);
			const u32 mbo = mapa(mb, (u32)ow);
			st_async4(mapa(smem_u32(&sm.recv[rank][rsl][ch]), (u32)ow), y, mbo);
			if (ch == 0) st_async4(mapa(smem_u32(&sm.recv[rank][rsl][16]), (u32)ow), make_float4(M, lsum, 0.f, 0.f), mbo);
		}
		}
	}
	XT(9, tid == 0);
}
extern "C" __global__ void __cluster_dims__(6, 1, 1) __launch_bounds__(XC<8, 6>::NTH, 1) xe_b1s_8c6(const XP p) { xe_b1s<8, 6>(p); }
static_assert(sizeof(XS<1, 16>) <= 65536 && sizeof(XS<8, 16>) <= 65536 + 32768 && sizeof(XS<8, 8>) <= 98304 && sizeof(XS<8, 6>) <= 98304, "XS fits the 120000-B dynamic smem");
}
namespace xem {
using namespace xer2;
struct XPm {
	const int* pt; const int* seq; const unsigned char* kc; const unsigned char* vc;
	const u16* qkv; const float* ifr;
	u16* out; const float* ksc; const float* vsc; const long long* cloc; unsigned char* kcw; unsigned char* vcw;
	long long rows; long long mp;
	int window; int qs;
	float c; float pad;
	u64* tr;
};
template <int NSP, int NW> struct XMSP {
	uint4 ks[NSP][NW][4][32];
	uint2 vs[NSP][NW][8][32];
};
template <int NW> struct XMSP<0, NW> {
	uint4 ks[1][1][1][1];
	uint2 vs[1][1][1][1];
};
template <int CL, int NCW, int HB, int NSP> struct XMS {
	float2 rt[HB][32];
	uint4 qf[HB][2][32];
	u32 kn[HB][16], vn[HB][16];
	float xm[HB][NCW][8], xl[HB][NCW][8];
	float4 xo[HB][NCW][4][32];
	float4 recv[HB][CL][17];
	uint4 stash[HB][32];
	XMSP<NSP, HB * NCW> sp;
	float cks;
	unsigned long long mbar[HB];
};
#define XE_MPRE 1
template <int CL, int NCW, int NPS, int NB, int HB, int SP>
__device__ __forceinline__ void xe_dm(const XPm& p) {
	constexpr int NSP = 0;
	static_assert(2048 / CL == 32 * NCW * NPS && NCW >= 2 && CL >= 8 && NB >= 1 && NB <= NPS && (HB == 1 || HB == 2), "shape");
	constexpr int NCT = 32 * NCW, NTH = HB * (NCT + 32);
	__shared__ __align__(16) XMS<CL, NCW, HB, NSP> sm;
	const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
	const int rank = blockIdx.x;
	const bool prep = w >= HB * NCW;
	const int hi = HB == 1 ? 0 : (prep ? w - HB * NCW : w / NCW);
	const int h = ((int)(blockIdx.y & 1));
	const int b = ((int)(blockIdx.y >> 1));
	const int* ptb = p.pt + (long long)b * p.mp;
	const u16* qrow = p.qkv + (long long)b * p.qs;
	const u32 mb = smem_u32(&sm.mbar[hi]);
	XT(0, tid == 0);
	if (prep) {
		const bool own = rank < 8;
		const int hd = rank & 7, hq_ = 8 * h + hd;
		if (own) {
			if (lane == 0) { mb_init(mb, 1); fence_mbinit(); mb_expect_tx(mb, (u32)(CL * 17 * 16)); }
			__syncwarp();
		}
		cl_arrive();
		const int s = ldp_s32(p.seq + b, true);
		const float ifq = ldp_f32(p.ifr + lane, true);
		const int nq = lane & 15;
		const bool cw = rank == 0 && lane < 16;
		const long long crow = ldp_s64(p.cloc + b, cw);
		const float ksc = ldp_f32(p.ksc, true), vsc = ldp_f32(p.vsc, true);
		xe_gdc_wait();
		const u16* qp = qrow + (8 * h + g) * 64 + 16 * q;
		const uint4 qa = ldq_v4(qp, true), qc = ldq_v4(qp + 8, true);
		const uint2 kraw = ldq_v2(qrow + 1024 + h * 64 + 4 * nq, own);
		const uint2 vraw = ldq_v2(qrow + 1024 + 128 + h * 64 + 4 * nq, own);
		const u32 gt2 = ldq_u32(qrow + 1280 + hq_ * 64 + 2 * lane, own);
		{
			float sn, cs;
			sincosf(__fmul_rn((float)s, ifq), &sn, &cs);
			sm.rt[hi][lane] = make_float2(cs, sn);
		}
		__syncwarp();
		{
			u32 u[8];
			float f[16];
			const u32 wq[8] = {qa.x, qa.y, qa.z, qa.w, qc.x, qc.y, qc.z, qc.w};
#pragma unroll
			for (int e = 0; e < 8; ++e) { f[2 * e] = bf2f(wq[e] & 0xffff); f[2 * e + 1] = bf2f(wq[e] >> 16); }
			float a4[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) a4[e] = f[4 * e] * f[4 * e] + f[4 * e + 1] * f[4 * e + 1] + f[4 * e + 2] * f[4 * e + 2] + f[4 * e + 3] * f[4 * e + 3];
			float ss = XT2<4>::sum(a4);
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				const float2 t = sm.rt[hi][8 * q + e];
				const float x = f[2 * e] * rs, y = f[2 * e + 1] * rs;
				u[e] = h2(x * t.x - y * t.y, x * t.y + y * t.x);
			}
			sm.qf[hi][0][lane] = make_uint4(u[0], u[1], u[2], u[3]);
			sm.qf[hi][1][lane] = make_uint4(u[4], u[5], u[6], u[7]);
		}
		if (hi == 0 && lane == 0) sm.cks = p.c * ksc;
		xe_gdc_trig();
		bar_arrive(3, NTH);
		XT(3, lane == 0 && hi == 0);
		if (!own) return;
		{
			float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
			float ss = (k0 * k0 + k1 * k1) + (k2 * k2 + k3 * k3);
#pragma unroll
			for (int o = 1; o < 16; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			k0 *= rs; k1 *= rs; k2 *= rs; k3 *= rs;
			const float2 t0 = sm.rt[hi][2 * nq], t1 = sm.rt[hi][2 * nq + 1];
			const float e0 = k0 * t0.x - k1 * t0.y, o0 = k0 * t0.y + k1 * t0.x;
			const float e1 = k2 * t1.x - k3 * t1.y, o1 = k2 * t1.y + k3 * t1.x;
			const float ik = __frcp_rn(ksc), iv = __frcp_rn(vsc);
			const u32 kq = e4x4(e0 * ik, o0 * ik, e1 * ik, o1 * ik);
			const u32 vq = e4x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
			if (lane < 16) { sm.kn[hi][nq] = kq; sm.vn[hi][nq] = vq; }
			if (cw) {
				*(u32*)(p.kcw + crow * 128 + h * 64 + 4 * nq) = kq;
				*(u32*)(p.vcw + crow * 128 + h * 64 + 4 * nq) = vq;
			}
		}
		sm.stash[hi][lane] = make_uint4(gt2, __float_as_uint(ksc), __float_as_uint(vsc), 0u);
		bar_sync(4 + hi, 32);
		const uint4 st4 = sm.stash[hi][lane];
		const float vs2 = __uint_as_float(st4.z);
		const float co = p.c * __uint_as_float(st4.y);
		const uint4 qv = sm.qf[hi][(lane & 7) >> 2][4 * hd + (lane >> 3)];
		const u32 qh = (lane & 3) == 0 ? qv.x : (lane & 3) == 1 ? qv.y : (lane & 3) == 2 ? qv.z : qv.w;
		float f0, f1;
		asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}\n" : "=f"(f0), "=f"(f1) : "r"(qh));
		const float2 kk = e2f(((const u16*)sm.kn[hi])[lane]);
		float sc = f0 * kk.x + f1 * kk.y;
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
		const float Rn = sc * co;
		const float2 vn2 = e2f(((const u16*)sm.vn[hi])[lane]);
		const float sg0 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x & 0xffff)));
		const float sg1 = __fdividef(1.f, 1.f + __expf(-bf2f(st4.x >> 16)));
		const float ev = 1e-5f * __fdividef(1.f, vs2 * vs2);
		XT(10, lane == 0 && hi == 0);
#pragma unroll 1
		for (int dp = 0; dp < 2; ++dp) {
			if (dp) {
				mb_wait0(mb);
				XT(11, lane == 0 && hi == 0);
			}
			float Rs[CL], ls[CL], o0[CL], o1[CL];
#pragma unroll
			for (int src = 0; src < CL; ++src) {
				const float2 ml = *(const float2*)&sm.recv[hi][src][16];
				Rs[src] = ml.x; ls[src] = ml.y;
				const float2 o = ((const float2*)&sm.recv[hi][src][0])[lane];
				o0[src] = o.x; o1[src] = o.y;
			}
			const float Mx = fmaxf(XT2<CL>::max(Rs), Rn);
			const float wn = ex2(Rn - Mx);
#pragma unroll
			for (int src = 0; src < CL; ++src) {
				const float ww = ex2(Rs[src] - Mx);
				ls[src] *= ww; o0[src] *= ww; o1[src] *= ww;
			}
			const float Ls = XT2<CL>::sum(ls) + wn, y0 = fmaf(wn, vn2.x, XT2<CL>::sum(o0)), y1 = fmaf(wn, vn2.y, XT2<CL>::sum(o1));
			float s2 = y0 * y0 + y1 * y1;
#pragma unroll
			for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
			const float rs = rsqrtf(fmaf(s2, 1.0f / 64, ev * Ls * Ls));
			if (dp) *(u32*)(p.out + (long long)b * 1024 + hq_ * 64 + 2 * lane) = bf2x(y0 * rs * sg0, y1 * rs * sg1);
		}
		XT(1, lane == 0 && hi == 0);
		return;
	}
	const int wl = w;
	const int lt = tid - hi * NCT;
	cl_arrive();
	const int s = ldp_s32(p.seq + b, true);
	const int lo = max(0, s - p.window + 1), n = s - lo;
	const int C = (int)(((unsigned)n + CL - 1) / CL), base = rank * C, cnt = min(C, max(0, n - base));
	int r[NPS];
#pragma unroll
	for (int ps = 0; ps < NPS; ++ps) {
		const int kw = 32 * (NCW * ps + wl);
		r[ps] = ldp_s32(ptb + lo + base + kw + lane, kw + lane < cnt);
	}
	XT(19, tid == 0);
	uint4 K[NB][2][2];
	uint2 V[NB][2][4];
	const unsigned char* kb = p.kc + 64 * h + 16 * q;
	const unsigned char* vb = p.vc + 64 * h + 8 * g;
	const unsigned rows32 = (unsigned)min(p.rows, 0x7fffffffLL);
	auto issueK = [&](int ps) {
		const int kw = 32 * (NCW * ps + wl);
#pragma unroll
		for (int bb = 0; bb < 2; ++bb)
#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const int t = 16 * bb + g + 8 * i;
				const unsigned rr = (unsigned)__shfl_sync(0xffffffffu, r[ps], t);
				K[ps % NB][bb][i] = ldq_v4(kb + (unsigned long long)rr * 128, kw + t < cnt && rr < rows32);
			}
	};
	auto issueV = [&](int ps) {
		const int kw = 32 * (NCW * ps + wl);
#pragma unroll
		for (int bb = 0; bb < 2; ++bb)
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				const int t = 16 * bb + 2 * q + (i & 1) + 8 * (i >> 1);
				const unsigned rr = (unsigned)__shfl_sync(0xffffffffu, r[ps], t);
				V[ps % NB][bb][i] = ldq_v2(vb + (unsigned long long)rr * 128, kw + t < cnt && rr < rows32);
			}
	};
#pragma unroll
	for (int j = 0; j < NB; ++j) issueK(j);
	bar_sync(6 + hi, NCT);
#pragma unroll
	for (int j = 0; j < NB; ++j) issueV(j);
	XT(2, tid == 0);
	cl_wait();
	bar_sync(3, NTH);
	XT(4, tid == 0);
	const float c = sm.cks;
	u32 qb[8];
	{
		const uint4 x = sm.qf[hi][0][lane], y = sm.qf[hi][1][lane];
		qb[0] = x.x; qb[1] = x.y; qb[2] = x.z; qb[3] = x.w; qb[4] = y.x; qb[5] = y.y; qb[6] = y.z; qb[7] = y.w;
	}
	float m[2] = {XE_NINF, XE_NINF};
	float O[4][4], Lt[4];
#pragma unroll
	for (int mt = 0; mt < 4; ++mt)
#pragma unroll
		for (int e = 0; e < 4; ++e) O[mt][e] = 0.f;
#pragma unroll
	for (int e = 0; e < 4; ++e) Lt[e] = 0.f;
	const u32 one = 0x3c003c00u;
#pragma unroll
	for (int ps = 0; ps < NPS; ++ps) {
		const int kw = 32 * (NCW * ps + wl);
		const bool smp = NSP && ps >= NB;
		float S[2][4];
#pragma unroll
		for (int bb = 0; bb < 2; ++bb) {
#pragma unroll
			for (int e = 0; e < 4; ++e) S[bb][e] = 0.f;
			const uint4 k0_ = (K[ps % NB][bb][0]);
			const uint4 k1_ = (K[ps % NB][bb][1]);
			const u32 kw0_[4] = {k0_.x, k0_.y, k0_.z, k0_.w}, kw1_[4] = {k1_.x, k1_.y, k1_.z, k1_.w};
#pragma unroll
			for (int ks = 0; ks < 4; ++ks) {
				u32 a0, a1, a2, a3;
				e2h(kw0_[ks], a0, a2);
				e2h(kw1_[ks], a1, a3);
				hmma(S[bb], a0, a1, a2, a3, qb[2 * ks], qb[2 * ks + 1]);
			}
		}
		if (ps == 0) XT(5, tid == 0);
		if (!NSP && ps + NB < NPS) { __syncwarp(); issueK(ps + NB); }
		if (kw + 32 > cnt) {
#pragma unroll
			for (int bb = 0; bb < 2; ++bb)
#pragma unroll
				for (int e = 0; e < 4; ++e)
					if (kw + 16 * bb + g + 8 * (e >> 1) >= cnt) S[bb][e] = XE_NINF;
		}
		u32 pb[2][2];
		float nn[2];
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			float mx = fmaxf(fmaxf(S[0][e], S[0][e + 2]), fmaxf(S[1][e], S[1][e + 2]));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
			mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
			const float mn = fmaxf(m[e], mx * c);
			if (ps > 0) {
				const float al = m[e] == XE_NINF ? 0.f : ex2(m[e] - mn);
#pragma unroll
				for (int mt = 0; mt < 4; ++mt) { O[mt][e] *= al; O[mt][e + 2] *= al; }
				Lt[e] *= al; Lt[e + 2] *= al;
			}
			m[e] = mn;
			nn[e] = mn == XE_NINF ? 0.f : -mn;
		}
#pragma unroll
		for (int bb = 0; bb < 2; ++bb) {
			const float p0 = ex2(fmaf(S[bb][0], c, nn[0])), p1 = ex2(fmaf(S[bb][1], c, nn[1]));
			const float p2 = ex2(fmaf(S[bb][2], c, nn[0])), p3 = ex2(fmaf(S[bb][3], c, nn[1]));
			pb[bb][0] = movt(h2(p0, p1));
			pb[bb][1] = movt(h2(p2, p3));
		}
		if (ps == 0) XT(6, tid == 0);
#pragma unroll
		for (int bb = 0; bb < 2; ++bb) {
			u32 va[4][4];
#pragma unroll
			for (int kp = 0; kp < 2; ++kp) {
				const uint2 x = (V[ps % NB][bb][2 * kp]);
				const uint2 y = (V[ps % NB][bb][2 * kp + 1]);
				u32 l0, h0, l1, h1;
				e2h(prmt(x.x, y.x, 0x5140), l0, h0);
				e2h(prmt(x.x, y.x, 0x7362), l1, h1);
				va[0][2 * kp] = l0; va[1][2 * kp] = h0; va[2][2 * kp] = l1; va[3][2 * kp] = h1;
				e2h(prmt(x.y, y.y, 0x5140), l0, h0);
				e2h(prmt(x.y, y.y, 0x7362), l1, h1);
				va[0][2 * kp + 1] = l0; va[1][2 * kp + 1] = h0; va[2][2 * kp + 1] = l1; va[3][2 * kp + 1] = h1;
			}
#pragma unroll
			for (int mt = 0; mt < 4; ++mt) hmma(O[mt], va[mt][0], va[mt][1], va[mt][2], va[mt][3], pb[bb][0], pb[bb][1]);
			hmma(Lt, one, one, one, one, pb[bb][0], pb[bb][1]);
		}
		if (!NSP && ps + NB < NPS) { __syncwarp(); issueV(ps + NB); }
	}
	XT(7, tid == 0);
	XT(12, tid == NCT - 32);
	if (g == 0) {
		*(float2*)&sm.xm[hi][wl][2 * q] = make_float2(m[0], m[1]);
		*(float2*)&sm.xl[hi][wl][2 * q] = make_float2(Lt[0], Lt[1]);
	}
	sm.xo[hi][wl][0][lane] = make_float4(O[0][0], O[1][0], O[2][0], O[3][0]);
	sm.xo[hi][wl][1][lane] = make_float4(O[0][2], O[1][2], O[2][2], O[3][2]);
	sm.xo[hi][wl][2][lane] = make_float4(O[0][1], O[1][1], O[2][1], O[3][1]);
	sm.xo[hi][wl][3][lane] = make_float4(O[0][3], O[1][3], O[2][3], O[3][3]);
	bar_sync(1 + hi, NCT);
	XT(8, tid == 0);
#pragma unroll
	for (int sl = lt; sl < 128; sl += NCT) {
		const int jx = (sl >> 5) & 3, hd = 2 * q + (jx >> 1), ch = 2 * g + (jx & 1);
		float Rv[NCW], lw[NCW];
		float4 x4[NCW];
#pragma unroll
		for (int ww = 0; ww < NCW; ++ww) { Rv[ww] = sm.xm[hi][ww][hd]; lw[ww] = sm.xl[hi][ww][hd]; x4[ww] = sm.xo[hi][ww][jx][lane]; }
		const float M = XT2<NCW>::max(Rv);
		const float Mz = M == XE_NINF ? 0.f : M;
		float tx[NCW], ty[NCW], tz[NCW], tw[NCW];
#pragma unroll
		for (int ww = 0; ww < NCW; ++ww) {
			const float a = ex2(Rv[ww] - Mz);
			tx[ww] = a * x4[ww].x; ty[ww] = a * x4[ww].y; tz[ww] = a * x4[ww].z; tw[ww] = a * x4[ww].w; lw[ww] *= a;
		}
		const float4 y = make_float4(XT2<NCW>::sum(tx), XT2<NCW>::sum(ty), XT2<NCW>::sum(tz), XT2<NCW>::sum(tw));
		const float lsum = XT2<NCW>::sum(lw);
		XT(15, tid == 0 && y.x != 1.2345f);
		const u32 mbo = mapa(mb, (u32)hd);
		st_async4(mapa(smem_u32(&sm.recv[hi][rank][ch]), (u32)hd), y, mbo);
		if (ch == 0) st_async4(mapa(smem_u32(&sm.recv[hi][rank][16]), (u32)hd), make_float4(M, lsum, 0.f, 0.f), mbo);
	}
	XT(9, tid == 0);
}
#define XE_DM(CL, NCW, NPS, NB, HB, SP, MINB, SUF) \
	extern "C" __global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(HB * (32 * NCW + 32), MINB) xe_dm_##CL##_##NCW##_##NPS##SUF(const XPm p) { xe_dm<CL, NCW, NPS, NB, HB, SP>(p); }
XE_DM(8, 4, 2, 1, 1, 0, 4, )
#undef XE_DM
}
"""


class _XeMod(_Nvrtc):

	def __init__(self):
		super().__init__(XE_SRC, "xe_b1s.cu", ["-default-device", "-lineinfo"])
		self.occ = {}

	def clusters(self, name, block, smem, cl=16):
		key = (name, block, smem, cl)
		n = self.occ.get(key)
		if n is None:
			n = self.occ[key] = max(0, self.max_clusters(self.func(name, smem, True), (cl, 1), block, smem, 1))
		return n

	def launch(self, name, grid, block, smem, args, cl=16, pdl=False):
		self.run(self.func(name, smem, True), grid, block, smem, args, ex=True, pdl=pdl)


_XE_SMEM = 120000
_XE_MODULE = None
_XE_FREQ = {}
_XE_TRB = {}
_XE_BMAX = 24


def _xe_plan(L):
	if L == 1:
		return "xe_r1_1", (16, 2), 160, 16
	return "xe_b1s_8c6", (6, 16), 384, 6


def _xe_mplan(B):
	return "xe_dm_8_4_2", (8, 2 * B), 160, 8


def _xe_freq(theta, device):
	key = (theta, str(device))
	f = _XE_FREQ.get(key)
	if f is None:
		f = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
		_XE_FREQ[key] = f
	return f


def _xe_trbuf(device):
	key = str(device)
	t = _XE_TRB.get(key)
	if t is None:
		t = torch.zeros(128 * 16 * 64, dtype=torch.int64, device=device)
		_XE_TRB[key] = t
	return t


def _xe_ok(data):
	cfg = data["config"]
	B = cfg["batch"]
	if not ((B == 1 and cfg["q_len"] in (1, 8)) or (2 <= B <= _XE_BMAX and cfg["q_len"] == 1)):
		return False
	if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
			and cfg["head_dim"] == 64 and cfg["page_size"] == 1 and 0 < cfg["window"] <= 2048 and cfg["rope_theta"]):
		return False
	qkv = data["qkv"]
	if qkv.shape[-1] != 2304 or not qkv.is_contiguous() or data["k_cache"].stride(0) != 128:
		return False
	if B > 1:
		pt = data["page_table"]
		if pt.dim() != 2 or pt.stride(1) != 1 or not data["seq_lens"].is_contiguous() or data["cache_loc"].numel() != B:
			return False
		name, grid, block, cl = _xe_mplan(B)
		return _XE_MODULE.clusters(name, block, 0, cl) >= 1
	name, grid, block, cl = _xe_plan(cfg["q_len"])
	return _XE_MODULE.clusters(name, block, _XE_SMEM, cl) >= grid[1]


def _xe_mkernel_fn(data):
	cfg = data["config"]
	B = cfg["batch"]
	qkv = data["qkv"]
	dev = qkv.device
	out = torch.empty((B, 1, 1024), dtype=torch.bfloat16, device=dev)
	pt = data["page_table"]
	kc, vc = data["k_cache"], data["v_cache"]
	c = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
	args = b"".join(struct.pack("Q", t.data_ptr()) for t in (
		pt, data["seq_lens"], kc, vc, qkv, _xe_freq(cfg["rope_theta"], dev), out, data["k_scale"], data["v_scale"],
		data["cache_loc"], kc, vc))
	args += struct.pack("qqiiff", kc.numel() // 128, pt.stride(0), cfg["window"], qkv.shape[-1], c, 0.0)
	args += struct.pack("Q", _xe_trbuf(dev).data_ptr())
	name, grid, block, cl = _xe_mplan(B)
	_XE_MODULE.launch(name, grid, block, 0, args, cl, pdl=_pdl(cfg["batch"]))
	return out


def _xe_kernel_fn(data):
	cfg = data["config"]
	if cfg["batch"] > 1:
		return _xe_mkernel_fn(data)
	L = cfg["q_len"]
	qkv = data["qkv"]
	dev = qkv.device
	out = torch.empty((1, L, 1024), dtype=torch.bfloat16, device=dev)
	pt = data["page_table"]
	width = pt.shape[1] * cfg["page_size"]
	gseq = max(0, width - L)
	glo = max(0, gseq - cfg["window"] + 1)
	gn = gseq - glo
	kc, vc = data["k_cache"], data["v_cache"]
	qk = cfg["qk_scale_factor"]
	c = cfg["sm_scale"] * qk * math.log2(math.e)
	args = b"".join(struct.pack("Q", t.data_ptr()) for t in (pt, data["seq_lens"], kc, vc))
	args += struct.pack("qii", glo, gn, gseq)
	args += b"".join(struct.pack("Q", t.data_ptr()) for t in (
		qkv, _xe_freq(cfg["rope_theta"], dev), out, data["k_scale"], data["v_scale"], data["cache_loc"], kc, vc))
	args += struct.pack("qiiff", kc.numel() // 128, cfg["window"], qkv.shape[-1], c, qk)
	args += struct.pack("Q", _xe_trbuf(dev).data_ptr())
	name, grid, block, cl = _xe_plan(L)
	_XE_MODULE.launch(name, grid, block, _XE_SMEM, args, cl, pdl=_pdl(cfg["batch"] * L))
	return out


def _dl_pool_router_one_e(h, hr, state, ids, lids, wts, local_start, fz=None):
	ns=state['bfp']['N2'];ent=ns['layers']['pooler']
	pooled=torch.empty((1,4096),dtype=torch.bfloat16,device=h.device)
	logits=torch.empty((1,256),dtype=torch.float32,device=h.device)
	args=struct.pack('<QQQIIffQQQQQQQQQQii',ent['w'].data_ptr(),h.data_ptr(),pooled.data_ptr(),ent['E'],ent['RB'],
					 ent['scale'],1.0/ent['scale'],hr.data_ptr(),state['router_fp32'].data_ptr(),logits.data_ptr(),
					 state['bias'].data_ptr(),local_start.data_ptr(),ids.data_ptr(),lids.data_ptr(),wts.data_ptr(),
					 state['moex']['mx2_sync'].data_ptr(),0 if fz is None else fz.data_ptr(),0 if fz is None else fz.numel(),0)
	ns['mod'].launch('n2_pool_router_e',256*17,256,args)
	return pooled,logits


def _dl_pool_router_one(h, hr, state):
	ns=state['bfp']['N2'];ent=ns['layers']['pooler']
	pooled=torch.empty((1,4096),dtype=torch.bfloat16,device=h.device)
	logits=torch.empty((1,256),dtype=torch.float32,device=h.device)
	args=struct.pack('<QQQIIffQQQ',ent['w'].data_ptr(),h.data_ptr(),pooled.data_ptr(),ent['E'],ent['RB'],
					 ent['scale'],1.0/ent['scale'],hr.data_ptr(),state['router_fp32'].data_ptr(),logits.data_ptr())
	ns['mod'].launch('n2_pool_router',256*17,256,args)
	return pooled,logits


_XD_SRC = r"""typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ u32 e4m3x2(float lo, float hi) {
	unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void reg_fence(float (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ u64 gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
template <int ACC> __device__ __forceinline__ void wg_n64(float (&d)[32], const u32 (&a)[4], u64 desc) {
	if constexpr (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int ACC> __device__ __forceinline__ void wg_n72(float (&d)[36], const u32 (&a)[4], u64 desc) {
	if constexpr (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int ACC> __device__ __forceinline__ void wgh_n64(u32 (&d)[16], const u32 (&a)[4], u64 desc) {
	if constexpr (ACC)
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
								 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
									 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
								 "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
								 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
									 "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void ldsm4t(u32 addr, u32& a, u32& b, u32& c, u32& d) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ u32 wh_cvt(float hi, float lo) { u32 d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ u32 wh_max(u32 a, u32 b) { u32 d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 wh_fma(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ float wh_lo(u32 h) {
	float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t0;\n}" : "=f"(f) : "r"(h)); return f;
}
__device__ __forceinline__ float wh_hi(u32 h) {
	float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t1;\n}" : "=f"(f) : "r"(h)); return f;
}
struct WGS { float o[36]; float m[2]; };
struct WGC { u64 kd; u64 vd; u32 ldsm; u32 stsm; };
__device__ __forceinline__ void wg_setup(WGS& w, WGC& c, u32 rb, u32 vb, int h, int wgw, int lane) {
#pragma unroll
	for (int i = 0; i < 36; ++i) w.o[i] = 0.f;
	w.m[0] = w.m[1] = __int_as_float(0xff800000);
	const int k = lane >> 3, r = lane & 7;
	c.kd = gdesc(rb + h * 64, 16, 1024, 1);
	c.vd = gdesc(vb, 128, 256, 0);
	c.ldsm = rb + 8192 + (8 * k + r) * 128 + (((h * 4 + wgw) ^ r) << 4);
	c.stsm = vb + (2 * wgw + (k & 1)) * 256 + (k >> 1) * 128 + r * 16;
}
__device__ __forceinline__ void wg_ones(unsigned char* vt, int tw, int nblk = 2) {
	for (int i = tw; i < nblk * 16; i += 128) {
		const int blk = i >> 4, part = i & 15;
		*(uint4*)(vt + blk * 2304 + 2048 + part * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	}
}
struct XNop { __device__ __forceinline__ void operator()() const {} };
template <class PRE = XNop, class PVF = XNop, int VAR = 0>
__device__ __forceinline__ void xd_tile(WGS& w, const WGC& c, const u32 (&qa)[2][4], u32 st, int q, int barid,
																				bool need_mask, const int (&lo)[2], const int (&hi)[2], float sc,
																				PRE pre = PRE(), PVF pvf = PVF()) {
	constexpr int NW = 16;
	constexpr bool B16 = VAR == 5 || VAR == 6 || VAR == 7;
	u32 sh[NW];
	float s[(32)];
	const u64 dk = c.kd + (st >> 4);
	wg_fence();
	{
		wg_n64<0>(*(float(*)[32])s, qa[0], dk);
		wg_n64<1>(*(float(*)[32])s, qa[1], dk + 2);
	}
	wg_commit();
	{
		u32 x[2][4];
#pragma unroll
		for (int nb = 0; nb < 2; ++nb) ldsm4t(c.ldsm + st + nb * 4096, x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
		for (int nb = 0; nb < 2; ++nb)
			stsm4(c.stsm + nb * 2304, prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
						prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
	}
	wg_wait<0>();
	reg_fence(s);
	float alpha[2];
	u32 pa[2][4];
	{
	{
	if (need_mask) {
#pragma unroll
		for (int i = 0; i < 8; ++i)
#pragma unroll
			for (int rh = 0; rh < 2; ++rh)
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int tt = 8 * i + 2 * q + e;
					if (tt < lo[rh] || tt >= hi[rh]) s[4 * i + 2 * rh + e] = __int_as_float(0xff800000);
				}
	}
#pragma unroll
	for (int j = 0; j < NW; ++j) sh[j] = wh_cvt(s[2 * j + 1], s[2 * j]);
	}
	u32 m0[4], m1[4];
#pragma unroll
	for (int j = 0; j < 4; ++j) { m0[j] = wh_max(sh[4 * j], sh[4 * j + 2]); m1[j] = wh_max(sh[4 * j + 1], sh[4 * j + 3]); }
	m0[0] = wh_max(wh_max(m0[0], m0[1]), wh_max(m0[2], m0[3]));
	m1[0] = wh_max(wh_max(m1[0], m1[1]), wh_max(m1[2], m1[3]));
	u32 mm = wh_max(prmt(m0[0], m1[0], 0x5410), prmt(m0[0], m1[0], 0x7632));
	mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
	mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
	const float mt[2] = {wh_lo(mm), wh_hi(mm)};
	u32 bias[2];
#pragma unroll
	for (int rh = 0; rh < 2; ++rh) {
		const float mnew = fmaxf(w.m[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
		const float ms = mnew == __int_as_float(0xff800000) ? 0.f : mnew;
		alpha[rh] = ex2(w.m[rh] - ms);
		w.m[rh] = mnew;
		bias[rh] = wh_cvt(1144.f - 8.f * ms, 1144.f - 8.f * ms);
	}
	const u32 sc8 = wh_cvt(8.f * sc, 8.f * sc);
	u32 yb[NW];
#pragma unroll
	for (int j = 0; j < NW; ++j) yb[j] = wh_max(wh_fma(sh[j], sc8, bias[j & 1]), 0x64006400u);
#pragma unroll
	for (int nb = 0; nb < 2; ++nb) {
		pa[nb][0] = prmt(yb[8 * nb + 0], yb[8 * nb + 2], 0x6420);
		pa[nb][1] = prmt(yb[8 * nb + 1], yb[8 * nb + 3], 0x6420);
		pa[nb][2] = prmt(yb[8 * nb + 4], yb[8 * nb + 6], 0x6420);
		pa[nb][3] = prmt(yb[8 * nb + 5], yb[8 * nb + 7], 0x6420);
	}
	}
	fence_async();
	bar_sync(barid, 128);
	pre();
	float t[36];
	{
	wg_fence();
	wg_n72<0>(t, pa[0], c.vd);
	wg_n72<1>(t, pa[1], c.vd + (2304 >> 4));
	wg_commit();
	pvf();
	wg_wait<0>();
	reg_fence(t);
	}
#pragma unroll
	for (int i = 0; i < 36; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
}
template <int QV>
__device__ __forceinline__ void xd_tile2(WGS& w, const WGC& c, const u32 (&qa)[2][4], u32 st0, u32 st1, int q, int barid,
																				 bool need_mask, int hi0, int hi1, float sc) {
	u32 sh[32];
	const u64 dk0 = c.kd + (st0 >> 4), dk1 = c.kd + (st1 >> 4);
	auto vt = [&](u32 st, int blk) {
		u32 x[2][4];
#pragma unroll
		for (int nb = 0; nb < 2; ++nb) ldsm4t(c.ldsm + st + nb * 4096, x[nb][0], x[nb][1], x[nb][2], x[nb][3]);
#pragma unroll
		for (int nb = 0; nb < 2; ++nb)
			stsm4(c.stsm + (blk + nb) * 2304, prmt(x[nb][0], x[nb][1], 0x6420), prmt(x[nb][0], x[nb][1], 0x7531),
						prmt(x[nb][2], x[nb][3], 0x6420), prmt(x[nb][2], x[nb][3], 0x7531));
	};
	auto mcvt = [&](float (&s)[32], int hv, int base) {
		if (need_mask) {
#pragma unroll
			for (int i = 0; i < 8; ++i)
#pragma unroll
				for (int rh = 0; rh < 2; ++rh)
#pragma unroll
					for (int e = 0; e < 2; ++e)
						if (8 * i + 2 * q + e >= hv) s[4 * i + 2 * rh + e] = __int_as_float(0xff800000);
		}
#pragma unroll
		for (int j = 0; j < 16; ++j) sh[base + j] = wh_cvt(s[2 * j + 1], s[2 * j]);
	};
	{
		wg_fence();
		wgh_n64<0>(*(u32(*)[16])&sh[0], qa[0], dk0);
		wgh_n64<1>(*(u32(*)[16])&sh[0], qa[1], dk0 + 2);
		wgh_n64<0>(*(u32(*)[16])&sh[16], qa[0], dk1);
		wgh_n64<1>(*(u32(*)[16])&sh[16], qa[1], dk1 + 2);
		wg_commit();
		vt(st0, 0);
		vt(st1, 2);
		wg_wait<0>();
#pragma unroll
		for (int j = 0; j < 32; ++j) asm volatile("" : "+r"(sh[j]) :: "memory");
		if (need_mask) {
#pragma unroll
			for (int i = 0; i < 16; ++i)
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) {
					const int tt = 8 * (i & 7) + 2 * q, hv = i < 8 ? hi0 : hi1;
					u32 v = sh[2 * i + rh];
					if (tt >= hv) v = (v & 0xffff0000u) | 0xfc00u;
					if (tt + 1 >= hv) v = (v & 0x0000ffffu) | 0xfc000000u;
					sh[2 * i + rh] = v;
				}
		}
	}
	u32 m0 = wh_max(wh_max(sh[0], sh[2]), wh_max(sh[4], sh[6])), m1 = wh_max(wh_max(sh[1], sh[3]), wh_max(sh[5], sh[7]));
#pragma unroll
	for (int j = 8; j < 32; j += 8) {
		m0 = wh_max(m0, wh_max(wh_max(sh[j], sh[j + 2]), wh_max(sh[j + 4], sh[j + 6])));
		m1 = wh_max(m1, wh_max(wh_max(sh[j + 1], sh[j + 3]), wh_max(sh[j + 5], sh[j + 7])));
	}
	u32 mm = wh_max(prmt(m0, m1, 0x5410), prmt(m0, m1, 0x7632));
	mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
	mm = wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
	const float mt[2] = {wh_lo(mm), wh_hi(mm)};
	float alpha[2];
	u32 bias[2];
#pragma unroll
	for (int rh = 0; rh < 2; ++rh) {
		const float mnew = fmaxf(w.m[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
		const float ms = mnew == __int_as_float(0xff800000) ? 0.f : mnew;
		alpha[rh] = ex2(w.m[rh] - ms);
		w.m[rh] = mnew;
		bias[rh] = wh_cvt(1144.f - 8.f * ms, 1144.f - 8.f * ms);
	}
	const u32 sc8 = wh_cvt(8.f * sc, 8.f * sc);
#pragma unroll
	for (int j = 0; j < 32; ++j) sh[j] = wh_max(wh_fma(sh[j], sc8, bias[j & 1]), 0x64006400u);
	u32 pa[4][4];
#pragma unroll
	for (int nb = 0; nb < 4; ++nb) {
		pa[nb][0] = prmt(sh[8 * nb + 0], sh[8 * nb + 2], 0x6420);
		pa[nb][1] = prmt(sh[8 * nb + 1], sh[8 * nb + 3], 0x6420);
		pa[nb][2] = prmt(sh[8 * nb + 4], sh[8 * nb + 6], 0x6420);
		pa[nb][3] = prmt(sh[8 * nb + 5], sh[8 * nb + 7], 0x6420);
	}
	fence_async();
	bar_sync(barid, 128);
	float t[36];
	wg_fence();
	wg_n72<0>(t, pa[0], c.vd);
	wg_n72<1>(t, pa[1], c.vd + (2304 >> 4));
	wg_n72<1>(t, pa[2], c.vd + (2 * 2304 >> 4));
	wg_n72<1>(t, pa[3], c.vd + (3 * 2304 >> 4));
	wg_commit();
	wg_wait<0>();
	reg_fence(t);
#pragma unroll
	for (int i = 0; i < 36; ++i) w.o[i] = fmaf(w.o[i], alpha[(i >> 1) & 1], t[i]);
}
template <bool B_> struct W2B { static constexpr bool v = B_; };
struct XP {
	const u16* qkv; const long long* cache_loc; const int* seq_lens;
	unsigned char* k_cache; unsigned char* v_cache; const float* k_scale; const float* v_scale;
	const int* page_table; u16* out; float* ws; int* counters;
	long long B, max_pages, hkv, qkv_stride, G, ptn;
	float sm_scale_log2; int comb_bytes; int hq; int pad;
	unsigned long long* tr;
	double inv_g;
	long long nu32;
	int* srtws; long long srtmax;
};
__device__ __forceinline__ int xd_atom_relaxed(int* p, int v) {
	int old; asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory"); return old;
}
__device__ __forceinline__ void xd_fence_acqrel() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ int xd_ld_acquire(const int* p) {
	int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ long long xd_fdiv(long long a, long long d) { return (long long)((double)a / (double)d); }
__device__ __forceinline__ void xd_prefetch_l2_last(const void* a) {
	asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(a));
}
__device__ __forceinline__ void xd_red_relaxed(int* p, int v) {
	asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
template <int SSZ>
__device__ __forceinline__ void xc_fetch(const XP& p, int hp, int G, int cf, int sl0, int own, int o0, int n, u32 sb,
																				 int t, int nthr) {
#pragma unroll 1
	for (int k = 0; k < n; ++k) {
		const int o = o0 + k, j = o < own ? o : o + 1;
		const unsigned char* src = (const unsigned char*)(p.ws + (((long long)hp * G + cf + j) * 2 + (j == 0 ? sl0 : 0)) * (128 * (64 + 2)));
#pragma unroll 4
		for (int off = t; off < SSZ / 16; off += nthr) cp16(sb + k * SSZ + off * 16, src + off * 16, 16);
	}
	cp_commit();
}
__device__ __forceinline__ void cp16zp(u32 dst, const void* src, bool v, unsigned long long pol) {
	asm volatile("{\n.reg .pred q;\nsetp.eq.b32 q, %2, 0;\ncp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, q, %3;\n}\n"
							 :: "r"(dst), "l"(src), "r"((int)v), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long w11_pol() {
	unsigned long long p_; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p_)); return p_;
}
__device__ __forceinline__ uint2 xd_gate(const XP& p, int hp, int b, int r, int c4) {
	const int j = r >> 4, hl = r & 15;
	return __ldg((const uint2*)(p.qkv + ((long long)b * 8 + j) * p.qkv_stride + (long long)(p.hq + 2 * p.hkv) * 64
															+ (long long)(hp * 16 + hl) * 64 + c4 * 4));
}
__device__ __forceinline__ void xd_epi16(const XP& p, int hp, int b, int r, int c4, float4 acc, float ls, float vsc,
																				 bool store, uint2 gr) {
	const float inv = __fdividef(vsc, ls);
	const float a0 = acc.x * inv, a1 = acc.y * inv, a2 = acc.z * inv, a3 = acc.w * inv;
	float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
	for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
	if (!store) return;
	const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
	const float y0 = __fdividef(a0 * rs, 1.f + __expf(-bf2f(gr.x & 0xffff))), y1 = __fdividef(a1 * rs, 1.f + __expf(-bf2f(gr.x >> 16)));
	const float y2 = __fdividef(a2 * rs, 1.f + __expf(-bf2f(gr.y & 0xffff))), y3 = __fdividef(a3 * rs, 1.f + __expf(-bf2f(gr.y >> 16)));
	uint2 ov;
	ov.x = (u32)f2bf(y0) | ((u32)f2bf(y1) << 16);
	ov.y = (u32)f2bf(y2) | ((u32)f2bf(y3) << 16);
	const int j = r >> 4, hl = r & 15;
	*(uint2*)(p.out + ((long long)b * 8 + j) * (p.hq * 64) + (long long)(hp * 16 + hl) * 64 + c4 * 4) = ov;
}
__device__ __forceinline__ float xc_tanh(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float xc_sig(float x) { return fmaf(0.5f, xc_tanh(0.5f * x), 0.5f); }
__device__ __forceinline__ void xc_epi16(const XP& p, int hp, int b, int r, int c4, float4 acc, float inv, uint2 gr,
																				 bool store = true) {
	const float a0 = acc.x * inv, a1 = acc.y * inv, a2 = acc.z * inv, a3 = acc.w * inv;
	float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
	for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
	if (!store) return;
	const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
	const float y0 = a0 * rs * xc_sig(bf2f(gr.x & 0xffff)), y1 = a1 * rs * xc_sig(bf2f(gr.x >> 16));
	const float y2 = a2 * rs * xc_sig(bf2f(gr.y & 0xffff)), y3 = a3 * rs * xc_sig(bf2f(gr.y >> 16));
	const int j = r >> 4, hl = r & 15;
	*(uint2*)(p.out + ((long long)b * 8 + j) * (p.hq * 64) + (long long)(hp * 16 + hl) * 64 + c4 * 4) =
			make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
}
template <int DST>
__device__ __forceinline__ void xd_v8f(const XP& p) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	constexpr int L = 8, R = 128, TT = 64, STG = 16384, PFS = 8, PTW = 80, NVB = 4;
#if XC_END
	constexpr int NEWW = 512, OVH = 256, PD = DST, SLOT = (128 * (64 + 2));
#else
	constexpr int NEWW = 512, OVH = 1024, PD = DST, SLOT = (128 * (64 + 2));
#endif
	static_assert(DST >= 4 && PFS >= PD + 2, "ring / page-table ring");
	extern __shared__ __align__(1024) unsigned char smx[];
	const u32 rb = (smem_u32(smx) + 1023u) & ~1023u;
	unsigned char* ring = smx + (rb - smem_u32(smx));
	unsigned char* vtb = ring + 2 * DST * STG;
	int* ptq = (int*)(vtb + 4 * NVB * 2304);
	unsigned char* newraw = (unsigned char*)(ptq + 2 * PFS * PTW);
	float* red8 = (float*)(newraw + 2048);
	long long* pre = (long long*)(red8 + 512);
	int* sq = (int*)(pre + 257);
	int* misc = sq + 256;
#if XC_END
	u32* vsp = (u32*)(pre + 64);
#else
#endif
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
	const int li = warp >> 3, wl = warp & 7, h = wl >> 2, mt = wl & 3;
	const int wg = li * 2 + h;
	const int hp = blockIdx.y, c = blockIdx.x;
	const int B = (int)p.B, G = (int)p.G, hq = p.hq;
	const int rowbytes = (int)p.hkv * 64;
	const int qh = hp * 16 + h * 8 + g;
	const u32 lring = rb + li * DST * STG;
	const u32 vt0 = smem_u32(vtb) + wg * NVB * 2304;
	wg_ones(vtb + wg * NVB * 2304, tid & 127, NVB);
	fence_async();
	if (warp == 1) {
		const unsigned long long rbt = (unsigned long long)p.hkv * 64;
		unsigned long long rb_[5], re_[5];
		rb_[0] = (unsigned long long)p.k_cache; re_[0] = rb_[0] + (unsigned long long)(u32)p.pad * rbt;
		rb_[1] = (unsigned long long)p.v_cache; re_[1] = rb_[1] + (unsigned long long)(u32)p.pad * rbt;
		rb_[2] = (unsigned long long)p.page_table; re_[2] = rb_[2] + (unsigned long long)p.ptn * 4ull;
		rb_[3] = (unsigned long long)p.qkv; re_[3] = rb_[3] + (unsigned long long)p.B * 8 * p.qkv_stride * 2ull;
		rb_[4] = (unsigned long long)p.out; re_[4] = rb_[4] + (unsigned long long)p.B * 8 * p.hq * 64 * 2ull;
		int i_ = (int)blockIdx.x + (int)p.G * lane;
		unsigned long long a_ = 0ull;
		bool on_ = false;
#pragma unroll
		for (int r_ = 0; r_ < (1 == 2 ? 2 : 5); ++r_) {
			const unsigned long long lo_ = rb_[r_] & ~0x1fffffull;
			const int n_ = re_[r_] > rb_[r_] ? (int)((re_[r_] - lo_ + 0x1fffffull) >> 21) : 0;
			const bool h_ = !on_ && i_ >= 0 && i_ < n_;
			unsigned long long x_ = lo_ + ((unsigned long long)(i_ > 0 ? i_ : 0) << 21);
			x_ = x_ < rb_[r_] ? rb_[r_] : x_;
			a_ = h_ ? x_ : a_;
			on_ = on_ || h_;
			i_ -= n_;
		}
		asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %1, 0;\n @q prefetch.global.L2 [%0];\n}\n" :: "l"(a_), "r"((unsigned)on_));
	}
	auto xd_ptp_slice = [&]() {
		const long long nl = (p.ptn + 31) >> 5, l0 = (long long)c * nl / G, l1 = (long long)(c + 1) * nl / G;
		for (long long l = l0 + tid; l < l1; l += 512) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.page_table + (l << 5)));
	};
	const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);
	if (warp == 0) {
		long long run_ = 0;
		for (int b0 = 0; b0 < B; b0 += 32) {
			const int b = b0 + lane;
			long long u = 0;
			if (b < B) {
				const int s = __ldg(p.seq_lens + b);
				sq[b] = s;
				u = (long long)s + NEWW + OVH;
			}
			long long x = u;
#pragma unroll
			for (int o = 1; o < 32; o <<= 1) { const long long y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
			if (b < B) pre[b] = run_ + x - u;
			run_ += __shfl_sync(0xffffffffu, x, 31);
		}
		if (lane == 0) pre[B] = run_;
#if XC_END
		if (B <= 32 && run_ <= (long long)p.nu32) {
			const u32 NUu = (u32)run_;
			const u32 c0u = ((u32)c * NUu) / (u32)G, c1u = ((u32)(c + 1) * NUu) / (u32)G;
			const int j = lane;
			const u32 pj = j < B ? (u32)pre[j] : NUu;
			const u32 pd = __shfl_down_sync(0xffffffffu, pj, 1);
			const u32 pj1 = j + 1 < B ? pd : NUu;
			const int bbeg = c0u < c1u ? __popc(__ballot_sync(0xffffffffu, j >= 1 && j < B && pj <= c0u)) : B;
			const int seqj = j < B ? sq[j] : 0;
			const u32 mx = max(c0u, pj);
			const int NUbj = seqj + NEWW;
			const int u0j = max((int)(mx - pj) - OVH, 0);
			const int u1j = (int)(min(c1u, pj + (u32)(OVH + NUbj)) - pj) - OVH;
			const int npj = max(0, min(u1j, seqj) - u0j);
			const bool hn = u1j == NUbj;
			const int fl = (hn ? 1 : 0) | (mx == pj && hn ? 2 : 0) | (pj <= c0u ? 4 : 0) | (j + 1 == B || pj1 >= c1u ? 8 : 0);
			if (j < B && j >= bbeg && pj < c1u) *(int4*)(vsp + 8 + 4 * j) = make_int4(u0j, u1j, npj, fl);
			if (lane == 0) *(uint4*)vsp = make_uint4(c0u, c1u, (u32)bbeg, 1u);
		} else if (lane == 0) vsp[3] = 0u;
#else
#endif
	}
#if XC_END
	if (tid == 0) misc[41] = 0;
#else
#endif
	__syncthreads();
	const long long NU = pre[B];
#if XC_END
	const uint4 vg = *(const uint4*)vsp;
	const bool vfast = vg.w != 0u;
#else
	constexpr bool vfast = false;
	const uint4 vg = make_uint4(0u, 0u, 0u, 0u);
#endif
	long long c0, c1;
	if (vfast) { c0 = (long long)vg.x; c1 = (long long)vg.y; }
	else if (NU <= (long long)p.nu32) {
		c0 = (long long)(((u32)c * (u32)NU) / (u32)G); c1 = (long long)(((u32)(c + 1) * (u32)NU) / (u32)G);
	} else { c0 = (long long)c * NU / G; c1 = (long long)(c + 1) * NU / G; }
	int b_begin = 0;
	if (vfast) b_begin = (int)vg.z;
	else if (c0 < c1) {
		for (int b0 = 1; b0 < B; b0 += 32) {
			const int bb = b0 + lane;
			b_begin += __popc(__ballot_sync(0xffffffffu, bb < B && pre[bb] <= c0));
		}
	} else b_begin = B;
	const int cch = lane & 7, cisv = (lane >> 3) & 1, tsel = lane >> 4;
	const int tq0 = wl + 8 * tsel;
	const unsigned long long csrc = (unsigned long long)(cisv ? p.v_cache : p.k_cache) + hp * 128 + cch * 16;
	const u32 cdst0 = lring + cisv * (TT * 128) + tq0 * 128 + ((cch ^ wl) << 4);
	const u32 ptq_l = smem_u32(ptq + li * PFS * PTW);
	const unsigned long long w11p = w11_pol();
#if XC_END
	int partial_cnt = 0;
#else
	int partial_cnt = 0, first_seg = 1;
#endif
	int pb[2] = {-1, -1};
#if XC_END
	constexpr int SSZ = R * 64 * 2 + 2 * R * 4;
	constexpr int NSL = (2 * DST * STG - 12 * R * 4) / SSZ;
	static_assert(NSL >= 3 && NSL <= 9 && NSL * SSZ + (NSL + 3) * R * 4 <= 2 * DST * STG && SSZ <= 4 * NVB * 2304, "staging");
	int* cntA = p.counters + hp * 2048;
	int* cntP = p.counters + hp * 2048 + 512;
	int mid_pub = -1;
#else
#endif
	const float sc = p.sm_scale_log2 * ksc;
	for (int b = b_begin; b < B; ++b) {
		if (pre[b] >= c1) break;
		const long long P0 = pre[b];
		const int seq = sq[b];
		const long long NUb = (long long)seq + NEWW;
#if XC_END
		long long u0, u1;
		int npast;
		bool has_new, complete;
		int first_seg;
		bool last_part;
		if (vfast) {
			const int4 q4 = *(const int4*)(vsp + 8 + 4 * b);
			u0 = q4.x; u1 = q4.y; npast = q4.z; has_new = (q4.w & 1) != 0; complete = (q4.w & 2) != 0;
			first_seg = (q4.w >> 2) & 1; last_part = (q4.w & 8) != 0;
		} else {
			first_seg = pre[b] <= c0;
			last_part = b + 1 == B || pre[b + 1] >= c1;
			u0 = max(max(c0, P0) - P0 - OVH, 0LL); u1 = min(c1, P0 + OVH + NUb) - P0 - OVH;
			npast = (int)max(0LL, min(u1, (long long)seq) - u0);
			has_new = u1 == NUb;
			complete = max(c0, P0) == P0 && has_new;
		}
#else
		const long long u0 = max(max(c0, P0) - P0 - OVH, 0LL), u1 = min(c1, P0 + OVH + NUb) - P0 - OVH;
		const int npast = (int)max(0LL, min(u1, (long long)seq) - u0);
		const bool has_new = u1 == NUb;
		const bool complete = max(c0, P0) == P0 && has_new;
#endif
		const int ntp = (npast + TT - 1) / TT;
		const int my_n = ntp > li ? (ntp - li + 1) >> 1 : 0;
		const long long eb = (long long)b * p.max_pages + u0;
		const int shift = (int)(eb & 3);
		const int* ptA = p.page_table + (eb - shift);
		const long long ptlim = p.ptn - (eb - shift);
		const u32 ptrd0 = ptq_l + (shift + tq0) * 4;
		auto pt_issue = [&](int t) {
			if (t < my_n && wl == (t & 7) && lane < 17) {
				const long long off = (long long)(li + 2 * t) * TT + 4 * lane;
				const bool ok = off + 4 <= ptlim;
				cp16(ptq_l + ((t & (PFS - 1)) * PTW + 4 * lane) * 4, ok ? (const void*)(ptA + off) : (const void*)p.page_table, ok ? 16 : 0);
			}
		};
		auto issue_kv = [&](int t, int sl) {
			if (t < my_n) {
				const u32 rd = ptrd0 + (t & (PFS - 1)) * (PTW * 4);
				int e[4];
#pragma unroll
				for (int k = 0; k < 4; ++k) asm volatile("ld.shared.b32 %0, [%1];" : "=r"(e[k]) : "r"(rd + 64 * k) : "memory");
				const u32 d = cdst0 + sl * STG;
				const int lim = npast - (li + 2 * t) * TT - tq0;
#pragma unroll
				for (int k = 0; k < 4; ++k)
					cp16zp(d + 2048 * k, (const void*)(csrc + (unsigned long long)(u32)e[k] * (u32)rowbytes), 16 * k < lim, w11p);
			}
		};
		int prow[DST - 2][4];
#pragma unroll
		for (int t = 0; t < DST - 2; ++t)
#pragma unroll
			for (int k = 0; k < 4; ++k) {
				const int x = (li + 2 * t) * TT + tq0 + 16 * k;
				prow[t][k] = (t < my_n && x < npast) ? __ldg(p.page_table + eb + x) : 0;
			}
		auto kv_prologue = [&]() {
#pragma unroll
			for (int t = 0; t < DST - 2; ++t) {
				if (t < my_n) {
					const u32 d = cdst0 + t * STG;
					const int lim = npast - (li + 2 * t) * TT - tq0;
#pragma unroll
					for (int k = 0; k < 4; ++k)
						cp16zp(d + 2048 * k, (const void*)(csrc + (unsigned long long)(u32)prow[t][k] * (u32)rowbytes), 16 * k < lim, w11p);
				}
				if (t == 0) { for (int t2 = 0; t2 < PD; ++t2) pt_issue(t2); }
				pt_issue(t + PD);
				cp_commit();
			}
		};
		uint2 qx[2][4];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			const uint2* src = (const uint2*)(p.qkv + ((long long)b * L + 2 * mt + rh) * p.qkv_stride + (long long)qh * 64);
#pragma unroll
			for (int cg = 0; cg < 4; ++cg) qx[rh][cg] = __ldg(src + 4 * cg + tig);
		}
		const int ntid = tid - 256 * (ntp & 1);
		const bool nown = ntid >= 0 && ntid < 256;
		const int ni = (ntid >> 5) & 7, nhh = (ntid >> 4) & 1, nq4 = ntid & 15;
		uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
		long long crow = 0;
		if (has_new && nown) {
			const u16* row = p.qkv + ((long long)b * L + ni) * p.qkv_stride;
			const int kvg = hp * 2 + nhh;
			kraw = __ldg((const uint2*)(row + (long long)(hq + kvg) * 64 + nq4 * 4));
			vraw = __ldg((const uint2*)(row + (long long)(hq + p.hkv + kvg) * 64 + nq4 * 4));
			crow = __ldg(p.cache_loc + (long long)b * L + ni);
		}
		if (tid < 128) {
			const int j = tid >> 4, ln = tid & 15;
			xd_prefetch_l2_last(p.qkv + ((long long)b * L + j) * p.qkv_stride + (long long)(hq + 2 * p.hkv) * 64 + (long long)hp * 16 * 64 + ln * 64);
		}
		if (has_new) {
			float k0 = bf2f(kraw.x & 0xffff), k1 = bf2f(kraw.x >> 16), k2 = bf2f(kraw.y & 0xffff), k3 = bf2f(kraw.y >> 16);
			red8[tid] = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
			__syncwarp();
			float ss = 0.f;
			const float4* rq = (const float4*)(red8 + (tid & ~15));
#pragma unroll
			for (int i = 0; i < 4; ++i) { const float4 x = rq[i]; ss += (x.x + x.y) + (x.z + x.w); }
			__syncwarp();
			if (nown) {
				const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
				const float ik = 1.0f / ksc, iv = 1.0f / vsc;
				const u32 kq = e4m3x4(k0 * rs * ik, k1 * rs * ik, k2 * rs * ik, k3 * rs * ik);
				const u32 vq = e4m3x4(bf2f(vraw.x & 0xffff) * iv, bf2f(vraw.x >> 16) * iv, bf2f(vraw.y & 0xffff) * iv, bf2f(vraw.y >> 16) * iv);
				const int kvg = hp * 2 + nhh;
				*(u32*)(p.k_cache + crow * rowbytes + kvg * 64 + nq4 * 4) = kq;
				*(u32*)(p.v_cache + crow * rowbytes + kvg * 64 + nq4 * 4) = vq;
				const int ch = nhh * 4 + (nq4 >> 2), wi = (nq4 & 3) * 4;
				*(u32*)(newraw + ni * 128 + ((ch ^ ni) << 4) + wi) = kq;
				*(u32*)(newraw + 1024 + ni * 128 + ((ch ^ ni) << 4) + wi) = vq;
			}
		}
		u32 qa[2][4];
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			float f[16];
#pragma unroll
			for (int cg = 0; cg < 4; ++cg) {
				const uint2 x = qx[rh][cg];
				f[4 * cg] = bf2f(x.x & 0xffff); f[4 * cg + 1] = bf2f(x.x >> 16);
				f[4 * cg + 2] = bf2f(x.y & 0xffff); f[4 * cg + 3] = bf2f(x.y >> 16);
			}
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
			__syncwarp();
			red8[tid] = ss;
			__syncwarp();
			const float4 x4 = *(const float4*)(red8 + (tid & ~3));
			ss = (x4.x + x4.y) + (x4.z + x4.w);
			const float rs = rsqrtf(ss * (1.0f / 64) + 1e-5f);
			u32 w[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) w[e] = e4m3x4(f[4 * e] * rs, f[4 * e + 1] * rs, f[4 * e + 2] * rs, f[4 * e + 3] * rs);
			qa[0][rh] = w[0]; qa[0][2 + rh] = w[1];
			qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
		}
		kv_prologue();
#if XC_END
		if (tid == 0 && mid_pub >= 0) {
			xd_fence_acqrel();
			xd_red_relaxed(cntP + mid_pub, misc[43]);
		}
		mid_pub = -1;
#else
#endif
		if (tid == 256 && !complete) {
#if XC_END
			const int cfl = (int)xd_fdiv((pre[b] + 1) * G - 1, NU), clast = (int)xd_fdiv(pre[b + 1] * G - 1, NU);
			const int cn = (int)xd_fdiv((long long)cfl * NU, G), cl1 = (int)xd_fdiv((long long)(clast + 1) * NU, G);
			const int P = clast - cfl + 1;
			misc[32] = P;
			misc[33] = cfl;
			misc[34] = cn < pre[b] ? 1 : 0;
			misc[35] = P - (cl1 > pre[b + 1] ? 1 : 0);
			misc[36] = P <= NSL + 1 ? 1 << (c - cfl) : 1;
#else
			const int q = partial_cnt;
			const long long cfl = xd_fdiv((pre[b] + 1) * G - 1, NU);
			const int P = (int)(xd_fdiv(pre[b + 1] * G - 1, NU) - cfl) + 1;
			misc[16 + 4 * q] = P;
			misc[17 + 4 * q] = (int)cfl;
			misc[18 + 4 * q] = xd_fdiv(cfl * NU, G) < pre[b] ? 1 : 0;
			misc[19 + 4 * q] = max(max(max(1, min(R, p.comb_bytes / (P * 64 * 4))), (R + P - 1) / P), (R + 5 - 1) / 5);
#endif
		}
		WGS ws;
		WGC wc;
		wg_setup(ws, wc, rb, vt0, h, mt, lane);
		int scur = 0, siss = DST - 2;
		const int npair = (my_n + 1) >> 1;
		auto pair_body = [&](int pp, auto mk) {
			cp_wait<DST - 4>();
			fence_async();
			bar_sync(1 + li, 256);
#pragma unroll
			for (int x = 0; x < 2; ++x) {
				const int t = 2 * pp + DST - 2 + x;
				issue_kv(t, siss);
				pt_issue(t + PD);
				cp_commit();
				siss = siss == DST - 1 ? 0 : siss + 1;
			}
			const u32 st0 = (u32)((li * DST + scur) * STG);
			scur = scur == DST - 1 ? 0 : scur + 1;
			const bool two = 2 * pp + 1 < my_n;
			const u32 st1 = two ? (u32)((li * DST + scur) * STG) : st0;
			scur = scur == DST - 1 ? 0 : scur + 1;
			const int hi0 = npast - (li + 4 * pp) * TT;
			const int hi1 = two ? hi0 - 2 * TT : 0;
			xd_tile2<2>(ws, wc, qa, st0, st1, tig, 3 + wg, decltype(mk)::v && hi1 < TT, hi0, hi1, sc);
		};
#pragma unroll 1
#if XC_END
		for (int pp = 0; pp < npair - 1; ++pp) pair_body(pp, W2B<!(((3 & 2)))>());
		const bool endp = last_part && !complete;
		int r_old = 0;
		if (1 == 1 && tid == 256 && endp)
			r_old = xd_atom_relaxed((cntA + b), (1));
#else
		for (int pp = 0; pp < npair - 1; ++pp) pair_body(pp, W2B<!(0 ? (3 & 2) : (3 & 1))>());
#endif
		if (npair > 0) {
			const int pp = npair - 1;
			if (2 * pp + 1 < my_n) cp_wait<2>(); else cp_wait<0>();
			fence_async();
			bar_sync(1 + li, 256);
			const u32 st0 = (u32)((li * DST + scur) * STG);
			scur = scur == DST - 1 ? 0 : scur + 1;
			const bool two = 2 * pp + 1 < my_n;
			const u32 st1 = two ? (u32)((li * DST + scur) * STG) : st0;
			scur = scur == DST - 1 ? 0 : scur + 1;
			const int hi0 = npast - (li + 4 * pp) * TT;
			const int hi1 = two ? hi0 - 2 * TT : 0;
#pragma unroll 1
			for (int k2 = 0; k2 < (two ? 2 : 1); ++k2) {
				if (k2) { cp_wait<0>(); fence_async(); bar_sync(1 + li, 256); }
				const int hk = k2 ? hi1 : hi0;
				const int lo2[2] = {0, 0}, hi2[2] = {hk, hk};
				xd_tile(ws, wc, qa, k2 ? st1 : st0, tig, 3 + wg, hk < TT, lo2, hi2, sc);
			}
		}
		cp_wait<0>();
		do {} while (0); do {} while (0); do {} while (0); do {} while (0);
#if XC_END
#else
#endif
		if (has_new && li == (ntp & 1)) {
			bar_sync(1 + li, 256);
			const int tl = tid & 255;
			if (tl < 128) {
				const uint4 v = ((const uint4*)newraw)[tl];
				*(uint4*)(ring + li * DST * STG + (tl >> 6) * (TT * 128) + (tl & 63) * 16) = v;
			}
			for (int i = tl; i < 56 * 8; i += 256)
				*(uint4*)(ring + li * DST * STG + TT * 128 + 1024 + i * 16) = make_uint4(0, 0, 0, 0);
			fence_async();
			bar_sync(1 + li, 256);
			int lo[2] = {0, 0}, hi[2];
#pragma unroll
			for (int rh = 0; rh < 2; ++rh) hi[rh] = 2 * mt + rh + 1;
			xd_tile(ws, wc, qa, (u32)(li * DST * STG), tig, 3 + wg, true, lo, hi, sc);
		}
		__syncthreads();
#if XC_END
		float4* xch = (float4*)(last_part ? vtb : ring);
#else
		float4* xch = (float4*)ring;
#endif
		const int tt = tid & 255;
		if (li == 1) {
#pragma unroll
			for (int k = 0; k < 8; ++k) xch[k * 256 + tt] = make_float4(ws.o[4 * k], ws.o[4 * k + 1], ws.o[4 * k + 2], ws.o[4 * k + 3]);
			xch[8 * 256 + tt] = make_float4(ws.m[0], ws.m[1], ws.o[32], ws.o[34]);
		}
#if XC_END
		if (tid == 256 && endp) misc[40] = r_old;
#else
#endif
		__syncthreads();
#if XC_END
		const bool fin = endp && misc[40] == misc[35] - 1;
		if (fin && li == 1) {
			const int P = misc[32], cf = misc[33], sl0 = misc[34], own = c - cf;
			if (P <= NSL + 1) {
				const int need = ((1 << P) - 1) & ~(1 << own);
				if (tid == 256) misc[44] = xd_ld_acquire(cntP + b) & need;
				bar_sync(1 + li, 256);
#pragma unroll 1
				for (int nw = misc[44]; nw; nw &= nw - 1) {
					const int j = __ffs(nw) - 1, o = j < own ? j : j - 1;
					xc_fetch<SSZ>(p, hp, G, cf, sl0, own, o, 1, smem_u32(ring) + o * SSZ, tt, 256);
				}
			} else
			if (P <= NSL + 1) {
				const int need = ((1 << P) - 1) & ~(1 << own);
				int got = 0;
#pragma unroll 1
				while (true) {
					if (tid == 256) {
						int m;
						while ((m = xd_ld_acquire(cntP + b) & need) == got) __nanosleep(20);
						misc[44] = m;
					}
					bar_sync(1 + li, 256);
					const int m = misc[44];
#pragma unroll 1
					for (int nw = m & ~got; nw; nw &= nw - 1) {
						const int j = __ffs(nw) - 1, o = j < own ? j : j - 1;
						xc_fetch<SSZ>(p, hp, G, cf, sl0, own, o, 1, smem_u32(ring) + o * SSZ, tt, 256);
					}
					got = m;
					if (got == need) break;
					bar_sync(1 + li, 256);
				}
				if (tid == 256) { cntA[b] = 0; cntP[b] = 0; }
			} else {
				if (tid == 256) {
					while ((xd_ld_acquire(cntP + b) & ((~0))) < P - 1) __nanosleep(20);
					cntA[b] = 0; cntP[b] = 0;
				}
				bar_sync(1 + li, 256);
				xc_fetch<SSZ>(p, hp, G, cf, sl0, own, 0, min(P - 1, NSL), smem_u32(ring), tt, 256);
			}
		}
#else
#endif
		if (li == 0) {
			const float4 ml = xch[8 * 256 + tt];
			const float m1[2] = {ml.x, ml.y}, l1[2] = {ml.z, ml.w};
			float a0[2], a1[2], M[2], Ls[2];
#pragma unroll
			for (int rh = 0; rh < 2; ++rh) {
				M[rh] = fmaxf(ws.m[rh], m1[rh]);
				const float ms = M[rh] == __int_as_float(0xff800000) ? 0.f : M[rh];
				a0[rh] = ex2(ws.m[rh] - ms); a1[rh] = ex2(m1[rh] - ms);
				Ls[rh] = ws.o[32 + 2 * rh] * a0[rh] + l1[rh] * a1[rh];
			}
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				const float4 x = xch[k * 256 + tt];
				ws.o[4 * k] = ws.o[4 * k] * a0[0] + x.x * a1[0];
				ws.o[4 * k + 1] = ws.o[4 * k + 1] * a0[0] + x.y * a1[0];
				ws.o[4 * k + 2] = ws.o[4 * k + 2] * a0[1] + x.z * a1[1];
				ws.o[4 * k + 3] = ws.o[4 * k + 3] * a0[1] + x.w * a1[1];
			}
			if (complete) {
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) {
					const int r = (2 * mt + rh) * 16 + h * 8 + g;
					const float inv = __fdividef(vsc, Ls[rh]);
					float v[16], ss = 0.f;
#pragma unroll
					for (int m = 0; m < 4; ++m) {
						v[4 * m] = ws.o[8 * m + 2 * rh] * inv; v[4 * m + 1] = ws.o[8 * m + 4 + 2 * rh] * inv;
						v[4 * m + 2] = ws.o[8 * m + 2 * rh + 1] * inv; v[4 * m + 3] = ws.o[8 * m + 4 + 2 * rh + 1] * inv;
					}
#pragma unroll
					for (int e = 0; e < 16; ++e) ss += v[e] * v[e];
					__syncwarp();
					red8[tid] = ss;
					__syncwarp();
					const float4 x4 = *(const float4*)(red8 + (tid & ~3));
					const float rs = rsqrtf(((x4.x + x4.y) + (x4.z + x4.w)) * (1.0f / 64) + 1e-5f);
#pragma unroll
					for (int m = 0; m < 4; ++m) {
						const int c4 = 4 * m + tig;
						const uint2 gr = xd_gate(p, hp, b, r, c4);
						const float y0 = __fdividef(v[4 * m] * rs, 1.f + __expf(-bf2f(gr.x & 0xffff)));
						const float y1 = __fdividef(v[4 * m + 1] * rs, 1.f + __expf(-bf2f(gr.x >> 16)));
						const float y2 = __fdividef(v[4 * m + 2] * rs, 1.f + __expf(-bf2f(gr.y & 0xffff)));
						const float y3 = __fdividef(v[4 * m + 3] * rs, 1.f + __expf(-bf2f(gr.y >> 16)));
						const int j = r >> 4, hl = r & 15;
						*(uint2*)(p.out + ((long long)b * L + j) * (hq * 64) + (long long)(hp * 16 + hl) * 64 + c4 * 4) =
								make_uint2((u32)f2bf(y0) | ((u32)f2bf(y1) << 16), (u32)f2bf(y2) | ((u32)f2bf(y3) << 16));
					}
				}
			} else {
				const int slot = first_seg ? 0 : 1;
#if XC_END
				if (fin) bar_sync(1 + li, 256);
				unsigned char* dst = fin ? vtb : (unsigned char*)(p.ws + (((long long)hp * G + c) * 2 + slot) * SLOT);
#else
				unsigned char* dst = (unsigned char*)(p.ws + (((long long)hp * G + c) * 2 + slot) * SLOT);
#endif
				float* dml = (float*)(dst + R * 64 * 2);
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) {
					const int r = (2 * mt + rh) * 16 + h * 8 + g;
					const float inv = Ls[rh] > 0.f ? 1.f / Ls[rh] : 0.f;
#pragma unroll
					for (int m = 0; m < 4; ++m)
						*(uint2*)(dst + (r * 64 + 16 * m + 4 * tig) * 2) =
								make_uint2(wh_cvt(ws.o[8 * m + 4 + 2 * rh] * inv, ws.o[8 * m + 2 * rh] * inv),
													 wh_cvt(ws.o[8 * m + 4 + 2 * rh + 1] * inv, ws.o[8 * m + 2 * rh + 1] * inv));
					if (tig == 0) { dml[r] = M[rh]; dml[R + r] = Ls[rh]; }
				}
			}
		}
#if XC_END
		if (tid == 0) {
			if (!complete && !last_part) { mid_pub = b; misc[43] = misc[36]; }
			misc[41] = !complete && last_part ? (fin ? 2 : 1) : 0;
			misc[42] = b;
		}
#else
		if (!complete) { if (tid == 0) misc[24 + partial_cnt] = b; ++partial_cnt; }
		first_seg = 0;
#endif
		__syncthreads();
	}
#if XC_END
	const int endrole = misc[41], endb = misc[42];
#else
	if (partial_cnt == 0) return;
	int* cnt = p.counters + hp * 2048;
	if (tid == 0) {
		xd_fence_acqrel();
		int old[2];
#pragma unroll
		for (int q = 0; q < 2; ++q) old[q] = q < partial_cnt ? xd_atom_relaxed(cnt + misc[24 + q], 1) : 0;
		xd_fence_acqrel();
#pragma unroll
		for (int q = 0; q < 2; ++q)
			if (q < partial_cnt) {
				const int P = misc[16 + 4 * q], rpc = misc[19 + 4 * q], K = (R + rpc - 1) / rpc;
				misc[3 * q] = old[q] >= P - K ? old[q] - (P - K) : -1;
				misc[3 * q + 2] = old[q] == P - 1;
			}
	}
	__syncthreads();
#endif
#if XC_END
	if (endrole == 0) return;
	if (endrole == 1) {
		if (tid == 0) { xd_fence_acqrel(); xd_red_relaxed(cntP + endb, misc[36]); }
#else
	const int qfirst = (partial_cnt == 2 && !misc[2] && misc[5]) ? 1 : 0;
	float* red = (float*)ring;
#pragma unroll 1
	for (int qi = 0; qi < partial_cnt; ++qi) {
		const int q = qi ^ qfirst;
		const int ci = misc[3 * q];
		if (ci < 0) continue;
		const int bb = misc[24 + q];
		const int P = misc[16 + 4 * q], cf = misc[17 + 4 * q], sl0 = misc[18 + 4 * q], rpc = misc[19 + 4 * q];
		const int K = (R + rpc - 1) / rpc;
#endif
#if XC_END
		return;
	}
	if (misc[32] <= NSL + 1) {
		const int P = misc[32], cf = misc[33], sl0 = misc[34], own = c - cf;
		const int need = ((1 << P) - 1) & ~(1 << own);
		float* wtab = (float*)(ring + NSL * SSZ);
		float* stab = wtab + (NSL + 1) * R;
		float* linv = stab + R;
		const u32 sb = smem_u32(ring);
		const int c4 = tid & 15, r0 = tid >> 4;
		uint2 gr[4];
#pragma unroll
		for (int it = 0; it < 4; ++it) gr[it] = xd_gate(p, hp, endb, r0 + 32 * it, c4);
		float4 acc[4];
#pragma unroll
		for (int it = 0; it < 4; ++it) acc[it] = make_float4(0.f, 0.f, 0.f, 0.f);
		float Mr = __int_as_float(0xff800000), Lr = 0.f;
		int got = misc[44];
		auto smask = [&](int jm) { return (jm & ((1 << own) - 1)) | ((jm >> (own + 1)) << own); };
		int um = (1 << NSL) | smask(got);
#pragma unroll 1
		for (int rnd = 0;; ++rnd) {
			cp_wait<0>();
			__syncthreads();
			if (tid < R) {
				float Mn = Mr;
#pragma unroll 1
				for (int u = um; u; u &= u - 1) {
					const int sl = __ffs(u) - 1;
					Mn = fmaxf(Mn, *(const float*)((sl < NSL ? ring + sl * SSZ : vtb) + R * 64 * 2 + 4 * tid));
				}
				const float ms = Mn == __int_as_float(0xff800000) ? 0.f : Mn;
				const float s_ = ex2(Mr - ms);
				float Ln = Lr * s_;
#pragma unroll 1
				for (int u = um; u; u &= u - 1) {
					const int sl = __ffs(u) - 1;
					const float* ml = (const float*)((sl < NSL ? ring + sl * SSZ : vtb) + R * 64 * 2);
					const float w = ml[R + tid] * ex2(ml[tid] - ms);
					wtab[sl * R + tid] = w;
					Ln += w;
				}
				stab[tid] = s_;
				linv[tid] = vsc / Ln;
				Mr = Mn;
				Lr = Ln;
			}
			__syncthreads();
#pragma unroll
			for (int it = 0; it < 4; ++it) {
				const float s_ = stab[r0 + 32 * it];
				acc[it].x *= s_; acc[it].y *= s_; acc[it].z *= s_; acc[it].w *= s_;
			}
#pragma unroll 1
			for (int u = um; u; u &= u - 1) {
				const int sl = __ffs(u) - 1;
				const unsigned char* src = (sl < NSL ? ring + sl * SSZ : vtb) + (r0 * 64 + 4 * c4) * 2;
				const float* wt = wtab + sl * R + r0;
#pragma unroll
				for (int it = 0; it < 4; ++it) {
					const float w = wt[32 * it];
					const uint2 v = *(const uint2*)(src + 32 * it * 64 * 2);
					acc[it].x += w * wh_lo(v.x); acc[it].y += w * wh_hi(v.x); acc[it].z += w * wh_lo(v.y); acc[it].w += w * wh_hi(v.y);
				}
			}
			if (got == need) break;
			um = 0;
#pragma unroll 1
			do {
				if (tid == 0) {
					int m;
					while ((m = xd_ld_acquire(cntP + endb) & need) == got) __nanosleep(20);
					misc[45] = m;
				}
				__syncthreads();
				const int m = misc[45];
#pragma unroll 1
				for (int nw = m & ~got; nw; nw &= nw - 1) {
					const int j = __ffs(nw) - 1, o = j < own ? j : j - 1;
					um |= 1 << o;
					xc_fetch<SSZ>(p, hp, G, cf, sl0, own, o, 1, sb + o * SSZ, tid, 512);
				}
				got = m;
			} while (1 == 2 && got != need);
		}
		if (tid == 0) { cntA[endb] = 0; cntP[endb] = 0; }
#else
		if (tid == 0 && !misc[3 * q + 2] && !(0 && misc[26 + q])) { while (xd_ld_acquire(cnt + bb) < P) __nanosleep(20); }
		__syncthreads();
#endif
#if XC_END
#pragma unroll
		for (int it = 0; it < 4; ++it) xc_epi16(p, hp, endb, r0 + 32 * it, c4, acc[it], linv[r0 + 32 * it], gr[it]);
		return;
	}
	{
		const int P = misc[32], cf = misc[33], sl0 = misc[34], own = c - cf;
		float* wtab = (float*)(ring + NSL * SSZ);
		float* stab = wtab + (NSL + 1) * R;
		float* lfin = stab + R;
		const u32 sb = smem_u32(ring);
		uint2 gr[4];
#pragma unroll
		for (int it = 0; it < 4; ++it) { const int item = it * 512 + tid; gr[it] = xd_gate(p, hp, endb, item >> 4, item & 15); }
		float4 acc[4];
#pragma unroll
		for (int it = 0; it < 4; ++it) acc[it] = make_float4(0.f, 0.f, 0.f, 0.f);
		float Mr = __int_as_float(0xff800000), Lr = 0.f;
		const int nothers = P - 1;
		int done_ = 0;
#else
		const int r0 = ci * rpc, r1 = min(R, r0 + rpc);
		const int items = (0 == 2 && misc[3 * q + 2] && P > K) ? 0 : (r1 - r0) * 16;
#endif
#pragma unroll 1
#if XC_END
		for (int ch = 0;; ++ch) {
			const int n = min(nothers - done_, NSL);
			if (ch > 0) xc_fetch<SSZ>(p, hp, G, cf, sl0, own, done_, n, sb, tid, 512);
			cp_wait<0>();
			__syncthreads();
			if (tid < R) {
				float mk[NSL + 1], lk[NSL + 1];
#else
		for (int i0 = 0; i0 < items; i0 += blockDim.x) {
			const int nitem = min((int)blockDim.x, items - i0);
			const int pg_n = max(1, (int)blockDim.x / nitem);
			const int it_ = tid % nitem, pg = tid / nitem;
			const int r = r0 + ((i0 + it_) >> 4), c4 = (i0 + it_) & 15;
			float mx = __int_as_float(0xff800000), ls = 0.f;
			float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
			const uint2 gr = tid < nitem ? xd_gate(p, hp, bb, r, c4) : make_uint2(0, 0);
			{
				float wsum = 0.f, Mx = __int_as_float(0xff800000);
				float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
				const bool act = tid < nitem;
				const int lr = lane & 16;
				if (tid < ((nitem + 31) & ~31)) {
#pragma unroll 1
					for (int q0 = 0; q0 < P; q0 += 16) {
						const int pu = q0 + c4;
						float mu = __int_as_float(0xff800000), lu = 0.f;
						if (act && pu < P) {
							const float* wml = (const float*)((const unsigned char*)(p.ws + (((long long)hp * G + cf + pu) * 2 + (pu == 0 ? sl0 : 0)) * SLOT) + R * 64 * 2);
							mu = __ldcg(wml + r); lu = __ldcg(wml + R + r);
						}
						uint2 o16[16];
#endif
#pragma unroll
#if XC_END
				for (int sl = 0; sl <= NSL; ++sl) {
					const bool u = sl < n || (ch == 0 && sl == NSL);
					const float* ml = (const float*)((sl < NSL ? ring + sl * SSZ : vtb) + R * 64 * 2);
					mk[sl] = u ? ml[tid] : __int_as_float(0xff800000);
					lk[sl] = u ? ml[R + tid] : 0.f;
				}
				float Mn = Mr;
#else
						for (int u = 0; u < 16; ++u) {
							const int pq = q0 + u;
							o16[u] = make_uint2(0, 0);
							if (act && pq < P)
								o16[u] = __ldcg((const uint2*)((const unsigned char*)(p.ws + (((long long)hp * G + cf + pq) * 2 + (pq == 0 ? sl0 : 0)) * SLOT) + (r * 64 + c4 * 4) * 2));
						}
						float mx = mu;
#endif
#pragma unroll
#if XC_END
				for (int sl = 0; sl <= NSL; ++sl) Mn = fmaxf(Mn, mk[sl]);
				const float ms = Mn == __int_as_float(0xff800000) ? 0.f : Mn;
				const float s_ = ex2(Mr - ms);
				float Ln = Lr * s_;
#else
						for (int off = 1; off < 16; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
						const float Mn = fmaxf(Mx, mx);
						const float ms = Mn == __int_as_float(0xff800000) ? 0.f : Mn;
						const float sc0 = ex2(Mx - ms);
						const float wt = lu * ex2(mu - ms);
						float wsl = wt;
#endif
#pragma unroll
#if XC_END
				for (int sl = 0; sl <= NSL; ++sl) {
					const float w = lk[sl] * ex2(mk[sl] - ms);
					wtab[sl * R + tid] = w;
					Ln += w;
				}
				stab[tid] = s_;
				lfin[tid] = Ln;
				Mr = Mn;
				Lr = Ln;
			}
			__syncthreads();
#else
						for (int off = 1; off < 16; off <<= 1) wsl += __shfl_xor_sync(0xffffffffu, wsl, off);
						wsum = wsum * sc0 + wsl;
						a4.x *= sc0; a4.y *= sc0; a4.z *= sc0; a4.w *= sc0;
#endif
#pragma unroll
#if XC_END
			for (int it = 0; it < 4; ++it) {
				const int item = it * 512 + tid, r = item >> 4, c4 = item & 15;
				const float s_ = stab[r];
				float4 a = acc[it];
				a.x *= s_; a.y *= s_; a.z *= s_; a.w *= s_;
#else
						for (int u = 0; u < 16; ++u) {
							const float w = __shfl_sync(0xffffffffu, wt, lr + u);
							a4.x += w * wh_lo(o16[u].x); a4.y += w * wh_hi(o16[u].x); a4.z += w * wh_lo(o16[u].y); a4.w += w * wh_hi(o16[u].y);
						}
						Mx = Mn;
					}
					xc_epi16(p, hp, bb, r, c4, a4, act ? vsc / wsum : 0.f, gr, act);
				}
				__syncthreads();
				continue;
			}
			if (pg < pg_n) {
#pragma unroll 1
				for (int pp0 = pg; pp0 < P; pp0 += 8 * pg_n) {
					float m8[8], l8[8];
					float4 x8[8];
#endif
#pragma unroll
#if XC_END
				for (int sl = 0; sl <= NSL; ++sl) {
					if (sl < n || (ch == 0 && sl == NSL)) {
						const float w = wtab[sl * R + r];
						const uint2 v = *(const uint2*)((sl < NSL ? ring + sl * SSZ : vtb) + (r * 64 + 4 * c4) * 2);
						a.x += w * wh_lo(v.x); a.y += w * wh_hi(v.x); a.z += w * wh_lo(v.y); a.w += w * wh_hi(v.y);
#else
					for (int u = 0; u < 8; ++u) {
						const int pq = pp0 + u * pg_n;
						m8[u] = __int_as_float(0xff800000); l8[u] = 0.f; x8[u] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (pq < P) {
							const float* w = p.ws + (((long long)hp * G + cf + pq) * 2 + (pq == 0 ? sl0 : 0)) * SLOT;
							m8[u] = __ldcg(w + R * 64 + r); l8[u] = __ldcg(w + R * 64 + R + r);
							x8[u] = __ldcg((const float4*)(w + r * 64 + c4 * 4));
						}
					}
#pragma unroll
					for (int u = 0; u < 8; ++u) {
						const float mn = fmaxf(mx, m8[u]);
						const float ms = mn == __int_as_float(0xff800000) ? 0.f : mn;
						const float a = ex2(mx - ms), wt = ex2(m8[u] - ms);
						acc.x = acc.x * a + x8[u].x * wt; acc.y = acc.y * a + x8[u].y * wt;
						acc.z = acc.z * a + x8[u].z * wt; acc.w = acc.w * a + x8[u].w * wt;
						ls = ls * a + l8[u] * wt;
						mx = mn;
#endif
					}
				}
#if XC_END
				acc[it] = a;
#else
				if (pg_n > 1) {
					float* rr = red + (long long)(pg * nitem + it_) * 6;
					rr[0] = mx; rr[1] = ls; rr[2] = acc.x; rr[3] = acc.y; rr[4] = acc.z; rr[5] = acc.w;
				}
#endif
			}
#if XC_END
			done_ += n;
			if (done_ >= nothers) break;
#else
			if (pg_n > 1) {
				__syncthreads();
				if (tid < nitem) {
					float Mx = __int_as_float(0xff800000);
					for (int q2 = 0; q2 < pg_n; ++q2) Mx = fmaxf(Mx, red[(q2 * nitem + tid) * 6]);
					const float ms = Mx == __int_as_float(0xff800000) ? 0.f : Mx;
					ls = 0.f; acc = make_float4(0.f, 0.f, 0.f, 0.f);
					for (int q2 = 0; q2 < pg_n; ++q2) {
						const float* rr = red + (q2 * nitem + tid) * 6;
						const float wt = ex2(rr[0] - ms);
						ls += wt * rr[1]; acc.x += wt * rr[2]; acc.y += wt * rr[3]; acc.z += wt * rr[4]; acc.w += wt * rr[5];
					}
				}
			}
			if (tid < ((nitem + 31) & ~31)) xd_epi16(p, hp, bb, r, c4, acc, ls, vsc, tid < nitem, gr);
#endif
			__syncthreads();
		}
#if XC_END
#pragma unroll
		for (int it = 0; it < 4; ++it) {
			const int item = it * 512 + tid, r = item >> 4, c4 = item & 15;
			xc_epi16(p, hp, endb, r, c4, acc[it], vsc / lfin[r], gr[it]);
		}
#else
#endif
#if XC_END
#else
		if (tid == 0) {
			if (K == 1) { cnt[bb] = 0; }
			else {
				const int d = atomicAdd(cnt + 1024 + bb, 1);
				if (d == K - 1) { cnt[bb] = 0; cnt[1024 + bb] = 0; }
			}
		}
#endif
	}
}
extern "C" __global__ void __launch_bounds__(512, 1) attn_xd_v8f(const XP p) { xd_v8f<5>(p); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
"""
class _XDMod(_Nvrtc):
	def __init__(self, extra=()):
		super().__init__(_XD_SRC, "xd.cu", ["-default-device", "-lineinfo", *("-D" + e for e in extra)])

	def launch(self, name, grid, block, smem, args):
		self.run(name, grid, block, smem, args)


_XC_OVH = 256
_XD_MOD = None
_XC_MOD = None
_XD_NSM = None
_XD_DST = 5
_XD_SMEM = 1024 + 2 * _XD_DST * 16384 + 4 * 4 * 2304 + 2 * 8 * 80 * 4 + 2048 + 257 * 8 + 256 * 4 + 64 * 4 + 512 * 4
_XD_SLOT = 128 * 66
_XD_WS = {}


def _xd_workspace(device):
	key = str(device)
	w = _XD_WS.get(key)
	if w is None:
		w = (torch.empty(4 * _XD_NSM * 2 * _XD_SLOT, dtype=torch.float32, device=device),
			 torch.zeros(4 * 2048, dtype=torch.int32, device=device),
			 torch.empty(64, dtype=torch.int32, device=device))
		_XD_WS[key] = w
	return w


def _xd_kernel_fn(data):
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
	qkv = data["qkv"]
	dev = qkv.device
	pt = data["page_table"]
	out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
	span = pt.shape[1] * cfg["page_size"]
	G = max(1, min(_XD_NSM, (B * (span + 1) + 255) // 256))
	ws, cnt, srtw = _xd_workspace(dev)
	args = b"".join(struct.pack("Q", t.data_ptr()) for t in (
		qkv, data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
		pt, out, ws, cnt))
	args += struct.pack("qqqqqq", B, pt.shape[1], hkv, qkv.shape[-1], G, pt.numel())
	args += struct.pack("fiii", cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), 32768, hq,
						 data["k_cache"].numel() // (hkv * 64))
	args += struct.pack("Q", ws.data_ptr() + (ws.numel() - 1048576) * 4)
	args += struct.pack("dq", 1.0 / G, 0xffffffff // (G + 1))
	args += struct.pack("Qq", srtw.data_ptr(), 0)
	use_xc = 6 * B >= G
	(_XC_MOD if use_xc else _XD_MOD).run("attn_xd_v8f", (G, hkv // 2), 512, _XD_SMEM, args, pdl=B * L >= 97)
	return out


def _dl_build_xd():
	global _XD_MOD, _XC_MOD, _XD_NSM
	_XD_NSM = torch.cuda.get_device_properties(0).multi_processor_count
	if _XD_MOD is None:
		_XD_MOD = _XDMod(["XC_END=0"])
		_XC_MOD = _XDMod(["XC_END=1", f"XD_OVH={_XC_OVH}"])

def _dl_xd_ok(cfg):
	return (cfg["q_len"] == 8 and not cfg["window"] and not cfg["rope_theta"]
			and cfg["page_size"] == 1 and cfg["head_dim"] == 64
			and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16
			and 1 < cfg["batch"] <= 128)


def _dl_pool_router_eight(h, hr, state):
	st = state['bfp']['E8']; ent = st['ents']['pooler']
	pooled = torch.empty((8,4096), dtype=torch.bfloat16, device=h.device)
	if st.get('dp'):
		part = torch.empty((8, 8, 256), dtype=torch.float32, device=h.device)
		dlbf__e8__dp_launch(h, hr, pooled, part, st)
		return pooled, part
	logits = torch.empty((8,256), dtype=torch.float32, device=h.device)
	args = struct.pack('<QQiiQQQ', h.data_ptr(), pooled.data_ptr(), 8, 0,
					   hr.data_ptr(), state['router_fp32'].data_ptr(), logits.data_ptr())
	st['mod'].launch('m8_pool_router', 512, ent['nt'], args)
	return pooled, logits


_XB1_SRC = r"""#define XB1_TORD 1
#define XB1_NTE 1
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define NEG_INF __int_as_float(0xff800000)
#define XB1_PAR0 0
#define XB1_LD 0
#define XB1_BFP 0
#define XB1_EARLYP 0
#define XB1_NL 4
#define XB1_HD8 0
#define XB1_NTHR (128 * XB1_NL)
#define XB1_NCP (128 * XB1_NL)
#define XB1_LAST2 0
#define XB1_TAU 8.f
#define XB1_REF 64.f
#define XB1_EWARM 2
#define XB1_QDEP 1
#define XB1_NC 4
#define XB1_ACS 1088
#ifndef XB1_GC
#define XB1_GC 0
#endif
#define XB1_PW 2
#define XW_CNTW 160000
#define XW_LCNT2 4
#define XB1_PCNT XW_CNTW
#define XB1_LCI2(par, hd) (XW_LCNT2 + 2 * (par) + (hd))
#define XB1_LISTB(hd) (XW_LIST + 256 * (hd))
#define XW_CNTB 3
#define XW_LIST 16
#define XW_ACC 512
#define XW_SLOT (XW_ACC + 2 * XB1_NC * XB1_ACS)
#define XW_SLOTSZ 1088
struct XP {
	const u16* qkv; const long long* cache_loc; const int* seq_lens;
	unsigned char* kc; unsigned char* vc; const float* ksc; const float* vsc;
	const int* pt; u16* out; int* ws;
	long long cache_rows;
	int width; int seq_g; int G; int hq;
	float qscale; int qstride;
};
__device__ __forceinline__ u32 xa_smem(const void* p) { return (u32)__cvta_generic_to_shared(p); }
#define XB1_EVF 1
__device__ __forceinline__ u64 xa_pol_ef() { u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void xa_cp16e(u32 dst, const void* src, int bytes, u64 pol) {
	if (XB1_EVF)
		asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(bytes), "l"(pol) : "memory");
	else
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ float xa_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float xa_bf(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 xa_e4m3x4(float a, float b, float c, float d) {
	u16 lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
	return (u32)lo | ((u32)hi << 16);
}
__device__ __forceinline__ u32 xa_prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void xa_ldsm4t(u32 a, u32& x0, u32& x1, u32& x2, u32& x3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(a) : "memory");
}
__device__ __forceinline__ int xa_ldg_s32(const int* a, bool pr) {
	int v = 0; asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t@p ld.global.nc.b32 %0, [%1];\n\t}\n" : "+r"(v) : "l"(a), "r"((int)pr)); return v;
}
__device__ __forceinline__ uint4 xa_ldg_v4(const void* a) {
	uint4 v; asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ void xa_red4(float* a, float4 v) {
	asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void xa_red1(float* a, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(v) : "memory"); }
__device__ __forceinline__ int xa_atom_inc_acqrel(int* p, u32 b) {
	u32 r; asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(b) : "memory"); return (int)r;
}
#define XTR(k) do {} while (0)
#define XTE_(ws, k) do {} while (0)
#define XTD_(ws, k, dep) do {} while (0)
__device__ __forceinline__ void xa1_epi4(int* ws, const u16* qkv, u16* out, int hq, int par, int real, int row, int j, float vsc) {
		if (real) XTE_(ws, 7);
		const float* ac0 = (const float*)(ws + XW_ACC) + par * XB1_NC * XB1_ACS;
		float4 y4[XB1_NC];
		float lk[XB1_NC];
#pragma unroll
		for (int k = 0; k < XB1_NC; ++k) {
			y4[k] = __ldcg((const float4*)(ac0 + k * XB1_ACS + row * 64 + 4 * j));
			lk[k] = __ldcg(ac0 + k * XB1_ACS + 1024 + row);
		}
		const int nl = real ? __ldcg(ws + XB1_LCI2(par, row >> 3)) : 0;
		const uint2 gw = *(const uint2*)(qkv + (hq + 4) * 64 + row * 64 + 4 * j);
		float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
		float Lr = 0.f;
#pragma unroll
		for (int k = 0; k < XB1_NC; ++k) { y.x += y4[k].x; y.y += y4[k].y; y.z += y4[k].z; y.w += y4[k].w; Lr += lk[k]; }
		if (real && y.x != 1.2345f) XTE_(ws, 8);
		if (nl > 0) {
			float M = Lr > 0.f ? XB1_REF : NEG_INF;
#pragma unroll 1
			for (int q = 0; q < nl; ++q) {
				const float* sl = (const float*)(ws + XW_SLOT) + __ldcg(ws + XB1_LISTB(row >> 3) + q) * XW_SLOTSZ;
				const float m2 = __ldcg(sl + 1024 + row), l2 = __ldcg(sl + 1040 + row);
				const float4 x = __ldcg((const float4*)(sl + row * 64 + 4 * j));
				const float mn = fmaxf(M, m2), ms = mn == NEG_INF ? 0.f : mn;
				const float f0 = xa_ex2(M - ms), f1 = xa_ex2(m2 - ms);
				y.x = y.x * f0 + x.x * f1; y.y = y.y * f0 + x.y * f1; y.z = y.z * f0 + x.z * f1; y.w = y.w * f0 + x.w * f1;
				Lr = Lr * f0 + l2 * f1;
				M = mn;
			}
		}
		const float inv = __fdividef(vsc, Lr);
		const float a0 = y.x * inv, a1 = y.y * inv, a2 = y.z * inv, a3 = y.w * inv;
		float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
		for (int o2 = 8; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		if (real && rs != 1.2345f) XTE_(ws, 9);
		const float z0 = __fdividef(a0 * rs, 1.f + __expf(-xa_bf(gw.x & 0xffff))), z1 = __fdividef(a1 * rs, 1.f + __expf(-xa_bf(gw.x >> 16)));
		const float z2 = __fdividef(a2 * rs, 1.f + __expf(-xa_bf(gw.y & 0xffff))), z3 = __fdividef(a3 * rs, 1.f + __expf(-xa_bf(gw.y >> 16)));
		u32 ob0, ob1;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(ob0) : "f"(z1), "f"(z0));
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(ob1) : "f"(z3), "f"(z2));
		if (real) *(uint2*)(out + row * 64 + 4 * j) = make_uint2(ob0, ob1);
		if (real) XTE_(ws, 10);
}
#define X1SYNC() asm volatile("bar.sync 0, %0;" :: "n"(XB1_NTHR) : "memory")
#define XB1_MS 68
__device__ __forceinline__ u64 xa_gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
__device__ __forceinline__ void xa_wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void xa_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void xa_wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void xa_regf(float (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void xa_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void xa_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void xa_mb_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void xa_mb_inval(u32 a) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void xa_mb_cparrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ bool xa_mb_test(u32 a, u32 par) {
	u32 r; asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(r) : "r"(a), "r"(par) : "memory");
	return r != 0;
}
template <int ACC> __device__ __forceinline__ void xa_wg_ss8(float (&d)[4], u64 a, u64 b) {
	if (ACC)
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 1, 1, 1;\n"
								 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b));
	else
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, 0, 1, 1;\n"
								 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(a), "l"(b));
}
template <int N> struct XIC { static constexpr int value = N; };
#define XB1_BAT 2
#define XH_NL (XB1_HD8 ? 8 : 4)
#define XH_TS (XH_NL / 2)
__device__ __forceinline__ void xh_pv(float (&d)[4], const u32 (&a)[8], int k, u64 b) {
	asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[4 * k]), "r"(a[4 * k + 1]), "r"(a[4 * k + 2]), "r"(a[4 * k + 3]), "l"(b));
}
__device__ __forceinline__ bool xh_bar_and(u32 id, bool v) {
	u32 r; asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.u32 %0, 1, 0, q;\n}\n"
											: "=r"(r) : "r"((u32)v), "r"(id) : "memory");
	return r != 0;
}
__device__ __forceinline__ bool xh_bar_or(u32 id, bool v) {
	u32 r; asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, %2, 128, p;\nselp.u32 %0, 1, 0, q;\n}\n"
											: "=r"(r) : "r"((u32)v), "r"(id) : "memory");
	return r != 0;
}
__device__ __forceinline__ void xb_mb_wait(u32 a, u32 par) {
	asm volatile("{\n.reg .pred P1;\nXBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra XBW_%=;\n}\n" :: "r"(a), "r"(par) : "memory");
}
#define XB1_FCP1 1
#define XB1_L1P 0
#define XL_PO(w, r) ((float*)(sbp + (w) * 12288) + (r) * XB1_MS)
#define XL_PML(w) ((float*)(sbp + (w) * 12288) + 16 * XB1_MS)
extern "C" __global__ void __launch_bounds__(XB1_NTHR, 4 / XB1_NL) xb_d1f(const XP p) {
	extern __shared__ __align__(128) unsigned char xsmL[];
	__shared__ int xl_last;
	__shared__ __align__(128) unsigned char xh_p[XH_NL][512 * (XB1_BAT > 1 ? 2 : 1)];
	__shared__ __align__(16) float xh_lp[XH_NL][8][68];
	__shared__ float xh_lw[XH_NL][4][8], xh_me[XH_NL][8], xh_mx[XH_NL][4][8];
	__shared__ __align__(8) unsigned long long xl_mb[3 * XB1_NL + 1];
	const u32 mbb = xa_smem(xl_mb);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int li = warp >> 2, wl = warp & 3, tl = tid & 127;
	const int c = blockIdx.x;
	constexpr int G = XB1_GC;
	const u32 rb = (xa_smem(xsmL) + 1023u) & ~1023u;
	unsigned char* sbp = xsmL + (rb - xa_smem(xsmL));
	const u32 ring = rb + li * 49152, qt = rb + XB1_NL * 49152 + li * 1024;
	XTR(0);
	const bool lastc = c == G - 1;
	int n = p.seq_g;
	auto cstart = [&](int cc, int nn) -> u32 { return min((u32)nn, ((u32)cc * (u32)(nn + XB1_LD)) / (u32)G); };
	u32 a0 = cstart(c, n);
	int nc = (int)(cstart(c + 1, n) - a0);
	constexpr int NT = 3 * XB1_NL;
	const int ttk = tid >> 3, tch = tid & 7;
	int ent[NT];
#pragma unroll
	for (int T = 0; T < NT; ++T) ent[T] = xa_ldg_s32(p.pt + a0 + T * 64 + ttk, T * 64 + ttk < nc && (!XB1_HD8 || tid < XB1_NCP));
	if (tid == 0) {
#pragma unroll
		for (int T = 0; T < NT + (XB1_TORD == 2); ++T) xa_mb_init(mbb + 8 * T, XB1_NCP);
	}
	int r0 = 0, r1 = 0;
	int seq = __ldg(p.seq_lens);
	float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
	const int par0 = (XB1_PAR0 || XB1_PW == 1) ? (__ldcg(p.ws + XB1_PCNT) >= G ? 1 : 0) : 0;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int qr = tl >> 3, qk = tl & 7;
	const int qdep = (XB1_QDEP && !XB1_TORD) ? ((r0 ^ r1) & (p.qstride >> 16)) : 0;
	const uint4 qx = xa_ldg_v4(p.qkv + qr * 64 + qk * 8 + qdep);
	if (tid < 16) asm volatile("prefetch.global.L2 [%0];" :: "l"(p.qkv + (p.hq + 4) * 64 + tid * 64));
	uint2 nkr = make_uint2(0, 0), nvr = make_uint2(0, 0);
	long long ncr = 0;
	if (XB1_NTE && lastc) {
		const u16* kp = p.qkv + p.hq * 64 + lane * 4;
		asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(nkr.x), "=r"(nkr.y) : "l"(kp) : "memory");
		asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(nvr.x), "=r"(nvr.y) : "l"(kp + 2 * 64) : "memory");
		asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(ncr) : "l"(p.cache_loc));
	}
	const u64 pol = xa_pol_ef();
	int nv = 0, ntile = 0, my_n = 0;
	xa_bar(0, XB1_NTHR);
#pragma unroll 1
	for (int att = 0; att < 2; ++att) {
#pragma unroll
		for (int T = 0; T < NT; ++T)
			if ((unsigned long long)(unsigned)ent[T] >= (unsigned long long)p.cache_rows) ent[T] = 0;
		nv = nc + (lastc ? 1 : 0);
		ntile = (nv + 63) >> 6;
		my_n = ntile > li ? (ntile - li + XB1_NL - 1) / XB1_NL : 0;
#pragma unroll
		for (int T = 0; T < NT; ++T) {
			if (T < ntile && (!XB1_HD8 || tid < XB1_NCP)) {
				const int idx = T * 64 + ttk;
				const u32 d = rb + (T % XB1_NL) * 49152 + (T / XB1_NL) * 16384 + ttk * 128 + ((tch ^ (ttk & 7)) << 4);
				if (!(lastc && idx == nc)) {
					xa_cp16e(d, p.kc + (u64)(u32)ent[T] * 128u + tch * 16, idx < nc ? 16 : 0, pol);
					xa_cp16e(d + 8192, p.vc + (u64)(u32)ent[T] * 128u + tch * 16, idx < nc ? 16 : 0, pol);
				}
				xa_mb_cparrive(mbb + 8 * T);
			}
		}
		if (att || seq == n) break;
		asm volatile("cp.async.wait_all;\n" ::: "memory");
		xa_bar(0, XB1_NTHR);
		if (tid == 0) {
#pragma unroll
			for (int T = 0; T < NT + (XB1_TORD == 2); ++T) { xa_mb_inval(mbb + 8 * T); xa_mb_init(mbb + 8 * T, XB1_NCP); }
		}
		n = min(seq, p.seq_g);
		a0 = cstart(c, n);
		nc = (int)(cstart(c + 1, n) - a0);
#pragma unroll
		for (int T = 0; T < NT; ++T) ent[T] = xa_ldg_s32(p.pt + a0 + T * 64 + ttk, T * 64 + ttk < nc && (!XB1_HD8 || tid < XB1_NCP));
		xa_bar(0, XB1_NTHR);
	}
	XTR(2);
	if (!XB1_HD8 || tid < XB1_NCP) {
		const u32 w[4] = {qx.x, qx.y, qx.z, qx.w};
		float f[8], ss = 0.f;
#pragma unroll
		for (int i = 0; i < 4; ++i) { f[2 * i] = xa_bf(w[i] & 0xffff); f[2 * i + 1] = xa_bf(w[i] >> 16); }
#pragma unroll
		for (int i = 0; i < 8; ++i) ss += f[i] * f[i];
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		ss += __shfl_xor_sync(0xffffffffu, ss, 4);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const u32 lo = xa_e4m3x4(f[0] * rs, f[1] * rs, f[2] * rs, f[3] * rs), hi = xa_e4m3x4(f[4] * rs, f[5] * rs, f[6] * rs, f[7] * rs);
		asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(qt + (qr >> 3) * 512 + (qk >> 1) * 128 + (qr & 7) * 16 + (qk & 1) * 8), "r"(lo), "r"(hi) : "memory");
	}
	u32 kq = 0, vq = 0;
	const int tN = nc >> 6, kN = nc & 63;
	const bool nown = lastc && li == (tN % XB1_NL) && wl == (kN >> 4);
	if (nown) {
		const u16* kp = p.qkv + p.hq * 64 + lane * 4;
		const uint2 kraw = XB1_NTE ? nkr : *(const uint2*)kp, vraw = XB1_NTE ? nvr : *(const uint2*)(kp + 2 * 64);
		const long long crow = XB1_NTE ? ncr : __ldg(p.cache_loc);
		float k0 = xa_bf(kraw.x & 0xffff), k1 = xa_bf(kraw.x >> 16), k2 = xa_bf(kraw.y & 0xffff), k3 = xa_bf(kraw.y >> 16);
		float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
#pragma unroll
		for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
		const float rs = XB1_NTE ? rsqrtf(ss * (1.f / 64.f) + 1e-5f) * __frcp_rn(ksc) : rsqrtf(ss * (1.f / 64.f) + 1e-5f) / ksc;
		const float iv = XB1_NTE ? __frcp_rn(vsc) : 1.f / vsc;
		kq = xa_e4m3x4(k0 * rs, k1 * rs, k2 * rs, k3 * rs);
		vq = xa_e4m3x4(xa_bf(vraw.x & 0xffff) * iv, xa_bf(vraw.x >> 16) * iv, xa_bf(vraw.y & 0xffff) * iv, xa_bf(vraw.y >> 16) * iv);
		*(u32*)(p.kc + crow * 128 + lane * 4) = kq;
		*(u32*)(p.vc + crow * 128 + lane * 4) = vq;
		const u32 a = ring + (tN / XB1_NL) * 16384 + kN * 128 + ((((lane >> 2) ^ (kN & 7)) & 7) << 4) + (lane & 3) * 4;
		asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(kq) : "memory");
		asm volatile("st.shared.b32 [%0], %1;" :: "r"(a + 8192), "r"(vq) : "memory");
	}
	xa_fence_async();
	float o[2][4][4];
	float l[2][2], m[2][2];
#pragma unroll
	for (int h = 0; h < 2; ++h) {
#pragma unroll
		for (int mt = 0; mt < 4; ++mt)
#pragma unroll
			for (int i = 0; i < 4; ++i) o[h][mt][i] = 0.f;
		l[h][0] = l[h][1] = 0.f;
		m[h][0] = m[h][1] = NEG_INF;
	}
	const float scq = p.qscale * ksc;
	const u64 qd = xa_gdesc(qt, 128, 256, 0);
	const int mi = lane >> 3, r8 = lane & 7;
	X1SYNC();
	const int hh = li & 1, jj = li >> 1;
	const u32 hbid = 1 + li;
	float hacc[4] = {0.f, 0.f, 0.f, 0.f}, hm[2] = {NEG_INF, NEG_INF}, hl[2] = {0.f, 0.f};
	const u64 hqd = xa_gdesc(rb + XB1_NL * 49152 + (li & 3) * 1024, 128, 256, 0) + 32 * hh;
	const u32 hpb = xa_smem(xh_p[li]);
	const u64 hpd = xa_gdesc(hpb, 128, 256, 0);
	const u32 hpa = hpb + wl * 128 + (2 * t + (g & 1)) * 16 + 4 * (g >> 1);
	const int hn = ntile > jj ? (ntile - jj + XH_TS - 1) / XH_TS : 0;
	xa_regf(hacc);
	{
		int it = 0;
		auto pass = [&](const int T, auto nbc) {
			constexpr int NB = decltype(nbc)::value;
			u32 stb[NB];
#pragma unroll
			for (int b = 0; b < NB; ++b) stb[b] = rb + ((T + XH_TS * b) & 3) * 49152 + ((T + XH_TS * b) >> 2) * 16384;
			float s[NB][4];
			xa_wg_fence();
#pragma unroll
			for (int b = 0; b < NB; ++b) {
				const u64 kd = xa_gdesc(stb[b], 16, 1024, 1) + 4 * hh;
				xa_wg_ss8<0>(s[b], kd, hqd);
				xa_wg_ss8<1>(s[b], kd + 2, hqd + 16);
			}
			xa_wg_commit();
			xa_wg_wait<0>();
#pragma unroll
			for (int b = 0; b < NB; ++b) xa_regf(s[b]);
			u32 va[NB][8];
#pragma unroll
			for (int b = 0; b < NB; ++b) {
				const u32 vb = stb[b] + 8192 + (u32)((((4 * hh + wl) ^ r8) & 7) << 4);
#pragma unroll
				for (int ks = 0; ks < 2; ++ks) {
					u32 x0, x1, x2, x3;
					xa_ldsm4t(vb + (u32)(32 * ks + 8 * mi + r8) * 128u, x0, x1, x2, x3);
					va[b][4 * ks + 0] = xa_prmt(x0, x1, 0x6420); va[b][4 * ks + 1] = xa_prmt(x0, x1, 0x7531);
					va[b][4 * ks + 2] = xa_prmt(x2, x3, 0x6420); va[b][4 * ks + 3] = xa_prmt(x2, x3, 0x7531);
				}
			}
			float sv[NB][4];
#pragma unroll
			for (int b = 0; b < NB; ++b) {
#pragma unroll
				for (int i = 0; i < 4; ++i) sv[b][i] = s[b][i] * scq;
				const int tA = (T + XH_TS * b) * 64 + 16 * wl + g;
				if (tA >= nv) { sv[b][0] = sv[b][1] = NEG_INF; }
				if (tA + 8 >= nv) { sv[b][2] = sv[b][3] = NEG_INF; }
			}
			float mxe[2];
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				mxe[e] = fmaxf(sv[0][e], sv[0][e + 2]);
#pragma unroll
				for (int b = 1; b < NB; ++b) mxe[e] = fmaxf(mxe[e], fmaxf(sv[b][e], sv[b][e + 2]));
			}
			const bool need = mxe[0] > hm[0] + XB1_TAU || mxe[1] > hm[1] + XB1_TAU;
			float pp[NB][4];
			auto put_p = [&]() {
#pragma unroll
				for (int b = 0; b < NB; ++b) {
#pragma unroll
					for (int i = 0; i < 4; ++i) pp[b][i] = xa_ex2(sv[b][i] - (hm[i & 1] == NEG_INF ? 0.f : hm[i & 1]));
					u16 x0, x1;
					asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(x0) : "f"(pp[b][2]), "f"(pp[b][0]));
					asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(x1) : "f"(pp[b][3]), "f"(pp[b][1]));
					const bool godd = g & 1;
					const u32 rcv = __shfl_xor_sync(0xffffffffu, (u32)(godd ? x0 : x1), 4);
					const u32 w = godd ? xa_prmt(rcv, (u32)x1, 0x5140) : xa_prmt((u32)x0, rcv, 0x5140);
					asm volatile("st.shared.b32 [%0], %1;" :: "r"(hpa + 512 * b), "r"(w) : "memory");
				}
				xa_fence_async();
			};
			put_p();
			if (xh_bar_or(hbid, need)) {
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					float v = mxe[e];
					v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
					v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
					v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
					if (g == 0) xh_mx[li][wl][2 * t + e] = v;
				}
				xa_bar(hbid, 128);
#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const float v = fmaxf(fmaxf(xh_mx[li][0][2 * t + e], xh_mx[li][1][2 * t + e]), fmaxf(xh_mx[li][2][2 * t + e], xh_mx[li][3][2 * t + e]));
					const float mn = fmaxf(hm[e], v);
					const float al = hm[e] == NEG_INF ? 0.f : xa_ex2(hm[e] - mn);
					hacc[e] *= al; hacc[e + 2] *= al; hl[e] *= al;
					hm[e] = mn;
				}
				put_p();
				xa_bar(hbid, 128);
			}
#pragma unroll
			for (int b = 0; b < NB; ++b) { hl[0] += pp[b][0] + pp[b][2]; hl[1] += pp[b][1] + pp[b][3]; }
			xa_wg_fence();
#pragma unroll
			for (int b = 0; b < NB; ++b) {
				xh_pv(hacc, va[b], 0, hpd + 32 * b);
				xh_pv(hacc, va[b], 1, hpd + 32 * b + 16);
			}
			xa_wg_commit();
		};
#pragma unroll 1
		while (it < hn) {
			const int T = jj + XH_TS * it;
			xb_mb_wait(mbb + 8 * T, 0u);
			const bool r2 = (it + 1 < hn) && xa_mb_test(mbb + 8 * (T + XH_TS), 0u);
			if (XB1_FCP1) xa_fence_async();
			const bool two = xh_bar_and(hbid, r2);
			if (two) pass(T, XIC<2>()); else pass(T, XIC<1>());
			it += two ? 2 : 1;
		}
		xa_wg_wait<0>(); xa_regf(hacc);
	}
	asm volatile("cp.async.wait_all;\n" ::: "memory");
	XTR(4);
	bool wo = false;
	auto store_partial = [&](bool wr) {
#pragma unroll
		for (int h = 0; h < 2; ++h)
#pragma unroll
			for (int e = 0; e < 2; ++e) {
				float v = l[h][e];
				v += __shfl_xor_sync(0xffffffffu, v, 4);
				v += __shfl_xor_sync(0xffffffffu, v, 8);
				v += __shfl_xor_sync(0xffffffffu, v, 16);
				const float mm = m[h][e];
				const bool inr = mm == NEG_INF || (mm <= XB1_REF + 40.f && mm >= XB1_REF - 90.f);
				const float f = mm == NEG_INF ? 0.f : (inr ? xa_ex2(mm - XB1_REF) : 1.f);
				wo |= !inr;
				const int row = h * 8 + 2 * t + e;
#pragma unroll
				for (int mt2 = 0; mt2 < 4; ++mt2)
					if (!wr) {
					} else if (XB1_BFP) {
						u32 bb; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bb) : "f"(o[h][2 * (mt2 >> 1) + 1][e + 2 * (mt2 & 1)] * f), "f"(o[h][2 * (mt2 >> 1)][e + 2 * (mt2 & 1)] * f));
						((u32*)XL_PO(warp, row))[16 * (mt2 >> 1) + 8 * (mt2 & 1) + g] = bb;
					} else
					*(float2*)(XL_PO(warp, row) + 32 * (mt2 >> 1) + 16 * (mt2 & 1) + 2 * g) =
							make_float2(o[h][2 * (mt2 >> 1)][e + 2 * (mt2 & 1)] * f, o[h][2 * (mt2 >> 1) + 1][e + 2 * (mt2 & 1)] * f);
				if (wr && g == 0) *(float2*)(XL_PML(warp) + 2 * row) = make_float2(inr ? (mm == NEG_INF ? NEG_INF : XB1_REF) : mm, v * f);
			}
	};
	const int my_n0 = ntile > 0 ? (ntile + 3) >> 2 : 0;
	const bool early = XB1_EARLYP && !XB1_L1P && my_n < my_n0;
	if (early) { xa_bar(1 + li, 128); store_partial(true); }
	int ob_ = 0;
	if (XB1_LAST2 && tid == 0) ob_ = atomicAdd(p.ws + XW_CNTB, 1);
	{
#pragma unroll
		for (int e = 0; e < 2; ++e) {
			float v = hl[e];
			v += __shfl_xor_sync(0xffffffffu, v, 4);
			v += __shfl_xor_sync(0xffffffffu, v, 8);
			v += __shfl_xor_sync(0xffffffffu, v, 16);
			const float mm = hm[e];
			const bool inr = mm == NEG_INF || (mm <= XB1_REF + 40.f && mm >= XB1_REF - 90.f);
			const float f = mm == NEG_INF ? 0.f : (inr ? xa_ex2(mm - XB1_REF) : 1.f);
			wo |= !inr;
			const int n = 2 * t + e;
			*(float2*)&xh_lp[li][n][16 * wl + 2 * g] = make_float2(hacc[e] * f, hacc[e + 2] * f);
			if (g == 0) {
				xh_lw[li][wl][n] = v * f;
				if (wl == 0) xh_me[li][n] = inr ? (mm == NEG_INF ? NEG_INF : XB1_REF) : mm;
			}
		}
	}
	XTE_(p.ws, 1);
	const int parE = __ldcg(p.ws + XB1_PCNT) >= G ? 1 : 0;
	u32 anyo_;
	asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, %2, 256, p;\nselp.u32 %0, 1, 0, q;\n}\n" : "=r"(anyo_) : "r"((u32)wo), "r"(5 + hh) : "memory");
	const bool anyo = anyo_ != 0;
	XTR(5);
	const int par = parE;
	const int r = tid >> 4, c4 = tid & 15;
	if (tid < 256) {
		const int hr = r >> 3, nr = r & 7;
		float4 xq[XH_TS];
		float lq[XH_TS], mq[XH_TS];
#pragma unroll
		for (int q = 0; q < XH_TS; ++q) {
			const int L = hr + 2 * q;
			xq[q] = *(const float4*)&xh_lp[L][nr][4 * c4];
			lq[q] = (xh_lw[L][0][nr] + xh_lw[L][1][nr]) + (xh_lw[L][2][nr] + xh_lw[L][3][nr]);
			mq[q] = xh_me[L][nr];
		}
		if (!anyo) {
			float4 x = xq[0];
			float ls = lq[0];
#pragma unroll
			for (int q = 1; q < XH_TS; ++q) { x.x += xq[q].x; x.y += xq[q].y; x.z += xq[q].z; x.w += xq[q].w; ls += lq[q]; }
			float* ac = (float*)(p.ws + XW_ACC) + (par * XB1_NC + c % XB1_NC) * XB1_ACS;
			xa_red4(ac + r * 64 + 4 * c4, x);
			if (c4 == 0) xa_red1(ac + 1024 + r, ls);
		} else {
			float M = mq[0];
#pragma unroll
			for (int q = 1; q < XH_TS; ++q) M = fmaxf(M, mq[q]);
			const float Ms = M == NEG_INF ? 0.f : M;
			float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
			float ls = 0.f;
#pragma unroll
			for (int q = 0; q < XH_TS; ++q) {
				const float f = xa_ex2(mq[q] - Ms);
				x.x += xq[q].x * f; x.y += xq[q].y * f; x.z += xq[q].z * f; x.w += xq[q].w * f; ls += lq[q] * f;
			}
			float* sl = (float*)(p.ws + XW_SLOT) + c * XW_SLOTSZ;
			*(float4*)(sl + r * 64 + 4 * c4) = x;
			if (c4 == 0) { sl[1024 + r] = M; sl[1040 + r] = ls; }
			if ((tid & 127) == 0) { const int k = atomicAdd(p.ws + XB1_LCI2(par, hr), 1); p.ws[XB1_LISTB(hr) + k] = c; }
		}
	}
	XTE_(p.ws, 3);
	if (anyo) asm volatile("bar.sync %0, 256;" :: "r"(5 + hh) : "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid >= 256) {
		if (c == 0 && tid == 256) { p.ws[XB1_LCI2(par ^ 1, 0)] = 0; p.ws[XB1_LCI2(par ^ 1, 1)] = 0; }
		int* oth = p.ws + XW_ACC + (par ^ 1) * XB1_NC * XB1_ACS;
		const int per = (XB1_NC * XB1_ACS + G - 1) / G;
		for (int k = tid - 256; k < per; k += 256) {
			const int i = c * per + k;
			if (i < XB1_NC * XB1_ACS) oth[i] = 0;
		}
		return;
	}
	__syncwarp();
	int old_ = 0;
	if (lane == 0) { old_ = xa_atom_inc_acqrel(p.ws + XW_CNTW + 32 * warp, 2 * G - 1); XTD_(p.ws, 6, old_); }
	old_ = __shfl_sync(0xffffffffu, old_, 0);
	XTE_(p.ws, 5);
	const int q_ = old_ >= G ? old_ - G : old_;
	const bool real = q_ == G - 1;
	if (!real && !(XB1_EWARM == 1 || (XB1_EWARM == 2 && q_ < 4))) return;
	xa1_epi4(p.ws, p.qkv, p.out, p.hq, par, real, 2 * warp + (lane >> 4), lane & 15, vsc);
	if (real) XTR(7);
	return;
}
"""


class _XB1Mod(_Nvrtc):
	def __init__(self):
		super().__init__(_XB1_SRC, "xd1.cu", ["-default-device", "-lineinfo", "-DXB1_GC=%d" % _XB1_G])

	def launch(self, name, grid, block, smem, args):
		self.run(name, grid, block, smem, args, pdl=PDL)


_XB1_WS = {}
_XB1_NL = 4
_XB1_G = None
_XB1_TPB = 512
_XB1_SMEM = 4 * 49152 + 4 * 1024 + 1024


def _xb1_ws(device):
	key = str(device)
	w = _XB1_WS.get(key)
	if w is None:
		w = torch.zeros(1048576, dtype=torch.int32, device=device)
		_XB1_WS[key] = w
	return w


def _xb1_ok(data):
	cfg = data["config"]
	if (cfg["batch"] != 1 or cfg["q_len"] != 1 or cfg["page_size"] != 1 or cfg["window"]
			or cfg["rope_theta"] or cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2 or cfg["head_dim"] != 64
			or data["qkv"].shape[-1] != 36 * 64):
		return False
	n = data["page_table"].shape[1] - 1
	G = _XB1_G
	if n < 0 or n >= (1 << 32) // (G + 1):
		return False
	per_cta = (n + G - 1) // G
	return (per_cta + 1 + 63) // 64 <= 3 * _XB1_NL


def _x1_args(data, out, ws, G, past):
	cfg, qkv, width = data["config"], data["qkv"], data["page_table"].shape[1]
	args = b"".join(struct.pack("Q", x.data_ptr()) for x in (
		qkv, data["cache_loc"], data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
		data["page_table"], out, ws))
	args += struct.pack("q", data["k_cache"].numel() // 128)
	args += struct.pack("iiii", width, past, G, cfg["num_q_heads"])
	return args + struct.pack("fi", cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e), qkv.shape[-1])


def _xb1_kernel_fn(data):
	out = torch.empty((1, 1, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device)
	args = _x1_args(data, out, _xb1_ws(out.device), _XB1_G, data["page_table"].shape[1] - 1)
	_XB1_MOD.launch("xb_d1f", _XB1_G, _XB1_TPB, _XB1_SMEM, args)
	return out


_XB1_MOD = None

def _dl_build_xb1():
	global _XB1_MOD, _XB1_G
	_XB1_G = torch.cuda.get_device_properties(0).multi_processor_count
	if _XB1_MOD is None:
		_XB1_MOD = _XB1Mod()


_XG5_SRC = r"""typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;
#define NEG_INF __int_as_float(0xff800000)
#define XG_REF 64.f
#define XG_DEFER 4
#define XG_GATE 8
#define XG_PNS 32
#define XG_DEARLY 0
#define XG_DRY 0
#define XG_DRYM 32
#define XG_GSM 1
#define XG_ABL 0
#define XG_PFT 150
#define XG_ASK 1
#define XG_TB 0
struct XGP {
	const u16* qkv; const long long* cache_loc; const int* seq_lens;
	unsigned char* kc; unsigned char* vc; const float* ksc; const float* vsc;
	const int* pt; u16* out; int* ws;
	long long cache_rows;
	int width; int seq_g; int G; int hq;
	float qscale; int qstride;
};
__device__ __forceinline__ u32 xg_smem(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void xg_cp16ca(u32 dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void xg_cp16cg(u32 dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ u64 xg_pol_ef() { u64 pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void xg_cp16e(u32 dst, const void* src, int bytes, u64 pol) {
	asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void xg_cp16ep(u32 dst, const void* src, int bytes, u64 pol, bool pr) {
	asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %4, 0;\n\t@q cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n\t}\n"
							 :: "r"(dst), "l"(src), "r"(bytes), "l"(pol), "r"((int)pr) : "memory");
}
__device__ __forceinline__ void xg_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ float xg_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float xg_bf(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 xg_e4m3x4(float a, float b, float c, float d) {
	u16 lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
	return (u32)lo | ((u32)hi << 16);
}
__device__ __forceinline__ u32 xg_prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void xg_ldsm4t(u32 a, u32& x0, u32& x1, u32& x2, u32& x3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(a) : "memory");
}
__device__ __forceinline__ int xg_ldg_s32(const int* a, bool pr) {
	int v = 0; asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t@p ld.global.nc.b32 %0, [%1];\n\t}\n" : "+r"(v) : "l"(a), "r"((int)pr)); return v;
}
__device__ __forceinline__ uint4 xg_ldg_v4(const void* a) {
	uint4 v; asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ u64 xg_ldr64(const void* a) { u64 v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ void xg_str64(void* a, u64 v) {
	asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ void xg_redr64(void* a) { asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(a) : "memory"); }
__device__ __forceinline__ u64 xg_gdesc(u32 addr, u32 lbo, u32 sbo, u32 mode) {
	return (u64)((addr & 0x3FFFFu) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32) | ((u64)mode << 62);
}
__device__ __forceinline__ void xg_wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void xg_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void xg_wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void xg_regf(float (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void xg_regu(u32 (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}
__device__ __forceinline__ void xg_fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void xg_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void xg_stsm4(u32 addr, u32 a, u32 b, u32 c, u32 d) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void xg_mb_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void xg_mb_inval(u32 a) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void xg_mb_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void xg_mb_cparrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
__device__ __forceinline__ void xg_mb_wait(u32 a, u32 par) {
	asm volatile("{\n.reg .pred P1;\nXG_W8:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra XG_D8;\n"
							 "bra XG_W8;\nXG_D8:\n}\n" :: "r"(a), "r"(par) : "memory");
}
#define XG_RING 2
#define XG_RD 128
#define XG_SER 0
__device__ __forceinline__ void xg_ser(int k) { if (XG_SER == 1 || XG_SER == k) asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int ACC> __device__ __forceinline__ void xg_wg_n72(float (&d)[36], const u32 (&a)[4], u64 desc) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
							 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(ACC));
	xg_ser(2);
}
template <int ACC> __device__ __forceinline__ void xg_wgh_n64(u32 (&d)[16], const u32 (&a)[4], u64 desc) {
	if (ACC)
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1;\n"
								 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
									 "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	else
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
								 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 0, 1, 1;\n"
								 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]),
									 "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
								 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
	xg_ser(3);
}
__device__ __forceinline__ u32 xg_hex2(u32 a) { u32 d; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(d) : "r"(a)); return d; }
__device__ __forceinline__ u32 xg_e2h(u16 a) { u32 d; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(a)); return d; }
__device__ __forceinline__ u32 xg_wh_cvt(float hi, float lo) { u32 d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
__device__ __forceinline__ u32 xg_wh_max(u32 a, u32 b) { u32 d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 xg_hge(u32 a, u32 b) { u32 d; asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 xg_hadd(u32 a, u32 b) { u32 d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 xg_wh_fma(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ float xg_wh_lo(u32 h) { float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t0;\n}" : "=f"(f) : "r"(h)); return f; }
__device__ __forceinline__ float xg_wh_hi(u32 h) { float f; asm("{\n.reg .f16 t0, t1;\nmov.b32 {t0, t1}, %1;\ncvt.f32.f16 %0, t1;\n}" : "=f"(f) : "r"(h)); return f; }
#define X8_MAXT 10
#define X8_VTB 2304
#define X8_VT (X8_MAXT * 16384)
#define X8_QS (X8_VT + 4 * 2 * 2 * X8_VTB)
#define X8_MB (X8_QS + 16384)
#define X8_GATES (X8_MB + 128)
#define X8_CNTS (X8_MB + 96)
#define XG_CNT 0
#define XG_SLOT 1024
#define XG_SLOTML (XG_SLOT + 160 * 128 * 32)
#define X8S 34
#define X8MO 32
#define XG_MBP 0
#define X8_NMB (XG_MBP ? (X8_MAXT + 1) / 2 : X8_MAXT)
#define X8MB(i) (mb0 + 8 * ((i) >> XG_MBP))
#define X8_T0 (X8_MAXT - XG_DEFER)
#define X8SYNC() asm volatile("bar.sync 0, 512;" ::: "memory")
template <bool B> struct XB8M { static constexpr bool v = B; static constexpr bool m = true; static constexpr int f = 0; };
template <bool B> struct XB8Z { static constexpr bool v = B; static constexpr bool m = false; static constexpr int f = 2; };
template <bool B> struct XB8N { static constexpr bool v = B; static constexpr bool m = false; static constexpr int f = 1; };
__device__ __forceinline__ u64* xg_ow(int* ws, int q, int row, int w) {
	return (u64*)(ws + XG_SLOT) + ((long long)q * 128 + row) * 16 + w;
	return (u64*)((float*)(ws + XG_SLOT) + ((long long)q * 128 + row) * X8S + 2 * w);
}
__device__ __forceinline__ u64* xg_mlw(int* ws, int q, int row) {
	return (u64*)(ws + XG_SLOTML) + (long long)q * 128 + row;
	return (u64*)((float*)(ws + XG_SLOT) + ((long long)q * 128 + row) * X8S + X8MO);
}
__device__ __forceinline__ u64 xg_callk(u64 cnt, int G) { return (cnt >> 32) ? cnt / (u64)(u32)G : (u64)((u32)cnt / (u32)G); }
__device__ __forceinline__ void xg_split(int c, int n, int G, u32& a0, int& nc) {
	a0 = ((u32)c * (u32)n) / (u32)G;
	nc = (int)(((u32)(c + 1) * (u32)n) / (u32)G - a0);
}
__device__ __forceinline__ bool xg_fresh(u64 wo, u64 wm, u32 T) { return (((u32)wo ^ T) & 1u) == 0u && (((u32)(wm >> 32) ^ T) & 1u) == 0u; }
__device__ __forceinline__ u64 xg_spin(const void* a, int bit, u32 T) {
	u64 v = xg_ldr64(a);
	while ((((u32)(v >> bit)) ^ T) & 1u) { __nanosleep(XG_PNS); v = xg_ldr64(a); }
	return v;
}
extern "C" __global__ void __launch_bounds__(512, 1) xg_v8f(const XGP p) {
	extern __shared__ __align__(128) unsigned char xsm8[];
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
	const int wg = warp >> 2, wgw = warp & 3, tw = tid & 127, h = wg & 1, par = wg >> 1;
	const int c = blockIdx.x;
	constexpr int G = XG_GC;
	const u32 rb = (xg_smem(xsm8) + 1023u) & ~1023u;
	unsigned char* rbp = xsm8 + (rb - xg_smem(xsm8));
	const u32 mb0 = rb + X8_MB;
	const bool lastc = c == G - 1;
	int n = p.seq_g;
	u32 a0;
	int nc;
	xg_split(c, n, G, a0, nc);
	const int te0 = 64 * (lane >> 2) + 2 * warp + (lane & 1) + 32 * ((lane >> 1) & 1), te1 = te0 + 512;
	int e0 = xg_ldg_s32(p.pt + a0 + te0, te0 < nc);
	int e1 = xg_ldg_s32(p.pt + a0 + te1, lane < 8 && te1 < nc);
	int seq = __ldg(p.seq_lens);
	float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
	uint4 kraw = make_uint4(0, 0, 0, 0), vraw = make_uint4(0, 0, 0, 0);
	const int nj = tw >> 4, nhh = (tw >> 3) & 1, nq8 = tw & 7;
	long long crow_e = 0;
#define X8MBC1(i) (512 + ((lastc && ((i) == (nc >> 6) || (i) == ((nc + 7) >> 6))) ? 128 : 0))
#define X8MBC(j) X8MBC1(j)
	if (tid < X8_NMB) xg_mb_init(mb0 + 8 * tid, X8MBC(tid));
	if (tid == X8_MAXT) xg_mb_init(mb0 + 8 * X8_MAXT, 512);
	const u32 vb = rb + X8_VT + wg * 4 * X8_VTB;
	if (tw < 64) {
		const u32 a = vb + (tw >> 4) * X8_VTB + 2048 + (tw & 15) * 16;
		asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};" :: "r"(a), "r"(0x38383838u) : "memory");
	}
	xg_fence_async();
	X8SYNC();
	asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
	for (int k = 0; k < 2; ++k) {
		const int q = tid + 512 * k;
		xg_cp16ca(rb + X8_QS + q * 16, p.qkv + (long long)(q >> 7) * p.qstride + (q & 127) * 8);
	}
	if (tid == 0) xg_cp16cg(rb + X8_CNTS, p.ws + XG_CNT);
	if (XG_GSM && tid < 8 && c < 128) {
		const int R = c & 63;
		xg_cp16ca(rb + X8_GATES + 16 * tid, p.qkv + (long long)(R >> 3) * p.qstride + (p.hq + 4) * 64 + (8 * (c >> 6) + (R & 7)) * 64 + 8 * tid);
	}
	xg_commit();
	if (lastc && wg == 0) {
		const u16* kp = p.qkv + (long long)nj * p.qstride + p.hq * 64 + nhh * 64 + nq8 * 8;
		kraw = xg_ldg_v4(kp);
		vraw = xg_ldg_v4(kp + 128);
		asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(crow_e) : "l"(p.cache_loc + nj));
	}
	xg_mb_cparrive(mb0 + 8 * X8_MAXT);
	u32 qa[2][4];
	auto load_qa = [&]() {
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			float f[16];
#pragma unroll
			for (int cg = 0; cg < 4; ++cg) {
				u32 x, y;
				asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(x), "=r"(y)
										 : "r"(rb + X8_QS + (((2 * wgw + rh) * 16 + 8 * h + g) * 64 + 16 * cg + 4 * t) * 2) : "memory");
				f[4 * cg] = xg_bf(x & 0xffff); f[4 * cg + 1] = xg_bf(x >> 16); f[4 * cg + 2] = xg_bf(y & 0xffff); f[4 * cg + 3] = xg_bf(y >> 16);
			}
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 16; ++e) ss += f[e] * f[e];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			u32 w[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) w[e] = xg_e4m3x4(f[4 * e] * rs, f[4 * e + 1] * rs, f[4 * e + 2] * rs, f[4 * e + 3] * rs);
			qa[0][rh] = w[0]; qa[0][2 + rh] = w[1]; qa[1][rh] = w[2]; qa[1][2 + rh] = w[3];
		}
	};
	const int ch = lane & 15, isv = ch >> 3, c8 = ch & 7, tp = lane >> 4;
	const unsigned char* gsrc = (isv ? p.vc : p.kc) + c8 * 16;
	const u64 pol = xg_pol_ef();
	const int tok0 = 2 * warp + tp;
	const u32 dofs = rb + isv * 8192 + tok0 * 128 + ((c8 ^ (tok0 & 7)) << 4);
	auto issue_tile = [&](int i, int ei) {
#pragma unroll
		for (int k = 0; k < 2; ++k) {
			const int idx = 64 * i + tok0 + 32 * k;
			const int row = __shfl_sync(0xffffffffu, ei, (4 * i + tp + 2 * k) & 31);
			const bool slot_new = lastc && idx >= nc && idx < nc + 8;
			xg_cp16ep(dofs + i * 16384 + k * 4096, gsrc + (u64)(u32)row * 128u, idx < nc ? 16 : 0, pol, !slot_new);
		}
		xg_mb_cparrive(X8MB(i));
	};
	int nt = 0;
#pragma unroll 1
	for (int att = 0; att < 2; ++att) {
		if ((unsigned long long)(unsigned)e0 >= (unsigned long long)p.cache_rows) e0 = 0;
		if ((unsigned long long)(unsigned)e1 >= (unsigned long long)p.cache_rows) e1 = 0;
		nt = (nc + (lastc ? 8 : 0) + 63) >> 6;
		issue_tile(0, e0);
		if (att == 0) {
			u64 g0, g1;
			asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
			do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1)); } while (g1 - g0 < (u64)XG_PFT);
		}
#pragma unroll
		for (int i = 1; i < X8_T0; ++i) issue_tile(i, i < 8 ? e0 : e1);
		if (att || seq == n) break;
		const int tn0 = nc >> 6, tn1 = (nc + 7) >> 6;
		if (wg == 0 && lastc) { xg_mb_arrive(X8MB(tn0)); if (tn1 != tn0) xg_mb_arrive(X8MB(tn1)); }
		asm volatile("cp.async.wait_all;\n" ::: "memory");
#pragma unroll 1
		for (int i = 0; i < nt && i < X8_T0; ++i) xg_mb_wait(X8MB(i), 0);
		X8SYNC();
		n = min(xg_ldg_s32(p.seq_lens, true), p.seq_g);
		xg_split(c, n, G, a0, nc);
		if (tid < X8_NMB) {
			xg_mb_inval(mb0 + 8 * tid);
			xg_mb_init(mb0 + 8 * tid, X8MBC(tid));
		}
		X8SYNC();
		e0 = xg_ldg_s32(p.pt + a0 + te0, te0 < nc);
		e1 = xg_ldg_s32(p.pt + a0 + te1, lane < 8 && te1 < nc);
	}
	xg_mb_wait(mb0 + 8 * X8_MAXT, 0);
	load_qa();
	if (lastc && wg == 0) {
		asm volatile("" : "+r"(kraw.x), "+r"(kraw.y), "+r"(kraw.z), "+r"(kraw.w), "+r"(vraw.x), "+r"(vraw.y), "+r"(vraw.z), "+r"(vraw.w));
		const u32 kw[4] = {kraw.x, kraw.y, kraw.z, kraw.w}, vw[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
		float kf[8], vf[8], ss = 0.f;
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			kf[2 * i] = xg_bf(kw[i] & 0xffff); kf[2 * i + 1] = xg_bf(kw[i] >> 16);
			vf[2 * i] = xg_bf(vw[i] & 0xffff); vf[2 * i + 1] = xg_bf(vw[i] >> 16);
			ss += kf[2 * i] * kf[2 * i] + kf[2 * i + 1] * kf[2 * i + 1];
		}
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		ss += __shfl_xor_sync(0xffffffffu, ss, 4);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f) / ksc, iv = 1.f / vsc;
		const u32 k0 = xg_e4m3x4(kf[0] * rs, kf[1] * rs, kf[2] * rs, kf[3] * rs), k1 = xg_e4m3x4(kf[4] * rs, kf[5] * rs, kf[6] * rs, kf[7] * rs);
		const u32 v0 = xg_e4m3x4(vf[0] * iv, vf[1] * iv, vf[2] * iv, vf[3] * iv), v1 = xg_e4m3x4(vf[4] * iv, vf[5] * iv, vf[6] * iv, vf[7] * iv);
		asm volatile("" : "+l"(crow_e));
		const long long crow = crow_e;
		*(uint2*)(p.kc + crow * 128 + nhh * 64 + nq8 * 8) = make_uint2(k0, k1);
		*(uint2*)(p.vc + crow * 128 + nhh * 64 + nq8 * 8) = make_uint2(v0, v1);
		const int pos = nc + nj, ti = pos >> 6, r = pos & 63;
		const u32 a = rb + ti * 16384 + r * 128 + ((((nhh * 4 + (nq8 >> 1)) ^ (r & 7)) & 7) << 4) + (nq8 & 1) * 8;
		asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(a), "r"(k0), "r"(k1) : "memory");
		asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(a + 8192), "r"(v0), "r"(v1) : "memory");
		xg_fence_async();
		const int tn0 = nc >> 6, tn1 = (nc + 7) >> 6;
		xg_mb_arrive(X8MB(tn0));
		if (tn1 != tn0) xg_mb_arrive(X8MB(tn1));
	}
	float o[36];
#pragma unroll
	for (int i = 0; i < 36; ++i) o[i] = 0.f;
	float mr[2] = {NEG_INF, NEG_INF};
	const u64 kd = xg_gdesc(rb + h * 64, 16, 1024, 1);
	const u64 vd = xg_gdesc(vb, 128, 256, 0);
	const int k8 = lane >> 3, r8 = lane & 7;
	u32 ldsm = rb + 8192 + (8 * k8 + r8) * 128 + ((((h * 4 + wgw) ^ r8) & 7) << 4);
	u32 stsm = vb + (2 * wgw + (k8 & 1)) * 256 + (k8 >> 1) * 128 + r8 * 16;
	const u32 kdl = (u32)kd, kdh = (u32)(kd >> 32), vdl = (u32)vd, vdh = (u32)(vd >> 32);
#define XG_KD(off) (((u64)kdh << 32) | (u64)(kdl + (u32)(off)))
#define XG_VD(off) (((u64)vdh << 32) | (u64)(vdl + (u32)(off)))
	const float sc = p.qscale * ksc;
	const u32 sc8 = xg_wh_cvt(8.f * sc, 8.f * sc);
	const int hi0 = nc + (lastc ? 2 * wgw + 1 : 0), hi1 = hi0 + (lastc ? 1 : 0);
	auto issue_def = [&]() {
#pragma unroll
		for (int i2 = X8_T0; i2 < X8_MAXT; ++i2) issue_tile(i2, i2 < 8 ? e0 : e1);
		return;
#pragma unroll
		for (int i2 = X8_T0; i2 < X8_MAXT; ++i2) {
			if (i2 < nt) {
#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					const int tok = 2 * warp + tp + 32 * kk, idx = 64 * i2 + tok;
					const int row = __shfl_sync(0xffffffffu, i2 < 8 ? e0 : e1, (4 * i2 + tp + 2 * kk) & 31);
					const bool slot_new = lastc && idx >= nc && idx < nc + 8;
					if (!slot_new)
						xg_cp16e(rb + i2 * 16384 + isv * 8192 + tok * 128 + ((c8 ^ (tok & 7)) << 4), gsrc + (u64)(u32)row * 128u, idx < nc ? 16 : 0, pol);
				}
				xg_mb_cparrive(X8MB(i2));
			}
		}
	};
	u32 biasp[2] = {0u, 0u};
	auto step = [&](auto TW, int iA, int iB, int k, bool dmy) {
		constexpr bool two = decltype(TW)::v;
		constexpr bool masked = decltype(TW)::m;
		constexpr int kf = decltype(TW)::f;
		xg_mb_wait(X8MB(iA), 0);
		if (two) xg_mb_wait(X8MB(iB), 0);
		const u32 stA = (u32)iA * 16384u, stB = (u32)iB * 16384u;
		u32 sh[two ? 32 : 16];
		xg_wg_fence();
		asm volatile("" : "+r"(ldsm), "+r"(stsm));
		xg_wgh_n64<0>(*(u32(*)[16])&sh[0], qa[0], XG_KD(stA >> 4));
		xg_wgh_n64<1>(*(u32(*)[16])&sh[0], qa[1], XG_KD((stA >> 4) + 2));
		if constexpr (two) {
			xg_wgh_n64<0>(*(u32(*)[16])&sh[16], qa[0], XG_KD(stB >> 4));
			xg_wgh_n64<1>(*(u32(*)[16])&sh[16], qa[1], XG_KD((stB >> 4) + 2));
		}
		xg_wg_commit();
		xg_wg_wait<1>();
#pragma unroll
		for (int tb = 0; tb < (two ? 2 : 1); ++tb)
#pragma unroll
			for (int nb = 0; nb < 2; ++nb) {
				u32 x0, x1, x2, x3;
				xg_ldsm4t(ldsm + (tb ? stB : stA) + nb * 4096, x0, x1, x2, x3);
				xg_stsm4(stsm + (2 * tb + nb) * X8_VTB, xg_prmt(x0, x1, 0x6420), xg_prmt(x0, x1, 0x7531), xg_prmt(x2, x3, 0x6420), xg_prmt(x2, x3, 0x7531));
			}
		if (XG_ABL & 16) {
#pragma unroll
			for (int tb = 0; tb < (two ? 2 : 1); ++tb) {
				const u32 src = rb + (tb ? stB : stA) + 8192 + (tw >> 1) * 128 + h * 64 + (tw & 1) * 32;
				uint4 r0, r1;
				asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r0.x), "=r"(r0.y), "=r"(r0.z), "=r"(r0.w) : "r"(src) : "memory");
				asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r1.x), "=r"(r1.y), "=r"(r1.z), "=r"(r1.w) : "r"(src + 16) : "memory");
				const u32 w8[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
				u32 f[16];
#pragma unroll
				for (int q = 0; q < 8; ++q) { f[2 * q] = xg_e2h((u16)(w8[q] & 0xffff)); f[2 * q + 1] = xg_e2h((u16)(w8[q] >> 16)); }
				const u32 dst = vb + ((tw * 64 + tb * 32) % (4 * X8_VTB - 64));
#pragma unroll
				for (int q = 0; q < 4; ++q)
					asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst + 16 * q), "r"(f[4 * q]), "r"(f[4 * q + 1]), "r"(f[4 * q + 2]), "r"(f[4 * q + 3]) : "memory");
			}
		}
		xg_fence_async();
		xg_wg_wait<0>();
		xg_regf(o);
		xg_regu(sh);
		if constexpr (masked) {
			const int lo_ = 64 * iB, h0 = hi0 - lo_, h1 = hi1 - lo_;
			const u32 tq = xg_wh_cvt((float)(2 * t + 1), (float)(2 * t));
			const float u0 = (float)min(max(h0, -1024), 1024), u1 = (float)min(max(h1, -1024), 1024);
			const u32 hh[2] = {xg_wh_cvt(u0, u0), xg_wh_cvt(u1, u1)};
#pragma unroll
			for (int kk = 0; kk < 8; ++kk) {
				const u32 tk = kk ? xg_hadd(tq, xg_wh_cvt(8.f * kk, 8.f * kk)) : tq;
#pragma unroll
				for (int rh = 0; rh < 2; ++rh) sh[16 + 2 * kk + rh] |= xg_hge(tk, hh[rh]);
			}
		}
		if constexpr (masked) {
			if (dmy) {
#pragma unroll
				for (int j = 0; j < 16; ++j) sh[j] = 0xfc00fc00u;
			}
		}
		float al[2];
		u32 bias[2];
		{
		u32 m0 = xg_wh_max(xg_wh_max(sh[0], sh[2]), xg_wh_max(sh[4], sh[6]));
		u32 m1 = xg_wh_max(xg_wh_max(sh[1], sh[3]), xg_wh_max(sh[5], sh[7]));
#pragma unroll
		for (int j = 8; j < (two ? 32 : 16); j += 8) {
			m0 = xg_wh_max(m0, xg_wh_max(xg_wh_max(sh[j], sh[j + 2]), xg_wh_max(sh[j + 4], sh[j + 6])));
			m1 = xg_wh_max(m1, xg_wh_max(xg_wh_max(sh[j + 1], sh[j + 3]), xg_wh_max(sh[j + 5], sh[j + 7])));
		}
		u32 mm = xg_wh_max(xg_prmt(m0, m1, 0x5410), xg_prmt(m0, m1, 0x7632));
		mm = xg_wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
		mm = xg_wh_max(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
		const float mt[2] = {xg_wh_lo(mm), xg_wh_hi(mm)};
		if (!XG_ASK || __any_sync(0xffffffffu, mt[0] * sc > mr[0] || mt[1] * sc > mr[1])) {
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			const float mn = fmaxf(mr[rh], ceilf(mt[rh] * sc * 8.f) * 0.125f);
			const float ms = mn == NEG_INF ? 0.f : mn;
			al[rh] = xg_ex2(mr[rh] - ms);
			mr[rh] = mn;
			bias[rh] = xg_wh_cvt(1144.f - 8.f * ms, 1144.f - 8.f * ms);
			biasp[rh] = bias[rh];
		}
#pragma unroll
		for (int kk = 0; kk < 36; ++kk) o[kk] *= al[(kk >> 1) & 1];
		} else {
			al[0] = al[1] = 1.f; bias[0] = biasp[0]; bias[1] = biasp[1];
		}
		}
#pragma unroll
		for (int j = 0; j < (two ? 32 : 16); ++j) sh[j] = (XG_ABL & 32) ? xg_hex2(xg_wh_fma(sh[j], sc8, bias[j & 1])) : (XG_ABL & 4) ? xg_wh_fma(sh[j], sc8, bias[j & 1]) : xg_wh_max(xg_wh_fma(sh[j], sc8, bias[j & 1]), 0x64006400u);
		u32 pa[two ? 4 : 2][4];
#pragma unroll
		for (int nb = 0; nb < (two ? 4 : 2); ++nb) {
			pa[nb][0] = xg_prmt(sh[8 * nb + 0], sh[8 * nb + 2], 0x6420);
			pa[nb][1] = xg_prmt(sh[8 * nb + 1], sh[8 * nb + 3], 0x6420);
			pa[nb][2] = xg_prmt(sh[8 * nb + 4], sh[8 * nb + 6], 0x6420);
			pa[nb][3] = xg_prmt(sh[8 * nb + 5], sh[8 * nb + 7], 0x6420);
		}
		xg_bar(1 + wg, 128);
		xg_wg_fence();
		xg_wg_n72<1>(o, pa[0], XG_VD(0));
		xg_wg_n72<1>(o, pa[1], XG_VD(X8_VTB >> 4));
		if constexpr (two) {
			xg_wg_n72<1>(o, pa[2], XG_VD((2 * X8_VTB) >> 4));
			xg_wg_n72<1>(o, pa[3], XG_VD((3 * X8_VTB) >> 4));
		}
		xg_wg_commit();
		if (XG_DEFER && XG_DEARLY == 0 && (kf == 2 || (kf == 0 && k == 0))) { issue_def();  }
		xg_wg_wait<0>();
		xg_regf(o);
	};
	{
		int i = par, k = 0;
		{
			const int lt = (nt - 1) - (((nt - 1) ^ par) & 1), m = par < nt ? ((nt - par + 1) >> 1) : 0;
			const bool ml = par < nt && (nc + (lastc ? 1 : 0)) - 64 * lt < 64, lpair = m >= 3 && (m & 1);
			const int ms = lpair ? lt - 2 : lt, ntu = ml ? ms : nt;
			if (i < ntu) { step(XB8Z<false>{}, i, i, k++, false); i += 2; }
#pragma unroll 1
			for (; i + 2 < ntu; i += 4) step(XB8N<true>{}, i, i + 2, k++, false);
			if (i < ntu) step(XB8N<false>{}, i, i, k++, false);
			if (ml) step(XB8M<true>{}, ms, lt, k++, !lpair);
		}
	}
	xg_wg_wait<0>();
	xg_regf(o);
	u64 cnt_e = 0;
	auto publish = [&](float* slb, const float (&Mn)[2], u32 T) {
#pragma unroll
		for (int rh = 0; rh < 2; ++rh) {
			const float M = Mn[rh];
			const bool inr = M == NEG_INF || (M <= XG_REF + 40.f && M >= XG_REF - 90.f);
			const float f = M == NEG_INF ? 0.f : (inr ? xg_ex2(M - XG_REF) : 1.f);
			float* sl = slb + rh * 8 * X8S;
			const float lr = o[32 + 2 * rh], il = lr > 0.f ? __fdividef(1.f, lr) : 0.f;
#pragma unroll
			for (int m4 = 0; m4 < 4; ++m4) {
				const u32 lo = xg_wh_cvt(o[8 * m4 + 4 + 2 * rh] * il, o[8 * m4 + 2 * rh] * il);
				const u32 hi = xg_wh_cvt(o[8 * m4 + 4 + 2 * rh + 1] * il, o[8 * m4 + 2 * rh + 1] * il);
				xg_str64(sl + 8 * m4 + 2 * t, ((u64)hi << 32) | (u64)((lo & ~1u) | T));
			}
			if (t == 0) {
				const float Me = inr ? (M == NEG_INF ? NEG_INF : XG_REF) : M, W = lr * f;
				xg_str64(sl + X8MO, ((u64)((__float_as_uint(W) & ~1u) | T) << 32) | (u64)__float_as_uint(Me));
			}
		}
	};
	float* const slots = (float*)(p.ws + XG_SLOT);
	X8SYNC();
	const u64 cnt0 = *(const volatile u64*)(rbp + X8_CNTS);
	const u64 callk = xg_callk(cnt0, G);
	const u32 T = (u32)((callk + 1) & 1);
	{
		u32* xch = (u32*)rbp + (h * 128 + tw) * 20;
		if (par) {
			const float il0 = o[32] > 0.f ? __fdividef(1.f, o[32]) : 0.f, il1 = o[34] > 0.f ? __fdividef(1.f, o[34]) : 0.f;
			u32 xv[20];
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				xv[k] = xg_wh_cvt(o[4 * k + 1] * il0, o[4 * k] * il0);
				xv[8 + k] = xg_wh_cvt(o[4 * k + 3] * il1, o[4 * k + 2] * il1);
			}
			xv[16] = __float_as_uint(o[32]); xv[17] = __float_as_uint(o[34]); xv[18] = __float_as_uint(mr[0]); xv[19] = __float_as_uint(mr[1]);
#pragma unroll
			for (int k = 0; k < 5; ++k) *(uint4*)(xch + 4 * k) = make_uint4(xv[4 * k], xv[4 * k + 1], xv[4 * k + 2], xv[4 * k + 3]);
		}
		X8SYNC();
		if (!par) {
			u32 xv[20];
#pragma unroll
			for (int k = 0; k < 5; ++k) { const uint4 v = *(const uint4*)(xch + 4 * k); xv[4 * k] = v.x; xv[4 * k + 1] = v.y; xv[4 * k + 2] = v.z; xv[4 * k + 3] = v.w; }
#pragma unroll
			for (int rh = 0; rh < 2; ++rh) {
				const float l1 = __uint_as_float(xv[16 + rh]), M1 = __uint_as_float(xv[18 + rh]);
				const float M = fmaxf(mr[rh], M1), Ms = M == NEG_INF ? 0.f : M;
				const float e0 = xg_ex2(mr[rh] - Ms), e1 = xg_ex2(M1 - Ms);
				const float lr = o[32 + 2 * rh] * e0 + l1 * e1, il = lr > 0.f ? __fdividef(1.f, lr) : 0.f;
				const float g0 = e0 * il, g1 = e1 * l1 * il;
				const int row = h * 64 + 16 * wgw + 8 * rh + g;
#pragma unroll
				for (int m4 = 0; m4 < 4; ++m4) {
					const u32 pa = xv[8 * rh + 2 * m4], pb = xv[8 * rh + 2 * m4 + 1];
					const float v0 = o[8 * m4 + 2 * rh] * g0 + xg_wh_lo(pa) * g1, v2 = o[8 * m4 + 2 * rh + 1] * g0 + xg_wh_hi(pa) * g1;
					const float v1 = o[8 * m4 + 4 + 2 * rh] * g0 + xg_wh_lo(pb) * g1, v3 = o[8 * m4 + 4 + 2 * rh + 1] * g0 + xg_wh_hi(pb) * g1;
					xg_str64(xg_ow(p.ws, c, row, 4 * m4 + t), ((u64)xg_wh_cvt(v3, v2) << 32) | (u64)((xg_wh_cvt(v1, v0) & ~1u) | T));
				}
				if (t == 0) {
					const bool inr = M == NEG_INF || (M <= XG_REF + 40.f && M >= XG_REF - 90.f);
					const float f = M == NEG_INF ? 0.f : (inr ? xg_ex2(M - XG_REF) : 1.f);
					const float Me = inr ? (M == NEG_INF ? NEG_INF : XG_REF) : M, W = lr * f;
					xg_str64(xg_mlw(p.ws, c, row), ((u64)((__float_as_uint(W) & ~1u) | T) << 32) | (u64)__float_as_uint(Me));
				}
			}
		}
	}
	X8SYNC();
	int* const cntp = p.ws + XG_CNT;
	if (tid == 0) xg_redr64(cntp);
	if (c >= 128 || XG_TB) return;
	const bool wsreal = true;
	__shared__ int x8_mode;
	const u64 gtgt = callk * (u64)(u32)G + (u64)(G - (XG_GATE < G ? XG_GATE : G));
	if (tid == 0 && wsreal) {
		{
			const u64 cnt = xg_ldr64(cntp);
			x8_mode = cnt >= gtgt ? 0 : ((XG_DRY && cnt < callk * (u64)(u32)G + (u64)(G - XG_DRYM)) ? 2 : 1);
		}
	}
	X8SYNC();
	const int mode = wsreal ? x8_mode : 0;
	constexpr int RR = 5;
	const int NP = G;
	const int c4 = tid & 15, q0 = tid >> 4;
	const int row = c, hh = row >> 6, R = row & 63, j = R >> 3, qh = 8 * hh + (R & 7);
	(void)slots;
	float* red = (float*)rbp + 16384;
	{
		const u32 redb = xg_smem(red), mbN = redb + 512;
		if (tid == 0) xg_mb_init(mbN, 512);
		if (mode != 0 && tid == 0) { while (xg_ldr64(cntp) < gtgt) __nanosleep(XG_PNS); }
		X8SYNC();
		u64 wo[RR], wm[RR];
#pragma unroll
		for (int rr = 0; rr < RR; ++rr) {
			const int qq = min(q0 + 32 * rr, NP - 1);
			wo[rr] = xg_ldr64(xg_ow(p.ws, qq, row, c4)); wm[rr] = xg_ldr64(xg_mlw(p.ws, qq, row));
		}
		u32 pd = 0;
#pragma unroll
		for (int rr = 0; rr < RR; ++rr) pd |= (q0 + 32 * rr < NP && !xg_fresh(wo[rr], wm[rr], T)) ? 1u << rr : 0u;
		if (pd) {
			u64 so[XG_RING][RR], sm[XG_RING][RR];
#pragma unroll
			for (int s = 0; s < XG_RING; ++s) {
#pragma unroll
				for (int rr = 0; rr < RR; ++rr)
					if ((pd >> rr) & 1u) { so[s][rr] = xg_ldr64(xg_ow(p.ws, q0 + 32 * rr, row, c4)); sm[s][rr] = xg_ldr64(xg_mlw(p.ws, q0 + 32 * rr, row)); }
				if (s + 1 < XG_RING) __nanosleep(XG_RD);
			}
#pragma unroll 1
			for (;;) {
#pragma unroll
				for (int s = 0; s < XG_RING; ++s) {
					u32 got = 0;
#pragma unroll
					for (int rr = 0; rr < RR; ++rr)
						if (((pd >> rr) & 1u) && xg_fresh(so[s][rr], sm[s][rr], T)) { wo[rr] = so[s][rr]; wm[rr] = sm[s][rr]; got |= 1u << rr; }
					pd &= ~got;
					if (!pd) goto xg_nc2_done;
#pragma unroll
					for (int rr = 0; rr < RR; ++rr)
						if ((pd >> rr) & 1u) { so[s][rr] = xg_ldr64(xg_ow(p.ws, q0 + 32 * rr, row, c4)); sm[s][rr] = xg_ldr64(xg_mlw(p.ws, q0 + 32 * rr, row)); }
				}
			}
		}
xg_nc2_done:
		{
			float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
			float L = 0.f;
			bool fast = true;
#pragma unroll
			for (int rr = 0; rr < RR; ++rr) {
				const bool ok = q0 + 32 * rr < NP;
				const float M = __uint_as_float((u32)wm[rr]), W = ok ? __uint_as_float((u32)(wm[rr] >> 32) & ~1u) : 0.f;
				fast = fast && (!ok || M == XG_REF || W == 0.f);
				const u32 x0 = (u32)wo[rr], x1 = (u32)(wo[rr] >> 32);
				a.x += W * xg_wh_lo(x0); a.y += W * xg_wh_hi(x0); a.z += W * xg_wh_lo(x1); a.w += W * xg_wh_hi(x1);
				L += W;
			}
			a.x += __shfl_xor_sync(0xffffffffu, a.x, 16); a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
			a.z += __shfl_xor_sync(0xffffffffu, a.z, 16); a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
			L += __shfl_xor_sync(0xffffffffu, L, 16);
			const u32 fl = __ballot_sync(0xffffffffu, !fast);
			if (lane < 16) asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(redb + 1024 + warp * 256 + 16 * lane), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w) : "memory");
			if (lane == 0) {
				asm volatile("st.shared.f32 [%0], %1;" :: "r"(redb + 768 + 4 * warp), "f"(L) : "memory");
				asm volatile("st.shared.b32 [%0], %1;" :: "r"(redb + 832 + 4 * warp), "r"(fl) : "memory");
			}
		}
		xg_mb_arrive(mbN);
		if (warp != 0) return;
		const u32 gw = *(const u32*)(rbp + X8_GATES + 4 * lane);
		const float sg0 = __fdividef(1.f, 1.f + __expf(-xg_bf(gw & 0xffff))), sg1 = __fdividef(1.f, 1.f + __expf(-xg_bf(gw >> 16)));
		xg_mb_wait(mbN, 0);
		float lw[16];
		u32 fw[16];
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(lw[4 * k]), "=f"(lw[4 * k + 1]), "=f"(lw[4 * k + 2]), "=f"(lw[4 * k + 3]) : "r"(redb + 768 + 16 * k) : "memory");
			asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(fw[4 * k]), "=r"(fw[4 * k + 1]), "=r"(fw[4 * k + 2]), "=r"(fw[4 * k + 3]) : "r"(redb + 832 + 16 * k) : "memory");
		}
		float2 vw[16];
#pragma unroll
		for (int w = 0; w < 16; ++w)
			asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(vw[w].x), "=f"(vw[w].y) : "r"(redb + 1024 + w * 256 + 8 * lane) : "memory");
#define XG9_T(st) _Pragma("unroll") for (int k = 0; k < st; ++k) { lw[k] += lw[k + st]; fw[k] |= fw[k + st]; vw[k].x += vw[k + st].x; vw[k].y += vw[k + st].y; }
		XG9_T(8) XG9_T(4) XG9_T(2) XG9_T(1)
#undef XG9_T
		const float Lw = lw[0];
		const u32 slowf = fw[0];
		float y0, y1;
		if (slowf == 0) {
			const float2 v = vw[0];
			const float inv = __fdividef(vsc, Lw);
			y0 = v.x * inv; y1 = v.y * inv;
		} else {
			float Mx = NEG_INF;
#pragma unroll 1
			for (int q = 0; q < NP; ++q) Mx = fmaxf(Mx, __uint_as_float((u32)xg_spin(xg_mlw(p.ws, q, row), 32, T)));
			const float Ms = Mx == NEG_INF ? 0.f : Mx;
			float s0 = 0.f, s1 = 0.f, Lt = 0.f;
#pragma unroll 1
			for (int q = 0; q < NP; ++q) {
				const u64 xm = xg_spin(xg_mlw(p.ws, q, row), 32, T), xo = xg_spin(xg_ow(p.ws, q, row, lane >> 1), 0, T);
				const float M = __uint_as_float((u32)xm), W = __uint_as_float((u32)(xm >> 32) & ~1u) * xg_ex2(M - Ms);
				const u32 x = (lane & 1) ? (u32)(xo >> 32) : (u32)xo;
				s0 += W * xg_wh_lo(x); s1 += W * xg_wh_hi(x); Lt += W;
			}
			const float inv = __fdividef(vsc, Lt);
			y0 = s0 * inv; y1 = s1 * inv;
		}
		float ss = y0 * y0 + y1 * y1;
#pragma unroll
		for (int o2 = 1; o2 < 32; o2 <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
		const float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float z0 = y0 * rsq * sg0, z1 = y1 * rsq * sg1;
		u32 ob;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(ob) : "f"(z1), "f"(z0));
		*(u32*)(p.out + (long long)j * (p.hq * 64) + qh * 64 + 2 * lane) = ob;
		return;
	}
#pragma unroll 1
	for (int pass = mode == 2 ? 0 : 1; pass < 2; ++pass) {
		const bool real = pass == 1 && wsreal;
		if (real && mode != 0) {
			if (tid == 0) { while (xg_ldr64(cntp) < gtgt) __nanosleep(XG_PNS); }
			X8SYNC();
		}
		uint2 gwe = make_uint2(0u, 0u);
		if (real && tid < 16) gwe = *(const uint2*)(rbp + X8_GATES + 8 * tid);
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		float L = 0.f;
		bool fast = true;
		{
			u64 wo[RR], wm[RR];
#pragma unroll
			for (int rr = 0; rr < RR; ++rr) {
				const int qq = min(q0 + 32 * rr, NP - 1);
				wo[rr] = 0; wm[rr] = 0;
				if (real) { wo[rr] = xg_ldr64(xg_ow(p.ws, qq, row, c4)); wm[rr] = xg_ldr64(xg_mlw(p.ws, qq, row)); }
			}
			int npoll = 0;
#pragma unroll 1
			for (;;) {
				u32 pd = 0;
#pragma unroll
				for (int rr = 0; rr < RR; ++rr) pd |= (real && q0 + 32 * rr < NP && !xg_fresh(wo[rr], wm[rr], T)) ? 1u << rr : 0u;
				if (!pd) break;
				++npoll;
				__nanosleep(XG_PNS);
#pragma unroll
				for (int rr = 0; rr < RR; ++rr) {
					if ((pd >> rr) & 1u) {
						wo[rr] = xg_ldr64(xg_ow(p.ws, q0 + 32 * rr, row, c4));
						wm[rr] = xg_ldr64(xg_mlw(p.ws, q0 + 32 * rr, row));
					}
				}
			}
			if (real) {   }
#pragma unroll
			for (int rr = 0; rr < RR; ++rr) {
				const bool ok = q0 + 32 * rr < NP;
				const float M = __uint_as_float((u32)wm[rr]), W = ok ? __uint_as_float((u32)(wm[rr] >> 32) & ~1u) : 0.f;
				fast = fast && (!ok || M == XG_REF || W == 0.f);
				const u32 x0 = (u32)wo[rr], x1 = (u32)(wo[rr] >> 32);
				a.x += W * xg_wh_lo(x0); a.y += W * xg_wh_hi(x0); a.z += W * xg_wh_lo(x1); a.w += W * xg_wh_hi(x1);
				L += W;
			}
		}
		a.x += __shfl_xor_sync(0xffffffffu, a.x, 16); a.y += __shfl_xor_sync(0xffffffffu, a.y, 16);
		a.z += __shfl_xor_sync(0xffffffffu, a.z, 16); a.w += __shfl_xor_sync(0xffffffffu, a.w, 16);
		L += __shfl_xor_sync(0xffffffffu, L, 16);
		if (lane < 16) *(float4*)(red + (warp * 16 + lane) * 4) = a;
		if (lane == 0) red[1024 + warp] = L;
		u32 allf;
		asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.and.pred q, 15, 512, p;\nselp.u32 %0, 1, 0, q;\n}\n"
								 : "=r"(allf) : "r"((u32)fast) : "memory");
		if (!allf) {
			float Mx = NEG_INF;
#pragma unroll 1
			for (int q = 0; q < NP; ++q) Mx = fmaxf(Mx, __uint_as_float((u32)xg_spin(xg_mlw(p.ws, q, row), 32, T)));
			const float Ms = Mx == NEG_INF ? 0.f : Mx;
			a = make_float4(0.f, 0.f, 0.f, 0.f); L = 0.f;
			if (tid < 16) {
#pragma unroll 1
				for (int q = 0; q < NP; ++q) {
					const u64 xm = xg_spin(xg_mlw(p.ws, q, row), 32, T), xo = xg_spin(xg_ow(p.ws, q, row, c4), 0, T);
					const float M = __uint_as_float((u32)xm), W = __uint_as_float((u32)(xm >> 32) & ~1u) * xg_ex2(M - Ms);
					const u32 x0 = (u32)xo, x1 = (u32)(xo >> 32);
					a.x += W * xg_wh_lo(x0); a.y += W * xg_wh_hi(x0); a.z += W * xg_wh_lo(x1); a.w += W * xg_wh_hi(x1);
					L += W;
				}
			}
		} else if (tid < 16) {
			a = make_float4(0.f, 0.f, 0.f, 0.f); L = 0.f;
#pragma unroll 4
			for (int w = 0; w < 16; ++w) {
				const float4 x = *(const float4*)(red + (w * 16 + tid) * 4);
				a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w; L += red[1024 + w];
			}
		}
		if (tid < 16) {
			const float inv = __fdividef(vsc, L);
			const float y0 = a.x * inv, y1 = a.y * inv, y2 = a.z * inv, y3 = a.w * inv;
			float ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
			for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, o2);
			const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const uint2 gw = gwe;
			const float z0 = __fdividef(y0 * rs, 1.f + __expf(-xg_bf(gw.x & 0xffff))), z1 = __fdividef(y1 * rs, 1.f + __expf(-xg_bf(gw.x >> 16)));
			const float z2 = __fdividef(y2 * rs, 1.f + __expf(-xg_bf(gw.y & 0xffff))), z3 = __fdividef(y3 * rs, 1.f + __expf(-xg_bf(gw.y >> 16)));
			u32 o0, o1;
			asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(o0) : "f"(z1), "f"(z0));
			asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(o1) : "f"(z3), "f"(z2));
			if (real) *(uint2*)(p.out + (long long)j * (p.hq * 64) + qh * 64 + 4 * tid) = make_uint2(o0, o1);
		}
		X8SYNC();
	}
}
"""


class _XG5Mod(_Nvrtc):
	def __init__(self):
		super().__init__(_XG5_SRC, "xg.cu", ["-default-device", "-DXG_GC=%d" % torch.cuda.get_device_properties(0).multi_processor_count])

	def launch(self, name, grid, block, smem, args):
		self.run(name, grid, block, smem, args, pdl=PDL)


_XG5_MOD = None
_XG5_WS = {}
_XG5_NSM = None
_XG5_SMEM = 10 * 16384 + 4 * 2 * 2 * 2304 + 16384 + 256 + 1024


def _xg5_ws(device):
	key = str(device)
	w = _XG5_WS.get(key)
	if w is None:
		w = torch.zeros(1500000 + max(_XG5_NSM, 132) * 16 * 64 + 64, dtype=torch.int32, device=device)
		_XG5_WS[key] = w
	return w


def _xg5_ok(data):
	cfg = data["config"]
	if cfg["batch"] != 1 or cfg["q_len"] != 8 or cfg["page_size"] != 1 or cfg["window"] or cfg["rope_theta"]:
		return False
	if cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2 or cfg["head_dim"] != 64 or data["qkv"].shape[-1] != 36 * 64:
		return False
	n = data["page_table"].shape[1] - 8
	G = _XG5_NSM
	if AUD_XG5_MIN and n < AUD_XG5_MIN:
		return False
	if G < 128 or G > 160 or n < 0 or n >= (1 << 32) // (G + 1):
		return False
	return (n + G - 1) // G + 8 <= 640


def _xg5_kernel_fn(data):
	out = torch.empty((1, 8, 16 * 64), dtype=torch.bfloat16, device=data["qkv"].device)
	args = _x1_args(data, out, _xg5_ws(out.device), _XG5_NSM, data["page_table"].shape[1] - 8)
	_XG5_MOD.launch("xg_v8f", _XG5_NSM, 512, _XG5_SMEM, args)
	return out


def _dl_build_xg5():
	global _XG5_MOD, _XG5_NSM
	_XG5_NSM = torch.cuda.get_device_properties(0).multi_processor_count
	if _XG5_MOD is None:
		_XG5_MOD = _XG5Mod()


from nvfp4 import dequantize

MOEX_SRC = r"""#define MOE_GDC_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define MOE_GDC_LAUNCH() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define MOE_FT_CFG 4
#define MOE_HELP_ED
#define MOE_HELP_KM 2
#define MOE_W0_RA_M 2
#define MOE_W0_ET_M 2
#define MOE_E2_KSXNT2 2
#define MOE_LATE9 1500
#define MOE_LATE9_CFG 1
#define MOE_END_RO
#define MOE_CGS_ROK 514
#define MOE_S5R
#if defined(MOE_S5R) && !defined(MOE_S5R_FIT)
#undef MOE_S5R
#endif
#define MOE_E2_SPLF
#define MOE_E2_KSXNT1 4
#define MOE_SPLW (KW>1?0.75f:1.0f)
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
#define MOE_IT2_XS
#define MOE_IT_XS
#define MOE_WGSN_NT 4
#define MOE_KSX8 4
#define MOE_SPLW8 0.6f
#define MOE_GCP
#define MOE_GCP_NT 8
#define MOE_S6O
#define MOE_WPS_ESUS 200
#define MOE_WPS_SSUS 200
#define MOE_PREG 72
#define MOE_EARLY_NS 2
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define MOE_IT_BFV false
#define MOE_IT_XSV true
#define MOE_IT_XSBV false
#define MOE_IT_XSF_M 3
#define MOE_CGS_DZ_M 0
#define MOE_CGS_DZF 0
#define CDZK ((((MOE_CGS_DZ_M) & 1) && ITX) || (((MOE_CGS_DZ_M) & 2) && IT2X))
#define MOE_IT2_BFV false
#define MOE_IT2_XSV true
#define MOE_IT2_XSBV false
#define MOE_IT2_S6EV true
#define IT2K (AEPI && KW == 1 && NT == 4 && MW == 1)
#define IT2X (IT2K && MOE_IT2_XSV && !MOE_XB0V && HASWG && WGMIN == 3 && MOE_WPA_BUFB > 0)
#define IT2XOFF (WB + SB + 8 * XP)
#define ITE ((ITK || (MOE_IT2_S6EV && IT2K)) && !MOE_XB0V && MW <= 8 && MOE_WPA_BUFB > 0)
#define W0KB (SEPIC ? (NT == 1 ? 1 : 2) : (IT2K ? 4 : ((ITK && MW == 4) ? 8 : ((ITK && MW == 8) ? 16 : 0))))
#undef MOE_W0_S6E_M
#define MOE_W0_S6E_M 0
#define W0SEK (SEPIC && S6 && MOE_S6OV && ((MOE_W0_S6E_M) & W0KB))
#undef MOE_W0_SA_M
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#define W0SA(site) (((MOE_W0_SA_M) & W0KB) && ((MOE_W0_SA_S) & (site)))
#define W0ETK ((MOE_W0_ET_M) & W0KB)
#define MOE_W0_ETF 0
#define MOE_W0_RW 0
#define MOE_W0_RAV ((MOE_W0_RA_M) & W0KB)
#define W0SXK false
#undef MOE_W0_QM_M
#define MOE_W0_QM_M 0
#define W0QMK (AEPI && !SEPIC && ((MOE_W0_QM_M) & W0KB))
#undef MOE_W0_HP_M
#define MOE_W0_HP_M 0
#define MOE_W0_HPF 0
#define W0RHK false
#undef MOE_W0_EB_M
#define MOE_W0_EB_M 0
#define MOE_W0_EBF 0
#define W0EBK (SEPIC && ((MOE_W0_EB_M) & W0KB))
#define W0EBT() do { if constexpr (W0EBK) { const u32 eba = smem_addr(&aq_full[2 + q_epi % SEPN]), ebp = ((q_epi / SEPN) & 1) ^ 1;                        w0eb = ((MOE_W0_EBF) & 1) ? mbar_test(eba, ebp) : mbar_try(eba, ebp); } } while (0)
#define MOE_W0_HPK 0
#define W0HPK ((MOE_W0_HP_M) & W0KB)
#define W0HPT() do { if constexpr (W0HPK) { w0hp = ((MOE_W0_HPF) & 1) ? mbar_test(smem_addr(&bars[it % NS]), (it / NS) & 1) : mbar_try(smem_addr(&bars[it % NS]), (it / NS) & 1);                                             if constexpr (((MOE_W0_HPK) & 1) != 0) { u32 hpt = w0hp ? 1u : 0u; asm volatile("" : "+r"(hpt)); w0hp = hpt; } } } while (0)
#define W0CSSK false
struct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };
DEVI u32 smem_addr(const void* p) {
	u32 r;
	asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
	return r;
}
template <bool C> DEVI u32 w0_sa(const void* p) {
	return smem_addr(p);
}
DEVI float u2f(u32 x) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x)); return f; }
DEVI void mbar_init(u32 bar, u32 count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_arrive_n(u32 bar, u32 n) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEVI bool mbar_test(u32 bar, u32 parity) {
	u32 ok;
	asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
							 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok != 0;
}
DEVI bool mbar_try(u32 bar, u32 parity) {
	u32 ok;
	asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
							 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	return ok != 0;
}
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar, u32 parity) {
	u32 ok;
	asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
							 : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");
	return ok != 0;
}
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
DEVI void mbar_sleep(u32 bar, u32 parity) {
	while (!mbar_try_s(bar, parity)) {}
}
template <int HINT> DEVI void mbar_sleep_h(u32 bar, u32 parity) {
	u32 ok = 0;
	while (!ok)
		asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
								 : "=r"(ok) : "r"(bar), "r"(parity), "n"(HINT) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
							 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void prefetch_l2(const void* src, u32 bytes) {
	asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
DEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
	int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed(const int* p) {
	int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
#define MOE_ACQ_CLOSE4(ptr) (void)ld_acquire(ptr)
DEVI void red_release_add(int* p, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI u32 gtimer() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t)); return t; }
#define FTKB (RW == 4 ? (NT == 1 ? 1 : (NT == 2 ? 2 : 0)) : ((RW == 8 && NT == 4 && MW == 1) ? 4 : 0))
#define FTON (((MOE_FT_CFG) & FTKB) != 0)
#define FT_GSDV FTON
#define FT_INITV false
#define FT_PARV ((FTKB == 1 || FTKB == 2) && PARV)
#define SUEPV ((((1 | 2) & FTKB) != 0) && EARLY && WBLKC)
#define SUEPPV (SUEPV && FTKB == 2)
#define MOES_S1EV (SUEPV && !SUEPPV && ST1 > 1 && NS > 2 && RW == 4 && NT == 1)
#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <bool B, class T, class F> struct wpn_cond { using type = T; };
template <class T, class F> struct wpn_cond<false, T, F> { using type = F; };
#define MOE_WPN_L4V false
#define MOE_WPN_L3MV false
DEVI bool elect_one() {
	u32 p;
	asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(p));
	return p != 0;
}
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
#define MOE_WPA_BUFB ((AEPI && KW == 1 && RW == 8 && !F16R && !F16MSV) ? (NT == 4 ? (MW == 1 ? 16384 : (MW == 2 ? 15360 : (MW <= 4 ? 13312 : 0))) : ((NT == 8 && MW <= 8) ? 13312 : 0)) : 0)
#define MOE_F32T ((MOE_WPA_BUFB - 16) / ((RB + 4) * 4))
#define MOE_WPA_EB 15
#define MOE_WPA_GSCR (64 * 1040)
#define MOE_TMGW mbar_sleep
#define MOE_TMGV (MW >= 4)
#define MOE_CGS_TMK 0
#define TMKB(b) (IT2K && (((MOE_CGS_TMK) >> (b)) & 1))
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__constant__ u32 c_s16 = 16u;
template <int K, bool IM = false> DEVI u32 scale_of(u32 w) {
	u32 x;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));
	return x * (IM ? c_s16 : 16u) + 0x77007700u;
}
__constant__ u32 c_m6 = 0x00100010u;
template <int IDX> DEVI u32 scale6(u32 w0, u32 w1, u32 w2) {
	constexpr int o = 6 * IDX, wi = o / 32, sh = o % 32;
	const u32 lo = wi == 0 ? w0 : wi == 1 ? w1 : w2;
	u32 f;
	if constexpr (sh <= 26) {
		f = (lo >> sh) & 63u;
	} else {
		const u32 hi = wi == 0 ? w1 : w2;
		f = __funnelshift_r(lo, hi, sh) & 63u;
	}
	return f * c_m6 + 0x7B007B00u;
}
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }
__constant__ u32 c_shl[2] = {16u, 64u};
__constant__ u32 c_rot[2] = {1u << 10, 1u << 14};
__constant__ u32 c_roth[2] = {1u << 10, 1u << 14};
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
	u32 o0 = q & M_BF;
	u32 o1 = (q * c_shl[0]) & M_BF;
	u32 o2 = rotl(q, 10) & M_BF;
	u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
	a0 = bmul2(o0, sg);
	a1 = bmul2(o1, sg8);
	a2 = bmul2(o2, sg);
	a3 = bmul2(o3, sg8);
}
template <int H> DEVI u32 bmul2s(u32 a, u32 b) {
	u32 d;
	if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
	else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
	return d;
}
#define MOE_DQO(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
#define MOE_DQHO(...) do { if constexpr (S6V && MOE_S6OV) dequant_ho4(__VA_ARGS__); else dequant_h(__VA_ARGS__); } while (0)
#define MOE_DQKO(...) do { if constexpr (S6V && MOE_S6OV) dequant_ho4(__VA_ARGS__); else MOE_DQK(__VA_ARGS__); } while (0)
DEVI u64 wg_desc(u32 saddr) {
	return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NT> DEVI void wgmma_n16(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
							 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
#define MOE_SCH scale_of_t
#define MOE_DQF dequant
#define MOE_DQK dequant
template <int K> DEVI u32 scale_of_t(u32 w) { return scale_of<K, false>(w); }
template <int NT> DEVI void wgh_n24(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n32(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n40(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n48(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n56(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n64(u32 (&d)[NT][2], const u32* a, u64 desc) {
	asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
							 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
							 : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__constant__ u32 c_h16[3] = {4u, 64u, 512u};
DEVI u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__constant__ u32 c_h29 = 1u << 29;
DEVI void dec16(u32 q, u32& o0, u32& o1, u32& o2, u32& o3) {
	const u32 q4 = q * c_h16[0], q64 = q * c_h16[1], q512 = q * c_h16[2];
	const u32 r13 = rotl(q, 13);
	o0 = (q & 0x8C008C00u) | (q4 & 0x02000200u);
	o1 = (r13 & 0x0A000A00u) | (q4 & 0x84008400u);
	o2 = q64 & 0x8E008E00u;
	o3 = q512 & 0x8E008E00u;
}
DEVI void dequant_h(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
	u32 o0, o1, o2, o3;
	dec16(q, o0, o1, o2, o3);
	a0 = hmul2(o0, sg); a1 = hmul2(o1, sg8); a2 = hmul2(o2, sg); a3 = hmul2(o3, sg8);
}
__constant__ u32 c_h128 = 128u;
template <int K> DEVI u32 scale_of_h(u32 w) {
	u32 x;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));
	return x * c_h128 + 0x3C003C00u;
}
template <int H> DEVI u32 hmul2s(u32 a, u32 b) {
	u32 d;
	if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
	else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
	return d;
}
__constant__ u32 c_m6h[8] = {0x00800080u, 0x00400040u, 0x00200020u, 0x00100010u, 0x00080008u, 0x00040004u, 0x00020002u, 0x00010001u};
__constant__ u32 c_s6o[7] = {16u, 256u, 64u, 8u, 128u, 2048u, 512u};
__constant__ u32 c_s6oc[2] = {0x78007800u, 0x40004000u};
DEVI void s6o_bf(u32 w0, u32 w1, u32 w2, u32 (&R)[8]) {
	constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
	const u32 C = c_s6oc[0];
	R[0] = (w0 & M6) | C;
	R[4] = ((w0 >> 6) & M6) | C;
	R[1] = (w1 & M6) | C;
	R[5] = ((w1 >> 6) & M6) | C;
	R[2] = (w2 & M6) | C;
	R[6] = ((w2 >> 6) & M6) | C;
	const u32 vg = ((w0 * c_s6o[0]) & NB) | ((w2 * c_s6o[1]) & ~NB);
	R[3] = (vg & M6) | C;
	const u32 vh = ((w1 * c_s6o[0]) & NB) | ((w2 * c_s6o[2]) & ~NB);
	R[7] = (vh & M6) | C;
}
DEVI void dequant_o(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
	const u32 o0 = q & M_BF;
	const u32 o1 = (q * c_shl[0]) & M_BF;
	const u32 o2 = rotl(q, 10) & M_BF;
	const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
	a0 = bmul2s<0>(o0, R); a1 = bmul2s<1>(o1, R); a2 = bmul2s<0>(o2, R); a3 = bmul2s<1>(o3, R);
}
DEVI void dequant_ho(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
	u32 o0, o1, o2, o3;
	dec16(q, o0, o1, o2, o3);
	a0 = hmul2s<0>(o0, R); a1 = hmul2s<1>(o1, R); a2 = hmul2s<0>(o2, R); a3 = hmul2s<1>(o3, R);
}
#define MOE_S6OV true
DEVI void dequant_o4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_o(q, R, a0, a1, a2, a3); }
DEVI void dequant_ho4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_ho(q, R, a0, a1, a2, a3); }
#ifdef MOE_S5R
#define MOE_S5RV true
#define MOE_S5RBV false
__constant__ u32 c_s5r[6] = {8u, 0x40000000u, 0x02000000u, 256u, 16u, 1u};
#define S5HI(a, i, k, c) (((a) >> (k)) + (c))
DEVI void s5r_bf(u32 w0, u32 w1, u32 sw, u32 rot, u32 c0, u32 c1, u32 (&R)[8]) {
	R[0] = (w0 & 0x003E003Eu) * c_s5r[0] + c0;
	R[4] = S5HI(w0 & 0x07C007C0u, 1, 2, c1);
	R[1] = (w1 & 0x003E003Eu) * c_s5r[0] + c0;
	R[5] = S5HI(w0 & 0xF800F800u, 2, 7, c1);
	const u32 sr = __funnelshift_r(sw, sw, rot);
	R[2] = (sr & 0x00F000F0u) * c_s5r[5] + ((w0 & 0x00010001u) * c_s5r[3] + c0);
	R[6] = S5HI(w1 & 0x07C007C0u, 1, 2, c1);
	R[3] = (sr & 0x000F000Fu) * c_s5r[4] + ((w1 & 0x00010001u) * c_s5r[3] + c0);
	R[7] = S5HI(w1 & 0xF800F800u, 2, 7, c1);
}
#else
#define MOE_S5RV false
#define MOE_S5RBV false
#endif
DEVI void mma16816h(u32* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
			: "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int KK, int NT> DEVI void cdz_zero(float (&acc)[2][NT][4]) {
#pragma unroll
	for (int a = 0; a < 2; ++a)
#pragma unroll
		for (int b = 0; b < KK && b < NT; ++b)
#pragma unroll
			for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
}
template <int B0, int NT> DEVI void cdz_undef(float (&acc)[2][NT][4]) {
#pragma unroll
	for (int a = 0; a < 2; ++a)
#pragma unroll
		for (int b = B0; b < NT; ++b) {
			{
#pragma unroll
				for (int c = 0; c < 4; ++c) asm volatile("" : "=f"(acc[a][b][c]));
			}
		}
}
template <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
	for (int a = 0; a < 2; ++a)
#pragma unroll
		for (int b = 0; b < NT; ++b)
#pragma unroll
			for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");
}
template <int NT, int NTL, bool S6V, int MASK, int TS, int TE = 16>
DEVI void wgs_step(float (&acc)[2][NT][4], u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8],
									 uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2, u32 xaddr, int T) {
}
template <int NTL, bool S6V, int TS, int TE>
DEVI void wgs_dec(u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8], uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2) {
}
template <bool S6V>
DEVI void wgs_r6(u32 (&R6)[8], u32 s6w0, u32 s6w1, u32 s6w2) {
	if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
	else {
#pragma unroll
		for (int i = 0; i < 8; ++i) R6[i] = 0u;
	}
}
template <int NT, int NTL, bool S6V, int MASK, int P>
DEVI void wgs_body(float (&acc)[2][NT][4], u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8],
									 uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2, u32 xaddr, int T) {
	static_assert(P == 0 || (MASK & ((1 << (P - 1)) - 1)) == 0, "MOE_WGSN_PRE: no group may close before step P - 1");
	wgs_step<NT, NTL, S6V, MASK, P, 16>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, xaddr, T);
}
#ifdef MOE_S5R
template <int NT, int NTL, bool S6V = false, bool SPL = false, bool S5 = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
													 u32 xaddr, int T, const unsigned char* sclbs = nullptr, u32 s5rot = 0u, u32 s5c0 = 0u, u32 s5c1 = 0u) {
	static_assert(!S5 || (S6V && !SPL && MOE_S6OV), "MOE_S5R: the S6O body");
#else
template <int NT, int NTL, bool S6V = false, bool SPL = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
													 u32 xaddr, int T) {
	constexpr bool S5 = false;
#endif
	uint4 qw[2][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	uint2 sv0, sv1;
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
#ifdef MOE_S5R
	u32 s5w0 = 0u, s5w1 = 0u, s5s = 0u;
	if constexpr (S5) {
		const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
		s5w0 = s5w.x; s5w1 = s5w.y;
		s5s = *reinterpret_cast<const u32*>(sclbs);
	} else
#endif
	{
		s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
	}
	u32 R6[8];
#ifdef MOE_S5R
	if constexpr (S5) s5r_bf(s5w0, s5w1, s5s, s5rot, s5c0, s5c1, R6);
	else
#endif
	if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
	u32 A[2][2][4][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
		constexpr bool SIM = NTL == 1;
		u32 sg0, sg80, sg1, sg81;
		{
			{ sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
		}
		u32 (&Ab)[2][4][4] = A[kk & 1];
		MOE_DQO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
		MOE_DQO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
		MOE_DQO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
		MOE_DQO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
		MOE_DQO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
		MOE_DQO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
		MOE_DQO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
		MOE_DQO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
		wg_fence();
		const u64 d0 = wg_desc(xaddr + kk * T * 128);
#define MOE_WGDJ (d0 + 2 * jj)
#pragma unroll
		for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
				else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
				else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
				else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
				else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
				else wgmma_n64<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
			}
		}
		wg_commit();
		wg_wait<1>();
	}
#undef MOE_WGDJ
	wg_wait<0>();
	pin_acc<NT>(acc);
}
template <int NT, int NTL, bool S6V = false>
DEVI void stage_compute_wgh(u32 (&hacc)[2][NT][2], const unsigned char* wbase, const unsigned char* sclb,
													 u32 xaddr, int T) {
	uint4 qw[2][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	uint2 sv0, sv1;
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
	if constexpr (S6V) {
		s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
	} else {
		sv0 = *reinterpret_cast<const uint2*>(sclb);
		sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
	}
	u32 R6[8];
	u32 A[2][2][4][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
		constexpr bool SIM = NTL == 1;
		u32 sg0, sg80, sg1, sg81;
		if constexpr (S6V) {
			{ sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
		} else {
		const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
		sg0 = (kk & 1) ? MOE_SCH<2>(sw0) : MOE_SCH<0>(sw0);
		sg80 = (kk & 1) ? MOE_SCH<3>(sw0) : MOE_SCH<1>(sw0);
		sg1 = (kk & 1) ? MOE_SCH<2>(sw1) : MOE_SCH<0>(sw1);
		sg81 = (kk & 1) ? MOE_SCH<3>(sw1) : MOE_SCH<1>(sw1);
		}
		u32 (&Ab)[2][4][4] = A[kk & 1];
#define MOE_DJ (d0 + 2 * jj)
		MOE_DQKO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
		MOE_DQKO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
		MOE_DQKO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
		MOE_DQKO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
		MOE_DQKO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
		MOE_DQKO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
		MOE_DQKO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
		MOE_DQKO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
		wg_fence();
		const u64 d0 = wg_desc(xaddr + kk * T * 128);
#pragma unroll
		for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				if constexpr (NTL == 3) wgh_n24<NT>(hacc[r], Ab[r][jj], MOE_DJ);
				else if constexpr (NTL == 4) wgh_n32<NT>(hacc[r], Ab[r][jj], MOE_DJ);
				else if constexpr (NTL == 5) wgh_n40<NT>(hacc[r], Ab[r][jj], MOE_DJ);
				else if constexpr (NTL == 6) wgh_n48<NT>(hacc[r], Ab[r][jj], MOE_DJ);
				else if constexpr (NTL == 7) wgh_n56<NT>(hacc[r], Ab[r][jj], MOE_DJ);
				else wgh_n64<NT>(hacc[r], Ab[r][jj], MOE_DJ);
			}
		}
		wg_commit();
		wg_wait<1>();
	}
	wg_wait<0>();
}
template <bool S6V>
DEVI void wg_load(uint4 (&qw)[2][4], uint2& sv0, uint2& sv1, u32& s6w0, u32& s6w1, u32& s6w2,
									const unsigned char* wbase, const unsigned char* sclb) {
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	if constexpr (S6V) {
		s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
	} else {
		sv0 = *reinterpret_cast<const uint2*>(sclb);
		sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
	}
}
template <int kk, bool S6V>
DEVI void wg_dec(u32 (&Ab)[2][4][4], const uint4 (&qw)[2][4], uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2) {
	static_assert(!(S6V && MOE_S6OV), "MOE_S6O: the MOE_WGX path keeps the scale6 layout");
	const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
	u32 sg0, sg80, sg1, sg81;
	if constexpr (S6V) {
		sg0 = scale6<2 * kk>(s6w0, s6w1, s6w2); sg80 = scale6<2 * kk + 1>(s6w0, s6w1, s6w2);
		sg1 = scale6<8 + 2 * kk>(s6w0, s6w1, s6w2); sg81 = scale6<9 + 2 * kk>(s6w0, s6w1, s6w2);
	} else {
		const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
		sg0 = (kk & 1) ? scale_of<2>(sw0) : scale_of<0>(sw0);
		sg80 = (kk & 1) ? scale_of<3>(sw0) : scale_of<1>(sw0);
		sg1 = (kk & 1) ? scale_of<2>(sw1) : scale_of<0>(sw1);
		sg81 = (kk & 1) ? scale_of<3>(sw1) : scale_of<1>(sw1);
	}
	dequant(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
	dequant(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
	dequant(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
	dequant(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
	dequant(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
	dequant(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
	dequant(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
	dequant(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
}
template <int NT, int NTL>
DEVI void wg_issue(float (&acc)[2][NT][4], u32 (&Ab)[2][4][4], u64 d0) {
	wg_fence();
#pragma unroll
	for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			if constexpr (NTL == 2) wgmma_n16<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
			else wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
		}
	}
	wg_commit();
}
template <int NT, int NTL, bool S6V, int NS, int STAGE, int XOFF>
DEVI void item_compute_wg(float (&acc)[2][NT][4], const unsigned char* stages, u64* bars, int& s, u32& ph,
													int nst, u32 woff, u32 soff, int T, int lane) {
	uint4 qw[2][4];
	uint2 sv0 = make_uint2(0u, 0u), sv1 = make_uint2(0u, 0u);
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
	u32 A[2][2][4][4];
	const unsigned char* sbase = stages + s * STAGE;
	wg_load<S6V>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + woff, sbase + soff);
	int sp = s;
	wg_dec<0, S6V>(A[0], qw, sv0, sv1, s6w0, s6w1, s6w2);
#pragma unroll 1
	for (int st = 0; st < nst; ++st) {
		const u32 xaddr = smem_addr(sbase + XOFF);
		wg_issue<NT, NTL>(acc, A[0], wg_desc(xaddr));
		wg_dec<1, S6V>(A[1], qw, sv0, sv1, s6w0, s6w1, s6w2);
		wg_issue<NT, NTL>(acc, A[1], wg_desc(xaddr + 1 * T * 128));
		wg_wait<1>();
		wg_dec<2, S6V>(A[0], qw, sv0, sv1, s6w0, s6w1, s6w2);
		wg_issue<NT, NTL>(acc, A[0], wg_desc(xaddr + 2 * T * 128));
		wg_wait<1>();
		wg_dec<3, S6V>(A[1], qw, sv0, sv1, s6w0, s6w1, s6w2);
		wg_issue<NT, NTL>(acc, A[1], wg_desc(xaddr + 3 * T * 128));
		const bool more = st + 1 < nst;
		wg_wait<1>();
		wg_wait<0>();
	}
	wg_wait<0>();
	pin_acc<NT>(acc);
}
template <int kk>
DEVI void wgh_dec(u32 (&Ab)[2][4][4], const uint4 (&qw)[2][4], uint2 sv0, uint2 sv1) {
	const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
	const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
	const u32 sg0 = (kk & 1) ? MOE_SCH<2>(sw0) : MOE_SCH<0>(sw0);
	const u32 sg80 = (kk & 1) ? MOE_SCH<3>(sw0) : MOE_SCH<1>(sw0);
	const u32 sg1 = (kk & 1) ? MOE_SCH<2>(sw1) : MOE_SCH<0>(sw1);
	const u32 sg81 = (kk & 1) ? MOE_SCH<3>(sw1) : MOE_SCH<1>(sw1);
	MOE_DQF(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
	MOE_DQF(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
	MOE_DQF(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
	MOE_DQF(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
	MOE_DQF(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
	MOE_DQF(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
	MOE_DQF(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
	MOE_DQF(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
}
template <int NT, int NTL>
DEVI void wgh_issue(u32 (&hacc)[2][NT][2], u32 (&Ab)[2][4][4], u64 d0) {
	wg_fence();
#pragma unroll
	for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			if constexpr (NTL == 3) wgh_n24<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 4) wgh_n32<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 5) wgh_n40<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 6) wgh_n48<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
			else if constexpr (NTL == 7) wgh_n56<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
			else wgh_n64<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
		}
	}
	wg_commit();
}
template <int NT, int NTL, int U, int NS, int STAGE, int XOFF>
DEVI void item_compute_wgh(u32 (&hacc)[2][NT][2], const unsigned char* stages, u64* bars, int& s, u32& ph,
													 int nst, u32 woff, u32 soff, int T, int lane) {
	uint4 qw[2][4];
	uint2 sv0, sv1;
	u32 A[2][2][4][4];
#pragma unroll 1
	for (int st = 0; st < nst; st += U) {
		int sp = s;
#pragma unroll
		for (int u = 0; u < U; ++u) {
			const unsigned char* sbase = stages + s * STAGE;
#pragma unroll
			for (int kk = 0; kk < 4; ++kk) {
				qw[0][kk] = *reinterpret_cast<const uint4*>(sbase + woff + kk * 512);
				qw[1][kk] = *reinterpret_cast<const uint4*>(sbase + woff + 2048 + kk * 512);
			}
			sv0 = *reinterpret_cast<const uint2*>(sbase + soff);
			sv1 = *reinterpret_cast<const uint2*>(sbase + soff + 256);
			const u32 xaddr = smem_addr(sbase + XOFF);
			wgh_dec<0>(A[0], qw, sv0, sv1);
			wgh_issue<NT, NTL>(hacc, A[0], wg_desc(xaddr));
			wgh_dec<1>(A[1], qw, sv0, sv1);
			wgh_issue<NT, NTL>(hacc, A[1], wg_desc(xaddr + 1 * T * 128));
			wg_wait<1>();
			wgh_dec<2>(A[0], qw, sv0, sv1);
			wgh_issue<NT, NTL>(hacc, A[0], wg_desc(xaddr + 2 * T * 128));
			wg_wait<1>();
			wgh_dec<3>(A[1], qw, sv0, sv1);
			wgh_issue<NT, NTL>(hacc, A[1], wg_desc(xaddr + 3 * T * 128));
		}
		wg_wait<0>();
	}
}
template <int NT, int NTL, bool S6V = false, bool ZP = false>
DEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
												const unsigned char* xbase, int XP, const unsigned char* xlast = nullptr) {
	uint4 qw[2][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	uint2 sv0, sv1;
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
	{
		s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
	}
	u32 R6[8];
	if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
	uint4 bx[2][NTL][2];
#pragma unroll
	for (int nt = 0; nt < NTL; ++nt) {
		const unsigned char* xp = (xbase + nt * 8 * XP);
		bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
		bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
	}
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		if (kk < 3) {
#pragma unroll
			for (int nt = 0; nt < NTL; ++nt) {
				const unsigned char* xp = ((xbase + nt * 8 * XP)) + (kk + 1) * 128;
				bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
				bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
			}
		}
		const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
		constexpr bool SIM = NTL == 1;
		u32 sg0, sg80, sg1, sg81;
		{
			{ sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
		}
		u32 A[2][4][4];
#define MOE_DQB(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
		MOE_DQB(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
		MOE_DQB(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
		MOE_DQB(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
		MOE_DQB(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
		MOE_DQB(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
		MOE_DQB(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
		MOE_DQB(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
		MOE_DQB(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt) {
			const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
			const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
			for (int jj = 0; jj < 4; ++jj)
#pragma unroll
				for (int r = 0; r < 2; ++r)
					mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
		}
	}
}
#ifdef MOE_S5R
template <int NT, int NTL>
DEVI void stage_compute5(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb, const unsigned char* sclbs,
												 u32 rot, u32 c0, u32 c1, const unsigned char* xbase, int XP) {
	uint4 qw[2][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
	const u32 s5s = *reinterpret_cast<const u32*>(sclbs);
	u32 R6[8];
	s5r_bf(s5w.x, s5w.y, s5s, rot, c0, c1, R6);
	uint4 bx[2][NTL][2];
#pragma unroll
	for (int nt = 0; nt < NTL; ++nt) {
		const unsigned char* xp = xbase + nt * 8 * XP;
		bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
		bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
	}
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		if (kk < 3) {
#pragma unroll
			for (int nt = 0; nt < NTL; ++nt) {
				const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;
				bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
				bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
			}
		}
		const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
		const u32 sg0 = R6[kk], sg1 = R6[4 + kk];
		u32 A[2][4][4];
		dequant_o(q0.x, sg0, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
		dequant_o(q0.y, sg0, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
		dequant_o(q0.z, sg0, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
		dequant_o(q0.w, sg0, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
		dequant_o(q1.x, sg1, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
		dequant_o(q1.y, sg1, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
		dequant_o(q1.z, sg1, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
		dequant_o(q1.w, sg1, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt) {
			const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
			const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
			for (int jj = 0; jj < 4; ++jj)
#pragma unroll
				for (int r = 0; r < 2; ++r)
					mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
		}
	}
}
#endif
DEVI u32 ds_wd(const uint4& q, int j) { return j == 0 ? q.x : (j == 1 ? q.y : (j == 2 ? q.z : q.w)); }
DEVI void ds_ints(u32 q, u32 (&o)[4], int dord) {
	if (dord == 1 || dord == 3) {
		o[3] = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
		o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
	} else if (dord == 4) {
		const u32 t = q * c_shl[1], u = rotl(q, 14);
		o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
		o[3] = (t & 0x80C080C0u) | (u & 0x01000100u);
	} else {
		o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
		o[3] = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
	}
}
DEVI void ds_muls(const u32 (&o)[4], u32 R, u32* a, int dord) {
	if (dord == 1 || dord == 3) { a[3] = bmul2s<1>(o[3], R); a[0] = bmul2s<0>(o[0], R); a[1] = bmul2s<1>(o[1], R); a[2] = bmul2s<0>(o[2], R); }
	else if (dord == 5) { a[3] = bmul2s<1>(o[3], R); a[2] = bmul2s<0>(o[2], R); a[1] = bmul2s<1>(o[1], R); a[0] = bmul2s<0>(o[0], R); }
	else { a[0] = bmul2s<0>(o[0], R); a[1] = bmul2s<1>(o[1], R); a[2] = bmul2s<0>(o[2], R); a[3] = bmul2s<1>(o[3], R); }
}
DEVI void ds_dec(u32 q, u32 R, u32* a, int dord) {
	if (dord == 2) {
		const u32 o0 = q & M_BF; a[0] = bmul2s<0>(o0, R);
		const u32 o1 = (q * c_shl[0]) & M_BF; a[1] = bmul2s<1>(o1, R);
		const u32 o2 = rotl(q, 10) & M_BF; a[2] = bmul2s<0>(o2, R);
		const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u); a[3] = bmul2s<1>(o3, R);
	} else if (dord == 3) {
		const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u); a[3] = bmul2s<1>(o3, R);
		const u32 o0 = q & M_BF; a[0] = bmul2s<0>(o0, R);
		const u32 o1 = (q * c_shl[0]) & M_BF; a[1] = bmul2s<1>(o1, R);
		const u32 o2 = rotl(q, 10) & M_BF; a[2] = bmul2s<0>(o2, R);
	} else {
		u32 o[4];
		ds_ints(q, o, dord);
		ds_muls(o, R, a, dord);
	}
}
template <int NTL> struct DsCarry { u32 A[2][4][4]; uint4 b[NTL][2]; };
template <int NTL> DEVI void ds_czero(DsCarry<NTL>& c) {
#pragma unroll
	for (int r = 0; r < 2; ++r)
#pragma unroll
		for (int j = 0; j < 4; ++j)
#pragma unroll
			for (int e = 0; e < 4; ++e) c.A[r][j][e] = 0u;
#pragma unroll
	for (int n = 0; n < NTL; ++n) { c.b[n][0] = make_uint4(0u, 0u, 0u, 0u); c.b[n][1] = make_uint4(0u, 0u, 0u, 0u); }
}
template <int MO, int SPL, int DEF, int NT, int NTL>
DEVI void ds_cmma(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& c) {
	constexpr int J0 = 2;
	auto m1 = [&](int r, int jj, int nt) {
		const uint4 b0 = c.b[nt][0], b1 = c.b[nt][1];
		const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
		if (SPL && (jj & 1)) mma16816(acc2[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
		else mma16816(acc[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
	};
	{
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
			for (int jj = J0; jj < 4; ++jj)
#pragma unroll
				for (int r = 0; r < 2; ++r) m1(r, jj, nt);
	}
}
#ifdef MOE_S5R
template <int ORD, int DORD, int SCL, int WLD, int XLD, int MO, int SPL, int DEF, int NT, int NTL, bool S5 = false>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
									 const unsigned char* xbase, int XP, DsCarry<NTL>& cr, const unsigned char* sclbs = nullptr, u32 s5rot = 0u,
									 u32 s5c0 = 0u, u32 s5c1 = 0u) {
	static_assert(!S5 || SCL != 1, "MOE_S5R: the stage's 8 pairs up front");
#else
template <int ORD, int DORD, int SCL, int WLD, int XLD, int MO, int SPL, int DEF, int NT, int NTL>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
									 const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
	constexpr bool S5 = false;
#endif
	uint4 qw[2][4];
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
		if (WLD == 0 || kk < WLD) {
			qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
			qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
		}
	u32 R6[8];
#ifdef MOE_S5R
	if constexpr (S5) {
		const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
		const u32 s5s = *reinterpret_cast<const u32*>(sclbs);
		s5r_bf(s5w.x, s5w.y, s5s, s5rot, s5c0, s5c1, R6);
	} else
#endif
	{
	if (SCL != 2) { s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8); }
	if (SCL != 1) s6o_bf(s6w0, s6w1, s6w2, R6);
	}
	uint4 bx[4][NTL][2];
	constexpr int XA = ((((1))));
#pragma unroll
	for (int c = 0; c < XA; ++c)
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt) {
			bx[c][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + c * 128);
			bx[c][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + c * 128 + 16);
		}
	if (DEF) ds_cmma<MO, SPL, DEF, NT, NTL>(acc, acc2, cr);
	u32 A[4][2][4][4];
	u32 Rc[4][2];
	auto rsel = [&](int kk, int rg) -> u32 { return (R6[rg * 4 + kk]); };
	auto mma1 = [&](int kk, int rg, int jj, int nt) {
		if (DEF && kk == 3 && jj >= (2)) return;
		const uint4 b0 = bx[kk][nt][0], b1 = bx[kk][nt][1];
		const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
		if (SPL && (jj & 1)) mma16816(acc2[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
		else mma16816(acc[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
	};
	auto mmaw = [&](int kk, int rg, int jj) {
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt) mma1(kk, rg, jj, nt);
	};
	auto mmas = [&](int kk) {
		{
#pragma unroll
			for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
				for (int jj = 0; jj < 4; ++jj)
#pragma unroll
					for (int r = 0; r < 2; ++r) mma1(kk, r, jj, nt);
		}
	};
	auto dec = [&](int kk, int rg, int jj) { ds_dec(ds_wd(qw[rg][kk], jj), rsel(kk, rg), A[kk][rg][jj], DORD); };
	auto decall = [&](int kk) {
		{
#pragma unroll
			for (int r = 0; r < 2; ++r)
#pragma unroll
				for (int jj = 0; jj < 4; ++jj) dec(kk, r, jj);
		}
	};
	auto pre = [&](int kk) {
		const int xn = (kk + 1);
		if (xn < 4) {
#pragma unroll
			for (int nt = 0; nt < NTL; ++nt) {
				bx[xn][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128);
				bx[xn][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128 + 16);
			}
		}
	};
	auto scl = [&](int kk) {  };
	constexpr int LAG = ((((0))));
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		pre(kk);
		{ scl(kk); decall(kk); mmas(kk); }
	}
	if (DEF) {
#pragma unroll
		for (int r = 0; r < 2; ++r)
#pragma unroll
			for (int j = 0; j < 4; ++j)
#pragma unroll
				for (int e = 0; e < 4; ++e) cr.A[r][j][e] = A[3][r][j][e];
#pragma unroll
		for (int n = 0; n < NTL; ++n) { cr.b[n][0] = bx[3][n][0]; cr.b[n][1] = bx[3][n][1]; }
	}
}
#define MOE_DS41 100000002
#define MOE_DS42 100000012
#define MOE_DS81 100000002
#define MOE_DS82 100000012
#define MOE_DS42M1 100000012
#define MOE_DS41M1 0
__host__ __device__ constexpr int ds_code(int rw, int kw, int nt, int k, int mw) {
	return (rw != 8 || kw != 1) ? 0 : (mw == 1 ? (nt == 4 ? (k == 1 ? MOE_DS41M1 : (k == 2 ? MOE_DS42M1 : 0)) : 0)
				 : (nt == 4 ? (k == 1 ? MOE_DS41 : (k == 2 ? MOE_DS42 : 0)) : (nt == 8 ? (k == 1 ? MOE_DS81 : (k == 2 ? MOE_DS82 : 0)) : 0)));
}
__host__ __device__ constexpr int ds_def(int c) { return c >= 100000000 ? c % 10 : 0; }
template <int C, int NT, int NTL>
DEVI void stage_ds_c(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
										 const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
	static_assert(C >= 100000000 && C < 200000000, "MOE_DS*: 1<ORD><DORD><SCL><WLD><XLD><MO><SPL><DEF>");
	stage_ds<(C / 10000000) % 10, (C / 1000000) % 10, (C / 100000) % 10, (C / 10000) % 10, (C / 1000) % 10, (C / 100) % 10,
					 (C / 10) % 10, C % 10, NT, NTL>(acc, acc2, wbase, sclb, xbase, XP, cr);
}
#ifdef MOE_S5R
template <int C, int NT, int NTL>
DEVI void stage_ds_c5(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
											const unsigned char* sclbs, u32 rot, u32 c0, u32 c1, const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
	stage_ds<(C / 10000000) % 10, (C / 1000000) % 10, (C / 100000) % 10, (C / 10000) % 10, (C / 1000) % 10, (C / 100) % 10,
					 (C / 10) % 10, C % 10, NT, NTL, true>(acc, acc2, wbase, sclb, xbase, XP, cr, sclbs, rot, c0, c1);
}
#endif
template <int C, int NT, int NTL>
DEVI void ds_flush(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& cr) {
	if constexpr (C != 0 && ds_def(C) != 0) ds_cmma<(C / 100) % 10, (C / 10) % 10, C % 10, NT, NTL>(acc, acc2, cr);
	if constexpr (C != 0 && (C / 10) % 10 != 0) {
#pragma unroll
		for (int a = 0; a < 2; ++a)
#pragma unroll
			for (int b = 0; b < NTL; ++b)
#pragma unroll
				for (int c = 0; c < 4; ++c) { acc[a][b][c] += acc2[a][b][c]; acc2[a][b][c] = 0.f; }
	}
}
template <int NT, int NTL, bool S6V = false, bool ZP = false>
DEVI void stage_compute_h(u32 (&hacc)[2][NT][2], const unsigned char* wbase, const unsigned char* sclb,
													const unsigned char* xbase, int XP, const unsigned char* xlast = nullptr) {
	uint4 qw[2][4];
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
		qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
	}
	uint2 sv0, sv1;
	u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
	if constexpr (S6V) {
		s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
	} else {
		sv0 = *reinterpret_cast<const uint2*>(sclb);
		sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
	}
	u32 R6[8];
	uint4 bx[2][NTL][2];
#pragma unroll
	for (int nt = 0; nt < NTL; ++nt) {
		const unsigned char* xp = (ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP;
		bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
		bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
	}
#pragma unroll
	for (int kk = 0; kk < 4; ++kk) {
		const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
		u32 sg0, sg80, sg1, sg81;
		if constexpr (S6V) {
			{ sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
		} else {
			const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
			sg0 = (kk & 1) ? scale_of_h<2>(sw0) : scale_of_h<0>(sw0);
			sg80 = (kk & 1) ? scale_of_h<3>(sw0) : scale_of_h<1>(sw0);
			sg1 = (kk & 1) ? scale_of_h<2>(sw1) : scale_of_h<0>(sw1);
			sg81 = (kk & 1) ? scale_of_h<3>(sw1) : scale_of_h<1>(sw1);
		}
		u32 A[2][4][4];
		MOE_DQHO(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
		MOE_DQHO(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
		MOE_DQHO(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
		MOE_DQHO(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
		MOE_DQHO(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
		MOE_DQHO(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
		MOE_DQHO(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
		MOE_DQHO(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
		for (int nt = 0; nt < NTL; ++nt) {
			const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
			const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
			for (int jj = 0; jj < 4; ++jj)
#pragma unroll
				for (int r = 0; r < 2; ++r)
					mma16816h(hacc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
		}
	}
}
DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX,
											 int& phase, int& tile, int& rb, int& ks, int& kss) {
	const int n1 = ntiles * NRB1;
	if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }
	phase = 2;
	int j = item - n1;
	const int na = tsplit * NRB2 * KS2;
	if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; rb = j / KS2; ks = j - rb * KS2; }
	else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; rb = j / KSX; ks = j - rb * KSX; }
}
struct Params {
	const u16* x; const int* ids; const float* topk_w; int M; int local_start;
	const u32* w13; const unsigned char* s13; const float* gs13;
	const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;
	u16* inter; float* ypart; u16* out; int* ctr; int pmax;
	u16* xs;
	float* ssq;
	const unsigned char* tmap;
	u16* yh;
	const unsigned char* wc13; const unsigned char* wc2;
	const unsigned char* wc13h; const unsigned char* wc2h;
	const u32* w13h; const u32* w2h;
	const unsigned char* wb13; const unsigned char* wb2;
};
DEVI void warm_consts() {
	u32 c0, c1, c2;
	asm volatile("ld.const.u32 %0, [c_shl];" : "=r"(c0));
	asm volatile("ld.const.u32 %0, [c_shl+4];" : "=r"(c1));
	asm volatile("ld.const.u32 %0, [c_s16];" : "=r"(c2));
	asm volatile("" :: "r"(c0), "r"(c1), "r"(c2));
}
#define WARM_P(f) asm volatile("" :: "l"((u64)(f)))
DEVI void st_bf4(u16* p, float4 v) {
	const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
	*reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
DEVI float4 ld_bf4(const u16* p) {
	const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
	return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
DEVI float4 bf_round4(float4 v) {
	return make_float4(u2f((u32)f2bf(v.x) << 16), u2f((u32)f2bf(v.y) << 16), u2f((u32)f2bf(v.z) << 16), u2f((u32)f2bf(v.w) << 16));
}
DEVI float4 bf_round4p(float4 v) {
	u32 lo, hi;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
	return make_float4(u2f(lo << 16), u2f(lo & 0xFFFF0000u), u2f(hi << 16), u2f(hi & 0xFFFF0000u));
}
#define MOE_CREG 216
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#define MOE_WGMIN 3
#define MOE_XB0V false
#define MOE_NOC false
__device__ __noinline__ void wp32_fst(const u32* bm, const u32* w13, const unsigned char* s13, const u16* x, int M,
																			unsigned char* info, u32 st0, u32 b0, int item, int nrb1, int ns, int stage,
																			int wb, int sb, int srg, int rgs, int xp, int cmax, int dry
#ifdef MOE_S5R
																			, int s5cr
#endif
																			) {
	const int lane = threadIdx.x & 31;
	const bool live = dry == 0;
	const u32 bml = bm[lane];
	const int c = __popc(bml);
	const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
	int key = c > 0 ? (c << 5) | (31 - lane) : -1;
	int p0 = 0, mx = -1;
#pragma unroll 1
	for (int k = 0; k <= tile0; ++k) {
		mx = __reduce_max_sync(0xffffffffu, key);
		if (mx < 0) break;
		if (k < tile0) { p0 += mx >> 5; if (lane == 31 - (mx & 31)) key = -1; }
	}
	if (live && (mx < 0 || (mx >> 5) > cmax)) return;
	const int e0 = 31 - (mx & 31);
	const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
	const int n = __popc(bme);
	const int r = (live && lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;
	const u32 xbytes = n * 512;
	const u64 polw = policy_evict_first(), polx = policy_evict_last();
	const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(w13 + (size_t)e0 * (8192 * 512)) + (size_t)rb0 * rgs * 2048;
	const unsigned char* ssrc = s13 + (size_t)e0 * (8192 * srg) + (size_t)rb0 * rgs * srg;
#pragma unroll 1
	for (int st = 0; st < ns; ++st) {
		const u32 full = b0 + st * 8;
		if (lane == 0 && live) {
			int4* fi = reinterpret_cast<int4*>(info + st * 48);
			fi[0] = make_int4(item, 1, tile0, rb0);
			fi[1] = make_int4(0, st, 0, n);
			fi[2] = make_int4(p0, e0, 0, 0);
#if defined(MOE_S5R)
			mbar_arrive_tx(full, wb + (s5cr ? sb - sb / 6 + (st == 0 ? s5cr : 0) : sb) + xbytes);
#else
			mbar_arrive_tx(full, wb + sb + xbytes);
#endif
			bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 512 * 2048, rgs * 2048, full, polw);
#ifdef MOE_S5R
			bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, s5cr ? rgs * srg - rgs * srg / 6 + (st == 0 ? s5cr : 0) : rgs * srg, full, polw);
#else
			bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, rgs * srg, full, polw);
#endif
		}
		__syncwarp();
		if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
	}
	__syncwarp();
}
template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
	constexpr int KW = 8 / RW;
	constexpr bool WG4 = true;
#define MOE_WARM_ALL 0
	constexpr bool WARM = NT >= MOE_GATHER_MIN0 || MOE_WARM_ALL;
	constexpr bool DEPI = KW == 1 && NT <= 2;
#define MOE_WSC_NT 4
	constexpr bool WSC = KW == 1 && NT >= MOE_WSC_NT && !(NT == 4 && MW == 1 && MOE_WSC_NT == 4 && !MOE_WPN_L3MV);
#define MOE_AEPI_NT 4
#define MOE_AEPI_KW2 0
	constexpr bool AEPI = (KW == 1 || (KW == 2 && MOE_AEPI_KW2)) && NT >= MOE_AEPI_NT && !DEPI;
	constexpr bool ITK = AEPI && KW == 1 && NT == 8;
	constexpr bool FSWC = AEPI;
#define MOE_GATHER_MIN 4
	constexpr bool XW = false;
	constexpr int RB = 32 * RW;
	constexpr int RGS = RB / 16;
	constexpr int KST = 256 * KW;
	constexpr int T = 8 * NT;
	constexpr int XP = KST * 2 + 16;
	constexpr int WB = RGS * 2048 * KW;
#define MOE_WGMIN4 3
	constexpr int WGMIN = (KW == 1 && NT >= 8) ? MOE_WGMIN : ((KW == 1 && NT == 4 && WG4) ? MOE_WGMIN4 : 99);
	constexpr bool HASWG = WGMIN < 99;
#define MOE_WGS_MW 4
	constexpr bool WGSPL = false;
	constexpr bool F16V = false;
	constexpr int WGPU = 1;
	constexpr bool F16R = false;
	constexpr bool F16MSV = false;
	constexpr bool S6 = KW == 2 || (KW == 1 && NT >= 4);
	constexpr int SRG = 192;
	constexpr int SB = RGS * SRG * KW;
	constexpr bool ZPV = false;
	static_assert(!HASWG || (WGMIN >= 2 && WGMIN <= 5), "token groups 5..8 need wgmma");
	constexpr int XB = HASWG ? ((T * XP)) : T * XP;
	constexpr int STAGE = HASWG ? (WB + SB + XB + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128;
	constexpr bool ITX = ITK && MOE_IT_XSV && !MOE_XB0V && MW <= 8 && HASWG && WGMIN == 3;
	constexpr int ITXOFF = WB + SB + 16 * XP;
	static_assert(!ITX || (ITXOFF % 128 == 0 && ITXOFF + 16 * (RB + 4) * 4 <= STAGE), "MOE_IT_XS: the staging past row 16 must fit");
	static_assert(!IT2X || (IT2XOFF % 128 == 0 && IT2XOFF + 8 * (RB + 4) * 4 <= STAGE), "MOE_IT2_XS: the staging past row 8 must fit");
	constexpr int RED = (KW - 1) * RW * 1024 * NT;
	constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
	constexpr int ST1 = 16 / KW;
	constexpr int ST2 = 16 / (KW * KS2);
	constexpr int MAXP = MW * 32 * 8;
	constexpr int MAXT = 32 + MAXP / T;
	constexpr int WP = (RGS * 2048 / 4096);
	constexpr int WPB = RGS * 2048 / WP;
	static_assert(ST2 >= 1, "k split");
#define MOE_KSX1 4
#define MOE_WP32_DEPN (512 / RB)
#define MOE_KSX2 MOE_KSX1
	constexpr int KSXK2C = KW != 2 ? 0 : (NT == 1 ? MOE_E2_KSXNT1 : MOE_E2_KSXNT2);
	constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : (NT <= 2 ? MOE_KSX2 : MOE_KSX1)) : (KSXK2C > KS2 ? KSXK2C : KS2);
	constexpr int KSM = KSX;
#define MOE_WZ_KSXR 31
#define MOE_KSXP (((MOE_WZ_KSXR) & 1) ? KSX : KS2)
#define MOE_KSXC (((MOE_WZ_KSXR) >> 1) & 1 ? KSX : KS2)
#define MOE_KSXE (((MOE_WZ_KSXR) >> 2) & 1 ? KSX : KS2)
#define MOE_KSXM (((MOE_WZ_KSXR) >> 3) & 1 ? KSX : KS2)
	constexpr bool TILEDONE = KW <= 2;
	constexpr bool HSPLC = false;
	constexpr bool HSPLP = HSPLC;
	constexpr bool HSPLQ = HSPLC;
	constexpr bool HSPLW = HSPLC;
#define MOE_SSQ_NT 1
	constexpr bool SSQ = (NT <= MOE_SSQ_NT || (KW == 2 && NT <= 2)) && KS2 == 1;
	constexpr bool WBLKC = KW == 2 && RW == 4 && MW == 1 && !HSPLC;
#ifdef MOE_S5R
#define S5P8 false
#define S5P4 (WBLKC && NT == 1)
#define S5P (S6 && MOE_S5RV && (S5P4 || S5P8))
#define S5C (S5P && !MOE_S5RBV)
#define SB5 (S5P ? SB - SB / 6 : SB)
#define S5CR (S5P ? (S5P4 ? 256 : 512) : 0)
#define WBS5 (WB + SB5 + S5CR)
	static_assert(!S5P || (SB == 3072 && RGS == 2 * RW && RW * KW == 8), "MOE_S5R: the (4, *, 1) WBLK and (8, 4, 1) configs");
#endif
#define MOE_WPS_SEPI_MASK 3
	constexpr bool SEPIC = KW == 2 && RW == 4 && NT <= 2 && MW == 1 && !HSPLC && !AEPI && SSQ && !MOE_XB0V && ((MOE_WPS_SEPI_MASK >> (NT - 1)) & 1);
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4 && !(NT == 4 && MW == 1))
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= MOE_GATHER_MIN && !XW && !HSPLP && !MOE_XB0V && !(NT == 4 && MW == 1 && !MOE_WPN_L3MV))
#undef LEAN3C
#define LEAN3C (LEANC && WSC && (NBC || (MOE_WPN_L3MV && NT == 4 && MW == 1)))
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
#undef MOE_L2_CLDV
#define MOE_L2_CLDV (KW == 1 && NT >= 4 && MW >= MOE_L2_CLMW && LEAN3C && !MOE_PNEXT && MOE_PD == 0)
	constexpr int SEPN = NT == 1 ? 2 : 1;
	constexpr int SEPSP = NT == 1 ? RB + 4 : RB;
	constexpr int SEPB = NT == 1 ? (KW * T * (RB + 4) * 4 + 48 + 127) / 128 * 128 : 0;
	constexpr int SEPR = NT == 1 ? KW * T * (RB + 4) * 4 : -256;
	constexpr int NSIG = 4;
	extern __shared__ __align__(128) unsigned char smem[];
	static_assert(NS <= 5, "the header holds at most 5 ring stages");
	static_assert(NS <= 4 || !AEPI, "5 ring stages: no asynchronous-epilogue queue in the header");
	constexpr bool H5 = NS == 5;
	u64* bars = reinterpret_cast<u64*>(smem);
	u64* epi = reinterpret_cast<u64*>(smem + (64));
	u64* sfree = reinterpret_cast<u64*>(smem + (96));
	StageInfo* info = reinterpret_cast<StageInfo*>(smem + (128));
	int2* sinfo = reinterpret_cast<int2*>(smem + (320));
	int* scal = reinterpret_cast<int*>(smem + (352));
	int* ftile = reinterpret_cast<int*>(smem + (416));
	int* off = reinterpret_cast<int*>(smem + (544));
	u64* rdy = reinterpret_cast<u64*>(smem + (672));
	u64* rtd = reinterpret_cast<u64*>(smem + (688));
	u64* plr = reinterpret_cast<u64*>(smem + (752));
	u64* eis = reinterpret_cast<u64*>(smem + (696));
	float* gsm = reinterpret_cast<float*>(smem + 768);
	u64* aq_full = reinterpret_cast<u64*>(smem + 704);
	int* aq_slot = reinterpret_cast<int*>(smem + 736);
	u64* xq = aq_full;
	u32* bm = reinterpret_cast<u32*>(smem + 1024);
	int* wpre = reinterpret_cast<int*>(bm + 32 * MW);
	int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);
	u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);
	signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);
	constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;
	constexpr int RPAD = (KW - 1) * RW * 1024 * NT;
	unsigned char* stages = smem + (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int M = P.M;
#define HKMV (RW == 8 && NT == 8 && ((MW == 4 && ((MOE_HELP_KM) & 1)) || (MW == 8 && ((MOE_HELP_KM) & 2))))
	unsigned char* zbase = stages + NS * STAGE;
	constexpr bool EARLY = (NT == 1 || (NT == 2 && KW == 2)) && MW == 1;
	constexpr bool PARV = true;
#define MOE_PAR_OFF 65536
	constexpr int PAR_OFF = MOE_PAR_OFF, PAR_WORD = MOE_PAR_OFF + 16384;
	int par_r = 0;
	if (PARV && tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
#define MOE_E2_KRSV (SEPIC && KSX > KS2 && PARV)
#define MOE_E2_KRS_NORV false
#define MOE_E2_KRS_NOEV false
	int ypar_r = 0;
	if (MOE_E2_KRSV && tid == 0) ypar_r = __ldcg(P.ctr + PAR_WORD + 1);
	int* CB = P.ctr;
	const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (FT_GSDV ? 1.f : 256.f) : 0.f;
	MOE_GDC_WAIT();
	int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
	{
		const int t = (SUEPV && warp == 8) ? lane : warp * 32 + lane;
		if (t < M && (warp < 8 || !EARLY || (SUEPV && warp == 8))) { hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
	}
	for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
	if (tid == ((KW == 1 || FT_INITV || SUEPV) ? 352 : 0)) {
		for (int s = 0; s < NS; ++s) {
			mbar_init(smem_addr(&bars[s]), 1);
			mbar_init(smem_addr(&bars[NS + s]), 8);
		}
		for (int s = 0; s < NSIG; ++s) {
			mbar_init(smem_addr(&epi[s]), 8);
			mbar_init(smem_addr(&sfree[s]), 1);
		}
		if constexpr (AEPI)
			for (int s = 0; s < NS; ++s) mbar_init(smem_addr(&aq_full[s]), 8);
		if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) mbar_init(smem_addr(stages + NS * STAGE + (0) + MOE_WPA_BUFB - 16), 1);
		if constexpr (SEPIC) {
			mbar_init(smem_addr(&aq_full[0]), 8); mbar_init(smem_addr(&aq_full[1]), 8);
			mbar_init(smem_addr(&aq_full[2]), 2); mbar_init(smem_addr(&aq_full[3]), 2);
		}
		mbar_init(smem_addr(rdy), 1);
		mbar_init(smem_addr(rtd), 1);
		mbar_init(smem_addr(eis), 1);
		mbar_init(smem_addr(plr), 1);
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	}
	__syncthreads();
	constexpr int SUE = (NS < ST1 ? NS : ST1) < 1 ? (NS < ST1 ? NS : ST1) : 1;
	if constexpr (SUEPV && !SUEPPV) {
			if (warp == 8) {
				u32 em = 0;
				if (lane < M) {
					const int ev[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						const int e = ev[j] - P.local_start;
						em |= (unsigned)e < 32u ? 1u << e : 0u;
					}
				}
				const u32 act = __reduce_or_sync(0xffffffffu, em);
				const int sitem = (int)blockIdx.x;
				if (sitem < NRB1 * __popc(act)) {
					const int tile = sitem / NRB1, rb = sitem - tile * NRB1;
					const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
					const int e = __ffs(own) - 1;
					const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);
					const int n = __popc(bme);
					const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));
					const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
					const u64 spol_w = policy_evict_first();
					const u64 spol_x = policy_evict_last();
					const u32 sstage0 = smem_addr(stages), sbars0 = smem_addr(bars);
					for (int st = 0; st < SUE; ++st) {
						const u32 full = sbars0 + st * 8;
						if (lane == 0) {
							int4* fi = reinterpret_cast<int4*>(&info[st]);
							fi[0] = make_int4(sitem, 1, tile, rb);
							fi[1] = make_int4(0, st, st == ST1 - 1, n);
							fi[2] = make_int4(p0, e, 0, MOES_S1EV ? (int)bme : 0);
#ifdef MOE_S5R
							mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);
							if constexpr (S5P) bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, spol_w);
							else bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#else
							mbar_arrive_tx(full, WB + SB + n * KST * 2);
							bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#endif
						}
						__syncwarp();
						if (r >= 0)
							bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
					}
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(smem_addr(eis));
			}
	}
	if (warp < 8 || !EARLY) {
	for (int t0 = warp * 32; t0 < MW * 32; t0 += (EARLY ? 8 : 12) * 32) {
		const int t = t0 + lane;
		u32 em = 0;
		if (t < M) {
			int4 v0 = hv0, v1 = hv1;
			if (t0 != warp * 32) { v0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
			const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				const int e = ev[j] - P.local_start;
				const bool loc = (unsigned)e < 32u;
				lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
				em |= loc ? 1u << e : 0u;
			}
		}
		u32 mine = 0;
		if constexpr ((MW == 1 && ((RW == 4 && KW == 2 && NT == 2) || (RW == 8 && KW == 1 && NT == 4))) || (RW == 8 && KW == 1 && NT == 8 && (MW == 4 || MW == 8))) {
			u32 x = em;
#pragma unroll
			for (int j = 16; j > 0; j >>= 1) {
				const u32 m = j == 16 ? 0x0000ffffu : (j == 8 ? 0x00ff00ffu : (j == 4 ? 0x0f0f0f0fu : (j == 2 ? 0x33333333u : 0x55555555u)));
				const u32 y = __shfl_xor_sync(0xffffffffu, x, j);
				x = (lane & j) ? ((x & ~m) | ((y >> j) & m)) : ((x & m) | ((y & m) << j));
			}
			mine = x;
		} else {
#pragma unroll
			for (int e = 0; e < 32; ++e) {
				const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
				if (lane == e) mine = b;
			}
		}
		bm[lane * MW + (t0 >> 5)] = mine;
	}
	if (tid < 64) gsm[tid] = FT_GSDV ? hgs * 256.f : hgs;
	if (PARV && tid == 0) scal[14] = par_r;
	if (MOE_E2_KRSV && tid == 0) scal[11] = ypar_r;
	if constexpr (EARLY) consumer_sync(); else __syncthreads();
	{
		const int par = scal[14];
		CB = P.ctr + par * PAR_OFF;
		int* OB = P.ctr + (1 - par) * PAR_OFF;
		for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256; i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x)) OB[i] = 0;
		if (!FT_PARV && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {
			if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
		}
		if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {
			if (!FT_PARV && ((tid == 33))) {
				if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);
			}
		}
	}
#define MOE_FSTV (NT >= MOE_GATHER_MIN && KW == 1 && NT == 4 && MW == 1 && !NBC && !EARLY)
#define MOE_FSTDV false
	if constexpr (MOE_FSTV && !MOE_FSTDV) {
		static_assert(!MOE_FSTV || (KST == 256 && sizeof(StageInfo) == 48 && ST1 > NS), "wp32_fst: one-k-warp stages, 48-byte records");
		if (warp == 8) {
			asm volatile("bar.arrive 2, 384;" ::: "memory");
			wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
							 (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32, 0
#ifdef MOE_S5R
							 , S5P ? S5CR : 0
#endif
							 );
		}
	}
	if (warp == 0) {
		int c = 0;
		for (int w = 0; w < MW; ++w) {
			wpre[lane * MW + w] = c;
			c += __popc(bm[lane * MW + w]);
		}
		const int nt = (c + T - 1) / T;
		int rank = lane;
		if constexpr (NT > 1 && !EARLY) {
			{
				u32 gtm = 0u, eqm = 0xffffffffu;
#pragma unroll
				for (int b = 9; b >= 0; --b) {
					const bool one = (c >> b) & 1;
					const u32 B = __ballot_sync(0xffffffffu, one);
					if (one) eqm &= B; else { gtm |= eqm & B; eqm &= ~B; }
				}
				rank = __popc(gtm) + __popc(eqm & ((1u << lane) - 1u));
			}
#define MOE_WPMIX_K 5
#define MOE_WPMIX_NT 8
#define MOE_WPMIX_MW 8
			if constexpr (NT >= MOE_WPMIX_NT && MW <= MOE_WPMIX_MW) {
				const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
				{
					const int m = nz - min((int)(MOE_WPMIX_K), nz);
					if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
				}
			}
		}
		int2* rk = reinterpret_cast<int2*>(tiles);
		rk[rank] = make_int2(c, nt);
		__syncwarp();
		const int2 mine = rk[lane];
		int sc = mine.x, st = mine.y;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
			if (lane >= d) { sc += a; st += b; }
		}
		__syncwarp();
		rk[lane] = make_int2(sc - mine.x, st - mine.y);
		__syncwarp();
		const int2 ex = rk[rank];
		const int o = ex.x, to = ex.y;
		__syncwarp();
		ftile[lane] = to;
		off[lane] = o;
		for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), MOE_E2_KRSV ? o + k * T + scal[11] * MAXP : 0);
		int tot_t = nt, tot_p = c;
		for (int s = 16; s > 0; s >>= 1) {
			tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
			tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
		}
		__syncwarp();
		if (lane == 0) {
			const int nspl = (min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : MOE_SPLW) * gridDim.x / (NRB2 * KS2))));
			const int tsplit = tot_t - nspl;
			scal[0] = tot_t;
			scal[1] = NRB1 * tot_t;
			scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
			scal[3] = tot_p;
			scal[4] = tsplit;
			scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;
			if (MOE_E2_KRSV && !MOE_E2_KRS_NORV && blockIdx.x == 0) {
				P.ctr[PAR_WORD + 2 + 2 * scal[11]] = scal[5];
				P.ctr[PAR_WORD + 3 + 2 * scal[11]] = tot_p;
			}
		}
	}
	if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory"); } else
	if constexpr (EARLY) consumer_sync(); else __syncthreads();
	if (tid == 0) mbar_arrive(smem_addr(rtd));
	}
	constexpr bool GATHER = NT >= MOE_GATHER_MIN;
#define MOE_XDIR_MW 16
#define MOE_XDIRV (GATHER && KW == 1 && NT == 4 && MW <= MOE_XDIR_MW)
#define MOE_XRELV (GATHER && KW == 1 && NT == 4)
#define MOE_RT_WRELV (MOE_XRELV && MW > 1)
#define MOE_KREDV (AEPI && !SSQ && !SEPIC && KW == 1 && KS2 == 1 && KSX > KS2 && GATHER && !GOFF)
#define MOE_KSMC (MOE_KREDV ? 1 : KSM)
	constexpr bool GOFF = false;
	constexpr bool GCP = GATHER && !GOFF && NT >= MOE_GCP_NT;
	if (warp < 8) {
		if constexpr (KW == 1) {
#pragma unroll 1
		for (int i0 = tid; i0 < M * 8; i0 += 1024) {
			int ev[4], pv[4];
#pragma unroll
			for (int u = 0; u < 4; ++u) ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
#pragma unroll
			for (int u = 0; u < 4; ++u) {
				const int t = (i0 + 256 * u) >> 3;
				pv[u] = 0;
				if (ev[u] >= 0) {
					const u32 word = bm[ev[u] * MW + (t >> 5)];
					pv[u] = off[ev[u]] + wpre[ev[u] * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				}
			}
#pragma unroll
			for (int u = 0; u < 4; ++u)
				if (ev[u] >= 0) pair_tok[pv[u]] = (u16)((i0 + 256 * u) >> 3);
		}
		} else
		for (int i = tid; i < M * 8; i += 256) {
			const int e = lid[i];
			if (e >= 0) {
				const int t = i >> 3;
				const u32 word = bm[e * MW + (t >> 5)];
				const int p = off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				pair_tok[p] = (u16)t;
			}
		}
		consumer_sync();
		if constexpr (GOFF || GCP) {
			if (tid == 0) mbar_arrive(smem_addr(plr));
		} else if constexpr (GATHER) {
			if (MOE_XDIRV && tid == 0) mbar_arrive(smem_addr(plr));
			if constexpr (MOE_KREDV) {
				const int nz = (scal[3] - scal[5]) * 1024;
				const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
				float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
				for (int i = zb + tid; i < ze; i += 256) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			const int np_all = scal[3];
			const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
			const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
			int tile = 0;
			for (int pg = pb; pg < pe; pg += 4) {
				uint4 val[4][2];
				int tl[4], ri[4];
				bool wg[4];
#pragma unroll
				for (int r = 0; r < 4; ++r) {
					const int p = pg + r;
					tl[r] = 0; ri[r] = 0; wg[r] = false;
					if (p < pe) {
						while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
						tl[r] = tile; ri[r] = p - tiles[tile].y;
						wg[r] = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
						const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
						for (int h = 0; h < 2; ++h) {
							const int ch = tid + 256 * h;
							if (wg[r]) {
								const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
								u32 v[4];
#pragma unroll
								for (int e2 = 0; e2 < 4; ++e2) {
									const int qp = lc * 8 + e2 * 2;
									const int jj = qp >> 4, pp = qp & 15;
									const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
									v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
								}
								val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
							} else {
								val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
							}
						}
					}
				}
#pragma unroll
				for (int r = 0; r < 4; ++r) {
					if (pg + r < pe) {
#pragma unroll
						for (int h = 0; h < 2; ++h) {
							const int ch = tid + 256 * h;
							if (wg[r]) {
								const int c64 = ch >> 3, pc = ch & 7;
								u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
								uint4 vv = val[r][h];
								*reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
							} else {
								unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
								const int st = ch / (KST / 8), w = ch - st * (KST / 8);
								uint4 vv = val[r][h];
								*reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
							}
						}
					}
				}
			}
			consumer_sync();
		}
		if (tid == 0) mbar_arrive(smem_addr(rdy));
	}
	int ntiles = 0, n1 = 0, total = 0, tsplit = 0, psplit = 0;
	if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp == 8) { if (lane == 0) mbar_sleep(smem_addr(rtd), 0); __syncwarp();  } }
	if (warp < 8 || !EARLY) { ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5]; }
	int* head = CB;
	int* done2 = CB + 1;
	int* cnt1 = CB + 8;
	int* cnt2 = CB + 8192;
	if (warp >= 8) {
		if constexpr (SUEPPV) {
			if (warp == 8) {
				u32 em = 0;
				if (lane < M) {
					const int ev[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
					for (int j = 0; j < 8; ++j) {
						const int e = ev[j] - P.local_start;
						em |= (unsigned)e < 32u ? 1u << e : 0u;
					}
				}
				const u32 act = __reduce_or_sync(0xffffffffu, em);
				const int sitem = (int)blockIdx.x;
				if (sitem < NRB1 * __popc(act)) {
					const int tile = sitem / NRB1, rb = sitem - tile * NRB1;
					const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
					const int e = __ffs(own) - 1;
					const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);
					const int n = __popc(bme);
					const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));
					const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
					const u64 spol_w = policy_evict_first();
					const u64 spol_x = policy_evict_last();
					const u32 sstage0 = smem_addr(stages), sbars0 = smem_addr(bars);
					for (int st = 0; st < SUE; ++st) {
						const u32 full = sbars0 + st * 8;
						if (lane == 0) {
							int4* fi = reinterpret_cast<int4*>(&info[st]);
							fi[0] = make_int4(sitem, 1, tile, rb);
							fi[1] = make_int4(0, st, st == ST1 - 1, n);
							fi[2] = make_int4(p0, e, 0, MOES_S1EV ? (int)bme : 0);
#ifdef MOE_S5R
							mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);
							if constexpr (S5P) bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, spol_w);
							else bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#else
							mbar_arrive_tx(full, WB + SB + n * KST * 2);
							bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#endif
						}
						__syncwarp();
						if (r >= 0)
							bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
					}
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(smem_addr(eis));
			}
		}
		asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");
		if constexpr (MOES_S1EV) {  // (MOES_S1E, S1EW 1) warp 11: stage 1 of the first item from the early path's record
			if (warp == 11) {
				if (lane == 0) mbar_wait(smem_addr(rtd), 0);
				__syncwarp();
				if ((int)blockIdx.x < scal[1]) {
					if (lane == 0) mbar_wait(smem_addr(eis), 0);
					__syncwarp();
					const int4 r0 = reinterpret_cast<const int4*>(&info[0])[0], r1 = reinterpret_cast<const int4*>(&info[0])[1],
							   r2 = reinterpret_cast<const int4*>(&info[0])[2];
					const int e = r2.y, rb = r0.w, n = r1.w;
					const u32 bme = (u32)r2.w;
					{
						const int st = 1;
						const u32 full = smem_addr(bars) + 8 * st;
						if (lane == 0) {
							int4* fi = reinterpret_cast<int4*>(&info[st]);
							fi[0] = r0; fi[1] = make_int4(0, st, st == ST1 - 1, n); fi[2] = r2;
#ifdef MOE_S5R
							mbar_arrive_tx(full, WB + (S5P ? SB5 : SB) + n * KST * 2);
							if constexpr (S5P) bulk_g2s(smem_addr(stages) + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5, full, policy_evict_first());
							else bulk_g2s(smem_addr(stages) + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, policy_evict_first());
#else
							mbar_arrive_tx(full, WB + SB + n * KST * 2);
							bulk_g2s(smem_addr(stages) + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, policy_evict_first());
#endif
						}
						__syncwarp();
						if ((bme >> lane) & 1u)
							bulk_g2s(smem_addr(stages) + st * STAGE + WB + SB + __popc(bme & ((1u << lane) - 1u)) * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, policy_evict_last());
						__syncwarp();
					}
				}
			}
		}
		{
			constexpr int L9B = ((RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8)));
			if ((MOE_LATE9_CFG & L9B) && warp >= 9) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < (MOE_LATE9)) {} }
		}
		if constexpr (GCP) {
			if (warp >= 9) {
				constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
				static_assert(CAP >= 1, "MOE_GCP: no room for a gathered row in the ring's x regions");
				const int gt = tid - 288;
				if (lane == 0) mbar_sleep(smem_addr(plr), 0);
				__syncwarp();
				const int np_all = scal[3];
				const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;
				const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
				const int ntl_all = scal[0];
				int tile = 0;
				for (int q0 = pb; q0 < pe; q0 += CAP) {
					const int nr = min(CAP, pe - q0);
					for (int i = gt; i < nr * 512; i += 96) {
						const int r = i >> 9, ch = i & 511;
						const u32 dst = smem_addr(stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192 + ch * 16);
						const u16* src = P.x + (size_t)pair_tok[q0 + r] * 4096 + ch * 8;
						asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
					}
					asm volatile("cp.async.commit_group;" ::: "memory");
					asm volatile("cp.async.wait_group 0;" ::: "memory");
					group_sync(3, 96);
					for (int r = 0; r < nr; ++r) {
						const int p = q0 + r;
						while (tile + 1 < ntl_all && tiles[tile + 1].y <= p) ++tile;
						const int ri = p - tiles[tile].y;
						const bool wg = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
						const unsigned char* srow = stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
						for (int ch = gt; ch < 512; ch += 96) {
							if (wg) {
								if constexpr (RW == 8 && KW == 1 && NT == 8 && MW == 8) {  // (the user's v6: the inverse mapping)
									const uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
									const int c64 = ch >> 3, pc = ch & 7;
									u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
									u32* drow = reinterpret_cast<u32*>(dtile + ((size_t)c64 * T + ri) * 64);
									const u32 v[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
									for (int j = 0; j < 4; ++j) drow[(((4 * (pc & 1) + j) ^ (ri & 7)) * 4) + (pc >> 1)] = v[j];
								} else {
								const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri & 7);
								u32 v[4];
#pragma unroll
								for (int e2 = 0; e2 < 4; ++e2) {
									const int qp = lc * 8 + e2 * 2;
									const int jj = qp >> 4, pp = qp & 15;
									const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
									v[e2] = *reinterpret_cast<const u32*>(srow + k * 2);
								}
								u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
								*reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri) * 64 + pc * 8) = make_uint4(v[0], v[1], v[2], v[3]);
								}
							} else {
								unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tile * (16 / KW) * T + ri) * XP;
								const int st = ch / (KST / 8), w = ch - st * (KST / 8);
								uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
								*reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
							}
						}
					}
					group_sync(3, 96);
				}
				if constexpr (MOE_KREDV && (((MOE_WZ_KSXR) >> 4) & 1)) {
					const int nz = (scal[3] - scal[5]) * 1024;
					const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
					float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
					for (int i = zb + gt; i < ze; i += 96) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
					group_sync(3, 96);
				}
				asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				if (gt == 0) {
					 red_release_add(CB + 3, 1);
				}
			}
		}
		if (warp >= 10) {
			{
				const int et = tid - 320;
				int e2yp = 0;
				auto epi_stores = [&](const StageInfo& f, const float* stg, int t0, int nthr) {
					constexpr int SP = SEPIC ? SEPSP : RB + 4;
					const int ntl = (f.n + 7) >> 3;
							const int nn = f.n;
							if (f.phase == 1) {
								const float gsc = gsm[f.e] * (1.f);
								const float gke = -1.4426950408889634f * gsc;
								const float gs2 = gsc * gsc;
								auto swiglu2 = [&](int tok, int row) -> u32 {
									float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
									constexpr int K2A = (FSWC && KW == 1) ? 1 : 0;
#pragma unroll
									for (int k2 = K2A; k2 < KW; ++k2) {
										const float* r = stg + (k2 * T + tok) * SP + row;
										const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
										g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
									}
									if constexpr (FSWC) {
										float e0, e1, r0, r1;
										if constexpr (KW == 1) {
											const float* rr = stg + tok * SP + row;
											const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
											g0 = gv.x; g1 = gv.y; u0 = uv.x; u1 = uv.y;
										}
										asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
										asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
										asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
										asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
										return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
									}
									g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
									return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
								};
								if (HASWG && ntl >= WGMIN) {
									u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
									const int nr = nn;
									const int pc = t0 & 7, rst = nthr >> 3;
									int c64l = (t0 >> 3) / nr, tok = (t0 >> 3) - ((t0 >> 3) / nr) * nr;
									for (; c64l < RB / 128; tok += rst, c64l += tok >= nr ? 1 : 0, tok -= tok >= nr ? nr : 0) {
										const int lc = pc ^ (tok & 7);
										u32 h[4] = {0u, 0u, 0u, 0u};
										{
#pragma unroll
										for (int e2 = 0; e2 < 4; ++e2) {
											const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
											h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
										}
										}
										const int c64g = (RB / 128) * f.rb + c64l;
										*reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
									}
								} else {
									for (int o = t0; o < nn * (RB / 16); o += nthr) {
										const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
										u32 h[4];
#pragma unroll
										for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
										const int ig = (RB / 2) * f.rb + 8 * j8;
										*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
												(((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
									}
								}
							} else {
								const float gsc = gsm[32 + f.e] * (1.f);
								float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
				if constexpr (SSQ) {
								const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
								const int lim = nn * (RB / 4);
								for (int o0 = 0; o0 < lim; o0 += nthr) {
									const int o = o0 + t0;
									const bool live = o < lim;
									const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
									float sq = 0.f;
									if (live) {
										float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
										for (int k2 = 1; k2 < KW; ++k2) {
											const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
											v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
										}
										v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
										if (full_k) {
											v = bf_round4(v);
											st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
										} else {
											asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
																		 :: "l"(P.ypart + ((size_t)e2yp * MAXP + f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
										}
										if (full_k) {
											const float4 w = NT == 2 ? __ldg(reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4))
																							 : *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
											const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
											sq = a * a + b * b + c * c + d * d;
										}
									}
									if (full_k) {
#pragma unroll
										for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
										if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
									}
								}
				} else {
								const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
								if (full_k) {
									for (int o = t0; o < nn * (RB / 4); o += nthr) {
										const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
										float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
										for (int k2 = 1; k2 < KW; ++k2) {
											const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
											v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
										}
										v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
										st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
									}
								} else
								for (int o = t0; o < nn * (RB / 4); o += nthr) {
									const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
									float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
									for (int k2 = 1; k2 < KW; ++k2) {
										const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
										v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
									}
									v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
									if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
									else asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
																 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
								}
				}
							}
				};
				if constexpr (SEPIC) {
					if constexpr (EARLY && KSX > KS2) {
						if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
						__syncwarp();
						tsplit = scal[4];
					}
					if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NOEV) {
						e2yp = scal[11];
						const int r0 = __ldcg(P.ctr + PAR_WORD + 2 + 2 * (1 - e2yp)), r1 = __ldcg(P.ctr + PAR_WORD + 3 + 2 * (1 - e2yp));
						if (r1 > r0) {
							float4* z = reinterpret_cast<float4*>(P.ypart + ((size_t)(1 - e2yp) * MAXP + r0) * 4096);
							const int nz = (r1 - r0) * 1024;
							const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
							for (int i = zb + et; i < ze; i += 64) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
						}
					}
					unsigned char* sepi0 = NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384;
					for (int qe = 0;; ++qe) {
						const int b = qe % SEPN;
						const unsigned char* sb = sepi0 + b * SEPB;
						mbar_sleep_h<MOE_WPS_ESUS>(smem_addr(&aq_full[b]), (qe / SEPN) & 1);
						const StageInfo f = (*reinterpret_cast<const StageInfo*>(sb + SEPR));
						const int j = qe % NSIG;
						if (f.item >= 0) {
							epi_stores(f, reinterpret_cast<const float*>(sb), et, 64);
							__syncwarp();
							if (lane == 0) mbar_arrive(smem_addr(&aq_full[2 + b]));
							if (et == 0) {
								mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
								sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
							}
						} else if (et == 0) {
							mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
							sinfo[j] = make_int2(-1, 0);
						}
						__syncwarp();
						if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
						if (f.item < 0) break;
					}
					return;
				}
				int q_sig = 0;
				u32 tmc_ph = 0u;
				for (int qe = 0;; ++qe) {
					mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
					const int sl = aq_slot[qe % NS];
					const int j = q_sig % NSIG;
					if (sl >= 0) {
						const StageInfo f = info[sl];
						if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) {
							unsigned char* const wbuf = stages + NS * STAGE + (0);
							constexpr int SP = RB + 4;
							const float* const stg = reinterpret_cast<const float*>(stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0) + (IT2X && f.n <= 8 ? IT2XOFF : 0));
							auto wpa_g1 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
								const int nn = f.n, ntl = (nn + 7) >> 3;
								if constexpr (HKMV) {
									const float gsc = gsm[f.e] * (64.f);
									const float gke = -1.4426950408889634f * gsc;
									const float gs2 = gsc * gsc;
									auto sw2 = [&](const float* rr) -> u32 {
										const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
										const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
										float e0, e1, r0, r1;
										asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
										asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
										asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
										asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
										return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
									};
									if (HASWG && ntl >= WGMIN) {
										static_assert(RB / 128 == 2, "MOE_HELP_ED: two 64-k chunks per item");
										u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
										const int nr = nn;
										const int th = min(thi, nr);
										const int pc = et & 7, tk0 = tlo + (et >> 3);
										const int lc = pc ^ (tk0 & 7);
										const int rb0 = 16 * (lc >> 2) + ((2 * lc) & 7);
#pragma unroll 1
										for (int c64l = 0; c64l < 2; ++c64l) {
											const float* s = src + tk0 * SP + 128 * c64l + rb0;
											uint4* d = reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tk0) * 64 + pc * 8);
											for (int tok = tk0; tok < th; tok += 8, s += 8 * SP, d += 64) {
												u32 h[4] = {0u, 0u, 0u, 0u};
												{
#pragma unroll
													for (int e2 = 0; e2 < 4; ++e2) h[e2] = sw2(s + 32 * e2);
												}
												*d = make_uint4(h[0], h[1], h[2], h[3]);
											}
										}
									} else {
										static_assert(RB / 16 == 16, "MOE_HELP_ED: 16 groups of 8 intermediates per item row");
										const int te = min(thi, nn);
										const int j8 = et & 15, tk0 = tlo + (et >> 4);
										const int ig = (RB / 2) * f.rb + 8 * j8;
										const float* s = src + tk0 * SP + 16 * j8;
										unsigned char* d = reinterpret_cast<unsigned char*>(P.inter) + (((size_t)f.tile * (16 / KW) + ig / KST) * T + tk0) * XP + (ig % KST) * 2;
										for (int tok = tk0; tok < te; tok += 4, s += 4 * SP, d += 4 * XP) {
											u32 h[4];
#pragma unroll
											for (int q = 0; q < 4; ++q) h[q] = sw2(s + 2 * q);
											*reinterpret_cast<uint4*>(d) = make_uint4(h[0], h[1], h[2], h[3]);
										}
									}
									return;
								}
								const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f);
								const float gke = -1.4426950408889634f * gsc;
								const float gs2 = gsc * gsc;
								auto ld2 = [&](int tok, int row) -> u32 {
									const float* rr = src + tok * SP + row;
									const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
									const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
									float e0, e1, r0, r1;
									asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
									asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
									asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
									asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
									return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
								};
								if (HASWG && ntl >= WGMIN) {
									u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
									const int nr = nn;
									const int len = min(thi, nr) - tlo;
									const int pc = et & 7;
									for (int o = et; o < len * (RB / 16); o += 64) {
										const int rest = o >> 3, c64l = rest >= len ? 1 : 0, tok = tlo + rest - (c64l ? len : 0);
										const int lc = pc ^ (tok & 7);
										u32 h[4] = {0u, 0u, 0u, 0u};
										{
#pragma unroll
											for (int e2 = 0; e2 < 4; ++e2) {
												const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
												h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
											}
										}
										const int c64g = (RB / 128) * f.rb + c64l;
										*reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
									}
								} else {
									const int te = min(thi, nn);
									for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
										const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
										u32 h[4];
#pragma unroll
										for (int q = 0; q < 4; ++q) h[q] = ld2(tok, 16 * j8 + 2 * q);
										const int ig = (RB / 2) * f.rb + 8 * j8;
										*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
												(((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
									}
								}
							};
							auto wpa_g2 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
								const float gsc = gsm[32 + f.e] * (ITE ? 64.f : 1.f);
								const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
								float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
								const int te = min(thi, f.n);
								if constexpr (HKMV) {
									static_assert(RB / 4 == 64, "MOE_HELP_ED: one float4 column per epilogue thread");
									const float* s = src + tlo * SP + 4 * et;
									if (full_k) {
										u16* d = P.yh + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
										for (int tok = tlo; tok < te; ++tok, s += SP, d += 4096) {
											float4 v = *reinterpret_cast<const float4*>(s);
											v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
											const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
											asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(d), "r"(lo), "r"(hi) : "memory");
										}
									} else {
										float* yr = (P.ypart + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et);
										for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
											float4 v = *reinterpret_cast<const float4*>(s);
											v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
											asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
																		 :: "l"(yr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
										}
									}
									return;
								}
								if (full_k) {
									for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
										const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
										float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
										v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
										st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
									}
								} else
								for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
									const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
									float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
									v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
									asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
																 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
								}
							};
							int nn = f.n;
							const int nb = min(nn, (int)(MOE_F32T));
							const u32 bytes = (u32)(nb * (SP * 4));
							const u32 cb = smem_addr(wbuf + MOE_WPA_BUFB - 16);
							group_sync(MOE_WPA_EB, 64);
							constexpr bool itgc = false;
							[[maybe_unused]] float* gscr = reinterpret_cast<float*>(const_cast<u32*>(P.w2h)) + (size_t)blockIdx.x * (MOE_WPA_GSCR / 4);
							constexpr int eld = 0;
							if (et == eld && !itgc) {
								mbar_arrive_tx(cb, bytes);
								asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
														 :: "r"(smem_addr(wbuf)), "r"(smem_addr(stg)), "r"(bytes), "r"(cb) : "memory");
								if (MOE_TMGV && nn > nb) {
									for (int t0 = nb; t0 < nn; t0 += nb) {
										const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
										asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
																 :: "l"(gscr + (size_t)(t0 - nb) * SP), "r"(smem_addr(stg + t0 * SP)), "r"(cbytes) : "memory");
									}
									asm volatile("cp.async.bulk.commit_group;" ::: "memory");
									asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
								}
							}
							if constexpr (MOE_TMGV) {
								if (nn > nb) group_sync(MOE_WPA_EB, 64);
							} else {
							if (nn > nb) {
								if (f.phase == 1) wpa_g1(f, stg, nb, 1 << 20);
								else wpa_g2(f, stg, nb, 1 << 20);
							}
							}
							{
							mbar_wait(cb, tmc_ph);
							tmc_ph ^= 1u;
							}
							__syncwarp();
							if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
							else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
							const float* cpy = reinterpret_cast<const float*>(wbuf);
							{
							if (f.phase == 1) wpa_g1(f, cpy, 0, nb);
							else wpa_g2(f, cpy, 0, nb);
							}
							if constexpr (MOE_TMGV && !TMKB(0))
							if (nn > nb) {
								if (et == eld) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
								for (int t0 = nb; t0 < nn; t0 += nb) {
									const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
									group_sync(MOE_WPA_EB, 64);
									if (et == eld) {
										mbar_arrive_tx(cb, cbytes);
										asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
																 :: "r"(smem_addr(wbuf)), "l"(gscr + (size_t)(t0 - nb) * SP), "r"(cbytes), "r"(cb) : "memory");
									}
									MOE_TMGW(cb, tmc_ph);
									tmc_ph ^= 1u;
									const float* ck = cpy - (size_t)t0 * SP;
									if (f.phase == 1) wpa_g1(f, ck, t0, t0 + nb);
									else wpa_g2(f, ck, t0, t0 + nb);
								}
							}
						} else
						{
						epi_stores(f, reinterpret_cast<const float*>(stages + (sl) * STAGE), et, 64);
						__syncwarp();
						if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
						else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
						}
						if (et == 0) {
							mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
							sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
						}
					} else if (et == 0) {
						mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
						sinfo[j] = make_int2(-1, 0);
					}
					__syncwarp();
					if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
					++q_sig;
					if (sl < 0) break;
				}
			}
			return;
		}
	if (warp == 8) {
		const u64 pol_w = policy_evict_first();
		const u64 pol_x = policy_evict_last();
		const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
		int it = 0;
		int item = 0;
		bool gathered = false, routed = false;
		int gtile = -1;
		item = blockIdx.x;
		int early = 0;
		int nb_le = -1000;
		u32 nb_held = 0;
		if constexpr (EARLY && !GATHER && !HASWG && !SUEPV) {
			u32 em = 0;
			if (lane < M) {
				const int4 v0 = reinterpret_cast<const int4*>(P.ids)[lane * 2], v1 = reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];
				const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
				for (int j = 0; j < 8; ++j) {
					const int e = ev[j] - P.local_start;
					em |= (unsigned)e < 32u ? 1u << e : 0u;
				}
			}
			u32 mybm = 0;
			{
#pragma unroll
			for (int e = 0; e < 32; ++e) {
				const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
				if (lane == e) mybm = b;
			}
			}
			const int c = __popc(mybm), ntl = (c + T - 1) / T;
			int sc = c, stt = ntl;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, stt, d);
				if (lane >= d) { sc += a; stt += b; }
			}
			const int tot_t = __shfl_sync(0xffffffffu, stt, 31);
			const int ft_e = stt - ntl, off_e = sc - c;
			if (item < NRB1 * tot_t) {
				const int tile = item / NRB1, rb = item - tile * NRB1;
				const u32 own = __ballot_sync(0xffffffffu, ntl > 0 && ft_e <= tile && tile < ft_e + ntl);
				const int e = __ffs(own) - 1;
				const int c_e = __shfl_sync(0xffffffffu, c, e), ft = __shfl_sync(0xffffffffu, ft_e, e);
				const int p0 = __shfl_sync(0xffffffffu, off_e, e) + (tile - ft) * T;
				const u32 bme = __shfl_sync(0xffffffffu, mybm, e);
				const int kt = tile - ft, n = min(T, c_e - kt * T);
				const int r = (lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) - kt * T : -1;
				early = min(min(NS, ST1), MOE_EARLY_NS);
				const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)e * (8192 * 512));
				const unsigned char* essrc = P.s13 + (size_t)e * (8192 * SRG);
				for (int st = 0; st < early; ++st) {
					const u32 full = bars0 + st * 8;
					if (lane == 0) {
						int4* fi = reinterpret_cast<int4*>(&info[st]);
						fi[0] = make_int4(item, 1, tile, rb);
						fi[1] = make_int4(0, st, st == ST1 - 1, n);
						fi[2] = make_int4(p0, e, 0, 0);
#ifdef MOE_S5R
						mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);
#else
						mbar_arrive_tx(full, WB + SB + n * KST * 2);
#endif
					}
					__syncwarp();
					{
#ifdef MOE_S5R
						if (lane == 0) {
							if constexpr (S5P) bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, pol_w);
							else bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, pol_w);
						}
#else
						if (lane == 0) bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, pol_w);
#endif
					}
					if (r >= 0 && r < n)
						bulk_g2s(stage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, pol_x);
				}
			}
		}
		if constexpr (EARLY && !SUEPV) {
			__syncwarp();
			if (lane == 0) mbar_arrive(smem_addr(eis));
		}
		if constexpr (EARLY) {
			if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
			__syncwarp();
			ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5];
			if constexpr (SUEPV) early = item < n1 ? SUE + (MOES_S1EV ? 1 : 0) : 0;
			{
				CB = P.ctr + scal[14] * PAR_OFF;
				head = CB; done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
			}
		}
#define MOE_PD 0
		auto item_src = [&](int itm, const unsigned char*& w, const unsigned char*& sc, int& nrg, int& rbo, int& kc, int& ns) {
			int ph2, tl2, ks2, kss2;
			decode_item2(itm, ntiles, tsplit, NRB1, NRB2, KS2, KSX, ph2, tl2, rbo, ks2, kss2);
			if (ph2 == 1) { kc = 0; ns = ST1; }
			else { kc = ks2 * (16 / kss2); ns = 16 / (KW * kss2); }
			const int e2 = tiles[tl2].x;
			nrg = ph2 == 1 ? 512 : 256;
			w = reinterpret_cast<const unsigned char*>(ph2 == 1 ? P.w13 + (size_t)e2 * (8192 * 512) : P.w2 + (size_t)e2 * (4096 * 512));
			sc = ph2 == 1 ? P.s13 + (size_t)e2 * (8192 * 256) : P.s2 + (size_t)e2 * (4096 * 256);
		};
		auto prefetch_stage = [&](const unsigned char* w, const unsigned char* sc, int nrg, int rbo, int kc0) {
			for (int pc = lane; pc < KW * 2; pc += 32) {
				const int kw = pc >> 1;
				const size_t blk = (size_t)(kc0 + kw) * nrg + rbo * RGS;
				if (pc & 1) prefetch_l2(sc + blk * 256, RGS * 256);
				else prefetch_l2(w + blk * 2048, RGS * 2048);
			}
		};
		if constexpr (WARM) {
			if (item < total && early == 0) {
				int ph2, tl2, rb2, ks2, kss2;
				decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, ph2, tl2, rb2, ks2, kss2);
				if (lane == 0) {
					int4* fi = reinterpret_cast<int4*>(&info[0]);
					fi[0] = make_int4(-2, 1, tl2, 0);
					fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
					fi[2] = make_int4(0, 0, 0, 0);
					mbar_arrive(smem_addr(&bars[0]));
				}
				__syncwarp();
				it = 1;
			}
		}
#define MOE_PNEXT 0
		int pn_item = -1, pn_pack = 0;
		for (;;) {
			if (item >= total) {
				const int s = it % NS;
				const u32 ph = (it / NS) & 1;
				if constexpr (NBC) {
					if (it >= NS) nb_sync(MOE_WPN_NBID + s, (LEANC ? it - NS == nb_le : (nb_held >> s) & 1) ? 96 : 288);
				}
				if (lane == 0) {
					if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
					info[s].item = -1;
					mbar_arrive(smem_addr(&bars[s]));
				}
				break;
			}
			int next;
#define MOE_L2_CLAIM() asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
									 : "=r"(next) : "r"(lane), "l"(head) : "memory")
			if constexpr (!MOE_L2_CLDV) {
			if constexpr (KW == 2) {
				asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
										 : "=r"(next) : "r"(lane), "l"(head) : "memory");
			} else
			asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
									 : "=r"(next) : "r"(lane), "l"(head) : "memory");
			}
			int phase, tile, rb, ks, kss;
			int hh = 0;
			{
				decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, phase, tile, rb, ks, kss);
			}
			const int nst = phase == 1 ? ST1 : (HSPLP && hh ? 4 : (kss == MOE_KSXP ? 16 / (KW * MOE_KSXP) : 16 / (KW * KS2)));
			int ccl = MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
			if constexpr (MOE_L2_CLDV) { if (ccl <= 0) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
			const int4 tl = tiles[tile];
			const int e = tl.x, p0 = tl.y, n = tl.z;
			const int nrg_tot = phase == 1 ? 512 : 256;
			const bool f16t = F16R && HASWG && (F16MSV || (n + 7) / 8 >= WGMIN);
			const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(
					phase == 1 ? (f16t ? P.w13h : P.w13) + (size_t)e * (8192 * 512) : (f16t ? P.w2h : P.w2) + (size_t)e * (4096 * 512));
			const unsigned char* ssrc = phase == 1 ? P.s13 + (size_t)e * (8192 * SRG) : P.s2 + (size_t)e * (4096 * SRG);
			const int kc_item = phase == 1 ? 0 : ks * (kss == MOE_KSXP ? 16 / MOE_KSXP : 16 / KS2);
			const u16* xrow0 = nullptr;
			const u16* xrow1 = nullptr;
			bool nx_known = false;
			const unsigned char* nw = nullptr;
			const unsigned char* nsc = nullptr;
			int nnrg = 0, nrbo = 0, nkc = 0, nns = 0;
			u32 rmask = 0;
			const int pkw = lane >> 1;
			const bool pscl = lane & 1;
			const int crg = RGS, ckw = KW, crb = rb * RGS + (0);
			const unsigned char* csrc = pscl ? ssrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * SRG
																			 : wsrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * 2048;
			typename wpn_cond<LEANC, u32, size_t>::type cstep = (typename wpn_cond<LEANC, u32, size_t>::type)ckw * nrg_tot * (pscl ? SRG : 2048);
			u32 cdst = pscl ? WB + pkw * crg * SRG : pkw * crg * 2048;
			u32 cbytes = pscl ? crg * SRG : crg * 2048;
#undef LX0
#define LX0 (WSC ? 1 : 2)
			u32 ltx = 0;
			int lnl = 0;
			u32 lrdy = 0;
			if constexpr (LEANC) {
				const bool wgl = HASWG && (n + 7) / 8 >= WGMIN;
				lnl = LX0 + (wgl ? 4 : 1);
				ltx = WB + SB + (wgl ? 4 * ((n + 7) & ~7) * 128 : n * XP);
				if (LEAN3C) {
				} else if (lane >= LX0) {
					const int c = (lane - LX0) & 3;
					const unsigned char* xb = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
					if (wgl) {
						csrc = xb + ((size_t)(kc_item * 4 + c) * T) * 128;
						cstep = KW * 4 * T * 128; cdst = WB + SB + c * T * 128; cbytes = ((n + 7) & ~7) * 128;
					} else {
						csrc = xb + (size_t)(kc_item / KW) * T * XP;
						cstep = T * XP; cdst = WB + SB; cbytes = n * XP;
					}
				} else if constexpr (WSC) {
					const int nrx = phase == 1 ? 32 : 16;
					csrc = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc_item) * nrx + rb) * (WB + SB);
					cstep = KW * nrx * (WB + SB); cdst = 0; cbytes = WB + SB;
				}
			}
			const bool xdir = MOE_XDIRV && item == (int)blockIdx.x && phase == 1 && !(HASWG && (n + 7) / 8 >= WGMIN);
			if (xdir) {
				if (lane == 0) mbar_sleep(smem_addr(plr), 0);
				__syncwarp();
				if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
			}
			if constexpr (LEANC) lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
			int st_first = 0;
			if (MOE_FSTV && MOE_XDIRV && item == (int)blockIdx.x && phase == 1) {
				if (xdir) { st_first = NS; it += NS; csrc += NS * cstep; }
			}
			for (int st = st_first; st < nst; ++st, ++it) {
				if constexpr (MOE_L2_CLDV) { if (st >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
				u32 nb_was = 0;
				if constexpr (NBC && LEANC) {
					static_assert(!LEANC || (ST1 >= NS && 16 / (KW * MOE_KSXP) >= NS && 16 / (KW * KS2) >= NS), "LEAN: items of >= NS stages");
					nb_was = it - NS == nb_le;
					if (st == nst - 1) nb_le = it;
				} else
				{}
				if (it < early) {
					if constexpr (GATHER) {
						if (!gathered) {
							if (lane == 0) {
								while (ld_acquire(CB + 3) < (int)gridDim.x) {}
								asm volatile("fence.proxy.async.global;" ::: "memory");
							}
							__syncwarp();
							gathered = true;
						}
						const int se = it % NS;
						const u32 fulle = bars0 + se * 8, sbe = stage0 + se * STAGE;
						const unsigned char* xre = reinterpret_cast<const unsigned char*>(P.xs) + (size_t)tile * (16 / KW) * T * XP;
						if (HASWG && (n + 7) / 8 >= WGMIN) {
							if (lane < 4)
								bulk_g2s(sbe + WB + SB + lane * T * 128, xre + ((size_t)(st * KW * 4 + lane) * T) * 128, ((n + 7) & ~7) * 128, fulle, pol_x);
						} else if (lane == 0) {
							bulk_g2s(sbe + WB + SB, xre + (size_t)st * T * XP, n * XP, fulle, pol_x);
						}
					}
					csrc += cstep;
					continue;
				}
				const int s = it % NS;
				const u32 ph = (it / NS) & 1;
				unsigned char* sbase = stages + s * STAGE;
				const u32 full = bars0 + s * 8;
				const int kc0 = kc_item + st * (KW);
				if constexpr (LEAN3C) {
					const u32 lrest3 = ((1u << (nst - st)) - 1u) << kc0;
					if ((lrdy & lrest3) == lrest3) {
						const bool wgl = HASWG && (n + 7) / 8 >= WGMIN;
						const int nrx = phase == 1 ? 32 : 16;
						const unsigned char* wq = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc0) * nrx + rb) * (WB + SB);
						const u32 wqs = KW * nrx * (WB + SB);
						const unsigned char* xbq = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
						const unsigned char* xq = wgl ? xbq + ((size_t)(kc0 * 4) * T) * 128 : xbq + (size_t)(kc0 / KW) * T * XP;
						const u32 xqs = wgl ? KW * 4 * T * 128 : T * XP;
						const u32 xqb = wgl ? ((n + 7) & ~7) * 128 : n * XP;
						const u32 ltx3 = WB + SB + (wgl ? 4 * xqb : xqb);
						int sl = s, stl = st;
						u32 fl = full;
						u32 ph3 = ph;
						for (;;) {
							const int l4e = MOE_L2_CLDV && ccl < nst - 1 ? ccl : nst - 1;
							if ((MOE_WPN_L4V || NT >= 8) && stl >= NS && stl < l4e) {
								for (;;) {
									asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sl) : "memory");
									if (elect_one()) {
										mbar_arrive_tx(fl, ltx3);
										const u32 sd = stage0 + sl * STAGE;
										bulk_g2s(sd, wq, WB + SB, fl, pol_w);
										if (wgl) {
#pragma unroll
											for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
										} else {
											bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
										}
									}
									__syncwarp();
									wq += wqs; xq += xqs;
									++it; ++stl;
									if (++sl == NS) sl = 0;
									fl = bars0 + sl * 8;
									if (stl == l4e) break;
								}
								nb_was = 0;
								nb_le = it;
							}
							if constexpr (MOE_L2_CLDV) { if (stl >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
							{ if (it >= NS) nb_sync(MOE_WPN_NBID + sl, nb_was ? 96 : 288); }
							if (elect_one()) {
								if (stl == 0 || stl == nst - 1) {
									int4* fi = reinterpret_cast<int4*>(&info[sl]);
									fi[0] = make_int4(item, phase, tile, rb);
									fi[1] = make_int4(ks, stl, stl == nst - 1, n);
									fi[2] = make_int4(p0, e, hh, 0);
								}
								mbar_arrive_tx(fl, ltx3);
								const u32 sd = stage0 + sl * STAGE;
								bulk_g2s(sd, wq, WB + SB, fl, pol_w);
								if (wgl) {
#pragma unroll
									for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
								} else {
									bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
								}
							}
							__syncwarp();
							wq += wqs; xq += xqs;
							++it;
							if (++stl == nst) break;
							if (++sl == NS) { sl = 0; ph3 ^= 1; }
							fl = bars0 + sl * 8;
							nb_was = it - NS == nb_le;
							if (stl == nst - 1) nb_le = it;
						}
						st = nst - 1; --it;
						continue;
					}
				} else {}
				if constexpr (NBC) {
					if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
				}
				constexpr bool DVPW = RW == 8 && NT == 4;
				if constexpr (!NBC && DVPW) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
				if (lane == 0) {
					if constexpr (!NBC && !DVPW) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
					if (MOE_RT_WRELV && it == 0) mbar_sleep(smem_addr(eis), 0);
					{
					int4* fi = reinterpret_cast<int4*>(&info[s]);
					fi[0] = make_int4(item, phase, tile, rb);
					fi[1] = make_int4(ks, st, st == nst - 1, n);
					fi[2] = make_int4(p0, e, hh, 0);
					}
					const bool wgt = HASWG && (n + 7) / 8 >= WGMIN;
#ifdef MOE_S5R
					mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#else
					mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#endif
				}
				__syncwarp();
				if constexpr (WSC) {
					static_assert(!WSC || (WB == 32768 && (SB == 4096 || SB == 3072) && RGS == 16), "combined stage blocks: 16 row groups, one k chunk");
					if (lane == 0)
						bulk_g2s(stage0 + s * STAGE, (phase == 1 ? (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc13h : P.wc13) + ((size_t)(e * 16 + kc0) * 32 + rb) * (WB + SB)
																										 : (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc2h : P.wc2) + ((size_t)(e * 16 + kc0) * 16 + rb) * (WB + SB)), WB + SB, full, pol_w);
					if constexpr (LEANC) csrc += cstep;
				} else {
				if constexpr (WBLKC) {
#ifdef MOE_S5R
					if constexpr (S5P) {
						if (lane == 0)
							bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + kc0 / KW) * WBS5
																											 : P.wb2 + ((size_t)(e * NRB2 + rb) * ST2 + kc0 / KW) * WBS5), WB + SB5 + (st == 0 ? S5CR : 0), full, pol_w);
					} else
#endif
					if (lane == 0)
						bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + kc0 / KW) * (WB + SB)
																										 : P.wb2 + ((size_t)(e * NRB2 + rb) * ST2 + kc0 / KW) * (WB + SB)), WB + SB, full, pol_w);
				} else
#if defined(MOE_S5R)
				if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, (S5P && pscl) ? (u32)(SB5 + (st == 0 ? S5CR : 0)) : cbytes, full, pol_w);
#else
				if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
#endif
				csrc += cstep;
				}
				if (phase == 2) {
					u32 need = ((1u << (KW)) - 1u) << kc0;
					if ((rmask & need) != need) {
						const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
						rmask = __ballot_sync(0xffffffffu, ok);
						if constexpr (LEANC) lrdy = rmask;
						if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
					}
					if (lane == 0 && (rmask & need) != need) {
						for (int kw = 0; kw < (HSPLP && hh ? 4 : KW); ++kw)
							while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < MOE_WP32_DEPN) {}
						asm volatile("fence.proxy.async.global;" ::: "memory");
					}
					__syncwarp();
				}
				if (xdir) {
					if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
				} else
				if (phase == 2 || GATHER) {
					bool xdef = false;
					if (phase == 1 && !gathered) {
						if constexpr (DVPW) {
							while (!__all_sync(0xffffffffu, ld_acquire(CB + 3) >= (int)gridDim.x)) {}
							if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
							__syncwarp();
						} else {
						if (lane == 0) {
							while (ld_acquire(CB + 3) < (int)gridDim.x) {}
							asm volatile("fence.proxy.async.global;" ::: "memory");
						}
						__syncwarp();
						}
						gathered = true;
						if constexpr (LEANC) lrdy = 0xffffffffu;
					}
					const unsigned char* xreg = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) +
																			(size_t)tile * (16 / KW) * T * XP;
					if (xdef) {
					} else if (HASWG && (n + 7) / 8 >= WGMIN) {
						if (lane < 4)
							bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
											 ((n + 7) & ~7) * 128, full, pol_x);
					} else if (lane == 0) {
						bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);
					}
				} else {
					if (st == 0 || (early > 0 && it == early)) {
						if (!routed) {
							if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
							__syncwarp();
							routed = true;
						}
						if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
						if (lane + 32 < n) xrow1 = P.x + (size_t)pair_tok[p0 + lane + 32] * 4096;
					}
					if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
					if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);
				}
			}
			if constexpr (MOE_L2_CLDV) { if (ccl < (1 << 20)) MOE_L2_CLAIM(); }
			item = ((int)gridDim.x + __shfl_sync(0xffffffffu, next, 0));
		}
		return;
	}
	if (warp == 9) {
		if constexpr (EARLY && PARV) {
			if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
			__syncwarp();
			CB = P.ctr + scal[14] * PAR_OFF;
			done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
		}
		if constexpr (MOE_XRELV) {
			if (lane == 0) { mbar_sleep(smem_addr(rdy), 0); red_release_add(CB + 3, 1);
				if (MOE_RT_WRELV) mbar_arrive(smem_addr(eis));
			}
		}
		if constexpr (FT_PARV) {
			if (lane == 0) { if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]); }
			if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {
				if (lane == 1) { if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]); }
			}
		}
		if (lane == 0) {
			for (int q = 0;; ++q) {
				const int j = q % NSIG;
				mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]), (q / NSIG) & 1);
				const int2 si = sinfo[j];
				mbar_arrive(smem_addr(&sfree[j]));
				if (si.x < 0) break;
				red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), HSPLW && TILEDONE && si.x >= 2 ? (si.x == 3 ? 1 : 2) : 1);
			}
		}
		return;
	}
	return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");
	if constexpr (EARLY) mbar_wait(smem_addr(eis), 0);
	const int kw = warp % KW, rw = warp / KW;
	int q_item = 0, q_epi = 0;
	int q_em = 0;
	auto post_signal = [&](int phase, int tile, int rb) {
		const int j = q_item % NSIG;
		if (warp == 0 && lane == 0) {
			mbar_wait(smem_addr(&sfree[j]), ((q_item / NSIG) & 1) ^ 1);
			sinfo[j] = make_int2(phase, phase == 1 ? tile * 16 + rb * RB / 512 : tile);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(smem_addr(&epi[j]));
		++q_item;
	};
	const int g = lane >> 2, tig = lane & 3;
#define MOE_WOFF ((kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
#ifdef MOE_S5R
	u32 pin_s5 = 0u, pin_s5s = 0u;
	if constexpr (S5C) {
		asm volatile("mov.u32 %0, %1;" : "=r"(pin_s5) : "r"((u32)(WB + (kw * RW + rw) * 320 + lane * 8)));
		asm volatile("mov.u32 %0, %1;" : "=r"(pin_s5s) : "r"((u32)(WB + (kw * RW + rw) * 320 + 256 + (lane >> 1) * 4)));
	}
#define MOE_SOFF5 pin_s5
#define MOE_SOFF5S pin_s5s
#define MOE_COFF5 (WB + 2560 + rw * 64 + g * 8)
	u32 s5rot = 0u;
	if constexpr (S5C) asm volatile("mov.u32 %0, %1;" : "=r"(s5rot) : "r"((u32)lane << 3));
#define MOE_S5ROT(p) s5rot
#define MOE_S5BR(K) else if constexpr (S5C) stage_compute5<NT, (K)>(acc, wbase, sbase + MOE_SOFF5, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1, sbase + MOE_XOFF, XP);
#define MOE_S5DS(K) else if constexpr (MOE_DSKV(K) && S5C) stage_ds_c5<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sbase + MOE_SOFF5, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1, sbase + MOE_XOFF, XP, ds_cr);
#define MOE_S5WG(K) else if constexpr (HASWG && S5C) stage_compute_wg<NT, (K) - 100, S6, WGSPL, true>(acc, wbase, sbase + MOE_SOFF5, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1);
#else
#define MOE_S5BR(K)
#define MOE_S5DS(K)
#define MOE_S5WG(K)
#endif
	float acc[2][NT][4], acc2[2][NT][4];
#pragma unroll
	for (int a = 0; a < 2; ++a)
#pragma unroll
		for (int b = 0; b < NT; ++b)
#pragma unroll
			for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
	u32 hacc[2][NT][2];
#pragma unroll
	for (int a = 0; a < 2; ++a)
#pragma unroll
		for (int b = 0; b < NT; ++b) { hacc[a][b][0] = 0u; hacc[a][b][1] = 0u; }
	constexpr bool NW1G = SSQ && NT == 2 && KW == 2 && 2 * RPAD >= 16384 && !SEPIC;
	if constexpr ((SSQ && NT == 1) || NW1G) {
		float4* nw1s4 = reinterpret_cast<float4*>((stages + NS * STAGE));
		for (int i = tid; i < 1024; i += 256) nw1s4[i] = reinterpret_cast<const float4*>(P.nw1)[i];
	}
	int it = 0;
	bool w0eb = false;
	typename wpn_cond<((MOE_W0_HPK) & 4) != 0, u32, bool>::type w0hp = 0;
#define MOE_IL_M 2
#define MOE_IL_K 53248
#define ILK (ITX && !MOE_XB0V && NBC && !F16V && !CDZK && !W0QMK && !SEPIC && ((((MOE_IL_M) >> (MW / 8)) & 1) != 0))
#define ILB(b) ((((MOE_IL_K) >> (b)) & 1) != 0)
	if constexpr (ILK) {
		static_assert(!ILK || (KW == 1 && NT == 8 && AEPI && HASWG && WGMIN == 3 && !WGSPL && MOE_WPA_BUFB > 0 && ITE), "IL: the (8,8,1) MW 4 / 8 kernels");
#define IL_WOFF MOE_WOFF
#define IL_SOFF MOE_SOFF
#define IL_XOFF MOE_XOFF
		int s = 0, qm = 0;
		u32 ph = 0;
		StageInfo f;
		constexpr u32 il_t = 0;
		mbar_wait(smem_addr(&bars[0]), 0);
		f = info[0];
		int nst = (WARM && f.item == -2) ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
#define IL_STAGES(K)                                                                                      \
		DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr;                                                      \
		if constexpr ((K) < 100) ds_czero(ds_cr);                                                             \
		for (int st = 0; st < nst; ++st) {                                                                    \
			if (st > 0) {                               \
				nb_arrive(MOE_WPN_NBID + s, 288);                                                                 \
				if (++s == NS) { s = 0; ph ^= 1; }                                                                \
				mbar_wait(smem_addr(&bars[s]), ph);                                                               \
			}                                                                                                   \
			const unsigned char* sbase = stages + s * STAGE;                                                    \
			const unsigned char* wbase = sbase + IL_WOFF;                                                       \
			const unsigned char* sclb = sbase + IL_SOFF;                                                        \
			if constexpr ((K) >= 100) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
			else stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + IL_XOFF, XP, ds_cr); \
			__syncwarp();                                                                                       \
		}                                                                                                     \
		if constexpr ((K) < 100) ds_flush<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, ds_cr);
#define IL_ZERO(KN)     \
		_Pragma("unroll") for (int a = 0; a < 2; ++a)                                                         \
			_Pragma("unroll") for (int b = 0; b < (ILB(10) ? (KN) : NT); ++b)                                   \
				_Pragma("unroll") for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
#define IL_END(KN)                                                                                        \
		{                                                                                                     \
			constexpr int SP = RB + 4;                                                                          \
			float* stg = reinterpret_cast<float*>(stages + s * STAGE + ((KN) <= 2 ? ITXOFF : 0)) + (ILB(13) ? il_t : 0); \
			if constexpr ((KN) > 2) consumer_sync();                   \
			_Pragma("unroll") for (int b = 0; b < (KN); ++b)                                                    \
				_Pragma("unroll") for (int a = 0; a < 2; ++a)                                                     \
					_Pragma("unroll") for (int c = 0; c < 4; ++c)                                                   \
						stg[ILB(13) ? (b * 8 + (c & 1)) * SP + 16 * a + 8 * (c >> 1) : (kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c]; \
			asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                        \
			__syncwarp();                                                                                       \
			if (warp == 0 && lane == 0) aq_slot[qm] = s;                                                        \
			if (lane == 0) mbar_arrive(w0_sa<ILB(9)>(&aq_full[qm]));                                            \
			if constexpr (ILB(1)) qm = qm == NS - 1 ? 0 : qm + 1;                                               \
			else { if (++qm == NS) qm = 0; }                                                                    \
		}
#define IL_NST() (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)))
#define IL_SAME(KN) (ILB(6) ? (f.item >= 0 && (unsigned)(f.n - 8 * ((KN) - 1) - 1) < 8u) : (f.item >= 0 && ((f.n + 7) >> 3) == (KN)))
#define IL_NEXT()                                                                                         \
			if (++s == NS) { s = 0; ph ^= 1; }                                                                  \
			mbar_wait(smem_addr(&bars[s]), ph);                                                                 \
			f = info[s];
#define IL_PATH(K)                                                                                        \
		{                                                                                                     \
			constexpr int KN = (K) >= 100 ? (K) - 100 : (K);                                                    \
			constexpr bool LOOP = !((K) >= 100 && ILB(3)) && !ILB(11);                                          \
			if constexpr (ILB(2)) { IL_ZERO(KN) }                                                               \
			bool wm = warm;                                                                                     \
			for (;;) {                                                                                          \
				IL_STAGES(K)                                                                                      \
				if (wm) {                  \
					_Pragma("unroll") for (int a = 0; a < 2; ++a)                                                   \
						_Pragma("unroll") for (int b = 0; b < NT; ++b)                                                \
							_Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }  \
					__syncwarp();                                                                                   \
					IL_NEXT()                                                                                       \
				} else if constexpr (ILB(12)) {         \
					int sn = s + 1;                                                                                 \
					u32 phn = ph;                                                                                   \
					if (sn == NS) { sn = 0; phn ^= 1; }                                                             \
					StageInfo fn;                                                                                   \
					bool rd = true;                                                                                 \
					if constexpr (ILB(14)) rd = mbar_test(smem_addr(&bars[sn]), phn);                               \
					else mbar_wait(smem_addr(&bars[sn]), phn);                                                      \
					if (rd) fn = info[sn];                                                                          \
					IL_END(KN)                                                                                      \
					IL_ZERO(KN)                                                                                     \
					if constexpr (ILB(14)) { if (!rd) { mbar_wait(smem_addr(&bars[sn]), phn); fn = info[sn]; } }    \
					s = sn; ph = phn; f = fn;                                                                       \
				} else {                                                                                          \
					IL_END(KN)                                                                                      \
					if constexpr (ILB(8)) { IL_NEXT() IL_ZERO(KN) } else { IL_ZERO(KN) IL_NEXT() }                  \
				}                                                                                                 \
				wm = false;                                                                                       \
				if constexpr (!LOOP) break;                                                                       \
				else {                                                                                            \
					if constexpr (ILB(7) || ILB(15)) nst = IL_NST();                                                \
					if constexpr (ILB(16)) { if (f.item < 0) goto il_end; }                                         \
					const bool stay = IL_SAME(KN);                                                                  \
					if (ILB(4) ? !__builtin_expect(stay, 1) : !stay) break;                                         \
					if constexpr (!ILB(7) && !ILB(15)) nst = IL_NST();                                              \
				}                                                                                                 \
			}                                                                                                   \
		}
		if constexpr (ILB(16)) { if (f.item < 0 && !(WARM && f.item == -2)) goto il_end; }
		for (;;) {
			const bool warm = WARM && f.item == -2;
			if (!ILB(16) && f.item < 0 && !warm) {
				__syncwarp();
				if (warp == 0 && lane == 0) aq_slot[qm] = -1;
				if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
				break;
			}
			if (warm) nb_arrive(MOE_WPN_NBID + s, 288);
			const int ntl = (f.n + 7) >> 3;
			if constexpr (!ILB(15)) nst = warm ? 1 : IL_NST();
			if constexpr (ILB(5)) {
				switch (ntl) {
					case 1: IL_PATH(1) break;
					case 2: IL_PATH(2) break;
					case 3: IL_PATH(103) break;
					case 4: IL_PATH(104) break;
					case 5: IL_PATH(105) break;
					case 6: IL_PATH(106) break;
					case 7: IL_PATH(107) break;
					default: IL_PATH(108) break;
				}
			} else if (ntl >= WGMIN) {
				switch (ntl) {
					case 3: IL_PATH(103) break;
					case 4: IL_PATH(104) break;
					case 5: IL_PATH(105) break;
					case 6: IL_PATH(106) break;
					case 7: IL_PATH(107) break;
					default: IL_PATH(108) break;
				}
			} else {
				switch (ntl) {
					case 1: IL_PATH(1) break;
					default: IL_PATH(2) break;
				}
			}
		}
il_end:
		if constexpr (ILB(16)) {
			__syncwarp();
			if (warp == 0 && lane == 0) aq_slot[qm] = -1;
			if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
		}
#undef IL_STAGES
#undef IL_ZERO
#undef IL_END
#undef IL_NST
#undef IL_SAME
#undef IL_NEXT
#undef IL_PATH
#undef IL_WOFF
#undef IL_SOFF
#undef IL_XOFF
	} else
	for (;;) {
		int s, ntl;
		u32 ph;
		StageInfo f;
		{
		s = it % NS;
		ph = (it / NS) & 1;
		{
		mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
		}
		f = info[s];
		const bool warm = WARM && f.item == -2;
		if (f.item < 0 && !warm) {
			if constexpr (SEPIC) {
				const int b = q_epi % SEPN;
				unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEPB;
				mbar_wait(smem_addr(&aq_full[2 + b]), ((q_epi / SEPN) & 1) ^ 1);
				if (warp == 0 && lane == 0) ((reinterpret_cast<StageInfo*>(sb + SEPR)))->item = -1;
				__syncwarp();
				if (lane == 0) mbar_arrive(smem_addr(&aq_full[b]));
			} else
			{
				__syncwarp();
				if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = -1;
				if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
			}
			break;
		}
		if constexpr (NBC) { if (warm) nb_arrive(MOE_WPN_NBID + s, 288); }
		else {}
		ntl = (f.n + 7) >> 3;
#ifdef MOE_S5R
		u32 s5c0 = 0u, s5c1 = 0u;
		if constexpr (S5C) {
			const uint2 c5 = *reinterpret_cast<const uint2*>(stages + s * STAGE + MOE_COFF5);
			s5c0 = c5.x; s5c1 = c5.y;
		}
#endif
		const bool zpl = ZPV && g >= f.n - 8 * (ntl - 1);
		const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
#define MOE_WGXV false
#define MOE_BOT1V false
#define MOE_WGSNV true
#define MOE_WGSN_M 0x8888
#define MOE_WGSN_PRE 0
#define MOE_RUN_ITEM_WGS(K) \
		{ \
			const unsigned char* sbase = stages + s * STAGE; \
			uint4 qw[2][4]; \
			uint2 sv0 = make_uint2(0u, 0u), sv1 = make_uint2(0u, 0u); \
			u32 s6w0 = 0, s6w1 = 0, s6w2 = 0; \
			u32 R6[8]; \
			u32 A[16][2][4]; \
			wg_load<S6>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + MOE_WOFF, sbase + MOE_SOFF); \
			wgs_r6<S6>(R6, s6w0, s6w1, s6w2); \
			wgs_dec<(K) - 100, S6, 0, MOE_WGSN_PRE>(A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2); \
			for (int st = 0; st < nst; ++st) { \
 \
				wgs_body<NT, (K) - 100, S6, MOE_WGSN_M, MOE_WGSN_PRE>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, smem_addr(sbase + WB + SB), T); \
				if (st + 1 < nst) { \
					const int sp = s; \
					if (++s == NS) { s = 0; ph ^= 1; } \
 \
					mbar_wait(smem_addr(&bars[s]), ph); \
 \
					sbase = stages + s * STAGE; \
					wg_load<S6>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + MOE_WOFF, sbase + MOE_SOFF); \
					wgs_r6<S6>(R6, s6w0, s6w1, s6w2); \
					wgs_dec<(K) - 100, S6, 0, MOE_WGSN_PRE>(A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2); \
					wg_wait<0>(); \
					__syncwarp(); \
					if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sp, 288); \
					else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + sp])); \
				} else { \
					wg_wait<0>(); \
					__syncwarp(); \
				} \
				pin_acc<NT>(acc); \
 \
			} \
		}
#define MOE_DSKV(K) ((K) < 100 && ds_code(RW, KW, NT, (K), MW) != 0 && S6 && MOE_S6OV && !ZPV && !MOE_XB0V && !F16MSV)
#define MOE_RUN_ITEM(K) \
		if constexpr (CDZK && !((MOE_CGS_DZF) & (8 | 64))) cdz_zero<((K) >= 100 ? (K) - 100 : (K)), NT>(acc); \
		if constexpr (NT == 1 || ((K) == 1 && MOE_BOT1V)) { MOE_RUN_ITEM_BOT(K) } \
		else if constexpr ((K) >= 100 && MOE_WGSNV && HASWG && MW >= MOE_WGS_MW && NT <= MOE_WGSN_NT && !F16V && !MOE_NOC && !MOE_XB0V) { MOE_RUN_ITEM_WGS(K) } \
		else if constexpr ((K) >= 100 && MOE_WGXV && !MOE_NOC && !MOE_XB0V) { \
			item_compute_wg<NT, (K) - 100, S6, NS, STAGE, WB + SB>(acc, stages, bars, s, ph, nst, MOE_WOFF, MOE_SOFF, T, lane); \
		} else if constexpr ((K) >= 100 && F16V && WGPU > 1 && !S6 && !MOE_NOC && !MOE_XB0V) { \
			if (nst % WGPU == 0) { \
				item_compute_wgh<NT, (K) - 100, WGPU, NS, STAGE, WB + SB>(hacc, stages, bars, s, ph, nst, MOE_WOFF, MOE_SOFF, T, lane); \
			} else { MOE_RUN_ITEM_TOP(K) } \
		} else { MOE_RUN_ITEM_TOP(K) }
#define MOE_RUN_ITEM_BOT(K) \
		DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
		static_assert(!(MOE_DSKV(K) && ds_def(ds_code(RW, KW, NT, (K), MW)) != 0), "MOE_DS DEF: not with MOE_BOT1"); \
		for (int st = 0;;) { \
 \
 \
			const unsigned char* sbase = stages + s * STAGE; \
			const unsigned char* wbase = sbase + MOE_WOFF; \
			const unsigned char* sclb = sbase + MOE_SOFF; \
			if constexpr (MOE_NOC) { \
			} else if constexpr ((K) >= 100) { \
				if constexpr (HASWG && F16V) stage_compute_wgh<NT, (K) - 100, S6>(hacc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
				MOE_S5WG(K) \
				else if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
			} else { \
				if constexpr (F16MSV) stage_compute_h<NT, (K), S6, ZPV && !MOE_XB0V>(hacc, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
				MOE_S5DS(K) \
				else if constexpr (MOE_DSKV(K)) stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP, ds_cr); \
				MOE_S5BR(K) \
				else stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
			} \
			__syncwarp(); \
 \
 \
			if (++st == nst) break; \
			if constexpr (NBC) nb_arrive(MOE_WPN_NBID + s, 288); \
			else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
			if (++s == NS) { s = 0; ph ^= 1; } \
 \
			mbar_wait(smem_addr(&bars[s]), ph); \
 \
		}
#define MOE_RUN_ITEM_TOP(K) \
		DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr; \
		if constexpr (MOE_DSKV(K) && ds_def(ds_code(RW, KW, NT, (K), MW)) != 0) ds_czero(ds_cr); \
		for (int st = 0; st < nst; ++st) { \
			if (st > 0) { \
 \
				if constexpr (NBC) nb_arrive(MOE_WPN_NBID + s, 288); \
				else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s])); \
				if (++s == NS) { s = 0; ph ^= 1; } \
 \
				mbar_wait(smem_addr(&bars[s]), ph); \
 \
			} \
 \
 \
			const unsigned char* sbase = stages + s * STAGE; \
			const unsigned char* wbase = sbase + MOE_WOFF; \
			const unsigned char* sclb = sbase + MOE_SOFF; \
			if constexpr (MOE_NOC) { \
			} else if constexpr ((K) >= 100) { \
				if constexpr (HASWG && F16V) stage_compute_wgh<NT, (K) - 100, S6>(hacc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
				MOE_S5WG(K) \
				else if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
			} else { \
				if constexpr (F16MSV) stage_compute_h<NT, (K), S6, ZPV && !MOE_XB0V>(hacc, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
				MOE_S5DS(K) \
				else if constexpr (MOE_DSKV(K)) stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP, ds_cr); \
				MOE_S5BR(K) \
				else stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
			} \
			__syncwarp(); \
 \
 \
		} \
		if constexpr (MOE_DSKV(K)) ds_flush<ds_code(RW, KW, NT, (K), MW), NT, ((K) >= 1 && (K) <= 4) ? (K) : 1>(acc, acc2, ds_cr);
#define CDZ_CASE(K) if constexpr (CDZK && ((MOE_CGS_DZF) & 64) && !((MOE_CGS_DZF) & 8)) cdz_zero<((K) >= 100 ? (K) - 100 : (K)), NT>(acc);
		{ if (!warm) W0EBT(); }
		if (HASWG && ntl >= WGMIN) {
			if constexpr (HASWG) {
				switch (ntl) {
					case 2:  break;
					case 3:
						if constexpr (WGMIN <= 3) { CDZ_CASE(103) MOE_RUN_ITEM(103) } break;
					case 4: if constexpr (WGMIN <= 4) { CDZ_CASE(104) MOE_RUN_ITEM(104) } break;
					case 5: if constexpr (NT >= 5) { CDZ_CASE(105) MOE_RUN_ITEM(105) } break;
					case 6: if constexpr (NT >= 6) { CDZ_CASE(106) MOE_RUN_ITEM(106) } break;
					case 7: if constexpr (NT >= 7) { CDZ_CASE(107) MOE_RUN_ITEM(107) } break;
					default: if constexpr (NT >= 8) { CDZ_CASE(108) MOE_RUN_ITEM(108) } break;
				}
			}
		} else {
#define MOE_DEAD_ABOVE(K) \
			if constexpr ((K) < NT && CDZK) { \
				if constexpr ((MOE_CGS_DZF) & 4) cdz_undef<((K) < NT ? (K) : 0), NT>(acc); \
				_Pragma("unroll") for (int a = 0; a < 2; ++a) \
					_Pragma("unroll") for (int b = K; b < NT; ++b) \
						_Pragma("unroll") for (int c = 0; c < 4; ++c) acc2[a][b][c] = 0.f; \
			} else if constexpr ((K) < NT) { \
				_Pragma("unroll") for (int a = 0; a < 2; ++a) \
					_Pragma("unroll") for (int b = K; b < NT; ++b) \
						_Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; } \
			}
			switch (ntl) {
				case 1: CDZ_CASE(1) MOE_RUN_ITEM(1) MOE_DEAD_ABOVE(1) break;
				case 2: if constexpr (NT >= 2) { CDZ_CASE(2) MOE_RUN_ITEM(2) MOE_DEAD_ABOVE(2) } break;
				case 3:  break;
				default:  break;
			}
#undef CDZ_CASE
#undef MOE_DEAD_ABOVE
		}
#undef MOE_RUN_ITEM
#undef MOE_RUN_ITEM_BOT
#undef MOE_RUN_ITEM_TOP
#undef MOE_RUN_ITEM_WGS
#undef MOE_DSKV
		it += nst;
		if (!warm) {   }
		if constexpr (S6 && MOE_S6OV && !ITE && !W0SEK && !W0SXK) {
			{
#pragma unroll
				for (int a = 0; a < 2; ++a)
#pragma unroll
					for (int b = 0; b < NT; ++b)
#pragma unroll
						for (int c = 0; c < 4; ++c) acc[a][b][c] *= 64.f;
			}
		}
		if (warm) {
			#pragma unroll
			for (int a = 0; a < 2; ++a)
#pragma unroll
				for (int b = 0; b < NT; ++b)
#pragma unroll
					for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
			__syncwarp();
			continue;
		}
		}
		if constexpr (SEPIC) {
			const int b = q_epi % SEPN;
			unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEPB;
			if constexpr (W0ETK) {
				const u32 wb = w0_sa<W0SA(1)>(&aq_full[2 + b]);
				const u32 wp = ((q_epi / SEPN) & 1) ^ 1;
				bool fr = (mbar_try(wb, wp));
				{
					__syncwarp();
					if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&bars[NS + s]));
				}
				if (!fr) mbar_wait(wb, wp);
			} else {
			__syncwarp();
			if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&bars[NS + s]));
			mbar_wait(w0_sa<W0SA(1)>(&aq_full[2 + b]), ((q_epi / SEPN) & 1) ^ 1);
			}
			W0HPT();
			{
				float* stg = reinterpret_cast<float*>(sb);
#pragma unroll
				for (int a = 0; a < 2; ++a)
#pragma unroll
					for (int b2 = 0; b2 < NT; ++b2)
						if (b2 == 0 || b2 < ntl)
#pragma unroll
						for (int c = 0; c < 4; ++c)
							stg[(kw * T + b2 * 8 + 2 * tig + (c & 1)) * SEPSP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = (acc[a][b2][c]);
			}
			if (warp == (MOE_W0_RW) && lane == 0) {
				if constexpr (MOE_W0_RAV) {
					const u32 ra = (u32)__cvta_generic_to_shared(sb + SEPR);
					const int4* fp = reinterpret_cast<const int4*>(&f);
					asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[0].x), "r"(fp[0].y), "r"(fp[0].z), "r"(fp[0].w) : "memory");
					asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[1].x), "r"(fp[1].y), "r"(fp[1].z), "r"(fp[1].w) : "memory");
					asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[2].x), "r"(fp[2].y), "r"(fp[2].z), "r"(fp[2].w) : "memory");
				} else *reinterpret_cast<StageInfo*>(sb + SEPR) = f;
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&aq_full[b]));
			++q_epi;
#pragma unroll
			for (int a = 0; a < 2; ++a)
#pragma unroll
				for (int b2 = 0; b2 < NT; ++b2)
#pragma unroll
					for (int c = 0; c < 4; ++c) acc[a][b2][c] = 0.f;
			continue;
		}
		{
		{
			constexpr int SP = RB + 4;
			static_assert(MOE_XB0V || KW * T * SP * 4 <= STAGE, "epilogue staging must fit in one stage slot");
			const bool itxs = ITX && ntl <= 2;
			const bool it2xs = IT2X && ntl == 1;
			float* stg = reinterpret_cast<float*>(stages + (MOE_XB0V ? 0 : (W0CSSK ? NS - 1 : s)) * STAGE + (itxs ? ITXOFF : 0) + (it2xs ? IT2XOFF : 0));
			{ if (MOE_IT_XSBV || (IT2K && MOE_IT2_XSBV) || !(itxs || it2xs)) consumer_sync(); }
			if constexpr ((ITX && (MOE_IT_XSF_M & 1)) || (IT2X && (MOE_IT_XSF_M & 2))) {
				constexpr int XG = ITX ? 2 : 1;
#pragma unroll
				for (int b = 0; b < XG; ++b)
					if (b < ntl)
#pragma unroll
					for (int a = 0; a < 2; ++a)
#pragma unroll
						for (int c = 0; c < 4; ++c)
							stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
				if (!(itxs || it2xs)) {
#pragma unroll
					for (int b = XG; b < NT; ++b)
						if (b < ntl)
#pragma unroll
						for (int a = 0; a < 2; ++a)
#pragma unroll
							for (int c = 0; c < 4; ++c)
								stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
				}
			} else
			#pragma unroll
			for (int a = 0; a < 2; ++a)
#pragma unroll
				for (int b = 0; b < NT; ++b)
					if (NT == 1 || b < ntl)
#pragma unroll
					for (int c = 0; c < 4; ++c)
						stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
			if constexpr (AEPI) {
				W0HPT();
				if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V && !(ITK && MOE_IT_BFV) && !(IT2K && MOE_IT2_BFV)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
				__syncwarp();
				if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
				if (lane == 0) mbar_arrive(w0_sa<W0SA(4)>(&aq_full[(q_epi % NS)]));
				++q_epi;
			} else {
			consumer_sync();
			const int nn = f.n;
			if (f.phase == 1) {
				const float gsc = gsm[f.e];
				auto swiglu2 = [&](int tok, int row) -> u32 {
					float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
					for (int k2 = 0; k2 < KW; ++k2) {
						const float* r = stg + (k2 * T + tok) * SP + row;
						const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
						g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
					}
					g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
					return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
				};
				{
					for (int o = tid; o < nn * (RB / 16); o += 256) {
						const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
						u32 h[4];
#pragma unroll
						for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
						const int ig = (RB / 2) * f.rb + 8 * j8;
						*reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
								(((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
					}
				}
			} else {
				const float gsc = gsm[32 + f.e];
				float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
{
				const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
				const int lim = nn * (RB / 4);
				for (int o0 = 0; o0 < lim; o0 += 256) {
					const int o = o0 + tid;
					const bool live = o < lim;
					const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
					float sq = 0.f;
					if (live) {
						float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
						for (int k2 = 1; k2 < KW; ++k2) {
							const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
							v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
						}
						v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
						if (full_k) {
							v = bf_round4(v);
							st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
						} else {
							*reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
						}
						if (full_k) {
							const float4 w = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : (P.nw1)) + f.rb * RB + 4 * r4);
							const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
							sq = a * a + b * b + c * c + d * d;
						}
					}
					if (full_k) {
#pragma unroll
						for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
						if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
					}
				}
}
			}
			}
		}
		if constexpr (!AEPI) {
		__syncwarp();
		if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
		}
		}
		if constexpr (!AEPI) post_signal(f.phase, f.tile, f.rb);
		#pragma unroll
		for (int a = 0; a < 2; ++a)
#pragma unroll
			for (int b = 0; b < NT; ++b)
#pragma unroll
				for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
	}
	{
	float* rbuf = reinterpret_cast<float*>(stages + (AEPI ? (((NS - 1) * STAGE)) + (KW * T * (RB + 4) * 4 + 127) / 128 * 128 : 0));
	static_assert(MOE_XB0V || !AEPI || (KW * T * (RB + 4) * 4 + 127) / 128 * 128 + 256 <= STAGE, "combine scratch past the staging bytes");
#define DLMT ((RW == 8 && NT == 4 && MW == 1) || (RW == 4 && NT <= 2))
	if constexpr (!DLMT) MOE_GDC_LAUNCH();
	auto token_fast = [&](int t) -> bool {
		bool fast = true;
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const int e = lid[t * 8 + sl];
			if (e >= 0) {
				const u32 word = bm[e * MW + (t >> 5)];
				const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				const int tl = ftile[e] + pr / T;
				fast = fast && (tl >= tsplit ? MOE_KSXM : KS2) == 1;
			}
		}
		return fast;
	};
	constexpr bool DYN = !SSQ;
	auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {
		if constexpr (!DYN) { prev = prev < 0 ? static_first : prev + static_step; return prev; }
		if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
		consumer_sync();
		const int v = scal[8];
		consumer_sync();
		return v;
	};
#define MOE_END_RO_MW 1
#define MOE_END_ROV (KW == 1 && !SSQ && DYN && KS2 == 1 && MW <= MOE_END_RO_MW)
#define MOE_E2_SPLFV (KSX > KS2)
	int tprev = -1;
	if constexpr (!(SSQ && MOE_E2_SPLFV)) {
	float4 w4s[4];
#pragma unroll
	for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
	int* cbl = CB;
	int* const cnt2l = cbl + 8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
	int ci = (claim(MOE_CBL + 4, blockIdx.x, gridDim.x, tprev));
	if (DLMT && ci >= M) MOE_GDC_LAUNCH();
	for (int epar = 0; ci < M; epar ^= 1) {
		const int t = ci;
		int plist[8];
		float wl[8];
		(void)plist; (void)wl;
		int np, pl = 0, tlq = -1;
		float wq = 0.f;
		{
			const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
			const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
			np = __popc(vm);
			int pv = 0, tv = -1;
			float wv = 0.f;
			if (e >= 0) {
				const u32 word = bm[e * MW + (t >> 5)];
				const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				pv = off[e] + pr;
				wv = P.topk_w[t * 8 + lane];
				tv = ftile[e] + pr / T;
			}
			const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
			pl = __shfl_sync(0xffffffffu, pv, src);
			wq = __shfl_sync(0xffffffffu, wv, src);
			tlq = __shfl_sync(0xffffffffu, tv, src);
			if (lane >= np) tlq = -1;
		}
		if (TILEDONE && !MOE_END_ROV && warp == 0 && tlq >= 0) {
			const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
			while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
			(void)ld_acquire(&MOE_CNT2L[tlq]);
		}
		if constexpr (TILEDONE && !MOE_END_ROV) consumer_sync();
		int enxt = M;
		if (!SSQ && DYN && !MOE_END_ROV && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
		float accv[16];
		#pragma unroll
		for (int k = 0; k < 16; ++k) accv[k] = 0.f;
		if constexpr (MOE_END_ROV) {
#define MOE_END_ROK 0
			static_assert(!MOE_END_ROV || (KW == 1 && KS2 == 1), "MOE_END_RO: one-k-warp full-k configs");
			u32 left = (1u << np) - 1u;
			int rnd = 0;
			if (np == 0 && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
			int lnr = lane;
			const int* pap = MOE_CNT2L;
			const u32 mbit = 1u << lnr;
			const int want0 = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
			int tidr = tid;
			for (;;) {
				if (warp == 0) {
					const bool mine = (((left >> lnr) & 1u) != 0u);
					const int want = ((MOE_END_ROK) & 8) ? want0 : NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
					const int* pa = (&MOE_CNT2L[tlq]);
					u32 rm;
					do {
						rm = __ballot_sync(0xffffffffu, mine && ld_relaxed(pa) >= want);
					} while (rm == 0u && (((MOE_CGS_ROK) & 512) == 0 || left != 0u));
					if ((((rm >> lnr) & 1u) != 0u)) (void)ld_acquire(pa);
					if (lane == 0) scal[15] = (int)rm;
				}
				consumer_sync();
				u32 rmask = (u32)scal[15];
				left &= ~rmask;
				if (DLMT && left == 0u) MOE_GDC_LAUNCH();
				if (left == 0u && (((MOE_CGS_ROK) & 512) == 0 || rmask != 0u) && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
				u32 mq = rmask;
				while (mq != 0u) {
					int qv[2];
					qv[0] = __ffs(mq) - 1;
					mq &= mq - 1u;
					qv[1] = mq != 0u ? __ffs(mq) - 1 : -1;
					if (mq != 0u) mq &= mq - 1u;
					float v[2][16];
					float ss[2];
#pragma unroll
					for (int gq = 0; gq < 2; ++gq) {
						ss[gq] = 0.f;
						const bool live = qv[gq] >= 0;
						const int p = __shfl_sync(0xffffffffu, pl, live ? qv[gq] : 0);
						const int kp = p >= MOE_PSPL ? MOE_KSXM : KS2;
#pragma unroll
						for (int k = 0; k < 4; ++k) {
							const int n = (tidr + 256 * k) * 4;
							float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
							if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
							for (int k2 = 0; k2 < (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1); ++k2)
								if (live && kp > 1 && k2 < kp) {
									const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
									y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
								}
							const float4 w = ((MOE_CGS_ROK) & 2) ? *reinterpret_cast<const float4*>(P.nw1 + n) : w4s[k];
							v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
							ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
												v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
						}
					}
					{
#pragma unroll
						for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
							for (int gq = 0; gq < 2; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
					}
					if (lane == 0)
#pragma unroll
						for (int gq = 0; gq < 2; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
					consumer_sync();
#pragma unroll
					for (int gq = 0; gq < 2; ++gq) {
						if (qv[gq] >= 0) {
							float tot = 0.f;
							{
#pragma unroll
								for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
							}
							const float gw = __shfl_sync(0xffffffffu, wq, qv[gq]);
							float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
							for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
						}
					}
					++rnd;
				}
				{ if (left == 0u) break; }
			}
		} else
		{
		constexpr int CG = 2;
		int rnd = 0;
		for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
			float v[CG][16];
			float ss[CG];
			int tidn = tid;
#pragma unroll
			for (int gq = 0; gq < CG; ++gq) {
				ss[gq] = 0.f;
				const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
				const bool live = q0 + gq < np;
				const int kp = p >= MOE_PSPL ? MOE_KSXM : KS2;
#pragma unroll
				for (int k = 0; k < 4; ++k) {
					const int n = (tidn + 256 * k) * 4;
					float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
					if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
					for (int k2 = 0; k2 < (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1); ++k2)
						if (live && kp > 1 && k2 < kp) {
							const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
							y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
						}
					const float4 w = w4s[k];
					v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
					ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
										v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
				}
			}
			{
#pragma unroll
			for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
				for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
			}
			if (lane == 0)
#pragma unroll
				for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
			consumer_sync();
#pragma unroll
			for (int gq = 0; gq < CG; ++gq) {
				if (q0 + gq < np) {
					float tot = 0.f;
					{
#pragma unroll
					for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
					}
					const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
					float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
					for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
				}
			}
		}
		}
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			const int n = (tid + 256 * k) * 4;
			const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
			const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
			*reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
		}
		{
			if (tid == 0) scal[12 + epar] = enxt;
			consumer_sync();
			ci = scal[12 + epar];
		}
	}
	}
	if constexpr (SSQ) {
	int uprev = -1;
	if (DLMT && (int)blockIdx.x >= M * 4) MOE_GDC_LAUNCH();
	for (int u = claim(CB + 5, blockIdx.x, gridDim.x, uprev); u < M * 4; u = claim(CB + 5, blockIdx.x, gridDim.x, uprev)) {
		const int t = u >> 2, c = u & 3;
		int pp[8];
		float ww[8];
		int tl_l = -1;
		{
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const int e = lid[t * 8 + sl];
			pp[sl] = -1;
			ww[sl] = 0.f;
			if (e >= 0) {
				const u32 word = bm[e * MW + (t >> 5)];
				const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				const int tls = ftile[e] + pr / T;
				if (tls < tsplit) {
					pp[sl] = off[e] + pr;
					ww[sl] = P.topk_w[t * 8 + sl];
				}
				if (lane == sl) tl_l = tls;
			}
		}
		}
			int ns = 0, spl_p = 0;
			float spl_w = 0.f;
			float4 wf[4];
			{
				const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
				int pv = 0, ok = 0;
				float wv = 0.f;
				if (e >= 0) {
					const u32 word = bm[e * MW + (t >> 5)];
					const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
				if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = tiles[ftile[e] + pr / T].w + pr % T; wv = P.topk_w[t * 8 + lane]; }
				}
				const u32 vm = __ballot_sync(0xffffffffu, ok);
				ns = __popc(vm);
				const int src = lane < ns ? (int)__fns(vm, 0, lane + 1) : 0;
				spl_p = __shfl_sync(0xffffffffu, pv, src);
				spl_w = __shfl_sync(0xffffffffu, wv, src);
#pragma unroll
				for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : P.nw1) + k * 1024 + tid * 4);  // (the user's v5b NHP: bs8 from the NW1S copy)
			}
		if (TILEDONE && warp == 0 && tl_l >= 0) {
			const int want = NRB2 * (tl_l >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
			while (ld_relaxed(&cnt2[tl_l]) < want) {}
			MOE_ACQ_CLOSE4(&cnt2[tl_l]);
		}
		consumer_sync();
		if constexpr (DLMT) MOE_GDC_LAUNCH();
		const int n = c * 1024 + tid * 4;
		float4 ya[4], yb[4];
		{
			const int sp0 = __shfl_sync(0xffffffffu, spl_p, 0), sp1 = __shfl_sync(0xffffffffu, spl_p, 1);
#pragma unroll
			for (int k = 0; k < 4; ++k) {
				ya[k] = ns > 0 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp0 * 4096 + k * 1024 + tid * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
				yb[k] = ns > 1 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp1 * 4096 + k * 1024 + tid * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
			}
		}
		uint2 yv[8];
		float sv[8], sv2[8];
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			yv[sl] = make_uint2(0u, 0u);
			sv[sl] = 0.f;
			sv2[sl] = 0.f;
			if (pp[sl] >= 0) {
				yv[sl] = __ldcg(reinterpret_cast<const uint2*>(P.yh + (size_t)pp[sl] * 4096 + n));
				sv[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + lane);
				sv2[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + 32 + lane);
			}
		}
		const float4 w = c == 0 ? wf[0] : (c == 1 ? wf[1] : (c == 2 ? wf[2] : wf[3]));
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) sv[sl] += sv2[sl];
#pragma unroll
		for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
			for (int sl = 0; sl < 8; ++sl) sv[sl] += __shfl_xor_sync(0xffffffffu, sv[sl], s2);
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		float rr[8];
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			float q;
			asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(sv[sl] * (1.f / 4096.f) + 1e-8f));
			rr[sl] = pp[sl] >= 0 ? q * ww[sl] : 0.f;
		}
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const float r = rr[sl];
			a.x += r * (u2f(yv[sl].x << 16) * w.x); a.y += r * (u2f(yv[sl].x & 0xFFFF0000u) * w.y);
			a.z += r * (u2f(yv[sl].y << 16) * w.z); a.w += r * (u2f(yv[sl].y & 0xFFFF0000u) * w.w);
		}
		{
			if (ns > 0) {
				static_assert(1024 + 8 * 256 * 16 <= STAGE, "MOE_E2_SPLF scratch in ring slot 0");
				float* rb2 = reinterpret_cast<float*>(stages);
				float4* yb4 = reinterpret_cast<float4*>(stages + 1024);
				{
					float ssa = 0.f, ssb = 0.f;
					float4 yca = ya[0], ycb = yb[0];
#pragma unroll
					for (int k = 0; k < 4; ++k) {
						const float4 y = bf_round4p(ya[k]), z = bf_round4p(yb[k]);
						if (k == c) { yca = y; ycb = z; }
						const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
						ssa += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
						const float b0 = z.x * wf[k].x, b1 = z.y * wf[k].y, b2 = z.z * wf[k].z, b3 = z.w * wf[k].w;
						ssb += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
					}
					yb4[tid] = yca;
					yb4[256 + tid] = ycb;
#pragma unroll
					for (int s2 = 16; s2 > 0; s2 >>= 1) { ssa += __shfl_xor_sync(0xffffffffu, ssa, s2); ssb += __shfl_xor_sync(0xffffffffu, ssb, s2); }
					if (lane == 0) { rb2[warp] = ssa; rb2[8 + warp] = ssb; }
				}
#pragma unroll 1
				for (int q = 2; q < ns; ++q) {
					const int p = __shfl_sync(0xffffffffu, spl_p, q);
					float4 yk[4];
#pragma unroll
					for (int k = 0; k < 4; ++k) yk[k] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + k * 1024 + tid * 4));
					float ssp = 0.f;
					float4 yc = yk[0];
#pragma unroll
					for (int k = 0; k < 4; ++k) {
						const float4 y = bf_round4p(yk[k]);
						if (k == c) yc = y;
						const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
						ssp += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
					}
					yb4[q * 256 + tid] = yc;
#pragma unroll
					for (int s2 = 16; s2 > 0; s2 >>= 1) ssp += __shfl_xor_sync(0xffffffffu, ssp, s2);
					if (lane == 0) rb2[q * 8 + warp] = ssp;
				}
				consumer_sync();
#pragma unroll 1
				for (int q = 0; q < ns; ++q) {
					float tot = 0.f;
#pragma unroll
					for (int w2 = 0; w2 < 8; ++w2) tot += rb2[q * 8 + w2];
					const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * __shfl_sync(0xffffffffu, spl_w, q);
					const float4 y = yb4[q * 256 + tid];
					a.x += r * (y.x * w.x); a.y += r * (y.y * w.y); a.z += r * (y.z * w.z); a.w += r * (y.w * w.w);
				}
			}
		}
		const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);
		const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
		*reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
	}
	}
	}
}
struct Params1T {
	const u16* x; const int* ids; const float* topk_w;
	const float* gs13; const float* gs2; const float* nw1;
	const unsigned char* wa; const unsigned char* wb;
	u16* out; int* ctr; float* ss; unsigned long long* ib;
	int local_start;
	int* trc;
	const int* ef;
	const unsigned char* uL; const unsigned char* uC; const unsigned char* ut; float* uo; unsigned long long* yx;
	int utb; u32 ub4;
	const u16* gx;
};
#define MX_SPIN_NS 20000u
#define MOE1T_FDLY 500
#define MOE1T_THREADS 384
#define MOE1T_FW 2
#define HWAIT(b, p) mbar_sleep_h<200>(b, p)
#define REL1V true
#define T2V false
template <int A> DEVI u32 spair(u32 w) {
	u32 x;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | ((A + 1) << 8) | A));
	return x * c_s16 + 0x77007700u;
}
DEVI void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
	asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DEVI uint4 ld_relaxed_2x64(const unsigned long long* p) {
	unsigned long long a, b;
	asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
	return make_uint4((u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32));
}
DEVI unsigned long long ld_relaxed_u64(const unsigned long long* p) {
	unsigned long long v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed_s32(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI void red_add_u64(unsigned long long* p, unsigned long long v) {
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DEVI void red_add_s32(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI u32 bfmax3(u32 m, u32 a, u32 b) { u32 d; asm("{ .reg .b32 t; max.bf16x2 t, %1, %2; max.bf16x2 %0, %3, t; }" : "=r"(d) : "r"(a), "r"(b), "r"(m)); return d; }
DEVI u32 bfmin3(u32 m, u32 a, u32 b) { u32 d; asm("{ .reg .b32 t; min.bf16x2 t, %1, %2; min.bf16x2 %0, %3, t; }" : "=r"(d) : "r"(a), "r"(b), "r"(m)); return d; }
DEVI u32 bf2maxabs(u32 m, u32 a, u32 b) {
	u32 d;
	asm("{ .reg .b32 t, u; and.b32 t, %2, 0x7FFF7FFF; and.b32 u, %3, 0x7FFF7FFF; max.bf16x2 t, t, u; max.bf16x2 %0, %1, t; }"
			: "=r"(d) : "r"(m), "r"(a), "r"(b));
	return d;
}
template <bool S6, bool T2>
DEVI void stage_two(float (&c0)[4], float (&c1)[4], const unsigned char* wp, const unsigned char* sp, const u32 (&xb)[64],
										u32 barB = 0, u32 parB = 0) {
	uint4 qw[8];
#pragma unroll
	for (int i = 0; i < 8; ++i) {
		{
			qw[i] = *reinterpret_cast<const uint4*>(wp + i * 512);
		}
	}
	uint4 sv;
	u32 R6[8];
	{
		sv = *reinterpret_cast<const uint4*>(sp);
	}
#pragma unroll
	for (int i = 0; i < 8; ++i) {
		u32 R;
		{
			const u32 sw = (i >> 1) == 0 ? sv.x : (i >> 1) == 1 ? sv.y : (i >> 1) == 2 ? sv.z : sv.w;
			R = (i & 1) ? spair<2>(sw) : spair<0>(sw);
		}
		u32 a0, a1, a2, a3;
		dequant_o(qw[i].x, R, a0, a1, a2, a3);
		mma16816(c0, a0, a1, a2, a3, xb[8 * i], xb[8 * i + 1]);
		dequant_o(qw[i].y, R, a0, a1, a2, a3);
		mma16816(c1, a0, a1, a2, a3, xb[8 * i + 2], xb[8 * i + 3]);
		dequant_o(qw[i].z, R, a0, a1, a2, a3);
		mma16816(c0, a0, a1, a2, a3, xb[8 * i + 4], xb[8 * i + 5]);
		dequant_o(qw[i].w, R, a0, a1, a2, a3);
		mma16816(c1, a0, a1, a2, a3, xb[8 * i + 6], xb[8 * i + 7]);
	}
}
#define MX3_SLAG 0
#define MX3_W9S 0
#define MX3_PRED 1
#define MX3_LATE 0
DEVI u32 mx3_prmt(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
DEVI u32 mx3_hib(u32 c, u32 b4) { return ((c & 0x07070707u) + b4) | ((c << 4) & 0x80808080u); }
DEVI float mx3_dec(u32 t, u32 bq) {
	const u32 hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
	const u32 dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
	return __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
DEVI float mx3_bl(u32 w) { return __uint_as_float(w << 16); }
DEVI float mx3_bh(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
DEVI void mx3_mma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
							 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __noinline__ void mx3_unp_tail(const unsigned long long* yx, float* uf, u32 b4, unsigned char* smem, u32 ep, int tid,
																					int ne) {
	const int warp = tid >> 5, lane = tid & 31, blk = blockIdx.x;
	const int kg = blk >> 3, ng = blk & 7;
	u32* yb = reinterpret_cast<u32*>(smem + 4096);
	float* corr = reinterpret_cast<float*>(smem + 4096 + 512);
	const unsigned char* us = smem + 176128;
	const float* cq = reinterpret_cast<const float*>(smem + 384);
	if (tid < 128) corr[tid] = 0.f;
#if MX3_PRED
	const int t = lane & 3;
	u32 af[16][4];
	mbar_wait(smem_addr(smem + 30 * 8), 0);
	{
		const unsigned char* Lw = us + warp * 4096 + lane * 16;
		const unsigned char* Cw = us + 32768 + warp * 2048 + lane * 8;
#pragma unroll
		for (int c = 0; c < 8; ++c) {
			const uint4 lw = *reinterpret_cast<const uint4*>(Lw + c * 512);
			const uint2 cw = *reinterpret_cast<const uint2*>(Cw + c * 256);
			const u32 lws[4] = {lw.x, lw.y, lw.z, lw.w};
			const u32 cws[2] = {cw.x, cw.y};
#pragma unroll
			for (int s2 = 0; s2 < 2; ++s2) {
				const u32 ha = mx3_hib(cws[s2] & 0x0F0F0F0Fu, b4), hb = mx3_hib((cws[s2] >> 4) & 0x0F0F0F0Fu, b4);
				const u32 la = lws[2 * s2], lb = lws[2 * s2 + 1];
				const int s = 2 * c + s2;
				af[s][0] = mx3_prmt(la, ha, 0x5140); af[s][1] = mx3_prmt(la, ha, 0x7362);
				af[s][2] = mx3_prmt(lb, hb, 0x5140); af[s][3] = mx3_prmt(lb, hb, 0x7362);
			}
		}
	}
#endif
	asm volatile("bar.sync 12, 288;" ::: "memory");
	if (tid < 128) {
		const unsigned long long* src = yx + 128 * kg + tid;
		unsigned long long w[8];
		u32 pend = (1u << ne) - 1u;
		while (pend != 0u) {
#pragma unroll
			for (int q = 0; q < 8; ++q) if ((pend >> q) & 1u) w[q] = ld_relaxed_u64(src + (size_t)q * 2048);
#pragma unroll
			for (int q = 0; q < 8; ++q) if (((pend >> q) & 1u) && (u32)(w[q] >> 32) == ep) pend &= ~(1u << q);
		}
		float a = 0.f, b = 0.f;
#pragma unroll
		for (int q = 0; q < 8; ++q)
			if (q < ne) { const float c = cq[q]; a += c * mx3_bl((u32)w[q]); b += c * mx3_bh((u32)w[q]); }
		yb[tid] = (u32)f2bf(a) | ((u32)f2bf(b) << 16);
	}
	asm volatile("bar.sync 13, 256;" ::: "memory");
	float acc[4][4];
#pragma unroll
	for (int a = 0; a < 4; ++a) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
#if MX3_PRED
#pragma unroll
	for (int s = 0; s < 16; ++s) mx3_mma(acc[s & 3], af[s][0], af[s][1], af[s][2], af[s][3], yb[8 * s + t], yb[8 * s + t + 4]);
#else
	mbar_wait(smem_addr(smem + 30 * 8), 0);
	const int t = lane & 3;
	const unsigned char* Lw = us + warp * 4096 + lane * 16;
	const unsigned char* Cw = us + 32768 + warp * 2048 + lane * 8;
#pragma unroll
	for (int c = 0; c < 8; ++c) {
		const uint4 lw = *reinterpret_cast<const uint4*>(Lw + c * 512);
		const uint2 cw = *reinterpret_cast<const uint2*>(Cw + c * 256);
		const u32 lws[4] = {lw.x, lw.y, lw.z, lw.w};
		const u32 cws[2] = {cw.x, cw.y};
#pragma unroll
		for (int s2 = 0; s2 < 2; ++s2) {
			const u32 ha = mx3_hib(cws[s2] & 0x0F0F0F0Fu, b4), hb = mx3_hib((cws[s2] >> 4) & 0x0F0F0F0Fu, b4);
			const u32 la = lws[2 * s2], lb = lws[2 * s2 + 1];
			const int s = 2 * c + s2;
			mx3_mma(acc[s & 3], mx3_prmt(la, ha, 0x5140), mx3_prmt(la, ha, 0x7362), mx3_prmt(lb, hb, 0x5140), mx3_prmt(lb, hb, 0x7362),
							yb[8 * s + t], yb[8 * s + t + 4]);
		}
	}
#endif
#pragma unroll
	for (int k = 0; k < 4; k += 2) acc[0][k] = (acc[0][k] + acc[1][k]) + (acc[2][k] + acc[3][k]);
	const int2* tb = reinterpret_cast<const int2*>(us + 49152);
	const int cnt = tb[0].x;
	for (int i = 1 + tid; i <= cnt; i += 256) {
		const int2 en = tb[i];
		const float xv = __uint_as_float(((u32)reinterpret_cast<const u16*>(yb)[en.x & 0xFFFF]) << 16);
		atomicAdd(corr + (en.x >> 16), -xv * mx3_dec((u32)en.y, b4 & 0xFFu) + xv * __uint_as_float((u32)en.y << 16));
	}
	asm volatile("bar.sync 13, 256;" ::: "memory");
	const int par = 0;
	if (t == 0) {
		const int r = 16 * warp + (lane >> 2);
		float* fa = uf + 1024 * par + 128 * ng + r;
		asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(fa), "f"(acc[0][0] + corr[r]) : "memory");
		asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(fa + 8), "f"(acc[0][2] + corr[r + 8]) : "memory");
	}
}
__device__ __noinline__ void dlb_rf_prep(unsigned char* xres, const unsigned char* gb, unsigned char* smem, int warp, int lane) {
	uint4* xq = reinterpret_cast<uint4*>(xres + 1024 * warp + 16 * lane);
	const uint4* gq = reinterpret_cast<const uint4*>(gb + 1024 * warp + 16 * lane);
	float ss = 0.f;
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		const uint4 v = xq[32 * h], g = gq[32 * h];
		const u32 xv[4] = {v.x, v.y, v.z, v.w}, gv[4] = {g.x, g.y, g.z, g.w};
		u32 o[4];
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			const float p0 = __uint_as_float(xv[j] << 16), p1 = __uint_as_float(xv[j] & 0xFFFF0000u);
			ss = fmaf(p0, p0, fmaf(p1, p1, ss));
			const float y0 = p0 * (1.f + __uint_as_float(gv[j] << 16)), y1 = p1 * (1.f + __uint_as_float(gv[j] & 0xFFFF0000u));
			asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(o[j]) : "f"(y1), "f"(y0));
		}
		xq[32 * h] = make_uint4(o[0], o[1], o[2], o[3]);
	}
#pragma unroll
	for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, d);
	if (lane == 0) reinterpret_cast<float*>(smem + 2560)[warp] = ss;
	__syncwarp();
}
template <int NS, bool S6>
__device__ __forceinline__ void moe1t_body(const Params1T& P) {
	constexpr int STAGE = 36864, WB = 32768;
	constexpr int SLN = 16;
	constexpr bool T2 = T2V;
	constexpr int SB = SLN * 256;
	constexpr float DQF = 256.f;
	extern __shared__ __align__(128) unsigned char smem[];
	u64* bars = reinterpret_cast<u64*>(smem);
	volatile int* scal = reinterpret_cast<volatile int*>(smem + 256);
	volatile u32* hmxs = reinterpret_cast<volatile u32*>(smem + 320);
	float* part = reinterpret_cast<float*>(smem + 512);
	float* yv = reinterpret_cast<float*>(smem + 3072);
	constexpr bool REL1 = REL1V;
	unsigned char* xres = smem + 4096;
	unsigned char* ibuf = smem + 12288;
	unsigned char* stages = smem + 28672;
#define BAR(i) smem_addr(&bars[i])
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	if (tid == 256) {
		for (int s = 0; s < NS; ++s) { mbar_init(BAR(s), 1); mbar_init(BAR(8 + s), (1)); }
		mbar_init(BAR(16), 1);
		{
			for (int s = 0; s < NS; ++s) mbar_init(BAR(17 + s), 8);
		}
		for (int s = 0; s < 2; ++s) { mbar_init(BAR(25 + s), MOE1T_FW); mbar_init(BAR(27 + s), 8); }
		mbar_init(BAR(29), 1);
		mbar_init(BAR(30), 1);
		scal[2] = 0;
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	int mx_e0 = -1;
	if (warp == 8 && P.ef != nullptr) {
		__syncwarp();
		int ok = 0;
		if (lane == 0) {
			const int c = ld_relaxed_s32(P.ctr) / (int)gridDim.x;
			const u32 t0 = gtimer();
			int f = ld_acquire(P.ef);
			while (f != c + 1 && (u32)(gtimer() - t0) < MX_SPIN_NS) f = ld_acquire(P.ef);
			ok = f == c + 1;
		}
		ok = __shfl_sync(0xffffffffu, ok, 0);
		if (ok) {
			const int e = (lane < 8 ? ld_relaxed_s32(P.ids + lane) : -1) - P.local_start;
			const u32 m = __ballot_sync(0xffffffffu, lane < 8 && (unsigned)e < 32u);
			if (m) {
				mx_e0 = __shfl_sync(0xffffffffu, e, __ffs(m) - 1);
				const u64 pol = policy_evict_first();
				const unsigned char* src = P.wa + ((size_t)mx_e0 * 512 + 4 * blockIdx.x) * STAGE;
#pragma unroll 1
				for (int k = 0; k < 4; ++k) {
					if (elect_one()) {
						mbar_arrive_tx(BAR(k), STAGE);
						bulk_g2s(smem_addr(stages + k * STAGE), src + (size_t)k * STAGE, STAGE, BAR(k), pol);
					}
					__syncwarp();
				}
			}
		}
	}
	if (warp == 8 && P.gx != nullptr) {
		__syncwarp();
		if (elect_one()) {
			mbar_arrive_tx(BAR(16), 16384);
			bulk_g2s(smem_addr(ibuf), P.gx, 8192, BAR(16), policy_evict_last());
		}
		__syncwarp();
	}
	MOE_GDC_WAIT();
	const int4 v0 = reinterpret_cast<const int4*>(P.ids)[0], v1 = reinterpret_cast<const int4*>(P.ids)[1];
	__syncthreads();
	u64 elist = 0;
	u32 slist = 0;
	int ne = 0;
	{
		const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const int e = ev[j] - P.local_start;
			if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }
		}
	}
	const int blk = blockIdx.x;
	if (warp == 8) {
		{
			const u64 pol = policy_evict_first();
			if (elect_one()) {
				if (P.gx == nullptr) mbar_arrive_tx(BAR(16), 8192);
				bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
			}
			__syncwarp();
			int it = 0;
			if (mx_e0 >= 0 && (ne == 0 || (int)(elist & 31) != mx_e0)) __trap();
			for (int ph = 0; ph < 2; ++ph)
				for (int q = 0; q < ne; ++q) {
					if (ph == 0 && q == 0 && mx_e0 >= 0) { it += 4; continue; }
					const int e = (int)((elist >> (5 * q)) & 31);
					const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
					constexpr size_t BST = STAGE;
#pragma unroll 1
					for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
						const int s = it % NS;
						if (it >= NS) asm volatile("bar.sync %0, 64;" :: "r"(4 + NS + s) : "memory");
						if (elect_one()) {
							{
								mbar_arrive_tx(BAR(s), STAGE);
								bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * BST, STAGE, BAR(s), pol);
							}
						}
						__syncwarp();
					}
				}
			if (P.uL != nullptr && !MX3_W9S && !MX3_LATE) {
				const int sl = it - 1 - MX3_SLAG;
				if (sl >= 0) mbar_wait(BAR(sl % NS), (sl / NS) & 1);
				if (elect_one()) {
					mbar_arrive_tx(BAR(30), 49152u + (u32)P.utb);
					bulk_g2s(smem_addr(smem + 176128), P.uL + (size_t)blk * 32768, 32768, BAR(30), pol);
					bulk_g2s(smem_addr(smem + 176128 + 32768), P.uC + (size_t)blk * 16384, 16384, BAR(30), pol);
					bulk_g2s(smem_addr(smem + 176128 + 49152), P.ut + (size_t)blk * P.utb, (u32)P.utb, BAR(30), pol);
				}
				__syncwarp();
			}
			return;
		}
		if (lane == 0) {
			const u64 pol = policy_evict_first();
			mbar_arrive_tx(BAR(16), 8192);
			bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
			int it = 0;
			for (int ph = 0; ph < 2; ++ph)
				for (int q = 0; q < ne; ++q) {
					const int e = (int)((elist >> (5 * q)) & 31);
					const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
					constexpr size_t BST = STAGE;
#pragma unroll 1
					for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
						const int s = it % NS;
						mbar_sleep(BAR(8 + s), ((it / NS) & 1) ^ 1);
						{
							mbar_arrive_tx(BAR(s), STAGE);
							bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, STAGE, BAR(s), pol);
						}
					}
				}
		}
		return;
	}
	if (warp < 8) {
		const int g = lane >> 2, tig = lane & 3;
		if (warp == 0) {
			warm_consts();
			WARM_P(P.x); WARM_P(P.ids); WARM_P(P.topk_w); WARM_P(P.gs13); WARM_P(P.gs2); WARM_P(P.nw1); WARM_P(P.wa);
			WARM_P(P.wb); WARM_P(P.out); WARM_P(P.ctr); WARM_P(P.ss); WARM_P(P.ib); WARM_P(P.local_start); WARM_P(P.trc);
		}
		u32 xb[64];
		const int na = 4 * ne, nt = 6 * ne;
		constexpr int IT0 = -1;
#pragma unroll
		for (int m = 0; m < 64; ++m) xb[m] = 0u;
#pragma unroll 1
		for (int it = IT0; it < nt; ++it) {
			const bool dry = IT0 < 0 && it < 0;
			if (it == 0) {
				mbar_wait(BAR(16), 0);
				if (P.gx != nullptr) dlb_rf_prep(xres, ibuf, smem, warp, lane);
				const unsigned char* xp = xres + (512 * warp + 128 * tig) * 2;
#pragma unroll
				for (int m = 0; m < 16; ++m) {
					const uint4 v = *reinterpret_cast<const uint4*>(xp + 16 * m);
					xb[4 * m] = v.x; xb[4 * m + 1] = v.y; xb[4 * m + 2] = v.z; xb[4 * m + 3] = v.w;
				}
			}
			else if (it >= na && ((it - na) & 1) == 0) {
				const int qb = (it - na) >> 1;
				mbar_wait(BAR(25 + (qb & 1)), (qb >> 1) & 1);
				const unsigned char* ip = ibuf + (qb & 1) * 8192 + (warp * 4 + tig) * 256;
				if (P.local_start != -77777)
#pragma unroll
				for (int m = 0; m < 16; ++m) {
					const uint4 v = *reinterpret_cast<const uint4*>(ip + 16 * (m ^ tig));
					xb[4 * m] = v.x; xb[4 * m + 1] = v.y; xb[4 * m + 2] = v.z; xb[4 * m + 3] = v.w;
				}
				__syncwarp();
				if (lane == 0) mbar_arrive(BAR(27 + (qb & 1)));
			}
			const int s = dry ? 0 : it % NS;
			const bool lastst = T2 && it == nt - 1;
			if (!dry) mbar_wait((BAR(s)), ((it / NS) & 1));
			float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
			const unsigned char* sb = stages + s * STAGE;
			stage_two<S6, false>(c0, c1, sb + warp * 4096 + lane * 16, sb + WB + warp * 32 * SLN + lane * SLN, xb);
			__syncwarp();
			if (dry) {
				if (c0[0] == 1.2345e-37f && c1[2] == 1.2345e-37f) part[warp] = c0[1];
				continue;
			}
			const int sl = s;
			if (tig == 0) {
				float* pp = part + (sl * 8 + warp) * 16;
				pp[g] = c0[0] + c1[0];
				pp[g + 8] = c0[2] + c1[2];
			}
			__syncwarp();
			asm volatile("bar.arrive %0, 288;" :: "r"(4 + sl) : "memory");
		}
		if (P.uL != nullptr) mx3_unp_tail(P.yx, P.uo, P.ub4, smem, (u32)scal[0], tid, ne);
		return;
	}
	if (warp == 10 || (MOE1T_FW == 2 && warp == 11)) {
		constexpr int NWL = 32 / MOE1T_FW;
		const int mb = (warp - 10) * NWL;
		const bool tw = warp == 10;
		asm volatile("bar.sync 2, %0;" :: "n"(32 + 32 * MOE1T_FW) : "memory");
		const u32 ep = (u32)scal[0];
		int rounds = 0;
		for (int q = 0; q < ne; ++q) {
			const int* const hcq = reinterpret_cast<const int*>(P.ss + 1536) + (((ep & 1u) ^ 1u) * 8 + q) * 32;
			while (scal[2] <= q) __nanosleep(64);
			HWAIT(BAR(27 + (q & 1)), ((q >> 1) & 1) ^ 1);
			const unsigned long long* src = P.ib + (size_t)q * 2048;
			unsigned char* dst = ibuf + (q & 1) * 8192;
			u32 pend = ((1u << NWL) - 1u);
			if (warp == 10) { while (ld_relaxed_s32(hcq) < (int)gridDim.x) {} }
			asm volatile("bar.sync 14, 64;" ::: "memory");
			{
				const unsigned char* lb = reinterpret_cast<const unsigned char*>(src) + 512 * mb + 16 * lane;
				unsigned char* sbk[4];
#pragma unroll
				for (int k = 0; k < 4; ++k) sbk[k] = dst + 256 * mb + 16 * ((lane >> 1) ^ k) + 8 * (lane & 1);
#define FLEAN_DST(m) (sbk[(m) & 3] + 256 * (m))
				u32 hmx = 0;
				uint4 v[NWL];
				while (__any_sync(0xFFFFFFFFu, pend != 0)) {
#pragma unroll
					for (int m = 0; m < NWL; ++m) if ((pend >> m) & 1u) v[m] = ld_relaxed_2x64(reinterpret_cast<const unsigned long long*>(lb + 512 * m));
#pragma unroll
					for (int mr = 0; mr < NWL; ++mr) {
						const int m = NWL - 1 - mr;
						if (((pend >> m) & 1u) && v[m].y == ep && v[m].w == ep) {
							pend &= ~(1u << m);
							*reinterpret_cast<uint2*>(FLEAN_DST(m)) = make_uint2(v[m].x, v[m].z);
						}
					}
					++rounds;
				}
				{
					u32 xmx = 0xFF80FF80u, xmn = 0x7F807F80u;
#pragma unroll
					for (int m = 0; m < NWL; ++m) { xmx = bfmax3(xmx, v[m].x, v[m].z); xmn = bfmin3(xmn, v[m].x, v[m].z); }
					const u32 a = xmx & 0x7FFF7FFFu, b = xmn & 0x7FFF7FFFu;
					hmx = max(max(a & 0xFFFFu, a >> 16), max(b & 0xFFFFu, b >> 16));
				}
#undef FLEAN_DST
				{
					const u32 wm = __reduce_max_sync(0xFFFFFFFFu, max(hmx & 0xFFFFu, hmx >> 16));
					if (lane == 0) hmxs[2 * q + (warp - 10)] = wm;
				}
			}
			__syncwarp();
			if (lane == 0) mbar_arrive(BAR(25 + (q & 1)));
		}
		return;
	}
	if (warp == 9) {
		int c = 0;
		if (lane == 0) c = ld_relaxed_s32(P.ctr) / (int)gridDim.x;
		if (lane == 0) red_add_s32(P.ctr, 1);
		c = __shfl_sync(0xFFFFFFFFu, c, 0);
		const u32 ep = (u32)(c + 1);
		if (lane == 0) scal[0] = (int)ep;
		__syncwarp();
		asm volatile("bar.sync 2, %0;" :: "n"(32 + 32 * MOE1T_FW) : "memory");
		const int par = c & 1;
		unsigned long long* fxw = reinterpret_cast<unsigned long long*>(P.ss + 512);
		if (blk == 0 && lane < 8) fxw[(par ^ 1) * 8 + lane] = 0ull;
		if (blk == 0 && lane < 8) reinterpret_cast<unsigned long long*>(P.ss + 1536)[((par ^ 1) * 8 + lane) * 16] = 0ull;
		float gG = 0.f, fsc = 0.f;
		float gA = 0.f, gB = 0.f, twq = 0.f;
		if (lane < ne) {
			const int e = (int)((elist >> (5 * lane)) & 31);
			gA = P.gs13[e] * DQF; gB = P.gs2[e] * DQF;
			twq = P.topk_w[(slist >> (3 * lane)) & 7];
			gG = P.ss[1024 + e];
		}
		const float nwv = P.nw1[32 * blk + lane];
		float xinv = 1.f;
		int it = 0;
		for (int q = 0; q < ne; ++q) {
			const float gs1 = __shfl_sync(0xFFFFFFFFu, gA, q);
			for (int k = 0; k < 4; ++k, ++it) {
				const int sl = (it % NS);
				asm volatile("bar.sync %0, 288;" :: "r"(4 + sl) : "memory");
				if (it == 0 && P.gx != nullptr) {
					const float* xs = reinterpret_cast<const float*>(smem + 2560);
					const float s8 = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
					xinv = rsqrtf(s8 * (1.f / 4096.f) + 1e-5f);
				}
				float v = 0.f;
				if (lane < 16) {
#pragma unroll
					for (int w = 0; w < 8; ++w) v += part[(sl * 8 + w) * 16 + lane];
				}
				__syncwarp();
				asm volatile("bar.arrive %0, 64;" :: "r"(4 + NS + sl) : "memory");
				v *= gs1 * xinv;
				const float up = __shfl_down_sync(0xFFFFFFFFu, v, 8);
				const u32 hb = f2bf(__fdividef(v, 1.f + __expf(-v)) * up);
				const u32 hn = __shfl_down_sync(0xFFFFFFFFu, hb, 1);
				if (lane < 8 && !(lane & 1))
					st_relaxed_u64(P.ib + ((size_t)(q * 512 + 4 * blk + k) * 4 + (lane >> 1)), ((unsigned long long)ep << 32) | (hb | (hn << 16)));
			}
			__syncwarp();
			if (lane == 0) red_add_s32(reinterpret_cast<int*>(P.ss + 1536) + (par * 8 + q) * 32, 1);
			if (lane == 0) scal[2] = q + 1;
		}
		const float ecnw0 = __shfl_sync(0xFFFFFFFFu, nwv, lane & 15), ecnw1 = __shfl_sync(0xFFFFFFFFu, nwv, 16 + (lane & 15));
		for (int q = 0; q < ne; ++q) {
			const float g2 = __shfl_sync(0xFFFFFFFFu, gB, q);
			float ssp = 0.f;
			float fxs = 0.f;
			for (int t = 0; t < 2; ++t, ++it) {
				const int sl = (it % NS);
				asm volatile("bar.sync %0, 288;" :: "r"(4 + sl) : "memory");
				const bool fin = q == ne - 1 && t == 1;
				if (fin) P.out[32 * blk + lane] = 0;
				float v = 0.f;
				if (lane < 16) {
#pragma unroll
					for (int w = 0; w < 8; ++w) v += part[(sl * 8 + w) * 16 + lane];
				}
				__syncwarp();
				asm volatile("bar.arrive %0, 64;" :: "r"(4 + NS + sl) : "memory");
				const float nw = t == 0 ? ecnw0 : ecnw1;
				v = v * g2 * nw;
				if (lane < 16) { yv[q * 32 + 16 * t + lane] = v; ssp += v * v; }
				if (t == 0) {
					const u32 hb = (max((u32)hmxs[2 * q], (u32)hmxs[2 * q + 1]));
					const float hm = __uint_as_float(hb << 16);
					const float U = 8192.f * __shfl_sync(0xFFFFFFFFu, gG, q) * hm * hm;
					const int ex = (int)((__float_as_uint(U) >> 23) & 0xFFu) - 126;
					const int S = min(max(53 - ex, -120), 120);
					fxs = __uint_as_float((u32)(S + 127) << 23);
					if (lane == q) fsc = __uint_as_float((u32)(127 - S) << 23);
				}
			}
#pragma unroll
			for (int o = 8; o > 0; o >>= 1) ssp += __shfl_xor_sync(0xFFFFFFFFu, ssp, o);
			if (P.uL != nullptr) {
				__syncwarp();
				if (lane < 16) {
					const float2 yy = *reinterpret_cast<const float2*>(yv + q * 32 + 2 * lane);
					st_relaxed_u64(P.yx + (size_t)q * 2048 + 16 * blk + lane,
												 ((unsigned long long)ep << 32) | ((u32)f2bf(yy.x) | ((u32)f2bf(yy.y) << 16)));
				}
			}
			{
				unsigned long long fx = __float2ull_rn(ssp * fxs);
				fx = min(fx, (1ull << 53) - 1ull);
				if (lane == 0) red_add_u64(fxw + par * 8 + q, (1ull << 56) + fx);
			}
		}
		float s8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		if (lane == 0) {
		}
		if (MX3_W9S && P.uL != nullptr && lane == 0) {
			const u64 pol = policy_evict_first();
			mbar_arrive_tx(BAR(30), 49152u + (u32)P.utb);
			bulk_g2s(smem_addr(smem + 176128), P.uL + (size_t)blk * 32768, 32768, BAR(30), pol);
			bulk_g2s(smem_addr(smem + 176128 + 32768), P.uC + (size_t)blk * 16384, 16384, BAR(30), pol);
			bulk_g2s(smem_addr(smem + 176128 + 49152), P.ut + (size_t)blk * P.utb, (u32)P.utb, BAR(30), pol);
		}
		MOE_GDC_LAUNCH();
		float sme = 0.f, ecf = 0.f;
		{
			const unsigned long long* wq = fxw + par * 8 + (lane < ne ? lane : 0);
			unsigned long long w;
			do { w = ld_relaxed_u64(wq); } while (!__all_sync(0xFFFFFFFFu, lane >= ne || (u32)(w >> 56) >= gridDim.x));
			if (lane < ne) {
				sme = (float)(w & 0x00FFFFFFFFFFFFFFull) * fsc;
				float r;
				asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(sme * (1.f / 4096.f) + 1e-8f));
				ecf = twq * r;
			}
		}
		__syncwarp();
		if (MX3_LATE && P.uL != nullptr && lane == 0) {
			const u64 pol = policy_evict_first();
			mbar_arrive_tx(BAR(30), 49152u + (u32)P.utb);
			bulk_g2s(smem_addr(smem + 176128), P.uL + (size_t)blk * 32768, 32768, BAR(30), pol);
			bulk_g2s(smem_addr(smem + 176128 + 32768), P.uC + (size_t)blk * 16384, 16384, BAR(30), pol);
			bulk_g2s(smem_addr(smem + 176128 + 49152), P.ut + (size_t)blk * P.utb, (u32)P.utb, BAR(30), pol);
		}
		if (lane == 0) {   }
		__syncwarp();
		if (P.uL != nullptr) {
			if (lane < 8) reinterpret_cast<float*>(smem + 384)[lane] = ecf;
			asm volatile("bar.arrive 12, 288;" ::: "memory");
		} else {
		float o = 0.f;
#pragma unroll
		for (int q = 0; q < 8; ++q) {
			const float sq = __shfl_sync(0xFFFFFFFFu, sme, q);
			const float tw = __shfl_sync(0xFFFFFFFFu, twq, q);
			if (q < ne) o += tw * rsqrtf(sq * (1.f / 4096.f) + 1e-8f) * yv[q * 32 + lane];
		}
		P.out[32 * blk + lane] = f2bf(o);
		}
	}
#undef BAR
}
#define MOE1T_LB __launch_bounds__(MOE1T_THREADS, 1)
extern "C" __global__ void MOE1T_LB moe1t_4(Params1T p) { moe1t_body<4, false>(p); }
#define MOE_CLU_8 __cluster_dims__(1, 1, 1)
#define MOE_CLU_4
#define MOE_CLU_2
#define INST(RW, NT, KS2, NS, MW) \
	extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \
		moe_body<RW, NT, KS2, NS, MW>(p); \
	}
"""

MOEX_MAX_M = 512
MOEX_CFGS = ((8, (4, 1, 1, 4, 1), 221440), (16, (4, 2, 1, 4, 1), 229376), (32, (8, 4, 1, 4, 1), 232448),
			 (64, (8, 4, 1, 4, 2), 232448), (128, (8, 8, 1, 3, 4), 228352), (256, (8, 8, 1, 3, 8), 232448),
			 (512, (8, 8, 1, 3, 16), 228352))
MOEX_ONE = ("moe1t_4", 128, 384, 227328)
MOEX_PDL = True
MOEX_KRS16 = False
_MOEX_MOD = None
_MOEX_S5R_FIT = False


class _MoexParams(ctypes.Structure):
	_fields_ = [
		("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
		("M", ctypes.c_int), ("local_start", ctypes.c_int),
		("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
		("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
		("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p),
		("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs", ctypes.c_void_p),
		("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p),
		("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p),
		("wc13h", ctypes.c_void_p), ("wc2h", ctypes.c_void_p),
		("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p),
		("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p),
	]


class _MoexParams1T(ctypes.Structure):
	_fields_ = [
		("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
		("gs13", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
		("wa", ctypes.c_void_p), ("wb", ctypes.c_void_p),
		("out", ctypes.c_void_p), ("ctr", ctypes.c_void_p), ("ss", ctypes.c_void_p), ("ib", ctypes.c_void_p),
		("local_start", ctypes.c_int), ("trc", ctypes.c_void_p), ("ef", ctypes.c_void_p),
		("uL", ctypes.c_void_p), ("uC", ctypes.c_void_p), ("ut", ctypes.c_void_p), ("uo", ctypes.c_void_p),
		("yx", ctypes.c_void_p), ("utb", ctypes.c_int), ("ub4", ctypes.c_uint),
		("gx", ctypes.c_void_p),
	]


class _MoexMod:

	def __init__(self, src):
		from cuda.bindings import driver, nvrtc
		self.d = driver
		err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moex.cu", 0, [], [])
		major, minor = torch.cuda.get_device_capability()
		opts = [f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode(), b"-std=c++17"]
		(err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
		if int(err) != 0:
			_, size = nvrtc.nvrtcGetProgramLogSize(prog)
			log = b" " * size
			nvrtc.nvrtcGetProgramLog(prog, log)
			raise RuntimeError("NVRTC failed (moex):\n" + log.decode(errors="replace")[-4000:])
		_, size = nvrtc.nvrtcGetCUBINSize(prog)
		cubin = b" " * size
		nvrtc.nvrtcGetCUBIN(prog, cubin)
		torch.cuda.synchronize()
		err, ctx = driver.cuCtxGetCurrent()
		if int(err) != 0 or not int(ctx):
			err, cdev = driver.cuDeviceGet(torch.cuda.current_device())
			err, ctx = driver.cuDevicePrimaryCtxRetain(cdev)
			driver.cuCtxSetCurrent(ctx)
		err, self.module = driver.cuModuleLoadData(cubin)
		if int(err) != 0:
			raise RuntimeError(f"cuModuleLoadData (moex): {err}")
		self.funcs = {}

	def func(self, name, smem):
		if name not in self.funcs:
			d = self.d
			err, f = d.cuModuleGetFunction(self.module, name.encode())
			if int(err) != 0:
				raise RuntimeError(f"cuModuleGetFunction({name}): {err}")
			(err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
			if int(err) != 0:
				raise RuntimeError(f"cuFuncSetAttribute({name}): {err}")
			self.funcs[name] = f
		return self.funcs[name]

	def launch(self, name, grid, block, smem, params, pdl):
		f = self.func(name, smem)
		stream = self.d.CUstream(torch.cuda.current_stream().cuda_stream)
		argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
		if pdl:
			(err,) = _dl_pdl_launch(self.d, f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
		else:
			(err,) = self.d.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
		if int(err) != 0:
			raise RuntimeError(f"launch {name}: {err}")


def _moex_mod():
	global _MOEX_MOD
	if _MOEX_MOD is None:
		cfgs = {c: smem for _, c, smem in MOEX_CFGS}
		src = ("#define MOE_S5R_FIT\n" if _MOEX_S5R_FIT else "") + MOEX_SRC + "".join(f"INST({', '.join(map(str, c))})\n" for c in cfgs)
		_MOEX_MOD = _MoexMod(src)
		for c, smem in cfgs.items():
			_MOEX_MOD.func("moe_" + "_".join(map(str, c)), smem)
		_MOEX_MOD.func(MOEX_ONE[0], MOEX_ONE[3])
	return _MOEX_MOD


_MOEX_POS = [[(15, 8, 7, 6), (31, 24, 23, 22)], [(11, 4, 3, 2), (27, 20, 19, 18)],
			 [(5, 30, 29, 28), (21, 14, 13, 12)], [(9, 26, 1, 0), (25, 10, 17, 16)]]


def _moex_words(c):
	c = c.reshape(-1, 8)
	q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
	for v in range(8):
		sgn, m2, m1, m0 = _MOEX_POS[v // 2][v % 2]
		cv = c[:, v]
		q |= ((cv >> 3) & 1) << sgn
		q |= ((cv >> 2) & 1) << m2
		q |= ((cv >> 1) & 1) << m1
		q |= (cv & 1) << m0
	return q.view(torch.int32).view(-1, 2)[:, 0].contiguous()


def _moex_codes(packed, sf):
	R = packed.shape[0]
	codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
	sb = sf.view(torch.uint8)
	return codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0), sb


def _moex_repack(packed, sf, rows=None):
	R = packed.shape[0]
	codes, sb = _moex_codes(packed, sf)
	if rows is not None:
		codes, sb = codes[rows], sb[rows]
	c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8).to(torch.int64)
	words = _moex_words(c)
	s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
	return words, s


def _moex_pack_s6(s):
	b = s.view(torch.uint8)
	if not bool((((b >= 0x40) & (b <= 0x7E)) | (b == 0)).all()):
		return None
	count = b.shape[0]
	v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
	f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
	P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])
	(al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
	(el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
	w0 = (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
	w1 = (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
	w2 = (el << 4) | (eh << 20) | (fl << 10) | (fh << 26) | (gl >> 4) | ((hl >> 4) << 2) | ((gh >> 4) << 16) | ((hh >> 4) << 18)
	words = torch.stack((w0, w1, w2), -1)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
	return words.contiguous().view(count, -1).view(torch.uint8)


def _moex_repack_one(weights, count, dev):
	wa = torch.empty((count, 512, 36864), dtype=torch.uint8, device=dev)
	wb = torch.empty((count, 256, 36864), dtype=torch.uint8, device=dev)
	for e in range(count):
		for key, dst, rows in (("w13", wa, 8192), ("w2", wb, 4096)):
			codes, sb = _moex_codes(weights[key][e], weights[key + "_sf"][e])
			if key == "w13":
				c = codes.view(2, 512, 8, 8, 4, 8, 4, 2, 2).permute(1, 3, 5, 2, 4, 6, 7, 0, 8)
				sc = sb.view(2, 512, 8, 8, 4, 8).permute(1, 3, 2, 4, 5, 0)
			else:
				c = codes.view(256, 2, 8, 8, 4, 8, 4, 2, 2).permute(0, 3, 5, 2, 4, 6, 7, 1, 8)
				sc = sb.view(256, 2, 8, 8, 4, 8).permute(0, 3, 2, 4, 5, 1)
			n = rows // 16
			dst[e, :, :32768] = _moex_words(c.to(torch.int64)).view(torch.uint8).view(n, 32768)
			dst[e, :, 32768:] = sc.reshape(n, 4096)
	return wa, wb


def moex_prepare(weights, dev):
	count = 32
	j = torch.arange(512, device=dev).view(512, 1)
	r = torch.arange(16, device=dev).view(1, 16)
	rows13 = torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()
	w13p = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
	s13p = torch.empty((count, 8192 * 256), dtype=torch.uint8, device=dev)
	w2p = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
	s2p = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
	for e in range(count):
		w13p[e], s13p[e] = _moex_repack(weights["w13"][e], weights["w13_sf"][e], rows13)
		w2p[e], s2p[e] = _moex_repack(weights["w2"][e], weights["w2_sf"][e])
	s13c6, s2c6 = _moex_pack_s6(s13p), _moex_pack_s6(s2p)
	if s13c6 is None or s2c6 is None:
		return None
	wb13 = torch.cat([w13p.view(torch.uint8).view(count, 8, 2, 64, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, 64, 8, 32768),
					  s13c6.view(count, 8, 2, 64, 8, 192).permute(0, 3, 1, 2, 4, 5).reshape(count, 64, 8, 3072)], -1).contiguous()
	wb2 = torch.cat([w2p.view(torch.uint8).view(count, 8, 2, 32, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, 32, 8, 32768),
					 s2c6.view(count, 8, 2, 32, 8, 192).permute(0, 3, 1, 2, 4, 5).reshape(count, 32, 8, 3072)], -1).contiguous()
	w13b, w2b = w13p.view(torch.uint8).view(count, 16, 32, 32768), w2p.view(torch.uint8).view(count, 16, 16, 32768)
	wc13 = torch.cat([w13b, s13p.view(count, 16, 32, 4096)], -1).contiguous()
	wc2 = torch.cat([w2b, s2p.view(count, 16, 16, 4096)], -1).contiguous()
	wc13_6 = torch.cat([w13b, s13c6.view(count, 16, 32, 3072)], -1).contiguous()
	wc2_6 = torch.cat([w2b, s2c6.view(count, 16, 16, 3072)], -1).contiguous()
	s5 = {}
	if _MOEX_S5R_FIT:
		s5 = dict(zip(("wb13s5", "wb2s5"), _moex_s5r_blocks(w13p, w2p, s13p, s2p, count)))
	wa1t, wb1t = _moex_repack_one(weights, count, dev)
	ss1t = torch.zeros(2048, dtype=torch.float32, device=dev)
	nw2 = (1.0 + weights["post_expert_norm"].double()) ** 2
	for e in range(count):
		W = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).double()
		ss1t[1024 + e] = float(((W * W).sum(1) * nw2).sum())
	z = torch.zeros(1, dtype=torch.uint8, device=dev)
	sms = torch.cuda.get_device_properties(dev).multi_processor_count
	return {
		"sms": sms, "w13": w13p, "w2": w2p, "s13": s13c6, "s2": s2c6,
		"gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
		"nw1": (1.0 + weights["post_expert_norm"].float()).contiguous(),
		"ctr": torch.zeros(65536 + 16384 + 64, dtype=torch.int32, device=dev),
		"ykz": torch.zeros(2 * 256 * 4096, dtype=torch.float32, device=dev),
		"scr": torch.empty(sms * 64 * 1040 // 4, dtype=torch.int32, device=dev),
		"wc13": wc13, "wc2": wc2, "wc13_6": wc13_6, "wc2_6": wc2_6, "wb13": wb13, "wb2": wb2, "z": z,
		"wa1t": wa1t, "wb1t": wb1t, "ss1t": ss1t, "ctr1t": torch.zeros(32, dtype=torch.int32, device=dev),
		"ib1t": torch.zeros(8 * 512 * 4, dtype=torch.int64, device=dev),
		"mx2_sync": torch.zeros(4, dtype=torch.int32, device=dev),
		"trc": torch.zeros(4096 + 2 * 160 * 64 + 8192, dtype=torch.int32, device=dev), **s5,
	}


def moex_run(x, lids, tw, st, pdl=MOEX_PDL, early=False):
	M = x.shape[0]
	dev = x.device
	mod = _moex_mod()
	if M > MOEX_MAX_M:
		return torch.cat([moex_run(x[i:i + MOEX_MAX_M], lids[i:i + MOEX_MAX_M], tw[i:i + MOEX_MAX_M], st, pdl)
						  for i in range(0, M, MOEX_MAX_M)])
	out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
	if M == 1:
		name, grid, block, smem = MOEX_ONE
		gx = getattr(x, "_dlb_gx", None)
		p = _MoexParams1T(x.data_ptr(), lids.data_ptr(), tw.data_ptr(), st["gs13"].data_ptr(), st["gs2"].data_ptr(),
						  st["nw1"].data_ptr(), st["wa1t"].data_ptr(), st["wb1t"].data_ptr(), out.data_ptr(),
						  st["ctr1t"].data_ptr(), st["ss1t"].data_ptr(), st["ib1t"].data_ptr(), 0, st["trc"].data_ptr(),
						  (st["mx2_sync"].data_ptr() + 4) if early else 0)
		u1 = st.get("u1")
		if u1 is not None:
			uo = u1["f"]
			p.uL, p.uC, p.ut, p.uo, p.yx = (u1["L"].data_ptr(), u1["C"].data_ptr(), u1["tab"].data_ptr(), uo.data_ptr(),
											u1["yx"].data_ptr())
			p.utb, p.ub4 = u1["utb"], u1["base4"]
			p.gx = 0 if gx is None else gx.data_ptr()
			mod.launch(name, grid, block, smem, p, pdl)
			return out, uo
		mod.launch(name, grid, block, smem, p, pdl)
		return out
	rw, nt, ks2, ns, mw = cfg = next(c for bound, c, _ in MOEX_CFGS if M <= bound)
	smem = next(s for bound, c, s in MOEX_CFGS if M <= bound)
	pmax = M * 8
	T = 8 * nt
	xp = 256 * (8 // rw) * 2 + 16
	tiles_max = 32 + (pmax + T - 1) // T
	inter = torch.empty(tiles_max * (16 // (8 // rw)) * T * xp // 2, dtype=torch.bfloat16, device=dev)
	xs = torch.empty_like(inter) if nt >= 4 else inter
	if rw == 4 and mw == 1 and (nt == 1 or MOEX_KRS16):
		ypart = st["ykz"]
	else:
		ypart = torch.empty((max(ks2, 8 if rw == 8 else 4), pmax, 4096), dtype=torch.float32, device=dev)
	ssq = torch.empty(pmax * 64, dtype=torch.float32, device=dev)
	yh = torch.empty((pmax, 4096), dtype=torch.bfloat16, device=dev)
	wide = rw == 8
	z = st["z"].data_ptr()
	p = _MoexParams(x.data_ptr(), lids.data_ptr(), tw.data_ptr(), M, 0,
					st["w13"].data_ptr(), st["s13"].data_ptr(), st["gs13"].data_ptr(),
					st["w2"].data_ptr(), st["s2"].data_ptr(), st["gs2"].data_ptr(), st["nw1"].data_ptr(),
					inter.data_ptr(), ypart.data_ptr(), out.data_ptr(), st["ctr"].data_ptr(), pmax, xs.data_ptr(),
					ssq.data_ptr(), 0, yh.data_ptr(),
					st["wc13_6" if wide else "wc13"].data_ptr(), st["wc2_6" if wide else "wc2"].data_ptr(), z, z,
					z, st["scr"].data_ptr() if wide else z, *[st[k + ("s5" if nt == 1 and _MOEX_S5R_FIT else "")].data_ptr()
															  for k in ("wb13", "wb2")])
	mod.launch("moe_" + "_".join(map(str, cfg)), st["sms"], 384, smem, p, pdl)
	return out


MOEX_KRS16 = True


def _moex_s5r_fits(weights):
	for key in ("w13_sf", "w2_sf"):
		b = weights[key].view(torch.uint8)
		if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
			return False
		lo = torch.where(b == 0, torch.full_like(b, 255), b).amin(-1).int()
		hi = torch.where(b == 0, torch.zeros_like(b), b).amax(-1).int()
		if bool(((hi - torch.where(hi == 0, torch.full_like(lo, 0x40), lo)) > 31).any()):
			return False
	return True


def _moex_pack_s5r(s, nrg):
	b = s.view(torch.uint8)
	if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
		return None
	count = b.shape[0]
	v = b.view(count, 16, nrg, 8, 4, 4, 2).to(torch.int64)
	big = torch.where(v == 0, torch.full_like(v, 255), v).amin(dim=(1, 4, 5))
	small = torch.where(v == 0, torch.full_like(v, -1), v).amax(dim=(1, 4, 5))
	base = torch.where(small < 0, torch.full_like(big, 0x40), big)
	if bool(((small - base) > 31).any()):
		return None
	f = torch.where(v == 0, torch.zeros_like(v), v - base[:, None, :, :, None, None, :])
	f = f.view(count, 16, nrg // 2, 2, 32, 4, 2)
	P = lambda rgl, kk, rh: f[:, :, :, rgl, :, kk, rh]
	w0 = (P(0, 0, 0) << 1) | (P(0, 0, 1) << 17) | (P(1, 0, 0) << 6) | (P(1, 0, 1) << 22) | (P(1, 1, 0) << 11) | \
		 (P(1, 1, 1) << 27) | (P(0, 2, 0) >> 4) | ((P(0, 2, 1) >> 4) << 16)
	w1 = (P(0, 1, 0) << 1) | (P(0, 1, 1) << 17) | (P(1, 2, 0) << 6) | (P(1, 2, 1) << 22) | (P(1, 3, 0) << 11) | \
		 (P(1, 3, 1) << 27) | (P(0, 3, 0) >> 4) | ((P(0, 3, 1) >> 4) << 16)
	w01 = torch.stack((w0, w1), -1)
	sp = (P(0, 3, 0) & 15) | ((P(0, 2, 0) & 15) << 4) | ((P(0, 3, 1) & 15) << 16) | ((P(0, 2, 1) & 15) << 20)
	rot = (8 * (torch.arange(32, device=b.device, dtype=torch.int64) & 3)).view(1, 1, 1, 32)
	sl = ((sp << rot) | (sp >> (32 - rot))) & 0xFFFFFFFF
	sw = sl[..., 0::2] | sl[..., 1::2]
	i32 = lambda t: torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
	blk = torch.cat([i32(w01).view(count, 16, nrg // 2, 64), i32(sw)], -1).contiguous()
	c = 0x7800 + ((base - 0x40) << 4)
	cr = i32(c[..., 0] | (c[..., 1] << 16)).view(count, nrg // 2, 2, 8).transpose(2, 3).contiguous()
	return blk.view(count, -1).view(torch.uint8), cr


def _moex_s5r_blocks(w13p, w2p, s13p, s2p, count):
	c13, c2 = _moex_pack_s5r(s13p, 512), _moex_pack_s5r(s2p, 256)
	if c13 is None or c2 is None:
		return None
	out = []
	for wp, (s5, cr), nrb in ((w13p, c13, 64), (w2p, c2, 32)):
		wq = wp.view(torch.uint8).view(count, 8, 2, nrb, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, nrb, 8, 32768)
		sq = s5.view(count, 8, 2, nrb, 4, 320).permute(0, 3, 1, 2, 4, 5).reshape(count, nrb, 8, 2560)
		cq = cr.view(count, nrb, 1, 64).expand(count, nrb, 8, 64).contiguous().view(torch.uint8).view(count, nrb, 8, 256)
		out.append(torch.cat([wq, sq, cq], -1).contiguous())
	return out


def _moex_torch(x, lids, tw, w):
	out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
	nw1 = 1.0 + w["post_expert_norm"].float()
	for e in range(32):
		wgt = (tw * (lids == e)).sum(-1, keepdim=True)
		h = x.float() @ dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).T
		inter = (torch.nn.functional.silu(h[:, :4096]) * h[:, 4096:]).to(torch.bfloat16).float()
		y = (inter @ dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).T) * nw1
		out += y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8) * wgt
	return out.to(torch.bfloat16)


_MOE_BUILDS = (_moex_mod,)


def _moe_select_builds(weights):
	global _MOEX_S5R_FIT
	if "_moex_s5r_fits" in globals():
		_MOEX_S5R_FIT = _moex_s5r_fits(weights)


MX3_U1 = True


def _mx3_u1_prepare(weights, mx):
	# unpooler[:1024] for moe1t's fused rows: CTA b = 8 kg + ng holds rows 128 ng.. x k 256 kg.. as 12-bit planes
	# (alygg77's cgemv format: low bytes L, 4-bit codes C = sign | exponent offset in an 8-wide window, exact escapes)
	# permuted into mma.m16n8k16 A-fragment order [warp (16 rows)][chunk (2 k16 steps)][lane][16 weights].
	w = weights.get("unpooler")
	if not MX3_U1 or mx is None or w is None or tuple(w.shape) != (8192, 4096) or w.dtype != torch.bfloat16:
		return
	bits = w[:1024].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	hi, low = bits >> 8, bits & 0xFF
	e71, sign = hi & 0x7F, hi >> 7
	hist = torch.bincount(e71.flatten(), minlength=128)
	base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
	code = (sign << 3) | (e71 - base).clamp(0, 7)
	esc = (e71 < base) | (e71 > base + 7)
	perm = lambda x: x.view(8, 8, 2, 8, 16, 8, 2, 2, 4, 2).permute(4, 0, 1, 5, 3, 8, 6, 7, 2, 9).reshape(128, 32768)
	L = perm(low).to(torch.uint8).contiguous()
	cv = perm(code).view(128, 4096, 8)
	C = (cv[..., 0:4] | (cv[..., 4:8] << 4)).to(torch.uint8).reshape(128, 16384).contiguous()
	eb = esc.view(8, 128, 16, 256).permute(2, 0, 1, 3).reshape(128, 128, 256)
	cta, r, k = eb.nonzero(as_tuple=True)
	counts = torch.bincount(cta, minlength=128)
	pm = (int(counts.max()) + 2) // 2 * 2 if cta.numel() else 2
	if pm * 8 > 2048:
		return
	tab = torch.zeros((128, pm, 2), dtype=torch.int32, device=w.device)
	tab[:, 0, 0] = counts.to(torch.int32)
	pos = torch.arange(cta.numel(), device=w.device) - (torch.cumsum(counts, 0) - counts)[cta] + 1
	kgv, ngv = cta // 8, cta % 8
	tab[cta, pos, 0] = ((r << 16) | k).to(torch.int32)
	tab[cta, pos, 1] = bits[128 * ngv + r, 256 * kgv + k].to(torch.int32)
	mx["u1"] = dict(L=L, C=C, tab=tab.contiguous(), utb=pm * 8, base4=(base * 0x01010101) & 0xFFFFFFFF,
					yx=torch.zeros(8 * 2048, dtype=torch.int64, device=w.device),
					f=torch.zeros((1, 1, 1024), dtype=torch.float32, device=w.device))


def _mx3_fz(state, T):
	mx = state.get("moex")
	u1 = mx.get("u1") if (T == 1 and mx is not None) else None
	return u1["f"] if u1 is not None else None


def _moe_prepare(weights, st):
	st["moex"] = moex_prepare(weights, weights["w13"].device)
	_mx3_u1_prepare(weights, st["moex"])
	st["moex_w"] = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs", "post_expert_norm")}


def _moe_run(state, xm, lids, wts, T, early=False):
	if state["moex"] is None:
		return _moex_torch(xm, lids, wts, state["moex_w"])
	return moex_run(xm, lids, wts, state["moex"], early=early)
